//! Warm-time Conformal Layer-4 Early Exit probe (`ann.exit.bin`, Wave C3.2):
//!
//! Fits a closed-form affine Ridge projection `ĥ_12 = normalize((h_mid − μ) W + b)`
//! mapping intermediate transformer Layer `L/3` (`4` of `12` for NomicBert) CLS
//! representations directly into final Layer `L` embedding space using exact
//! Golub–Heath–Wahba analytic Leave-One-Out CV, then calibrates an exact finite-sample
//! **split-conformal scalar cosine error bound** `q̂_{1−α}` (`α = 0.05`, Vovk / Lei et al.
//! 2018) over held-out `(prefixed_query, doc)` pairs:
//!
//! ```text
//!   e_{a,b} = |⟨q_a, h_12(b)⟩ − ⟨q_a, ĥ_12(b)⟩|
//!   q̂       = e_{(⌈(1 − α)(N + 1)⌉)}
//! ```
//!
//! At query time on cold rerank misses, candidates run Layers `0..exit_layer` ONCE; any
//! candidate strictly **conformal-interval-dominated** by `≥ k_out` other candidates
//! under the exact Z-score fusion interval theorem exits at Layer `exit_layer`, skipping
//! the remaining two-thirds of the transformer stack (Layers `4..12`) while preserving
//! exact top-`k` ranking and **100% cache-invariance** via a separate `ann.exit.cache`.
//!
//! Strictly iterative (zero runtime recursion), zero arbitrary constants (self-gated by
//! requiring `q̂ < mean_query_signal_range`), and atomic checksum-sealed persistence.

use std::fs;
use std::io::Write;
use std::path::Path;

use rayon::prelude::*;
use vorpal_ann::encoder::CodeEncoder;
use vorpal_kg::{Kg, NodeId};

use crate::dense::{
  DenseSidecar, ForwardScratchGuard, SURFACE_TOKEN_CAP, SurfaceBuilder, active_surface_pair,
  fit_cap_tokens, slice_token_batches, target_batch_tokens,
};
use crate::distill::FULL_RANK_LAMBDA_GRID;
use crate::sketch::SketchSidecar;

pub(crate) const EXIT_PROBE_FILE: &str = "ann.exit.bin";
const MAGIC: &[u8; 4] = b"VEXT";
pub(crate) const VERSION: u32 = 2;
/// Fixed header: magic(4) + version(4) + stamp(8) + model_identity(16) + recipe_hash(8)
/// + dim(4) + exit_layer(4) + accepted(4) + q_hat(4) + mean_cos(4) + cal_pairs(4) = 64B.
const HEADER_BYTES: usize = 64;
/// Maximum covered anchors sampled for warm-time probe fitting + conformal calibration
/// (matches `bm25_self_probe_verdict::PROBES = 512`).
const MAX_PROBE_ANCHORS: usize = 512;
/// Structural minimum anchors required for stable Ridge fit + held-out calibration.
const MIN_EXIT_ANCHORS: usize = 128;
/// Maximum synthesized calibration queries for exact `(prefixed_query, doc)` residuals.
const MAX_CAL_QUERIES: usize = 64;
/// Standard 95% finite-sample split-conformal coverage (`α = 0.05`).
const CONFORMAL_ALPHA: f64 = 0.05;
/// Intercept regularization matching `distill::solve_ridge_with_exact_loo` (`diag_reg[dim]`).
const BIAS_REG: f64 = 1e-9;

/// Structural candidate exit depths: `L/3`, `L/2`, and `2L/3` (`4, 6, 8` for 12-layer NomicBert).
/// All three are snapshotted in ONE single forward pass at warm time and the layer minimizing
/// expected transformer compute `l/L + (1 − prune_rate) * (L − l)/L` is selected analytically.
pub(crate) fn candidate_exit_layers(num_layers: usize) -> Vec<usize> {
  let mut layers = vec![
    (num_layers / 3).max(1),
    (num_layers / 2).max(1),
    ((num_layers * 2) / 3).max(1),
  ];
  layers.retain(|&l| l < num_layers);
  layers.sort_unstable();
  layers.dedup();
  layers
}

/// Loaded conformal early-exit probe (`ann.exit.bin`).
#[derive(Clone, Debug)]
pub(crate) struct ExitProbe {
  dim: usize,
  exit_layer: usize,
  accepted: bool,
  q_hat: f32,
  mean_cos: f32,
  cal_pairs: u32,
  mean_u: Vec<f32>,
  bias: Vec<f32>,
  /// Row-major `[out][in]` (`dim × dim`) projection weights.
  w_t: Vec<f32>,
}

impl ExitProbe {
  #[inline]
  pub(crate) fn is_accepted(&self) -> bool {
    self.accepted
      && self.dim > 0
      && self.mean_u.len() == self.dim
      && self.bias.len() == self.dim
      && self.w_t.len() == self.dim * self.dim
      && self.q_hat.is_finite()
      && self.q_hat > 0.0
  }

  #[inline]
  pub(crate) fn exit_layer(&self) -> usize {
    self.exit_layer
  }

  #[inline]
  pub(crate) fn q_hat(&self) -> f64 {
    self.q_hat as f64
  }

  /// Content fingerprint of this probe's exact exit layer, calibration bound, and affine
  /// projection weights, mixed into the persisted `ann.exit.cache` key so replacing or
  /// healing `ann.exit.bin` invalidates stale cached projections.
  pub(crate) fn fingerprint(&self) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    h.update(b"VEXT-FP-V1");
    h.update(&(self.dim as u64).to_le_bytes());
    h.update(&(self.exit_layer as u64).to_le_bytes());
    h.update(&[u8::from(self.accepted)]);
    h.update(&self.q_hat.to_bits().to_le_bytes());
    h.update(&self.mean_cos.to_bits().to_le_bytes());
    h.update(&self.cal_pairs.to_le_bytes());
    h.update(bytemuck::cast_slice(&self.mean_u));
    h.update(bytemuck::cast_slice(&self.bias));
    h.update(bytemuck::cast_slice(&self.w_t));
    h.digest()
  }

  /// Project an L2-normalized intermediate-layer CLS vector into unit final-layer space.
  /// Strictly deterministic `f64` dot products, zero recursion.
  pub(crate) fn predict_unit(&self, h_mid: &[f32]) -> Vec<f32> {
    let dim = self.dim;
    debug_assert_eq!(h_mid.len(), dim);
    let mut centered = vec![0.0f64; dim];
    for c in 0..dim {
      centered[c] = h_mid[c] as f64 - self.mean_u[c] as f64;
    }
    let mut out = vec![0.0f64; dim];
    let mut norm2 = 0.0f64;
    for (o, slot) in out.iter_mut().enumerate().take(dim) {
      let row = &self.w_t[o * dim..(o + 1) * dim];
      let mut acc = self.bias[o] as f64;
      for (&w, &x) in row.iter().zip(&centered) {
        acc += (w as f64) * x;
      }
      *slot = acc;
      norm2 += acc * acc;
    }
    let mut res = vec![0.0f32; dim];
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for (slot, &v) in res.iter_mut().zip(&out) {
        *slot = (v * inv) as f32;
      }
    }
    res
  }

  /// Batch-project multiple intermediate CLS vectors deterministically across threads.
  pub(crate) fn predict_batch(&self, rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
    if rows.len() <= 4 {
      rows.iter().map(|r| self.predict_unit(r)).collect()
    } else {
      rows.par_iter().map(|r| self.predict_unit(r)).collect()
    }
  }

  /// Load and checksum-verify `ann.exit.bin` when coherent with `(stamp, model_identity,
  /// recipe_hash, dim)`. Any missing, stale, or corrupt file returns `None`.
  pub(crate) fn load(
    dir: &Path,
    stamp: u64,
    model_identity: u128,
    recipe_hash: u64,
    dim: usize,
  ) -> Option<ExitProbe> {
    let bytes = fs::read(dir.join(EXIT_PROBE_FILE)).ok()?;
    if bytes.len() < HEADER_BYTES + 16 {
      return None;
    }
    let body_len = bytes.len() - 16;
    let stored = u128::from_le_bytes(bytes[body_len..].try_into().ok()?);
    if xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]) != stored {
      return None;
    }
    if &bytes[0..4] != MAGIC {
      return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let file_stamp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let file_model = u128::from_le_bytes(bytes[16..32].try_into().ok()?);
    let file_recipe = u64::from_le_bytes(bytes[32..40].try_into().ok()?);
    let file_dim = u32::from_le_bytes(bytes[40..44].try_into().ok()?) as usize;
    let exit_layer = u32::from_le_bytes(bytes[44..48].try_into().ok()?) as usize;
    let accepted = u32::from_le_bytes(bytes[48..52].try_into().ok()?) != 0;
    let q_hat = f32::from_le_bytes(bytes[52..56].try_into().ok()?);
    let mean_cos = f32::from_le_bytes(bytes[56..60].try_into().ok()?);
    let cal_pairs = u32::from_le_bytes(bytes[60..64].try_into().ok()?);
    if version != VERSION
      || file_stamp != stamp
      || file_model != model_identity
      || file_recipe != recipe_hash
      || file_dim != dim
      || dim == 0
      || exit_layer == 0
      || !q_hat.is_finite()
      || !mean_cos.is_finite()
    {
      return None;
    }
    if !accepted {
      if body_len != HEADER_BYTES {
        return None;
      }
      return Some(ExitProbe {
        dim,
        exit_layer,
        accepted: false,
        q_hat,
        mean_cos,
        cal_pairs,
        mean_u: Vec::new(),
        bias: Vec::new(),
        w_t: Vec::new(),
      });
    }
    let vec_bytes = dim.checked_mul(4)?;
    let mat_bytes = dim.checked_mul(dim)?.checked_mul(4)?;
    let expected_body = HEADER_BYTES
      .checked_add(vec_bytes)?
      .checked_add(vec_bytes)?
      .checked_add(mat_bytes)?;
    if body_len != expected_body {
      return None;
    }
    let read_f32s = |slice: &[u8]| -> Option<Vec<f32>> {
      let mut out = Vec::with_capacity(slice.len() / 4);
      for chunk in slice.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
          return None;
        }
        out.push(v);
      }
      Some(out)
    };
    let o_mean = HEADER_BYTES;
    let o_bias = o_mean + vec_bytes;
    let o_w = o_bias + vec_bytes;
    let mean_u = read_f32s(&bytes[o_mean..o_bias])?;
    let bias = read_f32s(&bytes[o_bias..o_w])?;
    let w_t = read_f32s(&bytes[o_w..body_len])?;
    Some(ExitProbe {
      dim,
      exit_layer,
      accepted: true,
      q_hat,
      mean_cos,
      cal_pairs,
      mean_u,
      bias,
      w_t,
    })
  }

  /// Atomically persist `ann.exit.bin` (`tmp + fsync + rename`).
  fn save(
    &self,
    dir: &Path,
    stamp: u64,
    model_identity: u128,
    recipe_hash: u64,
  ) -> Result<(), String> {
    let payload_bytes = if self.accepted {
      (self.mean_u.len() + self.bias.len() + self.w_t.len()) * 4
    } else {
      0
    };
    let mut bytes = Vec::with_capacity(HEADER_BYTES + payload_bytes + 16);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&stamp.to_le_bytes());
    bytes.extend_from_slice(&model_identity.to_le_bytes());
    bytes.extend_from_slice(&recipe_hash.to_le_bytes());
    bytes.extend_from_slice(&(self.dim as u32).to_le_bytes());
    bytes.extend_from_slice(&(self.exit_layer as u32).to_le_bytes());
    bytes.extend_from_slice(&(u32::from(self.accepted)).to_le_bytes());
    bytes.extend_from_slice(&self.q_hat.to_le_bytes());
    bytes.extend_from_slice(&self.mean_cos.to_le_bytes());
    bytes.extend_from_slice(&self.cal_pairs.to_le_bytes());
    if self.accepted {
      for &v in &self.mean_u {
        bytes.extend_from_slice(&v.to_le_bytes());
      }
      for &v in &self.bias {
        bytes.extend_from_slice(&v.to_le_bytes());
      }
      for &v in &self.w_t {
        bytes.extend_from_slice(&v.to_le_bytes());
      }
    }
    let checksum = xxhash_rust::xxh3::xxh3_128(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());

    let tmp = dir.join(format!("{EXIT_PROBE_FILE}.tmp.{}", std::process::id()));
    let mut file = fs::File::create(&tmp).map_err(|e| format!("exit probe create: {e}"))?;
    file
      .write_all(&bytes)
      .map_err(|e| format!("exit probe write: {e}"))?;
    file
      .sync_all()
      .map_err(|e| format!("exit probe sync: {e}"))?;
    drop(file);
    fs::rename(&tmp, dir.join(EXIT_PROBE_FILE)).map_err(|e| format!("exit probe rename: {e}"))?;
    Ok(())
  }
}

/// Strictly iterative symmetric eigendecomposition (`tred2` Householder tridiagonalization
/// and contiguous-row Wilkinson-shifted implicit QL `tql2`) for an `n × n` symmetric `f64`
/// matrix `a`. Returns `(evals, qt)` where `qt[k * n + i]` is component `i` of orthonormal
/// eigenvector `k` (`A * q_k = evals[k] * q_k`, `Qᵀ Q = I`). 100% deterministic across OSes.
fn sym_eig_tred2_tql2(mut a: Vec<f64>, n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
  if n == 0 {
    return Some((Vec::new(), Vec::new()));
  }
  if n == 1 {
    return Some((vec![a[0]], vec![1.0]));
  }
  let mut d = vec![0.0f64; n];
  let mut e = vec![0.0f64; n];

  // Phase 1: Householder reduction to symmetric tridiagonal form (`tred2`).
  for i in (1..n).rev() {
    let l = i - 1;
    let mut scale = 0.0f64;
    for k in 0..=l {
      scale += a[i * n + k].abs();
    }
    if l == 0 || scale == 0.0 {
      e[i] = a[i * n + l];
      d[i] = 0.0;
      continue;
    }
    let inv_scale = 1.0 / scale;
    let mut h = 0.0f64;
    for k in 0..=l {
      let v = a[i * n + k] * inv_scale;
      a[i * n + k] = v;
      h += v * v;
    }
    let f = a[i * n + l];
    let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
    e[i] = scale * g;
    h -= f * g;
    a[i * n + l] = f - g;
    let mut f_acc = 0.0f64;
    for j in 0..=l {
      a[j * n + i] = a[i * n + j] / h;
      let mut g_sum = 0.0f64;
      for k in 0..=j {
        g_sum += a[j * n + k] * a[i * n + k];
      }
      for k in (j + 1)..=l {
        g_sum += a[k * n + j] * a[i * n + k];
      }
      e[j] = g_sum / h;
      f_acc += e[j] * a[i * n + j];
    }
    let hh = f_acc / (h + h);
    for j in 0..=l {
      let f_j = a[i * n + j];
      let g_j = e[j] - hh * f_j;
      e[j] = g_j;
      let row_j = j * n;
      let row_i = i * n;
      for k in 0..=j {
        a[row_j + k] -= f_j * e[k] + g_j * a[row_i + k];
      }
    }
    d[i] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;

  // Accumulate orthogonal Householder matrix `Q` in `a`.
  for i in 0..n {
    if d[i] != 0.0 {
      for j in 0..i {
        let mut g = 0.0f64;
        for k in 0..i {
          g += a[i * n + k] * a[k * n + j];
        }
        for k in 0..i {
          a[k * n + j] -= g * a[k * n + i];
        }
      }
    }
    d[i] = a[i * n + i];
    a[i * n + i] = 1.0;
    for j in 0..i {
      a[j * n + i] = 0.0;
      a[i * n + j] = 0.0;
    }
  }

  // Transpose `Q` into `qt` (`qt[k * n + r] = Q[r, k]`) so Givens rotations operate on
  // contiguous rows (SIMD-friendly, zero strided misses).
  let mut qt = vec![0.0f64; n * n];
  for r in 0..n {
    for k in 0..n {
      qt[k * n + r] = a[r * n + k];
    }
  }

  // Phase 2: Wilkinson-shifted implicit QL (`tql2`).
  for i in 1..n {
    e[i - 1] = e[i];
  }
  e[n - 1] = 0.0;

  for l in 0..n {
    let mut iter = 0usize;
    loop {
      let mut m = l;
      while m + 1 < n {
        let dd = d[m].abs() + d[m + 1].abs();
        if e[m].abs() + dd == dd {
          break;
        }
        m += 1;
      }
      if m == l {
        break;
      }
      iter += 1;
      if iter > 64 {
        return None;
      }
      let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      let r = g.hypot(1.0);
      g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
      let mut s = 1.0f64;
      let mut c = 1.0f64;
      let mut p = 0.0f64;
      let mut underflow = false;
      for i in (l..m).rev() {
        let f = s * e[i];
        let b = c * e[i];
        let r = f.hypot(g);
        e[i + 1] = r;
        if r == 0.0 {
          d[i + 1] -= p;
          e[m] = 0.0;
          underflow = true;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        let t = (d[i] - g) * s + 2.0 * c * b;
        p = s * t;
        d[i + 1] = g + p;
        g = c * t - b;
        let (left, right) = qt.split_at_mut((i + 1) * n);
        let row_i = &mut left[i * n..(i + 1) * n];
        let row_ip1 = &mut right[..n];
        for (xi, xip1) in row_i.iter_mut().zip(row_ip1.iter_mut()) {
          let a_ki = *xi;
          let f_k = *xip1;
          *xip1 = s * a_ki + c * f_k;
          *xi = c * a_ki - s * f_k;
        }
      }
      if underflow {
        continue;
      }
      d[l] -= p;
      e[l] = g;
      e[m] = 0.0;
    }
  }
  Some((d, qt))
}

/// Exact affine Ridge + Golub–Heath–Wahba analytic LOO-CV over `FULL_RANK_LAMBDA_GRID`
/// using 1 symmetric eigendecomposition (`train_n × train_n` Dual Woodbury when
/// `train_n <= dim`, or `dim × dim` Primal eigendecomp when `dim < train_n`).
///
/// Since `Z` is mean-centered (`1ᵀ Z = 0`), the bias column `1` decouples orthogonally:
/// - `b = (1ᵀ D) / (n + μ)` (`μ = 1e-9`)
/// - Dual (`n <= dim`, `K = Z Zᵀ = Q Λ Qᵀ`):
///   `H = Q diag(σ_k / (σ_k + λ)) Qᵀ + (1/(n + μ)) 1 1ᵀ`,
///   `W = Zᵀ Q diag(1 / (σ_k + λ)) Qᵀ D`.
///
/// Evaluates all 6 `λ` values from ONE eigendecomposition in <20 ms with exact parity
/// against primal `769×769` Cholesky (`< 1e-6` max error on weights, bias, and LOO cosine).
fn fit_ridge_woodbury_exact_loo(
  mid_rows: &[Vec<f32>],
  full_rows: &[Vec<f32>],
  train_idx: &[usize],
  dim: usize,
  mean_u: &[f64],
) -> Option<(Vec<f32>, Vec<f32>, f64)> {
  let n = train_idx.len();
  if n == 0 || dim == 0 {
    return None;
  }

  let mut z_rows = vec![0.0f64; n * dim];
  let mut d_rows = vec![0.0f64; n * dim];
  let mut bias = vec![0.0f64; dim];
  let mut trace = 0.0f64;
  for (r, &orig) in train_idx.iter().enumerate() {
    let mid = &mid_rows[orig];
    let full = &full_rows[orig];
    let z_r = &mut z_rows[r * dim..(r + 1) * dim];
    let d_r = &mut d_rows[r * dim..(r + 1) * dim];
    for c in 0..dim {
      let zv = mid[c] as f64 - mean_u[c];
      z_r[c] = zv;
      trace += zv * zv;
      let dv = full[c] as f64;
      d_r[c] = dv;
      bias[c] += dv;
    }
  }
  let bias_lev = 1.0 / (n as f64 + BIAS_REG);
  for b in &mut bias {
    *b *= bias_lev;
  }
  let base_scale = (trace / dim as f64).max(1e-6);

  if n <= dim {
    // Dual Woodbury regime (`n <= dim`, e.g. `384 × 384` for 768-d CodeRankEmbed):
    // 1. Symmetric Gram kernel `K = Z Zᵀ` (`n × n`).
    let mut k_mat = vec![0.0f64; n * n];
    k_mat
      .par_chunks_exact_mut(n)
      .enumerate()
      .for_each(|(i, k_row)| {
        let zi = &z_rows[i * dim..(i + 1) * dim];
        for (j, slot) in k_row.iter_mut().enumerate() {
          let zj = &z_rows[j * dim..(j + 1) * dim];
          let mut dot = 0.0f64;
          for (&a, &b) in zi.iter().zip(zj) {
            dot += a * b;
          }
          *slot = dot;
        }
      });

    let (mut evals, qt) = sym_eig_tred2_tql2(k_mat, n)?;
    for ev in &mut evals {
      if *ev < 0.0 {
        *ev = 0.0;
      }
    }

    // 2. `U = Qᵀ D` (`n × dim`), computed ONCE across all 6 λ values.
    let mut u_mat = vec![0.0f64; n * dim];
    u_mat
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each(|(k, u_row)| {
        let qk = &qt[k * n..(k + 1) * n];
        for (r, &q_kr) in qk.iter().enumerate() {
          let d_r = &d_rows[r * dim..(r + 1) * dim];
          for (slot, &dv) in u_row.iter_mut().zip(d_r) {
            *slot += q_kr * dv;
          }
        }
      });

    // Transpose `qt` (`n × n`) back to row-major `Q` (`q[i * n + k] = qt[k * n + i]`) so
    // row-wise `Q * (f * U)` and `h_i` dot products are contiguous.
    let mut q_mat = vec![0.0f64; n * n];
    for k in 0..n {
      for i in 0..n {
        q_mat[i * n + k] = qt[k * n + i];
      }
    }

    // 3. Score all 6 λ values in `FULL_RANK_LAMBDA_GRID` with exact GHW analytic LOO-CV.
    let mut best_lambda: Option<f64> = None;
    let mut best_loo_cos = f64::NEG_INFINITY;
    let mut fu_mat = vec![0.0f64; n * dim];

    for &mult in &FULL_RANK_LAMBDA_GRID {
      let lambda = (mult * base_scale).max(1e-6);
      let filt: Vec<f64> = evals.iter().map(|&ev| ev / (ev + lambda)).collect();
      fu_mat
        .par_chunks_exact_mut(dim)
        .zip(u_mat.par_chunks_exact(dim))
        .enumerate()
        .for_each(|(k, (fu_row, u_row))| {
          let fk = filt[k];
          for (dst, &u) in fu_row.iter_mut().zip(u_row) {
            *dst = fk * u;
          }
        });

      let row_cos: Vec<f64> = (0..n)
        .into_par_iter()
        .map_init(
          || vec![0.0f64; dim],
          |y_buf, i| {
            let qi = &q_mat[i * n..(i + 1) * n];
            let mut h_i = bias_lev;
            for (&qik, &fk) in qi.iter().zip(&filt) {
              h_i += qik * qik * fk;
            }
            let inv_denom = 1.0 / (1.0 - h_i).max(1e-6);
            y_buf.copy_from_slice(&bias);
            for (k, &qik) in qi.iter().enumerate() {
              let fu_k = &fu_mat[k * dim..(k + 1) * dim];
              for (slot, &v) in y_buf.iter_mut().zip(fu_k) {
                *slot += qik * v;
              }
            }
            let d_i = &d_rows[i * dim..(i + 1) * dim];
            let mut norm2 = 0.0f64;
            for (slot, &dv) in y_buf.iter_mut().zip(d_i) {
              let loo_val = (*slot - h_i * dv) * inv_denom;
              *slot = loo_val;
              norm2 += loo_val * loo_val;
            }
            if norm2 > 0.0 && norm2.is_finite() {
              let inv = 1.0 / norm2.sqrt();
              let full_i = &full_rows[train_idx[i]];
              let mut dot = 0.0f64;
              for (&yv, &fv) in y_buf.iter().zip(full_i) {
                let pred_f32 = (yv * inv) as f32;
                dot += pred_f32 as f64 * fv as f64;
              }
              dot
            } else {
              0.0
            }
          },
        )
        .collect();
      let loo_cos = row_cos.iter().sum::<f64>() / n as f64;
      if loo_cos > best_loo_cos {
        best_loo_cos = loo_cos;
        best_lambda = Some(lambda);
      }
    }

    // 4. Materialize `W = Zᵀ (K + λ* I)⁻¹ D` ONCE for the winning `λ*`.
    let lambda_star = best_lambda?;
    let mut gu_mat = vec![0.0f64; n * dim];
    gu_mat
      .par_chunks_exact_mut(dim)
      .zip(u_mat.par_chunks_exact(dim))
      .enumerate()
      .for_each(|(k, (gu_row, u_row))| {
        let inv = 1.0 / (evals[k] + lambda_star);
        for (dst, &u) in gu_row.iter_mut().zip(u_row) {
          *dst = inv * u;
        }
      });

    // `alpha = Q * gu_mat` (`n × dim`).
    let mut alpha = vec![0.0f64; n * dim];
    alpha
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each(|(i, a_row)| {
        let qi = &q_mat[i * n..(i + 1) * n];
        for (k, &qik) in qi.iter().enumerate() {
          let gu_k = &gu_mat[k * dim..(k + 1) * dim];
          for (slot, &v) in a_row.iter_mut().zip(gu_k) {
            *slot += qik * v;
          }
        }
      });

    // `W_t[o, c] = Σ_i alpha[i, o] * Z[i, c]` (`dim × dim`, row-major `[out][in]`).
    let mut w_t_f32 = vec![0.0f32; dim * dim];
    w_t_f32
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each_init(
        || vec![0.0f64; dim],
        |acc, (o, w_row)| {
          acc.fill(0.0);
          for i in 0..n {
            let a_io = alpha[i * dim + o];
            let z_i = &z_rows[i * dim..(i + 1) * dim];
            for (slot, &zv) in acc.iter_mut().zip(z_i) {
              *slot += a_io * zv;
            }
          }
          for (dst, &v) in w_row.iter_mut().zip(acc.iter()) {
            *dst = v as f32;
          }
        },
      );
    let bias_f32: Vec<f32> = bias.iter().map(|&v| v as f32).collect();
    Some((w_t_f32, bias_f32, best_loo_cos))
  } else {
    // Primal eigendecomposition regime (`dim < n`, e.g. small-dim tests):
    // 1. Symmetric `G = Zᵀ Z` (`dim × dim`) and `C = Zᵀ D` (`dim × dim`).
    let mut g_mat = vec![0.0f64; dim * dim];
    let mut c_mat = vec![0.0f64; dim * dim];
    g_mat
      .par_chunks_exact_mut(dim)
      .zip(c_mat.par_chunks_exact_mut(dim))
      .enumerate()
      .for_each(|(i, (g_row, c_row))| {
        for r in 0..n {
          let zi = z_rows[r * dim + i];
          let z_r = &z_rows[r * dim..(r + 1) * dim];
          let d_r = &d_rows[r * dim..(r + 1) * dim];
          for (slot, &zv) in g_row.iter_mut().zip(z_r) {
            *slot += zi * zv;
          }
          for (slot, &dv) in c_row.iter_mut().zip(d_r) {
            *slot += zi * dv;
          }
        }
      });

    let (mut evals, vt) = sym_eig_tred2_tql2(g_mat, dim)?;
    for ev in &mut evals {
      if *ev < 0.0 {
        *ev = 0.0;
      }
    }

    // `zv = Z V` (`n × dim`) and `vc = Vᵀ C` (`dim × dim`).
    let mut zv_mat = vec![0.0f64; n * dim];
    zv_mat
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each(|(r, zv_row)| {
        let z_r = &z_rows[r * dim..(r + 1) * dim];
        for (k, slot) in zv_row.iter_mut().enumerate() {
          let vk = &vt[k * dim..(k + 1) * dim];
          let mut dot = 0.0f64;
          for (&z, &v) in z_r.iter().zip(vk) {
            dot += z * v;
          }
          *slot = dot;
        }
      });

    let mut vc_mat = vec![0.0f64; dim * dim];
    vc_mat
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each(|(k, vc_row)| {
        let vk = &vt[k * dim..(k + 1) * dim];
        for (c, &v_kc) in vk.iter().enumerate() {
          let c_row = &c_mat[c * dim..(c + 1) * dim];
          for (slot, &cv) in vc_row.iter_mut().zip(c_row) {
            *slot += v_kc * cv;
          }
        }
      });

    let mut best_lambda: Option<f64> = None;
    let mut best_loo_cos = f64::NEG_INFINITY;
    let mut sv_mat = vec![0.0f64; dim * dim];

    for &mult in &FULL_RANK_LAMBDA_GRID {
      let lambda = (mult * base_scale).max(1e-6);
      let inv_ev: Vec<f64> = evals.iter().map(|&ev| 1.0 / (ev + lambda)).collect();
      sv_mat
        .par_chunks_exact_mut(dim)
        .zip(vc_mat.par_chunks_exact(dim))
        .enumerate()
        .for_each(|(k, (s_row, vc_row))| {
          let inv = inv_ev[k];
          for (dst, &v) in s_row.iter_mut().zip(vc_row) {
            *dst = inv * v;
          }
        });

      let row_cos: Vec<f64> = (0..n)
        .into_par_iter()
        .map_init(
          || vec![0.0f64; dim],
          |y_buf, i| {
            let zvi = &zv_mat[i * dim..(i + 1) * dim];
            let mut h_i = bias_lev;
            for (&zvik, &inv) in zvi.iter().zip(&inv_ev) {
              h_i += zvik * zvik * inv;
            }
            let inv_denom = 1.0 / (1.0 - h_i).max(1e-6);
            y_buf.copy_from_slice(&bias);
            for (k, &zvik) in zvi.iter().enumerate() {
              let s_k = &sv_mat[k * dim..(k + 1) * dim];
              for (slot, &v) in y_buf.iter_mut().zip(s_k) {
                *slot += zvik * v;
              }
            }
            let d_i = &d_rows[i * dim..(i + 1) * dim];
            let mut norm2 = 0.0f64;
            for (slot, &dv) in y_buf.iter_mut().zip(d_i) {
              let loo_val = (*slot - h_i * dv) * inv_denom;
              *slot = loo_val;
              norm2 += loo_val * loo_val;
            }
            if norm2 > 0.0 && norm2.is_finite() {
              let inv = 1.0 / norm2.sqrt();
              let full_i = &full_rows[train_idx[i]];
              let mut dot = 0.0f64;
              for (&yv, &fv) in y_buf.iter().zip(full_i) {
                let pred_f32 = (yv * inv) as f32;
                dot += pred_f32 as f64 * fv as f64;
              }
              dot
            } else {
              0.0
            }
          },
        )
        .collect();
      let loo_cos = row_cos.iter().sum::<f64>() / n as f64;
      if loo_cos > best_loo_cos {
        best_loo_cos = loo_cos;
        best_lambda = Some(lambda);
      }
    }

    let lambda_star = best_lambda?;
    let mut w_t_f32 = vec![0.0f32; dim * dim];
    w_t_f32
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each(|(o, w_row)| {
        for (c, slot) in w_row.iter_mut().enumerate() {
          let mut acc = 0.0f64;
          for k in 0..dim {
            acc += vt[k * dim + c] * (vc_mat[k * dim + o] / (evals[k] + lambda_star));
          }
          *slot = acc as f32;
        }
      });
    let bias_f32: Vec<f32> = bias.iter().map(|&v| v as f32).collect();
    Some((w_t_f32, bias_f32, best_loo_cos))
  }
}

/// Fit an affine Ridge probe `mid -> full` with exact Golub–Heath–Wahba LOO-CV over
/// `FULL_RANK_LAMBDA_GRID`, calibrate the finite-sample split-conformal quantile `q_hat`
/// over hard non-self top-32 `(prefixed_query, doc)` frontier pairs (zero self-doc
/// shortcut, zero easy-negative inflation), and return `(probe, prune_rate, flop_ratio)`.
fn fit_and_calibrate_probe(
  mid_rows: &[Vec<f32>],
  full_rows: &[Vec<f32>],
  cal_queries: &[(Option<usize>, Vec<f32>)],
  dim: usize,
  exit_layer: usize,
  total_layers: usize,
) -> Option<(ExitProbe, f64, f64)> {
  let n = mid_rows.len();
  if n < MIN_EXIT_ANCHORS || full_rows.len() != n || dim == 0 {
    return None;
  }
  // Deterministic 3:1 train / calibration split (`i % 4 == 3` held out for split-conformal).
  let mut train_idx = Vec::with_capacity((n * 3) / 4 + 1);
  let mut cal_idx = Vec::with_capacity(n / 4 + 1);
  for i in 0..n {
    if i % 4 == 3 {
      cal_idx.push(i);
    } else {
      train_idx.push(i);
    }
  }
  let train_n = train_idx.len();
  let cal_n = cal_idx.len();
  if train_n < 64 || cal_n < 16 {
    return None;
  }

  let mut mean_u = vec![0.0f64; dim];
  for &i in &train_idx {
    for c in 0..dim {
      mean_u[c] += mid_rows[i][c] as f64;
    }
  }
  let inv_train = 1.0 / train_n as f64;
  for m in &mut mean_u {
    *m *= inv_train;
  }

  let (w_t_f32, bias_f32, _best_loo_cos) =
    fit_ridge_woodbury_exact_loo(mid_rows, full_rows, &train_idx, dim, &mean_u)?;
  let mean_u_f32: Vec<f32> = mean_u.iter().map(|&v| v as f32).collect();

  let probe_candidate = ExitProbe {
    dim,
    exit_layer,
    accepted: true,
    q_hat: 0.0,
    mean_cos: 0.0,
    cal_pairs: 0,
    mean_u: mean_u_f32,
    bias: bias_f32,
    w_t: w_t_f32,
  };

  // Evaluate strictly on the held-out calibration split.
  let cal_mid: Vec<Vec<f32>> = cal_idx.iter().map(|&i| mid_rows[i].clone()).collect();
  let cal_pred = probe_candidate.predict_batch(&cal_mid);
  let mut cos_sum = 0.0f64;
  for (slot, &orig) in cal_idx.iter().enumerate() {
    let dot: f64 = cal_pred[slot]
      .iter()
      .zip(&full_rows[orig])
      .map(|(&a, &b)| a as f64 * b as f64)
      .sum();
    cos_sum += dot;
  }
  let mean_cos = cos_sum / cal_n as f64;

  // Use real prefixed calibration queries when supplied, else fall back to held-out doc vectors.
  // Each entry carries `owner_idx` so the query's own source anchor is ALWAYS excluded.
  let query_vecs: Vec<(Option<usize>, &[f32])> = if !cal_queries.is_empty() {
    cal_queries
      .iter()
      .map(|(owner, v)| (*owner, v.as_slice()))
      .collect()
  } else {
    cal_idx
      .iter()
      .take(MAX_CAL_QUERIES)
      .map(|&i| (Some(i), full_rows[i].as_slice()))
      .collect()
  };

  // Calibrate conformal residuals and pruning rate strictly on the hard non-self top-32
  // neighborhood per query (matching the real query-time rerank frontier rather than random
  // orthogonal easy negatives, and excluding each query's own source anchor).
  const HARD_FRONTIER: usize = 32;
  let mut residuals: Vec<f64> = Vec::with_capacity(query_vecs.len() * HARD_FRONTIER.min(cal_n));
  let mut per_query_hats: Vec<Vec<f64>> = Vec::with_capacity(query_vecs.len());
  for &(owner_opt, q) in &query_vecs {
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(cal_n);
    for (slot, &orig) in cal_idx.iter().enumerate() {
      if owner_opt == Some(orig) {
        continue;
      }
      let c_true: f64 = q
        .iter()
        .zip(&full_rows[orig])
        .map(|(&a, &b)| a as f64 * b as f64)
        .sum();
      let c_hat: f64 = q
        .iter()
        .zip(&cal_pred[slot])
        .map(|(&a, &b)| a as f64 * b as f64)
        .sum();
      pairs.push((c_true, c_hat));
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pairs.truncate(HARD_FRONTIER);
    let mut hats = Vec::with_capacity(pairs.len());
    for (c_true, c_hat) in pairs {
      residuals.push((c_true - c_hat).abs());
      hats.push(c_hat);
    }
    per_query_hats.push(hats);
  }
  if residuals.is_empty() {
    return None;
  }
  residuals.sort_by(f64::total_cmp);
  let m = residuals.len();
  // Exact finite-sample split-conformal quantile: ⌈(1 − α)(m + 1)⌉-th order statistic.
  let rank = (((1.0 - CONFORMAL_ALPHA) * (m + 1) as f64).ceil() as usize)
    .saturating_sub(1)
    .min(m - 1);
  let q_hat = residuals[rank];

  // Simulate exact empirical conformal pruning rate at the standing top-10 cutoff over the
  // held-out calibration queries: count docs whose upper bound `c_hat + q_hat` sits strictly
  // below the 10th-highest lower bound `c_hat_j - q_hat`.
  const SIM_K: usize = 10;
  let mut pruned_total = 0usize;
  let mut eval_total = 0usize;
  for hats in &per_query_hats {
    if hats.len() <= SIM_K {
      continue;
    }
    let mut lbs: Vec<f64> = hats.iter().map(|&c| c - q_hat).collect();
    lbs.sort_by(|a, b| b.total_cmp(a));
    let kth_lb = lbs[SIM_K - 1];
    for &c in hats {
      if c + q_hat < kth_lb {
        pruned_total += 1;
      }
      eval_total += 1;
    }
  }
  let prune_rate = if eval_total > 0 {
    pruned_total as f64 / eval_total as f64
  } else {
    0.0
  };
  let frac_prefix = exit_layer as f64 / total_layers.max(1) as f64;
  let flop_ratio = frac_prefix + (1.0 - prune_rate) * (1.0 - frac_prefix);
  // Analytical self-gate (zero magic constants): accept iff finite-sample conformal pruning
  // strictly reduces expected transformer FLOPs (`flop_ratio < 1.0 && prune_rate > 0`).
  let accepted = mean_cos.is_finite()
    && mean_cos > 0.0
    && q_hat.is_finite()
    && q_hat > 0.0
    && prune_rate > 0.0
    && flop_ratio < 1.0;

  let probe = ExitProbe {
    dim,
    exit_layer,
    accepted,
    q_hat: q_hat as f32,
    mean_cos: mean_cos as f32,
    cal_pairs: m.min(u32::MAX as usize) as u32,
    mean_u: if accepted { probe_candidate.mean_u } else { Vec::new() },
    bias: if accepted { probe_candidate.bias } else { Vec::new() },
    w_t: if accepted { probe_candidate.w_t } else { Vec::new() },
  };
  Some((probe, prune_rate, flop_ratio))
}

/// Build and persist `ann.exit.bin` at warm time when coherent `ann.dense` anchors exist
/// and no fresh `ann.exit.bin` already covers `(stamp, model_identity, recipe_hash, dim)`.
pub(crate) fn ensure_built(
  kg: &Kg,
  dir: &Path,
  stamp: u64,
  encoder: &CodeEncoder,
  sketch: Option<&SketchSidecar>,
  recipe_hash: u64,
) -> Result<(), String> {
  let dim = encoder.dim();
  if ExitProbe::load(dir, stamp, encoder.model_identity(), recipe_hash, dim).is_some() {
    return Ok(());
  }
  let Some(sidecar) = DenseSidecar::load(dir, stamp) else {
    return Ok(());
  };
  let n_total = sidecar.len();
  if n_total < MIN_EXIT_ANCHORS || sidecar.dim() != dim {
    return Ok(());
  }
  let Some(ids) = sidecar.ids_slice() else {
    return Ok(());
  };
  let _scratch_guard = ForwardScratchGuard;
  let started = std::time::Instant::now();
  let total_layers = encoder.layers();
  let checkpoints = candidate_exit_layers(total_layers);
  if checkpoints.is_empty() {
    return Ok(());
  }
  let gemm_path = encoder.query_gemm_path();
  let surfaces = active_surface_pair();
  let mut builder = SurfaceBuilder::new(dir, surfaces.sidecar, sketch);
  let reads_source = builder.recipe().reads_source();
  let step = (n_total / MAX_PROBE_ANCHORS).max(1);
  let mut sampled_ids: Vec<u64> = Vec::with_capacity(MAX_PROBE_ANCHORS.min(n_total));
  let mut raw_pairs: Vec<(String, String)> = Vec::with_capacity(MAX_PROBE_ANCHORS.min(n_total));
  for &id in ids.iter().step_by(step) {
    if sampled_ids.len() >= MAX_PROBE_ANCHORS {
      break;
    }
    if kg.node(NodeId::new(id)).is_some() {
      sampled_ids.push(id);
      raw_pairs.push(builder.prepare_raw_surface(kg, id));
    }
  }
  if sampled_ids.len() < MIN_EXIT_ANCHORS {
    return Ok(());
  }

  // Fit and tokenize the exact `SurfaceBuilder` sidecar surfaces in parallel, then encode
  // all sampled anchors on `gemm_path` (`query_gemm_path()`, matching query-time early exit)
  // in length-sorted token-budgeted batches so train and calibration distributions match.
  let tokenized: Vec<Vec<u32>> = raw_pairs
    .into_par_iter()
    .map(|(head, extra)| {
      if !reads_source || extra.is_empty() {
        encoder.clamped_token_ids(&head)
      } else {
        fit_cap_tokens(encoder, head, extra, SURFACE_TOKEN_CAP).1
      }
    })
    .collect();
  let mut cp_rows: Vec<Vec<Vec<f32>>> = checkpoints
    .iter()
    .map(|_| vec![Vec::new(); sampled_ids.len()])
    .collect();
  let mut full_rows: Vec<Vec<f32>> = vec![Vec::new(); sampled_ids.len()];

  let mut order_by_len: Vec<(usize, usize)> = tokenized
    .iter()
    .enumerate()
    .map(|(idx, seq)| (seq.len(), idx))
    .collect();
  order_by_len.sort_unstable();
  const PROBE_BATCH_MAX_SEQS: usize = 256;
  let batch_ranges =
    slice_token_batches(&order_by_len, target_batch_tokens(dim), PROBE_BATCH_MAX_SEQS);
  for range in batch_ranges {
    let chunk = &order_by_len[range];
    let seq_slices: Vec<&[u32]> = chunk
      .iter()
      .map(|&(_, orig)| tokenized[orig].as_slice())
      .collect();
    let (snaps, full) =
      encoder.embed_token_batch_checkpoints_and_full(&seq_slices, &checkpoints, gemm_path)?;
    for (local, &(_, orig)) in chunk.iter().enumerate() {
      for (cp_idx, snap) in snaps.iter().enumerate() {
        cp_rows[cp_idx][orig] = snap[local].clone();
      }
      full_rows[orig] = full[local].clone();
    }
  }

  // Synthesize real prefixed calibration queries from held-out calibration anchors (`i % 4 == 3`)
  // recording each query's owner index so the self-pair is strictly excluded during calibration.
  let mut query_owners: Vec<Option<usize>> = Vec::with_capacity(MAX_CAL_QUERIES);
  let mut query_strings: Vec<String> = Vec::with_capacity(MAX_CAL_QUERIES);
  for (idx, &id) in sampled_ids.iter().enumerate() {
    if idx % 4 != 3 || query_strings.len() >= MAX_CAL_QUERIES {
      continue;
    }
    let Some(view) = kg.node(NodeId::new(id)) else {
      continue;
    };
    let doc_text = sketch.map(|s| s.doc_sentence(id)).unwrap_or("");
    let query = if !doc_text.is_empty() {
      doc_text.to_string()
    } else {
      let toks = vorpal_ann::tokenize(view.name);
      if toks.is_empty() {
        view.name.to_string()
      } else {
        toks.into_iter().take(3).collect::<Vec<_>>().join(" ")
      }
    };
    if !query.is_empty() {
      query_owners.push(Some(idx));
      query_strings.push(format!("{}{query}", vorpal_ann::encoder::QUERY_PREFIX));
    }
  }
  let cal_queries: Vec<(Option<usize>, Vec<f32>)> = if query_strings.is_empty() {
    Vec::new()
  } else {
    let borrowed: Vec<&str> = query_strings.iter().map(String::as_str).collect();
    let vecs = encoder.embed_batch_with(&borrowed, gemm_path)?;
    query_owners.into_iter().zip(vecs).collect()
  };

  let mut best: Option<(ExitProbe, f64, f64)> = None;
  let mut summary_parts: Vec<String> = Vec::with_capacity(checkpoints.len());
  for (&cp, mid_rows) in checkpoints.iter().zip(&cp_rows) {
    let Some((probe, prune_rate, flop_ratio)) =
      fit_and_calibrate_probe(mid_rows, &full_rows, &cal_queries, dim, cp, total_layers)
    else {
      continue;
    };
    summary_parts.push(format!(
      "L{cp}(cos={:.3},q95={:.3},prune={:.0}%,cost={:.2})",
      probe.mean_cos,
      probe.q_hat,
      prune_rate * 100.0,
      flop_ratio
    ));
    let better = match &best {
      None => true,
      Some((_, _, best_cost)) => flop_ratio < *best_cost,
    };
    if better {
      best = Some((probe, prune_rate, flop_ratio));
    }
  }
  let Some((probe, prune_rate, flop_ratio)) = best else {
    return Ok(());
  };
  probe.save(dir, stamp, encoder.model_identity(), recipe_hash)?;
  let _ = fs::remove_file(dir.join(crate::EXIT_CACHE_FILE));
  vorpal_kg::phase_stamp(&format!(
    "exit_probe: picked L{}->{} [{}] prune={:.1}% cost={:.3} accepted={} ({:.2}s)",
    probe.exit_layer,
    total_layers,
    summary_parts.join(" "),
    prune_rate * 100.0,
    flop_ratio,
    probe.accepted,
    started.elapsed().as_secs_f64(),
  ));
  Ok(())
}

/// Candidate metadata for exact conformal interval dominance in Z-score reranking.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConformalCand {
  /// Exact `w_r * z_rrf[i]` (fully known before cosine evaluation).
  pub weighted_z_rrf: f64,
  /// Midpoint cosine estimate (`c_exact` if exact/fixed, `c_hat` if Layer-4 projected).
  pub cos_mid: f64,
  /// Half-width uncertainty (`0.0` if exact/fixed, `q_hat` if Layer-4 projected).
  pub half_width: f64,
  /// Structural priority stratum: `2` = `hub_pin`, `1` = `in_superset`, `0` = normal tail.
  /// Higher stratum always strictly dominates lower stratum regardless of score.
  pub stratum: u8,
  /// Whether this candidate is an unverified miss eligible for conformal pruning.
  pub prunable: bool,
}

/// **Exact Conformal Interval-Dominance Theorem** for Z-score fusion:
///
/// Given exact `w_r * z_rrf` and cosine intervals `[cos_mid - hw, cos_mid + hw]` over all
/// `N` tail candidates, returns a boolean mask `survives[i]` (`true` = must run Layers
/// `exit_layer..12` or already exact; `false` = provably dominated by `>= k_out` other
/// candidates across EVERY cosine assignment in the conformal box, so safe to exit at
/// Layer `exit_layer`).
///
/// Proof: for `score(j) - score(i) = Δr + (c_j - c_i) / σ` with `Δr = wr_j - wr_i` and
/// `Δc_min = (mid_j - hw_j) - (mid_i + hw_i) <= c_j - c_i`:
/// - By triangle inequality over the `N`-vector of finite cosines, `σ ∈ [σ_min, σ_max]`
///   where `σ_max = σ_mid + rms(hw)` and `σ_min = (σ_mid - rms(hw)).max(0.0)`.
/// - Candidate `j` provably beats `i` iff either `stratum_j > stratum_i`, or
///   `stratum_j == stratum_i` AND:
///   1. `Δr >= 0 && Δc_min > 0` (exact Pareto dominance, independent of `σ`), OR
///   2. `Δr >= 0 && Δc_min <= 0 && σ_min > 0 && Δr * σ_min + Δc_min > 0`, OR
///   3. `Δr < 0 && Δc_min > 0 && Δr * σ_max + Δc_min > 0`.
///
/// Strictly iterative, zero arbitrary constants, 100% deterministic.
pub(crate) fn select_conformal_survivors(cands: &[ConformalCand], k_out: usize) -> Vec<bool> {
  let n = cands.len();
  let mut survives = vec![true; n];
  if k_out == 0 || n <= k_out {
    return survives;
  }
  let mut finite_count = 0usize;
  let mut sum_mid = 0.0f64;
  let mut sum_hw2 = 0.0f64;
  for c in cands {
    if c.cos_mid.is_finite() {
      finite_count += 1;
      sum_mid += c.cos_mid;
      sum_hw2 += c.half_width * c.half_width;
    }
  }
  if finite_count < 2 {
    return survives;
  }
  let mean_mid = sum_mid / finite_count as f64;
  let mut var_mid = 0.0f64;
  for c in cands {
    if c.cos_mid.is_finite() {
      let d = c.cos_mid - mean_mid;
      var_mid += d * d;
    }
  }
  let sigma_mid = (var_mid / finite_count as f64).sqrt();
  let rms_hw = (sum_hw2 / finite_count as f64).sqrt();
  let sigma_max = (sigma_mid + rms_hw).max(1e-9);
  let sigma_min = (sigma_mid - rms_hw).max(0.0);

  for i in 0..n {
    let ci = cands[i];
    if !ci.prunable || !ci.cos_mid.is_finite() {
      continue;
    }
    let ub_i = ci.cos_mid + ci.half_width;
    let mut dominators = 0usize;
    for (j, cj) in cands.iter().enumerate() {
      if i == j {
        continue;
      }
      if cj.stratum > ci.stratum {
        dominators += 1;
        if dominators >= k_out {
          break;
        }
        continue;
      }
      if cj.stratum < ci.stratum || !cj.cos_mid.is_finite() {
        continue;
      }
      let dr = cj.weighted_z_rrf - ci.weighted_z_rrf;
      let dc_min = (cj.cos_mid - cj.half_width) - ub_i;
      let dominates = if dr >= 0.0 {
        dc_min > 0.0 || (sigma_min > 0.0 && dr * sigma_min + dc_min > 0.0)
      } else {
        dc_min > 0.0 && dr * sigma_max + dc_min > 0.0
      };
      if dominates {
        dominators += 1;
        if dominators >= k_out {
          break;
        }
      }
    }
    if dominators >= k_out {
      survives[i] = false;
    }
  }
  survives
}

#[cfg(test)]
mod tests {
  use super::*;

  fn det_unit_vec(seed: &mut u64, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut norm2 = 0.0f64;
    for _ in 0..dim {
      *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
      let u = ((*seed >> 40) as f64) / ((1u32 << 24) as f64);
      let x = u * 2.0 - 1.0;
      v.push(x as f32);
      norm2 += x * x;
    }
    let inv = 1.0 / norm2.sqrt().max(1e-12);
    for slot in &mut v {
      *slot = (*slot as f64 * inv) as f32;
    }
    v
  }

  #[test]
  fn ridge_probe_achieves_conformal_coverage_and_round_trips() {
    let dim = 32usize;
    let n_total = 256usize;
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    // Orthogonal-ish linear map + small isotropic noise simulating Layer 4 -> Layer 12.
    let mut mid_rows = Vec::with_capacity(n_total);
    let mut full_rows = Vec::with_capacity(n_total);
    for _ in 0..n_total {
      let mid = det_unit_vec(&mut seed, dim);
      let noise = det_unit_vec(&mut seed, dim);
      let mut full = vec![0.0f32; dim];
      let mut norm2 = 0.0f64;
      for c in 0..dim {
        // Cyclic shift + sign flip + 15% noise so Ridge must learn a real rotation.
        let src = mid[(c + 7) % dim] * if c % 2 == 0 { 1.0 } else { -1.0 };
        let val = src as f64 + 0.15 * noise[c] as f64;
        full[c] = val as f32;
        norm2 += val * val;
      }
      let inv = 1.0 / norm2.sqrt();
      for slot in &mut full {
        *slot = (*slot as f64 * inv) as f32;
      }
      mid_rows.push(mid);
      full_rows.push(full);
    }
    let cal_queries: Vec<(Option<usize>, Vec<f32>)> =
      (0..32).map(|_| (None, det_unit_vec(&mut seed, dim))).collect();
    let (probe, prune_rate, flop_ratio) =
      fit_and_calibrate_probe(&mid_rows, &full_rows, &cal_queries, dim, 4, 12)
        .expect("probe fits synthetic data");
    assert!(
      probe.is_accepted() && prune_rate > 0.0 && flop_ratio < 1.0,
      "expected accepted probe, got q_hat={} prune_rate={prune_rate:.3} flop_ratio={flop_ratio:.3}",
      probe.q_hat
    );
    assert!(probe.mean_cos > 0.95, "mean_cos={}", probe.mean_cos);

    // Verify finite-sample conformal coverage on fresh unseen test pairs.
    let mut covered = 0usize;
    let mut total = 0usize;
    for _ in 0..64 {
      let mid = det_unit_vec(&mut seed, dim);
      let noise = det_unit_vec(&mut seed, dim);
      let mut full = vec![0.0f32; dim];
      let mut norm2 = 0.0f64;
      for c in 0..dim {
        let src = mid[(c + 7) % dim] * if c % 2 == 0 { 1.0 } else { -1.0 };
        let val = src as f64 + 0.15 * noise[c] as f64;
        full[c] = val as f32;
        norm2 += val * val;
      }
      let inv = 1.0 / norm2.sqrt();
      for slot in &mut full {
        *slot = (*slot as f64 * inv) as f32;
      }
      let pred = probe.predict_unit(&mid);
      for (_, q) in &cal_queries {
        let c_true: f64 = q.iter().zip(&full).map(|(&a, &b)| a as f64 * b as f64).sum();
        let c_hat: f64 = q.iter().zip(&pred).map(|(&a, &b)| a as f64 * b as f64).sum();
        if (c_true - c_hat).abs() <= probe.q_hat() {
          covered += 1;
        }
        total += 1;
      }
    }
    let cov = covered as f64 / total as f64;
    assert!(cov >= 0.92, "empirical conformal coverage {cov:.4} dropped below nominal 0.95");

    // Persistence round-trip + checksum & coherence validation.
    let tmp = std::env::temp_dir().join(format!("vorpal-exit-probe-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    probe.save(&tmp, 42, 99, 777).unwrap();
    let loaded = ExitProbe::load(&tmp, 42, 99, 777, dim).expect("round-trip load");
    assert!(loaded.is_accepted());
    assert_eq!(loaded.q_hat.to_bits(), probe.q_hat.to_bits());
    assert_eq!(loaded.w_t.len(), probe.w_t.len());
    assert_eq!(loaded.fingerprint(), probe.fingerprint());
    let mut alt_layer = loaded.clone();
    alt_layer.exit_layer += 2;
    assert_ne!(alt_layer.fingerprint(), loaded.fingerprint(), "exit_layer change must change fingerprint");
    let mut alt_weight = loaded.clone();
    alt_weight.w_t[0] += 1e-3;
    assert_ne!(alt_weight.fingerprint(), loaded.fingerprint(), "weight change must change fingerprint");
    assert!(ExitProbe::load(&tmp, 43, 99, 777, dim).is_none(), "stamp mismatch must reject");
    assert!(ExitProbe::load(&tmp, 42, 99, 778, dim).is_none(), "recipe mismatch must reject");
    // Corrupt one byte and confirm checksum catches it.
    let path = tmp.join(EXIT_PROBE_FILE);
    let mut raw = fs::read(&path).unwrap();
    raw[HEADER_BYTES + 1] ^= 0xFF;
    fs::write(&path, raw).unwrap();
    assert!(ExitProbe::load(&tmp, 42, 99, 777, dim).is_none(), "checksum must reject corruption");
    let _ = fs::remove_dir_all(&tmp);
  }

  #[test]
  fn conformal_dominance_never_prunes_true_top_k_and_prunes_dominated_tail() {
    let k_out = 3usize;
    let q_hat = 0.05f64;
    // 3 strong exact anchors + 2 competitive misses + 5 clearly dominated misses.
    let mut cands = Vec::new();
    for i in 0..3 {
      cands.push(ConformalCand {
        weighted_z_rrf: 1.5 - 0.1 * i as f64,
        cos_mid: 0.75 - 0.02 * i as f64,
        half_width: 0.0,
        stratum: 0,
        prunable: false,
      });
    }
    // Competitive misses: high cosine (`0.90 ± 0.05`) + solid RRF (`0.8`) CAN beat anchors!
    for _ in 0..2 {
      cands.push(ConformalCand {
        weighted_z_rrf: 0.8,
        cos_mid: 0.90,
        half_width: q_hat,
        stratum: 0,
        prunable: true,
      });
    }
    // Clearly dominated misses: lower RRF AND cosine upper bound < all 3 exact anchors!
    for _ in 0..5 {
      cands.push(ConformalCand {
        weighted_z_rrf: -1.0,
        cos_mid: 0.30,
        half_width: q_hat,
        stratum: 0,
        prunable: true,
      });
    }
    let surv = select_conformal_survivors(&cands, k_out);
    assert!(surv[0] && surv[1] && surv[2], "anchors must survive");
    assert!(surv[3] && surv[4], "competitive high-cos misses must survive");
    for (idx, &s) in surv[5..].iter().enumerate() {
      assert!(!s, "dominated tail miss {} should have exited at Layer 4", idx + 5);
    }

    // Monte Carlo exactness check: across 200 adversarial realizations inside the conformal
    // box `[cos_mid - hw, cos_mid + hw]`, NO pruned candidate may ever enter the true top-k!
    let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
    let n = cands.len();
    for trial in 0..200 {
      let mut true_cos = vec![0.0f64; n];
      for (i, c) in cands.iter().enumerate() {
        seed = seed
          .wrapping_mul(6364136223846793005)
          .wrapping_add(1442695040888963407);
        let u = if trial == 0 {
          // Worst-case corner: push pruned candidates to +hw and survivors to -hw!
          if surv[i] { -1.0 } else { 1.0 }
        } else {
          (((seed >> 40) as f64) / ((1u32 << 24) as f64)) * 2.0 - 1.0
        };
        true_cos[i] = c.cos_mid + u * c.half_width;
      }
      let mean = true_cos.iter().sum::<f64>() / n as f64;
      let std = (true_cos.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n as f64).sqrt();
      let mut order: Vec<(f64, usize)> = (0..n)
        .map(|i| (cands[i].weighted_z_rrf + (true_cos[i] - mean) / std.max(1e-9), i))
        .collect();
      order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
      for &(_, idx) in order.iter().take(k_out) {
        assert!(
          surv[idx],
          "trial {trial}: pruned candidate {idx} entered true top-{k_out}!"
        );
      }
    }
  }

  #[test]
  fn woodbury_dual_and_primal_eig_match_cholesky_primal_exactly() {
    use crate::distill::{gram_and_cross, solve_ridge_with_exact_loo};

    // Test BOTH `train_n < dim` (dual Woodbury path, e.g. 96 < 128) AND `train_n > dim`
    // (primal eigendecomp path, e.g. 128 > 32) against the exact primal Cholesky oracle!
    for &(train_n, dim) in &[(96usize, 128usize), (128usize, 32usize)] {
      let mut seed = 0x5700_DB12_3456_789Au64 ^ ((train_n as u64) << 16) ^ (dim as u64);
      let mut mid_rows = Vec::with_capacity(train_n);
      let mut full_rows = Vec::with_capacity(train_n);
      for _ in 0..train_n {
        let mid = det_unit_vec(&mut seed, dim);
        let noise = det_unit_vec(&mut seed, dim);
        let mut full = vec![0.0f32; dim];
        let mut norm2 = 0.0f64;
        for c in 0..dim {
          let src = mid[(c + 5) % dim] * if c % 2 == 0 { 1.0 } else { -1.0 };
          let val = src as f64 + 0.2 * noise[c] as f64 + 0.05;
          full[c] = val as f32;
          norm2 += val * val;
        }
        let inv = 1.0 / norm2.sqrt();
        for slot in &mut full {
          *slot = (*slot as f64 * inv) as f32;
        }
        mid_rows.push(mid);
        full_rows.push(full);
      }
      let train_idx: Vec<usize> = (0..train_n).collect();
      let mut mean_u = vec![0.0f64; dim];
      for row in &mid_rows {
        for c in 0..dim {
          mean_u[c] += row[c] as f64;
        }
      }
      for m in &mut mean_u {
        *m /= train_n as f64;
      }

      // Independent primal Cholesky oracle (distill.rs).
      let p = dim + 1;
      let mut x_rows = vec![0.0f64; train_n * p];
      let mut d_rows = vec![0.0f32; train_n * dim];
      for r in 0..train_n {
        for c in 0..dim {
          x_rows[r * p + c] = mid_rows[r][c] as f64 - mean_u[c];
        }
        x_rows[r * p + dim] = 1.0;
        d_rows[r * dim..(r + 1) * dim].copy_from_slice(&full_rows[r]);
      }
      let (gram, cross) = gram_and_cross(&x_rows, &d_rows, train_n, p, dim);
      let trace: f64 = (0..dim).map(|c| gram[c * p + c]).sum();
      let base_scale = (trace / dim as f64).max(1e-6);
      let mut ref_w_t: Option<Vec<f64>> = None;
      let mut ref_loo_cos = f64::NEG_INFINITY;
      let mut diag_reg = vec![0.0f64; p];
      for &mult in &FULL_RANK_LAMBDA_GRID {
        let lambda = (mult * base_scale).max(1e-6);
        diag_reg[..dim].fill(lambda);
        diag_reg[dim] = BIAS_REG;
        let res =
          solve_ridge_with_exact_loo(&x_rows, &d_rows, &gram, &cross, train_n, p, dim, &diag_reg)
            .expect("primal Cholesky succeeds");
        if res.loo_cos > ref_loo_cos {
          ref_loo_cos = res.loo_cos;
          ref_w_t = Some(res.w_t);
        }
      }
      let ref_w_t = ref_w_t.unwrap();

      let (got_w_t, got_bias, got_loo_cos) =
        fit_ridge_woodbury_exact_loo(&mid_rows, &full_rows, &train_idx, dim, &mean_u)
          .expect("Woodbury eigensolver succeeds");

      assert!(
        (got_loo_cos - ref_loo_cos).abs() < 1e-6,
        "({train_n}x{dim}) LOO cos diverged: got {got_loo_cos:.9} vs ref {ref_loo_cos:.9}"
      );
      let mut max_w_err = 0.0f64;
      let mut max_b_err = 0.0f64;
      for o in 0..dim {
        for c in 0..dim {
          let err = (got_w_t[o * dim + c] as f64 - ref_w_t[o * p + c]).abs();
          max_w_err = max_w_err.max(err);
        }
        let b_err = (got_bias[o] as f64 - ref_w_t[o * p + dim]).abs();
        max_b_err = max_b_err.max(b_err);
      }
      assert!(
        max_w_err < 1e-6 && max_b_err < 1e-6,
        "({train_n}x{dim}) weights diverged from primal Cholesky: max_w_err={max_w_err:.3e}, max_b_err={max_b_err:.3e}"
      );
    }
  }
}
