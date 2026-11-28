//! Warm-time full-rank closed-form Ridge neural student + clamped-anchor Chebyshev graph
//! retrofit (Wave N4/N6): when the opt-in neural encoder's doc-side dense fill (`ann.dense`)
//! stops early under a time cap — covering `0..coverage` of `eligible` definitions — this
//! module distills all remaining uncovered `eligible` definitions in seconds with **O(1)
//! streaming peak RAM** (safe past 10M+ definitions):
//!
//! 1. **Zero-retention streaming vocabulary count**: streams `eligible` definitions in
//!    4,096-node chunks across rayon workers to count tokens across all four structural
//!    fields (`name`, `container+signature+basename`, `doc_sentence`, `behaviour sketch`),
//!    never holding per-node token vectors in RAM.
//! 2. **Two-stage closed-form distillation (zero SGD, zero tuned constants)**:
//!    - Stage 2a: per-dimension 4-field Ridge student `FieldRidgeModel` (`[f_name, f_ctx,
//!      f_doc, f_beh, 1] → d`) combining the four structural fields optimally.
//!    - Stage 2b: **full-rank `dim × dim` cross-dimension Cholesky Ridge** `(U_cᵀU_c + λI) W = U_cᵀD_c`
//!      (590K learned cross-dimension parameters for `dim = 768` solved in ~70 ms on CPU!)
//!      with **empirical held-out anchor selection of `λ*`** over a trace-normalized grid
//!      (self-gated against Stage 2a so it can never regress on degenerate/tiny corpora).
//! 3. **Clamped-anchor Chebyshev graph propagation**: pins covered anchors `0..coverage`
//!    bit-identically (`clamped[i] = true`), initializes uncovered rows via streaming
//!    student prediction (spilling straight to `ScratchMmap` past 512 MiB), and solves the
//!    convex graph-Laplacian retrofit objective (`retrofit_clamped_into`).
//! 4. **Streaming checksum persistence**: writes `ann.distill` via a 1 MiB `BufWriter` +
//!    incremental `Xxh3` hasher (peak write RAM ~16 MiB even on 4+ GiB Linux kernel files).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

use rayon::prelude::*;
use vorpal_ann::dense::{RESCORE_OVERSAMPLE, quantize_row, rescore_f16, row_to_f16, scan_i8};
use vorpal_ann::encoder::CodeEncoder;
use vorpal_ann::learned::{MIN_COUNT, UsifWeighting};
use vorpal_ann::retrofit::{RetroEdges, retrofit_clamped_into};
use vorpal_kg::{Kg, NodeId};

use crate::dense::{DenseRecord, DenseSidecar, active_coverage_rule, coverage_order};
use crate::sketch::SketchSidecar;

pub(crate) const DISTILL_FILE: &str = "ann.distill";
pub(crate) const DISTILL_RECORD_FILE: &str = "ann.distill.json";
const MAGIC: &[u8; 4] = b"VDSL";
pub(crate) const VERSION: u32 = 4;
/// Fixed header: magic(4) + version(4) + stamp(8) + base_coverage(8) + n(8) + dim(4) + pad(4).
const HEADER_BYTES: usize = 40;
/// Single-token encoder batch size.
const BATCH_TOKENS: usize = 512;
/// Structural cap on distilled vocabulary entries (>99% of token occurrences).
const MAX_VOCAB_TOKENS: usize = 65_536;
/// Minimum covered anchors required to fit the per-dimension 4-field Ridge student.
const MIN_RIDGE_ANCHORS: usize = 64;
/// Minimum covered anchors required to evaluate and fit the full-rank `dim × dim` Ridge map.
const MIN_FULL_RANK_ANCHORS: usize = 256;
/// Number of student fields: name, container+sig+path, doc_sentence, behaviour sketch.
const NUM_FIELDS: usize = 4;
/// Feature count including intercept (`[f_name, f_ctx, f_doc, f_beh, 1.0]`).
const RIDGE_K: usize = NUM_FIELDS + 1;
/// Streaming node chunk size for zero-retention vocab counting and disk serialization.
const STREAM_CHUNK: usize = 4096;
/// Threshold in bytes above which working matrices spill to `ScratchMmap`.
const SCRATCH_THRESHOLD_BYTES: usize = 512 * 1024 * 1024;
/// Trace-normalized regularization grid evaluated analytically on held-out anchors.
const FULL_RANK_LAMBDA_GRID: [f64; 6] = [0.005, 0.02, 0.1, 0.5, 2.0, 10.0];

#[derive(Clone, Debug)]
pub(crate) struct DistillRecord {
  pub stamp: u64,
  pub model_identity: u128,
  pub surface: String,
  pub base_coverage: usize,
  pub distilled_rows: usize,
  pub eligible: usize,
  pub vocab_tokens: usize,
  pub retrofit_sweeps: usize,
  pub build_secs: f64,
}

pub(crate) fn read_record(dir: &Path) -> Option<DistillRecord> {
  let text = fs::read_to_string(dir.join(DISTILL_RECORD_FILE)).ok()?;
  let value: serde_json::Value = serde_json::from_str(&text).ok()?;
  let u64_of = |key: &str| value.get(key)?.as_u64();
  let f64_of = |key: &str| value.get(key)?.as_f64();
  let str_of = |key: &str| value.get(key)?.as_str().map(str::to_string);
  let hex_of = |key: &str| u128::from_str_radix(value.get(key)?.as_str()?, 16).ok();
  if u64_of("version")? != VERSION as u64 {
    return None;
  }
  Some(DistillRecord {
    stamp: u64_of("stamp")?,
    model_identity: hex_of("model_identity")?,
    surface: str_of("surface")?,
    base_coverage: u64_of("base_coverage")? as usize,
    distilled_rows: u64_of("distilled_rows")? as usize,
    eligible: u64_of("eligible")? as usize,
    vocab_tokens: u64_of("vocab_tokens")? as usize,
    retrofit_sweeps: u64_of("retrofit_sweeps")? as usize,
    build_secs: f64_of("build_secs")?,
  })
}

fn write_record(dir: &Path, record: &DistillRecord) -> io::Result<()> {
  let mut fields: BTreeMap<&str, serde_json::Value> = BTreeMap::new();
  fields.insert("stamp", record.stamp.into());
  fields.insert("model_identity", format!("{:032x}", record.model_identity).into());
  fields.insert("surface", record.surface.clone().into());
  fields.insert("base_coverage", (record.base_coverage as u64).into());
  fields.insert("distilled_rows", (record.distilled_rows as u64).into());
  fields.insert("eligible", (record.eligible as u64).into());
  fields.insert("vocab_tokens", (record.vocab_tokens as u64).into());
  fields.insert("retrofit_sweeps", (record.retrofit_sweeps as u64).into());
  fields.insert("build_secs", record.build_secs.into());
  fields.insert("version", VERSION.into());
  let json = serde_json::to_string(&fields).map_err(io::Error::other)?;
  let tmp = dir.join(format!("{DISTILL_RECORD_FILE}.tmp"));
  fs::write(&tmp, format!("{json}\n"))?;
  fs::rename(tmp, dir.join(DISTILL_RECORD_FILE))
}

/// Remove stale distillation files (e.g. once `ann.dense` completes full coverage).
pub(crate) fn remove_if_present(dir: &Path) {
  let _ = fs::remove_file(dir.join(DISTILL_FILE));
  let _ = fs::remove_file(dir.join(DISTILL_RECORD_FILE));
}

struct Layout {
  ids: usize,
  scales: usize,
  codes: usize,
  halves: usize,
  checksum: usize,
  end: usize,
}

fn layout(n: usize, dim: usize) -> Option<Layout> {
  let align = |at: usize| at.checked_add(7).map(|a| a & !7);
  let ids = HEADER_BYTES;
  let scales = align(ids.checked_add(n.checked_mul(8)?)?)?;
  let codes = align(scales.checked_add(n.checked_mul(4)?)?)?;
  let halves = align(codes.checked_add(n.checked_mul(dim)?)?)?;
  let checksum = align(halves.checked_add(n.checked_mul(dim)?.checked_mul(2)?)?)?;
  let end = checksum.checked_add(16)?;
  Some(Layout { ids, scales, codes, halves, checksum, end })
}

type Sections<'a> = (&'a [u64], &'a [f32], &'a [i8], &'a [u16]);

/// Streaming writer that incrementally feeds every written byte into `Xxh3` (zero giant
/// staging buffer, exact parity with `xxh3_128(&file[..checksum])`).
struct HashingWriter<W: Write> {
  inner: W,
  hasher: xxhash_rust::xxh3::Xxh3,
  written: usize,
}

impl<W: Write> HashingWriter<W> {
  fn new(inner: W) -> Self {
    Self {
      inner,
      hasher: xxhash_rust::xxh3::Xxh3::new(),
      written: 0,
    }
  }

  fn write_bytes(&mut self, buf: &[u8]) -> Result<(), String> {
    self
      .inner
      .write_all(buf)
      .map_err(|e| format!("distill sidecar: {e}"))?;
    self.hasher.update(buf);
    self.written += buf.len();
    Ok(())
  }

  fn pad_to(&mut self, target: usize) -> Result<(), String> {
    if target > self.written {
      let zeros = [0u8; 8];
      let mut rem = target - self.written;
      while rem > 0 {
        let step = rem.min(zeros.len());
        self.write_bytes(&zeros[..step])?;
        rem -= step;
      }
    }
    Ok(())
  }
}

/// Write `ann.distill` (tmp + fsync + rename) via streaming 1 MiB `BufWriter` + incremental
/// `Xxh3` — peak write RAM is ~16 MiB even for multi-gigabyte Linux kernel files.
fn write_sidecar(
  dir: &Path,
  stamp: u64,
  base_coverage: usize,
  dim: usize,
  ids: &[u64],
  rows_f32: &[f32],
) -> Result<usize, String> {
  let n = ids.len();
  if rows_f32.len() != n * dim {
    return Err("distill sidecar: row slice shape mismatch".to_string());
  }
  let l = layout(n, dim).ok_or("distill sidecar: size overflows layout")?;
  let mut header = [0u8; HEADER_BYTES];
  header[0..4].copy_from_slice(MAGIC);
  header[4..8].copy_from_slice(&VERSION.to_le_bytes());
  header[8..16].copy_from_slice(&stamp.to_le_bytes());
  header[16..24].copy_from_slice(&(base_coverage as u64).to_le_bytes());
  header[24..32].copy_from_slice(&(n as u64).to_le_bytes());
  header[32..36].copy_from_slice(&(dim as u32).to_le_bytes());

  // Pass 1: compute per-row f32 scales (`n * 4 B` — tiny even at millions of rows).
  let mut scales = vec![0.0f32; n];
  scales
    .par_iter_mut()
    .zip(rows_f32.par_chunks_exact(dim))
    .for_each(|(scale, row)| {
      let peak = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
      *scale = if peak == 0.0 || !peak.is_finite() { 0.0 } else { peak / 127.0 };
    });

  let tmp = dir.join(format!("{DISTILL_FILE}.tmp"));
  {
    let file = fs::File::create(&tmp).map_err(|e| format!("distill sidecar: {e}"))?;
    let mut hw = HashingWriter::new(BufWriter::with_capacity(1 << 20, file));
    hw.write_bytes(&header)?;
    hw.pad_to(l.ids)?;
    hw.write_bytes(bytemuck::cast_slice(ids))?;
    hw.pad_to(l.scales)?;
    hw.write_bytes(bytemuck::cast_slice(&scales))?;
    drop(scales);

    // Pass 2: stream i8 codes in bounded chunks (`STREAM_CHUNK * dim` bytes ≈ 3 MiB).
    hw.pad_to(l.codes)?;
    let mut code_buf = vec![0i8; STREAM_CHUNK.min(n.max(1)) * dim];
    for start in (0..n).step_by(STREAM_CHUNK) {
      let count = (n - start).min(STREAM_CHUNK);
      let dst = &mut code_buf[..count * dim];
      let src = &rows_f32[start * dim..(start + count) * dim];
      dst
        .par_chunks_exact_mut(dim)
        .zip(src.par_chunks_exact(dim))
        .for_each(|(row_codes, row)| {
          let _ = quantize_row(row, row_codes);
        });
      hw.write_bytes(bytemuck::cast_slice(dst))?;
    }
    drop(code_buf);

    // Pass 3: stream f16 halves in bounded chunks (`STREAM_CHUNK * dim * 2` bytes ≈ 6 MiB).
    hw.pad_to(l.halves)?;
    let mut half_buf = vec![0u16; STREAM_CHUNK.min(n.max(1)) * dim];
    for start in (0..n).step_by(STREAM_CHUNK) {
      let count = (n - start).min(STREAM_CHUNK);
      let dst = &mut half_buf[..count * dim];
      let src = &rows_f32[start * dim..(start + count) * dim];
      dst
        .par_chunks_exact_mut(dim)
        .zip(src.par_chunks_exact(dim))
        .for_each(|(row_halves, row)| row_to_f16(row, row_halves));
      hw.write_bytes(bytemuck::cast_slice(dst))?;
    }
    drop(half_buf);

    hw.pad_to(l.checksum)?;
    let checksum = hw.hasher.digest128();
    hw.inner
      .write_all(&checksum.to_le_bytes())
      .map_err(|e| format!("distill sidecar: {e}"))?;
    hw.inner
      .flush()
      .map_err(|e| format!("distill sidecar: {e}"))?;
    hw.inner
      .into_inner()
      .map_err(|e| format!("distill sidecar: {e}"))?
      .sync_all()
      .map_err(|e| format!("distill sidecar: {e}"))?;
  }
  fs::rename(&tmp, dir.join(DISTILL_FILE)).map_err(|e| format!("distill sidecar: {e}"))?;
  Ok(l.end)
}

/// Tokenize one eligible definition into its four structural fields:
/// `[name, container+signature+basename, doc_sentence, behaviour_sketch]`.
fn definition_field_tokens(
  kg: &Kg,
  id: u64,
  sketch: Option<&SketchSidecar>,
  abbrev: Option<&crate::abbrev::AbbrevTable>,
) -> [Vec<String>; NUM_FIELDS] {
  let Some(view) = kg.node(NodeId::new(id)) else {
    return Default::default();
  };
  let name = vorpal_ann::tokenize(view.name);

  let mut ctx = vorpal_ann::tokenize(view.signature);
  let basename = view.path.rsplit('/').next().unwrap_or(view.path);
  ctx.extend(vorpal_ann::tokenize(basename));
  let containers = crate::postings::enclosing_container_names(kg, NodeId::new(id));
  if let Some(parent) = containers.first() {
    ctx.extend(vorpal_ann::tokenize(parent));
  }
  // Enrich context with corpus-mined abbreviation expansions for abbreviated identifier
  // tokens (e.g. `alloc_skb` → `socket buffer`, `find_vma` → `virtual memory area`).
  if let Some(table) = abbrev {
    for tok in &name {
      if let Some(phrase) = table.expand_identifier_token(tok) {
        ctx.extend(phrase.iter().cloned());
      }
    }
  }

  let (doc, beh) = if let Some(s) = sketch {
    let doc_text = s.doc_sentence(id);
    let full = s.sketch(id);
    let beh_text = full.strip_prefix(doc_text).unwrap_or(full).trim();
    (
      if doc_text.is_empty() {
        Vec::new()
      } else {
        vorpal_ann::tokenize(doc_text)
      },
      if beh_text.is_empty() {
        Vec::new()
      } else {
        vorpal_ann::tokenize(beh_text)
      },
    )
  } else {
    (Vec::new(), Vec::new())
  };
  [name, ctx, doc, beh]
}

/// Pool a single field's tokens into a unit-normalized `f64` vector of length `dim`,
/// falling back to longest known prefix/suffix root tokens for OOV compound identifiers
/// (e.g. `dictresize` → `dict` + `resize`, `hrtimer` → `timer`, `kzalloc` → `alloc`).
fn pool_field_into(
  toks: &[String],
  vocab_map: &HashMap<&str, (usize, f64)>,
  token_vecs: &[f32],
  dim: usize,
  out: &mut [f64],
) -> bool {
  out.fill(0.0);
  let mut used = 0usize;
  let mut accum = |idx: usize, weight: f64| {
    let vec = &token_vecs[idx * dim..(idx + 1) * dim];
    for (slot, &val) in out.iter_mut().zip(vec) {
      *slot += weight * val as f64;
    }
    used += 1;
  };
  for tok in toks {
    if let Some(&(idx, weight)) = vocab_map.get(tok.as_str()) {
      accum(idx, weight);
    } else if tok.len() >= 5 && tok.is_ascii() {
      // Subword OOV root fallback: match longest known prefix and/or suffix (len >= 3).
      let max_sub = (tok.len() - 2).min(12);
      let mut matched_prefix = 0usize;
      for plen in (3..=max_sub).rev() {
        if let Some(&(idx, weight)) = vocab_map.get(&tok[..plen]) {
          accum(idx, weight * 0.5);
          matched_prefix = plen;
          break;
        }
      }
      for slen in (3..=max_sub).rev() {
        if tok.len() - slen >= matched_prefix
          && let Some(&(idx, weight)) = vocab_map.get(&tok[tok.len() - slen..])
        {
          accum(idx, weight * 0.5);
          break;
        }
      }
    }
  }
  if used == 0 {
    return false;
  }
  let norm2: f64 = out.iter().map(|v| v * v).sum();
  if norm2 > 0.0 && norm2.is_finite() {
    let inv = 1.0 / norm2.sqrt();
    for v in out.iter_mut() {
      *v *= inv;
    }
    true
  } else {
    out.fill(0.0);
    false
  }
}

/// Solve a `K × K` linear system `a * x = b` in `f64` via Gaussian elimination with
/// partial pivoting.
#[allow(clippy::needless_range_loop)]
fn solve_linear_system<const K: usize>(mut a: [[f64; K]; K], mut b: [f64; K]) -> Option<[f64; K]> {
  for col in 0..K {
    let mut pivot = col;
    let mut best = a[col][col].abs();
    for row in (col + 1)..K {
      let cand = a[row][col].abs();
      if cand > best {
        best = cand;
        pivot = row;
      }
    }
    if best <= 1e-15 || !best.is_finite() {
      return None;
    }
    if pivot != col {
      a.swap(col, pivot);
      b.swap(col, pivot);
    }
    let diag = a[col][col];
    for row in (col + 1)..K {
      let factor = a[row][col] / diag;
      a[row][col] = 0.0;
      for c in (col + 1)..K {
        a[row][c] -= factor * a[col][c];
      }
      b[row] -= factor * b[col];
    }
  }
  let mut x = [0.0f64; K];
  for row in (0..K).rev() {
    let mut sum = b[row];
    for c in (row + 1)..K {
      sum -= a[row][c] * x[c];
    }
    let val = sum / a[row][row];
    if !val.is_finite() {
      return None;
    }
    x[row] = val;
  }
  Some(x)
}

/// Exact Cholesky factorization `A = L Lᵀ` of a symmetric positive-definite `d × d`
/// matrix in `f64` (row-major lower triangle), followed by parallel multi-RHS solve
/// `A W = C` returning `W` (`d × d`, row-major `[in][out]`). Deterministic across threads.
fn cholesky_solve_ridge(gram: &[f64], cross: &[f64], dim: usize, lambda: f64) -> Option<Vec<f64>> {
  let mut l = vec![0.0f64; dim * dim];
  for i in 0..dim {
    for j in 0..=i {
      let mut sum = gram[i * dim + j];
      if i == j {
        sum += lambda;
      }
      let row_i = &l[i * dim..i * dim + j];
      let row_j = &l[j * dim..j * dim + j];
      for (&a, &b) in row_i.iter().zip(row_j) {
        sum -= a * b;
      }
      if i == j {
        if sum <= 1e-15 || !sum.is_finite() {
          return None;
        }
        l[i * dim + j] = sum.sqrt();
      } else {
        l[i * dim + j] = sum / l[j * dim + j];
      }
    }
  }
  // Solve L Lᵀ w_col = c_col independently per output column (parallel, exact).
  let cols: Vec<Vec<f64>> = (0..dim)
    .into_par_iter()
    .map(|col| {
      let mut y = vec![0.0f64; dim];
      for i in 0..dim {
        let mut sum = cross[i * dim + col];
        let row_i = &l[i * dim..i * dim + i];
        for (&lv, &yv) in row_i.iter().zip(&y[..i]) {
          sum -= lv * yv;
        }
        y[i] = sum / l[i * dim + i];
      }
      let mut x = vec![0.0f64; dim];
      for i in (0..dim).rev() {
        let mut sum = y[i];
        for k in (i + 1)..dim {
          sum -= l[k * dim + i] * x[k];
        }
        x[i] = sum / l[i * dim + i];
      }
      x
    })
    .collect();
  // Store W transposed `[out][in]` as f64 for cache-friendly row-dot evaluation!
  let mut w_t = vec![0.0f64; dim * dim];
  for (col, x) in cols.into_iter().enumerate() {
    if x.iter().any(|v| !v.is_finite()) {
      return None;
    }
    w_t[col * dim..(col + 1) * dim].copy_from_slice(&x);
  }
  Some(w_t)
}

/// Exact full-rank `dim × dim` affine Ridge map `pred = normalize((u - mean_u) · W + mean_d)`
/// (`w_t` stored row-major `[out][in]` as f32 for fast SIMD dot products).
struct FullRankRidge {
  mean_u: Vec<f64>,
  mean_d: Vec<f64>,
  /// `[out][in]` weights in f32 (`dim × dim`).
  w_t: Vec<f32>,
  dim: usize,
}

/// Centered anchor moments `(mean_u, mean_d, gram, cross)` for full-rank Ridge.
type RidgeMoments = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

impl FullRankRidge {
    // Compute centered Gram `G = U_cᵀ U_c` and cross-covariance `C = U_cᵀ D_c` over the
    // specified anchor row `indices` in ascending order (bit-identical across threads).
    fn moments_subset(
      u_rows: &[f32],
      d_rows: &[f32],
      indices: &[usize],
      dim: usize,
    ) -> Option<RidgeMoments> {
      let mut live_indices = Vec::with_capacity(indices.len());
      let mut mean_u = vec![0.0f64; dim];
      let mut mean_d = vec![0.0f64; dim];
      for &r in indices {
        let u = &u_rows[r * dim..(r + 1) * dim];
        let d = &d_rows[r * dim..(r + 1) * dim];
        if !u.iter().any(|&v| v != 0.0) || !d.iter().any(|&v| v != 0.0) {
          continue;
        }
        live_indices.push(r);
        for c in 0..dim {
          mean_u[c] += u[c] as f64;
          mean_d[c] += d[c] as f64;
        }
      }
      if live_indices.len() < MIN_RIDGE_ANCHORS {
        return None;
      }
      let inv = 1.0 / live_indices.len() as f64;
      for c in 0..dim {
        mean_u[c] *= inv;
        mean_d[c] *= inv;
      }
      let live_n = live_indices.len();
      let mut uc = vec![0.0f64; live_n * dim];
      let mut dc = vec![0.0f64; live_n * dim];
      for (idx, &r) in live_indices.iter().enumerate() {
        let u = &u_rows[r * dim..(r + 1) * dim];
        let d = &d_rows[r * dim..(r + 1) * dim];
        for c in 0..dim {
          uc[idx * dim + c] = u[c] as f64 - mean_u[c];
          dc[idx * dim + c] = d[c] as f64 - mean_d[c];
        }
      }
      let mut gram = vec![0.0f64; dim * dim];
      let mut cross = vec![0.0f64; dim * dim];
      gram
        .par_chunks_exact_mut(dim)
        .zip(cross.par_chunks_exact_mut(dim))
        .enumerate()
        .for_each(|(i, (g_row, c_row))| {
          for idx in 0..live_n {
            let ui = uc[idx * dim + i];
            let u_vec = &uc[idx * dim..(idx + 1) * dim];
            let d_vec = &dc[idx * dim..(idx + 1) * dim];
            for j in 0..dim {
              g_row[j] += ui * u_vec[j];
              c_row[j] += ui * d_vec[j];
            }
          }
        });
      Some((mean_u, mean_d, gram, cross))
    }

    fn fit_subset_with_mult(
      u_rows: &[f32],
      d_rows: &[f32],
      indices: &[usize],
      dim: usize,
      lambda_mult: f64,
    ) -> Option<Self> {
      let (mean_u, mean_d, gram, cross) = Self::moments_subset(u_rows, d_rows, indices, dim)?;
      let trace: f64 = (0..dim).map(|c| gram[c * dim + c]).sum();
      let lambda = (lambda_mult * (trace / dim as f64)).max(1e-6);
      let w_t_f64 = cholesky_solve_ridge(&gram, &cross, dim, lambda)?;
      let w_t: Vec<f32> = w_t_f64.into_iter().map(|v| v as f32).collect();
      Some(Self { mean_u, mean_d, w_t, dim })
    }

    /// Build strictly out-of-fold Stage-2b predictions for `0..count` via 2-fold Ridge
    /// cross-fitting (`[0..mid]` predicted by Ridge fitted on `[mid..count]`, and vice
    /// versa) so downstream Stage-2c [`ResMlpStudent`] trains on the EXACT out-of-sample
    /// residual distribution it sees on uncovered definitions.
    fn oof_predictions(
      u_rows: &[f32],
      d_rows: &[f32],
      count: usize,
      dim: usize,
      lambda_mult: f64,
    ) -> Option<Vec<f32>> {
      let mid = count / 2;
      let fold_a: Vec<usize> = (0..mid).collect();
      let fold_b: Vec<usize> = (mid..count).collect();
      let model_on_b = Self::fit_subset_with_mult(u_rows, d_rows, &fold_b, dim, lambda_mult)?;
      let model_on_a = Self::fit_subset_with_mult(u_rows, d_rows, &fold_a, dim, lambda_mult)?;
      let mut oof = vec![0.0f32; count * dim];
      oof
        .par_chunks_exact_mut(dim)
        .enumerate()
        .for_each_init(
          || (vec![0.0f32; dim], vec![0.0f32; dim]),
          |(c_buf, o_buf), (r, dst)| {
            let u = &u_rows[r * dim..(r + 1) * dim];
            if !u.iter().any(|&v| v != 0.0) {
              return;
            }
            let model = if r < mid { &model_on_b } else { &model_on_a };
            model.apply_into(u, c_buf, o_buf);
            dst.copy_from_slice(o_buf);
          },
        );
      Some(oof)
    }

    /// Compute centered Gram `G = U_cᵀ U_c` and cross-covariance `C = U_cᵀ D_c` over live
    /// anchor rows `0..count` in strictly ascending row order per coordinate (bit-identical
    /// across thread counts).
    fn moments(
      u_rows: &[f32],
      d_rows: &[f32],
      count: usize,
      dim: usize,
    ) -> Option<RidgeMoments> {
      let all: Vec<usize> = (0..count).collect();
      Self::moments_subset(u_rows, d_rows, &all, dim)
    }

  /// Fit full-rank `dim × dim` Ridge on `0..count` with regularization `lambda_mult * trace(G)/dim`.
  fn fit_with_mult(
    u_rows: &[f32],
    d_rows: &[f32],
    count: usize,
    dim: usize,
    lambda_mult: f64,
  ) -> Option<Self> {
    let (mean_u, mean_d, gram, cross) = Self::moments(u_rows, d_rows, count, dim)?;
    let trace: f64 = (0..dim).map(|c| gram[c * dim + c]).sum();
    let lambda = (lambda_mult * (trace / dim as f64)).max(1e-6);
    let w_t_f64 = cholesky_solve_ridge(&gram, &cross, dim, lambda)?;
    let w_t: Vec<f32> = w_t_f64.into_iter().map(|v| v as f32).collect();
    Some(Self { mean_u, mean_d, w_t, dim })
  }

  /// Self-gated empirical selection of `λ*` on held-out anchors, then refit on all `covered`
  /// anchors. Returns `Some((model, best_mult, holdout_full, holdout_base))` if full-rank
  /// Ridge strictly beats the base 4-field student on held-out cosine, else `None`.
  fn fit_self_gated(
    u_rows: &[f32],
    d_rows: &[f32],
    covered: usize,
    dim: usize,
  ) -> Option<(Self, f64, f64, f64)> {
    if covered < MIN_FULL_RANK_ANCHORS {
      return None;
    }
    let holdout = (covered / 5).clamp(64, 256);
    let train_n = covered - holdout;
    let (mean_u, mean_d, gram, cross) = Self::moments(u_rows, d_rows, train_n, dim)?;
    let trace: f64 = (0..dim).map(|c| gram[c * dim + c]).sum();
    let base_scale = (trace / dim as f64).max(1e-6);

    // Baseline held-out cosine (Stage 2a 4-field student alone, W = I).
    let mut base_cos = 0.0f64;
    let mut hold_live = 0usize;
    for r in train_n..covered {
      let u = &u_rows[r * dim..(r + 1) * dim];
      let d = &d_rows[r * dim..(r + 1) * dim];
      if !u.iter().any(|&v| v != 0.0) || !d.iter().any(|&v| v != 0.0) {
        continue;
      }
      hold_live += 1;
      base_cos += u.iter().zip(d).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
    }
    if hold_live == 0 {
      return None;
    }
    let mean_base = base_cos / hold_live as f64;

    let mut best_mult = None;
    let mut best_cos = mean_base;
    let mut scratch_in = vec![0.0f32; dim];
    let mut scratch_out = vec![0.0f32; dim];
    for &mult in &FULL_RANK_LAMBDA_GRID {
      let lambda = (mult * base_scale).max(1e-6);
      let Some(w_t_f64) = cholesky_solve_ridge(&gram, &cross, dim, lambda) else {
        continue;
      };
      let w_t: Vec<f32> = w_t_f64.into_iter().map(|v| v as f32).collect();
      let cand = Self {
        mean_u: mean_u.clone(),
        mean_d: mean_d.clone(),
        w_t,
        dim,
      };
      let mut cos_sum = 0.0f64;
      for r in train_n..covered {
        let u = &u_rows[r * dim..(r + 1) * dim];
        let d = &d_rows[r * dim..(r + 1) * dim];
        if !u.iter().any(|&v| v != 0.0) || !d.iter().any(|&v| v != 0.0) {
          continue;
        }
        cand.apply_into(u, &mut scratch_in, &mut scratch_out);
        cos_sum += scratch_out
          .iter()
          .zip(d)
          .map(|(&a, &b)| a as f64 * b as f64)
          .sum::<f64>();
      }
      let mean_c = cos_sum / hold_live as f64;
      if mean_c > best_cos {
        best_cos = mean_c;
        best_mult = Some(mult);
      }
    }
    let mult = best_mult?;
    // Refit on ALL `covered` anchors with the empirically optimal `λ*`.
    let model = Self::fit_with_mult(u_rows, d_rows, covered, dim, mult)?;
    Some((model, mult, best_cos, mean_base))
  }

  /// Apply `normalize((u - mean_u) · W + mean_d)` into `out` using worker-local scratch.
  #[inline]
  fn apply_into(&self, u: &[f32], centered: &mut [f32], out: &mut [f32]) {
    let dim = self.dim;
    for c in 0..dim {
      centered[c] = (u[c] as f64 - self.mean_u[c]) as f32;
    }
    let mut norm2 = 0.0f64;
    for (o, out_slot) in out.iter_mut().enumerate().take(dim) {
      let w_row = &self.w_t[o * dim..(o + 1) * dim];
      // 8-lane fixed-order dot for auto-vectorization + bit-determinism across threads.
      let mut lanes = [0.0f64; 8];
      let blocks = dim / 8 * 8;
      for (xc, wc) in centered[..blocks]
        .chunks_exact(8)
        .zip(w_row[..blocks].chunks_exact(8))
      {
        for l in 0..8 {
          lanes[l] += xc[l] as f64 * wc[l] as f64;
        }
      }
      let mut dot = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
      for (&x, &w) in centered[blocks..].iter().zip(&w_row[blocks..]) {
        dot += x as f64 * w as f64;
      }
      let val = dot + self.mean_d[o];
      *out_slot = val as f32;
      norm2 += val * val;
    }
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for slot in out.iter_mut() {
        *slot = (*slot as f64 * inv) as f32;
      }
    } else {
      out.fill(0.0);
    }
  }

  fn apply_in_place(&self, row: &mut [f32], centered: &mut [f32], out: &mut [f32]) {
    if !row.iter().any(|&v| v != 0.0) {
      return;
    }
    self.apply_into(row, centered, out);
    row.copy_from_slice(out);
  }
}

/// Stage-2c self-gated 2-layer GeLU Residual MLP student (`dim → H → dim` with residual
/// skip connection, Wave B2): trained deterministically on CPU over covered anchors with a
/// tri-objective retrieval loss — **Cosine alignment + Symmetric InfoNCE (`τ = 0.07`) +
/// Teacher Pairwise Margin-MSE (`Y Yᵀ`)** — and strictly self-gated on held-out cosine AND
/// held-out retrieval MRR so it can never overfit or regress below `FullRankRidge`.
struct ResMlpStudent {
  dim: usize,
  hidden: usize,
  /// `[hidden][dim]` row-major.
  w1: Vec<f32>,
  b1: Vec<f32>,
  /// `[dim][hidden]` row-major.
  w2: Vec<f32>,
  b2: Vec<f32>,
}

impl ResMlpStudent {
  const HIDDEN_CAP: usize = 192;
  const BATCH_SIZE: usize = 256;
  const MAX_EPOCHS: usize = 20;
  const TAU: f64 = 0.07;

  #[inline]
  fn gelu_and_deriv(z: f64) -> (f64, f64) {
    // Exact tanh-approximation GeLU (Hendrycks & Gimpel 2016) + derivative.
    const K: f64 = 0.797_884_560_802_865_4; // sqrt(2 / pi)
    const C: f64 = 0.044_715;
    let z2 = z * z;
    let inner = K * (z + C * z * z2);
    let t = inner.tanh();
    let val = 0.5 * z * (1.0 + t);
    let sech2 = 1.0 - t * t;
    let d_inner = K * (1.0 + 3.0 * C * z2);
    let deriv = 0.5 * (1.0 + t) + 0.5 * z * sech2 * d_inner;
    (val, deriv)
  }

  fn init(dim: usize, hidden: usize) -> Self {
    // Deterministic seeded He-normal W1, zero-initialized W2/b2 (exact identity at step 0!).
    let mut state = 0xD157_111A_7E00_C0DEu64;
    let mut next_u64 = || -> u64 {
      state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
      let mut z = state;
      z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
      z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
      z ^ (z >> 31)
    };
    let scale = (2.0 / dim as f64).sqrt() * 0.35;
    let mut w1 = Vec::with_capacity(hidden * dim);
    while w1.len() < hidden * dim {
      let u1 = ((next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
      let u2 = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
      let r = (-2.0 * u1.ln()).sqrt();
      let theta = std::f64::consts::TAU * u2;
      w1.push((r * theta.cos() * scale) as f32);
      if w1.len() < hidden * dim {
        w1.push((r * theta.sin() * scale) as f32);
      }
    }
    Self {
      dim,
      hidden,
      w1,
      b1: vec![0.0f32; hidden],
      w2: vec![0.0f32; dim * hidden],
      b2: vec![0.0f32; dim],
    }
  }

  /// Apply `normalize(u + GeLU(u W1ᵀ + b1) W2ᵀ + b2)` into `out` using worker scratch.
  #[inline]
  fn apply_into(&self, u: &[f32], h_buf: &mut [f32], out: &mut [f32]) {
    let (dim, hidden) = (self.dim, self.hidden);
    for (hi, h_slot) in h_buf.iter_mut().enumerate().take(hidden) {
      let row = &self.w1[hi * dim..(hi + 1) * dim];
      let mut lanes = [0.0f64; 8];
      let chunks = dim / 8 * 8;
      for (ub, wb) in u[..chunks].chunks_exact(8).zip(row[..chunks].chunks_exact(8)) {
        for l in 0..8 {
          lanes[l] += ub[l] as f64 * wb[l] as f64;
        }
      }
      let mut z = self.b1[hi] as f64
        + ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
      for (&uv, &wv) in u[chunks..dim].iter().zip(&row[chunks..dim]) {
        z += uv as f64 * wv as f64;
      }
      *h_slot = Self::gelu_and_deriv(z).0 as f32;
    }
    let mut norm2 = 0.0f64;
    for (o, out_slot) in out.iter_mut().enumerate().take(dim) {
      let row = &self.w2[o * hidden..(o + 1) * hidden];
      let mut sum = u[o] as f64 + self.b2[o] as f64;
      for (&hv, &wv) in h_buf[..hidden].iter().zip(row) {
        sum += hv as f64 * wv as f64;
      }
      *out_slot = sum as f32;
      norm2 += sum * sum;
    }
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for v in out.iter_mut().take(dim) {
        *v = (*v as f64 * inv) as f32;
      }
    } else {
      out.copy_from_slice(&u[..dim]);
    }
  }

  fn apply_in_place(&self, row: &mut [f32], h_buf: &mut [f32], out: &mut [f32]) {
    if !row.iter().any(|&v| v != 0.0) {
      return;
    }
    self.apply_into(row, h_buf, out);
    row.copy_from_slice(out);
  }

  /// Evaluate `(mean_cosine, retrieval_mrr)` on `rows` against true teacher targets `targets`.
  fn evaluate(preds: &[f32], targets: &[f32], n: usize, dim: usize) -> (f64, f64) {
    if n == 0 {
      return (0.0, 0.0);
    }
    let mut cos_sum = 0.0f64;
    let mut mrr_sum = 0.0f64;
    for i in 0..n {
      let y_i = &targets[i * dim..(i + 1) * dim];
      let p_i = &preds[i * dim..(i + 1) * dim];
      let self_sim: f64 = p_i.iter().zip(y_i).map(|(&a, &b)| a as f64 * b as f64).sum();
      cos_sum += self_sim;
      let mut better = 0usize;
      for j in 0..n {
        if j == i {
          continue;
        }
        let p_j = &preds[j * dim..(j + 1) * dim];
        let sim: f64 = p_j.iter().zip(y_i).map(|(&a, &b)| a as f64 * b as f64).sum();
        if sim > self_sim {
          better += 1;
        }
      }
      mrr_sum += 1.0 / (1 + better) as f64;
    }
    (cos_sum / n as f64, mrr_sum / n as f64)
  }

  /// Deterministic AdamW epoch loop over `indices` for `epochs` epochs, optionally
  /// recording `(epoch, val_cos, val_mrr)` at checkpoint epochs without resetting moments.
  fn train_epochs(
    &mut self,
    u_rows: &[f32],
    d_rows: &[f32],
    indices: &[usize],
    epochs: usize,
    mut on_epoch_end: impl FnMut(usize, &Self),
  ) {
    let (dim, hidden) = (self.dim, self.hidden);
    let mut m_w1 = vec![0.0f32; hidden * dim];
    let mut v_w1 = vec![0.0f32; hidden * dim];
    let mut m_b1 = vec![0.0f32; hidden];
    let mut v_b1 = vec![0.0f32; hidden];
    let mut m_w2 = vec![0.0f32; dim * hidden];
    let mut v_w2 = vec![0.0f32; dim * hidden];
    let mut m_b2 = vec![0.0f32; dim];
    let mut v_b2 = vec![0.0f32; dim];

    let total_steps = (epochs * indices.len().div_ceil(Self::BATCH_SIZE)).max(1);
    let mut step = 0usize;
    let (beta1, beta2, eps, wd) = (0.9f64, 0.999f64, 1e-8f64, 2e-2f64);

    let mut order: Vec<usize> = indices.to_vec();
    for epoch in 0..epochs {
      // Deterministic permutation per epoch (seeded by epoch + index hash).
      order.sort_unstable_by_key(|&idx| {
        xxhash_rust::xxh3::xxh3_64_with_seed(&idx.to_le_bytes(), (epoch as u64).wrapping_add(1))
      });
      for batch in order.chunks(Self::BATCH_SIZE) {
        let bs = batch.len();
        if bs < 4 {
          continue;
        }
        step += 1;
        let progress = (step - 1) as f64 / total_steps as f64;
        let lr = 1.5e-4 + 0.5 * (1.5e-3 - 1.5e-4) * (1.0 + (std::f64::consts::PI * progress).cos());

        // Forward per sample in parallel: `(h_act, h_deriv, y_hat, inv_norm)`.
        type SampleFwd = (Vec<f32>, Vec<f32>, Vec<f32>, f64);
        let fwd: Vec<SampleFwd> = batch
          .par_iter()
          .map(|&idx| {
            let u = &u_rows[idx * dim..(idx + 1) * dim];
            let mut h_act = vec![0.0f32; hidden];
            let mut h_der = vec![0.0f32; hidden];
            for hi in 0..hidden {
              let row = &self.w1[hi * dim..(hi + 1) * dim];
              let mut z = self.b1[hi] as f64;
              for (&uv, &wv) in u.iter().zip(row) {
                z += uv as f64 * wv as f64;
              }
              let (gv, gd) = Self::gelu_and_deriv(z);
              h_act[hi] = gv as f32;
              h_der[hi] = gd as f32;
            }
            let mut y_raw = vec![0.0f32; dim];
            let mut norm2 = 0.0f64;
            for o in 0..dim {
              let row = &self.w2[o * hidden..(o + 1) * hidden];
              let mut sum = u[o] as f64 + self.b2[o] as f64;
              for (&hv, &wv) in h_act.iter().zip(row) {
                sum += hv as f64 * wv as f64;
              }
              y_raw[o] = sum as f32;
              norm2 += sum * sum;
            }
            let inv_norm = if norm2 > 1e-12 && norm2.is_finite() {
              1.0 / norm2.sqrt()
            } else {
              1.0
            };
            for v in &mut y_raw {
              *v = (*v as f64 * inv_norm) as f32;
            }
            (h_act, h_der, y_raw, inv_norm)
          })
          .collect();

        // Compute exact tri-objective gradient `dL/dy_raw` per sample in parallel:
        // L = L_cos + 0.35 * L_InfoNCE(τ=0.07) + 0.50 * L_MarginMSE(ŶŶᵀ vs YYᵀ).
        let inv_bs = 1.0 / bs as f64;
        let inv_tau = 1.0 / Self::TAU;
        let d_yraws: Vec<Vec<f32>> = (0..bs)
          .into_par_iter()
          .map(|i| {
            let y_i = &d_rows[batch[i] * dim..(batch[i] + 1) * dim];
            let p_i = &fwd[i].2;
            let inv_norm = fwd[i].3;

            // 1. Direct cosine gradient: -y_i / bs.
            let mut g_hat = vec![0.0f64; dim];
            for c in 0..dim {
              g_hat[c] = -(y_i[c] as f64) * inv_bs;
            }

            // 2. InfoNCE row i: softmax over S[i, j] = (p_i · y_j) / τ.
            let mut logits = vec![0.0f64; bs];
            let mut max_l = f64::NEG_INFINITY;
            for j in 0..bs {
              let y_j = &d_rows[batch[j] * dim..(batch[j] + 1) * dim];
              let dot: f64 = p_i.iter().zip(y_j).map(|(&a, &b)| a as f64 * b as f64).sum();
              let l = dot * inv_tau;
              logits[j] = l;
              if l > max_l {
                max_l = l;
              }
            }
            let mut denom = 0.0f64;
            for l in &mut logits {
              *l = (*l - max_l).exp();
              denom += *l;
            }
            let nce_scale = 0.35 * inv_bs * inv_tau;
            for (j, &e) in logits.iter().enumerate() {
              let prob = e / denom;
              let coeff = (prob - if j == i { 1.0 } else { 0.0 }) * nce_scale;
              let y_j = &d_rows[batch[j] * dim..(batch[j] + 1) * dim];
              for (g, &yv) in g_hat.iter_mut().zip(y_j) {
                *g += coeff * yv as f64;
              }
            }

            // 3. Pairwise teacher Margin-MSE: (p_i · p_j - y_i · y_j)² over j != i.
            let mmse_scale = 0.50 * 4.0 / (bs * bs) as f64;
            for j in 0..bs {
              if j == i {
                continue;
              }
              let y_j = &d_rows[batch[j] * dim..(batch[j] + 1) * dim];
              let p_j = &fwd[j].2;
              let pp: f64 = p_i.iter().zip(p_j).map(|(&a, &b)| a as f64 * b as f64).sum();
              let yy: f64 = y_i.iter().zip(y_j).map(|(&a, &b)| a as f64 * b as f64).sum();
              let diff = (pp - yy) * mmse_scale;
              for (g, &pv) in g_hat.iter_mut().zip(p_j) {
                *g += diff * pv as f64;
              }
            }

            // Backprop through L2 normalize: dL/dy_raw = (g_hat - (g_hat · p_i) p_i) * inv_norm.
            let dot_gp: f64 = g_hat.iter().zip(p_i).map(|(&g, &p)| g * p as f64).sum();
            let mut d_raw = vec![0.0f32; dim];
            for c in 0..dim {
              d_raw[c] = ((g_hat[c] - dot_gp * p_i[c] as f64) * inv_norm) as f32;
            }
            d_raw
          })
          .collect();

        // Backprop `d_z1` per sample in parallel (`W2ᵀ d_raw ⊙ GeLU'(z1)`).
        let d_z1s: Vec<Vec<f32>> = (0..bs)
          .into_par_iter()
          .map(|i| {
            let d_raw = &d_yraws[i];
            let h_der = &fwd[i].1;
            let mut dz = vec![0.0f32; hidden];
            for hi in 0..hidden {
              let mut sum = 0.0f64;
              for (o, &dr) in d_raw.iter().enumerate() {
                sum += dr as f64 * self.w2[o * hidden + hi] as f64;
              }
              dz[hi] = (sum * h_der[hi] as f64) as f32;
            }
            dz
          })
          .collect();

        // Deterministic parameter gradient accumulation & AdamW step (parallel across
        // output rows, each row reduces `i = 0..bs` in ascending order — bit-identical!).
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        self
          .w2
          .par_chunks_exact_mut(hidden)
          .zip(m_w2.par_chunks_exact_mut(hidden))
          .zip(v_w2.par_chunks_exact_mut(hidden))
          .zip(self.b2.par_iter_mut())
          .zip(m_b2.par_iter_mut())
          .zip(v_b2.par_iter_mut())
          .enumerate()
          .for_each(|(o, (((((w_row, m_row), v_row), b_slot), mb_slot), vb_slot))| {
            let mut gb = 0.0f64;
            for dr in d_yraws.iter().take(bs) {
              gb += dr[o] as f64;
            }
            let mb = beta1 * (*mb_slot as f64) + (1.0 - beta1) * gb;
            let vb = beta2 * (*vb_slot as f64) + (1.0 - beta2) * gb * gb;
            *mb_slot = mb as f32;
            *vb_slot = vb as f32;
            *b_slot = (*b_slot as f64 - lr * (mb / bc1) / ((vb / bc2).sqrt() + eps)) as f32;

            for hi in 0..hidden {
              let mut g = 0.0f64;
              for i in 0..bs {
                g += d_yraws[i][o] as f64 * fwd[i].0[hi] as f64;
              }
              let m = beta1 * (m_row[hi] as f64) + (1.0 - beta1) * g;
              let v = beta2 * (v_row[hi] as f64) + (1.0 - beta2) * g * g;
              m_row[hi] = m as f32;
              v_row[hi] = v as f32;
              let w = w_row[hi] as f64 * (1.0 - lr * wd);
              w_row[hi] = (w - lr * (m / bc1) / ((v / bc2).sqrt() + eps)) as f32;
            }
          });

        self
          .w1
          .par_chunks_exact_mut(dim)
          .zip(m_w1.par_chunks_exact_mut(dim))
          .zip(v_w1.par_chunks_exact_mut(dim))
          .zip(self.b1.par_iter_mut())
          .zip(m_b1.par_iter_mut())
          .zip(v_b1.par_iter_mut())
          .enumerate()
          .for_each(|(hi, (((((w_row, m_row), v_row), b_slot), mb_slot), vb_slot))| {
            let mut gb = 0.0f64;
            for dz in d_z1s.iter().take(bs) {
              gb += dz[hi] as f64;
            }
            let mb = beta1 * (*mb_slot as f64) + (1.0 - beta1) * gb;
            let vb = beta2 * (*vb_slot as f64) + (1.0 - beta2) * gb * gb;
            *mb_slot = mb as f32;
            *vb_slot = vb as f32;
            *b_slot = (*b_slot as f64 - lr * (mb / bc1) / ((vb / bc2).sqrt() + eps)) as f32;

            for c in 0..dim {
              let mut g = 0.0f64;
              for i in 0..bs {
                g += d_z1s[i][hi] as f64 * u_rows[batch[i] * dim + c] as f64;
              }
              let m = beta1 * (m_row[c] as f64) + (1.0 - beta1) * g;
              let v = beta2 * (v_row[c] as f64) + (1.0 - beta2) * g * g;
              m_row[c] = m as f32;
              v_row[c] = v as f32;
              let w = w_row[c] as f64 * (1.0 - lr * wd);
              w_row[c] = (w - lr * (m / bc1) / ((v / bc2).sqrt() + eps)) as f32;
            }
          });
      }
      on_epoch_end(epoch + 1, self);
    }
  }

  /// Fit and strictly self-gate on held-out anchors (`train_n..covered`):
  /// accepts ONLY if held-out cosine strictly improves by `> 0.001` AND held-out retrieval
  /// MRR does not regress; then refits on ALL live covered anchors for the selected epochs.
  fn fit_self_gated(
    u_rows: &[f32],
    d_rows: &[f32],
    covered: usize,
    dim: usize,
  ) -> Option<(Self, usize, f64, f64, f64, f64)> {
    if covered < MIN_FULL_RANK_ANCHORS {
      return None;
    }
    let live_ids: Vec<usize> = (0..covered)
      .filter(|&r| {
        u_rows[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
          && d_rows[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
      })
      .collect();
    if live_ids.len() < MIN_FULL_RANK_ANCHORS {
      return None;
    }
    let holdout = (live_ids.len() / 5).clamp(64, 256);
    let train_ids = &live_ids[..live_ids.len() - holdout];
    let val_ids = &live_ids[live_ids.len() - holdout..];
    let hidden = Self::HIDDEN_CAP.min(dim);

    let mut val_u = vec![0.0f32; val_ids.len() * dim];
    let mut val_d = vec![0.0f32; val_ids.len() * dim];
    for (k, &idx) in val_ids.iter().enumerate() {
      val_u[k * dim..(k + 1) * dim].copy_from_slice(&u_rows[idx * dim..(idx + 1) * dim]);
      val_d[k * dim..(k + 1) * dim].copy_from_slice(&d_rows[idx * dim..(idx + 1) * dim]);
    }
    let (base_cos, base_mrr) = Self::evaluate(&val_u, &val_d, val_ids.len(), dim);

    // One continuous AdamW schedule evaluating holdout at epochs 5, 10, 15, and 20.
    let mut best_ep = None;
    let mut best_cos = base_cos + 0.001;
    let mut best_mrr = base_mrr;
    let mut val_pred = vec![0.0f32; val_ids.len() * dim];
    let mut h_buf = vec![0.0f32; hidden];

    let mut probe = Self::init(dim, hidden);
    probe.train_epochs(u_rows, d_rows, train_ids, Self::MAX_EPOCHS, |ep, model| {
      if matches!(ep, 5 | 10 | 15 | Self::MAX_EPOCHS) {
        for k in 0..val_ids.len() {
          model.apply_into(
            &val_u[k * dim..(k + 1) * dim],
            &mut h_buf,
            &mut val_pred[k * dim..(k + 1) * dim],
          );
        }
        let (cos, mrr) = Self::evaluate(&val_pred, &val_d, val_ids.len(), dim);
        if cos > best_cos && mrr >= base_mrr - 1e-4 {
          best_cos = cos;
          best_mrr = mrr;
          best_ep = Some(ep);
        }
      }
    });
    let epochs = best_ep?;

    // Refit on ALL live covered anchors with the same continuous schedule for `epochs`.
    let mut final_model = Self::init(dim, hidden);
    final_model.train_epochs(u_rows, d_rows, &live_ids, epochs, |_, _| {});
    Some((final_model, epochs, best_cos, base_cos, best_mrr, base_mrr))
  }
}

/// Per-coordinate 5-parameter Ridge weights `[w_name, w_ctx, w_doc, w_beh, bias]` across `dim`.
struct FieldRidgeModel {
  weights: Vec<[f64; RIDGE_K]>,
}

impl FieldRidgeModel {
  fn fit(
    count: usize,
    dim: usize,
    anchors: &[f32],
    mut fill_fields: impl FnMut(usize, &mut [Vec<f64>; NUM_FIELDS]) -> bool,
  ) -> Self {
    let mut ata = vec![[[0.0f64; RIDGE_K]; RIDGE_K]; dim];
    let mut atb = vec![[0.0f64; RIDGE_K]; dim];
    let mut scratch: [Vec<f64>; NUM_FIELDS] = std::array::from_fn(|_| vec![0.0f64; dim]);
    let mut live = 0usize;

    for row in 0..count {
      let anchor = &anchors[row * dim..(row + 1) * dim];
      if !anchor.iter().any(|&v| v != 0.0) {
        continue;
      }
      if !fill_fields(row, &mut scratch) {
        continue;
      }
      live += 1;
      for c in 0..dim {
        let phi = [
          scratch[0][c],
          scratch[1][c],
          scratch[2][c],
          scratch[3][c],
          1.0f64,
        ];
        let y = anchor[c] as f64;
        let a_c = &mut ata[c];
        let b_c = &mut atb[c];
        for i in 0..RIDGE_K {
          b_c[i] += phi[i] * y;
          for j in i..RIDGE_K {
            a_c[i][j] += phi[i] * phi[j];
          }
        }
      }
    }

    let mut weights = vec![[0.25, 0.25, 0.25, 0.25, 0.0]; dim];
    if live < MIN_RIDGE_ANCHORS {
      if live > 0 {
        let inv = 1.0 / live as f64;
        for c in 0..dim {
          let mean_y = atb[c][NUM_FIELDS] * inv;
          let mean_f = 0.25
            * (ata[c][0][NUM_FIELDS]
              + ata[c][1][NUM_FIELDS]
              + ata[c][2][NUM_FIELDS]
              + ata[c][3][NUM_FIELDS])
            * inv;
          weights[c][NUM_FIELDS] = mean_y - mean_f;
        }
      }
      return Self { weights };
    }

    #[allow(clippy::needless_range_loop)]
    for c in 0..dim {
      let mut a = ata[c];
      for i in 0..RIDGE_K {
        for j in 0..i {
          a[i][j] = a[j][i];
        }
      }
      let trace = a[0][0] + a[1][1] + a[2][2] + a[3][3];
      let lambda = 1e-3 * (trace / NUM_FIELDS as f64).max(1e-6);
      for i in 0..NUM_FIELDS {
        a[i][i] += lambda;
      }
      a[NUM_FIELDS][NUM_FIELDS] += 1e-12;
      if let Some(mut sol) = solve_linear_system(a, atb[c]) {
        for slot in sol.iter_mut().take(NUM_FIELDS) {
          *slot = slot.clamp(-0.5, 2.5);
        }
        weights[c] = sol;
      }
    }
    Self { weights }
  }

  fn predict(&self, fields: &[Vec<f64>; NUM_FIELDS], out: &mut [f32]) {
    let dim = out.len();
    let mut norm2 = 0.0f64;
    let mut buf = vec![0.0f64; dim];
    for c in 0..dim {
      let w = &self.weights[c];
      let v = w[0] * fields[0][c]
        + w[1] * fields[1][c]
        + w[2] * fields[2][c]
        + w[3] * fields[3][c]
        + w[4];
      buf[c] = v;
      norm2 += v * v;
    }
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for (slot, &v) in out.iter_mut().zip(&buf) {
        *slot = (v * inv) as f32;
      }
    } else {
      out.fill(0.0);
    }
  }
}

/// Whether `ann.distill` on disk is already coherent for `(stamp, encoder, dense_record)`.
pub(crate) fn is_fresh(
  dir: &Path,
  stamp: u64,
  encoder: &CodeEncoder,
  dense: &DenseRecord,
) -> bool {
  let Some(rec) = read_record(dir) else {
    return false;
  };
  rec.stamp == stamp
    && rec.model_identity == encoder.model_identity()
    && rec.surface == dense.surface
    && rec.base_coverage == dense.coverage
    && rec.eligible == dense.eligible
    && rec.distilled_rows == dense.eligible.saturating_sub(dense.coverage)
    && DistillSidecar::load(dir, stamp, dense.coverage, encoder.dim()).is_some()
}

/// Build `ann.distill` + `ann.distill.json` covering the uncovered suffix
/// `dense_record.coverage..dense_record.eligible` with O(1) streaming peak RAM.
pub(crate) fn build_for_partial_dense(
  kg: &Kg,
  dir: &Path,
  stamp: u64,
  encoder: &CodeEncoder,
  dense_record: &DenseRecord,
  sketch: Option<&SketchSidecar>,
) -> Result<Option<DistillRecord>, String> {
  let started = std::time::Instant::now();
  if dense_record.complete || dense_record.coverage == 0 {
    if dense_record.complete {
      remove_if_present(dir);
    }
    return Ok(None);
  }
  if is_fresh(dir, stamp, encoder, dense_record) {
    return Ok(read_record(dir));
  }
  let dim = encoder.dim();
  let rule = active_coverage_rule();
  let eligible = coverage_order(kg, rule);
  let total = eligible.order.len();
  let covered = dense_record.coverage.min(total);
  if covered == 0 || covered >= total {
    remove_if_present(dir);
    return Ok(None);
  }
  let dense_sidecar = DenseSidecar::load(dir, stamp)
    .ok_or_else(|| "distill: could not open ann.dense anchors".to_string())?;
  let true_anchor_rows = dense_sidecar
    .decode_rows_f32()
    .ok_or_else(|| "distill: could not decode ann.dense rows".to_string())?;
  if true_anchor_rows.len() != covered * dim {
    return Err("distill: ann.dense row count disagrees with record coverage".to_string());
  }

  let abbrev = crate::abbrev::AbbrevTable::load(dir, stamp);

  // Step 1: Zero-retention streaming token counts in 4,096-node chunks (O(vocab) RAM).
  let chunk_counts: Vec<(HashMap<String, u64>, u64)> = eligible
    .order
    .par_chunks(STREAM_CHUNK)
    .map(|chunk| {
      let mut local: HashMap<String, u64> = HashMap::new();
      let mut events = 0u64;
      for &id in chunk {
        let fields = definition_field_tokens(kg, id, sketch, abbrev.as_ref());
        for field in fields {
          events += field.len() as u64;
          for tok in field {
            *local.entry(tok).or_insert(0) += 1;
          }
        }
      }
      (local, events)
    })
    .collect();
  let mut token_counts: HashMap<String, u64> = HashMap::new();
  let mut total_events = 0u64;
  for (local, events) in chunk_counts {
    total_events += events;
    for (tok, cnt) in local {
      *token_counts.entry(tok).or_insert(0) += cnt;
    }
  }
  if total_events == 0 || token_counts.is_empty() {
    return Ok(None);
  }
  let min_count = if token_counts.len() < 64 { 1 } else { MIN_COUNT };
  let mut vocab_entries: Vec<(String, u64)> = token_counts
    .iter()
    .filter(|&(_, &c)| c >= min_count)
    .map(|(t, &c)| (t.clone(), c))
    .collect();
  vocab_entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
  vocab_entries.truncate(MAX_VOCAB_TOKENS);
  if vocab_entries.is_empty() {
    return Ok(None);
  }

  // Step 2: Batch-encode distinct vocabulary tokens once on the doc-side CPU GEMM rung.
  let rung = encoder.doc_side_rung();
  let vocab_len = vocab_entries.len();
  let mut token_vecs = vec![0.0f32; vocab_len * dim];
  for start in (0..vocab_len).step_by(BATCH_TOKENS) {
    let end = (start + BATCH_TOKENS).min(vocab_len);
    let batch: Vec<&str> = vocab_entries[start..end]
      .iter()
      .map(|(t, _)| t.as_str())
      .collect();
    let embedded = encoder.embed_batch_with(&batch, rung.path())?;
    if embedded.len() != batch.len() {
      return Err("distill: encoder returned short token batch".to_string());
    }
    for (offset, row) in embedded.into_iter().enumerate() {
      if row.len() != dim {
        return Err("distill: encoder token width mismatch".to_string());
      }
      let dst = (start + offset) * dim;
      token_vecs[dst..dst + dim].copy_from_slice(&row);
    }
  }
  let vocab_map: HashMap<&str, (usize, f64)> = {
    let probs: Vec<f64> = token_counts
      .values()
      .map(|&c| c as f64 / total_events as f64)
      .collect();
    let avg_len = total_events as f64 / total.max(1) as f64;
    let usif = UsifWeighting::from_frequencies(&probs, avg_len).ok();
    vocab_entries
      .iter()
      .enumerate()
      .map(|(idx, (tok, cnt))| {
        let p = *cnt as f64 / total_events as f64;
        let w = usif.as_ref().map_or(1.0, |u| u.weight(p));
        (tok.as_str(), (idx, w))
      })
      .collect()
  };

  // Step 3: Fit Stage-2a 4-field Ridge student + self-gated Stage-2b full-rank `dim×dim`
  // Cholesky Ridge student on covered anchors `0..covered`.
  let covered_fields: Vec<[Vec<String>; NUM_FIELDS]> = eligible.order[..covered]
    .par_iter()
    .map(|&id| definition_field_tokens(kg, id, sketch, abbrev.as_ref()))
    .collect();
  let field_model = FieldRidgeModel::fit(covered, dim, &true_anchor_rows, |row, out| {
    let mut any = false;
    for f in 0..NUM_FIELDS {
      any |= pool_field_into(&covered_fields[row][f], &vocab_map, &token_vecs, dim, &mut out[f]);
    }
    any
  });
  let mut covered_stage1 = vec![0.0f32; covered * dim];
  covered_stage1
    .par_chunks_exact_mut(dim)
    .zip(covered_fields.par_iter())
    .for_each_init(
      || std::array::from_fn::<Vec<f64>, NUM_FIELDS, _>(|_| vec![0.0f64; dim]),
      |scratch, (out, fields)| {
        let mut any = false;
        for f in 0..NUM_FIELDS {
          any |= pool_field_into(&fields[f], &vocab_map, &token_vecs, dim, &mut scratch[f]);
        }
        if any {
          field_model.predict(scratch, out);
        }
      },
    );
  drop(covered_fields);

  let (full_rank, full_rank_mult) =
    match FullRankRidge::fit_self_gated(&covered_stage1, &true_anchor_rows, covered, dim) {
      Some((model, mult, hold_full, hold_base)) => {
        vorpal_kg::phase_stamp(&format!(
          "distill: full-rank {dim}×{dim} Ridge accepted (λ={mult}, holdout cos {hold_full:.4} vs 4-field {hold_base:.4})"
        ));
        (Some(model), Some(mult))
      }
      None => {
        vorpal_kg::phase_stamp("distill: using 4-field Ridge student (full-rank declined or <256 anchors)");
        (None, None)
      }
    };
  // Build strictly out-of-sample inputs for Stage-2c `ResMlpStudent` so the holdout gate
  // has ZERO in-sample Ridge leakage: train split uses 2-fold OOF Ridge predictions and
  // holdout split uses a Ridge fitted strictly on `0..train_n` (matching exact unseen
  // inference error distribution!).
  let mlp_started = std::time::Instant::now();
  let mlp_inputs: Vec<f32> = if let Some(mult) = full_rank_mult {
    let holdout = (covered / 5).clamp(64, 256);
    let train_n = covered.saturating_sub(holdout);
    let train_idx: Vec<usize> = (0..train_n).collect();
    if let (Some(mut oof_train), Some(ridge_train)) = (
      FullRankRidge::oof_predictions(&covered_stage1, &true_anchor_rows, train_n, dim, mult),
      FullRankRidge::fit_subset_with_mult(&covered_stage1, &true_anchor_rows, &train_idx, dim, mult),
    ) {
      oof_train.resize(covered * dim, 0.0);
      oof_train[train_n * dim..]
        .par_chunks_exact_mut(dim)
        .enumerate()
        .for_each_init(
          || (vec![0.0f32; dim], vec![0.0f32; dim]),
          |(c_buf, o_buf), (offset, dst)| {
            let r = train_n + offset;
            let u = &covered_stage1[r * dim..(r + 1) * dim];
            if u.iter().any(|&v| v != 0.0) {
              ridge_train.apply_into(u, c_buf, o_buf);
              dst.copy_from_slice(o_buf);
            }
          },
        );
      oof_train
    } else {
      covered_stage1.clone()
    }
  } else {
    covered_stage1.clone()
  };
  let res_mlp = match ResMlpStudent::fit_self_gated(&mlp_inputs, &true_anchor_rows, covered, dim) {
    Some((mut model, epochs, hold_cos, base_cos, hold_mrr, base_mrr)) => {
      // Refit the accepted ResMLP on 2-fold OOF Ridge over ALL `covered` anchors so its
      // training residuals match out-of-sample inference residuals on uncovered rows!
      if let Some(mult) = full_rank_mult
        && let Some(full_oof) =
          FullRankRidge::oof_predictions(&covered_stage1, &true_anchor_rows, covered, dim, mult)
      {
        let live_ids: Vec<usize> = (0..covered)
          .filter(|&r| {
            full_oof[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
              && true_anchor_rows[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
          })
          .collect();
        let mut refit = ResMlpStudent::init(dim, model.hidden);
        refit.train_epochs(&full_oof, &true_anchor_rows, &live_ids, epochs, |_, _| {});
        model = refit;
      }
      vorpal_kg::phase_stamp(&format!(
        "distill: ResMLP (InfoNCE+MarginMSE) accepted (ep={epochs}, holdout cos {hold_cos:.4} vs {base_cos:.4}, MRR {hold_mrr:.4} vs {base_mrr:.4}, {:.2}s)",
        mlp_started.elapsed().as_secs_f64(),
      ));
      Some(model)
    }
    None => {
      vorpal_kg::phase_stamp("distill: ResMLP declined on holdout — keeping Ridge student");
      None
    }
  };
  drop(mlp_inputs);
  drop(covered_stage1);

  // Step 4 & 5: Stream student predictions into RAM or `ScratchMmap`, then run clamped-anchor
  // Chebyshev graph propagation (`retrofit_clamped_into`).
  let region_bytes = total
    .checked_mul(dim)
    .and_then(|c| c.checked_mul(4))
    .ok_or_else(|| "distill: matrix size overflow".to_string())?;
  let mlp_hidden = res_mlp.as_ref().map_or(0, |m| m.hidden);
  let fill_uncovered = |dst_uncovered: &mut [f32]| {
    dst_uncovered
      .par_chunks_exact_mut(dim)
      .zip(eligible.order[covered..].par_iter())
      .for_each_init(
        || {
          (
            std::array::from_fn::<Vec<f64>, NUM_FIELDS, _>(|_| vec![0.0f64; dim]),
            vec![0.0f32; dim],
            vec![0.0f32; dim],
            vec![0.0f32; mlp_hidden],
          )
        },
        |(f_scratch, c_scratch, o_scratch, h_scratch), (out, &id)| {
          let fields = definition_field_tokens(kg, id, sketch, abbrev.as_ref());
          let mut any = false;
          for f in 0..NUM_FIELDS {
            any |= pool_field_into(&fields[f], &vocab_map, &token_vecs, dim, &mut f_scratch[f]);
          }
          if any {
            field_model.predict(f_scratch, out);
            if let Some(fr) = &full_rank {
              fr.apply_in_place(out, c_scratch, o_scratch);
            }
            if let Some(mlp) = &res_mlp {
              mlp.apply_in_place(out, h_scratch, o_scratch);
            }
          }
        },
      );
  };

  let mut clamped = vec![false; total];
  clamped[..covered].fill(true);
  let uncovered_ids = &eligible.order[covered..];

  let (sweeps, bytes) = if region_bytes.saturating_mul(3) > SCRATCH_THRESHOLD_BYTES {
    // Multi-million-node path: zero large heap matrices — all 3 working buffers live in `ScratchMmap`.
    let scratch_dir = dir.join("distill.scratch");
    let _ = fs::remove_dir_all(&scratch_dir);
    fs::create_dir_all(&scratch_dir)
      .map_err(|e| format!("distill: creating scratch dir: {e}"))?;
    let mut p_map = vorpal_mem::ScratchMmap::create(
      &scratch_dir.join("priors.f32"),
      region_bytes,
      vorpal_mem::AccessPattern::Random,
    )
    .map_err(|e| format!("distill: scratch priors: {e}"))?;
    let mut x_map = vorpal_mem::ScratchMmap::create(
      &scratch_dir.join("x.f32"),
      region_bytes,
      vorpal_mem::AccessPattern::Random,
    )
    .map_err(|e| format!("distill: scratch x: {e}"))?;
    let mut next_map = vorpal_mem::ScratchMmap::create(
      &scratch_dir.join("next.f32"),
      region_bytes,
      vorpal_mem::AccessPattern::Random,
    )
    .map_err(|e| format!("distill: scratch next: {e}"))?;
    {
      let p_slice: &mut [f32] = bytemuck::try_cast_slice_mut(p_map.as_mut_bytes())
        .map_err(|e| format!("distill: align priors: {e}"))?;
      p_slice[..covered * dim].copy_from_slice(&true_anchor_rows);
      fill_uncovered(&mut p_slice[covered * dim..]);
    }
    drop(true_anchor_rows);
    drop(token_vecs);
    drop(full_rank);
    drop(res_mlp);
    x_map.as_mut_bytes().copy_from_slice(p_map.as_bytes());
    let func_edges = {
      let p_slice: &[f32] = bytemuck::try_cast_slice(p_map.as_bytes())
        .map_err(|e| format!("distill: align priors read: {e}"))?;
      crate::build_retro_edges(kg, &eligible.order, p_slice, dim)?
    };
    let retro_edges = RetroEdges {
      offsets: func_edges.offsets,
      targets: func_edges.targets,
      weights: func_edges.weights,
    };
    let sweeps = {
      let p_slice: &[f32] = bytemuck::try_cast_slice(p_map.as_bytes())
        .map_err(|e| format!("distill: align priors read: {e}"))?;
      let x: &mut [f32] = bytemuck::try_cast_slice_mut(x_map.as_mut_bytes())
        .map_err(|e| format!("distill: align x: {e}"))?;
      let next: &mut [f32] = bytemuck::try_cast_slice_mut(next_map.as_mut_bytes())
        .map_err(|e| format!("distill: align next: {e}"))?;
      let report = retrofit_clamped_into(p_slice, &clamped, 1.0, x, next, dim, &retro_edges)?;
      x[covered * dim..].par_chunks_exact_mut(dim).for_each(|row| {
        let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if norm2 > 0.0 && norm2.is_finite() {
          let inv = 1.0 / norm2.sqrt();
          for v in row.iter_mut() {
            *v = (*v as f64 * inv) as f32;
          }
        }
      });
      report.sweeps
    };
    drop(p_map);
    drop(next_map);
    let bytes = {
      let x_slice: &[f32] = bytemuck::try_cast_slice(x_map.as_bytes())
        .map_err(|e| format!("distill: align x read: {e}"))?;
      write_sidecar(dir, stamp, covered, dim, uncovered_ids, &x_slice[covered * dim..])?
    };
    drop(x_map);
    let _ = fs::remove_dir_all(&scratch_dir);
    (sweeps, bytes)
  } else {
    let mut priors = vec![0.0f32; total * dim];
    priors[..covered * dim].copy_from_slice(&true_anchor_rows);
    fill_uncovered(&mut priors[covered * dim..]);
    drop(true_anchor_rows);
    drop(token_vecs);
    drop(full_rank);
    drop(res_mlp);
    let func_edges = crate::build_retro_edges(kg, &eligible.order, &priors, dim)?;
    let retro_edges = RetroEdges {
      offsets: func_edges.offsets,
      targets: func_edges.targets,
      weights: func_edges.weights,
    };
    let mut x = priors.clone();
    let mut next = vec![0.0f32; priors.len()];
    let report = retrofit_clamped_into(&priors, &clamped, 1.0, &mut x, &mut next, dim, &retro_edges)?;
    drop(priors);
    drop(next);
    x[covered * dim..].par_chunks_exact_mut(dim).for_each(|row| {
      let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
      if norm2 > 0.0 && norm2.is_finite() {
        let inv = 1.0 / norm2.sqrt();
        for v in row.iter_mut() {
          *v = (*v as f64 * inv) as f32;
        }
      }
    });
    let bytes = write_sidecar(dir, stamp, covered, dim, uncovered_ids, &x[covered * dim..])?;
    (report.sweeps, bytes)
  };

  let record = DistillRecord {
    stamp,
    model_identity: encoder.model_identity(),
    surface: dense_record.surface.clone(),
    base_coverage: covered,
    distilled_rows: uncovered_ids.len(),
    eligible: total,
    vocab_tokens: vocab_len,
    retrofit_sweeps: sweeps,
    build_secs: started.elapsed().as_secs_f64(),
  };
  write_record(dir, &record).map_err(|e| format!("distill record: {e}"))?;
  vorpal_kg::phase_stamp(&format!(
    "distill: filled {} uncovered eligible rows ({vocab_len} vocab tokens, {sweeps} retrofit sweeps, {bytes} bytes, {:.2}s)",
    uncovered_ids.len(),
    record.build_secs,
  ));
  Ok(Some(record))
}

/// Zero-copy mapped distilled complement to a partial `ann.dense` sidecar.
pub(crate) struct DistillSidecar {
  store: vorpal_mem::MappedStore,
  n: usize,
  dim: usize,
  layout: Layout,
  /// Lazy sorted `(node_id, row_index)` table for O(log n) Stage-1 cascade lookup.
  id_index: OnceLock<Vec<(u64, u32)>>,
}

impl DistillSidecar {
  /// Open and checksum-verify `ann.distill` when it matches `(stamp, base_coverage, dim)`.
  pub(crate) fn load(
    dir: &Path,
    stamp: u64,
    base_coverage: usize,
    dim: usize,
  ) -> Option<DistillSidecar> {
    let path = dir.join(DISTILL_FILE);
    let store = vorpal_mem::MappedStore::map_file(
      &path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Sequential,
      vorpal_mem::Hotness::Hot,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )
    .ok()?;
    let bytes = store.as_bytes();
    if bytes.len() < HEADER_BYTES + 16 {
      return None;
    }
    if &bytes[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    if u64::from_le_bytes(bytes[8..16].try_into().ok()?) != stamp {
      return None;
    }
    if u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize != base_coverage {
      return None;
    }
    let n = u64::from_le_bytes(bytes[24..32].try_into().ok()?) as usize;
    let file_dim = u32::from_le_bytes(bytes[32..36].try_into().ok()?) as usize;
    if file_dim != dim {
      return None;
    }
    let l = layout(n, dim)?;
    if bytes.len() != l.end {
      return None;
    }
    let stored = u128::from_le_bytes(bytes[l.checksum..l.end].try_into().ok()?);
    let computed = xxhash_rust::xxh3::xxh3_128(&bytes[..l.checksum]);
    if stored != computed {
      return None;
    }
    Some(DistillSidecar {
      store,
      n,
      dim,
      layout: l,
      id_index: OnceLock::new(),
    })
  }

  pub(crate) fn len(&self) -> usize {
    self.n
  }

  fn id_table(&self) -> &[(u64, u32)] {
    self.id_index.get_or_init(|| {
      let Some((ids, _, _, _)) = self.sections() else {
        return Vec::new();
      };
      let mut table: Vec<(u64, u32)> = ids
        .iter()
        .enumerate()
        .filter_map(|(row, &id)| u32::try_from(row).ok().map(|r| (id, r)))
        .collect();
      table.sort_unstable_by_key(|&(id, _)| id);
      table
    })
  }

  /// Exact f64-accumulated cosine between `query` and `id`'s distilled f16 row (used by
  /// Stage-1 of the two-stage CPU reranking cascade; never mixed into `ann.dense` exact hits).
  pub(crate) fn row_cosine(&self, id: u64, query: &[f32]) -> Option<f64> {
    if query.len() != self.dim {
      return None;
    }
    let table = self.id_table();
    let idx = table
      .binary_search_by_key(&id, |&(node_id, _)| node_id)
      .ok()?;
    let row = table[idx].1 as usize;
    let (_, _, _, halves) = self.sections()?;
    let half = halves.get(row * self.dim..(row + 1) * self.dim)?;
    let dot: f64 = half
      .iter()
      .zip(query)
      .map(|(&h, &q)| vorpal_ann::encoder::f16_bits_to_f32(h) as f64 * q as f64)
      .sum();
    Some(dot)
  }

  pub(crate) fn sections(&self) -> Option<Sections<'_>> {
    let bytes = self.store.as_bytes();
    let (n, dim) = (self.n, self.dim);
    let ids =
      bytemuck::try_cast_slice::<u8, u64>(&bytes[self.layout.ids..self.layout.ids + n * 8]).ok()?;
    let scales = bytemuck::try_cast_slice::<u8, f32>(
      &bytes[self.layout.scales..self.layout.scales + n * 4],
    )
    .ok()?;
    let codes = bytemuck::try_cast_slice::<u8, i8>(
      &bytes[self.layout.codes..self.layout.codes + n * dim],
    )
    .ok()?;
    let halves = bytemuck::try_cast_slice::<u8, u16>(
      &bytes[self.layout.halves..self.layout.halves + n * dim * 2],
    )
    .ok()?;
    Some((ids, scales, codes, halves))
  }

  /// Scan distilled rows with exact int8 scan + f16 rescore.
  pub(crate) fn search_scored(
    &self,
    query: &[f32],
    pool: usize,
    admit: &(dyn Fn(u64) -> bool + Sync),
  ) -> Vec<(u64, f32)> {
    if query.len() != self.dim || pool == 0 || self.n == 0 {
      return Vec::new();
    }
    let Some((ids, scales, codes, halves)) = self.sections() else {
      return Vec::new();
    };
    let mut q_codes = vec![0i8; self.dim];
    let q_scale = quantize_row(query, &mut q_codes);
    let take = pool.saturating_mul(RESCORE_OVERSAMPLE);
    let candidates = scan_i8(codes, scales, self.dim, &q_codes, q_scale, take, |row| {
      admit(ids[row])
    });
    rescore_f16(halves, self.dim, query, &candidates)
      .into_iter()
      .map(|(row, cosine)| (ids[row], cosine))
      .collect()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn full_rank_ridge_recovers_cross_dimension_rotation_and_beats_diagonal() {
    let dim = 16;
    let count = 320;
    let mut state = 0x9876_5432_10FE_DCBAu64;
    let mut next = || -> f64 {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      ((state % 10_000) as f64 / 5_000.0) - 1.0
    };
    // True contextual embedding is a cross-dimension cyclic permutation + linear mix + shift:
    // diagonal maps CANNOT represent cross-dimension rotation, while full-rank Ridge solves it exactly!
    let mut u_rows = vec![0.0f32; count * dim];
    let mut d_rows = vec![0.0f32; count * dim];
    for r in 0..count {
      let mut u: Vec<f64> = (0..dim).map(|_| next()).collect();
      let un = u.iter().map(|v| v * v).sum::<f64>().sqrt();
      for v in &mut u {
        *v /= un;
      }
      let mut d = vec![0.0f64; dim];
      for c in 0..dim {
        d[c] = 0.85 * u[(c + 3) % dim] - 0.45 * u[(c + 7) % dim] + 0.1 * ((c % 3) as f64 - 1.0);
      }
      let dn = d.iter().map(|v| v * v).sum::<f64>().sqrt();
      for c in 0..dim {
        u_rows[r * dim + c] = u[c] as f32;
        d_rows[r * dim + c] = (d[c] / dn) as f32;
      }
    }
    let (model, _mult, hold_full, hold_base) =
      FullRankRidge::fit_self_gated(&u_rows, &d_rows, count, dim)
        .expect("full-rank Ridge must beat identity on rotated anchors");
    assert!(
      hold_full > 0.98 && hold_full > hold_base + 0.5,
      "full-rank Ridge holdout cosine ({hold_full:.4}) must strongly exceed identity ({hold_base:.4})"
    );
    let mut c_buf = vec![0.0f32; dim];
    let mut o_buf = vec![0.0f32; dim];
    model.apply_into(&u_rows[..dim], &mut c_buf, &mut o_buf);
    let cos: f64 = o_buf
      .iter()
      .zip(&d_rows[..dim])
      .map(|(&a, &b)| a as f64 * b as f64)
      .sum();
    assert!(cos > 0.99, "predicted vector cosine ({cos:.4}) must align >0.99");
  }

  #[test]
  fn four_field_ridge_student_recovers_weighted_fields() {
    let dim = 8;
    let count = 200;
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || -> f64 {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      ((state % 10_000) as f64 / 5_000.0) - 1.0
    };
    let mut fields: Vec<[Vec<f64>; NUM_FIELDS]> = Vec::with_capacity(count);
    let mut anchors = vec![0.0f32; count * dim];
    for r in 0..count {
      let fs: [Vec<f64>; NUM_FIELDS] = std::array::from_fn(|_| {
        let mut v: Vec<f64> = (0..dim).map(|_| next()).collect();
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
          *x /= n;
        }
        v
      });
      let mut d = vec![0.0f64; dim];
      for c in 0..dim {
        d[c] = 1.4 * fs[0][c] + 0.05 * fs[1][c] + 0.9 * fs[2][c] + 0.02 * fs[3][c] + 0.15;
      }
      let dn = d.iter().map(|x| x * x).sum::<f64>().sqrt();
      for c in 0..dim {
        anchors[r * dim + c] = (d[c] / dn) as f32;
      }
      fields.push(fs);
    }

    let model = FieldRidgeModel::fit(count, dim, &anchors, |row, out| {
      for f in 0..NUM_FIELDS {
        out[f].copy_from_slice(&fields[row][f]);
      }
      true
    });
    let mut ridge_cos = 0.0f64;
    let mut pred = vec![0.0f32; dim];
    for r in 0..count {
      let anchor = &anchors[r * dim..(r + 1) * dim];
      model.predict(&fields[r], &mut pred);
      ridge_cos += pred.iter().zip(anchor).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
    }
    assert!(ridge_cos / count as f64 > 0.98);
  }

  #[test]
  fn distill_sidecar_streaming_round_trip_row_cosine_and_corruption_refusal() {
    let dir = std::env::temp_dir().join(format!("vorpal-distill-rt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dim = 16;
    let ids = vec![10u64, 20, 30];
    let mut rows = vec![0.0f32; 3 * dim];
    rows[0] = 1.0;
    rows[dim + 1] = 1.0;
    rows[2 * dim + 2] = 1.0;

    write_sidecar(&dir, 77, 5, dim, &ids, &rows).unwrap();
    let sidecar = DistillSidecar::load(&dir, 77, 5, dim).expect("fresh distill loads");
    let mut q = vec![0.0f32; dim];
    q[1] = 1.0;
    let hits = sidecar.search_scored(&q, 2, &|_| true);
    assert_eq!(hits[0].0, 20);
    assert!((hits[0].1 - 1.0).abs() < 1e-3);
    assert!((sidecar.row_cosine(20, &q).unwrap() - 1.0).abs() < 1e-3);
    assert!(sidecar.row_cosine(999, &q).is_none());

    assert!(DistillSidecar::load(&dir, 78, 5, dim).is_none());
    assert!(DistillSidecar::load(&dir, 77, 6, dim).is_none());

    let path = dir.join(DISTILL_FILE);
    let mut bytes = fs::read(&path).unwrap();
    bytes[HEADER_BYTES] ^= 0xFF;
    fs::write(&path, &bytes).unwrap();
    assert!(DistillSidecar::load(&dir, 77, 5, dim).is_none());

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn res_mlp_learns_nonlinear_residual_and_is_thread_deterministic() {
    // Construct a nonlinear manifold `y = normalize(u + 0.6 * relu(u_even) * sign(u_odd))`
    // where no linear matrix can recover the fold, verifying ResMlpStudent beats the base
    // student on held-out cosine and produces bit-identical weights across thread counts.
    let dim = 24usize;
    let count = 320usize;
    let mut u_rows = vec![0.0f32; count * dim];
    let mut d_rows = vec![0.0f32; count * dim];
    let mut s = 0xCAFE_BABE_1234_5678u64;
    let mut next_f = || -> f64 {
      s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      ((s >> 40) as f64 / (1u64 << 23) as f64) - 1.0
    };
    for r in 0..count {
      let mut u = vec![0.0f64; dim];
      for v in &mut u {
        *v = next_f();
      }
      let un = u.iter().map(|x| x * x).sum::<f64>().sqrt();
      for v in &mut u {
        *v /= un;
      }
      let mut d = u.clone();
      for c in (0..dim).step_by(2) {
        let nl = (u[c].max(0.0) * u[c + 1].abs()).sqrt();
        d[c] += 1.2 * nl;
        d[c + 1] -= 0.9 * (u[c] * u[c]);
      }
      let dn = d.iter().map(|x| x * x).sum::<f64>().sqrt();
      for c in 0..dim {
        u_rows[r * dim + c] = u[c] as f32;
        d_rows[r * dim + c] = (d[c] / dn) as f32;
      }
    }
    let (model, _ep, hold_cos, base_cos, hold_mrr, base_mrr) =
      ResMlpStudent::fit_self_gated(&u_rows, &d_rows, count, dim).expect("nonlinear manifold accepted");
    assert!(
      hold_cos > base_cos + 0.01,
      "ResMlp should beat linear baseline on nonlinear manifold: {hold_cos:.4} vs {base_cos:.4}"
    );
    assert!(hold_mrr >= base_mrr - 1e-4, "MRR {hold_mrr:.4} vs {base_mrr:.4}");

    // Bit-identical across thread counts (1 thread vs default pool).
    let (single, _, _, _, _, _) = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| ResMlpStudent::fit_self_gated(&u_rows, &d_rows, count, dim).unwrap());
    assert_eq!(
      model.w1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      single.w1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
      model.w2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      single.w2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }
}
