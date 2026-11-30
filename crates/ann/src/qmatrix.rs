//! Per-row i8 quantization of the vector matrix, with exact integer dot products.
//!
//! The Vamana tiers' cost is almost entirely distance computations over the row matrix
//! (~98% of a kernel-scale build). Quantizing each row to i8 with a per-row scale cuts
//! memory traffic 4× and turns the inner loop into an integer dot product — SDOT on
//! aarch64 — while keeping every distance a *pure deterministic function of the codes*:
//! the dot is exact integer arithmetic (identical on every platform and dispatch path),
//! and the surrounding scale algebra is a fixed sequence of f32 ops.
//!
//! Squared L2 between dequantized rows decomposes exactly:
//! `‖s_a·a − s_b·b‖² = s_a²‖a‖² + s_b²‖b‖² − 2·s_a·s_b·(a·b)` — the per-row self terms
//! (`snorm`) are precomputed once, so each pair costs one i8 dot plus four f32 ops.
//!
//! Quantization error only perturbs *candidate selection*; callers keep final ordering
//! exact by re-scoring the returned pool at full precision (the search path re-embeds its
//! top candidates — §10's "approximation never decides the ranking" bar).

use rayon::prelude::*;
use vorpal_mem::PodColumn;

/// Prefix coordinate width used for Cauchy–Schwarz exact early-abandon scans when a
/// matrix is wide enough (`padded >= 128`). Multiple of 16 for SDOT alignment.
pub(crate) const PREFIX_LEN: usize = 64;

#[inline]
pub(crate) fn prefix_len_for(padded: usize) -> usize {
  if padded >= 128 { PREFIX_LEN } else { 0 }
}

/// Row-major i8 matrix with per-row dequantization scale, precomputed self term, and
/// per-row upper-bounded suffix L2 norm (`‖s · codes[prefix..]‖₂`) for exact
/// Cauchy–Schwarz early-abandon scans on front-loaded spectra (such as eigenbasis-rotated
/// learned embeddings). Columns are [`PodColumn`]s: owned when built, zero-copy mapped
/// sections when loaded from disk.
pub(crate) struct QuantMatrix {
  /// Logical dimensionality (as embedded).
  dim: usize,
  /// Row stride: `dim` rounded up to a multiple of 16 so vector loops need no tail; the
  /// padding lanes are zero in every row and the query, contributing exactly nothing.
  padded: usize,
  /// Prefix width (`PREFIX_LEN` when `padded >= 128`, else `0`).
  prefix: usize,
  pub(crate) scales: PodColumn<f32>,
  pub(crate) snorm: PodColumn<f32>,
  pub(crate) suffix_norm: PodColumn<f32>,
  pub(crate) codes: PodColumn<i8>,
}

/// A quantized query: codes padded to the matrix stride, plus its scale algebra terms
/// and prefix/suffix energy split.
pub(crate) struct QuantQuery {
  pub codes: Vec<i8>,
  pub scale: f32,
  pub snorm: f32,
  /// Upper-bounded `‖scale · codes[prefix..]‖₂` (0.0 when `prefix == 0`).
  pub suffix_norm: f32,
  /// True when strictly more than half of the query's quantized squared norm sits in
  /// `0..prefix` (structural criterion: enables prefix early-abandon without hurting
  /// uniform-energy lexical-hash vectors).
  pub prefix_energy_dominant: bool,
}

/// Relative error bound of the f32 score `snorm + q.snorm - 2·scale·q.scale·dot`, plus the
/// f64-to-f32 cast of a bound on it: at most five roundings of unit `u = 2⁻²⁴` against the sum
/// of the term magnitudes (Higham, *Accuracy and Stability of Numerical Algorithms*, §3.1),
/// so `8u` is a strict cover.
const F32_SCORE_ROUNDING: f64 = 8.0 * (f32::EPSILON as f64 / 2.0);

/// Lower bound on the f32 score `snorm + query.snorm - 2·scale·query.scale·dot` of a row
/// whose dot over the first `prefix` coordinates is `dot_pre`. Cauchy-Schwarz bounds the
/// suffix cross term by `suffix_norm · query.suffix_norm` (`2.000_02` absorbs the stored
/// norms' own rounding), and [`F32_SCORE_ROUNDING`] keeps the bound at or below the f32
/// score, so pruning on `lb > worst` skips only rows strictly worse than `worst`, never a
/// tie or a closer row.
#[inline]
pub(crate) fn prefix_lower_bound(
  snorm: f32,
  scale: f32,
  suffix_norm: f32,
  dot_pre: i32,
  query: &QuantQuery,
) -> f32 {
  let snorm = snorm as f64;
  let q_snorm = query.snorm as f64;
  let cross_pre = 2.0 * scale as f64 * query.scale as f64 * dot_pre as f64;
  let cross_suf = 2.000_02 * suffix_norm as f64 * query.suffix_norm as f64;
  let magnitude = snorm.abs() + q_snorm.abs() + cross_pre.abs() + cross_suf;
  (snorm + q_snorm - cross_pre - cross_suf - F32_SCORE_ROUNDING * magnitude) as f32
}

/// Quantize one row: `scale = max|x| / 127`, codes rounded to nearest. Exactly reversible
/// ordering-wise for the common case; the all-zero row gets scale 0 and a zero self term.
/// Deterministic random rotation (RaBitQ-style fast JL transform): three rounds of
/// {seeded ±1 sign flips → 64-point fast Walsh-Hadamard per block → seeded permutation}.
/// An L2 isometry (up to one global power-of-two scale), pure function of
/// (row, ROTATION_SEED) — byte-deterministic everywhere.
///
/// NOT applied to the i8 tier: gated on-corpus and rejected there (pool recall 0.9812 →
/// 0.9469 — the spiky lexical-hash coordinates the rotation smooths out were acting as
/// natural navigation signposts, and at 8 bits the fidelity gain cannot repay that; see
/// docs/wip/ANN_FRONTIER.md). Retained as the foundation the 1-bit RaBitQ tier requires:
/// sign-bit codes are only unbiased estimators AFTER this rotation.
// Dead-code allowances: consumed by the 1-bit RaBitQ tier (in progress) and pinned by the
// rotation_tests module meanwhile; release builds see no callers yet.
#[allow(dead_code)]
const ROTATION_SEED: u64 = 0x0051_7AC1_ED07_A7E5;
#[allow(dead_code)]
const ROTATION_ROUNDS: usize = 3;

#[inline]
#[allow(dead_code)]
fn splitmix64(state: &mut u64) -> u64 {
  *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
  let mut z = *state;
  z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
  z ^ (z >> 31)
}

#[allow(dead_code)]
fn fht64(block: &mut [f32]) {
  debug_assert_eq!(block.len(), 64);
  let mut h = 1;
  while h < 64 {
    let mut i = 0;
    while i < 64 {
      for j in i..i + h {
        let x = block[j];
        let y = block[j + h];
        block[j] = x + y;
        block[j + h] = x - y;
      }
      i += h * 2;
    }
    h *= 2;
  }
  // Exact power-of-two normalization (1/sqrt(64) = 2^-3): the transform stays an isometry
  // and every operation is exactly representable.
  for x in block.iter_mut() {
    *x *= 0.125;
  }
}

#[allow(dead_code)]
pub(crate) fn rotate_row(row: &mut [f32]) {
  let d = row.len();
  if d == 0 || d % 64 != 0 {
    return;
  }
  let mut state = ROTATION_SEED;
  for _round in 0..ROTATION_ROUNDS {
    // Seeded sign flips: one bit per element, drawn in fixed order.
    let mut bits = 0u64;
    let mut left = 0u32;
    for x in row.iter_mut() {
      if left == 0 {
        bits = splitmix64(&mut state);
        left = 64;
      }
      if bits & 1 == 1 {
        *x = -*x;
      }
      bits >>= 1;
      left -= 1;
    }
    for block in row.chunks_mut(64) {
      fht64(block);
    }
    // Seeded Fisher-Yates over the whole row: mixes across blocks between rounds.
    for i in (1..d).rev() {
      let j = (splitmix64(&mut state) % (i as u64 + 1)) as usize;
      row.swap(i, j);
    }
  }
}

pub(crate) fn quantize_row(row: &[f32], codes: &mut [i8]) -> (f32, f32) {
  let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
  if max_abs == 0.0 {
    codes.fill(0);
    return (0.0, 0.0);
  }
  let inv = 127.0 / max_abs;
  let scale = max_abs / 127.0;
  let mut norm2 = 0i64;
  for (slot, &x) in codes.iter_mut().zip(row) {
    let q = (x * inv).round() as i32;
    let q = q.clamp(-127, 127);
    *slot = q as i8;
    norm2 += (q * q) as i64;
  }
  (scale, scale * scale * norm2 as f32)
}

/// Upper-bounded suffix L2 norm `‖scale · codes[prefix..]‖₂` (rounded up by 1 ULP so
/// Cauchy–Schwarz lower bounds on squared L2 can never falsely prune due to rounding).
#[inline]
pub(crate) fn suffix_norm_of(codes: &[i8], scale: f32, prefix: usize) -> f32 {
  if prefix == 0 || prefix >= codes.len() || scale == 0.0 {
    return 0.0;
  }
  let mut norm2 = 0i64;
  for &c in &codes[prefix..] {
    let v = c as i64;
    norm2 += v * v;
  }
  if norm2 == 0 {
    return 0.0;
  }
  let exact = scale as f64 * (norm2 as f64).sqrt();
  (exact as f32).next_up()
}

impl QuantMatrix {
  /// Row stride (dim padded to a 16 multiple) — overlay rows must match it exactly.
  pub(crate) fn padded(&self) -> usize {
    self.padded
  }

  /// Prefix length for Cauchy–Schwarz exact early-abandon (`PREFIX_LEN` when
  /// `padded >= 128`, else `0`).
  #[inline]
  pub(crate) fn prefix_len(&self) -> usize {
    self.prefix
  }

  /// Build by filling and quantizing one row at a time, in parallel — the full-precision
  /// matrix never exists (at kernel scale it was 2.9 GB of pure transient).
  pub fn from_rows<F: Fn(usize, &mut [f32]) + Sync>(n: usize, dim: usize, fill: F) -> Self {
    let padded = dim.next_multiple_of(16);
    let prefix = prefix_len_for(padded);
    let mut codes = vec![0i8; n * padded];
    let mut scales = vec![0.0f32; n];
    let mut snorm = vec![0.0f32; n];
    let mut suffix_norm = vec![0.0f32; n];
    codes
      .par_chunks_mut(padded)
      .zip(scales.par_iter_mut())
      .zip(snorm.par_iter_mut())
      .zip(suffix_norm.par_iter_mut())
      .enumerate()
      .for_each_init(
        || vec![0.0f32; dim],
        |row, (i, (((row_codes, scale), self_term), suf))| {
          row.fill(0.0);
          fill(i, row);
          let (s, sn) = quantize_row(row, &mut row_codes[..dim]);
          *scale = s;
          *self_term = sn;
          *suf = suffix_norm_of(row_codes, s, prefix);
        },
      );
    Self {
      dim,
      padded,
      prefix,
      scales: PodColumn::from_vec(scales),
      snorm: PodColumn::from_vec(snorm),
      suffix_norm: PodColumn::from_vec(suffix_norm),
      codes: PodColumn::from_vec(codes),
    }
  }

  /// Rewrap already-built columns (the load path — typically mapped sections).
  /// `codes.len()` must be `scales.len() * dim.next_multiple_of(16)`.
  pub fn from_columns(
    dim: usize,
    scales: PodColumn<f32>,
    snorm: PodColumn<f32>,
    suffix_norm: PodColumn<f32>,
    codes: PodColumn<i8>,
  ) -> Self {
    let padded = dim.next_multiple_of(16);
    let prefix = prefix_len_for(padded);
    debug_assert_eq!(codes.len(), scales.len() * padded);
    debug_assert_eq!(scales.len(), snorm.len());
    debug_assert_eq!(scales.len(), suffix_norm.len());
    Self {
      dim,
      padded,
      prefix,
      scales,
      snorm,
      suffix_norm,
      codes,
    }
  }

  pub fn len(&self) -> usize {
    self.scales.len()
  }

  pub fn dim(&self) -> usize {
    self.dim
  }

  #[inline]
  pub fn row_codes(&self, i: u32) -> &[i8] {
    &self.codes[i as usize * self.padded..(i as usize + 1) * self.padded]
  }

  /// Quantize an (already normalized, `dim`-length) query with the same scheme as rows.
  pub fn quantize_query(&self, query: &[f32]) -> QuantQuery {
    let mut codes = vec![0i8; self.padded];
    let (scale, snorm) = quantize_row(&query[..self.dim], &mut codes[..self.dim]);
    let suffix_norm = suffix_norm_of(&codes, scale, self.prefix);
    let prefix_energy_dominant = if self.prefix > 0 && scale > 0.0 {
      let pre_n2: i64 = codes[..self.prefix].iter().map(|&c| (c as i64) * (c as i64)).sum();
      let suf_n2: i64 = codes[self.prefix..].iter().map(|&c| (c as i64) * (c as i64)).sum();
      pre_n2 > suf_n2
    } else {
      false
    };
    QuantQuery {
      codes,
      scale,
      snorm,
      suffix_norm,
      prefix_energy_dominant,
    }
  }

  /// Stage row `i`'s codes into cache (the beam loop's next-neighbor prefetch).
  #[inline]
  pub fn prefetch_row(&self, i: u32) {
    // The whole row, not just its first cache line: a 256-byte row spans 2 lines on Apple
    // Silicon (128 B) and 4 on x86 (64 B); prefetching at a 64 B stride covers both layouts
    // (a second hint into an already-staged 128 B line is a no-op).
    let base = self.codes[i as usize * self.padded..].as_ptr();
    let mut off = 0usize;
    while off < self.padded {
      // SAFETY: `base + off` stays inside row `i`'s `padded`-byte allocation.
      vorpal_mem::prefetch_read(unsafe { base.add(off) });
      off += 64;
    }
  }

  /// Squared L2 between dequantized rows `a` and `b`.
  #[inline]
  pub fn dist_sq(&self, a: u32, b: u32) -> f32 {
    let dot = dot_i8(self.row_codes(a), self.row_codes(b));
    self.snorm[a as usize] + self.snorm[b as usize]
      - 2.0 * self.scales[a as usize] * self.scales[b as usize] * dot as f32
  }

  /// Four [`QuantMatrix::dist_sq`] evaluations against one shared row, batched so the four
  /// candidates' memory stalls overlap. Per-pair arithmetic identical to the single form.
  #[inline]
  pub fn dist_sq_x4(&self, rows: [u32; 4], q: u32) -> [f32; 4] {
    let qc = self.row_codes(q);
    let dots = dot_i8_x4(
      [
        self.row_codes(rows[0]),
        self.row_codes(rows[1]),
        self.row_codes(rows[2]),
        self.row_codes(rows[3]),
      ],
      qc,
    );
    let qs = self.scales[q as usize];
    let qn = self.snorm[q as usize];
    let mut out = [0.0f32; 4];
    for k in 0..4 {
      let i = rows[k] as usize;
      out[k] = self.snorm[i] + qn - 2.0 * self.scales[i] * qs * dots[k] as f32;
    }
    out
  }

  /// Squared L2 between dequantized row `i` and a quantized query.
  /// Four [`QuantMatrix::dist_to_query`] evaluations batched through the 4-row dot kernel,
  /// so the rows' memory stalls overlap — the scan's inner loop. Per-row arithmetic is
  /// identical to the single form.
  #[inline]
  pub fn dist_to_query_x4(&self, rows: [u32; 4], query: &QuantQuery) -> [f32; 4] {
    let dots = dot_i8_x4(
      [
        self.row_codes(rows[0]),
        self.row_codes(rows[1]),
        self.row_codes(rows[2]),
        self.row_codes(rows[3]),
      ],
      &query.codes,
    );
    let mut out = [0.0f32; 4];
    for k in 0..4 {
      let i = rows[k] as usize;
      out[k] = self.snorm[i] + query.snorm - 2.0 * self.scales[i] * query.scale * dots[k] as f32;
    }
    out
  }

  #[inline]
  pub fn dist_to_query(&self, i: u32, query: &QuantQuery) -> f32 {
    let dot = dot_i8(self.row_codes(i), &query.codes);
    self.snorm[i as usize] + query.snorm - 2.0 * self.scales[i as usize] * query.scale * dot as f32
  }

  /// Four-row batched prefix dot + [`prefix_lower_bound`] per row: `lb[k]` never exceeds
  /// `dist_to_query(rows[k], query)`, so any row with `lb[k] > heap_threshold` is strictly
  /// impossible to enter top-k.
  #[inline]
  pub fn dist_to_query_prefix_lb_x4(&self, rows: [u32; 4], query: &QuantQuery) -> ([i32; 4], [f32; 4]) {
    let p = self.prefix;
    let qp = &query.codes[..p];
    let dots = dot_i8_x4(
      [
        &self.row_codes(rows[0])[..p],
        &self.row_codes(rows[1])[..p],
        &self.row_codes(rows[2])[..p],
        &self.row_codes(rows[3])[..p],
      ],
      qp,
    );
    let mut lbs = [0.0f32; 4];
    for k in 0..4 {
      let i = rows[k] as usize;
      lbs[k] = prefix_lower_bound(self.snorm[i], self.scales[i], self.suffix_norm[i], dots[k], query);
    }
    (dots, lbs)
  }

  /// Single-row prefix dot + [`prefix_lower_bound`] on `dist_to_query`.
  #[inline]
  pub fn dist_to_query_prefix_lb(&self, row: u32, query: &QuantQuery) -> (i32, f32) {
    let p = self.prefix;
    let dot_pre = dot_i8(&self.row_codes(row)[..p], &query.codes[..p]);
    let i = row as usize;
    let lb = prefix_lower_bound(self.snorm[i], self.scales[i], self.suffix_norm[i], dot_pre, query);
    (dot_pre, lb)
  }

  /// Complete an exact `dist_to_query` evaluation from a survivor's prefix dot `dot_pre`.
  /// Because `dot_pre + dot_suf == dot_i8(full_row, full_query)` in exact integer
  /// arithmetic, the returned f32 is bit-identical to [`QuantMatrix::dist_to_query`].
  #[inline]
  pub fn finish_dist_from_prefix(&self, row: u32, dot_pre: i32, query: &QuantQuery) -> f32 {
    let p = self.prefix;
    let dot_suf = dot_i8(&self.row_codes(row)[p..], &query.codes[p..]);
    let dot = dot_pre + dot_suf;
    let i = row as usize;
    self.snorm[i] + query.snorm - 2.0 * self.scales[i] * query.scale * dot as f32
  }
}

/// Shared interface over quantized vector matrices (`QuantMatrix` i8 and `QuantMatrixQ4`
/// rotated 4-bit) so [`crate::vamana::Vamana::build`] monomorphizes with zero overhead.
pub(crate) trait QuantSpace: Sync {
  fn len(&self) -> usize;
  fn approx_medoid(&self) -> u32;
  fn dist_sq(&self, a: u32, b: u32) -> f32;
  fn dist_sq_x4(&self, rows: [u32; 4], q: u32) -> [f32; 4];
  fn prefetch_row(&self, i: u32);
  /// Hash of row `i`'s stored representation: its codes plus every per-row scalar the
  /// distance reads. Equal rows hash equal.
  fn row_hash(&self, i: u32) -> u64;
  /// Whether rows `a` and `b` store identical representations (so every distance from
  /// either is identical).
  fn same_row(&self, a: u32, b: u32) -> bool;
}

fn hash_row(codes: &[impl std::hash::Hash], scalars: [f32; 2]) -> u64 {
  use std::hash::{Hash, Hasher};
  let mut h = std::hash::DefaultHasher::new();
  codes.hash(&mut h);
  scalars.map(f32::to_bits).hash(&mut h);
  h.finish()
}

impl QuantSpace for QuantMatrix {
  #[inline]
  fn len(&self) -> usize {
    QuantMatrix::len(self)
  }

  fn approx_medoid(&self) -> u32 {
    let n = self.len();
    if n == 0 {
      return 0;
    }
    let dim = self.dim();
    let mut centroid = vec![0.0f32; dim];
    for i in 0..n as u32 {
      let scale = self.scales[i as usize];
      for (c, &q) in centroid.iter_mut().zip(self.row_codes(i)) {
        *c += scale * q as f32;
      }
    }
    for c in centroid.iter_mut() {
      *c /= n as f32;
    }
    let query: QuantQuery = self.quantize_query(&centroid);
    (0..n as u32)
      .into_par_iter()
      .map(|i| (self.dist_to_query(i, &query), i))
      .reduce_with(|a, b| if a <= b { a } else { b })
      .map(|(_, i)| i)
      .unwrap_or(0)
  }

  #[inline]
  fn dist_sq(&self, a: u32, b: u32) -> f32 {
    QuantMatrix::dist_sq(self, a, b)
  }

  #[inline]
  fn dist_sq_x4(&self, rows: [u32; 4], q: u32) -> [f32; 4] {
    QuantMatrix::dist_sq_x4(self, rows, q)
  }

  #[inline]
  fn prefetch_row(&self, i: u32) {
    QuantMatrix::prefetch_row(self, i);
  }

  fn row_hash(&self, i: u32) -> u64 {
    let i = i as usize;
    hash_row(self.row_codes(i as u32), [self.scales[i], self.snorm[i]])
  }

  fn same_row(&self, a: u32, b: u32) -> bool {
    let (ai, bi) = (a as usize, b as usize);
    self.row_codes(a) == self.row_codes(b)
      && self.scales[ai].to_bits() == self.scales[bi].to_bits()
      && self.snorm[ai].to_bits() == self.snorm[bi].to_bits()
  }
}

/// Row-major **4-bit RaBitQ-rotated** vector matrix (`QuantMatrixQ4`, Wave B3):
/// applies the deterministic 3-round Walsh-Hadamard isometry [`rotate_row`] (eliminating
/// transformer outlier coordinates before 4-bit quantization) and packs two signed 4-bit
/// symmetric codes `q ∈ [-7, +7]` (biased by `+8` into `[1, 15]`) per byte — cutting
/// memory/disk footprint **2× vs i8** (384 B/row at dim=768) while preserving >0.996 cosine
/// fidelity and **100% bit-identical cross-OS/ISA/thread integer dot products**!
pub(crate) struct QuantMatrixQ4 {
  dim: usize,
  /// `dim` rounded up to a multiple of 64 (for `rotate_row` and 32-byte packed SIMD).
  padded: usize,
  /// `padded / 2` bytes per row (always a multiple of 32).
  packed_stride: usize,
  pub(crate) scales: PodColumn<f32>,
  pub(crate) snorm: PodColumn<f32>,
  pub(crate) codes: PodColumn<u8>,
}

/// Asymmetric 8-bit rotated query against 4-bit packed rows: pre-split into contiguous
/// `q_even` (dims `0, 2, 4, ...`) and `q_odd` (dims `1, 3, 5, ...`) arrays so SIMD loads
/// 32 dimensions per 16-byte packed row read.
pub(crate) struct QuantQueryQ4 {
  pub q_even: Vec<i8>,
  pub q_odd: Vec<i8>,
  pub scale: f32,
  pub snorm: f32,
}

/// Quantize one already-rotated `padded`-length row into `padded / 2` packed 4-bit bytes
/// (`lo = (q_even + 8) & 0x0F`, `hi = (q_odd + 8) << 4`, `q ∈ [-7, +7]`).
fn quantize_rotated_row_q4(rotated: &[f32], packed_out: &mut [u8]) -> (f32, f32) {
  debug_assert_eq!(rotated.len(), packed_out.len() * 2);
  let max_abs = rotated.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
  if max_abs == 0.0 {
    // Biased zero = 8 in both nibbles (`0x88`).
    packed_out.fill(0x88);
    return (0.0, 0.0);
  }
  let inv = 7.0 / max_abs;
  let scale = max_abs / 7.0;
  let mut norm2 = 0i64;
  for (slot, pair) in packed_out.iter_mut().zip(rotated.chunks_exact(2)) {
    let q0 = (pair[0] * inv).round().clamp(-7.0, 7.0) as i32;
    let q1 = (pair[1] * inv).round().clamp(-7.0, 7.0) as i32;
    norm2 += (q0 * q0 + q1 * q1) as i64;
    let lo = (q0 + 8) as u8;
    let hi = (q1 + 8) as u8;
    *slot = (lo & 0x0F) | (hi << 4);
  }
  (scale, scale * scale * norm2 as f32)
}

impl QuantMatrixQ4 {
  /// Build in parallel by streaming one rotated f32 row at a time into 4-bit packed codes.
  pub fn from_rows<F: Fn(usize, &mut [f32]) + Sync>(n: usize, dim: usize, fill: F) -> Self {
    let padded = dim.next_multiple_of(64);
    let packed_stride = padded / 2;
    let mut codes = vec![0x88u8; n * packed_stride];
    let mut scales = vec![0.0f32; n];
    let mut snorm = vec![0.0f32; n];
    codes
      .par_chunks_mut(packed_stride)
      .zip(scales.par_iter_mut())
      .zip(snorm.par_iter_mut())
      .enumerate()
      .for_each_init(
        || vec![0.0f32; padded],
        |row, (i, ((row_codes, scale), self_term))| {
          row.fill(0.0);
          fill(i, &mut row[..dim]);
          rotate_row(row);
          let (s, sn) = quantize_rotated_row_q4(row, row_codes);
          *scale = s;
          *self_term = sn;
        },
      );
    Self {
      dim,
      padded,
      packed_stride,
      scales: PodColumn::from_vec(scales),
      snorm: PodColumn::from_vec(snorm),
      codes: PodColumn::from_vec(codes),
    }
  }

  /// Rewrap already-persisted mapped columns.
  pub fn from_columns(
    dim: usize,
    scales: PodColumn<f32>,
    snorm: PodColumn<f32>,
    codes: PodColumn<u8>,
  ) -> Self {
    let padded = dim.next_multiple_of(64);
    let packed_stride = padded / 2;
    debug_assert_eq!(codes.len(), scales.len() * packed_stride);
    debug_assert_eq!(scales.len(), snorm.len());
    Self {
      dim,
      padded,
      packed_stride,
      scales,
      snorm,
      codes,
    }
  }

  /// Permute all rows according to `new_to_old` (used by BFS/community graph layout).
  pub fn permute(&self, new_to_old: &[u32]) -> Self {
    let n = new_to_old.len();
    let stride = self.packed_stride;
    let mut scales = vec![0.0f32; n];
    let mut snorm = vec![0.0f32; n];
    let mut codes = vec![0u8; n * stride];
    for (new_idx, &old_u32) in new_to_old.iter().enumerate() {
      let old = old_u32 as usize;
      scales[new_idx] = self.scales[old];
      snorm[new_idx] = self.snorm[old];
      codes[new_idx * stride..(new_idx + 1) * stride]
        .copy_from_slice(&self.codes[old * stride..(old + 1) * stride]);
    }
    Self {
      dim: self.dim,
      padded: self.padded,
      packed_stride: stride,
      scales: PodColumn::from_vec(scales),
      snorm: PodColumn::from_vec(snorm),
      codes: PodColumn::from_vec(codes),
    }
  }

  #[inline]
  pub fn len(&self) -> usize {
    self.scales.len()
  }

  #[cfg(test)]
  #[inline]
  pub fn packed_stride(&self) -> usize {
    self.packed_stride
  }

  #[inline]
  pub fn row_codes(&self, i: u32) -> &[u8] {
    let s = self.packed_stride;
    &self.codes[i as usize * s..(i as usize + 1) * s]
  }

  /// Rotate and asymmetrically 8-bit quantize a normalized `dim`-length query.
  pub fn quantize_query(&self, query: &[f32]) -> QuantQueryQ4 {
    let mut rot = vec![0.0f32; self.padded];
    let take = query.len().min(self.dim);
    rot[..take].copy_from_slice(&query[..take]);
    rotate_row(&mut rot);
    let mut q_i8 = vec![0i8; self.padded];
    let (scale, snorm) = quantize_row(&rot, &mut q_i8);
    let mut q_even = Vec::with_capacity(self.packed_stride);
    let mut q_odd = Vec::with_capacity(self.packed_stride);
    for pair in q_i8.chunks_exact(2) {
      q_even.push(pair[0]);
      q_odd.push(pair[1]);
    }
    QuantQueryQ4 {
      q_even,
      q_odd,
      scale,
      snorm,
    }
  }

  /// Unpack a stored 4-bit row `q` into `(q_even, q_odd)` signed `i8` halves for exact
  /// row-to-row distance evaluation during Vamana graph construction.
  #[inline]
  fn unpack_row_halves(&self, row: u32) -> (Vec<i8>, Vec<i8>) {
    let packed = self.row_codes(row);
    let mut even = Vec::with_capacity(packed.len());
    let mut odd = Vec::with_capacity(packed.len());
    for &b in packed {
      even.push(((b & 0x0F) as i8) - 8);
      odd.push(((b >> 4) as i8) - 8);
    }
    (even, odd)
  }

  #[inline]
  pub fn prefetch_row(&self, i: u32) {
    let base = self.codes[i as usize * self.packed_stride..].as_ptr();
    let mut off = 0usize;
    while off < self.packed_stride {
      // SAFETY: `base + off` stays inside row `i`'s allocation.
      vorpal_mem::prefetch_read(unsafe { base.add(off) });
      off += 64;
    }
  }

  #[inline]
  pub fn dist_to_query(&self, i: u32, query: &QuantQueryQ4) -> f32 {
    let dot = dot_q4_i8(self.row_codes(i), &query.q_even, &query.q_odd);
    self.snorm[i as usize] + query.snorm
      - 2.0 * self.scales[i as usize] * query.scale * dot as f32
  }

  #[inline]
  pub fn dist_to_query_x4(&self, rows: [u32; 4], query: &QuantQueryQ4) -> [f32; 4] {
    let dots = dot_q4_i8_x4(
      [
        self.row_codes(rows[0]),
        self.row_codes(rows[1]),
        self.row_codes(rows[2]),
        self.row_codes(rows[3]),
      ],
      &query.q_even,
      &query.q_odd,
    );
    let mut out = [0.0f32; 4];
    for k in 0..4 {
      let i = rows[k] as usize;
      out[k] = self.snorm[i] + query.snorm - 2.0 * self.scales[i] * query.scale * dots[k] as f32;
    }
    out
  }
}

impl QuantSpace for QuantMatrixQ4 {
  #[inline]
  fn len(&self) -> usize {
    QuantMatrixQ4::len(self)
  }

  fn approx_medoid(&self) -> u32 {
    let n = self.len();
    if n == 0 {
      return 0;
    }
    // Compute rotated centroid directly in rotated space (avoiding an inverse rotation!).
    let mut centroid = vec![0.0f32; self.padded];
    for i in 0..n as u32 {
      let s = self.scales[i as usize];
      let packed = self.row_codes(i);
      for (k, &b) in packed.iter().enumerate() {
        centroid[2 * k] += s * (((b & 0x0F) as i32) - 8) as f32;
        centroid[2 * k + 1] += s * (((b >> 4) as i32) - 8) as f32;
      }
    }
    let inv_n = 1.0 / n as f32;
    for c in &mut centroid {
      *c *= inv_n;
    }
    let mut q_i8 = vec![0i8; self.padded];
    let (scale, snorm) = quantize_row(&centroid, &mut q_i8);
    let mut q_even = Vec::with_capacity(self.packed_stride);
    let mut q_odd = Vec::with_capacity(self.packed_stride);
    for pair in q_i8.chunks_exact(2) {
      q_even.push(pair[0]);
      q_odd.push(pair[1]);
    }
    let query = QuantQueryQ4 { q_even, q_odd, scale, snorm };
    (0..n as u32)
      .into_par_iter()
      .map(|i| (self.dist_to_query(i, &query), i))
      .reduce_with(|a, b| if a <= b { a } else { b })
      .map(|(_, i)| i)
      .unwrap_or(0)
  }

  #[inline]
  fn dist_sq(&self, a: u32, b: u32) -> f32 {
    let (be, bo) = self.unpack_row_halves(b);
    let dot = dot_q4_i8(self.row_codes(a), &be, &bo);
    self.snorm[a as usize] + self.snorm[b as usize]
      - 2.0 * self.scales[a as usize] * self.scales[b as usize] * dot as f32
  }

  #[inline]
  fn dist_sq_x4(&self, rows: [u32; 4], q: u32) -> [f32; 4] {
    let (qe, qo) = self.unpack_row_halves(q);
    let dots = dot_q4_i8_x4(
      [
        self.row_codes(rows[0]),
        self.row_codes(rows[1]),
        self.row_codes(rows[2]),
        self.row_codes(rows[3]),
      ],
      &qe,
      &qo,
    );
    let qs = self.scales[q as usize];
    let qn = self.snorm[q as usize];
    let mut out = [0.0f32; 4];
    for k in 0..4 {
      let i = rows[k] as usize;
      out[k] = self.snorm[i] + qn - 2.0 * self.scales[i] * qs * dots[k] as f32;
    }
    out
  }

  #[inline]
  fn prefetch_row(&self, i: u32) {
    QuantMatrixQ4::prefetch_row(self, i);
  }

  fn row_hash(&self, i: u32) -> u64 {
    let i = i as usize;
    hash_row(self.row_codes(i as u32), [self.scales[i], self.snorm[i]])
  }

  fn same_row(&self, a: u32, b: u32) -> bool {
    let (ai, bi) = (a as usize, b as usize);
    self.row_codes(a) == self.row_codes(b)
      && self.scales[ai].to_bits() == self.scales[bi].to_bits()
      && self.snorm[ai].to_bits() == self.snorm[bi].to_bits()
  }
}

/// Exact unique analytical Lloyd-Max fixed point `t*` for the 2-bit odd-integer symmetric
/// codebook `{-3, -1, +1, +3}` on a standard normal coordinate `Z ~ N(0, 1)`:
/// solves `t = 2 · E[Z · c(Z)] / E[c(Z)²] = 2 · sqrt(2/π) · (1 + 2·exp(-t²/2)) / (1 + 8·erfc(t/√2))`.
/// Under random orthogonal Walsh-Hadamard rotation of any unit vector in `S^{D-1}`, each
/// coordinate follows `N(0, 1/D)`, so the exact threshold is `t* / sqrt(D)` (zero arbitrary
/// constants; expected cosine fidelity `E[⟨o, ō⟩] ≈ 0.9387`).
const RBQ2_STD_THRESHOLD: f32 = 0.995_686;

/// Row-major **2-bit RaBitQ+** vector matrix (`QuantMatrixRBQ2`, Wave C2):
/// applies the deterministic 3-round Walsh-Hadamard isometry [`rotate_row`], quantizes each
/// rotated coordinate to the 2-bit odd-integer codebook `y ∈ {-3, -1, +1, +3}` (`u ∈ {0..3}`,
/// `y = 2·u - 3`, packed 4 dims/byte = **192 B/row at dim=768**, 4× smaller than `i8` and
/// 2× smaller than `Q4`), and stores the exact per-row spherical RaBitQ+ correction factors:
/// - `o_dot_y = ⟨o, ō⟩` (unbiased inner-product estimator divisor: RaBitQ Theorem 3.1),
/// - `inv_y_norm = 1 / ‖y‖₂`,
/// - `err_norm = sqrt(1 - ⟨o, ō⟩²)` (exact deterministic spherical Cauchy–Schwarz residual).
pub(crate) struct QuantMatrixRBQ2 {
  #[cfg_attr(not(test), allow(dead_code))]
  dim: usize,
  /// `dim` rounded up to a multiple of 64 (for `rotate_row` and 16-byte packed SIMD).
  padded: usize,
  /// `padded / 4` bytes per row (always a multiple of 16).
  packed_stride: usize,
  pub(crate) o_dot_y: PodColumn<f32>,
  pub(crate) inv_y_norm: PodColumn<f32>,
  pub(crate) err_norm: PodColumn<f32>,
  pub(crate) codes: PodColumn<u8>,
}

/// Asymmetric 8-bit rotated query against 2-bit RaBitQ+ packed rows: pre-split into 4
/// contiguous lanes of length `packed_stride = padded / 4` so each 16-byte SIMD load scores
/// 64 dimensions directly via exact signed `sdot` without unpack multiplies or bias subtracts
/// (`y · q = 2·(u · q) - 3·q_sum`).
pub(crate) struct QuantQueryRBQ2 {
  pub q_lanes: [Vec<i8>; 4],
  pub q_sum: i32,
  pub scale: f32,
  /// Exact residual L2 norm `‖q_rot - scale · q_i8‖₂` (upper-bounded by +1 ULP) so
  /// spherical Cauchy–Schwarz lower bounds remain 100% sound under i8 query quantization.
  pub q_err_norm: f32,
}

/// Quantize one already-rotated `padded`-length vector into `padded / 4` packed 2-bit RaBitQ+
/// bytes (`y_j = 2·u_j - 3 ∈ {-3, -1, +1, +3}`), returning `(o_dot_y, inv_y_norm, err_norm)`.
pub(crate) fn quantize_rotated_row_rbq2(rotated: &[f32], packed_out: &mut [u8]) -> (f32, f32, f32) {
  let d = rotated.len();
  debug_assert_eq!(d, packed_out.len() * 4);
  let norm2: f64 = rotated.iter().map(|&x| (x as f64) * (x as f64)).sum();
  if norm2 <= 0.0 || !norm2.is_finite() {
    packed_out.fill(0);
    return (0.0, 0.0, 0.0);
  }
  let inv_norm = 1.0 / norm2.sqrt();
  // Exact analytical threshold in rotated unit-sphere coordinates: t* / sqrt(D).
  let thresh = (RBQ2_STD_THRESHOLD as f64) / (d as f64).sqrt();
  let mut dot_o_y = 0.0f64;
  let mut y_norm2 = 0i64;
  for (slot, quad) in packed_out.iter_mut().zip(rotated.chunks_exact(4)) {
    let mut byte = 0u8;
    for (lane, &raw) in quad.iter().enumerate() {
      let o = (raw as f64) * inv_norm;
      let u: u8 = if o < -thresh {
        0
      } else if o < 0.0 {
        1
      } else if o < thresh {
        2
      } else {
        3
      };
      let y = (u as i32) * 2 - 3;
      dot_o_y += o * (y as f64);
      y_norm2 += (y * y) as i64;
      byte |= u << (lane * 2);
    }
    *slot = byte;
  }
  let y_norm = (y_norm2 as f64).sqrt();
  let inv_y_norm = 1.0 / y_norm;
  let o_dot_y = (dot_o_y * inv_y_norm).clamp(0.0, 1.0);
  let err_norm = (1.0 - o_dot_y * o_dot_y).max(0.0).sqrt();
  (o_dot_y as f32, inv_y_norm as f32, (err_norm as f32).next_up())
}

/// Rotate and asymmetrically 8-bit quantize a normalized `dim`-length query for 2-bit RaBitQ+.
pub(crate) fn quantize_query_rbq2(dim: usize, query: &[f32]) -> QuantQueryRBQ2 {
  let padded = dim.next_multiple_of(64);
  let packed_stride = padded / 4;
  let mut rot = vec![0.0f32; padded];
  let take = query.len().min(dim);
  rot[..take].copy_from_slice(&query[..take]);
  let norm2: f64 = rot.iter().map(|&x| (x as f64) * (x as f64)).sum();
  if norm2 > 0.0 && norm2.is_finite() {
    let inv = (1.0 / norm2.sqrt()) as f32;
    for x in &mut rot {
      *x *= inv;
    }
  }
  rotate_row(&mut rot);
  let mut q_i8 = vec![0i8; padded];
  let (scale, _) = quantize_row(&rot, &mut q_i8);
  let mut q_lanes = [
    Vec::with_capacity(packed_stride),
    Vec::with_capacity(packed_stride),
    Vec::with_capacity(packed_stride),
    Vec::with_capacity(packed_stride),
  ];
  let mut q_sum = 0i32;
  let mut err2 = 0.0f64;
  for (quad_q, quad_r) in q_i8.chunks_exact(4).zip(rot.chunks_exact(4)) {
    for lane in 0..4 {
      let qi = quad_q[lane];
      q_lanes[lane].push(qi);
      q_sum += qi as i32;
      let diff = quad_r[lane] as f64 - (scale as f64) * (qi as f64);
      err2 += diff * diff;
    }
  }
  let q_err_norm = (err2.sqrt() as f32).next_up();
  QuantQueryRBQ2 {
    q_lanes,
    q_sum,
    scale,
    q_err_norm,
  }
}

/// Evaluate RaBitQ+ unbiased squared L2 distance from a raw integer dot `y · q_i8` and
/// stored per-row factors `(o_dot_y, inv_y_norm)`.
#[inline]
pub(crate) fn rbq2_dist_from_dot(
  dot: i32,
  o_dot_y: f32,
  inv_y_norm: f32,
  q_scale: f32,
) -> f32 {
  if o_dot_y <= 0.0 || inv_y_norm <= 0.0 || q_scale <= 0.0 {
    return 2.0;
  }
  let c_bar = (dot as f32) * q_scale * inv_y_norm;
  let cos_est = (c_bar / o_dot_y).clamp(-1.0, 1.0);
  (2.0 - 2.0 * cos_est).max(0.0)
}

/// Exact deterministic spherical Cauchy–Schwarz lower bound on true squared L2 distance
/// `‖o - q‖² = 2 - 2⟨o, q⟩` for any unit vectors `o, q ∈ S^{D-1}`:
/// `⟨o, q⟩ ≤ ⟨o, ō⟩⟨ō, q⟩ + √(1 - ⟨o, ō⟩²)√(1 - ⟨ō, q⟩²) + ‖q - q̂‖₂`.
#[inline]
#[allow(dead_code)]
pub(crate) fn rbq2_dist_lower_bound(
  dot: i32,
  o_dot_y: f32,
  inv_y_norm: f32,
  err_norm: f32,
  q_scale: f32,
  q_err_norm: f32,
) -> f32 {
  if o_dot_y <= 0.0 || inv_y_norm <= 0.0 || q_scale <= 0.0 {
    return 0.0;
  }
  let c_bar = ((dot as f32) * q_scale * inv_y_norm).clamp(-1.0, 1.0);
  let sin_q = (1.0 - c_bar * c_bar).max(0.0).sqrt();
  let cos_ub = (o_dot_y * c_bar + err_norm * sin_q + q_err_norm + 1e-5).min(1.0);
  (2.0 - 2.0 * cos_ub).max(0.0)
}

impl QuantMatrixRBQ2 {
  /// Build in parallel by streaming one rotated f32 row at a time into 2-bit RaBitQ+ codes.
  pub fn from_rows<F: Fn(usize, &mut [f32]) + Sync>(n: usize, dim: usize, fill: F) -> Self {
    let padded = dim.next_multiple_of(64);
    let packed_stride = padded / 4;
    let mut codes = vec![0u8; n * packed_stride];
    let mut o_dot_y = vec![0.0f32; n];
    let mut inv_y_norm = vec![0.0f32; n];
    let mut err_norm = vec![0.0f32; n];
    codes
      .par_chunks_mut(packed_stride)
      .zip(o_dot_y.par_iter_mut())
      .zip(inv_y_norm.par_iter_mut())
      .zip(err_norm.par_iter_mut())
      .enumerate()
      .for_each_init(
        || vec![0.0f32; padded],
        |row, (i, (((row_codes, ody), iyn), err))| {
          row.fill(0.0);
          fill(i, &mut row[..dim]);
          rotate_row(row);
          let (c, inv, e) = quantize_rotated_row_rbq2(row, row_codes);
          *ody = c;
          *iyn = inv;
          *err = e;
        },
      );
    Self {
      dim,
      padded,
      packed_stride,
      o_dot_y: PodColumn::from_vec(o_dot_y),
      inv_y_norm: PodColumn::from_vec(inv_y_norm),
      err_norm: PodColumn::from_vec(err_norm),
      codes: PodColumn::from_vec(codes),
    }
  }

  #[inline]
  pub fn len(&self) -> usize {
    self.o_dot_y.len()
  }

  #[inline]
  pub fn packed_stride(&self) -> usize {
    self.packed_stride
  }

  #[inline]
  pub fn row_codes(&self, i: u32) -> &[u8] {
    let s = self.packed_stride;
    &self.codes[i as usize * s..(i as usize + 1) * s]
  }

  #[cfg(test)]
  pub fn quantize_query(&self, query: &[f32]) -> QuantQueryRBQ2 {
    quantize_query_rbq2(self.dim, query)
  }

  #[inline]
  pub fn prefetch_row(&self, i: u32) {
    let base = self.codes[i as usize * self.packed_stride..].as_ptr();
    let mut off = 0usize;
    while off < self.packed_stride {
      // SAFETY: `base + off` stays inside row `i`'s allocation.
      vorpal_mem::prefetch_read(unsafe { base.add(off) });
      off += 64;
    }
  }

  /// Unpack a stored 2-bit row `q` into 4 `i8` code lanes (`y ∈ {-3, -1, +1, +3}`) + sum
  /// for exact symmetric row-to-row RaBitQ+ distances during Vamana graph construction.
  #[inline]
  fn unpack_row_lanes(&self, row: u32) -> ([Vec<i8>; 4], i32) {
    let packed = self.row_codes(row);
    let mut lanes = [
      Vec::with_capacity(packed.len()),
      Vec::with_capacity(packed.len()),
      Vec::with_capacity(packed.len()),
      Vec::with_capacity(packed.len()),
    ];
    let mut sum = 0i32;
    for &b in packed {
      let y0 = ((b & 3) as i8) * 2 - 3;
      let y1 = (((b >> 2) & 3) as i8) * 2 - 3;
      let y2 = (((b >> 4) & 3) as i8) * 2 - 3;
      let y3 = ((b >> 6) as i8) * 2 - 3;
      lanes[0].push(y0);
      lanes[1].push(y1);
      lanes[2].push(y2);
      lanes[3].push(y3);
      sum += y0 as i32 + y1 as i32 + y2 as i32 + y3 as i32;
    }
    (lanes, sum)
  }

  #[inline]
  pub fn dist_to_query(&self, i: u32, query: &QuantQueryRBQ2) -> f32 {
    let dot = dot_rbq2_i8(
      self.row_codes(i),
      [
        &query.q_lanes[0],
        &query.q_lanes[1],
        &query.q_lanes[2],
        &query.q_lanes[3],
      ],
      query.q_sum,
    );
    rbq2_dist_from_dot(
      dot,
      self.o_dot_y[i as usize],
      self.inv_y_norm[i as usize],
      query.scale,
    )
  }

  #[inline]
  #[allow(dead_code)]
  pub fn dist_to_query_lower_bound(&self, i: u32, query: &QuantQueryRBQ2) -> f32 {
    let dot = dot_rbq2_i8(
      self.row_codes(i),
      [
        &query.q_lanes[0],
        &query.q_lanes[1],
        &query.q_lanes[2],
        &query.q_lanes[3],
      ],
      query.q_sum,
    );
    rbq2_dist_lower_bound(
      dot,
      self.o_dot_y[i as usize],
      self.inv_y_norm[i as usize],
      self.err_norm[i as usize],
      query.scale,
      query.q_err_norm,
    )
  }
}

impl QuantSpace for QuantMatrixRBQ2 {
  #[inline]
  fn len(&self) -> usize {
    QuantMatrixRBQ2::len(self)
  }

  fn approx_medoid(&self) -> u32 {
    let n = self.len();
    if n == 0 {
      return 0;
    }
    let mut centroid = vec![0.0f32; self.padded];
    for i in 0..n as u32 {
      let scale = self.inv_y_norm[i as usize];
      let packed = self.row_codes(i);
      for (k, &b) in packed.iter().enumerate() {
        centroid[4 * k] += scale * (((b & 3) as i32) * 2 - 3) as f32;
        centroid[4 * k + 1] += scale * ((((b >> 2) & 3) as i32) * 2 - 3) as f32;
        centroid[4 * k + 2] += scale * ((((b >> 4) & 3) as i32) * 2 - 3) as f32;
        centroid[4 * k + 3] += scale * (((b >> 6) as i32) * 2 - 3) as f32;
      }
    }
    let norm2: f64 = centroid.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = (1.0 / norm2.sqrt()) as f32;
      for c in &mut centroid {
        *c *= inv;
      }
    }
    let mut q_i8 = vec![0i8; self.padded];
    let (scale, _) = quantize_row(&centroid, &mut q_i8);
    let mut q_lanes = [
      Vec::with_capacity(self.packed_stride),
      Vec::with_capacity(self.packed_stride),
      Vec::with_capacity(self.packed_stride),
      Vec::with_capacity(self.packed_stride),
    ];
    let mut q_sum = 0i32;
    for quad in q_i8.chunks_exact(4) {
      for lane in 0..4 {
        q_lanes[lane].push(quad[lane]);
        q_sum += quad[lane] as i32;
      }
    }
    let query = QuantQueryRBQ2 {
      q_lanes,
      q_sum,
      scale,
      q_err_norm: 0.0,
    };
    (0..n as u32)
      .into_par_iter()
      .map(|i| (self.dist_to_query(i, &query), i))
      .reduce_with(|a, b| if a <= b { a } else { b })
      .map(|(_, i)| i)
      .unwrap_or(0)
  }

  #[inline]
  fn dist_sq(&self, a: u32, b: u32) -> f32 {
    if a == b {
      return 0.0;
    }
    let (lanes, sum_b) = self.unpack_row_lanes(b);
    let dot = dot_rbq2_i8(
      self.row_codes(a),
      [&lanes[0], &lanes[1], &lanes[2], &lanes[3]],
      sum_b,
    );
    let denom = self.o_dot_y[a as usize] * self.o_dot_y[b as usize];
    if denom <= 0.0 {
      return 2.0;
    }
    let c_bar = (dot as f32) * self.inv_y_norm[a as usize] * self.inv_y_norm[b as usize];
    let cos_est = (c_bar / denom).clamp(-1.0, 1.0);
    (2.0 - 2.0 * cos_est).max(0.0)
  }

  #[inline]
  fn dist_sq_x4(&self, rows: [u32; 4], q: u32) -> [f32; 4] {
    let (lanes, sum_q) = self.unpack_row_lanes(q);
    let dots = dot_rbq2_i8_x4(
      [
        self.row_codes(rows[0]),
        self.row_codes(rows[1]),
        self.row_codes(rows[2]),
        self.row_codes(rows[3]),
      ],
      [&lanes[0], &lanes[1], &lanes[2], &lanes[3]],
      sum_q,
    );
    let q_inv = self.inv_y_norm[q as usize];
    let q_ody = self.o_dot_y[q as usize];
    let mut out = [0.0f32; 4];
    for k in 0..4 {
      let a = rows[k];
      if a == q {
        out[k] = 0.0;
        continue;
      }
      let denom = self.o_dot_y[a as usize] * q_ody;
      if denom <= 0.0 {
        out[k] = 2.0;
      } else {
        let c_bar = (dots[k] as f32) * self.inv_y_norm[a as usize] * q_inv;
        let cos_est = (c_bar / denom).clamp(-1.0, 1.0);
        out[k] = (2.0 - 2.0 * cos_est).max(0.0);
      }
    }
    out
  }

  #[inline]
  fn prefetch_row(&self, i: u32) {
    QuantMatrixRBQ2::prefetch_row(self, i);
  }

  fn row_hash(&self, i: u32) -> u64 {
    let i = i as usize;
    hash_row(self.row_codes(i as u32), [self.o_dot_y[i], self.inv_y_norm[i]])
  }

  fn same_row(&self, a: u32, b: u32) -> bool {
    let (ai, bi) = (a as usize, b as usize);
    self.row_codes(a) == self.row_codes(b)
      && self.o_dot_y[ai].to_bits() == self.o_dot_y[bi].to_bits()
      && self.inv_y_norm[ai].to_bits() == self.inv_y_norm[bi].to_bits()
  }
}

/// Co-Located **Starling** 2-bit RaBitQ+ Node Store (`ANN8`, Wave C2):
/// packs each node `u`'s stable id, RaBitQ+ correction factors `(o_dot_y, inv_y_norm, err_norm)`,
/// out-degree, 2-bit RaBitQ+ code (`packed_stride` bytes), and neighbor list (`deg` u32 ids)
/// into ONE contiguous `u32`-aligned record ordered by deterministic BFS + Louvain community.
/// Eliminates scattered multi-column page faults during Vamana beam expansion.
pub(crate) struct StarlingStore {
  pub(crate) dim: usize,
  /// `packed_stride / 4` u32 words per row's 2-bit RaBitQ+ code.
  pub(crate) code_words: usize,
  /// Start word index inside `blob` for each node `0..n` (`len = n + 1`).
  pub(crate) offsets: PodColumn<u64>,
  /// Packed contiguous Starling node records (`[id_lo, id_hi, o_dot_y, inv_y_norm, err_norm, deg, rbq2_codes..., neighbors...]`).
  pub(crate) blob: PodColumn<u32>,
}

/// Fixed metadata header words per Starling node record:
/// `[id_lo, id_hi, o_dot_y_bits, inv_y_norm_bits, err_norm_bits, deg]`.
pub(crate) const STARLING_HEADER_WORDS: usize = 6;

impl StarlingStore {
  /// Assemble contiguous Starling node records from a BFS+community-reordered `Vamana`
  /// graph and `QuantMatrixRBQ2` using `new_to_old` (`new_row → old_row`).
  pub fn build(
    dim: usize,
    old_ids: &[u64],
    old_quant: &QuantMatrixRBQ2,
    new_to_old: &[u32],
    flat: &[u32],
    lens: &[u8],
    cap: usize,
  ) -> Self {
    let n = new_to_old.len();
    let packed_stride = old_quant.packed_stride();
    debug_assert_eq!(packed_stride % 4, 0);
    let code_words = packed_stride / 4;
    let total_edges: usize = lens.iter().map(|&l| l as usize).sum();
    let total_words = n * (STARLING_HEADER_WORDS + code_words) + total_edges;
    let mut offsets = Vec::with_capacity(n + 1);
    let mut blob = Vec::with_capacity(total_words);
    for (new_idx, &old_u32) in new_to_old.iter().enumerate() {
      offsets.push(blob.len() as u64);
      let old = old_u32 as usize;
      let id = old_ids[old];
      let deg = lens[new_idx] as u32;
      blob.push(id as u32);
      blob.push((id >> 32) as u32);
      blob.push(old_quant.o_dot_y[old].to_bits());
      blob.push(old_quant.inv_y_norm[old].to_bits());
      blob.push(old_quant.err_norm[old].to_bits());
      blob.push(deg);
      let code_bytes = old_quant.row_codes(old_u32);
      for chunk in code_bytes.chunks_exact(4) {
        blob.push(u32::from_ne_bytes(chunk.try_into().expect("4 bytes")));
      }
      let at = new_idx * cap;
      blob.extend_from_slice(&flat[at..at + deg as usize]);
    }
    offsets.push(blob.len() as u64);
    Self {
      dim,
      code_words,
      offsets: PodColumn::from_vec(offsets),
      blob: PodColumn::from_vec(blob),
    }
  }

  pub fn from_columns(dim: usize, offsets: PodColumn<u64>, blob: PodColumn<u32>) -> Self {
    let packed_stride = dim.next_multiple_of(64) / 4;
    let code_words = packed_stride / 4;
    Self {
      dim,
      code_words,
      offsets,
      blob,
    }
  }

  #[inline]
  pub fn len(&self) -> usize {
    self.offsets.len().saturating_sub(1)
  }

  #[inline]
  pub fn row_id(&self, u: u32) -> u64 {
    let start = self.offsets[u as usize] as usize;
    (self.blob[start] as u64) | ((self.blob[start + 1] as u64) << 32)
  }

  #[inline]
  pub fn row_factors(&self, u: u32) -> (f32, f32, f32) {
    let start = self.offsets[u as usize] as usize;
    (
      f32::from_bits(self.blob[start + 2]),
      f32::from_bits(self.blob[start + 3]),
      f32::from_bits(self.blob[start + 4]),
    )
  }

  #[inline]
  pub fn row_codes(&self, u: u32) -> &[u8] {
    let start = self.offsets[u as usize] as usize + STARLING_HEADER_WORDS;
    bytemuck::cast_slice(&self.blob[start..start + self.code_words])
  }

  #[inline]
  pub fn prefetch_node(&self, u: u32) {
    let start = self.offsets[u as usize] as usize;
    let end = self.offsets[u as usize + 1] as usize;
    let bytes = (end - start) * 4;
    let base = self.blob[start..].as_ptr() as *const u8;
    let mut off = 0usize;
    while off < bytes {
      // SAFETY: `base + off` stays within node `u`'s contiguous Starling record.
      vorpal_mem::prefetch_read(unsafe { base.add(off) });
      off += 64;
    }
  }

  pub fn quantize_query(&self, query: &[f32]) -> QuantQueryRBQ2 {
    quantize_query_rbq2(self.dim, query)
  }

  #[inline]
  pub fn dist_to_query(&self, u: u32, query: &QuantQueryRBQ2) -> f32 {
    let (o_dot_y, inv_y_norm, _) = self.row_factors(u);
    let dot = dot_rbq2_i8(
      self.row_codes(u),
      [
        &query.q_lanes[0],
        &query.q_lanes[1],
        &query.q_lanes[2],
        &query.q_lanes[3],
      ],
      query.q_sum,
    );
    rbq2_dist_from_dot(dot, o_dot_y, inv_y_norm, query.scale)
  }

  #[inline]
  pub fn dist_to_query_x4(&self, rows: [u32; 4], query: &QuantQueryRBQ2) -> [f32; 4] {
    let dots = dot_rbq2_i8_x4(
      [
        self.row_codes(rows[0]),
        self.row_codes(rows[1]),
        self.row_codes(rows[2]),
        self.row_codes(rows[3]),
      ],
      [
        &query.q_lanes[0],
        &query.q_lanes[1],
        &query.q_lanes[2],
        &query.q_lanes[3],
      ],
      query.q_sum,
    );
    let mut out = [0.0f32; 4];
    for k in 0..4 {
      let (o_dot_y, inv_y_norm, _) = self.row_factors(rows[k]);
      out[k] = rbq2_dist_from_dot(dots[k], o_dot_y, inv_y_norm, query.scale);
    }
    out
  }
}

/// Exact integer dot between one 2-bit RaBitQ+ packed row (`len = packed_stride`, multiple
/// of 16) and 4 pre-split `i8` query lanes: `Σ_j (2·u_j - 3)·q_j = 2·Σ_j(u_j·q_j) - 3·q_sum`.
/// Bit-identical across NEON `sdot`, AVX2 `pmaddwd`, and portable scalar.
pub(crate) fn dot_rbq2_i8(packed: &[u8], q_lanes: [&[i8]; 4], q_sum: i32) -> i32 {
  debug_assert_eq!(packed.len() % 16, 0);
  debug_assert!(q_lanes.iter().all(|l| l.len() == packed.len()));
  #[cfg(target_arch = "aarch64")]
  {
    if cfg!(target_feature = "dotprod") || std::arch::is_aarch64_feature_detected!("dotprod") {
      // SAFETY: dotprod verified; lengths are equal multiples of 16.
      return unsafe { dot_rbq2_i8_sdot(packed, q_lanes, q_sum) };
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if cfg!(target_feature = "avx2") || is_x86_feature_detected!("avx2") {
      // SAFETY: avx2 verified; lengths are equal multiples of 16.
      return unsafe { dot_rbq2_i8_avx2(packed, q_lanes, q_sum) };
    }
  }
  dot_rbq2_i8_scalar(packed, q_lanes, q_sum)
}

/// Four-row memory-interleaved exact 2-bit RaBitQ+ × 8-bit integer dot against one query.
pub(crate) fn dot_rbq2_i8_x4(packed: [&[u8]; 4], q_lanes: [&[i8]; 4], q_sum: i32) -> [i32; 4] {
  #[cfg(target_arch = "aarch64")]
  {
    if cfg!(target_feature = "dotprod") || std::arch::is_aarch64_feature_detected!("dotprod") {
      // SAFETY: dotprod verified; lengths are equal multiples of 16.
      return unsafe { dot_rbq2_i8_sdot_x4(packed, q_lanes, q_sum) };
    }
  }
  [
    dot_rbq2_i8(packed[0], q_lanes, q_sum),
    dot_rbq2_i8(packed[1], q_lanes, q_sum),
    dot_rbq2_i8(packed[2], q_lanes, q_sum),
    dot_rbq2_i8(packed[3], q_lanes, q_sum),
  ]
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn dot_rbq2_i8_scalar(packed: &[u8], q_lanes: [&[i8]; 4], q_sum: i32) -> i32 {
  let mut acc = 0i32;
  for (i, &b) in packed.iter().enumerate() {
    acc += (b & 3) as i32 * q_lanes[0][i] as i32
      + ((b >> 2) & 3) as i32 * q_lanes[1][i] as i32
      + ((b >> 4) & 3) as i32 * q_lanes[2][i] as i32
      + (b >> 6) as i32 * q_lanes[3][i] as i32;
  }
  2 * acc - 3 * q_sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_rbq2_i8_sdot(packed: &[u8], q_lanes: [&[i8]; 4], q_sum: i32) -> i32 {
  let mut pa = packed.as_ptr();
  let mut pq0 = q_lanes[0].as_ptr();
  let mut pq1 = q_lanes[1].as_ptr();
  let mut pq2 = q_lanes[2].as_ptr();
  let mut pq3 = q_lanes[3].as_ptr();
  let mut steps = packed.len() / 16;
  let acc: i32;
  // SAFETY: pointers stay within equal 16-multiple slices (zero steps load nothing);
  // loads only, no stack use.
  unsafe {
    std::arch::asm!(
      ".arch_extension dotprod",
      "movi v0.4s, #0",
      "movi v1.4s, #0",
      "movi v2.4s, #0",
      "movi v3.4s, #0",
      "movi v20.16b, #3",
      "cbz {steps}, 3f",
      "2:",
      "ldr q4, [{pa}], #16",
      "ldr q5, [{pq0}], #16",
      "ldr q6, [{pq1}], #16",
      "ldr q7, [{pq2}], #16",
      "ldr q16, [{pq3}], #16",
      "and v17.16b, v4.16b, v20.16b",
      "ushr v18.16b, v4.16b, #2",
      "and v18.16b, v18.16b, v20.16b",
      "ushr v19.16b, v4.16b, #4",
      "and v19.16b, v19.16b, v20.16b",
      "ushr v21.16b, v4.16b, #6",
      "sdot v0.4s, v17.16b, v5.16b",
      "sdot v1.4s, v18.16b, v6.16b",
      "sdot v2.4s, v19.16b, v7.16b",
      "sdot v3.4s, v21.16b, v16.16b",
      "subs {steps}, {steps}, #1",
      "b.ne 2b",
      "3:",
      "add v0.4s, v0.4s, v1.4s",
      "add v2.4s, v2.4s, v3.4s",
      "add v0.4s, v0.4s, v2.4s",
      "addv s0, v0.4s",
      "fmov {acc:w}, s0",
      pa = inout(reg) pa,
      pq0 = inout(reg) pq0,
      pq1 = inout(reg) pq1,
      pq2 = inout(reg) pq2,
      pq3 = inout(reg) pq3,
      steps = inout(reg) steps,
      acc = out(reg) acc,
      out("v0") _, out("v1") _, out("v2") _, out("v3") _,
      out("v4") _, out("v5") _, out("v6") _, out("v7") _,
      out("v16") _, out("v17") _, out("v18") _, out("v19") _,
      out("v20") _, out("v21") _,
      options(nostack, readonly),
    );
  }
  let _ = (pa, pq0, pq1, pq2, pq3, steps);
  2 * acc - 3 * q_sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_rbq2_i8_sdot_x4(packed: [&[u8]; 4], q_lanes: [&[i8]; 4], q_sum: i32) -> [i32; 4] {
  let mut p0 = packed[0].as_ptr();
  let mut p1 = packed[1].as_ptr();
  let mut p2 = packed[2].as_ptr();
  let mut p3 = packed[3].as_ptr();
  let mut pq0 = q_lanes[0].as_ptr();
  let mut pq1 = q_lanes[1].as_ptr();
  let mut pq2 = q_lanes[2].as_ptr();
  let mut pq3 = q_lanes[3].as_ptr();
  let mut steps = q_lanes[0].len() / 16;
  let (a0, a1, a2, a3): (i32, i32, i32, i32);
  // SAFETY: pointers stay within equal 16-multiple slices (zero steps load nothing);
  // loads only, no stack use.
  unsafe {
    std::arch::asm!(
      ".arch_extension dotprod",
      "movi v0.4s, #0",
      "movi v1.4s, #0",
      "movi v2.4s, #0",
      "movi v3.4s, #0",
      "movi v20.16b, #3",
      "cbz {steps}, 3f",
      "2:",
      "ldr q4, [{pq0}], #16",
      "ldr q5, [{pq1}], #16",
      "ldr q6, [{pq2}], #16",
      "ldr q7, [{pq3}], #16",
      "ldr q16, [{p0}], #16",
      "ldr q17, [{p1}], #16",
      "ldr q18, [{p2}], #16",
      "ldr q19, [{p3}], #16",
      // Row 0
      "and v21.16b, v16.16b, v20.16b",
      "ushr v22.16b, v16.16b, #2",
      "and v22.16b, v22.16b, v20.16b",
      "ushr v23.16b, v16.16b, #4",
      "and v23.16b, v23.16b, v20.16b",
      "ushr v24.16b, v16.16b, #6",
      "sdot v0.4s, v21.16b, v4.16b",
      "sdot v0.4s, v22.16b, v5.16b",
      "sdot v0.4s, v23.16b, v6.16b",
      "sdot v0.4s, v24.16b, v7.16b",
      // Row 1
      "and v21.16b, v17.16b, v20.16b",
      "ushr v22.16b, v17.16b, #2",
      "and v22.16b, v22.16b, v20.16b",
      "ushr v23.16b, v17.16b, #4",
      "and v23.16b, v23.16b, v20.16b",
      "ushr v24.16b, v17.16b, #6",
      "sdot v1.4s, v21.16b, v4.16b",
      "sdot v1.4s, v22.16b, v5.16b",
      "sdot v1.4s, v23.16b, v6.16b",
      "sdot v1.4s, v24.16b, v7.16b",
      // Row 2
      "and v21.16b, v18.16b, v20.16b",
      "ushr v22.16b, v18.16b, #2",
      "and v22.16b, v22.16b, v20.16b",
      "ushr v23.16b, v18.16b, #4",
      "and v23.16b, v23.16b, v20.16b",
      "ushr v24.16b, v18.16b, #6",
      "sdot v2.4s, v21.16b, v4.16b",
      "sdot v2.4s, v22.16b, v5.16b",
      "sdot v2.4s, v23.16b, v6.16b",
      "sdot v2.4s, v24.16b, v7.16b",
      // Row 3
      "and v21.16b, v19.16b, v20.16b",
      "ushr v22.16b, v19.16b, #2",
      "and v22.16b, v22.16b, v20.16b",
      "ushr v23.16b, v19.16b, #4",
      "and v23.16b, v23.16b, v20.16b",
      "ushr v24.16b, v19.16b, #6",
      "sdot v3.4s, v21.16b, v4.16b",
      "sdot v3.4s, v22.16b, v5.16b",
      "sdot v3.4s, v23.16b, v6.16b",
      "sdot v3.4s, v24.16b, v7.16b",
      "subs {steps}, {steps}, #1",
      "b.ne 2b",
      "3:",
      "addv s0, v0.4s",
      "addv s1, v1.4s",
      "addv s2, v2.4s",
      "addv s3, v3.4s",
      "fmov {a0:w}, s0",
      "fmov {a1:w}, s1",
      "fmov {a2:w}, s2",
      "fmov {a3:w}, s3",
      p0 = inout(reg) p0,
      p1 = inout(reg) p1,
      p2 = inout(reg) p2,
      p3 = inout(reg) p3,
      pq0 = inout(reg) pq0,
      pq1 = inout(reg) pq1,
      pq2 = inout(reg) pq2,
      pq3 = inout(reg) pq3,
      steps = inout(reg) steps,
      a0 = lateout(reg) a0,
      a1 = lateout(reg) a1,
      a2 = lateout(reg) a2,
      a3 = lateout(reg) a3,
      out("v0") _, out("v1") _, out("v2") _, out("v3") _,
      out("v4") _, out("v5") _, out("v6") _, out("v7") _,
      out("v16") _, out("v17") _, out("v18") _, out("v19") _,
      out("v20") _, out("v21") _, out("v22") _, out("v23") _,
      out("v24") _,
      options(nostack, readonly),
    );
  }
  let _ = (p0, p1, p2, p3, pq0, pq1, pq2, pq3, steps);
  let bias = 3 * q_sum;
  [2 * a0 - bias, 2 * a1 - bias, 2 * a2 - bias, 2 * a3 - bias]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_rbq2_i8_avx2(packed: &[u8], q_lanes: [&[i8]; 4], q_sum: i32) -> i32 {
  use core::arch::x86_64::*;
  unsafe {
    let mask = _mm_set1_epi8(3);
    let mut acc = _mm256_setzero_si256();
    let mut pa = packed.as_ptr();
    let mut pq0 = q_lanes[0].as_ptr();
    let mut pq1 = q_lanes[1].as_ptr();
    let mut pq2 = q_lanes[2].as_ptr();
    let mut pq3 = q_lanes[3].as_ptr();
    for _ in 0..packed.len() / 16 {
      let raw = _mm_loadu_si128(pa as *const __m128i);
      let u0 = _mm_and_si128(raw, mask);
      let u1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask);
      let u2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
      let u3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask);
      let q0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pq0 as *const __m128i));
      let q1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pq1 as *const __m128i));
      let q2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pq2 as *const __m128i));
      let q3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pq3 as *const __m128i));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(u0), q0));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(u1), q1));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(u2), q2));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(u3), q3));
      pa = pa.add(16);
      pq0 = pq0.add(16);
      pq1 = pq1.add(16);
      pq2 = pq2.add(16);
      pq3 = pq3.add(16);
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let sum4 = _mm_add_epi32(hi, lo);
    let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0b00_00_11_10));
    let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0b00_00_00_01));
    2 * _mm_cvtsi128_si32(sum1) - 3 * q_sum
  }
}

/// 16-candidate **FastScan LUT** kernel (`vqtbl1q_s8` NEON / `vpshufb` SSSE3+AVX2 / scalar)
/// over a transposed 16-row block of 2-bit RaBitQ+ codes (`transposed.len() == 16 * packed_stride`,
/// where `transposed[k * 16 + r]` holds byte `k` of row `r`). `q_lut` holds query coordinates
/// quantized to `[-21, +21]` so every 2-code nibble sum `u0·q0 + u1·q1 ∈ [-126, +126]` fits
/// exact signed `i8` with zero overflow. Returns 16 bit-identical `i32` dots `y_r · q_lut`.
#[allow(dead_code)]
pub(crate) fn fastscan_rbq2_16(transposed: &[u8], q_lut: &[i8]) -> [i32; 16] {
  let packed_stride = transposed.len() / 16;
  debug_assert_eq!(transposed.len(), packed_stride * 16);
  debug_assert_eq!(q_lut.len(), packed_stride * 4);
  let mut lut_lo = vec![[0i8; 16]; packed_stride];
  let mut lut_hi = vec![[0i8; 16]; packed_stride];
  let mut q_sum = 0i32;
  for (k, quad) in q_lut.chunks_exact(4).enumerate() {
    let (q0, q1, q2, q3) = (quad[0] as i32, quad[1] as i32, quad[2] as i32, quad[3] as i32);
    q_sum += q0 + q1 + q2 + q3;
    for nib in 0..16usize {
      let a = (nib & 3) as i32;
      let b = (nib >> 2) as i32;
      lut_lo[k][nib] = (a * q0 + b * q1) as i8;
      lut_hi[k][nib] = (a * q2 + b * q3) as i8;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON baseline on aarch64; slice lengths verified above.
    unsafe { fastscan_rbq2_16_neon(transposed, &lut_lo, &lut_hi, q_sum) }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if cfg!(target_feature = "ssse3") || is_x86_feature_detected!("ssse3") {
      // SAFETY: ssse3 verified; slice lengths verified above.
      return unsafe { fastscan_rbq2_16_ssse3(transposed, &lut_lo, &lut_hi, q_sum) };
    }
    fastscan_rbq2_16_scalar(transposed, &lut_lo, &lut_hi, q_sum)
  }
  #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
  fastscan_rbq2_16_scalar(transposed, &lut_lo, &lut_hi, q_sum)
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn fastscan_rbq2_16_scalar(
  transposed: &[u8],
  lut_lo: &[[i8; 16]],
  lut_hi: &[[i8; 16]],
  q_sum: i32,
) -> [i32; 16] {
  let mut acc = [0i32; 16];
  for (k, chunk) in transposed.chunks_exact(16).enumerate() {
    let tl = &lut_lo[k];
    let th = &lut_hi[k];
    for r in 0..16 {
      let b = chunk[r];
      acc[r] += tl[(b & 0x0F) as usize] as i32 + th[(b >> 4) as usize] as i32;
    }
  }
  let bias = 3 * q_sum;
  for v in &mut acc {
    *v = 2 * *v - bias;
  }
  acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fastscan_rbq2_16_neon(
  transposed: &[u8],
  lut_lo: &[[i8; 16]],
  lut_hi: &[[i8; 16]],
  q_sum: i32,
) -> [i32; 16] {
  use std::arch::aarch64::*;
  unsafe {
    let mask = vdupq_n_u8(0x0F);
    let mut a0 = vdupq_n_s32(0);
    let mut a1 = vdupq_n_s32(0);
    let mut a2 = vdupq_n_s32(0);
    let mut a3 = vdupq_n_s32(0);
    for (k, chunk) in transposed.chunks_exact(16).enumerate() {
      let raw = vld1q_u8(chunk.as_ptr());
      let lo_idx = vandq_u8(raw, mask);
      let hi_idx = vshrq_n_u8(raw, 4);
      let tl = vld1q_s8(lut_lo[k].as_ptr());
      let th = vld1q_s8(lut_hi[k].as_ptr());
      let vl = vqtbl1q_s8(tl, lo_idx);
      let vh = vqtbl1q_s8(th, hi_idx);
      let s_lo = vaddl_s8(vget_low_s8(vl), vget_low_s8(vh));
      let s_hi = vaddl_high_s8(vl, vh);
      a0 = vaddw_s16(a0, vget_low_s16(s_lo));
      a1 = vaddw_high_s16(a1, s_lo);
      a2 = vaddw_s16(a2, vget_low_s16(s_hi));
      a3 = vaddw_high_s16(a3, s_hi);
    }
    let mut out = [0i32; 16];
    vst1q_s32(out.as_mut_ptr(), a0);
    vst1q_s32(out.as_mut_ptr().add(4), a1);
    vst1q_s32(out.as_mut_ptr().add(8), a2);
    vst1q_s32(out.as_mut_ptr().add(12), a3);
    let bias = 3 * q_sum;
    for v in &mut out {
      *v = 2 * *v - bias;
    }
    out
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn fastscan_rbq2_16_ssse3(
  transposed: &[u8],
  lut_lo: &[[i8; 16]],
  lut_hi: &[[i8; 16]],
  q_sum: i32,
) -> [i32; 16] {
  use core::arch::x86_64::*;
  unsafe {
    let mask = _mm_set1_epi8(0x0F);
    let mut acc = [0i32; 16];
    for (k, chunk) in transposed.chunks_exact(16).enumerate() {
      let raw = _mm_loadu_si128(chunk.as_ptr() as *const __m128i);
      let lo_idx = _mm_and_si128(raw, mask);
      let hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
      let tl = _mm_loadu_si128(lut_lo[k].as_ptr() as *const __m128i);
      let th = _mm_loadu_si128(lut_hi[k].as_ptr() as *const __m128i);
      let vl = _mm_shuffle_epi8(tl, lo_idx);
      let vh = _mm_shuffle_epi8(th, hi_idx);
      let mut bl = [0i8; 16];
      let mut bh = [0i8; 16];
      _mm_storeu_si128(bl.as_mut_ptr() as *mut __m128i, vl);
      _mm_storeu_si128(bh.as_mut_ptr() as *mut __m128i, vh);
      for r in 0..16 {
        acc[r] += bl[r] as i32 + bh[r] as i32;
      }
    }
    let bias = 3 * q_sum;
    for v in &mut acc {
      *v = 2 * *v - bias;
    }
    acc
  }
}

/// Exact integer dot between one 4-bit packed row (`len = padded / 2`, multiple of 16)
/// and pre-split `i8` query halves `(q_even, q_odd)`:
/// `Σ_k (((packed[k] & 0x0F) - 8) * q_even[k] + ((packed[k] >> 4) - 8) * q_odd[k])`.
/// Bit-identical across NEON `sdot`, AVX2 `pmaddwd`, and portable scalar.
pub(crate) fn dot_q4_i8(packed: &[u8], q_even: &[i8], q_odd: &[i8]) -> i32 {
  debug_assert_eq!(packed.len(), q_even.len());
  debug_assert_eq!(packed.len(), q_odd.len());
  debug_assert_eq!(packed.len() % 16, 0);
  #[cfg(target_arch = "aarch64")]
  {
    if cfg!(target_feature = "dotprod") || std::arch::is_aarch64_feature_detected!("dotprod") {
      // SAFETY: dotprod verified; lengths are equal multiples of 16.
      return unsafe { dot_q4_i8_sdot(packed, q_even, q_odd) };
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if cfg!(target_feature = "avx2") || is_x86_feature_detected!("avx2") {
      // SAFETY: avx2 verified; lengths are equal multiples of 16.
      return unsafe { dot_q4_i8_avx2(packed, q_even, q_odd) };
    }
  }
  dot_q4_i8_scalar(packed, q_even, q_odd)
}

/// Four-row memory-interleaved exact 4-bit × 8-bit integer dot against one shared query.
pub(crate) fn dot_q4_i8_x4(packed: [&[u8]; 4], q_even: &[i8], q_odd: &[i8]) -> [i32; 4] {
  #[cfg(target_arch = "aarch64")]
  {
    if cfg!(target_feature = "dotprod") || std::arch::is_aarch64_feature_detected!("dotprod") {
      // SAFETY: dotprod verified; lengths are equal multiples of 16.
      return unsafe { dot_q4_i8_sdot_x4(packed, q_even, q_odd) };
    }
  }
  [
    dot_q4_i8(packed[0], q_even, q_odd),
    dot_q4_i8(packed[1], q_even, q_odd),
    dot_q4_i8(packed[2], q_even, q_odd),
    dot_q4_i8(packed[3], q_even, q_odd),
  ]
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn dot_q4_i8_scalar(packed: &[u8], q_even: &[i8], q_odd: &[i8]) -> i32 {
  let mut acc = 0i32;
  for ((&p, &qe), &qo) in packed.iter().zip(q_even).zip(q_odd) {
    let lo = ((p & 0x0F) as i32) - 8;
    let hi = ((p >> 4) as i32) - 8;
    acc += lo * qe as i32 + hi * qo as i32;
  }
  acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q4_i8_sdot(packed: &[u8], q_even: &[i8], q_odd: &[i8]) -> i32 {
  let mut pa = packed.as_ptr();
  let mut pe = q_even.as_ptr();
  let mut po = q_odd.as_ptr();
  let mut steps = packed.len() / 16;
  let acc: i32;
  // SAFETY: pointers stay within equal 16-multiple slices (zero steps load nothing);
  // loads only, no stack use.
  unsafe {
    std::arch::asm!(
      ".arch_extension dotprod",
      "movi v0.4s, #0",
      "movi v1.4s, #0",
      "movi v20.16b, #15",
      "movi v21.16b, #8",
      "cbz {steps}, 3f",
      "2:",
      "ldr q4, [{pa}], #16",
      "ldr q5, [{pe}], #16",
      "ldr q6, [{po}], #16",
      "and v7.16b, v4.16b, v20.16b",
      "ushr v8.16b, v4.16b, #4",
      "sub v7.16b, v7.16b, v21.16b",
      "sub v8.16b, v8.16b, v21.16b",
      "sdot v0.4s, v7.16b, v5.16b",
      "sdot v1.4s, v8.16b, v6.16b",
      "subs {steps}, {steps}, #1",
      "b.ne 2b",
      "3:",
      "add v0.4s, v0.4s, v1.4s",
      "addv s0, v0.4s",
      "fmov {acc:w}, s0",
      pa = inout(reg) pa,
      pe = inout(reg) pe,
      po = inout(reg) po,
      steps = inout(reg) steps,
      acc = out(reg) acc,
      out("v0") _, out("v1") _, out("v4") _, out("v5") _, out("v6") _,
      out("v7") _, out("v8") _, out("v20") _, out("v21") _,
      options(nostack, readonly),
    );
  }
  let _ = (pa, pe, po, steps);
  acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q4_i8_sdot_x4(packed: [&[u8]; 4], q_even: &[i8], q_odd: &[i8]) -> [i32; 4] {
  let mut p0 = packed[0].as_ptr();
  let mut p1 = packed[1].as_ptr();
  let mut p2 = packed[2].as_ptr();
  let mut p3 = packed[3].as_ptr();
  let mut pe = q_even.as_ptr();
  let mut po = q_odd.as_ptr();
  let mut steps = q_even.len() / 16;
  let (a0, a1, a2, a3): (i32, i32, i32, i32);
  // SAFETY: pointers stay within equal 16-multiple slices (zero steps load nothing);
  // loads only, no stack use.
  unsafe {
    std::arch::asm!(
      ".arch_extension dotprod",
      "movi v0.4s, #0",
      "movi v1.4s, #0",
      "movi v2.4s, #0",
      "movi v3.4s, #0",
      "movi v20.16b, #15",
      "movi v21.16b, #8",
      "cbz {steps}, 3f",
      "2:",
      "ldr q4, [{pe}], #16",
      "ldr q5, [{po}], #16",
      "ldr q6, [{p0}], #16",
      "ldr q7, [{p1}], #16",
      "ldr q16, [{p2}], #16",
      "ldr q17, [{p3}], #16",
      // Row 0
      "and v18.16b, v6.16b, v20.16b",
      "ushr v19.16b, v6.16b, #4",
      "sub v18.16b, v18.16b, v21.16b",
      "sub v19.16b, v19.16b, v21.16b",
      "sdot v0.4s, v18.16b, v4.16b",
      "sdot v0.4s, v19.16b, v5.16b",
      // Row 1
      "and v18.16b, v7.16b, v20.16b",
      "ushr v19.16b, v7.16b, #4",
      "sub v18.16b, v18.16b, v21.16b",
      "sub v19.16b, v19.16b, v21.16b",
      "sdot v1.4s, v18.16b, v4.16b",
      "sdot v1.4s, v19.16b, v5.16b",
      // Row 2
      "and v18.16b, v16.16b, v20.16b",
      "ushr v19.16b, v16.16b, #4",
      "sub v18.16b, v18.16b, v21.16b",
      "sub v19.16b, v19.16b, v21.16b",
      "sdot v2.4s, v18.16b, v4.16b",
      "sdot v2.4s, v19.16b, v5.16b",
      // Row 3
      "and v18.16b, v17.16b, v20.16b",
      "ushr v19.16b, v17.16b, #4",
      "sub v18.16b, v18.16b, v21.16b",
      "sub v19.16b, v19.16b, v21.16b",
      "sdot v3.4s, v18.16b, v4.16b",
      "sdot v3.4s, v19.16b, v5.16b",
      "subs {steps}, {steps}, #1",
      "b.ne 2b",
      "3:",
      "addv s0, v0.4s",
      "addv s1, v1.4s",
      "addv s2, v2.4s",
      "addv s3, v3.4s",
      "fmov {a0:w}, s0",
      "fmov {a1:w}, s1",
      "fmov {a2:w}, s2",
      "fmov {a3:w}, s3",
      p0 = inout(reg) p0,
      p1 = inout(reg) p1,
      p2 = inout(reg) p2,
      p3 = inout(reg) p3,
      pe = inout(reg) pe,
      po = inout(reg) po,
      steps = inout(reg) steps,
      a0 = out(reg) a0,
      a1 = out(reg) a1,
      a2 = out(reg) a2,
      a3 = out(reg) a3,
      out("v0") _, out("v1") _, out("v2") _, out("v3") _,
      out("v4") _, out("v5") _, out("v6") _, out("v7") _,
      out("v16") _, out("v17") _, out("v18") _, out("v19") _,
      out("v20") _, out("v21") _,
      options(nostack, readonly),
    );
  }
  let _ = (p0, p1, p2, p3, pe, po, steps);
  [a0, a1, a2, a3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_i8_avx2(packed: &[u8], q_even: &[i8], q_odd: &[i8]) -> i32 {
  use core::arch::x86_64::*;
  unsafe {
    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let mut acc = _mm256_setzero_si256();
    let mut pa = packed.as_ptr();
    let mut pe = q_even.as_ptr();
    let mut po = q_odd.as_ptr();
    for _ in 0..packed.len() / 16 {
      let raw = _mm_loadu_si128(pa as *const __m128i);
      let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
      let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
      let qe = _mm256_cvtepi8_epi16(_mm_loadu_si128(pe as *const __m128i));
      let qo = _mm256_cvtepi8_epi16(_mm_loadu_si128(po as *const __m128i));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(lo), qe));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(hi), qo));
      pa = pa.add(16);
      pe = pe.add(16);
      po = po.add(16);
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let sum4 = _mm_add_epi32(hi, lo);
    let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0b00_00_11_10));
    let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0b00_00_00_01));
    _mm_cvtsi128_si32(sum1)
  }
}

/// Exact i8 dot product. Both slices have equal, 16-multiple length. Every path — SDOT,
/// widening-multiply NEON, scalar — computes the identical integer, so dispatch can never
/// affect results.
#[inline]
/// Four independent dot products against one shared query, with interleaved accumulator
/// chains: the four candidate rows' cache misses overlap instead of serializing call by
/// call (the beam's dominant stall). Each lane computes the IDENTICAL integer the
/// single-pair kernel computes — dispatch and batching can never affect results.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_sdot_x4(a: [&[i8]; 4], b: &[i8]) -> [i32; 4] {
  debug_assert!(a.iter().all(|row| row.len() == b.len()));
  debug_assert_eq!(b.len() % 16, 0);
  let mut p0 = a[0].as_ptr();
  let mut p1 = a[1].as_ptr();
  let mut p2 = a[2].as_ptr();
  let mut p3 = a[3].as_ptr();
  let mut pb = b.as_ptr();
  let mut steps = b.len() / 16;
  let (acc0, acc1, acc2, acc3): (i32, i32, i32, i32);
  // SAFETY: pointers stay within the equal-length slices (steps·16 == len; zero steps load
  // nothing); loads only.
  unsafe {
    std::arch::asm!(
      ".arch_extension dotprod",
      "movi v0.4s, #0",
      "movi v1.4s, #0",
      "movi v2.4s, #0",
      "movi v3.4s, #0",
      "cbz {steps}, 3f",
      "2:",
      "ldr q4, [{pb}], #16",
      "ldr q5, [{p0}], #16",
      "ldr q6, [{p1}], #16",
      "ldr q7, [{p2}], #16",
      "ldr q16, [{p3}], #16",
      "sdot v0.4s, v5.16b, v4.16b",
      "sdot v1.4s, v6.16b, v4.16b",
      "sdot v2.4s, v7.16b, v4.16b",
      "sdot v3.4s, v16.16b, v4.16b",
      "subs {steps}, {steps}, #1",
      "b.ne 2b",
      "3:",
      "addv s0, v0.4s",
      "addv s1, v1.4s",
      "addv s2, v2.4s",
      "addv s3, v3.4s",
      "fmov {a0:w}, s0",
      "fmov {a1:w}, s1",
      "fmov {a2:w}, s2",
      "fmov {a3:w}, s3",
      p0 = inout(reg) p0,
      p1 = inout(reg) p1,
      p2 = inout(reg) p2,
      p3 = inout(reg) p3,
      pb = inout(reg) pb,
      steps = inout(reg) steps,
      a0 = out(reg) acc0,
      a1 = out(reg) acc1,
      a2 = out(reg) acc2,
      a3 = out(reg) acc3,
      out("v0") _, out("v1") _, out("v2") _, out("v3") _,
      out("v4") _, out("v5") _, out("v6") _, out("v7") _,
      out("v16") _,
      options(nostack, readonly),
    );
  }
  let _ = (p0, p1, p2, p3, pb, steps);
  [acc0, acc1, acc2, acc3]
}

/// Batched form of [`dot_i8`]: identical integers per pair on every path (the fallback IS
/// four single calls), so batching is invisible to output bytes.
pub(crate) fn dot_i8_x4(a: [&[i8]; 4], b: &[i8]) -> [i32; 4] {
  #[cfg(target_arch = "aarch64")]
  {
    if cfg!(target_feature = "dotprod") || std::arch::is_aarch64_feature_detected!("dotprod") {
      // SAFETY: dotprod verified; equal 16-multiple lengths by construction.
      return unsafe { dot_i8_sdot_x4(a, b) };
    }
  }
  [
    dot_i8(a[0], b),
    dot_i8(a[1], b),
    dot_i8(a[2], b),
    dot_i8(a[3], b),
  ]
}

pub(crate) fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
  #[cfg(target_arch = "aarch64")]
  {
    // Apple Silicon builds enable `dotprod` at compile time, so this is a static branch;
    // generic aarch64 pays one cached feature probe and falls back to the multiply path.
    if cfg!(target_feature = "dotprod") || std::arch::is_aarch64_feature_detected!("dotprod") {
      // SAFETY: dotprod verified; lengths are equal multiples of 16 by construction.
      unsafe { dot_i8_sdot(a, b) }
    } else {
      // SAFETY: NEON is baseline on aarch64.
      unsafe { dot_i8_neon(a, b) }
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if cfg!(target_feature = "avx2") || is_x86_feature_detected!("avx2") {
      // SAFETY: avx2 verified; lengths are equal multiples of 16 by construction.
      return unsafe { dot_i8_avx2(a, b) };
    }
    if is_x86_feature_detected!("sse4.1") {
      // SAFETY: sse4.1 verified; same length invariants.
      return unsafe { dot_i8_sse41(a, b) };
    }
    dot_i8_scalar(a, b)
  }
  #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
  dot_i8_scalar(a, b)
}

/// SDOT inner loop (the `vdotq_s32` intrinsic is still unstable, so this is `asm!`): each
/// `sdot` folds 16 exact i8×i8 products into i32 lanes — 4× the throughput of the widening
/// path on the instruction that dominates graph construction. Main loop handles 64 bytes per
/// iteration on four independent accumulators; a 16-byte loop covers the remainder.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_sdot(a: &[i8], b: &[i8]) -> i32 {
  debug_assert_eq!(a.len(), b.len());
  debug_assert_eq!(a.len() % 16, 0);
  let mut pa = a.as_ptr();
  let mut pb = b.as_ptr();
  let mut blocks = a.len() / 64;
  let mut tail = (a.len() % 64) / 16;
  let acc: i32;
  // SAFETY: pointers stay within the equal-length slices (blocks·64 + tail·16 == len);
  // loads only, no stack use; flags and the listed vector registers are clobbered.
  unsafe {
    std::arch::asm!(
      ".arch_extension dotprod",
      "movi v0.4s, #0",
      "movi v1.4s, #0",
      "movi v2.4s, #0",
      "movi v3.4s, #0",
      "cbz {blocks}, 3f",
      "2:",
      "ldp q4, q5, [{pa}], #32",
      "ldp q6, q7, [{pb}], #32",
      "ldp q16, q17, [{pa}], #32",
      "ldp q18, q19, [{pb}], #32",
      "sdot v0.4s, v4.16b, v6.16b",
      "sdot v1.4s, v5.16b, v7.16b",
      "sdot v2.4s, v16.16b, v18.16b",
      "sdot v3.4s, v17.16b, v19.16b",
      "subs {blocks}, {blocks}, #1",
      "b.ne 2b",
      "3:",
      "cbz {tail}, 5f",
      "4:",
      "ldr q4, [{pa}], #16",
      "ldr q6, [{pb}], #16",
      "sdot v0.4s, v4.16b, v6.16b",
      "subs {tail}, {tail}, #1",
      "b.ne 4b",
      "5:",
      "add v0.4s, v0.4s, v1.4s",
      "add v2.4s, v2.4s, v3.4s",
      "add v0.4s, v0.4s, v2.4s",
      "addv s0, v0.4s",
      "fmov {acc:w}, s0",
      pa = inout(reg) pa,
      pb = inout(reg) pb,
      blocks = inout(reg) blocks,
      tail = inout(reg) tail,
      acc = out(reg) acc,
      out("v0") _, out("v1") _, out("v2") _, out("v3") _,
      out("v4") _, out("v5") _, out("v6") _, out("v7") _,
      out("v16") _, out("v17") _, out("v18") _, out("v19") _,
      options(nostack, readonly),
    );
  }
  let _ = (pa, pb, blocks, tail);
  acc
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
  a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// AVX2 inner loop: sign-extend 16 i8 lanes to i16, `madd_epi16` multiplies and pair-sums
/// into i32 lanes — every step exact (i16×i16 products are i32 arithmetic by definition;
/// per-lane accumulation stays far below i32 range at these magnitudes), so this returns
/// the same integer as the scalar path on any input.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
  use core::arch::x86_64::*;
  debug_assert_eq!(a.len(), b.len());
  debug_assert_eq!(a.len() % 16, 0);
  unsafe {
    let mut acc = _mm256_setzero_si256();
    let mut pa = a.as_ptr();
    let mut pb = b.as_ptr();
    for _ in 0..a.len() / 16 {
      let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(pa as *const __m128i));
      let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb as *const __m128i));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
      pa = pa.add(16);
      pb = pb.add(16);
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let sum4 = _mm_add_epi32(hi, lo);
    let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0b00_00_11_10));
    let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0b00_00_00_01));
    _mm_cvtsi128_si32(sum1)
  }
}

/// SSE4.1 variant of the same exact arithmetic, for the pre-AVX2 x86 tail (and for
/// Rosetta, which exposes SSE4.1 but not AVX2 — this path is what x86 test runs on Apple
/// Silicon actually execute).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn dot_i8_sse41(a: &[i8], b: &[i8]) -> i32 {
  use core::arch::x86_64::*;
  debug_assert_eq!(a.len(), b.len());
  debug_assert_eq!(a.len() % 16, 0);
  unsafe {
    let mut acc = _mm_setzero_si128();
    let mut pa = a.as_ptr();
    let mut pb = b.as_ptr();
    for _ in 0..a.len() / 8 {
      let va = _mm_cvtepi8_epi16(_mm_loadl_epi64(pa as *const __m128i));
      let vb = _mm_cvtepi8_epi16(_mm_loadl_epi64(pb as *const __m128i));
      acc = _mm_add_epi32(acc, _mm_madd_epi16(va, vb));
      pa = pa.add(8);
      pb = pb.add(8);
    }
    let sum2 = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0b00_00_11_10));
    let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0b00_00_00_01));
    _mm_cvtsi128_si32(sum1)
  }
}

/// NEON inner loop: widening i8×i8→i16 multiplies, pairwise-accumulated into i32 lanes —
/// every step exact (products ≤ 127² fit i16; accumulation is i32), so this returns the
/// same integer as the scalar path on any input.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
  use std::arch::aarch64::*;
  debug_assert_eq!(a.len(), b.len());
  debug_assert_eq!(a.len() % 16, 0);
  unsafe {
    let mut acc = vdupq_n_s32(0);
    let mut pa = a.as_ptr();
    let mut pb = b.as_ptr();
    for _ in 0..a.len() / 16 {
      let va = vld1q_s8(pa);
      let vb = vld1q_s8(pb);
      let lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
      let hi = vmull_high_s8(va, vb);
      acc = vpadalq_s16(acc, lo);
      acc = vpadalq_s16(acc, hi);
      pa = pa.add(16);
      pb = pb.add(16);
    }
    vaddvq_s32(acc)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_dot_kernel_returns_zero_on_zero_length_rows() {
    let codes: &[i8] = &[];
    let packed: &[u8] = &[];
    assert_eq!(dot_i8(codes, codes), 0);
    assert_eq!(dot_i8_x4([codes; 4], codes), [0; 4]);
    assert_eq!(dot_q4_i8(packed, codes, codes), 0);
    assert_eq!(dot_q4_i8_x4([packed; 4], codes, codes), [0; 4]);
    assert_eq!(dot_rbq2_i8(packed, [codes; 4], 0), 0);
    assert_eq!(dot_rbq2_i8_x4([packed; 4], [codes; 4], 0), [0; 4]);
  }

  /// Rows that differ from the query by a few ULPs in one prefix coordinate: the exact
  /// score sits within f32 rounding of the bound, where an unmargined bound overshoots.
  #[test]
  fn prefix_lower_bound_never_exceeds_the_f32_score_on_near_ties() {
    let (dim, n) = (128usize, 512usize);
    let mut violations = Vec::new();
    for trial in 0..8u64 {
      let mut state = trial + 233;
      let mut query = vec![0.0f32; dim];
      for x in &mut query[..dim / 2] {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *x = (state >> 40) as f32 / 16_777_216.0 - 0.5;
      }
      let quant = QuantMatrix::from_rows(n, dim, |i, row: &mut [f32]| {
        row.copy_from_slice(&query);
        let c = i % (dim / 2);
        row[c] = f32::from_bits(row[c].to_bits().wrapping_add((i * 197 % 2000) as u32));
      });
      assert!(quant.prefix_len() > 0, "fixture must exercise the prefix bound");
      let q = quant.quantize_query(&query);
      for start in (0..n as u32).step_by(4) {
        let rows = [start, start + 1, start + 2, start + 3];
        let (dots, lbs) = quant.dist_to_query_prefix_lb_x4(rows, &q);
        for k in 0..4 {
          let (dot_pre, lb) = quant.dist_to_query_prefix_lb(rows[k], &q);
          assert_eq!((dot_pre, lb.to_bits()), (dots[k], lbs[k].to_bits()));
          let score = quant.dist_to_query(rows[k], &q);
          if lb > score {
            violations.push((trial, rows[k], lb, score));
          }
        }
      }
    }
    assert!(violations.is_empty(), "bound above the f32 score: {violations:?}");
  }

  #[test]
  fn simd_and_scalar_agree_exactly() {
    // Sweep lengths that exercise the 64-byte main loop, the 16-byte tail loop, and both:
    // every dispatch path must return the same integer as the scalar reference.
    for len in [16usize, 48, 64, 256, 272, 4096] {
      let mut a = Vec::new();
      let mut b = Vec::new();
      let mut state = 0x1234_5678u64 ^ len as u64;
      for _ in 0..len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        a.push((state >> 40) as i8);
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        b.push((state >> 40) as i8);
      }
      let reference = dot_i8_scalar(&a, &b);
      assert_eq!(
        dot_i8(&a, &b),
        reference,
        "dispatch path diverged at len {len}"
      );
      #[cfg(target_arch = "aarch64")]
      {
        assert_eq!(
          unsafe { dot_i8_neon(&a, &b) },
          reference,
          "neon path diverged at len {len}"
        );
        if std::arch::is_aarch64_feature_detected!("dotprod") {
          assert_eq!(
            unsafe { dot_i8_sdot(&a, &b) },
            reference,
            "sdot path diverged at len {len}"
          );
        }
      }
      #[cfg(target_arch = "x86_64")]
      {
        if is_x86_feature_detected!("avx2") {
          assert_eq!(
            unsafe { dot_i8_avx2(&a, &b) },
            reference,
            "avx2 path diverged at len {len}"
          );
        }
        if is_x86_feature_detected!("sse4.1") {
          assert_eq!(
            unsafe { dot_i8_sse41(&a, &b) },
            reference,
            "sse4.1 path diverged at len {len}"
          );
        }
      }
    }
  }

  #[test]
  fn quantized_distance_tracks_exact_distance() {
    // Sparse-ish unit vectors: quantized L2 must order pairs like exact L2 does.
    let dim = 64;
    let mk = |seed: u64| {
      let mut v = vec![0.0f32; dim];
      let mut s = seed;
      for _ in 0..8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(97);
        let slot = (s >> 33) as usize % dim;
        v[slot] = ((s >> 16) & 0xFF) as f32 / 255.0 + 0.1;
      }
      let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
      v.iter_mut().for_each(|x| *x /= norm);
      v
    };
    let rows: Vec<Vec<f32>> = (0..32).map(|i| mk(i as u64 + 1)).collect();
    let m = QuantMatrix::from_rows(rows.len(), dim, |i, out| out.copy_from_slice(&rows[i]));
    let exact = |a: &[f32], b: &[f32]| -> f32 {
      a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()
    };
    for a in 0..rows.len() as u32 {
      for b in 0..rows.len() as u32 {
        let err = (m.dist_sq(a, b) - exact(&rows[a as usize], &rows[b as usize])).abs();
        assert!(err < 0.02, "quantized distance drifted: {err}");
      }
    }
  }
}

#[cfg(test)]
mod rotation_tests {
  use super::*;

  /// The rotation is an isometry up to one global power-of-two scale: pairwise squared
  /// distances scale uniformly, so RELATIVE geometry — all any quantizer or estimator
  /// consumes — is exactly preserved. Also pins byte-determinism across calls.
  #[test]
  fn rotation_preserves_relative_geometry_and_is_deterministic() {
    let mut a: Vec<f32> = (0..256).map(|i| ((i * 37 + 11) % 97) as f32 / 97.0 - 0.5).collect();
    let mut b: Vec<f32> = (0..256).map(|i| ((i * 53 + 29) % 89) as f32 / 89.0 - 0.5).collect();
    let d0: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
    let n0: f32 = a.iter().map(|x| x * x).sum();
    let mut a2 = a.clone();
    rotate_row(&mut a);
    rotate_row(&mut a2);
    assert_eq!(a, a2, "rotation must be a pure function");
    rotate_row(&mut b);
    let d1: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
    let n1: f32 = a.iter().map(|x| x * x).sum();
    // Same power-of-two scale on distances and norms (3 rounds of 2^-6 on squared values).
    let scale = n1 / n0;
    assert!((d1 / d0 - scale).abs() < 1e-3 * scale, "isometry up to uniform scale");
    // Non-multiple-of-64 rows are identity — deterministic skip.
    let mut short = vec![1.0f32; 48];
    rotate_row(&mut short);
    assert_eq!(short, vec![1.0f32; 48]);
  }

  #[test]
  fn q4_rotated_kernels_match_scalar_and_preserve_dense_geometry() {
    let dim = 768usize;
    let n = 64usize;
    let mk = |seed: u64| -> Vec<f32> {
      let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
      let mut v: Vec<f32> = (0..dim)
        .map(|i| {
          s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
          let base = ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
          // Inject realistic transformer channel outliers to verify rotation absorbs them!
          if i % 97 == 0 { base * 12.0 } else { base }
        })
        .collect();
      let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
      for x in &mut v {
        *x /= norm;
      }
      v
    };
    let rows: Vec<Vec<f32>> = (0..n).map(|i| mk(i as u64 + 1)).collect();
    let q4 = QuantMatrixQ4::from_rows(n, dim, |i, out| out.copy_from_slice(&rows[i]));
    assert_eq!(q4.packed_stride(), 384);

    let query_vec = mk(9999);
    let qq = q4.quantize_query(&query_vec);
    // Cross-kernel bit-identity: SIMD x1, SIMD x4, and scalar must return identical integers.
    let mut simd_dots = Vec::new();
    for i in 0..n as u32 {
      let d_simd = dot_q4_i8(q4.row_codes(i), &qq.q_even, &qq.q_odd);
      let d_scalar = dot_q4_i8_scalar(q4.row_codes(i), &qq.q_even, &qq.q_odd);
      assert_eq!(d_simd, d_scalar, "q4 SIMD diverged from scalar at row {i}");
      simd_dots.push(d_simd);
    }
    for base in (0..n).step_by(4) {
      let batch = [base as u32, (base + 1) as u32, (base + 2) as u32, (base + 3) as u32];
      let ds4 = dot_q4_i8_x4(
        [
          q4.row_codes(batch[0]),
          q4.row_codes(batch[1]),
          q4.row_codes(batch[2]),
          q4.row_codes(batch[3]),
        ],
        &qq.q_even,
        &qq.q_odd,
      );
      assert_eq!(ds4, [simd_dots[base], simd_dots[base + 1], simd_dots[base + 2], simd_dots[base + 3]]);
    }
    // Check dense correlation against exact f32 L2² (rotated 4-bit stays tightly accurate).
    let mut exact_d2 = Vec::with_capacity(n);
    let mut est_d2 = Vec::with_capacity(n);
    for (i, row) in rows.iter().enumerate() {
      let d2: f32 = row.iter().zip(&query_vec).map(|(a, b)| (a - b) * (a - b)).sum();
      exact_d2.push(d2 as f64);
      est_d2.push(q4.dist_to_query(i as u32, &qq) as f64);
    }
    let max_err = exact_d2
      .iter()
      .zip(&est_d2)
      .map(|(a, b)| (a - b).abs())
      .fold(0.0f64, f64::max);
    assert!(max_err < 0.08, "rotated 4-bit L2² error too high: {max_err}");
  }

  #[test]
  fn rbq2_kernels_fastscan_and_lower_bounds_are_exact_and_sound() {
    let dim = 768usize;
    let n = 64usize;
    let mk = |seed: u64| -> Vec<f32> {
      let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A5A_A5A5;
      let mut v: Vec<f32> = (0..dim)
        .map(|i| {
          s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
          let base = ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
          if i % 83 == 0 { base * 15.0 } else { base }
        })
        .collect();
      let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
      for x in &mut v {
        *x /= norm;
      }
      v
    };
    let rows: Vec<Vec<f32>> = (0..n).map(|i| mk(i as u64 + 1)).collect();
    let rbq = QuantMatrixRBQ2::from_rows(n, dim, |i, out| out.copy_from_slice(&rows[i]));
    assert_eq!(rbq.packed_stride(), 192);
    // Analytical 2-bit RaBitQ+ expected cosine fidelity ⟨o, ō⟩ ≈ 0.9387 (> 0.92 for every row).
    for i in 0..n {
      assert!(
        rbq.o_dot_y[i] > 0.92 && rbq.o_dot_y[i] <= 1.0,
        "unexpected RBQ2 fidelity at row {i}: {}",
        rbq.o_dot_y[i]
      );
    }

    // 1. Cross-kernel bit-identity: x1 SIMD, x4 SIMD, and scalar must return identical i32 dots.
    let mut query_vec = rows[7].clone();
    // Mix a near neighbor (cos ~ 0.85) with random noise to test strong similarity too.
    let noise = mk(42_424);
    for (q, &e) in query_vec.iter_mut().zip(&noise) {
      *q = *q * 0.85 + e * 0.5268;
    }
    let qn = query_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut query_vec {
      *x /= qn;
    }
    let qq = rbq.quantize_query(&query_vec);
    let q_lanes = [
      qq.q_lanes[0].as_slice(),
      qq.q_lanes[1].as_slice(),
      qq.q_lanes[2].as_slice(),
      qq.q_lanes[3].as_slice(),
    ];
    let mut simd_dots = Vec::with_capacity(n);
    for i in 0..n as u32 {
      let d_simd = dot_rbq2_i8(rbq.row_codes(i), q_lanes, qq.q_sum);
      let d_scalar = dot_rbq2_i8_scalar(rbq.row_codes(i), q_lanes, qq.q_sum);
      assert_eq!(d_simd, d_scalar, "rbq2 SIMD diverged from scalar at row {i}");
      simd_dots.push(d_simd);
    }
    for base in (0..n).step_by(4) {
      let ds4 = dot_rbq2_i8_x4(
        [
          rbq.row_codes(base as u32),
          rbq.row_codes((base + 1) as u32),
          rbq.row_codes((base + 2) as u32),
          rbq.row_codes((base + 3) as u32),
        ],
        q_lanes,
        qq.q_sum,
      );
      assert_eq!(
        ds4,
        [simd_dots[base], simd_dots[base + 1], simd_dots[base + 2], simd_dots[base + 3]]
      );
    }

    // 2. 16-candidate FastScan LUT kernel bit-identity against exact scalar dot.
    let stride = rbq.packed_stride();
    let mut transposed = vec![0u8; 16 * stride];
    for r in 0..16 {
      let rc = rbq.row_codes(r as u32);
      for k in 0..stride {
        transposed[k * 16 + r] = rc[k];
      }
    }
    let q_lut: Vec<i8> = (0..dim).map(|j| ((j as i32 * 13) % 43 - 21) as i8).collect();
    let got_fs = fastscan_rbq2_16(&transposed, &q_lut);
    let mut lut_lanes = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut lut_sum = 0i32;
    for quad in q_lut.chunks_exact(4) {
      for lane in 0..4 {
        lut_lanes[lane].push(quad[lane]);
        lut_sum += quad[lane] as i32;
      }
    }
    for (r, &got) in got_fs.iter().enumerate() {
      let want = dot_rbq2_i8_scalar(
        rbq.row_codes(r as u32),
        [&lut_lanes[0], &lut_lanes[1], &lut_lanes[2], &lut_lanes[3]],
        lut_sum,
      );
      assert_eq!(got, want, "fastscan_rbq2_16 diverged from scalar at row {r}");
    }

    // 3. Exact deterministic spherical lower-bound soundness AND nearest-neighbor preservation!
    let mut best_exact = (f32::INFINITY, 0usize);
    let mut best_est = (f32::INFINITY, 0usize);
    for (i, row) in rows.iter().enumerate() {
      let exact_d2: f32 = row.iter().zip(&query_vec).map(|(a, b)| (a - b) * (a - b)).sum();
      let est_d2 = rbq.dist_to_query(i as u32, &qq);
      let lb_d2 = rbq.dist_to_query_lower_bound(i as u32, &qq);
      assert!(
        lb_d2 <= exact_d2 + 1e-4,
        "spherical lower bound violated at row {i}: lb={lb_d2} > exact={exact_d2}"
      );
      if exact_d2 < best_exact.0 {
        best_exact = (exact_d2, i);
      }
      if est_d2 < best_est.0 {
        best_est = (est_d2, i);
      }
    }
    assert_eq!(best_est.1, 7, "nearest neighbor row 7 must rank #1 under 2-bit RaBitQ+");
    assert_eq!(best_exact.1, 7);
    assert!(
      (rbq.dist_to_query(7, &qq) - best_exact.0).abs() < 0.08,
      "unbiased RaBitQ+ estimate drifted for near neighbor"
    );
  }
}
