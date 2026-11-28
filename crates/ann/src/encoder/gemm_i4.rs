//! Group-32 INT4 weights × group-32 INT8 activations (`W4A8`) CPU GEMM
//! ([`super::GemmPath::Int4`]): cuts encoder weight bandwidth **7.1× vs FP32**
//! (CodeRankEmbed-137M: 453 MB → ~64 MB, fitting in server L3 / Apple SLC) while
//! computing **exact integer block dot products** (`i8 × i4 → i32`) and fixed-order
//! ascending-block `f64` rescaling — **100% bit-identical across Linux, macOS,
//! Windows, every ISA (`sdot` / `AVX2` / `portable`), and every thread count**.
//!
//! Block format (`Q4_BLOCK = 32`, split-half nibble layout):
//! - Each 32-element weight block stores `scale: u16` (IEEE binary16 `max|w| / 7`) and
//!   16 packed bytes where `byte[t] = ((q[t] + 8) & 0x0F) | (((q[16 + t] + 8) & 0x0F) << 4)`
//!   with signed 4-bit weights `q[i] ∈ [-7, 7]`.
//! - Split-half packing unpacks 32 weights with ONE mask + ONE shift + ONE subtract
//!   (zero lane interleave) on both ARM NEON and x86 AVX2.

use rayon::prelude::*;

use super::f16::{f16_bits_to_f32, f32_to_f16_bits};

/// Elements per quantization group (divides 64, 128, 384, 512, 768, 1024, 3072, 4096).
pub const Q4_BLOCK: usize = 32;
const Q4_HALF: usize = Q4_BLOCK / 2;

/// A `[rows][cols]` f32 weight matrix quantized per 32-element block into signed 4-bit
/// nibbles + binary16 block scales, plus pre-packed contiguous 4-row block-major panels
/// (`packed_x4_nib` + `packed_x4_scales`) for sequential L1 streaming on query/mini-batches.
pub struct QuantizedMatrixI4 {
  /// Packed nibbles: `rows * blocks_per_row * 16` bytes (row-major, block-major).
  nibbles: Vec<u8>,
  /// Per-block binary16 scales: `rows * blocks_per_row` entries.
  scales: Vec<u16>,
  /// Pre-packed 4-row contiguous block-major panels: `(rows / 4) * blocks_per_row * 64` bytes.
  /// Panel `p` holds rows `[4p..4p+4]` interleaved by block `b`: bytes `[b*64 + r*16 .. +16]`.
  packed_x4_nib: Vec<u8>,
  /// Pre-packed `f64` scales for `packed_x4_nib`: `(rows / 4) * blocks_per_row * 4` entries.
  packed_x4_scales: Vec<f64>,
  rows: usize,
  cols: usize,
  blocks_per_row: usize,
}

impl QuantizedMatrixI4 {
  /// Quantize `w` (row-major `rows × cols`) in parallel across rows (exact, order-free).
  pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Result<Self, String> {
    if rows == 0 || cols == 0 || w.len() != rows * cols {
      return Err("encoder: int4 quantization shape disagrees with the matrix".to_string());
    }
    let blocks_per_row = cols.div_ceil(Q4_BLOCK);
    let mut nibbles = vec![0u8; rows * blocks_per_row * Q4_HALF];
    let mut scales = vec![0u16; rows * blocks_per_row];

    nibbles
      .par_chunks_exact_mut(blocks_per_row * Q4_HALF)
      .zip(scales.par_chunks_exact_mut(blocks_per_row))
      .zip(w.par_chunks_exact(cols))
      .for_each(|((row_nib, row_scales), row)| {
        let mut buf = [0.0f32; Q4_BLOCK];
        for b in 0..blocks_per_row {
          let start = b * Q4_BLOCK;
          let len = (cols - start).min(Q4_BLOCK);
          buf.fill(0.0);
          buf[..len].copy_from_slice(&row[start..start + len]);
          let peak = buf.iter().fold(0.0f32, |m, v| m.max(v.abs()));
          let dst = &mut row_nib[b * Q4_HALF..(b + 1) * Q4_HALF];
          if peak == 0.0 || !peak.is_finite() {
            row_scales[b] = 0;
            // All-zero signed weights encode as nibble 8 (0 + 8 = 8) so `nibble - 8 == 0`.
            dst.fill(0x88);
            continue;
          }
          let scale = peak / 7.0;
          let scale_bits = f32_to_f16_bits(scale);
          let eff_scale = f16_bits_to_f32(scale_bits);
          if eff_scale == 0.0 || !eff_scale.is_finite() {
            row_scales[b] = 0;
            dst.fill(0x88);
            continue;
          }
          row_scales[b] = scale_bits;
          let inv = 1.0 / eff_scale;
          for t in 0..Q4_HALF {
            let q0 = (buf[t] * inv).round().clamp(-7.0, 7.0) as i32;
            let q1 = (buf[t + Q4_HALF] * inv).round().clamp(-7.0, 7.0) as i32;
            let u0 = (q0 + 8) as u8;
            let u1 = (q1 + 8) as u8;
            dst[t] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
          }
        }
      });

    // Pre-pack 4-row contiguous block-major panels once at quantization.
    let panels = rows / 4;
    let nib_stride = blocks_per_row * Q4_HALF;
    let mut packed_x4_nib = vec![0u8; panels * blocks_per_row * 4 * Q4_HALF];
    let mut packed_x4_scales = vec![0.0f64; panels * blocks_per_row * 4];
    packed_x4_nib
      .par_chunks_exact_mut(blocks_per_row * 4 * Q4_HALF)
      .zip(packed_x4_scales.par_chunks_exact_mut(blocks_per_row * 4))
      .enumerate()
      .for_each(|(p, (pn, ps))| {
        let r0 = p * 4;
        for b in 0..blocks_per_row {
          for r in 0..4 {
            let row = r0 + r;
            let src = &nibbles[row * nib_stride + b * Q4_HALF..row * nib_stride + (b + 1) * Q4_HALF];
            let dst = &mut pn[(b * 4 + r) * Q4_HALF..(b * 4 + r + 1) * Q4_HALF];
            dst.copy_from_slice(src);
            let ws = scales[row * blocks_per_row + b];
            ps[b * 4 + r] = if ws == 0 { 0.0 } else { f16_bits_to_f32(ws) as f64 };
          }
        }
      });

    Ok(Self {
      nibbles,
      scales,
      packed_x4_nib,
      packed_x4_scales,
      rows,
      cols,
      blocks_per_row,
    })
  }

  pub fn rows(&self) -> usize {
    self.rows
  }

  pub fn cols(&self) -> usize {
    self.cols
  }

  /// Resident memory footprint in bytes (nibbles + f16 scales + pre-packed panels).
  pub fn bytes(&self) -> usize {
    self.nibbles.len()
      + self.scales.len() * 2
      + self.packed_x4_nib.len()
      + self.packed_x4_scales.len() * 8
  }
}

/// One transformer layer's five projections in group-32 INT4 (~5.3 MB/layer for 768-d).
pub struct Int4Layer {
  pub wqkv: QuantizedMatrixI4,
  pub out_proj: QuantizedMatrixI4,
  pub fc11: QuantizedMatrixI4,
  pub fc12: QuantizedMatrixI4,
  pub fc2: QuantizedMatrixI4,
}

impl Int4Layer {
  pub fn bytes(&self) -> usize {
    self.wqkv.bytes()
      + self.out_proj.bytes()
      + self.fc11.bytes()
      + self.fc12.bytes()
      + self.fc2.bytes()
  }
}

/// The W4A8 block-dot ISA kernel this CPU runs — detected once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Int4Isa {
  /// aarch64 NEON `sdot` with split-half nibble unpack.
  NeonDotprod,
  /// x86-64 AVX2 `pmaddwd` with split-half nibble unpack.
  Avx2,
  /// Portable exact i32 scalar loop — any ISA.
  Portable,
}

impl Int4Isa {
  pub fn label(self) -> &'static str {
    match self {
      Int4Isa::NeonDotprod => "int4-neon-sdot",
      Int4Isa::Avx2 => "int4-avx2",
      Int4Isa::Portable => "int4-portable",
    }
  }
}

pub fn detect_i4() -> Int4Isa {
  static ISA: std::sync::OnceLock<Int4Isa> = std::sync::OnceLock::new();
  *ISA.get_or_init(|| {
    #[cfg(target_arch = "aarch64")]
    {
      if std::arch::is_aarch64_feature_detected!("dotprod") {
        return Int4Isa::NeonDotprod;
      }
    }
    #[cfg(target_arch = "x86_64")]
    {
      if is_x86_feature_detected!("avx2") {
        return Int4Isa::Avx2;
      }
    }
    Int4Isa::Portable
  })
}

fn kernel_present(isa: Int4Isa) -> bool {
  match isa {
    Int4Isa::Portable => true,
    #[cfg(target_arch = "aarch64")]
    Int4Isa::NeonDotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
    #[cfg(target_arch = "x86_64")]
    Int4Isa::Avx2 => is_x86_feature_detected!("avx2"),
    #[allow(unreachable_patterns)]
    _ => false,
  }
}

pub fn present_i4_kernels() -> Vec<Int4Isa> {
  [Int4Isa::NeonDotprod, Int4Isa::Avx2, Int4Isa::Portable]
    .into_iter()
    .filter(|&isa| kernel_present(isa))
    .collect()
}

/// Quantize one activation row into group-32 `i8` blocks + `f32` block scales.
fn quantize_act_row(row: &[f32], cols: usize, codes: &mut [i8], scales: &mut [f32]) {
  let blocks = scales.len();
  for b in 0..blocks {
    let start = b * Q4_BLOCK;
    let len = (cols - start).min(Q4_BLOCK);
    let src = &row[start..start + len];
    let dst = &mut codes[b * Q4_BLOCK..(b + 1) * Q4_BLOCK];
    let peak = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak == 0.0 || !peak.is_finite() {
      dst.fill(0);
      scales[b] = 0.0;
      continue;
    }
    let scale = peak / 127.0;
    let inv = 127.0 / peak;
    for (slot, &val) in dst[..len].iter_mut().zip(src) {
      *slot = (val * inv).round().clamp(-127.0, 127.0) as i8;
    }
    dst[len..].fill(0);
    scales[b] = scale;
  }
}

/// Portable exact block dot: `Σ_{t=0..32} x[t] * (nibble[t] - 8)`.
#[inline]
fn dot_block_portable(x: &[i8], w_nib: &[u8]) -> i32 {
  let mut sum = 0i32;
  for t in 0..Q4_HALF {
    let byte = w_nib[t];
    let w0 = (byte & 0x0F) as i32 - 8;
    let w1 = (byte >> 4) as i32 - 8;
    sum += x[t] as i32 * w0 + x[t + Q4_HALF] as i32 * w1;
  }
  sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn row_dot_neon(
  xq: &[i8],
  xs: &[f32],
  w_nib: &[u8],
  w_scales: &[u16],
  blocks: usize,
) -> f32 {
  use std::arch::aarch64::*;
  let mask_0f = vdupq_n_u8(0x0F);
  let eight = vdupq_n_s8(8);
  let mut total = 0.0f64;
  for b in 0..blocks {
    let ws = w_scales[b];
    let as_ = xs[b];
    if ws == 0 || as_ == 0.0 {
      continue;
    }
    // SAFETY: `b < blocks`, slices hold `blocks * Q4_BLOCK` / `blocks * Q4_HALF`.
    let raw = unsafe { vld1q_u8(w_nib.as_ptr().add(b * Q4_HALF)) };
    let w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight);
    let w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
    let x_lo = unsafe { vld1q_s8(xq.as_ptr().add(b * Q4_BLOCK)) };
    let x_hi = unsafe { vld1q_s8(xq.as_ptr().add(b * Q4_BLOCK + Q4_HALF)) };
    let mut acc = vdupq_n_s32(0);
    unsafe {
      std::arch::asm!(
        ".arch_extension dotprod",
        "sdot {acc:v}.4s, {x0:v}.16b, {w0:v}.16b",
        "sdot {acc:v}.4s, {x1:v}.16b, {w1:v}.16b",
        acc = inout(vreg) acc,
        x0 = in(vreg) x_lo,
        w0 = in(vreg) w_lo,
        x1 = in(vreg) x_hi,
        w1 = in(vreg) w_hi,
        options(pure, nomem, nostack)
      );
    }
    let dot = vaddvq_s32(acc);
    total += dot as f64 * (as_ as f64 * f16_bits_to_f32(ws) as f64);
  }
  total as f32
}

/// Pre-packed 4-output-row × `MR` (1..=4) activation-row NEON W4A8 kernel:
/// reads ONE contiguous 64-byte nibble stream + 4 `f64` scales per block and reuses each
/// unpacked 4-bit weight vector across ALL `mr` activation rows in registers — cutting
/// weight unpack & L2/RAM traffic by `mr×` while keeping exact ascending-block IEEE-754
/// `f64` sums (bit-identical to `row_dot_portable`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn tile_neon_packed_x4<const MR: usize>(
  xq: &[i8],
  xs: &[f32],
  p_nib: &[u8],
  p_scales: &[f64],
  blocks: usize,
  out: &mut [f32],
  ldc: usize,
) {
  use std::arch::aarch64::*;
  let mask_0f = vdupq_n_u8(0x0F);
  let eight = vdupq_n_s8(8);
  let stride = blocks * Q4_BLOCK;
  let mut totals = [[0.0f64; 4]; MR];
  for b in 0..blocks {
    let mut any_x = false;
    let mut as64 = [0.0f64; MR];
    for m in 0..MR {
      let s = xs[m * blocks + b];
      as64[m] = s as f64;
      if s != 0.0 {
        any_x = true;
      }
    }
    if !any_x {
      continue;
    }
    let x_lo: [int8x16_t; MR] = std::array::from_fn(|m| unsafe {
      vld1q_s8(xq.as_ptr().add(m * stride + b * Q4_BLOCK))
    });
    let x_hi: [int8x16_t; MR] = std::array::from_fn(|m| unsafe {
      vld1q_s8(xq.as_ptr().add(m * stride + b * Q4_BLOCK + Q4_HALF))
    });
    let nib_base = b * 4 * Q4_HALF;
    let scale_base = b * 4;
    for r in 0..4 {
      let ws64 = p_scales[scale_base + r];
      if ws64 == 0.0 {
        continue;
      }
      // SAFETY: `p_nib` holds `blocks * 64` contiguous bytes.
      let raw = unsafe { vld1q_u8(p_nib.as_ptr().add(nib_base + r * Q4_HALF)) };
      let w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight);
      let w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
      for m in 0..MR {
        if as64[m] == 0.0 {
          continue;
        }
        let mut acc = vdupq_n_s32(0);
        unsafe {
          std::arch::asm!(
            ".arch_extension dotprod",
            "sdot {acc:v}.4s, {x0:v}.16b, {w0:v}.16b",
            "sdot {acc:v}.4s, {x1:v}.16b, {w1:v}.16b",
            acc = inout(vreg) acc,
            x0 = in(vreg) x_lo[m],
            w0 = in(vreg) w_lo,
            x1 = in(vreg) x_hi[m],
            w1 = in(vreg) w_hi,
            options(pure, nomem, nostack)
          );
        }
        let dot = vaddvq_s32(acc);
        totals[m][r] += dot as f64 * (as64[m] * ws64);
      }
    }
  }
  for m in 0..MR {
    for r in 0..4 {
      out[m * ldc + r] = totals[m][r] as f32;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_dot_avx2(
  xq: &[i8],
  xs: &[f32],
  w_nib: &[u8],
  w_scales: &[u16],
  blocks: usize,
) -> f32 {
  use std::arch::x86_64::*;
  let mask_0f = _mm_set1_epi8(0x0F);
  let eight = _mm_set1_epi8(8);
  let mut total = 0.0f64;
  for b in 0..blocks {
    let ws = w_scales[b];
    let as_ = xs[b];
    if ws == 0 || as_ == 0.0 {
      continue;
    }
    let raw = unsafe { _mm_loadu_si128(w_nib.as_ptr().add(b * Q4_HALF) as *const __m128i) };
    let w_lo_128 = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), eight);
    let w_hi_128 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), eight);
    let w_lo_16 = _mm256_cvtepi8_epi16(w_lo_128);
    let w_hi_16 = _mm256_cvtepi8_epi16(w_hi_128);
    let x_lo_16 = _mm256_cvtepi8_epi16(unsafe {
      _mm_loadu_si128(xq.as_ptr().add(b * Q4_BLOCK) as *const __m128i)
    });
    let x_hi_16 = _mm256_cvtepi8_epi16(unsafe {
      _mm_loadu_si128(xq.as_ptr().add(b * Q4_BLOCK + Q4_HALF) as *const __m128i)
    });
    let sum32 = _mm256_add_epi32(
      _mm256_madd_epi16(x_lo_16, w_lo_16),
      _mm256_madd_epi16(x_hi_16, w_hi_16),
    );
    let lo128 = _mm256_castsi256_si128(sum32);
    let hi128 = _mm256_extracti128_si256::<1>(sum32);
    let s = _mm_add_epi32(lo128, hi128);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b00_00_00_01>(s));
    let dot = _mm_cvtsi128_si32(s);
    total += dot as f64 * (as_ as f64 * f16_bits_to_f32(ws) as f64);
  }
  total as f32
}

fn row_dot_portable(
  xq: &[i8],
  xs: &[f32],
  w_nib: &[u8],
  w_scales: &[u16],
  blocks: usize,
) -> f32 {
  let mut total = 0.0f64;
  for b in 0..blocks {
    let ws = w_scales[b];
    let as_ = xs[b];
    if ws == 0 || as_ == 0.0 {
      continue;
    }
    let dot = dot_block_portable(
      &xq[b * Q4_BLOCK..(b + 1) * Q4_BLOCK],
      &w_nib[b * Q4_HALF..(b + 1) * Q4_HALF],
    );
    total += dot as f64 * (as_ as f64 * f16_bits_to_f32(ws) as f64);
  }
  total as f32
}

/// `out[rows × w.rows] = X[rows × w.cols] · Wᵀ` under the detected W4A8 kernel.
pub fn gemm_i4(x: &[f32], w: &QuantizedMatrixI4, out: &mut [f32]) -> Result<(), String> {
  gemm_i4_under(detect_i4(), x, w, out)
}

/// [`gemm_i4`] under an explicit kernel — cross-ISA bitwise oracle seam.
pub fn gemm_i4_under(
  isa: Int4Isa,
  x: &[f32],
  w: &QuantizedMatrixI4,
  out: &mut [f32],
) -> Result<(), String> {
  let (dim_in, rows_out, blocks) = (w.cols, w.rows, w.blocks_per_row);
  let rows = out.len() / rows_out;
  if out.len() != rows * rows_out || x.len() < rows * dim_in {
    return Err("encoder: int4 GEMM operand shapes disagree".to_string());
  }
  if isa != Int4Isa::Portable && isa != detect_i4() && !kernel_present(isa) {
    return Err(format!("encoder: int4 kernel {} is not present on this CPU", isa.label()));
  }
  if rows == 0 {
    return Ok(());
  }

  let padded_cols = blocks * Q4_BLOCK;
  let mut xq = vec![0i8; rows * padded_cols];
  let mut xs = vec![0.0f32; rows * blocks];
  if rows <= 32 {
    for ((codes, scales), row) in xq
      .chunks_exact_mut(padded_cols)
      .zip(xs.chunks_exact_mut(blocks))
      .zip(x[..rows * dim_in].chunks_exact(dim_in))
    {
      quantize_act_row(row, dim_in, codes, scales);
    }
  } else {
    xq.par_chunks_exact_mut(padded_cols)
      .zip(xs.par_chunks_exact_mut(blocks))
      .zip(x[..rows * dim_in].par_chunks_exact(dim_in))
      .for_each(|((codes, scales), row)| quantize_act_row(row, dim_in, codes, scales));
  }

  let max_threads = super::forward::throughput_shards().max(1);
  // Column-sharded parallelism for small-M query/mini-batches (`rows < max_threads * 4`):
  // every core reads a disjoint slice of the 4-bit weights ONCE instead of every core
  // streaming the entire weight matrix redundantly!
  if rows < max_threads.saturating_mul(4) && rows_out >= 8 {
    let n_tiles = rows_out.div_ceil(4);
    let n_shards = max_threads.min(n_tiles).max(1);
    let cols_per_shard = n_tiles.div_ceil(n_shards) * 4;
    let col_bands: Vec<(usize, usize)> = (0..rows_out)
      .step_by(cols_per_shard)
      .map(|c0| (c0, (c0 + cols_per_shard).min(rows_out)))
      .collect();
    let band_outs: Vec<(usize, usize, Vec<f32>)> = col_bands
      .into_par_iter()
      .map(|(col_start, col_end)| {
        let band_cols = col_end - col_start;
        let mut band = vec![0.0f32; rows * band_cols];
        drive_i4_cols(isa, &xq, &xs, w, col_start, col_end, &mut band);
        (col_start, band_cols, band)
      })
      .collect();
    for (col_start, band_cols, band) in band_outs {
      for r in 0..rows {
        let dst = &mut out[r * rows_out + col_start..r * rows_out + col_start + band_cols];
        let src = &band[r * band_cols..(r + 1) * band_cols];
        dst.copy_from_slice(src);
      }
    }
  } else {
    let shards = max_threads.clamp(1, rows);
    let shard_rows = rows.div_ceil(shards);
    out
      .par_chunks_mut(shard_rows * rows_out)
      .enumerate()
      .for_each(|(shard, out_shard)| {
        let first = shard * shard_rows;
        let count = out_shard.len() / rows_out;
        let xq_s = &xq[first * padded_cols..(first + count) * padded_cols];
        let xs_s = &xs[first * blocks..(first + count) * blocks];
        drive_i4_cols(isa, xq_s, xs_s, w, 0, rows_out, out_shard);
      });
  }
  Ok(())
}

fn drive_i4_cols(
  isa: Int4Isa,
  xq: &[i8],
  xs: &[f32],
  w: &QuantizedMatrixI4,
  col_start: usize,
  col_end: usize,
  out: &mut [f32],
) {
  let blocks = w.blocks_per_row;
  let padded_cols = blocks * Q4_BLOCK;
  let nib_stride = blocks * Q4_HALF;
  let band_cols = col_end - col_start;
  let rows = out.len() / band_cols;
  match isa {
    #[cfg(target_arch = "aarch64")]
    Int4Isa::NeonDotprod => {
      let mut col = col_start;
      while col + 4 <= col_end && col.is_multiple_of(4) {
        let p_idx = col / 4;
        let p_nib = &w.packed_x4_nib[p_idx * blocks * 4 * Q4_HALF..(p_idx + 1) * blocks * 4 * Q4_HALF];
        let p_scales = &w.packed_x4_scales[p_idx * blocks * 4..(p_idx + 1) * blocks * 4];
        let local_col = col - col_start;
        let mut r = 0usize;
        while r + 4 <= rows {
          // SAFETY: dotprod verified by caller; pre-packed 4-row panel bounds match.
          unsafe {
            tile_neon_packed_x4::<4>(
              &xq[r * padded_cols..(r + 4) * padded_cols],
              &xs[r * blocks..(r + 4) * blocks],
              p_nib,
              p_scales,
              blocks,
              &mut out[r * band_cols + local_col..],
              band_cols,
            );
          }
          r += 4;
        }
        if r + 2 <= rows {
          unsafe {
            tile_neon_packed_x4::<2>(
              &xq[r * padded_cols..(r + 2) * padded_cols],
              &xs[r * blocks..(r + 2) * blocks],
              p_nib,
              p_scales,
              blocks,
              &mut out[r * band_cols + local_col..],
              band_cols,
            );
          }
          r += 2;
        }
        if r < rows {
          unsafe {
            tile_neon_packed_x4::<1>(
              &xq[r * padded_cols..(r + 1) * padded_cols],
              &xs[r * blocks..(r + 1) * blocks],
              p_nib,
              p_scales,
              blocks,
              &mut out[r * band_cols + local_col..],
              band_cols,
            );
          }
        }
        col += 4;
      }
      while col < col_end {
        let local_col = col - col_start;
        let wn = &w.nibbles[col * nib_stride..(col + 1) * nib_stride];
        let ws = &w.scales[col * blocks..(col + 1) * blocks];
        for r in 0..rows {
          let xq_row = &xq[r * padded_cols..(r + 1) * padded_cols];
          let xs_row = &xs[r * blocks..(r + 1) * blocks];
          // SAFETY: dotprod verified by caller.
          out[r * band_cols + local_col] = unsafe { row_dot_neon(xq_row, xs_row, wn, ws, blocks) };
        }
        col += 1;
      }
    }
    #[cfg(target_arch = "x86_64")]
    Int4Isa::Avx2 => {
      for col in col_start..col_end {
        let local_col = col - col_start;
        let wn = &w.nibbles[col * nib_stride..(col + 1) * nib_stride];
        let ws = &w.scales[col * blocks..(col + 1) * blocks];
        for r in 0..rows {
          let xq_row = &xq[r * padded_cols..(r + 1) * padded_cols];
          let xs_row = &xs[r * blocks..(r + 1) * blocks];
          // SAFETY: avx2 verified by caller.
          out[r * band_cols + local_col] = unsafe { row_dot_avx2(xq_row, xs_row, wn, ws, blocks) };
        }
      }
    }
    _ => {
      for col in col_start..col_end {
        let local_col = col - col_start;
        let wn = &w.nibbles[col * nib_stride..(col + 1) * nib_stride];
        let ws = &w.scales[col * blocks..(col + 1) * blocks];
        for r in 0..rows {
          let xq_row = &xq[r * padded_cols..(r + 1) * padded_cols];
          let xs_row = &xs[r * blocks..(r + 1) * blocks];
          out[r * band_cols + local_col] = row_dot_portable(xq_row, xs_row, wn, ws, blocks);
        }
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn seeded(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
      .map(|_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s % 2001) as f32 / 1000.0) - 1.0
      })
      .collect()
  }

  #[test]
  fn every_present_int4_kernel_is_bit_identical_to_portable_and_tracks_f32() {
    for &(rows, dim_in, rows_out) in &[(1, 1, 1), (3, 31, 5), (5, 32, 9), (7, 65, 13), (6, 128, 17)] {
      let x = seeded(rows * dim_in, 0x101 + dim_in as u64);
      let w_f32 = seeded(rows_out * dim_in, 0x202 + rows_out as u64);
      let w_q4 = QuantizedMatrixI4::quantize(&w_f32, rows_out, dim_in).unwrap();

      let mut ref_out = vec![0.0f32; rows * rows_out];
      gemm_i4_under(Int4Isa::Portable, &x, &w_q4, &mut ref_out).unwrap();
      let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();

      for isa in present_i4_kernels() {
        let mut got = vec![0.0f32; rows * rows_out];
        gemm_i4_under(isa, &x, &w_q4, &mut got).unwrap();
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
          got_bits, ref_bits,
          "int4 kernel {} diverged from portable at ({rows}×{dim_in}×{rows_out})",
          isa.label()
        );
      }

      // Thread-count invariance (1 thread vs default pool).
      let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
          let mut out = vec![0.0f32; rows * rows_out];
          gemm_i4(&x, &w_q4, &mut out).unwrap();
          out
        });
      assert_eq!(
        single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_bits
      );

      // Quantization accuracy check vs exact f32 matmul on wider dims.
      if dim_in >= 64 {
        let mut f32_out = vec![0.0f32; rows * rows_out];
        for r in 0..rows {
          for o in 0..rows_out {
            let mut acc = 0.0f64;
            for k in 0..dim_in {
              acc += x[r * dim_in + k] as f64 * w_f32[o * dim_in + k] as f64;
            }
            f32_out[r * rows_out + o] = acc as f32;
          }
        }
        let dot: f64 = ref_out.iter().zip(&f32_out).map(|(a, b)| *a as f64 * *b as f64).sum();
        let na: f64 = ref_out.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = f32_out.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        assert!(cos > 0.99, "W4A8 cosine vs f32 too low ({cos:.4}) at dim={dim_in}");
      }
    }
  }
}
