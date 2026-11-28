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
/// nibbles + binary16 block scales.
pub struct QuantizedMatrixI4 {
  /// Packed nibbles: `rows * blocks_per_row * 16` bytes (row-major, block-major).
  nibbles: Vec<u8>,
  /// Per-block binary16 scales: `rows * blocks_per_row` entries.
  scales: Vec<u16>,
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

    Ok(Self {
      nibbles,
      scales,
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

  /// Resident memory footprint in bytes (nibbles + f16 scales).
  pub fn bytes(&self) -> usize {
    self.nibbles.len() + self.scales.len() * 2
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

/// 4-output-row batched NEON W4A8 dot: reuses each activation block across 4 weight rows,
/// hiding L2/L3 weight latency while producing identical f64 sums per row.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn row_dot_neon_x4(
  xq: &[i8],
  xs: &[f32],
  w_nib: [&[u8]; 4],
  w_scales: [&[u16]; 4],
  blocks: usize,
) -> [f32; 4] {
  use std::arch::aarch64::*;
  let mask_0f = vdupq_n_u8(0x0F);
  let eight = vdupq_n_s8(8);
  let mut totals = [0.0f64; 4];
  for b in 0..blocks {
    let as_ = xs[b];
    if as_ == 0.0 {
      continue;
    }
    let as64 = as_ as f64;
    let x_lo = unsafe { vld1q_s8(xq.as_ptr().add(b * Q4_BLOCK)) };
    let x_hi = unsafe { vld1q_s8(xq.as_ptr().add(b * Q4_BLOCK + Q4_HALF)) };
    for r in 0..4 {
      let ws = w_scales[r][b];
      if ws == 0 {
        continue;
      }
      let raw = unsafe { vld1q_u8(w_nib[r].as_ptr().add(b * Q4_HALF)) };
      let w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight);
      let w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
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
      totals[r] += dot as f64 * (as64 * f16_bits_to_f32(ws) as f64);
    }
  }
  [
    totals[0] as f32,
    totals[1] as f32,
    totals[2] as f32,
    totals[3] as f32,
  ]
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
  xq.par_chunks_exact_mut(padded_cols)
    .zip(xs.par_chunks_exact_mut(blocks))
    .zip(x[..rows * dim_in].par_chunks_exact(dim_in))
    .for_each(|((codes, scales), row)| quantize_act_row(row, dim_in, codes, scales));

  let nib_stride = blocks * Q4_HALF;
  out
    .par_chunks_exact_mut(rows_out)
    .enumerate()
    .for_each(|(s, out_row)| {
      let xq_row = &xq[s * padded_cols..(s + 1) * padded_cols];
      let xs_row = &xs[s * blocks..(s + 1) * blocks];
      match isa {
        #[cfg(target_arch = "aarch64")]
        Int4Isa::NeonDotprod => {
          let mut o = 0usize;
          while o + 4 <= rows_out {
            let n0 = &w.nibbles[o * nib_stride..(o + 1) * nib_stride];
            let n1 = &w.nibbles[(o + 1) * nib_stride..(o + 2) * nib_stride];
            let n2 = &w.nibbles[(o + 2) * nib_stride..(o + 3) * nib_stride];
            let n3 = &w.nibbles[(o + 3) * nib_stride..(o + 4) * nib_stride];
            let s0 = &w.scales[o * blocks..(o + 1) * blocks];
            let s1 = &w.scales[(o + 1) * blocks..(o + 2) * blocks];
            let s2 = &w.scales[(o + 2) * blocks..(o + 3) * blocks];
            let s3 = &w.scales[(o + 3) * blocks..(o + 4) * blocks];
            // SAFETY: dotprod feature verified by caller / detect_i4.
            let vals = unsafe { row_dot_neon_x4(xq_row, xs_row, [n0, n1, n2, n3], [s0, s1, s2, s3], blocks) };
            out_row[o..o + 4].copy_from_slice(&vals);
            o += 4;
          }
          while o < rows_out {
            let wn = &w.nibbles[o * nib_stride..(o + 1) * nib_stride];
            let ws = &w.scales[o * blocks..(o + 1) * blocks];
            // SAFETY: dotprod feature verified by caller / detect_i4.
            out_row[o] = unsafe { row_dot_neon(xq_row, xs_row, wn, ws, blocks) };
            o += 1;
          }
        }
        #[cfg(target_arch = "x86_64")]
        Int4Isa::Avx2 => {
          for (o, slot) in out_row.iter_mut().enumerate() {
            let wn = &w.nibbles[o * nib_stride..(o + 1) * nib_stride];
            let ws = &w.scales[o * blocks..(o + 1) * blocks];
            // SAFETY: avx2 feature verified by caller / detect_i4.
            *slot = unsafe { row_dot_avx2(xq_row, xs_row, wn, ws, blocks) };
          }
        }
        _ => {
          for (o, slot) in out_row.iter_mut().enumerate() {
            let wn = &w.nibbles[o * nib_stride..(o + 1) * nib_stride];
            let ws = &w.scales[o * blocks..(o + 1) * blocks];
            *slot = row_dot_portable(xq_row, xs_row, wn, ws, blocks);
          }
        }
      }
    });
  Ok(())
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
