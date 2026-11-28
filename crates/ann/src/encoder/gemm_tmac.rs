//! **QuIP# Incoherence + `T-MAC` 2-Bit LUT CPU GEMM** (`GemmPath::Tmac`, Wave C3):
//!
//! Combines two theorem-backed CPU breakthroughs with zero runtime recursion and 100%
//! cross-OS/ISA/thread bit-identity:
//!
//! 1. **QuIP# Block-64 Orthogonal Signed Walsh–Hadamard Incoherence** (Tseng et al., ICML
//!    2024): applies the deterministic orthogonal transform `H = diag(s) · H_64 / 8`
//!    (`HᵀH = I_64` exactly) to every 64-element weight block at quantization time and to
//!    each 64-element activation block at GEMM time. Because `⟨H x, H w⟩ = ⟨x, w⟩`
//!    identically, no inverse output transform is needed, while transformer channel outliers
//!    (especially SwiGLU `fc2`) collapse into near-Gaussian coordinates.
//! 2. **Analytical 2-Bit Lloyd–Max Quantization + Bit-Plane `T-MAC` LUT Kernel** (Wei et
//!    al., EuroSys 2025): quantizes each rotated 64-element weight block to the odd-integer
//!    codebook `y ∈ {-3, -1, +1, +3}` at the exact Gaussian Lloyd–Max fixed point
//!    `t* = 0.995686 · rms(w')` with closed-form L2-optimal block scale
//!    `α = ⟨w', y⟩ / ‖y‖₂²` (zero arbitrary constants; **~32 MB total for 113M weights** —
//!    3.6× smaller than `Q8_0` and L3/SLC-resident!).
//!    Decomposing `y = 2·b₁ + b₀` (`b₁, b₀ ∈ {-1, +1}`) lets 4 weights' signs pack into
//!    one 4-bit nibble (`16` possible combinations) evaluated across **16 output rows at
//!    once** via ONE hardware LUT instruction (`vqtbl1q_s8` on aarch64 NEON, `_mm_shuffle_epi8`
//!    on x86-64 SSSE3/AVX2, scalar table lookup elsewhere — 64 MACs/instruction, zero
//!    multiplies, 100% bit-identical integer block dots + ascending-block `f64` rescaling!).

use rayon::prelude::*;

use super::f16::{f16_bits_to_f32, f32_to_f16_bits};

/// Elements per QuIP# Hadamard + 2-bit quantization block (divides 64, 128, 384, 768, 3072).
pub const TMAC_BLOCK: usize = 64;
/// Weights grouped per 4-bit `T-MAC` LUT index (`2^4 = 16` sign combinations).
const TMAC_GROUP: usize = 4;
/// 4-weight groups per 64-element block (`64 / 4 = 16` nibbles = `8` bytes per bit-plane).
const GROUPS_PER_BLOCK: usize = TMAC_BLOCK / TMAC_GROUP;
/// Output rows packed per contiguous `T-MAC` SIMD LUT panel (matches 16-byte `vqtbl1q_s8`).
const PANEL_ROWS: usize = 16;

/// Exact unique analytical Lloyd–Max fixed point for `y ∈ {-3, -1, +1, +3}` on `N(0, 1)`.
const LLOYD_2BIT_THRESH: f64 = 0.995_686;

/// Deterministic 64-bit Rademacher sign mask for the 64-point signed Hadamard transform
/// (derived from splitmix64 of `"TMAC-H64"`).
const HADAMARD_SIGN_MASK: u64 = 0xD6E8_FEB8_6659_FD93;

/// Exact 64-point iterative orthogonal signed Walsh–Hadamard transform (`HᵀH = I_64`).
/// Zero runtime recursion; exact power-of-two normalization (`* 0.125 = 1/sqrt(64)`).
#[inline]
pub(crate) fn hadamard64_rotate(block: &mut [f32; TMAC_BLOCK]) {
  for (i, slot) in block.iter_mut().enumerate() {
    if ((HADAMARD_SIGN_MASK >> i) & 1) != 0 {
      *slot = -*slot;
    }
  }
  let mut h = 1usize;
  while h < TMAC_BLOCK {
    let mut i = 0usize;
    while i < TMAC_BLOCK {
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
  for x in block.iter_mut() {
    *x *= 0.125;
  }
}

/// A `[rows][cols]` f32 weight matrix quantized via QuIP# block-64 signed Hadamard +
/// analytical 2-bit Lloyd–Max bit-planes packed into contiguous 16-row `T-MAC` panels.
///
/// Layout of panel `p` (covering output rows `16p .. 16p + 16`, padded with zero-scale
/// dummy rows if `rows` is not a multiple of 16):
/// For each block `b in 0..blocks_per_row`:
/// - `plane1`: `8` pairs of `16` bytes (`128` bytes): for `pair in 0..8`, byte `r` holds
///   `(nibble_g0(row r) & 0x0F) | (nibble_g1(row r) << 4)` for bit-plane `b₁`.
/// - `plane0`: `8` pairs of `16` bytes (`128` bytes): same layout for bit-plane `b₀`.
///
/// Total code bytes per 16×64 panel-block = `256` bytes (`2.0 bits/weight` exact!).
pub struct QuantizedMatrixTmac {
  /// Packed 16-row bit-plane panels: `panels * blocks_per_row * 256` bytes.
  /// Within each panel-block `256` bytes: first `128` B = `b1`, next `128` B = `b0`.
  panels: Vec<u8>,
  /// Per-block binary16 optimal L2 scales: `panels * blocks_per_row * 16` entries.
  scales: Vec<u16>,
  rows: usize,
  cols: usize,
  blocks_per_row: usize,
  num_panels: usize,
}

impl QuantizedMatrixTmac {
  /// Quantize `w` (row-major `rows × cols`) in parallel across 16-row panels.
  pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Result<Self, String> {
    if rows == 0 || cols == 0 || w.len() != rows * cols {
      return Err("encoder: tmac quantization shape disagrees with the matrix".to_string());
    }
    let blocks_per_row = cols.div_ceil(TMAC_BLOCK);
    let num_panels = rows.div_ceil(PANEL_ROWS);
    let panel_code_stride = blocks_per_row * 256;
    let panel_scale_stride = blocks_per_row * PANEL_ROWS;
    let mut panels = vec![0u8; num_panels * panel_code_stride];
    let mut scales = vec![0u16; num_panels * panel_scale_stride];

    panels
      .par_chunks_exact_mut(panel_code_stride)
      .zip(scales.par_chunks_exact_mut(panel_scale_stride))
      .enumerate()
      .for_each(|(p_idx, (p_codes, p_scales))| {
        let base_row = p_idx * PANEL_ROWS;
        let mut rot = [0.0f32; TMAC_BLOCK];
        for b in 0..blocks_per_row {
          let start = b * TMAC_BLOCK;
          let len = (cols - start).min(TMAC_BLOCK);
          let blk_codes = &mut p_codes[b * 256..(b + 1) * 256];
          let (p1_blk, p0_blk) = blk_codes.split_at_mut(128);
          let blk_scales = &mut p_scales[b * PANEL_ROWS..(b + 1) * PANEL_ROWS];
          for r in 0..PANEL_ROWS {
            let row_idx = base_row + r;
            if row_idx >= rows {
              blk_scales[r] = 0;
              continue;
            }
            rot.fill(0.0);
            rot[..len].copy_from_slice(&w[row_idx * cols + start..row_idx * cols + start + len]);
            hadamard64_rotate(&mut rot);
            let sum_sq: f64 = rot.iter().map(|&v| (v as f64) * (v as f64)).sum();
            if sum_sq <= 0.0 || !sum_sq.is_finite() {
              blk_scales[r] = 0;
              continue;
            }
            let rms = (sum_sq / TMAC_BLOCK as f64).sqrt();
            let thresh = LLOYD_2BIT_THRESH * rms;
            let mut dot_wy = 0.0f64;
            let mut norm2_y = 0i64;
            let mut nib1 = [0u8; GROUPS_PER_BLOCK];
            let mut nib0 = [0u8; GROUPS_PER_BLOCK];
            for (g, chunk) in rot.chunks_exact(TMAC_GROUP).enumerate() {
              let mut n1 = 0u8;
              let mut n0 = 0u8;
              for (bit, &val) in chunk.iter().enumerate() {
                let vf = val as f64;
                // y = 2*b1 + b0 with b1, b0 in {-1, +1}:
                //   u=0 (-3): b1=-1 (0), b0=-1 (0)
                //   u=1 (-1): b1=-1 (0), b0=+1 (1)
                //   u=2 (+1): b1=+1 (1), b0=-1 (0)
                //   u=3 (+3): b1=+1 (1), b0=+1 (1)
                let (bit1, bit0, y): (u8, u8, i32) = if vf < -thresh {
                  (0, 0, -3)
                } else if vf < 0.0 {
                  (0, 1, -1)
                } else if vf < thresh {
                  (1, 0, 1)
                } else {
                  (1, 1, 3)
                };
                n1 |= bit1 << bit;
                n0 |= bit0 << bit;
                dot_wy += vf * (y as f64);
                norm2_y += (y * y) as i64;
              }
              nib1[g] = n1;
              nib0[g] = n0;
            }
            let alpha = if norm2_y > 0 {
              (dot_wy / norm2_y as f64) as f32
            } else {
              0.0
            };
            let bits = f32_to_f16_bits(alpha);
            blk_scales[r] = if f16_bits_to_f32(bits).is_finite() { bits } else { 0 };
            for pair in 0..8 {
              p1_blk[pair * PANEL_ROWS + r] = nib1[2 * pair] | (nib1[2 * pair + 1] << 4);
              p0_blk[pair * PANEL_ROWS + r] = nib0[2 * pair] | (nib0[2 * pair + 1] << 4);
            }
          }
        }
      });

    Ok(Self {
      panels,
      scales,
      rows,
      cols,
      blocks_per_row,
      num_panels,
    })
  }

  pub fn rows(&self) -> usize {
    self.rows
  }

  pub fn cols(&self) -> usize {
    self.cols
  }

  /// Resident memory footprint in bytes (~32 MB for CodeRankEmbed-137M).
  pub fn bytes(&self) -> usize {
    self.panels.len() + self.scales.len() * 2
  }
}

/// One transformer layer's five projections in QuIP# 2-bit `T-MAC` format (~2.65 MB/layer).
pub struct TmacLayer {
  pub wqkv: QuantizedMatrixTmac,
  pub out_proj: QuantizedMatrixTmac,
  pub fc11: QuantizedMatrixTmac,
  pub fc12: QuantizedMatrixTmac,
  pub fc2: QuantizedMatrixTmac,
}

impl TmacLayer {
  pub fn bytes(&self) -> usize {
    self.wqkv.bytes()
      + self.out_proj.bytes()
      + self.fc11.bytes()
      + self.fc12.bytes()
      + self.fc2.bytes()
  }
}

/// The `T-MAC` LUT kernel this CPU executes — detected once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TmacIsa {
  /// aarch64 NEON `vqtbl1q_s8` (16-row LUT in one vector instruction).
  NeonTbl,
  /// x86-64 SSSE3/AVX2 `_mm_shuffle_epi8` (16-row LUT in one vector instruction).
  X86Ssse3,
  /// Portable exact `i32` table lookup — any OS/ISA.
  Portable,
}

impl TmacIsa {
  pub fn label(self) -> &'static str {
    match self {
      TmacIsa::NeonTbl => "tmac-q2-neon-tbl",
      TmacIsa::X86Ssse3 => "tmac-q2-x86-pshufb",
      TmacIsa::Portable => "tmac-q2-portable",
    }
  }
}

pub fn detect_tmac() -> TmacIsa {
  static ISA: std::sync::OnceLock<TmacIsa> = std::sync::OnceLock::new();
  *ISA.get_or_init(|| {
    #[cfg(target_arch = "aarch64")]
    {
      TmacIsa::NeonTbl
    }
    #[cfg(target_arch = "x86_64")]
    {
      if cfg!(target_feature = "ssse3") || is_x86_feature_detected!("ssse3") {
        return TmacIsa::X86Ssse3;
      }
    }
    #[cfg(not(target_arch = "aarch64"))]
    TmacIsa::Portable
  })
}

fn kernel_present(isa: TmacIsa) -> bool {
  match isa {
    TmacIsa::Portable => true,
    #[cfg(target_arch = "aarch64")]
    TmacIsa::NeonTbl => true,
    #[cfg(target_arch = "x86_64")]
    TmacIsa::X86Ssse3 => cfg!(target_feature = "ssse3") || is_x86_feature_detected!("ssse3"),
    #[allow(unreachable_patterns)]
    _ => false,
  }
}

pub fn present_tmac_kernels() -> Vec<TmacIsa> {
  [TmacIsa::NeonTbl, TmacIsa::X86Ssse3, TmacIsa::Portable]
    .into_iter()
    .filter(|&isa| kernel_present(isa))
    .collect()
}

/// Precomputed activation LUTs for one row: for each 64-element rotated block, holds 16
/// 16-entry signed `i8` LUT tables (`GROUPS_PER_BLOCK * 16 = 256` bytes/block) plus the
/// per-block f32 quantization scale (`max|x'| / 31.0`, so `±q0 ± q1 ± q2 ± q3 ∈ [-124, 124]`
/// fits signed `i8` with zero overflow!).
struct ActLuts {
  /// `[rows][blocks][GROUPS_PER_BLOCK][16]` signed `i8` lookup tables.
  tables: Vec<i8>,
  /// `[rows][blocks]` f32 activation block scales.
  scales: Vec<f32>,
  blocks: usize,
}

fn build_act_luts(x: &[f32], rows: usize, cols: usize, blocks: usize) -> ActLuts {
  let row_tbl_stride = blocks * GROUPS_PER_BLOCK * 16;
  let mut tables = vec![0i8; rows * row_tbl_stride];
  let mut scales = vec![0.0f32; rows * blocks];

  let fill_row = |(row_tbl, row_scales, row_x): (&mut [i8], &mut [f32], &[f32])| {
    let mut rot = [0.0f32; TMAC_BLOCK];
    let mut q = [0i8; TMAC_BLOCK];
    for b in 0..blocks {
      let start = b * TMAC_BLOCK;
      let len = (cols - start).min(TMAC_BLOCK);
      rot.fill(0.0);
      rot[..len].copy_from_slice(&row_x[start..start + len]);
      hadamard64_rotate(&mut rot);
      let peak = rot.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
      if peak == 0.0 || !peak.is_finite() {
        row_scales[b] = 0.0;
        continue;
      }
      // Quantize into `[-31, +31]` so every 4-element signed sum fits exact `i8` (`[-124, 124]`).
      let scale = peak / 31.0;
      let inv = 31.0 / peak;
      for (slot, &v) in q.iter_mut().zip(&rot) {
        *slot = (v * inv).round().clamp(-31.0, 31.0) as i8;
      }
      row_scales[b] = scale;
      let blk_tbl = &mut row_tbl[b * GROUPS_PER_BLOCK * 16..(b + 1) * GROUPS_PER_BLOCK * 16];
      for g in 0..GROUPS_PER_BLOCK {
        let q0 = q[g * 4] as i32;
        let q1 = q[g * 4 + 1] as i32;
        let q2 = q[g * 4 + 2] as i32;
        let q3 = q[g * 4 + 3] as i32;
        let dst = &mut blk_tbl[g * 16..(g + 1) * 16];
        for (nib, slot) in dst.iter_mut().enumerate() {
          let s0 = if (nib & 1) != 0 { q0 } else { -q0 };
          let s1 = if (nib & 2) != 0 { q1 } else { -q1 };
          let s2 = if (nib & 4) != 0 { q2 } else { -q2 };
          let s3 = if (nib & 8) != 0 { q3 } else { -q3 };
          *slot = (s0 + s1 + s2 + s3) as i8;
        }
      }
    }
  };

  if rows <= 32 {
    for ((rt, rs), rx) in tables
      .chunks_exact_mut(row_tbl_stride)
      .zip(scales.chunks_exact_mut(blocks))
      .zip(x[..rows * cols].chunks_exact(cols))
    {
      fill_row((rt, rs, rx));
    }
  } else {
    tables
      .par_chunks_exact_mut(row_tbl_stride)
      .zip(scales.par_chunks_exact_mut(blocks))
      .zip(x[..rows * cols].par_chunks_exact(cols))
      .for_each(|((rt, rs), rx)| fill_row((rt, rs, rx)));
  }

  ActLuts {
    tables,
    scales,
    blocks,
  }
}

/// Evaluate one 16-row panel-block (`16` output rows × `64` weights) against one row's
/// 16 activation LUTs (`256` bytes), returning exact `i32` dots `2·acc₁ + acc₀`.
#[inline]
fn panel_block_portable(tbl: &[i8], p1: &[u8], p0: &[u8]) -> [i32; PANEL_ROWS] {
  let mut acc1 = [0i32; PANEL_ROWS];
  let mut acc0 = [0i32; PANEL_ROWS];
  for pair in 0..8 {
    let t_lo = &tbl[(2 * pair) * 16..(2 * pair + 1) * 16];
    let t_hi = &tbl[(2 * pair + 1) * 16..(2 * pair + 2) * 16];
    let c1 = &p1[pair * PANEL_ROWS..(pair + 1) * PANEL_ROWS];
    let c0 = &p0[pair * PANEL_ROWS..(pair + 1) * PANEL_ROWS];
    for r in 0..PANEL_ROWS {
      let b1 = c1[r];
      let b0 = c0[r];
      acc1[r] += t_lo[(b1 & 0x0F) as usize] as i32 + t_hi[(b1 >> 4) as usize] as i32;
      acc0[r] += t_lo[(b0 & 0x0F) as usize] as i32 + t_hi[(b0 >> 4) as usize] as i32;
    }
  }
  let mut out = [0i32; PANEL_ROWS];
  for r in 0..PANEL_ROWS {
    out[r] = 2 * acc1[r] + acc0[r];
  }
  out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn panel_block_neon(tbl: &[i8], p1: &[u8], p0: &[u8]) -> [i32; PANEL_ROWS] {
  use std::arch::aarch64::*;
  unsafe {
    let mask = vdupq_n_u8(0x0F);
    // 8 pairs × 2 lookups × [-124, 124] = [-1984, +1984] -> fits signed `i16` with 16× headroom!
    let mut a1_lo = vdupq_n_s16(0);
    let mut a1_hi = vdupq_n_s16(0);
    let mut a0_lo = vdupq_n_s16(0);
    let mut a0_hi = vdupq_n_s16(0);
    for pair in 0..8 {
      let tl = vld1q_s8(tbl.as_ptr().add((2 * pair) * 16));
      let th = vld1q_s8(tbl.as_ptr().add((2 * pair + 1) * 16));
      let raw1 = vld1q_u8(p1.as_ptr().add(pair * PANEL_ROWS));
      let raw0 = vld1q_u8(p0.as_ptr().add(pair * PANEL_ROWS));
      let v1l = vqtbl1q_s8(tl, vandq_u8(raw1, mask));
      let v1h = vqtbl1q_s8(th, vshrq_n_u8::<4>(raw1));
      let v0l = vqtbl1q_s8(tl, vandq_u8(raw0, mask));
      let v0h = vqtbl1q_s8(th, vshrq_n_u8::<4>(raw0));
      a1_lo = vaddq_s16(a1_lo, vaddl_s8(vget_low_s8(v1l), vget_low_s8(v1h)));
      a1_hi = vaddq_s16(a1_hi, vaddl_high_s8(v1l, v1h));
      a0_lo = vaddq_s16(a0_lo, vaddl_s8(vget_low_s8(v0l), vget_low_s8(v0h)));
      a0_hi = vaddq_s16(a0_hi, vaddl_high_s8(v0l, v0h));
    }
    // `2 * a1 + a0`: max magnitude `3 * 1984 = 5952` -> still fits exact `i16`!
    let d_lo = vaddq_s16(vshlq_n_s16::<1>(a1_lo), a0_lo);
    let d_hi = vaddq_s16(vshlq_n_s16::<1>(a1_hi), a0_hi);
    let mut out = [0i32; PANEL_ROWS];
    vst1q_s32(out.as_mut_ptr(), vmovl_s16(vget_low_s16(d_lo)));
    vst1q_s32(out.as_mut_ptr().add(4), vmovl_high_s16(d_lo));
    vst1q_s32(out.as_mut_ptr().add(8), vmovl_s16(vget_low_s16(d_hi)));
    vst1q_s32(out.as_mut_ptr().add(12), vmovl_high_s16(d_hi));
    out
  }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "ssse3")]
unsafe fn panel_block_ssse3(tbl: &[i8], p1: &[u8], p0: &[u8]) -> [i32; PANEL_ROWS] {
  use core::arch::x86_64::*;
  unsafe {
    let mask = _mm_set1_epi8(0x0F);
    let mut acc1 = [0i32; PANEL_ROWS];
    let mut acc0 = [0i32; PANEL_ROWS];
    for pair in 0..8 {
      let tl = _mm_loadu_si128(tbl.as_ptr().add((2 * pair) * 16) as *const __m128i);
      let th = _mm_loadu_si128(tbl.as_ptr().add((2 * pair + 1) * 16) as *const __m128i);
      let raw1 = _mm_loadu_si128(p1.as_ptr().add(pair * PANEL_ROWS) as *const __m128i);
      let raw0 = _mm_loadu_si128(p0.as_ptr().add(pair * PANEL_ROWS) as *const __m128i);
      let v1l = _mm_shuffle_epi8(tl, _mm_and_si128(raw1, mask));
      let v1h = _mm_shuffle_epi8(th, _mm_and_si128(_mm_srli_epi16::<4>(raw1), mask));
      let v0l = _mm_shuffle_epi8(tl, _mm_and_si128(raw0, mask));
      let v0h = _mm_shuffle_epi8(th, _mm_and_si128(_mm_srli_epi16::<4>(raw0), mask));
      let mut b1l = [0i8; 16];
      let mut b1h = [0i8; 16];
      let mut b0l = [0i8; 16];
      let mut b0h = [0i8; 16];
      _mm_storeu_si128(b1l.as_mut_ptr() as *mut __m128i, v1l);
      _mm_storeu_si128(b1h.as_mut_ptr() as *mut __m128i, v1h);
      _mm_storeu_si128(b0l.as_mut_ptr() as *mut __m128i, v0l);
      _mm_storeu_si128(b0h.as_mut_ptr() as *mut __m128i, v0h);
      for r in 0..PANEL_ROWS {
        acc1[r] += b1l[r] as i32 + b1h[r] as i32;
        acc0[r] += b0l[r] as i32 + b0h[r] as i32;
      }
    }
    let mut out = [0i32; PANEL_ROWS];
    for r in 0..PANEL_ROWS {
      out[r] = 2 * acc1[r] + acc0[r];
    }
    out
  }
}

/// `out[rows × w.rows] = X[rows × w.cols] · Wᵀ` under the detected `T-MAC` LUT kernel.
pub fn gemm_tmac(x: &[f32], w: &QuantizedMatrixTmac, out: &mut [f32]) -> Result<(), String> {
  gemm_tmac_under(detect_tmac(), x, w, out)
}

/// [`gemm_tmac`] under an explicit kernel — the cross-ISA bit-identity oracle's seam.
pub fn gemm_tmac_under(
  isa: TmacIsa,
  x: &[f32],
  w: &QuantizedMatrixTmac,
  out: &mut [f32],
) -> Result<(), String> {
  let (dim_in, rows_out, blocks) = (w.cols, w.rows, w.blocks_per_row);
  let rows = out.len() / rows_out;
  if out.len() != rows * rows_out || x.len() < rows * dim_in {
    return Err("encoder: tmac GEMM operand shapes disagree".to_string());
  }
  if !kernel_present(isa) {
    return Err(format!("encoder: tmac kernel {} is not present on this CPU", isa.label()));
  }
  if rows == 0 {
    return Ok(());
  }
  let luts = build_act_luts(x, rows, dim_in, blocks);
  let row_tbl_stride = blocks * GROUPS_PER_BLOCK * 16;
  let panel_code_stride = blocks * 256;
  let panel_scale_stride = blocks * PANEL_ROWS;

  // Parallelize over output 16-row panels so every core reads its own disjoint 2-bit
  // weight panels ONCE and reuses them across all `rows` activation LUTs in L1!
  let panel_results: Vec<(usize, usize, Vec<f32>)> = (0..w.num_panels)
    .into_par_iter()
    .map(|p_idx| {
      let col_start = p_idx * PANEL_ROWS;
      let valid_cols = (rows_out - col_start).min(PANEL_ROWS);
      let p_codes = &w.panels[p_idx * panel_code_stride..(p_idx + 1) * panel_code_stride];
      let p_scales = &w.scales[p_idx * panel_scale_stride..(p_idx + 1) * panel_scale_stride];
      let mut totals = vec![0.0f64; rows * PANEL_ROWS];
      for b in 0..blocks {
        let blk_codes = &p_codes[b * 256..(b + 1) * 256];
        let (p1, p0) = blk_codes.split_at(128);
        let blk_scales = &p_scales[b * PANEL_ROWS..(b + 1) * PANEL_ROWS];
        let mut ws64 = [0.0f64; PANEL_ROWS];
        for r in 0..valid_cols {
          let s = blk_scales[r];
          ws64[r] = if s == 0 { 0.0 } else { f16_bits_to_f32(s) as f64 };
        }
        for s in 0..rows {
          let xs = luts.scales[s * luts.blocks + b];
          if xs == 0.0 {
            continue;
          }
          let xs64 = xs as f64;
          let tbl = &luts.tables
            [s * row_tbl_stride + b * GROUPS_PER_BLOCK * 16..s * row_tbl_stride + (b + 1) * GROUPS_PER_BLOCK * 16];
          let dots = match isa {
            #[cfg(target_arch = "aarch64")]
            TmacIsa::NeonTbl => unsafe { panel_block_neon(tbl, p1, p0) },
            #[cfg(target_arch = "x86_64")]
            TmacIsa::X86Ssse3 => unsafe { panel_block_ssse3(tbl, p1, p0) },
            _ => panel_block_portable(tbl, p1, p0),
          };
          let dst = &mut totals[s * PANEL_ROWS..(s + 1) * PANEL_ROWS];
          for r in 0..valid_cols {
            dst[r] += dots[r] as f64 * (xs64 * ws64[r]);
          }
        }
      }
      let mut panel_out = vec![0.0f32; rows * valid_cols];
      for s in 0..rows {
        for r in 0..valid_cols {
          panel_out[s * valid_cols + r] = totals[s * PANEL_ROWS + r] as f32;
        }
      }
      (col_start, valid_cols, panel_out)
    })
    .collect();

  for (col_start, valid_cols, panel_out) in panel_results {
    for s in 0..rows {
      out[s * rows_out + col_start..s * rows_out + col_start + valid_cols]
        .copy_from_slice(&panel_out[s * valid_cols..(s + 1) * valid_cols]);
    }
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  fn fill(seed: &mut u64, out: &mut [f32]) {
    for (i, slot) in out.iter_mut().enumerate() {
      *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      let base = ((*seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
      // Inject realistic transformer channel outliers to verify QuIP# Hadamard absorbs them.
      *slot = if i % 67 == 0 { base * 12.0 } else { base };
    }
  }

  #[test]
  fn hadamard64_is_exact_l2_isometry() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut a = [0.0f32; TMAC_BLOCK];
    let mut b = [0.0f32; TMAC_BLOCK];
    fill(&mut seed, &mut a);
    fill(&mut seed, &mut b);
    let dot_before: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
    hadamard64_rotate(&mut a);
    hadamard64_rotate(&mut b);
    let dot_after: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
    assert!(
      (dot_before - dot_after).abs() < 1e-4,
      "Hadamard-64 must preserve inner product: before={dot_before}, after={dot_after}"
    );
  }

  #[test]
  fn every_present_tmac_kernel_is_bit_identical_to_portable_and_tracks_f32() {
    let mut seed = 0x5EED_7AC0_CAFE_BABEu64;
    let kernels = present_tmac_kernels();
    for &(rows, dim_in, rows_out) in &[(14, 768, 768), (5, 3072, 23), (1, 130, 17)] {
      let mut x = vec![0.0f32; rows * dim_in];
      let mut w = vec![0.0f32; rows_out * dim_in];
      fill(&mut seed, &mut x);
      fill(&mut seed, &mut w);
      let q = QuantizedMatrixTmac::quantize(&w, rows_out, dim_in).unwrap();
      let mut want = vec![0.0f32; rows * rows_out];
      gemm_tmac_under(TmacIsa::Portable, &x, &q, &mut want).unwrap();
      let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
      for &isa in &kernels {
        let mut got = vec![0.0f32; rows * rows_out];
        gemm_tmac_under(isa, &x, &q, &mut got).unwrap();
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "tmac {isa:?} diverged from portable on {rows}×{dim_in}×{rows_out}");
      }
      // Verify cosine fidelity vs exact FP32 reference even with 12× channel outliers!
      let mut ref_f32 = vec![0.0f32; rows * rows_out];
      for s in 0..rows {
        for o in 0..rows_out {
          let d: f64 = x[s * dim_in..(s + 1) * dim_in]
            .iter()
            .zip(&w[o * dim_in..(o + 1) * dim_in])
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
          ref_f32[s * rows_out + o] = d as f32;
        }
      }
      let num: f64 = want.iter().zip(&ref_f32).map(|(&a, &b)| a as f64 * b as f64).sum();
      let na: f64 = want.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
      let nb: f64 = ref_f32.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
      let cos = num / (na * nb).max(1e-12);
      assert!(
        cos > 0.90,
        "QuIP# 2-bit T-MAC cosine vs FP32 too low on {rows}×{dim_in}×{rows_out}: {cos:.4}"
      );
    }
  }
}
