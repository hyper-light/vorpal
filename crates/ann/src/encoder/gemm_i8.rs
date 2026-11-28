//! Group-32 int8 GEMM (`Q8_0`: 32-element blocks, `W8A8`) for [`super::GemmPath::Int8`]:
//! per-32-element-block symmetric max-abs int8 weights (quantized lazily at first use) ×
//! per-32-element-block symmetric max-abs int8 activations (quantized per GEMM), exact
//! `i8 × i8 → i32` block dots, ascending-block IEEE-754 `f64` rescaling:
//!
//! `out[s][o] = (Σ_b (Σ_{t=0..32} qx[s,b,t]·qw[o,b,t]) · (sx[s,b] · sw[o,b])) as f32`
//!
//! Why group-32 instead of whole-row quantization: transformer hidden states (especially
//! SwiGLU `fc2` at `dim_in = 3072`) have channel outliers 10–30× above typical channels.
//! A single scale over 3072 elements crushes normal channels (cosine ~0.97); per-32-element
//! scales isolate outliers to 31 neighbors and push cosine parity to >0.999 while keeping
//! full SIMD throughput and 3.6× weight compression (~127 MB vs 453 MB for 137M params).
//!
//! Kernels, runtime-detected once:
//! - aarch64 ARMv8.6 `smmla` (`i8mm` + `dotprod`, 4×8 tile, 32 MACs/instruction)
//! - aarch64 ARMv8.2 `sdot` (`dotprod`, 4×4 tile, 16 MACs/instruction)
//! - x86-64 AVX-512-VNNI `vpdpbusd` (64 B = 2 blocks/step, 4×4 tile)
//! - x86-64 AVX-VNNI `vpdpbusd` (32 B = 1 block/step, 2×4 tile)
//! - x86-64 AVX2 `pmaddwd` over sign-extended i16 (16 B/step, 2×4 tile)
//! - Portable scalar exact `i32` loop (any OS/ISA).
//!
//! DETERMINISM: every kernel computes the EXACT same `i32` integer for every 32-element
//! block and accumulates blocks `b = 0..blocks_per_row` in identical IEEE-754 `f64` order
//! (no FMA contraction), so outputs are **100% bit-identical across Linux, macOS, Windows,
//! every ISA, and every thread count** (pinned by the cross-kernel unit test).

use rayon::prelude::*;

/// Elements per quantization block (divides 64, 128, 384, 512, 768, 1024, 2304, 3072, 4096).
pub const Q8_BLOCK: usize = 32;

/// A `[rows][cols]` f32 matrix quantized per 32-element block to signed int8.
pub struct QuantizedMatrix {
  /// Padded row-major codes: `rows * blocks_per_row * Q8_BLOCK` bytes (zero-padded tail).
  codes: Vec<i8>,
  /// Per-block scales: `rows * blocks_per_row` entries (`max|block| / 127.0`).
  scales: Vec<f32>,
  /// Per-block code sums: `rows * blocks_per_row` entries (`Σ_{t=0..32} qw[t]`), used by
  /// unsigned×signed x86 VNNI kernels to subtract `128 · Σ qw`.
  sums: Vec<i32>,
  /// Pre-packed contiguous 8-column `smmla` micro-panels (`(rows / 8) * blocks * 256` bytes)
  /// built once at quantization on aarch64 `i8mm` CPUs: eliminates all per-GEMM weight
  /// transposes and collapses 8 strided weight streams into one sequential L1 stream.
  #[cfg(target_arch = "aarch64")]
  packed_i8mm: Vec<i8>,
  /// Pre-packed contiguous `f64` scale pairs for `packed_i8mm` (`(rows / 8) * blocks * 8` f64s).
  #[cfg(target_arch = "aarch64")]
  packed_i8mm_scales: Vec<f64>,
  rows: usize,
  cols: usize,
  blocks_per_row: usize,
}

impl QuantizedMatrix {
  /// Quantize `w` (row-major `rows × cols`) in parallel across rows (exact, order-free).
  pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Result<QuantizedMatrix, String> {
    if rows == 0 || cols == 0 || w.len() != rows * cols {
      return Err("encoder: int8 quantization shape disagrees with the matrix".to_string());
    }
    let blocks_per_row = cols.div_ceil(Q8_BLOCK);
    let stride = blocks_per_row * Q8_BLOCK;
    let mut codes = vec![0i8; rows * stride];
    let mut scales = vec![0.0f32; rows * blocks_per_row];
    let mut sums = vec![0i32; rows * blocks_per_row];
    codes
      .par_chunks_exact_mut(stride)
      .zip(scales.par_chunks_exact_mut(blocks_per_row))
      .zip(sums.par_chunks_exact_mut(blocks_per_row))
      .zip(w.par_chunks_exact(cols))
      .for_each(|(((row_codes, row_scales), row_sums), row)| {
        for b in 0..blocks_per_row {
          let start = b * Q8_BLOCK;
          let end = (start + Q8_BLOCK).min(cols);
          let dst = &mut row_codes[start..start + Q8_BLOCK];
          row_scales[b] = quantize_block(&row[start..end], dst);
          row_sums[b] = dst.iter().map(|&c| c as i32).sum();
        }
      });

    #[cfg(target_arch = "aarch64")]
    let (packed_i8mm, packed_i8mm_scales) = if kernel_present(Int8Isa::NeonI8mm) {
      pack_i8mm_panels(&codes, &scales, rows, blocks_per_row)
    } else {
      (Vec::new(), Vec::new())
    };

    Ok(QuantizedMatrix {
      codes,
      scales,
      sums,
      #[cfg(target_arch = "aarch64")]
      packed_i8mm,
      #[cfg(target_arch = "aarch64")]
      packed_i8mm_scales,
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

  /// Bytes held (codes + scales + sums + any ISA pre-packed panel).
  pub fn bytes(&self) -> usize {
    let base = self.codes.len() + self.scales.len() * 4 + self.sums.len() * 4;
    #[cfg(target_arch = "aarch64")]
    {
      base + self.packed_i8mm.len() + self.packed_i8mm_scales.len() * 8
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
      base
    }
  }
}

#[cfg(target_arch = "aarch64")]
fn pack_i8mm_panels(
  codes: &[i8],
  scales: &[f32],
  rows: usize,
  blocks: usize,
) -> (Vec<i8>, Vec<f64>) {
  let panels = rows / 8;
  if panels == 0 {
    return (Vec::new(), Vec::new());
  }
  let stride = blocks * Q8_BLOCK;
  let panel_code_len = blocks * 256;
  let panel_scale_len = blocks * 8;
  let mut packed = vec![0i8; panels * panel_code_len];
  let mut pscales = vec![0.0f64; panels * panel_scale_len];
  packed
    .par_chunks_exact_mut(panel_code_len)
    .zip(pscales.par_chunks_exact_mut(panel_scale_len))
    .enumerate()
    .for_each(|(p_idx, (dst_c, dst_s))| {
      let base_row = p_idx * 8;
      let mut c_off = 0usize;
      let mut s_off = 0usize;
      for b in 0..blocks {
        let blk_off = b * Q8_BLOCK;
        for half in 0..2 {
          let k = blk_off + half * 16;
          for q in 0..4 {
            let r0 = (base_row + 2 * q) * stride + k;
            let r1 = (base_row + 2 * q + 1) * stride + k;
            // w_lo = [r0[0..8], r1[0..8]]
            dst_c[c_off..c_off + 8].copy_from_slice(&codes[r0..r0 + 8]);
            dst_c[c_off + 8..c_off + 16].copy_from_slice(&codes[r1..r1 + 8]);
            // w_hi = [r0[8..16], r1[8..16]]
            dst_c[c_off + 16..c_off + 24].copy_from_slice(&codes[r0 + 8..r0 + 16]);
            dst_c[c_off + 24..c_off + 32].copy_from_slice(&codes[r1 + 8..r1 + 16]);
            c_off += 32;
          }
        }
        for q in 0..4 {
          dst_s[s_off] = scales[(base_row + 2 * q) * blocks + b] as f64;
          dst_s[s_off + 1] = scales[(base_row + 2 * q + 1) * blocks + b] as f64;
          s_off += 2;
        }
      }
    });
  (packed, pscales)
}

/// One layer's five projections in group-32 int8 — built lazily at first `Int8` embed.
pub struct Int8Layer {
  pub wqkv: QuantizedMatrix,
  pub out_proj: QuantizedMatrix,
  pub fc11: QuantizedMatrix,
  pub fc12: QuantizedMatrix,
  pub fc2: QuantizedMatrix,
}

impl Int8Layer {
  pub fn bytes(&self) -> usize {
    self.wqkv.bytes()
      + self.out_proj.bytes()
      + self.fc11.bytes()
      + self.fc12.bytes()
      + self.fc2.bytes()
  }
}

/// Symmetric per-block int8 quantization over `src.len() <= Q8_BLOCK` values into a
/// 32-byte `dst` block (zero-padded beyond `src.len()`).
#[inline]
fn quantize_block(src: &[f32], dst: &mut [i8]) -> f32 {
  debug_assert!(src.len() <= Q8_BLOCK && dst.len() == Q8_BLOCK);
  let peak = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
  if peak == 0.0 || !peak.is_finite() {
    dst.fill(0);
    return 0.0;
  }
  let scale = peak / 127.0;
  let inv = 1.0 / scale;
  for (code, &value) in dst[..src.len()].iter_mut().zip(src) {
    *code = (value * inv).round().clamp(-127.0, 127.0) as i8;
  }
  dst[src.len()..].fill(0);
  scale
}

/// The int8 dot kernel this CPU runs — detected once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Int8Isa {
  /// aarch64 `smmla` (ARMv8.6 i8mm: 2×8 × 8×2 matrix multiply; Apple M2+ / Graviton3+).
  NeonI8mm,
  /// aarch64 `sdot` (ARMv8.2 dotprod; every Apple silicon core & modern ARM64).
  NeonDotprod,
  /// `vpdpbusd` on 512-bit lanes (2 group-32 blocks per instruction).
  Avx512Vnni,
  /// `vpdpbusd` on 256-bit lanes (1 group-32 block per instruction).
  AvxVnni,
  /// `pmaddwd` over sign-extended i16 on 256-bit lanes (16 B/step).
  Avx2Madd,
  /// Scalar exact `i32` loop — any ISA/OS.
  Portable,
}

impl Int8Isa {
  /// The provenance label a sidecar or cache built under this kernel records.
  pub fn label(self) -> &'static str {
    match self {
      Int8Isa::NeonI8mm => "int8-q32-neon-smmla",
      Int8Isa::NeonDotprod => "int8-q32-neon-sdot",
      Int8Isa::Avx512Vnni => "int8-q32-avx512-vnni",
      Int8Isa::AvxVnni => "int8-q32-avx-vnni",
      Int8Isa::Avx2Madd => "int8-q32-avx2-madd",
      Int8Isa::Portable => "int8-q32-portable",
    }
  }
}

/// The best int8 kernel this CPU offers — a process constant.
pub fn detect() -> Int8Isa {
  static ISA: std::sync::OnceLock<Int8Isa> = std::sync::OnceLock::new();
  *ISA.get_or_init(|| {
    #[cfg(target_arch = "aarch64")]
    {
      if std::arch::is_aarch64_feature_detected!("i8mm")
        && std::arch::is_aarch64_feature_detected!("dotprod")
      {
        return Int8Isa::NeonI8mm;
      }
      if std::arch::is_aarch64_feature_detected!("dotprod") {
        return Int8Isa::NeonDotprod;
      }
    }
    #[cfg(target_arch = "x86_64")]
    {
      if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
      {
        return Int8Isa::Avx512Vnni;
      }
      if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni") {
        return Int8Isa::AvxVnni;
      }
      if is_x86_feature_detected!("avx2") {
        return Int8Isa::Avx2Madd;
      }
    }
    Int8Isa::Portable
  })
}

/// `(x_codes, x_scales, w_codes, w_scales, w_sums, blocks_per_row, out, ldc)`:
/// computes `MR × NR` exact group-32 rescaled `f32` outputs directly into `out`.
type TileFn =
  unsafe fn(&[i8], &[f32], &[i8], &[f32], &[i32], usize, &mut [f32], usize);

struct Tiles {
  mr: usize,
  nr: usize,
  full: TileFn,
  row_tail: TileFn,
  col_tail: TileFn,
  corner: TileFn,
}

const PORTABLE_TILES: Tiles = Tiles {
  mr: 1,
  nr: 1,
  full: tile_portable,
  row_tail: tile_portable,
  col_tail: tile_portable,
  corner: tile_portable,
};

#[cfg(target_arch = "aarch64")]
const NEON_I8MM_TILES: Tiles = Tiles {
  mr: 4,
  nr: 8,
  full: neon::tile_i8mm::<2, 4>,
  row_tail: neon::tile::<1, 8>,
  col_tail: neon::tile::<4, 1>,
  corner: neon::tile::<1, 1>,
};

#[cfg(target_arch = "aarch64")]
const NEON_TILES: Tiles = Tiles {
  mr: 4,
  nr: 4,
  full: neon::tile::<4, 4>,
  row_tail: neon::tile::<1, 4>,
  col_tail: neon::tile::<4, 1>,
  corner: neon::tile::<1, 1>,
};

#[cfg(target_arch = "x86_64")]
const AVX512_VNNI_TILES: Tiles = Tiles {
  mr: 4,
  nr: 4,
  full: x86::tile_avx512_vnni::<4, 4>,
  row_tail: x86::tile_avx512_vnni::<1, 4>,
  col_tail: x86::tile_avx512_vnni::<4, 1>,
  corner: x86::tile_avx512_vnni::<1, 1>,
};

#[cfg(target_arch = "x86_64")]
const AVX_VNNI_TILES: Tiles = Tiles {
  mr: 2,
  nr: 4,
  full: x86::tile_avx_vnni::<2, 4>,
  row_tail: x86::tile_avx_vnni::<1, 4>,
  col_tail: x86::tile_avx_vnni::<2, 1>,
  corner: x86::tile_avx_vnni::<1, 1>,
};

#[cfg(target_arch = "x86_64")]
const AVX2_MADD_TILES: Tiles = Tiles {
  mr: 2,
  nr: 4,
  full: x86::tile_avx2_madd::<2, 4>,
  row_tail: x86::tile_avx2_madd::<1, 4>,
  col_tail: x86::tile_avx2_madd::<2, 1>,
  corner: x86::tile_avx2_madd::<1, 1>,
};

fn tiles_for(isa: Int8Isa) -> &'static Tiles {
  match isa {
    #[cfg(target_arch = "aarch64")]
    Int8Isa::NeonI8mm => &NEON_I8MM_TILES,
    #[cfg(target_arch = "aarch64")]
    Int8Isa::NeonDotprod => &NEON_TILES,
    #[cfg(target_arch = "x86_64")]
    Int8Isa::Avx512Vnni => &AVX512_VNNI_TILES,
    #[cfg(target_arch = "x86_64")]
    Int8Isa::AvxVnni => &AVX_VNNI_TILES,
    #[cfg(target_arch = "x86_64")]
    Int8Isa::Avx2Madd => &AVX2_MADD_TILES,
    _ => &PORTABLE_TILES,
  }
}

/// How many w rows one L2 panel holds (half the L2 in whole `nr` tiles).
fn panel_rows(stride: usize, nr: usize) -> usize {
  let tiles = super::cache::l2_cache_bytes()
    .map_or(1, |l2| (l2 / 2) / (stride * nr).max(1))
    .max(1);
  tiles * nr
}

/// `out[rows × w.rows] = X[rows × w.cols] · Wᵀ` under the detected kernel;
/// `x` is quantized per 32-element block here.
pub fn gemm_i8(x: &[f32], w: &QuantizedMatrix, out: &mut [f32]) -> Result<(), String> {
  gemm_i8_under(detect(), x, w, out)
}

/// [`gemm_i8`] under an explicit kernel — the cross-kernel oracle's seam.
pub fn gemm_i8_under(
  isa: Int8Isa,
  x: &[f32],
  w: &QuantizedMatrix,
  out: &mut [f32],
) -> Result<(), String> {
  let (dim_in, rows_out, blocks) = (w.cols, w.rows, w.blocks_per_row);
  let stride = blocks * Q8_BLOCK;
  let rows = out.len() / rows_out;
  if out.len() != rows * rows_out || x.len() < rows * dim_in {
    return Err("encoder: int8 GEMM operand shapes disagree".to_string());
  }
  if isa != Int8Isa::Portable && isa != detect() && !kernel_present(isa) {
    return Err(format!("encoder: int8 kernel {} is not present on this CPU", isa.label()));
  }
  if rows == 0 {
    return Ok(());
  }
  // Activations: group-32 codes + scales (serial in L1 for small query batches to avoid
  // Rayon barrier overhead; parallel for large doc/rerank batches).
  let mut xq = vec![0i8; rows * stride];
  let mut xs = vec![0.0f32; rows * blocks];
  if rows <= 32 {
    for ((row_codes, row_scales), row) in xq
      .chunks_exact_mut(stride)
      .zip(xs.chunks_exact_mut(blocks))
      .zip(x[..rows * dim_in].chunks_exact(dim_in))
    {
      for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks) {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(dim_in);
        *scale_slot = quantize_block(&row[start..end], &mut row_codes[start..start + Q8_BLOCK]);
      }
    }
  } else {
    xq.par_chunks_exact_mut(stride)
      .zip(xs.par_chunks_exact_mut(blocks))
      .zip(x[..rows * dim_in].par_chunks_exact(dim_in))
      .for_each(|((row_codes, row_scales), row)| {
        for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks) {
          let start = b * Q8_BLOCK;
          let end = (start + Q8_BLOCK).min(dim_in);
          *scale_slot = quantize_block(&row[start..end], &mut row_codes[start..start + Q8_BLOCK]);
        }
      });
  }

  let tiles = tiles_for(isa);
  let max_threads = super::forward::throughput_shards().max(1);
  let panel = panel_rows(stride, tiles.nr);
  // Wave B2: 2D sharding strategy!
  // For small-M query/mini-batches (`rows < max_threads * mr`), sharding along M starves
  // full `mr=4` SMMLA tiles AND forces every core to re-read the entire 113 MB weight matrix
  // redundantly. Sharding along output columns N (aligned to multiples of `nr`) reads every
  // weight byte ONCE across all cores while running full `mr×nr` SMMLA tiles on every core!
  if rows < max_threads.saturating_mul(tiles.mr) && rows_out >= tiles.nr.saturating_mul(2) {
    let n_tiles = rows_out.div_ceil(tiles.nr);
    let n_shards = max_threads.min(n_tiles).max(1);
    let cols_per_shard = n_tiles.div_ceil(n_shards) * tiles.nr;
    let col_bands: Vec<(usize, usize)> = (0..rows_out)
      .step_by(cols_per_shard)
      .map(|c0| (c0, (c0 + cols_per_shard).min(rows_out)))
      .collect();
    let band_outs: Vec<(usize, usize, Vec<f32>)> = col_bands
      .into_par_iter()
      .map(|(col_start, col_end)| {
        let band_cols = col_end - col_start;
        let mut band = vec![0.0f32; rows * band_cols];
        shard_driver_cols(
          isa,
          tiles,
          &xq,
          &xs,
          w,
          blocks,
          col_start,
          col_end,
          panel,
          &mut band,
        );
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
        let x_codes = &xq[first * stride..(first + count) * stride];
        let x_scales = &xs[first * blocks..(first + count) * blocks];
        shard_driver_cols(
          isa,
          tiles,
          x_codes,
          x_scales,
          w,
          blocks,
          0,
          rows_out,
          panel,
          out_shard,
        );
      });
  }
  Ok(())
}

/// Whether `isa`'s instructions exist on this CPU.
fn kernel_present(isa: Int8Isa) -> bool {
  match isa {
    Int8Isa::Portable => true,
    #[cfg(target_arch = "aarch64")]
    Int8Isa::NeonI8mm => {
      std::arch::is_aarch64_feature_detected!("i8mm")
        && std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(target_arch = "aarch64")]
    Int8Isa::NeonDotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
    #[cfg(target_arch = "x86_64")]
    Int8Isa::Avx512Vnni => {
      is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(target_arch = "x86_64")]
    Int8Isa::AvxVnni => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni"),
    #[cfg(target_arch = "x86_64")]
    Int8Isa::Avx2Madd => is_x86_feature_detected!("avx2"),
    #[allow(unreachable_patterns)]
    _ => false,
  }
}

/// Every kernel this CPU can run — the cross-kernel oracle iterates it.
pub fn present_kernels() -> Vec<Int8Isa> {
  [
    Int8Isa::NeonI8mm,
    Int8Isa::NeonDotprod,
    Int8Isa::Avx512Vnni,
    Int8Isa::AvxVnni,
    Int8Isa::Avx2Madd,
    Int8Isa::Portable,
  ]
  .into_iter()
  .filter(|&isa| kernel_present(isa))
  .collect()
}

/// One shard over output column range `col_start..col_end` (w panels outermost, x tiles
/// within, w tiles innermost), writing directly into `out` (`[rows × band_cols]`, row
/// stride `band_cols = col_end - col_start`).
#[allow(clippy::too_many_arguments)]
fn shard_driver_cols(
  isa: Int8Isa,
  tiles: &Tiles,
  x_codes: &[i8],
  x_scales: &[f32],
  w: &QuantizedMatrix,
  blocks: usize,
  col_start: usize,
  col_end: usize,
  panel: usize,
  out: &mut [f32],
) {
  let _ = isa;
  let w_codes = &w.codes;
  let w_scales = &w.scales;
  let w_sums = &w.sums;
  let band_cols = col_end - col_start;
  let rows = out.len() / band_cols;
  let stride = blocks * Q8_BLOCK;
  let (mr, nr) = (tiles.mr, tiles.nr);
  let mut col0 = col_start;
  while col0 < col_end {
    let cols = panel.min(col_end - col0);
    let mut row0 = 0usize;
    while row0 < rows {
      let tile_rows = mr.min(rows - row0);
      let x_c = &x_codes[row0 * stride..(row0 + tile_rows) * stride];
      let x_s = &x_scales[row0 * blocks..(row0 + tile_rows) * blocks];
      let out_tile = &mut out[row0 * band_cols..(row0 + tile_rows) * band_cols];
      let mut col = col0;
      while col < col0 + cols {
        let local_col = col - col_start;
        let tile_cols = nr.min(col0 + cols - col);
        #[cfg(target_arch = "aarch64")]
        if isa == Int8Isa::NeonI8mm
          && tile_rows == 4
          && tile_cols == 8
          && col.is_multiple_of(8)
          && !w.packed_i8mm.is_empty()
        {
          let p_idx = col / 8;
          let p_codes = &w.packed_i8mm[p_idx * blocks * 256..(p_idx + 1) * blocks * 256];
          let p_scales = &w.packed_i8mm_scales[p_idx * blocks * 8..(p_idx + 1) * blocks * 8];
          // SAFETY: `i8mm` verified by caller; `p_codes` / `p_scales` match exact 4×8 panel.
          unsafe {
            neon::tile_i8mm_packed_4x8(
              x_c,
              x_s,
              p_codes,
              p_scales,
              blocks,
              &mut out_tile[local_col..],
              band_cols,
            );
          }
          col += tile_cols;
          continue;
        }
        let w_c = &w_codes[col * stride..(col + tile_cols) * stride];
        let w_s = &w_scales[col * blocks..(col + tile_cols) * blocks];
        let w_m = &w_sums[col * blocks..(col + tile_cols) * blocks];
        let kernel = match (tile_rows == mr, tile_cols == nr) {
          (true, true) => Some(tiles.full),
          (false, true) if tile_rows == 1 => Some(tiles.row_tail),
          (true, false) if tile_cols == 1 => Some(tiles.col_tail),
          (false, false) if tile_rows == 1 && tile_cols == 1 => Some(tiles.corner),
          _ => None,
        };
        match kernel {
          Some(kernel) => unsafe {
            kernel(x_c, x_s, w_c, w_s, w_m, blocks, &mut out_tile[local_col..], band_cols)
          },
          None => {
            for i in 0..tile_rows {
              let xc_row = &x_c[i * stride..(i + 1) * stride];
              let xs_row = &x_s[i * blocks..(i + 1) * blocks];
              let out_row =
                &mut out_tile[i * band_cols + local_col..i * band_cols + local_col + tile_cols];
              if tile_cols == nr {
                unsafe {
                  (tiles.row_tail)(xc_row, xs_row, w_c, w_s, w_m, blocks, out_row, band_cols)
                }
              } else {
                for j in 0..tile_cols {
                  let wc_row = &w_c[j * stride..(j + 1) * stride];
                  let ws_row = &w_s[j * blocks..(j + 1) * blocks];
                  let wm_row = &w_m[j * blocks..(j + 1) * blocks];
                  unsafe {
                    (tiles.corner)(
                      xc_row,
                      xs_row,
                      wc_row,
                      ws_row,
                      wm_row,
                      blocks,
                      &mut out_row[j..],
                      band_cols,
                    )
                  }
                }
              }
            }
          }
        }
        col += tile_cols;
      }
      row0 += tile_rows;
    }
    col0 += cols;
  }
}

/// Portable exact group-32 kernel: 1 row × 1 col, exact `i32` block dots + ascending `f64` rescale.
#[allow(clippy::too_many_arguments)]
unsafe fn tile_portable(
  x_codes: &[i8],
  x_scales: &[f32],
  w_codes: &[i8],
  w_scales: &[f32],
  _w_sums: &[i32],
  blocks: usize,
  out: &mut [f32],
  _ldc: usize,
) {
  let mut total = 0.0f64;
  for b in 0..blocks {
    let off = b * Q8_BLOCK;
    let xb = &x_codes[off..off + Q8_BLOCK];
    let wb = &w_codes[off..off + Q8_BLOCK];
    let mut dot = 0i32;
    for t in 0..Q8_BLOCK {
      dot += xb[t] as i32 * wb[t] as i32;
    }
    let scale = x_scales[b] as f64 * w_scales[b] as f64;
    total += dot as f64 * scale;
  }
  out[0] = total as f32;
}

#[cfg(target_arch = "aarch64")]
mod neon {
  use std::arch::aarch64::*;

  use super::Q8_BLOCK;

  /// NEON `sdot` group-32 micro-tile: `MR × NR` outputs, two 16-byte `sdot`s per block.
  #[allow(clippy::too_many_arguments)]
  #[target_feature(enable = "neon,dotprod")]
  pub(super) unsafe fn tile<const MR: usize, const NR: usize>(
    x_codes: &[i8],
    x_scales: &[f32],
    w_codes: &[i8],
    w_scales: &[f32],
    _w_sums: &[i32],
    blocks: usize,
    out: &mut [f32],
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    debug_assert!(x_codes.len() >= MR * stride && w_codes.len() >= NR * stride);
    debug_assert!(x_scales.len() >= MR * blocks && w_scales.len() >= NR * blocks);
    debug_assert!(out.len() >= (MR - 1) * ldc + NR);

    let mut acc_f = [[0.0f64; NR]; MR];
    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let mut blk = [[vdupq_n_s32(0); NR]; MR];
      for half in 0..2 {
        let k = off + half * 16;
        // SAFETY: k + 16 <= stride and row offsets are within bounds.
        let xv: [int8x16_t; MR] =
          std::array::from_fn(|i| unsafe { vld1q_s8(x_codes.as_ptr().add(i * stride + k)) });
        let wv: [int8x16_t; NR] =
          std::array::from_fn(|j| unsafe { vld1q_s8(w_codes.as_ptr().add(j * stride + k)) });
        for (row_acc, xv) in blk.iter_mut().zip(&xv) {
          for (slot, wv) in row_acc.iter_mut().zip(&wv) {
            // SAFETY: `dotprod` verified by caller; register-only `sdot`.
            unsafe {
              std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) *slot,
                a = in(vreg) *xv,
                b = in(vreg) *wv,
                options(pure, nomem, nostack)
              );
            }
          }
        }
      }
      for i in 0..MR {
        let sx = x_scales[i * blocks + b] as f64;
        for j in 0..NR {
          let dot = vaddvq_s32(blk[i][j]);
          let scale = sx * w_scales[j * blocks + b] as f64;
          acc_f[i][j] += dot as f64 * scale;
        }
      }
    }
    for (i, row) in acc_f.iter().enumerate() {
      for (j, &val) in row.iter().enumerate() {
        out[i * ldc + j] = val as f32;
      }
    }
  }

  /// ARMv8.6 `smmla` group-32 micro-tile: `(2*MR2) × (2*NR2)` outputs.
  /// Each 32-element block takes 2×16B loads per row + 4 `smmla` ops per 2×2 output
  /// block (= 128 MACs per accumulator), then exact ascending-block IEEE-754 `f64` rescale.
  #[allow(clippy::too_many_arguments)]
  #[target_feature(enable = "neon,dotprod,i8mm")]
  pub(super) unsafe fn tile_i8mm<const MR2: usize, const NR2: usize>(
    x_codes: &[i8],
    x_scales: &[f32],
    w_codes: &[i8],
    w_scales: &[f32],
    _w_sums: &[i32],
    blocks: usize,
    out: &mut [f32],
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    let mr = 2 * MR2;
    let nr = 2 * NR2;
    debug_assert!(x_codes.len() >= mr * stride && w_codes.len() >= nr * stride);
    debug_assert!(x_scales.len() >= mr * blocks && w_scales.len() >= nr * blocks);
    debug_assert!(out.len() >= (mr - 1) * ldc + nr);

    // Two `float64x2_t` accumulators per 2×2 block (`lo = [r0c0, r0c1]`, `hi = [r1c0, r1c1]`):
    // stays entirely in NEON registers (zero stack spill), using exact non-fused IEEE-754
    // `vmulq_f64` + `vaddq_f64` so every bit matches the portable f64 reference.
    let mut acc_lo = [[vdupq_n_f64(0.0); NR2]; MR2];
    let mut acc_hi = [[vdupq_n_f64(0.0); NR2]; MR2];
    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let mut blk = [[vdupq_n_s32(0); NR2]; MR2];
      for half in 0..2 {
        let k = off + half * 16;
        let mut x_lo = [vdupq_n_s8(0); MR2];
        let mut x_hi = [vdupq_n_s8(0); MR2];
        for p in 0..MR2 {
          // SAFETY: k + 16 <= stride and (2*p + 1) < mr.
          let (r0, r1) = unsafe {
            (
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p) * stride + k))),
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p + 1) * stride + k))),
            )
          };
          x_lo[p] = vreinterpretq_s8_s64(vzip1q_s64(r0, r1));
          x_hi[p] = vreinterpretq_s8_s64(vzip2q_s64(r0, r1));
        }
        let mut w_lo = [vdupq_n_s8(0); NR2];
        let mut w_hi = [vdupq_n_s8(0); NR2];
        for q in 0..NR2 {
          // SAFETY: k + 16 <= stride and (2*q + 1) < nr.
          let (c0, c1) = unsafe {
            (
              vreinterpretq_s64_s8(vld1q_s8(w_codes.as_ptr().add((2 * q) * stride + k))),
              vreinterpretq_s64_s8(vld1q_s8(w_codes.as_ptr().add((2 * q + 1) * stride + k))),
            )
          };
          w_lo[q] = vreinterpretq_s8_s64(vzip1q_s64(c0, c1));
          w_hi[q] = vreinterpretq_s8_s64(vzip2q_s64(c0, c1));
        }
        for p in 0..MR2 {
          for q in 0..NR2 {
            // SAFETY: `i8mm` verified by caller; register-only `smmla`.
            unsafe {
              std::arch::asm!(
                "smmla {acc:v}.4s, {a0:v}.16b, {b0:v}.16b",
                "smmla {acc:v}.4s, {a1:v}.16b, {b1:v}.16b",
                acc = inout(vreg) blk[p][q],
                a0 = in(vreg) x_lo[p],
                b0 = in(vreg) w_lo[q],
                a1 = in(vreg) x_hi[p],
                b1 = in(vreg) w_hi[q],
                options(pure, nomem, nostack)
              );
            }
          }
        }
      }
      let sw_pairs: [float64x2_t; NR2] = std::array::from_fn(|q| {
        let s = [
          w_scales[(2 * q) * blocks + b] as f64,
          w_scales[(2 * q + 1) * blocks + b] as f64,
        ];
        // SAFETY: `s` has 2 f64 elements.
        unsafe { vld1q_f64(s.as_ptr()) }
      });
      for p in 0..MR2 {
        let sx0 = vdupq_n_f64(x_scales[(2 * p) * blocks + b] as f64);
        let sx1 = vdupq_n_f64(x_scales[(2 * p + 1) * blocks + b] as f64);
        for q in 0..NR2 {
          let d_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk[p][q])));
          let d_hi = vcvtq_f64_s64(vmovl_high_s32(blk[p][q]));
          let scale0 = vmulq_f64(sx0, sw_pairs[q]);
          let scale1 = vmulq_f64(sx1, sw_pairs[q]);
          acc_lo[p][q] = vaddq_f64(acc_lo[p][q], vmulq_f64(d_lo, scale0));
          acc_hi[p][q] = vaddq_f64(acc_hi[p][q], vmulq_f64(d_hi, scale1));
        }
      }
    }
    for p in 0..MR2 {
      let r0 = 2 * p;
      let r1 = r0 + 1;
      for q in 0..NR2 {
        let c0 = 2 * q;
        let c1 = c0 + 1;
        let mut lo = [0.0f64; 2];
        let mut hi = [0.0f64; 2];
        // SAFETY: `lo`/`hi` hold 2 f64 slots.
        unsafe {
          vst1q_f64(lo.as_mut_ptr(), acc_lo[p][q]);
          vst1q_f64(hi.as_mut_ptr(), acc_hi[p][q]);
        }
        out[r0 * ldc + c0] = lo[0] as f32;
        out[r0 * ldc + c1] = lo[1] as f32;
        out[r1 * ldc + c0] = hi[0] as f32;
        out[r1 * ldc + c1] = hi[1] as f32;
      }
    }
  }

  /// Pre-packed 4×8 `smmla` kernel: reads weights from ONE contiguous sequential
  /// L1-friendly stream with ZERO weight transposes (`vzip`) and pre-packed `f64`
  /// scale pairs (`vld1q_f64`), computing bit-identical results to [`tile_i8mm`].
  #[allow(clippy::needless_range_loop)]
  #[target_feature(enable = "neon,dotprod,i8mm")]
  pub(super) unsafe fn tile_i8mm_packed_4x8(
    x_codes: &[i8],
    x_scales: &[f32],
    w_packed: &[i8],
    w_scales_f64: &[f64],
    blocks: usize,
    out: &mut [f32],
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    debug_assert!(x_codes.len() >= 4 * stride && x_scales.len() >= 4 * blocks);
    debug_assert!(w_packed.len() >= blocks * 256 && w_scales_f64.len() >= blocks * 8);
    debug_assert!(out.len() >= 3 * ldc + 8);

    let mut acc_lo = [[vdupq_n_f64(0.0); 4]; 2];
    let mut acc_hi = [[vdupq_n_f64(0.0); 4]; 2];
    let mut w_ptr = w_packed.as_ptr();
    let mut ws_ptr = w_scales_f64.as_ptr();

    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let mut blk = [[vdupq_n_s32(0); 4]; 2];
      for half in 0..2 {
        let k = off + half * 16;
        let mut x_lo = [vdupq_n_s8(0); 2];
        let mut x_hi = [vdupq_n_s8(0); 2];
        for p in 0..2 {
          // SAFETY: k + 16 <= stride and (2*p + 1) < 4.
          let (r0, r1) = unsafe {
            (
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p) * stride + k))),
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p + 1) * stride + k))),
            )
          };
          x_lo[p] = vreinterpretq_s8_s64(vzip1q_s64(r0, r1));
          x_hi[p] = vreinterpretq_s8_s64(vzip2q_s64(r0, r1));
        }
        // Sequential contiguous loads from pre-packed panel: 8 × 16B = 128B per half.
        for q in 0..4 {
          // SAFETY: `w_ptr` advances 32B × 4 × 2 × blocks = blocks * 256B == w_packed.len().
          let (w_lo, w_hi) = unsafe {
            let lo = vld1q_s8(w_ptr);
            let hi = vld1q_s8(w_ptr.add(16));
            w_ptr = w_ptr.add(32);
            (lo, hi)
          };
          for p in 0..2 {
            // SAFETY: `i8mm` verified by caller; register-only `smmla`.
            unsafe {
              std::arch::asm!(
                "smmla {acc:v}.4s, {a0:v}.16b, {b0:v}.16b",
                "smmla {acc:v}.4s, {a1:v}.16b, {b1:v}.16b",
                acc = inout(vreg) blk[p][q],
                a0 = in(vreg) x_lo[p],
                b0 = in(vreg) w_lo,
                a1 = in(vreg) x_hi[p],
                b1 = in(vreg) w_hi,
                options(pure, nomem, nostack)
              );
            }
          }
        }
      }
      let sw_pairs: [float64x2_t; 4] = std::array::from_fn(|q| {
        // SAFETY: `ws_ptr` holds 8 f64s per block (4 pairs).
        unsafe { vld1q_f64(ws_ptr.add(q * 2)) }
      });
      // SAFETY: advances 8 f64s per block across `blocks`.
      ws_ptr = unsafe { ws_ptr.add(8) };

      for p in 0..2 {
        let sx0 = vdupq_n_f64(x_scales[(2 * p) * blocks + b] as f64);
        let sx1 = vdupq_n_f64(x_scales[(2 * p + 1) * blocks + b] as f64);
        for q in 0..4 {
          let d_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk[p][q])));
          let d_hi = vcvtq_f64_s64(vmovl_high_s32(blk[p][q]));
          let scale0 = vmulq_f64(sx0, sw_pairs[q]);
          let scale1 = vmulq_f64(sx1, sw_pairs[q]);
          acc_lo[p][q] = vaddq_f64(acc_lo[p][q], vmulq_f64(d_lo, scale0));
          acc_hi[p][q] = vaddq_f64(acc_hi[p][q], vmulq_f64(d_hi, scale1));
        }
      }
    }
    for p in 0..2 {
      let r0 = 2 * p;
      let r1 = r0 + 1;
      for q in 0..4 {
        let c0 = 2 * q;
        let c1 = c0 + 1;
        let mut lo = [0.0f64; 2];
        let mut hi = [0.0f64; 2];
        unsafe {
          vst1q_f64(lo.as_mut_ptr(), acc_lo[p][q]);
          vst1q_f64(hi.as_mut_ptr(), acc_hi[p][q]);
        }
        out[r0 * ldc + c0] = lo[0] as f32;
        out[r0 * ldc + c1] = lo[1] as f32;
        out[r1 * ldc + c0] = hi[0] as f32;
        out[r1 * ldc + c1] = hi[1] as f32;
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
  use std::arch::x86_64::*;

  use super::Q8_BLOCK;

  /// Exact sum of eight i32 lanes.
  #[inline]
  #[target_feature(enable = "avx2")]
  fn hsum_epi32_256(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b00_00_00_01>(s));
    _mm_cvtsi128_si32(s)
  }

  /// AVX-512-VNNI `vpdpbusd` group-32 micro-tile: processes TWO group-32 blocks (64 bytes)
  /// per 512-bit instruction, reducing low/high 256-bit halves separately in exact ascending
  /// block order.
  #[allow(clippy::incompatible_msrv, clippy::too_many_arguments)]
  #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
  pub(super) unsafe fn tile_avx512_vnni<const MR: usize, const NR: usize>(
    x_codes: &[i8],
    x_scales: &[f32],
    w_codes: &[i8],
    w_scales: &[f32],
    w_sums: &[i32],
    blocks: usize,
    out: &mut [f32],
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    let flip = _mm512_set1_epi8(-128);
    let zero = _mm512_setzero_si512();
    let mut acc_f = [[0.0f64; NR]; MR];
    let mut b = 0usize;
    while b + 2 <= blocks {
      let off = b * Q8_BLOCK;
      let xv: [__m512i; MR] = std::array::from_fn(|i| unsafe {
        _mm512_xor_si512(_mm512_loadu_si512(x_codes.as_ptr().add(i * stride + off).cast()), flip)
      });
      let wv: [__m512i; NR] = std::array::from_fn(|j| unsafe {
        _mm512_loadu_si512(w_codes.as_ptr().add(j * stride + off).cast())
      });
      for i in 0..MR {
        let sx0 = x_scales[i * blocks + b] as f64;
        let sx1 = x_scales[i * blocks + b + 1] as f64;
        for j in 0..NR {
          let prod = _mm512_dpbusd_epi32(zero, xv[i], wv[j]);
          let d0 = hsum_epi32_256(_mm512_castsi512_si256(prod)) - 128 * w_sums[j * blocks + b];
          let d1 = hsum_epi32_256(_mm512_extracti64x4_epi64::<1>(prod))
            - 128 * w_sums[j * blocks + b + 1];
          acc_f[i][j] += d0 as f64 * (sx0 * w_scales[j * blocks + b] as f64);
          acc_f[i][j] += d1 as f64 * (sx1 * w_scales[j * blocks + b + 1] as f64);
        }
      }
      b += 2;
    }
    if b < blocks {
      let off = b * Q8_BLOCK;
      let flip256 = _mm256_set1_epi8(-128);
      let xv: [__m512i; MR] = std::array::from_fn(|i| unsafe {
        let v256 = _mm256_xor_si256(
          _mm256_loadu_si256(x_codes.as_ptr().add(i * stride + off).cast()),
          flip256,
        );
        _mm512_castsi256_si512(v256)
      });
      let wv: [__m512i; NR] = std::array::from_fn(|j| unsafe {
        _mm512_castsi256_si512(_mm256_loadu_si256(w_codes.as_ptr().add(j * stride + off).cast()))
      });
      for i in 0..MR {
        let sx0 = x_scales[i * blocks + b] as f64;
        for j in 0..NR {
          let prod = _mm512_dpbusd_epi32(zero, xv[i], wv[j]);
          let d0 = hsum_epi32_256(_mm512_castsi512_si256(prod)) - 128 * w_sums[j * blocks + b];
          acc_f[i][j] += d0 as f64 * (sx0 * w_scales[j * blocks + b] as f64);
        }
      }
    }
    for (i, row) in acc_f.iter().enumerate() {
      for (j, &val) in row.iter().enumerate() {
        out[i * ldc + j] = val as f32;
      }
    }
  }

  /// AVX-VNNI `vpdpbusd` on 256-bit lanes: exactly one group-32 block per instruction.
  #[allow(clippy::incompatible_msrv, clippy::too_many_arguments)]
  #[target_feature(enable = "avx2,avxvnni")]
  pub(super) unsafe fn tile_avx_vnni<const MR: usize, const NR: usize>(
    x_codes: &[i8],
    x_scales: &[f32],
    w_codes: &[i8],
    w_scales: &[f32],
    w_sums: &[i32],
    blocks: usize,
    out: &mut [f32],
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    let flip = _mm256_set1_epi8(-128);
    let zero = _mm256_setzero_si256();
    let mut acc_f = [[0.0f64; NR]; MR];
    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let xv: [__m256i; MR] = std::array::from_fn(|i| unsafe {
        _mm256_xor_si256(_mm256_loadu_si256(x_codes.as_ptr().add(i * stride + off).cast()), flip)
      });
      let wv: [__m256i; NR] = std::array::from_fn(|j| unsafe {
        _mm256_loadu_si256(w_codes.as_ptr().add(j * stride + off).cast())
      });
      for i in 0..MR {
        let sx = x_scales[i * blocks + b] as f64;
        for j in 0..NR {
          let prod = _mm256_dpbusd_avx_epi32(zero, xv[i], wv[j]);
          let dot = hsum_epi32_256(prod) - 128 * w_sums[j * blocks + b];
          acc_f[i][j] += dot as f64 * (sx * w_scales[j * blocks + b] as f64);
        }
      }
    }
    for (i, row) in acc_f.iter().enumerate() {
      for (j, &val) in row.iter().enumerate() {
        out[i * ldc + j] = val as f32;
      }
    }
  }

  /// AVX2 `pmaddwd` over sign-extended i16 (exact): two 16-byte steps per group-32 block.
  #[allow(clippy::too_many_arguments)]
  #[target_feature(enable = "avx2")]
  pub(super) unsafe fn tile_avx2_madd<const MR: usize, const NR: usize>(
    x_codes: &[i8],
    x_scales: &[f32],
    w_codes: &[i8],
    w_scales: &[f32],
    _w_sums: &[i32],
    blocks: usize,
    out: &mut [f32],
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    let mut acc_f = [[0.0f64; NR]; MR];
    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let mut blk = [[_mm256_setzero_si256(); NR]; MR];
      for half in 0..2 {
        let k = off + half * 16;
        let xv: [__m256i; MR] = std::array::from_fn(|i| unsafe {
          _mm256_cvtepi8_epi16(_mm_loadu_si128(x_codes.as_ptr().add(i * stride + k).cast()))
        });
        let wv: [__m256i; NR] = std::array::from_fn(|j| unsafe {
          _mm256_cvtepi8_epi16(_mm_loadu_si128(w_codes.as_ptr().add(j * stride + k).cast()))
        });
        for (row_acc, xv) in blk.iter_mut().zip(&xv) {
          for (slot, wv) in row_acc.iter_mut().zip(&wv) {
            *slot = _mm256_add_epi32(*slot, _mm256_madd_epi16(*xv, *wv));
          }
        }
      }
      for i in 0..MR {
        let sx = x_scales[i * blocks + b] as f64;
        for j in 0..NR {
          let dot = hsum_epi32_256(blk[i][j]);
          acc_f[i][j] += dot as f64 * (sx * w_scales[j * blocks + b] as f64);
        }
      }
    }
    for (i, row) in acc_f.iter().enumerate() {
      for (j, &val) in row.iter().enumerate() {
        out[i * ldc + j] = val as f32;
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn fill(seed: &mut u64, out: &mut [f32]) {
    for slot in out {
      *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      *slot = ((*seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
    }
  }

  /// Exact group-32 i64 block dots + ascending IEEE-754 f64 rescale reference.
  fn reference(x: &[f32], w: &QuantizedMatrix) -> Vec<f32> {
    let (dim_in, rows_out, blocks) = (w.cols, w.rows, w.blocks_per_row);
    let stride = blocks * Q8_BLOCK;
    let rows = x.len() / dim_in;
    let mut out = vec![0.0f32; rows * rows_out];
    let mut x_codes = vec![0i8; stride];
    let mut x_scales = vec![0.0f32; blocks];
    for s in 0..rows {
      let row = &x[s * dim_in..(s + 1) * dim_in];
      for (b, xs) in x_scales.iter_mut().enumerate().take(blocks) {
        let start = b * Q8_BLOCK;
        let end = (start + Q8_BLOCK).min(dim_in);
        *xs = quantize_block(&row[start..end], &mut x_codes[start..start + Q8_BLOCK]);
      }
      for o in 0..rows_out {
        let mut total = 0.0f64;
        for (b, &xs) in x_scales.iter().enumerate().take(blocks) {
          let off = b * Q8_BLOCK;
          let xb = &x_codes[off..off + Q8_BLOCK];
          let wb = &w.codes[o * stride + off..o * stride + off + Q8_BLOCK];
          let dot: i64 = xb.iter().zip(wb).map(|(&a, &b)| a as i64 * b as i64).sum();
          let scale = xs as f64 * w.scales[o * blocks + b] as f64;
          total += dot as f64 * scale;
        }
        out[s * rows_out + o] = total as f32;
      }
    }
    out
  }

  fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
  }

  #[test]
  fn every_present_int8_kernel_is_bit_identical_to_the_exact_reference() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let kernels = present_kernels();
    eprintln!("int8 group-32 kernels present: {kernels:?} (default {:?})", detect());
    for &(rows, dim_in, rows_out) in
      &[(8, 64, 8), (7, 64, 9), (9, 37, 6), (1, 5, 1), (13, 768, 30), (3, 3072, 5), (5, 130, 3)]
    {
      let mut x = vec![0.0f32; rows * dim_in];
      let mut wf = vec![0.0f32; rows_out * dim_in];
      fill(&mut seed, &mut x);
      fill(&mut seed, &mut wf);
      let w = QuantizedMatrix::quantize(&wf, rows_out, dim_in).unwrap();
      let want = reference(&x, &w);
      for &isa in &kernels {
        for shards in [0usize, 1, 3, 64] {
          super::super::forward::set_throughput_shards(shards);
          let mut got = vec![0.0f32; rows * rows_out];
          gemm_i8_under(isa, &x, &w, &mut got).unwrap();
          assert_eq!(bits(&got), bits(&want), "{isa:?} {rows}×{dim_in}×{rows_out} shards {shards}");
        }
      }
      super::super::forward::set_throughput_shards(0);
    }
  }

  #[test]
  fn quantization_rejects_bad_shapes_and_handles_zero_rows() {
    assert!(QuantizedMatrix::quantize(&[1.0; 6], 2, 4).is_err());
    assert!(QuantizedMatrix::quantize(&[], 0, 4).is_err());
    let w = QuantizedMatrix::quantize(&[0.0, 0.0, 1.0, -2.0], 2, 2).unwrap();
    assert_eq!(w.scales[0], 0.0);
    assert_eq!(&w.codes[Q8_BLOCK..Q8_BLOCK + 2], &[64, -127]);
    assert_eq!(w.sums, vec![0, -63]);
    let mut out = vec![0.0f32; 2];
    gemm_i8(&[3.0, 4.0], &w, &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    let want = ((95 * 64 - 127 * 127) as f64
      * ((4.0f32 / 127.0) as f64 * (2.0f32 / 127.0) as f64)) as f32;
    assert_eq!(out[1], want);
    let mut short = vec![0.0f32; 3];
    assert!(gemm_i8(&[1.0; 2], &w, &mut short).is_err());
  }
}
