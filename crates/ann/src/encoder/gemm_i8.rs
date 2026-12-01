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

use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use vorpal_mem::PodColumn;

/// Elements per quantization block (divides 64, 128, 384, 512, 768, 1024, 2304, 3072, 4096).
pub const Q8_BLOCK: usize = 32;

/// A `[rows][cols]` f32 matrix quantized per 32-element block to signed int8.
/// Backed by [`PodColumn`]s so production models load zero-copy from a deterministic
/// on-disk pre-packed weight cache (`model.vorpal.q8.<isa>.bin`, <0.3 ms CLI startup)
/// while dropping redundant unpacked `codes`/`scales`/`sums` on `i8mm` CPUs (~2× less RAM!).
pub struct QuantizedMatrix {
  /// Padded row-major codes: `rows * blocks_per_row * Q8_BLOCK` bytes (empty when compact
  /// `i8mm` panel storage covers all rows!).
  codes: PodColumn<i8>,
  /// Per-block scales: `rows * blocks_per_row` entries (empty in compact `i8mm` mode).
  scales: PodColumn<f32>,
  /// Per-block code sums: `rows * blocks_per_row` entries (only needed by x86 VNNI).
  sums: PodColumn<i32>,
  /// Pre-packed contiguous 4-column `smmla` micro-panels (`(rows / 4) * blocks * 128` bytes)
  /// built once at quantization on aarch64 `i8mm` CPUs for zero-spill `6×4` / `4×4` kernels.
  #[cfg(target_arch = "aarch64")]
  packed_i8mm: PodColumn<i8>,
  /// Pre-packed contiguous `f32` scale pairs for `packed_i8mm` (`(rows / 4) * blocks * 4`
  /// f32s — half the memory of `f64`, widened to exact `f64` in registers via `vcvt_f64_f32`).
  #[cfg(target_arch = "aarch64")]
  packed_i8mm_scales: PodColumn<f32>,
  /// Pre-packed 16-column `SME2 SMOPA` panels (`(rows / 16) * blocks * 512` bytes), populated
  /// on SME2 CPUs when non-compact (cross-kernel tests) or when `ArmSme2` is selected.
  #[cfg(vorpal_has_sme2)]
  packed_sme2: PodColumn<i8>,
  /// Per-panel `f32` scales for `packed_sme2` (`(rows / 16) * blocks * 16` f32s).
  #[cfg(vorpal_has_sme2)]
  packed_sme2_scales: PodColumn<f32>,
  rows: usize,
  cols: usize,
  blocks_per_row: usize,
}

impl QuantizedMatrix {
  /// Quantize `w` (row-major `rows × cols`) in parallel across rows (full form retaining
  /// unpacked `codes`/`scales`/`sums` so every ISA kernel can be tested against it).
  pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Result<QuantizedMatrix, String> {
    Self::quantize_inner(w, rows, cols, false)
  }

  /// Production runtime quantization: when the detected kernel is `NeonI8mm` and
  /// `rows % 4 == 0`, drops redundant unpacked `codes`/`scales`/`sums` after building the
  /// sequential `smmla` panels — cutting resident Int8 weight RAM more than 2× (~282 MB →
  /// ~127 MB for 137M). Such a matrix runs only under `NeonI8mm`; other kernels return `Err`.
  pub fn quantize_compact(w: &[f32], rows: usize, cols: usize) -> Result<QuantizedMatrix, String> {
    Self::quantize_inner(w, rows, cols, true)
  }

  fn quantize_inner(
    w: &[f32],
    rows: usize,
    cols: usize,
    compact: bool,
  ) -> Result<QuantizedMatrix, String> {
    let shape_err = || "encoder: int8 quantization shape disagrees with the matrix".to_string();
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(w.len()) {
      return Err(shape_err());
    }
    let blocks_per_row = cols.div_ceil(Q8_BLOCK);
    let stride = blocks_per_row.checked_mul(Q8_BLOCK).ok_or_else(shape_err)?;
    let code_len = rows.checked_mul(stride).ok_or_else(shape_err)?;
    let scale_len = rows.checked_mul(blocks_per_row).ok_or_else(shape_err)?;
    let mut codes = vec![0i8; code_len];
    let mut scales = vec![0.0f32; scale_len];
    let keep_sums = cfg!(target_arch = "x86_64") || !compact;
    let mut sums = if keep_sums {
      vec![0i32; scale_len]
    } else {
      Vec::new()
    };
    if keep_sums {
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
    } else {
      codes
        .par_chunks_exact_mut(stride)
        .zip(scales.par_chunks_exact_mut(blocks_per_row))
        .zip(w.par_chunks_exact(cols))
        .for_each(|((row_codes, row_scales), row)| {
          for (b, slot) in row_scales.iter_mut().enumerate().take(blocks_per_row) {
            let start = b * Q8_BLOCK;
            let end = (start + Q8_BLOCK).min(cols);
            let dst = &mut row_codes[start..start + Q8_BLOCK];
            *slot = quantize_block(&row[start..end], dst);
          }
        });
    }

    #[cfg(target_arch = "aarch64")]
    let (packed_i8mm, packed_i8mm_scales) = if kernel_present(Int8Isa::NeonI8mm) {
      pack_i8mm_panels(&codes, &scales, rows, blocks_per_row)
    } else {
      (Vec::new(), Vec::new())
    };

    #[cfg(vorpal_has_sme2)]
    let (packed_sme2, packed_sme2_scales) = if (!compact || detect() == Int8Isa::ArmSme2)
      && super::gemm_sme2::is_available()
    {
      super::gemm_sme2::pack_b_panels_16(&codes, &scales, rows, blocks_per_row)
    } else {
      (Vec::new(), Vec::new())
    };

    #[cfg(target_arch = "aarch64")]
    if compact
      && detect() == Int8Isa::NeonI8mm
      && rows.is_multiple_of(4)
      && !packed_i8mm.is_empty()
    {
      // Every row `0..rows` is covered by `packed_i8mm` (`tile_i8mm_packed_{6x4,4x4,mx4}`
      // handles all `tile_rows ∈ 1..=6`), the only weights the detected kernel reads.
      codes = Vec::new();
      scales = Vec::new();
      sums = Vec::new();
    }

    Ok(QuantizedMatrix {
      codes: PodColumn::from_vec(codes),
      scales: PodColumn::from_vec(scales),
      sums: PodColumn::from_vec(sums),
      #[cfg(target_arch = "aarch64")]
      packed_i8mm: PodColumn::from_vec(packed_i8mm),
      #[cfg(target_arch = "aarch64")]
      packed_i8mm_scales: PodColumn::from_vec(packed_i8mm_scales),
      #[cfg(vorpal_has_sme2)]
      packed_sme2: PodColumn::from_vec(packed_sme2),
      #[cfg(vorpal_has_sme2)]
      packed_sme2_scales: PodColumn::from_vec(packed_sme2_scales),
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
    let base = base + self.packed_i8mm.len() + self.packed_i8mm_scales.len() * 4;
    #[cfg(vorpal_has_sme2)]
    let base = base + self.packed_sme2.len() + self.packed_sme2_scales.len() * 4;
    base
  }

  /// Whether `isa`'s kernel finds every weight it reads here: the unpacked copy serves every
  /// kernel (VNNI also reads `sums`); a compact matrix serves only `NeonI8mm`'s panels.
  fn serves(&self, isa: Int8Isa) -> bool {
    if !self.codes.is_empty() {
      return !matches!(isa, Int8Isa::Avx512Vnni | Int8Isa::AvxVnni) || !self.sums.is_empty();
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Int8Isa::NeonI8mm {
      return self.rows.is_multiple_of(4) && !self.packed_i8mm.is_empty();
    }
    false
  }

  /// Whether every storage column has the exact length `rows × cols` implies (or is empty
  /// where that form is optional) — the cache loader's check on mapped bytes.
  fn is_well_formed(&self, rows: usize, cols: usize) -> bool {
    let blocks = cols.div_ceil(Q8_BLOCK);
    let empty_or = |len: usize, want: usize| len == 0 || len == want;
    let unpacked = self.codes.len() == rows * blocks * Q8_BLOCK
      && self.scales.len() == rows * blocks
      && empty_or(self.sums.len(), rows * blocks);
    let compact = self.codes.is_empty() && self.scales.is_empty() && self.sums.is_empty();
    let shape = self.rows == rows && self.cols == cols && self.blocks_per_row == blocks;
    #[cfg(target_arch = "aarch64")]
    let shape = shape
      && empty_or(self.packed_i8mm.len(), (rows / 4) * blocks * 128)
      && self.packed_i8mm_scales.len() == self.packed_i8mm.len() / 32;
    #[cfg(vorpal_has_sme2)]
    let shape = shape
      && empty_or(self.packed_sme2.len(), (rows / 16) * blocks * 512)
      && self.packed_sme2_scales.len() == self.packed_sme2.len() / 32;
    shape && (unpacked || compact)
  }
}

#[cfg(target_arch = "aarch64")]
fn pack_i8mm_panels(
  codes: &[i8],
  scales: &[f32],
  rows: usize,
  blocks: usize,
) -> (Vec<i8>, Vec<f32>) {
  let panels = rows / 4;
  if panels == 0 {
    return (Vec::new(), Vec::new());
  }
  let stride = blocks * Q8_BLOCK;
  let panel_code_len = blocks * 128;
  let panel_scale_len = blocks * 4;
  let mut packed = vec![0i8; panels * panel_code_len];
  let mut pscales = vec![0.0f32; panels * panel_scale_len];
  packed
    .par_chunks_exact_mut(panel_code_len)
    .zip(pscales.par_chunks_exact_mut(panel_scale_len))
    .enumerate()
    .for_each(|(p_idx, (dst_c, dst_s))| {
      let base_row = p_idx * 4;
      let mut c_off = 0usize;
      let mut s_off = 0usize;
      for b in 0..blocks {
        let blk_off = b * Q8_BLOCK;
        for half in 0..2 {
          let k = blk_off + half * 16;
          for q in 0..2 {
            let r0 = (base_row + 2 * q) * stride + k;
            let r1 = (base_row + 2 * q + 1) * stride + k;
            dst_c[c_off..c_off + 8].copy_from_slice(&codes[r0..r0 + 8]);
            dst_c[c_off + 8..c_off + 16].copy_from_slice(&codes[r1..r1 + 8]);
            dst_c[c_off + 16..c_off + 24].copy_from_slice(&codes[r0 + 8..r0 + 16]);
            dst_c[c_off + 24..c_off + 32].copy_from_slice(&codes[r1 + 8..r1 + 16]);
            c_off += 32;
          }
        }
        for q in 0..2 {
          dst_s[s_off] = scales[(base_row + 2 * q) * blocks + b];
          dst_s[s_off + 1] = scales[(base_row + 2 * q + 1) * blocks + b];
          s_off += 2;
        }
      }
    });
  (packed, pscales)
}

/// Zero-copy mmap cache magic/version for pre-packed `Int8Layer` weights (`VQ8C` v3: every
/// matrix carries its `packed_i8mm` and `packed_sme2` panels).
const Q8_CACHE_MAGIC: &[u8; 4] = b"VQ8C";
const Q8_CACHE_VERSION: u32 = 3;
/// `u64` fields in each matrix header.
const Q8_MATRIX_HEADER_WORDS: usize = 10;

fn isa_cache_tag(isa: Int8Isa) -> u32 {
  match isa {
    Int8Isa::ArmSme2 => 7,
    Int8Isa::NeonI8mm => 1,
    Int8Isa::NeonDotprod => 2,
    Int8Isa::Avx512Vnni => 3,
    Int8Isa::AvxVnni => 4,
    Int8Isa::Avx2Madd => 5,
    Int8Isa::Portable => 6,
  }
}

/// Canonical filename for the deterministic zero-copy mmap weight cache beside `model.safetensors`.
pub(super) fn int8_cache_filename() -> String {
  format!("model.vorpal.q8.{}.bin", detect().label())
}

/// Atomically persist pre-packed `Int8Layer`s with an `xxh3_128` integrity trailer for
/// sub-ms zero-copy mmap loading on subsequent CLI/daemon runs.
pub(super) fn save_int8_cache(
  path: &Path,
  model_identity: u128,
  dim: usize,
  inner: usize,
  layers: &[Int8Layer],
) -> std::io::Result<()> {
  static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
  let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
  let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
  let write_res: std::io::Result<()> = (|| {
    let file = fs::File::create(&tmp)?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    let mut pos = 0usize;
    let mut emit = |bytes: &[u8]| -> std::io::Result<()> {
      w.write_all(bytes)?;
      hasher.update(bytes);
      pos += bytes.len();
      Ok(())
    };
    let align_to = |pos: &mut usize, w: &mut std::io::BufWriter<fs::File>, hasher: &mut xxhash_rust::xxh3::Xxh3, align: usize| -> std::io::Result<()> {
      let rem = *pos % align;
      if rem != 0 {
        let pad = [0u8; 8];
        let need = align - rem;
        w.write_all(&pad[..need])?;
        hasher.update(&pad[..need]);
        *pos += need;
      }
      Ok(())
    };
    emit(Q8_CACHE_MAGIC)?;
    emit(&Q8_CACHE_VERSION.to_le_bytes())?;
    emit(&isa_cache_tag(detect()).to_le_bytes())?;
    emit(&(layers.len() as u32).to_le_bytes())?;
    emit(&model_identity.to_le_bytes())?;
    emit(&(dim as u64).to_le_bytes())?;
    emit(&(inner as u64).to_le_bytes())?; // 48-byte header (8-aligned)

    for layer in layers {
      for mat in [&layer.wqkv, &layer.out_proj, &layer.fc11, &layer.fc12, &layer.fc2] {
        align_to(&mut pos, &mut w, &mut hasher, 8)?;
        let header: [u64; Q8_MATRIX_HEADER_WORDS] = [
          mat.rows as u64,
          mat.cols as u64,
          mat.blocks_per_row as u64,
          mat.codes.len() as u64,
          mat.scales.len() as u64,
          mat.sums.len() as u64,
          {
            #[cfg(target_arch = "aarch64")]
            {
              mat.packed_i8mm.len() as u64
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
              0u64
            }
          },
          {
            #[cfg(target_arch = "aarch64")]
            {
              mat.packed_i8mm_scales.len() as u64
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
              0u64
            }
          },
          {
            #[cfg(vorpal_has_sme2)]
            {
              mat.packed_sme2.len() as u64
            }
            #[cfg(not(vorpal_has_sme2))]
            {
              0u64
            }
          },
          {
            #[cfg(vorpal_has_sme2)]
            {
              mat.packed_sme2_scales.len() as u64
            }
            #[cfg(not(vorpal_has_sme2))]
            {
              0u64
            }
          },
        ];
        for h in header {
          let b = h.to_le_bytes();
          w.write_all(&b)?;
          hasher.update(&b);
          pos += 8;
        }
        let write_pod_i8 = |col: &[i8], pos: &mut usize, w: &mut std::io::BufWriter<fs::File>, hasher: &mut xxhash_rust::xxh3::Xxh3| -> std::io::Result<()> {
          let bytes: &[u8] = bytemuck::cast_slice(col);
          w.write_all(bytes)?;
          hasher.update(bytes);
          *pos += bytes.len();
          Ok(())
        };
        let write_pod_f32 = |col: &[f32], pos: &mut usize, w: &mut std::io::BufWriter<fs::File>, hasher: &mut xxhash_rust::xxh3::Xxh3| -> std::io::Result<()> {
          if cfg!(target_endian = "little") {
            let bytes: &[u8] = bytemuck::cast_slice(col);
            w.write_all(bytes)?;
            hasher.update(bytes);
            *pos += bytes.len();
          } else {
            for &x in col {
              let b = x.to_le_bytes();
              w.write_all(&b)?;
              hasher.update(&b);
              *pos += 4;
            }
          }
          Ok(())
        };
        let write_pod_i32 = |col: &[i32], pos: &mut usize, w: &mut std::io::BufWriter<fs::File>, hasher: &mut xxhash_rust::xxh3::Xxh3| -> std::io::Result<()> {
          if cfg!(target_endian = "little") {
            let bytes: &[u8] = bytemuck::cast_slice(col);
            w.write_all(bytes)?;
            hasher.update(bytes);
            *pos += bytes.len();
          } else {
            for &x in col {
              let b = x.to_le_bytes();
              w.write_all(&b)?;
              hasher.update(&b);
              *pos += 4;
            }
          }
          Ok(())
        };
        align_to(&mut pos, &mut w, &mut hasher, 4)?;
        write_pod_f32(&mat.scales, &mut pos, &mut w, &mut hasher)?;
        align_to(&mut pos, &mut w, &mut hasher, 4)?;
        write_pod_i32(&mat.sums, &mut pos, &mut w, &mut hasher)?;
        #[cfg(target_arch = "aarch64")]
        {
          align_to(&mut pos, &mut w, &mut hasher, 4)?;
          write_pod_f32(&mat.packed_i8mm_scales, &mut pos, &mut w, &mut hasher)?;
          write_pod_i8(&mat.packed_i8mm, &mut pos, &mut w, &mut hasher)?;
        }
        #[cfg(vorpal_has_sme2)]
        {
          align_to(&mut pos, &mut w, &mut hasher, 4)?;
          write_pod_f32(&mat.packed_sme2_scales, &mut pos, &mut w, &mut hasher)?;
          write_pod_i8(&mat.packed_sme2, &mut pos, &mut w, &mut hasher)?;
        }
        write_pod_i8(&mat.codes, &mut pos, &mut w, &mut hasher)?;
      }
    }
    let digest = hasher.digest128();
    w.write_all(&digest.to_le_bytes())?;
    w.flush()?;
    Ok(())
  })();
  if write_res.is_err() {
    let _ = fs::remove_file(&tmp);
    return write_res;
  }
  #[cfg(windows)]
  let _ = fs::remove_file(path);
  fs::rename(&tmp, path)
}

/// Load pre-packed `Int8Layer`s zero-copy via `mmap` after validating header & `model_identity`.
/// Returns `None` on missing/stale/corrupt cache so callers quantize cleanly in-memory.
pub(super) fn load_int8_cache(
  path: &Path,
  model_identity: u128,
  expected_layers: usize,
  dim: usize,
  inner: usize,
) -> Option<Vec<Int8Layer>> {
  let store = Arc::new(
    vorpal_mem::MappedStore::map_file(
      path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Sequential,
      vorpal_mem::Hotness::Hot,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )
    .ok()?,
  );
  // Kick non-blocking OS page-in so the first query forward pass avoids serialized cold
  // minor/major page faults across the 122 MB weight file.
  let _ = store.advise_willneed();
  let bytes = store.as_bytes();
  if bytes.len() < 48 + 16 || &bytes[0..4] != Q8_CACHE_MAGIC {
    return None;
  }
  let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
  let tag = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
  let n_layers = usize::try_from(u32::from_le_bytes(bytes[12..16].try_into().ok()?)).ok()?;
  let ident = u128::from_le_bytes(bytes[16..32].try_into().ok()?);
  let file_dim = usize::try_from(u64::from_le_bytes(bytes[32..40].try_into().ok()?)).ok()?;
  let file_inner = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into().ok()?)).ok()?;
  if version != Q8_CACHE_VERSION
    || tag != isa_cache_tag(detect())
    || n_layers != expected_layers
    || ident != model_identity
    || file_dim != dim
    || file_inner != inner
  {
    return None;
  }
  // Verify exact file-length structural match + trailer alignment (fast O(1) mmap open;
  // full content identity is already bound by `model_identity` + atomic tmp+rename!).
  let payload_end = bytes.len() - 16;
  let mut at = 48usize;
  let align_at = |at: &mut usize, align: usize| {
    let rem = *at % align;
    if rem != 0 {
      *at += align - rem;
    }
  };
  let header_bytes = Q8_MATRIX_HEADER_WORDS * 8;
  let shapes = [(3 * dim, dim), (dim, dim), (inner, dim), (inner, dim), (dim, inner)];
  let mut layers = Vec::with_capacity(n_layers);
  for _ in 0..n_layers {
    let mut mats = Vec::with_capacity(shapes.len());
    for (want_rows, want_cols) in shapes {
      align_at(&mut at, 8);
      if at + header_bytes > payload_end {
        return None;
      }
      let take_u64 = |off: usize| -> Option<usize> {
        usize::try_from(u64::from_le_bytes(bytes.get(off..off + 8)?.try_into().ok()?)).ok()
      };
      let rows = take_u64(at)?;
      let cols = take_u64(at + 8)?;
      let blocks_per_row = take_u64(at + 16)?;
      let codes_len = take_u64(at + 24)?;
      let scales_len = take_u64(at + 32)?;
      let sums_len = take_u64(at + 40)?;
      let p_i8mm_len = take_u64(at + 48)?;
      let p_scales_len = take_u64(at + 56)?;
      let p_sme2_len = take_u64(at + 64)?;
      let p_sme2_scales_len = take_u64(at + 72)?;
      at += header_bytes;

      align_at(&mut at, 4);
      let scales_bytes = scales_len.checked_mul(4)?;
      let scales = if scales_len == 0 {
        PodColumn::from_vec(Vec::new())
      } else {
        PodColumn::from_mapped_le(&store, at, scales_bytes, f32::from_le_bytes).ok()?
      };
      at = at.checked_add(scales_bytes)?;

      align_at(&mut at, 4);
      let sums_bytes = sums_len.checked_mul(4)?;
      let sums = if sums_len == 0 {
        PodColumn::from_vec(Vec::new())
      } else {
        PodColumn::from_mapped_le(&store, at, sums_bytes, i32::from_le_bytes).ok()?
      };
      at = at.checked_add(sums_bytes)?;

      #[cfg(target_arch = "aarch64")]
      let (packed_i8mm, packed_i8mm_scales) = {
        align_at(&mut at, 4);
        let ps_bytes = p_scales_len.checked_mul(4)?;
        let ps = if p_scales_len == 0 {
          PodColumn::from_vec(Vec::new())
        } else {
          PodColumn::from_mapped_le(&store, at, ps_bytes, f32::from_le_bytes).ok()?
        };
        at = at.checked_add(ps_bytes)?;
        let pi = if p_i8mm_len == 0 {
          PodColumn::from_vec(Vec::new())
        } else {
          PodColumn::from_mapped_le(&store, at, p_i8mm_len, |b: [u8; 1]| b[0] as i8).ok()?
        };
        at = at.checked_add(p_i8mm_len)?;
        (pi, ps)
      };
      #[cfg(not(target_arch = "aarch64"))]
      {
        if p_scales_len != 0 || p_i8mm_len != 0 {
          return None;
        }
      }
      #[cfg(vorpal_has_sme2)]
      let (packed_sme2, packed_sme2_scales) = {
        align_at(&mut at, 4);
        let ps_bytes = p_sme2_scales_len.checked_mul(4)?;
        let ps = if p_sme2_scales_len == 0 {
          PodColumn::from_vec(Vec::new())
        } else {
          PodColumn::from_mapped_le(&store, at, ps_bytes, f32::from_le_bytes).ok()?
        };
        at = at.checked_add(ps_bytes)?;
        let pc = if p_sme2_len == 0 {
          PodColumn::from_vec(Vec::new())
        } else {
          PodColumn::from_mapped_le(&store, at, p_sme2_len, |b: [u8; 1]| b[0] as i8).ok()?
        };
        at = at.checked_add(p_sme2_len)?;
        (pc, ps)
      };
      #[cfg(not(vorpal_has_sme2))]
      {
        if p_sme2_scales_len != 0 || p_sme2_len != 0 {
          return None;
        }
      }

      let codes = if codes_len == 0 {
        PodColumn::from_vec(Vec::new())
      } else {
        PodColumn::from_mapped_le(&store, at, codes_len, |b: [u8; 1]| b[0] as i8).ok()?
      };
      at = at.checked_add(codes_len)?;
      if at > payload_end {
        return None;
      }
      let mat = QuantizedMatrix {
        codes,
        scales,
        sums,
        #[cfg(target_arch = "aarch64")]
        packed_i8mm,
        #[cfg(target_arch = "aarch64")]
        packed_i8mm_scales,
        #[cfg(vorpal_has_sme2)]
        packed_sme2,
        #[cfg(vorpal_has_sme2)]
        packed_sme2_scales,
        rows,
        cols,
        blocks_per_row,
      };
      if !mat.is_well_formed(want_rows, want_cols) || !mat.serves(detect()) {
        return None;
      }
      mats.push(mat);
    }
    let mut it = mats.into_iter();
    layers.push(Int8Layer {
      wqkv: it.next()?,
      out_proj: it.next()?,
      fc11: it.next()?,
      fc12: it.next()?,
      fc2: it.next()?,
    });
  }
  if at != payload_end {
    return None;
  }
  Some(layers)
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
pub(super) fn quantize_block(src: &[f32], dst: &mut [i8]) -> f32 {
  debug_assert!(src.len() <= Q8_BLOCK && dst.len() == Q8_BLOCK);
  if src.len() == Q8_BLOCK {
    let mut peak = 0.0f32;
    for &v in &src[..Q8_BLOCK] {
      let a = v.abs();
      if a > peak {
        peak = a;
      }
    }
    if peak == 0.0 || !peak.is_finite() {
      dst[..Q8_BLOCK].fill(0);
      return 0.0;
    }
    let scale = peak / 127.0;
    let inv = 1.0 / scale;
    for i in 0..Q8_BLOCK {
      dst[i] = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
    }
    return scale;
  }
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

/// Pre-quantized group-32 `i8` activations (`xq`, `xs`) — shared across `fc11` + `fc12`
/// and produced directly by fused `layer_norm_and_quantize_q8` in `forward.rs`!
#[derive(Default)]
pub(super) struct QuantizedActivations {
  pub codes: Vec<i8>,
  pub scales: Vec<f32>,
  pub rows: usize,
  pub cols: usize,
  pub blocks: usize,
}

/// Borrowed view over a contiguous row slice of [`QuantizedActivations`] (zero-copy
/// row tiling for strip-mined MLP layers).
#[derive(Clone, Copy)]
pub(super) struct QuantizedActivationsRef<'a> {
  pub codes: &'a [i8],
  pub scales: &'a [f32],
  pub rows: usize,
  pub cols: usize,
  pub blocks: usize,
}

impl QuantizedActivations {
  pub(super) fn as_ref(&self) -> QuantizedActivationsRef<'_> {
    QuantizedActivationsRef {
      codes: &self.codes,
      scales: &self.scales,
      rows: self.rows,
      cols: self.cols,
      blocks: self.blocks,
    }
  }

  /// Borrow rows `start..start + count` without copying.
  pub(super) fn slice_rows(&self, start: usize, count: usize) -> QuantizedActivationsRef<'_> {
    let stride = self.blocks * Q8_BLOCK;
    QuantizedActivationsRef {
      codes: &self.codes[start * stride..(start + count) * stride],
      scales: &self.scales[start * self.blocks..(start + count) * self.blocks],
      rows: count,
      cols: self.cols,
      blocks: self.blocks,
    }
  }

  pub(super) fn quantize(x: &[f32], rows: usize, cols: usize) -> Self {
    let mut act = Self::default();
    act.quantize_into(x, rows, cols);
    act
  }

  /// Quantize `x[rows × cols]` into `self`, reusing `codes` and `scales` capacities
  /// across GEMMs and layers with zero heap allocations on warm calls.
  pub(super) fn quantize_into(&mut self, x: &[f32], rows: usize, cols: usize) {
    let blocks = cols.div_ceil(Q8_BLOCK);
    let stride = blocks * Q8_BLOCK;
    self.codes.resize(rows * stride, 0);
    self.scales.resize(rows * blocks, 0.0);
    self.rows = rows;
    self.cols = cols;
    self.blocks = blocks;
    if rows <= 32 {
      for ((row_codes, row_scales), row) in self
        .codes
        .chunks_exact_mut(stride)
        .zip(self.scales.chunks_exact_mut(blocks))
        .zip(x[..rows * cols].chunks_exact(cols))
      {
        for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks) {
          let start = b * Q8_BLOCK;
          let end = (start + Q8_BLOCK).min(cols);
          *scale_slot = quantize_block(&row[start..end], &mut row_codes[start..start + Q8_BLOCK]);
        }
      }
    } else {
      self
        .codes
        .par_chunks_exact_mut(stride)
        .zip(self.scales.par_chunks_exact_mut(blocks))
        .zip(x[..rows * cols].par_chunks_exact(cols))
        .for_each(|((row_codes, row_scales), row)| {
          for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks) {
            let start = b * Q8_BLOCK;
            let end = (start + Q8_BLOCK).min(cols);
            *scale_slot = quantize_block(&row[start..end], &mut row_codes[start..start + Q8_BLOCK]);
          }
        });
    }
  }
}

/// The int8 dot kernel this CPU runs — detected once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Int8Isa {
  /// ARMv9 / Apple Silicon SME2 `smopa` (`Q8_BLOCK=32`, 12×16 exact f64 Z-register tile).
  ArmSme2,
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
      Int8Isa::ArmSme2 => "int8-q32-arm-sme2",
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
///
/// On Apple M5 Max, per-core zero-spill `6×4` `NeonI8mm` scales across all 18 cores to
/// ~2.04 TOPS for per-block-32 f64 rescaling, outperforming shared-SME `Q8_BLOCK=32` f64
/// (~0.48 TOPS); `ArmSme2` remains available in [`present_kernels`] and as fallback on
/// SME2 CPUs without `i8mm`.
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
      if super::gemm_sme2::is_available() {
        return Int8Isa::ArmSme2;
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
/// computes `MR × NR` exact group-32 rescaled `f32` outputs directly into `out[r * ldc + c]`.
type TileFn =
  unsafe fn(&[i8], &[f32], &[i8], &[f32], &[i32], usize, *mut f32, usize);

/// Raw pointer wrapper for disjoint parallel rectangle writes into a single `out` matrix
/// without constructing aliasing `&mut [f32]` slices across row-strided column bands.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: Callers partition `out` into provably disjoint `(row_range, col_range)` rectangles;
// every shard only writes elements strictly inside its own exclusive rectangle.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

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

/// Shard geometry only: `shard_driver_cols` runs `ArmSme2` through its own SMOPA panel
/// path; these 1×1 portable kernels keep any other route through `Tiles` exact.
#[cfg(vorpal_has_sme2)]
const SME2_TILES: Tiles = Tiles {
  mr: 1,
  nr: 1,
  full: tile_portable,
  row_tail: tile_portable,
  col_tail: tile_portable,
  corner: tile_portable,
};

#[cfg(target_arch = "aarch64")]
const NEON_I8MM_TILES: Tiles = Tiles {
  mr: 6,
  nr: 4,
  full: neon::tile_i8mm::<3, 2>,
  row_tail: neon::tile::<1, 4>,
  col_tail: neon::tile::<6, 1>,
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
    #[cfg(vorpal_has_sme2)]
    Int8Isa::ArmSme2 => &SME2_TILES,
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

/// [`gemm_i8`] using already-quantized group-32 activations (`QuantizedActivationsRef`),
/// avoiding redundant activation quantization when `x` feeds multiple projections
/// (`fc11` + `fc12`) or comes straight out of fused `layer_norm_and_quantize_q8`.
pub(super) fn gemm_i8_prequant(
  act: QuantizedActivationsRef<'_>,
  w: &QuantizedMatrix,
  out: &mut [f32],
) -> Result<(), String> {
  gemm_i8_prequant_under(detect(), act, w, out)
}

/// [`gemm_i8`] under an explicit kernel — the cross-kernel oracle's seam.
pub fn gemm_i8_under(
  isa: Int8Isa,
  x: &[f32],
  w: &QuantizedMatrix,
  out: &mut [f32],
) -> Result<(), String> {
  let (dim_in, rows_out) = (w.cols, w.rows);
  let rows = out.len() / rows_out;
  if out.len() != rows * rows_out || x.len() < rows * dim_in {
    return Err("encoder: int8 GEMM operand shapes disagree".to_string());
  }
  if rows == 0 {
    return Ok(());
  }
  thread_local! {
    static ACT_SCRATCH: std::cell::RefCell<QuantizedActivations> =
      std::cell::RefCell::new(QuantizedActivations::default());
  }
  ACT_SCRATCH.with(|cell| {
    if let Ok(mut act) = cell.try_borrow_mut() {
      act.quantize_into(x, rows, dim_in);
      let res = gemm_i8_prequant_under(isa, act.as_ref(), w, out);
      // Avoid retaining giant scratch buffers (> 16 MB) after huge doc batches.
      if act.codes.capacity() > 16 * 1024 * 1024 {
        act.codes = Vec::new();
        act.scales = Vec::new();
      }
      res
    } else {
      let act = QuantizedActivations::quantize(x, rows, dim_in);
      gemm_i8_prequant_under(isa, act.as_ref(), w, out)
    }
  })
}

/// On heterogeneous Apple Silicon (e.g. 6 P-cores + 12 E-cores), Rayon's global pool spawns
/// `ncpu` (18) workers, so even an 8-task `par_iter` wakes sleeping E-core threads while P-cores
/// stay idle (~30% slower on single-query `M <= 32`). For `rows <= 32`, `forward.rs` runs all
/// non-GEMM ops (attention, LayerNorm, SiLU) serially, so a dedicated P-biased `QUERY_POOL`
/// causes zero oversubscription. Larger batches (`rows > 32`) stay on the global pool so GEMMs
/// never fight awake attention/norm workers. Returns `None` on homogeneous CPUs or when the
/// caller explicitly configured `RAYON_NUM_THREADS` / `throughput_shards`.
fn heterogeneous_query_pool(rows: usize) -> Option<&'static rayon::ThreadPool> {
  if rows > 32
    || std::env::var_os("RAYON_NUM_THREADS").is_some()
    || super::forward::explicit_throughput_shards() > 0
  {
    return None;
  }
  let p_cores = super::cache::perf_cpu_count()?;
  let total = std::thread::available_parallelism().map_or(p_cores, |n| n.get());
  if total <= p_cores {
    return None;
  }
  let e_cores = total - p_cores;
  static QUERY_POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
  QUERY_POOL
    .get_or_init(|| {
      let threads = (p_cores + e_cores / 6).clamp(1, total);
      rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("vorpal-q8q-{i}"))
        .build()
        .ok()
    })
    .as_ref()
}

/// Pre-initialize the small-M heterogeneous query pool during daemon prewarm so the first
/// query pays zero thread-spawn latency.
pub(super) fn prewarm_query_pool() {
  let _ = heterogeneous_query_pool(16);
}

fn gemm_i8_prequant_under(
  isa: Int8Isa,
  act: QuantizedActivationsRef<'_>,
  w: &QuantizedMatrix,
  out: &mut [f32],
) -> Result<(), String> {
  let (dim_in, rows_out, blocks) = (w.cols, w.rows, w.blocks_per_row);
  let stride = blocks * Q8_BLOCK;
  let rows = act.rows;
  if out.len() != rows * rows_out || act.cols != dim_in || act.blocks != blocks {
    return Err("encoder: int8 GEMM operand shapes disagree".to_string());
  }
  if isa != Int8Isa::Portable && isa != detect() && !kernel_present(isa) {
    return Err(format!("encoder: int8 kernel {} is not present on this CPU", isa.label()));
  }
  if !w.serves(isa) {
    return Err(format!(
      "encoder: int8 kernel {} needs the unpacked weights this compact matrix dropped",
      isa.label()
    ));
  }
  if rows == 0 {
    return Ok(());
  }
  let xq = act.codes;
  let xs = act.scales;

  let tiles = tiles_for(isa);
  let raw_threads = super::forward::throughput_shards().max(1);
  // On heterogeneous Apple Silicon (e.g. 6 P-cores + 12 E-cores), dispatching 60 tiny
  // single-query GEMMs across all E-core clusters incurs cross-cluster wakeup/straggler
  // latency (~35% slower on M <= 32, ~20% slower on large-M). Bound concurrency to the
  // machine's measured performance-cluster topology (no-op on homogeneous CPUs).
  let max_threads = match super::cache::perf_cpu_count() {
    Some(p_cores) if raw_threads > p_cores && rows <= 32 => {
      let e_cores = raw_threads - p_cores;
      (p_cores + e_cores / 6).clamp(1, raw_threads)
    }
    _ => raw_threads,
  };
  let panel = panel_rows(stride, tiles.nr);
  // Scale shard count proportionally to work (~4M MACs per shard) so tiny M=1..4 GEMMs
  // stay serial/narrow without Rayon barrier stalls while M=16..256 saturate memory + SMMLA.
  const MIN_MACS_PER_SHARD: usize = 4_000_000;
  let total_macs = rows.saturating_mul(dim_in).saturating_mul(rows_out);
  let work_shards = (total_macs / MIN_MACS_PER_SHARD).max(1);
  let eff_threads = max_threads.min(work_shards).max(1);

  if eff_threads <= 1 {
    // Zero Rayon overhead for tiny/single-threaded GEMMs.
    // SAFETY: `out` has `rows * rows_out` elements; single thread owns `[0..rows) × [0..rows_out)`.
    unsafe {
      shard_driver_cols(
        isa,
        tiles,
        xq,
        xs,
        w,
        blocks,
        rows,
        0,
        rows_out,
        panel,
        out.as_mut_ptr(),
        rows_out,
      );
    }
    return Ok(());
  }

  // Wave B2 + zero-alloc direct write + dynamic work-stealing:
  // For small-M query/mini-batches (`rows < eff_threads * mr`), over-partition output
  // columns N into cache-line-aligned tiles (~4× `eff_threads`, >= 32 cols = 128 B to avoid
  // false sharing) so Rayon work-stealing balances heterogeneous P/E cores without straggler
  // stalls, writing directly into disjoint `(row, col)` bands of `out` with zero allocations.
  if rows < eff_threads.saturating_mul(tiles.mr) && rows_out >= tiles.nr.saturating_mul(2) {
    // `ArmSme2` shards must stay on 16-column SMOPA panel boundaries, and >= 32 cols keeps
    // every task's output slice on 128-byte cache-line boundaries (Apple Silicon + x86).
    let min_align = if isa == Int8Isa::ArmSme2 {
      32
    } else {
      tiles.nr.max(32)
    };
    let target_tasks = if rows <= 32 {
      eff_threads.max(1)
    } else {
      eff_threads.saturating_mul(2).max(1)
    };
    let col_step = if rows_out >= min_align.saturating_mul(2) {
      rows_out
        .div_ceil(target_tasks)
        .max(min_align)
        .next_multiple_of(min_align)
    } else {
      let base_align = if isa == Int8Isa::ArmSme2 { 16 } else { tiles.nr };
      rows_out
        .div_ceil(eff_threads)
        .max(base_align)
        .next_multiple_of(base_align)
    };
    let n_tasks = rows_out.div_ceil(col_step).max(1);
    if n_tasks <= 1 {
      // SAFETY: `out` has `rows * rows_out` elements; single thread owns `[0..rows) × [0..rows_out)`.
      unsafe {
        shard_driver_cols(
          isa,
          tiles,
          xq,
          xs,
          w,
          blocks,
          rows,
          0,
          rows_out,
          panel,
          out.as_mut_ptr(),
          rows_out,
        );
      }
    } else {
      let out_ptr = SendMutPtr(out.as_mut_ptr());
      let run_col_tasks = || {
        (0..n_tasks).into_par_iter().for_each(|task_idx| {
          let col_start = task_idx * col_step;
          let col_end = (col_start + col_step).min(rows_out);
          if col_start >= col_end {
            return;
          }
          let ptr = out_ptr;
          // SAFETY: `col_start..col_end` partitions `0..rows_out` into disjoint intervals across
          // tasks; each task writes only `out[r * rows_out + c]` for `r in 0..rows`, `c in col_start..col_end`.
          unsafe {
            shard_driver_cols(
              isa,
              tiles,
              xq,
              xs,
              w,
              blocks,
              rows,
              col_start,
              col_end,
              panel,
              ptr.0,
              rows_out,
            );
          }
        });
      };
      if let Some(pool) = heterogeneous_query_pool(rows) {
        pool.install(run_col_tasks);
      } else {
        run_col_tasks();
      }
    }
  } else {
    // Dynamic work-stealing over `mr`-aligned row chunks (~4× `eff_threads` tasks) balances
    // heterogeneous P/E cores cleanly on the global pool, keeping full `mr` micro-tile rows.
    let mr = tiles.mr.max(1);
    let target_tasks = eff_threads.saturating_mul(4).clamp(1, rows);
    let shard_rows = rows
      .div_ceil(target_tasks)
      .max(mr)
      .next_multiple_of(mr);
    out
      .par_chunks_mut(shard_rows * rows_out)
      .enumerate()
      .for_each(|(shard, out_shard)| {
        let first = shard * shard_rows;
        let count = out_shard.len() / rows_out;
        let x_codes = &xq[first * stride..(first + count) * stride];
        let x_scales = &xs[first * blocks..(first + count) * blocks];
        // SAFETY: `out_shard` has `count * rows_out` exclusive elements.
        unsafe {
          shard_driver_cols(
            isa,
            tiles,
            x_codes,
            x_scales,
            w,
            blocks,
            count,
            0,
            rows_out,
            panel,
            out_shard.as_mut_ptr(),
            rows_out,
          );
        }
      });
  }
  Ok(())
}

/// Whether `isa`'s instructions exist on this CPU.
fn kernel_present(isa: Int8Isa) -> bool {
  match isa {
    Int8Isa::Portable => true,
    Int8Isa::ArmSme2 => super::gemm_sme2::is_available(),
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
    Int8Isa::ArmSme2,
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
/// within, w tiles innermost), writing directly into `out_base[r * ldc + c]` for
/// `r in 0..rows`, `c in col_start..col_end`.
///
/// # Safety
/// Caller must ensure `out_base` points to a valid allocation covering `(rows - 1) * ldc + col_end`
/// `f32` elements and no concurrent writer accesses `[0..rows) × [col_start..col_end)`.
#[allow(clippy::too_many_arguments)]
unsafe fn shard_driver_cols(
  isa: Int8Isa,
  tiles: &Tiles,
  x_codes: &[i8],
  x_scales: &[f32],
  w: &QuantizedMatrix,
  blocks: usize,
  rows: usize,
  col_start: usize,
  col_end: usize,
  panel: usize,
  out_base: *mut f32,
  ldc: usize,
) {
  let _ = isa;
  let w_codes = &w.codes;
  let w_scales = &w.scales;
  let w_sums = &w.sums;
  let stride = blocks * Q8_BLOCK;

  #[cfg(vorpal_has_sme2)]
  if isa == Int8Isa::ArmSme2 {
    // SMOPA covers the 16-aligned packed panels inside `col_start..col_end`; the exact
    // portable kernel covers the unaligned head, the ragged tail, and unpacked matrices.
    let portable_cols = |cols: std::ops::Range<usize>| {
      for r in 0..rows {
        let xc_row = &x_codes[r * stride..(r + 1) * stride];
        let xs_row = &x_scales[r * blocks..(r + 1) * blocks];
        for col in cols.clone() {
          let wc_row = &w_codes[col * stride..(col + 1) * stride];
          let ws_row = &w_scales[col * blocks..(col + 1) * blocks];
          // SAFETY: `(r, col)` lies inside this shard's exclusive `[0..rows) × [col_start..col_end)`.
          unsafe {
            tile_portable(
              xc_row,
              xs_row,
              wc_row,
              ws_row,
              &[],
              blocks,
              out_base.add(r * ldc + col),
              ldc,
            );
          }
        }
      }
    };
    let panel_start = if w.packed_sme2.is_empty() {
      col_end
    } else {
      col_start.next_multiple_of(16).min(col_end)
    };
    let n_panels = (col_end - panel_start) / 16;
    let panel_end = panel_start + n_panels * 16;
    portable_cols(col_start..panel_start);
    if n_panels > 0 {
      let p_start = panel_start / 16;
      let p_end = p_start + n_panels;
      // SAFETY: `ArmSme2` availability checked before dispatch; `[panel_start..panel_end)` lies
      // inside this shard's exclusive column range and `packed_sme2` holds `rows / 16 >= p_end` panels.
      unsafe {
        super::gemm_sme2::run_q8b32_panels(super::gemm_sme2::Q8b32PanelsArgs {
          x_codes,
          x_scales,
          b_packed: &w.packed_sme2[p_start * blocks * 512..p_end * blocks * 512],
          b_scales: &w.packed_sme2_scales[p_start * blocks * 16..p_end * blocks * 16],
          blocks,
          rows,
          n_panels,
          out: out_base.add(panel_start),
          ldc,
        });
      }
    }
    portable_cols(panel_end..col_end);
    return;
  }

  let (mr, nr) = (tiles.mr, tiles.nr);
  let mut col0 = col_start;
  while col0 < col_end {
    let cols = panel.min(col_end - col0);
    let mut row0 = 0usize;
    while row0 < rows {
      let tile_rows = mr.min(rows - row0);
      let x_c = &x_codes[row0 * stride..(row0 + tile_rows) * stride];
      let x_s = &x_scales[row0 * blocks..(row0 + tile_rows) * blocks];
      let out_row_base = unsafe { out_base.add(row0 * ldc) };
      let mut col = col0;
      while col < col0 + cols {
        let tile_cols = nr.min(col0 + cols - col);
        let out_tile_ptr = unsafe { out_row_base.add(col) };
        #[cfg(target_arch = "aarch64")]
        if isa == Int8Isa::NeonI8mm
          && tile_cols == 4
          && col.is_multiple_of(4)
          && !w.packed_i8mm.is_empty()
        {
          let p_idx = col / 4;
          let p_codes = &w.packed_i8mm[p_idx * blocks * 128..(p_idx + 1) * blocks * 128];
          let p_scales = &w.packed_i8mm_scales[p_idx * blocks * 4..(p_idx + 1) * blocks * 4];
          // SAFETY: `i8mm` verified by caller; `p_codes` / `p_scales` match exact 4-col panel.
          unsafe {
            match tile_rows {
              6 => neon::tile_i8mm_packed_6x4(
                x_c,
                x_s,
                p_codes,
                p_scales,
                blocks,
                out_tile_ptr,
                ldc,
              ),
              4 => neon::tile_i8mm_packed_4x4(
                x_c,
                x_s,
                p_codes,
                p_scales,
                blocks,
                out_tile_ptr,
                ldc,
              ),
              _ => neon::tile_i8mm_packed_mx4(
                x_c,
                x_s,
                tile_rows,
                p_codes,
                p_scales,
                blocks,
                out_tile_ptr,
                ldc,
              ),
            }
          }
          col += tile_cols;
          continue;
        }
        let w_c = &w_codes[col * stride..(col + tile_cols) * stride];
        let w_s = &w_scales[col * blocks..(col + tile_cols) * blocks];
        let w_m = if w_sums.is_empty() {
          &[][..]
        } else {
          &w_sums[col * blocks..(col + tile_cols) * blocks]
        };
        let kernel = match (tile_rows == mr, tile_cols == nr) {
          (true, true) => Some(tiles.full),
          (false, true) if tile_rows == 1 => Some(tiles.row_tail),
          (true, false) if tile_cols == 1 => Some(tiles.col_tail),
          (false, false) if tile_rows == 1 && tile_cols == 1 => Some(tiles.corner),
          _ => None,
        };
        match kernel {
          Some(kernel) => unsafe {
            kernel(x_c, x_s, w_c, w_s, w_m, blocks, out_tile_ptr, ldc)
          },
          None => {
            for i in 0..tile_rows {
              let xc_row = &x_c[i * stride..(i + 1) * stride];
              let xs_row = &x_s[i * blocks..(i + 1) * blocks];
              let out_row_ptr = unsafe { out_tile_ptr.add(i * ldc) };
              if tile_cols == nr {
                unsafe {
                  (tiles.row_tail)(xc_row, xs_row, w_c, w_s, w_m, blocks, out_row_ptr, ldc)
                }
              } else {
                for j in 0..tile_cols {
                  let wc_row = &w_c[j * stride..(j + 1) * stride];
                  let ws_row = &w_s[j * blocks..(j + 1) * blocks];
                  let wm_row = if w_m.is_empty() {
                    &[][..]
                  } else {
                    &w_m[j * blocks..(j + 1) * blocks]
                  };
                  unsafe {
                    (tiles.corner)(
                      xc_row,
                      xs_row,
                      wc_row,
                      ws_row,
                      wm_row,
                      blocks,
                      out_row_ptr.add(j),
                      ldc,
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
  out: *mut f32,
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
  unsafe { *out = total as f32 };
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
    out: *mut f32,
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    debug_assert!(x_codes.len() >= MR * stride && w_codes.len() >= NR * stride);
    debug_assert!(x_scales.len() >= MR * blocks && w_scales.len() >= NR * blocks);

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
        unsafe { *out.add(i * ldc + j) = val as f32 };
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
    out: *mut f32,
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    let mr = 2 * MR2;
    let nr = 2 * NR2;
    debug_assert!(x_codes.len() >= mr * stride && w_codes.len() >= nr * stride);
    debug_assert!(x_scales.len() >= mr * blocks && w_scales.len() >= nr * blocks);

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
        // SAFETY: `lo`/`hi` hold 2 f64 slots; caller guarantees disjoint `(r, c)` writes.
        unsafe {
          vst1q_f64(lo.as_mut_ptr(), acc_lo[p][q]);
          vst1q_f64(hi.as_mut_ptr(), acc_hi[p][q]);
          *out.add(r0 * ldc + c0) = lo[0] as f32;
          *out.add(r0 * ldc + c1) = lo[1] as f32;
          *out.add(r1 * ldc + c0) = hi[0] as f32;
          *out.add(r1 * ldc + c1) = hi[1] as f32;
        }
      }
    }
  }

  /// Zero-spill pre-packed `6×4` `smmla` kernel: 12 `float64x2_t` accumulators + 6 `int32x4_t`
  /// block accumulators + 4 weight vectors + 2 activation vectors = 24–26/32 vregs (eliminating
  /// the 40-vreg stack spills of `4×8` while increasing weight reuse 1.5× over `4×4`).
  #[allow(clippy::needless_range_loop)]
  #[target_feature(enable = "neon,dotprod,i8mm")]
  pub(super) unsafe fn tile_i8mm_packed_6x4(
    x_codes: &[i8],
    x_scales: &[f32],
    w_packed: &[i8],
    w_scales_f32: &[f32],
    blocks: usize,
    out: *mut f32,
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    debug_assert!(x_codes.len() >= 6 * stride && x_scales.len() >= 6 * blocks);
    debug_assert!(w_packed.len() >= blocks * 128 && w_scales_f32.len() >= blocks * 4);

    let mut acc_lo = [[vdupq_n_f64(0.0); 2]; 3];
    let mut acc_hi = [[vdupq_n_f64(0.0); 2]; 3];
    let mut w_ptr = w_packed.as_ptr();
    let mut ws_ptr = w_scales_f32.as_ptr();

    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let mut blk = [[vdupq_n_s32(0); 2]; 3];
      for half in 0..2 {
        let k = off + half * 16;
        // Load all 4 weight vectors for this half once and reuse across 3 activation row-pairs.
        let (w_lo0, w_hi0, w_lo1, w_hi1) = unsafe {
          let lo0 = vld1q_s8(w_ptr);
          let hi0 = vld1q_s8(w_ptr.add(16));
          let lo1 = vld1q_s8(w_ptr.add(32));
          let hi1 = vld1q_s8(w_ptr.add(48));
          w_ptr = w_ptr.add(64);
          (lo0, hi0, lo1, hi1)
        };
        for p in 0..3 {
          let (r0, r1) = unsafe {
            (
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p) * stride + k))),
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p + 1) * stride + k))),
            )
          };
          let x_lo = vreinterpretq_s8_s64(vzip1q_s64(r0, r1));
          let x_hi = vreinterpretq_s8_s64(vzip2q_s64(r0, r1));
          unsafe {
            std::arch::asm!(
              "smmla {acc0:v}.4s, {a0:v}.16b, {b00:v}.16b",
              "smmla {acc0:v}.4s, {a1:v}.16b, {b01:v}.16b",
              "smmla {acc1:v}.4s, {a0:v}.16b, {b10:v}.16b",
              "smmla {acc1:v}.4s, {a1:v}.16b, {b11:v}.16b",
              acc0 = inout(vreg) blk[p][0],
              acc1 = inout(vreg) blk[p][1],
              a0 = in(vreg) x_lo,
              a1 = in(vreg) x_hi,
              b00 = in(vreg) w_lo0,
              b01 = in(vreg) w_hi0,
              b10 = in(vreg) w_lo1,
              b11 = in(vreg) w_hi1,
              options(pure, nomem, nostack)
            );
          }
        }
      }
      let sw0 = unsafe { vcvt_f64_f32(vld1_f32(ws_ptr)) };
      let sw1 = unsafe { vcvt_f64_f32(vld1_f32(ws_ptr.add(2))) };
      ws_ptr = unsafe { ws_ptr.add(4) };

      for p in 0..3 {
        let sx0 = vdupq_n_f64(x_scales[(2 * p) * blocks + b] as f64);
        let sx1 = vdupq_n_f64(x_scales[(2 * p + 1) * blocks + b] as f64);

        let d0_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk[p][0])));
        let d0_hi = vcvtq_f64_s64(vmovl_high_s32(blk[p][0]));
        acc_lo[p][0] = vaddq_f64(acc_lo[p][0], vmulq_f64(d0_lo, vmulq_f64(sx0, sw0)));
        acc_hi[p][0] = vaddq_f64(acc_hi[p][0], vmulq_f64(d0_hi, vmulq_f64(sx1, sw0)));

        let d1_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk[p][1])));
        let d1_hi = vcvtq_f64_s64(vmovl_high_s32(blk[p][1]));
        acc_lo[p][1] = vaddq_f64(acc_lo[p][1], vmulq_f64(d1_lo, vmulq_f64(sx0, sw1)));
        acc_hi[p][1] = vaddq_f64(acc_hi[p][1], vmulq_f64(d1_hi, vmulq_f64(sx1, sw1)));
      }
    }
    for p in 0..3 {
      let r0 = 2 * p;
      let r1 = r0 + 1;
      unsafe {
        vst1_f32(out.add(r0 * ldc), vcvt_f32_f64(acc_lo[p][0]));
        vst1_f32(out.add(r0 * ldc + 2), vcvt_f32_f64(acc_lo[p][1]));
        vst1_f32(out.add(r1 * ldc), vcvt_f32_f64(acc_hi[p][0]));
        vst1_f32(out.add(r1 * ldc + 2), vcvt_f32_f64(acc_hi[p][1]));
      }
    }
  }

  /// Zero-spill pre-packed `4×4` `smmla` kernel (18/32 live vregs).
  #[target_feature(enable = "neon,dotprod,i8mm")]
  pub(super) unsafe fn tile_i8mm_packed_4x4(
    x_codes: &[i8],
    x_scales: &[f32],
    w_packed: &[i8],
    w_scales_f32: &[f32],
    blocks: usize,
    out: *mut f32,
    ldc: usize,
  ) {
    let stride = blocks * Q8_BLOCK;
    debug_assert!(x_codes.len() >= 4 * stride && x_scales.len() >= 4 * blocks);
    debug_assert!(w_packed.len() >= blocks * 128 && w_scales_f32.len() >= blocks * 4);

    let mut acc_lo = [[vdupq_n_f64(0.0); 2]; 2];
    let mut acc_hi = [[vdupq_n_f64(0.0); 2]; 2];
    let mut w_ptr = w_packed.as_ptr();
    let mut ws_ptr = w_scales_f32.as_ptr();

    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let mut blk = [[vdupq_n_s32(0); 2]; 2];
      for half in 0..2 {
        let k = off + half * 16;
        let (w_lo0, w_hi0, w_lo1, w_hi1) = unsafe {
          let lo0 = vld1q_s8(w_ptr);
          let hi0 = vld1q_s8(w_ptr.add(16));
          let lo1 = vld1q_s8(w_ptr.add(32));
          let hi1 = vld1q_s8(w_ptr.add(48));
          w_ptr = w_ptr.add(64);
          (lo0, hi0, lo1, hi1)
        };
        for (p, blk_p) in blk.iter_mut().enumerate() {
          let (r0, r1) = unsafe {
            (
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p) * stride + k))),
              vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add((2 * p + 1) * stride + k))),
            )
          };
          let x_lo = vreinterpretq_s8_s64(vzip1q_s64(r0, r1));
          let x_hi = vreinterpretq_s8_s64(vzip2q_s64(r0, r1));
          unsafe {
            std::arch::asm!(
              "smmla {acc0:v}.4s, {a0:v}.16b, {b00:v}.16b",
              "smmla {acc0:v}.4s, {a1:v}.16b, {b01:v}.16b",
              "smmla {acc1:v}.4s, {a0:v}.16b, {b10:v}.16b",
              "smmla {acc1:v}.4s, {a1:v}.16b, {b11:v}.16b",
              acc0 = inout(vreg) blk_p[0],
              acc1 = inout(vreg) blk_p[1],
              a0 = in(vreg) x_lo,
              a1 = in(vreg) x_hi,
              b00 = in(vreg) w_lo0,
              b01 = in(vreg) w_hi0,
              b10 = in(vreg) w_lo1,
              b11 = in(vreg) w_hi1,
              options(pure, nomem, nostack)
            );
          }
        }
      }
      let sw0 = unsafe { vcvt_f64_f32(vld1_f32(ws_ptr)) };
      let sw1 = unsafe { vcvt_f64_f32(vld1_f32(ws_ptr.add(2))) };
      ws_ptr = unsafe { ws_ptr.add(4) };

      for (p, ((lo_p, hi_p), blk_p)) in acc_lo
        .iter_mut()
        .zip(acc_hi.iter_mut())
        .zip(blk.iter())
        .enumerate()
      {
        let sx0 = vdupq_n_f64(x_scales[(2 * p) * blocks + b] as f64);
        let sx1 = vdupq_n_f64(x_scales[(2 * p + 1) * blocks + b] as f64);

        let d0_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk_p[0])));
        let d0_hi = vcvtq_f64_s64(vmovl_high_s32(blk_p[0]));
        lo_p[0] = vaddq_f64(lo_p[0], vmulq_f64(d0_lo, vmulq_f64(sx0, sw0)));
        hi_p[0] = vaddq_f64(hi_p[0], vmulq_f64(d0_hi, vmulq_f64(sx1, sw0)));

        let d1_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk_p[1])));
        let d1_hi = vcvtq_f64_s64(vmovl_high_s32(blk_p[1]));
        lo_p[1] = vaddq_f64(lo_p[1], vmulq_f64(d1_lo, vmulq_f64(sx0, sw1)));
        hi_p[1] = vaddq_f64(hi_p[1], vmulq_f64(d1_hi, vmulq_f64(sx1, sw1)));
      }
    }
    for (p, (lo_p, hi_p)) in acc_lo.iter().zip(acc_hi.iter()).enumerate() {
      let r0 = 2 * p;
      let r1 = r0 + 1;
      unsafe {
        vst1_f32(out.add(r0 * ldc), vcvt_f32_f64(lo_p[0]));
        vst1_f32(out.add(r0 * ldc + 2), vcvt_f32_f64(lo_p[1]));
        vst1_f32(out.add(r1 * ldc), vcvt_f32_f64(hi_p[0]));
        vst1_f32(out.add(r1 * ldc + 2), vcvt_f32_f64(hi_p[1]));
      }
    }
  }

  /// Pre-packed `1..=5 × 4` `smmla` tail kernel directly on 4-col `packed_i8mm` with zero
  /// unpacked weight copy needed. Bit-identical to [`tile_i8mm`] and [`tile_portable`].
  #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
  #[target_feature(enable = "neon,dotprod,i8mm")]
  pub(super) unsafe fn tile_i8mm_packed_mx4(
    x_codes: &[i8],
    x_scales: &[f32],
    tile_rows: usize,
    w_packed: &[i8],
    w_scales_f32: &[f32],
    blocks: usize,
    out: *mut f32,
    ldc: usize,
  ) {
    debug_assert!((1..=5).contains(&tile_rows));
    let stride = blocks * Q8_BLOCK;
    let pairs = tile_rows.div_ceil(2);
    let mut acc_lo = [[vdupq_n_f64(0.0); 2]; 3];
    let mut acc_hi = [[vdupq_n_f64(0.0); 2]; 3];
    let mut w_ptr = w_packed.as_ptr();
    let mut ws_ptr = w_scales_f32.as_ptr();
    let zero_s64 = vdupq_n_s64(0);

    for b in 0..blocks {
      let off = b * Q8_BLOCK;
      let mut blk = [[vdupq_n_s32(0); 2]; 3];
      for half in 0..2 {
        let k = off + half * 16;
        let (w_lo0, w_hi0, w_lo1, w_hi1) = unsafe {
          let lo0 = vld1q_s8(w_ptr);
          let hi0 = vld1q_s8(w_ptr.add(16));
          let lo1 = vld1q_s8(w_ptr.add(32));
          let hi1 = vld1q_s8(w_ptr.add(48));
          w_ptr = w_ptr.add(64);
          (lo0, hi0, lo1, hi1)
        };
        for p in 0..pairs {
          let r0_idx = 2 * p;
          let r1_idx = r0_idx + 1;
          let r0 = unsafe { vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add(r0_idx * stride + k))) };
          let r1 = if r1_idx < tile_rows {
            unsafe { vreinterpretq_s64_s8(vld1q_s8(x_codes.as_ptr().add(r1_idx * stride + k))) }
          } else {
            zero_s64
          };
          let x_lo = vreinterpretq_s8_s64(vzip1q_s64(r0, r1));
          let x_hi = vreinterpretq_s8_s64(vzip2q_s64(r0, r1));
          unsafe {
            std::arch::asm!(
              "smmla {acc0:v}.4s, {a0:v}.16b, {b00:v}.16b",
              "smmla {acc0:v}.4s, {a1:v}.16b, {b01:v}.16b",
              "smmla {acc1:v}.4s, {a0:v}.16b, {b10:v}.16b",
              "smmla {acc1:v}.4s, {a1:v}.16b, {b11:v}.16b",
              acc0 = inout(vreg) blk[p][0],
              acc1 = inout(vreg) blk[p][1],
              a0 = in(vreg) x_lo,
              a1 = in(vreg) x_hi,
              b00 = in(vreg) w_lo0,
              b01 = in(vreg) w_hi0,
              b10 = in(vreg) w_lo1,
              b11 = in(vreg) w_hi1,
              options(pure, nomem, nostack)
            );
          }
        }
      }
      let sw0 = unsafe { vcvt_f64_f32(vld1_f32(ws_ptr)) };
      let sw1 = unsafe { vcvt_f64_f32(vld1_f32(ws_ptr.add(2))) };
      ws_ptr = unsafe { ws_ptr.add(4) };

      for p in 0..pairs {
        let r0_idx = 2 * p;
        let r1_idx = r0_idx + 1;
        let sx0 = vdupq_n_f64(x_scales[r0_idx * blocks + b] as f64);
        let d0_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk[p][0])));
        let d1_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(blk[p][1])));
        acc_lo[p][0] = vaddq_f64(acc_lo[p][0], vmulq_f64(d0_lo, vmulq_f64(sx0, sw0)));
        acc_lo[p][1] = vaddq_f64(acc_lo[p][1], vmulq_f64(d1_lo, vmulq_f64(sx0, sw1)));
        if r1_idx < tile_rows {
          let sx1 = vdupq_n_f64(x_scales[r1_idx * blocks + b] as f64);
          let d0_hi = vcvtq_f64_s64(vmovl_high_s32(blk[p][0]));
          let d1_hi = vcvtq_f64_s64(vmovl_high_s32(blk[p][1]));
          acc_hi[p][0] = vaddq_f64(acc_hi[p][0], vmulq_f64(d0_hi, vmulq_f64(sx1, sw0)));
          acc_hi[p][1] = vaddq_f64(acc_hi[p][1], vmulq_f64(d1_hi, vmulq_f64(sx1, sw1)));
        }
      }
    }
    for p in 0..pairs {
      let r0 = 2 * p;
      let r1 = r0 + 1;
      unsafe {
        vst1_f32(out.add(r0 * ldc), vcvt_f32_f64(acc_lo[p][0]));
        vst1_f32(out.add(r0 * ldc + 2), vcvt_f32_f64(acc_lo[p][1]));
      }
      if r1 < tile_rows {
        unsafe {
          vst1_f32(out.add(r1 * ldc), vcvt_f32_f64(acc_hi[p][0]));
          vst1_f32(out.add(r1 * ldc + 2), vcvt_f32_f64(acc_hi[p][1]));
        }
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
    out: *mut f32,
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
        unsafe { *out.add(i * ldc + j) = val as f32 };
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
    out: *mut f32,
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
        unsafe { *out.add(i * ldc + j) = val as f32 };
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
    out: *mut f32,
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
        unsafe { *out.add(i * ldc + j) = val as f32 };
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
    for &(rows, dim_in, rows_out) in &[
      (8, 64, 8),
      (7, 64, 9),
      (9, 37, 6),
      (1, 5, 1),
      (13, 768, 30),
      (3, 3072, 5),
      (5, 130, 3),
      (29, 128, 37),
      (12, 768, 64),
      (12, 64, 1),
      (25, 64, 1),
      (2, 30_000, 150),
    ] {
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
    assert_eq!(&*w.sums, &[0, -63]);
    let mut out = vec![0.0f32; 2];
    gemm_i8(&[3.0, 4.0], &w, &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    let want = ((95 * 64 - 127 * 127) as f64
      * ((4.0f32 / 127.0) as f64 * (2.0f32 / 127.0) as f64)) as f32;
    assert_eq!(out[1], want);
    let mut short = vec![0.0f32; 3];
    assert!(gemm_i8(&[1.0; 2], &w, &mut short).is_err());
  }

  #[test]
  fn compact_i8_and_mmap_cache_round_trip_bit_identically() {
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let (dim, inner) = (64usize, 128usize);
    let mk = |rows: usize, cols: usize, s: &mut u64| -> Vec<f32> {
      let mut v = vec![0.0f32; rows * cols];
      fill(s, &mut v);
      v
    };
    let w_qkv = mk(3 * dim, dim, &mut seed);
    let w_out = mk(dim, dim, &mut seed);
    let w_fc11 = mk(inner, dim, &mut seed);
    let w_fc12 = mk(inner, dim, &mut seed);
    let w_fc2 = mk(dim, inner, &mut seed);

    let full_qkv = QuantizedMatrix::quantize(&w_qkv, 3 * dim, dim).unwrap();
    let compact_qkv = QuantizedMatrix::quantize_compact(&w_qkv, 3 * dim, dim).unwrap();
    #[cfg(target_arch = "aarch64")]
    if kernel_present(Int8Isa::NeonI8mm) {
      assert!(
        compact_qkv.bytes() < full_qkv.bytes(),
        "compact i8mm ({} B) must drop redundant unpacked copy vs full ({} B)",
        compact_qkv.bytes(),
        full_qkv.bytes()
      );
    }

    // Verify bit-identity across ALL tail row counts (1, 2, 3, 4, 5, 14)!
    for rows in [1usize, 2, 3, 4, 5, 14] {
      let mut x = vec![0.0f32; rows * dim];
      fill(&mut seed, &mut x);
      let mut want = vec![0.0f32; rows * 3 * dim];
      let mut got = vec![0.0f32; rows * 3 * dim];
      gemm_i8_under(Int8Isa::Portable, &x, &full_qkv, &mut want).unwrap();
      gemm_i8(&x, &compact_qkv, &mut got).unwrap();
      assert_eq!(bits(&got), bits(&want), "compact i8 diverged at rows={rows}");
    }

    // Persist and zero-copy mmap reload a full Int8Layer!
    let layer = Int8Layer {
      wqkv: compact_qkv,
      out_proj: QuantizedMatrix::quantize_compact(&w_out, dim, dim).unwrap(),
      fc11: QuantizedMatrix::quantize_compact(&w_fc11, inner, dim).unwrap(),
      fc12: QuantizedMatrix::quantize_compact(&w_fc12, inner, dim).unwrap(),
      fc2: QuantizedMatrix::quantize_compact(&w_fc2, dim, inner).unwrap(),
    };
    let path = std::env::temp_dir().join(format!("vorpal-q8-cache-{}.bin", std::process::id()));
    let ident = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00u128;
    save_int8_cache(&path, ident, dim, inner, std::slice::from_ref(&layer)).unwrap();
    let loaded = load_int8_cache(&path, ident, 1, dim, inner).expect("zero-copy cache loads");
    assert_eq!(loaded.len(), 1);
    assert!(load_int8_cache(&path, ident ^ 1, 1, dim, inner).is_none(), "stale identity must miss");

    let mut x = vec![0.0f32; 7 * dim];
    fill(&mut seed, &mut x);
    let mut mem_out = vec![0.0f32; 7 * inner];
    let mut mmap_out = vec![0.0f32; 7 * inner];
    gemm_i8(&x, &layer.fc11, &mut mem_out).unwrap();
    gemm_i8(&x, &loaded[0].fc11, &mut mmap_out).unwrap();
    assert_eq!(bits(&mem_out), bits(&mmap_out), "mmap cached i8 diverged from in-memory");
    let _ = fs::remove_file(&path);
  }

  #[test]
  fn compact_matrix_runs_exactly_or_refuses_under_every_present_kernel() {
    let mut seed = 0x0C0A_11AC_7E57_0001u64;
    let dim_in = 64usize;
    let ragged = [1usize, 2, 13]
      .into_iter()
      .flat_map(|rows| [1usize, 2, 3, 5, 15].map(|rows_out| (rows, rows_out)));
    for (rows, rows_out) in std::iter::once((4usize, 20usize)).chain(ragged) {
      let shape = format!("{rows}×{dim_in}×{rows_out}");
      let mut x = vec![0.0f32; rows * dim_in];
      let mut wf = vec![0.0f32; rows_out * dim_in];
      fill(&mut seed, &mut x);
      fill(&mut seed, &mut wf);
      let full = QuantizedMatrix::quantize(&wf, rows_out, dim_in).unwrap();
      let compact = QuantizedMatrix::quantize_compact(&wf, rows_out, dim_in).unwrap();
      let want = reference(&x, &full);

      let mut got = vec![f32::NAN; rows * rows_out];
      gemm_i8(&x, &compact, &mut got).unwrap();
      assert_eq!(bits(&got), bits(&want), "detected kernel on the compact {shape} matrix");

      for isa in present_kernels() {
        let mut got = vec![f32::NAN; rows * rows_out];
        match gemm_i8_under(isa, &x, &compact, &mut got) {
          Ok(()) => assert_eq!(bits(&got), bits(&want), "{isa:?} on the compact {shape} matrix"),
          Err(_) => assert_ne!(isa, detect(), "the detected kernel must run its compact {shape} matrix"),
        }
      }
      let mut got = vec![f32::NAN; rows * rows_out];
      let portable = gemm_i8_under(Int8Isa::Portable, &x, &compact, &mut got);
      if compact.codes.is_empty() {
        assert!(
          portable.is_err(),
          "the portable kernel reads only the unpacked codes this compact {shape} matrix dropped"
        );
      } else {
        portable.unwrap();
        assert_eq!(bits(&got), bits(&want), "portable on the compact {shape} matrix that kept its codes");
      }
    }
  }

  #[test]
  fn every_present_kernel_runs_a_cache_reloaded_full_layer_bit_identically() {
    let mut seed = 0x5AE2_CAC4_E000_0003u64;
    // Ragged shapes: 120/40/72 output rows end mid-SME2 panel; fc2's 72 inputs end mid-block.
    let (dim, inner) = (40usize, 72usize);
    let mut mk = |rows: usize, cols: usize| {
      let mut v = vec![0.0f32; rows * cols];
      fill(&mut seed, &mut v);
      QuantizedMatrix::quantize(&v, rows, cols).unwrap()
    };
    let layer = Int8Layer {
      wqkv: mk(3 * dim, dim),
      out_proj: mk(dim, dim),
      fc11: mk(inner, dim),
      fc12: mk(inner, dim),
      fc2: mk(dim, inner),
    };
    let path =
      std::env::temp_dir().join(format!("vorpal-q8-cache-full-{}.bin", std::process::id()));
    let ident = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100u128;
    save_int8_cache(&path, ident, dim, inner, std::slice::from_ref(&layer)).unwrap();
    let loaded = load_int8_cache(&path, ident, 1, dim, inner);
    let _ = fs::remove_file(&path);
    let loaded = loaded.expect("full-layer cache loads");

    let pick: [fn(&Int8Layer) -> &QuantizedMatrix; 5] =
      [|l| &l.wqkv, |l| &l.out_proj, |l| &l.fc11, |l| &l.fc12, |l| &l.fc2];
    for rows in [1usize, 12, 13, 25] {
      for get in pick {
        let (mem, mapped) = (get(&layer), get(&loaded[0]));
        let mut x = vec![0.0f32; rows * mem.cols()];
        fill(&mut seed, &mut x);
        let want = reference(&x, mem);
        for isa in present_kernels() {
          let mut got = vec![f32::NAN; rows * mem.rows()];
          gemm_i8_under(isa, &x, mapped, &mut got).unwrap();
          assert_eq!(
            bits(&got),
            bits(&want),
            "{isa:?} on the reloaded {}×{} matrix, {rows} rows",
            mem.rows(),
            mem.cols()
          );
        }
      }
    }
  }
}
