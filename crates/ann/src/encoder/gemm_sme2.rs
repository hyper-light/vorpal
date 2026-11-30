//! Runtime-dispatched Apple Silicon / ARMv9 SME2 `SMOPA` INT8 GEMM backend.
//!
//! Compiled only when the host C compiler accepts `-march=armv8.6-a+sme+sme2`
//! (`crates/ann/build.rs`), and gated at runtime via `sysctlbyname("hw.optional.arm.FEAT_SME2")`
//! plus streaming vector length `svcntb() == 64` (512-bit SME2 tiles, 16×16 i32).
//! Non-SME2 ARM64 and x86-64 builds compile out the FFI cleanly and report `is_available() == false`.

use std::sync::OnceLock;

use super::gemm_i8::Q8_BLOCK;

/// Expected streaming vector length in bytes for 16×16 `SMOPA` `i32` ZA tiles.
#[cfg(vorpal_has_sme2)]
const SME2_SVLB: u64 = 64;

#[cfg(vorpal_has_sme2)]
unsafe extern "C" {
  fn vorpal_sme2_svcntb() -> u64;
  fn vorpal_sme2_q8b32_12x16_panels(
    a_packed: *const i8,
    x_scales: *const f32,
    b_packed: *const i8,
    b_scales: *const f32,
    blocks: usize,
    n_panels: usize,
    out: *mut f32,
    ldc: usize,
  );
  fn vorpal_sme2_q8b32_mx16_panels(
    a_packed: *const i8,
    x_scales: *const f32,
    tile_rows: usize,
    b_packed: *const i8,
    b_scales: *const f32,
    blocks: usize,
    n_panels: usize,
    out: *mut f32,
    ldc: usize,
  );
  fn vorpal_sme2_w8a8_32x32_pairs(
    a_p0: *const i8,
    a_p1: *const i8,
    x_scales: *const f32,
    b_packed: *const i8,
    b_scales: *const f32,
    k4_steps: usize,
    n_pairs: usize,
    out: *mut f32,
    ldc: usize,
  );
  #[cfg(any(test, not(target_os = "macos")))]
  fn vorpal_pack_f32_to_f16_strip32(src: *const f32, m_rem: usize, k: usize, dst: *mut u16);
  #[cfg(any(test, not(target_os = "macos")))]
  fn vorpal_pack_f16_panel32(src: *const u16, n_rem: usize, k: usize, dst: *mut u16);
  #[cfg(any(test, not(target_os = "macos")))]
  fn vorpal_sme2_f16f32_shard(
    a_strips: *const u16,
    b_panels: *const u16,
    k2_steps: usize,
    rows: usize,
    n_cols: usize,
    out: *mut f32,
    ldc: usize,
  );
}

/// Whether this process has both compiled SME2 kernels and runtime CPU support
/// (`hw.optional.arm.FEAT_SME2 == 1` and 512-bit streaming vector length `svcntb() == 64`).
pub fn is_available() -> bool {
  static AVAILABLE: OnceLock<bool> = OnceLock::new();
  *AVAILABLE.get_or_init(detect_runtime)
}

/// Whether runtime CPU supports SME2 FP16×FP16 → FP32 outer-product (`FMOPA` `za32_f16`).
/// Compiled where `forward.rs` dispatches the SME2 F16 path (SME2 builds off macOS) and in
/// SME2 test builds.
#[cfg(all(vorpal_has_sme2, any(test, not(target_os = "macos"))))]
pub fn is_f16f32_available() -> bool {
  static AVAILABLE: OnceLock<bool> = OnceLock::new();
  *AVAILABLE.get_or_init(detect_f16f32_runtime)
}

#[cfg(all(vorpal_has_sme2, test, target_os = "macos", target_arch = "aarch64"))]
fn detect_f16f32_runtime() -> bool {
  is_available() && sysctl_u32("hw.optional.arm.SME_F16F32").is_some_and(|v| v != 0)
}

#[cfg(all(
  vorpal_has_sme2,
  any(test, not(target_os = "macos")),
  not(all(test, target_os = "macos", target_arch = "aarch64"))
))]
fn detect_f16f32_runtime() -> bool {
  false
}

#[cfg(all(vorpal_has_sme2, target_os = "macos", target_arch = "aarch64"))]
fn detect_runtime() -> bool {
  if !sysctl_u32("hw.optional.arm.FEAT_SME2").is_some_and(|v| v != 0) {
    return false;
  }
  // SAFETY: `FEAT_SME2` was verified non-zero by the kernel above.
  unsafe { vorpal_sme2_svcntb() == SME2_SVLB }
}

#[cfg(not(all(vorpal_has_sme2, target_os = "macos", target_arch = "aarch64")))]
fn detect_runtime() -> bool {
  false
}

/// Pack `count` rows (`1..=16`) of row-major `Q8_BLOCK=32` int8 codes into one contiguous
/// SME2 `SMOPA` panel `[blocks][8][64]` (`[row][4 consecutive K-bytes]`), zero-padding
/// rows `count..16`.
#[cfg_attr(not(vorpal_has_sme2), allow(dead_code))]
pub(super) fn pack_strip_16(src: &[i8], count: usize, blocks: usize, dst: &mut Vec<i8>) {
  debug_assert!(count <= 16);
  let stride = blocks * Q8_BLOCK;
  let need = blocks * 512;
  dst.clear();
  dst.resize(need, 0);
  for b in 0..blocks {
    let blk_off = b * Q8_BLOCK;
    let dst_blk = &mut dst[b * 512..(b + 1) * 512];
    for r in 0..count {
      let row = &src[r * stride + blk_off..r * stride + blk_off + Q8_BLOCK];
      for k4 in 0..8 {
        let s = k4 * 4;
        let d = k4 * 64 + r * 4;
        dst_blk[d..d + 4].copy_from_slice(&row[s..s + 4]);
      }
    }
  }
}

/// Pack `n_panels * 16` weight rows and their per-block `f32` scales into SME2 `SMOPA`
/// 16-column panels (`[panel][blocks][8][64]` codes, `[panel][blocks][16]` scales).
#[cfg_attr(not(vorpal_has_sme2), allow(dead_code))]
pub(super) fn pack_b_panels_16(
  w_codes: &[i8],
  w_scales: &[f32],
  rows: usize,
  blocks: usize,
) -> (Vec<i8>, Vec<f32>) {
  let panels = rows / 16;
  if panels == 0 {
    return (Vec::new(), Vec::new());
  }
  let stride = blocks * Q8_BLOCK;
  let panel_c = blocks * 512;
  let panel_s = blocks * 16;
  let mut packed_c = vec![0i8; panels * panel_c];
  let mut packed_s = vec![0.0f32; panels * panel_s];
  for p in 0..panels {
    let base_row = p * 16;
    let dst_c = &mut packed_c[p * panel_c..(p + 1) * panel_c];
    let dst_s = &mut packed_s[p * panel_s..(p + 1) * panel_s];
    for b in 0..blocks {
      let blk_off = b * Q8_BLOCK;
      let cb = &mut dst_c[b * 512..(b + 1) * 512];
      let sb = &mut dst_s[b * 16..(b + 1) * 16];
      for r in 0..16 {
        let row = &w_codes[(base_row + r) * stride + blk_off..];
        for k4 in 0..8 {
          let s = k4 * 4;
          let d = k4 * 64 + r * 4;
          cb[d..d + 4].copy_from_slice(&row[s..s + 4]);
        }
        sb[r] = w_scales[(base_row + r) * blocks + b];
      }
    }
  }
  (packed_c, packed_s)
}

/// Parameters for [`run_q8b32_panels`] so callers cannot swap identically typed extents.
#[cfg(vorpal_has_sme2)]
pub(super) struct Q8b32PanelsArgs<'a> {
  pub x_codes: &'a [i8],
  pub x_scales: &'a [f32],
  pub b_packed: &'a [i8],
  pub b_scales: &'a [f32],
  pub blocks: usize,
  pub rows: usize,
  pub n_panels: usize,
  pub out: *mut f32,
  pub ldc: usize,
}

/// Execute exact bit-identical `Q8_BLOCK=32` `SME2 SMOPA` over `rows` rows × `n_panels * 16`
/// packed weight columns, writing `out[0..rows, 0..n_panels*16]` with row stride `ldc`.
///
/// # Safety
/// Caller must verify `is_available()` is true and `args.out` has valid exclusive storage for
/// `args.rows` rows of stride `args.ldc` covering `args.n_panels * 16` columns.
#[cfg(vorpal_has_sme2)]
pub(super) unsafe fn run_q8b32_panels(args: Q8b32PanelsArgs<'_>) {
  let Q8b32PanelsArgs {
    x_codes,
    x_scales,
    b_packed,
    b_scales,
    blocks,
    rows,
    n_panels,
    out,
    ldc,
  } = args;
  let stride = blocks * Q8_BLOCK;
  let mut a_buf = Vec::with_capacity(blocks * 512);
  let mut r0 = 0usize;
  while r0 < rows {
    let count = (rows - r0).min(12);
    pack_strip_16(&x_codes[r0 * stride..(r0 + count) * stride], count, blocks, &mut a_buf);
    let xs = &x_scales[r0 * blocks..(r0 + count) * blocks];
    let dst = unsafe { out.add(r0 * ldc) };
    if count == 12 {
      // SAFETY: `is_available()` verified by caller; buffers match exact panel dimensions.
      unsafe {
        vorpal_sme2_q8b32_12x16_panels(
          a_buf.as_ptr(),
          xs.as_ptr(),
          b_packed.as_ptr(),
          b_scales.as_ptr(),
          blocks,
          n_panels,
          dst,
          ldc,
        );
      }
    } else {
      // SAFETY: `count` is in 1..=11 and matches `xs` and `out`.
      unsafe {
        vorpal_sme2_q8b32_mx16_panels(
          a_buf.as_ptr(),
          xs.as_ptr(),
          count,
          b_packed.as_ptr(),
          b_scales.as_ptr(),
          blocks,
          n_panels,
          dst,
          ldc,
        );
      }
    }
    r0 += count;
  }
}

/// Borrowed row-major per-row int8 operand for full-K `W8A8` `SME2 SMOPA` GEMM.
#[cfg(vorpal_has_sme2)]
#[derive(Clone, Copy)]
pub struct W8MatrixRef<'a> {
  pub codes: &'a [i8],
  pub scales: &'a [f32],
  pub rows: usize,
  pub cols: usize,
}

/// Full-K per-row `W8A8` `SME2 SMOPA` GEMM (`out[x.rows × w.rows] = X · Wᵀ`) for
/// `x.rows % 32 == 0`, `w.rows % 32 == 0`, `x.cols == w.cols`, `x.cols % 4 == 0`
/// (4.89 TOPS on Apple M5 Max). Exposed for verified W8A8 workloads and parity tests;
/// `GemmPath::Throughput` stays on FP32 `cblas_sgemm` where 0.9999 cosine parity is required.
#[cfg(vorpal_has_sme2)]
pub fn gemm_w8a8_sme2(
  x: W8MatrixRef<'_>,
  w: W8MatrixRef<'_>,
  out: &mut [f32],
) -> Result<(), String> {
  if !is_available() {
    return Err("encoder: SME2 is not available on this CPU".to_string());
  }
  let (rows, cols, k) = (x.rows, w.rows, x.cols);
  if rows == 0
    || cols == 0
    || k == 0
    || w.cols != k
    || !k.is_multiple_of(4)
    || !rows.is_multiple_of(32)
    || !cols.is_multiple_of(32)
  {
    return Err("encoder: SME2 W8A8 requires rows%32==0, cols%32==0, k%4==0".to_string());
  }
  let shapes_agree = |x_cells: usize, w_cells: usize, out_cells: usize| {
    x.codes.len() == x_cells
      && x.scales.len() == rows
      && w.codes.len() == w_cells
      && w.scales.len() == cols
      && out.len() == out_cells
  };
  match (rows.checked_mul(k), cols.checked_mul(k), rows.checked_mul(cols)) {
    (Some(x_cells), Some(w_cells), Some(out_cells))
      if shapes_agree(x_cells, w_cells, out_cells) => {}
    _ => return Err("encoder: SME2 W8A8 operand shapes disagree".to_string()),
  }
  let k4_steps = k / 4;
  let panel_bytes = k4_steps * 64;
  let n_panels = cols / 16;
  let mut b_packed = vec![0i8; n_panels * panel_bytes];
  for p in 0..n_panels {
    let base = p * 16;
    let dst = &mut b_packed[p * panel_bytes..(p + 1) * panel_bytes];
    for r in 0..16 {
      let row = &w.codes[(base + r) * k..(base + r + 1) * k];
      for k4 in 0..k4_steps {
        dst[k4 * 64 + r * 4..k4 * 64 + r * 4 + 4].copy_from_slice(&row[k4 * 4..k4 * 4 + 4]);
      }
    }
  }
  let mut a0 = vec![0i8; panel_bytes];
  let mut a1 = vec![0i8; panel_bytes];
  for r0 in (0..rows).step_by(32) {
    for r in 0..16 {
      let row0 = &x.codes[(r0 + r) * k..(r0 + r + 1) * k];
      let row1 = &x.codes[(r0 + 16 + r) * k..(r0 + 16 + r + 1) * k];
      for k4 in 0..k4_steps {
        a0[k4 * 64 + r * 4..k4 * 64 + r * 4 + 4].copy_from_slice(&row0[k4 * 4..k4 * 4 + 4]);
        a1[k4 * 64 + r * 4..k4 * 64 + r * 4 + 4].copy_from_slice(&row1[k4 * 4..k4 * 4 + 4]);
      }
    }
    // SAFETY: shapes validated above and `is_available()` checked.
    unsafe {
      vorpal_sme2_w8a8_32x32_pairs(
        a0.as_ptr(),
        a1.as_ptr(),
        x.scales[r0..r0 + 32].as_ptr(),
        b_packed.as_ptr(),
        w.scales.as_ptr(),
        k4_steps,
        cols / 32,
        out[r0 * cols..].as_mut_ptr(),
        cols,
      );
    }
  }
  Ok(())
}

/// Pack raw little-endian IEEE-754 binary16 weights `[rows_out × k]` (even `k`) into
/// 32-col SME2 `FMOPA` panels `[ceil(rows_out/32)][k/2][64]` `u16` in parallel.
#[cfg(all(vorpal_has_sme2, any(test, not(target_os = "macos"))))]
pub(super) fn pack_f16_panels_32(
  raw_f16: &[u8],
  rows_out: usize,
  k: usize,
  dst: &mut Vec<u16>,
) {
  use rayon::prelude::*;
  debug_assert_eq!(k % 2, 0);
  debug_assert_eq!(raw_f16.len(), rows_out * k * 2);
  let n_tiles = rows_out.div_ceil(32);
  let panel_elems = (k / 2) * 64;
  dst.resize(n_tiles * panel_elems, 0);
  let aligned = (raw_f16.as_ptr() as usize).is_multiple_of(2);
  let pack_one = |nt: usize, panel: &mut [u16]| {
    let col0 = nt * 32;
    let n_rem = (rows_out - col0).min(32);
    let src_bytes = &raw_f16[col0 * k * 2..(col0 + n_rem) * k * 2];
    if aligned {
      // SAFETY: `raw_f16` is 2-byte aligned, little-endian (aarch64), and covers `n_rem * k` u16s.
      unsafe {
        vorpal_pack_f16_panel32(src_bytes.as_ptr().cast::<u16>(), n_rem, k, panel.as_mut_ptr());
      }
    } else {
      let mut tmp: Vec<u16> = Vec::with_capacity(n_rem * k);
      for pair in src_bytes.chunks_exact(2) {
        tmp.push(u16::from_le_bytes([pair[0], pair[1]]));
      }
      // SAFETY: `tmp` holds `n_rem * k` little-endian f16 bit patterns.
      unsafe {
        vorpal_pack_f16_panel32(tmp.as_ptr(), n_rem, k, panel.as_mut_ptr());
      }
    }
  };
  if n_tiles <= 4 {
    for (nt, panel) in dst.chunks_exact_mut(panel_elems).enumerate() {
      pack_one(nt, panel);
    }
  } else {
    dst
      .par_chunks_exact_mut(panel_elems)
      .enumerate()
      .for_each(|(nt, panel)| pack_one(nt, panel));
  }
}

/// Concurrent SME2 matrix units on this host. Apple silicon shares one SME unit among
/// the cores of a cluster (cores sharing an L2), so this is the L2 cluster count summed
/// over performance levels: `Σ hw.perflevel{i}.physicalcpu / hw.perflevel{i}.cpusperl2`.
#[cfg(all(vorpal_has_sme2, test, target_os = "macos", target_arch = "aarch64"))]
fn sme2_units() -> usize {
  static UNITS: OnceLock<usize> = OnceLock::new();
  *UNITS.get_or_init(|| {
    let levels = sysctl_u32("hw.nperflevels").unwrap_or(1);
    let clusters: u32 = (0..levels)
      .filter_map(|lvl| {
        let cores = sysctl_u32(&format!("hw.perflevel{lvl}.physicalcpu"))?;
        let per_l2 = sysctl_u32(&format!("hw.perflevel{lvl}.cpusperl2"))?;
        (per_l2 > 0).then(|| cores.div_ceil(per_l2))
      })
      .sum();
    (clusters as usize).max(1)
  })
}

#[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
fn sme2_units() -> usize {
  1
}

#[cfg(all(vorpal_has_sme2, target_os = "macos", target_arch = "aarch64"))]
fn sysctl_u32(name: &str) -> Option<u32> {
  unsafe extern "C" {
    fn sysctlbyname(
      name: *const std::ffi::c_char,
      oldp: *mut std::ffi::c_void,
      oldlenp: *mut usize,
      newp: *mut std::ffi::c_void,
      newlen: usize,
    ) -> std::ffi::c_int;
  }
  let name = std::ffi::CString::new(name).ok()?;
  let mut val: u32 = 0;
  let mut len = std::mem::size_of::<u32>();
  // SAFETY: `name` is NUL-terminated; `val` and `len` are valid locals for read-only sysctl.
  let rc = unsafe {
    sysctlbyname(
      name.as_ptr(),
      (&mut val as *mut u32).cast(),
      &mut len,
      std::ptr::null_mut(),
      0,
    )
  };
  (rc == 0 && len == std::mem::size_of::<u32>()).then_some(val)
}

/// Execute 4-ZA-tile (`32×32`) SME2 `FMOPA` FP16×FP16 → FP32 (`out[rows × rows_out] = X · Wᵀ`)
/// against pre-packed 32-col F16 weight panels (`pack_f16_panels_32`).
///
/// Rows split into one contiguous shard of 32-row strips per SME2 unit ([`sme2_units`]);
/// each shard packs its strips and runs them inside a single streaming-mode entry.
/// Every output element accumulates in strictly ascending `k` order (step 2) inside one
/// `za32` tile, making the output 100% bitwise deterministic across any shard or Rayon
/// thread count.
#[cfg(all(vorpal_has_sme2, any(test, not(target_os = "macos"))))]
pub(super) fn gemm_f16f32_sme2_packed(
  x: &[f32],
  dim_in: usize,
  b_panels: &[u16],
  rows_out: usize,
  rows: usize,
  out: &mut [f32],
) {
  use rayon::prelude::*;
  debug_assert!(is_f16f32_available());
  debug_assert_eq!(dim_in % 2, 0);
  let k2_steps = dim_in / 2;
  let strip_elems = k2_steps * 64;
  let m_strips = rows.div_ceil(32);
  let shards = sme2_units().min(m_strips).max(1);
  let shard_rows = m_strips.div_ceil(shards) * 32;
  let run_shard = |shard_idx: usize, out_shard: &mut [f32]| {
    let r0 = shard_idx * shard_rows;
    let shard_len = out_shard.len() / rows_out;
    let strips = shard_len.div_ceil(32);
    thread_local! {
      static A_PACK: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    A_PACK.with(|cell| {
      let mut a_buf = cell.borrow_mut();
      if a_buf.len() < strips * strip_elems {
        a_buf.resize(strips * strip_elems, 0);
      }
      for s in 0..strips {
        let m_rem = (shard_len - s * 32).min(32);
        // SAFETY: rows `r0 + s*32 .. + m_rem` lie inside `x` (`rows * dim_in` f32s) and strip
        // `s` of `a_buf` holds `k2_steps * 64` u16s.
        unsafe {
          vorpal_pack_f32_to_f16_strip32(
            x.as_ptr().add((r0 + s * 32) * dim_in),
            m_rem,
            dim_in,
            a_buf.as_mut_ptr().add(s * strip_elems),
          );
        }
      }
      // SAFETY: `a_buf` holds `strips` packed strips; `b_panels` covers `ceil(rows_out/32)`
      // panels; `out_shard` has `shard_len * rows_out` f32s exclusively borrowed by this shard.
      unsafe {
        vorpal_sme2_f16f32_shard(
          a_buf.as_ptr(),
          b_panels.as_ptr(),
          k2_steps,
          shard_len,
          rows_out,
          out_shard.as_mut_ptr(),
          rows_out,
        );
      }
    });
  };
  if shards == 1 {
    run_shard(0, out);
  } else {
    out
      .par_chunks_mut(shard_rows * rows_out)
      .enumerate()
      .for_each(|(shard_idx, out_shard)| run_shard(shard_idx, out_shard));
  }
}

#[cfg(test)]
mod tests {
  #[cfg(vorpal_has_sme2)]
  use super::*;

  /// Exact IEEE binary16 bits for a nonzero normal `f32` that binary16 represents exactly.
  #[cfg(vorpal_has_sme2)]
  fn exact_f16_bits(v: f32) -> u16 {
    if v == 0.0 {
      return 0;
    }
    let b = v.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp) && b & 0x1fff == 0, "{v} is not exact in binary16");
    (((b >> 16) & 0x8000) as u16) | ((exp as u16) << 10) | (((b >> 13) & 0x3ff) as u16)
  }

  #[test]
  fn sme2_f16_sharded_gemm_is_exact_and_thread_count_invariant_when_present() {
    #[cfg(vorpal_has_sme2)]
    {
      if !is_f16f32_available() {
        return;
      }
      // 209 rows = 6 full strips + a 17-row tail across several shards; 72 output columns
      // end in a ragged 8-column tile. Operands are n/64 (exact in binary16) and every
      // partial sum is a multiple of 2^-12 below 2^6, so f32 accumulation is exact in any
      // order and an i64 dot product is an independent oracle.
      let (rows, rows_out, dim_in) = (209usize, 72usize, 64usize);
      let mut seed = 0x0F16_5A4D_2026_1130u64;
      let mut next = || -> i64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % 129) as i64 - 64
      };
      let xn: Vec<i64> = (0..rows * dim_in).map(|_| next()).collect();
      let wn: Vec<i64> = (0..rows_out * dim_in).map(|_| next()).collect();
      let x: Vec<f32> = xn.iter().map(|&n| n as f32 / 64.0).collect();
      let raw: Vec<u8> = wn
        .iter()
        .flat_map(|&n| exact_f16_bits(n as f32 / 64.0).to_le_bytes())
        .collect();
      let mut panels = Vec::new();
      pack_f16_panels_32(&raw, rows_out, dim_in, &mut panels);

      let run = |threads: usize| -> Vec<f32> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let mut out = vec![f32::NAN; rows * rows_out];
        pool.install(|| gemm_f16f32_sme2_packed(&x, dim_in, &panels, rows_out, rows, &mut out));
        out
      };
      let single = run(1);
      let wide = run(rayon::current_num_threads().max(4));
      for r in 0..rows {
        for c in 0..rows_out {
          let dot: i64 = (0..dim_in).map(|t| xn[r * dim_in + t] * wn[c * dim_in + t]).sum();
          let want = dot as f32 / 4096.0;
          let at = r * rows_out + c;
          assert_eq!(single[at].to_bits(), want.to_bits(), "1-thread ({r}, {c})");
          assert_eq!(wide[at].to_bits(), want.to_bits(), "N-thread ({r}, {c})");
        }
      }
    }
  }

  #[test]
  fn sme2_w8a8_rejects_shapes_whose_cell_counts_overflow_when_present() {
    #[cfg(vorpal_has_sme2)]
    {
      if !is_available() {
        return;
      }
      let huge = 1usize << (usize::BITS - 2);
      let w_codes = vec![0i8; 32 * 4];
      let w_scales = vec![0.0f32; 32];
      let res = gemm_w8a8_sme2(
        W8MatrixRef { codes: &[], scales: &[], rows: huge, cols: 4 },
        W8MatrixRef { codes: &w_codes, scales: &w_scales, rows: 32, cols: 4 },
        &mut [],
      );
      assert!(res.is_err(), "rows × k overflowing usize must be a shape error");
    }
  }

  #[test]
  fn sme2_w8a8_matches_exact_scalar_i64_reference_when_present() {
    #[cfg(vorpal_has_sme2)]
    {
      if !is_available() {
        return;
      }
      let (rows, cols, k) = (64usize, 64usize, 128usize);
      let mut seed = 0x5AE2_1234_ABCD_9999u64;
      let next_i8 = |s: &mut u64| -> i8 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 56) as i8).clamp(-127, 127)
      };
      let next_scale = |s: &mut u64| -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*s >> 40) as f32 / (1u64 << 24) as f32) + 0.1) * 0.05
      };
      let x_codes: Vec<i8> = (0..rows * k).map(|_| next_i8(&mut seed)).collect();
      let w_codes: Vec<i8> = (0..cols * k).map(|_| next_i8(&mut seed)).collect();
      let x_scales: Vec<f32> = (0..rows).map(|_| next_scale(&mut seed)).collect();
      let w_scales: Vec<f32> = (0..cols).map(|_| next_scale(&mut seed)).collect();

      let mut got = vec![0.0f32; rows * cols];
      gemm_w8a8_sme2(
        W8MatrixRef { codes: &x_codes, scales: &x_scales, rows, cols: k },
        W8MatrixRef { codes: &w_codes, scales: &w_scales, rows: cols, cols: k },
        &mut got,
      )
      .unwrap();

      for r in 0..rows {
        for c in 0..cols {
          let dot: i64 = (0..k)
            .map(|t| x_codes[r * k + t] as i64 * w_codes[c * k + t] as i64)
            .sum();
          let want = (dot as f32) * (x_scales[r] * w_scales[c]);
          assert_eq!(
            got[r * cols + c].to_bits(),
            want.to_bits(),
            "SME2 W8A8 bit mismatch at ({r}, {c}): got {} vs want {}",
            got[r * cols + c],
            want
          );
        }
      }
    }
  }
}
