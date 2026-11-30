//! Deterministic randomized SVD of a sparse SYMMETRIC matrix (the PPMI matrix): the
//! Halko–Martinsson–Tropp randomized range finder (SIAM Rev. 2011, arXiv:0909.4061)
//! with power iterations, a modified-Gram-Schmidt QR, and an exact cyclic-Jacobi
//! eigensolver on the small projected matrix. For a symmetric matrix the SVD is the
//! eigendecomposition up to signs: singular values are |λ|, so the top-d factors are
//! the top-d eigenpairs by |λ|.
//!
//! Determinism is structural, not hoped for (the design doc's "MKL-class pitfall made
//! structurally impossible"):
//! - the Gaussian test matrix comes from a seeded xorshift + Box–Muller — no ambient
//!   randomness;
//! - every parallel reduction is FIXED-ORDER: dot products and matrix applications sum
//!   serially within fixed 4096-element blocks and then serially across block results,
//!   so the float rounding tree is a pure function of the data at any thread count;
//! - the Jacobi sweeps visit (p, q) in row-cyclic order and terminate on a
//!   machine-epsilon criterion (no iteration-count tunable): stop when the off-diagonal
//!   mass no longer strictly decreases or falls under `ε · initial mass`.
//!
//! Errors, never panics: non-finite inputs, degenerate shapes, and non-convergence all
//! return typed errors — the caller states the lexical fallback.

use rayon::prelude::*;
use vorpal_mem::{AccessPattern, ScratchMmap};

use crate::Rng;

/// Where the range finder keeps its two n×k working blocks. Training always passes
/// `Scratch` (kernel-scale blocks are ~2.8 GB EACH; the pager carries them and
/// anonymous RSS stays bounded — small corpora's files never leave page cache and are
/// deleted on success, so one code path serves every scale). `InRam` serves tests and
/// small ad-hoc callers; the two are bit-identical, pinned by the workspace oracle.
pub enum FactorWorkspace<'a> {
  InRam,
  Scratch { dir: &'a std::path::Path },
}

/// One n×k f32 working block over either backing, with a logical length (scratch
/// files never shrink; truncation is bookkeeping).
struct FactorBlock {
  storage: FactorStorage,
  len: usize,
}

enum FactorStorage {
  Ram(Vec<f32>),
  Scratch(ScratchMmap),
}

impl FactorBlock {
  fn new(len: usize, workspace: &FactorWorkspace, index: usize) -> Result<Self, String> {
    let storage = match workspace {
      FactorWorkspace::InRam => FactorStorage::Ram(vec![0.0f32; len]),
      FactorWorkspace::Scratch { dir } => {
        let path = dir.join(format!("rsvd-block-{index}.scratch"));
        let scratch =
          ScratchMmap::create(&path, (len * std::mem::size_of::<f32>()).max(1), AccessPattern::Random)
            .map_err(|e| format!("creating factor scratch {}: {e}", path.display()))?;
        FactorStorage::Scratch(scratch)
      }
    };
    Ok(FactorBlock { storage, len })
  }

  fn as_slice(&self) -> &[f32] {
    match &self.storage {
      FactorStorage::Ram(vec) => &vec[..self.len],
      FactorStorage::Scratch(scratch) => {
        &bytemuck::cast_slice(scratch.as_bytes())[..self.len]
      }
    }
  }

  fn as_mut_slice(&mut self) -> &mut [f32] {
    let len = self.len;
    match &mut self.storage {
      FactorStorage::Ram(vec) => &mut vec[..len],
      FactorStorage::Scratch(scratch) => {
        &mut bytemuck::cast_slice_mut(scratch.as_mut_bytes())[..len]
      }
    }
  }

  fn truncate(&mut self, len: usize) {
    if len < self.len {
      self.len = len;
      if let FactorStorage::Ram(vec) = &mut self.storage {
        vec.truncate(len);
      }
    }
  }

  /// Success-path cleanup: scratch files are removed; RAM just drops. (Error paths
  /// leave scratch files to the owner's start-up sweep — the scratch lifecycle law.)
  fn delete(self) -> Result<(), String> {
    match self.storage {
      FactorStorage::Ram(_) => Ok(()),
      FactorStorage::Scratch(scratch) => scratch
        .delete()
        .map_err(|e| format!("removing factor scratch: {e}")),
    }
  }
}

/// Fixed reduction block: partial sums are computed inside blocks of this many elements
/// and combined serially across blocks. The VALUE only shapes the rounding tree (any
/// fixed value is equally deterministic); 4096 keeps blocks cache-resident.
const REDUCTION_BLOCK: usize = 4096;

/// HMT oversampling: the range finder samples `d + OVERSAMPLE` directions. Cited
/// constant — "an oversampling parameter of 5 or 10 is sufficient" (HMT 2011, §1.4).
pub const OVERSAMPLE: usize = 10;

/// HMT power iterations: q = 2 subspace iterations sharpen the spectrum enough for
/// slowly-decaying spectra (HMT 2011, Algorithm 4.4 discussion; q ∈ {1, 2} standard).
pub const POWER_ITERATIONS: usize = 2;

/// A sparse symmetric matrix in CSR form, materialized with BOTH triangles so row
/// application is one contiguous pass. Built from upper-triangle triples.
pub struct SymmetricCsr {
  n: usize,
  row_starts: Vec<usize>,
  columns: Vec<u32>,
  values: Vec<f32>,
}

impl SymmetricCsr {
  /// Build from a RE-STREAMABLE ascending upper-triangle source `(i, j, value)` with
  /// `i ≤ j`: pass 1 sizes every row, pass 2 fills — nothing materializes beyond the
  /// CSR itself, which is what lets kernel/Meta-scale PPMI streams (external counts →
  /// [`crate::learned::PpmiStream`]) build without a triples vector. The closure is
  /// invoked twice and must yield the identical sequence (the spill merge is
  /// deterministic; the equality oracle pins it). Duplicates and non-finite values are
  /// rejected.
  pub fn from_pair_stream<F, I>(n: usize, stream: F) -> Result<Self, String>
  where
    F: Fn() -> Result<I, String>,
    I: Iterator<Item = Result<(u32, u32, f64), String>>,
  {
    let mut counts = vec![0usize; n];
    for item in stream()? {
      let (i, j, value) = item?;
      if (i as usize) >= n || (j as usize) >= n || i > j {
        return Err(format!("triple ({i}, {j}) out of range for n = {n}"));
      }
      if !value.is_finite() {
        return Err(format!("non-finite matrix value at ({i}, {j})"));
      }
      counts[i as usize] += 1;
      if i != j {
        counts[j as usize] += 1;
      }
    }
    let mut row_starts = vec![0usize; n + 1];
    for row in 0..n {
      row_starts[row + 1] = row_starts[row] + counts[row];
    }
    let nnz = row_starts[n];
    let mut columns = vec![0u32; nnz];
    let mut values = vec![0.0f32; nnz];
    let mut cursor = row_starts.clone();
    // Pairs arrive sorted by (i, j); inserting the mirrored entries through per-row
    // cursors keeps every row's column list sorted (verified below).
    for item in stream()? {
      let (i, j, value) = item?;
      let slot = *cursor
        .get(i as usize)
        .ok_or_else(|| format!("row {i} out of range on the second pass"))?;
      if slot >= nnz && nnz > 0 {
        return Err("second stream pass yielded more entries than the first".to_string());
      }
      columns[slot] = j;
      values[slot] = value as f32;
      cursor[i as usize] += 1;
      if i != j {
        let slot = cursor[j as usize];
        columns[slot] = i;
        values[slot] = value as f32;
        cursor[j as usize] += 1;
      }
    }
    for row in 0..n {
      if cursor[row] != row_starts[row + 1] {
        return Err(format!(
          "second stream pass disagreed with the first at row {row} (re-stream not identical)"
        ));
      }
      let slice = &columns[row_starts[row]..cursor[row]];
      if slice.windows(2).any(|w| w[0] >= w[1]) {
        return Err(format!(
          "row {row} columns not strictly increasing — duplicate or unsorted triples"
        ));
      }
    }
    Ok(Self {
      n,
      row_starts,
      columns,
      values,
    })
  }

  /// Build from pre-sized `row_counts` and a single pass of ascending upper-triangle
  /// `(i, j, value_f32)` triples — eliminates the duplicate k-way merge and duplicate
  /// `symmetric_pmi` evaluation during learned-model training. Rejects out-of-range,
  /// non-finite, unsorted, or count-mismatched streams.
  pub fn from_sized_triples<I>(n: usize, row_counts: &[usize], triples: I) -> Result<Self, String>
  where
    I: Iterator<Item = Result<(u32, u32, f32), String>>,
  {
    if row_counts.len() != n {
      return Err(format!(
        "row_counts length {} ≠ n = {n}",
        row_counts.len()
      ));
    }
    let mut row_starts = vec![0usize; n + 1];
    for row in 0..n {
      row_starts[row + 1] = row_starts[row] + row_counts[row];
    }
    let nnz = row_starts[n];
    let mut columns = vec![0u32; nnz];
    let mut values = vec![0.0f32; nnz];
    let mut cursor = row_starts.clone();
    for item in triples {
      let (i, j, value) = item?;
      if (i as usize) >= n || (j as usize) >= n || i > j {
        return Err(format!("triple ({i}, {j}) out of range for n = {n}"));
      }
      if !value.is_finite() {
        return Err(format!("non-finite matrix value at ({i}, {j})"));
      }
      let slot = cursor[i as usize];
      if slot >= row_starts[i as usize + 1] {
        return Err(format!("cached triples overflowed row {i}"));
      }
      columns[slot] = j;
      values[slot] = value;
      cursor[i as usize] += 1;
      if i != j {
        let slot = cursor[j as usize];
        if slot >= row_starts[j as usize + 1] {
          return Err(format!("cached triples overflowed mirrored row {j}"));
        }
        columns[slot] = i;
        values[slot] = value;
        cursor[j as usize] += 1;
      }
    }
    for row in 0..n {
      if cursor[row] != row_starts[row + 1] {
        return Err(format!(
          "cached triples disagreed with row_counts at row {row}"
        ));
      }
      let slice = &columns[row_starts[row]..cursor[row]];
      if slice.windows(2).any(|w| w[0] >= w[1]) {
        return Err(format!(
          "row {row} columns not strictly increasing — duplicate or unsorted triples"
        ));
      }
    }
    Ok(Self {
      n,
      row_starts,
      columns,
      values,
    })
  }

  /// [`SymmetricCsr::from_pair_stream`] over a materialized triple slice — the
  /// in-memory reference path, same construction code.
  pub fn from_upper_triples(n: usize, triples: &[(u32, u32, f64)]) -> Result<Self, String> {
    Self::from_pair_stream(n, || Ok(triples.iter().map(|&t| Ok(t))))
  }

  pub fn n(&self) -> usize {
    self.n
  }

  /// Stored entries (both triangles).
  pub fn nnz(&self) -> usize {
    self.row_starts.last().copied().unwrap_or(0)
  }

  /// `out = M · x_block` for `k` interleaved column vectors stored row-major
  /// (`x[row * k + column]`). Parallel over output rows; each output element is a
  /// serial sum over the row's nonzeros in CSR order — fixed-order by construction.
  fn apply(&self, x: &[f32], k: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), self.n * k);
    debug_assert_eq!(out.len(), self.n * k);
    out
      .par_chunks_mut(k)
      .enumerate()
      .for_each_init(
        || vec![0.0f64; k],
        |acc, (row, out_row)| {
          let start = self.row_starts[row];
          let end = self.row_starts[row + 1];
          if start == end {
            out_row.fill(0.0);
            return;
          }
          acc.fill(0.0);
          for slot in start..end {
            let column = self.columns[slot] as usize;
            let value = self.values[slot] as f64;
            let x_row = &x[column * k..column * k + k];
            for (a, &xv) in acc.iter_mut().zip(x_row) {
              *a += value * xv as f64;
            }
          }
          for (o, &a) in out_row.iter_mut().zip(acc.iter()) {
            *o = a as f32;
          }
        },
      );
  }
}

/// Serial chunk-order fold of per-chunk partial vectors — the ONE combine order every
/// parallel sweep below shares, so their bits are invariant to thread count and
/// scheduling on every machine.
fn fold_partials(partials: Vec<Vec<f64>>, width: usize) -> Vec<f64> {
  let mut totals = vec![0.0f64; width];
  for partial in &partials {
    for (total, part) in totals.iter_mut().zip(partial) {
      *total += part;
    }
  }
  totals
}

/// Pristine per-column self-products `‖col_l‖²` of the first `active` columns of a
/// row-major stride-`stride` block in ONE contiguous sweep — the rank test's
/// reference norms, captured before any update touches the block. f64 accumulation in
/// fixed [`REDUCTION_BLOCK`]-row chunks.
fn column_self_products(block: &[f32], stride: usize, active: usize) -> Vec<f64> {
  let partials: Vec<Vec<f64>> = block
    .par_chunks(REDUCTION_BLOCK * stride)
    .map(|rows| {
      let mut acc = vec![0.0f64; active];
      for row in rows.chunks_exact(stride) {
        for (slot, &value) in acc.iter_mut().zip(&row[..active]) {
          *slot += value as f64 * value as f64;
        }
      }
      acc
    })
    .collect();
  fold_partials(partials, active)
}

/// One MGS product pass for a pivot column over the first `active` columns of a
/// row-major stride-`stride` block: returns the (active − pivot) products
/// `[vⱼ·vⱼ, vⱼ·col_{j+1}, …]`. Every row contributes its contiguous
/// `row[pivot..active]` tail — no strided column extraction, no per-pair reductions:
/// the pivot's whole coefficient set costs one sweep. Fixed [`REDUCTION_BLOCK`]-row
/// chunks, partials folded in chunk order.
fn mgs_products(block: &[f32], stride: usize, active: usize, pivot: usize) -> Vec<f64> {
  let width = active - pivot;
  let partials: Vec<Vec<f64>> = block
    .par_chunks(REDUCTION_BLOCK * stride)
    .map(|rows| {
      let mut acc = vec![0.0f64; width];
      for row in rows.chunks_exact(stride) {
        let v = row[pivot] as f64;
        for (slot, &value) in acc.iter_mut().zip(&row[pivot..active]) {
          *slot += v * value as f64;
        }
      }
      acc
    })
    .collect();
  fold_partials(partials, width)
}

/// The MGS update for a kept pivot: every later active column sheds its projection on
/// the pivot (`col_l −= (vⱼ·col_l / vⱼ·vⱼ)·vⱼ` — coefficients arrive pre-divided) and
/// the pivot itself scales to unit length. Row-local arithmetic only, no reduction:
/// rows parallelize freely and the bits are thread-count-invariant by construction.
fn mgs_update(
  block: &mut [f32],
  stride: usize,
  active: usize,
  pivot: usize,
  coefficients: &[f64],
  inverse: f32,
) {
  block.par_chunks_mut(stride).for_each(|row| {
    let v = row[pivot];
    for (value, coefficient) in row[pivot + 1..active].iter_mut().zip(coefficients) {
      *value -= (coefficient * v as f64) as f32;
    }
    row[pivot] = v * inverse;
  });
}

/// One right-looking MGS sweep over the first `active` columns: each kept pivot
/// normalizes in place and immediately reduces every later active column in one
/// contiguous row sweep. Returns the kept slot list; performs NO compaction.
fn mgs_pass(block: &mut [f32], stride: usize, active: usize) -> Result<Vec<usize>, String> {
  let pristine = column_self_products(block, stride, active);
  let mut kept_slots: Vec<usize> = Vec::with_capacity(active);
  for (column, &pristine_squared) in pristine.iter().enumerate() {
    let products = mgs_products(block, stride, active, column);
    let squared = products[0];
    let original = pristine_squared.sqrt();
    let norm = squared.sqrt();
    if !norm.is_finite() || !original.is_finite() {
      return Err(format!("non-finite column {column} during orthonormalization"));
    }
    if norm == 0.0 || norm <= original * f32::EPSILON as f64 {
      continue; // dependent direction — drop it, keep scanning the rest
    }
    let coefficients: Vec<f64> = products[1..].iter().map(|t| t / squared).collect();
    mgs_update(block, stride, active, column, &coefficients, (1.0 / norm) as f32);
    kept_slots.push(column);
  }
  Ok(kept_slots)
}

/// Left-pack the kept columns within each row (target ≤ source, so the forward walk
/// never clobbers an unread slot); residue beyond the kept width is dead space.
fn left_pack(block: &mut [f32], stride: usize, kept_slots: &[usize]) {
  if kept_slots
    .iter()
    .enumerate()
    .all(|(target, &source)| target == source)
  {
    return;
  }
  block.par_chunks_mut(stride).for_each(|row| {
    for (target, &source) in kept_slots.iter().enumerate() {
      row[target] = row[source];
    }
  });
}

/// Bounds per-chunk Gram partials at `GRAM_PARTIAL_CAP * k^2 * 8` bytes (<= 37 MB at
/// `k <= 266`). Fixed chunk sizes preserve thread-count bit-determinism across all pools.
const GRAM_PARTIAL_CAP: usize = 64;
/// Fixed f32->f64 conversion tile height keeping temporary tiles L2-resident (~256-512 KB)
/// while saturating AMX/NEON double-precision kernels identically at any thread count.
const GEMM_TILE_ROWS: usize = 128;

#[cfg(target_os = "macos")]
mod blas_f64 {
  use std::ffi::{c_char, c_int, c_void};
  use std::sync::OnceLock;

  pub const CBLAS_ROW_MAJOR: i32 = 101;
  pub const CBLAS_NO_TRANS: i32 = 111;
  pub const CBLAS_TRANS: i32 = 112;
  pub const CBLAS_UPPER: i32 = 121;
  pub const CBLAS_NON_UNIT: i32 = 131;
  pub const CBLAS_RIGHT: i32 = 142;

  /// `RTLD_DEFAULT` from `/usr/include/dlfcn.h` (`((void *) -2)` on macOS).
  const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;
  /// `BLAS_THREADING_SINGLE_THREADED` from `vecLib/thread_api.h` (`= 1`).
  const BLAS_THREADING_SINGLE_THREADED: u32 = 1;

  type BlasSetThreadingFn = unsafe extern "C" fn(u32) -> c_int;
  type BlasGetThreadingFn = unsafe extern "C" fn() -> u32;

  unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
  }

  #[link(name = "Accelerate", kind = "framework")]
  unsafe extern "C" {
    pub fn cblas_dsyrk(
      order: i32,
      uplo: i32,
      trans: i32,
      n: i32,
      k: i32,
      alpha: f64,
      a: *const f64,
      lda: i32,
      beta: f64,
      c: *mut f64,
      ldc: i32,
    );

    pub fn cblas_dgemm(
      order: i32,
      trans_a: i32,
      trans_b: i32,
      m: i32,
      n: i32,
      k: i32,
      alpha: f64,
      a: *const f64,
      lda: i32,
      b: *const f64,
      ldb: i32,
      beta: f64,
      c: *mut f64,
      ldc: i32,
    );

    pub fn cblas_dtrsm(
      order: i32,
      side: i32,
      uplo: i32,
      trans_a: i32,
      diag: i32,
      m: i32,
      n: i32,
      alpha: f64,
      a: *const f64,
      lda: i32,
      b: *mut f64,
      ldb: i32,
    );
  }

  fn resolve_set_threading() -> Option<BlasSetThreadingFn> {
    static RESOLVED: OnceLock<Option<BlasSetThreadingFn>> = OnceLock::new();
    *RESOLVED.get_or_init(|| {
      // SAFETY: `RTLD_DEFAULT` and NUL-terminated symbol name are valid `dlsym` arguments;
      // on macOS 15+, `BLASSetThreading` has C ABI `int (unsigned int)`.
      let ptr = unsafe { dlsym(RTLD_DEFAULT, c"BLASSetThreading".as_ptr()) };
      if ptr.is_null() {
        None
      } else {
        Some(unsafe { std::mem::transmute::<*mut c_void, BlasSetThreadingFn>(ptr) })
      }
    })
  }

  pub(super) fn resolve_get_threading() -> Option<BlasGetThreadingFn> {
    static RESOLVED: OnceLock<Option<BlasGetThreadingFn>> = OnceLock::new();
    *RESOLVED.get_or_init(|| {
      // SAFETY: `RTLD_DEFAULT` and NUL-terminated symbol name are valid `dlsym` arguments;
      // on macOS 15+, `BLASGetThreading` has C ABI `enum BLAS_THREADING (void)`.
      let ptr = unsafe { dlsym(RTLD_DEFAULT, c"BLASGetThreading".as_ptr()) };
      if ptr.is_null() {
        None
      } else {
        Some(unsafe { std::mem::transmute::<*mut c_void, BlasGetThreadingFn>(ptr) })
      }
    })
  }

  /// Holds the calling thread in `BLAS_THREADING_SINGLE_THREADED` (per-thread TLS per
  /// `vecLib/thread_api.h`, macOS 15+) so Accelerate never spawns nested GCD pools inside
  /// Rayon loops, and restores the thread's previous mode on drop: Rayon workers are shared
  /// with callers whose own BLAS calls expect their mode untouched.
  pub struct SingleThreaded {
    restore: Option<(BlasSetThreadingFn, u32)>,
  }

  impl SingleThreaded {
    pub fn enter() -> Self {
      let restore = match (resolve_get_threading(), resolve_set_threading()) {
        (Some(get_fn), Some(set_fn)) => {
          // SAFETY: both symbols resolved with their documented C ABIs and only read or
          // write the calling thread's Accelerate threading mode.
          let previous = unsafe { get_fn() };
          (previous != BLAS_THREADING_SINGLE_THREADED).then(|| {
            // SAFETY: as above.
            unsafe {
              let _ = set_fn(BLAS_THREADING_SINGLE_THREADED);
            }
            (set_fn, previous)
          })
        }
        _ => None,
      };
      Self { restore }
    }
  }

  impl Drop for SingleThreaded {
    fn drop(&mut self) {
      if let Some((set_fn, previous)) = self.restore {
        // SAFETY: `set_fn` is the resolved `BLASSetThreading`; `previous` came from
        // `BLASGetThreading` on this same thread.
        unsafe {
          let _ = set_fn(previous);
        }
      }
    }
  }
}

/// Accumulate `acc += tileᵀ * tile` into upper triangle of `acc` (`cols × cols`),
/// where `tile` is row-major `rows × cols`.
fn dsyrk_upper_accum(tile: &[f64], rows: usize, cols: usize, acc: &mut [f64]) {
  if rows == 0 || cols == 0 {
    return;
  }
  #[cfg(target_os = "macos")]
  {
    debug_assert_eq!(tile.len(), rows * cols);
    debug_assert_eq!(acc.len(), cols * cols);
    let _single_threaded = blas_f64::SingleThreaded::enter();
    // SAFETY: slice bounds match `rows × cols` and `cols × cols` row-major buffers.
    unsafe {
      blas_f64::cblas_dsyrk(
        blas_f64::CBLAS_ROW_MAJOR,
        blas_f64::CBLAS_UPPER,
        blas_f64::CBLAS_TRANS,
        cols as i32,
        rows as i32,
        1.0,
        tile.as_ptr(),
        cols as i32,
        1.0,
        acc.as_mut_ptr(),
        cols as i32,
      );
    }
  }
  #[cfg(not(target_os = "macos"))]
  {
    // L1-tiled 4×4 register-blocked upper-triangle rank-k update.
    let mut i0 = 0usize;
    while i0 + 4 <= cols {
      let mut j0 = i0;
      while j0 + 4 <= cols {
        let mut c00 = acc[i0 * cols + j0];
        let mut c01 = acc[i0 * cols + j0 + 1];
        let mut c02 = acc[i0 * cols + j0 + 2];
        let mut c03 = acc[i0 * cols + j0 + 3];
        let mut c10 = acc[(i0 + 1) * cols + j0];
        let mut c11 = acc[(i0 + 1) * cols + j0 + 1];
        let mut c12 = acc[(i0 + 1) * cols + j0 + 2];
        let mut c13 = acc[(i0 + 1) * cols + j0 + 3];
        let mut c20 = acc[(i0 + 2) * cols + j0];
        let mut c21 = acc[(i0 + 2) * cols + j0 + 1];
        let mut c22 = acc[(i0 + 2) * cols + j0 + 2];
        let mut c23 = acc[(i0 + 2) * cols + j0 + 3];
        let mut c30 = acc[(i0 + 3) * cols + j0];
        let mut c31 = acc[(i0 + 3) * cols + j0 + 1];
        let mut c32 = acc[(i0 + 3) * cols + j0 + 2];
        let mut c33 = acc[(i0 + 3) * cols + j0 + 3];
        for r in 0..rows {
          let row = &tile[r * cols..(r + 1) * cols];
          let a0 = row[i0];
          let a1 = row[i0 + 1];
          let a2 = row[i0 + 2];
          let a3 = row[i0 + 3];
          let b0 = row[j0];
          let b1 = row[j0 + 1];
          let b2 = row[j0 + 2];
          let b3 = row[j0 + 3];
          c00 += a0 * b0;
          c01 += a0 * b1;
          c02 += a0 * b2;
          c03 += a0 * b3;
          c10 += a1 * b0;
          c11 += a1 * b1;
          c12 += a1 * b2;
          c13 += a1 * b3;
          c20 += a2 * b0;
          c21 += a2 * b1;
          c22 += a2 * b2;
          c23 += a2 * b3;
          c30 += a3 * b0;
          c31 += a3 * b1;
          c32 += a3 * b2;
          c33 += a3 * b3;
        }
        acc[i0 * cols + j0] = c00;
        acc[i0 * cols + j0 + 1] = c01;
        acc[i0 * cols + j0 + 2] = c02;
        acc[i0 * cols + j0 + 3] = c03;
        acc[(i0 + 1) * cols + j0] = c10;
        acc[(i0 + 1) * cols + j0 + 1] = c11;
        acc[(i0 + 1) * cols + j0 + 2] = c12;
        acc[(i0 + 1) * cols + j0 + 3] = c13;
        acc[(i0 + 2) * cols + j0] = c20;
        acc[(i0 + 2) * cols + j0 + 1] = c21;
        acc[(i0 + 2) * cols + j0 + 2] = c22;
        acc[(i0 + 2) * cols + j0 + 3] = c23;
        acc[(i0 + 3) * cols + j0] = c30;
        acc[(i0 + 3) * cols + j0 + 1] = c31;
        acc[(i0 + 3) * cols + j0 + 2] = c32;
        acc[(i0 + 3) * cols + j0 + 3] = c33;
        j0 += 4;
      }
      for r in 0..rows {
        let row = &tile[r * cols..(r + 1) * cols];
        for i in i0..i0 + 4 {
          let ai = row[i];
          for j in j0..cols {
            acc[i * cols + j] += ai * row[j];
          }
        }
      }
      i0 += 4;
    }
    for r in 0..rows {
      let row = &tile[r * cols..(r + 1) * cols];
      for i in i0..cols {
        let ai = row[i];
        for j in i..cols {
          acc[i * cols + j] += ai * row[j];
        }
      }
    }
  }
}

/// Accumulate `acc += aᵀ * b` (`ka × kb`), where `a` is `rows × ka` and `b` is `rows × kb`.
fn dgemm_at_b_accum(a: &[f64], b: &[f64], rows: usize, ka: usize, kb: usize, acc: &mut [f64]) {
  if rows == 0 || ka == 0 || kb == 0 {
    return;
  }
  #[cfg(target_os = "macos")]
  {
    debug_assert_eq!(a.len(), rows * ka);
    debug_assert_eq!(b.len(), rows * kb);
    debug_assert_eq!(acc.len(), ka * kb);
    let _single_threaded = blas_f64::SingleThreaded::enter();
    // SAFETY: dimensions match row-major buffers `a`, `b`, `acc`.
    unsafe {
      blas_f64::cblas_dgemm(
        blas_f64::CBLAS_ROW_MAJOR,
        blas_f64::CBLAS_TRANS,
        blas_f64::CBLAS_NO_TRANS,
        ka as i32,
        kb as i32,
        rows as i32,
        1.0,
        a.as_ptr(),
        ka as i32,
        b.as_ptr(),
        kb as i32,
        1.0,
        acc.as_mut_ptr(),
        kb as i32,
      );
    }
  }
  #[cfg(not(target_os = "macos"))]
  {
    let mut i0 = 0usize;
    while i0 + 4 <= ka {
      let mut j0 = 0usize;
      while j0 + 4 <= kb {
        let mut c00 = acc[i0 * kb + j0];
        let mut c01 = acc[i0 * kb + j0 + 1];
        let mut c02 = acc[i0 * kb + j0 + 2];
        let mut c03 = acc[i0 * kb + j0 + 3];
        let mut c10 = acc[(i0 + 1) * kb + j0];
        let mut c11 = acc[(i0 + 1) * kb + j0 + 1];
        let mut c12 = acc[(i0 + 1) * kb + j0 + 2];
        let mut c13 = acc[(i0 + 1) * kb + j0 + 3];
        let mut c20 = acc[(i0 + 2) * kb + j0];
        let mut c21 = acc[(i0 + 2) * kb + j0 + 1];
        let mut c22 = acc[(i0 + 2) * kb + j0 + 2];
        let mut c23 = acc[(i0 + 2) * kb + j0 + 3];
        let mut c30 = acc[(i0 + 3) * kb + j0];
        let mut c31 = acc[(i0 + 3) * kb + j0 + 1];
        let mut c32 = acc[(i0 + 3) * kb + j0 + 2];
        let mut c33 = acc[(i0 + 3) * kb + j0 + 3];
        for r in 0..rows {
          let ar = &a[r * ka..(r + 1) * ka];
          let br = &b[r * kb..(r + 1) * kb];
          let a0 = ar[i0];
          let a1 = ar[i0 + 1];
          let a2 = ar[i0 + 2];
          let a3 = ar[i0 + 3];
          let b0 = br[j0];
          let b1 = br[j0 + 1];
          let b2 = br[j0 + 2];
          let b3 = br[j0 + 3];
          c00 += a0 * b0;
          c01 += a0 * b1;
          c02 += a0 * b2;
          c03 += a0 * b3;
          c10 += a1 * b0;
          c11 += a1 * b1;
          c12 += a1 * b2;
          c13 += a1 * b3;
          c20 += a2 * b0;
          c21 += a2 * b1;
          c22 += a2 * b2;
          c23 += a2 * b3;
          c30 += a3 * b0;
          c31 += a3 * b1;
          c32 += a3 * b2;
          c33 += a3 * b3;
        }
        acc[i0 * kb + j0] = c00;
        acc[i0 * kb + j0 + 1] = c01;
        acc[i0 * kb + j0 + 2] = c02;
        acc[i0 * kb + j0 + 3] = c03;
        acc[(i0 + 1) * kb + j0] = c10;
        acc[(i0 + 1) * kb + j0 + 1] = c11;
        acc[(i0 + 1) * kb + j0 + 2] = c12;
        acc[(i0 + 1) * kb + j0 + 3] = c13;
        acc[(i0 + 2) * kb + j0] = c20;
        acc[(i0 + 2) * kb + j0 + 1] = c21;
        acc[(i0 + 2) * kb + j0 + 2] = c22;
        acc[(i0 + 2) * kb + j0 + 3] = c23;
        acc[(i0 + 3) * kb + j0] = c30;
        acc[(i0 + 3) * kb + j0 + 1] = c31;
        acc[(i0 + 3) * kb + j0 + 2] = c32;
        acc[(i0 + 3) * kb + j0 + 3] = c33;
        j0 += 4;
      }
      for r in 0..rows {
        let ar = &a[r * ka..(r + 1) * ka];
        let br = &b[r * kb..(r + 1) * kb];
        for i in i0..i0 + 4 {
          let ai = ar[i];
          for j in j0..kb {
            acc[i * kb + j] += ai * br[j];
          }
        }
      }
      i0 += 4;
    }
    for r in 0..rows {
      let ar = &a[r * ka..(r + 1) * ka];
      let br = &b[r * kb..(r + 1) * kb];
      for i in i0..ka {
        let ai = ar[i];
        for j in 0..kb {
          acc[i * kb + j] += ai * br[j];
        }
      }
    }
  }
}

/// Compute `c = a * b + beta * c` where `a` is `m × k`, `b` is `k × n`, `c` is `m × n`.
fn dgemm_ab_into(a: &[f64], b: &[f64], m: usize, n: usize, k: usize, beta: f64, c: &mut [f64]) {
  if m == 0 || n == 0 || k == 0 {
    if beta == 0.0 {
      c.fill(0.0);
    }
    return;
  }
  #[cfg(target_os = "macos")]
  {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    let _single_threaded = blas_f64::SingleThreaded::enter();
    // SAFETY: dimensions match row-major slices `a`, `b`, `c`.
    unsafe {
      blas_f64::cblas_dgemm(
        blas_f64::CBLAS_ROW_MAJOR,
        blas_f64::CBLAS_NO_TRANS,
        blas_f64::CBLAS_NO_TRANS,
        m as i32,
        n as i32,
        k as i32,
        1.0,
        a.as_ptr(),
        k as i32,
        b.as_ptr(),
        n as i32,
        beta,
        c.as_mut_ptr(),
        n as i32,
      );
    }
  }
  #[cfg(not(target_os = "macos"))]
  {
    if beta == 0.0 {
      c.fill(0.0);
    } else if beta != 1.0 {
      for v in c.iter_mut() {
        *v *= beta;
      }
    }
    for r in 0..m {
      let ar = &a[r * k..(r + 1) * k];
      let cr = &mut c[r * n..(r + 1) * n];
      for (p, &av) in ar.iter().enumerate() {
        let bp = &b[p * n..(p + 1) * n];
        for (dst, &bv) in cr.iter_mut().zip(bp) {
          *dst += av * bv;
        }
      }
    }
  }
}

/// Solve `tile * R = tile` in place for `tile` (`rows × rank`) and upper-triangular `R`
/// (`rank × rank`), row-major.
fn dtrsm_right_upper(r_upper: &[f64], rank: usize, tile: &mut [f64], rows: usize) {
  if rows == 0 || rank == 0 {
    return;
  }
  #[cfg(target_os = "macos")]
  {
    debug_assert_eq!(r_upper.len(), rank * rank);
    debug_assert_eq!(tile.len(), rows * rank);
    let _single_threaded = blas_f64::SingleThreaded::enter();
    // SAFETY: dimensions match row-major buffers `r_upper` and `tile`.
    unsafe {
      blas_f64::cblas_dtrsm(
        blas_f64::CBLAS_ROW_MAJOR,
        blas_f64::CBLAS_RIGHT,
        blas_f64::CBLAS_UPPER,
        blas_f64::CBLAS_NO_TRANS,
        blas_f64::CBLAS_NON_UNIT,
        rows as i32,
        rank as i32,
        1.0,
        r_upper.as_ptr(),
        rank as i32,
        tile.as_mut_ptr(),
        rank as i32,
      );
    }
  }
  #[cfg(not(target_os = "macos"))]
  {
    for row in tile.chunks_exact_mut(rank) {
      for j in 0..rank {
        let mut s = row[j];
        for i in 0..j {
          s -= row[i] * r_upper[i * rank + j];
        }
        row[j] = s / r_upper[j * rank + j];
      }
    }
  }
}

/// Deterministic symmetric Gram `G = Aᵀ·A` (upper triangle computed, mirrored once after
/// chunk-order folding) over the first `cols` columns of a row-major stride-`stride` block.
fn block_gram_sym_strided(a: &[f32], stride: usize, cols: usize) -> Vec<f64> {
  if cols == 0 || stride == 0 {
    return Vec::new();
  }
  let rows = a.len() / stride;
  let chunk_rows = REDUCTION_BLOCK.max(rows.div_ceil(GRAM_PARTIAL_CAP)).max(1);
  let partials: Vec<Vec<f64>> = a
    .par_chunks(chunk_rows * stride)
    .map_init(
      || vec![0.0f64; GEMM_TILE_ROWS * cols],
      |tile, block| {
        let mut acc = vec![0.0f64; cols * cols];
        for sub in block.chunks(GEMM_TILE_ROWS * stride) {
          let t_rows = sub.len() / stride;
          let tile_slice = &mut tile[..t_rows * cols];
          for (r, row) in sub.chunks_exact(stride).enumerate() {
            let dst = &mut tile_slice[r * cols..(r + 1) * cols];
            for (d, &v) in dst.iter_mut().zip(&row[..cols]) {
              *d = v as f64;
            }
          }
          dsyrk_upper_accum(tile_slice, t_rows, cols, &mut acc);
        }
        acc
      },
    )
    .collect();
  let mut gram = fold_partials(partials, cols * cols);
  for i in 0..cols {
    for j in (i + 1)..cols {
      gram[j * cols + i] = gram[i * cols + j];
    }
  }
  gram
}

/// Deterministic centered symmetric Gram `G = (A − μ)ᵀ(A − μ)` over row-major `n × d` `f32`
/// rows — shared by ABTT fitting so it gets the same tiled BLAS acceleration.
pub(super) fn block_gram_centered_sym(rows_f32: &[f32], d: usize, mean: &[f64]) -> Vec<f64> {
  if d == 0 {
    return Vec::new();
  }
  let rows = rows_f32.len() / d;
  let chunk_rows = REDUCTION_BLOCK.max(rows.div_ceil(GRAM_PARTIAL_CAP)).max(1);
  let partials: Vec<Vec<f64>> = rows_f32
    .par_chunks(chunk_rows * d)
    .map_init(
      || vec![0.0f64; GEMM_TILE_ROWS * d],
      |tile, block| {
        let mut acc = vec![0.0f64; d * d];
        for sub in block.chunks(GEMM_TILE_ROWS * d) {
          let t_rows = sub.len() / d;
          let tile_slice = &mut tile[..t_rows * d];
          for (r, row) in sub.chunks_exact(d).enumerate() {
            let dst = &mut tile_slice[r * d..(r + 1) * d];
            for ((slot, &v), &m) in dst.iter_mut().zip(row).zip(mean) {
              *slot = v as f64 - m;
            }
          }
          dsyrk_upper_accum(tile_slice, t_rows, d, &mut acc);
        }
        acc
      },
    )
    .collect();
  let mut gram = fold_partials(partials, d * d);
  for i in 0..d {
    for j in (i + 1)..d {
      gram[j * d + i] = gram[i * d + j];
    }
  }
  gram
}

/// Deterministic symmetric Gram `G = Aᵀ·A` for a dense row-major n×k block.
pub(super) fn block_gram_sym(a: &[f32], k: usize) -> Vec<f64> {
  block_gram_sym_strided(a, k, k)
}

/// Rotate every `dim`-length row of `rows` in place by orthogonal `basis_v` (`dim × dim`,
/// row-major: `out[r, j] = Σ_i rows[r, i] * basis_v[i * dim + j]`) in fixed tiles.
pub(super) fn rotate_rows_in_place(rows: &mut [f32], dim: usize, basis_v: &[f64]) {
  if dim == 0 || rows.is_empty() {
    return;
  }
  debug_assert_eq!(basis_v.len(), dim * dim);
  rows
    .par_chunks_mut(GEMM_TILE_ROWS * dim)
    .for_each_init(
      || (vec![0.0f64; GEMM_TILE_ROWS * dim], vec![0.0f64; GEMM_TILE_ROWS * dim]),
      |(src_tile, dst_tile), chunk| {
        let t_rows = chunk.len() / dim;
        let src = &mut src_tile[..t_rows * dim];
        let dst = &mut dst_tile[..t_rows * dim];
        for (s, &v) in src.iter_mut().zip(chunk.iter()) {
          *s = v as f64;
        }
        dgemm_ab_into(src, basis_v, t_rows, dim, dim, 0.0, dst);
        for (out, &v) in chunk.iter_mut().zip(dst.iter()) {
          *out = v as f32;
        }
      },
    );
}

/// Deterministic rectangular Gram `H = Aᵀ·B` (row-major `ka × kb`) over row-major
/// `a` (`n × ka`) and `b` (`n × kb`). Same fixed-chunk fold order as [`block_gram_sym`].
fn block_gram_rect(a: &[f32], ka: usize, b: &[f32], kb: usize) -> Vec<f64> {
  if ka == 0 || kb == 0 {
    return Vec::new();
  }
  let rows = a.len() / ka;
  debug_assert_eq!(b.len(), rows * kb);
  let chunk_rows = REDUCTION_BLOCK.max(rows.div_ceil(GRAM_PARTIAL_CAP)).max(1);
  let partials: Vec<Vec<f64>> = a
    .par_chunks(chunk_rows * ka)
    .zip(b.par_chunks(chunk_rows * kb))
    .map_init(
      || (vec![0.0f64; GEMM_TILE_ROWS * ka], vec![0.0f64; GEMM_TILE_ROWS * kb]),
      |(a_tile, b_tile), (rows_a, rows_b)| {
        let mut acc = vec![0.0f64; ka * kb];
        for (sub_a, sub_b) in rows_a
          .chunks(GEMM_TILE_ROWS * ka)
          .zip(rows_b.chunks(GEMM_TILE_ROWS * kb))
        {
          let t_rows = sub_a.len() / ka;
          let at = &mut a_tile[..t_rows * ka];
          let bt = &mut b_tile[..t_rows * kb];
          for (dst, &v) in at.iter_mut().zip(sub_a) {
            *dst = v as f64;
          }
          for (dst, &v) in bt.iter_mut().zip(sub_b) {
            *dst = v as f64;
          }
          dgemm_at_b_accum(at, bt, t_rows, ka, kb, &mut acc);
        }
        acc
      },
    )
    .collect();
  fold_partials(partials, ka * kb)
}

/// Subtract `Q · H` from `W` in place (`W` is `n × kw`, `Q` is `n × kq`, `H` is row-major
/// `kq × kw`), tiled row-parallel with f64 accumulation — thread-count invariant.
fn subtract_block_projection(w: &mut [f32], kw: usize, q: &[f32], kq: usize, h: &[f64]) {
  if kq == 0 || kw == 0 {
    return;
  }
  debug_assert_eq!(h.len(), kq * kw);
  w.par_chunks_mut(GEMM_TILE_ROWS * kw)
    .zip(q.par_chunks(GEMM_TILE_ROWS * kq))
    .for_each_init(
      || (vec![0.0f64; GEMM_TILE_ROWS * kq], vec![0.0f64; GEMM_TILE_ROWS * kw]),
      |(q_tile, proj_tile), (w_chunk, q_chunk)| {
        let t_rows = w_chunk.len() / kw;
        let qt = &mut q_tile[..t_rows * kq];
        let pt = &mut proj_tile[..t_rows * kw];
        for (dst, &v) in qt.iter_mut().zip(q_chunk) {
          *dst = v as f64;
        }
        dgemm_ab_into(qt, h, t_rows, kw, kq, 0.0, pt);
        for (w_val, &proj) in w_chunk.iter_mut().zip(pt.iter()) {
          *w_val = (*w_val as f64 - proj) as f32;
        }
      },
    );
}

/// Complete-pivoting Cholesky decomposition of symmetric `k × k` Gram `g` (modified in
/// place). Returns `(rank, perm, r_upper, min_rel_pivot)` where `perm[..rank]` names the
/// selected original columns in pivot order, `r_upper` is row-major `rank × rank` upper
/// triangular, and `min_rel_pivot` is `min_p R[p, p] / sqrt(orig_diag[perm[p]])`.
/// Drops any column whose residual diagonal falls at or below `ref_norm_sq * eps_sq`.
fn pivoted_cholesky(
  mut g: Vec<f64>,
  k: usize,
  reference_norms_sq: Option<&[f64]>,
  eps_sq: f64,
) -> Result<(usize, Vec<usize>, Vec<f64>, f64), String> {
  if g.iter().any(|v| !v.is_finite()) {
    return Err("non-finite Gram matrix during CholeskyQR".to_string());
  }
  let orig_diag: Vec<f64> = (0..k).map(|i| g[i * k + i]).collect();
  let mut perm: Vec<usize> = (0..k).collect();
  let mut r_full = vec![0.0f64; k * k];
  let mut rank = 0usize;
  let mut min_rel_pivot = f64::INFINITY;

  for p in 0..k {
    // Pick pivot q in p..k maximizing remaining diagonal (ties -> smallest original id).
    let mut best_q = p;
    let mut best_diag = g[p * k + p];
    for q in (p + 1)..k {
      let d = g[q * k + q];
      if d > best_diag || (d == best_diag && perm[q] < perm[best_q]) {
        best_diag = d;
        best_q = q;
      }
    }
    let orig_col = perm[best_q];
    let ref_sq = reference_norms_sq.map_or(orig_diag[orig_col], |r| r[orig_col]);
    if !best_diag.is_finite() || ref_sq <= 0.0 || best_diag <= ref_sq * eps_sq {
      break;
    }
    if best_q != p {
      perm.swap(p, best_q);
      // Swap rows and columns p <-> best_q in g and prior rows of r_full.
      for col in 0..k {
        g.swap(p * k + col, best_q * k + col);
      }
      for row in 0..k {
        g.swap(row * k + p, row * k + best_q);
      }
      for row in 0..p {
        r_full.swap(row * k + p, row * k + best_q);
      }
    }
    let diag = g[p * k + p];
    if diag <= 0.0 || !diag.is_finite() {
      break;
    }
    let r_pp = diag.sqrt();
    if orig_diag[orig_col] > 0.0 {
      min_rel_pivot = min_rel_pivot.min(r_pp / orig_diag[orig_col].sqrt());
    }
    r_full[p * k + p] = r_pp;
    for j in (p + 1)..k {
      r_full[p * k + j] = g[p * k + j] / r_pp;
    }
    for i in (p + 1)..k {
      let r_pi = r_full[p * k + i];
      for j in i..k {
        let updated = g[i * k + j] - r_pi * r_full[p * k + j];
        g[i * k + j] = updated;
        g[j * k + i] = updated;
      }
    }
    rank += 1;
  }

  let mut r_upper = vec![0.0f64; rank * rank];
  for i in 0..rank {
    for j in i..rank {
      r_upper[i * rank + j] = r_full[i * k + j];
    }
  }
  Ok((rank, perm, r_upper, min_rel_pivot))
}

/// Apply `block[:, 0..rank] = block[:, perm[0..rank]] · R⁻¹` in place for a stride-`stride`
/// row-major block. Fixed-tile `dtrsm` in f64 — thread-count invariant.
fn apply_cholesky_trsm(
  block: &mut [f32],
  stride: usize,
  perm: &[usize],
  r_upper: &[f64],
  rank: usize,
) {
  if rank == 0 || stride == 0 {
    return;
  }
  block
    .par_chunks_mut(GEMM_TILE_ROWS * stride)
    .for_each_init(
      || vec![0.0f64; GEMM_TILE_ROWS * rank],
      |tile, chunk| {
        let t_rows = chunk.len() / stride;
        let tile_slice = &mut tile[..t_rows * rank];
        for (r, row) in chunk.chunks_exact(stride).enumerate() {
          let dst = &mut tile_slice[r * rank..(r + 1) * rank];
          for (j, slot) in dst.iter_mut().enumerate() {
            *slot = row[perm[j]] as f64;
          }
        }
        dtrsm_right_upper(r_upper, rank, tile_slice, t_rows);
        for (r, row) in chunk.chunks_exact_mut(stride).enumerate() {
          let src = &tile_slice[r * rank..(r + 1) * rank];
          for (j, &val) in src.iter().enumerate() {
            row[j] = val as f32;
          }
        }
      },
    );
}

/// Rank-revealing CholeskyQR2 orthonormalization (Yamamoto et al. 2015) over a row-major
/// `n × k` block, with optional `reference_norms_sq` (pre-orthogonalization norms for
/// Krylov residuals) and optional prior-block reorthogonalization if Pass 1 amplifies a
/// near-dependent direction. Falls back cleanly to exact MGS if Pass 2 sees a pivot < 0.5
/// (severe ill-conditioning κ ≳ 10⁷), guaranteeing `‖QᵀQ − I‖ = O(ε₃₂)` unconditionally.
/// Returns the surviving column count `rank` (which may be 0 if `allow_empty` is true).
fn orthonormalize_cholesky_qr2(
  block: &mut [f32],
  n: usize,
  k: usize,
  reference_norms_sq: Option<&[f64]>,
  prior_blocks: &[(&[f32], usize)],
  allow_empty: bool,
) -> Result<usize, String> {
  debug_assert_eq!(block.len(), n * k);
  if k == 0 {
    return Ok(0);
  }
  let eps32 = f32::EPSILON as f64;
  // Pass 1 cutoff: matches MGS's `norm <= original * ε₃₂` (squared) for initial blocks,
  // and scales slightly by √(k) for Krylov residuals that suffered f32 subtraction noise.
  let pass1_eps_sq = if reference_norms_sq.is_some() {
    (eps32 * (k as f64).sqrt()).powi(2)
  } else {
    eps32 * eps32
  };
  let g1 = block_gram_sym_strided(block, k, k);
  let (r1, perm1, upper1, min_rel1) = pivoted_cholesky(g1, k, reference_norms_sq, pass1_eps_sq)?;
  if r1 == 0 {
    if allow_empty {
      return Ok(0);
    }
    return Err("orthonormalization found no independent directions (zero matrix)".to_string());
  }
  apply_cholesky_trsm(block, k, &perm1, &upper1, r1);

  // Re-project the Pass-1 `r1` columns against prior Krylov blocks BEFORE Pass 2 restores
  // internal orthonormality: if Pass 1 normalized up a heavily cancelled direction, this
  // strips any amplified leakage along prior blocks so cross-block orthogonality stays
  // O(ε₃₂) unconditionally.
  let _ = min_rel1;
  if !prior_blocks.is_empty() {
    if r1 < k {
      block.par_chunks_mut(k).for_each(|row| {
        row[r1..].fill(0.0);
      });
    }
    for &(prior, kp) in prior_blocks {
      let h = block_gram_rect(prior, kp, block, k);
      subtract_block_projection(block, k, prior, kp, &h);
    }
  }

  // Pass 2: CholeskyQR2 re-orthonormalization over the `r1` survivors.
  let g2 = block_gram_sym_strided(block, k, r1);
  let (r2, perm2, upper2, min_rel2) = pivoted_cholesky(g2, r1, None, eps32 * eps32)?;
  if r2 == 0 {
    if allow_empty {
      return Ok(0);
    }
    return Err("orthonormalization found no independent directions (zero matrix)".to_string());
  }
  apply_cholesky_trsm(block, k, &perm2, &upper2, r2);

  // Yamamoto et al. Theorem 3.1 guarantee: when every Pass-2 Cholesky pivot clears 0.5
  // (no drop and well-conditioned Q₁), ‖Q₂ᵀQ₂ − I‖ = O(ε₃₂). On severely graded spectra
  // (κ ≳ 10⁷), try one GEMM-shaped CholeskyQR3 pass before falling back to exact MGS so
  // orthogonality holds unconditionally without triggering 266 sequential passes.
  let final_rank = if r2 < r1 || min_rel2 < 0.5 {
    let g3 = block_gram_sym_strided(block, k, r2);
    let (r3, perm3, upper3, min_rel3) = pivoted_cholesky(g3, r2, None, eps32 * eps32)?;
    if r3 == 0 {
      if allow_empty {
        return Ok(0);
      }
      return Err("orthonormalization found no independent directions (zero matrix)".to_string());
    }
    apply_cholesky_trsm(block, k, &perm3, &upper3, r3);
    if r3 < r2 || min_rel3 < 0.5 {
      let kept = mgs_pass(block, k, r3)?;
      if kept.is_empty() {
        if allow_empty {
          return Ok(0);
        }
        return Err("orthonormalization found no independent directions (zero matrix)".to_string());
      }
      left_pack(block, k, &kept);
      kept.len()
    } else {
      r3
    }
  } else {
    r2
  };
  Ok(final_rank)
}

/// Repack a stride-`width` block down to dense `n × kept` and truncate.
fn compact_block(block: &mut FactorBlock, n: usize, width: usize, kept: usize) {
  if kept < width {
    let slice = block.as_mut_slice();
    for row in 1..n {
      for column in 0..kept {
        slice[row * kept + column] = slice[row * width + column];
      }
    }
    block.truncate(n * kept);
  }
}

/// Exact eigendecomposition of a dense symmetric `m × m` matrix via deterministic
/// Householder tridiagonalization (`tred2`) followed by implicit QL with Wilkinson shift
/// (`tql2`, Bowdler–Martin–Reinsch–Wilkinson 1968; Golub & Van Loan Algorithms 8.3.1–8.3.2).
/// O(m³) (~40 ms at m = 800 vs ~4 s for cyclic Jacobi), fixed loop order, zero randomness,
/// overflow-safe Givens rotations via `hypot`. Falls back cleanly to [`jacobi_eigen`] if
/// any pathological input fails to converge within 60 QL iterations per eigenvalue.
pub(crate) fn sym_eigen_tridiag(
  matrix: &mut [f64],
  m: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
  if m == 0 {
    return Ok((Vec::new(), Vec::new()));
  }
  if matrix.len() != m * m {
    return Err(format!(
      "sym_eigen_tridiag shape mismatch: {} vs {m}×{m}",
      matrix.len()
    ));
  }
  if matrix.iter().any(|v| !v.is_finite()) {
    return Err("non-finite projected matrix".to_string());
  }
  if m == 1 {
    return Ok((vec![matrix[0]], vec![1.0]));
  }

  let mut z = matrix.to_vec();
  let mut d = vec![0.0f64; m];
  let mut e = vec![0.0f64; m];

  // Phase 1: Householder reduction to symmetric tridiagonal form (`tred2`).
  for i in (1..m).rev() {
    let l = i - 1;
    let mut h = 0.0f64;
    let mut scale = 0.0f64;
    if l > 0 {
      for k in 0..=l {
        scale += z[i * m + k].abs();
      }
      if scale == 0.0 {
        e[i] = z[i * m + l];
      } else {
        for k in 0..=l {
          z[i * m + k] /= scale;
          h += z[i * m + k] * z[i * m + k];
        }
        let mut f = z[i * m + l];
        let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
        e[i] = scale * g;
        h -= f * g;
        z[i * m + l] = f - g;
        f = 0.0;
        for j in 0..=l {
          z[j * m + i] = z[i * m + j] / h;
          let mut g_acc = 0.0f64;
          for k in 0..=j {
            g_acc += z[j * m + k] * z[i * m + k];
          }
          for k in (j + 1)..=l {
            g_acc += z[k * m + j] * z[i * m + k];
          }
          e[j] = g_acc / h;
          f += e[j] * z[i * m + j];
        }
        let hh = f / (h + h);
        for j in 0..=l {
          let f_val = z[i * m + j];
          let g_val = e[j] - hh * f_val;
          e[j] = g_val;
          for k in 0..=j {
            z[j * m + k] -= f_val * e[k] + g_val * z[i * m + k];
          }
        }
      }
    } else {
      e[i] = z[i * m + l];
    }
    d[i] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;

  // Accumulate orthogonal transformation matrix Q in `z`.
  for i in 0..m {
    let l = i;
    if d[i] != 0.0 {
      for j in 0..l {
        let mut g = 0.0f64;
        for k in 0..l {
          g += z[i * m + k] * z[k * m + j];
        }
        for k in 0..l {
          z[k * m + j] -= g * z[k * m + i];
        }
      }
    }
    d[i] = z[i * m + i];
    z[i * m + i] = 1.0;
    for j in 0..l {
      z[i * m + j] = 0.0;
      z[j * m + i] = 0.0;
    }
  }

  // Phase 2: Implicit QL iteration with Wilkinson shift (`tql2`).
  for i in 1..m {
    e[i - 1] = e[i];
  }
  e[m - 1] = 0.0;

  const MAX_QL_ITERS: usize = 60;
  for l in 0..m {
    let mut iter = 0usize;
    loop {
      let mut m_end = l;
      while m_end + 1 < m {
        let dd = d[m_end].abs() + d[m_end + 1].abs();
        if e[m_end].abs() <= f64::EPSILON * dd {
          break;
        }
        m_end += 1;
      }
      if m_end == l {
        break;
      }
      iter += 1;
      if iter > MAX_QL_ITERS {
        // Pathological non-convergence: fall back transparently to cyclic Jacobi.
        return jacobi_eigen(matrix, m);
      }
      let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      let mut r = g.hypot(1.0);
      g = d[m_end] - d[l] + e[l] / (g + r.copysign(g));
      let mut s = 1.0f64;
      let mut c = 1.0f64;
      let mut p = 0.0f64;
      for i in (l..m_end).rev() {
        let f = s * e[i];
        let b = c * e[i];
        r = f.hypot(g);
        e[i + 1] = r;
        if r == 0.0 {
          d[i + 1] -= p;
          e[m_end] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        for row in 0..m {
          let f_vec = z[row * m + i + 1];
          let v_vec = z[row * m + i];
          z[row * m + i + 1] = s * v_vec + c * f_vec;
          z[row * m + i] = c * v_vec - s * f_vec;
        }
      }
      if r == 0.0 {
        continue;
      }
      d[l] -= p;
      e[l] = g;
      e[m_end] = 0.0;
    }
  }
  if d.iter().any(|v| !v.is_finite()) || z.iter().any(|v| !v.is_finite()) {
    return jacobi_eigen(matrix, m);
  }
  Ok((d, z))
}

/// Exact eigendecomposition of a small dense symmetric k×k matrix by cyclic Jacobi
/// rotations (row-cyclic (p, q) order — deterministic). Returns (eigenvalues, row-major
/// k×k eigenvector matrix V with columns as eigenvectors), unsorted. Terminates when
/// the off-diagonal mass stops strictly decreasing or falls below ε · initial mass —
/// a machine-precision criterion, not an iteration-count tunable.
pub(crate) fn jacobi_eigen(matrix: &mut [f64], k: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
  let mut vectors = vec![0.0f64; k * k];
  for i in 0..k {
    vectors[i * k + i] = 1.0;
  }
  let off = |m: &[f64]| -> f64 {
    let mut sum = 0.0;
    for p in 0..k {
      for q in (p + 1)..k {
        sum += m[p * k + q] * m[p * k + q];
      }
    }
    sum
  };
  let initial = off(matrix);
  if !initial.is_finite() {
    return Err("non-finite projected matrix".to_string());
  }
  let mut previous = f64::INFINITY;
  loop {
    let current = off(matrix);
    if current <= initial * f64::EPSILON || current >= previous {
      break; // converged to machine precision, or no further progress is possible
    }
    previous = current;
    for p in 0..k {
      for q in (p + 1)..k {
        let apq = matrix[p * k + q];
        if apq == 0.0 {
          continue;
        }
        let app = matrix[p * k + p];
        let aqq = matrix[q * k + q];
        let theta = (aqq - app) / (2.0 * apq);
        let t = if theta >= 0.0 {
          1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
          1.0 / (theta - (1.0 + theta * theta).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        for i in 0..k {
          let aip = matrix[i * k + p];
          let aiq = matrix[i * k + q];
          matrix[i * k + p] = c * aip - s * aiq;
          matrix[i * k + q] = s * aip + c * aiq;
        }
        for j in 0..k {
          let apj = matrix[p * k + j];
          let aqj = matrix[q * k + j];
          matrix[p * k + j] = c * apj - s * aqj;
          matrix[q * k + j] = s * apj + c * aqj;
        }
        for i in 0..k {
          let vip = vectors[i * k + p];
          let viq = vectors[i * k + q];
          vectors[i * k + p] = c * vip - s * viq;
          vectors[i * k + q] = s * vip + c * viq;
        }
      }
    }
  }
  let eigenvalues: Vec<f64> = (0..k).map(|i| matrix[i * k + i]).collect();
  if eigenvalues.iter().any(|v| !v.is_finite()) {
    return Err("non-finite eigenvalues".to_string());
  }
  Ok((eigenvalues, vectors))
}

/// The top-`d` symmetric factorization result: `factors` is row-major n×d, the rows
/// already weighted by |λ|^p for the caller's chosen symmetric eigenvalue exponent —
/// weighting is the CALLER's step (it owns the TACL p knob); here we return raw
/// eigenpairs.
pub struct TopEigen {
  /// Top eigenvalues by |λ|, descending — `min(d, numerical rank)` of them: a
  /// rank-deficient matrix returns its whole range, exactly.
  pub eigenvalues: Vec<f64>,
  /// Row-major n×`eigenvalues.len()`: column j is the eigenvector of `eigenvalues[j]`.
  /// The STRIDE is `eigenvalues.len()`, never the requested d.
  pub vectors: Vec<f32>,
}

/// Randomized Block Krylov / Block Lanczos top-`d` eigenpairs of a sparse symmetric matrix
/// (Musco & Musco, NeurIPS 2015, arXiv:1504.05477): builds `POWER_ITERATIONS + 1` (= 3)
/// mutually orthonormal Krylov blocks spanning `[M·Ω, M²·Ω, M³·Ω]` via rank-revealing
/// CholeskyQR2 with full reorthogonalization against all prior blocks, forms the exact
/// Rayleigh–Ritz projection `T = Qᵀ·M·Q`, solves `T` via deterministic Householder
/// tridiagonalization + implicit QL ([`sym_eigen_tridiag`]), and lifts the top-`d`
/// eigenpairs. Uses the same 4 SpMMs as HMT power iteration while capturing the full
/// degree-3 Chebyshev Krylov subspace. Deterministic for a fixed `seed` at any thread count.
pub fn top_symmetric_eigen(
  matrix: &SymmetricCsr,
  d: usize,
  seed: u64,
  workspace: FactorWorkspace,
) -> Result<TopEigen, String> {
  let n = matrix.n();
  if d == 0 {
    return Err("requested 0 factors".to_string());
  }
  let k = (d + OVERSAMPLE).min(n);
  if k == 0 {
    return Err("empty matrix".to_string());
  }

  // Seeded Gaussian test block via Box–Muller over xorshift uniforms: generate RNG pairs
  // serially in bounded chunks so the transcendental `ln`/`sqrt`/`cos` work runs in
  // parallel while remaining 100% bit-identical to the sequential stream.
  let mut rng = Rng::new(seed);
  let mut omega = FactorBlock::new(n * k, &workspace, 0)?;
  {
    const RNG_CHUNK: usize = 65_536;
    let mut pairs = vec![(0u64, 0u64); RNG_CHUNK];
    for chunk in omega.as_mut_slice().chunks_mut(RNG_CHUNK) {
      let len = chunk.len();
      for slot in &mut pairs[..len] {
        *slot = (rng.next(), rng.next());
      }
      chunk
        .par_iter_mut()
        .zip(pairs[..len].par_iter())
        .for_each(|(out, &(r1, r2))| {
          let u1 = ((r1 >> 11) + 1) as f64 / (1u64 << 53) as f64;
          let u2 = (r2 >> 11) as f64 / (1u64 << 53) as f64;
          *out = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
        });
    }
  }

  // Initial block Q₀ = orth(M · Ω) — SpMM #1.
  let mut q0 = FactorBlock::new(n * k, &workspace, 1)?;
  matrix.apply(omega.as_slice(), k, q0.as_mut_slice());
  let k0 = orthonormalize_cholesky_qr2(q0.as_mut_slice(), n, k, None, &[], false)?;
  compact_block(&mut q0, n, k, k0);
  // Reuse `omega`'s backing as the SpMM scratch `w` (already n×k sized).
  let mut w = omega;

  let max_blocks = POWER_ITERATIONS + 1; // 3 Krylov blocks → 4 SpMMs total at most
  let mut q_blocks: Vec<(FactorBlock, usize)> = Vec::with_capacity(max_blocks);
  let mut offsets: Vec<usize> = Vec::with_capacity(max_blocks + 1);
  offsets.push(0);
  q_blocks.push((q0, k0));
  offsets.push(k0);

  // Store upper-triangle Rayleigh–Ritz blocks H_{a, j} = Q_aᵀ · (M · Q_j) for a <= j.
  let mut rr_blocks: Vec<(usize, usize, Vec<f64>)> = Vec::new();

  for step in 0..max_blocks {
    let kj = q_blocks[step].1;
    w.truncate(n * kj);
    // W = M · Q_step (SpMM #(step + 2)).
    matrix.apply(q_blocks[step].0.as_slice(), kj, w.as_mut_slice());

    // Record pre-orthogonalization norms of W for Krylov residual rank detection.
    let pre_norms_sq = column_self_products(w.as_slice(), kj, kj);

    // Exact Rayleigh–Ritz projections H_{a, step} = Q_aᵀ · W for all a <= step,
    // plus full reorthogonalization against every prior block (twice is enough).
    let mut step_h: Vec<Vec<f64>> = Vec::with_capacity(step + 1);
    for (a, (qa, ka)) in q_blocks.iter().enumerate().take(step + 1) {
      let h = block_gram_rect(qa.as_slice(), *ka, w.as_slice(), kj);
      rr_blocks.push((a, step, h.clone()));
      step_h.push(h);
    }

    let total_cols = *offsets.last().unwrap_or(&0);
    if step + 1 == max_blocks || total_cols >= n {
      break;
    }

    // Subtract projections onto Q_0..=Q_step, then run a second cleanup pass so
    // cross-block orthogonality stays O(ε₃₂) before orthonormalizing the next block.
    for (a, h) in step_h.iter().enumerate() {
      let (ref qa, ka) = q_blocks[a];
      subtract_block_projection(w.as_mut_slice(), kj, qa.as_slice(), ka, h);
    }
    for (qa, ka) in q_blocks.iter().take(step + 1) {
      let corr = block_gram_rect(qa.as_slice(), *ka, w.as_slice(), kj);
      subtract_block_projection(w.as_mut_slice(), kj, qa.as_slice(), *ka, &corr);
    }

    // Orthonormalize residual W into the next Krylov block Q_{step+1}.
    let prior_refs: Vec<(&[f32], usize)> = q_blocks
      .iter()
      .map(|(blk, width)| (blk.as_slice(), *width))
      .collect();
    let k_next = orthonormalize_cholesky_qr2(
      w.as_mut_slice(),
      n,
      kj,
      Some(&pre_norms_sq),
      &prior_refs,
      true,
    )?;
    if k_next == 0 {
      break; // invariant Krylov subspace reached (e.g. rank-deficient matrix)
    }
    // Cap total subspace dimension at `n`.
    let k_keep = k_next.min(n - total_cols);
    if k_keep == 0 {
      break;
    }
    let mut next_block = FactorBlock::new(n * k_keep, &workspace, step + 2)?;
    {
      let src = w.as_slice();
      let dst = next_block.as_mut_slice();
      dst
        .par_chunks_mut(k_keep)
        .zip(src.par_chunks(kj))
        .for_each(|(out_row, in_row)| {
          out_row.copy_from_slice(&in_row[..k_keep]);
        });
    }
    q_blocks.push((next_block, k_keep));
    offsets.push(total_cols + k_keep);
  }
  w.delete()?;

  let m = *offsets.last().unwrap_or(&0);
  // Assemble symmetric m×m Rayleigh–Ritz matrix T = Qᵀ M Q from upper-triangle blocks.
  let mut projected = vec![0.0f64; m * m];
  for (a, b, h) in &rr_blocks {
    let oa = offsets[*a];
    let ob = offsets[*b];
    let ka = q_blocks[*a].1;
    let kb = q_blocks[*b].1;
    if a == b {
      for i in 0..ka {
        projected[(oa + i) * m + (ob + i)] = h[i * kb + i];
        for j in (i + 1)..kb {
          let mean = 0.5 * (h[i * kb + j] + h[j * kb + i]);
          projected[(oa + i) * m + (ob + j)] = mean;
          projected[(oa + j) * m + (ob + i)] = mean;
        }
      }
    } else {
      for i in 0..ka {
        for j in 0..kb {
          let val = h[i * kb + j];
          projected[(oa + i) * m + (ob + j)] = val;
          projected[(ob + j) * m + (oa + i)] = val;
        }
      }
    }
  }

  let (eigenvalues, small_vectors) = sym_eigen_tridiag(&mut projected, m)?;

  // Order by |λ| descending (singular order for a symmetric matrix), ties by index for
  // determinism; keep d.
  let mut order: Vec<usize> = (0..m).collect();
  order.sort_by(|&a, &b| {
    eigenvalues[b]
      .abs()
      .total_cmp(&eigenvalues[a].abs())
      .then(a.cmp(&b))
  });
  order.truncate(d.min(m));

  // Lift: U = Σ_a Q_a · V_{a, top} (row-major n×d_kept), tiled fixed-order accumulation.
  let d_kept = order.len();
  let mut vectors = vec![0.0f32; n * d_kept];
  {
    let mut block_vs: Vec<(&[f32], usize, Vec<f64>)> = Vec::with_capacity(q_blocks.len());
    for (idx, (blk, width)) in q_blocks.iter().enumerate() {
      let off = offsets[idx];
      let mut v_blk = vec![0.0f64; (*width) * d_kept];
      for r in 0..*width {
        for (slot, &source) in order.iter().enumerate() {
          v_blk[r * d_kept + slot] = small_vectors[(off + r) * m + source];
        }
      }
      block_vs.push((blk.as_slice(), *width, v_blk));
    }
    let max_width = block_vs.iter().map(|b| b.1).max().unwrap_or(0);
    vectors
      .par_chunks_mut(GEMM_TILE_ROWS * d_kept)
      .enumerate()
      .for_each_init(
        || {
          (
            vec![0.0f64; GEMM_TILE_ROWS * max_width],
            vec![0.0f64; GEMM_TILE_ROWS * d_kept],
          )
        },
        |(q_tile, out_tile), (tile_idx, out_chunk)| {
          let row_start = tile_idx * GEMM_TILE_ROWS;
          let t_rows = out_chunk.len() / d_kept;
          let acc = &mut out_tile[..t_rows * d_kept];
          for (blk_idx, (q_slice, width, v_blk)) in block_vs.iter().enumerate() {
            let qt = &mut q_tile[..t_rows * (*width)];
            let q_src = &q_slice[row_start * (*width)..(row_start + t_rows) * (*width)];
            for (dst, &val) in qt.iter_mut().zip(q_src) {
              *dst = val as f64;
            }
            let beta = if blk_idx == 0 { 0.0 } else { 1.0 };
            dgemm_ab_into(qt, v_blk, t_rows, d_kept, *width, beta, acc);
          }
          for (dst, &val) in out_chunk.iter_mut().zip(acc.iter()) {
            *dst = val as f32;
          }
        },
      );
  }
  for (blk, _) in q_blocks {
    blk.delete()?;
  }
  let eigenvalues: Vec<f64> = order.iter().map(|&i| eigenvalues[i]).collect();
  if vectors.iter().any(|v| !v.is_finite()) {
    return Err("non-finite factor entries".to_string());
  }
  Ok(TopEigen {
    eigenvalues,
    vectors,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A thread's Accelerate threading mode survives a BLAS kernel call: the kernel holds the
  /// thread single-threaded only for its own duration.
  #[cfg(target_os = "macos")]
  #[test]
  fn blas_kernels_restore_the_calling_threads_accelerate_mode() {
    const MULTI_THREADED: u32 = 0;
    std::thread::spawn(|| {
      let Some(get_fn) = blas_f64::resolve_get_threading() else {
        return;
      };
      // SAFETY: resolved `BLASGetThreading`; reads this thread's mode only.
      let before = unsafe { get_fn() };
      assert_eq!(before, MULTI_THREADED, "fresh threads start multi-threaded");
      let (rows, cols) = (4, 3);
      let tile: Vec<f64> = (0..rows * cols).map(|i| i as f64).collect();
      let mut acc = vec![0.0f64; cols * cols];
      dsyrk_upper_accum(&tile, rows, cols, &mut acc);
      assert_eq!(
        acc[0],
        (0..rows)
          .map(|r| (r * cols) as f64)
          .map(|x| x * x)
          .sum::<f64>()
      );
      // SAFETY: as above.
      assert_eq!(
        unsafe { get_fn() },
        before,
        "BLAS call left the thread's mode changed"
      );
    })
    .join()
    .expect("probe thread");
  }

  /// Dense reference: full Jacobi on the dense symmetric matrix.
  fn dense_reference(dense: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = dense.to_vec();
    let (values, vectors) = jacobi_eigen(&mut m, n).unwrap();
    (values, vectors)
  }

  fn toy_matrix(n: usize, seed: u64) -> (SymmetricCsr, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut dense = vec![0.0f64; n * n];
    let mut triples = Vec::new();
    for i in 0..n {
      for j in i..n {
        // Sparse-ish PPMI shape: nonnegative, ~40% dense.
        if rng.below(5) < 2 {
          let value = (rng.below(1000) as f64) / 250.0;
          dense[i * n + j] = value;
          dense[j * n + i] = value;
          triples.push((i as u32, j as u32, value));
        }
      }
    }
    (
      SymmetricCsr::from_upper_triples(n, &triples).unwrap(),
      dense,
    )
  }

  /// A symmetric matrix with a PRESCRIBED decaying spectrum: M = Σ λᵢ vᵢvᵢᵀ over a
  /// seeded random orthonormal basis. The honest RSVD oracle fixture — HMT's guarantees
  /// are gap-dependent, so the test must control the gap (a flat random-matrix spectrum
  /// tests nothing HMT promises).
  fn prescribed_spectrum(n: usize, spectrum: &[f64], seed: u64) -> (SymmetricCsr, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut gaussian = || -> f64 {
      let u1 = ((rng.next() >> 11) + 1) as f64 / (1u64 << 53) as f64;
      let u2 = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
      (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    // Random n×n, orthonormalized column-by-column in f64 (test-local MGS).
    let k = spectrum.len();
    let mut basis = vec![vec![0.0f64; n]; k];
    for column in basis.iter_mut() {
      for value in column.iter_mut() {
        *value = gaussian();
      }
    }
    for c in 0..k {
      for p in 0..c {
        let dot: f64 = basis[c].iter().zip(&basis[p]).map(|(a, b)| a * b).sum();
        let prior = basis[p].clone();
        for (v, q) in basis[c].iter_mut().zip(&prior) {
          *v -= dot * q;
        }
      }
      let norm: f64 = basis[c].iter().map(|v| v * v).sum::<f64>().sqrt();
      for v in basis[c].iter_mut() {
        *v /= norm;
      }
    }
    let mut dense = vec![0.0f64; n * n];
    for (lambda, column) in spectrum.iter().zip(&basis) {
      for i in 0..n {
        for j in 0..n {
          dense[i * n + j] += lambda * column[i] * column[j];
        }
      }
    }
    let mut triples = Vec::new();
    for i in 0..n {
      for j in i..n {
        triples.push((i as u32, j as u32, dense[i * n + j]));
      }
    }
    (
      SymmetricCsr::from_upper_triples(n, &triples).unwrap(),
      dense,
    )
  }

  #[test]
  fn recovers_the_dominant_subspace_of_a_gapped_matrix() {
    // Six dominant factors, then a tail 125× below the last kept one — a real spectral
    // gap, the regime HMT quantifies. λ₁ = 40.
    let n = 40;
    let d = 6;
    let mut spectrum = vec![40.0, 20.0, 10.0, 5.0, 2.5, 1.25];
    for i in 0..30 {
      spectrum.push(0.01 * 0.9f64.powi(i));
    }
    let (sparse, dense) = prescribed_spectrum(n, &spectrum, 7);
    let got = top_symmetric_eigen(&sparse, d, 42, FactorWorkspace::InRam).unwrap();

    let (ref_values, ref_vectors) = dense_reference(&dense, n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| ref_values[b].abs().total_cmp(&ref_values[a].abs()));

    // Eigenvalue tolerance DERIVED from f32 intermediate storage: each stored block
    // entry carries ≤ ε₃₂ relative noise; a Rayleigh quotient over n×k stored entries
    // perturbs eigenvalues by ≲ λ₁ · ε₃₂ · √(n·k) ≈ 40 · 1.19e-7 · 25 ≈ 1.2e-4.
    let k = d + OVERSAMPLE;
    let tolerance = spectrum[0] * f32::EPSILON as f64 * ((n * k) as f64).sqrt();
    for (slot, &reference_index) in order.iter().take(d).enumerate() {
      let want = ref_values[reference_index];
      let have = got.eigenvalues[slot];
      assert!(
        (want - have).abs() <= tolerance,
        "eigenvalue {slot}: want {want}, have {have} (tolerance {tolerance})"
      );
    }

    // Subspace angle: every recovered column must lie in the reference span — the
    // residual after projecting onto the top-d reference vectors is ≈ 0 (the design
    // doc's ≤ 1e-5 bound, with slack only for f32 storage).
    for column in 0..d {
      let recovered: Vec<f64> = (0..n)
        .map(|row| got.vectors[row * d + column] as f64)
        .collect();
      let mut residual: f64 = recovered.iter().map(|v| v * v).sum();
      for &reference_index in order.iter().take(d) {
        let mut dot = 0.0f64;
        for row in 0..n {
          dot += recovered[row] * ref_vectors[row * n + reference_index];
        }
        residual -= dot * dot;
      }
      assert!(
        residual.abs() <= 1e-5,
        "column {column} leaks {residual} outside the reference subspace"
      );
    }
  }

  #[test]
  fn rank_deficient_matrices_factor_to_their_rank() {
    // Rank 5 by construction at n = 60, d = 20 requested: the factorization must
    // return the (numerical) range — top-5 matching the dense reference — never an
    // error. f32 storage of the CSR reintroduces noise-scale tail directions; the
    // power iterations crush them below f32 representability, and anything that
    // survives must sit at the storage-noise scale.
    let n = 60;
    let spectrum = vec![30.0, 14.0, 7.0, 3.0, 1.5];
    let (sparse, dense) = prescribed_spectrum(n, &spectrum, 21);
    let got = top_symmetric_eigen(&sparse, 20, 5, FactorWorkspace::InRam).unwrap();
    assert!(
      got.eigenvalues.len() >= spectrum.len(),
      "lost real rank: {:?}",
      got.eigenvalues
    );
    let (ref_values, _) = dense_reference(&dense, n);
    let mut sorted: Vec<f64> = ref_values.iter().map(|v| v.abs()).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let tolerance = spectrum[0] * f32::EPSILON as f64 * ((n * 20) as f64).sqrt();
    for (i, lambda) in spectrum.iter().enumerate() {
      assert!(
        (got.eigenvalues[i].abs() - lambda).abs() <= tolerance,
        "factor {i}: want {lambda}, have {} (tolerance {tolerance})",
        got.eigenvalues[i]
      );
    }
    for extra in got.eigenvalues.iter().skip(spectrum.len()) {
      assert!(
        extra.abs() <= tolerance,
        "phantom factor above storage noise: {extra} (tolerance {tolerance})"
      );
    }
  }

  #[test]
  fn rank_deficient_survivors_stay_orthonormal() {
    // The drop path's own orthonormality oracle: on a numerically rank-deficient
    // probe (25 of 30 columns are storage noise), the returned factors U = Q·V are
    // orthonormal iff the rank-revealing orthonormalization actually delivered an
    // orthonormal Q — a Ritz value can exceed λ₁ only through THIS invariant breaking.
    let n = 60;
    let spectrum = vec![30.0, 14.0, 7.0, 3.0, 1.5];
    let (sparse, _) = prescribed_spectrum(n, &spectrum, 21);
    let got = top_symmetric_eigen(&sparse, 20, 5, FactorWorkspace::InRam).unwrap();
    let k = got.eigenvalues.len();
    let mut worst = 0.0f64;
    let mut worst_pair = (0usize, 0usize);
    for a in 0..k {
      for b in a..k {
        let mut dot = 0.0f64;
        for row in 0..n {
          dot += got.vectors[row * k + a] as f64 * got.vectors[row * k + b] as f64;
        }
        let want = if a == b { 1.0 } else { 0.0 };
        if (dot - want).abs() > worst {
          worst = (dot - want).abs();
          worst_pair = (a, b);
        }
      }
    }
    assert!(
      worst <= 1e-4,
      "UᵀU deviates from identity by {worst} at {worst_pair:?}; width {k}; eigenvalues {:?}",
      got.eigenvalues
    );
  }

  #[test]
  fn factors_are_orthonormal() {
    let (sparse, _) = toy_matrix(60, 11);
    let d = 8;
    let got = top_symmetric_eigen(&sparse, d, 9, FactorWorkspace::InRam).unwrap();
    for a in 0..d {
      for b in a..d {
        let mut dot = 0.0f64;
        for row in 0..60 {
          dot += got.vectors[row * d + a] as f64 * got.vectors[row * d + b] as f64;
        }
        let want = if a == b { 1.0 } else { 0.0 };
        assert!(
          (dot - want).abs() < 1e-5,
          "QᵀQ[{a},{b}] = {dot}, want {want}"
        );
      }
    }
  }

  #[test]
  fn bit_identical_across_runs() {
    let (sparse, _) = toy_matrix(50, 3);
    let first = top_symmetric_eigen(&sparse, 5, 1234, FactorWorkspace::InRam).unwrap();
    let second = top_symmetric_eigen(&sparse, 5, 1234, FactorWorkspace::InRam).unwrap();
    assert_eq!(
      first.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      second.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let third = top_symmetric_eigen(&sparse, 5, 99, FactorWorkspace::InRam).unwrap();
    assert_ne!(
      first.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      third.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "different seeds must explore different test spaces"
    );
  }

  #[test]
  fn scratch_workspace_is_bit_identical_to_ram_and_cleans_up() {
    let (sparse, _) = toy_matrix(50, 3);
    let ram = top_symmetric_eigen(&sparse, 5, 1234, FactorWorkspace::InRam).unwrap();
    let dir = std::env::temp_dir().join(format!("vorpal-rsvd-scratch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scratch =
      top_symmetric_eigen(&sparse, 5, 1234, FactorWorkspace::Scratch { dir: &dir }).unwrap();
    assert_eq!(
      ram.eigenvalues.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      scratch.eigenvalues.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
      ram.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      scratch.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // The success path removes both block files.
    assert!(
      std::fs::read_dir(&dir).unwrap().next().is_none(),
      "factor scratch must be deleted on success"
    );
    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn degenerate_inputs_are_typed_errors() {
    assert!(SymmetricCsr::from_upper_triples(4, &[(3, 1, 1.0)]).is_err()); // lower triple
    assert!(SymmetricCsr::from_upper_triples(2, &[(0, 1, f64::NAN)]).is_err());
    let empty = SymmetricCsr::from_upper_triples(0, &[]).unwrap();
    assert!(top_symmetric_eigen(&empty, 4, 1, FactorWorkspace::InRam).is_err());
  }

  #[test]
  fn sym_eigen_tridiag_matches_jacobi_on_random_and_degenerate_spectra() {
    // Test across sizes including 1, 2, repeated/zero eigenvalues, and random symmetric matrices.
    let mut matrices: Vec<(usize, Vec<f64>)> = vec![
      (1, vec![3.5]),
      (2, vec![2.0, -1.0, -1.0, 5.0]),
      // Repeated degenerate eigenvalues {5, 5, 5, 0, -2} rotated by random dense matrix.
      {
        let (_, dense) = prescribed_spectrum(12, &[5.0, 5.0, 5.0, 0.0, -2.0], 77);
        (12, dense)
      },
    ];
    for &(n, seed) in &[(16usize, 11u64), (48, 29)] {
      let (_, dense) = toy_matrix(n, seed);
      matrices.push((n, dense));
    }
    for (m, dense) in matrices {
      let mut a_tri = dense.clone();
      let mut a_jac = dense.clone();
      let (mut vals_tri, vecs_tri) = sym_eigen_tridiag(&mut a_tri, m).unwrap();
      let (mut vals_jac, _) = jacobi_eigen(&mut a_jac, m).unwrap();
      // Check eigenvector orthogonality and residual ‖A Z − Z diag(λ)‖.
      for c in 0..m {
        for r in c..m {
          let mut dot = 0.0f64;
          for row in 0..m {
            dot += vecs_tri[row * m + c] * vecs_tri[row * m + r];
          }
          let want = if c == r { 1.0 } else { 0.0 };
          assert!((dot - want).abs() < 1e-11, "m={m} Z^T Z[{c},{r}]={dot}");
        }
        for row in 0..m {
          let mut az = 0.0f64;
          for col in 0..m {
            az += dense[row * m + col] * vecs_tri[col * m + c];
          }
          let lz = vals_tri[c] * vecs_tri[row * m + c];
          assert!(
            (az - lz).abs() < 1e-10 * (1.0 + vals_tri[c].abs()),
            "m={m} residual at ({row},{c}): {az} vs {lz}"
          );
        }
      }
      vals_tri.sort_by(f64::total_cmp);
      vals_jac.sort_by(f64::total_cmp);
      for (vt, vj) in vals_tri.iter().zip(&vals_jac) {
        assert!((vt - vj).abs() < 1e-10, "m={m}: tridiag {vt} vs jacobi {vj}");
      }
      // Determinism across repeated runs.
      let mut a_tri2 = dense.clone();
      let (vals2, vecs2) = sym_eigen_tridiag(&mut a_tri2, m).unwrap();
      let (vals1, _) = sym_eigen_tridiag(&mut dense.clone(), m).unwrap();
      assert_eq!(
        vals1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        vals2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
      );
      assert_eq!(
        vecs_tri.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        vecs2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
      );
    }
  }

  #[test]
  fn top_symmetric_eigen_is_bit_identical_across_thread_counts() {
    let (sparse, _) = toy_matrix(64, 19);
    let wide = top_symmetric_eigen(&sparse, 10, 777, FactorWorkspace::InRam).unwrap();
    let narrow = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| top_symmetric_eigen(&sparse, 10, 777, FactorWorkspace::InRam).unwrap());
    assert_eq!(
      wide.eigenvalues.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      narrow.eigenvalues.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
      wide.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      narrow.vectors.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }
}
