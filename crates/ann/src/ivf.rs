//! Streaming 2-level hierarchical IVF-i8 index (`ANN9`).
//!
//! Replaces monolithic Vamana's O(n log n) random 256 B graph-walk build with a
//! bounded-memory 3-pass streaming construction:
//! 1. Strided sample + deterministic spherical K-means -> `k_coarse` coarse centroids.
//! 2. Chunked embed + i8 quantization + coarse assignment -> `k_coarse` sequential spill
//!    buckets (fused with 32 seeded exact oracle probes at zero extra I/O).
//! 3. One coarse bucket at a time: deterministic fine K-means + counting-scatter grouping
//!    into contiguous `i8` posting lists streamed straight to an aligned `ANN9` file.
//!
//! Every `u64` / `u32` / `f32` / `i8` section is written in descending alignment order so
//! `load` maps the file zero-copy via [`PodColumn::from_mapped_le`]. Original row IDs stay
//! ascending in `ids` alongside an O(1) `orig_to_posting` map, keeping `ids_ascending()`,
//! `scan_codes_ranges()`, and `AnnOverlay` (`LiveAnnTier::scan_scoped`) exact without
//! duplicating vector bytes.
//!
//! Determinism: seeded K-means++, parallel-by-centroid f64 accumulations in ascending
//! sample order, and `(dist.total_cmp, id)` total orders yield bit-identical `ANN9` bytes
//! across thread counts.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use vorpal_mem::{AccessPattern, CorpusProbe, Hotness, MappedStore, PodColumn, ResourcePolicy, StoreKind};

use crate::Rng;
use crate::index::{BUILD_SEED, CALIBRATION_K, CALIBRATION_PROBES, CALIBRATION_SEARCH_L};
use crate::qmatrix::{
  QuantQuery, dot_i8, dot_i8_x4, prefix_len_for, prefix_lower_bound, quantize_row, suffix_norm_of,
};
use crate::vamana::VisitSet;

/// "ANN9" — v9 (`IvfI8`: streaming 2-level hierarchical IVF over per-row i8 codes).
pub(crate) const MAGIC_V9: u32 = 0x414E_4E39;

/// IVF sub-header flag bit 0: SOAR 2-centroid orthogonality-amplified boundary replication
/// is active (`total_postings >= n`, search deduplicates `orig_row` on top-K admission).
pub(crate) const IVF_FLAG_SOAR: u32 = 1 << 0;

/// Fixed 32-byte IVF sub-header immediately following the common 48-byte `ANN` header.
pub(crate) const IVF_SUBHEADER_BYTES: usize = 32;

/// Target vectors per fine posting list (~96 KiB of 256 B i8 codes = L2-resident sequential
/// stream and 96 4-wide SDOT batches per list).
const TARGET_LIST_LEN: usize = 384;

/// Maximum coarse buckets during Pass 2 spill (keeps open spill FDs safely under POSIX's
/// default 256 soft limit and bounds per-bucket RAM at ~36 MB on 8.5M-row corpora).
const MAX_COARSE: usize = 64;

/// Maximum fine centroids per coarse bucket.
const MAX_FINE_PER_COARSE: usize = 512;

/// Process-local monotonic tag for collision-free scratch directories and backing files.
static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII cleanup guard for an ephemeral build scratch directory.
struct TempDirGuard {
  path: PathBuf,
}

impl TempDirGuard {
  fn create() -> io::Result<Self> {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("vorpal-ivf-build-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path)?;
    Ok(Self { path })
  }
}

impl Drop for TempDirGuard {
  fn drop(&mut self) {
    let _ = fs::remove_dir_all(&self.path);
  }
}

/// RAII cleanup guard for a streaming-built `ANN9` backing file.
/// Placed AFTER all [`PodColumn`] fields in [`IvfI8`] so mappings drop before unlink.
pub(crate) struct TempBackingFile {
  path: PathBuf,
}

impl TempBackingFile {
  fn new_path() -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("vorpal-ivf-ann9-{}-{seq}.bin", std::process::id()))
  }

  pub(crate) fn path(&self) -> &Path {
    &self.path
  }
}

impl Drop for TempBackingFile {
  fn drop(&mut self) {
    let _ = fs::remove_file(&self.path);
  }
}

/// Persisted / in-memory 2-level hierarchical IVF-i8 index.
pub(crate) struct IvfI8 {
  pub(crate) dim: usize,
  pub(crate) padded: usize,
  pub(crate) prefix: usize,
  pub(crate) n: usize,
  pub(crate) total_postings: usize,
  pub(crate) k_coarse: usize,
  pub(crate) k_fine_total: usize,
  pub(crate) default_nprobe: usize,
  pub(crate) default_probe_coarse: usize,
  pub(crate) flags: u32,
  pub(crate) list_offsets: PodColumn<u64>,
  pub(crate) coarse_fine_offsets: PodColumn<u64>,
  pub(crate) orig_to_posting: PodColumn<u32>,
  pub(crate) posting_rows: PodColumn<u32>,
  pub(crate) scales: PodColumn<f32>,
  pub(crate) snorm: PodColumn<f32>,
  pub(crate) suffix_norm: PodColumn<f32>,
  pub(crate) coarse_scales: PodColumn<f32>,
  pub(crate) coarse_snorm: PodColumn<f32>,
  pub(crate) fine_scales: PodColumn<f32>,
  pub(crate) fine_snorm: PodColumn<f32>,
  pub(crate) coarse_codes: PodColumn<i8>,
  pub(crate) fine_codes: PodColumn<i8>,
  pub(crate) codes: PodColumn<i8>,
  /// Declared LAST so all `PodColumn` mmaps release before the temp file is unlinked.
  backing_file: Option<TempBackingFile>,
}

/// Borrowed view of one quantized row `(codes, scale, snorm)`.
#[derive(Clone, Copy)]
struct QuantRowRef<'a> {
  codes: &'a [i8],
  scale: f32,
  snorm: f32,
}

/// Reusable per-thread buffers for SOAR orthogonalized residual scoring.
/// One build-time calibration query and the stored row its exact oracle excludes.
///
/// In-distribution probes are stored rows queried with their own vectors (`exclude =
/// Some(row)`). Out-of-distribution probes are the normalized midpoint of two probe rows
/// (`exclude = None`): a midpoint sits between both rows' clusters, so its true neighbours
/// straddle fine-list boundaries the way short natural-language queries' matches do, which
/// doc-to-doc probes alone never exercise.
struct CalibrationProbe {
  query: QuantQuery,
  exclude: Option<u32>,
}

fn calibration_probes(
  dim: usize,
  padded: usize,
  prefix: usize,
  rows: &[u32],
  vectors: &[Vec<f32>],
) -> Vec<CalibrationProbe> {
  let mut probes: Vec<CalibrationProbe> = rows
    .iter()
    .zip(vectors)
    .map(|(&row, v)| CalibrationProbe {
      query: quantize_query_vec(dim, padded, prefix, v),
      exclude: Some(row),
    })
    .collect();
  if vectors.len() >= 2 {
    for (i, a) in vectors.iter().enumerate() {
      let b = &vectors[(i + 1) % vectors.len()];
      let mut mid: Vec<f32> = a.iter().zip(b).map(|(x, y)| x + y).collect();
      crate::normalize(&mut mid);
      probes.push(CalibrationProbe {
        query: quantize_query_vec(dim, padded, prefix, &mid),
        exclude: None,
      });
    }
  }
  probes
}

struct SoarScratch {
  residual: Vec<f32>,
  residual_codes: Vec<i8>,
}

impl SoarScratch {
  fn new(dim: usize, padded: usize) -> Self {
    Self {
      residual: vec![0.0f32; dim],
      residual_codes: vec![0i8; padded],
    }
  }
}

/// Quantized centroid set trained by deterministic spherical K-means.
struct Centroids {
  k: usize,
  padded: usize,
  scales: Vec<f32>,
  snorm: Vec<f32>,
  codes: Vec<i8>,
}

impl Centroids {
  /// Keep only centroids `keep` (strictly ascending), in order.
  fn retain_rows(&mut self, keep: &[usize]) {
    let padded = self.padded;
    for (dst, &src) in keep.iter().enumerate() {
      self.scales[dst] = self.scales[src];
      self.snorm[dst] = self.snorm[src];
      self
        .codes
        .copy_within(src * padded..(src + 1) * padded, dst * padded);
    }
    self.k = keep.len();
    self.scales.truncate(self.k);
    self.snorm.truncate(self.k);
    self.codes.truncate(self.k * padded);
  }

  #[inline]
  fn row_codes(&self, c: usize) -> &[i8] {
    &self.codes[c * self.padded..(c + 1) * self.padded]
  }

  #[inline]
  fn dist_to_row(&self, c: usize, row: QuantRowRef<'_>) -> f32 {
    let dot = dot_i8(self.row_codes(c), row.codes);
    self.snorm[c] + row.snorm - 2.0 * self.scales[c] * row.scale * dot as f32
  }

  #[inline]
  fn dist_to_row_x4(&self, cs: [usize; 4], row: QuantRowRef<'_>) -> [f32; 4] {
    let dots = dot_i8_x4(
      [
        self.row_codes(cs[0]),
        self.row_codes(cs[1]),
        self.row_codes(cs[2]),
        self.row_codes(cs[3]),
      ],
      row.codes,
    );
    let mut out = [0.0f32; 4];
    for lane in 0..4 {
      let c = cs[lane];
      out[lane] = self.snorm[c] + row.snorm - 2.0 * self.scales[c] * row.scale * dots[lane] as f32;
    }
    out
  }

  /// Nearest centroid under exact `(dist.total_cmp, c)` total order.
  fn nearest(&self, row: QuantRowRef<'_>) -> (usize, f32) {
    let mut best_c = 0usize;
    let mut best_d = f32::INFINITY;
    let mut c = 0usize;
    while c + 4 <= self.k {
      let ds = self.dist_to_row_x4([c, c + 1, c + 2, c + 3], row);
      for (lane, &d) in ds.iter().enumerate() {
        let cid = c + lane;
        if d.total_cmp(&best_d).then(cid.cmp(&best_c)) == std::cmp::Ordering::Less {
          best_d = d;
          best_c = cid;
        }
      }
      c += 4;
    }
    while c < self.k {
      let d = self.dist_to_row(c, row);
      if d.total_cmp(&best_d).then(c.cmp(&best_c)) == std::cmp::Ordering::Less {
        best_d = d;
        best_c = c;
      }
      c += 1;
    }
    (best_c, best_d)
  }

  /// SOAR orthogonality-amplified secondary centroid (Sun et al., NeurIPS 2023):
  /// penalizes candidates whose error correlates with `c1`'s residual `r = x - c1`,
  /// routing multi-concept / boundary vectors into an orthogonal second posting list.
  fn soar_second(
    &self,
    dim: usize,
    c1: usize,
    d1: f32,
    row: QuantRowRef<'_>,
    scratch: &mut SoarScratch,
  ) -> Option<usize> {
    if self.k < 2 || row.scale == 0.0 || d1 <= 0.25 {
      return None;
    }
    let c1_codes = self.row_codes(c1);
    let c1_scale = self.scales[c1];
    let mut r_norm2 = 0.0f64;
    for ((dst, &rc), &cc) in
      scratch.residual[..dim].iter_mut().zip(&row.codes[..dim]).zip(&c1_codes[..dim])
    {
      let val = row.scale * (rc as f32) - c1_scale * (cc as f32);
      *dst = val;
      r_norm2 += (val as f64) * (val as f64);
    }
    if r_norm2 <= 1e-8 {
      return None;
    }
    let inv_r = (1.0 / r_norm2.sqrt()) as f32;
    for x in &mut scratch.residual[..dim] {
      *x *= inv_r;
    }
    scratch.residual_codes.fill(0);
    let (r_scale, _) = quantize_row(&scratch.residual[..dim], &mut scratch.residual_codes[..dim]);
    if r_scale == 0.0 {
      return None;
    }
    let r_codes = scratch.residual_codes.as_slice();
    let r_dot_x = (dot_i8(r_codes, row.codes) as f32) * r_scale * row.scale;
    let mut best_c = None;
    let mut best_score = f32::INFINITY;
    let mut best_d = f32::INFINITY;
    let mut c = 0usize;
    while c + 4 <= self.k {
      let ds = self.dist_to_row_x4([c, c + 1, c + 2, c + 3], row);
      let r_dots = dot_i8_x4(
        [
          self.row_codes(c),
          self.row_codes(c + 1),
          self.row_codes(c + 2),
          self.row_codes(c + 3),
        ],
        r_codes,
      );
      for lane in 0..4 {
        let cid = c + lane;
        if cid == c1 {
          continue;
        }
        let proj = r_dot_x - (r_dots[lane] as f32) * r_scale * self.scales[cid];
        let score = ds[lane] + proj * proj;
        let better = match best_c {
          None => true,
          Some(bc) => score.total_cmp(&best_score).then(cid.cmp(&bc)) == std::cmp::Ordering::Less,
        };
        if better {
          best_score = score;
          best_d = ds[lane];
          best_c = Some(cid);
        }
      }
      c += 4;
    }
    while c < self.k {
      if c != c1 {
        let d = self.dist_to_row(c, row);
        let r_dot_c = (dot_i8(self.row_codes(c), r_codes) as f32) * r_scale * self.scales[c];
        let proj = r_dot_x - r_dot_c;
        let score = d + proj * proj;
        let better = match best_c {
          None => true,
          Some(bc) => score.total_cmp(&best_score).then(c.cmp(&bc)) == std::cmp::Ordering::Less,
        };
        if better {
          best_score = score;
          best_d = d;
          best_c = Some(c);
        }
      }
      c += 1;
    }
    best_c.filter(|_| best_d <= d1 * 1.35 + 0.15)
  }
}

/// Deterministic seeded spherical K-means++ + Lloyd iterations directly over quantized `i8`
/// samples. Centroid updates group samples by cluster and sum in ascending sample order in
/// `f64`, guaranteeing bit-identical centroids at every thread count.
fn train_spherical_kmeans(
  sample_codes: &[i8],
  sample_scales: &[f32],
  sample_snorm: &[f32],
  dim: usize,
  padded: usize,
  k_target: usize,
  seed: u64,
) -> Centroids {
  let m = sample_scales.len();
  if m == 0 || k_target == 0 {
    return Centroids {
      k: 0,
      padded,
      scales: Vec::new(),
      snorm: Vec::new(),
      codes: Vec::new(),
    };
  }
  let k_cap = k_target.min(m);
  let mut rng = Rng::new(seed);
  let mut c_codes: Vec<i8> = Vec::with_capacity(k_cap * padded);
  let mut c_scales: Vec<f32> = Vec::with_capacity(k_cap);
  let mut c_snorm: Vec<f32> = Vec::with_capacity(k_cap);

  let push_sample_as_centroid = |idx: usize,
                                 c_codes: &mut Vec<i8>,
                                 c_scales: &mut Vec<f32>,
                                 c_snorm: &mut Vec<f32>| {
    c_codes.extend_from_slice(&sample_codes[idx * padded..(idx + 1) * padded]);
    c_scales.push(sample_scales[idx]);
    c_snorm.push(sample_snorm[idx]);
  };

  if k_cap == 1 {
    // Single cluster: compute exact mean of all samples deterministically.
    let mut sum = vec![0.0f64; dim];
    for i in 0..m {
      let s = sample_scales[i] as f64;
      let rc = &sample_codes[i * padded..i * padded + dim];
      for (acc, &q) in sum.iter_mut().zip(rc) {
        *acc += s * (q as f64);
      }
    }
    let mut mean = vec![0.0f32; dim];
    let norm2: f64 = sum.iter().map(|&x| x * x).sum();
    if norm2 > 0.0 {
      let inv = 1.0 / norm2.sqrt();
      for (dst, &x) in mean.iter_mut().zip(&sum) {
        *dst = (x * inv) as f32;
      }
    }
    let mut codes = vec![0i8; padded];
    let (scale, snorm) = quantize_row(&mean, &mut codes[..dim]);
    return Centroids {
      k: 1,
      padded,
      scales: vec![scale],
      snorm: vec![snorm],
      codes,
    };
  }

  // Deterministic K-means++ initialization (D²-weighted; exact duplicates get D² == 0 so they
  // are never selected twice).
  let first = rng.below(m);
  push_sample_as_centroid(first, &mut c_codes, &mut c_scales, &mut c_snorm);
  let mut min_dist = vec![f32::INFINITY; m];

  for _step in 1..k_cap {
    let last_c = c_scales.len() - 1;
    let last_codes = &c_codes[last_c * padded..(last_c + 1) * padded];
    let last_scale = c_scales[last_c];
    let last_snorm = c_snorm[last_c];

    min_dist.par_iter_mut().enumerate().for_each(|(i, md)| {
      let rc = &sample_codes[i * padded..(i + 1) * padded];
      let dot = dot_i8(rc, last_codes);
      let d = (sample_snorm[i] + last_snorm - 2.0 * sample_scales[i] * last_scale * dot as f32)
        .max(0.0);
      if d < *md {
        *md = d;
      }
    });

    let mut total = 0.0f64;
    for &d in &min_dist {
      total += d as f64;
    }
    if total <= 0.0 || !total.is_finite() {
      break;
    }
    let target = (rng.next() as f64 / u64::MAX as f64) * total;
    let mut acc = 0.0f64;
    let mut pick = m - 1;
    for (i, &d) in min_dist.iter().enumerate() {
      acc += d as f64;
      if acc >= target && d > 0.0 {
        pick = i;
        break;
      }
    }
    push_sample_as_centroid(pick, &mut c_codes, &mut c_scales, &mut c_snorm);
  }

  let mut centroids = Centroids {
    k: c_scales.len(),
    padded,
    scales: c_scales,
    snorm: c_snorm,
    codes: c_codes,
  };
  if centroids.k <= 1 {
    return centroids;
  }

  // Lloyd spherical K-means iterations: parallel assignment, then counting-scatter by
  // cluster so each centroid sums its members in exact ascending sample order (thread-count
  // invariant).
  const LLOYD_ITERS: usize = 8;
  let mut assign = vec![u32::MAX; m];
  let mut counts = vec![0usize; centroids.k];
  let mut offsets = vec![0usize; centroids.k + 1];
  let mut cursors = vec![0usize; centroids.k];
  let mut grouped = vec![0u32; m];

  for _iter in 0..LLOYD_ITERS {
    let changed = assign
      .par_iter_mut()
      .enumerate()
      .map(|(i, slot)| {
        let rc = &sample_codes[i * padded..(i + 1) * padded];
        let (best, _) = centroids.nearest(QuantRowRef {
          codes: rc,
          scale: sample_scales[i],
          snorm: sample_snorm[i],
        });
        let next = best as u32;
        if *slot != next {
          *slot = next;
          1usize
        } else {
          0usize
        }
      })
      .sum::<usize>();
    if changed == 0 {
      break;
    }

    counts.fill(0);
    for &a in &assign {
      counts[a as usize] += 1;
    }
    let mut off = 0usize;
    for (c, &cnt) in counts.iter().enumerate() {
      offsets[c] = off;
      cursors[c] = off;
      off += cnt;
    }
    offsets[centroids.k] = off;
    for (i, &a) in assign.iter().enumerate() {
      let c = a as usize;
      grouped[cursors[c]] = i as u32;
      cursors[c] += 1;
    }

    // Parallel-by-centroid deterministic f64 reduction -> L2-normalize -> i8 quantize.
    let updated: Vec<Option<(Vec<i8>, f32, f32)>> = (0..centroids.k)
      .into_par_iter()
      .map(|c| {
        let members = &grouped[offsets[c]..offsets[c + 1]];
        if members.is_empty() {
          return None;
        }
        let mut sum = vec![0.0f64; dim];
        for &idx_u32 in members {
          let i = idx_u32 as usize;
          let s = sample_scales[i] as f64;
          let rc = &sample_codes[i * padded..i * padded + dim];
          for (acc, &q) in sum.iter_mut().zip(rc) {
            *acc += s * (q as f64);
          }
        }
        let mut mean = vec![0.0f32; dim];
        let norm2: f64 = sum.iter().map(|&x| x * x).sum();
        if norm2 > 0.0 {
          let inv = 1.0 / norm2.sqrt();
          for (dst, &x) in mean.iter_mut().zip(&sum) {
            *dst = (x * inv) as f32;
          }
        }
        let mut codes = vec![0i8; padded];
        let (scale, snorm) = quantize_row(&mean, &mut codes[..dim]);
        Some((codes, scale, snorm))
      })
      .collect();

    // Compact away any empty centroids cleanly while keeping deterministic order.
    let mut new_codes = Vec::with_capacity(centroids.k * padded);
    let mut new_scales = Vec::with_capacity(centroids.k);
    let mut new_snorm = Vec::with_capacity(centroids.k);
    let mut kept = 0usize;
    for item in updated.into_iter().flatten() {
      new_codes.extend_from_slice(&item.0);
      new_scales.push(item.1);
      new_snorm.push(item.2);
      kept += 1;
    }
    if kept == 0 {
      break;
    }
    centroids.k = kept;
    centroids.codes = new_codes;
    centroids.scales = new_scales;
    centroids.snorm = new_snorm;
    counts.truncate(kept);
    offsets.truncate(kept + 1);
    cursors.truncate(kept);
    if kept == 1 {
      break;
    }
  }
  centroids
}

/// Top-K max-heap entry for `(distance, orig_row)` under exact total order.
#[derive(Clone, Copy, PartialEq)]
struct RowHeapEntry(f32, u32);

impl Eq for RowHeapEntry {}

impl PartialOrd for RowHeapEntry {
  fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
    Some(self.cmp(other))
  }
}

impl Ord for RowHeapEntry {
  fn cmp(&self, other: &Self) -> std::cmp::Ordering {
    self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
  }
}

#[inline]
fn admit_row(
  heap: &mut std::collections::BinaryHeap<RowHeapEntry>,
  seen: &mut Option<VisitSet>,
  take: usize,
  d: f32,
  row: u32,
) {
  let entry = RowHeapEntry(d, row);
  if heap.len() == take
    && let Some(worst) = heap.peek()
    && entry.cmp(worst) != std::cmp::Ordering::Less
  {
    return;
  }
  if let Some(seen_set) = seen.as_mut()
    && seen_set.seen(row)
  {
    return;
  }
  if heap.len() == take {
    heap.pop();
  }
  heap.push(entry);
}

/// Stream-copy a file into `out` using a bounded 1 MiB heap buffer, then unlink `src`.
fn append_and_unlink(src: &Path, out: &mut BufWriter<File>) -> io::Result<()> {
  let mut reader = File::open(src)?;
  let mut buf = vec![0u8; 1 << 20];
  loop {
    let n = reader.read(&mut buf)?;
    if n == 0 {
      break;
    }
    out.write_all(&buf[..n])?;
  }
  drop(reader);
  let _ = fs::remove_file(src);
  Ok(())
}

fn write_le_slice<T: bytemuck::Pod, W: Write, const B: usize>(
  out: &mut W,
  column: &[T],
  encode: fn(&T) -> [u8; B],
) -> io::Result<()> {
  if cfg!(target_endian = "little") {
    out.write_all(bytemuck::cast_slice(column))
  } else {
    for x in column {
      out.write_all(&encode(x))?;
    }
    Ok(())
  }
}

/// Record layout inside Pass 2 coarse spill bucket files (packed little-endian):
/// `[orig_row: u32][is_primary: u32][scale: f32][snorm: f32][suffix_norm: f32][codes: i8[padded]]`.
const SPILL_HEADER_BYTES: usize = 20;

struct BucketEntry {
  orig_row: u32,
  is_primary: bool,
  scale: f32,
  snorm: f32,
  suffix_norm: f32,
}

impl IvfI8 {
  /// Build a streaming 2-level hierarchical IVF-i8 index with bounded Peak RSS.
  /// Returns `(ivf, measured_pool_recall)` where `ivf` is backed by a sealed temp `ANN9`
  /// file so `save()` copies sequentially in 1 MiB chunks without materializing the codes
  /// matrix in anonymous RSS.
  pub(crate) fn build_streaming<F: Fn(usize, &mut [f32]) + Sync>(
    dim: usize,
    ids: &[u64],
    fill: F,
    soar: bool,
  ) -> io::Result<(Self, (u32, f32))> {
    if dim == 0 {
      return Err(io::Error::new(io::ErrorKind::InvalidData, "ann9: zero dimension"));
    }
    let n = ids.len();
    let padded = dim.next_multiple_of(16);
    let prefix = prefix_len_for(padded);
    if n == 0 {
      let empty = Self {
        dim,
        padded,
        prefix,
        n: 0,
        total_postings: 0,
        k_coarse: 0,
        k_fine_total: 0,
        default_nprobe: 0,
        default_probe_coarse: 0,
        flags: if soar { IVF_FLAG_SOAR } else { 0 },
        list_offsets: PodColumn::from_vec(vec![0u64]),
        coarse_fine_offsets: PodColumn::from_vec(vec![0u64]),
        orig_to_posting: PodColumn::from_vec(Vec::new()),
        posting_rows: PodColumn::from_vec(Vec::new()),
        scales: PodColumn::from_vec(Vec::new()),
        snorm: PodColumn::from_vec(Vec::new()),
        suffix_norm: PodColumn::from_vec(Vec::new()),
        coarse_scales: PodColumn::from_vec(Vec::new()),
        coarse_snorm: PodColumn::from_vec(Vec::new()),
        fine_scales: PodColumn::from_vec(Vec::new()),
        fine_snorm: PodColumn::from_vec(Vec::new()),
        coarse_codes: PodColumn::from_vec(Vec::new()),
        fine_codes: PodColumn::from_vec(Vec::new()),
        codes: PodColumn::from_vec(Vec::new()),
        backing_file: None,
      };
      return Ok((empty, (0, 1.0)));
    }

    let t_total = std::time::Instant::now();
    let scratch = TempDirGuard::create()?;

    // Data-derived hierarchy sizing: target ~TARGET_LIST_LEN vectors per fine list.
    let k_total = if n < 64 {
      1
    } else {
      (n / TARGET_LIST_LEN).clamp(4, 32_768).min(n)
    };
    let k_coarse_target = if k_total <= 64 {
      1
    } else {
      ((k_total as f64).sqrt().round() as usize).clamp(2, MAX_COARSE)
    };

    // Select deterministic 32 calibration probes (exact same seed stream as Vamana).
    let probe_count = CALIBRATION_PROBES.min(n);
    let mut probe_rng = Rng::new(BUILD_SEED ^ 0x5EED_CA11_0B5E_7B01);
    let mut probes: Vec<u32> = Vec::with_capacity(probe_count);
    let mut probe_seen = std::collections::HashSet::with_capacity(probe_count * 2);
    while probes.len() < probe_count {
      let cand = probe_rng.below(n) as u32;
      if probe_seen.insert(cand) {
        probes.push(cand);
      }
    }
    let probe_vectors: Vec<Vec<f32>> = probes
      .par_iter()
      .map(|&p| {
        let mut buf = vec![0.0f32; dim];
        fill(p as usize, &mut buf);
        buf
      })
      .collect();
    let probe_set = calibration_probes(dim, padded, prefix, &probes, &probe_vectors);
    drop(probe_vectors);
    // The oracle is as deep as the production tier fetch (`take = 100` at the default beam),
    // so calibration holds every neighbour a production search returns, not just the top 10.
    let oracle_depth = (CALIBRATION_SEARCH_L / 2).max(CALIBRATION_K);

    // ---- Pass 1: Strided sample + coarse K-means ------------------------------------------
    let t_p1 = std::time::Instant::now();
    let coarse = if k_coarse_target > 1 {
      let sample_cap = 65_536usize.min(n);
      let mut s_codes = vec![0i8; sample_cap * padded];
      let mut s_scales = vec![0.0f32; sample_cap];
      let mut s_snorm = vec![0.0f32; sample_cap];
      s_codes
        .par_chunks_mut(padded)
        .zip(s_scales.par_iter_mut())
        .zip(s_snorm.par_iter_mut())
        .enumerate()
        .for_each_init(
          || vec![0.0f32; dim],
          |row, (s, ((rc, sc), sn))| {
            let orig = ((s as u128 * n as u128) / sample_cap as u128) as usize;
            row.fill(0.0);
            fill(orig, row);
            let (scale, self_term) = quantize_row(row, &mut rc[..dim]);
            *sc = scale;
            *sn = self_term;
          },
        );
      train_spherical_kmeans(
        &s_codes,
        &s_scales,
        &s_snorm,
        dim,
        padded,
        k_coarse_target,
        BUILD_SEED ^ 0xC0A5_E001,
      )
    } else {
      // Single coarse bucket: compute one placeholder centroid from first row (all rows route
      // to bucket 0 unconditionally).
      let mut row = vec![0.0f32; dim];
      fill(0, &mut row);
      let mut rc = vec![0i8; padded];
      let (sc, sn) = quantize_row(&row, &mut rc[..dim]);
      Centroids {
        k: 1,
        padded,
        scales: vec![sc],
        snorm: vec![sn],
        codes: rc,
      }
    };
    let k_coarse = coarse.k.max(1);
    crate::trace(&format!(
      "ivf: pass1 coarse kmeans (k_coarse={k_coarse}) {:?}",
      t_p1.elapsed()
    ));

    // ---- Pass 2: Streaming chunked quantize + coarse spill + fused 32-probe oracle --------
    let t_p2 = std::time::Instant::now();
    let mut bucket_paths: Vec<PathBuf> = Vec::with_capacity(k_coarse);
    let mut bucket_writers: Vec<BufWriter<File>> = Vec::with_capacity(k_coarse);
    let mut bucket_counts: Vec<usize> = vec![0; k_coarse];
    let mut bucket_primary_counts: Vec<usize> = vec![0; k_coarse];
    for c in 0..k_coarse {
      let p = scratch.path.join(format!("coarse-{c:03}.bin"));
      let f = File::create(&p)?;
      bucket_paths.push(p);
      bucket_writers.push(BufWriter::with_capacity(64 * 1024, f));
    }

    // Memory-bounded chunk size (~32 MiB chunk working set regardless of dim/corpus scale).
    let bytes_per_row = (padded + dim * 4 + 32).max(64);
    let chunk_rows = (32 * 1024 * 1024 / bytes_per_row).clamp(1024, 32_768).min(n);
    let mut chunk_codes = vec![0i8; chunk_rows * padded];
    let mut chunk_scales = vec![0.0f32; chunk_rows];
    let mut chunk_snorm = vec![0.0f32; chunk_rows];
    let mut chunk_suf = vec![0.0f32; chunk_rows];
    let mut chunk_c1 = vec![0u32; chunk_rows];
    let mut chunk_c2 = vec![u32::MAX; chunk_rows];
    let mut oracle_heaps: Vec<std::collections::BinaryHeap<RowHeapEntry>> = (0..probe_set.len())
      .map(|_| std::collections::BinaryHeap::with_capacity(oracle_depth + 1))
      .collect();

    let mut start = 0usize;
    while start < n {
      let len = (n - start).min(chunk_rows);
      let c_codes = &mut chunk_codes[..len * padded];
      let c_scales = &mut chunk_scales[..len];
      let c_snorm = &mut chunk_snorm[..len];
      let c_suf = &mut chunk_suf[..len];
      let c_c1 = &mut chunk_c1[..len];
      let c_c2 = &mut chunk_c2[..len];

      c_codes
        .par_chunks_mut(padded)
        .zip(c_scales.par_iter_mut())
        .zip(c_snorm.par_iter_mut())
        .zip(c_suf.par_iter_mut())
        .zip(c_c1.par_iter_mut())
        .zip(c_c2.par_iter_mut())
        .enumerate()
        .for_each_init(
          || (vec![0.0f32; dim], SoarScratch::new(dim, padded)),
          |(row, soar_scratch), (local, (((((codes_out, sc), sn), suf), out_c1), out_c2))| {
            let orig = start + local;
            row.fill(0.0);
            fill(orig, row);
            codes_out.fill(0);
            let (scale, self_term) = quantize_row(row, &mut codes_out[..dim]);
            *sc = scale;
            *sn = self_term;
            *suf = suffix_norm_of(codes_out, scale, prefix);
            if k_coarse == 1 {
              *out_c1 = 0;
              *out_c2 = u32::MAX;
            } else {
              let qrow = QuantRowRef {
                codes: codes_out,
                scale,
                snorm: self_term,
              };
              let (b1, d1) = coarse.nearest(qrow);
              *out_c1 = b1 as u32;
              *out_c2 = if soar {
                coarse
                  .soar_second(dim, b1, d1, qrow, soar_scratch)
                  .map_or(u32::MAX, |b2| b2 as u32)
              } else {
                u32::MAX
              };
            }
          },
        );

      // Update the exact quantized probe oracle while this chunk is hot in L2/SLC.
      oracle_heaps.par_iter_mut().zip(&probe_set).for_each(|(heap, probe)| {
        let pq = &probe.query;
        let mut local = 0usize;
        while local + 4 <= len {
          let r0 = (start + local) as u32;
          let dots = dot_i8_x4(
            [
              &c_codes[local * padded..(local + 1) * padded],
              &c_codes[(local + 1) * padded..(local + 2) * padded],
              &c_codes[(local + 2) * padded..(local + 3) * padded],
              &c_codes[(local + 3) * padded..(local + 4) * padded],
            ],
            &pq.codes,
          );
          for (lane, &dot) in dots.iter().enumerate() {
            let row = r0 + lane as u32;
            if probe.exclude == Some(row) {
              continue;
            }
            let li = local + lane;
            let d = c_snorm[li] + pq.snorm - 2.0 * c_scales[li] * pq.scale * dot as f32;
            admit_row(heap, &mut None, oracle_depth, d, row);
          }
          local += 4;
        }
        while local < len {
          let row = (start + local) as u32;
          if probe.exclude != Some(row) {
            let dot = dot_i8(&c_codes[local * padded..(local + 1) * padded], &pq.codes);
            let d = c_snorm[local] + pq.snorm - 2.0 * c_scales[local] * pq.scale * dot as f32;
            admit_row(heap, &mut None, oracle_depth, d, row);
          }
          local += 1;
        }
      });

      // Spill sequentially in ascending `orig_row` order to coarse bucket files.
      let mut hdr = [0u8; SPILL_HEADER_BYTES];
      for local in 0..len {
        let orig = (start + local) as u32;
        let rc = &c_codes[local * padded..(local + 1) * padded];
        hdr[0..4].copy_from_slice(&orig.to_le_bytes());
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&c_scales[local].to_le_bytes());
        hdr[12..16].copy_from_slice(&c_snorm[local].to_le_bytes());
        hdr[16..20].copy_from_slice(&c_suf[local].to_le_bytes());
        let b1 = c_c1[local] as usize;
        bucket_writers[b1].write_all(&hdr)?;
        bucket_writers[b1].write_all(bytemuck::cast_slice(rc))?;
        bucket_counts[b1] += 1;
        bucket_primary_counts[b1] += 1;
        if c_c2[local] != u32::MAX {
          let b2 = c_c2[local] as usize;
          hdr[4..8].copy_from_slice(&0u32.to_le_bytes());
          bucket_writers[b2].write_all(&hdr)?;
          bucket_writers[b2].write_all(bytemuck::cast_slice(rc))?;
          bucket_counts[b2] += 1;
        }
      }
      start += len;
    }
    drop(chunk_codes);
    drop(chunk_scales);
    drop(chunk_snorm);
    drop(chunk_suf);
    drop(chunk_c1);
    drop(chunk_c2);
    for mut w in bucket_writers {
      w.flush()?;
    }
    let oracle: Vec<Vec<u32>> = oracle_heaps
      .into_iter()
      .map(|heap| {
        let mut v: Vec<RowHeapEntry> = heap.into_iter().collect();
        v.sort();
        v.into_iter().map(|RowHeapEntry(_, r)| r).collect()
      })
      .collect();
    crate::trace(&format!(
      "ivf: pass2 stream+spill+oracle ({n} rows) {:?}",
      t_p2.elapsed()
    ));

    // ---- Pass 3: Per-coarse-bucket fine K-means + streaming ANN9 section writers ----------
    let t_p3 = std::time::Instant::now();
    let sec_rows_path = scratch.path.join("sec-posting-rows.bin");
    let sec_scales_path = scratch.path.join("sec-scales.bin");
    let sec_snorm_path = scratch.path.join("sec-snorm.bin");
    let sec_suf_path = scratch.path.join("sec-suf.bin");
    let sec_codes_path = scratch.path.join("sec-codes.bin");

    let mut w_rows = BufWriter::with_capacity(256 * 1024, File::create(&sec_rows_path)?);
    let mut w_scales = BufWriter::with_capacity(256 * 1024, File::create(&sec_scales_path)?);
    let mut w_snorm = BufWriter::with_capacity(256 * 1024, File::create(&sec_snorm_path)?);
    let mut w_suf = BufWriter::with_capacity(256 * 1024, File::create(&sec_suf_path)?);
    let mut w_codes = BufWriter::with_capacity(1 << 20, File::create(&sec_codes_path)?);

    let mut orig_to_posting: Vec<u32> = vec![u32::MAX; n];
    let mut list_offsets: Vec<u64> = vec![0];
    let mut coarse_fine_offsets: Vec<u64> = vec![0];
    let mut fine_scales: Vec<f32> = Vec::new();
    let mut fine_snorm: Vec<f32> = Vec::new();
    let mut fine_codes: Vec<i8> = Vec::new();
    let mut total_postings = 0u64;
    let mut nonempty_coarse: Vec<usize> = Vec::with_capacity(k_coarse);

    for c in 0..k_coarse {
      let b_len = bucket_counts[c];
      if b_len == 0 {
        let _ = fs::remove_file(&bucket_paths[c]);
        continue;
      }
      nonempty_coarse.push(c);
      // Load one coarse bucket (~36 MB on Linux), then unlink immediately.
      let mut entries: Vec<BucketEntry> = Vec::with_capacity(b_len);
      let mut b_codes: Vec<i8> = vec![0i8; b_len * padded];
      let mut b_scales: Vec<f32> = Vec::with_capacity(b_len);
      let mut b_snorm: Vec<f32> = Vec::with_capacity(b_len);
      {
        let mut reader = BufReader::with_capacity(1 << 20, File::open(&bucket_paths[c])?);
        let mut hdr = [0u8; SPILL_HEADER_BYTES];
        for i in 0..b_len {
          reader.read_exact(&mut hdr)?;
          let orig_row = u32::from_le_bytes(hdr[0..4].try_into().expect("4 bytes"));
          let is_primary = u32::from_le_bytes(hdr[4..8].try_into().expect("4 bytes")) != 0;
          let scale = f32::from_le_bytes(hdr[8..12].try_into().expect("4 bytes"));
          let snorm = f32::from_le_bytes(hdr[12..16].try_into().expect("4 bytes"));
          let suffix_norm = f32::from_le_bytes(hdr[16..20].try_into().expect("4 bytes"));
          reader.read_exact(bytemuck::cast_slice_mut(&mut b_codes[i * padded..(i + 1) * padded]))?;
          entries.push(BucketEntry {
            orig_row,
            is_primary,
            scale,
            snorm,
            suffix_norm,
          });
          b_scales.push(scale);
          b_snorm.push(snorm);
        }
      }
      let _ = fs::remove_file(&bucket_paths[c]);

      // Target fine lists proportional to bucket size (~TARGET_LIST_LEN vectors/list).
      let k_fine_target = if n < 64 {
        1
      } else {
        (bucket_primary_counts[c].max(1) / TARGET_LIST_LEN)
          .clamp(1, MAX_FINE_PER_COARSE)
          .min(b_len)
      };

      let fine = if k_fine_target <= 1 {
        train_spherical_kmeans(
          &b_codes,
          &b_scales,
          &b_snorm,
          dim,
          padded,
          1,
          BUILD_SEED ^ ((c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        )
      } else {
        let s_cap = 16_384usize.min(b_len);
        if s_cap == b_len {
          train_spherical_kmeans(
            &b_codes,
            &b_scales,
            &b_snorm,
            dim,
            padded,
            k_fine_target,
            BUILD_SEED ^ ((c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
          )
        } else {
          let mut sub_codes = vec![0i8; s_cap * padded];
          let mut sub_scales = vec![0.0f32; s_cap];
          let mut sub_snorm = vec![0.0f32; s_cap];
          for s in 0..s_cap {
            let idx = ((s as u128 * b_len as u128) / s_cap as u128) as usize;
            sub_codes[s * padded..(s + 1) * padded]
              .copy_from_slice(&b_codes[idx * padded..(idx + 1) * padded]);
            sub_scales[s] = b_scales[idx];
            sub_snorm[s] = b_snorm[idx];
          }
          train_spherical_kmeans(
            &sub_codes,
            &sub_scales,
            &sub_snorm,
            dim,
            padded,
            k_fine_target,
            BUILD_SEED ^ ((c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
          )
        }
      };

      let kf = fine.k.max(1);
      // Assign every bucket entry to its nearest fine centroid (+ optional intra-bucket SOAR
      // when primary entry and k_coarse == 1 or SOAR active).
      let assign_fine: Vec<(u32, u32)> = (0..b_len)
        .into_par_iter()
        .map_init(
          || SoarScratch::new(dim, padded),
          |soar_scratch, i| {
            let qrow = QuantRowRef {
              codes: &b_codes[i * padded..(i + 1) * padded],
              scale: b_scales[i],
              snorm: b_snorm[i],
            };
            let (f1, d1) = fine.nearest(qrow);
            let f2 = if soar && entries[i].is_primary && kf > 1 {
              fine
                .soar_second(dim, f1, d1, qrow, soar_scratch)
                .map_or(u32::MAX, |v| v as u32)
            } else {
              u32::MAX
            };
            (f1 as u32, f2)
          },
        )
        .collect();

      // Counting-scatter bucket entries into fine lists in ascending `orig_row` order.
      let mut f_counts = vec![0usize; kf];
      for &(f1, f2) in &assign_fine {
        f_counts[f1 as usize] += 1;
        if f2 != u32::MAX {
          f_counts[f2 as usize] += 1;
        }
      }
      let mut f_offsets = vec![0usize; kf + 1];
      let mut f_cursors = vec![0usize; kf];
      let mut f_off = 0usize;
      for f in 0..kf {
        f_offsets[f] = f_off;
        f_cursors[f] = f_off;
        f_off += f_counts[f];
      }
      f_offsets[kf] = f_off;
      // Store `(bucket_entry_idx, is_primary_posting)` per posting slot.
      let mut grouped_postings: Vec<(u32, bool)> = vec![(0, false); f_off];
      for (i, &(f1, f2)) in assign_fine.iter().enumerate() {
        let p1 = f_cursors[f1 as usize];
        grouped_postings[p1] = (i as u32, entries[i].is_primary);
        f_cursors[f1 as usize] += 1;
        if f2 != u32::MAX {
          let p2 = f_cursors[f2 as usize];
          grouped_postings[p2] = (i as u32, false);
          f_cursors[f2 as usize] += 1;
        }
      }

      // Stream each fine list sequentially to the 5 section files.
      for f in 0..kf {
        for &(bi_u32, is_primary) in &grouped_postings[f_offsets[f]..f_offsets[f + 1]] {
          let bi = bi_u32 as usize;
          let e = &entries[bi];
          if is_primary {
            orig_to_posting[e.orig_row as usize] = total_postings as u32;
          }
          w_rows.write_all(&e.orig_row.to_le_bytes())?;
          w_scales.write_all(&e.scale.to_le_bytes())?;
          w_snorm.write_all(&e.snorm.to_le_bytes())?;
          w_suf.write_all(&e.suffix_norm.to_le_bytes())?;
          w_codes.write_all(bytemuck::cast_slice(&b_codes[bi * padded..(bi + 1) * padded]))?;
          total_postings += 1;
        }
        list_offsets.push(total_postings);
      }

      fine_scales.extend_from_slice(&fine.scales);
      fine_snorm.extend_from_slice(&fine.snorm);
      fine_codes.extend_from_slice(&fine.codes);
      coarse_fine_offsets.push(fine_scales.len() as u64);
    }

    w_rows.flush()?;
    w_scales.flush()?;
    w_snorm.flush()?;
    w_suf.flush()?;
    w_codes.flush()?;
    drop((w_rows, w_scales, w_snorm, w_suf, w_codes));

    let mut coarse = coarse;
    coarse.retain_rows(&nonempty_coarse);
    let k_coarse = coarse.k;
    let k_fine_total = fine_scales.len();
    let flags = if soar { IVF_FLAG_SOAR } else { 0 };
    let header = Ann9Header {
      dim,
      n,
      k_coarse,
      k_fine_total,
      flags,
      total_postings: total_postings as usize,
    };

    crate::trace(&format!(
      "ivf: pass3 fine kmeans+stream (k_fine={k_fine_total}, postings={total_postings}) {:?}",
      t_p3.elapsed()
    ));

    // ---- Assemble sealed ANN9 backing file (streaming 1 MiB copy per section) -------------
    let backing_path = TempBackingFile::new_path();
    let backing_guard = TempBackingFile {
      path: backing_path.clone(),
    };
    {
      let mut out = BufWriter::with_capacity(1 << 20, File::create(&backing_path)?);
      // 48-byte common ANN header (placeholder base_stamp = 0, patched by AnnIndex::save).
      out.write_all(&MAGIC_V9.to_le_bytes())?;
      out.write_all(&(dim as u32).to_le_bytes())?;
      out.write_all(&(n as u64).to_le_bytes())?;
      out.write_all(&5u32.to_le_bytes())?; // config_tag = 5 (IvfI8)
      out.write_all(&(k_coarse as u32).to_le_bytes())?;
      out.write_all(&(k_fine_total as u32).to_le_bytes())?;
      out.write_all(&flags.to_le_bytes())?;
      out.write_all(&total_postings.to_le_bytes())?;
      out.write_all(&0u64.to_le_bytes())?; // base_stamp

      // 32-byte IVF sub-header (default_nprobe + default_probe_coarse calibrated and
      // patched below; the placeholder routes flat over every fine centroid).
      out.write_all(&(k_coarse as u32).to_le_bytes())?;
      out.write_all(&(k_fine_total as u32).to_le_bytes())?;
      out.write_all(&1u32.to_le_bytes())?;
      out.write_all(&(k_coarse as u32).to_le_bytes())?;
      out.write_all(&(padded as u32).to_le_bytes())?;
      out.write_all(&flags.to_le_bytes())?;
      out.write_all(&0u64.to_le_bytes())?; // reserved

      // 8-byte aligned sections.
      write_le_slice(&mut out, ids, |x: &u64| x.to_le_bytes())?;
      write_le_slice(&mut out, &list_offsets, |x: &u64| x.to_le_bytes())?;
      write_le_slice(&mut out, &coarse_fine_offsets, |x: &u64| x.to_le_bytes())?;

      // 4-byte aligned sections.
      write_le_slice(&mut out, &orig_to_posting, |x: &u32| x.to_le_bytes())?;
      append_and_unlink(&sec_rows_path, &mut out)?;
      append_and_unlink(&sec_scales_path, &mut out)?;
      append_and_unlink(&sec_snorm_path, &mut out)?;
      append_and_unlink(&sec_suf_path, &mut out)?;
      write_le_slice(&mut out, &coarse.scales, |x: &f32| x.to_le_bytes())?;
      write_le_slice(&mut out, &coarse.snorm, |x: &f32| x.to_le_bytes())?;
      write_le_slice(&mut out, &fine_scales, |x: &f32| x.to_le_bytes())?;
      write_le_slice(&mut out, &fine_snorm, |x: &f32| x.to_le_bytes())?;

      // 1-byte aligned code sections.
      out.write_all(bytemuck::cast_slice(&coarse.codes))?;
      out.write_all(bytemuck::cast_slice(&fine_codes))?;
      append_and_unlink(&sec_codes_path, &mut out)?;
      out.flush()?;
    }
    drop((orig_to_posting, list_offsets, coarse_fine_offsets, fine_scales, fine_snorm, fine_codes, coarse));
    drop(scratch);

    // ---- Self-calibrate `default_nprobe` and `default_probe_coarse` on the oracle probes ---
    // 1. `nprobe`: the first ladder rung whose flat-routed search (every fine centroid
    //    scored) recovers every oracle neighbour, capped at `max_nprobe`.
    // 2. Routing: flat whenever scoring all `k_fine_total` centroids costs no more than the
    //    posting rows that `nprobe` already scans; otherwise the narrowest power-of-two
    //    coarse fan-out whose recovered neighbours equal flat routing's at the same `nprobe`.
    //    Zero extra misses over the ~6,400 oracle neighbours bounds the coarse-routing miss
    //    rate below 3/6,400 at 95% confidence (rule of three).
    let t_cal = std::time::Instant::now();
    let (calibrated_nprobe, calibrated_probe_coarse, measured_recall) = {
      let store = Arc::new(MappedStore::map_file(
        &backing_path,
        StoreKind::AnnCodes,
        AccessPattern::Random,
        Hotness::Hot,
        &ResourcePolicy::probe(CorpusProbe::new(0, 0)),
      )?);
      let (ivf_probe, _) = Self::from_mapped_store(&store, header, None)?;
      let max_scan_rows = (n / 4).clamp(24_576, 65_536);
      let avg_list = (total_postings as usize).div_ceil(k_fine_total.max(1)).max(1);
      let max_nprobe = max_scan_rows.div_ceil(avg_list).clamp(1, k_fine_total);
      let ladder = [8usize, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512];
      let measure = |np: usize, probe_coarse: usize| {
        ivf_probe.measure_pool_recall(&probe_set, &oracle, oracle_depth, np, probe_coarse)
      };

      let mut chosen_nprobe = max_nprobe;
      let mut flat_recall = PoolRecall { hits: 0, want: 0 };
      for &rung in &ladder {
        let np = rung.min(max_nprobe);
        flat_recall = measure(np, k_coarse);
        chosen_nprobe = np;
        if flat_recall.hits == flat_recall.want || np >= max_nprobe {
          break;
        }
      }

      let mut probe_coarse = k_coarse;
      if k_fine_total > chosen_nprobe.saturating_mul(avg_list) {
        let mut width = 1usize;
        while width < k_coarse {
          if measure(chosen_nprobe, width).hits >= flat_recall.hits {
            probe_coarse = width;
            break;
          }
          width *= 2;
        }
      }
      #[cfg(unix)]
      let _ = store.advise_dontneed();
      (chosen_nprobe, probe_coarse, flat_recall.ratio())
    };

    // Patch the calibrated sub-header bytes 56..64 before the final read-only map.
    {
      let mut f = fs::OpenOptions::new().write(true).open(&backing_path)?;
      f.seek(SeekFrom::Start(56))?;
      f.write_all(&(calibrated_nprobe as u32).to_le_bytes())?;
      f.write_all(&(calibrated_probe_coarse as u32).to_le_bytes())?;
      f.flush()?;
    }

    let final_store = Arc::new(MappedStore::map_file(
      &backing_path,
      StoreKind::AnnCodes,
      AccessPattern::Random,
      Hotness::Hot,
      &ResourcePolicy::probe(CorpusProbe::new(0, 0)),
    )?);
    #[cfg(unix)]
    let _ = final_store.advise_dontneed();
    let (ivf, _) = Self::from_mapped_store(&final_store, header, Some(backing_guard))?;
    crate::trace(&format!(
      "ivf: calibrate nprobe={calibrated_nprobe}/{k_fine_total} (probe_coarse={calibrated_probe_coarse}/{k_coarse}, probes={}) pool_recall={measured_recall:.4} cal={:?} total={:?}",
      probe_set.len(),
      t_cal.elapsed(),
      t_total.elapsed()
    ));
    Ok((ivf, (calibrated_nprobe as u32, measured_recall as f32)))
  }

  /// Zero-copy load of all `ANN9` columns (and `ids`) from an already-mapped file starting
  /// at byte offset 48 (right after the common 48-byte `ANN` header, parsed into `header`).
  /// Every structural invariant the search paths index by is checked here once; a corrupt or
  /// truncated file is an `InvalidData` error, never a panic or an out-of-bounds read later.
  pub(crate) fn from_mapped_store(
    store: &Arc<MappedStore>,
    header: Ann9Header,
    backing_file: Option<TempBackingFile>,
  ) -> io::Result<(Self, PodColumn<u64>)> {
    let Ann9Header {
      dim,
      n,
      k_coarse,
      k_fine_total,
      flags,
      total_postings,
    } = header;
    let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("ann9: {what}"));
    let bytes = store.as_bytes();
    let take32 = |at: usize| -> io::Result<u32> {
      bytes
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| invalid("truncated sub-header"))
    };
    if take32(48)? as usize != k_coarse
      || take32(52)? as usize != k_fine_total
      || take32(68)? != flags
    {
      return Err(invalid("sub-header disagrees with the common header"));
    }
    let default_nprobe = take32(56)? as usize;
    let default_probe_coarse = take32(60)? as usize;
    let padded = take32(64)? as usize;
    if dim == 0 {
      return Err(invalid("zero dimension"));
    }
    if dim.checked_next_multiple_of(16) != Some(padded) {
      return Err(invalid("padded stride mismatch"));
    }
    if (k_fine_total == 0) != (k_coarse == 0) {
      return Err(invalid(
        "coarse and fine centroid counts disagree on emptiness",
      ));
    }
    if n > 0 && (k_fine_total == 0 || total_postings < n) {
      return Err(invalid("rows without postings"));
    }
    if flags & IVF_FLAG_SOAR == 0 && total_postings != n {
      return Err(invalid("replicated postings without the SOAR flag"));
    }
    if total_postings > u32::MAX as usize {
      return Err(invalid("posting count exceeds u32 ordinals"));
    }
    let prefix = prefix_len_for(padded);

    let bytes_of = |count: usize, width: usize| {
      count
        .checked_mul(width)
        .ok_or_else(|| invalid("section size overflow"))
    };
    let mut at = 48 + IVF_SUBHEADER_BYTES;
    let mut take = |len: usize| -> io::Result<(usize, usize)> {
      let start = at;
      at = at
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| invalid("section runs past the end of the file"))?;
      Ok((start, len))
    };
    let lists_plus_one = k_fine_total
      .checked_add(1)
      .ok_or_else(|| invalid("section size overflow"))?;
    let coarse_plus_one = k_coarse
      .checked_add(1)
      .ok_or_else(|| invalid("section size overflow"))?;

    let (off, len) = take(bytes_of(n, 8)?)?;
    let ids = PodColumn::from_mapped_le(store, off, len, u64::from_le_bytes)?;
    let (off, len) = take(bytes_of(lists_plus_one, 8)?)?;
    let list_offsets = PodColumn::from_mapped_le(store, off, len, u64::from_le_bytes)?;
    let (off, len) = take(bytes_of(coarse_plus_one, 8)?)?;
    let coarse_fine_offsets = PodColumn::from_mapped_le(store, off, len, u64::from_le_bytes)?;
    let (off, len) = take(bytes_of(n, 4)?)?;
    let orig_to_posting = PodColumn::from_mapped_le(store, off, len, u32::from_le_bytes)?;
    let (off, len) = take(bytes_of(total_postings, 4)?)?;
    let posting_rows = PodColumn::from_mapped_le(store, off, len, u32::from_le_bytes)?;
    let (off, len) = take(bytes_of(total_postings, 4)?)?;
    let scales = PodColumn::from_mapped_le(store, off, len, f32::from_le_bytes)?;
    let (off, len) = take(bytes_of(total_postings, 4)?)?;
    let snorm = PodColumn::from_mapped_le(store, off, len, f32::from_le_bytes)?;
    let (off, len) = take(bytes_of(total_postings, 4)?)?;
    let suffix_norm = PodColumn::from_mapped_le(store, off, len, f32::from_le_bytes)?;
    let (off, len) = take(bytes_of(k_coarse, 4)?)?;
    let coarse_scales = PodColumn::from_mapped_le(store, off, len, f32::from_le_bytes)?;
    let (off, len) = take(bytes_of(k_coarse, 4)?)?;
    let coarse_snorm = PodColumn::from_mapped_le(store, off, len, f32::from_le_bytes)?;
    let (off, len) = take(bytes_of(k_fine_total, 4)?)?;
    let fine_scales = PodColumn::from_mapped_le(store, off, len, f32::from_le_bytes)?;
    let (off, len) = take(bytes_of(k_fine_total, 4)?)?;
    let fine_snorm = PodColumn::from_mapped_le(store, off, len, f32::from_le_bytes)?;
    let (off, len) = take(bytes_of(k_coarse, padded)?)?;
    let coarse_codes = PodColumn::from_mapped_le(store, off, len, |b: [u8; 1]| b[0] as i8)?;
    let (off, len) = take(bytes_of(k_fine_total, padded)?)?;
    let fine_codes = PodColumn::from_mapped_le(store, off, len, |b: [u8; 1]| b[0] as i8)?;
    let (off, len) = take(bytes_of(total_postings, padded)?)?;
    let codes = PodColumn::from_mapped_le(store, off, len, |b: [u8; 1]| b[0] as i8)?;
    if at != bytes.len() {
      return Err(invalid("trailing bytes after the last section"));
    }

    let ascends_from_zero_to = |offsets: &[u64], tail: usize| {
      offsets.first() == Some(&0)
        && offsets.windows(2).all(|w| w[0] <= w[1])
        && offsets.last() == Some(&(tail as u64))
    };
    if !ascends_from_zero_to(&list_offsets, total_postings) {
      return Err(invalid("list_offsets must ascend from 0 to total_postings"));
    }
    if !ascends_from_zero_to(&coarse_fine_offsets, k_fine_total) {
      return Err(invalid(
        "coarse_fine_offsets must ascend from 0 to k_fine_total",
      ));
    }
    if posting_rows.iter().any(|&row| row as usize >= n) {
      return Err(invalid("posting row out of range"));
    }
    if orig_to_posting
      .iter()
      .any(|&pos| pos as usize >= total_postings)
    {
      return Err(invalid("row posting out of range"));
    }
    if !orig_to_posting
      .iter()
      .enumerate()
      .all(|(orig, &pos)| posting_rows[pos as usize] as usize == orig)
    {
      return Err(invalid("row posting points at another row"));
    }

    let ivf = Self {
      dim,
      padded,
      prefix,
      n,
      total_postings,
      k_coarse,
      k_fine_total,
      default_nprobe,
      default_probe_coarse,
      flags,
      list_offsets,
      coarse_fine_offsets,
      orig_to_posting,
      posting_rows,
      scales,
      snorm,
      suffix_norm,
      coarse_scales,
      coarse_snorm,
      fine_scales,
      fine_snorm,
      coarse_codes,
      fine_codes,
      codes,
      backing_file,
    };
    Ok((ivf, ids))
  }

  /// Write all `ANN9` bytes after the 48-byte common header.
  /// When built in-process via `build_streaming`, streams directly from `backing_file` in
  /// 1 MiB chunks without faulting the 2.4 GB mmap into process RSS.
  pub(crate) fn write_body(&self, ids: &[u64], out: &mut BufWriter<File>) -> io::Result<()> {
    if let Some(backing) = &self.backing_file {
      let mut reader = File::open(backing.path())?;
      reader.seek(SeekFrom::Start(48))?;
      let mut buf = vec![0u8; 1 << 20];
      loop {
        let read = reader.read(&mut buf)?;
        if read == 0 {
          break;
        }
        out.write_all(&buf[..read])?;
      }
      return Ok(());
    }
    // Loaded (or empty) index: write aligned sections directly.
    out.write_all(&(self.k_coarse as u32).to_le_bytes())?;
    out.write_all(&(self.k_fine_total as u32).to_le_bytes())?;
    out.write_all(&(self.default_nprobe as u32).to_le_bytes())?;
    out.write_all(&(self.default_probe_coarse as u32).to_le_bytes())?;
    out.write_all(&(self.padded as u32).to_le_bytes())?;
    out.write_all(&self.flags.to_le_bytes())?;
    out.write_all(&0u64.to_le_bytes())?;

    write_le_slice(out, ids, |x: &u64| x.to_le_bytes())?;
    write_le_slice(out, &self.list_offsets, |x: &u64| x.to_le_bytes())?;
    write_le_slice(out, &self.coarse_fine_offsets, |x: &u64| x.to_le_bytes())?;
    write_le_slice(out, &self.orig_to_posting, |x: &u32| x.to_le_bytes())?;
    write_le_slice(out, &self.posting_rows, |x: &u32| x.to_le_bytes())?;
    write_le_slice(out, &self.scales, |x: &f32| x.to_le_bytes())?;
    write_le_slice(out, &self.snorm, |x: &f32| x.to_le_bytes())?;
    write_le_slice(out, &self.suffix_norm, |x: &f32| x.to_le_bytes())?;
    write_le_slice(out, &self.coarse_scales, |x: &f32| x.to_le_bytes())?;
    write_le_slice(out, &self.coarse_snorm, |x: &f32| x.to_le_bytes())?;
    write_le_slice(out, &self.fine_scales, |x: &f32| x.to_le_bytes())?;
    write_le_slice(out, &self.fine_snorm, |x: &f32| x.to_le_bytes())?;
    out.write_all(bytemuck::cast_slice(&self.coarse_codes))?;
    out.write_all(bytemuck::cast_slice(&self.fine_codes))?;
    out.write_all(bytemuck::cast_slice(&self.codes))?;
    Ok(())
  }

  #[inline]
  pub(crate) fn posting_codes(&self, pos: u32) -> &[i8] {
    let p = pos as usize * self.padded;
    &self.codes[p..p + self.padded]
  }

  #[inline]
  pub(crate) fn orig_row_codes(&self, orig_row: u32) -> &[i8] {
    self.posting_codes(self.orig_to_posting[orig_row as usize])
  }

  #[inline]
  pub(crate) fn orig_row_scale(&self, orig_row: u32) -> f32 {
    self.scales[self.orig_to_posting[orig_row as usize] as usize]
  }

  #[inline]
  pub(crate) fn orig_row_snorm(&self, orig_row: u32) -> f32 {
    self.snorm[self.orig_to_posting[orig_row as usize] as usize]
  }

  #[inline]
  pub(crate) fn dist_posting_to_query(&self, pos: u32, query: &QuantQuery) -> f32 {
    let dot = dot_i8(self.posting_codes(pos), &query.codes);
    let i = pos as usize;
    self.snorm[i] + query.snorm - 2.0 * self.scales[i] * query.scale * dot as f32
  }

  #[inline]
  pub(crate) fn dist_posting_to_query_x4(&self, rows: [u32; 4], query: &QuantQuery) -> [f32; 4] {
    let dots = dot_i8_x4(
      [
        self.posting_codes(rows[0]),
        self.posting_codes(rows[1]),
        self.posting_codes(rows[2]),
        self.posting_codes(rows[3]),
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
  pub(crate) fn dist_posting_prefix_lb_x4(
    &self,
    rows: [u32; 4],
    query: &QuantQuery,
  ) -> ([i32; 4], [f32; 4]) {
    let p = self.prefix;
    let qp = &query.codes[..p];
    let dots = dot_i8_x4(
      [
        &self.posting_codes(rows[0])[..p],
        &self.posting_codes(rows[1])[..p],
        &self.posting_codes(rows[2])[..p],
        &self.posting_codes(rows[3])[..p],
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

  #[inline]
  pub(crate) fn dist_posting_prefix_lb(&self, pos: u32, query: &QuantQuery) -> (i32, f32) {
    let p = self.prefix;
    let dot_pre = dot_i8(&self.posting_codes(pos)[..p], &query.codes[..p]);
    let i = pos as usize;
    let lb = prefix_lower_bound(self.snorm[i], self.scales[i], self.suffix_norm[i], dot_pre, query);
    (dot_pre, lb)
  }

  #[inline]
  pub(crate) fn finish_posting_dist_from_prefix(
    &self,
    pos: u32,
    dot_pre: i32,
    query: &QuantQuery,
  ) -> f32 {
    let p = self.prefix;
    let dot_suf = dot_i8(&self.posting_codes(pos)[p..], &query.codes[p..]);
    let dot = dot_pre + dot_suf;
    let i = pos as usize;
    self.snorm[i] + query.snorm - 2.0 * self.scales[i] * query.scale * dot as f32
  }

  pub(crate) fn quantize_query(&self, query: &[f32]) -> QuantQuery {
    quantize_query_vec(self.dim, self.padded, self.prefix, query)
  }

  /// Nearest fine centroid for a quantized row (used by `AnnOverlay::insert`), routed through
  /// the nearest coarse bucket that owns at least one fine list. `None` when the tier has no
  /// fine lists (an empty base).
  pub(crate) fn assign_fine_centroid(&self, codes: &[i8], scale: f32, snorm: f32) -> Option<usize> {
    let owns_lists = |c: usize| self.coarse_fine_offsets[c] < self.coarse_fine_offsets[c + 1];
    let mut best_c: Option<(f32, usize)> = None;
    let mut consider = |c: usize, dot: i32| {
      if !owns_lists(c) {
        return;
      }
      let d = self.coarse_snorm[c] + snorm - 2.0 * self.coarse_scales[c] * scale * dot as f32;
      if best_c.is_none_or(|(bd, bc)| d.total_cmp(&bd).then(c.cmp(&bc)) == std::cmp::Ordering::Less)
      {
        best_c = Some((d, c));
      }
    };
    let mut c = 0usize;
    while c + 4 <= self.k_coarse {
      let dots = dot_i8_x4(
        [
          &self.coarse_codes[c * self.padded..(c + 1) * self.padded],
          &self.coarse_codes[(c + 1) * self.padded..(c + 2) * self.padded],
          &self.coarse_codes[(c + 2) * self.padded..(c + 3) * self.padded],
          &self.coarse_codes[(c + 3) * self.padded..(c + 4) * self.padded],
        ],
        codes,
      );
      for (lane, &dot) in dots.iter().enumerate() {
        consider(c + lane, dot);
      }
      c += 4;
    }
    while c < self.k_coarse {
      consider(
        c,
        dot_i8(
          &self.coarse_codes[c * self.padded..(c + 1) * self.padded],
          codes,
        ),
      );
      c += 1;
    }
    let (_, best_c) = best_c?;
    let f_start = self.coarse_fine_offsets[best_c] as usize;
    let f_end = self.coarse_fine_offsets[best_c + 1] as usize;
    let mut bf = f_start;
    let mut bd = f32::INFINITY;
    let mut f = f_start;
    while f + 4 <= f_end {
      let dots = dot_i8_x4(
        [
          &self.fine_codes[f * self.padded..(f + 1) * self.padded],
          &self.fine_codes[(f + 1) * self.padded..(f + 2) * self.padded],
          &self.fine_codes[(f + 2) * self.padded..(f + 3) * self.padded],
          &self.fine_codes[(f + 3) * self.padded..(f + 4) * self.padded],
        ],
        codes,
      );
      for (lane, &dot) in dots.iter().enumerate() {
        let fid = f + lane;
        let d = self.fine_snorm[fid] + snorm - 2.0 * self.fine_scales[fid] * scale * dot as f32;
        if d.total_cmp(&bd).then(fid.cmp(&bf)) == std::cmp::Ordering::Less {
          bd = d;
          bf = fid;
        }
      }
      f += 4;
    }
    while f < f_end {
      let dot = dot_i8(&self.fine_codes[f * self.padded..(f + 1) * self.padded], codes);
      let d = self.fine_snorm[f] + snorm - 2.0 * self.fine_scales[f] * scale * dot as f32;
      if d.total_cmp(&bd).then(f.cmp(&bf)) == std::cmp::Ordering::Less {
        bd = d;
        bf = f;
      }
      f += 1;
    }
    Some(bf)
  }

  /// Select top `nprobe` fine posting list IDs for `query`.
  pub(crate) fn select_fine_lists(
    &self,
    query: &QuantQuery,
    nprobe: usize,
    probe_coarse: usize,
  ) -> Vec<usize> {
    if self.k_fine_total == 0 || nprobe == 0 {
      return Vec::new();
    }
    let nprobe = nprobe.min(self.k_fine_total);
    let probe_coarse = probe_coarse.clamp(1, self.k_coarse);

    let mut fine_scored: Vec<(f32, usize)> = if probe_coarse >= self.k_coarse {
      self.score_fine_range(0, self.k_fine_total, query)
    } else {
      let mut coarse_scored: Vec<(f32, usize)> = Vec::with_capacity(self.k_coarse);
      let mut c = 0usize;
      while c + 4 <= self.k_coarse {
        let dots = dot_i8_x4(
          [
            &self.coarse_codes[c * self.padded..(c + 1) * self.padded],
            &self.coarse_codes[(c + 1) * self.padded..(c + 2) * self.padded],
            &self.coarse_codes[(c + 2) * self.padded..(c + 3) * self.padded],
            &self.coarse_codes[(c + 3) * self.padded..(c + 4) * self.padded],
          ],
          &query.codes,
        );
        for (lane, &dot) in dots.iter().enumerate() {
          let cid = c + lane;
          let d = self.coarse_snorm[cid] + query.snorm
            - 2.0 * self.coarse_scales[cid] * query.scale * dot as f32;
          coarse_scored.push((d, cid));
        }
        c += 4;
      }
      while c < self.k_coarse {
        let dot = dot_i8(&self.coarse_codes[c * self.padded..(c + 1) * self.padded], &query.codes);
        let d = self.coarse_snorm[c] + query.snorm
          - 2.0 * self.coarse_scales[c] * query.scale * dot as f32;
        coarse_scored.push((d, c));
        c += 1;
      }
      let by_distance =
        |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
      coarse_scored.select_nth_unstable_by(probe_coarse, by_distance);
      let (probed, rest) = coarse_scored.split_at_mut(probe_coarse);
      probed.sort_unstable_by(by_distance);
      let mut scored = Vec::with_capacity(probe_coarse * (self.k_fine_total / self.k_coarse + 2));
      for &(_, cid) in probed.iter() {
        let f_start = self.coarse_fine_offsets[cid] as usize;
        let f_end = self.coarse_fine_offsets[cid + 1] as usize;
        self.append_scored_fine_range(f_start, f_end, query, &mut scored);
      }
      // The nearest `probe_coarse` buckets can own fewer than `nprobe` fine lists; widen in
      // coarse-distance order until they do.
      if scored.len() < nprobe {
        rest.sort_unstable_by(by_distance);
        for &(_, cid) in rest.iter() {
          if scored.len() >= nprobe {
            break;
          }
          let f_start = self.coarse_fine_offsets[cid] as usize;
          let f_end = self.coarse_fine_offsets[cid + 1] as usize;
          self.append_scored_fine_range(f_start, f_end, query, &mut scored);
        }
      }
      scored
    };

    if nprobe < fine_scored.len() {
      fine_scored.select_nth_unstable_by(nprobe, |a, b| {
        a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
      });
      fine_scored.truncate(nprobe);
    }
    fine_scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    fine_scored.into_iter().map(|(_, fid)| fid).collect()
  }

  fn score_fine_range(&self, start: usize, end: usize, query: &QuantQuery) -> Vec<(f32, usize)> {
    let mut out = Vec::with_capacity(end.saturating_sub(start));
    self.append_scored_fine_range(start, end, query, &mut out);
    out
  }

  fn append_scored_fine_range(
    &self,
    start: usize,
    end: usize,
    query: &QuantQuery,
    out: &mut Vec<(f32, usize)>,
  ) {
    let mut f = start;
    while f + 4 <= end {
      let dots = dot_i8_x4(
        [
          &self.fine_codes[f * self.padded..(f + 1) * self.padded],
          &self.fine_codes[(f + 1) * self.padded..(f + 2) * self.padded],
          &self.fine_codes[(f + 2) * self.padded..(f + 3) * self.padded],
          &self.fine_codes[(f + 3) * self.padded..(f + 4) * self.padded],
        ],
        &query.codes,
      );
      for (lane, &dot) in dots.iter().enumerate() {
        let fid = f + lane;
        let d = self.fine_snorm[fid] + query.snorm
          - 2.0 * self.fine_scales[fid] * query.scale * dot as f32;
        out.push((d, fid));
      }
      f += 4;
    }
    while f < end {
      let dot = dot_i8(&self.fine_codes[f * self.padded..(f + 1) * self.padded], &query.codes);
      let d = self.fine_snorm[f] + query.snorm
        - 2.0 * self.fine_scales[f] * query.scale * dot as f32;
      out.push((d, f));
      f += 1;
    }
  }

  /// Probe widths for a requested top-`take` query. `nprobe` scales the build-calibrated
  /// `default_nprobe` with the shared `beam_width` contract: full `default_nprobe` at
  /// production `take = 100` (`beam_width = 200`), fewer for tiny probes (e.g. `take = 1` in
  /// `calibrate_semantic_cutover`), more for filtered overfetches (`take = 400`). Above the
  /// calibrated point the coarse fan-out scales by the same ratio, so the wider `nprobe` is
  /// drawn from proportionally more coarse buckets.
  pub(crate) fn probes_for_take(&self, take: usize) -> ProbeWidth {
    if self.k_fine_total == 0 {
      return ProbeWidth {
        nprobe: 0,
        probe_coarse: 0,
      };
    }
    let beam = crate::index::beam_width(take, self.n.max(1));
    let nprobe = self
      .default_nprobe
      .saturating_mul(beam)
      .div_ceil(CALIBRATION_SEARCH_L)
      .clamp(1, self.k_fine_total);
    let probe_coarse = if nprobe <= self.default_nprobe {
      self.default_probe_coarse
    } else {
      self
        .default_probe_coarse
        .saturating_mul(nprobe)
        .div_ceil(self.default_nprobe.max(1))
        .min(self.k_coarse)
    };
    ProbeWidth {
      nprobe,
      probe_coarse,
    }
  }

  /// Contiguous `SDOT-x4` search returning top-`take` `(orig_row, dist_sq)` ascending.
  pub(crate) fn search_rows(
    &self,
    query: &QuantQuery,
    take: usize,
    nprobe: usize,
    probe_coarse: usize,
  ) -> Vec<(u32, f32)> {
    self.search_rows_filtered(query, take, nprobe, probe_coarse, |_| true)
  }

  /// Predicate-filtered contiguous `SDOT-x4` IVF search returning top-`take` admitted
  /// `(orig_row, dist_sq)` ascending without scanning unadmitted rows into the heap.
  pub(crate) fn search_rows_filtered(
    &self,
    query: &QuantQuery,
    take: usize,
    nprobe: usize,
    probe_coarse: usize,
    admit_row_idx: impl Fn(u32) -> bool,
  ) -> Vec<(u32, f32)> {
    if self.n == 0 || take == 0 || self.k_fine_total == 0 {
      return Vec::new();
    }
    let take = take.min(self.n);
    let lists = self.select_fine_lists(query, nprobe, probe_coarse);
    let use_prefix = self.prefix > 0 && query.prefix_energy_dominant;
    let has_dups = (self.flags & IVF_FLAG_SOAR) != 0;
    let mut heap: std::collections::BinaryHeap<RowHeapEntry> =
      std::collections::BinaryHeap::with_capacity(take + 1);
    let mut seen_in_heap = if has_dups {
      Some(VisitSet::new(take.saturating_mul(4)))
    } else {
      None
    };

    for fid in lists {
      let start = self.list_offsets[fid] as u32;
      let end = self.list_offsets[fid + 1] as u32;
      let mut pos = start;
      while pos + 4 <= end {
        let group = [pos, pos + 1, pos + 2, pos + 3];
        if use_prefix && heap.len() == take {
          let (dots, lbs) = self.dist_posting_prefix_lb_x4(group, query);
          let worst_d = heap.peek().map_or(f32::INFINITY, |w| w.0);
          for k in 0..4 {
            let p = group[k];
            let orig = self.posting_rows[p as usize];
            if lbs[k] > worst_d || !admit_row_idx(orig) {
              continue;
            }
            let d = self.finish_posting_dist_from_prefix(p, dots[k], query);
            admit_row(&mut heap, &mut seen_in_heap, take, d, orig);
          }
        } else {
          let dists = self.dist_posting_to_query_x4(group, query);
          for k in 0..4 {
            let orig = self.posting_rows[group[k] as usize];
            if admit_row_idx(orig) {
              admit_row(&mut heap, &mut seen_in_heap, take, dists[k], orig);
            }
          }
        }
        pos += 4;
      }
      while pos < end {
        let orig = self.posting_rows[pos as usize];
        if !admit_row_idx(orig) {
          pos += 1;
          continue;
        }
        let d = if use_prefix && heap.len() == take {
          let (dot_pre, lb) = self.dist_posting_prefix_lb(pos, query);
          let worst_d = heap.peek().map_or(f32::INFINITY, |w| w.0);
          if lb > worst_d {
            pos += 1;
            continue;
          }
          self.finish_posting_dist_from_prefix(pos, dot_pre, query)
        } else {
          self.dist_posting_to_query(pos, query)
        };
        admit_row(&mut heap, &mut seen_in_heap, take, d, orig);
        pos += 1;
      }
    }

    let mut out: Vec<RowHeapEntry> = heap.into_iter().collect();
    out.sort();
    out.into_iter().map(|RowHeapEntry(d, r)| (r, d)).collect()
  }

  /// Overlay-aware IVF search: skips tombstoned base rows (`dead[orig_row]`) and scans
  /// appended per-fine-list patch rows (`patches[fid]`) alongside each probed base list.
  pub(crate) fn search_overlay<F>(
    &self,
    query: &QuantQuery,
    take: usize,
    dead: &[bool],
    patches: &[Vec<u32>],
    dist_new: F,
  ) -> Vec<(u32, f32)>
  where
    F: Fn(u32) -> f32,
  {
    let take = take.min(dead.len());
    if take == 0 {
      return Vec::new();
    }
    let mut heap: std::collections::BinaryHeap<RowHeapEntry> =
      std::collections::BinaryHeap::with_capacity(take + 1);
    if self.k_fine_total == 0 {
      // No fine list to route through: every appended row (`n..dead.len()`) is scanned exactly.
      let mut no_dups = None;
      for row in self.n as u32..dead.len() as u32 {
        if !dead[row as usize] {
          admit_row(&mut heap, &mut no_dups, take, dist_new(row), row);
        }
      }
      let mut out: Vec<RowHeapEntry> = heap.into_iter().collect();
      out.sort();
      return out.into_iter().map(|RowHeapEntry(d, r)| (r, d)).collect();
    }
    let ProbeWidth {
      nprobe,
      probe_coarse,
    } = self.probes_for_take(take);
    let lists = self.select_fine_lists(query, nprobe, probe_coarse);
    let use_prefix = self.prefix > 0 && query.prefix_energy_dominant;
    let has_dups = (self.flags & IVF_FLAG_SOAR) != 0;
    let mut seen_in_heap = if has_dups {
      Some(VisitSet::new(take.saturating_mul(4)))
    } else {
      None
    };

    for fid in lists {
      let start = self.list_offsets[fid] as u32;
      let end = self.list_offsets[fid + 1] as u32;
      let mut pos = start;
      while pos + 4 <= end {
        let group = [pos, pos + 1, pos + 2, pos + 3];
        if use_prefix && heap.len() == take {
          let (dots, lbs) = self.dist_posting_prefix_lb_x4(group, query);
          let worst_d = heap.peek().map_or(f32::INFINITY, |w| w.0);
          for k in 0..4 {
            let p = group[k];
            let orig = self.posting_rows[p as usize];
            if dead[orig as usize] || lbs[k] > worst_d {
              continue;
            }
            let d = self.finish_posting_dist_from_prefix(p, dots[k], query);
            admit_row(&mut heap, &mut seen_in_heap, take, d, orig);
          }
        } else {
          let dists = self.dist_posting_to_query_x4(group, query);
          for k in 0..4 {
            let orig = self.posting_rows[group[k] as usize];
            if !dead[orig as usize] {
              admit_row(&mut heap, &mut seen_in_heap, take, dists[k], orig);
            }
          }
        }
        pos += 4;
      }
      while pos < end {
        let orig = self.posting_rows[pos as usize];
        if !dead[orig as usize] {
          let d = if use_prefix && heap.len() == take {
            let (dot_pre, lb) = self.dist_posting_prefix_lb(pos, query);
            let worst_d = heap.peek().map_or(f32::INFINITY, |w| w.0);
            if lb <= worst_d {
              Some(self.finish_posting_dist_from_prefix(pos, dot_pre, query))
            } else {
              None
            }
          } else {
            Some(self.dist_posting_to_query(pos, query))
          };
          if let Some(d) = d {
            admit_row(&mut heap, &mut seen_in_heap, take, d, orig);
          }
        }
        pos += 1;
      }
      if let Some(list_patches) = patches.get(fid) {
        for &new_row in list_patches {
          if !dead[new_row as usize] {
            admit_row(&mut heap, &mut seen_in_heap, take, dist_new(new_row), new_row);
          }
        }
      }
    }

    let mut out: Vec<RowHeapEntry> = heap.into_iter().collect();
    out.sort();
    out.into_iter().map(|RowHeapEntry(d, r)| (r, d)).collect()
  }

  fn measure_pool_recall(
    &self,
    probes: &[CalibrationProbe],
    oracle: &[Vec<u32>],
    pool_take: usize,
    nprobe: usize,
    probe_coarse: usize,
  ) -> PoolRecall {
    let mut recall = PoolRecall { hits: 0, want: 0 };
    for (probe, truth) in probes.iter().zip(oracle) {
      let res = self.search_rows(&probe.query, pool_take + 1, nprobe, probe_coarse);
      let pool: std::collections::HashSet<u32> = res
        .into_iter()
        .map(|(r, _)| r)
        .filter(|&r| probe.exclude != Some(r))
        .take(pool_take)
        .collect();
      recall.hits += truth.iter().filter(|t| pool.contains(*t)).count();
      recall.want += truth.len();
    }
    recall
  }
}

/// The `ANN9` fields the common 48-byte `ANN` header carries; the 32-byte IVF sub-header must
/// repeat `k_coarse`, `k_fine_total`, and `flags` exactly.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ann9Header {
  pub(crate) dim: usize,
  pub(crate) n: usize,
  pub(crate) k_coarse: usize,
  pub(crate) k_fine_total: usize,
  pub(crate) flags: u32,
  pub(crate) total_postings: usize,
}

/// How many fine lists (`nprobe`) and coarse buckets (`probe_coarse`) one search probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbeWidth {
  pub(crate) nprobe: usize,
  pub(crate) probe_coarse: usize,
}

/// Oracle neighbours a calibration search recovered (`hits`) out of all it should (`want`).
#[derive(Clone, Copy)]
struct PoolRecall {
  hits: usize,
  want: usize,
}

impl PoolRecall {
  fn ratio(self) -> f64 {
    if self.want == 0 { 1.0 } else { self.hits as f64 / self.want as f64 }
  }
}

/// Quantize a normalized `dim`-length query vector into `QuantQuery` with `padded` stride
/// and `prefix` Cauchy-Schwarz split (shared with `QuantMatrix::quantize_query`).
fn quantize_query_vec(dim: usize, padded: usize, prefix: usize, query: &[f32]) -> QuantQuery {
  let mut codes = vec![0i8; padded];
  let take = dim.min(query.len());
  let (scale, snorm) = quantize_row(&query[..take], &mut codes[..take]);
  let suffix_norm = suffix_norm_of(&codes, scale, prefix);
  let prefix_energy_dominant = if prefix > 0 && scale > 0.0 {
    let pre_n2: i64 = codes[..prefix].iter().map(|&c| (c as i64) * (c as i64)).sum();
    let suf_n2: i64 = codes[prefix..].iter().map(|&c| (c as i64) * (c as i64)).sum();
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

#[cfg(test)]
mod tests {
  use super::*;
  use crate::index::AnnIndex;

  const DIM: usize = 16;

  fn unit(axis: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[axis] = 1.0;
    v
  }

  #[test]
  fn zero_dimension_build_is_invalid_data() {
    for ids in [Vec::new(), vec![0u64, 1, 2, 3]] {
      match IvfI8::build_streaming(0, &ids, |_, _| {}, false) {
        Ok(_) => panic!("a zero-dimension tier built over {} rows", ids.len()),
        Err(err) => assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}"),
      }
    }
  }

  #[test]
  fn huge_take_returns_every_row_without_sizing_the_heap_by_take() {
    let n = 10usize;
    let index = AnnIndex::build_rows_ivf(DIM, (0..n as u64).collect(), false, |i, dst| {
      dst.copy_from_slice(&unit(i % DIM))
    });
    let query = unit(0);
    let hits = index.search(&query, usize::MAX / 2);
    assert_eq!(hits.len(), n);
    assert_eq!(hits.first().map(|hit| hit.0), Some(0));
    let mut overlay = crate::AnnOverlay::adopt(index).expect("ivf tier adopts");
    overlay.insert(99, &unit(1));
    let pool = overlay.search_pool(&query, usize::MAX / 2);
    assert_eq!(pool.len(), n + 1);
    assert!(pool.iter().any(|hit| hit.0 == 99));
  }

  fn mix(parts: &[(usize, f32)]) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    for &(axis, w) in parts {
      v[axis] += w;
    }
    crate::normalize(&mut v);
    v
  }

  fn quantized(rows: &[Vec<f32>]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let mut codes = vec![0i8; rows.len() * DIM];
    let (mut scales, mut snorms) = (Vec::new(), Vec::new());
    for (row, dst) in rows.iter().zip(codes.chunks_mut(DIM)) {
      let (scale, snorm) = quantize_row(row, dst);
      scales.push(scale);
      snorms.push(snorm);
    }
    (codes, scales, snorms)
  }

  /// A tier laid out by hand (`padded = DIM`, no prefix split): coarse centroid `c` owns the
  /// next `fine_per_coarse[c]` fine lists (zero allowed, as in pre-compaction files), and fine
  /// list `f` has centroid `fine[f]` and holds `lists[f]`. Pins layouts k-means won't produce
  /// on demand.
  fn handmade(
    coarse: &[Vec<f32>],
    fine_per_coarse: &[usize],
    fine: &[Vec<f32>],
    lists: &[Vec<Vec<f32>>],
    default_nprobe: usize,
    default_probe_coarse: usize,
  ) -> IvfI8 {
    let rows: Vec<Vec<f32>> = lists.iter().flatten().cloned().collect();
    let n = rows.len();
    let mut list_offsets = vec![0u64];
    for list in lists {
      list_offsets.push(list_offsets[list_offsets.len() - 1] + list.len() as u64);
    }
    let mut coarse_fine_offsets = vec![0u64];
    for &owned in fine_per_coarse {
      coarse_fine_offsets.push(coarse_fine_offsets[coarse_fine_offsets.len() - 1] + owned as u64);
    }
    let (codes, scales, snorm) = quantized(&rows);
    let (coarse_codes, coarse_scales, coarse_snorm) = quantized(coarse);
    let (fine_codes, fine_scales, fine_snorm) = quantized(fine);
    IvfI8 {
      dim: DIM,
      padded: DIM,
      prefix: 0,
      n,
      total_postings: n,
      k_coarse: coarse.len(),
      k_fine_total: fine.len(),
      default_nprobe,
      default_probe_coarse,
      flags: 0,
      list_offsets: PodColumn::from_vec(list_offsets),
      coarse_fine_offsets: PodColumn::from_vec(coarse_fine_offsets),
      orig_to_posting: PodColumn::from_vec((0..n as u32).collect()),
      posting_rows: PodColumn::from_vec((0..n as u32).collect()),
      scales: PodColumn::from_vec(scales),
      snorm: PodColumn::from_vec(snorm),
      suffix_norm: PodColumn::from_vec(vec![0.0; n]),
      coarse_scales: PodColumn::from_vec(coarse_scales),
      coarse_snorm: PodColumn::from_vec(coarse_snorm),
      fine_scales: PodColumn::from_vec(fine_scales),
      fine_snorm: PodColumn::from_vec(fine_snorm),
      coarse_codes: PodColumn::from_vec(coarse_codes),
      fine_codes: PodColumn::from_vec(fine_codes),
      codes: PodColumn::from_vec(codes),
      backing_file: None,
    }
  }

  fn assign(ivf: &IvfI8, row: &[f32]) -> Option<usize> {
    let (codes, scales, snorms) = quantized(&[row.to_vec()]);
    ivf.assign_fine_centroid(&codes, scales[0], snorms[0])
  }

  #[test]
  fn inserts_route_around_coarse_buckets_that_own_no_fine_list() {
    // Trailing empty bucket: the nearest coarse centroid (e1) owns nothing, so the only
    // fine list (0) must take the row.
    let trailing = handmade(
      &[unit(0), unit(1)],
      &[1, 0],
      &[unit(0)],
      &[vec![unit(0), unit(2)]],
      1,
      1,
    );
    assert_eq!(assign(&trailing, &unit(1)), Some(0));

    // Middle empty bucket: nearest is e1 (empty), next nearest is e0, whose list is 0 —
    // not list 1, which belongs to e2.
    let middle = handmade(
      &[unit(0), unit(1), unit(2)],
      &[1, 0, 1],
      &[unit(0), unit(2)],
      &[vec![unit(0)], vec![unit(2)]],
      1,
      1,
    );
    assert_eq!(assign(&middle, &mix(&[(1, 1.0), (0, 0.5)])), Some(0));
    assert_eq!(assign(&middle, &mix(&[(1, 1.0), (2, 0.5)])), Some(1));
  }

  #[test]
  fn fine_list_selection_widens_until_it_holds_nprobe_lists() {
    let axes = [0usize, 1, 2, 3];
    let ivf = handmade(
      &axes.map(unit),
      &[1, 1, 1, 1],
      &axes.map(unit),
      &axes.map(|a| vec![unit(a)]),
      1,
      1,
    );
    let query = ivf.quantize_query(&mix(&[(0, 1.0), (1, 0.9), (2, 0.8), (3, 0.7)]));
    assert_eq!(ivf.select_fine_lists(&query, 3, 1), vec![0, 1, 2]);
    // A probed bucket that owns no list must not eat one of the `nprobe` slots.
    let gappy = handmade(
      &[unit(0), unit(1), unit(2)],
      &[0, 1, 1],
      &[unit(1), unit(2)],
      &[vec![unit(1)], vec![unit(2)]],
      1,
      1,
    );
    let query = gappy.quantize_query(&mix(&[(0, 1.0), (1, 0.6), (2, 0.5)]));
    assert_eq!(gappy.select_fine_lists(&query, 2, 2), vec![0, 1]);
  }

  #[test]
  fn overfetch_probes_scale_the_coarse_fanout_with_nprobe() {
    // 4 coarse buckets, one 100-row fine list each; calibrated at 1 list from 1 bucket.
    let axes = [0usize, 1, 2, 3];
    let lists: Vec<Vec<Vec<f32>>> = axes
      .iter()
      .map(|&a| {
        (0..100)
          .map(|i| mix(&[(a, 1.0), (4 + i % 12, 0.01)]))
          .collect()
      })
      .collect();
    let ivf = handmade(
      &axes.map(unit),
      &[1, 1, 1, 1],
      &axes.map(unit),
      &lists,
      1,
      1,
    );
    // beam_width(100, 400) = 200 = the calibration beam; beam_width(400, 400) = 400.
    assert_eq!(
      ivf.probes_for_take(100),
      ProbeWidth {
        nprobe: 1,
        probe_coarse: 1
      }
    );
    assert_eq!(
      ivf.probes_for_take(400),
      ProbeWidth {
        nprobe: 2,
        probe_coarse: 2
      }
    );

    // The overfetch scans both lists it asked for: every row of the two nearest buckets.
    let query = ivf.quantize_query(&mix(&[(0, 1.0), (1, 0.5)]));
    let dead = vec![false; ivf.n];
    let rows = ivf.search_overlay(&query, 400, &dead, &[], |_| f32::INFINITY);
    assert_eq!(rows.len(), 200);
    assert!(
      rows.iter().all(|&(row, _)| row < 200),
      "rows outside the two nearest lists"
    );
  }

  /// Rows that equal `query` except one coordinate nudged by a few ULPs: every distance sits
  /// within rounding of every other, the regime where an f64 bound can overshoot an f32 score.
  fn near_ties(trial: u64, n: usize, dim: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut state = trial + 233;
    let mut query = vec![0.0f32; dim];
    for x in &mut query[..dim / 2] {
      state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
      *x = (state >> 40) as f32 / 16_777_216.0 - 0.5;
    }
    let rows = (0..n)
      .map(|i| {
        let mut v = query.clone();
        let c = i % (dim / 2);
        v[c] = f32::from_bits(v[c].to_bits().wrapping_add((i * 197 % 2000) as u32));
        v
      })
      .collect();
    (query, rows)
  }

  #[test]
  fn prefix_bound_never_exceeds_the_f32_score_it_prunes_against() {
    let (dim, n) = (128, 512);
    let mut overshoots = Vec::new();
    for trial in 0..16u64 {
      let (query, rows) = near_ties(trial, n, dim);
      let index = AnnIndex::build_rows_ivf(dim, (0..n as u64).collect(), false, |i, dst| {
        dst.copy_from_slice(&rows[i])
      });
      let ivf = index.ivf.as_ref().expect("ivf tier");
      assert!(ivf.prefix > 0, "dim 128 must split a prefix");
      let mut q = query.clone();
      crate::normalize(&mut q);
      let q = ivf.quantize_query(&q);
      for pos in 0..ivf.total_postings as u32 {
        let (dot_pre, lb) = ivf.dist_posting_prefix_lb(pos, &q);
        let d = ivf.finish_posting_dist_from_prefix(pos, dot_pre, &q);
        if lb > d {
          overshoots.push((trial, pos, lb, d));
        }
      }
      for start in (0..ivf.total_postings as u32 / 4 * 4).step_by(4) {
        let group = [start, start + 1, start + 2, start + 3];
        let (dots, lbs) = ivf.dist_posting_prefix_lb_x4(group, &q);
        for k in 0..4 {
          let d = ivf.finish_posting_dist_from_prefix(group[k], dots[k], &q);
          if lbs[k] > d {
            overshoots.push((trial, group[k], lbs[k], d));
          }
        }
      }
    }
    assert!(
      overshoots.is_empty(),
      "bound above the score it prunes: {:?}",
      &overshoots[..overshoots.len().min(4)]
    );
  }

  #[test]
  fn exact_scan_top1_matches_the_exhaustive_order_on_near_ties() {
    let (dim, n) = (128, 512);
    for trial in 0..32u64 {
      let (query, rows) = near_ties(trial, n, dim);
      let rows = rows
        .into_iter()
        .enumerate()
        .map(|(i, v)| (i as u64, v))
        .collect();
      let index = AnnIndex::build(dim, rows, Some(crate::index::AnnConfig::IvfI8));
      let all = index
        .scan_codes(&query, n, |_| true)
        .expect("ivf scans codes");
      let one = index
        .scan_codes(&query, 1, |_| true)
        .expect("ivf scans codes");
      assert_eq!(
        one[..],
        all[..1],
        "trial {trial}: top-1 differs from the exhaustive order"
      );
    }
  }

  #[test]
  fn exact_scan_breaks_identical_distance_ties_by_id_at_every_thread_count() {
    let (dim, n) = (128usize, 3 * crate::index::SCAN_CHUNK_ROWS as usize + 7);
    let (query, _) = near_ties(3, 1, dim);
    let ids: Vec<u64> = (0..n as u64).rev().collect();
    let index = AnnIndex::build_rows_ivf(dim, ids, false, |_, dst| dst.copy_from_slice(&query));
    let all = index
      .scan_codes(&query, n, |_| true)
      .expect("ivf scans codes");
    assert_eq!(all[0].0, 0, "identical rows rank by ascending id");
    for threads in [1, 2, 4, 8] {
      let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
      let one = pool.install(|| {
        index
          .scan_codes(&query, 1, |_| true)
          .expect("ivf scans codes")
      });
      assert_eq!(one[..], all[..1], "{threads} threads");
    }
  }
}
