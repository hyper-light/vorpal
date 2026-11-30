//! Bounded-memory co-occurrence counting at any scale: the classical two-phase
//! external aggregation. Events stream into a buffer; on overflow the buffer is
//! sorted, PRE-AGGREGATED (duplicates collapse before touching disk — gram fan-out
//! repeats pairs heavily), and appended to a scratch file as one sorted run; finished
//! counts stream back through a k-way merge that re-aggregates across runs. Small
//! corpora never overflow and never touch disk — the near-zero-baseline law — while
//! kernel/Meta-scale corpora hold RAM proportional to ONE buffer plus merge cursors,
//! never to the event volume (measured elsewhere: joint-gram events reach ~10 GB at
//! kernel scale and ~20× that at Meta scale if materialized).
//!
//! Every size here is derived, not tuned: the buffer follows the classical ONE-pass
//! external-merge balance `M ≥ √(N·page/pair)` (Knuth §5.4) with a floor from the
//! EXISTING policy clamp (`ResourcePolicy::arena_chunk_bytes`), and the merge fan-in
//! comes from the probed page size (one page of read-ahead per cursor).
//! Determinism: runs are sorted and pre-aggregated, the k-way merge re-aggregates
//! under a total order, and the output stream is a pure function of the aggregated
//! MULTISET — run partitioning, file layout, and feed parallelism are invisible to
//! it (`CoocCounts::from_events` byte-equality, pinned by the oracle tests). That
//! invariance is what lets [`count_ranges`] feed events in PARALLEL: each fixed
//! document range sorts and aggregates locally into one run per counter, appended
//! through a small writer pool, and the merged stream cannot tell the difference.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// One aggregated record on disk: (min id, max id, count), little-endian, 16 bytes.
const RECORD_BYTES: usize = 16;
/// Hard ceiling on simultaneously open merge-run file descriptors: safely below the
/// default process soft FD limits across macOS (256), Windows CRT (512), and Linux
/// (1024), leaving ample headroom for KG mmaps, sockets, and stdout/stderr.
const MAX_OPEN_MERGE_FDS: usize = 64;

#[inline]
fn pack_pair(a: u32, b: u32) -> u64 {
  ((a.min(b) as u64) << 32) | (a.max(b) as u64)
}

#[inline]
fn unpack_pair(key: u64) -> (u32, u32) {
  ((key >> 32) as u32, key as u32)
}

/// Deterministic base-256 LSD radix sort over packed `u64` pair keys `((a << 32) | b)`.
/// Computes all 8 byte histograms in a single unrolled pass and skips any byte position
/// where all keys share the same value. Bit-identical to `slice::sort_unstable` and reuses
/// caller-provided `scratch`.
pub(crate) fn radix_sort_u64(keys: &mut Vec<u64>, scratch: &mut Vec<u64>) {
  let n = keys.len();
  if n < 256 {
    keys.sort_unstable();
    return;
  }
  let mut h0 = [0usize; 256];
  let mut h1 = [0usize; 256];
  let mut h2 = [0usize; 256];
  let mut h3 = [0usize; 256];
  let mut h4 = [0usize; 256];
  let mut h5 = [0usize; 256];
  let mut h6 = [0usize; 256];
  let mut h7 = [0usize; 256];
  for &k in keys.iter() {
    h0[(k & 0xFF) as usize] += 1;
    h1[((k >> 8) & 0xFF) as usize] += 1;
    h2[((k >> 16) & 0xFF) as usize] += 1;
    h3[((k >> 24) & 0xFF) as usize] += 1;
    h4[((k >> 32) & 0xFF) as usize] += 1;
    h5[((k >> 40) & 0xFF) as usize] += 1;
    h6[((k >> 48) & 0xFF) as usize] += 1;
    h7[((k >> 56) & 0xFF) as usize] += 1;
  }
  let hists = [&h0, &h1, &h2, &h3, &h4, &h5, &h6, &h7];
  scratch.resize(n, 0);
  let mut in_scratch = false;
  for (pass, bucket) in hists.iter().enumerate() {
    let shift = pass * 8;
    let first_byte = ((if in_scratch { scratch[0] } else { keys[0] }) >> shift) & 0xFF;
    if bucket[first_byte as usize] == n {
      continue;
    }
    let mut offsets = [0usize; 256];
    let mut sum = 0usize;
    for b in 0..256 {
      offsets[b] = sum;
      sum += bucket[b];
    }
    let (src, dst): (&[u64], &mut [u64]) = if in_scratch {
      (scratch.as_slice(), keys.as_mut_slice())
    } else {
      (keys.as_slice(), scratch.as_mut_slice())
    };
    for &k in src {
      let b = ((k >> shift) & 0xFF) as usize;
      dst[offsets[b]] = k;
      offsets[b] += 1;
    }
    in_scratch = !in_scratch;
  }
  if in_scratch {
    std::mem::swap(keys, scratch);
  }
}

/// 11-bit LSD radix sort over compact 44-bit packed `(lo << 22) | hi` keys (`id_bound <= 2^22`):
/// runs at most 4 passes instead of 6 with L1-resident 2048-entry histograms.
fn radix_sort_u44(keys: &mut Vec<u64>, scratch: &mut Vec<u64>) {
  const RADIX: usize = 1 << 11;
  const MASK: u64 = (RADIX - 1) as u64;
  let n = keys.len();
  if n < 512 {
    keys.sort_unstable();
    return;
  }
  let mut h0 = vec![0usize; RADIX];
  let mut h1 = vec![0usize; RADIX];
  let mut h2 = vec![0usize; RADIX];
  let mut h3 = vec![0usize; RADIX];
  for &k in keys.iter() {
    h0[(k & MASK) as usize] += 1;
    h1[((k >> 11) & MASK) as usize] += 1;
    h2[((k >> 22) & MASK) as usize] += 1;
    h3[((k >> 33) & MASK) as usize] += 1;
  }
  let hists = [&h0, &h1, &h2, &h3];
  scratch.resize(n, 0);
  let mut in_scratch = false;
  let mut offsets = vec![0usize; RADIX];
  for (pass, bucket) in hists.iter().enumerate() {
    let shift = pass * 11;
    let first_digit = ((if in_scratch { scratch[0] } else { keys[0] }) >> shift) & MASK;
    if bucket[first_digit as usize] == n {
      continue;
    }
    let mut sum = 0usize;
    for b in 0..RADIX {
      offsets[b] = sum;
      sum += bucket[b];
    }
    let (src, dst): (&[u64], &mut [u64]) = if in_scratch {
      (scratch.as_slice(), keys.as_mut_slice())
    } else {
      (keys.as_slice(), scratch.as_mut_slice())
    };
    for &k in src {
      let b = ((k >> shift) & MASK) as usize;
      dst[offsets[b]] = k;
      offsets[b] += 1;
    }
    in_scratch = !in_scratch;
  }
  if in_scratch {
    std::mem::swap(keys, scratch);
  }
}

fn spill_writer_cap(page_bytes: usize) -> usize {
  page_bytes.saturating_mul(64).max(1 << 20)
}

fn spill_reader_cap(page_bytes: usize) -> usize {
  page_bytes.saturating_mul(4).max(64 * 1024)
}

/// Derive the event-buffer capacity (in events) for an expected total: `√N` balanced
/// against the policy's arena clamp as the floor (small corpora stay entirely in the
/// buffer; the floor is the SAME 64 KiB–2 MiB clamp every batch structure uses).
pub fn buffer_events_for(
  expected_events: u64,
  page_bytes: usize,
  arena_chunk_bytes: usize,
) -> usize {
  // The classical ONE-merge-pass external-sort balance: a buffer of M events yields
  // ≈ N/M sorted runs and k-way-merges buffer_bytes/page_bytes of them at once, so a
  // single level suffices when N/M ≤ M·pair_bytes/page_bytes ⇒
  // M ≥ √(N · page_bytes / pair_bytes) (Knuth, TAOCP vol. 3 §5.4 merge balance).
  // The earlier plain √N dropped the page factor — measured at kernel scale as ~4,200
  // runs through TWO merge levels, 56 s of pure rewrite I/O. The policy arena chunk
  // stays as the floor so tiny corpora keep their zero-spill fast path; N is a sizing
  // ESTIMATE shaping only the buffer, never correctness.
  let pair_bytes = std::mem::size_of::<(u32, u32)>();
  let balanced = ((expected_events as f64) * (page_bytes.max(1) as f64) / pair_bytes as f64)
    .sqrt()
    .ceil() as usize;
  let floor_events = arena_chunk_bytes / pair_bytes;
  balanced.max(floor_events).max(1)
}

/// Streaming pair counter with spill-to-scratch overflow.
pub struct SpillCounter {
  scratch_path: PathBuf,
  buffer: Vec<u64>,
  sort_scratch: Vec<u64>,
  buffer_cap: usize,
  /// Per sorted run: record count (runs are appended back-to-back in file order).
  run_records: Vec<u64>,
  writer: Option<BufWriter<File>>,
  marginals: Vec<u64>,
  total_events: u64,
  /// Merge fan-in: cursors per merge pass (page-sized read-ahead per cursor).
  fan_in: usize,
  /// Probed I/O granularity — every merge cursor's read-ahead buffer.
  page_bytes: usize,
}

impl SpillCounter {
  /// `scratch_path`: where overflow runs live (created lazily on first spill; the
  /// caller owns the directory and sweeps leftovers). `buffer_cap`: from
  /// [`buffer_events_for`]. `page_bytes`: the probed I/O granularity
  /// (`HardwareProbe::base_page_bytes`) — it sizes each merge cursor's read-ahead and
  /// thereby the fan-in.
  pub fn new(scratch_path: PathBuf, buffer_cap: usize, page_bytes: usize) -> SpillCounter {
    let buffer_cap = buffer_cap.max(1);
    let page_bytes = page_bytes.max(RECORD_BYTES);
    let fan_in = merge_fan_in(buffer_cap, page_bytes);
    SpillCounter {
      scratch_path,
      buffer: Vec::with_capacity(buffer_cap.min(1 << 20)),
      sort_scratch: Vec::new(),
      buffer_cap,
      run_records: Vec::new(),
      writer: None,
      marginals: Vec::new(),
      total_events: 0,
      fan_in,
      page_bytes,
    }
  }

  /// Count one symmetric event (canonicalized to (min, max); both marginals credited —
  /// identical bookkeeping to `CoocCounts::add_document`).
  pub fn push(&mut self, a: u32, b: u32) -> Result<(), String> {
    let (lo, hi) = (a.min(b), a.max(b));
    let max_id = hi as usize;
    if self.marginals.len() <= max_id {
      self.marginals.resize(max_id + 1, 0);
    }
    self.marginals[lo as usize] += 1;
    self.marginals[hi as usize] += 1;
    self.total_events += 1;
    self.buffer.push(pack_pair(lo, hi));
    if self.buffer.len() >= self.buffer_cap {
      self.spill()?;
    }
    Ok(())
  }

  fn spill(&mut self) -> Result<(), String> {
    if self.buffer.is_empty() {
      return Ok(());
    }
    radix_sort_u64(&mut self.buffer, &mut self.sort_scratch);
    if self.writer.is_none() {
      let file = File::create(&self.scratch_path)
        .map_err(|e| format!("creating spill scratch {}: {e}", self.scratch_path.display()))?;
      self.writer = Some(BufWriter::with_capacity(spill_writer_cap(self.page_bytes), file));
    }
    let writer = self
      .writer
      .as_mut()
      .ok_or("spill writer vanished (invariant)")?;
    let mut records = 0u64;
    let mut index = 0usize;
    while index < self.buffer.len() {
      let key = self.buffer[index];
      let mut run = 0u64;
      while index < self.buffer.len() && self.buffer[index] == key {
        run += 1;
        index += 1;
      }
      let (a, b) = unpack_pair(key);
      write_record(writer, a, b, run)?;
      records += 1;
    }
    self.run_records.push(records);
    self.buffer.clear();
    Ok(())
  }

  /// Finish counting. In-buffer-only corpora yield an in-memory aggregate (no disk was
  /// ever touched); spilled corpora flush the last run and merge down to at most
  /// `fan_in` runs so the final streaming pass is a single bounded k-way merge.
  pub fn finish(mut self) -> Result<SpilledCounts, String> {
    if self.writer.is_none() {
      // Pure in-memory path: aggregate the buffer exactly like a spill would, minus
      // the file.
      radix_sort_u64(&mut self.buffer, &mut self.sort_scratch);
      let mut records = Vec::new();
      let mut index = 0usize;
      while index < self.buffer.len() {
        let key = self.buffer[index];
        let mut run = 0u64;
        while index < self.buffer.len() && self.buffer[index] == key {
          run += 1;
          index += 1;
        }
        let (a, b) = unpack_pair(key);
        records.push((a, b, run));
      }
      return Ok(SpilledCounts {
        source: CountSource::Memory(records),
        marginals: self.marginals,
        total_events: self.total_events,
        fan_in: self.fan_in,
        page_bytes: self.page_bytes,
      });
    }
    self.spill()?;
    let mut writer = self.writer.take().ok_or("spill writer vanished (invariant)")?;
    writer
      .flush()
      .map_err(|e| format!("flushing spill runs: {e}"))?;
    drop(writer);
    // Convert the back-to-back run lengths into segment runs, then merge levels until
    // one bounded k-way pass can stream everything.
    let mut runs = Vec::with_capacity(self.run_records.len());
    let mut offset_records = 0u64;
    for &records in &self.run_records {
      runs.push(SegmentRun {
        file: 0,
        offset_records,
        records,
      });
      offset_records += records;
    }
    let (files, runs) = compact_to_fan_in(
      vec![self.scratch_path.clone()],
      runs,
      self.fan_in,
      self.page_bytes,
      &self.scratch_path,
    )?;
    Ok(SpilledCounts {
      source: CountSource::Runs { files, runs },
      marginals: self.marginals,
      total_events: self.total_events,
      fan_in: self.fan_in,
      page_bytes: self.page_bytes,
    })
  }
}

/// One sorted, pre-aggregated run: which scratch file holds it, its first record's
/// offset (in RECORDS), and its record count. Runs may spread across several files
/// (the parallel feed writes through a writer pool); only the SET of runs determines
/// the merged stream — file layout never affects a bit.
#[derive(Clone, Copy)]
struct SegmentRun {
  file: u32,
  offset_records: u64,
  records: u64,
}

enum CountSource {
  Memory(Vec<(u32, u32, u64)>),
  Runs {
    files: Vec<PathBuf>,
    runs: Vec<SegmentRun>,
  },
}

/// Compact to at most `fan_in` runs while NEVER exceeding `fan_in` simultaneously open
/// input file descriptors (safe under macOS's 256 soft FD limit, Windows' 512 CRT limit,
/// and Linux containers at any scale). Each pass groups runs into fixed-width batches
/// (≤ `min(fan_in, 16)` runs per merge task) and executes waves whose total concurrent
/// input FDs stay ≤ `fan_in`; superseded scratch files are removed only after every
/// cursor referencing them has dropped (Windows-safe). Partition-invariant → bit-identical.
fn compact_to_fan_in(
  mut files: Vec<PathBuf>,
  mut runs: Vec<SegmentRun>,
  fan_in: usize,
  page_bytes: usize,
  name_base: &Path,
) -> Result<(Vec<PathBuf>, Vec<SegmentRun>), String> {
  use rayon::prelude::*;
  let fan_in = fan_in.clamp(2, MAX_OPEN_MERGE_FDS);
  let mut level = 0usize;
  while runs.len() > fan_in {
    // Target per-task merge width: at most 16 runs (or fan_in if smaller), giving wide
    // reduction per pass while allowing multiple groups to run concurrently within `fan_in` FDs.
    let group_width = fan_in.clamp(2, 16);
    let groups: Vec<&[SegmentRun]> = runs.chunks(group_width).collect();
    let max_parallel_groups = (fan_in / group_width).max(1);
    let mut new_files = Vec::with_capacity(groups.len());
    let mut new_runs = Vec::with_capacity(groups.len());

    // Process waves of at most `max_parallel_groups` tasks in parallel so total open
    // input FDs across all rayon workers never exceeds `fan_in`.
    let mut global_group_idx = 0usize;
    for wave in groups.chunks(max_parallel_groups) {
      let base_idx = global_group_idx;
      let merged: Vec<Result<(PathBuf, u64), String>> = wave
        .par_iter()
        .enumerate()
        .map(|(local_idx, group)| {
          let group_index = base_idx + local_idx;
          let path = name_base.with_extension(format!("m{level}_{group_index}"));
          let file = File::create(&path)
            .map_err(|e| format!("creating merge level {}: {e}", path.display()))?;
          let mut writer = BufWriter::with_capacity(spill_writer_cap(page_bytes), file);
          let mut cursors = Vec::with_capacity(group.len());
          for run in *group {
            let source = files
              .get(run.file as usize)
              .ok_or("run references a missing scratch file (invariant)")?;
            cursors.push(RunCursor::open(
              source,
              run.offset_records * RECORD_BYTES as u64,
              run.records,
              page_bytes,
            )?);
          }
          let mut records = 0u64;
          merge_cursors(cursors, &mut |a, b, count| {
            write_record(&mut writer, a, b, count)?;
            records += 1;
            Ok(())
          })?;
          writer
            .flush()
            .map_err(|e| format!("flushing merge level: {e}"))?;
          Ok((path, records))
        })
        .collect();
      global_group_idx += wave.len();
      for outcome in merged {
        let (path, records) = outcome?;
        new_runs.push(SegmentRun {
          file: new_files.len() as u32,
          offset_records: 0,
          records,
        });
        new_files.push(path);
      }
    }
    for file in &files {
      let _ = std::fs::remove_file(file);
    }
    files = new_files;
    runs = new_runs;
    level += 1;
  }
  Ok((files, runs))
}

/// Finished counts: marginals + a re-streamable, ascending, fully aggregated pair
/// iterator — the exact information `CoocCounts` holds, without the memory.
pub struct SpilledCounts {
  source: CountSource,
  marginals: Vec<u64>,
  total_events: u64,
  fan_in: usize,
  page_bytes: usize,
}

impl SpilledCounts {
  pub fn total_events(&self) -> u64 {
    self.total_events
  }

  pub fn marginal(&self, id: u32) -> u64 {
    self.marginals.get(id as usize).copied().unwrap_or(0)
  }

  pub fn marginals(&self) -> &[u64] {
    &self.marginals
  }

  /// Pull-based stream over every aggregated pair, ascending (min, max). Re-streamable:
  /// each call opens fresh cursors — callers make as many passes as they need
  /// (marginal-dependent transforms, CSR sizing, CSR fill), and pull semantics let two
  /// streams be ZIPPED (the σ half-split difference walks two of these in lockstep).
  pub fn iter(&self) -> Result<PairIter<'_>, String> {
    match &self.source {
      CountSource::Memory(records) => Ok(PairIter {
        inner: PairIterInner::Memory(records.iter()),
      }),
      CountSource::Runs { files, runs } => {
        debug_assert!(runs.len() <= self.fan_in);
        let mut cursors = Vec::with_capacity(runs.len());
        for run in runs {
          let path = files
            .get(run.file as usize)
            .ok_or("run references a missing scratch file (invariant)")?;
          cursors.push(RunCursor::open(
            path,
            run.offset_records * RECORD_BYTES as u64,
            run.records,
            self.page_bytes,
          )?);
        }
        Ok(PairIter {
          inner: PairIterInner::Runs {
            merge: RunMerge::new(cursors),
          },
        })
      }
    }
  }

  /// Callback convenience over [`SpilledCounts::iter`].
  pub fn for_each_pair(&self, mut consumer: impl FnMut(u32, u32, u64)) -> Result<(), String> {
    for item in self.iter()? {
      let (a, b, count) = item?;
      consumer(a, b, count);
    }
    Ok(())
  }

  /// Remove any scratch backing (the success path; absent for in-memory counts).
  pub fn delete(self) -> Result<(), String> {
    if let CountSource::Runs { files, .. } = self.source {
      for path in files {
        std::fs::remove_file(&path).map_err(|e| format!("removing {}: {e}", path.display()))?;
      }
    }
    Ok(())
  }
}

fn write_record(writer: &mut BufWriter<File>, a: u32, b: u32, count: u64) -> Result<(), String> {
  let mut record = [0u8; RECORD_BYTES];
  record[0..4].copy_from_slice(&a.to_le_bytes());
  record[4..8].copy_from_slice(&b.to_le_bytes());
  record[8..16].copy_from_slice(&count.to_le_bytes());
  writer
    .write_all(&record)
    .map_err(|e| format!("writing spill record: {e}"))
}

struct RunCursor {
  reader: BufReader<File>,
  remaining: u64,
  head: Option<(u32, u32, u64)>,
}

impl RunCursor {
  fn open(path: &std::path::Path, offset: u64, records: u64, page_bytes: usize) -> Result<Self, String> {
    let mut file = File::open(path).map_err(|e| format!("opening run: {e}"))?;
    file
      .seek(SeekFrom::Start(offset))
      .map_err(|e| format!("seeking run: {e}"))?;
    let mut cursor = RunCursor {
      reader: BufReader::with_capacity(spill_reader_cap(page_bytes), file),
      remaining: records,
      head: None,
    };
    cursor.advance()?;
    Ok(cursor)
  }

  fn advance(&mut self) -> Result<(), String> {
    if self.remaining == 0 {
      self.head = None;
      return Ok(());
    }
    let mut record = [0u8; RECORD_BYTES];
    self
      .reader
      .read_exact(&mut record)
      .map_err(|e| format!("reading spill record: {e}"))?;
    self.remaining -= 1;
    let a = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
    let b = u32::from_le_bytes([record[4], record[5], record[6], record[7]]);
    let count = u64::from_le_bytes([
      record[8], record[9], record[10], record[11], record[12], record[13], record[14],
      record[15],
    ]);
    self.head = Some((a, b, count));
    Ok(())
  }
}

/// K-way merge of the sorted runs in `path` (concatenated, `runs[i]` records each),
/// re-aggregating equal pairs across runs, streaming ascending output.
/// The streaming pair iterator behind [`SpilledCounts::iter`].
pub struct PairIter<'a> {
  inner: PairIterInner<'a>,
}

enum PairIterInner<'a> {
  Memory(std::slice::Iter<'a, (u32, u32, u64)>),
  Runs { merge: RunMerge },
}

impl Iterator for PairIter<'_> {
  type Item = Result<(u32, u32, u64), String>;

  fn next(&mut self) -> Option<Self::Item> {
    match &mut self.inner {
      PairIterInner::Memory(iter) => iter.next().map(|&record| Ok(record)),
      PairIterInner::Runs { merge } => merge.next_pair().transpose(),
    }
  }
}

/// K-way aggregating merge over run cursors: a min-heap of `(pair, cursor)` heads
/// costs O(log k) per record instead of two O(k) head scans — measured at kernel
/// scale, the linear form put ~176 s of pure head-scanning into the σ and CSR
/// streaming passes once the one-level merge balance left ~700 live runs. Every run
/// holds at most one record per key (runs are aggregated at birth), so draining a
/// key pops each contributing cursor exactly once; counts are integers, so the
/// summation order cannot change a single bit.
struct RunMerge {
  cursors: Vec<RunCursor>,
  heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>>,
}

impl RunMerge {
  fn new(cursors: Vec<RunCursor>) -> Self {
    let mut heap = std::collections::BinaryHeap::with_capacity(cursors.len());
    for (index, cursor) in cursors.iter().enumerate() {
      if let Some((a, b, _)) = cursor.head {
        heap.push(std::cmp::Reverse((pack_pair(a, b), index)));
      }
    }
    RunMerge { cursors, heap }
  }

  /// The smallest head across cursors, ALL equal heads drained and summed
  /// (aggregation makes cursor order irrelevant to the output). `Ok(None)` = every
  /// cursor exhausted.
  fn next_pair(&mut self) -> Result<Option<(u32, u32, u64)>, String> {
    let Some(&std::cmp::Reverse((key, _))) = self.heap.peek() else {
      return Ok(None);
    };
    let mut total = 0u64;
    while let Some(&std::cmp::Reverse((head, index))) = self.heap.peek() {
      if head != key {
        break;
      }
      self.heap.pop();
      let cursor = &mut self.cursors[index];
      let Some((_, _, count)) = cursor.head else {
        return Err("merge heap referenced an exhausted cursor (invariant)".to_string());
      };
      total += count;
      cursor.advance()?;
      if let Some((a, b, _)) = cursor.head {
        self.heap.push(std::cmp::Reverse((pack_pair(a, b), index)));
      }
    }
    let (a, b) = unpack_pair(key);
    Ok(Some((a, b, total)))
  }
}

/// Callback loop over [`RunMerge`] (the merge-level writer path).
fn merge_cursors(
  cursors: Vec<RunCursor>,
  consumer: &mut impl FnMut(u32, u32, u64) -> Result<(), String>,
) -> Result<(), String> {
  let mut merge = RunMerge::new(cursors);
  while let Some((a, b, count)) = merge.next_pair()? {
    consumer(a, b, count)?;
  }
  Ok(())
}

/// The k-way merge fan-in the spill law affords: how many run cursors (one page
/// each) fit inside the balanced buffer. The Knuth balance makes
/// ceil(events/buffer) land AT this fan-in, so a parallel feed that caps its range
/// count here produces one run per range per counter and consumers merge them in a
/// single level — no compaction pass (measured NET-NEGATIVE at kernel scale: ~26 s
/// of read+rewrite to save ~17 s of consumer heap depth).
pub fn merge_fan_in(buffer_events: usize, page_bytes: usize) -> usize {
  let page_bytes = page_bytes.max(RECORD_BYTES);
  ((buffer_events.max(1) * std::mem::size_of::<(u32, u32)>()) / page_bytes)
    .clamp(2, MAX_OPEN_MERGE_FDS)
}

/// PARALLEL event feed for the training co-occurrence counter:
/// `emit(range, push)` generates document range `range`'s `(a, b)` events in parallel.
/// Each range radix-sorts + pre-aggregates its packed `u64` keys locally into ONE run,
/// appended through a small writer pool; marginals and totals are integer sums
/// (order-free). The merged stream is bit-equal to the serial [`SpillCounter`] feed
/// over the same events — aggregation makes run partitioning, file layout, and
/// scheduling invisible. `id_bound` is an exclusive upper bound on every pushed id:
/// marginals pre-size ONCE per worker split and an out-of-bound id is a typed error.
pub fn count_ranges<F>(
  scratch_dir: &Path,
  range_count: usize,
  id_bound: usize,
  buffer_events: usize,
  page_bytes: usize,
  emit: F,
) -> Result<SpilledCounts, String>
where
  F: Fn(usize, &mut dyn FnMut(u32, u32)) -> Result<(), String> + Sync,
{
  use rayon::prelude::*;
  let page_bytes = page_bytes.max(RECORD_BYTES);
  let fan_in = merge_fan_in(buffer_events, page_bytes);
  let pool_size = rayon::current_num_threads().max(1);
  // A fixed pool of scratch files with lock-guarded writers. Which file a range's run
  // lands in is scheduling-shaped only; the run SET is deterministic.
  struct CounterPool {
    files: Vec<PathBuf>,
    writers: Vec<Mutex<(BufWriter<File>, u64)>>,
  }
  let writer_cap = spill_writer_cap(page_bytes);
  let mut files = Vec::with_capacity(pool_size);
  let mut writers = Vec::with_capacity(pool_size);
  for slot in 0..pool_size {
    let path = scratch_dir.join(format!("train-cooc-full-{slot}.spill"));
    let file = File::create(&path)
      .map_err(|e| format!("creating spill scratch {}: {e}", path.display()))?;
    files.push(path);
    writers.push(Mutex::new((BufWriter::with_capacity(writer_cap, file), 0u64)));
  }
  let pool = CounterPool { files, writers };
  let compact_u44 = id_bound <= (1usize << 22);

  /// Per rayon SPLIT (bounded ≈ 2×threads by `with_min_len`), reused across every
  /// range that split processes: pre-sized marginals, cleared-and-reused event, radix,
  /// and serialization scratch buffers, plus the split's accumulated runs.
  struct WorkerState {
    buffer: Vec<u64>,
    sort_scratch: Vec<u64>,
    bytes_buf: Vec<u8>,
    marginals: Vec<u64>,
    total: u64,
    runs: Vec<SegmentRun>,
    error: Option<String>,
  }
  let flush_run = |pool: &CounterPool,
                   range: usize,
                   events: &mut Vec<u64>,
                   sort_scratch: &mut Vec<u64>,
                   bytes: &mut Vec<u8>|
   -> Result<Option<SegmentRun>, String> {
    if events.is_empty() {
      return Ok(None);
    }
    if compact_u44 {
      radix_sort_u44(events, sort_scratch);
    } else {
      radix_sort_u64(events, sort_scratch);
    }
    bytes.clear();
    let mut records = 0u64;
    let mut index = 0usize;
    while index < events.len() {
      let key = events[index];
      let mut run = 0u64;
      while index < events.len() && events[index] == key {
        run += 1;
        index += 1;
      }
      let (a, b) = if compact_u44 {
        ((key >> 22) as u32, (key & ((1u64 << 22) - 1)) as u32)
      } else {
        unpack_pair(key)
      };
      bytes.extend_from_slice(&a.to_le_bytes());
      bytes.extend_from_slice(&b.to_le_bytes());
      bytes.extend_from_slice(&run.to_le_bytes());
      records += 1;
    }
    let slot = range % pool.writers.len();
    let mut guard = pool.writers[slot]
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    let offset_records = guard.1;
    guard
      .0
      .write_all(bytes)
      .map_err(|e| format!("writing spill run: {e}"))?;
    guard.1 += records;
    Ok(Some(SegmentRun {
      file: slot as u32,
      offset_records,
      records,
    }))
  };

  let min_ranges_per_split = range_count
    .div_ceil(pool_size.saturating_mul(2).max(1))
    .max(1);
  let workers: Vec<WorkerState> = (0..range_count)
    .into_par_iter()
    .with_min_len(min_ranges_per_split)
    .fold(
      || WorkerState {
        buffer: Vec::new(),
        sort_scratch: Vec::new(),
        bytes_buf: Vec::new(),
        marginals: vec![0u64; id_bound],
        total: 0,
        runs: Vec::new(),
        error: None,
      },
      |mut state, range| {
        if state.error.is_some() {
          return state;
        }
        state.buffer.clear();
        let mut out_of_bound = false;
        let emit_res = {
          let buffer = &mut state.buffer;
          let marginals = &mut state.marginals;
          let total = &mut state.total;
          emit(range, &mut |a: u32, b: u32| {
            let (lo, hi) = (a.min(b), a.max(b));
            if hi as usize >= id_bound {
              out_of_bound = true;
              return;
            }
            marginals[lo as usize] += 1;
            marginals[hi as usize] += 1;
            *total += 1;
            let key = if compact_u44 {
              ((lo as u64) << 22) | (hi as u64)
            } else {
              pack_pair(lo, hi)
            };
            buffer.push(key);
          })
        };
        if let Err(reason) = emit_res {
          state.error = Some(reason);
          return state;
        }
        if out_of_bound {
          state.error = Some(format!("event id outside bound {id_bound} (caller invariant)"));
          return state;
        }
        match flush_run(
          &pool,
          range,
          &mut state.buffer,
          &mut state.sort_scratch,
          &mut state.bytes_buf,
        ) {
          Ok(Some(run)) => state.runs.push(run),
          Ok(None) => {}
          Err(reason) => state.error = Some(reason),
        }
        state
      },
    )
    .collect();

  // Flush and explicitly drop all writer handles BEFORE compaction so their FDs are
  // released (critical on macOS 256-FD defaults and Windows unlink-while-open semantics).
  let CounterPool { files, writers } = pool;
  let mut flush_err: Option<String> = None;
  for writer in writers {
    if let Err(e) = writer
      .into_inner()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .0
      .flush()
      && flush_err.is_none()
    {
      flush_err = Some(format!("flushing spill runs: {e}"));
    }
  }
  let cleanup_files = |paths: &[PathBuf]| {
    for path in paths {
      let _ = std::fs::remove_file(path);
    }
  };
  if let Some(reason) = flush_err {
    cleanup_files(&files);
    return Err(reason);
  }
  let mut marginals: Vec<u64> = vec![0; id_bound];
  let mut total_events = 0u64;
  let mut runs = Vec::new();
  for worker in &workers {
    if let Some(reason) = &worker.error {
      cleanup_files(&files);
      return Err(reason.clone());
    }
    runs.extend_from_slice(&worker.runs);
    total_events += worker.total;
    for (total, part) in marginals.iter_mut().zip(&worker.marginals) {
      *total += part;
    }
  }
  // Bit parity with the serial marginal length: SpillCounter's vec ends at the
  // highest seen id, whose marginal is necessarily nonzero — trailing zeros trim
  // to exactly that length.
  while marginals.last() == Some(&0) {
    marginals.pop();
  }
  let name_base = files
    .first()
    .cloned()
    .unwrap_or_else(|| scratch_dir.join("train-cooc-full.spill"));
  let (files, runs) = compact_to_fan_in(files, runs, fan_in, page_bytes, &name_base)?;
  Ok(SpilledCounts {
    source: CountSource::Runs { files, runs },
    marginals,
    total_events,
    fan_in,
    page_bytes,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::learned::cooc::CoocCounts;

  fn scratch(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("vorpal-spill-{}-{name}.bin", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
  }

  fn random_events(n: usize, id_space: u32, seed: u64) -> Vec<(u32, u32)> {
    let mut state = seed.max(1);
    let mut next = move || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    (0..n)
      .map(|_| {
        let a = (next() % id_space as u64) as u32;
        let b = (next() % id_space as u64) as u32;
        (a.min(b), a.max(b))
      })
      .collect()
  }

  fn reference(events: &[(u32, u32)]) -> Vec<(u32, u32, u64)> {
    let counts = CoocCounts::from_events(events.to_vec());
    counts.pairs().map(|(&(a, b), &c)| (a, b, c)).collect()
  }

  fn collect(counts: &SpilledCounts) -> Vec<(u32, u32, u64)> {
    let mut out = Vec::new();
    counts
      .for_each_pair(|a, b, c| out.push((a, b, c)))
      .unwrap();
    out
  }

  #[test]
  fn tiny_corpora_never_touch_disk_and_match_reference() {
    let path = scratch("tiny");
    let events = random_events(500, 40, 3);
    let mut counter = SpillCounter::new(path.clone(), 10_000, 4096);
    for &(a, b) in &events {
      counter.push(a, b).unwrap();
    }
    let counts = counter.finish().unwrap();
    assert!(!path.exists(), "in-buffer corpora must not create scratch");
    assert_eq!(collect(&counts), reference(&events));
    counts.delete().unwrap();
  }

  #[test]
  fn spilled_multi_run_counts_match_reference_exactly() {
    let path = scratch("runs");
    let events = random_events(20_000, 300, 9);
    // Tiny buffer forces many runs; page 64 forces a small fan-in and thus at least
    // one intermediate merge level.
    let mut counter = SpillCounter::new(path.clone(), 128, 64);
    for &(a, b) in &events {
      counter.push(a, b).unwrap();
    }
    let reference_counts = reference(&events);
    let ref_counts_struct = CoocCounts::from_events(events.clone());
    let counts = counter.finish().unwrap();
    assert_eq!(collect(&counts), reference_counts);
    assert_eq!(counts.total_events(), ref_counts_struct.total_events());
    for id in 0..300u32 {
      assert_eq!(counts.marginal(id), ref_counts_struct.marginal(id), "marginal {id}");
    }
    // Re-streamable: a second pass yields the identical stream.
    assert_eq!(collect(&counts), reference_counts);
    counts.delete().unwrap();
  }

  #[test]
  fn buffer_derivation_is_merge_balance_with_policy_floor() {
    // Exact at a perfect square: M = √(N·page/pair) = √(2048·16384/8) = 2048.
    assert_eq!(buffer_events_for(2048, 16384, 8), 2048);
    // The ONE-merge-pass property the derivation exists for: runs = ⌈N/M⌉ never
    // exceeds the k-way fan-in M·pair_bytes/page_bytes (± the final resident run).
    for &(events, page) in &[(1_000_000_000_000u64, 16384usize), (1_100_000_000, 16384)] {
      let m = buffer_events_for(events, page, 8) as u64;
      let runs = events.div_ceil(m);
      let fan_in = (m as usize * std::mem::size_of::<(u32, u32)>() / page) as u64;
      assert!(
        runs <= fan_in + 1,
        "{events} events, page {page}: {runs} runs > fan-in {fan_in}"
      );
    }
    // …and the arena-clamp floor below it (64 KiB / 8 B per event = 8192 events).
    assert_eq!(buffer_events_for(100, 16384, 64 * 1024), 8192);
  }

  #[test]
  fn parallel_ranges_match_the_serial_feed_bitwise() {
    // The invariance the parallel feed rests on, asserted end to end: the SAME
    // (a, b) event stream through the serial SpillCounter (tiny buffer — real runs,
    // real merges) and through `count_ranges` (parallel ranges, writer pool, per-range
    // runs) yields BIT-EQUAL aggregated streams, marginals, and totals.
    let events = random_events(50_000, 700, 33);
    let docs: Vec<&[(u32, u32)]> = events.chunks(5).collect();
    let dir = std::env::temp_dir().join(format!("vorpal-spill-par-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut full = SpillCounter::new(dir.join("s-full.spill"), 64, 64);
    for doc in &docs {
      for &(a, b) in *doc {
        full.push(a, b).unwrap();
      }
    }
    let serial = full.finish().unwrap();

    // Uneven ranges (13 docs).
    let ranges_dir = dir.join("ranges");
    std::fs::create_dir_all(&ranges_dir).unwrap();
    let docs_per_range = 13usize;
    let range_count = docs.len().div_ceil(docs_per_range);
    let parallel = count_ranges(&ranges_dir, range_count, 700, 64, 64, |range, push| {
      let start = range * docs_per_range;
      let end = ((range + 1) * docs_per_range).min(docs.len());
      for doc in docs.iter().take(end).skip(start) {
        for &(a, b) in *doc {
          push(a, b);
        }
      }
      Ok(())
    })
    .unwrap();

    assert_eq!(serial.total_events(), parallel.total_events());
    assert_eq!(serial.marginals(), parallel.marginals());
    assert_eq!(collect(&serial), collect(&parallel));
    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn radix_sort_u64_matches_std_sort_across_shapes() {
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut next = || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    let cases: Vec<Vec<u64>> = vec![
      vec![],
      vec![42],
      vec![7; 500],
      // Narrow 16-bit ids (4 constant zero bytes skipped).
      (0..2_000).map(|_| pack_pair((next() % 500) as u32, (next() % 500) as u32)).collect(),
      // Full 64-bit values (all 8 passes active).
      (0..3_000).map(|_| next()).collect(),
      // Odd number of active passes (forces swap back from scratch).
      (0..1_000).map(|_| (next() & 0xFF) << 16).collect(),
    ];
    let mut scratch = Vec::new();
    for case in cases {
      let mut got = case.clone();
      let mut want = case;
      radix_sort_u64(&mut got, &mut scratch);
      want.sort_unstable();
      assert_eq!(got, want);
    }

    // Compact 44-bit 11-bit LSD radix sort across 0..4 active digits.
    let mask22 = (1u64 << 22) - 1;
    let u44_cases: Vec<Vec<u64>> = vec![
      vec![],
      vec![99],
      vec![5; 600],
      // Low 11 bits only (1 active pass).
      (0..1_200).map(|_| next() & 0x7FF).collect(),
      // Full 44-bit keys (all 4 passes active).
      (0..3_000).map(|_| ((next() & mask22) << 22) | (next() & mask22)).collect(),
      // 3 active passes (odd pass count forcing buffer swap).
      (0..1_500).map(|_| (next() & 0x1FFF_FFFF) << 11).collect(),
    ];
    for case in u44_cases {
      let mut got = case.clone();
      let mut want = case;
      radix_sort_u44(&mut got, &mut scratch);
      want.sort_unstable();
      assert_eq!(got, want);
    }
  }

  #[test]
  fn deterministic_across_reruns() {
    let events = random_events(5_000, 100, 21);
    let run = |name: &str| {
      let path = scratch(name);
      let mut counter = SpillCounter::new(path, 64, 64);
      for &(a, b) in &events {
        counter.push(a, b).unwrap();
      }
      let counts = counter.finish().unwrap();
      let out = collect(&counts);
      counts.delete().unwrap();
      out
    };
    assert_eq!(run("det-a"), run("det-b"));
  }

  #[test]
  fn compact_to_fan_in_bounds_open_fds_across_hundreds_of_runs() {
    // 320 parallel ranges → 320 runs (> macOS default RLIMIT_NOFILE = 256). Verifies
    // multi-level wave compaction succeeds without hitting EMFILE and matches CoocCounts.
    let dir = std::env::temp_dir().join(format!("vorpal-spill-many-runs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let events = random_events(16_000, 300, 77);
    let range_count = 320usize;
    let chunk = events.len().div_ceil(range_count);
    let counts = count_ranges(&dir, range_count, 300, 4096, 64, |r, push| {
      let lo = r * chunk;
      let hi = (lo + chunk).min(events.len());
      for &(a, b) in &events[lo..hi] {
        push(a, b);
      }
      Ok(())
    })
    .unwrap();
    assert_eq!(collect(&counts), reference(&events));
    counts.delete().unwrap();

    // Propagate emitter errors cleanly and remove all temporary spill files.
    let err = count_ranges(&dir, 4, 300, 64, 64, |r, push| {
      if r == 2 {
        return Err("simulated range read failure".to_string());
      }
      push(1, 2);
      Ok(())
    })
    .err()
    .expect("emitter error must surface");
    assert!(err.contains("simulated range read failure"), "unexpected error: {err}");
    assert!(
      std::fs::read_dir(&dir).unwrap().next().is_none(),
      "failed count_ranges must clean up scratch spill files"
    );
    let _ = std::fs::remove_dir_all(&dir);
  }
}
