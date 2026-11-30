//! The per-edge evidence sidecar (IMPROVEMENTS §5 / 07-29 §4): one fixed-width row per
//! reference *occurrence*, retaining what resolution knew — the source span of the
//! referencing token, the resolver branch, the packed confidence, the candidate count, the
//! retained tie-set alternatives, and the occurrences that produced **no** edge. This is
//! what lets every relation answer "why does this exist?", "why this target and not the
//! alternatives?", and "why is there no edge here at all?".
//!
//! **Flat layout v2** (`evidence.bin`): `magic + version + row_count u64 + alt_pool_len
//! u64`, then 36-byte little-endian rows `[from u32][to u32][name_hash u32][etype u16]
//! [reason u8][confidence u8][outcome u8][alt_count u8][pad u16][candidates u32]
//! [span_start u32][span_end u32][alt_off u32]`, followed by the alternatives pool
//! (`alt_pool_len` u32 node ids). `to == u32::MAX` marks a no-edge outcome. Rows sort by
//! `(from, to, etype, span_start, span_end)` + a total tiebreak — canonical, so the
//! artifact is a pure function of the occurrence set. Lookup is a binary search on the
//! `(from, to)` prefix.
//!
//! **Bucketed layout v3** (`evidence/<k>.bin` + `evidence/toc.bin`, P4.3 — written for
//! bucketed generations): rows live in the slab of their SOURCE's bucket, `from` stored as
//! the bucket-local ordinal and `to` (plus every alternatives entry) as the P4.0 identity
//! `(file_key u64, ordinal u32)` — position-independent under file adds/removes anywhere
//! else, and never silently truncated the way a packed word would be. (The
//! `(bucket, bucket-local)` prototype was measured first and REJECTED: a kernel one-file
//! function-append shifted bucket-mates' ordinals and cascaded through incoming references
//! into 251 of 257 slabs.) Slab rows sort by `(from_local, to_key, to_ordinal, …)` with
//! the same total tiebreak as the dense sort; lookups binary-search that stored order.
//! The writer hard-links every slab whose bytes match the prior TOC's digest. The dense-id
//! API is unchanged — conversion happens at the store boundary through the node-store
//! TOC's file table (`NodeIdMap`).
//!
//! Both layouts are optional and versioned: missing/foreign files answer "no evidence
//! recorded", never an error.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

use vorpal_mem::{AccessPattern, CorpusProbe, Hotness, MappedStore, ResourcePolicy, StoreKind};

const MAGIC: &[u8; 4] = b"VEVD";
const VERSION: u32 = 2;
const ROW: usize = 36;
const HEADER: usize = 24;

/// Bucketed (v3) constants: slab files, slab header, TOC.
pub const EVIDENCE_DIR: &str = "evidence";
pub const EVIDENCE_TOC: &str = "evidence/toc.bin";
const SLAB_MAGIC: &[u8; 4] = b"VEVB";
const TOC_MAGIC: &[u8; 4] = b"VEVT";
const V3: u32 = 3;
/// Slab header: magic + version + bucket u32 + rows u64 + pool entries u64.
const SLAB_HEADER: usize = 28;
/// v3 row: `[from_local u32][to_key u64][to_ordinal u32][name_hash u32][etype u16]
/// [reason u8][confidence u8][outcome u8][alt_count u8][candidates u32][span_start u32]
/// [span_end u32][alt_off u32]` — 42 bytes. Destinations are `(file_key, ordinal)`: the
/// P4.0 identity, position-independent under file adds/removes ANYWHERE else (the
/// (bucket, bucket-local) prototype measured 6/257 slab carry on a kernel one-file edit —
/// bucket-mates' ordinal shifts cascade through incoming references globally).
const ROW_V3: usize = 42;
/// v3 pool entry: `(file_key u64, ordinal u32)`.
const POOL_V3: usize = 12;
/// TOC header: magic + version + bucket count u32 + total rows u64.
const TOC_HEADER: usize = 20;
/// One per-bucket TOC row: rows u64 + pool entries u64 + byte len u64 + digest u64.
const TOC_ROW: usize = 32;
/// The v3 no-edge destination sentinel (sorts last under the stored key order).
const NO_EDGE_V3: (u64, u32) = (u64::MAX, u32::MAX);

/// The `to` sentinel marking an occurrence that produced no edge.
pub const NO_EDGE: u32 = u32::MAX;

/// What an occurrence produced. Stored as a `u8` tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceOutcome {
  /// A graph edge (`to` is a real node).
  Edge,
  /// No definition with the name exists in the tree (std/dependency target).
  External,
  /// Definitions exist, but none was safely attributable from this site.
  Masked,
}

impl EvidenceOutcome {
  pub fn tag(self) -> u8 {
    match self {
      Self::Edge => 0,
      Self::External => 1,
      Self::Masked => 2,
    }
  }

  pub fn from_tag(tag: u8) -> Self {
    match tag {
      1 => Self::External,
      2 => Self::Masked,
      _ => Self::Edge,
    }
  }

  pub fn label(self) -> &'static str {
    match self {
      Self::Edge => "edge",
      Self::External => "external",
      Self::Masked => "masked",
    }
  }
}

/// One occurrence's retained evidence. `etype` is the base edge type (confidence carried
/// separately); `reason` is a `vorpal_resolve::ResolveReason` tag, kept raw here so the store
/// stays dependency-free — consumers label it. `alternatives` holds the retained tie-set
/// candidate ids the chosen target beat (empty for unique picks and no-edge rows).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvidenceRow {
  pub from: u32,
  /// Target node id, or [`NO_EDGE`] for external/masked occurrences.
  pub to: u32,
  /// Low 32 bits of xxh3 of the referenced name — the absence-query key.
  pub name_hash: u32,
  pub etype: u16,
  pub reason: u8,
  pub confidence: u8,
  pub outcome: EvidenceOutcome,
  pub candidates: u32,
  pub span_start: u32,
  pub span_end: u32,
  pub alternatives: AltSet,
}

/// Inline capacity of [`AltSet`] — mirrors the resolver's
/// `MAX_RETAINED_ALTERNATIVES` (the conversion site hands the resolver's
/// fixed array by value, so a cap drift is a compile error, not a truncation).
pub const ALT_CAP: usize = 8;

/// Retained tie-set alternatives, stored INLINE. Evidence rows are built in
/// the millions per link and a heap `Vec` per ambiguous row was the largest
/// remaining resolve-phase allocation site (ledger-sampled); the sidecar
/// encodes a length byte plus a pool, so the in-memory shape is free to be
/// flat. Equality and ordering are slice semantics (length-aware
/// lexicographic) — exactly the old `Vec<u32>` behavior; reads go through
/// `Deref<Target = [u32]>`.
#[derive(Debug, Clone, Copy)]
pub struct AltSet {
  ids: [u32; ALT_CAP],
  count: u8,
}

impl AltSet {
  pub const EMPTY: AltSet = AltSet {
    ids: [0; ALT_CAP],
    count: 0,
  };

  pub fn new(ids: [u32; ALT_CAP], count: u8) -> Self {
    Self {
      ids,
      count: count.min(ALT_CAP as u8),
    }
  }

  /// Build from an iterator, keeping at most [`ALT_CAP`] entries — the
  /// decode path's corrupt-tolerant constructor (valid sidecars never carry
  /// more; a longer claimed count reads truncated instead of panicking).
  pub fn from_iter_capped(iter: impl Iterator<Item = u32>) -> Self {
    let mut ids = [0u32; ALT_CAP];
    let mut count = 0u8;
    for id in iter.take(ALT_CAP) {
      ids[count as usize] = id;
      count += 1;
    }
    Self { ids, count }
  }

  pub fn as_slice(&self) -> &[u32] {
    &self.ids[..self.count as usize]
  }
}

impl std::ops::Deref for AltSet {
  type Target = [u32];
  fn deref(&self) -> &[u32] {
    self.as_slice()
  }
}

impl std::ops::DerefMut for AltSet {
  fn deref_mut(&mut self) -> &mut [u32] {
    let count = self.count as usize;
    &mut self.ids[..count]
  }
}

impl PartialEq for AltSet {
  fn eq(&self, other: &Self) -> bool {
    self.as_slice() == other.as_slice()
  }
}
impl Eq for AltSet {}
impl PartialOrd for AltSet {
  fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
    Some(self.cmp(other))
  }
}
impl Ord for AltSet {
  fn cmp(&self, other: &Self) -> std::cmp::Ordering {
    self.as_slice().cmp(other.as_slice())
  }
}

impl EvidenceRow {
  fn key(&self) -> (u32, u32, u16, u32, u32) {
    (self.from, self.to, self.etype, self.span_start, self.span_end)
  }

  /// Pack one occurrence into a compact 36-byte `[u32; 9]` row, appending any non-empty
  /// tie-set alternatives to `alt_pool`. Over 90% of references have zero alternatives, so
  /// storing alternatives out-of-line cuts bulk evidence memory from 64 B → 36 B per row
  /// (~1.1–1.3 GB saved at Linux-kernel scale).
  #[allow(clippy::too_many_arguments)]
  pub fn pack_parts(
    from: u32,
    to: u32,
    name_hash: u32,
    etype: u16,
    reason: u8,
    confidence: u8,
    outcome: EvidenceOutcome,
    candidates: u32,
    span_start: u32,
    span_end: u32,
    alts: &[u32],
    alt_pool: &mut Vec<u32>,
  ) -> [u32; 9] {
    let alt_len = alts.len().min(ALT_CAP);
    let alt_off = if alt_len == 0 {
      0u32
    } else {
      let off = u32::try_from(alt_pool.len())
        .expect("evidence alternatives pool exceeds u32 offset space");
      alt_pool.extend_from_slice(&alts[..alt_len]);
      off
    };
    [
      from,
      to,
      name_hash,
      u32::from(etype) | (u32::from(reason) << 16) | (u32::from(confidence) << 24),
      u32::from(outcome.tag()) | ((alt_len as u32) << 8),
      candidates,
      span_start,
      span_end,
      alt_off,
    ]
  }

  /// Shift a packed row's `alt_off` by `base` when splicing a worker chunk's local
  /// alternatives pool onto the merged pool. No-op for rows with zero alternatives.
  #[inline]
  pub fn rebase_packed_alt_off(packed: &mut [u32; 9], base: u32) {
    if packed_alt_len(packed) > 0 {
      packed[8] = packed[8]
        .checked_add(base)
        .expect("evidence alternatives pool exceeds u32 offset space");
    }
  }

  /// Inflate a 36-byte packed row back into a standalone [`EvidenceRow`].
  pub fn unpack_packed(packed: [u32; 9], alt_pool: &[u32]) -> EvidenceRow {
    let alts = packed_alts(&packed, alt_pool);
    EvidenceRow {
      from: packed_from(&packed),
      to: packed_to(&packed),
      name_hash: packed_name_hash(&packed),
      etype: packed_etype(&packed),
      reason: packed_reason(&packed),
      confidence: packed_confidence(&packed),
      outcome: EvidenceOutcome::from_tag(packed_outcome_tag(&packed)),
      candidates: packed_candidates(&packed),
      span_start: packed_span_start(&packed),
      span_end: packed_span_end(&packed),
      alternatives: AltSet::from_iter_capped(alts.iter().copied()),
    }
  }
}

#[inline]
fn packed_from(r: &[u32; 9]) -> u32 {
  r[0]
}
#[inline]
fn packed_to(r: &[u32; 9]) -> u32 {
  r[1]
}
#[inline]
fn packed_name_hash(r: &[u32; 9]) -> u32 {
  r[2]
}
#[inline]
fn packed_etype(r: &[u32; 9]) -> u16 {
  (r[3] & 0xFFFF) as u16
}
#[inline]
fn packed_reason(r: &[u32; 9]) -> u8 {
  ((r[3] >> 16) & 0xFF) as u8
}
#[inline]
fn packed_confidence(r: &[u32; 9]) -> u8 {
  ((r[3] >> 24) & 0xFF) as u8
}
#[inline]
fn packed_outcome_tag(r: &[u32; 9]) -> u8 {
  (r[4] & 0xFF) as u8
}
#[inline]
fn packed_alt_len(r: &[u32; 9]) -> usize {
  ((r[4] >> 8) & 0xFF) as usize
}
#[inline]
fn packed_candidates(r: &[u32; 9]) -> u32 {
  r[5]
}
#[inline]
fn packed_span_start(r: &[u32; 9]) -> u32 {
  r[6]
}
#[inline]
fn packed_span_end(r: &[u32; 9]) -> u32 {
  r[7]
}
#[inline]
fn packed_alts<'a>(r: &[u32; 9], pool: &'a [u32]) -> &'a [u32] {
  let len = packed_alt_len(r);
  if len == 0 {
    &[]
  } else {
    let off = r[8] as usize;
    &pool[off..off + len]
  }
}

/// Which evidence layout a writer publishes (readers sniff). `Bucketed` carries the
/// generation's dense-id ⇄ `(file_key, ordinal)` map (`Kg::node_id_map`) and the prior
/// generation dir for the hard-link carry.
pub enum EvidenceLayout<'a> {
  Flat,
  Bucketed {
    nodes: &'a crate::kg::NodeIdMap,
    prior: Option<&'a Path>,
  },
}

impl EvidenceLayout<'_> {
  /// Persist compact 36-byte packed rows + overflow alternatives pool under this layout —
  /// byte-identical to [`save_with`] over the equivalent `Vec<EvidenceRow>`, without ever
  /// materializing the 64-byte inline `AltSet` representation in RAM.
  pub fn save_packed(
    &self,
    dir: &Path,
    mut rows: Vec<[u32; 9]>,
    alt_pool: Vec<u32>,
  ) -> io::Result<()> {
    match self {
      EvidenceLayout::Flat => {
        crate::phase_stamp("evidence: sort start");
        sort_canonical_packed(&mut rows, &alt_pool);
        crate::phase_stamp("evidence: encode start");
        save_flat_packed(dir, &rows, &alt_pool)
      }
      EvidenceLayout::Bucketed { nodes, prior } => {
        // Bucketed slabs sort every bucket canonically by the stored key inside
        // `build_slab_packed`; an O(N) in-place bucket partition replaces the global
        // 40M-row sort with zero extra row-buffer allocation and identical bytes.
        crate::phase_stamp("evidence: encode start");
        save_bucketed_packed(dir, rows, alt_pool, nodes, *prior)
      }
    }
  }
}

/// Canonically sort rows: the total order that makes the artifact a pure function of the
/// occurrence set — deterministic under any sort algorithm and any thread count.
fn sort_canonical(rows: &mut [EvidenceRow]) {
  use rayon::prelude::*;
  rows.par_sort_unstable_by(|a, b| {
    a.key()
      .cmp(&b.key())
      .then_with(|| a.name_hash.cmp(&b.name_hash))
      .then_with(|| a.reason.cmp(&b.reason))
      .then_with(|| a.confidence.cmp(&b.confidence))
      .then_with(|| a.outcome.tag().cmp(&b.outcome.tag()))
      .then_with(|| a.candidates.cmp(&b.candidates))
      .then_with(|| a.alternatives.cmp(&b.alternatives))
  });
}

fn sort_canonical_packed(rows: &mut [[u32; 9]], alt_pool: &[u32]) {
  use rayon::prelude::*;
  rows.par_sort_unstable_by(|a, b| {
    (
      packed_from(a),
      packed_to(a),
      packed_etype(a),
      packed_span_start(a),
      packed_span_end(a),
    )
      .cmp(&(
        packed_from(b),
        packed_to(b),
        packed_etype(b),
        packed_span_start(b),
        packed_span_end(b),
      ))
      .then_with(|| packed_name_hash(a).cmp(&packed_name_hash(b)))
      .then_with(|| packed_reason(a).cmp(&packed_reason(b)))
      .then_with(|| packed_confidence(a).cmp(&packed_confidence(b)))
      .then_with(|| packed_outcome_tag(a).cmp(&packed_outcome_tag(b)))
      .then_with(|| packed_candidates(a).cmp(&packed_candidates(b)))
      .then_with(|| packed_alts(a, alt_pool).cmp(packed_alts(b, alt_pool)))
  });
}

/// Partition `rows` in-place by source bucket (`bases[b] <= from < bases[b + 1]`) using
/// O(N) parallel counting + in-place cycle-swapping (American Flag partition). Uses only
/// O(buckets) auxiliary memory (~4 KB for 256 buckets) instead of a global O(N log N) sort
/// or a second full-sized row vector.
fn partition_by_bucket<T: Sync>(
  rows: &mut [T],
  bases: &[u64],
  from_of: impl Fn(&T) -> u32 + Sync,
) -> io::Result<Vec<usize>> {
  use rayon::prelude::*;
  let buckets = bases.len() - 1;
  let max_id = bases[buckets];
  if rows.is_empty() {
    return Ok(vec![0; buckets + 1]);
  }
  const CHUNK: usize = 64 * 1024;
  let counts: io::Result<Vec<usize>> = rows
    .par_chunks(CHUNK)
    .map(|chunk| -> io::Result<Vec<usize>> {
      let mut local = vec![0usize; buckets];
      for row in chunk {
        let raw = u64::from(from_of(row));
        if raw >= max_id {
          return Err(io::Error::other("evidence row beyond the node id space"));
        }
        let b = bases.partition_point(|&base| base <= raw) - 1;
        local[b] += 1;
      }
      Ok(local)
    })
    .try_reduce(
      || vec![0usize; buckets],
      |mut a, b| {
        for (x, y) in a.iter_mut().zip(b) {
          *x += y;
        }
        Ok(a)
      },
    );
  let counts = counts?;
  let mut starts = Vec::with_capacity(buckets + 1);
  let mut acc = 0usize;
  for &c in &counts {
    starts.push(acc);
    acc += c;
  }
  starts.push(acc);

  let mut write_pos = starts[..buckets].to_vec();
  for b in 0..buckets {
    while write_pos[b] < starts[b + 1] {
      let idx = write_pos[b];
      let raw = u64::from(from_of(&rows[idx]));
      let target = bases.partition_point(|&base| base <= raw) - 1;
      if target == b {
        write_pos[b] += 1;
      } else {
        let dst = write_pos[target];
        write_pos[target] += 1;
        rows.swap(idx, dst);
      }
    }
  }
  Ok(starts)
}

/// Persist rows as `evidence.bin` under `dir` (tmp + rename) — the flat (v2) layout.
pub fn save(dir: &Path, rows: Vec<EvidenceRow>) -> io::Result<()> {
  save_with(dir, rows, &EvidenceLayout::Flat)
}

/// Persist rows under an explicit layout. Rows arrive in arrival order and are sorted
/// canonically here (globally for flat; partitioned O(N) then sorted per-bucket inside
/// `build_slab` for bucketed), so the bytes are a pure function of the occurrence set.
pub fn save_with(dir: &Path, mut rows: Vec<EvidenceRow>, layout: &EvidenceLayout<'_>) -> io::Result<()> {
  match layout {
    EvidenceLayout::Flat => {
      crate::phase_stamp("evidence: sort start");
      sort_canonical(&mut rows);
      crate::phase_stamp("evidence: encode start");
      save_flat(dir, &rows)
    }
    EvidenceLayout::Bucketed { nodes, prior } => {
      crate::phase_stamp("evidence: encode start");
      save_bucketed(dir, rows, nodes, *prior)
    }
  }
}

fn save_flat(dir: &Path, rows: &[EvidenceRow]) -> io::Result<()> {
  use rayon::prelude::*;
  // Fixed-width rows encode at exact offsets: chunk the row set, prefix-sum each chunk's
  // alternative count (the only cross-row dependency), then encode rows and pool in
  // parallel straight into their final positions. The serial form issued ~13 tiny
  // `write_all`s per row — ~88M calls at kernel scale, single-threaded.
  const CHUNK: usize = 64 * 1024;
  let chunk_alt_counts: Vec<u32> = rows
    .par_chunks(CHUNK)
    .map(|chunk| chunk.iter().map(|r| r.alternatives.len() as u32).sum())
    .collect();
  let mut chunk_alt_offsets = Vec::with_capacity(chunk_alt_counts.len());
  let mut running = 0u32;
  for &count in &chunk_alt_counts {
    chunk_alt_offsets.push(running);
    running += count;
  }
  let pool_len = running as usize;

  let mut rows_buf = vec![0u8; rows.len() * ROW];
  let mut pool_buf = vec![0u8; pool_len * 4];
  {
    // Pool slices per chunk are disjoint by construction (prefix offsets); split_at_mut
    // walks them off the front in order.
    let mut pool_rest: &mut [u8] = &mut pool_buf;
    let mut pool_slices = Vec::with_capacity(chunk_alt_counts.len());
    for &count in &chunk_alt_counts {
      let (head, tail) = pool_rest.split_at_mut(count as usize * 4);
      pool_slices.push(head);
      pool_rest = tail;
    }
    rows
      .par_chunks(CHUNK)
      .zip(rows_buf.par_chunks_mut(CHUNK * ROW))
      .zip(pool_slices)
      .zip(chunk_alt_offsets)
      .for_each(|(((chunk, out_rows), out_pool), mut alt_off)| {
        let mut pool_at = 0usize;
        for (row, out) in chunk.iter().zip(out_rows.chunks_exact_mut(ROW)) {
          out[0..4].copy_from_slice(&row.from.to_le_bytes());
          out[4..8].copy_from_slice(&row.to.to_le_bytes());
          out[8..12].copy_from_slice(&row.name_hash.to_le_bytes());
          out[12..14].copy_from_slice(&row.etype.to_le_bytes());
          out[14] = row.reason;
          out[15] = row.confidence;
          out[16] = row.outcome.tag();
          out[17] = row.alternatives.len().min(255) as u8;
          out[18] = 0;
          out[19] = 0;
          out[20..24].copy_from_slice(&row.candidates.to_le_bytes());
          out[24..28].copy_from_slice(&row.span_start.to_le_bytes());
          out[28..32].copy_from_slice(&row.span_end.to_le_bytes());
          out[32..36].copy_from_slice(&alt_off.to_le_bytes());
          for &alt in row.alternatives.iter() {
            out_pool[pool_at..pool_at + 4].copy_from_slice(&alt.to_le_bytes());
            pool_at += 4;
          }
          alt_off += row.alternatives.len() as u32;
        }
      });
  }
  crate::phase_stamp("evidence: write start");

  let tmp = dir.join("evidence.bin.tmp");
  let mut out = fs::File::create(&tmp)?;
  let mut header = [0u8; 24];
  header[0..4].copy_from_slice(MAGIC);
  header[4..8].copy_from_slice(&VERSION.to_le_bytes());
  header[8..16].copy_from_slice(&(rows.len() as u64).to_le_bytes());
  header[16..24].copy_from_slice(&(pool_len as u64).to_le_bytes());
  out.write_all(&header)?;
  out.write_all(&rows_buf)?;
  out.write_all(&pool_buf)?;
  drop(out);
  crate::phase_stamp("evidence: save done");
  fs::rename(&tmp, dir.join("evidence.bin"))?;
  // One truth per directory: a format downgrade retires the bucketed layout.
  if dir.join(EVIDENCE_DIR).is_dir() {
    let _ = fs::remove_dir_all(dir.join(EVIDENCE_DIR));
  }
  Ok(())
}

fn save_flat_packed(dir: &Path, rows: &[[u32; 9]], alt_pool: &[u32]) -> io::Result<()> {
  use rayon::prelude::*;
  const CHUNK: usize = 64 * 1024;
  let chunk_alt_counts: Vec<u32> = rows
    .par_chunks(CHUNK)
    .map(|chunk| chunk.iter().map(|r| packed_alt_len(r) as u32).sum())
    .collect();
  let mut chunk_alt_offsets = Vec::with_capacity(chunk_alt_counts.len());
  let mut running = 0u32;
  for &count in &chunk_alt_counts {
    chunk_alt_offsets.push(running);
    running += count;
  }
  let pool_len = running as usize;

  let mut rows_buf = vec![0u8; rows.len() * ROW];
  let mut pool_buf = vec![0u8; pool_len * 4];
  {
    let mut pool_rest: &mut [u8] = &mut pool_buf;
    let mut pool_slices = Vec::with_capacity(chunk_alt_counts.len());
    for &count in &chunk_alt_counts {
      let (head, tail) = pool_rest.split_at_mut(count as usize * 4);
      pool_slices.push(head);
      pool_rest = tail;
    }
    rows
      .par_chunks(CHUNK)
      .zip(rows_buf.par_chunks_mut(CHUNK * ROW))
      .zip(pool_slices)
      .zip(chunk_alt_offsets)
      .for_each(|(((chunk, out_rows), out_pool), mut alt_off)| {
        let mut pool_at = 0usize;
        for (row, out) in chunk.iter().zip(out_rows.chunks_exact_mut(ROW)) {
          let alts = packed_alts(row, alt_pool);
          out[0..4].copy_from_slice(&packed_from(row).to_le_bytes());
          out[4..8].copy_from_slice(&packed_to(row).to_le_bytes());
          out[8..12].copy_from_slice(&packed_name_hash(row).to_le_bytes());
          out[12..14].copy_from_slice(&packed_etype(row).to_le_bytes());
          out[14] = packed_reason(row);
          out[15] = packed_confidence(row);
          out[16] = packed_outcome_tag(row);
          out[17] = alts.len().min(255) as u8;
          out[18] = 0;
          out[19] = 0;
          out[20..24].copy_from_slice(&packed_candidates(row).to_le_bytes());
          out[24..28].copy_from_slice(&packed_span_start(row).to_le_bytes());
          out[28..32].copy_from_slice(&packed_span_end(row).to_le_bytes());
          out[32..36].copy_from_slice(&alt_off.to_le_bytes());
          for &alt in alts {
            out_pool[pool_at..pool_at + 4].copy_from_slice(&alt.to_le_bytes());
            pool_at += 4;
          }
          alt_off += alts.len() as u32;
        }
      });
  }
  crate::phase_stamp("evidence: write start");

  let tmp = dir.join("evidence.bin.tmp");
  let mut out = fs::File::create(&tmp)?;
  let mut header = [0u8; 24];
  header[0..4].copy_from_slice(MAGIC);
  header[4..8].copy_from_slice(&VERSION.to_le_bytes());
  header[8..16].copy_from_slice(&(rows.len() as u64).to_le_bytes());
  header[16..24].copy_from_slice(&(pool_len as u64).to_le_bytes());
  out.write_all(&header)?;
  out.write_all(&rows_buf)?;
  out.write_all(&pool_buf)?;
  drop(out);
  crate::phase_stamp("evidence: save done");
  fs::rename(&tmp, dir.join("evidence.bin"))?;
  if dir.join(EVIDENCE_DIR).is_dir() {
    let _ = fs::remove_dir_all(dir.join(EVIDENCE_DIR));
  }
  Ok(())
}

/// Dense id → stored `(file_key, ordinal)` coordinates.
fn locate(nodes: &crate::kg::NodeIdMap, id: u32) -> io::Result<(u64, u32)> {
  if id == NO_EDGE {
    return Ok(NO_EDGE_V3);
  }
  nodes
    .locate_bulk(id)
    .ok_or_else(|| io::Error::other("evidence id outside the node universe"))
}

/// Build one evidence slab's bytes from its DENSE rows: stored-key sort (the same total
/// tiebreak as the dense sort), fixed-width encode, digest. ONE encoder — the full save
/// and the respan compose both call this, so their bytes agree by construction.
pub(crate) fn build_slab(
  bucket: usize,
  base: u64,
  slab_rows: &[EvidenceRow],
  nodes: &crate::kg::NodeIdMap,
) -> io::Result<BuiltSlab> {
  let mut ordered: Vec<(u32, (u64, u32), &EvidenceRow)> = slab_rows
    .iter()
    .map(|row| {
      let from_local = (u64::from(row.from) - base) as u32;
      locate(nodes, row.to).map(|to| (from_local, to, row))
    })
    .collect::<io::Result<Vec<_>>>()?;
  ordered.sort_by(|a, b| {
    (a.0, a.1, a.2.etype, a.2.span_start, a.2.span_end)
      .cmp(&(b.0, b.1, b.2.etype, b.2.span_start, b.2.span_end))
      .then_with(|| a.2.name_hash.cmp(&b.2.name_hash))
      .then_with(|| a.2.reason.cmp(&b.2.reason))
      .then_with(|| a.2.confidence.cmp(&b.2.confidence))
      .then_with(|| a.2.outcome.tag().cmp(&b.2.outcome.tag()))
      .then_with(|| a.2.candidates.cmp(&b.2.candidates))
      .then_with(|| a.2.alternatives.cmp(&b.2.alternatives))
  });
  let pool_entries: usize = ordered.iter().map(|(_, _, r)| r.alternatives.len()).sum();
  let mut bytes =
    Vec::with_capacity(SLAB_HEADER + ordered.len() * ROW_V3 + pool_entries * POOL_V3);
  bytes.extend_from_slice(SLAB_MAGIC);
  bytes.extend_from_slice(&V3.to_le_bytes());
  bytes.extend_from_slice(&(bucket as u32).to_le_bytes());
  bytes.extend_from_slice(&(ordered.len() as u64).to_le_bytes());
  bytes.extend_from_slice(&(pool_entries as u64).to_le_bytes());
  let mut alt_off = 0u32;
  for (from_local, (to_key, to_ord), row) in &ordered {
    bytes.extend_from_slice(&from_local.to_le_bytes());
    bytes.extend_from_slice(&to_key.to_le_bytes());
    bytes.extend_from_slice(&to_ord.to_le_bytes());
    bytes.extend_from_slice(&row.name_hash.to_le_bytes());
    bytes.extend_from_slice(&row.etype.to_le_bytes());
    bytes.push(row.reason);
    bytes.push(row.confidence);
    bytes.push(row.outcome.tag());
    bytes.push(row.alternatives.len().min(255) as u8);
    bytes.extend_from_slice(&row.candidates.to_le_bytes());
    bytes.extend_from_slice(&row.span_start.to_le_bytes());
    bytes.extend_from_slice(&row.span_end.to_le_bytes());
    bytes.extend_from_slice(&alt_off.to_le_bytes());
    alt_off += row.alternatives.len() as u32;
  }
  for (_, _, row) in &ordered {
    for &alt in row.alternatives.iter() {
      let (key, ord) = locate(nodes, alt)?;
      bytes.extend_from_slice(&key.to_le_bytes());
      bytes.extend_from_slice(&ord.to_le_bytes());
    }
  }
  let digest = xxhash_rust::xxh3::xxh3_64(&bytes);
  Ok(BuiltSlab {
    rows: ordered.len() as u64,
    pool: pool_entries as u64,
    bytes,
    digest,
  })
}

fn encode_slab_packed_into(
  bucket: usize,
  base: u64,
  slab_rows: &[[u32; 9]],
  alt_pool: &[u32],
  nodes: &crate::kg::NodeIdMap,
  ordered: &mut Vec<(u32, (u64, u32), u32)>,
  bytes: &mut Vec<u8>,
) -> io::Result<(u64, u64, u64)> {
  ordered.clear();
  ordered.reserve(slab_rows.len());
  for (idx, row) in slab_rows.iter().enumerate() {
    let from_local = (u64::from(packed_from(row)) - base) as u32;
    let to = locate(nodes, packed_to(row))?;
    ordered.push((from_local, to, idx as u32));
  }
  ordered.sort_by(|a, b| {
    let ra = &slab_rows[a.2 as usize];
    let rb = &slab_rows[b.2 as usize];
    (
      a.0,
      a.1,
      packed_etype(ra),
      packed_span_start(ra),
      packed_span_end(ra),
    )
      .cmp(&(
        b.0,
        b.1,
        packed_etype(rb),
        packed_span_start(rb),
        packed_span_end(rb),
      ))
      .then_with(|| packed_name_hash(ra).cmp(&packed_name_hash(rb)))
      .then_with(|| packed_reason(ra).cmp(&packed_reason(rb)))
      .then_with(|| packed_confidence(ra).cmp(&packed_confidence(rb)))
      .then_with(|| packed_outcome_tag(ra).cmp(&packed_outcome_tag(rb)))
      .then_with(|| packed_candidates(ra).cmp(&packed_candidates(rb)))
      .then_with(|| packed_alts(ra, alt_pool).cmp(packed_alts(rb, alt_pool)))
  });
  let pool_entries: usize = ordered
    .iter()
    .map(|&(_, _, idx)| packed_alt_len(&slab_rows[idx as usize]))
    .sum();
  bytes.clear();
  bytes.reserve(SLAB_HEADER + ordered.len() * ROW_V3 + pool_entries * POOL_V3);
  bytes.extend_from_slice(SLAB_MAGIC);
  bytes.extend_from_slice(&V3.to_le_bytes());
  bytes.extend_from_slice(&(bucket as u32).to_le_bytes());
  bytes.extend_from_slice(&(ordered.len() as u64).to_le_bytes());
  bytes.extend_from_slice(&(pool_entries as u64).to_le_bytes());
  let mut alt_off = 0u32;
  for &(from_local, (to_key, to_ord), idx) in ordered.iter() {
    let row = &slab_rows[idx as usize];
    let alts = packed_alts(row, alt_pool);
    bytes.extend_from_slice(&from_local.to_le_bytes());
    bytes.extend_from_slice(&to_key.to_le_bytes());
    bytes.extend_from_slice(&to_ord.to_le_bytes());
    bytes.extend_from_slice(&packed_name_hash(row).to_le_bytes());
    bytes.extend_from_slice(&packed_etype(row).to_le_bytes());
    bytes.push(packed_reason(row));
    bytes.push(packed_confidence(row));
    bytes.push(packed_outcome_tag(row));
    bytes.push(alts.len().min(255) as u8);
    bytes.extend_from_slice(&packed_candidates(row).to_le_bytes());
    bytes.extend_from_slice(&packed_span_start(row).to_le_bytes());
    bytes.extend_from_slice(&packed_span_end(row).to_le_bytes());
    bytes.extend_from_slice(&alt_off.to_le_bytes());
    alt_off += alts.len() as u32;
  }
  for &(_, _, idx) in ordered.iter() {
    let row = &slab_rows[idx as usize];
    for &alt in packed_alts(row, alt_pool) {
      let (key, ord) = locate(nodes, alt)?;
      bytes.extend_from_slice(&key.to_le_bytes());
      bytes.extend_from_slice(&ord.to_le_bytes());
    }
  }
  let digest = xxhash_rust::xxh3::xxh3_64(bytes);
  Ok((ordered.len() as u64, pool_entries as u64, digest))
}

struct SlabSlice<'a> {
  rows: u64,
  pool: u64,
  bytes: &'a [u8],
  digest: u64,
}

/// Land one built evidence slab: hard-link from `prior` when the TOC row matches, else
/// write via tmp+rename. Consumes `slab` so its byte buffer drops immediately on return.
fn land_evidence_slab(
  evidence_dir: &Path,
  bucket: usize,
  slab: BuiltSlab,
  prior: Option<&Path>,
  prior_toc: Option<&EvidenceToc>,
  prior_ok: bool,
) -> io::Result<EvidenceTocRow> {
  land_evidence_slab_bytes(
    evidence_dir,
    bucket,
    SlabSlice {
      rows: slab.rows,
      pool: slab.pool,
      bytes: &slab.bytes,
      digest: slab.digest,
    },
    prior,
    prior_toc,
    prior_ok,
  )
}

fn land_evidence_slab_bytes(
  evidence_dir: &Path,
  bucket: usize,
  slab: SlabSlice<'_>,
  prior: Option<&Path>,
  prior_toc: Option<&EvidenceToc>,
  prior_ok: bool,
) -> io::Result<EvidenceTocRow> {
  let len = slab.bytes.len() as u64;
  let name = format!("{bucket:04}.bin");
  let carried = prior_ok
    && prior_toc.is_some_and(|toc| {
      let row = &toc.rows[bucket];
      row.rows == slab.rows
        && row.pool == slab.pool
        && row.len == len
        && row.digest == slab.digest
    });
  let mut landed = false;
  if carried {
    let from = prior
      .map(|p| p.join(EVIDENCE_DIR).join(&name))
      .expect("carried implies a prior");
    let to = evidence_dir.join(&name);
    if from == to {
      landed = true; // legacy same-directory publish: already in place
    } else {
      let _ = fs::remove_file(&to);
      if fs::hard_link(&from, &to).is_ok() {
        landed = true;
      }
    }
  }
  if !landed {
    let tmp = evidence_dir.join(format!("{name}.tmp"));
    fs::write(&tmp, slab.bytes)?;
    fs::rename(&tmp, evidence_dir.join(&name))?;
  }
  Ok(EvidenceTocRow {
    rows: slab.rows,
    pool: slab.pool,
    len,
    digest: slab.digest,
  })
}

fn finalize_bucketed_family(
  dir: &Path,
  evidence_dir: &Path,
  buckets: usize,
  total_rows: usize,
  toc_rows: &[EvidenceTocRow],
  usage_pairs: Vec<(u32, u64)>,
  prior: Option<&Path>,
) -> io::Result<()> {
  // TOC last — the family's commit record.
  let toc_tmp = evidence_dir.join("toc.bin.tmp");
  let mut out = fs::File::create(&toc_tmp)?;
  out.write_all(TOC_MAGIC)?;
  out.write_all(&V3.to_le_bytes())?;
  out.write_all(&(buckets as u32).to_le_bytes())?;
  out.write_all(&(total_rows as u64).to_le_bytes())?;
  for slab in toc_rows {
    out.write_all(&slab.rows.to_le_bytes())?;
    out.write_all(&slab.pool.to_le_bytes())?;
    out.write_all(&slab.len.to_le_bytes())?;
    out.write_all(&slab.digest.to_le_bytes())?;
  }
  drop(out);
  fs::rename(&toc_tmp, dir.join(EVIDENCE_TOC))?;
  // The usage family (P4.5a) derives from the same occurrence set, already per-bucket
  // deduped during the slab waves; the source rows have already been dropped before this
  // runs so usage buffers never stack on top of the full evidence array.
  crate::usagestore::save(dir, usage_pairs, buckets as u32, prior)?;
  crate::phase_stamp("evidence: save done");
  // One truth per directory: retire the flat file and stale members.
  let _ = fs::remove_file(dir.join("evidence.bin"));
  if let Ok(dirents) = fs::read_dir(evidence_dir) {
    for entry in dirents.flatten() {
      if let Ok(name) = entry.file_name().into_string() {
        let stale = name
          .strip_suffix(".bin")
          .and_then(|k| k.parse::<u32>().ok())
          .is_some_and(|k| k as usize >= buckets);
        if stale || name.ends_with(".tmp") {
          let _ = fs::remove_file(entry.path());
        }
      }
    }
  }
  Ok(())
}

fn save_bucketed(
  dir: &Path,
  mut rows: Vec<EvidenceRow>,
  nodes: &crate::kg::NodeIdMap,
  prior: Option<&Path>,
) -> io::Result<()> {
  use rayon::prelude::*;
  let bases = nodes.bases();
  if bases.len() < 2 {
    return Err(io::Error::other("bucketed evidence requires node bases"));
  }
  let buckets = bases.len() - 1;
  let evidence_dir = dir.join(EVIDENCE_DIR);
  fs::create_dir_all(&evidence_dir)?;
  let starts = partition_by_bucket(&mut rows, bases, |r| r.from)?;
  let total_rows = rows.len();

  let prior_toc = prior.and_then(|p| EvidenceToc::load(&p.join(EVIDENCE_TOC)));
  let prior_ok = prior_toc.as_ref().is_some_and(|toc| toc.rows.len() == buckets);

  // Bounded parallel waves (one bucket per pool thread): build, extract deduped usage
  // pairs, land to disk, and drop each slab buffer immediately so all encoded slabs never
  // coexist in RAM simultaneously.
  type WaveItem = (EvidenceTocRow, Vec<(u32, u64)>);
  let slab_wave = rayon::current_num_threads().max(1);
  let mut toc_rows: Vec<EvidenceTocRow> = Vec::with_capacity(buckets);
  let mut usage_pairs: Vec<(u32, u64)> = Vec::new();
  crate::phase_stamp("evidence: write start");
  for wave_start in (0..buckets).step_by(slab_wave) {
    let wave_end = (wave_start + slab_wave).min(buckets);
    let wave: io::Result<Vec<WaveItem>> = (wave_start..wave_end)
      .into_par_iter()
      .map(|bucket| {
        let slice = &rows[starts[bucket]..starts[bucket + 1]];
        let slab = build_slab(bucket, bases[bucket], slice, nodes)?;
        let toc_row = land_evidence_slab(
          &evidence_dir,
          bucket,
          slab,
          prior,
          prior_toc.as_ref(),
          prior_ok,
        )?;
        let mut bucket_usage: Vec<(u32, u64)> = Vec::with_capacity(slice.len());
        for row in slice {
          if let Some((file_key, _)) = nodes.locate_bulk(row.from) {
            bucket_usage.push((row.name_hash, file_key));
          }
        }
        bucket_usage.sort_unstable();
        bucket_usage.dedup();
        Ok((toc_row, bucket_usage))
      })
      .collect();
    for (toc_row, bucket_usage) in wave? {
      toc_rows.push(toc_row);
      usage_pairs.extend(bucket_usage);
    }
  }
  drop(rows);
  finalize_bucketed_family(
    dir,
    &evidence_dir,
    buckets,
    total_rows,
    &toc_rows,
    usage_pairs,
    prior,
  )
}

fn save_bucketed_packed(
  dir: &Path,
  mut rows: Vec<[u32; 9]>,
  alt_pool: Vec<u32>,
  nodes: &crate::kg::NodeIdMap,
  prior: Option<&Path>,
) -> io::Result<()> {
  use rayon::prelude::*;
  let bases = nodes.bases();
  if bases.len() < 2 {
    return Err(io::Error::other("bucketed evidence requires node bases"));
  }
  let buckets = bases.len() - 1;
  let evidence_dir = dir.join(EVIDENCE_DIR);
  fs::create_dir_all(&evidence_dir)?;
  let starts = partition_by_bucket(&mut rows, bases, packed_from)?;
  let total_rows = rows.len();

  let prior_toc = prior.and_then(|p| EvidenceToc::load(&p.join(EVIDENCE_TOC)));
  let prior_ok = prior_toc.as_ref().is_some_and(|toc| toc.rows.len() == buckets);

  // Half-pool worker count reusing one `(ordered, bytes, usage_scratch)` per worker across
  // all buckets cuts per-thread slab/usage scratch and jemalloc arena dirty pages in half
  // while `rows` is still live, and defers flattening `usage_pairs` until after `rows` drops.
  type BucketDone = (usize, EvidenceTocRow, Vec<(u32, u64)>);
  let workers = (rayon::current_num_threads() / 2).clamp(1, buckets.max(1));
  let next_bucket = std::sync::atomic::AtomicUsize::new(0);
  crate::phase_stamp("evidence: write start");
  let worker_outs: io::Result<Vec<Vec<BucketDone>>> = (0..workers)
    .into_par_iter()
    .map(|_| -> io::Result<Vec<BucketDone>> {
      let mut ordered: Vec<(u32, (u64, u32), u32)> = Vec::new();
      let mut bytes: Vec<u8> = Vec::new();
      let mut usage_scratch: Vec<(u32, u64)> = Vec::new();
      let mut done: Vec<BucketDone> = Vec::new();
      loop {
        let bucket = next_bucket.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if bucket >= buckets {
          break;
        }
        let slice = &rows[starts[bucket]..starts[bucket + 1]];
        let (slab_rows, slab_pool, digest) = encode_slab_packed_into(
          bucket,
          bases[bucket],
          slice,
          &alt_pool,
          nodes,
          &mut ordered,
          &mut bytes,
        )?;
        let toc_row = land_evidence_slab_bytes(
          &evidence_dir,
          bucket,
          SlabSlice {
            rows: slab_rows,
            pool: slab_pool,
            bytes: &bytes,
            digest,
          },
          prior,
          prior_toc.as_ref(),
          prior_ok,
        )?;
        usage_scratch.clear();
        for row in slice {
          if let Some((file_key, _)) = nodes.locate_bulk(packed_from(row)) {
            usage_scratch.push((packed_name_hash(row), file_key));
          }
        }
        usage_scratch.sort_unstable();
        usage_scratch.dedup();
        done.push((bucket, toc_row, usage_scratch.to_vec()));
      }
      Ok(done)
    })
    .collect();
  let mut completed: Vec<BucketDone> = worker_outs?.into_iter().flatten().collect();
  completed.sort_unstable_by_key(|&(bucket, _, _)| bucket);
  drop(rows);
  drop(alt_pool);
  let total_usage: usize = completed.iter().map(|(_, _, u)| u.len()).sum();
  let mut toc_rows: Vec<EvidenceTocRow> = Vec::with_capacity(buckets);
  let mut usage_pairs: Vec<(u32, u64)> = Vec::with_capacity(total_usage);
  for (_, toc_row, bucket_usage) in completed {
    toc_rows.push(toc_row);
    usage_pairs.extend(bucket_usage);
  }
  finalize_bucketed_family(
    dir,
    &evidence_dir,
    buckets,
    total_rows,
    &toc_rows,
    usage_pairs,
    prior,
  )
}

/// Whether `name` (generation-relative) is a bucketed-evidence member.
pub fn is_evidence_member(name: &str) -> bool {
  if name == EVIDENCE_TOC {
    return true;
  }
  name
    .strip_prefix("evidence/")
    .and_then(|f| f.strip_suffix(".bin"))
    .is_some_and(|k| !k.is_empty() && k.len() <= 5 && k.bytes().all(|b| b.is_ascii_digit()))
}

struct EvidenceTocRow {
  rows: u64,
  pool: u64,
  len: u64,
  digest: u64,
}

struct EvidenceToc {
  rows: Vec<EvidenceTocRow>,
}

impl EvidenceToc {
  fn load(path: &Path) -> Option<EvidenceToc> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < TOC_HEADER || &bytes[0..4] != TOC_MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != V3 {
      return None;
    }
    let buckets = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let total = u64::from_le_bytes(bytes[12..20].try_into().ok()?);
    if bytes.len() < TOC_HEADER + buckets * TOC_ROW {
      return None;
    }
    let mut rows = Vec::with_capacity(buckets);
    for k in 0..buckets {
      let at = TOC_HEADER + k * TOC_ROW;
      let row = &bytes[at..at + TOC_ROW];
      rows.push(EvidenceTocRow {
        rows: u64::from_le_bytes(row[0..8].try_into().ok()?),
        pool: u64::from_le_bytes(row[8..16].try_into().ok()?),
        len: u64::from_le_bytes(row[16..24].try_into().ok()?),
        digest: u64::from_le_bytes(row[24..32].try_into().ok()?),
      });
    }
    if rows.iter().map(|r| r.rows).sum::<u64>() != total {
      return None;
    }
    Some(EvidenceToc { rows })
  }
}

/// One built v3 slab, ready to land or be carried.
pub(crate) struct BuiltSlab {
  pub(crate) rows: u64,
  pub(crate) pool: u64,
  pub(crate) bytes: Vec<u8>,
  pub(crate) digest: u64,
}

/// One mapped v3 slab.
struct Slab {
  store: MappedStore,
  rows: usize,
  pool_at: usize,
  pool_len: usize,
}

enum Backing {
  Flat(MappedStore),
  Bucketed {
    /// One per bucket (`None` = empty slab elided from reads).
    slabs: Vec<Option<Slab>>,
    /// The generation's dense-id ⇄ (file_key, ordinal) map.
    map: crate::kg::NodeIdMap,
  },
}

/// The mapped read side: rows stay on disk; lookups touch only the pages a binary search
/// and its matching run need. The API speaks DENSE ids under both layouts.
pub struct EvidenceStore {
  backing: Backing,
  count: usize,
}

impl EvidenceStore {
  /// Map the evidence under `dir`, if present and current-format — bucketed layout first,
  /// then flat. `None` is "no evidence recorded" (older/foreign generation, torn file) — a
  /// degraded answer, never an error.
  pub fn open(dir: &Path) -> Option<EvidenceStore> {
    if dir.join(EVIDENCE_TOC).is_file() {
      return Self::open_bucketed(dir);
    }
    Self::open_flat(dir)
  }

  fn open_flat(dir: &Path) -> Option<EvidenceStore> {
    let store = MappedStore::map_file(
      &dir.join("evidence.bin"),
      StoreKind::Canonical,
      AccessPattern::Random,
      Hotness::Cold,
      &ResourcePolicy::probe(CorpusProbe::new(0, 0)),
    )
    .ok()?;
    let bytes = store.as_bytes();
    if bytes.len() < HEADER || &bytes[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    let count = u64::from_le_bytes(bytes[8..16].try_into().ok()?) as usize;
    let pool_len = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
    let pool_at = HEADER + count * ROW;
    if bytes.len() != pool_at + pool_len * 4 {
      return None; // torn write or foreign generation
    }
    Some(EvidenceStore {
      backing: Backing::Flat(store),
      count,
    })
  }

  fn open_bucketed(dir: &Path) -> Option<EvidenceStore> {
    let toc = EvidenceToc::load(&dir.join(EVIDENCE_TOC))?;
    // The node-store TOC supplies the id map (same generation dir — atomic).
    let map = crate::kg::NodeIdMap::from_dir(dir)?;
    if map.bases().len() != toc.rows.len() + 1 {
      return None; // families from different generations
    }
    let mut slabs = Vec::with_capacity(toc.rows.len());
    let mut count = 0usize;
    for (k, row) in toc.rows.iter().enumerate() {
      if row.rows == 0 && row.pool == 0 {
        // Verify the empty slab exists with the declared length, then elide it.
        let meta = fs::metadata(dir.join(EVIDENCE_DIR).join(format!("{k:04}.bin"))).ok()?;
        if meta.len() != row.len {
          return None;
        }
        slabs.push(None);
        continue;
      }
      let path = dir.join(EVIDENCE_DIR).join(format!("{k:04}.bin"));
      let store = MappedStore::map_file(
        &path,
        StoreKind::Canonical,
        AccessPattern::Random,
        Hotness::Cold,
        &ResourcePolicy::probe(CorpusProbe::new(0, 0)),
      )
      .ok()?;
      let bytes = store.as_bytes();
      if bytes.len() != row.len as usize || bytes.len() < SLAB_HEADER {
        return None;
      }
      if &bytes[0..4] != SLAB_MAGIC
        || u32::from_le_bytes(bytes[4..8].try_into().ok()?) != V3
        || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != k as u32
      {
        return None;
      }
      let rows = u64::from_le_bytes(bytes[12..20].try_into().ok()?) as usize;
      let pool_len = u64::from_le_bytes(bytes[20..28].try_into().ok()?) as usize;
      let pool_at = SLAB_HEADER + rows * ROW_V3;
      if rows as u64 != row.rows || bytes.len() != pool_at + pool_len * POOL_V3 {
        return None;
      }
      count += rows;
      slabs.push(Some(Slab {
        store,
        rows,
        pool_at,
        pool_len,
      }));
    }
    Some(EvidenceStore {
      backing: Backing::Bucketed { slabs, map },
      count,
    })
  }

  /// Visit every retained occurrence's referenced-name hash (all outcomes), decoding
  /// nothing else: one strided u32 read per row.
  pub fn for_each_name_hash(&self, mut f: impl FnMut(u32)) {
    match &self.backing {
      Backing::Flat(store) => {
        let bytes = store.as_bytes();
        let count = (bytes.len() - HEADER) / ROW.max(1);
        let count = count.min(self.count);
        for i in 0..count {
          let at = HEADER + i * ROW + 8;
          f(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
        }
      }
      Backing::Bucketed { slabs, .. } => {
        for slab in slabs.iter().flatten() {
          let bytes = slab.store.as_bytes();
          for i in 0..slab.rows {
            let at = SLAB_HEADER + i * ROW_V3 + 16;
            f(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
          }
        }
      }
    }
  }

  /// Every retained occurrence of edges `from → to`, across all edge types, in canonical
  /// order. Binary search on the sorted `(from, to)` prefix, then the contiguous run.
  pub fn edges_between(&self, from: u32, to: u32) -> Vec<EvidenceRow> {
    match &self.backing {
      Backing::Flat(_) => {
        let lo = self.partition_flat(|key| (key.0, key.1) < (from, to));
        let hi = self.partition_flat(|key| (key.0, key.1) <= (from, to));
        (lo..hi).map(|i| self.row_flat(i)).collect()
      }
      Backing::Bucketed { slabs, map } => {
        let Some((bucket, from_l)) = bucket_of(map.bases(), from) else {
          return Vec::new();
        };
        let want_to = match map.locate(to) {
          Some(pair) => pair,
          None if to == NO_EDGE => NO_EDGE_V3,
          None => return Vec::new(),
        };
        let Some(Some(slab)) = slabs.get(bucket) else {
          return Vec::new();
        };
        let lo = slab.partition(|key| (key.0, key.1, key.2) < (from_l, want_to.0, want_to.1));
        let hi = slab.partition(|key| (key.0, key.1, key.2) <= (from_l, want_to.0, want_to.1));
        (lo..hi).map(|i| slab.row(i, from, map)).collect()
      }
    }
  }

  /// Every retained occurrence originating at `from` — real edges first, then any no-edge
  /// outcomes (their `to` sentinel sorts last).
  pub fn edges_from(&self, from: u32) -> Vec<EvidenceRow> {
    match &self.backing {
      Backing::Flat(_) => {
        let lo = self.partition_flat(|key| key.0 < from);
        let hi = self.partition_flat(|key| key.0 <= from);
        (lo..hi).map(|i| self.row_flat(i)).collect()
      }
      Backing::Bucketed { slabs, map } => {
        let Some((bucket, from_l)) = bucket_of(map.bases(), from) else {
          return Vec::new();
        };
        let Some(Some(slab)) = slabs.get(bucket) else {
          return Vec::new();
        };
        let lo = slab.partition(|key| key.0 < from_l);
        let hi = slab.partition(|key| key.0 <= from_l);
        (lo..hi).map(|i| slab.row(i, from, map)).collect()
      }
    }
  }

  /// The no-edge occurrences at `from` whose referenced-name hash matches — "why is there
  /// no edge from here to anything named X?".
  pub fn absences_from(&self, from: u32, name_hash: u32) -> Vec<EvidenceRow> {
    self
      .edges_from(from)
      .into_iter()
      .filter(|r| r.to == NO_EDGE && r.name_hash == name_hash)
      .collect()
  }

  /// Every retained row, in canonical order — the complete occurrence population.
  pub fn rows(&self) -> Box<dyn Iterator<Item = EvidenceRow> + '_> {
    match &self.backing {
      Backing::Flat(_) => Box::new((0..self.count).map(|i| self.row_flat(i))),
      Backing::Bucketed { slabs, map } => Box::new(
        slabs
          .iter()
          .enumerate()
          .filter_map(|(bucket, slab)| slab.as_ref().map(|s| (bucket, s)))
          .flat_map(move |(bucket, slab)| {
            let base = map.bases()[bucket] as u32;
            (0..slab.rows).map(move |i| slab.row_with_base(i, base, map))
          }),
      ),
    }
  }

  pub fn len(&self) -> usize {
    self.count
  }

  /// One bucket's rows in DENSE space (bucketed backing only) — the respan compose's read
  /// side. Empty for the flat backing or an out-of-range bucket.
  pub(crate) fn rows_of_bucket(&self, bucket: usize) -> Vec<EvidenceRow> {
    match &self.backing {
      Backing::Flat(_) => Vec::new(),
      Backing::Bucketed { slabs, map } => {
        let Some(Some(slab)) = slabs.get(bucket) else {
          return Vec::new();
        };
        let base = map.bases()[bucket] as u32;
        (0..slab.rows).map(|i| slab.row_with_base(i, base, map)).collect()
      }
    }
  }

  pub fn is_empty(&self) -> bool {
    self.count == 0
  }

  fn flat_store(&self) -> &MappedStore {
    match &self.backing {
      Backing::Flat(store) => store,
      Backing::Bucketed { .. } => unreachable!("flat accessors are gated by the backing"),
    }
  }

  fn row_flat(&self, i: usize) -> EvidenceRow {
    let store = self.flat_store();
    let pool_at = HEADER + self.count * ROW;
    let at = HEADER + i * ROW;
    let b = &store.as_bytes()[at..at + ROW];
    let alt_count = b[17] as usize;
    let alt_off = u32::from_le_bytes(b[32..36].try_into().unwrap()) as usize;
    let pool_len = (store.as_bytes().len() - pool_at) / 4;
    let alternatives = AltSet::from_iter_capped(
      (alt_off..(alt_off + alt_count).min(pool_len)).map(|slot| {
        let p = pool_at + slot * 4;
        u32::from_le_bytes(store.as_bytes()[p..p + 4].try_into().unwrap())
      }),
    );
    EvidenceRow {
      from: u32::from_le_bytes(b[0..4].try_into().unwrap()),
      to: u32::from_le_bytes(b[4..8].try_into().unwrap()),
      name_hash: u32::from_le_bytes(b[8..12].try_into().unwrap()),
      etype: u16::from_le_bytes(b[12..14].try_into().unwrap()),
      reason: b[14],
      confidence: b[15],
      outcome: EvidenceOutcome::from_tag(b[16]),
      candidates: u32::from_le_bytes(b[20..24].try_into().unwrap()),
      span_start: u32::from_le_bytes(b[24..28].try_into().unwrap()),
      span_end: u32::from_le_bytes(b[28..32].try_into().unwrap()),
      alternatives,
    }
  }

  /// `partition_point` over the mapped flat rows (key fields only — no pool reads).
  fn partition_flat(&self, pred: impl Fn(&(u32, u32)) -> bool) -> usize {
    let store = self.flat_store();
    let bytes = store.as_bytes();
    let (mut lo, mut hi) = (0usize, self.count);
    while lo < hi {
      let mid = (lo + hi) / 2;
      let at = HEADER + mid * ROW;
      let key = (
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()),
      );
      if pred(&key) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    lo
  }
}

/// Dense id → `(bucket index, bucket-local ordinal)` for the FROM side (slab routing).
fn bucket_of(bases: &[u64], id: u32) -> Option<(usize, u32)> {
  if id == NO_EDGE {
    return None;
  }
  let raw = u64::from(id);
  let bucket = bases.partition_point(|&base| base <= raw).checked_sub(1)?;
  if raw >= *bases.get(bucket + 1)? {
    return None;
  }
  Some((bucket, (raw - bases[bucket]) as u32))
}

impl Slab {
  /// `(from_local, to_key, to_ordinal)` at row `i`.
  fn key(&self, i: usize) -> (u32, u64, u32) {
    let at = SLAB_HEADER + i * ROW_V3;
    let b = &self.store.as_bytes()[at..at + 16];
    (
      u32::from_le_bytes(b[0..4].try_into().unwrap()),
      u64::from_le_bytes(b[4..12].try_into().unwrap()),
      u32::from_le_bytes(b[12..16].try_into().unwrap()),
    )
  }

  fn partition(&self, pred: impl Fn(&(u32, u64, u32)) -> bool) -> usize {
    let (mut lo, mut hi) = (0usize, self.rows);
    while lo < hi {
      let mid = (lo + hi) / 2;
      if pred(&self.key(mid)) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    lo
  }

  fn densify(map: &crate::kg::NodeIdMap, key: u64, ordinal: u32) -> u32 {
    if (key, ordinal) == NO_EDGE_V3 {
      return NO_EDGE;
    }
    // A key the map cannot resolve means families from different generations — the open
    // verified counts, so this is unreachable in practice; NO_EDGE is the honest degraded
    // answer if it ever is.
    map.densify(key, ordinal).unwrap_or(NO_EDGE)
  }

  /// Decode row `i`; `from_dense` is the caller's already-dense from id.
  fn row(&self, i: usize, from_dense: u32, map: &crate::kg::NodeIdMap) -> EvidenceRow {
    self.decode(i, |_| from_dense, map)
  }

  /// Decode row `i` computing `from` off the slab's dense base (whole-store iteration).
  fn row_with_base(&self, i: usize, base: u32, map: &crate::kg::NodeIdMap) -> EvidenceRow {
    self.decode(i, |from_local| base + from_local, map)
  }

  fn decode(
    &self,
    i: usize,
    from: impl Fn(u32) -> u32,
    map: &crate::kg::NodeIdMap,
  ) -> EvidenceRow {
    let at = SLAB_HEADER + i * ROW_V3;
    let b = &self.store.as_bytes()[at..at + ROW_V3];
    let from_local = u32::from_le_bytes(b[0..4].try_into().unwrap());
    let to_key = u64::from_le_bytes(b[4..12].try_into().unwrap());
    let to_ord = u32::from_le_bytes(b[12..16].try_into().unwrap());
    let alt_count = b[25] as usize;
    let alt_off = u32::from_le_bytes(b[38..42].try_into().unwrap()) as usize;
    let alternatives = AltSet::from_iter_capped(
      (alt_off..(alt_off + alt_count).min(self.pool_len)).map(|slot| {
        let p = self.pool_at + slot * POOL_V3;
        let bytes = self.store.as_bytes();
        let key = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
        let ordinal = u32::from_le_bytes(bytes[p + 8..p + 12].try_into().unwrap());
        Self::densify(map, key, ordinal)
      }),
    );
    EvidenceRow {
      from: from(from_local),
      to: Self::densify(map, to_key, to_ord),
      name_hash: u32::from_le_bytes(b[16..20].try_into().unwrap()),
      etype: u16::from_le_bytes(b[20..22].try_into().unwrap()),
      reason: b[22],
      confidence: b[23],
      outcome: EvidenceOutcome::from_tag(b[24]),
      candidates: u32::from_le_bytes(b[26..30].try_into().unwrap()),
      span_start: u32::from_le_bytes(b[30..34].try_into().unwrap()),
      span_end: u32::from_le_bytes(b[34..38].try_into().unwrap()),
      alternatives,
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn row(from: u32, to: u32, span: u32, alts: Vec<u32>) -> EvidenceRow {
    EvidenceRow {
      from,
      to,
      name_hash: 0xBEEF,
      etype: 1,
      reason: 6,
      confidence: 90,
      outcome: EvidenceOutcome::Edge,
      candidates: 1 + alts.len() as u32,
      span_start: span,
      span_end: span + 4,
      alternatives: AltSet::from_iter_capped(alts.into_iter()),
    }
  }

  fn absent(from: u32, span: u32, external: bool) -> EvidenceRow {
    EvidenceRow {
      from,
      to: NO_EDGE,
      name_hash: 0xD00D,
      etype: 1,
      reason: 0,
      confidence: 0,
      outcome: if external {
        EvidenceOutcome::External
      } else {
        EvidenceOutcome::Masked
      },
      candidates: if external { 0 } else { 3 },
      span_start: span,
      span_end: span + 4,
      alternatives: AltSet::EMPTY,
    }
  }

  fn arrival() -> Vec<EvidenceRow> {
    vec![
      row(2, 7, 40, vec![9, 11]),
      absent(1, 90, true),
      row(1, 3, 10, vec![]),
      row(2, 7, 20, vec![5]),
      absent(2, 80, false),
    ]
  }

  #[test]
  fn roundtrips_sorts_and_looks_up() {
    let dir = std::env::temp_dir().join(format!("vorpal-evidence-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    // Arrival order scrambled; save canonicalizes rows AND the alternatives pool.
    save(&dir, arrival()).unwrap();
    let store = EvidenceStore::open(&dir).unwrap();
    assert_eq!(store.len(), 5);
    let hits = store.edges_between(2, 7);
    assert_eq!(hits.len(), 2);
    assert!(hits[0].span_start < hits[1].span_start, "canonical span order");
    assert_eq!(hits[0].alternatives.as_slice(), &[5], "pool follows sorted rows");
    assert_eq!(hits[1].alternatives.as_slice(), &[9, 11]);
    // Absence lookups by (from, name_hash); no-edge rows sort after real edges.
    assert_eq!(store.absences_from(1, 0xD00D).len(), 1);
    assert_eq!(store.absences_from(1, 0xD00D)[0].outcome, EvidenceOutcome::External);
    assert_eq!(store.absences_from(2, 0xD00D)[0].outcome, EvidenceOutcome::Masked);
    assert_eq!(store.absences_from(2, 0xBEEF), Vec::new());
    assert_eq!(store.edges_from(2).len(), 3, "edges then absences");

    // Determinism: same rows, any arrival order → identical bytes.
    let a = fs::read(dir.join("evidence.bin")).unwrap();
    save(
      &dir,
      vec![
        absent(2, 80, false),
        row(2, 7, 20, vec![5]),
        absent(1, 90, true),
        row(1, 3, 10, vec![]),
        row(2, 7, 40, vec![9, 11]),
      ],
    )
    .unwrap();
    assert_eq!(a, fs::read(dir.join("evidence.bin")).unwrap());

    // Torn file loads as None, not an error.
    let mut bytes = fs::read(dir.join("evidence.bin")).unwrap();
    bytes.truncate(bytes.len() - 3);
    fs::write(dir.join("evidence.bin"), &bytes).unwrap();
    assert!(EvidenceStore::open(&dir).is_none());
    let _ = fs::remove_dir_all(&dir);
  }

  /// The v3 oracle: a bucketed store must answer EXACTLY like the flat store over the same
  /// rows — every query, every field, dense ids throughout.
  #[test]
  fn bucketed_store_answers_equal_flat() {
    let base = std::env::temp_dir().join(format!("vorpal-evidence-v3-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let (flat_dir, v3_dir) = (base.join("flat"), base.join("v3"));
    fs::create_dir_all(&flat_dir).unwrap();
    fs::create_dir_all(&v3_dir).unwrap();
    // Node space: three buckets with bases [0, 4, 4, 12) — bucket 1 empty.
    let bases: Vec<u64> = vec![0, 4, 4, 12];
    // A synthetic node-store TOC (with its file table) so the reader derives the id map.
    crate::kg::write_node_bases_fixture(&v3_dir, &bases).unwrap();
    let map = crate::kg::NodeIdMap::from_dir(&v3_dir).unwrap();
    save(&flat_dir, arrival()).unwrap();
    save_with(
      &v3_dir,
      arrival(),
      &EvidenceLayout::Bucketed {
        nodes: &map,
        prior: None,
      },
    )
    .unwrap();
    let flat = EvidenceStore::open(&flat_dir).unwrap();
    let v3 = EvidenceStore::open(&v3_dir).unwrap();
    assert_eq!(v3.len(), flat.len());
    let all_flat: Vec<EvidenceRow> = flat.rows().collect();
    let all_v3: Vec<EvidenceRow> = v3.rows().collect();
    assert_eq!(all_flat, all_v3, "row population diverges");
    for from in 0..12u32 {
      assert_eq!(flat.edges_from(from), v3.edges_from(from), "edges_from({from})");
      for to in [3u32, 7, NO_EDGE] {
        assert_eq!(
          flat.edges_between(from, to),
          v3.edges_between(from, to),
          "edges_between({from},{to})"
        );
      }
      for hash in [0xBEEFu32, 0xD00D] {
        assert_eq!(
          flat.absences_from(from, hash),
          v3.absences_from(from, hash),
          "absences_from({from},{hash:x})"
        );
      }
    }
    // Determinism + carry: re-save with a prior → every slab hard-links (same inodes).
    let v3b = base.join("v3b");
    fs::create_dir_all(&v3b).unwrap();
    crate::kg::write_node_bases_fixture(&v3b, &bases).unwrap();
    save_with(
      &v3b,
      arrival(),
      &EvidenceLayout::Bucketed {
        nodes: &map,
        prior: Some(&v3_dir),
      },
    )
    .unwrap();
    #[cfg(unix)]
    {
      use std::os::unix::fs::MetadataExt;
      for k in 0..3 {
        let name = format!("{k:04}.bin");
        assert_eq!(
          fs::metadata(v3_dir.join(EVIDENCE_DIR).join(&name)).unwrap().ino(),
          fs::metadata(v3b.join(EVIDENCE_DIR).join(&name)).unwrap().ino(),
          "unchanged slab {k} must hard-link"
        );
      }
    }
    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn packed_rows_save_byte_identical_flat_and_bucketed() {
    let base = std::env::temp_dir().join(format!("vorpal-evidence-packed-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let (flat_a, flat_b, v3_a, v3_b) = (
      base.join("flat_a"),
      base.join("flat_b"),
      base.join("v3_a"),
      base.join("v3_b"),
    );
    for d in [&flat_a, &flat_b, &v3_a, &v3_b] {
      fs::create_dir_all(d).unwrap();
    }
    let rows = arrival();
    let mut alt_pool = Vec::new();
    let packed: Vec<[u32; 9]> = rows
      .iter()
      .map(|r| {
        EvidenceRow::pack_parts(
          r.from,
          r.to,
          r.name_hash,
          r.etype,
          r.reason,
          r.confidence,
          r.outcome,
          r.candidates,
          r.span_start,
          r.span_end,
          r.alternatives.as_slice(),
          &mut alt_pool,
        )
      })
      .collect();
    assert_eq!(std::mem::size_of::<[u32; 9]>(), 36);
    for (orig, &p) in rows.iter().zip(&packed) {
      assert_eq!(*orig, EvidenceRow::unpack_packed(p, &alt_pool));
    }

    // Flat byte-identity.
    save(&flat_a, rows.clone()).unwrap();
    EvidenceLayout::Flat
      .save_packed(&flat_b, packed.clone(), alt_pool.clone())
      .unwrap();
    assert_eq!(
      fs::read(flat_a.join("evidence.bin")).unwrap(),
      fs::read(flat_b.join("evidence.bin")).unwrap(),
      "packed flat evidence.bin diverges"
    );

    // Bucketed byte-identity (including usage family).
    let bases: Vec<u64> = vec![0, 4, 4, 12];
    crate::kg::write_node_bases_fixture(&v3_a, &bases).unwrap();
    crate::kg::write_node_bases_fixture(&v3_b, &bases).unwrap();
    let map = crate::kg::NodeIdMap::from_dir(&v3_a).unwrap();
    let layout = EvidenceLayout::Bucketed {
      nodes: &map,
      prior: None,
    };
    save_with(&v3_a, rows, &layout).unwrap();
    layout.save_packed(&v3_b, packed, alt_pool).unwrap();
    assert_eq!(
      fs::read(v3_a.join(EVIDENCE_TOC)).unwrap(),
      fs::read(v3_b.join(EVIDENCE_TOC)).unwrap(),
      "packed evidence TOC diverges"
    );
    for k in 0..3 {
      let name = format!("{k:04}.bin");
      assert_eq!(
        fs::read(v3_a.join(EVIDENCE_DIR).join(&name)).unwrap(),
        fs::read(v3_b.join(EVIDENCE_DIR).join(&name)).unwrap(),
        "packed evidence slab {k} diverges"
      );
      let uname = format!("{k:04}.idx");
      assert_eq!(
        fs::read(v3_a.join(crate::USAGE_DIR).join(&uname)).unwrap(),
        fs::read(v3_b.join(crate::USAGE_DIR).join(&uname)).unwrap(),
        "packed usage slab {k} diverges"
      );
    }
    assert_eq!(
      fs::read(v3_a.join(crate::USAGE_TOC)).unwrap(),
      fs::read(v3_b.join(crate::USAGE_TOC)).unwrap(),
      "packed usage TOC diverges"
    );
    let _ = fs::remove_dir_all(&base);
  }
}
