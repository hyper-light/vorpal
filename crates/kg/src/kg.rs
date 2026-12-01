//! The sealed, queryable knowledge graph (§3.3, §3.5, §11).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use vorpal_graph::{Direction, EdgeType, Graph, reachable};
use vorpal_mem::{AccessPattern, CorpusProbe, Hotness, MappedStore, ResourcePolicy, StoreKind};
use vorpal_segment::{NodeId, Segment, SegmentBuilder, SegmentDirectory, SegmentError};

/// The bucketed node store's directory and TOC (P4.2), relative to the generation dir.
pub const NODES_DIR: &str = "nodes";
pub const NODES_TOC: &str = "nodes/toc.bin";
const NODES_TOC_FILE: &str = "toc.bin";
const NODES_TOC_MAGIC: &[u8; 4] = b"VNTC";
/// Version counter for the bucketed node-store TOC (`VNTC`). v2 (P4.3) appends the FILE
/// TABLE — per file `{file_key u64, dense row_start u64, rows u32}` in dense order — the
/// one map every `(file_key, ordinal)`-coded family (evidence, edges) densifies through.
const NODES_VERSION: u32 = 2;
/// TOC header: magic + version + bucket count u32 + total rows u64.
const NODES_TOC_HEADER: usize = 20;
/// One per-bucket TOC row: rows u32 + vseg len/digest u64 + heap len/digest u64.
const NODES_TOC_ROW: usize = 36;
/// One file-table row: file_key u64 + dense row_start u64 + rows u32.
const NODES_FILE_ROW: usize = 20;

/// Which node-store layout [`Kg::save_with`] publishes. Readers sniff; only writers choose.
#[derive(Debug, Clone)]
pub enum SegmentLayout {
  Flat,
  Bucketed {
    /// Canonical tree root — bucket membership hashes tree-relative spellings.
    tree_root: String,
    /// Prior generation dir, when one exists: unchanged buckets hard-link from it.
    prior: Option<PathBuf>,
    /// The generation's LIVE FILE COUNT (manifest entries) — the bucket law's one input,
    /// pinned by the caller so every artifact family buckets identically. Deriving it
    /// from File nodes would drift under parse-health exclusion (excluded files keep
    /// manifest entries and products but grow no nodes).
    live_files: usize,
  },
}

/// Whether `name` (a generation-relative artifact name) belongs to the bucketed node
/// store: the TOC or a `nodes/<k>.vseg` / `nodes/<k>.heap` slab.
pub fn is_nodes_member(name: &str) -> bool {
  if name == NODES_TOC {
    return true;
  }
  name
    .strip_prefix("nodes/")
    .and_then(|f| f.strip_suffix(".vseg").or_else(|| f.strip_suffix(".heap")))
    .is_some_and(|k| !k.is_empty() && k.len() <= 5 && k.bytes().all(|b| b.is_ascii_digit()))
}

/// Test fixture: a minimal `nodes/toc.bin` whose prefix sums equal `bases` — lets the
/// evidence unit tests exercise the bucketed store without building a full generation.
#[cfg(test)]
pub(crate) fn write_node_bases_fixture(dir: &Path, bases: &[u64]) -> io::Result<()> {
  use std::io::Write as _;
  fs::create_dir_all(dir.join(NODES_DIR))?;
  let mut out = fs::File::create(dir.join(NODES_TOC))?;
  out.write_all(NODES_TOC_MAGIC)?;
  out.write_all(&NODES_VERSION.to_le_bytes())?;
  out.write_all(&((bases.len() - 1) as u32).to_le_bytes())?;
  out.write_all(&bases[bases.len() - 1].to_le_bytes())?;
  for pair in bases.windows(2) {
    out.write_all(&((pair[1] - pair[0]) as u32).to_le_bytes())?;
    out.write_all(&[0u8; 32])?; // vseg/heap lens + digests: unread by the bases derivation
  }
  // Synthetic file table: one file per non-empty bucket, key = 0x1000 + bucket index.
  let files: Vec<(u64, u64, u32)> = bases
    .windows(2)
    .enumerate()
    .filter(|(_, pair)| pair[1] > pair[0])
    .map(|(k, pair)| (0x1000 + k as u64, pair[0], (pair[1] - pair[0]) as u32))
    .collect();
  out.write_all(&(files.len() as u64).to_le_bytes())?;
  for (key, start, rows) in files {
    out.write_all(&key.to_le_bytes())?;
    out.write_all(&start.to_le_bytes())?;
    out.write_all(&rows.to_le_bytes())?;
  }
  Ok(())
}

/// Dense-id point lookup over contiguous per-slab column stripes: binary search on the
/// stripe bases (one stripe — the flat/sealed case — resolves in a single probe).
pub struct Striped<'a, T> {
  stripes: Vec<(u64, &'a [T])>,
}

impl<'a, T: Copy> Striped<'a, T> {
  fn new(stripes: Vec<(u64, &'a [T])>) -> Self {
    Self { stripes }
  }

  pub fn get(&self, row: u64) -> Option<T> {
    let at = self.stripes.partition_point(|&(base, _)| base <= row);
    let (base, stripe) = self.stripes.get(at.checked_sub(1)?)?;
    stripe.get((row - base) as usize).copied()
  }
}

/// Per-bucket row/heap boundaries of a sealed graph (row_starts has buckets+1 entries),
/// plus the per-file identity table (`(file_key, dense row_start, rows)` in dense order).
struct BucketBounds {
  buckets: u32,
  row_starts: Vec<u64>,
  files: Vec<(u64, u64, u32)>,
}

/// One bucket's freshly built slab, ready to land or be carried.
struct BuiltBucket {
  rows: u32,
  vseg: Vec<u8>,
  vseg_digest: u64,
  heap_range: (usize, usize),
  /// Populated when the source heap is an unmapped disk file so `save_nodes_bucketed`
  /// writes the bucket's slice from this bounded buffer without mapping the full heap.
  heap_bytes: Option<Vec<u8>>,
  heap_len: usize,
  heap_digest: u64,
}

/// The node half of the graph-cache stamp: an xxh3 fold of the per-bucket `vseg` digests
/// in bucket order — the digests the TOC already records when each slab is written. Every
/// site that stamps or validates `graph.bin` derives it from here (the seal, the loader,
/// the respan / defs-stable / defs-changed composes), so it costs O(buckets) instead of
/// re-hashing every node segment: on the kernel that re-hash was 1.4 GB per compose and
/// per load (BENCHMARKS.md 2026-09-06). Old stamps (raw-byte folds) are retired by
/// `edgestore::STAMP_VERSION`, not by colliding with these values.
pub(crate) fn fold_vseg_digests(digests: impl IntoIterator<Item = u64>) -> u64 {
  let mut fold = xxhash_rust::xxh3::Xxh3::new();
  for digest in digests {
    fold.update(&digest.to_le_bytes());
  }
  fold.digest()
}

/// [`fold_vseg_digests`] over a nodes TOC's bytes (`nodes/toc.bin`); `None` when the
/// bytes are not a nodes TOC.
pub(crate) fn nodes_toc_stamp(toc: &[u8]) -> Option<u64> {
  if toc.len() < NODES_TOC_HEADER || &toc[0..4] != NODES_TOC_MAGIC {
    return None;
  }
  let buckets = u32::from_le_bytes(toc[8..12].try_into().ok()?) as usize;
  if toc.len() < NODES_TOC_HEADER + buckets * NODES_TOC_ROW {
    return None;
  }
  Some(fold_vseg_digests((0..buckets).map(|k| {
    let at = NODES_TOC_HEADER + k * NODES_TOC_ROW + 12;
    u64::from_le_bytes(toc[at..at + 8].try_into().expect("8 bytes in range"))
  })))
}

struct NodesTocRow {
  rows: u32,
  vseg_len: u64,
  vseg_digest: u64,
  heap_len: u64,
  heap_digest: u64,
}

struct NodesToc {
  total: u64,
  rows: Vec<NodesTocRow>,
  /// Per file: `(file_key, dense row_start, rows)` in dense (row_start) order.
  files: Vec<(u64, u64, u32)>,
}

impl NodesToc {
  /// Parse a node-store TOC. `None` on any structural inconsistency — the caller decides
  /// whether that is fatal (a load) or merely disables the carry (a save).
  fn load(path: &Path) -> Option<NodesToc> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < NODES_TOC_HEADER || &bytes[0..4] != NODES_TOC_MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != NODES_VERSION {
      return None;
    }
    let buckets = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    if buckets == 0 || buckets > crate::identity::BUCKET_MAX as usize {
      return None;
    }
    let total = u64::from_le_bytes(bytes[12..20].try_into().ok()?);
    if bytes.len() < NODES_TOC_HEADER + buckets * NODES_TOC_ROW {
      return None;
    }
    let mut rows = Vec::with_capacity(buckets);
    for k in 0..buckets {
      let at = NODES_TOC_HEADER + k * NODES_TOC_ROW;
      let row = &bytes[at..at + NODES_TOC_ROW];
      rows.push(NodesTocRow {
        rows: u32::from_le_bytes(row[0..4].try_into().ok()?),
        vseg_len: u64::from_le_bytes(row[4..12].try_into().ok()?),
        vseg_digest: u64::from_le_bytes(row[12..20].try_into().ok()?),
        heap_len: u64::from_le_bytes(row[20..28].try_into().ok()?),
        heap_digest: u64::from_le_bytes(row[28..36].try_into().ok()?),
      });
    }
    if rows.iter().map(|r| u64::from(r.rows)).sum::<u64>() != total {
      return None;
    }
    let files_at = NODES_TOC_HEADER + buckets * NODES_TOC_ROW;
    let file_count =
      u64::from_le_bytes(bytes.get(files_at..files_at + 8)?.try_into().ok()?) as usize;
    let table_at = files_at + 8;
    if bytes.len() < table_at + file_count * NODES_FILE_ROW {
      return None;
    }
    let mut files = Vec::with_capacity(file_count);
    let mut prev_start = 0u64;
    for i in 0..file_count {
      let at = table_at + i * NODES_FILE_ROW;
      let row = &bytes[at..at + NODES_FILE_ROW];
      let key = u64::from_le_bytes(row[0..8].try_into().ok()?);
      let start = u64::from_le_bytes(row[8..16].try_into().ok()?);
      let rows_in_file = u32::from_le_bytes(row[16..20].try_into().ok()?);
      if start < prev_start || start + u64::from(rows_in_file) > total {
        return None; // not dense order or beyond the universe
      }
      prev_start = start;
      files.push((key, start, rows_in_file));
    }
    Some(NodesToc { total, rows, files })
  }

  /// Fold of per-bucket `vseg_digest` values (matches [`nodes_toc_stamp`]).
  fn vseg_stamp(&self) -> u64 {
    fold_vseg_digests(self.rows.iter().map(|r| r.vseg_digest))
  }

  /// O(buckets) identity stamp over both per-bucket `vseg` and `heap` digests for
  /// additive sidecars (`ann.stamp`, `postings.bin`, `communities.bin`, `observed.bin`).
  fn segment_stamp(&self) -> u64 {
    fold_vseg_digests(
      self
        .rows
        .iter()
        .flat_map(|r| [r.vseg_digest, r.heap_digest]),
    )
  }

  fn to_id_map(&self) -> NodeIdMap {
    let mut bases = Vec::with_capacity(self.rows.len() + 1);
    let mut base = 0u64;
    for row in &self.rows {
      bases.push(base);
      base += u64::from(row.rows);
    }
    bases.push(base);
    NodeIdMap::from_parts(bases, self.files.clone())
  }
}

/// The dense-id ⇄ `(file_key, ordinal)` map of one bucketed generation — built from the
/// node-store TOC's file table, consumed by every family that stores durable coordinates
/// (evidence, edges). Also carries the per-bucket dense bases.
pub struct NodeIdMap {
  /// Per-bucket dense bases (`buckets + 1` prefix sums).
  bases: Vec<u64>,
  /// `(file_key, dense row_start, rows)` in dense order — locate by row_start.
  by_start: Vec<(u64, u64, u32)>,
  /// The same rows sorted by file_key — densify by key. Keys are collision-gated at build.
  by_key: Vec<(u64, u64, u32)>,
  /// Dense per-id `(file_key, ordinal)` table, built on first bulk use (the WRITE paths
  /// convert tens of millions of endpoints — a binary search each measured ~0.6 s per
  /// kernel edit; readers doing per-query point lookups never pay the table).
  dense: std::sync::OnceLock<Vec<(u64, u32)>>,
}

impl NodeIdMap {
  /// Load from a generation directory's node-store TOC.
  pub fn from_dir(dir: &Path) -> Option<NodeIdMap> {
    let toc = NodesToc::load(&dir.join(NODES_TOC))?;
    let mut bases = Vec::with_capacity(toc.rows.len() + 1);
    let mut base = 0u64;
    for row in &toc.rows {
      bases.push(base);
      base += u64::from(row.rows);
    }
    bases.push(base);
    Some(Self::from_parts(bases, toc.files))
  }

  /// Construct a map from explicit parts — the defs-changed compose builds the
  /// SUCCESSOR identity in RAM (shift-law bases + the swapped file row) before any
  /// artifact exists to load it from.
  pub fn from_parts(bases: Vec<u64>, by_start: Vec<(u64, u64, u32)>) -> NodeIdMap {
    let mut by_key = by_start.clone();
    by_key.sort_unstable_by_key(|&(key, _, _)| key);
    NodeIdMap {
      bases,
      by_start,
      by_key,
      dense: std::sync::OnceLock::new(),
    }
  }

  /// The dense table for bulk conversion (write paths): one O(nodes) fill, then O(1) per
  /// endpoint.
  ///
  /// The fill is serial on purpose: the bucketed save paths call this from inside rayon
  /// tasks, and a rayon dispatch inside `get_or_init` lets the initializing worker steal a
  /// sibling task that re-enters this same `OnceLock` — a reentrant init, which deadlocks
  /// (<https://doc.rust-lang.org/std/sync/struct.OnceLock.html#method.get_or_init>).
  /// File rows apply in `by_start` order, so a later row wins on any overlap. Panics when
  /// a file row runs past the last base, as indexing always did.
  fn dense_table(&self) -> &[(u64, u32)] {
    self.dense.get_or_init(|| {
      let total = self.bases.last().copied().unwrap_or(0) as usize;
      assert!(
        self
          .by_start
          .iter()
          .all(|&(_, start, rows)| start + u64::from(rows) <= total as u64),
        "file row past the last dense base"
      );
      let mut table = vec![(u64::MAX, u32::MAX); total];
      for &(key, start, rows) in &self.by_start {
        let rows_at = &mut table[start as usize..(start + u64::from(rows)) as usize];
        for (ordinal, slot) in (0u32..).zip(rows_at) {
          *slot = (key, ordinal);
        }
      }
      table
    })
  }

  /// [`NodeIdMap::locate`] through the dense table — the bulk-conversion form.
  pub fn locate_bulk(&self, id: u32) -> Option<(u64, u32)> {
    let entry = *self.dense_table().get(id as usize)?;
    (entry.0 != u64::MAX).then_some(entry)
  }

  pub fn bases(&self) -> &[u64] {
    &self.bases
  }

  /// The per-file identity rows `(file_key, dense row_start, rows)` in dense order.
  pub fn files(&self) -> &[(u64, u64, u32)] {
    &self.by_start
  }

  /// Dense id → `(file_key, ordinal)`. `None` outside the universe.
  pub fn locate(&self, id: u32) -> Option<(u64, u32)> {
    let raw = u64::from(id);
    let at = self
      .by_start
      .partition_point(|&(_, start, _)| start <= raw)
      .checked_sub(1)?;
    let (key, start, rows) = self.by_start[at];
    (raw < start + u64::from(rows)).then(|| (key, (raw - start) as u32))
  }

  /// `(file_key, ordinal)` → dense id. `None` for unknown keys or out-of-file ordinals.
  pub fn densify(&self, key: u64, ordinal: u32) -> Option<u32> {
    let at = self.by_key.partition_point(|&(k, _, _)| k < key);
    let &(k, start, rows) = self.by_key.get(at)?;
    (k == key && ordinal < rows).then(|| (start + u64::from(ordinal)) as u32)
  }
}

use crate::model::SymbolKind;

/// One stable way to say *which* symbol a query means — shared by the library, CLI, MCP,
/// and bindings. Display names are ergonomics, not identity: a bare-name selector that
/// matches several definitions is **ambiguous**, and query surfaces present the candidates
/// instead of silently merging their neighborhoods.
#[derive(Debug, Clone, Copy, Default)]
pub struct SymbolSelector<'a> {
  /// Dense node id — exact identity within one index generation.
  pub id: Option<u64>,
  /// Display name (used via the persisted name index).
  pub name: Option<&'a str>,
  /// Path filter: the node's file path must end with this suffix.
  pub path_suffix: Option<&'a str>,
  /// Symbol kind filter.
  pub kind: Option<crate::SymbolKind>,
  /// Durable external id (128-bit, hex on the wire) — the cross-generation bookmark form.
  pub external_id: Option<u128>,
}

/// "VNI1" — the persisted name index's magic.
const NAMES_MAGIC: u32 = 0x564E_4931;

/// Map `names.idx` under `dir` if present and shaped for exactly `node_count` rows; `None`
/// (scan fallback) otherwise — an older index dir simply lacks the sidecar.
/// Resolve an index root to the directory actually holding its artifacts (IMPROVEMENTS §4).
///
/// A generation-layout root carries a small `CURRENT` file naming the live, immutable,
/// content-addressed generation (`gen/<id>`); artifacts live inside it and a rebuild swaps
/// `CURRENT` atomically, so a reader always sees one complete generation — never a mixture.
/// A legacy/flat root (no `CURRENT`) resolves to itself, so pre-generation indexes and
/// unit tests that write artifacts directly keep working unchanged.
///
/// Idempotent: a resolved generation directory contains no `CURRENT`, so re-resolving is a
/// no-op — callers may resolve defensively at any boundary. A `CURRENT` that names a missing
/// or escaping path is ignored (treated as no index) rather than followed.
pub fn resolve_index_dir(root: &Path) -> PathBuf {
  let pointer = root.join("CURRENT");
  let Ok(named) = std::fs::read_to_string(&pointer) else {
    return root.to_path_buf();
  };
  let named = named.trim();
  // The pointer must name a simple relative subpath (e.g. "gen/<id>"): no absolute paths, no
  // parent escapes — a corrupt or hostile pointer must not redirect reads outside the root.
  let ok_shape = !named.is_empty()
    && !named.starts_with('/')
    && std::path::Path::new(named)
      .components()
      .all(|c| matches!(c, std::path::Component::Normal(_)));
  if !ok_shape {
    return root.to_path_buf();
  }
  let target = root.join(named);
  if target.is_dir() {
    target
  } else {
    root.to_path_buf()
  }
}

fn open_names_index(
  dir: &Path,
  policy: &ResourcePolicy,
  node_count: usize,
) -> Option<(vorpal_mem::PodColumn<u64>, vorpal_mem::PodColumn<u64>)> {
  let store = std::sync::Arc::new(
    MappedStore::map_file(
      &dir.join("names.idx"),
      StoreKind::Canonical,
      AccessPattern::Random,
      Hotness::Hot,
      policy,
    )
    .ok()?,
  );
  let bytes = store.as_bytes();
  if bytes.len() < 8 || bytes[0..4] != NAMES_MAGIC.to_le_bytes() {
    return None;
  }
  let count = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
  if count != node_count || bytes.len() != 8 + count * 16 {
    return None; // foreign generation or torn write: scan fallback stays correct
  }
  let hashes =
    vorpal_mem::PodColumn::from_mapped_le(&store, 8, count * 8, u64::from_le_bytes).ok()?;
  let ids =
    vorpal_mem::PodColumn::from_mapped_le(&store, 8 + count * 8, count * 8, u64::from_le_bytes)
      .ok()?;
  Some((hashes, ids))
}

/// Write `name` under `dir` through a unique sibling temp file, then atomically swap it in.
/// Temps a crashed writer left behind (`.{name}.{pid}.{seq}.tmp` whose pid no longer runs)
/// are reclaimed first; a live writer's temp is never touched.
fn write_via_tmp(
  dir: &Path,
  name: &str,
  write: impl FnOnce(&mut std::io::BufWriter<fs::File>) -> io::Result<()>,
) -> io::Result<()> {
  use std::io::Write;
  use std::sync::atomic::{AtomicU64, Ordering};

  struct TempFileGuard {
    path: PathBuf,
    armed: bool,
  }
  impl Drop for TempFileGuard {
    fn drop(&mut self) {
      if self.armed {
        let _ = fs::remove_file(&self.path);
      }
    }
  }

  static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);
  let pid = std::process::id();
  reclaim_dead_writer_temps(dir, name, pid);
  let (tmp, file) = loop {
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let candidate = dir.join(format!(".{name}.{pid}.{seq}.tmp"));
    match fs::OpenOptions::new()
      .write(true)
      .create_new(true)
      .open(&candidate)
    {
      Ok(file) => break (candidate, file),
      Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
      Err(err) => return Err(err),
    }
  };
  let mut guard = TempFileGuard {
    path: tmp,
    armed: true,
  };
  let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
  write(&mut out)?;
  out.flush()?;
  drop(out);
  replace_file(&guard.path, &dir.join(name))?;
  guard.armed = false;
  Ok(())
}

fn is_ascii_digits(s: &str) -> bool {
  !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Remove `write_via_tmp` temps for `name` in `dir` whose writer process has exited.
fn reclaim_dead_writer_temps(dir: &Path, name: &str, own_pid: u32) {
  let Ok(entries) = fs::read_dir(dir) else {
    return;
  };
  let prefix = format!(".{name}.");
  for entry in entries.flatten() {
    let file_name = entry.file_name();
    let owner = file_name
      .to_str()
      .and_then(|n| n.strip_prefix(prefix.as_str()))
      .and_then(|rest| rest.strip_suffix(".tmp"))
      .and_then(|rest| rest.split_once('.'))
      .filter(|(pid, seq)| is_ascii_digits(pid) && is_ascii_digits(seq))
      .filter(|(_, seq)| seq.parse::<u64>().is_ok())
      .and_then(|(pid, _)| pid.parse::<u32>().ok());
    if let Some(pid) = owner
      && pid != own_pid
      && !process_alive(pid)
    {
      let _ = fs::remove_file(entry.path());
    }
  }
}

/// Whether `pid` names a running process. `kill(pid, 0)` delivers no signal and fails with
/// `ESRCH` only when no such process exists (POSIX `kill(2)`); `EPERM` means it exists under
/// another user. Unknown platforms report every pid alive, so nothing is reclaimed.
#[cfg(unix)]
fn process_alive(pid: u32) -> bool {
  /// `ESRCH` from `<sys/errno.h>` (macOS) and `<asm-generic/errno-base.h>` (Linux).
  const ESRCH: i32 = 3;
  unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
  }
  let Ok(pid) = i32::try_from(pid) else {
    return true;
  };
  if pid <= 0 {
    return true;
  }
  // SAFETY: signal 0 performs only the existence and permission check.
  let rc = unsafe { kill(pid, 0) };
  rc == 0 || io::Error::last_os_error().raw_os_error() != Some(ESRCH)
}

#[cfg(not(unix))]
fn process_alive(_pid: u32) -> bool {
  true
}

/// Atomic-replace rename (POSIX semantics; Windows needs the destination cleared first).
fn replace_file(tmp: &Path, dest: &Path) -> io::Result<()> {
  #[cfg(windows)]
  let _ = fs::remove_file(dest);
  fs::rename(tmp, dest)
}

/// A resolved node's attributes, borrowing the string heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeView<'a> {
  pub kind: SymbolKind,
  pub name: &'a str,
  pub path: &'a str,
  pub signature: &'a str,
  pub content_hash: u64,
  /// Durable external id: first 128 bits of `blake3(path, entity_path)` — stable across
  /// rebuilds and dense-id shifts for the same logical symbol; a move/rename mints a new id
  /// (an explicit identity transition). `None` on segments written before the columns existed.
  pub external_id: Option<u128>,
  pub exported: bool,
  /// Definition byte range in `path`; `(0, 0)` when unknown (File nodes, pre-span segments).
  pub span: (u32, u32),
}

/// Directory positions of the node segment's columns, resolved once at construction so point
/// access (`kg.node` in every hot loop) is allocation-free: no name hashing, no per-field
/// directory scan (measured: 6 heap allocations per `node()` call before this cache).
/// See [`Kg::raw_node_rows`].
pub(crate) struct RawNodeRows {
  pub kind: Vec<u8>,
  pub name_off: Vec<u32>,
  pub name_len: Vec<u32>,
  pub path_off: Vec<u32>,
  pub path_len: Vec<u32>,
  pub sig_off: Vec<u32>,
  pub sig_len: Vec<u32>,
  pub content_hash: Vec<u64>,
  pub eid_lo: Vec<u64>,
  pub eid_hi: Vec<u64>,
  pub flags: Vec<u8>,
  pub span_start: Vec<u32>,
  pub span_end: Vec<u32>,
  pub heap: Vec<u8>,
}

struct NodeColumns {
  kind: usize,
  name_off: usize,
  name_len: usize,
  path_off: usize,
  path_len: usize,
  sig_off: usize,
  sig_len: usize,
  content_hash: usize,
  flags: usize,
  /// Definition byte spans — `None` on segments written before the columns existed
  /// (spans then read as `(0, 0)`: "unknown").
  span_start: Option<usize>,
  span_end: Option<usize>,
  /// Durable external id halves — `None` on pre-eid segments (external ids then read `None`).
  eid_lo: Option<usize>,
  eid_hi: Option<usize>,
  /// Calls-SCC size (B6 v1.5) — `None` on segments sealed before the column existed.
  scc_size: Option<usize>,
}

impl NodeColumns {
  fn resolve(segment: &Segment) -> Option<Self> {
    Some(Self {
      kind: segment.column_index("kind")?,
      name_off: segment.column_index("name_off")?,
      name_len: segment.column_index("name_len")?,
      path_off: segment.column_index("path_off")?,
      path_len: segment.column_index("path_len")?,
      sig_off: segment.column_index("sig_off")?,
      sig_len: segment.column_index("sig_len")?,
      content_hash: segment.column_index("content_hash")?,
      flags: segment.column_index("flags")?,
      span_start: segment.column_index("span_start"),
      span_end: segment.column_index("span_end"),
      eid_lo: segment.column_index("eid_lo"),
      eid_hi: segment.column_index("eid_hi"),
      scc_size: segment.column_index("scc_size"),
    })
  }
}

/// Backing store for one node slab's string heap. Loaded generations and in-RAM seals keep
/// a zero-copy `InMemory` column; cold streaming builds hand off an unmapped read-only
/// `Disk` file handle so `bucket_bounds`, `save_nodes_bucketed`, and `write_names_index`
/// read bounded spans via positional `pread` without pinning 935 MB of resident file pages.
/// Query methods (`node`, `node_name`, `node_path`, `build_names_index`) lazily map `Disk`
/// on first slice access via `OnceLock`.
pub(crate) enum HeapSlab {
  InMemory(vorpal_mem::PodColumn<u8>),
  Disk {
    file: fs::File,
    len: usize,
    mapped: std::sync::OnceLock<vorpal_mem::PodColumn<u8>>,
  },
}

impl HeapSlab {
  fn len(&self) -> usize {
    match self {
      HeapSlab::InMemory(col) => col.len(),
      HeapSlab::Disk { len, .. } => *len,
    }
  }

  fn resident_bytes(&self) -> Option<&[u8]> {
    match self {
      HeapSlab::InMemory(col) => Some(&col[..]),
      HeapSlab::Disk { mapped, .. } => mapped.get().map(|col| &col[..]),
    }
  }

  fn as_bytes(&self) -> &[u8] {
    match self {
      HeapSlab::InMemory(col) => &col[..],
      HeapSlab::Disk { file, len, mapped } => mapped.get_or_init(|| {
        crate::writer::map_heap_file(file, *len).expect("lazy mmap of streamed string heap failed")
      }),
    }
  }

  fn read_range_into(&self, start: usize, end: usize, buf: &mut Vec<u8>) -> io::Result<()> {
    if start > end || end > self.len() {
      return Err(io::Error::other("heap slice out of bounds"));
    }
    let len = end - start;
    buf.resize(len, 0);
    if len == 0 {
      return Ok(());
    }
    if let Some(bytes) = self.resident_bytes() {
      buf.copy_from_slice(&bytes[start..end]);
      return Ok(());
    }
    let HeapSlab::Disk { file, .. } = self else {
      unreachable!("resident_bytes handles InMemory");
    };
    crate::writer::read_exact_at(file, buf, start as u64)
  }

  fn copy_to(&self, out: &mut impl io::Write) -> io::Result<()> {
    if let Some(bytes) = self.resident_bytes() {
      return out.write_all(bytes);
    }
    let HeapSlab::Disk { file, len, .. } = self else {
      unreachable!("resident_bytes handles InMemory");
    };
    let mut chunk = vec![0u8; (1 << 20).min(*len)];
    let mut off = 0usize;
    while off < *len {
      let take = chunk.len().min(*len - off);
      crate::writer::read_exact_at(file, &mut chunk[..take], off as u64)?;
      out.write_all(&chunk[..take])?;
      off += take;
    }
    Ok(())
  }
}

#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
  dev: u64,
  ino: u64,
}

#[cfg(unix)]
impl FileIdentity {
  fn from_metadata(meta: &fs::Metadata) -> Self {
    use std::os::unix::fs::MetadataExt;
    Self {
      dev: meta.dev(),
      ino: meta.ino(),
    }
  }

  fn of_file(file: &fs::File) -> Option<Self> {
    file.metadata().ok().map(|m| Self::from_metadata(&m))
  }

  /// Identity of the regular file at `path`. A symlink leaf has none, so a save never adopts
  /// or renames a link into another directory's file; parent-directory aliases still resolve.
  fn of_path(path: &Path) -> Option<Self> {
    fs::symlink_metadata(path)
      .ok()
      .filter(|m| m.file_type().is_file())
      .map(|m| Self::from_metadata(&m))
  }
}

/// Provenance of a single-slab graph's flat string heap on disk, separating the streamed
/// staging file from a flat-loaded generation's `strings.heap`.
enum HeapOrigin {
  /// In-RAM seal or bucketed load: no single flat heap file on disk.
  None,
  /// Cold streaming seal (`KgWriter::stream_heap_to`) backed by `HeapSlab::Disk`'s open fd.
  /// `published` guards the one-shot fast-path rename so concurrent or repeated saves fall
  /// back to copying from the open fd without racing on `strings.heap.tmp`.
  Streamed {
    staged_path: PathBuf,
    published: std::sync::atomic::AtomicBool,
  },
  /// Flat generation loaded from `path`, with inode identity captured from the opened fd.
  Loaded {
    path: PathBuf,
    #[cfg(unix)]
    identity: Option<FileIdentity>,
  },
}

impl HeapOrigin {
  fn parent_dir(&self) -> Option<&Path> {
    match self {
      Self::None => None,
      Self::Streamed { staged_path, .. } => staged_path.parent(),
      Self::Loaded { path, .. } => path.parent(),
    }
  }
}

/// A queryable knowledge graph: a node segment (SoA columns) + string heap + compacted graph.
pub struct Kg {
  /// Node slabs covering the dense id space in order — ONE for a sealed in-RAM graph or a
  /// flat (v1) generation, one per bucket for a bucketed (P4.2) generation. `cols` and
  /// `heaps` are parallel: slab k's heap-offset columns are LOCAL to `heaps[k]`, so a
  /// bucketed load rebases nothing.
  segments: Vec<Segment>,
  cols: Vec<NodeColumns>,
  heaps: Vec<HeapSlab>,
  /// Cached total rows across slabs (`node_count` stays O(1)).
  total_rows: u64,
  /// Persisted name index (`names.idx`): `(xxh3(name), id)` pairs sorted by `(hash, id)`,
  /// mapped zero-copy. `None` for index dirs written before the sidecar existed — lookups
  /// fall back to the parallel scan.
  names: Option<(vorpal_mem::PodColumn<u64>, vorpal_mem::PodColumn<u64>)>,
  /// On-disk provenance of a flat graph's string heap (streamed commit or flat load) —
  /// lets `save_nodes_flat` rename or skip only when file identity matches.
  heap_origin: HeapOrigin,
  /// The generation directory this graph was loaded from (`None` for in-RAM seals) — the
  /// anchor for lazy sidecars (communities) under either layout.
  home_dir: Option<std::path::PathBuf>,
  /// Per-edge evidence sidecar (`evidence.bin`), mapped zero-copy. `None` for in-RAM graphs
  /// and generations written before the sidecar existed — queries answer "no evidence
  /// recorded", never an error.
  /// The retained evidence family. `Kg::load` opens it with the generation; a graph sealed
  /// in memory (the daemon's served overlay graph) attaches it once its own generation is
  /// committed — see [`Kg::attach_evidence`].
  evidence: std::sync::OnceLock<crate::evidence::EvidenceStore>,
  graph: Graph,
  directory: SegmentDirectory,
  /// The community sidecar (`communities.bin`), loaded on first use and validated against
  /// the node-segment stamp — absent or stale reads as `None` for every node.
  communities: std::sync::OnceLock<Option<Vec<u32>>>,
  /// Cached node-segment identity stamp: pre-populated in O(buckets) from `nodes/toc.bin`
  /// digests for bucketed generations (avoiding a 1.4 GB `nodes/*.vseg` re-hash on every
  /// open), or computed once on demand via streaming `xxh3` for flat / in-memory graphs.
  segment_stamp: std::sync::OnceLock<u64>,
  /// Per-file `(file_key, dense_row_start, rows)` table in dense order from `nodes/toc.bin`
  /// (`None` on flat / in-memory graphs). Enables O(files) file iteration and O(log F)
  /// `FileKey -> (row_start, rows)` lookups without scanning every node in the graph.
  toc_files: Option<Vec<(u64, u64, u32)>>,
  /// Lazily sorted copy of `toc_files` keyed by `file_key` for O(log F) point lookups.
  toc_files_by_key: std::sync::OnceLock<Vec<(u64, u64, u32)>>,
}

impl Kg {
  pub(crate) fn new(
    nodes: Segment,
    heap: Vec<u8>,
    graph: Graph,
    directory: SegmentDirectory,
  ) -> Result<Self, SegmentError> {
    Self::with_slabs(
      vec![nodes],
      vec![HeapSlab::InMemory(vorpal_mem::PodColumn::from_vec(heap))],
      HeapOrigin::None,
      None,
      graph,
      directory,
    )
  }

  /// Construct over an unmapped disk-backed string heap — the cold streaming commit path,
  /// keeping `strings.heap.tmp` out of process RSS through seal, evidence save, and kg save.
  pub(crate) fn with_disk_heap(
    nodes: Segment,
    file: fs::File,
    len: usize,
    path: std::path::PathBuf,
    mapped: std::sync::OnceLock<vorpal_mem::PodColumn<u8>>,
    graph: Graph,
    directory: SegmentDirectory,
  ) -> Result<Self, SegmentError> {
    let heap = HeapSlab::Disk { file, len, mapped };
    let origin = HeapOrigin::Streamed {
      staged_path: path,
      published: std::sync::atomic::AtomicBool::new(false),
    };
    Self::with_slabs(vec![nodes], vec![heap], origin, None, graph, directory)
  }

  /// The general constructor: parallel node/heap slabs covering the dense id space in
  /// directory order. Single-slab callers are the sealed/flat paths; the bucketed load
  /// hands one slab per bucket.
  fn with_slabs(
    segments: Vec<Segment>,
    heaps: Vec<HeapSlab>,
    heap_origin: HeapOrigin,
    home_dir: Option<std::path::PathBuf>,
    graph: Graph,
    directory: SegmentDirectory,
  ) -> Result<Self, SegmentError> {
    if segments.len() != heaps.len() {
      return Err(SegmentError::Corrupt("node slabs and heap slabs disagree"));
    }
    let cols = segments
      .iter()
      .map(NodeColumns::resolve)
      .collect::<Option<Vec<_>>>()
      .ok_or(SegmentError::Corrupt(
        "node segment missing a required column",
      ))?;
    let total_rows = segments.iter().map(Segment::row_count).sum();
    Ok(Self {
      segments,
      cols,
      heaps,
      total_rows,
      heap_origin,
      home_dir,
      names: None,
      evidence: std::sync::OnceLock::new(),
      graph,
      directory,
      communities: std::sync::OnceLock::new(),
      segment_stamp: std::sync::OnceLock::new(),
      toc_files: None,
      toc_files_by_key: std::sync::OnceLock::new(),
    })
  }

  /// This node's `calls`-graph community (dense id), from the warm-time sidecar. `None`
  /// until a warm has built it for this generation — "unknown", never "alone".
  pub fn community(&self, id: NodeId) -> Option<u32> {
    let table = self.communities.get_or_init(|| {
      let dir = self
        .home_dir
        .as_deref()
        .or_else(|| self.heap_origin.parent_dir())?;
      crate::communities::load(dir, self.node_segment_stamp(), self.node_count())
    });
    table.as_ref()?.get(id.raw() as usize).copied()
  }

  /// The whole community table, when built (for summaries that walk every node once).
  pub fn communities(&self) -> Option<&[u32]> {
    self.community(NodeId::new(0));
    self.communities.get().and_then(|t| t.as_deref())
  }

  pub fn node_count(&self) -> usize {
    self.total_rows as usize
  }

  /// This node's calls-cycle component size: 1 outside any recursion, the knot's node
  /// count inside one. `None` on segments sealed before the column existed — absence is
  /// "unknown", never "acyclic".
  pub fn scc_size(&self, id: NodeId) -> Option<u32> {
    let (seg, row) = self.directory.locate(id)?;
    let seg = seg as usize;
    self.segments[seg]
      .column_at(self.cols[seg].scc_size?)?
      .get_u32(row)
  }

  /// Total directed edges (each stored edge counted once).
  pub fn edge_count(&self) -> u64 {
    self.graph.edge_count() as u64
  }

  /// The underlying CSR/CSC graph — read-only access for traversal engines that need
  /// allocation-free adjacency walks with their own budgets (vorpal-query's bounded BFS),
  /// which `out_neighbors`/`in_neighbors` (allocating) and the fixed-shape `reachable_*`
  /// wrappers don't serve.
  pub fn graph(&self) -> &vorpal_graph::Graph {
    &self.graph
  }

  /// Incoming-edge count for one node — two mapped offset reads, no allocation (unlike
  /// [`Kg::in_neighbors`], which materializes the row).
  pub fn in_degree(&self, id: NodeId) -> usize {
    self.graph.in_degree(id.raw() as u32)
  }

  /// In-degree over REFERENTIAL edges only — the "how used" signal: resolution-emitted
  /// reference families plus request/notify usage, EXCLUDING derived and topological
  /// families (`data_flows` duplicates its call pair; `similar_to` and `changes_with` are
  /// similarity/history topology, not usage) and structural containment. The flow-era
  /// merge added those families, silently inflating every raw-degree "popularity" reading;
  /// rank signals must consume THIS, never the raw CSC degree.
  pub fn in_degree_referential(&self, id: NodeId) -> usize {
    self
      .in_edge_types_of(id)
      .iter()
      .filter(|&&tag| {
        matches!(
          EdgeType(tag).base(),
          EdgeType::CALLS
            | EdgeType::REFERENCES
            | EdgeType::IMPORTS
            | EdgeType::IMPLEMENTS
            | EdgeType::OF_TYPE
            | EdgeType::OVERRIDES
            | EdgeType::REQUESTS
            | EdgeType::NOTIFIES
        )
      })
      .count()
  }

  /// The incoming edges' packed type tags for one node, zero-copy (confidence in the high
  /// byte — compare through [`EdgeType::base`]). The allocation-free spine of whole-graph
  /// liveness scans.
  pub fn in_edge_types_of(&self, id: NodeId) -> &[u16] {
    self.graph.in_edge_types(id.raw() as u32)
  }

  /// Visit the referenced-name hash of every retained evidence occurrence (all outcomes).
  /// Returns `false` when the generation carries no sidecar — callers must then treat
  /// name-based suppression as unavailable, not as "nothing was referenced".
  pub fn for_each_evidence_name_hash(&self, f: impl FnMut(u32)) -> bool {
    match self.evidence.get() {
      Some(store) => {
        store.for_each_name_hash(f);
        true
      }
      None => false,
    }
  }

  /// Outgoing-edge count for one node — two mapped offset reads, no allocation.
  pub fn out_degree(&self, id: NodeId) -> usize {
    self.graph.out_degree(id.raw() as u32)
  }

  /// Node counts bucketed by symbol kind: one pass over the mapped kind column (u8/node).
  /// Ascending tag order, zero buckets omitted — deterministic by construction.
  pub fn node_count_by_kind(&self) -> Vec<(SymbolKind, u64)> {
    let mut buckets = [0u64; 256];
    for (segment, cols) in self.segments.iter().zip(&self.cols) {
      let Some(column) = segment.column_at(cols.kind) else {
        continue;
      };
      if let Some(tags) = column.as_slice::<u8>() {
        for &tag in tags {
          buckets[tag as usize] += 1;
        }
      } else {
        for row in 0..segment.row_count() {
          if let Some(tag) = column.get_u8(row) {
            buckets[tag as usize] += 1;
          }
        }
      }
    }
    buckets
      .iter()
      .enumerate()
      .filter(|&(_, &count)| count > 0)
      .map(|(tag, &count)| (SymbolKind::from_tag(tag as u8), count))
      .collect()
  }

  /// Directed edge counts bucketed by base relation: one parallel pass over the out-CSR
  /// type column (u16/edge, confidence byte stripped; per-chunk buckets merged — counts
  /// commute, so the result is order-independent). Ascending tag order, zero buckets omitted.
  pub fn edge_count_by_type(&self) -> Vec<(EdgeType, u64)> {
    use rayon::prelude::*;
    let etypes = self.graph.out_etypes_all();
    let buckets = etypes
      .par_chunks(1 << 20)
      .fold(
        || [0u64; 256],
        |mut buckets, chunk| {
          for &packed in chunk {
            buckets[EdgeType(packed).base().0 as usize & 0xff] += 1;
          }
          buckets
        },
      )
      .reduce(
        || [0u64; 256],
        |mut a, b| {
          for (a, b) in a.iter_mut().zip(b) {
            *a += b;
          }
          a
        },
      );
    buckets
      .iter()
      .enumerate()
      .filter(|&(_, &count)| count > 0)
      .map(|(tag, &count)| (EdgeType(tag as u16), count))
      .collect()
  }

  /// Every retained evidence occurrence for edges `from → to` (all edge types): the source
  /// span of each referencing token, the resolver branch that bound it, its confidence, and
  /// the candidate count — "why does this relation exist?" (§5). Empty when the generation
  /// carries no sidecar or the pair has none.
  pub fn edge_evidence(&self, from: NodeId, to: NodeId) -> Vec<crate::evidence::EvidenceRow> {
    self
      .evidence
      .get()
      .map(|store| store.edges_between(from.raw() as u32, to.raw() as u32))
      .unwrap_or_default()
  }

  /// The complete evidence row set — every edge occurrence resolution emitted, in canonical
  /// order. Empty when the generation carries no sidecar. This is the population a
  /// precision/recall evaluation measures over.
  pub fn all_evidence(&self) -> Vec<crate::evidence::EvidenceRow> {
    self
      .evidence
      .get()
      .map(|store| store.rows().collect())
      .unwrap_or_default()
  }

  /// The no-edge occurrences at `from` whose referenced-name hash matches (low 32 bits of
  /// xxh3 of the name) — "why is there no edge from here to anything named X?".
  pub fn evidence_absences(&self, from: NodeId, name_hash: u32) -> Vec<crate::evidence::EvidenceRow> {
    self
      .evidence
      .get()
      .map(|store| store.absences_from(from.raw() as u32, name_hash))
      .unwrap_or_default()
  }

  /// Attach the evidence family committed under `dir` to a graph sealed in memory. The
  /// daemon serves the overlay's sealed graph the moment it links and commits its
  /// generation in the background; the committed evidence rows are in that graph's own
  /// sealed-id space (the generation's bytes are the ones the served graph was sealed
  /// from), so attaching them makes call sites and `why` answer from the served graph
  /// without a reload. One-shot: a graph that already carries evidence keeps it (`false`).
  pub fn attach_evidence(&self, dir: &Path) -> bool {
    crate::evidence::EvidenceStore::open(dir).is_some_and(|store| self.evidence.set(store).is_ok())
  }

  /// Whether this graph has materialized an mmap for any disk-backed string heap slab.
  #[cfg(test)]
  pub(crate) fn disk_heap_is_mapped(&self) -> bool {
    self
      .heaps
      .iter()
      .any(|h| matches!(h, HeapSlab::Disk { mapped, .. } if mapped.get().is_some()))
  }

  /// Whether this graph carries an evidence family (loaded or attached).
  pub fn has_evidence(&self) -> bool {
    self.evidence.get().is_some()
  }

  /// Every retained evidence occurrence originating at `from` — the one-sided form.
  pub fn evidence_from(&self, from: NodeId) -> Vec<crate::evidence::EvidenceRow> {
    self
      .evidence
      .get()
      .map(|store| store.edges_from(from.raw() as u32))
      .unwrap_or_default()
  }

  /// The sealed node slabs' raw bytes, in dense-id (slab) order — what the freshness stamp
  /// folds. Hashing the *loaded* mappings (instead of re-reading files) pins the stamp to
  /// the generation actually being served — no load/hash race with a concurrent rebuild.
  pub fn node_segment_slabs(&self) -> impl Iterator<Item = &[u8]> {
    self.segments.iter().map(Segment::bytes)
  }

  pub fn is_empty(&self) -> bool {
    self.node_count() == 0
  }

  /// Resolve a node's attributes (§3.3). Reads HOT columns (`base + row·stride`) + the heap.
  /// Just the node's name, zero-copy — the whole-graph name-scan primitive (pattern
  /// matching, dedup passes) where materializing the full [`NodeView`] would read three
  /// heap strings per row to use one.
  pub fn node_name(&self, id: NodeId) -> Option<&str> {
    let (seg, row) = self.directory.locate(id)?;
    let seg = seg as usize;
    self.heap_str(seg, self.cols[seg].name_off, self.cols[seg].name_len, row)
  }

  /// Just the node's kind — one u8 column read. Whole-graph scans gate on this before
  /// touching any heap string.
  pub fn node_kind(&self, id: NodeId) -> Option<SymbolKind> {
    let (seg, row) = self.directory.locate(id)?;
    let seg = seg as usize;
    Some(SymbolKind::from_tag(
      self.segments[seg].column_at(self.cols[seg].kind)?.get_u8(row)?,
    ))
  }

  /// Just the node's definition span — two u32 column reads, no heap strings. `(0, 0)` on
  /// segments built before spans. Attribution loops (which definition holds this byte?)
  /// walk a file's run with this instead of decoding every node view.
  pub fn node_span(&self, id: NodeId) -> Option<(u32, u32)> {
    let (seg, row) = self.directory.locate(id)?;
    let seg = seg as usize;
    let (segment, cols) = (&self.segments[seg], &self.cols[seg]);
    Some(match (cols.span_start, cols.span_end) {
      (Some(start_col), Some(end_col)) => (
        segment.column_at(start_col)?.get_u32(row)?,
        segment.column_at(end_col)?.get_u32(row)?,
      ),
      _ => (0, 0),
    })
  }

  /// The raw kind-tag column as contiguous per-slab stripes `(dense id base, tags)`, in
  /// id order — the whole-graph scan fast path: no per-row directory lookup inside a
  /// stripe. One stripe for flat/sealed graphs, one per bucket for bucketed generations.
  /// `None` when any slab stores kinds some other way; callers fall back to
  /// [`Kg::node_kind`].
  pub fn kind_tag_stripes(&self) -> Option<Vec<(u64, &[u8])>> {
    let mut out = Vec::with_capacity(self.segments.len());
    let mut base = 0u64;
    for (segment, cols) in self.segments.iter().zip(&self.cols) {
      out.push((base, segment.column_at(cols.kind)?.as_slice::<u8>()?));
      base += segment.row_count();
    }
    Some(out)
  }

  /// The raw content-hash column as contiguous per-slab stripes `(dense id base, hashes)`
  /// — per-file digesting and cross-generation alignment without per-row lookups.
  pub fn content_hash_stripes(&self) -> Option<Vec<(u64, &[u64])>> {
    let mut out = Vec::with_capacity(self.segments.len());
    let mut base = 0u64;
    for (segment, cols) in self.segments.iter().zip(&self.cols) {
      out.push((base, segment.column_at(cols.content_hash)?.as_slice::<u64>()?));
      base += segment.row_count();
    }
    Some(out)
  }

  /// [`Kg::kind_tag_stripes`] wrapped for dense-id point lookups (O(log slabs) — one probe
  /// for flat graphs). The surfaces that used to index one flat slice by id use this.
  pub fn kind_tag_lookup(&self) -> Option<Striped<'_, u8>> {
    self.kind_tag_stripes().map(Striped::new)
  }

  /// [`Kg::content_hash_stripes`] wrapped for dense-id point lookups.
  pub fn content_hash_lookup(&self) -> Option<Striped<'_, u64>> {
    self.content_hash_stripes().map(Striped::new)
  }

  /// Just the node's defining path, zero-copy — scan passes that need file identity without
  /// the full three-string view.
  pub fn node_path(&self, id: NodeId) -> Option<&str> {
    let (seg, row) = self.directory.locate(id)?;
    let seg = seg as usize;
    self.heap_str(seg, self.cols[seg].path_off, self.cols[seg].path_len, row)
  }

  /// The node's durable identity pair `(external_id, content_hash)` — no heap-string reads.
  /// Cross-generation alignment (diffs) walks entire runs with this; `None` eid on pre-eid
  /// segments.
  pub fn node_identity(&self, id: NodeId) -> Option<(Option<u128>, u64)> {
    let (seg, row) = self.directory.locate(id)?;
    let (segment, cols) = (&self.segments[seg as usize], &self.cols[seg as usize]);
    let content_hash = segment.column_at(cols.content_hash)?.get_u64(row)?;
    let external_id = match (cols.eid_lo, cols.eid_hi) {
      (Some(lo_col), Some(hi_col)) => {
        let lo = segment.column_at(lo_col)?.get_u64(row)? as u128;
        let hi = segment.column_at(hi_col)?.get_u64(row)? as u128;
        Some((hi << 64) | lo)
      }
      _ => None,
    };
    Some((external_id, content_hash))
  }

  pub fn node(&self, id: NodeId) -> Option<NodeView<'_>> {
    let (seg, row) = self.directory.locate(id)?;
    let seg = seg as usize;
    let (segment, cols) = (&self.segments[seg], &self.cols[seg]);
    let kind = SymbolKind::from_tag(segment.column_at(cols.kind)?.get_u8(row)?);
    let content_hash = segment.column_at(cols.content_hash)?.get_u64(row)?;
    let exported = segment.column_at(cols.flags)?.get_u8(row)? & 1 != 0;
    let span = match (cols.span_start, cols.span_end) {
      (Some(start_col), Some(end_col)) => (
        segment.column_at(start_col)?.get_u32(row)?,
        segment.column_at(end_col)?.get_u32(row)?,
      ),
      _ => (0, 0),
    };
    let external_id = match (cols.eid_lo, cols.eid_hi) {
      (Some(lo_col), Some(hi_col)) => {
        let lo = segment.column_at(lo_col)?.get_u64(row)? as u128;
        let hi = segment.column_at(hi_col)?.get_u64(row)? as u128;
        Some((hi << 64) | lo)
      }
      _ => None,
    };
    Some(NodeView {
      kind,
      name: self.heap_str(seg, cols.name_off, cols.name_len, row)?,
      path: self.heap_str(seg, cols.path_off, cols.path_len, row)?,
      signature: self.heap_str(seg, cols.sig_off, cols.sig_len, row)?,
      content_hash,
      external_id,
      exported,
      span,
    })
  }

  /// Nodes whose durable external id equals `eid` — how a client re-resolves a bookmarked
  /// symbol in a later generation. Normally 0 or 1 hits (the id is `blake3(path, entity)`);
  /// a linear column scan today, indexed if measurement ever warrants it. Empty on pre-eid
  /// segments.
  pub fn nodes_with_external_id(&self, eid: u128) -> Vec<NodeId> {
    let (want_lo, want_hi) = (eid as u64, (eid >> 64) as u64);
    let mut hits = Vec::new();
    let mut base = 0u64;
    for (segment, cols) in self.segments.iter().zip(&self.cols) {
      let rows = segment.row_count();
      if let (Some(lo_col), Some(hi_col)) = (cols.eid_lo, cols.eid_hi) {
        for row in 0..rows {
          let matches = segment
            .column_at(lo_col)
            .and_then(|c| c.get_u64(row))
            .is_some_and(|lo| lo == want_lo)
            && segment
              .column_at(hi_col)
              .and_then(|c| c.get_u64(row))
              .is_some_and(|hi| hi == want_hi);
          if matches {
            hits.push(NodeId::new(base + row));
          }
        }
      }
      base += rows;
    }
    hits
  }

  fn heap_str(&self, seg: usize, off_col: usize, len_col: usize, row: u64) -> Option<&str> {
    let segment = &self.segments[seg];
    let off = segment.column_at(off_col)?.get_u32(row)? as usize;
    let len = segment.column_at(len_col)?.get_u32(row)? as usize;
    std::str::from_utf8(self.heaps[seg].as_bytes().get(off..off + len)?).ok()
  }

  /// Out-edges of `id` (`refsTo` / containment direction).
  pub fn out_neighbors(&self, id: NodeId) -> Vec<(NodeId, EdgeType)> {
    let u = id.raw() as u32;
    self
      .graph
      .out_targets(u)
      .iter()
      .zip(self.graph.out_edge_types(u))
      .map(|(&d, &e)| (NodeId::new(d as u64), EdgeType(e)))
      .collect()
  }

  /// In-edges of `id` (`callersOf` / container direction) — one CSC read (§9.3).
  pub fn in_neighbors(&self, id: NodeId) -> Vec<(NodeId, EdgeType)> {
    let u = id.raw() as u32;
    self
      .graph
      .in_targets(u)
      .iter()
      .zip(self.graph.in_edge_types(u))
      .map(|(&s, &e)| (NodeId::new(s as u64), EdgeType(e)))
      .collect()
  }

  /// Nodes that `id` contains/defines (`defines` / `has_method` / `has_field`).
  pub fn defines(&self, id: NodeId) -> Vec<NodeId> {
    self
      .out_neighbors(id)
      .into_iter()
      .filter(|(_, e)| is_containment(*e))
      .map(|(n, _)| n)
      .collect()
  }

  /// The container that defines `id`, if any (reverse containment).
  pub fn container_of(&self, id: NodeId) -> Option<NodeId> {
    self
      .in_neighbors(id)
      .into_iter()
      .find(|(_, e)| is_containment(*e))
      .map(|(n, _)| n)
  }

  /// Everything reachable from `id` by following out-edges transitively (masked-SpMV closure,
  /// §11.5). With today's containment-only edges this is the transitive `defines`/`has_*` set; the
  /// same kernel covers `calls`/`references` once those edges are produced.
  pub fn reachable_out(&self, id: NodeId) -> Vec<NodeId> {
    self.reachable(id, Direction::Out)
  }

  /// Everything that transitively reaches `id` via in-edges (its container chain today;
  /// transitive `callersOf` once call edges exist).
  pub fn reachable_in(&self, id: NodeId) -> Vec<NodeId> {
    self.reachable(id, Direction::In)
  }

  fn reachable(&self, id: NodeId, dir: Direction) -> Vec<NodeId> {
    reachable(&self.graph, &[id.raw() as u32], dir)
      .iter()
      .map(|u| NodeId::new(u as u64))
      .collect()
  }

  /// [`Kg::reachable_via`] with **paths and a grade floor**: each reached node carries its
  /// BFS-tree parent edge (chain to reconstruct one shortest compliant path) and traversal
  /// follows only edges at `min_confidence` or better — a positive floor excludes structural
  /// containment (confidence 0) and every resolution edge below the grade.
  pub fn reachable_via_paths(
    &self,
    id: NodeId,
    dir: Direction,
    edge_types: &[EdgeType],
    max_depth: Option<u32>,
    min_confidence: u8,
  ) -> Vec<vorpal_graph::ReachStep> {
    self.reachable_via_paths_multi(&[id], dir, edge_types, max_depth, min_confidence)
  }

  /// Multi-seed form: ONE BFS over the whole seed set, so each reached node's depth is its
  /// minimum hop distance from ANY seed — the impact-analysis semantics (seeds excluded).
  pub fn reachable_via_paths_multi(
    &self,
    seeds: &[NodeId],
    dir: Direction,
    edge_types: &[EdgeType],
    max_depth: Option<u32>,
    min_confidence: u8,
  ) -> Vec<vorpal_graph::ReachStep> {
    let raw: Vec<u32> = seeds.iter().map(|id| id.raw() as u32).collect();
    vorpal_graph::reachable_typed_paths(
      &self.graph,
      &raw,
      dir,
      edge_types,
      max_depth,
      min_confidence,
    )
  }

  /// Nodes reachable from `id` **restricted to the given edge types**, up to `max_depth` hops
  /// (`None` = unbounded), following out-edges (what `id` reaches) or in-edges (what reaches
  /// `id`). This is the relation-specific traversal: e.g. transitive callers are
  /// `reachable_via(id, In, &[EdgeType::CALLS], depth)` and can never cross a containment or
  /// import edge, unlike the unfiltered [`Kg::reachable_out`]/[`Kg::reachable_in`].
  pub fn reachable_via(
    &self,
    id: NodeId,
    dir: Direction,
    edge_types: &[EdgeType],
    max_depth: Option<u32>,
  ) -> Vec<NodeId> {
    vorpal_graph::reachable_typed(&self.graph, &[id.raw() as u32], dir, edge_types, max_depth)
      .iter()
      .map(|u| NodeId::new(u as u64))
      .collect()
  }

  /// All nodes whose display name equals `name`, ascending by id. Served by the persisted
  /// `names.idx` when the index dir carries one (two binary searches + per-hit string
  /// verification against hash collisions); the parallel scan fallback returns the identical
  /// list for older dirs.
  /// The node-segment identity stamp additive sidecars are keyed by (ANN tier,
  /// `communities.bin`, `observed.bin`): any regeneration changes it, so stale sidecars
  /// read as absent instead of answering with renumbered ids.
  pub fn node_segment_stamp(&self) -> u64 {
    *self.segment_stamp.get_or_init(|| {
      // Streaming fold over the slabs in dense-id order. For a single slab this is exactly
      // `xxh3_64(bytes)` — every stamp persisted by flat generations stays valid.
      let mut hasher = xxhash_rust::xxh3::Xxh3::new();
      for slab in self.node_segment_slabs() {
        hasher.update(slab);
      }
      hasher.digest()
    })
  }

  /// Dense-order `(file_key, row_start, rows)` table from `nodes/toc.bin` when this graph
  /// was opened from a bucketed generation (`None` for flat or in-memory graphs).
  pub fn file_starts(&self) -> Option<&[(u64, u64, u32)]> {
    self.toc_files.as_deref()
  }

  /// O(log F) lookup of `(dense_row_start, rows)` for a `FileKey` on bucketed generations
  /// without scanning nodes (`None` on flat/in-memory graphs or absent key).
  pub fn file_run_by_key(&self, file_key: u64) -> Option<(u64, u32)> {
    let files = self.toc_files.as_deref()?;
    let by_key = self.toc_files_by_key.get_or_init(|| {
      let mut sorted = files.to_vec();
      sorted.sort_unstable_by_key(|&(k, _, _)| k);
      sorted
    });
    let idx = by_key.binary_search_by_key(&file_key, |&(k, _, _)| k).ok()?;
    let (_, start, len) = by_key[idx];
    Some((start, len))
  }

  /// Every `SIMILAR_TO` pair once (`a < b`, ascending) with its confidence label — the
  /// scoped compose's prior pair set. A zero-allocation walk over the CSR slices: the
  /// `out_neighbors` convenience API allocates a Vec per node, which at kernel scale is
  /// ~9M transient allocations for a full-graph question like this one.
  /// The CSR out-slices, exposed for the defs-stable compose's successor-graph
  /// construction (zero-copy; `out_neighbors` allocates per node).
  pub fn graph_out_targets(&self, u: u32) -> &[u32] {
    self.graph.out_targets(u)
  }

  pub fn graph_out_edge_types(&self, u: u32) -> &[u16] {
    self.graph.out_edge_types(u)
  }

  pub fn similar_pairs(&self) -> Vec<(u64, u64, u8)> {
    let mut pairs = Vec::new();
    for u in 0..self.node_count() as u32 {
      for (&dst, &etype) in self
        .graph
        .out_targets(u)
        .iter()
        .zip(self.graph.out_edge_types(u))
      {
        let etype = EdgeType(etype);
        if etype.base() == EdgeType::SIMILAR_TO && u < dst {
          pairs.push((u64::from(u), u64::from(dst), etype.confidence()));
        }
      }
    }
    pairs.sort_unstable();
    pairs
  }

  pub fn nodes_named(&self, name: &str) -> Vec<NodeId> {

    if let Some((hashes, ids)) = &self.names {
      let hash = xxhash_rust::xxh3::xxh3_64(name.as_bytes());
      let lo = hashes.partition_point(|&h| h < hash);
      let hi = hashes.partition_point(|&h| h <= hash);
      // Pairs were sorted by (hash, id): ids within one hash's run are ascending.
      return ids[lo..hi]
        .iter()
        .map(|&i| NodeId::new(i))
        .filter(|&id| self.node(id).is_some_and(|view| view.name == name))
        .collect();
    }
    use rayon::prelude::*;
    // Parallel scan over the node rows; the indexed collect keeps ascending-id order, so the
    // result is identical to the serial scan.
    (0..self.node_count() as u64)
      .into_par_iter()
      .map(NodeId::new)
      .filter(|&id| self.node(id).is_some_and(|view| view.name == name))
      .collect()
  }

  /// Direct callers of any node named `name` (incoming `calls` edges).
  pub fn callers_of(&self, name: &str) -> Vec<NodeId> {
    self.incoming_named(name, EdgeType::CALLS)
  }

  /// Direct referrers of any node named `name` (incoming `references` edges).
  pub fn references_to(&self, name: &str) -> Vec<NodeId> {
    self.incoming_named(name, EdgeType::REFERENCES)
  }

  /// Files that import any node named `name` (incoming `imports` edges).
  pub fn importers_of(&self, name: &str) -> Vec<NodeId> {
    self.incoming_named(name, EdgeType::IMPORTS)
  }

  /// Types implementing/extending a trait, interface, or base type (incoming `implements`).
  pub fn implementors_of(&self, name: &str) -> Vec<NodeId> {
    self.incoming_named(name, EdgeType::IMPLEMENTS)
  }

  /// Definitions using a type — fields, params, returns, annotations (incoming `of_type`).
  pub fn users_of_type(&self, name: &str) -> Vec<NodeId> {
    self.incoming_named(name, EdgeType::OF_TYPE)
  }

  /// Nodes matching `selector`, ascending by id. `id` short-circuits (validated in range);
  /// `name` uses the persisted name index; `path_suffix` and `kind` filter either way. A
  /// selector with no fields matches nothing (never "everything" by accident).
  pub fn select(&self, selector: &SymbolSelector<'_>) -> Vec<NodeId> {
    if let Some(id) = selector.id {
      return match self.node(NodeId::new(id)) {
        Some(view)
          if selector.name.is_none_or(|n| view.name == n)
            && selector.kind.is_none_or(|k| view.kind == k)
            && selector.path_suffix.is_none_or(|p| view.path.ends_with(p))
            && selector.external_id.is_none_or(|e| view.external_id == Some(e)) =>
        {
          vec![NodeId::new(id)]
        }
        _ => Vec::new(),
      };
    }
    // The durable bookmark form: resolve by external id, refined by any other facets.
    if let Some(eid) = selector.external_id {
      return self
        .nodes_with_external_id(eid)
        .into_iter()
        .filter(|&id| {
          self.node(id).is_some_and(|view| {
            selector.name.is_none_or(|n| view.name == n)
              && selector.kind.is_none_or(|k| view.kind == k)
              && selector.path_suffix.is_none_or(|p| view.path.ends_with(p))
          })
        })
        .collect();
    }
    let Some(name) = selector.name else {
      return Vec::new();
    };
    self
      .nodes_named(name)
      .into_iter()
      .filter(|&id| {
        self.node(id).is_some_and(|view| {
          selector.kind.is_none_or(|k| view.kind == k)
            && selector.path_suffix.is_none_or(|p| view.path.ends_with(p))
        })
      })
      .collect()
  }

  /// In-neighbors of `id` over one edge type, ascending, deduplicated — the id-precise form
  /// of the `callers`/`references`/… verbs (name-based forms union this over namesakes).
  /// [`Kg::incoming_of`] carrying each in-edge's packed resolution confidence — what query
  /// surfaces render as evidence labels (IMPROVEMENTS §5: confidence queryable per edge).
  pub fn incoming_with_confidence(&self, id: NodeId, edge: EdgeType) -> Vec<(NodeId, u8)> {
    let mut found: Vec<(NodeId, u8)> = self
      .in_neighbors(id)
      .into_iter()
      .filter(|&(_, kind)| kind.base() == edge.base())
      .map(|(from, kind)| (from, kind.confidence()))
      .collect();
    found.sort_unstable_by_key(|&(n, _)| n.raw());
    found.dedup();
    found
  }

  /// [`Kg::incoming_with_confidence`] over out-edges — the id-precise form of `callees`
  /// (what `id` calls), each out-edge carrying its packed resolution confidence.
  pub fn outgoing_with_confidence(&self, id: NodeId, edge: EdgeType) -> Vec<(NodeId, u8)> {
    let mut found: Vec<(NodeId, u8)> = self
      .out_neighbors(id)
      .into_iter()
      .filter(|&(_, kind)| kind.base() == edge.base())
      .map(|(to, kind)| (to, kind.confidence()))
      .collect();
    found.sort_unstable_by_key(|&(n, _)| n.raw());
    found.dedup();
    found
  }

  pub fn incoming_of(&self, id: NodeId, edge: EdgeType) -> Vec<NodeId> {
    let mut found: Vec<NodeId> = self
      .in_neighbors(id)
      .into_iter()
      .filter(|&(_, kind)| kind.base() == edge.base())
      .map(|(from, _)| from)
      .collect();
    found.sort_unstable_by_key(|n| n.raw());
    found.dedup();
    found
  }

  fn incoming_named(&self, name: &str, edge: EdgeType) -> Vec<NodeId> {
    let mut found = Vec::new();
    for target in self.nodes_named(name) {
      for (from, kind) in self.in_neighbors(target) {
        if kind.base() == edge.base() && !found.contains(&from) {
          found.push(from);
        }
      }
    }
    found
  }

  /// Persist the graph to `dir`: the node `.vseg` segment, the string heap, and the edge list.
  /// Sealed segments are immutable, so this is a plain write (§9.7).
  pub fn save(&self, dir: &Path) -> io::Result<()> {
    self.save_with(dir, &SegmentLayout::Flat)
  }

  /// Persist under an explicit node-store layout (P4.2). `Flat` is the v1 monolith
  /// (`nodes.vseg` + `strings.heap`, byte-identical to the historical writer);
  /// `Bucketed` writes `nodes/<k>.vseg` + `nodes/<k>.heap` + `nodes/toc.bin`, hard-linking
  /// every bucket whose bytes match the prior generation's TOC digests.
  pub fn save_with(&self, dir: &Path, layout: &SegmentLayout) -> io::Result<()> {
    self.save_with_id_map(dir, layout, None)
  }

  /// [`Kg::save_with`] reusing an already-built [`NodeIdMap`] (and its lazily filled
  /// `dense_table`), avoiding a second O(nodes) bounds scan and a duplicate dense lookup
  /// table (~142 MB at kernel scale) when the caller also saves evidence/sigs against the
  /// same map.
  pub fn save_with_id_map(
    &self,
    dir: &Path,
    layout: &SegmentLayout,
    provided_id_map: Option<&NodeIdMap>,
  ) -> io::Result<()> {
    crate::phase_stamp("kg save: start");
    fs::create_dir_all(dir)?;
    // Every artifact lands via tmp + rename: a rebuild must never truncate a file a live
    // reader — this process's daemon, or another process — still has mapped (truncating a
    // mapped file makes later reads fault). Rename swaps the directory entry; the old inode
    // survives until its last map goes away.
    match layout {
      SegmentLayout::Flat => {
        let (nodes_result, names_result, graph_result) = std::thread::scope(|scope| {
          let nodes_task = scope.spawn(|| self.save_nodes_flat(dir));
          let names_task = scope.spawn(|| self.write_names_index(dir));
          // Both CSR directions persist as one aligned section file the load path maps
          // zero-copy — the edge-list form forced every open to re-run compaction (~64 ms
          // at kernel scale). Flat lane: graph.bin is the TRUTH and joins the identity.
          let graph_result = write_via_tmp(dir, "graph.bin", |out| self.graph.write_to(out));
          (
            nodes_task.join().expect("nodes/heap saver panicked"),
            names_task.join().expect("names saver panicked"),
            graph_result,
          )
        });
        nodes_result?;
        names_result?;
        graph_result?;
      }
      SegmentLayout::Bucketed {
        tree_root,
        prior,
        live_files,
      } => {
        // Bucket boundaries + id_map once: reuse the caller's map when supplied so we
        // never build two copies of the dense table (~142 MB at kernel scale).
        let owned_map: Option<NodeIdMap>;
        let (bounds, id_map): (BucketBounds, &NodeIdMap) = if let Some(map) = provided_id_map {
          if self.segments.len() != 1 {
            return Err(io::Error::other(
              "bucketed save of an already-bucketed graph without a re-seal is unsupported",
            ));
          }
          if map.bases().len() < 2 {
            return Err(io::Error::other("bucketed save requires node bases"));
          }
          owned_map = None;
          let bounds = BucketBounds {
            buckets: (map.bases().len() - 1) as u32,
            row_starts: map.bases().to_vec(),
            files: map.files().to_vec(),
          };
          (bounds, map)
        } else {
          let bounds = self.bucket_bounds(tree_root, *live_files)?;
          owned_map = Some(NodeIdMap::from_parts(
            bounds.row_starts.clone(),
            bounds.files.clone(),
          ));
          (bounds, owned_map.as_ref().expect("just set"))
        };
        // Stage the three rayon-parallel families sequentially so each gets the full pool
        // without oversubscription AND their peak transient buffers (node waves, edge
        // waves, names.idx sort arrays) never stack in RAM simultaneously.
        let node_fold = self.save_nodes_bucketed(dir, &bounds, prior.as_deref())?;
        crate::edgestore::save(dir, &self.graph, id_map, prior.as_deref())?;
        drop(owned_map);
        // names.idx under the bucketed format is a WARM DERIVED artifact: written
        // eagerly for query UX, excluded from the generation's identity (its ids move
        // with every id shift, and queries fall back to the scan when it is absent).
        // Derived CSR/CSC cache (`graph.bin` + `graph.stamp`): best-effort — never
        // load-bearing (the loader rebuilds from slabs on any mismatch), never identity.
        // The two write different files from immutable state, and the cache streams
        // through a fixed buffer, so they run side by side without stacking transients.
        std::thread::scope(|scope| {
          let cache = scope.spawn(|| {
            if let Some(stamp) = crate::edgestore::expected_stamp(dir, node_fold) {
              let _ = crate::edgestore::write_cache(dir, &self.graph, stamp);
            }
          });
          let names = self.write_names_index(dir);
          cache.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
          names
        })?;
      }
    }
    crate::phase_stamp("kg save: done");
    Ok(())
  }

  /// The flat (v1) node store: one segment file + one heap file — byte-identical to the
  /// historical writer for single-slab graphs, which is every graph a build seals.
  fn save_nodes_flat(&self, dir: &Path) -> io::Result<()> {
    use std::io::Write;
    if self.segments.len() != 1 {
      // A bucketed-loaded graph re-persisting flat (format downgrade). No production path
      // does this today — a daemon re-seals before persisting — so the honest answer is a
      // loud error, not a silently synthesized monolith nothing certifies.
      return Err(io::Error::other(
        "flat save of a bucketed-loaded graph is unsupported; re-seal before persisting",
      ));
    }
    write_via_tmp(dir, "nodes.vseg", |out| out.write_all(self.segments[0].bytes()))?;
    let heap_final = dir.join("strings.heap");
    let copy_heap = || write_via_tmp(dir, "strings.heap", |out| self.heaps[0].copy_to(out));
    match (&self.heap_origin, &self.heaps[0]) {
      (
        HeapOrigin::Streamed {
          staged_path,
          published,
        },
        HeapSlab::Disk { file, .. },
      ) => {
        use std::sync::atomic::Ordering;
        let heap_tmp = dir.join("strings.heap.tmp");
        #[cfg(unix)]
        let can_rename = {
          use std::os::unix::fs::MetadataExt;
          let _ = staged_path;
          !published.load(Ordering::Acquire)
            && FileIdentity::of_file(file).is_some_and(|id| {
              fs::symlink_metadata(&heap_tmp).ok().is_some_and(|m| {
                m.file_type().is_file() && m.nlink() == 1 && FileIdentity::from_metadata(&m) == id
              })
            })
        };
        #[cfg(not(unix))]
        let can_rename = {
          let _ = file;
          !published.load(Ordering::Acquire)
            && fs::symlink_metadata(&heap_tmp)
              .ok()
              .is_some_and(|m| m.file_type().is_file())
            && fs::canonicalize(staged_path)
              .ok()
              .is_some_and(|s| fs::canonicalize(&heap_tmp).ok().is_some_and(|t| s == t))
        };
        if can_rename && !published.swap(true, Ordering::AcqRel) {
          match replace_file(&heap_tmp, &heap_final) {
            Ok(()) => {
              reclaim_dead_writer_temps(dir, "strings.heap", std::process::id());
              Ok(())
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => copy_heap(),
            Err(err) => {
              published.store(false, Ordering::Release);
              Err(err)
            }
          }
        } else {
          copy_heap()
        }
      }
      #[cfg(unix)]
      (HeapOrigin::Loaded { identity, .. }, _) => {
        if identity.is_some_and(|id| FileIdentity::of_path(&heap_final) == Some(id)) {
          reclaim_dead_writer_temps(dir, "strings.heap", std::process::id());
          Ok(())
        } else {
          copy_heap()
        }
      }
      #[cfg(not(unix))]
      (HeapOrigin::Loaded { .. }, _) => copy_heap(),
      _ => copy_heap(),
    }?;
    // One truth per directory: a format downgrade must retire the bucketed layout, or the
    // sniff (bucketed first) would resurrect stale nodes.
    if dir.join(NODES_DIR).is_dir() {
      let _ = fs::remove_dir_all(dir.join(NODES_DIR));
    }
    Ok(())
  }

  /// The bucketed (P4.2) node store: per-bucket segment + heap slabs and a TOC, bucket
  /// membership by the shared identity law. Slab bytes are id-free and heap offsets are
  /// bucket-LOCAL, so an unchanged bucket's bytes are position-independent — the carry
  /// hard-links any bucket whose freshly built bytes match the prior TOC's digests
  /// (exactness by comparison: a cross-file `scc_size` change honestly rewrites the
  /// buckets it reached, and nothing else is assumed).
  /// Returns the fold over the slab bytes in bucket order — the node-store stamp a LOADED
  /// bucketed generation reports, which the graph cache is stamped against.
  fn save_nodes_bucketed(
    &self,
    dir: &Path,
    bounds: &BucketBounds,
    prior: Option<&Path>,
  ) -> io::Result<u64> {
    use rayon::prelude::*;
    use std::io::Write;
    let buckets = bounds.buckets;
    let nodes_dir = dir.join(NODES_DIR);
    fs::create_dir_all(&nodes_dir)?;
    let prior_toc = prior.and_then(|p| NodesToc::load(&p.join(NODES_DIR).join(NODES_TOC_FILE)));
    let prior_ok = prior_toc
      .as_ref()
      .is_some_and(|toc| toc.rows.len() as u32 == buckets);

    // Build and land bucket slabs in bounded parallel waves (one bucket per pool thread) so
    // we never materialize every encoded `.vseg` buffer in RAM simultaneously, while
    // retaining only the tiny per-bucket TOC metadata across waves.
    struct BuiltBucketMeta {
      rows: u32,
      vseg_len: u64,
      vseg_digest: u64,
      heap_len: usize,
      heap_digest: u64,
    }
    let slab_wave = (rayon::current_num_threads() / 2).clamp(1, (buckets as usize).max(1));
    let total_buckets = buckets as usize;
    let mut metas: Vec<BuiltBucketMeta> = Vec::with_capacity(total_buckets);
    for wave_start in (0..total_buckets).step_by(slab_wave) {
      let wave_end = (wave_start + slab_wave).min(total_buckets);
      let wave: io::Result<Vec<BuiltBucketMeta>> = (wave_start..wave_end)
        .into_par_iter()
        .map(|k| -> io::Result<BuiltBucketMeta> {
          let bucket = self.build_bucket_slab(bounds, k)?;
          let vseg_len = bucket.vseg.len() as u64;
          let vseg_name = format!("{k:04}.vseg");
          let heap_name = format!("{k:04}.heap");
          let carried = prior_ok
            && prior_toc.as_ref().is_some_and(|toc| {
              let row = &toc.rows[k];
              row.rows == bucket.rows
                && row.vseg_len == vseg_len
                && row.vseg_digest == bucket.vseg_digest
                && row.heap_len == bucket.heap_len as u64
                && row.heap_digest == bucket.heap_digest
            });
          let mut landed = false;
          if carried {
            let prior_dir = prior.map(|p| p.join(NODES_DIR));
            let linked = prior_dir.as_ref().is_some_and(|pd| {
              let mut ok = true;
              for name in [&vseg_name, &heap_name] {
                let (from, to) = (pd.join(name), nodes_dir.join(name));
                if from == to {
                  continue; // legacy same-directory publish: already in place
                }
                let _ = fs::remove_file(&to);
                if fs::hard_link(&from, &to).is_err() {
                  ok = false;
                  break;
                }
              }
              ok
            });
            if linked {
              landed = true;
            }
            // Link refused (cross-device, permissions): fall through to the write — same
            // bytes, full cost.
          }
          if !landed {
            write_via_tmp(&nodes_dir, &vseg_name, |out| out.write_all(&bucket.vseg))?;
            write_via_tmp(&nodes_dir, &heap_name, |out| {
              if let Some(bytes) = &bucket.heap_bytes {
                out.write_all(bytes)
              } else {
                let (start, end) = bucket.heap_range;
                out.write_all(&self.heaps[0].as_bytes()[start..end])
              }
            })?;
          }
          Ok(BuiltBucketMeta {
            rows: bucket.rows,
            vseg_len,
            vseg_digest: bucket.vseg_digest,
            heap_len: bucket.heap_len,
            heap_digest: bucket.heap_digest,
          })
        })
        .collect();
      metas.extend(wave?);
    }
    // TOC last — the publish's commit record for this artifact family.
    write_via_tmp(&nodes_dir, NODES_TOC_FILE, |out| {
      out.write_all(NODES_TOC_MAGIC)?;
      out.write_all(&NODES_VERSION.to_le_bytes())?;
      out.write_all(&buckets.to_le_bytes())?;
      out.write_all(&(self.total_rows).to_le_bytes())?;
      for bucket in &metas {
        out.write_all(&bucket.rows.to_le_bytes())?;
        out.write_all(&bucket.vseg_len.to_le_bytes())?;
        out.write_all(&bucket.vseg_digest.to_le_bytes())?;
        out.write_all(&(bucket.heap_len as u64).to_le_bytes())?;
        out.write_all(&bucket.heap_digest.to_le_bytes())?;
      }
      // The file table (TOC v2): the dense-id anchor for every (file_key, ordinal)-coded
      // family. Dense order; keys are collision-gated at build.
      out.write_all(&(bounds.files.len() as u64).to_le_bytes())?;
      for &(key, start, rows_in_file) in &bounds.files {
        out.write_all(&key.to_le_bytes())?;
        out.write_all(&start.to_le_bytes())?;
        out.write_all(&rows_in_file.to_le_bytes())?;
      }
      Ok(())
    })?;
    // One truth per directory: retire the flat pair (upgrade in a legacy same-dir publish)
    // and any bucket files beyond this publish's count.
    let _ = fs::remove_file(dir.join("nodes.vseg"));
    let _ = fs::remove_file(dir.join("strings.heap"));
    if let Ok(dirents) = fs::read_dir(&nodes_dir) {
      for entry in dirents.flatten() {
        if let Ok(name) = entry.file_name().into_string() {
          let stale = name
            .strip_suffix(".vseg")
            .or_else(|| name.strip_suffix(".heap"))
            .and_then(|k| k.parse::<u32>().ok())
            .is_some_and(|k| k >= buckets);
          if stale || name.ends_with(".tmp") {
            let _ = fs::remove_file(entry.path());
          }
        }
      }
    }
    Ok(fold_vseg_digests(metas.iter().map(|bucket| bucket.vseg_digest)))
  }

  /// The dense-id ⇄ `(file_key, ordinal)` map this graph persists under `layout` — what
  /// the evidence and edge savers convert endpoints against. `None` for the flat layout.
  pub fn node_id_map(&self, layout: &SegmentLayout) -> io::Result<Option<NodeIdMap>> {
    match layout {
      SegmentLayout::Flat => Ok(None),
      SegmentLayout::Bucketed {
        tree_root,
        live_files,
        ..
      } => {
        let bounds = self.bucket_bounds(tree_root, *live_files)?;
        Ok(Some(NodeIdMap::from_parts(bounds.row_starts, bounds.files)))
      }
    }
  }

  /// Per-bucket row/heap boundaries of this sealed single-slab graph, derived from the
  /// columns themselves: File nodes open blocks (layout order — file node first), blocks
  /// must arrive bucket-major (the v2 canonical order), and a bucket's heap slab spans
  /// from its smallest referenced offset to the next bucket's. Offsets under zero-length
  /// strings are ignored (and canonicalized to 0 at slab build).
  fn bucket_bounds(&self, tree_root: &str, live_files: usize) -> io::Result<BucketBounds> {
    if self.segments.len() != 1 {
      return Err(io::Error::other(
        "bucketed save of an already-bucketed graph without a re-seal is unsupported",
      ));
    }
    let segment = &self.segments[0];
    let cols = &self.cols[0];
    let rows = segment.row_count();
    let kind = segment
      .column_at(cols.kind)
      .and_then(|c| c.as_slice::<u8>().map(<[u8]>::to_vec))
      .ok_or_else(|| io::Error::other("kind column unavailable for bucket bounds"))?;
    let file_tag = SymbolKind::File.tag();
    let mut file_rows: Vec<u64> = Vec::new();
    for (row, &tag) in kind.iter().enumerate() {
      if tag == file_tag {
        file_rows.push(row as u64);
      }
    }
    let buckets = crate::identity::bucket_count_for(live_files);
    let mut row_starts: Vec<u64> = vec![u64::MAX; buckets as usize + 1];
    let mut files: Vec<(u64, u64, u32)> = Vec::with_capacity(file_rows.len());
    let path_off_col = segment
      .column_at(cols.path_off)
      .ok_or_else(|| io::Error::other("path_off column unavailable for bucket bounds"))?;
    let path_len_col = segment
      .column_at(cols.path_len)
      .ok_or_else(|| io::Error::other("path_len column unavailable for bucket bounds"))?;
    let mut path_buf: Vec<u8> = Vec::new();
    let resident_heap = self.heaps[0].resident_bytes();
    let mut last_bucket: i64 = -1;
    for (i, &file_row) in file_rows.iter().enumerate() {
      let off = path_off_col
        .get_u32(file_row)
        .ok_or_else(|| io::Error::other("File node without a path"))? as usize;
      let len = path_len_col
        .get_u32(file_row)
        .ok_or_else(|| io::Error::other("File node without a path"))? as usize;
      let path: &str = if let Some(heap) = resident_heap {
        let slice = heap
          .get(off..off + len)
          .ok_or_else(|| io::Error::other("File node without a path"))?;
        std::str::from_utf8(slice).map_err(|_| io::Error::other("File node without a path"))?
      } else {
        self.heaps[0]
          .read_range_into(off, off + len, &mut path_buf)
          .map_err(|_| io::Error::other("File node without a path"))?;
        std::str::from_utf8(&path_buf).map_err(|_| io::Error::other("File node without a path"))?
      };
      let rel = crate::identity::tree_relative(path, tree_root);
      let bucket = crate::identity::bucket_of(rel, buckets);
      if i64::from(bucket) < last_bucket {
        return Err(io::Error::other(
          "graph is not sealed in bucket-major canonical order — bucketed save refused",
        ));
      }
      if i64::from(bucket) > last_bucket {
        for start in &mut row_starts[(last_bucket + 1) as usize..=bucket as usize] {
          *start = file_row;
        }
        last_bucket = i64::from(bucket);
      }
      let end = file_rows.get(i + 1).copied().unwrap_or(rows);
      files.push((
        crate::identity::FileKey::of(rel).0,
        file_row,
        (end - file_row) as u32,
      ));
    }
    for start in &mut row_starts[(last_bucket + 1) as usize..=buckets as usize] {
      *start = rows;
    }
    Ok(BucketBounds {
      buckets,
      row_starts,
      files,
    })
  }

  /// Build one bucket's slab: sliced columns with heap offsets rebased to bucket-local
  /// (zero-length strings canonicalize to offset 0), a fresh segment with no id base in
  /// its bytes, and the heap range + digests for the TOC.
  fn build_bucket_slab(&self, bounds: &BucketBounds, k: usize) -> io::Result<BuiltBucket> {
    let segment = &self.segments[0];
    let cols = &self.cols[0];
    let (start, end) = (bounds.row_starts[k] as usize, bounds.row_starts[k + 1] as usize);
    let rows = end - start;

    // Columns borrow straight from the sealed segment; only the three heap-offset columns,
    // which rebase below, are copied.
    let slice_u8 = |col: usize| -> io::Result<&[u8]> {
      let view = segment
        .column_at(col)
        .ok_or_else(|| io::Error::other("column vanished mid-save"))?;
      let all = view
        .as_slice::<u8>()
        .ok_or_else(|| io::Error::other("column not sliceable"))?;
      Ok(&all[start..end])
    };
    let slice_u32 = |col: usize| -> io::Result<&[u32]> {
      let view = segment
        .column_at(col)
        .ok_or_else(|| io::Error::other("column vanished mid-save"))?;
      let all = view
        .as_slice::<u32>()
        .ok_or_else(|| io::Error::other("column not sliceable"))?;
      Ok(&all[start..end])
    };
    let slice_u64 = |col: usize| -> io::Result<&[u64]> {
      let view = segment
        .column_at(col)
        .ok_or_else(|| io::Error::other("column vanished mid-save"))?;
      let all = view
        .as_slice::<u64>()
        .ok_or_else(|| io::Error::other("column not sliceable"))?;
      Ok(&all[start..end])
    };
    let col_or = |col: Option<usize>, what: &str| -> io::Result<usize> {
      col.ok_or_else(|| io::Error::other(format!("sealed segment missing {what}")))
    };

    let kind = slice_u8(cols.kind)?;
    let mut name_off = slice_u32(cols.name_off)?.to_vec();
    let name_len = slice_u32(cols.name_len)?;
    let mut path_off = slice_u32(cols.path_off)?.to_vec();
    let path_len = slice_u32(cols.path_len)?;
    let mut sig_off = slice_u32(cols.sig_off)?.to_vec();
    let sig_len = slice_u32(cols.sig_len)?;
    let content_hash = slice_u64(cols.content_hash)?;
    let eid_lo = slice_u64(col_or(cols.eid_lo, "eid_lo")?)?;
    let eid_hi = slice_u64(col_or(cols.eid_hi, "eid_hi")?)?;
    let flags = slice_u8(cols.flags)?;
    let span_start = slice_u32(col_or(cols.span_start, "span_start")?)?;
    let span_end = slice_u32(col_or(cols.span_end, "span_end")?)?;
    let scc_size = slice_u32(col_or(cols.scc_size, "scc_size")?)?;

    // The bucket's heap slab: smallest referenced offset .. next bucket's smallest (heap
    // bytes are gathered in block order, so referenced offsets are bucket-contiguous;
    // unreferenced residue between blocks rides with whichever slab precedes it — offsets
    // stay consistent either way).
    let heap_total = self.heaps[0].len();
    let mut heap_start = heap_total;
    for i in 0..rows {
      for (off, len) in [
        (name_off[i], name_len[i]),
        (path_off[i], path_len[i]),
        (sig_off[i], sig_len[i]),
      ] {
        if len > 0 {
          heap_start = heap_start.min(off as usize);
        }
      }
    }
    if rows == 0 {
      heap_start = 0;
    }
    // End = the next non-empty bucket's start; computed by the caller pass below would
    // need cross-bucket state, so derive it the same way: max referenced end.
    let mut heap_end = heap_start;
    for i in 0..rows {
      for (off, len) in [
        (name_off[i], name_len[i]),
        (path_off[i], path_len[i]),
        (sig_off[i], sig_len[i]),
      ] {
        if len > 0 {
          heap_end = heap_end.max(off as usize + len as usize);
        }
      }
    }
    let base = heap_start as u32;
    for i in 0..rows {
      name_off[i] = if name_len[i] > 0 { name_off[i] - base } else { 0 };
      path_off[i] = if path_len[i] > 0 { path_off[i] - base } else { 0 };
      sig_off[i] = if sig_len[i] > 0 { sig_off[i] - base } else { 0 };
    }

    let mut builder = SegmentBuilder::new(0);
    let build_err = |_| io::Error::other("bucket slab build failed");
    builder.add_u8("kind", kind).map_err(build_err)?;
    builder.add_u32("name_off", &name_off).map_err(build_err)?;
    builder.add_u32("name_len", name_len).map_err(build_err)?;
    builder.add_u32("path_off", &path_off).map_err(build_err)?;
    builder.add_u32("path_len", path_len).map_err(build_err)?;
    builder.add_u32("sig_off", &sig_off).map_err(build_err)?;
    builder.add_u32("sig_len", sig_len).map_err(build_err)?;
    builder.add_u64("content_hash", content_hash).map_err(build_err)?;
    builder.add_u64("eid_lo", eid_lo).map_err(build_err)?;
    builder.add_u64("eid_hi", eid_hi).map_err(build_err)?;
    builder.add_u8("flags", flags).map_err(build_err)?;
    builder.add_u32("span_start", span_start).map_err(build_err)?;
    builder.add_u32("span_end", span_end).map_err(build_err)?;
    builder.add_u32("scc_size", scc_size).map_err(build_err)?;
    let vseg = builder.build().map_err(build_err)?;
    let vseg_digest = xxhash_rust::xxh3::xxh3_64(&vseg);
    let (heap_digest, heap_bytes) = if let Some(heap) = self.heaps[0].resident_bytes() {
      (xxhash_rust::xxh3::xxh3_64(&heap[heap_start..heap_end]), None)
    } else {
      let mut buf = Vec::new();
      self.heaps[0].read_range_into(heap_start, heap_end, &mut buf)?;
      let digest = xxhash_rust::xxh3::xxh3_64(&buf);
      (digest, Some(buf))
    };
    Ok(BuiltBucket {
      rows: rows as u32,
      vseg,
      vseg_digest,
      heap_range: (heap_start, heap_end),
      heap_bytes,
      heap_len: heap_end - heap_start,
      heap_digest,
    })
  }

  /// Persist the name index sidecar (`names.idx`): `(xxh3(name), id)` pairs sorted by
  /// `(hash, id)` — exact-name lookup becomes two binary searches over a mapped column
  /// instead of a full node scan. Bytes are a pure function of the node table (sorted,
  /// fixed-width): bit-identical across rebuilds. Also used to backfill dirs written before
  /// the sidecar existed.
  /// Install a prebuilt in-memory name index (sorted `(xxh3(name), id)` pairs split into
  /// columns) — the canonical seal computes it in parallel with the segment build instead
  /// of paying a post-assembly scan.
  pub(crate) fn set_names_index(&mut self, hashes: Vec<u64>, ids: Vec<u64>) {
    debug_assert_eq!(hashes.len(), ids.len());
    self.names = Some((
      vorpal_mem::PodColumn::from_vec(hashes),
      vorpal_mem::PodColumn::from_vec(ids),
    ));
  }

  /// Build the name→id index **in memory** — for a daemon serving a freshly sealed graph
  /// that never touched disk. Same pairs, same `(hash, id)` order as the persisted
  /// `names.idx`, so lookups behave identically to a loaded generation; without it every
  /// name lookup on a live graph pays the full parallel scan (~20ms at kernel scale, on
  /// EVERY named query).
  pub fn build_names_index(&mut self) {
    use rayon::prelude::*;
    crate::phase_stamp("names index: start");
    let mut pairs: Vec<(u64, u64)> = (0..self.node_count() as u64)
      .into_par_iter()
      .filter_map(|i| {
        self
          .node_name(NodeId::new(i))
          .map(|name| (xxhash_rust::xxh3::xxh3_64(name.as_bytes()), i))
      })
      .collect();
    pairs.par_sort_unstable();
    let hashes: Vec<u64> = pairs.iter().map(|&(h, _)| h).collect();
    let ids: Vec<u64> = pairs.iter().map(|&(_, i)| i).collect();
    self.names = Some((
      vorpal_mem::PodColumn::from_vec(hashes),
      vorpal_mem::PodColumn::from_vec(ids),
    ));
    crate::phase_stamp("names index: done");
  }

  pub fn write_names_index(&self, dir: &Path) -> io::Result<()> {
    use rayon::prelude::*;
    // Unmapped single-slab disk heap: scan `name_off`/`name_len` directly in bounded
    // positional `pread` windows per parallel chunk so `names.idx` never maps the 935 MB
    // streamed heap into RSS.
    if self.segments.len() == 1
      && let HeapSlab::Disk { file, len, mapped, .. } = &self.heaps[0]
      && mapped.get().is_none()
      && let Some(name_off) = self.segments[0]
        .column_at(self.cols[0].name_off)
        .and_then(|c| c.as_slice::<u32>())
      && let Some(name_len) = self.segments[0]
        .column_at(self.cols[0].name_len)
        .and_then(|c| c.as_slice::<u32>())
    {
      let total = self.node_count();
      let heap_len = *len;
      let threads = rayon::current_num_threads().max(1);
      let chunk_rows = (total / (threads * 4)).max(4096);
      let window_bytes = (heap_len / (threads * 16)).clamp(256 << 10, 4 << 20);
      let chunks: io::Result<Vec<Vec<(u64, u64)>>> = (0..total)
        .step_by(chunk_rows)
        .collect::<Vec<usize>>()
        .into_par_iter()
        .map(|start| -> io::Result<Vec<(u64, u64)>> {
          let end = (start + chunk_rows).min(total);
          let mut out = Vec::with_capacity(end - start);
          let mut win_buf = Vec::new();
          let mut fallback_buf = Vec::new();
          let mut cursor = start;
          while cursor < end {
            let mut win_start = usize::MAX;
            let mut win_end = 0usize;
            let mut sub_end = cursor;
            while sub_end < end {
              let l = name_len[sub_end] as usize;
              if l > 0 {
                let s = name_off[sub_end] as usize;
                let e = s.saturating_add(l);
                if e <= heap_len {
                  let ns = win_start.min(s);
                  let ne = win_end.max(e);
                  if ne - ns > window_bytes {
                    if sub_end == cursor {
                      sub_end += 1;
                    }
                    break;
                  }
                  win_start = ns;
                  win_end = ne;
                }
              }
              sub_end += 1;
            }
            let has_win = win_start < win_end;
            if has_win {
              win_buf.resize(win_end - win_start, 0);
              crate::writer::read_exact_at(file, &mut win_buf, win_start as u64)?;
            }
            for row in cursor..sub_end {
              let s = name_off[row] as usize;
              let l = name_len[row] as usize;
              let Some(e) = s.checked_add(l) else {
                continue;
              };
              if e > heap_len {
                continue;
              }
              let bytes: &[u8] = if l == 0 {
                &[]
              } else if has_win && s >= win_start && e <= win_end {
                let lo = s - win_start;
                &win_buf[lo..lo + l]
              } else {
                fallback_buf.resize(l, 0);
                crate::writer::read_exact_at(file, &mut fallback_buf, s as u64)?;
                &fallback_buf
              };
              if let Ok(name) = std::str::from_utf8(bytes) {
                out.push((xxhash_rust::xxh3::xxh3_64(name.as_bytes()), row as u64));
              }
            }
            cursor = sub_end;
          }
          Ok(out)
        })
        .collect();
      let chunks = chunks?;
      let total_pairs: usize = chunks.iter().map(Vec::len).sum();
      let mut pairs = Vec::with_capacity(total_pairs);
      for chunk in chunks {
        pairs.extend(chunk);
      }
      pairs.par_sort_unstable();
      return write_names_index_pairs(dir, &pairs);
    }
    // Name-only extraction in parallel: `node_name` reads one heap string, where the full
    // `NodeView` materialized three per row — and the scan itself fans out (rayon's ordered
    // collect keeps row order, so the sorted result is unchanged).
    let mut pairs: Vec<(u64, u64)> = (0..self.node_count() as u64)
      .into_par_iter()
      .filter_map(|i| {
        self
          .node_name(NodeId::new(i))
          .map(|name| (xxhash_rust::xxh3::xxh3_64(name.as_bytes()), i))
      })
      .collect();
    pairs.par_sort_unstable();
    write_names_index_pairs(dir, &pairs)
  }

  /// The loaded name index's raw `(hash, id)` columns — the defs-changed surgery's
  /// translation base (names of unchanged files carry; only ids shift).
  pub(crate) fn names_pairs(&self) -> Option<(&[u64], &[u64])> {
    self.names.as_ref().map(|(hashes, ids)| (&hashes[..], &ids[..]))
  }
}

/// Persist a `names.idx` from ALREADY-SORTED `(hash, id)` pairs — the byte format
/// [`Kg::write_names_index`] writes, exposed so the defs-changed surgery can emit the
/// successor index by translation instead of a full node scan.
pub(crate) fn write_names_index_pairs(dir: &Path, pairs: &[(u64, u64)]) -> io::Result<()> {
  use std::io::Write;
  {
    write_via_tmp(dir, "names.idx", |out| {
      out.write_all(&NAMES_MAGIC.to_le_bytes())?;
      out.write_all(&(pairs.len() as u32).to_le_bytes())?;
      // Stream hashes then ids through a single 1 MiB staging buffer instead of
      // materializing full parallel `Vec<u64>` copies (~142 MiB saved at kernel scale).
      const STAGE_LEN: usize = 131_072; // 1 MiB of u64s
      let mut stage: Vec<u64> = Vec::with_capacity(STAGE_LEN.min(pairs.len()));
      for chunk in pairs.chunks(STAGE_LEN) {
        stage.clear();
        stage.extend(chunk.iter().map(|&(h, _)| h.to_le()));
        out.write_all(bytemuck::cast_slice(&stage))?;
      }
      for chunk in pairs.chunks(STAGE_LEN) {
        stage.clear();
        stage.extend(chunk.iter().map(|&(_, i)| i.to_le()));
        out.write_all(bytemuck::cast_slice(&stage))?;
      }
      Ok(())
    })
  }
}

/// Re-open the interrupted `impl Kg` (the names writer above closed it to host the free
/// function; everything below is still Kg surface).
impl Kg {

  /// The complete raw column set + heap bytes of a SINGLE-SEGMENT graph — the scratch
  /// single-file seal the defs-changed surgery splices verbatim into the successor
  /// bucket (heap bytes are file-contiguous by the writer's gather order, so a byte
  /// splice IS the scratch build's layout).
  pub(crate) fn raw_node_rows(&self) -> io::Result<RawNodeRows> {
    if self.segments.len() != 1 {
      return Err(io::Error::other("raw rows require a single-segment graph"));
    }
    let segment = &self.segments[0];
    let cols = &self.cols[0];
    let need = |col: Option<usize>, what: &str| -> io::Result<usize> {
      col.ok_or_else(|| io::Error::other(format!("segment missing {what}")))
    };
    let u8s = |col: usize| -> io::Result<Vec<u8>> {
      segment
        .column_at(col)
        .and_then(|c| c.as_slice::<u8>().map(<[u8]>::to_vec))
        .ok_or_else(|| io::Error::other("column not sliceable"))
    };
    let u32s = |col: usize| -> io::Result<Vec<u32>> {
      segment
        .column_at(col)
        .and_then(|c| c.as_slice::<u32>().map(<[u32]>::to_vec))
        .ok_or_else(|| io::Error::other("column not sliceable"))
    };
    let u64s = |col: usize| -> io::Result<Vec<u64>> {
      segment
        .column_at(col)
        .and_then(|c| c.as_slice::<u64>().map(<[u64]>::to_vec))
        .ok_or_else(|| io::Error::other("column not sliceable"))
    };
    Ok(RawNodeRows {
      kind: u8s(cols.kind)?,
      name_off: u32s(cols.name_off)?,
      name_len: u32s(cols.name_len)?,
      path_off: u32s(cols.path_off)?,
      path_len: u32s(cols.path_len)?,
      sig_off: u32s(cols.sig_off)?,
      sig_len: u32s(cols.sig_len)?,
      content_hash: u64s(cols.content_hash)?,
      eid_lo: u64s(need(cols.eid_lo, "eid_lo")?)?,
      eid_hi: u64s(need(cols.eid_hi, "eid_hi")?)?,
      flags: u8s(cols.flags)?,
      span_start: u32s(need(cols.span_start, "span_start")?)?,
      span_end: u32s(need(cols.span_end, "span_end")?)?,
      heap: self.heaps[0].as_bytes().to_vec(),
    })
  }

  /// Cold-open a persisted graph: **mmap** the node segment (§9.1 — no heap load of the columns),
  /// read the string heap, and rebuild the CSR/CSC from the edge list.
  pub fn load(dir: &Path) -> Result<Self, SegmentError> {
    let dir = &resolve_index_dir(dir);
    crate::phase_stamp("kg load: nodes");
    let bucketed = dir.join(NODES_TOC).is_file();
    let (segments, heaps, heap_origin, directory, toc) = if bucketed {
      let (s, h, o, d, t) = Self::open_bucketed_slabs(dir)?;
      (s, h, o, d, Some(t))
    } else {
      let (s, h, o, d) = Self::open_flat_slabs(dir)?;
      (s, h, o, d, None)
    };
    crate::phase_stamp("kg load: map graph");
    let size = segments.iter().map(|s| s.bytes().len() as u64).sum();
    let policy = ResourcePolicy::probe(CorpusProbe::new(size, 1));
    let map_cached_graph = || -> Result<Graph, SegmentError> {
      let graph_store = std::sync::Arc::new(
        vorpal_mem::MappedStore::map_file(
          &dir.join("graph.bin"),
          vorpal_mem::StoreKind::EdgesCsr,
          vorpal_mem::AccessPattern::Random,
          vorpal_mem::Hotness::Hot,
          &policy,
        )
        .map_err(SegmentError::from)?,
      );
      Graph::open_mapped(graph_store).map_err(SegmentError::from)
    };
    let graph = if let Some(toc_ref) = toc.as_ref() {
      // The truth is the per-source-bucket edge slabs; `graph.bin` is a stamped derived
      // cache. Serve the cache only when its stamp matches BOTH the loaded node slabs and
      // the edge TOC; otherwise rebuild from the slabs and re-cache best-effort (the lazy
      // sidecar posture ANN established for committed generations).
      // The node half of the stamp comes from the TOC's per-bucket digests (O(buckets)),
      // never from re-hashing the mapped segments (1.4 GB on the kernel, every load).
      let node_fold = toc_ref.vseg_stamp();
      let expected = crate::edgestore::expected_stamp(dir, node_fold);
      let fresh = expected.is_some() && expected == crate::edgestore::cache_stamp_of(dir);
      let cached = if fresh { map_cached_graph().ok() } else { None };
      match cached {
        Some(graph) => graph,
        // A stale, missing, or unreadable cache all land here — never an error.
        None => {
          let id_map = toc_ref.to_id_map();
          let graph = crate::edgestore::load_graph(dir, &id_map).map_err(SegmentError::from)?;
          if let Some(stamp) = expected {
            let _ = crate::edgestore::write_cache(dir, &graph, stamp);
          }
          graph
        }
      }
    } else {
      map_cached_graph()?
    };
    crate::phase_stamp("kg load: done");
    let mut kg = Self::with_slabs(
      segments,
      heaps,
      heap_origin,
      Some(dir.to_path_buf()),
      graph,
      directory,
    )?;
    if let Some(toc) = toc {
      let _ = kg.segment_stamp.set(toc.segment_stamp());
      kg.toc_files = Some(toc.files);
    }
    // Cross-segment coherence gate: the graph and the node segment must describe the same node
    // universe. A mismatch means the mapped files come from different index generations — a
    // reader that opened while a rebuild was mid-rename. Refuse to serve rather than return
    // out-of-bounds neighbors or cross-generation nodes; the caller treats it as "no index" and
    // rebuilds. (The name index already self-validates its count and falls back to a scan.)
    if kg.graph.node_count() != kg.node_count() {
      return Err(SegmentError::Corrupt(
        "graph and node segment describe different node universes (mixed index generation)",
      ));
    }
    kg.names = open_names_index(dir, &policy, kg.node_count());
    if let Some(store) = crate::evidence::EvidenceStore::open(dir) {
      let _ = kg.evidence.set(store);
    }
    Ok(kg)
  }

  /// The node count of a persisted index, from the segment header (flat) or the node-store
  /// TOC (bucketed) alone — no string heap read, no edge-list read, no CSR rebuild. This is
  /// all the whole-tree-unchanged fast path needs, so a no-change re-index does not pay a
  /// graph load to report a number.
  pub fn peek_node_count(dir: &Path) -> Result<usize, SegmentError> {
    let dir = &resolve_index_dir(dir);
    if let Some(toc) = NodesToc::load(&dir.join(NODES_TOC)) {
      return Ok(toc.total as usize);
    }
    let nodes_path = dir.join("nodes.vseg");
    let size = fs::metadata(&nodes_path)?.len();
    let policy = ResourcePolicy::probe(CorpusProbe::new(size, 1));
    Ok(Segment::open_file(&nodes_path, &policy)?.row_count() as usize)
  }

  /// Open the flat (v1) node store: one segment + one heap file.
  #[allow(clippy::type_complexity)]
  fn open_flat_slabs(
    dir: &Path,
  ) -> Result<
    (Vec<Segment>, Vec<HeapSlab>, HeapOrigin, SegmentDirectory),
    SegmentError,
  > {
    let nodes_path = dir.join("nodes.vseg");
    let size = fs::metadata(&nodes_path)?.len();
    let policy = ResourcePolicy::probe(CorpusProbe::new(size, 1));
    let nodes = Segment::open_file(&nodes_path, &policy)?;
    let heap_path = dir.join("strings.heap");
    let heap_file = fs::File::open(&heap_path)?;
    #[cfg(unix)]
    let identity = FileIdentity::of_file(&heap_file);
    let heap_store = std::sync::Arc::new(
      vorpal_mem::MappedStore::map_open_file(
        &heap_file,
        vorpal_mem::StoreKind::VectorsFull,
        vorpal_mem::AccessPattern::Random,
        vorpal_mem::Hotness::Hot,
        &policy,
      )
      .map_err(SegmentError::from)?,
    );
    let heap_len = heap_store.as_bytes().len();
    let heap = vorpal_mem::PodColumn::from_mapped_le(&heap_store, 0, heap_len, u8::from_le_bytes)
      .map_err(SegmentError::from)?;
    let mut directory = SegmentDirectory::new();
    directory.insert(0, nodes.row_count(), 0);
    Ok((
      vec![nodes],
      vec![HeapSlab::InMemory(heap)],
      HeapOrigin::Loaded {
        path: heap_path,
        #[cfg(unix)]
        identity,
      },
      directory,
    ))
  }

  /// Open the bucketed (P4.2) node store: every slab named by a consistent TOC, mapped
  /// zero-copy; dense id bases are TOC prefix sums (never slab bytes). Any inconsistency —
  /// bad TOC, missing slab, length mismatch — is a loud error: a generation directory is
  /// atomic, so a half-present node store means a mixed generation, the same refusal as
  /// the graph/node universe gate.
  #[allow(clippy::type_complexity)]
  fn open_bucketed_slabs(
    dir: &Path,
  ) -> Result<
    (Vec<Segment>, Vec<HeapSlab>, HeapOrigin, SegmentDirectory, NodesToc),
    SegmentError,
  > {
    let toc = NodesToc::load(&dir.join(NODES_TOC))
      .ok_or(SegmentError::Corrupt("bucketed node store: unreadable TOC"))?;
    let policy = ResourcePolicy::probe(CorpusProbe::new(0, 1));
    let nodes_dir = dir.join(NODES_DIR);
    let mut segments = Vec::with_capacity(toc.rows.len());
    let mut heaps = Vec::with_capacity(toc.rows.len());
    let mut directory = SegmentDirectory::new();
    let mut base = 0u64;
    for (k, row) in toc.rows.iter().enumerate() {
      let vseg_path = nodes_dir.join(format!("{k:04}.vseg"));
      if fs::metadata(&vseg_path)?.len() != row.vseg_len {
        return Err(SegmentError::Corrupt(
          "bucketed node store: slab length disagrees with TOC (mixed generation)",
        ));
      }
      let segment = Segment::open_file(&vseg_path, &policy)?;
      if segment.row_count() != u64::from(row.rows) {
        return Err(SegmentError::Corrupt(
          "bucketed node store: slab row count disagrees with TOC",
        ));
      }
      let heap_path = nodes_dir.join(format!("{k:04}.heap"));
      let heap_meta_len = fs::metadata(&heap_path)?.len();
      if heap_meta_len != row.heap_len {
        return Err(SegmentError::Corrupt(
          "bucketed node store: heap slab length disagrees with TOC",
        ));
      }
      let heap = if heap_meta_len == 0 {
        vorpal_mem::PodColumn::from_vec(Vec::new())
      } else {
        let store = std::sync::Arc::new(
          vorpal_mem::MappedStore::map_file(
            &heap_path,
            vorpal_mem::StoreKind::VectorsFull,
            vorpal_mem::AccessPattern::Random,
            vorpal_mem::Hotness::Hot,
            &policy,
          )
          .map_err(SegmentError::from)?,
        );
        vorpal_mem::PodColumn::from_mapped_le(&store, 0, heap_meta_len as usize, u8::from_le_bytes)
          .map_err(SegmentError::from)?
      };
      if row.rows > 0 {
        directory.insert(base, u64::from(row.rows), k as u32);
      }
      base += u64::from(row.rows);
      segments.push(segment);
      heaps.push(HeapSlab::InMemory(heap));
    }
    Ok((segments, heaps, HeapOrigin::None, directory, toc))
  }
}

fn is_containment(e: EdgeType) -> bool {
  matches!(
    e.base(),
    EdgeType::DEFINES | EdgeType::HAS_METHOD | EdgeType::HAS_FIELD
  )
}

#[cfg(test)]
mod node_id_map_tests {
  use super::NodeIdMap;

  /// Every dense id maps to its file row's `(key, ordinal)`; ids no row covers map to
  /// nothing, and ids past the last base are out of range.
  #[test]
  fn locate_bulk_matches_file_rows_with_gaps() {
    let map = NodeIdMap::from_parts(vec![0, 6, 13], vec![(70, 0, 3), (90, 5, 4), (40, 10, 3)]);
    let expected: Vec<Option<(u64, u32)>> = vec![
      Some((70, 0)),
      Some((70, 1)),
      Some((70, 2)),
      None,
      None,
      Some((90, 0)),
      Some((90, 1)),
      Some((90, 2)),
      Some((90, 3)),
      None,
      Some((40, 0)),
      Some((40, 1)),
      Some((40, 2)),
      None,
    ];
    let got: Vec<Option<(u64, u32)>> = (0..14).map(|id| map.locate_bulk(id)).collect();
    assert_eq!(got, expected);
  }

  /// Rayon tasks racing on a fresh map's first `locate_bulk` (the bucketed save shape: a
  /// `par_iter` over buckets, each converting endpoints) all finish with correct rows: 32
  /// tasks on a 4-thread pool, over 64 fresh maps. The hang guard turns a deadlock into a
  /// failure instead of a stuck test run.
  #[test]
  fn concurrent_first_use_on_a_bounded_pool_never_deadlocks() {
    const ROWS_PER_FILE: u32 = 4096;
    const FILES: u64 = 256;
    const TASKS: u32 = 32;
    const ROUNDS: usize = 64;
    let total = FILES * u64::from(ROWS_PER_FILE);
    let files: Vec<(u64, u64, u32)> = (0..FILES)
      .map(|f| (1000 + f, f * u64::from(ROWS_PER_FILE), ROWS_PER_FILE))
      .collect();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
      let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("build a 4-thread pool");
      let mut wrong = Vec::new();
      for _ in 0..ROUNDS {
        let map = NodeIdMap::from_parts(vec![0, total], files.clone());
        let results = std::sync::Mutex::new(Vec::new());
        pool.scope(|s| {
          for task in 0..TASKS {
            let (map, results) = (&map, &results);
            s.spawn(move |_| {
              let id = task * (total as u32 / TASKS) + task;
              let got = map.locate_bulk(id);
              results.lock().expect("results lock").push((id, got));
            });
          }
        });
        for (id, got) in results.into_inner().expect("results lock") {
          let expected = (1000 + u64::from(id / ROWS_PER_FILE), id % ROWS_PER_FILE);
          if got != Some(expected) {
            wrong.push((id, got, expected));
          }
        }
      }
      let _ = done_tx.send(wrong);
    });
    let wrong = done_rx
      .recv_timeout(std::time::Duration::from_secs(120))
      .expect("dense_table deadlocked under concurrent first use");
    assert!(wrong.is_empty(), "wrong rows: {wrong:?}");
  }

  /// The table build needs no free pool worker: a first lookup completes while every
  /// worker of the global pool is blocked until that lookup returns — the state a bucketed
  /// save reaches when its sibling workers all wait on the cell the initializer is filling.
  #[test]
  fn first_lookup_completes_while_every_pool_worker_waits_on_it() {
    const ROWS_PER_FILE: u32 = 4096;
    const FILES: u64 = 1024;
    let total = FILES * u64::from(ROWS_PER_FILE);
    let files: Vec<(u64, u64, u32)> = (0..FILES)
      .map(|f| (1000 + f, f * u64::from(ROWS_PER_FILE), ROWS_PER_FILE))
      .collect();
    let map = NodeIdMap::from_parts(vec![0, total], files);
    let workers = rayon::current_num_threads();
    let parked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let release = std::sync::Arc::new(std::sync::Barrier::new(workers + 1));
    for _ in 0..workers {
      let (parked, release) = (parked.clone(), release.clone());
      rayon::spawn(move || {
        parked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        release.wait();
      });
    }
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
      while parked.load(std::sync::atomic::Ordering::SeqCst) < workers {
        std::thread::yield_now();
      }
      let rows = [0, total as u32 / 2 + 3, total as u32 - 1].map(|id| (id, map.locate_bulk(id)));
      release.wait();
      let _ = done_tx.send(rows);
    });
    let rows = done_rx
      .recv_timeout(std::time::Duration::from_secs(120))
      .expect("first lookup deadlocked while every pool worker waited on it");
    for (id, got) in rows {
      assert_eq!(got, Some((1000 + u64::from(id / ROWS_PER_FILE), id % ROWS_PER_FILE)));
    }
  }
}

#[cfg(test)]
mod flat_save_tests {
  use std::fs;
  use std::path::{Path, PathBuf};
  use std::sync::atomic::{AtomicU64, Ordering};

  use super::{EdgeType, Kg, NodeId, SymbolKind};
  use crate::{KgWriter, NodeDef};

  struct TestDir(PathBuf);

  impl TestDir {
    fn new(tag: &str) -> Self {
      static SEQ: AtomicU64 = AtomicU64::new(0);
      let dir = std::env::temp_dir().join(format!(
        "vorpal-kg-flat-save-{}-{tag}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
      ));
      let _ = fs::remove_dir_all(&dir);
      fs::create_dir_all(&dir).expect("create test dir");
      Self(dir)
    }

    fn path(&self) -> &Path {
      &self.0
    }
  }

  impl Drop for TestDir {
    fn drop(&mut self) {
      let _ = fs::remove_dir_all(&self.0);
    }
  }

  fn populate_alpha(w: &mut KgWriter) {
    let mut shard = KgWriter::new();
    let file_a = shard.define(NodeDef {
      kind: SymbolKind::File,
      name: "/repo/a.c",
      entity_path: "",
      path: "/repo/a.c",
      signature: "",
      exported: true,
      content_hash: 1,
      span: (0, 0),
    });
    let sym_a = shard.define(NodeDef {
      kind: SymbolKind::Function,
      name: "alpha",
      entity_path: "alpha",
      path: "/repo/a.c",
      signature: "int alpha(void)",
      exported: true,
      content_hash: 2,
      span: (1, 20),
    });
    shard.add_edge(file_a, sym_a, EdgeType::DEFINES);
    w.absorb(&mut shard);
  }

  fn populate_beta(w: &mut KgWriter) {
    let mut shard = KgWriter::new();
    let file_b = shard.define(NodeDef {
      kind: SymbolKind::File,
      name: "/repo/bbbbbbbb.c",
      entity_path: "",
      path: "/repo/bbbbbbbb.c",
      signature: "",
      exported: true,
      content_hash: 10,
      span: (0, 0),
    });
    let sym_b = shard.define(NodeDef {
      kind: SymbolKind::Function,
      name: "ZZZZZZZZ_OTHER_GRAPH",
      entity_path: "ZZZZZZZZ_OTHER_GRAPH",
      path: "/repo/bbbbbbbb.c",
      signature: "void ZZZZZZZZ_OTHER_GRAPH(void)",
      exported: true,
      content_hash: 20,
      span: (1, 40),
    });
    shard.add_edge(file_b, sym_b, EdgeType::DEFINES);
    w.absorb(&mut shard);
  }

  fn build_streamed(heap_tmp: &Path, populate: impl FnOnce(&mut KgWriter)) -> Kg {
    let mut w = KgWriter::new();
    w.stream_heap_to(heap_tmp).expect("stream_heap_to");
    populate(&mut w);
    w.finalize_streamed_heap().expect("finalize_streamed_heap");
    w.seal()
  }

  #[test]
  fn aliased_path_flat_save_preserves_unmapped_and_mapped_disk_heap() {
    for pre_map in [false, true] {
      let root = TestDir::new(if pre_map { "alias-mapped" } else { "alias-unmapped" });
      let real_dir = root.path().join("real");
      fs::create_dir_all(&real_dir).expect("create real dir");
      let canon_dir = fs::canonicalize(&real_dir).expect("canonicalize");
      #[cfg(unix)]
      let alias_dir = {
        let link = root.path().join("alias");
        std::os::unix::fs::symlink(&real_dir, &link).expect("symlink alias");
        link
      };
      #[cfg(not(unix))]
      let alias_dir = real_dir.join(".").join("..").join("real");
      assert_ne!(alias_dir, canon_dir);

      let kg = build_streamed(&alias_dir.join("strings.heap.tmp"), populate_alpha);
      if pre_map {
        assert_eq!(kg.node_name(NodeId::new(1)), Some("alpha"));
        assert!(kg.disk_heap_is_mapped());
      } else {
        assert!(!kg.disk_heap_is_mapped());
      }

      kg.save(&canon_dir).expect("save via canonical alias");
      assert_eq!(kg.node_name(NodeId::new(1)), Some("alpha"));
      assert_eq!(kg.node_path(NodeId::new(1)), Some("/repo/a.c"));

      let loaded = Kg::load(&canon_dir).expect("reload");
      assert_eq!(loaded.node_name(NodeId::new(1)), Some("alpha"));
      assert_eq!(loaded.node_path(NodeId::new(1)), Some("/repo/a.c"));
    }
  }

  #[test]
  fn repeat_flat_save_ignores_stale_partial_tmp() {
    let root = TestDir::new("stale-tmp");
    let dir = root.path();
    let heap_tmp = dir.join("strings.heap.tmp");
    let kg = build_streamed(&heap_tmp, populate_alpha);
    kg.save(dir).expect("first save");

    fs::write(&heap_tmp, b"PARTIAL").expect("plant partial tmp");
    kg.save(dir).expect("second save");

    let loaded = Kg::load(dir).expect("reload");
    assert_eq!(loaded.node_name(NodeId::new(1)), Some("alpha"));
    assert_eq!(loaded.node_path(NodeId::new(1)), Some("/repo/a.c"));
    assert_eq!(fs::read(&heap_tmp).expect("read partial"), b"PARTIAL");
  }

  #[test]
  fn repeat_flat_save_does_not_hijack_foreign_writer_tmp() {
    let root = TestDir::new("foreign-tmp");
    let dir = root.path();
    let heap_tmp = dir.join("strings.heap.tmp");
    let kg1 = build_streamed(&heap_tmp, populate_alpha);
    kg1.save(dir).expect("save kg1");

    let mut w2 = KgWriter::new();
    w2.stream_heap_to(&heap_tmp).expect("foreign stream_heap_to");
    populate_beta(&mut w2);
    w2.finalize_streamed_heap().expect("foreign finalize");
    let foreign_bytes = fs::read(&heap_tmp).expect("read foreign tmp");

    kg1.save(dir).expect("resave kg1");
    let loaded = Kg::load(dir).expect("reload kg1");
    assert_eq!(loaded.node_name(NodeId::new(1)), Some("alpha"));
    assert_eq!(loaded.node_path(NodeId::new(1)), Some("/repo/a.c"));
    assert_eq!(
      fs::read(&heap_tmp).expect("foreign tmp untouched"),
      foreign_bytes
    );
  }

  #[test]
  fn loaded_kg_rewrites_strings_heap_after_dir_overwrite_and_skips_when_unchanged() {
    let root = TestDir::new("loaded-overwrite");
    let dir = root.path();

    let mut w1 = KgWriter::new();
    populate_alpha(&mut w1);
    w1.seal().save(dir).expect("save alpha");
    let loaded1 = Kg::load(dir).expect("load alpha");

    #[cfg(unix)]
    let orig_id = super::FileIdentity::of_path(&dir.join("strings.heap")).expect("orig id");
    loaded1.save(dir).expect("resave unchanged");
    #[cfg(unix)]
    assert_eq!(
      super::FileIdentity::of_path(&dir.join("strings.heap")),
      Some(orig_id),
      "unchanged loaded Kg should keep the same strings.heap inode"
    );

    let mut w2 = KgWriter::new();
    populate_beta(&mut w2);
    w2.seal().save(dir).expect("overwrite with beta");

    loaded1.save(dir).expect("resave alpha after overwrite");
    let reloaded = Kg::load(dir).expect("reload restored alpha");
    assert_eq!(reloaded.node_name(NodeId::new(1)), Some("alpha"));
    assert_eq!(reloaded.node_path(NodeId::new(1)), Some("/repo/a.c"));
  }

  #[test]
  fn concurrent_flat_saves_succeed_without_corruption_or_leftover_tmps() {
    let root = TestDir::new("concurrent");
    let streamed_dir = root.path().join("streamed");
    fs::create_dir_all(&streamed_dir).expect("create streamed dir");
    let streamed_kg = build_streamed(&streamed_dir.join("strings.heap.tmp"), populate_alpha);

    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|s| {
      for _ in 0..4 {
        s.spawn(|| {
          barrier.wait();
          for _ in 0..4 {
            streamed_kg.save(&streamed_dir).expect("concurrent streamed save");
          }
        });
      }
    });
    assert_eq!(streamed_kg.node_name(NodeId::new(1)), Some("alpha"));
    let loaded = Kg::load(&streamed_dir).expect("reload after concurrent streamed save");
    assert_eq!(loaded.node_name(NodeId::new(1)), Some("alpha"));
    assert_eq!(loaded.node_path(NodeId::new(1)), Some("/repo/a.c"));

    let leftover_tmps: Vec<String> = fs::read_dir(&streamed_dir)
      .expect("read_dir")
      .flatten()
      .filter_map(|e| e.file_name().into_string().ok())
      .filter(|name| name.ends_with(".tmp"))
      .collect();
    assert!(
      leftover_tmps.is_empty(),
      "concurrent save left temp files behind: {leftover_tmps:?}"
    );
  }

  #[cfg(unix)]
  #[test]
  fn loaded_flat_save_replaces_leaf_symlinked_heap_with_independent_file() {
    let root = TestDir::new("loaded-leaf-symlink");
    let dir_a = root.path().join("a");
    let dir_b = root.path().join("b");
    fs::create_dir_all(&dir_a).expect("create a");
    fs::create_dir_all(&dir_b).expect("create b");
    let mut wa = KgWriter::new();
    populate_alpha(&mut wa);
    wa.seal().save(&dir_a).expect("save alpha into a");
    let loaded_a = Kg::load(&dir_a).expect("load a");
    std::os::unix::fs::symlink(dir_a.join("strings.heap"), dir_b.join("strings.heap"))
      .expect("leaf symlink b/strings.heap -> a/strings.heap");

    loaded_a.save(&dir_b).expect("save a's graph into b");

    let heap_b = fs::symlink_metadata(dir_b.join("strings.heap")).expect("b heap");
    assert!(heap_b.file_type().is_file(), "b/strings.heap must be a regular file");
    let mut wb = KgWriter::new();
    populate_beta(&mut wb);
    wb.seal().save(&dir_a).expect("overwrite a with beta");
    fs::remove_dir_all(&dir_a).expect("remove a");
    let reloaded_b = Kg::load(&dir_b).expect("b loads without a");
    assert_eq!(reloaded_b.node_name(NodeId::new(1)), Some("alpha"));
    assert_eq!(reloaded_b.node_path(NodeId::new(1)), Some("/repo/a.c"));
  }

  #[cfg(unix)]
  #[test]
  fn streamed_flat_save_copies_instead_of_renaming_leaf_symlinked_tmp() {
    let root = TestDir::new("streamed-leaf-symlink");
    let dir_a = root.path().join("a");
    let dir_b = root.path().join("b");
    fs::create_dir_all(&dir_a).expect("create a");
    fs::create_dir_all(&dir_b).expect("create b");
    let tmp_a = dir_a.join("strings.heap.tmp");
    let kg = build_streamed(&tmp_a, populate_alpha);
    std::os::unix::fs::symlink(&tmp_a, dir_b.join("strings.heap.tmp"))
      .expect("leaf symlink b/strings.heap.tmp -> a/strings.heap.tmp");

    kg.save(&dir_b).expect("save into b");

    let heap_b = fs::symlink_metadata(dir_b.join("strings.heap")).expect("b heap");
    assert!(heap_b.file_type().is_file(), "b/strings.heap must be a regular file");
    let mut reuse = KgWriter::new();
    reuse.stream_heap_to(&tmp_a).expect("restage a's tmp");
    populate_beta(&mut reuse);
    reuse.finalize_streamed_heap().expect("finalize restage");
    let reloaded_b = Kg::load(&dir_b).expect("reload b");
    assert_eq!(reloaded_b.node_name(NodeId::new(1)), Some("alpha"));
    assert_eq!(reloaded_b.node_path(NodeId::new(1)), Some("/repo/a.c"));
  }

  #[cfg(unix)]
  #[test]
  fn streamed_flat_save_renames_through_parent_dir_alias() {
    let root = TestDir::new("parent-alias-rename");
    let real = root.path().join("real");
    let alias = root.path().join("alias");
    fs::create_dir_all(&real).expect("create real");
    std::os::unix::fs::symlink(&real, &alias).expect("alias -> real");
    let staged = alias.join("strings.heap.tmp");
    let kg = build_streamed(&staged, populate_alpha);
    let staged_id = super::FileIdentity::of_path(&staged).expect("staged identity");

    kg.save(&real).expect("save via the real dir");

    assert_eq!(
      super::FileIdentity::of_path(&real.join("strings.heap")),
      Some(staged_id),
      "the staged heap must be renamed into place, not copied"
    );
    assert!(!staged.exists(), "the staged tmp must be consumed by the rename");
  }

  #[cfg(unix)]
  #[test]
  fn flat_save_reclaims_dead_writer_temps_and_keeps_live_ones() {
    let root = TestDir::new("dead-writer-temps");
    let dir = root.path();
    let mut exited = std::process::Command::new("true").spawn().expect("spawn true");
    let dead_pid = exited.id();
    exited.wait().expect("reap true");
    let live_pid = std::os::unix::process::parent_id();
    let own_pid = std::process::id();
    let dead = dir.join(format!(".strings.heap.{dead_pid}.0.tmp"));
    let live = dir.join(format!(".strings.heap.{live_pid}.0.tmp"));
    let own = dir.join(format!(".strings.heap.{own_pid}.18446744073709551615.tmp"));
    let unrelated = dir.join(format!(".strings.heap.{dead_pid}.notaseq.tmp"));
    for planted in [&dead, &live, &own, &unrelated] {
      fs::write(planted, b"PARTIAL").expect("plant temp");
    }
    let mut w = KgWriter::new();
    populate_alpha(&mut w);

    w.seal().save(dir).expect("save");

    assert!(!dead.exists(), "an exited writer's temp must be reclaimed");
    assert!(live.exists(), "a running writer's temp must survive");
    assert!(own.exists(), "this process's in-flight temps must survive");
    assert!(unrelated.exists(), "names outside the temp grammar must survive");
    let loaded = Kg::load(dir).expect("reload");
    assert_eq!(loaded.node_name(NodeId::new(1)), Some("alpha"));
  }

  #[cfg(unix)]
  #[test]
  fn streamed_flat_save_retries_rename_after_destination_obstacle_clears() {
    let root = TestDir::new("rename-obstacle");
    let dir = root.path();
    let staged = dir.join("strings.heap.tmp");
    let kg = build_streamed(&staged, populate_alpha);
    let staged_id = super::FileIdentity::of_path(&staged).expect("staged identity");
    let obstacle = dir.join("strings.heap");
    fs::create_dir_all(obstacle.join("occupied")).expect("plant directory obstacle");

    assert!(kg.save(dir).is_err(), "renaming onto a directory must fail");
    fs::remove_dir_all(&obstacle).expect("clear obstacle");
    kg.save(dir).expect("retry after the obstacle clears");

    assert_eq!(
      super::FileIdentity::of_path(&obstacle),
      Some(staged_id),
      "the retry must still rename the staged heap into place"
    );
    assert!(!staged.exists(), "the staged tmp must not be orphaned");
    let loaded = Kg::load(dir).expect("reload");
    assert_eq!(loaded.node_name(NodeId::new(1)), Some("alpha"));
  }

  #[cfg(unix)]
  #[test]
  fn streamed_flat_save_copies_instead_of_renaming_hardlinked_tmp() {
    use std::os::unix::fs::MetadataExt;
    let root = TestDir::new("streamed-hardlink-tmp");
    let dir_a = root.path().join("a");
    let dir_b = root.path().join("b");
    fs::create_dir_all(&dir_a).expect("create a");
    fs::create_dir_all(&dir_b).expect("create b");
    let tmp_a = dir_a.join("strings.heap.tmp");
    let kg = build_streamed(&tmp_a, populate_alpha);
    fs::hard_link(&tmp_a, dir_b.join("strings.heap.tmp"))
      .expect("hard_link a/strings.heap.tmp -> b/strings.heap.tmp");

    kg.save(&dir_b).expect("save into b");

    let heap_b_meta = fs::symlink_metadata(dir_b.join("strings.heap")).expect("b heap meta");
    assert!(heap_b_meta.file_type().is_file());
    assert_eq!(heap_b_meta.nlink(), 1, "b/strings.heap must not share an inode with a/strings.heap.tmp");

    let mut reuse = KgWriter::new();
    reuse.stream_heap_to(&tmp_a).expect("restage a's tmp");
    populate_beta(&mut reuse);
    reuse.finalize_streamed_heap().expect("finalize restage");

    let reloaded_b = Kg::load(&dir_b).expect("reload b");
    assert_eq!(reloaded_b.node_name(NodeId::new(1)), Some("alpha"));
    assert_eq!(reloaded_b.node_path(NodeId::new(1)), Some("/repo/a.c"));
  }

  #[cfg(unix)]
  #[test]
  fn flat_save_fast_paths_reclaim_dead_writer_temps_and_reject_signed_grammar() {
    let mut exited = std::process::Command::new("true").spawn().expect("spawn true");
    let dead_pid = exited.id();
    exited.wait().expect("reap true");
    let live_pid = std::os::unix::process::parent_id();

    // Streamed zero-copy rename fast path
    {
      let root = TestDir::new("streamed-fastpath-reclaim");
      let dir = root.path();
      let staged = dir.join("strings.heap.tmp");
      let kg = build_streamed(&staged, populate_alpha);
      let staged_id = super::FileIdentity::of_path(&staged).expect("staged id");
      let dead = dir.join(format!(".strings.heap.{dead_pid}.0.tmp"));
      let signed_pid = dir.join(format!(".strings.heap.+{dead_pid}.0.tmp"));
      let signed_seq = dir.join(format!(".strings.heap.{dead_pid}.+0.tmp"));
      let live = dir.join(format!(".strings.heap.{live_pid}.0.tmp"));
      for planted in [&dead, &signed_pid, &signed_seq, &live] {
        fs::write(planted, b"PARTIAL").expect("plant temp");
      }

      kg.save(dir).expect("streamed save");

      assert_eq!(
        super::FileIdentity::of_path(&dir.join("strings.heap")),
        Some(staged_id),
        "precondition: streamed save took the zero-copy rename fast path"
      );
      assert!(!dead.exists(), "streamed fast path must reclaim dead writer's heap temp");
      assert!(signed_pid.exists(), "leading '+' in pid must not match temp grammar");
      assert!(signed_seq.exists(), "leading '+' in seq must not match temp grammar");
      assert!(live.exists(), "live writer's temp must survive");
    }

    // Loaded unchanged-inode skip fast path
    {
      let root = TestDir::new("loaded-fastpath-reclaim");
      let dir = root.path();
      let mut w = KgWriter::new();
      populate_alpha(&mut w);
      w.seal().save(dir).expect("initial save");
      let orig_id = super::FileIdentity::of_path(&dir.join("strings.heap")).expect("orig id");
      let loaded = Kg::load(dir).expect("load");
      let dead = dir.join(format!(".strings.heap.{dead_pid}.0.tmp"));
      let signed_both = dir.join(format!(".strings.heap.+{dead_pid}.+0.tmp"));
      let live = dir.join(format!(".strings.heap.{live_pid}.0.tmp"));
      for planted in [&dead, &signed_both, &live] {
        fs::write(planted, b"PARTIAL").expect("plant temp");
      }

      loaded.save(dir).expect("loaded resave");

      assert_eq!(
        super::FileIdentity::of_path(&dir.join("strings.heap")),
        Some(orig_id),
        "precondition: loaded save took the unchanged-inode skip fast path"
      );
      assert!(!dead.exists(), "loaded fast path must reclaim dead writer's heap temp");
      assert!(signed_both.exists(), "signed pid/seq must not match temp grammar");
      assert!(live.exists(), "live writer's temp must survive");
    }
  }

  #[test]
  fn flat_segment_stamp_and_toc_stamps_are_deterministic_and_sensitive() {
    let root = TestDir::new("stamp-sensitivity");
    let dir = root.path();

    let mut w = KgWriter::new();
    populate_alpha(&mut w);
    w.seal().save(dir).expect("flat save");
    let flat_loaded = Kg::load(dir).expect("flat load");
    let flat_stamp_a = flat_loaded.node_segment_stamp();
    let flat_stamp_b = flat_loaded.node_segment_stamp();
    assert_eq!(flat_stamp_a, flat_stamp_b, "flat stamp must be deterministic and cached");
    assert!(flat_loaded.file_starts().is_none(), "flat KG has no TOC file_starts");
    assert!(flat_loaded.file_run_by_key(123).is_none());

    let make_toc = |heap1: u64| super::NodesToc {
      total: 10,
      rows: vec![
        super::NodesTocRow {
          rows: 5,
          vseg_len: 100,
          vseg_digest: 0x1111,
          heap_len: 50,
          heap_digest: 0xAAAA,
        },
        super::NodesTocRow {
          rows: 5,
          vseg_len: 100,
          vseg_digest: 0x2222,
          heap_len: 50,
          heap_digest: heap1,
        },
      ],
      files: vec![(70, 0, 5), (90, 5, 5)],
    };
    let toc_a = make_toc(0xBBBB);
    let toc_b = make_toc(0xBBBB ^ 1);
    assert_eq!(toc_a.vseg_stamp(), toc_b.vseg_stamp(), "vseg_stamp tracks vseg digests only");
    assert_ne!(
      toc_a.segment_stamp(),
      toc_b.segment_stamp(),
      "segment_stamp must change when a heap digest changes"
    );
  }
}
