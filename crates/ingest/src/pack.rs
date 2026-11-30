//! The products pack: every cached extraction product, mapped zero-copy at replay.
//!
//! The loose-file cache paid one `open(2)` per product; at kernel scale that is 72k opens
//! per re-index, and macOS serializes enough of the open path that even 18 threads only
//! doubled throughput — the replay was syscall-bound, not byte-bound. The pack replaces it
//! for index runs: one mmap (per bucket, in the bucketed format), per-entry slices, no
//! opens. Loose files remain the write path for *search-banked* products (concurrent scan
//! processes must not contend on one file) and are consolidated into the pack — then
//! deleted — by the next index run.
//!
//! **Flat layout v1** (`products.pack`): magic + version, then length-prefixed records
//! `[path_len u32][path][body_len u32][body]` where `body` is the ordinary product codec.
//! The sidecar (`products.idx`) is `magic + version + covered_len u64 + count u64` plus
//! `[path_len u32][path][off u64][len u32]` per live entry — **an optimization, not a
//! source of truth**: a run killed after appending but before the sidecar lands loses no
//! work, because open() scans any records beyond `covered_len` (bounds-checked; a torn tail
//! record simply ends the scan) and products remain self-validating at decode time.
//!
//! **Bucketed layout v2** (`products/`, SUBSECOND.md P4.1 — the DEFAULT since the format
//! flip; `VORPAL_FORMAT=flat` is the deprecated escape): the pack becomes
//! `products/<k>.pack` bucket files
//! plus `products/toc.bin`. A file's bucket is `file_key & (B-1)` where
//! `file_key = xxh3_64(tree-relative path)` — the P4.0 identity — and B is a **pure
//! function of the live file count** ([`bucket_count_for`]): stamping B at creation would
//! make an incremental build that grows past a threshold diverge byte-wise from a scratch
//! build of the same tree, violating the convergence law. Record encoding inside a bucket
//! is exactly the v1 record encoding, with **tree-relative** path spellings: v1 embedded
//! absolute canonical paths, which made pack bytes — and everything hashed over them —
//! mount-dependent, and kept a moved tree from reusing its own product cache.
//! The TOC carries per-bucket `{entry count, byte length, xxh3 digest}` rows (the Merkle
//! spine P4.4 hashes into the generation id) followed by the slot table (the v2 sidecar).
//! Buckets land `.tmp` + rename with the TOC last; on any TOC/bucket mismatch (a killed
//! legacy-mode run) the reader rebuilds slots by scanning the self-describing bucket
//! records — the same recovery posture as v1.
//!
//! Why file-per-bucket and not bucket regions in one file: a single bucket-major file still
//! rewrites everything after the first changed bucket (≈half the pack on average), and can
//! never share unchanged bytes across generations. Separate files make an edit rewrite
//! O(changed buckets), and unchanged bucket files **hard-link** into the next generation —
//! sealed generations are immutable, rename-over never writes through a link, and GC of an
//! old generation is refcount-safe.
//!
//! **Determinism.** Records stream to a spool in arrival order *during* a run, but every
//! publish rewrites the pack in **canonical order** — v1: live entries sorted by path;
//! v2: bucket-major, path-sorted within each bucket — so the published bytes are a pure
//! function of the `(path, body)` set, independent of worker completion order or
//! incremental history. Two independent indexes of the same corpus therefore produce
//! byte-identical artifacts. Reads are order-agnostic (they build a map), so the recovery
//! scan paths are unaffected.

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use vorpal_kg::identity::tree_relative;
use vorpal_mem::{AccessPattern, CorpusProbe, Hotness, MappedStore, ResourcePolicy, StoreKind};

pub const PACK_FILE: &str = "products.pack";
pub const PACK_INDEX: &str = "products.idx";
/// The bucketed layout's directory and TOC, relative to the generation dir.
pub const PACK_DIR: &str = "products";
pub const PACK_TOC: &str = "products/toc.bin";
const PACK_MAGIC: &[u8; 4] = b"VPPK";
const IDX_MAGIC: &[u8; 4] = b"VPPI";
const BUCKET_MAGIC: &[u8; 4] = b"VPPB";
const TOC_MAGIC: &[u8; 4] = b"VPPT";
// v2: publishes are canonically ordered (entries sorted by path). v1 packs were written in
// arrival order; bumping the version retires them so the first index under this build rebuilds
// a canonical pack rather than inheriting a stale, unsorted layout.
const PACK_VERSION: u32 = 2;
/// Version counter for the bucketed file kinds (`VPPB`/`VPPT`) — independent of the flat
/// pack's counter; both start their own history.
const BUCKET_VERSION: u32 = 1;
/// Bucket-file header: magic + version + bucket index.
const BUCKET_HEADER: usize = 12;
/// TOC header: magic + version + bucket count u32 + total entries u64.
const TOC_HEADER: usize = 20;
/// One per-bucket TOC row: entry count u32 + byte length u64 + xxh3 digest u64.
const TOC_ROW: usize = 20;

/// Which pack layout a writer publishes. Readers sniff; only writers choose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackFormat {
  Flat,
  Bucketed,
}

impl PackFormat {
  /// The format this process writes. THE FLIP (P4, 2026-09-01): bucketed is the
  /// DEFAULT — every Phase-4 property (O(changed) truth writes, the Merkle commit, the
  /// scoped composes) now ships without opt-in. `VORPAL_FORMAT=next` remains a no-op
  /// alias for the transition; `VORPAL_FORMAT=flat` is the explicit DEPRECATED escape
  /// to the v1 writer, kept for one release window. v1 generations stay READABLE
  /// regardless (existing indexes serve and migrate on their next structural edit).
  /// Any other value is an error-shaped surprise: we refuse to guess, loudly, by
  /// treating it as the default and stamping — a typo must never silently select a
  /// retired lane.
  pub fn from_env() -> PackFormat {
    match std::env::var("VORPAL_FORMAT") {
      Ok(v) if v == "flat" => PackFormat::Flat,
      Ok(v) if !v.is_empty() && v != "next" => {
        vorpal_kg::phase_stamp(&format!(
          "format: unknown VORPAL_FORMAT value {v:?} — using the bucketed default",
        ));
        PackFormat::Bucketed
      }
      _ => PackFormat::Bucketed,
    }
  }
}

// The bucket law (count + assignment) lives in `vorpal_kg::identity` — ONE home shared by
// the pack and the node/heap slabs (P4.2), with the recorded sweep cited there.
pub use vorpal_kg::identity::{BUCKET_MAX, bucket_count_for};

/// [`bucket_count_for`] with the measurement override applied. `VORPAL_PACK_BUCKETS` exists
/// for the recorded sweeps and for tests that need a fixed B; setting it in production
/// breaks scratch/incremental byte-convergence unless both builds see the same value.
fn bucket_count_effective(files: usize) -> u32 {
  match std::env::var("VORPAL_PACK_BUCKETS").ok().and_then(|v| v.parse::<u32>().ok()) {
    Some(forced) if forced > 0 => forced.next_power_of_two().min(BUCKET_MAX),
    _ => bucket_count_for(files),
  }
}

use vorpal_kg::identity::bucket_of;

/// The generation-relative file name of bucket `k` (`products/0007.pack`).
pub fn bucket_file_name(bucket: u32) -> String {
  format!("{PACK_DIR}/{bucket:04}.pack")
}

/// Whether `name` (a generation-relative artifact name) belongs to the bucketed pack:
/// the TOC or a `products/<k>.pack` bucket file. The artifact enumeration sites
/// (content-id, export/import, commit staging) extend their flat lists with this.
pub fn is_pack_member(name: &str) -> bool {
  if name == PACK_TOC {
    return true;
  }
  name
    .strip_prefix("products/")
    .and_then(|f| f.strip_suffix(".pack"))
    .is_some_and(|k| !k.is_empty() && k.len() <= 5 && k.bytes().all(|b| b.is_ascii_digit()))
}

/// Splice a recomputed digest for `bucket` into TOC bytes in place — the stamp-only commit
/// cutoff patches stamp windows inside copied bucket files, which changes their bytes but
/// not their lengths, so only the digest column moves. Returns false if the TOC is too
/// short or the bucket is out of range (caller falls back to a full rewrite).
pub fn splice_toc_digest(toc: &mut [u8], bucket: u32, digest: u64) -> bool {
  if toc.len() < TOC_HEADER || &toc[0..4] != TOC_MAGIC {
    return false;
  }
  let buckets = u32::from_le_bytes(match toc[8..12].try_into() {
    Ok(b) => b,
    Err(_) => return false,
  });
  if bucket >= buckets {
    return false;
  }
  let at = TOC_HEADER + TOC_ROW * bucket as usize + 12;
  let Some(window) = toc.get_mut(at..at + 8) else {
    return false;
  };
  window.copy_from_slice(&digest.to_le_bytes());
  true
}

/// A live entry: body offset + length within its pack file.
type Entry = (u64, u32);

/// Where an entry's path bytes live: the retained sidecar/TOC buffer, or the mapped pack
/// itself (recovery-scanned records). Referencing ranges instead of owning strings is what
/// makes open() allocation-free per entry — at kernel scale the old `HashMap<Box<str>, _>`
/// build was 72k heap allocations + SipHash, ~5 ms of pure tax on every one-shot query and
/// every replay.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PathSrc {
  Sidecar,
  Pack,
}

#[derive(Clone, Copy)]
struct Slot {
  path_src: PathSrc,
  /// Which mapped bucket file the body (and `PathSrc::Pack` path bytes) live in. Always 0
  /// for the flat layout.
  bucket: u16,
  path_off: u64,
  path_len: u32,
  body_off: u64,
  body_len: u32,
}

/// Keys are already xxh3-mixed, so the map hasher is the identity — full hash quality with
/// zero re-hash work. Deterministic and dependency-free.
#[derive(Default)]
struct PrehashedId(u64);

impl std::hash::Hasher for PrehashedId {
  fn finish(&self) -> u64 {
    self.0
  }
  fn write(&mut self, bytes: &[u8]) {
    // Keys arrive prehashed via write_u64; if the map ever hashes raw bytes anyway, fold
    // them correctly instead of failing — same distribution, never a panic.
    for &byte in bytes {
      self.0 = self.0.rotate_left(8) ^ u64::from(byte).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
  }
  fn write_u64(&mut self, key: u64) {
    self.0 = key;
  }
}

type PrehashedMap = HashMap<u64, Slot, std::hash::BuildHasherDefault<PrehashedId>>;

/// One bucket's TOC row, retained for the writer's link-reuse check and the cutoff's
/// digest recompute.
#[derive(Clone, Copy)]
pub struct BucketMeta {
  pub entries: u32,
  pub len: u64,
  pub digest: u64,
}

/// Read side: the mapped pack plus its live-entry index.
pub struct PackReader {
  /// One mapped store per bucket (index 0 only, for the flat layout). `None` marks a
  /// bucket file the recovery scan found missing — its products simply refetch.
  stores: Vec<Option<Arc<MappedStore>>>,
  /// The generation directory this reader mapped — the writer's hard-link source.
  dir: PathBuf,
  /// Retained sidecar/TOC bytes — the backing for `PathSrc::Sidecar` ranges.
  sidecar: Vec<u8>,
  /// `xxh3(stored path)` → slot. Every hit is byte-verified against the slot's path range,
  /// so a 64-bit collision can never serve the wrong product.
  index: PrehashedMap,
  /// Same-hash-different-path residents (astronomically rare): checked after a failed
  /// primary verification.
  overflow: Vec<(u64, Slot)>,
  /// Bucketed layout: stored paths are tree-relative; lookups by absolute path strip
  /// `root` at the API boundary.
  relative_keys: bool,
  /// The canonical tree root for absolute→relative stripping (open_rooted).
  root: Option<String>,
  /// Per-bucket TOC rows, when this is a bucketed pack loaded through a consistent TOC
  /// (`None` after a recovery scan — link-reuse and digest carry then disable themselves).
  meta: Option<Vec<BucketMeta>>,
}

impl PackReader {
  /// Open the pack under `dir`, if present and well-formed — bucketed layout first, then
  /// flat. Lookups against a bucketed pack use stored (tree-relative) spellings; callers
  /// holding absolute paths must use [`PackReader::open_rooted`].
  pub fn open(dir: &Path) -> Option<PackReader> {
    Self::open_rooted(dir, None)
  }

  /// [`PackReader::open`] with the canonical tree root, so `get`/`entry`/`body_locus`
  /// accept the absolute canonical spellings production callers hold (manifest entries,
  /// File-node names). The root is irrelevant to the flat layout.
  pub fn open_rooted(dir: &Path, root: Option<&str>) -> Option<PackReader> {
    let root = root.map(|r| r.to_string());
    if dir.join(PACK_TOC).is_file() || dir.join(PACK_DIR).is_dir() {
      if let Some(reader) = Self::open_bucketed(dir, root.clone()) {
        return Some(reader);
      }
      // A products/ dir that yields nothing readable falls through to the flat pack —
      // e.g. an interrupted first bucketed publish beside a still-complete flat pack.
    }
    Self::open_flat(dir, root)
  }

  fn map_store(path: &Path) -> Option<Arc<MappedStore>> {
    Some(Arc::new(
      MappedStore::map_file(
        path,
        StoreKind::VectorsFull,
        AccessPattern::Sequential,
        Hotness::Hot,
        &ResourcePolicy::probe(CorpusProbe::new(0, 0)),
      )
      .ok()?,
    ))
  }

  fn open_flat(dir: &Path, root: Option<String>) -> Option<PackReader> {
    let pack_path = dir.join(PACK_FILE);
    let store = Self::map_store(&pack_path)?;
    let bytes = store.as_bytes();
    if bytes.len() < 8 || &bytes[0..4] != PACK_MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PACK_VERSION {
      return None;
    }

    let mut reader = PackReader {
      stores: vec![Some(store.clone())],
      dir: dir.to_path_buf(),
      sidecar: Vec::new(),
      index: PrehashedMap::default(),
      overflow: Vec::new(),
      relative_keys: false,
      root,
      meta: None,
    };
    let mut scan_from = 8usize;
    if let Some(covered) = reader.load_sidecar(&dir.join(PACK_INDEX), store.as_bytes().len()) {
      scan_from = covered;
    }
    // Recovery / tail scan: pick up records the sidecar has not seen. A torn final record
    // fails a bounds check and ends the scan; whatever decoded cleanly is kept.
    reader.scan_records(&store, 0, scan_from);
    Some(reader)
  }

  /// Walk one mapped file's self-describing records from `scan_from`, inserting slots
  /// against bucket index `bucket`. Torn tails end the scan silently.
  fn scan_records(&mut self, store: &Arc<MappedStore>, bucket: u16, scan_from: usize) {
    let bytes = store.as_bytes();
    let read_u32 = |at: usize| -> Option<u32> {
      Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let mut at = scan_from;
    while at + 8 <= bytes.len() {
      let Some(path_len) = read_u32(at).map(|v| v as usize) else {
        break;
      };
      let Some(path_end) = (at + 4)
        .checked_add(path_len)
        .filter(|&e| e + 4 <= bytes.len())
      else {
        break;
      };
      let Some(Ok(path)) = bytes.get(at + 4..path_end).map(std::str::from_utf8) else {
        break;
      };
      let Some(body_len) = read_u32(path_end).map(|v| v as usize) else {
        break;
      };
      let body_at = path_end + 4;
      let Some(body_end) = body_at.checked_add(body_len).filter(|&e| e <= bytes.len()) else {
        break;
      };
      let slot = Slot {
        path_src: PathSrc::Pack,
        bucket,
        path_off: (at + 4) as u64,
        path_len: path_len as u32,
        body_off: body_at as u64,
        body_len: body_len as u32,
      };
      self.insert(xxhash_rust::xxh3::xxh3_64(path.as_bytes()), slot);
      at = body_end;
    }
  }

  fn open_bucketed(dir: &Path, root: Option<String>) -> Option<PackReader> {
    let mut reader = PackReader {
      stores: Vec::new(),
      dir: dir.to_path_buf(),
      sidecar: Vec::new(),
      index: PrehashedMap::default(),
      overflow: Vec::new(),
      relative_keys: true,
      root,
      meta: None,
    };
    if reader.load_toc(dir).is_some() {
      return Some(reader);
    }
    // TOC missing or inconsistent (killed legacy-mode run): rebuild from the
    // self-describing bucket records. Whatever decodes cleanly is served; missing
    // products refetch through the ordinary pipeline.
    reader.sidecar = Vec::new();
    reader.index = PrehashedMap::default();
    reader.overflow = Vec::new();
    reader.meta = None;
    reader.stores = Vec::new();
    let mut names: Vec<(u32, PathBuf)> = fs::read_dir(dir.join(PACK_DIR))
      .ok()?
      .filter_map(|e| {
        let entry = e.ok()?;
        let name = entry.file_name().into_string().ok()?;
        let k: u32 = name.strip_suffix(".pack")?.parse().ok()?;
        (k < BUCKET_MAX).then(|| (k, entry.path()))
      })
      .collect();
    names.sort_unstable_by_key(|(k, _)| *k);
    for (k, path) in names {
      let Some(store) = Self::map_store(&path) else {
        continue;
      };
      let bytes = store.as_bytes();
      if bytes.len() < BUCKET_HEADER || &bytes[0..4] != BUCKET_MAGIC {
        continue;
      }
      if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != BUCKET_VERSION {
        continue;
      }
      if reader.stores.len() <= k as usize {
        reader.stores.resize(k as usize + 1, None);
      }
      reader.scan_records(&store, k as u16, BUCKET_HEADER);
      reader.stores[k as usize] = Some(store);
    }
    (!reader.stores.is_empty()).then_some(reader)
  }

  /// Load the TOC and map every bucket it names. Returns `None` on ANY inconsistency —
  /// bad header, missing bucket file, byte-length mismatch — and the caller falls back to
  /// the recovery scan; a TOC is never half-trusted.
  fn load_toc(&mut self, dir: &Path) -> Option<()> {
    let bytes = fs::read(dir.join(PACK_TOC)).ok()?;
    if bytes.len() < TOC_HEADER || &bytes[0..4] != TOC_MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != BUCKET_VERSION {
      return None;
    }
    let buckets = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    if buckets == 0 || buckets > BUCKET_MAX as usize {
      return None;
    }
    let total = u64::from_le_bytes(bytes[12..20].try_into().ok()?) as usize;
    let mut meta = Vec::with_capacity(buckets);
    for k in 0..buckets {
      let at = TOC_HEADER + TOC_ROW * k;
      let row = bytes.get(at..at + TOC_ROW)?;
      meta.push(BucketMeta {
        entries: u32::from_le_bytes(row[0..4].try_into().ok()?),
        len: u64::from_le_bytes(row[4..12].try_into().ok()?),
        digest: u64::from_le_bytes(row[12..20].try_into().ok()?),
      });
    }
    let mut stores = Vec::with_capacity(buckets);
    for (k, row) in meta.iter().enumerate() {
      let path = dir.join(PACK_DIR).join(format!("{k:04}.pack"));
      if fs::metadata(&path).ok()?.len() != row.len {
        return None; // bucket file from a different publish than this TOC
      }
      stores.push(Some(Self::map_store(&path)?));
    }
    // Slot table: bucket-major, path-sorted within buckets; bucket implicit via row counts.
    let mut index = PrehashedMap::with_capacity_and_hasher(total, Default::default());
    let mut overflow = Vec::new();
    let mut at = TOC_HEADER + TOC_ROW * buckets;
    for (k, row) in meta.iter().enumerate() {
      let store_len = stores[k].as_ref().map(|s| s.as_bytes().len()).unwrap_or(0);
      for _ in 0..row.entries {
        let path_len = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize;
        let path = std::str::from_utf8(bytes.get(at + 4..at + 4 + path_len)?).ok()?;
        let off_at = at + 4 + path_len;
        let off = u64::from_le_bytes(bytes.get(off_at..off_at + 8)?.try_into().ok()?);
        let len = u32::from_le_bytes(bytes.get(off_at + 8..off_at + 12)?.try_into().ok()?);
        if off as usize + len as usize > store_len {
          return None;
        }
        let slot = Slot {
          path_src: PathSrc::Sidecar,
          bucket: k as u16,
          path_off: (at + 4) as u64,
          path_len: path_len as u32,
          body_off: off,
          body_len: len,
        };
        let hash = xxhash_rust::xxh3::xxh3_64(path.as_bytes());
        // Canonical TOCs carry unique paths; same-hash residents go to overflow.
        match index.entry(hash) {
          std::collections::hash_map::Entry::Vacant(slot_entry) => {
            slot_entry.insert(slot);
          }
          std::collections::hash_map::Entry::Occupied(_) => overflow.push((hash, slot)),
        }
        at = off_at + 12;
      }
    }
    self.sidecar = bytes;
    self.index = index;
    self.overflow = overflow;
    self.stores = stores;
    self.meta = Some(meta);
    Some(())
  }

  /// Parse the flat sidecar into slots referencing its retained bytes. Returns the covered
  /// length on success; on any inconsistency the whole sidecar is discarded (recovery scan
  /// takes over), never half-trusted.
  fn load_sidecar(&mut self, path: &Path, pack_len: usize) -> Option<usize> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 24 || &bytes[0..4] != IDX_MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PACK_VERSION {
      return None;
    }
    let covered = u64::from_le_bytes(bytes[8..16].try_into().ok()?) as usize;
    if covered > pack_len {
      return None; // sidecar from a different pack generation
    }
    let count = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
    let mut index = PrehashedMap::with_capacity_and_hasher(count, Default::default());
    let mut overflow = Vec::new();
    let mut at = 24usize;
    for _ in 0..count {
      let path_len = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize;
      let path = std::str::from_utf8(bytes.get(at + 4..at + 4 + path_len)?).ok()?;
      let off_at = at + 4 + path_len;
      let off = u64::from_le_bytes(bytes.get(off_at..off_at + 8)?.try_into().ok()?);
      let len = u32::from_le_bytes(bytes.get(off_at + 8..off_at + 12)?.try_into().ok()?);
      if off as usize + len as usize > pack_len {
        return None;
      }
      let slot = Slot {
        path_src: PathSrc::Sidecar,
        bucket: 0,
        path_off: (at + 4) as u64,
        path_len: path_len as u32,
        body_off: off,
        body_len: len,
      };
      let hash = xxhash_rust::xxh3::xxh3_64(path.as_bytes());
      // Canonical sidecars carry unique paths; same-hash residents go to overflow.
      match index.entry(hash) {
        std::collections::hash_map::Entry::Vacant(slot_entry) => {
          slot_entry.insert(slot);
        }
        std::collections::hash_map::Entry::Occupied(_) => overflow.push((hash, slot)),
      }
      at = off_at + 12;
    }
    self.sidecar = bytes;
    self.index = index;
    self.overflow = overflow;
    Some(covered)
  }

  fn bucket_bytes(&self, bucket: u16) -> &[u8] {
    self
      .stores
      .get(bucket as usize)
      .and_then(|s| s.as_ref())
      .map(|s| s.as_bytes())
      .unwrap_or(&[])
  }

  fn path_bytes(&self, slot: &Slot) -> &[u8] {
    let (start, end) = (slot.path_off as usize, (slot.path_off + slot.path_len as u64) as usize);
    match slot.path_src {
      PathSrc::Sidecar => self.sidecar.get(start..end).unwrap_or(&[]),
      PathSrc::Pack => self.bucket_bytes(slot.bucket).get(start..end).unwrap_or(&[]),
    }
  }

  /// Insert (recovery scan): replace an existing same-path slot wherever it lives, else
  /// claim the primary map slot or overflow. Runs only for records past the sidecar's
  /// covered length (a handful after a kill; whole files only when the sidecar/TOC is
  /// gone), so the owned needle allocation is off the common open path.
  fn insert(&mut self, hash: u64, slot: Slot) {
    let Some(&existing) = self.index.get(&hash) else {
      self.index.insert(hash, slot);
      return;
    };
    let needle = self.path_bytes(&slot).to_vec();
    if self.path_bytes(&existing) == needle.as_slice() {
      self.index.insert(hash, slot);
      return;
    }
    if let Some(i) = (0..self.overflow.len())
      .find(|&i| self.overflow[i].0 == hash && self.path_bytes(&self.overflow[i].1) == needle)
    {
      self.overflow[i].1 = slot;
      return;
    }
    self.overflow.push((hash, slot));
  }

  /// The stored-key spelling of a caller's path: bucketed packs store tree-relative
  /// spellings, so an absolute path is stripped against the reader's root — the single
  /// conversion point on the read side.
  pub fn stored_key<'a>(&self, path: &'a str) -> &'a str {
    match (&self.root, self.relative_keys) {
      (Some(root), true) => tree_relative(path, root),
      _ => path,
    }
  }

  fn lookup(&self, path: &str) -> Option<&Slot> {
    let path = self.stored_key(path);
    let hash = xxhash_rust::xxh3::xxh3_64(path.as_bytes());
    if let Some(slot) = self.index.get(&hash) {
      if self.path_bytes(slot) == path.as_bytes() {
        return Some(slot);
      }
    }
    self
      .overflow
      .iter()
      .find(|(h, slot)| *h == hash && self.path_bytes(slot) == path.as_bytes())
      .map(|(_, slot)| slot)
  }

  fn body(&self, slot: &Slot) -> Option<&[u8]> {
    self
      .bucket_bytes(slot.bucket)
      .get(slot.body_off as usize..(slot.body_off + slot.body_len as u64) as usize)
  }

  /// The cached product bytes for `path`, if packed. Decode + stamp validation stay the
  /// caller's job — exactly as with a loose file's bytes.
  pub fn get(&self, path: &str) -> Option<&[u8]> {
    self.body(self.lookup(path)?)
  }

  fn entry(&self, path: &str) -> Option<Entry> {
    self.lookup(path).map(|slot| (slot.body_off, slot.body_len))
  }

  /// The `(bucket, file offset, length)` of `path`'s product body — the positioned-patch
  /// handle the stamp-only commit cutoff uses (product stamp bytes sit at fixed offsets
  /// inside the body). Bucket is 0 for the flat layout; [`bucket_file_name`] names the
  /// file to patch, [`PackReader::is_bucketed`] says which layout this is.
  pub fn body_locus(&self, path: &str) -> Option<(u32, u64, u32)> {
    self
      .lookup(path)
      .map(|slot| (u32::from(slot.bucket), slot.body_off, slot.body_len))
  }

  /// Whether this reader mapped the bucketed layout.
  pub fn is_bucketed(&self) -> bool {
    self.relative_keys
  }

  /// This reader with its stripping root replaced — for callers that must open first and
  /// derive the root from the generation's own manifest (query surfaces handed only an
  /// index directory). A rootless bucketed reader still answers exact stored-key lookups;
  /// it never guesses at absolute ones (a suffix walk could byte-verify against a
  /// same-suffix twin and serve the wrong product).
  pub fn with_root(mut self, root: Option<String>) -> Self {
    self.root = root;
    self
  }

  /// The number of buckets actually mapped (1 for the flat layout).
  pub fn loaded_buckets(&self) -> u32 {
    self.stores.len() as u32
  }

  /// The number of live entries this reader serves.
  pub fn live_entries(&self) -> usize {
    self.index.len() + self.overflow.len()
  }

  /// Per-bucket TOC rows, when this pack was loaded through a consistent TOC.
  pub fn bucket_meta(&self) -> Option<&[BucketMeta]> {
    self.meta.as_deref()
  }

  /// The canonical tree root this reader strips absolute paths against, if it has one.
  pub fn root(&self) -> Option<&str> {
    self.root.as_deref()
  }

  /// One bucket's live `(stored path, product bytes)` pairs, path-sorted — the text tier
  /// builds a bucket's postings from exactly this set (bucketed layout; the flat layout
  /// has one bucket, 0).
  pub fn bucket_entries(&self, bucket: u32) -> Vec<(&str, &[u8])> {
    let Ok(bucket) = u16::try_from(bucket) else {
      return Vec::new();
    };
    self
      .bucket_slots(bucket)
      .into_iter()
      .filter_map(|(path, off, len)| {
        let body = self
          .bucket_bytes(bucket)
          .get(off as usize..(off + len as u64) as usize)?;
        Some((path, body))
      })
      .collect()
  }

  /// Every packed `(stored path, product bytes)` pair, in unspecified order — whole-bank
  /// sweeps (coverage overviews) sort their own results. Bucketed packs yield
  /// tree-relative spellings. Bytes are the raw cached product; decode and stamp
  /// validation stay the caller's job.
  pub fn entries(&self) -> impl Iterator<Item = (&str, &[u8])> {
    self
      .index
      .values()
      .chain(self.overflow.iter().map(|(_, slot)| slot))
      .filter_map(|slot| {
        let path = std::str::from_utf8(self.path_bytes(slot)).ok()?;
        Some((path, self.body(slot)?))
      })
  }

  /// One bucket's live `(tree-relative path, body span)` set, path-sorted — what the
  /// writer's hard-link carry emits into the new TOC (offsets in an identical file are
  /// identical, so these ARE the rewrite's slots).
  fn bucket_slots(&self, bucket: u16) -> Vec<(&str, u64, u32)> {
    let mut rows: Vec<(&str, u64, u32)> = self
      .index
      .values()
      .chain(self.overflow.iter().map(|(_, slot)| slot))
      .filter(|slot| slot.bucket == bucket)
      .filter_map(|slot| {
        let path = std::str::from_utf8(self.path_bytes(slot)).ok()?;
        Some((path, slot.body_off, slot.body_len))
      })
      .collect();
    rows.sort_unstable_by(|a, b| a.0.cmp(b.0));
    rows
  }
}

/// One message from the extraction pipeline to the pack thread: a freshly encoded product
/// (new parse, or a loose file being consolidated). Products replayed straight from the
/// pack send **nothing** — their entries are carried into the new sidecar in bulk at
/// [`PackWriter::finish`], from the live path set. At kernel scale the per-file reuse
/// message was 72k sends against one channel; the profile showed every worker blocked on it.
pub struct PackMsg {
  pub path: String,
  pub body: Vec<u8>,
}

/// Worker-side handle to the pack's buffer pool: freshly-encoded bodies travel to the
/// spool thread, which hands the emptied buffers back here — a fresh parse then starts
/// from a warm, right-sized buffer instead of walking a file-sized doubling ladder
/// (ledger: the encode-buffer regrow was a top-five realloc site and gigabytes of the
/// stream phase's churn). Bounded on both axes: the channel keeps at most 64 spare
/// buffers, and buffers over 8 MiB are dropped at the recycle point — retaining a
/// giant's buffer costs more resident memory than the giant's rare regrow costs churn.
#[derive(Clone)]
pub struct PackBufPool {
  tx: crossbeam_channel::Sender<Vec<u8>>,
  rx: crossbeam_channel::Receiver<Vec<u8>>,
}

fn pool_spares() -> usize {
  let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
  (cores * 8).clamp(64, 256)
}

fn pack_channel_cap() -> usize {
  let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
  (cores * 128).clamp(1024, 4096)
}

fn pack_wave_width() -> usize {
  std::thread::available_parallelism()
    .map_or(4, |n| n.get())
    .clamp(1, 64)
}

const POOL_MAX_BUF: usize = 8 << 20;

impl PackBufPool {
  fn new() -> Self {
    let (tx, rx) = crossbeam_channel::bounded(pool_spares());
    Self { tx, rx }
  }

  /// An empty buffer, warm when a spare exists.
  pub fn grab(&self) -> Vec<u8> {
    self.rx.try_recv().unwrap_or_default()
  }

  /// Return a spent buffer (cleared here; dropped when oversized or the pool is full).
  pub fn give(&self, mut buf: Vec<u8>) {
    if buf.capacity() > POOL_MAX_BUF {
      return;
    }
    buf.clear();
    let _ = self.tx.try_send(buf);
  }
}

/// The post-`sink` half of a [`PackWriter`]: everything `finish` needs once the append
/// channel is dropped.
struct FinishState {
  dir: PathBuf,
  rx: crossbeam_channel::Receiver<PackMsg>,
  pool: PackBufPool,
  reader: Option<Arc<PackReader>>,
}

/// Where one canonical entry's body currently lives: freshly appended to this run's spool
/// (an offset into the local file), or carried from the prior generation's pack (fetched by
/// path through its mapped [`PackReader`]).
enum BodySource {
  Appended(Entry),
  Reused,
}

/// A writer that streams every byte through an xxh3 as it goes to disk — the per-bucket
/// digest column comes for free with the write pass instead of a second read.
struct HashingWriter<W: Write> {
  inner: W,
  hash: xxhash_rust::xxh3::Xxh3,
  written: u64,
}

impl<W: Write> HashingWriter<W> {
  fn new(inner: W) -> Self {
    Self {
      inner,
      hash: xxhash_rust::xxh3::Xxh3::new(),
      written: 0,
    }
  }
}

impl<W: Write> Write for HashingWriter<W> {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    let n = self.inner.write(buf)?;
    self.hash.update(&buf[..n]);
    self.written += n as u64;
    Ok(n)
  }
  fn flush(&mut self) -> io::Result<()> {
    self.inner.flush()
  }
}

/// Write side: builds **this run's** pack in `dir` (a staging/new-generation directory) —
/// never mutating the prior generation's pack, which is only *read* through `reader`. Feed it
/// with [`PackWriter::sink`] clones from any thread; call [`PackWriter::finish`] after the
/// pipeline ends to publish the canonical pack + sidecar.
pub struct PackWriter {
  dir: PathBuf,
  rx: crossbeam_channel::Receiver<PackMsg>,
  tx: crossbeam_channel::Sender<PackMsg>,
  pool: PackBufPool,
  reader: Option<Arc<PackReader>>,
  /// The canonical tree root — the bucketed format's absolute→tree-relative conversion
  /// point. Required by [`PackFormat::Bucketed`]; ignored by the flat writer.
  root: Option<String>,
  format: PackFormat,
}

impl PackWriter {
  pub fn new(
    dir: &Path,
    reader: Option<Arc<PackReader>>,
    root: Option<String>,
    format: PackFormat,
  ) -> Self {
    let (tx, rx) = crossbeam_channel::bounded(pack_channel_cap());
    Self {
      dir: dir.to_path_buf(),
      rx,
      tx,
      pool: PackBufPool::new(),
      reader,
      root,
      format,
    }
  }

  /// The buffer pool paired with this writer's spool (see [`PackBufPool`]).
  pub fn buf_pool(&self) -> PackBufPool {
    self.pool.clone()
  }

  /// A clone of the append channel. `finish(self)` consumes the writer, so sink-after-finish
  /// is unrepresentable — the type system carries the contract the old `Option` + expect
  /// merely asserted.
  pub fn sink(&self) -> crossbeam_channel::Sender<PackMsg> {
    self.tx.clone()
  }

  /// Drain every append (streamed to disk as it arrives — bounded memory), carry entries for
  /// every path in `live` that was not re-appended from the prior generation's pack, then
  /// publish the **canonical** pack (a pure function of the `(path, body)` set) plus its
  /// sidecar/TOC, via `.tmp` + rename. The prior pack is never touched: reused bodies are
  /// copied out of `reader`'s mapping — or, in the bucketed layout, whole unchanged bucket
  /// files are hard-linked — so the previous generation stays complete for any reader still
  /// holding it. Call only after every [`PackWriter::sink`] clone is dropped.
  pub fn finish(self, live: impl IntoIterator<Item = String>) -> io::Result<()> {
    let PackWriter { dir, rx, tx, pool, reader, root, format } = self;
    let this = FinishState { dir, rx, pool, reader };
    drop(tx);
    match format {
      PackFormat::Flat => this.finish_flat(live),
      PackFormat::Bucketed => {
        let Some(root) = root else {
          return Err(io::Error::other(
            "bucketed pack publish requires the canonical tree root",
          ));
        };
        let live_paths: Vec<String> = live.into_iter().collect();
        if live_paths.is_empty() {
          this.finish_bucketed_unseeded(&root)
        } else {
          this.finish_bucketed_direct(live_paths, &root)
        }
      }
    }
  }
}

/// Write one length-prefixed pack record (`[path_len][path][body_len][body]`) and return
/// `(body_at, new_at)`.
fn write_pack_record<W: Write>(
  out: &mut W,
  at: u64,
  key: &str,
  body: &[u8],
) -> io::Result<(u64, u64)> {
  out.write_all(&(key.len() as u32).to_le_bytes())?;
  out.write_all(key.as_bytes())?;
  out.write_all(&(body.len() as u32).to_le_bytes())?;
  out.write_all(body)?;
  let body_at = at + 4 + key.len() as u64 + 4;
  Ok((body_at, body_at + body.len() as u64))
}

fn open_bucket_out(
  path: &Path,
  bucket_idx: u32,
) -> io::Result<HashingWriter<BufWriter<fs::File>>> {
  let file = fs::File::create(path)?;
  let mut out = HashingWriter::new(BufWriter::with_capacity(512 << 10, file));
  out.write_all(BUCKET_MAGIC)?;
  out.write_all(&BUCKET_VERSION.to_le_bytes())?;
  out.write_all(&bucket_idx.to_le_bytes())?;
  Ok(out)
}

fn is_fd_exhausted(err: &io::Error) -> bool {
  #[cfg(unix)]
  {
    matches!(err.raw_os_error(), Some(24 | 23)) // EMFILE (24), ENFILE (23)
  }
  #[cfg(not(unix))]
  {
    let _ = err;
    false
  }
}

impl FinishState {
  /// Legacy flat (v1) drain + canonical publish (kept for `VORPAL_FORMAT=flat`).
  fn finish_flat(self, live: impl IntoIterator<Item = String>) -> io::Result<()> {
    // Fresh spool for this run's appended records (magic + version header first). A side
    // file, not `products.pack` itself: the reader may be mapping a same-named prior pack in
    // this very directory (legacy flat layout, tests), and truncating it in place would
    // clobber the bodies reuse is about to copy. The canonical pack lands via tmp + rename at
    // the end, so `products.pack` is only ever a complete prior pack or a complete new one.
    let spool_path = self.dir.join("products.pack.spool");
    let mut file = fs::File::create(&spool_path)?;
    file.write_all(PACK_MAGIC)?;
    file.write_all(&PACK_VERSION.to_le_bytes())?;
    let mut at = 8u64;
    let mut out = BufWriter::with_capacity(1 << 20, file);

    let mut entries: Vec<(String, BodySource)> = Vec::new();
    let mut appended: std::collections::HashSet<Box<str>> = std::collections::HashSet::new();
    while let Ok(PackMsg { path, body }) = self.rx.recv() {
      let (body_at, next_at) = write_pack_record(&mut out, at, &path, &body)?;
      appended.insert(path.as_str().into());
      let body_len = body.len();
      // Spent body back to the workers' warm-buffer pool.
      self.pool.give(body);
      entries.push((path, BodySource::Appended((body_at, body_len as u32))));
      at = next_at;
    }
    out.flush()?;
    drop(out);
    if let Some(reader) = &self.reader {
      for path in live {
        if !appended.contains(path.as_str()) && reader.entry(&path).is_some() {
          entries.push((path, BodySource::Reused));
        }
      }
    }
    self.publish_flat(entries, &spool_path)
  }

  /// Bucketed (v2) publish when the caller supplied no `live` path list (e.g., unit tests
  /// feeding small sets directly through the sink). Buffers in RAM up to 64 MiB and writes
  /// buckets in parallel waves without touching a giant monolithic spool file for small sets;
  /// falls back to a temp spool only if unseeded appends exceed 64 MiB.
  fn finish_bucketed_unseeded(self, root: &str) -> io::Result<()> {
    const RAM_CAP: usize = 64 << 20;
    let mut ram_entries: Vec<(String, Vec<u8>)> = Vec::new();
    let mut ram_bytes = 0usize;
    let mut spool: Option<(PathBuf, BufWriter<fs::File>, u64)> = None;
    let mut spool_entries: Vec<(String, BodySource)> = Vec::new();

    while let Ok(PackMsg { path, body }) = self.rx.recv() {
      if spool.is_none() && ram_bytes + body.len() <= RAM_CAP {
        ram_bytes += body.len();
        ram_entries.push((path, body));
        continue;
      }
      if spool.is_none() {
        let spool_path = self.dir.join("products.pack.spool");
        let mut file = fs::File::create(&spool_path)?;
        file.write_all(PACK_MAGIC)?;
        file.write_all(&PACK_VERSION.to_le_bytes())?;
        let mut out = BufWriter::with_capacity(1 << 20, file);
        let mut at = 8u64;
        for (p, b) in ram_entries.drain(..) {
          let (body_at, next_at) = write_pack_record(&mut out, at, &p, &b)?;
          let len = b.len() as u32;
          self.pool.give(b);
          spool_entries.push((p, BodySource::Appended((body_at, len))));
          at = next_at;
        }
        spool = Some((spool_path, out, at));
      }
      let (_, out, at) = spool.as_mut().expect("initialized above");
      let (body_at, next_at) = write_pack_record(out, *at, &path, &body)?;
      let len = body.len() as u32;
      self.pool.give(body);
      spool_entries.push((path, BodySource::Appended((body_at, len))));
      *at = next_at;
    }

    if let Some((spool_path, mut out, _)) = spool {
      out.flush()?;
      drop(out);
      return self.publish_bucketed(spool_entries, &spool_path, root);
    }

    // Pure in-RAM parallel bucketed publish (zero spool I/O!).
    use rayon::prelude::*;
    let buckets = bucket_count_effective(ram_entries.len());
    let products = self.dir.join(PACK_DIR);
    fs::create_dir_all(&products)?;
    let mut by_bucket: Vec<Vec<(String, Vec<u8>)>> = (0..buckets).map(|_| Vec::new()).collect();
    for (path, body) in ram_entries {
      let rel = tree_relative(&path, root).to_string();
      let k = bucket_of(&rel, buckets) as usize;
      by_bucket[k].push((rel, body));
    }
    type BucketSlots = Vec<(String, u64, u32)>;
    type BucketItems = Vec<(String, Vec<u8>)>;
    let wave = pack_wave_width();
    let mut toc_rows: Vec<BucketMeta> = Vec::with_capacity(buckets as usize);
    let mut slots: BucketSlots = Vec::new();
    let mut iter = by_bucket.into_iter().enumerate();
    loop {
      let chunk: Vec<(usize, BucketItems)> = iter.by_ref().take(wave).collect();
      if chunk.is_empty() {
        break;
      }
      let built: io::Result<Vec<(BucketMeta, BucketSlots)>> = chunk
        .into_par_iter()
        .map(|(k, mut items)| {
          items.sort_unstable_by(|a, b| a.0.cmp(&b.0));
          let tmp = products.join(format!("{k:04}.pack.tmp"));
          let mut out = open_bucket_out(&tmp, k as u32)?;
          let mut at = BUCKET_HEADER as u64;
          let mut bucket_slots = Vec::with_capacity(items.len());
          for (rel, body) in items {
            let (body_at, next_at) = write_pack_record(&mut out, at, &rel, &body)?;
            bucket_slots.push((rel, body_at, body.len() as u32));
            at = next_at;
            self.pool.give(body);
          }
          out.flush()?;
          let digest = out.hash.digest();
          let written = out.written;
          drop(out);
          fs::rename(&tmp, products.join(format!("{k:04}.pack")))?;
          Ok((
            BucketMeta {
              entries: bucket_slots.len() as u32,
              len: written,
              digest,
            },
            bucket_slots,
          ))
        })
        .collect();
      for (meta, bucket_slots) in built? {
        toc_rows.push(meta);
        slots.extend(bucket_slots);
      }
    }
    self.write_bucketed_toc(&products, buckets, &toc_rows, &slots)
  }

  /// Zero-spool parallel direct-to-bucket streaming publish (production cold AND incremental
  /// path): because `live_paths` is known up front and canonical order is bucket-local path
  /// order, buckets are partitioned across independent bucket-writer threads (`no-shared-writes`),
  /// each hashing (`xxh3`) and writing its own `products/{k:04}.pack.tmp` concurrently without
  /// cross-bucket contention.
  ///
  /// Out-of-order arrivals (worker jitter, LPT heavy files, or incremental re-parses mixed
  /// with reused entries) buffer in hardware-scaled bounded RAM per bucket/shard and spill
  /// only extreme overflow to per-bucket `.stage` files. Unchanged buckets with zero appends
  /// hard-link straight from `prior` with zero I/O.
  fn finish_bucketed_direct(self, live_paths: Vec<String>, root: &str) -> io::Result<()> {
    use rayon::prelude::*;

    const MAX_OPEN_OUT_FDS: usize = 64;
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let bucket_pending_cap = (cores * (2 << 20)).clamp(16 << 20, 64 << 20);
    let total_pending_cap = (cores * (16 << 20)).clamp(64 << 20, 256 << 20);

    struct DirectBucket {
      bucket_idx: u32,
      /// Canonical sorted `(rel, abs)` paths expected in this bucket.
      expected: Vec<(String, String)>,
      /// Whether `expected[idx]` was freshly appended on `rx`.
      appended: Vec<bool>,
      appended_count: usize,
      /// Next index in `expected` to stream directly into `out`.
      next_idx: usize,
      /// Lowest index spilled to `stage_path` (`usize::MAX` if none). Direct prefix
      /// streaming never advances past `min_staged_idx`.
      min_staged_idx: usize,
      pending_ram: std::collections::BTreeMap<usize, Vec<u8>>,
      pending_ram_bytes: usize,
      stage_path: Option<PathBuf>,
      stage_at: u64,
      stage_entries: Vec<(usize, u64, u32)>,
      out_path: PathBuf,
      out: Option<HashingWriter<BufWriter<fs::File>>>,
      out_at: u64,
      slots: Vec<(String, u64, u32)>,
      finalized: Option<BucketMeta>,
    }

    impl DirectBucket {
      fn spill_pending_to_stage(
        &mut self,
        products: &Path,
        pool: &PackBufPool,
        total_pending_ram: &mut usize,
      ) -> io::Result<()> {
        if self.pending_ram.is_empty() {
          return Ok(());
        }
        let stage_path = self
          .stage_path
          .get_or_insert_with(|| products.join(format!("{:04}.stage", self.bucket_idx)))
          .clone();
        let file = fs::OpenOptions::new()
          .create(true)
          .append(true)
          .open(&stage_path)?;
        let mut out = BufWriter::with_capacity(256 << 10, file);
        let pending = std::mem::take(&mut self.pending_ram);
        for (idx, body) in pending {
          let off = self.stage_at;
          out.write_all(&body)?;
          let len = body.len() as u32;
          self.stage_at += body.len() as u64;
          self.stage_entries.push((idx, off, len));
          if idx < self.min_staged_idx {
            self.min_staged_idx = idx;
          }
          pool.give(body);
        }
        out.flush()?;
        drop(out);
        *total_pending_ram = total_pending_ram.saturating_sub(self.pending_ram_bytes);
        self.pending_ram_bytes = 0;
        Ok(())
      }

      fn write_next_direct(
        &mut self,
        body: Vec<u8>,
        pool: &PackBufPool,
        open_out_fds: &mut usize,
        max_open_fds: usize,
      ) -> io::Result<Option<Vec<u8>>> {
        if self.out.is_none() {
          if *open_out_fds >= max_open_fds {
            return Ok(Some(body));
          }
          match open_bucket_out(&self.out_path, self.bucket_idx) {
            Ok(writer) => {
              self.out = Some(writer);
              self.out_at = BUCKET_HEADER as u64;
              *open_out_fds += 1;
            }
            Err(err) if is_fd_exhausted(&err) => {
              return Ok(Some(body));
            }
            Err(err) => return Err(err),
          }
        }
        let rel = &self.expected[self.next_idx].0;
        let out = self.out.as_mut().expect("opened above");
        let (body_at, next_at) = write_pack_record(out, self.out_at, rel, &body)?;
        self.out_at = next_at;
        self.slots.push((rel.clone(), body_at, body.len() as u32));
        pool.give(body);
        self.next_idx += 1;
        Ok(None)
      }

      fn try_finalize_complete(
        &mut self,
        products: &Path,
        open_out_fds: &mut usize,
      ) -> io::Result<()> {
        if self.next_idx == self.expected.len()
          && self.stage_entries.is_empty()
          && self.pending_ram.is_empty()
        {
          if let Some(mut out) = self.out.take() {
            out.flush()?;
            let digest = out.hash.digest();
            let written = out.written;
            drop(out);
            *open_out_fds = open_out_fds.saturating_sub(1);
            fs::rename(&self.out_path, products.join(format!("{:04}.pack", self.bucket_idx)))?;
            self.finalized = Some(BucketMeta {
              entries: self.slots.len() as u32,
              len: written,
              digest,
            });
          }
        }
        Ok(())
      }
    }

    let provisional_buckets = bucket_count_effective(live_paths.len());
    let products = self.dir.join(PACK_DIR);
    fs::create_dir_all(&products)?;

    let mut per_bucket_paths: Vec<Vec<(String, String)>> =
      (0..provisional_buckets).map(|_| Vec::new()).collect();
    for abs in live_paths {
      let rel = tree_relative(&abs, root).to_string();
      let k = bucket_of(&rel, provisional_buckets) as usize;
      per_bucket_paths[k].push((rel, abs));
    }
    let shard_workers = (cores / 4)
      .clamp(1, 6)
      .min(provisional_buckets as usize)
      .max(1);
    let shard_pending_cap = total_pending_cap.div_ceil(shard_workers);
    let shard_max_open_fds = (MAX_OPEN_OUT_FDS / shard_workers).max(4);
    let mut shard_buckets: Vec<Vec<DirectBucket>> =
      (0..shard_workers).map(|_| Vec::new()).collect();
    for (k, mut expected) in per_bucket_paths.into_iter().enumerate() {
      // Manifest entries arrive path-sorted; skip O(N log N) sort when already strictly ascending.
      if !expected.windows(2).all(|w| w[0].0 < w[1].0) {
        expected.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        expected.dedup_by(|a, b| a.0 == b.0);
      }
      let len = expected.len();
      shard_buckets[k % shard_workers].push(DirectBucket {
        bucket_idx: k as u32,
        expected,
        appended: vec![false; len],
        appended_count: 0,
        next_idx: 0,
        min_staged_idx: usize::MAX,
        pending_ram: std::collections::BTreeMap::new(),
        pending_ram_bytes: 0,
        stage_path: None,
        stage_at: 0,
        stage_entries: Vec::new(),
        out_path: products.join(format!("{k:04}.pack.tmp")),
        out: None,
        out_at: BUCKET_HEADER as u64,
        slots: Vec::with_capacity(len),
        finalized: None,
      });
    }

    let (shard_txs, shard_rxs): (Vec<_>, Vec<_>) = (0..shard_workers)
      .map(|_| crossbeam_channel::bounded::<(usize, String, Vec<u8>)>(512))
      .unzip();

    type UnexpectedMsgs = Vec<(String, Vec<u8>)>;
    type ShardDirectOut = (Vec<DirectBucket>, UnexpectedMsgs);

    let (mut buckets, unexpected) = std::thread::scope(
      |scope| -> io::Result<ShardDirectOut> {
        let products_ref = &products;
        let pool_ref = &self.pool;
        let handles: Vec<_> = shard_buckets
          .into_iter()
          .zip(shard_rxs)
          .map(|(mut my_buckets, rx)| {
            scope.spawn(
              move || -> io::Result<ShardDirectOut> {
                let mut local_pending_ram = 0usize;
                let mut local_open_fds = 0usize;
                let mut local_unexpected: UnexpectedMsgs = Vec::new();
                while let Ok((local_idx, path, body)) = rx.recv() {
                  let rel = tree_relative(&path, root);
                  let bucket = &mut my_buckets[local_idx];
                  // Bucket-major stream arrivals hit `next_idx` on the first comparison.
                  let idx_res = if bucket
                    .expected
                    .get(bucket.next_idx)
                    .is_some_and(|(r, _)| r.as_str() == rel)
                  {
                    Ok(bucket.next_idx)
                  } else {
                    bucket.expected.binary_search_by(|(r, _)| r.as_str().cmp(rel))
                  };
                  let Ok(idx) = idx_res else {
                    local_unexpected.push((path, body));
                    continue;
                  };
                  if !bucket.appended[idx] {
                    bucket.appended[idx] = true;
                    bucket.appended_count += 1;
                  } else if idx < bucket.next_idx {
                    pool_ref.give(body);
                    continue;
                  }
                  if idx == bucket.next_idx && bucket.next_idx < bucket.min_staged_idx {
                    match bucket.write_next_direct(
                      body,
                      pool_ref,
                      &mut local_open_fds,
                      shard_max_open_fds,
                    )? {
                      None => {
                        while bucket.next_idx < bucket.min_staged_idx {
                          let Some(next_body) = bucket.pending_ram.remove(&bucket.next_idx) else {
                            break;
                          };
                          let len = next_body.len();
                          bucket.pending_ram_bytes -= len;
                          local_pending_ram -= len;
                          if let Some(returned) = bucket.write_next_direct(
                            next_body,
                            pool_ref,
                            &mut local_open_fds,
                            shard_max_open_fds,
                          )? {
                            let rlen = returned.len();
                            bucket.pending_ram.insert(bucket.next_idx, returned);
                            bucket.pending_ram_bytes += rlen;
                            local_pending_ram += rlen;
                            break;
                          }
                        }
                        bucket.try_finalize_complete(products_ref, &mut local_open_fds)?;
                        continue;
                      }
                      Some(returned) => {
                        let len = returned.len();
                        if let Some(old) = bucket.pending_ram.insert(idx, returned) {
                          bucket.pending_ram_bytes -= old.len();
                          local_pending_ram -= old.len();
                          pool_ref.give(old);
                        }
                        bucket.pending_ram_bytes += len;
                        local_pending_ram += len;
                      }
                    }
                  } else {
                    let len = body.len();
                    if let Some(old) = bucket.pending_ram.insert(idx, body) {
                      bucket.pending_ram_bytes -= old.len();
                      local_pending_ram -= old.len();
                      pool_ref.give(old);
                    }
                    bucket.pending_ram_bytes += len;
                    local_pending_ram += len;
                  }

                  if my_buckets[local_idx].pending_ram_bytes > bucket_pending_cap {
                    my_buckets[local_idx].spill_pending_to_stage(
                      products_ref,
                      pool_ref,
                      &mut local_pending_ram,
                    )?;
                  }
                  while local_pending_ram > shard_pending_cap {
                    let Some((victim, _)) = my_buckets
                      .iter()
                      .enumerate()
                      .max_by_key(|(_, b)| b.pending_ram_bytes)
                      .filter(|(_, b)| b.pending_ram_bytes > 0)
                    else {
                      break;
                    };
                    my_buckets[victim].spill_pending_to_stage(
                      products_ref,
                      pool_ref,
                      &mut local_pending_ram,
                    )?;
                  }
                }
                Ok((my_buckets, local_unexpected))
              },
            )
          })
          .collect();

        // Thin dispatcher: computes bucket id only; all hashing, ordering, and file I/O
        // runs concurrently across independent bucket-writer threads.
        while let Ok(PackMsg { path, body }) = self.rx.recv() {
          let k = {
            let rel = tree_relative(&path, root);
            bucket_of(rel, provisional_buckets) as usize
          };
          let w = k % shard_workers;
          let local_idx = k / shard_workers;
          if shard_txs[w].send((local_idx, path, body)).is_err() {
            break;
          }
        }
        drop(shard_txs);

        let mut all_buckets: Vec<DirectBucket> = Vec::with_capacity(provisional_buckets as usize);
        let mut all_unexpected: Vec<(String, Vec<u8>)> = Vec::new();
        for handle in handles {
          let (shard_b, shard_u) = handle
            .join()
            .map_err(|_| io::Error::other("pack bucket worker panicked"))??;
          all_buckets.extend(shard_b);
          all_unexpected.extend(shard_u);
        }
        Ok((all_buckets, all_unexpected))
      },
    )?;
    buckets.sort_unstable_by_key(|b| b.bucket_idx);

    // Channel closed: compute the exact final live entry count to verify whether the
    // bucket-count law still selects `provisional_buckets` (true unless skipped files
    // crossed an exact 4096 * 2^p boundary or unexpected paths arrived).
    let reader_ref = self.reader.as_deref();
    let mut final_total = unexpected.len();
    for bucket in &buckets {
      if let Some(meta) = bucket.finalized {
        final_total += meta.entries as usize;
      } else {
        final_total += bucket.slots.len();
        for idx in bucket.next_idx..bucket.expected.len() {
          if bucket.appended[idx]
            || reader_ref.is_some_and(|r| r.entry(&bucket.expected[idx].1).is_some())
          {
            final_total += 1;
          }
        }
      }
    }
    let final_buckets = bucket_count_effective(final_total);

    if !unexpected.is_empty() || final_buckets != provisional_buckets {
      // Rare boundary-crossing fallback: materialize into a temporary spool from our
      // already-written prefixes + pending/stage + prior, then run canonical publish.
      let spool_path = self.dir.join("products.pack.spool");
      let mut spool_file = fs::File::create(&spool_path)?;
      spool_file.write_all(PACK_MAGIC)?;
      spool_file.write_all(&PACK_VERSION.to_le_bytes())?;
      let mut spool_out = BufWriter::with_capacity(1 << 20, spool_file);
      let mut spool_at = 8u64;
      let mut entries: Vec<(String, BodySource)> = Vec::with_capacity(final_total);
      let mut seen_rel: std::collections::HashSet<String> =
        std::collections::HashSet::with_capacity(final_total);

      for (path, body) in unexpected {
        let (body_at, next_at) = write_pack_record(&mut spool_out, spool_at, &path, &body)?;
        let len = body.len() as u32;
        seen_rel.insert(tree_relative(&path, root).to_string());
        self.pool.give(body);
        entries.push((path, BodySource::Appended((body_at, len))));
        spool_at = next_at;
      }

      for mut bucket in buckets {
        // Flush any open partial prefix writer.
        let prefix_path = if bucket.finalized.is_some() {
          Some(products.join(format!("{:04}.pack", bucket.bucket_idx)))
        } else if let Some(mut out) = bucket.out.take() {
          out.flush()?;
          drop(out);
          Some(bucket.out_path.clone())
        } else {
          None
        };
        if let Some(ppath) = prefix_path {
          if let Some(map) = PackReader::map_store(&ppath) {
            let bytes = map.as_bytes();
            for (i, (_, off, len)) in bucket.slots.iter().enumerate() {
              let body = bytes
                .get(*off as usize..(*off + u64::from(*len)) as usize)
                .ok_or_else(|| io::Error::other("repack prefix slice out of bounds"))?;
              let abs = &bucket.expected[i].1;
              let (body_at, next_at) = write_pack_record(&mut spool_out, spool_at, abs, body)?;
              seen_rel.insert(bucket.expected[i].0.clone());
              entries.push((abs.clone(), BodySource::Appended((body_at, *len))));
              spool_at = next_at;
            }
          }
          let _ = fs::remove_file(&ppath);
        }
        let stage_map_store = bucket
          .stage_path
          .as_ref()
          .and_then(|p| PackReader::map_store(p));
        let mut stage_lookup: HashMap<usize, (u64, u32)> =
          HashMap::with_capacity(bucket.stage_entries.len());
        for &(idx, off, len) in &bucket.stage_entries {
          stage_lookup.insert(idx, (off, len));
        }
        for idx in bucket.next_idx..bucket.expected.len() {
          let (rel, abs) = &bucket.expected[idx];
          if let Some(body) = bucket.pending_ram.remove(&idx) {
            let (body_at, next_at) = write_pack_record(&mut spool_out, spool_at, abs, &body)?;
            let len = body.len() as u32;
            seen_rel.insert(rel.clone());
            self.pool.give(body);
            entries.push((abs.clone(), BodySource::Appended((body_at, len))));
            spool_at = next_at;
          } else if let Some(&(off, len)) = stage_lookup.get(&idx) {
            let bytes = stage_map_store
              .as_ref()
              .map(|m| m.as_bytes())
              .ok_or_else(|| io::Error::other("pack stage vanished before repack"))?;
            let body = bytes
              .get(off as usize..(off + u64::from(len)) as usize)
              .ok_or_else(|| io::Error::other("pack stage entry out of bounds"))?;
            let (body_at, next_at) = write_pack_record(&mut spool_out, spool_at, abs, body)?;
            seen_rel.insert(rel.clone());
            entries.push((abs.clone(), BodySource::Appended((body_at, len))));
            spool_at = next_at;
          } else if !seen_rel.contains(rel)
            && reader_ref.is_some_and(|r| r.entry(abs).is_some())
          {
            seen_rel.insert(rel.clone());
            entries.push((abs.clone(), BodySource::Reused));
          }
        }
        drop(stage_map_store);
        if let Some(sp) = bucket.stage_path {
          let _ = fs::remove_file(sp);
        }
      }
      spool_out.flush()?;
      drop(spool_out);
      return self.publish_bucketed(entries, &spool_path, root);
    }

    // Fast path (99.9999% of builds): provisional_buckets == final_buckets!
    // Unchanged buckets hard-link straight from prior; any remaining partially-written or
    // staged buckets finish in parallel waves of 16 (bounded FDs and bounded RAM).
    let prior = self.reader.as_deref().filter(|r| r.is_bucketed());
    let prior_meta: Option<&[BucketMeta]> = prior.and_then(|r| r.bucket_meta());
    let same_dir = prior.is_some_and(|r| {
      match (r.dir.canonicalize(), self.dir.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => r.dir == self.dir,
      }
    });
    let linkable = prior_meta.is_some_and(|m| m.len() as u32 == final_buckets);

    type BucketSlots = Vec<(String, u64, u32)>;
    let wave = pack_wave_width();
    let mut toc_rows: Vec<BucketMeta> = Vec::with_capacity(final_buckets as usize);
    let mut slots: BucketSlots = Vec::with_capacity(final_total);
    let mut iter = buckets.into_iter();
    loop {
      let chunk: Vec<DirectBucket> = iter.by_ref().take(wave).collect();
      if chunk.is_empty() {
        break;
      }
      let finished: io::Result<Vec<(BucketMeta, BucketSlots)>> = chunk
        .into_par_iter()
        .map(|mut bucket| -> io::Result<(BucketMeta, BucketSlots)> {
          if let Some(meta) = bucket.finalized {
            return Ok((meta, bucket.slots));
          }
          let k = bucket.bucket_idx;
          // Hard-link carry: zero appends in this bucket, every live entry present in prior,
          // and count matches prior's TOC row (mine ⊆ prior ∧ |mine| = |prior| ⇒ equal).
          if bucket.appended_count == 0 && linkable {
            let present_reused = bucket
              .expected
              .iter()
              .filter(|(_, abs)| prior.is_some_and(|r| r.entry(abs).is_some()))
              .count();
            if prior_meta.is_some_and(|m| m[k as usize].entries as usize == present_reused) {
              let (reader, meta) = match (prior, prior_meta) {
                (Some(r), Some(m)) => (r, m[k as usize]),
                _ => unreachable!("carry implies a TOC-consistent bucketed prior"),
              };
              let dst = products.join(format!("{k:04}.pack"));
              let src = reader.dir.join(PACK_DIR).join(format!("{k:04}.pack"));
              let linked = if same_dir {
                fs::metadata(&dst).map(|s| s.len() == meta.len).unwrap_or(false)
              } else {
                let _ = fs::remove_file(&dst);
                fs::hard_link(&src, &dst).is_ok()
                  && fs::metadata(&dst).map(|s| s.len() == meta.len).unwrap_or(false)
              };
              if linked {
                let carried_slots = reader
                  .bucket_slots(k as u16)
                  .into_iter()
                  .map(|(p, off, len)| (p.to_string(), off, len))
                  .collect();
                return Ok((meta, carried_slots));
              }
            }
          }

          // Finish writing remaining indices onto `bucket.out` (continuing any already-written
          // canonical prefix with its live HashingWriter state intact!).
          let stage_map_store = bucket
            .stage_path
            .as_ref()
            .and_then(|p| PackReader::map_store(p));
          let mut stage_lookup: HashMap<usize, (u64, u32)> =
            HashMap::with_capacity(bucket.stage_entries.len());
          for &(idx, off, len) in &bucket.stage_entries {
            stage_lookup.insert(idx, (off, len));
          }
          if bucket.out.is_none() {
            bucket.out = Some(open_bucket_out(&bucket.out_path, k)?);
            bucket.out_at = BUCKET_HEADER as u64;
          }
          let out = bucket.out.as_mut().expect("opened above");
          for idx in bucket.next_idx..bucket.expected.len() {
            let (rel, abs) = &bucket.expected[idx];
            if let Some(body) = bucket.pending_ram.remove(&idx) {
              let (body_at, next_at) = write_pack_record(out, bucket.out_at, rel, &body)?;
              bucket.out_at = next_at;
              bucket.slots.push((rel.clone(), body_at, body.len() as u32));
              self.pool.give(body);
            } else if let Some(&(off, len)) = stage_lookup.get(&idx) {
              let bytes = stage_map_store
                .as_ref()
                .map(|m| m.as_bytes())
                .ok_or_else(|| io::Error::other("pack stage vanished before finalize"))?;
              let body = bytes
                .get(off as usize..(off + u64::from(len)) as usize)
                .ok_or_else(|| io::Error::other("pack stage entry out of bounds"))?;
              let (body_at, next_at) = write_pack_record(out, bucket.out_at, rel, body)?;
              bucket.out_at = next_at;
              bucket.slots.push((rel.clone(), body_at, len));
            } else if let Some(body) = reader_ref.and_then(|r| r.get(abs)) {
              let (body_at, next_at) = write_pack_record(out, bucket.out_at, rel, body)?;
              bucket.out_at = next_at;
              bucket.slots.push((rel.clone(), body_at, body.len() as u32));
            }
          }
          out.flush()?;
          let digest = out.hash.digest();
          let written = out.written;
          drop(bucket.out.take());
          drop(stage_map_store);
          if let Some(sp) = bucket.stage_path.take() {
            let _ = fs::remove_file(sp);
          }
          fs::rename(&bucket.out_path, products.join(format!("{k:04}.pack")))?;
          Ok((
            BucketMeta {
              entries: bucket.slots.len() as u32,
              len: written,
              digest,
            },
            bucket.slots,
          ))
        })
        .collect();
      for (meta, bucket_slots) in finished? {
        toc_rows.push(meta);
        slots.extend(bucket_slots);
      }
    }

    self.write_bucketed_toc(&products, final_buckets, &toc_rows, &slots)
  }

  fn write_bucketed_toc(
    &self,
    products: &Path,
    buckets: u32,
    toc_rows: &[BucketMeta],
    slots: &[(String, u64, u32)],
  ) -> io::Result<()> {
    // TOC last — the publish's commit record. Buckets already landed via rename, so a kill
    // here leaves prior TOC + new buckets: open() sees the length mismatch and recovers by
    // record scan, never serving a half-trusted mapping.
    let toc_tmp = self.dir.join("products").join("toc.bin.tmp");
    let mut toc = BufWriter::with_capacity(1 << 20, fs::File::create(&toc_tmp)?);
    toc.write_all(TOC_MAGIC)?;
    toc.write_all(&BUCKET_VERSION.to_le_bytes())?;
    toc.write_all(&buckets.to_le_bytes())?;
    toc.write_all(&(slots.len() as u64).to_le_bytes())?;
    for row in toc_rows {
      toc.write_all(&row.entries.to_le_bytes())?;
      toc.write_all(&row.len.to_le_bytes())?;
      toc.write_all(&row.digest.to_le_bytes())?;
    }
    for (path, off, len) in slots {
      toc.write_all(&(path.len() as u32).to_le_bytes())?;
      toc.write_all(path.as_bytes())?;
      toc.write_all(&off.to_le_bytes())?;
      toc.write_all(&len.to_le_bytes())?;
    }
    toc.flush()?;
    drop(toc);
    fs::rename(&toc_tmp, self.dir.join(PACK_TOC))?;

    // One truth per directory: retire a stale flat pack (upgrade in a legacy same-dir
    // publish) and any bucket files beyond this publish's count (a legacy-mode bucket-count
    // crossing). Best-effort — sniff order already prefers the TOC.
    let _ = fs::remove_file(self.dir.join(PACK_FILE));
    let _ = fs::remove_file(self.dir.join(PACK_INDEX));
    if let Ok(dirents) = fs::read_dir(products) {
      for entry in dirents.flatten() {
        if let Ok(name) = entry.file_name().into_string() {
          let stale_bucket = name
            .strip_suffix(".pack")
            .and_then(|k| k.parse::<u32>().ok())
            .is_some_and(|k| k >= buckets);
          if stale_bucket || name.ends_with(".pack.tmp") || name.ends_with(".stage") {
            let _ = fs::remove_file(entry.path());
          }
        }
      }
    }
    Ok(())
  }
  /// Fetch one canonical entry's body: appended records slice the spool mapping, reused
  /// records come back through the prior generation's reader.
  fn body_of<'a>(
    &'a self,
    path: &str,
    source: &BodySource,
    spooled: &'a [u8],
  ) -> io::Result<&'a [u8]> {
    match source {
      BodySource::Appended((off, len)) => spooled
        .get(*off as usize..(*off + u64::from(*len)) as usize)
        .ok_or_else(|| io::Error::other("appended pack entry out of bounds")),
      BodySource::Reused => self
        .reader
        .as_ref()
        .and_then(|r| r.get(path))
        .ok_or_else(|| io::Error::other("reused pack entry vanished from prior pack")),
    }
  }

  /// The flat (v1) publish: one canonical pack file + sidecar. Byte-identical to the
  /// layout every existing generation carries.
  fn publish_flat(self, mut entries: Vec<(String, BodySource)>, spool_path: &Path) -> io::Result<()> {
    let pack_path = self.dir.join(PACK_FILE);
    // Canonical order: sort by path so the published bytes are a pure function of the
    // `(path, body)` set — independent of worker completion order and incremental history
    // (this is what makes an incremental generation converge byte-for-byte to a from-scratch
    // build of the same tree). Paths are unique per entry (one product per file; reuse skips
    // re-appended paths), so this is a total, machine-independent order.
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let spooled = fs::read(spool_path)?;
    let tmp = self.dir.join("products.pack.tmp");
    let mut out = BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
    out.write_all(PACK_MAGIC)?;
    out.write_all(&PACK_VERSION.to_le_bytes())?;
    let mut new_at = 8u64;
    let mut final_entries: Vec<(String, Entry)> = Vec::with_capacity(entries.len());
    for (path, source) in entries {
      let body: &[u8] = self.body_of(&path, &source, &spooled)?;
      out.write_all(&(path.len() as u32).to_le_bytes())?;
      out.write_all(path.as_bytes())?;
      out.write_all(&(body.len() as u32).to_le_bytes())?;
      out.write_all(body)?;
      let body_at = new_at + 4 + path.len() as u64 + 4;
      new_at = body_at + body.len() as u64;
      final_entries.push((path, (body_at, body.len() as u32)));
    }
    out.flush()?;
    drop(out);
    fs::rename(&tmp, &pack_path)?;
    let _ = fs::remove_file(spool_path);
    let entries = final_entries;

    let covered = fs::metadata(&pack_path)?.len();
    let idx_tmp = self.dir.join("products.idx.tmp");
    let mut idx = BufWriter::with_capacity(1 << 20, fs::File::create(&idx_tmp)?);
    idx.write_all(IDX_MAGIC)?;
    idx.write_all(&PACK_VERSION.to_le_bytes())?;
    idx.write_all(&covered.to_le_bytes())?;
    idx.write_all(&(entries.len() as u64).to_le_bytes())?;
    for (path, (off, len)) in &entries {
      idx.write_all(&(path.len() as u32).to_le_bytes())?;
      idx.write_all(path.as_bytes())?;
      idx.write_all(&off.to_le_bytes())?;
      idx.write_all(&len.to_le_bytes())?;
    }
    idx.flush()?;
    drop(idx);
    fs::rename(&idx_tmp, self.dir.join(PACK_INDEX))?;
    // A stale bucketed layout in this directory would SHADOW the flat pack just published
    // (readers sniff bucketed first) — a format downgrade must leave one truth. Best-effort:
    // a mapped bucket file that resists deletion (Windows) is retried by the next publish.
    if self.dir.join(PACK_DIR).is_dir() {
      let _ = fs::remove_dir_all(self.dir.join(PACK_DIR));
    }
    Ok(())
  }

  /// The bucketed (v2) publish: per-bucket files + TOC, tree-relative spellings, unchanged
  /// buckets hard-linked from the prior generation.
  fn publish_bucketed(
    self,
    entries: Vec<(String, BodySource)>,
    spool_path: &Path,
    root: &str,
  ) -> io::Result<()> {
    let buckets = bucket_count_effective(entries.len());
    let products = self.dir.join(PACK_DIR);
    fs::create_dir_all(&products)?;

    // Canonical order: bucket-major, tree-relative-path-sorted within each bucket — still a
    // pure function of the `(path, body)` set (the root prefix is constant, so relative
    // order equals absolute order within a bucket).
    let rel_of = |path: &str| -> String { tree_relative(path, root).to_string() };
    let mut order: Vec<(u32, String, usize)> = entries
      .iter()
      .enumerate()
      .map(|(i, (path, _))| {
        let rel = rel_of(path);
        (bucket_of(&rel, buckets), rel, i)
      })
      .collect();
    order.sort_unstable_by(|a, b| (a.0, a.1.as_str()).cmp(&(b.0, b.1.as_str())));

    // Spool access is a mapping, not a read: the flat publish re-materialized the whole
    // spool (≈ the pack) in RAM; at kernel scale that is a gigabyte-class spike the
    // pipeline just spent effort never holding at once.
    let spool_map = PackReader::map_store(spool_path)
      .ok_or_else(|| io::Error::other("pack spool vanished before publish"))?;
    let spooled = spool_map.as_bytes();

    // Hard-link eligibility, per bucket: every entry is Reused (bodies byte-identical by
    // definition) and the prior bucket holds exactly as many entries (mine ⊆ prior and
    // |mine| = |prior| ⇒ sets equal) — under the same bucket count and a TOC-consistent
    // prior. Then the prior bucket FILE is byte-identical to what a rewrite would produce,
    // and its TOC row (digest included) carries over without rehashing.
    let prior = self.reader.as_deref().filter(|r| r.is_bucketed());
    let prior_meta: Option<&[BucketMeta]> = prior.and_then(|r| r.bucket_meta());
    let same_dir = prior.is_some_and(|r| {
      match (r.dir.canonicalize(), self.dir.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => r.dir == self.dir,
      }
    });
    let linkable = prior_meta.is_some_and(|m| m.len() as u32 == buckets);

    let mut toc_rows: Vec<BucketMeta> = Vec::with_capacity(buckets as usize);
    // (path bytes, off, len) per slot, bucket-major — the TOC slot table.
    let mut slots: Vec<(String, u64, u32)> = Vec::with_capacity(order.len());
    let mut cursor = 0usize;
    for k in 0..buckets {
      let start = cursor;
      while cursor < order.len() && order[cursor].0 == k {
        cursor += 1;
      }
      let mine = &order[start..cursor];
      let all_reused = mine
        .iter()
        .all(|(_, _, i)| matches!(entries[*i].1, BodySource::Reused));
      let carry = linkable
        && all_reused
        && prior_meta.is_some_and(|m| m[k as usize].entries as usize == mine.len());
      if carry {
        let (reader, meta) = match (prior, prior_meta) {
          (Some(r), Some(m)) => (r, m[k as usize]),
          _ => unreachable!("carry implies a TOC-consistent bucketed prior"),
        };
        let dst = products.join(format!("{k:04}.pack"));
        let src = reader.dir.join(PACK_DIR).join(format!("{k:04}.pack"));
        let linked = if same_dir {
          // Legacy same-directory publish: the canonical file is already in place.
          fs::metadata(&dst).map(|s| s.len() == meta.len).unwrap_or(false)
        } else {
          let _ = fs::remove_file(&dst); // retry-after-kill leftovers
          fs::hard_link(&src, &dst).is_ok()
            && fs::metadata(&dst).map(|s| s.len() == meta.len).unwrap_or(false)
        };
        if linked {
          for (path, off, len) in reader.bucket_slots(k as u16) {
            slots.push((path.to_string(), off, len));
          }
          toc_rows.push(meta);
          continue;
        }
        // Link refused (cross-device, permissions): fall through to the rewrite — same
        // bytes, full cost.
      }
      // Rewrite bucket k from its canonical entry run.
      let tmp = products.join(format!("{k:04}.pack.tmp"));
      let mut out = HashingWriter::new(BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?));
      out.write_all(BUCKET_MAGIC)?;
      out.write_all(&BUCKET_VERSION.to_le_bytes())?;
      out.write_all(&k.to_le_bytes())?;
      let mut at = BUCKET_HEADER as u64;
      for (_, rel, i) in mine {
        let (path, source) = &entries[*i];
        let body: &[u8] = self.body_of(path, source, spooled)?;
        out.write_all(&(rel.len() as u32).to_le_bytes())?;
        out.write_all(rel.as_bytes())?;
        out.write_all(&(body.len() as u32).to_le_bytes())?;
        out.write_all(body)?;
        let body_at = at + 4 + rel.len() as u64 + 4;
        at = body_at + body.len() as u64;
        slots.push((rel.clone(), body_at, body.len() as u32));
      }
      out.flush()?;
      let digest = out.hash.digest();
      let written = out.written;
      drop(out);
      fs::rename(&tmp, products.join(format!("{k:04}.pack")))?;
      toc_rows.push(BucketMeta {
        entries: mine.len() as u32,
        len: written,
        digest,
      });
    }
    drop(spool_map);
    let _ = fs::remove_file(spool_path);

    // TOC last — the publish's commit record. Buckets already landed via rename, so a kill
    // here leaves prior TOC + new buckets: open() sees the length mismatch and recovers by
    // record scan, never serving a half-trusted mapping.
    let toc_tmp = self.dir.join("products").join("toc.bin.tmp");
    let mut toc = BufWriter::with_capacity(1 << 20, fs::File::create(&toc_tmp)?);
    toc.write_all(TOC_MAGIC)?;
    toc.write_all(&BUCKET_VERSION.to_le_bytes())?;
    toc.write_all(&buckets.to_le_bytes())?;
    toc.write_all(&(slots.len() as u64).to_le_bytes())?;
    for row in &toc_rows {
      toc.write_all(&row.entries.to_le_bytes())?;
      toc.write_all(&row.len.to_le_bytes())?;
      toc.write_all(&row.digest.to_le_bytes())?;
    }
    for (path, off, len) in &slots {
      toc.write_all(&(path.len() as u32).to_le_bytes())?;
      toc.write_all(path.as_bytes())?;
      toc.write_all(&off.to_le_bytes())?;
      toc.write_all(&len.to_le_bytes())?;
    }
    toc.flush()?;
    drop(toc);
    fs::rename(&toc_tmp, self.dir.join(PACK_TOC))?;

    // One truth per directory: retire a stale flat pack (upgrade in a legacy same-dir
    // publish) and any bucket files beyond this publish's count (a legacy-mode bucket-count
    // crossing). Best-effort — sniff order already prefers the TOC.
    let _ = fs::remove_file(self.dir.join(PACK_FILE));
    let _ = fs::remove_file(self.dir.join(PACK_INDEX));
    if let Ok(dirents) = fs::read_dir(&products) {
      for entry in dirents.flatten() {
        if let Ok(name) = entry.file_name().into_string() {
          let stale_bucket = name
            .strip_suffix(".pack")
            .and_then(|k| k.parse::<u32>().ok())
            .is_some_and(|k| k >= buckets);
          if stale_bucket || name.ends_with(".pack.tmp") {
            let _ = fs::remove_file(entry.path());
          }
        }
      }
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vorpal-pack-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
  }

  fn flat_writer(dir: &Path, reader: Option<Arc<PackReader>>) -> PackWriter {
    PackWriter::new(dir, reader, None, PackFormat::Flat)
  }

  fn bucketed_writer(dir: &Path, reader: Option<Arc<PackReader>>, root: &str) -> PackWriter {
    PackWriter::new(dir, reader, Some(root.to_string()), PackFormat::Bucketed)
  }

  #[test]
  fn appends_reads_reuses_and_recovers() {
    let dir = scratch_dir("basic");
    let writer = flat_writer(&dir, None);
    let sink = writer.sink();
    sink
      .send(PackMsg {
        path: "a.rs".into(),
        body: b"alpha-bytes".to_vec(),
      })
      .unwrap();
    sink
      .send(PackMsg {
        path: "b.rs".into(),
        body: b"beta".to_vec(),
      })
      .unwrap();
    drop(sink);
    writer.finish(Vec::new()).unwrap();

    let reader = PackReader::open(&dir).unwrap();
    assert_eq!(reader.get("a.rs"), Some(&b"alpha-bytes"[..]));
    assert_eq!(reader.get("b.rs"), Some(&b"beta"[..]));
    assert_eq!(reader.get("missing.rs"), None);

    // Second generation: reuse a, replace b, and survive without a sidecar.
    let reader = Arc::new(reader);
    let writer = flat_writer(&dir, Some(reader.clone()));
    let sink = writer.sink();
    sink
      .send(PackMsg {
        path: "b.rs".into(),
        body: b"beta-v2".to_vec(),
      })
      .unwrap();
    drop(sink);
    // `a.rs` is carried by the bulk-reuse path: live but not re-appended.
    writer
      .finish(vec!["a.rs".to_string(), "b.rs".to_string()])
      .unwrap();
    fs::remove_file(dir.join(PACK_INDEX)).unwrap(); // killed-run recovery: no sidecar
    let recovered = PackReader::open(&dir).unwrap();
    assert_eq!(recovered.get("a.rs"), Some(&b"alpha-bytes"[..]));
    assert_eq!(recovered.get("b.rs"), Some(&b"beta-v2"[..]));

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn publish_is_byte_identical_regardless_of_arrival_order() {
    // Determinism contract: the same (path, body) set produces byte-identical pack + sidecar
    // no matter the order records arrive in. This is what makes indexes fleet-coherent.
    let products = [
      ("z/last.rs", b"zzz".as_slice()),
      ("a/first.rs", b"aaaa".as_slice()),
      ("m/mid.rs", b"mm".as_slice()),
      ("a/second.rs", b"a2".as_slice()),
    ];
    let build = |tag: &str, order: &[usize]| -> (Vec<u8>, Vec<u8>) {
      let dir = scratch_dir(tag);
      let writer = flat_writer(&dir, None);
      let sink = writer.sink();
      for &i in order {
        sink
          .send(PackMsg {
            path: products[i].0.into(),
            body: products[i].1.to_vec(),
          })
          .unwrap();
      }
      drop(sink);
      writer.finish(Vec::new()).unwrap();
      let pack = fs::read(dir.join(PACK_FILE)).unwrap();
      let idx = fs::read(dir.join(PACK_INDEX)).unwrap();
      let _ = fs::remove_dir_all(&dir);
      (pack, idx)
    };
    let (pack_a, idx_a) = build("order-a", &[0, 1, 2, 3]);
    let (pack_b, idx_b) = build("order-b", &[3, 2, 1, 0]);
    let (pack_c, idx_c) = build("order-c", &[2, 0, 3, 1]);
    assert_eq!(pack_a, pack_b, "pack differs by arrival order");
    assert_eq!(pack_a, pack_c, "pack differs by arrival order");
    assert_eq!(idx_a, idx_b, "sidecar differs by arrival order");
    assert_eq!(idx_a, idx_c, "sidecar differs by arrival order");
    // And the canonical order is genuinely sorted: first live record is a/first.rs.
    let first = &pack_a[12..12 + "a/first.rs".len()];
    assert_eq!(first, b"a/first.rs");

    // A reused-entry publish (second generation, no re-append) must reproduce the same bytes.
    let dir = scratch_dir("reuse-canonical");
    let w1 = flat_writer(&dir, None);
    let s1 = w1.sink();
    for &i in &[1usize, 3, 0, 2] {
      s1.send(PackMsg { path: products[i].0.into(), body: products[i].1.to_vec() }).unwrap();
    }
    drop(s1);
    w1.finish(Vec::new()).unwrap();
    let gen1 = fs::read(dir.join(PACK_FILE)).unwrap();
    let reader = Arc::new(PackReader::open(&dir).unwrap());
    let w2 = flat_writer(&dir, Some(reader));
    drop(w2.sink()); // no appends: everything is carried by bulk reuse
    w2.finish(products.iter().map(|(p, _)| p.to_string())).unwrap();
    let gen2 = fs::read(dir.join(PACK_FILE)).unwrap();
    assert_eq!(gen1, gen2, "no-change reuse re-publish is not byte-stable");
    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn torn_tail_record_is_dropped_not_fatal() {
    let dir = scratch_dir("torn");
    let writer = flat_writer(&dir, None);
    let sink = writer.sink();
    sink
      .send(PackMsg {
        path: "ok.rs".into(),
        body: b"whole".to_vec(),
      })
      .unwrap();
    drop(sink);
    writer.finish(Vec::new()).unwrap();
    // Simulate a crash mid-append: a half-written record after the covered length.
    let mut bytes = fs::read(dir.join(PACK_FILE)).unwrap();
    bytes.extend_from_slice(&(9u32).to_le_bytes());
    bytes.extend_from_slice(b"torn"); // path shorter than declared
    fs::write(dir.join(PACK_FILE), &bytes).unwrap();
    fs::remove_file(dir.join(PACK_INDEX)).unwrap();
    let reader = PackReader::open(&dir).unwrap();
    assert_eq!(reader.get("ok.rs"), Some(&b"whole"[..]));
    let _ = fs::remove_dir_all(&dir);
  }

  // ---- bucketed layout (P4.1) ----

  const ROOT: &str = "/repo/checkout";

  fn send_abs(sink: &crossbeam_channel::Sender<PackMsg>, rel: &str, body: &[u8]) {
    sink
      .send(PackMsg {
        path: format!("{ROOT}/{rel}"),
        body: body.to_vec(),
      })
      .unwrap();
  }

  #[test]
  fn bucketed_roundtrip_relative_keys_and_rooted_lookup() {
    let dir = scratch_dir("v2-roundtrip");
    let writer = bucketed_writer(&dir, None, ROOT);
    let sink = writer.sink();
    send_abs(&sink, "src/a.rs", b"alpha");
    send_abs(&sink, "src/b.py", b"beta");
    send_abs(&sink, "docs/c.go", b"gamma");
    drop(sink);
    writer.finish(Vec::new()).unwrap();

    assert!(dir.join(PACK_TOC).is_file(), "TOC published");
    assert!(!dir.join(PACK_FILE).exists(), "no flat pack in a bucketed publish");

    // Rooted lookups accept the absolute spellings production callers hold…
    let rooted = PackReader::open_rooted(&dir, Some(ROOT)).unwrap();
    assert!(rooted.is_bucketed());
    assert_eq!(rooted.get(&format!("{ROOT}/src/a.rs")), Some(&b"alpha"[..]));
    assert_eq!(rooted.get(&format!("{ROOT}/docs/c.go")), Some(&b"gamma"[..]));
    assert_eq!(rooted.get(&format!("{ROOT}/missing.rs")), None);
    // …and a DIFFERENT mount of the same tree still hits: identity is tree-relative.
    let moved = PackReader::open_rooted(&dir, Some("/other/mount")).unwrap();
    assert_eq!(moved.get("/other/mount/src/a.rs"), Some(&b"alpha"[..]));
    // Rootless readers speak stored (relative) spellings.
    let bare = PackReader::open(&dir).unwrap();
    assert_eq!(bare.get("src/b.py"), Some(&b"beta"[..]));
    // entries() yields tree-relative spellings.
    let mut names: Vec<&str> = bare.entries().map(|(p, _)| p).collect();
    names.sort_unstable();
    assert_eq!(names, ["docs/c.go", "src/a.rs", "src/b.py"]);

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn bucketed_publish_is_deterministic_and_mount_invariant() {
    let bodies = [
      ("z/last.rs", b"zzz".as_slice()),
      ("a/first.rs", b"aaaa".as_slice()),
      ("m/mid.rs", b"mm".as_slice()),
      ("a/second.rs", b"a2".as_slice()),
    ];
    let build = |tag: &str, root: &str, order: &[usize]| -> Vec<(String, Vec<u8>)> {
      let dir = scratch_dir(tag);
      let writer = bucketed_writer(&dir, None, root);
      let sink = writer.sink();
      for &i in order {
        sink
          .send(PackMsg {
            path: format!("{root}/{}", bodies[i].0),
            body: bodies[i].1.to_vec(),
          })
          .unwrap();
      }
      drop(sink);
      writer.finish(Vec::new()).unwrap();
      let mut files: Vec<(String, Vec<u8>)> = fs::read_dir(dir.join(PACK_DIR))
        .unwrap()
        .map(|e| {
          let e = e.unwrap();
          (e.file_name().into_string().unwrap(), fs::read(e.path()).unwrap())
        })
        .collect();
      files.sort();
      let _ = fs::remove_dir_all(&dir);
      files
    };
    let a = build("v2-det-a", "/mount/one", &[0, 1, 2, 3]);
    let b = build("v2-det-b", "/mount/one", &[3, 2, 1, 0]);
    assert_eq!(a, b, "bucketed publish differs by arrival order");
    // The mount-invariance win v1 could never have: every published byte — bucket files
    // and TOC alike — is identical under a different checkout root.
    let c = build("v2-det-c", "/second/mount/point", &[2, 0, 3, 1]);
    assert_eq!(a, c, "bucketed publish bytes depend on the mount point");
  }

  #[test]
  fn bucketed_edit_rewrites_one_bucket_and_links_the_rest() {
    let root = ROOT;
    let gen1 = scratch_dir("v2-link-gen1");
    let writer = bucketed_writer(&gen1, None, root);
    let sink = writer.sink();
    let files: Vec<String> = (0..64).map(|i| format!("src/mod_{i:02}.rs")).collect();
    for rel in &files {
      send_abs(&sink, rel, format!("body of {rel}").as_bytes());
    }
    drop(sink);
    writer.finish(Vec::new()).unwrap();
    let gen1_reader = Arc::new(PackReader::open_rooted(&gen1, Some(root)).unwrap());
    let gen1_bytes: Vec<(String, Vec<u8>)> = {
      let mut v: Vec<(String, Vec<u8>)> = fs::read_dir(gen1.join(PACK_DIR))
        .unwrap()
        .map(|e| {
          let e = e.unwrap();
          (e.file_name().into_string().unwrap(), fs::read(e.path()).unwrap())
        })
        .collect();
      v.sort();
      v
    };

    // Second generation in a NEW directory: exactly one file re-appended.
    let gen2 = scratch_dir("v2-link-gen2");
    let writer = bucketed_writer(&gen2, Some(gen1_reader.clone()), root);
    let sink = writer.sink();
    send_abs(&sink, &files[7], b"EDITED BODY");
    drop(sink);
    writer
      .finish(files.iter().map(|rel| format!("{root}/{rel}")))
      .unwrap();

    let edited_bucket = bucket_of(&files[7], gen1_reader.loaded_buckets());
    let mut linked = 0usize;
    let mut rewritten = Vec::new();
    for k in 0..gen1_reader.loaded_buckets() {
      let name = format!("{k:04}.pack");
      let a = fs::metadata(gen1.join(PACK_DIR).join(&name)).unwrap();
      let b = fs::metadata(gen2.join(PACK_DIR).join(&name)).unwrap();
      #[cfg(unix)]
      {
        use std::os::unix::fs::MetadataExt;
        if a.ino() == b.ino() {
          linked += 1;
        } else {
          rewritten.push(k);
        }
      }
      #[cfg(not(unix))]
      {
        if a.len() == b.len() {
          linked += 1;
        } else {
          rewritten.push(k);
        }
      }
    }
    assert_eq!(rewritten, vec![edited_bucket], "exactly the edited file's bucket rewrote");
    assert_eq!(
      linked as u32,
      gen1_reader.loaded_buckets() - 1,
      "every untouched bucket hard-linked"
    );

    // The prior generation's bytes are untouched (links share, never mutate)…
    let gen1_after: Vec<(String, Vec<u8>)> = {
      let mut v: Vec<(String, Vec<u8>)> = fs::read_dir(gen1.join(PACK_DIR))
        .unwrap()
        .map(|e| {
          let e = e.unwrap();
          (e.file_name().into_string().unwrap(), fs::read(e.path()).unwrap())
        })
        .collect();
      v.sort();
      v
    };
    assert_eq!(gen1_bytes, gen1_after, "hard-link carry mutated the sealed prior generation");

    // …the new generation serves both carried and edited bodies…
    let gen2_reader = PackReader::open_rooted(&gen2, Some(root)).unwrap();
    assert_eq!(gen2_reader.get(&format!("{root}/{}", files[7])), Some(&b"EDITED BODY"[..]));
    assert_eq!(
      gen2_reader.get(&format!("{root}/{}", files[3])),
      Some(format!("body of {}", files[3]).as_bytes())
    );
    // …and an incremental publish converges byte-for-byte with a scratch build of the
    // same tree (the convergence law, at pack scope).
    let scratch = scratch_dir("v2-link-scratch");
    let writer = bucketed_writer(&scratch, None, root);
    let sink = writer.sink();
    for rel in &files {
      let body = if rel == &files[7] {
        b"EDITED BODY".to_vec()
      } else {
        format!("body of {rel}").into_bytes()
      };
      sink.send(PackMsg { path: format!("{root}/{rel}"), body }).unwrap();
    }
    drop(sink);
    writer.finish(Vec::new()).unwrap();
    for k in 0..gen2_reader.loaded_buckets() {
      let name = format!("{k:04}.pack");
      assert_eq!(
        fs::read(gen2.join(PACK_DIR).join(&name)).unwrap(),
        fs::read(scratch.join(PACK_DIR).join(&name)).unwrap(),
        "incremental bucket {k} diverges from scratch"
      );
    }
    assert_eq!(
      fs::read(gen2.join(PACK_TOC)).unwrap(),
      fs::read(scratch.join(PACK_TOC)).unwrap(),
      "incremental TOC diverges from scratch"
    );

    let _ = fs::remove_dir_all(&gen1);
    let _ = fs::remove_dir_all(&gen2);
    let _ = fs::remove_dir_all(&scratch);
  }

  #[test]
  fn flat_prior_migrates_into_bucketed_without_reappends() {
    // The v1→v2 flip: a bucketed publish over a flat prior reuses every body through the
    // reader — one pack write, zero re-extraction.
    let dir1 = scratch_dir("v2-migrate-flat");
    let writer = flat_writer(&dir1, None);
    let sink = writer.sink();
    for (rel, body) in [("src/a.rs", b"alpha".as_slice()), ("src/b.rs", b"beta")] {
      sink
        .send(PackMsg {
          path: format!("{ROOT}/{rel}"),
          body: body.to_vec(),
        })
        .unwrap();
    }
    drop(sink);
    writer.finish(Vec::new()).unwrap();

    let prior = Arc::new(PackReader::open_rooted(&dir1, Some(ROOT)).unwrap());
    assert!(!prior.is_bucketed());
    let dir2 = scratch_dir("v2-migrate-next");
    let writer = bucketed_writer(&dir2, Some(prior), ROOT);
    drop(writer.sink()); // no appends: pure carry
    writer
      .finish(vec![format!("{ROOT}/src/a.rs"), format!("{ROOT}/src/b.rs")])
      .unwrap();
    let reader = PackReader::open_rooted(&dir2, Some(ROOT)).unwrap();
    assert!(reader.is_bucketed());
    assert_eq!(reader.get(&format!("{ROOT}/src/a.rs")), Some(&b"alpha"[..]));
    assert_eq!(reader.get(&format!("{ROOT}/src/b.rs")), Some(&b"beta"[..]));

    let _ = fs::remove_dir_all(&dir1);
    let _ = fs::remove_dir_all(&dir2);
  }

  #[test]
  fn bucketed_toc_mismatch_recovers_by_record_scan() {
    let dir = scratch_dir("v2-recover");
    let writer = bucketed_writer(&dir, None, ROOT);
    let sink = writer.sink();
    send_abs(&sink, "src/a.rs", b"alpha");
    send_abs(&sink, "src/b.rs", b"beta");
    drop(sink);
    writer.finish(Vec::new()).unwrap();

    // Kill scenario 1: TOC gone entirely.
    fs::remove_file(dir.join(PACK_TOC)).unwrap();
    let reader = PackReader::open_rooted(&dir, Some(ROOT)).unwrap();
    assert_eq!(reader.get(&format!("{ROOT}/src/a.rs")), Some(&b"alpha"[..]));
    assert!(reader.bucket_meta().is_none(), "recovery scan carries no trusted meta");

    // Kill scenario 2: TOC from a different publish (length mismatch on some bucket).
    let writer = bucketed_writer(&dir, None, ROOT);
    let sink = writer.sink();
    send_abs(&sink, "src/a.rs", b"alpha");
    send_abs(&sink, "src/b.rs", b"beta");
    drop(sink);
    writer.finish(Vec::new()).unwrap();
    let victim = fs::read_dir(dir.join(PACK_DIR))
      .unwrap()
      .filter_map(|e| e.ok())
      .find(|e| {
        e.file_name().into_string().is_ok_and(|n| n.ends_with(".pack"))
          && e.metadata().is_ok_and(|m| m.len() > BUCKET_HEADER as u64)
      })
      .expect("a non-empty bucket exists");
    let mut bytes = fs::read(victim.path()).unwrap();
    bytes.extend_from_slice(&(9u32).to_le_bytes());
    bytes.extend_from_slice(b"torn");
    fs::write(victim.path(), &bytes).unwrap();
    let reader = PackReader::open_rooted(&dir, Some(ROOT)).unwrap();
    assert_eq!(reader.get(&format!("{ROOT}/src/a.rs")), Some(&b"alpha"[..]));
    assert_eq!(reader.get(&format!("{ROOT}/src/b.rs")), Some(&b"beta"[..]));

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn format_toggle_leaves_one_truth_per_directory() {
    // Upgrade then downgrade in one directory (legacy layout): each publish retires the
    // other layout's files so the sniff can never resurrect stale products.
    let dir = scratch_dir("v2-toggle");
    let writer = bucketed_writer(&dir, None, ROOT);
    let sink = writer.sink();
    send_abs(&sink, "src/a.rs", b"alpha-v2");
    drop(sink);
    writer.finish(Vec::new()).unwrap();
    assert!(dir.join(PACK_TOC).is_file());

    let writer = flat_writer(&dir, None);
    let sink = writer.sink();
    sink
      .send(PackMsg {
        path: format!("{ROOT}/src/a.rs"),
        body: b"alpha-v1".to_vec(),
      })
      .unwrap();
    drop(sink);
    writer.finish(Vec::new()).unwrap();
    assert!(!dir.join(PACK_DIR).exists(), "flat publish retired the bucketed layout");
    let reader = PackReader::open(&dir).unwrap();
    assert!(!reader.is_bucketed());
    assert_eq!(reader.get(&format!("{ROOT}/src/a.rs")), Some(&b"alpha-v1"[..]));

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn toc_digest_splice_targets_the_right_row() {
    let dir = scratch_dir("v2-splice");
    let writer = bucketed_writer(&dir, None, ROOT);
    let sink = writer.sink();
    send_abs(&sink, "src/a.rs", b"alpha");
    drop(sink);
    writer.finish(Vec::new()).unwrap();
    let reader = PackReader::open(&dir).unwrap();
    let meta = reader.bucket_meta().unwrap().to_vec();
    let mut toc = fs::read(dir.join(PACK_TOC)).unwrap();
    let target = bucket_of("src/a.rs", meta.len() as u32);
    assert!(splice_toc_digest(&mut toc, target, 0xDEAD_BEEF_CAFE_F00D));
    assert!(!splice_toc_digest(&mut toc, meta.len() as u32, 1), "out of range refused");
    fs::write(dir.join(PACK_TOC), &toc).unwrap();
    let reader = PackReader::open(&dir).unwrap();
    let spliced = reader.bucket_meta().unwrap();
    assert_eq!(spliced[target as usize].digest, 0xDEAD_BEEF_CAFE_F00D);
    for (k, row) in spliced.iter().enumerate() {
      if k as u32 != target {
        assert_eq!(row.digest, meta[k].digest, "splice leaked into row {k}");
      }
    }
    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn bucketed_direct_matches_unseeded_byte_for_byte_with_out_of_order_and_skips() {
    let root = ROOT;
    let files: Vec<String> = (0..96).map(|i| format!("pkg/f_{i:03}.rs")).collect();
    let live: Vec<String> = files.iter().map(|rel| format!("{root}/{rel}")).collect();
    // Skip every 7th file (unreadable/excluded during extraction) and scramble arrival order.
    let mut order: Vec<usize> = (0..files.len()).filter(|i| i % 7 != 0).collect();
    order.sort_by_key(|&i| (i * 37 + 13) % 97);

    let dir_direct = scratch_dir("v2-direct-ord");
    let writer = bucketed_writer(&dir_direct, None, root);
    let sink = writer.sink();
    for &i in &order {
      send_abs(&sink, &files[i], format!("payload-{i}-{}", "x".repeat(i * 11)).as_bytes());
    }
    drop(sink);
    writer.finish(live).unwrap();
    assert!(
      !dir_direct.join("products.pack.spool").exists(),
      "direct bucketed publish must not leave a spool file"
    );

    let dir_unseeded = scratch_dir("v2-unseeded-ord");
    let writer = bucketed_writer(&dir_unseeded, None, root);
    let sink = writer.sink();
    for &i in &order {
      send_abs(&sink, &files[i], format!("payload-{i}-{}", "x".repeat(i * 11)).as_bytes());
    }
    drop(sink);
    writer.finish(Vec::new()).unwrap();

    assert_eq!(
      fs::read(dir_direct.join(PACK_TOC)).unwrap(),
      fs::read(dir_unseeded.join(PACK_TOC)).unwrap(),
      "direct TOC diverges from unseeded TOC"
    );
    let reader = PackReader::open_rooted(&dir_direct, Some(root)).unwrap();
    for k in 0..reader.loaded_buckets() {
      let name = format!("{k:04}.pack");
      assert_eq!(
        fs::read(dir_direct.join(PACK_DIR).join(&name)).unwrap(),
        fs::read(dir_unseeded.join(PACK_DIR).join(&name)).unwrap(),
        "direct bucket {k} diverges from unseeded"
      );
    }
    let _ = fs::remove_dir_all(&dir_direct);
    let _ = fs::remove_dir_all(&dir_unseeded);
  }

  #[test]
  fn parallel_bucket_direct_is_byte_identical_under_concurrent_producers() {
    let root = ROOT;
    let files: Vec<String> = (0..512).map(|i| format!("src/mod_{i:04}.c")).collect();
    let live: Vec<String> = files.iter().map(|rel| format!("{root}/{rel}")).collect();

    let dir_parallel = scratch_dir("v2-par-direct");
    let writer = bucketed_writer(&dir_parallel, None, root);
    let sink = writer.sink();
    let pool = writer.buf_pool();
    let live_clone = live.clone();
    let pack_thread = std::thread::spawn(move || writer.finish(live_clone));
    std::thread::scope(|s| {
      for worker in 0..8usize {
        let tx = sink.clone();
        let pool = pool.clone();
        let files = &files;
        s.spawn(move || {
          // Reverse stride per thread so records arrive concurrently and out-of-order across buckets.
          for i in (worker..files.len()).step_by(8).rev() {
            let mut body = pool.grab();
            body.extend_from_slice(format!("vpb-body-{i:04}-{}", "z".repeat((i % 29) * 17)).as_bytes());
            tx.send(PackMsg {
              path: format!("{root}/{}", files[i]),
              body,
            })
            .unwrap();
          }
        });
      }
    });
    drop(sink);
    pack_thread.join().unwrap().unwrap();

    let dir_serial = scratch_dir("v2-par-ref");
    let writer = bucketed_writer(&dir_serial, None, root);
    let sink = writer.sink();
    for (i, rel) in files.iter().enumerate() {
      send_abs(&sink, rel, format!("vpb-body-{i:04}-{}", "z".repeat((i % 29) * 17)).as_bytes());
    }
    drop(sink);
    writer.finish(Vec::new()).unwrap();

    assert_eq!(
      fs::read(dir_parallel.join(PACK_TOC)).unwrap(),
      fs::read(dir_serial.join(PACK_TOC)).unwrap(),
      "parallel direct TOC diverged from canonical unseeded TOC"
    );
    let reader = PackReader::open_rooted(&dir_parallel, Some(root)).unwrap();
    for k in 0..reader.loaded_buckets() {
      let name = format!("{k:04}.pack");
      assert_eq!(
        fs::read(dir_parallel.join(PACK_DIR).join(&name)).unwrap(),
        fs::read(dir_serial.join(PACK_DIR).join(&name)).unwrap(),
        "parallel direct bucket {k} diverged"
      );
    }
    let _ = fs::remove_dir_all(&dir_parallel);
    let _ = fs::remove_dir_all(&dir_serial);
  }
}
