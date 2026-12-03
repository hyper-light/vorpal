//! Assembles a knowledge graph from extraction output (§3.1→§3.3).
//!
//! Two-phase capable: [`KgWriter::define`] interns a node (returning its `NodeId`) and
//! [`KgWriter::add_edge`] links two ids, so a caller can ingest definitions first, then resolve
//! references and inject `calls`/`references` edges before [`KgWriter::seal`] (§3.3 linking).

use std::hash::{Hash, Hasher};
use std::ops::Range;

use vorpal_canonical::{CanonicalIndex, CanonicalKey};
use vorpal_graph::{EdgeLog, EdgeType, Graph};
use vorpal_outline::model::OutlineItem;
use vorpal_segment::{NodeId, Segment, SegmentBuilder, SegmentDirectory};

use crate::kg::Kg;
use crate::model::SymbolKind;

/// One node's attributes for [`KgWriter::define`]. `entity_path` is the identity within the file
/// (e.g. `Owner.method`); `name` is the display name.
pub struct NodeDef<'a> {
  pub kind: SymbolKind,
  pub name: &'a str,
  pub entity_path: &'a str,
  pub path: &'a str,
  pub signature: &'a str,
  pub exported: bool,
  pub content_hash: u64,
  /// Byte range of the definition in `path` (`(0, 0)` when unknown, e.g. File nodes) —
  /// persisted so query surfaces can fetch the defining source verbatim.
  pub span: (u32, u32),
}

/// One definition row yielded by [`KgWriter::visit_table_rows`] during symbol-table build.
pub struct TableRow<'a> {
  pub id: NodeId,
  pub name: &'a str,
  pub path: &'a str,
  /// `(path_off, path_len)` in the writer heap: equal keys identify identical file paths.
  pub path_key: (u32, u32),
  pub kind: SymbolKind,
  pub exported: bool,
  /// `Some((src, None))` means `src` matches the prior visited owner row so the caller can
  /// reuse its memoized owner id; `Some((src, Some(name)))` supplies the owner's name.
  pub owner: Option<(u32, Option<&'a str>)>,
}

/// Where the writer's string heap lives. Shard writers and small trees build in RAM; the
/// merged writer of a streaming commit writes **through to disk** as shards absorb — the
/// concatenated heap (~935 MB at kernel scale) never occupies anonymous memory, and after
/// `finalize_streamed_heap` stays as an unmapped read-only file descriptor (`Disk`) so
/// cold builds read bounded ranges via positional `pread` without pinning 935 MB of
/// resident file-backed pages across `table -> resolve -> seal -> evidence -> kg save`.
/// Callers needing `&str` slices borrowing `&self` lazily materialize the mapping on first
/// slice access via `OnceLock`.
enum HeapStore {
  Ram(Vec<u8>),
  Streaming {
    out: std::io::BufWriter<std::fs::File>,
    len: u64,
    path: std::path::PathBuf,
  },
  Disk {
    file: std::fs::File,
    len: u64,
    path: std::path::PathBuf,
    mapped: std::sync::OnceLock<vorpal_mem::PodColumn<u8>>,
  },
}

/// Positional exact read without mutating the file cursor, safe for concurrent `&File`
/// readers across worker threads.
pub(crate) fn read_exact_at(
  file: &std::fs::File,
  buf: &mut [u8],
  offset: u64,
) -> std::io::Result<()> {
  #[cfg(unix)]
  {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
  }
  #[cfg(windows)]
  {
    use std::os::windows::fs::FileExt;
    let mut rem = buf;
    let mut pos = offset;
    while !rem.is_empty() {
      match file.seek_read(rem, pos) {
        Ok(0) => {
          return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "unexpected EOF reading string heap",
          ));
        }
        Ok(n) => {
          pos += n as u64;
          rem = &mut rem[n..];
        }
        Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
        Err(e) => return Err(e),
      }
    }
    Ok(())
  }
}

pub(crate) fn map_heap_file(
  file: &std::fs::File,
  len: usize,
) -> std::io::Result<vorpal_mem::PodColumn<u8>> {
  if len == 0 {
    return Ok(vorpal_mem::PodColumn::from_vec(Vec::new()));
  }
  let store = std::sync::Arc::new(vorpal_mem::MappedStore::map_open_file(
    file,
    vorpal_mem::StoreKind::VectorsFull,
    vorpal_mem::AccessPattern::Random,
    vorpal_mem::Hotness::Cold,
    &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
  )?);
  vorpal_mem::PodColumn::from_mapped_le(&store, 0, len, u8::from_le_bytes)
}

/// Grow `vec` for `extra` additional elements using 1.25× geometric steps once large
/// (≥ 64K elements), avoiding 2× doubling spikes on the merged writer's 13 columns.
#[inline]
fn reserve_merged<T>(vec: &mut Vec<T>, extra: usize) {
  let needed = vec.len().saturating_add(extra);
  if needed <= vec.capacity() {
    return;
  }
  let cap = vec.capacity();
  if cap >= (1 << 16) {
    let step = (cap / 4).max(extra);
    vec.reserve_exact(step);
  } else {
    vec.reserve(extra);
  }
}

impl Default for HeapStore {
  fn default() -> Self {
    HeapStore::Ram(Vec::new())
  }
}

impl HeapStore {
  /// Clear a RAM heap keeping capacity; non-RAM stores (streaming/disk — merged-writer
  /// only, never per-file) become a fresh RAM store.
  fn reset_ram(&mut self) {
    match self {
      HeapStore::Ram(bytes) => bytes.clear(),
      other => *other = HeapStore::Ram(Vec::new()),
    }
  }

  fn len(&self) -> u64 {
    match self {
      HeapStore::Ram(bytes) => bytes.len() as u64,
      HeapStore::Streaming { len, .. } | HeapStore::Disk { len, .. } => *len,
    }
  }

  fn append(&mut self, bytes: &[u8]) {
    // Heap offsets are u32 columns; a >4 GiB heap needs a format change, not silent wrap.
    assert!(
      self.len() + bytes.len() as u64 <= u32::MAX as u64,
      "string heap exceeds the u32 offset space"
    );
    match self {
      HeapStore::Ram(heap) => heap.extend_from_slice(bytes),
      HeapStore::Streaming { out, len, .. } => {
        use std::io::Write;
        out.write_all(bytes).expect("streamed heap write failed");
        *len += bytes.len() as u64;
      }
      HeapStore::Disk { .. } => panic!("append to a finalized writer heap"),
    }
  }

  fn bytes(&self) -> &[u8] {
    match self {
      HeapStore::Ram(heap) => heap,
      HeapStore::Disk {
        file,
        len,
        mapped,
        ..
      } => mapped.get_or_init(|| {
        map_heap_file(file, *len as usize).expect("lazy mmap of streamed string heap failed")
      }),
      HeapStore::Streaming { .. } => {
        panic!("read from a streaming writer heap before finalize_streamed_heap")
      }
    }
  }

  /// Borrow bytes directly if already resident in RAM or already mapped; `None` for an
  /// unmapped `Disk` heap so streaming readers can use positional `pread` instead.
  fn resident_bytes(&self) -> Option<&[u8]> {
    match self {
      HeapStore::Ram(heap) => Some(heap),
      HeapStore::Disk { mapped, .. } => mapped.get().map(|c| &c[..]),
      HeapStore::Streaming { .. } => {
        panic!("read from a streaming writer heap before finalize_streamed_heap")
      }
    }
  }
}

impl std::fmt::Debug for HeapStore {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "HeapStore(len={})", self.len())
  }
}

/// Accumulates interned nodes (SoA columns + string heap) and edges, then seals a queryable
/// [`Kg`]. Ids are dense and assignment-ordered, so a column row index equals its id.
#[derive(Default)]
pub struct KgWriter {
  canonical: CanonicalIndex,
  /// The current file's path with its interned heap location — one heap copy per file, shared
  /// by every node of that file.
  shared_path: Option<(String, (u32, u32))>,
  edges: EdgeLog,
  heap: HeapStore,
  kind: Vec<u8>,
  name_off: Vec<u32>,
  name_len: Vec<u32>,
  path_off: Vec<u32>,
  path_len: Vec<u32>,
  sig_off: Vec<u32>,
  sig_len: Vec<u32>,
  content_hash: Vec<u64>,
  /// Durable external id (IMPROVEMENTS 07-29 §2): the first 128 bits of the node's canonical
  /// key (`blake3(path, entity_path)`), split into two u64 columns. A pure function of the
  /// symbol's logical identity, so it survives rebuilds and dense-id shifts; a move or rename
  /// is an explicit identity transition (new key), never a silent reuse.
  eid_lo: Vec<u64>,
  eid_hi: Vec<u64>,
  flags: Vec<u8>,
  span_start: Vec<u32>,
  span_end: Vec<u32>,
}

impl KgWriter {
  pub fn new() -> Self {
    Self::default()
  }

  /// Pre-size for a known apply: `nodes` definitions (all thirteen dense columns, so a
  /// per-file writer never walks the doubling ladder from zero — the realloc sampler
  /// put 37% of a kernel build's reallocations in exactly those chains) and
  /// `heap_bytes` of interned string content.
  pub fn reserve(&mut self, nodes: usize, heap_bytes: usize) {
    self.kind.reserve(nodes);
    self.name_off.reserve(nodes);
    self.name_len.reserve(nodes);
    self.path_off.reserve(nodes);
    self.path_len.reserve(nodes);
    self.sig_off.reserve(nodes);
    self.sig_len.reserve(nodes);
    self.content_hash.reserve(nodes);
    self.eid_lo.reserve(nodes);
    self.eid_hi.reserve(nodes);
    self.flags.reserve(nodes);
    self.span_start.reserve(nodes);
    self.span_end.reserve(nodes);
    if let HeapStore::Ram(heap) = &mut self.heap {
      heap.reserve(heap_bytes);
    }
    // Containment edges land once per defined node during apply.
    self.edges.reserve(nodes);
  }

  /// Intern an entity; if new, append its column row. Returns the dense node id. Re-defining the
  /// same identity returns the existing id (dedup, §9.2) without appending.
  pub fn define(&mut self, def: NodeDef<'_>) -> NodeId {
    let key = CanonicalKey::of(def.path, def.entity_path);
    let assignment = self.canonical.get_or_assign(key, def.content_hash);
    let id = assignment.node_id();
    if assignment.is_new() {
      debug_assert_eq!(
        id.raw() as usize,
        self.kind.len(),
        "dense assignment-ordered rows"
      );
      let (name_off, name_len) = self.push_str(def.name);
      let (path_off, path_len) = self.push_str(def.path);
      let (sig_off, sig_len) = self.push_str(def.signature);
      self.kind.push(def.kind.tag());
      self.name_off.push(name_off);
      self.name_len.push(name_len);
      self.path_off.push(path_off);
      self.path_len.push(path_len);
      self.sig_off.push(sig_off);
      self.sig_len.push(sig_len);
      self.content_hash.push(def.content_hash);
      let kb = key.as_bytes();
      self.eid_lo.push(u64::from_le_bytes(kb[0..8].try_into().unwrap()));
      self.eid_hi.push(u64::from_le_bytes(kb[8..16].try_into().unwrap()));
      self.flags.push(u8::from(def.exported));
      self.span_start.push(def.span.0);
      self.span_end.push(def.span.1);
    }
    id
  }

  /// Link two existing nodes with an edge (containment during ingest, resolved calls/refs after).
  pub fn add_edge(&mut self, from: NodeId, to: NodeId, edge: EdgeType) {
    self.edges.push(from.raw() as u32, to.raw() as u32, edge);
  }

  /// Bulk-append pre-built edge triples in order — the resolve pump's drain hands whole
  /// worker-built chunks here instead of one indirect call per edge (that per-edge sink
  /// was the link's single-threaded bottleneck at ~9M edges). Order is preserved exactly:
  /// the log after this call is byte-identical to the per-edge sequence.
  pub fn extend_edges(&mut self, edges: &[(u32, u32, EdgeType)]) {
    self.edges.reserve(edges.len());
    for &(from, to, edge) in edges {
      self.edges.push(from, to, edge);
    }
  }

  /// Ingest one file's extracted outline (see [`KgWriter::ingest_file_with_spans`]), discarding
  /// the returned spans.
  pub fn ingest_file(&mut self, path: &str, items: &[OutlineItem<'_>]) {
    let _ = self.ingest_file_with_spans(path, items);
  }

  /// Ingest a file's outline — a `File` node, a node per top-level item, and a node per member,
  /// wired with `defines`/`has_method`/`has_field` edges — and return each item/member's
  /// `(byte range, id)` so a caller can attribute references to their enclosing definition (§3.3).
  pub fn ingest_file_with_spans(
    &mut self,
    path: &str,
    items: &[OutlineItem<'_>],
  ) -> Vec<(Range<usize>, NodeId)> {
    let total_nodes = 1 + items.iter().map(|i| 1 + i.members.len()).sum::<usize>();
    let mut spans = Vec::with_capacity(total_nodes);
    // Intern the path bytes once for this whole file: every node of the file shares one heap
    // copy via identical (offset, len) column entries — reader-compatible, and it removes the
    // dominant heap duplication (at kernel scale, ~130 MB of repeated path strings for
    // ~3.5 MB of unique paths).
    self.shared_path_for(path);
    let file_id = self.define(NodeDef {
      kind: SymbolKind::File,
      name: path,
      entity_path: "",
      path,
      signature: "",
      exported: true,
      content_hash: content_hash(&[path]),
      span: (0, 0),
    });
    // The file node is the outermost enclosing scope, so file-level references (e.g. imports)
    // attribute to it when no smaller item/member span contains them.
    spans.push((0..usize::MAX, file_id));

    // Each entity's identity path is rendered into ONE reused buffer by the same
    // `write_entity_path_into` that backs `layout_entity_paths` — the conventions are shared
    // by construction (no lockstep to assert), and the per-file layout `Vec<String>` this
    // replaces was ~9 % of stream-phase allocation samples at kernel scale.
    let mut entity_buf = String::new();
    let mut containers: Vec<(usize, usize, NodeId)> = Vec::new();
    for item in items {
      let item_start = item.entry.range.byte_offset.start;
      let item_end = item.entry.range.byte_offset.end;
      while containers
        .last()
        .is_some_and(|&(s, e, _)| item_start < s || item_start >= e)
      {
        containers.pop();
      }
      let name = item.entry.name.as_ref();
      let signature = item.entry.signature.as_ref();
      let kind = SymbolKind::from_symbol_type(item.entry.symbol_type, item.is_import);
      write_entity_path_into(None, name, kind, signature, &mut entity_buf);
      let item_entity = entity_buf.as_str();
      let item_id = self.define(NodeDef {
        kind,
        name,
        entity_path: item_entity,
        path,
        signature,
        exported: item.is_exported,
        content_hash: content_hash(&[item_entity, signature]),
        span: clamp_span(&item.entry.range.byte_offset),
      });
      self.add_edge(file_id, item_id, EdgeType::DEFINES);
      if !item.is_import
        && let Some(&(ps, pe, parent_id)) = containers.last()
        && item_end <= pe
        && (item_start > ps || item_end < pe)
        && parent_id != item_id
      {
        self.add_edge(parent_id, item_id, EdgeType::DEFINES);
      }
      if !item.is_import && item_end > item_start && kind == SymbolKind::Module {
        containers.push((item_start, item_end, item_id));
      }
      spans.push((item.entry.range.byte_offset.clone(), item_id));

      for member in &item.members {
        let mname = member.entry.name.as_ref();
        let msig = member.entry.signature.as_ref();
        let mkind = SymbolKind::from_symbol_type(member.entry.symbol_type, false);
        write_entity_path_into(Some(name), mname, mkind, msig, &mut entity_buf);
        let member_entity = entity_buf.as_str();
        let member_id = self.define(NodeDef {
          kind: mkind,
          name: mname,
          entity_path: member_entity,
          path,
          signature: msig,
          exported: member.is_public,
          content_hash: content_hash(&[member_entity, msig]),
          span: clamp_span(&member.entry.range.byte_offset),
        });
        self.add_edge(item_id, member_id, mkind.containment_edge());
        spans.push((member.entry.range.byte_offset.clone(), member_id));
      }
    }
    spans
  }

  /// Release growth slack on every column, the string heap, and the edge log. Vec doubling
  /// leaves up to 2× capacity behind — ~150 MB of dead pages at kernel scale — and a writer
  /// that has absorbed its last shard keeps that slack alive through the whole link phase
  /// unless it is returned here.
  pub fn shrink_to_fit(&mut self) {
    self.kind.shrink_to_fit();
    self.name_off.shrink_to_fit();
    self.name_len.shrink_to_fit();
    self.path_off.shrink_to_fit();
    self.path_len.shrink_to_fit();
    self.sig_off.shrink_to_fit();
    self.sig_len.shrink_to_fit();
    self.content_hash.shrink_to_fit();
    self.eid_lo.shrink_to_fit();
    self.eid_hi.shrink_to_fit();
    self.flags.shrink_to_fit();
    self.span_start.shrink_to_fit();
    self.span_end.shrink_to_fit();
    if let HeapStore::Ram(heap) = &mut self.heap {
      heap.shrink_to_fit();
    }
    self.edges.shrink_to_fit();
  }

  /// Switch the (empty) heap to write-through mode: every appended string byte goes to
  /// `path` instead of anonymous memory. The streaming commit calls this on its merged
  /// writer before the first absorb; reads become possible after
  /// [`KgWriter::finalize_streamed_heap`].
  pub fn stream_heap_to(&mut self, path: &std::path::Path) -> std::io::Result<()> {
    assert_eq!(self.heap.len(), 0, "stream_heap_to on a non-empty heap");
    self.heap = HeapStore::Streaming {
      out: std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?),
      len: 0,
      path: path.to_path_buf(),
    };
    Ok(())
  }

  /// Flush the streamed heap and reopen it as a read-only disk handle without mapping it
  /// into process RSS. Bounded positional `pread` readers (`for_each_file`,
  /// `visit_table_rows`, `Kg::save_nodes_bucketed`, `Kg::write_names_index`) read only the
  /// spans they need; slice-borrowing APIs (`definition`, `Kg::node`) lazily map on demand.
  /// No-op for RAM heaps.
  pub fn finalize_streamed_heap(&mut self) -> std::io::Result<()> {
    if let HeapStore::Streaming { out, len, path } = &mut self.heap {
      use std::io::Write;
      out.flush()?;
      let path = std::mem::take(path);
      let len = *len;
      // Drop the writer handle before reopening read-only.
      let placeholder = HeapStore::Ram(Vec::new());
      drop(std::mem::replace(&mut self.heap, placeholder));
      let file = std::fs::File::open(&path)?;
      self.heap = HeapStore::Disk {
        file,
        len,
        path,
        mapped: std::sync::OnceLock::new(),
      };
    }
    Ok(())
  }

  /// Forget canonical-identity keys accumulated so far, keeping the id counter (new
  /// definitions continue receiving fresh dense ids). Sound only when no already-applied
  /// `(path, entity)` will be defined or looked up again on this writer — the product-apply
  /// invariant (each path lands exactly once). Turns the identity map from corpus-sized into
  /// file-sized during bulk builds.
  pub fn forget_identity_scope(&mut self) {
    self.canonical.forget_keys();
  }
  /// The interned id for an entity (`entity_path` within `path`), if defined — the stable-key
  /// lookup replayed extraction products use to re-attribute their references.
  pub fn entity_id(&self, path: &str, entity_path: &str) -> Option<NodeId> {
    self.canonical.lookup(&CanonicalKey::of(path, entity_path))
  }

  /// The containment/link edges accumulated so far — lets a resolver derive member→owner
  /// relations (qualified-reference matching) before the graph is sealed.
  pub fn edge_log(&self) -> &EdgeLog {
    &self.edges
  }

  /// Absorb another writer's rows and edges after this writer's, rebasing node ids and heap
  /// offsets — the merge step of the §7.5 sharded single-writer commit. Returns the id base
  /// the absorbed writer's local ids were shifted by, so the caller can rebase anything else
  /// that carries them (buffered references).
  ///
  /// Because canonical identity is path-qualified and a file's product lands in exactly one
  /// shard, absorbed row sets are disjoint by construction — and absorbing shards in their
  /// original (path-sorted) order reproduces the exact id assignment a single serial writer
  /// would have produced, byte for byte.
  ///
  /// The absorbed writer's canonical index is discarded: a combined writer serves
  /// `for_each_definition` / `edge_log` / `add_edge` / `seal`, but **must not** be used for
  /// further `define` or `entity_id` calls (its canonical index no longer covers the absorbed
  /// rows; `define` would fire the dense-assignment debug assertion).
  /// Splice `other`'s rows after this writer's (additive offsets only — byte-identical
  /// to applying the file directly at this position). Reads through a borrow so the
  /// caller keeps the husk: [`KgWriter::reset_for_reuse`] then hands its capacity to the
  /// next file (the per-file column/heap/map builds were the top allocation AND
  /// reallocation sites at kernel scale).
  pub fn absorb(&mut self, other: &mut KgWriter) -> u64 {
    let id_base = self.kind.len() as u64;
    let heap_base = self.heap.len() as u32;
    let extra = other.kind.len();
    self.heap.append(other.heap.bytes());
    reserve_merged(&mut self.kind, extra);
    reserve_merged(&mut self.name_off, extra);
    reserve_merged(&mut self.name_len, extra);
    reserve_merged(&mut self.path_off, extra);
    reserve_merged(&mut self.path_len, extra);
    reserve_merged(&mut self.sig_off, extra);
    reserve_merged(&mut self.sig_len, extra);
    reserve_merged(&mut self.content_hash, extra);
    reserve_merged(&mut self.eid_lo, extra);
    reserve_merged(&mut self.eid_hi, extra);
    reserve_merged(&mut self.flags, extra);
    reserve_merged(&mut self.span_start, extra);
    reserve_merged(&mut self.span_end, extra);
    self.kind.extend_from_slice(&other.kind);
    self
      .name_off
      .extend(other.name_off.iter().map(|off| off + heap_base));
    self.name_len.extend_from_slice(&other.name_len);
    self
      .path_off
      .extend(other.path_off.iter().map(|off| off + heap_base));
    self.path_len.extend_from_slice(&other.path_len);
    self
      .sig_off
      .extend(other.sig_off.iter().map(|off| off + heap_base));
    self.sig_len.extend_from_slice(&other.sig_len);
    self.content_hash.extend_from_slice(&other.content_hash);
    self.eid_lo.extend_from_slice(&other.eid_lo);
    self.eid_hi.extend_from_slice(&other.eid_hi);
    self.flags.extend_from_slice(&other.flags);
    self.span_start.extend_from_slice(&other.span_start);
    self.span_end.extend_from_slice(&other.span_end);
    for (src, dst, etype) in other.edges.iter() {
      self
        .edges
        .push(src + id_base as u32, dst + id_base as u32, etype);
    }
    id_base
  }

  /// Approximate retained heap + column capacity in bytes — lets the streaming husk pool
  /// drop oversized giant-file writers instead of pinning them across the whole stream.
  pub fn retained_capacity_bytes(&self) -> usize {
    let heap_cap = match &self.heap {
      HeapStore::Ram(v) => v.capacity(),
      HeapStore::Streaming { .. } | HeapStore::Disk { .. } => 0,
    };
    let cols_cap = self.kind.capacity()
      + self.flags.capacity()
      + (self.name_off.capacity()
        + self.name_len.capacity()
        + self.path_off.capacity()
        + self.path_len.capacity()
        + self.sig_off.capacity()
        + self.sig_len.capacity()
        + self.span_start.capacity()
        + self.span_end.capacity())
        * std::mem::size_of::<u32>()
      + (self.content_hash.capacity() + self.eid_lo.capacity() + self.eid_hi.capacity())
        * std::mem::size_of::<u64>();
    heap_cap + cols_cap
  }

  /// Empty every store keeping allocated capacity — the husk half of the recycling
  /// protocol (see [`KgWriter::absorb`]). The CSC law flag survives: husks circulate
  /// within one pipeline whose format never changes mid-run.
  pub fn reset_for_reuse(&mut self) {
    self.canonical.clear();
    self.shared_path = None;
    self.edges.clear();
    self.heap.reset_ram();
    self.kind.clear();
    self.name_off.clear();
    self.name_len.clear();
    self.path_off.clear();
    self.path_len.clear();
    self.sig_off.clear();
    self.sig_len.clear();
    self.content_hash.clear();
    self.eid_lo.clear();
    self.eid_hi.clear();
    self.flags.clear();
    self.span_start.clear();
    self.span_end.clear();
  }

  /// Visit every interned definition — used to build a symbol table for reference resolution.
  pub fn for_each_definition<F: FnMut(NodeId, &str, &str, SymbolKind, bool)>(&self, mut visit: F) {
    for row in 0..self.kind.len() {
      let (id, name, path, kind, exported) = self.definition(row).expect("row < node_count");
      visit(id, name, path, kind, exported);
    }
  }

  /// A row's durable external id — the halves of `blake3(path, entity_path)` (§2). Stable
  /// across rebuilds and dense-id shifts, which is exactly what the retained daemon's
  /// edge-repair pass keys on: an edited file's unchanged entities keep their eid, so edges
  /// into them heal by eid lookup instead of forcing a re-resolve.
  pub fn node_eid(&self, row: usize) -> Option<(u64, u64)> {
    Some((*self.eid_lo.get(row)?, *self.eid_hi.get(row)?))
  }

  /// A row's kind alone — one column byte, no heap-string reads. The owner pass over the
  /// containment edge log needs only this, and paying `definition`'s three heap reads per
  /// edge (~2.75M random reads into the mapped heap at kernel scale) to look at one byte was
  /// the bulk of that pass.
  pub fn node_kind(&self, row: usize) -> Option<SymbolKind> {
    self.kind.get(row).map(|&tag| SymbolKind::from_tag(tag))
  }

  /// Visit every File node with its path — the kind column gates the string decode, so a
  /// pass that relates files (co-change) touches 76k rows' strings at kernel scale, not 2.7M.
  /// On an unmapped disk-backed heap, reads each file's path via positional `pread` into one
  /// reused buffer so `strings.heap.tmp` is never mapped into RSS.
  pub fn for_each_file<F: FnMut(NodeId, &str)>(&self, mut visit: F) {
    let file_tag = SymbolKind::File.tag();
    if let Some(bytes) = self.heap.resident_bytes() {
      for row in 0..self.kind.len() {
        if self.kind[row] == file_tag {
          let off = self.path_off[row] as usize;
          let len = self.path_len[row] as usize;
          let path = std::str::from_utf8(&bytes[off..off + len]).unwrap_or("");
          visit(NodeId::new(row as u64), path);
        }
      }
      return;
    }
    let HeapStore::Disk { file, .. } = &self.heap else {
      unreachable!("resident_bytes handles Ram and Streaming");
    };
    let mut buf = Vec::new();
    for row in 0..self.kind.len() {
      if self.kind[row] == file_tag {
        let off = self.path_off[row];
        let len = self.path_len[row] as usize;
        buf.resize(len, 0);
        if len > 0 {
          read_exact_at(file, &mut buf, u64::from(off)).expect("disk heap read failed");
        }
        let path = std::str::from_utf8(&buf).unwrap_or("");
        visit(NodeId::new(row as u64), path);
      }
    }
  }

  /// Read one node's display name as an owned `String` without triggering a full-heap mmap
  /// on disk-backed heaps (used by sparse passes such as Route/Channel request matching).
  pub fn node_name_owned(&self, row: usize) -> Option<String> {
    if row >= self.kind.len() {
      return None;
    }
    let off = self.name_off[row];
    let len = self.name_len[row] as usize;
    if let Some(bytes) = self.heap.resident_bytes() {
      let s = std::str::from_utf8(&bytes[off as usize..off as usize + len]).unwrap_or("");
      return Some(s.to_owned());
    }
    let HeapStore::Disk { file, .. } = &self.heap else {
      unreachable!("resident_bytes handles Ram and Streaming");
    };
    let mut buf = vec![0u8; len];
    if len > 0 {
      read_exact_at(file, &mut buf, u64::from(off)).expect("disk heap read failed");
    }
    Some(String::from_utf8(buf).unwrap_or_default())
  }

  /// Visit definitions in `ranges` for symbol-table construction without mapping a disk-backed
  /// string heap into RSS. Skips `Import` rows (never inserted into the symbol table).
  pub fn visit_table_rows<F>(
    &self,
    ranges: &[Range<usize>],
    owner_of: &[Option<u32>],
    mut visit: F,
  ) where
    F: FnMut(TableRow<'_>),
  {
    let import_tag = SymbolKind::Import.tag();
    let file_tag = SymbolKind::File.tag();
    let mut last_owner_src: Option<u32> = None;

    if let Some(bytes) = self.heap.resident_bytes() {
      for row in ranges.iter().flat_map(Clone::clone) {
        let tag = self.kind[row];
        if tag == import_tag {
          continue;
        }
        let kind = SymbolKind::from_tag(tag);
        let id = NodeId::new(row as u64);
        let p_off = self.path_off[row];
        let p_len = self.path_len[row];
        let p_start = p_off as usize;
        let path = std::str::from_utf8(&bytes[p_start..p_start + p_len as usize]).unwrap_or("");
        if tag == file_tag {
          visit(TableRow {
            id,
            name: "",
            path,
            path_key: (p_off, p_len),
            kind,
            exported: self.flags[row] & 1 != 0,
            owner: None,
          });
          continue;
        }
        let n_off = self.name_off[row];
        let n_len = self.name_len[row];
        let n_start = n_off as usize;
        let name = std::str::from_utf8(&bytes[n_start..n_start + n_len as usize]).unwrap_or("");
        let owner = match owner_of[row] {
          None => None,
          Some(src) if (src as usize) >= self.kind.len() => None,
          Some(src) if last_owner_src == Some(src) => Some((src, None)),
          Some(src) => {
            last_owner_src = Some(src);
            let o_off = self.name_off[src as usize];
            let o_len = self.name_len[src as usize];
            let o_start = o_off as usize;
            let owner_name =
              std::str::from_utf8(&bytes[o_start..o_start + o_len as usize]).unwrap_or("");
            Some((src, Some(owner_name)))
          }
        };
        visit(TableRow {
          id,
          name,
          path,
          path_key: (p_off, p_len),
          kind,
          exported: self.flags[row] & 1 != 0,
          owner,
        });
      }
      return;
    }

    let HeapStore::Disk { file, len, .. } = &self.heap else {
      unreachable!("resident_bytes handles Ram and Streaming");
    };
    let threads = rayon::current_num_threads().max(1) as u64;
    // Scale per-thread read window to the heap and thread count so concurrent shards stay
    // bounded (~58 MiB total across 18 threads on a 935 MiB heap).
    let window_bytes = ((*len) / (threads * 16)).clamp(256 << 10, 4 << 20) as usize;
    let mut win_buf: Vec<u8> = Vec::new();
    let mut fallback_name: Vec<u8> = Vec::new();
    let mut cached_path_key: Option<(u32, u32)> = None;
    let mut cached_path_buf: Vec<u8> = Vec::new();
    let mut fallback_owner: Vec<u8> = Vec::new();

    for range in ranges {
      let mut cursor = range.start;
      while cursor < range.end {
        let mut win_start = u64::MAX;
        let mut win_end = 0u64;
        let mut chunk_end = cursor;
        // Window strictly on `name_off..name_off+name_len` (plus File rows' `path_off`):
        // non-File rows share one `path_off` written at the start of their file, which in a
        // multi-MB giant file sits megabytes behind `name_off` — merging `path_off` into the
        // window would collapse giant files into per-row fallback `pread`s. Instead, `path`
        // is cached per `(path_off, path_len)` (at most once per file).
        while chunk_end < range.end {
          let tag = self.kind[chunk_end];
          if tag == import_tag {
            chunk_end += 1;
            continue;
          }
          let mut row_start = win_start;
          let mut row_end = win_end;
          if tag == file_tag {
            let p_len = self.path_len[chunk_end];
            if p_len > 0 {
              let s = u64::from(self.path_off[chunk_end]);
              let e = s + u64::from(p_len);
              row_start = row_start.min(s);
              row_end = row_end.max(e);
            }
          } else {
            let n_len = self.name_len[chunk_end];
            if n_len > 0 {
              let s = u64::from(self.name_off[chunk_end]);
              let e = s + u64::from(n_len);
              row_start = row_start.min(s);
              row_end = row_end.max(e);
            }
          }
          let span = if row_start <= row_end {
            (row_end - row_start) as usize
          } else {
            0
          };
          if span > window_bytes {
            if chunk_end == cursor {
              chunk_end += 1;
            }
            break;
          }
          win_start = row_start;
          win_end = row_end;
          chunk_end += 1;
        }

        let has_win = win_start < win_end;
        if has_win {
          let win_len = (win_end - win_start) as usize;
          win_buf.resize(win_len, 0);
          read_exact_at(file, &mut win_buf, win_start).expect("disk heap window read failed");
        }

        for (offset, &tag) in self.kind[cursor..chunk_end].iter().enumerate() {
          if tag == import_tag {
            continue;
          }
          let row = cursor + offset;
          let kind = SymbolKind::from_tag(tag);
          let id = NodeId::new(row as u64);
          let p_off = self.path_off[row];
          let p_len = self.path_len[row];
          let p_key = (p_off, p_len);
          let path: &str = if p_len == 0 {
            ""
          } else if cached_path_key == Some(p_key) {
            std::str::from_utf8(&cached_path_buf).unwrap_or("")
          } else {
            let s = u64::from(p_off);
            let e = s + u64::from(p_len);
            cached_path_buf.resize(p_len as usize, 0);
            if has_win && s >= win_start && e <= win_end {
              let lo = (s - win_start) as usize;
              cached_path_buf.copy_from_slice(&win_buf[lo..lo + p_len as usize]);
            } else {
              read_exact_at(file, &mut cached_path_buf, s).expect("disk heap path read failed");
            }
            cached_path_key = Some(p_key);
            std::str::from_utf8(&cached_path_buf).unwrap_or("")
          };
          if tag == file_tag {
            visit(TableRow {
              id,
              name: "",
              path,
              path_key: p_key,
              kind,
              exported: self.flags[row] & 1 != 0,
              owner: None,
            });
            continue;
          }
          let n_off = self.name_off[row];
          let n_len = self.name_len[row];
          let name: &str = if n_len == 0 {
            ""
          } else {
            let s = u64::from(n_off);
            let e = s + u64::from(n_len);
            if has_win && s >= win_start && e <= win_end {
              let lo = (s - win_start) as usize;
              std::str::from_utf8(&win_buf[lo..lo + n_len as usize]).unwrap_or("")
            } else {
              fallback_name.resize(n_len as usize, 0);
              read_exact_at(file, &mut fallback_name, s).expect("disk heap name read failed");
              std::str::from_utf8(&fallback_name).unwrap_or("")
            }
          };
          let owner = match owner_of[row] {
            None => None,
            Some(src) if (src as usize) >= self.kind.len() => None,
            Some(src) if last_owner_src == Some(src) => Some((src, None)),
            Some(src) => {
              last_owner_src = Some(src);
              let o_off = self.name_off[src as usize];
              let o_len = self.name_len[src as usize];
              let owner_name: &str = if o_len == 0 {
                ""
              } else {
                let s = u64::from(o_off);
                let e = s + u64::from(o_len);
                if has_win && s >= win_start && e <= win_end {
                  let lo = (s - win_start) as usize;
                  std::str::from_utf8(&win_buf[lo..lo + o_len as usize]).unwrap_or("")
                } else {
                  fallback_owner.resize(o_len as usize, 0);
                  read_exact_at(file, &mut fallback_owner, s).expect("disk heap owner read failed");
                  std::str::from_utf8(&fallback_owner).unwrap_or("")
                }
              };
              Some((src, Some(owner_name)))
            }
          };
          visit(TableRow {
            id,
            name,
            path,
            path_key: p_key,
            kind,
            exported: self.flags[row] & 1 != 0,
            owner,
          });
        }
        cursor = chunk_end;
      }
    }
  }

  /// One interned definition by dense row (`row == id`): random access for sharded table
  /// builds, where contiguous row ranges are processed on independent threads (§7.5).
  pub fn definition(&self, row: usize) -> Option<(NodeId, &str, &str, SymbolKind, bool)> {
    if row >= self.kind.len() {
      return None;
    }
    Some((
      NodeId::new(row as u64),
      self.heap_str(self.name_off[row], self.name_len[row]),
      self.heap_str(self.path_off[row], self.path_len[row]),
      SymbolKind::from_tag(self.kind[row]),
      self.flags[row] & 1 != 0,
    ))
  }

  pub fn node_count(&self) -> usize {
    self.kind.len()
  }

  /// Current string-heap size in bytes. Names/paths/signatures are addressed with 32-bit
  /// offsets, so this is checked against the 4 GiB ceiling before the index is sealed.
  pub fn heap_len(&self) -> u64 {
    self.heap.len()
  }

  fn push_str(&mut self, s: &str) -> (u32, u32) {
    if let Some(&(off, len)) = self
      .shared_path
      .as_ref()
      .filter(|(text, _)| text == s)
      .map(|(_, at)| at)
    {
      return (off, len);
    }
    let off = self.heap.len() as u32;
    self.heap.append(s.as_bytes());
    (off, s.len() as u32)
  }

  /// Register `path` as the current file's shared heap string: subsequent `push_str` calls
  /// with the same text reuse one heap copy instead of appending a duplicate per node.
  fn shared_path_for(&mut self, path: &str) {
    let off = self.heap.len() as u32;
    self.heap.append(path.as_bytes());
    self.shared_path = Some((path.to_owned(), (off, path.len() as u32)));
  }

  fn heap_str(&self, off: u32, len: u32) -> &str {
    let start = off as usize;
    std::str::from_utf8(&self.heap.bytes()[start..start + len as usize]).unwrap_or("")
  }

  /// Seal the accumulated nodes into a `.vseg` node segment + string heap and compact the edges
  /// into CSR/CSC (§9.3), returning a queryable graph.
  ///
  /// Columns stream into the segment one at a time — each is taken out of the writer, copied,
  /// and freed before the next is touched — so peak transient memory during seal is one
  /// column's worth, not a second full copy of every column at once. The edge log is likewise
  /// dropped as soon as the compacted graph exists.
  pub fn seal(mut self) -> Kg {
    crate::phase_stamp("seal: scc");
    let n = self.kind.len() as u32;
    // Strongly-connected-component sizes over calls edges (B6 v1.5): computed here from
    // the finished edge log — a DERIVED column, so shard absorption has nothing to merge
    // and the absorb/shrink column discipline does not apply to it.
    let scc = crate::scc::scc_sizes(n as usize, &self.edges);
    crate::phase_stamp("seal: columns");
    drop(std::mem::take(&mut self.canonical));

    // The builder borrows the writer's columns directly — zero copies into the builder (the
    // previous owned form copied every column once into the builder and again into the output
    // buffer). The only materialization is the output buffer itself; the columns are freed
    // immediately after, BEFORE edge compaction, so peak transient memory during seal is
    // strictly lower than the old one-column-at-a-time streaming dance.
    let nodes = {
      let mut builder = SegmentBuilder::new(0);
      builder.add_u8("kind", &self.kind).unwrap();
      builder.add_u32("name_off", &self.name_off).unwrap();
      builder.add_u32("name_len", &self.name_len).unwrap();
      builder.add_u32("path_off", &self.path_off).unwrap();
      builder.add_u32("path_len", &self.path_len).unwrap();
      builder.add_u32("sig_off", &self.sig_off).unwrap();
      builder.add_u32("sig_len", &self.sig_len).unwrap();
      builder.add_u64("content_hash", &self.content_hash).unwrap();
      builder.add_u64("eid_lo", &self.eid_lo).unwrap();
      builder.add_u64("eid_hi", &self.eid_hi).unwrap();
      builder.add_u8("flags", &self.flags).unwrap();
      builder.add_u32("span_start", &self.span_start).unwrap();
      builder.add_u32("span_end", &self.span_end).unwrap();
      builder.add_u32("scc_size", &scc).unwrap();
      Segment::open_owned(builder.build().unwrap()).unwrap()
    };
    drop(std::mem::take(&mut self.kind));
    drop(std::mem::take(&mut self.name_off));
    drop(std::mem::take(&mut self.name_len));
    drop(std::mem::take(&mut self.path_off));
    drop(std::mem::take(&mut self.path_len));
    drop(std::mem::take(&mut self.sig_off));
    drop(std::mem::take(&mut self.sig_len));
    drop(std::mem::take(&mut self.content_hash));
    drop(std::mem::take(&mut self.eid_lo));
    drop(std::mem::take(&mut self.eid_hi));
    drop(std::mem::take(&mut self.flags));
    drop(std::mem::take(&mut self.span_start));
    drop(std::mem::take(&mut self.span_end));
    drop(scc);

    crate::phase_stamp("seal: compact");
    let edges = std::mem::take(&mut self.edges);
    // The one CSC law (P4.3): the in-coming CSC is scattered over the SRC-MAJOR enumeration,
    // never the raw interleaved log. Every other producer of a graph — the bucketed edge
    // slabs rebuilt on load (`edgestore::load_graph`), the compose lanes' `Graph::from_parts`
    // over slab order, the retained seal below — enumerates src-major, so a sealed graph and
    // any graph rebuilt from its slabs are bit-identical, per-destination adjacency order
    // included. The writer once carried an opt-in flag for this that nothing set: cold
    // builds sealed in log order while every incremental lane sealed src-major, and the
    // derived `graph.bin` caches of a cold and an incremental generation for the same tree
    // differed in 718 incoming rows (ast-grep, 2026-09-05) — same edges, different order,
    // which bounded traversals and tie-breaks can observe.
    let graph = Graph::compact_src_major(n, &edges);
    drop(edges);
    crate::phase_stamp("seal: kg assemble");

    let mut directory = SegmentDirectory::new();
    directory.insert(0, n as u64, 0);

    match self.heap {
      HeapStore::Ram(heap) => Kg::new(nodes, heap, graph, directory),
      HeapStore::Disk {
        file,
        len,
        path,
        mapped,
      } => Kg::with_disk_heap(nodes, file, len as usize, path, mapped, graph, directory),
      HeapStore::Streaming { .. } => {
        unreachable!("finalize_streamed_heap runs before seal on the streaming path")
      }
    }
    .expect("sealed segment carries every column the builder just wrote")
  }
}

/// One retained file's footprint inside a long-lived writer — everything a canonical-order
/// seal needs to gather it back out: its contiguous row block, its heap slice, and its
/// containment edge range. All three are contiguous by construction: `absorb` (and direct
/// sequential ingest) appends a file's rows, heap bytes, and containment edges as one block.
#[derive(Debug, Clone)]
pub struct FileBlock {
  pub rows: Range<u32>,
  pub heap: Range<u64>,
  pub edges: Range<u32>,
}

impl KgWriter {
  /// Total edges recorded so far — the containment **watermark** a retained writer captures
  /// after its last ingest, so each re-link can roll resolution edges back with
  /// [`KgWriter::truncate_edges`].
  pub fn edges_len(&self) -> usize {
    self.edges.len()
  }

  /// Roll the edge log back to `len` (see [`KgWriter::edges_len`]).
  pub fn truncate_edges(&mut self, len: usize) {
    self.edges.truncate(len);
  }

  /// Seal in **canonical order**: gather only the rows/heap/edges of `blocks` (alive files,
  /// pre-sorted by path by the caller), renumbering ids densely in that order — the exact
  /// assignment a from-scratch build of the same live file set produces, so the sealed
  /// segment, heap, and graph are byte-identical to that build's.
  ///
  /// `resolution_edges_from` is the containment watermark: edges before it are per-file
  /// containment (gathered per block, both endpoints alive by construction); edges at or
  /// after it are this link's resolution edges (remapped through the same id LUT). The
  /// tombstoned rows left behind by retract-and-append edits are simply never gathered.
  /// Also returns the old→new id LUT (dead rows hold `u32::MAX`): a retained caller remaps
  /// its evidence rows through the same permutation the edges took, so sidecar ids and
  /// sealed ids can never disagree. Borrows the writer — a retained daemon seals a snapshot
  /// per link and keeps ingesting into the same writer afterward.
  pub fn seal_canonical(
    &self,
    blocks: &[FileBlock],
    resolution_edges_from: usize,
  ) -> (Kg, Vec<u32>) {
    let tail: Vec<(u32, u32, EdgeType)> = (resolution_edges_from..self.edges.len())
      .map(|i| self.edges.triple(i))
      .collect();
    self.seal_canonical_with(blocks, tail.into_iter())
  }

  /// The core canonical seal: containment edges gathered per block, this link's resolution
  /// edges supplied by the caller — already in the emission order a from-scratch resolve
  /// produces (the retained daemon keeps them in per-file buckets and chains them in
  /// canonical file order, which IS that order).
  pub fn seal_canonical_with(
    &self,
    blocks: &[FileBlock],
    resolution: impl Iterator<Item = (u32, u32, EdgeType)> + Send,
  ) -> (Kg, Vec<u32>) {
    crate::phase_stamp("seal-canonical: gather");

    let total_rows: usize = blocks.iter().map(|b| b.rows.len()).sum();
    // Old→new id LUT; dead rows keep u32::MAX and must never appear in a surviving edge.
    let mut lut = vec![u32::MAX; self.kind.len()];
    let mut next = 0u32;
    for block in blocks {
      for old in block.rows.clone() {
        lut[old as usize] = next;
        next += 1;
      }
    }

    fn gather<T: Copy>(col: &[T], blocks: &[FileBlock], total: usize) -> Vec<T> {
      let mut out = Vec::with_capacity(total);
      for block in blocks {
        out.extend_from_slice(&col[block.rows.start as usize..block.rows.end as usize]);
      }
      out
    }

    // Heap deltas first (serial prefix sums), then every gather — 13 columns and the heap
    // bytes — fans out in parallel: each is an independent pure copy, and the serial form
    // left this ~memcpy phase on one core (~45ms at kernel scale).
    let heap_total: usize = blocks.iter().map(|b| (b.heap.end - b.heap.start) as usize).sum();
    let mut heap_delta = Vec::with_capacity(blocks.len());
    let mut heap_cursor = 0i64;
    for block in blocks {
      heap_delta.push(heap_cursor - block.heap.start as i64);
      heap_cursor += (block.heap.end - block.heap.start) as i64;
    }
    let gather_off = |col: &[u32]| -> Vec<u32> {
      let mut out = Vec::with_capacity(total_rows);
      for (block, delta) in blocks.iter().zip(&heap_delta) {
        out.extend(
          col[block.rows.start as usize..block.rows.end as usize]
            .iter()
            .map(|&off| (off as i64 + delta) as u32),
        );
      }
      out
    };
    let gather_heap = || {
      let mut out = Vec::with_capacity(heap_total);
      for block in blocks {
        out.extend_from_slice(
          &self.heap.bytes()[block.heap.start as usize..block.heap.end as usize],
        );
      }
      out
    };

    let (
      (((kind, name_off), (name_len, path_off)), ((path_len, sig_off), (sig_len, content_hash))),
      (((eid_lo, eid_hi), (flags, span_start)), (span_end, new_heap)),
    ) = rayon::join(
      || {
        rayon::join(
          || {
            rayon::join(
              || rayon::join(|| gather(&self.kind, blocks, total_rows), || gather_off(&self.name_off)),
              || rayon::join(|| gather(&self.name_len, blocks, total_rows), || gather_off(&self.path_off)),
            )
          },
          || {
            rayon::join(
              || rayon::join(|| gather(&self.path_len, blocks, total_rows), || gather_off(&self.sig_off)),
              || {
                rayon::join(
                  || gather(&self.sig_len, blocks, total_rows),
                  || gather(&self.content_hash, blocks, total_rows),
                )
              },
            )
          },
        )
      },
      || {
        rayon::join(
          || {
            rayon::join(
              || rayon::join(|| gather(&self.eid_lo, blocks, total_rows), || gather(&self.eid_hi, blocks, total_rows)),
              || rayon::join(|| gather(&self.flags, blocks, total_rows), || gather(&self.span_start, blocks, total_rows)),
            )
          },
          || rayon::join(|| gather(&self.span_end, blocks, total_rows), gather_heap),
        )
      },
    );

    let n = total_rows as u32;
    crate::phase_stamp("seal-canonical: edges");
    // Remap the surviving edge log into canonical id space FIRST — both remaining tracks
    // consume it: the graph compacts it, and the node segment's derived `scc_size` column
    // must be computed over exactly these edges (component sizes are permutation-invariant,
    // but the writer-space log still holds retired blocks' edges, so remap-then-compute is
    // the only order that matches a scratch build's plain seal).
    let mut new_edges = EdgeLog::new();
    for block in blocks {
      for i in block.edges.start as usize..block.edges.end as usize {
        let (src, dst, etype) = self.edges.triple(i);
        let (s, d) = (lut[src as usize], lut[dst as usize]);
        debug_assert!(
          s != u32::MAX && d != u32::MAX,
          "containment edge touches a dead row"
        );
        if s != u32::MAX && d != u32::MAX {
          new_edges.push(s, d, etype);
        }
      }
    }
    for (src, dst, etype) in resolution {
      let (s, d) = (lut[src as usize], lut[dst as usize]);
      debug_assert!(
        s != u32::MAX && d != u32::MAX,
        "resolution edge touches a dead row"
      );
      if s != u32::MAX && d != u32::MAX {
        new_edges.push(s, d, etype);
      }
    }
    let scc = crate::scc::scc_sizes(n as usize, &new_edges);
    crate::phase_stamp("seal-canonical: tracks");
    // Three independent tracks fan out: the node segment (zone maps + whole-segment digest),
    // the in-memory name index (hash + sort over the gathered name column — the very pairs
    // `build_names_index` would recompute from the sealed segment afterwards), and the graph
    // (edge remap through the LUT + CSR/CSC compaction). Serially these were four ~25ms
    // blocks on the serve path; the critical path is now the longest single track.
    let ((nodes, names), graph) = rayon::join(
      || {
        rayon::join(
          || {
            let mut builder = SegmentBuilder::new(0);
            builder.add_u8("kind", &kind).unwrap();
            builder.add_u32("name_off", &name_off).unwrap();
            builder.add_u32("name_len", &name_len).unwrap();
            builder.add_u32("path_off", &path_off).unwrap();
            builder.add_u32("path_len", &path_len).unwrap();
            builder.add_u32("sig_off", &sig_off).unwrap();
            builder.add_u32("sig_len", &sig_len).unwrap();
            builder.add_u64("content_hash", &content_hash).unwrap();
            builder.add_u64("eid_lo", &eid_lo).unwrap();
            builder.add_u64("eid_hi", &eid_hi).unwrap();
            builder.add_u8("flags", &flags).unwrap();
            builder.add_u32("span_start", &span_start).unwrap();
            builder.add_u32("span_end", &span_end).unwrap();
            builder.add_u32("scc_size", &scc).unwrap();
            Segment::open_owned(builder.build().unwrap()).unwrap()
          },
          || {
            use rayon::prelude::*;
            // Same pairs, same order as Kg::build_names_index over the sealed graph: every
            // row's (xxh3(name), id), sorted by (hash, id).
            let mut pairs: Vec<(u64, u64)> = (0..total_rows as u64)
              .into_par_iter()
              .filter_map(|i| {
                let off = name_off[i as usize] as usize;
                let len = name_len[i as usize] as usize;
                let name = std::str::from_utf8(new_heap.get(off..off + len)?).ok()?;
                Some((xxhash_rust::xxh3::xxh3_64(name.as_bytes()), i))
              })
              .collect();
            pairs.par_sort_unstable();
            let hashes: Vec<u64> = pairs.iter().map(|&(h, _)| h).collect();
            let ids: Vec<u64> = pairs.iter().map(|&(_, i)| i).collect();
            (hashes, ids)
          },
        )
      },
      // The one CSC law — see `seal`.
      || Graph::compact_src_major(n, &new_edges),
    );
    crate::phase_stamp("seal-canonical: assemble kg");

    let mut directory = SegmentDirectory::new();
    directory.insert(0, n as u64, 0);
    let mut kg = Kg::new(nodes, new_heap, graph, directory)
      .expect("sealed segment carries every column the builder just wrote");
    let (hashes, ids) = names;
    kg.set_names_index(hashes, ids);
    crate::phase_stamp("seal-canonical: done");
    (kg, lut)
  }
}

/// The within-file entity paths for a file's outline, in **layout order**: index 0 is the file
/// (entity `""`), then each item immediately followed by its members — exactly the order
/// [`KgWriter::ingest_file_with_spans`] walks and `local_layout` reproduces for reference
/// attribution. Same-named siblings are disambiguated by their **signature**, so overloads
/// (`f(int)` vs `f(str)`, `T.m()` vs `T.m(x)`) never collapse onto one identity. Both the writer
/// (which keys node identity on the entity path) and reference attribution consume this, keeping
/// the two conventions in lockstep.
pub fn layout_entity_paths(items: &[OutlineItem<'_>]) -> Vec<String> {
  let mut out = Vec::with_capacity(1 + items.iter().map(|i| 1 + i.members.len()).sum::<usize>());
  out.push(String::new()); // the file node
  for item in items {
    let kind = SymbolKind::from_symbol_type(item.entry.symbol_type, item.is_import);
    out.push(disambiguated_entity_path(
      None,
      item.entry.name.as_ref(),
      kind,
      item.entry.signature.as_ref(),
    ));
    for member in &item.members {
      let mkind = SymbolKind::from_symbol_type(member.entry.symbol_type, false);
      out.push(disambiguated_entity_path(
        Some(item.entry.name.as_ref()),
        member.entry.name.as_ref(),
        mkind,
        member.entry.signature.as_ref(),
      ));
    }
  }
  out
}

/// One entity path: the owner-qualified name, plus a signature discriminator **only for
/// overloadable (callable) kinds with a non-empty signature**. This splits overloads (`f(int)`
/// vs `f(str)`, `T.m()` vs `T.m(x)`) while leaving non-callables — types, `impl` blocks, fields,
/// imports — on their bare name, so `impl Reader` still merges into `struct Reader` and a
/// re-opened type keeps one identity. `0x1f` (unit separator) cannot appear in a source
/// identifier or an extracted signature, so it can never shift a component boundary and collide
/// two distinct entities.
fn disambiguated_entity_path(
  owner: Option<&str>,
  name: &str,
  kind: SymbolKind,
  signature: &str,
) -> String {
  let mut out = String::new();
  write_entity_path_into(owner, name, kind, signature, &mut out);
  out
}

/// Render one entity path into a reused buffer (cleared first) — the SINGLE writer of the
/// identity convention: `[owner.]name`, plus the `\u{1f}` signature discriminator only for
/// overloadable kinds with a non-empty signature (see [`disambiguated_entity_path`] for the
/// why). Everything that names an entity — [`layout_entity_paths`], the ingest walk's inline
/// rendering, [`EntityIdentity`] — routes through here, so the conventions cannot drift.
fn write_entity_path_into(
  owner: Option<&str>,
  name: &str,
  kind: SymbolKind,
  signature: &str,
  out: &mut String,
) {
  out.clear();
  if let Some(o) = owner {
    out.push_str(o);
    out.push('.');
  }
  out.push_str(name);
  if kind.is_overloadable() && !signature.is_empty() {
    out.push('\u{1f}');
    out.push_str(signature);
  }
}

/// One layout position's identity, **borrowed** from the outline items — the same data
/// [`layout_entity_paths`] renders, without the `String`. Reference attribution needs only the
/// *owner segment* of an entity path (its first `.`-segment, for `self.`/`Self::` receiver
/// classification), so the extraction worker keeps a `Vec<EntityIdentity>` (one allocation per
/// file) instead of a rendered path per entity and reconstructs the segment on demand.
#[derive(Clone, Copy, Debug)]
pub struct EntityIdentity<'a> {
  owner: Option<&'a str>,
  name: &'a str,
  /// The signature **iff the discriminator would be appended** (overloadable kind, non-empty
  /// signature) — empty otherwise, so reconstruction never re-decides the condition.
  sig: &'a str,
}

impl<'a> EntityIdentity<'a> {
  /// The file node's identity (layout index 0, entity path `""`).
  pub const FILE: EntityIdentity<'static> = EntityIdentity { owner: None, name: "", sig: "" };

  pub fn new(owner: Option<&'a str>, name: &'a str, kind: SymbolKind, signature: &'a str) -> Self {
    let sig = if kind.is_overloadable() && !signature.is_empty() {
      signature
    } else {
      ""
    };
    EntityIdentity { owner, name, sig }
  }

  /// Exactly `path.split('.').next()` filtered to non-empty — where `path` is what
  /// [`disambiguated_entity_path`] would render for this identity — computed without building
  /// the path (pinned against the rendered form by `entity_identity_tests`). Only the rare
  /// `name\u{1f}signature` composite (top-level overloadable, dot-free name) must allocate.
  pub fn owner_segment(&self) -> Option<String> {
    if let Some(owner) = self.owner {
      // `owner.name…`: the first `.`-segment ends inside (or exactly at the end of) `owner`.
      let segment = &owner[..owner.find('.').unwrap_or(owner.len())];
      return (!segment.is_empty()).then(|| segment.to_string());
    }
    if let Some(dot) = self.name.find('.') {
      let segment = &self.name[..dot];
      return (!segment.is_empty()).then(|| segment.to_string());
    }
    if !self.sig.is_empty() {
      // `name\u{1f}sig…`: the segment crosses the separator — the one case that must build.
      let sig_head = &self.sig[..self.sig.find('.').unwrap_or(self.sig.len())];
      let mut segment = String::with_capacity(self.name.len() + 1 + sig_head.len());
      segment.push_str(self.name);
      segment.push('\u{1f}');
      segment.push_str(sig_head);
      return Some(segment); // contains `\u{1f}`, so never empty
    }
    (!self.name.is_empty()).then(|| self.name.to_string())
  }
}

/// [`layout_entity_paths`], borrowed: the same layout order (file, then each item immediately
/// followed by its members) carrying [`EntityIdentity`] views instead of rendered `String`s.
pub fn layout_entity_identities<'a>(items: &'a [OutlineItem<'_>]) -> Vec<EntityIdentity<'a>> {
  let mut out = Vec::with_capacity(1 + items.iter().map(|i| 1 + i.members.len()).sum::<usize>());
  out.push(EntityIdentity::FILE);
  for item in items {
    let kind = SymbolKind::from_symbol_type(item.entry.symbol_type, item.is_import);
    out.push(EntityIdentity::new(
      None,
      item.entry.name.as_ref(),
      kind,
      item.entry.signature.as_ref(),
    ));
    for member in &item.members {
      let mkind = SymbolKind::from_symbol_type(member.entry.symbol_type, false);
      out.push(EntityIdentity::new(
        Some(item.entry.name.as_ref()),
        member.entry.name.as_ref(),
        mkind,
        member.entry.signature.as_ref(),
      ));
    }
  }
  out
}

/// Clamp a byte range to the u32 column space (files past 4 GiB store a saturated span).
fn clamp_span(range: &Range<usize>) -> (u32, u32) {
  (
    range.start.min(u32::MAX as usize) as u32,
    range.end.min(u32::MAX as usize) as u32,
  )
}

fn content_hash(parts: &[&str]) -> u64 {
  let mut hasher = std::collections::hash_map::DefaultHasher::new();
  for part in parts {
    part.hash(&mut hasher);
  }
  hasher.finish()
}

#[cfg(test)]
mod entity_identity_tests {
  use super::*;

  /// `owner_segment` reconstructs `rendered_path.split('.').next()` (non-empty-filtered)
  /// without building the path. One case per branch of the reconstruction, expected segment
  /// written literally — the drift anchor between the borrowed identity and the rendered
  /// convention.
  #[test]
  fn owner_segment_matches_rendered_path_split() {
    // (owner, name, kind, signature, expected segment)
    type Case<'a> = (Option<&'a str>, &'a str, SymbolKind, &'a str, Option<&'a str>);
    let cases: &[Case<'_>] = &[
      // Layout index 0: the file node — empty path, no owner.
      (None, "", SymbolKind::File, "", None),
      // Member of a plain-named item: segment = the owner.
      (Some("Kg"), "load", SymbolKind::Method, "(x)", Some("Kg")),
      // Member of a dotted item name (Lua `function M.sub.f()` shapes): the owner's head.
      (Some("M.sub"), "f", SymbolKind::Method, "", Some("M")),
      // Top-level dotted name: the name's head.
      (None, "Foo.bar", SymbolKind::Function, "", Some("Foo")),
      // Non-overloadable kind: bare name, signature never appended.
      (None, "Reader", SymbolKind::Struct, "(ignored)", Some("Reader")),
      // Top-level overloadable with a signature: the segment crosses the `\u{1f}` separator
      // and swallows the signature up to ITS first dot — the one case that must build.
      (None, "f", SymbolKind::Function, "(int)", Some("f\u{1f}(int)")),
      (None, "f", SymbolKind::Function, "(a.b)", Some("f\u{1f}(a")),
    ];
    for &(owner, name, kind, sig, want) in cases {
      let path = disambiguated_entity_path(owner, name, kind, sig);
      let split = path.split('.').next().unwrap_or(path.as_str());
      let rendered = (!split.is_empty()).then(|| split.to_string());
      let got = EntityIdentity::new(owner, name, kind, sig).owner_segment();
      assert_eq!(got, rendered, "reconstruction drifted from the rendered path {path:?}");
      assert_eq!(got.as_deref(), want, "segment spec changed for path {path:?}");
    }
  }

  /// Disk-backed `HeapStore::Disk` and `HeapSlab::Disk` produce bit-identical `for_each_file`,
  /// `node_name_owned`, `visit_table_rows` (including giant path-to-name offsets spanning
  /// multiple windows and cross-window owners), bucketed save, and `names.idx` without
  /// triggering a full-file mmap.
  #[test]
  fn disk_backed_heap_matches_ram_heap_without_mapping() {
    let dir = std::env::temp_dir().join(format!(
      "vorpal-disk-heap-test-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    let ram_out = dir.join("ram");
    let disk_out = dir.join("disk");
    std::fs::create_dir_all(&ram_out).unwrap();
    std::fs::create_dir_all(&disk_out).unwrap();

    let populate = |w: &mut KgWriter| {
      let mut shard = KgWriter::new();
      let path_a = "/repo/a.c";
      shard.shared_path_for(path_a);
      let file_a = shard.define(NodeDef {
        kind: SymbolKind::File,
        name: path_a,
        entity_path: "",
        path: path_a,
        signature: "",
        exported: true,
        content_hash: 1,
        span: (0, 0),
      });
      let owner_a = shard.define(NodeDef {
        kind: SymbolKind::Struct,
        name: "BigOwner",
        entity_path: "BigOwner",
        path: path_a,
        signature: &"x".repeat(300_000),
        exported: true,
        content_hash: 2,
        span: (1, 100),
      });
      shard.add_edge(file_a, owner_a, EdgeType::DEFINES);
      // Push enough signature bytes to push the next member's name past a 256 KiB window from
      // both `path_a` and `BigOwner`.
      let member_a = shard.define(NodeDef {
        kind: SymbolKind::Method,
        name: "distant_member",
        entity_path: "BigOwner.distant_member",
        path: path_a,
        signature: "(int)",
        exported: true,
        content_hash: 3,
        span: (10, 20),
      });
      shard.add_edge(owner_a, member_a, EdgeType::HAS_METHOD);
      let route_a = shard.define(NodeDef {
        kind: SymbolKind::Route,
        name: "GET /health",
        entity_path: "GET /health",
        path: path_a,
        signature: "",
        exported: false,
        content_hash: 4,
        span: (30, 40),
      });
      shard.add_edge(file_a, route_a, EdgeType::DEFINES);
      w.absorb(&mut shard);
    };

    let mut ram_w = KgWriter::new();
    populate(&mut ram_w);

    let heap_tmp = disk_out.join("strings.heap.tmp");
    let mut disk_w = KgWriter::new();
    disk_w.stream_heap_to(&heap_tmp).unwrap();
    populate(&mut disk_w);
    disk_w.finalize_streamed_heap().unwrap();

    // Verify `for_each_file` parity.
    let mut ram_files = Vec::new();
    ram_w.for_each_file(|id, p| ram_files.push((id.raw(), p.to_owned())));
    let mut disk_files = Vec::new();
    disk_w.for_each_file(|id, p| disk_files.push((id.raw(), p.to_owned())));
    assert_eq!(disk_files, ram_files);

    // Verify `node_name_owned` parity.
    for row in 0..ram_w.node_count() {
      assert_eq!(disk_w.node_name_owned(row), ram_w.node_name_owned(row));
    }

    // Verify `visit_table_rows` parity (including cross-window owner lookup).
    let owner_of = vec![None, None, Some(1u32), None];
    let collect_rows = |w: &KgWriter| {
      let mut out = Vec::new();
      let mut last_owner: Option<(u32, String)> = None;
      w.visit_table_rows(std::slice::from_ref(&(0..w.node_count())), &owner_of, |r| {
        let owner_resolved = match r.owner {
          None => None,
          Some((src, None)) => last_owner
            .as_ref()
            .filter(|(s, _)| *s == src)
            .map(|(_, n)| n.clone()),
          Some((src, Some(name))) => {
            last_owner = Some((src, name.to_owned()));
            Some(name.to_owned())
          }
        };
        out.push((
          r.id.raw(),
          r.name.to_owned(),
          r.path.to_owned(),
          r.path_key,
          r.kind,
          r.exported,
          owner_resolved,
        ));
      });
      out
    };
    assert_eq!(collect_rows(&disk_w), collect_rows(&ram_w));

    // Confirm `HeapStore::Disk` stayed unmapped across every cold-path read above.
    assert!(
      disk_w.heap.resident_bytes().is_none(),
      "cold writer reads must not trigger lazy full-heap mmap"
    );

    // Verify sealed bucketed save + names.idx are byte-identical to RAM seal.
    let layout = crate::kg::SegmentLayout::Bucketed {
      tree_root: "/repo".to_owned(),
      prior: None,
      live_files: 1,
    };
    let ram_kg = ram_w.seal();
    let disk_kg = disk_w.seal();
    assert!(
      !disk_kg.disk_heap_is_mapped(),
      "seal must not trigger lazy full-heap mmap"
    );
    ram_kg.save_with(&ram_out, &layout).unwrap();
    disk_kg.save_with(&disk_out, &layout).unwrap();
    assert!(
      !disk_kg.disk_heap_is_mapped(),
      "bucketed save must not trigger lazy full-heap mmap"
    );

    for rel in ["nodes/toc.bin", "nodes/0000.vseg", "nodes/0000.heap", "names.idx"] {
      assert_eq!(
        std::fs::read(disk_out.join(rel)).unwrap(),
        std::fs::read(ram_out.join(rel)).unwrap(),
        "bucketed artifact {rel} diverged between disk and RAM heap"
      );
    }

    // Sweep temp heap file after bucketed save and verify live slice queries map from the
    // retained open file descriptor without ENOENT.
    std::fs::remove_file(&heap_tmp).unwrap();
    assert!(!heap_tmp.exists());
    assert!(
      !disk_kg.disk_heap_is_mapped(),
      "unlinking temp heap before query must still leave heap unmapped"
    );
    assert_eq!(disk_kg.node_name(NodeId::new(2)), Some("distant_member"));
    assert_eq!(
      disk_kg.node_name(NodeId::new(2)),
      ram_kg.node_name(NodeId::new(2))
    );
    assert_eq!(disk_kg.node_path(NodeId::new(2)), Some("/repo/a.c"));
    assert_eq!(disk_kg.node(NodeId::new(2)), ram_kg.node(NodeId::new(2)));
    assert!(
      disk_kg.disk_heap_is_mapped(),
      "slice query should lazily materialize the mapping from the open fd"
    );

    let _ = std::fs::remove_dir_all(&dir);
  }

  /// Flat save renames `strings.heap.tmp -> strings.heap`, and writer/sealed-Kg callers may
  /// unlink `strings.heap.tmp`; both `HeapStore::Disk::bytes` and `HeapSlab::Disk::as_bytes`
  /// must lazily map the retained open file descriptor while staying unmapped through seal & save.
  #[test]
  fn disk_backed_heap_survives_flat_save_rename_and_writer_unlink() {
    let dir = std::env::temp_dir().join(format!(
      "vorpal-disk-heap-flat-test-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    let flat_dir = dir.join("flat");
    let writer_dir = dir.join("writer");
    std::fs::create_dir_all(&flat_dir).unwrap();
    std::fs::create_dir_all(&writer_dir).unwrap();

    let populate = |w: &mut KgWriter| {
      let mut shard = KgWriter::new();
      let path_a = "/repo/a.c";
      shard.shared_path_for(path_a);
      let file_a = shard.define(NodeDef {
        kind: SymbolKind::File,
        name: path_a,
        entity_path: "",
        path: path_a,
        signature: "",
        exported: true,
        content_hash: 1,
        span: (0, 0),
      });
      let sym_a = shard.define(NodeDef {
        kind: SymbolKind::Struct,
        name: "MyStruct",
        entity_path: "MyStruct",
        path: path_a,
        signature: "struct MyStruct",
        exported: true,
        content_hash: 2,
        span: (1, 20),
      });
      shard.add_edge(file_a, sym_a, EdgeType::DEFINES);
      w.absorb(&mut shard);
    };

    // Part A: `Kg::save_with(Flat)` renames `strings.heap.tmp -> strings.heap`; live queries
    // (`node_name`, `node_path`, `node`, `build_names_index`, `nodes_named`) must succeed.
    let mut ram_w = KgWriter::new();
    populate(&mut ram_w);
    let mut ram_kg = ram_w.seal();

    let flat_tmp = flat_dir.join("strings.heap.tmp");
    let mut flat_w = KgWriter::new();
    flat_w.stream_heap_to(&flat_tmp).unwrap();
    populate(&mut flat_w);
    flat_w.finalize_streamed_heap().unwrap();
    let mut flat_kg = flat_w.seal();
    assert!(!flat_kg.disk_heap_is_mapped());

    flat_kg
      .save_with(&flat_dir, &crate::kg::SegmentLayout::Flat)
      .unwrap();
    assert!(!flat_tmp.exists(), "flat save must publish strings.heap.tmp via rename");
    assert!(flat_dir.join("strings.heap").is_file());
    assert!(
      !flat_kg.disk_heap_is_mapped(),
      "flat save must keep streamed heap unmapped"
    );

    assert_eq!(flat_kg.node_name(NodeId::new(1)), Some("MyStruct"));
    assert_eq!(flat_kg.node_path(NodeId::new(1)), Some("/repo/a.c"));
    assert_eq!(flat_kg.node(NodeId::new(1)), ram_kg.node(NodeId::new(1)));
    ram_kg.build_names_index();
    flat_kg.build_names_index();
    assert_eq!(flat_kg.nodes_named("MyStruct"), vec![NodeId::new(1)]);
    assert_eq!(flat_kg.nodes_named("MyStruct"), ram_kg.nodes_named("MyStruct"));
    assert!(flat_kg.disk_heap_is_mapped());

    // Re-running flat save on the same Kg after the initial rename must still succeed.
    flat_kg
      .save_with(&flat_dir, &crate::kg::SegmentLayout::Flat)
      .unwrap();
    assert!(flat_dir.join("strings.heap").is_file());

    // Part B: `HeapStore::Disk::bytes()` via `KgWriter::definition` survives `strings.heap.tmp`
    // unlink while staying unmapped beforehand.
    let writer_tmp = writer_dir.join("strings.heap.tmp");
    let mut disk_w = KgWriter::new();
    disk_w.stream_heap_to(&writer_tmp).unwrap();
    populate(&mut disk_w);
    disk_w.finalize_streamed_heap().unwrap();
    assert!(disk_w.heap.resident_bytes().is_none());
    std::fs::remove_file(&writer_tmp).unwrap();
    assert!(!writer_tmp.exists());
    let (id, name, path, kind, exported) = disk_w.definition(1).unwrap();
    assert_eq!(id, NodeId::new(1));
    assert_eq!(name, "MyStruct");
    assert_eq!(path, "/repo/a.c");
    assert_eq!(kind, SymbolKind::Struct);
    assert!(exported);
    assert!(disk_w.heap.resident_bytes().is_some());

    let _ = std::fs::remove_dir_all(&dir);
  }

  /// `visit_table_rows` must match between `Ram` and `Disk` heaps even when `owner_of` is
  /// shorter than `range.end` (empty with File/Import-only rows, trailing File/Import rows
  /// past `owner_of.len()`, and panicking identically on OOB non-File rows).
  #[test]
  fn visit_table_rows_disk_matches_ram_with_short_owner_of() {
    let dir = std::env::temp_dir().join(format!(
      "vorpal-visit-rows-short-owner-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // Case 1: only File and Import rows with empty `owner_of`.
    let populate_files_only = |w: &mut KgWriter| {
      let mut shard = KgWriter::new();
      let path_a = "/repo/only_file.c";
      shard.define(NodeDef {
        kind: SymbolKind::File,
        name: path_a,
        entity_path: "",
        path: path_a,
        signature: "",
        exported: true,
        content_hash: 1,
        span: (0, 0),
      });
      shard.define(NodeDef {
        kind: SymbolKind::Import,
        name: "stdio",
        entity_path: "stdio",
        path: path_a,
        signature: "",
        exported: false,
        content_hash: 2,
        span: (1, 10),
      });
      w.absorb(&mut shard);
    };

    let mut ram_w = KgWriter::new();
    populate_files_only(&mut ram_w);
    let mut disk_w = KgWriter::new();
    disk_w
      .stream_heap_to(&dir.join("files_only.heap.tmp"))
      .unwrap();
    populate_files_only(&mut disk_w);
    disk_w.finalize_streamed_heap().unwrap();

    let collect = |w: &KgWriter, range: Range<usize>, owner_of: &[Option<u32>]| {
      let mut seen = Vec::new();
      w.visit_table_rows(std::slice::from_ref(&range), owner_of, |r| {
        seen.push((r.id.raw(), r.kind, r.name.to_owned(), r.path.to_owned()));
      });
      seen
    };

    let ram_only = collect(&ram_w, 0..2, &[]);
    let disk_only = collect(&disk_w, 0..2, &[]);
    assert_eq!(
      ram_only,
      vec![(0, SymbolKind::File, String::new(), "/repo/only_file.c".to_owned())]
    );
    assert_eq!(disk_only, ram_only);
    assert!(disk_w.heap.resident_bytes().is_none());

    // Case 2: [File, Struct, File, Import] with `owner_of` covering only rows 0..2.
    let populate_mixed = |w: &mut KgWriter| {
      let mut shard = KgWriter::new();
      shard.define(NodeDef {
        kind: SymbolKind::File,
        name: "/repo/a.c",
        entity_path: "",
        path: "/repo/a.c",
        signature: "",
        exported: true,
        content_hash: 10,
        span: (0, 0),
      });
      shard.define(NodeDef {
        kind: SymbolKind::Struct,
        name: "Alpha",
        entity_path: "Alpha",
        path: "/repo/a.c",
        signature: "struct Alpha",
        exported: true,
        content_hash: 11,
        span: (1, 5),
      });
      shard.define(NodeDef {
        kind: SymbolKind::File,
        name: "/repo/b.c",
        entity_path: "",
        path: "/repo/b.c",
        signature: "",
        exported: true,
        content_hash: 12,
        span: (0, 0),
      });
      shard.define(NodeDef {
        kind: SymbolKind::Import,
        name: "dep",
        entity_path: "dep",
        path: "/repo/b.c",
        signature: "",
        exported: false,
        content_hash: 13,
        span: (1, 4),
      });
      w.absorb(&mut shard);
    };

    let mut ram_m = KgWriter::new();
    populate_mixed(&mut ram_m);
    let mut disk_m = KgWriter::new();
    disk_m
      .stream_heap_to(&dir.join("mixed.heap.tmp"))
      .unwrap();
    populate_mixed(&mut disk_m);
    disk_m.finalize_streamed_heap().unwrap();

    let short_owners = [None, None];
    let ram_mixed = collect(&ram_m, 0..4, &short_owners);
    let disk_mixed = collect(&disk_m, 0..4, &short_owners);
    assert_eq!(
      ram_mixed,
      vec![
        (0, SymbolKind::File, String::new(), "/repo/a.c".to_owned()),
        (1, SymbolKind::Struct, "Alpha".to_owned(), "/repo/a.c".to_owned()),
        (2, SymbolKind::File, String::new(), "/repo/b.c".to_owned()),
      ]
    );
    assert_eq!(disk_mixed, ram_mixed);
    assert!(disk_m.heap.resident_bytes().is_none());

    // Case 3: non-File row past `owner_of.len()` panics identically instead of silently dropping.
    let ram_oob = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      collect(&ram_m, 0..2, &[])
    }));
    let disk_oob = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      collect(&disk_m, 0..2, &[])
    }));
    assert!(ram_oob.is_err());
    assert!(disk_oob.is_err());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn read_exact_at_reads_ranges_and_reports_unexpected_eof() {
    let path = std::env::temp_dir().join(format!(
      "vorpal-read-exact-at-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    std::fs::write(&path, b"0123456789abcdef").unwrap();
    let file = std::fs::File::open(&path).unwrap();

    let mut empty = [];
    read_exact_at(&file, &mut empty, 0).unwrap();

    let mut mid = [0u8; 6];
    read_exact_at(&file, &mut mid, 4).unwrap();
    assert_eq!(&mid, b"456789");

    let mut past_eof = [0u8; 8];
    let err = read_exact_at(&file, &mut past_eof, 12).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);

    let _ = std::fs::remove_file(&path);
  }

  #[test]
  fn ingest_file_with_spans_emits_transparent_container_defines_and_guards_out_of_order_items() {
    use std::borrow::Cow;
    use vorpal_outline::model::{
      EntryRole, OutlineEntry, OutlineItem, SourcePosition, SourceRange, SymbolType,
    };

    let mk_item = |symbol_type: SymbolType,
                   name: &'static str,
                   sig: &'static str,
                   start: usize,
                   end: usize,
                   is_import: bool| OutlineItem {
      entry: OutlineEntry {
        role: EntryRole::Item,
        symbol_type,
        name: Cow::Borrowed(name),
        range: SourceRange {
          byte_offset: start..end,
          start: SourcePosition { line: 0, column: 0 },
          end: SourcePosition { line: 0, column: 0 },
        },
        signature: Cow::Borrowed(sig),
        ast_kind: Cow::Borrowed("item"),
      },
      is_import,
      is_exported: true,
      members: Vec::new(),
    };

    let items = vec![
      mk_item(SymbolType::Module, "ActiveRecord", "module ActiveRecord", 0, 200, false),
      mk_item(SymbolType::Function, "helper", "def helper", 10, 40, false),
      mk_item(SymbolType::Module, "NestedMod", "module NestedMod", 45, 195, false),
      mk_item(SymbolType::Class, "Base", "class Base", 50, 180, false),
      mk_item(SymbolType::Function, "save", "def save", 60, 100, false),
      mk_item(SymbolType::Module, "LateMod", "module LateMod", 250, 400, false),
      mk_item(SymbolType::Function, "same_span_sibling", "def same_span_sibling", 250, 400, false),
      mk_item(SymbolType::Function, "req", "require 'x'", 260, 280, true),
      mk_item(SymbolType::Function, "overhang", "def overhang", 380, 420, false),
      mk_item(SymbolType::Function, "out_of_order_route", "def out_of_order_route", 210, 230, false),
    ];

    let mut w = KgWriter::new();
    let spans = w.ingest_file_with_spans("/repo/lib/base.rb", &items);
    let file_id = spans[0].1;
    let active_record = spans[1].1;
    let helper = spans[2].1;
    let nested_mod = spans[3].1;
    let base = spans[4].1;
    let save = spans[5].1;
    let late_mod = spans[6].1;
    let same_span_sibling = spans[7].1;
    let req = spans[8].1;
    let overhang = spans[9].1;
    let out_of_order = spans[10].1;

    let kg = w.seal();
    let defines = |src: NodeId| -> Vec<NodeId> {
      kg.outgoing_with_confidence(src, EdgeType::DEFINES)
        .into_iter()
        .map(|(id, _)| id)
        .collect()
    };

    // File still DEFINES every item (alignment invariant).
    let file_defs = defines(file_id);
    for id in [
      active_record,
      helper,
      nested_mod,
      base,
      save,
      late_mod,
      same_span_sibling,
      req,
      overhang,
      out_of_order,
    ] {
      assert!(file_defs.contains(&id), "file must still DEFINE {id:?}");
    }

    // Transparent Module DEFINES edges attach to the innermost enclosing Module; non-Module
    // items (`Class`) do not push onto `containers` (they own their direct `item.members`).
    let ar_defs = defines(active_record);
    assert!(ar_defs.contains(&helper), "Module must DEFINE enclosed Function");
    assert!(ar_defs.contains(&nested_mod), "outer Module must DEFINE nested Module");
    assert!(
      !ar_defs.contains(&base),
      "outer Module must not steal DEFINES from inner Module"
    );
    let nested_defs = defines(nested_mod);
    assert!(nested_defs.contains(&base), "inner Module must DEFINE enclosed Class");
    assert!(
      !defines(base).contains(&save),
      "non-Module Class must not push onto transparent-module container stack"
    );

    // Same-span siblings, imports, overhanging spans, and out-of-order items never mis-attach.
    let late_defs = defines(late_mod);
    assert!(
      !late_defs.contains(&same_span_sibling),
      "identical-span sibling must not attach to container"
    );
    assert!(!late_defs.contains(&req), "imports must not attach to enclosing container");
    assert!(!late_defs.contains(&overhang), "item_end > pe must not attach");
    assert!(
      !late_defs.contains(&out_of_order),
      "out-of-order item_start < s must not attach to unrelated container"
    );
  }
}
