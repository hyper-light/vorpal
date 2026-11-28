//! The persisted lexical tier (IMPROVEMENTS #9, upgraded to BM25F in v3 and Block-Max
//! WAND + skip-block delta-varint compression in v4): a multi-field token →
//! `(node_id, tf0, tf1, tf2)` posting index serving BOTH:
//!
//! 1. **Exact/subset name lookup** (`Postings::candidates`): AND intersection strictly over
//!    Field 0 (`tf0 > 0`, node name tokens only) — zero leakage from signatures, paths, or
//!    behaviour sketches, identical to the exhaustive name scan, accelerated by 128-doc
//!    skip blocks with per-block `HAS_NAME` pruning and binary-search block galloping.
//! 2. **Exact Block-Max WAND Multi-Field Robertson BM25F** (`Postings::bm25_ranked` /
//!    `Postings::bm25_ranked_weighted`, Ding & Suel SIGIR 2011 + Robertson et al. CIKM 2004):
//!    - Field 0 (`name`, weight 2.0): identifier tokens of `view.name` (matching
//!      `embed_node_into`'s 2× name weighting).
//!    - Field 1 (`context`, weight 1.0): enclosing non-File container name + path basename
//!      and parent directory + signature (non-Import, non-Macro, non-File definitions).
//!    - Field 2 (`sketch`, weight 1.0): behaviour sketch (3-sentence doc summary,
//!      non-hub callees, non-hub callers, string-literal tokens) + up to 4 specific test callers.
//!    - Exact top-`k` pruning skips 128-doc blocks whose block-max BM25F upper bound cannot
//!      beat the current heap threshold while accumulating surviving docs in canonical
//!      sorted-token `f32` order — **100% bit-identical** to exhaustive BM25F.
//!
//! Layout (`postings.bin` v4, little-endian, deterministic — tokens sorted bytewise, ids
//! ascending, atomic tmp+rename):
//!   `[VPST][version u32 = 4][stamp u64][node_count u64][doc_count u64]`
//!   `[avgdl_0 f64][avgdl_1 f64][avgdl_2 f64][token_count u64]`
//!   `doc_lengths: node_count × [u8; 3]` (saturating lengths for fields 0, 1, 2)
//!   `token_table: token_count × { token_len u16, token bytes, df u32, max_tf_score f32, block_start u32, block_count u32 }`
//!   `blocks_count u64`
//!   `blocks: blocks_count × { max_doc_id u32, max_block_tf f32, payload_offset u64, count_flags u32 }`
//!   `payload: varint-delta doc_ids + 1-byte packed [tf0, tf1, tf2] blocks (~2.3 B/posting)`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io::Write as _;
use std::path::Path;

use vorpal_ann::tokenize;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::sketch::{SketchSidecar, is_test_path};

const MAGIC: &[u8; 4] = b"VPST";
const VERSION: u32 = 4;
const HEADER_BYTES: usize = 64;
/// Postings per BMW skip block (standard Lucene/PISA block width).
const BLOCK_DOCS: usize = 128;
/// High flag bit in `BlockMeta::count_flags` indicating ≥1 posting in this block has `tf0 > 0`.
const BLOCK_HAS_NAME_FLAG: u32 = 1 << 16;
const BLOCK_COUNT_MASK: u32 = 0xFFFF;
/// Conservative f32 rounding headroom for Block-Max WAND upper-bound comparisons so IEEE-754
/// summation order can never falsely prune a borderline or tied top-k candidate.
const BMW_EPS: f32 = 1e-4;

/// Okapi BM25 / BM25F parameters — Robertson's standard defaults (CIKM 2004).
const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
/// Field weights `[name, context, sketch]` — name carries 2× relative to context/sketch,
/// matching `embed_node_into`'s `[name, name, signature, basename]` convention.
const FIELD_WEIGHTS: [f32; 3] = [2.0, 1.0, 1.0];
/// Maximum specific test callers included per definition in Field 2.
const MAX_TEST_CALLERS: usize = 4;
/// Maximum out-degree for a test caller to be considered specific (not a mega-runner).
const MAX_TEST_CALLER_OUT_DEGREE: usize = 32;

/// Lucene's nonnegative IDF: `ln(1 + (N − df + 0.5)/(df + 0.5))`.
fn bm25_idf(doc_count: u64, df: u64) -> f32 {
  (1.0 + (doc_count as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln() as f32
}

/// Robertson BM25F normalized pseudo-TF across fields 0, 1, 2.
#[inline]
fn bm25f_pseudo_tf(tf: [u8; 3], dl: [u8; 3], avgdl: [f32; 3]) -> f32 {
  let mut sum = 0.0f32;
  for f in 0..3 {
    if tf[f] > 0 && dl[f] > 0 && avgdl[f] > 0.0 {
      let norm = 1.0 - BM25_B + BM25_B * (dl[f] as f32 / avgdl[f]);
      sum += FIELD_WEIGHTS[f] * (tf[f] as f32 / norm);
    }
  }
  sum
}

/// Robertson BM25F single cross-field TF saturation.
#[inline]
fn bm25_term(pseudo_tf: f32) -> f32 {
  if pseudo_tf <= 0.0 {
    return 0.0;
  }
  pseudo_tf * (BM25_K1 + 1.0) / (pseudo_tf + BM25_K1)
}

#[inline]
fn encode_varint_u32(mut v: u32, out: &mut Vec<u8>) {
  while v >= 0x80 {
    out.push(((v as u8) & 0x7F) | 0x80);
    v >>= 7;
  }
  out.push(v as u8);
}

#[inline]
fn decode_varint_u32(data: &[u8], pos: &mut usize) -> Option<u32> {
  let mut val = 0u32;
  let mut shift = 0u32;
  loop {
    let b = *data.get(*pos)?;
    *pos += 1;
    val |= ((b & 0x7F) as u32) << shift;
    if b & 0x80 == 0 {
      return Some(val);
    }
    shift += 7;
    if shift >= 35 {
      return None;
    }
  }
}

/// Encode one 1..=128 posting block into `payload` using delta-varint doc_ids and 1-byte
/// packed TFs (`0/1/2` inline in 2 bits per field, `3` escapes to a trailing raw `u8`).
fn encode_block(
  postings: &[(u32, [u8; 3])],
  lengths: &[[u8; 3]],
  avgdl: [f32; 3],
  payload: &mut Vec<u8>,
) -> BlockMeta {
  debug_assert!(!postings.is_empty() && postings.len() <= BLOCK_DOCS);
  let payload_offset = payload.len() as u64;
  let mut prev_id = 0u32;
  let mut max_block_tf = 0.0f32;
  let mut has_name = false;
  for (i, &(id, tf)) in postings.iter().enumerate() {
    let delta = if i == 0 { id } else { id - prev_id - 1 };
    prev_id = id;
    encode_varint_u32(delta, payload);
    let c0 = tf[0].min(3);
    let c1 = tf[1].min(3);
    let c2 = tf[2].min(3);
    payload.push(c0 | (c1 << 2) | (c2 << 4));
    if c0 == 3 {
      payload.push(tf[0]);
    }
    if c1 == 3 {
      payload.push(tf[1]);
    }
    if c2 == 3 {
      payload.push(tf[2]);
    }
    if tf[0] > 0 {
      has_name = true;
    }
    let dl = lengths.get(id as usize).copied().unwrap_or([0; 3]);
    let score = bm25_term(bm25f_pseudo_tf(tf, dl, avgdl));
    if score > max_block_tf {
      max_block_tf = score;
    }
  }
  let count_flags = (postings.len() as u32) | if has_name { BLOCK_HAS_NAME_FLAG } else { 0 };
  BlockMeta {
    max_doc_id: prev_id,
    max_block_tf,
    payload_offset,
    count_flags,
  }
}

/// Decode one skip block's postings into `out` (cleared first).
#[inline]
fn decode_block(payload: &[u8], meta: BlockMeta, out: &mut Vec<(u32, [u8; 3])>) {
  out.clear();
  let count = (meta.count_flags & BLOCK_COUNT_MASK) as usize;
  let mut pos = meta.payload_offset as usize;
  let mut prev_id = 0u32;
  for i in 0..count {
    let Some(delta) = decode_varint_u32(payload, &mut pos) else {
      break;
    };
    let id = if i == 0 { delta } else { prev_id.wrapping_add(delta).wrapping_add(1) };
    prev_id = id;
    let Some(&flags) = payload.get(pos) else {
      break;
    };
    pos += 1;
    let mut tf = [flags & 3, (flags >> 2) & 3, (flags >> 4) & 3];
    for slot in &mut tf {
      if *slot == 3 {
        let Some(&raw) = payload.get(pos) else {
          break;
        };
        pos += 1;
        *slot = raw;
      }
    }
    out.push((id, tf));
  }
}

/// Enclosing non-File container name(s) of `node` (e.g. struct/class/module for a method
/// or field), in deterministic ascending parent-id order.
pub(crate) fn enclosing_container_names(kg: &Kg, node: NodeId) -> Vec<String> {
  let mut parents: Vec<u64> = Vec::new();
  for edge in [EdgeType::HAS_METHOD, EdgeType::HAS_FIELD, EdgeType::DEFINES] {
    for parent in kg.incoming_of(node, edge) {
      if parent != node {
        parents.push(parent.raw());
      }
    }
  }
  parents.sort_unstable();
  parents.dedup();
  let mut out = Vec::new();
  for raw in parents {
    if let Some(view) = kg.node(NodeId::new(raw))
      && !matches!(view.kind, SymbolKind::File | SymbolKind::Import)
      && !view.name.is_empty()
    {
      out.push(view.name.to_string());
    }
  }
  out
}

/// Up to [`MAX_TEST_CALLERS`] specific test callers of `node` (callers in test paths with
/// out-degree ≤ [`MAX_TEST_CALLER_OUT_DEGREE`]), sorted by `(out_degree asc, id asc)`.
fn specific_test_callers(kg: &Kg, node: NodeId) -> Vec<String> {
  let mut callers: Vec<(usize, u64, String)> = Vec::new();
  for caller in kg.incoming_of(node, EdgeType::CALLS) {
    if caller == node {
      continue;
    }
    let out_deg = kg.out_degree(caller);
    if out_deg > MAX_TEST_CALLER_OUT_DEGREE {
      continue;
    }
    let Some(view) = kg.node(caller) else {
      continue;
    };
    if matches!(view.kind, SymbolKind::File | SymbolKind::Import) || view.name.is_empty() {
      continue;
    }
    if is_test_path(view.path) {
      callers.push((out_deg, caller.raw(), view.name.to_string()));
    }
  }
  callers.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
  let mut out = Vec::with_capacity(MAX_TEST_CALLERS);
  for (_, _, name) in callers {
    if !out.contains(&name) {
      out.push(name);
      if out.len() >= MAX_TEST_CALLERS {
        break;
      }
    }
  }
  out
}

/// Extract the three BM25F token lists `[name, context, sketch]` for node `id` — ONE
/// source of truth shared by [`build_postings`] and [`bm25_exhaustive`], guaranteeing
/// bit-identical parity between the persisted tier and exhaustive fallback.
fn node_field_tokens(
  kg: &Kg,
  id: u64,
  sketch: Option<&SketchSidecar>,
) -> Option<[Vec<String>; 3]> {
  let node = NodeId::new(id);
  let view = kg.node(node)?;
  let f0 = tokenize(view.name);
  if matches!(view.kind, SymbolKind::File | SymbolKind::Import | SymbolKind::Macro) {
    return Some([f0, Vec::new(), Vec::new()]);
  }
  // Field 1: enclosing type/container + basename + parent dir + signature.
  let mut f1 = Vec::new();
  for container in enclosing_container_names(kg, node) {
    f1.extend(tokenize(&container));
  }
  let mut path_parts = view.path.rsplit('/');
  if let Some(basename) = path_parts.next() {
    f1.extend(tokenize(basename));
  }
  if let Some(parent_dir) = path_parts.next()
    && !parent_dir.is_empty()
  {
    f1.extend(tokenize(parent_dir));
  }
  f1.extend(tokenize(view.signature));

  // Field 2: behaviour sketch (doc summary + callees + callers + strings) + specific test callers.
  let mut f2 = Vec::new();
  if let Some(sidecar) = sketch {
    let text = sidecar.sketch(id);
    if !text.is_empty() {
      f2.extend(tokenize(text));
    }
  }
  for caller_name in specific_test_callers(kg, node) {
    f2.extend(tokenize(&caller_name));
  }
  Some([f0, f1, f2])
}

#[derive(Clone, Copy, Debug)]
struct TokenMeta {
  df: u32,
  max_tf_score: f32,
  block_start: u32,
  block_count: u32,
}

#[derive(Clone, Copy, Debug)]
struct BlockMeta {
  max_doc_id: u32,
  max_block_tf: f32,
  payload_offset: u64,
  count_flags: u32,
}

impl BlockMeta {
  #[inline]
  fn has_name(self) -> bool {
    (self.count_flags & BLOCK_HAS_NAME_FLAG) != 0
  }
}

/// Build and atomically persist the v4 Block-Max WAND posting index for `kg` into `dir`,
/// stamped with `base_stamp`.
pub fn build_postings(
  kg: &Kg,
  dir: &Path,
  base_stamp: u64,
  sketch: Option<&SketchSidecar>,
) -> std::io::Result<()> {
  vorpal_kg::phase_stamp("postings: build start");
  let node_count = kg.node_count();
  let mut lists: HashMap<String, Vec<(u32, [u8; 3])>> = HashMap::new();
  let mut lengths = vec![[0u8; 3]; node_count];
  let mut doc_count = 0u64;
  let mut field_docs = [0u64; 3];
  let mut field_len_sums = [0u64; 3];

  let mut per_doc: HashMap<String, [u8; 3]> = HashMap::new();
  for id in 0..node_count as u64 {
    let Some(fields) = node_field_tokens(kg, id, sketch) else {
      continue;
    };
    let lens = [
      fields[0].len().min(u8::MAX as usize) as u8,
      fields[1].len().min(u8::MAX as usize) as u8,
      fields[2].len().min(u8::MAX as usize) as u8,
    ];
    if lens == [0, 0, 0] {
      continue;
    }
    doc_count += 1;
    lengths[id as usize] = lens;
    for f in 0..3 {
      if lens[f] > 0 {
        field_docs[f] += 1;
        field_len_sums[f] += lens[f] as u64;
      }
    }
    per_doc.clear();
    for (f, tokens) in fields.into_iter().enumerate() {
      for tok in tokens {
        let entry = per_doc.entry(tok).or_insert([0; 3]);
        entry[f] = entry[f].saturating_add(1);
      }
    }
    // Iterating `id` ascending keeps every token's posting list sorted ascending.
    for (tok, tfs) in per_doc.drain() {
      lists.entry(tok).or_default().push((id as u32, tfs));
    }
  }

  let avgdl_f64 = [
    if field_docs[0] > 0 { field_len_sums[0] as f64 / field_docs[0] as f64 } else { 0.0 },
    if field_docs[1] > 0 { field_len_sums[1] as f64 / field_docs[1] as f64 } else { 0.0 },
    if field_docs[2] > 0 { field_len_sums[2] as f64 / field_docs[2] as f64 } else { 0.0 },
  ];
  let avgdl_f32 = [avgdl_f64[0] as f32, avgdl_f64[1] as f32, avgdl_f64[2] as f32];

  write_v4_postings(dir, base_stamp, node_count, doc_count, avgdl_f64, avgdl_f32, &lengths, lists)?;
  vorpal_kg::phase_stamp("postings: build done");
  Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_v4_postings(
  dir: &Path,
  base_stamp: u64,
  node_count: usize,
  doc_count: u64,
  avgdl_f64: [f64; 3],
  avgdl_f32: [f32; 3],
  lengths: &[[u8; 3]],
  lists: HashMap<String, Vec<(u32, [u8; 3])>>,
) -> std::io::Result<()> {
  type TokenPostings = (String, Vec<(u32, [u8; 3])>);
  let mut tokens: Vec<TokenPostings> = lists.into_iter().collect();
  tokens.sort_unstable_by(|a, b| a.0.cmp(&b.0));

  let mut token_table = Vec::with_capacity(tokens.len() * 24);
  let mut blocks: Vec<BlockMeta> = Vec::new();
  let mut payload: Vec<u8> = Vec::new();

  for (token, postings) in &tokens {
    if postings.is_empty() {
      continue;
    }
    let block_start = blocks.len() as u32;
    let mut max_tf_score = 0.0f32;
    for chunk in postings.chunks(BLOCK_DOCS) {
      let meta = encode_block(chunk, lengths, avgdl_f32, &mut payload);
      if meta.max_block_tf > max_tf_score {
        max_tf_score = meta.max_block_tf;
      }
      blocks.push(meta);
    }
    let block_count = (blocks.len() as u32) - block_start;
    let bytes = token.as_bytes();
    token_table.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    token_table.extend_from_slice(bytes);
    token_table.extend_from_slice(&(postings.len() as u32).to_le_bytes());
    token_table.extend_from_slice(&max_tf_score.to_le_bytes());
    token_table.extend_from_slice(&block_start.to_le_bytes());
    token_table.extend_from_slice(&block_count.to_le_bytes());
  }
  let written_tokens = tokens.iter().filter(|(_, p)| !p.is_empty()).count() as u64;

  let tmp = dir.join("postings.bin.tmp");
  let path = dir.join("postings.bin");
  {
    let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
    out.write_all(MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&base_stamp.to_le_bytes())?;
    out.write_all(&(node_count as u64).to_le_bytes())?;
    out.write_all(&doc_count.to_le_bytes())?;
    for a in &avgdl_f64 {
      out.write_all(&a.to_le_bytes())?;
    }
    out.write_all(&written_tokens.to_le_bytes())?;
    for lens in lengths {
      out.write_all(lens)?;
    }
    out.write_all(&token_table)?;
    out.write_all(&(blocks.len() as u64).to_le_bytes())?;
    for b in &blocks {
      out.write_all(&b.max_doc_id.to_le_bytes())?;
      out.write_all(&b.max_block_tf.to_le_bytes())?;
      out.write_all(&b.payload_offset.to_le_bytes())?;
      out.write_all(&b.count_flags.to_le_bytes())?;
    }
    out.write_all(&payload)?;
    out.flush()?;
  }
  fs::rename(&tmp, &path)?;
  Ok(())
}

/// Min-heap wrapper for top-`k` BM25F survivors: `.peek()` yields the WORST resident doc
/// (lowest `score`, tie-broken by largest `doc_id` — exact inverse of `(score desc, id asc)`).
#[derive(Clone, Copy)]
struct TopHeapDoc {
  score: f32,
  id: u32,
}

impl PartialEq for TopHeapDoc {
  fn eq(&self, other: &Self) -> bool {
    self.score.to_bits() == other.score.to_bits() && self.id == other.id
  }
}
impl Eq for TopHeapDoc {}

impl PartialOrd for TopHeapDoc {
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    Some(self.cmp(other))
  }
}

impl Ord for TopHeapDoc {
  fn cmp(&self, other: &Self) -> Ordering {
    // Max-heap keeps the WORST item at root: smaller score is "greater" (evicted first),
    // and on equal score larger id is "greater" (evicted first).
    other.score.total_cmp(&self.score).then(self.id.cmp(&other.id))
  }
}

/// Stateful Block-Max WAND posting-list cursor over 128-doc delta-varint blocks.
struct BmwCursor<'a> {
  orig_idx: usize,
  df: u32,
  idf: f32,
  max_score: f32,
  counts_as_concept: bool,
  is_literal: bool,
  blocks: &'a [BlockMeta],
  payload: &'a [u8],
  /// Index into `blocks` of the currently decoded block (or `blocks.len()` when exhausted).
  block_idx: usize,
  /// Decoded postings for `blocks[block_idx]`.
  decoded: Vec<(u32, [u8; 3])>,
  /// Current position inside `decoded`.
  pos: usize,
  /// Current doc_id (`u32::MAX` when exhausted).
  cur_doc: u32,
  /// Current TF triple at `cur_doc`.
  cur_tf: [u8; 3],
}

impl<'a> BmwCursor<'a> {
  fn new(
    orig_idx: usize,
    meta: TokenMeta,
    idf: f32,
    counts_as_concept: bool,
    is_literal: bool,
    all_blocks: &'a [BlockMeta],
    payload: &'a [u8],
  ) -> Option<Self> {
    let start = meta.block_start as usize;
    let end = start.checked_add(meta.block_count as usize)?;
    let blocks = all_blocks.get(start..end)?;
    if blocks.is_empty() {
      return None;
    }
    let mut cursor = Self {
      orig_idx,
      df: meta.df,
      idf,
      max_score: idf * meta.max_tf_score,
      counts_as_concept,
      is_literal,
      blocks,
      payload,
      block_idx: 0,
      decoded: Vec::with_capacity(BLOCK_DOCS),
      pos: 0,
      cur_doc: u32::MAX,
      cur_tf: [0; 3],
    };
    cursor.load_block(0);
    Some(cursor)
  }

  #[inline]
  fn load_block(&mut self, idx: usize) {
    if idx >= self.blocks.len() {
      self.block_idx = self.blocks.len();
      self.decoded.clear();
      self.pos = 0;
      self.cur_doc = u32::MAX;
      self.cur_tf = [0; 3];
      return;
    }
    self.block_idx = idx;
    decode_block(self.payload, self.blocks[idx], &mut self.decoded);
    self.pos = 0;
    if let Some(&(id, tf)) = self.decoded.first() {
      self.cur_doc = id;
      self.cur_tf = tf;
    } else {
      self.load_block(idx + 1);
    }
  }

  /// Advance by exactly one posting.
  #[inline]
  fn advance_one(&mut self) {
    if self.cur_doc == u32::MAX {
      return;
    }
    self.pos += 1;
    if let Some(&(id, tf)) = self.decoded.get(self.pos) {
      self.cur_doc = id;
      self.cur_tf = tf;
    } else {
      self.load_block(self.block_idx + 1);
    }
  }

  /// Advance to the first posting with `doc_id >= target`, skipping entire compressed blocks
  /// via binary search on `BlockMeta::max_doc_id` without decoding skipped blocks.
  #[inline]
  fn advance_to(&mut self, target: u32) {
    if self.cur_doc >= target || self.cur_doc == u32::MAX {
      return;
    }
    // If `target` lies past the currently decoded block, jump straight to the target block.
    if target > self.blocks[self.block_idx].max_doc_id {
      let rest = &self.blocks[self.block_idx + 1..];
      let rel = rest.partition_point(|b| b.max_doc_id < target);
      let next_blk = self.block_idx + 1 + rel;
      self.load_block(next_blk);
      if self.cur_doc == u32::MAX {
        return;
      }
    }
    // Binary search inside the decoded 128-doc block.
    let slice = &self.decoded[self.pos..];
    let rel = slice.partition_point(|&(id, _)| id < target);
    self.pos += rel;
    if let Some(&(id, tf)) = self.decoded.get(self.pos) {
      self.cur_doc = id;
      self.cur_tf = tf;
    } else {
      self.load_block(self.block_idx + 1);
    }
  }

  /// Shallow skip-block upper bound `(block_max_score, block_max_doc_id)` for `target`
  /// WITHOUT decoding any new block. Returns `(0.0, u32::MAX)` if `target` is past the
  /// end of this posting list.
  #[inline]
  fn shallow_block_bound(&self, target: u32) -> (f32, u32) {
    if self.block_idx >= self.blocks.len() {
      return (0.0, u32::MAX);
    }
    if target <= self.blocks[self.block_idx].max_doc_id {
      let b = self.blocks[self.block_idx];
      return (self.idf * b.max_block_tf, b.max_doc_id);
    }
    let rest = &self.blocks[self.block_idx + 1..];
    let rel = rest.partition_point(|b| b.max_doc_id < target);
    match rest.get(rel) {
      Some(&b) => (self.idf * b.max_block_tf, b.max_doc_id),
      None => (0.0, u32::MAX),
    }
  }
}

/// A loaded v4 Block-Max WAND BM25F posting index.
pub struct Postings {
  stamp: u64,
  tokens: HashMap<String, TokenMeta>,
  blocks: Vec<BlockMeta>,
  payload: Vec<u8>,
  /// Dense per-node field lengths `[name, context, sketch]` (saturating u8 each).
  lengths: Vec<[u8; 3]>,
  /// Participating docs (nodes with ≥1 token in any field) — BM25F's N.
  doc_count: u64,
  /// Mean non-empty field lengths `[avgdl_0, avgdl_1, avgdl_2]`, cast once from f64.
  avgdl: [f32; 3],
}

impl Postings {
  /// Load `dir`'s posting index if present, v4, and structurally sound. `None` is always
  /// safe: callers fall back to exhaustive scans.
  pub fn load(dir: &Path) -> Option<Postings> {
    let bytes = fs::read(dir.join("postings.bin")).ok()?;
    if bytes.len() < HEADER_BYTES || &bytes[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    let stamp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let node_count = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
    let doc_count = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
    let avgdl = [
      f64::from_le_bytes(bytes[32..40].try_into().ok()?) as f32,
      f64::from_le_bytes(bytes[40..48].try_into().ok()?) as f32,
      f64::from_le_bytes(bytes[48..56].try_into().ok()?) as f32,
    ];
    let token_count = u64::from_le_bytes(bytes[56..64].try_into().ok()?) as usize;
    if token_count > bytes.len() / 18 {
      return None;
    }
    let lengths_bytes = node_count.checked_mul(3)?;
    let lengths_end = HEADER_BYTES.checked_add(lengths_bytes)?;
    let raw_lengths = bytes.get(HEADER_BYTES..lengths_end)?;
    let lengths: Vec<[u8; 3]> = raw_lengths
      .chunks_exact(3)
      .map(|c| [c[0], c[1], c[2]])
      .collect();
    let mut tokens = HashMap::with_capacity(token_count);
    let mut at = lengths_end;
    for _ in 0..token_count {
      let len = u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?) as usize;
      at += 2;
      let token = std::str::from_utf8(bytes.get(at..at + len)?).ok()?.to_string();
      at += len;
      let df = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      let max_tf_score = f32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      let block_start = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      let block_count = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      tokens.insert(
        token,
        TokenMeta {
          df,
          max_tf_score,
          block_start,
          block_count,
        },
      );
    }
    let blocks_count = u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?) as usize;
    at += 8;
    let blocks_bytes = blocks_count.checked_mul(20)?;
    let blocks_end = at.checked_add(blocks_bytes)?;
    let raw_blocks = bytes.get(at..blocks_end)?;
    let mut blocks = Vec::with_capacity(blocks_count);
    for chunk in raw_blocks.chunks_exact(20) {
      let max_doc_id = u32::from_le_bytes(chunk[0..4].try_into().ok()?);
      let max_block_tf = f32::from_le_bytes(chunk[4..8].try_into().ok()?);
      let payload_offset = u64::from_le_bytes(chunk[8..16].try_into().ok()?);
      let count_flags = u32::from_le_bytes(chunk[16..20].try_into().ok()?);
      blocks.push(BlockMeta {
        max_doc_id,
        max_block_tf,
        payload_offset,
        count_flags,
      });
    }
    let payload = bytes.get(blocks_end..)?.to_vec();
    // Validate block ranges and payload offsets once at load.
    for meta in tokens.values() {
      let end = (meta.block_start as usize).checked_add(meta.block_count as usize)?;
      if end > blocks.len() {
        return None;
      }
    }
    for b in &blocks {
      if (b.payload_offset as usize) > payload.len() {
        return None;
      }
    }
    Some(Postings {
      stamp,
      tokens,
      blocks,
      payload,
      lengths,
      doc_count,
      avgdl,
    })
  }

  pub fn stamp(&self) -> u64 {
    self.stamp
  }

  /// Total participating documents (BM25F's `N`).
  pub fn doc_count(&self) -> u64 {
    self.doc_count
  }

  /// Document frequency of `token` in the posting index (0 if absent).
  pub fn doc_freq(&self, token: &str) -> u64 {
    self.tokens.get(token).map_or(0, |m| m.df as u64)
  }

  /// Nonnegative Lucene IDF of `token` (0.0 if absent or `doc_count == 0`).
  pub fn token_idf(&self, token: &str) -> f32 {
    let df = self.doc_freq(token);
    if df == 0 || self.doc_count == 0 {
      return 0.0;
    }
    bm25_idf(self.doc_count, df)
  }

  #[inline]
  fn blocks_of(&self, meta: TokenMeta) -> &[BlockMeta] {
    let start = meta.block_start as usize;
    let end = start + meta.block_count as usize;
    &self.blocks[start..end]
  }

  /// Decode all Field-0 (`tf0 > 0`) node ids for one token, skipping entire blocks without
  /// any name hits via `BlockMeta::has_name`.
  fn decode_name_ids(&self, meta: TokenMeta) -> Vec<u32> {
    let mut out = Vec::new();
    let mut buf = Vec::with_capacity(BLOCK_DOCS);
    for &b in self.blocks_of(meta) {
      if !b.has_name() {
        continue;
      }
      decode_block(&self.payload, b, &mut buf);
      for &(id, tf) in &buf {
        if tf[0] > 0 {
          out.push(id);
        }
      }
    }
    out
  }

  /// Node ids whose **Field 0 (name)** contains **all** of `query_tokens` (ascending).
  /// Pure name-channel AND intersection — context and sketch postings (`tf0 == 0`) are
  /// excluded so name matching keeps exact scan semantics, using skip-block `HAS_NAME`
  /// pruning and galloping over larger lists.
  pub fn candidates(&self, query_tokens: &[String]) -> Option<Vec<u32>> {
    if query_tokens.is_empty() {
      return None;
    }
    let mut metas: Vec<TokenMeta> = Vec::with_capacity(query_tokens.len());
    for token in query_tokens {
      match self.tokens.get(token) {
        Some(&meta) => metas.push(meta),
        None => return Some(Vec::new()),
      }
    }
    metas.sort_by_key(|m| m.df);
    let mut out = self.decode_name_ids(metas[0]);
    if out.is_empty() || metas.len() == 1 {
      return Some(out);
    }
    let mut buf = Vec::with_capacity(BLOCK_DOCS);
    for &meta in &metas[1..] {
      let blocks = self.blocks_of(meta);
      let mut blk_idx = 0usize;
      let mut decoded_blk = usize::MAX;
      let mut write = 0usize;
      for read in 0..out.len() {
        let target = out[read];
        // Gallop forward in `blocks` to the first block with `max_doc_id >= target`.
        if blk_idx < blocks.len() && blocks[blk_idx].max_doc_id < target {
          let rel = blocks[blk_idx + 1..].partition_point(|b| b.max_doc_id < target);
          blk_idx += 1 + rel;
        }
        let Some(&b) = blocks.get(blk_idx) else {
          break;
        };
        if !b.has_name() {
          continue;
        }
        if decoded_blk != blk_idx {
          decode_block(&self.payload, b, &mut buf);
          decoded_blk = blk_idx;
        }
        if let Ok(pos) = buf.binary_search_by_key(&target, |&(id, _)| id)
          && buf[pos].1[0] > 0
        {
          out[write] = target;
          write += 1;
        }
      }
      out.truncate(write);
      if out.is_empty() {
        break;
      }
    }
    Some(out)
  }

  /// Multi-field Robertson BM25F ranking over admitted nodes (sorted-token order,
  /// `(score desc, id asc)` under `total_cmp`, structural ≥ 2 distinct-token floor on
  /// multi-token queries).
  pub fn bm25_ranked(
    &self,
    query_tokens: &[String],
    pool: usize,
    admit: impl Fn(u32) -> bool,
  ) -> Option<Vec<u64>> {
    self.bm25_ranked_masked(query_tokens, pool, admit, None)
  }

  /// [`Postings::bm25_ranked`] with optional holdout masking (`Some((masked_id, doc_tokens))`):
  /// subtracts `doc_tokens`'s per-token counts from Field 2 of `masked_id` (and its Field-2
  /// length) so warm-time doc-comment holdout probes cannot leak verbatim doc matches.
  pub fn bm25_ranked_masked(
    &self,
    query_tokens: &[String],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
  ) -> Option<Vec<u64>> {
    self.bm25_ranked_weighted(query_tokens, &[], pool, admit, mask_doc, None)
  }

  /// Exact Block-Max WAND weighted BM25F with optional soft expansion terms (`extra_terms`,
  /// e.g. corpus-mined abbreviations or RM3 PRF terms) and optional Sequential Dependence
  /// Model (SDM) ordered-bigram / proximity rescoring over top-`2*pool` survivors
  /// (`sdm_ctx = Some((kg, sketch))`). Accumulates surviving docs in canonical sorted-token
  /// order — **100% bit-identical** to exhaustive BM25F.
  pub fn bm25_ranked_weighted(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>)>,
  ) -> Option<Vec<u64>> {
    self.bm25_ranked_with_bridge(query_tokens, extra_terms, &[], pool, admit, mask_doc, sdm_ctx)
  }

  /// [`Postings::bm25_ranked_weighted`] with subordinate neural vocabulary-bridge terms
  /// (`bridge_terms`): bridge terms carry soft weights (`< 0.5`, strictly subordinate to
  /// literal query terms so 2-literal hits ALWAYS outrank 1-literal+1-bridge hits) AND
  /// count toward `required` concepts ONLY alongside at least one literal query term
  /// (`matched_literals >= 1` whenever any literal query term exists in the corpus),
  /// structurally preventing zero-literal-match synonym distractors from crowding out
  /// literal hits. Block-Max WAND pruning remains **100% bit-identical** to exhaustive scoring.
  #[allow(clippy::too_many_arguments)]
  pub fn bm25_ranked_with_bridge(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    bridge_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>)>,
  ) -> Option<Vec<u64>> {
    if query_tokens.is_empty() || self.doc_count == 0 || pool == 0 {
      return None;
    }
    let mut sorted: Vec<&String> = query_tokens.iter().collect();
    sorted.sort_unstable();
    sorted.dedup();
    let required = sorted.len().min(2);
    // Combine original query terms `(token, weight, counts_as_concept, is_literal)`.
    let mut terms: Vec<(&str, f32, bool, bool)> = sorted
      .iter()
      .map(|t| (t.as_str(), 1.0f32, true, true))
      .collect();
    for (tok, weight) in extra_terms {
      if *weight > 0.0 && !terms.iter().any(|(q, _, _, _)| *q == tok.as_str()) {
        let is_concept = *weight >= 0.5;
        terms.push((tok.as_str(), *weight, is_concept, is_concept));
      }
    }
    for (tok, weight) in bridge_terms {
      if *weight > 0.0 {
        if let Some(existing) = terms.iter_mut().find(|(q, _, _, _)| *q == tok.as_str()) {
          if !existing.3 {
            // Upgrade soft extra term (e.g. abbrev/RM3) to a non-literal bridge concept
            // while keeping the larger subordinate weight.
            existing.1 = existing.1.max(*weight);
            existing.2 = true;
          }
        } else {
          terms.push((tok.as_str(), *weight, true, false));
        }
      }
    }
    terms.sort_by(|a, b| a.0.cmp(b.0));

    // Precompute per-term holdout masking deltas if `mask_doc` is active.
    let mask_info: Vec<Option<(u32, u8, u8)>> = terms
      .iter()
      .map(|&(token, _, _, _)| {
        mask_doc.map(|(mid, toks)| {
          let count = toks
            .iter()
            .filter(|t| t.as_str() == token)
            .count()
            .min(u8::MAX as usize) as u8;
          (mid, count, toks.len().min(u8::MAX as usize) as u8)
        })
      })
      .collect();

    let mut cursors: Vec<BmwCursor<'_>> = Vec::with_capacity(terms.len());
    for (orig_idx, &(token, weight, counts_as_concept, is_literal)) in terms.iter().enumerate() {
      let Some(&meta) = self.tokens.get(token) else {
        continue;
      };
      let idf = bm25_idf(self.doc_count, meta.df as u64) * weight;
      if idf <= 0.0 {
        continue;
      }
      if let Some(c) = BmwCursor::new(
        orig_idx,
        meta,
        idf,
        counts_as_concept,
        is_literal,
        &self.blocks,
        &self.payload,
      ) {
        cursors.push(c);
      }
    }
    // Require ≥1 literal query match whenever at least one literal query token exists in
    // the corpus; pure OOV queries with 0 literal cursors fall back to bridge concepts alone.
    let min_literals: usize = usize::from(cursors.iter().any(|c| c.is_literal));

    // SDM rescores top-`2 * pool` BM25F survivors, so size the BMW top-k heap accordingly.
    let heap_k = if sdm_ctx.is_some() && query_tokens.len() >= 2 {
      pool.saturating_mul(2)
    } else {
      pool
    };
    // Disable score-based block skipping only when holdout masking mutates Field-2 dl/tf.
    let bmw_prune = mask_doc.is_none();

    let mut top: BinaryHeap<TopHeapDoc> = BinaryHeap::with_capacity(heap_k + 1);
    let mut eval_order: Vec<usize> = Vec::with_capacity(cursors.len());

    loop {
      cursors.retain(|c| c.cur_doc != u32::MAX);
      if cursors.len() < required {
        break;
      }
      let active_concepts = cursors.iter().filter(|c| c.counts_as_concept).count();
      let active_literals = cursors.iter().filter(|c| c.is_literal).count();
      if active_concepts < required || active_literals < min_literals {
        break;
      }
      cursors.sort_unstable_by(|a, b| a.cur_doc.cmp(&b.cur_doc).then(a.orig_idx.cmp(&b.orig_idx)));

      let theta = if bmw_prune && top.len() >= heap_k {
        top.peek().map_or(0.0, |w| w.score)
      } else {
        0.0
      };

      // Locate pivot term `p`: first prefix whose cumulative global upper bound clears
      // `theta`, carries `>= required` concept terms, AND carries `>= min_literals` literals.
      let mut ub_sum = 0.0f32;
      let mut concept_cnt = 0usize;
      let mut literal_cnt = 0usize;
      let mut pivot: Option<usize> = None;
      for (i, c) in cursors.iter().enumerate() {
        ub_sum += c.max_score;
        if c.counts_as_concept {
          concept_cnt += 1;
        }
        if c.is_literal {
          literal_cnt += 1;
        }
        if concept_cnt >= required
          && literal_cnt >= min_literals
          && (theta == 0.0 || ub_sum + BMW_EPS >= theta)
        {
          pivot = Some(i);
          break;
        }
      }
      let Some(mut p) = pivot else {
        break;
      };
      let pivot_doc = cursors[p].cur_doc;
      while p + 1 < cursors.len() && cursors[p + 1].cur_doc == pivot_doc {
        p += 1;
      }

      // Exact Block-Max upper-bound pruning over `[pivot_doc ..= min_block_end]` without
      // decoding blocks that cannot beat `theta` or satisfy `(required, min_literals)`.
      if theta > 0.0 {
        let mut bm_sum = 0.0f32;
        let mut bm_concepts = 0usize;
        let mut bm_literals = 0usize;
        let mut min_block_end = u32::MAX;
        for c in &cursors[..=p] {
          let (bmax, bend) = c.shallow_block_bound(pivot_doc);
          bm_sum += bmax;
          if bmax > 0.0 {
            if c.counts_as_concept {
              bm_concepts += 1;
            }
            if c.is_literal {
              bm_literals += 1;
            }
          }
          if bend < min_block_end {
            min_block_end = bend;
          }
        }
        if bm_concepts < required || bm_literals < min_literals || bm_sum + BMW_EPS < theta {
          let mut next_doc = min_block_end.saturating_add(1);
          if let Some(after) = cursors.get(p + 1) {
            next_doc = next_doc.min(after.cur_doc);
          }
          next_doc = next_doc.max(pivot_doc.saturating_add(1));
          // Advance the longest posting list in `0..=p` (maximum skip leverage).
          let mut pick = 0usize;
          let mut best_df = 0u32;
          for (i, c) in cursors[..=p].iter().enumerate() {
            if c.df >= best_df {
              best_df = c.df;
              pick = i;
            }
          }
          cursors[pick].advance_to(next_doc);
          continue;
        }
      }

      if cursors[0].cur_doc == pivot_doc {
        // Every cursor `0..=p` sits at `pivot_doc` (and every `i > p` has `cur_doc > pivot_doc`).
        let dl_base = self.lengths.get(pivot_doc as usize).copied().unwrap_or([0; 3]);
        if dl_base != [0, 0, 0] && admit(pivot_doc) {
          // Sort `0..=p` by canonical `orig_idx` so f32 additions run in IDENTICAL order
          // to non-BMW / exhaustive BM25F (bit-identical scores and tie-breaking).
          eval_order.clear();
          eval_order.extend(0..=p);
          eval_order.sort_unstable_by_key(|&idx| cursors[idx].orig_idx);

          let mut score = 0.0f32;
          let mut matched = 0usize;
          let mut matched_literals = 0usize;
          for &idx in &eval_order {
            let c = &cursors[idx];
            let mut tf = c.cur_tf;
            let mut dl = dl_base;
            if let Some((mid, sub_tf, sub_dl)) = mask_info[c.orig_idx]
              && pivot_doc == mid
            {
              tf[2] = tf[2].saturating_sub(sub_tf);
              dl[2] = dl[2].saturating_sub(sub_dl);
            }
            if tf == [0, 0, 0] {
              continue;
            }
            let pseudo_tf = bm25f_pseudo_tf(tf, dl, self.avgdl);
            if pseudo_tf <= 0.0 {
              continue;
            }
            score += c.idf * bm25_term(pseudo_tf);
            if c.counts_as_concept {
              matched += 1;
            }
            if c.is_literal {
              matched_literals += 1;
            }
          }
          if matched >= required && matched_literals >= min_literals {
            let candidate = TopHeapDoc { score, id: pivot_doc };
            if top.len() < heap_k {
              top.push(candidate);
            } else if let Some(&worst) = top.peek()
              && candidate < worst
            {
              top.pop();
              top.push(candidate);
            }
          }
        }
        for c in &mut cursors[..=p] {
          c.advance_one();
        }
      } else {
        // Align a lagging cursor `< pivot_doc` to `pivot_doc` (pick longest list first).
        let mut pick = 0usize;
        let mut best_df = 0u32;
        for (i, c) in cursors[..p].iter().enumerate() {
          if c.cur_doc < pivot_doc && c.df >= best_df {
            best_df = c.df;
            pick = i;
          }
        }
        cursors[pick].advance_to(pivot_doc);
      }
    }

    let mut ranked: Vec<(u32, f32)> = top.into_iter().map(|d| (d.id, d.score)).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    // Sequential Dependence Model (Metzler & Croft SIGIR 2005, 0.85 : 0.15 unigram/bigram
    // ratio): rescore only the top-`2 * pool` BM25F survivors (< 50 µs) for ordered
    // adjacent or 3-token-window query bigrams inside `name` and `doc_sentence`.
    if let Some((kg, sketch)) = sdm_ctx
      && query_tokens.len() >= 2
      && ranked.len() > 1
    {
      let sdm_window = pool.saturating_mul(2).min(ranked.len());
      ranked.truncate(sdm_window);
      let bigrams: Vec<(&str, &str)> = query_tokens
        .windows(2)
        .filter(|w| w[0] != w[1])
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
      if !bigrams.is_empty() {
        let inv_n = 1.0f32 / bigrams.len() as f32;
        for (id, score) in &mut ranked {
          let Some(view) = kg.node(NodeId::new(*id as u64)) else {
            continue;
          };
          let name_toks = tokenize(view.name);
          let doc_toks = sketch
            .map(|s| s.doc_sentence(*id as u64))
            .filter(|d| !d.is_empty())
            .map(tokenize)
            .unwrap_or_default();
          let mut hits = 0.0f32;
          for &(a, b) in &bigrams {
            let in_name = bigram_proximity(&name_toks, a, b);
            let in_doc = bigram_proximity(&doc_toks, a, b);
            hits += in_name.max(in_doc);
          }
          if hits > 0.0 {
            *score *= 1.0 + 0.18 * (hits * inv_n);
          }
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      }
    }

    ranked.truncate(pool);
    Some(ranked.into_iter().map(|(id, _)| id as u64).collect())
  }
}

/// Ordered/window bigram match score in `[0.0, 1.0]` for `(a, b)` inside `tokens`:
/// exact adjacent ordered pair → `1.0`; within 3-token window (ordered or unordered) → `0.6`.
fn bigram_proximity(tokens: &[String], a: &str, b: &str) -> f32 {
  if tokens.len() < 2 {
    return 0.0;
  }
  let mut best = 0.0f32;
  for i in 0..tokens.len() {
    if tokens[i] == a {
      let end = (i + 4).min(tokens.len());
      for (offset, tok) in tokens[i + 1..end].iter().enumerate() {
        if tok == b {
          if offset == 0 {
            return 1.0;
          }
          best = best.max(0.6);
        }
      }
    } else if tokens[i] == b {
      let end = (i + 3).min(tokens.len());
      if tokens[i + 1..end].iter().any(|tok| tok == a) {
        best = best.max(0.6);
      }
    }
  }
  best
}

/// Exhaustive BM25F parity path when `postings.bin` is missing or stale: computes the
/// IDENTICAL 3-field Robertson BM25F ranking in parallel chunks over `kg` + `sketch`.
pub fn bm25_exhaustive(
  kg: &Kg,
  query_tokens: &[String],
  pool: usize,
  admit: impl Fn(u32) -> bool + Sync,
  sketch: Option<&SketchSidecar>,
) -> Vec<u64> {
  bm25_exhaustive_masked(kg, query_tokens, pool, admit, sketch, None)
}

/// [`bm25_exhaustive`] with optional holdout doc masking matching [`Postings::bm25_ranked_masked`].
pub fn bm25_exhaustive_masked(
  kg: &Kg,
  query_tokens: &[String],
  pool: usize,
  admit: impl Fn(u32) -> bool + Sync,
  sketch: Option<&SketchSidecar>,
  mask_doc: Option<(u32, &[String])>,
) -> Vec<u64> {
  use rayon::prelude::*;
  if query_tokens.is_empty() || pool == 0 {
    return Vec::new();
  }
  let mut sorted: Vec<&String> = query_tokens.iter().collect();
  sorted.sort_unstable();
  sorted.dedup();
  let node_count = kg.node_count();
  const CHUNK: usize = 4096;
  let chunk_count = node_count.div_ceil(CHUNK).max(1);
  type ExhaustiveStats = (Vec<u64>, u64, [u64; 3], [u64; 3]);
  let partials: Vec<ExhaustiveStats> = (0..chunk_count)
    .into_par_iter()
    .map(|chunk| {
      let mut df = vec![0u64; sorted.len()];
      let mut docs = 0u64;
      let mut f_docs = [0u64; 3];
      let mut f_sums = [0u64; 3];
      for id in (chunk * CHUNK)..((chunk + 1) * CHUNK).min(node_count) {
        let Some(fields) = node_field_tokens(kg, id as u64, sketch) else {
          continue;
        };
        let lens = [
          fields[0].len().min(u8::MAX as usize) as u8,
          fields[1].len().min(u8::MAX as usize) as u8,
          fields[2].len().min(u8::MAX as usize) as u8,
        ];
        if lens == [0, 0, 0] {
          continue;
        }
        docs += 1;
        for f in 0..3 {
          if lens[f] > 0 {
            f_docs[f] += 1;
            f_sums[f] += lens[f] as u64;
          }
        }
        for (slot, token) in sorted.iter().enumerate() {
          if fields.iter().any(|list| list.iter().any(|t| t == *token)) {
            df[slot] += 1;
          }
        }
      }
      (df, docs, f_docs, f_sums)
    })
    .collect();

  let mut df = vec![0u64; sorted.len()];
  let mut doc_count = 0u64;
  let mut f_docs = [0u64; 3];
  let mut f_sums = [0u64; 3];
  for (chunk_df, docs, fd, fs) in &partials {
    for (total, part) in df.iter_mut().zip(chunk_df) {
      *total += part;
    }
    doc_count += docs;
    for f in 0..3 {
      f_docs[f] += fd[f];
      f_sums[f] += fs[f];
    }
  }
  if doc_count == 0 {
    return Vec::new();
  }
  let avgdl = [
    if f_docs[0] > 0 { (f_sums[0] as f64 / f_docs[0] as f64) as f32 } else { 0.0 },
    if f_docs[1] > 0 { (f_sums[1] as f64 / f_docs[1] as f64) as f32 } else { 0.0 },
    if f_docs[2] > 0 { (f_sums[2] as f64 / f_docs[2] as f64) as f32 } else { 0.0 },
  ];
  let idf: Vec<f32> = df.iter().map(|&d| bm25_idf(doc_count, d)).collect();

  let mut ranked: Vec<(u32, f32)> = (0..node_count as u64)
    .into_par_iter()
    .filter_map(|id| {
      if !admit(id as u32) {
        return None;
      }
      let fields = node_field_tokens(kg, id, sketch)?;
      let mut dl = [
        fields[0].len().min(u8::MAX as usize) as u8,
        fields[1].len().min(u8::MAX as usize) as u8,
        fields[2].len().min(u8::MAX as usize) as u8,
      ];
      if dl == [0, 0, 0] {
        return None;
      }
      if let Some((mid, toks)) = mask_doc
        && id as u32 == mid
      {
        dl[2] = dl[2].saturating_sub(toks.len().min(u8::MAX as usize) as u8);
      }
      let mut score = 0.0f32;
      let mut matched = 0usize;
      for (slot, token) in sorted.iter().enumerate() {
        let mut tf = [
          fields[0].iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8,
          fields[1].iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8,
          fields[2].iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8,
        ];
        if let Some((mid, toks)) = mask_doc
          && id as u32 == mid
        {
          let sub = toks.iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8;
          tf[2] = tf[2].saturating_sub(sub);
        }
        if tf == [0, 0, 0] {
          continue;
        }
        let pseudo_tf = bm25f_pseudo_tf(tf, dl, avgdl);
        if pseudo_tf > 0.0 {
          matched += 1;
          score += idf[slot] * bm25_term(pseudo_tf);
        }
      }
      (matched >= sorted.len().min(2)).then_some((id as u32, score))
    })
    .collect();
  ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
  ranked.truncate(pool);
  ranked.into_iter().map(|(id, _)| id as u64).collect()
}

/// Whether the persisted posting index matches `current_stamp` and current v4 format.
pub fn postings_are_fresh(dir: &Path, current_stamp: u64) -> bool {
  let Ok(bytes) = fs::read(dir.join("postings.bin")) else {
    return false;
  };
  bytes.len() >= HEADER_BYTES
    && &bytes[0..4] == MAGIC
    && u32::from_le_bytes(bytes[4..8].try_into().unwrap()) == VERSION
    && u64::from_le_bytes(bytes[8..16].try_into().unwrap()) == current_stamp
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Hand-encode a tiny v4 index: nodes 1 and 3 have 2-token names; "load" → node 1
  /// (name tf 1), node 3 (name tf 1); "kg" → node 3 (name tf 1); "docword" → node 1
  /// (sketch tf 1 ONLY, so `candidates` must ignore it while BM25F scores it).
  fn write_fixture(dir: &std::path::Path, stamp: u64) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let lengths = vec![[0u8, 0, 0], [2, 0, 1], [0, 0, 0], [2, 0, 0]];
    let mut lists: HashMap<String, Vec<(u32, [u8; 3])>> = HashMap::new();
    lists.insert("docword".into(), vec![(1, [0, 0, 1])]);
    lists.insert("kg".into(), vec![(3, [1, 0, 0])]);
    lists.insert("load".into(), vec![(1, [1, 0, 0]), (3, [1, 0, 0])]);
    write_v4_postings(
      dir,
      stamp,
      4,
      2,
      [2.0, 0.0, 1.0],
      [2.0, 0.0, 1.0],
      &lengths,
      lists,
    )
    .unwrap();
  }

  #[test]
  fn intersection_matches_scan_semantics() {
    let dir = std::env::temp_dir().join(format!("vorpal-postings-{}", std::process::id()));
    write_fixture(&dir, 7);
    let postings = Postings::load(&dir).expect("loads");
    assert_eq!(postings.stamp(), 7);
    assert!(postings_are_fresh(&dir, 7));
    assert!(!postings_are_fresh(&dir, 8));
    assert_eq!(postings.candidates(&["load".into()]).unwrap(), vec![1, 3]);
    assert_eq!(
      postings.candidates(&["load".into(), "kg".into()]).unwrap(),
      vec![3],
      "intersection"
    );
    // Sketch-only token must NOT leak into Field-0 name candidates.
    assert_eq!(
      postings.candidates(&["docword".into()]).unwrap(),
      Vec::<u32>::new(),
      "Field-2-only token must not enter Field-0 candidates"
    );
    assert_eq!(
      postings.candidates(&["missing".into()]).unwrap(),
      Vec::<u32>::new()
    );
    assert!(postings.candidates(&[]).is_none());
    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn bm25_matches_the_hand_computed_golden() {
    let dir = std::env::temp_dir().join(format!("vorpal-postings-bm25-{}", std::process::id()));
    write_fixture(&dir, 7);
    let postings = Postings::load(&dir).expect("loads");
    let ranked = postings
      .bm25_ranked(&["load".into(), "kg".into()], 10, |_| true)
      .expect("tokens present");
    assert_eq!(ranked, vec![3], "only the 2-of-2 match survives the floor");
    // Cross-field match: node 1 matches "load" in Field 0 + "docword" in Field 2!
    let cross = postings
      .bm25_ranked(&["load".into(), "docword".into()], 10, |_| true)
      .expect("tokens present");
    assert_eq!(cross, vec![1], "cross-field name+sketch match clears ≥2 floor");
    // Masking node 1's doc token drops node 1 below the 2-token floor.
    let masked = postings
      .bm25_ranked_masked(
        &["load".into(), "docword".into()],
        10,
        |_| true,
        Some((1, &["docword".into()])),
      )
      .expect("tokens present");
    assert!(masked.is_empty(), "masked doc token must not leak: {masked:?}");
    assert!((bm25_idf(2, 2) as f64 - 0.182_321_556_8).abs() < 1e-6);
    assert!((bm25_idf(2, 1) as f64 - std::f64::consts::LN_2).abs() < 1e-6);
    // Name weight 2.0 at dl==avgdl → pseudo_tf = 2.0 → 2.0*2.2/(2.0+1.2) = 1.375.
    assert!((bm25_term(bm25f_pseudo_tf([1, 0, 0], [2, 0, 0], [2.0, 0.0, 0.0])) - 1.375).abs() < 1e-6);
    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn bmw_multi_block_matches_brute_force_reference_bit_identically() {
    // 1,200 documents spanning 10 BMW 128-doc skip blocks with skewed TF/dl, rare + common
    // terms, soft expansion weights (<0.5 and >=0.5), and selective admit filters.
    let dir = std::env::temp_dir().join(format!("vorpal-bmw-exact-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let n = 1_200usize;
    let mut state = 0x5EED_B311_CAFEu64;
    let mut next_u32 = || -> u32 {
      state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      (state >> 32) as u32
    };
    let vocab = ["alpha", "beta", "gamma", "delta", "eps", "zeta"];
    let mut lists: HashMap<String, Vec<(u32, [u8; 3])>> = HashMap::new();
    let mut lengths = vec![[0u8; 3]; n];
    let mut field_sums = [0u64; 3];
    let mut field_docs = [0u64; 3];
    for (id, len_slot) in lengths.iter_mut().enumerate().take(n) {
      let dl = [
        (next_u32() % 6 + 1) as u8,
        (next_u32() % 20 + 1) as u8,
        (next_u32() % 40) as u8,
      ];
      *len_slot = dl;
      for f in 0..3 {
        if dl[f] > 0 {
          field_docs[f] += 1;
          field_sums[f] += dl[f] as u64;
        }
      }
      // Varying posting densities across blocks so BMW skips aggressively.
      for (ti, &tok) in vocab.iter().enumerate() {
        let mod_v = match ti {
          0 => 2,  // very common (~600 docs = 5 blocks)
          1 => 3,  // common (~400 docs = 4 blocks)
          2 => 5,  // medium
          3 => 11, // rarer
          4 => 17, // soft expansion candidate
          _ => 23, // rare concept contraction
        };
        if (next_u32() as usize) % mod_v == 0 {
          // Exercise both inline (0..=2) and escaped (>=3) TF encoding!
          let tf = [
            if next_u32() % 4 == 0 { (next_u32() % 5) as u8 } else { 0 },
            if next_u32() % 2 == 0 { (next_u32() % 6) as u8 } else { 0 },
            if dl[2] > 0 && next_u32() % 2 == 0 { (next_u32() % 4 + 1) as u8 } else { 0 },
          ];
          if tf != [0, 0, 0] {
            lists.entry(tok.into()).or_default().push((id as u32, tf));
          }
        }
      }
    }
    let avgdl_f64 = [
      field_sums[0] as f64 / field_docs[0] as f64,
      field_sums[1] as f64 / field_docs[1] as f64,
      field_sums[2] as f64 / field_docs[2] as f64,
    ];
    let avgdl_f32 = [avgdl_f64[0] as f32, avgdl_f64[1] as f32, avgdl_f64[2] as f32];
    write_v4_postings(&dir, 42, n, n as u64, avgdl_f64, avgdl_f32, &lengths, lists.clone()).unwrap();
    let postings = Postings::load(&dir).expect("v4 loads");

    // Exhaustive brute-force reference scorer in exact canonical sorted-token order.
    let reference = |q: &[String], extra: &[(String, f32)], pool: usize, admit: &dyn Fn(u32) -> bool| -> Vec<u64> {
      let mut sorted: Vec<&String> = q.iter().collect();
      sorted.sort_unstable();
      sorted.dedup();
      let required = sorted.len().min(2);
      let mut terms: Vec<(&str, f32)> = sorted.iter().map(|t| (t.as_str(), 1.0)).collect();
      for (tok, w) in extra {
        if *w > 0.0 && !sorted.iter().any(|qt| qt.as_str() == tok.as_str()) {
          terms.push((tok.as_str(), *w));
        }
      }
      terms.sort_by(|a, b| a.0.cmp(b.0));
      let mut scores: HashMap<u32, (f32, usize)> = HashMap::new();
      for (tok, w) in terms {
        let Some(list) = lists.get(tok) else { continue };
        let idf = bm25_idf(n as u64, list.len() as u64) * w;
        for &(id, tf) in list {
          if !admit(id) {
            continue;
          }
          let ptf = bm25f_pseudo_tf(tf, lengths[id as usize], avgdl_f32);
          if ptf <= 0.0 {
            continue;
          }
          let e = scores.entry(id).or_insert((0.0, 0));
          e.0 += idf * bm25_term(ptf);
          if w >= 0.5 {
            e.1 += 1;
          }
        }
      }
      let mut ranked: Vec<(u32, f32)> = scores
        .into_iter()
        .filter(|&(_, (_, m))| m >= required)
        .map(|(id, (s, _))| (id, s))
        .collect();
      ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      ranked.truncate(pool);
      ranked.into_iter().map(|(id, _)| id as u64).collect()
    };

    type QueryCase = (Vec<String>, Vec<(String, f32)>, usize);
    let queries: Vec<QueryCase> = vec![
      (vec!["alpha".into()], vec![], 15),
      (vec!["alpha".into(), "beta".into()], vec![], 10),
      (vec!["alpha".into(), "beta".into(), "gamma".into()], vec![], 25),
      (vec!["alpha".into(), "beta".into()], vec![("eps".into(), 0.25)], 20),
      (vec!["alpha".into(), "delta".into()], vec![("zeta".into(), 0.75), ("eps".into(), 0.2)], 12),
    ];
    for (q, extra, pool) in queries {
      let got_all = postings
        .bm25_ranked_weighted(&q, &extra, pool, |_| true, None, None)
        .unwrap();
      let want_all = reference(&q, &extra, pool, &|_| true);
      assert_eq!(got_all, want_all, "BMW must match exhaustive reference bit-for-bit on {q:?} + {extra:?}");

      let got_even = postings
        .bm25_ranked_weighted(&q, &extra, pool, |id| id % 3 != 0, None, None)
        .unwrap();
      let want_even = reference(&q, &extra, pool, &|id| id % 3 != 0);
      assert_eq!(got_even, want_even, "filtered BMW must match reference bit-for-bit on {q:?}");

      // Also verify multi-block `candidates` AND intersection parity.
      let got_cands = postings.candidates(&q).unwrap();
      let mut want_cands: Vec<u32> = (0..n as u32)
        .filter(|&id| {
          q.iter().all(|tok| {
            lists
              .get(tok)
              .is_some_and(|l| l.binary_search_by_key(&id, |&(d, _)| d).is_ok_and(|p| l[p].1[0] > 0))
          })
        })
        .collect();
      want_cands.sort_unstable();
      assert_eq!(got_cands, want_cands, "skip-block candidates parity on {q:?}");
    }

    // Verify `bm25_ranked_with_bridge` matches brute-force `(matched >= required && matched_literals >= 1)`
    // bit-identically and NEVER admits zero-literal documents when literal terms exist!
    let bridge_q = vec!["alpha".to_string(), "delta".to_string()];
    let bridge_terms = vec![("eps".to_string(), 0.22f32), ("zeta".to_string(), 0.20f32)];
    let got_bridge = postings
      .bm25_ranked_with_bridge(&bridge_q, &[], &bridge_terms, 20, |_| true, None, None)
      .unwrap();
    let mut b_terms: Vec<(&str, f32, bool, bool)> = vec![
      ("alpha", 1.0, true, true),
      ("delta", 1.0, true, true),
      ("eps", 0.22, true, false),
      ("zeta", 0.20, true, false),
    ];
    b_terms.sort_by(|a, b| a.0.cmp(b.0));
    let mut b_scores: HashMap<u32, (f32, usize, usize)> = HashMap::new();
    for (tok, w, is_concept, is_lit) in b_terms {
      let Some(list) = lists.get(tok) else { continue };
      let idf = bm25_idf(n as u64, list.len() as u64) * w;
      for &(id, tf) in list {
        let ptf = bm25f_pseudo_tf(tf, lengths[id as usize], avgdl_f32);
        if ptf <= 0.0 {
          continue;
        }
        let e = b_scores.entry(id).or_insert((0.0, 0, 0));
        e.0 += idf * bm25_term(ptf);
        if is_concept {
          e.1 += 1;
        }
        if is_lit {
          e.2 += 1;
        }
      }
    }
    let mut b_ranked: Vec<(u32, f32)> = b_scores
      .into_iter()
      .filter(|&(_, (_, m, l))| m >= 2 && l >= 1)
      .map(|(id, (s, _, _))| (id, s))
      .collect();
    b_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    b_ranked.truncate(20);
    let want_bridge: Vec<u64> = b_ranked.into_iter().map(|(id, _)| id as u64).collect();
    assert_eq!(got_bridge, want_bridge, "BMW with bridge terms must match exact reference bit-for-bit");

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn ranked_and_exhaustive_agree_at_any_thread_count() {
    let base = std::env::temp_dir().join(format!("vorpal-bm25-parity-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("a.rs"),
      "/// Allocate a network packet ring.\n\
       pub fn socket_send() -> u32 { alloc() }\n\
       pub fn socket_recv_buffer() -> u32 { 2 }\n\
       pub fn buffer_pool_alloc() -> u32 { 3 }\n\
       pub fn alloc() -> u32 { 4 }\n",
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = SketchSidecar::build(&kg, &dir, stamp).unwrap();
    build_postings(&kg, &dir, stamp, Some(&sketch)).unwrap();
    let postings = Postings::load(&dir).expect("fresh postings");
    let cases: [&[&str]; 4] = [
      &["socket"],
      &["socket", "buffer"],
      &["network", "packet"],
      &["alloc", "pool", "zzz"],
    ];
    for tokens in cases {
      let tokens: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
      let ranked = postings.bm25_ranked(&tokens, 16, |_| true).unwrap();
      let wide = bm25_exhaustive(&kg, &tokens, 16, |_| true, Some(&sketch));
      assert_eq!(ranked, wide, "tier parity for {tokens:?}");
      let narrow = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| bm25_exhaustive(&kg, &tokens, 16, |_| true, Some(&sketch)));
      assert_eq!(wide, narrow, "thread-count invariance for {tokens:?}");
    }
    let _ = fs::remove_dir_all(&base);
  }
}
