//! The persisted lexical tier (IMPROVEMENTS #9, upgraded to BM25F in v3): a multi-field
//! token → `(node_id, tf0, tf1, tf2)` posting index serving BOTH:
//!
//! 1. **Exact/subset name lookup** (`Postings::candidates`): AND intersection strictly over
//!    Field 0 (`tf0 > 0`, node name tokens only) — zero leakage from signatures, paths, or
//!    behaviour sketches, identical to the exhaustive name scan.
//! 2. **Multi-field Robertson BM25F** (`Postings::bm25_ranked`, Robertson, Zaragoza & Taylor
//!    CIKM 2004):
//!    - Field 0 (`name`, weight 2.0): identifier tokens of `view.name` (matching
//!      `embed_node_into`'s 2× name weighting).
//!    - Field 1 (`context`, weight 1.0): enclosing non-File container name + path basename
//!      and parent directory + signature (non-Import, non-Macro, non-File definitions).
//!    - Field 2 (`sketch`, weight 1.0): behaviour sketch (doc-comment first sentence,
//!      top-8 non-hub callees, string-literal tokens) + up to 4 specific test callers.
//!
//! Layout (`postings.bin` v3, little-endian, deterministic — tokens sorted bytewise, ids
//! ascending, atomic tmp+rename):
//!   `[VPST][version u32 = 3][stamp u64][node_count u64][doc_count u64]`
//!   `[avgdl_0 f64][avgdl_1 f64][avgdl_2 f64][token_count u64]`
//!   `doc_lengths: node_count × [u8; 3]` (saturating lengths for fields 0, 1, 2)
//!   `token_count × { token_len u16, token bytes, postings_offset u64, postings_count u64 }`
//!   `postings pool: (node_id u32, tf0 u8, tf1 u8, tf2 u8)` — 7 bytes/posting, ids ascending.

use std::collections::HashMap;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use vorpal_ann::tokenize;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::sketch::{SketchSidecar, is_test_path};

const MAGIC: &[u8; 4] = b"VPST";
const VERSION: u32 = 3;
const HEADER_BYTES: usize = 64;
const POSTING_BYTES: usize = 7;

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

  // Field 2: behaviour sketch (doc first sentence + callees + strings) + specific test callers.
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

/// Build and atomically persist the v3 BM25F posting index for `kg` into `dir`, stamped
/// with `base_stamp`.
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
    // Insert ascending node ids into each token's posting list (iterating `id` ascending
    // keeps every token's list sorted by `id` automatically).
    for (tok, tfs) in per_doc.drain() {
      lists.entry(tok).or_default().push((id as u32, tfs));
    }
  }

  let avgdl = [
    if field_docs[0] > 0 { field_len_sums[0] as f64 / field_docs[0] as f64 } else { 0.0 },
    if field_docs[1] > 0 { field_len_sums[1] as f64 / field_docs[1] as f64 } else { 0.0 },
    if field_docs[2] > 0 { field_len_sums[2] as f64 / field_docs[2] as f64 } else { 0.0 },
  ];

  type TokenPostings = (String, Vec<(u32, [u8; 3])>);
  let mut tokens: Vec<TokenPostings> = lists.into_iter().collect();
  tokens.sort_unstable_by(|a, b| a.0.cmp(&b.0));

  let mut header = Vec::with_capacity(tokens.len() * 24);
  let mut pool: Vec<u8> = Vec::new();
  for (token, postings) in &tokens {
    let bytes = token.as_bytes();
    header.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    header.extend_from_slice(bytes);
    header.extend_from_slice(&((pool.len() / POSTING_BYTES) as u64).to_le_bytes());
    header.extend_from_slice(&(postings.len() as u64).to_le_bytes());
    for &(id, tfs) in postings {
      pool.extend_from_slice(&id.to_le_bytes());
      pool.extend_from_slice(&tfs);
    }
  }

  let tmp = dir.join("postings.bin.tmp");
  let path = dir.join("postings.bin");
  {
    let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
    out.write_all(MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&base_stamp.to_le_bytes())?;
    out.write_all(&(node_count as u64).to_le_bytes())?;
    out.write_all(&doc_count.to_le_bytes())?;
    for a in &avgdl {
      out.write_all(&a.to_le_bytes())?;
    }
    out.write_all(&(tokens.len() as u64).to_le_bytes())?;
    for lens in &lengths {
      out.write_all(lens)?;
    }
    out.write_all(&header)?;
    out.write_all(&pool)?;
    out.flush()?;
  }
  fs::rename(&tmp, &path)?;
  vorpal_kg::phase_stamp("postings: build done");
  Ok(())
}

/// A loaded v3 BM25F posting index.
pub struct Postings {
  stamp: u64,
  /// token → (offset into `pool` in 7-byte posting units, posting count).
  tokens: HashMap<String, (u64, u64)>,
  pool: Vec<u8>,
  /// Dense per-node field lengths `[name, context, sketch]` (saturating u8 each).
  lengths: Vec<[u8; 3]>,
  /// Participating docs (nodes with ≥1 token in any field) — BM25F's N.
  doc_count: u64,
  /// Mean non-empty field lengths `[avgdl_0, avgdl_1, avgdl_2]`, cast once from f64.
  avgdl: [f32; 3],
}

impl Postings {
  /// Load `dir`'s posting index if present, v3, and structurally sound. `None` is always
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
      let offset = u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?);
      at += 8;
      let postings_len = u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?);
      at += 8;
      tokens.insert(token, (offset, postings_len));
    }
    let pool = bytes.get(at..)?.to_vec();
    Some(Postings {
      stamp,
      tokens,
      pool,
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
    self.tokens.get(token).map_or(0, |&(_, len)| len)
  }

  /// Nonnegative Lucene IDF of `token` (0.0 if absent or `doc_count == 0`).
  pub fn token_idf(&self, token: &str) -> f32 {
    let df = self.doc_freq(token);
    if df == 0 || self.doc_count == 0 {
      return 0.0;
    }
    bm25_idf(self.doc_count, df)
  }

  fn list(&self, token: &str) -> Option<&[u8]> {
    let &(offset, len) = self.tokens.get(token)?;
    let start = (offset as usize).checked_mul(POSTING_BYTES)?;
    let end = start.checked_add((len as usize).checked_mul(POSTING_BYTES)?)?;
    self.pool.get(start..end)
  }

  /// Node ids whose **Field 0 (name)** contains **all** of `query_tokens` (ascending).
  /// Pure name-channel AND intersection — context and sketch postings (`tf0 == 0`) are
  /// excluded so name matching keeps exact scan semantics.
  pub fn candidates(&self, query_tokens: &[String]) -> Option<Vec<u32>> {
    if query_tokens.is_empty() {
      return None;
    }
    let mut lists: Vec<&[u8]> = Vec::with_capacity(query_tokens.len());
    for token in query_tokens {
      match self.list(token) {
        Some(list) => lists.push(list),
        None => return Some(Vec::new()),
      }
    }
    lists.sort_by_key(|list| list.len());
    let decode_name_ids = |list: &[u8]| -> Vec<u32> {
      list
        .chunks_exact(POSTING_BYTES)
        .filter(|record| record[4] > 0)
        .map(|record| u32::from_le_bytes([record[0], record[1], record[2], record[3]]))
        .collect()
    };
    let mut out: Vec<u32> = decode_name_ids(lists[0]);
    if out.is_empty() {
      return Some(out);
    }
    for list in &lists[1..] {
      let ids = decode_name_ids(list);
      out.retain(|id| ids.binary_search(id).is_ok());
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

  /// Weighted BM25F with optional soft expansion terms (`extra_terms`, e.g. corpus-mined
  /// abbreviations or RM3 PRF terms) and optional Sequential Dependence Model (SDM)
  /// ordered-bigram / proximity rescoring over top-`2*pool` survivors (`sdm_ctx = Some((kg,
  /// sketch))`). When `extra_terms` is empty and `sdm_ctx` is `None`, output is bitwise
  /// identical to [`Postings::bm25_ranked_masked`].
  pub fn bm25_ranked_weighted(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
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
    // Combine original query terms (weight 1.0) + soft expansion terms (damped weight).
    let mut terms: Vec<(&str, f32, bool)> = sorted
      .iter()
      .map(|t| (t.as_str(), 1.0f32, false))
      .collect();
    for (tok, weight) in extra_terms {
      if *weight > 0.0 && !sorted.iter().any(|q| q.as_str() == tok.as_str()) {
        terms.push((tok.as_str(), *weight, true));
      }
    }
    terms.sort_by(|a, b| a.0.cmp(b.0));

    // `(score, matched_distinct_concepts, has_strong_match)`
    let mut scores: HashMap<u32, (f32, u8)> = HashMap::new();
    for (token, weight, _is_extra) in terms {
      let Some(list) = self.list(token) else {
        continue;
      };
      let df = (list.len() / POSTING_BYTES) as u64;
      let idf = bm25_idf(self.doc_count, df) * weight;
      if idf <= 0.0 {
        continue;
      }
      let masked_tf2_sub = mask_doc.map(|(mid, toks)| {
        let count = toks
          .iter()
          .filter(|t| t.as_str() == token)
          .count()
          .min(u8::MAX as usize) as u8;
        (mid, count, toks.len().min(u8::MAX as usize) as u8)
      });
      for record in list.chunks_exact(POSTING_BYTES) {
        let id = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
        let mut dl = self.lengths.get(id as usize).copied().unwrap_or([0; 3]);
        if dl == [0, 0, 0] || !admit(id) {
          continue;
        }
        let mut tf = [record[4], record[5], record[6]];
        if let Some((mid, sub_tf, sub_dl)) = masked_tf2_sub
          && id == mid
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
        let entry = scores.entry(id).or_insert((0.0, 0));
        entry.0 += idf * bm25_term(pseudo_tf);
        // High-confidence phrase contractions (weight >= 0.5) count as a real concept hit
        // so `"socket buffer alloc"` matching `alloc_skb` passes the `required = 2` gate!
        if weight >= 0.5 {
          entry.1 = entry.1.saturating_add(1);
        }
      }
    }
    let mut ranked: Vec<(u32, f32)> = scores
      .into_iter()
      .filter(|&(_, (_, matched))| matched as usize >= required)
      .map(|(id, (score, _))| (id, score))
      .collect();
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

/// Whether the persisted posting index matches `current_stamp` and current v3 format.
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

  /// Hand-encode a tiny v3 index: nodes 1 and 3 have 2-token names; "load" → node 1
  /// (name tf 1), node 3 (name tf 1); "kg" → node 3 (name tf 1); "docword" → node 1
  /// (sketch tf 1 ONLY, so `candidates` must ignore it while BM25F scores it).
  fn write_fixture(dir: &std::path::Path, stamp: u64) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let mut header = Vec::new();
    let mut pool: Vec<u8> = Vec::new();
    for (token, postings) in [
      ("docword", vec![(1u32, [0u8, 0, 1])]),
      ("kg", vec![(3u32, [1u8, 0, 0])]),
      ("load", vec![(1u32, [1u8, 0, 0]), (3u32, [1u8, 0, 0])]),
    ] {
      header.extend_from_slice(&(token.len() as u16).to_le_bytes());
      header.extend_from_slice(token.as_bytes());
      header.extend_from_slice(&((pool.len() / POSTING_BYTES) as u64).to_le_bytes());
      header.extend_from_slice(&(postings.len() as u64).to_le_bytes());
      for (id, tfs) in postings {
        pool.extend_from_slice(&id.to_le_bytes());
        pool.extend_from_slice(&tfs);
      }
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&stamp.to_le_bytes());
    bytes.extend_from_slice(&4u64.to_le_bytes()); // node_count
    bytes.extend_from_slice(&2u64.to_le_bytes()); // doc_count
    bytes.extend_from_slice(&2.0f64.to_le_bytes()); // avgdl_0
    bytes.extend_from_slice(&0.0f64.to_le_bytes()); // avgdl_1
    bytes.extend_from_slice(&1.0f64.to_le_bytes()); // avgdl_2
    bytes.extend_from_slice(&3u64.to_le_bytes()); // token_count
    // lengths: node 0 empty, node 1 [2, 0, 1], node 2 empty, node 3 [2, 0, 0]
    bytes.extend_from_slice(&[0u8, 0, 0, 2, 0, 1, 0, 0, 0, 2, 0, 0]);
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&pool);
    fs::write(dir.join("postings.bin"), &bytes).unwrap();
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
