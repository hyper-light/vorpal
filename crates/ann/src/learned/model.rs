//! The Tier-1 trainer and query embedder: one deterministic pipeline from streamed
//! documents to a queryable static model (design doc §4 Stage 1). Every stage is the
//! cited method, wired together:
//!
//! tokenized documents → frequency table → matrix vocabulary (min-count, fastText's
//! cited floor) + subword grams (fastText joint style: gram rows share their word's
//! contexts) → symmetric windowed co-occurrence (TACL small window) → PPMI (cds 0.75,
//! no shift) → randomized SVD (seeded; symmetric Σ^0.5 weighting) with the dimension
//! chosen by PIP over the corpus's own spectrum and noise (half-split σ) → ABTT fit on
//! the composed word vectors → uSIF weighting + piecewise sentence-component removal.
//!
//! Failure IS an answer here: corpora below their own floors (empty matrix vocabulary,
//! spectrum under the noise threshold, degenerate uSIF α) return typed errors and the
//! caller states the lexical fallback in provenance — never a silently bad model.

use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use rayon::prelude::*;

use crate::learned::cooc::{CDS_ALPHA, PpmiTables, smoothed_mass};
use crate::learned::pip::{
  binomial_half, estimate_noise_sigma_thinned, select_dimension, soft_threshold,
};
use crate::learned::pool::{Abtt, SentenceComponents, UsifWeighting};
use crate::learned::rsvd::{
  FactorWorkspace, SymmetricCsr, rotate_rows_in_place, top_symmetric_eigen,
};
use crate::learned::spill::{SpillCounter, buffer_events_for, count_ranges, merge_fan_in};
use crate::learned::subword::SubwordTokenizer;

/// Fast deterministic non-cryptographic hasher for internal vocabulary/gram maps
/// (iteration order never reaches persisted bytes or float reduction order).
#[derive(Default)]
pub(super) struct FxHasher {
  hash: u64,
}

impl Hasher for FxHasher {
  #[inline]
  fn write(&mut self, mut bytes: &[u8]) {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = self.hash;
    while bytes.len() >= 8 {
      let word = u64::from_ne_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
      ]);
      h = (h.rotate_left(5) ^ word).wrapping_mul(K);
      bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
      let word = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
      h = (h.rotate_left(5) ^ word).wrapping_mul(K);
      bytes = &bytes[4..];
    }
    for &b in bytes {
      h = (h.rotate_left(5) ^ b as u64).wrapping_mul(K);
    }
    self.hash = h;
  }

  #[inline]
  fn finish(&self) -> u64 {
    self.hash
  }
}

pub(super) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(super) type FxMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// fastText's vocabulary floor (Bojanowski et al. 2017, `-minCount 5` default): tokens
/// rarer than this get no matrix row — their vectors compose from subword grams.
pub const MIN_COUNT: u64 = 5;

/// fastText's subword bucket bound (`-bucket 2000000` default). Below it the gram
/// table is EXACT (collision-free, interned strings); only past it do grams hash into
/// the bounded bucket space.
pub const GRAM_BUCKET_BOUND: usize = 2_000_000;

/// Co-occurrence window: TACL 2015's small-window regime (win = 2), where count-based
/// factorization wins — the paper's knob, not a tunable of ours.
pub const COOC_WINDOW: usize = 2;

/// The dimension clamp of design determination D2: PIP chooses d from the spectrum,
/// clamped to `[64, 256]` and recorded in provenance.
pub const DIMENSION_CLAMP: (usize, usize) = (64, 256);

/// How subword grams are addressed in the trained tables.
pub(super) enum GramTable {
  /// Every observed gram interned exactly — collision-free.
  Exact(FxMap<String, u32>),
  /// Grams hashed into `GRAM_BUCKET_BOUND` buckets (fnv1a64 % buckets).
  Bucketed(usize),
}

impl GramTable {
  pub(super) fn slot(&self, gram: &str) -> Option<u32> {
    match self {
      GramTable::Exact(map) => map.get(gram).copied(),
      GramTable::Bucketed(buckets) => Some((fnv1a64(gram) % *buckets as u64) as u32),
    }
  }
}

pub(super) fn fnv1a64(text: &str) -> u64 {
  let mut hash = 0xcbf2_9ce4_8422_2325u64;
  for byte in text.as_bytes() {
    hash ^= *byte as u64;
    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
  }
  hash
}

/// The trained static model: matrix rows for words and grams (RAW factor space — ABTT
/// and normalization apply at composition time, because composition is a sum and ABTT
/// is affine), the frequency table for uSIF weights, and the fitted post-processing.
pub struct LearnedModel {
  pub dim: usize,
  /// Matrix-vocabulary words in row order.
  pub(super) word_terms: Vec<String>,
  pub(super) word_ids: FxMap<String, u32>,
  /// Row-major (word_terms.len() × dim). COMPOSED word vectors — factor row + Σ gram
  /// rows, precomputed once at train time: composition per vocab word is invariant,
  /// so neither training's pooling passes nor queries re-derive grams for known words.
  pub(super) word_rows: Vec<f32>,
  pub(super) gram_table: GramTable,
  /// Row-major (gram slots × dim).
  pub(super) gram_rows: Vec<f32>,
  /// Unigram probabilities over EVERY corpus token (not just matrix vocabulary) — uSIF
  /// weights are defined for rare tokens precisely because they matter most.
  pub(super) frequencies: FxMap<String, f64>,
  pub(super) usif: UsifWeighting,
  pub(super) abtt: Abtt,
  pub(super) sentence: SentenceComponents,
}

/// What the training run measured and decided — persisted into provenance so the model
/// can always answer "why this dimension, why these weights".
#[derive(Debug)]
pub struct TrainReport {
  pub documents: usize,
  pub token_events: u64,
  pub matrix_words: usize,
  pub gram_slots: usize,
  pub cooc_pairs: usize,
  pub noise_sigma: f64,
  pub selected_dim: usize,
  pub usif_a: f64,
  pub average_doc_len: f64,
}

/// Streamed corpus access: the trainer streams the corpus once in Pass 1 into a
/// bounded-RAM (auto-spilling) compact `u32` stream reused by co-occurrence and the
/// sentence pass, so the caller only walks its source once.
pub type CorpusFn<'a> = &'a dyn Fn(&mut dyn FnMut(&[String]));

/// Bounded-memory training resources: the scratch directory for spill runs and factor
/// workspaces, plus the two policy-derived sizes every buffer derivation uses (from
/// vorpal-mem — `HardwareProbe::base_page_bytes` and
/// `ResourcePolicy::arena_chunk_bytes`). One code path from a three-file toy to Meta
/// scale: small corpora never overflow their buffers and never touch the directory.
pub struct TrainResources {
  pub scratch_dir: std::path::PathBuf,
  pub page_bytes: usize,
  pub arena_chunk_bytes: usize,
  /// Phase-boundary progress hook (e.g. the host's warm phase stamps): called at each
  /// training sub-step so kernel-scale runs attribute their time without a profiler.
  /// A plain fn pointer — no captures, no new dependency; pass `|_| {}` to silence.
  pub progress: fn(&str),
}

/// The lookup surface the embedding pipeline needs from a model — implemented by the
/// OWNED [`LearnedModel`] (training, tests) and by the zero-copy mapped view
/// (`persist::ModelView`, the query side). The pipeline itself
/// ([`compose_raw_via`] → [`token_vector_via`] → [`pooled_document_via`] →
/// [`embed_text_via`]) exists ONCE, generic over this trait, so the two backings can
/// never drift — the one-formula-source law.
pub(super) trait TokenLexicon {
  fn dim(&self) -> usize;
  /// The stored (COMPOSED) row for an in-vocabulary word.
  fn word_row(&self, token: &str) -> Option<&[f32]>;
  /// Combined lookup of `(word_row, frequency)` so mapped views avoid a redundant
  /// second lookup per token on the hot embedding path.
  fn word_row_and_freq(&self, token: &str) -> (Option<&[f32]>, f64) {
    (self.word_row(token), self.frequency(token))
  }
  fn gram_slot(&self, gram: &str) -> Option<u32>;
  fn gram_row(&self, slot: u32) -> Option<&[f32]>;
  /// Unigram probability over the FULL corpus vocabulary (0.0 for unseen).
  fn frequency(&self, token: &str) -> f64;
  fn usif(&self) -> &UsifWeighting;
  fn abtt(&self) -> &Abtt;
  fn sentence(&self) -> &SentenceComponents;
}

impl TokenLexicon for LearnedModel {
  fn dim(&self) -> usize {
    self.dim
  }
  fn word_row(&self, token: &str) -> Option<&[f32]> {
    let &id = self.word_ids.get(token)?;
    self
      .word_rows
      .get(id as usize * self.dim..(id as usize + 1) * self.dim)
  }
  fn gram_slot(&self, gram: &str) -> Option<u32> {
    self.gram_table.slot(gram)
  }
  fn gram_row(&self, slot: u32) -> Option<&[f32]> {
    let start = slot as usize * self.dim;
    self.gram_rows.get(start..start + self.dim)
  }
  fn frequency(&self, token: &str) -> f64 {
    self.frequencies.get(token).copied().unwrap_or(0.0)
  }
  fn usif(&self) -> &UsifWeighting {
    &self.usif
  }
  fn abtt(&self) -> &Abtt {
    &self.abtt
  }
  fn sentence(&self) -> &SentenceComponents {
    &self.sentence
  }
}

/// Raw factor-space composition using an already-fetched `word_row` and a caller-provided
/// reusable `gram_acc` scratch slice (`len == dim`) for OOV 3..6-gram averaging — zero
/// per-OOV heap allocations!
fn compose_raw_from_row_via<L: TokenLexicon + ?Sized>(
  lex: &L,
  token: &str,
  word_row: Option<&[f32]>,
  out: &mut [f32],
  gram_acc: &mut [f64],
) {
  if let Some(row) = word_row {
    out.copy_from_slice(row);
    return;
  }
  gram_acc.fill(0.0);
  let mut matched = 0usize;
  SubwordTokenizer::for_each_gram(token, |gram| {
    if let Some(slot) = lex.gram_slot(gram)
      && let Some(row) = lex.gram_row(slot)
    {
      matched += 1;
      for (slot_acc, &value) in gram_acc.iter_mut().zip(row) {
        *slot_acc += value as f64;
      }
    }
  });
  if matched == 0 {
    out.fill(0.0);
    return;
  }
  let inv = 1.0 / matched as f64;
  for (slot, &sum) in out.iter_mut().zip(gram_acc.iter()) {
    *slot = (sum * inv) as f32;
  }
}

/// One token's finished vector using a pre-fetched `word_row` and reusable `gram_acc`:
/// compose → ABTT → unit-normalize (uSIF normalizes word vectors before weighting).
fn token_vector_from_row_via<L: TokenLexicon + ?Sized>(
  lex: &L,
  token: &str,
  word_row: Option<&[f32]>,
  out: &mut [f32],
  gram_acc: &mut [f64],
) -> bool {
  compose_raw_from_row_via(lex, token, word_row, out, gram_acc);
  if out.iter().all(|v| *v == 0.0) {
    return false;
  }
  lex.abtt().apply(out);
  let norm = out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
  if norm <= 0.0 || !norm.is_finite() {
    return false;
  }
  let inverse = (1.0 / norm) as f32;
  for value in out.iter_mut() {
    *value *= inverse;
  }
  true
}

/// Raw factor-space composition over any [`TokenLexicon`] (convenience wrapper
/// delegating to [`compose_raw_from_row_via`] with stack scratch for `dim <= 256`).
#[cfg(test)]
pub(super) fn compose_raw_via<L: TokenLexicon + ?Sized>(lex: &L, token: &str, out: &mut [f32]) {
  let dim = lex.dim();
  let row = lex.word_row(token);
  if dim <= DIMENSION_CLAMP.1 {
    let mut gram_stack = [0.0f64; DIMENSION_CLAMP.1];
    compose_raw_from_row_via(lex, token, row, out, &mut gram_stack[..dim]);
  } else {
    let mut gram_acc = vec![0.0f64; dim];
    compose_raw_from_row_via(lex, token, row, out, &mut gram_acc);
  }
}

/// One token's finished vector (convenience wrapper delegating to
/// [`token_vector_from_row_via`] with stack scratch for `dim <= 256`).
#[cfg(test)]
pub(super) fn token_vector_via<L: TokenLexicon + ?Sized>(
  lex: &L,
  token: &str,
  out: &mut [f32],
) -> bool {
  let dim = lex.dim();
  let row = lex.word_row(token);
  if dim <= DIMENSION_CLAMP.1 {
    let mut gram_stack = [0.0f64; DIMENSION_CLAMP.1];
    token_vector_from_row_via(lex, token, row, out, &mut gram_stack[..dim])
  } else {
    let mut gram_acc = vec![0.0f64; dim];
    token_vector_from_row_via(lex, token, row, out, &mut gram_acc)
  }
}

/// uSIF pooling WITHOUT sentence-component removal (training fits the components from
/// exactly this): c̃ = (1/|s|) Σ w(p) · v(token). Uses a single combined `word_row_and_freq`
/// lookup per token and stack scratch buffers for all `dim <= 256` (zero heap allocs!).
pub(super) fn pooled_document_via<L: TokenLexicon + ?Sized, S: AsRef<str>>(
  lex: &L,
  doc: &[S],
  out: &mut [f32],
) -> Result<(), ()> {
  let dim = lex.dim();
  if dim <= DIMENSION_CLAMP.1 {
    let mut token_stack = [0.0f32; DIMENSION_CLAMP.1];
    let mut gram_stack = [0.0f64; DIMENSION_CLAMP.1];
    pooled_document_with_scratch(
      lex,
      doc,
      out,
      &mut token_stack[..dim],
      &mut gram_stack[..dim],
    )
  } else {
    let mut token_vec = vec![0.0f32; dim];
    let mut gram_acc = vec![0.0f64; dim];
    pooled_document_with_scratch(lex, doc, out, &mut token_vec, &mut gram_acc)
  }
}

fn pooled_document_with_scratch<L: TokenLexicon + ?Sized, S: AsRef<str>>(
  lex: &L,
  doc: &[S],
  out: &mut [f32],
  token_vec: &mut [f32],
  gram_acc: &mut [f64],
) -> Result<(), ()> {
  out.fill(0.0);
  let mut used = 0usize;
  for token in doc {
    let tok = token.as_ref();
    let (word_row, freq) = lex.word_row_and_freq(tok);
    if token_vector_from_row_via(lex, tok, word_row, token_vec, gram_acc) {
      let weight = lex.usif().weight(freq) as f32;
      for (slot, &value) in out.iter_mut().zip(token_vec.iter()) {
        *slot += weight * value;
      }
      used += 1;
    }
  }
  if used == 0 {
    return Err(());
  }
  let inverse = 1.0 / doc.len().max(1) as f32;
  for value in out.iter_mut() {
    *value *= inverse;
  }
  Ok(())
}

/// Embed pre-tokenized words through the ONE generic pipeline (zero per-token heap
/// allocations for `dim <= 256`, single combined `word_row_and_freq` lookup per token).
pub(super) fn embed_tokens_via<L: TokenLexicon + ?Sized, S: AsRef<str>>(
  lex: &L,
  tokens: &[S],
  out: &mut [f32],
) {
  debug_assert_eq!(out.len(), lex.dim());
  if tokens.is_empty() || pooled_document_via(lex, tokens, out).is_err() {
    out.fill(0.0);
    return;
  }
  lex.sentence().remove(out);
  let norm = out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
  if norm > 0.0 && norm.is_finite() {
    let inverse = (1.0 / norm) as f32;
    for value in out.iter_mut() {
      *value *= inverse;
    }
  } else {
    out.fill(0.0);
  }
}

/// Field-weighted uSIF pooling + sentence-component removal + L2 normalization over
/// `(token, field_weight)` pairs — zero per-token heap allocations for `dim <= 256`,
/// shared by BOTH [`LearnedModel`] and [`crate::learned::persist::ModelView`] so
/// build-side and query-side embeddings stay 100% bit-identical.
pub(super) fn embed_weighted_tokens_via<L: TokenLexicon + ?Sized, S: AsRef<str>>(
  lex: &L,
  weighted: &[(S, f32)],
  out: &mut [f32],
) {
  debug_assert_eq!(out.len(), lex.dim());
  let dim = lex.dim();
  if weighted.is_empty() {
    out.fill(0.0);
    return;
  }
  let pooled = if dim <= DIMENSION_CLAMP.1 {
    let mut token_stack = [0.0f32; DIMENSION_CLAMP.1];
    let mut gram_stack = [0.0f64; DIMENSION_CLAMP.1];
    pooled_weighted_with_scratch(
      lex,
      weighted,
      out,
      &mut token_stack[..dim],
      &mut gram_stack[..dim],
    )
  } else {
    let mut token_vec = vec![0.0f32; dim];
    let mut gram_acc = vec![0.0f64; dim];
    pooled_weighted_with_scratch(lex, weighted, out, &mut token_vec, &mut gram_acc)
  };
  if pooled.is_err() {
    out.fill(0.0);
    return;
  }
  lex.sentence().remove(out);
  let norm = out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
  if norm > 0.0 && norm.is_finite() {
    let inverse = (1.0 / norm) as f32;
    for value in out.iter_mut() {
      *value *= inverse;
    }
  } else {
    out.fill(0.0);
  }
}

fn pooled_weighted_with_scratch<L: TokenLexicon + ?Sized, S: AsRef<str>>(
  lex: &L,
  weighted: &[(S, f32)],
  out: &mut [f32],
  token_vec: &mut [f32],
  gram_acc: &mut [f64],
) -> Result<(), ()> {
  out.fill(0.0);
  let mut weight_sum = 0.0f32;
  let mut used = 0usize;
  for (token, field_w) in weighted {
    if *field_w <= 0.0 || !field_w.is_finite() {
      continue;
    }
    let tok = token.as_ref();
    let (word_row, freq) = lex.word_row_and_freq(tok);
    if token_vector_from_row_via(lex, tok, word_row, token_vec, gram_acc) {
      let weight = *field_w * (lex.usif().weight(freq) as f32);
      for (slot, &value) in out.iter_mut().zip(token_vec.iter()) {
        *slot += weight * value;
      }
      weight_sum += *field_w;
      used += 1;
    }
  }
  if used == 0 || weight_sum <= 0.0 {
    return Err(());
  }
  let inverse = 1.0 / weight_sum;
  for value in out.iter_mut() {
    *value *= inverse;
  }
  Ok(())
}

/// Embed arbitrary text: tokenize (the system-wide rules) → uSIF pooling → piecewise
/// sentence-component removal → final L2 normalization. No representable token = the
/// zero vector ("no semantic signal", exactly like the lexical embedder's empty case).
pub(super) fn embed_text_via<L: TokenLexicon + ?Sized>(lex: &L, text: &str, out: &mut [f32]) {
  debug_assert_eq!(out.len(), lex.dim());
  let tokens = SubwordTokenizer::words(text);
  embed_tokens_via(lex, &tokens, out);
}

/// Bounded-RAM sequential cache for filtered positive PPMI triples `(a, b, f32)` written
/// during Pass 1 so Pass 2 fills [`SymmetricCsr`] without re-running the k-way merge or
/// recomputing `ln()`/`powf()`. Keeps small/medium corpora purely in RAM and spills large
/// streams seamlessly to scratch; both paths yield identical `(u32, u32, f32)` streams.
enum PpmiCache {
  Memory(Vec<(u32, u32, f32)>),
  File { path: PathBuf, count: usize },
}

struct PpmiCacheWriter {
  scratch_path: PathBuf,
  mem_limit: usize,
  mem: Vec<(u32, u32, f32)>,
  file: Option<BufWriter<File>>,
  count: usize,
}

impl PpmiCacheWriter {
  fn new(scratch_path: PathBuf, mem_limit: usize) -> Self {
    Self {
      scratch_path,
      mem_limit,
      mem: Vec::new(),
      file: None,
      count: 0,
    }
  }

  fn push(&mut self, a: u32, b: u32, val: f32) -> Result<(), String> {
    if let Some(writer) = self.file.as_mut() {
      let mut rec = [0u8; 12];
      rec[0..4].copy_from_slice(&a.to_le_bytes());
      rec[4..8].copy_from_slice(&b.to_le_bytes());
      rec[8..12].copy_from_slice(&val.to_le_bytes());
      writer
        .write_all(&rec)
        .map_err(|e| format!("writing ppmi cache: {e}"))?;
      self.count += 1;
      return Ok(());
    }
    if self.mem.len() < self.mem_limit {
      self.mem.push((a, b, val));
      self.count += 1;
      return Ok(());
    }
    let file = File::create(&self.scratch_path)
      .map_err(|e| format!("creating ppmi cache {}: {e}", self.scratch_path.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    for (pa, pb, pv) in self.mem.drain(..) {
      let mut rec = [0u8; 12];
      rec[0..4].copy_from_slice(&pa.to_le_bytes());
      rec[4..8].copy_from_slice(&pb.to_le_bytes());
      rec[8..12].copy_from_slice(&pv.to_le_bytes());
      writer
        .write_all(&rec)
        .map_err(|e| format!("spilling ppmi cache: {e}"))?;
    }
    let mut rec = [0u8; 12];
    rec[0..4].copy_from_slice(&a.to_le_bytes());
    rec[4..8].copy_from_slice(&b.to_le_bytes());
    rec[8..12].copy_from_slice(&val.to_le_bytes());
    writer
      .write_all(&rec)
      .map_err(|e| format!("writing ppmi cache: {e}"))?;
    self.file = Some(writer);
    self.count += 1;
    Ok(())
  }

  fn finish(mut self) -> Result<PpmiCache, String> {
    if let Some(mut writer) = self.file.take() {
      writer
        .flush()
        .map_err(|e| format!("flushing ppmi cache: {e}"))?;
      Ok(PpmiCache::File {
        path: self.scratch_path,
        count: self.count,
      })
    } else {
      Ok(PpmiCache::Memory(self.mem))
    }
  }
}

enum PpmiCacheIter<'a> {
  Memory(std::slice::Iter<'a, (u32, u32, f32)>),
  File { reader: BufReader<File>, remaining: usize },
}

impl Iterator for PpmiCacheIter<'_> {
  type Item = Result<(u32, u32, f32), String>;

  fn next(&mut self) -> Option<Self::Item> {
    match self {
      PpmiCacheIter::Memory(iter) => iter.next().map(|&t| Ok(t)),
      PpmiCacheIter::File { reader, remaining } => {
        if *remaining == 0 {
          return None;
        }
        let mut rec = [0u8; 12];
        if let Err(e) = reader.read_exact(&mut rec) {
          return Some(Err(format!("reading ppmi cache: {e}")));
        }
        *remaining -= 1;
        let a = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let b = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
        let v = f32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
        Some(Ok((a, b, v)))
      }
    }
  }
}

impl PpmiCache {
  fn iter(&self) -> Result<PpmiCacheIter<'_>, String> {
    match self {
      PpmiCache::Memory(vec) => Ok(PpmiCacheIter::Memory(vec.iter())),
      PpmiCache::File { path, count } => {
        let file = File::open(path)
          .map_err(|e| format!("opening ppmi cache {}: {e}", path.display()))?;
        Ok(PpmiCacheIter::File {
          reader: BufReader::with_capacity(256 * 1024, file),
          remaining: *count,
        })
      }
    }
  }

  fn delete(self) -> Result<(), String> {
    if let PpmiCache::File { path, .. } = self {
      std::fs::remove_file(&path)
        .map_err(|e| format!("removing ppmi cache {}: {e}", path.display()))?;
    }
    Ok(())
  }
}

/// Documents per seekable block marker in the compact `u32` corpus stream.
const DOC_BLOCK_DOCS: usize = 256;

/// Bounded-RAM sequential `u32` stream (in-memory for small corpora, spilled seamlessly to
/// a sequential scratch file for large corpora — zero mmap RSS bloat, safe parallel range
/// reads via `BufReader`).
enum U32Stream {
  Memory(Vec<u32>),
  File { path: PathBuf, len: usize },
}

impl Drop for U32Stream {
  fn drop(&mut self) {
    if let U32Stream::File { path, .. } = self
      && !path.as_os_str().is_empty()
    {
      let _ = std::fs::remove_file(path);
    }
  }
}

struct U32StreamWriter {
  path: PathBuf,
  mem_limit: usize,
  mem: Vec<u32>,
  file: Option<BufWriter<File>>,
  len: usize,
}

impl Drop for U32StreamWriter {
  fn drop(&mut self) {
    if self.file.take().is_some() {
      let _ = std::fs::remove_file(&self.path);
    }
  }
}

impl U32StreamWriter {
  fn new(path: PathBuf, mem_limit: usize) -> Self {
    Self {
      path,
      mem_limit: mem_limit.max(1),
      mem: Vec::new(),
      file: None,
      len: 0,
    }
  }

  fn len(&self) -> usize {
    self.len
  }

  fn write_u32_slice(writer: &mut BufWriter<File>, vals: &[u32]) -> Result<(), String> {
    #[cfg(target_endian = "little")]
    {
      writer
        .write_all(bytemuck::cast_slice(vals))
        .map_err(|e| format!("writing u32 stream: {e}"))
    }
    #[cfg(target_endian = "big")]
    {
      let mut buf = [0u8; 4096];
      for chunk in vals.chunks(1024) {
        let mut at = 0;
        for &v in chunk {
          buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
          at += 4;
        }
        writer
          .write_all(&buf[..at])
          .map_err(|e| format!("writing u32 stream: {e}"))?;
      }
      Ok(())
    }
  }

  fn push_slice(&mut self, vals: &[u32]) -> Result<(), String> {
    if vals.is_empty() {
      return Ok(());
    }
    if let Some(writer) = self.file.as_mut() {
      Self::write_u32_slice(writer, vals)?;
      self.len += vals.len();
      return Ok(());
    }
    if self.mem.len().saturating_add(vals.len()) <= self.mem_limit {
      self.mem.extend_from_slice(vals);
      self.len += vals.len();
      return Ok(());
    }
    let file = File::create(&self.path)
      .map_err(|e| format!("creating stream scratch {}: {e}", self.path.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    if !self.mem.is_empty() {
      Self::write_u32_slice(&mut writer, &self.mem)?;
      self.mem = Vec::new();
    }
    Self::write_u32_slice(&mut writer, vals)?;
    self.file = Some(writer);
    self.len += vals.len();
    Ok(())
  }

  fn finish(mut self) -> Result<U32Stream, String> {
    if let Some(mut writer) = self.file.take() {
      if let Err(e) = writer.flush() {
        drop(writer);
        let _ = std::fs::remove_file(&self.path);
        return Err(format!("flushing stream scratch {}: {e}", self.path.display()));
      }
      Ok(U32Stream::File {
        path: self.path.clone(),
        len: self.len,
      })
    } else {
      Ok(U32Stream::Memory(std::mem::take(&mut self.mem)))
    }
  }
}

struct U32RangeReader<'a> {
  inner: U32RangeReaderInner<'a>,
}

enum U32RangeReaderInner<'a> {
  Memory {
    slice: &'a [u32],
    pos: usize,
  },
  File {
    reader: BufReader<File>,
    remaining: usize,
    buf: Vec<u32>,
    buf_pos: usize,
    buf_len: usize,
  },
}

impl<'a> U32RangeReader<'a> {
  fn open_range(stream: &'a U32Stream, start: usize, end: usize) -> Result<Self, String> {
    let end = end.min(stream.len());
    let start = start.min(end);
    match stream {
      U32Stream::Memory(vec) => Ok(Self {
        inner: U32RangeReaderInner::Memory {
          slice: &vec[start..end],
          pos: 0,
        },
      }),
      U32Stream::File { path, .. } => {
        let mut file = File::open(path)
          .map_err(|e| format!("opening stream scratch {}: {e}", path.display()))?;
        file
          .seek(SeekFrom::Start((start as u64) * 4))
          .map_err(|e| format!("seeking stream scratch {}: {e}", path.display()))?;
        Ok(Self {
          inner: U32RangeReaderInner::File {
            reader: BufReader::with_capacity(256 * 1024, file),
            remaining: end - start,
            buf: vec![0u32; 16_384],
            buf_pos: 0,
            buf_len: 0,
          },
        })
      }
    }
  }

  #[inline]
  fn next_u32(&mut self) -> Result<Option<u32>, String> {
    match &mut self.inner {
      U32RangeReaderInner::Memory { slice, pos } => {
        if *pos >= slice.len() {
          return Ok(None);
        }
        let v = slice[*pos];
        *pos += 1;
        Ok(Some(v))
      }
      U32RangeReaderInner::File {
        reader,
        remaining,
        buf,
        buf_pos,
        buf_len,
      } => {
        if *buf_pos < *buf_len {
          let v = buf[*buf_pos];
          *buf_pos += 1;
          return Ok(Some(v));
        }
        if *remaining == 0 {
          return Ok(None);
        }
        let want = (*remaining).min(buf.len());
        let byte_len = want * 4;
        #[cfg(target_endian = "little")]
        {
          let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut buf[..want]);
          reader
            .read_exact(dst)
            .map_err(|e| format!("reading u32 stream: {e}"))?;
        }
        #[cfg(target_endian = "big")]
        {
          let mut raw = vec![0u8; byte_len];
          reader
            .read_exact(&mut raw)
            .map_err(|e| format!("reading u32 stream: {e}"))?;
          for (i, chunk) in raw.chunks_exact(4).enumerate() {
            buf[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
          }
        }
        let _ = byte_len;
        *remaining -= want;
        *buf_len = want;
        *buf_pos = 1;
        Ok(Some(buf[0]))
      }
    }
  }
}

impl U32Stream {
  fn len(&self) -> usize {
    match self {
      U32Stream::Memory(v) => v.len(),
      U32Stream::File { len, .. } => *len,
    }
  }

  fn delete(mut self) -> Result<(), String> {
    if let U32Stream::File { path, .. } = &mut self {
      let p = std::mem::take(path);
      if !p.as_os_str().is_empty() {
        std::fs::remove_file(&p)
          .map_err(|e| format!("removing stream scratch {}: {e}", p.display()))?;
      }
    }
    Ok(())
  }
}

/// Streamed cross-field pair source (e.g. `(name_token, sketch_token)` or
/// `(commit_subject_token, symbol_name_token)`): bypasses the small `COOC_WINDOW = 2`
/// locality limit so English intent terms co-occur directly with identifier tokens.
pub type CrossPairsFn<'a> = &'a dyn Fn(&mut dyn FnMut(&str, &str));

impl LearnedModel {
  /// Train from a re-streamable corpus of tokenized documents. Deterministic for a
  /// fixed corpus order and seed — and bit-identical whether the count pipeline stays
  /// in its buffer or spills through scratch (the equality oracle pins it).
  pub fn train(
    corpus: CorpusFn,
    seed: u64,
    resources: &TrainResources,
  ) -> Result<(LearnedModel, TrainReport), String> {
    Self::train_with_cross_pairs(corpus, &|_| {}, seed, resources)
  }

  /// [`LearnedModel::train`] augmented with explicit cross-field word pairs
  /// (`cross_pairs`) that enter the same PPMI co-occurrence matrix directly without
  /// needing to sit within `COOC_WINDOW` positions of each other.
  pub fn train_with_cross_pairs(
    corpus: CorpusFn,
    cross_pairs: CrossPairsFn,
    seed: u64,
    resources: &TrainResources,
  ) -> Result<(LearnedModel, TrainReport), String> {
    // Pass 1 (the ONLY call to `corpus` and `cross_pairs`!): intern every distinct token
    // in exact first-seen order into compact `u32` raw IDs with zero per-hit String clones,
    // while streaming compact `[doc_len, raw_ids...]` and `[raw_a, raw_b]` to bounded-RAM
    // sequential streams reused by co-occurrence and the sentence pass.
    let stream_mem_cap = (resources.arena_chunk_bytes / 4).clamp(1, 4 << 20);
    let mut raw_ids: FxMap<String, u32> = FxMap::default();
    let mut raw_terms: Vec<String> = Vec::new();
    let mut raw_counts: Vec<u64> = Vec::new();
    let mut doc_writer = U32StreamWriter::new(
      resources.scratch_dir.join("train-docs-raw.scratch"),
      stream_mem_cap,
    );
    let mut doc_block_offsets: Vec<u64> = Vec::new();
    let mut doc_buf: Vec<u32> = Vec::with_capacity(64);
    let mut documents = 0usize;
    let mut token_events = 0u64;
    let mut stream_err: Option<String> = None;

    corpus(&mut |doc: &[String]| {
      if stream_err.is_some() {
        return;
      }
      if documents % DOC_BLOCK_DOCS == 0 {
        doc_block_offsets.push(doc_writer.len() as u64);
      }
      documents += 1;
      doc_buf.clear();
      doc_buf.push(doc.len() as u32);
      for token in doc {
        let id = if let Some(&existing) = raw_ids.get(token.as_str()) {
          raw_counts[existing as usize] += 1;
          existing
        } else {
          let next = raw_terms.len() as u32;
          let owned = token.clone();
          raw_ids.insert(owned.clone(), next);
          raw_terms.push(owned);
          raw_counts.push(1);
          next
        };
        doc_buf.push(id);
        token_events += 1;
      }
      if let Err(err) = doc_writer.push_slice(&doc_buf) {
        stream_err = Some(err);
      }
    });
    if let Some(err) = stream_err {
      return Err(err);
    }
    doc_block_offsets.push(doc_writer.len() as u64);
    let doc_stream = doc_writer.finish()?;

    // Count cross-pair tokens into the exact same vocabulary while streaming their raw
    // ID pairs once (keeps `documents` and `average_doc_len` anchored to the definition
    // corpus for uSIF).
    let mut cross_writer = U32StreamWriter::new(
      resources.scratch_dir.join("train-cross-raw.scratch"),
      stream_mem_cap,
    );
    let mut cross_buf: Vec<u32> = Vec::with_capacity(4096);
    let mut cross_pair_events = 0u64;
    let mut cross_err: Option<String> = None;
    cross_pairs(&mut |a: &str, b: &str| {
      if cross_err.is_some() {
        return;
      }
      cross_pair_events += 1;
      let mut intern_tok = |tok: &str| -> u32 {
        if let Some(&existing) = raw_ids.get(tok) {
          raw_counts[existing as usize] += 1;
          existing
        } else {
          let next = raw_terms.len() as u32;
          let owned = tok.to_string();
          raw_ids.insert(owned.clone(), next);
          raw_terms.push(owned);
          raw_counts.push(1);
          next
        }
      };
      let ia = intern_tok(a);
      let ib = intern_tok(b);
      cross_buf.push(ia);
      cross_buf.push(ib);
      if cross_buf.len() >= 4096 {
        if let Err(err) = cross_writer.push_slice(&cross_buf) {
          cross_err = Some(err);
        }
        cross_buf.clear();
      }
    });
    if let Some(err) = cross_err {
      return Err(err);
    }
    if !cross_buf.is_empty() {
      cross_writer.push_slice(&cross_buf)?;
    }
    let cross_stream = cross_writer.finish()?;
    // Release Pass-1 hash table immediately so its RSS never stacks onto cooc/SVD.
    drop(raw_ids);

    if documents == 0 || token_events == 0 {
      return Err("empty corpus — nothing to train (lexical fallback)".to_string());
    }
    let average_doc_len = token_events as f64 / documents as f64;
    let total_tokens = (token_events + 2 * cross_pair_events) as f64;
    (resources.progress)("learned: pass1 token counts");

    // Matrix vocabulary in exact first-seen order (`raw_id` ascending) for count >= MIN_COUNT.
    let mut raw_to_word = vec![u32::MAX; raw_terms.len()];
    let mut word_terms: Vec<String> = Vec::new();
    let mut word_raw_ids: Vec<u32> = Vec::new();
    for (raw_id, &cnt) in raw_counts.iter().enumerate() {
      if cnt >= MIN_COUNT {
        let wid = word_terms.len() as u32;
        raw_to_word[raw_id] = wid;
        word_terms.push(raw_terms[raw_id].clone());
        word_raw_ids.push(raw_id as u32);
      }
    }
    let matrix_words = word_terms.len();
    if matrix_words == 0 {
      return Err(format!(
        "no token reaches the min-count floor ({MIN_COUNT}) — corpus below the learned \
         tier's floor (lexical fallback)"
      ));
    }

    // Zero-alloc gram vocabulary over matrix words stored in a flat CSR (`word_gram_offsets`,
    // `word_gram_slots`): eliminates `matrix_words` Vec allocations and per-gram String clones.
    let mut exact_grams: FxMap<String, u32> = FxMap::default();
    let mut word_gram_offsets: Vec<usize> = Vec::with_capacity(matrix_words + 1);
    let mut word_gram_slots: Vec<u32> = Vec::with_capacity(matrix_words * 8);
    word_gram_offsets.push(0);
    let mut distinct_grams = 0u32;
    for word in &word_terms {
      SubwordTokenizer::for_each_gram(word, |gram| {
        let slot = if let Some(&existing) = exact_grams.get(gram) {
          existing
        } else {
          let next_id = distinct_grams;
          distinct_grams = next_id + 1;
          exact_grams.insert(gram.to_string(), next_id);
          next_id
        };
        word_gram_slots.push(slot);
      });
      word_gram_offsets.push(word_gram_slots.len());
    }
    let (gram_table, gram_slots) = if (distinct_grams as usize) <= GRAM_BUCKET_BOUND {
      (GramTable::Exact(exact_grams), distinct_grams as usize)
    } else {
      drop(exact_grams);
      let table = GramTable::Bucketed(GRAM_BUCKET_BOUND);
      word_gram_slots.clear();
      word_gram_offsets.clear();
      word_gram_offsets.push(0);
      for word in &word_terms {
        SubwordTokenizer::for_each_gram(word, |gram| {
          if let Some(slot) = table.slot(gram) {
            word_gram_slots.push(slot);
          }
        });
        word_gram_offsets.push(word_gram_slots.len());
      }
      (table, GRAM_BUCKET_BOUND)
    };
    let matrix_rows = matrix_words;
    (resources.progress)("learned: gram tables");

    // Pass 2 — word-only co-occurrence events straight from the compact `u32` streams
    // (ZERO second call to `corpus` or `cross_pairs`, ZERO hash lookups!).
    let expected_events =
      (token_events as f64 * COOC_WINDOW as f64) as u64 + cross_pair_events;
    let buffer =
      buffer_events_for(expected_events, resources.page_bytes, resources.arena_chunk_bytes);
    let feed_doc = |ids: &[u32], push: &mut dyn FnMut(u32, u32)| {
      for (position, &center) in ids.iter().enumerate() {
        let end = (position + COOC_WINDOW + 1).min(ids.len());
        for &context in ids.get(position + 1..end).unwrap_or(&[]) {
          push(center, context);
        }
      }
    };
    let range_count = (expected_events.div_ceil(buffer.max(1) as u64).max(1) as usize)
      .min(merge_fan_in(buffer, resources.page_bytes));
    let counts = if range_count <= 1 {
      let spill_path = resources.scratch_dir.join("train-cooc-full.spill");
      let mut full = SpillCounter::new(spill_path, buffer, resources.page_bytes);
      let mut reader = U32RangeReader::open_range(&doc_stream, 0, doc_stream.len())?;
      let mut ids_buf: Vec<u32> = Vec::with_capacity(64);
      while let Some(doc_len) = reader.next_u32()? {
        ids_buf.clear();
        for _ in 0..doc_len {
          let raw_id = reader
            .next_u32()?
            .ok_or_else(|| "truncated raw doc stream".to_string())?;
          let wid = raw_to_word[raw_id as usize];
          if wid != u32::MAX {
            ids_buf.push(wid);
          }
        }
        let mut err: Option<String> = None;
        feed_doc(&ids_buf, &mut |a, b| {
          if err.is_none()
            && let Err(e) = full.push(a, b)
          {
            err = Some(e);
          }
        });
        if let Some(e) = err {
          return Err(format!("co-occurrence spill failed: {e}"));
        }
      }
      if cross_pair_events > 0 {
        let mut creader = U32RangeReader::open_range(&cross_stream, 0, cross_stream.len())?;
        while let Some(raw_a) = creader.next_u32()? {
          let raw_b = creader
            .next_u32()?
            .ok_or_else(|| "truncated raw cross stream".to_string())?;
          let wa = raw_to_word[raw_a as usize];
          let wb = raw_to_word[raw_b as usize];
          if wa != u32::MAX && wb != u32::MAX {
            full
              .push(wa, wb)
              .map_err(|e| format!("co-occurrence spill failed: {e}"))?;
          }
        }
      }
      (resources.progress)("learned: cooc events fed");
      full.finish()?
    } else {
      let num_blocks = doc_block_offsets.len().saturating_sub(1);
      let blocks_per_range = num_blocks.div_ceil(range_count).max(1);
      let doc_ranges = num_blocks.div_ceil(blocks_per_range).max(1);
      let cross_count = cross_pair_events as usize;
      let cross_ranges = if cross_count > 0 {
        cross_count.div_ceil(buffer.max(1)).max(1)
      } else {
        0
      };
      let cross_per_range = if cross_ranges > 0 {
        cross_count.div_ceil(cross_ranges).max(1)
      } else {
        1
      };
      let total_ranges = doc_ranges + cross_ranges;
      (resources.progress)("learned: cooc events fed");
      count_ranges(
        &resources.scratch_dir,
        total_ranges,
        matrix_rows,
        buffer,
        resources.page_bytes,
        |range, push| {
          if range < doc_ranges {
            let b_start = range * blocks_per_range;
            let b_end = ((range + 1) * blocks_per_range).min(num_blocks);
            if b_start >= b_end {
              return Ok(());
            }
            let u_start = doc_block_offsets[b_start] as usize;
            let u_end = doc_block_offsets[b_end] as usize;
            let mut reader = U32RangeReader::open_range(&doc_stream, u_start, u_end)?;
            let mut ids_buf: Vec<u32> = Vec::with_capacity(64);
            while let Some(doc_len) = reader.next_u32()? {
              ids_buf.clear();
              for _ in 0..doc_len {
                let raw_id = reader
                  .next_u32()?
                  .ok_or_else(|| "truncated raw doc stream".to_string())?;
                let wid = raw_to_word[raw_id as usize];
                if wid != u32::MAX {
                  ids_buf.push(wid);
                }
              }
              feed_doc(&ids_buf, &mut |a, b| push(a, b));
            }
          } else {
            let cr = range - doc_ranges;
            let start_p = cr * cross_per_range;
            let end_p = ((cr + 1) * cross_per_range).min(cross_count);
            if start_p >= end_p {
              return Ok(());
            }
            let mut reader = U32RangeReader::open_range(&cross_stream, start_p * 2, end_p * 2)?;
            while let Some(raw_a) = reader.next_u32()? {
              let raw_b = reader
                .next_u32()?
                .ok_or_else(|| "truncated raw cross stream".to_string())?;
              let wa = raw_to_word[raw_a as usize];
              let wb = raw_to_word[raw_b as usize];
              if wa != u32::MAX && wb != u32::MAX {
                push(wa, wb);
              }
            }
          }
          Ok(())
        },
      )?
    };
    cross_stream.delete()?;
    drop(doc_block_offsets);
    if counts.total_events() == 0 {
      return Err("no co-occurrence events — documents too short (lexical fallback)".to_string());
    }
    (resources.progress)("learned: cooc spilled+merged");

    // Pass 1 over the aggregated word-pair stream: parallel chunked PPMI + Binomial(c, 1/2)
    // thinning via precomputed `PpmiTables` (zero `powf` per pair!), folded in exact
    // ascending order into CSR row counts, PPMI cache, and thinned half marginals.
    let full_marginals = counts.marginals();
    let full_total = counts.total_events() as f64;
    let full_mass = smoothed_mass(full_marginals)?;
    let full_tables = PpmiTables::new(full_marginals, full_total, full_mass);
    let mut row_counts = vec![0usize; matrix_rows];
    let mut marginals_a = vec![0u64; matrix_rows];
    let mut marginals_b = vec![0u64; matrix_rows];
    let (mut total_a, mut total_b) = (0u64, 0u64);
    let thin_seed = seed ^ 0xB10C_4A1F_5EED_0001;
    let mut ppmi_writer = PpmiCacheWriter::new(
      resources.scratch_dir.join("train-ppmi.scratch"),
      2_000_000,
    );
    {
      struct EvaluatedPair {
        a: u32,
        b: u32,
        pos_pmi: f32,
        c0: u64,
        c1: u64,
      }
      const PPMI_CHUNK: usize = 65_536;
      let mut pair_iter = counts.iter()?;
      let mut chunk: Vec<(u32, u32, u64)> = Vec::with_capacity(PPMI_CHUNK);
      loop {
        chunk.clear();
        for _ in 0..PPMI_CHUNK {
          match pair_iter.next() {
            Some(Ok(rec)) => chunk.push(rec),
            Some(Err(err)) => return Err(err),
            None => break,
          }
        }
        if chunk.is_empty() {
          break;
        }
        let evaluated: Vec<Result<EvaluatedPair, String>> = if chunk.len() >= 1024 {
          chunk
            .par_iter()
            .map(|&(a, b, count)| {
              let pmi = full_tables.symmetric_pmi(a, b, count)?;
              let pos_pmi = if pmi > 0.0 { pmi as f32 } else { 0.0 };
              let c0 = binomial_half(count, a, b, thin_seed);
              Ok(EvaluatedPair {
                a,
                b,
                pos_pmi,
                c0,
                c1: count - c0,
              })
            })
            .collect()
        } else {
          chunk
            .iter()
            .map(|&(a, b, count)| {
              let pmi = full_tables.symmetric_pmi(a, b, count)?;
              let pos_pmi = if pmi > 0.0 { pmi as f32 } else { 0.0 };
              let c0 = binomial_half(count, a, b, thin_seed);
              Ok(EvaluatedPair {
                a,
                b,
                pos_pmi,
                c0,
                c1: count - c0,
              })
            })
            .collect()
        };
        for item in evaluated {
          let EvaluatedPair { a, b, pos_pmi, c0, c1 } = item?;
          if pos_pmi > 0.0 {
            row_counts[a as usize] += 1;
            if a != b {
              row_counts[b as usize] += 1;
            }
            ppmi_writer.push(a, b, pos_pmi)?;
          }
          if c0 > 0 {
            marginals_a[a as usize] += c0;
            marginals_a[b as usize] += c0;
            total_a += c0;
          }
          if c1 > 0 {
            marginals_b[a as usize] += c1;
            marginals_b[b as usize] += c1;
            total_b += c1;
          }
        }
      }
    }
    drop(full_tables);
    let ppmi_cache = ppmi_writer.finish()?;

    // Pass 2 overlapped: fill SymmetricCsr from cached PPMI triples while estimating σ via
    // parallel-evaluated exact-order Binomial thinning.
    let (sigma_result, matrix_result) = rayon::join(
      || {
        estimate_noise_sigma_thinned(
          counts.iter()?,
          &marginals_a,
          total_a,
          &marginals_b,
          total_b,
          matrix_rows,
          thin_seed,
        )
      },
      || SymmetricCsr::from_sized_triples(matrix_rows, &row_counts, ppmi_cache.iter()?),
    );
    let sigma = sigma_result?;
    (resources.progress)("learned: noise sigma");

    let matrix = matrix_result?;
    let cooc_pairs = matrix.nnz();
    ppmi_cache.delete()?;
    counts.delete()?;
    drop(row_counts);
    drop(marginals_a);
    drop(marginals_b);
    (resources.progress)("learned: ppmi csr");

    let probe_dim = DIMENSION_CLAMP.1.min(matrix_rows);
    let eigen = top_symmetric_eigen(
      &matrix,
      probe_dim,
      seed,
      FactorWorkspace::Scratch {
        dir: &resources.scratch_dir,
      },
    )?;
    drop(matrix);
    (resources.progress)("learned: eigen");
    let factors = eigen.eigenvalues.len();
    let magnitudes: Vec<f64> = eigen.eigenvalues.iter().map(|v| v.abs()).collect();
    let signal = soft_threshold(&magnitudes, sigma, matrix_rows);
    let selection = select_dimension(&signal, sigma, matrix_rows, DIMENSION_CLAMP)?;
    let dim = selection.d.min(factors);

    // Symmetric Σ^0.5 weighting (TACL: p = 0.5) on word rows.
    let mut word_rows = vec![0.0f32; matrix_words * dim];
    let scales_f32: Vec<f32> = magnitudes[..dim].iter().map(|&m| m.sqrt() as f32).collect();
    word_rows
      .par_chunks_exact_mut(dim)
      .zip(eigen.vectors.par_chunks_exact(factors))
      .for_each(|(dst, src)| {
        for ((d, &s), &sc) in dst.iter_mut().zip(&src[..dim]).zip(&scales_f32) {
          *d = s * sc;
        }
      });
    drop(eigen);

    // Fold subword gram vectors out of the factorized word rows as the sublinear
    // frequency-weighted mean via compact inverted CSR `gram -> ascending words`.
    let mut gram_counts = vec![0usize; gram_slots];
    for &g in &word_gram_slots {
      gram_counts[g as usize] += 1;
    }
    let mut gram_offsets = vec![0usize; gram_slots + 1];
    for g in 0..gram_slots {
      gram_offsets[g + 1] = gram_offsets[g] + gram_counts[g];
    }
    let mut gram_words = vec![0u32; gram_offsets[gram_slots]];
    let mut gram_cursor = gram_offsets.clone();
    for word_id in 0..matrix_words {
      let s = word_gram_offsets[word_id];
      let e = word_gram_offsets[word_id + 1];
      for &g in &word_gram_slots[s..e] {
        let pos = gram_cursor[g as usize];
        gram_words[pos] = word_id as u32;
        gram_cursor[g as usize] = pos + 1;
      }
    }
    drop(word_gram_offsets);
    drop(word_gram_slots);
    drop(gram_counts);
    drop(gram_cursor);

    let word_weights: Vec<f64> = word_raw_ids
      .iter()
      .map(|&raw_id| (raw_counts[raw_id as usize] as f64).powf(CDS_ALPHA))
      .collect();
    let mut gram_rows = vec![0.0f32; gram_slots * dim];
    gram_rows
      .par_chunks_mut(dim)
      .enumerate()
      .for_each_init(
        || vec![0.0f64; dim],
        |acc, (g, out_row)| {
          let start = gram_offsets[g];
          let end = gram_offsets[g + 1];
          if start == end {
            return;
          }
          acc.fill(0.0);
          let mut weight_sum = 0.0f64;
          for &word_id in &gram_words[start..end] {
            let w = word_weights[word_id as usize];
            weight_sum += w;
            let w_row = &word_rows[word_id as usize * dim..(word_id as usize + 1) * dim];
            for (slot_acc, &val) in acc.iter_mut().zip(w_row) {
              *slot_acc += w * val as f64;
            }
          }
          if weight_sum > 0.0 {
            let inv = 1.0 / weight_sum;
            for (slot_out, &sum) in out_row.iter_mut().zip(acc.iter()) {
              *slot_out = (sum * inv) as f32;
            }
          }
        },
      );
    drop(gram_offsets);
    drop(gram_words);
    drop(word_weights);

    // ABTT on the word vectors.
    let abtt = Abtt::fit(&word_rows, matrix_words, dim)?;
    let mut word_ids = FxMap::with_capacity_and_hasher(matrix_words, Default::default());
    for (id, term) in word_terms.iter().enumerate() {
      word_ids.insert(term.clone(), id as u32);
    }
    let probabilities: Vec<f64> = raw_counts.iter().map(|&c| c as f64 / total_tokens).collect();
    let usif = UsifWeighting::from_frequencies(&probabilities, average_doc_len)?;
    drop(probabilities);

    let mut prototype = LearnedModel {
      dim,
      word_terms,
      word_ids,
      word_rows,
      gram_table,
      gram_rows,
      frequencies: FxMap::default(), // populated from (raw_terms, raw_counts) after sentence pass
      usif,
      abtt,
      sentence: SentenceComponents {
        lambdas: Vec::new(),
        components: Vec::new(),
        canonical_indices: Vec::new(),
      },
    };
    (resources.progress)("learned: abtt+folded-grams");
    (resources.progress)("learned: usif fit");

    // Precompute ABTT + L2-normalized vectors and uSIF weights ONCE for all `matrix_words`
    // in-vocabulary words so the sentence pass avoids repeating ABTT/norm/weight millions
    // of times across documents (bit-identical to `token_vector_from_row_via`).
    let mut word_unit_vecs = vec![0.0f32; matrix_words * dim];
    let mut word_valid = vec![0u8; matrix_words];
    let mut word_usif_weights = vec![0.0f32; matrix_words];
    word_unit_vecs
      .par_chunks_exact_mut(dim)
      .zip(word_valid.par_iter_mut())
      .zip(word_usif_weights.par_iter_mut())
      .enumerate()
      .for_each(|(wid, ((out, valid), weight_slot))| {
        let src = &prototype.word_rows[wid * dim..(wid + 1) * dim];
        out.copy_from_slice(src);
        if out.iter().all(|v| *v == 0.0) {
          return;
        }
        prototype.abtt.apply(out);
        let norm = out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
        if norm <= 0.0 || !norm.is_finite() {
          return;
        }
        let inverse = (1.0 / norm) as f32;
        for v in out.iter_mut() {
          *v *= inverse;
        }
        *valid = 1;
        let freq = raw_counts[word_raw_ids[wid] as usize] as f64 / total_tokens;
        *weight_slot = prototype.usif.weight(freq) as f32;
      });
    drop(word_raw_ids);

    // Sentence-PC Gram over every training document read straight from `doc_stream` in
    // fixed 65,536-doc batches (exact same fold boundaries -> bit-identical, ZERO corpus
    // re-walk, ZERO Vec<Vec<String>> cloning, ONE reused 64 MiB batch matrix).
    const SENTENCE_BATCH_DOCS: usize = 65_536;
    let mut gram_acc = vec![0.0f64; dim * dim];
    let mut matrix = vec![0.0f32; SENTENCE_BATCH_DOCS.min(documents) * dim];
    let mut batch_offsets: Vec<usize> = Vec::with_capacity(SENTENCE_BATCH_DOCS + 1);
    let mut batch_raw_ids: Vec<u32> = Vec::with_capacity(SENTENCE_BATCH_DOCS * 12);
    let mut doc_reader = U32RangeReader::open_range(&doc_stream, 0, doc_stream.len())?;

    loop {
      batch_offsets.clear();
      batch_raw_ids.clear();
      batch_offsets.push(0);
      while batch_offsets.len() <= SENTENCE_BATCH_DOCS {
        let Some(doc_len) = doc_reader.next_u32()? else {
          break;
        };
        for _ in 0..doc_len {
          let raw_id = doc_reader
            .next_u32()?
            .ok_or_else(|| "truncated raw doc stream in sentence pass".to_string())?;
          batch_raw_ids.push(raw_id);
        }
        batch_offsets.push(batch_raw_ids.len());
      }
      let batch_docs = batch_offsets.len() - 1;
      if batch_docs == 0 {
        break;
      }
      let active_mat = &mut matrix[..batch_docs * dim];
      active_mat
        .par_chunks_exact_mut(dim)
        .enumerate()
        .for_each_init(
          || (vec![0.0f32; dim], vec![0.0f64; dim]),
          |(token_vec, gram_acc_buf), (doc_idx, out)| {
            out.fill(0.0);
            let s = batch_offsets[doc_idx];
            let e = batch_offsets[doc_idx + 1];
            let doc_len = e - s;
            let mut used = 0usize;
            for &raw_id in &batch_raw_ids[s..e] {
              let wid = raw_to_word[raw_id as usize];
              if wid != u32::MAX {
                let widx = wid as usize;
                if word_valid[widx] != 0 {
                  let weight = word_usif_weights[widx];
                  let wvec = &word_unit_vecs[widx * dim..(widx + 1) * dim];
                  for (slot, &val) in out.iter_mut().zip(wvec) {
                    *slot += weight * val;
                  }
                  used += 1;
                }
              } else {
                let tok = raw_terms[raw_id as usize].as_str();
                if token_vector_from_row_via(&prototype, tok, None, token_vec, gram_acc_buf) {
                  let freq = raw_counts[raw_id as usize] as f64 / total_tokens;
                  let weight = prototype.usif.weight(freq) as f32;
                  for (slot, &val) in out.iter_mut().zip(token_vec.iter()) {
                    *slot += weight * val;
                  }
                  used += 1;
                }
              }
            }
            if used > 0 {
              let inverse = 1.0 / doc_len.max(1) as f32;
              for value in out.iter_mut() {
                *value *= inverse;
              }
            }
          },
        );
      for (total, part) in gram_acc
        .iter_mut()
        .zip(super::rsvd::block_gram_sym(active_mat, dim))
      {
        *total += part;
      }
    }
    drop(doc_reader);
    doc_stream.delete()?;
    drop(matrix);
    drop(batch_offsets);
    drop(batch_raw_ids);
    drop(word_unit_vecs);
    drop(word_valid);
    drop(word_usif_weights);
    drop(raw_to_word);

    // Move `(raw_terms, raw_counts)` directly into `prototype.frequencies` (zero clones!).
    let mut frequencies = FxMap::with_capacity_and_hasher(raw_terms.len(), Default::default());
    for (term, count) in raw_terms.into_iter().zip(raw_counts) {
      frequencies.insert(term, count as f64 / total_tokens);
    }
    prototype.frequencies = frequencies;

    // Free PCA rotation into the post-uSIF-variance-ordered eigenbasis V of `gram_acc`.
    let (sentence, basis_v) = SentenceComponents::from_gram_with_basis(&gram_acc, dim)?;
    rotate_rows_in_place(&mut prototype.word_rows, dim, &basis_v);
    rotate_rows_in_place(&mut prototype.gram_rows, dim, &basis_v);
    rotate_rows_in_place(&mut prototype.abtt.mean, dim, &basis_v);
    for comp in &mut prototype.abtt.components {
      rotate_rows_in_place(comp, dim, &basis_v);
    }
    prototype.sentence = sentence;
    (resources.progress)("learned: sentence pass");

    let report = TrainReport {
      documents,
      token_events,
      matrix_words,
      gram_slots,
      cooc_pairs,
      noise_sigma: sigma,
      selected_dim: dim,
      usif_a: prototype.usif.a,
      average_doc_len,
    };
    Ok((prototype, report))
  }

  /// [`compose_raw_via`] over this owned model — the pipeline exists once, generic
  /// over [`TokenLexicon`]. Production goes through the generic pipeline directly;
  /// this named surface serves the distributional diagnostics.
  #[cfg(test)]
  fn compose_raw(&self, token: &str, out: &mut [f32]) {
    compose_raw_via(self, token, out);
  }

  /// [`token_vector_via`] over this owned model (test/diagnostic surface, as above).
  #[cfg(test)]
  fn token_vector(&self, token: &str, out: &mut [f32]) -> bool {
    token_vector_via(self, token, out)
  }

  /// Embed arbitrary text: tokenize (the system-wide rules) → uSIF pooling → piecewise
  /// sentence-component removal → final L2 normalization (the tier's contract: unit
  /// rows, cosine-ordering distances, the algebraic orthogonality boundary).
  /// A text with no representable token embeds as the zero vector — callers treat that
  /// as "no semantic signal", exactly like the lexical embedder's empty case.
  pub fn embed_text(&self, text: &str, out: &mut [f32]) {
    embed_text_via(self, text, out);
  }

  /// Embed pre-tokenized words directly without re-tokenizing or allocating a `Vec<String>`.
  pub fn embed_tokens_into<S: AsRef<str>>(&self, tokens: &[S], out: &mut [f32]) {
    embed_tokens_via(self, tokens, out);
  }

  /// Embed field-weighted `(token, weight)` pairs directly through the ONE generic pipeline.
  pub fn embed_weighted_tokens_into<S: AsRef<str>>(&self, weighted: &[(S, f32)], out: &mut [f32]) {
    embed_weighted_tokens_via(self, weighted, out);
  }
}

/// Shared test corpus, visible to sibling modules' tests (persist round-trips train
/// through it).
#[cfg(test)]
pub(super) mod tests_support {
  /// Six word families that never co-occur, repeated enough to clear the min-count
  /// floor and de-generate α. SIX, deliberately: ABTT removes ⌈d/100⌉ = 1 principal
  /// component, and with F families the centered word cloud spans F−1 directions — the
  /// method's premise (top PCs are artifacts, not the only signal axis) requires
  /// F − 1 > components removed. F = 2 is the exact degenerate point, pinned in the
  /// model tests.
  pub const FAMILIES: [[&str; 4]; 6] = [
    ["socket", "buffer", "alloc", "packet"],
    ["parser", "token", "grammar", "syntax"],
    ["thread", "mutex", "futex", "sched"],
    ["inode", "dentry", "vfs", "mount"],
    ["page", "folio", "pte", "tlb"],
    ["crypto", "cipher", "digest", "nonce"],
  ];

  pub fn corpus(callback: &mut dyn FnMut(&[String])) {
    let doc = |words: &[&str]| words.iter().map(|w| w.to_string()).collect::<Vec<_>>();
    for i in 0..30 {
      for family in FAMILIES {
        callback(&doc(&family));
      }
      // Low-frequency noise below the min-count floor, varying per iteration.
      callback(&doc(&[&format!("noise{i}"), "socket"]));
    }
  }
}

#[cfg(test)]
mod tests {
  use super::tests_support::corpus as corpus_fn;
  use super::*;

  fn test_resources(tag: &str) -> TrainResources {
    let dir = std::env::temp_dir().join(format!("vorpal-train-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    TrainResources {
      scratch_dir: dir,
      page_bytes: 4096,
      arena_chunk_bytes: 64 * 1024,
      progress: |_| {},
    }
  }

  #[test]
  fn trains_and_separates_families() {
    let resources = test_resources("families");
    let (model, report) = LearnedModel::train(&corpus_fn, 42, &resources).unwrap();
    assert!(report.matrix_words >= 24, "{report:?}");
    assert!(report.selected_dim >= 1);
    assert!(report.noise_sigma.is_finite());

    let embed = |text: &str| {
      let mut v = vec![0.0f32; model.dim];
      model.embed_text(text, &mut v);
      v
    };
    let cos = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let socket = embed("socket");
    let packet = embed("packet");
    let buffer = embed("buffer");
    let alloc = embed("alloc");
    let grammar = embed("grammar");
    assert!(socket.iter().any(|v| *v != 0.0));
    // Distributional invariants — what PPMI-SVD actually promises. In window-2 chain
    // documents [s, b, a, p], socket and packet have IDENTICAL context profiles (both
    // flanked by {buffer, alloc}; the window never pairs s with p), so they must embed
    // nearly identically and survive ABTT + uSIF removal; buffer/alloc share the two
    // contexts {socket, packet}. Adjacent-in-document pairs (socket/buffer) share only
    // {alloc} and are NOT predicted close — first-order co-occurrence is not what a
    // distributional model measures (`stage_cosines_probe` prints the full picture;
    // measured here: +0.997 identical-context vs +0.165 cross-family — the margins
    // below sit far inside the measured gap).
    assert!(
      cos(&socket, &packet) > 0.9,
      "identical-context pair diverged: {}",
      cos(&socket, &packet)
    );
    assert!(
      cos(&socket, &packet) > cos(&socket, &grammar) + 0.5,
      "identical-context pair must dominate cross-family: {} vs {}",
      cos(&socket, &packet),
      cos(&socket, &grammar)
    );
    assert!(
      cos(&buffer, &alloc) > cos(&socket, &grammar),
      "shared-context pair {} must beat cross-family {}",
      cos(&buffer, &alloc),
      cos(&socket, &grammar)
    );
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
  }

  #[test]
  fn oov_tokens_compose_deterministic_nonzero_vectors() {
    let resources = test_resources("oov");
    let (model, _) = LearnedModel::train(&corpus_fn, 42, &resources).unwrap();
    // "sockets" shares grams with the in-vocabulary "socket".
    let mut first = vec![0.0f32; model.dim];
    let mut second = vec![0.0f32; model.dim];
    model.embed_text("sockets", &mut first);
    model.embed_text("sockets", &mut second);
    assert!(first.iter().any(|v| *v != 0.0), "OOV must compose from grams");
    assert_eq!(
      first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      second.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // An OOV word sharing grams with "socket" lands nearer the socket family.
    let mut socket = vec![0.0f32; model.dim];
    model.embed_text("socket", &mut socket);
    let mut grammar = vec![0.0f32; model.dim];
    model.embed_text("grammar", &mut grammar);
    let cos = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    assert!(cos(&first, &socket) > cos(&first, &grammar));
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
  }

  #[test]
  fn training_is_bit_deterministic() {
    let resources = test_resources("determinism");
    let (model_a, _) = LearnedModel::train(&corpus_fn, 7, &resources).unwrap();
    let (model_b, _) = LearnedModel::train(&corpus_fn, 7, &resources).unwrap();
    assert_eq!(model_a.dim, model_b.dim);
    assert_eq!(
      model_a.word_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      model_b.word_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let mut a = vec![0.0f32; model_a.dim];
    let mut b = vec![0.0f32; model_b.dim];
    model_a.embed_text("socket buffer alloc", &mut a);
    model_b.embed_text("socket buffer alloc", &mut b);
    assert_eq!(
      a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
  }

  #[test]
  fn spilled_and_in_buffer_training_produce_identical_models() {
    // The same corpus through the never-spills path (roomy policy floor) and through a
    // deliberately starved pipeline (16-byte arena floor → √N buffer → many runs and
    // merge levels; 64-byte pages → small fan-in): the models must match BIT FOR BIT.
    // The external count pipeline is an equality-preserving implementation detail of
    // scale, never an approximation.
    let roomy = test_resources("roomy");
    let starved = TrainResources {
      scratch_dir: test_resources("starved").scratch_dir,
      page_bytes: 64,
      arena_chunk_bytes: 16,
      progress: |_| {},
    };
    let (model_a, _) = LearnedModel::train(&corpus_fn, 7, &roomy).unwrap();
    let (model_b, _) = LearnedModel::train(&corpus_fn, 7, &starved).unwrap();
    assert_eq!(model_a.dim, model_b.dim);
    assert_eq!(
      model_a.word_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      model_b.word_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
      model_a.gram_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      model_b.gram_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let mut a = vec![0.0f32; model_a.dim];
    let mut b = vec![0.0f32; model_b.dim];
    model_a.embed_text("socket buffer alloc", &mut a);
    model_b.embed_text("socket buffer alloc", &mut b);
    assert_eq!(
      a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&roomy.scratch_dir);
    let _ = std::fs::remove_dir_all(&starved.scratch_dir);
  }

  #[test]
  fn degenerate_corpora_are_typed_errors() {
    let resources = test_resources("degenerate");
    let empty = |_cb: &mut dyn FnMut(&[String])| {};
    assert!(LearnedModel::train(&empty, 1, &resources).is_err());
    // Everything below the min-count floor.
    let sparse = |cb: &mut dyn FnMut(&[String])| {
      let doc: Vec<String> = vec!["one".into(), "two".into()];
      cb(&doc);
    };
    assert!(LearnedModel::train(&sparse, 1, &resources).is_err());
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
  }

  /// Diagnostic probe (run with --nocapture): cosine of key pairs at every pipeline
  /// stage, so a geometry inversion identifies its own stage.
  #[test]
  fn stage_cosines_probe() {
    let resources = test_resources("probe");
    let (model, report) = LearnedModel::train(&corpus_fn, 42, &resources).unwrap();
    println!("report: {report:?}");
    let cos = |a: &[f32], b: &[f32]| -> f64 {
      let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
      let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
      let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
      if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
    };
    let pairs = [
      ("socket", "buffer"),
      ("socket", "packet"),
      ("buffer", "alloc"),
      ("socket", "grammar"),
      ("socket", "cipher"),
    ];
    for (x, y) in pairs {
      let mut raw_x = vec![0.0f32; model.dim];
      let mut raw_y = vec![0.0f32; model.dim];
      model.compose_raw(x, &mut raw_x);
      model.compose_raw(y, &mut raw_y);
      let mut tok_x = vec![0.0f32; model.dim];
      let mut tok_y = vec![0.0f32; model.dim];
      let _ = model.token_vector(x, &mut tok_x);
      let _ = model.token_vector(y, &mut tok_y);
      let mut fin_x = vec![0.0f32; model.dim];
      let mut fin_y = vec![0.0f32; model.dim];
      model.embed_text(x, &mut fin_x);
      model.embed_text(y, &mut fin_y);
      println!(
        "{x:>7}/{y:<7}  raw {:+.3}  post-abtt {:+.3}  final {:+.3}",
        cos(&raw_x, &raw_y),
        cos(&tok_x, &tok_y),
        cos(&fin_x, &fin_y),
      );
    }
    // Stored-row cosines (the persisted COMPOSED word vectors), directly from the table.
    let row = |term: &str| -> Vec<f32> {
      let id = model.word_ids[term] as usize;
      model.word_rows[id * model.dim..(id + 1) * model.dim].to_vec()
    };
    for (x, y) in pairs {
      println!(
        "{x:>7}/{y:<7}  stored-composed-row {:+.3}",
        cos(&row(x), &row(y))
      );
    }
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
  }

  #[test]
  fn two_family_degenerate_corpus_is_deterministic_documented_behavior() {
    // With exactly TWO families, the centered word cloud spans ONE direction; ABTT's
    // single removed component IS that axis, and what survives is within-family
    // residual noise — anti-correlated by construction (residuals sum to ~0 inside a
    // family, so pairwise cosines sit near −1/(family_size−1)). This is the cited
    // method faithfully applied below its regime, NOT a defect to "fix" by special-
    // casing: whether such corpora ship a learned tier at all is the eval gate's
    // decision (the Stage-1 small-corpus floor), pinned at integration level. Here we
    // pin only what train() guarantees everywhere: success and bit-determinism.
    let two_families = |cb: &mut dyn FnMut(&[String])| {
      let doc = |words: &[&str]| words.iter().map(|w| w.to_string()).collect::<Vec<_>>();
      for i in 0..30 {
        cb(&doc(&["socket", "buffer", "alloc", "packet"]));
        cb(&doc(&["parser", "token", "grammar", "syntax"]));
        cb(&doc(&[&format!("noise{i}"), "socket"]));
      }
    };
    let resources = test_resources("two-family");
    let (model_a, _) = LearnedModel::train(&two_families, 11, &resources).unwrap();
    let (model_b, _) = LearnedModel::train(&two_families, 11, &resources).unwrap();
    let mut a = vec![0.0f32; model_a.dim];
    let mut b = vec![0.0f32; model_b.dim];
    model_a.embed_text("socket buffer", &mut a);
    model_b.embed_text("socket buffer", &mut b);
    assert_eq!(
      a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
  }

  #[test]
  fn unrepresentable_text_embeds_to_zero() {
    let resources = test_resources("unrepresentable");
    let (model, _) = LearnedModel::train(&corpus_fn, 42, &resources).unwrap();
    let mut v = vec![1.0f32; model.dim];
    model.embed_text("", &mut v);
    assert!(v.iter().all(|x| *x == 0.0));
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
  }

  #[test]
  fn cross_pairs_connect_disjoint_vocabulary_and_match_across_spill() {
    // Prose terms ("datagram", "syntaxtree") never appear inside the base documents, only
    // bridged to identifier tokens ("socket"/"buffer"/"alloc"/"packet" vs "grammar") via
    // cross-field pairs. Verifies: (1) cross-pair tokens enter the vocab and share the
    // linked family's context profile, and (2) roomy and starved/spilled runs are bit-identical.
    let cross_pairs = |cb: &mut dyn FnMut(&str, &str)| {
      for _ in 0..16 {
        cb("datagram", "buffer");
        cb("datagram", "alloc");
        cb("syntaxtree", "grammar");
      }
    };
    let mut res_mem = test_resources("cross-mem");
    res_mem.arena_chunk_bytes = 256 * 1024;
    let (m_mem, _) =
      LearnedModel::train_with_cross_pairs(&corpus_fn, &cross_pairs, 42, &res_mem).unwrap();

    let mut res_spill = test_resources("cross-spill");
    res_spill.page_bytes = 512;
    res_spill.arena_chunk_bytes = 512;
    let (m_spill, _) =
      LearnedModel::train_with_cross_pairs(&corpus_fn, &cross_pairs, 42, &res_spill).unwrap();

    assert_eq!(m_mem.dim, m_spill.dim);
    assert!(m_mem.word_ids.contains_key("datagram"));
    assert!(m_mem.word_ids.contains_key("syntaxtree"));

    let mut dg_mem = vec![0.0f32; m_mem.dim];
    let mut dg_spill = vec![0.0f32; m_spill.dim];
    let mut sock_v = vec![0.0f32; m_mem.dim];
    let mut gram_v = vec![0.0f32; m_mem.dim];
    m_mem.embed_text("datagram", &mut dg_mem);
    m_spill.embed_text("datagram", &mut dg_spill);
    m_mem.embed_text("socket", &mut sock_v);
    m_mem.embed_text("grammar", &mut gram_v);

    assert_eq!(
      dg_mem.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      dg_spill.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "in-buffer and spilled cross-pair training must be bit-identical"
    );
    let cos = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let cos_same = cos(&dg_mem, &sock_v);
    let cos_other = cos(&dg_mem, &gram_v);
    assert!(
      cos_same > cos_other + 0.1,
      "cross-pair bridge should align 'datagram' with 'socket' ({cos_same:.3}) over 'grammar' ({cos_other:.3})"
    );

    let _ = std::fs::remove_dir_all(&res_mem.scratch_dir);
    let _ = std::fs::remove_dir_all(&res_spill.scratch_dir);
  }

  #[test]
  fn training_streams_corpus_once_and_is_bit_identical_across_thread_counts() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let corpus_calls = AtomicUsize::new(0);
    let cross_calls = AtomicUsize::new(0);
    let counted_corpus = |cb: &mut dyn FnMut(&[String])| {
      corpus_calls.fetch_add(1, Ordering::SeqCst);
      corpus_fn(cb);
    };
    let counted_cross = |cb: &mut dyn FnMut(&str, &str)| {
      cross_calls.fetch_add(1, Ordering::SeqCst);
      for _ in 0..8 {
        cb("datagram", "buffer");
        cb("syntaxtree", "grammar");
      }
    };

    let mut res_wide = test_resources("thread-det-wide");
    res_wide.page_bytes = 512;
    res_wide.arena_chunk_bytes = 512;
    let (m_wide, _) =
      LearnedModel::train_with_cross_pairs(&counted_corpus, &counted_cross, 42, &res_wide)
        .unwrap();
    assert_eq!(corpus_calls.load(Ordering::SeqCst), 1, "corpus must stream once");
    assert_eq!(cross_calls.load(Ordering::SeqCst), 1, "cross_pairs must stream once");

    let mut res_one = test_resources("thread-det-one");
    res_one.page_bytes = 512;
    res_one.arena_chunk_bytes = 512;
    let (m_one, _) = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| {
        LearnedModel::train_with_cross_pairs(&counted_corpus, &counted_cross, 42, &res_one)
          .unwrap()
      });

    assert_eq!(m_wide.dim, m_one.dim);
    assert_eq!(
      m_wide.word_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      m_one.word_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
      m_wide.gram_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      m_one.gram_rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&res_wide.scratch_dir);
    let _ = std::fs::remove_dir_all(&res_one.scratch_dir);
  }
}
