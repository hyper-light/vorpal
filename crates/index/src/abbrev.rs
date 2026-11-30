//! Unsupervised corpus-specific acronym & abbreviation mining (`abbrev.bin`, Wave B1):
//! bridges the identifier-vs-English vocabulary gap (`skb ↔ socket buffer`,
//! `vma ↔ virtual memory area`, `bio ↔ block io`, `rb ↔ red black`, `mro ↔ method
//! resolution order`, `hrtimer ↔ high resolution timer`, `cwnd ↔ congestion window`)
//! with **zero hardcoded dictionaries** — 100% mined deterministically from the indexed
//! codebase itself.
//!
//! Extractors (every pass runs in parallel over node-id ranges; output is byte-identical
//! for any thread count):
//! 1. **Schwartz-Hearst parenthetical definitions** (PSB 2003): scans doc comments and
//!    project `.rst` docs for `long form (ABBR)` pairs where `ABBR` is an actual identifier
//!    token in the codebase (or ALL-CAPS acronym) and matches the preceding phrase backward.
//! 2. **Parallel identifier ↔ doc-phrase subsequence alignment**: across definitions with
//!    doc summaries, detects short identifier tokens (`2..=8` ASCII letters, absent from
//!    the doc) that repeatedly align with a contiguous 2–4 word doc phrase whose initials /
//!    consonant skeleton contains the token in order (each content word contributing ≥ 1
//!    letter), gated by strict corpus support and dominance filters.
//! 3. **Single-word prefix abbreviations** (`dict ↔ dictionary`), gated by PMI lift.
//! 4. **Cross-field PMI bridges** (`prose_tok → ident_tok`) from doc/sketch text against
//!    definition names, plus git commit subjects against modified definitions.
//!
//! Layout (`abbrev.bin`, little-endian, deterministic, atomic tmp+rename, `xxh3_128` trailer):
//!   `[VABR][version u32 = 4][stamp u64][entry_count u32][bridge_count u32]`
//!   `entry_count × { count u32, abbr_len u16, abbr bytes, phrase_words u8, (w_len u16, w bytes)... }`
//!   `bridge_count × { weight_q1000 u16, prose_len u16, prose bytes, ident_len u16, ident bytes }`
//!   `[xxh3_128 trailer: 16 bytes]`

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use vorpal_kg::{Kg, NodeId, NodeView, SymbolKind};

use crate::sketch::{FastMap, FastSet, SketchSidecar, for_each_token};

const MAGIC: &[u8; 4] = b"VABR";
pub(crate) const VERSION: u32 = 4;
const FILE_NAME: &str = "abbrev.bin";
const HEADER_BYTES: usize = 24;
const TRAILER_BYTES: usize = 16;

/// Structural bounds on candidate abbreviation tokens and long-form phrases.
const MIN_ABBR_LEN: usize = 2;
const MAX_ABBR_LEN: usize = 8;
const MAX_PHRASE_WORDS: usize = 4;
const MAX_ABBREV_ENTRIES: usize = 4_096;
const MAX_PHRASES_PER_ABBR: usize = 2;
const MAX_ABBRS_PER_PHRASE: usize = 2;
/// Maximum persisted cross-field PMI `(prose_tok → ident_tok)` semantic bridge entries.
const MAX_PMI_BRIDGES: usize = 4_096;
/// Maximum identifier targets kept per prose token in the sparse PMI bridge table.
const MAX_PMI_TARGETS_PER_PROSE: usize = 2;
/// Longest token the miner counts: doc-token frequencies, prefix long forms, and PMI bridge
/// tokens are all bounded here, so every counted token fits a [`Tok`].
const MAX_TOKEN_BYTES: usize = 24;
/// Distinct bridge-eligible identifier / prose tokens taken from one definition, in token order.
const MAX_BRIDGE_IDENTS: usize = 5;
const MAX_BRIDGE_PROSE: usize = 20;

/// A `1..=MAX_TOKEN_BYTES`-byte token stored NUL-padded in a fixed-width key. Tokens are
/// alphanumeric, so they never contain NUL: packing is bijective and byte order (hence `Ord`)
/// equals `str` order. The miner counts these instead of one heap `String` per occurrence.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Tok([u8; MAX_TOKEN_BYTES]);

impl Tok {
  #[inline]
  fn pack(tok: &str) -> Option<Tok> {
    let bytes = tok.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_TOKEN_BYTES {
      return None;
    }
    let mut key = [0u8; MAX_TOKEN_BYTES];
    key[..bytes.len()].copy_from_slice(bytes);
    Some(Tok(key))
  }

  #[inline]
  fn len(&self) -> usize {
    self.0.iter().position(|&b| b == 0).unwrap_or(MAX_TOKEN_BYTES)
  }

  #[inline]
  fn as_str(&self) -> &str {
    std::str::from_utf8(&self.0[..self.len()]).unwrap_or("")
  }
}

impl Hash for Tok {
  #[inline]
  fn hash<H: Hasher>(&self, state: &mut H) {
    state.write(&self.0);
  }
}

/// Function words that may bridge inside a 3–4 word phrase (e.g. "method of X") without
/// needing to contribute an acronym letter, and are rejected as boundary words of a phrase.
fn is_stop_word(w: &str) -> bool {
  matches!(
    w,
    "a" | "an"
      | "the"
      | "of"
      | "to"
      | "in"
      | "on"
      | "at"
      | "by"
      | "for"
      | "or"
      | "and"
      | "as"
      | "is"
      | "be"
      | "if"
      | "it"
      | "its"
      | "are"
      | "was"
      | "were"
      | "from"
      | "with"
      | "into"
      | "onto"
      | "that"
      | "this"
      | "than"
      | "then"
      | "when"
      | "only"
      | "not"
      | "no"
      | "all"
      | "any"
      | "one"
      | "two"
      | "see"
      | "use"
      | "get"
      | "set"
      | "new"
      | "old"
      | "has"
      | "can"
      | "may"
      | "per"
      | "via"
      | "etc"
  )
}

/// One corpus-mined `(abbr, phrase)` entry (all lowercase tokenized forms).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbbrevEntry {
  pub abbr: String,
  pub phrase: Vec<String>,
  pub count: u32,
}

/// Check whether `abbr` is an ordered acronym/consonant-skeleton subsequence of `phrase`
/// where:
/// - `abbr[0] == phrase[0][0]`
/// - every non-stop word in `phrase` contributes ≥ 1 matched character of `abbr`
/// - boundary words of `phrase` are not stop words
/// - if a word contributes ≥ 2 characters, its first matched character is the word's initial
///   byte (preventing accidental mid-word noise matches like `"in"` inside `"string"`).
pub(crate) fn matches_phrase_skeleton(abbr: &str, phrase: &[&str]) -> bool {
  if phrase.len() < 2 || phrase.len() > MAX_PHRASE_WORDS {
    return false;
  }
  if is_stop_word(phrase[0]) || is_stop_word(phrase[phrase.len() - 1]) {
    return false;
  }
  let ab = abbr.as_bytes();
  if ab.len() < MIN_ABBR_LEN || ab.len() > MAX_ABBR_LEN || !ab.iter().all(|b| b.is_ascii_lowercase()) {
    return false;
  }
  // Every word must be alphabetic (len >= 2) and distinct from `abbr` itself.
  for &w in phrase {
    if w.len() < 2 || w == abbr || !w.bytes().all(|b| b.is_ascii_lowercase()) {
      return false;
    }
  }
  // First char of `abbr` must match initial of `phrase[0]`.
  if phrase[0].as_bytes()[0] != ab[0] {
    return false;
  }
  // Recursive DP/backtracking over tiny sizes (abbr <= 8, phrase <= 4):
  // `ai`: index in `ab`, `wi`: index in `phrase`.
  fn match_rec(ab: &[u8], ai: usize, phrase: &[&str], wi: usize) -> bool {
    if wi == phrase.len() {
      return ai == ab.len();
    }
    let word = phrase[wi].as_bytes();
    // Stop words strictly inside a 3-4 word phrase may be skipped.
    if wi > 0 && wi + 1 < phrase.len() && is_stop_word(phrase[wi]) && match_rec(ab, ai, phrase, wi + 1) {
      return true;
    }
    if ai >= ab.len() {
      return false;
    }
    // Every participating word MUST match its initial byte at `ab[ai]` (strongly suppresses
    // coincidental substring hits while accepting `skb` ← `socket buffer`, `vma` ← `virtual
    // memory area`, `bio` ← `block io`, `rb` ← `red black`, `cwnd` ← `congestion window`,
    // `hrtimer` ← `high resolution timer`, `lru` ← `least recently used`, `mro` ← `method
    // resolution order`).
    if word[0] != ab[ai] {
      return false;
    }
    // Advance `k >= 1` bytes of `ab` as an ordered subsequence inside `word`, starting at
    // `word[0] == ab[ai]`.
    let mut w_pos = 1usize;
    let mut next_ai = ai + 1;
    // Try consuming 1 byte from this word first, then more if they appear in order in `word`.
    loop {
      if match_rec(ab, next_ai, phrase, wi + 1) {
        return true;
      }
      if next_ai >= ab.len() {
        return false;
      }
      let target = ab[next_ai];
      let mut found = None;
      while w_pos < word.len() {
        if word[w_pos] == target {
          found = Some(w_pos + 1);
          break;
        }
        w_pos += 1;
      }
      match found {
        Some(pos) => {
          w_pos = pos;
          next_ai += 1;
        }
        None => return false,
      }
    }
  }
  match_rec(ab, 0, phrase, 0)
}

/// Tokens of one text packed into a reusable buffer (`vorpal_ann::tokenize` order, no
/// per-token allocation).
#[derive(Default)]
struct TokenBuf {
  text: String,
  spans: Vec<(usize, usize)>,
}

impl TokenBuf {
  fn fill(&mut self, src: &str, scratch: &mut String) {
    self.text.clear();
    self.spans.clear();
    for_each_token(src, scratch, |tok| {
      let start = self.text.len();
      self.text.push_str(tok);
      self.spans.push((start, self.text.len()));
    });
  }

  fn len(&self) -> usize {
    self.spans.len()
  }

  fn is_empty(&self) -> bool {
    self.spans.is_empty()
  }

  fn get(&self, i: usize) -> &str {
    let (start, end) = self.spans[i];
    &self.text[start..end]
  }
}

/// Schwartz-Hearst parenthetical `(ABBR)` definitions in raw English `text`: calls
/// `emit(abbr_lower, phrase_words_lower, is_all_caps)` for each `(ABBR)` whose shortest
/// 2..=4-word phrase ending right before `(` matches its skeleton.
fn extract_parenthetical_defs_into(
  text: &str,
  scratch: &mut String,
  before: &mut TokenBuf,
  mut emit: impl FnMut(&str, &[&str], bool),
) {
  let bytes = text.as_bytes();
  let mut i = 0usize;
  while i < bytes.len() {
    let Some(rel_open) = memchr::memchr(b'(', &bytes[i..]) else {
      break;
    };
    i += rel_open;
    let Some(rel_close) = memchr::memchr(b')', &bytes[i + 1..]) else {
      break;
    };
    let close = i + 1 + rel_close;
    let inner = text[i + 1..close].trim();
    if (MIN_ABBR_LEN..=MAX_ABBR_LEN).contains(&inner.len()) && inner.bytes().all(|b| b.is_ascii_alphabetic()) {
      let all_caps = inner.bytes().all(|b| b.is_ascii_uppercase());
      let mut abbr_buf = [0u8; MAX_ABBR_LEN];
      for (slot, &b) in abbr_buf.iter_mut().zip(inner.as_bytes()) {
        *slot = b.to_ascii_lowercase();
      }
      let abbr = std::str::from_utf8(&abbr_buf[..inner.len()]).unwrap_or("");
      if !is_stop_word(abbr) {
        before.fill(&text[..i], scratch);
        let mut words = [""; MAX_PHRASE_WORDS];
        for len in 2..=MAX_PHRASE_WORDS.min(before.len()) {
          let from = before.len() - len;
          for (k, slot) in words[..len].iter_mut().enumerate() {
            *slot = before.get(from + k);
          }
          if matches_phrase_skeleton(abbr, &words[..len]) {
            emit(abbr, &words[..len], all_caps);
            break;
          }
        }
      }
    }
    i = close + 1;
  }
}

/// Extract Schwartz-Hearst parenthetical `(ABBR)` definitions from raw English text `text`.
/// Returns `(abbr_lower, phrase_words_lower, is_all_caps)`.
pub(crate) fn extract_parenthetical_defs(text: &str) -> Vec<(String, Vec<String>, bool)> {
  let mut out = Vec::new();
  extract_parenthetical_defs_into(text, &mut String::new(), &mut TokenBuf::default(), |abbr, phrase, all_caps| {
    out.push((
      abbr.to_string(),
      phrase.iter().map(|w| (*w).to_string()).collect(),
      all_caps,
    ));
  });
  out
}

/// One corpus-mined cross-field PMI semantic bridge (`prose_tok → ident_tok`, weight in
/// thousandths `[250..=600]`), learned purely from the indexed codebase's own definitions
/// (docstrings/comments ↔ symbol names) and git commit history — zero hardcoded synonyms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PmiBridge {
  pub prose: String,
  pub ident: String,
  pub weight_q1000: u16,
}

/// Loaded corpus-mined abbreviation & sparse cross-field PMI dictionary for bidirectional
/// query expansion, contracted-name lookup, and zero-training semantic bridging.
#[derive(Clone, Debug, Default)]
pub struct AbbrevTable {
  stamp: u64,
  entries: Vec<AbbrevEntry>,
  /// `abbr → [(phrase, count)]` sorted by `(count desc, phrase asc)`.
  abbr_to_phrases: HashMap<String, Vec<(Vec<String>, u32)>>,
  /// `phrase → [(abbr, count)]` sorted by `(count desc, abbr asc)`.
  phrase_to_abbrs: HashMap<Vec<String>, Vec<(String, u32)>>,
  /// `prose_tok → [(ident_tok, weight_q1000)]` sorted by `(weight desc, ident asc)`.
  pmi_bridges: HashMap<String, Vec<(String, u16)>>,
}

impl AbbrevTable {
  pub fn stamp(&self) -> u64 {
    self.stamp
  }

  pub fn len(&self) -> usize {
    self.entries.len()
  }

  pub fn is_empty(&self) -> bool {
    self.entries.is_empty()
  }

  pub fn entries(&self) -> &[AbbrevEntry] {
    &self.entries
  }

  fn from_parts(stamp: u64, entries: Vec<AbbrevEntry>, bridges: Vec<PmiBridge>) -> Self {
    let mut abbr_to_phrases: HashMap<String, Vec<(Vec<String>, u32)>> = HashMap::new();
    let mut phrase_to_abbrs: HashMap<Vec<String>, Vec<(String, u32)>> = HashMap::new();
    for entry in &entries {
      abbr_to_phrases
        .entry(entry.abbr.clone())
        .or_default()
        .push((entry.phrase.clone(), entry.count));
      phrase_to_abbrs
        .entry(entry.phrase.clone())
        .or_default()
        .push((entry.abbr.clone(), entry.count));
    }
    for list in abbr_to_phrases.values_mut() {
      list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    for list in phrase_to_abbrs.values_mut() {
      list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    let mut pmi_bridges: HashMap<String, Vec<(String, u16)>> = HashMap::new();
    for b in bridges {
      pmi_bridges
        .entry(b.prose)
        .or_default()
        .push((b.ident, b.weight_q1000));
    }
    for list in pmi_bridges.values_mut() {
      list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    Self {
      stamp,
      entries,
      abbr_to_phrases,
      phrase_to_abbrs,
      pmi_bridges,
    }
  }

  /// O(1) sparse cross-field PMI semantic bridging (`< 0.005 ms`): expands content query
  /// tokens to their corpus-mined identifier counterparts (`linearization → mro`,
  /// `memoize → lru/cache`, `victim → oom`, `reclaim → kswapd`, `readers → rcu`,
  /// `together → cochange`), with multi-token corroboration boost when ≥ 2 distinct query
  /// terms independently bridge to the same identifier token. Capped at top-6 tokens.
  pub fn expand_pmi(&self, query_tokens: &[String]) -> Vec<(String, f32)> {
    if self.pmi_bridges.is_empty() || query_tokens.is_empty() {
      return Vec::new();
    }
    let existing: HashSet<&str> = query_tokens.iter().map(String::as_str).collect();
    let mut acc: HashMap<&str, (f32, u32)> = HashMap::new();
    let mut seen_q: HashSet<&str> = HashSet::new();
    for tok in query_tokens {
      if tok.len() < 4
        || is_stop_word(tok)
        || vorpal_ann::is_query_function_word(tok)
        || !seen_q.insert(tok.as_str())
      {
        continue;
      }
      if let Some(targets) = self.pmi_bridges.get(tok.as_str()) {
        for (ident, w_q1000) in targets {
          if existing.contains(ident.as_str()) || is_stop_word(ident) {
            continue;
          }
          let w = *w_q1000 as f32 / 1000.0;
          let entry = acc.entry(ident.as_str()).or_insert((0.0, 0));
          entry.0 += w;
          entry.1 += 1;
        }
      }
    }
    if acc.is_empty() {
      return Vec::new();
    }
    let mut ranked: Vec<(String, f32)> = acc
      .into_iter()
      .map(|(ident, (sum_w, hits))| {
        // Single-token bridges stay strictly subordinate (`<= 0.42 < 0.50`) so they boost
        // matching definitions without satisfying BM25F's literal-concept floor on their own;
        // multi-token corroborated bridges (`hits >= 2`) earn up to `0.62`.
        let boosted = if hits >= 2 {
          (sum_w * 1.25).min(0.62)
        } else {
          sum_w.min(0.42)
        };
        (ident.to_string(), boosted)
      })
      .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(3);
    ranked
  }

  /// Soft weighted expansion terms for BM25F:
  /// - Any contiguous 2..=4 token phrase in `query_tokens` matching a mined abbreviation
  ///   emits `(abbr, 0.80)`.
  /// - Any single token in `query_tokens` that is a mined abbreviation emits its top long-form
  ///   content words at damped weight `0.45 / n_content_words`.
  ///
  /// Never duplicates tokens already in `query_tokens`; deterministic order.
  pub fn expand_query(&self, query_tokens: &[String]) -> Vec<(String, f32)> {
    if self.entries.is_empty() || query_tokens.is_empty() {
      return Vec::new();
    }
    let existing: HashSet<&str> = query_tokens.iter().map(String::as_str).collect();
    let mut weights: HashMap<String, f32> = HashMap::new();
    let mut add = |tok: String, w: f32| {
      if !existing.contains(tok.as_str()) && !is_stop_word(&tok) {
        let entry = weights.entry(tok).or_insert(0.0);
        if w > *entry {
          *entry = w;
        }
      }
    };

    // Phrase → abbreviation contraction (highest precision: multi-word acronyms at 0.85,
    // PMI-mined single-word prefix abbreviations like `dictionary`→`dict` at 0.72).
    for start in 0..query_tokens.len() {
      let max_len = MAX_PHRASE_WORDS.min(query_tokens.len() - start);
      for len in (1..=max_len).rev() {
        let slice = &query_tokens[start..start + len];
        if let Some(abbrs) = self.phrase_to_abbrs.get(slice) {
          for (idx, (abbr, _)) in abbrs.iter().take(MAX_ABBRS_PER_PHRASE).enumerate() {
            let w = if len >= 2 {
              if idx == 0 { 0.85 } else { 0.60 }
            } else if idx == 0 {
              0.72
            } else {
              0.50
            };
            add(abbr.clone(), w);
          }
        }
      }
    }

    // Abbreviation → phrase expansion (gentle weight so literal abbr stays dominant).
    for tok in query_tokens {
      if let Some(phrases) = self.abbr_to_phrases.get(tok)
        && let Some((top_phrase, _)) = phrases.first()
      {
        let content: Vec<&String> = top_phrase.iter().filter(|w| !is_stop_word(w)).collect();
        if !content.is_empty() {
          let per_word = 0.45 / content.len() as f32;
          for w in content {
            add((*w).clone(), per_word);
          }
        }
      }
    }

    let mut out: Vec<(String, f32)> = weights.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
  }

  /// Contracted query token variants for tier-3 name lookup when literal `named` is empty:
  /// replaces any contiguous mined phrase in `query_tokens` with its top abbreviation(s)
  /// (e.g. `["socket", "buffer", "alloc"]` → `["skb", "alloc"]`,
  /// `["virtual", "memory", "area", "find"]` → `["vma", "find"]`,
  /// `["high", "resolution", "timer", "interrupt"]` → `["hrtimer", "interrupt"]`).
  pub fn contracted_query_variants(&self, query_tokens: &[String]) -> Vec<Vec<String>> {
    if self.entries.is_empty() || query_tokens.len() < 2 {
      return Vec::new();
    }
    let mut variants: Vec<Vec<String>> = Vec::new();
    let mut seen: HashSet<Vec<String>> = HashSet::new();
    for start in 0..query_tokens.len() {
      let max_len = MAX_PHRASE_WORDS.min(query_tokens.len() - start);
      for len in (2..=max_len).rev() {
        let slice = &query_tokens[start..start + len];
        if let Some(abbrs) = self.phrase_to_abbrs.get(slice) {
          for (abbr, _) in abbrs.iter().take(MAX_ABBRS_PER_PHRASE) {
            let mut contracted = Vec::with_capacity(query_tokens.len() - len + 1);
            contracted.extend(query_tokens[..start].iter().cloned());
            contracted.push(abbr.clone());
            contracted.extend(query_tokens[start + len..].iter().cloned());
            if contracted != query_tokens && seen.insert(contracted.clone()) {
              variants.push(contracted);
            }
          }
        }
      }
    }
    // Multi-word phrase contractions ONLY (`len >= 2`: e.g. `socket buffer` → `skb`,
    // `virtual memory area` → `vma`). Single-word PMI prefix abbreviations (`dictionary`→`dict`,
    // `integer`→`int`) stay strictly in `expand_query` (soft BM25F/lexical expansion) so they
    // never hijack `named` and suppress `body_channel` / PRF on queries like `integer from string`.
    variants
  }

  /// Top expansion words for an identifier token `abbr` (used to enrich distillation
  /// context features on abbreviated symbol names).
  pub fn expand_identifier_token(&self, abbr: &str) -> Option<&[String]> {
    self
      .abbr_to_phrases
      .get(abbr)
      .and_then(|list| list.first())
      .map(|(phrase, _)| phrase.as_slice())
  }

  /// Mine `abbrev.bin` deterministically from `kg` and `sketch` and atomically persist it.
  /// Output is byte-identical for any rayon thread count.
  pub fn build(
    kg: &Kg,
    dir: &Path,
    base_stamp: u64,
    sketch: Option<&SketchSidecar>,
  ) -> io::Result<AbbrevTable> {
    Self::build_inner(kg, dir, base_stamp, sketch, None)
  }

  /// Mine `abbrev.bin` using pre-mined `commit_pairs` (`cochange::commit_symbol_pairs_checked`
  /// over [`crate::embedding_root`]; empty off git) shared with learned training.
  pub(crate) fn build_with_commit_pairs(
    kg: &Kg,
    dir: &Path,
    base_stamp: u64,
    sketch: Option<&SketchSidecar>,
    commit_pairs: &[(String, String)],
  ) -> io::Result<AbbrevTable> {
    Self::build_inner(kg, dir, base_stamp, sketch, Some(commit_pairs))
  }

  fn build_inner(
    kg: &Kg,
    dir: &Path,
    base_stamp: u64,
    sketch: Option<&SketchSidecar>,
    commit_pairs: Option<&[(String, String)]>,
  ) -> io::Result<AbbrevTable> {
    vorpal_kg::phase_stamp("abbrev: mine start");
    let ranges = NodeRanges::new(kg.node_count());

    // Pass 1: identifier token document frequency vs doc-comment token document frequency.
    // Needed to distinguish true code abbreviations (`skb`, `vma`, `bio`, `rb`, `mro`, `dict`,
    // `alloc`) from ordinary English words, and to compute exact PMI lift for single-word
    // prefix abbreviations (`dict ↔ dictionary`, `alloc ↔ allocate`, `str ↔ string`).
    let stats = token_stats(kg, sketch, ranges);

    // Pass 2: mine parenthetical Schwartz-Hearst definitions (from `sketch` + project `.rst`
    // docs), parallel identifier ↔ multi-word doc-phrase alignments, AND PMI-gated single-word
    // prefix abbreviations (`dict ↔ dictionary`, `alloc ↔ allocate`, `str ↔ string`).
    let mut candidates = sketch.map_or_else(Candidates::default, |sk| mine_candidates(kg, sk, &stats, ranges));
    for (abbr, phrase, all_caps) in rst_parenthetical_defs(&crate::embedding_root(kg)) {
      if let Some(key) = Tok::pack(&abbr) {
        let entry = candidates.paren.entry((key, phrase)).or_insert((0, false));
        entry.0 = entry.0.saturating_add(1);
        entry.1 |= all_caps;
      }
    }
    let entries = select_entries(candidates, &stats);

    // Extractor 5: Sparse Cross-Field Corpus PMI Semantic Bridge (`prose_tok → ident_tok`):
    // mines high-precision bridges from the codebase's own documented definitions
    // (`sketch ↔ name/stem`) and git commit subjects (`commit_pairs`), giving `default`
    // zero-training conceptual bridging at `< 0.005 ms` query time.
    let bridges = match sketch {
      Some(sk) if stats.documented_nodes >= 8 => {
        let owned_pairs;
        let pairs = match commit_pairs {
          Some(pairs) => pairs,
          None => {
            owned_pairs = crate::repo_commit_pairs(kg).map_err(io::Error::other)?;
            &owned_pairs
          }
        };
        mine_bridges(kg, sk, stats.documented_nodes, pairs, ranges)
      }
      _ => Vec::new(),
    };

    // Persist atomically with `xxh3_128` trailer.
    let mut payload =
      Vec::with_capacity(HEADER_BYTES + entries.len() * 32 + bridges.len() * 20);
    payload.extend_from_slice(MAGIC);
    payload.extend_from_slice(&VERSION.to_le_bytes());
    payload.extend_from_slice(&base_stamp.to_le_bytes());
    payload.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(bridges.len() as u32).to_le_bytes());
    for entry in &entries {
      payload.extend_from_slice(&entry.count.to_le_bytes());
      payload.extend_from_slice(&(entry.abbr.len() as u16).to_le_bytes());
      payload.extend_from_slice(entry.abbr.as_bytes());
      payload.push(entry.phrase.len() as u8);
      for w in &entry.phrase {
        payload.extend_from_slice(&(w.len() as u16).to_le_bytes());
        payload.extend_from_slice(w.as_bytes());
      }
    }
    for b in &bridges {
      payload.extend_from_slice(&b.weight_q1000.to_le_bytes());
      payload.extend_from_slice(&(b.prose.len() as u16).to_le_bytes());
      payload.extend_from_slice(b.prose.as_bytes());
      payload.extend_from_slice(&(b.ident.len() as u16).to_le_bytes());
      payload.extend_from_slice(b.ident.as_bytes());
    }
    let checksum = xxhash_rust::xxh3::xxh3_128(&payload);
    let tmp = dir.join(format!("{FILE_NAME}.tmp"));
    let path = dir.join(FILE_NAME);
    {
      let mut out = BufWriter::new(fs::File::create(&tmp)?);
      out.write_all(&payload)?;
      out.write_all(&checksum.to_le_bytes())?;
      out.flush()?;
    }
    fs::rename(&tmp, &path)?;
    vorpal_kg::phase_stamp(&format!(
      "abbrev: mined {} abbreviations + {} PMI bridges",
      entries.len(),
      bridges.len()
    ));
    Ok(Self::from_parts(base_stamp, entries, bridges))
  }

  /// Load `abbrev.bin` if present, version/stamp-matched, and checksum-valid.
  pub fn load(dir: &Path, expected_stamp: u64) -> Option<AbbrevTable> {
    let bytes = fs::read(dir.join(FILE_NAME)).ok()?;
    if bytes.len() < HEADER_BYTES + TRAILER_BYTES {
      return None;
    }
    let body_len = bytes.len() - TRAILER_BYTES;
    let stored = u128::from_le_bytes(bytes[body_len..].try_into().ok()?);
    if xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]) != stored {
      return None;
    }
    if &bytes[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    let stamp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    if stamp != expected_stamp {
      return None;
    }
    let count = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let bridge_count = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
    if count > MAX_ABBREV_ENTRIES || bridge_count > MAX_PMI_BRIDGES {
      return None;
    }
    let mut at = HEADER_BYTES;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
      let cnt = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      let alen = u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?) as usize;
      at += 2;
      let abbr = std::str::from_utf8(bytes.get(at..at + alen)?).ok()?.to_string();
      at += alen;
      let n_words = *bytes.get(at)? as usize;
      at += 1;
      if !(1..=MAX_PHRASE_WORDS).contains(&n_words) {
        return None;
      }
      let mut phrase = Vec::with_capacity(n_words);
      for _ in 0..n_words {
        let wlen = u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?) as usize;
        at += 2;
        let word = std::str::from_utf8(bytes.get(at..at + wlen)?).ok()?.to_string();
        at += wlen;
        phrase.push(word);
      }
      entries.push(AbbrevEntry { abbr, phrase, count: cnt });
    }
    let mut bridges = Vec::with_capacity(bridge_count);
    for _ in 0..bridge_count {
      let weight_q1000 = u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?);
      at += 2;
      let plen = u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?) as usize;
      at += 2;
      let prose = std::str::from_utf8(bytes.get(at..at + plen)?).ok()?.to_string();
      at += plen;
      let ilen = u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?) as usize;
      at += 2;
      let ident = std::str::from_utf8(bytes.get(at..at + ilen)?).ok()?.to_string();
      at += ilen;
      bridges.push(PmiBridge {
        prose,
        ident,
        weight_q1000,
      });
    }
    if at != body_len {
      return None;
    }
    Some(Self::from_parts(stamp, entries, bridges))
  }
}

/// Whether `abbrev.bin` exists with current version and `expected_stamp`.
pub fn is_fresh(dir: &Path, expected_stamp: u64) -> bool {
  let Ok(bytes) = fs::read(dir.join(FILE_NAME)) else {
    return false;
  };
  bytes.len() >= HEADER_BYTES + TRAILER_BYTES
    && &bytes[0..4] == MAGIC
    && u32::from_le_bytes(bytes[4..8].try_into().unwrap()) == VERSION
    && u64::from_le_bytes(bytes[8..16].try_into().unwrap()) == expected_stamp
}

/// Contiguous node-id ranges, `4 × threads` of them (the crate's chunking convention), so
/// each fold keeps a bounded number of per-range accumulators.
#[derive(Clone, Copy)]
struct NodeRanges {
  node_count: usize,
  chunk: usize,
}

impl NodeRanges {
  fn new(node_count: usize) -> Self {
    let threads = rayon::current_num_threads().max(1);
    Self {
      node_count,
      chunk: node_count.div_ceil(threads * 4).max(1),
    }
  }

  /// Runs `step` on every node id in ascending order within each range and combines range
  /// results with `merge(earlier, later)`. Rayon's `reduce` keeps sequence order and leaves only
  /// the grouping unspecified, so an associative `merge` with `init()` as its identity yields
  /// the serial id-order result for every thread count.
  fn fold<A, S>(
    self,
    init: impl Fn() -> A + Sync + Send,
    scratch: impl Fn() -> S + Sync + Send,
    step: impl Fn(&mut A, &mut S, u64) + Sync + Send,
    merge: impl Fn(A, A) -> A + Sync + Send,
  ) -> A
  where
    A: Send,
    S: Send,
  {
    (0..self.node_count.div_ceil(self.chunk))
      .into_par_iter()
      .fold(
        || (init(), scratch()),
        |(mut acc, mut s), chunk_idx| {
          let lo = chunk_idx * self.chunk;
          let hi = (lo + self.chunk).min(self.node_count);
          for id in lo..hi {
            step(&mut acc, &mut s, id as u64);
          }
          (acc, s)
        },
      )
      .map(|(acc, _)| acc)
      .reduce(&init, &merge)
  }
}

/// Per-worker reusable buffers; nothing in here outlives one node.
#[derive(Default)]
struct Scratch {
  text: String,
  doc: TokenBuf,
  before: TokenBuf,
  toks: Vec<Tok>,
  idents: Vec<Tok>,
  prose: Vec<Tok>,
  emitted_prefixes: FastSet<(Tok, Tok)>,
  emitted_pairs: FastSet<(Tok, Vec<String>)>,
}

fn add_counts<K: Hash + Eq>(mut a: FastMap<K, u32>, mut b: FastMap<K, u32>) -> FastMap<K, u32> {
  if a.len() < b.len() {
    std::mem::swap(&mut a, &mut b);
  }
  for (k, v) in b {
    *a.entry(k).or_insert(0) += v;
  }
  a
}

/// Pass-1 document frequencies over code definitions (Files, Imports, and non-code docs
/// excluded).
#[derive(Default)]
struct TokenStats {
  /// Definitions with a doc sentence, macros excluded.
  documented_nodes: u64,
  /// Distinct `MIN_ABBR_LEN..=MAX_ABBR_LEN`-byte name tokens per definition.
  id_df: FastMap<Tok, u32>,
  /// Distinct 3..=6-byte name tokens per documented non-macro definition.
  abbr_doc_nodes: FastMap<Tok, u32>,
  /// Distinct `MIN_ABBR_LEN..=MAX_TOKEN_BYTES`-byte doc-sentence tokens per definition.
  doc_df: FastMap<Tok, u32>,
}

impl TokenStats {
  fn merge(a: Self, b: Self) -> Self {
    Self {
      documented_nodes: a.documented_nodes + b.documented_nodes,
      id_df: add_counts(a.id_df, b.id_df),
      abbr_doc_nodes: add_counts(a.abbr_doc_nodes, b.abbr_doc_nodes),
      doc_df: add_counts(a.doc_df, b.doc_df),
    }
  }
}

fn token_stats(kg: &Kg, sketch: Option<&SketchSidecar>, ranges: NodeRanges) -> TokenStats {
  ranges.fold(
    TokenStats::default,
    Scratch::default,
    |acc, s, id| {
      let Some(view) = kg.node(NodeId::new(id)) else {
        return;
      };
      if matches!(view.kind, SymbolKind::File | SymbolKind::Import) || crate::is_non_code_doc_path(view.path) {
        return;
      }
      let doc = sketch.map_or("", |sk| sk.doc_sentence(id));
      let documented_def = !doc.is_empty() && view.kind != SymbolKind::Macro;
      if documented_def {
        acc.documented_nodes += 1;
      }
      s.toks.clear();
      for_each_token(view.name, &mut s.text, |tok| {
        if (MIN_ABBR_LEN..=MAX_ABBR_LEN).contains(&tok.len())
          && let Some(key) = Tok::pack(tok)
        {
          s.toks.push(key);
        }
      });
      s.toks.sort_unstable();
      s.toks.dedup();
      for &key in &s.toks {
        *acc.id_df.entry(key).or_insert(0) += 1;
        if documented_def && (3..=6).contains(&key.len()) {
          *acc.abbr_doc_nodes.entry(key).or_insert(0) += 1;
        }
      }
      if !doc.is_empty() {
        s.toks.clear();
        for_each_token(doc, &mut s.text, |tok| {
          if tok.len() >= MIN_ABBR_LEN
            && let Some(key) = Tok::pack(tok)
          {
            s.toks.push(key);
          }
        });
        s.toks.sort_unstable();
        s.toks.dedup();
        for &key in &s.toks {
          *acc.doc_df.entry(key).or_insert(0) += 1;
        }
      }
    },
    TokenStats::merge,
  )
}

/// Pass-2 candidate counts. Phrases stay owned `String`s: they are built only on a match and
/// their words have no length bound.
#[derive(Default)]
struct Candidates {
  /// `(abbr, phrase) → (definitions, any ALL-CAPS occurrence)`.
  paren: FastMap<(Tok, Vec<String>), (u32, bool)>,
  /// `(abbr, phrase) → definitions aligning abbr with phrase`.
  align: FastMap<(Tok, Vec<String>), u32>,
  align_totals: FastMap<Tok, u32>,
  /// `(abbr, long) → definitions pairing a name token with a doc word it prefixes`.
  prefix: FastMap<(Tok, Tok), u32>,
  prefix_totals: FastMap<Tok, u32>,
}

impl Candidates {
  fn merge(a: Self, b: Self) -> Self {
    let (mut paren, other) = if a.paren.len() >= b.paren.len() {
      (a.paren, b.paren)
    } else {
      (b.paren, a.paren)
    };
    for (k, (cnt, caps)) in other {
      let entry = paren.entry(k).or_insert((0, false));
      entry.0 = entry.0.saturating_add(cnt);
      entry.1 |= caps;
    }
    Self {
      paren,
      align: add_counts(a.align, b.align),
      align_totals: add_counts(a.align_totals, b.align_totals),
      prefix: add_counts(a.prefix, b.prefix),
      prefix_totals: add_counts(a.prefix_totals, b.prefix_totals),
    }
  }
}

fn mine_candidates(kg: &Kg, sk: &SketchSidecar, stats: &TokenStats, ranges: NodeRanges) -> Candidates {
  ranges.fold(
    Candidates::default,
    Scratch::default,
    |acc, s, id| {
      let Some(view) = kg.node(NodeId::new(id)) else {
        return;
      };
      if matches!(view.kind, SymbolKind::File | SymbolKind::Import | SymbolKind::Macro)
        || crate::is_non_code_doc_path(view.path)
      {
        return;
      }
      let doc = sk.doc_sentence(id);
      if doc.is_empty() {
        return;
      }
      // Extractor 1: Schwartz-Hearst parenthetical definitions in `doc`.
      extract_parenthetical_defs_into(doc, &mut s.text, &mut s.before, |abbr, phrase, all_caps| {
        if let Some(key) = Tok::pack(abbr) {
          let phrase = phrase.iter().map(|w| (*w).to_string()).collect();
          let entry = acc.paren.entry((key, phrase)).or_insert((0, false));
          entry.0 = entry.0.saturating_add(1);
          entry.1 |= all_caps;
        }
      });

      // Extractor 2 & 3: parallel identifier ↔ doc-phrase & single-word prefix alignment.
      s.doc.fill(doc, &mut s.text);
      if s.doc.is_empty() {
        return;
      }
      // Name tokens that occur in the doc are not abbreviations of it; only short doc
      // tokens can equal a candidate.
      s.prose.clear();
      for i in 0..s.doc.len() {
        let tok = s.doc.get(i);
        if tok.len() <= MAX_ABBR_LEN
          && let Some(key) = Tok::pack(tok)
        {
          s.prose.push(key);
        }
      }
      s.prose.sort_unstable();
      s.toks.clear();
      for_each_token(view.name, &mut s.text, |tok| {
        if (MIN_ABBR_LEN..=MAX_ABBR_LEN).contains(&tok.len())
          && tok.bytes().all(|b| b.is_ascii_lowercase())
          && !is_stop_word(tok)
          && let Some(key) = Tok::pack(tok)
          && s.prose.binary_search(&key).is_err()
        {
          s.toks.push(key);
        }
      });
      if s.toks.is_empty() {
        return;
      }
      s.toks.sort_unstable();
      s.toks.dedup();
      s.emitted_pairs.clear();
      s.emitted_prefixes.clear();
      let n_doc = s.doc.len();
      for &abbr_key in &s.toks {
        let abbr = abbr_key.as_str();
        let id_c = stats.id_df.get(&abbr_key).copied().unwrap_or(0);
        let doc_c = stats.doc_df.get(&abbr_key).copied().unwrap_or(0);
        if id_c < 2 {
          continue;
        }
        // Extractor 3: single-word prefix abbreviation (`dict ↔ dictionary`, `alloc ↔ allocate`).
        if (3..=6).contains(&abbr.len()) {
          for i in 0..n_doc {
            let long = s.doc.get(i);
            if long.len() >= abbr.len() + 2
              && long.len() <= MAX_TOKEN_BYTES
              && long.starts_with(abbr)
              && long.bytes().all(|b| b.is_ascii_lowercase())
              && !is_stop_word(long)
            {
              let suffix = &long[abbr.len()..];
              let trivial_inflection = matches!(
                suffix,
                "ed" | "er" | "es" | "ly" | "al" | "ers" | "est" | "ing"
              );
              if trivial_inflection && doc_c >= id_c {
                continue;
              }
              let Some(long_key) = Tok::pack(long) else {
                continue;
              };
              if s.emitted_prefixes.insert((abbr_key, long_key)) {
                *acc.prefix.entry((abbr_key, long_key)).or_insert(0) += 1;
                *acc.prefix_totals.entry(abbr_key).or_insert(0) += 1;
              }
            }
          }
        }
        if n_doc < 2 {
          continue;
        }
        // Ordinary prose words appear heavily in doc comments relative to identifiers;
        // code abbreviations (`skb`, `vma`, `bio`, `rb`, `mro`, `cwnd`, `hrtimer`, `lru`)
        // appear predominantly in identifiers (or rarely in prose).
        if doc_c > id_c.saturating_mul(2) && abbr.len() >= 3 {
          continue;
        }
        let first = abbr.as_bytes()[0];
        let mut window = [""; MAX_PHRASE_WORDS];
        for start in 0..n_doc {
          if s.doc.get(start).as_bytes()[0] != first {
            continue;
          }
          for len in 2..=MAX_PHRASE_WORDS.min(n_doc - start) {
            for (k, slot) in window[..len].iter_mut().enumerate() {
              *slot = s.doc.get(start + k);
            }
            if matches_phrase_skeleton(abbr, &window[..len]) {
              let phrase: Vec<String> = window[..len].iter().map(|w| (*w).to_string()).collect();
              if s.emitted_pairs.insert((abbr_key, phrase.clone())) {
                *acc.align.entry((abbr_key, phrase)).or_insert(0) += 1;
                *acc.align_totals.entry(abbr_key).or_insert(0) += 1;
              }
              break;
            }
          }
        }
      }
    },
    Candidates::merge,
  )
}

/// Explicit parenthetical definitions in project `.rst` docs (`Doc/**/*.rst`,
/// `Documentation/**/*.rst`) like `Virtual Memory Area (VMA)` or `Global Interpreter Lock
/// (GIL)` — gated later on `id_df[abbr] >= 1` so only real identifier tokens enter
/// `abbrev.bin`.
fn rst_parenthetical_defs(root: &str) -> Vec<(String, Vec<String>, bool)> {
  if root.is_empty() {
    return Vec::new();
  }
  let root_path = Path::new(root);
  let mut rst_files: Vec<std::path::PathBuf> = Vec::new();
  for sub in ["Doc", "Documentation"] {
    let doc_dir = root_path.join(sub);
    if doc_dir.is_dir() {
      let mut stack = vec![doc_dir];
      while let Some(d) = stack.pop() {
        let Ok(entries) = fs::read_dir(&d) else {
          continue;
        };
        for entry in entries.flatten() {
          let p = entry.path();
          if p.is_dir() {
            stack.push(p);
          } else if p.extension().and_then(|e| e.to_str()) == Some("rst") {
            rst_files.push(p);
          }
        }
      }
    }
  }
  rst_files.sort();
  rst_files.truncate(4000);
  rst_files
    .par_iter()
    .filter_map(|p| {
      let meta = fs::metadata(p).ok()?;
      if meta.len() > 2 * 1024 * 1024 {
        return None;
      }
      let text = fs::read_to_string(p).ok()?;
      if !text.contains('(') {
        return None;
      }
      let defs = extract_parenthetical_defs(&text);
      (!defs.is_empty()).then_some(defs)
    })
    .flatten()
    .collect()
}

/// Merge & filter candidates with strict precision gates, rank, and apply fan-out caps.
fn select_entries(candidates: Candidates, stats: &TokenStats) -> Vec<AbbrevEntry> {
  let Candidates {
    paren,
    align,
    align_totals,
    prefix,
    prefix_totals,
  } = candidates;
  let mut merged: HashMap<(String, Vec<String>), u32> = HashMap::new();
  for ((abbr, phrase), (cnt, all_caps)) in paren {
    let in_code = stats.id_df.get(&abbr).copied().unwrap_or(0) >= 1;
    if cnt >= 2 || (in_code && all_caps) || (in_code && cnt >= 1 && abbr.len() >= 3) {
      // Parenthetical definitions are explicit author declarations → give 4× weight.
      *merged.entry((abbr.as_str().to_string(), phrase)).or_insert(0) += cnt.saturating_mul(4);
    }
  }
  for ((abbr, phrase), cnt) in align {
    let total = align_totals.get(&abbr).copied().unwrap_or(cnt);
    let id_c = stats.id_df.get(&abbr).copied().unwrap_or(0);
    let doc_c = stats.doc_df.get(&abbr).copied().unwrap_or(0);
    // Require ≥ 3 corroborating definitions AND dominance (≥ 20% of all alignments for
    // `abbr`) AND code-skewed frequency (`id_c >= doc_c` or strong support `>= 6`).
    let dominant = cnt.saturating_mul(5) >= total;
    let code_skewed = id_c >= doc_c || cnt >= 6;
    if cnt >= 3 && dominant && code_skewed {
      *merged.entry((abbr.as_str().to_string(), phrase)).or_insert(0) += cnt;
    }
  }
  let documented_nodes = stats.documented_nodes;
  if documented_nodes >= 8 {
    let n_docs = documented_nodes as f64;
    for ((abbr, long), cnt) in prefix {
      if cnt < 4 {
        continue;
      }
      let total = prefix_totals.get(&abbr).copied().unwrap_or(cnt);
      let dominant = cnt.saturating_mul(4) >= total;
      if !dominant {
        continue;
      }
      let abbr_n = stats.abbr_doc_nodes.get(&abbr).copied().unwrap_or(cnt).max(1) as f64;
      let long_n = stats.doc_df.get(&long).copied().unwrap_or(cnt).max(1) as f64;
      let lift = (cnt as f64 * n_docs) / (abbr_n * long_n);
      let id_c = stats.id_df.get(&abbr).copied().unwrap_or(0);
      let doc_c = stats.doc_df.get(&abbr).copied().unwrap_or(0);
      // Require high statistical lift (`>= 3.0` on large corpora, or `>= 1.5` on tiny
      // test corpora where `documented_nodes < 64` caps max possible lift) AND code-skew
      // (or overwhelming corpus support `cnt >= 10`).
      let min_lift = if documented_nodes >= 64 { 3.0 } else { 1.5 };
      if lift >= min_lift && (id_c >= doc_c || cnt >= 10) {
        *merged
          .entry((abbr.as_str().to_string(), vec![long.as_str().to_string()]))
          .or_insert(0) += cnt;
      }
    }
  }

  let mut ranked: Vec<AbbrevEntry> = merged
    .into_iter()
    .map(|((abbr, phrase), count)| AbbrevEntry { abbr, phrase, count })
    .collect();
  ranked.sort_by(|a, b| {
    b.count
      .cmp(&a.count)
      .then_with(|| a.abbr.cmp(&b.abbr))
      .then_with(|| a.phrase.cmp(&b.phrase))
  });

  // Enforce per-abbreviation and per-phrase caps to prevent fanout noise.
  let mut per_abbr: HashMap<String, usize> = HashMap::new();
  let mut per_phrase: HashMap<Vec<String>, usize> = HashMap::new();
  let mut entries: Vec<AbbrevEntry> = Vec::with_capacity(ranked.len().min(MAX_ABBREV_ENTRIES));
  for entry in ranked {
    if entries.len() >= MAX_ABBREV_ENTRIES {
      break;
    }
    let ac = per_abbr.get(&entry.abbr).copied().unwrap_or(0);
    let pc = per_phrase.get(&entry.phrase).copied().unwrap_or(0);
    if ac >= MAX_PHRASES_PER_ABBR || pc >= MAX_ABBRS_PER_PHRASE {
      continue;
    }
    per_abbr.insert(entry.abbr.clone(), ac + 1);
    per_phrase.insert(entry.phrase.clone(), pc + 1);
    entries.push(entry);
  }
  entries
}

fn is_bridge_prose(t: &str) -> bool {
  t.len() >= 4
    && t.len() <= MAX_TOKEN_BYTES
    && t.bytes().all(|b| b.is_ascii_lowercase())
    && !is_stop_word(t)
    && !vorpal_ann::is_query_function_word(t)
    && !vorpal_ann::is_prose_stopword(t)
    && !matches!(
      t,
      "return" | "returns" | "returned" | "value" | "values" | "function" | "method"
        | "struct" | "class" | "null" | "none" | "true" | "false" | "self" | "pointer"
        | "argument" | "arguments" | "param" | "parameter" | "parameters" | "note"
        | "called" | "caller" | "default" | "static" | "inline" | "const" | "void"
    )
}

fn is_bridge_ident(t: &str) -> bool {
  t.len() >= 2
    && t.len() <= MAX_TOKEN_BYTES
    && t.bytes().all(|b| b.is_ascii_lowercase())
    && !is_stop_word(t)
    && !vorpal_ann::is_query_function_word(t)
    && !matches!(
      t,
      "get" | "set" | "init" | "exit" | "test" | "tests" | "main" | "run" | "new"
        | "add" | "sub" | "from" | "into" | "with" | "impl" | "mod" | "lib" | "src"
        | "common" | "util" | "utils" | "helper" | "internal" | "default" | "type"
        | "info" | "data" | "state" | "ops" | "dev" | "drv" | "ctx" | "arg" | "val"
        | "ret" | "err" | "len" | "idx" | "max" | "min" | "num" | "cnt" | "tmp"
    )
}

/// The prose a primary, non-demoted definition contributes to PMI bridging: its doc sentence
/// when that has ≥ 10 words, else its behaviour sketch; `None` when there is none.
fn bridge_text<'s>(sk: &'s SketchSidecar, id: u64, view: &NodeView<'_>) -> Option<&'s str> {
  let is_primary = matches!(
    view.kind,
    SymbolKind::Function
      | SymbolKind::Method
      | SymbolKind::Constructor
      | SymbolKind::Struct
      | SymbolKind::Class
      | SymbolKind::Enum
      | SymbolKind::Interface
  ) || crate::is_callable_macro(view);
  if !is_primary || crate::is_demoted_code_path(view.path) {
    return None;
  }
  let doc = sk.doc_sentence(id);
  let text = if doc.split_whitespace().nth(9).is_some() {
    doc
  } else {
    sk.sketch(id)
  };
  (!text.is_empty()).then_some(text)
}

/// Bridge-eligible token document frequencies over primary definitions.
#[derive(Default)]
struct BridgeDf {
  nodes: u64,
  prose: FastMap<Tok, u32>,
  ident: FastMap<Tok, u32>,
}

impl BridgeDf {
  fn merge(a: Self, b: Self) -> Self {
    Self {
      nodes: a.nodes + b.nodes,
      prose: add_counts(a.prose, b.prose),
      ident: add_counts(a.ident, b.ident),
    }
  }
}

/// Co-occurrences of one `(prose, ident)` pair over a contiguous id range. `files` counts
/// maximal runs of contributions from the same source (a file hash, or a commit tag), which
/// is the support the bridge gate reads; `first_file` / `last_file` let adjacent ranges
/// combine exactly. Runs start against the `0` sentinel, as a fresh counter does.
#[derive(Clone, Copy, Default)]
struct CoCount {
  co: u32,
  files: u32,
  first_file: u64,
  last_file: u64,
}

impl CoCount {
  fn starting_at(file: u64) -> Self {
    Self {
      first_file: file,
      ..Self::default()
    }
  }

  fn observe(&mut self, weight: u32, source: u64) {
    self.co += weight;
    if self.last_file != source {
      self.files += 1;
      self.last_file = source;
    }
  }

  /// `self` followed by the adjacent later range `later`: `later` counted its first run
  /// against the `0` sentinel, but in sequence that run continues `self`'s last one when
  /// both share a source.
  fn then(self, later: CoCount) -> CoCount {
    let counted_alone = u32::from(later.first_file != 0);
    let counted_in_sequence = u32::from(later.first_file != self.last_file);
    CoCount {
      co: self.co + later.co,
      files: self.files + (later.files - counted_alone) + counted_in_sequence,
      first_file: self.first_file,
      last_file: later.last_file,
    }
  }
}

type CoCounts = FastMap<(Tok, Tok), CoCount>;

fn merge_co_counts(mut earlier: CoCounts, mut later: CoCounts) -> CoCounts {
  if earlier.len() >= later.len() {
    for (key, l) in later {
      match earlier.entry(key) {
        Entry::Occupied(mut slot) => {
          let e = *slot.get();
          *slot.get_mut() = e.then(l);
        }
        Entry::Vacant(slot) => {
          slot.insert(l);
        }
      }
    }
    earlier
  } else {
    for (key, e) in earlier {
      match later.entry(key) {
        Entry::Occupied(mut slot) => {
          let l = *slot.get();
          *slot.get_mut() = e.then(l);
        }
        Entry::Vacant(slot) => {
          slot.insert(e);
        }
      }
    }
    later
  }
}

fn mine_bridges(
  kg: &Kg,
  sk: &SketchSidecar,
  documented_nodes: u64,
  commit_pairs: &[(String, String)],
  ranges: NodeRanges,
) -> Vec<PmiBridge> {
  // Pass A: document frequencies of prose tokens across non-demoted primary definitions.
  // Tight DF ceilings exclude generic hubs (`file`, `os`, `sys`, `dev`, `list`, `node`).
  let max_prose_df = (documented_nodes / 20).max(48) as u32;
  let max_ident_df = (documented_nodes / 25).max(64) as u32;
  let mut df = ranges.fold(
    BridgeDf::default,
    Scratch::default,
    |acc, s, id| {
      let Some(view) = kg.node(NodeId::new(id)) else {
        return;
      };
      let Some(text) = bridge_text(sk, id, &view) else {
        return;
      };
      acc.nodes += 1;
      s.idents.clear();
      for_each_token(view.name, &mut s.text, |tok| {
        if s.idents.len() < MAX_BRIDGE_IDENTS
          && is_bridge_ident(tok)
          && let Some(key) = Tok::pack(tok)
          && !s.idents.contains(&key)
        {
          s.idents.push(key);
          *acc.ident.entry(key).or_insert(0) += 1;
        }
      });
      s.prose.clear();
      for_each_token(text, &mut s.text, |tok| {
        if s.prose.len() < MAX_BRIDGE_PROSE
          && is_bridge_prose(tok)
          && let Some(key) = Tok::pack(tok)
          && !s.idents.contains(&key)
          && !s.prose.contains(&key)
        {
          s.prose.push(key);
          *acc.prose.entry(key).or_insert(0) += 1;
        }
      });
    },
    BridgeDf::merge,
  );

  // Pass B: accumulate cross-field `(prose_tok, ident_tok)` counts for mid-frequency tokens.
  // Cross-file support stops single-file driver/parser coincidences (`charbonnel→hdsp`,
  // `memoize→save`) from consuming the PMI bridge table.
  let mut co_counts = ranges.fold(
    CoCounts::default,
    Scratch::default,
    |co, s, id| {
      let Some(view) = kg.node(NodeId::new(id)) else {
        return;
      };
      let Some(text) = bridge_text(sk, id, &view) else {
        return;
      };
      s.idents.clear();
      for_each_token(view.name, &mut s.text, |tok| {
        if s.idents.len() < MAX_BRIDGE_IDENTS
          && let Some(key) = Tok::pack(tok)
        {
          let idf_c = df.ident.get(&key).copied().unwrap_or(0);
          if idf_c >= 2 && idf_c <= max_ident_df && is_bridge_ident(tok) && !s.idents.contains(&key) {
            s.idents.push(key);
          }
        }
      });
      if s.idents.is_empty() {
        return;
      }
      s.prose.clear();
      for_each_token(text, &mut s.text, |tok| {
        if s.prose.len() < MAX_BRIDGE_PROSE
          && let Some(key) = Tok::pack(tok)
        {
          let pdf_c = df.prose.get(&key).copied().unwrap_or(0);
          if pdf_c >= 2
            && pdf_c <= max_prose_df
            && is_bridge_prose(tok)
            && !s.idents.contains(&key)
            && !s.prose.contains(&key)
          {
            s.prose.push(key);
          }
        }
      });
      let file_h = xxhash_rust::xxh3::xxh3_64(view.path.as_bytes());
      for &p in &s.prose {
        for &i in &s.idents {
          co.entry((p, i))
            .or_insert_with(|| CoCount::starting_at(file_h))
            .observe(1, file_h);
        }
      }
    },
    merge_co_counts,
  );

  // Supplement with git commit-subject ↔ modified-definition pairs, in commit order after
  // every definition.
  let mut p_nodes = df.nodes;
  for (idx, (subj, def_tok)) in commit_pairs.iter().enumerate() {
    if is_bridge_prose(subj)
      && is_bridge_ident(def_tok)
      && subj != def_tok
      && let (Some(p), Some(i)) = (Tok::pack(subj), Tok::pack(def_tok))
    {
      let p_df = df.prose.entry(p).or_insert(0);
      *p_df = p_df.saturating_add(1);
      let i_df = df.ident.entry(i).or_insert(0);
      *i_df = i_df.saturating_add(1);
      let tag = (idx as u64).wrapping_add(1) | (1u64 << 63);
      co_counts.entry((p, i)).or_default().observe(2, tag);
      p_nodes += 1;
    }
  }

  let min_co = if p_nodes >= 40_000 {
    5u32
  } else if p_nodes >= 4_000 {
    3u32
  } else {
    2u32
  };
  let min_files = if p_nodes >= 40_000 { 4u32 } else { 2u32 };
  let n_f = (p_nodes.max(16)) as f64;
  let mut scored_bridges: Vec<(f64, String, String, u16)> = Vec::new();
  for ((prose, ident), count) in co_counts {
    let (co, files) = (count.co, count.files);
    if co < min_co || files < min_files {
      continue;
    }
    let pdf = df.prose.get(&prose).copied().unwrap_or(co).max(co) as f64;
    let idf = df.ident.get(&ident).copied().unwrap_or(co).max(co) as f64;
    let co_f = co as f64;
    let p_given = (co_f / pdf).min(1.0);
    let pmi = ((co_f * n_f) / (pdf * idf)).ln();
    // High-precision cross-file corpus-association gate: strong conditional probability,
    // high PMI, and multi-file corroboration reject single-file driver/parser quirks.
    if (pmi >= 3.8 && p_given >= 0.42) || (pmi >= 4.5 && p_given >= 0.30) {
      let score = pmi * (files as f64).ln_1p() * co_f.ln_1p() * p_given.sqrt();
      let w_q1000 = ((0.24 + 0.18 * p_given).clamp(0.24, 0.42) * 1000.0).round() as u16;
      scored_bridges.push((score, prose.as_str().to_string(), ident.as_str().to_string(), w_q1000));
    }
  }
  scored_bridges.sort_by(|a, b| {
    b.0
      .total_cmp(&a.0)
      .then_with(|| a.1.cmp(&b.1))
      .then_with(|| a.2.cmp(&b.2))
  });
  let mut bridges: Vec<PmiBridge> = Vec::new();
  let mut per_prose: HashMap<String, usize> = HashMap::new();
  for (_, prose, ident, weight_q1000) in scored_bridges {
    if bridges.len() >= MAX_PMI_BRIDGES {
      break;
    }
    let c = per_prose.get(&prose).copied().unwrap_or(0);
    if c >= MAX_PMI_TARGETS_PER_PROSE {
      continue;
    }
    per_prose.insert(prose.clone(), c + 1);
    bridges.push(PmiBridge {
      prose,
      ident,
      weight_q1000,
    });
  }
  bridges
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn skeleton_matcher_recognizes_real_code_abbreviations_and_rejects_noise() {
    assert!(matches_phrase_skeleton("skb", &["socket", "buffer"]));
    assert!(matches_phrase_skeleton("vma", &["virtual", "memory", "area"]));
    assert!(matches_phrase_skeleton("bio", &["block", "io"]));
    assert!(matches_phrase_skeleton("rb", &["red", "black"]));
    assert!(matches_phrase_skeleton("hrtimer", &["high", "resolution", "timer"]));
    assert!(matches_phrase_skeleton("cwnd", &["congestion", "window"]));
    assert!(matches_phrase_skeleton("mro", &["method", "resolution", "order"]));
    assert!(matches_phrase_skeleton("lru", &["least", "recently", "used"]));
    assert!(matches_phrase_skeleton("gil", &["global", "interpreter", "lock"]));

    // Reject mismatches and stop-word boundary phrases.
    assert!(!matches_phrase_skeleton("skb", &["the", "socket"]));
    assert!(!matches_phrase_skeleton("foo", &["socket", "buffer"]));
    assert!(!matches_phrase_skeleton("in", &["string", "buffer"]));
  }

  #[test]
  fn parenthetical_extractor_finds_schwartz_hearst_pairs() {
    let defs = extract_parenthetical_defs(
      "Look up the virtual memory area (VMA) and Method Resolution Order (MRO) for socket buffer (skb).",
    );
    assert!(
      defs.iter().any(|(a, p, caps)| a == "vma" && p == &["virtual", "memory", "area"] && *caps),
      "{defs:?}"
    );
    assert!(
      defs.iter().any(|(a, p, caps)| a == "mro" && p == &["method", "resolution", "order"] && *caps),
      "{defs:?}"
    );
    assert!(
      defs.iter().any(|(a, p, _)| a == "skb" && p == &["socket", "buffer"]),
      "{defs:?}"
    );
  }

  #[test]
  fn builds_persists_expands_and_contracts_end_to_end() {
    let base = std::env::temp_dir().join(format!("vorpal-abbrev-test-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("net.rs"),
      "/// Allocate a socket buffer (skb) for incoming packets.\n\
       pub fn alloc_skb(n: usize) -> usize { n }\n\
       /// Clone an existing socket buffer.\n\
       pub fn clone_skb(n: usize) -> usize { n }\n\
       /// Free a socket buffer when refcount drops.\n\
       pub fn free_skb(n: usize) -> usize { n }\n\
       /// Find the virtual memory area covering addr.\n\
       pub fn find_vma(a: usize) -> usize { a }\n\
       /// Split a virtual memory area at boundary.\n\
       pub fn split_vma(a: usize) -> usize { a }\n\
       /// Merge adjacent virtual memory area spans.\n\
       pub fn merge_vma(a: usize) -> usize { a }\n\
       /// Insert entry into a dictionary table.\n\
       pub fn dict_insert(a: usize) -> usize { a }\n\
       /// Remove entry from a dictionary table.\n\
       pub fn dict_remove(a: usize) -> usize { a }\n\
       /// Resize a dictionary table on load.\n\
       pub fn dict_resize(a: usize) -> usize { a }\n\
       /// Clear all entries in a dictionary table.\n\
       pub fn dict_clear(a: usize) -> usize { a }\n",
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = SketchSidecar::build(&kg, &gen_dir, stamp).unwrap();
    let table = AbbrevTable::build(&kg, &gen_dir, stamp, Some(&sketch)).unwrap();
    assert!(is_fresh(&gen_dir, stamp));
    let loaded = AbbrevTable::load(&gen_dir, stamp).expect("loads cleanly");
    assert_eq!(loaded.entries(), table.entries());

    // Query contraction & soft expansion (multi-word + PMI single-word prefix).
    let q_skb: Vec<String> = vec!["socket".into(), "buffer".into(), "alloc".into()];
    let exp = loaded.expand_query(&q_skb);
    assert!(exp.iter().any(|(t, _)| t == "skb"), "expected skb expansion: {exp:?}");
    let variants = loaded.contracted_query_variants(&q_skb);
    assert!(
      variants.contains(&vec!["skb".to_string(), "alloc".to_string()]),
      "expected [skb, alloc] variant: {variants:?}"
    );
    let q_vma: Vec<String> = vec!["virtual".into(), "memory".into(), "area".into(), "find".into()];
    let vma_vars = loaded.contracted_query_variants(&q_vma);
    assert!(
      vma_vars.contains(&vec!["vma".to_string(), "find".to_string()]),
      "expected [vma, find] variant: {vma_vars:?}"
    );
    let q_dict: Vec<String> = vec!["dictionary".into(), "insert".into()];
    let dict_exp = loaded.expand_query(&q_dict);
    assert!(dict_exp.iter().any(|(t, _)| t == "dict"), "expected dict expansion: {dict_exp:?}");

    // Corrupt trailer rejects cleanly.
    let path = gen_dir.join(FILE_NAME);
    let mut raw = fs::read(&path).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0xFF;
    fs::write(&path, &raw).unwrap();
    assert!(AbbrevTable::load(&gen_dir, stamp).is_none());
    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn streaming_tokenizer_matches_vorpal_ann_tokenize_exactly() {
    for sample in [
      "",
      "alloc_skb",
      "resolveImportPath",
      "HTTPServer2Config",
      "a__b--c9 ÎмяȘİx",
      "  leading and trailing  ",
      "ONLYCAPS",
      "ΣΊΣΥΦΟΣ dès Straße",
      "foo2Bar3baz_QUX",
    ] {
      let mut got = Vec::new();
      let mut scratch = String::new();
      for_each_token(sample, &mut scratch, |t| got.push(t.to_string()));
      assert_eq!(got, vorpal_ann::tokenize(sample), "sample: {sample:?}");
    }
  }

  /// The serial v4 parenthetical extractor as of `b445135`, verbatim.
  fn serial_extract_parenthetical_defs(text: &str) -> Vec<(String, Vec<String>, bool)> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
      if bytes[i] != b'(' {
        i += 1;
        continue;
      }
      let Some(rel_close) = bytes[i + 1..].iter().position(|&b| b == b')') else {
        break;
      };
      let close = i + 1 + rel_close;
      let inner = text[i + 1..close].trim();
      // Single-token candidate inside parentheses.
      if inner.len() >= MIN_ABBR_LEN
        && inner.len() <= MAX_ABBR_LEN
        && inner.bytes().all(|b| b.is_ascii_alphabetic())
      {
        let all_caps = inner.bytes().all(|b| b.is_ascii_uppercase());
        let abbr = inner.to_ascii_lowercase();
        if !is_stop_word(&abbr) {
          let before = &text[..i];
          let words = vorpal_ann::tokenize(before);
          let max_back = words.len().min(MAX_PHRASE_WORDS + 2);
          let tail = &words[words.len() - max_back..];
          // Try shortest valid phrase ending immediately before `(` (2..=4 words).
          let mut matched = None;
          for len in 2..=MAX_PHRASE_WORDS.min(tail.len()) {
            let slice = &tail[tail.len() - len..];
            let refs: Vec<&str> = slice.iter().map(String::as_str).collect();
            if matches_phrase_skeleton(&abbr, &refs) {
              matched = Some(slice.to_vec());
              break;
            }
          }
          if let Some(phrase) = matched {
            out.push((abbr, phrase, all_caps));
          }
        }
      }
      i = close + 1;
    }
    out
  }

  /// The serial v4 miner as of `b445135`, verbatim except that it returns the file bytes and
  /// reads `commit_pairs` from its argument instead of walking git.
  fn serial_v4_oracle_bytes(
    kg: &Kg,
    base_stamp: u64,
    sketch: Option<&SketchSidecar>,
    commit_pairs: &[(String, String)],
  ) -> Vec<u8> {
    let mut id_df: HashMap<String, u32> = HashMap::new();
    let mut doc_df: HashMap<String, u32> = HashMap::new();

    // Pass 1: identifier token document frequency vs doc-comment token document frequency.
    // Needed to distinguish true code abbreviations (`skb`, `vma`, `bio`, `rb`, `mro`, `dict`,
    // `alloc`) from ordinary English words, and to compute exact PMI lift for single-word
    // prefix abbreviations (`dict ↔ dictionary`, `alloc ↔ allocate`, `str ↔ string`).
    let mut documented_nodes: u64 = 0;
    let mut abbr_doc_nodes: HashMap<String, u32> = HashMap::new();
    let mut seen_toks: HashSet<String> = HashSet::new();
    for id in 0..kg.node_count() as u64 {
      let node = NodeId::new(id);
      let Some(view) = kg.node(node) else {
        continue;
      };
      if matches!(view.kind, SymbolKind::File | SymbolKind::Import)
        || crate::is_non_code_doc_path(view.path)
      {
        continue;
      }
      let doc_str = sketch.map_or("", |sk| sk.doc_sentence(id));
      let has_doc = !doc_str.is_empty();
      if has_doc && view.kind != SymbolKind::Macro {
        documented_nodes += 1;
      }
      seen_toks.clear();
      for tok in vorpal_ann::tokenize(view.name) {
        if tok.len() >= MIN_ABBR_LEN && tok.len() <= MAX_ABBR_LEN && seen_toks.insert(tok.clone()) {
          *id_df.entry(tok.clone()).or_insert(0) += 1;
          if has_doc && view.kind != SymbolKind::Macro && tok.len() >= 3 && tok.len() <= 6 {
            *abbr_doc_nodes.entry(tok).or_insert(0) += 1;
          }
        }
      }
      if has_doc {
        seen_toks.clear();
        for tok in vorpal_ann::tokenize(doc_str) {
          if tok.len() >= MIN_ABBR_LEN && tok.len() <= 24 && seen_toks.insert(tok.clone()) {
            *doc_df.entry(tok).or_insert(0) += 1;
          }
        }
      }
    }

    // Pass 2: mine parenthetical Schwartz-Hearst definitions (from `sketch` + project `.rst`
    // docs), parallel identifier ↔ multi-word doc-phrase alignments, AND PMI-gated single-word
    // prefix abbreviations (`dict ↔ dictionary`, `alloc ↔ allocate`, `str ↔ string`).
    let mut paren_counts: HashMap<(String, Vec<String>), (u32, bool)> = HashMap::new();
    let mut align_counts: HashMap<(String, Vec<String>), u32> = HashMap::new();
    let mut abbr_align_totals: HashMap<String, u32> = HashMap::new();
    let mut prefix_counts: HashMap<(String, String), u32> = HashMap::new();
    let mut abbr_prefix_totals: HashMap<String, u32> = HashMap::new();

    // Also scan project `.rst` docs (`Doc/**/*.rst`, `Documentation/**/*.rst`) for explicit
    // Schwartz-Hearst parenthetical definitions like `Virtual Memory Area (VMA)` or
    // `Global Interpreter Lock (GIL)` — gated below on `id_df[abbr] >= 1` so only real
    // identifier tokens enter `abbrev.bin`.
    let root = crate::embedding_root(kg);
    if !root.is_empty() {
      let root_path = Path::new(&root);
      let mut rst_files: Vec<std::path::PathBuf> = Vec::new();
      for sub in ["Doc", "Documentation"] {
        let doc_dir = root_path.join(sub);
        if doc_dir.is_dir() {
          let mut stack = vec![doc_dir];
          while let Some(d) = stack.pop() {
            let Ok(entries) = fs::read_dir(&d) else {
              continue;
            };
            for entry in entries.flatten() {
              let p = entry.path();
              if p.is_dir() {
                stack.push(p);
              } else if p.extension().and_then(|e| e.to_str()) == Some("rst") {
                rst_files.push(p);
              }
            }
          }
        }
      }
      rst_files.sort();
      rst_files.truncate(4000);
      let rst_defs: Vec<Vec<(String, Vec<String>, bool)>> = rst_files
        .par_iter()
        .filter_map(|p| {
          let meta = fs::metadata(p).ok()?;
          if meta.len() > 2 * 1024 * 1024 {
            return None;
          }
          let text = fs::read_to_string(p).ok()?;
          if !text.contains('(') {
            return None;
          }
          let defs = serial_extract_parenthetical_defs(&text);
          (!defs.is_empty()).then_some(defs)
        })
        .collect();
      for defs in rst_defs {
        for (abbr, phrase, all_caps) in defs {
          let entry = paren_counts.entry((abbr, phrase)).or_insert((0, false));
          entry.0 = entry.0.saturating_add(1);
          entry.1 |= all_caps;
        }
      }
    }

    if let Some(sk) = sketch {
      let mut name_set: Vec<String> = Vec::new();
      let mut doc_set: HashSet<String> = HashSet::new();
      let mut emitted_pairs: HashSet<(String, Vec<String>)> = HashSet::new();
      let mut emitted_prefixes: HashSet<(String, String)> = HashSet::new();
      for id in 0..kg.node_count() as u64 {
        let node = NodeId::new(id);
        let Some(view) = kg.node(node) else {
          continue;
        };
        if matches!(view.kind, SymbolKind::File | SymbolKind::Import | SymbolKind::Macro)
          || crate::is_non_code_doc_path(view.path)
        {
          continue;
        }
        let doc = sk.doc_sentence(id);
        if doc.is_empty() {
          continue;
        }
        // Extractor 1: Schwartz-Hearst parenthetical definitions in `doc`.
        for (abbr, phrase, all_caps) in serial_extract_parenthetical_defs(doc) {
          let entry = paren_counts.entry((abbr, phrase)).or_insert((0, false));
          entry.0 = entry.0.saturating_add(1);
          entry.1 |= all_caps;
        }

        // Extractor 2 & 3: parallel identifier ↔ doc-phrase & single-word prefix alignment.
        let doc_toks = vorpal_ann::tokenize(doc);
        if doc_toks.is_empty() {
          continue;
        }
        doc_set.clear();
        for t in &doc_toks {
          doc_set.insert(t.clone());
        }
        name_set.clear();
        for tok in vorpal_ann::tokenize(view.name) {
          if tok.len() >= MIN_ABBR_LEN
            && tok.len() <= MAX_ABBR_LEN
            && tok.bytes().all(|b| b.is_ascii_lowercase())
            && !is_stop_word(&tok)
            && !doc_set.contains(&tok)
          {
            name_set.push(tok);
          }
        }
        if name_set.is_empty() {
          continue;
        }
        name_set.sort_unstable();
        name_set.dedup();
        emitted_pairs.clear();
        emitted_prefixes.clear();
        let doc_refs: Vec<&str> = doc_toks.iter().map(String::as_str).collect();
        for abbr in &name_set {
          let id_c = id_df.get(abbr).copied().unwrap_or(0);
          let doc_c = doc_df.get(abbr).copied().unwrap_or(0);
          if id_c < 2 {
            continue;
          }
          // Extractor 3: single-word prefix abbreviation (`dict ↔ dictionary`, `alloc ↔ allocate`).
          if abbr.len() >= 3 && abbr.len() <= 6 {
            for &long in &doc_refs {
              if long.len() >= abbr.len() + 2
                && long.len() <= 24
                && long.starts_with(abbr.as_str())
                && long.bytes().all(|b| b.is_ascii_lowercase())
                && !is_stop_word(long)
              {
                let suffix = &long[abbr.len()..];
                let trivial_inflection = matches!(
                  suffix,
                  "ed" | "er" | "es" | "ly" | "al" | "ers" | "est" | "ing"
                );
                if trivial_inflection && doc_c >= id_c {
                  continue;
                }
                let pair = (abbr.clone(), long.to_string());
                if emitted_prefixes.insert(pair.clone()) {
                  *prefix_counts.entry(pair).or_insert(0) += 1;
                  *abbr_prefix_totals.entry(abbr.clone()).or_insert(0) += 1;
                }
              }
            }
          }
          if doc_refs.len() < 2 {
            continue;
          }
          // Ordinary prose words appear heavily in doc comments relative to identifiers;
          // code abbreviations (`skb`, `vma`, `bio`, `rb`, `mro`, `cwnd`, `hrtimer`, `lru`)
          // appear predominantly in identifiers (or rarely in prose).
          if doc_c > id_c.saturating_mul(2) && abbr.len() >= 3 {
            continue;
          }
          for start in 0..doc_refs.len() {
            if doc_refs[start].as_bytes()[0] != abbr.as_bytes()[0] {
              continue;
            }
            let max_len = MAX_PHRASE_WORDS.min(doc_refs.len() - start);
            for len in 2..=max_len {
              let window = &doc_refs[start..start + len];
              if matches_phrase_skeleton(abbr, window) {
                let phrase: Vec<String> = window.iter().map(|s| (*s).to_string()).collect();
                if emitted_pairs.insert((abbr.clone(), phrase.clone())) {
                  *align_counts.entry((abbr.clone(), phrase)).or_insert(0) += 1;
                  *abbr_align_totals.entry(abbr.clone()).or_insert(0) += 1;
                }
                break;
              }
            }
          }
        }
      }
    }

    // Merge & filter candidates with strict precision gates.
    let mut merged: HashMap<(String, Vec<String>), u32> = HashMap::new();
    for ((abbr, phrase), (cnt, all_caps)) in paren_counts {
      let in_code = id_df.get(&abbr).copied().unwrap_or(0) >= 1;
      if cnt >= 2 || (in_code && all_caps) || (in_code && cnt >= 1 && abbr.len() >= 3) {
        // Parenthetical definitions are explicit author declarations → give 4× weight.
        *merged.entry((abbr, phrase)).or_insert(0) += cnt.saturating_mul(4);
      }
    }
    for ((abbr, phrase), cnt) in align_counts {
      let total = abbr_align_totals.get(&abbr).copied().unwrap_or(cnt);
      let id_c = id_df.get(&abbr).copied().unwrap_or(0);
      let doc_c = doc_df.get(&abbr).copied().unwrap_or(0);
      // Require ≥ 3 corroborating definitions AND dominance (≥ 20% of all alignments for
      // `abbr`) AND code-skewed frequency (`id_c >= doc_c` or strong support `>= 6`).
      let dominant = cnt.saturating_mul(5) >= total;
      let code_skewed = id_c >= doc_c || cnt >= 6;
      if cnt >= 3 && dominant && code_skewed {
        *merged.entry((abbr, phrase)).or_insert(0) += cnt;
      }
    }
    if documented_nodes >= 8 {
      let n_docs = documented_nodes as f64;
      for ((abbr, long), cnt) in prefix_counts {
        if cnt < 4 {
          continue;
        }
        let total = abbr_prefix_totals.get(&abbr).copied().unwrap_or(cnt);
        let dominant = cnt.saturating_mul(4) >= total;
        if !dominant {
          continue;
        }
        let abbr_n = abbr_doc_nodes.get(&abbr).copied().unwrap_or(cnt).max(1) as f64;
        let long_n = doc_df.get(&long).copied().unwrap_or(cnt).max(1) as f64;
        let lift = (cnt as f64 * n_docs) / (abbr_n * long_n);
        let id_c = id_df.get(&abbr).copied().unwrap_or(0);
        let doc_c = doc_df.get(&abbr).copied().unwrap_or(0);
        // Require high statistical lift (`>= 3.0` on large corpora, or `>= 1.5` on tiny
        // test corpora where `documented_nodes < 64` caps max possible lift) AND code-skew
        // (or overwhelming corpus support `cnt >= 10`).
        let min_lift = if documented_nodes >= 64 { 3.0 } else { 1.5 };
        if lift >= min_lift && (id_c >= doc_c || cnt >= 10) {
          *merged.entry((abbr, vec![long])).or_insert(0) += cnt;
        }
      }
    }

    let mut ranked: Vec<AbbrevEntry> = merged
      .into_iter()
      .map(|((abbr, phrase), count)| AbbrevEntry { abbr, phrase, count })
      .collect();
    ranked.sort_by(|a, b| {
      b.count
        .cmp(&a.count)
        .then_with(|| a.abbr.cmp(&b.abbr))
        .then_with(|| a.phrase.cmp(&b.phrase))
    });

    // Enforce per-abbreviation and per-phrase caps to prevent fanout noise.
    let mut per_abbr: HashMap<String, usize> = HashMap::new();
    let mut per_phrase: HashMap<Vec<String>, usize> = HashMap::new();
    let mut entries: Vec<AbbrevEntry> = Vec::with_capacity(ranked.len().min(MAX_ABBREV_ENTRIES));
    for entry in ranked {
      if entries.len() >= MAX_ABBREV_ENTRIES {
        break;
      }
      let ac = per_abbr.get(&entry.abbr).copied().unwrap_or(0);
      let pc = per_phrase.get(&entry.phrase).copied().unwrap_or(0);
      if ac >= MAX_PHRASES_PER_ABBR || pc >= MAX_ABBRS_PER_PHRASE {
        continue;
      }
      per_abbr.insert(entry.abbr.clone(), ac + 1);
      per_phrase.insert(entry.phrase.clone(), pc + 1);
      entries.push(entry);
    }

    // Extractor 5: Sparse Cross-Field Corpus PMI Semantic Bridge (`prose_tok → ident_tok`):
    // mines high-precision (PMI ≥ 2.6, P(ident|prose) ≥ 0.16) bridges from the codebase's own
    // documented definitions (`sketch ↔ name/stem`) and git commit subjects (`commit_symbol_pairs`),
    // giving `default` zero-training conceptual bridging at `< 0.005 ms` query time.
    let mut bridges: Vec<PmiBridge> = Vec::new();
    if let Some(sk) = sketch
      && documented_nodes >= 8
    {
      let mut prose_df_pmi: HashMap<String, u32> = HashMap::new();
      let mut ident_df_pmi: HashMap<String, u32> = HashMap::new();
      // `(prose, ident) → (co_count, distinct_file_count, last_file_hash)` — cross-file support
      // stops single-file driver/parser coincidences (`charbonnel→hdsp`, `memoize→save`) from
      // consuming the PMI bridge table.
      let mut co_counts: HashMap<(String, String), (u32, u32, u64)> = HashMap::new();
      let mut p_nodes: u64 = 0;

      // Pass A: document frequencies of prose tokens across non-demoted primary definitions.
      // Tight DF ceilings exclude generic hubs (`file`, `os`, `sys`, `dev`, `list`, `node`).
      let max_prose_df = (documented_nodes / 20).max(48) as u32;
      let max_ident_df = (documented_nodes / 25).max(64) as u32;
      let mut p_seen: HashSet<String> = HashSet::new();
      let mut i_seen: HashSet<String> = HashSet::new();

      let is_bridge_prose = |t: &str| -> bool {
        t.len() >= 4
          && t.len() <= 24
          && t.bytes().all(|b| b.is_ascii_lowercase())
          && !is_stop_word(t)
          && !vorpal_ann::is_query_function_word(t)
          && !vorpal_ann::is_prose_stopword(t)
          && !matches!(
            t,
            "return" | "returns" | "returned" | "value" | "values" | "function" | "method"
              | "struct" | "class" | "null" | "none" | "true" | "false" | "self" | "pointer"
              | "argument" | "arguments" | "param" | "parameter" | "parameters" | "note"
              | "called" | "caller" | "default" | "static" | "inline" | "const" | "void"
          )
      };
      let is_bridge_ident = |t: &str| -> bool {
        t.len() >= 2
          && t.len() <= 24
          && t.bytes().all(|b| b.is_ascii_lowercase())
          && !is_stop_word(t)
          && !vorpal_ann::is_query_function_word(t)
          && !matches!(
            t,
            "get" | "set" | "init" | "exit" | "test" | "tests" | "main" | "run" | "new"
              | "add" | "sub" | "from" | "into" | "with" | "impl" | "mod" | "lib" | "src"
              | "common" | "util" | "utils" | "helper" | "internal" | "default" | "type"
              | "info" | "data" | "state" | "ops" | "dev" | "drv" | "ctx" | "arg" | "val"
              | "ret" | "err" | "len" | "idx" | "max" | "min" | "num" | "cnt" | "tmp"
          )
      };

      for id in 0..kg.node_count() as u64 {
        let node = NodeId::new(id);
        let Some(view) = kg.node(node) else {
          continue;
        };
        let is_primary = matches!(
          view.kind,
          SymbolKind::Function
            | SymbolKind::Method
            | SymbolKind::Constructor
            | SymbolKind::Struct
            | SymbolKind::Class
            | SymbolKind::Enum
            | SymbolKind::Interface
        ) || crate::is_callable_macro(&view);
        if !is_primary || crate::is_demoted_code_path(view.path) {
          continue;
        }
        let doc = sk.doc_sentence(id);
        let sk_text = if doc.split_whitespace().count() >= 10 {
          doc
        } else {
          sk.sketch(id)
        };
        if sk_text.is_empty() {
          continue;
        }
        p_nodes += 1;
        i_seen.clear();
        for tok in vorpal_ann::tokenize(view.name) {
          if is_bridge_ident(&tok) && i_seen.insert(tok.clone()) {
            *ident_df_pmi.entry(tok).or_insert(0) += 1;
            if i_seen.len() >= 5 {
              break;
            }
          }
        }
        p_seen.clear();
        for tok in vorpal_ann::tokenize(sk_text) {
          if is_bridge_prose(&tok) && !i_seen.contains(&tok) && p_seen.insert(tok.clone()) {
            *prose_df_pmi.entry(tok).or_insert(0) += 1;
            if p_seen.len() >= 20 {
              break;
            }
          }
        }
      }

      // Pass B: accumulate cross-field `(prose_tok, ident_tok)` counts for mid-frequency tokens.
      let mut p_list: Vec<String> = Vec::with_capacity(20);
      let mut i_list: Vec<String> = Vec::with_capacity(6);
      for id in 0..kg.node_count() as u64 {
        let node = NodeId::new(id);
        let Some(view) = kg.node(node) else {
          continue;
        };
        let is_primary = matches!(
          view.kind,
          SymbolKind::Function
            | SymbolKind::Method
            | SymbolKind::Constructor
            | SymbolKind::Struct
            | SymbolKind::Class
            | SymbolKind::Enum
            | SymbolKind::Interface
        ) || crate::is_callable_macro(&view);
        if !is_primary || crate::is_demoted_code_path(view.path) {
          continue;
        }
        let doc = sk.doc_sentence(id);
        let sk_text = if doc.split_whitespace().count() >= 10 {
          doc
        } else {
          sk.sketch(id)
        };
        if sk_text.is_empty() {
          continue;
        }
        i_list.clear();
        i_seen.clear();
        for tok in vorpal_ann::tokenize(view.name) {
          let idf_c = ident_df_pmi.get(&tok).copied().unwrap_or(0);
          if idf_c >= 2
            && idf_c <= max_ident_df
            && is_bridge_ident(&tok)
            && i_seen.insert(tok.clone())
          {
            i_list.push(tok);
            if i_list.len() >= 5 {
              break;
            }
          }
        }
        if i_list.is_empty() {
          continue;
        }
        p_list.clear();
        p_seen.clear();
        for tok in vorpal_ann::tokenize(sk_text) {
          let pdf_c = prose_df_pmi.get(&tok).copied().unwrap_or(0);
          if pdf_c >= 2
            && pdf_c <= max_prose_df
            && is_bridge_prose(&tok)
            && !i_seen.contains(&tok)
            && p_seen.insert(tok.clone())
          {
            p_list.push(tok);
            if p_list.len() >= 20 {
              break;
            }
          }
        }
        let file_h = xxhash_rust::xxh3::xxh3_64(view.path.as_bytes());
        for p in &p_list {
          for id_tok in &i_list {
            let entry = co_counts
              .entry((p.clone(), id_tok.clone()))
              .or_insert((0, 0, 0));
            entry.0 += 1;
            if entry.2 != file_h {
              entry.1 += 1;
              entry.2 = file_h;
            }
          }
        }
      }

      // Supplement with git commit-subject ↔ modified-definition pairs (silently empty on
      // non-git trees, deterministic for a fixed HEAD).
      if !root.is_empty() {
        for (idx, (subj, def_tok)) in commit_pairs.iter().cloned().enumerate() {
          if is_bridge_prose(&subj) && is_bridge_ident(&def_tok) && subj != def_tok {
            let p_df = prose_df_pmi.entry(subj.clone()).or_insert(0);
            *p_df = p_df.saturating_add(1);
            let i_df = ident_df_pmi.entry(def_tok.clone()).or_insert(0);
            *i_df = i_df.saturating_add(1);
            let entry = co_counts.entry((subj, def_tok)).or_insert((0, 0, 0));
            entry.0 += 2;
            let tag = (idx as u64).wrapping_add(1) | (1u64 << 63);
            if entry.2 != tag {
              entry.1 += 1;
              entry.2 = tag;
            }
            p_nodes += 1;
          }
        }
      }

      let min_co = if p_nodes >= 40_000 {
        5u32
      } else if p_nodes >= 4_000 {
        3u32
      } else {
        2u32
      };
      let min_files = if p_nodes >= 40_000 { 4u32 } else { 2u32 };
      let n_f = (p_nodes.max(16)) as f64;
      let mut scored_bridges: Vec<(f64, String, String, u16)> = Vec::new();
      for ((prose, ident), (co, files, _)) in co_counts {
        if co < min_co || files < min_files {
          continue;
        }
        let pdf = prose_df_pmi.get(&prose).copied().unwrap_or(co).max(co) as f64;
        let idf = ident_df_pmi.get(&ident).copied().unwrap_or(co).max(co) as f64;
        let co_f = co as f64;
        let p_given = (co_f / pdf).min(1.0);
        let pmi = ((co_f * n_f) / (pdf * idf)).ln();
        // High-precision cross-file corpus-association gate: strong conditional probability,
        // high PMI, and multi-file corroboration reject single-file driver/parser quirks.
        if (pmi >= 3.8 && p_given >= 0.42) || (pmi >= 4.5 && p_given >= 0.30) {
          let score = pmi * (files as f64).ln_1p() * co_f.ln_1p() * p_given.sqrt();
          let w_q1000 = ((0.24 + 0.18 * p_given).clamp(0.24, 0.42) * 1000.0).round() as u16;
          scored_bridges.push((score, prose, ident, w_q1000));
        }
      }
      scored_bridges.sort_by(|a, b| {
        b.0
          .total_cmp(&a.0)
          .then_with(|| a.1.cmp(&b.1))
          .then_with(|| a.2.cmp(&b.2))
      });
      let mut per_prose: HashMap<String, usize> = HashMap::new();
      for (_, prose, ident, weight_q1000) in scored_bridges {
        if bridges.len() >= MAX_PMI_BRIDGES {
          break;
        }
        let c = per_prose.get(&prose).copied().unwrap_or(0);
        if c >= MAX_PMI_TARGETS_PER_PROSE {
          continue;
        }
        per_prose.insert(prose.clone(), c + 1);
        bridges.push(PmiBridge {
          prose,
          ident,
          weight_q1000,
        });
      }
    }

    // Persist atomically with `xxh3_128` trailer.
    let mut payload =
      Vec::with_capacity(HEADER_BYTES + entries.len() * 32 + bridges.len() * 20);
    payload.extend_from_slice(MAGIC);
    payload.extend_from_slice(&VERSION.to_le_bytes());
    payload.extend_from_slice(&base_stamp.to_le_bytes());
    payload.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(bridges.len() as u32).to_le_bytes());
    for entry in &entries {
      payload.extend_from_slice(&entry.count.to_le_bytes());
      payload.extend_from_slice(&(entry.abbr.len() as u16).to_le_bytes());
      payload.extend_from_slice(entry.abbr.as_bytes());
      payload.push(entry.phrase.len() as u8);
      for w in &entry.phrase {
        payload.extend_from_slice(&(w.len() as u16).to_le_bytes());
        payload.extend_from_slice(w.as_bytes());
      }
    }
    for b in &bridges {
      payload.extend_from_slice(&b.weight_q1000.to_le_bytes());
      payload.extend_from_slice(&(b.prose.len() as u16).to_le_bytes());
      payload.extend_from_slice(b.prose.as_bytes());
      payload.extend_from_slice(&(b.ident.len() as u16).to_le_bytes());
      payload.extend_from_slice(b.ident.as_bytes());
    }
    let checksum = xxhash_rust::xxh3::xxh3_128(&payload);
    payload.extend_from_slice(&checksum.to_le_bytes());
    payload
  }

  /// Writes a corpus exercising every extractor: multi-word alignments, `(ABBR)` definitions
  /// in docs and in `Documentation/*.rst`, single-word prefixes with long forms of 10 and
  /// exactly `MAX_TOKEN_BYTES` bytes (plus one a byte too long), and cross-file PMI bridge
  /// families with tied scores among ~130 primary documented definitions.
  fn write_parity_fixture(src: &Path) {
    let filler_doc = "Routine handles generic workload items for the module scheduler and reports status codes promptly.";
    let families: [(&str, &[(&str, &str)]); 8] = [
      ("net", &[
        ("alloc_skb", "Allocate a socket buffer (skb) for incoming packets."),
        ("clone_skb", "Clone an existing socket buffer."),
        ("free_skb", "Free a socket buffer when refcount drops."),
        ("send_skb", "Send a socket buffer over the ring."),
      ]),
      ("mm", &[
        ("find_vma", "Find the virtual memory area (VMA) covering addr."),
        ("split_vma", "Split a virtual memory area at boundary."),
        ("merge_vma", "Merge adjacent virtual memory area spans."),
      ]),
      ("tcp", &[
        ("update_cwnd", "Track congestion window updates."),
        ("reset_cwnd", "Reset congestion window on loss."),
        ("clamp_cwnd", "Clamp congestion window ceiling."),
      ]),
      ("dict", &[
        ("dict_insert", "Insert entry into a dictionary table."),
        ("dict_remove", "Remove entry from a dictionary table."),
        ("dict_resize", "Resize a dictionary table on load."),
        ("dict_clear", "Clear all entries in a dictionary table."),
      ]),
      ("interop", &[
        ("inter_probe", "Probe interoperabilityhandlers and interoperabilityhandlerss quickly."),
        ("inter_bind", "Bind interoperabilityhandlers and interoperabilityhandlerss eagerly."),
        ("inter_scan", "Scan interoperabilityhandlers and interoperabilityhandlerss lazily."),
        ("inter_link", "Link interoperabilityhandlers and interoperabilityhandlerss safely."),
      ]),
      ("reap_a", &[(
        "reap_zombie_first",
        "Harvest orphaned children so the parent table never fills with lingering corpses.",
      )]),
      ("reap_b", &[(
        "reap_zombie_second",
        "Harvest orphaned descendants once the parent table notices lingering corpses again.",
      )]),
      ("throttle", &[
        (
          "throttle_burst_first",
          "Damp congested backpressure whenever upstream queues overflow their configured burst budgets.",
        ),
        (
          "stash_ledger_first",
          "Archive bookkeeping rows into the cold archival tier after quarterly reconciliation completes.",
        ),
      ]),
    ];
    for (file, fns) in families {
      let mut body = String::new();
      for (name, doc) in fns {
        body.push_str(&format!("/// {doc}\npub fn {name}(n: usize) -> usize {{ n }}\n"));
      }
      fs::write(src.join(format!("{file}.rs")), body).unwrap();
    }
    fs::write(
      src.join("backlog.rs"),
      "/// Damp congested backpressure whenever downstream consumers stall behind slow burst windows.\n\
       pub fn throttle_burst_second(n: usize) -> usize { n }\n\
       /// Archive bookkeeping rows into archival storage whenever the ledger rotation closes.\n\
       pub fn stash_ledger_second(n: usize) -> usize { n }\n",
    )
    .unwrap();
    for f in 0..11 {
      let mut body = String::new();
      for j in 0..11 {
        body.push_str(&format!("/// {filler_doc}\npub fn filler_{f}_{j}(n: usize) -> usize {{ n }}\n"));
      }
      fs::write(src.join(format!("filler{f}.rs")), body).unwrap();
    }
    fs::create_dir_all(src.join("Documentation")).unwrap();
    fs::write(
      src.join("Documentation").join("glossary.rst"),
      "Each Virtual Memory Area (VMA) and each Read Copy Update (RCU) grace period, plus every\n\
       Socket Buffer (SKB) and Congestion Window (cwnd), is described below (see notes).\n",
    )
    .unwrap();
  }

  #[test]
  fn build_is_byte_identical_to_serial_v4_oracle_across_thread_counts() {
    let base = std::env::temp_dir().join(format!("vorpal-abbrev-parity-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    write_parity_fixture(&src);
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = SketchSidecar::build(&kg, &gen_dir, stamp).unwrap();
    // Repeats, a 24-byte prose token, gate failures (short, self-pair, 25-byte prose), and
    // pairs that also co-occur in definitions.
    let commit_pairs: Vec<(String, String)> = [
      ("orphaned", "reap"),
      ("harvest", "zombie"),
      ("orphaned", "reap"),
      ("congested", "throttle"),
      ("a", "b"),
      ("ledger", "ledger"),
      ("interoperabilityhandlers", "stash"),
      ("interoperabilityhandlerss", "stash"),
      ("bookkeeping", "ledger"),
      ("bookkeeping", "ledger"),
    ]
    .iter()
    .map(|(p, i)| ((*p).to_string(), (*i).to_string()))
    .collect();

    for pairs in [&[][..], commit_pairs.as_slice()] {
      let oracle = serial_v4_oracle_bytes(&kg, stamp, Some(&sketch), pairs);
      for threads in [1, 2, 3, 8] {
        let dir = base.join(format!("t{threads}-{}", pairs.len()));
        fs::create_dir_all(&dir).unwrap();
        let table = rayon::ThreadPoolBuilder::new()
          .num_threads(threads)
          .build()
          .unwrap()
          .install(|| {
            AbbrevTable::build_with_commit_pairs(&kg, &dir, stamp, Some(&sketch), pairs).unwrap()
          });
        let bytes = fs::read(dir.join(FILE_NAME)).unwrap();
        assert!(bytes == oracle, "abbrev.bin differs from the serial v4 oracle at {threads} threads");
        let loaded = AbbrevTable::load(&dir, stamp).expect("loads cleanly");
        assert_eq!(loaded.entries(), table.entries());
      }
    }

    // The fixture must exercise every extractor, or byte equality proves little.
    assert!(
      serial_v4_oracle_bytes(&kg, stamp, Some(&sketch), &[])
        != serial_v4_oracle_bytes(&kg, stamp, Some(&sketch), &commit_pairs),
      "commit pairs must change the mined bridges"
    );
    let table = AbbrevTable::build_with_commit_pairs(&kg, &base, stamp, Some(&sketch), &[]).unwrap();
    let entries = table.entries();
    assert!(entries.iter().any(|e| e.abbr == "skb" && e.phrase == ["socket", "buffer"]), "{entries:?}");
    assert!(entries.iter().any(|e| e.abbr == "dict" && e.phrase == ["dictionary"]), "{entries:?}");
    assert!(
      entries.iter().any(|e| e.abbr == "inter" && e.phrase == ["interoperabilityhandlers"]),
      "{entries:?}"
    );
    assert!(!entries.iter().any(|e| e.phrase == ["interoperabilityhandlerss"]), "{entries:?}");
    let bridges = &table.pmi_bridges;
    assert!(
      bridges.get("orphaned").is_some_and(|t| t.iter().any(|(i, _)| i == "reap")),
      "{bridges:?}"
    );
    let _ = fs::remove_dir_all(&base);
  }

  /// `CoCount::then` reproduces the serial run counter for any split of a contribution
  /// sequence into adjacent ranges and any grouping of their combination.
  #[test]
  fn co_count_ranges_combine_to_the_serial_run_count() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |bound: u64| {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state % bound
    };
    for _ in 0..2_000 {
      let len = 1 + next(24) as usize;
      // Sources drawn from {0, 1, 2, 3}: `0` is the fresh-counter sentinel itself.
      let seq: Vec<(u32, u64)> = (0..len).map(|_| (1 + next(2) as u32, next(4))).collect();
      let mut serial = CoCount::default();
      for &(w, src) in &seq {
        serial.observe(w, src);
      }
      let mut cuts: Vec<usize> = (0..next(5)).map(|_| next(len as u64) as usize).collect();
      cuts.extend([0, len]);
      cuts.sort_unstable();
      cuts.dedup();
      let ranges: Vec<CoCount> = cuts
        .windows(2)
        .map(|w| {
          let mut c = CoCount::starting_at(seq[w[0]].1);
          for &(weight, src) in &seq[w[0]..w[1]] {
            c.observe(weight, src);
          }
          c
        })
        .collect();
      let left = ranges.iter().copied().reduce(CoCount::then).unwrap();
      let right = ranges.iter().copied().rev().reduce(|later, earlier| earlier.then(later)).unwrap();
      for got in [left, right] {
        assert_eq!((got.co, got.files, got.last_file), (serial.co, serial.files, serial.last_file), "{seq:?} cut at {cuts:?}");
      }
    }
  }
}
