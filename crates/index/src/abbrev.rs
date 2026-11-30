//! Unsupervised corpus-specific acronym & abbreviation mining (`abbrev.bin`, Wave B1):
//! bridges the identifier-vs-English vocabulary gap (`skb ↔ socket buffer`,
//! `vma ↔ virtual memory area`, `bio ↔ block io`, `rb ↔ red black`, `mro ↔ method
//! resolution order`, `hrtimer ↔ high resolution timer`, `cwnd ↔ congestion window`)
//! with **zero hardcoded dictionaries** — 100% mined deterministically from the indexed
//! codebase itself.
//!
//! Two complementary corpus extractors run in <1 s even at Linux 8.9M scale:
//! 1. **Schwartz-Hearst parenthetical definitions** (PSB 2003): scans doc comments and
//!    file headers for `long form (ABBR)` pairs where `ABBR` is an actual identifier token
//!    in the codebase (or ALL-CAPS acronym) and matches the preceding phrase backward.
//! 2. **Parallel identifier ↔ doc-phrase subsequence alignment**: across definitions with
//!    doc summaries, detects short identifier tokens (`2..=8` ASCII letters, absent from
//!    the doc) that repeatedly align with a contiguous 2–4 word doc phrase whose initials /
//!    consonant skeleton contains the token in order (each content word contributing ≥ 1
//!    letter), gated by strict corpus support and dominance filters.
//!
//! Layout (`abbrev.bin`, little-endian, deterministic, atomic tmp+rename, `xxh3_128` trailer):
//!   `[VABR][version u32 = 1][stamp u64][entry_count u32][pad u32]`
//!   `entry_count × { count u32, abbr_len u16, abbr bytes, phrase_words u8, (w_len u16, w bytes)... }`
//!   `[xxh3_128 trailer: 16 bytes]`

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use vorpal_kg::{Kg, NodeId, SymbolKind};

use crate::sketch::{FastBuildHasher, FastMap, SketchSidecar, for_each_token};

/// Bijectively pack a `MIN_ABBR_LEN..=MAX_ABBR_LEN` (2..=8 byte) alphanumeric token into a
/// zero-padded `u64` (alphanumeric UTF-8 tokens never contain NUL bytes).
#[inline]
fn pack_short_token(tok: &str) -> Option<u64> {
  let b = tok.as_bytes();
  if b.len() < MIN_ABBR_LEN || b.len() > MAX_ABBR_LEN {
    return None;
  }
  let mut buf = [0u8; 8];
  buf[..b.len()].copy_from_slice(b);
  Some(u64::from_le_bytes(buf))
}

#[inline]
fn unpack_short_token(key: u64, buf: &mut [u8; 8]) -> &str {
  *buf = key.to_le_bytes();
  let len = buf.iter().position(|&b| b == 0).unwrap_or(8);
  std::str::from_utf8(&buf[..len]).unwrap_or("")
}

const MAGIC: &[u8; 4] = b"VABR";
pub(crate) const VERSION: u32 = 1;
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

fn extract_parenthetical_defs_into(
  text: &str,
  tok_scratch: &mut String,
  before_buf: &mut String,
  before_spans: &mut Vec<(usize, usize)>,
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
    if inner.len() >= MIN_ABBR_LEN
      && inner.len() <= MAX_ABBR_LEN
      && inner.bytes().all(|b| b.is_ascii_alphabetic())
    {
      let all_caps = inner.bytes().all(|b| b.is_ascii_uppercase());
      let mut abbr_buf = [0u8; MAX_ABBR_LEN];
      for (slot, &b) in abbr_buf.iter_mut().zip(inner.as_bytes()) {
        *slot = b.to_ascii_lowercase();
      }
      let abbr = std::str::from_utf8(&abbr_buf[..inner.len()]).unwrap_or("");
      if !is_stop_word(abbr) {
        let before = &text[..i];
        before_buf.clear();
        before_spans.clear();
        for_each_token(before, tok_scratch, |tok| {
          let s = before_buf.len();
          before_buf.push_str(tok);
          before_spans.push((s, before_buf.len()));
        });
        let max_back = before_spans.len().min(MAX_PHRASE_WORDS + 2);
        let tail = &before_spans[before_spans.len() - max_back..];
        let mut refs = [""; MAX_PHRASE_WORDS];
        for len in 2..=MAX_PHRASE_WORDS.min(tail.len()) {
          let slice = &tail[tail.len() - len..];
          for (slot, &(s, e)) in refs.iter_mut().zip(slice.iter()) {
            *slot = &before_buf[s..e];
          }
          if matches_phrase_skeleton(abbr, &refs[..len]) {
            emit(abbr, &refs[..len], all_caps);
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
#[cfg(test)]
pub(crate) fn extract_parenthetical_defs(text: &str) -> Vec<(String, Vec<String>, bool)> {
  let mut out = Vec::new();
  let mut tok_scratch = String::new();
  let mut before_buf = String::new();
  let mut before_spans = Vec::new();
  extract_parenthetical_defs_into(
    text,
    &mut tok_scratch,
    &mut before_buf,
    &mut before_spans,
    |abbr, phrase, all_caps| {
      out.push((
        abbr.to_string(),
        phrase.iter().map(|w| (*w).to_string()).collect(),
        all_caps,
      ));
    },
  );
  out
}

/// Loaded corpus-mined abbreviation dictionary for bidirectional query expansion and
/// contracted-name lookup.
#[derive(Clone, Debug, Default)]
pub struct AbbrevTable {
  stamp: u64,
  entries: Vec<AbbrevEntry>,
  /// `abbr → [(phrase, count)]` sorted by `(count desc, phrase asc)`.
  abbr_to_phrases: HashMap<String, Vec<(Vec<String>, u32)>>,
  /// `phrase → [(abbr, count)]` sorted by `(count desc, abbr asc)`.
  phrase_to_abbrs: HashMap<Vec<String>, Vec<(String, u32)>>,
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

  fn from_entries(stamp: u64, entries: Vec<AbbrevEntry>) -> Self {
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
    Self {
      stamp,
      entries,
      abbr_to_phrases,
      phrase_to_abbrs,
    }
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

    // Phrase → abbreviation contraction (highest precision!).
    for start in 0..query_tokens.len() {
      let max_len = MAX_PHRASE_WORDS.min(query_tokens.len() - start);
      for len in (2..=max_len).rev() {
        let slice = &query_tokens[start..start + len];
        if let Some(abbrs) = self.phrase_to_abbrs.get(slice) {
          for (idx, (abbr, _)) in abbrs.iter().take(MAX_ABBRS_PER_PHRASE).enumerate() {
            let w = if idx == 0 { 0.80 } else { 0.55 };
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
  pub fn build(
    kg: &Kg,
    dir: &Path,
    base_stamp: u64,
    sketch: Option<&SketchSidecar>,
  ) -> io::Result<AbbrevTable> {
    vorpal_kg::phase_stamp("abbrev: mine start");
    let node_count = kg.node_count();
    let nthreads = rayon::current_num_threads().max(1);
    let chunk_size = node_count.div_ceil(nthreads * 4).max(1);
    let chunk_count = node_count.div_ceil(chunk_size);
    let kind_lookup = kg.kind_tag_lookup();
    let file_tag = SymbolKind::File.tag();
    let import_tag = SymbolKind::Import.tag();
    let macro_tag = SymbolKind::Macro.tag();

    // Pass 1: identifier token document frequency vs doc-comment token document frequency.
    let (id_df, doc_df): (FastMap<u64, u32>, FastMap<u64, u32>) = (0..chunk_count)
      .into_par_iter()
      .fold(
        || {
          (
            FastMap::<u64, u32>::default(),
            FastMap::<u64, u32>::default(),
            String::with_capacity(64),
            Vec::<u64>::with_capacity(32),
          )
        },
        |(mut local_id_df, mut local_doc_df, mut scratch, mut seen), chunk_idx| {
          let lo = chunk_idx * chunk_size;
          let hi = (lo + chunk_size).min(node_count);
          for id in lo as u64..hi as u64 {
            let node = NodeId::new(id);
            let skip = match &kind_lookup {
              Some(kl) => match kl.get(id) {
                Some(tag) => tag == file_tag || tag == import_tag,
                None => true,
              },
              None => match kg.node_kind(node) {
                Some(kind) => matches!(kind, SymbolKind::File | SymbolKind::Import),
                None => true,
              },
            };
            if skip {
              continue;
            }
            let Some(name) = kg.node_name(node) else {
              continue;
            };
            seen.clear();
            for_each_token(name, &mut scratch, |tok| {
              if let Some(key) = pack_short_token(tok)
                && !seen.contains(&key)
              {
                seen.push(key);
                *local_id_df.entry(key).or_insert(0) += 1;
              }
            });
            if let Some(sk) = sketch {
              let doc = sk.doc_sentence(id);
              if !doc.is_empty() {
                seen.clear();
                for_each_token(doc, &mut scratch, |tok| {
                  if let Some(key) = pack_short_token(tok) {
                    seen.push(key);
                  }
                });
                if !seen.is_empty() {
                  seen.sort_unstable();
                  seen.dedup();
                  for &key in &seen {
                    *local_doc_df.entry(key).or_insert(0) += 1;
                  }
                }
              }
            }
          }
          (local_id_df, local_doc_df, scratch, seen)
        },
      )
      .map(|(a, b, _, _)| (a, b))
      .reduce(
        || (FastMap::default(), FastMap::default()),
        |(mut a_id, mut a_doc), (mut b_id, mut b_doc)| {
          if a_id.len() < b_id.len() {
            std::mem::swap(&mut a_id, &mut b_id);
          }
          for (k, v) in b_id {
            *a_id.entry(k).or_insert(0) += v;
          }
          if a_doc.len() < b_doc.len() {
            std::mem::swap(&mut a_doc, &mut b_doc);
          }
          for (k, v) in b_doc {
            *a_doc.entry(k).or_insert(0) += v;
          }
          (a_id, a_doc)
        },
      );

    // Pass 2: mine parenthetical Schwartz-Hearst definitions + parallel identifier ↔ doc
    // phrase subsequence alignments.
    type ParenMap = FastMap<(u64, Vec<String>), (u32, bool)>;
    type AlignMap = FastMap<(u64, Vec<String>), u32>;
    type TotalsMap = FastMap<u64, u32>;

    let (paren_counts, align_counts, abbr_align_totals): (ParenMap, AlignMap, TotalsMap) =
      if let Some(sk) = sketch {
        (0..chunk_count)
          .into_par_iter()
          .fold(
            || {
              (
                ParenMap::default(),
                AlignMap::default(),
                TotalsMap::default(),
                String::with_capacity(64),
                String::with_capacity(256),
                Vec::<(usize, usize)>::with_capacity(64),
                String::with_capacity(512),
                Vec::<(usize, usize)>::with_capacity(64),
                Vec::<u64>::with_capacity(64),
                Vec::<u64>::with_capacity(16),
                HashSet::<(u64, Vec<String>), FastBuildHasher>::default(),
              )
            },
            |(
              mut paren,
              mut align,
              mut totals,
              mut tok_scratch,
              mut before_buf,
              mut before_spans,
              mut doc_buf,
              mut doc_spans,
              mut doc_short,
              mut name_set,
              mut emitted_pairs,
            ),
             chunk_idx| {
              let lo = chunk_idx * chunk_size;
              let hi = (lo + chunk_size).min(node_count);
              let mut abbr_buf = [0u8; MAX_ABBR_LEN];
              for id in lo as u64..hi as u64 {
                let doc = sk.doc_sentence(id);
                if doc.is_empty() {
                  continue;
                }
                let node = NodeId::new(id);
                let skip = match &kind_lookup {
                  Some(kl) => match kl.get(id) {
                    Some(tag) => tag == file_tag || tag == import_tag || tag == macro_tag,
                    None => true,
                  },
                  None => match kg.node_kind(node) {
                    Some(kind) => {
                      matches!(kind, SymbolKind::File | SymbolKind::Import | SymbolKind::Macro)
                    }
                    None => true,
                  },
                };
                if skip {
                  continue;
                }
                let Some(name) = kg.node_name(node) else {
                  continue;
                };

                // Extractor 1: Schwartz-Hearst parenthetical definitions in `doc`.
                if memchr::memchr(b'(', doc.as_bytes()).is_some() {
                  extract_parenthetical_defs_into(
                    doc,
                    &mut tok_scratch,
                    &mut before_buf,
                    &mut before_spans,
                    |abbr, phrase, all_caps| {
                      if let Some(abbr_key) = pack_short_token(abbr) {
                        let phrase_owned: Vec<String> =
                          phrase.iter().map(|w| (*w).to_string()).collect();
                        let entry = paren.entry((abbr_key, phrase_owned)).or_insert((0, false));
                        entry.0 = entry.0.saturating_add(1);
                        entry.1 |= all_caps;
                      }
                    },
                  );
                }

                // Extractor 2: filter candidate identifier tokens before tokenizing `doc`.
                name_set.clear();
                for_each_token(name, &mut tok_scratch, |tok| {
                  if let Some(key) = pack_short_token(tok)
                    && tok.bytes().all(|b| b.is_ascii_lowercase())
                    && !is_stop_word(tok)
                  {
                    let id_c = id_df.get(&key).copied().unwrap_or(0);
                    if id_c >= 2 {
                      let doc_c = doc_df.get(&key).copied().unwrap_or(0);
                      if !(doc_c > id_c.saturating_mul(2) && tok.len() >= 3) {
                        name_set.push(key);
                      }
                    }
                  }
                });
                if name_set.is_empty() {
                  continue;
                }

                doc_buf.clear();
                doc_spans.clear();
                doc_short.clear();
                for_each_token(doc, &mut tok_scratch, |tok| {
                  let s = doc_buf.len();
                  doc_buf.push_str(tok);
                  doc_spans.push((s, doc_buf.len()));
                  if let Some(key) = pack_short_token(tok) {
                    doc_short.push(key);
                  }
                });
                if doc_spans.len() < 2 {
                  continue;
                }
                doc_short.sort_unstable();
                name_set.retain(|k| doc_short.binary_search(k).is_err());
                if name_set.is_empty() {
                  continue;
                }
                name_set.sort_unstable();
                name_set.dedup();
                emitted_pairs.clear();
                for &abbr_key in &name_set {
                  let abbr = unpack_short_token(abbr_key, &mut abbr_buf);
                  let first_byte = abbr.as_bytes()[0];
                  for start in 0..doc_spans.len() {
                    if doc_buf.as_bytes()[doc_spans[start].0] != first_byte {
                      continue;
                    }
                    let max_len = MAX_PHRASE_WORDS.min(doc_spans.len() - start);
                    let mut window = [""; MAX_PHRASE_WORDS];
                    for len in 2..=max_len {
                      for (slot, &(s, e)) in
                        window.iter_mut().zip(doc_spans[start..start + len].iter())
                      {
                        *slot = &doc_buf[s..e];
                      }
                      if matches_phrase_skeleton(abbr, &window[..len]) {
                        let phrase: Vec<String> =
                          window[..len].iter().map(|s| (*s).to_string()).collect();
                        if emitted_pairs.insert((abbr_key, phrase.clone())) {
                          *align.entry((abbr_key, phrase)).or_insert(0) += 1;
                          *totals.entry(abbr_key).or_insert(0) += 1;
                        }
                        break;
                      }
                    }
                  }
                }
              }
              (
                paren,
                align,
                totals,
                tok_scratch,
                before_buf,
                before_spans,
                doc_buf,
                doc_spans,
                doc_short,
                name_set,
                emitted_pairs,
              )
            },
          )
          .map(|(p, a, t, _, _, _, _, _, _, _, _)| (p, a, t))
          .reduce(
            || (ParenMap::default(), AlignMap::default(), TotalsMap::default()),
            |(mut ap, mut aa, mut at), (bp, ba, bt)| {
              for (k, (cnt, caps)) in bp {
                let e = ap.entry(k).or_insert((0, false));
                e.0 = e.0.saturating_add(cnt);
                e.1 |= caps;
              }
              for (k, cnt) in ba {
                *aa.entry(k).or_insert(0) += cnt;
              }
              for (k, cnt) in bt {
                *at.entry(k).or_insert(0) += cnt;
              }
              (ap, aa, at)
            },
          )
      } else {
        (ParenMap::default(), AlignMap::default(), TotalsMap::default())
      };

    // Merge & filter candidates with strict precision gates.
    let mut merged: FastMap<(u64, Vec<String>), u32> = FastMap::default();
    let mut abbr_buf = [0u8; MAX_ABBR_LEN];
    for ((abbr_key, phrase), (cnt, all_caps)) in paren_counts {
      let in_code = id_df.get(&abbr_key).copied().unwrap_or(0) >= 1;
      let abbr_len = unpack_short_token(abbr_key, &mut abbr_buf).len();
      if cnt >= 2 || (in_code && all_caps) || (in_code && cnt >= 1 && abbr_len >= 3) {
        *merged.entry((abbr_key, phrase)).or_insert(0) += cnt.saturating_mul(4);
      }
    }
    for ((abbr_key, phrase), cnt) in align_counts {
      let total = abbr_align_totals.get(&abbr_key).copied().unwrap_or(cnt);
      let id_c = id_df.get(&abbr_key).copied().unwrap_or(0);
      let doc_c = doc_df.get(&abbr_key).copied().unwrap_or(0);
      let dominant = cnt.saturating_mul(5) >= total;
      let code_skewed = id_c >= doc_c || cnt >= 6;
      if cnt >= 3 && dominant && code_skewed {
        *merged.entry((abbr_key, phrase)).or_insert(0) += cnt;
      }
    }

    let mut ranked: Vec<AbbrevEntry> = merged
      .into_iter()
      .map(|((abbr_key, phrase), count)| {
        let abbr = unpack_short_token(abbr_key, &mut abbr_buf).to_string();
        AbbrevEntry { abbr, phrase, count }
      })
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

    // Persist atomically with `xxh3_128` trailer.
    let mut payload = Vec::with_capacity(HEADER_BYTES + entries.len() * 32);
    payload.extend_from_slice(MAGIC);
    payload.extend_from_slice(&VERSION.to_le_bytes());
    payload.extend_from_slice(&base_stamp.to_le_bytes());
    payload.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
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
      "abbrev: mined {} corpus abbreviations",
      entries.len()
    ));
    Ok(Self::from_entries(base_stamp, entries))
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
    if count > MAX_ABBREV_ENTRIES {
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
      if !(2..=MAX_PHRASE_WORDS).contains(&n_words) {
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
    if at != body_len {
      return None;
    }
    Some(Self::from_entries(stamp, entries))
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
       pub fn merge_vma(a: usize) -> usize { a }\n",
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

    // Query contraction & soft expansion.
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

  #[test]
  fn build_is_byte_identical_across_thread_counts_and_matches_serial_oracle() {
    let base = std::env::temp_dir().join(format!("vorpal-abbrev-parity-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let out_single = base.join("single");
    let out_multi = base.join("multi");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&out_single).unwrap();
    fs::create_dir_all(&out_multi).unwrap();
    fs::write(
      src.join("net.rs"),
      "/// Allocate a socket buffer (skb) for incoming packets.\n\
       pub fn alloc_skb(n: usize) -> usize { n }\n\
       /// Clone an existing socket buffer.\n\
       pub fn clone_skb(n: usize) -> usize { n }\n\
       /// Free a socket buffer when refcount drops.\n\
       pub fn free_skb(n: usize) -> usize { n }\n\
       /// Send a socket buffer over the ring.\n\
       pub fn send_skb(n: usize) -> usize { n }\n",
    )
    .unwrap();
    fs::write(
      src.join("mm.rs"),
      "/// Find the virtual memory area (VMA) covering addr.\n\
       pub fn find_vma(a: usize) -> usize { a }\n\
       /// Split a virtual memory area at boundary.\n\
       pub fn split_vma(a: usize) -> usize { a }\n\
       /// Merge adjacent virtual memory area spans.\n\
       pub fn merge_vma(a: usize) -> usize { a }\n\
       /// Track congestion window updates.\n\
       pub fn update_cwnd(a: usize) -> usize { a }\n\
       /// Reset congestion window on loss.\n\
       pub fn reset_cwnd(a: usize) -> usize { a }\n\
       /// Clamp congestion window ceiling.\n\
       pub fn clamp_cwnd(a: usize) -> usize { a }\n\
       /// Ordinary add helper that adds two numbers.\n\
       pub fn add_num(a: usize) -> usize { a }\n",
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = SketchSidecar::build(&kg, &gen_dir, stamp).unwrap();

    let single_table = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| AbbrevTable::build(&kg, &out_single, stamp, Some(&sketch)).unwrap());
    let multi_table = AbbrevTable::build(&kg, &out_multi, stamp, Some(&sketch)).unwrap();

    let single_bytes = fs::read(out_single.join(FILE_NAME)).unwrap();
    let multi_bytes = fs::read(out_multi.join(FILE_NAME)).unwrap();
    assert_eq!(single_bytes, multi_bytes, "abbrev.bin must be byte-identical across thread counts");
    assert_eq!(single_table.entries(), multi_table.entries());

    // Independent serial oracle using vorpal_ann::tokenize directly.
    let mut id_df: HashMap<String, u32> = HashMap::new();
    let mut doc_df: HashMap<String, u32> = HashMap::new();
    for id in 0..kg.node_count() as u64 {
      let Some(view) = kg.node(NodeId::new(id)) else { continue };
      if matches!(view.kind, SymbolKind::File | SymbolKind::Import) {
        continue;
      }
      let mut seen: HashSet<String> = HashSet::new();
      for tok in vorpal_ann::tokenize(view.name) {
        if (MIN_ABBR_LEN..=MAX_ABBR_LEN).contains(&tok.len()) && seen.insert(tok.clone()) {
          *id_df.entry(tok).or_insert(0) += 1;
        }
      }
      let doc = sketch.doc_sentence(id);
      if !doc.is_empty() {
        seen.clear();
        for tok in vorpal_ann::tokenize(doc) {
          if (MIN_ABBR_LEN..=MAX_ABBR_LEN).contains(&tok.len()) && seen.insert(tok.clone()) {
            *doc_df.entry(tok).or_insert(0) += 1;
          }
        }
      }
    }
    let mut paren: HashMap<(String, Vec<String>), (u32, bool)> = HashMap::new();
    let mut align: HashMap<(String, Vec<String>), u32> = HashMap::new();
    let mut totals: HashMap<String, u32> = HashMap::new();
    for id in 0..kg.node_count() as u64 {
      let Some(view) = kg.node(NodeId::new(id)) else { continue };
      if matches!(view.kind, SymbolKind::File | SymbolKind::Import | SymbolKind::Macro) {
        continue;
      }
      let doc = sketch.doc_sentence(id);
      if doc.is_empty() {
        continue;
      }
      for (abbr, phrase, all_caps) in extract_parenthetical_defs(doc) {
        let e = paren.entry((abbr, phrase)).or_insert((0, false));
        e.0 = e.0.saturating_add(1);
        e.1 |= all_caps;
      }
      let doc_toks = vorpal_ann::tokenize(doc);
      if doc_toks.len() < 2 {
        continue;
      }
      let doc_set: HashSet<&str> = doc_toks.iter().map(String::as_str).collect();
      let mut name_set: Vec<String> = vorpal_ann::tokenize(view.name)
        .into_iter()
        .filter(|t| {
          (MIN_ABBR_LEN..=MAX_ABBR_LEN).contains(&t.len())
            && t.bytes().all(|b| b.is_ascii_lowercase())
            && !is_stop_word(t)
            && !doc_set.contains(t.as_str())
        })
        .collect();
      name_set.sort_unstable();
      name_set.dedup();
      let mut emitted: HashSet<(String, Vec<String>)> = HashSet::new();
      let doc_refs: Vec<&str> = doc_toks.iter().map(String::as_str).collect();
      for abbr in &name_set {
        let id_c = id_df.get(abbr).copied().unwrap_or(0);
        let doc_c = doc_df.get(abbr).copied().unwrap_or(0);
        if id_c < 2 || (doc_c > id_c.saturating_mul(2) && abbr.len() >= 3) {
          continue;
        }
        for start in 0..doc_refs.len() {
          if doc_refs[start].as_bytes()[0] != abbr.as_bytes()[0] {
            continue;
          }
          for len in 2..=MAX_PHRASE_WORDS.min(doc_refs.len() - start) {
            let window = &doc_refs[start..start + len];
            if matches_phrase_skeleton(abbr, window) {
              let phrase: Vec<String> = window.iter().map(|s| (*s).to_string()).collect();
              if emitted.insert((abbr.clone(), phrase.clone())) {
                *align.entry((abbr.clone(), phrase)).or_insert(0) += 1;
                *totals.entry(abbr.clone()).or_insert(0) += 1;
              }
              break;
            }
          }
        }
      }
    }
    let mut merged: HashMap<(String, Vec<String>), u32> = HashMap::new();
    for ((abbr, phrase), (cnt, all_caps)) in paren {
      let in_code = id_df.get(&abbr).copied().unwrap_or(0) >= 1;
      if cnt >= 2 || (in_code && all_caps) || (in_code && cnt >= 1 && abbr.len() >= 3) {
        *merged.entry((abbr, phrase)).or_insert(0) += cnt.saturating_mul(4);
      }
    }
    for ((abbr, phrase), cnt) in align {
      let total = totals.get(&abbr).copied().unwrap_or(cnt);
      let id_c = id_df.get(&abbr).copied().unwrap_or(0);
      let doc_c = doc_df.get(&abbr).copied().unwrap_or(0);
      if cnt >= 3 && cnt.saturating_mul(5) >= total && (id_c >= doc_c || cnt >= 6) {
        *merged.entry((abbr, phrase)).or_insert(0) += cnt;
      }
    }
    let mut oracle: Vec<AbbrevEntry> = merged
      .into_iter()
      .map(|((abbr, phrase), count)| AbbrevEntry { abbr, phrase, count })
      .collect();
    oracle.sort_by(|a, b| {
      b.count
        .cmp(&a.count)
        .then_with(|| a.abbr.cmp(&b.abbr))
        .then_with(|| a.phrase.cmp(&b.phrase))
    });
    assert_eq!(multi_table.entries(), oracle.as_slice());
    let _ = fs::remove_dir_all(&base);
  }
}
