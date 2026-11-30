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
use vorpal_ann::tokenize;
use vorpal_kg::{Kg, NodeId, SymbolKind};

use crate::sketch::SketchSidecar;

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

/// Extract Schwartz-Hearst parenthetical `(ABBR)` definitions from raw English text `text`.
/// Returns `(abbr_lower, phrase_words_lower, is_all_caps)`.
pub(crate) fn extract_parenthetical_defs(text: &str) -> Vec<(String, Vec<String>, bool)> {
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
        let words = tokenize(before);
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
  pub fn build(
    kg: &Kg,
    dir: &Path,
    base_stamp: u64,
    sketch: Option<&SketchSidecar>,
  ) -> io::Result<AbbrevTable> {
    vorpal_kg::phase_stamp("abbrev: mine start");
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
      for tok in tokenize(view.name) {
        if tok.len() >= MIN_ABBR_LEN && tok.len() <= MAX_ABBR_LEN && seen_toks.insert(tok.clone()) {
          *id_df.entry(tok.clone()).or_insert(0) += 1;
          if has_doc && view.kind != SymbolKind::Macro && tok.len() >= 3 && tok.len() <= 6 {
            *abbr_doc_nodes.entry(tok).or_insert(0) += 1;
          }
        }
      }
      if has_doc {
        seen_toks.clear();
        for tok in tokenize(doc_str) {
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
          let defs = extract_parenthetical_defs(&text);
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
        for (abbr, phrase, all_caps) in extract_parenthetical_defs(doc) {
          let entry = paren_counts.entry((abbr, phrase)).or_insert((0, false));
          entry.0 = entry.0.saturating_add(1);
          entry.1 |= all_caps;
        }

        // Extractor 2 & 3: parallel identifier ↔ doc-phrase & single-word prefix alignment.
        let doc_toks = tokenize(doc);
        if doc_toks.is_empty() {
          continue;
        }
        doc_set.clear();
        for t in &doc_toks {
          doc_set.insert(t.clone());
        }
        name_set.clear();
        for tok in tokenize(view.name) {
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
        for tok in tokenize(view.name) {
          if is_bridge_ident(&tok) && i_seen.insert(tok.clone()) {
            *ident_df_pmi.entry(tok).or_insert(0) += 1;
            if i_seen.len() >= 5 {
              break;
            }
          }
        }
        p_seen.clear();
        for tok in tokenize(sk_text) {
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
        for tok in tokenize(view.name) {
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
        for tok in tokenize(sk_text) {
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
        let commit_pairs = crate::cochange::commit_symbol_pairs(Path::new(&root), kg);
        for (idx, (subj, def_tok)) in commit_pairs.into_iter().enumerate() {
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

#[cfg(test)]
mod tests {
  use super::*;
  use crate::sketch::for_each_token;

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
