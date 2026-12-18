//! Pluggable embeddings (§10 / user decision: local-first, pluggable).

use crate::normalize;

/// Anything that turns text into a fixed-dimension unit vector. Implementations must be
/// deterministic: the index stores vectors, and queries must embed identically across runs.
pub trait Embedder {
  fn dim(&self) -> usize;
  fn embed(&self, text: &str) -> Vec<f32>;
}

/// Embedding-semantics version of the lexical hasher: bumped whenever tokenization, hashing,
/// weighting, or normalization changes, so vectors persisted under older semantics never
/// silently compare against fresh query vectors.
// v2 (2026-08-31): node embeddings tokenize TREE-RELATIVE names — the canonicalized
// mount prefix used to enter File-node vectors, making near-tie rankings a function of
// WHERE the tree was checked out (macOS vs CI temp layouts split pinned retrieval
// baselines one rank apart). Vectors are now a pure function of the tree's content.
// v3 (2026-11-29): field-weighted lexical hashing (`embed_weighted_parts_into`) adds
// enclosing container, meaningful tree-relative parent directory, behaviour-sketch doc
// summary + callees, and English grammatical glue-stopword suppression on prose/queries.
// v4 (2026-11-30): standalone slash-compound tokenization (`I/O`→`io`, `R/W`→`rw`) and
// balanced quarter-dyadic field weights (`name 2.0`, `doc 1.5`, `container 1.0`,
// `parent/basename/tail 0.75`, `signature 0.50`).
// v5 (2026-12-18): checkout-path-invariant caller anchor filtering (`rel_path`) and
// cross-platform Windows backslash path splitting so persisted `ann.bin` vectors rebuild
// cleanly across upgrades from v0.12.0.
pub const LEXICAL_EMBED_VERSION: u32 = 5;

/// The complete provenance of an embedding model — the public configuration contract
/// (IMPROVEMENTS #9): everything a consumer needs to decide whether two vector sets are
/// comparable. Persisted beside the vector tier and validated before the tier is trusted;
/// any mismatch routes queries to the exact fallback until a re-warm rebuilds under the
/// active model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelProvenance {
  /// Stable model identifier.
  pub model_id: String,
  /// Vector dimensionality.
  pub dim: usize,
  /// Normalization applied to every vector.
  pub normalization: String,
  /// Embedding-semantics version (see [`LEXICAL_EMBED_VERSION`]).
  pub version: u32,
  /// Whether the model carries learned weights. `false` = deterministic, offline,
  /// bit-reproducible — the honest label the default carries; a learned adapter must say
  /// `true` and never masquerade as the deterministic default.
  pub learned: bool,
}

/// The built-in default: deterministic lexical feature hashing. Tokens (split on non-alphanumeric
/// boundaries *and* camelCase humps, lowercased) are hashed into `dim` signed buckets and the
/// result unit-normalized — classic hashing-trick bag-of-tokens. It measures *lexical* similarity
/// (shared identifiers/words), which is what makes `search "resolve import path"` find
/// `resolve_import_path`; it is not a semantic neural model, and does not pretend to be.
pub struct LexicalEmbedder {
  dim: usize,
}

impl LexicalEmbedder {
  pub fn new(dim: usize) -> Self {
    Self { dim: dim.max(8) }
  }

  /// This model's complete provenance (deterministic lexical hashing, L2-normalized).
  pub fn provenance(&self) -> ModelProvenance {
    ModelProvenance {
      model_id: "lexical-hash".to_string(),
      dim: self.dim,
      normalization: "l2".to_string(),
      version: LEXICAL_EMBED_VERSION,
      learned: false,
    }
  }
}

impl Default for LexicalEmbedder {
  fn default() -> Self {
    Self::new(256)
  }
}

impl LexicalEmbedder {
  /// Embed the concatenation of `parts` exactly as if they were joined with spaces — without
  /// materializing the joined string. Part boundaries are token boundaries (a space never
  /// survives tokenization), so `embed_parts(&[a, b])` ≡ `embed(&format!("{a} {b}"))`, which
  /// the tests pin. This is the per-node indexing path: zero intermediate allocations.
  pub fn embed_parts(&self, parts: &[&str]) -> Vec<f32> {
    let mut v = vec![0.0f32; self.dim];
    self.embed_parts_into(parts, &mut v);
    v
  }

  /// [`LexicalEmbedder::embed_parts`] into a caller-owned slice (`len == dim`), zeroed first —
  /// the bulk-indexing path fills one flat matrix row per node with zero per-row allocation.
  pub fn embed_parts_into(&self, parts: &[&str], out: &mut [f32]) {
    debug_assert_eq!(out.len(), self.dim);
    out.fill(0.0);
    let usable = self.dim.saturating_sub(1).max(1);
    for part in parts {
      for_each_token_hash(part, |h1| accumulate_bounded(&mut out[..usable], h1, 1.0));
    }
    normalize(out);
  }

  /// Field-weighted lexical hashing into `out` with optional Singhal pivoted length
  /// normalization (`doc_pivot > 0.0` for indexed documents, `0.0` for queries):
  /// hashes tokens into buckets `0..(dim - 1)` and places `doc_pivot` in the reserved
  /// coordinate `out[dim - 1]` before unit L2 normalization. Keeps `||v||_2 == 1.0` exact
  /// for Vamana/quantization while preventing short 1-token undocumented stubs from
  /// artificially dominating richer multi-token documented symbols under cosine similarity.
  pub fn embed_weighted_parts_into_pivoted(
    &self,
    parts: &[(&str, f32, bool, usize)],
    doc_pivot: f32,
    out: &mut [f32],
  ) {
    debug_assert_eq!(out.len(), self.dim);
    out.fill(0.0);
    let usable = self.dim.saturating_sub(1).max(1);
    for &(part, weight, skip_prose, max_tokens) in parts {
      if part.is_empty() || weight == 0.0 || max_tokens == 0 {
        continue;
      }
      for_each_token_hash_filtered(part, skip_prose, max_tokens, |h1| {
        accumulate_bounded(&mut out[..usable], h1, weight);
      });
    }
    if doc_pivot != 0.0 && self.dim >= 2 && out[..usable].iter().any(|&x| x != 0.0) {
      out[self.dim - 1] = doc_pivot;
    }
    normalize(out);
  }

  /// Field-weighted lexical hashing into `out` without length pivoting (`doc_pivot = 0.0`).
  pub fn embed_weighted_parts_into(
    &self,
    parts: &[(&str, f32, bool, usize)],
    out: &mut [f32],
  ) {
    self.embed_weighted_parts_into_pivoted(parts, 0.0, out);
  }

  /// Allocating convenience wrapper over [`LexicalEmbedder::embed_weighted_parts_into_pivoted`].
  pub fn embed_weighted_parts_pivoted(
    &self,
    parts: &[(&str, f32, bool, usize)],
    doc_pivot: f32,
  ) -> Vec<f32> {
    let mut v = vec![0.0f32; self.dim];
    self.embed_weighted_parts_into_pivoted(parts, doc_pivot, &mut v);
    v
  }

  /// Allocating convenience wrapper over [`LexicalEmbedder::embed_weighted_parts_into`].
  pub fn embed_weighted_parts(&self, parts: &[(&str, f32, bool, usize)]) -> Vec<f32> {
    self.embed_weighted_parts_pivoted(parts, 0.0)
  }
}

/// Pure zero-API English articles and demonstratives safe to strip from search queries when
/// ≥ 2 content tokens remain. Deliberately excludes prepositions/keywords that carry real
/// API semantics in code identifiers (`from`, `to`, `with`, `for`, `as`, `in`, `by`, `is`,
/// `on`, `of`, `into`, `or`, `and`, `if`).
#[inline]
pub fn is_glue_stopword(tok: &str) -> bool {
  matches!(tok, "a" | "an" | "the" | "that" | "this")
}

/// Broader English function words skipped ONLY when hashing doc-comment prose (never
/// applied to symbol names, signatures, or queries).
#[inline]
pub fn is_prose_stopword(tok: &str) -> bool {
  is_prose_stopword_bytes(tok.as_bytes())
}

/// Closed-class English grammatical function words (articles, prepositions, conjunctions,
/// auxiliaries, pronouns, wh-words) safe to damp at query time when ≥ 2 content tokens
/// remain — preventing rare English filler words (`without`, `under`, `inside`, `why`,
/// `per`, `given`, `whose`) from out-weighting domain terms via IDF while keeping them
/// alive at reduced weight (`0.25`) for identifier-embedded prepositions (`from`, `to`, `with`).
#[inline]
pub fn is_query_function_word(tok: &str) -> bool {
  matches!(
    tok,
    "a" | "an"
      | "the"
      | "this"
      | "that"
      | "these"
      | "those"
      | "each"
      | "every"
      | "some"
      | "any"
      | "all"
      | "both"
      | "such"
      | "given"
      | "of"
      | "to"
      | "in"
      | "on"
      | "at"
      | "by"
      | "for"
      | "with"
      | "without"
      | "from"
      | "into"
      | "onto"
      | "upon"
      | "over"
      | "under"
      | "above"
      | "below"
      | "between"
      | "through"
      | "across"
      | "around"
      | "inside"
      | "outside"
      | "within"
      | "about"
      | "against"
      | "during"
      | "before"
      | "after"
      | "since"
      | "until"
      | "per"
      | "via"
      | "as"
      | "and"
      | "or"
      | "nor"
      | "but"
      | "if"
      | "unless"
      | "while"
      | "because"
      | "whether"
      | "than"
      | "then"
      | "is"
      | "am"
      | "are"
      | "was"
      | "were"
      | "be"
      | "been"
      | "being"
      | "have"
      | "has"
      | "had"
      | "do"
      | "does"
      | "did"
      | "will"
      | "would"
      | "can"
      | "could"
      | "may"
      | "might"
      | "must"
      | "should"
      | "it"
      | "its"
      | "they"
      | "them"
      | "their"
      | "we"
      | "our"
      | "you"
      | "your"
      | "why"
      | "how"
      | "when"
      | "where"
      | "what"
      | "which"
      | "who"
      | "whose"
  )
}

#[inline]
fn is_prose_stopword_bytes(tok: &[u8]) -> bool {
  matches!(
    tok,
    b"a" | b"an"
      | b"the"
      | b"of"
      | b"to"
      | b"in"
      | b"on"
      | b"at"
      | b"by"
      | b"for"
      | b"with"
      | b"from"
      | b"into"
      | b"onto"
      | b"as"
      | b"is"
      | b"be"
      | b"are"
      | b"was"
      | b"were"
      | b"or"
      | b"and"
      | b"if"
      | b"it"
      | b"its"
      | b"that"
      | b"this"
  )
}

/// Scatter one token hash into the signed feature buckets with `weight`.
///
/// Two independent hashes per token: a spurious similarity then needs two simultaneous bucket
/// collisions with agreeing signs, quashing the single-collision false positives a one-hash
/// sketch produces on short texts.
#[inline]
fn accumulate_bounded(v: &mut [f32], h1: u64, weight: f32) {
  let h2 = h1.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
  for h in [h1, h2] {
    let bucket = (h % v.len() as u64) as usize;
    let sign = if (h >> 32) & 1 == 0 { weight } else { -weight };
    v[bucket] += sign;
  }
}

impl Embedder for LexicalEmbedder {
  fn dim(&self) -> usize {
    self.dim
  }

  fn embed(&self, text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; self.dim];
    // Hash tokens as they stream — no per-token `String` (this runs once per KG node on every
    // index build; the materializing path allocated ~20 strings per node). Shares the exact
    // `0..(dim - 1)` token subspace with `embed_weighted_parts_into_pivoted`.
    let usable = self.dim.saturating_sub(1).max(1);
    for_each_token_hash(text, |h1| accumulate_bounded(&mut v[..usable], h1, 1.0));
    normalize(&mut v);
    v
  }
}

/// Stream `fnv1a64(token)` for each token of `text` without materializing token strings —
/// byte-identical to `tokenize(text)` + `fnv1a64` (the same boundary rules feed the same
/// lowercased UTF-8 bytes into the same hash), which the tests pin down.
fn for_each_token_hash(text: &str, emit: impl FnMut(u64)) {
  for_each_token_hash_filtered(text, false, usize::MAX, emit);
}

/// Streaming token hasher with optional glue-stopword skipping and token cap (zero heap
/// allocations: tracks lowercased ASCII bytes in an 8-byte stack buffer for stopword checks).
fn for_each_token_hash_filtered(
  text: &str,
  skip_glue: bool,
  max_tokens: usize,
  mut emit: impl FnMut(u64),
) {
  const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
  let mut hash = FNV_OFFSET;
  let mut empty = true;
  let mut prev_lower = false;
  let mut prev_was_slash = false;
  let mut utf8 = [0u8; 4];
  let mut tok_buf = [0u8; 8];
  let mut tok_len = 0usize;
  let mut emitted = 0usize;

  macro_rules! flush_tok {
    () => {
      let skip = skip_glue && tok_len <= tok_buf.len() && is_prose_stopword_bytes(&tok_buf[..tok_len]);
      if !skip {
        emit(hash);
        emitted += 1;
        if emitted >= max_tokens {
          return;
        }
      }
      hash = FNV_OFFSET;
      tok_len = 0;
    };
  }

  let mut iter = text.chars().peekable();
  while let Some(c) = iter.next() {
    if c.is_alphanumeric() {
      if c.is_uppercase() && prev_lower && !empty {
        flush_tok!();
      }
      for lower in c.to_lowercase() {
        for &b in lower.encode_utf8(&mut utf8).as_bytes() {
          hash ^= b as u64;
          hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
          if tok_len < tok_buf.len() {
            tok_buf[tok_len] = b;
          }
          tok_len += 1;
        }
      }
      empty = false;
      prev_lower = c.is_lowercase() || c.is_numeric();
    } else if c == '/'
      && !prev_was_slash
      && tok_len == 1
      && tok_buf[0].is_ascii_alphabetic()
    {
      // Mirror `tokenize`: join standalone `X/Y` pairs (`I/O`, `R/W`) without merging file paths.
      let mut probe = iter.clone();
      let pair_match = match probe.next() {
        Some(y) if y.is_ascii_alphabetic() => match probe.next() {
          None => Some(y),
          Some('/') => None,
          Some(after) if after.is_alphanumeric() => None,
          Some('.') if probe.peek().is_some_and(|n| n.is_alphanumeric()) => None,
          Some(_) => Some(y),
        },
        _ => None,
      };
      if let Some(y) = pair_match {
        iter.next();
        let b = y.to_ascii_lowercase() as u8;
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        tok_buf[1] = b;
        tok_len = 2;
        flush_tok!();
        empty = true;
        prev_lower = false;
        prev_was_slash = false;
      } else {
        flush_tok!();
        empty = true;
        prev_lower = false;
        prev_was_slash = true;
      }
    } else {
      if !empty {
        flush_tok!();
        empty = true;
      }
      prev_lower = false;
      prev_was_slash = c == '/';
    }
  }
  if !empty {
    let skip = skip_glue && tok_len <= tok_buf.len() && is_prose_stopword_bytes(&tok_buf[..tok_len]);
    if !skip && emitted < max_tokens {
      emit(hash);
    }
  }
}

/// Split on non-alphanumeric boundaries and lower→Upper camel humps; lowercase every token —
/// the shared token model for embedding and for name matching (so `resolveImportPath`,
/// `resolve_import_path`, and `resolve import path` all meet on the same tokens).
/// Standalone single-letter slash pairs (`I/O`, `R/W`) emit their joined 2-letter token
/// (`"io"`, `"rw"`) while path segments (`a/b.rs`, `x/a/b`) remain split normally.
pub fn tokenize(text: &str) -> Vec<String> {
  let mut tokens = Vec::new();
  let mut current = String::new();
  let mut prev_lower = false;
  let mut prev_was_slash = false;
  let mut iter = text.chars().peekable();
  while let Some(c) = iter.next() {
    if c.is_alphanumeric() {
      if c.is_uppercase() && prev_lower && !current.is_empty() {
        tokens.push(std::mem::take(&mut current));
      }
      current.extend(c.to_lowercase());
      prev_lower = c.is_lowercase() || c.is_numeric();
    } else if c == '/'
      && !prev_was_slash
      && current.len() == 1
      && current.as_bytes()[0].is_ascii_alphabetic()
    {
      // Check for standalone `X/Y` pair (e.g. `I/O`, `R/W`) without merging file paths.
      let mut probe = iter.clone();
      let pair_match = match probe.next() {
        Some(y) if y.is_ascii_alphabetic() => match probe.next() {
          None => Some(y),
          Some('/') => None,
          Some(after) if after.is_alphanumeric() => None,
          Some('.') if probe.peek().is_some_and(|n| n.is_alphanumeric()) => None,
          Some(_) => Some(y),
        },
        _ => None,
      };
      if let Some(y) = pair_match {
        iter.next();
        current.push(y.to_ascii_lowercase());
        tokens.push(std::mem::take(&mut current));
        prev_lower = false;
        prev_was_slash = false;
      } else {
        tokens.push(std::mem::take(&mut current));
        prev_lower = false;
        prev_was_slash = true;
      }
    } else {
      if !current.is_empty() {
        tokens.push(std::mem::take(&mut current));
      }
      prev_lower = false;
      prev_was_slash = c == '/';
    }
  }
  if !current.is_empty() {
    tokens.push(current);
  }
  tokens
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::l2_sq;

  /// The whole-token FNV-1a the streaming hasher must agree with.
  fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
      hash ^= b as u64;
      hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
  }

  #[test]
  fn embedding_is_deterministic_and_normalized() {
    let e = LexicalEmbedder::default();
    let a = e.embed("resolve_import_path");
    let b = e.embed("resolve_import_path");
    assert_eq!(a, b);
    let norm: f32 = a.iter().map(|x| x * x).sum();
    assert!((norm - 1.0).abs() < 1e-5, "unit norm, got {norm}");
  }

  #[test]
  fn embed_parts_equals_embed_of_space_joined_text() {
    let e = LexicalEmbedder::default();
    for parts in [
      [
        "build_index",
        "build_index",
        "fn build_index(src)",
        "lib.rs",
      ],
      ["", "x", "", "üñïçødé Straße"],
      ["a b", "c", "CamelCase9", "-"],
    ] {
      assert_eq!(
        e.embed_parts(&parts),
        e.embed(&parts.join(" ")),
        "parts: {parts:?}"
      );
    }
  }

  #[test]
  fn streamed_token_hashes_match_materialized_tokenize() {
    // The no-alloc hash stream must agree with tokenize() + fnv1a64 byte-for-byte — including
    // camel humps, digits, Unicode lowercasing (İ expands to two chars), and delimiters.
    for text in [
      "resolveImportPath",
      "HTTPServer2Config",
      "a__b--c9 ÎмяȘİx",
      "  leading and trailing  ",
      "ONLYCAPS",
      "",
      "ΣΊΣΥΦΟΣ dès Straße",
    ] {
      let streamed = {
        let mut hashes = Vec::new();
        for_each_token_hash(text, |h| hashes.push(h));
        hashes
      };
      let materialized: Vec<u64> = tokenize(text)
        .iter()
        .map(|token| fnv1a64(token.as_bytes()))
        .collect();
      assert_eq!(streamed, materialized, "text: {text:?}");
    }
  }

  #[test]
  fn camel_and_snake_forms_share_tokens() {
    let e = LexicalEmbedder::default();
    let snake = e.embed("resolve_import_path");
    let camel = e.embed("resolveImportPath");
    let other = e.embed("segment directory binary search");
    assert!(
      l2_sq(&snake, &camel) < l2_sq(&snake, &other),
      "token splitting must bridge naming conventions"
    );
  }

  #[test]
  fn related_text_is_closer_than_unrelated() {
    let e = LexicalEmbedder::default();
    let query = e.embed("import path resolution");
    let related = e.embed("resolve_import_path fn resolve import path table");
    let unrelated = e.embed("hamming distance popcount quantizer");
    assert!(l2_sq(&query, &related) < l2_sq(&query, &unrelated));
  }

  #[test]
  fn weighted_parts_suppress_glue_stopwords_and_respect_weights() {
    let e = LexicalEmbedder::default();
    let with_glue = e.embed_weighted_parts(&[("parse the json into a python object", 1.0, true, 32)]);
    let without_glue = e.embed_weighted_parts(&[("parse json python object", 1.0, true, 32)]);
    assert_eq!(with_glue, without_glue);

    // Token cap stops before trailing tokens.
    let capped = e.embed_weighted_parts(&[("alpha beta gamma delta", 1.0, false, 2)]);
    let two = e.embed_weighted_parts(&[("alpha beta", 1.0, false, usize::MAX)]);
    assert_eq!(capped, two);

    // Higher-weighted name dominates a lower-weighted doc.
    let q = e.embed("alpha");
    let name_alpha = e.embed_weighted_parts(&[
      ("alpha", 2.5, false, usize::MAX),
      ("beta gamma delta", 0.5, true, 32),
    ]);
    let doc_alpha = e.embed_weighted_parts(&[
      ("beta", 2.5, false, usize::MAX),
      ("alpha gamma delta", 0.5, true, 32),
    ]);
    assert!(l2_sq(&q, &name_alpha) < l2_sq(&q, &doc_alpha));

    // Pivoted document length normalization keeps unit L2 norm while ensuring a multi-term
    // documented symbol beats an undocumented 1-token stub on a multi-word query.
    let mq = e.embed("call str value object");
    let stub = e.embed_weighted_parts_pivoted(&[("str", 2.5, false, usize::MAX)], 4.0);
    let rich = e.embed_weighted_parts_pivoted(
      &[
        ("PyObject_Str", 2.5, false, usize::MAX),
        ("compute string representation of object value called by str", 0.70, true, 32),
      ],
      4.0,
    );
    let stub_norm: f32 = stub.iter().map(|x| x * x).sum();
    let rich_norm: f32 = rich.iter().map(|x| x * x).sum();
    assert!((stub_norm - 1.0).abs() < 1e-5);
    assert!((rich_norm - 1.0).abs() < 1e-5);
    assert!(
      l2_sq(&mq, &rich) < l2_sq(&mq, &stub),
      "pivoted normalization must let multi-term documented symbol beat 1-token stub"
    );
  }

  #[test]
  fn slash_pair_abbreviations_emit_compact_tokens_and_keep_paths_split() {
    assert_eq!(tokenize("block I/O scheduler"), vec!["block", "io", "scheduler"]);
    assert_eq!(tokenize("R/W lock"), vec!["rw", "lock"]);
    assert_eq!(tokenize("i/o."), vec!["io"]);
    // File paths and 3-segment chains stay split normally.
    assert_eq!(tokenize("a/b.rs"), vec!["a", "b", "rs"]);
    assert_eq!(tokenize("x/a/b"), vec!["x", "a", "b"]);
    assert_eq!(tokenize("src/io/mod.rs"), vec!["src", "io", "mod", "rs"]);
    // Streaming hash visitor agrees with `tokenize` bit-for-bit on slash pairs.
    for text in ["block I/O scheduler", "R/W lock", "a/b.rs", "x/a/b", "i/o)"] {
      let mut streamed = Vec::new();
      for_each_token_hash(text, |h| streamed.push(h));
      let materialized: Vec<u64> = tokenize(text).iter().map(|t| fnv1a64(t.as_bytes())).collect();
      assert_eq!(streamed, materialized, "streaming/materialized mismatch on {text:?}");
    }
  }
}
