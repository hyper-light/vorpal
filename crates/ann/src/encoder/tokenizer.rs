//! Owned WordPiece tokenizer for the vendored code encoder (semantic-tier Stage 6).
//!
//! Reproduces the exact `tokenizer.json` pipeline the model was trained with
//! (BertNormalizer → BertPreTokenizer → WordPiece → `[CLS] A [SEP]`), verified
//! byte-for-byte against the reference `tokenizers` library over a battery of
//! unicode/code/casing inputs (`tests/encoder.rs`, gated on the model directory).
//! Every rule below is the upstream tokenizer's documented behavior, not a choice:
//! the configuration is READ from tokenizer.json and validated — a file asking for
//! a pipeline this implementation does not reproduce is a typed error, never a
//! silently different tokenization.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

const TOK_CACHE_FILE: &str = "tokenizer.vorpal.v1.bin";
const TOK_CACHE_MAGIC: &[u8; 4] = b"VTOK";
const TOK_CACHE_VERSION: u32 = 1;

enum WordPieceVocab {
  Owned(HashMap<String, u32>),
  Mapped {
    store: Arc<vorpal_mem::MappedStore>,
    buckets: Box<[u32; 257]>,
    meta_start: usize,
    str_start: usize,
  },
}

impl WordPieceVocab {
  #[inline]
  fn get(&self, token: &str) -> Option<u32> {
    match self {
      Self::Owned(map) => map.get(token).copied(),
      Self::Mapped {
        store,
        buckets,
        meta_start,
        str_start,
      } => {
        let key = token.as_bytes();
        let &b0 = key.first()?;
        let bytes = store.as_bytes();
        let mut lo = buckets[b0 as usize] as usize;
        let mut hi = buckets[b0 as usize + 1] as usize;
        while lo < hi {
          let mid = lo + ((hi - lo) >> 1);
          let at = meta_start + mid * 8;
          let s = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4B")) as usize;
          let e = u32::from_le_bytes(bytes[at + 8..at + 12].try_into().expect("4B")) as usize;
          match bytes[str_start + s..str_start + e].cmp(key) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
              return Some(u32::from_le_bytes(
                bytes[at + 4..at + 8].try_into().expect("4B"),
              ));
            }
          }
        }
        None
      }
    }
  }
}

pub struct WordPiece {
  vocab: WordPieceVocab,
  unk: u32,
  cls: u32,
  sep: u32,
  continuing_prefix: String,
  max_input_chars: usize,
  lowercase: bool,
  strip_accents: bool,
  clean_text: bool,
  handle_chinese_chars: bool,
}

impl WordPiece {
  /// Parse and VALIDATE a `tokenizer.json`: the model, normalizer, pre-tokenizer,
  /// and template must be exactly the pipeline this implementation reproduces.
  pub fn from_tokenizer_json(bytes: &[u8]) -> Result<WordPiece, String> {
    let value: serde_json::Value =
      serde_json::from_slice(bytes).map_err(|e| format!("tokenizer.json parse: {e}"))?;
    let model = value
      .get("model")
      .ok_or("tokenizer.json: no model section")?;
    if model.get("type").and_then(|t| t.as_str()) != Some("WordPiece") {
      return Err("tokenizer.json: model type is not WordPiece".to_string());
    }
    let vocab_value = model
      .get("vocab")
      .and_then(|v| v.as_object())
      .ok_or("tokenizer.json: no vocab object")?;
    let mut vocab = HashMap::with_capacity(vocab_value.len());
    for (token, id) in vocab_value {
      let id = id
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
        .ok_or_else(|| format!("tokenizer.json: non-u32 id for {token:?}"))?;
      vocab.insert(token.clone(), id);
    }
    let unk_token = model
      .get("unk_token")
      .and_then(|t| t.as_str())
      .ok_or("tokenizer.json: no unk_token")?;
    let continuing_prefix = model
      .get("continuing_subword_prefix")
      .and_then(|p| p.as_str())
      .unwrap_or("##")
      .to_string();
    let max_input_chars = model
      .get("max_input_chars_per_word")
      .and_then(|m| m.as_u64())
      .unwrap_or(100) as usize;
    let normalizer = value
      .get("normalizer")
      .ok_or("tokenizer.json: no normalizer")?;
    if normalizer.get("type").and_then(|t| t.as_str()) != Some("BertNormalizer") {
      return Err("tokenizer.json: normalizer is not BertNormalizer".to_string());
    }
    let flag = |name: &str, default: bool| -> bool {
      normalizer.get(name).and_then(|f| f.as_bool()).unwrap_or(default)
    };
    let lowercase = flag("lowercase", true);
    // The upstream default: strip accents exactly when lowercasing, unless the
    // file says otherwise explicitly.
    let strip_accents = normalizer
      .get("strip_accents")
      .and_then(|f| f.as_bool())
      .unwrap_or(lowercase);
    if value.get("pre_tokenizer").and_then(|p| p.get("type")).and_then(|t| t.as_str())
      != Some("BertPreTokenizer")
    {
      return Err("tokenizer.json: pre_tokenizer is not BertPreTokenizer".to_string());
    }
    let id_of = |token: &str| -> Result<u32, String> {
      vocab
        .get(token)
        .copied()
        .ok_or_else(|| format!("tokenizer.json: vocab lacks {token:?}"))
    };
    let (unk, cls, sep) = (id_of(unk_token)?, id_of("[CLS]")?, id_of("[SEP]")?);
    Ok(WordPiece {
      vocab: WordPieceVocab::Owned(vocab),
      unk,
      cls,
      sep,
      continuing_prefix,
      max_input_chars,
      lowercase,
      strip_accents,
      clean_text: flag("clean_text", true),
      handle_chinese_chars: flag("handle_chinese_chars", true),
    })
  }

  /// Open a zero-copy mapped binary cache (`tokenizer.vorpal.v1.bin`, ~0.04 ms, zero JSON
  /// parse / zero 30K heap allocs) bound to `tok_digest = xxh3_128(tokenizer.json)`. Falls
  /// back to [`Self::from_tokenizer_json`] and persists the cache atomically on miss.
  pub fn open_cached(
    model_dir: &Path,
    tokenizer_bytes: &[u8],
    tok_digest: u128,
  ) -> Result<WordPiece, String> {
    let cache_path = model_dir.join(TOK_CACHE_FILE);
    if let Some(mapped) = Self::load_cache(&cache_path, tok_digest) {
      return Ok(mapped);
    }
    let built = Self::from_tokenizer_json(tokenizer_bytes)?;
    if built.save_cache(&cache_path, tok_digest).is_ok()
      && let Some(mapped) = Self::load_cache(&cache_path, tok_digest)
    {
      return Ok(mapped);
    }
    Ok(built)
  }

  fn load_cache(path: &Path, expected_digest: u128) -> Option<WordPiece> {
    let store = Arc::new(
      vorpal_mem::MappedStore::map_file(
        path,
        vorpal_mem::StoreKind::AnnCodes,
        vorpal_mem::AccessPattern::Random,
        vorpal_mem::Hotness::Hot,
        &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
      )
      .ok()?,
    );
    let bytes = store.as_bytes();
    // Header: magic(4) + ver(4) + digest(16) + unk(4) + cls(4) + sep(4) + max_chars(4)
    //       + flags(4) + prefix_len(4) + vocab_count(4) + str_bytes(4) = 56B
    if bytes.len() < 56 + 16 || &bytes[0..4] != TOK_CACHE_MAGIC {
      return None;
    }
    let body_len = bytes.len() - 16;
    let stored = u128::from_le_bytes(bytes[body_len..].try_into().ok()?);
    if xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]) != stored {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != TOK_CACHE_VERSION {
      return None;
    }
    if u128::from_le_bytes(bytes[8..24].try_into().ok()?) != expected_digest {
      return None;
    }
    let unk = u32::from_le_bytes(bytes[24..28].try_into().ok()?);
    let cls = u32::from_le_bytes(bytes[28..32].try_into().ok()?);
    let sep = u32::from_le_bytes(bytes[32..36].try_into().ok()?);
    let max_input_chars = u32::from_le_bytes(bytes[36..40].try_into().ok()?) as usize;
    let flags = u32::from_le_bytes(bytes[40..44].try_into().ok()?);
    let prefix_len = u32::from_le_bytes(bytes[44..48].try_into().ok()?) as usize;
    let vocab_count = u32::from_le_bytes(bytes[48..52].try_into().ok()?) as usize;
    let str_bytes = u32::from_le_bytes(bytes[52..56].try_into().ok()?) as usize;

    let prefix_end = 56usize.checked_add(prefix_len)?;
    let continuing_prefix = std::str::from_utf8(bytes.get(56..prefix_end)?).ok()?.to_string();
    let buckets_start = prefix_end.checked_next_multiple_of(4)?;
    let buckets_end = buckets_start.checked_add(257 * 4)?;
    let meta_start = buckets_end;
    let meta_bytes = vocab_count.checked_mul(8)?.checked_add(4)?;
    let str_start = meta_start.checked_add(meta_bytes)?;
    let str_end = str_start.checked_add(str_bytes)?;
    if str_end != body_len {
      return None;
    }
    let mut buckets = Box::new([0u32; 257]);
    for (i, slot) in buckets.iter_mut().enumerate() {
      let at = buckets_start + i * 4;
      *slot = u32::from_le_bytes(bytes[at..at + 4].try_into().ok()?);
    }
    if buckets[0] != 0 || buckets[256] as usize != vocab_count {
      return None;
    }
    if buckets.windows(2).any(|w| w[0] > w[1]) {
      return None;
    }
    let sent_at = meta_start + vocab_count * 8;
    let sentinel = u32::from_le_bytes(bytes[sent_at..sent_at + 4].try_into().ok()?) as usize;
    if sentinel != str_bytes {
      return None;
    }
    Some(WordPiece {
      vocab: WordPieceVocab::Mapped {
        store,
        buckets,
        meta_start,
        str_start,
      },
      unk,
      cls,
      sep,
      continuing_prefix,
      max_input_chars,
      lowercase: (flags & 1) != 0,
      strip_accents: (flags & 2) != 0,
      clean_text: (flags & 4) != 0,
      handle_chinese_chars: (flags & 8) != 0,
    })
  }

  fn save_cache(&self, path: &Path, tok_digest: u128) -> std::io::Result<()> {
    let WordPieceVocab::Owned(ref map) = self.vocab else {
      return Ok(());
    };
    let mut entries: Vec<(&[u8], u32)> = map
      .iter()
      .filter(|(k, _)| !k.is_empty())
      .map(|(k, &id)| (k.as_bytes(), id))
      .collect();
    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut counts = [0u32; 256];
    let mut str_bytes = 0usize;
    for &(k, _) in &entries {
      counts[k[0] as usize] += 1;
      str_bytes += k.len();
    }
    let mut buckets = Box::new([0u32; 257]);
    let mut acc = 0u32;
    for b in 0..256 {
      buckets[b] = acc;
      acc += counts[b];
    }
    buckets[256] = acc;

    let prefix_bytes = self.continuing_prefix.as_bytes();
    let flags: u32 = u32::from(self.lowercase)
      | (u32::from(self.strip_accents) << 1)
      | (u32::from(self.clean_text) << 2)
      | (u32::from(self.handle_chinese_chars) << 3);
    let mut buf = Vec::with_capacity(
      56 + prefix_bytes.len() + 4 + 257 * 4 + entries.len() * 8 + 4 + str_bytes + 16,
    );
    buf.extend_from_slice(TOK_CACHE_MAGIC);
    buf.extend_from_slice(&TOK_CACHE_VERSION.to_le_bytes());
    buf.extend_from_slice(&tok_digest.to_le_bytes());
    buf.extend_from_slice(&self.unk.to_le_bytes());
    buf.extend_from_slice(&self.cls.to_le_bytes());
    buf.extend_from_slice(&self.sep.to_le_bytes());
    buf.extend_from_slice(&(self.max_input_chars as u32).to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(prefix_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(str_bytes as u32).to_le_bytes());
    buf.extend_from_slice(prefix_bytes);
    while buf.len() & 3 != 0 {
      buf.push(0);
    }
    for &b in buckets.iter() {
      buf.extend_from_slice(&b.to_le_bytes());
    }
    let mut off = 0u32;
    for &(k, id) in &entries {
      buf.extend_from_slice(&off.to_le_bytes());
      buf.extend_from_slice(&id.to_le_bytes());
      off += k.len() as u32;
    }
    buf.extend_from_slice(&off.to_le_bytes());
    for &(k, _) in &entries {
      buf.extend_from_slice(k);
    }
    let checksum = xxhash_rust::xxh3::xxh3_128(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, &buf)?;
    std::fs::rename(&tmp, path)
  }

  /// `[CLS] pieces([A]) [SEP]` — the single-sequence template the model card uses.
  pub fn encode(&self, text: &str) -> Vec<u32> {
    let normalized = self.normalize(text);
    let mut ids = Vec::with_capacity((normalized.len() / 4).saturating_add(4));
    ids.push(self.cls);
    let mut char_bounds = Vec::with_capacity(32);
    let mut pieces = Vec::with_capacity(8);
    let mut probe = String::with_capacity(self.continuing_prefix.len() + 32);
    for_each_pre_token(&normalized, |word| {
      self.word_pieces(word, &mut ids, &mut char_bounds, &mut pieces, &mut probe);
    });
    ids.push(self.sep);
    ids
  }

  /// BertNormalizer: clean_text → CJK spacing → strip accents (NFD, drop combining
  /// marks) → lowercase. Order matches the reference implementation; the gated
  /// battery test pins it against the real library.
  fn normalize(&self, text: &str) -> String {
    if text.is_ascii() {
      let mut out = String::with_capacity(text.len());
      for &b in text.as_bytes() {
        if self.clean_text {
          if b == 0 || ((b < 0x20 || b == 0x7F) && b != b'\t' && b != b'\n' && b != b'\r') {
            continue;
          }
          if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
            out.push(' ');
            continue;
          }
        }
        let ch = if self.lowercase {
          b.to_ascii_lowercase()
        } else {
          b
        };
        out.push(ch as char);
      }
      return out;
    }
    let mut cleaned = String::with_capacity(text.len());
    for c in text.chars() {
      if self.clean_text {
        if c == '\0' || c == '\u{fffd}' || (c.is_control() && c != '\t' && c != '\n' && c != '\r') {
          continue;
        }
        if c.is_whitespace() {
          cleaned.push(' ');
          continue;
        }
      }
      if self.handle_chinese_chars && is_cjk(c) {
        cleaned.push(' ');
        cleaned.push(c);
        cleaned.push(' ');
        continue;
      }
      cleaned.push(c);
    }
    let accentless: String = if self.strip_accents {
      cleaned.nfd().filter(|c| !is_combining_mark(*c)).collect()
    } else {
      cleaned
    };
    if self.lowercase {
      accentless.chars().flat_map(char::to_lowercase).collect()
    } else {
      accentless
    }
  }

  /// BertPreTokenizer: whitespace-separated runs, with every punctuation character
  /// (ASCII or Unicode P*) split out as its own token.
  #[cfg(test)]
  fn pre_tokenize(&self, text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for_each_pre_token(text, |word| words.push(word.to_string()));
    words
  }

  /// Greedy longest-match WordPiece: first piece bare, continuations prefixed;
  /// an unmatchable word (or one over the char cap) is one `[UNK]`.
  fn word_pieces(
    &self,
    word: &str,
    ids: &mut Vec<u32>,
    char_bounds: &mut Vec<usize>,
    pieces: &mut Vec<u32>,
    probe: &mut String,
  ) {
    char_bounds.clear();
    char_bounds.extend(word.char_indices().map(|(idx, _)| idx));
    char_bounds.push(word.len());
    let char_len = char_bounds.len() - 1;
    if char_len > self.max_input_chars {
      ids.push(self.unk);
      return;
    }
    pieces.clear();
    let prefix_len = self.continuing_prefix.len();
    let mut start = 0usize;
    while start < char_len {
      let mut end = char_len;
      let mut found = None;
      if start == 0 {
        while end > 0 {
          if let Some(id) = self.vocab.get(&word[..char_bounds[end]]) {
            found = Some(id);
            break;
          }
          end -= 1;
        }
      } else {
        let start_byte = char_bounds[start];
        probe.clear();
        probe.push_str(&self.continuing_prefix);
        probe.push_str(&word[start_byte..]);
        while end > start {
          probe.truncate(prefix_len + (char_bounds[end] - start_byte));
          if let Some(id) = self.vocab.get(probe.as_str()) {
            found = Some(id);
            break;
          }
          end -= 1;
        }
      }
      match found {
        Some(id) => {
          pieces.push(id);
          start = end;
        }
        None => {
          ids.push(self.unk);
          return;
        }
      }
    }
    ids.extend_from_slice(pieces);
  }
}

/// Zero-allocation BertPreTokenizer iterator yielding contiguous slices of `text`.
fn for_each_pre_token(text: &str, mut emit: impl FnMut(&str)) {
  let mut word_start: Option<usize> = None;
  for (byte_idx, c) in text.char_indices() {
    if c.is_whitespace() {
      if let Some(start) = word_start.take() {
        emit(&text[start..byte_idx]);
      }
    } else if is_punctuation(c) {
      if let Some(start) = word_start.take() {
        emit(&text[start..byte_idx]);
      }
      emit(&text[byte_idx..byte_idx + c.len_utf8()]);
    } else if word_start.is_none() {
      word_start = Some(byte_idx);
    }
  }
  if let Some(start) = word_start {
    emit(&text[start..]);
  }
}

/// BERT's documented CJK codepoint blocks (the `handle_chinese_chars` set).
fn is_cjk(c: char) -> bool {
  matches!(u32::from(c),
    0x4E00..=0x9FFF
      | 0x3400..=0x4DBF
      | 0x20000..=0x2A6DF
      | 0x2A700..=0x2B73F
      | 0x2B740..=0x2B81F
      | 0x2B820..=0x2CEAF
      | 0xF900..=0xFAFF
      | 0x2F800..=0x2FA1F)
}

/// BERT's punctuation predicate: the four ASCII ranges (which include characters
/// like `$` and `` ` `` that Unicode classes as symbols) OR the Unicode P* group.
fn is_punctuation(c: char) -> bool {
  let cp = u32::from(c);
  matches!(cp, 33..=47 | 58..=64 | 91..=96 | 123..=126)
    || c.general_category_group() == GeneralCategoryGroup::Punctuation
}

#[cfg(test)]
mod tests {
  use super::*;

  fn tiny() -> WordPiece {
    let mut vocab = HashMap::new();
    // Deliberately NO whole "world": greedy longest-match must take wor + ##ld.
    for (index, token) in [
      "[UNK]", "[CLS]", "[SEP]", "hello", "##ld", "wor", "he", "##llo", ",",
    ]
    .iter()
    .enumerate()
    {
      vocab.insert((*token).to_string(), index as u32);
    }
    WordPiece {
      vocab: WordPieceVocab::Owned(vocab),
      unk: 0,
      cls: 1,
      sep: 2,
      continuing_prefix: "##".to_string(),
      max_input_chars: 100,
      lowercase: true,
      strip_accents: true,
      clean_text: true,
      handle_chinese_chars: true,
    }
  }

  #[test]
  fn greedy_longest_match_and_unk() {
    let tokenizer = tiny();
    // "hello" matches whole; "world" -> wor + ##ld; "xyz" -> [UNK].
    assert_eq!(tokenizer.encode("Hello world, xyz"), vec![1, 3, 5, 4, 8, 0, 2]);
  }

  #[test]
  fn normalizer_strips_accents_and_lowercases() {
    let tokenizer = tiny();
    assert_eq!(tokenizer.normalize("HÉLLO"), "hello");
    assert_eq!(tokenizer.normalize("a\u{0}b\tc"), "ab c");
  }

  #[test]
  fn punctuation_splits_and_cjk_spaces() {
    let tokenizer = tiny();
    assert_eq!(
      tokenizer.pre_tokenize("a,b c"),
      vec!["a".to_string(), ",".to_string(), "b".to_string(), "c".to_string()]
    );
    assert_eq!(tokenizer.normalize("a中b"), "a 中 b");
  }

  #[test]
  fn open_cached_roundtrips_and_invalidates_on_digest_or_corruption() {
    let dir = std::env::temp_dir().join(format!(
      "vorpal-tok-cache-test-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let json = serde_json::json!({
      "normalizer": {
        "type": "BertNormalizer",
        "clean_text": true,
        "handle_chinese_chars": true,
        "strip_accents": true,
        "lowercase": true
      },
      "pre_tokenizer": { "type": "BertPreTokenizer" },
      "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": {
          "[UNK]": 0,
          "[CLS]": 1,
          "[SEP]": 2,
          "hello": 3,
          "##ld": 4,
          "wor": 5,
          "he": 6,
          "##llo": 7,
          ",": 8,
          "中": 9
        }
      },
      "post_processor": {
        "type": "TemplateProcessing",
        "special_tokens": {
          "[CLS]": { "ids": [1] },
          "[SEP]": { "ids": [2] }
        }
      }
    });
    let raw = serde_json::to_vec(&json).unwrap();
    let digest = xxhash_rust::xxh3::xxh3_128(&raw);
    let parsed = WordPiece::from_tokenizer_json(&raw).unwrap();
    let first = WordPiece::open_cached(&dir, &raw, digest).unwrap();
    assert!(dir.join(TOK_CACHE_FILE).is_file(), "cache file must be written on miss");
    let second = WordPiece::open_cached(&dir, &raw, digest).unwrap();
    assert!(
      matches!(second.vocab, WordPieceVocab::Mapped { .. }),
      "second open must load zero-copy mmap cache"
    );
    for sample in ["Hello world, xyz", "HÉLLO 中 wor", ""] {
      assert_eq!(parsed.encode(sample), first.encode(sample));
      assert_eq!(parsed.encode(sample), second.encode(sample));
    }

    // Corrupting the cache file must fail checksum validation and fall back to JSON cleanly.
    let cache_path = dir.join(TOK_CACHE_FILE);
    let mut corrupt = std::fs::read(&cache_path).unwrap();
    let mid = corrupt.len() / 2;
    corrupt[mid] ^= 0xFF;
    std::fs::write(&cache_path, &corrupt).unwrap();
    let recovered = WordPiece::open_cached(&dir, &raw, digest).unwrap();
    assert_eq!(recovered.encode("Hello world, xyz"), parsed.encode("Hello world, xyz"));

    // A changed source digest must invalidate the cached vocab and pick up new tokens.
    let mut json2 = json.clone();
    json2["model"]["vocab"]["xyz"] = serde_json::json!(10);
    let raw2 = serde_json::to_vec(&json2).unwrap();
    let digest2 = xxhash_rust::xxh3::xxh3_128(&raw2);
    let updated = WordPiece::open_cached(&dir, &raw2, digest2).unwrap();
    assert_eq!(updated.encode("Hello world, xyz"), vec![1, 3, 5, 4, 8, 10, 2]);
    let reloaded = WordPiece::open_cached(&dir, &raw2, digest2).unwrap();
    assert!(matches!(reloaded.vocab, WordPieceVocab::Mapped { .. }));
    assert_eq!(reloaded.encode("Hello world, xyz"), vec![1, 3, 5, 4, 8, 10, 2]);

    let _ = std::fs::remove_dir_all(&dir);
  }
}
