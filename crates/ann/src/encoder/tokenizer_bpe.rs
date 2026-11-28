//! Owned HuggingFace Byte-Level BPE tokenizer (`tokenizer.json`, `model.type == "BPE"`):
//! supports GPT-2 / Qwen2 / Qwen3 / RoBERTa / ModernBERT tokenizers with zero runtime
//! dependencies, bit-deterministic across Linux, macOS, and Windows.
//!
//! Pipeline:
//! 1. Split input around registered special tokens (longest-match first, exact literal).
//! 2. Pre-tokenize non-special spans into GPT-2/Qwen-style chunks (contractions/words,
//!    digits, punctuation, and leading-space tokens) without requiring a regex backtracking
//!    engine.
//! 3. Map each UTF-8 byte through the exact GPT-2 invertible byte-to-unicode table.
//! 4. Repeatedly merge the highest-priority adjacent pair present in `merges` until no
//!    registered pair remains, mapping resulting pieces through `vocab` (or `unk_id`).

use std::collections::HashMap;

/// Exact GPT-2 / HuggingFace ByteLevel byte-to-unicode table (256 entries): printable
/// ASCII + Latin-1 non-control bytes map to themselves; the remaining 68 bytes map to
/// `U+0100..U+0143` in ascending byte order.
pub(crate) fn byte_to_unicode_table() -> [char; 256] {
  let mut is_direct = [false; 256];
  for b in b'!'..=b'~' {
    is_direct[b as usize] = true;
  }
  for b in 0xA1u8..=0xACu8 {
    is_direct[b as usize] = true;
  }
  for b in 0xAEu8..=0xFFu8 {
    is_direct[b as usize] = true;
  }
  let mut table = ['\0'; 256];
  let mut extra = 0u32;
  for b in 0..256usize {
    if is_direct[b] {
      table[b] = char::from_u32(b as u32).expect("valid latin-1 char");
    } else {
      table[b] = char::from_u32(256 + extra).expect("valid U+0100..U+0143");
      extra += 1;
    }
  }
  table
}

/// Owned Byte-Level BPE tokenizer parsed from HuggingFace `tokenizer.json`.
pub struct ByteLevelBpe {
  vocab: HashMap<String, u32>,
  merges: HashMap<(String, String), usize>,
  specials: Vec<(String, u32)>,
  byte_to_char: [char; 256],
  unk_id: Option<u32>,
  bos_id: Option<u32>,
  eos_id: Option<u32>,
}

impl ByteLevelBpe {
  /// Parse a HuggingFace `tokenizer.json` byte slice whose `model.type` is `"BPE"`.
  pub fn from_tokenizer_json(bytes: &[u8]) -> Result<Self, String> {
    let root: serde_json::Value =
      serde_json::from_slice(bytes).map_err(|e| format!("bpe tokenizer.json parse: {e}"))?;
    let model = root
      .get("model")
      .and_then(|v| v.as_object())
      .ok_or_else(|| "bpe tokenizer.json: missing model object".to_string())?;
    let model_type = model
      .get("type")
      .and_then(|v| v.as_str())
      .unwrap_or("");
    if model_type != "BPE" {
      return Err(format!("bpe tokenizer.json: expected model.type \"BPE\", got {model_type:?}"));
    }

    let vocab_obj = model
      .get("vocab")
      .and_then(|v| v.as_object())
      .ok_or_else(|| "bpe tokenizer.json: missing model.vocab".to_string())?;
    let mut vocab = HashMap::with_capacity(vocab_obj.len());
    for (tok, id_val) in vocab_obj {
      let id = id_val
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| format!("bpe tokenizer.json: non-u32 vocab id for {tok:?}"))?;
      vocab.insert(tok.clone(), id);
    }

    let merges_arr = model
      .get("merges")
      .and_then(|v| v.as_array())
      .ok_or_else(|| "bpe tokenizer.json: missing model.merges".to_string())?;
    let mut merges = HashMap::with_capacity(merges_arr.len());
    for (rank, entry) in merges_arr.iter().enumerate() {
      let pair = if let Some(s) = entry.as_str() {
        let mut parts = s.splitn(2, ' ');
        let a = parts.next().unwrap_or("");
        let b = parts
          .next()
          .ok_or_else(|| format!("bpe tokenizer.json: malformed merge {s:?}"))?;
        (a.to_string(), b.to_string())
      } else if let Some(arr) = entry.as_array() {
        if arr.len() != 2 {
          return Err("bpe tokenizer.json: merge array must have length 2".to_string());
        }
        let a = arr[0]
          .as_str()
          .ok_or_else(|| "bpe tokenizer.json: non-string merge entry".to_string())?;
        let b = arr[1]
          .as_str()
          .ok_or_else(|| "bpe tokenizer.json: non-string merge entry".to_string())?;
        (a.to_string(), b.to_string())
      } else {
        return Err("bpe tokenizer.json: unsupported merge entry format".to_string());
      };
      merges.insert(pair, rank);
    }

    let mut specials: Vec<(String, u32)> = Vec::new();
    if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
      for tok in added {
        let is_special = tok.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
        if let (Some(content), Some(id)) = (
          tok.get("content").and_then(|v| v.as_str()),
          tok.get("id").and_then(|v| v.as_u64()).and_then(|n| u32::try_from(n).ok()),
        ) {
          vocab.entry(content.to_string()).or_insert(id);
          if is_special && !content.is_empty() {
            specials.push((content.to_string(), id));
          }
        }
      }
    }
    // Longest special token first, then lexicographic for determinism.
    specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

    let unk_id = model
      .get("unk_token")
      .and_then(|v| v.as_str())
      .and_then(|t| vocab.get(t).copied());
    let bos_id = ["<|endoftext|>", "<|im_start|>", "<s>", "[CLS]"]
      .iter()
      .find_map(|&t| vocab.get(t).copied());
    let eos_id = ["<|endoftext|>", "<|im_end|>", "</s>", "[SEP]"]
      .iter()
      .find_map(|&t| vocab.get(t).copied());

    Ok(Self {
      vocab,
      merges,
      specials,
      byte_to_char: byte_to_unicode_table(),
      unk_id,
      bos_id,
      eos_id,
    })
  }

  /// Vocabulary size (including registered added tokens).
  pub fn vocab_size(&self) -> usize {
    self.vocab.len()
  }

  pub fn bos_id(&self) -> Option<u32> {
    self.bos_id
  }

  pub fn eos_id(&self) -> Option<u32> {
    self.eos_id
  }

  /// Look up a token string directly in the vocabulary.
  pub fn token_to_id(&self, token: &str) -> Option<u32> {
    self.vocab.get(token).copied()
  }

  /// Encode `text` into BPE token ids (matching registered special tokens literally).
  pub fn encode(&self, text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let bytes = text.as_bytes();
    while pos < text.len() {
      if let Some((tok_len, id)) = self.match_special(&text[pos..]) {
        out.push(id);
        pos += tok_len;
        continue;
      }
      // Scan until the next special token or end of string.
      let mut end = pos + text[pos..].chars().next().map_or(1, char::len_utf8);
      while end < bytes.len() && self.match_special(&text[end..]).is_none() {
        end += text[end..].chars().next().map_or(1, char::len_utf8);
      }
      for chunk in pretokenize(&text[pos..end]) {
        self.encode_chunk(chunk, &mut out);
      }
      pos = end;
    }
    out
  }

  /// Encode `text` wrapped with optional BOS/EOS token ids if present.
  pub fn encode_with_specials(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
    let mut ids = Vec::new();
    if add_bos && let Some(bos) = self.bos_id {
      ids.push(bos);
    }
    ids.extend(self.encode(text));
    if add_eos && let Some(eos) = self.eos_id {
      ids.push(eos);
    }
    ids
  }

  fn match_special(&self, rest: &str) -> Option<(usize, u32)> {
    for (tok, id) in &self.specials {
      if rest.starts_with(tok.as_str()) {
        return Some((tok.len(), *id));
      }
    }
    None
  }

  fn encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
    if chunk.is_empty() {
      return;
    }
    let mut word: Vec<String> = chunk
      .as_bytes()
      .iter()
      .map(|&b| self.byte_to_char[b as usize].to_string())
      .collect();
    // Iteratively merge the lowest-rank adjacent pair present in `self.merges`.
    while word.len() >= 2 {
      let mut best_rank = usize::MAX;
      let mut best_idx = None;
      for i in 0..(word.len() - 1) {
        if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone()))
          && rank < best_rank
        {
          best_rank = rank;
          best_idx = Some(i);
        }
      }
      let Some(idx) = best_idx else {
        break;
      };
      let merged = format!("{}{}", word[idx], word[idx + 1]);
      let mut next = Vec::with_capacity(word.len() - 1);
      let mut i = 0usize;
      while i < word.len() {
        if i + 1 < word.len() && word[i] == word[idx] && word[i + 1] == word[idx + 1] {
          next.push(merged.clone());
          i += 2;
        } else {
          next.push(word[i].clone());
          i += 1;
        }
      }
      word = next;
    }
    for piece in word {
      if let Some(&id) = self.vocab.get(&piece) {
        out.push(id);
      } else if let Some(unk) = self.unk_id {
        out.push(unk);
      }
    }
  }
}

/// Deterministic GPT-2/Qwen-style pre-tokenizer splitting text into chunks preserving
/// leading spaces on words/symbols, separating digit runs and newlines cleanly.
fn pretokenize(text: &str) -> Vec<&str> {
  let mut chunks = Vec::new();
  let mut iter = text.char_indices().peekable();
  while let Some(&(start, ch)) = iter.peek() {
    if ch == '\n' || ch == '\r' {
      iter.next();
      let mut end = start + ch.len_utf8();
      while let Some(&(idx, c)) = iter.peek() {
        if c == '\n' || c == '\r' {
          iter.next();
          end = idx + c.len_utf8();
        } else {
          break;
        }
      }
      chunks.push(&text[start..end]);
      continue;
    }
    // Single leading space attaches to the immediately following word/digit/punct chunk.
    let mut end = start;
    if ch == ' ' {
      iter.next();
      end = start + 1;
      if let Some(&(_, next_ch)) = iter.peek() {
        if next_ch.is_whitespace() {
          while let Some(&(idx, c)) = iter.peek() {
            if c.is_whitespace() && c != '\n' && c != '\r' {
              iter.next();
              end = idx + c.len_utf8();
            } else {
              break;
            }
          }
          chunks.push(&text[start..end]);
          continue;
        }
      } else {
        chunks.push(&text[start..end]);
        break;
      }
    }
    let Some(&(_, lead)) = iter.peek() else {
      break;
    };
    if lead.is_alphabetic() {
      while let Some(&(idx, c)) = iter.peek() {
        if c.is_alphabetic() {
          iter.next();
          end = idx + c.len_utf8();
        } else {
          break;
        }
      }
    } else if lead.is_numeric() {
      while let Some(&(idx, c)) = iter.peek() {
        if c.is_numeric() {
          iter.next();
          end = idx + c.len_utf8();
        } else {
          break;
        }
      }
    } else if lead.is_whitespace() {
      while let Some(&(idx, c)) = iter.peek() {
        if c.is_whitespace() && c != '\n' && c != '\r' {
          iter.next();
          end = idx + c.len_utf8();
        } else {
          break;
        }
      }
    } else {
      while let Some(&(idx, c)) = iter.peek() {
        if !c.is_alphanumeric() && !c.is_whitespace() {
          iter.next();
          end = idx + c.len_utf8();
        } else {
          break;
        }
      }
    }
    chunks.push(&text[start..end]);
  }
  chunks
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn byte_table_is_bijective_and_maps_space_to_gpt2_g_dot() {
    let tbl = byte_to_unicode_table();
    let mut seen = std::collections::HashSet::new();
    for ch in tbl {
      assert!(seen.insert(ch), "duplicate char {ch:?} in byte_to_unicode_table");
    }
    assert_eq!(seen.len(), 256);
    assert_eq!(tbl[b' ' as usize], '\u{0120}'); // 'Ġ'
    assert_eq!(tbl[b'a' as usize], 'a');
  }

  #[test]
  fn bpe_merges_in_priority_order_and_matches_specials_literally() {
    let json = serde_json::json!({
      "model": {
        "type": "BPE",
        "vocab": {
          "a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4,
          "\u{0120}": 5, "\u{0120}a": 6, "\u{0120}ab": 7,
          "<|endoftext|>": 8
        },
        "merges": [
          "a b",
          "ab c",
          "\u{0120} a",
          "\u{0120} ab"
        ]
      },
      "added_tokens": [
        { "id": 8, "content": "<|endoftext|>", "special": true }
      ]
    });
    let tok = ByteLevelBpe::from_tokenizer_json(json.to_string().as_bytes()).unwrap();
    // On " ab" = [Ġ, a, b], rank-0 ("a","b") fires before rank-2 ("Ġ","a") -> [Ġ, ab] -> rank-3 "Ġab" (7).
    assert_eq!(tok.encode("abc ab<|endoftext|>"), vec![4, 7, 8]);
    // On " a" = [Ġ, a], rank-2 ("Ġ","a") fires -> 6.
    assert_eq!(tok.encode(" a"), vec![6]);
    assert_eq!(tok.encode_with_specials("abc", false, true), vec![4, 8]);
  }

  #[test]
  fn bpe_refuses_non_bpe_models() {
    let bad = br#"{"model":{"type":"WordPiece","vocab":{}}}"#;
    assert!(ByteLevelBpe::from_tokenizer_json(bad).is_err());
  }
}
