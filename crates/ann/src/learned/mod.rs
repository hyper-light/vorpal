//! Tier 1 of the semantic plan (docs/wip/SEMANTIC_TIER.md §3 D1, §4 Stage 1): a fully
//! owned, deterministic, corpus-derived static embedding — subword tokenization →
//! definition-window co-occurrence → PPMI → randomized SVD → ABTT → uSIF pooling, with
//! the dimension chosen by the PIP criterion. Every knob is either derived from the
//! ingested corpus, a proven closed form, or a cited literature constant — never a
//! machine-tuned number (the no-magic rule; see each site's citation).
//!
//! Evidence base (§2b of the design doc, primary sources): count-based factorization
//! ties/beats SGNS below ~10⁸ tokens (Sahlgren & Lenci D16-1099; TACL Q15-1016) — the
//! entire corpus range vorpal serves; the TACL 2015 knobs are context-distribution
//! smoothing α = 0.75, NO PMI shift under SVD, small windows, symmetric Σ^p weighting;
//! subword n-grams fix the small-corpus floor and give OOV identifiers compositional
//! vectors (Bojanowski et al., arXiv:1607.04606).
//!
//! This module is pure math over caller-supplied documents: vorpal-index feeds each
//! node's embedded surface (name / signature / basename tokens) as one document, and
//! receives a serializable model. Nothing here touches production search until the
//! tier-selection plumbing wires it in — the lexical default stays byte-identical.

mod cooc;
mod embedder;
mod model;
mod persist;
mod pip;
mod pool;
mod rsvd;
mod spill;
mod subword;

pub use cooc::{CoocCounts, PpmiStream, Vocab, ppmi, ppmi_stream};
pub use embedder::{LEARNED_EMBED_VERSION, LearnedStaticEmbedder};
pub use model::{
  COOC_WINDOW, CrossPairsFn, DIMENSION_CLAMP, GRAM_BUCKET_BOUND, LearnedModel, MIN_COUNT,
  TrainReport, TrainResources,
};
pub use persist::{LEARNED_MODEL_VERSION, ModelView, load_model, model_to_bytes, save_model};
pub use pip::{
  PIP_ALPHA_EXPONENT, PipSelection, estimate_noise_sigma, select_dimension, soft_threshold,
};
pub use pool::{Abtt, SentenceComponents, USIF_COMPONENTS, UsifWeighting, abtt_component_count};
pub use rsvd::{FactorWorkspace, SymmetricCsr, TopEigen, top_symmetric_eigen};
pub use spill::{PairIter, SpillCounter, SpilledCounts, buffer_events_for};
pub use subword::SubwordTokenizer;

/// Stream lowercased tokens using the exact same boundary rules as [`crate::tokenize`]
/// (non-alphanumeric splits + lower/digit-to-Upper camel humps) without per-token heap
/// allocations on ASCII text.
pub fn for_each_token(text: &str, mut visit: impl FnMut(&str)) {
  if text.is_ascii() {
    let bytes = text.as_bytes();
    let mut stack = [0u8; 256];
    let mut start = 0usize;
    let mut in_token = false;
    let mut has_upper = false;
    let mut prev_lower = false;

    let emit_ascii =
      |from: usize, to: usize, upper: bool, stack: &mut [u8; 256], visit: &mut dyn FnMut(&str)| {
        if !upper {
          visit(&text[from..to]);
          return;
        }
        let slice = &bytes[from..to];
        if slice.len() <= stack.len() {
          for (dst, &b) in stack[..slice.len()].iter_mut().zip(slice) {
            *dst = b.to_ascii_lowercase();
          }
          if let Ok(s) = std::str::from_utf8(&stack[..slice.len()]) {
            visit(s);
          }
        } else {
          let mut owned = Vec::with_capacity(slice.len());
          owned.extend(slice.iter().map(|b| b.to_ascii_lowercase()));
          if let Ok(s) = std::str::from_utf8(&owned) {
            visit(s);
          }
        }
      };

    let mut prev_was_slash = false;
    let mut i = 0usize;
    while i < bytes.len() {
      let b = bytes[i];
      if b.is_ascii_alphanumeric() {
        let is_upper = b.is_ascii_uppercase();
        if is_upper && prev_lower && in_token {
          emit_ascii(start, i, has_upper, &mut stack, &mut visit);
          start = i;
          has_upper = true;
        } else if !in_token {
          start = i;
          in_token = true;
          has_upper = is_upper;
        } else {
          has_upper |= is_upper;
        }
        prev_lower = b.is_ascii_lowercase() || b.is_ascii_digit();
        i += 1;
      } else if b == b'/'
        && !prev_was_slash
        && in_token
        && i - start == 1
        && bytes[start].is_ascii_alphabetic()
      {
        // Mirror `crate::tokenize`: join standalone `X/Y` pairs (`I/O`, `R/W`) without merging paths.
        let pair_match = match bytes.get(i + 1) {
          Some(&y) if y.is_ascii_alphabetic() => match bytes.get(i + 2) {
            None => Some(y),
            Some(b'/') => None,
            Some(&after) if after.is_ascii_alphanumeric() => None,
            Some(b'.') if bytes.get(i + 3).is_some_and(u8::is_ascii_alphanumeric) => None,
            Some(_) => Some(y),
          },
          _ => None,
        };
        if let Some(y) = pair_match {
          let pair = [bytes[start].to_ascii_lowercase(), y.to_ascii_lowercase()];
          if let Ok(s) = std::str::from_utf8(&pair) {
            visit(s);
          }
          in_token = false;
          has_upper = false;
          prev_lower = false;
          prev_was_slash = false;
          i += 2;
        } else {
          emit_ascii(start, i, has_upper, &mut stack, &mut visit);
          in_token = false;
          has_upper = false;
          prev_lower = false;
          prev_was_slash = true;
          i += 1;
        }
      } else {
        if in_token {
          emit_ascii(start, i, has_upper, &mut stack, &mut visit);
          in_token = false;
          has_upper = false;
        }
        prev_lower = false;
        prev_was_slash = b == b'/';
        i += 1;
      }
    }
    if in_token {
      emit_ascii(start, bytes.len(), has_upper, &mut stack, &mut visit);
    }
    return;
  }

  let mut current = String::new();
  let mut prev_lower = false;
  let mut prev_was_slash = false;
  let mut iter = text.chars().peekable();
  while let Some(c) = iter.next() {
    if c.is_alphanumeric() {
      if c.is_uppercase() && prev_lower && !current.is_empty() {
        visit(&current);
        current.clear();
      }
      current.extend(c.to_lowercase());
      prev_lower = c.is_lowercase() || c.is_numeric();
    } else if c == '/'
      && !prev_was_slash
      && current.len() == 1
      && current.as_bytes()[0].is_ascii_alphabetic()
    {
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
        visit(&current);
        current.clear();
        prev_lower = false;
        prev_was_slash = false;
      } else {
        visit(&current);
        current.clear();
        prev_lower = false;
        prev_was_slash = true;
      }
    } else {
      if !current.is_empty() {
        visit(&current);
        current.clear();
      }
      prev_lower = false;
      prev_was_slash = c == '/';
    }
  }
  if !current.is_empty() {
    visit(&current);
  }
}

/// Precomputed post-ABTT unit word table + uSIF weights for high-throughput bulk embedding
/// during warm builds (`AnchorStripes::write`, `AnnIndex::build_rows`). Produces bit-identical
/// vectors to [`LearnedModel::embed_tokens_into`] and
/// [`LearnedModel::embed_weighted_tokens_into`] while avoiding repeated ABTT, L2-norm,
/// frequency-map lookup, and per-token string allocation on every row.
pub struct BulkLearnedEmbedder<'a> {
  model: &'a LearnedModel,
  /// Row-major `matrix_words × dim`: `unit(abtt(word_row[w]))`.
  word_unit_vecs: Vec<f32>,
  /// `usif_weight(w)` per matrix word.
  word_usif: Vec<f32>,
  /// `1` when word `w` survived ABTT + L2-normalization, `0` otherwise.
  word_valid: Vec<u8>,
}

impl<'a> BulkLearnedEmbedder<'a> {
  pub fn new(model: &'a LearnedModel) -> Self {
    use rayon::prelude::*;

    let dim = model.dim;
    let matrix_words = model.word_terms.len();
    let mut word_unit_vecs = vec![0.0f32; matrix_words * dim];
    let mut word_usif = vec![0.0f32; matrix_words];
    let mut word_valid = vec![0u8; matrix_words];

    if dim > 0 && matrix_words > 0 {
      word_unit_vecs
        .par_chunks_exact_mut(dim)
        .zip(word_usif.par_iter_mut())
        .zip(word_valid.par_iter_mut())
        .enumerate()
        .for_each(|(wid, ((out, usif), valid))| {
          let src = &model.word_rows[wid * dim..(wid + 1) * dim];
          out.copy_from_slice(src);
          if out.iter().all(|v| *v == 0.0) {
            return;
          }
          model.abtt.apply(out);
          let norm = out
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt();
          if norm <= 0.0 || !norm.is_finite() {
            return;
          }
          let inverse = (1.0 / norm) as f32;
          let freq = model
            .frequencies
            .get(&model.word_terms[wid])
            .copied()
            .unwrap_or(0.0);
          *usif = model.usif.weight(freq) as f32;
          for v in out.iter_mut() {
            *v *= inverse;
          }
          *valid = 1;
        });
    }

    Self {
      model,
      word_unit_vecs,
      word_usif,
      word_valid,
    }
  }

  /// Embed the concatenation of `parts` into `out`, bit-identical to tokenizing each part
  /// and calling [`LearnedModel::embed_tokens_into`].
  pub fn embed_parts_into(&self, parts: &[&str], out: &mut [f32]) {
    let dim = self.model.dim;
    if dim == 0 || out.len() != dim {
      out.fill(0.0);
      return;
    }
    if dim <= DIMENSION_CLAMP.1 {
      let mut token_stack = [0.0f32; DIMENSION_CLAMP.1];
      let mut gram_stack = [0.0f64; DIMENSION_CLAMP.1];
      self.embed_parts_with_scratch(parts, out, &mut token_stack[..dim], &mut gram_stack[..dim]);
    } else {
      let mut token_vec = vec![0.0f32; dim];
      let mut gram_acc = vec![0.0f64; dim];
      self.embed_parts_with_scratch(parts, out, &mut token_vec, &mut gram_acc);
    }
  }

  fn embed_parts_with_scratch(
    &self,
    parts: &[&str],
    out: &mut [f32],
    token_vec: &mut [f32],
    gram_acc: &mut [f64],
  ) {
    let dim = self.model.dim;
    out.fill(0.0);
    let mut total_tokens = 0usize;
    let mut used = 0usize;

    for &part in parts {
      if part.is_empty() {
        continue;
      }
      for_each_token(part, |tok| {
        total_tokens += 1;
        if let Some(&wid) = self.model.word_ids.get(tok) {
          let widx = wid as usize;
          if self.word_valid[widx] != 0 {
            let weight = self.word_usif[widx];
            let unit = &self.word_unit_vecs[widx * dim..(widx + 1) * dim];
            for (slot, &value) in out.iter_mut().zip(unit) {
              *slot += weight * value;
            }
            used += 1;
          }
          return;
        }
        if !self.gram_unit_vector(tok, token_vec, gram_acc) {
          return;
        }
        let freq = self.model.frequencies.get(tok).copied().unwrap_or(0.0);
        let weight = self.model.usif.weight(freq) as f32;
        for (slot, &value) in out.iter_mut().zip(token_vec.iter()) {
          *slot += weight * value;
        }
        used += 1;
      });
    }

    if total_tokens == 0 || used == 0 {
      out.fill(0.0);
      return;
    }
    let inverse = 1.0 / total_tokens.max(1) as f32;
    for value in out.iter_mut() {
      *value *= inverse;
    }
    self.model.sentence.remove(out);
    let norm = out
      .iter()
      .map(|v| (*v as f64) * (*v as f64))
      .sum::<f64>()
      .sqrt();
    if norm > 0.0 && norm.is_finite() {
      let inverse = (1.0 / norm) as f32;
      for value in out.iter_mut() {
        *value *= inverse;
      }
    } else {
      out.fill(0.0);
    }
  }

  /// Out-of-vocabulary `tok` composed from its subword grams into `token_vec`, then
  /// ABTT-projected and L2-normalized. Returns `false` when no gram matched or the result
  /// has no direction.
  fn gram_unit_vector(&self, tok: &str, token_vec: &mut [f32], gram_acc: &mut [f64]) -> bool {
    let dim = self.model.dim;
    gram_acc.fill(0.0);
    let mut matched = 0usize;
    SubwordTokenizer::for_each_gram(tok, |gram| {
      if let Some(slot) = self.model.gram_table.slot(gram) {
        let start = slot as usize * dim;
        if let Some(row) = self.model.gram_rows.get(start..start + dim) {
          matched += 1;
          for (slot_acc, &value) in gram_acc.iter_mut().zip(row) {
            *slot_acc += value as f64;
          }
        }
      }
    });
    if matched == 0 {
      return false;
    }
    let inv = 1.0 / matched as f64;
    for (slot, &sum) in token_vec.iter_mut().zip(gram_acc.iter()) {
      *slot = (sum * inv) as f32;
    }
    if token_vec.iter().all(|v| *v == 0.0) {
      return false;
    }
    self.model.abtt.apply(token_vec);
    let norm = token_vec
      .iter()
      .map(|v| (*v as f64) * (*v as f64))
      .sum::<f64>()
      .sqrt();
    if norm <= 0.0 || !norm.is_finite() {
      return false;
    }
    let inverse = (1.0 / norm) as f32;
    for value in token_vec.iter_mut() {
      *value *= inverse;
    }
    true
  }

  /// Field-weighted embedding of `(text, field_weight, skip_prose_stopwords, max_tokens)`
  /// fields, bit-identical to tokenizing each non-empty field (dropping prose stopwords when
  /// asked, keeping at most `max_tokens` tokens) and calling
  /// [`LearnedModel::embed_weighted_tokens_into`] on the `(token, field_weight)` pairs.
  pub fn embed_weighted_fields_into(&self, fields: &[(&str, f32, bool, usize)], out: &mut [f32]) {
    let dim = self.model.dim;
    if dim == 0 || out.len() != dim {
      out.fill(0.0);
      return;
    }
    if dim <= DIMENSION_CLAMP.1 {
      let mut token_stack = [0.0f32; DIMENSION_CLAMP.1];
      let mut gram_stack = [0.0f64; DIMENSION_CLAMP.1];
      self.embed_weighted_fields_with_scratch(
        fields,
        out,
        &mut token_stack[..dim],
        &mut gram_stack[..dim],
      );
    } else {
      let mut token_vec = vec![0.0f32; dim];
      let mut gram_acc = vec![0.0f64; dim];
      self.embed_weighted_fields_with_scratch(fields, out, &mut token_vec, &mut gram_acc);
    }
  }

  fn embed_weighted_fields_with_scratch(
    &self,
    fields: &[(&str, f32, bool, usize)],
    out: &mut [f32],
    token_vec: &mut [f32],
    gram_acc: &mut [f64],
  ) {
    let dim = self.model.dim;
    out.fill(0.0);
    let mut weight_sum = 0.0f32;
    let mut used = 0usize;
    for &(part, field_w, skip_prose, cap) in fields {
      if part.is_empty() || cap == 0 {
        continue;
      }
      let mut added = 0usize;
      for_each_token(part, |tok| {
        if added >= cap || (skip_prose && crate::is_prose_stopword(tok)) {
          return;
        }
        added += 1;
        if field_w <= 0.0 || !field_w.is_finite() {
          return;
        }
        if let Some(&wid) = self.model.word_ids.get(tok) {
          let widx = wid as usize;
          if self.word_valid[widx] != 0 {
            let weight = field_w * self.word_usif[widx];
            let unit = &self.word_unit_vecs[widx * dim..(widx + 1) * dim];
            for (slot, &value) in out.iter_mut().zip(unit) {
              *slot += weight * value;
            }
            weight_sum += field_w;
            used += 1;
          }
          return;
        }
        if !self.gram_unit_vector(tok, token_vec, gram_acc) {
          return;
        }
        let freq = self.model.frequencies.get(tok).copied().unwrap_or(0.0);
        let weight = field_w * (self.model.usif.weight(freq) as f32);
        for (slot, &value) in out.iter_mut().zip(token_vec.iter()) {
          *slot += weight * value;
        }
        weight_sum += field_w;
        used += 1;
      });
    }
    if used == 0 || weight_sum <= 0.0 {
      out.fill(0.0);
      return;
    }
    let inverse = 1.0 / weight_sum;
    for value in out.iter_mut() {
      *value *= inverse;
    }
    self.model.sentence.remove(out);
    let norm = out
      .iter()
      .map(|v| (*v as f64) * (*v as f64))
      .sum::<f64>()
      .sqrt();
    if norm > 0.0 && norm.is_finite() {
      let inverse = (1.0 / norm) as f32;
      for value in out.iter_mut() {
        *value *= inverse;
      }
    } else {
      out.fill(0.0);
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::learned::model::tests_support;

  #[test]
  fn fast_for_each_token_matches_reference_tokenize_on_all_edge_cases() {
    let long_upper = format!("Alpha{}Beta", "X".repeat(300));
    let long_lower = "a".repeat(300);
    let cases = [
      "",
      "   ___---   ",
      "resolveImportPath_v2",
      "HTTPServer2Config",
      "ONLYCAPS",
      "a__b--c9",
      "socket_alloc_send_skb",
      "a__b--c9 ÎмяȘİx",
      "ΣΊΣΥΦΟΣ dès Straße",
      "CamelCase9NextWord",
      long_upper.as_str(),
      long_lower.as_str(),
    ];
    for text in cases {
      let mut got = Vec::new();
      for_each_token(text, |t| got.push(t.to_string()));
      let want = crate::tokenize(text);
      assert_eq!(got, want, "mismatch for {text:?}");
    }
  }

  #[test]
  fn bulk_learned_embedder_matches_embed_tokens_into_bit_for_bit() {
    let dir = std::env::temp_dir().join(format!("vorpal-bulk-learned-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let resources = TrainResources {
      scratch_dir: dir.clone(),
      page_bytes: 4096,
      arena_chunk_bytes: 64 * 1024,
      progress: |_| {},
    };
    let (model, _) = LearnedModel::train(&tests_support::corpus, 42, &resources).unwrap();
    let dim = model.dim;
    let bulk = BulkLearnedEmbedder::new(&model);

    let samples: [&[&str]; 6] = [
      &["socket", "socket", "fn alloc_buffer(packet)", "net.c"],
      &["sockets", "sockets", "unknown_OOV_symbol", "noise0"],
      &["", "", ""],
      &["resolveImportPath", "mutex_futex", "sched_inode", "vfs.rs"],
      &["noise1", "packet", "BufferAlloc2", "crypto_nonce"],
      &["zzzzzzzz", "yyyyyyyy"],
    ];

    for parts in samples {
      let mut toks = Vec::new();
      for part in parts {
        if !part.is_empty() {
          toks.extend(crate::tokenize(part));
        }
      }
      let mut expected = vec![0.0f32; dim];
      model.embed_tokens_into(&toks, &mut expected);

      let mut got = vec![0.0f32; dim];
      bulk.embed_parts_into(parts, &mut got);

      assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "bit mismatch for parts={parts:?}"
      );
    }

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn bulk_weighted_fields_match_embed_weighted_tokens_into_bit_for_bit() {
    let dir = std::env::temp_dir().join(format!("vorpal-bulk-weighted-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let resources = TrainResources {
      scratch_dir: dir.clone(),
      page_bytes: 4096,
      arena_chunk_bytes: 64 * 1024,
      progress: |_| {},
    };
    let (model, _) = LearnedModel::train(&tests_support::corpus, 42, &resources).unwrap();
    let dim = model.dim;
    let bulk = BulkLearnedEmbedder::new(&model);

    type Field<'a> = (&'a str, f32, bool, usize);
    let samples: [&[Field<'_>]; 6] = [
      &[
        ("alloc_socket", 2.5, false, usize::MAX),
        ("net", 1.0, false, 4),
        ("fn alloc_buffer(packet) -> Socket", 0.75, false, 24),
        ("Allocate the socket buffer for the packet and the queue", 0.75, true, 32),
        ("calls send packet queue mutex futex", 0.30, true, 3),
      ],
      &[("unknown_OOV_symbol", 2.5, false, usize::MAX), ("noise0", 1.2, false, 8)],
      &[("", 2.5, false, usize::MAX), ("", 1.0, false, 4)],
      &[("the of and", 0.75, true, 32), ("zzzzzzzz yyyyyyyy", 0.30, true, 14)],
      &[("resolveImportPath", 2.5, false, 0), ("mutex_futex sched_inode", 1.0, false, 1)],
      &[("socket", 0.0, false, 8), ("packet", f32::NAN, false, 8), ("BufferAlloc2", 1.2, false, 8)],
    ];

    for fields in samples {
      let mut weighted: Vec<(String, f32)> = Vec::new();
      for &(part, weight, skip_prose, cap) in fields {
        if part.is_empty() || cap == 0 {
          continue;
        }
        let mut added = 0usize;
        for tok in crate::tokenize(part) {
          if skip_prose && crate::is_prose_stopword(&tok) {
            continue;
          }
          weighted.push((tok, weight));
          added += 1;
          if added >= cap {
            break;
          }
        }
      }
      let mut expected = vec![0.0f32; dim];
      model.embed_weighted_tokens_into(&weighted, &mut expected);

      let mut got = vec![0.0f32; dim];
      bulk.embed_weighted_fields_into(fields, &mut got);

      assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "bit mismatch for fields={fields:?}"
      );
    }

    let _ = std::fs::remove_dir_all(&dir);
  }
}
