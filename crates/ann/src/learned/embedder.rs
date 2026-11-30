//! The [`Embedder`] adapter over a trained model — what plugs the learned tier into
//! the existing pluggable-embedding seam (tier builds' fill closures, query embedding,
//! the provenance gate). Provenance carries `learned: true`, honestly labeled; the
//! provenance gate invalidates any persisted tier on model change, so a swap can only
//! ever route queries to the exact fallback until a re-warm rebuilds — never mix
//! embedders in one pool.

use std::path::Path;

use crate::embed::{Embedder, ModelProvenance};
use crate::learned::model::LearnedModel;
use crate::learned::persist::ModelView;

/// Semantics version of the learned-static pipeline (tokenization, gram scheme, PPMI
/// knobs, factorization, ABTT/uSIF post-processing). Bumped on ANY semantic change so
/// vectors persisted under older semantics never silently compare against fresh query
/// vectors — the same contract `LEXICAL_EMBED_VERSION` carries for the default.
/// v2: Pantel–Lin PPMI discount, word-only factorization with frequency-weighted gram
/// folding, scale-matched OOV gram averaging, and Block Lanczos SVD.
/// v3: node surfaces incorporate enclosing container + meaningful tree-relative parent directory.
/// v4: field-weighted uSIF pooling + non-demoted primary training + 1-hop call-graph pairs.
/// v5: primary-definition PPMI-SVD training + `AMBIGUOUS` call-graph & doc-sentence
/// co-occurrence pairs + balanced quarter-dyadic field weights (`name 2.0`, `doc 1.5`,
/// `container 1.0`, `parent/basename/tail 0.75`, `signature 0.50`).
pub const LEARNED_EMBED_VERSION: u32 = 5;

/// The two backings of one embedder: the owned in-RAM model (the BUILD side — training
/// just produced it and still has to persist it) and the zero-copy mapped view (the
/// QUERY side — bulk tables stay on the page cache; a kernel-scale model never
/// materializes per open). Both run the SAME generic pipeline, so their bits agree.
enum ModelBacking {
  Owned(Box<LearnedModel>),
  Mapped(Box<ModelView>),
}

/// A trained corpus-derived static embedder (docs/wip/SEMANTIC_TIER.md Tier 1).
pub struct LearnedStaticEmbedder {
  backing: ModelBacking,
  dim: usize,
}

impl LearnedStaticEmbedder {
  pub fn new(model: LearnedModel) -> Self {
    Self {
      dim: model.dim,
      backing: ModelBacking::Owned(Box::new(model)),
    }
  }

  /// Open the persisted model as a zero-copy mapped view (`ModelView::open`: full
  /// `xxh3_128` verification for files `<= 4 MiB`, O(1) structural open without faulting
  /// gigabyte cold pages for larger files). Returns the embedder and sealed checksum.
  pub fn open_mapped(path: &Path) -> Result<(Self, u128), String> {
    let (view, checksum) = ModelView::open(path)?;
    Ok((
      Self {
        dim: view.dim(),
        backing: ModelBacking::Mapped(Box::new(view)),
      },
      checksum,
    ))
  }

  /// Open the persisted model with unconditional full-body `xxh3_128` verification
  /// regardless of file size (`ModelView::open_verified`).
  pub fn open_mapped_verified(path: &Path) -> Result<(Self, u128), String> {
    let (view, checksum) = ModelView::open_verified(path)?;
    Ok((
      Self {
        dim: view.dim(),
        backing: ModelBacking::Mapped(Box::new(view)),
      },
      checksum,
    ))
  }

  /// Embed into a caller-provided buffer — the allocation-free form the tier build's
  /// per-row fill loop uses (millions of rows; a `Vec` per row would be pure churn).
  /// Same pipeline as [`Embedder::embed`], either backing.
  pub fn embed_into(&self, text: &str, out: &mut [f32]) {
    match &self.backing {
      ModelBacking::Owned(model) => model.embed_text(text, out),
      ModelBacking::Mapped(view) => view.embed_text(text, out),
    }
  }

  /// Embed pre-tokenized words directly into `out` without re-tokenizing or allocating.
  pub fn embed_tokens_into<S: AsRef<str>>(&self, tokens: &[S], out: &mut [f32]) {
    match &self.backing {
      ModelBacking::Owned(model) => model.embed_tokens_into(tokens, out),
      ModelBacking::Mapped(view) => view.embed_tokens_into(tokens, out),
    }
  }

  /// Embed field-weighted `(token, weight)` pairs directly into `out` (owned or mapped).
  pub fn embed_weighted_tokens_into<S: AsRef<str>>(
    &self,
    weighted: &[(S, f32)],
    out: &mut [f32],
  ) {
    match &self.backing {
      ModelBacking::Owned(model) => model.embed_weighted_tokens_into(weighted, out),
      ModelBacking::Mapped(view) => view.embed_weighted_tokens_into(weighted, out),
    }
  }

  /// The owned model — present only on the build side (constructed via [`Self::new`]
  /// straight from training); a mapped query-side embedder has no owned model.
  pub fn model(&self) -> Option<&LearnedModel> {
    match &self.backing {
      ModelBacking::Owned(model) => Some(model),
      ModelBacking::Mapped(_) => None,
    }
  }

  /// This model's complete provenance. `dim` is the PIP-chosen dimension — adaptive
  /// per corpus, carried by the model itself and validated by the freshness gate.
  pub fn provenance(&self) -> ModelProvenance {
    ModelProvenance {
      model_id: "learned-static".to_string(),
      dim: self.dim,
      normalization: "l2".to_string(),
      version: LEARNED_EMBED_VERSION,
      learned: true,
    }
  }
}

impl Embedder for LearnedStaticEmbedder {
  fn dim(&self) -> usize {
    self.dim
  }

  fn embed(&self, text: &str) -> Vec<f32> {
    let mut out = vec![0.0f32; self.dim];
    match &self.backing {
      ModelBacking::Owned(model) => model.embed_text(text, &mut out),
      ModelBacking::Mapped(view) => view.embed_text(text, &mut out),
    }
    out
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::learned::model::{TrainResources, tests_support};

  #[test]
  fn adapter_matches_the_model_bitwise_and_labels_itself_learned() {
    let dir = std::env::temp_dir().join(format!("vorpal-embedder-{}", std::process::id()));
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
    let embedder = LearnedStaticEmbedder::new(model);

    let via_trait = embedder.embed("socket buffer alloc");
    let mut direct = vec![0.0f32; dim];
    embedder
      .model()
      .expect("freshly built embedder owns its model")
      .embed_text("socket buffer alloc", &mut direct);
    assert_eq!(
      via_trait.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      direct.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let provenance = embedder.provenance();
    assert!(provenance.learned, "the learned tier must label itself");
    assert_eq!(provenance.model_id, "learned-static");
    assert_eq!(provenance.dim, dim);
    assert_eq!(provenance.normalization, "l2");
    let _ = std::fs::remove_dir_all(&dir);
  }
}
