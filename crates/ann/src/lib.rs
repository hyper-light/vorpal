//! `vorpal-ann` — the semantic search tier (§10), adaptive from a handful of vectors to large
//! corpora (ConfigForN: nothing pre-sized).
//!
//! Three search tiers, chosen per corpus size, every one ending in an **exact rerank** so the
//! final ordering is always computed on full-precision vectors (approximation only affects which
//! candidates are considered, never how they are ranked):
//! - **flat exact** — small corpora: a full scan *is* the fastest correct algorithm;
//! - **flat quantized** — 1-bit sign codes + Hamming pre-filter (u64 popcount) → exact rerank;
//! - **Vamana** — greedy beam search over a robust-pruned graph (seeded, deterministic build)
//!   → exact rerank.
//!
//! Embeddings are **pluggable** ([`Embedder`]); the built-in default is a deterministic,
//! dependency-free *lexical* feature-hashing embedder — honest about what it is (identifier /
//! token similarity, not a neural model). Neural embedders plug in behind the same trait.
//! RaBitQ-grade quantization and IVF sharding are the §10 successors behind the same seams.

#[cfg(test)]
mod fastscan_probe;
pub mod dense;
mod embed;
pub mod encoder;
mod index;
mod ivf;
mod kernels;
pub mod learned;
pub mod muvera;
mod overlay;
pub mod retrofit;
mod qmatrix;
mod quant;
mod scan;
mod vamana;

pub use embed::{
  Embedder, LEXICAL_EMBED_VERSION, LexicalEmbedder, ModelProvenance, is_glue_stopword,
  is_prose_stopword, is_query_function_word, tokenize,
};
pub use index::{AnnConfig, AnnIndex, beam_width};
pub use muvera::MuveraFde;
pub use overlay::AnnOverlay;
pub use quant::SignQuantizer;
pub use scan::exhaustive_semantic;

/// Squared L2 distance. On unit-normalized vectors this orders identically to cosine
/// distance. Explicit SIMD with one fixed rounding tree on every architecture (see
/// `kernels`) — and deliberately the ONE distance tree every caller shares: the
/// exhaustive scan and the search rerank must agree bit-for-bit (the rerank-skip on
/// exhaustive candidates is sound only because both sides call this same function).
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
  kernels::l2_sq(a, b)
}

/// L2-normalize in place (no-op for the zero vector or non-finite overflow). Same fixed-tree
/// kernel discipline — embedding bytes are part of persisted tiers.
pub fn normalize(v: &mut [f32]) {
  let norm = kernels::sum_sq(v).sqrt();
  if norm > 0.0 && norm.is_finite() {
    for x in v.iter_mut() {
      *x /= norm;
    }
  }
}

/// Deterministic xorshift64* — build order and tests must be reproducible (bit-identical
/// rebuilds are part of the §10 acceptance bar), so no ambient randomness anywhere.
#[derive(Clone)]
pub(crate) struct Rng(u64);

impl Rng {
  pub fn new(seed: u64) -> Self {
    Self(seed.max(1))
  }

  pub fn next(&mut self) -> u64 {
    let mut x = self.0;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    self.0 = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
  }

  /// Uniform in `[0, bound)`.
  pub fn below(&mut self, bound: usize) -> usize {
    (self.next() % bound.max(1) as u64) as usize
  }
}

/// Build-phase telemetry, VORPAL_PHASE_TRACE-gated like the pipeline's phase stamps.
pub(crate) fn trace(label: &str) {
  if std::env::var_os("VORPAL_PHASE_TRACE").is_some() {
    eprintln!("[ann] {label}");
  }
}

#[cfg(test)]
mod tests {
  use super::normalize;

  #[test]
  fn normalize_handles_zero_normal_overflow_and_infinite_inputs() {
    let mut zero = [0.0f32; 4];
    normalize(&mut zero);
    assert_eq!(zero, [0.0; 4]);

    let mut normal = [3.0f32, 4.0, 0.0, 0.0];
    normalize(&mut normal);
    assert!((normal[0] - 0.6).abs() < 1e-6);
    assert!((normal[1] - 0.8).abs() < 1e-6);
    assert_eq!(normal[2], 0.0);
    assert_eq!(normal[3], 0.0);

    let mut overflow = [f32::MAX, f32::MAX, 1.0, 0.0];
    let overflow_before = overflow;
    normalize(&mut overflow);
    assert_eq!(overflow, overflow_before);
    assert!(overflow.iter().all(|x| !x.is_nan()));

    let mut infinite = [f32::INFINITY, 1.0, -2.0, 0.0];
    normalize(&mut infinite);
    assert!(infinite[0].is_infinite() && infinite[0].is_sign_positive());
    assert_eq!(infinite[1], 1.0);
    assert_eq!(infinite[2], -2.0);
    assert_eq!(infinite[3], 0.0);
    assert!(infinite.iter().all(|x| !x.is_nan()));
  }
}
