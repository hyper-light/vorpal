//! Vendored code-specialized encoder (semantic-tier Stage 6, owner-waived):
//! CodeRankEmbed (MIT, cornstack/Nomic — 137M-param NomicBert bi-encoder) run
//! through vorpal's OWNED inference: an mmap'd strict safetensors loader, an owned
//! WordPiece pipeline, and an owned forward pass with f64-accumulated deterministic
//! reductions. NEVER a runtime download — the model directory is vendored beside
//! the install and validated at open (config semantics, tensor shapes, tokenizer
//! pipeline all refused if they are not exactly what this implementation
//! reproduces). Correctness is pinned by an independent numpy reference forward
//! and the reference `tokenizers` library's goldens (`tests/encoder.rs`, gated on
//! `VORPAL_CODERANK_DIR` since the 547 MB artifact cannot live in the repo).
//!
//! SCALE LAW (corrected, ENCODER_RESEARCH §0/§6): a forward pass costs ≈ 2 ×
//! 113 M non-embedding params × tokens ≈ 2.7 GFLOP per ~12-token surface, so the
//! FULL kernel (8.9 M definitions) is ≈ 2.4 × 10¹⁶ FLOP — hours at 1 TFLOPS —
//! and this encoder can never be the warm-time embedder for every kernel row.
//! Two shapes coexist: the opt-in QUERY-TIME RERANKER (one prefixed query plus
//! the fused top-K surfaces, fixed-order numerics) and the DOC-SIDE SIDECAR
//! ([`CodeEncoder::embed_batch_with`] under [`GemmPath::Throughput`]): a
//! budget-bounded, in-degree-ordered slice of the definitions embedded at warm
//! time (every definition where the budget covers the corpus) — the
//! candidate-generating channel the reranker cannot be by construction.

mod cache;
mod f16;
mod forward;
/// Compiled on every x86-64 target so the darwin cross-check covers it; the
/// dispatch prefers Accelerate on macOS, where these kernels stay unused.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_os = "macos", allow(dead_code))]
mod gemm_x86;
mod gemm_i4;
mod gemm_i8;
mod gemm_tmac;
#[cfg(feature = "encoder-gpu")]
mod gemm_wgpu;
mod reranker;
mod safetensors;
mod tokenizer;
mod tokenizer_bpe;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use forward::{LayerWeights, ModelWeights};
use gemm_i4::Int4Layer;
use gemm_i8::Int8Layer;
use gemm_tmac::TmacLayer;
pub use f16::{f16_bits_to_f32, f32_to_f16_bits};
pub use forward::{
  AttentionMask, GemmPath, NormKind, NormPlacement, PartialForward, PoolingKind,
  SequenceClassifierHead, TokenBatch, TransformerSpec, bench_gemm, bench_gemm_i4, bench_gemm_tmac,
  forward_batch_cached_prefix, forward_batch_general, l2_normalize, rms_norm, score_pairs,
  score_pairs_cached_prefix, set_throughput_shards, throughput_shards,
};
pub use reranker::CrossEncoder;
pub use tokenizer_bpe::ByteLevelBpe;
pub use gemm_i4::{
  Int4Isa, QuantizedMatrixI4, detect_i4 as int4_kernel, gemm_i4, gemm_i4_under,
  present_i4_kernels as int4_kernels_present,
};
pub use gemm_i8::{
  Int8Isa, QuantizedMatrix, detect as int8_kernel, gemm_i8, gemm_i8_under,
  present_kernels as int8_kernels_present,
};
pub use gemm_tmac::{
  QuantizedMatrixTmac, TmacIsa, detect_tmac, gemm_tmac, gemm_tmac_under, present_tmac_kernels,
};
#[cfg(feature = "encoder-gpu")]
pub use gemm_wgpu::{GpuGemm, Tile, TransferReport};
pub use safetensors::{convert_safetensors_f32_to_f16, safetensors_is_f16};

/// The doc-side execution rung, chosen ONCE per model open (lazily on first
/// doc-side use — the query-side rerank pays nothing).
///
/// Default builds are **100% CPU-only** across Linux, macOS, and Windows:
/// - macOS: Apple Accelerate `cblas_sgemm` (`Throughput`), AMX-backed
/// - x86-64 Linux/Windows: owned AVX-512F / AVX2+FMA (`Throughput`)
/// - ARM64 Linux/Windows (where no vendor BLAS is linked): exact-integer NEON
///   `smmla`/`sdot` (`Int8`), bit-identical across threads and 4× smaller
///
/// Opt-in `encoder-gpu` feature additionally probes a `wgpu` compute device.
pub struct DocSideRung {
  #[cfg(feature = "encoder-gpu")]
  gpu: Option<GpuGemm>,
  cpu_path: GemmPath<'static>,
  refusal: Option<String>,
}

impl DocSideRung {
  fn default_cpu_path() -> GemmPath<'static> {
    if let Ok(override_gemm) = std::env::var("VORPAL_DOC_GEMM") {
      match override_gemm.as_str() {
        "tmac" => return GemmPath::Tmac,
        "int4" => return GemmPath::Int4,
        "int8" => return GemmPath::Int8,
        "f32" | "fixed" => return GemmPath::FixedOrder,
        "throughput" => return GemmPath::Throughput,
        _ => {}
      }
    }
    if GemmPath::throughput_is_native() {
      GemmPath::Throughput
    } else if gemm_i8::detect() != Int8Isa::Portable {
      GemmPath::Int8
    } else {
      GemmPath::FixedOrder
    }
  }

  fn choose(encoder: &CodeEncoder) -> DocSideRung {
    let cpu_path = Self::default_cpu_path();
    #[cfg(feature = "encoder-gpu")]
    {
      if std::env::var_os("VORPAL_ENCODER_GPU").is_some_and(|v| v == "off") {
        return DocSideRung {
          gpu: None,
          cpu_path,
          refusal: Some("disabled by VORPAL_ENCODER_GPU=off".to_string()),
        };
      }
      match Self::open_gpu(encoder) {
        Ok(gpu) => DocSideRung { gpu: Some(gpu), cpu_path, refusal: None },
        Err(reason) => DocSideRung { gpu: None, cpu_path, refusal: Some(reason) },
      }
    }
    #[cfg(not(feature = "encoder-gpu"))]
    {
      let _ = encoder;
      DocSideRung {
        cpu_path,
        refusal: Some("cpu-only build".to_string()),
      }
    }
  }

  /// Open the device and make every layer matrix resident (≈453 MB for
  /// CodeRankEmbed — once per open, never per batch).
  #[cfg(feature = "encoder-gpu")]
  fn open_gpu(encoder: &CodeEncoder) -> Result<GpuGemm, String> {
    encoder.open_gpu_with(None)
  }

  /// The GEMM path the fill should run under right now.
  pub fn path(&self) -> GemmPath<'_> {
    #[cfg(feature = "encoder-gpu")]
    if let Some(gpu) = &self.gpu {
      return GemmPath::Gpu(gpu);
    }
    self.cpu_path
  }

  /// The GPU handle when that rung was chosen (retired or not).
  #[cfg(feature = "encoder-gpu")]
  pub fn gpu(&self) -> Option<&GpuGemm> {
    self.gpu.as_ref()
  }

  /// Why the GPU rung was not chosen, when it was not.
  pub fn refusal(&self) -> Option<&str> {
    self.refusal.as_deref()
  }

  /// Provenance label for the sidecar record.
  pub fn label(&self) -> String {
    let cpu = self.cpu_path.label();
    #[cfg(feature = "encoder-gpu")]
    if let Some(gpu) = &self.gpu {
      return match gpu.fault() {
        Some(fault) => format!("{}→{cpu} ({fault})", gpu.label()),
        None => gpu.label().to_string(),
      };
    }
    match &self.refusal {
      Some(reason) => format!("{cpu} ({reason})"),
      None => cpu.to_string(),
    }
  }
}

/// One GEMM's shape: `(dim_in, weight [rows_out][dim_in], rows_out)`.
pub type GemmShape<'a> = (usize, &'a [f32], usize);

/// The task instruction the model card requires on every QUERY (verbatim;
/// documents embed without it).
pub const QUERY_PREFIX: &str = "Represent this query for searching relevant code: ";

pub struct CodeEncoder {
  weights: safetensors::SafeTensors,
  tokenizer: tokenizer::WordPiece,
  dim: usize,
  heads: usize,
  layers: usize,
  inner: usize,
  layer_norm_eps: f64,
  rotary_base: f64,
  vocab_rows: usize,
  max_positions: usize,
  /// `model.safetensors` — for the build-time full-content digest.
  weights_path: PathBuf,
  /// See [`CodeEncoder::model_identity`].
  identity: u128,
  /// The doc-side ladder, chosen on first use (see [`DocSideRung`]).
  rung: OnceLock<DocSideRung>,
  /// The int8 projections, quantized at the first [`GemmPath::Int8`] embed (or loaded
  /// zero-copy via mmap from `model.vorpal.q8.<isa>.bin`, ~127 MB on `i8mm`).
  int8: OnceLock<Result<Vec<Int8Layer>, String>>,
  /// The group-32 int4 projections, quantized at the first [`GemmPath::Int4`]
  /// embed (≈64 MB beside the mapped weights); an error there is stable.
  int4: OnceLock<Result<Vec<Int4Layer>, String>>,
  /// QuIP# 2-bit `T-MAC` LUT projections (~32 MB beside the mapped weights).
  tmac: OnceLock<Result<Vec<TmacLayer>, String>>,
}

impl CodeEncoder {
  /// Open a vendored model directory (`model.safetensors` + `tokenizer.json` +
  /// `config.json`). Every architecture constant is READ from the model's own
  /// config; any semantics this implementation does not reproduce (pre-norm, RMS
  /// norm, interleaved or partial rotary, biased projections, causal masking) is
  /// a typed refusal — never a silently different forward pass.
  pub fn open(model_dir: &Path) -> Result<CodeEncoder, String> {
    let config_bytes = std::fs::read(model_dir.join("config.json"))
      .map_err(|e| format!("config.json: {e}"))?;
    let config: serde_json::Value =
      serde_json::from_slice(&config_bytes).map_err(|e| format!("config.json parse: {e}"))?;
    let number = |key: &str| -> Result<usize, String> {
      config
        .get(key)
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("config.json: missing numeric {key}"))
    };
    let float = |key: &str| -> Result<f64, String> {
      config
        .get(key)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("config.json: missing float {key}"))
    };
    let expect_str = |key: &str, want: &str| -> Result<(), String> {
      if config.get(key).and_then(|v| v.as_str()) == Some(want) {
        Ok(())
      } else {
        Err(format!("config.json: {key} must be {want:?} for this implementation"))
      }
    };
    let refuse_true = |key: &str| -> Result<(), String> {
      if config.get(key).and_then(|v| v.as_bool()) == Some(true) {
        Err(format!("config.json: {key}=true is not a semantics this implementation reproduces"))
      } else {
        Ok(())
      }
    };
    expect_str("model_type", "nomic_bert")?;
    expect_str("activation_function", "swiglu")?;
    refuse_true("prenorm")?;
    refuse_true("causal")?;
    refuse_true("use_rms_norm")?;
    refuse_true("rotary_emb_interleaved")?;
    refuse_true("qkv_proj_bias")?;
    refuse_true("mlp_fc1_bias")?;
    refuse_true("mlp_fc2_bias")?;
    if float("rotary_emb_fraction")? != 1.0 {
      return Err("config.json: partial rotary fraction is not reproduced here".to_string());
    }
    let (dim, heads, layers, inner) =
      (number("n_embd")?, number("n_head")?, number("n_layer")?, number("n_inner")?);
    let vocab_rows = number("vocab_size")?;
    let max_positions = number("max_trained_positions")?;
    if max_positions < 4 {
      return Err("config.json: degenerate position budget".to_string());
    }
    let tokenizer_bytes = std::fs::read(model_dir.join("tokenizer.json"))
      .map_err(|e| format!("tokenizer.json: {e}"))?;
    let tokenizer = tokenizer::WordPiece::from_tokenizer_json(&tokenizer_bytes)?;
    let weights_path = model_dir.join("model.safetensors");
    let weights = safetensors::SafeTensors::open(&weights_path)?;
    let identity = {
      // Structural identity: the safetensors header (tensor table: names, dtypes,
      // shapes, offsets) + file length + config + tokenizer bytes — everything
      // that decides WHAT this forward computes short of the weight values
      // themselves (whose full digest is build-time evidence, see
      // `weights_content_digest`). Cheap enough for every open.
      let mut hasher = xxhash_rust::xxh3::Xxh3::new();
      let (header, file_len) = safetensors::header_bytes(&weights_path)?;
      hasher.update(&header);
      hasher.update(&file_len.to_le_bytes());
      hasher.update(&config_bytes);
      hasher.update(&tokenizer_bytes);
      hasher.digest128()
    };
    let encoder = CodeEncoder {
      weights,
      tokenizer,
      dim,
      heads,
      layers,
      inner,
      layer_norm_eps: float("layer_norm_epsilon")?,
      rotary_base: float("rotary_emb_base")?,
      vocab_rows,
      max_positions,
      weights_path,
      identity,
      rung: OnceLock::new(),
      int8: OnceLock::new(),
      int4: OnceLock::new(),
      tmac: OnceLock::new(),
    };
    // Fail at open, not first embed: every tensor must exist with its exact shape.
    encoder.model_weights(None, None, None)?;
    Ok(encoder)
  }

  /// The int8 projections (module doc of `gemm_i8`): loads zero-copy via mmap from
  /// `model.vorpal.q8.<isa>.bin` when coherent (<0.3 ms CLI startup), else quantizes
  /// compactly in parallel (`~127 MB` on `i8mm` — dropping redundant unpacked copies)
  /// and atomically persists the cache beside `model.safetensors` when writable.
  fn int8_layers(&self) -> Result<&[Int8Layer], String> {
    let built = self.int8.get_or_init(|| {
      let cache_path = self.weights_path.with_file_name(gemm_i8::int8_cache_filename());
      if let Some(loaded) =
        gemm_i8::load_int8_cache(&cache_path, self.identity, self.layers, self.dim, self.inner)
      {
        return Ok(loaded);
      }
      let weights = self.model_weights(None, None, None)?;
      let (dim, inner) = (self.dim, self.inner);
      let layers = weights
        .layers
        .iter()
        .map(|layer| {
          Ok(Int8Layer {
            wqkv: QuantizedMatrix::quantize_compact(layer.wqkv, 3 * dim, dim)?,
            out_proj: QuantizedMatrix::quantize_compact(layer.out_proj, dim, dim)?,
            fc11: QuantizedMatrix::quantize_compact(layer.fc11, inner, dim)?,
            fc12: QuantizedMatrix::quantize_compact(layer.fc12, inner, dim)?,
            fc2: QuantizedMatrix::quantize_compact(layer.fc2, dim, inner)?,
          })
        })
        .collect::<Result<Vec<_>, String>>()?;
      let _ = gemm_i8::save_int8_cache(&cache_path, self.identity, dim, inner, &layers);
      Ok(layers)
    });
    built.as_deref().map_err(Clone::clone)
  }

  /// Bytes the int8 projections hold once built (0 before the first `Int8` embed).
  pub fn int8_bytes(&self) -> usize {
    self.int8.get().and_then(|r| r.as_ref().ok()).map_or(0, |layers| layers.iter().map(Int8Layer::bytes).sum())
  }

  /// The group-32 int4 projections (`gemm_i4`), quantized once per handle at
  /// first use — rows in parallel; ~64 MB for CodeRankEmbed-137M.
  fn int4_layers(&self) -> Result<&[Int4Layer], String> {
    let built = self.int4.get_or_init(|| {
      let weights = self.model_weights(None, None, None)?;
      let (dim, inner) = (self.dim, self.inner);
      weights
        .layers
        .iter()
        .map(|layer| {
          Ok(Int4Layer {
            wqkv: QuantizedMatrixI4::quantize(layer.wqkv, 3 * dim, dim)?,
            out_proj: QuantizedMatrixI4::quantize(layer.out_proj, dim, dim)?,
            fc11: QuantizedMatrixI4::quantize(layer.fc11, inner, dim)?,
            fc12: QuantizedMatrixI4::quantize(layer.fc12, inner, dim)?,
            fc2: QuantizedMatrixI4::quantize(layer.fc2, dim, inner)?,
          })
        })
        .collect::<Result<Vec<_>, String>>()
    });
    built.as_deref().map_err(Clone::clone)
  }

  /// Bytes the group-32 int4 projections hold once built (0 before the first `Int4` embed).
  pub fn int4_bytes(&self) -> usize {
    self.int4.get().and_then(|r| r.as_ref().ok()).map_or(0, |layers| layers.iter().map(Int4Layer::bytes).sum())
  }

  /// QuIP# 2-bit `T-MAC` LUT projections (~32 MB total for 137M params).
  fn tmac_layers(&self) -> Result<&[TmacLayer], String> {
    let built = self.tmac.get_or_init(|| {
      let weights = self.model_weights(None, None, None)?;
      let (dim, inner) = (self.dim, self.inner);
      weights
        .layers
        .iter()
        .map(|layer| {
          Ok(TmacLayer {
            wqkv: QuantizedMatrixTmac::quantize(layer.wqkv, 3 * dim, dim)?,
            out_proj: QuantizedMatrixTmac::quantize(layer.out_proj, dim, dim)?,
            fc11: QuantizedMatrixTmac::quantize(layer.fc11, inner, dim)?,
            fc12: QuantizedMatrixTmac::quantize(layer.fc12, inner, dim)?,
            fc2: QuantizedMatrixTmac::quantize(layer.fc2, dim, inner)?,
          })
        })
        .collect::<Result<Vec<_>, String>>()
    });
    built.as_deref().map_err(Clone::clone)
  }

  /// Bytes the QuIP# 2-bit `T-MAC` projections hold once built.
  pub fn tmac_bytes(&self) -> usize {
    self.tmac.get().and_then(|r| r.as_ref().ok()).map_or(0, |layers| layers.iter().map(TmacLayer::bytes).sum())
  }

  fn model_weights<'a>(
    &'a self,
    int8: Option<&'a [Int8Layer]>,
    int4: Option<&'a [Int4Layer]>,
    tmac: Option<&'a [TmacLayer]>,
  ) -> Result<ModelWeights<'a>, String> {
    let mut layers = Vec::with_capacity(self.layers);
    for layer in 0..self.layers {
      let prefix = format!("encoder.layers.{layer}.");
      layers.push(LayerWeights {
        int8: int8.and_then(|layers| layers.get(layer)),
        int4: int4.and_then(|layers| layers.get(layer)),
        tmac: tmac.and_then(|layers| layers.get(layer)),
        wqkv: self
          .weights
          .matrix(&format!("{prefix}attn.Wqkv.weight"), 3 * self.dim, self.dim)?,
        out_proj: self
          .weights
          .matrix(&format!("{prefix}attn.out_proj.weight"), self.dim, self.dim)?,
        norm1_weight: self.weights.vector(&format!("{prefix}norm1.weight"), self.dim)?,
        norm1_bias: self.weights.vector(&format!("{prefix}norm1.bias"), self.dim)?,
        norm2_weight: self.weights.vector(&format!("{prefix}norm2.weight"), self.dim)?,
        norm2_bias: self.weights.vector(&format!("{prefix}norm2.bias"), self.dim)?,
        fc11: self
          .weights
          .matrix(&format!("{prefix}mlp.fc11.weight"), self.inner, self.dim)?,
        fc12: self
          .weights
          .matrix(&format!("{prefix}mlp.fc12.weight"), self.inner, self.dim)?,
        fc2: self
          .weights
          .matrix(&format!("{prefix}mlp.fc2.weight"), self.dim, self.inner)?,
      });
    }
    let token_type = self
      .weights
      .matrix("embeddings.token_type_embeddings.weight", 2, self.dim)?;
    Ok(ModelWeights {
      word_embeddings: self.weights.matrix(
        "embeddings.word_embeddings.weight",
        self.vocab_rows,
        self.dim,
      )?,
      token_type_row0: &token_type[..self.dim],
      emb_ln_weight: self.weights.vector("emb_ln.weight", self.dim)?,
      emb_ln_bias: self.weights.vector("emb_ln.bias", self.dim)?,
      layers,
      dim: self.dim,
      heads: self.heads,
      inner: self.inner,
      layer_norm_eps: self.layer_norm_eps,
      rotary_base: self.rotary_base,
      vocab_rows: self.vocab_rows,
    })
  }

  pub fn dim(&self) -> usize {
    self.dim
  }

  /// The doc-side device ladder for this open — chosen on the first call
  /// (device open + weight residency, ≈ the model's size in bytes), then fixed
  /// for the encoder's life. The sidecar fill's entry point.
  pub fn doc_side_rung(&self) -> &DocSideRung {
    self.rung.get_or_init(|| DocSideRung::choose(self))
  }

  /// A GPU rung for THIS model outside the ladder — the device opened (the
  /// derived tile, or an explicit one: the bench sweep's seam) and every layer
  /// matrix made resident. The gated GPU oracles and `sweep_encoder` use it;
  /// the fill goes through [`CodeEncoder::doc_side_rung`].
  #[cfg(feature = "encoder-gpu")]
  pub fn open_gpu_with(&self, tile: Option<Tile>) -> Result<GpuGemm, String> {
    let mut gpu = GpuGemm::open_with(&[self.dim, self.inner], tile)?;
    let weights = self.model_weights(None, None, None)?;
    for layer in &weights.layers {
      for matrix in [layer.wqkv, layer.out_proj, layer.fc11, layer.fc12, layer.fc2] {
        gpu.make_resident(matrix)?;
      }
    }
    Ok(gpu)
  }

  /// The six GEMM shapes of one layer as `(dim_in, weight, rows_out)` — the
  /// bench's dispatch-only ceiling walks them with the resident weights.
  pub fn layer_gemm_shapes(&self, layer: usize) -> Result<Vec<GemmShape<'_>>, String> {
    let weights = self.model_weights(None, None, None)?;
    let layer = weights
      .layers
      .get(layer)
      .ok_or_else(|| format!("encoder: layer {layer} of {}", weights.layers.len()))?;
    Ok(vec![
      (self.dim, layer.wqkv, 3 * self.dim),
      (self.dim, layer.out_proj, self.dim),
      (self.dim, layer.fc11, self.inner),
      (self.dim, layer.fc12, self.inner),
      (self.inner, layer.fc2, self.dim),
    ])
  }

  /// Encoder depth (layers) — the bench scales one layer's shapes by it.
  pub fn layers(&self) -> usize {
    self.layers
  }

  /// Structural model identity (header table + length + config + tokenizer
  /// bytes; xxh3-128) — the sidecar's freshness key against the model a handle
  /// actually opened. Two installs of the pinned weights agree; any config,
  /// tokenizer, dtype, or shape change disagrees. Equal-shaped weight edits are
  /// caught only by [`CodeEncoder::weights_content_digest`], recorded at build.
  pub fn model_identity(&self) -> u128 {
    self.identity
  }

  /// xxh3-128 over the FULL `model.safetensors` bytes — build-time provenance
  /// evidence (one streamed pass over the ~547 MB file; never on a query path).
  pub fn weights_content_digest(&self) -> Result<u128, String> {
    let mut file = std::fs::File::open(&self.weights_path)
      .map_err(|e| format!("weights {}: {e}", self.weights_path.display()))?;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
      let read = std::io::Read::read(&mut file, &mut buffer)
        .map_err(|e| format!("reading {}: {e}", self.weights_path.display()))?;
      if read == 0 {
        break;
      }
      hasher.update(&buffer[..read]);
    }
    Ok(hasher.digest128())
  }

  /// Non-embedding parameter count — the per-token FLOP law's coefficient
  /// (forward ≈ 2 × this × tokens): per layer 4·d² (qkv, out) + 3·d·inner
  /// (fc11, fc12, fc2); LayerNorm/attention terms are below 1% and omitted.
  pub fn non_embedding_params(&self) -> usize {
    self.layers * (4 * self.dim * self.dim + 3 * self.dim * self.inner)
  }

  /// Token count of `text` as the forward will see it (template + clamp).
  pub fn sequence_len(&self, text: &str) -> usize {
    self.clamped_ids(text).len()
  }

  /// The tokenizer's ids for `text` — exposed for the reference-parity oracle.
  pub fn token_ids(&self, text: &str) -> Vec<u32> {
    self.tokenizer.encode(text)
  }

  /// Token ids clamped to the trained position budget: tail-truncate but keep
  /// the `[SEP]` terminator the template requires — a safety clamp far above the
  /// reranker's working regime.
  fn clamped_ids(&self, text: &str) -> Vec<u32> {
    let mut ids = self.tokenizer.encode(text);
    if ids.len() > self.max_positions {
      let sep = ids.last().copied().unwrap_or(0);
      ids.truncate(self.max_positions - 1);
      ids.push(sep);
    }
    ids
  }

  /// CLS embedding BEFORE normalization — the reference-parity surface.
  pub fn embed_raw(&self, text: &str) -> Result<Vec<f32>, String> {
    forward::forward(&self.model_weights(None, None, None)?, &self.clamped_ids(text))
  }

  /// Query-side GEMM path: defaults to group-32 `Int8` (`Q8_0`, 0.9977 cosine
  /// parity, 4–5× faster than fixed-order FP32, bit-identical across OSes/ISAs/
  /// threads) whenever a SIMD int8 kernel is present, else `FixedOrder`.
  /// Overridable via `VORPAL_QUERY_GEMM=int8|tmac|int4|mixed48|throughput|f32` for A/B sweeps.
  pub fn query_gemm_path(&self) -> GemmPath<'static> {
    if let Ok(mode) = std::env::var("VORPAL_QUERY_GEMM") {
      match mode.as_str() {
        "tmac" => return GemmPath::Tmac,
        "mixed48" => return GemmPath::Mixed48,
        "int8" => return GemmPath::Int8,
        "int4" => return GemmPath::Int4,
        "throughput" => return GemmPath::Throughput,
        "f32" | "fixed" => return GemmPath::FixedOrder,
        _ => {}
      }
    }
    if gemm_i8::detect() != Int8Isa::Portable {
      GemmPath::Int8
    } else {
      GemmPath::FixedOrder
    }
  }

  fn weights_for_path<'a>(&'a self, path: GemmPath<'_>) -> Result<ModelWeights<'a>, String> {
    let int8 = match path {
      GemmPath::Int8 | GemmPath::Mixed48 => Some(self.int8_layers()?),
      _ => None,
    };
    let int4 = match path {
      GemmPath::Int4 | GemmPath::Mixed48 => Some(self.int4_layers()?),
      _ => None,
    };
    let tmac = match path {
      GemmPath::Tmac => Some(self.tmac_layers()?),
      _ => None,
    };
    self.model_weights(int8, int4, tmac)
  }

  /// L2-normalized embeddings for a BATCH of texts in ONE forward pass (the
  /// reranker's shape — every GEMM runs at full width over the concatenated token
  /// matrix). Per-text results are bitwise identical to [`Self::embed`], pinned
  /// by the gated batch oracle.
  pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
    self.embed_batch_with(texts, GemmPath::FixedOrder)
  }

  /// [`Self::embed_batch`] under a selected GEMM path. `Throughput` is the
  /// doc-side sidecar's entry (module doc): same tokenization, same forward,
  /// only the six GEMMs' summation order differs — parity pinned by the gated
  /// oracle (cosine ≥ 0.9999 vs `FixedOrder` on the goldens). `Int8` / `Int4` /
  /// `Mixed48` / `Tmac` swap the GEMMs for exact-integer quantized forms (weights
  /// quantized lazily at first use, bit-identical across OSes and thread counts).
  pub fn embed_batch_with(&self, texts: &[&str], path: GemmPath<'_>) -> Result<Vec<Vec<f32>>, String> {
    let sequences: Vec<Vec<u32>> = texts.iter().map(|text| self.clamped_ids(text)).collect();
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    let weights = self.weights_for_path(path)?;
    let mut rows = forward::forward_batch_with(&weights, &borrowed, path)?;
    for row in &mut rows {
      l2_normalize(row);
    }
    Ok(rows)
  }

  /// Single-pass multi-checkpoint `(checkpoint_cls_per_layer, full_cls)` normalized embeddings
  /// (zero extra FLOPs over a single full forward — used to analytically select the fastest
  /// conformal early-exit depth `l* ∈ {L/3, L/2, 2L/3}` at warm time).
  #[allow(clippy::type_complexity)]
  pub fn embed_batch_checkpoints_and_full(
    &self,
    texts: &[&str],
    checkpoints: &[usize],
    path: GemmPath<'_>,
  ) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>), String> {
    let sequences: Vec<Vec<u32>> = texts.iter().map(|text| self.clamped_ids(text)).collect();
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    let weights = self.weights_for_path(path)?;
    let (mut snaps, mut full) =
      forward::forward_batch_checkpoints_and_full(&weights, &borrowed, checkpoints, path)?;
    for snap in &mut snaps {
      for row in snap {
        l2_normalize(row);
      }
    }
    for row in &mut full {
      l2_normalize(row);
    }
    Ok((snaps, full))
  }

  /// Single-pass `(layer_k_cls, full_cls)` normalized embeddings (used at warm time to
  /// fit the Conformal Layer-4 Early-Exit Ridge probe and split-conformal quantile).
  #[allow(clippy::type_complexity)]
  pub fn embed_batch_prefix_and_full(
    &self,
    texts: &[&str],
    stop_layer: usize,
    path: GemmPath<'_>,
  ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
    let sequences: Vec<Vec<u32>> = texts.iter().map(|text| self.clamped_ids(text)).collect();
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    let weights = self.weights_for_path(path)?;
    let (mut mid, mut full) =
      forward::forward_batch_prefix_and_full(&weights, &borrowed, stop_layer, path)?;
    for row in &mut mid {
      l2_normalize(row);
    }
    for row in &mut full {
      l2_normalize(row);
    }
    Ok((mid, full))
  }

  /// Run Layers `0..stop_layer` on `texts` and return a [`PartialForward`] with
  /// L2-normalized `intermediate_cls` vectors for Conformal Early Exit pruning.
  pub fn embed_batch_prefix(
    &self,
    texts: &[&str],
    stop_layer: usize,
    path: GemmPath<'_>,
  ) -> Result<PartialForward, String> {
    let sequences: Vec<Vec<u32>> = texts.iter().map(|text| self.clamped_ids(text)).collect();
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    let weights = self.weights_for_path(path)?;
    let mut partial = forward::forward_batch_prefix(&weights, &borrowed, stop_layer, path)?;
    for row in &mut partial.intermediate_cls {
      l2_normalize(row);
    }
    Ok(partial)
  }

  /// Continue Layers `stop_layer..layers` ONLY on `survivors` from a [`PartialForward`],
  /// returning L2-normalized Layer-12 embeddings **bit-identical** to `embed_batch_with`.
  pub fn embed_batch_suffix(
    &self,
    partial: &PartialForward,
    survivors: &[usize],
    path: GemmPath<'_>,
  ) -> Result<Vec<Vec<f32>>, String> {
    let weights = self.weights_for_path(path)?;
    let mut rows = forward::forward_batch_suffix(&weights, partial, survivors, path)?;
    for row in &mut rows {
      l2_normalize(row);
    }
    Ok(rows)
  }

  /// Like [`Self::embed_batch_with`], also returning per-text L2-normalized
  /// content token vectors from the same single forward pass for ColBERT MaxSim
  /// late-interaction scoring.
  pub fn embed_batch_with_tokens(
    &self,
    texts: &[&str],
    path: GemmPath<'_>,
  ) -> Result<TokenBatch, String> {
    let sequences: Vec<Vec<u32>> = texts.iter().map(|text| self.clamped_ids(text)).collect();
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    let weights = self.weights_for_path(path)?;
    let (mut cls_rows, token_rows) = forward::forward_batch_with_tokens(&weights, &borrowed, path)?;
    for row in &mut cls_rows {
      l2_normalize(row);
    }
    Ok((cls_rows, token_rows))
  }

  /// L2-normalized document embedding (cosine-ready).
  pub fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
    let mut cls = self.embed_raw(text)?;
    l2_normalize(&mut cls);
    Ok(cls)
  }

  /// L2-normalized QUERY embedding — the model card's required task prefix applied.
  pub fn embed_query(&self, query: &str) -> Result<Vec<f32>, String> {
    self.embed(&format!("{QUERY_PREFIX}{query}"))
  }

  /// L2-normalized QUERY embedding under an explicit [`GemmPath`].
  pub fn embed_query_with(&self, query: &str, path: GemmPath<'_>) -> Result<Vec<f32>, String> {
    let prefixed = format!("{QUERY_PREFIX}{query}");
    let mut rows = self.embed_batch_with(&[prefixed.as_str()], path)?;
    rows
      .pop()
      .ok_or_else(|| "encoder: query batch returned no row (invariant)".to_string())
  }
}
