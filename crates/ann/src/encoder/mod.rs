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
mod gemm_sme2;
mod gemm_tmac;
#[cfg(feature = "encoder-gpu")]
mod gemm_wgpu;
mod reranker;
mod safetensors;
mod tokenizer;
mod tokenizer_bpe;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rayon::prelude::*;

use forward::{LayerWeights, ModelWeights, WeightMatrix, WordEmbeddings};
use gemm_i4::Int4Layer;
use gemm_i8::Int8Layer;
use gemm_tmac::TmacLayer;
pub use f16::{f16_bits_to_f32, f32_to_f16_bits};
pub use forward::{
  AttentionMask, GemmPath, NormKind, NormPlacement, PartialForward, PoolingKind,
  SequenceClassifierHead, TokenBatch, TransformerSpec, bench_gemm, bench_gemm_i4, bench_gemm_tmac,
  forward_batch_cached_prefix, forward_batch_general, l2_normalize, release_thread_scratch,
  rms_norm, score_pairs, score_pairs_cached_prefix, set_throughput_shards, throughput_shards,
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
#[cfg(vorpal_has_sme2)]
pub use gemm_sme2::{W8MatrixRef, gemm_w8a8_sme2};
pub use gemm_tmac::{
  QuantizedMatrixTmac, TmacIsa, detect_tmac, gemm_tmac, gemm_tmac_under, present_tmac_kernels,
};
#[cfg(feature = "encoder-gpu")]
pub use gemm_wgpu::{GpuGemm, Tile, TransferReport};
pub use safetensors::{SafeTensorDtype, SafeTensors, convert_safetensors_f32_to_f16, safetensors_is_f16};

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
/// Single-pass multi-checkpoint `(checkpoint_cls_per_layer, full_cls)` embeddings.
pub type CheckpointBatch = (Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>);
/// Single-pass `(layer_k_cls, full_cls)` embeddings.
pub type PrefixFullBatch = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// The task instruction the model card requires on every QUERY (verbatim;
/// documents embed without it).
pub const QUERY_PREFIX: &str = "Represent this query for searching relevant code: ";

struct SmallLayerNorms {
  norm1_weight: Vec<f32>,
  norm1_bias: Vec<f32>,
  norm2_weight: Vec<f32>,
  norm2_bias: Vec<f32>,
}

/// Tiny non-GEMM F32 vectors (~153 KB total for 12 layers × 768 dim) decoded once
/// from an F16 safetensors file so quantized paths (`Int8`, `Int4`, `Mixed48`, `Tmac`)
/// serve straight from mmap without ever materializing the 548 MB F32 arena.
struct SmallEncoderWeights {
  token_type_row0: Vec<f32>,
  emb_ln_weight: Vec<f32>,
  emb_ln_bias: Vec<f32>,
  layers: Vec<SmallLayerNorms>,
}

pub struct CodeEncoder {
  weights: safetensors::SafeTensors,
  /// Populated ONLY for F16 safetensors (~153 KB); `None` for F32 (zero-copy mmap).
  small_f32: Option<SmallEncoderWeights>,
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
    let tok_digest = xxhash_rust::xxh3::xxh3_128(&tokenizer_bytes);
    let tokenizer = tokenizer::WordPiece::open_cached(model_dir, &tokenizer_bytes, tok_digest)?;
    let weights_path = model_dir.join("model.safetensors");
    let weights = safetensors::SafeTensors::open(&weights_path)?;
    let identity = {
      // Structural identity: the safetensors header (tensor table: names, dtypes,
      // shapes, offsets) + file length + config + tokenizer bytes — everything
      // that decides WHAT this forward computes short of the weight values
      // themselves (whose full digest is build-time evidence, see
      // `weights_content_digest`). Reuses the mapped safetensors header directly.
      let mut hasher = xxhash_rust::xxh3::Xxh3::new();
      let (header, file_len) = weights.header_slice();
      hasher.update(header);
      hasher.update(&file_len.to_le_bytes());
      hasher.update(&config_bytes);
      hasher.update(&tokenizer_bytes);
      hasher.digest128()
    };
    let mut encoder = CodeEncoder {
      weights,
      small_f32: None,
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
    // Fail at open, not first embed: every tensor must exist with its exact shape
    // (header-only check — zero bulk data-page faults and zero 548 MB F32 upconversion!).
    encoder.validate_tensors()?;
    if encoder.weights.is_f16() {
      encoder.small_f32 = Some(encoder.load_or_decode_small_f32_weights()?);
    }
    Ok(encoder)
  }

  /// Validate every required NomicBert tensor exists with its exact shape without
  /// materializing or paging any bulk weight tensor.
  fn validate_tensors(&self) -> Result<(), String> {
    self
      .weights
      .check_matrix("embeddings.word_embeddings.weight", self.vocab_rows, self.dim)?;
    self
      .weights
      .check_matrix("embeddings.token_type_embeddings.weight", 2, self.dim)?;
    self.weights.check_vector("emb_ln.weight", self.dim)?;
    self.weights.check_vector("emb_ln.bias", self.dim)?;
    for layer in 0..self.layers {
      let prefix = format!("encoder.layers.{layer}.");
      self
        .weights
        .check_matrix(&format!("{prefix}attn.Wqkv.weight"), 3 * self.dim, self.dim)?;
      self
        .weights
        .check_matrix(&format!("{prefix}attn.out_proj.weight"), self.dim, self.dim)?;
      self
        .weights
        .check_vector(&format!("{prefix}norm1.weight"), self.dim)?;
      self
        .weights
        .check_vector(&format!("{prefix}norm1.bias"), self.dim)?;
      self
        .weights
        .check_vector(&format!("{prefix}norm2.weight"), self.dim)?;
      self
        .weights
        .check_vector(&format!("{prefix}norm2.bias"), self.dim)?;
      self
        .weights
        .check_matrix(&format!("{prefix}mlp.fc11.weight"), self.inner, self.dim)?;
      self
        .weights
        .check_matrix(&format!("{prefix}mlp.fc12.weight"), self.inner, self.dim)?;
      self
        .weights
        .check_matrix(&format!("{prefix}mlp.fc2.weight"), self.dim, self.inner)?;
    }
    Ok(())
  }

  /// Load the tiny F32 LayerNorm / `token_type_embeddings` vectors (~156 KB) from the
  /// sibling cache (`model.vorpal.smallf32.v1.bin`, 1 sequential read instead of 51 scattered
  /// page faults across the 261 MB F16 `model.safetensors`), decoding and caching on miss.
  fn load_or_decode_small_f32_weights(&self) -> Result<SmallEncoderWeights, String> {
    const MAGIC: &[u8; 4] = b"VSMF";
    const VERSION: u32 = 1;
    const HEADER: usize = 32;
    let vec_count = 3usize.saturating_add(self.layers.saturating_mul(4));
    let payload_bytes = vec_count
      .checked_mul(self.dim)
      .and_then(|n| n.checked_mul(4))
      .ok_or_else(|| "encoder: small_f32 size overflow".to_string())?;
    let expected_len = HEADER
      .checked_add(payload_bytes)
      .and_then(|n| n.checked_add(16))
      .ok_or_else(|| "encoder: small_f32 file size overflow".to_string())?;
    let cache_path = self.weights_path.with_file_name("model.vorpal.smallf32.v1.bin");
    if let Ok(bytes) = std::fs::read(&cache_path)
      && bytes.len() == expected_len
      && &bytes[0..4] == MAGIC
      && u32::from_le_bytes(bytes[4..8].try_into().unwrap_or([0; 4])) == VERSION
      && u128::from_le_bytes(bytes[8..24].try_into().unwrap_or([0; 16])) == self.identity
      && u32::from_le_bytes(bytes[24..28].try_into().unwrap_or([0; 4])) as usize == self.dim
      && u32::from_le_bytes(bytes[28..32].try_into().unwrap_or([0; 4])) as usize == self.layers
    {
      let body_len = bytes.len() - 16;
      let stored = u128::from_le_bytes(bytes[body_len..].try_into().unwrap_or([0; 16]));
      if xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]) == stored {
        let mut cursor = HEADER;
        let stride = self.dim * 4;
        let mut take_vec = || -> Vec<f32> {
          let slice = &bytes[cursor..cursor + stride];
          cursor += stride;
          slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
        };
        let token_type_row0 = take_vec();
        let emb_ln_weight = take_vec();
        let emb_ln_bias = take_vec();
        let mut layers = Vec::with_capacity(self.layers);
        for _ in 0..self.layers {
          layers.push(SmallLayerNorms {
            norm1_weight: take_vec(),
            norm1_bias: take_vec(),
            norm2_weight: take_vec(),
            norm2_bias: take_vec(),
          });
        }
        return Ok(SmallEncoderWeights {
          token_type_row0,
          emb_ln_weight,
          emb_ln_bias,
          layers,
        });
      }
    }
    let decoded = self.decode_small_f32_weights()?;
    // Best-effort atomic sibling cache write; read-only model dirs stay silently functional.
    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&self.identity.to_le_bytes());
    out.extend_from_slice(&(self.dim as u32).to_le_bytes());
    out.extend_from_slice(&(self.layers as u32).to_le_bytes());
    let mut push_vec = |v: &[f32]| {
      for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
      }
    };
    push_vec(&decoded.token_type_row0);
    push_vec(&decoded.emb_ln_weight);
    push_vec(&decoded.emb_ln_bias);
    for layer in &decoded.layers {
      push_vec(&layer.norm1_weight);
      push_vec(&layer.norm1_bias);
      push_vec(&layer.norm2_weight);
      push_vec(&layer.norm2_bias);
    }
    let checksum = xxhash_rust::xxh3::xxh3_128(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    let tmp = cache_path.with_extension(format!("tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &out).is_ok() && std::fs::rename(&tmp, &cache_path).is_err() {
      let _ = std::fs::remove_file(&tmp);
    }
    Ok(decoded)
  }

  /// Decode only the tiny LayerNorm and `token_type_embeddings` row-0 vectors (~153 KB
  /// total for 12 layers × 768 dim) straight from the mmap.
  fn decode_small_f32_weights(&self) -> Result<SmallEncoderWeights, String> {
    let mut token_type_row0 = vec![0.0f32; self.dim];
    self.weights.decode_row_f32(
      "embeddings.token_type_embeddings.weight",
      2,
      self.dim,
      0,
      &mut token_type_row0,
    )?;
    let emb_ln_weight = self.weights.decode_vector_f32("emb_ln.weight", self.dim)?;
    let emb_ln_bias = self.weights.decode_vector_f32("emb_ln.bias", self.dim)?;
    let mut layers = Vec::with_capacity(self.layers);
    for layer in 0..self.layers {
      let prefix = format!("encoder.layers.{layer}.");
      layers.push(SmallLayerNorms {
        norm1_weight: self
          .weights
          .decode_vector_f32(&format!("{prefix}norm1.weight"), self.dim)?,
        norm1_bias: self
          .weights
          .decode_vector_f32(&format!("{prefix}norm1.bias"), self.dim)?,
        norm2_weight: self
          .weights
          .decode_vector_f32(&format!("{prefix}norm2.weight"), self.dim)?,
        norm2_bias: self
          .weights
          .decode_vector_f32(&format!("{prefix}norm2.bias"), self.dim)?,
      });
    }
    Ok(SmallEncoderWeights {
      token_type_row0,
      emb_ln_weight,
      emb_ln_bias,
      layers,
    })
  }

  /// Quantize one named `[rows, cols]` matrix by streaming straight from mmap into a
  /// single reusable `scratch` buffer on F16 files (peak ~9 MB instead of 548 MB!), or
  /// borrowing zero-copy directly on F32 files.
  fn quantize_matrix_streamed<T>(
    &self,
    name: &str,
    rows: usize,
    cols: usize,
    scratch: &mut Vec<f32>,
    quantize: impl FnOnce(&[f32], usize, usize) -> Result<T, String>,
  ) -> Result<T, String> {
    if self.weights.is_f16() {
      self.weights.decode_matrix_f32_into(name, rows, cols, scratch)?;
      quantize(scratch, rows, cols)
    } else {
      let mat = self.weights.matrix(name, rows, cols)?;
      quantize(mat, rows, cols)
    }
  }

  /// The int8 projections (module doc of `gemm_i8`): loads zero-copy via mmap from
  /// `model.vorpal.q8.<isa>.bin` when coherent (<0.3 ms CLI startup), else quantizes
  /// compactly layer-by-layer from the mmap (streaming through one ~9 MB scratch buffer
  /// on F16 files — never allocating a 548 MB F32 arena!) and atomically persists the
  /// cache beside `model.safetensors` when writable.
  fn int8_layers(&self) -> Result<&[Int8Layer], String> {
    let built = self.int8.get_or_init(|| {
      let cache_path = self.weights_path.with_file_name(gemm_i8::int8_cache_filename());
      if let Some(loaded) =
        gemm_i8::load_int8_cache(&cache_path, self.identity, self.layers, self.dim, self.inner)
      {
        return Ok(loaded);
      }
      let (dim, inner) = (self.dim, self.inner);
      let mut scratch = Vec::new();
      let mut layers = Vec::with_capacity(self.layers);
      for layer in 0..self.layers {
        let prefix = format!("encoder.layers.{layer}.");
        layers.push(Int8Layer {
          wqkv: self.quantize_matrix_streamed(
            &format!("{prefix}attn.Wqkv.weight"),
            3 * dim,
            dim,
            &mut scratch,
            QuantizedMatrix::quantize_compact,
          )?,
          out_proj: self.quantize_matrix_streamed(
            &format!("{prefix}attn.out_proj.weight"),
            dim,
            dim,
            &mut scratch,
            QuantizedMatrix::quantize_compact,
          )?,
          fc11: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc11.weight"),
            inner,
            dim,
            &mut scratch,
            QuantizedMatrix::quantize_compact,
          )?,
          fc12: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc12.weight"),
            inner,
            dim,
            &mut scratch,
            QuantizedMatrix::quantize_compact,
          )?,
          fc2: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc2.weight"),
            dim,
            inner,
            &mut scratch,
            QuantizedMatrix::quantize_compact,
          )?,
        });
      }
      drop(scratch);
      if gemm_i8::save_int8_cache(&cache_path, self.identity, dim, inner, &layers).is_ok()
        && let Some(mapped) =
          gemm_i8::load_int8_cache(&cache_path, self.identity, self.layers, dim, inner)
      {
        return Ok(mapped);
      }
      Ok(layers)
    });
    built.as_deref().map_err(Clone::clone)
  }

  /// Bytes the int8 projections hold once built (0 before the first `Int8` embed).
  pub fn int8_bytes(&self) -> usize {
    self.int8.get().and_then(|r| r.as_ref().ok()).map_or(0, |layers| layers.iter().map(Int8Layer::bytes).sum())
  }

  /// Pre-map the active query-time weight cache (`model.vorpal.q8.<isa>.bin`) and trigger
  /// non-blocking OS readahead (`MADV_WILLNEED`) so the daemon's first query doesn't pay
  /// serialized page-fault latency across all 12 layers. No-op when the cache file is absent
  /// (never triggers expensive live quantization on a background prewarm thread).
  pub fn prewarm_query_weights(&self) {
    if self.query_gemm_path() == GemmPath::Int8 {
      gemm_i8::prewarm_query_pool();
      let cache_path = self.weights_path.with_file_name(gemm_i8::int8_cache_filename());
      if cache_path.is_file() {
        let _ = self.int8_layers();
      }
    }
  }

  /// Whether the underlying `model.safetensors` is F16 (kept zero-copy mmap'd).
  pub fn weights_is_f16(&self) -> bool {
    self.weights.is_f16()
  }

  /// Whether the lazy full-model F32 arena was materialized (always `false` under `Int8`
  /// / `Int4` / `Mixed48` / `Tmac`, and `false` for F32 files).
  pub fn has_f32_arena(&self) -> bool {
    self.weights.has_f32_arena()
  }

  /// Advise the OS to reclaim clean resident safetensors mmap pages and trim all Rayon
  /// thread-local forward/attention scratch buffers back to query-rerank size.
  pub fn release_weight_pages(&self) {
    self.weights.advise_dontneed();
    forward::release_all_thread_scratch();
  }

  /// The group-32 int4 projections (`gemm_i4`), quantized once per handle at
  /// first use — streamed layer-by-layer from mmap; ~64 MB for CodeRankEmbed-137M.
  fn int4_layers(&self) -> Result<&[Int4Layer], String> {
    let built = self.int4.get_or_init(|| {
      let (dim, inner) = (self.dim, self.inner);
      let mut scratch = Vec::new();
      let mut layers = Vec::with_capacity(self.layers);
      for layer in 0..self.layers {
        let prefix = format!("encoder.layers.{layer}.");
        layers.push(Int4Layer {
          wqkv: self.quantize_matrix_streamed(
            &format!("{prefix}attn.Wqkv.weight"),
            3 * dim,
            dim,
            &mut scratch,
            QuantizedMatrixI4::quantize,
          )?,
          out_proj: self.quantize_matrix_streamed(
            &format!("{prefix}attn.out_proj.weight"),
            dim,
            dim,
            &mut scratch,
            QuantizedMatrixI4::quantize,
          )?,
          fc11: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc11.weight"),
            inner,
            dim,
            &mut scratch,
            QuantizedMatrixI4::quantize,
          )?,
          fc12: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc12.weight"),
            inner,
            dim,
            &mut scratch,
            QuantizedMatrixI4::quantize,
          )?,
          fc2: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc2.weight"),
            dim,
            inner,
            &mut scratch,
            QuantizedMatrixI4::quantize,
          )?,
        });
      }
      Ok(layers)
    });
    built.as_deref().map_err(Clone::clone)
  }

  /// Bytes the group-32 int4 projections hold once built (0 before the first `Int4` embed).
  pub fn int4_bytes(&self) -> usize {
    self.int4.get().and_then(|r| r.as_ref().ok()).map_or(0, |layers| layers.iter().map(Int4Layer::bytes).sum())
  }

  /// QuIP# 2-bit `T-MAC` LUT projections (~32 MB total for 137M params), streamed
  /// layer-by-layer from mmap without allocating a 548 MB intermediate arena.
  fn tmac_layers(&self) -> Result<&[TmacLayer], String> {
    let built = self.tmac.get_or_init(|| {
      let (dim, inner) = (self.dim, self.inner);
      let mut scratch = Vec::new();
      let mut layers = Vec::with_capacity(self.layers);
      for layer in 0..self.layers {
        let prefix = format!("encoder.layers.{layer}.");
        layers.push(TmacLayer {
          wqkv: self.quantize_matrix_streamed(
            &format!("{prefix}attn.Wqkv.weight"),
            3 * dim,
            dim,
            &mut scratch,
            QuantizedMatrixTmac::quantize,
          )?,
          out_proj: self.quantize_matrix_streamed(
            &format!("{prefix}attn.out_proj.weight"),
            dim,
            dim,
            &mut scratch,
            QuantizedMatrixTmac::quantize,
          )?,
          fc11: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc11.weight"),
            inner,
            dim,
            &mut scratch,
            QuantizedMatrixTmac::quantize,
          )?,
          fc12: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc12.weight"),
            inner,
            dim,
            &mut scratch,
            QuantizedMatrixTmac::quantize,
          )?,
          fc2: self.quantize_matrix_streamed(
            &format!("{prefix}mlp.fc2.weight"),
            dim,
            inner,
            &mut scratch,
            QuantizedMatrixTmac::quantize,
          )?,
        });
      }
      Ok(layers)
    });
    built.as_deref().map_err(Clone::clone)
  }

  /// Bytes the QuIP# 2-bit `T-MAC` projections hold once built.
  pub fn tmac_bytes(&self) -> usize {
    self.tmac.get().and_then(|r| r.as_ref().ok()).map_or(0, |layers| layers.iter().map(TmacLayer::bytes).sum())
  }

  fn dense_weight_matrix(
    &self,
    name: &str,
    rows: usize,
    cols: usize,
    force_resident_f32: bool,
  ) -> Result<WeightMatrix<'_>, String> {
    if self.weights.is_f16() && !force_resident_f32 {
      Ok(WeightMatrix::F16(self.weights.raw_matrix_bytes(name, rows, cols)?))
    } else {
      Ok(WeightMatrix::F32(self.weights.matrix(name, rows, cols)?))
    }
  }

  fn model_weights<'a>(
    &'a self,
    int8: Option<&'a [Int8Layer]>,
    int4: Option<&'a [Int4Layer]>,
    tmac: Option<&'a [TmacLayer]>,
    need_f32_gemm: bool,
    force_resident_f32: bool,
  ) -> Result<ModelWeights<'a>, String> {
    let empty = WeightMatrix::empty();
    let mut layers = Vec::with_capacity(self.layers);
    for layer in 0..self.layers {
      let prefix = format!("encoder.layers.{layer}.");
      let (norm1_weight, norm1_bias, norm2_weight, norm2_bias) = match &self.small_f32 {
        Some(small) => {
          let l = &small.layers[layer];
          (
            l.norm1_weight.as_slice(),
            l.norm1_bias.as_slice(),
            l.norm2_weight.as_slice(),
            l.norm2_bias.as_slice(),
          )
        }
        None => (
          self.weights.vector(&format!("{prefix}norm1.weight"), self.dim)?,
          self.weights.vector(&format!("{prefix}norm1.bias"), self.dim)?,
          self.weights.vector(&format!("{prefix}norm2.weight"), self.dim)?,
          self.weights.vector(&format!("{prefix}norm2.bias"), self.dim)?,
        ),
      };
      let (wqkv, out_proj, fc11, fc12, fc2) = if need_f32_gemm {
        (
          self.dense_weight_matrix(
            &format!("{prefix}attn.Wqkv.weight"),
            3 * self.dim,
            self.dim,
            force_resident_f32,
          )?,
          self.dense_weight_matrix(
            &format!("{prefix}attn.out_proj.weight"),
            self.dim,
            self.dim,
            force_resident_f32,
          )?,
          self.dense_weight_matrix(
            &format!("{prefix}mlp.fc11.weight"),
            self.inner,
            self.dim,
            force_resident_f32,
          )?,
          self.dense_weight_matrix(
            &format!("{prefix}mlp.fc12.weight"),
            self.inner,
            self.dim,
            force_resident_f32,
          )?,
          self.dense_weight_matrix(
            &format!("{prefix}mlp.fc2.weight"),
            self.dim,
            self.inner,
            force_resident_f32,
          )?,
        )
      } else {
        (empty, empty, empty, empty, empty)
      };
      layers.push(LayerWeights {
        int8: int8.and_then(|layers| layers.get(layer)),
        int4: int4.and_then(|layers| layers.get(layer)),
        tmac: tmac.and_then(|layers| layers.get(layer)),
        wqkv,
        out_proj,
        norm1_weight,
        norm1_bias,
        norm2_weight,
        norm2_bias,
        fc11,
        fc12,
        fc2,
      });
    }
    let word_embeddings = if self.weights.is_f16() {
      WordEmbeddings::F16(self.weights.raw_matrix_bytes(
        "embeddings.word_embeddings.weight",
        self.vocab_rows,
        self.dim,
      )?)
    } else {
      WordEmbeddings::F32(self.weights.matrix(
        "embeddings.word_embeddings.weight",
        self.vocab_rows,
        self.dim,
      )?)
    };
    let (token_type_row0, emb_ln_weight, emb_ln_bias) = match &self.small_f32 {
      Some(small) => (
        small.token_type_row0.as_slice(),
        small.emb_ln_weight.as_slice(),
        small.emb_ln_bias.as_slice(),
      ),
      None => (
        &self
          .weights
          .matrix("embeddings.token_type_embeddings.weight", 2, self.dim)?[..self.dim],
        self.weights.vector("emb_ln.weight", self.dim)?,
        self.weights.vector("emb_ln.bias", self.dim)?,
      ),
    };
    Ok(ModelWeights {
      word_embeddings,
      token_type_row0,
      emb_ln_weight,
      emb_ln_bias,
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
    let weights = self.model_weights(None, None, None, true, true)?;
    for layer in &weights.layers {
      for matrix in [layer.wqkv, layer.out_proj, layer.fc11, layer.fc12, layer.fc2] {
        if let Some(slice) = matrix.f32_slice() {
          gpu.make_resident(slice)?;
        }
      }
    }
    Ok(gpu)
  }

  /// The six GEMM shapes of one layer as `(dim_in, weight, rows_out)` — the
  /// bench's dispatch-only ceiling walks them with the resident weights.
  pub fn layer_gemm_shapes(&self, layer: usize) -> Result<Vec<GemmShape<'_>>, String> {
    if layer >= self.layers {
      return Err(format!("encoder: layer {layer} of {}", self.layers));
    }
    let prefix = format!("encoder.layers.{layer}.");
    Ok(vec![
      (
        self.dim,
        self.weights.matrix(&format!("{prefix}attn.Wqkv.weight"), 3 * self.dim, self.dim)?,
        3 * self.dim,
      ),
      (
        self.dim,
        self.weights.matrix(&format!("{prefix}attn.out_proj.weight"), self.dim, self.dim)?,
        self.dim,
      ),
      (
        self.dim,
        self.weights.matrix(&format!("{prefix}mlp.fc11.weight"), self.inner, self.dim)?,
        self.inner,
      ),
      (
        self.dim,
        self.weights.matrix(&format!("{prefix}mlp.fc12.weight"), self.inner, self.dim)?,
        self.inner,
      ),
      (
        self.inner,
        self.weights.matrix(&format!("{prefix}mlp.fc2.weight"), self.dim, self.inner)?,
        self.dim,
      ),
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

  /// Token ids clamped to the trained position budget (keeping `[SEP]`) — lets
  /// callers tokenize once and pass slices straight into [`Self::embed_token_batch_with`].
  pub fn clamped_token_ids(&self, text: &str) -> Vec<u32> {
    self.clamped_ids(text)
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

  /// Tokenize a batch deterministically, using Rayon when batch size > 4.
  fn tokenize_batch(&self, texts: &[&str]) -> Vec<Vec<u32>> {
    if texts.len() <= 4 {
      texts.iter().map(|text| self.clamped_ids(text)).collect()
    } else {
      texts.par_iter().map(|text| self.clamped_ids(text)).collect()
    }
  }

  /// CLS embedding BEFORE normalization — the reference-parity surface.
  pub fn embed_raw(&self, text: &str) -> Result<Vec<f32>, String> {
    forward::forward(&self.model_weights(None, None, None, true, false)?, &self.clamped_ids(text))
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
    let need_f32_gemm = !matches!(
      path,
      GemmPath::Int8 | GemmPath::Int4 | GemmPath::Mixed48 | GemmPath::Tmac
    );
    #[cfg(feature = "encoder-gpu")]
    let force_resident_f32 = matches!(path, GemmPath::Gpu(_));
    #[cfg(not(feature = "encoder-gpu"))]
    let force_resident_f32 = false;
    self.model_weights(int8, int4, tmac, need_f32_gemm, force_resident_f32)
  }

  /// L2-normalized embeddings for a BATCH of texts in ONE forward pass (the
  /// reranker's shape — every GEMM runs at full width over the concatenated token
  /// matrix). Per-text results are bitwise identical to [`Self::embed`], pinned
  /// by the gated batch oracle.
  pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
    self.embed_batch_with(texts, GemmPath::FixedOrder)
  }

  /// [`Self::embed_batch_with`] on pre-tokenized clamped sequences — eliminates redundant
  /// WordPiece tokenization when callers already tokenized sequences for capping/bucketing.
  pub fn embed_token_batch_with(
    &self,
    sequences: &[&[u32]],
    path: GemmPath<'_>,
  ) -> Result<Vec<Vec<f32>>, String> {
    let weights = self.weights_for_path(path)?;
    let mut rows = forward::forward_batch_with(&weights, sequences, path)?;
    for row in &mut rows {
      l2_normalize(row);
    }
    Ok(rows)
  }

  /// [`Self::embed_batch_checkpoints_and_full`] on pre-tokenized clamped sequences.
  pub fn embed_token_batch_checkpoints_and_full(
    &self,
    sequences: &[&[u32]],
    checkpoints: &[usize],
    path: GemmPath<'_>,
  ) -> Result<CheckpointBatch, String> {
    let weights = self.weights_for_path(path)?;
    let (mut snaps, mut full) =
      forward::forward_batch_checkpoints_and_full(&weights, sequences, checkpoints, path)?;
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

  /// [`Self::embed_batch`] under a selected GEMM path. `Throughput` is the
  /// doc-side sidecar's entry (module doc): same tokenization, same forward,
  /// only the six GEMMs' summation order differs — parity pinned by the gated
  /// oracle (cosine ≥ 0.9999 vs `FixedOrder` on the goldens). `Int8` / `Int4` /
  /// `Mixed48` / `Tmac` swap the GEMMs for exact-integer quantized forms (weights
  /// quantized lazily at first use, bit-identical across OSes and thread counts).
  pub fn embed_batch_with(&self, texts: &[&str], path: GemmPath<'_>) -> Result<Vec<Vec<f32>>, String> {
    let sequences = self.tokenize_batch(texts);
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    self.embed_token_batch_with(&borrowed, path)
  }

  /// Single-pass multi-checkpoint `(checkpoint_cls_per_layer, full_cls)` normalized embeddings
  /// (zero extra FLOPs over a single full forward — used to analytically select the fastest
  /// conformal early-exit depth `l* ∈ {L/3, L/2, 2L/3}` at warm time).
  pub fn embed_batch_checkpoints_and_full(
    &self,
    texts: &[&str],
    checkpoints: &[usize],
    path: GemmPath<'_>,
  ) -> Result<CheckpointBatch, String> {
    let sequences = self.tokenize_batch(texts);
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    self.embed_token_batch_checkpoints_and_full(&borrowed, checkpoints, path)
  }

  /// Single-pass `(layer_k_cls, full_cls)` normalized embeddings (used at warm time to
  /// fit the Conformal Layer-4 Early-Exit Ridge probe and split-conformal quantile).
  pub fn embed_batch_prefix_and_full(
    &self,
    texts: &[&str],
    stop_layer: usize,
    path: GemmPath<'_>,
  ) -> Result<PrefixFullBatch, String> {
    let sequences = self.tokenize_batch(texts);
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
    let sequences = self.tokenize_batch(texts);
    let borrowed: Vec<&[u32]> = sequences.iter().map(Vec::as_slice).collect();
    self.embed_batch_prefix_tokens(&borrowed, stop_layer, path)
  }

  /// Run Layers `0..stop_layer` directly on pre-tokenized `sequences` (avoiding redundant
  /// re-tokenization when the caller already capped token counts) and return a
  /// [`PartialForward`] with L2-normalized `intermediate_cls` vectors.
  pub fn embed_batch_prefix_tokens(
    &self,
    sequences: &[&[u32]],
    stop_layer: usize,
    path: GemmPath<'_>,
  ) -> Result<PartialForward, String> {
    let weights = self.weights_for_path(path)?;
    let mut partial = forward::forward_batch_prefix(&weights, sequences, stop_layer, path)?;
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
    let sequences = self.tokenize_batch(texts);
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

#[cfg(test)]
mod f16_mmap_tests {
  use super::*;
  use std::collections::BTreeMap;

  fn write_tiny_nomic_dir(dir: &Path, round_to_f16_first: bool) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let (dim, heads, layers, inner, vocab) = (64usize, 4usize, 2usize, 128usize, 64usize);

    let config = serde_json::json!({
      "model_type": "nomic_bert",
      "activation_function": "swiglu",
      "prenorm": false,
      "causal": false,
      "use_rms_norm": false,
      "rotary_emb_interleaved": false,
      "qkv_proj_bias": false,
      "mlp_fc1_bias": false,
      "mlp_fc2_bias": false,
      "rotary_emb_fraction": 1.0,
      "n_embd": dim,
      "n_head": heads,
      "n_layer": layers,
      "n_inner": inner,
      "vocab_size": vocab,
      "max_trained_positions": 128,
      "layer_norm_epsilon": 1e-12,
      "rotary_emb_base": 10000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let mut vocab_map = serde_json::Map::new();
    let tokens = [
      "[UNK]", "[CLS]", "[SEP]", "socket", "buffer", "alloc", "fn", "memory", "page", "free",
      "represent", "this", "query", "for", "searching", "relevant", "code", ":", "##s", "##ing",
    ];
    for (idx, tok) in tokens.iter().enumerate() {
      vocab_map.insert((*tok).to_string(), serde_json::Value::from(idx as u32));
    }
    let tok = serde_json::json!({
      "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": vocab_map
      },
      "normalizer": {
        "type": "BertNormalizer",
        "clean_text": true,
        "handle_chinese_chars": true,
        "strip_accents": true,
        "lowercase": true
      },
      "pre_tokenizer": { "type": "BertPreTokenizer" }
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();

    let mut seed = 0xF160_0001_CAFE_BEEFu64;
    let mut det = |n: usize, scale: f32| -> Vec<f32> {
      (0..n)
        .map(|_| {
          seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
          let v = (((seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0) * scale;
          if round_to_f16_first {
            f16_bits_to_f32(f32_to_f16_bits(v))
          } else {
            v
          }
        })
        .collect()
    };

    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    tensors.insert(
      "embeddings.word_embeddings.weight".to_string(),
      (vec![vocab, dim], det(vocab * dim, 0.5)),
    );
    tensors.insert(
      "embeddings.token_type_embeddings.weight".to_string(),
      (vec![2, dim], det(2 * dim, 0.05)),
    );
    tensors.insert("emb_ln.weight".to_string(), (vec![dim], det(dim, 1.0)));
    tensors.insert("emb_ln.bias".to_string(), (vec![dim], det(dim, 0.05)));
    for l in 0..layers {
      let p = format!("encoder.layers.{l}.");
      tensors.insert(format!("{p}attn.Wqkv.weight"), (vec![3 * dim, dim], det(3 * dim * dim, 0.2)));
      tensors.insert(format!("{p}attn.out_proj.weight"), (vec![dim, dim], det(dim * dim, 0.2)));
      tensors.insert(format!("{p}norm1.weight"), (vec![dim], det(dim, 1.0)));
      tensors.insert(format!("{p}norm1.bias"), (vec![dim], det(dim, 0.05)));
      tensors.insert(format!("{p}norm2.weight"), (vec![dim], det(dim, 1.0)));
      tensors.insert(format!("{p}norm2.bias"), (vec![dim], det(dim, 0.05)));
      tensors.insert(format!("{p}mlp.fc11.weight"), (vec![inner, dim], det(inner * dim, 0.2)));
      tensors.insert(format!("{p}mlp.fc12.weight"), (vec![inner, dim], det(inner * dim, 0.2)));
      tensors.insert(format!("{p}mlp.fc2.weight"), (vec![dim, inner], det(dim * inner, 0.2)));
    }

    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, (shape, vals)) in &tensors {
      let start = data.len();
      for &v in vals {
        data.extend_from_slice(&v.to_le_bytes());
      }
      let end = data.len();
      header.insert(
        name.clone(),
        serde_json::json!({
          "dtype": "F32",
          "shape": shape,
          "data_offsets": [start, end],
        }),
      );
    }
    let mut header_str = serde_json::Value::Object(header).to_string();
    while (8 + header_str.len()) % 8 != 0 {
      header_str.push(' ');
    }
    let mut out = Vec::with_capacity(8 + header_str.len() + data.len());
    out.extend_from_slice(&(header_str.len() as u64).to_le_bytes());
    out.extend_from_slice(header_str.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), out).unwrap();
  }

  #[test]
  fn f16_encoder_stays_zero_copy_mmap_under_int8_and_matches_f32_bitwise() {
    let base = std::env::temp_dir().join(format!("vorpal-f16-enc-{}", std::process::id()));
    let f32_dir = base.join("f32");
    let f16_dir = base.join("f16");
    write_tiny_nomic_dir(&f32_dir, true);
    let _ = std::fs::remove_dir_all(&f16_dir);
    std::fs::create_dir_all(&f16_dir).unwrap();
    for small in ["config.json", "tokenizer.json"] {
      std::fs::copy(f32_dir.join(small), f16_dir.join(small)).unwrap();
    }
    convert_safetensors_f32_to_f16(
      &f32_dir.join("model.safetensors"),
      &f16_dir.join("model.safetensors"),
    )
    .unwrap();

    let f32_enc = CodeEncoder::open(&f32_dir).unwrap();
    let f16_enc = CodeEncoder::open(&f16_dir).unwrap();
    assert!(!f32_enc.weights_is_f16());
    assert!(f16_enc.weights_is_f16());
    assert!(!f16_enc.has_f32_arena(), "open() must NEVER materialize F32 arena for F16 weights");

    let texts = ["socket buffer alloc", "fn memory page free"];
    let f32_i8 = f32_enc.embed_batch_with(&texts, GemmPath::Int8).unwrap();
    let f16_i8 = f16_enc.embed_batch_with(&texts, GemmPath::Int8).unwrap();
    assert!(
      !f16_enc.has_f32_arena(),
      "Int8 streaming build + embed must NEVER materialize F32 arena for F16 weights"
    );
    for (a, b) in f32_i8.iter().zip(&f16_i8) {
      assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "F16 zero-copy Int8 must match F32-of-F16 Int8 bit-for-bit"
      );
    }

    // Int4 and Tmac also keep the 548 MB F32 arena unallocated!
    let f32_i4 = f32_enc.embed_batch_with(&texts, GemmPath::Int4).unwrap();
    let f16_i4 = f16_enc.embed_batch_with(&texts, GemmPath::Int4).unwrap();
    let f32_tm = f32_enc.embed_batch_with(&texts, GemmPath::Tmac).unwrap();
    let f16_tm = f16_enc.embed_batch_with(&texts, GemmPath::Tmac).unwrap();
    assert!(!f16_enc.has_f32_arena(), "Int4/Tmac must NEVER materialize F32 arena");
    assert_eq!(
      f32_i4.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
      f16_i4.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
      f32_tm.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
      f16_tm.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Reopen hits the zero-copy mmap Q8 cache and stays bit-identical without F32 arena.
    let f16_reopened = CodeEncoder::open(&f16_dir).unwrap();
    let f16_cached = f16_reopened.embed_batch_with(&texts, GemmPath::Int8).unwrap();
    assert!(!f16_reopened.has_f32_arena());
    assert_eq!(
      f16_i8.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
      f16_cached.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // FixedOrder and Throughput also stream F16->F32 per layer, never allocating the 548 MB F32 arena!
    let f32_fixed = f32_enc.embed_batch_with(&texts, GemmPath::FixedOrder).unwrap();
    let f16_fixed = f16_enc.embed_batch_with(&texts, GemmPath::FixedOrder).unwrap();
    let f16_fast = f16_enc.embed_batch_with(&texts, GemmPath::Throughput).unwrap();
    assert!(
      !f16_enc.has_f32_arena(),
      "layer-streamed FixedOrder/Throughput must NEVER materialize the 548 MB F32 arena"
    );
    assert_eq!(
      f32_fixed.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
      f16_fixed.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    for (a, b) in f32_fixed.iter().zip(&f16_fast) {
      let cos: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
      assert!(cos >= 0.9999, "streamed F16 Throughput cosine drifted: {cos}");
    }

    let _ = std::fs::remove_dir_all(&base);
  }
}
