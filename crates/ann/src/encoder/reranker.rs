//! Owned CPU Cross-Encoder Reranker (`CrossEncoder`, Wave B4 Stage 3):
//! loads a vendored local cross-encoder directory (`config.json` + `tokenizer.json` +
//! `model.safetensors`, zero runtime downloads) and scores `(query, candidate)` pairs via
//! [`score_pairs_cached_prefix`] so causal cross-encoders compute the query prefix K/V
//! cache **ONCE** and reuse it across all top-`k` uncertain candidates.
//!
//! Supported architectures (validated strictly from `config.json` and `model.safetensors`
//! at open — any unsupported or corrupt model returns a typed error, never a silent wrong
//! forward pass):
//! - **Causal Pre-Norm RMSNorm GQA** (Qwen / Llama-family cross-encoders with fused
//!   `wqkv` + SwiGLU `fc11`/`fc12`/`fc2` + `final_norm` + `score.weight` head)
//! - **Bidirectional Post-Norm LayerNorm MHA** (NomicBert-style cross-encoders with
//!   `score.weight` / `classifier.weight` head)
//! - Auto-detects **ByteLevel BPE** (`model.type == "BPE"`) or **WordPiece**
//!   (`tokenizer.json`) with zero external dependencies.

use std::path::Path;
use std::sync::OnceLock;

use super::forward::{
  AttentionMask, GemmPath, LayerWeights, ModelWeights, NormKind, NormPlacement, PoolingKind,
  SequenceClassifierHead, TransformerSpec, score_pairs_cached_prefix,
};
use super::gemm_i8::{self, Int8Isa, Int8Layer, QuantizedMatrix};
use super::safetensors::SafeTensors;
use super::tokenizer::WordPiece;
use super::tokenizer_bpe::ByteLevelBpe;

enum RerankerTokenizer {
  WordPiece(WordPiece),
  Bpe(Box<ByteLevelBpe>),
}

impl RerankerTokenizer {
  fn from_json(bytes: &[u8]) -> Result<Self, String> {
    let root: serde_json::Value =
      serde_json::from_slice(bytes).map_err(|e| format!("reranker tokenizer.json: {e}"))?;
    let model_type = root
      .get("model")
      .and_then(|m| m.get("type"))
      .and_then(|t| t.as_str())
      .unwrap_or("");
    if model_type == "BPE" {
      Ok(Self::Bpe(Box::new(ByteLevelBpe::from_tokenizer_json(bytes)?)))
    } else {
      Ok(Self::WordPiece(WordPiece::from_tokenizer_json(bytes)?))
    }
  }

  /// Encode `(query_prefix, doc_suffix)` token slices cleanly for prefix KV-cache sharing.
  fn encode_prefix_and_suffix(&self, query: &str, doc: &str, max_positions: usize) -> (Vec<u32>, Vec<u32>) {
    let max_pos = max_positions.max(4);
    let q_budget = (max_pos / 3).max(2);
    match self {
      RerankerTokenizer::Bpe(bpe) => {
        let mut prefix = bpe.encode(&format!("Query: {query}\nDocument: "));
        if prefix.len() > q_budget {
          prefix.truncate(q_budget);
        }
        let d_budget = max_pos.saturating_sub(prefix.len()).max(1);
        let mut suffix = bpe.encode(doc);
        if suffix.len() > d_budget {
          suffix.truncate(d_budget);
        }
        (prefix, suffix)
      }
      RerankerTokenizer::WordPiece(wp) => {
        // WordPiece outputs `[CLS] ... [SEP]`; keep `[CLS] query [SEP]` as prefix and
        // `doc [SEP]` as suffix so `[prefix, suffix]` is `[CLS] query [SEP] doc [SEP]`.
        let mut prefix = wp.encode(query);
        if prefix.len() > q_budget {
          let sep = prefix.last().copied().unwrap_or(0);
          prefix.truncate(q_budget - 1);
          prefix.push(sep);
        }
        let d_budget = max_pos.saturating_sub(prefix.len()).max(1);
        let full_doc = wp.encode(doc);
        // Strip leading `[CLS]` from doc encoding so only one `[CLS]` starts the pair.
        let mut suffix = if full_doc.len() > 1 {
          full_doc[1..].to_vec()
        } else {
          full_doc
        };
        if suffix.len() > d_budget {
          let sep = suffix.last().copied().unwrap_or(0);
          suffix.truncate(d_budget.saturating_sub(1));
          suffix.push(sep);
        }
        (prefix, suffix)
      }
    }
  }
}

/// Owned vendored CPU cross-encoder handle (`CrossEncoder`).
pub struct CrossEncoder {
  weights: SafeTensors,
  tokenizer: RerankerTokenizer,
  dim: usize,
  heads: usize,
  kv_heads: usize,
  layers: usize,
  inner: usize,
  layer_norm_eps: f64,
  rotary_base: f64,
  vocab_rows: usize,
  max_positions: usize,
  spec: TransformerSpec,
  has_token_type: bool,
  has_emb_ln: bool,
  has_final_norm: bool,
  has_final_norm_bias: bool,
  has_head_bias: bool,
  head_weight_name: String,
  head_bias_name: String,
  identity: u128,
  int8: OnceLock<Result<Vec<Int8Layer>, String>>,
}

impl CrossEncoder {
  /// Open a vendored local cross-encoder directory (`config.json` + `tokenizer.json` +
  /// `model.safetensors`). Validates all architecture flags and tensor shapes upfront.
  pub fn open(model_dir: &Path) -> Result<Self, String> {
    let config_bytes = std::fs::read(model_dir.join("config.json"))
      .map_err(|e| format!("reranker config.json: {e}"))?;
    let config: serde_json::Value =
      serde_json::from_slice(&config_bytes).map_err(|e| format!("reranker config.json parse: {e}"))?;
    let num_any = |keys: &[&str]| -> Result<usize, String> {
      for &k in keys {
        if let Some(v) = config.get(k).and_then(|v| v.as_u64()).and_then(|v| usize::try_from(v).ok()) {
          return Ok(v);
        }
      }
      Err(format!("reranker config.json: missing numeric {:?}", keys))
    };
    let float_any = |keys: &[&str], default: f64| -> f64 {
      for &k in keys {
        if let Some(v) = config.get(k).and_then(|v| v.as_f64()) {
          return v;
        }
      }
      default
    };

    let dim = num_any(&["n_embd", "hidden_size"])?;
    let heads = num_any(&["n_head", "num_attention_heads"])?;
    let kv_heads = num_any(&["num_key_value_heads", "n_kv_head"]).unwrap_or(heads);
    let layers = num_any(&["n_layer", "num_hidden_layers"])?;
    let inner = num_any(&["n_inner", "intermediate_size"])?;
    let vocab_rows = num_any(&["vocab_size"])?;
    let max_positions = num_any(&["max_trained_positions", "max_position_embeddings"]).unwrap_or(512);
    if dim == 0 || heads == 0 || kv_heads == 0 || dim % heads != 0 || heads % kv_heads != 0 {
      return Err("reranker config.json: invalid head/GQA dimensions".to_string());
    }
    if layers == 0 || max_positions < 4 {
      return Err("reranker config.json: degenerate layer or position count".to_string());
    }
    let layer_norm_eps = float_any(&["rms_norm_eps", "layer_norm_epsilon", "layer_norm_eps"], 1e-6);
    let rotary_base = float_any(&["rope_theta", "rotary_emb_base"], 10_000.0);

    let causal = config.get("causal").and_then(|v| v.as_bool()).unwrap_or_else(|| {
      matches!(
        config.get("model_type").and_then(|v| v.as_str()),
        Some("qwen2" | "qwen3" | "llama" | "mistral" | "gemma" | "vorpal_reranker")
      )
    });
    let use_rms = config
      .get("use_rms_norm")
      .and_then(|v| v.as_bool())
      .unwrap_or(causal);
    let prenorm = config
      .get("prenorm")
      .and_then(|v| v.as_bool())
      .unwrap_or(causal);
    let pooling = match config.get("pooling").and_then(|v| v.as_str()) {
      Some("cls") => PoolingKind::Cls,
      Some("mean") => PoolingKind::Mean,
      Some("last_token") => PoolingKind::LastToken,
      _ => {
        if causal {
          PoolingKind::LastToken
        } else {
          PoolingKind::Cls
        }
      }
    };
    let spec = TransformerSpec {
      norm_kind: if use_rms { NormKind::RmsNorm } else { NormKind::LayerNorm },
      norm_placement: if prenorm { NormPlacement::PreNorm } else { NormPlacement::PostNorm },
      mask: if causal { AttentionMask::Causal } else { AttentionMask::Bidirectional },
      kv_heads,
      pooling,
    };

    let tokenizer_bytes = std::fs::read(model_dir.join("tokenizer.json"))
      .map_err(|e| format!("reranker tokenizer.json: {e}"))?;
    let tokenizer = RerankerTokenizer::from_json(&tokenizer_bytes)?;
    let weights_path = model_dir.join("model.safetensors");
    let weights = SafeTensors::open(&weights_path)?;

    let identity = {
      let mut hasher = xxhash_rust::xxh3::Xxh3::new();
      let (header, file_len) = super::safetensors::header_bytes(&weights_path)?;
      hasher.update(&header);
      hasher.update(&file_len.to_le_bytes());
      hasher.update(&config_bytes);
      hasher.update(&tokenizer_bytes);
      hasher.digest128()
    };

    let has_token_type = weights
      .matrix("embeddings.token_type_embeddings.weight", 2, dim)
      .is_ok();
    let has_emb_ln = weights.vector("emb_ln.weight", dim).is_ok();
    let has_final_norm = weights.vector("final_norm.weight", dim).is_ok();
    let has_final_norm_bias = weights.vector("final_norm.bias", dim).is_ok();
    let (head_weight_name, head_bias_name) = if weights.matrix("score.weight", 1, dim).is_ok()
      || weights.vector("score.weight", dim).is_ok()
    {
      ("score.weight".to_string(), "score.bias".to_string())
    } else if weights.matrix("classifier.weight", 1, dim).is_ok()
      || weights.vector("classifier.weight", dim).is_ok()
    {
      ("classifier.weight".to_string(), "classifier.bias".to_string())
    } else {
      return Err("reranker safetensors: missing `score.weight` or `classifier.weight`".to_string());
    };
    let has_head_bias = weights.vector(&head_bias_name, 1).is_ok();

    let reranker = Self {
      weights,
      tokenizer,
      dim,
      heads,
      kv_heads,
      layers,
      inner,
      layer_norm_eps,
      rotary_base,
      vocab_rows,
      max_positions,
      spec,
      has_token_type,
      has_emb_ln,
      has_final_norm,
      has_final_norm_bias,
      has_head_bias,
      head_weight_name,
      head_bias_name,
      identity,
      int8: OnceLock::new(),
    };
    // Validate every tensor shape at open — never defer to first query.
    reranker.model_weights(None)?;
    reranker.classifier_head()?;
    Ok(reranker)
  }

  /// Structural identity digest of the opened cross-encoder.
  pub fn model_identity(&self) -> u128 {
    self.identity
  }

  /// Architecture specification parsed from `config.json`.
  pub fn spec(&self) -> TransformerSpec {
    self.spec
  }

  /// Query-side GEMM path (same policy as `CodeEncoder::query_gemm_path`).
  pub fn query_gemm_path(&self) -> GemmPath<'static> {
    if let Ok(mode) = std::env::var("VORPAL_QUERY_GEMM") {
      match mode.as_str() {
        "int8" => return GemmPath::Int8,
        "f32" | "fixed" => return GemmPath::FixedOrder,
        "throughput" => return GemmPath::Throughput,
        _ => {}
      }
    }
    if gemm_i8::detect() != Int8Isa::Portable {
      GemmPath::Int8
    } else {
      GemmPath::FixedOrder
    }
  }

  fn qkv_out(&self) -> usize {
    let head_dim = self.dim / self.heads;
    self.dim + 2 * self.kv_heads * head_dim
  }

  fn int8_layers(&self) -> Result<&[Int8Layer], String> {
    let built = self.int8.get_or_init(|| {
      let weights = self.model_weights(None)?;
      let (dim, inner, qkv_out) = (self.dim, self.inner, self.qkv_out());
      weights
        .layers
        .iter()
        .map(|layer| {
          Ok(Int8Layer {
            wqkv: QuantizedMatrix::quantize(layer.wqkv, qkv_out, dim)?,
            out_proj: QuantizedMatrix::quantize(layer.out_proj, dim, dim)?,
            fc11: QuantizedMatrix::quantize(layer.fc11, inner, dim)?,
            fc12: QuantizedMatrix::quantize(layer.fc12, inner, dim)?,
            fc2: QuantizedMatrix::quantize(layer.fc2, dim, inner)?,
          })
        })
        .collect::<Result<Vec<_>, String>>()
    });
    built.as_deref().map_err(Clone::clone)
  }

  fn model_weights<'a>(&'a self, int8: Option<&'a [Int8Layer]>) -> Result<ModelWeights<'a>, String> {
    let qkv_out = self.qkv_out();
    let empty: &'a [f32] = &[];
    let mut layers = Vec::with_capacity(self.layers);
    for layer in 0..self.layers {
      let prefix = format!("encoder.layers.{layer}.");
      let norm1_bias = if self.spec.norm_kind == NormKind::LayerNorm {
        self.weights.vector(&format!("{prefix}norm1.bias"), self.dim)?
      } else {
        empty
      };
      let norm2_bias = if self.spec.norm_kind == NormKind::LayerNorm {
        self.weights.vector(&format!("{prefix}norm2.bias"), self.dim)?
      } else {
        empty
      };
      layers.push(LayerWeights {
        int8: int8.and_then(|l| l.get(layer)),
        int4: None,
        tmac: None,
        wqkv: self
          .weights
          .matrix(&format!("{prefix}attn.Wqkv.weight"), qkv_out, self.dim)?,
        out_proj: self
          .weights
          .matrix(&format!("{prefix}attn.out_proj.weight"), self.dim, self.dim)?,
        norm1_weight: self.weights.vector(&format!("{prefix}norm1.weight"), self.dim)?,
        norm1_bias,
        norm2_weight: self.weights.vector(&format!("{prefix}norm2.weight"), self.dim)?,
        norm2_bias,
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
    let token_type_row0 = if self.has_token_type {
      &self
        .weights
        .matrix("embeddings.token_type_embeddings.weight", 2, self.dim)?[..self.dim]
    } else {
      empty
    };
    let (emb_ln_weight, emb_ln_bias) = if self.has_emb_ln {
      let w = self.weights.vector("emb_ln.weight", self.dim)?;
      let b = if self.spec.norm_kind == NormKind::LayerNorm {
        self.weights.vector("emb_ln.bias", self.dim)?
      } else {
        empty
      };
      (w, b)
    } else {
      (empty, empty)
    };
    Ok(ModelWeights {
      word_embeddings: self.weights.matrix(
        "embeddings.word_embeddings.weight",
        self.vocab_rows,
        self.dim,
      )?,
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

  fn classifier_head(&self) -> Result<SequenceClassifierHead<'_>, String> {
    let weight = self
      .weights
      .matrix(&self.head_weight_name, 1, self.dim)
      .or_else(|_| self.weights.vector(&self.head_weight_name, self.dim))?;
    let bias = if self.has_head_bias {
      self.weights.vector(&self.head_bias_name, 1)?[0]
    } else {
      0.0f32
    };
    let final_norm_weight = if self.has_final_norm {
      Some(self.weights.vector("final_norm.weight", self.dim)?)
    } else {
      None
    };
    let final_norm_bias = if self.has_final_norm_bias {
      Some(self.weights.vector("final_norm.bias", self.dim)?)
    } else {
      None
    };
    Ok(SequenceClassifierHead {
      final_norm_weight,
      final_norm_bias,
      weight,
      bias,
    })
  }

  /// Score `docs` against `query` under `path`, sharing the query-prefix KV cache once
  /// across all candidate documents on causal models.
  pub fn score_candidates(
    &self,
    query: &str,
    docs: &[&str],
    path: GemmPath<'_>,
  ) -> Result<Vec<f32>, String> {
    if docs.is_empty() {
      return Ok(Vec::new());
    }
    let mut prefix: Vec<u32> = Vec::new();
    let mut suffixes: Vec<Vec<u32>> = Vec::with_capacity(docs.len());
    for (idx, &doc) in docs.iter().enumerate() {
      let (p, s) = self
        .tokenizer
        .encode_prefix_and_suffix(query, doc, self.max_positions);
      if idx == 0 {
        prefix = p;
      }
      suffixes.push(s);
    }
    let borrowed: Vec<&[u32]> = suffixes.iter().map(Vec::as_slice).collect();
    let int8 = match path {
      GemmPath::Int8 => Some(self.int8_layers()?),
      _ => None,
    };
    let weights = self.model_weights(int8)?;
    let head = self.classifier_head()?;
    score_pairs_cached_prefix(&weights, &prefix, &borrowed, path, self.spec, &head)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::collections::BTreeMap;

  /// Synthesize a valid on-disk F32 safetensors + config.json + BPE tokenizer.json
  /// causal GQA+RMSNorm cross-encoder directory for deterministic end-to-end tests.
  pub(crate) fn write_tiny_causal_reranker(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let (dim, heads, kv_heads, inner, vocab) = (16usize, 4usize, 2usize, 32usize, 64usize);
    let head_dim = dim / heads;
    let qkv_out = dim + 2 * kv_heads * head_dim;

    let config = serde_json::json!({
      "model_type": "vorpal_reranker",
      "hidden_size": dim,
      "num_attention_heads": heads,
      "num_key_value_heads": kv_heads,
      "num_hidden_layers": 1,
      "intermediate_size": inner,
      "vocab_size": vocab,
      "max_position_embeddings": 128,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000.0,
      "causal": true,
      "use_rms_norm": true,
      "prenorm": true,
      "pooling": "last_token"
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    // Minimal valid ByteLevel BPE vocab covering printable ASCII + space (`Ġ`).
    let mut vocab_map = serde_json::Map::new();
    let mut next_id = 0u32;
    let chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_ :.\n";
    let table = super::super::tokenizer_bpe::byte_to_unicode_table();
    for b in chars.bytes() {
      let s = table[b as usize].to_string();
      if !vocab_map.contains_key(&s) && (next_id as usize) < vocab {
        vocab_map.insert(s, serde_json::Value::from(next_id));
        next_id += 1;
      }
    }
    let tok = serde_json::json!({
      "model": {
        "type": "BPE",
        "vocab": vocab_map,
        "merges": []
      },
      "added_tokens": []
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();

    let mut seed = 0xB4CE_0001u64;
    let mut det = |n: usize, scale: f32| -> Vec<f32> {
      (0..n)
        .map(|_| {
          seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
          (((seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0) * scale
        })
        .collect()
    };
    let mut tensors: BTreeMap<&str, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    tensors.insert("embeddings.word_embeddings.weight", (vec![vocab, dim], det(vocab * dim, 0.5)));
    tensors.insert("encoder.layers.0.attn.Wqkv.weight", (vec![qkv_out, dim], det(qkv_out * dim, 0.2)));
    tensors.insert("encoder.layers.0.attn.out_proj.weight", (vec![dim, dim], det(dim * dim, 0.2)));
    tensors.insert("encoder.layers.0.norm1.weight", (vec![dim], vec![1.0; dim]));
    tensors.insert("encoder.layers.0.norm2.weight", (vec![dim], vec![1.0; dim]));
    tensors.insert("encoder.layers.0.mlp.fc11.weight", (vec![inner, dim], det(inner * dim, 0.2)));
    tensors.insert("encoder.layers.0.mlp.fc12.weight", (vec![inner, dim], det(inner * dim, 0.2)));
    tensors.insert("encoder.layers.0.mlp.fc2.weight", (vec![dim, inner], det(dim * inner, 0.2)));
    tensors.insert("final_norm.weight", (vec![dim], vec![1.0; dim]));
    tensors.insert("score.weight", (vec![1, dim], det(dim, 0.5)));
    tensors.insert("score.bias", (vec![1], vec![0.05]));

    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, (shape, vals)) in &tensors {
      let start = data.len();
      for &v in vals {
        data.extend_from_slice(&v.to_le_bytes());
      }
      let end = data.len();
      header.insert(
        (*name).to_string(),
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
  fn cross_encoder_loads_scores_prefix_kv_and_refuses_corrupt_dir() {
    let dir = std::env::temp_dir().join(format!("vorpal-ce-test-{}", std::process::id()));
    write_tiny_causal_reranker(&dir);
    let ce = CrossEncoder::open(&dir).expect("opens synthetic causal reranker");
    assert_eq!(ce.spec().mask, AttentionMask::Causal);
    assert_eq!(ce.spec().norm_kind, NormKind::RmsNorm);
    assert_eq!(ce.spec().kv_heads, 2);

    let docs = ["fn alloc_skb() socket buffer", "fn free_page() memory reclaim"];
    let scores_i8 = ce.score_candidates("socket buffer", &docs, GemmPath::Int8).unwrap();
    let scores_f32 = ce.score_candidates("socket buffer", &docs, GemmPath::FixedOrder).unwrap();
    assert_eq!(scores_i8.len(), 2);
    assert!(scores_i8.iter().all(|s| s.is_finite()));
    assert_ne!(scores_i8[0].to_bits(), scores_i8[1].to_bits());
    assert!((scores_i8[0] - scores_f32[0]).abs() < 0.15);

    // Corrupt directory refuses cleanly with a typed error.
    let bad = dir.join("missing");
    assert!(CrossEncoder::open(&bad).is_err());
    let _ = std::fs::remove_dir_all(&dir);
  }
}
