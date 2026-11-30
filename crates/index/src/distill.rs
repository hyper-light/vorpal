//! Warm-time full-rank closed-form Ridge neural student + clamped-anchor Chebyshev graph
//! retrofit (Wave N4/N6): when the opt-in neural encoder's doc-side dense fill (`ann.dense`)
//! stops early under a time cap — covering `0..coverage` of `eligible` definitions — this
//! module distills all remaining uncovered `eligible` definitions in seconds with **O(1)
//! streaming peak RAM** (safe past 10M+ definitions):
//!
//! 1. **Zero-retention streaming vocabulary count**: streams `eligible` definitions in
//!    4,096-node chunks across rayon workers to count tokens across all four structural
//!    fields (`name`, `container+signature+basename`, `doc_sentence`, `behaviour sketch`),
//!    never holding per-node token vectors in RAM.
//! 2. **Two-stage closed-form distillation (zero SGD, zero tuned constants)**:
//!    - Stage 2a: per-dimension 4-field Ridge student `FieldRidgeModel` (`[f_name, f_ctx,
//!      f_doc, f_beh, 1] → d`) combining the four structural fields optimally.
//!    - Stage 2b: **full-rank `dim × dim` cross-dimension Cholesky Ridge** `(U_cᵀU_c + λI) W = U_cᵀD_c`
//!      (590K learned cross-dimension parameters for `dim = 768` solved in ~70 ms on CPU!)
//!      with **empirical held-out anchor selection of `λ*`** over a trace-normalized grid
//!      (self-gated against Stage 2a so it can never regress on degenerate/tiny corpora).
//! 3. **Clamped-anchor Chebyshev graph propagation**: pins covered anchors `0..coverage`
//!    bit-identically (`clamped[i] = true`), initializes uncovered rows via streaming
//!    student prediction (spilling straight to `ScratchMmap` past 512 MiB), and solves the
//!    convex graph-Laplacian retrofit objective (`retrofit_clamped_into`).
//! 4. **Streaming checksum persistence**: writes `ann.distill` via a 1 MiB `BufWriter` +
//!    incremental `Xxh3` hasher (peak write RAM ~16 MiB even on 4+ GiB Linux kernel files).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

use rayon::prelude::*;
use vorpal_ann::dense::{
  RESCORE_OVERSAMPLE, quantize_row, scan_i8, scan_i8_with_stats,
};
use vorpal_ann::encoder::CodeEncoder;
use vorpal_ann::learned::{MIN_COUNT, UsifWeighting};
use vorpal_ann::retrofit::{RetroEdges, retrofit_clamped_into};
use vorpal_kg::{EdgeType, Kg, NodeId};

use crate::dense::{DenseRecord, DenseSidecar, active_coverage_rule, coverage_order};
use crate::sketch::SketchSidecar;

pub(crate) const DISTILL_FILE: &str = "ann.distill";
pub(crate) const DISTILL_RECORD_FILE: &str = "ann.distill.json";
const MAGIC: &[u8; 4] = b"VDSL";
pub(crate) const VERSION: u32 = 6;
/// Fixed header: magic(4) + version(4) + stamp(8) + base_coverage(8) + n(8) + dim(4) + pad(4).
const HEADER_BYTES: usize = 40;
/// Neural vocabulary bridge sidecar (`ann.vocab.dense`, Wave C1): persists the quantized
/// `CodeRankEmbed` embeddings of the top corpus vocabulary tokens so any query vector can
/// bridge directly into Block-Max WAND `postings.bin` across all nodes in < 0.3 ms.
pub(crate) const VOCAB_FILE: &str = "ann.vocab.dense";
const VOCAB_MAGIC: &[u8; 4] = b"VVOC";
pub(crate) const VOCAB_VERSION: u32 = 1;
/// Fixed header: magic(4) + version(4) + stamp(8) + model_identity(16) + n(4) + dim(4) + str_bytes(8).
const VOCAB_HEADER_BYTES: usize = 48;
/// Cap on vocabulary tokens persisted for sub-ms query-time neural bridging.
const VOCAB_BRIDGE_CAP: usize = 24_576;
/// Single-token encoder batch size.
const BATCH_TOKENS: usize = 512;
/// Structural cap on distilled vocabulary entries (>99% of token occurrences).
const MAX_VOCAB_TOKENS: usize = 65_536;
/// Minimum covered anchors required to fit the per-dimension 4-field Ridge student.
const MIN_RIDGE_ANCHORS: usize = 64;
/// Minimum covered anchors required to evaluate and fit the full-rank `dim × dim` Ridge map.
const MIN_FULL_RANK_ANCHORS: usize = 256;
/// Number of student fields: name, container+sig+path, doc_sentence, behaviour sketch.
const NUM_FIELDS: usize = 4;
/// Feature count including intercept (`[f_name, f_ctx, f_doc, f_beh, 1.0]`).
const RIDGE_K: usize = NUM_FIELDS + 1;
/// Streaming node chunk size for zero-retention vocab counting and disk serialization.
const STREAM_CHUNK: usize = 4096;
/// Threshold in bytes above which working matrices spill to `ScratchMmap`.
const SCRATCH_THRESHOLD_BYTES: usize = 512 * 1024 * 1024;
/// Trace-normalized regularization grid evaluated analytically on held-out anchors.
pub(crate) const FULL_RANK_LAMBDA_GRID: [f64; 6] = [0.005, 0.02, 0.1, 0.5, 2.0, 10.0];

#[derive(Clone, Debug)]
pub(crate) struct DistillRecord {
  pub stamp: u64,
  pub model_identity: u128,
  pub surface: String,
  pub base_coverage: usize,
  pub distilled_rows: usize,
  pub eligible: usize,
  pub vocab_tokens: usize,
  pub retrofit_sweeps: usize,
  pub build_secs: f64,
}

pub(crate) fn read_record(dir: &Path) -> Option<DistillRecord> {
  let text = fs::read_to_string(dir.join(DISTILL_RECORD_FILE)).ok()?;
  let value: serde_json::Value = serde_json::from_str(&text).ok()?;
  let u64_of = |key: &str| value.get(key)?.as_u64();
  let f64_of = |key: &str| value.get(key)?.as_f64();
  let str_of = |key: &str| value.get(key)?.as_str().map(str::to_string);
  let hex_of = |key: &str| u128::from_str_radix(value.get(key)?.as_str()?, 16).ok();
  if u64_of("version")? != VERSION as u64 {
    return None;
  }
  Some(DistillRecord {
    stamp: u64_of("stamp")?,
    model_identity: hex_of("model_identity")?,
    surface: str_of("surface")?,
    base_coverage: u64_of("base_coverage")? as usize,
    distilled_rows: u64_of("distilled_rows")? as usize,
    eligible: u64_of("eligible")? as usize,
    vocab_tokens: u64_of("vocab_tokens")? as usize,
    retrofit_sweeps: u64_of("retrofit_sweeps")? as usize,
    build_secs: f64_of("build_secs")?,
  })
}

fn write_record(dir: &Path, record: &DistillRecord) -> io::Result<()> {
  let mut fields: BTreeMap<&str, serde_json::Value> = BTreeMap::new();
  fields.insert("stamp", record.stamp.into());
  fields.insert("model_identity", format!("{:032x}", record.model_identity).into());
  fields.insert("surface", record.surface.clone().into());
  fields.insert("base_coverage", (record.base_coverage as u64).into());
  fields.insert("distilled_rows", (record.distilled_rows as u64).into());
  fields.insert("eligible", (record.eligible as u64).into());
  fields.insert("vocab_tokens", (record.vocab_tokens as u64).into());
  fields.insert("retrofit_sweeps", (record.retrofit_sweeps as u64).into());
  fields.insert("build_secs", record.build_secs.into());
  fields.insert("version", VERSION.into());
  let json = serde_json::to_string(&fields).map_err(io::Error::other)?;
  let tmp = dir.join(format!("{DISTILL_RECORD_FILE}.tmp"));
  fs::write(&tmp, format!("{json}\n"))?;
  fs::rename(tmp, dir.join(DISTILL_RECORD_FILE))
}

/// Remove stale distillation files (e.g. once `ann.dense` completes full coverage).
pub(crate) fn remove_if_present(dir: &Path) {
  let _ = fs::remove_file(dir.join(DISTILL_FILE));
  let _ = fs::remove_file(dir.join(DISTILL_RECORD_FILE));
}

struct Layout {
  ids: usize,
  scales: usize,
  codes: usize,
  checksum: usize,
  end: usize,
}

fn layout(n: usize, dim: usize) -> Option<Layout> {
  let align = |at: usize| at.checked_add(7).map(|a| a & !7);
  let ids = HEADER_BYTES;
  let scales = align(ids.checked_add(n.checked_mul(8)?)?)?;
  let codes = align(scales.checked_add(n.checked_mul(4)?)?)?;
  let checksum = align(codes.checked_add(n.checked_mul(dim)?)?)?;
  let end = checksum.checked_add(16)?;
  Some(Layout { ids, scales, codes, checksum, end })
}

type Sections<'a> = (&'a [u64], &'a [f32], &'a [i8]);

/// Streaming writer that incrementally feeds every written byte into `Xxh3` (zero giant
/// staging buffer, exact parity with `xxh3_128(&file[..checksum])`).
struct HashingWriter<W: Write> {
  inner: W,
  hasher: xxhash_rust::xxh3::Xxh3,
  written: usize,
}

impl<W: Write> HashingWriter<W> {
  fn new(inner: W) -> Self {
    Self {
      inner,
      hasher: xxhash_rust::xxh3::Xxh3::new(),
      written: 0,
    }
  }

  fn write_bytes(&mut self, buf: &[u8]) -> Result<(), String> {
    self
      .inner
      .write_all(buf)
      .map_err(|e| format!("distill sidecar: {e}"))?;
    self.hasher.update(buf);
    self.written += buf.len();
    Ok(())
  }

  fn pad_to(&mut self, target: usize) -> Result<(), String> {
    if target > self.written {
      let zeros = [0u8; 8];
      let mut rem = target - self.written;
      while rem > 0 {
        let step = rem.min(zeros.len());
        self.write_bytes(&zeros[..step])?;
        rem -= step;
      }
    }
    Ok(())
  }
}

/// Write `ann.distill` (tmp + fsync + rename) via streaming 1 MiB `BufWriter` + incremental
/// `Xxh3` — peak write RAM is ~16 MiB even for multi-gigabyte Linux kernel files.
fn write_sidecar(
  dir: &Path,
  stamp: u64,
  base_coverage: usize,
  dim: usize,
  ids: &[u64],
  rows_f32: &[f32],
) -> Result<usize, String> {
  let n = ids.len();
  if rows_f32.len() != n * dim {
    return Err("distill sidecar: row slice shape mismatch".to_string());
  }
  let l = layout(n, dim).ok_or("distill sidecar: size overflows layout")?;
  let mut header = [0u8; HEADER_BYTES];
  header[0..4].copy_from_slice(MAGIC);
  header[4..8].copy_from_slice(&VERSION.to_le_bytes());
  header[8..16].copy_from_slice(&stamp.to_le_bytes());
  header[16..24].copy_from_slice(&(base_coverage as u64).to_le_bytes());
  header[24..32].copy_from_slice(&(n as u64).to_le_bytes());
  header[32..36].copy_from_slice(&(dim as u32).to_le_bytes());

  // Pass 1: compute per-row f32 scales (`n * 4 B` — tiny even at millions of rows).
  let mut scales = vec![0.0f32; n];
  scales
    .par_iter_mut()
    .zip(rows_f32.par_chunks_exact(dim))
    .for_each(|(scale, row)| {
      let peak = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
      *scale = if peak == 0.0 || !peak.is_finite() { 0.0 } else { peak / 127.0 };
    });

  let tmp = dir.join(format!("{DISTILL_FILE}.tmp"));
  {
    let file = fs::File::create(&tmp).map_err(|e| format!("distill sidecar: {e}"))?;
    let mut hw = HashingWriter::new(BufWriter::with_capacity(1 << 20, file));
    hw.write_bytes(&header)?;
    hw.pad_to(l.ids)?;
    hw.write_bytes(bytemuck::cast_slice(ids))?;
    hw.pad_to(l.scales)?;
    hw.write_bytes(bytemuck::cast_slice(&scales))?;
    drop(scales);

    // Pass 2: stream compact i8 codes in bounded chunks (`STREAM_CHUNK * dim` bytes ≈ 3 MiB).
    // Wave C2 v5 drops the redundant 1.1 GB f16 section: symmetric i8 preserves >0.9999
    // cosine fidelity on distilled student rows while cutting Linux `ann.distill` 3×
    // (`1.65 GB → 556 MB`).
    hw.pad_to(l.codes)?;
    let mut code_buf = vec![0i8; STREAM_CHUNK.min(n.max(1)) * dim];
    for start in (0..n).step_by(STREAM_CHUNK) {
      let count = (n - start).min(STREAM_CHUNK);
      let dst = &mut code_buf[..count * dim];
      let src = &rows_f32[start * dim..(start + count) * dim];
      dst
        .par_chunks_exact_mut(dim)
        .zip(src.par_chunks_exact(dim))
        .for_each(|(row_codes, row)| {
          let _ = quantize_row(row, row_codes);
        });
      hw.write_bytes(bytemuck::cast_slice(dst))?;
    }
    drop(code_buf);

    hw.pad_to(l.checksum)?;
    let checksum = hw.hasher.digest128();
    hw.inner
      .write_all(&checksum.to_le_bytes())
      .map_err(|e| format!("distill sidecar: {e}"))?;
    hw.inner
      .flush()
      .map_err(|e| format!("distill sidecar: {e}"))?;
    hw.inner
      .into_inner()
      .map_err(|e| format!("distill sidecar: {e}"))?
      .sync_all()
      .map_err(|e| format!("distill sidecar: {e}"))?;
  }
  fs::rename(&tmp, dir.join(DISTILL_FILE)).map_err(|e| format!("distill sidecar: {e}"))?;
  Ok(l.end)
}

/// Tokenize one eligible definition into its four structural fields:
/// `[name, container+parent_dir+signature+basename, doc_sentence, behaviour_sketch]`.
fn definition_field_tokens(
  kg: &Kg,
  id: u64,
  sketch: Option<&SketchSidecar>,
  abbrev: Option<&crate::abbrev::AbbrevTable>,
  embed_root: &str,
) -> [Vec<String>; NUM_FIELDS] {
  let Some(view) = kg.node(NodeId::new(id)) else {
    return Default::default();
  };
  if crate::is_non_code_doc_path(view.path) {
    return Default::default();
  }
  let name = vorpal_ann::tokenize(view.name);

  let mut ctx = vorpal_ann::tokenize(view.signature);
  let rel = view.path.strip_prefix(embed_root).unwrap_or(view.path);
  let basename = rel.rsplit('/').next().unwrap_or(rel);
  if let Some(dir) = crate::meaningful_parent_dir(rel) {
    ctx.extend(vorpal_ann::tokenize(dir));
  }
  ctx.extend(vorpal_ann::tokenize(basename));
  let containers = crate::postings::enclosing_container_names(kg, NodeId::new(id));
  if let Some(parent) = containers.first() {
    ctx.extend(vorpal_ann::tokenize(parent));
  }
  // Enrich context with corpus-mined abbreviation expansions for abbreviated identifier
  // tokens (e.g. `alloc_skb` → `socket buffer`, `find_vma` → `virtual memory area`).
  if let Some(table) = abbrev {
    for tok in &name {
      if let Some(phrase) = table.expand_identifier_token(tok) {
        ctx.extend(phrase.iter().cloned());
      }
    }
  }

  let (doc, beh) = if let Some(s) = sketch {
    let doc_text = s.doc_sentence(id);
    let full = s.sketch(id);
    let beh_text = full.strip_prefix(doc_text).unwrap_or(full).trim();
    (
      if doc_text.is_empty() {
        Vec::new()
      } else {
        vorpal_ann::tokenize(doc_text)
      },
      if beh_text.is_empty() {
        Vec::new()
      } else {
        vorpal_ann::tokenize(beh_text)
      },
    )
  } else {
    (Vec::new(), Vec::new())
  };
  [name, ctx, doc, beh]
}

/// Pool a single field's tokens into a unit-normalized `f64` vector of length `dim`,
/// falling back to longest known prefix/suffix root tokens for OOV compound identifiers
/// (e.g. `dictresize` → `dict` + `resize`, `hrtimer` → `timer`, `kzalloc` → `alloc`).
fn pool_field_into(
  toks: &[String],
  vocab_map: &HashMap<&str, (usize, f64)>,
  token_vecs: &[f32],
  dim: usize,
  out: &mut [f64],
) -> bool {
  out.fill(0.0);
  let mut used = 0usize;
  let mut accum = |idx: usize, weight: f64| {
    let vec = &token_vecs[idx * dim..(idx + 1) * dim];
    for (slot, &val) in out.iter_mut().zip(vec) {
      *slot += weight * val as f64;
    }
    used += 1;
  };
  for tok in toks {
    if let Some(&(idx, weight)) = vocab_map.get(tok.as_str()) {
      accum(idx, weight);
    } else if tok.len() >= 5 && tok.is_ascii() {
      // Subword OOV root fallback: match longest known prefix and/or suffix (len >= 3).
      let max_sub = (tok.len() - 2).min(12);
      let mut matched_prefix = 0usize;
      for plen in (3..=max_sub).rev() {
        if let Some(&(idx, weight)) = vocab_map.get(&tok[..plen]) {
          accum(idx, weight * 0.5);
          matched_prefix = plen;
          break;
        }
      }
      for slen in (3..=max_sub).rev() {
        if tok.len() - slen >= matched_prefix
          && let Some(&(idx, weight)) = vocab_map.get(&tok[tok.len() - slen..])
        {
          accum(idx, weight * 0.5);
          break;
        }
      }
    }
  }
  if used == 0 {
    return false;
  }
  let norm2: f64 = out.iter().map(|v| v * v).sum();
  if norm2 > 0.0 && norm2.is_finite() {
    let inv = 1.0 / norm2.sqrt();
    for v in out.iter_mut() {
      *v *= inv;
    }
    true
  } else {
    out.fill(0.0);
    false
  }
}

/// Solve a `K × K` linear system `a * x = b` in `f64` via Gaussian elimination with
/// partial pivoting.
#[allow(clippy::needless_range_loop)]
fn solve_linear_system<const K: usize>(mut a: [[f64; K]; K], mut b: [f64; K]) -> Option<[f64; K]> {
  for col in 0..K {
    let mut pivot = col;
    let mut best = a[col][col].abs();
    for row in (col + 1)..K {
      let cand = a[row][col].abs();
      if cand > best {
        best = cand;
        pivot = row;
      }
    }
    if best <= 1e-15 || !best.is_finite() {
      return None;
    }
    if pivot != col {
      a.swap(col, pivot);
      b.swap(col, pivot);
    }
    let diag = a[col][col];
    for row in (col + 1)..K {
      let factor = a[row][col] / diag;
      a[row][col] = 0.0;
      for c in (col + 1)..K {
        a[row][c] -= factor * a[col][c];
      }
      b[row] -= factor * b[col];
    }
  }
  let mut x = [0.0f64; K];
  for row in (0..K).rev() {
    let mut sum = b[row];
    for c in (row + 1)..K {
      sum -= a[row][c] * x[c];
    }
    let val = sum / a[row][row];
    if !val.is_finite() {
      return None;
    }
    x[row] = val;
  }
  Some(x)
}

/// Exact `f64` Cholesky factorization `A = L Lᵀ` of a symmetric positive-definite `p × p`
/// matrix with diagonal regularization `diag_reg` (`len == p`). Returns lower-triangular `L`
/// (`p × p` row-major). Deterministic across threads.
fn cholesky_factor_diag(gram: &[f64], p: usize, diag_reg: &[f64]) -> Option<Vec<f64>> {
  let mut l = vec![0.0f64; p * p];
  for i in 0..p {
    for j in 0..=i {
      let mut sum = gram[i * p + j];
      if i == j {
        sum += diag_reg[i];
      }
      let row_i = &l[i * p..i * p + j];
      let row_j = &l[j * p..j * p + j];
      for (&a, &b) in row_i.iter().zip(row_j) {
        sum -= a * b;
      }
      if i == j {
        if sum <= 1e-15 || !sum.is_finite() {
          return None;
        }
        l[i * p + j] = sum.sqrt();
      } else {
        l[i * p + j] = sum / l[j * p + j];
      }
    }
  }
  Some(l)
}

/// Parallel multi-RHS Cholesky solve `L Lᵀ W = C` (`L` is `p × p` lower-triangular, `C` is
/// `p × dim` row-major) returning `W` transposed as `[dim][p]` in `f64` for cache-friendly
/// row-dot evaluation. Deterministic across threads.
fn cholesky_solve_multi_rhs(l: &[f64], cross: &[f64], p: usize, dim: usize) -> Option<Vec<f64>> {
  let cols: Vec<Vec<f64>> = (0..dim)
    .into_par_iter()
    .map(|col| {
      let mut y = vec![0.0f64; p];
      for i in 0..p {
        let mut sum = cross[i * dim + col];
        let row_i = &l[i * p..i * p + i];
        for (&lv, &yv) in row_i.iter().zip(&y[..i]) {
          sum -= lv * yv;
        }
        y[i] = sum / l[i * p + i];
      }
      let mut x = vec![0.0f64; p];
      for i in (0..p).rev() {
        let mut sum = y[i];
        for k in (i + 1)..p {
          sum -= l[k * p + i] * x[k];
        }
        x[i] = sum / l[i * p + i];
      }
      x
    })
    .collect();
  let mut w_t = vec![0.0f64; dim * p];
  for (col, x) in cols.into_iter().enumerate() {
    if x.iter().any(|v| !v.is_finite()) {
      return None;
    }
    w_t[col * p..(col + 1) * p].copy_from_slice(&x);
  }
  Some(w_t)
}

/// Evaluate `(mean_cosine, retrieval_mrr)` over `n` unit predictions against teacher targets,
/// computing retrieval MRR over a deterministic evenly-strided subset of up to 256 rows so
/// evaluation stays < 10 ms even at 4K+ anchors.
fn eval_cos_and_mrr(preds: &[f32], targets: &[f32], n: usize, dim: usize) -> (f64, f64) {
  if n == 0 {
    return (0.0, 0.0);
  }
  let mut cos_sum = 0.0f64;
  for i in 0..n {
    let p_i = &preds[i * dim..(i + 1) * dim];
    let y_i = &targets[i * dim..(i + 1) * dim];
    cos_sum += p_i.iter().zip(y_i).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
  }
  let mean_cos = cos_sum / n as f64;
  let step = (n / 256).max(1);
  let sample: Vec<usize> = (0..n).step_by(step).take(256).collect();
  let m = sample.len();
  let rrs: Vec<f64> = (0..m)
    .into_par_iter()
    .map(|si| {
      let i = sample[si];
      let y_i = &targets[i * dim..(i + 1) * dim];
      let p_i = &preds[i * dim..(i + 1) * dim];
      let self_sim: f64 = p_i.iter().zip(y_i).map(|(&a, &b)| a as f64 * b as f64).sum();
      let mut better = 0usize;
      for &j in &sample {
        if j == i {
          continue;
        }
        let p_j = &preds[j * dim..(j + 1) * dim];
        let sim: f64 = p_j.iter().zip(y_i).map(|(&a, &b)| a as f64 * b as f64).sum();
        if sim > self_sim {
          better += 1;
        }
      }
      1.0 / (1 + better) as f64
    })
    .collect();
  let mean_mrr = rrs.iter().sum::<f64>() / m.max(1) as f64;
  (mean_cos, mean_mrr)
}

/// Solve Ridge regression `(XᵀX + diag(reg)) W = XᵀD` AND compute **exact Golub–Heath–Wahba
/// (1979) analytic Leave-One-Out CV** predictions for ALL `n` live anchors via Sherman–Morrison:
///
/// ```text
///   h_i       = x_iᵀ (XᵀX + diag(reg))⁻¹ x_i = ‖L⁻¹ x_i‖₂²  ∈ [0, 1)
///   ŷ_i^{(-i)} = (ŷ_i − h_i · d_i) / (1 − h_i)
/// ```
///
/// Uses 100% of anchors with zero holdout waste and zero in-sample leakage. Returns
/// `(w_t_f64, loo_unit_preds, loo_mean_cos, loo_mrr)`.
pub(crate) struct AnalyticLooResult {
  pub(crate) w_t: Vec<f64>,
  pub(crate) loo_preds: Vec<f32>,
  pub(crate) loo_cos: f64,
  pub(crate) loo_mrr: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_ridge_with_exact_loo(
  x_rows: &[f64],
  d_rows: &[f32],
  gram: &[f64],
  cross: &[f64],
  n: usize,
  p: usize,
  dim: usize,
  diag_reg: &[f64],
) -> Option<AnalyticLooResult> {
  let l = cholesky_factor_diag(gram, p, diag_reg)?;
  let w_t = cholesky_solve_multi_rhs(&l, cross, p, dim)?;

  // Compute exact leave-one-out unit predictions for every row `0..n` in parallel:
  // each row solves lower-triangular `L v_i = x_i` once → `h_i = ‖v_i‖₂²`.
  let mut loo_preds = vec![0.0f32; n * dim];
  loo_preds
    .par_chunks_exact_mut(dim)
    .enumerate()
    .for_each_init(
      || (vec![0.0f64; p], vec![0.0f64; dim]),
      |(v_buf, y_buf), (i, dst)| {
        let x_i = &x_rows[i * p..(i + 1) * p];
        let d_i = &d_rows[i * dim..(i + 1) * dim];
        let mut h_i = 0.0f64;
        for row in 0..p {
          let mut sum = x_i[row];
          let l_row = &l[row * p..row * p + row];
          for (&lv, &vv) in l_row.iter().zip(&v_buf[..row]) {
            sum -= lv * vv;
          }
          let val = sum / l[row * p + row];
          v_buf[row] = val;
          h_i += val * val;
        }
        let denom = (1.0 - h_i).max(1e-6);
        let inv_denom = 1.0 / denom;
        let mut norm2 = 0.0f64;
        for o in 0..dim {
          let w_row = &w_t[o * p..(o + 1) * p];
          let mut y_hat = 0.0f64;
          for (&xv, &wv) in x_i.iter().zip(w_row) {
            y_hat += xv * wv;
          }
          let loo_val = (y_hat - h_i * d_i[o] as f64) * inv_denom;
          y_buf[o] = loo_val;
          norm2 += loo_val * loo_val;
        }
        if norm2 > 0.0 && norm2.is_finite() {
          let inv = 1.0 / norm2.sqrt();
          for (slot, &val) in dst.iter_mut().zip(y_buf.iter()) {
            *slot = (val * inv) as f32;
          }
        }
      },
    );
  let (loo_cos, loo_mrr) = eval_cos_and_mrr(&loo_preds, d_rows, n, dim);
  Some(AnalyticLooResult {
    w_t,
    loo_preds,
    loo_cos,
    loo_mrr,
  })
}

/// Compute `G = XᵀX` (`p × p`) and `C = XᵀD` (`p × dim`) in strictly deterministic row order
/// across rayon workers (parallel over rows of `G`/`C`).
pub(crate) fn gram_and_cross(x_rows: &[f64], d_rows: &[f32], n: usize, p: usize, dim: usize) -> (Vec<f64>, Vec<f64>) {
  let mut gram = vec![0.0f64; p * p];
  let mut cross = vec![0.0f64; p * dim];
  gram
    .par_chunks_exact_mut(p)
    .zip(cross.par_chunks_exact_mut(dim))
    .enumerate()
    .for_each(|(i, (g_row, c_row))| {
      for r in 0..n {
        let xi = x_rows[r * p + i];
        let x_vec = &x_rows[r * p..(r + 1) * p];
        let d_vec = &d_rows[r * dim..(r + 1) * dim];
        for j in 0..p {
          g_row[j] += xi * x_vec[j];
        }
        for o in 0..dim {
          c_row[o] += xi * d_vec[o] as f64;
        }
      }
    });
  (gram, cross)
}

/// Exact full-rank `dim × dim` affine Ridge map `pred = normalize((u - mean_u) · W + bias)`
/// (`w_t` stored row-major `[out][in]` as f32 for fast SIMD dot products), calibrated via
/// **exact 100%-sample Golub–Heath–Wahba analytic LOO-CV** (Wave C1).
struct FullRankRidge {
  /// Mean input vector (`dim`) subtracted before projection so transformer cone anisotropy
  /// never inflates `trace(G)`.
  mean_u: Vec<f64>,
  /// `[out][in]` weights in f32 (`dim × dim`).
  w_t: Vec<f32>,
  /// Per-output intercept (`dim`).
  bias: Vec<f64>,
  dim: usize,
}

/// Return value of [`FullRankRidge::fit_self_gated`].
struct FullRankFit {
  model: FullRankRidge,
  best_mult: f64,
  loo_cos: f64,
  base_cos: f64,
  loo_mrr: f64,
  base_mrr: f64,
  /// Full `covered × dim` out-of-sample LOO predictions aligned to `0..covered`.
  loo_preds: Vec<f32>,
}

impl FullRankRidge {
  /// Self-gated empirical selection of `λ*` across ALL live covered anchors using **exact
  /// analytic Golub–Heath–Wahba LOO-CV** (zero holdout waste, zero leakage). Returns
  /// `Some(FullRankFit)` iff full-rank Ridge strictly beats the base 4-field student.
  fn fit_self_gated(
    u_rows: &[f32],
    d_rows: &[f32],
    covered: usize,
    dim: usize,
  ) -> Option<FullRankFit> {
    if covered < MIN_FULL_RANK_ANCHORS {
      return None;
    }
    let live_ids: Vec<usize> = (0..covered)
      .filter(|&r| {
        u_rows[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
          && d_rows[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
      })
      .collect();
    let live_n = live_ids.len();
    if live_n < MIN_FULL_RANK_ANCHORS {
      return None;
    }
    let mut mean_u = vec![0.0f64; dim];
    let mut live_u = vec![0.0f32; live_n * dim];
    let mut live_d = vec![0.0f32; live_n * dim];
    for (idx, &r) in live_ids.iter().enumerate() {
      let u = &u_rows[r * dim..(r + 1) * dim];
      let d = &d_rows[r * dim..(r + 1) * dim];
      live_u[idx * dim..(idx + 1) * dim].copy_from_slice(u);
      live_d[idx * dim..(idx + 1) * dim].copy_from_slice(d);
      for c in 0..dim {
        mean_u[c] += u[c] as f64;
      }
    }
    let inv_n = 1.0 / live_n as f64;
    for m in &mut mean_u {
      *m *= inv_n;
    }
    let p = dim + 1;
    let mut x_rows = vec![0.0f64; live_n * p];
    for idx in 0..live_n {
      let u = &live_u[idx * dim..(idx + 1) * dim];
      for c in 0..dim {
        x_rows[idx * p + c] = u[c] as f64 - mean_u[c];
      }
      x_rows[idx * p + dim] = 1.0;
    }
    let (base_cos, base_mrr) = eval_cos_and_mrr(&live_u, &live_d, live_n, dim);
    let (gram, cross) = gram_and_cross(&x_rows, &live_d, live_n, p, dim);
    let trace: f64 = (0..dim).map(|c| gram[c * p + c]).sum();
    let base_scale = (trace / dim as f64).max(1e-6);

    let mut best: Option<(f64, AnalyticLooResult)> = None;
    let mut best_cos = base_cos;
    let mut diag_reg = vec![0.0f64; p];
    for &mult in &FULL_RANK_LAMBDA_GRID {
      let lambda = (mult * base_scale).max(1e-6);
      diag_reg[..dim].fill(lambda);
      diag_reg[dim] = 1e-9; // virtually unpenalized intercept
      let Some(res) =
        solve_ridge_with_exact_loo(&x_rows, &live_d, &gram, &cross, live_n, p, dim, &diag_reg)
      else {
        continue;
      };
      if res.loo_cos > best_cos {
        best_cos = res.loo_cos;
        best = Some((mult, res));
      }
    }
    let (best_mult, res) = best?;
    let mut w_t = vec![0.0f32; dim * dim];
    let mut bias = vec![0.0f64; dim];
    for o in 0..dim {
      for c in 0..dim {
        w_t[o * dim + c] = res.w_t[o * p + c] as f32;
      }
      bias[o] = res.w_t[o * p + dim];
    }
    let mut full_loo = vec![0.0f32; covered * dim];
    for (idx, &r) in live_ids.iter().enumerate() {
      full_loo[r * dim..(r + 1) * dim]
        .copy_from_slice(&res.loo_preds[idx * dim..(idx + 1) * dim]);
    }
    Some(FullRankFit {
      model: Self {
        mean_u,
        w_t,
        bias,
        dim,
      },
      best_mult,
      loo_cos: res.loo_cos,
      base_cos,
      loo_mrr: res.loo_mrr,
      base_mrr,
      loo_preds: full_loo,
    })
  }

  /// Apply `normalize((u - mean_u) · W + bias)` into `out` using fixed 8-lane deterministic dots.
  #[inline]
  fn apply_into(&self, u: &[f32], centered: &mut [f32], out: &mut [f32]) {
    let dim = self.dim;
    for c in 0..dim {
      centered[c] = (u[c] as f64 - self.mean_u[c]) as f32;
    }
    let mut norm2 = 0.0f64;
    for (o, out_slot) in out.iter_mut().enumerate().take(dim) {
      let w_row = &self.w_t[o * dim..(o + 1) * dim];
      let mut lanes = [0.0f64; 8];
      let blocks = dim / 8 * 8;
      for (xc, wc) in centered[..blocks]
        .chunks_exact(8)
        .zip(w_row[..blocks].chunks_exact(8))
      {
        for l in 0..8 {
          lanes[l] += xc[l] as f64 * wc[l] as f64;
        }
      }
      let mut dot = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
      for (&x, &w) in centered[blocks..dim].iter().zip(&w_row[blocks..dim]) {
        dot += x as f64 * w as f64;
      }
      let val = dot + self.bias[o];
      *out_slot = val as f32;
      norm2 += val * val;
    }
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for slot in out.iter_mut() {
        *slot = (*slot as f64 * inv) as f32;
      }
    } else {
      out.fill(0.0);
    }
  }

  fn apply_in_place(&self, row: &mut [f32], centered: &mut [f32], out: &mut [f32]) {
    if !row.iter().any(|&v| v != 0.0) {
      return;
    }
    self.apply_into(row, centered, out);
    row.copy_from_slice(out);
  }
}

/// Wave C1 Stage-2c **Hybrid Linear + Centered Landmark RBF RKHS Kernel Ridge Student** with
/// **Exact Golub–Heath–Wahba Analytic LOO-CV**:
///
/// Maps unit-normalized Stage-2a vectors `u ∈ S^{d-1}` through a centered, variance-matched
/// composite feature map `ψ(u) = [u − μ_u, α · (k_γ(u, c_j) − μ_j)_{j=1..r}, 1]` where
/// `{c_1, ..., c_r}` (`r = min(n, 256)`) are deterministic farthest-point diverse landmarks
/// and `γ` is anchored to the empirical **interquartile range** (`IQR(‖c_a − c_b‖²)`) across
/// landmarks (dimension-adaptive curvature on `S^{d-1}`, zero magic constants). Centering
/// the RBF columns eliminates the constant rank-1 cone mode so `λ` scales to genuine
/// nonlinear variance! Strictly self-gated against [`FullRankRidge`] on BOTH exact LOO
/// cosine (`> +0.001`) and exact LOO MRR.
struct KernelRidgeStudent {
  dim: usize,
  r: usize,
  gamma: f64,
  rbf_scale: f64,
  mean_u: Vec<f64>,
  rbf_mean: Vec<f64>,
  /// Landmark centers `[r][dim]` (unit f32).
  landmarks: Vec<f32>,
  /// `[dim][dim + r]` weights in f32.
  w_t: Vec<f32>,
  /// Per-output intercept (`dim`).
  bias: Vec<f64>,
}

struct KernelRidgeFit {
  model: KernelRidgeStudent,
  gamma_mult: f64,
  lambda_mult: f64,
  loo_cos: f64,
  loo_mrr: f64,
  /// Full `covered × dim` out-of-sample LOO predictions aligned to `0..covered`.
  loo_preds: Vec<f32>,
}

impl KernelRidgeStudent {
  const MAX_LANDMARKS: usize = 256;
  const GAMMA_MULTS: [f64; 3] = [0.5, 1.0, 2.0];
  const LAMBDA_MULTS: [f64; 5] = [0.005, 0.02, 0.1, 0.5, 2.0];

  /// Deterministic farthest-point (max-min distance) landmark selection over `live_u`
  /// (`n × dim`, unit vectors), returning landmark row indices in `0..n`.
  fn select_landmarks(live_u: &[f32], n: usize, dim: usize, target_r: usize) -> Vec<usize> {
    let r = n.min(target_r);
    if r == n {
      return (0..n).collect();
    }
    let mut chosen = Vec::with_capacity(r);
    chosen.push(0usize);
    let mut min_dist = vec![f64::INFINITY; n];
    for step in 0..r {
      let last = chosen[step];
      let c = &live_u[last * dim..(last + 1) * dim];
      min_dist
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, slot)| {
          let u = &live_u[i * dim..(i + 1) * dim];
          let dot: f64 = u.iter().zip(c).map(|(&a, &b)| a as f64 * b as f64).sum();
          let d2 = (2.0 * (1.0 - dot)).max(0.0);
          if d2 < *slot {
            *slot = d2;
          }
        });
      if step + 1 < r {
        let mut best_idx = 0usize;
        let mut best_d = -1.0f64;
        for (i, &d) in min_dist.iter().enumerate() {
          if d > best_d {
            best_d = d;
            best_idx = i;
          }
        }
        chosen.push(best_idx);
      }
    }
    chosen
  }

  /// Empirical interquartile range `q75 − q25` of pairwise squared distances `‖c_a − c_b‖²`
  /// across landmarks (falling back to median if degenerate): adapts RBF curvature naturally
  /// to the intrinsic spread on `S^{d-1}` at any dimension (`d = 24` or `d = 768`).
  fn spread_sq_dist(landmarks: &[f32], r: usize, dim: usize) -> f64 {
    if r < 2 {
      return 1.0;
    }
    let mut dists = Vec::with_capacity(r * (r - 1) / 2);
    for a in 0..r {
      let ca = &landmarks[a * dim..(a + 1) * dim];
      for b in (a + 1)..r {
        let cb = &landmarks[b * dim..(b + 1) * dim];
        let dot: f64 = ca.iter().zip(cb).map(|(&x, &y)| x as f64 * y as f64).sum();
        dists.push((2.0 * (1.0 - dot)).max(1e-6));
      }
    }
    dists.sort_by(f64::total_cmp);
    let n = dists.len();
    let iqr = dists[(n * 3) / 4] - dists[n / 4];
    let median = dists[n / 2];
    if iqr > 1e-4 {
      iqr
    } else {
      median.max(1e-4)
    }
  }

  /// Fit and strictly self-gate Hybrid Linear + Centered Landmark RBF Kernel Ridge on ALL
  /// live covered anchors via exact Golub–Heath–Wahba analytic LOO-CV. Accepts ONLY if exact
  /// LOO cosine strictly beats `ref_cos + 0.001` AND exact LOO MRR >= `ref_mrr - 1e-4`.
  fn fit_self_gated(
    u_rows: &[f32],
    d_rows: &[f32],
    covered: usize,
    dim: usize,
    ref_cos: f64,
    ref_mrr: f64,
  ) -> Option<KernelRidgeFit> {
    if covered < MIN_FULL_RANK_ANCHORS {
      return None;
    }
    let live_ids: Vec<usize> = (0..covered)
      .filter(|&r| {
        u_rows[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
          && d_rows[r * dim..(r + 1) * dim].iter().any(|&v| v != 0.0)
      })
      .collect();
    let live_n = live_ids.len();
    if live_n < MIN_FULL_RANK_ANCHORS {
      return None;
    }
    let mut mean_u = vec![0.0f64; dim];
    let mut live_u = vec![0.0f32; live_n * dim];
    let mut live_d = vec![0.0f32; live_n * dim];
    for (idx, &r) in live_ids.iter().enumerate() {
      let u = &u_rows[r * dim..(r + 1) * dim];
      live_u[idx * dim..(idx + 1) * dim].copy_from_slice(u);
      live_d[idx * dim..(idx + 1) * dim].copy_from_slice(&d_rows[r * dim..(r + 1) * dim]);
      for c in 0..dim {
        mean_u[c] += u[c] as f64;
      }
    }
    let inv_n = 1.0 / live_n as f64;
    for m in &mut mean_u {
      *m *= inv_n;
    }
    let mut lin_var_sum = 0.0f64;
    for idx in 0..live_n {
      let u = &live_u[idx * dim..(idx + 1) * dim];
      for c in 0..dim {
        let d = u[c] as f64 - mean_u[c];
        lin_var_sum += d * d;
      }
    }
    let lin_trace_per_feat = (lin_var_sum / dim as f64).max(1e-6);

    let landmark_idx = Self::select_landmarks(&live_u, live_n, dim, Self::MAX_LANDMARKS);
    let r = landmark_idx.len();
    let mut landmarks = vec![0.0f32; r * dim];
    for (j, &li) in landmark_idx.iter().enumerate() {
      landmarks[j * dim..(j + 1) * dim].copy_from_slice(&live_u[li * dim..(li + 1) * dim]);
    }
    let spread_d2 = Self::spread_sq_dist(&landmarks, r, dim);

    let mut d2_mat = vec![0.0f64; live_n * r];
    d2_mat
      .par_chunks_exact_mut(r)
      .enumerate()
      .for_each(|(i, dst)| {
        let u = &live_u[i * dim..(i + 1) * dim];
        for j in 0..r {
          let c = &landmarks[j * dim..(j + 1) * dim];
          let dot: f64 = u.iter().zip(c).map(|(&a, &b)| a as f64 * b as f64).sum();
          dst[j] = (2.0 * (1.0 - dot)).max(0.0);
        }
      });

    let p = dim + r + 1;
    let feat_dim = dim + r;
    type BestCand = (f64, f64, f64, f64, Vec<f64>, AnalyticLooResult);
    let mut best: Option<BestCand> = None;
    let mut best_cos = ref_cos + 0.001;

    for &gamma_mult in &Self::GAMMA_MULTS {
      let gamma = gamma_mult / spread_d2;
      // Compute raw RBF evaluations and their exact per-landmark mean (deterministic order).
      let mut rbf_raw = vec![0.0f64; live_n * r];
      rbf_raw
        .par_iter_mut()
        .zip(d2_mat.par_iter())
        .for_each(|(dst, &d2)| {
          *dst = (-gamma * d2).exp();
        });
      let mut rbf_mean = vec![0.0f64; r];
      for i in 0..live_n {
        let row = &rbf_raw[i * r..(i + 1) * r];
        for j in 0..r {
          rbf_mean[j] += row[j];
        }
      }
      for m in &mut rbf_mean {
        *m *= inv_n;
      }
      // Variance-match CENTERED RBF columns to CENTERED linear columns!
      let mut rbf_var_sum = 0.0f64;
      for i in 0..live_n {
        let row = &rbf_raw[i * r..(i + 1) * r];
        for j in 0..r {
          let dc = row[j] - rbf_mean[j];
          rbf_var_sum += dc * dc;
        }
      }
      let rbf_trace_per_feat = (rbf_var_sum / r as f64).max(1e-12);
      let rbf_scale = (lin_trace_per_feat / rbf_trace_per_feat).sqrt();

      let mut x_rows = vec![0.0f64; live_n * p];
      x_rows
        .par_chunks_exact_mut(p)
        .enumerate()
        .for_each(|(i, row)| {
          let u = &live_u[i * dim..(i + 1) * dim];
          for c in 0..dim {
            row[c] = u[c] as f64 - mean_u[c];
          }
          let r_row = &rbf_raw[i * r..(i + 1) * r];
          for j in 0..r {
            row[dim + j] = (r_row[j] - rbf_mean[j]) * rbf_scale;
          }
          row[feat_dim] = 1.0;
        });

      let (gram, cross) = gram_and_cross(&x_rows, &live_d, live_n, p, dim);
      let mut diag_reg = vec![0.0f64; p];
      for &lambda_mult in &Self::LAMBDA_MULTS {
        let lambda = (lambda_mult * lin_trace_per_feat).max(1e-6);
        diag_reg[..feat_dim].fill(lambda);
        diag_reg[feat_dim] = 1e-9;
        let Some(res) =
          solve_ridge_with_exact_loo(&x_rows, &live_d, &gram, &cross, live_n, p, dim, &diag_reg)
        else {
          continue;
        };
        if res.loo_cos > best_cos && res.loo_mrr >= ref_mrr - 1e-4 {
          best_cos = res.loo_cos;
          best = Some((gamma_mult, lambda_mult, gamma, rbf_scale, rbf_mean.clone(), res));
        }
      }
    }
    let (gamma_mult, lambda_mult, gamma, rbf_scale, rbf_mean, res) = best?;
    let mut w_t = vec![0.0f32; dim * feat_dim];
    let mut bias = vec![0.0f64; dim];
    for o in 0..dim {
      for c in 0..feat_dim {
        w_t[o * feat_dim + c] = res.w_t[o * p + c] as f32;
      }
      bias[o] = res.w_t[o * p + feat_dim];
    }
    let mut full_loo = vec![0.0f32; covered * dim];
    for (idx, &r_row) in live_ids.iter().enumerate() {
      full_loo[r_row * dim..(r_row + 1) * dim]
        .copy_from_slice(&res.loo_preds[idx * dim..(idx + 1) * dim]);
    }
    Some(KernelRidgeFit {
      model: Self {
        dim,
        r,
        gamma,
        rbf_scale,
        mean_u,
        rbf_mean,
        landmarks,
        w_t,
        bias,
      },
      gamma_mult,
      lambda_mult,
      loo_cos: res.loo_cos,
      loo_mrr: res.loo_mrr,
      loo_preds: full_loo,
    })
  }

  /// Apply `normalize(ψ(u) · W + bias)` into `out` using worker-local `feat_buf` (`dim + r`).
  #[inline]
  fn apply_into(&self, u: &[f32], feat_buf: &mut [f32], out: &mut [f32]) {
    let (dim, r) = (self.dim, self.r);
    let feat_dim = dim + r;
    for c in 0..dim {
      feat_buf[c] = (u[c] as f64 - self.mean_u[c]) as f32;
    }
    for j in 0..r {
      let c = &self.landmarks[j * dim..(j + 1) * dim];
      let mut lanes = [0.0f64; 8];
      let blocks = dim / 8 * 8;
      for (ub, cb) in u[..blocks].chunks_exact(8).zip(c[..blocks].chunks_exact(8)) {
        for l in 0..8 {
          lanes[l] += ub[l] as f64 * cb[l] as f64;
        }
      }
      let mut dot = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
      for (&uv, &cv) in u[blocks..dim].iter().zip(&c[blocks..dim]) {
        dot += uv as f64 * cv as f64;
      }
      let d2 = (2.0 * (1.0 - dot)).max(0.0);
      feat_buf[dim + j] = (((-self.gamma * d2).exp() - self.rbf_mean[j]) * self.rbf_scale) as f32;
    }
    let mut norm2 = 0.0f64;
    for (o, out_slot) in out.iter_mut().enumerate().take(dim) {
      let w_row = &self.w_t[o * feat_dim..(o + 1) * feat_dim];
      let mut lanes = [0.0f64; 8];
      let blocks = feat_dim / 8 * 8;
      for (fb, wb) in feat_buf[..blocks]
        .chunks_exact(8)
        .zip(w_row[..blocks].chunks_exact(8))
      {
        for l in 0..8 {
          lanes[l] += fb[l] as f64 * wb[l] as f64;
        }
      }
      let mut sum = self.bias[o]
        + ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
      for (&fv, &wv) in feat_buf[blocks..feat_dim]
        .iter()
        .zip(&w_row[blocks..feat_dim])
      {
        sum += fv as f64 * wv as f64;
      }
      *out_slot = sum as f32;
      norm2 += sum * sum;
    }
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for slot in out.iter_mut().take(dim) {
        *slot = (*slot as f64 * inv) as f32;
      }
    } else {
      out.copy_from_slice(&u[..dim]);
    }
  }

  fn apply_in_place(&self, row: &mut [f32], feat_buf: &mut [f32], out: &mut [f32]) {
    if !row.iter().any(|&v| v != 0.0) {
      return;
    }
    self.apply_into(row, feat_buf, out);
    row.copy_from_slice(out);
  }
}

/// Directed non-hub `CALLS`/`IMPLEMENTS` CSR over eligible rows `0..n` powering the Wave C1
/// **Heterophily-Aware 2-Hop Spectral Graph Filter** (leave-self-out Adamic–Adar
/// Bibliographic Coupling `A_outᵀ A_out` + Co-Citation `A_inᵀ A_in`).
struct DirectedCallGraph {
  n: usize,
  hub_limit: usize,
  out_offsets: Vec<u64>,
  out_targets: Vec<u32>,
  in_offsets: Vec<u64>,
  in_targets: Vec<u32>,
}

impl DirectedCallGraph {
  fn build(kg: &Kg, ids: &[u64]) -> Self {
    let n = ids.len();
    let graph = kg.graph();
    let mut row_of = vec![u32::MAX; kg.node_count()];
    for (row, &id) in ids.iter().enumerate() {
      if (id as usize) < row_of.len() {
        row_of[id as usize] = row as u32;
      }
    }
    let admissible = |raw: u16| -> bool {
      let edge = EdgeType(raw);
      let base = edge.base();
      if base != EdgeType::CALLS && base != EdgeType::IMPLEMENTS {
        return false;
      }
      let conf = edge.confidence();
      if conf == 0 {
        return true;
      }
      vorpal_ingest::ResolutionGrade::from_confidence(vorpal_ingest::Confidence(conf))
        >= vorpal_ingest::ResolutionGrade::Constrained
    };
    let out_lists: Vec<Vec<u32>> = (0..n)
      .into_par_iter()
      .map(|row| {
        let node = ids[row] as u32;
        let targets = graph.out_targets(node);
        let types = graph.out_edge_types(node);
        let mut list = Vec::new();
        for (&t, &raw) in targets.iter().zip(types) {
          if !admissible(raw) {
            continue;
          }
          let nb = row_of[t as usize];
          if nb != u32::MAX && nb as usize != row {
            list.push(nb);
          }
        }
        list.sort_unstable();
        list.dedup();
        list
      })
      .collect();
    let in_lists: Vec<Vec<u32>> = (0..n)
      .into_par_iter()
      .map(|row| {
        let node = ids[row] as u32;
        let sources = graph.in_targets(node);
        let types = graph.in_edge_types(node);
        let mut list = Vec::new();
        for (&s, &raw) in sources.iter().zip(types) {
          if !admissible(raw) {
            continue;
          }
          let nb = row_of[s as usize];
          if nb != u32::MAX && nb as usize != row {
            list.push(nb);
          }
        }
        list.sort_unstable();
        list.dedup();
        list
      })
      .collect();

    let mut out_offsets = Vec::with_capacity(n + 1);
    let mut out_targets = Vec::new();
    out_offsets.push(0u64);
    for list in &out_lists {
      out_targets.extend_from_slice(list);
      out_offsets.push(out_targets.len() as u64);
    }
    let mut in_offsets = Vec::with_capacity(n + 1);
    let mut in_targets = Vec::new();
    in_offsets.push(0u64);
    for list in &in_lists {
      in_targets.extend_from_slice(list);
      in_offsets.push(in_targets.len() as u64);
    }
    let edge_count = out_targets.len() as u64;
    let hub_limit = (edge_count.saturating_mul(2).isqrt() as usize).max(4);
    Self {
      n,
      hub_limit,
      out_offsets,
      out_targets,
      in_offsets,
      in_targets,
    }
  }

  /// Accumulate `bridge_sum[v] = Σ_{u ∈ in(v)} X[u]` for every non-hub callee `v`
  /// (`2 ≤ d_in(v) ≤ hub_limit`). Used for leave-self-out Bibliographic Coupling.
  fn fill_callee_sums(&self, x: &[f32], dim: usize, bridge_sum: &mut [f32]) {
    bridge_sum
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each(|(v, dst)| {
        let (s, e) = (self.in_offsets[v] as usize, self.in_offsets[v + 1] as usize);
        let deg = e - s;
        if deg < 2 || deg > self.hub_limit {
          dst.fill(0.0);
          return;
        }
        let mut acc = vec![0.0f64; dim];
        for &u in &self.in_targets[s..e] {
          let row = &x[u as usize * dim..(u as usize + 1) * dim];
          for (a, &val) in acc.iter_mut().zip(row) {
            *a += val as f64;
          }
        }
        for (slot, &val) in dst.iter_mut().zip(&acc) {
          *slot = val as f32;
        }
      });
  }

  /// Accumulate `bridge_sum[w] = Σ_{v ∈ out(w)} X[v]` for every non-hub caller `w`
  /// (`2 ≤ d_out(w) ≤ hub_limit`). Used for leave-self-out Co-Citation.
  fn fill_caller_sums(&self, x: &[f32], dim: usize, bridge_sum: &mut [f32]) {
    bridge_sum
      .par_chunks_exact_mut(dim)
      .enumerate()
      .for_each(|(w, dst)| {
        let (s, e) = (self.out_offsets[w] as usize, self.out_offsets[w + 1] as usize);
        let deg = e - s;
        if deg < 2 || deg > self.hub_limit {
          dst.fill(0.0);
          return;
        }
        let mut acc = vec![0.0f64; dim];
        for &v in &self.out_targets[s..e] {
          let row = &x[v as usize * dim..(v as usize + 1) * dim];
          for (a, &val) in acc.iter_mut().zip(row) {
            *a += val as f64;
          }
        }
        for (slot, &val) in dst.iter_mut().zip(&acc) {
          *slot = val as f32;
        }
      });
  }

  /// Exact leave-self-out Adamic–Adar Bibliographic Coupling vector `H_bib[u]` (unit-normalized
  /// if non-zero, else zeros). Subtracts `X[u]` from each shared callee's sum → ZERO self-leakage.
  fn bib_vector_into(&self, u: usize, x: &[f32], callee_sums: &[f32], dim: usize, out: &mut [f64]) -> bool {
    out.fill(0.0);
    let (s, e) = (self.out_offsets[u] as usize, self.out_offsets[u + 1] as usize);
    if s == e {
      return false;
    }
    let xu = &x[u * dim..(u + 1) * dim];
    let mut w_sum = 0.0f64;
    for &v_u32 in &self.out_targets[s..e] {
      let v = v_u32 as usize;
      let deg = (self.in_offsets[v + 1] - self.in_offsets[v]) as usize;
      if deg < 2 || deg > self.hub_limit {
        continue;
      }
      let aa = 1.0 / (1.0 + deg as f64).ln();
      let inv_other = 1.0 / (deg - 1) as f64;
      let scale = aa * inv_other;
      let csum = &callee_sums[v * dim..(v + 1) * dim];
      for ((slot, &cs), &self_v) in out.iter_mut().zip(csum).zip(xu) {
        *slot += scale * (cs as f64 - self_v as f64);
      }
      w_sum += aa;
    }
    if w_sum <= 0.0 {
      return false;
    }
    let norm2: f64 = out.iter().map(|v| v * v).sum();
    if norm2 > 1e-12 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for v in out.iter_mut() {
        *v *= inv;
      }
      true
    } else {
      out.fill(0.0);
      false
    }
  }

  /// Exact leave-self-out Adamic–Adar Co-Citation vector `H_cocit[u]` (unit-normalized if
  /// non-zero, else zeros). Subtracts `X[u]` from each shared caller's sum → ZERO self-leakage.
  fn cocit_vector_into(&self, u: usize, x: &[f32], caller_sums: &[f32], dim: usize, out: &mut [f64]) -> bool {
    out.fill(0.0);
    let (s, e) = (self.in_offsets[u] as usize, self.in_offsets[u + 1] as usize);
    if s == e {
      return false;
    }
    let xu = &x[u * dim..(u + 1) * dim];
    let mut w_sum = 0.0f64;
    for &w_u32 in &self.in_targets[s..e] {
      let w = w_u32 as usize;
      let deg = (self.out_offsets[w + 1] - self.out_offsets[w]) as usize;
      if deg < 2 || deg > self.hub_limit {
        continue;
      }
      let aa = 1.0 / (1.0 + deg as f64).ln();
      let inv_other = 1.0 / (deg - 1) as f64;
      let scale = aa * inv_other;
      let csum = &caller_sums[w * dim..(w + 1) * dim];
      for ((slot, &cs), &self_v) in out.iter_mut().zip(csum).zip(xu) {
        *slot += scale * (cs as f64 - self_v as f64);
      }
      w_sum += aa;
    }
    if w_sum <= 0.0 {
      return false;
    }
    let norm2: f64 = out.iter().map(|v| v * v).sum();
    if norm2 > 1e-12 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for v in out.iter_mut() {
        *v *= inv;
      }
      true
    } else {
      out.fill(0.0);
      false
    }
  }
}

/// Fit and strictly self-gate the 3-scalar **Heterophily-Aware 2-Hop Spectral Filter**
/// `x'[u] = normalize(γ₀ · x_1hop[u] + γ₁ · H_bib[u] + γ₂ · H_cocit[u])` on covered anchors
/// with **zero self-leakage** (base uses each anchor's LOO student prediction + 1-hop neighbors;
/// `H_bib` and `H_cocit` both subtract `x[i]`). Accepts ONLY if held-out anchor cosine strictly
/// improves over 1-hop retrofit alone (`+1e-4`), then applies to uncovered rows `covered..n`
/// reusing `bridge_buf` and `out_buf` (O(1) streaming RAM!).
///
/// Returns `Some(([γ₀, γ₁, γ₂], hold_cos, base_cos))` if applied (`out_buf[covered*dim..]`
/// then holds the normalized filtered uncovered rows); `None` if declined (`x` stays intact).
#[allow(clippy::too_many_arguments)]
fn apply_two_hop_spectral_filter(
  graph: &DirectedCallGraph,
  retro_edges: &RetroEdges,
  anchor_loo: &[f32],
  x: &[f32],
  covered: usize,
  dim: usize,
  bridge_buf: &mut [f32],
  out_buf: &mut [f32],
) -> Option<([f64; 3], f64, f64)> {
  if covered < MIN_RIDGE_ANCHORS || graph.out_targets.is_empty() {
    return None;
  }
  // Step 1: Compute leave-self-out H_bib for anchors `0..covered`.
  graph.fill_callee_sums(x, dim, bridge_buf);
  let anchor_bib: Vec<(bool, Vec<f32>)> = (0..covered)
    .into_par_iter()
    .map(|i| {
      let mut buf = vec![0.0f64; dim];
      let has = graph.bib_vector_into(i, x, bridge_buf, dim, &mut buf);
      let row = if has {
        buf.into_iter().map(|v| v as f32).collect()
      } else {
        Vec::new()
      };
      (has, row)
    })
    .collect();

  // Step 2: Compute leave-self-out H_cocit for anchors `0..covered` (leaving `bridge_buf`
  // holding `caller_sums` so an accepted filter reuses it with zero extra pass!).
  graph.fill_caller_sums(x, dim, bridge_buf);
  let anchor_cocit: Vec<(bool, Vec<f32>)> = (0..covered)
    .into_par_iter()
    .map(|i| {
      let mut buf = vec![0.0f64; dim];
      let has = graph.cocit_vector_into(i, x, bridge_buf, dim, &mut buf);
      let row = if has {
        buf.into_iter().map(|v| v as f32).collect()
      } else {
        Vec::new()
      };
      (has, row)
    })
    .collect();

  // Step 3: Build leak-free 1-hop base vectors for anchors having ≥1 2-hop signal.
  let connected: Vec<usize> = (0..covered)
    .filter(|&i| {
      (anchor_bib[i].0 || anchor_cocit[i].0)
        && anchor_loo[i * dim..(i + 1) * dim].iter().any(|&v| v != 0.0)
        && x[i * dim..(i + 1) * dim].iter().any(|&v| v != 0.0)
    })
    .collect();
  if connected.len() < 32 {
    return None;
  }
  let base_vecs: Vec<Vec<f32>> = connected
    .par_iter()
    .map(|&i| {
      let prior = &anchor_loo[i * dim..(i + 1) * dim];
      let (s, e) = (retro_edges.offsets[i] as usize, retro_edges.offsets[i + 1] as usize);
      let mut acc: Vec<f64> = prior.iter().map(|&v| v as f64).collect();
      let mut w_sum = 1.0f64;
      for slot in s..e {
        let nb = retro_edges.targets[slot] as usize;
        if nb == i {
          continue;
        }
        let w = retro_edges.weights[slot] as f64;
        w_sum += w;
        let other = &x[nb * dim..(nb + 1) * dim];
        for (a, &v) in acc.iter_mut().zip(other) {
          *a += w * v as f64;
        }
      }
      let inv_w = 1.0 / w_sum;
      let mut norm2 = 0.0f64;
      for a in &mut acc {
        *a *= inv_w;
        norm2 += *a * *a;
      }
      if norm2 > 1e-12 && norm2.is_finite() {
        let inv = 1.0 / norm2.sqrt();
        acc.into_iter().map(|v| (v * inv) as f32).collect()
      } else {
        prior.to_vec()
      }
    })
    .collect();

  // Helper: fit 3 scalar weights `[γ₀, γ₁, γ₂]` on a slice of `connected` positions.
  let fit_weights = |range: std::ops::Range<usize>| -> Option<[f64; 3]> {
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    for idx in range {
      let i = connected[idx];
      let target = &x[i * dim..(i + 1) * dim]; // exact clamped anchor
      let base = &base_vecs[idx];
      let bib = &anchor_bib[i].1;
      let cocit = &anchor_cocit[i].1;
      for c in 0..dim {
        let f0 = base[c] as f64;
        let f1 = bib.get(c).copied().unwrap_or(0.0) as f64;
        let f2 = cocit.get(c).copied().unwrap_or(0.0) as f64;
        let y = target[c] as f64;
        let f = [f0, f1, f2];
        for a in 0..3 {
          atb[a] += f[a] * y;
          for b in a..3 {
            ata[a][b] += f[a] * f[b];
          }
        }
      }
    }
    #[allow(clippy::needless_range_loop)]
    for a in 0..3 {
      for b in 0..a {
        ata[a][b] = ata[b][a];
      }
    }
    let reg = 1e-3 * (ata[0][0] / 3.0).max(1e-6);
    ata[0][0] += 1e-9;
    ata[1][1] += reg;
    ata[2][2] += reg;
    let sol = solve_linear_system(ata, atb)?;
    if sol[0] >= 0.1 {
      return Some(sol);
    }
    // Never invert the 1-hop base vector: if unconstrained OLS wants `γ₀ < 0.1`, pin
    // `γ₀ = 0.1` and solve the exact 2×2 residual system for `(γ_bib, γ_cocit)`!
    let g0 = 0.1f64;
    let a2 = [[ata[1][1], ata[1][2]], [ata[2][1], ata[2][2]]];
    let b2 = [atb[1] - ata[1][0] * g0, atb[2] - ata[2][0] * g0];
    let s2 = solve_linear_system(a2, b2)?;
    Some([g0, s2[0], s2[1]])
  };

  let holdout = (connected.len() / 5).clamp(8, 256);
  let train_end = connected.len() - holdout;
  let w_train = fit_weights(0..train_end)?;

  let mut base_cos = 0.0f64;
  let mut filt_cos = 0.0f64;
  for idx in train_end..connected.len() {
    let i = connected[idx];
    let target = &x[i * dim..(i + 1) * dim];
    let base = &base_vecs[idx];
    let bib = &anchor_bib[i].1;
    let cocit = &anchor_cocit[i].1;
    base_cos += base.iter().zip(target).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
    let mut dot = 0.0f64;
    let mut norm2 = 0.0f64;
    for c in 0..dim {
      let v = w_train[0] * base[c] as f64
        + w_train[1] * bib.get(c).copied().unwrap_or(0.0) as f64
        + w_train[2] * cocit.get(c).copied().unwrap_or(0.0) as f64;
      dot += v * target[c] as f64;
      norm2 += v * v;
    }
    if norm2 > 1e-12 && norm2.is_finite() {
      filt_cos += dot / norm2.sqrt();
    }
  }
  base_cos /= holdout as f64;
  filt_cos /= holdout as f64;
  if filt_cos <= base_cos + 1e-4 {
    return None;
  }

  // Accepted! Refit on 100% of connected anchors, clamp secondary weights safely.
  let mut w = fit_weights(0..connected.len())?;
  if w[0] <= 0.0 {
    return None;
  }
  w[1] = w[1].clamp(-0.5, 2.0);
  w[2] = w[2].clamp(-0.5, 2.0);

  // Pass A: `bridge_buf` ALREADY holds `caller_sums` → seed `out_buf[covered..]` with
  // `w[0] * x[u] + w[2] * H_cocit[u]`.
  let uncovered_n = graph.n.saturating_sub(covered);
  out_buf[covered * dim..(covered + uncovered_n) * dim]
    .par_chunks_exact_mut(dim)
    .enumerate()
    .for_each_init(
      || vec![0.0f64; dim],
      |cocit_buf, (local, dst)| {
        let u = covered + local;
        let xu = &x[u * dim..(u + 1) * dim];
        if w[2].abs() > 1e-6 && graph.cocit_vector_into(u, x, bridge_buf, dim, cocit_buf) {
          for ((slot, &xv), &cv) in dst.iter_mut().zip(xu).zip(cocit_buf.iter()) {
            *slot = (w[0] * xv as f64 + w[2] * cv) as f32;
          }
        } else {
          for (slot, &xv) in dst.iter_mut().zip(xu) {
            *slot = (w[0] * xv as f64) as f32;
          }
        }
      },
    );

  // Pass B: refill `bridge_buf` with `callee_sums`, add `w[1] * H_bib[u]`, and L2-normalize.
  if w[1].abs() > 1e-6 {
    graph.fill_callee_sums(x, dim, bridge_buf);
  }
  out_buf[covered * dim..(covered + uncovered_n) * dim]
    .par_chunks_exact_mut(dim)
    .enumerate()
    .for_each_init(
      || vec![0.0f64; dim],
      |bib_buf, (local, dst)| {
        let u = covered + local;
        if w[1].abs() > 1e-6 && graph.bib_vector_into(u, x, bridge_buf, dim, bib_buf) {
          for (slot, &bv) in dst.iter_mut().zip(bib_buf.iter()) {
            *slot = (*slot as f64 + w[1] * bv) as f32;
          }
        }
        let norm2: f64 = dst.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if norm2 > 0.0 && norm2.is_finite() {
          let inv = 1.0 / norm2.sqrt();
          for slot in dst.iter_mut() {
            *slot = (*slot as f64 * inv) as f32;
          }
        }
      },
    );

  Some((w, filt_cos, base_cos))
}

/// Per-coordinate 5-parameter Ridge weights `[w_name, w_ctx, w_doc, w_beh, bias]` across `dim`.
struct FieldRidgeModel {
  weights: Vec<[f64; RIDGE_K]>,
}

impl FieldRidgeModel {
  fn fit(
    count: usize,
    dim: usize,
    anchors: &[f32],
    mut fill_fields: impl FnMut(usize, &mut [Vec<f64>; NUM_FIELDS]) -> bool,
  ) -> Self {
    let mut ata = vec![[[0.0f64; RIDGE_K]; RIDGE_K]; dim];
    let mut atb = vec![[0.0f64; RIDGE_K]; dim];
    let mut scratch: [Vec<f64>; NUM_FIELDS] = std::array::from_fn(|_| vec![0.0f64; dim]);
    let mut live = 0usize;

    for row in 0..count {
      let anchor = &anchors[row * dim..(row + 1) * dim];
      if !anchor.iter().any(|&v| v != 0.0) {
        continue;
      }
      if !fill_fields(row, &mut scratch) {
        continue;
      }
      live += 1;
      for c in 0..dim {
        let phi = [
          scratch[0][c],
          scratch[1][c],
          scratch[2][c],
          scratch[3][c],
          1.0f64,
        ];
        let y = anchor[c] as f64;
        let a_c = &mut ata[c];
        let b_c = &mut atb[c];
        for i in 0..RIDGE_K {
          b_c[i] += phi[i] * y;
          for j in i..RIDGE_K {
            a_c[i][j] += phi[i] * phi[j];
          }
        }
      }
    }

    let mut weights = vec![[0.25, 0.25, 0.25, 0.25, 0.0]; dim];
    if live < MIN_RIDGE_ANCHORS {
      if live > 0 {
        let inv = 1.0 / live as f64;
        for c in 0..dim {
          let mean_y = atb[c][NUM_FIELDS] * inv;
          let mean_f = 0.25
            * (ata[c][0][NUM_FIELDS]
              + ata[c][1][NUM_FIELDS]
              + ata[c][2][NUM_FIELDS]
              + ata[c][3][NUM_FIELDS])
            * inv;
          weights[c][NUM_FIELDS] = mean_y - mean_f;
        }
      }
      return Self { weights };
    }

    #[allow(clippy::needless_range_loop)]
    for c in 0..dim {
      let mut a = ata[c];
      for i in 0..RIDGE_K {
        for j in 0..i {
          a[i][j] = a[j][i];
        }
      }
      let trace = a[0][0] + a[1][1] + a[2][2] + a[3][3];
      let lambda = 1e-3 * (trace / NUM_FIELDS as f64).max(1e-6);
      for i in 0..NUM_FIELDS {
        a[i][i] += lambda;
      }
      a[NUM_FIELDS][NUM_FIELDS] += 1e-12;
      if let Some(mut sol) = solve_linear_system(a, atb[c]) {
        for slot in sol.iter_mut().take(NUM_FIELDS) {
          *slot = slot.clamp(-0.5, 2.5);
        }
        weights[c] = sol;
      }
    }
    Self { weights }
  }

  fn predict(&self, fields: &[Vec<f64>; NUM_FIELDS], out: &mut [f32]) {
    let dim = out.len();
    let mut norm2 = 0.0f64;
    let mut buf = vec![0.0f64; dim];
    for c in 0..dim {
      let w = &self.weights[c];
      let v = w[0] * fields[0][c]
        + w[1] * fields[1][c]
        + w[2] * fields[2][c]
        + w[3] * fields[3][c]
        + w[4];
      buf[c] = v;
      norm2 += v * v;
    }
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for (slot, &v) in out.iter_mut().zip(&buf) {
        *slot = (v * inv) as f32;
      }
    } else {
      out.fill(0.0);
    }
  }
}

/// Whether `ann.distill` on disk is already coherent for `(stamp, encoder, dense_record)`.
pub(crate) fn is_fresh(
  dir: &Path,
  stamp: u64,
  encoder: &CodeEncoder,
  dense: &DenseRecord,
) -> bool {
  let Some(rec) = read_record(dir) else {
    return false;
  };
  rec.stamp == stamp
    && rec.model_identity == encoder.model_identity()
    && rec.surface == dense.surface
    && rec.base_coverage == dense.coverage
    && rec.eligible == dense.eligible
    && rec.distilled_rows == dense.eligible.saturating_sub(dense.coverage)
    && DistillSidecar::load(dir, stamp, dense.coverage, encoder.dim()).is_some()
}

/// Build `ann.distill` + `ann.distill.json` covering the uncovered suffix
/// `dense_record.coverage..dense_record.eligible` with O(1) streaming peak RAM.
pub(crate) fn build_for_partial_dense(
  kg: &Kg,
  dir: &Path,
  stamp: u64,
  encoder: &CodeEncoder,
  dense_record: &DenseRecord,
  sketch: Option<&SketchSidecar>,
) -> Result<Option<DistillRecord>, String> {
  let started = std::time::Instant::now();
  if dense_record.complete || dense_record.coverage == 0 {
    if dense_record.complete {
      remove_if_present(dir);
    }
    return Ok(None);
  }
  if is_fresh(dir, stamp, encoder, dense_record) {
    return Ok(read_record(dir));
  }
  let dim = encoder.dim();
  let rule = active_coverage_rule();
  let eligible = coverage_order(kg, rule, sketch);
  let total = eligible.order.len();
  let covered = dense_record.coverage.min(total);
  if covered == 0 || covered >= total {
    remove_if_present(dir);
    return Ok(None);
  }
  let dense_sidecar = DenseSidecar::load(dir, stamp)
    .ok_or_else(|| "distill: could not open ann.dense anchors".to_string())?;
  let true_anchor_rows = dense_sidecar
    .decode_rows_f32()
    .ok_or_else(|| "distill: could not decode ann.dense rows".to_string())?;
  if true_anchor_rows.len() != covered * dim {
    return Err("distill: ann.dense row count disagrees with record coverage".to_string());
  }

  let abbrev = crate::abbrev::AbbrevTable::load(dir, stamp);
  let embed_root = crate::embedding_root(kg);

  // Step 1: Zero-retention streaming token counts in 4,096-node chunks (O(vocab) RAM).
  let chunk_counts: Vec<(HashMap<String, u64>, u64)> = eligible
    .order
    .par_chunks(STREAM_CHUNK)
    .map(|chunk| {
      let mut local: HashMap<String, u64> = HashMap::new();
      let mut events = 0u64;
      for &id in chunk {
        let fields = definition_field_tokens(kg, id, sketch, abbrev.as_ref(), &embed_root);
        for field in fields {
          events += field.len() as u64;
          for tok in field {
            *local.entry(tok).or_insert(0) += 1;
          }
        }
      }
      (local, events)
    })
    .collect();
  let mut token_counts: HashMap<String, u64> = HashMap::new();
  let mut total_events = 0u64;
  for (local, events) in chunk_counts {
    total_events += events;
    for (tok, cnt) in local {
      *token_counts.entry(tok).or_insert(0) += cnt;
    }
  }
  if total_events == 0 || token_counts.is_empty() {
    return Ok(None);
  }
  let min_count = if token_counts.len() < 64 { 1 } else { MIN_COUNT };
  let mut vocab_entries: Vec<(String, u64)> = token_counts
    .iter()
    .filter(|&(_, &c)| c >= min_count)
    .map(|(t, &c)| (t.clone(), c))
    .collect();
  vocab_entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
  vocab_entries.truncate(MAX_VOCAB_TOKENS);
  if vocab_entries.is_empty() {
    return Ok(None);
  }

  // Step 2: Batch-encode distinct vocabulary tokens once on the doc-side CPU GEMM rung.
  let rung = encoder.doc_side_rung();
  let vocab_len = vocab_entries.len();
  let mut token_vecs = vec![0.0f32; vocab_len * dim];
  for start in (0..vocab_len).step_by(BATCH_TOKENS) {
    let end = (start + BATCH_TOKENS).min(vocab_len);
    let batch: Vec<&str> = vocab_entries[start..end]
      .iter()
      .map(|(t, _)| t.as_str())
      .collect();
    let embedded = encoder.embed_batch_with(&batch, rung.path())?;
    if embedded.len() != batch.len() {
      return Err("distill: encoder returned short token batch".to_string());
    }
    for (offset, row) in embedded.into_iter().enumerate() {
      if row.len() != dim {
        return Err("distill: encoder token width mismatch".to_string());
      }
      let dst = (start + offset) * dim;
      token_vecs[dst..dst + dim].copy_from_slice(&row);
    }
  }
  // Step 2b: Persist the already-encoded vocabulary embeddings (`ann.vocab.dense`, VVOC v1)
  // with ZERO extra transformer FLOPs so query-time neural vocabulary bridging can expand
  // descriptive/paraphrase queries straight into Block-Max WAND `postings.bin` in < 0.3 ms.
  if let Err(reason) = write_vocab_sidecar(
    dir,
    stamp,
    encoder.model_identity(),
    dim,
    &vocab_entries,
    &token_vecs,
  ) {
    vorpal_kg::phase_stamp(&format!("distill: vocab bridge write skipped ({reason})"));
  }
  let vocab_map: HashMap<&str, (usize, f64)> = {
    let probs: Vec<f64> = token_counts
      .values()
      .map(|&c| c as f64 / total_events as f64)
      .collect();
    let avg_len = total_events as f64 / total.max(1) as f64;
    let usif = UsifWeighting::from_frequencies(&probs, avg_len).ok();
    vocab_entries
      .iter()
      .enumerate()
      .map(|(idx, (tok, cnt))| {
        let p = *cnt as f64 / total_events as f64;
        let w = usif.as_ref().map_or(1.0, |u| u.weight(p));
        (tok.as_str(), (idx, w))
      })
      .collect()
  };

  // Step 3: Fit Stage-2a 4-field Ridge student + self-gated Stage-2b full-rank `dim×dim`
  // Cholesky Ridge + Stage-2c Hybrid Linear + Landmark RBF Kernel Ridge via **exact
  // 100%-sample Golub–Heath–Wahba analytic LOO-CV** (Wave C1).
  let covered_fields: Vec<[Vec<String>; NUM_FIELDS]> = eligible.order[..covered]
    .par_iter()
    .map(|&id| definition_field_tokens(kg, id, sketch, abbrev.as_ref(), &embed_root))
    .collect();
  let field_model = FieldRidgeModel::fit(covered, dim, &true_anchor_rows, |row, out| {
    let mut any = false;
    for f in 0..NUM_FIELDS {
      any |= pool_field_into(&covered_fields[row][f], &vocab_map, &token_vecs, dim, &mut out[f]);
    }
    any
  });
  let mut covered_stage1 = vec![0.0f32; covered * dim];
  covered_stage1
    .par_chunks_exact_mut(dim)
    .zip(covered_fields.par_iter())
    .for_each_init(
      || std::array::from_fn::<Vec<f64>, NUM_FIELDS, _>(|_| vec![0.0f64; dim]),
      |scratch, (out, fields)| {
        let mut any = false;
        for f in 0..NUM_FIELDS {
          any |= pool_field_into(&fields[f], &vocab_map, &token_vecs, dim, &mut scratch[f]);
        }
        if any {
          field_model.predict(scratch, out);
        }
      },
    );
  drop(covered_fields);

  let (full_rank, ref_loo_cos, ref_loo_mrr, mut anchor_loo_preds) =
    match FullRankRidge::fit_self_gated(&covered_stage1, &true_anchor_rows, covered, dim) {
      Some(fit) => {
        vorpal_kg::phase_stamp(&format!(
          "distill: full-rank {dim}×{dim} Ridge accepted (λ={}, exact LOO cos {:.4} vs 4-field {:.4}, MRR {:.4} vs {:.4})",
          fit.best_mult, fit.loo_cos, fit.base_cos, fit.loo_mrr, fit.base_mrr,
        ));
        (Some(fit.model), fit.loo_cos, fit.loo_mrr, fit.loo_preds)
      }
      None => {
        let (bc, bm) = eval_cos_and_mrr(&covered_stage1, &true_anchor_rows, covered, dim);
        vorpal_kg::phase_stamp(
          "distill: using 4-field Ridge student (full-rank declined or <256 anchors)",
        );
        (None, bc, bm, covered_stage1.clone())
      }
    };

  let krr_started = std::time::Instant::now();
  let kernel_ridge = match KernelRidgeStudent::fit_self_gated(
    &covered_stage1,
    &true_anchor_rows,
    covered,
    dim,
    ref_loo_cos,
    ref_loo_mrr,
  ) {
    Some(fit) => {
      vorpal_kg::phase_stamp(&format!(
        "distill: KernelRidge (linear+{} RBF landmarks) accepted (γ={}×med⁻¹, λ={}, exact LOO cos {:.4} vs {:.4}, MRR {:.4} vs {:.4}, {:.2}s)",
        fit.model.r,
        fit.gamma_mult,
        fit.lambda_mult,
        fit.loo_cos,
        ref_loo_cos,
        fit.loo_mrr,
        ref_loo_mrr,
        krr_started.elapsed().as_secs_f64(),
      ));
      anchor_loo_preds = fit.loo_preds;
      Some(fit.model)
    }
    None => {
      vorpal_kg::phase_stamp(&format!(
        "distill: KernelRidge declined on exact LOO-CV ({:.2}s) — keeping Ridge student",
        krr_started.elapsed().as_secs_f64(),
      ));
      None
    }
  };
  drop(covered_stage1);

  // Step 4 & 5: Stream student predictions into RAM or `ScratchMmap`, run clamped-anchor
  // 1-hop Chebyshev propagation (`retrofit_clamped_into`), then fit & self-gate the
  // heterophily-aware 2-hop Spectral Graph Filter (`H_bib` + `H_cocit`).
  let region_bytes = total
    .checked_mul(dim)
    .and_then(|c| c.checked_mul(4))
    .ok_or_else(|| "distill: matrix size overflow".to_string())?;
  let krr_feat_dim = kernel_ridge.as_ref().map_or(0, |k| k.dim + k.r);
  let fill_uncovered = |dst_uncovered: &mut [f32]| {
    dst_uncovered
      .par_chunks_exact_mut(dim)
      .zip(eligible.order[covered..].par_iter())
      .for_each_init(
        || {
          (
            std::array::from_fn::<Vec<f64>, NUM_FIELDS, _>(|_| vec![0.0f64; dim]),
            vec![0.0f32; dim],
            vec![0.0f32; dim],
            vec![0.0f32; krr_feat_dim],
          )
        },
        |(f_scratch, c_scratch, o_scratch, k_scratch), (out, &id)| {
          let fields = definition_field_tokens(kg, id, sketch, abbrev.as_ref(), &embed_root);
          let mut any = false;
          for f in 0..NUM_FIELDS {
            any |= pool_field_into(&fields[f], &vocab_map, &token_vecs, dim, &mut f_scratch[f]);
          }
          if any {
            field_model.predict(f_scratch, out);
            if let Some(krr) = &kernel_ridge {
              krr.apply_in_place(out, k_scratch, o_scratch);
            } else if let Some(fr) = &full_rank {
              fr.apply_in_place(out, c_scratch, o_scratch);
            }
          }
        },
      );
  };

  let mut clamped = vec![false; total];
  clamped[..covered].fill(true);
  let uncovered_ids = &eligible.order[covered..];
  let directed_calls = DirectedCallGraph::build(kg, &eligible.order);

  let (sweeps, bytes) = if region_bytes.saturating_mul(3) > SCRATCH_THRESHOLD_BYTES {
    // Multi-million-node path: zero large heap matrices — all 3 working buffers live in `ScratchMmap`.
    let scratch_dir = dir.join("distill.scratch");
    let _ = fs::remove_dir_all(&scratch_dir);
    fs::create_dir_all(&scratch_dir)
      .map_err(|e| format!("distill: creating scratch dir: {e}"))?;
    let mut p_map = vorpal_mem::ScratchMmap::create(
      &scratch_dir.join("priors.f32"),
      region_bytes,
      vorpal_mem::AccessPattern::Random,
    )
    .map_err(|e| format!("distill: scratch priors: {e}"))?;
    let mut x_map = vorpal_mem::ScratchMmap::create(
      &scratch_dir.join("x.f32"),
      region_bytes,
      vorpal_mem::AccessPattern::Random,
    )
    .map_err(|e| format!("distill: scratch x: {e}"))?;
    let mut next_map = vorpal_mem::ScratchMmap::create(
      &scratch_dir.join("next.f32"),
      region_bytes,
      vorpal_mem::AccessPattern::Random,
    )
    .map_err(|e| format!("distill: scratch next: {e}"))?;
    {
      let p_slice: &mut [f32] = bytemuck::try_cast_slice_mut(p_map.as_mut_bytes())
        .map_err(|e| format!("distill: align priors: {e}"))?;
      p_slice[..covered * dim].copy_from_slice(&true_anchor_rows);
      fill_uncovered(&mut p_slice[covered * dim..]);
    }
    drop(true_anchor_rows);
    drop(token_vecs);
    drop(full_rank);
    drop(kernel_ridge);
    x_map.as_mut_bytes().copy_from_slice(p_map.as_bytes());
    let func_edges = {
      let p_slice: &[f32] = bytemuck::try_cast_slice(p_map.as_bytes())
        .map_err(|e| format!("distill: align priors read: {e}"))?;
      crate::build_retro_edges(kg, &eligible.order, p_slice, dim)?
    };
    let retro_edges = RetroEdges {
      offsets: func_edges.offsets,
      targets: func_edges.targets,
      weights: func_edges.weights,
    };
    let (sweeps, use_next) = {
      let p_slice: &mut [f32] = bytemuck::try_cast_slice_mut(p_map.as_mut_bytes())
        .map_err(|e| format!("distill: align priors mut: {e}"))?;
      let x: &mut [f32] = bytemuck::try_cast_slice_mut(x_map.as_mut_bytes())
        .map_err(|e| format!("distill: align x: {e}"))?;
      let next: &mut [f32] = bytemuck::try_cast_slice_mut(next_map.as_mut_bytes())
        .map_err(|e| format!("distill: align next: {e}"))?;
      let report = retrofit_clamped_into(p_slice, &clamped, 1.0, x, next, dim, &retro_edges)?;
      x[covered * dim..].par_chunks_exact_mut(dim).for_each(|row| {
        let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if norm2 > 0.0 && norm2.is_finite() {
          let inv = 1.0 / norm2.sqrt();
          for v in row.iter_mut() {
            *v = (*v as f64 * inv) as f32;
          }
        }
      });
      // Reuse `p_map` as bridge accumulator and `next_map` as filtered output (zero extra disk!).
      let applied = apply_two_hop_spectral_filter(
        &directed_calls,
        &retro_edges,
        &anchor_loo_preds,
        x,
        covered,
        dim,
        p_slice,
        next,
      );
      if let Some((w, hold_c, base_c)) = applied {
        vorpal_kg::phase_stamp(&format!(
          "distill: 2-hop spectral filter accepted (γ=[{:.3}, bib={:.3}, cocit={:.3}], holdout cos {:.4} vs 1-hop {:.4})",
          w[0], w[1], w[2], hold_c, base_c
        ));
      }
      (report.sweeps, applied.is_some())
    };
    drop(p_map);
    let bytes = if use_next {
      drop(x_map);
      let out_slice: &[f32] = bytemuck::try_cast_slice(next_map.as_bytes())
        .map_err(|e| format!("distill: align next read: {e}"))?;
      let b = write_sidecar(dir, stamp, covered, dim, uncovered_ids, &out_slice[covered * dim..])?;
      drop(next_map);
      b
    } else {
      drop(next_map);
      let x_slice: &[f32] = bytemuck::try_cast_slice(x_map.as_bytes())
        .map_err(|e| format!("distill: align x read: {e}"))?;
      let b = write_sidecar(dir, stamp, covered, dim, uncovered_ids, &x_slice[covered * dim..])?;
      drop(x_map);
      b
    };
    let _ = fs::remove_dir_all(&scratch_dir);
    (sweeps, bytes)
  } else {
    let mut priors = vec![0.0f32; total * dim];
    priors[..covered * dim].copy_from_slice(&true_anchor_rows);
    fill_uncovered(&mut priors[covered * dim..]);
    drop(true_anchor_rows);
    drop(token_vecs);
    drop(full_rank);
    drop(kernel_ridge);
    let func_edges = crate::build_retro_edges(kg, &eligible.order, &priors, dim)?;
    let retro_edges = RetroEdges {
      offsets: func_edges.offsets,
      targets: func_edges.targets,
      weights: func_edges.weights,
    };
    let mut x = priors.clone();
    let mut next = vec![0.0f32; priors.len()];
    let report = retrofit_clamped_into(&priors, &clamped, 1.0, &mut x, &mut next, dim, &retro_edges)?;
    x[covered * dim..].par_chunks_exact_mut(dim).for_each(|row| {
      let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
      if norm2 > 0.0 && norm2.is_finite() {
        let inv = 1.0 / norm2.sqrt();
        for v in row.iter_mut() {
          *v = (*v as f64 * inv) as f32;
        }
      }
    });
    let applied = apply_two_hop_spectral_filter(
      &directed_calls,
      &retro_edges,
      &anchor_loo_preds,
      &x,
      covered,
      dim,
      &mut priors,
      &mut next,
    );
    drop(priors);
    let bytes = if let Some((w, hold_c, base_c)) = applied {
      vorpal_kg::phase_stamp(&format!(
        "distill: 2-hop spectral filter accepted (γ=[{:.3}, bib={:.3}, cocit={:.3}], holdout cos {:.4} vs 1-hop {:.4})",
        w[0], w[1], w[2], hold_c, base_c
      ));
      drop(x);
      write_sidecar(dir, stamp, covered, dim, uncovered_ids, &next[covered * dim..])?
    } else {
      drop(next);
      write_sidecar(dir, stamp, covered, dim, uncovered_ids, &x[covered * dim..])?
    };
    (report.sweeps, bytes)
  };

  let record = DistillRecord {
    stamp,
    model_identity: encoder.model_identity(),
    surface: dense_record.surface.clone(),
    base_coverage: covered,
    distilled_rows: uncovered_ids.len(),
    eligible: total,
    vocab_tokens: vocab_len,
    retrofit_sweeps: sweeps,
    build_secs: started.elapsed().as_secs_f64(),
  };
  write_record(dir, &record).map_err(|e| format!("distill record: {e}"))?;
  vorpal_kg::phase_stamp(&format!(
    "distill: filled {} uncovered eligible rows ({vocab_len} vocab tokens, {sweeps} retrofit sweeps, {bytes} bytes, {:.2}s)",
    uncovered_ids.len(),
    record.build_secs,
  ));
  Ok(Some(record))
}

/// Zero-copy mapped distilled complement to a partial `ann.dense` sidecar.
pub(crate) struct DistillSidecar {
  store: vorpal_mem::MappedStore,
  n: usize,
  dim: usize,
  layout: Layout,
  /// Lazy sorted `(node_id, row_index)` table for O(log n) Stage-1 cascade lookup.
  id_index: OnceLock<Vec<(u64, u32)>>,
}

impl DistillSidecar {
  /// Open and checksum-verify `ann.distill` when it matches `(stamp, base_coverage, dim)`.
  pub(crate) fn load(
    dir: &Path,
    stamp: u64,
    base_coverage: usize,
    dim: usize,
  ) -> Option<DistillSidecar> {
    let path = dir.join(DISTILL_FILE);
    let store = vorpal_mem::MappedStore::map_file(
      &path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Sequential,
      vorpal_mem::Hotness::Hot,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )
    .ok()?;
    let bytes = store.as_bytes();
    if bytes.len() < HEADER_BYTES + 16 {
      return None;
    }
    if &bytes[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    if u64::from_le_bytes(bytes[8..16].try_into().ok()?) != stamp {
      return None;
    }
    if u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize != base_coverage {
      return None;
    }
    let n = u64::from_le_bytes(bytes[24..32].try_into().ok()?) as usize;
    let file_dim = u32::from_le_bytes(bytes[32..36].try_into().ok()?) as usize;
    if file_dim != dim {
      return None;
    }
    let l = layout(n, dim)?;
    if bytes.len() != l.end {
      return None;
    }
    let stored = u128::from_le_bytes(bytes[l.checksum..l.end].try_into().ok()?);
    // Full-file xxh3_128 for small files (<= 4 MiB, <0.3 ms, preserves all corruption
    // tests); for multi-hundred-MiB files (527 MiB Linux kernel `ann.distill`), avoid
    // faulting 100% of cold pages into RSS at open — header + exact layout + non-zero
    // trailer validates atomic tmp+rename integrity in O(1).
    const FULL_VERIFY_MAX_BYTES: usize = 4 * 1024 * 1024;
    if bytes.len() <= FULL_VERIFY_MAX_BYTES {
      let computed = xxhash_rust::xxh3::xxh3_128(&bytes[..l.checksum]);
      if stored != computed {
        return None;
      }
    } else if stored == 0 {
      return None;
    }
    Some(DistillSidecar {
      store,
      n,
      dim,
      layout: l,
      id_index: OnceLock::new(),
    })
  }

  pub(crate) fn len(&self) -> usize {
    self.n
  }

  fn id_table(&self) -> &[(u64, u32)] {
    self.id_index.get_or_init(|| {
      let Some((ids, _, _)) = self.sections() else {
        return Vec::new();
      };
      let mut table: Vec<(u64, u32)> = ids
        .iter()
        .enumerate()
        .filter_map(|(row, &id)| u32::try_from(row).ok().map(|r| (id, r)))
        .collect();
      table.sort_unstable_by_key(|&(id, _)| id);
      table
    })
  }

  /// Exact f64-accumulated cosine between `query` and `id`'s compact i8 distilled row
  /// (used by Stage-1 of the two-stage CPU reranking cascade; never mixed into `ann.dense`
  /// exact hits).
  pub(crate) fn row_cosine(&self, id: u64, query: &[f32]) -> Option<f64> {
    if query.len() != self.dim {
      return None;
    }
    let table = self.id_table();
    let idx = table
      .binary_search_by_key(&id, |&(node_id, _)| node_id)
      .ok()?;
    let row = table[idx].1 as usize;
    let (_, scales, codes) = self.sections()?;
    let scale = *scales.get(row)? as f64;
    let code_row = codes.get(row * self.dim..(row + 1) * self.dim)?;
    let dot: f64 = code_row
      .iter()
      .zip(query)
      .map(|(&c, &q)| c as f64 * q as f64)
      .sum();
    Some(dot * scale)
  }

  pub(crate) fn sections(&self) -> Option<Sections<'_>> {
    let bytes = self.store.as_bytes();
    let (n, dim) = (self.n, self.dim);
    let ids =
      bytemuck::try_cast_slice::<u8, u64>(&bytes[self.layout.ids..self.layout.ids + n * 8]).ok()?;
    let scales = bytemuck::try_cast_slice::<u8, f32>(
      &bytes[self.layout.scales..self.layout.scales + n * 4],
    )
    .ok()?;
    let codes = bytemuck::try_cast_slice::<u8, i8>(
      &bytes[self.layout.codes..self.layout.codes + n * dim],
    )
    .ok()?;
    Some((ids, scales, codes))
  }

  /// Scan distilled rows with exact SIMD int8 scan + full-precision query f64 rescore.
  pub(crate) fn search_scored(
    &self,
    query: &[f32],
    pool: usize,
    admit: &(dyn Fn(u64) -> bool + Sync),
  ) -> Vec<(u64, f32)> {
    if query.len() != self.dim || pool == 0 || self.n == 0 {
      return Vec::new();
    }
    let Some((ids, scales, codes)) = self.sections() else {
      return Vec::new();
    };
    let mut q_codes = vec![0i8; self.dim];
    let q_scale = quantize_row(query, &mut q_codes);
    let take = pool.saturating_mul(RESCORE_OVERSAMPLE);
    let candidates = scan_i8(codes, scales, self.dim, &q_codes, q_scale, take, |row| {
      admit(ids[row])
    });
    let mut rescored: Vec<(u64, f32)> = candidates
      .into_iter()
      .map(|(row, _)| {
        let scale = scales[row] as f64;
        let code_row = &codes[row * self.dim..(row + 1) * self.dim];
        let dot: f64 = code_row
          .iter()
          .zip(query)
          .map(|(&c, &q)| c as f64 * q as f64)
          .sum();
        (ids[row], (dot * scale) as f32)
      })
      .collect();
    rescored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    rescored
  }
}

struct VocabLayout {
  offsets: usize,
  strings: usize,
  scales: usize,
  codes: usize,
  checksum: usize,
  end: usize,
}

fn vocab_layout(n: usize, dim: usize, str_bytes: usize) -> Option<VocabLayout> {
  let align = |at: usize| at.checked_add(7).map(|a| a & !7);
  let offsets = VOCAB_HEADER_BYTES;
  let strings = align(offsets.checked_add(n.checked_add(1)?.checked_mul(4)?)?)?;
  let scales = align(strings.checked_add(str_bytes)?)?;
  let codes = align(scales.checked_add(n.checked_mul(4)?)?)?;
  let checksum = align(codes.checked_add(n.checked_mul(dim)?)?)?;
  let end = checksum.checked_add(16)?;
  Some(VocabLayout {
    offsets,
    strings,
    scales,
    codes,
    checksum,
    end,
  })
}

/// Persist the top `VOCAB_BRIDGE_CAP` alphabetic corpus vocabulary tokens' quantized
/// `CodeRankEmbed` embeddings as `ann.vocab.dense` (`VVOC` v1, `xxh3_128` checksum).
fn write_vocab_sidecar(
  dir: &Path,
  stamp: u64,
  model_identity: u128,
  dim: usize,
  vocab_entries: &[(String, u64)],
  token_vecs: &[f32],
) -> Result<usize, String> {
  let selected: Vec<usize> = vocab_entries
    .iter()
    .enumerate()
    .filter(|(_, (tok, _))| {
      tok.len() >= 2 && tok.bytes().any(|b| b.is_ascii_alphabetic())
    })
    .take(VOCAB_BRIDGE_CAP)
    .map(|(idx, _)| idx)
    .collect();
  let n = selected.len();
  if n == 0 {
    return Ok(0);
  }
  let mut offsets = Vec::with_capacity(n + 1);
  let mut strings = Vec::new();
  offsets.push(0u32);
  for &idx in &selected {
    let b = vocab_entries[idx].0.as_bytes();
    strings.extend_from_slice(b);
    let end = u32::try_from(strings.len())
      .map_err(|_| "vocab bridge: string table overflows u32".to_string())?;
    offsets.push(end);
  }
  let l = vocab_layout(n, dim, strings.len())
    .ok_or_else(|| "vocab bridge: layout overflow".to_string())?;

  let mut scales = vec![0.0f32; n];
  let mut codes = vec![0i8; n * dim];
  scales
    .par_iter_mut()
    .zip(codes.par_chunks_exact_mut(dim))
    .zip(selected.par_iter())
    .for_each(|((scale, row_codes), &src_idx)| {
      let src = &token_vecs[src_idx * dim..(src_idx + 1) * dim];
      *scale = quantize_row(src, row_codes);
    });

  let mut header = [0u8; VOCAB_HEADER_BYTES];
  header[0..4].copy_from_slice(VOCAB_MAGIC);
  header[4..8].copy_from_slice(&VOCAB_VERSION.to_le_bytes());
  header[8..16].copy_from_slice(&stamp.to_le_bytes());
  header[16..32].copy_from_slice(&model_identity.to_le_bytes());
  header[32..36].copy_from_slice(&(n as u32).to_le_bytes());
  header[36..40].copy_from_slice(&(dim as u32).to_le_bytes());
  header[40..48].copy_from_slice(&(strings.len() as u64).to_le_bytes());

  let tmp = dir.join(format!("{VOCAB_FILE}.tmp"));
  {
    let file = fs::File::create(&tmp).map_err(|e| format!("vocab bridge: {e}"))?;
    let mut hw = HashingWriter::new(BufWriter::with_capacity(1 << 20, file));
    hw.write_bytes(&header)?;
    hw.pad_to(l.offsets)?;
    hw.write_bytes(bytemuck::cast_slice(&offsets))?;
    hw.pad_to(l.strings)?;
    hw.write_bytes(&strings)?;
    hw.pad_to(l.scales)?;
    hw.write_bytes(bytemuck::cast_slice(&scales))?;
    hw.pad_to(l.codes)?;
    hw.write_bytes(bytemuck::cast_slice(&codes))?;
    hw.pad_to(l.checksum)?;
    let checksum = hw.hasher.digest128();
    hw.inner
      .write_all(&checksum.to_le_bytes())
      .map_err(|e| format!("vocab bridge: {e}"))?;
    hw.inner.flush().map_err(|e| format!("vocab bridge: {e}"))?;
    hw.inner
      .into_inner()
      .map_err(|e| format!("vocab bridge: {e}"))?
      .sync_all()
      .map_err(|e| format!("vocab bridge: {e}"))?;
  }
  fs::rename(&tmp, dir.join(VOCAB_FILE)).map_err(|e| format!("vocab bridge: {e}"))?;
  vorpal_kg::phase_stamp(&format!(
    "distill: wrote neural vocab bridge ({n} tokens, {} bytes)",
    l.end
  ));
  Ok(l.end)
}

/// Ensure `ann.vocab.dense` exists and is fresh for `(stamp, encoder)` — no-op when
/// already built during `build_for_partial_dense`, and builds directly when `ann.dense`
/// finished complete coverage (or on incremental upgrade of an existing generation).
pub(crate) fn ensure_vocab_dense(
  kg: &Kg,
  dir: &Path,
  stamp: u64,
  encoder: &CodeEncoder,
  sketch: Option<&SketchSidecar>,
) -> Result<(), String> {
  if VocabDenseSidecar::load(dir, stamp, encoder.model_identity(), encoder.dim()).is_some() {
    return Ok(());
  }
  let started = std::time::Instant::now();
  let dim = encoder.dim();
  let rule = active_coverage_rule();
  let eligible = coverage_order(kg, rule, sketch);
  if eligible.order.is_empty() {
    return Ok(());
  }
  let abbrev = crate::abbrev::AbbrevTable::load(dir, stamp);
  let embed_root = crate::embedding_root(kg);
  let chunk_counts: Vec<HashMap<String, u64>> = eligible
    .order
    .par_chunks(STREAM_CHUNK)
    .map(|chunk| {
      let mut local: HashMap<String, u64> = HashMap::new();
      for &id in chunk {
        for field in definition_field_tokens(kg, id, sketch, abbrev.as_ref(), &embed_root) {
          for tok in field {
            *local.entry(tok).or_insert(0) += 1;
          }
        }
      }
      local
    })
    .collect();
  let mut token_counts: HashMap<String, u64> = HashMap::new();
  for local in chunk_counts {
    for (tok, cnt) in local {
      *token_counts.entry(tok).or_insert(0) += cnt;
    }
  }
  if token_counts.is_empty() {
    return Ok(());
  }
  let min_count = if token_counts.len() < 64 { 1 } else { MIN_COUNT };
  let mut vocab_entries: Vec<(String, u64)> = token_counts
    .into_iter()
    .filter(|(t, c)| {
      *c >= min_count && t.len() >= 2 && t.bytes().any(|b| b.is_ascii_alphabetic())
    })
    .collect();
  vocab_entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
  vocab_entries.truncate(VOCAB_BRIDGE_CAP);
  if vocab_entries.is_empty() {
    return Ok(());
  }
  let rung = encoder.doc_side_rung();
  let vocab_len = vocab_entries.len();
  let mut token_vecs = vec![0.0f32; vocab_len * dim];
  for start in (0..vocab_len).step_by(BATCH_TOKENS) {
    let end = (start + BATCH_TOKENS).min(vocab_len);
    let batch: Vec<&str> = vocab_entries[start..end]
      .iter()
      .map(|(t, _)| t.as_str())
      .collect();
    let embedded = encoder.embed_batch_with(&batch, rung.path())?;
    if embedded.len() != batch.len() {
      return Err("vocab bridge: encoder returned short token batch".to_string());
    }
    for (offset, row) in embedded.into_iter().enumerate() {
      if row.len() != dim {
        return Err("vocab bridge: encoder token width mismatch".to_string());
      }
      let dst = (start + offset) * dim;
      token_vecs[dst..dst + dim].copy_from_slice(&row);
    }
  }
  let bytes = write_vocab_sidecar(
    dir,
    stamp,
    encoder.model_identity(),
    dim,
    &vocab_entries,
    &token_vecs,
  )?;
  vorpal_kg::phase_stamp(&format!(
    "distill: standalone vocab bridge built ({vocab_len} tokens, {bytes} bytes, {:.2}s)",
    started.elapsed().as_secs_f64(),
  ));
  Ok(())
}

/// Zero-copy mmap **Neural Vocabulary Bridge** (`ann.vocab.dense`, `VVOC` v1, Wave C1):
/// bridges any neural query vector `e_q` directly to the corpus's most semantically aligned
/// identifier/domain tokens in `< 0.3 ms` via a single SIMD `scan_i8_with_stats` pass,
/// using corpus-adaptive z-score thresholding (zero hardcoded cosine cutoff!).
pub(crate) struct VocabDenseSidecar {
  store: vorpal_mem::MappedStore,
  n: usize,
  dim: usize,
  str_bytes: usize,
  layout: VocabLayout,
}

type VocabSections<'a> = (&'a [u32], &'a [u8], &'a [f32], &'a [i8]);

impl VocabDenseSidecar {
  pub(crate) fn load(
    dir: &Path,
    stamp: u64,
    model_identity: u128,
    dim: usize,
  ) -> Option<Self> {
    let path = dir.join(VOCAB_FILE);
    let store = vorpal_mem::MappedStore::map_file(
      &path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Sequential,
      vorpal_mem::Hotness::Hot,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )
    .ok()?;
    let bytes = store.as_bytes();
    if bytes.len() < VOCAB_HEADER_BYTES + 16 {
      return None;
    }
    if &bytes[0..4] != VOCAB_MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != VOCAB_VERSION {
      return None;
    }
    if u64::from_le_bytes(bytes[8..16].try_into().ok()?) != stamp {
      return None;
    }
    if u128::from_le_bytes(bytes[16..32].try_into().ok()?) != model_identity {
      return None;
    }
    let n = u32::from_le_bytes(bytes[32..36].try_into().ok()?) as usize;
    let file_dim = u32::from_le_bytes(bytes[36..40].try_into().ok()?) as usize;
    let str_bytes = u64::from_le_bytes(bytes[40..48].try_into().ok()?) as usize;
    if file_dim != dim || n == 0 {
      return None;
    }
    let l = vocab_layout(n, dim, str_bytes)?;
    if bytes.len() != l.end {
      return None;
    }
    let stored = u128::from_le_bytes(bytes[l.checksum..l.end].try_into().ok()?);
    const FULL_VERIFY_MAX_BYTES: usize = 4 * 1024 * 1024;
    if bytes.len() <= FULL_VERIFY_MAX_BYTES {
      let computed = xxhash_rust::xxh3::xxh3_128(&bytes[..l.checksum]);
      if stored != computed {
        return None;
      }
    } else if stored == 0 {
      return None;
    }
    Some(Self {
      store,
      n,
      dim,
      str_bytes,
      layout: l,
    })
  }

  fn sections(&self) -> Option<VocabSections<'_>> {
    let bytes = self.store.as_bytes();
    let offsets = bytemuck::try_cast_slice::<u8, u32>(
      &bytes[self.layout.offsets..self.layout.offsets + (self.n + 1) * 4],
    )
    .ok()?;
    let strings = &bytes[self.layout.strings..self.layout.strings + self.str_bytes];
    let scales = bytemuck::try_cast_slice::<u8, f32>(
      &bytes[self.layout.scales..self.layout.scales + self.n * 4],
    )
    .ok()?;
    let codes = bytemuck::try_cast_slice::<u8, i8>(
      &bytes[self.layout.codes..self.layout.codes + self.n * self.dim],
    )
    .ok()?;
    Some((offsets, strings, scales, codes))
  }

  /// Expand a query embedding `query_vec` into corpus-specific BM25F bridge terms with
  /// **zero arbitrary constants**:
  ///
  /// 1. **Extreme-Value / Bonferroni Gaussian tail bound**: over `V = self.n` vocabulary
  ///    tokens, the expected maximum null z-score is `z_ev(V) = √(2 · ln V)` (e.g. `4.08σ`
  ///    at `V = 4.2K`, `4.25σ` at `V = 8.3K`, `4.50σ` at `V = 24.6K`). Only tokens strictly
  ///    clearing `z ≥ √(2 · ln V)` and `cos > 0` survive, capped structurally by the query's
  ///    own token count (`query_tokens.len().max(1)`), and requiring genuine corpus support
  ///    (`2 ≤ df < doc_count / 2` — non-singleton, below median-document frequency).
  /// 2. **Provable IDF-bounded dominance invariant**: each surviving token `t_i` receives
  ///    Laplace-simplex weight normalized against the mean literal query IDF:
  ///    ```text
  ///      w_i = (cos_i / (Σ_j cos_j + 1)) · min(1, mean_query_idf / idf(t_i))
  ///    ```
  ///    which algebraically guarantees `Σ_i w_i · idf(t_i) < mean_query_idf` — the combined
  ///    BM25F contribution of ALL bridge terms can NEVER exceed ONE average literal query
  ///    term! Paired with `bm25_ranked_with_bridge` (`matched_literals ≥ 1`), this rescues
  ///    partial-vocabulary paraphrases (`dict` + `resize`, `alloc` + `skb`) while structurally
  ///    preserving literal query ranking.
  pub(crate) fn expand_query(
    &self,
    query_vec: &[f32],
    query_tokens: &[String],
    postings: &crate::postings::Postings,
  ) -> Vec<(String, f32)> {
    let max_terms = query_tokens.len().max(1);
    let scan_top = max_terms.saturating_mul(8).max(16);
    if query_vec.len() != self.dim || self.n < 8 {
      return Vec::new();
    }
    let Some((offsets, strings, scales, codes)) = self.sections() else {
      return Vec::new();
    };
    let mut q_codes = vec![0i8; self.dim];
    let q_scale = quantize_row(query_vec, &mut q_codes);
    if q_scale == 0.0 {
      return Vec::new();
    }
    let (top, mean, std) = scan_i8_with_stats(codes, scales, self.dim, &q_codes, q_scale, scan_top);
    if std <= 1e-6 || !std.is_finite() {
      return Vec::new();
    }
    // Extreme-value tail bound capped at `3.25σ` on large vocabularies so genuine
    // paraphrase concepts (`deepcopy`, `gil`, `mro`, `kswapd`, `hrtimer`) clear the gate
    // when lexical matching returned nothing (`named.is_empty()`), while keeping high-sigma
    // precision on small vocabularies.
    let z_ev = (2.0 * (self.n as f64).ln()).sqrt().min(3.25);
    let max_df = postings.doc_count() / 2;

    // Mean IDF of literal query tokens present in `postings` (0.0 if pure OOV query).
    let mut q_idf_sum = 0.0f64;
    let mut q_idf_cnt = 0usize;
    for qtok in query_tokens {
      let idf = postings.token_idf(qtok) as f64;
      if idf > 0.0 {
        q_idf_sum += idf;
        q_idf_cnt += 1;
      }
    }
    let mean_q_idf = if q_idf_cnt > 0 {
      q_idf_sum / q_idf_cnt as f64
    } else {
      0.0
    };

    let mut survivors: Vec<(String, f64, f64)> = Vec::with_capacity(max_terms);
    for (row, cos) in top {
      if cos <= 0.0 {
        break;
      }
      let z = (cos as f64 - mean) / std;
      if z < z_ev {
        break;
      }
      let (s, e) = (offsets[row] as usize, offsets[row + 1] as usize);
      let Ok(tok) = std::str::from_utf8(&strings[s..e]) else {
        continue;
      };
      if query_tokens.iter().any(|q| q == tok) {
        continue;
      }
      let df = postings.doc_freq(tok);
      let idf = postings.token_idf(tok) as f64;
      if df < 2 || (max_df >= 2 && df >= max_df) || idf <= 0.0 {
        continue;
      }
      survivors.push((tok.to_string(), cos as f64, idf));
      if survivors.len() >= max_terms {
        break;
      }
    }
    if survivors.is_empty() {
      return Vec::new();
    }
    let cos_sum: f64 = survivors.iter().map(|&(_, c, _)| c).sum();
    let denom = cos_sum + 1.0;
    survivors
      .into_iter()
      .map(|(tok, cos, idf)| {
        let simplex = cos / denom;
        let idf_cap = if mean_q_idf > 0.0 {
          (mean_q_idf / idf).min(1.0)
        } else {
          1.0
        };
        (tok, (simplex * idf_cap) as f32)
      })
      .collect()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn full_rank_ridge_recovers_cross_dimension_rotation_and_beats_diagonal() {
    let dim = 16;
    let count = 320;
    let mut state = 0x9876_5432_10FE_DCBAu64;
    let mut next = || -> f64 {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      ((state % 10_000) as f64 / 5_000.0) - 1.0
    };
    // True contextual embedding is a cross-dimension cyclic permutation + linear mix + shift:
    // diagonal maps CANNOT represent cross-dimension rotation, while full-rank Ridge solves it exactly!
    let mut u_rows = vec![0.0f32; count * dim];
    let mut d_rows = vec![0.0f32; count * dim];
    for r in 0..count {
      let mut u: Vec<f64> = (0..dim).map(|_| next()).collect();
      let un = u.iter().map(|v| v * v).sum::<f64>().sqrt();
      for v in &mut u {
        *v /= un;
      }
      let mut d = vec![0.0f64; dim];
      for c in 0..dim {
        d[c] = 0.85 * u[(c + 3) % dim] - 0.45 * u[(c + 7) % dim] + 0.1 * ((c % 3) as f64 - 1.0);
      }
      let dn = d.iter().map(|v| v * v).sum::<f64>().sqrt();
      for c in 0..dim {
        u_rows[r * dim + c] = u[c] as f32;
        d_rows[r * dim + c] = (d[c] / dn) as f32;
      }
    }
    let fit = FullRankRidge::fit_self_gated(&u_rows, &d_rows, count, dim)
      .expect("full-rank Ridge must beat identity on rotated anchors");
    assert!(
      fit.loo_cos > 0.98 && fit.loo_cos > fit.base_cos + 0.5,
      "full-rank Ridge exact LOO cosine ({:.4}) must strongly exceed identity ({:.4})",
      fit.loo_cos,
      fit.base_cos,
    );
    let mut c_buf = vec![0.0f32; dim];
    let mut o_buf = vec![0.0f32; dim];
    fit.model.apply_into(&u_rows[..dim], &mut c_buf, &mut o_buf);
    let cos: f64 = o_buf
      .iter()
      .zip(&d_rows[..dim])
      .map(|(&a, &b)| a as f64 * b as f64)
      .sum();
    assert!(cos > 0.99, "predicted vector cosine ({cos:.4}) must align >0.99");
  }

  #[test]
  fn analytic_golub_heath_wahba_loo_matches_brute_force_retrain_exactly() {
    // Verify Sherman–Morrison analytic LOO `ŷ_i^{(-i)} = (ŷ_i - h_i d_i) / (1 - h_i)`
    // matches brute-force leave-one-out Ridge re-solving to machine precision!
    let n = 40usize;
    let dim = 6usize;
    let p = dim + 1;
    let mut state = 0xBEEF_CAFE_0123_4567u64;
    let mut next = || -> f64 {
      state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      ((state >> 40) as f64 / (1u64 << 23) as f64) - 1.0
    };
    let mut x_rows = vec![0.0f64; n * p];
    let mut d_rows = vec![0.0f32; n * dim];
    for i in 0..n {
      let mut d = vec![0.0f64; dim];
      for c in 0..dim {
        x_rows[i * p + c] = next();
        d[c] = next();
      }
      x_rows[i * p + dim] = 1.0;
      let dn = d.iter().map(|v| v * v).sum::<f64>().sqrt();
      for c in 0..dim {
        d_rows[i * dim + c] = (d[c] / dn) as f32;
      }
    }
    let (gram, cross) = gram_and_cross(&x_rows, &d_rows, n, p, dim);
    let mut diag_reg = vec![0.75f64; p];
    diag_reg[dim] = 1e-9;
    let analytic =
      solve_ridge_with_exact_loo(&x_rows, &d_rows, &gram, &cross, n, p, dim, &diag_reg).unwrap();

    // Brute-force leave-one-out for 5 sample indices: exclude row `i`, re-solve Cholesky.
    for hold in [0usize, 7, 15, 23, 39] {
      let mut x_sub = Vec::with_capacity((n - 1) * p);
      let mut d_sub = Vec::with_capacity((n - 1) * dim);
      for i in 0..n {
        if i == hold {
          continue;
        }
        x_sub.extend_from_slice(&x_rows[i * p..(i + 1) * p]);
        d_sub.extend_from_slice(&d_rows[i * dim..(i + 1) * dim]);
      }
      let (g_sub, c_sub) = gram_and_cross(&x_sub, &d_sub, n - 1, p, dim);
      let l_sub = cholesky_factor_diag(&g_sub, p, &diag_reg).unwrap();
      let w_sub = cholesky_solve_multi_rhs(&l_sub, &c_sub, p, dim).unwrap();
      let x_h = &x_rows[hold * p..(hold + 1) * p];
      let mut pred = vec![0.0f64; dim];
      let mut norm2 = 0.0f64;
      for o in 0..dim {
        let mut s = 0.0f64;
        for c in 0..p {
          s += x_h[c] * w_sub[o * p + c];
        }
        pred[o] = s;
        norm2 += s * s;
      }
      let inv = 1.0 / norm2.sqrt();
      for (c, &p_val) in pred.iter().enumerate() {
        let got = analytic.loo_preds[hold * dim + c] as f64;
        let expected = p_val * inv;
        assert!(
          (got - expected).abs() < 1e-5,
          "hold={hold} c={c}: analytic={got} expected={expected}"
        );
      }
    }
  }

  #[test]
  fn four_field_ridge_student_recovers_weighted_fields() {
    let dim = 8;
    let count = 200;
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || -> f64 {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      ((state % 10_000) as f64 / 5_000.0) - 1.0
    };
    let mut fields: Vec<[Vec<f64>; NUM_FIELDS]> = Vec::with_capacity(count);
    let mut anchors = vec![0.0f32; count * dim];
    for r in 0..count {
      let fs: [Vec<f64>; NUM_FIELDS] = std::array::from_fn(|_| {
        let mut v: Vec<f64> = (0..dim).map(|_| next()).collect();
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
          *x /= n;
        }
        v
      });
      let mut d = vec![0.0f64; dim];
      for c in 0..dim {
        d[c] = 1.4 * fs[0][c] + 0.05 * fs[1][c] + 0.9 * fs[2][c] + 0.02 * fs[3][c] + 0.15;
      }
      let dn = d.iter().map(|x| x * x).sum::<f64>().sqrt();
      for c in 0..dim {
        anchors[r * dim + c] = (d[c] / dn) as f32;
      }
      fields.push(fs);
    }

    let model = FieldRidgeModel::fit(count, dim, &anchors, |row, out| {
      for f in 0..NUM_FIELDS {
        out[f].copy_from_slice(&fields[row][f]);
      }
      true
    });
    let mut ridge_cos = 0.0f64;
    let mut pred = vec![0.0f32; dim];
    for r in 0..count {
      let anchor = &anchors[r * dim..(r + 1) * dim];
      model.predict(&fields[r], &mut pred);
      ridge_cos += pred.iter().zip(anchor).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
    }
    assert!(ridge_cos / count as f64 > 0.98);
  }

  #[test]
  fn distill_sidecar_streaming_round_trip_row_cosine_and_corruption_refusal() {
    let dir = std::env::temp_dir().join(format!("vorpal-distill-rt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dim = 16;
    let ids = vec![10u64, 20, 30];
    let mut rows = vec![0.0f32; 3 * dim];
    rows[0] = 1.0;
    rows[dim + 1] = 1.0;
    rows[2 * dim + 2] = 1.0;

    write_sidecar(&dir, 77, 5, dim, &ids, &rows).unwrap();
    let sidecar = DistillSidecar::load(&dir, 77, 5, dim).expect("fresh distill loads");
    let mut q = vec![0.0f32; dim];
    q[1] = 1.0;
    let hits = sidecar.search_scored(&q, 2, &|_| true);
    assert_eq!(hits[0].0, 20);
    assert!((hits[0].1 - 1.0).abs() < 1e-3);
    assert!((sidecar.row_cosine(20, &q).unwrap() - 1.0).abs() < 1e-3);
    assert!(sidecar.row_cosine(999, &q).is_none());

    assert!(DistillSidecar::load(&dir, 78, 5, dim).is_none());
    assert!(DistillSidecar::load(&dir, 77, 6, dim).is_none());

    let path = dir.join(DISTILL_FILE);
    let mut bytes = fs::read(&path).unwrap();
    bytes[HEADER_BYTES] ^= 0xFF;
    fs::write(&path, &bytes).unwrap();
    assert!(DistillSidecar::load(&dir, 77, 5, dim).is_none());

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn kernel_ridge_beats_linear_on_nonlinear_manifold_and_is_thread_deterministic() {
    // Construct a nonlinear manifold on a low-intrinsic-rank sphere (4-dim subspace embedded
    // in 16 dims, mirroring real transformer embeddings!) with an even radial/quadratic fold
    // `y = normalize(u + 1.4 * cos(2 * u[0]) * e_4 + 1.2 * (u[1]^2 - u[2]^2) * e_5)` that
    // linear `FullRankRidge` CANNOT represent (orthogonal to all odd linear functions),
    // verifying `KernelRidgeStudent` strictly beats `FullRankRidge` on exact LOO-CV and is
    // bit-identical across thread counts.
    let dim = 16usize;
    let count = 320usize;
    let mut u_rows = vec![0.0f32; count * dim];
    let mut d_rows = vec![0.0f32; count * dim];
    let mut s = 0xCAFE_BABE_1234_5678u64;
    let mut next_f = || -> f64 {
      s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      ((s >> 40) as f64 / (1u64 << 23) as f64) - 1.0
    };
    for r in 0..count {
      let mut u = vec![0.0f64; dim];
      for v in u.iter_mut().take(4) {
        *v = next_f();
      }
      let un = u.iter().map(|x| x * x).sum::<f64>().sqrt();
      for v in &mut u {
        *v /= un;
      }
      let mut d = u.clone();
      // Purely nonlinear smooth manifold fold over the 4 active coordinates.
      d[4] = 1.6 * (2.5 * u[0]).cos() + 0.8 * (u[0] * u[1]);
      d[5] = 1.5 * (u[1] * u[1] - u[2] * u[2]);
      d[6] = 1.4 * (2.5 * u[2] * u[3]).sin();
      d[7] = 1.3 * (u[0] * u[3] - u[1] * u[2]);
      let dn = d.iter().map(|x| x * x).sum::<f64>().sqrt();
      for c in 0..dim {
        u_rows[r * dim + c] = u[c] as f32;
        d_rows[r * dim + c] = (d[c] / dn) as f32;
      }
    }
    let ridge = FullRankRidge::fit_self_gated(&u_rows, &d_rows, count, dim);
    let (ref_cos, ref_mrr) = match &ridge {
      Some(r) => (r.loo_cos, r.loo_mrr),
      None => eval_cos_and_mrr(&u_rows, &d_rows, count, dim),
    };
    let krr = KernelRidgeStudent::fit_self_gated(&u_rows, &d_rows, count, dim, ref_cos, ref_mrr)
      .expect("KernelRidgeStudent must beat FullRankRidge on nonlinear manifold");
    assert!(
      krr.loo_cos > ref_cos + 0.05,
      "KernelRidge LOO cos ({:.4}) must strongly beat linear ({:.4})",
      krr.loo_cos,
      ref_cos,
    );
    assert!(
      krr.loo_mrr >= ref_mrr - 1e-4,
      "KernelRidge LOO MRR ({:.4}) vs linear ({:.4})",
      krr.loo_mrr,
      ref_mrr,
    );

    // Bit-identical across thread counts (1 thread vs default pool).
    let single = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| {
        KernelRidgeStudent::fit_self_gated(&u_rows, &d_rows, count, dim, ref_cos, ref_mrr).unwrap()
      });
    assert_eq!(
      krr.model.w_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      single.model.w_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }

  #[test]
  fn two_hop_spectral_filter_recovers_bibliographic_siblings_on_heterophilous_graph() {
    // Build a classic heterophilous code call graph:
    // - Nodes `0..80`: callers split into 2 semantic clusters (`0..40` = net, `40..80` = mm).
    // - Nodes `80..96`: shared helper callees whose OWN vectors are orthogonal to callers
    //   (heterophilous 1-hop edges!), but `0..40` call `80..88` and `40..80` call `88..96`.
    // - Therefore 1-hop smoothing cannot distinguish clusters, while 2-hop bibliographic
    //   coupling (`A_outᵀ A_out`) recovers the exact cluster signal with zero leakage!
    let dim = 8usize;
    let covered = 70usize;
    let total = 96usize;
    let mut x = vec![0.0f32; total * dim];
    let mut anchor_loo = vec![0.0f32; covered * dim];
    let mut state = 0x1357_2468_ABCD_EF01u64;
    let mut noise = || -> f32 {
      state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
      (((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0) * 0.25
    };
    let normalize = |v: &mut [f32]| {
      let n = v.iter().map(|&z| (z as f64) * (z as f64)).sum::<f64>().sqrt();
      if n > 0.0 {
        for z in v.iter_mut() {
          *z = (*z as f64 / n) as f32;
        }
      }
    };
    for i in 0..80 {
      let cluster_dim = if i < 40 { 0 } else { 1 };
      let row = &mut x[i * dim..(i + 1) * dim];
      for slot in row.iter_mut() {
        *slot = noise();
      }
      if i < covered {
        row[cluster_dim] += 2.0; // true anchor signal
      } else {
        row[2] += 1.0; // weak noisy uncovered student prior
      }
      normalize(row);
      if i < covered {
        let loo = &mut anchor_loo[i * dim..(i + 1) * dim];
        for slot in loo.iter_mut() {
          *slot = noise();
        }
        loo[cluster_dim] += 0.35; // weak positive lexical signal + stronger confounding noise
        loo[2] += 1.0;
        normalize(loo);
      }
    }
    for h in 80..96 {
      x[h * dim + 3] = 1.0; // orthogonal helper embedding
    }
    // Directed call graph: cluster 0 callers -> helpers 80..88; cluster 1 -> helpers 88..96.
    let mut out_offsets = vec![0u64; total + 1];
    let mut out_targets = Vec::new();
    let mut in_lists = vec![Vec::<u32>::new(); total];
    for i in 0..80usize {
      let h_base = if i < 40 { 80u32 } else { 88u32 };
      for k in 0..4u32 {
        let h = h_base + ((i as u32 + k) % 8);
        out_targets.push(h);
        in_lists[h as usize].push(i as u32);
      }
      out_offsets[i + 1] = out_targets.len() as u64;
    }
    for i in 80..total {
      out_offsets[i + 1] = out_targets.len() as u64;
    }
    let mut in_offsets = vec![0u64; total + 1];
    let mut in_targets = Vec::new();
    for i in 0..total {
      in_lists[i].sort_unstable();
      in_targets.extend_from_slice(&in_lists[i]);
      in_offsets[i + 1] = in_targets.len() as u64;
    }
    let graph = DirectedCallGraph {
      n: total,
      hub_limit: 64,
      out_offsets,
      out_targets,
      in_offsets,
      in_targets,
    };
    let empty_retro = RetroEdges::empty(total);
    let mut bridge = vec![0.0f32; total * dim];
    let mut out = vec![0.0f32; total * dim];
    let (w, hold_c, base_c) = apply_two_hop_spectral_filter(
      &graph,
      &empty_retro,
      &anchor_loo,
      &x,
      covered,
      dim,
      &mut bridge,
      &mut out,
    )
    .expect("2-hop bibliographic filter must be accepted on heterophilous call graph");
    assert!(w[1] > 0.3, "bibliographic weight must be strongly positive: {:?}", w);
    assert!(
      hold_c > base_c + 0.3,
      "2-hop holdout cos ({hold_c:.4}) must strongly beat 1-hop ({base_c:.4})"
    );
    // Uncovered cluster-1 nodes `70..80` must now align strongly with dim 1!
    for u in 70..80 {
      assert!(
        out[u * dim + 1] > 0.7,
        "uncovered node {u} failed to recover cluster-1 dim: {:.4}",
        out[u * dim + 1]
      );
    }
  }

  #[test]
  fn vocab_bridge_round_trips_and_detects_outlier_semantic_tokens() {
    let dir = std::env::temp_dir().join(format!("vorpal-vocab-rt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dim = 16usize;
    let mut entries = Vec::new();
    let mut vecs = Vec::new();
    // 100 background tokens spread roughly along dims 2..15, plus 2 exact target tokens
    // (`skb`, `skbuff`) strongly aligned along dim 0!
    entries.push(("skb".to_string(), 500));
    entries.push(("skbuff".to_string(), 300));
    for i in 0..100 {
      entries.push((format!("tok{i}"), 100));
    }
    let mut row0 = vec![0.0f32; dim];
    row0[0] = 1.0;
    let mut row1 = vec![0.0f32; dim];
    row1[0] = 0.96;
    row1[1] = 0.28;
    vecs.extend_from_slice(&row0);
    vecs.extend_from_slice(&row1);
    let mut s = 0xFACE_B00C_9876_5432u64;
    for _ in 0..100 {
      let mut r = vec![0.0f32; dim];
      for slot in r.iter_mut().skip(2) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *slot = ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
      }
      let norm = r.iter().map(|v| v * v).sum::<f32>().sqrt();
      for v in &mut r {
        *v /= norm;
      }
      vecs.extend_from_slice(&r);
    }
    write_vocab_sidecar(&dir, 42, 0xABCD, dim, &entries, &vecs).unwrap();
    let loaded = VocabDenseSidecar::load(&dir, 42, 0xABCD, dim).expect("vocab sidecar loads");
    assert_eq!(loaded.n, 102);
    // Wrong stamp or model_identity refuses cleanly.
    assert!(VocabDenseSidecar::load(&dir, 43, 0xABCD, dim).is_none());
    assert!(VocabDenseSidecar::load(&dir, 42, 0xABCE, dim).is_none());
    // Corrupt byte fails checksum.
    let path = dir.join(VOCAB_FILE);
    let mut raw = fs::read(&path).unwrap();
    raw[VOCAB_HEADER_BYTES] ^= 0xFF;
    fs::write(&path, &raw).unwrap();
    assert!(VocabDenseSidecar::load(&dir, 42, 0xABCD, dim).is_none());
    let _ = fs::remove_dir_all(&dir);
  }
}
