//! Warm-time encoder vocabulary distillation + clamped-anchor graph retrofit
//! (docs/IMPROVEMENTS.md items #18 & #17): when the opt-in neural encoder's doc-side
//! dense fill (`ann.dense`) stops early under a time cap — covering only a prefix of
//! `eligible` definitions (e.g., 5–15% on Linux kernel scale) — this module fills the
//! REMAINING uncovered `eligible` definitions in seconds:
//!
//! 1. **Vocabulary distillation (#18)**: collect distinct identifier + doc-sentence
//!    tokens across the `eligible` population (`count >= 2`, capped at `MAX_VOCAB_TOKENS`
//!    deterministically by `(count desc, token asc)`), batch-encode them once on the
//!    encoder's doc-side GEMM rung (`BATCH_TOKENS = 512`), and form uSIF-weighted
//!    unit priors `u_i` for every `eligible` definition.
//! 2. **Closed-form diagonal anchor calibration**: over the covered definitions
//!    (`0..coverage`, which hold both true contextual `CodeRankEmbed` rows `d_i` and
//!    distilled priors `u_i`), solve the exact per-dimension 1-D least squares
//!    `d_{i,c} ≈ s_c · u_{i,c} + b_c` in f64 (removing single-token-vs-document mean
//!    and variance shift without distorting the CodeRankEmbed query space).
//! 3. **Clamped-anchor Chebyshev graph propagation (#17 + #7)**: pin covered rows
//!    `0..coverage` bit-identically to their true contextual encoder vectors `d_i`
//!    (`clamped[i] = true`), initialize uncovered rows `coverage..eligible` to their
//!    calibrated distilled priors `d̂_j`, and solve the convex graph-Laplacian retrofit
//!    objective (`vorpal_ann::retrofit::retrofit_clamped_into`, Faruqui α = 1.0) over
//!    corpus-weighted, hub-pruned graph edges — propagating true contextual encoder
//!    semantics from covered hubs into uncovered callers/callees.
//! 4. **Zero pollution of `ann.dense`**: only the UNCOVERED rows (`coverage..eligible`)
//!    persist to `ann.distill` + `ann.distill.json` (keyed by stamp, model_identity,
//!    surface recipe, and `base_coverage`), so `ann.dense`'s resumable checkpoints and
//!    `rerank_with_encoder`'s exact `contains()`/`row_cosine()` reuse stay 100% pure
//!    true encoder rows. When `ann.dense` finishes complete, `ann.distill` is removed.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::Path;

use rayon::prelude::*;
use vorpal_ann::dense::{RESCORE_OVERSAMPLE, quantize_row, rescore_f16, row_to_f16, scan_i8};
use vorpal_ann::encoder::CodeEncoder;
use vorpal_ann::learned::{MIN_COUNT, UsifWeighting};
use vorpal_ann::retrofit::{RetroEdges, retrofit_clamped_into};
use vorpal_kg::{Kg, NodeId};

use crate::dense::{DenseRecord, DenseSidecar, active_coverage_rule, coverage_order};
use crate::sketch::SketchSidecar;

pub(crate) const DISTILL_FILE: &str = "ann.distill";
pub(crate) const DISTILL_RECORD_FILE: &str = "ann.distill.json";
const MAGIC: &[u8; 4] = b"VDSL";
pub(crate) const VERSION: u32 = 1;
/// Fixed header: magic(4) + version(4) + stamp(8) + base_coverage(8) + n(8) + dim(4) + pad(4).
const HEADER_BYTES: usize = 40;
/// Single-token encoder batch size (tiny sequences ~3–5 subwords, saturates GPU/BLAS cleanly).
const BATCH_TOKENS: usize = 512;
/// Structural cap on distilled vocabulary entries (keeps warm distillation ~1–4s even on
/// multi-million-node monorepos while covering >99% of token occurrences).
const MAX_VOCAB_TOKENS: usize = 65_536;
/// Minimum covered anchors required to fit per-dimension diagonal slope `s_c` (below this,
/// pure mean-shift translation `s_c = 1, b_c = mean(d - u)` avoids overfitting).
const MIN_SLOPE_ANCHORS: usize = 64;
/// Threshold in bytes above which the 3 retrofit working buffers spill to `ScratchMmap`.
const SCRATCH_THRESHOLD_BYTES: usize = 512 * 1024 * 1024;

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

fn write_record(dir: &Path, record: &DistillRecord) -> std::io::Result<()> {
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
  let json = serde_json::to_string(&fields).map_err(std::io::Error::other)?;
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
  halves: usize,
  checksum: usize,
  end: usize,
}

fn layout(n: usize, dim: usize) -> Option<Layout> {
  let align = |at: usize| at.checked_add(7).map(|a| a & !7);
  let ids = HEADER_BYTES;
  let scales = align(ids.checked_add(n.checked_mul(8)?)?)?;
  let codes = align(scales.checked_add(n.checked_mul(4)?)?)?;
  let halves = align(codes.checked_add(n.checked_mul(dim)?)?)?;
  let checksum = align(halves.checked_add(n.checked_mul(dim)?.checked_mul(2)?)?)?;
  let end = checksum.checked_add(16)?;
  Some(Layout { ids, scales, codes, halves, checksum, end })
}

type Sections<'a> = (&'a [u64], &'a [f32], &'a [i8], &'a [u16]);

/// Write `ann.distill` (tmp + fsync + rename), sealed with trailing xxh3-128 checksum.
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
  let mut scales = vec![0.0f32; n];
  let mut codes = vec![0i8; n * dim];
  let mut halves = vec![0u16; n * dim];
  codes
    .par_chunks_exact_mut(dim)
    .zip(halves.par_chunks_exact_mut(dim))
    .zip(scales.par_iter_mut())
    .zip(rows_f32.par_chunks_exact(dim))
    .for_each(|(((row_codes, row_halves), scale), row)| {
      *scale = quantize_row(row, row_codes);
      row_to_f16(row, row_halves);
    });

  let mut bytes = vec![0u8; l.end];
  bytes[0..4].copy_from_slice(MAGIC);
  bytes[4..8].copy_from_slice(&VERSION.to_le_bytes());
  bytes[8..16].copy_from_slice(&stamp.to_le_bytes());
  bytes[16..24].copy_from_slice(&(base_coverage as u64).to_le_bytes());
  bytes[24..32].copy_from_slice(&(n as u64).to_le_bytes());
  bytes[32..36].copy_from_slice(&(dim as u32).to_le_bytes());
  bytes[l.ids..l.ids + n * 8].copy_from_slice(bytemuck::cast_slice(ids));
  bytes[l.scales..l.scales + n * 4].copy_from_slice(bytemuck::cast_slice(&scales));
  bytes[l.codes..l.codes + n * dim].copy_from_slice(bytemuck::cast_slice(&codes));
  bytes[l.halves..l.halves + n * dim * 2].copy_from_slice(bytemuck::cast_slice(&halves));
  let checksum = xxhash_rust::xxh3::xxh3_128(&bytes[..l.checksum]);
  bytes[l.checksum..l.end].copy_from_slice(&checksum.to_le_bytes());

  let tmp = dir.join(format!("{DISTILL_FILE}.tmp"));
  {
    let mut file = fs::File::create(&tmp).map_err(|e| format!("distill sidecar: {e}"))?;
    file.write_all(&bytes).map_err(|e| format!("distill sidecar: {e}"))?;
    file.sync_all().map_err(|e| format!("distill sidecar: {e}"))?;
  }
  fs::rename(&tmp, dir.join(DISTILL_FILE)).map_err(|e| format!("distill sidecar: {e}"))?;
  Ok(l.end)
}

/// Closed-form per-dimension diagonal affine calibration mapping token-distilled unit
/// priors `priors` onto true contextual encoder anchor rows `anchors` (`count × dim`):
/// fits `anchor_c ≈ slope[c] * prior_c + bias[c]` in f64 over rows where both vectors
/// are nonzero. Deterministic (ascending row order).
fn fit_diagonal_calibration(
  priors: &[f32],
  anchors: &[f32],
  count: usize,
  dim: usize,
) -> (Vec<f64>, Vec<f64>) {
  let mut sum_u = vec![0.0f64; dim];
  let mut sum_d = vec![0.0f64; dim];
  let mut sum_uu = vec![0.0f64; dim];
  let mut sum_ud = vec![0.0f64; dim];
  let mut live = 0usize;
  for row in 0..count {
    let u = &priors[row * dim..(row + 1) * dim];
    let d = &anchors[row * dim..(row + 1) * dim];
    if !u.iter().any(|&v| v != 0.0) || !d.iter().any(|&v| v != 0.0) {
      continue;
    }
    live += 1;
    for c in 0..dim {
      let uv = u[c] as f64;
      let dv = d[c] as f64;
      sum_u[c] += uv;
      sum_d[c] += dv;
      sum_uu[c] += uv * uv;
      sum_ud[c] += uv * dv;
    }
  }
  if live == 0 {
    return (vec![1.0; dim], vec![0.0; dim]);
  }
  let inv_n = 1.0 / live as f64;
  let mut var_u = vec![0.0f64; dim];
  let mut cov_ud = vec![0.0f64; dim];
  let mut max_var = 0.0f64;
  for c in 0..dim {
    let mu = sum_u[c] * inv_n;
    let md = sum_d[c] * inv_n;
    let v = (sum_uu[c] * inv_n - mu * mu).max(0.0);
    var_u[c] = v;
    cov_ud[c] = sum_ud[c] * inv_n - mu * md;
    if v > max_var {
      max_var = v;
    }
  }
  let floor = max_var * f32::EPSILON as f64;
  let mut slope = vec![1.0f64; dim];
  let mut bias = vec![0.0f64; dim];
  for c in 0..dim {
    let mu = sum_u[c] * inv_n;
    let md = sum_d[c] * inv_n;
    let s = if live >= MIN_SLOPE_ANCHORS && var_u[c] > floor {
      // Positive-clamped slope: never invert an encoder coordinate axis on noisy subsets.
      (cov_ud[c] / var_u[c]).clamp(0.0, 2.0)
    } else {
      1.0
    };
    slope[c] = s;
    bias[c] = md - s * mu;
  }
  (slope, bias)
}

/// Apply `(slope, bias)` calibration to a nonzero unit prior row and L2-normalize.
fn apply_calibration(row: &mut [f32], slope: &[f64], bias: &[f64]) {
  if !row.iter().any(|&v| v != 0.0) {
    return;
  }
  let mut norm2 = 0.0f64;
  let mut tmp = vec![0.0f64; row.len()];
  for (c, &u) in row.iter().enumerate() {
    let v = slope[c] * (u as f64) + bias[c];
    tmp[c] = v;
    norm2 += v * v;
  }
  if norm2 > 0.0 && norm2.is_finite() {
    let inv = 1.0 / norm2.sqrt();
    for (slot, &v) in row.iter_mut().zip(&tmp) {
      *slot = (v * inv) as f32;
    }
  }
}

/// Tokenize one eligible definition for vocabulary distillation (name + signature +
/// basename + optional cleaned doc sentence).
fn definition_tokens(kg: &Kg, id: u64, sketch: Option<&SketchSidecar>) -> Vec<String> {
  let Some(view) = kg.node(NodeId::new(id)) else {
    return Vec::new();
  };
  let mut tokens = vorpal_ann::tokenize(view.name);
  tokens.extend(vorpal_ann::tokenize(view.signature));
  let basename = view.path.rsplit('/').next().unwrap_or(view.path);
  tokens.extend(vorpal_ann::tokenize(basename));
  if let Some(s) = sketch {
    let doc = s.doc_sentence(id);
    if !doc.is_empty() {
      tokens.extend(vorpal_ann::tokenize(doc));
    }
  }
  tokens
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
/// `dense_record.coverage..dense_record.eligible` after a capped/partial `dense::fill`.
/// Returns `Ok(None)` when `dense_record` is already complete or has 0 anchors.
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
  let eligible = coverage_order(kg, rule);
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

  // Step 1: Collect token counts over the eligible population (parallel per node, fixed
  // reduction order for bit-determinism).
  let per_node_tokens: Vec<Vec<String>> = eligible
    .order
    .par_iter()
    .map(|&id| definition_tokens(kg, id, sketch))
    .collect();
  let mut token_counts: HashMap<String, u64> = HashMap::new();
  let mut total_events = 0u64;
  for toks in &per_node_tokens {
    total_events += toks.len() as u64;
    for tok in toks {
      *token_counts.entry(tok.clone()).or_insert(0) += 1;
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

  // Step 2: Batch-encode the distinct vocabulary tokens once on the doc-side GEMM rung.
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

  // Step 3: Pool uSIF-weighted distilled priors for all `eligible` rows (parallel).
  let mut priors = vec![0.0f32; total * dim];
  priors
    .par_chunks_exact_mut(dim)
    .zip(per_node_tokens.par_iter())
    .for_each(|(out, toks)| {
      let mut acc = vec![0.0f64; dim];
      let mut used = 0usize;
      for tok in toks {
        if let Some(&(idx, weight)) = vocab_map.get(tok.as_str()) {
          let vec = &token_vecs[idx * dim..(idx + 1) * dim];
          for (slot, &val) in acc.iter_mut().zip(vec) {
            *slot += weight * val as f64;
          }
          used += 1;
        }
      }
      if used > 0 {
        let norm2: f64 = acc.iter().map(|v| v * v).sum();
        if norm2 > 0.0 && norm2.is_finite() {
          let inv = 1.0 / norm2.sqrt();
          for (slot, &val) in out.iter_mut().zip(&acc) {
            *slot = (val * inv) as f32;
          }
        }
      }
    });
  drop(per_node_tokens);
  drop(token_vecs);

  // Step 4: Fit diagonal calibration over covered anchors `0..covered`, apply to uncovered
  // rows `covered..total`, and install exact true anchors in `0..covered`.
  let (slope, bias) = fit_diagonal_calibration(&priors[..covered * dim], &true_anchor_rows, covered, dim);
  priors[covered * dim..]
    .par_chunks_exact_mut(dim)
    .for_each(|row| apply_calibration(row, &slope, &bias));
  priors[..covered * dim].copy_from_slice(&true_anchor_rows);
  drop(true_anchor_rows);

  // Step 5: Clamped-anchor Chebyshev graph propagation over the eligible subgraph.
  let func_edges = crate::build_retro_edges(kg, &eligible.order, &priors, dim)?;
  let retro_edges = RetroEdges {
    offsets: func_edges.offsets,
    targets: func_edges.targets,
    weights: func_edges.weights,
  };
  let mut clamped = vec![false; total];
  clamped[..covered].fill(true);

  let region_bytes = total
    .checked_mul(dim)
    .and_then(|c| c.checked_mul(4))
    .ok_or_else(|| "distill: matrix size overflow".to_string())?;
  let (mut propagated, sweeps) = if region_bytes.saturating_mul(3) > SCRATCH_THRESHOLD_BYTES {
    let scratch_dir = dir.join("distill.scratch");
    let _ = fs::remove_dir_all(&scratch_dir);
    fs::create_dir_all(&scratch_dir)
      .map_err(|e| format!("distill: creating scratch dir: {e}"))?;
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
    x_map.as_mut_bytes().copy_from_slice(bytemuck::cast_slice(&priors));
    let report = {
      let x: &mut [f32] = bytemuck::try_cast_slice_mut(x_map.as_mut_bytes())
        .map_err(|e| format!("distill: align x: {e}"))?;
      let next: &mut [f32] = bytemuck::try_cast_slice_mut(next_map.as_mut_bytes())
        .map_err(|e| format!("distill: align next: {e}"))?;
      retrofit_clamped_into(&priors, &clamped, 1.0, x, next, dim, &retro_edges)?
    };
    let uncovered_bytes = &x_map.as_bytes()[covered * dim * 4..];
    let uncovered: Vec<f32> = bytemuck::pod_collect_to_vec(uncovered_bytes);
    drop(x_map);
    drop(next_map);
    let _ = fs::remove_dir_all(&scratch_dir);
    (uncovered, report.sweeps)
  } else {
    let mut x = priors.clone();
    let mut next = vec![0.0f32; priors.len()];
    let report = retrofit_clamped_into(&priors, &clamped, 1.0, &mut x, &mut next, dim, &retro_edges)?;
    (x[covered * dim..].to_vec(), report.sweeps)
  };
  drop(priors);

  // Re-normalize every uncovered propagated row to unit L2 norm.
  propagated.par_chunks_exact_mut(dim).for_each(|row| {
    let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if norm2 > 0.0 && norm2.is_finite() {
      let inv = 1.0 / norm2.sqrt();
      for v in row.iter_mut() {
        *v = (*v as f64 * inv) as f32;
      }
    }
  });

  // Step 6: Persist uncovered rows only (`covered..total`).
  let uncovered_ids = &eligible.order[covered..];
  let bytes = write_sidecar(dir, stamp, covered, dim, uncovered_ids, &propagated)?;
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
    let computed = xxhash_rust::xxh3::xxh3_128(&bytes[..l.checksum]);
    if stored != computed {
      return None;
    }
    Some(DistillSidecar {
      store,
      n,
      dim,
      layout: l,
    })
  }

  fn sections(&self) -> Option<Sections<'_>> {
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
    let halves = bytemuck::try_cast_slice::<u8, u16>(
      &bytes[self.layout.halves..self.layout.halves + n * dim * 2],
    )
    .ok()?;
    Some((ids, scales, codes, halves))
  }

  /// Scan distilled rows with exact int8 scan + f16 rescore (identical contract to
  /// `DenseSidecar::search_scored`).
  pub(crate) fn search_scored(
    &self,
    query: &[f32],
    pool: usize,
    admit: &(dyn Fn(u64) -> bool + Sync),
  ) -> Vec<(u64, f32)> {
    if query.len() != self.dim || pool == 0 || self.n == 0 {
      return Vec::new();
    }
    let Some((ids, scales, codes, halves)) = self.sections() else {
      return Vec::new();
    };
    let mut q_codes = vec![0i8; self.dim];
    let q_scale = quantize_row(query, &mut q_codes);
    let take = pool.saturating_mul(RESCORE_OVERSAMPLE);
    let candidates = scan_i8(codes, scales, self.dim, &q_codes, q_scale, take, |row| {
      admit(ids[row])
    });
    rescore_f16(halves, self.dim, query, &candidates)
      .into_iter()
      .map(|(row, cosine)| (ids[row], cosine))
      .collect()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn diagonal_calibration_aligns_distilled_prior_to_anchor_cone() {
    let dim = 8;
    let count = 100;
    let mut priors = vec![0.0f32; count * dim];
    let mut anchors = vec![0.0f32; count * dim];
    let true_shift = [0.35f64, -0.25, 0.2, -0.15, 0.1, -0.05, 0.3, -0.1];
    let mut state = 0xCAFE_BABEu64;
    let mut next = || -> f64 {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      ((state % 1000) as f64 / 500.0) - 1.0
    };
    for r in 0..count {
      let mut u = vec![0.0f64; dim];
      let mut d = vec![0.0f64; dim];
      for c in 0..dim {
        u[c] = next();
        d[c] = 1.2 * u[c] + true_shift[c];
      }
      let un = u.iter().map(|v| v * v).sum::<f64>().sqrt();
      let dn = d.iter().map(|v| v * v).sum::<f64>().sqrt();
      for c in 0..dim {
        priors[r * dim + c] = (u[c] / un) as f32;
        anchors[r * dim + c] = (d[c] / dn) as f32;
      }
    }
    let (slope, bias) = fit_diagonal_calibration(&priors, &anchors, count, dim);
    let mut raw_cos = 0.0f64;
    let mut cal_cos = 0.0f64;
    for r in 0..count {
      let u = &priors[r * dim..(r + 1) * dim];
      let d = &anchors[r * dim..(r + 1) * dim];
      raw_cos += u.iter().zip(d).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
      let mut cal = u.to_vec();
      apply_calibration(&mut cal, &slope, &bias);
      cal_cos += cal.iter().zip(d).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
    }
    let mean_raw = raw_cos / count as f64;
    let mean_cal = cal_cos / count as f64;
    assert!(
      mean_cal > mean_raw + 0.03 && mean_cal > 0.99,
      "calibrated mean cosine ({mean_cal:.4}) should exceed raw ({mean_raw:.4}) and align >0.99"
    );
  }

  #[test]
  fn distill_sidecar_round_trip_search_and_corruption_refusal() {
    let dir = std::env::temp_dir().join(format!("vorpal-distill-rt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dim = 16;
    let ids = vec![10u64, 20, 30];
    let mut rows = vec![0.0f32; 3 * dim];
    rows[0] = 1.0; // id 10 → e0
    rows[dim + 1] = 1.0; // id 20 → e1
    rows[2 * dim + 2] = 1.0; // id 30 → e2

    write_sidecar(&dir, 77, 5, dim, &ids, &rows).unwrap();
    let sidecar = DistillSidecar::load(&dir, 77, 5, dim).expect("fresh distill loads");
    let mut q = vec![0.0f32; dim];
    q[1] = 1.0;
    let hits = sidecar.search_scored(&q, 2, &|_| true);
    assert_eq!(hits[0].0, 20);
    assert!((hits[0].1 - 1.0).abs() < 1e-3);

    // Mismatched stamp or base_coverage refused.
    assert!(DistillSidecar::load(&dir, 78, 5, dim).is_none());
    assert!(DistillSidecar::load(&dir, 77, 6, dim).is_none());

    // Tampered payload refused by checksum.
    let path = dir.join(DISTILL_FILE);
    let mut bytes = fs::read(&path).unwrap();
    bytes[HEADER_BYTES] ^= 0xFF;
    fs::write(&path, &bytes).unwrap();
    assert!(DistillSidecar::load(&dir, 77, 5, dim).is_none());

    let _ = fs::remove_dir_all(&dir);
  }
}
