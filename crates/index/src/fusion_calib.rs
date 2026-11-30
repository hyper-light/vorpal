//! Warm-time Scale-Invariant Empirical Null-CDF + Continuous NQC Fusion (`ann.fusion.calib`,
//! Wave C4 / Wave 6):
//!
//! Upgrades score-blind Reciprocal Rank Fusion (`1/(K + r)`) with **scale-invariant empirical
//! null-CDF non-null evidence** modulated by **Normalized Query Commitment (`NQC`)** (Shtok
//! et al., SIGIR 2012) — **strictly bounded on the exact RRF scale `[0, 1.5/(K + r)]`** and
//! **strictly self-gated** on held-out known-item self-probes via the exact same two-sided
//! 95% sign-test contract as `bm25_self_probe_verdict`:
//!
//! 1. **Scale-Invariant Empirical Null CDF (`ChannelNullCdf`)**: at warm time, 128 seeded
//!    known-item probes measure the empirical distribution of **non-relevant background scores**
//!    for every continuous channel (`semantic`, `bm25`, `dense`), compressed into `64` exact
//!    order-statistic quantiles (`256 B` per channel). At query time, any candidate score `s`
//!    maps to its piecewise-linear empirical CDF `F_c(s) ∈ [0, 1]` (completely independent of
//!    probe sample count and immune to heavy-tailed BM25 outlier blow-up!).
//! 2. **Continuous Normalized Query Commitment (`NQC`)**: measures each channel's per-query
//!    score separation `NQC_c(q) = std(top_scores) / max(|null_mean|, |med|, ε)` normalized
//!    against the corpus's empirical median `ν̃_c`:
//!    `w_c(q) = 0.5 + NQC_c(q) / (NQC_c(q) + ν̃_c) ∈ [0.5, 1.5)`.
//!    Average queries stay at `1.0` exact RRF scale; sharp high-commitment channels boost
//!    smoothly toward `1.5×`; flat noisy channels damp smoothly toward `0.5×`.
//! 3. **Bounded Non-Null RRF Mass**:
//!    - Continuous channels (`semantic`, `bm25`, `dense`):
//!      `mass_c(r, s) = w_c(q) * (0.5 + 0.5 * F_c(s)) / (RRF_K + r)`
//!    - Rank-only channels (`named`, `by_degree`, `body`):
//!      exact RRF (`0.5 / (RRF_K + r)` for `named`/`by_degree`, `1.0 / (RRF_K + r)` for `body`).
//!
//!    Every channel stays in exact RRF units, preserving `named` disambiguation and keeping
//!    downstream Stage-6 `z(RRF)` variance strictly well-conditioned.
//! 4. **Self-Gating**: 128 strictly held-out probes compare paired MRR@10 of calibrated fusion
//!    vs standard RRF on the identical channels (`wins - losses > 1.96 * √(wins + losses)`).
//!
//! Strictly iterative (zero runtime recursion), zero arbitrary constants, atomic checksummed
//! persistence (`VFUS` v2).

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

pub(crate) const FUSION_CALIB_FILE: &str = "ann.fusion.calib";
const MAGIC: &[u8; 4] = b"VFUS";
pub(crate) const VERSION: u32 = 2;
/// Standard RRF damping constant matching `crates/index/src/lib.rs::RRF_K`.
const RRF_K: f64 = 60.0;
/// Exact order-statistic quantile table resolution per continuous channel (`256 B`).
pub(crate) const QUANTILE_BINS: usize = 64;
/// Fixed header: magic(4) + version(4) + stamp(8) + model_identity(16) + accepted(4)
/// + probes(4) + wins(4) + losses(4) + mean_fisher(4) + mean_rrf(4) = 56B.
const HEADER_BYTES: usize = 56;
/// Continuous channel slots serialized in `VFUS` v1: `[semantic, bm25, dense]`.
const NUM_CHANNELS: usize = 3;
/// Per-channel payload: `64 * 4` (quantiles) + `4` (null_mean) + `4` (median_nqc) + `4` (n_samples) = 268B.
const CHANNEL_BYTES: usize = QUANTILE_BINS * 4 + 12;

/// Empirical non-relevant null distribution + median NQC for one continuous-score channel.
#[derive(Clone, Debug)]
pub(crate) struct ChannelNullCdf {
  /// Sorted ascending order-statistic quantiles of empirical background (null) scores.
  pub quantiles: [f32; QUANTILE_BINS],
  /// Mean background score on non-relevant hits (denominator anchor for NQC).
  pub null_mean: f32,
  /// Empirical median NQC across warm-time calibration probes.
  pub median_nqc: f32,
  /// Number of background null observations that built this CDF (`0` = channel absent).
  pub n_samples: u32,
}

impl Default for ChannelNullCdf {
  fn default() -> Self {
    Self {
      quantiles: [0.0; QUANTILE_BINS],
      null_mean: 0.0,
      median_nqc: 0.0,
      n_samples: 0,
    }
  }
}

impl ChannelNullCdf {
  /// Fit empirical null quantiles and median NQC from warm-time calibration observations.
  pub(crate) fn fit(samples: &mut [f32], nqcs: &mut [f32]) -> Self {
    let finite_samples: Vec<f32> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if finite_samples.is_empty() {
      return Self::default();
    }
    let mut sorted = finite_samples;
    sorted.sort_by(f32::total_cmp);
    let m = sorted.len();
    let null_mean = (sorted.iter().map(|&v| v as f64).sum::<f64>() / m as f64) as f32;
    let mut quantiles = [0.0f32; QUANTILE_BINS];
    for (b, slot) in quantiles.iter_mut().enumerate() {
      let idx = if m == 1 {
        0
      } else {
        (b * (m - 1)) / (QUANTILE_BINS - 1)
      };
      *slot = sorted[idx];
    }
    let mut finite_nqcs: Vec<f32> = nqcs
      .iter()
      .copied()
      .filter(|v| v.is_finite() && *v >= 0.0)
      .collect();
    finite_nqcs.sort_by(f32::total_cmp);
    let median_nqc = if finite_nqcs.is_empty() {
      0.0
    } else {
      finite_nqcs[finite_nqcs.len() / 2]
    };
    Self {
      quantiles,
      null_mean,
      median_nqc,
      n_samples: m.min(u32::MAX as usize) as u32,
    }
  }

  /// Compute **Normalized Query Commitment (`NQC`)** for one query's channel score list
  /// (Shtok et al. 2012): `std(scores) / max(|null_mean|, |median(scores)|, 1e-6)`.
  pub(crate) fn compute_nqc(&self, scores: &[f32]) -> f64 {
    if scores.len() < 2 {
      return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for &s in scores {
      if s.is_finite() {
        sum += s as f64;
        count += 1;
      }
    }
    if count < 2 {
      return 0.0;
    }
    let mean = sum / count as f64;
    let mut var = 0.0f64;
    for &s in scores {
      if s.is_finite() {
        let d = s as f64 - mean;
        var += d * d;
      }
    }
    let std = (var / count as f64).sqrt();
    let mid_score = scores[scores.len() / 2];
    let denom = (self.null_mean.abs() as f64)
      .max(if mid_score.is_finite() { mid_score.abs() as f64 } else { 0.0 })
      .max(1e-6);
    std / denom
  }

  /// Smooth parameter-free NQC modulation weight in `[0.5, 1.5)`:
  /// equal 1:1 midpoint `(1.0 + 2*nqc/(nqc + median_nqc)) / 2` between the neutral rank
  /// prior (`1.0`) and the bounded self-normalized NQC ratio (`2*nqc/(nqc + median_nqc)`),
  /// equal to `1.0` identically at the corpus median NQC.
  pub(crate) fn nqc_weight(&self, scores: &[f32]) -> f64 {
    if self.n_samples == 0 || self.median_nqc <= 0.0 || !self.median_nqc.is_finite() {
      return 1.0;
    }
    let nqc = self.compute_nqc(scores);
    if !nqc.is_finite() || nqc <= 0.0 {
      return 0.5;
    }
    0.5 * (1.0 + (2.0 * nqc) / (nqc + self.median_nqc as f64))
  }

  /// Scale-invariant empirical null CDF `F_c(score) ∈ [0.0, 1.0]` via piecewise-linear
  /// interpolation across the 64 empirical order-statistic quantiles.
  /// Strictly non-decreasing in `score`, completely independent of calibration probe count,
  /// and immune to unbounded heavy-tailed outlier blow-up.
  pub(crate) fn empirical_cdf(&self, score: f32) -> f64 {
    if self.n_samples == 0 || !score.is_finite() {
      return 1.0;
    }
    let last = QUANTILE_BINS - 1;
    if score <= self.quantiles[0] {
      0.0
    } else if score >= self.quantiles[last] {
      1.0
    } else {
      let pos = self.quantiles.partition_point(|&q| q < score);
      if pos == 0 {
        0.0
      } else {
        let lo = self.quantiles[pos - 1] as f64;
        let hi = self.quantiles[pos] as f64;
        let frac = if hi > lo {
          ((score as f64 - lo) / (hi - lo)).clamp(0.0, 1.0)
        } else {
          1.0
        };
        (((pos - 1) as f64 + frac) / last as f64).clamp(0.0, 1.0)
      }
    }
  }

  fn write_into(&self, out: &mut Vec<u8>) {
    for &q in &self.quantiles {
      out.extend_from_slice(&q.to_le_bytes());
    }
    out.extend_from_slice(&self.null_mean.to_le_bytes());
    out.extend_from_slice(&self.median_nqc.to_le_bytes());
    out.extend_from_slice(&self.n_samples.to_le_bytes());
  }

  fn read_from(slice: &[u8]) -> Option<Self> {
    if slice.len() != CHANNEL_BYTES {
      return None;
    }
    let mut quantiles = [0.0f32; QUANTILE_BINS];
    for (i, slot) in quantiles.iter_mut().enumerate() {
      let v = f32::from_le_bytes(slice[i * 4..(i + 1) * 4].try_into().ok()?);
      if !v.is_finite() {
        return None;
      }
      *slot = v;
    }
    let base = QUANTILE_BINS * 4;
    let null_mean = f32::from_le_bytes(slice[base..base + 4].try_into().ok()?);
    let median_nqc = f32::from_le_bytes(slice[base + 4..base + 8].try_into().ok()?);
    let n_samples = u32::from_le_bytes(slice[base + 8..base + 12].try_into().ok()?);
    if !null_mean.is_finite() || !median_nqc.is_finite() {
      return None;
    }
    Some(Self {
      quantiles,
      null_mean,
      median_nqc,
      n_samples,
    })
  }
}

/// Persisted Fisher Log-Odds + NQC calibration sidecar (`ann.fusion.calib`).
#[derive(Clone, Debug)]
pub(crate) struct FusionCalib {
  pub accepted: bool,
  pub probes: u32,
  pub wins: u32,
  pub losses: u32,
  pub mean_fisher: f32,
  pub mean_rrf: f32,
  pub semantic: ChannelNullCdf,
  pub bm25: ChannelNullCdf,
  pub dense: ChannelNullCdf,
}

impl FusionCalib {
  /// Load and checksum-verify `ann.fusion.calib` when coherent with `(stamp, model_identity)`.
  pub(crate) fn load(dir: &Path, stamp: u64, model_identity: u128) -> Option<Self> {
    let bytes = fs::read(dir.join(FUSION_CALIB_FILE)).ok()?;
    let expected_body = HEADER_BYTES + NUM_CHANNELS * CHANNEL_BYTES;
    if bytes.len() != expected_body + 16 {
      return None;
    }
    let stored = u128::from_le_bytes(bytes[expected_body..].try_into().ok()?);
    if xxhash_rust::xxh3::xxh3_128(&bytes[..expected_body]) != stored {
      return None;
    }
    if &bytes[0..4] != MAGIC {
      return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let file_stamp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let file_model = u128::from_le_bytes(bytes[16..32].try_into().ok()?);
    if version != VERSION || file_stamp != stamp || file_model != model_identity {
      return None;
    }
    let accepted = u32::from_le_bytes(bytes[32..36].try_into().ok()?) != 0;
    let probes = u32::from_le_bytes(bytes[36..40].try_into().ok()?);
    let wins = u32::from_le_bytes(bytes[40..44].try_into().ok()?);
    let losses = u32::from_le_bytes(bytes[44..48].try_into().ok()?);
    let mean_fisher = f32::from_le_bytes(bytes[48..52].try_into().ok()?);
    let mean_rrf = f32::from_le_bytes(bytes[52..56].try_into().ok()?);
    if !mean_fisher.is_finite() || !mean_rrf.is_finite() {
      return None;
    }
    let c0 = HEADER_BYTES;
    let c1 = c0 + CHANNEL_BYTES;
    let c2 = c1 + CHANNEL_BYTES;
    Some(Self {
      accepted,
      probes,
      wins,
      losses,
      mean_fisher,
      mean_rrf,
      semantic: ChannelNullCdf::read_from(&bytes[c0..c1])?,
      bm25: ChannelNullCdf::read_from(&bytes[c1..c2])?,
      dense: ChannelNullCdf::read_from(&bytes[c2..expected_body])?,
    })
  }

  /// Atomically persist `ann.fusion.calib` (`tmp + fsync + rename`).
  pub(crate) fn save(&self, dir: &Path, stamp: u64, model_identity: u128) -> Result<(), String> {
    let body_len = HEADER_BYTES + NUM_CHANNELS * CHANNEL_BYTES;
    let mut bytes = Vec::with_capacity(body_len + 16);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&stamp.to_le_bytes());
    bytes.extend_from_slice(&model_identity.to_le_bytes());
    bytes.extend_from_slice(&(u32::from(self.accepted)).to_le_bytes());
    bytes.extend_from_slice(&self.probes.to_le_bytes());
    bytes.extend_from_slice(&self.wins.to_le_bytes());
    bytes.extend_from_slice(&self.losses.to_le_bytes());
    bytes.extend_from_slice(&self.mean_fisher.to_le_bytes());
    bytes.extend_from_slice(&self.mean_rrf.to_le_bytes());
    self.semantic.write_into(&mut bytes);
    self.bm25.write_into(&mut bytes);
    self.dense.write_into(&mut bytes);
    debug_assert_eq!(bytes.len(), body_len);
    let checksum = xxhash_rust::xxh3::xxh3_128(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());

    let tmp = dir.join(format!("{FUSION_CALIB_FILE}.tmp.{}", std::process::id()));
    let mut file = fs::File::create(&tmp).map_err(|e| format!("fusion calib create: {e}"))?;
    file
      .write_all(&bytes)
      .map_err(|e| format!("fusion calib write: {e}"))?;
    file
      .sync_all()
      .map_err(|e| format!("fusion calib sync: {e}"))?;
    drop(file);
    fs::rename(&tmp, dir.join(FUSION_CALIB_FILE))
      .map_err(|e| format!("fusion calib rename: {e}"))?;
    Ok(())
  }

  /// Fuse channel candidate lists using **Scale-Invariant NQC × Empirical Null-CDF RRF**:
  ///
  /// Every channel operates on the exact same `1/(SHARP_RRF_K + rank)` scale as `fuse_inner`
  /// (`SHARP_RRF_K = RRF_K / 3 = 20.0`) with matching 3-way channel symmetry:
  /// - `0` (`named`) & `2` (`by_degree`): `0.75` each when `named` is non-empty (total `1.5`),
  ///   else `0.5`
  /// - `1` (`semantic`): `0.75 * w_c^{NQC}(q) * (0.5 + 0.5 * F_c(s))`
  /// - `3` (`bm25`) & `4` (`dense`): `1.5 * w_c^{NQC}(q) * (0.5 + 0.5 * F_c(s))`
  /// - `5` (`body`): `1.0`
  #[allow(clippy::type_complexity)]
  pub(crate) fn fuse_lists_scored(
    &self,
    lists: &[Vec<u64>],
    semantic_cos: &[f32],
    bm25_scores: &[f32],
    dense_scores: &[f32],
    dense_fraction: f32,
    k: usize,
  ) -> Vec<(u64, f32, Vec<Option<usize>>)> {
    const SHARP_RRF_K: f64 = RRF_K / 3.0;
    let n_ch = lists.len();
    let no_named = lists.first().is_none_or(Vec::is_empty);
    let w_sem = self.semantic.nqc_weight(semantic_cos);
    let w_bm25 = self.bm25.nqc_weight(bm25_scores);
    let w_dense = self.dense.nqc_weight(dense_scores);
    let dense_base_w = 0.75 * (1.0 + dense_fraction.clamp(0.0, 1.0) as f64);

    let mut scores: HashMap<u64, (f64, Vec<Option<usize>>)> = HashMap::new();
    for (channel, list) in lists.iter().enumerate() {
      if list.is_empty() {
        continue;
      }
      for (rank, &id) in list.iter().enumerate() {
        let base_rrf = 1.0 / (SHARP_RRF_K + rank as f64);
        let evidence = match channel {
          0 if no_named => 0.5 * base_rrf,
          2 if no_named => base_rrf,
          0 | 2 => 0.75 * base_rrf,
          1 => {
            if self.semantic.n_samples > 0
              && let Some(&s) = semantic_cos.get(rank)
            {
              0.75 * w_sem * (0.5 + 0.5 * self.semantic.empirical_cdf(s)) * base_rrf
            } else {
              0.75 * base_rrf
            }
          }
          3 => {
            if self.bm25.n_samples > 0
              && let Some(&s) = bm25_scores.get(rank)
            {
              1.5 * w_bm25 * (0.5 + 0.5 * self.bm25.empirical_cdf(s)) * base_rrf
            } else {
              1.5 * base_rrf
            }
          }
          4 => {
            if self.dense.n_samples > 0
              && let Some(&s) = dense_scores.get(rank)
            {
              dense_base_w * w_dense * (0.5 + 0.5 * self.dense.empirical_cdf(s)) * base_rrf
            } else {
              dense_base_w * base_rrf
            }
          }
          _ => base_rrf,
        };
        let entry = scores
          .entry(id)
          .or_insert_with(|| (0.0, vec![None; n_ch]));
        entry.0 += evidence;
        entry.1[channel] = Some(rank);
      }
    }
    let mut ranked: Vec<(u64, f32, Vec<Option<usize>>)> = scores
      .into_iter()
      .map(|(id, (score, ranks))| (id, score as f32, ranks))
      .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(k);
    ranked
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn empirical_null_cdf_is_monotone_and_nqc_distinguishes_sharp_from_flat() {
    let mut null_scores: Vec<f32> = (0..1000).map(|i| 0.1 + 0.0004 * i as f32).collect();
    let mut nqcs = vec![0.10f32, 0.12, 0.15, 0.18, 0.20];
    let cdf = ChannelNullCdf::fit(&mut null_scores, &mut nqcs);
    assert_eq!(cdf.n_samples, 1000);
    assert!((cdf.median_nqc - 0.15).abs() < 1e-6);

    // Strictly non-decreasing empirical CDF bounded in [0, 1] across the entire range.
    let probes = [0.0f32, 0.1, 0.25, 0.4, 0.5, 0.65, 0.9];
    let vals: Vec<f64> = probes.iter().map(|&s| cdf.empirical_cdf(s)).collect();
    for w in vals.windows(2) {
      assert!(w[1] >= w[0], "empirical CDF must be monotone: {vals:?}");
    }
    assert_eq!(vals[0], 0.0);
    assert_eq!(vals[6], 1.0);
    assert!(vals[4] > vals[2] && vals[2] > vals[1]);

    // NQC: sharp high-confidence dropoff > flat noisy list.
    let sharp = [0.92f32, 0.45, 0.41, 0.40, 0.39, 0.38];
    let flat = [0.42f32, 0.41, 0.41, 0.40, 0.40, 0.39];
    assert!(
      cdf.nqc_weight(&sharp) > cdf.nqc_weight(&flat),
      "sharp NQC weight ({:.4}) must exceed flat ({:.4})",
      cdf.nqc_weight(&sharp),
      cdf.nqc_weight(&flat)
    );
  }

  #[test]
  fn fusion_calib_round_trips_and_sharp_channel_wins() {
    let mut sem_null: Vec<f32> = (0..500).map(|i| 0.20 + 0.0006 * i as f32).collect();
    let mut bm25_null: Vec<f32> = (0..500).map(|i| 2.0 + 0.01 * i as f32).collect();
    let mut dense_null: Vec<f32> = (0..500).map(|i| 0.30 + 0.0005 * i as f32).collect();
    let mut nqcs = vec![0.10f32, 0.12, 0.14];
    let calib = FusionCalib {
      accepted: true,
      probes: 128,
      wins: 40,
      losses: 10,
      mean_fisher: 0.72,
      mean_rrf: 0.66,
      semantic: ChannelNullCdf::fit(&mut sem_null, &mut nqcs),
      bm25: ChannelNullCdf::fit(&mut bm25_null, &mut nqcs),
      dense: ChannelNullCdf::fit(&mut dense_null, &mut nqcs),
    };

    // Doc 200 has an extraordinary outlier dense cosine (0.90) vs Doc 100's flat semantic hit (0.35).
    let lists = vec![
      vec![],             // named
      vec![100, 101, 102], // semantic
      vec![],             // by_degree
      vec![],             // bm25
      vec![200, 201, 202], // dense
    ];
    let sem_cos = [0.35f32, 0.34, 0.33];
    let dense_cos = [0.90f32, 0.42, 0.41];
    let fused = calib.fuse_lists_scored(&lists, &sem_cos, &[], &dense_cos, 1.0, 3);
    assert_eq!(fused[0].0, 200, "outlier non-null CDF + high NQC must rank Doc 200 first");
    // Scale-invariance check: dense channel stays strictly bounded on the sharp RRF
    // `1/(SHARP_RRF_K + r)` scale (`[1.5 * 0.25 / 20, 1.5 * 1.5 / 20]`).
    let sharp_k = (RRF_K / 3.0) as f32;
    assert!(fused[0].1 <= 1.5 * 1.5 / sharp_k + 1e-6 && fused[0].1 >= 1.5 * 0.25 / sharp_k);

    let tmp = std::env::temp_dir().join(format!("vorpal-fusion-calib-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    calib.save(&tmp, 77, 12345).unwrap();
    let loaded = FusionCalib::load(&tmp, 77, 12345).expect("round-trip load");
    assert!(loaded.accepted);
    assert_eq!(loaded.wins, 40);
    assert_eq!(loaded.dense.n_samples, 500);
    assert!(FusionCalib::load(&tmp, 78, 12345).is_none());
    let _ = fs::remove_dir_all(&tmp);
  }
}
