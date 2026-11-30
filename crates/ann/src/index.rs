//! The adaptive index: tier chosen per corpus size (ConfigForN), exact rerank everywhere.

use std::fs;
use std::io;
use std::path::Path;

use vorpal_mem::PodColumn;

use crate::ivf::{IvfI8, MAGIC_V9};
use crate::qmatrix::{QuantMatrix, QuantMatrixQ4, QuantMatrixRBQ2, QuantSpace, StarlingStore};
use crate::quant::SignQuantizer;
use crate::vamana::{
  Adjacency, BeamParams, BuildParams, Vamana, VisitSet, VisitSetPool, greedy_search,
  greedy_search_converged, greedy_search_filtered,
};
use crate::{l2_sq, normalize};

/// Which search tier a corpus of `n` vectors gets (§8.1's ConfigForN philosophy: data-derived,
/// near-zero baseline, one code path at every scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnnConfig {
  /// Small corpus: a full exact scan is the fastest correct algorithm — zero build cost.
  FlatExact,
  /// Medium: 1-bit Hamming pre-filter over all codes, exact rerank of the candidate pool.
  FlatQuantized,
  /// Large: Vamana beam search over per-row i8 codes, exact rerank of the visited pool.
  Vamana,
  /// Large dense neural: Vamana beam search over 4-bit RaBitQ-rotated packed codes +
  /// BFS/community-ordered node layout (2× smaller footprint, higher page locality).
  VamanaQ4,
  /// Large dense neural (Wave C2): Co-Located **Starling** 2-bit RaBitQ+ node records in
  /// BFS + Louvain community order (192 B codes at dim=768, single-page node expansion,
  /// oracle-verified adaptive patience early beam termination).
  VamanaRBQ2,
  /// Large streaming 2-level hierarchical IVF over contiguous per-row i8 posting lists
  /// (`ANN9`, bounded-memory 3-pass build, build-calibrated `default_nprobe`).
  IvfI8,
}

impl AnnConfig {
  /// Exact scan up to 64k vectors (a few-ms full scan IS the fastest correct algorithm there),
  /// Vamana beyond — its traversal uses full-precision distances, so it is safe for both dense
  /// and sparse embeddings. `FlatQuantized` is never auto-selected: 1-bit Hamming codes are only
  /// discriminative for *dense* embeddings (sparse hashing-trick vectors agree on every zero
  /// dimension), so the quantized tier is opt-in for dense neural embedders.
  pub fn for_n(n: usize) -> Self {
    if n <= 65_536 {
      AnnConfig::FlatExact
    } else {
      AnnConfig::Vamana
    }
  }
}

pub(crate) const VAMANA_R: usize = 32;
pub(crate) const VAMANA_ALPHA: f32 = 1.2;
pub(crate) const BUILD_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

pub(crate) const VAMANA_L_BUILD: usize = 48;

// ---- Measured build calibration (SUBSECOND.md Phase 2a, measurement-only) ------------------
// Every Vamana build measures its own graph against an exact seeded oracle and stamps the
// result into provenance (`ann.calibration.json`). The measurement is a few dozen
// milliseconds; it does NOT drive an escalation ladder — that was tried on the kernel corpus
// (2026-08-29) and the data killed it: pool-recall@10 at the production contract is ~0.92
// even at the historical l_build=48 (rungs 24/32 lower still), so no absolute floor under
// 0.92 is reachable and the ladder just built the graph 2-3 times for the same final rung.
// The search-side beam (per-query, cheap) is the recall lever; build fidelity stays fixed
// until a cheaper predictor (prefix-build measurement) exists. The measurement remains: an
// index that KNOWS its own pool recall is the foundation for any future adaptive policy,
// and a per-corpus honesty stamp today.
//
/// Seeded probe count (distinct rows whose own vectors serve as queries).
pub(crate) const CALIBRATION_PROBES: usize = 32;
/// Oracle depth — matches the default user k.
pub(crate) const CALIBRATION_K: usize = 10;
/// The beam the *production* search runs for k = 10 with no filter: the rerank pool is
/// (k·4).max(50) = 50, the tier fetch is pool·2 = 100, and the search beam is
/// (take · default beam multiplier 2).clamp(64, n) = 200. Calibration measures at that
/// contract with the DEFAULT multiplier regardless of the VORPAL_ANN_BEAM override, so the
/// chosen rung never depends on the environment.
pub(crate) const CALIBRATION_SEARCH_L: usize = 200;
/// "ANN6" — v6 (`i8` Vamana + hubness + suffix_norm); retained for backwards compatibility
/// with existing Tier-1 `ann.bin` files.
const MAGIC: u32 = 0x414E_4E36;
/// "ANN7" — v7 (`VamanaQ4`: 4-bit RaBitQ-rotated packed codes + BFS/community-ordered layout).
const MAGIC_V7: u32 = 0x414E_4E37;
/// "ANN8" — v8 (`VamanaRBQ2`: Co-Located Starling 2-bit RaBitQ+ node records in
/// BFS + Louvain community order + oracle-verified patience early beam termination).
const MAGIC_V8: u32 = 0x414E_4E38;
/// Header flag bit 0 (`ANN8`): adaptive patience early beam termination passed exact
/// oracle recall verification (`recall_early >= recall_full`) on this corpus's probes.
const FLAG_EARLY_STOP: u32 = 1 << 0;

/// One calibration measurement: run the production-shaped beam search from the graph's
/// medoid for every probe and report what fraction of the exact oracle pool it visited.
/// Serial over ≤32 probes (milliseconds) — trivially deterministic.
fn pool_recall<M: QuantSpace>(
  quant: &M,
  vamana: &Vamana,
  probes: &[u32],
  oracle: &[Vec<u32>],
) -> f64 {
  let mut visited_set = VisitSet::new(quant.len());
  let adjacency = Adjacency::FlatCap {
    flat: &vamana.flat,
    lens: &vamana.lens,
    cap: vamana.cap,
  };
  let (mut hits, mut want) = (0usize, 0usize);
  for (probe, truth) in probes.iter().zip(oracle) {
    let visited = greedy_search(
      &adjacency,
      vamana.medoid,
      CALIBRATION_SEARCH_L.min(quant.len()),
      &mut visited_set,
      |x| quant.dist_sq(x, *probe),
      |xs| quant.dist_sq_x4(xs, *probe),
      |x| quant.prefetch_row(x),
    );
    let pool: std::collections::HashSet<u32> = visited.iter().map(|&(v, _)| v).collect();
    hits += truth.iter().filter(|t| pool.contains(*t)).count();
    want += truth.len();
  }
  if want == 0 { 1.0 } else { hits as f64 / want as f64 }
}

/// Companion calibration measurement for adaptive patience early beam termination at the
/// exact production `stop_k = l / 2` contract (`l = k * 2`).
fn pool_recall_converged<M: QuantSpace>(
  quant: &M,
  vamana: &Vamana,
  probes: &[u32],
  oracle: &[Vec<u32>],
) -> f64 {
  let mut visited_set = VisitSet::new(quant.len());
  let adjacency = Adjacency::FlatCap {
    flat: &vamana.flat,
    lens: &vamana.lens,
    cap: vamana.cap,
  };
  let l = CALIBRATION_SEARCH_L.min(quant.len());
  let stop_k = (l / 2).max(CALIBRATION_K.min(l));
  let (mut hits, mut want) = (0usize, 0usize);
  for (probe, truth) in probes.iter().zip(oracle) {
    let visited = greedy_search_converged(
      &adjacency,
      BeamParams {
        medoid: vamana.medoid,
        l,
        stop_k: Some(stop_k),
      },
      &mut visited_set,
      |x| quant.dist_sq(x, *probe),
      |xs| quant.dist_sq_x4(xs, *probe),
      |x| quant.prefetch_row(x),
    );
    let pool: std::collections::HashSet<u32> = visited.iter().map(|&(v, _)| v).collect();
    hits += truth.iter().filter(|t| pool.contains(*t)).count();
    want += truth.len();
  }
  if want == 0 { 1.0 } else { hits as f64 / want as f64 }
}

/// Decode a packed little-endian section into a typed vec: a straight `pod_collect` on LE
/// targets, the per-element decoder elsewhere.
fn read_le_slice<T: bytemuck::Pod, const W: usize>(
  section: &[u8],
  decode: fn([u8; W]) -> T,
) -> Vec<T> {
  if cfg!(target_endian = "little") {
    bytemuck::pod_collect_to_vec(section)
  } else {
    section
      .chunks_exact(W)
      .map(|chunk| decode(chunk.try_into().expect("exact chunk")))
      .collect()
  }
}

/// The sealed vector index: full-precision vectors (rerank ground truth) plus the tier's
/// acceleration structure, and the caller's stable id per row.
pub struct AnnIndex {
  /// xxh3 of the node segment this index was built from — generation identity (v5).
  base_stamp: u64,
  pub(crate) dim: usize,
  /// Full-precision rows — flat tiers only (empty for Vamana, whose rows live in `quant`).
  vectors: Vec<f32>,
  pub(crate) ids: PodColumn<u64>,
  config: AnnConfig,
  codes: Vec<u64>,
  code_words: usize,
  /// i8 rows + scale algebra — the `Vamana` tier's vector storage.
  pub(crate) quant: Option<QuantMatrix>,
  /// 4-bit RaBitQ-rotated rows + scale algebra — the `VamanaQ4` tier's vector storage.
  pub(crate) quant_q4: Option<QuantMatrixQ4>,
  /// Co-Located Starling 2-bit RaBitQ+ node records — the `VamanaRBQ2` tier's unified
  /// storage (id + RaBitQ+ factors + 2-bit code + adjacency on one contiguous record).
  pub(crate) starling: Option<StarlingStore>,
  /// Streaming 2-level hierarchical IVF-i8 storage (`ANN9`).
  pub(crate) ivf: Option<IvfI8>,
  /// Whether build-time oracle probes verified `greedy_search_converged` preserves full
  /// recall (`FLAG_EARLY_STOP` in `ANN8` header).
  early_stop_ok: bool,
  /// Pre-prune CSLS local-neighborhood mean cosine `r_T(x)` per Vamana row (`None` on
  /// flat tiers). Mapped zero-copy on load.
  pub(crate) hubness: Option<PodColumn<f32>>,
  /// Vamana adjacency: per-node lists when just built, CSR columns when loaded (mapped).
  pub(crate) graph: AnnGraphStore,
  pub(crate) medoid: u32,
  /// Phase-2a build calibration, when this index was constructed in-process:
  /// `(chosen l_build rung, measured pool recall)`. In-memory provenance only — the
  /// persisted form lives in `ann.model.json`; loaded indexes report `None`.
  calibration: Option<(u32, f32)>,
  /// Lazily verified: `ids` ascend (see [`AnnIndex::ids_ascending`]).
  ids_sorted: std::sync::OnceLock<bool>,
  /// Bounded pool of L1d-resident `VisitSet` tables reused across concurrent searches.
  visit_sets: VisitSetPool,
}

/// The Vamana graph's storage form. Both expose identical rows via [`Adjacency`].
pub(crate) enum AnnGraphStore {
  /// Freshly built: the construction slab (fixed-capacity rows + lengths).
  Flat {
    flat: Vec<u32>,
    lens: Vec<u8>,
    cap: usize,
  },
  Csr {
    offsets: PodColumn<u64>,
    targets: PodColumn<u32>,
  },
}

impl AnnGraphStore {
  pub(crate) fn adjacency(&self) -> Adjacency<'_> {
    match self {
      AnnGraphStore::Flat { flat, lens, cap } => Adjacency::FlatCap {
        flat,
        lens,
        cap: *cap,
      },
      AnnGraphStore::Csr { offsets, targets } => Adjacency::Csr { offsets, targets },
    }
  }

  fn edge_count(&self) -> usize {
    match self {
      AnnGraphStore::Flat { lens, .. } => lens.iter().map(|&l| l as usize).sum(),
      AnnGraphStore::Csr { targets, .. } => targets.len(),
    }
  }
}

/// Beam-width multiplier over the requested pool, read once. `VORPAL_ANN_BEAM` overrides
/// the default of 2 for tuning; the exact rerank re-scores the returned pool, so this trades
/// only approximate-pool breadth, never final precision.
/// Rows one parallel scan task covers. The per-task cost (a heap, a rayon job) amortizes
/// over the rows; the working set (chunk × 256 B of codes) should stay in L2 so the
/// four-row kernel streams from cache. Set from the sweep recorded in
/// docs/wip/BENCHMARKS.md ("scan chunk sweep"); `VORPAL_SCAN_CHUNK` is the measurement
/// knob for re-running it, never a production setting.
pub const SCAN_CHUNK_ROWS: u32 = 2048;

pub(crate) fn scan_chunk_rows() -> u32 {
  use std::sync::OnceLock;
  static CHUNK: OnceLock<u32> = OnceLock::new();
  *CHUNK.get_or_init(|| {
    std::env::var("VORPAL_SCAN_CHUNK")
      .ok()
      .and_then(|v| v.parse::<u32>().ok())
      .filter(|&c| c >= 4)
      .unwrap_or(SCAN_CHUNK_ROWS)
  })
}

/// The beam width the Vamana search uses for `k` results over `n` rows — exposed so a
/// caller can predict a beam's cost from measured per-width samples.
/// Floored at 64 and capped at `n`; below 64 rows the beam covers the whole corpus.
pub fn beam_width(k: usize, n: usize) -> usize {
  let hi = n.max(1);
  k.saturating_mul(ann_beam_mult()).clamp(64.min(hi), hi)
}

fn ann_beam_mult() -> usize {
  use std::sync::OnceLock;
  static M: OnceLock<usize> = OnceLock::new();
  *M.get_or_init(|| {
    std::env::var("VORPAL_ANN_BEAM")
      .ok()
      .and_then(|s| s.parse::<usize>().ok())
      .filter(|&m| m > 0)
      .unwrap_or(2)
  })
}

impl AnnIndex {
  /// Build from `(stable id, vector)` rows; vectors are unit-normalized on the way in. The tier
  /// follows `AnnConfig::for_n` unless overridden (tests exercise every tier at any size).
  /// Generation identity: the stamp of the KG this index embeds (0 for indexes built via
  /// the id/vector constructors outside an index directory, e.g. tests and library use).
  pub fn base_stamp(&self) -> u64 {
    self.base_stamp
  }

  /// Set the generation stamp on a freshly built index (builder-style; the persistence
  /// layer writes it into the v5 header).
  pub fn with_base_stamp(mut self, base_stamp: u64) -> Self {
    self.base_stamp = base_stamp;
    self
  }

  pub fn build(dim: usize, rows: Vec<(u64, Vec<f32>)>, config: Option<AnnConfig>) -> AnnIndex {
    let n = rows.len();
    let mut ids = Vec::with_capacity(n);
    let mut vectors = Vec::with_capacity(n * dim);
    for (id, mut v) in rows {
      v.resize(dim, 0.0);
      normalize(&mut v);
      ids.push(id);
      vectors.extend_from_slice(&v);
    }
    Self::build_flat(dim, ids, vectors, config)
  }

  /// Build from an already-flat row-major matrix of **pre-normalized** vectors — the
  /// bulk-indexing path, which fills the matrix in place in parallel instead of allocating a
  /// heap vector per row first.
  pub fn build_flat(
    dim: usize,
    ids: Vec<u64>,
    vectors: Vec<f32>,
    config: Option<AnnConfig>,
  ) -> AnnIndex {
    let n = ids.len();
    debug_assert_eq!(vectors.len(), n * dim);
    let config = config.unwrap_or_else(|| AnnConfig::for_n(n));

    let quantizer = SignQuantizer::new(dim);
    let (codes, code_words) = if config == AnnConfig::FlatQuantized {
      let mut codes = Vec::with_capacity(n * quantizer.words());
      for i in 0..n {
        codes.extend(quantizer.encode(&vectors[i * dim..(i + 1) * dim]));
      }
      (codes, quantizer.words())
    } else {
      (Vec::new(), 0)
    };

    if config == AnnConfig::Vamana {
      let quant = QuantMatrix::from_rows(n, dim, |i, row: &mut [f32]| {
        row.copy_from_slice(&vectors[i * dim..(i + 1) * dim])
      });
      drop(vectors);
      return Self::build_vamana(dim, ids, quant);
    }
    if config == AnnConfig::VamanaQ4 {
      let quant = QuantMatrixQ4::from_rows(n, dim, |i, row: &mut [f32]| {
        row.copy_from_slice(&vectors[i * dim..(i + 1) * dim])
      });
      drop(vectors);
      return Self::build_vamana_q4(dim, ids, quant, None);
    }
    if config == AnnConfig::VamanaRBQ2 {
      let quant = QuantMatrixRBQ2::from_rows(n, dim, |i, row: &mut [f32]| {
        row.copy_from_slice(&vectors[i * dim..(i + 1) * dim])
      });
      drop(vectors);
      return Self::build_vamana_rbq2(dim, ids, quant, None);
    }
    if config == AnnConfig::IvfI8 {
      let index = Self::build_rows_ivf(dim, ids, false, |i, row: &mut [f32]| {
        row.copy_from_slice(&vectors[i * dim..(i + 1) * dim])
      });
      drop(vectors);
      return index;
    }

    AnnIndex {
      base_stamp: 0,
      dim,
      vectors,
      ids: PodColumn::from_vec(ids),
      config,
      codes,
      code_words,
      quant: None,
      quant_q4: None,
      starling: None,
      ivf: None,
      early_stop_ok: false,
      hubness: None,
      graph: AnnGraphStore::Flat {
        flat: Vec::new(),
        lens: Vec::new(),
        cap: 0,
      },
      medoid: 0,
      calibration: None,
      ids_sorted: std::sync::OnceLock::new(),
      visit_sets: VisitSetPool::new(),
    }
  }

  /// Build a Co-Located **Starling** 2-bit RaBitQ+ Vamana graph (`AnnConfig::VamanaRBQ2`,
  /// Wave C2): builds over exact 2-bit RaBitQ+ codes (192 B/row at dim=768), self-verifies
  /// adaptive patience early beam termination against 32 brute-force oracle probes, reorders
  /// into deterministic **BFS + optional Louvain community** order from `medoid`, and packs
  /// each node's `(id, RaBitQ+ factors, 2-bit code, neighbor ids)` into one contiguous
  /// Starling record for single-page graph expansions.
  pub fn build_rows_rbq2_starling<F: Fn(usize, &mut [f32]) + Sync>(
    dim: usize,
    ids: Vec<u64>,
    communities: Option<&[u32]>,
    fill: F,
  ) -> AnnIndex {
    let n = ids.len();
    let t0 = std::time::Instant::now();
    let quant = QuantMatrixRBQ2::from_rows(n, dim, fill);
    crate::trace(&format!("ann: quantize-rbq2 {} rows: {:?}", n, t0.elapsed()));
    Self::build_vamana_rbq2(dim, ids, quant, communities)
  }

  fn build_vamana_rbq2(
    dim: usize,
    ids: Vec<u64>,
    quant: QuantMatrixRBQ2,
    communities: Option<&[u32]>,
  ) -> AnnIndex {
    let n = quant.len();
    let probe_count = CALIBRATION_PROBES.min(n);
    let mut rng = crate::Rng::new(BUILD_SEED ^ 0x5EED_CA11_0B5E_7B01);
    let mut probes: Vec<u32> = Vec::with_capacity(probe_count);
    let mut chosen = std::collections::HashSet::new();
    while probes.len() < probe_count {
      let candidate = rng.below(n) as u32;
      if chosen.insert(candidate) {
        probes.push(candidate);
      }
    }
    let oracle: Vec<Vec<u32>> = {
      use rayon::prelude::*;
      probes
        .par_iter()
        .map(|&probe| {
          let mut best: Vec<(f32, u32)> = Vec::with_capacity(CALIBRATION_K + 1);
          for row in 0..n as u32 {
            if row == probe {
              continue;
            }
            let key = (quant.dist_sq(probe, row), row);
            if best.len() < CALIBRATION_K {
              let at = best.partition_point(|entry| *entry < key);
              best.insert(at, key);
            } else if key < *best.last().expect("k > 0") {
              let at = best.partition_point(|entry| *entry < key);
              best.insert(at, key);
              best.pop();
            }
          }
          best.into_iter().map(|(_, row)| row).collect()
        })
        .collect()
    };
    let t_build = std::time::Instant::now();
    let mut vamana = Vamana::build(
      &quant,
      &BuildParams {
        r: VAMANA_R,
        l_build: VAMANA_L_BUILD,
        alpha: VAMANA_ALPHA,
        seed: BUILD_SEED,
      },
    );
    crate::trace(&format!("ann: vamana-rbq2 graph: {:?}", t_build.elapsed()));
    let recall_full = pool_recall(&quant, &vamana, &probes, &oracle);
    let recall_early = pool_recall_converged(&quant, &vamana, &probes, &oracle);
    let early_stop_ok = recall_early >= recall_full;
    let calibration = Some((VAMANA_L_BUILD as u32, recall_full as f32));

    let t_order = std::time::Instant::now();
    let new_to_old = vamana.reorder_bfs(communities);
    let starling = StarlingStore::build(
      dim,
      &ids,
      &quant,
      &new_to_old,
      &vamana.flat,
      &vamana.lens,
      vamana.cap,
    );
    crate::trace(&format!(
      "ann: vamana-rbq2 starling pack: {:?} (pool recall full={:.4} early={:.4} early_stop={early_stop_ok})",
      t_order.elapsed(),
      recall_full,
      recall_early,
    ));
    AnnIndex {
      base_stamp: 0,
      dim,
      vectors: Vec::new(),
      ids: PodColumn::from_vec(Vec::new()),
      config: AnnConfig::VamanaRBQ2,
      codes: Vec::new(),
      code_words: starling.code_words,
      quant: None,
      quant_q4: None,
      starling: Some(starling),
      ivf: None,
      early_stop_ok,
      hubness: Some(PodColumn::from_vec(vamana.hubness)),
      graph: AnnGraphStore::Flat {
        flat: Vec::new(),
        lens: Vec::new(),
        cap: 0,
      },
      medoid: vamana.medoid,
      calibration,
      ids_sorted: std::sync::OnceLock::new(),
      visit_sets: VisitSetPool::new(),
    }
  }

  /// Build a 4-bit RaBitQ-rotated Vamana graph (`AnnConfig::VamanaQ4`, Wave B3) and permute
  /// rows into deterministic **BFS + optional Louvain community** order from `medoid` so
  /// graph neighborhoods sit on contiguous OS pages (2× smaller footprint than `i8` Vamana
  /// and sharply fewer cold major page faults + warm TLB/L2 misses).
  pub fn build_rows_q4_ordered<F: Fn(usize, &mut [f32]) + Sync>(
    dim: usize,
    ids: Vec<u64>,
    communities: Option<&[u32]>,
    fill: F,
  ) -> AnnIndex {
    let n = ids.len();
    let t0 = std::time::Instant::now();
    let quant = QuantMatrixQ4::from_rows(n, dim, fill);
    crate::trace(&format!("ann: quantize-q4 {} rows: {:?}", n, t0.elapsed()));
    Self::build_vamana_q4(dim, ids, quant, communities)
  }

  fn build_vamana_q4(
    dim: usize,
    ids: Vec<u64>,
    quant: QuantMatrixQ4,
    communities: Option<&[u32]>,
  ) -> AnnIndex {
    let n = quant.len();
    let probe_count = CALIBRATION_PROBES.min(n);
    let mut rng = crate::Rng::new(BUILD_SEED ^ 0x5EED_CA11_0B5E_7B01);
    let mut probes: Vec<u32> = Vec::with_capacity(probe_count);
    let mut chosen = std::collections::HashSet::new();
    while probes.len() < probe_count {
      let candidate = rng.below(n) as u32;
      if chosen.insert(candidate) {
        probes.push(candidate);
      }
    }
    let oracle: Vec<Vec<u32>> = {
      use rayon::prelude::*;
      probes
        .par_iter()
        .map(|&probe| {
          let mut best: Vec<(f32, u32)> = Vec::with_capacity(CALIBRATION_K + 1);
          for row in 0..n as u32 {
            if row == probe {
              continue;
            }
            let key = (quant.dist_sq(probe, row), row);
            if best.len() < CALIBRATION_K {
              let at = best.partition_point(|entry| *entry < key);
              best.insert(at, key);
            } else if key < *best.last().expect("k > 0") {
              let at = best.partition_point(|entry| *entry < key);
              best.insert(at, key);
              best.pop();
            }
          }
          best.into_iter().map(|(_, row)| row).collect()
        })
        .collect()
    };
    let t_build = std::time::Instant::now();
    let mut vamana = Vamana::build(
      &quant,
      &BuildParams {
        r: VAMANA_R,
        l_build: VAMANA_L_BUILD,
        alpha: VAMANA_ALPHA,
        seed: BUILD_SEED,
      },
    );
    crate::trace(&format!("ann: vamana-q4 graph: {:?}", t_build.elapsed()));
    let measured = pool_recall(&quant, &vamana, &probes, &oracle);
    let calibration = Some((VAMANA_L_BUILD as u32, measured as f32));

    // Reorder rows + adjacency into BFS + optional Louvain community locality order.
    let t_order = std::time::Instant::now();
    let new_to_old = vamana.reorder_bfs(communities);
    let ordered_ids: Vec<u64> = new_to_old.iter().map(|&old| ids[old as usize]).collect();
    let ordered_quant = quant.permute(&new_to_old);
    crate::trace(&format!(
      "ann: vamana-q4 bfs+community reorder: {:?} (pool recall {:.4})",
      t_order.elapsed(),
      measured
    ));
    AnnIndex {
      base_stamp: 0,
      dim,
      vectors: Vec::new(),
      ids: PodColumn::from_vec(ordered_ids),
      config: AnnConfig::VamanaQ4,
      codes: Vec::new(),
      code_words: 0,
      quant: None,
      quant_q4: Some(ordered_quant),
      starling: None,
      ivf: None,
      early_stop_ok: false,
      hubness: Some(PodColumn::from_vec(vamana.hubness)),
      graph: AnnGraphStore::Flat {
        flat: vamana.flat,
        lens: vamana.lens,
        cap: vamana.cap,
      },
      medoid: vamana.medoid,
      calibration,
      ids_sorted: std::sync::OnceLock::new(),
      visit_sets: VisitSetPool::new(),
    }
  }

  /// Build a streaming 2-level hierarchical IVF-i8 index (`AnnConfig::IvfI8`, `ANN9`).
  /// Streams rows through bounded-memory coarse spill buckets and fine K-means directly
  /// into a sealed `ANN9` temp backing file so Peak RSS stays bounded regardless of `n`.
  pub fn build_rows_ivf<F: Fn(usize, &mut [f32]) + Sync>(
    dim: usize,
    ids: Vec<u64>,
    soar: bool,
    fill: F,
  ) -> AnnIndex {
    let (ivf, calibration) = IvfI8::build_streaming(dim, &ids, fill, soar)
      .expect("streaming IVF-i8 build scratch I/O");
    AnnIndex {
      base_stamp: 0,
      dim,
      vectors: Vec::new(),
      ids: PodColumn::from_vec(ids),
      config: AnnConfig::IvfI8,
      codes: Vec::new(),
      code_words: 0,
      quant: None,
      quant_q4: None,
      starling: None,
      ivf: Some(ivf),
      early_stop_ok: false,
      hubness: None,
      graph: AnnGraphStore::Flat {
        flat: Vec::new(),
        lens: Vec::new(),
        cap: 0,
      },
      medoid: 0,
      calibration: Some(calibration),
      ids_sorted: std::sync::OnceLock::new(),
      visit_sets: VisitSetPool::new(),
    }
  }

  /// Build the large tier by embedding rows straight into i8 codes — the full-precision
  /// matrix never materializes (2.9 GB of pure transient at kernel scale). `fill` writes row
  /// `i`'s (pre-normalized) embedding into its scratch slice.
  ///
  /// Defaults to `Vamana` (with L1d `VisitSet` and zero-alloc quantization): live CPython
  /// `xtask searcheval` + MCP latency A/B showed `IvfI8` (both plain and SOAR) regressed
  /// `recall5` on sparse lexical `default` (`0.3929` vs `0.4018`) and OOD query `ndcg10` +
  /// latency on `learned` (`0.4032` vs `0.4098`, `1.63 ms` vs `1.21 ms`). `IvfI8` remains
  /// directly selectable via [`AnnConfig::IvfI8`] and [`AnnIndex::build_rows_ivf`].
  pub fn build_rows<F: Fn(usize, &mut [f32]) + Sync>(
    dim: usize,
    ids: Vec<u64>,
    fill: F,
  ) -> AnnIndex {
    let n = ids.len();
    if AnnConfig::for_n(n) == AnnConfig::FlatExact {
      // Small corpus: materializing f32 rows is cheap and keeps the exact flat scan.
      let mut vectors = vec![0.0f32; n * dim];
      vectors
        .chunks_mut(dim)
        .enumerate()
        .for_each(|(i, row): (usize, &mut [f32])| fill(i, row));
      return Self::build_flat(dim, ids, vectors, None);
    }
    let t0 = std::time::Instant::now();
    let quant = QuantMatrix::from_rows(n, dim, fill);
    crate::trace(&format!("ann: quantize {} rows: {:?}", n, t0.elapsed()));
    Self::build_vamana(dim, ids, quant)
  }

  fn build_vamana(dim: usize, ids: Vec<u64>, quant: QuantMatrix) -> AnnIndex {
    let n = quant.len();
    // Seeded, distinct probe rows — deterministic, corpus-derived.
    let probe_count = CALIBRATION_PROBES.min(n);
    let mut rng = crate::Rng::new(BUILD_SEED ^ 0x5EED_CA11_0B5E_7B01);
    let mut probes: Vec<u32> = Vec::with_capacity(probe_count);
    let mut chosen = std::collections::HashSet::new();
    while probes.len() < probe_count {
      let candidate = rng.below(n) as u32;
      if chosen.insert(candidate) {
        probes.push(candidate);
      }
    }
    // Exact quantized top-K per probe (integer-exact distances; ties broken by id) — the
    // oracle pool recall is measured against. ~probes × n dot products, fanned across cores.
    let t_oracle = std::time::Instant::now();
    let oracle: Vec<Vec<u32>> = {
      use rayon::prelude::*;
      probes
        .par_iter()
        .map(|&probe| {
          let mut best: Vec<(f32, u32)> = Vec::with_capacity(CALIBRATION_K + 1);
          for row in 0..n as u32 {
            if row == probe {
              continue;
            }
            let key = (quant.dist_sq(probe, row), row);
            if best.len() < CALIBRATION_K {
              let at = best.partition_point(|entry| *entry < key);
              best.insert(at, key);
            } else if key < *best.last().expect("k > 0") {
              let at = best.partition_point(|entry| *entry < key);
              best.insert(at, key);
              best.pop();
            }
          }
          best.into_iter().map(|(_, row)| row).collect()
        })
        .collect()
    };
    crate::trace(&format!("ann: oracle probes: {:?}", t_oracle.elapsed()));
    // One build at the fixed fidelity, one measurement, one provenance stamp.
    let t_build = std::time::Instant::now();
    let vamana = Vamana::build(
      &quant,
      &BuildParams {
        r: VAMANA_R,
        l_build: VAMANA_L_BUILD,
        alpha: VAMANA_ALPHA,
        seed: BUILD_SEED,
      },
    );
    crate::trace(&format!("ann: vamana graph: {:?}", t_build.elapsed()));
    let t_recall = std::time::Instant::now();
    let measured = pool_recall(&quant, &vamana, &probes, &oracle);
    crate::trace(&format!("ann: recall measure: {:?}", t_recall.elapsed()));
    let calibration = Some((VAMANA_L_BUILD as u32, measured as f32));
    Self::assemble_vamana(dim, ids, quant, vamana, calibration)
  }

  fn assemble_vamana(
    dim: usize,
    ids: Vec<u64>,
    quant: QuantMatrix,
    vamana: Vamana,
    calibration: Option<(u32, f32)>,
  ) -> AnnIndex {
    AnnIndex {
      base_stamp: 0,
      dim,
      vectors: Vec::new(),
      ids: PodColumn::from_vec(ids),
      config: AnnConfig::Vamana,
      codes: Vec::new(),
      code_words: 0,
      quant: Some(quant),
      quant_q4: None,
      starling: None,
      ivf: None,
      early_stop_ok: false,
      hubness: Some(PodColumn::from_vec(vamana.hubness)),
      graph: AnnGraphStore::Flat {
        flat: vamana.flat,
        lens: vamana.lens,
        cap: vamana.cap,
      },
      medoid: vamana.medoid,
      calibration,
      ids_sorted: std::sync::OnceLock::new(),
      visit_sets: VisitSetPool::new(),
    }
  }

  /// The stable id stored for `row` — generation-local node ids for tiers built by
  /// `build_ann`, whatever the caller supplied otherwise.
  pub fn row_id(&self, row: usize) -> u64 {
    if let Some(starling) = &self.starling {
      starling.row_id(row as u32)
    } else {
      self.ids[row]
    }
  }

  /// Whether this tier carries the quantized structure the live daemon overlay wraps: the
  /// Vamana graph or the IvfI8 posting lists (an empty IvfI8 base included — the overlay
  /// serves its appended rows by exact scan). Flat tiers — every corpus at or below the
  /// [`AnnConfig::for_n`] floor, and the opt-in FlatQuantized config — have none: the live
  /// tier declines them by design and search serves through the committed flat scan, which
  /// is already exact at those sizes.
  pub fn has_quantized_graph(&self) -> bool {
    self.quant.is_some() || self.ivf.is_some()
  }

  pub fn len(&self) -> usize {
    if let Some(starling) = &self.starling {
      starling.len()
    } else {
      self.ids.len()
    }
  }

  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  pub fn config(&self) -> AnnConfig {
    self.config
  }

  /// Whether this tier carries pre-prune CSLS hubness statistics (`r_T(x)`).
  pub fn has_hubness(&self) -> bool {
    self.hubness.is_some()
  }

  /// Pre-prune CSLS local mean cosine `r_T(id)` for a stable node id (0.0 if absent or
  /// if `ids` are not ascending).
  pub fn hubness_for_id(&self, id: u64) -> f32 {
    let Some(hubs) = &self.hubness else {
      return 0.0;
    };
    if !self.ids_ascending() {
      return 0.0;
    }
    match self.ids.binary_search(&id) {
      Ok(row) => hubs[row],
      Err(_) => 0.0,
    }
  }

  /// CSLS-adjusted variant of [`AnnIndex::scan_codes`]: ranks admitted rows by
  /// `dist_sq(q, x) + r_T(x)` (algebraically equivalent to `2·cos(q, x) - r_T(x)` on
  /// unit vectors — penalizing hubs without distorting metric distances), while returning
  /// `(id, raw_dist_sq)` so downstream orthogonality boundaries remain exact.
  pub fn scan_codes_csls<A>(&self, query: &[f32], take: usize, admit: A) -> Option<Vec<(u64, f32)>>
  where
    A: Fn(u64) -> bool + Sync,
  {
    use rayon::prelude::*;

    use crate::scan::HeapEntry;
    if self.config == AnnConfig::IvfI8 {
      return self.scan_codes(query, take, admit);
    }
    if self.config != AnnConfig::Vamana {
      return None;
    }
    let quant = self.quant.as_ref()?;
    let hubs = self.hubness.as_ref();
    let n = self.len();
    if n == 0 || take == 0 {
      return Some(Vec::new());
    }
    let mut q = query.to_vec();
    q.resize(self.dim, 0.0);
    normalize(&mut q);
    let quantized = quant.quantize_query(&q);
    let use_prefix = quant.prefix_len() > 0 && quantized.prefix_energy_dominant;
    let evict_push = |heap: &mut std::collections::BinaryHeap<HeapEntry>, entry: HeapEntry| {
      if heap.len() == take {
        if let Some(worst) = heap.peek()
          && entry.cmp(worst) != std::cmp::Ordering::Less
        {
          return;
        }
        heap.pop();
      }
      heap.push(entry);
    };
    let chunk = scan_chunk_rows();
    let top = (0..n as u32)
      .into_par_iter()
      .step_by(chunk as usize)
      .fold(std::collections::BinaryHeap::<HeapEntry>::new, |mut heap, start| {
        let end = (start.saturating_add(chunk)).min(n as u32);
        let mut batch = [0u32; 4];
        let mut batch_len = 0usize;
        for i in start..end {
          if !admit(self.ids[i as usize]) {
            continue;
          }
          batch[batch_len] = i;
          batch_len += 1;
          if batch_len == 4 {
            if use_prefix {
              let (dots, lbs) = quant.dist_to_query_prefix_lb_x4(batch, &quantized);
              for k in 0..4 {
                let row = batch[k];
                let hub = hubs.map_or(0.0, |h| h[row as usize]);
                if heap.len() == take
                  && let Some(worst) = heap.peek()
                  && (lbs[k] + hub) > worst.0
                {
                  continue;
                }
                let raw = quant.finish_dist_from_prefix(row, dots[k], &quantized);
                evict_push(&mut heap, HeapEntry(raw + hub, self.ids[row as usize]));
              }
            } else {
              let dists = quant.dist_to_query_x4(batch, &quantized);
              for k in 0..4 {
                let row = batch[k];
                let hub = hubs.map_or(0.0, |h| h[row as usize]);
                evict_push(&mut heap, HeapEntry(dists[k] + hub, self.ids[row as usize]));
              }
            }
            batch_len = 0;
          }
        }
        for &row in &batch[..batch_len] {
          let hub = hubs.map_or(0.0, |h| h[row as usize]);
          let raw = if use_prefix {
            let (dot_pre, lb) = quant.dist_to_query_prefix_lb(row, &quantized);
            if heap.len() == take
              && let Some(worst) = heap.peek()
              && (lb + hub) > worst.0
            {
              continue;
            }
            quant.finish_dist_from_prefix(row, dot_pre, &quantized)
          } else {
            quant.dist_to_query(row, &quantized)
          };
          evict_push(&mut heap, HeapEntry(raw + hub, self.ids[row as usize]));
        }
        heap
      })
      .reduce(std::collections::BinaryHeap::new, |mut a, mut b| {
        if b.len() > a.len() {
          std::mem::swap(&mut a, &mut b);
        }
        for entry in b {
          evict_push(&mut a, entry);
        }
        a
      });
    let mut merged: Vec<(f32, u64)> = top.into_iter().map(|HeapEntry(adj, id)| (adj, id)).collect();
    merged.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    Some(
      merged
        .into_iter()
        .map(|(adj, id)| {
          let raw = if hubs.is_some() {
            adj - self.hubness_for_id(id)
          } else {
            adj
          };
          (id, raw)
        })
        .collect(),
    )
  }

  /// Exhaustive linear walk over the PERSISTED i8 codes: every admitted row is scored
  /// with the same code-space distance the beam traversal ranks by
  /// (`QuantMatrix::dist_to_query` — an exact, deterministic function of the stored
  /// codes and the query), so "exhaustive" keeps its completeness guarantee — every
  /// admitted row is considered — while costing a code walk instead of an embedder
  /// call per row. Callers re-score bounded pools and winners at full precision
  /// (approximation picks pools, never final semantic order). Only the Vamana tier
  /// carries codes; other tiers return `None` and callers keep their full-precision
  /// paths (flat tiers exist only below the sizes where those are cheap —
  /// [`AnnConfig::for_n`]).
  ///
  /// Determinism: `(distance, id)` is a total order (`total_cmp`, then id), per-row
  /// scores are independent of scheduling, and the final sort runs under the same
  /// order — the result is a pure function of the codes and the query at any thread
  /// count.
  pub fn scan_codes<A>(&self, query: &[f32], take: usize, admit: A) -> Option<Vec<(u64, f32)>>
  where
    A: Fn(u64) -> bool + Sync,
  {
    use rayon::prelude::*;

    use crate::scan::HeapEntry;
    if self.config == AnnConfig::IvfI8 {
      let ivf = self.ivf.as_ref()?;
      let n = self.len();
      if n == 0 || take == 0 {
        return Some(Vec::new());
      }
      let mut q = query.to_vec();
      q.resize(self.dim, 0.0);
      normalize(&mut q);
      let quantized = ivf.quantize_query(&q);
      let use_prefix = ivf.prefix > 0 && quantized.prefix_energy_dominant;
      let evict_push = |heap: &mut std::collections::BinaryHeap<HeapEntry>, entry: HeapEntry| {
        if heap.len() == take {
          if let Some(worst) = heap.peek()
            && entry.cmp(worst) != std::cmp::Ordering::Less
          {
            return;
          }
          heap.pop();
        }
        heap.push(entry);
      };
      let total_postings = ivf.total_postings as u32;
      let chunk = scan_chunk_rows();
      let top = (0..total_postings)
        .into_par_iter()
        .step_by(chunk as usize)
        .fold(std::collections::BinaryHeap::<HeapEntry>::new, |mut heap, start| {
          let end = start.saturating_add(chunk).min(total_postings);
          let mut batch = [0u32; 4];
          let mut batch_ids = [0u64; 4];
          let mut batch_len = 0usize;
          for pos in start..end {
            let orig = ivf.posting_rows[pos as usize];
            if ivf.orig_to_posting[orig as usize] != pos {
              continue;
            }
            let id = self.ids[orig as usize];
            if !admit(id) {
              continue;
            }
            batch[batch_len] = pos;
            batch_ids[batch_len] = id;
            batch_len += 1;
            if batch_len == 4 {
              if use_prefix {
                let (dots, lbs) = ivf.dist_posting_prefix_lb_x4(batch, &quantized);
                for k in 0..4 {
                  if heap.len() == take
                    && let Some(worst) = heap.peek()
                    && lbs[k] > worst.0
                  {
                    continue;
                  }
                  let d = ivf.finish_posting_dist_from_prefix(batch[k], dots[k], &quantized);
                  evict_push(&mut heap, HeapEntry(d, batch_ids[k]));
                }
              } else {
                let dists = ivf.dist_posting_to_query_x4(batch, &quantized);
                for k in 0..4 {
                  evict_push(&mut heap, HeapEntry(dists[k], batch_ids[k]));
                }
              }
              batch_len = 0;
            }
          }
          for k in 0..batch_len {
            let pos = batch[k];
            let d = if use_prefix {
              let (dot_pre, lb) = ivf.dist_posting_prefix_lb(pos, &quantized);
              if heap.len() == take
                && let Some(worst) = heap.peek()
                && lb > worst.0
              {
                continue;
              }
              ivf.finish_posting_dist_from_prefix(pos, dot_pre, &quantized)
            } else {
              ivf.dist_posting_to_query(pos, &quantized)
            };
            evict_push(&mut heap, HeapEntry(d, batch_ids[k]));
          }
          heap
        })
        .reduce(std::collections::BinaryHeap::new, |mut a, mut b| {
          if b.len() > a.len() {
            std::mem::swap(&mut a, &mut b);
          }
          for entry in b {
            evict_push(&mut a, entry);
          }
          a
        });
      let mut merged: Vec<(f32, u64)> = top.into_iter().map(|HeapEntry(d, id)| (d, id)).collect();
      merged.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
      return Some(merged.into_iter().map(|(dist, id)| (id, dist)).collect());
    }
    if self.config != AnnConfig::Vamana {
      return None;
    }
    let quant = self.quant.as_ref()?;
    let n = self.len();
    if n == 0 || take == 0 {
      return Some(Vec::new());
    }
    let mut q = query.to_vec();
    q.resize(self.dim, 0.0);
    normalize(&mut q);
    let quantized = quant.quantize_query(&q);
    let use_prefix = quant.prefix_len() > 0 && quantized.prefix_energy_dominant;
    let evict_push = |heap: &mut std::collections::BinaryHeap<HeapEntry>, entry: HeapEntry| {
      if heap.len() == take {
        // Full: admit only candidates strictly better than the current worst.
        if let Some(worst) = heap.peek()
          && entry.cmp(worst) != std::cmp::Ordering::Less
        {
          return;
        }
        heap.pop();
      }
      heap.push(entry);
    };
    let chunk = scan_chunk_rows();
    let top = (0..n as u32)
      .into_par_iter()
      .step_by(chunk as usize)
      .fold(std::collections::BinaryHeap::<HeapEntry>::new, |mut heap, start| {
        let end = (start.saturating_add(chunk)).min(n as u32);
        let mut batch = [0u32; 4];
        let mut batch_len = 0usize;
        for i in start..end {
          if !admit(self.ids[i as usize]) {
            continue;
          }
          batch[batch_len] = i;
          batch_len += 1;
          if batch_len == 4 {
            if use_prefix {
              let (dots, lbs) = quant.dist_to_query_prefix_lb_x4(batch, &quantized);
              for k in 0..4 {
                if heap.len() == take
                  && let Some(worst) = heap.peek()
                  && lbs[k] > worst.0
                {
                  continue;
                }
                let row = batch[k];
                let d = quant.finish_dist_from_prefix(row, dots[k], &quantized);
                evict_push(&mut heap, HeapEntry(d, self.ids[row as usize]));
              }
            } else {
              let dists = quant.dist_to_query_x4(batch, &quantized);
              for k in 0..4 {
                evict_push(&mut heap, HeapEntry(dists[k], self.ids[batch[k] as usize]));
              }
            }
            batch_len = 0;
          }
        }
        for &row in &batch[..batch_len] {
          let d = if use_prefix {
            let (dot_pre, lb) = quant.dist_to_query_prefix_lb(row, &quantized);
            if heap.len() == take
              && let Some(worst) = heap.peek()
              && lb > worst.0
            {
              continue;
            }
            quant.finish_dist_from_prefix(row, dot_pre, &quantized)
          } else {
            quant.dist_to_query(row, &quantized)
          };
          evict_push(&mut heap, HeapEntry(d, self.ids[row as usize]));
        }
        heap
      })
      .reduce(std::collections::BinaryHeap::new, |mut a, mut b| {
        if b.len() > a.len() {
          std::mem::swap(&mut a, &mut b);
        }
        for entry in b {
          evict_push(&mut a, entry);
        }
        a
      });
    let mut merged: Vec<(f32, u64)> = top.into_iter().map(|HeapEntry(d, id)| (d, id)).collect();
    merged.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    Some(merged.into_iter().map(|(dist, id)| (id, dist)).collect())
  }

  /// The calibrated build parameters, when this index was built (not loaded) in-process:
  /// `(l_build rung, measured pool recall at the default search contract)`.
  pub fn calibration(&self) -> Option<(u32, f32)> {
    self.calibration
  }

  /// Whether `ids` ascend — the precondition for addressing rows by dense-id range. The
  /// warm builds rows in node-id order, so this holds for every persisted tier; it is
  /// checked once (O(n)) rather than assumed, and a tier that fails it simply never takes
  /// the range path.
  pub fn ids_ascending(&self) -> bool {
    *self.ids_sorted.get_or_init(|| self.ids.windows(2).all(|w| w[0] < w[1]))
  }

  /// [`AnnIndex::scan_codes`] over the rows whose ids fall in `ranges` (sorted, disjoint
  /// dense-id ranges): exact in code space over exactly that population, at a cost
  /// proportional to the rows covered — the scoped counterpart of the beam. `None` when
  /// the tier has no codes or its ids are not ascending.
  pub fn scan_codes_ranges(
    &self,
    query: &[f32],
    take: usize,
    ranges: &[std::ops::Range<u64>],
  ) -> Option<Vec<(u64, f32)>> {
    use crate::scan::HeapEntry;
    use rayon::prelude::*;
    if let Some(ivf) = &self.ivf {
      if !self.ids_ascending() {
        return None;
      }
      let n = self.len();
      if n == 0 || take == 0 || ranges.is_empty() {
        return Some(Vec::new());
      }
      let mut q = query.to_vec();
      q.resize(self.dim, 0.0);
      normalize(&mut q);
      let quantized = ivf.quantize_query(&q);
      let rows: Vec<std::ops::Range<u32>> = ranges
        .iter()
        .map(|r| {
          let lo = self.ids.partition_point(|&id| id < r.start) as u32;
          let hi = self.ids.partition_point(|&id| id < r.end) as u32;
          lo..hi
        })
        .filter(|r| r.end > r.start)
        .collect();
      let evict_push = |heap: &mut std::collections::BinaryHeap<HeapEntry>, entry: HeapEntry| {
        if heap.len() == take {
          if let Some(worst) = heap.peek()
            && entry.cmp(worst) != std::cmp::Ordering::Less
          {
            return;
          }
          heap.pop();
        }
        heap.push(entry);
      };
      let use_prefix = ivf.prefix > 0 && quantized.prefix_energy_dominant;
      let chunk = scan_chunk_rows();
      let top = rows
        .par_iter()
        .flat_map(|r| {
          (r.start..r.end)
            .into_par_iter()
            .step_by(chunk as usize)
            .map(move |i| (i, r.end))
        })
        .fold(std::collections::BinaryHeap::<HeapEntry>::new, |mut heap, (start, end)| {
          let end = end.min(start.saturating_add(chunk));
          let mut i = start;
          while i + 4 <= end {
            let group = [
              ivf.orig_to_posting[i as usize],
              ivf.orig_to_posting[(i + 1) as usize],
              ivf.orig_to_posting[(i + 2) as usize],
              ivf.orig_to_posting[(i + 3) as usize],
            ];
            if use_prefix {
              let (dots, lbs) = ivf.dist_posting_prefix_lb_x4(group, &quantized);
              for k in 0..4 {
                if heap.len() == take
                  && let Some(worst) = heap.peek()
                  && lbs[k] > worst.0
                {
                  continue;
                }
                let d = ivf.finish_posting_dist_from_prefix(group[k], dots[k], &quantized);
                evict_push(&mut heap, HeapEntry(d, self.ids[(i + k as u32) as usize]));
              }
            } else {
              let dists = ivf.dist_posting_to_query_x4(group, &quantized);
              for (k, &dist) in dists.iter().enumerate() {
                evict_push(&mut heap, HeapEntry(dist, self.ids[(i + k as u32) as usize]));
              }
            }
            i += 4;
          }
          for j in i..end {
            let pos = ivf.orig_to_posting[j as usize];
            let d = if use_prefix {
              let (dot_pre, lb) = ivf.dist_posting_prefix_lb(pos, &quantized);
              if heap.len() == take
                && let Some(worst) = heap.peek()
                && lb > worst.0
              {
                continue;
              }
              ivf.finish_posting_dist_from_prefix(pos, dot_pre, &quantized)
            } else {
              ivf.dist_posting_to_query(pos, &quantized)
            };
            evict_push(&mut heap, HeapEntry(d, self.ids[j as usize]));
          }
          heap
        })
        .reduce(std::collections::BinaryHeap::new, |mut a, mut b| {
          if b.len() > a.len() {
            std::mem::swap(&mut a, &mut b);
          }
          for entry in b {
            evict_push(&mut a, entry);
          }
          a
        });
      let mut merged: Vec<(f32, u64)> = top.into_iter().map(|HeapEntry(d, id)| (d, id)).collect();
      merged.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
      return Some(merged.into_iter().map(|(dist, id)| (id, dist)).collect());
    }
    let quant = self.quant.as_ref()?;
    if !self.ids_ascending() {
      return None;
    }
    let n = self.len();
    if n == 0 || take == 0 || ranges.is_empty() {
      return Some(Vec::new());
    }
    let mut q = query.to_vec();
    q.resize(self.dim, 0.0);
    normalize(&mut q);
    let quantized = quant.quantize_query(&q);
    // Dense-id ranges → internal row ranges, by binary search on the ascending ids.
    let rows: Vec<std::ops::Range<u32>> = ranges
      .iter()
      .map(|r| {
        let lo = self.ids.partition_point(|&id| id < r.start) as u32;
        let hi = self.ids.partition_point(|&id| id < r.end) as u32;
        lo..hi
      })
      .filter(|r| r.end > r.start)
      .collect();
    let evict_push = |heap: &mut std::collections::BinaryHeap<HeapEntry>, entry: HeapEntry| {
      if heap.len() == take {
        if let Some(worst) = heap.peek()
          && entry.cmp(worst) != std::cmp::Ordering::Less
        {
          return;
        }
        heap.pop();
      }
      heap.push(entry);
    };
    // One parallel task per chunk; inside a task the rows go four at a time through the
    // batched kernel (with exact Cauchy–Schwarz prefix early-abandon on front-loaded
    // queries), a short tail one by one.
    let use_prefix = quant.prefix_len() > 0 && quantized.prefix_energy_dominant;
    let chunk = scan_chunk_rows();
    let top = rows
      .par_iter()
      .flat_map(|r| (r.start..r.end).into_par_iter().step_by(chunk as usize).map(move |i| (i, r.end)))
      .fold(std::collections::BinaryHeap::<HeapEntry>::new, |mut heap, (start, end)| {
        let end = end.min(start.saturating_add(chunk));
        let mut i = start;
        while i + 4 <= end {
          let group = [i, i + 1, i + 2, i + 3];
          if use_prefix {
            let (dots, lbs) = quant.dist_to_query_prefix_lb_x4(group, &quantized);
            for k in 0..4 {
              if heap.len() == take
                && let Some(worst) = heap.peek()
                && lbs[k] > worst.0
              {
                continue;
              }
              let row = group[k];
              let d = quant.finish_dist_from_prefix(row, dots[k], &quantized);
              evict_push(&mut heap, HeapEntry(d, self.ids[row as usize]));
            }
          } else {
            let dists = quant.dist_to_query_x4(group, &quantized);
            for k in 0..4 {
              evict_push(&mut heap, HeapEntry(dists[k], self.ids[group[k] as usize]));
            }
          }
          i += 4;
        }
        for j in i..end {
          let d = if use_prefix {
            let (dot_pre, lb) = quant.dist_to_query_prefix_lb(j, &quantized);
            if heap.len() == take
              && let Some(worst) = heap.peek()
              && lb > worst.0
            {
              continue;
            }
            quant.finish_dist_from_prefix(j, dot_pre, &quantized)
          } else {
            quant.dist_to_query(j, &quantized)
          };
          evict_push(&mut heap, HeapEntry(d, self.ids[j as usize]));
        }
        heap
      })
      .reduce(std::collections::BinaryHeap::new, |mut a, mut b| {
        if b.len() > a.len() {
          std::mem::swap(&mut a, &mut b);
        }
        for entry in b {
          evict_push(&mut a, entry);
        }
        a
      });
    let mut merged: Vec<(f32, u64)> = top.into_iter().map(|HeapEntry(d, id)| (d, id)).collect();
    merged.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    Some(merged.into_iter().map(|(dist, id)| (id, dist)).collect())
  }

  /// Top-`k` nearest rows as `(stable id, squared L2 distance)`, closest first. Every tier ends
  /// in an exact rerank over full-precision vectors.
  pub fn search(&self, query: &[f32], k: usize) -> Vec<(u64, f32)> {
    let n = self.len();
    if n == 0 || k == 0 {
      return Vec::new();
    }
    let mut q = query.to_vec();
    q.resize(self.dim, 0.0);
    normalize(&mut q);

    let candidates: Vec<u32> = match self.config {
      AnnConfig::FlatExact => (0..n as u32).collect(),
      AnnConfig::FlatQuantized => {
        let quantizer = SignQuantizer::new(self.dim);
        let qcode = quantizer.encode(&q);
        let pool = k.saturating_mul(16).clamp(256.min(n), n);
        let mut by_hamming: Vec<(u32, u32)> = (0..n as u32)
          .map(|i| {
            let code =
              &self.codes[i as usize * self.code_words..(i as usize + 1) * self.code_words];
            (i, SignQuantizer::hamming(&qcode, code))
          })
          .collect();
        by_hamming.sort_by_key(|&(i, h)| (h, i));
        by_hamming.truncate(pool);
        by_hamming.into_iter().map(|(i, _)| i).collect()
      }
      AnnConfig::Vamana => {
        // Traversal and candidate ranking both run on the i8 codes: distances are exact
        // functions of the codes, so the ordering is deterministic; callers wanting
        // full-precision final ordering re-score the returned pool (§10's rerank seam).
        let quant = self.quant.as_ref().expect("vamana tier carries codes");
        let query = quant.quantize_query(&q);
        // Beam width. Callers already overfetch (`k` here is the rerank pool, ~100) and
        // re-score the returned candidates at full precision, so the beam only needs to be a
        // small multiple of the requested pool to surface the right nodes — not 16×, which
        // explored thousands of nodes per query (~1 ms at kernel scale) for no recall the
        // rerank didn't already recover. 2× (floored at 64) keeps recall@5 = 1.0 on the
        // labelled gate at ~8× fewer hops. The multiplier is read once (env override for
        // tuning) — never per query, which would put an env syscall on the hot path.
        let l = beam_width(k, n);
        let mut stamps = self.visit_sets.checkout(n);
        let adjacency = self.graph.adjacency();
        let mut pool = greedy_search(
          &adjacency,
          self.medoid,
          l,
          &mut stamps,
          |i| quant.dist_to_query(i, &query),
          |xs| quant.dist_to_query_x4(xs, &query),
          |i| quant.prefetch_row(i),
        );
        pool.sort_by(|a, b| {
          (a.1, a.0)
            .partial_cmp(&(b.1, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
        });
        pool.truncate(k);
        return pool
          .into_iter()
          .map(|(i, d)| (self.ids[i as usize], d))
          .collect();
      }
      AnnConfig::VamanaQ4 => {
        let quant = self.quant_q4.as_ref().expect("vamana-q4 tier carries 4-bit codes");
        let query = quant.quantize_query(&q);
        let l = beam_width(k, n);
        let mut stamps = self.visit_sets.checkout(n);
        let adjacency = self.graph.adjacency();
        let mut pool = greedy_search(
          &adjacency,
          self.medoid,
          l,
          &mut stamps,
          |i| quant.dist_to_query(i, &query),
          |xs| quant.dist_to_query_x4(xs, &query),
          |i| quant.prefetch_row(i),
        );
        pool.sort_by(|a, b| {
          (a.1, a.0)
            .partial_cmp(&(b.1, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
        });
        pool.truncate(k);
        return pool
          .into_iter()
          .map(|(i, d)| (self.ids[i as usize], d))
          .collect();
      }
      AnnConfig::VamanaRBQ2 => {
        let starling = self
          .starling
          .as_ref()
          .expect("vamana-rbq2 tier carries co-located starling records");
        let query = starling.quantize_query(&q);
        let l = beam_width(k, n);
        let mut stamps = self.visit_sets.checkout(n);
        let adjacency = Adjacency::Starling {
          offsets: &starling.offsets,
          blob: &starling.blob,
          code_words: starling.code_words,
        };
        let mut pool = if self.early_stop_ok {
          greedy_search_converged(
            &adjacency,
            BeamParams {
              medoid: self.medoid,
              l,
              stop_k: Some(k.min(l)),
            },
            &mut stamps,
            |i| starling.dist_to_query(i, &query),
            |xs| starling.dist_to_query_x4(xs, &query),
            |i| starling.prefetch_node(i),
          )
        } else {
          greedy_search(
            &adjacency,
            self.medoid,
            l,
            &mut stamps,
            |i| starling.dist_to_query(i, &query),
            |xs| starling.dist_to_query_x4(xs, &query),
            |i| starling.prefetch_node(i),
          )
        };
        pool.sort_by(|a, b| {
          (a.1, a.0)
            .partial_cmp(&(b.1, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
        });
        pool.truncate(k);
        return pool
          .into_iter()
          .map(|(i, d)| (starling.row_id(i), d))
          .collect();
      }
      AnnConfig::IvfI8 => {
        let ivf = self.ivf.as_ref().expect("ivf-i8 tier carries postings");
        let query = ivf.quantize_query(&q);
        let crate::ivf::ProbeWidth {
          nprobe,
          probe_coarse,
        } = ivf.probes_for_take(k);
        let rows = ivf.search_rows(&query, k, nprobe, probe_coarse);
        return rows
          .into_iter()
          .map(|(orig_row, d)| (self.ids[orig_row as usize], d))
          .collect();
      }
    };

    // Exact rerank: full-precision distances decide the final order, always.
    let mut ranked: Vec<(u64, f32)> = candidates
      .into_iter()
      .map(|i| {
        let v = &self.vectors[i as usize * self.dim..(i as usize + 1) * self.dim];
        (self.ids[i as usize], l2_sq(v, &q))
      })
      .collect();
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(k);
    ranked
  }

  /// Filtered top-`k` nearest rows satisfying `admit(stable_id)` (Gollapudi et al., WWW 2023):
  /// traverses the full Vamana graph for connectivity while harvesting the `k` nearest admitted
  /// nodes across ALL scored neighbors — zero extra distance evaluations or graph hops.
  pub fn search_filtered(
    &self,
    query: &[f32],
    k: usize,
    admit: impl Fn(u64) -> bool,
  ) -> Vec<(u64, f32)> {
    let n = self.len();
    if n == 0 || k == 0 {
      return Vec::new();
    }
    let mut q = query.to_vec();
    q.resize(self.dim, 0.0);
    normalize(&mut q);

    let candidates: Vec<u32> = match self.config {
      AnnConfig::FlatExact => (0..n as u32)
        .filter(|&i| admit(self.ids[i as usize]))
        .collect(),
      AnnConfig::FlatQuantized => {
        let quantizer = SignQuantizer::new(self.dim);
        let qcode = quantizer.encode(&q);
        let pool = (k * 16).clamp(256, n);
        let mut by_hamming: Vec<(u32, u32)> = (0..n as u32)
          .filter(|&i| admit(self.ids[i as usize]))
          .map(|i| {
            let code =
              &self.codes[i as usize * self.code_words..(i as usize + 1) * self.code_words];
            (i, SignQuantizer::hamming(&qcode, code))
          })
          .collect();
        by_hamming.sort_by_key(|&(i, h)| (h, i));
        by_hamming.truncate(pool);
        by_hamming.into_iter().map(|(i, _)| i).collect()
      }
      AnnConfig::Vamana => {
        let quant = self.quant.as_ref().expect("vamana tier carries codes");
        let query = quant.quantize_query(&q);
        let l = (k * ann_beam_mult()).clamp(64, n);
        let mut visited = self.visit_sets.checkout(n);
        let adjacency = self.graph.adjacency();
        let pool = greedy_search_filtered(
          &adjacency,
          self.medoid,
          l,
          k,
          None,
          &mut visited,
          |i| quant.dist_to_query(i, &query),
          |xs| quant.dist_to_query_x4(xs, &query),
          |i| quant.prefetch_row(i),
          |i| admit(self.ids[i as usize]),
        );
        return pool
          .into_iter()
          .map(|(i, d)| (self.ids[i as usize], d))
          .collect();
      }
      AnnConfig::VamanaQ4 => {
        let quant = self.quant_q4.as_ref().expect("vamana-q4 tier carries 4-bit codes");
        let query = quant.quantize_query(&q);
        let l = (k * ann_beam_mult()).clamp(64, n);
        let mut visited = self.visit_sets.checkout(n);
        let adjacency = self.graph.adjacency();
        let pool = greedy_search_filtered(
          &adjacency,
          self.medoid,
          l,
          k,
          None,
          &mut visited,
          |i| quant.dist_to_query(i, &query),
          |xs| quant.dist_to_query_x4(xs, &query),
          |i| quant.prefetch_row(i),
          |i| admit(self.ids[i as usize]),
        );
        return pool
          .into_iter()
          .map(|(i, d)| (self.ids[i as usize], d))
          .collect();
      }
      AnnConfig::VamanaRBQ2 => {
        let starling = self
          .starling
          .as_ref()
          .expect("vamana-rbq2 tier carries co-located starling records");
        let query = starling.quantize_query(&q);
        let l = (k * ann_beam_mult()).clamp(64, n);
        let mut visited = self.visit_sets.checkout(n);
        let adjacency = Adjacency::Starling {
          offsets: &starling.offsets,
          blob: &starling.blob,
          code_words: starling.code_words,
        };
        let stop_k = self.early_stop_ok.then_some(k.min(l));
        let pool = greedy_search_filtered(
          &adjacency,
          self.medoid,
          l,
          k,
          stop_k,
          &mut visited,
          |i| starling.dist_to_query(i, &query),
          |xs| starling.dist_to_query_x4(xs, &query),
          |i| starling.prefetch_node(i),
          |i| admit(starling.row_id(i)),
        );
        return pool
          .into_iter()
          .map(|(i, d)| (starling.row_id(i), d))
          .collect();
      }
      AnnConfig::IvfI8 => {
        let ivf = self.ivf.as_ref().expect("ivf-i8 tier carries postings");
        let query = ivf.quantize_query(&q);
        let crate::ivf::ProbeWidth {
          nprobe,
          probe_coarse,
        } = ivf.probes_for_take(k);
        let rows = ivf.search_rows_filtered(&query, k, nprobe, probe_coarse, |orig| {
          admit(self.ids[orig as usize])
        });
        return rows
          .into_iter()
          .map(|(orig_row, d)| (self.ids[orig_row as usize], d))
          .collect();
      }
    };

    let mut ranked: Vec<(u64, f32)> = candidates
      .into_iter()
      .map(|i| {
        let v = &self.vectors[i as usize * self.dim..(i as usize + 1) * self.dim];
        (self.ids[i as usize], l2_sq(v, &q))
      })
      .collect();
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(k);
    ranked
  }

  /// Persist, little-endian throughout. The Vamana tier writes **aligned sections** in
  /// alignment order (header, u64 ids, u64 CSR offsets, f32 scale algebra, u32 CSR targets,
  /// i8 codes) so `load` maps the file zero-copy; flat tiers write their small owned
  /// sections behind the same header. Streamed through a buffered writer — the bulk
  /// sections span hundreds of megabytes.
  pub fn save(&self, path: &Path) -> io::Result<()> {
    use std::io::Write;
    let n = self.len();
    // Land via tmp + rename: a daemon may be serving searches from a map of the previous
    // ann.bin, and truncating a mapped file faults its readers. Rename swaps the directory
    // entry; the old inode survives until its last map drops.
    let tmp = path.with_extension("bin.tmp");
    let file = fs::File::create(&tmp)?;
    let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
    let magic = match self.config {
      AnnConfig::IvfI8 => MAGIC_V9,
      AnnConfig::VamanaRBQ2 => MAGIC_V8,
      AnnConfig::VamanaQ4 => MAGIC_V7,
      _ => MAGIC,
    };
    out.write_all(&magic.to_le_bytes())?;
    out.write_all(&(self.dim as u32).to_le_bytes())?;
    out.write_all(&(n as u64).to_le_bytes())?;
    let config_tag: u32 = match self.config {
      AnnConfig::FlatExact => 0,
      AnnConfig::FlatQuantized => 1,
      AnnConfig::Vamana => 2,
      AnnConfig::VamanaQ4 => 3,
      AnnConfig::VamanaRBQ2 => 4,
      AnnConfig::IvfI8 => 5,
    };
    out.write_all(&config_tag.to_le_bytes())?;
    if let Some(ivf) = &self.ivf {
      out.write_all(&(ivf.k_coarse as u32).to_le_bytes())?;
      out.write_all(&(ivf.k_fine_total as u32).to_le_bytes())?;
      out.write_all(&ivf.flags.to_le_bytes())?;
      out.write_all(&(ivf.total_postings as u64).to_le_bytes())?;
      out.write_all(&self.base_stamp.to_le_bytes())?;
      ivf.write_body(&self.ids, &mut out)?;
      out.flush()?;
      drop(out);
      #[cfg(windows)]
      let _ = fs::remove_file(path);
      return fs::rename(&tmp, path);
    }
    out.write_all(&(self.code_words as u32).to_le_bytes())?;
    out.write_all(&self.medoid.to_le_bytes())?;
    let flags: u32 = if self.early_stop_ok { FLAG_EARLY_STOP } else { 0 };
    out.write_all(&flags.to_le_bytes())?;
    let edge_or_blob_words: u64 = if let Some(starling) = &self.starling {
      starling.blob.len() as u64
    } else {
      self.graph.edge_count() as u64
    };
    out.write_all(&edge_or_blob_words.to_le_bytes())?;
    out.write_all(&self.base_stamp.to_le_bytes())?; // header = 48 bytes

    fn write_le<T: bytemuck::Pod, W: std::io::Write, const B: usize>(
      out: &mut W,
      column: &[T],
      encode: fn(&T) -> [u8; B],
    ) -> io::Result<()> {
      if cfg!(target_endian = "little") {
        out.write_all(bytemuck::cast_slice(column))
      } else {
        for x in column {
          out.write_all(&encode(x))?;
        }
        Ok(())
      }
    }

    if let Some(starling) = &self.starling {
      write_le(&mut out, &starling.offsets, |x: &u64| x.to_le_bytes())?;
      match &self.hubness {
        Some(hubs) => write_le(&mut out, hubs, |x: &f32| x.to_le_bytes())?,
        None => {
          let zeros = vec![0.0f32; n];
          write_le(&mut out, &zeros, |x: &f32| x.to_le_bytes())?;
        }
      }
      if cfg!(target_endian = "little") {
        out.write_all(bytemuck::cast_slice(&starling.blob))?;
      } else {
        let code_words = starling.code_words;
        for u in 0..n {
          let start = starling.offsets[u] as usize;
          let end = starling.offsets[u + 1] as usize;
          for &w in &starling.blob[start..start + crate::qmatrix::STARLING_HEADER_WORDS] {
            out.write_all(&w.to_le_bytes())?;
          }
          let code_start = start + crate::qmatrix::STARLING_HEADER_WORDS;
          let code_end = code_start + code_words;
          out.write_all(bytemuck::cast_slice(&starling.blob[code_start..code_end]))?;
          for &nb in &starling.blob[code_end..end] {
            out.write_all(&nb.to_le_bytes())?;
          }
        }
      }
      out.flush()?;
      drop(out);
      #[cfg(windows)]
      let _ = fs::remove_file(path);
      return fs::rename(&tmp, path);
    }

    write_le(&mut out, &self.ids, |x: &u64| x.to_le_bytes())?;
    match &self.quant {
      Some(quant) => {
        // CSR offsets from either storage form — identical bytes by construction.
        match &self.graph {
          AnnGraphStore::Flat { lens, .. } => {
            let mut offset = 0u64;
            out.write_all(&offset.to_le_bytes())?;
            for &len in lens {
              offset += len as u64;
              out.write_all(&offset.to_le_bytes())?;
            }
          }
          AnnGraphStore::Csr { offsets, .. } => {
            write_le(&mut out, offsets, |x: &u64| x.to_le_bytes())?;
          }
        }
        write_le(&mut out, &quant.scales, |x: &f32| x.to_le_bytes())?;
        write_le(&mut out, &quant.snorm, |x: &f32| x.to_le_bytes())?;
        match &self.hubness {
          Some(hubs) => write_le(&mut out, hubs, |x: &f32| x.to_le_bytes())?,
          None => {
            let zeros = vec![0.0f32; n];
            write_le(&mut out, &zeros, |x: &f32| x.to_le_bytes())?;
          }
        }
        write_le(&mut out, &quant.suffix_norm, |x: &f32| x.to_le_bytes())?;
        match &self.graph {
          AnnGraphStore::Flat { flat, lens, cap } => {
            for (i, &len) in lens.iter().enumerate() {
              let at = i * cap;
              write_le(&mut out, &flat[at..at + len as usize], |x: &u32| {
                x.to_le_bytes()
              })?;
            }
          }
          AnnGraphStore::Csr { targets, .. } => {
            write_le(&mut out, targets, |x: &u32| x.to_le_bytes())?;
          }
        }
        out.write_all(bytemuck::cast_slice(&quant.codes))?;
      }
      None => match &self.quant_q4 {
        Some(quant_q4) => {
          match &self.graph {
            AnnGraphStore::Flat { lens, .. } => {
              let mut offset = 0u64;
              out.write_all(&offset.to_le_bytes())?;
              for &len in lens {
                offset += len as u64;
                out.write_all(&offset.to_le_bytes())?;
              }
            }
            AnnGraphStore::Csr { offsets, .. } => {
              write_le(&mut out, offsets, |x: &u64| x.to_le_bytes())?;
            }
          }
          write_le(&mut out, &quant_q4.scales, |x: &f32| x.to_le_bytes())?;
          write_le(&mut out, &quant_q4.snorm, |x: &f32| x.to_le_bytes())?;
          match &self.hubness {
            Some(hubs) => write_le(&mut out, hubs, |x: &f32| x.to_le_bytes())?,
            None => {
              let zeros = vec![0.0f32; n];
              write_le(&mut out, &zeros, |x: &f32| x.to_le_bytes())?;
            }
          }
          match &self.graph {
            AnnGraphStore::Flat { flat, lens, cap } => {
              for (i, &len) in lens.iter().enumerate() {
                let at = i * cap;
                write_le(&mut out, &flat[at..at + len as usize], |x: &u32| {
                  x.to_le_bytes()
                })?;
              }
            }
            AnnGraphStore::Csr { targets, .. } => {
              write_le(&mut out, targets, |x: &u32| x.to_le_bytes())?;
            }
          }
          out.write_all(bytemuck::cast_slice(&quant_q4.codes))?;
        }
        None => {
          write_le(&mut out, &self.vectors, |x: &f32| x.to_le_bytes())?;
          write_le(&mut out, &self.codes, |x: &u64| x.to_le_bytes())?;
          // Flat tiers have no graph; the header's edge count is 0.
        }
      },
    }
    out.flush()?;
    drop(out);
    #[cfg(windows)]
    let _ = fs::remove_file(path);
    fs::rename(&tmp, path)
  }

  /// Whether the file at `path` exists, carries this build's format magic, **and** was built
  /// at `dim` — the cheap pre-check freshness logic uses to force a rebuild across format
  /// bumps *and* embedder-dimension changes (a query hashed into `d` buckets probing an index
  /// hashed into `d'` buckets would be silently meaningless).
  pub fn is_current_format(path: &Path, dim: usize) -> bool {
    Self::peek_header(path).is_some_and(|(header_dim, _)| header_dim == dim)
  }

  /// The `(dim, base_stamp)` of a v5 file at `path`, from its 48-byte header alone — `None`
  /// for missing, foreign, or older-format files. The generation check that makes torn
  /// bin/sidecar combinations detectable without loading anything.
  pub fn peek_header(path: &Path) -> Option<(usize, u64)> {
    let mut header = [0u8; 48];
    std::fs::File::open(path)
      .and_then(|mut f| {
        use std::io::Read;
        f.read_exact(&mut header)
      })
      .ok()?;
    let file_magic = u32::from_le_bytes(header[0..4].try_into().expect("4 bytes"));
    if file_magic != MAGIC
      && file_magic != MAGIC_V7
      && file_magic != MAGIC_V8
      && file_magic != MAGIC_V9
    {
      return None;
    }
    Some((
      u32::from_le_bytes(header[4..8].try_into().expect("4 bytes")) as usize,
      u64::from_le_bytes(header[40..48].try_into().expect("8 bytes")),
    ))
  }

  pub fn load(path: &Path) -> io::Result<AnnIndex> {
    // Header (32 bytes) from a plain read; the Vamana tier then maps the file and views its
    // sections zero-copy, so open cost is O(1) and pages fault in as the beam touches them.
    let store = std::sync::Arc::new(vorpal_mem::MappedStore::map_file(
      path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Random,
      vorpal_mem::Hotness::Hot,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )?);
    let bytes = store.as_bytes();
    let take32 = |at: usize| -> io::Result<u32> {
      bytes
        .get(at..at + 4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated ann index"))
    };
    let take64 = |at: usize| -> io::Result<u64> {
      bytes
        .get(at..at + 8)
        .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated ann index"))
    };
    let file_magic = take32(0)?;
    if file_magic != MAGIC
      && file_magic != MAGIC_V7
      && file_magic != MAGIC_V8
      && file_magic != MAGIC_V9
    {
      return Err(io::Error::new(io::ErrorKind::InvalidData, "bad ann index magic"));
    }
    let dim = take32(4)? as usize;
    let n = take64(8)? as usize;
    let config = match take32(16)? {
      0 if file_magic == MAGIC => AnnConfig::FlatExact,
      1 if file_magic == MAGIC => AnnConfig::FlatQuantized,
      2 if file_magic == MAGIC => AnnConfig::Vamana,
      3 if file_magic == MAGIC_V7 => AnnConfig::VamanaQ4,
      4 if file_magic == MAGIC_V8 => AnnConfig::VamanaRBQ2,
      5 if file_magic == MAGIC_V9 => AnnConfig::IvfI8,
      other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad ann config tag {other}"))),
    };
    let code_words = take32(20)? as usize;
    let medoid = take32(24)?;
    let flags = take32(28)?;
    let edges = take64(32)? as usize;
    let base_stamp = take64(40)?;

    if config == AnnConfig::IvfI8 {
      let header = crate::ivf::Ann9Header {
        dim,
        n,
        k_coarse: code_words,
        k_fine_total: medoid as usize,
        flags,
        total_postings: edges,
      };
      let (ivf, ids) = IvfI8::from_mapped_store(&store, header, None)?;
      return Ok(AnnIndex {
        base_stamp,
        calibration: None,
        ids_sorted: std::sync::OnceLock::new(),
        visit_sets: VisitSetPool::new(),
        dim,
        vectors: Vec::new(),
        ids,
        config,
        codes: Vec::new(),
        code_words: 0,
        quant: None,
        quant_q4: None,
        starling: None,
        ivf: Some(ivf),
        early_stop_ok: false,
        hubness: None,
        graph: AnnGraphStore::Flat {
          flat: Vec::new(),
          lens: Vec::new(),
          cap: 0,
        },
        medoid: 0,
      });
    }

    let mut at = 48usize;
    let mut take = |len: usize| {
      let section = at;
      at += len;
      section
    };
    if config == AnnConfig::VamanaRBQ2 {
      let offsets =
        PodColumn::from_mapped_le(&store, take((n + 1) * 8), (n + 1) * 8, u64::from_le_bytes)?;
      let hubness = PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let blob_off = take(edges * 4);
      let blob = if cfg!(target_endian = "little") {
        PodColumn::from_mapped_le(&store, blob_off, edges * 4, u32::from_le_bytes)?
      } else {
        let raw = bytes
          .get(blob_off..blob_off + edges * 4)
          .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated ann8 starling blob"))?;
        let mut decoded = Vec::with_capacity(edges);
        for u in 0..n {
          let start = offsets[u] as usize;
          let end = offsets[u + 1] as usize;
          let code_start = start + crate::qmatrix::STARLING_HEADER_WORDS;
          let code_end = code_start + code_words;
          for w in start..code_start {
            let b = &raw[w * 4..w * 4 + 4];
            decoded.push(u32::from_le_bytes(b.try_into().expect("4 bytes")));
          }
          for w in code_start..code_end {
            let b = &raw[w * 4..w * 4 + 4];
            decoded.push(u32::from_ne_bytes(b.try_into().expect("4 bytes")));
          }
          for w in code_end..end {
            let b = &raw[w * 4..w * 4 + 4];
            decoded.push(u32::from_le_bytes(b.try_into().expect("4 bytes")));
          }
        }
        PodColumn::from_vec(decoded)
      };
      let starling = StarlingStore::from_columns(dim, offsets, blob);
      return Ok(AnnIndex {
        base_stamp,
        calibration: None,
        ids_sorted: std::sync::OnceLock::new(),
        visit_sets: VisitSetPool::new(),
        dim,
        vectors: Vec::new(),
        ids: PodColumn::from_vec(Vec::new()),
        config,
        codes: Vec::new(),
        code_words: starling.code_words,
        quant: None,
        quant_q4: None,
        starling: Some(starling),
      ivf: None,
        early_stop_ok: (flags & FLAG_EARLY_STOP) != 0,
        hubness: Some(hubness),
        graph: AnnGraphStore::Flat {
          flat: Vec::new(),
          lens: Vec::new(),
          cap: 0,
        },
        medoid,
      });
    }
    let ids = PodColumn::from_mapped_le(&store, take(n * 8), n * 8, u64::from_le_bytes)?;
    if config == AnnConfig::Vamana {
      let offsets =
        PodColumn::from_mapped_le(&store, take((n + 1) * 8), (n + 1) * 8, u64::from_le_bytes)?;
      let scales = PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let snorm = PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let hubness = PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let suffix_norm =
        PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let targets =
        PodColumn::from_mapped_le(&store, take(edges * 4), edges * 4, u32::from_le_bytes)?;
      let padded = dim.next_multiple_of(16);
      let codes = PodColumn::from_mapped_le(&store, take(n * padded), n * padded, |b: [u8; 1]| {
        b[0] as i8
      })?;
      return Ok(AnnIndex {
        base_stamp,
        calibration: None,
        ids_sorted: std::sync::OnceLock::new(),
        visit_sets: VisitSetPool::new(),
        dim,
        vectors: Vec::new(),
        ids,
        config,
        codes: Vec::new(),
        code_words: 0,
        quant: Some(QuantMatrix::from_columns(dim, scales, snorm, suffix_norm, codes)),
        quant_q4: None,
        starling: None,
        ivf: None,
        early_stop_ok: false,
        hubness: Some(hubness),
        graph: AnnGraphStore::Csr { offsets, targets },
        medoid,
      });
    }
    if config == AnnConfig::VamanaQ4 {
      let offsets =
        PodColumn::from_mapped_le(&store, take((n + 1) * 8), (n + 1) * 8, u64::from_le_bytes)?;
      let scales = PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let snorm = PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let hubness = PodColumn::from_mapped_le(&store, take(n * 4), n * 4, f32::from_le_bytes)?;
      let targets =
        PodColumn::from_mapped_le(&store, take(edges * 4), edges * 4, u32::from_le_bytes)?;
      let packed_stride = dim.next_multiple_of(64) / 2;
      let codes =
        PodColumn::from_mapped_le(&store, take(n * packed_stride), n * packed_stride, |b: [u8; 1]| {
          b[0]
        })?;
      return Ok(AnnIndex {
        base_stamp,
        calibration: None,
        ids_sorted: std::sync::OnceLock::new(),
        visit_sets: VisitSetPool::new(),
        dim,
        vectors: Vec::new(),
        ids,
        config,
        codes: Vec::new(),
        code_words: 0,
        quant: None,
        quant_q4: Some(QuantMatrixQ4::from_columns(dim, scales, snorm, codes)),
        starling: None,
        ivf: None,
        early_stop_ok: false,
        hubness: Some(hubness),
        graph: AnnGraphStore::Csr { offsets, targets },
        medoid,
      });
    }
    // Flat tiers: small corpora — owned decoded sections, exactly as before.
    let section = |at: usize, len: usize| -> io::Result<&[u8]> {
      bytes
        .get(at..at + len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated ann index"))
    };
    let vectors: Vec<f32> =
      read_le_slice(section(take(n * dim * 4), n * dim * 4)?, f32::from_le_bytes);
    let codes: Vec<u64> = read_le_slice(
      section(take(n * code_words * 8), n * code_words * 8)?,
      u64::from_le_bytes,
    );
    Ok(AnnIndex {
      base_stamp,
      calibration: None,
      ids_sorted: std::sync::OnceLock::new(),
      visit_sets: VisitSetPool::new(),
      dim,
      vectors,
      ids,
      config,
      codes,
      code_words,
      quant: None,
      quant_q4: None,
      starling: None,
      ivf: None,
      early_stop_ok: false,
      hubness: None,
      graph: AnnGraphStore::Flat {
        flat: Vec::new(),
        lens: Vec::new(),
        cap: 0,
      },
      medoid,
    })
  }
}

#[cfg(test)]
mod range_scan_tests {
  use super::*;

  fn vector_for(id: u64, dim: usize) -> Vec<f32> {
    let mut state = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A5A_A5A5;
    let mut v: Vec<f32> = (0..dim)
      .map(|_| {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) as f64 / u64::MAX as f64) as f32 - 0.5
      })
      .collect();
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v {
      *x /= norm.max(1e-9);
    }
    v
  }

  #[test]
  fn scan_codes_ranges_is_the_code_space_top_k_over_exactly_the_ranges() {
    let dim = 32;
    // Ascending ids with gaps, as dense node ids with Import rows skipped.
    let rows: Vec<(u64, Vec<f32>)> = (0..2000u64).map(|i| (i * 3 + 7, vector_for(i, dim))).collect();
    let index = AnnIndex::build(dim, rows, Some(AnnConfig::Vamana));
    assert!(index.has_quantized_graph() && index.ids_ascending());
    let query = vector_for(99_991, dim);
    let ranges = [100u64..400, 2000..2600];
    let got = index.scan_codes_ranges(&query, 10, &ranges).expect("quantized tier");
    // Oracle: the same code-space distance the scan uses, over every id the ranges cover.
    let admit = |id: u64| ranges.iter().any(|r| r.contains(&id));
    let mut oracle = index.scan_codes(&query, 10, admit).expect("quantized tier");
    oracle.truncate(10);
    assert_eq!(got, oracle);
    assert!(got.iter().all(|(id, _)| admit(*id)), "{got:?}");
    assert_eq!(index.scan_codes_ranges(&query, 10, &[]).unwrap(), Vec::new());
    let beyond = 100_000..200_000;
    assert_eq!(index.scan_codes_ranges(&query, 10, std::slice::from_ref(&beyond)).unwrap(), Vec::new());
  }

  #[test]
  fn saved_vamana_tier_is_byte_identical_across_thread_counts() {
    let dim = 32;
    let rows: Vec<(u64, Vec<f32>)> = (0..2500u64).map(|i| (i * 3 + 7, vector_for(i, dim))).collect();
    let saved_with = |threads: usize, tag: &str| -> Vec<u8> {
      let built = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| AnnIndex::build(dim, rows.clone(), Some(AnnConfig::Vamana)));
      let path = std::env::temp_dir().join(format!("vorpal-ann-threads-{tag}-{}.bin", std::process::id()));
      built.with_base_stamp(5).save(&path).unwrap();
      let bytes = fs::read(&path).unwrap();
      let _ = fs::remove_file(&path);
      bytes
    };
    let one = saved_with(1, "one");
    let many = saved_with(7, "many");
    assert!(!one.is_empty());
    assert!(one == many, "ann.bin bytes must not depend on the build's thread count");
  }

  #[test]
  fn csls_hubness_round_trips_and_penalizes_cluster_hubs() {
    let dim = 32;
    let mut rows: Vec<(u64, Vec<f32>)> = (0..400u64).map(|i| (i, vector_for(i, dim))).collect();
    // Create a tight cluster of 20 near-identical vectors around vector_for(1, dim) so its
    // members have much higher local mean cosine r_T(x) than isolated vectors.
    let hub_base = vector_for(1, dim);
    for i in 10..30usize {
      let mut v = hub_base.clone();
      v[i % dim] += 0.01;
      normalize(&mut v);
      rows[i].1 = v;
    }
    let built = AnnIndex::build(dim, rows, Some(AnnConfig::Vamana));
    assert!(built.has_hubness());
    let hub_rt = built.hubness_for_id(15);
    let iso_rt = built.hubness_for_id(200);
    assert!(
      hub_rt > iso_rt + 0.3,
      "dense cluster member ({hub_rt}) should have much higher r_T than isolated row ({iso_rt})"
    );
    // Persistence round-trip preserves hubness bit-for-bit.
    let path = std::env::temp_dir().join(format!("vorpal-csls-ann6-{}.bin", std::process::id()));
    built.with_base_stamp(99).save(&path).unwrap();
    let loaded = AnnIndex::load(&path).unwrap();
    assert!(loaded.has_hubness());
    assert_eq!(loaded.hubness_for_id(15).to_bits(), hub_rt.to_bits());
    assert_eq!(loaded.hubness_for_id(200).to_bits(), iso_rt.to_bits());
    // CSLS scan is deterministic across thread counts.
    let q = vector_for(777, dim);
    let wide = loaded.scan_codes_csls(&q, 15, |_| true).unwrap();
    let narrow = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| loaded.scan_codes_csls(&q, 15, |_| true).unwrap());
    assert_eq!(wide, narrow);
    let _ = fs::remove_file(&path);
  }

  #[test]
  fn prefix_early_abandon_matches_full_scan_bitwise() {
    // 192-d eigenbasis-shaped vectors with decaying variance across coordinates so
    // prefix_energy_dominant == true and Cauchy–Schwarz prunes aggressively.
    let dim = 192;
    let shaped = |seed: u64| -> Vec<f32> {
      let mut v = vector_for(seed, dim);
      for (c, val) in v.iter_mut().enumerate() {
        *val /= (1.0 + c as f32).sqrt();
      }
      normalize(&mut v);
      v
    };
    let rows: Vec<(u64, Vec<f32>)> = (0..1500u64).map(|i| (i * 2 + 1, shaped(i))).collect();
    let built = AnnIndex::build(dim, rows, Some(AnnConfig::Vamana));
    let path = std::env::temp_dir().join(format!("vorpal-prefix-ea-{}.bin", std::process::id()));
    built.with_base_stamp(7).save(&path).unwrap();
    let loaded = AnnIndex::load(&path).unwrap();

    let query = shaped(999_999);
    let quant = loaded.quant.as_ref().unwrap();
    let q_norm = {
      let mut q = query.clone();
      normalize(&mut q);
      quant.quantize_query(&q)
    };
    assert!(quant.prefix_len() == 64 && q_norm.prefix_energy_dominant);

    // Brute-force full-scan oracle (no prefix early abandon).
    let mut oracle_plain: Vec<(f32, u64)> = (0..loaded.len() as u32)
      .map(|i| (quant.dist_to_query(i, &q_norm), loaded.ids[i as usize]))
      .collect();
    oracle_plain.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let want_plain: Vec<(u64, u32)> = oracle_plain
      .iter()
      .take(25)
      .map(|&(d, id)| (id, d.to_bits()))
      .collect();

    let got_plain: Vec<(u64, u32)> = loaded
      .scan_codes(&query, 25, |_| true)
      .unwrap()
      .into_iter()
      .map(|(id, d)| (id, d.to_bits()))
      .collect();
    assert_eq!(got_plain, want_plain, "scan_codes with prefix early-abandon must match full scan bitwise");

    // CSLS oracle.
    let hubs = loaded.hubness.as_ref().unwrap();
    let mut oracle_csls: Vec<(f32, u64, f32)> = (0..loaded.len() as u32)
      .map(|i| {
        let raw = quant.dist_to_query(i, &q_norm);
        (raw + hubs[i as usize], loaded.ids[i as usize], raw)
      })
      .collect();
    oracle_csls.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let want_csls: Vec<(u64, u32)> = oracle_csls
      .iter()
      .take(25)
      .map(|&(_, id, _)| (id, loaded.hubness_for_id(id).to_bits()))
      .collect();
    let got_csls: Vec<(u64, u32)> = loaded
      .scan_codes_csls(&query, 25, |_| true)
      .unwrap()
      .into_iter()
      .map(|(id, _)| (id, loaded.hubness_for_id(id).to_bits()))
      .collect();
    assert_eq!(got_csls, want_csls, "scan_codes_csls with prefix early-abandon must match full scan");

    // Range scan oracle.
    let ranges = [100u64..900, 1500..2200];
    let admit = |id: u64| ranges.iter().any(|r| r.contains(&id));
    let got_ranges = loaded.scan_codes_ranges(&query, 15, &ranges).unwrap();
    let want_ranges = loaded.scan_codes(&query, 15, admit).unwrap();
    assert_eq!(got_ranges, want_ranges, "scan_codes_ranges with prefix early-abandon must match scan_codes");

    let _ = fs::remove_file(&path);
  }

  #[test]
  fn vamana_q4_bfs_community_layout_round_trips_and_recalls_accurately() {
    let dim = 128;
    let n = 600usize;
    let rows: Vec<Vec<f32>> = (0..n).map(|i| vector_for(i as u64 + 10, dim)).collect();
    let ids: Vec<u64> = (0..n as u64).map(|i| i * 5 + 3).collect();
    let comms: Vec<u32> = (0..n).map(|i| (i % 7) as u32).collect();

    let built = AnnIndex::build_rows_q4_ordered(dim, ids.clone(), Some(&comms), |i, dst| {
      dst.copy_from_slice(&rows[i]);
    })
    .with_base_stamp(12345);
    assert_eq!(built.config(), AnnConfig::VamanaQ4);
    assert_eq!(built.medoid, 0, "BFS reordering places medoid at row 0");

    // Persistence round-trip (ANN7 zero-copy mmap) + bit-identical search.
    let path = std::env::temp_dir().join(format!("vorpal-q4-ann7-{}.bin", std::process::id()));
    built.save(&path).unwrap();
    let loaded = AnnIndex::load(&path).unwrap();
    assert_eq!(loaded.config(), AnnConfig::VamanaQ4);
    assert_eq!(loaded.base_stamp(), 12345);
    assert_eq!(loaded.len(), n);

    // Check file size is roughly half of an i8 Vamana file of equal dim & n.
    let q4_bytes = fs::metadata(&path).unwrap().len();
    let i8_path = std::env::temp_dir().join(format!("vorpal-i8-cmp-{}.bin", std::process::id()));
    let i8_rows: Vec<(u64, Vec<f32>)> = ids.iter().copied().zip(rows.iter().cloned()).collect();
    AnnIndex::build(dim, i8_rows, Some(AnnConfig::Vamana))
      .save(&i8_path)
      .unwrap();
    let i8_bytes = fs::metadata(&i8_path).unwrap().len();
    assert!(
      q4_bytes < i8_bytes,
      "ANN7 Q4 ({q4_bytes} B) must be smaller than ANN6 i8 ({i8_bytes} B)"
    );

    // Exact nearest-neighbor recall over 10 queries + built vs loaded bit-identity.
    let mut hits = 0usize;
    for q_idx in 0..10usize {
      let query = &rows[q_idx * 37];
      let got_built = built.search(query, 20);
      let got_loaded = loaded.search(query, 20);
      assert_eq!(got_built, got_loaded, "loaded ANN7 must match in-memory VamanaQ4 bit-for-bit");
      let expected_id = ids[q_idx * 37];
      if got_loaded.iter().take(5).any(|&(id, _)| id == expected_id) {
        hits += 1;
      }
    }
    assert_eq!(hits, 10, "self-query top-5 recall must be 10/10 under rotated 4-bit VamanaQ4");
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(&i8_path);
  }

  #[test]
  fn vamana_rbq2_starling_round_trips_shrinks_and_recalls_accurately() {
    let dim = 256;
    let n = 600usize;
    let rows: Vec<Vec<f32>> = (0..n).map(|i| vector_for(i as u64 + 100, dim)).collect();
    let ids: Vec<u64> = (0..n as u64).map(|i| i * 7 + 11).collect();
    let comms: Vec<u32> = (0..n).map(|i| (i % 9) as u32).collect();

    let built = AnnIndex::build_rows_rbq2_starling(dim, ids.clone(), Some(&comms), |i, dst| {
      dst.copy_from_slice(&rows[i]);
    })
    .with_base_stamp(54321);
    assert_eq!(built.config(), AnnConfig::VamanaRBQ2);
    assert_eq!(built.medoid, 0, "BFS reordering places medoid at row 0");

    // Persistence round-trip (ANN8 zero-copy Starling mmap) + bit-identical search.
    let path = std::env::temp_dir().join(format!("vorpal-rbq2-ann8-{}.bin", std::process::id()));
    built.save(&path).unwrap();
    let loaded = AnnIndex::load(&path).unwrap();
    assert_eq!(loaded.config(), AnnConfig::VamanaRBQ2);
    assert_eq!(loaded.base_stamp(), 54321);
    assert_eq!(loaded.len(), n);
    assert_eq!(loaded.early_stop_ok, built.early_stop_ok);
    assert_eq!(AnnIndex::peek_header(&path), Some((dim, 54321)));

    // Starling 2-bit RaBitQ+ file must be strictly smaller than ANN7 Q4 at the same dim & n!
    let rbq2_bytes = fs::metadata(&path).unwrap().len();
    let q4_path = std::env::temp_dir().join(format!("vorpal-q4-cmp-{}.bin", std::process::id()));
    AnnIndex::build_rows_q4_ordered(dim, ids.clone(), Some(&comms), |i, dst| {
      dst.copy_from_slice(&rows[i]);
    })
    .save(&q4_path)
    .unwrap();
    let q4_bytes = fs::metadata(&q4_path).unwrap().len();
    assert!(
      rbq2_bytes < q4_bytes,
      "ANN8 Starling RBQ2 ({rbq2_bytes} B) must be smaller than ANN7 Q4 ({q4_bytes} B)"
    );

    // Exact nearest-neighbor recall over 10 queries + built vs loaded bit-identity.
    let mut hits = 0usize;
    for q_idx in 0..10usize {
      let query = &rows[q_idx * 41];
      let got_built = built.search(query, 20);
      let got_loaded = loaded.search(query, 20);
      assert_eq!(got_built, got_loaded, "loaded ANN8 must match in-memory Starling bit-for-bit");
      let expected_id = ids[q_idx * 41];
      if got_loaded.iter().take(5).any(|&(id, _)| id == expected_id) {
        hits += 1;
      }
    }
    assert_eq!(hits, 10, "self-query top-5 recall must be 10/10 under Starling 2-bit RaBitQ+");
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(&q4_path);
  }

  #[test]
  fn pooled_visit_stamps_concurrent_search_is_bit_identical_to_serial() {
    use rayon::prelude::*;
    let dim = 64;
    let n = 400usize;
    let rows: Vec<(u64, Vec<f32>)> = (0..n as u64).map(|i| (i * 3 + 1, vector_for(i, dim))).collect();
    let index = AnnIndex::build(dim, rows.clone(), Some(AnnConfig::Vamana));
    let queries: Vec<Vec<f32>> = (0..32u64).map(|q| vector_for(10_000 + q, dim)).collect();
    let serial: Vec<Vec<(u64, f32)>> = queries.iter().map(|q| index.search(q, 15)).collect();
    let parallel: Vec<Vec<(u64, f32)>> = queries.par_iter().map(|q| index.search(q, 15)).collect();
    assert_eq!(serial, parallel, "concurrent pooled VisitStamps search must match serial bit-for-bit");
  }

  #[test]
  fn search_filtered_respects_predicate_across_flat_vamana_q4_and_rbq2() {
    let dim = 128;
    let n = 400usize;
    let rows_vec: Vec<Vec<f32>> = (0..n).map(|i| vector_for(i as u64 + 50, dim)).collect();
    let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 2).collect();
    let pairs: Vec<(u64, Vec<f32>)> = ids.iter().copied().zip(rows_vec.iter().cloned()).collect();
    let admit = |id: u64| id % 5 == 0;

    // FlatExact filtered search matches brute-force exact filtered top-k bit-for-bit.
    let flat = AnnIndex::build(dim, pairs.clone(), Some(AnnConfig::FlatExact));
    let q = vector_for(12_345, dim);
    let got_flat = flat.search_filtered(&q, 10, admit);
    assert_eq!(got_flat.len(), 10);
    assert!(got_flat.iter().all(|&(id, _)| admit(id)));
    let mut exact: Vec<(u64, f32)> = pairs
      .iter()
      .filter(|&&(id, _)| admit(id))
      .map(|(id, v)| (*id, l2_sq(v, &q)))
      .collect();
    exact.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    exact.truncate(10);
    assert_eq!(
      got_flat.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
      exact.iter().map(|&(id, _)| id).collect::<Vec<_>>()
    );
    for (&(_, g), &(_, e)) in got_flat.iter().zip(&exact) {
      assert!((g - e).abs() < 1e-5, "flat filtered distance mismatch: {g} vs {e}");
    }
    assert!(flat.search_filtered(&q, 10, |_| false).is_empty());

    // Vamana (i8), VamanaQ4, and Starling VamanaRBQ2 filtered search: only admitted ids returned,
    // and self-queries for admitted rows recover themselves at top-5 even under 80% filtering.
    let vamana = AnnIndex::build(dim, pairs, Some(AnnConfig::Vamana));
    let q4 = AnnIndex::build_rows_q4_ordered(dim, ids.clone(), None, |i, dst| {
      dst.copy_from_slice(&rows_vec[i]);
    });
    let rbq2 = AnnIndex::build_rows_rbq2_starling(dim, ids.clone(), None, |i, dst| {
      dst.copy_from_slice(&rows_vec[i]);
    });
    for (label, idx) in [("vamana", &vamana), ("q4", &q4), ("rbq2", &rbq2)] {
      assert!(idx.search_filtered(&q, 10, |_| false).is_empty(), "{label}: empty predicate");
      let res = idx.search_filtered(&q, 12, admit);
      assert!(!res.is_empty(), "{label}: non-empty filtered results");
      assert!(res.len() <= 12);
      assert!(res.iter().all(|&(id, _)| admit(id)), "{label}: predicate violated");

      let mut self_hits = 0usize;
      let mut tested = 0usize;
      for (row_idx, &id) in ids.iter().enumerate() {
        if admit(id) && tested < 10 {
          tested += 1;
          let got = idx.search_filtered(&rows_vec[row_idx], 10, admit);
          assert!(got.iter().all(|&(rid, _)| admit(rid)), "{label}: self-query filter leak");
          if got.iter().take(5).any(|&(rid, _)| rid == id) {
            self_hits += 1;
          }
        }
      }
      assert_eq!(self_hits, tested, "{label}: filtered self-query top-5 recall must be 100%");
    }
  }

  #[test]
  fn ivf_i8_streaming_round_trips_recalls_scans_and_is_thread_deterministic() {
    let dim = 192;
    let n = 2_400usize;
    // Decaying-spectrum clustered vectors so prefix early-abandon is exercised too.
    let shaped = |seed: u64| -> Vec<f32> {
      let cluster = seed % 24;
      let mut base = vector_for(cluster + 1, dim);
      let noise = vector_for(seed + 10_000, dim);
      for (c, (b, e)) in base.iter_mut().zip(&noise).enumerate() {
        *b = (*b + 0.15 * *e) / (1.0 + c as f32).sqrt();
      }
      normalize(&mut base);
      base
    };
    let rows: Vec<Vec<f32>> = (0..n).map(|i| shaped(i as u64)).collect();
    let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 5).collect();

    for soar in [false, true] {
      let build_with = |threads: usize, tag: &str| -> (AnnIndex, Vec<u8>) {
        let built = rayon::ThreadPoolBuilder::new()
          .num_threads(threads)
          .build()
          .unwrap()
          .install(|| {
            AnnIndex::build_rows_ivf(dim, ids.clone(), soar, |i, dst| {
              dst.copy_from_slice(&rows[i]);
            })
            .with_base_stamp(777)
          });
        let path = std::env::temp_dir().join(format!(
          "vorpal-ivf-ann9-{soar}-{tag}-{}.bin",
          std::process::id()
        ));
        built.save(&path).unwrap();
        let bytes = fs::read(&path).unwrap();
        let loaded = AnnIndex::load(&path).unwrap();
        assert_eq!(AnnIndex::peek_header(&path), Some((dim, 777)));
        let _ = fs::remove_file(&path);
        (loaded, bytes)
      };

      let (loaded_1, bytes_1) = build_with(1, "t1");
      let (loaded_n, bytes_n) = build_with(6, "t6");
      assert_eq!(bytes_1, bytes_n, "ANN9 bytes must be thread-count invariant (soar={soar})");
      assert_eq!(loaded_1.config(), AnnConfig::IvfI8);
      assert!(loaded_1.has_quantized_graph() && loaded_1.ids_ascending());
      assert_eq!(loaded_1.len(), n);

      // Search recall & scan_codes/scan_codes_ranges parity against brute-force code oracle.
      let q = shaped(123_456);
      let scan_all = loaded_1.scan_codes(&q, n * 2, |_| true).unwrap();
      assert_eq!(scan_all.len(), n, "scan_codes must emit each logical row once (soar={soar})");
      let by_id: std::collections::HashMap<u64, f32> = scan_all.iter().copied().collect();
      let got = loaded_1.search(&q, 50);
      let top10_truth: std::collections::HashSet<u64> =
        scan_all.iter().take(10).map(|&(id, _)| id).collect();
      let hits = got.iter().filter(|(id, _)| top10_truth.contains(id)).count();
      assert!(hits >= 9, "IVF-i8 (soar={soar}) pool recall@10 too low: {hits}/10");
      for &(id, dist) in &got {
        assert_eq!(
          by_id[&id].to_bits(),
          dist.to_bits(),
          "IVF-i8 search distance must match scan_codes bit-for-bit"
        );
      }

      // Range scan parity against filtered scan_codes.
      let ranges = [100u64..1500, 3000..4500];
      let admit = |id: u64| ranges.iter().any(|r| r.contains(&id));
      let got_ranges = loaded_1.scan_codes_ranges(&q, 20, &ranges).unwrap();
      let want_ranges = loaded_1.scan_codes(&q, 20, admit).unwrap();
      assert_eq!(got_ranges, want_ranges, "IVF-i8 scan_codes_ranges must match scan_codes");

      // Re-saving a loaded ANN9 file reproduces identical bytes.
      let resaved_path = std::env::temp_dir().join(format!(
        "vorpal-ivf-resave-{soar}-{}.bin",
        std::process::id()
      ));
      loaded_n.save(&resaved_path).unwrap();
      assert_eq!(fs::read(&resaved_path).unwrap(), bytes_1, "loaded ANN9 resave drifted");
      let _ = fs::remove_file(&resaved_path);
    }

    // Edge cases: empty, single-row, and all-identical duplicate rows.
    let empty = AnnIndex::build_rows_ivf(32, Vec::new(), false, |_, _| {});
    assert_eq!(empty.len(), 0);
    assert!(empty.search(&[1.0; 32], 5).is_empty());
    assert_eq!(empty.scan_codes(&[1.0; 32], 5, |_| true), Some(Vec::new()));

    let dup_vec = vector_for(42, 32);
    let dups = AnnIndex::build_rows_ivf(32, (0..100u64).collect(), true, |_, dst| {
      dst.copy_from_slice(&dup_vec);
    });
    assert_eq!(dups.search(&dup_vec, 10).len(), 10);
  }

  /// Queries that sit between two documents' clusters (the shape of short natural-language
  /// queries) must keep the production `take = 100` result equal to an exhaustive scan of
  /// the same codes: recall@100 >= 0.997, the zero-loss bar for switching tiers.
  #[test]
  fn ivf_i8_production_take_recalls_out_of_distribution_midpoint_queries() {
    let dim = 32;
    let n = 40_000usize;
    let rows: Vec<Vec<f32>> = (0..n as u64)
      .map(|i| {
        let mut v = vector_for(i % 97 + 1, dim);
        let noise = vector_for(i + 1_000_000, dim);
        for (x, e) in v.iter_mut().zip(&noise) {
          *x += 0.8 * *e;
        }
        normalize(&mut v);
        v
      })
      .collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let index = AnnIndex::build_rows_ivf(dim, ids, false, |i, dst| dst.copy_from_slice(&rows[i]));
    assert_eq!(index.config(), AnnConfig::IvfI8);

    let (mut hits, mut want) = (0usize, 0usize);
    for q in 0..24usize {
      let a = &rows[(q * 7_919 + 3) % n];
      let b = &rows[(q * 104_729 + 11) % n];
      let mut mid: Vec<f32> = a.iter().zip(b).map(|(x, y)| x + y).collect();
      normalize(&mut mid);
      let truth: std::collections::HashSet<u64> = index
        .scan_codes(&mid, 100, |_| true)
        .unwrap()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
      let got = index.search(&mid, 100);
      hits += got.iter().filter(|(id, _)| truth.contains(id)).count();
      want += truth.len();
    }
    assert!(
      hits * 1_000 >= want * 997,
      "IVF-i8 out-of-distribution recall@100 {hits}/{want} below 0.997"
    );
  }

  fn axis(dim: usize, axis: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    v[axis] = 1.0;
    v
  }

  #[test]
  fn searches_below_the_beam_floor_return_the_nearest_row() {
    let dim = 16;
    for n in [1usize, 2, 10, 63] {
      let fill = |i: usize, dst: &mut [f32]| dst[i % dim] = 1.0;
      let query = axis(dim, 0);
      let ivf = AnnIndex::build_rows_ivf(dim, (0..n as u64).collect(), false, fill);
      assert_eq!(
        ivf.search(&query, 1).first().map(|hit| hit.0),
        Some(0),
        "IvfI8 n={n}"
      );
      let overlay = crate::AnnOverlay::adopt(ivf).expect("ivf tier adopts");
      assert_eq!(
        overlay.search_pool(&query, 1).first().map(|hit| hit.0),
        Some(0),
        "overlay n={n}"
      );

      let rows: Vec<(u64, Vec<f32>)> = (0..n).map(|i| (i as u64, axis(dim, i % dim))).collect();
      let quantized = AnnIndex::build(dim, rows, Some(AnnConfig::FlatQuantized));
      assert_eq!(
        quantized.search(&query, 1).first().map(|hit| hit.0),
        Some(0),
        "FlatQuantized n={n}"
      );
    }
  }

  #[test]
  fn empty_ivf_overlay_serves_rows_inserted_after_adoption() {
    let dim = 32;
    let base = AnnIndex::build_rows_ivf(dim, Vec::new(), false, |_, _| {});
    let mut overlay = crate::AnnOverlay::adopt(base).expect("empty ivf tier adopts");
    let near = axis(dim, 0);
    overlay.insert(42, &near);
    overlay.insert(7, &axis(dim, 1));
    let pool = overlay.search_pool(&near, 10);
    assert_eq!(
      pool.iter().map(|hit| hit.0).collect::<Vec<_>>(),
      vec![42, 7]
    );
    let exact: Vec<u64> = overlay
      .scan_filtered(&near, 10, |_| true)
      .into_iter()
      .map(|(row, _)| overlay.stable_id_of(row))
      .collect();
    assert_eq!(exact, vec![42, 7]);
    overlay.delete(42);
    assert_eq!(
      overlay
        .search_pool(&near, 10)
        .iter()
        .map(|hit| hit.0)
        .collect::<Vec<_>>(),
      vec![7]
    );
  }

  /// Byte offsets of one saved `ANN9` file's sections, from its own header.
  struct Ann9Layout {
    list_offsets: usize,
    orig_to_posting: usize,
    posting_rows: usize,
  }

  fn ann9_layout(bytes: &[u8]) -> Ann9Layout {
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let (k_coarse, k_fine) = (u32_at(20), u32_at(24));
    let list_offsets = 80 + n * 8;
    let orig_to_posting = list_offsets + (k_fine + 1) * 8 + (k_coarse + 1) * 8;
    Ann9Layout {
      list_offsets,
      orig_to_posting,
      posting_rows: orig_to_posting + n * 4,
    }
  }

  #[test]
  fn corrupt_ann9_files_load_as_invalid_data_without_panicking() {
    let dim = 16;
    let n = 1_200usize;
    let index = AnnIndex::build_rows_ivf(dim, (0..n as u64).collect(), false, |i, dst| {
      dst.copy_from_slice(&vector_for(i as u64 + 1, dim))
    });
    let path = std::env::temp_dir().join(format!("vorpal-ann9-corrupt-{}.bin", std::process::id()));
    index.save(&path).unwrap();
    let good = fs::read(&path).unwrap();
    let layout = ann9_layout(&good);
    let total_postings = u64::from_le_bytes(good[32..40].try_into().unwrap());
    let k_fine = u32::from_le_bytes(good[24..28].try_into().unwrap());
    assert!(k_fine >= 2, "fixture needs two fine lists, got {k_fine}");
    let put32 =
      |bytes: &mut Vec<u8>, at: usize, v: u32| bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let put64 =
      |bytes: &mut Vec<u8>, at: usize, v: u64| bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());

    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut overflow = good.clone();
    put64(&mut overflow, 8, u64::MAX / 4);
    cases.push(("row count whose section size overflows", overflow));
    let mut no_coarse = good.clone();
    put32(&mut no_coarse, 20, 0);
    put32(&mut no_coarse, 48, 0);
    cases.push(("k_coarse == 0 with fine lists", no_coarse));
    let mut posting_row = good.clone();
    put32(&mut posting_row, layout.posting_rows, n as u32);
    cases.push(("posting row >= n", posting_row));
    let mut row_posting = good.clone();
    put32(
      &mut row_posting,
      layout.orig_to_posting,
      total_postings as u32,
    );
    cases.push(("row posting >= total_postings", row_posting));
    let mut descending = good.clone();
    put64(&mut descending, layout.list_offsets + 8, total_postings + 1);
    cases.push(("list_offsets that step past the tail", descending));
    let mut flags = good.clone();
    put32(&mut flags, 28, crate::ivf::IVF_FLAG_SOAR);
    cases.push(("common header flags disagree with the sub-header", flags));
    let mut trailing = good.clone();
    trailing.extend_from_slice(&[0u8; 8]);
    cases.push(("trailing bytes", trailing));
    cases.push(("truncated last section", good[..good.len() - 8].to_vec()));
    let k_coarse = u32::from_le_bytes(good[20..24].try_into().unwrap());
    let code_rows = (k_coarse + k_fine) as usize + total_postings as usize;
    let mut zero_dim = good[..good.len() - code_rows * dim.next_multiple_of(16)].to_vec();
    put32(&mut zero_dim, 4, 0);
    put32(&mut zero_dim, 64, 0);
    cases.push(("zero dimension with zero-width code sections", zero_dim));
    let mut swapped = good.clone();
    let row0 = layout.orig_to_posting;
    let row1 = layout.orig_to_posting + 4;
    swapped[row0..row0 + 4].copy_from_slice(&good[row1..row1 + 4]);
    swapped[row1..row1 + 4].copy_from_slice(&good[row0..row0 + 4]);
    cases.push(("row posting that holds another row", swapped));
    let soar = AnnIndex::build_rows_ivf(dim, (0..n as u64).collect(), true, |i, dst| {
      dst.copy_from_slice(&vector_for(i as u64 + 1, dim))
    });
    soar.save(&path).unwrap();
    let mut unflagged = fs::read(&path).unwrap();
    let soar_postings = u64::from_le_bytes(unflagged[32..40].try_into().unwrap());
    assert!(soar_postings > n as u64, "fixture needs replicated postings, got {soar_postings}");
    put32(&mut unflagged, 28, 0);
    put32(&mut unflagged, 68, 0);
    cases.push(("replicated postings without the SOAR flag", unflagged));

    for (what, bytes) in cases {
      fs::write(&path, &bytes).unwrap();
      let loaded = std::panic::catch_unwind(|| AnnIndex::load(&path));
      match loaded {
        Ok(Err(err)) => assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{what}: {err}"),
        Ok(Ok(_)) => panic!("{what}: corrupt file loaded"),
        Err(_) => panic!("{what}: load panicked"),
      }
    }
    fs::write(&path, &good).unwrap();
    assert_eq!(
      AnnIndex::load(&path).unwrap().len(),
      n,
      "the unmodified file still loads"
    );
    let _ = fs::remove_file(&path);
  }
}
