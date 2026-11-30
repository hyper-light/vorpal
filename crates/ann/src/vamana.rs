//! Vamana graph construction + greedy beam search (§10.2's DiskANN family, in-memory form).
//!
//! Construction is the ParlayANN-style **deterministic batch-parallel** build (§5): insertion
//! order is a seeded shuffle processed in doubling-prefix rounds — within a round every point
//! beam-searches the *frozen* graph in parallel and proposes its pruned neighborhood, then
//! each target range (a disjoint slice of rows per task) applies its forward edges and its
//! back-edges in batch order — the same rows a sequential merge writes. Same inputs yield the
//! same graph at any thread count (bit-identical rebuild stays part of the acceptance bar);
//! doubling prefixes keep the early graph dense, so small corpora get the same connectivity a
//! serial insertion build produced.
//!
//! A round whose proposal and transpose slabs would outgrow [`ROUND_RAM_BUDGET`] streams them
//! through temp files instead (budget-sized proposal chunks, target-partitioned back-edges)
//! with the same frozen-graph searches and the same batch-order merges, so it builds the same
//! graph byte for byte.
//!
//! All distances run over the i8 [`QuantMatrix`] — exact integer dots, deterministic
//! everywhere — which is what turned a kernel-scale build from minutes into seconds.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::Rng;
use crate::qmatrix::QuantSpace;

pub(crate) struct Vamana {
  /// Out-neighbors as one fixed-capacity slab: node `i`'s row is
  /// `flat[i·cap .. i·cap + lens[i]]`. Never materialized as per-row vectors — the slab is
  /// the build form, the search form, and what the CSR save walks.
  pub flat: Vec<u32>,
  pub lens: Vec<u8>,
  pub cap: usize,
  pub medoid: u32,
  /// Pre-prune CSLS local-neighborhood mean cosine `r_T(x)` (Conneau et al., ICLR 2018)
  /// over the `CALIBRATION_K` closest pre-prune candidates discovered during the final
  /// refinement pass — zero extra distance evaluations, deterministic at any thread count.
  pub hubness: Vec<f32>,
}

/// Adjacency access for beam search: per-node lists during construction, CSR sections
/// (typically zero-copy mapped) after load, or co-located Starling records (`ANN8`).
pub(crate) enum Adjacency<'a> {
  Csr {
    offsets: &'a [u64],
    targets: &'a [u32],
  },
  /// Fixed-capacity rows in one contiguous slab — the under-construction form. One
  /// allocation for the whole graph instead of one `Vec` per row: traversal stops chasing
  /// millions of scattered heap pointers across as many heap pages (the fault profile's
  /// second spike, after the stamp churn).
  FlatCap {
    flat: &'a [u32],
    lens: &'a [u8],
    cap: usize,
  },
  /// Co-located Starling node records (`ANN8`): each node `u`'s `deg` neighbors sit inline
  /// immediately after its 6-word header + `code_words`-word 2-bit RaBitQ+ code.
  Starling {
    offsets: &'a [u64],
    blob: &'a [u32],
    code_words: usize,
  },
}

impl Adjacency<'_> {
  #[inline]
  pub fn is_empty(&self) -> bool {
    match self {
      Adjacency::Csr { offsets, .. } => offsets.len() <= 1,
      Adjacency::FlatCap { lens, .. } => lens.is_empty(),
      Adjacency::Starling { offsets, .. } => offsets.len() <= 1,
    }
  }

  #[inline]
  pub fn row(&self, u: u32) -> &[u32] {
    match self {
      Adjacency::Csr { offsets, targets } => {
        &targets[offsets[u as usize] as usize..offsets[u as usize + 1] as usize]
      }
      Adjacency::FlatCap { flat, lens, cap } => {
        let at = u as usize * cap;
        &flat[at..at + lens[u as usize] as usize]
      }
      Adjacency::Starling {
        offsets,
        blob,
        code_words,
      } => {
        let start = offsets[u as usize] as usize;
        let deg = blob[start + 5] as usize;
        let nb_start = start + 6 + *code_words;
        &blob[nb_start..nb_start + deg]
      }
    }
  }
}

pub(crate) struct BuildParams {
  pub r: usize,
  pub l_build: usize,
  pub alpha: f32,
  pub seed: u64,
}

/// A candidate node with its distance to the query.
pub(crate) type Scored = (u32, f32);

/// L1d-resident open-addressed hash table for beam-search visited tracking.
/// Replaces the `2 * n`-byte stamp array (320 MB across 18 build threads / 71 MB daemon
/// pool at 8.5M nodes) with a 16 KiB power-of-2 table (`4096 × u32`) that stays L1d-resident
/// and grows only when a search visits more than half the table.
pub(crate) struct VisitSet {
  table: Vec<u32>,
  shift: u32,
  len: usize,
}

impl VisitSet {
  const EMPTY: u32 = u32::MAX;
  /// 32-bit Fibonacci multiplicative hash constant (`floor(2^32 / phi)`).
  const HASH_MULT: u32 = 0x9E37_79B9;
  /// 4096 × 4 B = 16 KiB: fits within L1d cache while covering typical beam visits without
  /// rehashing.
  const INITIAL_CAP: usize = 4096;
  /// 16384 × 4 B = 64 KiB cap on retained pooled tables so an outlier wide-beam query never
  /// leaves subsequent searches spilling past L1d/L2.
  const RETAIN_MAX_CAP: usize = 16_384;

  pub fn new(n: usize) -> Self {
    #[cfg(test)]
    TABLES_ALLOCATED.with(|count| count.set(count.get() + 1));
    let cap = n.saturating_mul(2).clamp(64, Self::INITIAL_CAP).next_power_of_two();
    Self {
      table: vec![Self::EMPTY; cap],
      shift: 32 - cap.trailing_zeros(),
      len: 0,
    }
  }

  pub(crate) fn begin(&mut self) {
    if self.table.len() > Self::RETAIN_MAX_CAP {
      self.table.truncate(Self::INITIAL_CAP);
      self.table.shrink_to_fit();
      self.shift = 32 - Self::INITIAL_CAP.trailing_zeros();
      self.table.fill(Self::EMPTY);
      self.len = 0;
    } else if self.len > 0 {
      self.table.fill(Self::EMPTY);
      self.len = 0;
    }
  }

  #[inline]
  pub fn prefetch(&self, v: u32) {
    if self.table.len() > Self::INITIAL_CAP {
      let slot = (v.wrapping_mul(Self::HASH_MULT) >> self.shift) as usize;
      vorpal_mem::prefetch::prefetch_read(&self.table[slot] as *const u32 as *const u8);
    }
  }

  #[inline]
  pub(crate) fn seen(&mut self, v: u32) -> bool {
    debug_assert_ne!(v, Self::EMPTY, "node id collides with VisitSet empty sentinel");
    if self.len * 2 >= self.table.len() {
      self.grow();
    }
    let mask = self.table.len() - 1;
    let mut slot = (v.wrapping_mul(Self::HASH_MULT) >> self.shift) as usize;
    loop {
      let cur = self.table[slot];
      if cur == v {
        return true;
      }
      if cur == Self::EMPTY {
        self.table[slot] = v;
        self.len += 1;
        return false;
      }
      slot = (slot + 1) & mask;
    }
  }

  #[cold]
  #[inline(never)]
  fn grow(&mut self) {
    let new_cap = self.table.len() * 2;
    let new_shift = 32 - new_cap.trailing_zeros();
    let new_mask = new_cap - 1;
    let mut new_table = vec![Self::EMPTY; new_cap];
    for &v in &self.table {
      if v != Self::EMPTY {
        let mut slot = (v.wrapping_mul(Self::HASH_MULT) >> new_shift) as usize;
        while new_table[slot] != Self::EMPTY {
          slot = (slot + 1) & new_mask;
        }
        new_table[slot] = v;
      }
    }
    self.table = new_table;
    self.shift = new_shift;
  }
}

impl Default for VisitSet {
  fn default() -> Self {
    Self::new(Self::INITIAL_CAP)
  }
}

#[cfg(test)]
pub(crate) type VisitStamps = VisitSet;

#[cfg(test)]
thread_local! {
  /// `VisitSet` tables allocated on this thread, for tests that count allocations.
  static TABLES_ALLOCATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Bounded thread-safe pool of reusable [`VisitSet`] tables for concurrent `AnnIndex::search`
/// queries. Starts empty (0 bytes at open) and retains at most `max_pooled` L1d-sized tables.
pub(crate) struct VisitSetPool {
  pool: std::sync::Mutex<Vec<VisitSet>>,
  max_pooled: usize,
}

impl VisitSetPool {
  pub fn new() -> Self {
    Self::with_max_pooled(4)
  }

  pub fn with_max_pooled(max_pooled: usize) -> Self {
    Self {
      pool: std::sync::Mutex::new(Vec::new()),
      max_pooled: max_pooled.max(1),
    }
  }

  pub fn checkout(&self, n: usize) -> VisitSetGuard<'_> {
    let set = self
      .pool
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .pop()
      .unwrap_or_else(|| VisitSet::new(n));
    VisitSetGuard {
      pool: self,
      set: Some(set),
    }
  }
}

pub(crate) struct VisitSetGuard<'a> {
  pool: &'a VisitSetPool,
  set: Option<VisitSet>,
}

impl std::ops::Deref for VisitSetGuard<'_> {
  type Target = VisitSet;

  #[inline]
  fn deref(&self) -> &Self::Target {
    self.set.as_ref().expect("guard holds VisitSet until Drop")
  }
}

impl std::ops::DerefMut for VisitSetGuard<'_> {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    self.set.as_mut().expect("guard holds VisitSet until Drop")
  }
}

impl Drop for VisitSetGuard<'_> {
  fn drop(&mut self) {
    if let Some(set) = self.set.take() {
      let mut guard = self
        .pool
        .pool
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
      if guard.len() < self.pool.max_pooled && set.table.len() <= VisitSet::RETAIN_MAX_CAP {
        guard.push(set);
      }
    }
  }
}

/// Beam search from `medoid` over `graph`: expands the closest unexpanded beam entry until the
/// beam is exhausted, returning every visited node with its distance — the candidate pool for
/// pruning (build) and reranking (search).
///
/// The beam is a sorted array with inline expanded flags — total order `(distance, id)`, so
/// traversal is deterministic. A node ever admitted to the beam is stamped in `stamps`, which
/// is exactly what stops an evicted-then-rediscovered node from re-entering and looping.
/// Deterministic build instrumentation (VORPAL_PHASE_TRACE-gated): distance evaluations and
/// beam expansions are pure functions of (input, binary) under the deterministic build, so
/// two builds' counters are exactly comparable even when wall time drowns in machine noise.
pub(crate) static BUILD_DIST_EVALS: std::sync::atomic::AtomicU64 =
  std::sync::atomic::AtomicU64::new(0);
pub(crate) static BUILD_EXPANSIONS: std::sync::atomic::AtomicU64 =
  std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn counters_enabled() -> bool {
  static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
  *ON.get_or_init(|| std::env::var_os("VORPAL_PHASE_TRACE").is_some())
}

/// Every buffer one beam search touches: the sorted beam and its merge target (swapped per
/// expansion), the visited pool (the search's output), and the per-expansion admission
/// buffers. Reusing one across searches removes all heap traffic from the expansion loop.
#[derive(Default)]
pub(crate) struct BeamScratch {
  beam: Vec<(f32, u32, bool)>,
  beam_next: Vec<(f32, u32, bool)>,
  visited: Vec<Scored>,
  cand: Vec<(f32, u32)>,
  fresh: Vec<u32>,
}

/// Parameters controlling a greedy beam traversal.
pub(crate) struct BeamParams {
  pub medoid: u32,
  pub l: usize,
  pub stop_k: Option<usize>,
}

pub(crate) fn greedy_search(
  graph: &Adjacency<'_>,
  medoid: u32,
  l: usize,
  visited: &mut VisitSet,
  dist: impl Fn(u32) -> f32,
  dist4: impl Fn([u32; 4]) -> [f32; 4],
  prefetch: impl Fn(u32),
) -> Vec<Scored> {
  let mut scratch = BeamScratch::default();
  greedy_search_into(
    graph,
    BeamParams {
      medoid,
      l,
      stop_k: None,
    },
    visited,
    &mut scratch,
    dist,
    dist4,
    prefetch,
  );
  scratch.visited
}

/// Filtered Vamana beam search (Gollapudi et al., WWW 2023): traverses the full graph so
/// small-world connectivity is untouched (zero extra hops or distance evaluations), while
/// retaining the `collect_k` nearest scored candidates satisfying `admit(row_idx)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn greedy_search_filtered(
  graph: &Adjacency<'_>,
  medoid: u32,
  l: usize,
  collect_k: usize,
  stop_k: Option<usize>,
  stamps: &mut VisitSet,
  dist: impl Fn(u32) -> f32,
  dist4: impl Fn([u32; 4]) -> [f32; 4],
  prefetch: impl Fn(u32),
  admit: impl Fn(u32) -> bool,
) -> Vec<Scored> {
  if graph.is_empty() || collect_k == 0 {
    return Vec::new();
  }
  stamps.begin();
  stamps.seen(medoid);
  let medoid_d = dist(medoid);
  let mut beam: Vec<(f32, u32, bool)> = Vec::with_capacity(l + 1);
  beam.push((medoid_d, medoid, false));
  // Sorted ascending `(distance, id)` top-`collect_k` admitted candidates across ALL scored
  // neighbors (not merely expanded nodes) — zero extra distance calls!
  let mut accepted: Vec<(f32, u32)> = Vec::with_capacity(collect_k + 1);
  if admit(medoid) {
    accepted.push((medoid_d, medoid));
  }
  let mut cand: Vec<(f32, u32)> = Vec::with_capacity(64);
  let mut fresh: Vec<u32> = Vec::with_capacity(64);
  let patience = (l.max(2).ilog2() as usize) + 1;
  let mut stale = 0usize;
  let mut frontier = 0usize;
  while frontier < beam.len() {
    if beam[frontier].2 {
      frontier += 1;
      continue;
    }
    beam[frontier].2 = true;
    let (_, next, _) = beam[frontier];
    frontier += 1;
    let row = graph.row(next);
    cand.clear();
    fresh.clear();
    for (i, &nb) in row.iter().enumerate() {
      if let Some(&ahead) = row.get(i + 1) {
        stamps.prefetch(ahead);
      }
      if stamps.seen(nb) {
        continue;
      }
      prefetch(nb);
      fresh.push(nb);
    }
    let mut quads = fresh.chunks_exact(4);
    for quad in &mut quads {
      let ds = dist4([quad[0], quad[1], quad[2], quad[3]]);
      for k in 0..4 {
        cand.push((ds[k], quad[k]));
      }
    }
    for &nb in quads.remainder() {
      cand.push((dist(nb), nb));
    }
    if cand.is_empty() {
      if let Some(sk) = stop_k
        && frontier >= sk
        && accepted.len() >= collect_k
      {
        stale += 1;
        if stale >= patience {
          break;
        }
      }
      continue;
    }
    cand.sort_unstable_by(|a, b| (a.0, a.1).partial_cmp(&(b.0, b.1)).unwrap());
    // Harvest admitted candidates into top-`collect_k` `accepted` before truncating to `beam`.
    let mut improved_accepted = false;
    for &(cd, cv) in &cand {
      if !admit(cv) {
        continue;
      }
      if accepted.len() < collect_k || (cd, cv) < *accepted.last().unwrap() {
        let pos = accepted.partition_point(|&(ad, av)| (ad, av) < (cd, cv));
        if accepted.get(pos) != Some(&(cd, cv)) {
          accepted.insert(pos, (cd, cv));
          if accepted.len() > collect_k {
            accepted.pop();
          }
          if stop_k.is_some_and(|sk| pos < sk) {
            improved_accepted = true;
          }
        }
      }
    }
    let old = std::mem::replace(&mut beam, Vec::with_capacity(l + 1));
    let mut oi = 0usize;
    let mut ci = 0usize;
    let mut first_new: Option<usize> = None;
    while beam.len() < l && (oi < old.len() || ci < cand.len()) {
      let take_new = match (old.get(oi), cand.get(ci)) {
        (Some(&(od, ov, _)), Some(&(cd, cv))) => (cd, cv) < (od, ov),
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (None, None) => unreachable!(),
      };
      if take_new {
        if first_new.is_none() {
          first_new = Some(beam.len());
        }
        let (cd, cv) = cand[ci];
        beam.push((cd, cv, false));
        ci += 1;
      } else {
        beam.push(old[oi]);
        oi += 1;
      }
    }
    if let Some(at) = first_new
      && at < frontier
    {
      frontier = at;
    }
    if let Some(sk) = stop_k {
      if improved_accepted || first_new.is_some_and(|at| at < sk) {
        stale = 0;
      } else if frontier >= sk && accepted.len() >= collect_k {
        stale += 1;
        if stale >= patience {
          break;
        }
      }
    }
  }
  accepted.into_iter().map(|(d, i)| (i, d)).collect()
}

/// Adaptive patience early-stopping Vamana beam search (Wave C2): once the entire top-`stop_k`
/// prefix of the beam has been expanded (`frontier >= stop_k`), terminates early after
/// `floor(log2(l)) + 1` consecutive tail expansions that make zero improvement to the
/// top-`stop_k` prefix. Self-verified against exact oracle probes at index build time so
/// it activates ONLY when it preserves 100% of oracle recall on the corpus.
pub(crate) fn greedy_search_converged(
  graph: &Adjacency<'_>,
  params: BeamParams,
  visited: &mut VisitSet,
  dist: impl Fn(u32) -> f32,
  dist4: impl Fn([u32; 4]) -> [f32; 4],
  prefetch: impl Fn(u32),
) -> Vec<Scored> {
  let mut scratch = BeamScratch::default();
  greedy_search_into(
    graph,
    BeamParams {
      medoid: params.medoid,
      l: params.l,
      stop_k: params.stop_k.map(|k| k.clamp(1, params.l.max(1))),
    },
    visited,
    &mut scratch,
    dist,
    dist4,
    prefetch,
  );
  scratch.visited
}

/// The beam search proper; leaves every visited node with its distance in
/// `scratch.visited` (cleared on entry, so pooled scratch never leaks a prior search).
fn greedy_search_into(
  graph: &Adjacency<'_>,
  params: BeamParams,
  visit_set: &mut VisitSet,
  scratch: &mut BeamScratch,
  dist: impl Fn(u32) -> f32,
  dist4: impl Fn([u32; 4]) -> [f32; 4],
  prefetch: impl Fn(u32),
) {
  let BeamParams { medoid, l, stop_k } = params;
  let BeamScratch {
    beam,
    beam_next,
    visited,
    cand,
    fresh,
  } = scratch;
  beam.clear();
  visited.clear();
  if graph.is_empty() {
    return;
  }
  visit_set.begin();
  visit_set.seen(medoid);
  // (distance, id, expanded) — kept sorted ascending by (distance, id).
  beam.reserve(l + 1);
  beam_next.reserve(l + 1);
  visited.reserve(l * 3);
  beam.push((dist(medoid), medoid, false));

  // Structural small-world patience: floor(log2(l)) + 1 consecutive stale tail expansions.
  let patience = (l.max(2).ilog2() as usize) + 1;
  let mut stale = 0usize;

  let mut frontier = 0usize;
  while frontier < beam.len() {
    if beam[frontier].2 {
      frontier += 1;
      continue;
    }
    beam[frontier].2 = true;
    let (dist_next, next, _) = beam[frontier];
    frontier += 1;
    visited.push((next, dist_next));
    let row = graph.row(next);
    cand.clear();
    fresh.clear();
    cand.reserve(row.len());
    fresh.reserve(row.len());
    for (i, &nb) in row.iter().enumerate() {
      if let Some(&ahead) = row.get(i + 1) {
        visit_set.prefetch(ahead);
      }
      if visit_set.seen(nb) {
        continue;
      }
      prefetch(nb);
      fresh.push(nb);
    }
    // Quads through the interleaved kernel (four candidates' misses overlap), remainder
    // through the single-pair kernel — identical numbers either way, so batching is
    // invisible to output bytes (sha-pinned).
    let mut quads = fresh.chunks_exact(4);
    for quad in &mut quads {
      let ds = dist4([quad[0], quad[1], quad[2], quad[3]]);
      for k in 0..4 {
        cand.push((ds[k], quad[k]));
      }
    }
    for &nb in quads.remainder() {
      cand.push((dist(nb), nb));
    }
    if counters_enabled() {
      use std::sync::atomic::Ordering;
      BUILD_EXPANSIONS.fetch_add(1, Ordering::Relaxed);
      BUILD_DIST_EVALS.fetch_add(cand.len() as u64, Ordering::Relaxed);
    }
    if cand.is_empty() {
      if let Some(sk) = stop_k
        && frontier >= sk
      {
        stale += 1;
        if stale >= patience {
          break;
        }
      }
      continue;
    }
    // Batch admission: sort this expansion's candidates once and set_union-merge them into
    // the sorted beam in one pass — replacing up to R separate binary-search + O(beam)
    // memmove inserts. The result is the l smallest (distance, id) entries of
    // old-beam ∪ candidates, exactly what the sequential inserts produced (each sequential
    // insert kept the running l-minimum; admission or eviction order cannot change the
    // final set, and ties cannot exist — ids are unique).
    cand.sort_unstable_by(|a, b| (a.0, a.1).partial_cmp(&(b.0, b.1)).unwrap());
    beam_next.clear();
    let mut oi = 0usize;
    let mut ci = 0usize;
    let mut first_new: Option<usize> = None;
    while beam_next.len() < l {
      let take_new = match (beam.get(oi), cand.get(ci)) {
        (Some(&(od, ov, _)), Some(&(cd, cv))) => (cd, cv) < (od, ov),
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (None, None) => break,
      };
      if take_new {
        if first_new.is_none() {
          first_new = Some(beam_next.len());
        }
        let (cd, cv) = cand[ci];
        beam_next.push((cd, cv, false));
        ci += 1;
      } else {
        beam_next.push(beam[oi]);
        oi += 1;
      }
    }
    std::mem::swap(beam, beam_next);
    // A new entry landing before the cursor reopens the expanded prefix at its position.
    if let Some(at) = first_new
      && at < frontier
    {
      frontier = at;
    }
    if let Some(sk) = stop_k {
      if first_new.is_some_and(|at| at < sk) {
        stale = 0;
      } else if frontier >= sk {
        stale += 1;
        if stale >= patience {
          break;
        }
      }
    }
  }
}

/// Per-task build working set: L1d [`VisitSet`] plus every buffer the search → prune →
/// merge pipeline touches, so steady-state rounds allocate nothing per point.
#[derive(Default)]
struct BuildScratch {
  visited: VisitSet,
  beam: BeamScratch,
  candidates: Vec<Scored>,
  merged: Vec<u32>,
}

/// Build scratch reused across tasks and rounds, bounded by in-flight task count and dropped
/// with the build.
struct ScratchPool {
  free: std::sync::Mutex<Vec<BuildScratch>>,
}

impl ScratchPool {
  fn new() -> Self {
    Self {
      free: std::sync::Mutex::new(Vec::new()),
    }
  }

  fn checkout(&self) -> ScratchGuard<'_> {
    let scratch = self
      .free
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .pop()
      .unwrap_or_default();
    ScratchGuard {
      pool: self,
      scratch: Some(scratch),
    }
  }
}

/// Returns its scratch to the pool on drop, so rayon's per-split `for_each_init` state
/// flows back for the next round.
struct ScratchGuard<'a> {
  pool: &'a ScratchPool,
  /// `Some` from checkout until drop moves it back to the pool.
  scratch: Option<BuildScratch>,
}

impl ScratchGuard<'_> {
  fn scratch(&mut self) -> &mut BuildScratch {
    self.scratch.get_or_insert_with(BuildScratch::default)
  }
}

impl Drop for ScratchGuard<'_> {
  fn drop(&mut self) {
    if let Some(scratch) = self.scratch.take() {
      self
        .pool
        .free
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(scratch);
    }
  }
}

/// Storage reused across in-RAM rounds, grown to the largest one and released before a
/// streamed round or reachability repair. Proposal row `i` (`r` slots, `proposal_lens[i]`
/// live) belongs to `batch[i]`; `counts`/`cursors` are per-target and split by target range
/// like `flat`; `incoming[t]` holds target range `t`'s back-edge sources grouped by target, in
/// batch order.
#[derive(Default)]
struct RoundBuffers {
  proposals: Vec<u32>,
  proposal_lens: Vec<u8>,
  proposal_hub: Vec<f32>,
  counts: Vec<u32>,
  cursors: Vec<u32>,
  incoming: Vec<Vec<u32>>,
}

/// Transient bytes one round may hold for its proposals and back-edge transpose. A round whose
/// in-RAM slabs would exceed it streams through spill files instead, holding about this much
/// per phase. Streamed or not, every round searches the frozen graph and merges back-edges in
/// batch order, so the budget moves memory and I/O, never the built graph.
const ROUND_RAM_BUDGET: usize = 64 << 20;

/// Per-row bytes of an in-RAM round: the proposal row, its length and hubness, and the row's
/// share of the back-edge transpose.
fn in_ram_row_bytes(r: usize) -> usize {
  2 * r * size_of::<u32>() + size_of::<u8>() + size_of::<f32>()
}

/// Per-row bytes a streamed round holds in either phase: a chunk row's proposal slot (`r`
/// words, length, hubness) plus its spill records (forward `id, len, row, hub` = `r + 3` words,
/// back-edge pairs = `2r` words), which also covers a partition row's records plus its grouped
/// back-edge sources.
fn spill_row_bytes(r: usize) -> usize {
  (4 * r + 3) * size_of::<u32>() + size_of::<u8>() + size_of::<f32>()
}

/// The points one round re-searches, in batch order: a slice of the insertion order, or every
/// row (refinement), which a streamed round never materializes as an `n`-long id list.
#[derive(Clone, Copy)]
enum Batch<'a> {
  Ids(&'a [u32]),
  AllRows(usize),
}

impl<'a> Batch<'a> {
  fn len(self) -> usize {
    match self {
      Batch::Ids(ids) => ids.len(),
      Batch::AllRows(n) => n,
    }
  }

  /// The ids at batch positions `range`: borrowed from the order, or written into `buf`.
  fn ids<'b>(self, range: std::ops::Range<usize>, buf: &'b mut Vec<u32>) -> &'b [u32]
  where
    'a: 'b,
  {
    match self {
      Batch::Ids(ids) => &ids[range],
      Batch::AllRows(_) => {
        buf.clear();
        buf.extend(range.start as u32..range.end as u32);
        buf
      }
    }
  }
}

/// One round's output as a target range consumes it: the forward rows of the batch points the
/// range owns, and every back-edge `(target, source)` in batch order.
trait RoundEdges: Sync {
  /// Calls `f(local, row, hub)` for each batch point in `[lo, lo + span)`.
  fn for_each_forward(&self, lo: usize, span: usize, f: impl FnMut(usize, &[u32], f32));
  /// Calls `f(target, source)` for every back-edge, sources in batch order.
  fn for_each_back_edge(&self, f: impl FnMut(u32, u32));
}

/// Read-only view of one round's proposals, in batch order.
struct Proposals<'a> {
  batch: &'a [u32],
  rows: &'a [u32],
  lens: &'a [u8],
  hub: &'a [f32],
  r: usize,
}

impl Proposals<'_> {
  #[inline]
  fn row(&self, i: usize) -> &[u32] {
    let at = i * self.r;
    &self.rows[at..at + self.lens[i] as usize]
  }
}

impl RoundEdges for Proposals<'_> {
  fn for_each_forward(&self, lo: usize, span: usize, mut f: impl FnMut(usize, &[u32], f32)) {
    for (i, &p) in self.batch.iter().enumerate() {
      let local = (p as usize).wrapping_sub(lo);
      if local < span {
        f(local, self.row(i), self.hub[i]);
      }
    }
  }

  fn for_each_back_edge(&self, mut f: impl FnMut(u32, u32)) {
    for (i, &p) in self.batch.iter().enumerate() {
      for &b in self.row(i) {
        f(b, p);
      }
    }
  }
}

/// One target partition of a streamed round, read back from its spill files: forward records
/// `[id, len, row[len], hub?]` of the batch points it owns and back-edge pairs
/// `[target, source]`, both in batch order.
struct SpilledEdges<'a> {
  forward: &'a [u32],
  back: &'a [u32],
  hub: bool,
}

impl<'a> SpilledEdges<'a> {
  /// Accepts a partition only if every forward record names a row in `rows` and carries at
  /// most `r` neighbors below `n`, and every back-edge targets `rows` from a source below `n`.
  fn parse(
    forward: &'a [u32],
    back: &'a [u32],
    hub: bool,
    rows: std::ops::Range<usize>,
    r: usize,
    n: usize,
  ) -> io::Result<Self> {
    let corrupt = || io::Error::new(io::ErrorKind::InvalidData, "vamana round spill is corrupt");
    let mut at = 0usize;
    while at < forward.len() {
      let (Some(&p), Some(&len)) = (forward.get(at), forward.get(at + 1)) else {
        return Err(corrupt());
      };
      let len = len as usize;
      let end = at + 2 + len + usize::from(hub);
      let Some(row) = forward.get(at + 2..at + 2 + len) else {
        return Err(corrupt());
      };
      if !rows.contains(&(p as usize))
        || len > r
        || end > forward.len()
        || row.iter().any(|&v| v as usize >= n)
      {
        return Err(corrupt());
      }
      at = end;
    }
    if !back.len().is_multiple_of(2)
      || back
        .chunks_exact(2)
        .any(|pair| !rows.contains(&(pair[0] as usize)) || pair[1] as usize >= n)
    {
      return Err(corrupt());
    }
    Ok(Self { forward, back, hub })
  }
}

impl RoundEdges for SpilledEdges<'_> {
  fn for_each_forward(&self, lo: usize, span: usize, mut f: impl FnMut(usize, &[u32], f32)) {
    let mut at = 0usize;
    while at < self.forward.len() {
      let p = self.forward[at] as usize;
      let len = self.forward[at + 1] as usize;
      let row = &self.forward[at + 2..at + 2 + len];
      let hub = if self.hub {
        f32::from_bits(self.forward[at + 2 + len])
      } else {
        0.0
      };
      at += 2 + len + usize::from(self.hub);
      let local = p.wrapping_sub(lo);
      if local < span {
        f(local, row, hub);
      }
    }
  }

  fn for_each_back_edge(&self, mut f: impl FnMut(u32, u32)) {
    for pair in self.back.chunks_exact(2) {
      f(pair[0], pair[1]);
    }
  }
}

const SPILL_DIR_PREFIX: &str = "vorpal-vamana-round-";
static SPILL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A streamed round's spill directory under the system temp dir, removed with its contents on
/// drop: after the round, on an I/O error, or on unwind.
struct SpillDir {
  path: PathBuf,
}

impl SpillDir {
  fn create() -> io::Result<Self> {
    reclaim_orphaned_spill_dirs(&std::env::temp_dir());
    loop {
      let seq = SPILL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
      let path = std::env::temp_dir().join(format!("{SPILL_DIR_PREFIX}{}-{seq}", std::process::id()));
      match fs::create_dir(&path) {
        Ok(()) => return Ok(Self { path }),
        // Left by a crashed process that had this pid: take the next name.
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
        Err(err) => return Err(err),
      }
    }
  }
}

impl Drop for SpillDir {
  fn drop(&mut self) {
    // Drop cannot report; a failed removal leaves only a stale temp dir.
    let _ = fs::remove_dir_all(&self.path);
  }
}

/// Remove `vorpal-vamana-round-<pid>-<seq>` dirs under `temp` whose `<pid>` is no longer
/// running: a SIGKILL (OOM kill, `kill -9`, CI timeout) skips [`SpillDir`]'s drop. Dirs of
/// live processes, including this one, are left alone; removal failures are ignored because
/// the next round retries them.
fn reclaim_orphaned_spill_dirs(temp: &Path) {
  let Ok(entries) = fs::read_dir(temp) else {
    return;
  };
  let own = std::process::id();
  for entry in entries.flatten() {
    let name = entry.file_name();
    let owner = name
      .to_str()
      .and_then(|name| name.strip_prefix(SPILL_DIR_PREFIX))
      .and_then(|rest| rest.split_once('-'))
      .filter(|(_, seq)| seq.parse::<u64>().is_ok())
      .and_then(|(pid, _)| pid.parse::<u32>().ok());
    if let Some(pid) = owner
      && pid != own
      && !process_alive(pid)
    {
      let _ = fs::remove_dir_all(entry.path());
    }
  }
}

/// Whether `pid` names a running process. `kill(pid, 0)` delivers no signal and fails with
/// `ESRCH` only when no such process exists (POSIX `kill(2)`); `EPERM` means it exists under
/// another user. Unknown platforms report every pid alive, so nothing is reclaimed.
#[cfg(unix)]
pub(crate) fn process_alive(pid: u32) -> bool {
  /// `ESRCH` from `<sys/errno.h>` (macOS) and `<asm-generic/errno-base.h>` (Linux).
  const ESRCH: i32 = 3;
  unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
  }
  let Ok(pid) = i32::try_from(pid) else {
    return true;
  };
  if pid <= 0 {
    return true;
  }
  // SAFETY: signal 0 performs only the existence and permission check.
  let rc = unsafe { kill(pid, 0) };
  rc == 0 || io::Error::last_os_error().raw_os_error() != Some(ESRCH)
}

#[cfg(not(unix))]
pub(crate) fn process_alive(_pid: u32) -> bool {
  true
}

/// One target partition's spill files and how many words each holds.
struct PartitionSpill {
  forward: PathBuf,
  back: PathBuf,
  forward_words: usize,
  back_words: usize,
}

impl PartitionSpill {
  fn new(dir: &Path, q: usize) -> Self {
    Self {
      forward: dir.join(format!("forward-{q}.bin")),
      back: dir.join(format!("back-{q}.bin")),
      forward_words: 0,
      back_words: 0,
    }
  }

  /// Appends partition `q`'s buffer from every task, in task order (= batch order).
  fn append(&mut self, tasks: &[SpillBuffers], q: usize) -> io::Result<()> {
    self.forward_words += append_words(&self.forward, tasks.iter().map(|t| t.forward[q].as_slice()))?;
    self.back_words += append_words(&self.back, tasks.iter().map(|t| t.back[q].as_slice()))?;
    Ok(())
  }

  /// Reads both files back into `forward` / `back` and unlinks them.
  fn take(&self, forward: &mut Vec<u32>, back: &mut Vec<u32>) -> io::Result<()> {
    read_words(&self.forward, self.forward_words, forward)?;
    read_words(&self.back, self.back_words, back)
  }
}

/// Appends the non-empty `parts` to the file at `path`, creating it on the first one; returns
/// the words written. The file stays closed between chunks, so open descriptors never exceed
/// the writing threads.
fn append_words<'w>(path: &Path, parts: impl Iterator<Item = &'w [u32]>) -> io::Result<usize> {
  let mut parts = parts.filter(|words| !words.is_empty()).peekable();
  if parts.peek().is_none() {
    return Ok(0);
  }
  let mut file = OpenOptions::new().create(true).append(true).open(path)?;
  let mut written = 0usize;
  for words in parts {
    file.write_all(bytemuck::cast_slice(words))?;
    written += words.len();
  }
  Ok(written)
}

/// Reads the `words`-long file at `path` into `out` and unlinks it; a file never written
/// (`words == 0`) leaves `out` empty.
fn read_words(path: &Path, words: usize, out: &mut Vec<u32>) -> io::Result<()> {
  out.clear();
  if words == 0 {
    return Ok(());
  }
  let mut file = File::open(path)?;
  if file.metadata()?.len() != (words * size_of::<u32>()) as u64 {
    return Err(io::Error::new(
      io::ErrorKind::InvalidData,
      "vamana round spill has the wrong length",
    ));
  }
  out.resize(words, 0);
  file.read_exact(bytemuck::cast_slice_mut(out.as_mut_slice()))?;
  drop(file);
  fs::remove_file(path)
}

/// One distribution task's spill records for the current chunk, per target partition.
struct SpillBuffers {
  forward: Vec<Vec<u32>>,
  back: Vec<Vec<u32>>,
}

impl SpillBuffers {
  fn new(partitions: usize) -> Self {
    Self {
      forward: vec![Vec::new(); partitions],
      back: vec![Vec::new(); partitions],
    }
  }

  /// Files `round`'s forward rows under their own rows' partitions and its back-edges under
  /// their targets' partitions, in batch order.
  fn distribute(&mut self, round: &Proposals<'_>, part_width: usize, capture_hubness: bool) {
    for (i, &p) in round.batch.iter().enumerate() {
      let row = round.row(i);
      let forward = &mut self.forward[p as usize / part_width];
      forward.extend_from_slice(&[p, row.len() as u32]);
      forward.extend_from_slice(row);
      if capture_hubness {
        forward.push(round.hub[i].to_bits());
      }
      for &b in row {
        self.back[b as usize / part_width].extend_from_slice(&[b, p]);
      }
    }
  }

  /// Frees every buffer once its chunk is on disk. Keeping capacity would not stay bounded: a
  /// refinement chunk's forward records all land in one or two partitions, so per-partition
  /// capacity retained across chunks would add up to a whole round's records.
  fn release(&mut self) {
    self
      .forward
      .iter_mut()
      .chain(&mut self.back)
      .for_each(|buffer| *buffer = Vec::new());
  }
}

/// Parameters controlling one bulk-synchronous insertion or refinement round.
struct RoundSpec<'a> {
  params: &'a BuildParams,
  l_search: usize,
  alpha: f32,
  medoid: u32,
  include_existing: bool,
}

/// Mutable graph slab updated in place during a build round.
struct GraphSlab<'a> {
  flat: &'a mut [u32],
  lens: &'a mut [u8],
  hubness_out: Option<&'a mut [f32]>,
}

/// Per-range scratch slices for counting-scatter back-edge transpose.
struct RangeTranspose<'a> {
  counts: &'a mut [u32],
  cursors: &'a mut [u32],
  incoming: &'a mut Vec<u32>,
}

/// Transpose scratch for a span of target rows: per-target counts and cursors (at least the
/// span long), and one incoming-source buffer per merge range.
struct TransposeBuffers<'a> {
  counts: &'a mut [u32],
  cursors: &'a mut [u32],
  incoming: &'a mut [Vec<u32>],
}

/// One round's proposal slots, in batch order: row `i` (`r` slots, `lens[i]` live) and
/// `hub[i]` belong to batch point `i`.
struct ProposalSlab<'a> {
  rows: &'a mut [u32],
  lens: &'a mut [u8],
  hub: &'a mut [f32],
}

/// Every point of `ids` beam-searches the frozen `graph` in parallel and robust-prunes what it
/// visited (plus its current out-edges when refining) into its slab row.
fn propose_rows<M: QuantSpace>(
  matrix: &M,
  spec: &RoundSpec<'_>,
  graph: &Adjacency<'_>,
  pool: &ScratchPool,
  ids: &[u32],
  capture_hubness: bool,
  slab: ProposalSlab<'_>,
) {
  let params = spec.params;
  slab
    .rows
    .par_chunks_mut(params.r)
    .zip(slab.lens.par_iter_mut())
    .zip(slab.hub.par_iter_mut())
    .zip(ids.par_iter())
    .for_each_init(
      || pool.checkout(),
      |guard, (((row, len), hub), &p)| {
        let s = guard.scratch();
        greedy_search_into(
          graph,
          BeamParams {
            medoid: spec.medoid,
            l: spec.l_search,
            stop_k: None,
          },
          &mut s.visited,
          &mut s.beam,
          |x| matrix.dist_sq(x, p),
          |xs| matrix.dist_sq_x4(xs, p),
          |x| matrix.prefetch_row(x),
        );
        s.candidates.clear();
        s.candidates
          .extend(s.beam.visited.iter().copied().filter(|&(v, _)| v != p));
        if spec.include_existing {
          for &v in graph.row(p) {
            s.candidates.push((v, matrix.dist_sq(v, p)));
          }
        }
        let (kept, rt) = robust_prune(
          matrix,
          &mut s.candidates,
          spec.alpha,
          params.l_build,
          capture_hubness,
          row,
        );
        *len = kept as u8;
        *hub = rt;
      },
    );
}

/// Merges one round into `rows`, split into `width`-row target ranges merged in parallel.
fn merge_ranges<M: QuantSpace>(
  matrix: &M,
  spec: &RoundSpec<'_>,
  rows: RangeRows<'_>,
  width: usize,
  bufs: TransposeBuffers<'_>,
  round: &impl RoundEdges,
  pool: &ScratchPool,
) {
  let RangeRows {
    lo,
    flat,
    lens,
    hubness,
  } = rows;
  let span = lens.len();
  let hub_ranges: Vec<Option<&mut [f32]>> = match hubness {
    Some(hubs) => hubs.chunks_mut(width).map(Some).collect(),
    None => (0..span.div_ceil(width)).map(|_| None).collect(),
  };
  flat
    .par_chunks_mut(width * spec.params.r)
    .zip(lens.par_chunks_mut(width))
    .zip(bufs.counts[..span].par_chunks_mut(width))
    .zip(bufs.cursors[..span].par_chunks_mut(width))
    .zip(bufs.incoming.par_iter_mut())
    .zip(hub_ranges.into_par_iter())
    .enumerate()
    .for_each(|(t, (((((flat, lens), counts), cursors), incoming), hubness))| {
      merge_range(
        matrix,
        spec,
        RangeRows {
          lo: lo + t * width,
          flat,
          lens,
          hubness,
        },
        RangeTranspose {
          counts,
          cursors,
          incoming,
        },
        round,
        pool,
      );
    });
}

/// One bulk-synchronous insertion round: every point in `batch` searches the FROZEN graph
/// and proposes its pruned out-neighborhood into a batch-order slab; then each target range
/// (one disjoint slice of rows per task) swaps in its points' forward edges, transposes the
/// back-edges aimed at it by counting scatter in batch order, and merge-prunes each touched
/// target once. Proposals are a pure function of the graph state at round start and every
/// row is written by exactly one range in the serial order, so thread count cannot change
/// the outcome. With `include_existing`, a point's current out-edges join its candidate
/// pool — the refinement pass's guarantee that re-pruning never silently drops an edge the
/// fresh search missed.
fn run_round<M: QuantSpace>(
  matrix: &M,
  spec: &RoundSpec<'_>,
  slab: GraphSlab<'_>,
  bufs: &mut RoundBuffers,
  pool: &ScratchPool,
  batch: &[u32],
) {
  let GraphSlab {
    flat,
    lens,
    hubness_out,
  } = slab;
  let params = spec.params;
  let n = lens.len();
  let r = params.r;
  if n == 0 || r == 0 || batch.is_empty() {
    return;
  }
  let capture_hubness = hubness_out.is_some();
  let RoundBuffers {
    proposals,
    proposal_lens,
    proposal_hub,
    counts,
    cursors,
    incoming,
  } = bufs;
  proposals.clear();
  proposals.resize(batch.len() * r, 0);
  proposal_lens.clear();
  proposal_lens.resize(batch.len(), 0);
  proposal_hub.clear();
  proposal_hub.resize(batch.len(), 0.0);
  {
    let graph = Adjacency::FlatCap {
      flat: &*flat,
      lens: &*lens,
      cap: r,
    };
    propose_rows(
      matrix,
      spec,
      &graph,
      pool,
      batch,
      capture_hubness,
      ProposalSlab {
        rows: proposals,
        lens: proposal_lens,
        hub: proposal_hub,
      },
    );
  }
  let round = Proposals {
    batch,
    rows: proposals,
    lens: proposal_lens,
    hub: proposal_hub,
    r,
  };
  let width = n.div_ceil(rayon::current_num_threads().max(1));
  counts.resize(n, 0);
  cursors.resize(n, 0);
  incoming.resize_with(n.div_ceil(width), Vec::new);
  merge_ranges(
    matrix,
    spec,
    RangeRows {
      lo: 0,
      flat,
      lens,
      hubness: hubness_out,
    },
    width,
    TransposeBuffers {
      counts,
      cursors,
      incoming,
    },
    &round,
    pool,
  );
}

/// [`run_round`] for a round too large to hold in RAM: the same frozen-graph proposals and the
/// same row writes in the same order, with its transient state bounded by `budget`.
///
/// Pass A proposes the batch in `budget`-sized chunks and spills every proposal twice,
/// appending in batch order: as a forward record into its own row's target partition, and as
/// back-edge pairs into each target's partition. Pass B then reads the partitions back in
/// ascending order (unlinking each), and merges each through the same range merge as the
/// in-RAM round, so every row receives the same forward row and the same back-edge sources in
/// the same order.
fn run_round_streaming<M: QuantSpace>(
  matrix: &M,
  spec: &RoundSpec<'_>,
  slab: GraphSlab<'_>,
  pool: &ScratchPool,
  batch: Batch<'_>,
  budget: usize,
) -> io::Result<()> {
  let GraphSlab {
    flat,
    lens,
    hubness_out,
  } = slab;
  let r = spec.params.r;
  let n = lens.len();
  if n == 0 || r == 0 || batch.len() == 0 {
    return Ok(());
  }
  let phase_t0 = std::time::Instant::now();
  let capture_hubness = hubness_out.is_some();
  let threads = rayon::current_num_threads().max(1);
  let row_bytes = spill_row_bytes(r);
  let chunk_rows = (budget / row_bytes).max(1);
  let partitions = batch
    .len()
    .saturating_mul(row_bytes)
    .div_ceil(budget.max(1))
    .clamp(1, n);
  let part_width = n.div_ceil(partitions);
  let dir = SpillDir::create()?;
  let mut spills: Vec<PartitionSpill> = (0..n.div_ceil(part_width))
    .map(|q| PartitionSpill::new(&dir.path, q))
    .collect();

  {
    let graph = Adjacency::FlatCap {
      flat: &*flat,
      lens: &*lens,
      cap: r,
    };
    let mut rows: Vec<u32> = Vec::new();
    let mut row_lens: Vec<u8> = Vec::new();
    let mut hubs: Vec<f32> = Vec::new();
    let mut ids_buf: Vec<u32> = Vec::new();
    let mut tasks: Vec<SpillBuffers> = (0..threads).map(|_| SpillBuffers::new(spills.len())).collect();
    let mut start = 0usize;
    while start < batch.len() {
      let end = (start + chunk_rows).min(batch.len());
      let ids = batch.ids(start..end, &mut ids_buf);
      rows.clear();
      rows.resize(ids.len() * r, 0);
      row_lens.clear();
      row_lens.resize(ids.len(), 0);
      hubs.clear();
      hubs.resize(ids.len(), 0.0);
      propose_rows(
        matrix,
        spec,
        &graph,
        pool,
        ids,
        capture_hubness,
        ProposalSlab {
          rows: &mut rows,
          lens: &mut row_lens,
          hub: &mut hubs,
        },
      );
      let per_task = ids.len().div_ceil(tasks.len());
      ids
        .par_chunks(per_task)
        .zip(rows.par_chunks(per_task * r))
        .zip(row_lens.par_chunks(per_task))
        .zip(hubs.par_chunks(per_task))
        .zip(tasks.par_iter_mut())
        .for_each(|((((ids, rows), lens), hub), out)| {
          out.distribute(
            &Proposals {
              batch: ids,
              rows,
              lens,
              hub,
              r,
            },
            part_width,
            capture_hubness,
          );
        });
      spills
        .par_iter_mut()
        .enumerate()
        .try_for_each(|(q, spill)| spill.append(&tasks, q))?;
      tasks.par_iter_mut().for_each(SpillBuffers::release);
      start = end;
    }
  }

  let spilled_words: usize = spills.iter().map(|s| s.forward_words + s.back_words).sum();
  let sub_width = part_width.div_ceil(threads);
  let mut counts = vec![0u32; part_width];
  let mut cursors = vec![0u32; part_width];
  let mut incoming: Vec<Vec<u32>> = (0..part_width.div_ceil(sub_width)).map(|_| Vec::new()).collect();
  let mut forward: Vec<u32> = Vec::new();
  let mut back: Vec<u32> = Vec::new();
  let mut flat_rest: &mut [u32] = flat;
  let mut lens_rest: &mut [u8] = lens;
  let mut hub_rest = hubness_out;
  for (q, spill) in spills.iter().enumerate() {
    let lo = q * part_width;
    let span = part_width.min(n - lo);
    spill.take(&mut forward, &mut back)?;
    let edges = SpilledEdges::parse(&forward, &back, capture_hubness, lo..lo + span, r, n)?;
    let (flat_q, rest) = std::mem::take(&mut flat_rest).split_at_mut(span * r);
    flat_rest = rest;
    let (lens_q, rest) = std::mem::take(&mut lens_rest).split_at_mut(span);
    lens_rest = rest;
    let hub_q = match hub_rest.take() {
      Some(hubs) => {
        let (hub_q, rest) = hubs.split_at_mut(span);
        hub_rest = Some(rest);
        Some(hub_q)
      }
      None => None,
    };
    merge_ranges(
      matrix,
      spec,
      RangeRows {
        lo,
        flat: flat_q,
        lens: lens_q,
        hubness: hub_q,
      },
      sub_width,
      TransposeBuffers {
        counts: &mut counts,
        cursors: &mut cursors,
        incoming: &mut incoming,
      },
      &edges,
      pool,
    );
  }
  if counters_enabled() {
    crate::trace(&format!(
      "vamana: streamed round of {} rows: {} partitions, {} MiB spilled, {:?}",
      batch.len(),
      spills.len(),
      (spilled_words * size_of::<u32>()) >> 20,
      phase_t0.elapsed(),
    ));
  }
  Ok(())
}

/// The rows `[lo, lo + lens.len())` of the graph, owned by one merge task.
struct RangeRows<'a> {
  lo: usize,
  flat: &'a mut [u32],
  lens: &'a mut [u8],
  hubness: Option<&'a mut [f32]>,
}

/// Apply one round to the target range `rows`: forward edges of the batch points it owns,
/// then every back-edge aimed into it (sources in batch order, exactly the serial transpose's
/// order), merged into each touched row and α-pruned when it overflows `r`. Reads only its own
/// rows plus the immutable round output and matrix.
fn merge_range<M: QuantSpace>(
  matrix: &M,
  spec: &RoundSpec<'_>,
  rows: RangeRows<'_>,
  transpose: RangeTranspose<'_>,
  round: &impl RoundEdges,
  pool: &ScratchPool,
) {
  let RangeRows {
    lo,
    flat,
    lens,
    mut hubness,
  } = rows;
  let RangeTranspose {
    counts,
    cursors,
    incoming,
  } = transpose;
  let params = spec.params;
  let alpha = spec.alpha;
  let r = params.r;
  let span = lens.len();
  round.for_each_forward(lo, span, |local, proposal, hub| {
    flat[local * r..local * r + proposal.len()].copy_from_slice(proposal);
    lens[local] = proposal.len() as u8;
    if let Some(hubs) = hubness.as_deref_mut() {
      hubs[local] = hub;
    }
  });
  counts.fill(0);
  round.for_each_back_edge(|b, _| {
    let local = (b as usize).wrapping_sub(lo);
    if local < span {
      counts[local] += 1;
    }
  });
  let mut total = 0u32;
  for (cursor, &count) in cursors.iter_mut().zip(counts.iter()) {
    *cursor = total;
    total += count;
  }
  incoming.clear();
  incoming.resize(total as usize, 0);
  round.for_each_back_edge(|b, p| {
    let local = (b as usize).wrapping_sub(lo);
    if local < span {
      incoming[cursors[local] as usize] = p;
      cursors[local] += 1;
    }
  });
  let mut guard = pool.checkout();
  let BuildScratch {
    candidates, merged, ..
  } = guard.scratch();
  for local in 0..span {
    let count = counts[local] as usize;
    if count == 0 {
      continue;
    }
    let end = cursors[local] as usize;
    let at = local * r;
    let row_len = lens[local] as usize;
    merged.clear();
    merged.extend_from_slice(&flat[at..at + row_len]);
    // Sources are distinct (each batch point proposes a row at most once), so membership
    // only needs checking against the row as it stood.
    for &p in &incoming[end - count..end] {
      if !flat[at..at + row_len].contains(&p) {
        merged.push(p);
      }
    }
    if merged.len() > r {
      let b = (lo + local) as u32;
      candidates.clear();
      candidates.extend(merged.iter().map(|&v| (v, matrix.dist_sq(b, v))));
      let (kept, _) = robust_prune(
        matrix,
        candidates,
        alpha,
        params.l_build,
        false,
        &mut flat[at..at + r],
      );
      lens[local] = kept as u8;
    } else {
      flat[at..at + merged.len()].copy_from_slice(merged);
      lens[local] = merged.len() as u8;
    }
  }
}

impl Vamana {
  /// Builds the graph, streaming rounds above [`ROUND_RAM_BUDGET`] through temp files. If a
  /// spill fails (temp dir unwritable, disk full, I/O error) the build reruns with every round
  /// in RAM, which yields the same graph.
  pub fn build<M: QuantSpace>(matrix: &M, params: &BuildParams) -> Self {
    match Self::build_with_round_budget(matrix, params, ROUND_RAM_BUDGET) {
      Ok((vamana, _)) => vamana,
      Err(err) => {
        crate::trace(&format!(
          "vamana: round spill failed ({err}); rebuilding with every round in RAM"
        ));
        let Ok(vamana) = Self::build_rounds(matrix, params, |spec, slab, batch, pool, bufs| {
          let mut ids = Vec::new();
          run_round(matrix, spec, slab, bufs, pool, batch.ids(0..batch.len(), &mut ids));
          Ok::<(), std::convert::Infallible>(())
        });
        vamana
      }
    }
  }

  /// [`Vamana::build`] with rounds whose in-RAM state would exceed `budget` bytes streamed
  /// through temp files; also returns how many rounds streamed.
  fn build_with_round_budget<M: QuantSpace>(
    matrix: &M,
    params: &BuildParams,
    budget: usize,
  ) -> io::Result<(Self, usize)> {
    let stream_rows = budget / in_ram_row_bytes(params.r);
    let mut streamed = 0usize;
    let vamana = Self::build_rounds(matrix, params, |spec, slab, batch, pool, bufs| {
      if batch.len() > stream_rows {
        *bufs = RoundBuffers::default();
        streamed += 1;
        run_round_streaming(matrix, spec, slab, pool, batch, budget)
      } else {
        let mut ids = Vec::new();
        run_round(matrix, spec, slab, bufs, pool, batch.ids(0..batch.len(), &mut ids));
        Ok(())
      }
    })?;
    Ok((vamana, streamed))
  }

  /// The build proper; `run` executes each insertion and refinement round.
  fn build_rounds<M: QuantSpace, E>(
    matrix: &M,
    params: &BuildParams,
    mut run: impl FnMut(
      &RoundSpec<'_>,
      GraphSlab<'_>,
      Batch<'_>,
      &ScratchPool,
      &mut RoundBuffers,
    ) -> Result<(), E>,
  ) -> Result<Self, E> {
    let n = matrix.len();
    if n == 0 {
      return Ok(Self {
        flat: Vec::new(),
        lens: Vec::new(),
        cap: params.r,
        medoid: 0,
        hubness: Vec::new(),
      });
    }

    // Approximate medoid: the point closest to the (dequantized) centroid.
    let medoid = matrix.approx_medoid();

    // The under-construction graph is one contiguous slab of fixed-capacity rows (`r`
    // slots + a length byte per node): the per-row `Vec` form cost one heap allocation per
    // node, re-cloned on every swap-in, and scattered traversal over ~n heap pages.
    let mut flat: Vec<u32> = vec![0; n * params.r];
    let mut lens: Vec<u8> = vec![0; n];
    let mut hubness: Vec<f32> = vec![0.0; n];

    // Seeded random insertion order, processed in doubling-prefix rounds. One α pass:
    // DiskANN's classic build runs α=1 then α>1, but the α=1 pass exists to refine reach
    // that the downstream exact rerank + rank fusion do not depend on — dropping it halves
    // build cost with no observed change in fused search output (kernel-scale battery).
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut rng = Rng::new(params.seed);
    for i in (1..n).rev() {
      order.swap(i, rng.below(i + 1));
    }
    if counters_enabled() {
      use std::sync::atomic::Ordering;
      BUILD_DIST_EVALS.store(0, Ordering::Relaxed);
      BUILD_EXPANSIONS.store(0, Ordering::Relaxed);
    }
    let pool = ScratchPool::new();
    {
      // Released at the end of this block, before reachability repair, so the proposal and
      // transpose slabs never stack on the repair or save phases' peak.
      let mut bufs = RoundBuffers::default();
      let mut start = 0usize;
      let mut round = 1usize;
      // Substrate width experiments (2/3·l_build, with one and two refinement passes)
      // were gated and REJECTED — the insertion pass's fidelity is load-bearing; see
      // docs/wip/ANN_FRONTIER.md. Insertion and refinement both run at full l_build.
      let insert_spec = RoundSpec {
        params,
        l_search: params.l_build,
        alpha: params.alpha,
        medoid,
        include_existing: false,
      };
      let phase_t0 = std::time::Instant::now();
      while start < n {
        run(
          &insert_spec,
          GraphSlab {
            flat: &mut flat,
            lens: &mut lens,
            hubness_out: None,
          },
          Batch::Ids(&order[start..(start + round).min(n)]),
          &pool,
          &mut bufs,
        )?;
        start += round;
        round *= 2;
      }
      drop(order);
      if counters_enabled() {
        crate::trace(&format!("vamana: insertion rounds {:?}", phase_t0.elapsed()));
      }
      const REFINEMENT_PASSES: usize = 2;
      let refine_spec = RoundSpec {
        params,
        l_search: params.l_build,
        alpha: params.alpha,
        medoid,
        include_existing: true,
      };
      for pass in 0..REFINEMENT_PASSES {
        let pass_t0 = std::time::Instant::now();
        let capture = if pass + 1 == REFINEMENT_PASSES {
          Some(hubness.as_mut_slice())
        } else {
          None
        };
        run(
          &refine_spec,
          GraphSlab {
            flat: &mut flat,
            lens: &mut lens,
            hubness_out: capture,
          },
          Batch::AllRows(n),
          &pool,
          &mut bufs,
        )?;
        if counters_enabled() {
          crate::trace(&format!("vamana: refine pass {} {:?}", pass + 1, pass_t0.elapsed()));
        }
      }
    }
    drop(pool);
    // In-coverage repair: a node no other node points at is unreachable by graph traversal
    // (only the medoid is legitimately entered from outside), so its whole neighborhood can
    // never surface in any beam's visited pool. For each such node v (ascending id —
    // deterministic), splice v into the out-list of its nearest own out-neighbor u via the
    // same α-prune every other edge decision uses: u's list re-prunes over {existing ∪ v},
    // so v displaces an edge only when α-domination says it should. In-degree 0 is a
    // structural condition, not a tuned threshold.
    {
      let mut pointed_at: Vec<bool> = vec![false; n];
      for u in 0..n {
        let at = u * params.r;
        for &nb in &flat[at..at + lens[u] as usize] {
          pointed_at[nb as usize] = true;
        }
      }
      let starved: Vec<u32> = (0..n as u32)
        .filter(|&v| !pointed_at[v as usize] && v != medoid && lens[v as usize] > 0)
        .collect();
      drop(pointed_at);
      if counters_enabled() {
        crate::trace(&format!("vamana: {} unreachable nodes repaired", starved.len()));
      }
      let mut pool: Vec<Scored> = Vec::with_capacity(params.r + 1);
      for v in starved {
        let vat = v as usize * params.r;
        // Nearest own out-neighbor: v's list is (re)built by robust_prune, whose first
        // entry is its closest survivor — but recompute to be explicit and order-proof.
        let mut best: Option<(f32, u32)> = None;
        for &u in &flat[vat..vat + lens[v as usize] as usize] {
          let key = (matrix.dist_sq(u, v), u);
          if best.is_none_or(|b| key < b) {
            best = Some(key);
          }
        }
        let Some((_, u)) = best else { continue };
        let uat = u as usize * params.r;
        pool.clear();
        pool.extend(
          flat[uat..uat + lens[u as usize] as usize]
            .iter()
            .map(|&w| (w, matrix.dist_sq(u, w))),
        );
        pool.push((v, matrix.dist_sq(u, v)));
        let (kept, _) = robust_prune(
          matrix,
          &mut pool,
          params.alpha,
          params.l_build,
          false,
          &mut flat[uat..uat + params.r],
        );
        lens[u as usize] = kept as u8;
      }
    }
    if counters_enabled() {
      use std::sync::atomic::Ordering;
      crate::trace(&format!(
        "vamana: rows {n} dist_evals {} expansions {} exact_duplicate_rows {}",
        BUILD_DIST_EVALS.load(Ordering::Relaxed),
        BUILD_EXPANSIONS.load(Ordering::Relaxed),
        duplicate_rows(matrix),
      ));
    }
    Ok(Self {
      flat,
      lens,
      cap: params.r,
      medoid,
      hubness,
    })
  }

  /// Deterministic BFS + optional community-affinity node permutation starting at `medoid`
  /// (Wave B3): maps `medoid → 0`, clusters graph neighborhoods and call-graph communities
  /// onto contiguous OS pages (reducing cold major page faults & warm TLB/L2 misses while
  /// keeping the graph 100% isomorphic). Returns `new_to_old` (`new_row → old_row`).
  pub fn reorder_bfs(&mut self, communities: Option<&[u32]>) -> Vec<u32> {
    let n = self.lens.len();
    if n <= 1 {
      return (0..n as u32).collect();
    }
    let mut visited = vec![false; n];
    let mut new_to_old = Vec::with_capacity(n);
    let mut queue = std::collections::VecDeque::with_capacity(n);
    let mut scratch = Vec::with_capacity(self.cap);
    let comm_of = |row: u32| -> u32 {
      communities
        .and_then(|c| c.get(row as usize).copied())
        .unwrap_or(0)
    };

    visited[self.medoid as usize] = true;
    queue.push_back(self.medoid);
    new_to_old.push(self.medoid);

    while let Some(u) = queue.pop_front() {
      let at = u as usize * self.cap;
      scratch.clear();
      for &nb in &self.flat[at..at + self.lens[u as usize] as usize] {
        if !visited[nb as usize] {
          visited[nb as usize] = true;
          scratch.push(nb);
        }
      }
      scratch.sort_unstable_by_key(|&v| (comm_of(v), v));
      for &v in &scratch {
        queue.push_back(v);
        new_to_old.push(v);
      }
    }
    // Sweep any unreachable disconnected tail deterministically grouped by community.
    if new_to_old.len() < n {
      let mut tail: Vec<u32> = (0..n as u32).filter(|&v| !visited[v as usize]).collect();
      tail.sort_unstable_by_key(|&v| (comm_of(v), v));
      new_to_old.extend(tail);
    }
    debug_assert_eq!(new_to_old.len(), n);

    let mut old_to_new = vec![0u32; n];
    for (new_idx, &old) in new_to_old.iter().enumerate() {
      old_to_new[old as usize] = new_idx as u32;
    }
    let mut new_flat = vec![0u32; n * self.cap];
    let mut new_lens = vec![0u8; n];
    let mut new_hubness = vec![0.0f32; n];
    for (new_idx, &old) in new_to_old.iter().enumerate() {
      let old_len = self.lens[old as usize] as usize;
      new_lens[new_idx] = old_len as u8;
      new_hubness[new_idx] = self.hubness[old as usize];
      let src = old as usize * self.cap;
      let dst = new_idx * self.cap;
      for k in 0..old_len {
        new_flat[dst + k] = old_to_new[self.flat[src + k] as usize];
      }
    }
    self.flat = new_flat;
    self.lens = new_lens;
    self.hubness = new_hubness;
    self.medoid = old_to_new[self.medoid as usize];
    new_to_old
  }
}

/// DiskANN's robust prune: sorts and deduplicates `candidates` in place by `(distance, id)`,
/// keeps at most `pool_cap` of them, and writes the α-surviving neighbors into `out` (whose
/// length is the degree bound R), returning how many it kept. With `capture_hubness`, also
/// returns the pre-prune CSLS local-neighborhood mean cosine (`r_T(p)` over the
/// `CALIBRATION_K` closest distinct candidates before α-pruning discards local neighbors in
/// favor of long-range highways).
fn robust_prune<M: QuantSpace>(
  matrix: &M,
  candidates: &mut Vec<Scored>,
  alpha: f32,
  pool_cap: usize,
  capture_hubness: bool,
  out: &mut [u32],
) -> (usize, f32) {
  candidates.sort_by(|a, b| {
    (a.1, a.0)
      .partial_cmp(&(b.1, b.0))
      .unwrap_or(std::cmp::Ordering::Equal)
  });
  candidates.dedup_by_key(|c| c.0);
  let rt = if capture_hubness {
    let k = crate::index::CALIBRATION_K.min(candidates.len());
    if k > 0 {
      let sum: f64 = candidates[..k]
        .iter()
        .map(|&(_, d2)| (1.0 - 0.5 * d2 as f64).clamp(-1.0, 1.0))
        .sum();
      (sum / k as f64) as f32
    } else {
      0.0
    }
  } else {
    0.0
  };
  // The farthest tail of a big visited pool never survives domination anyway; capping at
  // the search beam width (DiskANN prunes from an L-bounded pool) bounds the cost without
  // changing what the loop would have kept in practice.
  candidates.truncate(pool_cap);
  let r = out.len();
  let mut kept = 0usize;
  let mut prune_evals = 0u64;
  if r > 0 {
    for (ci, &(v, dist_p)) in candidates.iter().enumerate() {
      if let Some(&(ahead, _)) = candidates.get(ci + 1) {
        matrix.prefetch_row(ahead);
      }
      if dominated(matrix, &out[..kept], v, dist_p, alpha, &mut prune_evals) {
        continue;
      }
      out[kept] = v;
      kept += 1;
      if kept >= r {
        break;
      }
    }
  }
  if counters_enabled() && prune_evals > 0 {
    BUILD_DIST_EVALS.fetch_add(prune_evals, std::sync::atomic::Ordering::Relaxed);
  }
  (kept, rt)
}

/// Whether some already-kept neighbor `s` is `v` itself or α-dominates it
/// (`α·d(s, v) ≤ d(p, v)`). The verdict is an existence test, so evaluating the kept list
/// four rows at a time through the interleaved kernel (identical per-pair arithmetic)
/// decides exactly what the one-at-a-time scan decided.
#[inline]
fn dominated<M: QuantSpace>(
  matrix: &M,
  kept: &[u32],
  v: u32,
  dist_p: f32,
  alpha: f32,
  evals: &mut u64,
) -> bool {
  let mut quads = kept.chunks_exact(4);
  for quad in &mut quads {
    if quad.contains(&v) {
      return true;
    }
    *evals += 4;
    let ds = matrix.dist_sq_x4([quad[0], quad[1], quad[2], quad[3]], v);
    if ds.iter().any(|&d| alpha * d <= dist_p) {
      return true;
    }
  }
  for &s in quads.remainder() {
    if s == v {
      return true;
    }
    *evals += 1;
    if alpha * matrix.dist_sq(s, v) <= dist_p {
      return true;
    }
  }
  false
}

/// Rows whose stored representation exactly equals an earlier row's (trace-only telemetry:
/// duplicates are the build's zero-information distance work).
fn duplicate_rows<M: QuantSpace>(matrix: &M) -> usize {
  let mut keyed: Vec<(u64, u32)> = (0..matrix.len() as u32)
    .into_par_iter()
    .map(|i| (matrix.row_hash(i), i))
    .collect();
  keyed.par_sort_unstable();
  keyed
    .chunk_by(|a, b| a.0 == b.0)
    .map(|run| {
      let mut distinct: Vec<u32> = Vec::new();
      let mut dups = 0usize;
      for &(_, i) in run {
        if distinct.iter().any(|&d| matrix.same_row(d, i)) {
          dups += 1;
        } else {
          distinct.push(i);
        }
      }
      dups
    })
    .sum()
}

#[cfg(test)]
mod build_parity_tests {
  use super::*;
  use crate::qmatrix::QuantMatrix;

  /// Clustered unit vectors with an exact duplicate every 97th row (ties in distance and
  /// identical rows are the shapes most likely to expose an ordering change).
  fn synthetic(n: usize, dim: usize) -> QuantMatrix {
    QuantMatrix::from_rows(n, dim, |i, row| {
      let src = if i % 97 == 0 && i > 0 { i - 1 } else { i };
      let mut s = (src as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
      for (k, x) in row.iter_mut().enumerate() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let noise = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
        *x = noise + if k % 23 == src % 23 { 3.0 } else { 0.0 };
      }
      let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
      for v in row.iter_mut() {
        *v /= norm;
      }
    })
  }

  /// FNV-1a over everything the build produces: the whole slab (including slots past each
  /// row's length), lengths, medoid, and hubness bits.
  fn fingerprint(v: &Vamana) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
      for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
      }
    };
    for &x in &v.flat {
      eat(&x.to_le_bytes());
    }
    eat(&v.lens);
    eat(&v.medoid.to_le_bytes());
    for &x in &v.hubness {
      eat(&x.to_bits().to_le_bytes());
    }
    h
  }

  const PARAMS: BuildParams = BuildParams {
    r: 32,
    l_build: 48,
    alpha: 1.2,
    seed: 7,
  };

  fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .build()
      .unwrap()
      .install(f)
  }

  fn build_on(threads: usize, m: &QuantMatrix) -> Vamana {
    on_threads(threads, || Vamana::build(m, &PARAMS))
  }

  /// Every round streams the moment it outgrows this budget's in-RAM rows
  /// (16 KiB / 261 B = 62 rows at r = 32), in 30-row chunks over up to 97 target partitions.
  const TINY_BUDGET: usize = 16 << 10;

  #[test]
  fn streamed_rounds_build_the_in_ram_graph_bit_for_bit_and_clean_up() {
    let m = synthetic(3000, 32);
    let in_ram = build_on(1, &m);
    let hub_bits = |v: &Vamana| v.hubness.iter().map(|h| h.to_bits()).collect::<Vec<_>>();
    for threads in [1, 7] {
      let (streamed, rounds) =
        on_threads(threads, || Vamana::build_with_round_budget(&m, &PARAMS, TINY_BUDGET)).unwrap();
      // Insertion rounds of 64, 128, 256, 512, 1024 and 953 rows, then two 3000-row
      // refinement passes.
      assert_eq!(rounds, 8, "{threads} threads: rounds above 62 rows must stream");
      assert_eq!(
        fingerprint(&streamed),
        PRE_REWRITE_GOLDEN,
        "{threads} threads: streamed build drifted from the pre-rewrite build"
      );
      assert_eq!(streamed.flat, in_ram.flat, "{threads} threads: slab differs");
      assert_eq!(streamed.lens, in_ram.lens, "{threads} threads: row lengths differ");
      assert_eq!(streamed.medoid, in_ram.medoid);
      assert_eq!(hub_bits(&streamed), hub_bits(&in_ram), "{threads} threads: hubness differs");
    }
    let ours = format!("{SPILL_DIR_PREFIX}{}-", std::process::id());
    let leftovers: Vec<_> = fs::read_dir(std::env::temp_dir())
      .unwrap()
      .filter_map(Result::ok)
      .map(|entry| entry.file_name().to_string_lossy().into_owned())
      .filter(|name| name.starts_with(&ours))
      .collect();
    assert!(leftovers.is_empty(), "spill dirs left behind: {leftovers:?}");
  }

  #[test]
  fn build_output_is_thread_invariant_and_matches_pre_rewrite_golden() {
    let m = synthetic(3000, 32);
    let one = fingerprint(&build_on(1, &m));
    let many = fingerprint(&build_on(7, &m));
    eprintln!("vamana build fingerprint: {one:#018x}");
    assert_eq!(one, many, "build output must not depend on thread count");
    assert_eq!(one, PRE_REWRITE_GOLDEN, "build output drifted from the pre-rewrite build");
  }

  /// Fingerprint of this exact input under the build as of 42587b0 (before the pooled-scratch /
  /// parallel-transpose rewrite) — the independent oracle for bit-identity.
  const PRE_REWRITE_GOLDEN: u64 = 0x0ca4_7aac_1453_cd25;
}

#[cfg(test)]
mod visit_set_tests {
  use super::*;

  fn pooled_table_lens(pool: &VisitSetPool) -> Vec<usize> {
    pool
      .pool
      .lock()
      .unwrap()
      .iter()
      .map(|set| set.table.len())
      .collect()
  }

  #[test]
  fn pool_never_keeps_a_table_grown_past_the_retain_cap() {
    let pool = VisitSetPool::new();
    {
      let mut set = pool.checkout(1 << 20);
      set.begin();
      for id in 0..VisitSet::RETAIN_MAX_CAP as u32 {
        set.seen(id);
      }
      assert!(set.table.len() > VisitSet::RETAIN_MAX_CAP);
    }
    assert!(
      pooled_table_lens(&pool)
        .iter()
        .all(|&len| len <= VisitSet::RETAIN_MAX_CAP),
      "idle pool holds {:?} slots",
      pooled_table_lens(&pool)
    );
    drop(pool.checkout(16));
    assert_eq!(
      pooled_table_lens(&pool).len(),
      1,
      "small tables still return to the pool"
    );
  }

  #[test]
  fn returning_build_scratch_allocates_nothing() {
    let pool = ScratchPool::new();
    drop(pool.checkout());
    let before = TABLES_ALLOCATED.with(std::cell::Cell::get);
    for _ in 0..3 {
      let mut guard = pool.checkout();
      guard.scratch().visited.begin();
    }
    assert_eq!(TABLES_ALLOCATED.with(std::cell::Cell::get), before);
    assert_eq!(pool.free.lock().unwrap().len(), 1);
  }

  #[test]
  fn spill_dirs_of_dead_processes_are_reclaimed_and_live_ones_kept() {
    let temp = std::env::temp_dir().join(format!("vorpal-spill-reclaim-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(&temp).unwrap();
    let mut child = std::process::Command::new("sh")
      .args(["-c", "exit 0"])
      .spawn()
      .unwrap();
    let dead = child.id();
    child.wait().unwrap();
    let dead_dir = temp.join(format!("{SPILL_DIR_PREFIX}{dead}-0"));
    let live_dir = temp.join(format!("{SPILL_DIR_PREFIX}{}-0", std::process::id()));
    let other = temp.join("vorpal-vamana-round-notapid-0");
    let unsequenced = temp.join(format!("{SPILL_DIR_PREFIX}{dead}-backup"));
    for dir in [&dead_dir, &live_dir, &other, &unsequenced] {
      fs::create_dir(dir).unwrap();
    }
    fs::write(dead_dir.join("forward-0.bin"), [0u8; 64]).unwrap();

    reclaim_orphaned_spill_dirs(&temp);

    assert!(!dead_dir.exists(), "dead process's spill dir survived");
    assert!(live_dir.exists(), "live process's spill dir was removed");
    assert!(other.exists(), "unparseable name was removed");
    assert!(unsequenced.exists(), "a dead pid's dir without a numeric seq was removed");
    fs::remove_dir_all(&temp).unwrap();
  }

  #[test]
  fn visit_set_pool_reuses_grows_resets_shrinks_and_respects_bound() {
    let pool = VisitSetPool::with_max_pooled(2);

    // 1. Reuse across sequential checkouts (same heap backing pointer, zero realloc) and
    //    sparse large node IDs stay inside the 16 KiB initial table without O(n) memory.
    let first_ptr = {
      let mut s = pool.checkout(8_482_685);
      assert_eq!(s.table.len(), VisitSet::INITIAL_CAP);
      s.begin();
      assert!(!s.seen(8_482_684));
      assert!(s.seen(8_482_684));
      s.table.as_ptr()
    };
    {
      let mut s = pool.checkout(8_482_685);
      assert_eq!(s.table.as_ptr(), first_ptr, "warm checkout must reuse pooled allocation");
      s.begin();
      assert!(!s.seen(8_482_684), "begin must clear prior query's entries");
      assert!(s.seen(8_482_684));
    }

    // 2. Dynamic grow past 50% load factor preserves every previously inserted ID and
    //    retains exact membership, then shrinks back to L1d size after an oversized query.
    {
      let mut s = pool.checkout(8_482_685);
      s.begin();
      let count = VisitSet::RETAIN_MAX_CAP;
      for id in 0..count as u32 {
        assert!(!s.seen(id * 17 + 3), "fresh id {id} reported seen");
      }
      assert!(s.table.len() > VisitSet::RETAIN_MAX_CAP);
      for id in 0..count as u32 {
        assert!(s.seen(id * 17 + 3), "inserted id {id} lost across grow");
      }
      // Next begin shrinks oversized table back to INITIAL_CAP.
      s.begin();
      assert_eq!(s.table.len(), VisitSet::INITIAL_CAP);
      assert!(!s.seen(3));
    }

    // 3. Bounded retention: 4 simultaneous checkouts drop down to max_pooled = 2.
    {
      let _a = pool.checkout(8_482_685);
      let _b = pool.checkout(8_482_685);
      let _c = pool.checkout(8_482_685);
      let _d = pool.checkout(8_482_685);
    }
    assert_eq!(pool.pool.lock().unwrap().len(), 2);
  }
}
