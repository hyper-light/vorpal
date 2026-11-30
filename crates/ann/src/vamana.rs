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
//! All distances run over the i8 [`QuantMatrix`] — exact integer dots, deterministic
//! everywhere — which is what turned a kernel-scale build from minutes into seconds.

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
      if guard.len() < self.pool.max_pooled {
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
      scratch,
    }
  }
}

/// Returns its scratch to the pool on drop, so rayon's per-split `for_each_init` state
/// flows back for the next round.
struct ScratchGuard<'a> {
  pool: &'a ScratchPool,
  scratch: BuildScratch,
}

impl Drop for ScratchGuard<'_> {
  fn drop(&mut self) {
    let scratch = std::mem::take(&mut self.scratch);
    self
      .pool
      .free
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .push(scratch);
  }
}

/// Round-reused proposal and transpose storage, grown to the largest round and released
/// before reachability repair. Proposal row `i` (`r` slots, `proposal_lens[i]` live) belongs
/// to `batch[i]`; `counts`/`cursors` are per-target and split by target range like `flat`;
/// `incoming[t]` holds target range `t`'s back-edge sources grouped by target, in batch order.
#[derive(Default)]
struct RoundBuffers {
  proposals: Vec<u32>,
  proposal_lens: Vec<u8>,
  proposal_hub: Vec<f32>,
  counts: Vec<u32>,
  cursors: Vec<u32>,
  incoming: Vec<Vec<u32>>,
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
    let flat_now: &[u32] = flat;
    let lens_now: &[u8] = lens;
    let graph = Adjacency::FlatCap {
      flat: flat_now,
      lens: lens_now,
      cap: r,
    };
    proposals
      .par_chunks_mut(r)
      .zip(proposal_lens.par_iter_mut())
      .zip(proposal_hub.par_iter_mut())
      .zip(batch.par_iter())
      .for_each_init(
        || pool.checkout(),
        |guard, (((row, len), hub), &p)| {
          let s = &mut guard.scratch;
          greedy_search_into(
            &graph,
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
            let at = p as usize * r;
            for &v in &flat_now[at..at + lens_now[p as usize] as usize] {
              s.candidates.push((v, matrix.dist_sq(v, p)));
            }
          }
          let (kept, rt) = robust_prune_into(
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
  let round = Proposals {
    batch,
    rows: proposals,
    lens: proposal_lens,
    hub: proposal_hub,
    r,
  };
  let width = n.div_ceil(rayon::current_num_threads().max(1));
  let ranges = n.div_ceil(width);
  counts.resize(n, 0);
  cursors.resize(n, 0);
  incoming.resize_with(ranges, Vec::new);
  let hub_ranges: Vec<Option<&mut [f32]>> = match hubness_out {
    Some(hubs) => hubs.chunks_mut(width).map(Some).collect(),
    None => (0..ranges).map(|_| None).collect(),
  };
  flat
    .par_chunks_mut(width * r)
    .zip(lens.par_chunks_mut(width))
    .zip(counts.par_chunks_mut(width))
    .zip(cursors.par_chunks_mut(width))
    .zip(incoming.par_iter_mut())
    .zip(hub_ranges.into_par_iter())
    .enumerate()
    .for_each(|(t, (((((flat_t, lens_t), counts_t), cursors_t), incoming_t), hub_t))| {
      merge_range(
        matrix,
        spec,
        t * width,
        RangeRows {
          flat: flat_t,
          lens: lens_t,
          hubness: hub_t,
        },
        RangeTranspose {
          counts: counts_t,
          cursors: cursors_t,
          incoming: incoming_t,
        },
        &round,
        pool,
      );
    });
}

/// The rows `[lo, lo + lens.len())` of the graph, owned by one merge task.
struct RangeRows<'a> {
  flat: &'a mut [u32],
  lens: &'a mut [u8],
  hubness: Option<&'a mut [f32]>,
}

/// Apply one round to the target range starting at `lo`: forward edges of the batch points
/// it owns, then every back-edge aimed into it (sources in batch order, exactly the serial
/// transpose's order), merged into each touched row and α-pruned when it overflows `r`.
/// Reads only its own rows plus the immutable proposals and matrix.
fn merge_range<M: QuantSpace>(
  matrix: &M,
  spec: &RoundSpec<'_>,
  lo: usize,
  rows: RangeRows<'_>,
  transpose: RangeTranspose<'_>,
  round: &Proposals<'_>,
  pool: &ScratchPool,
) {
  let RangeRows {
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
  counts.fill(0);
  for (i, &p) in round.batch.iter().enumerate() {
    let proposal = round.row(i);
    let local = (p as usize).wrapping_sub(lo);
    if local < span {
      flat[local * r..local * r + proposal.len()].copy_from_slice(proposal);
      lens[local] = proposal.len() as u8;
      if let Some(hubs) = hubness.as_deref_mut() {
        hubs[local] = round.hub[i];
      }
    }
    for &b in proposal {
      let local = (b as usize).wrapping_sub(lo);
      if local < span {
        counts[local] += 1;
      }
    }
  }
  let mut total = 0u32;
  for (cursor, &count) in cursors.iter_mut().zip(counts.iter()) {
    *cursor = total;
    total += count;
  }
  incoming.clear();
  incoming.resize(total as usize, 0);
  for (i, &p) in round.batch.iter().enumerate() {
    for &b in round.row(i) {
      let local = (b as usize).wrapping_sub(lo);
      if local < span {
        incoming[cursors[local] as usize] = p;
        cursors[local] += 1;
      }
    }
  }
  let mut guard = pool.checkout();
  let BuildScratch {
    candidates, merged, ..
  } = &mut guard.scratch;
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
      let (kept, _) = robust_prune_into(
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
  pub fn build<M: QuantSpace>(matrix: &M, params: &BuildParams) -> Self {
    let n = matrix.len();
    if n == 0 {
      return Self {
        flat: Vec::new(),
        lens: Vec::new(),
        cap: params.r,
        medoid: 0,
        hubness: Vec::new(),
      };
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
        run_round(
          matrix,
          &insert_spec,
          GraphSlab {
            flat: &mut flat,
            lens: &mut lens,
            hubness_out: None,
          },
          &mut bufs,
          &pool,
          &order[start..(start + round).min(n)],
        );
        start += round;
        round *= 2;
      }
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
      let refine: Vec<u32> = (0..n as u32).collect();
      for pass in 0..REFINEMENT_PASSES {
        let pass_t0 = std::time::Instant::now();
        let capture = if pass + 1 == REFINEMENT_PASSES {
          Some(hubness.as_mut_slice())
        } else {
          None
        };
        run_round(
          matrix,
          &refine_spec,
          GraphSlab {
            flat: &mut flat,
            lens: &mut lens,
            hubness_out: capture,
          },
          &mut bufs,
          &pool,
          &refine,
        );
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
      let mut indegree: Vec<u32> = vec![0; n];
      for u in 0..n {
        let at = u * params.r;
        for &nb in &flat[at..at + lens[u] as usize] {
          indegree[nb as usize] += 1;
        }
      }
      let starved: Vec<u32> = (0..n as u32)
        .filter(|&v| indegree[v as usize] == 0 && v != medoid && lens[v as usize] > 0)
        .collect();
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
        let (kept, _) = robust_prune_into(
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
    Self {
      flat,
      lens,
      cap: params.r,
      medoid,
      hubness,
    }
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
fn robust_prune_into<M: QuantSpace>(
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

  fn build_on(threads: usize, m: &QuantMatrix) -> Vamana {
    rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .build()
      .unwrap()
      .install(|| {
        Vamana::build(
          m,
          &BuildParams {
            r: 32,
            l_build: 48,
            alpha: 1.2,
            seed: 7,
          },
        )
      })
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
