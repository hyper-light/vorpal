//! Vamana graph construction + greedy beam search (§10.2's DiskANN family, in-memory form).
//!
//! Construction is the ParlayANN-style **deterministic batch-parallel** build (§5): insertion
//! order is a seeded shuffle processed in doubling-prefix rounds — within a round every point
//! beam-searches the *frozen* graph in parallel and proposes its pruned neighborhood, then a
//! sequential merge applies proposals and back-edges in batch order. Same inputs yield the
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

/// O(1) membership for beam search: an epoch-stamped mark per node, reused across searches
/// (bump the epoch instead of clearing 11 MB of marks per query). The linear beam/visited
/// scans this replaces were O(beam × degree × visited) id compares per search — at kernel
/// scale, a second quadratic cost rivaling the distance work itself.
pub(crate) struct VisitStamps {
  epoch: u16,
  mark: Vec<u16>,
}

impl VisitStamps {
  pub fn new(n: usize) -> Self {
    Self {
      epoch: 0,
      mark: vec![0; n],
    }
  }

  /// Grow `mark` if `n` exceeds the pooled array's length. Safe without clearing
  /// existing entries because `begin()` never leaves `self.epoch == 0`.
  pub fn ensure_len(&mut self, n: usize) {
    if self.mark.len() < n {
      self.mark.resize(n, 0);
    }
  }

  fn begin(&mut self) {
    // u16 epochs halve the resident mark array (~2 bytes/node); the wrap-around
    // clear runs once per 65,535 searches per pooled instance — noise.
    self.epoch = self.epoch.wrapping_add(1);
    if self.epoch == 0 {
      self.mark.fill(0);
      self.epoch = 1;
    }
  }

  /// Stage `v`'s mark slot into cache ahead of the `seen` probe (a random 2-byte load into
  /// a multi-MB array — the expansion loop's other unhidden memory dependency).
  #[inline]
  pub fn prefetch(&self, v: u32) {
    if let Some(slot) = self.mark.get(v as usize) {
      vorpal_mem::prefetch::prefetch_read(slot as *const u16 as *const u8);
    }
  }

  #[inline]
  fn seen(&mut self, v: u32) -> bool {
    let slot = &mut self.mark[v as usize];
    if *slot == self.epoch {
      true
    } else {
      *slot = self.epoch;
      false
    }
  }
}

/// Bounded thread-safe pool of generation-bumped [`VisitStamps`] arrays so
/// `AnnIndex::search(&self, ...)` avoids allocating and zeroing `2 * n` bytes
/// (17.8 MB at 8.9M nodes) on every search call. Starts empty (0 bytes at open)
/// and retains at most `max_pooled` warm instances.
pub(crate) struct VisitStampsPool {
  pool: std::sync::Mutex<Vec<VisitStamps>>,
  max_pooled: usize,
}

impl VisitStampsPool {
  /// Default bounded pool retaining up to 4 warm stamp arrays for concurrent queries.
  pub fn new() -> Self {
    Self::with_max_pooled(4)
  }

  pub fn with_max_pooled(max_pooled: usize) -> Self {
    Self {
      pool: std::sync::Mutex::new(Vec::new()),
      max_pooled: max_pooled.max(1),
    }
  }

  /// Check out a warm [`VisitStamps`] sized for at least `n` nodes; automatically
  /// returned to the pool on drop (even across panics).
  pub fn checkout(&self, n: usize) -> VisitStampsGuard<'_> {
    let mut stamps = self
      .pool
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .pop()
      .unwrap_or_else(|| VisitStamps::new(n));
    stamps.ensure_len(n);
    VisitStampsGuard {
      pool: self,
      stamps: Some(stamps),
    }
  }
}

pub(crate) struct VisitStampsGuard<'a> {
  pool: &'a VisitStampsPool,
  stamps: Option<VisitStamps>,
}

impl std::ops::Deref for VisitStampsGuard<'_> {
  type Target = VisitStamps;

  #[inline]
  fn deref(&self) -> &Self::Target {
    self.stamps.as_ref().expect("guard holds VisitStamps until Drop")
  }
}

impl std::ops::DerefMut for VisitStampsGuard<'_> {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    self.stamps.as_mut().expect("guard holds VisitStamps until Drop")
  }
}

impl Drop for VisitStampsGuard<'_> {
  fn drop(&mut self) {
    if let Some(stamps) = self.stamps.take() {
      let mut guard = self
        .pool
        .pool
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
      if guard.len() < self.pool.max_pooled {
        guard.push(stamps);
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

pub(crate) fn greedy_search(
  graph: &Adjacency<'_>,
  medoid: u32,
  l: usize,
  stamps: &mut VisitStamps,
  dist: impl Fn(u32) -> f32,
  dist4: impl Fn([u32; 4]) -> [f32; 4],
  prefetch: impl Fn(u32),
) -> Vec<Scored> {
  greedy_search_inner(graph, medoid, l, None, stamps, dist, dist4, prefetch)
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
  stamps: &mut VisitStamps,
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn greedy_search_converged(
  graph: &Adjacency<'_>,
  medoid: u32,
  l: usize,
  stop_k: usize,
  stamps: &mut VisitStamps,
  dist: impl Fn(u32) -> f32,
  dist4: impl Fn([u32; 4]) -> [f32; 4],
  prefetch: impl Fn(u32),
) -> Vec<Scored> {
  greedy_search_inner(
    graph,
    medoid,
    l,
    Some(stop_k.clamp(1, l.max(1))),
    stamps,
    dist,
    dist4,
    prefetch,
  )
}

#[allow(clippy::too_many_arguments)]
fn greedy_search_inner(
  graph: &Adjacency<'_>,
  medoid: u32,
  l: usize,
  stop_k: Option<usize>,
  stamps: &mut VisitStamps,
  dist: impl Fn(u32) -> f32,
  dist4: impl Fn([u32; 4]) -> [f32; 4],
  prefetch: impl Fn(u32),
) -> Vec<Scored> {
  if graph.is_empty() {
    return Vec::new();
  }
  stamps.begin();
  stamps.seen(medoid);
  // (distance, id, expanded) — kept sorted ascending by (distance, id).
  let mut beam: Vec<(f32, u32, bool)> = Vec::with_capacity(l + 1);
  beam.push((dist(medoid), medoid, false));
  let mut visited: Vec<Scored> = Vec::with_capacity(l * 3);
  // Per-expansion admission buffer (see below) — one allocation per search, reused.
  let mut cand: Vec<(f32, u32)> = Vec::with_capacity(64);
  // Survivor ids staged between the filter pass and the distance pass, reused.
  let mut fresh: Vec<u32> = Vec::with_capacity(64);

  // Structural small-world patience: floor(log2(l)) + 1 consecutive stale tail expansions.
  let patience = (l.max(2).ilog2() as usize) + 1;
  let mut stale = 0usize;

  // Frontier cursor: entries before `frontier` are all expanded, so the first unexpanded
  // entry (the (distance, id) minimum among unexpanded — the array is sorted) is found in
  // O(1) instead of the previous rescan-from-zero (O(beam) per expansion, ~1.7×10¹⁰ flag
  // reads per kernel-scale build).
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
    // The expansion is memory-latency-bound (one random ~256 B row per candidate). Two
    // passes convert a 1-deep prefetch pipeline into full-fan memory-level parallelism:
    // the FILTER pass runs the visited checks (staging each upcoming mark slot) and issues
    // the row prefetch for every survivor — putting all of them in flight at once — and
    // the DISTANCE pass then evaluates rows the memory system has already been fetching.
    // Same survivors, same distances, same admission set: bit-identical output (sha-pinned).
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
  visited
}

/// One bulk-synchronous insertion round: every point in `batch` searches the FROZEN graph
/// and proposes its pruned out-neighborhood; forward edges swap in; back-edges transpose by
/// counting scatter; each touched target merge-prunes once. Proposals are a pure function
/// of the graph state at round start, so thread count cannot change the outcome. With
/// `include_existing`, a point's current out-edges join its candidate pool — the refinement
/// pass's guarantee that re-pruning never silently drops an edge the fresh search missed.
#[allow(clippy::too_many_arguments)]
fn run_round<M: QuantSpace>(
  matrix: &M,
  params: &BuildParams,
  l_search: usize,
  alpha: f32,
  medoid: u32,
  flat: &mut Vec<u32>,
  lens: &mut Vec<u8>,
  counts: &mut [u32],
  offsets: &mut [u32],
  cursors: &mut [u32],
  stamp_pool: &std::sync::Mutex<Vec<VisitStamps>>,
  batch: &[u32],
  include_existing: bool,
  mut hubness_out: Option<&mut [f32]>,
) {
  let n = lens.len();
  let threads = rayon::current_num_threads().max(1);
  let chunk = batch.len().div_ceil(threads * 4).max(1);
  let capture_hubness = hubness_out.is_some();
  let proposals: Vec<(u32, Vec<u32>, f32)> = batch
    .par_chunks(chunk)
    .flat_map_iter(|points| {
      let mut stamps = stamp_pool
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .pop()
        .unwrap_or_else(|| VisitStamps::new(n));
      let mut out = Vec::with_capacity(points.len());
      for &p in points {
        let visited = greedy_search(
          &Adjacency::FlatCap {
            flat,
            lens,
            cap: params.r,
          },
          medoid,
          l_search,
          &mut stamps,
          |x| matrix.dist_sq(x, p),
          |xs| matrix.dist_sq_x4(xs, p),
          |x| matrix.prefetch_row(x),
        );
        let mut candidates: Vec<Scored> = visited.into_iter().filter(|&(v, _)| v != p).collect();
        if include_existing {
          let at = p as usize * params.r;
          for &v in &flat[at..at + lens[p as usize] as usize] {
            candidates.push((v, matrix.dist_sq(v, p)));
          }
        }
        let (pruned, rt) = robust_prune_with_hubness(
          matrix,
          p,
          candidates,
          alpha,
          params.r,
          params.l_build,
          capture_hubness,
        );
        out.push((p, pruned, rt));
      }
      stamp_pool
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(stamps);
      out
    })
    .collect();
  for (p, pruned, rt) in &proposals {
    let at = *p as usize * params.r;
    flat[at..at + pruned.len()].copy_from_slice(pruned);
    lens[*p as usize] = pruned.len() as u8;
    if let Some(hubs) = hubness_out.as_deref_mut() {
      hubs[*p as usize] = *rt;
    }
  }
  counts[..].fill(0);
  for (_, pruned, _) in &proposals {
    for &b in pruned {
      counts[b as usize] += 1;
    }
  }
  let mut total = 0u32;
  for b in 0..n {
    offsets[b] = total;
    total += counts[b];
  }
  offsets[n] = total;
  let mut incoming_flat: Vec<u32> = vec![0; total as usize];
  cursors[..n].copy_from_slice(&offsets[..n]);
  for (p, pruned, _) in &proposals {
    for &b in pruned {
      let slot = cursors[b as usize];
      incoming_flat[slot as usize] = *p;
      cursors[b as usize] = slot + 1;
    }
  }
  let touched: Vec<u32> = (0..n as u32).filter(|&b| counts[b as usize] > 0).collect();
  let merged: Vec<(u32, Vec<u32>)> = touched
    .into_par_iter()
    .map(|b| {
      let incoming = &incoming_flat[offsets[b as usize] as usize..offsets[b as usize + 1] as usize];
      let at = b as usize * params.r;
      let mut neighbors: Vec<u32> = flat[at..at + lens[b as usize] as usize].to_vec();
      for &p in incoming {
        if !neighbors.contains(&p) {
          neighbors.push(p);
        }
      }
      if neighbors.len() > params.r {
        let scored: Vec<Scored> = neighbors
          .iter()
          .map(|&v| (v, matrix.dist_sq(b, v)))
          .collect();
        neighbors = robust_prune(matrix, b, scored, alpha, params.r, params.l_build);
      }
      (b, neighbors)
    })
    .collect();
  for (b, neighbors) in merged {
    let at = b as usize * params.r;
    flat[at..at + neighbors.len()].copy_from_slice(&neighbors);
    lens[b as usize] = neighbors.len() as u8;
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
    // Reused stamp arrays, bounded by in-flight task count; dropped with the build. A fresh
    // zero-filled ~9 MB array per task per round re-faulted its pages on every allocation
    // under immediate-decay jemalloc — ~700k minor faults per kernel-scale build.
    let stamp_pool: std::sync::Mutex<Vec<VisitStamps>> = std::sync::Mutex::new(Vec::new());
    {
      // Round-reused transpose scratch (n-sized; zeroed per round — a memset, not an alloc).
      let mut counts: Vec<u32> = vec![0; n];
      let mut offsets: Vec<u32> = vec![0; n + 1];
      let mut cursors: Vec<u32> = vec![0; n];
      let mut start = 0usize;
      let mut round = 1usize;
      // Substrate width experiments (2/3·l_build, with one and two refinement passes)
      // were gated and REJECTED — the insertion pass's fidelity is load-bearing; see
      // docs/wip/ANN_FRONTIER.md. Insertion and refinement both run at full l_build.
      let l_substrate = params.l_build;
      let phase_t0 = std::time::Instant::now();
      while start < n {
        let batch: Vec<u32> = order[start..(start + round).min(n)].to_vec();
        run_round(
          matrix,
          params,
          l_substrate,
          params.alpha,
          medoid,
          &mut flat,
          &mut lens,
          &mut counts,
          &mut offsets,
          &mut cursors,
          &stamp_pool,
          &batch,
          false,
          None,
        );
        start += round;
        round *= 2;
      }
      if counters_enabled() {
        crate::trace(&format!("vamana: insertion rounds {:?}", phase_t0.elapsed()));
      }
      const REFINEMENT_PASSES: usize = 2;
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
          params,
          params.l_build,
          params.alpha,
          medoid,
          &mut flat,
          &mut lens,
          &mut counts,
          &mut offsets,
          &mut cursors,
          &stamp_pool,
          &refine,
          true,
          capture,
        );
        if counters_enabled() {
          crate::trace(&format!("vamana: refine pass {} {:?}", pass + 1, pass_t0.elapsed()));
        }
      }
    }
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
      for v in starved {
        let vat = v as usize * params.r;
        // Nearest own out-neighbor: v's list is (re)built by robust_prune, whose first
        // entry is its closest survivor — but recompute to be explicit and order-proof.
        let mut best: Option<(f32, u32)> = None;
        for &u in &flat[vat..vat + lens[v as usize] as usize] {
          let key = (matrix.dist_sq(u, v), u);
          if best.is_none() || key < best.expect("checked") {
            best = Some(key);
          }
        }
        let Some((_, u)) = best else { continue };
        let uat = u as usize * params.r;
        let mut pool: Vec<Scored> = flat[uat..uat + lens[u as usize] as usize]
          .iter()
          .map(|&w| (w, matrix.dist_sq(u, w)))
          .collect();
        pool.push((v, matrix.dist_sq(u, v)));
        let pruned = robust_prune(matrix, u, pool, params.alpha, params.r, params.l_build);
        flat[uat..uat + pruned.len()].copy_from_slice(&pruned);
        lens[u as usize] = pruned.len() as u8;
      }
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

fn robust_prune<M: QuantSpace>(
  matrix: &M,
  p: u32,
  candidates: Vec<Scored>,
  alpha: f32,
  r: usize,
  pool_cap: usize,
) -> Vec<u32> {
  robust_prune_with_hubness(matrix, p, candidates, alpha, r, pool_cap, false).0
}

/// DiskANN's robust prune with optional pre-prune CSLS local-neighborhood mean cosine
/// (`r_T(p)` over the `CALIBRATION_K` closest distinct candidates before α-pruning
/// discards local neighbors in favor of long-range highways).
fn robust_prune_with_hubness<M: QuantSpace>(
  matrix: &M,
  p: u32,
  mut candidates: Vec<Scored>,
  alpha: f32,
  r: usize,
  pool_cap: usize,
  capture_hubness: bool,
) -> (Vec<u32>, f32) {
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
  let mut result: Vec<u32> = Vec::with_capacity(r.min(candidates.len()));
  let mut prune_evals = 0u64;
  'candidates: for &(v, dist_p) in &candidates {
    for &s_id in &result {
      if v == s_id {
        continue 'candidates;
      }
      prune_evals += 1;
      if alpha * matrix.dist_sq(s_id, v) <= dist_p {
        continue 'candidates;
      }
    }
    result.push(v);
    if result.len() >= r {
      break;
    }
  }
  if counters_enabled() && prune_evals > 0 {
    BUILD_DIST_EVALS.fetch_add(prune_evals, std::sync::atomic::Ordering::Relaxed);
  }
  let _ = p;
  (result, rt)
}

#[cfg(test)]
mod stamp_pool_tests {
  use super::*;

  #[test]
  fn visit_stamps_pool_reuses_buffer_grows_wraps_and_respects_bound() {
    let pool = VisitStampsPool::with_max_pooled(2);

    // 1. Reuse across sequential checkouts (same heap backing pointer, zero realloc).
    let first_ptr = {
      let mut s = pool.checkout(64);
      s.begin();
      assert!(!s.seen(5));
      assert!(s.seen(5));
      s.mark.as_ptr()
    };
    {
      let mut s = pool.checkout(64);
      assert_eq!(s.mark.as_ptr(), first_ptr, "warm checkout must reuse pooled allocation");
      s.begin();
      assert!(!s.seen(5), "bumped epoch must treat prior query's marks as unseen");
      assert!(s.seen(5));
    }

    // 2. Resizing when `n` grows preserves epoch validity without stale hits.
    {
      let mut s = pool.checkout(128);
      s.begin();
      assert_eq!(s.mark.len(), 128);
      assert!(!s.seen(127));
      assert!(s.seen(127));
    }

    // 3. u16 wrap-around clears marks cleanly every 65,535 generations.
    {
      let mut s = pool.checkout(16);
      s.epoch = u16::MAX - 1;
      s.begin();
      assert_eq!(s.epoch, u16::MAX);
      assert!(!s.seen(3));
      assert!(s.seen(3));
      // Next begin wraps u16::MAX -> 0 -> fills 0 -> epoch = 1!
      s.begin();
      assert_eq!(s.epoch, 1);
      assert!(!s.seen(3), "wrap-around must clear prior marks");
      assert!(s.seen(3));
    }

    // 4. Bounded retention: 4 simultaneous checkouts drop down to max_pooled = 2.
    {
      let _a = pool.checkout(32);
      let _b = pool.checkout(32);
      let _c = pool.checkout(32);
      let _d = pool.checkout(32);
    }
    assert_eq!(pool.pool.lock().unwrap().len(), 2);
  }
}
