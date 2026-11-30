//! Relation-aware convex retrofit of definition vectors over the knowledge graph
//! (semantic-tier Stage 2; docs/wip/SEMANTIC_TIER.md).
//!
//! The objective is Faruqui et al. 2015 ("Retrofitting Word Vectors to Semantic
//! Lexicons", NAACL) verbatim:
//!
//! ```text
//! Ψ(X) = Σᵢ αᵢ·‖xᵢ − qᵢ‖²  +  Σ_{(i,j)∈E} βᵢⱼ·‖xᵢ − xⱼ‖²   (each edge ONCE)
//! ```
//!
//! with the paper's own constants: αᵢ = 1 and βᵢⱼ carrying the 1/deg(i)
//! normalization — both CITED, not tuned. The CSR stores both directions of a
//! symmetric edge, so the evaluator halves the edge term to keep the once-per-edge
//! convention whose row minimizer is exactly the sweep's update.
//!
//! Jacobi descent on this objective is PROVEN, not assumed: per component the
//! Hessian is A = 2(I + L) with L the weighted graph Laplacian, the Jacobi splitting
//! has D = 2(I + Deg), B = 2W, and the descent condition 2D − A = 2(I + Deg + W) is
//! strictly positive definite because Deg + W is the signless Laplacian,
//! xᵀ(Deg+W)x = Σ_{(i,j)} wᵢⱼ(xᵢ+xⱼ)² ≥ 0. A measured Ψ increase therefore can only
//! be a defect, and is a typed error. The caller folds everything edge-specific
//! (relation weight learned from the corpus, resolution-grade factor, degree
//! normalization) into [`RetroEdges::weights`] up front, so this module is pure
//! convex algebra over plain arrays: it never sees edge types, grades, or graph
//! machinery (vorpal-ann deliberately has no kg dependency).
//!
//! Iteration is JACOBI — every row of X_{t+1} reads only X_t, so rows parallelize
//! with structural thread-count invariance (no reduction crosses a row; per-row
//! neighbor sums accumulate in f64 in CSR order). The system is strictly diagonally
//! dominant (α = 1 > 0 joins every diagonal), so Jacobi converges monotonically on
//! the convex objective; termination is machine-precision on Ψ itself — the sweep
//! loop stops when Ψ stops STRICTLY decreasing by more than Ψ₀·ε₃₂ — never an
//! iteration-count tunable. A Ψ increase between sweeps is a typed error (the
//! caller's auto-disable seam), because on this objective it can only mean a defect.

use rayon::prelude::*;

/// Typed, grade-weighted, degree-normalized adjacency over the SEMANTIC ROW space
/// (row index = position in the tier's row universe, NOT a node id): CSR with one
/// f32 weight per directed edge. Weights arrive fully folded — relation weight ×
/// grade × 1/deg — non-negative and finite; a symmetric relation appears in both
/// directions.
pub struct RetroEdges {
  /// Row `i`'s neighbors live at `targets[offsets[i]..offsets[i+1]]` (len n+1).
  pub offsets: Vec<u64>,
  pub targets: Vec<u32>,
  pub weights: Vec<f32>,
}

impl RetroEdges {
  /// An edgeless graph over `n` rows (retrofit degenerates to the identity).
  pub fn empty(n: usize) -> RetroEdges {
    RetroEdges {
      offsets: vec![0; n + 1],
      targets: Vec::new(),
      weights: Vec::new(),
    }
  }

  fn validate(&self, n: usize) -> Result<(), String> {
    if self.offsets.len() != n + 1 {
      return Err(format!(
        "retrofit edges: {} offsets for {n} rows (want n+1)",
        self.offsets.len()
      ));
    }
    if self.offsets.first() != Some(&0) {
      return Err("retrofit edges: offsets must start at 0".to_string());
    }
    for window in self.offsets.windows(2) {
      if window[1] < window[0] {
        return Err("retrofit edges: offsets not monotone".to_string());
      }
    }
    let total = *self.offsets.last().unwrap_or(&0) as usize;
    if self.targets.len() != total || self.weights.len() != total {
      return Err(format!(
        "retrofit edges: {} targets / {} weights for {total} slots",
        self.targets.len(),
        self.weights.len()
      ));
    }
    if self.targets.iter().any(|&t| t as usize >= n) {
      return Err("retrofit edges: target row out of range".to_string());
    }
    if self.weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
      return Err("retrofit edges: weights must be finite and non-negative".to_string());
    }
    Ok(())
  }
}

/// What one retrofit run did — sweeps taken and the Ψ descent, for provenance and
/// phase stamps. `final_psi ≤ initial_psi` always (an increase is an error instead).
pub struct RetrofitReport {
  pub sweeps: usize,
  pub initial_psi: f64,
  pub final_psi: f64,
}

/// Fixed-order Ψ evaluation: per-row contributions accumulate in f64, rows fold in
/// fixed 4096-row chunks combined in chunk order — the same bits at any thread count
/// (the crate's standard deterministic-reduction shape).
#[cfg(test)]
fn psi(x: &[f32], anchors: &[f32], dim: usize, edges: &RetroEdges) -> f64 {
  const CHUNK_ROWS: usize = 4096;
  let partials: Vec<f64> = x
    .par_chunks(CHUNK_ROWS * dim)
    .enumerate()
    .map(|(chunk_index, rows)| {
      let mut total = 0.0f64;
      for (local, row) in rows.chunks_exact(dim).enumerate() {
        let i = chunk_index * CHUNK_ROWS + local;
        let anchor = &anchors[i * dim..(i + 1) * dim];
        for (value, target) in row.iter().zip(anchor) {
          let diff = *value as f64 - *target as f64;
          total += diff * diff;
        }
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        for slot in start..end {
          let neighbor = edges.targets[slot] as usize;
          let weight = edges.weights[slot] as f64;
          let other = &x[neighbor * dim..(neighbor + 1) * dim];
          let mut distance = 0.0f64;
          for (value, other_value) in row.iter().zip(other) {
            let diff = *value as f64 - *other_value as f64;
            distance += diff * diff;
          }
          // Each undirected edge appears in BOTH CSR directions; the objective counts
          // it ONCE (the convention whose row minimizer is exactly `sweep`'s update —
          // evaluating the double-counted form against that update is inconsistent
          // and reads as a spurious "Ψ increase").
          total += 0.5 * weight * distance;
        }
      }
      total
    })
    .collect();
  partials.iter().sum()
}

/// One Jacobi sweep: X_{t+1}[i] = (qᵢ + Σⱼ wᵢⱼ·X_t[j]) / (1 + Σⱼ wᵢⱼ) — the paper's
/// closed-form row minimizer with αᵢ = 1. Rows are independent (write-disjoint,
/// read-only X_t), so parallelism cannot change a bit. Edge-outer / component-inner
/// traversal fetches each neighbor row contiguously once while executing the identical
/// per-component f64 summation order as the component-outer definition.
#[cfg(test)]
fn sweep(x: &[f32], anchors: &[f32], dim: usize, edges: &RetroEdges, next: &mut [f32]) {
  next
    .par_chunks_mut(dim)
    .enumerate()
    .for_each_init(
      || vec![0.0f64; dim],
      |acc, (i, row_out)| {
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        let anchor = &anchors[i * dim..(i + 1) * dim];
        if start == end {
          row_out.copy_from_slice(anchor);
          return;
        }
        for (slot_acc, &anc) in acc.iter_mut().zip(anchor) {
          *slot_acc = anc as f64;
        }
        let mut weight_sum = 0.0f64;
        for slot in start..end {
          let weight = edges.weights[slot] as f64;
          weight_sum += weight;
          let neighbor = edges.targets[slot] as usize;
          let other = &x[neighbor * dim..(neighbor + 1) * dim];
          for (slot_acc, &val) in acc.iter_mut().zip(other) {
            *slot_acc += weight * val as f64;
          }
        }
        let denominator = 1.0 + weight_sum;
        for (slot_out, &sum) in row_out.iter_mut().zip(acc.iter()) {
          *slot_out = (sum / denominator) as f32;
        }
      },
    );
}

/// Spectral-radius upper bound ρ < 1 of the Jacobi iteration matrix D⁻¹W by Gershgorin's
/// circle theorem: `ρ = max_i (Σ_j w_ij) / (alpha + Σ_j w_ij)` over unclamped rows.
/// Exact closed form with zero estimation and zero tunable constants; deterministic.
fn gershgorin_rho(edges: &RetroEdges, clamped: Option<&[bool]>, alpha: f64) -> f64 {
  let n = edges.offsets.len().saturating_sub(1);
  let mut rho = 0.0f64;
  for i in 0..n {
    if clamped.is_some_and(|c| c[i]) {
      continue;
    }
    let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
    if start == end {
      continue;
    }
    let mut deg = 0.0f64;
    for slot in start..end {
      deg += edges.weights[slot] as f64;
    }
    let r = deg / (alpha + deg);
    if r > rho {
      rho = r;
    }
  }
  rho
}

/// Stage row `i` of a `dim`-wide f32 matrix into cache ahead of its use. The 64 B stride
/// covers both 64 B (x86) and 128 B (Apple Silicon) cache lines, as in
/// [`crate::qmatrix::QuantMatrix::prefetch_row`].
#[inline]
fn prefetch_row(m: &[f32], i: usize, dim: usize) {
  let row = &m[i * dim..(i + 1) * dim];
  let base = row.as_ptr().cast::<u8>();
  let bytes = std::mem::size_of_val(row);
  let mut off = 0usize;
  while off < bytes {
    vorpal_mem::prefetch_read(base.wrapping_add(off));
    off += 64;
  }
}

/// The fixed inputs of one solve — everything but the iterate. `anchors` is `n × dim`
/// row-major over the edges' row space; rows with `clamped[i]` stay at their anchors.
struct Problem<'a> {
  anchors: &'a [f32],
  dim: usize,
  edges: &'a RetroEdges,
  clamped: Option<&'a [bool]>,
  alpha: f64,
}

/// One Chebyshev-extrapolated Jacobi sweep (Golub & Varga 1961): computes
/// `X_{k+1}[i] = ω · (J_i(X_k) − X_{k-1}[i]) + X_{k-1}[i]` directly in-place over
/// `prev_and_next` (which enters holding `X_{k-1}` and exits holding `X_{k+1}`), using
/// ZERO extra working buffer. Rows are independent and write-disjoint → bit-identical
/// at any thread count. With `settled`, `prev_and_next` already holds the anchor on every
/// clamped or edgeless row (an earlier sweep wrote it there), so those rows are skipped.
fn sweep_chebyshev(problem: &Problem, x: &[f32], omega: f64, settled: bool, prev_and_next: &mut [f32]) {
  let Problem {
    anchors,
    dim,
    edges,
    clamped,
    alpha,
  } = *problem;
  prev_and_next
    .par_chunks_mut(dim)
    .enumerate()
    .for_each_init(
      || vec![0.0f64; dim],
      |acc, (i, row_buf)| {
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        if clamped.is_some_and(|c| c[i]) || start == end {
          if !settled {
            row_buf.copy_from_slice(&anchors[i * dim..(i + 1) * dim]);
          }
          return;
        }
        let anchor = &anchors[i * dim..(i + 1) * dim];
        for (slot_acc, &anc) in acc.iter_mut().zip(anchor) {
          *slot_acc = alpha * anc as f64;
        }
        let mut weight_sum = 0.0f64;
        for slot in start..end {
          if slot + 1 < end {
            prefetch_row(x, edges.targets[slot + 1] as usize, dim);
          }
          let weight = edges.weights[slot] as f64;
          weight_sum += weight;
          let neighbor = edges.targets[slot] as usize;
          let other = &x[neighbor * dim..(neighbor + 1) * dim];
          for (slot_acc, &val) in acc.iter_mut().zip(other) {
            *slot_acc += weight * val as f64;
          }
        }
        let denominator = alpha + weight_sum;
        for (slot_buf, &sum) in row_buf.iter_mut().zip(acc.iter()) {
          let jacobi = sum / denominator;
          let prev = *slot_buf as f64;
          *slot_buf = (omega * (jacobi - prev) + prev) as f32;
        }
      },
    );
}

/// Plain Jacobi sweep parameterized by optional `clamped` mask and `alpha` weight. With
/// `settled`, `next` already holds the anchor on every clamped or edgeless row.
fn sweep_masked(problem: &Problem, x: &[f32], settled: bool, next: &mut [f32]) {
  let Problem {
    anchors,
    dim,
    edges,
    clamped,
    alpha,
  } = *problem;
  next
    .par_chunks_mut(dim)
    .enumerate()
    .for_each_init(
      || vec![0.0f64; dim],
      |acc, (i, row_out)| {
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        if clamped.is_some_and(|c| c[i]) || start == end {
          if !settled {
            row_out.copy_from_slice(&anchors[i * dim..(i + 1) * dim]);
          }
          return;
        }
        let anchor = &anchors[i * dim..(i + 1) * dim];
        for (slot_acc, &anc) in acc.iter_mut().zip(anchor) {
          *slot_acc = alpha * anc as f64;
        }
        let mut weight_sum = 0.0f64;
        for slot in start..end {
          if slot + 1 < end {
            prefetch_row(x, edges.targets[slot + 1] as usize, dim);
          }
          let weight = edges.weights[slot] as f64;
          weight_sum += weight;
          let neighbor = edges.targets[slot] as usize;
          let other = &x[neighbor * dim..(neighbor + 1) * dim];
          for (slot_acc, &val) in acc.iter_mut().zip(other) {
            *slot_acc += weight * val as f64;
          }
        }
        let denominator = alpha + weight_sum;
        for (slot_out, &sum) in row_out.iter_mut().zip(acc.iter()) {
          *slot_out = (sum / denominator) as f32;
        }
      },
    );
}

/// Fixed-order Ψ evaluation parameterized by optional `clamped` mask and `alpha` weight:
/// `Σ_{i free} α·‖xᵢ − qᵢ‖² + Σ_{(i,j)} ½ wᵢⱼ·‖xᵢ − xⱼ‖²`. With `edgeless_at_anchor`
/// (true of any matrix a sweep wrote), every edgeless row equals its anchor bit-for-bit,
/// so its term is exactly `+0.0` and the row is skipped without changing the sum.
fn psi_masked(problem: &Problem, x: &[f32], edgeless_at_anchor: bool) -> f64 {
  let Problem {
    anchors,
    dim,
    edges,
    clamped,
    alpha,
  } = *problem;
  const CHUNK_ROWS: usize = 4096;
  let partials: Vec<f64> = x
    .par_chunks(CHUNK_ROWS * dim)
    .enumerate()
    .map(|(chunk_index, rows)| {
      let mut total = 0.0f64;
      for (local, row) in rows.chunks_exact(dim).enumerate() {
        let i = chunk_index * CHUNK_ROWS + local;
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        if edgeless_at_anchor && start == end {
          continue;
        }
        if !clamped.is_some_and(|c| c[i]) {
          let anchor = &anchors[i * dim..(i + 1) * dim];
          let mut anc_dist = 0.0f64;
          for (value, target) in row.iter().zip(anchor) {
            let diff = *value as f64 - *target as f64;
            anc_dist += diff * diff;
          }
          total += alpha * anc_dist;
        }
        for slot in start..end {
          if slot + 1 < end {
            prefetch_row(x, edges.targets[slot + 1] as usize, dim);
          }
          let neighbor = edges.targets[slot] as usize;
          let weight = edges.weights[slot] as f64;
          let other = &x[neighbor * dim..(neighbor + 1) * dim];
          let mut distance = 0.0f64;
          for (value, other_value) in row.iter().zip(other) {
            let diff = *value as f64 - *other_value as f64;
            distance += diff * diff;
          }
          total += 0.5 * weight * distance;
        }
      }
      total
    })
    .collect();
  partials.iter().sum()
}

/// Shared solver driver for [`retrofit_into`] and [`retrofit_clamped_into`]:
/// Golub–Varga Chebyshev semi-iterative acceleration using the closed-form Gershgorin
/// bound `ρ = max_i deg_i / (α + deg_i)`, with zero extra buffer (overwriting `X_{k-1}`
/// in place) and automatic monotone-Ψ fallback to proven plain Jacobi if an extrapolated
/// step ever overshoots near the f32 representability floor.
fn retrofit_core(
  anchors: &[f32],
  clamped: Option<&[bool]>,
  alpha: f64,
  x: &mut [f32],
  next: &mut [f32],
  dim: usize,
  edges: &RetroEdges,
) -> Result<RetrofitReport, String> {
  if dim == 0 {
    return Err("retrofit: zero dimension".to_string());
  }
  if anchors.len() % dim != 0 {
    return Err("retrofit: anchor matrix not row-shaped".to_string());
  }
  if x.len() != anchors.len() || next.len() != anchors.len() {
    return Err("retrofit: working buffers must be anchor-sized".to_string());
  }
  if !alpha.is_finite() || alpha <= 0.0 {
    return Err(format!("retrofit: alpha must be finite and positive, got {alpha}"));
  }
  if anchors.iter().any(|v| !v.is_finite()) {
    return Err("retrofit: non-finite anchor".to_string());
  }
  let n = anchors.len() / dim;
  if let Some(mask) = clamped
    && mask.len() != n
  {
    return Err(format!("retrofit: clamped mask len {} ≠ {n} rows", mask.len()));
  }
  edges.validate(n)?;
  let problem = Problem {
    anchors,
    dim,
    edges,
    clamped,
    alpha,
  };
  solve(&problem, gershgorin_rho(edges, clamped, alpha), x, next)
}

/// The solver loop over a validated [`Problem`], with `rho` its Gershgorin bound.
/// `x` enters holding X₀ and always ends holding the refined matrix.
fn solve(problem: &Problem, rho: f64, x: &mut [f32], next: &mut [f32]) -> Result<RetrofitReport, String> {
  let initial_psi = psi_masked(problem, x, false);
  let floor = initial_psi * f32::EPSILON as f64;
  let rho_sq = rho * rho;
  let mut use_cheb = rho > 1e-6;
  let mut omega = 1.0f64;
  let mut previous_psi = initial_psi;
  let mut sweeps = 0usize;
  let mut in_next = false;
  // Sweeps alternate destinations (`next`, then `x`, then `next`, ...), and every sweep
  // writes the anchor into clamped and edgeless rows; from the third sweep on, the
  // destination already holds them.
  let settled = |sweeps: usize| sweeps >= 2;
  let (mut current, mut scratch) = (x, next);
  loop {
    let current_psi = if sweeps == 0 || !use_cheb {
      sweep_masked(problem, current, settled(sweeps), scratch);
      std::mem::swap(&mut current, &mut scratch);
      in_next = !in_next;
      sweeps += 1;
      let p = psi_masked(problem, current, true);
      if p > previous_psi {
        return Err(format!(
          "retrofit: Ψ increased at sweep {sweeps} ({previous_psi} → {p})"
        ));
      }
      p
    } else {
      // `current` holds X_k; `scratch` holds X_{k-1}. Overwrite `scratch` with X_{k+1}.
      omega = if sweeps == 1 {
        1.0 / (1.0 - 0.5 * rho_sq)
      } else {
        1.0 / (1.0 - 0.25 * rho_sq * omega)
      };
      sweep_chebyshev(problem, current, omega, settled(sweeps), scratch);
      let cand_psi = psi_masked(problem, scratch, true);
      if cand_psi <= previous_psi {
        std::mem::swap(&mut current, &mut scratch);
        in_next = !in_next;
        sweeps += 1;
        cand_psi
      } else {
        // Extrapolated step overshot near machine floor; `current` STILL holds X_k.
        // Fall back to a proven-descent plain Jacobi step and finish with Jacobi.
        use_cheb = false;
        sweep_masked(problem, current, true, scratch);
        std::mem::swap(&mut current, &mut scratch);
        in_next = !in_next;
        sweeps += 1;
        let p = psi_masked(problem, current, true);
        if p > previous_psi {
          return Err(format!(
            "retrofit: Ψ increased at sweep {sweeps} ({previous_psi} → {p})"
          ));
        }
        p
      }
    };
    if previous_psi - current_psi <= floor {
      if in_next {
        scratch.copy_from_slice(current);
      }
      return Ok(RetrofitReport {
        sweeps,
        initial_psi,
        final_psi: current_psi,
      });
    }
    previous_psi = current_psi;
  }
}

/// Retrofit over caller-provided working buffers — the scale form: at kernel size the
/// three n×dim regions (anchors, X_t, X_{t+1}) live on [`vorpal_mem::ScratchMmap`]
/// files (the OS pager carries the working set; anonymous RSS stays bounded), and this
/// function only ever sees `&[f32]`/`&mut [f32]`, so scratch-backed and in-RAM runs
/// share every instruction. Contract: `x` and `next` are anchor-sized; `x` starts as a
/// byte-copy of `anchors` (X₀ = Q). The refined matrix always ENDS in `x`.
/// Every number is cited (α = 1, Faruqui 2015) or machine-derived (the ε₃₂ descent
/// floor and Gershgorin ρ for Chebyshev semi-iteration); sweep count is an OUTPUT.
pub fn retrofit_into(
  anchors: &[f32],
  x: &mut [f32],
  next: &mut [f32],
  dim: usize,
  edges: &RetroEdges,
) -> Result<RetrofitReport, String> {
  retrofit_core(anchors, None, 1.0, x, next, dim, edges)
}

/// Clamped-anchor retrofit: rows with `clamped[i] == true` stay bit-identically pinned
/// at `anchors[i]` (infinite anchor weight, e.g. true contextual neural encoder vectors),
/// while free rows (`clamped[i] == false`) pull toward both their distilled priors
/// (weight `alpha_free`) and their graph neighbors, propagating clamped semantics across
/// multi-hop graph edges via Chebyshev semi-iteration.
pub fn retrofit_clamped_into(
  anchors: &[f32],
  clamped: &[bool],
  alpha_free: f64,
  x: &mut [f32],
  next: &mut [f32],
  dim: usize,
  edges: &RetroEdges,
) -> Result<RetrofitReport, String> {
  retrofit_core(anchors, Some(clamped), alpha_free, x, next, dim, edges)
}

/// [`retrofit_clamped_into`] with owned buffers.
pub fn retrofit_clamped_in_ram(
  anchors: &[f32],
  clamped: &[bool],
  alpha_free: f64,
  dim: usize,
  edges: &RetroEdges,
) -> Result<(Vec<f32>, RetrofitReport), String> {
  let mut x = anchors.to_vec();
  let mut next = vec![0.0f32; anchors.len()];
  let report = retrofit_clamped_into(anchors, clamped, alpha_free, &mut x, &mut next, dim, edges)?;
  Ok((x, report))
}

/// [`retrofit_into`] with owned buffers — the test/reference form. Returns the refined
/// matrix.
pub fn retrofit_in_ram(
  anchors: &[f32],
  dim: usize,
  edges: &RetroEdges,
) -> Result<(Vec<f32>, RetrofitReport), String> {
  let mut x = anchors.to_vec();
  let mut next = vec![0.0f32; anchors.len()];
  let report = retrofit_into(anchors, &mut x, &mut next, dim, edges)?;
  Ok((x, report))
}

/// [`retrofit_into`] solved one component stripe at a time, so the three working
/// matrices in RAM are `n × width` instead of `n × dim`. Sweeps run sweep-major across
/// all stripes with a single global Ψ convergence check and global Chebyshev fallback
/// decision, keeping the iterate state for `width < dim` in three flat temporary files
/// (unlinked on drop) so Peak RSS stays `O(n × width)` while producing the exact same
/// per-sweep iterates and stopping sweep as full-width [`retrofit_into`]. With
/// `width ≥ dim`, the single stripe runs directly in RAM with zero temporary files.
///
/// Stripes run over ascending component ranges `[start, start + width)` (the last may
/// be narrower). `load(range, out)` fills `out` (`n × range.len()`, row-major) with the
/// anchor components in `range` once; `store(range, refined)` receives that stripe's
/// refined components in the same layout once after convergence.
pub fn retrofit_striped(
  dim: usize,
  width: usize,
  edges: &RetroEdges,
  load: impl FnMut(std::ops::Range<usize>, &mut [f32]) -> Result<(), String>,
  store: impl FnMut(std::ops::Range<usize>, &[f32]) -> Result<(), String>,
) -> Result<RetrofitReport, String> {
  retrofit_striped_in(None, dim, width, edges, load, store)
}

/// Multi-stripe scratch files are named `vorpal-retro-<pid>-<tag>-<role>`.
const SCRATCH_PREFIX: &str = "vorpal-retro-";
const SCRATCH_ROLES: [&str; 3] = ["anc.f32", "s0.f32", "s1.f32"];

/// Remove `vorpal-retro-<pid>-<tag>-<role>` files under `temp` whose `<pid>` is no longer
/// running: a SIGKILL (OOM kill, `kill -9`, CI timeout) skips the solve's scratch guard.
/// Files of live processes, including this one, are left alone; removal failures are
/// ignored because the next solve retries them.
fn reclaim_orphaned_scratch_files(temp: &std::path::Path) {
  let Ok(entries) = std::fs::read_dir(temp) else {
    return;
  };
  let own = std::process::id();
  for entry in entries.flatten() {
    let name = entry.file_name();
    let owner = name
      .to_str()
      .and_then(|name| name.strip_prefix(SCRATCH_PREFIX))
      .and_then(|rest| rest.split_once('-'))
      .filter(|(_, rest)| {
        rest.split_once('-').is_some_and(|(tag, role)| {
          tag.parse::<u64>().is_ok() && SCRATCH_ROLES.contains(&role)
        })
      })
      .and_then(|(pid, _)| pid.parse::<u32>().ok());
    if let Some(pid) = owner
      && pid != own
      && !crate::vamana::process_alive(pid)
    {
      let _ = std::fs::remove_file(entry.path());
    }
  }
}

/// [`retrofit_striped`] placing multi-stripe iterate scratch files inside `scratch_dir`
/// when provided (falling back to `std::env::temp_dir()`).
pub fn retrofit_striped_in(
  scratch_dir: Option<&std::path::Path>,
  dim: usize,
  width: usize,
  edges: &RetroEdges,
  mut load: impl FnMut(std::ops::Range<usize>, &mut [f32]) -> Result<(), String>,
  mut store: impl FnMut(std::ops::Range<usize>, &[f32]) -> Result<(), String>,
) -> Result<RetrofitReport, String> {
  use std::fs::OpenOptions;
  use std::io::{Read, Seek, SeekFrom, Write};
  use std::sync::atomic::{AtomicU64, Ordering};

  if dim == 0 || width == 0 {
    return Err(format!("retrofit: zero dimension or stripe width ({dim}, {width})"));
  }
  let n = edges.offsets.len().saturating_sub(1);
  edges.validate(n)?;
  let width = width.min(dim);
  let cells = n
    .checked_mul(width)
    .ok_or_else(|| "retrofit: stripe size overflow".to_string())?;
  let ranges: Vec<std::ops::Range<usize>> = (0..dim)
    .step_by(width)
    .map(|start| start..(start + width).min(dim))
    .collect();

  if n == 0 {
    for range in &ranges {
      load(range.clone(), &mut [])?;
    }
    for range in &ranges {
      store(range.clone(), &[])?;
    }
    return Ok(RetrofitReport {
      sweeps: 1,
      initial_psi: 0.0,
      final_psi: 0.0,
    });
  }

  let (mut anchors, mut cur, mut scr) = (
    vec![0.0f32; cells],
    vec![0.0f32; cells],
    vec![0.0f32; cells],
  );
  let rho = gershgorin_rho(edges, None, 1.0);

  if ranges.len() == 1 {
    let range = ranges[0].clone();
    load(range.clone(), &mut anchors)?;
    if anchors.iter().any(|v| !v.is_finite()) {
      return Err("retrofit: non-finite anchor".to_string());
    }
    cur.copy_from_slice(&anchors);
    let problem = Problem {
      anchors: &anchors,
      dim,
      edges,
      clamped: None,
      alpha: 1.0,
    };
    let report = solve(&problem, rho, &mut cur, &mut scr)?;
    store(range, &cur)?;
    return Ok(report);
  }

  // Multi-stripe sweep-major solve: three flat scratch files (`anchors`, `slot0`, `slot1`)
  // keep RAM strictly at `3 × n × width × 4 B` while evaluating global Ψ across all
  // stripes on every sweep.
  let mut stripe_offsets = Vec::with_capacity(ranges.len());
  let mut byte_cursor = 0u64;
  for range in &ranges {
    stripe_offsets.push(byte_cursor);
    let stripe_bytes = (n as u64)
      .checked_mul(range.len() as u64)
      .and_then(|c| c.checked_mul(4))
      .ok_or_else(|| "retrofit: stripe byte offset overflow".to_string())?;
    byte_cursor = byte_cursor
      .checked_add(stripe_bytes)
      .ok_or_else(|| "retrofit: stripe total byte size overflow".to_string())?;
  }

  /// Removes exactly the scratch files this call created.
  struct ScratchFilesGuard(Vec<std::path::PathBuf>);
  impl Drop for ScratchFilesGuard {
    fn drop(&mut self) {
      for p in &self.0 {
        let _ = std::fs::remove_file(p);
      }
    }
  }

  static NEXT_ID: AtomicU64 = AtomicU64::new(0);
  let base_dir = match scratch_dir {
    Some(dir) => dir.to_path_buf(),
    None => {
      let temp = std::env::temp_dir();
      reclaim_orphaned_scratch_files(&temp);
      temp
    }
  };
  let pid = std::process::id();
  let mut guard = ScratchFilesGuard(Vec::with_capacity(SCRATCH_ROLES.len()));
  let mut open_scratch = |role: &str| -> Result<std::fs::File, String> {
    loop {
      let tag = NEXT_ID.fetch_add(1, Ordering::Relaxed);
      let path = base_dir.join(format!("{SCRATCH_PREFIX}{pid}-{tag}-{role}"));
      match OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
      {
        Ok(file) => {
          guard.0.push(path);
          return Ok(file);
        }
        // Left by a crashed process that had this pid: take the next name.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
        Err(e) => return Err(format!("retrofit: creating {}: {e}", path.display())),
      }
    }
  };
  let [anc_role, s0_role, s1_role] = SCRATCH_ROLES;
  let mut f_anc = open_scratch(anc_role)?;
  let mut f_0 = open_scratch(s0_role)?;
  let mut f_1 = open_scratch(s1_role)?;

  let write_f32s = |file: &mut std::fs::File, data: &[f32]| -> Result<(), String> {
    file
      .write_all(bytemuck::cast_slice(data))
      .map_err(|e| format!("retrofit: writing stripe state: {e}"))
  };
  let read_f32s = |file: &mut std::fs::File, data: &mut [f32]| -> Result<(), String> {
    file
      .read_exact(bytemuck::cast_slice_mut(data))
      .map_err(|e| format!("retrofit: reading stripe state: {e}"))
  };
  let seek0 = |file: &mut std::fs::File| -> Result<(), String> {
    file
      .seek(SeekFrom::Start(0))
      .map(|_| ())
      .map_err(|e| format!("retrofit: seeking stripe state: {e}"))
  };

  let rho_sq = rho * rho;
  let mut use_cheb = rho > 1e-6;
  let mut omega = 1.0f64;

  // Sweep 0 (plain Jacobi) fused with initial anchor load and global Ψ₀ evaluation.
  let mut initial_psi = 0.0f64;
  let mut current_psi = 0.0f64;
  for range in &ranges {
    let used = n * range.len();
    let anc = &mut anchors[..used];
    load(range.clone(), anc)?;
    if anc.iter().any(|v| !v.is_finite()) {
      return Err("retrofit: non-finite anchor".to_string());
    }
    let problem = Problem {
      anchors: anc,
      dim: range.len(),
      edges,
      clamped: None,
      alpha: 1.0,
    };
    initial_psi += psi_masked(&problem, anc, false);
    write_f32s(&mut f_anc, anc)?;
    if use_cheb {
      write_f32s(&mut f_0, anc)?;
    }
    let next_s = &mut scr[..used];
    sweep_masked(&problem, anc, false, next_s);
    current_psi += psi_masked(&problem, next_s, true);
    write_f32s(&mut f_1, next_s)?;
  }

  let floor = initial_psi * f32::EPSILON as f64;
  let mut sweeps = 1usize;
  if current_psi > initial_psi {
    return Err(format!(
      "retrofit: Ψ increased at sweep {sweeps} ({initial_psi} → {current_psi})"
    ));
  }
  let mut cur_is_1 = true;

  let mut previous_psi = initial_psi;
  loop {
    if previous_psi - current_psi <= floor {
      let winner = if cur_is_1 { &mut f_1 } else { &mut f_0 };
      seek0(winner)?;
      for range in &ranges {
        let used = n * range.len();
        read_f32s(winner, &mut cur[..used])?;
        store(range.clone(), &cur[..used])?;
      }
      return Ok(RetrofitReport {
        sweeps,
        initial_psi,
        final_psi: current_psi,
      });
    }
    previous_psi = current_psi;

    let (cur_file, prev_file) = if cur_is_1 {
      (&mut f_1, &mut f_0)
    } else {
      (&mut f_0, &mut f_1)
    };
    current_psi = if !use_cheb {
      seek0(&mut f_anc)?;
      seek0(cur_file)?;
      seek0(prev_file)?;
      let mut next_psi = 0.0f64;
      for range in &ranges {
        let used = n * range.len();
        read_f32s(&mut f_anc, &mut anchors[..used])?;
        read_f32s(cur_file, &mut cur[..used])?;
        let problem = Problem {
          anchors: &anchors[..used],
          dim: range.len(),
          edges,
          clamped: None,
          alpha: 1.0,
        };
        sweep_masked(&problem, &cur[..used], false, &mut scr[..used]);
        next_psi += psi_masked(&problem, &scr[..used], true);
        write_f32s(prev_file, &scr[..used])?;
      }
      cur_is_1 = !cur_is_1;
      sweeps += 1;
      if next_psi > previous_psi {
        return Err(format!(
          "retrofit: Ψ increased at sweep {sweeps} ({previous_psi} → {next_psi})"
        ));
      }
      next_psi
    } else {
      omega = if sweeps == 1 {
        1.0 / (1.0 - 0.5 * rho_sq)
      } else {
        1.0 / (1.0 - 0.25 * rho_sq * omega)
      };
      seek0(&mut f_anc)?;
      seek0(cur_file)?;
      seek0(prev_file)?;
      let settled = sweeps >= 2;
      let mut cand_psi = 0.0f64;
      for (s_idx, range) in ranges.iter().enumerate() {
        let used = n * range.len();
        read_f32s(&mut f_anc, &mut anchors[..used])?;
        read_f32s(cur_file, &mut cur[..used])?;
        read_f32s(prev_file, &mut scr[..used])?;
        let problem = Problem {
          anchors: &anchors[..used],
          dim: range.len(),
          edges,
          clamped: None,
          alpha: 1.0,
        };
        sweep_chebyshev(&problem, &cur[..used], omega, settled, &mut scr[..used]);
        cand_psi += psi_masked(&problem, &scr[..used], true);
        prev_file
          .seek(SeekFrom::Start(stripe_offsets[s_idx]))
          .map_err(|e| format!("retrofit: seeking stripe write: {e}"))?;
        write_f32s(prev_file, &scr[..used])?;
      }
      if cand_psi <= previous_psi {
        cur_is_1 = !cur_is_1;
        sweeps += 1;
        cand_psi
      } else {
        // Global Chebyshev step overshot near machine floor; `cur_file` still holds X_k.
        // Fall back to plain Jacobi globally, matching `solve`.
        use_cheb = false;
        seek0(&mut f_anc)?;
        seek0(cur_file)?;
        seek0(prev_file)?;
        let mut next_psi = 0.0f64;
        for range in &ranges {
          let used = n * range.len();
          read_f32s(&mut f_anc, &mut anchors[..used])?;
          read_f32s(cur_file, &mut cur[..used])?;
          let problem = Problem {
            anchors: &anchors[..used],
            dim: range.len(),
            edges,
            clamped: None,
            alpha: 1.0,
          };
          sweep_masked(&problem, &cur[..used], false, &mut scr[..used]);
          next_psi += psi_masked(&problem, &scr[..used], true);
          write_f32s(prev_file, &scr[..used])?;
        }
        cur_is_1 = !cur_is_1;
        sweeps += 1;
        if next_psi > previous_psi {
          return Err(format!(
            "retrofit: Ψ increased at sweep {sweeps} ({previous_psi} → {next_psi})"
          ));
        }
        next_psi
      }
    };
  }
}

// ---------------------------------------------------------------------------------
// Stage 2.5 (conditional): NUDGE-style constrained direct step (Zeighami et al.
// 2024 adapted to graph positives and an L2 row space). NUDGE's insight: optimize
// the STORED vectors directly toward their positives, but only inside a bounded
// region of their pre-trained positions — unconstrained direct optimization
// degenerates. Their closed-form solution moves each vector exactly γ along its
// aggregated positive direction (NUDGE-M), with a normalization constraint against
// degeneracy (NUDGE-N). Here the positives are the SAME typed, grade-weighted,
// hub-pruned edges the retrofit uses, the step happens once in Stage-2 space, and
// the non-degeneracy constraint becomes NORM PRESERVATION: this crate's rows live
// under exact-L2 rerank, so each row keeps its Stage-2 length and only its
// DIRECTION moves — out = ‖x₂‖ · normalize(x₂ + γ·ĝ), a pure rotation toward the
// weighted neighbor direction, bounded by γ before re-projection.
// ---------------------------------------------------------------------------------

/// What one nudge pass did, for provenance and phase stamps.
pub struct NudgeReport {
  /// Rows that actually moved (had edges and a nonzero aggregated direction).
  pub moved: usize,
  /// The ball radius applied (pre-projection step length for every moved row).
  pub gamma: f64,
}

/// The median L2 displacement the retrofit itself produced, over rows it MOVED
/// (displacement > 0; edgeless rows sit exactly at their anchors and carry no
/// scale information). This is the content-derived scale for the nudge ball
/// radius — "a step comparable to what the retrofit already did" — so γ needs no
/// hand-picked magnitude. Zero when the retrofit moved nothing (callers skip the
/// stage and say so). Deterministic: per-row f64 sums in component order, one
/// ascending sort by total order.
pub fn median_displacement(anchors: &[f32], x: &[f32], dim: usize) -> Result<f64, String> {
  if dim == 0 {
    return Err("median displacement: zero dimension".to_string());
  }
  if anchors.len() % dim != 0 || x.len() != anchors.len() {
    return Err("median displacement: matrices must be row-shaped and equal-sized".to_string());
  }
  use rayon::prelude::*;
  let mut moved: Vec<f64> = anchors
    .par_chunks(dim)
    .zip(x.par_chunks(dim))
    .map(|(anchor, row)| {
      let mut total = 0.0f64;
      for (a, b) in anchor.iter().zip(row) {
        let diff = *a as f64 - *b as f64;
        total += diff * diff;
      }
      total.sqrt()
    })
    .filter(|displacement| *displacement > 0.0)
    .collect();
  if moved.is_empty() {
    return Ok(0.0);
  }
  moved.sort_unstable_by(|a, b| a.total_cmp(b));
  Ok(moved[moved.len() / 2])
}

/// One constrained direct step over the whole matrix: for each row with edges,
/// aggregate the weighted neighbor direction g (f64, slot order), take the bounded
/// step x₂ + γ·ĝ, and re-project to the row's OWN Stage-2 norm. Rows without edges,
/// with a zero aggregated direction, or with zero norm copy through untouched — the
/// nudge may move a row's direction, never invent one. Rows are write-disjoint and
/// read only `x2`, so parallelism cannot change a bit.
pub fn nudge_into(
  x2: &[f32],
  out: &mut [f32],
  dim: usize,
  edges: &RetroEdges,
  gamma: f64,
) -> Result<NudgeReport, String> {
  if dim == 0 {
    return Err("nudge: zero dimension".to_string());
  }
  if x2.len() % dim != 0 || out.len() != x2.len() {
    return Err("nudge: working buffers must be row-shaped and equal-sized".to_string());
  }
  if !gamma.is_finite() || gamma < 0.0 {
    return Err(format!("nudge: ball radius must be finite and non-negative, got {gamma}"));
  }
  let n = x2.len() / dim;
  edges.validate(n)?;
  if x2.iter().any(|v| !v.is_finite()) {
    return Err("nudge: non-finite input row".to_string());
  }
  use rayon::prelude::*;
  let moved = std::sync::atomic::AtomicUsize::new(0);
  out
    .par_chunks_mut(dim)
    .enumerate()
    .for_each(|(i, row_out)| {
      let row = &x2[i * dim..(i + 1) * dim];
      let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
      if start == end || gamma == 0.0 {
        row_out.copy_from_slice(row);
        return;
      }
      let mut norm2 = 0.0f64;
      for value in row {
        norm2 += *value as f64 * *value as f64;
      }
      let radius = norm2.sqrt();
      if radius == 0.0 {
        // A zero-signal row stays zero — the retrofit's own anchoring law.
        row_out.copy_from_slice(row);
        return;
      }
      // Aggregated positive direction, slot order (deterministic).
      let mut direction = vec![0.0f64; dim];
      for slot in start..end {
        let neighbor = edges.targets[slot] as usize;
        let weight = edges.weights[slot] as f64;
        let other = &x2[neighbor * dim..(neighbor + 1) * dim];
        for (component, value) in direction.iter_mut().zip(other) {
          *component += weight * *value as f64;
        }
      }
      let mut direction_norm2 = 0.0f64;
      for component in &direction {
        direction_norm2 += component * component;
      }
      let direction_norm = direction_norm2.sqrt();
      if direction_norm == 0.0 {
        row_out.copy_from_slice(row);
        return;
      }
      // Bounded step, then re-projection to the row's own Stage-2 norm.
      let mut candidate = vec![0.0f64; dim];
      let step = gamma / direction_norm;
      for ((slot, value), component) in candidate.iter_mut().zip(row).zip(&direction) {
        *slot = *value as f64 + step * component;
      }
      let mut candidate_norm2 = 0.0f64;
      for slot in &candidate {
        candidate_norm2 += slot * slot;
      }
      let candidate_norm = candidate_norm2.sqrt();
      if candidate_norm == 0.0 {
        row_out.copy_from_slice(row);
        return;
      }
      let rescale = radius / candidate_norm;
      for (slot_out, slot) in row_out.iter_mut().zip(&candidate) {
        *slot_out = (slot * rescale) as f32;
      }
      moved.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
  Ok(NudgeReport {
    moved: moved.into_inner(),
    gamma,
  })
}

#[cfg(test)]
mod nudge_tests {
  use super::*;

  fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    v.iter().map(|x| (*x as f64 / norm) as f32).collect()
  }

  fn two_row_edges() -> RetroEdges {
    RetroEdges {
      offsets: vec![0, 1, 2, 2],
      targets: vec![1, 0],
      weights: vec![1.0, 1.0],
    }
  }

  fn norm_of(row: &[f32]) -> f64 {
    row.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt()
  }

  #[test]
  fn gamma_zero_and_edgeless_rows_are_bitwise_identity() {
    let dim = 3;
    let mut x2 = unit(&[1.0, 0.2, 0.0]);
    x2.extend(unit(&[0.0, 1.0, 0.3]));
    x2.extend(unit(&[0.5, 0.5, 0.5]));
    let edges = two_row_edges();
    let mut out = vec![0.0f32; x2.len()];
    let report = nudge_into(&x2, &mut out, dim, &edges, 0.0).unwrap();
    assert_eq!(report.moved, 0);
    assert_eq!(out, x2, "γ=0 must be the identity, bit for bit");
    let report = nudge_into(&x2, &mut out, dim, &edges, 0.1).unwrap();
    assert_eq!(report.moved, 2);
    assert_eq!(&out[2 * dim..], &x2[2 * dim..], "edgeless row must copy through untouched");
    assert_ne!(&out[..dim], &x2[..dim], "an edged row must move");
  }

  #[test]
  fn nudge_preserves_each_rows_norm_and_respects_the_ball() {
    let dim = 4;
    let mut x2 = unit(&[1.0, 0.1, 0.0, 0.0]);
    x2.extend(unit(&[0.0, 1.0, 0.2, 0.0]));
    // A deliberately sub-unit row (retrofit output norms are ≤ 1): scaled by 0.6.
    let sub: Vec<f32> = unit(&[0.3, 0.0, 1.0, 0.4]).iter().map(|v| v * 0.6).collect();
    x2.extend(sub);
    let edges = RetroEdges {
      offsets: vec![0, 2, 3, 4],
      targets: vec![1, 2, 0, 1],
      weights: vec![0.7, 0.3, 1.0, 0.5],
    };
    let gamma = 0.05;
    let mut out = vec![0.0f32; x2.len()];
    let report = nudge_into(&x2, &mut out, dim, &edges, gamma).unwrap();
    assert_eq!(report.moved, 3);
    for i in 0..3 {
      let before = &x2[i * dim..(i + 1) * dim];
      let after = &out[i * dim..(i + 1) * dim];
      let (nb, na) = (norm_of(before), norm_of(after));
      assert!((nb - na).abs() < 1e-6 * nb.max(1.0), "row {i}: norm {nb} → {na} must be preserved");
      // Pre-projection step is exactly γ; projection back to the sphere of radius
      // ‖x₂‖ at most doubles it for γ < ‖x₂‖ — the loose ball bound.
      let mut dist2 = 0.0f64;
      for (a, b) in before.iter().zip(after) {
        dist2 += (*a as f64 - *b as f64).powi(2);
      }
      assert!(dist2.sqrt() <= 2.0 * gamma + 1e-6, "row {i} left the ball: {}", dist2.sqrt());
    }
  }

  #[test]
  fn nudge_is_deterministic_across_runs() {
    let dim = 8;
    let mut x2 = Vec::new();
    for row in 0..64 {
      let mut base = vec![0.0f32; dim];
      for (component, slot) in base.iter_mut().enumerate() {
        *slot = ((row * 31 + component * 7) % 13) as f32 - 6.0;
      }
      x2.extend(unit(&base));
    }
    let mut offsets = vec![0u64];
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    for row in 0..64u32 {
      targets.push((row + 1) % 64);
      weights.push(0.5 + (row % 3) as f32 * 0.25);
      targets.push((row + 7) % 64);
      weights.push(0.25);
      offsets.push(targets.len() as u64);
    }
    let edges = RetroEdges { offsets, targets, weights };
    let mut first = vec![0.0f32; x2.len()];
    let mut second = vec![0.0f32; x2.len()];
    nudge_into(&x2, &mut first, dim, &edges, 0.07).unwrap();
    nudge_into(&x2, &mut second, dim, &edges, 0.07).unwrap();
    assert_eq!(first, second, "nudge must be bitwise reproducible");
  }

  #[test]
  fn median_displacement_is_the_middle_moved_row() {
    let dim = 2;
    let anchors = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0];
    // Displacements: 0 (unmoved), 0.5, 1.0, 2.0 → moved = [0.5, 1.0, 2.0], median 1.0.
    let x = vec![1.0f32, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0];
    let median = median_displacement(&anchors, &x, dim).unwrap();
    assert!((median - 1.0).abs() < 1e-12, "median {median}");
    let untouched = median_displacement(&anchors, &anchors, dim).unwrap();
    assert_eq!(untouched, 0.0, "no moved rows → zero scale");
  }
}

// ---------------------------------------------------------------------------------
// The plan's SECOND penalty form: per-relation linear maps (functional retrofitting,
// Lengerich et al. 2018), restricted to DIAGONAL A_r. Dense d×d maps cost d² per
// edge per pass — ~5.5×10¹¹ flops at kernel scale, two orders past the stage budget
// — while a diagonal map keeps the pairwise penalty ‖A_r xᵢ − xⱼ‖² component-
// decoupled: the same Jacobi skeleton, the same termination law, and the SAME descent
// proof shape. Per component with scale a, the edge Hessian off-diagonal is −w·a and
// the descent form contributes w·(a·xᵢ + xⱼ)² ≥ 0 for ANY sign of a — the signless
// argument verbatim. The fit is closed-form per relation per dimension (1-D least
// squares over the relation's directed pairs), so no ridge constant exists: a
// dimension whose normal-equation denominator sits below the relation's own
// numerical floor (max-denominator × ε₃₂ — the crate's standard dependence
// criterion) keeps a = 1, falling back to the identity form exactly where the data
// cannot determine a map.
// ---------------------------------------------------------------------------------

/// DIRECTED, relation-annotated adjacency over the semantic row space: both views of
/// every directed edge (out and in), each slot carrying the folded weight (relation
/// weight × grade × symmetric degree normalization), the base relation id, and
/// whether the slot is the OUT view (row is the edge's source). The out view of each
/// edge appears exactly once — fits and Ψ walk it to count each directed edge once.
pub struct FunctionalEdges {
  /// Row `i`'s slots live at `[offsets[i]..offsets[i+1]]` (len n+1).
  pub offsets: Vec<u64>,
  pub targets: Vec<u32>,
  pub weights: Vec<f32>,
  /// Base relation id per slot (the EdgeType low byte, opaque here).
  pub relation: Vec<u8>,
  /// True where this slot is the edge's OUT view (row = source).
  pub outgoing: Vec<bool>,
}

impl FunctionalEdges {
  fn validate(&self, n: usize) -> Result<(), String> {
    if self.offsets.len() != n + 1 {
      return Err(format!(
        "functional edges: {} offsets for {n} rows (want n+1)",
        self.offsets.len()
      ));
    }
    if self.offsets.first() != Some(&0) {
      return Err("functional edges: offsets must start at 0".to_string());
    }
    for window in self.offsets.windows(2) {
      if window[1] < window[0] {
        return Err("functional edges: offsets not monotone".to_string());
      }
    }
    let total = *self.offsets.last().unwrap_or(&0) as usize;
    if self.targets.len() != total
      || self.weights.len() != total
      || self.relation.len() != total
      || self.outgoing.len() != total
    {
      return Err("functional edges: column lengths disagree with the offsets".to_string());
    }
    if self.targets.iter().any(|&t| t as usize >= n) {
      return Err("functional edges: target row out of range".to_string());
    }
    if self.weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
      return Err("functional edges: weights must be finite and non-negative".to_string());
    }
    Ok(())
  }
}

/// Per-relation diagonal scales: index by relation id; `None` (or an id past the end)
/// means the identity map. Produced by [`fit_diagonal_maps`].
pub type DiagonalMaps = Vec<Option<Vec<f32>>>;

#[inline]
fn scale_of(scales: &DiagonalMaps, relation: u8, component: usize) -> f32 {
  scales
    .get(relation as usize)
    .and_then(|map| map.as_ref())
    .and_then(|map| map.get(component))
    .copied()
    .unwrap_or(1.0)
}

/// Closed-form diagonal fit: for each relation r and dimension c, the 1-D weighted
/// least squares aᵣc = Σ w·xᵢc·xⱼc / Σ w·xᵢc² over r's directed pairs (i → j, the
/// OUT view — each edge once). Deterministic (fixed 4096-row chunks folded in chunk
/// order). Dimensions the data cannot determine — denominator at or below the
/// relation's max-denominator × ε₃₂, the crate's dependence criterion — keep a = 1;
/// relations with no pairs (or no determined dimension) map to `None` = identity.
pub fn fit_diagonal_maps(
  anchors: &[f32],
  dim: usize,
  edges: &FunctionalEdges,
) -> Result<DiagonalMaps, String> {
  if dim == 0 {
    return Err("diagonal fit: zero dimension".to_string());
  }
  if anchors.len() % dim != 0 {
    return Err("diagonal fit: anchor matrix not row-shaped".to_string());
  }
  let n = anchors.len() / dim;
  edges.validate(n)?;
  const CHUNK_ROWS: usize = 4096;
  let chunk_count = n.div_ceil(CHUNK_ROWS).max(1);
  type Partial = Vec<Option<(Vec<f64>, Vec<f64>)>>; // per relation: (Σ w·xi·xj, Σ w·xi²)
  let partials: Vec<Partial> = (0..chunk_count)
    .into_par_iter()
    .map(|chunk| {
      let start = chunk * CHUNK_ROWS;
      let end = ((chunk + 1) * CHUNK_ROWS).min(n);
      let mut local: Partial = vec![None; 256];
      for row in start..end {
        let own = &anchors[row * dim..(row + 1) * dim];
        let (slot_start, slot_end) = (edges.offsets[row] as usize, edges.offsets[row + 1] as usize);
        for slot in slot_start..slot_end {
          if !edges.outgoing[slot] {
            continue;
          }
          let weight = edges.weights[slot] as f64;
          let neighbor = edges.targets[slot] as usize;
          let other = &anchors[neighbor * dim..(neighbor + 1) * dim];
          let entry = local[edges.relation[slot] as usize]
            .get_or_insert_with(|| (vec![0.0f64; dim], vec![0.0f64; dim]));
          for component in 0..dim {
            let source = own[component] as f64;
            entry.0[component] += weight * source * other[component] as f64;
            entry.1[component] += weight * source * source;
          }
        }
      }
      local
    })
    .collect();
  let mut numerator: Partial = vec![None; 256];
  for partial in partials {
    for (slot, local) in partial.into_iter().enumerate() {
      if let Some((num, den)) = local {
        let entry = numerator[slot].get_or_insert_with(|| (vec![0.0f64; dim], vec![0.0f64; dim]));
        for component in 0..dim {
          entry.0[component] += num[component];
          entry.1[component] += den[component];
        }
      }
    }
  }
  let mut maps: DiagonalMaps = vec![None; 256];
  for (slot, sums) in numerator.into_iter().enumerate() {
    let Some((num, den)) = sums else { continue };
    let den_max = den.iter().cloned().fold(0.0f64, f64::max);
    if den_max <= 0.0 {
      continue; // relation carried no determinable signal at all
    }
    let floor = den_max * f32::EPSILON as f64;
    let mut map = vec![1.0f32; dim];
    let mut determined = false;
    for component in 0..dim {
      if den[component] > floor {
        let scale = (num[component] / den[component]) as f32;
        if scale.is_finite() {
          map[component] = scale;
          determined = true;
        }
      }
    }
    if determined {
      maps[slot] = Some(map);
    }
  }
  Ok(maps)
}

/// Fixed-order Ψ for the functional objective, evaluated ONCE per directed edge (the
/// out view): Σᵢ‖xᵢ−qᵢ‖² + Σ_{i→j} w·‖a∘xᵢ − xⱼ‖². Same deterministic chunk shape as
/// the identity evaluator.
fn psi_functional(
  x: &[f32],
  anchors: &[f32],
  dim: usize,
  edges: &FunctionalEdges,
  scales: &DiagonalMaps,
) -> f64 {
  const CHUNK_ROWS: usize = 4096;
  let partials: Vec<f64> = x
    .par_chunks(CHUNK_ROWS * dim)
    .enumerate()
    .map(|(chunk_index, rows)| {
      let mut total = 0.0f64;
      for (local, row) in rows.chunks_exact(dim).enumerate() {
        let i = chunk_index * CHUNK_ROWS + local;
        let anchor = &anchors[i * dim..(i + 1) * dim];
        for (value, target) in row.iter().zip(anchor) {
          let diff = *value as f64 - *target as f64;
          total += diff * diff;
        }
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        for slot in start..end {
          if !edges.outgoing[slot] {
            continue;
          }
          let weight = edges.weights[slot] as f64;
          let relation = edges.relation[slot];
          let neighbor = edges.targets[slot] as usize;
          let other = &x[neighbor * dim..(neighbor + 1) * dim];
          let mut distance = 0.0f64;
          for component in 0..dim {
            let mapped = scale_of(scales, relation, component) as f64 * row[component] as f64;
            let diff = mapped - other[component] as f64;
            distance += diff * diff;
          }
          total += weight * distance;
        }
      }
      total
    })
    .collect();
  partials.iter().sum()
}

/// One functional Jacobi sweep. Per component c the row minimizer is
/// xᵢc = (qᵢc + Σ_out w·a·xⱼc + Σ_in w·a·xⱼc) / (1 + Σ_out w·a² + Σ_in w) — the
/// numerator coefficient is w·a on BOTH views, the denominator addend is w·a² on the
/// out view (the map applies to the source) and w on the in view. Edge-outer /
/// component-inner traversal reads each neighbor row once contiguously while preserving
/// bit-identical per-component f64 accumulation order.
fn sweep_functional(
  x: &[f32],
  anchors: &[f32],
  dim: usize,
  edges: &FunctionalEdges,
  scales: &DiagonalMaps,
  next: &mut [f32],
) {
  next
    .par_chunks_mut(dim)
    .enumerate()
    .for_each_init(
      || (vec![0.0f64; dim], vec![0.0f64; dim]),
      |(num, den), (i, row_out)| {
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        let anchor = &anchors[i * dim..(i + 1) * dim];
        if start == end {
          row_out.copy_from_slice(anchor);
          return;
        }
        for (n, &anc) in num.iter_mut().zip(anchor) {
          *n = anc as f64;
        }
        den.fill(1.0f64);
        for slot in start..end {
          let weight = edges.weights[slot] as f64;
          let neighbor = edges.targets[slot] as usize;
          let other = &x[neighbor * dim..(neighbor + 1) * dim];
          let map = scales
            .get(edges.relation[slot] as usize)
            .and_then(|m| m.as_deref())
            .filter(|m| m.len() == dim);
          match map {
            Some(map) => {
              if edges.outgoing[slot] {
                for component in 0..dim {
                  let scale = map[component] as f64;
                  num[component] += weight * scale * other[component] as f64;
                  den[component] += weight * scale * scale;
                }
              } else {
                for component in 0..dim {
                  let scale = map[component] as f64;
                  num[component] += weight * scale * other[component] as f64;
                  den[component] += weight;
                }
              }
            }
            None => {
              for component in 0..dim {
                num[component] += weight * other[component] as f64;
                den[component] += weight;
              }
            }
          }
        }
        for component in 0..dim {
          row_out[component] = (num[component] / den[component]) as f32;
        }
      },
    );
}

/// The functional-form solver: identical contract, termination law, and Ψ-increase
/// error to [`retrofit_into`] — only the penalty differs (‖a_r∘xᵢ − xⱼ‖² per directed
/// edge). With every map at identity this reaches the same fixed point as the
/// identity form (the update algebra coincides at a ≡ 1).
pub fn retrofit_functional_into(
  anchors: &[f32],
  x: &mut [f32],
  next: &mut [f32],
  dim: usize,
  edges: &FunctionalEdges,
  scales: &DiagonalMaps,
) -> Result<RetrofitReport, String> {
  if dim == 0 {
    return Err("retrofit: zero dimension".to_string());
  }
  if anchors.len() % dim != 0 {
    return Err("retrofit: anchor matrix not row-shaped".to_string());
  }
  if x.len() != anchors.len() || next.len() != anchors.len() {
    return Err("retrofit: working buffers must be anchor-sized".to_string());
  }
  if anchors.iter().any(|v| !v.is_finite()) {
    return Err("retrofit: non-finite anchor".to_string());
  }
  let n = anchors.len() / dim;
  edges.validate(n)?;
  if scales
    .iter()
    .flatten()
    .any(|map| map.len() != dim || map.iter().any(|a| !a.is_finite()))
  {
    return Err("retrofit: diagonal maps must be dim-shaped and finite".to_string());
  }

  let initial_psi = psi_functional(x, anchors, dim, edges, scales);
  let floor = initial_psi * f32::EPSILON as f64;
  let mut previous_psi = initial_psi;
  let mut sweeps = 0usize;
  let (mut current, mut scratch) = (x, next);
  loop {
    sweep_functional(current, anchors, dim, edges, scales, scratch);
    std::mem::swap(&mut current, &mut scratch);
    sweeps += 1;
    let current_psi = psi_functional(current, anchors, dim, edges, scales);
    if current_psi > previous_psi {
      return Err(format!(
        "retrofit(functional): Ψ increased at sweep {sweeps} ({previous_psi} → {current_psi})"
      ));
    }
    if previous_psi - current_psi <= floor {
      if sweeps % 2 == 1 {
        scratch.copy_from_slice(current);
      }
      return Ok(RetrofitReport {
        sweeps,
        initial_psi,
        final_psi: current_psi,
      });
    }
    previous_psi = current_psi;
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[cfg(unix)]
  #[test]
  fn scratch_files_of_dead_processes_are_reclaimed_and_others_kept() {
    let temp = std::env::temp_dir().join(format!("vorpal-scratch-reclaim-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).unwrap();
    let mut child = std::process::Command::new("sh")
      .args(["-c", "exit 0"])
      .spawn()
      .unwrap();
    let dead = child.id();
    child.wait().unwrap();
    let own = std::process::id();
    let reclaimed: Vec<_> = SCRATCH_ROLES
      .iter()
      .map(|role| temp.join(format!("{SCRATCH_PREFIX}{dead}-0-{role}")))
      .collect();
    let kept = [
      temp.join(format!("{SCRATCH_PREFIX}{own}-0-anc.f32")),
      temp.join(format!("{SCRATCH_PREFIX}{dead}-notatag-anc.f32")),
      temp.join(format!("{SCRATCH_PREFIX}{dead}-0-notes.txt")),
      temp.join(format!("{SCRATCH_PREFIX}notapid-0-anc.f32")),
    ];
    for path in reclaimed.iter().chain(&kept) {
      std::fs::write(path, [0u8; 16]).unwrap();
    }

    reclaim_orphaned_scratch_files(&temp);

    for path in &reclaimed {
      assert!(!path.exists(), "dead process's scratch file {} survived", path.display());
    }
    for path in &kept {
      assert!(path.exists(), "{} was removed", path.display());
    }
    std::fs::remove_dir_all(&temp).unwrap();
  }

  /// Symmetric single edge with weight w in both directions.
  fn pair_edges(w: f32) -> RetroEdges {
    RetroEdges {
      offsets: vec![0, 1, 2],
      targets: vec![1, 0],
      weights: vec![w, w],
    }
  }

  #[test]
  fn two_node_system_reaches_the_closed_form() {
    // d=1, anchors q₀=0, q₁=1, w=1 both ways. Fixed point: x₀=(0+x₁)/2, x₁=(1+x₀)/2
    // ⇒ x₀ = 1/3, x₁ = 2/3 (hand-solved).
    let (x, report) = retrofit_in_ram(&[0.0, 1.0], 1, &pair_edges(1.0)).unwrap();
    // Tolerance DERIVED from the termination floor: sweeps stop once ΔΨ ≤ ε₃₂·Ψ₀, and
    // the geometric decrease sequence bounds the remaining gap Ψ−Ψ* ≤ ΔΨ/(1−ρ) with
    // ρ = (w/(1+w))² = 1/4 here; per-component curvature of Ψ is ≥ 1 (the anchor term
    // alone), so ‖x−x*‖² ≤ Ψ−Ψ* ≤ (4/3)·ε₃₂·Ψ₀ < 2·ε₃₂·Ψ₀.
    let tolerance = (2.0 * f32::EPSILON as f64 * report.initial_psi).sqrt();
    assert!((x[0] as f64 - 1.0 / 3.0).abs() < tolerance, "{x:?} tol {tolerance}");
    assert!((x[1] as f64 - 2.0 / 3.0).abs() < tolerance, "{x:?} tol {tolerance}");
    assert!(report.final_psi <= report.initial_psi);
    assert!(report.sweeps > 1);
  }

  #[test]
  fn no_edges_is_the_identity_bitwise() {
    let anchors: Vec<f32> = (0..40).map(|i| (i as f32).sin()).collect();
    let (x, report) = retrofit_in_ram(&anchors, 8, &RetroEdges::empty(5)).unwrap();
    assert_eq!(
      x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      anchors.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(report.final_psi, 0.0);
  }

  fn random_case(n: usize, dim: usize, seed: u64) -> (Vec<f32>, RetroEdges) {
    let mut state = seed.max(1);
    let mut next = move || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    let anchors: Vec<f32> = (0..n * dim)
      .map(|_| (next() % 2000) as f32 / 1000.0 - 1.0)
      .collect();
    // Ring + random chords, symmetric, weight in (0, 1].
    let mut adjacency: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    let connect = |a: usize, b: usize, w: f32, adjacency: &mut Vec<Vec<(u32, f32)>>| {
      adjacency[a].push((b as u32, w));
      adjacency[b].push((a as u32, w));
    };
    for i in 0..n {
      let w = ((next() % 1000) + 1) as f32 / 1000.0;
      connect(i, (i + 1) % n, w, &mut adjacency);
    }
    for _ in 0..n {
      let a = (next() as usize) % n;
      let b = (next() as usize) % n;
      if a != b {
        let w = ((next() % 1000) + 1) as f32 / 1000.0;
        connect(a, b, w, &mut adjacency);
      }
    }
    let mut offsets = vec![0u64];
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    for row in &adjacency {
      for &(t, w) in row {
        targets.push(t);
        weights.push(w);
      }
      offsets.push(targets.len() as u64);
    }
    (
      anchors,
      RetroEdges {
        offsets,
        targets,
        weights,
      },
    )
  }

  #[test]
  fn descent_terminates_and_is_bit_deterministic() {
    let (anchors, edges) = random_case(300, 16, 99);
    let (x1, r1) = retrofit_in_ram(&anchors, 16, &edges).unwrap();
    let (x2, r2) = retrofit_in_ram(&anchors, 16, &edges).unwrap();
    assert!(r1.final_psi < r1.initial_psi);
    assert_eq!(r1.sweeps, r2.sweeps);
    assert_eq!(
      x1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      x2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }

  #[test]
  fn malformed_edges_are_typed_errors() {
    let anchors = vec![0.0f32; 8];
    let mut edges = RetroEdges::empty(2);
    edges.offsets = vec![0, 1]; // wrong length
    assert!(retrofit_in_ram(&anchors, 4, &edges).is_err());
    let mut bad_weight = pair_edges(1.0);
    bad_weight.weights[0] = f32::NAN;
    assert!(retrofit_in_ram(&[0.0, 1.0], 1, &bad_weight).is_err());
    let mut bad_target = pair_edges(1.0);
    bad_target.targets[0] = 7;
    assert!(retrofit_in_ram(&[0.0, 1.0], 1, &bad_target).is_err());
  }

  /// Both views of each directed edge (src slot outgoing, dst slot incoming).
  fn directed(n: usize, pairs: &[(u32, u32, f32, u8)]) -> FunctionalEdges {
    let mut rows: Vec<Vec<(u32, f32, u8, bool)>> = vec![Vec::new(); n];
    for &(source, target, weight, relation) in pairs {
      rows[source as usize].push((target, weight, relation, true));
      rows[target as usize].push((source, weight, relation, false));
    }
    let mut edges = FunctionalEdges {
      offsets: vec![0],
      targets: Vec::new(),
      weights: Vec::new(),
      relation: Vec::new(),
      outgoing: Vec::new(),
    };
    for row in rows {
      for (target, weight, relation, out) in row {
        edges.targets.push(target);
        edges.weights.push(weight);
        edges.relation.push(relation);
        edges.outgoing.push(out);
      }
      edges.offsets.push(edges.targets.len() as u64);
    }
    edges
  }

  #[test]
  fn diagonal_fit_recovers_an_exact_map_and_falls_back_when_undetermined() {
    // Relation 3: xⱼ = (2·xᵢ₀, 0.5·xᵢ₁) exactly, power-of-two values so the 1-D
    // normal equations divide exactly. Relation 7: component 1 carries NO source
    // signal (xᵢ₁ = 0) — undetermined, must stay at the identity scale 1.
    let dim = 2;
    let anchors = [
      0.5f32, 1.0, /* 0 -> */ 1.0, 0.5, // 1 = (2·0.5, 0.5·1.0)
      1.0, 0.25, /* 2 -> */ 2.0, 0.125, // 3
      0.25, 0.5, /* 4 -> */ 0.5, 0.25, // 5
      1.0, 0.0, /* 6 -> */ 4.0, 0.75, // 7 (relation 7; component 1 source = 0)
    ];
    let edges = directed(
      8,
      &[(0, 1, 1.0, 3), (2, 3, 1.0, 3), (4, 5, 1.0, 3), (6, 7, 1.0, 7)],
    );
    let maps = fit_diagonal_maps(&anchors, dim, &edges).unwrap();
    let relation3 = maps[3].as_ref().expect("relation 3 fitted");
    assert_eq!(relation3[0], 2.0);
    assert_eq!(relation3[1], 0.5);
    let relation7 = maps[7].as_ref().expect("relation 7 fitted on component 0");
    assert_eq!(relation7[0], 4.0);
    assert_eq!(relation7[1], 1.0, "undetermined dimension keeps identity");
    assert!(maps[5].is_none(), "relation with no pairs = identity");
  }

  #[test]
  fn functional_two_node_system_reaches_the_closed_form() {
    // d=1, q=(1,0), one directed edge 0→1 with w=1 and a=2:
    // Ψ = (x₀−1)² + x₁² + (2x₀−x₁)². Stationarity: 5x₀−2x₁=1 and x₁=x₀ ⇒ x=(⅓,⅓).
    let edges = directed(2, &[(0, 1, 1.0, 0)]);
    let mut maps: DiagonalMaps = vec![None; 256];
    maps[0] = Some(vec![2.0]);
    let anchors = [1.0f32, 0.0];
    let mut x = anchors.to_vec();
    let mut next = vec![0.0f32; 2];
    let report = retrofit_functional_into(&anchors, &mut x, &mut next, 1, &edges, &maps).unwrap();
    // Same tolerance derivation as the identity test: gap ≤ ΔΨ/(1−ρ²) with ρ² = 0.4
    // here, curvature ≥ 1 ⇒ ‖x−x*‖ ≤ √(2·ε₃₂·Ψ₀).
    let tolerance = (2.0 * f32::EPSILON as f64 * report.initial_psi).sqrt();
    assert!((x[0] as f64 - 1.0 / 3.0).abs() < tolerance, "{x:?} tol {tolerance}");
    assert!((x[1] as f64 - 1.0 / 3.0).abs() < tolerance, "{x:?} tol {tolerance}");
    assert!(report.final_psi <= report.initial_psi);
  }

  #[test]
  fn unit_scales_reach_the_identity_fixed_point() {
    // With every map at identity the two forms share a fixed point; each solver stops
    // within its own ε-floor of it (their Ψ evaluators round differently, so sweep
    // counts may differ by one) — compare within the SUM of both derived bounds.
    let (anchors, edges) = random_case(120, 8, 41);
    let (identity_x, identity_report) = retrofit_in_ram(&anchors, 8, &edges).unwrap();
    // Rebuild the same topology as functional edges: each undirected slot pair was
    // symmetric, so mark the lower→higher direction as the out view once.
    let mut pairs = Vec::new();
    for row in 0..120u32 {
      let (start, end) = (edges.offsets[row as usize] as usize, edges.offsets[row as usize + 1] as usize);
      for slot in start..end {
        let target = edges.targets[slot];
        if row < target {
          pairs.push((row, target, edges.weights[slot], 0u8));
        }
      }
    }
    let functional = directed(120, &pairs);
    let maps: DiagonalMaps = vec![None; 256];
    let mut x = anchors.to_vec();
    let mut next = vec![0.0f32; anchors.len()];
    let functional_report =
      retrofit_functional_into(&anchors, &mut x, &mut next, 8, &functional, &maps).unwrap();
    let tolerance = (2.0 * f32::EPSILON as f64 * identity_report.initial_psi).sqrt()
      + (2.0 * f32::EPSILON as f64 * functional_report.initial_psi).sqrt();
    for (a, b) in identity_x.iter().zip(&x) {
      assert!(
        (*a as f64 - *b as f64).abs() <= tolerance,
        "{a} vs {b} (tol {tolerance})"
      );
    }
  }

  #[test]
  fn functional_descent_terminates_and_is_bit_deterministic() {
    let (anchors, _) = random_case(200, 8, 77);
    let mut state = 77u64;
    let mut next_random = move || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    let mut pairs = Vec::new();
    for _ in 0..400 {
      let a = (next_random() % 200) as u32;
      let b = (next_random() % 200) as u32;
      if a != b {
        let w = ((next_random() % 1000) + 1) as f32 / 1000.0;
        pairs.push((a, b, w, (next_random() % 4) as u8));
      }
    }
    let edges = directed(200, &pairs);
    let maps = fit_diagonal_maps(&anchors, 8, &edges).unwrap();
    let run = || {
      let mut x = anchors.to_vec();
      let mut next = vec![0.0f32; anchors.len()];
      let report =
        retrofit_functional_into(&anchors, &mut x, &mut next, 8, &edges, &maps).unwrap();
      (x, report)
    };
    let (x1, r1) = run();
    let (x2, r2) = run();
    assert!(r1.final_psi <= r1.initial_psi);
    assert_eq!(r1.sweeps, r2.sweeps);
    assert_eq!(
      x1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      x2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }

  #[test]
  fn edge_outer_sweeps_match_component_outer_reference_bitwise() {
    let dim = 24;
    let n = 80;
    let (anchors, edges) = random_case(n, dim, 123);
    // Perturb current x away from anchors so sweep does nontrivial work.
    let x: Vec<f32> = anchors
      .iter()
      .enumerate()
      .map(|(idx, &v)| v * 0.7 + ((idx * 13) % 19) as f32 * 0.01)
      .collect();

    // Reference component-outer identity sweep.
    let mut ref_next = vec![0.0f32; n * dim];
    for i in 0..n {
      let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
      let anchor = &anchors[i * dim..(i + 1) * dim];
      if start == end {
        ref_next[i * dim..(i + 1) * dim].copy_from_slice(anchor);
        continue;
      }
      let mut weight_sum = 0.0f64;
      for slot in start..end {
        weight_sum += edges.weights[slot] as f64;
      }
      let denom = 1.0 + weight_sum;
      for c in 0..dim {
        let mut acc = anchor[c] as f64;
        for slot in start..end {
          let nb = edges.targets[slot] as usize;
          acc += edges.weights[slot] as f64 * x[nb * dim + c] as f64;
        }
        ref_next[i * dim + c] = (acc / denom) as f32;
      }
    }
    let mut actual_next = vec![0.0f32; n * dim];
    sweep(&x, &anchors, dim, &edges, &mut actual_next);
    assert_eq!(
      actual_next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      ref_next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "edge-outer sweep must match component-outer reference bitwise"
    );

    // Reference component-outer functional sweep (mix of fitted & None/identity maps).
    let mut pairs = Vec::new();
    let mut state = 999u64;
    for _ in 0..240 {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      let a = (state % n as u64) as u32;
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      let b = (state % n as u64) as u32;
      if a != b {
        let w = ((state % 1000) + 1) as f32 / 1000.0;
        pairs.push((a, b, w, (state % 5) as u8));
      }
    }
    let func_edges = directed(n, &pairs);
    let mut maps = fit_diagonal_maps(&anchors, dim, &func_edges).unwrap();
    // Force relation 4 to None (identity fallback) so both branches are exercised.
    maps[4] = None;
    let mut ref_func = vec![0.0f32; n * dim];
    for i in 0..n {
      let (start, end) = (func_edges.offsets[i] as usize, func_edges.offsets[i + 1] as usize);
      let anchor = &anchors[i * dim..(i + 1) * dim];
      if start == end {
        ref_func[i * dim..(i + 1) * dim].copy_from_slice(anchor);
        continue;
      }
      for c in 0..dim {
        let mut num = anchor[c] as f64;
        let mut den = 1.0f64;
        for slot in start..end {
          let w = func_edges.weights[slot] as f64;
          let s = scale_of(&maps, func_edges.relation[slot], c) as f64;
          let nb = func_edges.targets[slot] as usize;
          num += w * s * x[nb * dim + c] as f64;
          den += if func_edges.outgoing[slot] { w * s * s } else { w };
        }
        ref_func[i * dim + c] = (num / den) as f32;
      }
    }
    let mut actual_func = vec![0.0f32; n * dim];
    sweep_functional(&x, &anchors, dim, &func_edges, &maps, &mut actual_func);
    assert_eq!(
      actual_func.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      ref_func.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "edge-outer sweep_functional must match component-outer reference bitwise"
    );
  }

  fn sym_edges(n: usize, pairs: &[(u32, u32, f32)]) -> RetroEdges {
    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    for &(a, b, w) in pairs {
      adj[a as usize].push((b, w));
      adj[b as usize].push((a, w));
    }
    let mut offsets = Vec::with_capacity(n + 1);
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    offsets.push(0u64);
    for list in &mut adj {
      list.sort_by_key(|&(t, _)| t);
      for &(t, w) in list.iter() {
        targets.push(t);
        weights.push(w);
      }
      offsets.push(targets.len() as u64);
    }
    RetroEdges {
      offsets,
      targets,
      weights,
    }
  }

  #[test]
  fn chebyshev_converges_to_jacobi_fixed_point_in_fewer_sweeps() {
    // 24-node chain with strong edge weight (w = 4.0 → ρ = 8/9 ≈ 0.889): plain Jacobi
    // needs dozens of sweeps to propagate the endpoint signal down the chain, while
    // Chebyshev semi-iteration reaches the exact same fixed point in ~half the sweeps.
    let n = 24;
    let dim = 4;
    let mut anchors = vec![0.0f32; n * dim];
    anchors[0] = 1.0;
    anchors[(n - 1) * dim + 1] = 1.0;
    let mut pairs = Vec::new();
    for i in 0..n - 1 {
      pairs.push((i as u32, (i + 1) as u32, 4.0f32));
    }
    let edges = sym_edges(n, &pairs);

    // Plain Jacobi reference run to machine floor.
    let mut jac = anchors.clone();
    let mut jac_next = vec![0.0f32; anchors.len()];
    let mut prev_psi = psi(&jac, &anchors, dim, &edges);
    let floor = prev_psi * f32::EPSILON as f64;
    let mut jac_sweeps = 0usize;
    loop {
      sweep(&jac, &anchors, dim, &edges, &mut jac_next);
      std::mem::swap(&mut jac, &mut jac_next);
      jac_sweeps += 1;
      let cur = psi(&jac, &anchors, dim, &edges);
      if prev_psi - cur <= floor {
        break;
      }
      prev_psi = cur;
    }

    let (cheb, report) = retrofit_in_ram(&anchors, dim, &edges).unwrap();
    assert!(
      report.sweeps < jac_sweeps,
      "Chebyshev ({} sweeps) should beat plain Jacobi ({jac_sweeps} sweeps) at ρ ≈ 0.89",
      report.sweeps
    );
    let max_diff = cheb
      .iter()
      .zip(&jac)
      .map(|(a, b)| (*a - *b).abs())
      .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-3, "Chebyshev fixed-point drift vs Jacobi: {max_diff}");
  }

  #[test]
  fn clamped_retrofit_pins_anchors_and_propagates_deterministically() {
    // Chain 0 — 1 — 2 — 3: node 0 clamped to [1,0], node 3 clamped to [0,1];
    // interior nodes 1, 2 start at [0,0] with alpha_free = 0.25.
    let n = 4;
    let dim = 2;
    let anchors = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let clamped = [true, false, false, true];
    let edges = sym_edges(n, &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]);

    let (out, report) = retrofit_clamped_in_ram(&anchors, &clamped, 0.25, dim, &edges).unwrap();
    assert!(report.final_psi <= report.initial_psi);
    // Clamped rows stay bit-identical to anchors.
    assert_eq!(&out[0..2], &[1.0, 0.0]);
    assert_eq!(&out[6..8], &[0.0, 1.0]);
    // Interior node 1 receives stronger signal from clamped neighbor 0 than from 3 (and vice versa).
    assert!(out[2] > out[3] && out[2] > 0.4, "node 1 = {:?}", &out[2..4]);
    assert!(out[5] > out[4] && out[5] > 0.4, "node 2 = {:?}", &out[4..6]);

    // Thread-count invariance (1 thread vs default pool).
    let (single, _) = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| retrofit_clamped_in_ram(&anchors, &clamped, 0.25, dim, &edges).unwrap());
    assert_eq!(
      out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      single.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }
}

#[cfg(test)]
mod sweep_parity_tests {
  use super::*;

  /// Sparse symmetric graph over `n` rows where roughly 40% of rows have no edges, with
  /// varied weights — the shape where edgeless and clamped rows take the skip paths.
  fn sparse_edges(n: usize) -> RetroEdges {
    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    for a in 0..n {
      if a % 5 < 2 {
        continue;
      }
      for _ in 0..3 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let b = (s % n as u64) as usize;
        if b == a || b % 5 < 2 {
          continue;
        }
        let w = 0.25 + (s >> 59) as f32 * 0.5;
        adj[a].push((b as u32, w));
        adj[b].push((a as u32, w));
      }
    }
    let mut offsets = vec![0u64];
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    for list in &mut adj {
      list.sort_by_key(|&(t, _)| t);
      for &(t, w) in list.iter() {
        targets.push(t);
        weights.push(w);
      }
      offsets.push(targets.len() as u64);
    }
    RetroEdges {
      offsets,
      targets,
      weights,
    }
  }

  fn fingerprint(x: &[f32], report: &RetrofitReport) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |v: u64| {
      for b in v.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
      }
    };
    for &v in x {
      eat(v.to_bits() as u64);
    }
    eat(report.sweeps as u64);
    eat(report.initial_psi.to_bits());
    eat(report.final_psi.to_bits());
    h
  }

  fn run_both(anchors: &[f32], dim: usize, edges: &RetroEdges) -> (u64, u64) {
    let n = anchors.len() / dim;
    let mut x = anchors.to_vec();
    let mut next = vec![0.0f32; anchors.len()];
    let free = retrofit_into(anchors, &mut x, &mut next, dim, edges).unwrap();
    let plain = fingerprint(&x, &free);
    let clamped: Vec<bool> = (0..n).map(|i| i % 7 == 3).collect();
    let mut x = anchors.to_vec();
    let mut next = vec![0.0f32; anchors.len()];
    let report = retrofit_clamped_into(anchors, &clamped, 0.5, &mut x, &mut next, dim, edges).unwrap();
    (plain, fingerprint(&x, &report))
  }

  #[test]
  fn retrofit_output_is_thread_invariant_and_matches_pre_rewrite_golden() {
    let (n, dim) = (600usize, 24usize);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let anchors: Vec<f32> = (0..n * dim)
      .map(|_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
      })
      .collect();
    let edges = sparse_edges(n);
    let many = run_both(&anchors, dim, &edges);
    let one = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| run_both(&anchors, dim, &edges));
    eprintln!("retrofit fingerprints: {:#018x} {:#018x}", one.0, one.1);
    assert_eq!(one, many, "retrofit output must not depend on thread count");
    assert_eq!(one, PRE_REWRITE_GOLDEN, "retrofit output drifted from the pre-rewrite solver");
  }

  /// Fingerprints of this exact input under the solver as of 42587b0 (before the
  /// edgeless-row skips and neighbor prefetch) — the independent oracle for bit-identity.
  const PRE_REWRITE_GOLDEN: (u64, u64) = (0xe4f5_fc9f_7773_0452, 0x66cb_3540_ade9_2456);

  fn seeded_anchors(n: usize, dim: usize, mut s: u64) -> Vec<f32> {
    (0..n * dim)
      .map(|_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
      })
      .collect()
  }

  /// Runs [`retrofit_striped`] over an in-memory row-major matrix and reassembles the
  /// refined stripes into one.
  fn striped(anchors: &[f32], dim: usize, width: usize, edges: &RetroEdges) -> Result<(Vec<f32>, RetrofitReport), String> {
    let mut out = vec![f32::NAN; anchors.len()];
    let report = retrofit_striped(
      dim,
      width,
      edges,
      |range, stripe| {
        for (i, row) in stripe.chunks_exact_mut(range.len()).enumerate() {
          row.copy_from_slice(&anchors[i * dim + range.start..i * dim + range.end]);
        }
        Ok(())
      },
      |range, refined| {
        for (i, row) in refined.chunks_exact(range.len()).enumerate() {
          out[i * dim + range.start..i * dim + range.end].copy_from_slice(row);
        }
        Ok(())
      },
    )?;
    Ok((out, report))
  }

  fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
  }

  #[test]
  fn one_full_width_stripe_is_the_full_solve_bitwise() {
    let (n, dim) = (600usize, 24usize);
    let anchors = seeded_anchors(n, dim, 0x9E37_79B9_7F4A_7C15);
    let edges = sparse_edges(n);
    let (full, full_report) = retrofit_in_ram(&anchors, dim, &edges).unwrap();
    for width in [dim, dim + 5] {
      let (x, report) = striped(&anchors, dim, width, &edges).unwrap();
      assert_eq!(bits(&x), bits(&full), "width {width}");
      assert_eq!(report.sweeps, full_report.sweeps);
      assert_eq!(report.final_psi.to_bits(), full_report.final_psi.to_bits());
    }
  }

  /// The objective's exact minimizer, independent of the solver under test: f64 Jacobi
  /// on `(1 + deg_i)·x_i − Σ_j w_ij·x_j = q_i` per component, iterated until no
  /// component moves by more than 1e-15 (the system is strictly diagonally dominant).
  fn exact_minimizer(anchors: &[f32], dim: usize, edges: &RetroEdges) -> Vec<f64> {
    let mut x: Vec<f64> = anchors.iter().map(|&v| v as f64).collect();
    let mut next = x.clone();
    let n = anchors.len() / dim;
    loop {
      let mut moved = 0.0f64;
      for i in 0..n {
        let (start, end) = (edges.offsets[i] as usize, edges.offsets[i + 1] as usize);
        let degree: f64 = (start..end).map(|slot| edges.weights[slot] as f64).sum();
        for d in 0..dim {
          let pull: f64 = (start..end)
            .map(|slot| edges.weights[slot] as f64 * x[edges.targets[slot] as usize * dim + d])
            .sum();
          let value = (anchors[i * dim + d] as f64 + pull) / (1.0 + degree);
          moved = moved.max((value - x[i * dim + d]).abs());
          next[i * dim + d] = value;
        }
      }
      std::mem::swap(&mut x, &mut next);
      if moved <= 1e-15 {
        return x;
      }
    }
  }

  fn max_error(x: &[f32], exact: &[f64]) -> f64 {
    x.iter().zip(exact).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max)
  }

  #[test]
  fn narrow_stripes_reach_the_optimum_as_closely_as_the_full_solve() {
    let (n, dim) = (600usize, 24usize);
    let anchors = seeded_anchors(n, dim, 0xD1B5_4A32_D192_ED03);
    let edges = sparse_edges(n);
    let exact = exact_minimizer(&anchors, dim, &edges);
    let (full, full_report) = retrofit_in_ram(&anchors, dim, &edges).unwrap();
    let full_error = max_error(&full, &exact);
    for width in [8usize, 10] {
      let (x, report) = striped(&anchors, dim, width, &edges).unwrap();
      let striped_error = max_error(&x, &exact);
      let shift = max_error(&x, &full.iter().map(|&v| v as f64).collect::<Vec<_>>());
      assert!(
        shift < full_error,
        "width {width}: striping moved the result {shift:e}, more than the full solve's own \
         distance {full_error:e} from the exact optimum (striped: {striped_error:e})"
      );
      let initial_gap = (report.initial_psi - full_report.initial_psi).abs();
      assert!(initial_gap <= full_report.initial_psi * 1e-12, "width {width}: stripe Ψ₀ must sum to Ψ₀");
      assert!(report.final_psi < report.initial_psi);
    }
  }

  #[test]
  fn striped_output_is_thread_invariant() {
    let (n, dim) = (600usize, 24usize);
    let anchors = seeded_anchors(n, dim, 0x2545_F491_4F6C_DD1D);
    let edges = sparse_edges(n);
    let many = striped(&anchors, dim, 8, &edges).unwrap();
    let one = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| striped(&anchors, dim, 8, &edges).unwrap());
    assert_eq!(bits(&one.0), bits(&many.0));
    assert_eq!(one.1.sweeps, many.1.sweeps);
    assert_eq!(one.1.final_psi.to_bits(), many.1.final_psi.to_bits());
  }

  #[test]
  fn narrow_stripes_match_full_solve_floats_and_q8_quantization_bitwise() {
    let (n, dim) = (512usize, 80usize);
    let mut adj = vec![Vec::new(); n];
    for i in 0..n {
      for (step, weight) in [(1usize, 0.15f32), (13, 0.125), (31, 0.10)] {
        let j = (i + step) % n;
        adj[i].push((j as u32, weight));
        adj[j].push((i as u32, weight));
      }
    }
    let mut edges = RetroEdges::empty(0);
    for list in &mut adj {
      list.sort_by_key(|x| x.0);
      for &(j, w) in list.iter() {
        edges.targets.push(j);
        edges.weights.push(w);
      }
      edges.offsets.push(edges.targets.len() as u64);
    }
    // Deliberately asymmetric stripes (smooth low-energy components 0..32 vs high-energy
    // noise 32..80) so independent per-stripe stopping would diverge from full-width solve.
    let mut rng = 0x1717_1717u64;
    let mut anchors = vec![0.0f32; n * dim];
    for i in 0..n {
      for d in 0..dim {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let noise = (rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        anchors[i * dim + d] = if d < 32 {
          ((i as f32 * 2.0 * std::f32::consts::PI / n as f32).sin() + noise * 0.0001)
            * (1.0 + d as f32 / 32.0)
        } else {
          noise
        };
      }
      let row = &mut anchors[i * dim..(i + 1) * dim];
      let norm = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
      for x in row {
        *x = (f64::from(*x) / norm) as f32;
      }
    }

    let (full, full_report) = retrofit_in_ram(&anchors, dim, &edges).unwrap();
    let (many, many_report) = striped(&anchors, dim, 32, &edges).unwrap();
    let (single, single_report) = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| striped(&anchors, dim, 32, &edges).unwrap());

    assert_eq!(many_report.sweeps, full_report.sweeps);
    assert_eq!(single_report.sweeps, full_report.sweeps);
    assert_eq!(bits(&many), bits(&full), "multi-thread striped floats must match full solve bitwise");
    assert_eq!(bits(&single), bits(&full), "1-thread striped floats must match full solve bitwise");

    for (a, b) in full.chunks_exact(dim).zip(many.chunks_exact(dim)) {
      let mut qa = vec![0i8; dim];
      let mut qb = vec![0i8; dim];
      let sa = crate::dense::quantize_row(a, &mut qa);
      let sb = crate::dense::quantize_row(b, &mut qb);
      assert_eq!(sa.to_bits(), sb.to_bits(), "q8 scale mismatch");
      assert_eq!(qa, qb, "q8 code mismatch");
    }
  }

  #[test]
  fn striped_rejects_degenerate_shapes_and_bad_anchors() {
    let edges = sparse_edges(10);
    let anchors = seeded_anchors(10, 4, 7);
    assert!(striped(&anchors, 4, 0, &edges).is_err());
    assert!(striped(&anchors, 0, 4, &edges).is_err());
    let mut poisoned = anchors.clone();
    poisoned[13] = f32::INFINITY;
    assert!(striped(&poisoned, 4, 2, &edges).is_err());
  }
}
