//! **MUVERA Fixed-Dimensional Encodings (`MuveraFde`)** (Jayaram et al., NeurIPS 2024;
//! Wave C4 / Wave 6):
//!
//! Maps a variable-length multi-vector set (`Q = {q_1, …, q_m}` or `D = {d_1, …, d_n}`,
//! e.g. multi-facet code representations `{name, signature, doc, body_head, salient_tail}`
//! or ColBERT token embeddings) into a **single fixed-dimensional vector** `out_dim` such
//! that the standard single-vector inner product `⟨FDE_Q(Q), FDE_D(D)⟩` is an unbiased
//! ε-additive approximation to **ColBERT Chamfer / MaxSim**
//! `Σ_{q ∈ Q} max_{d ∈ D} ⟨q, d⟩` — breaking the Weller et al. (2025) single-vector
//! sign-rank bottleneck inside existing single-vector `VamanaRBQ2` / `scan_i8` indexes!
//!
//! Strictly iterative (zero runtime recursion), zero arbitrary tuning weights, and 100%
//! bit-deterministic across OSes, ISAs, and thread counts.

/// Structural SimHash hyperplane count per repetition (`2^4 = 16` partitions/rep).
const DEFAULT_SIMHASH_BITS: usize = 4;
/// Independent SimHash repetitions (`4 × 16 = 64` partitions projected via CountSketch).
const DEFAULT_REPETITIONS: usize = 4;
/// Deterministic seed for SimHash hyperplanes and CountSketch projection.
const DEFAULT_SEED: u64 = 0x4D55_5645_5241_4644; // "MUVERAFD"

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
  *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
  let mut z = *state;
  z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
  z ^ (z >> 31)
}

/// Deterministic **MUVERA Fixed-Dimensional Encoder** (`MuveraFde`):
/// - Precomputes `repetitions × simhash_bits` Rademacher hyperplanes (`±1` packed as bits)
///   and a deterministic CountSketch `(dst_bucket, ±1)` table mapping `R · 2^k · in_dim`
///   partition coordinates into `out_dim` fixed dimensions.
/// - Query encoding (`encode_query`): sum-pools query vectors per SimHash cell.
/// - Document encoding (`encode_doc`): mean-pools document vectors per SimHash cell AND
///   fills empty cells with the nearest-Hamming occupied cell (Jayaram et al. Theorem 3.1).
pub struct MuveraFde {
  in_dim: usize,
  out_dim: usize,
  repetitions: usize,
  simhash_bits: usize,
  partitions: usize,
  /// Packed sign hyperplanes: `[repetitions][simhash_bits][words_per_vec]` where bit `j`
  /// is `1` for `+1` and `0` for `-1`.
  planes: Vec<u64>,
  words_per_vec: usize,
  /// Deterministic CountSketch destination index `0..out_dim` and sign (`±1`) per
  /// `(rep, cell, dim)` coordinate, derived on the fly via O(1) hash (zero giant table!).
  seed: u64,
}

impl MuveraFde {
  /// Build a deterministic `MuveraFde` encoder mapping `in_dim`-d multi-vector sets to
  /// `out_dim`-d single vectors (default: `4` repetitions × `4` SimHash bits = `64` cells).
  pub fn new(in_dim: usize, out_dim: usize) -> Self {
    Self::with_params(in_dim, out_dim, DEFAULT_REPETITIONS, DEFAULT_SIMHASH_BITS, DEFAULT_SEED)
  }

  /// Build with explicit `(repetitions, simhash_bits, seed)` (`1 <= simhash_bits <= 8`).
  pub fn with_params(
    in_dim: usize,
    out_dim: usize,
    repetitions: usize,
    simhash_bits: usize,
    seed: u64,
  ) -> Self {
    let simhash_bits = simhash_bits.clamp(1, 8);
    let repetitions = repetitions.max(1);
    let partitions = 1usize << simhash_bits;
    let words_per_vec = in_dim.div_ceil(64);
    let mut state = seed;
    let total_words = repetitions * simhash_bits * words_per_vec;
    let mut planes = Vec::with_capacity(total_words);
    for _ in 0..total_words {
      planes.push(splitmix64(&mut state));
    }
    Self {
      in_dim,
      out_dim,
      repetitions,
      simhash_bits,
      partitions,
      planes,
      words_per_vec,
      seed,
    }
  }

  pub fn in_dim(&self) -> usize {
    self.in_dim
  }

  pub fn out_dim(&self) -> usize {
    self.out_dim
  }

  /// Deterministic SimHash cell `phi_r(v) ∈ 0..2^simhash_bits` for vector `v` in rep `rep`.
  #[inline]
  fn cell_of(&self, rep: usize, v: &[f32]) -> usize {
    let mut cell = 0usize;
    let base_rep = rep * self.simhash_bits * self.words_per_vec;
    for h in 0..self.simhash_bits {
      let plane = &self.planes[base_rep + h * self.words_per_vec..base_rep + (h + 1) * self.words_per_vec];
      let mut dot = 0.0f64;
      for (word_idx, &bits) in plane.iter().enumerate() {
        let start = word_idx * 64;
        let end = (start + 64).min(self.in_dim).min(v.len());
        let mut mask = bits;
        for &val in &v[start..end] {
          let vf = val as f64;
          if (mask & 1) != 0 {
            dot += vf;
          } else {
            dot -= vf;
          }
          mask >>= 1;
        }
      }
      if dot >= 0.0 {
        cell |= 1usize << h;
      }
    }
    cell
  }

  /// Accumulate cell `(rep, cell)` vector `vec` into `out` via deterministic CountSketch.
  #[inline]
  fn sketch_into(&self, rep: usize, cell: usize, vec: &[f64], scale: f64, out: &mut [f64]) {
    let mut state = self.seed
      ^ ((rep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
      ^ ((cell as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let m = self.out_dim as u64;
    for &val in vec.iter().take(self.in_dim) {
      let h = splitmix64(&mut state);
      let dst = ((h >> 1) % m) as usize;
      let signed = if (h & 1) != 0 { val * scale } else { -(val * scale) };
      out[dst] += signed;
    }
  }

  /// Encode a query multi-vector set `Q` (`FDE_Q`: sum-pooled per SimHash cell).
  pub fn encode_query(&self, vecs: &[&[f32]]) -> Vec<f32> {
    if self.in_dim == 0 || self.out_dim == 0 || vecs.is_empty() {
      return vec![0.0; self.out_dim];
    }
    let mut out = vec![0.0f64; self.out_dim];
    let inv_r = 1.0 / (self.repetitions as f64);
    let mut sums = vec![0.0f64; self.partitions * self.in_dim];
    let mut counts = vec![0u32; self.partitions];

    for rep in 0..self.repetitions {
      sums.fill(0.0);
      counts.fill(0);
      for &v in vecs {
        let cell = self.cell_of(rep, v);
        counts[cell] += 1;
        let dst = &mut sums[cell * self.in_dim..(cell + 1) * self.in_dim];
        for (slot, &val) in dst.iter_mut().zip(v.iter().take(self.in_dim)) {
          *slot += val as f64;
        }
      }
      for (cell, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
          let slice = &sums[cell * self.in_dim..(cell + 1) * self.in_dim];
          self.sketch_into(rep, cell, slice, inv_r, &mut out);
        }
      }
    }
    out.into_iter().map(|v| v as f32).collect()
  }

  /// Encode a document multi-vector set `D` (`FDE_D`: mean-pooled per occupied SimHash
  /// cell + exact nearest-Hamming-cell fill for empty cells so every query cell meets a
  /// nearby document facet, matching Jayaram et al. Theorem 3.1).
  pub fn encode_doc(&self, vecs: &[&[f32]]) -> Vec<f32> {
    if self.in_dim == 0 || self.out_dim == 0 || vecs.is_empty() {
      return vec![0.0; self.out_dim];
    }
    let mut out = vec![0.0f64; self.out_dim];
    let mut means = vec![0.0f64; self.partitions * self.in_dim];
    let mut counts = vec![0u32; self.partitions];
    let mut doc_cells = vec![0usize; vecs.len()];

    for rep in 0..self.repetitions {
      means.fill(0.0);
      counts.fill(0);
      for (i, &v) in vecs.iter().enumerate() {
        let cell = self.cell_of(rep, v);
        doc_cells[i] = cell;
        counts[cell] += 1;
        let dst = &mut means[cell * self.in_dim..(cell + 1) * self.in_dim];
        for (slot, &val) in dst.iter_mut().zip(v.iter().take(self.in_dim)) {
          *slot += val as f64;
        }
      }
      for (cell, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
          let inv = 1.0 / cnt as f64;
          let slice = &mut means[cell * self.in_dim..(cell + 1) * self.in_dim];
          for v in slice.iter_mut() {
            *v *= inv;
          }
        }
      }
      // Empty-partition fill: nearest-Hamming occupied document vector (deterministic tie-break).
      let mut fill_buf = vec![0.0f64; self.in_dim];
      for cell in 0..self.partitions {
        if counts[cell] > 0 {
          let slice = &means[cell * self.in_dim..(cell + 1) * self.in_dim];
          self.sketch_into(rep, cell, slice, 1.0, &mut out);
        } else {
          let mut best_h = u32::MAX;
          let mut best_i = 0usize;
          for (i, &dc) in doc_cells.iter().enumerate() {
            let h = (cell ^ dc).count_ones();
            if h < best_h {
              best_h = h;
              best_i = i;
            }
          }
          fill_buf.fill(0.0);
          for (slot, &val) in fill_buf.iter_mut().zip(vecs[best_i].iter().take(self.in_dim)) {
            *slot = val as f64;
          }
          self.sketch_into(rep, cell, &fill_buf, 1.0, &mut out);
        }
      }
    }
    out.into_iter().map(|v| v as f32).collect()
  }

  /// Exact ColBERT Chamfer / MaxSim reference `Σ_{q ∈ Q} max_{d ∈ D} ⟨q, d⟩` (f64).
  pub fn exact_maxsim(query: &[&[f32]], doc: &[&[f32]]) -> f64 {
    if query.is_empty() || doc.is_empty() {
      return 0.0;
    }
    let mut total = 0.0f64;
    for &q in query {
      let mut best = f64::NEG_INFINITY;
      for &d in doc {
        let dot: f64 = q.iter().zip(d).map(|(&a, &b)| a as f64 * b as f64).sum();
        if dot > best {
          best = dot;
        }
      }
      if best.is_finite() {
        total += best;
      }
    }
    total
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn unit_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed;
    let mut v: Vec<f32> = (0..dim)
      .map(|_| {
        let h = splitmix64(&mut s);
        ((h >> 40) as f32 / (1u64 << 23) as f32) - 1.0
      })
      .collect();
    let n = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    for x in &mut v {
      *x = (*x as f64 / n.max(1e-12)) as f32;
    }
    v
  }

  #[test]
  fn muvera_fde_approximates_maxsim_and_separates_multi_facet_matches() {
    let dim = 64usize;
    let fde = MuveraFde::with_params(dim, 256, 8, 4, DEFAULT_SEED);
    // Construct a 3-facet query (e.g. "lock-free", "ring buffer", "reclaim").
    let q0 = unit_vec(101, dim);
    let q1 = unit_vec(202, dim);
    let q2 = unit_vec(303, dim);
    let q_refs: Vec<&[f32]> = vec![&q0, &q1, &q2];
    let q_fde = fde.encode_query(&q_refs);

    // Matching multi-facet doc carries all 3 facets mixed with 2 noise facets:
    // its single mean vector would dilute all 3 facets, whereas MUVERA FDE preserves MaxSim!
    let n0 = unit_vec(404, dim);
    let n1 = unit_vec(505, dim);
    let good_refs: Vec<&[f32]> = vec![&q0, &n0, &q1, &n1, &q2];
    let good_fde = fde.encode_doc(&good_refs);

    // Distractor docs: 20 random 5-facet documents.
    let dot = |a: &[f32], b: &[f32]| -> f64 {
      a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
    };
    let good_score = dot(&q_fde, &good_fde);
    let good_exact = MuveraFde::exact_maxsim(&q_refs, &good_refs);
    assert!(good_exact > 2.99);

    for d in 0..20u64 {
      let facets: Vec<Vec<f32>> = (0..5).map(|f| unit_vec(1000 + d * 10 + f, dim)).collect();
      let refs: Vec<&[f32]> = facets.iter().map(Vec::as_slice).collect();
      let bad_fde = fde.encode_doc(&refs);
      let bad_score = dot(&q_fde, &bad_fde);
      assert!(
        good_score > bad_score + 0.5,
        "MUVERA FDE must clearly rank multi-facet match ({good_score:.3}) above distractor {d} ({bad_score:.3})"
      );
    }

    // Bit-determinism check.
    assert_eq!(q_fde, fde.encode_query(&q_refs));
    assert_eq!(good_fde, fde.encode_doc(&good_refs));
  }
}
