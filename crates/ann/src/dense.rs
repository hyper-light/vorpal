//! Dense-row algebra for the doc-side encoder sidecar (ENCODER_RESEARCH §8.2,
//! option 2): symmetric per-row int8 quantization of L2-normalized rows, an
//! int8 candidate scan, and the f16 rescore of the bounded top — the ANN v5
//! "i8 codes + full-precision rescore" scheme applied to encoder rows. Pure
//! algebra, no I/O: the index crate owns the file format and the fusion.
//!
//! Numerics: the scan ranks by the exact integer dot `Σ q_i8·r_i8` scaled by the
//! row's own scale (the query scale is a common factor), so its order is
//! deterministic and thread-count independent (each row is scored on its own,
//! then merged by `(score desc, id asc)`). The rescore widens the stored f16 row
//! to f32 and takes the f64-accumulated dot with the f32 query in ascending
//! dimension order — the same fixed-order law as the rerank's cosine.
//! Retention datum for the oversample factor: int8 candidates rescored at ×4
//! recover 99% of full-precision top-k (HF embedding-quantization, MTEB
//! retrieval; cited in ENCODER_RESEARCH §6) — [`RESCORE_OVERSAMPLE`].

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;

use crate::encoder::{f16_bits_to_f32, f32_to_f16_bits};
use crate::qmatrix;

/// Candidates the int8 scan hands to the f16 rescore, as a multiple of the
/// requested pool (the ×4 retention datum above).
pub const RESCORE_OVERSAMPLE: usize = 4;

/// Symmetric int8 quantization of one row: `scale = max|x| / 127`, codes
/// round-to-nearest. A zero row keeps scale 0 and all-zero codes.
pub fn quantize_row(row: &[f32], codes: &mut [i8]) -> f32 {
  let peak = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
  if peak == 0.0 {
    codes.fill(0);
    return 0.0;
  }
  let scale = peak / 127.0;
  let inv = 127.0 / peak;
  for (code, value) in codes.iter_mut().zip(row) {
    *code = (value * inv).round().clamp(-127.0, 127.0) as i8;
  }
  scale
}

/// Narrow one row to IEEE half bits (round-to-nearest-even) for the rescore store.
pub fn row_to_f16(row: &[f32], out: &mut [u16]) {
  for (slot, value) in out.iter_mut().zip(row) {
    *slot = f32_to_f16_bits(*value);
  }
}

/// Exact integer dot of two int8 vectors of any equal length: dispatches the 16-multiple
/// prefix through `qmatrix::dot_i8` (NEON SDOT / AVX2 / SSE4.1) and finishes any tail
/// scalar. Exact integer arithmetic, so every path returns the identical `i32`.
#[inline]
fn dot_i8_any(a: &[i8], b: &[i8]) -> i32 {
  debug_assert_eq!(a.len(), b.len());
  let aligned = a.len() & !15;
  let mut total = if aligned > 0 {
    qmatrix::dot_i8(&a[..aligned], &b[..aligned])
  } else {
    0
  };
  for (&x, &y) in a[aligned..].iter().zip(&b[aligned..]) {
    total += x as i32 * y as i32;
  }
  total
}

/// Four-row batched form of [`dot_i8_any`]: routes the 16-multiple prefix through
/// `qmatrix::dot_i8_x4` (interleaved SDOT accumulator chains on aarch64) so four rows'
/// memory stalls overlap while computing the exact same integers as four [`dot_i8_any`] calls.
#[inline]
fn dot_i8_x4_any(a: [&[i8]; 4], b: &[i8]) -> [i32; 4] {
  let aligned = b.len() & !15;
  let mut totals = if aligned > 0 {
    qmatrix::dot_i8_x4(
      [
        &a[0][..aligned],
        &a[1][..aligned],
        &a[2][..aligned],
        &a[3][..aligned],
      ],
      &b[..aligned],
    )
  } else {
    [0; 4]
  };
  if aligned < b.len() {
    let tail_b = &b[aligned..];
    for k in 0..4 {
      let mut sum = 0i32;
      for (&x, &y) in a[k][aligned..].iter().zip(tail_b) {
        sum += x as i32 * y as i32;
      }
      totals[k] += sum;
    }
  }
  totals
}

/// Heap entry ordered so the WORST kept candidate sits at the max-heap root:
/// lower score is worse; equal score with larger row index is worse. Matches
/// the total order `(score desc, row asc)` under `f32::total_cmp`.
#[derive(Clone, Copy)]
struct WorstEntry {
  score: f32,
  row: usize,
}

impl PartialEq for WorstEntry {
  fn eq(&self, other: &Self) -> bool {
    self.score.to_bits() == other.score.to_bits() && self.row == other.row
  }
}

impl Eq for WorstEntry {}

impl Ord for WorstEntry {
  fn cmp(&self, other: &Self) -> Ordering {
    // Reversed on score (smaller score = "greater" = sits at heap root),
    // normal on row (larger row id = "greater" = sits at heap root).
    other
      .score
      .total_cmp(&self.score)
      .then_with(|| self.row.cmp(&other.row))
  }
}

impl PartialOrd for WorstEntry {
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    Some(self.cmp(other))
  }
}

#[inline]
fn push_heap(heap: &mut BinaryHeap<WorstEntry>, entry: WorstEntry, take: usize) {
  if heap.len() < take {
    heap.push(entry);
  } else if let Some(mut worst) = heap.peek_mut() {
    if entry < *worst {
      *worst = entry;
    }
  }
}

/// The int8 candidate scan: score every row against the quantized query, keep
/// the `take` best by `(score desc, row asc)`. `admit(row)` filters BEFORE
/// ranking so a filtered pool stays honest. Rows are `[n][dim]` codes with a
/// per-row scale; returns `(row index, approximate cosine)`.
pub fn scan_i8(
  codes: &[i8],
  scales: &[f32],
  dim: usize,
  query: &[i8],
  query_scale: f32,
  take: usize,
  admit: impl Fn(usize) -> bool + Sync,
) -> Vec<(usize, f32)> {
  if dim == 0 || take == 0 || query.len() != dim {
    return Vec::new();
  }
  let n = scales.len().min(codes.len() / dim);
  let scan = RowScan {
    codes,
    scales,
    dim,
    query,
    query_scale,
    take,
  };
  // Per-thread partial top lists over row chunks, merged once: each row's score
  // is a pure function of its own bytes, so the merge order never changes a
  // result. Chunk width balances rayon scheduling against the merge cost.
  let chunk = (n / (rayon::current_num_threads() * 4)).max(1024);
  let partials: Vec<Vec<(f32, usize)>> = (0..n)
    .into_par_iter()
    .step_by(chunk)
    .map(|start| scan.rows(start, (start + chunk).min(n), &admit))
    .collect();
  scan.merge(partials)
}

/// [`scan_i8`] on the calling thread: the same scores and the same top list, for callers
/// that already run one scan per rayon task (outer-parallel probes), where a nested
/// fork-join per scan only adds barriers.
pub fn scan_i8_serial(
  codes: &[i8],
  scales: &[f32],
  dim: usize,
  query: &[i8],
  query_scale: f32,
  take: usize,
  admit: impl Fn(usize) -> bool,
) -> Vec<(usize, f32)> {
  if dim == 0 || take == 0 || query.len() != dim {
    return Vec::new();
  }
  let n = scales.len().min(codes.len() / dim);
  let scan = RowScan {
    codes,
    scales,
    dim,
    query,
    query_scale,
    take,
  };
  scan.merge(vec![scan.rows(0, n, &admit)])
}

/// One query's scan over `[n][dim]` int8 rows, shared by the parallel and serial entry
/// points so both score every row with identical arithmetic.
struct RowScan<'a> {
  codes: &'a [i8],
  scales: &'a [f32],
  dim: usize,
  query: &'a [i8],
  query_scale: f32,
  take: usize,
}

impl RowScan<'_> {
  /// The `take` best admitted rows of `start..end` as `(score, row)`, unordered.
  fn rows(&self, start: usize, end: usize, admit: &impl Fn(usize) -> bool) -> Vec<(f32, usize)> {
    let (codes, dim, take) = (self.codes, self.dim, self.take);
    let mut heap: BinaryHeap<WorstEntry> = BinaryHeap::with_capacity(take.min(end - start));
    let mut batch_rows = [0usize; 4];
    let mut batch_len = 0usize;
    for row in start..end {
      if !admit(row) {
        continue;
      }
      batch_rows[batch_len] = row;
      batch_len += 1;
      if batch_len == 4 {
        let dots = dot_i8_x4_any(
          [
            &codes[batch_rows[0] * dim..(batch_rows[0] + 1) * dim],
            &codes[batch_rows[1] * dim..(batch_rows[1] + 1) * dim],
            &codes[batch_rows[2] * dim..(batch_rows[2] + 1) * dim],
            &codes[batch_rows[3] * dim..(batch_rows[3] + 1) * dim],
          ],
          self.query,
        );
        for k in 0..4 {
          let r = batch_rows[k];
          let score = dots[k] as f32 * self.scales[r] * self.query_scale;
          push_heap(&mut heap, WorstEntry { score, row: r }, take);
        }
        batch_len = 0;
      }
    }
    for &r in &batch_rows[..batch_len] {
      let dot = dot_i8_any(&codes[r * dim..(r + 1) * dim], self.query);
      let score = dot as f32 * self.scales[r] * self.query_scale;
      push_heap(&mut heap, WorstEntry { score, row: r }, take);
    }
    heap
      .into_iter()
      .map(|entry| (entry.score, entry.row))
      .collect()
  }

  /// Merge partial top lists into the final `(row, score)` list, `(score desc, row asc)`.
  fn merge(&self, mut partials: Vec<Vec<(f32, usize)>>) -> Vec<(usize, f32)> {
    let mut merged: Vec<(f32, usize)> = partials.iter_mut().flat_map(std::mem::take).collect();
    merged.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    merged.truncate(self.take);
    merged.into_iter().map(|(score, row)| (row, score)).collect()
  }
}

/// Exact SIMD int8 scan returning `(top_k, mean, std)` across ALL `n` rows in one pass.
/// Fixed 1024-row chunk reduction ensures `mean` and `std` are **100% bit-identical**
/// across any thread count and ISA (used by corpus-adaptive neural vocabulary bridging).
pub fn scan_i8_with_stats(
  codes: &[i8],
  scales: &[f32],
  dim: usize,
  query: &[i8],
  query_scale: f32,
  take: usize,
) -> (Vec<(usize, f32)>, f64, f64) {
  const CHUNK: usize = 1024;
  if dim == 0 || query.len() != dim {
    return (Vec::new(), 0.0, 0.0);
  }
  let n = scales.len().min(codes.len() / dim);
  if n == 0 {
    return (Vec::new(), 0.0, 0.0);
  }
  type ChunkPartial = (Vec<(f32, usize)>, f64, f64);
  let partials: Vec<ChunkPartial> = (0..n)
    .into_par_iter()
    .step_by(CHUNK)
    .map(|start| {
      let end = (start + CHUNK).min(n);
      let mut heap: BinaryHeap<WorstEntry> =
        BinaryHeap::with_capacity(take.min(end - start));
      let mut sum = 0.0f64;
      let mut sum_sq = 0.0f64;
      let mut row = start;
      while row + 4 <= end {
        let dots = dot_i8_x4_any(
          [
            &codes[row * dim..(row + 1) * dim],
            &codes[(row + 1) * dim..(row + 2) * dim],
            &codes[(row + 2) * dim..(row + 3) * dim],
            &codes[(row + 3) * dim..(row + 4) * dim],
          ],
          query,
        );
        for (k, &dot) in dots.iter().enumerate() {
          let r = row + k;
          let score = dot as f32 * scales[r] * query_scale;
          let sf = score as f64;
          sum += sf;
          sum_sq += sf * sf;
          if take > 0 {
            push_heap(&mut heap, WorstEntry { score, row: r }, take);
          }
        }
        row += 4;
      }
      while row < end {
        let dot = dot_i8_any(&codes[row * dim..(row + 1) * dim], query);
        let score = dot as f32 * scales[row] * query_scale;
        let sf = score as f64;
        sum += sf;
        sum_sq += sf * sf;
        if take > 0 {
          push_heap(&mut heap, WorstEntry { score, row }, take);
        }
        row += 1;
      }
      let top: Vec<(f32, usize)> = heap.into_iter().map(|e| (e.score, e.row)).collect();
      (top, sum, sum_sq)
    })
    .collect();
  let mut total_sum = 0.0f64;
  let mut total_sq = 0.0f64;
  let mut merged: Vec<(f32, usize)> = Vec::new();
  for (part, s, sq) in partials {
    total_sum += s;
    total_sq += sq;
    merged.extend(part);
  }
  let mean = total_sum / n as f64;
  let var = (total_sq / n as f64 - mean * mean).max(0.0);
  let std = var.sqrt();
  merged.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
  merged.truncate(take);
  let top = merged.into_iter().map(|(score, row)| (row, score)).collect();
  (top, mean, std)
}

/// Rescore int8 candidates on their stored f16 rows: f64-accumulated dot with the
/// f32 query, ascending dims. Returns `(row, cosine)` by `(cosine desc, row asc)`.
pub fn rescore_f16(
  halves: &[u16],
  dim: usize,
  query: &[f32],
  candidates: &[(usize, f32)],
) -> Vec<(usize, f32)> {
  let mut scored: Vec<(usize, f32)> = candidates
    .iter()
    .filter_map(|&(row, _)| {
      let half = halves.get(row * dim..(row + 1) * dim)?;
      let dot: f64 = half
        .iter()
        .zip(query)
        .map(|(h, q)| f16_bits_to_f32(*h) as f64 * *q as f64)
        .sum();
      Some((row, dot as f32))
    })
    .collect();
  scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
  scored
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Hash-mixed pseudo-random coordinate in [-0.5, 0.5) — no period in `i`, so no
  /// two synthetic rows coincide (a modular or sinusoidal generator did).
  fn pseudo(i: usize, d: usize) -> f32 {
    let h = (i as u64)
      .wrapping_mul(0x9E37_79B9_7F4A_7C15)
      .wrapping_add((d as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let h = (h ^ (h >> 31)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (h >> 40) as f32 / (1u64 << 24) as f32 - 0.5
  }

  fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / norm).collect()
  }

  #[test]
  fn quantization_round_trips_within_a_half_step() {
    let row = unit(&[0.3, -0.9, 0.05, 0.0, 0.7, -0.2, 0.1, 0.4]);
    let mut codes = [0i8; 8];
    let scale = quantize_row(&row, &mut codes);
    for (code, value) in codes.iter().zip(&row) {
      assert!((*code as f32 * scale - value).abs() <= scale / 2.0 + 1e-7);
    }
    assert_eq!(quantize_row(&[0.0; 4], &mut [0i8; 4]), 0.0);
  }

  #[test]
  fn scan_and_rescore_rank_the_nearest_row_first() {
    let dim = 32;
    let rows: Vec<Vec<f32>> = (0..200)
      .map(|i| unit(&(0..dim).map(|d| pseudo(i, d)).collect::<Vec<_>>()))
      .collect();
    let mut codes = vec![0i8; 200 * dim];
    let mut scales = vec![0.0f32; 200];
    let mut halves = vec![0u16; 200 * dim];
    for (i, row) in rows.iter().enumerate() {
      scales[i] = quantize_row(row, &mut codes[i * dim..(i + 1) * dim]);
      row_to_f16(row, &mut halves[i * dim..(i + 1) * dim]);
    }
    let query = rows[57].clone();
    let mut q_codes = vec![0i8; dim];
    let q_scale = quantize_row(&query, &mut q_codes);
    let candidates = scan_i8(&codes, &scales, dim, &q_codes, q_scale, 8, |_| true);
    assert_eq!(candidates[0].0, 57, "the identical row must scan first");
    let rescored = rescore_f16(&halves, dim, &query, &candidates);
    assert_eq!(rescored[0].0, 57);
    assert!((rescored[0].1 - 1.0).abs() < 1e-3, "self-cosine at f16 precision");
    // Filtered scan: the excluded identical row never appears.
    let filtered = scan_i8(&codes, &scales, dim, &q_codes, q_scale, 8, |row| row != 57);
    assert!(filtered.iter().all(|(row, _)| *row != 57));
    assert_eq!(filtered.len(), 8);
  }

  #[test]
  fn scan_is_deterministic_across_thread_counts() {
    let dim = 16;
    let n = 5000;
    let mut codes = vec![0i8; n * dim];
    let mut scales = vec![0.0f32; n];
    for i in 0..n {
      let row = unit(&(0..dim).map(|d| ((i * 17 + d * 5) % 11) as f32 - 5.0).collect::<Vec<_>>());
      scales[i] = quantize_row(&row, &mut codes[i * dim..(i + 1) * dim]);
    }
    let query = unit(&(0..dim).map(|d| (d % 3) as f32 - 1.0).collect::<Vec<_>>());
    let mut q_codes = vec![0i8; dim];
    let q_scale = quantize_row(&query, &mut q_codes);
    let wide = scan_i8(&codes, &scales, dim, &q_codes, q_scale, 50, |_| true);
    let narrow = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| scan_i8(&codes, &scales, dim, &q_codes, q_scale, 50, |_| true));
    assert_eq!(wide, narrow);
  }

  #[test]
  fn scan_i8_matches_scalar_reference_bitwise_across_dims() {
    for dim in [7usize, 16, 20, 32, 768] {
      let n = 137;
      let mut codes = vec![0i8; n * dim];
      let mut scales = vec![0.0f32; n];
      for i in 0..n {
        // Introduce deliberate ties (rows i and i+1 identical every 17th row).
        let src = if i % 17 == 1 { i - 1 } else { i };
        let row = unit(&(0..dim).map(|d| pseudo(src, d)).collect::<Vec<_>>());
        scales[i] = quantize_row(&row, &mut codes[i * dim..(i + 1) * dim]);
      }
      let query = unit(&(0..dim).map(|d| pseudo(999, d)).collect::<Vec<_>>());
      let mut q_codes = vec![0i8; dim];
      let q_scale = quantize_row(&query, &mut q_codes);
      let admit = |row: usize| row % 3 != 0;
      let take = 19;
      let actual = scan_i8(&codes, &scales, dim, &q_codes, q_scale, take, admit);

      // Brute-force scalar reference.
      let mut expected: Vec<(usize, f32)> = (0..n)
        .filter(|&r| admit(r))
        .map(|r| {
          let dot: i32 = codes[r * dim..(r + 1) * dim]
            .iter()
            .zip(&q_codes)
            .map(|(&a, &b)| a as i32 * b as i32)
            .sum();
          (r, dot as f32 * scales[r] * q_scale)
        })
        .collect();
      expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      expected.truncate(take);

      let serial = scan_i8_serial(&codes, &scales, dim, &q_codes, q_scale, take, admit);
      for (form, got) in [("parallel", &actual), ("serial", &serial)] {
        assert_eq!(got.len(), expected.len(), "{form} dim={dim}");
        for ((ar, ascore), (er, escore)) in got.iter().zip(&expected) {
          assert_eq!(
            (*ar, ascore.to_bits()),
            (*er, escore.to_bits()),
            "{form} dim={dim} mismatch"
          );
        }
      }
    }
  }

  #[test]
  fn scan_i8_with_stats_matches_scalar_and_is_thread_deterministic() {
    let dim = 32;
    let n = 2500;
    let mut codes = vec![0i8; n * dim];
    let mut scales = vec![0.0f32; n];
    for i in 0..n {
      let row = unit(&(0..dim).map(|d| pseudo(i, d)).collect::<Vec<_>>());
      scales[i] = quantize_row(&row, &mut codes[i * dim..(i + 1) * dim]);
    }
    let query = unit(&(0..dim).map(|d| pseudo(7777, d)).collect::<Vec<_>>());
    let mut q_codes = vec![0i8; dim];
    let q_scale = quantize_row(&query, &mut q_codes);

    let (top, mean, std) = scan_i8_with_stats(&codes, &scales, dim, &q_codes, q_scale, 16);
    let (top_1t, mean_1t, std_1t) = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| scan_i8_with_stats(&codes, &scales, dim, &q_codes, q_scale, 16));
    assert_eq!(top, top_1t);
    assert_eq!(mean.to_bits(), mean_1t.to_bits());
    assert_eq!(std.to_bits(), std_1t.to_bits());

    let mut scores = Vec::with_capacity(n);
    for r in 0..n {
      let dot: i32 = codes[r * dim..(r + 1) * dim]
        .iter()
        .zip(&q_codes)
        .map(|(&a, &b)| a as i32 * b as i32)
        .sum();
      scores.push(dot as f32 * scales[r] * q_scale);
    }
    let ref_mean = scores.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let ref_var = (scores.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64
      - ref_mean * ref_mean)
      .max(0.0);
    assert!((mean - ref_mean).abs() < 1e-12);
    assert!((std - ref_var.sqrt()).abs() < 1e-12);
    assert_eq!(top.len(), 16);
  }
}
