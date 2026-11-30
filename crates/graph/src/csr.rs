//! Directed CSR with an aligned edge-type payload column (read form, §9.3).
//!
//! Built by GVEL-style counting-scatter (degree histogram → prefix sum → scatter, §11.2): one
//! pass to count, one to place, keeping the `etype` column in step with `targets`. Both passes
//! split the ROW space into one contiguous range per pool thread: each range counts and places
//! only its own rows while walking the edges in their original order, so every row fills in
//! exactly the serial order and the bytes never depend on the thread count.

use rayon::prelude::*;
use vorpal_mem::{PodColumn, prefetch_read};

/// Rows per partition when `node_count` rows split across `parts` workers.
fn rows_per_part(node_count: usize, parts: usize) -> usize {
  node_count.div_ceil(parts.max(1)).max(1)
}

/// Prefix row offsets (length `node_count + 1`) for one row per `keys` entry.
///
/// Panics when a key is outside `0..node_count`, as indexing the row table always did.
fn row_offsets_of(node_count: usize, keys: &[u32], parts: usize) -> Vec<u64> {
  let mut row_offsets = vec![0u64; node_count + 1];
  let rows_per = rows_per_part(node_count, parts);
  row_offsets[1..]
    .par_chunks_mut(rows_per)
    .enumerate()
    .for_each(|(part, counts)| {
      let lo = part * rows_per;
      for &key in keys {
        if let Some(count) = (key as usize).checked_sub(lo).and_then(|row| counts.get_mut(row)) {
          *count += 1;
        }
      }
    });
  for i in 1..=node_count {
    row_offsets[i] += row_offsets[i - 1];
  }
  assert_eq!(
    row_offsets[node_count] as usize,
    keys.len(),
    "edge endpoint outside the node range"
  );
  row_offsets
}

/// Place every `(row, other, etype)` the `edges` walk yields into its row, rows filling in walk
/// order. `edges` is walked once per partition; each partition writes only its own rows'
/// disjoint slot range.
fn scatter_rows<I, F>(row_offsets: &[u64], parts: usize, edges: F) -> (Vec<u32>, Vec<u16>)
where
  F: Fn() -> I + Sync,
  I: Iterator<Item = (u32, u32, u16)>,
{
  let node_count = row_offsets.len() - 1;
  let m = row_offsets[node_count] as usize;
  let mut targets = vec![0u32; m];
  let mut out_etypes = vec![0u16; m];
  let rows_per = rows_per_part(node_count, parts);
  let mut regions = Vec::with_capacity(node_count.div_ceil(rows_per));
  let mut targets_rest: &mut [u32] = &mut targets;
  let mut etypes_rest: &mut [u16] = &mut out_etypes;
  for lo in (0..node_count).step_by(rows_per) {
    let hi = (lo + rows_per).min(node_count);
    let len = (row_offsets[hi] - row_offsets[lo]) as usize;
    let (region_targets, rest) = std::mem::take(&mut targets_rest).split_at_mut(len);
    targets_rest = rest;
    let (region_etypes, rest) = std::mem::take(&mut etypes_rest).split_at_mut(len);
    etypes_rest = rest;
    regions.push((lo, hi, region_targets, region_etypes));
  }
  regions
    .into_par_iter()
    .for_each(|(lo, hi, region_targets, region_etypes)| {
      let base = row_offsets[lo];
      let mut cursor: Vec<usize> = row_offsets[lo..hi]
        .iter()
        .map(|&offset| (offset - base) as usize)
        .collect();
      for (row, other, etype) in edges() {
        if let Some(next) = (row as usize).checked_sub(lo).and_then(|at| cursor.get_mut(at)) {
          region_targets[*next] = other;
          region_etypes[*next] = etype;
          *next += 1;
        }
      }
    });
  (targets, out_etypes)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DirectedCsr {
  /// `row_offsets[u]..row_offsets[u + 1]` bounds node `u`'s slice; length `node_count + 1`.
  row_offsets: PodColumn<u64>,
  /// The other endpoint per edge (dst for out-CSR, src for in-CSC).
  targets: PodColumn<u32>,
  /// Edge label per edge, aligned 1:1 with `targets`.
  etypes: PodColumn<u16>,
}

impl DirectedCsr {
  /// Build from parallel `(key, other, etype)` columns, where `key` is the row (src for out,
  /// dst for in). All three slices have equal length.
  pub(crate) fn build(node_count: u32, keys: &[u32], others: &[u32], etypes: &[u16]) -> Self {
    Self::build_in_parts(node_count, keys, others, etypes, rayon::current_num_threads())
  }

  fn build_in_parts(
    node_count: u32,
    keys: &[u32],
    others: &[u32],
    etypes: &[u16],
    parts: usize,
  ) -> Self {
    let row_offsets = row_offsets_of(node_count as usize, keys, parts);
    let (targets, out_etypes) = scatter_rows(&row_offsets, parts, || {
      keys
        .iter()
        .zip(others)
        .zip(etypes)
        .map(|((&key, &other), &etype)| (key, other, etype))
    });
    Self {
      row_offsets: PodColumn::from_vec(row_offsets),
      targets: PodColumn::from_vec(targets),
      etypes: PodColumn::from_vec(out_etypes),
    }
  }

  /// The reverse CSR: every edge `u → v` of `self` becomes an entry `u` in row `v`, and each
  /// row lists its sources in ascending order, i.e. the same bytes as building the in-CSR
  /// from a src-major edge list — without materializing that list. Two passes over the
  /// out-CSR (degree histogram, then scatter); the scatter walks rows in ascending `u`, so
  /// every in-row fills in source order.
  pub(crate) fn transpose(&self, node_count: u32) -> Self {
    self.transpose_in_parts(node_count, rayon::current_num_threads())
  }

  fn transpose_in_parts(&self, node_count: u32, parts: usize) -> Self {
    let n = node_count as usize;
    let row_offsets = row_offsets_of(n, &self.targets, parts);
    let offsets = &self.row_offsets;
    let (targets, out_etypes) = scatter_rows(&row_offsets, parts, || {
      (0..n).flat_map(move |u| {
        let (a, b) = (offsets[u] as usize, offsets[u + 1] as usize);
        self.targets[a..b]
          .iter()
          .zip(&self.etypes[a..b])
          .map(move |(&v, &et)| (v, u as u32, et))
      })
    });
    Self {
      row_offsets: PodColumn::from_vec(row_offsets),
      targets: PodColumn::from_vec(targets),
      etypes: PodColumn::from_vec(out_etypes),
    }
  }

  /// Assemble from already-built columns (the mapped load path).
  pub(crate) fn from_columns(
    row_offsets: PodColumn<u64>,
    targets: PodColumn<u32>,
    etypes: PodColumn<u16>,
  ) -> Self {
    debug_assert_eq!(targets.len(), etypes.len());
    Self {
      row_offsets,
      targets,
      etypes,
    }
  }

  pub(crate) fn row_offsets(&self) -> &[u64] {
    &self.row_offsets
  }

  pub(crate) fn raw_targets(&self) -> &[u32] {
    &self.targets
  }

  pub(crate) fn raw_etypes(&self) -> &[u16] {
    &self.etypes
  }

  pub(crate) fn total_edges(&self) -> usize {
    self.targets.len()
  }

  #[inline]
  fn range(&self, u: u32) -> (usize, usize) {
    let start = self.row_offsets[u as usize] as usize;
    let end = self.row_offsets[u as usize + 1] as usize;
    (start, end)
  }

  pub(crate) fn targets(&self, u: u32) -> &[u32] {
    let (a, b) = self.range(u);
    &self.targets[a..b]
  }

  pub(crate) fn edge_types(&self, u: u32) -> &[u16] {
    let (a, b) = self.range(u);
    &self.etypes[a..b]
  }

  pub(crate) fn degree(&self, u: u32) -> usize {
    let (a, b) = self.range(u);
    b - a
  }

  /// Visit `u`'s neighbors, prefetching the adjacency of the neighbor `distance` hops ahead
  /// (§8.3 software pipeline). `distance == 0` is the plain scan.
  pub(crate) fn for_each_prefetched<F: FnMut(u32, u16)>(&self, u: u32, distance: usize, mut f: F) {
    let (a, b) = self.range(u);
    let ts = &self.targets[a..b];
    let es = &self.etypes[a..b];
    for i in 0..ts.len() {
      if distance != 0 {
        if let Some(&ahead) = ts.get(i + distance) {
          let off = self.row_offsets[ahead as usize] as usize;
          if off < self.targets.len() {
            prefetch_read(&self.targets[off] as *const u32);
          }
        }
      }
      f(ts[i], es[i]);
    }
  }
}

#[cfg(test)]
mod transpose_tests {
  use super::DirectedCsr;

  /// Deterministic LCG so the test needs no dev-dependency.
  fn edges(n: u32, m: usize, seed: u64) -> (Vec<u32>, Vec<u32>, Vec<u16>) {
    let mut x = seed;
    let mut next = move || {
      x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      (x >> 33) as u32
    };
    let mut srcs = Vec::with_capacity(m);
    let mut dsts = Vec::with_capacity(m);
    let mut etypes = Vec::with_capacity(m);
    for _ in 0..m {
      srcs.push(next() % n);
      dsts.push(next() % n);
      etypes.push((next() % 7) as u16);
    }
    (srcs, dsts, etypes)
  }

  /// Rows hold their edges in input order: the oracle is a stable sort of the edge indices
  /// by row. Every partition count yields the same bytes, including more parts than rows.
  #[test]
  fn build_and_transpose_match_stable_sort_for_every_partition_count() {
    for (n, m, seed) in [(1u32, 0usize, 7u64), (3, 50, 8), (64, 1_000, 9), (500, 9_000, 10)] {
      let (srcs, dsts, etypes) = edges(n, m, seed);
      let mut order: Vec<usize> = (0..m).collect();
      order.sort_by_key(|&i| srcs[i]);
      let mut expected_offsets = vec![0u64; n as usize + 1];
      for &s in &srcs {
        expected_offsets[s as usize + 1] += 1;
      }
      for i in 1..=n as usize {
        expected_offsets[i] += expected_offsets[i - 1];
      }
      let expected_targets: Vec<u32> = order.iter().map(|&i| dsts[i]).collect();
      let expected_etypes: Vec<u16> = order.iter().map(|&i| etypes[i]).collect();
      let serial_in = DirectedCsr::build_in_parts(n, &dsts, &srcs, &etypes, 1);
      for parts in [1usize, 2, 3, 7, 64, 1_000] {
        let out = DirectedCsr::build_in_parts(n, &srcs, &dsts, &etypes, parts);
        assert_eq!(out.row_offsets(), &expected_offsets[..], "offsets n={n} parts={parts}");
        assert_eq!(out.raw_targets(), &expected_targets[..], "targets n={n} parts={parts}");
        assert_eq!(out.raw_etypes(), &expected_etypes[..], "etypes n={n} parts={parts}");
        let inc = out.transpose_in_parts(n, parts);
        let serial = out.transpose_in_parts(n, 1);
        assert_eq!(inc.row_offsets(), serial.row_offsets(), "in offsets n={n} parts={parts}");
        assert_eq!(inc.raw_targets(), serial.raw_targets(), "in targets n={n} parts={parts}");
        assert_eq!(inc.raw_etypes(), serial.raw_etypes(), "in etypes n={n} parts={parts}");
        assert_eq!(inc.row_offsets(), serial_in.row_offsets(), "in rows n={n}");
      }
    }
  }

  /// An endpoint outside the node range fails loudly instead of dropping the edge.
  #[test]
  #[should_panic(expected = "edge endpoint outside the node range")]
  fn out_of_range_endpoint_panics() {
    DirectedCsr::build_in_parts(2, &[0, 5], &[1, 0], &[0, 0], 2);
  }

  /// The transpose of the out-CSR must equal the in-CSR built from the src-major edge
  /// list (what `Graph::compact_src_major` used to materialize), column for column.
  #[test]
  fn transpose_matches_src_major_rebuild() {
    for (n, m, seed) in [(1u32, 0usize, 1u64), (5, 40, 2), (64, 1_000, 3), (1_000, 20_000, 4)] {
      let (srcs, dsts, etypes) = edges(n, m, seed);
      let out = DirectedCsr::build(n, &srcs, &dsts, &etypes);
      let mut ms = Vec::with_capacity(m);
      let mut md = Vec::with_capacity(m);
      let mut me = Vec::with_capacity(m);
      for u in 0..n {
        for (&d, &e) in out.targets(u).iter().zip(out.edge_types(u)) {
          ms.push(u);
          md.push(d);
          me.push(e);
        }
      }
      let expected = DirectedCsr::build(n, &md, &ms, &me);
      let got = out.transpose(n);
      assert_eq!(got.row_offsets(), expected.row_offsets(), "offsets n={n} m={m}");
      assert_eq!(got.raw_targets(), expected.raw_targets(), "targets n={n} m={m}");
      assert_eq!(got.raw_etypes(), expected.raw_etypes(), "etypes n={n} m={m}");
    }
  }
}
