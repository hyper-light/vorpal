//! Seal-time strongly-connected-component sizes over the `calls` subgraph (B6 v1.5 /
//! plan G): `scc_size` — 1 for acyclic nodes, the cycle's node count for recursion knots —
//! persisted as a name-addressed node column, so mutual-recursion clusters are queryable
//! without any runtime graph analysis.
//!
//! Deterministic by construction: nodes root in ascending id order, adjacency lists are
//! built by a stable counting pass over the edge log, and Tarjan's assignment is a pure
//! function of both. Iterative (explicit frame stack) — a recursive walk would overflow on
//! a multi-million-node graph's deep call chains.

use vorpal_graph::{EdgeLog, EdgeType};

const UNVISITED: u32 = u32::MAX;

/// Component size per node over the CALLS edges in `edges`. `n` bounds the id space;
/// out-of-range endpoints (impossible in a sealed writer, tolerated totally) are skipped.
pub(crate) fn scc_sizes(n: usize, edges: &EdgeLog) -> Vec<u32> {
  // Counting-sort adjacency over calls edges only. A node with no outgoing or no incoming
  // calls edge cannot sit on a cycle: it keeps size 1, Tarjan never roots at it, and no
  // adjacency row stores an edge into or out of it.
  let mut degree = vec![0u32; n + 1];
  let mut has_caller = vec![false; n];
  let mut call_edges = 0usize;
  for (src, dst, etype) in edges.iter() {
    if etype.base() == EdgeType::CALLS && (src as usize) < n && (dst as usize) < n {
      degree[src as usize] += 1;
      has_caller[dst as usize] = true;
      call_edges += 1;
    }
  }
  let cyclic: Vec<bool> = degree[..n]
    .iter()
    .zip(&has_caller)
    .map(|(&out, &called)| out > 0 && called)
    .collect();
  drop(has_caller);
  let mut offsets = vec![0u32; n + 1];
  for i in 0..n {
    offsets[i + 1] = offsets[i] + degree[i];
  }
  drop(degree);
  let mut adj = vec![0u32; call_edges];
  // `row_end[v]` closes v's row after the scatter: rows keep only edges between cyclic nodes.
  let mut row_end = offsets[..n].to_vec();
  for (src, dst, etype) in edges.iter() {
    let (s, d) = (src as usize, dst as usize);
    if etype.base() == EdgeType::CALLS && s < n && d < n && cyclic[s] && cyclic[d] {
      adj[row_end[s] as usize] = dst;
      row_end[s] += 1;
    }
  }

  let mut index = vec![UNVISITED; n];
  let mut lowlink = vec![0u32; n];
  let mut on_stack = vec![false; n];
  let mut stack: Vec<u32> = Vec::new();
  let mut sizes = vec![1u32; n];
  let mut next_index = 0u32;
  // Explicit DFS frames: (node, next adjacency position within its list).
  let mut frames: Vec<(u32, u32)> = Vec::new();

  for root in 0..n as u32 {
    if !cyclic[root as usize] || index[root as usize] != UNVISITED {
      continue;
    }
    frames.push((root, 0));
    while let Some(frame) = frames.last_mut() {
      let v = frame.0;
      let vi = v as usize;
      if frame.1 == 0 && index[vi] == UNVISITED {
        index[vi] = next_index;
        lowlink[vi] = next_index;
        next_index += 1;
        stack.push(v);
        on_stack[vi] = true;
      }
      let start = offsets[vi] as usize;
      let end = row_end[vi] as usize;
      let mut descended = false;
      while (frame.1 as usize) < end - start {
        let w = adj[start + frame.1 as usize];
        frame.1 += 1;
        let wi = w as usize;
        if index[wi] == UNVISITED {
          frames.push((w, 0));
          descended = true;
          break;
        } else if on_stack[wi] {
          lowlink[vi] = lowlink[vi].min(index[wi]);
        }
      }
      if descended {
        continue;
      }
      frames.pop();
      if let Some(parent) = frames.last() {
        let pi = parent.0 as usize;
        lowlink[pi] = lowlink[pi].min(lowlink[vi]);
      }
      if lowlink[vi] == index[vi] {
        // v roots a component: its members are exactly the stack's tail from v
        // (each node is on the stack at most once). Assign sizes in place and
        // truncate — the per-component collection Vec this replaces allocated
        // ONCE PER NODE on acyclic-majority graphs (8.8M allocations at kernel
        // scale for mostly `size == 1` answers), in every language's corpus.
        if let Some(start) = stack.iter().rposition(|&w| w == v) {
          let size = (stack.len() - start) as u32;
          for &w in &stack[start..] {
            on_stack[w as usize] = false;
            sizes[w as usize] = size;
          }
          stack.truncate(start);
        }
      }
    }
  }
  sizes
}

#[cfg(test)]
mod tests {
  use super::*;

  fn log(edges: &[(u32, u32)]) -> EdgeLog {
    let mut out = EdgeLog::new();
    for &(s, d) in edges {
      out.push(s, d, EdgeType::CALLS.with_confidence(100));
    }
    out
  }

  #[test]
  fn cycles_knots_and_singletons() {
    // 0→1→2→0 (triangle), 3→4 (chain), 5 isolated, 6⇄6 (self-loop is a 1-node SCC).
    let edges = log(&[(0, 1), (1, 2), (2, 0), (3, 4), (6, 6)]);
    let sizes = scc_sizes(7, &edges);
    assert_eq!(sizes, vec![3, 3, 3, 1, 1, 1, 1]);

    // Two interlocking cycles form one component: 0→1→2→0 plus 2→3→1.
    let edges = log(&[(0, 1), (1, 2), (2, 0), (2, 3), (3, 1)]);
    assert_eq!(scc_sizes(4, &edges), vec![4, 4, 4, 4]);

    // Non-calls edges never bind components.
    let mut edges = EdgeLog::new();
    edges.push(0, 1, EdgeType::CALLS.with_confidence(100));
    edges.push(1, 0, EdgeType::REFERENCES.with_confidence(100));
    assert_eq!(scc_sizes(2, &edges), vec![1, 1]);
  }

  /// Sizes equal the mutual-reachability class sizes of a naive closure, on seeded random
  /// graphs mixing calls and non-calls edges, self-loops, and out-of-range endpoints.
  #[test]
  fn sizes_match_mutual_reachability_oracle() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    for round in 0..48u64 {
      let n = 1 + (round as usize * 7) % 30;
      let mut log = EdgeLog::new();
      let mut calls: Vec<(usize, usize)> = Vec::new();
      for _ in 0..(round as usize * 5) % 70 {
        let (s, d) = ((next() % (n as u64 + 2)) as u32, (next() % n as u64) as u32);
        let etype = if next() % 4 == 0 { EdgeType::REFERENCES } else { EdgeType::CALLS };
        log.push(s, d, etype.with_confidence(100));
        if etype == EdgeType::CALLS && (s as usize) < n {
          calls.push((s as usize, d as usize));
        }
      }
      let mut reach = vec![vec![false; n]; n];
      for (u, row) in reach.iter_mut().enumerate() {
        row[u] = true;
        let mut queue = vec![u];
        while let Some(at) = queue.pop() {
          for &(s, d) in &calls {
            if s == at && !row[d] {
              row[d] = true;
              queue.push(d);
            }
          }
        }
      }
      let expected: Vec<u32> = (0..n)
        .map(|u| (0..n).filter(|&v| reach[u][v] && reach[v][u]).count() as u32)
        .collect();
      assert_eq!(scc_sizes(n, &log), expected, "round {round}");
    }
  }

  #[test]
  fn deep_chain_does_not_overflow() {
    // A 200k-deep call chain — the recursive formulation would blow the thread stack.
    let n = 200_000u32;
    let mut edges = EdgeLog::new();
    for i in 0..n - 1 {
      edges.push(i, i + 1, EdgeType::CALLS.with_confidence(100));
    }
    // Close the loop: the whole chain is one giant SCC.
    edges.push(n - 1, 0, EdgeType::CALLS.with_confidence(100));
    let sizes = scc_sizes(n as usize, &edges);
    assert!(sizes.iter().all(|&s| s == n), "one {n}-node component");
  }
}
