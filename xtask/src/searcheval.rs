//! `cargo xtask searcheval` — the graded retrieval-quality harness (semantic-tier plan,
//! Stage 0). Where `cargo xtask eval` measures agent-task efficiency over THIS repo,
//! searcheval measures RANKING quality on an **arbitrary index** against a hand-graded
//! labels file: per-class NDCG@10 / MRR / recall@5, a per-query rank table, a double-run
//! determinism gate, and (`--overlap`) the tier-vs-exact top-10 agreement figure the ANN
//! owner tracks (docs/wip/BENCHMARKS.md records 66/80 at kernel scale).
//!
//! Labels are data, not code: `xtask/labels/*.json` ship graded sets for this repo,
//! cpython, and the Linux kernel (each with a `<set>.evidence.md` sidecar citing the
//! source line that proves every grade-3 answer). Every labelled name is
//! EXISTENCE-CHECKED against the index before anything is scored — a renamed symbol fails
//! the run loudly instead of silently scoring as a retrieval miss. A label's optional
//! `path` disambiguates duplicate names: a plain suffix (`ends_with`) or, with a leading
//! `/`, a tree-root-anchored path (needs `--root <tree>`; see [`path_matches`]).
//!
//! Metrics are the standard IR definitions, no house variants:
//! * NDCG@10 — graded gains (2^grade − 1), log2(rank+2) discount, ideal DCG from the
//!   query's own grade multiset.
//! * MRR — reciprocal rank of the first grade ≥ 2 hit.
//! * recall@5 — fraction of a query's grade ≥ 2 labels surfaced in the top 5.
//!
//! The index is measured AS IT IS: absent/stale warm tiers are reported (and the numbers
//! then describe the exact fallback), never built behind the caller's back — warm first
//! with `vorpal-index __warm-ann <dir>` when the tier is the thing under test.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use vorpal_index::{SearchFilter, Searcher, records::SearchHitRecord};
use vorpal_kg::{Kg, NodeId};

#[derive(Deserialize)]
struct LabelsFile {
  /// Human note about the set (provenance, grading date); printed, never interpreted.
  #[serde(default)]
  description: String,
  queries: Vec<LabeledQuery>,
}

#[derive(Deserialize)]
struct LabeledQuery {
  class: String,
  query: String,
  relevant: Vec<Relevant>,
}

#[derive(Deserialize)]
struct Relevant {
  name: String,
  /// Optional path disambiguator for corpora where one name has many definitions
  /// (kernel static functions). A plain value is matched against the hit's `path` with
  /// `ends_with`; a value starting with `/` is ANCHORED at the indexed tree's root
  /// (tree-relative equality, `--root` required) — the only form that can single out
  /// `lib/rbtree.c` from its `tools/lib/rbtree.c` mirror.
  #[serde(default)]
  path: Option<String>,
  /// 1 = marginally relevant, 2 = relevant, 3 = the definitive answer.
  grade: u8,
  /// A KNOWN INDEX MISS: the definition exists in the source (the evidence file cites it)
  /// but the indexer does not extract it, and the value says why. The existence gate lets
  /// such a label through and it scores as the miss it is, so an indexer gap lowers the
  /// numbers instead of being dropped from the set. Once the index has the name, the gate
  /// fails until the marker is removed.
  #[serde(default)]
  unindexed: Option<String>,
}

#[derive(Default)]
struct ClassAgg {
  queries: usize,
  ndcg: f64,
  mrr: f64,
  recall: f64,
}

/// Where searcheval's results go besides stdout, and what they must not fall below.
#[derive(Default)]
pub struct Outputs<'a> {
  /// `--json <file>`: per-query ranks and metrics, per-class and overall aggregates, and
  /// the known index misses. Deterministic (no latency), so a committed copy diffs cleanly.
  pub json: Option<&'a Path>,
  /// `--expect <file>`: an earlier `--json` result over the same labels. The run fails if
  /// an overall metric is lower than that file's; a higher one passes with a note to
  /// refresh the file.
  pub expect: Option<&'a Path>,
}

pub fn run(
  index: &Path,
  labels_path: &Path,
  overlap: bool,
  root: Option<&Path>,
  outputs: Outputs<'_>,
) -> Result<()> {
  let raw = std::fs::read_to_string(labels_path)
    .with_context(|| format!("reading {}", labels_path.display()))?;
  let labels: LabelsFile =
    serde_json::from_str(&raw).with_context(|| format!("parsing {}", labels_path.display()))?;
  validate(&labels)?;
  // The index stores paths under the CANONICAL root spelling (the build canonicalizes its
  // src), so an anchored label must be resolved against the same spelling.
  let root: Option<String> = match root {
    Some(r) => Some(
      r.canonicalize()
        .with_context(|| format!("canonicalizing --root {}", r.display()))?
        .to_string_lossy()
        .into_owned(),
    ),
    None => None,
  };
  if root.is_none() && labels.queries.iter().flat_map(|q| &q.relevant).any(is_anchored) {
    bail!("labels use an anchored path (starts with '/'); pass --root <indexed tree>");
  }

  let searcher =
    Searcher::open(index).map_err(|e| anyhow::anyhow!("opening {}: {e}", index.display()))?;
  let (ann_fresh, postings_fresh) = searcher.tiers();
  println!(
    "index {} — ann tier {}, postings tier {}",
    index.display(),
    if ann_fresh { "fresh" } else { "ABSENT/STALE (semantic channel = exact fallback)" },
    if postings_fresh { "fresh" } else { "ABSENT/STALE (name channel = full scan)" },
  );
  match searcher.dense_status() {
    Some((rows, on)) => println!(
      "dense sidecar: {rows} rows, channel {}",
      if on { "ON" } else { "OFF (override)" }
    ),
    None => println!("dense sidecar: none for this encoder/generation"),
  }
  let tier_rec = tier_record(index);
  if let Some(record) = &tier_rec {
    println!("tier record: {record}");
  }
  if !labels.description.is_empty() {
    println!("labels: {}", labels.description);
  }
  if !ann_fresh || !postings_fresh {
    println!("(warm first with `vorpal-index __warm-ann <dir>` to measure the tiers)");
  }

  let known_misses = check_labels_exist(index, &labels)?;
  if !known_misses.is_empty() {
    println!(
      "known index misses, scored as misses ({}): {}",
      known_misses.len(),
      known_misses.join("; ")
    );
  }

  let mut per_query: Vec<serde_json::Value> = Vec::with_capacity(labels.queries.len());
  let mut per_class: BTreeMap<&str, ClassAgg> = BTreeMap::new();
  let mut total_us: u128 = 0;
  let mut max_us: u128 = 0;
  println!("\n-- per query (rank of best top-grade label, 0-based; None = not in top-25) --");
  for q in &labels.queries {
    let started = Instant::now();
    let hits = search(&searcher, &q.query, 25)?;
    let us = started.elapsed().as_micros();
    total_us += us;
    max_us = max_us.max(us);

    // Determinism gate: the repo contract says the same query answers identically.
    let again = search(&searcher, &q.query, 25)?;
    let names = |hs: &[SearchHitRecord]| hs.iter().map(|h| h.node.name.clone()).collect::<Vec<_>>();
    if names(&hits) != names(&again) {
      bail!("non-deterministic ranking for {:?} (double-run mismatch)", q.query);
    }

    let matches = match_labels(
      hits.iter().map(|h| (h.node.name.as_str(), h.node.path.as_str())),
      &q.relevant,
      root.as_deref(),
    );
    let ndcg = ndcg_at(&matches, &q.relevant, 10);
    let mrr = matches
      .iter()
      .filter(|(_, grade)| *grade >= 2)
      .map(|(rank, _)| *rank)
      .min()
      .map(|rank| 1.0 / (rank + 1) as f64)
      .unwrap_or(0.0);
    let relevant2 = q.relevant.iter().filter(|r| r.grade >= 2).count();
    let hit2_in5 = matches.iter().filter(|(rank, grade)| *rank < 5 && *grade >= 2).count();
    let recall = hit2_in5 as f64 / relevant2 as f64;

    let top_grade = q.relevant.iter().map(|r| r.grade).max().unwrap_or(0);
    let best_top = matches
      .iter()
      .filter(|(_, grade)| *grade == top_grade)
      .map(|(rank, _)| *rank)
      .min();
    println!(
      "rank[{}] {:?} -> {:?}  ndcg@10 {:.3}  mrr {:.3}  recall@5 {:.2}",
      q.class, q.query, best_top, ndcg, mrr, recall
    );
    // `VORPAL_SEARCHEVAL_CHANNELS=1`: per-channel provenance of every labelled hit
    // in the top-25 — which channel surfaced it and at what rank (the
    // candidate-generation question the dense channel exists to answer).
    if std::env::var_os("VORPAL_SEARCHEVAL_CHANNELS").is_some() {
      for (rank, grade) in &matches {
        let Some(hit) = hits.get(*rank) else { continue };
        let provenance: Vec<String> = hit
          .channels
          .iter()
          .map(|c| format!("{}#{}", c.channel, c.rank))
          .collect();
        println!(
          "    label {:?} (grade {grade}) fused#{}  channels [{}]",
          hit.node.name,
          rank + 1,
          provenance.join(", ")
        );
      }
    }

    per_query.push(serde_json::json!({
      "class": q.class,
      "query": q.query,
      "best_top_grade_rank": best_top,
      "ndcg10": round6(ndcg),
      "mrr": round6(mrr),
      "recall5": round6(recall),
      "matched": matches.iter().map(|(rank, grade)| serde_json::json!({
        "rank": rank, "grade": grade, "name": hits.get(*rank).map(|h| h.node.name.as_str()),
      })).collect::<Vec<_>>(),
    }));

    let agg = per_class.entry(q.class.as_str()).or_default();
    agg.queries += 1;
    agg.ndcg += ndcg;
    agg.mrr += mrr;
    agg.recall += recall;
  }

  println!("\n| class | queries | NDCG@10 | MRR | recall@5 |");
  println!("|---|---:|---:|---:|---:|");
  let mut overall = ClassAgg::default();
  for (class, agg) in &per_class {
    let n = agg.queries as f64;
    println!(
      "| {class} | {} | {:.3} | {:.3} | {:.3} |",
      agg.queries,
      agg.ndcg / n,
      agg.mrr / n,
      agg.recall / n
    );
    overall.queries += agg.queries;
    overall.ndcg += agg.ndcg;
    overall.mrr += agg.mrr;
    overall.recall += agg.recall;
  }
  let n = overall.queries as f64;
  println!(
    "| **all** | **{}** | **{:.3}** | **{:.3}** | **{:.3}** |",
    overall.queries,
    overall.ndcg / n,
    overall.mrr / n,
    overall.recall / n
  );
  println!(
    "\nquery latency: mean {} µs, max {} µs (k=25, {} path)",
    total_us.checked_div(labels.queries.len() as u128).unwrap_or(0),
    max_us,
    if ann_fresh { "tier" } else { "exact-fallback" },
  );

  if overlap {
    run_overlap(index, &searcher, ann_fresh, &labels)?;
  }

  let aggregate = |agg: &ClassAgg| {
    let n = agg.queries as f64;
    serde_json::json!({
      "queries": agg.queries,
      "ndcg10": round6(agg.ndcg / n),
      "mrr": round6(agg.mrr / n),
      "recall5": round6(agg.recall / n),
    })
  };
  let result = serde_json::json!({
    "labels": labels_path.file_name().map(|f| f.to_string_lossy().into_owned()),
    "labels_description": labels.description,
    "tiers": { "ann_fresh": ann_fresh, "postings_fresh": postings_fresh },
    "tier_record": tier_rec,
    "dense_channel": std::env::var("VORPAL_DENSE_CHANNEL").ok(),
    "known_index_misses": known_misses,
    "overall": aggregate(&overall),
    "per_class": per_class.iter().map(|(class, agg)| ((*class).to_owned(), aggregate(agg))).collect::<serde_json::Map<_, _>>(),
    "per_query": per_query,
  });
  if let Some(path) = outputs.json {
    std::fs::write(path, serde_json::to_string_pretty(&result)? + "\n")
      .with_context(|| format!("writing {}", path.display()))?;
    println!("results: {}", path.display());
  }
  if let Some(path) = outputs.expect {
    check_expected(&result, path)?;
  }
  Ok(())
}

fn round6(x: f64) -> f64 {
  (x * 1e6).round() / 1e6
}

/// The regression gate behind `--expect`: same queries as the expected file, and no
/// overall metric below it. Rankings are deterministic, so any drop is a real change; the
/// per-query lines name the queries that moved.
fn check_expected(result: &serde_json::Value, path: &Path) -> Result<()> {
  let raw = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
  let expected: serde_json::Value =
    serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
  let queries = |v: &serde_json::Value| -> Vec<(String, String)> {
    v["per_query"]
      .as_array()
      .map(|qs| {
        qs.iter()
          .map(|q| (q["class"].as_str().unwrap_or("").to_owned(), q["query"].as_str().unwrap_or("").to_owned()))
          .collect()
      })
      .unwrap_or_default()
  };
  if queries(result) != queries(&expected) {
    bail!(
      "{} was measured over a different query set; re-measure it with --json against these labels",
      path.display()
    );
  }
  let (now, then) = (&result["per_query"], &expected["per_query"]);
  for (i, q) in now.as_array().into_iter().flatten().enumerate() {
    let a = q.get("ndcg10").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
    let b = then.get(i).and_then(|t| t.get("ndcg10")).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
    if a != b {
      println!("moved: {:?} ndcg@10 {b:.3} -> {a:.3}", q["query"].as_str().unwrap_or(""));
    }
  }
  let mut dropped = Vec::new();
  let mut rose = false;
  for metric in ["ndcg10", "mrr", "recall5"] {
    let a = result["overall"][metric].as_f64().unwrap_or(0.0);
    let b = expected["overall"][metric].as_f64().unwrap_or(0.0);
    if a < b {
      dropped.push(format!("{metric} {b:.3} -> {a:.3}"));
    } else if a > b {
      rose = true;
    }
  }
  if !dropped.is_empty() {
    bail!("search quality fell below {}: {}", path.display(), dropped.join(", "));
  }
  if rose {
    println!("search quality rose above {}; refresh it with --json", path.display());
  } else {
    println!("search quality matches {}", path.display());
  }
  Ok(())
}

/// Tier-vs-exact agreement: the same queries through the as-is searcher and through
/// [`Searcher::open_exact`] (every approximate tier refused), compared over the top 10 —
/// positional agreement (the BENCHMARKS 66/80 figure) and set agreement (misses that are
/// pure reordering vs candidates the beam never surfaced).
/// The warm's tier record (`ann.model.json` in the generation): which tier it built, the
/// learned weights' hash (which model a build trained: two builds of one tree that rank
/// differently show it here), and the per-corpus BM25 verdict with the probe tally behind
/// it, so a result file says what it measured. `None` when the index carries no record.
fn tier_record(index: &Path) -> Option<serde_json::Value> {
  let raw =
    std::fs::read_to_string(vorpal_kg::resolve_index_dir(index).join("ann.model.json")).ok()?;
  let record: serde_json::Value = serde_json::from_str(&raw).ok()?;
  let field = |key: &str| record.get(key).cloned().unwrap_or(serde_json::Value::Null);
  Some(serde_json::json!({
    "tier": field("tier"),
    "model_id": field("model_id"),
    "weights_hash": field("weights_hash"),
    "retrofit": field("retrofit"),
    "train_kinds": field("train_kinds"),
    "bm25": field("bm25"),
    "bm25_gate": field("bm25_gate"),
  }))
}

fn run_overlap(index: &Path, tier: &Searcher, ann_fresh: bool, labels: &LabelsFile) -> Result<()> {
  if !ann_fresh {
    println!("\noverlap: skipped — the ann tier is absent/stale, both paths are already exact");
    return Ok(());
  }
  let exact = Searcher::open_exact(index)
    .map_err(|e| anyhow::anyhow!("opening exact reference on {}: {e}", index.display()))?;
  println!("\n-- tier vs exact reference (top-10) --");
  let (mut pos_agree, mut set_agree, mut slots) = (0usize, 0usize, 0usize);
  let mut exact_us: u128 = 0;
  for q in &labels.queries {
    let t: Vec<String> =
      search(tier, &q.query, 10)?.into_iter().map(|h| h.node.name).collect();
    let started = Instant::now();
    let e: Vec<String> =
      search(&exact, &q.query, 10)?.into_iter().map(|h| h.node.name).collect();
    exact_us += started.elapsed().as_micros();
    let n = t.len().min(e.len());
    let pos = t.iter().zip(&e).filter(|(a, b)| a == b).count();
    let set = t.iter().filter(|name| e.contains(name)).count();
    pos_agree += pos;
    set_agree += set;
    slots += n;
    println!("overlap[{}] {:?}: {pos}/{n} positions, {set}/{n} set", q.class, q.query);
  }
  println!(
    "overlap total: {pos_agree}/{slots} positions, {set_agree}/{slots} set; exact path mean {} ms",
    (exact_us / 1000).checked_div(labels.queries.len() as u128).unwrap_or(0)
  );
  Ok(())
}

fn search(searcher: &Searcher, query: &str, k: usize) -> Result<Vec<SearchHitRecord>> {
  searcher
    .records(query, k, &SearchFilter::default())
    .map_err(|e| anyhow::anyhow!("search {query:?}: {e}"))
}

fn is_anchored(r: &Relevant) -> bool {
  r.path.as_deref().is_some_and(|p| p.starts_with('/'))
}

/// The label-path rule: no path = any definition of the name; a plain path = `ends_with`
/// on the hit's (canonical, absolute) path; an anchored path (`/…`) = equality with the
/// hit's tree-relative path under `root`. An anchored label with no root never matches
/// (`run` refuses that configuration up front, so it is unreachable there).
fn path_matches(hit_path: &str, label_path: Option<&str>, root: Option<&str>) -> bool {
  match label_path {
    None => true,
    Some(anchored) if anchored.starts_with('/') => root.is_some_and(|root| {
      let rel = vorpal_kg::identity::tree_relative(hit_path, root);
      rel != hit_path && anchored[1..] == *rel
    }),
    Some(suffix) => hit_path.ends_with(suffix),
  }
}

/// Greedy rank-order label consumption: each hit takes the first unconsumed label it
/// matches (name equality + the path rule), each label scores at its best rank only —
/// duplicate definitions of a labelled name never double-count.
fn match_labels<'a>(
  hits: impl Iterator<Item = (&'a str, &'a str)>,
  relevant: &[Relevant],
  root: Option<&str>,
) -> Vec<(usize, u8)> {
  let mut open: Vec<(&Relevant, bool)> = relevant.iter().map(|r| (r, false)).collect();
  let mut matches = Vec::new();
  for (rank, (name, path)) in hits.enumerate() {
    let found = open.iter_mut().find(|(r, consumed)| {
      !*consumed && r.name == name && path_matches(path, r.path.as_deref(), root)
    });
    if let Some((r, consumed)) = found {
      *consumed = true;
      matches.push((rank, r.grade));
    }
  }
  matches
}

fn ndcg_at(matches: &[(usize, u8)], relevant: &[Relevant], k: usize) -> f64 {
  let gain = |grade: u8| 1u32.checked_shl(u32::from(grade)).unwrap_or(u32::MAX).saturating_sub(1) as f64;
  let discount = |rank: usize| 1.0 / ((rank + 2) as f64).log2();
  let dcg: f64 = matches
    .iter()
    .filter(|(rank, _)| *rank < k)
    .map(|(rank, grade)| gain(*grade) * discount(*rank))
    .sum();
  let mut grades: Vec<u8> = relevant.iter().map(|r| r.grade).collect();
  grades.sort_unstable_by(|a, b| b.cmp(a));
  let idcg: f64 = grades
    .iter()
    .take(k)
    .enumerate()
    .map(|(rank, grade)| gain(*grade) * discount(rank))
    .sum();
  // validate() guarantees ≥1 label with grade ≥ 2, so idcg > 0. The `== 0.0` arm also
  // normalizes IEEE −0.0 (an empty match sum) so a total miss prints as 0.000.
  if dcg == 0.0 { 0.0 } else { dcg / idcg }
}

fn validate(labels: &LabelsFile) -> Result<()> {
  if labels.queries.is_empty() {
    bail!("labels file has no queries");
  }
  for q in &labels.queries {
    if q.class.is_empty() {
      bail!("query {:?} has an empty class", q.query);
    }
    if q.relevant.is_empty() {
      bail!("query {:?} has no relevant labels", q.query);
    }
    if q.relevant.iter().all(|r| r.grade < 2) {
      bail!("query {:?} has no grade ≥ 2 label — MRR/recall would be vacuous", q.query);
    }
    for r in &q.relevant {
      if !(1..=3).contains(&r.grade) {
        bail!("query {:?}: label {:?} grade {} outside 1..=3", q.query, r.name, r.grade);
      }
    }
    for (i, a) in q.relevant.iter().enumerate() {
      if q.relevant[..i].iter().any(|b| a.name == b.name && a.path == b.path) {
        bail!("query {:?}: duplicate label {:?}", q.query, a.name);
      }
    }
  }
  Ok(())
}

/// One full node-segment pass proving every labelled NAME exists in the index — stale
/// labels (a refactor renamed the symbol) fail the run before any metric is computed.
/// Existence is name-level; `path` suffixes only disambiguate at match time. Labels marked
/// `unindexed` are the exception: they must be ABSENT (and are returned, to be reported as
/// misses), so a fixed indexer gap shows up as a failure that asks for the marker's removal.
fn check_labels_exist(index: &Path, labels: &LabelsFile) -> Result<Vec<String>> {
  let kg = Kg::load(index).map_err(|e| anyhow::anyhow!("loading kg: {e}"))?;
  let mut needed: BTreeMap<&str, bool> = labels
    .queries
    .iter()
    .flat_map(|q| q.relevant.iter().map(|r| (r.name.as_str(), false)))
    .collect();
  let unindexed: BTreeMap<&str, &str> = labels
    .queries
    .iter()
    .flat_map(|q| &q.relevant)
    .filter_map(|r| r.unindexed.as_deref().map(|why| (r.name.as_str(), why)))
    .collect();
  let mut remaining = needed.len();
  for id in 0..kg.node_count() as u64 {
    if remaining == 0 {
      break;
    }
    if let Some(view) = kg.node(NodeId::new(id))
      && let Some(seen) = needed.get_mut(view.name)
      && !*seen
    {
      *seen = true;
      remaining -= 1;
    }
  }
  let fixed: Vec<&str> =
    unindexed.keys().copied().filter(|name| needed.get(name) == Some(&true)).collect();
  if !fixed.is_empty() {
    bail!(
      "labels marked `unindexed` are in this index now (the indexer gap is fixed; remove the \
       marker and re-measure): {}",
      fixed.join(", ")
    );
  }
  let missing: Vec<&str> = needed
    .iter()
    .filter(|(name, seen)| !**seen && !unindexed.contains_key(*name))
    .map(|(name, _)| *name)
    .collect();
  if !missing.is_empty() {
    bail!(
      "labelled names not in this index (stale labels or wrong index; a definition the \
       indexer misses is labelled with `unindexed`, not dropped): {}",
      missing.join(", ")
    );
  }
  let known: Vec<String> = unindexed.iter().map(|(name, why)| format!("{name} ({why})")).collect();
  Ok(known)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn label(name: &str, path: Option<&str>, grade: u8) -> Relevant {
    Relevant { name: name.into(), path: path.map(str::to_owned), grade, unindexed: None }
  }

  fn result(ndcgs: &[f64]) -> serde_json::Value {
    let n = ndcgs.len() as f64;
    let mean = ndcgs.iter().sum::<f64>() / n;
    serde_json::json!({
      "overall": { "ndcg10": mean, "mrr": mean, "recall5": mean },
      "per_query": ndcgs.iter().enumerate().map(|(i, x)| serde_json::json!({
        "class": "exact", "query": format!("q{i}"), "ndcg10": x,
      })).collect::<Vec<_>>(),
    })
  }

  #[test]
  fn expect_fails_on_a_drop_and_on_a_different_query_set_but_passes_a_rise() {
    let dir = std::env::temp_dir().join(format!("searcheval-expect-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let expected = dir.join("expected.json");
    std::fs::write(&expected, result(&[0.5, 0.5]).to_string()).unwrap();
    assert!(check_expected(&result(&[0.5, 0.5]), &expected).is_ok());
    assert!(check_expected(&result(&[0.5, 0.7]), &expected).is_ok());
    let err = check_expected(&result(&[0.5, 0.4]), &expected).unwrap_err().to_string();
    assert!(err.contains("fell below"), "{err}");
    let err = check_expected(&result(&[0.5, 0.5, 0.5]), &expected).unwrap_err().to_string();
    assert!(err.contains("different query set"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
  }

  #[test]
  fn unindexed_marker_parses_and_defaults_to_none() {
    let file: LabelsFile = serde_json::from_str(
      r#"{"queries":[{"class":"descriptive","query":"q","relevant":[
        {"name":"a","grade":3},
        {"name":"b","grade":2,"unindexed":"macro form not extracted"}]}]}"#,
    )
    .unwrap();
    let relevant = &file.queries[0].relevant;
    assert_eq!(relevant[0].unindexed, None);
    assert_eq!(relevant[1].unindexed.as_deref(), Some("macro form not extracted"));
    assert!(validate(&file).is_ok());
  }

  #[test]
  fn plain_path_is_a_suffix_and_anchored_path_is_tree_relative_equality() {
    let root = "/src/linux";
    let lib = "/src/linux/lib/rbtree.c";
    let tools = "/src/linux/tools/lib/rbtree.c";
    // No path: every definition of the name qualifies.
    assert!(path_matches(lib, None, Some(root)));
    // Plain suffix: BOTH the tree file and its tools/ mirror end with it — the
    // ambiguity the anchored form exists to remove.
    assert!(path_matches(lib, Some("lib/rbtree.c"), Some(root)));
    assert!(path_matches(tools, Some("lib/rbtree.c"), Some(root)));
    assert!(path_matches(tools, Some("/lib/rbtree.c".trim_start_matches('/')), None));
    // Anchored: only the tree-relative equal path.
    assert!(path_matches(lib, Some("/lib/rbtree.c"), Some(root)));
    assert!(!path_matches(tools, Some("/lib/rbtree.c"), Some(root)));
    // Anchored without a root never matches (run() refuses this up front).
    assert!(!path_matches(lib, Some("/lib/rbtree.c"), None));
    // A hit outside the root is never an anchored match, even when its tail agrees.
    assert!(!path_matches("/elsewhere/lib/rbtree.c", Some("/lib/rbtree.c"), Some(root)));
  }

  #[test]
  fn match_labels_consumes_each_label_once_at_its_best_rank() {
    let relevant = vec![
      label("rb_erase", Some("/lib/rbtree.c"), 3),
      label("rb_erase_cached", None, 2),
    ];
    // tools/ mirror ranks first but is not the anchored definition; the real one is
    // rank 2; a second copy of the real one at rank 3 must not double-count.
    let hits = [
      ("rb_erase", "/src/linux/tools/lib/rbtree.c"),
      ("rb_first", "/src/linux/lib/rbtree.c"),
      ("rb_erase", "/src/linux/lib/rbtree.c"),
      ("rb_erase", "/src/linux/lib/rbtree.c"),
      ("rb_erase_cached", "/src/linux/include/linux/rbtree.h"),
    ];
    let matches = match_labels(hits.iter().copied(), &relevant, Some("/src/linux"));
    assert_eq!(matches, vec![(2, 3), (4, 2)]);
    // Without a root the anchored label can never match; the plain one still does.
    let matches = match_labels(hits.iter().copied(), &relevant, None);
    assert_eq!(matches, vec![(4, 2)]);
  }

  #[test]
  fn ndcg_is_one_for_the_ideal_ranking_and_zero_for_a_miss() {
    let relevant = vec![label("a", None, 3), label("b", None, 2), label("c", None, 1)];
    assert!((ndcg_at(&[(0, 3), (1, 2), (2, 1)], &relevant, 10) - 1.0).abs() < 1e-12);
    assert_eq!(ndcg_at(&[], &relevant, 10), 0.0);
    // Reversed order is strictly worse than ideal.
    assert!(ndcg_at(&[(0, 1), (1, 2), (2, 3)], &relevant, 10) < 1.0);
  }

  #[test]
  fn validate_rejects_vacuous_and_duplicate_labels() {
    let file = |relevant: Vec<Relevant>| LabelsFile {
      description: String::new(),
      queries: vec![LabeledQuery { class: "exact".into(), query: "q".into(), relevant }],
    };
    assert!(validate(&file(vec![label("a", None, 1)])).is_err());
    assert!(validate(&file(vec![label("a", None, 3), label("a", None, 2)])).is_err());
    assert!(validate(&file(vec![label("a", None, 3), label("a", Some("x.c"), 2)])).is_ok());
    assert!(validate(&file(vec![label("a", None, 4)])).is_err());
  }
}
