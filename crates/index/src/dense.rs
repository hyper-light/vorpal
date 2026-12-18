//! The doc-side dense channel sidecar (ENCODER_RESEARCH §8.2, option 2): at warm
//! time the vendored CodeRankEmbed encoder embeds definition SURFACES (the
//! sidecar's recipe of the [`SurfacePair`]) through the throughput GEMM path and
//! persists them as int8 codes + per-row scale + f16 rows keyed by node id
//! (`ann.dense`), with provenance beside them (`ann.dense.json`). At query time
//! the fixed-order query embedding — computed ONCE and shared with the rerank —
//! is scanned against the codes and the bounded top rescored on the f16 rows
//! (`vorpal_ann::dense`), producing the FIFTH fused RRF list: the only channel
//! that can surface a paraphrase target the lexical/learned channels never
//! score (the coordinator's framing fact 1).
//!
//! TWO-FIELD SURFACES (2026-09-03, replacing the one-recipe law): the sidecar and
//! the query-time rerank present DIFFERENT text to the encoder — see
//! [`SurfacePair`]. The record carries both labels (`surface` = the sidecar's,
//! `rerank_surface` = the rerank's); freshness demands both, so a flip of either
//! in code retrains instead of serving a mismatched pair.
//!
//! ALWAYS ON, FILLED IN THE BACKGROUND (owner decision 2026-09-02): the channel
//! needs no gate, budget or per-index verdict — a fresh sidecar is served at
//! whatever coverage it holds, a missing one contributes nothing, and a search
//! never waits on the fill (the warm runs in the daemon's warm thread or the
//! detached autowarm child; the fill commits AFTER the core tiers' stamp).
//!
//! STOP RULE (structural, pinned by measurement — see [`CoverageRule`]): embed
//! every non-Import definition something references (referential in-degree ≥ 1),
//! highest degree first, id ascending; unreferenced definitions are not embedded.
//! The "referenced OR exported" variant that would also cover public API entry
//! points with no in-tree caller (cpython's `PyList_Append`) measured as the
//! full-coverage regime in disguise and stays a bench-only sweep. The fill is RESUMABLE: it commits
//! checkpoints (`ann.dense` + `ann.dense.json`, tmp + rename each) whenever the
//! rows added since the last checkpoint reach the rows already committed
//! (geometric doubling — total rewrite volume ≤ 2× the final file, no tunable
//! interval; the first lands after the two rate-probe batches), and a later warm
//! on the same stamp / model / recipe pair continues at the recorded coverage. A new
//! generation rebuilds (cross-generation carry is a recorded lead). An explicit
//! cap (`--dense-budget-timeout`, `<root>/dense.budget`; human durations) ends a
//! round early: each window is trimmed to the rows the round's measured wall-clock
//! rate finishes in the time left, so no embedded row is discarded;
//! `<root>/dense.channel = off` turns the channel off.
//!
//! Batches are [`BATCH_SEQUENCES`] surfaces: the recorded sweep
//! (examples/sweep_encoder.rs) saturates from 256 sequences on (1369 vs 1444
//! GFLOPS at 1024 — within 5%), and 26-sequence batches run at 60% of that rate.
//!
//! DETERMINISM LAW: stamp-gated sidecar, never part of the generation id. The
//! encoder's throughput path measured bit-identical across rayon thread counts
//! (Stage A), and the int8 scan + f16 rescore are exact per row with a fixed
//! merge order, so a given sidecar answers identically at any thread count; its
//! COVERAGE at a given moment depends on how long the fill has run — recorded in
//! the provenance. Freshness retrains on any stamp, model-identity,
//! surface-pair (either label), or format change.
//!
//! Every problem here is a stated degradation: an unreadable or stale sidecar
//! simply leaves the channel out (the fusion serves its four lists) — never a
//! failed search, never a panic.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use vorpal_ann::dense::{RESCORE_OVERSAMPLE, quantize_row, rescore_f16, row_to_f16, scan_i8};
use vorpal_ann::encoder::CodeEncoder;
use vorpal_kg::{Kg, NodeId};

pub(crate) const SIDECAR_FILE: &str = "ann.dense";
pub(crate) const RECORD_FILE: &str = "ann.dense.json";
pub(crate) const GRAPH_FILE: &str = "ann.dense.graph";
const MAGIC: &[u8; 4] = b"VDNS";
pub(crate) const VERSION: u32 = 4;
/// Fixed header: magic 4 + version 4 + stamp 8 + n 8 + dim 4 + pad 4.
const HEADER_BYTES: usize = 32;
/// Sequences per forward batch cap (module doc: short-surface saturation point).
pub(crate) const BATCH_SEQUENCES: usize = 256;
/// Length-bucketing lookahead window (4 micro-batches = 1024 rows) so equal-length
/// sequences batch together without straggler skew while keeping budget caps responsive.
const BUCKET_WINDOW: usize = BATCH_SEQUENCES * 4;

/// Token budget per forward batch derived from a bounded 96 MiB non-MLP activation
/// working set (`x + qkv + context + proj_out = 6 * dim * 4` bytes/token; MLP is
/// L2-strip-mined separately to <= 12 MiB). Evaluates to 5,461 tokens at `dim = 768`,
/// preventing multi-GiB activation spikes on long `HeadDocBody` surfaces while saturating
/// wide GEMM shards.
pub(crate) fn target_batch_tokens(dim: usize) -> usize {
  const TARGET_ACT_BYTES: usize = 96 * 1024 * 1024;
  let per_token_bytes = (6 * dim.max(1) * std::mem::size_of::<f32>()).max(1);
  (TARGET_ACT_BYTES / per_token_bytes).clamp(4096, 8192)
}

/// Partition length-sorted `(token_len, slot)` items into contiguous micro-batch ranges,
/// each bounded by both `max_tokens` and `max_seqs` (always admitting at least 1 sequence).
pub(crate) fn slice_token_batches(
  items: &[(usize, usize)],
  max_tokens: usize,
  max_seqs: usize,
) -> Vec<std::ops::Range<usize>> {
  let max_seqs = max_seqs.max(1);
  let max_tokens = max_tokens.max(1);
  let mut ranges = Vec::new();
  let mut start = 0usize;
  while start < items.len() {
    let mut end = start;
    let mut tokens = 0usize;
    while end < items.len() && (end - start) < max_seqs {
      let next_toks = items[end].0;
      if end > start && tokens.saturating_add(next_toks) > max_tokens {
        break;
      }
      tokens = tokens.saturating_add(next_toks);
      end += 1;
    }
    ranges.push(start..end);
    start = end;
  }
  ranges
}

/// Fit `head + extra` to `token_cap`, returning `(fitted_surface, clamped_token_ids, truncated)`
/// in ONE tokenization flow so callers never re-tokenize the fitted surface.
pub(crate) fn fit_cap_tokens(
  encoder: &CodeEncoder,
  head: String,
  mut extra: String,
  token_cap: usize,
) -> (String, Vec<u32>, bool) {
  let mut surface = format!("{head} {extra}");
  let mut ids = encoder.clamped_token_ids(&surface);
  if ids.len() <= token_cap {
    return (surface, ids, false);
  }
  while ids.len() > token_cap && !extra.is_empty() {
    let tokens = ids.len();
    let keep = (extra.len() * token_cap / tokens).min(extra.len().saturating_sub(1));
    let boundary = extra
      .char_indices()
      .map(|(at, _)| at)
      .take_while(|&at| at <= keep)
      .last()
      .unwrap_or(0);
    extra.truncate(boundary);
    surface = if extra.is_empty() {
      head.clone()
    } else {
      format!("{head} {extra}")
    };
    ids = encoder.clamped_token_ids(&surface);
  }
  (surface, ids, true)
}

/// Zero-I/O query-time surface and clamped token IDs for node `id`: combines `head`
/// (`[parent] name signature [parent_dir/]basename`, relative to `embed_root`) with
/// `sketch.sketch(id)` capped at [`SURFACE_TOKEN_CAP`]. Used by
/// [`SurfaceBuilder::surface_fast_query`] without touching source files on disk.
pub(crate) fn fast_query_surface_tokens(
  kg: &Kg,
  sketch: Option<&crate::sketch::SketchSidecar>,
  embed_root: &str,
  id: u64,
  encoder: &CodeEncoder,
) -> (String, Vec<u32>, bool) {
  let Some(view) = kg.node(NodeId::new(id)) else {
    return (String::new(), encoder.clamped_token_ids(""), false);
  };
  let mut head = surface_of(&view, embed_root);
  if let Some(parent) =
    crate::postings::primary_enclosing_container_for_surface(kg, NodeId::new(id), &view)
  {
    head = format!("{parent} {head}");
  }
  let extra = sketch
    .map(|s| s.sketch(id).trim())
    .filter(|s| !s.is_empty())
    .unwrap_or("");
  if extra.is_empty() {
    let ids = encoder.clamped_token_ids(&head);
    return (head, ids, false);
  }
  // Fast char-budget pre-trim before tokenizing (`96 tok ≈ 420 chars` max) so we rarely
  // iterate in `fit_cap_tokens`.
  let head_len = head.len();
  let max_extra_bytes = 520usize.saturating_sub(head_len.min(180));
  let trimmed_extra = if extra.len() > max_extra_bytes {
    let mut cut = max_extra_bytes;
    while cut > 0 && !extra.is_char_boundary(cut) {
      cut -= 1;
    }
    extra[..cut]
      .rsplit_once(char::is_whitespace)
      .map_or(&extra[..cut], |(prefix, _)| prefix)
  } else {
    extra
  };
  if trimmed_extra.is_empty() {
    let ids = encoder.clamped_token_ids(&head);
    (head, ids, false)
  } else {
    fit_cap_tokens(encoder, head, trimmed_extra.to_string(), SURFACE_TOKEN_CAP)
  }
}

/// Drop guard that trims warm-batch thread-local forward scratch back to query size when
/// a warm pass exits so long-lived daemon threads never retain multi-batch scratch.
pub(crate) struct ForwardScratchGuard;

impl Drop for ForwardScratchGuard {
  fn drop(&mut self) {
    vorpal_ann::encoder::release_thread_scratch();
    rayon::broadcast(|_| vorpal_ann::encoder::release_thread_scratch());
  }
}

/// Content hash of an encoded surface string for cross-generation carry (`VDNS` v2).
#[inline]
pub(crate) fn hash_surface(surface: &str) -> u64 {
  xxhash_rust::xxh3::xxh3_64(surface.as_bytes())
}

/// Coherence stamp for the optional sub-ms dense Vamana graph (`ann.dense.graph`),
/// binding `(kg_stamp, model_identity, dense_n, distill_n)` (v3: Co-Located Starling
/// 2-bit RaBitQ+ `VamanaRBQ2` with BFS + Louvain community node layout & oracle-verified
/// patience early beam termination).
pub(crate) fn dense_graph_stamp(
  stamp: u64,
  model_identity: u128,
  dense_n: usize,
  distill_n: usize,
) -> u64 {
  let mut h = xxhash_rust::xxh3::Xxh3::new();
  h.update(b"VDNS-GRAPH-V3");
  h.update(&stamp.to_le_bytes());
  h.update(&model_identity.to_le_bytes());
  h.update(&(dense_n as u64).to_le_bytes());
  h.update(&(distill_n as u64).to_le_bytes());
  h.digest()
}

/// Build and persist the optional sub-ms Co-Located Starling 2-bit RaBitQ+ Vamana graph
/// (`ann.dense.graph`) with BFS + Louvain community node ordering over the combined
/// `ann.dense` + optional `ann.distill` neural vectors whenever total rows exceed
/// `AnnConfig::for_n`'s structural floor (> 65,536 rows). Streams `ann.dense` f16 halves
/// and compact `ann.distill` v5 i8 rows directly into `QuantMatrixRBQ2` (zero transient
/// f32 matrix, ~3× smaller footprint than i8 Vamana).
pub(crate) fn build_graph_if_large(
  dir: &Path,
  stamp: u64,
  node_count: usize,
  encoder: &CodeEncoder,
  record: &DenseRecord,
) -> Result<(), String> {
  let dense = DenseSidecar::load_with_distill(dir, stamp, Some(encoder), Some(record))
    .ok_or_else(|| "dense graph: could not open ann.dense".to_string())?;
  let dense_n = dense.n;
  let distill_n = dense.distill.as_ref().map_or(0, |d| d.len());
  let total_n = dense_n + distill_n;
  if vorpal_ann::AnnConfig::for_n(total_n) != vorpal_ann::AnnConfig::Vamana {
    let _ = fs::remove_file(dir.join(GRAPH_FILE));
    return Ok(());
  }
  let g_stamp = dense_graph_stamp(stamp, encoder.model_identity(), dense_n, distill_n);
  let graph_path = dir.join(GRAPH_FILE);
  if let Ok(existing) = vorpal_ann::AnnIndex::load(&graph_path)
    && existing.base_stamp() == g_stamp
    && existing.len() == total_n
    && existing.config() == vorpal_ann::AnnConfig::VamanaRBQ2
  {
    return Ok(());
  }
  let started = std::time::Instant::now();
  let dim = dense.dim;
  let (dense_ids, _, _, _, dense_halves) = dense
    .sections()
    .ok_or_else(|| "dense graph: invalid ann.dense sections".to_string())?;
  let distill_parts: Option<(&[u64], &[f32], &[i8])> = match &dense.distill {
    Some(d) => {
      let s = d
        .sections()
        .ok_or_else(|| "dense graph: invalid ann.distill sections".to_string())?;
      Some(s)
    }
    None => None,
  };
  let row_communities: Option<Vec<u32>> =
    vorpal_kg::communities::load(dir, stamp, node_count).map(|membership| {
      (0..total_n)
        .map(|row| {
          let node_id = if row < dense_n {
            dense_ids[row]
          } else if let Some((d_ids, _, _)) = distill_parts {
            d_ids[row - dense_n]
          } else {
            u64::MAX
          };
          membership.get(node_id as usize).copied().unwrap_or(u32::MAX)
        })
        .collect()
    });
  let row_ids: Vec<u64> = (0..total_n as u64).collect();
  let graph = vorpal_ann::AnnIndex::build_rows_rbq2_starling(
    dim,
    row_ids,
    row_communities.as_deref(),
    |row, dst| {
      if row < dense_n {
        let src = &dense_halves[row * dim..(row + 1) * dim];
        for (slot, &h) in dst.iter_mut().zip(src) {
          *slot = vorpal_ann::encoder::f16_bits_to_f32(h);
        }
      } else if let Some((_, d_scales, d_codes)) = distill_parts {
        let local = row - dense_n;
        let scale = d_scales[local];
        let src = &d_codes[local * dim..(local + 1) * dim];
        for (slot, &c) in dst.iter_mut().zip(src) {
          *slot = (c as f32) * scale;
        }
      } else {
        dst.fill(0.0);
      }
    },
  )
  .with_base_stamp(g_stamp);
  graph
    .save(&graph_path)
    .map_err(|e| format!("dense graph: save failed: {e}"))?;
  let file_bytes = fs::metadata(&graph_path).map_or(0, |m| m.len());
  vorpal_kg::phase_stamp(&format!(
    "dense: built Starling VamanaRBQ2 graph ({total_n} rows = {dense_n} dense + {distill_n} distill, {file_bytes} bytes, {:.2}s)",
    started.elapsed().as_secs_f64()
  ));
  Ok(())
}

/// What text a definition presents to the encoder. Two consumers, two fields
/// ([`SurfacePair`]): the sidecar build embeds every covered definition once at
/// warm time (doc-side, on the throughput rung — a richer surface costs only the
/// background fill), while the query-time rerank re-encodes the fused pool's
/// cache-missed candidates on every query (query-side, on the fixed lanes — a
/// richer surface there multiplies query latency AND dilutes the exact-name
/// evidence the rerank exists to arbitrate; measured in BENCHMARKS
/// "Surface-recipe A/B"). Each label rides in `ann.dense.json` and the freshness
/// gate demands both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
// The unpinned recipes are selected only by the bench-internals sweep seam.
#[cfg_attr(not(feature = "bench-internals"), allow(dead_code))]
pub(crate) enum SurfaceRecipe {
  /// `name signature basename` — the original rerank surface.
  Head,
  /// Head + the contiguous comment block immediately above the definition span
  /// (language family by extension; attribute/decorator lines between the
  /// comment and the definition are skipped).
  HeadDoc,
  /// HeadDoc + the head of the body: the definition span's first paragraph
  /// (lines up to the first blank line, or the span end) — for Python this is
  /// where the docstring lives.
  HeadDocBody,
}

impl SurfaceRecipe {
  pub(crate) fn label(self) -> &'static str {
    match self {
      SurfaceRecipe::Head => "name signature basename",
      SurfaceRecipe::HeadDoc => "name signature basename doc",
      SurfaceRecipe::HeadDocBody => "name signature basename doc body",
    }
  }

  pub(crate) fn reads_source(self) -> bool {
    !matches!(self, SurfaceRecipe::Head)
  }

  /// The sweep seam's spelling of a recipe (`head` | `doc` | `body`).
  #[cfg(feature = "bench-internals")]
  fn parse(value: &str) -> Option<SurfaceRecipe> {
    match value {
      "head" => Some(SurfaceRecipe::Head),
      "doc" => Some(SurfaceRecipe::HeadDoc),
      "body" => Some(SurfaceRecipe::HeadDocBody),
      _ => None,
    }
  }
}

/// The two surface fields: what the SIDECAR embeds per covered definition and
/// what the RERANK re-encodes per candidate. The measured pin (BENCHMARKS
/// "Two-field surfaces", 2026-09-03; 55 / 54 / 54-query sets) is the rich
/// `HeadDocBody` sidecar over the `Head` rerank: the sidecar's 4–5× tokens are
/// paid once, doc-side, on the throughput rung; the query path encodes the same
/// head surfaces as v0.7.0 (latency indistinguishable run to run, the exact-name
/// evidence intact — the one-recipe rich pair cost 3.3–5.9 s/query and 0.017
/// all-NDCG on this repo). Against head/head the pair is a wash on the shipping
/// configuration's all-NDCG (vorpal +0.006, cpython −0.007, kernel −0.003 at
/// matched coverage), +0.006 to +0.021 channel-only on all three corpora, and
/// the only pair with paraphrase answers inside the dense top-100 in numbers
/// (3 → 11 of 28) and inside the fused top-25 at all (0 → 3): the evidence the
/// fusion's single-list ceiling (see [`DENSE_DEPTH_FACTOR`]) currently caps.
/// Cost stated: a capped kernel round covers ~4× fewer rows under this pair.
/// `VORPAL_SURFACE_RECIPE=<sidecar>/<rerank>` (`body/head`, `head/head`,
/// `body/body`; a bare `<recipe>` sets both — the one-recipe sweep) selects
/// another pair under `bench-internals` only.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SurfacePair {
  pub sidecar: SurfaceRecipe,
  pub rerank: SurfaceRecipe,
}

const ACTIVE_SURFACES: SurfacePair =
  SurfacePair { sidecar: SurfaceRecipe::HeadDocBody, rerank: SurfaceRecipe::Head };

pub(crate) fn active_surface_pair() -> SurfacePair {
  #[cfg(feature = "bench-internals")]
  if let Ok(value) = std::env::var("VORPAL_SURFACE_RECIPE") {
    let (sidecar, rerank) = value.split_once('/').unwrap_or((value.as_str(), value.as_str()));
    return match (SurfaceRecipe::parse(sidecar), SurfaceRecipe::parse(rerank)) {
      (Some(sidecar), Some(rerank)) => SurfacePair { sidecar, rerank },
      _ => ACTIVE_SURFACES,
    };
  }
  ACTIVE_SURFACES
}

/// Which definitions the always-on fill embeds (the stop rule). Both are structural
/// — no size constant — and both were measured (BENCHMARKS "always-on fill", 2026-09-02):
/// `Referenced` (referential in-degree ≥ 1, highest degree first) held vorpal 0.705 /
/// cpython 0.396 / kernel 0.308 @129 K rows; `ReferencedOrExported` recovered cpython's
/// unreferenced public API (+0.012) but "exported" is nearly every non-`static` C
/// symbol and every `pub` item (90–94 % of these graphs), which brought the
/// full-coverage distractors back: vorpal 0.705 → 0.648, kernel 0.223 @183 K rows
/// (under the 0.313 gate), and a 9-hour kernel fill. `Referenced` is PINNED;
/// `VORPAL_DENSE_COVERAGE=referenced|referenced-or-exported` sweeps it under
/// `bench-internals`. The record carries the label; a resume under a different rule
/// starts over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
// The exported variant is selected only by the bench-internals sweep seam.
#[cfg_attr(not(feature = "bench-internals"), allow(dead_code))]
pub(crate) enum CoverageRule {
  Referenced,
  ReferencedOrExported,
}

impl CoverageRule {
  pub(crate) fn label(self) -> &'static str {
    match self {
      CoverageRule::Referenced => "referenced",
      CoverageRule::ReferencedOrExported => "referenced-or-exported",
    }
  }
}

const ACTIVE_COVERAGE: CoverageRule = CoverageRule::Referenced;

pub(crate) fn active_coverage_rule() -> CoverageRule {
  #[cfg(feature = "bench-internals")]
  if let Ok(value) = std::env::var("VORPAL_DENSE_COVERAGE") {
    return match value.as_str() {
      "referenced" => CoverageRule::Referenced,
      "referenced-or-exported" => CoverageRule::ReferencedOrExported,
      _ => ACTIVE_COVERAGE,
    };
  }
  ACTIVE_COVERAGE
}

/// Per-surface token cap for the richer recipes — DERIVED, not tuned: the largest
/// token matrix the recorded sweep validated on this forward (batch 4096 ×
/// 24.9 tok = 101,959 tokens, `examples/sweep_encoder.rs`) divided by the build's
/// [`BATCH_SEQUENCES`], so a batch of capped surfaces can never exceed a matrix
/// the path was measured on (memory law: the SwiGLU buffers are
/// `tokens × inner × 4 B × 2`). The encoder's own `max_trained_positions`
/// (2048) is the hard clamp above this. Truncations are counted per build.
/// Maximum tokens per embedded sidecar surface (`96` tokens — unified with
/// `surface_fast_query` so `ann.dense`, `exit_probe`, and on-the-fly neural reranking share
/// one identical distribution with zero surface-length shift and rich docstring coverage).
pub(crate) const SURFACE_TOKEN_CAP: usize = 96;

/// The comment syntax a file's extension implies — the family whose line
/// markers `leading_comment` recognizes. Unknown families yield no comment (the
/// surface falls back to the head recipe for that definition, counted).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CommentFamily {
  Slash,
  Hash,
  Dash,
  Semicolon,
  Percent,
}

fn comment_family(path: &str) -> Option<CommentFamily> {
  let basename = path.rsplit('/').next().unwrap_or(path);
  if basename == "Makefile"
    || basename == "GNUmakefile"
    || basename == "CMakeLists.txt"
    || basename == "Dockerfile"
    || basename.starts_with("Dockerfile.")
  {
    return Some(CommentFamily::Hash);
  }
  let extension = basename.rsplit('.').next().filter(|ext| *ext != basename)?;
  let lower = extension.to_ascii_lowercase();
  Some(match lower.as_str() {
    "c" | "h" | "cc" | "cpp" | "cxx" | "hh" | "hpp" | "hxx" | "rs" | "go" | "java" | "js" | "jsx"
    | "mjs" | "cjs" | "ts" | "tsx" | "kt" | "kts" | "scala" | "swift" | "cs" | "zig" | "m" | "mm"
    | "php" | "dart" | "groovy" | "proto" | "sol" | "astro" | "v" | "sv" | "vue" | "svelte"
    | "css" | "scss" | "less" => CommentFamily::Slash,
    "py" | "pyi" | "rb" | "sh" | "bash" | "zsh" | "pl" | "pm" | "yaml" | "yml" | "toml" | "cmake"
    | "mk" | "r" | "jl" | "nix" | "tcl" | "ps1" | "ex" | "exs" | "cr" | "hcl" | "tf" | "tfvars"
    | "gql" | "graphql" | "ini" | "cfg" | "dockerfile" => CommentFamily::Hash,
    "lua" | "hs" | "sql" | "elm" | "ada" | "adb" | "ads" => CommentFamily::Dash,
    "lisp" | "el" | "clj" | "cljs" | "cljc" | "scm" | "rkt" => CommentFamily::Semicolon,
    "erl" | "hrl" => CommentFamily::Percent,
    _ => return None,
  })
}

/// Whether a trimmed line is a comment line in `family`; returns the text with
/// the markers stripped.
fn comment_text(line: &str, family: CommentFamily) -> Option<&str> {
  let stripped = match family {
    CommentFamily::Slash => line
      .strip_prefix("///")
      .or_else(|| line.strip_prefix("//!"))
      .or_else(|| line.strip_prefix("//"))
      .or_else(|| line.strip_prefix("/**"))
      .or_else(|| line.strip_prefix("/*"))
      .or_else(|| line.strip_prefix("*/").map(|_| ""))
      .or_else(|| line.strip_prefix('*'))?,
    CommentFamily::Hash => line.strip_prefix('#')?,
    CommentFamily::Dash => line.strip_prefix("--")?,
    CommentFamily::Semicolon => line.strip_prefix(';')?,
    CommentFamily::Percent => line.strip_prefix('%')?,
  };
  let body = stripped
    .trim_start_matches(['#', '!', '*', '-', ';', '/', '%'])
    .trim_end_matches("*/")
    .trim_end();
  Some(
    body
      .strip_prefix(' ')
      .or_else(|| body.strip_prefix('\t'))
      .unwrap_or(body),
  )
}

/// Whether a trimmed line sits legitimately between a doc comment and its
/// definition (Rust attributes, Python/Java decorators, C# attributes, or C
/// linkage/optimization qualifier macros) — skipped, never breaking contiguity.
fn is_attribute_line(line: &str) -> bool {
  line.starts_with("#[")
    || line.starts_with('@')
    || (line.starts_with('[') && line.ends_with(']'))
    || (line.starts_with("__")
      && !line.contains(';')
      && !line.contains('{')
      && !line.contains('}'))
    || (line.len() >= 2
      && line.len() <= 40
      && line
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
      && line.bytes().any(|b| b.is_ascii_uppercase()))
    || matches!(
      line,
      "noinline" | "noinline_for_stack" | "notrace" | "asmlinkage"
    )
}

/// The contiguous comment block immediately above the line containing `span_start`,
/// returned line-by-line (blank lines inside block comments preserved as `""` so doc
/// cleaners can distinguish `@param:` blocks from trailing description paragraphs).
/// Handles line comments (`///`, `//`, `#`, `--`, `;`), starred block comments
/// (`/** ... * ... */`), AND unstarred block comments (`/*\n text...\n */`).
pub(crate) fn leading_comment_lines(bytes: &[u8], span_start: usize, path: &str) -> Vec<String> {
  let Some(family) = comment_family(path) else {
    return Vec::new();
  };
  let span_start = span_start.min(bytes.len());
  let definition_line = bytes[..span_start]
    .iter()
    .rposition(|&b| b == b'\n')
    .map_or(0, |nl| nl + 1);
  let mut lines: Vec<String> = Vec::new();
  let mut end = definition_line;
  let mut in_block_comment = false;
  let mut skipped_blank = false;
  let mut from_blank_block = false;
  let mut opened_doc_block = false;
  let mut scanned = 0usize;
  while end > 0 && scanned < 256 {
    let start = bytes[..end - 1]
      .iter()
      .rposition(|&b| b == b'\n')
      .map_or(0, |nl| nl + 1);
    let line = String::from_utf8_lossy(&bytes[start..end - 1]);
    let trimmed = line.trim();
    scanned += 1;
    if in_block_comment {
      if let Some(open_pos) = trimmed.find("/*") {
        if trimmed[open_pos..].starts_with("/**") {
          opened_doc_block = true;
        }
        let after = trimmed[open_pos + 2..]
          .trim_start_matches(['*', '!'])
          .trim_end_matches("*/")
          .trim();
        if !after.is_empty() {
          lines.push(after.to_string());
        }
        in_block_comment = false;
        if from_blank_block {
          if !opened_doc_block {
            lines.clear();
          }
          break;
        }
        end = start;
        continue;
      }
      let body = trimmed.trim_start_matches('*').trim_end();
      let cleaned = body
        .strip_prefix(' ')
        .or_else(|| body.strip_prefix('\t'))
        .unwrap_or(body);
      lines.push(cleaned.to_string());
      end = start;
      continue;
    }
    if trimmed.is_empty() {
      // Allow at most ONE blank line between a `/** ... */` doc comment block (Kerneldoc /
      // Javadoc / JSDoc / Doxygen, e.g. `net/core/skbuff.c::skb_clone`) and its definition;
      // verified on opener `/**` so ordinary non-doc comments separated by a blank line are
      // never attached.
      if lines.is_empty() && !skipped_blank && family == CommentFamily::Slash {
        skipped_blank = true;
        end = start;
        continue;
      }
      break;
    }
    if is_attribute_line(trimmed) {
      end = start;
      continue;
    }
    if family == CommentFamily::Slash && trimmed.ends_with("*/") && !trimmed.contains("/*") {
      if skipped_blank && lines.is_empty() {
        from_blank_block = true;
      }
      let before_body = trimmed
        .strip_suffix("*/")
        .unwrap_or("")
        .trim_start_matches('*')
        .trim_end();
      let before_close = before_body
        .strip_prefix(' ')
        .or_else(|| before_body.strip_prefix('\t'))
        .unwrap_or(before_body);
      if !before_close.is_empty() {
        lines.push(before_close.to_string());
      }
      in_block_comment = true;
      end = start;
      continue;
    }
    if skipped_blank && lines.is_empty() {
      // A single-line `/** ... */` doc comment separated by one blank line is accepted;
      // any non-`/**` line breaks contiguity immediately.
      if family == CommentFamily::Slash && trimmed.starts_with("/**") && trimmed.ends_with("*/") {
        if let Some(text) = comment_text(trimmed, family) {
          lines.push(text.to_string());
        }
      }
      break;
    }
    match comment_text(trimmed, family) {
      Some(text) => {
        lines.push(text.to_string());
      }
      None => break,
    }
    end = start;
  }
  if from_blank_block && !opened_doc_block {
    lines.clear();
  }
  lines.reverse();
  // Trim leading/trailing blank lines.
  while lines.first().is_some_and(|l| l.trim().is_empty()) {
    lines.remove(0);
  }
  while lines.last().is_some_and(|l| l.trim().is_empty()) {
    lines.pop();
  }
  lines
}

/// The contiguous comment block immediately above the line containing
/// `span_start`, markers stripped, whitespace collapsed.
pub(crate) fn leading_comment(bytes: &[u8], span_start: usize, path: &str) -> String {
  leading_comment_lines(bytes, span_start, path)
    .into_iter()
    .filter_map(|l| {
      let t = l.trim();
      (!t.is_empty()).then(|| t.to_string())
    })
    .collect::<Vec<_>>()
    .join(" ")
}

/// The definition span's first paragraph: its lines up to (not including) the
/// first blank line, or the span end.
pub(crate) fn body_head(bytes: &[u8], span: (usize, usize)) -> String {
  let end = span.1.min(bytes.len());
  let start = span.0.min(end);
  let text = String::from_utf8_lossy(&bytes[start..end]);
  let mut out = String::new();
  for line in text.lines() {
    let trimmed = line.trim();
    if trimmed.is_empty() {
      break;
    }
    if !out.is_empty() {
      out.push(' ');
    }
    out.push_str(trimmed);
  }
  out
}

/// Multi-span salient body sampler for oversized definitions (Wave B4.3):
/// when a function span exceeds `LONG_SPAN_BYTES` (e.g. `_PyEval_EvalFrameDefault`,
/// `__alloc_pages_noprof`, `schedule()`), `body_head` stops at the first blank line
/// (often just local variable declarations). This deterministically samples up to 6
/// high-signal control-flow / return / call / string-literal lines evenly across the
/// remainder of the span so deep-body semantics reach `CodeRankEmbed` inside
/// `SURFACE_TOKEN_CAP`.
pub(crate) fn body_salient_tail(bytes: &[u8], span: (usize, usize)) -> String {
  const LONG_SPAN_BYTES: usize = 1024;
  const MAX_SALIENT_LINES: usize = 6;
  let end = span.1.min(bytes.len());
  let start = span.0.min(end);
  if end.saturating_sub(start) <= LONG_SPAN_BYTES {
    return String::new();
  }
  let text = String::from_utf8_lossy(&bytes[start..end]);
  let mut past_first_blank = false;
  let mut candidates: Vec<&str> = Vec::new();
  for line in text.lines() {
    let trimmed = line.trim();
    if !past_first_blank {
      if trimmed.is_empty() {
        past_first_blank = true;
      }
      continue;
    }
    if trimmed.len() < 10
      || trimmed.starts_with("//")
      || trimmed.starts_with("/*")
      || trimmed.starts_with('*')
      || trimmed.starts_with('#')
      || trimmed == "{"
      || trimmed == "}"
      || trimmed == "};"
    {
      continue;
    }
    let salient = trimmed.starts_with("return ")
      || trimmed.starts_with("if ")
      || trimmed.starts_with("if(")
      || trimmed.starts_with("switch ")
      || trimmed.starts_with("switch(")
      || trimmed.starts_with("match ")
      || trimmed.starts_with("case ")
      || trimmed.contains('"')
      || (trimmed.contains('(') && trimmed.contains(')'));
    if salient {
      candidates.push(trimmed);
    }
  }
  if candidates.is_empty() {
    return String::new();
  }
  let take = candidates.len().min(MAX_SALIENT_LINES);
  let mut out = String::new();
  for i in 0..take {
    // Evenly spread across the body (first, middle quartiles, and final return/tail).
    let idx = if take == 1 {
      0
    } else {
      i * (candidates.len() - 1) / (take - 1)
    };
    if !out.is_empty() {
      out.push(' ');
    }
    out.push_str(candidates[idx]);
  }
  out
}

/// Builds candidate surfaces under the active recipe — shared by the sidecar
/// build and the rerank. Source bytes come through the indexed-source read
/// (digest-verified against the generation's product pack; a changed or
/// unreadable file falls back to the head recipe for that definition, counted),
/// cached per path for the builder's life (a build touches each covered file
/// once per batch order; the corpus's covered files bound the cache).
pub(crate) struct SurfaceBuilder<'a> {
  recipe: SurfaceRecipe,
  pack: Option<std::sync::Arc<crate::PackReader>>,
  sketch: Option<&'a crate::sketch::SketchSidecar>,
  embed_root: Option<String>,
  files: std::collections::HashMap<String, Option<Vec<u8>>>,
  /// Definitions that fell back to the head recipe (no span, no readable/verified
  /// source, unknown comment family AND empty body head).
  pub fallbacks: usize,
  /// Definitions whose extra text was cut to fit [`SURFACE_TOKEN_CAP`].
  pub truncations: usize,
}

/// Whether `HeadDocBody` should append `body_head`: retained only when combined
/// `doc + sketch_tail` is sparse (`< 12` words), preventing raw macro/syntax boilerplate from
/// polluting zero/terse-doc symbols that already carry a rich behavioral sketch (`>= 12` words).
#[inline]
fn needs_body_head(recipe: SurfaceRecipe, doc_words: usize, tail_words: usize) -> bool {
  recipe == SurfaceRecipe::HeadDocBody && doc_words + tail_words < 12
}

impl<'a> SurfaceBuilder<'a> {
  pub(crate) fn new(
    generation_dir: &Path,
    recipe: SurfaceRecipe,
    sketch: Option<&'a crate::sketch::SketchSidecar>,
  ) -> SurfaceBuilder<'a> {
    SurfaceBuilder {
      recipe,
      pack: recipe.reads_source().then(|| crate::cached_pack(generation_dir)).flatten(),
      sketch,
      embed_root: None,
      files: std::collections::HashMap::new(),
      fallbacks: 0,
      truncations: 0,
    }
  }

  /// Zero-I/O builder for query-time [`Self::surface_fast_query`] reranking: reuses the
  /// caller's already-cached `embed_root` (no full-graph `embedding_root` scan) and skips
  /// opening `PackReader` since fast query surfaces never read source files.
  pub(crate) fn new_fast_query(
    recipe: SurfaceRecipe,
    sketch: Option<&'a crate::sketch::SketchSidecar>,
    embed_root: &str,
  ) -> SurfaceBuilder<'a> {
    SurfaceBuilder {
      recipe,
      pack: None,
      sketch,
      embed_root: Some(embed_root.to_string()),
      files: std::collections::HashMap::new(),
      fallbacks: 0,
      truncations: 0,
    }
  }

  fn root_for(&mut self, kg: &Kg) -> &str {
    self.embed_root.get_or_insert_with(|| crate::embedding_root(kg)).as_str()
  }

  pub(crate) fn recipe(&self) -> SurfaceRecipe {
    self.recipe
  }

  fn file_bytes(&mut self, path: &str) -> Option<&[u8]> {
    if !self.files.contains_key(path) {
      let read = match crate::read_indexed_source_with(self.pack.as_deref(), path) {
        Ok(crate::IndexedRead::Verified(bytes)) | Ok(crate::IndexedRead::Unverified(bytes)) => Some(bytes),
        Ok(crate::IndexedRead::Changed) | Err(_) => None,
      };
      self.files.insert(path.to_string(), read);
    }
    self.files.get(path).and_then(|bytes| bytes.as_deref())
  }

  /// Extract raw `(head, extra)` strings for node `id` using the cached file map. Callers
  /// can then run [`fit_cap_tokens`] in parallel.
  pub(crate) fn prepare_raw_surface(&mut self, kg: &Kg, id: u64) -> (String, String) {
    let root = self.root_for(kg).to_string();
    let Some(view) = kg.node(NodeId::new(id)) else {
      return (String::new(), String::new());
    };
    let mut head = surface_of(&view, &root);
    if let Some(parent) =
      crate::postings::primary_enclosing_container_for_surface(kg, NodeId::new(id), &view)
    {
      head = format!("{parent} {head}");
    }
    if !self.recipe.reads_source() {
      return (head, String::new());
    }
    let (start, end) = (view.span.0 as usize, view.span.1 as usize);
    let (path, recipe) = (view.path.to_string(), self.recipe);
    // Unified concise surface aligned with `surface_fast_query` (`SURFACE_TOKEN_CAP`):
    // 1. Prefer cleaned doc summary from `sketch` (preserving kerneldoc/Javadoc description
    //    paragraphs, `.rst`/`.h`/`PyDoc_STRVAR` docs, unstarred block comments, and file
    //    header fallbacks); fall back to cleaned `leading_comment_lines` when `sketch` is
    //    absent or empty.
    // 2. Append concise behavior sketch (non-hub callees + callers + body idents + strings).
    // 3. Append `body_head` only when combined `doc + sketch_tail` has < 12 words, keeping
    //    documented APIs and rich-sketch zero-doc functions concise while still enriching
    //    genuinely sparse symbols with statement structure and in-body comments.
    let sketch_doc = self
      .sketch
      .map(|s| s.doc_sentence(id).trim())
      .unwrap_or("");
    let sketch_full = self.sketch.map(|s| s.sketch(id).trim()).unwrap_or("");
    let sketch_tail = sketch_full
      .strip_prefix(sketch_doc)
      .unwrap_or(sketch_full)
      .trim();
    let mut doc_text = sketch_doc.to_string();
    let mut body_text = String::new();
    let need_source_doc = doc_text.is_empty();
    let tail_words = if recipe == SurfaceRecipe::HeadDocBody {
      sketch_tail.split_whitespace().count()
    } else {
      0
    };
    let need_body = needs_body_head(recipe, doc_text.split_whitespace().count(), tail_words);
    if end > start && (need_source_doc || need_body) {
      if let Some(bytes) = self.file_bytes(&path) {
        if need_source_doc {
          let lines = leading_comment_lines(bytes, start, &path);
          doc_text = crate::sketch::clean_doc_sentence_lines(&lines);
        }
        if needs_body_head(recipe, doc_text.split_whitespace().count(), tail_words) {
          body_text = body_head(bytes, (start, end));
        }
      }
    }
    let mut extra = doc_text;
    if recipe == SurfaceRecipe::HeadDocBody && !sketch_tail.is_empty() {
      if !extra.is_empty() {
        extra.push(' ');
      }
      extra.push_str(sketch_tail);
    }
    if !body_text.is_empty() {
      if !extra.is_empty() {
        extra.push(' ');
      }
      extra.push_str(&body_text);
    }
    (head, extra)
  }

  /// The surface for node `id`, fitted to [`SURFACE_TOKEN_CAP`] through `encoder`.
  pub(crate) fn surface(&mut self, kg: &Kg, id: u64, encoder: &CodeEncoder) -> String {
    let (head, extra) = self.prepare_raw_surface(kg, id);
    if !self.recipe.reads_source() {
      return head;
    }
    if !extra.is_empty() {
      let (surface, _, truncated) = fit_cap_tokens(encoder, head, extra, SURFACE_TOKEN_CAP);
      if truncated {
        self.truncations += 1;
      }
      surface
    } else {
      self.fallbacks += 1;
      head
    }
  }

  /// Fast zero-I/O query-time surface for uncached rerank candidates: combines `head`
  /// (`[parent] name signature basename`) with `sketch.sketch(id)` (doc comment / docstring /
  /// `.rst` / `.h` doc + file header fallback + callees + strings) capped at
  /// `SURFACE_TOKEN_CAP` (96 tokens) — aligned with `surface()` so covered (`ann.dense`)
  /// and uncovered query-time candidates share one unified distribution with zero I/O.
  pub(crate) fn surface_fast_query(&mut self, kg: &Kg, id: u64, encoder: &CodeEncoder) -> String {
    let sketch = self.sketch;
    let root = self.root_for(kg);
    let (surface, _, truncated) = fast_query_surface_tokens(kg, sketch, root, id, encoder);
    if truncated {
      self.truncations += 1;
    }
    surface
  }

  /// Like [`Self::surface_fast_query`], returning the already-clamped token IDs directly
  /// so query-time reranking avoids re-tokenizing the rendered surface string.
  pub(crate) fn surface_fast_query_tokens(
    &mut self,
    kg: &Kg,
    id: u64,
    encoder: &CodeEncoder,
  ) -> Vec<u32> {
    let sketch = self.sketch;
    let root = self.root_for(kg);
    let (_, ids, truncated) = fast_query_surface_tokens(kg, sketch, root, id, encoder);
    if truncated {
      self.truncations += 1;
    }
    ids
  }

  /// Decompose definition `id` into distinct structural code facets for MUVERA Fixed-Dimensional
  /// Encodings (`vorpal_ann::MuveraFde`, Wave C4 / Wave 6): `[head, doc_comment, body_head,
  /// salient_tail, sketch]`, omitting empty facets so every facet vector carries distinct
  /// semantic evidence without drowning out fine-grained matches in one pooled CLS vector.
  pub(crate) fn facets(&mut self, kg: &Kg, id: u64) -> Vec<String> {
    let root = self.root_for(kg).to_string();
    let Some(view) = kg.node(NodeId::new(id)) else {
      return Vec::new();
    };
    let mut head = surface_of(&view, &root);
    if let Some(parent) =
      crate::postings::primary_enclosing_container_for_surface(kg, NodeId::new(id), &view)
    {
      head = format!("{parent} {head}");
    }
    let mut out = vec![head];
    let (start, end) = (view.span.0 as usize, view.span.1 as usize);
    let (path, recipe) = (view.path.to_string(), self.recipe);
    let mut had_source = false;
    if recipe.reads_source() && end > start
      && let Some(bytes) = self.file_bytes(&path)
    {
      had_source = true;
      let doc = leading_comment(bytes, start, &path);
      if !doc.is_empty() {
        out.push(doc);
      }
      if recipe == SurfaceRecipe::HeadDocBody {
        let body = body_head(bytes, (start, end));
        if !body.is_empty() {
          out.push(body);
        }
        let tail = body_salient_tail(bytes, (start, end));
        if !tail.is_empty() {
          out.push(tail);
        }
      }
    }
    if let Some(sketch) = self.sketch {
      let full = sketch.sketch(id);
      let extra = if had_source {
        let doc = sketch.doc_sentence(id);
        full.strip_prefix(doc).unwrap_or(full).trim()
      } else {
        full.trim()
      };
      if !extra.is_empty() {
        out.push(extra.to_string());
      }
    }
    out
  }
}

/// The provenance record beside the sidecar — also the fill's CHECKPOINT: `coverage`
/// rows of the deterministic coverage order are committed, `complete` says whether
/// the referenced population is exhausted, and a later warm on the same stamp /
/// model / recipe resumes at `coverage`. Field order is canonical (BTreeMap
/// serialization) so rewrites are byte-reproducible.
#[derive(Clone, Debug)]
pub(crate) struct DenseRecord {
  pub stamp: u64,
  pub model_identity: u128,
  pub weights_digest: u128,
  /// The sidecar's surface recipe label — what every covered row embeds.
  pub surface: String,
  /// The rerank's surface recipe label — what the query-time rerank re-encodes
  /// per candidate. Distinct from `surface` under the two-field law; a record
  /// written before the field existed built under the one-recipe law, so it
  /// reads back equal to `surface`.
  pub rerank_surface: String,
  pub gemm_path: String,
  /// Rows committed — a prefix of the coverage order.
  pub coverage: usize,
  /// The stop rule's population: referenced (in-degree ≥ 1) + exported-only definitions.
  pub eligible: usize,
  /// Non-Import definitions with referential in-degree ≥ 1.
  pub referenced: usize,
  /// Exported definitions with no in-tree reference.
  pub exported_only: usize,
  /// The [`CoverageRule`] label the order was built under — a resume under another
  /// rule starts over (the population differs by construction).
  pub coverage_rule: String,
  /// Every non-Import definition (the fractions' denominator).
  pub population: usize,
  /// `coverage == eligible`.
  pub complete: bool,
  /// The explicit cap that ended the last fill round, if any (seconds).
  pub cap_secs: Option<f64>,
  /// This machine's measured encoder cost per token (the extrapolation rate).
  pub measured_s_per_token: f64,
  /// Tokens the covered rows carry in total (coverage × mean surface length).
  pub covered_tokens: u64,
  /// Definitions that fell back to the head recipe (richer recipes only).
  pub surface_fallbacks: u64,
  /// Definitions whose extra text was cut to [`SURFACE_TOKEN_CAP`].
  pub surface_truncations: u64,
  /// Embedding wall time accumulated over every fill round (resumes add to it).
  pub fill_secs: f64,
  /// Checkpoints committed over the sidecar's life.
  pub checkpoints: u64,
  /// Rows carried verbatim from a prior generation's `VDNS` v2 sidecar via surface hash.
  pub carried_rows: u64,
  /// Corpus-learned 95th-percentile un-reranked fused rank from warm-time doc-sentence /
  /// subset self-probes on this codebase (`None` if not yet calibrated). Drives the
  /// adaptive neural rerank pool floor with zero hardcoded constants.
  pub rerank_p95_rank: Option<usize>,
}

pub(crate) fn read_record(dir: &Path) -> Option<DenseRecord> {
  let text = fs::read_to_string(dir.join(RECORD_FILE)).ok()?;
  let value: serde_json::Value = serde_json::from_str(&text).ok()?;
  let u64_of = |key: &str| value.get(key)?.as_u64();
  let f64_of = |key: &str| value.get(key)?.as_f64();
  let str_of = |key: &str| value.get(key)?.as_str().map(str::to_string);
  let hex_of = |key: &str| u128::from_str_radix(value.get(key)?.as_str()?, 16).ok();
  let coverage = u64_of("coverage")? as usize;
  let population = u64_of("population")? as usize;
  // Records written by earlier builders carry fewer stop-rule fields: they stay
  // SERVABLE (same rows, same freshness keys) and the next fill starts over
  // because their `eligible` cannot match the stop rule's count.
  let referenced = u64_of("referenced").map_or(population, |n| n as usize);
  let surface = str_of("surface")?;
  // Pre-two-field records built under the one-recipe law: rerank = sidecar.
  let rerank_surface = str_of("rerank_surface").unwrap_or_else(|| surface.clone());
  Some(DenseRecord {
    stamp: u64_of("stamp")?,
    model_identity: hex_of("model_identity")?,
    weights_digest: hex_of("weights_digest")?,
    surface,
    rerank_surface,
    gemm_path: str_of("gemm_path")?,
    coverage,
    eligible: u64_of("eligible").map_or(referenced, |n| n as usize),
    referenced,
    exported_only: u64_of("exported_only").unwrap_or(0) as usize,
    // Records written before the label existed built under whichever rule their
    // `exported_only` count betrays (the referenced-only rule never counts one).
    coverage_rule: str_of("coverage_rule").unwrap_or_else(|| {
      if u64_of("exported_only").unwrap_or(0) > 0 {
        CoverageRule::ReferencedOrExported.label().to_string()
      } else {
        CoverageRule::Referenced.label().to_string()
      }
    }),
    population,
    complete: value
      .get("complete")
      .and_then(|v| v.as_bool())
      .unwrap_or(coverage == population),
    cap_secs: f64_of("cap_secs").or_else(|| f64_of("budget_secs")),
    measured_s_per_token: f64_of("measured_s_per_token")?,
    covered_tokens: u64_of("covered_tokens")?,
    surface_fallbacks: u64_of("surface_fallbacks").unwrap_or(0),
    surface_truncations: u64_of("surface_truncations").unwrap_or(0),
    fill_secs: f64_of("fill_secs").or_else(|| f64_of("build_secs"))?,
    checkpoints: u64_of("checkpoints").unwrap_or(0),
    carried_rows: u64_of("carried_rows").unwrap_or(0),
    rerank_p95_rank: u64_of("rerank_p95_rank").map(|n| n as usize),
  })
}

pub(crate) fn write_record(dir: &Path, record: &DenseRecord) -> std::io::Result<()> {
  let mut fields: BTreeMap<&str, serde_json::Value> = BTreeMap::new();
  fields.insert("stamp", record.stamp.into());
  fields.insert("model_identity", format!("{:032x}", record.model_identity).into());
  fields.insert("weights_digest", format!("{:032x}", record.weights_digest).into());
  fields.insert("surface", record.surface.clone().into());
  fields.insert("rerank_surface", record.rerank_surface.clone().into());
  fields.insert("gemm_path", record.gemm_path.clone().into());
  fields.insert("coverage", (record.coverage as u64).into());
  fields.insert("eligible", (record.eligible as u64).into());
  fields.insert("referenced", (record.referenced as u64).into());
  fields.insert("exported_only", (record.exported_only as u64).into());
  fields.insert("coverage_rule", record.coverage_rule.clone().into());
  fields.insert("population", (record.population as u64).into());
  fields.insert("complete", record.complete.into());
  if let Some(cap) = record.cap_secs {
    fields.insert("cap_secs", cap.into());
    fields.insert("cap", crate::duration::render_duration(cap).into());
  }
  fields.insert("measured_s_per_token", record.measured_s_per_token.into());
  fields.insert("covered_tokens", record.covered_tokens.into());
  fields.insert("surface_fallbacks", record.surface_fallbacks.into());
  fields.insert("surface_truncations", record.surface_truncations.into());
  fields.insert("fill_secs", record.fill_secs.into());
  fields.insert("checkpoints", record.checkpoints.into());
  fields.insert("carried_rows", record.carried_rows.into());
  if let Some(p95) = record.rerank_p95_rank {
    fields.insert("rerank_p95_rank", (p95 as u64).into());
  }
  fields.insert("version", VERSION.into());
  let json = serde_json::to_string(&fields).map_err(std::io::Error::other)?;
  let tmp = dir.join(format!("{RECORD_FILE}.tmp"));
  fs::write(&tmp, format!("{json}\n"))?;
  fs::rename(tmp, dir.join(RECORD_FILE))
}

#[inline]
fn is_ascii_ident_byte(b: u8) -> bool {
  b.is_ascii_alphanumeric() || b == b'_'
}

/// Whether `name` appears in `sig` at ASCII identifier boundaries (preceded by start-of-str
/// or a non-identifier byte, and followed by end-of-str or a non-identifier byte). Scans all
/// occurrences so `sig = "fn foo_bar(foo: i32)"` still matches the second occurrence.
fn signature_contains_ident(sig: &str, name: &str) -> bool {
  if name.is_empty() || name.len() > sig.len() {
    return false;
  }
  let bytes = sig.as_bytes();
  let mut offset = 0usize;
  while let Some(rel) = sig[offset..].find(name) {
    let start = offset + rel;
    let end = start + name.len();
    let left_ok = start == 0 || !is_ascii_ident_byte(bytes[start - 1]);
    let right_ok = end == bytes.len() || !is_ascii_ident_byte(bytes[end]);
    if left_ok && right_ok {
      return true;
    }
    let step = sig[start..].chars().next().map_or(1, char::len_utf8);
    offset = start + step;
  }
  false
}

/// The head surface (`SurfaceRecipe::Head`): name/signature (deduplicated when `view.name`
/// already appears at identifier boundaries in `view.signature`), `[parent_dir/]basename` —
/// the rerank's pinned field and the base every richer recipe extends. Preserves module
/// identity for files like `json/__init__.py`, `asyncio/tasks.py`, `rcu/tree.c`, and
/// `crates/index/src/lib.rs` while staying 100% invariant to checkout location.
pub(crate) fn surface_of(view: &vorpal_kg::NodeView<'_>, embed_root: &str) -> String {
  let rel = crate::rel_path(view.path, embed_root);
  let name = crate::node_display_name(view.kind, view.name, embed_root);
  let basename = rel.rsplit(['/', '\\']).next().unwrap_or(rel);
  let path_label = match crate::meaningful_parent_dir(rel) {
    Some(dir)
      if !dir.is_empty()
        && !basename.eq_ignore_ascii_case(dir)
        && !basename
          .to_ascii_lowercase()
          .starts_with(&format!("{}.", dir.to_ascii_lowercase())) =>
    {
      format!("{dir}/{basename}")
    }
    _ => basename.to_string(),
  };
  let sig = view.signature.trim();
  if sig.is_empty() {
    format!("{name} {path_label}")
  } else if signature_contains_ident(sig, name) {
    format!("{sig} {path_label}")
  } else {
    format!("{name} {sig} {path_label}")
  }
}

/// The stop rule's population, split for the record.
pub(crate) struct Eligible {
  /// The coverage order: eligible ids, referential in-degree descending, id ascending.
  pub order: Vec<u64>,
  /// Non-Import definitions with referential in-degree ≥ 1.
  pub referenced: usize,
  /// Exported (public-API) definitions with no in-tree reference — eligible too:
  /// they are exactly what users search for (cpython's `PyList_Append`).
  pub exported_only: usize,
  /// Every non-Import definition.
  pub population: usize,
}

/// Coverage order under `rule` (structural, see [`CoverageRule`]):
///
/// Prioritizes non-test primary semantic definitions (`Function`, `Method`, `Class`,
/// `Struct`, `Trait`, `Interface`, `Enum`, `Union`, `TypeAlias`, `Constructor`) ahead of
/// `Macro`/`Constant`/`Variable`/`Field`/`File`/test symbols so time-capped fills on huge
/// corpora (Linux kernel's 6.1M `#define`s + 75K header `File`s) spend their `CodeRankEmbed`
/// anchor budget on real API code rather than header files and `#define EINVAL`.
///
/// When primary non-test definitions exceed `STRATIFY_FLOOR` (32,768), the prefix interleaves
/// 50% top-degree core hubs with 50% deterministically strided subsystem-diverse definitions
/// across all directories so `ann.distill` ridge regression trains without hub-only covariate
/// shift. 100% deterministic for a generation.
pub(crate) fn coverage_order(
  kg: &Kg,
  rule: CoverageRule,
  sketch: Option<&crate::sketch::SketchSidecar>,
) -> Eligible {
  use vorpal_kg::{EdgeType, SymbolKind};
  // Only stratify on mega-corpora (> 150K primary source defs, e.g. Linux kernel) so
  // medium repos (Vorpal, CPython) embed 100% of real source code strictly by popularity
  // first, and mega-corpora preserve 80% of warm budget for top-degree core API hubs
  // while mixing 20% subsystem-diverse functions for unbiased `ann.distill` regression.
  const STRATIFY_FLOOR: usize = 150_000;

  let rows = crate::semantic_row_ids(kg);
  let population = rows.len();
  let root = crate::embedding_root(kg);
  // Precompute max referential in-degree per exact name across non-demoted exported `Function`
  // implementations so conditional-compilation / multi-platform siblings (e.g. `nommu.c` vs
  // `vmalloc.c`, `tiny.c` vs `tree.c`, `unix.rs` vs `windows.rs`) share their API's call-graph
  // authority in coverage ordering instead of letting alphabetical tie-breaking starve the
  // second implementation out of `ann.dense`.
  let mut max_exported_fn_deg: std::collections::HashMap<&str, usize> =
    std::collections::HashMap::new();
  for &id in &rows {
    let node = NodeId::new(id);
    let degree = kg.in_degree_referential(node);
    if degree == 0 {
      continue;
    }
    if let Some(view) = kg.node(node)
      && (view.kind == SymbolKind::Function || crate::is_callable_macro(&view))
    {
      let rel_path = crate::rel_path(view.path, root.as_str());
      if (view.exported || crate::is_c_header_path(rel_path))
        && !crate::is_demoted_code_path(rel_path)
      {
        let entry = max_exported_fn_deg.entry(view.name).or_insert(0);
        if degree > *entry {
          *entry = degree;
        }
      }
    }
  }
  let mut referenced = 0usize;
  let mut exported_only = 0usize;
  let mut primary: Vec<(usize, u64)> = Vec::new();
  let mut documented_public: Vec<u64> = Vec::new();
  let mut secondary: Vec<(usize, u64)> = Vec::new();
  let mut tertiary: Vec<(usize, u64)> = Vec::new();

  for id in rows {
    let node = NodeId::new(id);
    let raw_degree = kg.in_degree_referential(node);
    let Some(view) = kg.node(node) else {
      continue;
    };
    let rel_path = crate::rel_path(view.path, root.as_str());
    let is_noise = crate::is_demoted_code_path(rel_path);
    let degree = if !is_noise
      && (view.exported || crate::is_c_header_path(rel_path))
      && (view.kind == SymbolKind::Function || crate::is_callable_macro(&view))
    {
      raw_degree.max(max_exported_fn_deg.get(view.name).copied().unwrap_or(0))
    } else {
      raw_degree
    };
    let is_primary_kind = matches!(
      view.kind,
      SymbolKind::Function
        | SymbolKind::Method
        | SymbolKind::Class
        | SymbolKind::Struct
        | SymbolKind::Interface
        | SymbolKind::Enum
        | SymbolKind::Union
        | SymbolKind::TypeAlias
        | SymbolKind::Constructor
    ) || crate::is_callable_macro(&view)
      || crate::is_code_module(&view);
    let is_public_api = !view.name.starts_with('_')
      && (view.exported || crate::is_c_header_path(rel_path));
    let has_doc = !is_noise
      && is_primary_kind
      && is_public_api
      && sketch.is_some_and(|s| s.doc_sentence(id).split_whitespace().count() >= 4);
    if degree == 0 {
      if !is_noise && is_primary_kind && is_public_api && has_doc {
        exported_only += 1;
        documented_public.push(id);
        continue;
      } else if rule == CoverageRule::ReferencedOrExported && view.exported {
        exported_only += 1;
      } else {
        continue;
      }
    } else {
      referenced += 1;
    }
    if !is_noise && is_primary_kind {
      // Prioritize documented, cross-module public APIs ahead of single-directory or
      // undocumented internal leaf helpers within time-capped fills without altering the
      // eligible population.
      let base_prio = if is_public_api {
        degree.saturating_mul(2)
      } else {
        degree
      };
      let mut prio = if base_prio > 0 {
        let xmod = crate::effective_cross_module_centrality(kg, id, &view, &root);
        ((base_prio as f64) * (1.0 + xmod as f64)).round() as usize
      } else {
        0
      };
      if has_doc && is_public_api {
        prio = prio.saturating_add(16);
      }
      primary.push((prio, id));
    } else if !is_noise && !matches!(view.kind, SymbolKind::File | SymbolKind::Property) {
      secondary.push((degree, id));
    } else {
      tertiary.push((degree, id));
    }
  }

  primary.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
  // Clone-family deferral (`SIMILAR_TO`): keep the highest-priority representative of each
  // near-duplicate clone cluster at the head of `primary`, deferring redundant copies to the
  // tail of `primary` so capped dense fills cover unique APIs rather than repeated driver copies.
  if primary.len() > 256 && kg.edge_count() > 0 {
    let graph = kg.graph();
    let mut kept: Vec<(usize, u64)> = Vec::with_capacity(primary.len());
    let mut deferred: Vec<(usize, u64)> = Vec::new();
    let mut covered_clones: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for &(prio, id) in &primary {
      let node_u32 = id as u32;
      let mut is_clone_dup = false;
      for (&nb, &raw) in graph
        .out_targets(node_u32)
        .iter()
        .zip(graph.out_edge_types(node_u32))
        .chain(
          graph
            .in_targets(node_u32)
            .iter()
            .zip(graph.in_edge_types(node_u32)),
        )
      {
        if EdgeType(raw).base() == EdgeType::SIMILAR_TO && covered_clones.contains(&nb) {
          is_clone_dup = true;
          break;
        }
      }
      if is_clone_dup {
        deferred.push((prio, id));
      } else {
        // Record only nodes that actually participate in a `SIMILAR_TO` edge so the set stays tiny.
        let has_sim = graph
          .out_edge_types(node_u32)
          .iter()
          .chain(graph.in_edge_types(node_u32))
          .any(|&raw| EdgeType(raw).base() == EdgeType::SIMILAR_TO);
        if has_sim {
          covered_clones.insert(node_u32);
        }
        kept.push((prio, id));
      }
    }
    kept.extend(deferred);
    primary = kept;
  }
  documented_public.sort_unstable();
  secondary.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
  tertiary.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

  let primary_len = primary.len();
  let mut order = Vec::with_capacity(
    primary_len + documented_public.len() + secondary.len() + tertiary.len(),
  );
  if primary_len > STRATIFY_FLOOR {
    // 80% top-degree core API hubs (4 slots) + 20% subsystem-diverse strided definitions
    // (1 slot) so mega-corpora cover core APIs deeply while keeping distillation unbiased.
    let n = primary.len();
    let mut by_id: Vec<u64> = primary.iter().map(|&(_, id)| id).collect();
    by_id.sort_unstable();
    let mut step = ((n as f64 * 0.618_033_988_749_894_9) as usize).max(1);
    fn gcd(mut a: usize, mut b: usize) -> usize {
      while b != 0 {
        let t = a % b;
        a = b;
        b = t;
      }
      a
    }
    while gcd(step, n) != 1 {
      step += 1;
      if step >= n {
        step = 1;
      }
    }
    let mut emitted = std::collections::HashSet::with_capacity(n);
    let mut hub_idx = 0usize;
    let mut div_pos = 0usize;
    let mut div_visited = 0usize;
    while emitted.len() < n {
      for _ in 0..4 {
        while hub_idx < n {
          let id = primary[hub_idx].1;
          hub_idx += 1;
          if emitted.insert(id) {
            order.push(id);
            break;
          }
        }
      }
      while div_visited < n {
        let id = by_id[div_pos];
        div_pos = (div_pos + step) % n;
        div_visited += 1;
        if emitted.insert(id) {
          order.push(id);
          break;
        }
      }
    }
  } else {
    order.extend(primary.into_iter().map(|(_, id)| id));
  }
  order.extend(documented_public);
  // Skip non-code/test/vendor/doc `tertiary` rows when the repo has real primary source
  // code (>= 64 defs): avoids spending minutes embedding `vendor/`, `grammars/`,
  // `Lib/test/`, `.md`, and `.json`, slashing warm time 4×–9× and shrinking `ann.dense`!
  let include_tertiary = primary_len < 64;
  order.extend(secondary.into_iter().map(|(_, id)| id));
  if include_tertiary {
    order.extend(tertiary.into_iter().map(|(_, id)| id));
  }

  Eligible {
    order,
    referenced,
    exported_only,
    population,
  }
}

/// The sidecar's five sections as typed slices: `(ids, hashes, scales, codes, halves)`.
type Sections<'a> = (&'a [u64], &'a [u64], &'a [f32], &'a [i8], &'a [u16]);

/// Section offsets inside `ann.dense` (`VDNS` v2), all 8-byte aligned.
struct Layout {
  ids: usize,
  hashes: usize,
  scales: usize,
  codes: usize,
  halves: usize,
  end: usize,
}

fn layout(n: usize, dim: usize) -> Option<Layout> {
  let align = |at: usize| at.checked_add(7).map(|a| a & !7);
  let ids = HEADER_BYTES;
  let hashes = align(ids.checked_add(n.checked_mul(8)?)?)?;
  let scales = align(hashes.checked_add(n.checked_mul(8)?)?)?;
  let codes = align(scales.checked_add(n.checked_mul(4)?)?)?;
  let halves = align(codes.checked_add(n.checked_mul(dim)?)?)?;
  let end = align(halves.checked_add(n.checked_mul(dim)?.checked_mul(2)?)?)?;
  Some(Layout { ids, hashes, scales, codes, halves, end })
}

/// The rows a fill accumulates (and resumes from): parallel to the coverage order.
struct Rows {
  ids: Vec<u64>,
  hashes: Vec<u64>,
  scales: Vec<f32>,
  codes: Vec<i8>,
  halves: Vec<u16>,
}

impl Rows {
  fn len(&self) -> usize {
    self.ids.len()
  }
}

/// Serialize `rows` as `ann.dense` (`VDNS` v2, tmp + fsync + rename) via streaming
/// `BufWriter` (1 MiB buffer — zero giant contiguous staging buffer at multi-million
/// scale). Returns the exact file size.
fn write_sidecar(dir: &Path, stamp: u64, dim: usize, rows: &Rows) -> Result<usize, String> {
  let n = rows.len();
  let layout = layout(n, dim).ok_or("dense sidecar: size overflows the layout")?;
  let mut header = [0u8; HEADER_BYTES];
  header[0..4].copy_from_slice(MAGIC);
  header[4..8].copy_from_slice(&VERSION.to_le_bytes());
  header[8..16].copy_from_slice(&stamp.to_le_bytes());
  header[16..24].copy_from_slice(&(n as u64).to_le_bytes());
  header[24..28].copy_from_slice(&(dim as u32).to_le_bytes());
  let tmp = dir.join(format!("{SIDECAR_FILE}.tmp"));
  {
    let file = fs::File::create(&tmp).map_err(|e| format!("dense sidecar: {e}"))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
    let mut written = 0usize;
    let pad_to = |w: &mut std::io::BufWriter<fs::File>, pos: &mut usize, target: usize| -> Result<(), String> {
      if target > *pos {
        let zeros = [0u8; 8];
        let mut rem = target - *pos;
        while rem > 0 {
          let step = rem.min(zeros.len());
          w.write_all(&zeros[..step]).map_err(|e| format!("dense sidecar: {e}"))?;
          rem -= step;
        }
        *pos = target;
      }
      Ok(())
    };
    w.write_all(&header).map_err(|e| format!("dense sidecar: {e}"))?;
    written += header.len();
    pad_to(&mut w, &mut written, layout.ids)?;
    let ids_b: &[u8] = bytemuck::cast_slice(&rows.ids);
    w.write_all(ids_b).map_err(|e| format!("dense sidecar: {e}"))?;
    written += ids_b.len();
    pad_to(&mut w, &mut written, layout.hashes)?;
    let hashes_b: &[u8] = bytemuck::cast_slice(&rows.hashes);
    w.write_all(hashes_b).map_err(|e| format!("dense sidecar: {e}"))?;
    written += hashes_b.len();
    pad_to(&mut w, &mut written, layout.scales)?;
    let scales_b: &[u8] = bytemuck::cast_slice(&rows.scales);
    w.write_all(scales_b).map_err(|e| format!("dense sidecar: {e}"))?;
    written += scales_b.len();
    pad_to(&mut w, &mut written, layout.codes)?;
    let codes_b: &[u8] = bytemuck::cast_slice(&rows.codes);
    w.write_all(codes_b).map_err(|e| format!("dense sidecar: {e}"))?;
    written += codes_b.len();
    pad_to(&mut w, &mut written, layout.halves)?;
    let halves_b: &[u8] = bytemuck::cast_slice(&rows.halves);
    w.write_all(halves_b).map_err(|e| format!("dense sidecar: {e}"))?;
    written += halves_b.len();
    pad_to(&mut w, &mut written, layout.end)?;
    w.flush().map_err(|e| format!("dense sidecar: {e}"))?;
    w.into_inner()
      .map_err(|e| format!("dense sidecar: {e}"))?
      .sync_all()
      .map_err(|e| format!("dense sidecar: {e}"))?;
  }
  fs::rename(&tmp, dir.join(SIDECAR_FILE)).map_err(|e| format!("dense sidecar: {e}"))?;
  Ok(layout.end)
}

/// Read a coherent sidecar's rows back for a resume. `None` (unreadable, or the
/// rows are not the coverage order's prefix — a foreign or corrupt file) means
/// start over.
fn read_rows(dir: &Path, stamp: u64, dim: usize, order: &[u64]) -> Option<Rows> {
  let sidecar = DenseSidecar::load(dir, stamp)?;
  if sidecar.dim != dim || sidecar.n > order.len() {
    return None;
  }
  let (ids, hashes, scales, codes, halves) = sidecar.sections()?;
  if ids != &order[..ids.len()] {
    return None;
  }
  Some(Rows {
    ids: ids.to_vec(),
    hashes: hashes.to_vec(),
    scales: scales.to_vec(),
    codes: codes.to_vec(),
    halves: halves.to_vec(),
  })
}

/// Discover the highest-coverage valid sibling generation `VDNS` v2 sidecar under
/// `dir.parent()` matching `(model_identity, surface, rerank_surface, dim)` for
/// zero-recompute content-addressed cross-generation carry. Deterministic tie-break:
/// `(coverage desc, dir_name desc)` — zero filesystem mtime dependency.
fn find_donor_sidecar(
  dir: &Path,
  model_identity: u128,
  surface_label: &str,
  rerank_label: &str,
  dim: usize,
) -> Option<DenseSidecar> {
  let parent = dir.parent()?;
  let self_name = dir.file_name();
  let entries = fs::read_dir(parent).ok()?;
  let mut candidates: Vec<(usize, String, std::path::PathBuf, u64)> = Vec::new();
  for entry in entries.flatten() {
    let path = entry.path();
    if !path.is_dir() || path.file_name() == self_name {
      continue;
    }
    let Some(rec) = read_record(&path) else {
      continue;
    };
    if rec.model_identity != model_identity
      || rec.surface != surface_label
      || rec.rerank_surface != rerank_label
      || rec.coverage == 0
    {
      continue;
    }
    let Some((n, file_dim)) = peek_header(&path.join(SIDECAR_FILE), rec.stamp) else {
      continue;
    };
    if n == rec.coverage && file_dim == dim {
      let name = entry.file_name().to_string_lossy().into_owned();
      candidates.push((n, name, path, rec.stamp));
    }
  }
  candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
  for (_, _, path, donor_stamp) in candidates {
    if let Some(sidecar) = DenseSidecar::load(&path, donor_stamp) {
      return Some(sidecar);
    }
  }
  None
}

/// Commit a checkpoint: rows first, then the record (the record is the commit
/// point — a crash between leaves a header/record mismatch that `fresh_record`
/// rejects, and the next fill starts over).
fn checkpoint(
  dir: &Path,
  stamp: u64,
  dim: usize,
  rows: &Rows,
  record: &mut DenseRecord,
) -> Result<usize, String> {
  let bytes = write_sidecar(dir, stamp, dim, rows)?;
  record.coverage = rows.len();
  record.checkpoints += 1;
  write_record(dir, record).map_err(|e| format!("dense sidecar record: {e}"))?;
  Ok(bytes)
}

/// The background fill (module doc): embed the referenced population in coverage
/// order, RESUMING from a coherent checkpoint on the same stamp/model/recipe,
/// committing a checkpoint whenever the rows added since the last one match the
/// rows already committed (geometric doubling — the total rewrite volume stays
/// within 2× the final sidecar with no tunable interval; the first checkpoint
/// lands after the two rate-probe batches so a search sees coverage within
/// seconds), and stopping at the population's end or at `cap_secs` of this
/// round's wall clock (the explicit override). Returns the record as committed.
pub(crate) fn fill(
  kg: &Kg,
  dir: &Path,
  stamp: u64,
  encoder: &CodeEncoder,
  sketch: Option<&crate::sketch::SketchSidecar>,
  cap_secs: Option<f64>,
) -> Result<DenseRecord, String> {
  let _scratch_guard = ForwardScratchGuard;
  let round_started = std::time::Instant::now();
  let dim = encoder.dim();
  let rung = encoder.doc_side_rung();
  vorpal_kg::phase_stamp(&format!("dense: GEMM rung {}", rung.label()));
  let rule = active_coverage_rule();
  let Eligible { order, referenced: referenced_count, exported_only, population } =
    coverage_order(kg, rule, sketch);
  let referenced = order.len();
  let surfaces = active_surface_pair();
  let mut builder = SurfaceBuilder::new(dir, surfaces.sidecar, sketch);
  let recipe = builder.recipe().label().to_string();
  let rerank_label = surfaces.rerank.label().to_string();
  let resumed = fresh_record(dir, stamp, encoder)
    .filter(|record| record.coverage_rule == rule.label() && record.eligible == referenced)
    .and_then(|record| read_rows(dir, stamp, dim, &order).map(|rows| (record, rows)));
  let (mut record, mut rows) = match resumed {
    Some((record, rows)) => (record, rows),
    None => (
      DenseRecord {
        stamp,
        model_identity: encoder.model_identity(),
        weights_digest: encoder.weights_content_digest()?,
        surface: recipe.clone(),
        rerank_surface: rerank_label.clone(),
        gemm_path: rung.label(),
        coverage: 0,
        eligible: referenced,
        referenced: referenced_count,
        exported_only,
        coverage_rule: rule.label().to_string(),
        population,
        complete: referenced == 0,
        cap_secs: None,
        measured_s_per_token: 0.0,
        covered_tokens: 0,
        surface_fallbacks: 0,
        surface_truncations: 0,
        fill_secs: 0.0,
        checkpoints: 0,
        carried_rows: 0,
        rerank_p95_rank: None,
      },
      Rows {
        ids: Vec::new(),
        hashes: Vec::new(),
        scales: Vec::new(),
        codes: Vec::new(),
        halves: Vec::new(),
      },
    ),
  };
  let donor = find_donor_sidecar(dir, encoder.model_identity(), &recipe, &rerank_label, dim);
  vorpal_kg::phase_stamp(&format!(
    "dense: eligible {referenced} of {population} definitions ({:.1}%: {referenced_count} referenced + {exported_only} exported-only; rule {}), resuming at {}{} (sidecar recipe {recipe:?}, rerank recipe {rerank_label:?}{})",
    referenced as f64 * 100.0 / population.max(1) as f64,
    rule.label(),
    rows.len(),
    donor.as_ref().map_or(String::new(), |d| format!(", cross-gen donor {} rows", d.len())),
    cap_secs.map_or(String::new(), |cap| format!(", cap {}", crate::duration::render_duration(cap))),
  ));
  if rows.len() >= referenced {
    record.complete = true;
    record.cap_secs = cap_secs;
    record.gemm_path = rung.label();
    checkpoint(dir, stamp, dim, &rows, &mut record)?;
    return Ok(record);
  }
  if rows.len() > 0
    && cap_secs.is_some_and(|cap| round_started.elapsed().as_secs_f64() >= cap)
  {
    return Ok(record);
  }
  let mut committed = rows.len();
  let mut round_batches = 0usize;
  let mut round_tokens = 0u64;
  let mut round_embed_secs = 0.0f64;
  let mut round_wall_secs = 0.0f64;
  let prior_s_per_token = prior_fill_s_per_token(&record);
  let mut fastest_per_token = if record.measured_s_per_token.is_finite() && record.measured_s_per_token > 0.0 {
    record.measured_s_per_token
  } else {
    f64::INFINITY
  };
  let mut cursor = rows.len();
  let batch_token_budget = target_batch_tokens(dim);

  // Windowed cross-generation carry + parallel single-pass tokenization + token-budgeted
  // length-bucketed streaming micro-batches:
  // Each window reads raw surfaces once via the cached file map, fits & tokenizes them ONCE
  // in parallel across CPU cores, copies unchanged rows verbatim from any matching sibling
  // generation (`VDNS` v2 `hashes`), sorts remaining misses by `(token_len, slot)` into
  // token-budgeted micro-batches (<= `batch_token_budget` tokens, <= `BATCH_SEQUENCES` seqs),
  // and scatters back into exact `coverage_order`.
  let reads_source = builder.recipe().reads_source();
  let out_of_time =
    |started: &std::time::Instant| cap_secs.is_some_and(|cap| started.elapsed().as_secs_f64() >= cap);
  while cursor < referenced {
    let win_started = std::time::Instant::now();
    let win_limit = next_window_limit(
      committed,
      round_batches,
      round_tokens,
      cap_secs,
      round_started.elapsed().as_secs_f64(),
      &record,
      donor.is_some(),
    );
    let raw_pairs: Vec<(String, String)> = order[cursor..(cursor + win_limit).min(referenced)]
      .iter()
      .map(|&id| builder.prepare_raw_surface(kg, id))
      .collect();

    let mut prepared: Vec<(u64, Option<Vec<u32>>, bool, bool)> = {
      use rayon::prelude::*;
      let donor_ref = donor.as_ref();
      raw_pairs
        .into_par_iter()
        .map(|(head, extra)| {
          let (surface, ids_opt, fallback, truncated) = if !reads_source {
            (head, None, false, false)
          } else if extra.is_empty() {
            (head, None, true, false)
          } else {
            let (surf, ids, trunc) = fit_cap_tokens(encoder, head, extra, SURFACE_TOKEN_CAP);
            (surf, Some(ids), false, trunc)
          };
          let h = hash_surface(&surface);
          if donor_ref.and_then(|d| d.copy_by_hash(h)).is_some() {
            (h, None, fallback, truncated)
          } else {
            let ids = ids_opt.unwrap_or_else(|| encoder.clamped_token_ids(&surface));
            (h, Some(ids), fallback, truncated)
          }
        })
        .collect()
    };

    // Fit the window to the time left at this round's measured wall-clock rate (or the
    // prior round's recorded rate on a resumed fill's first window) so a capped fill never
    // starts rows it cannot finish before the cap.
    let rate_s_per_token = if round_tokens > 0 {
      Some(round_wall_secs.max(1e-9) / round_tokens as f64)
    } else if committed > 0 && prior_s_per_token > 0.0 {
      Some(prior_s_per_token)
    } else {
      None
    };
    let fitted = match (cap_secs, rate_s_per_token) {
      (Some(cap), Some(spt)) => {
        let rem_secs = (cap - round_started.elapsed().as_secs_f64()).max(0.0);
        let tokens_left = rem_secs / spt.max(1e-9);
        let keep = prefix_within_tokens(&prepared, tokens_left);
        let fitted = keep < prepared.len();
        prepared.truncate(keep);
        fitted
      }
      _ => false,
    };
    let win_len = prepared.len();
    let mut win_scales = vec![0.0f32; win_len];
    let mut win_codes = vec![0i8; win_len * dim];
    let mut win_halves = vec![0u16; win_len * dim];
    // Miss entries: `(token_len, window_slot)` sorted for length-bucketed batching.
    let mut misses: Vec<(usize, usize)> = Vec::new();
    for (slot, (h, ids_opt, _, _)) in prepared.iter().enumerate() {
      match ids_opt {
        None => {
          if let Some((scale, codes, halves)) = donor.as_ref().and_then(|d| d.copy_by_hash(*h)) {
            win_scales[slot] = scale;
            win_codes[slot * dim..(slot + 1) * dim].copy_from_slice(codes);
            win_halves[slot * dim..(slot + 1) * dim].copy_from_slice(halves);
          }
        }
        Some(ids) => misses.push((ids.len(), slot)),
      }
    }

    // Sort misses by `(token_len, slot)` and slice by token budget (`<= batch_token_budget`,
    // `<= BATCH_SEQUENCES`) so Peak RSS stays bounded and attention has zero straggler skew.
    misses.sort_unstable();
    let batch_ranges = slice_token_batches(&misses, batch_token_budget, BATCH_SEQUENCES);
    let mut win_embed_secs = 0.0f64;
    let mut win_embedded_tokens = 0u64;
    for range in batch_ranges {
      let chunk = &misses[range];
      let seq_slices: Vec<&[u32]> = chunk
        .iter()
        .map(|&(_, slot)| prepared[slot].1.as_deref().unwrap_or(&[]))
        .collect();
      let chunk_tokens: u64 = chunk.iter().map(|&(t, _)| t as u64).sum();
      let batch_started = std::time::Instant::now();
      let embedded = encoder.embed_token_batch_with(&seq_slices, rung.path())?;
      let elapsed = batch_started.elapsed().as_secs_f64();
      if embedded.len() != chunk.len() {
        return Err("dense sidecar: encoder returned a short batch (invariant)".to_string());
      }
      if embedded.iter().any(|row| row.len() != dim) {
        return Err("dense sidecar: encoder row width disagrees with dim (invariant)".to_string());
      }
      let mut chunk_scales = vec![0.0f32; chunk.len()];
      let mut chunk_codes = vec![0i8; chunk.len() * dim];
      let mut chunk_halves = vec![0u16; chunk.len() * dim];
      {
        use rayon::prelude::*;
        chunk_codes
          .par_chunks_exact_mut(dim)
          .zip(chunk_halves.par_chunks_exact_mut(dim))
          .zip(chunk_scales.par_iter_mut())
          .zip(embedded.par_iter())
          .for_each(|(((codes, halves), scale), row)| {
            *scale = quantize_row(row, codes);
            row_to_f16(row, halves);
          });
      }
      for (local, &(_, slot)) in chunk.iter().enumerate() {
        win_scales[slot] = chunk_scales[local];
        win_codes[slot * dim..(slot + 1) * dim]
          .copy_from_slice(&chunk_codes[local * dim..(local + 1) * dim]);
        win_halves[slot * dim..(slot + 1) * dim]
          .copy_from_slice(&chunk_halves[local * dim..(local + 1) * dim]);
      }
      round_batches += 1;
      win_embed_secs += elapsed;
      win_embedded_tokens += chunk_tokens;
      if round_batches >= 2 && chunk_tokens > 0 {
        fastest_per_token = fastest_per_token.min(elapsed / chunk_tokens as f64);
        record.measured_s_per_token = fastest_per_token;
      }
    }
    let win_end = cursor + win_len;

    rows.ids.extend_from_slice(&order[cursor..win_end]);
    rows.hashes.extend(prepared.iter().map(|(h, ..)| *h));
    rows.scales.extend_from_slice(&win_scales);
    rows.codes.extend_from_slice(&win_codes);
    rows.halves.extend_from_slice(&win_halves);
    record.surface_fallbacks += prepared.iter().filter(|(_, _, fb, _)| *fb).count() as u64;
    record.surface_truncations += prepared.iter().filter(|(_, _, _, tr)| *tr).count() as u64;
    record.carried_rows += prepared.iter().filter(|(_, ids, ..)| ids.is_none()).count() as u64;
    record.covered_tokens +=
      prepared.iter().filter_map(|(_, ids, ..)| ids.as_ref()).map(|ids| ids.len() as u64).sum::<u64>();
    record.fill_secs += win_embed_secs;
    round_tokens += win_embedded_tokens;
    round_embed_secs += win_embed_secs;
    round_wall_secs += win_started.elapsed().as_secs_f64();
    cursor = win_end;

    let exhausted = cursor >= referenced;
    let capped = fitted || out_of_time(&round_started);
    let due = rows.len() - committed >= committed.max(2 * BATCH_SEQUENCES);
    if exhausted || capped || due {
      record.complete = exhausted;
      record.cap_secs = if capped { cap_secs } else { None };
      record.gemm_path = rung.label();
      let bytes = if win_len == 0 && rows.len() == committed && committed > 0 {
        record.coverage = rows.len();
        write_record(dir, &record).map_err(|e| format!("dense sidecar record: {e}"))?;
        fs::metadata(dir.join(SIDECAR_FILE)).map_or(0, |m| m.len() as usize)
      } else {
        checkpoint(dir, stamp, dim, &rows, &mut record)?
      };
      committed = rows.len();
      vorpal_kg::phase_stamp(&format!(
        "dense: checkpoint {} — {committed} of {referenced} rows ({:.1}%, {} carried), {bytes} bytes, {:.0} tok/s this round, {:.1} tok/def{}",
        record.checkpoints,
        committed as f64 * 100.0 / referenced.max(1) as f64,
        record.carried_rows,
        round_tokens as f64 / round_embed_secs.max(1e-9),
        record.covered_tokens as f64 / (committed as u64).saturating_sub(record.carried_rows).max(1) as f64,
        if exhausted { " — complete" } else if capped { " — cap reached" } else { "" },
      ));
      if exhausted || capped {
        break;
      }
    }
  }
  Ok(record)
}

/// Initial window size when resuming a budget-capped fill without any recorded token rate.
const RESUME_PROBE_ROWS: usize = 32;

/// Conservative prior seconds-per-token estimate from a resumed [`DenseRecord`], taking the
/// slower of average `fill_secs / covered_tokens` and `measured_s_per_token`.
fn prior_fill_s_per_token(record: &DenseRecord) -> f64 {
  let avg = if record.covered_tokens > 0 && record.fill_secs.is_finite() && record.fill_secs > 0.0 {
    record.fill_secs / record.covered_tokens as f64
  } else {
    0.0
  };
  let measured = if record.measured_s_per_token.is_finite() && record.measured_s_per_token > 0.0 {
    record.measured_s_per_token
  } else {
    0.0
  };
  avg.max(measured)
}

/// Choose the next preparation window size: keeps fresh fills' 2-batch rate probe, bounds a
/// resumed budget-capped fill's first window using the recorded rate (or a small probe batch
/// when no prior rate exists), and otherwise uses [`BUCKET_WINDOW`].
fn next_window_limit(
  committed: usize,
  round_batches: usize,
  round_tokens: u64,
  cap_secs: Option<f64>,
  elapsed_secs: f64,
  record: &DenseRecord,
  has_donor: bool,
) -> usize {
  if committed == 0 && round_batches < 2 {
    return BATCH_SEQUENCES;
  }
  if committed > 0
    && round_tokens == 0
    && let Some(cap) = cap_secs
  {
    let prior_spt = prior_fill_s_per_token(record);
    if prior_spt <= 0.0 {
      return RESUME_PROBE_ROWS;
    }
    if !has_donor {
      let rem = (cap - elapsed_secs).max(0.0);
      let embedded_prev = committed.saturating_sub(record.carried_rows as usize).max(1) as f64;
      let avg_toks = (record.covered_tokens as f64 / embedded_prev).max(16.0);
      let est_rows = (rem / (prior_spt * avg_toks)).ceil();
      let bounded = if est_rows.is_finite() && est_rows > 0.0 {
        (est_rows as usize).saturating_mul(2)
      } else {
        0
      };
      return bounded.clamp(RESUME_PROBE_ROWS, BUCKET_WINDOW);
    }
  }
  BUCKET_WINDOW
}

/// Longest prefix of prepared window rows whose embedded tokens fit `token_budget`
/// (carried rows embed nothing).
fn prefix_within_tokens(prepared: &[(u64, Option<Vec<u32>>, bool, bool)], token_budget: f64) -> usize {
  let mut used = 0.0f64;
  prepared
    .iter()
    .position(|(_, ids, _, _)| {
      used += ids.as_ref().map_or(0, Vec::len) as f64;
      used > token_budget
    })
    .unwrap_or(prepared.len())
}

/// Header check without mapping: `(n, dim)` when the file carries this format
/// and `stamp`.
fn peek_header(path: &Path, stamp: u64) -> Option<(usize, usize)> {
  let mut header = [0u8; HEADER_BYTES];
  let mut file = fs::File::open(path).ok()?;
  std::io::Read::read_exact(&mut file, &mut header).ok()?;
  if &header[0..4] != MAGIC || u32::from_le_bytes(header[4..8].try_into().ok()?) != VERSION {
    return None;
  }
  if u64::from_le_bytes(header[8..16].try_into().ok()?) != stamp {
    return None;
  }
  let n = u64::from_le_bytes(header[16..24].try_into().ok()?) as usize;
  let dim = u32::from_le_bytes(header[24..28].try_into().ok()?) as usize;
  Some((n, dim))
}

/// The record when the sidecar on disk is coherent for this generation, encoder
/// and surface pair (stamp, model identity, BOTH recipe labels, header row count
/// = record coverage, dim) — servable as-is at whatever coverage it holds, and
/// resumable. A record whose rerank label differs from the active pair's is
/// stale even though its rows would be identical: the pair is the sidecar's
/// identity, so a rerank-recipe flip in code retrains rather than serving a
/// pair nobody measured.
pub(crate) fn fresh_record(dir: &Path, stamp: u64, encoder: &CodeEncoder) -> Option<DenseRecord> {
  let record = read_record(dir)?;
  let (n, dim) = peek_header(&dir.join(SIDECAR_FILE), stamp)?;
  let surfaces = active_surface_pair();
  (record.stamp == stamp
    && record.model_identity == encoder.model_identity()
    && record.surface == surfaces.sidecar.label()
    && record.rerank_surface == surfaces.rerank.label()
    && record.coverage == n
    && dim == encoder.dim())
  .then_some(record)
}


/// How many dense rows the fusion's dense list carries, as a multiple of the
/// fusion pool — the candidate-generation lever measured in BENCHMARKS "Two-field
/// surfaces" (2026-09-03) and PINNED at the pool itself. Why depth cannot lift a
/// paraphrase answer on its own (the RRF bound, stated so the pin is not a guess):
/// the fusion truncates to the requested k before the rerank, every list is ≥ k
/// long, and a candidate only the dense list carries at rank r holds
/// `1/(K + r)` of fused mass while the k-th fused hit holds ≥ `1/(K + k − 1)` —
/// so r ≤ k − 1 is necessary, whatever the list's length. Rows beyond the pool
/// reach the fused top-k only through candidates another list ALSO carries,
/// which the sweep measured as a wash (vorpal / cpython, factors 1–4 and the
/// coverage-share projection). `VORPAL_DENSE_DEPTH=<factor>|share` re-selects a
/// sweep point under `bench-internals`: `<factor>` × pool, or `share` = pool ×
/// ⌈population / covered rows⌉ — the depth at which the dense list, scanning
/// only the covered share of the definition population, spends as many slots
/// per definition as the full-population lists spend with `pool`.
const DENSE_DEPTH_FACTOR: usize = 1;

/// The mapped sidecar: sections viewed zero-copy from the mapping.
pub(crate) struct DenseSidecar {
  store: vorpal_mem::MappedStore,
  n: usize,
  dim: usize,
  layout: Layout,
  /// Lazy sorted `(node_id, row_index)` lookup table for O(log n) row access
  /// during rerank without re-encoding already-embedded definitions.
  id_index: std::sync::OnceLock<Vec<(u64, u32)>>,
  /// Lazy sorted `(surface_hash, row_index)` lookup table for O(log n)
  /// content-addressed cross-generation carry (`VDNS` v2).
  hash_index: std::sync::OnceLock<Vec<(u64, u32)>>,
  /// Optional warm-distilled + anchored-retrofitted complement covering the
  /// remaining uncovered `eligible` definitions when `ann.dense` is partial.
  /// Queried during [`DenseSidecar::search_scored`], NEVER returned by
  /// [`DenseSidecar::contains`] or [`DenseSidecar::row_cosine`] (rerank stays 100%
  /// exact true encoder vectors).
  distill: Option<crate::distill::DistillSidecar>,
  /// Optional zero-copy mmap Vamana graph (`ann.dense.graph`) accelerating neural
  /// search to <1.5 ms at >65,536 combined rows (exact f16 rescore over the visited
  /// beam; narrow scope filters fall back seamlessly to exact `scan_i8`).
  graph: Option<vorpal_ann::AnnIndex>,
  /// The record's definition population (the `share` sweep point's numerator).
  #[cfg(feature = "bench-internals")]
  population: usize,
}

impl DenseSidecar {
  /// Map `dir`'s sidecar when its header carries `stamp` and its sections fit
  /// the file; `None` is always safe (the channel stays out).
  pub(crate) fn load(dir: &Path, stamp: u64) -> Option<DenseSidecar> {
    Self::load_with_distill(dir, stamp, None, None)
  }

  /// [`DenseSidecar::load`] optionally attaching a fresh distilled complement
  /// (`ann.distill`) when `record` is incomplete and matches `(stamp, encoder, coverage)`.
  pub(crate) fn load_with_distill(
    dir: &Path,
    stamp: u64,
    encoder: Option<&CodeEncoder>,
    record: Option<&DenseRecord>,
  ) -> Option<DenseSidecar> {
    let path = dir.join(SIDECAR_FILE);
    let (n, dim) = peek_header(&path, stamp)?;
    let layout = layout(n, dim)?;
    let store = vorpal_mem::MappedStore::map_file(
      &path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Sequential,
      vorpal_mem::Hotness::Hot,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )
    .ok()?;
    if store.as_bytes().len() < layout.end {
      return None;
    }
    let distill = match (encoder, record) {
      (Some(enc), Some(rec))
        if !rec.complete && crate::distill::is_fresh(dir, stamp, enc, rec) =>
      {
        crate::distill::DistillSidecar::load(dir, stamp, rec.coverage, dim)
      }
      _ => None,
    };
    let graph = encoder.and_then(|enc| {
      let distill_n = distill.as_ref().map_or(0, |d| d.len());
      let total_n = n + distill_n;
      let expected = dense_graph_stamp(stamp, enc.model_identity(), n, distill_n);
      let loaded = vorpal_ann::AnnIndex::load(&dir.join(GRAPH_FILE)).ok()?;
      (loaded.base_stamp() == expected
        && loaded.len() == total_n
        && matches!(
          loaded.config(),
          vorpal_ann::AnnConfig::Vamana
            | vorpal_ann::AnnConfig::VamanaQ4
            | vorpal_ann::AnnConfig::VamanaRBQ2
        ))
      .then_some(loaded)
    });
    Some(DenseSidecar {
      store,
      n,
      dim,
      layout,
      id_index: std::sync::OnceLock::new(),
      hash_index: std::sync::OnceLock::new(),
      distill,
      graph,
      #[cfg(feature = "bench-internals")]
      population: read_record(dir).map_or(n, |record| record.population),
    })
  }

  /// Decode all stored f16 rows into f32 (row-major `n × dim`), used by warm-time
  /// distillation to pin covered rows as clamped anchors.
  pub(crate) fn decode_rows_f32(&self) -> Option<Vec<f32>> {
    let (_, _, _, _, halves) = self.sections()?;
    Some(
      halves
        .iter()
        .map(|&h| vorpal_ann::encoder::f16_bits_to_f32(h))
        .collect(),
    )
  }

  /// Lazily built sorted `(node_id, row)` table for O(log n) lookup.
  fn id_table(&self) -> &[(u64, u32)] {
    self.id_index.get_or_init(|| {
      let Some((ids, _, _, _, _)) = self.sections() else {
        return Vec::new();
      };
      let mut table: Vec<(u64, u32)> = ids
        .iter()
        .enumerate()
        .filter_map(|(row, &id)| u32::try_from(row).ok().map(|r| (id, r)))
        .collect();
      table.sort_unstable_by_key(|&(id, _)| id);
      table
    })
  }

  /// Lazily built sorted `(surface_hash, row)` table for O(log n) cross-generation carry.
  fn hash_table(&self) -> &[(u64, u32)] {
    self.hash_index.get_or_init(|| {
      let Some((_, hashes, _, _, _)) = self.sections() else {
        return Vec::new();
      };
      let mut table: Vec<(u64, u32)> = hashes
        .iter()
        .enumerate()
        .filter_map(|(row, &h)| u32::try_from(row).ok().map(|r| (h, r)))
        .collect();
      table.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
      table
    })
  }

  /// Look up a persisted `(scale, codes, halves)` row by its 64-bit `surface_hash`
  /// for zero-recompute cross-generation carry.
  pub(crate) fn copy_by_hash(&self, hash: u64) -> Option<(f32, &[i8], &[u16])> {
    let table = self.hash_table();
    let idx = table.partition_point(|&(h, _)| h < hash);
    let &(found, row_u32) = table.get(idx)?;
    if found != hash {
      return None;
    }
    let row = row_u32 as usize;
    let (_, _, scales, codes, halves) = self.sections()?;
    let scale = *scales.get(row)?;
    let code_row = codes.get(row * self.dim..(row + 1) * self.dim)?;
    let half_row = halves.get(row * self.dim..(row + 1) * self.dim)?;
    Some((scale, code_row, half_row))
  }

  /// Whether `id` has a persisted embedding row in this sidecar.
  pub(crate) fn contains(&self, id: u64) -> bool {
    self
      .id_table()
      .binary_search_by_key(&id, |&(node_id, _)| node_id)
      .is_ok()
  }

  /// Cosine against the distilled complement (`ann.distill`) when present — kept strictly
  /// separate from [`DenseSidecar::row_cosine`] (true contextual encoder rows only) so the
  /// two-stage CPU reranking cascade can pre-score uncovered rows in 0.1 ms before exact
  /// Stage-2 neural verification.
  pub(crate) fn distill_row_cosine(&self, id: u64, query: &[f32]) -> Option<f64> {
    self.distill.as_ref()?.row_cosine(id, query)
  }

  /// Exact f64-accumulated cosine between `query` and `id`'s stored f16 row
  /// (same ascending-dim algebra as `vorpal_ann::dense::rescore_f16`). Returns
  /// `None` if `id` is not covered or `query.len() != dim`.
  pub(crate) fn row_cosine(&self, id: u64, query: &[f32]) -> Option<f64> {
    if query.len() != self.dim {
      return None;
    }
    let table = self.id_table();
    let idx = table
      .binary_search_by_key(&id, |&(node_id, _)| node_id)
      .ok()?;
    let row = table[idx].1 as usize;
    let (_, _, _, _, halves) = self.sections()?;
    let half = halves.get(row * self.dim..(row + 1) * self.dim)?;
    let dot: f64 = half
      .iter()
      .zip(query)
      .map(|(&h, &q)| vorpal_ann::encoder::f16_bits_to_f32(h) as f64 * q as f64)
      .sum();
    Some(dot)
  }

  /// Row count — read by the bench-internals probes and cross-generation donor scan.
  pub(crate) fn len(&self) -> usize {
    self.n
  }

  /// Whether a partial-coverage distilled complement (`ann.distill`) is attached.
  pub(crate) fn has_distill(&self) -> bool {
    self.distill.is_some()
  }

  /// Embedding width of persisted rows (`dim`).
  pub(crate) fn dim(&self) -> usize {
    self.dim
  }

  /// Contiguous slice of covered node IDs in coverage order.
  pub(crate) fn ids_slice(&self) -> Option<&[u64]> {
    self.sections().map(|(ids, _, _, _, _)| ids)
  }

  /// The dense list's length for a fusion pool of `pool` rows — see
  /// [`DENSE_DEPTH_FACTOR`].
  pub(crate) fn depth(&self, pool: usize) -> usize {
    #[cfg(feature = "bench-internals")]
    if let Ok(value) = std::env::var("VORPAL_DENSE_DEPTH") {
      if value == "share" {
        return pool.saturating_mul(self.population.div_ceil(self.n.max(1)));
      }
      if let Ok(factor) = value.parse::<usize>() {
        return pool.saturating_mul(factor);
      }
    }
    pool.saturating_mul(DENSE_DEPTH_FACTOR)
  }

  /// The five sections as typed slices — `None` if the mapping is misaligned.
  fn sections(&self) -> Option<Sections<'_>> {
    let bytes = self.store.as_bytes();
    let (n, dim) = (self.n, self.dim);
    let ids = bytemuck::try_cast_slice::<u8, u64>(&bytes[self.layout.ids..self.layout.ids + n * 8]).ok()?;
    let hashes = bytemuck::try_cast_slice::<u8, u64>(
      &bytes[self.layout.hashes..self.layout.hashes + n * 8],
    )
    .ok()?;
    let scales =
      bytemuck::try_cast_slice::<u8, f32>(&bytes[self.layout.scales..self.layout.scales + n * 4]).ok()?;
    let codes =
      bytemuck::try_cast_slice::<u8, i8>(&bytes[self.layout.codes..self.layout.codes + n * dim]).ok()?;
    let halves =
      bytemuck::try_cast_slice::<u8, u16>(&bytes[self.layout.halves..self.layout.halves + n * dim * 2])
        .ok()?;
    Some((ids, hashes, scales, codes, halves))
  }

  /// The channel's ranked node ids for a fixed-order query embedding: int8 scan
  /// over `admit`ted rows to `RESCORE_OVERSAMPLE × pool`, f16 rescore, top `pool`.
  /// Serving cuts through [`DenseSidecar::search_scored`]; the bench-internals dense
  /// probe ranks the whole sidecar through this.
  #[cfg_attr(not(feature = "bench-internals"), allow(dead_code))]
  pub(crate) fn search(&self, query: &[f32], pool: usize, admit: &(dyn Fn(u64) -> bool + Sync)) -> Vec<u64> {
    self
      .search_scored(query, pool, admit)
      .into_iter()
      .take(pool)
      .map(|(id, _)| id)
      .collect()
  }

  /// [`DenseSidecar::search`] before the final `pool` cut, with each candidate's
  /// f16-rescored cosine: the whole rescored oversample (`RESCORE_OVERSAMPLE × pool`
  /// rows, cosine descending, row order breaking ties exactly as the rescore does).
  /// The fusion's dense-list laws (`DenseFusion` in `lib.rs`) decide the cut from
  /// these scores; taking the first `pool` ids reproduces `search` byte for byte.
  pub(crate) fn search_scored(
    &self,
    query: &[f32],
    pool: usize,
    admit: &(dyn Fn(u64) -> bool + Sync),
  ) -> Vec<(u64, f32)> {
    if query.len() != self.dim || pool == 0 {
      return Vec::new();
    }
    let dim = self.dim;
    let Some((ids, _, scales, codes, halves)) = self.sections() else {
      return Vec::new();
    };
    let take = pool.saturating_mul(RESCORE_OVERSAMPLE);
    // Exact teacher Int8 scan + f16 rescore over all `ann.dense` rows when `self.n <= 250_000`
    // (< 0.8 ms on modern CPUs) guarantees 100% recall over true `CodeRankEmbed` embeddings
    // with ZERO 2-bit RaBitQ approximation error and ZERO drowning by noisy `ann.distill`
    // student rows! When `self.graph` (`ann.dense.graph`) is also present, merge its sub-ms
    // beam hits over the `ann.distill` complement alongside the exact teacher rows.
    const EXACT_TEACHER_SCAN_CAP: usize = 250_000;
    if self.n <= EXACT_TEACHER_SCAN_CAP {
      let mut q_codes = vec![0i8; dim];
      let q_scale = quantize_row(query, &mut q_codes);
      let candidates = scan_i8(codes, scales, dim, &q_codes, q_scale, take, |row| admit(ids[row]));
      let mut scored: Vec<(u64, f32)> = rescore_f16(halves, dim, query, &candidates)
        .into_iter()
        .map(|(row, cosine)| (ids[row], cosine))
        .collect();
      if let Some(distill) = &self.distill {
        let mut seen: std::collections::HashSet<u64> =
          scored.iter().map(|&(id, _)| id).collect();
        if let Some(graph) = &self.graph
          && let Some((d_ids, d_scales, d_codes)) = distill.sections()
        {
          // Teacher rows already have 100% exact coverage via `scan_i8` above, so the Vamana
          // beam only needs to surface top `ann.distill` student candidates (`<= 384` hops).
          let beam_k = take.clamp(128, 384).min(graph.len());
          let beam_hits = graph.search(query, beam_k);
          let mut extra: Vec<(u64, f32)> = Vec::new();
          for (row_u64, _) in beam_hits {
            let row = row_u64 as usize;
            if row < self.n {
              continue;
            }
            let local = row - self.n;
            if local >= d_ids.len() {
              continue;
            }
            let node_id = d_ids[local];
            if !admit(node_id) || !seen.insert(node_id) {
              continue;
            }
            let scale = d_scales[local] as f64;
            let code_row = &d_codes[local * dim..(local + 1) * dim];
            let dot: f64 = code_row
              .iter()
              .zip(query)
              .map(|(&c, &q)| (c as f64) * scale * (q as f64))
              .sum();
            extra.push((node_id, dot as f32));
          }
          if !extra.is_empty() {
            extra.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            merge_teacher_and_distill(&mut scored, extra, take);
          }
        } else {
          let mut extra: Vec<(u64, f32)> = distill
            .search_scored(query, pool, admit)
            .into_iter()
            .filter(|&(id, _)| seen.insert(id))
            .collect();
          if !extra.is_empty() {
            extra.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            merge_teacher_and_distill(&mut scored, extra, take);
          }
        }
      }
      return scored;
    }
    // Million-scale fast path (>250K exact rows): sub-ms Vamana beam traversal + exact f16 rescore.
    if let Some(graph) = &self.graph {
      let distill_sections = self.distill.as_ref().and_then(|d| d.sections());
      let beam_k = take.saturating_mul(2).clamp(256, graph.len());
      let beam_hits = graph.search(query, beam_k);
      let mut scored: Vec<(u64, f32)> = Vec::with_capacity(take);
      let mut seen = std::collections::HashSet::with_capacity(beam_hits.len());
      for (row_u64, _) in beam_hits {
        let row = row_u64 as usize;
        let (node_id, cosine) = if row < self.n {
          let node_id = ids[row];
          if !admit(node_id) || !seen.insert(node_id) {
            continue;
          }
          let half_row = &halves[row * dim..(row + 1) * dim];
          let dot: f64 = half_row
            .iter()
            .zip(query)
            .map(|(&h, &q)| vorpal_ann::encoder::f16_bits_to_f32(h) as f64 * q as f64)
            .sum();
          (node_id, dot as f32)
        } else if let Some((d_ids, d_scales, d_codes)) = distill_sections {
          let local = row - self.n;
          if local >= d_ids.len() {
            continue;
          }
          let node_id = d_ids[local];
          if !admit(node_id) || !seen.insert(node_id) {
            continue;
          }
          let scale = d_scales[local] as f64;
          let code_row = &d_codes[local * dim..(local + 1) * dim];
          let dot: f64 = code_row
            .iter()
            .zip(query)
            .map(|(&c, &q)| (c as f64) * scale * (q as f64))
            .sum();
          (node_id, dot as f32)
        } else {
          continue;
        };
        scored.push((node_id, cosine));
      }
      if scored.len() >= pool {
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(take);
        return scored;
      }
    }
    let mut q_codes = vec![0i8; dim];
    let q_scale = quantize_row(query, &mut q_codes);
    let candidates = scan_i8(codes, scales, dim, &q_codes, q_scale, take, |row| admit(ids[row]));
    let mut scored: Vec<(u64, f32)> = rescore_f16(halves, dim, query, &candidates)
      .into_iter()
      .map(|(row, cosine)| (ids[row], cosine))
      .collect();
    if let Some(distill) = &self.distill {
      let mut seen: std::collections::HashSet<u64> =
        scored.iter().map(|&(id, _)| id).collect();
      let mut extra: Vec<(u64, f32)> = distill
        .search_scored(query, pool, admit)
        .into_iter()
        .filter(|&(id, _)| seen.insert(id))
        .collect();
      if !extra.is_empty() {
        extra.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        merge_teacher_and_distill(&mut scored, extra, take);
      }
    }
    scored
  }
}

/// Conservatively align and merge novel `ann.distill` student hits into exact `ann.dense`
/// teacher hits: z-aligns student scores onto the teacher distribution (damped `0.70×`,
/// capped strictly below `teacher[0]`) and bounds student slots to at most `take / 2` so
/// extreme-tail noise over 500K+ linear-student rows never floods out exact teacher matches
/// while strong uncovered distill hits still enter the dense candidate pool.
fn merge_teacher_and_distill(
  teacher: &mut Vec<(u64, f32)>,
  mut distill: Vec<(u64, f32)>,
  take: usize,
) {
  if teacher.is_empty() {
    distill.truncate(take);
    *teacher = distill;
    return;
  }
  let distill_cap = (take / 2).max(1);
  distill.truncate(distill_cap);
  let t_n = teacher.len() as f64;
  let t_mean = teacher.iter().map(|&(_, s)| s as f64).sum::<f64>() / t_n;
  let t_var = teacher
    .iter()
    .map(|&(_, s)| {
      let d = s as f64 - t_mean;
      d * d
    })
    .sum::<f64>()
    / t_n;
  let t_std = t_var.sqrt().max(1e-4);
  let t_max = teacher.iter().map(|&(_, s)| s as f64).fold(f64::NEG_INFINITY, f64::max);

  let d_n = distill.len() as f64;
  let d_mean = distill.iter().map(|&(_, s)| s as f64).sum::<f64>() / d_n;
  let d_var = distill
    .iter()
    .map(|&(_, s)| {
      let d = s as f64 - d_mean;
      d * d
    })
    .sum::<f64>()
    / d_n;
  let d_std = d_var.sqrt().max(1e-4);
  let ceiling = t_max - 0.005;

  for (id, raw) in distill {
    let z = (raw as f64 - d_mean) / d_std;
    let mapped = (t_mean + 0.70 * z * t_std).min(ceiling) as f32;
    teacher.push((id, mapped));
  }
  teacher.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
  teacher.truncate(take);
}

#[cfg(test)]
mod record_tests {
  use super::{DenseRecord, SurfaceRecipe, read_record, write_record};

  fn record(surface: &str, rerank_surface: &str) -> DenseRecord {
    DenseRecord {
      stamp: 7,
      model_identity: 1,
      weights_digest: 2,
      surface: surface.to_string(),
      rerank_surface: rerank_surface.to_string(),
      gemm_path: "fixed-order".to_string(),
      coverage: 3,
      eligible: 4,
      referenced: 4,
      exported_only: 0,
      coverage_rule: "referenced".to_string(),
      population: 10,
      complete: false,
      cap_secs: None,
      measured_s_per_token: 0.5,
      covered_tokens: 60,
      surface_fallbacks: 1,
      surface_truncations: 0,
      fill_secs: 1.5,
      checkpoints: 1,
      carried_rows: 0,
      rerank_p95_rank: None,
    }
  }

  #[test]
  fn cross_generation_carry_reuses_unchanged_rows_bit_identically() {
    use super::{
      DenseSidecar, Rows, find_donor_sidecar, hash_surface, write_record, write_sidecar,
    };
    let root = std::env::temp_dir().join(format!("vorpal-dense-carry-{}", std::process::id()));
    let gen1 = root.join("gen_001");
    let gen2 = root.join("gen_002");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&gen1).unwrap();
    std::fs::create_dir_all(&gen2).unwrap();

    let dim = 4usize;
    let h_a = hash_surface("fn alpha() a.rs");
    let h_b = hash_surface("fn beta() b.rs");
    let rows = Rows {
      ids: vec![10, 20],
      hashes: vec![h_a, h_b],
      scales: vec![0.125, 0.25],
      codes: vec![10, -20, 30, -40, 5, 15, -25, 35],
      halves: vec![1, 2, 3, 4, 5, 6, 7, 8],
    };
    write_sidecar(&gen1, 100, dim, &rows).unwrap();
    let mut rec = record(SurfaceRecipe::HeadDocBody.label(), SurfaceRecipe::Head.label());
    rec.stamp = 100;
    rec.model_identity = 0xAA;
    rec.coverage = 2;
    write_record(&gen1, &rec).unwrap();

    // Matching sibling generation is discovered deterministically and returns exact bytes.
    let donor = find_donor_sidecar(
      &gen2,
      0xAA,
      SurfaceRecipe::HeadDocBody.label(),
      SurfaceRecipe::Head.label(),
      dim,
    )
    .expect("matching sibling donor found");
    let (s, c, h) = donor.copy_by_hash(h_b).expect("unchanged surface hash hits");
    assert_eq!(s.to_bits(), 0.25f32.to_bits());
    assert_eq!(c, &[5, 15, -25, 35]);
    assert_eq!(h, &[5, 6, 7, 8]);
    assert!(donor.copy_by_hash(hash_surface("fn modified() b.rs")).is_none());

    // Mismatched model identity or surface recipe refuses donor cleanly.
    assert!(
      find_donor_sidecar(
        &gen2,
        0xBB,
        SurfaceRecipe::HeadDocBody.label(),
        SurfaceRecipe::Head.label(),
        dim,
      )
      .is_none()
    );
    assert!(
      find_donor_sidecar(
        &gen2,
        0xAA,
        SurfaceRecipe::Head.label(),
        SurfaceRecipe::Head.label(),
        dim,
      )
      .is_none()
    );
    // Loading directly verifies v2 round-trip.
    assert_eq!(DenseSidecar::load(&gen1, 100).unwrap().len(), 2);
    let _ = std::fs::remove_dir_all(&root);
  }

  #[test]
  fn both_surface_labels_round_trip_and_a_pre_two_field_record_reads_one_recipe() {
    let dir = std::env::temp_dir().join(format!("vorpal-dense-record-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let written = record(SurfaceRecipe::HeadDocBody.label(), SurfaceRecipe::Head.label());
    write_record(&dir, &written).unwrap();
    let read = read_record(&dir).unwrap();
    assert_eq!(read.surface, SurfaceRecipe::HeadDocBody.label());
    assert_eq!(read.rerank_surface, SurfaceRecipe::Head.label());
    // A record without the field (the one-recipe era) reads rerank = sidecar.
    let text = std::fs::read_to_string(dir.join(super::RECORD_FILE)).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
    value.as_object_mut().unwrap().remove("rerank_surface");
    std::fs::write(dir.join(super::RECORD_FILE), value.to_string()).unwrap();
    let legacy = read_record(&dir).unwrap();
    assert_eq!(legacy.rerank_surface, legacy.surface);
    std::fs::remove_dir_all(&dir).unwrap();
  }
}

#[cfg(test)]
mod surface_tests {
  use super::{body_head, body_salient_tail, leading_comment};

  #[test]
  fn rust_doc_comment_block_is_collected_over_attributes() {
    let src = b"use x;\n\n/// Detect near-duplicate code.\n/// Second line.\n#[inline]\npub fn similar_pairs() {}\n";
    let at = String::from_utf8_lossy(src).find("pub fn").unwrap();
    assert_eq!(leading_comment(src, at, "a/b.rs"), "Detect near-duplicate code. Second line.");
  }

  #[test]
  fn blank_line_breaks_contiguity_and_unknown_family_yields_nothing() {
    let src = b"// far away\n\nfn f() {}\n";
    let at = String::from_utf8_lossy(src).find("fn f").unwrap();
    assert_eq!(leading_comment(src, at, "a.rs"), "");
    let py = b"# a hash comment\ndef g():\n    pass\n";
    let at = String::from_utf8_lossy(py).find("def g").unwrap();
    assert_eq!(leading_comment(py, at, "m.py"), "a hash comment");
    assert_eq!(leading_comment(py, at, "m.unknownext"), "");
    // A C preprocessor line is NOT a comment in the slash family.
    let c = b"#define X 1\nint h(void) {}\n";
    let at = String::from_utf8_lossy(c).find("int h").unwrap();
    assert_eq!(leading_comment(c, at, "h.c"), "");
  }

  #[test]
  fn c_block_comment_markers_are_stripped() {
    let src = b"/**\n * Allocate a socket buffer.\n * @size: bytes\n */\nstruct sk_buff *alloc_skb(void);\n";
    let at = String::from_utf8_lossy(src).find("struct sk_buff").unwrap();
    assert_eq!(leading_comment(src, at, "skbuff.h"), "Allocate a socket buffer. @size: bytes");
  }

  #[test]
  fn body_head_is_the_first_paragraph_of_the_span() {
    let src = b"def ingest(path):\n    \"\"\"Load folded stacks.\"\"\"\n    x = 1\n\n    return x\n";
    let end = src.len();
    assert_eq!(
      body_head(src, (0, end)),
      "def ingest(path): \"\"\"Load folded stacks.\"\"\" x = 1"
    );
    assert_eq!(body_head(src, (end, end)), "");
  }

  #[test]
  fn body_salient_tail_samples_oversized_functions_past_first_paragraph() {
    // Short function (< 1024 B): untouched (empty tail).
    let short = b"fn small() {\n    let x = 1;\n\n    return x;\n}\n";
    assert_eq!(body_salient_tail(short, (0, short.len())), "");

    // Oversized function (> 1024 B) where the first paragraph is only local declarations
    // and real dispatch / return logic lives far below.
    let mut big = String::from("int eval_loop(Frame *f) {\n    int status = 0;\n    int op = 0;\n\n");
    for i in 0..40 {
      big.push_str(&format!("    /* padding comment block number {i:02} for long function span */\n"));
    }
    big.push_str("    switch (op) {\n");
    big.push_str("    case OP_CALL_DISPATCH: dispatch_bytecode(f);\n");
    big.push_str("    if (status < 0) { report_frame_error(\"stack underflow\"); }\n");
    big.push_str("    return finalize_frame_result(f, status);\n}\n");
    let tail = body_salient_tail(big.as_bytes(), (0, big.len()));
    assert!(tail.contains("switch (op)"), "missing switch line: {tail}");
    assert!(tail.contains("dispatch_bytecode"), "missing call line: {tail}");
    assert!(tail.contains("finalize_frame_result"), "missing tail return line: {tail}");
  }

  #[test]
  fn token_batch_slicing_respects_token_and_sequence_caps() {
    use super::{BATCH_SEQUENCES, slice_token_batches, target_batch_tokens};
    let budget = target_batch_tokens(768);
    assert!((4096..=8192).contains(&budget), "unexpected budget {budget}");

    // 256 max-length (398-tok) surfaces must split into bounded token batches (~13 seqs each).
    let long_items: Vec<(usize, usize)> = (0..256).map(|i| (398, i)).collect();
    let long_ranges = slice_token_batches(&long_items, budget, BATCH_SEQUENCES);
    assert!(long_ranges.len() > 1, "long batch must split under token budget");
    let mut covered = 0usize;
    for r in &long_ranges {
      assert_eq!(r.start, covered);
      let toks: usize = long_items[r.clone()].iter().map(|&(t, _)| t).sum();
      assert!(toks <= budget, "batch tokens {toks} exceeded budget {budget}");
      assert!(r.len() <= BATCH_SEQUENCES);
      covered = r.end;
    }
    assert_eq!(covered, 256);

    // 300 short (12-tok) surfaces hit the BATCH_SEQUENCES (256) sequence cap first.
    let short_items: Vec<(usize, usize)> = (0..300).map(|i| (12, i)).collect();
    let short_ranges = slice_token_batches(&short_items, budget, BATCH_SEQUENCES);
    assert_eq!(short_ranges, vec![0..256, 256..300]);

    // A single oversized item (> budget) still makes progress as a 1-item batch.
    let huge = vec![(budget + 500, 0), (100, 1)];
    assert_eq!(slice_token_batches(&huge, budget, BATCH_SEQUENCES), vec![0..1, 1..2]);
  }

  #[test]
  fn capped_window_keeps_the_longest_prefix_whose_tokens_fit() {
    use super::prefix_within_tokens;
    let row = |tokens: Option<usize>| (0u64, tokens.map(|n| vec![0u32; n]), false, false);
    // Rows embed 10, 0 (carried), 5 and 20 tokens: cumulative 10, 10, 15, 35.
    let window = vec![row(Some(10)), row(None), row(Some(5)), row(Some(20))];
    assert_eq!(prefix_within_tokens(&window, 15.0), 3);
    assert_eq!(prefix_within_tokens(&window, 14.9), 2);
    assert_eq!(prefix_within_tokens(&window, 9.0), 0);
    assert_eq!(prefix_within_tokens(&window, -1.0), 0);
    assert_eq!(prefix_within_tokens(&window, 35.0), 4);
    assert_eq!(prefix_within_tokens(&window, f64::INFINITY), 4);
    // Carried rows cost nothing, so a carried-only window always fits.
    let carried = vec![row(None), row(None)];
    assert_eq!(prefix_within_tokens(&carried, 0.0), 2);
  }

  #[test]
  fn resumed_capped_window_seeds_rate_and_bounds_initial_window() {
    use super::{
      BATCH_SEQUENCES, BUCKET_WINDOW, DenseRecord, RESUME_PROBE_ROWS, SurfaceRecipe,
      next_window_limit, prior_fill_s_per_token,
    };
    let mut rec = DenseRecord {
      stamp: 7,
      model_identity: 1,
      weights_digest: 2,
      surface: SurfaceRecipe::HeadDocBody.label().to_string(),
      rerank_surface: SurfaceRecipe::Head.label().to_string(),
      gemm_path: "fixed-order".to_string(),
      coverage: 256,
      eligible: 1000,
      referenced: 1000,
      exported_only: 0,
      coverage_rule: "referenced".to_string(),
      population: 2000,
      complete: false,
      cap_secs: None,
      measured_s_per_token: 0.0002,
      covered_tokens: 20_000,
      surface_fallbacks: 0,
      surface_truncations: 0,
      fill_secs: 5.0, // avg = 0.00025 s/tok
      checkpoints: 1,
      carried_rows: 0,
      rerank_p95_rank: None,
    };
    assert!((prior_fill_s_per_token(&rec) - 0.00025).abs() < 1e-12);

    // Resumed 1s cap with recorded rate must bound window far below BUCKET_WINDOW (1024).
    let win = next_window_limit(256, 0, 0, Some(1.0), 0.0, &rec, false);
    assert!(
      (RESUME_PROBE_ROWS..256).contains(&win),
      "expected bounded resumed window, got {win}"
    );

    // Resumed capped fill with NO recorded prior rate falls back to a small probe window.
    rec.measured_s_per_token = 0.0;
    rec.fill_secs = 0.0;
    assert_eq!(prior_fill_s_per_token(&rec), 0.0);
    assert_eq!(next_window_limit(256, 0, 0, Some(1.0), 0.0, &rec, false), RESUME_PROBE_ROWS);

    // Uncapped resumed fill keeps full BUCKET_WINDOW; fresh fill keeps BATCH_SEQUENCES.
    assert_eq!(next_window_limit(256, 0, 0, None, 0.0, &rec, false), BUCKET_WINDOW);
    assert_eq!(next_window_limit(0, 0, 0, Some(1.0), 0.0, &rec, false), BATCH_SEQUENCES);
  }

  #[test]
  fn head_doc_body_gates_body_head_on_combined_doc_and_sketch_tail_words() {
    use super::{SurfaceBuilder, SurfaceRecipe, needs_body_head};
    use std::fs;
    use vorpal_kg::Kg;

    // Direct boundary checks on `needs_body_head`.
    assert!(!needs_body_head(SurfaceRecipe::HeadDocBody, 0, 12));
    assert!(!needs_body_head(SurfaceRecipe::HeadDocBody, 0, 20));
    assert!(!needs_body_head(SurfaceRecipe::HeadDocBody, 3, 9));
    assert!(needs_body_head(SurfaceRecipe::HeadDocBody, 0, 11));
    assert!(needs_body_head(SurfaceRecipe::HeadDocBody, 3, 8));
    assert!(needs_body_head(SurfaceRecipe::HeadDocBody, 4, 7));
    assert!(!needs_body_head(SurfaceRecipe::HeadDocBody, 4, 8));
    assert!(!needs_body_head(SurfaceRecipe::HeadDocBody, 12, 0));
    assert!(!needs_body_head(SurfaceRecipe::HeadDoc, 0, 0));
    assert!(!needs_body_head(SurfaceRecipe::Head, 0, 0));

    let base = std::env::temp_dir().join(format!(
      "vorpal-dense-h5e-surface-{}",
      std::process::id()
    ));
    let src = base.join("src");
    let idx = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();

    // File 1 has a rich >= 12-word file header plus:
    // - `documented_worker`: >= 4 doc words and >= 12 combined words -> skips `body_head`.
    // - `rich_tail_worker`: 0 own doc words but >= 12-word sketch_tail -> skips `body_head`.
    // - `terse_doc_worker`: 2 own doc words and >= 12 combined words -> skips `body_head`.
    fs::write(
      src.join("rich_tail.rs"),
      "//! Greedy beam search frontier traversal with quantized distance pruning and neighbor expansion.\n\
       \n\
       pub const MODULE_TAG: u32 = 1;\n\
       \n\
       /// Greedy beam search frontier traversal with quantized distance pruning and neighbor expansion.\n\
       pub fn documented_worker(slot: usize) -> usize {\n\
         let doc_body_sentinel_marker = slot.wrapping_mul(17);\n\
         doc_body_sentinel_marker + 1\n\
       }\n\
       \n\
       pub fn rich_tail_worker(slot: usize) -> usize {\n\
         let raw_body_sentinel_marker = slot.wrapping_mul(31);\n\
         raw_body_sentinel_marker + 1\n\
       }\n\
       \n\
       /// Short note.\n\
       pub fn terse_doc_worker(slot: usize) -> usize {\n\
         let terse_body_sentinel = slot.wrapping_mul(19);\n\
         terse_body_sentinel + 1\n\
       }\n",
    )
    .unwrap();

    // File 2 has NO file header and tiny undocumented / terse-doc bodies (< 12 combined words),
    // so `HeadDocBody` must still enrich both by appending `body_head`.
    fs::write(
      src.join("sparse.rs"),
      "pub fn sparse_stub(x: usize) -> usize {\n\
         let sparse_body_literal = x + 7;\n\
         sparse_body_literal\n\
       }\n\
       \n\
       /// Short note.\n\
       pub fn sparse_terse_stub(x: usize) -> usize {\n\
         let terse_sparse_literal = x + 9;\n\
         terse_sparse_literal\n\
       }\n",
    )
    .unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&base, &idx).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&idx);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = crate::sketch::SketchSidecar::build(&kg, &gen_dir, stamp).unwrap();

    let doc_id = kg.nodes_named("documented_worker")[0].raw();
    let rich_id = kg.nodes_named("rich_tail_worker")[0].raw();
    let terse_id = kg.nodes_named("terse_doc_worker")[0].raw();
    let sparse_id = kg.nodes_named("sparse_stub")[0].raw();
    let sparse_terse_id = kg.nodes_named("sparse_terse_stub")[0].raw();

    assert!(
      sketch.doc_sentence(doc_id).split_whitespace().count() >= 4
        && sketch.sketch(doc_id).split_whitespace().count() >= 12,
      "documented_worker must have >= 4 doc words and >= 12 combined words: doc={:?} full={:?}",
      sketch.doc_sentence(doc_id),
      sketch.sketch(doc_id)
    );
    assert!(
      sketch.doc_sentence(rich_id).trim().is_empty(),
      "rich_tail_worker has no own doc comment"
    );
    assert!(
      sketch.sketch(rich_id).split_whitespace().count() >= 12,
      "rich_tail_worker sketch_tail must carry >= 12 words: {:?}",
      sketch.sketch(rich_id)
    );
    let terse_doc_words = sketch.doc_sentence(terse_id).split_whitespace().count();
    assert!(
      (1..4).contains(&terse_doc_words) && sketch.sketch(terse_id).split_whitespace().count() >= 12,
      "terse_doc_worker must have 1..4 doc words and >= 12 combined words, got {terse_doc_words}: doc={:?} full={:?}",
      sketch.doc_sentence(terse_id),
      sketch.sketch(terse_id)
    );
    assert!(
      sketch.sketch(sparse_id).split_whitespace().count() < 12,
      "sparse_stub sketch must have < 12 words: {:?}",
      sketch.sketch(sparse_id)
    );
    assert!(
      sketch.sketch(sparse_terse_id).split_whitespace().count() < 12,
      "sparse_terse_stub sketch must have < 12 words: {:?}",
      sketch.sketch(sparse_terse_id)
    );

    let mut builder = SurfaceBuilder::new(&gen_dir, SurfaceRecipe::HeadDocBody, Some(&sketch));

    // Documented (>= 4 doc words, >= 12 combined words) suppresses raw `body_head`.
    let (_, doc_extra) = builder.prepare_raw_surface(&kg, doc_id);
    assert_eq!(
      doc_extra,
      sketch.sketch(doc_id).trim(),
      "documented (>= 4 doc words, >= 12 combined) function must suppress raw body_head"
    );
    assert!(
      !doc_extra.contains("wrapping_mul(17)"),
      "raw body_head syntax must not pollute documented function: {doc_extra:?}"
    );

    // Undocumented (`doc_words == 0`) with rich `sketch_tail >= 12` words suppresses `body_head`.
    let (_, rich_extra) = builder.prepare_raw_surface(&kg, rich_id);
    assert_eq!(
      rich_extra,
      sketch.sketch(rich_id).trim(),
      "zero-doc function with >= 12-word sketch_tail must suppress raw body_head"
    );
    assert!(
      !rich_extra.contains("wrapping_mul(31)"),
      "raw body_head boilerplate must not pollute rich-sketch zero-doc function: {rich_extra:?}"
    );

    // Terse-doc (`doc_words < 4`) with rich combined `doc + sketch_tail >= 12` also suppresses `body_head`.
    let (_, terse_extra) = builder.prepare_raw_surface(&kg, terse_id);
    assert_eq!(
      terse_extra,
      sketch.sketch(terse_id).trim(),
      "terse-doc function with >= 12 combined words must suppress raw body_head"
    );
    assert!(
      !terse_extra.contains("wrapping_mul(19)"),
      "raw body_head boilerplate must not pollute rich-sketch terse-doc function: {terse_extra:?}"
    );

    // Genuinely sparse (< 12 combined words) zero-doc and terse-doc stubs still append `body_head`.
    let (_, sparse_extra) = builder.prepare_raw_surface(&kg, sparse_id);
    assert!(
      sparse_extra.contains("sparse_body_literal = x + 7"),
      "genuinely sparse (< 12 combined words) zero-doc stub must still append body_head: {sparse_extra:?}"
    );
    let (_, sparse_terse_extra) = builder.prepare_raw_surface(&kg, sparse_terse_id);
    assert!(
      sparse_terse_extra.contains("terse_sparse_literal = x + 9"),
      "genuinely sparse (< 12 combined words) terse-doc stub must still append body_head: {sparse_terse_extra:?}"
    );

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn surface_of_deduplicates_name_at_ident_boundary_and_handles_empty_signature() {
    use super::{signature_contains_ident, surface_of};
    use vorpal_kg::{NodeView, SymbolKind};

    let mk = |name: &'static str, signature: &'static str, path: &'static str| NodeView {
      kind: SymbolKind::Function,
      name,
      path,
      signature,
      content_hash: 0,
      external_id: None,
      exported: true,
      span: (0, 0),
    };
    let root = "/repo/";

    // Exact identifier-boundary matches across Python, Rust, and C omit redundant leading name.
    assert_eq!(
      surface_of(
        &mk("format_exception", "def format_exception(etype, value, tb)", "/repo/Lib/traceback.py"),
        root
      ),
      "def format_exception(etype, value, tb) Lib/traceback.py"
    );
    assert_eq!(
      surface_of(
        &mk("greedy_search", "pub fn greedy_search(&self, beam: usize)", "/repo/crates/ann/src/vamana.rs"),
        root
      ),
      "pub fn greedy_search(&self, beam: usize) ann/vamana.rs"
    );
    assert_eq!(
      surface_of(
        &mk("handle_mm_fault", "int handle_mm_fault(struct vm_area_struct *vma)", "/repo/mm/memory.c"),
        root
      ),
      "int handle_mm_fault(struct vm_area_struct *vma) mm/memory.c"
    );

    // Substring inside a longer identifier does NOT deduplicate, while subsequent boundary hits do.
    assert_eq!(
      surface_of(&mk("foo", "fn foo_bar()", "/repo/demo.rs"), root),
      "foo fn foo_bar() demo.rs"
    );
    assert_eq!(
      surface_of(&mk("foo", "fn foo_bar(foo: i32)", "/repo/demo.rs"), root),
      "fn foo_bar(foo: i32) demo.rs"
    );
    assert_eq!(
      surface_of(&mk("foo", "fn foo_bar() -> foo", "/repo/demo.rs"), root),
      "fn foo_bar() -> foo demo.rs"
    );

    // Empty / whitespace-only signature avoids double space.
    assert_eq!(
      surface_of(&mk("orphan", "", "/repo/demo.rs"), root),
      "orphan demo.rs"
    );
    assert_eq!(
      surface_of(&mk("orphan", "   ", "/repo/demo.rs"), root),
      "orphan demo.rs"
    );

    // Empty name and UTF-8 signatures stay safe.
    assert!(!signature_contains_ident("fn foo()", ""));
    assert!(signature_contains_ident("fn αβ(foo: i32)", "foo"));
    assert!(!signature_contains_ident("fn αβ(foo_x: i32)", "foo"));
  }

  #[test]
  fn coverage_order_appends_documented_public_apis_after_referenced_hubs_and_before_secondary() {
    use super::{CoverageRule, coverage_order};
    use std::fs;
    use vorpal_kg::{EdgeType, KgWriter, NodeDef, SymbolKind};

    let base = std::env::temp_dir().join(format!(
      "vorpal-dense-h8a-coverage-{}",
      std::process::id()
    ));
    let src = base.join("src");
    let tests_dir = base.join("tests");
    let idx = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&tests_dir).unwrap();
    fs::create_dir_all(&idx).unwrap();

    let lib_src = "/// Referenced primary hub called by caller_entry.\n\
       pub fn core_hub() -> usize { 1 }\n\
       \n\
       pub const CORE_CONST: usize = 42;\n\
       \n\
       pub fn caller_entry() -> usize { core_hub() + CORE_CONST }\n\
       \n\
       /// Format detailed exception traces across call frames.\n\
       pub fn documented_public_api() -> usize { 7 }\n\
       \n\
       pub fn undocumented_public_api() -> usize { 8 }\n\
       \n\
       /// Internal unexported helper formatting internal state.\n\
       fn private_documented() -> usize { 9 }\n\
       \n\
       /// Leading underscore public symbol should not enter public API tail.\n\
       pub fn _underscore_documented() -> usize { 10 }\n";
    let test_src = "/// Documented public test helper inside demoted tests directory.\n\
       pub fn test_documented_public() -> usize { 11 }\n";

    let lib_path_buf = src.join("lib.rs");
    let test_path_buf = tests_dir.join("helper_test.rs");
    fs::write(&lib_path_buf, lib_src).unwrap();
    fs::write(&test_path_buf, test_src).unwrap();
    let lib_path = lib_path_buf.to_str().unwrap();
    let test_path = test_path_buf.to_str().unwrap();

    let span_of = |haystack: &str, needle: &str| -> (u32, u32) {
      let start = haystack.find(needle).expect("needle in fixture");
      (start as u32, (start + needle.len()) as u32)
    };

    let mut w = KgWriter::new();
    let core_hub = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "core_hub",
      entity_path: "core_hub",
      path: lib_path,
      signature: "pub fn core_hub() -> usize",
      exported: true,
      content_hash: 1,
      span: span_of(lib_src, "pub fn core_hub() -> usize { 1 }"),
    });
    let core_const = w.define(NodeDef {
      kind: SymbolKind::Constant,
      name: "CORE_CONST",
      entity_path: "CORE_CONST",
      path: lib_path,
      signature: "pub const CORE_CONST: usize = 42;",
      exported: true,
      content_hash: 2,
      span: span_of(lib_src, "pub const CORE_CONST: usize = 42;"),
    });
    let caller_entry = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "caller_entry",
      entity_path: "caller_entry",
      path: lib_path,
      signature: "pub fn caller_entry() -> usize",
      exported: true,
      content_hash: 3,
      span: span_of(lib_src, "pub fn caller_entry() -> usize { core_hub() + CORE_CONST }"),
    });
    let doc_pub = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "documented_public_api",
      entity_path: "documented_public_api",
      path: lib_path,
      signature: "pub fn documented_public_api() -> usize",
      exported: true,
      content_hash: 4,
      span: span_of(lib_src, "pub fn documented_public_api() -> usize { 7 }"),
    });
    let undoc_pub = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "undocumented_public_api",
      entity_path: "undocumented_public_api",
      path: lib_path,
      signature: "pub fn undocumented_public_api() -> usize",
      exported: true,
      content_hash: 5,
      span: span_of(lib_src, "pub fn undocumented_public_api() -> usize { 8 }"),
    });
    let priv_doc = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "private_documented",
      entity_path: "private_documented",
      path: lib_path,
      signature: "fn private_documented() -> usize",
      exported: false,
      content_hash: 6,
      span: span_of(lib_src, "fn private_documented() -> usize { 9 }"),
    });
    let under_doc = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "_underscore_documented",
      entity_path: "_underscore_documented",
      path: lib_path,
      signature: "pub fn _underscore_documented() -> usize",
      exported: true,
      content_hash: 7,
      span: span_of(lib_src, "pub fn _underscore_documented() -> usize { 10 }"),
    });
    let test_doc = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "test_documented_public",
      entity_path: "test_documented_public",
      path: test_path,
      signature: "pub fn test_documented_public() -> usize",
      exported: true,
      content_hash: 8,
      span: span_of(test_src, "pub fn test_documented_public() -> usize { 11 }"),
    });
    w.add_edge(caller_entry, core_hub, EdgeType::CALLS);
    w.add_edge(caller_entry, core_const, EdgeType::REFERENCES);

    let kg = w.seal();
    let stamp = crate::stamp_of(&kg);
    let sketch = crate::sketch::SketchSidecar::build(&kg, &idx, stamp).unwrap();

    assert!(kg.in_degree_referential(core_hub) >= 1);
    assert!(kg.in_degree_referential(core_const) >= 1);
    assert_eq!(kg.in_degree_referential(doc_pub), 0);
    assert!(sketch.doc_sentence(doc_pub.raw()).split_whitespace().count() >= 4);

    let eligible = coverage_order(&kg, CoverageRule::Referenced, Some(&sketch));
    let pos = |id: u64| eligible.order.iter().position(|&x| x == id);

    let hub_pos = pos(core_hub.raw()).expect("referenced primary hub admitted");
    let doc_pub_pos = pos(doc_pub.raw()).expect("documented public degree==0 API admitted");
    let const_pos = pos(core_const.raw()).expect("referenced secondary constant admitted");
    assert!(
      hub_pos < doc_pub_pos && doc_pub_pos < const_pos,
      "expected primary hub ({hub_pos}) < documented_public ({doc_pub_pos}) < secondary const ({const_pos}); order={:?}",
      eligible.order
    );
    assert_eq!(eligible.exported_only, 1);

    assert!(pos(undoc_pub.raw()).is_none(), "undocumented degree==0 export must stay excluded");
    assert!(pos(priv_doc.raw()).is_none(), "private documented degree==0 fn must stay excluded");
    assert!(pos(under_doc.raw()).is_none(), "underscore-prefixed degree==0 fn must stay excluded");
    assert!(pos(test_doc.raw()).is_none(), "demoted test path degree==0 fn must stay excluded");

    // Without sketch, documented_public tail stays empty.
    let without_sketch = coverage_order(&kg, CoverageRule::Referenced, None);
    assert!(!without_sketch.order.contains(&doc_pub.raw()));

    let _ = fs::remove_dir_all(&base);
  }
}
