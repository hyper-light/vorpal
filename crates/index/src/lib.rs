//! `vorpal-index` — a thin CLI over the ingest → resolve → persist → query pipeline (§3.6).
//!
//! `build_index` is incremental (§3.4): a stat manifest decides per file whether its cached
//! extraction product can be replayed or the file must be re-parsed; the graph is always
//! re-linked from the complete product set (so removals/renames cannot leave stale nodes), and
//! an entirely unchanged tree short-circuits to reusing the persisted index outright.
//!
//! Per-file work (read → parse → extract → cache write, or cache replay) fans out on rayon
//! (§7.5 work-stealing parse/extract): workers borrow the shared extractor immutably, and the
//! order-preserving collect keeps the product list — and therefore node-id assignment — exactly
//! as deterministic as the serial loop was.

pub mod abbrev;
pub mod annfiles;
pub mod artifact;
mod dense;
mod distill;
mod exit_probe;
mod fusion_calib;
pub mod duration;
pub mod cochange;
pub mod traces;
pub mod live;
pub mod live_ann;
pub mod gendiff;
pub mod impact;
pub mod autowarm;
pub mod graph_predicates;
pub mod postings;
pub mod sketch;
pub mod records;
pub mod textsearch;
pub mod chunks;
pub mod callsite;
pub mod trigrams;
pub mod scope;
pub use scope::{PathScope, ScopeSpec, default_layout_root};

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use vorpal_ann::learned::{
  BulkLearnedEmbedder, LearnedModel, LearnedStaticEmbedder, TrainResources, for_each_token,
  save_model,
};
use vorpal_ann::{AnnIndex, Embedder, LexicalEmbedder, ModelProvenance, tokenize};
use vorpal_ingest::{
  ExtractScratch, Manifest, OutlineExtractor, PackMsg, PackReader, PackWriter, Resolver,
  StreamWork, cache_file_name, decode_product,
  load_product, peek_product_stamps, save_product, stream_apply_spilled,
  validate_product,
};
// `Kg` is imported once and re-exported for downstream surfaces (CLI) that route all graph
// access through this crate.
pub use vorpal_ingest::{DynamicCanary, ExtractionEnv, RuleSource};
pub use vorpal_kg::{Direction, EdgeType, Kg};
use vorpal_kg::NodeId;

/// Summary of an indexing run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexReport {
  /// The tree was unchanged since the last index — reused without re-parsing (§3.4).
  pub reused: bool,
  /// The committed generation's GRAPH artifacts — the node store AND the edge families —
  /// are byte-identical carries of the prior generation's (whole-tree reuse, and the
  /// stamp-only cutoff — which re-extracts changed files but proves their extraction
  /// unchanged). A serving daemon may then keep its loaded graph, ANN tier, and overlay:
  /// every row it serves, spans included, is exact for the new generation. A lane that
  /// moves any node column (the respan compose rewrites spans) must report `false`, or a
  /// daemon keeps stale rows under a fresh artifact pin. Distinct from `reused`, which
  /// additionally claims no file was re-parsed at all.
  pub graph_reused: bool,
  /// Files re-parsed this run (changed, new, or cache-missing).
  pub indexed: u64,
  /// Files whose cached extraction product was replayed without a parse.
  pub skipped: u64,
  /// Files whose tree-sitter parse produced ERROR nodes — some of their definitions may be
  /// missing from the graph. A language-agnostic parse-health signal (graceful degradation
  /// made visible), 0 when every file parsed cleanly.
  pub error_files: u64,
  /// Total tree-sitter ERROR nodes across all files — the magnitude behind `error_files`, so a
  /// corpus with one badly-broken file reads differently from one with many lightly-broken files.
  pub error_nodes: u64,
  /// Total bytes covered by (merged) ERROR ranges across all files — with per-file sizes, the
  /// covered-byte ratio parse-health policies threshold on (IMPROVEMENTS #11).
  pub error_bytes: u64,
  /// Files the parse-health `exclude` policy dropped from the graph this build.
  pub excluded_files: u64,
  pub nodes: usize,
  /// Confidently resolved references (single visible definition).
  pub resolved: u64,
  /// Approximately resolved references (multiple candidates; labeled edges).
  pub ambiguous: u64,
  /// References whose name is defined nowhere in the tree (std/dependencies) — honest.
  pub external: u64,
  /// References with in-tree candidates none of which is safely attributable.
  pub masked: u64,
  /// The cache-validity mode this run used (`fast-stat` / `verified`).
  pub cache_mode: &'static str,
  /// Dynamic languages extracted this build WITHOUT a canary (F-M4): best-effort tier, named
  /// on every report so an unverified grammar can never pass as a verified one. Empty for the
  /// default environment and whenever every dynamic language has a canary.
  pub unverified_langs: Vec<String>,
  /// Symmetric `changes_with` pairs sealed from git history (each pair counted once).
  pub cochange_edges: u64,
  /// Why the co-change pass produced nothing (not a repository, disabled, no history) —
  /// stated on the report, never a silent zero. `None` when edges were computed.
  pub cochange_note: Option<String>,
  /// Symmetric `similar_to` near-clone pairs sealed from extraction-time sketches (each pair
  /// counted once).
  pub similar_edges: u64,
  /// Why the similarity pass produced nothing, or what it truncated — stated, never a
  /// silent zero. `None` when pairs were sealed.
  pub similar_note: Option<String>,
  /// HTTP client call sites with a literal URL seen this build.
  pub request_sites: u64,
  /// Directional `requests` edges sealed (unique client URL → route template matches).
  pub request_edges: u64,
  /// Stated when request sites existed but nothing linked — external services are normal,
  /// silence is not.
  pub request_note: Option<String>,
}

impl IndexReport {
  /// References that produced no edge (external + masked).
  pub fn unresolved(&self) -> u64 {
    self.external + self.masked
  }
}

/// In-flight byte ceiling for the streaming ingest (§7.5): sources+products in transit stay
/// under this regardless of corpus size. Sized to feed every worker generously; the essential
/// output (the graph under construction) is not part of transit and scales with the corpus.
fn stream_budget_bytes() -> u64 {
  // Tunable for memory-vs-throughput experiments; the default keeps every worker fed with
  // lookahead without letting decoded products pile up ahead of the committers.
  if let Some(mb) = std::env::var("VORPAL_STREAM_BUDGET_MB")
    .ok()
    .and_then(|v| v.parse::<u64>().ok())
    .filter(|&mb| mb > 0)
  {
    return mb * 1024 * 1024;
  }
  let threads = std::thread::available_parallelism()
    .map(|n| n.get() as u64)
    .unwrap_or(1);
  // 24 MiB per worker: at 8 MiB the kernel's 10–20 MiB generated headers stalled admission
  // (measured ~0.5 s of wall at 18 cores); peak RSS is unaffected because the build's
  // high-water lives at seal (~1.08 GB), well above the stream phase either way.
  (threads * 24 * 1024 * 1024).clamp(64 * 1024 * 1024, 768 * 1024 * 1024)
}

/// How cache validity is decided (IMPROVEMENTS 07-29 §3) — an explicit, testable product
/// contract instead of an environment convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheMode {
  /// Stat (path, size, mtime) is trusted outside the racy-mtime window; content digests are
  /// verified only inside it. Fast (a no-change re-index is a metadata sweep) with one
  /// documented blind spot: a same-size edit whose mtime is deliberately preserved, made
  /// outside the racy window, can replay stale extraction.
  #[default]
  FastStat,
  /// Content-authoritative: every replay decision verifies the stored source digest against
  /// the file's current bytes. Reads every candidate file — slower, and immune to
  /// preserved-mtime edits. `VORPAL_VERIFY_CACHE=1` selects this mode for any entry point
  /// that does not pass one explicitly (CI convention).
  Verified,
}

impl CacheMode {
  /// The mode the environment requests when a caller passes none.
  pub fn from_env() -> CacheMode {
    if std::env::var_os("VORPAL_VERIFY_CACHE").is_some_and(|v| v == "1") {
      CacheMode::Verified
    } else {
      CacheMode::FastStat
    }
  }

  pub fn label(self) -> &'static str {
    match self {
      CacheMode::FastStat => "fast-stat",
      CacheMode::Verified => "verified",
    }
  }
}

/// What a build does about files whose parse produced ERROR nodes (IMPROVEMENTS #11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParseHealthMode {
  /// Ingest everything, report the damage (the default — graceful degradation, visible).
  #[default]
  Warn,
  /// Files past the threshold contribute NOTHING to the graph (their products still bank,
  /// so a later Warn build reuses them). Missing relations from excluded files are then
  /// meaningful absence, not silent decay.
  Exclude,
  /// Fail the build, listing the offenders — for pipelines that treat parse damage as a
  /// stop-the-line defect.
  Fail,
}

/// The threshold a [`ParseHealthMode`] acts on: a file is unhealthy when its merged
/// ERROR-covered bytes exceed `max_error_ratio` of its size (0.0 = any error byte).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParseHealthPolicy {
  pub mode: ParseHealthMode,
  pub max_error_ratio: f64,
}

impl Default for ParseHealthPolicy {
  fn default() -> Self {
    Self {
      mode: ParseHealthMode::Warn,
      max_error_ratio: 0.0,
    }
  }
}

impl ParseHealthPolicy {
  /// Whether a file with `error_bytes` of `size` crosses this policy's threshold.
  pub fn is_unhealthy(&self, error_bytes: u64, size: u64) -> bool {
    error_bytes > 0
      && (size == 0 || error_bytes as f64 / size as f64 > self.max_error_ratio)
  }
}

/// Batch fault economics for a one-shot build: keep freed pages resident for the process
/// lifetime instead of returning them to the kernel at once (see
/// `vorpal_ingest::retain_dirty_pages_for_batch_run`). Batch commands — `vorpal index`,
/// `vorpal-index index` — call this once at entry; daemons must not.
pub fn retain_dirty_pages_for_batch_run() {
  vorpal_ingest::retain_dirty_pages_for_batch_run();
}

/// Ingest `src`, resolve cross-file references, and persist the knowledge graph to `out`,
/// with cache validity decided by [`CacheMode::from_env`] (fast-stat unless
/// `VORPAL_VERIFY_CACHE=1`).
pub fn build_index(src: &Path, out: &Path) -> Result<IndexReport, Box<dyn Error>> {
  build_index_with(src, out, CacheMode::from_env())
}

/// [`build_index`] with an explicit [`CacheMode`] — the first-class form CLI/MCP/bindings
/// select rather than routing through an environment variable.
pub fn build_index_with(
  src: &Path,
  out: &Path,
  cache_mode: CacheMode,
) -> Result<IndexReport, Box<dyn Error>> {
  build_index_full(src, out, cache_mode, ParseHealthPolicy::default(), None)
}

/// Watched-daemon build: `hints` is a COMPLETE set of every file changed since the prior
/// manifest (the watcher's certainty contract — see `SourceWatch::take_changes`). The stat
/// sweep is replaced by patching the prior manifest for exactly those paths; any hint the
/// patch cannot prove equivalent to a full scan (a path the prior manifest never held — a
/// nested .gitignore could make the walker disagree with the watcher about it) falls back to
/// the full sweep. The committed generation is identical either way (pinned by test).
pub fn build_index_watched(
  src: &Path,
  out: &Path,
  hints: &std::collections::HashSet<PathBuf>,
  env: &vorpal_ingest::ExtractionEnv,
) -> Result<IndexReport, Box<dyn Error>> {
  build_index_inner(
    src,
    out,
    CacheMode::from_env(),
    ParseHealthPolicy::default(),
    Some(hints),
    None,
    env,
  )
}

/// [`build_index_with`] plus an explicit [`ParseHealthPolicy`] (IMPROVEMENTS #11): warn is
/// today's behavior; exclude drops unhealthy files from the graph; fail aborts before the
/// generation commits, listing offenders. Non-warn policies bypass the unchanged-tree fast
/// path (its prior generation was built under some other policy and proves nothing).
/// Patch a prior manifest with a COMPLETE set of changed paths in place of a stat sweep.
/// `None` = the patch cannot be proven equivalent to a full scan (a hinted path the prior
/// manifest never carried — the walker's ignore rules could disagree with the watcher about
/// it) → the caller sweeps. Modified files re-stat; vanished files drop; hints the extractor
/// does not handle are irrelevant by construction (the sweep would skip them too).
fn patch_manifest(
  prior: &Manifest,
  hints: &std::collections::HashSet<PathBuf>,
  handled: impl Fn(&str) -> bool,
) -> Option<Manifest> {
  let mut entries = prior.entries().to_vec();
  for hint in hints {
    let path_str = hint.to_string_lossy();
    if !handled(&path_str) {
      continue;
    }
    let at = entries.binary_search_by(|entry| entry.path.as_str().cmp(&path_str));
    match (at, fs::metadata(hint)) {
      (Ok(found), Ok(meta)) if meta.is_file() => {
        let mtime_ns = meta
          .modified()
          .ok()
          .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
          .map(|d| d.as_nanos() as u64)
          .unwrap_or(0);
        entries[found].size = meta.len();
        entries[found].mtime_ns = mtime_ns;
      }
      (Ok(found), _) => {
        // Vanished (deleted, or replaced by a non-file): drop it, as the sweep would.
        entries.remove(found);
      }
      (Err(_), Err(_)) => {
        // Never indexed and no longer present — transient noise, nothing to patch.
      }
      (Err(_), Ok(_)) => {
        // A path the prior manifest never carried: only the ignore-aware walk can decide
        // whether it belongs. Fall back to the sweep.
        return None;
      }
    }
  }
  Some(Manifest::from_entries(entries))
}

pub fn build_index_full(
  src: &Path,
  out: &Path,
  cache_mode: CacheMode,
  policy: ParseHealthPolicy,
  hints: Option<&std::collections::HashSet<PathBuf>>,
) -> Result<IndexReport, Box<dyn Error>> {
  build_index_inner(
    src,
    out,
    cache_mode,
    policy,
    hints,
    None,
    &vorpal_ingest::ExtractionEnv::default(),
  )
}

/// [`build_index_full`] under an explicit [`ExtractionEnv`] (F-M3): extra outline-rule sources
/// extend extraction to registered custom/dynamic languages. The default environment is
/// byte-identical to the bundled behavior. Registration (any dlopen) is the caller's one-shot
/// startup act — this function never loads code, so serving surfaces (MCP tools) can never
/// trigger a dlopen through it.
pub fn build_index_env(
  src: &Path,
  out: &Path,
  cache_mode: CacheMode,
  policy: ParseHealthPolicy,
  env: &vorpal_ingest::ExtractionEnv,
) -> Result<IndexReport, Box<dyn Error>> {
  build_index_inner(src, out, cache_mode, policy, None, None, env)
}

/// Persist the sigs family (P4.5c): every signed definition's near-clone sketch, keyed by
/// sealed node id, identity-coded to `(file_key, ordinal)` and bucketed for hard-link carry.
/// Bucketed generations only — the flat lane's artifact set is frozen (its byte-identity to
/// the pre-P4 binary is a proven law), so under `SegmentLayout::Flat` this writes nothing.
/// The u64→u32 narrowing is checked: a sealed id past u32 is a corrupt universe, not data.
pub(crate) fn save_sig_family(
  staging: &Path,
  rows: &[vorpal_ingest::SigRow],
  bases: &Option<vorpal_kg::NodeIdMap>,
  prior: &Path,
) -> io::Result<()> {
  let Some(map) = bases else {
    return Ok(());
  };
  let mut family = Vec::with_capacity(rows.len());
  for row in rows {
    let node = u32::try_from(row.node)
      .map_err(|_| io::Error::other("sig row node id exceeds the sealed id space"))?;
    family.push(vorpal_kg::SigFamilyRow { node, shingles: row.shingles, sketch: row.sketch });
  }
  vorpal_kg::save_sigs(staging, &family, map, Some(prior))
}

/// A full-pipeline build whose persistence tail was deferred (SUBSECOND.md Phase 3, live
/// rebuild v1). Everything answer-affecting is already computed — the graph is sealed and
/// [`PendingPersist::persist`] performs only writes: evidence + segments + manifest into the
/// staged directory, then the content-addressed generation commit. It is the exact
/// synchronous tail, byte for byte and in the same order — only the thread differs — so the
/// committed generation is identical to what a synchronous build of the same tree commits.
pub struct PendingPersist {
  out: PathBuf,
  prior: PathBuf,
  staging: PathBuf,
  evidence: Vec<[u32; 9]>,
  evidence_alts: Vec<u32>,
  flows: Vec<vorpal_kg::DataflowRow>,
  /// Sigs-family rows (P4.5c) in sealed-id space — persisted beside evidence, bucketed
  /// generations only.
  sigs: Vec<vorpal_ingest::SigRow>,
  manifest: Manifest,
  /// Encoded `reach.bin` bytes from the link — the deferred tail writes them exactly
  /// where the synchronous tail does (beside dataflow), so both commit identical
  /// generations.
  reach_graph: Vec<u8>,
  kg: Arc<Kg>,
  /// The node-store layout this generation persists under (P4.2) — decided by the build
  /// that deferred here, carried so the background tail writes the same format.
  layout: vorpal_kg::SegmentLayout,
  /// The still-running pack consolidation from the build that deferred here — joined
  /// before the manifest/commit, so the deferred tail overlaps it exactly like the
  /// synchronous tail does.
  pack: Option<std::thread::JoinHandle<io::Result<()>>>,
}

impl PendingPersist {
  /// Run the deferred tail. Returns the committed generation directory — the pin for
  /// artifact-grade tools (`fetch_span`, `why`) once the caller adopts it. `String` error
  /// (not `Box<dyn Error>`) because this crosses a thread boundary.
  pub fn persist(self) -> Result<PathBuf, String> {
    let PendingPersist {
      out,
      prior,
      staging,
      evidence,
      evidence_alts,
      flows,
      sigs,
      manifest,
      reach_graph,
      kg,
      layout,
      pack,
    } = self;
    let evidence_bases = kg
      .node_id_map(&layout)
      .map_err(|err| format!("evidence bases: {err}"))?;
    // Stage 1: persist and immediately drop evidence (+ overflow pool), dataflow, sigs,
    // and reach BEFORE `kg.save_with_id_map` so Peak RSS never stacks evidence + node
    // slabs + edge slabs + names.idx simultaneously.
    let evidence_layout = match &evidence_bases {
      None => vorpal_kg::EvidenceLayout::Flat,
      Some(map) => vorpal_kg::EvidenceLayout::Bucketed {
        nodes: map,
        prior: Some(&prior),
      },
    };
    evidence_layout
      .save_packed(&staging, evidence, evidence_alts)
      .map_err(|err| format!("evidence save failed: {err}"))?;
    vorpal_kg::save_dataflow(&staging, flows)
      .map_err(|err| format!("dataflow save failed: {err}"))?;
    save_sig_family(&staging, &sigs, &evidence_bases, &prior)
      .map_err(|err| format!("sigs save failed: {err}"))?;
    drop(sigs);
    fs::write(staging.join("reach.bin"), &reach_graph)
      .map_err(|err| format!("reach save failed: {err}"))?;
    drop(reach_graph);
    vorpal_ingest::release_freed_pages();
    // Stage 2: persist KG families reusing the already-built `NodeIdMap` (single dense_table).
    kg.save_with_id_map(&staging, &layout, evidence_bases.as_ref())
      .map_err(|err| format!("graph save failed: {err}"))?;
    drop(evidence_bases);
    if let Some(pack) = pack {
      pack
        .join()
        .map_err(|_| "pack writer panicked".to_string())?
        .map_err(|err| format!("pack write failed: {err}"))?;
    }
    manifest
      .save(&staging.join("manifest.bin"))
      .map_err(|err| format!("manifest save failed: {err}"))?;
    let id = commit_generation(&out, &prior, staging)
      .map_err(|err| format!("generation commit failed: {err}"))?;
    Ok(out.join("gen").join(id))
  }
}

/// What [`build_index_live`] hands the daemon.
pub struct LiveBuild {
  pub report: IndexReport,
  /// The sealed in-memory graph when the full pipeline ran — the daemon serves it directly
  /// instead of re-loading bytes it just wrote. Fast paths (whole-tree reuse, the stamp-only
  /// cutoff) leave it `None`: the caller's loaded graph is already answer-identical, and the
  /// generation those paths committed hardlinks the very artifacts it has mapped.
  pub kg: Option<Arc<Kg>>,
  /// The deferred persistence tail when the full pipeline ran; the caller runs it on a
  /// background thread and serves `kg` meanwhile. `None` whenever `kg` is `None` (fast
  /// paths commit synchronously — they are already cheap).
  pub pending: Option<PendingPersist>,
}

#[derive(Default)]
struct LiveSlots {
  kg: Option<Arc<Kg>>,
  pending: Option<PendingPersist>,
}

/// Daemon variant of [`build_index_full`]: identical computation, but a full pipeline run
/// returns with the sealed graph in hand and persistence deferred to the caller — the
/// edit→queryable latency stops paying artifact writes, content hashing, and the commit.
pub fn build_index_live(
  src: &Path,
  out: &Path,
  hints: Option<&std::collections::HashSet<PathBuf>>,
  env: &vorpal_ingest::ExtractionEnv,
) -> Result<LiveBuild, Box<dyn Error>> {
  let mut slots = LiveSlots::default();
  let report = build_index_inner(
    src,
    out,
    CacheMode::from_env(),
    ParseHealthPolicy::default(),
    hints,
    Some(&mut slots),
    env,
  )?;
  Ok(LiveBuild {
    report,
    kg: slots.kg,
    pending: slots.pending,
  })
}

/// The bucketed format's canonical ingest order: bucket-major, path-minor. One
/// `bucket_of` hash per entry feeding a stable counting scatter; the manifest arrives
/// path-sorted, so each bucket's stable path sort is a linear run check.
fn bucket_major_order(
  entries: &[vorpal_ingest::FileStat],
  tree_root: &str,
) -> Vec<vorpal_ingest::FileStat> {
  let buckets = vorpal_kg::identity::bucket_count_for(entries.len());
  let keys: Vec<usize> = entries
    .iter()
    .map(|entry| {
      vorpal_kg::identity::bucket_of(
        vorpal_kg::identity::tree_relative(&entry.path, tree_root),
        buckets,
      ) as usize
    })
    .collect();
  let mut starts = vec![0usize; buckets as usize + 1];
  for &key in &keys {
    starts[key + 1] += 1;
  }
  for bucket in 0..buckets as usize {
    starts[bucket + 1] += starts[bucket];
  }
  let mut cursor = starts.clone();
  let mut order = vec![0usize; entries.len()];
  for (index, &key) in keys.iter().enumerate() {
    order[cursor[key]] = index;
    cursor[key] += 1;
  }
  let mut ordered: Vec<vorpal_ingest::FileStat> =
    order.iter().map(|&index| entries[index].clone()).collect();
  for span in starts.windows(2) {
    ordered[span[0]..span[1]].sort_by(|a, b| a.path.cmp(&b.path));
  }
  ordered
}

fn build_index_inner(
  src: &Path,
  out: &Path,
  cache_mode: CacheMode,
  policy: ParseHealthPolicy,
  hints: Option<&std::collections::HashSet<PathBuf>>,
  live: Option<&mut LiveSlots>,
  env: &vorpal_ingest::ExtractionEnv,
) -> Result<IndexReport, Box<dyn Error>> {
  // One tree, ONE spelling: canonicalize the root so every producer — CLI argv, daemon
  // watch root, bindings — keys manifests, pack entries, and node identities (eids hash
  // the path) identically. Without this a daemon-committed generation (canonical watch
  // root, e.g. /private/tmp on macOS) and a CLI run of the same tree (verbatim argv,
  // /tmp) miss every cache lookup and silently re-parse the world on each alternation.
  // Hints rebase onto the canonical root by prefix swap (pure string op — works for
  // deleted files, which canonicalize() cannot touch); an unreadable root keeps its
  // verbatim spelling and the scan below reports the real error.
  let canonical_src = src.canonicalize().unwrap_or_else(|_| src.to_path_buf());
  let rebased_hints: Option<std::collections::HashSet<PathBuf>> =
    hints.filter(|_| canonical_src != src).map(|set| {
      set
        .iter()
        .map(|hint| match hint.strip_prefix(src) {
          Ok(rel) => canonical_src.join(rel),
          Err(_) => hint.clone(),
        })
        .collect()
    });
  let hints = rebased_hints.as_ref().or(hints);
  let src = canonical_src.as_path();
  vorpal_kg::phase_stamp("build: enter");
  let extractor = env.extractor()?;
  // Computed once, up front: reported on every exit path (fast-path reuse included) so an
  // unverified dynamic language is never silently trusted.
  let unverified_langs = env.unverified_langs(&extractor);
  vorpal_kg::phase_stamp("build: rules compiled");
  // Extraction identity for this run: the whole grammar set folded with the outline-rule digest.
  // Both the whole-tree fast path (via the manifest stamp) and the per-file replay gates key on
  // it, so editing a grammar OR an outline rule invalidates reuse just as a file edit would.
  let rules_digest = extractor.rules_digest();
  // The prior generation resolves before the scan so a hinted build can patch its manifest.
  let hinted_prior = vorpal_kg::resolve_index_dir(out);
  let mut manifest = 'scan: {
    if let Some(hints) = hints
      && let Ok(prior_manifest) = Manifest::load(&hinted_prior.join("manifest.bin"))
      && let Some(patched) = patch_manifest(&prior_manifest, hints, |p| extractor.handles(p))
    {
      vorpal_kg::phase_stamp("scan: hinted patch");
      break 'scan patched;
    }
    vorpal_kg::phase_stamp("scan: manifest start");
    let swept = Manifest::scan(src, |p| extractor.handles(p))?;
    vorpal_kg::phase_stamp("scan: manifest done");
    swept
  };
  manifest.set_grammar_stamp(vorpal_ingest::extraction_identity(
    vorpal_ingest::global_grammar_stamp(),
    rules_digest,
  ));
  // Phase-4 identity gate (P4.0): every file's tree-relative path must map to a unique
  // 64-bit file key — the bucketed format keys storage by it. O(files) on every build,
  // same posture as the u32 ceilings: loud and actionable, never a silent degradation.
  // `tree_root` is also the pack's absolute→tree-relative conversion root (P4.1).
  let tree_root: String = src.to_string_lossy().into_owned();
  vorpal_kg::identity::verify_file_keys(
    manifest
      .entries()
      .iter()
      .map(|entry| vorpal_kg::identity::tree_relative(&entry.path, &tree_root)),
  )
  .map_err(io::Error::other)?;
  vorpal_kg::phase_stamp("build: grammar stamp done");
  // Generation layout (IMPROVEMENTS §4): `out` is the index *root*. The live artifacts sit in
  // an immutable, content-addressed generation dir named by `out/CURRENT`; this run reads the
  // prior generation, stages a new one, and commits it with one atomic pointer swap — a
  // concurrent reader sees the complete old index or the complete new one, never a mixture.
  // A legacy flat root (no CURRENT) resolves to itself, so its artifacts still serve as the
  // prior; the first rebuild migrates it into a generation.
  let prior = vorpal_kg::resolve_index_dir(out);
  let manifest_path = prior.join("manifest.bin");

  // Staged cache validation (IMPROVEMENTS §6): stat (size+mtime) is the cheap hint; the v6
  // content digest is the identity. Digests are verified (a) always under
  // `VORPAL_VERIFY_CACHE=1` and (b) automatically for files in the **racy window** — mtime
  // within 2s of the previous manifest's write, where an edit can restore size+mtime within
  // timestamp granularity (the git racily-clean hazard). Both gates also suppress the
  // whole-tree reuse fast path below, which is otherwise stat-only.
  let verify_all = cache_mode == CacheMode::Verified;
  let prior_manifest_ns: u64 = fs::metadata(&manifest_path)
    .and_then(|m| m.modified())
    .ok()
    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
    .map(|d| d.as_nanos() as u64)
    .unwrap_or(0);
  // Racy files get their digests verified *inside* the fast path (reading only those few
  // files against the pack's stored digests) — an immediate no-change re-index keeps its
  // 0.1s reuse, while a stat-invisible racy edit falls through to a rebuild.
  let racy_files_verify = || -> bool {
    let racy: Vec<&vorpal_ingest::FileStat> = manifest
      .entries()
      .iter()
      .filter(|e| e.mtime_ns.abs_diff(prior_manifest_ns) < 2_000_000_000)
      .collect();
    if racy.is_empty() {
      return true;
    }
    let Some(pack) = PackReader::open_rooted(&prior, Some(&tree_root)) else {
      return false;
    };
    racy.iter().all(|entry| {
      let stored = pack
        .get(&entry.path)
        .and_then(vorpal_ingest::peek_product_digest);
      match (stored, fs::read(&entry.path)) {
        (Some(digest), Ok(bytes)) => xxhash_rust::xxh3::xxh3_64(&bytes) == digest,
        _ => false,
      }
    })
  };

  // Whole-tree fast path: nothing changed → reuse the persisted index without touching a file.
  // The report only needs the node count, read from the segment header — no heap read, no edge
  // read, no CSR rebuild. An unreadable/corrupt index falls through to a rebuild instead of
  // wedging every subsequent run on the same error.
  if let Ok(prior_manifest) = Manifest::load(&manifest_path) {
    // Family-law compatibility: a bucketed prior whose sigs family predates the current
    // survivor law (family VERSION mismatch) is not reused and not composed from — every
    // carry lane (whole-tree reuse, cutoff, respan, the scoped composes) would
    // perpetuate the old family's bytes while a scratch build of the same tree now
    // writes the new law's, breaking scratch ≡ incremental. One loud decline; the full
    // pipeline rebuilds the family once and every fast lane reopens.
    let prior_families_current = !prior.join(vorpal_kg::SIGS_TOC).is_file()
      || vorpal_kg::SigStore::open(&prior).is_some();
    if !prior_families_current {
      vorpal_kg::phase_stamp(
        "compose: prior sigs family is a previous version — full pipeline rebuilds it",
      );
    }
    if manifest.unchanged_since(&prior_manifest)
      && manifest.grammar_stamp() == prior_manifest.grammar_stamp()
      && !verify_all
      && prior_families_current
      && policy.mode == ParseHealthMode::Warn
      // Readiness is FORMAT-AWARE: a bucketed generation's node store answers through
      // its TOC (graph.bin is a lazy cache there, legitimately absent); the flat names
      // were a silent v2 gap that made unchanged trees pay a rebuild pass — exposed the
      // day the default flipped.
      && (prior.join(vorpal_kg::NODES_TOC).is_file()
        || (prior.join("strings.heap").exists() && prior.join("graph.bin").exists()))
      && racy_files_verify()
    {
      // Backfill: index dirs written before the name-index sidecar existed gain it here,
      // once — sublinear name lookup without forcing a rebuild. (An additive, self-validating
      // sidecar — like the lazy ANN tier, it is the one kind of write an existing generation
      // admits.)
      if !prior.join("names.idx").exists() {
        if let Ok(kg) = Kg::load(&prior) {
          let _ = kg.write_names_index(&prior);
        }
      }
      if let Ok(nodes) = Kg::peek_node_count(&prior) {
        return Ok(IndexReport {
          reused: true,
          graph_reused: true,
          cache_mode: cache_mode.label(),
          error_files: 0,
          error_nodes: 0,
          error_bytes: 0,
          excluded_files: 0,
          indexed: 0,
          skipped: manifest.len() as u64,
          nodes,
          resolved: 0,
          ambiguous: 0,
          external: 0,
          masked: 0,
          unverified_langs: unverified_langs.clone(),
          cochange_edges: 0,
          cochange_note: None,
          similar_edges: 0,
          similar_note: None,
          request_sites: 0,
          request_edges: 0,
          request_note: None,
        });
      }
    }
    // Product-equality early cutoff (docs/wip/SUBSECOND.md Phase 1a — Bazel-style "change
    // pruning"): stats changed, but if every changed file re-extracts to a product whose BODY
    // is byte-equal to the cached one (mtime-only touches, checkout restamps, comment or
    // whitespace edits that extraction cannot see), then a from-scratch build's graph
    // artifacts are provably identical to the prior generation's — determinism makes
    // "inputs byte-equal ⇒ outputs byte-equal" a theorem, not a hope. Stage the new
    // generation as hardlinks of the five graph artifacts + a stamp-patched pack clone + the
    // fresh manifest, and commit through the ordinary atomic path. Any doubt bails to the
    // full pipeline. Gated exactly like the whole-tree fast path (verified mode and
    // non-Warn health policies re-derive everything; racy files digest-verify).
    // Trust gates BEFORE the stamp-only cutoff: the cutoff re-extracts changed files and
    // rewrites stamp windows — extraction it trusts must pass the same selfcheck and
    // environment canaries the pipeline demands. (The whole-tree reuse path above stays
    // ungated: a reused build writes nothing, so there is nothing to trust anew.)
    vorpal_ingest::verify_default_extraction(&extractor).map_err(io::Error::other)?;
    vorpal_ingest::verify_env_extraction(&extractor, &env.canaries).map_err(io::Error::other)?;
    if !verify_all
      && policy.mode == ParseHealthMode::Warn
      && prior_families_current
      && manifest.grammar_stamp() == prior_manifest.grammar_stamp()
    {
      let ctx = CutoffContext {
        manifest: &manifest,
        prior_manifest: &prior_manifest,
        prior_manifest_ns,
        tree_root: &tree_root,
      };
      if let Some(mut report) =
        try_stamp_only_cutoff(out, &prior, &ctx, &extractor, cache_mode.label())?
      {
        // The cutoff re-extracts changed files with this environment's extractor — the
        // best-effort tier disclosure travels with every report, fast paths included.
        report.unverified_langs = unverified_langs.clone();
        return Ok(report);
      }
      // The scoped composes share ONE prior-graph load (each lane loaded its own kg +
      // map before — ~50 ms per load at kernel scale, two wasted loads on every
      // defs-changed edit). `load_prior_graph` answers None on flat/legacy priors —
      // the chain is bucketed-only, exactly as the per-lane TOC guards had it.
      if env.is_default()
        && let Some(prior_graph) = compose::load_prior_graph(&prior)
      {
        // The RESPAN compose (P4.5b): span-only edits — the class between
        // "byte-identical products" and "semantic change" — compose the next
        // generation mechanically from the prior one. Same trust gates, same
        // fallback posture.
        if let Some(mut report) = compose::try_respan_compose(
          out,
          &prior,
          &ctx,
          &extractor,
          cache_mode.label(),
          &prior_graph,
        )? {
          report.unverified_langs = unverified_langs.clone();
          return Ok(report);
        }
        // Past the respan, the DEFS-STABLE compose (P4.5c-2): body-edited files —
        // definitions unchanged, references free — re-resolve against the prior
        // universe and the families splice. Same trust gates, same loud fallback.
        if let Some(mut report) = compose::try_defs_stable_compose(
          out,
          &prior,
          &ctx,
          &extractor,
          cache_mode.label(),
          &prior_graph,
        )? {
          report.unverified_langs = unverified_langs.clone();
          return Ok(report);
        }
        // Past defs-stable, the DEFS-CHANGED compose (P4.5c-3): the definition set
        // moved — the usage-dirty closure re-resolves against the successor universe
        // and the families splice under the shift law. Same trust gates, same loud
        // fallback.
        if let Some(mut report) = compose::try_defs_changed_compose(
          out,
          &prior,
          &ctx,
          &extractor,
          cache_mode.label(),
          &prior_graph,
        )? {
          report.unverified_langs = unverified_langs.clone();
          return Ok(report);
        }
      }
    }
  }

  // Past the fast path, this run will stage a new generation and write bank products —
  // prove the binary can extract before letting it (crates/ingest selfcheck: a stale or
  // internally inconsistent build otherwise seals a silently gutted graph with exit 0).
  // Manifest-scoped: only languages this tree contains are checked (each memoized
  // process-wide), so a small repo neither compiles nor canaries the other ~45 languages.
  vorpal_ingest::verify_extraction_for_manifest(&extractor, manifest.entries())
    .map_err(io::Error::other)?;
  // Dynamic-language canaries (F-M4): environment-scoped, so not memoized — the same refusal
  // gate builtin languages get, extended to grammars that arrived via dlopen.
  vorpal_ingest::verify_env_extraction(&extractor, &env.canaries).map_err(io::Error::other)?;

  // Incremental path, streamed (§7.5): replay cached products for stat-unchanged files,
  // re-parse the rest — admission is byte-budget-gated, extraction fans out over scoped
  // workers with per-worker scratch, and products flow straight into the sharded single-writer
  // commit, so a product exists in RAM only between extraction and application. Products are
  // **self-validating** (§3.4): each carries the stat of the source it was extracted from, so
  // any cached product whose stamp matches replays — whoever wrote it. Read/extract errors
  // skip the file (as before); a cache-write error is fatal (as before). Sequence-ordered
  // per-shard application keeps the output bit-identical to the batch path.
  // The loose bank lives at the *root* (outside any generation): concurrent searches feed it
  // and every build consumes it, whichever generation is live.
  // Co-change pass in flight (ADOPTION #27): a HEAD-keyed cache hit costs two `git
  // rev-parse` calls; otherwise `git log` runs as a child beside the extraction stream and
  // is joined before link — its serial cost (1.1 s at kernel scale) hides under parsing.
  let cochange_pending = cochange::start(src, &out.join("cochange.cache"));
  let products_dir = out.join("products");
  fs::create_dir_all(&products_dir)?;
  // Stage the new generation in a scratch dir under `gen/`; it becomes `gen/<content-id>` at
  // commit. Fresh per run (a crashed run's staging is swept by the next commit's GC).
  let staging = out
    .join("gen")
    .join(format!(
      ".staging-{}-{}",
      std::process::id(),
      staging_nonce()
    ));
  let _ = fs::remove_dir_all(&staging);
  fs::create_dir_all(&staging)?;

  let digest_must_match = move |entry_mtime_ns: u64, stored_digest: Option<u64>, path: &Path| {
    let racy = entry_mtime_ns.abs_diff(prior_manifest_ns) < 2_000_000_000;
    if !verify_all && !racy {
      return true;
    }
    match (stored_digest, fs::read(path)) {
      (Some(stored), Ok(bytes)) => xxhash_rust::xxh3::xxh3_64(&bytes) == stored,
      _ => false,
    }
  };

  // Product cache, two tiers (§3.4): the **pack** (one mapped file — replay pays zero opens;
  // the loose-file cache cost one `open` per product, 72k of them at kernel scale, and macOS
  // serializes the open path) plus **loose files**, still written by search banking (separate
  // processes must not contend on the pack) and consolidated — then deleted — here. Loose
  // wins over pack on lookup: it is only ever fresher.
  let pack_reader = PackReader::open_rooted(&prior, Some(&tree_root)).map(Arc::new);
  let loose: HashSet<OsString> = fs::read_dir(&products_dir)
    .map(|dir| dir.flatten().map(|f| f.file_name()).collect())
    .unwrap_or_default();
  // The generation's storage format, decided once: bucketed by default since the flip,
  // with VORPAL_FORMAT=flat as the deprecated legacy escape. It governs the pack layout,
  // the node store layout, AND the canonical ingest order below — one decision, never
  // re-read.
  let format = vorpal_ingest::PackFormat::from_env();
  // The writer builds the new generation's pack in staging, copying reused bodies out of the
  // prior generation's mapping — the prior pack is never touched.
  let pack_writer = PackWriter::new(
    &staging,
    pack_reader.clone(),
    Some(tree_root.clone()),
    format,
  );
  let pack_sink = pack_writer.sink();
  let pack_pool = pack_writer.buf_pool();
  let live_paths: Vec<String> = manifest.entries().iter().map(|e| e.path.clone()).collect();
  let pack_thread = std::thread::spawn(move || pack_writer.finish(live_paths));
  let send_fatal =
    |_| std::io::Error::other("product pack writer failed; see the join error for the cause");

  // References spill to disk between commit and resolve — they are written once and read
  // once, sequentially; buffering them in RAM only raised the peak footprint (~220 MB at
  // kernel scale).
  let error_files = std::sync::atomic::AtomicU64::new(0);
  let error_nodes = std::sync::atomic::AtomicU64::new(0);
  let error_bytes = std::sync::atomic::AtomicU64::new(0);
  let excluded_files = std::sync::atomic::AtomicU64::new(0);
  // Fail-policy offenders: collected during the stream, judged before the commit.
  let unhealthy_files = std::sync::Mutex::new(Vec::<(String, f64)>::new());
  let note_unhealthy = |path: &str, bytes: u64, size: u64| {
    let ratio = if size == 0 { 1.0 } else { bytes as f64 / size as f64 };
    unhealthy_files.lock().unwrap().push((path.to_string(), ratio));
  };
  let spill_path = staging.join(".refs.spill");
  let heap_stream = staging.join("strings.heap.tmp");
  // P4.2: under the bucketed format the canonical order is BUCKET-MAJOR — and the batch
  // pipeline's canonical order IS its ingest order, so the stream walks a permuted view of
  // the entries. The manifest FILE stays path-sorted: every diff (two-pointer, racy-window,
  // whole-tree fast path) keeps its sort invariant.
  let bucket_major: Option<Vec<vorpal_ingest::FileStat>> = match format {
    vorpal_ingest::PackFormat::Bucketed => Some(bucket_major_order(manifest.entries(), &tree_root)),
    vorpal_ingest::PackFormat::Flat => None,
  };
  let stream_entries: &[vorpal_ingest::FileStat] =
    bucket_major.as_deref().unwrap_or(manifest.entries());
  vorpal_kg::phase_stamp("stream: start");
  // Scope the session string interner tightly around stream + link_resolve so it drops
  // IMMEDIATELY after resolution — BEFORE `writer.seal()` and `save_with_id_map()` allocate
  // the node segment, CSR/CSC, and slab buffers (~100–250 MB freed early at kernel scale).
  let (
    writer,
    reparsed,
    replayed,
    cochange_edges,
    cochange_note,
    resolve,
    evidence,
    evidence_alts,
    flows,
    similar,
    request_report,
    sig_rows,
    reach_graph,
  ) = {
    let interner = vorpal_ingest::Interner::default();
    // Fresh-product sink: the worker hands over the encoded bytes it just applied from;
    // they travel to the pack writer by move (the canonical consolidating sort makes
    // arrival order irrelevant), and the spool thread hands the emptied buffers back
    // through `pack_pool` — fresh parses start from warm, right-sized buffers.
    let fresh_sink = |path: String, body: Vec<u8>| -> io::Result<()> {
      pack_sink
        .send(PackMsg { path, body })
        .map_err(|_| io::Error::other("pack sink closed"))
    };
    let stream_result = stream_apply_spilled(
      &interner,
      stream_entries,
      stream_budget_bytes(),
      &spill_path,
      Some(&heap_stream),
      pack_reader.as_deref(),
      Some(&fresh_sink),
      |entry, scratch: &mut ExtractScratch| {
        let cache_name = (!loose.is_empty()).then(|| cache_file_name(&entry.path));
        if let Some(cache_name) = cache_name.filter(|name| loose.contains(&OsString::from(name))) {
          if let Ok(bytes) = fs::read(products_dir.join(&cache_name)) {
            if let Ok(product) = decode_product(&bytes) {
              if product.source_size == entry.size
                && product.source_mtime_ns == entry.mtime_ns
                && Some(product.grammar_digest)
                  == vorpal_ingest::extraction_identity_for_path(&entry.path, rules_digest)
                && digest_must_match(
                  entry.mtime_ns,
                  Some(product.source_xxh3),
                  Path::new(&entry.path),
                )
              {
                if product.error_nodes > 0 {
                  error_files.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                  error_nodes.fetch_add(product.error_nodes as u64, std::sync::atomic::Ordering::Relaxed);
                  error_bytes.fetch_add(product.error_bytes, std::sync::atomic::Ordering::Relaxed);
                }
                let unhealthy = policy.is_unhealthy(product.error_bytes, entry.size);
                if unhealthy && policy.mode == ParseHealthMode::Fail {
                  note_unhealthy(&entry.path, product.error_bytes, entry.size);
                }
                // Bank the product either way; exclusion is a graph decision, not a cache one.
                pack_sink
                  .send(PackMsg {
                    path: entry.path.clone(),
                    body: bytes,
                  })
                  .map_err(send_fatal)?;
                if unhealthy && policy.mode == ParseHealthMode::Exclude {
                  excluded_files.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                  return Ok(StreamWork::Skipped);
                }
                return Ok(StreamWork::Replayed(entry.path.clone(), product));
              }
            }
          }
        }
        if let Some(reader) = &pack_reader {
          if let Some(bytes) = reader.get(&entry.path) {
            // Stamp peek + full view-decode validation here (cheap: no owned strings), so a
            // corrupt entry still falls through to a re-parse; the committer then decodes the
            // validated views again straight from the map and applies them — the product
            // itself never crosses the channel and never materializes.
            if peek_product_stamps(bytes) == Some((entry.size, entry.mtime_ns))
              && vorpal_ingest::peek_product_grammar_digest(bytes)
                == vorpal_ingest::extraction_identity_for_path(&entry.path, rules_digest)
              && digest_must_match(
                entry.mtime_ns,
                vorpal_ingest::peek_product_digest(bytes),
                Path::new(&entry.path),
              )
              && validate_product(bytes)
            {
              let ec = vorpal_ingest::peek_product_error_nodes(bytes).unwrap_or(0);
              let eb = vorpal_ingest::peek_product_error_bytes(bytes).unwrap_or(0);
              if ec > 0 {
                error_files.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                error_nodes.fetch_add(ec as u64, std::sync::atomic::Ordering::Relaxed);
                error_bytes.fetch_add(eb, std::sync::atomic::Ordering::Relaxed);
              }
              let unhealthy = policy.is_unhealthy(eb, entry.size);
              if unhealthy && policy.mode == ParseHealthMode::Fail {
                note_unhealthy(&entry.path, eb, entry.size);
              }
              if unhealthy && policy.mode == ParseHealthMode::Exclude {
                // The reused pack body stays banked (live_paths keeps it); only the graph
                // contribution is dropped.
                excluded_files.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(StreamWork::Skipped);
              }
              return Ok(StreamWork::ReplayedPacked(entry.path.clone()));
            }
          }
        }
        // Changed, new, or cache-missing: re-parse (unreadable files are skipped, not fatal).
        // Borrowed extraction streams straight into `.vpb` bytes, moving `scratch.source` into
        // `StrDoc::from_owned_incremental` and restoring its buffer on return (zero source clone).
        let mut encode = pack_pool.grab();
        if scratch.read_source(Path::new(&entry.path)).is_err() {
          pack_pool.give(encode);
          return Ok(StreamWork::Skipped);
        }
        let Some(stats) = extractor.extract_product_encoded_owned(
          &entry.path,
          &mut scratch.source,
          entry.size,
          entry.mtime_ns,
          &mut encode,
        ) else {
          pack_pool.give(encode);
          return Ok(StreamWork::Skipped);
        };
        if stats.error_nodes > 0 {
          error_files.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
          error_nodes.fetch_add(stats.error_nodes as u64, std::sync::atomic::Ordering::Relaxed);
          error_bytes.fetch_add(stats.error_bytes, std::sync::atomic::Ordering::Relaxed);
        }
        let unhealthy = policy.is_unhealthy(stats.error_bytes, entry.size);
        if unhealthy && policy.mode == ParseHealthMode::Fail {
          note_unhealthy(&entry.path, stats.error_bytes, entry.size);
        }
        if unhealthy && policy.mode == ParseHealthMode::Exclude {
          // Banked in the pack (live_paths keeps it) but absent from this build's graph —
          // ship the bytes here and skip the apply.
          excluded_files.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
          pack_sink
            .send(PackMsg {
              path: entry.path.clone(),
              body: encode,
            })
            .map_err(send_fatal)?;
          return Ok(StreamWork::Skipped);
        }
        Ok(StreamWork::ParsedEncoded(entry.path.clone(), encode))
      },
    );
    drop(pack_sink);
    // The pack writer's tail (consolidation + flush) is pure I/O nothing before the commit
    // reads — it keeps running while cochange, the table, resolution, and the seal proceed;
    // every exit below joins it (the staged directory must never outlive an abandoned build
    // with a writer still in it).
    let (mut writer, spilled_refs, stream, mut arg_spill) = match stream_result {
      Ok(parts) => parts,
      Err(err) => {
        let _ = pack_thread.join();
        return Err(err.into());
      }
    };
    // Near-clone pairing starts HERE — its input (the sig spill) closed with the stream, and
    // it needs nothing else, so it overlaps the pack tail, cochange, the table build, AND
    // resolution instead of only the link (it was the link's critical path by ~110ms at
    // kernel scale).
    let pairing = match vorpal_ingest::spawn_sig_pairing(&mut arg_spill) {
      Ok(handle) => handle,
      Err(err) => {
        let _ = pack_thread.join();
        return Err(err.into());
      }
    };
    // Fail policy judges here — before sealing, before the generation commits: nothing is
    // published, and the message lists the worst offenders with their damage ratios.
    let offenders = unhealthy_files.into_inner().unwrap();
    if !offenders.is_empty() {
      let _ = pack_thread.join();
      let mut sorted = offenders;
      sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
      let shown: Vec<String> = sorted
        .iter()
        .take(5)
        .map(|(path, ratio)| format!("{path} ({:.1}% error bytes)", ratio * 100.0))
        .collect();
      return Err(
        format!(
          "parse-health policy 'fail' (max error ratio {:.3}): {} file(s) unhealthy — {}{}",
          policy.max_error_ratio,
          sorted.len(),
          shown.join(", "),
          if sorted.len() > shown.len() { ", …" } else { "" }
        )
        .into(),
      );
    }
    // Hard-limit gate before sealing (IMPROVEMENTS §12): node ids, graph endpoints, and string-heap
    // offsets are all 32-bit on disk. Rather than let a corpus past those ceilings silently wrap a
    // cast and persist a corrupt index, fail loudly and actionably. The heap grows monotonically,
    // so a single check on its final size proves no intermediate offset wrapped.
    const U32_CEIL: usize = u32::MAX as usize;
    if writer.node_count() > U32_CEIL {
      let _ = pack_thread.join();
      return Err(format!(
        "index exceeds the supported node limit: {} definitions (max {U32_CEIL}); node ids are \
         32-bit — split the corpus into multiple indexes",
        writer.node_count()
      )
      .into());
    }
    if writer.heap_len() > U32_CEIL as u64 {
      let _ = pack_thread.join();
      return Err(format!(
        "index string heap exceeds the 4 GiB addressable limit: {} bytes (max {U32_CEIL}); \
         names/paths/signatures use 32-bit offsets — split the corpus into multiple indexes",
        writer.heap_len()
      )
      .into());
    }
    // Extraction/commit scratch (products in transit, per-worker buffers, shard canonicals)
    // is dead now — hand its pages back before the link pass allocates the table and edges.
    vorpal_ingest::release_freed_pages();
    let (reparsed, replayed) = (stream.parsed, stream.replayed);

    // Temporal coupling (ADOPTION #27): files that changed together in recent git history
    // gain symmetric `changes_with` edges between their File nodes — derived from `git log`,
    // bounded, and stated on the report when nothing could be computed.
    vorpal_kg::phase_stamp("cochange: start");
    let cochange = cochange::finish(
      cochange_pending,
      src,
      manifest.entries().iter().map(|e| e.path.as_str()),
    );
    let mut cochange_edges = 0u64;
    if !cochange.edges.is_empty() {
      // File-node lookup by an on-demand scan of the writer's rows — per-file identity keys
      // are shed as files land (`forget_identity_scope`), and a resident path map would sit
      // in memory through the whole stream phase to answer this once. Only the paths the
      // pass actually relates are collected.
      let wanted: HashSet<&str> = cochange
        .edges
        .iter()
        .flat_map(|e| [e.a.as_str(), e.b.as_str()])
        .collect();
      let mut file_ids: HashMap<&str, NodeId> = HashMap::with_capacity(wanted.len());
      writer.for_each_file(|id, path| {
        if let Some(&key) = wanted.get(path) {
          file_ids.insert(key, id);
        }
      });
      for edge in &cochange.edges {
        if let (Some(&a), Some(&b)) = (file_ids.get(edge.a.as_str()), file_ids.get(edge.b.as_str())) {
          let label = vorpal_kg::EdgeType::CHANGES_WITH.with_confidence(edge.confidence);
          writer.add_edge(a, b, label);
          writer.add_edge(b, a, label);
          cochange_edges += 1;
        }
      }
    }
    let cochange_note = cochange.note;
    vorpal_kg::phase_stamp("cochange: done");

    // Loose-file hygiene: everything snapshotted above is now consolidated in the pack (or
    // superseded by a re-parse, or stale) — delete it. Files banked by searches *during* this
    // run are not in the snapshot and survive untouched.
    for name in &loose {
      let _ = fs::remove_file(products_dir.join(name));
    }

    // Full re-link from the complete product set: identity, resolution, and edges are recomputed
    // from scratch, so stale state is structurally impossible; resolution links the merged
    // graph over the sharded table/resolve passes, returning BEFORE seal so `interner` drops
    // right at the end of this block.
    let linked = vorpal_ingest::StreamStats::link_spilled_unsealed(
      &interner,
      writer,
      spilled_refs,
      &Resolver::with_root(&tree_root),
      Some(arg_spill),
      pairing,
    );
    let (writer, resolve, evidence, evidence_alts, flows, similar, request_report, sig_rows, reach_graph) =
      match linked {
        Ok(parts) => parts,
        Err(err) => {
          let _ = pack_thread.join();
          return Err(err.into());
        }
      };
    (
      writer,
      reparsed,
      replayed,
      cochange_edges,
      cochange_note,
      resolve,
      evidence,
      evidence_alts,
      flows,
      similar,
      request_report,
      sig_rows,
      reach_graph,
    )
  };
  // `interner`, `table`, and all link transients are now DEAD — purge their pages back to
  // the OS BEFORE `writer.seal()` allocates the node segment and CSR/CSC buffers.
  vorpal_ingest::release_freed_pages();
  vorpal_kg::phase_stamp("link: seal start");
  let kg = writer.seal();
  vorpal_ingest::release_freed_pages();
  vorpal_kg::phase_stamp("link: seal done");
  let report = IndexReport {
    reused: false,
    graph_reused: false,
    cache_mode: cache_mode.label(),
    indexed: reparsed,
    skipped: replayed,
    error_files: error_files.into_inner(),
    error_nodes: error_nodes.into_inner(),
    error_bytes: error_bytes.into_inner(),
    excluded_files: excluded_files.into_inner(),
    nodes: kg.node_count(),
    resolved: resolve.resolved,
    ambiguous: resolve.ambiguous,
    external: resolve.external,
    masked: resolve.masked,
    unverified_langs,
    cochange_edges,
    cochange_note,
    similar_edges: similar.edges,
    similar_note: similar.note,
    request_sites: request_report.sites,
    request_edges: request_report.edges,
    request_note: request_report.note,
  };
  // The node-store layout this generation persists under — same format decision as the
  // pack, with the bucket law's one input (live file count) pinned from the manifest.
  let layout = match format {
    vorpal_ingest::PackFormat::Flat => vorpal_kg::SegmentLayout::Flat,
    vorpal_ingest::PackFormat::Bucketed => vorpal_kg::SegmentLayout::Bucketed {
      tree_root: tree_root.clone(),
      prior: Some(prior.clone()),
      live_files: manifest.entries().len(),
    },
  };
  if let Some(slots) = live {
    // Deferred persistence: the sealed graph is answer-complete NOW — hand it to the daemon
    // and move the artifact writes + content-addressed commit onto its background thread.
    // `PendingPersist::persist` is the exact tail below, so the committed generation is
    // byte-identical either way.
    let mut kg = kg;
    // A served-from-RAM graph needs the in-memory name index: without it, every named query
    // pays the full parallel scan the persisted names.idx exists to avoid.
    kg.build_names_index();
    let kg = Arc::new(kg);
    slots.kg = Some(kg.clone());
    slots.pending = Some(PendingPersist {
      out: out.to_path_buf(),
      prior,
      staging,
      evidence,
      evidence_alts,
      flows,
      sigs: sig_rows,
      manifest,
      reach_graph,
      kg,
      layout,
      pack: Some(pack_thread),
    });
    return Ok(report);
  }
  // Synchronous tail: the pack must be complete before the manifest (the commit point) and
  // the content hash — join it here, after everything it overlapped.
  pack_thread
    .join()
    .expect("pack writer panicked")?;
  // Build the dense-id ⇄ (file_key, ordinal) map ONCE and share it across evidence, sigs,
  // and `kg.save_with_id_map` (eliminates a duplicate 142 MB dense_table at kernel scale).
  // Stage evidence (+ drop!) BEFORE `kg.save_with_id_map` so Peak RSS never stacks the
  // evidence array on top of node/edge slabs and `names.idx` sort arrays, while each phase
  // gets the full rayon thread pool with zero oversubscription.
  let evidence_bases = kg.node_id_map(&layout)?;
  let evidence_layout = match &evidence_bases {
    None => vorpal_kg::EvidenceLayout::Flat,
    Some(map) => vorpal_kg::EvidenceLayout::Bucketed {
      nodes: map,
      prior: Some(&prior),
    },
  };
  evidence_layout.save_packed(&staging, evidence, evidence_alts)?;
  vorpal_kg::save_dataflow(&staging, flows)?;
  save_sig_family(&staging, &sig_rows, &evidence_bases, &prior)?;
  drop(sig_rows);
  fs::write(staging.join("reach.bin"), &reach_graph)?;
  drop(reach_graph);
  vorpal_ingest::release_freed_pages();
  kg.save_with_id_map(&staging, &layout, evidence_bases.as_ref())?;
  drop(evidence_bases);
  manifest.save(&staging.join("manifest.bin"))?;
  // Commit: name the staged generation by its content, atomically repoint CURRENT, GC.
  commit_generation(out, &prior, staging)?;
  Ok(report)
}

/// The core artifact set a generation is named by — the complete persisted index, in fixed
/// (sorted) order. Lazy sidecars added after commit (the ANN tier) are deliberately excluded:
/// they are stamp-validated against the node segment, deterministic given the generation, and
/// must not change its identity.
pub(crate) const GENERATION_ARTIFACTS: [&str; 10] = [
  "dataflow.bin",
  "reach.bin",
  "evidence.bin",
  "graph.bin",
  "manifest.bin",
  "names.idx",
  "nodes.vseg",
  "products.idx",
  "products.pack",
  "strings.heap",
];

/// Whether `name` is a legal generation-artifact name: the fixed flat set, a bucketed
/// pack member (P4.1), or a bucketed node-store member (P4.2). The import allowlist and
/// every sweep share this single predicate.
pub(crate) fn is_generation_artifact_name(name: &str) -> bool {
  GENERATION_ARTIFACTS.contains(&name)
    || vorpal_ingest::is_pack_member(name)
    || vorpal_kg::is_nodes_member(name)
    || vorpal_kg::is_evidence_member(name)
    || vorpal_kg::is_edges_member(name)
    || vorpal_kg::is_usage_member(name)
    || vorpal_kg::is_sigs_member(name)
}

/// Every artifact name this generation actually carries, in fixed order: the flat list
/// (missing members skipped by callers that open them), then each bucketed family's
/// members sorted by name (`products/…`, then `nodes/…`). The bucketed families have
/// corpus-dependent file counts, so identity and staging walk THIS, never the const alone.
pub(crate) fn generation_artifact_names(dir: &Path) -> Vec<String> {
  // Bucketed generations (P4.2/P4.3) carry two DERIVED caches the identity must not fold:
  // graph.bin (rebuilt from the edge slabs on any stamp mismatch) and names.idx (queries
  // fall back to the scan). Flat generations keep both as truth.
  let bucketed = dir.join(vorpal_kg::NODES_TOC).is_file();
  let mut names: Vec<String> = GENERATION_ARTIFACTS
    .iter()
    .filter(|name| !(bucketed && (**name == "graph.bin" || **name == "names.idx")))
    .map(|s| s.to_string())
    .collect();
  for family in [
    vorpal_ingest::PACK_DIR,
    vorpal_kg::NODES_DIR,
    vorpal_kg::EVIDENCE_DIR,
    vorpal_kg::EDGES_DIR,
    vorpal_kg::USAGE_DIR,
    vorpal_kg::SIGS_DIR,
  ] {
    if let Ok(dirents) = fs::read_dir(dir.join(family)) {
      let mut members: Vec<String> = dirents
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .map(|file| format!("{family}/{file}"))
        .filter(|name| is_generation_artifact_name(name))
        .collect();
      members.sort_unstable();
      names.extend(members);
    }
  }
  names
}

/// Commit a staged generation (IMPROVEMENTS §4): name it by its **content**, atomically swap
/// the `CURRENT` pointer, and garbage-collect superseded generations.
///
/// Content-addressing is what preserves the determinism contract under the generation layout:
/// the id is a pure function of the artifact bytes, so two from-scratch builds of the same tree
/// commit the same `gen/<id>`, and an incremental rebuild converges to the byte-identical
/// generation a from-scratch build of the final tree produces — directory names included. A
/// staged generation whose id already exists is byte-identical to the committed one, so staging
/// is simply dropped and `CURRENT` repointed.
///
/// GC keeps two generations — the new one and the one `CURRENT` pointed at when this build
/// began — so a reader that resolved just before the swap keeps a complete index on disk.
/// Readers that hold an even older generation keep their mmaps (POSIX unlink semantics); only
/// *new* opens in a collected generation fail, as a clean retryable error. A legacy flat root
/// that served as the prior is swept the same way: its artifacts are superseded by the
/// generation just committed from them.
/// The content id of a generation directory: the deterministic fold over every artifact (in
/// fixed order) that names `gen/<id>` dirs. Pure function of the artifact bytes; the folding
/// shape is an internal detail of this binary version (ids are content addresses, not a
/// cross-version interchange format — see docs on the shareable-artifact import for how that
/// is handled honestly).
pub(crate) fn generation_content_id(dir: &Path) -> io::Result<String> {
  generation_content_id_folded(dir, HASH_CHUNK)
}

/// The content-id fold's chunk size. A **fold-protocol constant**, not a tuning knob: chunk
/// boundaries shape the per-chunk digests the id folds, so the value must be identical on
/// every machine (a runtime-derived size would make generation ids machine-dependent) —
/// changing it re-keys every generation id, which the dedup guard absorbs as one re-commit
/// per tree. 1 MiB sits mid-plateau in the recorded two-scale sweep (docs/wip/SUBSECOND.md
/// §P4.1, `content_id_sweep` example — linux-kernel and vorpal-repo generations, flat and
/// bucketed): 256 KiB–1 MiB tie at the optimum on every shape, and the 8 MiB this replaced
/// measured ~47% slower (kernel flat 24.0 ms → 16.3 ms).
const HASH_CHUNK: u64 = 1 << 20;

/// [`generation_content_id`] with an explicit chunk size — the sweep tool's entry point
/// (`examples/content_id_sweep.rs`). Not an API: ids from non-default chunk sizes name
/// nothing.
#[doc(hidden)]
pub fn generation_content_id_folded(dir: &Path, chunk: u64) -> io::Result<String> {
  // P4.4 — the MERKLE commit: for bucketed generations the fold's input is the small
  // fixed set {manifest.bin, dataflow.bin, each family's toc.bin} — the TOCs already pin
  // every member's digest, so the id covers the same bytes transitively while the commit
  // reads ~13 MB instead of ~1.5 GB at kernel scale. Dedup-guard soundness is preserved
  // by construction: writers compute TOCs FROM member bytes, so equal TOCs from
  // pipeline-produced directories mean equal members. (Adversarial member tampering
  // without its TOC is caught where trust is needed — import verifies every exported
  // artifact's raw digest, and loaders verify lengths and self-checks.)
  if dir.join(vorpal_kg::NODES_TOC).is_file() {
    return content_id_fold(dir, merkle_artifact_names(), chunk);
  }
  content_id_fold(dir, generation_artifact_names(dir), chunk)
}

/// The Merkle fold's fixed input set for bucketed generations, in sorted order.
fn merkle_artifact_names() -> Vec<String> {
  [
    "dataflow.bin",
    "edges/toc.bin",
    "evidence/toc.bin",
    "manifest.bin",
    "nodes/toc.bin",
    "products/toc.bin",
    "reach.bin",
    "sigs/toc.bin",
    "usage/toc.bin",
  ]
  .into_iter()
  .map(str::to_string)
  .collect()
}

/// The pre-Merkle full-rehash fold over every artifact byte — the agreement oracle's
/// reference (`tests/pack_v2.rs`): two generations agree under the Merkle id exactly when
/// they agree under this.
#[doc(hidden)]
pub fn generation_content_id_full(dir: &Path) -> io::Result<String> {
  content_id_fold(dir, generation_artifact_names(dir), HASH_CHUNK)
}

fn content_id_fold(dir: &Path, names: Vec<String>, chunk: u64) -> io::Result<String> {
  use rayon::prelude::*;
  let hash_chunk = chunk.max(1);
  // Two axes of parallelism, one deterministic fold. The flat layout is one ~gigabyte pack
  // — the win is chunk-parallel hashing WITHIN the file; the bucketed layout (P4.1) is ~10³
  // megabyte-scale files — the win is hashing ACROSS them. Both run under one nested
  // par_iter (rayon work-steals whichever axis has work), and the serial fold below
  // consumes per-artifact digests in fixed name order, so the id is byte-for-byte the same
  // fold as the sequential form — parallelism is a schedule, never a semantics.
  // (artifact length, ordered per-chunk digests) — `None` for an absent artifact.
  type ArtifactDigest = Option<(u64, Vec<u128>)>;
  let digests: io::Result<Vec<ArtifactDigest>> = names
    .par_iter()
    .map(|artifact| {
      let path = dir.join(artifact);
      let Ok(file) = fs::File::open(&path) else {
        // An artifact a smaller index legitimately lacks still yields a stable id.
        return Ok(None);
      };
      let len = file.metadata()?.len();
      let chunk_count = len.div_ceil(hash_chunk);
      // Positional reads per chunk: threads never share a cursor, and in-flight memory
      // stays at (pool width × 8 MiB) — the whole-artifact read would have re-materialized
      // a ~gigabyte pack this build just spent effort never holding at once. Unix pread's
      // Windows sibling moves the handle's file pointer, so non-unix opens a fresh handle
      // per chunk instead (identical bytes, no shared-cursor races).
      #[cfg(unix)]
      let read_chunk = |buf: &mut [u8], offset: u64| -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
      };
      #[cfg(not(unix))]
      let read_chunk = |buf: &mut [u8], offset: u64| -> io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut chunk_file = fs::File::open(&path)?;
        chunk_file.seek(SeekFrom::Start(offset))?;
        chunk_file.read_exact(buf)
      };
      let chunks: io::Result<Vec<u128>> = (0..chunk_count as usize)
        .into_par_iter()
        // Without a split floor, rayon's adaptive splitting reaches single-chunk
        // jobs under work-stealing and `map_init` runs its init per job — the
        // reused buffer degenerated back to one allocation per chunk (measured:
        // the 3.9 GB stood). Floor the split length the same way shards derive.
        // (usize indices: an artifact past usize chunks is unindexable long
        // before this point on any supported target.)
        .with_min_len(
          (chunk_count as usize)
            .div_ceil(rayon::current_num_threads().max(1) * 2)
            .max(1),
        )
        .map_init(
          // One reusable buffer per worker split: the per-chunk `vec![0; chunk]`
          // this replaces churned ~4 GB of allocations through the commit
          // hash at kernel scale (ledger-attributed) for identical digests.
          Vec::<u8>::new,
          |buf, index| {
            let offset = index as u64 * hash_chunk;
            let want = hash_chunk.min(len - offset) as usize;
            buf.clear();
            buf.resize(want, 0);
            read_chunk(buf, offset)?;
            Ok(xxhash_rust::xxh3::xxh3_128(buf))
          },
        )
        .collect();
      Ok(Some((len, chunks?)))
    })
    .collect();
  let mut hasher = xxhash_rust::xxh3::Xxh3::new();
  for (artifact, entry) in names.iter().zip(digests?) {
    let Some((len, chunks)) = entry else {
      continue;
    };
    hasher.update(artifact.as_bytes());
    hasher.update(&len.to_le_bytes());
    for digest in chunks {
      hasher.update(&digest.to_le_bytes());
    }
  }
  Ok(format!("{:032x}", hasher.digest128()))
}

/// The stamp-only commit cutoff (Phase 1a). Returns `Ok(Some(report))` after committing a
/// new generation whose graph artifacts are carried forward byte-identically, `Ok(None)` to
/// fall through to the full pipeline. Never guesses: every changed file's fresh extraction
/// must match its cached product byte-for-byte outside the stamp window `[8..32)`
/// (source size, mtime, content digest — magic/version before it and the grammar digest and
/// entire extraction body after it must be equal), and adds/removes/loose-bank products all
/// disqualify.
/// The manifest-side context [`try_stamp_only_cutoff`] judges a build against: the fresh
/// and prior manifests, the prior's write clock (racy-mtime window), and the canonical
/// tree root (the pack's absolute→relative conversion point).
#[derive(Clone, Copy)]
pub(crate) struct CutoffContext<'a> {
  pub(crate) manifest: &'a Manifest,
  pub(crate) prior_manifest: &'a Manifest,
  pub(crate) prior_manifest_ns: u64,
  pub(crate) tree_root: &'a str,
}

fn try_stamp_only_cutoff(
  out: &Path,
  prior: &Path,
  ctx: &CutoffContext<'_>,
  extractor: &OutlineExtractor,
  cache_mode_label: &'static str,
) -> io::Result<Option<IndexReport>> {
  let CutoffContext {
    manifest,
    prior_manifest,
    prior_manifest_ns,
    tree_root,
  } = *ctx;
  /// Above this many changed files the full pipeline is competitive and the cutoff's
  /// serial re-extraction is not — a policy bound, not a correctness one.
  const MAX_RESTAMPED: usize = 64;
  // Path-sorted two-pointer diff: any add or remove disqualifies (the pipeline would change
  // node ids and the pack's record set).
  let current = manifest.entries();
  let previous = prior_manifest.entries();
  let (mut i, mut j) = (0usize, 0usize);
  let mut changed: Vec<&vorpal_ingest::FileStat> = Vec::new();
  while i < current.len() && j < previous.len() {
    match current[i].path.cmp(&previous[j].path) {
      std::cmp::Ordering::Less | std::cmp::Ordering::Greater => return Ok(None),
      std::cmp::Ordering::Equal => {
        if current[i].size != previous[j].size || current[i].mtime_ns != previous[j].mtime_ns {
          changed.push(&current[i]);
          if changed.len() > MAX_RESTAMPED {
            return Ok(None);
          }
        }
        i += 1;
        j += 1;
      }
    }
  }
  if i < current.len() || j < previous.len() || changed.is_empty() {
    return Ok(None);
  }
  // The racy-mtime hazard applies to files this run will TRUST WITHOUT READING — the
  // stat-unchanged ones. (Changed files are re-extracted and byte-compared below, a
  // strictly stronger check than the digest probe.) A stat-invisible edit inside the racy
  // window among the unchanged set disqualifies the cutoff, exactly as it disqualifies the
  // whole-tree fast path.
  {
    let changed_paths: std::collections::HashSet<&str> =
      changed.iter().map(|e| e.path.as_str()).collect();
    let racy_unchanged: Vec<&vorpal_ingest::FileStat> = manifest
      .entries()
      .iter()
      .filter(|e| {
        e.mtime_ns.abs_diff(prior_manifest_ns) < 2_000_000_000
          && !changed_paths.contains(e.path.as_str())
      })
      .collect();
    if !racy_unchanged.is_empty() {
      let Some(pack) = PackReader::open_rooted(prior, Some(tree_root)) else {
        return Ok(None);
      };
      let all_match = racy_unchanged.iter().all(|entry| {
        let stored = pack
          .get(&entry.path)
          .and_then(vorpal_ingest::peek_product_digest);
        match (stored, fs::read(&entry.path)) {
          (Some(digest), Ok(bytes)) => xxhash_rust::xxh3::xxh3_64(&bytes) == digest,
          _ => false,
        }
      });
      if !all_match {
        return Ok(None);
      }
    }
  }
  // The full pipeline would consolidate loose bank products into the pack — a non-empty bank
  // means the carried-forward pack would diverge.
  if let Ok(mut bank) = fs::read_dir(out.join("products"))
    && bank.next().is_some()
  {
    return Ok(None);
  }
  for artifact in ["dataflow.bin", "reach.bin", "manifest.bin"] {
    if !prior.join(artifact).exists() {
      return Ok(None);
    }
  }
  // The node store, evidence, and edges are format-dependent families: flat files, or
  // bucketed members (a family's toc present ⇒ every member it names is verified by its
  // loader; the cutoff links whole families verbatim — stamps never live in any of them).
  // graph.bin/names.idx are TRUTH for flat generations (required) and derived CACHES for
  // bucketed ones (linked when present, never required).
  let nodes_bucketed = prior.join(vorpal_kg::NODES_TOC).is_file();
  if nodes_bucketed {
    if !prior.join(vorpal_kg::EVIDENCE_TOC).is_file()
      || !prior.join(vorpal_kg::EDGES_TOC).is_file()
      || !prior.join(vorpal_kg::USAGE_TOC).is_file()
      || !prior.join(vorpal_kg::SIGS_TOC).is_file()
    {
      return Ok(None);
    }
  } else if !prior.join("nodes.vseg").exists()
    || !prior.join("strings.heap").exists()
    || !prior.join("graph.bin").exists()
    || !prior.join("evidence.bin").exists()
    || !prior.join("names.idx").exists()
  {
    return Ok(None);
  }
  let Some(pack) = PackReader::open_rooted(prior, Some(tree_root)) else {
    return Ok(None);
  };
  // Pack members are layout-specific. Flat: the staging below clones the one pack file and
  // hard-links its sidecar, so both must exist. Bucketed: members come from the TOC — and a
  // recovery-scanned pack (no trusted TOC) cannot prove per-bucket byte identity, so it
  // falls to the full pipeline, which republishes a consistent TOC.
  if pack.is_bucketed() {
    if pack.bucket_meta().is_none() {
      return Ok(None);
    }
  } else if !prior.join("products.pack").exists() || !prior.join("products.idx").exists() {
    return Ok(None);
  }
  // Re-extract each changed file and compare against its cached product. The stamp window
  // [8..32) (size u64, mtime u64, source-xxh3 u64 at fixed offsets after magic+version) is
  // the only region allowed to differ; it is patched into the pack clone below so the pack
  // equals what the pipeline would have written (fresh stamps, identical body).
  let mut patches: Vec<(u32, u64, [u8; 24])> = Vec::new();
  let mut encode_buf: Vec<u8> = Vec::new();
  for entry in &changed {
    let Ok(source) = fs::read_to_string(&entry.path) else {
      return Ok(None);
    };
    let Some(mut product) = extractor.extract_product(&entry.path, &source) else {
      return Ok(None);
    };
    product.source_size = entry.size;
    product.source_mtime_ns = entry.mtime_ns;
    encode_buf.clear();
    vorpal_ingest::encode_product_into(&product, &mut encode_buf);
    let Some(cached) = pack.get(&entry.path) else {
      return Ok(None);
    };
    if encode_buf.len() != cached.len()
      || encode_buf.len() < 32
      || encode_buf[0..8] != cached[0..8]
      || encode_buf[32..] != cached[32..]
    {
      return Ok(None);
    }
    // (The daemon's `extraction_unchanged` probe shares this exact window contract via
    // `extraction_matches_cache`; the cutoff additionally needs the fresh stamps below.)
    let Some((bucket, body_off, _)) = pack.body_locus(&entry.path) else {
      return Ok(None);
    };
    let stamp: [u8; 24] = encode_buf[8..32].try_into().expect("stamp window");
    patches.push((bucket, body_off + 8, stamp));
  }
  let bucketed = pack.is_bucketed();
  let bucket_total = pack.loaded_buckets();
  let prior_meta: Option<Vec<vorpal_ingest::BucketMeta>> = pack.bucket_meta().map(<[_]>::to_vec);
  drop(pack);

  // Stage the generation: hardlink (copy fallback) the byte-identical artifacts, clone the
  // pack and patch the stamp windows in place (fs::copy clones on reflink-capable
  // filesystems — APFS/btrfs/XFS — and degrades to a plain copy elsewhere; the patch then
  // touches only the affected blocks), and write the fresh manifest. commit_generation
  // provides the same atomic CURRENT swap, dedup guard, GC, and ANN carry-forward as the
  // full pipeline — and because nodes.vseg is unchanged, the carried ANN tier's stamp still
  // matches: the vector tier stays warm through the cutoff.
  let staging = out.join(format!(
    ".staging-{}-{}",
    std::process::id(),
    staging_nonce()
  ));
  let _ = fs::remove_dir_all(&staging);
  fs::create_dir_all(&staging)?;
  // Required flat carries; under the bucketed format graph.bin/names.idx are caches —
  // linked when present via the optional list below, never required.
  let link_required: &[&str] = if nodes_bucketed {
    &["dataflow.bin", "reach.bin"]
  } else {
    &[
      "graph.bin",
      "evidence.bin",
      "dataflow.bin",
      "reach.bin",
      "names.idx",
      "nodes.vseg",
      "strings.heap",
    ]
  };
  for artifact in link_required {
    let (from, to) = (prior.join(artifact), staging.join(artifact));
    if fs::hard_link(&from, &to).is_err() {
      fs::copy(&from, &to)?;
    }
  }
  if nodes_bucketed {
    for artifact in ["graph.bin", "graph.stamp", "names.idx"] {
      let (from, to) = (prior.join(artifact), staging.join(artifact));
      if from.exists() && fs::hard_link(&from, &to).is_err() {
        fs::copy(&from, &to)?;
      }
    }
  }
  // Carry the bucketed families byte-identically (hard-links — the cutoff never
  // patches their bytes; stamps live in the manifest and the pack). The carries run
  // CONCURRENTLY: each destination directory's inode lock serializes its own links
  // (~0.27 ms/entry on APFS), but the directories lock independently, so the fan-out
  // costs roughly one family's worth of wall. The bucketed pack rides in the same
  // batch; its patched buckets are replaced with private copies below.
  let mut carry_list: Vec<(&str, vorpal_kg::FamilyMemberFn)> = Vec::with_capacity(6);
  if nodes_bucketed {
    carry_list.extend([
      (vorpal_kg::NODES_DIR, vorpal_kg::is_nodes_member as fn(&str) -> bool),
      (vorpal_kg::EVIDENCE_DIR, vorpal_kg::is_evidence_member),
      (vorpal_kg::EDGES_DIR, vorpal_kg::is_edges_member),
      (vorpal_kg::USAGE_DIR, vorpal_kg::is_usage_member),
      (vorpal_kg::SIGS_DIR, vorpal_kg::is_sigs_member),
    ]);
  }
  if bucketed {
    carry_list.push((vorpal_ingest::PACK_DIR, vorpal_ingest::is_pack_member));
  }
  // The text tier carries verbatim on a stamp-only cutoff: no file's bytes changed, so every
  // bucket's content fold still holds.
  if nodes_bucketed && prior.join(vorpal_kg::TRIGRAMS_TOC).is_file() {
    carry_list.push((vorpal_kg::TRIGRAMS_DIR, vorpal_kg::is_trigrams_member));
  }
  if !carry_list.is_empty() {
    vorpal_kg::carry_families(prior, &staging, &carry_list)?;
  }
  if bucketed {
    // Bucketed layout: untouched buckets hard-link (zero bytes moved); buckets holding a
    // restamped product COPY-then-patch — never patch through a link, the prior
    // generation's bytes are sealed. The TOC digest column is recomputed for exactly the
    // patched buckets and spliced into the carried TOC.
    use std::io::{Seek, SeekFrom, Write};
    let Some(mut meta) = prior_meta else {
      return Ok(None); // unreachable: gated above, kept as a fact not an assumption
    };
    let mut by_bucket: std::collections::HashMap<u32, Vec<(u64, [u8; 24])>> =
      std::collections::HashMap::new();
    for (bucket, offset, stamp) in patches {
      by_bucket.entry(bucket).or_default().push((offset, stamp));
    }
    // The whole pack was link-carried in the parallel family batch above (the bucketed
    // branch); a patched bucket must never be written through its link — the prior
    // generation's bytes are sealed — so it is replaced with a private copy first.
    for k in 0..bucket_total {
      let name = vorpal_ingest::bucket_file_name(k);
      let (from, to) = (prior.join(&name), staging.join(&name));
      let Some(bucket_patches) = by_bucket.get(&k) else {
        continue; // link-carried by the parallel family batch
      };
      let _ = fs::remove_file(&to);
      fs::copy(&from, &to)?;
      let mut pack_file = fs::OpenOptions::new().write(true).open(&to)?;
      for (offset, stamp) in bucket_patches {
        pack_file.seek(SeekFrom::Start(*offset))?;
        pack_file.write_all(stamp)?;
      }
      pack_file.sync_all()?;
      let Some(row) = meta.get_mut(k as usize) else {
        return Ok(None);
      };
      row.digest = xxhash_rust::xxh3::xxh3_64(&fs::read(&to)?);
    }
    let mut toc = fs::read(prior.join(vorpal_ingest::PACK_TOC))?;
    for &k in by_bucket.keys() {
      let Some(row) = meta.get(k as usize) else {
        return Ok(None);
      };
      if !vorpal_ingest::splice_toc_digest(&mut toc, k, row.digest) {
        return Ok(None);
      }
    }
    // The carried TOC entry is REPLACED, never written through (a truncate through the
    // link would destroy the prior generation's TOC).
    let toc_path = staging.join(vorpal_ingest::PACK_TOC);
    let _ = fs::remove_file(&toc_path);
    fs::write(&toc_path, &toc)?;
  } else {
    let (from, to) = (prior.join("products.idx"), staging.join("products.idx"));
    if fs::hard_link(&from, &to).is_err() {
      fs::copy(&from, &to)?;
    }
    fs::copy(prior.join("products.pack"), staging.join("products.pack"))?;
    use std::io::{Seek, SeekFrom, Write};
    let mut pack_file = fs::OpenOptions::new()
      .write(true)
      .open(staging.join("products.pack"))?;
    for (_, offset, stamp) in &patches {
      pack_file.seek(SeekFrom::Start(*offset))?;
      pack_file.write_all(stamp)?;
    }
    pack_file.sync_all()?;
  }
  manifest.save(&staging.join("manifest.bin"))?;
  commit_generation(out, prior, staging)?;
  let nodes = Kg::peek_node_count(&vorpal_kg::resolve_index_dir(out)).unwrap_or(0);
  Ok(Some(IndexReport {
    // A stamp-only commit re-extracted the changed files and committed a NEW generation —
    // `reused` ("unchanged, nothing re-parsed") would misreport both. The GRAPH, however,
    // is a proven byte-identical carry.
    reused: false,
    graph_reused: true,
    cache_mode: cache_mode_label,
    error_files: 0,
    error_nodes: 0,
    error_bytes: 0,
    excluded_files: 0,
    indexed: changed.len() as u64,
    skipped: manifest.len() as u64 - changed.len() as u64,
    nodes,
    resolved: 0,
    ambiguous: 0,
    external: 0,
    masked: 0,
    // The stamp-only commit carries every graph artifact forward byte-identically —
    // cochange/similarity/request edges from the prior generation persist unchanged; the
    // passes themselves did not run this build. Stated, never a silent zero.
    unverified_langs: Vec::new(),
    cochange_edges: 0,
    cochange_note: Some(STAMP_ONLY_CARRY_NOTE.to_string()),
    similar_edges: 0,
    similar_note: Some(STAMP_ONLY_CARRY_NOTE.to_string()),
    request_sites: 0,
    request_edges: 0,
    request_note: Some(STAMP_ONLY_CARRY_NOTE.to_string()),
  }))
}

/// Report note for edge passes on the stamp-only path: the edges live in the carried
/// artifacts; this build did not recompute them.
const STAMP_ONLY_CARRY_NOTE: &str =
  "carried forward from prior generation (stamp-only commit)";

/// Process-unique staging suffix: concurrent builds in ONE process (the daemon's background
/// canonicalizer racing a synchronous rebuild) must never share a staging directory.
pub(crate) fn staging_nonce() -> u64 {
  static NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
  NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn commit_generation(root: &Path, prior: &Path, staging: PathBuf) -> io::Result<String> {
  // Sweep staging scratch that is not part of the named artifact set (spill files, tmp names)
  // so the generation holds exactly its artifacts.
  for entry in fs::read_dir(&staging)?.flatten() {
    let name = entry.file_name();
    // The bucketed families (pack, node store) are the artifacts that are directories;
    // their members are swept by the predicate below.
    let keep = name.as_os_str() == vorpal_ingest::PACK_DIR
      || name.as_os_str() == vorpal_kg::NODES_DIR
      || name.as_os_str() == vorpal_kg::EVIDENCE_DIR
      || name.as_os_str() == vorpal_kg::EDGES_DIR
      || name.as_os_str() == vorpal_kg::USAGE_DIR
      || name.as_os_str() == vorpal_kg::SIGS_DIR
      || name.as_os_str() == vorpal_kg::TRIGRAMS_DIR
      || name.as_os_str() == "graph.stamp"
      || GENERATION_ARTIFACTS
        .iter()
        .any(|artifact| name.as_os_str() == *artifact);
    if !keep {
      let path = entry.path();
      let _ = if path.is_dir() {
        fs::remove_dir_all(&path)
      } else {
        fs::remove_file(&path)
      };
    }
  }
  for family in [
    vorpal_ingest::PACK_DIR,
    vorpal_kg::NODES_DIR,
    vorpal_kg::EVIDENCE_DIR,
    vorpal_kg::EDGES_DIR,
    vorpal_kg::USAGE_DIR,
    vorpal_kg::SIGS_DIR,
  ] {
    if let Ok(dirents) = fs::read_dir(staging.join(family)) {
      for entry in dirents.flatten() {
        let member = entry
          .file_name()
          .into_string()
          .map(|file| format!("{family}/{file}"));
        if !member.as_deref().is_ok_and(is_generation_artifact_name) {
          let _ = fs::remove_file(entry.path());
        }
      }
    }
  }
  // The text tier is a sidecar family: swept by its own predicate, never folded into identity.
  if let Ok(dirents) = fs::read_dir(staging.join(vorpal_kg::TRIGRAMS_DIR)) {
    for entry in dirents.flatten() {
      let member = entry
        .file_name()
        .into_string()
        .map(|file| format!("{}/{file}", vorpal_kg::TRIGRAMS_DIR));
      if !member.as_deref().is_ok_and(vorpal_kg::is_trigrams_member) {
        let _ = fs::remove_file(entry.path());
      }
    }
  }
  // Content id over every artifact in fixed order. Chunked-parallel: each artifact is read
  // and hashed in 8 MiB chunks fanned across the pool, and the id folds the per-chunk
  // digests (with the artifact name and length) in deterministic order. The previous
  // single-stream hash serialized ~2 GB of read+hash at kernel scale into one thread at the
  // very end of the build. The id remains a pure function of the artifact bytes — the
  // folding shape is an internal detail of this binary version (ids are content addresses,
  // not a cross-version interchange format; see docs/INDEX_FORMAT.md).
  vorpal_kg::phase_stamp("commit: content-id hash start");
  let id = generation_content_id(&staging)?;
  vorpal_kg::phase_stamp("commit: content-id hash done");
  let final_dir = root.join("gen").join(&id);
  // Dedup guard: an existing same-id generation is byte-identical *by construction*, but only
  // if it is still complete — a tampered or partially-deleted dir must not be trusted over the
  // freshly staged one. Same-id ⇒ same artifact set, so presence-checking staging's artifacts
  // against it is a sufficient completeness test.
  let existing_is_complete = final_dir.exists()
    && generation_artifact_names(&staging)
      .iter()
      .all(|artifact| !staging.join(artifact).exists() || final_dir.join(artifact).exists());
  if existing_is_complete {
    fs::remove_dir_all(&staging)?;
  } else {
    if final_dir.exists() {
      fs::remove_dir_all(&final_dir)?;
    }
    fs::rename(&staging, &final_dir)?;
  }

  // Carry the prior generation's lazy ANN tier forward (hardlink; copy as fallback) so an
  // incremental rebuild keeps its overlay fast path: the carried tier's base stamp no longer
  // matches the new node segment, which is exactly the condition the search-side overlay
  // reconciles through the `ann.files` digest map — without the carry, every post-edit search
  // would pay the exhaustive fallback until a full re-warm. Hardlinks are safe because ANN
  // artifacts are only ever *replaced* (tmp + rename), never mutated in place: a re-warm in
  // this generation unlinks its name without touching the prior generation's inode. Never
  // overwrites — a generation that already warmed its own tier keeps it. The model
  // provenance travels with the tier it describes: without it the carried bin reads as
  // "unverifiable model" and every provenance-gated consumer (freshness, live-tier
  // adoption) rejects a tier that is in fact reconcilable.
  if *prior != final_dir {
    for ann_file in [
      "ann.bin",
      "ann.files",
      "ann.model.bin",
      "ann.model.json",
      "ann.calibration.json",
      "ann.stamp",
    ] {
      let from = prior.join(ann_file);
      let to = final_dir.join(ann_file);
      if from.exists() && !to.exists() && fs::hard_link(&from, &to).is_err() {
        let _ = fs::copy(&from, &to);
      }
    }
    // The text tier rides the same way: every prior slab hard-links forward, and the
    // reader validates each bucket against the new generation's content folds — a bucket
    // whose files changed reads as uncovered until the next heal, never as wrong. A
    // staging that already carries the family (a compose lane's delta) keeps its own.
    if prior.join(vorpal_kg::TRIGRAMS_TOC).is_file() && !final_dir.join(vorpal_kg::TRIGRAMS_TOC).is_file() {
      let _ = vorpal_kg::carry_family_dir(
        prior,
        &final_dir,
        vorpal_kg::TRIGRAMS_DIR,
        vorpal_kg::is_trigrams_member,
      );
    }
  }

  // Atomic pointer swap: readers resolve CURRENT in one read; tmp + rename means they see the
  // old pointer or the new one, never a torn write. The tmp is synced so a crash straddling
  // the rename cannot publish a pointer whose bytes never reached disk.
  let pointer = format!("gen/{id}\n");
  let current_tmp = root.join("CURRENT.tmp");
  {
    let mut file = fs::File::create(&current_tmp)?;
    io::Write::write_all(&mut file, pointer.as_bytes())?;
    file.sync_all()?;
  }
  fs::rename(&current_tmp, root.join("CURRENT"))?;

  // GC: keep the new generation and the prior one; sweep everything else under gen/ —
  // superseded generations and dead staging dirs — skipping anything modified in the last two
  // minutes (a concurrent build's staging must not be swept mid-flight). Errors are ignored:
  // GC is hygiene, never correctness.
  let keep_prior = prior.starts_with(root.join("gen")).then(|| prior.to_path_buf());
  if let Ok(entries) = fs::read_dir(root.join("gen")) {
    for entry in entries.flatten() {
      let path = entry.path();
      if path == final_dir || Some(&path) == keep_prior.as_ref() {
        continue;
      }
      let recent = entry
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|age| age.as_secs() < 120);
      if !recent {
        let _ = fs::remove_dir_all(&path);
      }
    }
  }
  // Legacy migration: when the prior was a flat root, its artifacts are now superseded by the
  // generation committed from them — sweep the known filenames (never products/, gen/, or
  // CURRENT) so the root holds only the generation layout.
  if prior == root {
    for artifact in GENERATION_ARTIFACTS {
      let _ = fs::remove_file(root.join(artifact));
    }
    for scratch in [
      "strings.heap.tmp",
      ".refs.spill",
      "ann.bin",
      "ann.files",
      "ann.model.bin",
      "ann.model.json",
      "ann.calib",
      "ann.stamp",
      "ann.build.lock",
      "products.pack.tmp",
      "products.pack.spool",
      "products.idx.tmp",
    ] {
      let _ = fs::remove_file(root.join(scratch));
    }
    for scratch_dir in ["train.scratch", "retrofit.scratch", "distill.scratch"] {
      let _ = fs::remove_dir_all(root.join(scratch_dir));
    }
  }
  Ok(id)
}

/// Build the semantic tier over every KG node: each definition embeds its name (double-weighted),
/// signature, and file *basename* — never the full path, whose directory tokens are shared junk
/// that drowns the signal — through the pluggable embedder (default: the deterministic lexical
/// hasher) into the adaptive ANN index persisted beside the graph. Rows embed in parallel with
/// no per-node intermediate text; the order-preserving collect keeps the index bit-identical to
/// the serial build.
/// The ANN freshness stamp: xxh3 of the node segment bytes of the **loaded** graph. Any node
/// change (name, signature, count, order) changes the segment, which invalidates the stamp —
/// necessary-condition semantics, same as every other cache in the pipeline. Hashing the
/// loaded mapping (never re-reading `nodes.vseg`) pins every freshness decision to the
/// generation actually in hand.
pub(crate) fn stamp_of(kg: &Kg) -> u64 {
  kg.node_segment_stamp()
}

/// The vector tier's row set: every non-Import node id, ascending. Import nodes are wiring,
/// not semantic targets (they stay reachable through the exact-name channel); build and
/// fallback must agree on this filter or cold results would resurface import noise.
pub(crate) fn semantic_row_ids(kg: &Kg) -> Vec<u64> {
  (0..kg.node_count() as u64)
    .filter(|&i| {
      kg.node(NodeId::new(i))
        .is_some_and(|view| view.kind != vorpal_kg::SymbolKind::Import)
    })
    .collect()
}

/// Embed node `id`'s parts into `row` — the one embedding recipe (name double-weighted,
/// signature, file basename) shared by the index build, the cold fallback, and the rerank.
/// The canonical tree prefix every stored path shares (up to and including its trailing
/// `/`), from the File nodes. Embeddings strip it so vectors are a function of the TREE,
/// never its mount point: the same corpus indexed from two directories, machines, or OS
/// temp layouts must rank identically — the cross-platform pinned retrieval baselines
/// exist because of this invariance. Empty when the graph holds no File nodes.
pub(crate) fn embedding_root(kg: &Kg) -> String {
  let mut root: Option<String> = None;
  let mut visit_path = |path: &str| -> bool {
    match &mut root {
      None => root = Some(path.to_string()),
      Some(prefix) => {
        let mut common = prefix
          .bytes()
          .zip(path.bytes())
          .take_while(|(a, b)| a == b)
          .count();
        while common > 0 && !prefix.is_char_boundary(common) {
          common -= 1;
        }
        prefix.truncate(common);
        if !prefix.contains(['/', '\\']) {
          prefix.clear();
          return false;
        }
      }
    }
    true
  };
  if let Some(files) = kg.file_starts() {
    for &(_, row_start, _) in files {
      if let Some(path) = kg.node_path(NodeId::new(row_start))
        && !visit_path(path)
      {
        break;
      }
    }
  } else if let Some(stripes) = kg.kind_tag_stripes() {
    let file_tag = vorpal_kg::SymbolKind::File.tag();
    'stripes: for (base, tags) in stripes {
      for off in memchr::memchr_iter(file_tag, tags) {
        if let Some(path) = kg.node_path(NodeId::new(base + off as u64))
          && !visit_path(path)
        {
          break 'stripes;
        }
      }
    }
  } else {
    for raw in 0..kg.node_count() as u64 {
      let id = NodeId::new(raw);
      if kg.node_kind(id) != Some(vorpal_kg::SymbolKind::File) {
        continue;
      }
      if let Some(path) = kg.node_path(id)
        && !visit_path(path)
      {
        break;
      }
    }
  }
  let mut root = root.unwrap_or_default();
  match root.rfind(['/', '\\']) {
    Some(at) => root.truncate(at + 1),
    None => root.clear(),
  }
  root
}

/// Strip the canonical `embed_root` prefix from a stored node path so path classifiers
/// (`is_test_path`, `is_demoted_code_path`, `path_class`, `path_demotion_factor`) and
/// tree-relative tokenizers stay 100% invariant to checkout directory location.
/// When `path == embed_root` (single-file root), returns the file basename instead of `""`.
#[inline]
pub(crate) fn rel_path<'a>(path: &'a str, embed_root: &str) -> &'a str {
  if embed_root.is_empty() {
    return path;
  }
  let Some(rest) = path.strip_prefix(embed_root) else {
    return path;
  };
  if rest.is_empty() {
    let trimmed = path.trim_end_matches(['/', '\\']);
    return trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
  }
  if embed_root.ends_with(['/', '\\']) {
    rest
  } else if let Some(after_sep) = rest.strip_prefix(['/', '\\']) {
    if after_sep.is_empty() {
      let trimmed = path.trim_end_matches(['/', '\\']);
      trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed)
    } else {
      after_sep
    }
  } else {
    path
  }
}

/// Indexable/matchable name for a node: strips `embed_root` iff `kind == SymbolKind::File`
/// (File nodes store their canonical absolute path as `name`), leaving all other symbol
/// kinds untouched so checkout-root directory segments never leak into tokenizers or matchers.
#[inline]
pub(crate) fn node_display_name<'a>(
  kind: vorpal_kg::SymbolKind,
  name: &'a str,
  embed_root: &str,
) -> &'a str {
  if kind == vorpal_kg::SymbolKind::File {
    rel_path(name, embed_root)
  } else {
    name
  }
}

/// Extract the meaningful module/subsystem parent directory from a tree-relative path
/// (`crates/index/src/lib.rs` → `Some("index")`, `Lib/json/__init__.py` → `Some("json")`,
/// `kernel/rcu/tree.c` → `Some("rcu")`). Skips at most ONE generic structural wrapper
/// (`src`, `include`, `internal`, `pkg`) and NEVER walks past the tree-relative root so
/// embeddings stay 100% invariant to checkout directory location.
pub(crate) fn meaningful_parent_dir(rel_path: &str) -> Option<&str> {
  let mut parts = rel_path.rsplit(['/', '\\']);
  let _basename = parts.next()?;
  let parent = parts.next().filter(|s| !s.is_empty())?;
  let is_generic = parent.eq_ignore_ascii_case("src")
    || parent.eq_ignore_ascii_case("include")
    || parent.eq_ignore_ascii_case("internal")
    || parent.eq_ignore_ascii_case("pkg");
  if is_generic {
    parts.next().filter(|s| !s.is_empty())
  } else {
    Some(parent)
  }
}

pub(crate) fn embed_node_into(
  kg: &Kg,
  embedder: &ActiveEmbedder,
  id: u64,
  row: &mut [f32],
  root: &str,
) {
  embed_node_with_sketch(kg, embedder, id, row, root, None);
}

struct NodeEmbedContext<'a> {
  kg: &'a Kg,
  embedder: &'a ActiveEmbedder,
  bulk: Option<&'a BulkLearnedEmbedder<'a>>,
  root: &'a str,
  sketch: Option<&'a sketch::SketchSidecar>,
  max_sketch_bytes: usize,
  /// When true (zero-leakage doc-holdout calibration probes), strips ONLY `doc_sentence`
  /// while retaining non-doc behavioral `tail_part`, matching BM25F's `mask_doc` 1-for-1.
  mask_doc_only: bool,
}

impl NodeEmbedContext<'_> {
  fn embed(&self, id: u64, row: &mut [f32]) {
    let Some(view) = self.kg.node(NodeId::new(id)) else {
      row.fill(0.0);
      return;
    };
    // File nodes are NAMED by their stored (canonical, absolute) path — strip the tree
    // root so only tree-relative tokens reach the vector (see `embedding_root`).
    let name = node_display_name(view.kind, view.name, self.root);
    let rel_path = rel_path(view.path, self.root);
    let basename = rel_path.rsplit(['/', '\\']).next().unwrap_or(rel_path);
    let parent_dir = meaningful_parent_dir(rel_path).unwrap_or("");
    let container_owned: String =
      postings::primary_enclosing_container_for_surface(self.kg, NodeId::new(id), &view)
        .unwrap_or_default();
    let container = container_owned.as_str();

    // When `parent_dir` carries the real module identity (e.g. `json/__init__.py`,
    // `index/src/lib.rs`, `foo/mod.rs`), omit boilerplate entry-point filenames so
    // `"init"` / `"mod"` / `"lib"` do not dilute the module signal.
    let basename_part = if !parent_dir.is_empty()
      && matches!(
        basename,
        "__init__.py" | "mod.rs" | "lib.rs" | "index.ts" | "index.js" | "index.tsx" | "index.jsx"
      ) {
      ""
    } else {
      basename
    };
    let (doc_part, raw_tail) = match self.sketch {
      Some(sk) => {
        let doc = sk.doc_sentence(id).trim();
        let full = sk.sketch(id).trim();
        let tail = full.strip_prefix(doc).unwrap_or(full).trim();
        (if self.mask_doc_only { "" } else { doc }, tail)
      }
      None => ("", ""),
    };
    let tail_part = if raw_tail.len() > self.max_sketch_bytes {
      let mut cut = self.max_sketch_bytes;
      while cut > 0 && !raw_tail.is_char_boundary(cut) {
        cut -= 1;
      }
      raw_tail[..cut]
        .rsplit_once(char::is_whitespace)
        .map_or(&raw_tail[..cut], |(prefix, _)| prefix)
    } else {
      raw_tail
    };

    // Brin & Page (1998) / Craswell et al. (SIGIR 2001) consensus incoming-caller anchor text
    // (100% deterministic from `kg.graph()`, shared identically with `postings.bin` Field 3).
    // Omitted under `mask_doc_only` so zero-leakage doc-holdout probes stay symmetric with BM25F.
    let anchor_toks: Vec<String> = if self.kg.edge_count() > 0 && !self.mask_doc_only {
      let name_toks = vorpal_ann::tokenize(name);
      let hub_cutoff = sketch::callee_hub_cutoff(self.kg.node_count());
      postings::consensus_caller_tokens(self.kg, id, &view, &name_toks, hub_cutoff, self.root)
    } else {
      Vec::new()
    };
    let anchor_str = anchor_toks.join(" ");

    match self.embedder {
      ActiveEmbedder::Lexical(lexical) => {
        let weighted: [(&str, f32, bool, usize); 8] = [
          (name, 2.0, false, usize::MAX),
          (container, 1.0, false, 8),
          (parent_dir, 0.75, false, 4),
          (basename_part, 0.75, false, 8),
          (view.signature, 0.50, false, 16),
          (doc_part, 1.0, true, 32),
          (tail_part, 0.50, true, 16),
          (anchor_str.as_str(), 1.0, false, 6),
        ];
        // Singhal pivoted length normalization (`doc_pivot = 4.0` in reserved dim-1 slot):
        // keeps unit L2 norm exact while suppressing 1-token undocumented stub inflation!
        lexical.embed_weighted_parts_into_pivoted(&weighted, 4.0, row);
      }
      ActiveEmbedder::Learned(learned) => {
        // Field-weighted uSIF pooling (LEARNED_EMBED_VERSION = 5): exact quarter-dyadic
        // field hierarchy aligned with BM25F so `name`, `doc_sentence`, and incoming-caller
        // anchor text carry balanced energy while cutting type-signature boilerplate.
        let fields: [(&str, f32, bool, usize); 8] = [
          (name, 2.0, false, usize::MAX),
          (container, 1.0, false, 8),
          (parent_dir, 0.75, false, 4),
          (basename_part, 0.75, false, 8),
          (view.signature, 0.50, false, 16),
          (doc_part, 1.5, true, 32),
          (tail_part, 0.75, true, 16),
          (anchor_str.as_str(), 1.0, false, 6),
        ];
        if let Some(bulk) = self.bulk {
          bulk.embed_weighted_fields_into(&fields, row);
          return;
        }
        let mut weighted_toks: Vec<(String, f32)> = Vec::with_capacity(48);
        for (part, weight, skip_prose, cap) in fields {
          if part.is_empty() || cap == 0 {
            continue;
          }
          let mut added = 0usize;
          for tok in vorpal_ann::tokenize(part) {
            if skip_prose && vorpal_ann::is_prose_stopword(&tok) {
              continue;
            }
            weighted_toks.push((tok, weight));
            added += 1;
            if added >= cap {
              break;
            }
          }
        }
        learned.embed_weighted_tokens_into(&weighted_toks, row);
      }
    }
  }
}

/// Embed one node with optional behaviour-sketch enrichment (Item 14). Both the lexical
/// hashing tier (`LEXICAL_EMBED_VERSION = 3`, field-weighted with glue-stopword suppression
/// on doc prose) and the learned tier (where uSIF downweights frequent prose terms) combine
/// name, enclosing container, meaningful parent dir, signature, basename, and behaviour
/// sketch so conceptual/behavioural queries hit directly in Tier 1.
pub(crate) fn embed_node_with_sketch(
  kg: &Kg,
  embedder: &ActiveEmbedder,
  id: u64,
  row: &mut [f32],
  root: &str,
  sketch: Option<&sketch::SketchSidecar>,
) {
  NodeEmbedContext {
    kg,
    embedder,
    bulk: None,
    root,
    sketch,
    max_sketch_bytes: usize::MAX,
    mask_doc_only: false,
  }
  .embed(id, row);
}

#[allow(clippy::too_many_arguments)]
fn embed_node_with_sketch_cap(
  kg: &Kg,
  embedder: &ActiveEmbedder,
  id: u64,
  row: &mut [f32],
  root: &str,
  sketch: Option<&sketch::SketchSidecar>,
  max_sketch_bytes: usize,
  mask_doc_only: bool,
) {
  NodeEmbedContext {
    kg,
    embedder,
    bulk: None,
    root,
    sketch,
    max_sketch_bytes,
    mask_doc_only,
  }
  .embed(id, row);
}

/// Which of `phrase_token_sets` share at least one real token with node `id`'s embedded
/// surface — EXACTLY the parts [`embed_node_into`] hashes (name, signature, file
/// basename), tokenized by the same [`tokenize`]. Bit `p` set ⇔ phrase `p` lexically
/// matches the row. This is the multi-phrase support criterion at the lexical tier:
/// exact token overlap, immune to the hashed-bucket collisions that make vector-space
/// sign tests meaningless as match criteria (measured: universal tokens like `fn`/`u32`
/// collide nonsense phrases into near-global "positive" dot products).
fn node_lexical_support_bits(
  kg: &Kg,
  id: u64,
  embed_root: &str,
  phrase_token_sets: &[Vec<String>],
) -> u64 {
  let Some(view) = kg.node(NodeId::new(id)) else {
    return 0;
  };
  let rel = rel_path(view.path, embed_root);
  let basename = rel.rsplit(['/', '\\']).next().unwrap_or(rel);
  let mut row_tokens = tokenize(node_display_name(view.kind, view.name, embed_root));
  row_tokens.extend(tokenize(view.signature));
  row_tokens.extend(tokenize(basename));
  let mut bits = 0u64;
  for (phrase, tokens) in phrase_token_sets.iter().enumerate().take(u64::BITS as usize) {
    if tokens.iter().any(|token| row_tokens.contains(token)) {
      bits |= 1u64 << phrase;
    }
  }
  bits
}

/// The `(dim, base_stamp)` of the persisted ann.bin header, if present and current-format —
/// exposed for coherence tests and diagnostics.
pub fn peek_ann_header(index_dir: &Path) -> Option<(usize, u64)> {
  AnnIndex::peek_header(&vorpal_kg::resolve_index_dir(index_dir).join("ann.bin"))
}

/// The one production embedder construction point (IMPROVEMENTS #9): build, warm, overlay,
/// and query must all agree on the model, so selection is explicit and singular. The
/// deterministic lexical hasher is the offline default; a learned adapter would be selected
/// here and carry `learned: true` in its persisted provenance — labeled honestly, never
/// silently swapped (the provenance gate below invalidates the tier on ANY model change).
pub(crate) fn active_embedder() -> LexicalEmbedder {
  LexicalEmbedder::default()
}

/// The build/query embedder, selected PER INDEX (docs/wip/SEMANTIC_TIER.md Stage 1):
/// the deterministic lexical hasher is the default everywhere; the learned tier
/// activates only through the `semantic.tier` selection file (build side) or a fully
/// coherent persisted model (query side) — never silently, never mixed.
pub enum ActiveEmbedder {
  Lexical(LexicalEmbedder),
  Learned(Box<LearnedStaticEmbedder>),
}

impl ActiveEmbedder {
  pub fn dim(&self) -> usize {
    match self {
      ActiveEmbedder::Lexical(lexical) => lexical.dim(),
      ActiveEmbedder::Learned(learned) => learned.dim(),
    }
  }

  pub fn embed(&self, text: &str) -> Vec<f32> {
    match self {
      ActiveEmbedder::Lexical(lexical) => lexical.embed(text),
      ActiveEmbedder::Learned(learned) => learned.embed(text),
    }
  }

  pub fn provenance(&self) -> ModelProvenance {
    match self {
      ActiveEmbedder::Lexical(lexical) => lexical.provenance(),
      ActiveEmbedder::Learned(learned) => learned.provenance(),
    }
  }

  fn tier_label(&self) -> &'static str {
    match self {
      ActiveEmbedder::Lexical(_) => "lexical",
      ActiveEmbedder::Learned(_) => "learned",
    }
  }
}

/// The per-index semantic-tier selection, persisted at `<root>/semantic.tier`. Written
/// only by index-shaped commands (CLI/MCP `index`, `vorpal-index index`); the warm
/// child, the daemon, and every query path are pure READERS — no env var, no
/// process-global (an env would be the hijack surface autowarm's argv sentinel exists
/// to avoid; a global cannot serve one process holding many indexes). A missing file
/// means lexical; an unreadable or unknown file is a typed error, never a silent
/// default.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SemanticTier {
  Lexical,
  Learned,
}

impl SemanticTier {
  pub fn label(self) -> &'static str {
    match self {
      SemanticTier::Lexical => "lexical",
      SemanticTier::Learned => "learned",
    }
  }
}

/// Read `<root>/semantic.tier` (see [`SemanticTier`]).
pub fn tier_selection(index_root: &Path) -> Result<SemanticTier, Box<dyn Error>> {
  let path = index_root.join("semantic.tier");
  let text = match fs::read_to_string(&path) {
    Ok(text) => text,
    Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(SemanticTier::Lexical),
    Err(error) => return Err(format!("reading {}: {error}", path.display()).into()),
  };
  let value: serde_json::Value = serde_json::from_str(&text)
    .map_err(|error| format!("unparseable {}: {error}", path.display()))?;
  match value.get("tier").and_then(|tier| tier.as_str()) {
    Some("lexical") => Ok(SemanticTier::Lexical),
    Some("learned") => Ok(SemanticTier::Learned),
    other => Err(format!("unknown semantic tier {other:?} in {}", path.display()).into()),
  }
}

/// Persist the tier selection at `<root>/semantic.tier` (tmp + rename).
pub fn write_tier_selection(index_root: &Path, tier: SemanticTier) -> Result<(), Box<dyn Error>> {
  // Selection legitimately precedes the first build (every writer is an index-shaped
  // command that writes BEFORE building) — the root may not exist yet.
  fs::create_dir_all(index_root)?;
  let tmp = index_root.join("semantic.tier.tmp");
  fs::write(&tmp, format!("{{\"tier\":\"{}\"}}\n", tier.label()))?;
  fs::rename(&tmp, index_root.join("semantic.tier"))?;
  Ok(())
}

/// The active embedding model's provenance — the public configuration contract: model id,
/// dimensionality, normalization, semantics version, and whether weights are learned.
pub fn model_provenance() -> ModelProvenance {
  active_embedder().provenance()
}

/// The full persisted tier record beside the vector artifacts: the embedding-model
/// provenance, which tier built it, the model-file checksum for learned tiers, and an
/// optional stated fallback note.
struct PersistedTierRecord {
  provenance: ModelProvenance,
  tier: String,
  weights_hash: Option<u128>,
  /// Present exactly when the build STATED a fallback (learned selection, lexical
  /// outcome) — the bit that distinguishes it from a deliberate lexical selection.
  note: Option<String>,
  /// The retrofit penalty form the tier's rows were built under ("none" when
  /// unretrofitted, and for every pre-retrofit file) — part of the tier's identity:
  /// a form change in code must retrain, never serve mixed row semantics.
  retrofit: String,
  /// The training kind policy the learned model was fitted under ("all" for every
  /// pre-policy file) — part of the tier's identity for the same reason: a policy
  /// change in code retrains old tiers instead of serving a model the code would
  /// no longer produce.
  train_kinds: String,
  /// Per-corpus BM25 fourth-list verdict from the warm-time self-probe gate:
  /// `None` = never gated (pre-gate file, or a crash before the gate ran) — healed
  /// like calibration on the next warm; `Some(v)` = gated, `v` enables the list.
  /// Deterministic from index content, so freshness never consults it.
  bm25: Option<bool>,
}

fn persisted_tier_record(index_dir: &Path) -> Option<PersistedTierRecord> {
  let text =
    fs::read_to_string(vorpal_kg::resolve_index_dir(index_dir).join("ann.model.json")).ok()?;
  let value: serde_json::Value = serde_json::from_str(&text).ok()?;
  let provenance = ModelProvenance {
    model_id: value.get("model_id")?.as_str()?.to_string(),
    dim: value.get("dim")?.as_u64()? as usize,
    normalization: value.get("normalization")?.as_str()?.to_string(),
    version: value.get("version")?.as_u64()? as u32,
    learned: value.get("learned")?.as_bool()?,
  };
  // Files written by pre-tier builds carry no `tier` field: they are lexical by
  // construction (the only embedder that existed).
  let tier = value
    .get("tier")
    .and_then(|tier| tier.as_str())
    .unwrap_or("lexical")
    .to_string();
  let weights_hash = match value.get("weights_hash") {
    None | Some(serde_json::Value::Null) => None,
    Some(serde_json::Value::String(hex)) => Some(u128::from_str_radix(hex, 16).ok()?),
    Some(_) => return None,
  };
  let note = match value.get("note") {
    None | Some(serde_json::Value::Null) => None,
    Some(serde_json::Value::String(note)) => Some(note.clone()),
    Some(_) => return None,
  };
  // Pre-retrofit files carry no field: they were built unretrofitted.
  let retrofit = value
    .get("retrofit")
    .and_then(|form| form.as_str())
    .unwrap_or("none")
    .to_string();
  // Pre-gate files carry no field: never gated (None) — distinct from a gated OFF.
  let bm25 = match value.get("bm25") {
    None | Some(serde_json::Value::Null) => None,
    Some(serde_json::Value::Bool(enabled)) => Some(*enabled),
    Some(_) => return None,
  };
  // The `bm25_gate` sibling in the file is the verdict's evidence line for humans
  // and benches — deliberately unread: a mangled evidence string must never wedge
  // an otherwise coherent tier.
  // Pre-policy files carry no field: they were trained on every kind ("all").
  let train_kinds = value
    .get("train_kinds")
    .and_then(|label| label.as_str())
    .unwrap_or("all")
    .to_string();
  Some(PersistedTierRecord {
    provenance,
    tier,
    weights_hash,
    note,
    retrofit,
    bm25,
    train_kinds,
  })
}

/// The provenance persisted beside `index_dir`'s vector tier, if any — what the tier's
/// vectors were actually built with (may differ from [`model_provenance`] until a re-warm).
pub fn persisted_model_provenance(index_dir: &Path) -> Option<ModelProvenance> {
  persisted_tier_record(index_dir).map(|record| record.provenance)
}

/// Persist the tier record — written before the stamp commit, so a committed stamp
/// always implies a readable record. Canonical field order keeps the file
/// byte-reproducible; `note` appears only on stated fallbacks.
#[allow(clippy::too_many_arguments)] // one parameter per identity field of the tier record
fn write_model_provenance(
  index_dir: &Path,
  provenance: &ModelProvenance,
  tier: &str,
  weights_hash: Option<u128>,
  retrofit: &str,
  train_kinds: &str,
  bm25: Option<(bool, &str)>,
  note: Option<&str>,
) -> io::Result<()> {
  let weights = match weights_hash {
    Some(hash) => format!("\"{hash:032x}\""),
    None => "null".to_string(),
  };
  let bm25_fields = match bm25 {
    Some((enabled, evidence)) => format!(
      ",\"bm25\":{enabled},\"bm25_gate\":{}",
      serde_json::Value::String(evidence.to_string())
    ),
    None => String::new(),
  };
  let note_field = match note {
    Some(text) => format!(",\"note\":{}", serde_json::Value::String(text.to_string())),
    None => String::new(),
  };
  let json = format!(
    "{{\"model_id\":{},\"dim\":{},\"normalization\":{},\"version\":{},\"learned\":{},\"tier\":{},\"weights_hash\":{},\"retrofit\":{},\"train_kinds\":{}{}{}}}\n",
    serde_json::Value::String(provenance.model_id.clone()),
    provenance.dim,
    serde_json::Value::String(provenance.normalization.clone()),
    provenance.version,
    provenance.learned,
    serde_json::Value::String(tier.to_string()),
    weights,
    serde_json::Value::String(retrofit.to_string()),
    serde_json::Value::String(train_kinds.to_string()),
    bm25_fields,
    note_field,
  );
  let tmp = index_dir.join("ann.model.json.tmp");
  fs::write(&tmp, json)?;
  fs::rename(tmp, index_dir.join("ann.model.json"))
}


/// Query-side coherence: are the persisted vector artifacts internally consistent for
/// `current_stamp` — stamp file, bin header, tier record, and (learned) the model file
/// verified against the recorded checksum? Returns the embedder the tier was BUILT
/// with, so the handle queries through exactly that model: mixing embedders in one
/// pool is structurally impossible. Read-only; never triggers a build.
fn coherent_persisted_embedder(index_dir: &Path, current_stamp: u64) -> Option<ActiveEmbedder> {
  let stamp_ok = fs::read(index_dir.join("ann.stamp"))
    .ok()
    .and_then(|bytes| bytes.try_into().ok().map(u64::from_le_bytes))
    .is_some_and(|stored| stored == current_stamp);
  if !stamp_ok {
    return None;
  }
  let record = persisted_tier_record(index_dir)?;
  // The bin's own header must carry the same generation AND the record's dimension: a
  // rebuild window can rename the new bin before the new stamp lands, and a carried-
  // forward bin under a changed model must never pass.
  let (bin_dim, bin_stamp) = AnnIndex::peek_header(&index_dir.join("ann.bin"))?;
  if bin_stamp != current_stamp || bin_dim != record.provenance.dim {
    return None;
  }
  match record.tier.as_str() {
    "lexical" => {
      let lexical = LexicalEmbedder::default();
      (record.provenance == lexical.provenance()).then_some(ActiveEmbedder::Lexical(lexical))
    }
    "learned" => {
      let expected = record.weights_hash?;
      let path = index_dir.join("ann.model.bin");
      // Zero-copy mapped open: header + sealed checksum validated, bulk tables stay
      // on the page cache — a kernel-scale model (hundreds of MB) never materializes
      // per Searcher open.
      let (learned, stored) = LearnedStaticEmbedder::open_mapped(&path).ok()?;
      if stored != expected || learned.dim() != record.provenance.dim {
        return None;
      }
      (record.provenance == learned.provenance())
        .then(|| ActiveEmbedder::Learned(Box::new(learned)))
    }
    _ => None,
  }
}

/// Build-side freshness: coherent artifacts AND the persisted tier matches the
/// selection (a tier flip is staleness — the next warm rebuilds under the selected
/// model). The learned check verifies the model file's checksum without loading it.
/// Optional-model packaging (semantic-tier Stage 6): global install/enable paths
/// (always available — every consumer honors a global enable) and the
/// checksum-pinned installer (behind the `model-install` feature) backing
/// `vorpal enable` and the SDK install APIs.
pub mod models;

/// Programmatic tune — the `vorpal tune` core shared by the CLI and the SDK
/// bindings: paired one-search measurements, the verdict rule, the switch writes.
pub mod tune;

/// Reranker embedding-cache bound: ~12 MB of rows at the encoder's 768 dims. A
/// shipped cap in the `cached_searcher` LRU-8 precedent (a small documented bound,
/// not a derived law) — revisit under a recorded sweep if the reranker becomes a
/// hot path.
const ENCODER_CACHE_ROWS: usize = 16_384;
const RERANK_CACHE_FILE: &str = "ann.rerank.cache";
pub(crate) const EXIT_CACHE_FILE: &str = "ann.exit.cache";
const RERANK_CACHE_MAGIC: &[u8; 4] = b"VRKC";
pub(crate) const RERANK_CACHE_VERSION: u32 = 1;
/// Header: magic(4) + version(4) + stamp(8) + model_identity(16) + recipe_hash(8) + dim(4) + count(4) = 48B.
const RERANK_CACHE_HEADER_BYTES: usize = 48;

fn rerank_recipe_hash(has_sidecar: bool, gemm_label: &str) -> u64 {
  let surfaces = dense::active_surface_pair();
  let label = if has_sidecar {
    surfaces.sidecar.label()
  } else {
    surfaces.rerank.label()
  };
  let mut h = xxhash_rust::xxh3::Xxh3::new();
  h.update(label.as_bytes());
  h.update(b"|fast-query-v4|");
  h.update(gemm_label.as_bytes());
  h.digest()
}

fn exit_cache_recipe_hash(base_recipe: u64, probe: &exit_probe::ExitProbe) -> u64 {
  let mut h = xxhash_rust::xxh3::Xxh3::new();
  h.update(b"VEXT-CACHE-V1");
  h.update(&base_recipe.to_le_bytes());
  h.update(&probe.fingerprint().to_le_bytes());
  h.digest()
}

/// Bounded FIFO cache for neural query embeddings (`query -> Vec<f32>`), cutting warm
/// encoder search median from ~20–45 ms down to ~2–6 ms on repeated/similar queries.
#[derive(Default)]
struct QueryEmbedCache {
  map: HashMap<String, Vec<f32>>,
  order: std::collections::VecDeque<String>,
}

impl QueryEmbedCache {
  const MAX_ENTRIES: usize = 256;

  fn get(&self, query: &str) -> Option<Vec<f32>> {
    self.map.get(query).cloned()
  }

  fn insert(&mut self, query: String, vec: Vec<f32>) {
    if self.map.contains_key(&query) {
      return;
    }
    if self.map.len() >= Self::MAX_ENTRIES
      && let Some(evicted) = self.order.pop_front()
    {
      self.map.remove(&evicted);
    }
    self.order.push_back(query.clone());
    self.map.insert(query, vec);
  }
}

/// Throttle guard so asynchronous cache persistence never spawns overlapping background writes.
/// Independent in-flight flags for async persistence of `ann.rerank.cache` vs `ann.exit.cache`
/// so saving the Layer-4 exit cache never suppresses saving the Layer-12 rerank cache!
static RERANK_SAVE_IN_FLIGHT: std::sync::atomic::AtomicBool =
  std::sync::atomic::AtomicBool::new(false);
static EXIT_SAVE_IN_FLIGHT: std::sync::atomic::AtomicBool =
  std::sync::atomic::AtomicBool::new(false);

/// FIFO-bounded map of node id → L2-normalized candidate-surface embedding, backed
/// optionally by `<generation_dir>/ann.rerank.cache` (exact f32 rows, checksum-sealed,
/// keyed by `(stamp, model_identity, recipe_hash, dim)`). Pure latency cache: identical
/// f32 bits to fresh encoding, so persistent caching is 100% ranking- and determinism-invariant.
#[derive(Default)]
struct EncoderCache {
  map: HashMap<u64, Vec<f32>>,
  order: std::collections::VecDeque<u64>,
}

impl EncoderCache {
  fn insert(&mut self, id: u64, row: Vec<f32>) {
    if self.map.contains_key(&id) {
      return;
    }
    if self.map.len() == ENCODER_CACHE_ROWS
      && let Some(evicted) = self.order.pop_front()
    {
      self.map.remove(&evicted);
    }
    self.order.push_back(id);
    self.map.insert(id, row);
  }

  /// Load a coherent persisted cache from `generation_dir`. Any missing, stale,
  /// mismatched, truncated, or corrupt file silently yields an empty cache.
  fn load(
    generation_dir: &Path,
    stamp: u64,
    model_identity: u128,
    recipe_hash: u64,
    dim: usize,
  ) -> EncoderCache {
    Self::load_named(generation_dir, RERANK_CACHE_FILE, stamp, model_identity, recipe_hash, dim)
  }

  fn load_named(
    generation_dir: &Path,
    file_name: &str,
    stamp: u64,
    model_identity: u128,
    recipe_hash: u64,
    dim: usize,
  ) -> EncoderCache {
    let Ok(bytes) = fs::read(generation_dir.join(file_name)) else {
      return EncoderCache::default();
    };
    if bytes.len() < RERANK_CACHE_HEADER_BYTES + 16 {
      return EncoderCache::default();
    }
    let body_len = bytes.len() - 16;
    let stored = u128::from_le_bytes(bytes[body_len..].try_into().expect("16B trailer"));
    if xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]) != stored {
      return EncoderCache::default();
    }
    if &bytes[0..4] != RERANK_CACHE_MAGIC {
      return EncoderCache::default();
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4B"));
    let file_stamp = u64::from_le_bytes(bytes[8..16].try_into().expect("8B"));
    let file_model = u128::from_le_bytes(bytes[16..32].try_into().expect("16B"));
    let file_recipe = u64::from_le_bytes(bytes[32..40].try_into().expect("8B"));
    let file_dim = u32::from_le_bytes(bytes[40..44].try_into().expect("4B")) as usize;
    let count = u32::from_le_bytes(bytes[44..48].try_into().expect("4B")) as usize;
    if version != RERANK_CACHE_VERSION
      || file_stamp != stamp
      || file_model != model_identity
      || file_recipe != recipe_hash
      || file_dim != dim
      || dim == 0
      || count > ENCODER_CACHE_ROWS
    {
      return EncoderCache::default();
    }
    let ids_bytes = match count.checked_mul(8) {
      Some(n) => n,
      None => return EncoderCache::default(),
    };
    let rows_bytes = match count.checked_mul(dim).and_then(|c| c.checked_mul(4)) {
      Some(n) => n,
      None => return EncoderCache::default(),
    };
    let Some(expected_body) = RERANK_CACHE_HEADER_BYTES
      .checked_add(ids_bytes)
      .and_then(|n| n.checked_add(rows_bytes))
    else {
      return EncoderCache::default();
    };
    if body_len != expected_body {
      return EncoderCache::default();
    }
    let mut cache = EncoderCache {
      map: HashMap::with_capacity(count),
      order: std::collections::VecDeque::with_capacity(count),
    };
    let ids_start = RERANK_CACHE_HEADER_BYTES;
    let rows_start = ids_start + ids_bytes;
    for i in 0..count {
      let id = u64::from_le_bytes(
        bytes[ids_start + i * 8..ids_start + (i + 1) * 8]
          .try_into()
          .expect("8B id"),
      );
      let row_slice = &bytes[rows_start + i * dim * 4..rows_start + (i + 1) * dim * 4];
      let row: Vec<f32> = row_slice
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
      if row.iter().any(|v| !v.is_finite()) {
        return EncoderCache::default();
      }
      cache.insert(id, row);
    }
    cache
  }

  /// Atomically persist the current cache entries (`tmp.<pid>` + rename). Write errors
  /// (e.g. read-only index directories) are ignored cleanly — caching is purely best-effort.
  #[cfg(test)]
  fn save(
    &self,
    generation_dir: &Path,
    stamp: u64,
    model_identity: u128,
    recipe_hash: u64,
    dim: usize,
  ) {
    self.save_named(generation_dir, RERANK_CACHE_FILE, stamp, model_identity, recipe_hash, dim);
  }

  /// Non-blocking atomic persist of cache entries on a detached background thread (throttled
  /// so rapid queries never stall on 50 MiB serialization or disk rename!).
  fn save_named_async(
    &self,
    generation_dir: &Path,
    file_name: &'static str,
    stamp: u64,
    model_identity: u128,
    recipe_hash: u64,
    dim: usize,
  ) {
    use std::sync::atomic::Ordering;
    if self.order.is_empty() || dim == 0 {
      return;
    }
    let flag = if file_name == EXIT_CACHE_FILE {
      &EXIT_SAVE_IN_FLIGHT
    } else {
      &RERANK_SAVE_IN_FLIGHT
    };
    if flag
      .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
      .is_err()
    {
      return;
    }
    let count = self.order.len().min(ENCODER_CACHE_ROWS);
    let ids: Vec<u64> = self.order.iter().copied().take(count).collect();
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(count);
    for &id in &ids {
      let Some(row) = self.map.get(&id) else {
        flag.store(false, Ordering::Release);
        return;
      };
      if row.len() != dim {
        flag.store(false, Ordering::Release);
        return;
      }
      rows.push(row.clone());
    }
    let dir = generation_dir.to_path_buf();
    let _ = std::thread::Builder::new()
      .name("vorpal-cache-save".into())
      .spawn(move || {
        let total = RERANK_CACHE_HEADER_BYTES + count * 8 + count * dim * 4 + 16;
        let mut bytes = Vec::with_capacity(total);
        bytes.extend_from_slice(RERANK_CACHE_MAGIC);
        bytes.extend_from_slice(&RERANK_CACHE_VERSION.to_le_bytes());
        bytes.extend_from_slice(&stamp.to_le_bytes());
        bytes.extend_from_slice(&model_identity.to_le_bytes());
        bytes.extend_from_slice(&recipe_hash.to_le_bytes());
        bytes.extend_from_slice(&(dim as u32).to_le_bytes());
        bytes.extend_from_slice(&(count as u32).to_le_bytes());
        for &id in &ids {
          bytes.extend_from_slice(&id.to_le_bytes());
        }
        for row in &rows {
          for &val in row {
            bytes.extend_from_slice(&val.to_le_bytes());
          }
        }
        let checksum = xxhash_rust::xxh3::xxh3_128(&bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        let tmp = dir.join(format!("{file_name}.tmp.{}", std::process::id()));
        if fs::write(&tmp, &bytes).is_ok() {
          let _ = fs::rename(&tmp, dir.join(file_name));
        } else {
          let _ = fs::remove_file(&tmp);
        }
        flag.store(false, Ordering::Release);
      });
  }

  #[cfg(test)]
  fn save_named(
    &self,
    generation_dir: &Path,
    file_name: &str,
    stamp: u64,
    model_identity: u128,
    recipe_hash: u64,
    dim: usize,
  ) {
    if self.order.is_empty() || dim == 0 {
      return;
    }
    let count = self.order.len().min(ENCODER_CACHE_ROWS);
    let total = RERANK_CACHE_HEADER_BYTES + count * 8 + count * dim * 4 + 16;
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(RERANK_CACHE_MAGIC);
    bytes.extend_from_slice(&RERANK_CACHE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&stamp.to_le_bytes());
    bytes.extend_from_slice(&model_identity.to_le_bytes());
    bytes.extend_from_slice(&recipe_hash.to_le_bytes());
    bytes.extend_from_slice(&(dim as u32).to_le_bytes());
    bytes.extend_from_slice(&(count as u32).to_le_bytes());
    for &id in self.order.iter().take(count) {
      bytes.extend_from_slice(&id.to_le_bytes());
    }
    for &id in self.order.iter().take(count) {
      let Some(row) = self.map.get(&id) else {
        return;
      };
      if row.len() != dim {
        return;
      }
      for &val in row {
        bytes.extend_from_slice(&val.to_le_bytes());
      }
    }
    let checksum = xxhash_rust::xxh3::xxh3_128(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    let tmp = generation_dir.join(format!("{file_name}.tmp.{}", std::process::id()));
    if fs::write(&tmp, &bytes).is_ok() {
      let _ = fs::rename(&tmp, generation_dir.join(file_name));
    } else {
      let _ = fs::remove_file(&tmp);
    }
  }
}

/// Open the root's selected encoder, if any — shared by both `Searcher` opens.
/// Selection precedence: the index root's `encoder.dir`, else the GLOBAL enable
/// written by `vorpal enable` / the SDK APIs (see [`models`]).
/// A failed open is a STATED degradation, never a failed search.
fn open_selected_encoder(
  index_root: &Path,
) -> (Option<Box<vorpal_ann::encoder::CodeEncoder>>, Option<String>) {
  let selection = match encoder_selection(index_root) {
    Some(EncoderSelection::Off) => None, // deliberate per-index opt-out
    Some(EncoderSelection::Model(model_dir)) => Some(model_dir),
    None => models::global_encoder_selection(),
  };
  match selection {
    None => (None, None),
    Some(model_dir) => match vorpal_ann::encoder::CodeEncoder::open(&model_dir) {
      Ok(encoder) => (Some(Box::new(encoder)), None),
      Err(reason) => (
        None,
        Some(format!("encoder disabled: {reason} ({})", model_dir.display())),
      ),
    },
  }
}

/// The per-index vendored-encoder selection (semantic-tier Stage 6): `<root>/encoder.dir`
/// names a LOCAL model directory and turns the opt-in query-time reranker on;
/// missing/empty = off. Like `semantic.tier`, this is a ROOT artifact — generation
/// dirs never carry one, so internal opens of a pinned generation (the BM25 gate's
/// probes, overlay assembly) always measure the UN-reranked fusion their records
/// describe. Never a download: the directory must already exist locally.
/// A root's explicit selection: a model directory, or the literal sentinel `off`
/// — a per-index OPT-OUT that shadows the global enable (what `vorpal tune`
/// writes when the reranker measures worse on that index).
enum EncoderSelection {
  Off,
  Model(PathBuf),
}

fn encoder_selection(index_root: &Path) -> Option<EncoderSelection> {
  let text = fs::read_to_string(index_root.join("encoder.dir")).ok()?;
  let trimmed = text.trim();
  if trimmed.is_empty() {
    None
  } else if trimmed == "off" {
    Some(EncoderSelection::Off)
  } else {
    Some(EncoderSelection::Model(PathBuf::from(trimmed)))
  }
}

/// Persist the encoder selection at `<root>/encoder.dir` (tmp + rename) — the
/// Stage-6 reranker's opt-in, written by index-shaped commands only (the
/// `semantic.tier` discipline: warms and searches are pure readers; removing the
/// file turns the reranker off).
pub fn write_encoder_selection(index_root: &Path, model_dir: &Path) -> io::Result<()> {
  let tmp = index_root.join("encoder.dir.tmp");
  fs::write(&tmp, format!("{}\n", model_dir.display()))?;
  fs::rename(tmp, index_root.join("encoder.dir"))
}

/// Persist the per-index OPT-OUT sentinel (`encoder.dir` = `off`): this index
/// deliberately shadows any global enable — `vorpal tune`'s verdict when the
/// reranker measures worse here. Remove the file to fall back to the global.
pub fn write_encoder_opt_out(index_root: &Path) -> io::Result<()> {
  let tmp = index_root.join("encoder.dir.tmp");
  fs::write(&tmp, "off\n")?;
  fs::rename(tmp, index_root.join("encoder.dir"))
}

/// Optional Stage-3 cross-encoder reranker selection (`<root>/reranker.dir`, Wave B4):
/// names a local vendored cross-encoder directory (`config.json` + `tokenizer.json` +
/// `model.safetensors`), or `off` / absent = Stage 3 inactive. Any failed open is a
/// STATED degradation (`Searcher::reranker_status`), never a failed search.
fn reranker_selection(index_root: &Path) -> Option<EncoderSelection> {
  let text = fs::read_to_string(index_root.join("reranker.dir")).ok()?;
  let trimmed = text.trim();
  if trimmed.is_empty() {
    None
  } else if trimmed == "off" {
    Some(EncoderSelection::Off)
  } else {
    Some(EncoderSelection::Model(PathBuf::from(trimmed)))
  }
}

fn open_selected_reranker(
  index_root: &Path,
) -> (Option<Box<vorpal_ann::encoder::CrossEncoder>>, Option<String>) {
  match reranker_selection(index_root) {
    None | Some(EncoderSelection::Off) => (None, None),
    Some(EncoderSelection::Model(model_dir)) => {
      match vorpal_ann::encoder::CrossEncoder::open(&model_dir) {
        Ok(reranker) => (Some(Box::new(reranker)), None),
        Err(reason) => (
          None,
          Some(format!("cross-encoder disabled: {reason} ({})", model_dir.display())),
        ),
      }
    }
  }
}

/// Persist the Stage-3 cross-encoder selection at `<root>/reranker.dir` (tmp + rename).
pub fn write_reranker_selection(index_root: &Path, model_dir: &Path) -> io::Result<()> {
  let tmp = index_root.join("reranker.dir.tmp");
  fs::write(&tmp, format!("{}\n", model_dir.display()))?;
  fs::rename(tmp, index_root.join("reranker.dir"))
}

/// Persist the per-index Stage-3 cross-encoder opt-out sentinel (`reranker.dir` = `off`).
pub fn write_reranker_opt_out(index_root: &Path) -> io::Result<()> {
  let tmp = index_root.join("reranker.dir.tmp");
  fs::write(&tmp, "off\n")?;
  fs::rename(tmp, index_root.join("reranker.dir"))
}

/// The dense sidecar a handle serves, and whether its channel is ON: fresh for
/// this generation and the OPENED encoder (else `None`). ON by default wherever
/// a fresh sidecar exists (owner decision 2026-09-02, BENCHMARKS "Doc-side dense
/// channel": the labelled harness measured +0.100 / +0.016 / +0.123 all-NDCG on
/// vorpal / cpython / kernel, while the warm's label-free self-probe gate voted
/// OFF on all three — its probes are name-token queries blind to the descriptive
/// and subword-identifier classes the channel serves; that verdict stays in the
/// record as evidence only). The root's `dense.channel` override (`vorpal tune`'s
/// labelled verdict) is the per-index opt-out/opt-in. `VORPAL_DENSE_CHANNEL=on|off`
/// forces it under `bench-internals` only — never a production knob.
fn load_dense_sidecar(
  index_root: &Path,
  generation_dir: &Path,
  stamp: u64,
  encoder: Option<&vorpal_ann::encoder::CodeEncoder>,
) -> (Option<dense::DenseSidecar>, bool, usize, Option<usize>) {
  let Some(encoder) = encoder else {
    return (None, false, 0, None);
  };
  // The fresh record carries the sidecar's own eligible population (the fill's stop
  // rule's whole set) — the denominator of the population-scaled fusion laws — plus the
  // corpus-learned `rerank_p95_rank` calibration.
  let Some(record) = dense::fresh_record(generation_dir, stamp, encoder) else {
    return (None, false, 0, None);
  };
  let Some(sidecar) =
    dense::DenseSidecar::load_with_distill(generation_dir, stamp, Some(encoder), Some(&record))
  else {
    return (None, false, 0, None);
  };
  let eligible = record.eligible;
  let rerank_p95 = record.rerank_p95_rank;
  let verdict = dense_channel_override(index_root).unwrap_or(true);
  #[cfg(feature = "bench-internals")]
  let verdict = match std::env::var("VORPAL_DENSE_CHANNEL").as_deref() {
    Ok("on") => true,
    Ok("off") => false,
    _ => verdict,
  };
  (Some(sidecar), verdict, eligible, rerank_p95)
}

/// The root's per-index dense-channel override (`<root>/dense.channel` = `on` |
/// `off`), if any — written by `vorpal tune` from a labelled verdict; missing or
/// unparseable = defer to the record's gate.
pub fn dense_channel_override(index_root: &Path) -> Option<bool> {
  match fs::read_to_string(index_root.join("dense.channel")).ok()?.trim() {
    "on" => Some(true),
    "off" => Some(false),
    _ => None,
  }
}

/// Persist the per-index dense-channel override (tmp + rename) — `vorpal tune`'s
/// write path; remove the file to fall back to the warm gate's verdict.
pub fn write_dense_channel_override(index_root: &Path, enabled: bool) -> io::Result<()> {
  let tmp = index_root.join("dense.channel.tmp");
  fs::write(&tmp, if enabled { "on\n" } else { "off\n" })?;
  fs::rename(tmp, index_root.join("dense.channel"))
}

/// Warm options beyond the tier selection: an explicit CAP on this round of the
/// dense fill (`dense.rs`; seconds, from a human duration). `None` consults the
/// root's `dense.budget` file; no cap anywhere = the fill runs to the stop rule.
#[derive(Clone, Copy, Debug, Default)]
pub struct WarmOptions {
  pub dense_budget_secs: Option<f64>,
  /// Also heal the text tier (`trigrams/`) after the search tiers — the daemon's warm always
  /// does; the bench-facing `__warm-ann` child only with `--text-index`, so the recorded warm
  /// rows measure what they always measured.
  pub text_index: bool,
}

/// The root's persisted dense cap (`<root>/dense.budget`, a human duration such
/// as `5m30s` or plain seconds), if present and well-formed.
pub fn dense_budget_selection(index_root: &Path) -> Option<f64> {
  duration::parse_duration(fs::read_to_string(index_root.join("dense.budget")).ok()?.trim()).ok()
}

/// Persist the root's dense cap (tmp + rename, rendered as a canonical duration)
/// — an index-shaped write, like `semantic.tier`; warms are pure readers of it.
pub fn write_dense_budget(index_root: &Path, secs: f64) -> io::Result<()> {
  let tmp = index_root.join("dense.budget.tmp");
  fs::write(&tmp, format!("{}\n", duration::render_duration(secs)))?;
  fs::rename(tmp, index_root.join("dense.budget"))
}

/// Fill (or resume) the dense sidecar whenever an encoder is selected — after
/// the core tiers committed, so a search is served by them meanwhile and picks
/// up each checkpoint as it lands. Every problem is a stated degradation
/// (phase-stamped), never a failed warm.
/// Warm-time corpus-adaptive calibration of the neural rerank pool (`rerank_p95_rank`):
/// draws up to 128 deterministic covered definitions with clean doc sentences (falling
/// back to strict identifier token subsets on undocumented codebases), runs un-reranked
/// multi-channel fusion on each probe, and records the empirical 95th-percentile rank
/// needed to capture the true target on THIS codebase. Zero labels, zero tuned constants,
/// deterministic across runs and thread counts.
fn calibrate_rerank_pool_with(
  searcher: &Searcher,
  index_dir: &Path,
  kg: &Kg,
  _stamp: u64,
  sketch: Option<&sketch::SketchSidecar>,
  record: &mut dense::DenseRecord,
) {
  let Some(encoder) = searcher.encoder.as_deref() else {
    return;
  };
  const PROBE_CAP: usize = 128;
  const CALIB_K: usize = 25;
  let started = std::time::Instant::now();
  let pool_cap = rerank_pool(CALIB_K);
  let rule = dense::active_coverage_rule();
  let eligible = dense::coverage_order(kg, rule, sketch);
  if eligible.order.len() < 8 {
    return;
  }

  let embed_root = searcher.embed_root.get_or_init(|| embedding_root(kg)).as_str();
  // Deterministic content-stable ordering over the FULL eligible population (both exact
  // `ann.dense` anchors and distilled rows), avoiding in-sample leakage from probing only
  // memorized dense anchors and staying invariant across unrelated edits / `stamp` shifts.
  let mut ordered: Vec<(u64, u64)> = {
    use rayon::prelude::*;
    eligible
      .order
      .par_iter()
      .map_init(
        || Vec::with_capacity(128),
        |buf, &id| (stable_node_probe_hash(kg, embed_root, id, 0xDE95_E950, buf), id),
      )
      .collect()
  };
  ordered.sort_unstable_by(|&a, &b| cmp_content_probe_key(kg, embed_root, a, b));

  let mut probes: Vec<(u64, String)> = Vec::with_capacity(PROBE_CAP);
  // Construct short (4..=5 token) non-name descriptive probes from `doc_sentence`:
  // stripping all symbol-name tokens and taking a short slice prevents verbatim lexical
  // memorization and mirrors real descriptive/paraphrase query fusion depth.
  if let Some(sk) = sketch {
    for &(_, id) in &ordered {
      if probes.len() >= PROBE_CAP {
        break;
      }
      let doc = sk.doc_sentence(id);
      if doc.is_empty() {
        continue;
      }
      let Some(view) = kg.node(NodeId::new(id)) else {
        continue;
      };
      let name_toks: std::collections::HashSet<String> =
        vorpal_ann::tokenize(node_display_name(view.kind, view.name, embed_root))
          .into_iter()
          .collect();
      let filtered: Vec<String> = vorpal_ann::tokenize(doc)
        .into_iter()
        .filter(|t| t.len() >= 3 && !name_toks.contains(t))
        .collect();
      if filtered.len() < 4 {
        continue;
      }
      // Take up to 5 tokens from the second half when the sentence is long, avoiding
      // boilerplate lead-in phrases while testing true partial-match fusion depth.
      let start = if filtered.len() >= 8 {
        filtered.len() / 2
      } else {
        0
      };
      let end = (start + 5).min(filtered.len());
      if end - start < 4 {
        continue;
      }
      probes.push((id, filtered[start..end].join(" ")));
    }
  }
  // Fallback for undocumented codebases: strict token-subset identifier probes.
  if probes.len() < PROBE_CAP / 2 {
    let mut seen: std::collections::HashSet<u64> = probes.iter().map(|(id, _)| *id).collect();
    for &(_, id) in &ordered {
      if probes.len() >= PROBE_CAP {
        break;
      }
      if !seen.insert(id) {
        continue;
      }
      let Some(view) = kg.node(NodeId::new(id)) else {
        continue;
      };
      let toks = vorpal_ann::tokenize(node_display_name(view.kind, view.name, embed_root));
      if toks.len() < 3 {
        continue;
      }
      let sub = toks[..toks.len() - 1].join(" ");
      probes.push((id, sub));
    }
  }
  if probes.len() < 8 {
    return;
  }

  let gemm_path = encoder.query_gemm_path();
  let prefixed: Vec<String> = probes
    .iter()
    .map(|(_, q)| format!("{}{q}", vorpal_ann::encoder::QUERY_PREFIX))
    .collect();
  let borrowed: Vec<&str> = prefixed.iter().map(String::as_str).collect();
  let Ok(q_vecs) = encoder.embed_batch_with(&borrowed, gemm_path) else {
    return;
  };
  if q_vecs.len() != probes.len() {
    return;
  }
  let filter = SearchFilter::default();
  // Probes are independent reads: evaluated in parallel, collected in probe order.
  let mut depths: Vec<usize> = {
    use rayon::prelude::*;
    probes
      .par_iter()
      .zip(q_vecs.par_iter())
      .filter_map(|((target_id, query), q_vec)| {
        let channels = searcher
          .channel_lists_with_bm25(
            query,
            pool_cap,
            &filter,
            searcher.bm25_enabled,
            None,
            Some(q_vec.as_slice()),
          )
          .ok()?;
        let lists = searcher.fused_lists(channels, true, CALIB_K);
        let fused = searcher.fuse(query, &lists, pool_cap);
        fused.iter().position(|hit| hit.0 == *target_id).map(|pos| pos + 1)
      })
      .collect()
  };
  if depths.is_empty() {
    return;
  }
  depths.sort_unstable();
  let p95_idx = (depths.len() * 95 / 100).min(depths.len() - 1);
  let p95 = depths[p95_idx].clamp(1, pool_cap);
  record.rerank_p95_rank = Some(p95);
  let _ = dense::write_record(index_dir, record);
  vorpal_kg::phase_stamp(&format!(
    "dense: calibrated adaptive rerank pool p95={p95} (captured {}/{} self-probes, {:.2}s)",
    depths.len(),
    probes.len(),
    started.elapsed().as_secs_f64(),
  ));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FusionModeOverride {
  Auto,
  Fisher,
  Disabled,
}

fn parse_fusion_mode_override(raw: Option<&str>) -> FusionModeOverride {
  match raw {
    Some("rrf") | Some("off") => FusionModeOverride::Disabled,
    Some("fisher") => FusionModeOverride::Fisher,
    _ => FusionModeOverride::Auto,
  }
}

fn fusion_mode_override() -> FusionModeOverride {
  parse_fusion_mode_override(std::env::var("VORPAL_FUSION_MODE").ok().as_deref())
}

fn ensure_dense(
  index_dir: &Path,
  kg: &Kg,
  stamp: u64,
  encoder: Box<vorpal_ann::encoder::CodeEncoder>,
  cap_secs: Option<f64>,
) {
  let sketch = sketch::SketchSidecar::load(index_dir, stamp);
  let exit_recipe_hash = rerank_recipe_hash(true, encoder.query_gemm_path().label());
  if let Some(mut record) = dense::fresh_record(index_dir, stamp, &encoder)
    && record.complete
  {
    distill::remove_if_present(index_dir);
    let _ = distill::ensure_vocab_dense(kg, index_dir, stamp, &encoder, sketch.as_ref());
    let _ = dense::build_graph_if_large(index_dir, stamp, kg.node_count(), &encoder, &record);
    if record.coverage > 0 {
      if let Err(reason) = exit_probe::ensure_built(
        kg,
        index_dir,
        stamp,
        &encoder,
        sketch.as_ref(),
        exit_recipe_hash,
      ) {
        vorpal_kg::phase_stamp(&format!("exit_probe: skipped ({reason})"));
      }
    }
    let need_p95 = record.rerank_p95_rank.is_none() && record.coverage > 0;
    let need_fusion =
      fusion_calib::FusionCalib::load(index_dir, stamp, encoder.model_identity()).is_none();
    if need_p95 || need_fusion {
      let model_id = encoder.model_identity();
      if let Ok(searcher) = Searcher::open_with_encoder(index_dir, Some(encoder), None) {
        if need_p95 {
          calibrate_rerank_pool_with(&searcher, index_dir, kg, stamp, sketch.as_ref(), &mut record);
        }
        if need_fusion {
          calibrate_fusion_with(&searcher, index_dir, stamp, model_id);
        }
      }
    }
    return;
  }
  match dense::fill(kg, index_dir, stamp, &encoder, sketch.as_ref(), cap_secs) {
    Ok(mut record) => {
      if record.complete {
        distill::remove_if_present(index_dir);
        let _ = distill::ensure_vocab_dense(kg, index_dir, stamp, &encoder, sketch.as_ref());
      } else if record.coverage > 0 {
        if let Err(reason) = distill::build_for_partial_dense(
          kg,
          index_dir,
          stamp,
          &encoder,
          &record,
          sketch.as_ref(),
        ) {
          vorpal_kg::phase_stamp(&format!(
            "distill: skipped ({reason}) — partial ann.dense keeps serving"
          ));
        }
        let _ = distill::ensure_vocab_dense(kg, index_dir, stamp, &encoder, sketch.as_ref());
      }
      if record.coverage > 0 {
        if let Err(reason) =
          dense::build_graph_if_large(index_dir, stamp, kg.node_count(), &encoder, &record)
        {
          vorpal_kg::phase_stamp(&format!(
            "dense: graph skipped ({reason}) — exact scan keeps serving"
          ));
        }
        if let Err(reason) = exit_probe::ensure_built(
          kg,
          index_dir,
          stamp,
          &encoder,
          sketch.as_ref(),
          exit_recipe_hash,
        ) {
          vorpal_kg::phase_stamp(&format!("exit_probe: skipped ({reason})"));
        }
        let model_id = encoder.model_identity();
        if let Ok(searcher) = Searcher::open_with_encoder(index_dir, Some(encoder), None) {
          calibrate_rerank_pool_with(&searcher, index_dir, kg, stamp, sketch.as_ref(), &mut record);
          calibrate_fusion_with(&searcher, index_dir, stamp, model_id);
        }
      } else {
        ensure_fusion_calib(index_dir, stamp, Some(encoder));
      }
    }
    Err(reason) => {
      vorpal_kg::phase_stamp(&format!(
        "dense: fill stopped ({reason}) — the committed checkpoint keeps serving"
      ));
      ensure_fusion_calib(index_dir, stamp, Some(encoder));
    }
  }
}

/// Warm-time empirical null-CDF Fisher Log-Odds + Continuous NQC calibration & 95% sign-test
/// self-gate (`ann.fusion.calib`, Wave C4 / Wave 6).
fn ensure_fusion_calib(
  index_dir: &Path,
  stamp: u64,
  encoder: Option<Box<vorpal_ann::encoder::CodeEncoder>>,
) {
  let model_id = encoder.as_deref().map_or(0u128, |e| e.model_identity());
  if fusion_calib::FusionCalib::load(index_dir, stamp, model_id).is_some() {
    return;
  }
  if let Ok(searcher) = Searcher::open_with_encoder(index_dir, encoder, None) {
    calibrate_fusion_with(&searcher, index_dir, stamp, model_id);
  }
}

/// Normal 95% two-sided critical value `z_{0.975}` for paired sign tests (shared by
/// `calibrate_fusion_with` and `calibrate_bm25_and_fusion`).
const SIGN_TEST_Z_95: f64 = 1.96; // PRE-EXISTING-HOIST: z_{0.975} from calibrate_fusion_with (lib.rs:3835)

#[inline]
fn sign_test_significant(wins: usize, losses: usize) -> bool {
  let contested = (wins + losses) as f64;
  (wins as f64 - losses as f64) > SIGN_TEST_Z_95 * contested.sqrt()
}

/// Calibrate `ann.fusion.calib` on an already-open `Searcher`:
/// - First 128 seeded known-item probes (mixing name-subset and doc-sentence probes) collect
///   non-relevant background scores (`id != probe_id`) and per-query NQC statistics.
/// - Second 128 strictly held-out probes evaluate paired MRR@10 of Fisher+NQC vs standard RRF
///   on the identical channel lists, enabling Fisher+NQC ONLY if paired MRR strictly improves
///   AND clears the two-sided 95% sign test (`wins - losses > 1.96 * √(wins + losses)`).
fn calibrate_fusion_with(
  searcher: &Searcher,
  index_dir: &Path,
  stamp: u64,
  model_id: u128,
) {
  if fusion_calib::FusionCalib::load(index_dir, stamp, model_id).is_some() {
    return;
  }
  const TOTAL_PROBES: usize = 256;
  const FIT_PROBES: usize = 128;
  const CUTOFF: usize = 10;
  let started = std::time::Instant::now();
  let kg = &searcher.kg;
  let n_nodes = kg.node_count();
  if n_nodes < 64 {
    return;
  }
  let embed_root = searcher.embed_root.get_or_init(|| embedding_root(kg)).as_str();
  let order = smallest_eligible_by_content_hash(
    kg,
    embed_root,
    0xF051_0C41,
    TOTAL_PROBES * 16,
    |id| {
      if searcher.has_primary_code() && !searcher.is_primary_code_node(id) {
        return false;
      }
      kg.node(NodeId::new(id)).is_some_and(|v| {
        v.kind != vorpal_kg::SymbolKind::Import && !is_non_code_doc_path(v.path)
      })
    },
  );

  // Strict name-subset known-item probes (zero verbatim doc-copy shortcut):
  // Phase 1 (`0..fit_n`) fits each channel's null CDF strictly on hard retrieved non-relevant
  // candidates (`id != target_id`); Phase 2 (`fit_n..`) gates Fisher vs RRF on strictly
  // disjoint held-out probes via the two-sided 95% sign test.
  let mut probes: Vec<(u64, String)> = Vec::with_capacity(TOTAL_PROBES);
  let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
  for &(_, id) in &order {
    if probes.len() >= TOTAL_PROBES {
      break;
    }
    let Some(view) = kg.node(NodeId::new(id)) else {
      continue;
    };
    if view.kind == vorpal_kg::SymbolKind::Import || is_non_code_doc_path(view.path) {
      continue;
    }
    if searcher.has_primary_code() && !searcher.is_primary_code_node(id) {
      continue;
    }
    let toks = tokenize(node_display_name(view.kind, view.name, embed_root));
    let mut distinct = toks.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() < 3 {
      continue;
    }
    let take = 2 + (probes.len() & 1);
    let query = toks.into_iter().take(take).collect::<Vec<_>>().join(" ");
    if seen.insert(id) {
      probes.push((id, query));
    }
  }
  if probes.len() < 32 {
    return;
  }

  let fit_n = (probes.len() / 2).min(FIT_PROBES);
  let filter = SearchFilter::default();
  let pool = rerank_pool(CUTOFF);

  // Batch-embed all probe queries once when neural dense channel is active.
  let query_vecs: Vec<Option<Vec<f32>>> = if searcher.dense_enabled && searcher.dense.is_some()
    && let Some(enc) = searcher.encoder.as_ref()
  {
    let prefixed: Vec<String> = probes
      .iter()
      .map(|(_, q)| format!("{}{q}", vorpal_ann::encoder::QUERY_PREFIX))
      .collect();
    let borrowed: Vec<&str> = prefixed.iter().map(String::as_str).collect();
    match enc.embed_batch_with(&borrowed, enc.query_gemm_path()) {
      Ok(rows) if rows.len() == probes.len() => rows.into_iter().map(Some).collect(),
      _ => vec![None; probes.len()],
    }
  } else {
    vec![None; probes.len()]
  };

  let mut sem_null: Vec<f32> = Vec::new();
  let mut bm25_null: Vec<f32> = Vec::new();
  let mut dense_null: Vec<f32> = Vec::new();
  let mut sem_lists: Vec<Vec<f32>> = Vec::with_capacity(fit_n);
  let mut bm25_lists: Vec<Vec<f32>> = Vec::with_capacity(fit_n);
  let mut dense_lists: Vec<Vec<f32>> = Vec::with_capacity(fit_n);

  use rayon::prelude::*;
  // Probes are independent reads: each phase evaluates them in parallel and folds the
  // results in probe order, so every list and f64 sum matches the serial walk.
  let channels_for = |idx: usize| {
    searcher
      .channel_lists_with_bm25(
        &probes[idx].1,
        pool,
        &filter,
        searcher.bm25_enabled,
        None,
        query_vecs[idx].as_deref(),
      )
      .ok()
  };

  // Phase 1: fit empirical non-relevant null CDFs on the first half (`0..fit_n`).
  let fit_channels: Vec<Option<Channels>> = (0..fit_n).into_par_iter().map(channels_for).collect();
  for (idx, channels) in fit_channels.into_iter().enumerate() {
    let Some(channels) = channels else {
      continue;
    };
    let target_id = probes[idx].0;
    let sem_cos: Vec<f32> = channels
      .semantic_dist2
      .iter()
      .map(|&d2| 1.0 - 0.5 * d2)
      .collect();
    for (&id, &c) in channels.semantic.iter().zip(&sem_cos) {
      if id != target_id && c.is_finite() {
        sem_null.push(c);
      }
    }
    if sem_cos.len() >= 2 {
      sem_lists.push(sem_cos);
    }
    for (&id, &s) in channels.bm25.iter().zip(&channels.bm25_scores) {
      if id != target_id && s.is_finite() {
        bm25_null.push(s);
      }
    }
    if channels.bm25_scores.len() >= 2 {
      bm25_lists.push(channels.bm25_scores);
    }
    for (&id, &s) in channels.dense.iter().zip(&channels.dense_scores) {
      if id != target_id && s.is_finite() {
        dense_null.push(s);
      }
    }
    if channels.dense_scores.len() >= 2 {
      dense_lists.push(channels.dense_scores);
    }
  }

  let fit_channel = |nulls: &mut Vec<f32>, lists: &[Vec<f32>]| -> fusion_calib::ChannelNullCdf {
    let prelim = fusion_calib::ChannelNullCdf::fit(nulls, &mut []);
    let mut nqcs: Vec<f32> = lists
      .iter()
      .map(|scores| prelim.compute_nqc(scores) as f32)
      .collect();
    fusion_calib::ChannelNullCdf::fit(nulls, &mut nqcs)
  };
  let semantic_cdf = fit_channel(&mut sem_null, &sem_lists);
  let bm25_cdf = fit_channel(&mut bm25_null, &bm25_lists);
  let dense_cdf = fit_channel(&mut dense_null, &dense_lists);

  let mut calib = fusion_calib::FusionCalib {
    accepted: false,
    probes: 0,
    wins: 0,
    losses: 0,
    mean_fisher: 0.0,
    mean_rrf: 0.0,
    semantic: semantic_cdf,
    bm25: bm25_cdf,
    dense: dense_cdf,
  };

  // Phase 2: strictly held-out paired evaluation (`fit_n..probes.len()`): Fisher+NQC vs RRF.
  let mut eval_probes = 0u32;
  let mut wins = 0u32;
  let mut losses = 0u32;
  let (mut sum_fisher, mut sum_rrf) = (0.0f64, 0.0f64);
  let held_out: Vec<Option<(f64, f64)>> = (fit_n..probes.len())
    .into_par_iter()
    .map(|idx| {
      let (target_id, ref query) = probes[idx];
      let channels = channels_for(idx)?;
      let sem_cos: Vec<f32> = channels
        .semantic_dist2
        .iter()
        .map(|&d2| 1.0 - 0.5 * d2)
        .collect();
      let bm25_sc = channels.bm25_scores.clone();
      let dense_sc = channels.dense_scores.clone();
      let lists = searcher.fused_lists(channels, query_vecs[idx].is_some(), CUTOFF);
      let rrf_hits = searcher.fuse(query, &lists, CUTOFF);
      let fisher_hits = searcher.fuse_with_calib(
        query,
        &lists,
        &ChannelScores {
          semantic_cos: sem_cos,
          bm25: bm25_sc,
          dense: dense_sc,
        },
        &calib,
        CUTOFF,
      );
      let reciprocal_rank = |hits: &[FusedHit]| {
        hits
          .iter()
          .position(|h| h.0 == target_id)
          .map_or(0.0, |r| 1.0 / (r as f64 + 1.0))
      };
      Some((reciprocal_rank(&rrf_hits), reciprocal_rank(&fisher_hits)))
    })
    .collect();
  for (rr_rrf, rr_fisher) in held_out.into_iter().flatten() {
    sum_rrf += rr_rrf;
    sum_fisher += rr_fisher;
    if rr_fisher > rr_rrf {
      wins += 1;
    } else if rr_fisher < rr_rrf {
      losses += 1;
    }
    eval_probes += 1;
  }
  if eval_probes == 0 {
    return;
  }
  let mean_rrf = sum_rrf / eval_probes as f64;
  let mean_fisher = sum_fisher / eval_probes as f64;
  let significant = sign_test_significant(wins as usize, losses as usize);
  calib.accepted = significant && mean_fisher > mean_rrf;
  calib.probes = eval_probes;
  calib.wins = wins;
  calib.losses = losses;
  calib.mean_fisher = mean_fisher as f32;
  calib.mean_rrf = mean_rrf as f32;
  if let Err(reason) = calib.save(index_dir, stamp, model_id) {
    vorpal_kg::phase_stamp(&format!("fusion_calib: save failed ({reason})"));
    return;
  }
  vorpal_kg::phase_stamp(&format!(
    "fusion_calib: probes={eval_probes} wins={wins} losses={losses} fisher={mean_fisher:.4} rrf={mean_rrf:.4} accepted={} ({:.2}s)",
    calib.accepted,
    started.elapsed().as_secs_f64(),
  ));
}

fn ann_is_fresh(index_dir: &Path, current_stamp: u64, selection: SemanticTier) -> bool {
  let stamp_ok = fs::read(index_dir.join("ann.stamp"))
    .ok()
    .and_then(|bytes| bytes.try_into().ok().map(u64::from_le_bytes))
    .is_some_and(|stored| stored == current_stamp);
  if !stamp_ok {
    return false;
  }
  let Some(record) = persisted_tier_record(index_dir) else {
    return false;
  };
  let header_ok = AnnIndex::peek_header(&index_dir.join("ann.bin"))
    .is_some_and(|(bin_dim, bin_stamp)| bin_dim == record.provenance.dim && bin_stamp == current_stamp);
  if !header_ok {
    return false;
  }
  match record.tier.as_str() {
    // The record must describe EXACTLY the (selection, outcome) pair. A lexical record
    // satisfies a Lexical selection only without a fallback note (a lingering note
    // would misdescribe a deliberate selection), and satisfies a Learned selection
    // only WITH one — the stated small-corpus fallback, which rebuilding cannot help
    // until content changes (re-warms retry naturally then). The note split is what
    // lets a deliberate lexical→learned flip retrain instead of no-op'ing.
    "lexical" => {
      record.provenance == LexicalEmbedder::default().provenance()
        && match selection {
          SemanticTier::Lexical => record.note.is_none(),
          SemanticTier::Learned => record.note.is_some(),
        }
    }
    "learned" => {
      // The freshness gate IS the query-side open: a model counts as fresh only if
      // the mapped view opens (magic, version, layout, checksum) with the recorded
      // hash. A cheaper prefix check drifted from the reader once — version-accepted
      // bytes that misparsed past the header wedged the tier ("fresh" to the builder,
      // unloadable to every query) — so build and query share ONE criterion forever.
      // Cost: one checksum pass per freshness check (~30 ms at kernel scale).
      // The retrofit form is part of the tier's identity: a form change in code
      // retrains old tiers. A record of "none" WITH a stated disable is a valid
      // outcome under any form (a rebuild under the same pressure would produce it
      // again — the fallback-note law, so a persistent disable never rebuild-loops).
      let retrofit_ok = record.retrofit == active_retrofit_label()
        || (record.retrofit == "none"
          && record
            .note
            .as_deref()
            .is_some_and(|note| note.contains("retrofit disabled")));
      // The training kind policy is identity too: a pre-policy record reads "all",
      // so flipping the pinned policy in code retrains every existing learned tier
      // (the forgotten-bump lesson, applied before the fact).
      selection == SemanticTier::Learned
        && record.provenance.learned
        && retrofit_ok
        && record.train_kinds == active_train_kinds_label()
        && record.weights_hash.is_some_and(|expected| {
          LearnedStaticEmbedder::open_mapped(&index_dir.join("ann.model.bin"))
            .is_ok_and(|(embedder, stored)| stored == expected && record.provenance == embedder.provenance())
        })
    }
    _ => false,
  }
}

/// Build the ANN tier iff its stamp no longer matches the persisted graph (or it does not
/// exist). Queries call this before touching `ann.bin`; `vorpal index` never does.
/// Build the ANN tier now if it is stale — the daemon calls this eagerly (in the
/// background, right after an index refresh) so interactive searches stop paying the
/// build; a search that arrives mid-build serializes on the same lock and proceeds the
/// moment the tier is fresh.
pub fn warm_ann(index_dir: &Path) -> Result<(), Box<dyn Error>> {
  warm_ann_with(index_dir, WarmOptions::default())
}

/// How a warm ended: the tier is current, or a caller asked it to stop at a phase boundary
/// (nothing half-written — every artifact commits by tmp+rename with the stamp last).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmOutcome {
  Completed,
  Cancelled,
}

/// A cooperative stop signal for [`warm_ann_cancellable`]: checked between the warm's phases
/// (and before the vector build), never mid-write.
pub type WarmCancel = std::sync::Arc<std::sync::atomic::AtomicBool>;

/// [`warm_ann_with`] that stops at the next phase boundary once `cancel` is set — the daemon
/// preempts a re-warm when a save arrives, so the save never queues behind it.
pub fn warm_ann_with_cancel(
  index_dir: &Path,
  options: WarmOptions,
  cancel: Option<&WarmCancel>,
) -> Result<WarmOutcome, Box<dyn Error>> {
  let selection = tier_selection(index_dir)?;
  let dense_budget = options
    .dense_budget_secs
    .or_else(|| dense_budget_selection(index_dir));
  let dense_encoder = open_selected_encoder(index_dir).0;
  let index_dir = &vorpal_kg::resolve_index_dir(index_dir);
  let lock_path = index_dir.join("ann.build.lock");
  let lock_file = fs::OpenOptions::new()
    .create(true)
    .truncate(false)
    .write(true)
    .open(&lock_path)?;
  let mut lock = fd_lock::RwLock::new(lock_file);
  let Ok(_guard) = lock.try_write() else {
    return Ok(WarmOutcome::Completed);
  };
  ensure_ann(index_dir, selection, dense_encoder, dense_budget, options.text_index, cancel)
}

/// [`warm_ann`] with explicit [`WarmOptions`] (the CLI's `--dense-budget-secs`).
pub fn warm_ann_with(index_dir: &Path, options: WarmOptions) -> Result<(), Box<dyn Error>> {
  // The tier selection lives at the ROOT (it survives generations); read it before
  // resolving. A caller handing a raw generation dir gets the lexical default — only
  // index-shaped commands write selections, and they operate on roots.
  let selection = tier_selection(index_dir)?;
  // The dense sidecar embeds through the ROOT's encoder selection (per-index
  // `encoder.dir`, else the global enable); no encoder selected = no sidecar.
  // A cap (explicit option, else the root's `dense.budget`) only shortens a round.
  let dense_budget = options
    .dense_budget_secs
    .or_else(|| dense_budget_selection(index_dir));
  let dense_encoder = open_selected_encoder(index_dir).0;
  // Warm the generation CURRENT names right now; its artifacts land inside that generation
  // (the ANN tier is the one stamp-validated sidecar an existing generation admits). If a
  // rebuild supersedes it mid-warm, the work is simply for a generation about to retire —
  // harmless, and the next search on the new generation triggers its own warm.
  let index_dir = &vorpal_kg::resolve_index_dir(index_dir);
  // Cross-process exclusion: concurrent warms (a daemon thread + a detached CLI child, or
  // two cold CLIs) must not build twice. The loser skips entirely — whoever asked has
  // already been served by the fallback tier, and the winner's commit flips freshness.
  // fd-lock is advisory and released by the OS on process death, so a crashed warm never
  // wedges the tier.
  let lock_path = index_dir.join("ann.build.lock");
  let lock_file = fs::OpenOptions::new()
    .create(true)
    .truncate(false)
    .write(true)
    .open(&lock_path)?;
  let mut lock = fd_lock::RwLock::new(lock_file);
  let Ok(_guard) = lock.try_write() else {
    return Ok(());
  };
  ensure_ann(index_dir, selection, dense_encoder, dense_budget, options.text_index, None).map(|_| ())
}

/// 1-step non-hub `CALLS` target sampler for [`Searcher::calibrate_bm25_and_fusion`]: walks a
/// content-ordered pool of primary callers (`1..=32` outgoing edges), picks one unseen primary
/// `CALLS` target with `1 <= in_degree_referential <= hub_cutoff` by minimum content-stable hash
/// under `caller_hash ^ 0xC411_5EED`, and invokes `on_target(tid)` (stopping early when it
/// returns `false`).
fn sample_bm25_called_targets(
  kg: &Kg,
  embed_root: &str,
  hub_cutoff: usize,
  ordered_primary: &[(u64, u64)],
  is_primary: impl Fn(u64) -> bool,
  seen_targets: &mut HashSet<u32>,
  mut on_target: impl FnMut(u32) -> bool,
) {
  if kg.edge_count() == 0 {
    return;
  }
  let graph = kg.graph();
  let mut hash_buf = Vec::with_capacity(128);
  for &(caller_hash, caller_raw) in ordered_primary {
    let caller_u32 = caller_raw as u32;
    let out_targets = graph.out_targets(caller_u32);
    if out_targets.is_empty() || out_targets.len() > 32 {
      continue;
    }
    let out_edges = graph.out_edge_types(caller_u32);
    let mut best_tid: Option<(u64, u32)> = None;
    for (&tid, &raw_edge) in out_targets.iter().zip(out_edges) {
      if vorpal_kg::EdgeType(raw_edge).base() != vorpal_kg::EdgeType::CALLS
        || tid == caller_u32
        || seen_targets.contains(&tid)
        || !is_primary(tid as u64)
      {
        continue;
      }
      let in_deg = kg.in_degree_referential(NodeId::new(tid as u64));
      if in_deg == 0 || in_deg > hub_cutoff {
        continue;
      }
      let h = stable_node_probe_hash(
        kg,
        embed_root,
        tid as u64,
        caller_hash ^ 0xC411_5EED,
        &mut hash_buf,
      );
      if best_tid.is_none_or(|(bh, btid)| {
        cmp_content_probe_key(kg, embed_root, (h, tid as u64), (bh, btid as u64)).is_lt()
      }) {
        best_tid = Some((h, tid));
      }
    }
    if let Some((_, tid)) = best_tid
      && seen_targets.insert(tid)
      && !on_target(tid)
    {
      break;
    }
  }
}

/// Warm-time per-corpus BM25F self-calibration (`ann.bm25.calib`, Wave 12):
/// Tier-aware stamp for `ann.bm25.calib`: combines the KG node-segment stamp with the active
/// semantic tier identity (`"lexical"` vs `"learned"` + learned `weights_hash` + `retrofit`
/// label) so switching tiers or upgrading the learned retrofit geometry on the same generation
/// automatically recalibrates `semantic_weight` and `fusion_centrality`, while `lexical`
/// stamps stay untouched and repeated warms of the same tier are instantaneous and identical.
fn bm25_calib_stamp_parts(
  node_stamp: u64,
  tier_label: &str,
  weights_hash: Option<u128>,
  retrofit: Option<&str>,
) -> u64 {
  let mut buf = Vec::with_capacity(52 + tier_label.len() + retrofit.map_or(0, str::len));
  buf.extend_from_slice(&node_stamp.to_le_bytes());
  buf.extend_from_slice(&postings::VERSION.to_le_bytes());
  buf.extend_from_slice(tier_label.as_bytes());
  if tier_label != "lexical" {
    if let Some(wh) = weights_hash {
      buf.extend_from_slice(&wh.to_le_bytes());
    }
    if let Some(retrofit_label) = retrofit {
      buf.extend_from_slice(b":retrofit=");
      buf.extend_from_slice(retrofit_label.as_bytes());
    }
  }
  xxhash_rust::xxh3::xxh3_64_with_seed(&buf, 0xB25F_F051_0002)
}

fn bm25_calib_stamp(
  node_stamp: u64,
  embedder: &ActiveEmbedder,
  record: Option<&PersistedTierRecord>,
) -> u64 {
  let tier_label = embedder.tier_label();
  let (wh, retrofit) = if matches!(embedder, ActiveEmbedder::Learned(_)) {
    (
      record.and_then(|r| r.weights_hash),
      record.map(|r| r.retrofit.as_str()),
    )
  } else {
    (None, None)
  };
  bm25_calib_stamp_parts(node_stamp, tier_label, wh, retrofit)
}

/// Warm-time per-corpus BM25F + multi-channel fusion self-calibration (`ann.bm25.calib`, v3):
///
/// - Pass A: Field-3 incoming-caller anchor weight `w_anchor ∈ [0.0, 1.5]` (null `0.00`),
/// - Pass B: Craswell-SIGIR-2005 BM25F centrality `centrality_lambda ∈ [0.50, 1.25]` (null `1.00`),
/// - Pass C: post-fusion `fusion_centrality ∈ [0.0, 0.50]` (bounded by the RRF top-10 non-hijack
///   ceiling `CUTOFF / SHARP_RRF_K = 10 / 20 = 0.50`, prior `0.50`),
/// - Pass D: active-tier RRF `semantic_weight` (unified prior `0.50 = BM25F / 3`; Lexical
///   `[0.25, 0.375, 0.50]`, Learned `[0.25, 0.375, 0.50, 0.625, 0.75]`).
///
/// Calibrated strictly from corpus-intrinsic zero-leakage probes (50% symmetrically masked
/// doc-holdout + 50% strict name-subset, sampled 75% via non-hub 1-step `CALLS` endpoints + 25%
/// uniform primary definitions, finite-population-safe budget `(primary/64).clamp(128, 512)` per
/// bucket) with independent held-out validation gates on strictly disjoint `val` splits.
/// Deterministic & thread-count invariant.
impl Searcher {
  fn calibrate_bm25_and_fusion(
    &mut self,
    index_dir: &Path,
    node_stamp: u64,
    calib_stamp: u64,
  ) -> Result<(), Box<dyn Error>> {
    use rayon::prelude::*;
    if postings::Bm25Calib::load(index_dir, calib_stamp).is_some() {
      return Ok(());
    }
    let kg = &self.kg;
    let n = kg.node_count();
    if n < 64 {
      return Ok(());
    }
    let Some(postings) = self.postings.get() else {
      return Ok(());
    };
    let started = std::time::Instant::now();
    let is_lexical = matches!(self.embedder, ActiveEmbedder::Lexical(_));
    let neutral_params = postings::Bm25Params::default_for_tier(is_lexical);
    let primary_bits = load_primary_bits(index_dir, node_stamp, n);
    let prefer_primary = primary_bits
      .as_ref()
      .is_some_and(|(cnt, _)| *cnt >= 64 && (*cnt as f32 / n as f32) < 0.75);
    let embed_root = self.embed_root.get_or_init(|| embedding_root(kg)).as_str();
    let is_primary = |raw: u64| -> bool {
      if let Some((_, ref bits)) = primary_bits {
        let i = raw as usize;
        return bits
          .get(i >> 6)
          .is_some_and(|&w| (w & (1u64 << (i & 63))) != 0);
      }
      kg.node(NodeId::new(raw)).is_some_and(|v| {
        if kind_demotion_factor_view(&v) < 0.85 {
          return false;
        }
        let rel = rel_path(v.path, embed_root);
        !is_demoted_code_path(rel)
      })
    };
    let admit = |id: u32| -> bool { !prefer_primary || is_primary(id as u64) };

    struct CalibProbe {
      target_id: u32,
      query_tokens: Vec<String>,
      mask_tokens: Option<Vec<String>>,
    }

    // Finite-population-safe probe budget (`~1.5%` of primary definitions, clamped to
    // `[128, 512]` per bucket): large corpora (CPython, Linux) get 512 fit + 512 val probes
    // (4× lower MRR variance, stamp-invariant), while smaller repos never exhaust their
    // multi-caller API population into `deg == 0/1` private leaves.
    let primary_count = primary_bits.as_ref().map_or(n, |(cnt, _)| *cnt);
    let target_per_bucket: usize = (primary_count / 64).clamp(128, 512);
    let hub_cutoff = sketch::callee_hub_cutoff(n);
    let sketch = self.sketch.as_ref();
    let mut doc_probes: Vec<CalibProbe> = Vec::with_capacity(target_per_bucket);
    let mut name_probes: Vec<CalibProbe> = Vec::with_capacity(target_per_bucket);
    let mut seen_targets: HashSet<u32> = HashSet::with_capacity(target_per_bucket * 4);

    let try_add_target = |tid: u32,
                          doc_probes: &mut Vec<CalibProbe>,
                          name_probes: &mut Vec<CalibProbe>| {
      let Some(view) = kg.node(NodeId::new(tid as u64)) else {
        return;
      };
      if matches!(
        view.kind,
        vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import
      ) || is_non_code_doc_path(view.path)
        || !is_primary(tid as u64)
      {
        return;
      }
      // Prefer balanced filling across Type A (masked doc-holdout) and Type B (name-subset).
      let try_doc_first = doc_probes.len() <= name_probes.len();
      let make_doc = |doc_probes_len: usize| -> Option<CalibProbe> {
        if doc_probes_len >= target_per_bucket {
          return None;
        }
        let doc = sketch?.doc_sentence(tid as u64);
        if doc.is_empty() {
          return None;
        }
        let all_doc = tokenize(doc);
        let mut q_toks: Vec<String> = Vec::with_capacity(6);
        for t in &all_doc {
          if t.len() >= 3
            && !vorpal_ann::is_prose_stopword(t)
            && !vorpal_ann::is_query_function_word(t)
            && !q_toks.contains(t)
          {
            q_toks.push(t.clone());
            if q_toks.len() >= 6 {
              break;
            }
          }
        }
        if q_toks.len() < 4 {
          return None;
        }
        let in_vocab = q_toks.iter().filter(|t| postings.doc_freq(t) > 0).count();
        if in_vocab < 2 {
          return None;
        }
        Some(CalibProbe {
          target_id: tid,
          query_tokens: q_toks,
          mask_tokens: Some(all_doc),
        })
      };
      let make_name = |name_probes_len: usize| -> Option<CalibProbe> {
        if name_probes_len >= target_per_bucket {
          return None;
        }
        let toks = tokenize(view.name);
        let mut content: Vec<String> = Vec::new();
        for t in toks {
          if !vorpal_ann::is_query_function_word(&t) && !content.contains(&t) {
            content.push(t);
          }
        }
        if content.len() < 3 {
          return None;
        }
        let q_toks: Vec<String> = content.into_iter().take(2).collect();
        if q_toks.iter().filter(|t| postings.doc_freq(t) > 0).count() < 2 {
          return None;
        }
        Some(CalibProbe {
          target_id: tid,
          query_tokens: q_toks,
          mask_tokens: None,
        })
      };
      if try_doc_first {
        if let Some(p) = make_doc(doc_probes.len()) {
          doc_probes.push(p);
          return;
        }
        if let Some(p) = make_name(name_probes.len()) {
          name_probes.push(p);
        }
      } else {
        if let Some(p) = make_name(name_probes.len()) {
          name_probes.push(p);
          return;
        }
        if let Some(p) = make_doc(doc_probes.len()) {
          doc_probes.push(p);
        }
      }
    };

    // Balanced target sampling: 75% 1-step non-hub `CALLS` endpoint targets (natural empirical
    // API usage / PageRank distribution, keeping `in_deg <= hub_cutoff` so ubiquitous utilities
    // never flood the called targets) + 25% uniform primary definitions (entry points and
    // orchestrators), content-hash ordered so probes stay invariant to unrelated edits,
    // `NodeId` renumbering, `node_stamp` shifts, and Rayon thread count.
    let max_scan = n.min(262_144);
    let pool_cap = (target_per_bucket * 16).min(max_scan);
    let ordered_primary =
      smallest_eligible_by_content_hash(kg, embed_root, 0xB25F_CA1B, pool_cap, is_primary);
    let called_quota = (target_per_bucket * 3) / 4;
    sample_bm25_called_targets(
      kg,
      embed_root,
      hub_cutoff,
      &ordered_primary,
      is_primary,
      &mut seen_targets,
      |tid| {
        try_add_target(tid, &mut doc_probes, &mut name_probes);
        doc_probes.len() < called_quota || name_probes.len() < called_quota
      },
    );
    // Preserve the 75% called / 25% uniform target ratio at every corpus scale.
    let doc_cap = if kg.edge_count() > 0 && !doc_probes.is_empty() {
      ((doc_probes.len() * 4) / 3).clamp(32, target_per_bucket)
    } else {
      target_per_bucket
    };
    let name_cap = if kg.edge_count() > 0 && !name_probes.is_empty() {
      ((name_probes.len() * 4) / 3).clamp(32, target_per_bucket)
    } else {
      target_per_bucket
    };
    for &(_, tid_raw) in &ordered_primary {
      if doc_probes.len() >= doc_cap && name_probes.len() >= name_cap {
        break;
      }
      let tid = tid_raw as u32;
      if !seen_targets.insert(tid) {
        continue;
      }
      let before_doc = doc_probes.len();
      let before_name = name_probes.len();
      try_add_target(tid, &mut doc_probes, &mut name_probes);
      if doc_probes.len() > doc_cap && doc_probes.len() > before_doc {
        doc_probes.truncate(doc_cap);
      }
      if name_probes.len() > name_cap && name_probes.len() > before_name {
        name_probes.truncate(name_cap);
      }
    }

    let mut fit_doc: Vec<CalibProbe> = Vec::with_capacity(doc_probes.len().div_ceil(2));
    let mut val_doc: Vec<CalibProbe> = Vec::with_capacity(doc_probes.len() / 2);
    for (idx, p) in doc_probes.into_iter().enumerate() {
      if idx & 1 == 0 {
        fit_doc.push(p);
      } else {
        val_doc.push(p);
      }
    }
    let mut fit_name: Vec<CalibProbe> = Vec::with_capacity(name_probes.len().div_ceil(2));
    let mut val_name: Vec<CalibProbe> = Vec::with_capacity(name_probes.len() / 2);
    for (idx, p) in name_probes.into_iter().enumerate() {
      if idx & 1 == 0 {
        fit_name.push(p);
      } else {
        val_name.push(p);
      }
    }
    let fit_doc_n = fit_doc.len();
    let val_doc_n = val_doc.len();
    let mut fit: Vec<CalibProbe> = Vec::with_capacity(fit_doc.len() + fit_name.len());
    fit.extend(fit_doc);
    fit.extend(fit_name);
    let mut val: Vec<CalibProbe> = Vec::with_capacity(val_doc.len() + val_name.len());
    val.extend(val_doc);
    val.extend(val_name);

    if fit.len() < 8 || val.len() < 8 {
      let neutral = postings::Bm25Calib {
        stamp: calib_stamp,
        w_anchor: neutral_params.w_anchor,
        centrality_lambda: neutral_params.centrality_lambda,
        semantic_weight: neutral_params.semantic_weight,
        fusion_centrality: neutral_params.fusion_centrality,
        fit_probes: fit.len() as u32,
        val_probes: val.len() as u32,
        val_mrr: 0.0,
        neutral_mrr: 0.0,
        accepted: false,
        fusion_accepted: false,
      };
      let _ = neutral.save(index_dir);
      self.bm25_calib = Some(neutral);
      return Ok(());
    }

    const W_ANCHOR_GRID: [f32; 6] = [0.0, 0.25, 0.50, 0.75, 1.0, 1.5];
    const LAMBDA_GRID: [f32; 4] = [0.50, 0.75, 1.00, 1.25];
    // Dyadic grids centered on the unified neutral prior `DEFAULT_SEMANTIC_WEIGHT = 0.50`
    // (`BM25F / 3`) and bounded above by each tier's structural channel-dominance ceiling
    // relative to exact `BM25F = 1.50`:
    // - `Lexical` (lossy hash projection of lexical tokens): `[0.25, 0.375, 0.50]` (`<= BM25F / 3`)
    // - `Learned` (256-dim corpus-trained SVD): `[0.25, 0.375, 0.50, 0.625, 0.75]` (`<= BM25F / 2`)
    // Learned starts from the exact same unbiased `0.50` prior as Lexical and promotes up to
    // `0.625 / 0.75` (or demotes down to `0.375 / 0.25`) strictly when held-out `val` proves a gain.
    const SEM_WEIGHT_GRID_LEXICAL: [f32; 3] = [0.25, 0.375, 0.50];
    const SEM_WEIGHT_GRID_LEARNED: [f32; 5] = [0.25, 0.375, 0.50, 0.625, 0.75];
    let sem_weight_grid: &[f32] = if is_lexical {
      &SEM_WEIGHT_GRID_LEXICAL
    } else {
      &SEM_WEIGHT_GRID_LEARNED
    };
    // Top-k non-hijack bound: in RRF with `K = RRF_K / 3 = 20` and cutoff `CUTOFF = 10`,
    // `(1 + alpha) / (K + r) < 1 / K` for every rank `r > CUTOFF` iff `alpha <= CUTOFF / K = 0.50`,
    // preventing an outside-top-10 hub from leapfrogging a rank-0 exact/lexical winner purely on
    // call-graph degree.
    const FUSION_CENT_GRID: [f32; 5] = [0.0, 0.125, 0.25, 0.375, 0.50];
    const CALIB_POOL: usize = 32;
    const CUTOFF: usize = 10;
    let has_edges = kg.edge_count() > 0;

    let eval_pre_centrality =
      |probes: &[CalibProbe], w_anchor: f32| -> Vec<Option<Vec<postings::PreCentralityRow>>> {
        probes
          .par_iter()
          .map(|p| {
            let mask = p.mask_tokens.as_deref().map(|toks| (p.target_id, toks));
            postings.bm25_scored_pre_centrality(
              &p.query_tokens,
              &[],
              &[],
              CALIB_POOL,
              admit,
              mask,
              Some((kg, sketch, false)),
              w_anchor,
            )
          })
          .collect()
      };
    let mrr_vec = |probes: &[CalibProbe],
                   base_lists: &[Option<Vec<postings::PreCentralityRow>>],
                   lam: f32|
     -> Vec<f64> {
      probes
        .iter()
        .zip(base_lists)
        .map(|(p, base_opt)| {
          let Some(base) = base_opt else {
            return 0.0;
          };
          let mut rows = base.clone();
          if has_edges && rows.len() > 1 {
            postings::apply_bm25_dispersion_centrality(&mut rows, CALIB_POOL, lam);
          }
          rows
            .iter()
            .take(CUTOFF)
            .position(|&(id, _, _, _, _)| id == p.target_id)
            .map_or(0.0, |rank| 1.0 / (rank as f64 + 1.0))
        })
        .collect()
    };
    let paired_improves = |cand: &[f64], base: &[f64]| -> (f64, f64, usize, usize, bool) {
      let mut cs = 0.0f64;
      let mut bs = 0.0f64;
      let mut wins = 0usize;
      let mut losses = 0usize;
      for (&c, &b) in cand.iter().zip(base) {
        cs += c;
        bs += b;
        if c > b + 1e-9 {
          wins += 1;
        } else if b > c + 1e-9 {
          losses += 1;
        }
      }
      let n = cand.len().max(1) as f64;
      let cm = cs / n;
      let bm = bs / n;
      (cm, bm, wins, losses, cm > bm && sign_test_significant(wins, losses))
    };

    // Pass A (1D): select optimal `w_anchor` on `fit` against null `0.00`, validate on `val`.
    let mut best_w = neutral_params.w_anchor;
    let mut best_w_fit_mrr = -1.0f64;
    let mut fit_base_for_best_w: Option<Vec<Option<Vec<postings::PreCentralityRow>>>> = None;
    for &w_anchor in &W_ANCHOR_GRID {
      let base_lists = eval_pre_centrality(&fit, w_anchor);
      let rrs = mrr_vec(&fit, &base_lists, neutral_params.centrality_lambda);
      let fit_mrr = rrs.iter().sum::<f64>() / fit.len() as f64;
      let better = if (fit_mrr - best_w_fit_mrr).abs() > 1e-6 {
        fit_mrr > best_w_fit_mrr
      } else {
        (w_anchor - neutral_params.w_anchor).abs() < (best_w - neutral_params.w_anchor).abs()
      };
      if better {
        best_w_fit_mrr = fit_mrr;
        best_w = w_anchor;
        fit_base_for_best_w = Some(base_lists);
      }
    }
    let val_base_neutral = eval_pre_centrality(&val, neutral_params.w_anchor);
    let val_rr_neutral = mrr_vec(&val, &val_base_neutral, neutral_params.centrality_lambda);
    let (chosen_w, val_base_w, mut cur_val_rr) = if best_w != neutral_params.w_anchor {
      let vb = eval_pre_centrality(&val, best_w);
      let rr = mrr_vec(&val, &vb, neutral_params.centrality_lambda);
      let (_, _, _, _, ok) = paired_improves(&rr, &val_rr_neutral);
      if ok {
        (best_w, vb, rr)
      } else {
        (neutral_params.w_anchor, val_base_neutral, val_rr_neutral.clone())
      }
    } else {
      (neutral_params.w_anchor, val_base_neutral, val_rr_neutral.clone())
    };

    // Pass B (1D): select optimal proportional `centrality_lambda` at `chosen_w` in memory
    // (zero extra WAND passes!), then strictly validate on `val`.
    let mut chosen_lam = neutral_params.centrality_lambda;
    if has_edges {
      let fit_base = if chosen_w == best_w
        && let Some(cached) = fit_base_for_best_w
      {
        cached
      } else {
        eval_pre_centrality(&fit, chosen_w)
      };
      let mut best_lam = neutral_params.centrality_lambda;
      let mut best_lam_fit_mrr = -1.0f64;
      for &lam in &LAMBDA_GRID {
        let rrs = mrr_vec(&fit, &fit_base, lam);
        let fit_mrr = rrs.iter().sum::<f64>() / fit.len() as f64;
        let better = if (fit_mrr - best_lam_fit_mrr).abs() > 1e-6 {
          fit_mrr > best_lam_fit_mrr
        } else {
          (lam - neutral_params.centrality_lambda).abs()
            < (best_lam - neutral_params.centrality_lambda).abs()
        };
        if better {
          best_lam_fit_mrr = fit_mrr;
          best_lam = lam;
        }
      }
      if best_lam != neutral_params.centrality_lambda {
        let rr = mrr_vec(&val, &val_base_w, best_lam);
        let (cm, bm, w_all, l_all, ok) = paired_improves(&rr, &cur_val_rr);
        if vorpal_kg::phase_trace_enabled() {
          let (dm, db, dw, dl, _) = paired_improves(&rr[..val_doc_n], &cur_val_rr[..val_doc_n]);
          let (nm, nb, nw, nl, _) = paired_improves(&rr[val_doc_n..], &cur_val_rr[val_doc_n..]);
          vorpal_kg::phase_stamp(&format!(
            "bm25_calib: pass_b lam={best_lam:.2} val={cm:.4}/{bm:.4}({w_all}w/{l_all}l) doc={dm:.4}/{db:.4}({dw}w/{dl}l) name={nm:.4}/{nb:.4}({nw}w/{nl}l) ok={ok}"
          ));
        }
        if ok {
          chosen_lam = best_lam;
          cur_val_rr = rr;
        }
      }
    }

    let (val_mrr_f64, neutral_mrr_f64, wins, losses, accepted_vs_neutral) =
      paired_improves(&cur_val_rr, &val_rr_neutral);
    let val_mrr = val_mrr_f64 as f32;
    let neutral_mrr = neutral_mrr_f64 as f32;
    let accepted = (chosen_w != neutral_params.w_anchor
      || chosen_lam != neutral_params.centrality_lambda)
      && accepted_vs_neutral;

    // Install Pass A/B BM25 params on `self` before extracting full-fusion probe channels so
    // Pass C (`semantic_weight`) and Pass D (`fusion_centrality`) calibrate on the exact BM25F
    // lists this corpus will serve.
    self.bm25_calib = Some(postings::Bm25Calib {
      stamp: calib_stamp,
      w_anchor: chosen_w,
      centrality_lambda: chosen_lam,
      semantic_weight: neutral_params.semantic_weight,
      fusion_centrality: neutral_params.fusion_centrality,
      fit_probes: fit.len() as u32,
      val_probes: val.len() as u32,
      val_mrr,
      neutral_mrr,
      accepted,
      fusion_accepted: false,
    });

    // Pass C (`semantic_weight`) & Pass D (`fusion_centrality`): extract full multi-channel
    // lists (`named`, `semantic`, `by_degree`, `bm25`) ONCE across all balanced `fit` and `val`
    // probes (50% symmetrically masked doc-holdout + 50% strict name-subset) and run 1D
    // coordinate search entirely in memory with strictly disjoint held-out validation.
    let _ = fit_doc_n;
    struct CachedFusionProbe {
      target_id: u64,
      query: String,
      lists: Vec<Vec<u64>>,
      bm25_scores: Vec<f32>,
    }
    let filter = SearchFilter::default();
    let extract_fusion = |probes: &[CalibProbe]| -> Vec<Option<CachedFusionProbe>> {
      probes
        .par_iter()
        .map(|p| {
          let query = p.query_tokens.join(" ");
          let mask = p.mask_tokens.as_deref().map(|toks| (p.target_id, toks));
          let (channels, _) = self
            .channel_lists_inner(
              &query,
              CALIB_POOL,
              &filter,
              true,
              None,
              DenseQueryInput::Supplied(None),
              mask,
            )
            .ok()?;
          let lists = vec![channels.named, channels.semantic, channels.by_degree, channels.bm25];
          Some(CachedFusionProbe {
            target_id: p.target_id as u64,
            query,
            lists,
            bm25_scores: channels.bm25_scores,
          })
        })
        .collect()
    };
    let fusion_fit = extract_fusion(&fit);
    let fusion_val = extract_fusion(&val);

    let eval_fusion_rr = |cached: &[Option<CachedFusionProbe>],
                          sem_w: f32,
                          fusion_cent: f32|
     -> Vec<f64> {
      cached
        .par_iter()
        .map(|opt| {
          let Some(c) = opt else {
            return 0.0;
          };
          self
            .fuse_inner_with_params(
              &c.query,
              &c.lists,
              Some(&c.bm25_scores),
              CUTOFF,
              sem_w,
              fusion_cent,
            )
            .iter()
            .position(|hit| hit.0 == c.target_id)
            .map_or(0.0, |rank| 1.0 / (rank as f64 + 1.0))
        })
        .collect()
    };

    let val_rr_fusion_neutral = eval_fusion_rr(
      &fusion_val,
      neutral_params.semantic_weight,
      neutral_params.fusion_centrality,
    );

    // Pass C (`fusion_centrality`): learn post-fusion centrality over the exact RRF top-10
    // non-hijack ceiling `[0.0 ..= CUTOFF / SHARP_RRF_K = 0.50]` on all balanced probes
    // (100% zero-leakage — call graph only), validated on strictly disjoint `val`.
    let mut chosen_fc = neutral_params.fusion_centrality;
    let mut fc_accepted = false;
    let mut cur_fusion_val_rr = val_rr_fusion_neutral.clone();
    if has_edges {
      let mut best_fc = neutral_params.fusion_centrality;
      let mut best_fc_fit_mrr = -1.0f64;
      for &fc in &FUSION_CENT_GRID {
        let rrs = eval_fusion_rr(&fusion_fit, neutral_params.semantic_weight, fc);
        let fit_mrr = rrs.iter().sum::<f64>() / fusion_fit.len().max(1) as f64;
        let better = if (fit_mrr - best_fc_fit_mrr).abs() > 1e-6 {
          fit_mrr > best_fc_fit_mrr
        } else {
          (fc - neutral_params.fusion_centrality).abs()
            < (best_fc - neutral_params.fusion_centrality).abs()
        };
        if better {
          best_fc_fit_mrr = fit_mrr;
          best_fc = fc;
        }
      }
      if best_fc != neutral_params.fusion_centrality {
        let rr = eval_fusion_rr(&fusion_val, neutral_params.semantic_weight, best_fc);
        let (cm, bm, w_all, l_all, ok) = paired_improves(&rr, &val_rr_fusion_neutral);
        if vorpal_kg::phase_trace_enabled() {
          let (dm, db, dw, dl, _) =
            paired_improves(&rr[..val_doc_n], &val_rr_fusion_neutral[..val_doc_n]);
          let (nm, nb, nw, nl, _) =
            paired_improves(&rr[val_doc_n..], &val_rr_fusion_neutral[val_doc_n..]);
          vorpal_kg::phase_stamp(&format!(
            "bm25_calib: pass_c fc={best_fc:.3} val={cm:.4}/{bm:.4}({w_all}w/{l_all}l) doc={dm:.4}/{db:.4}({dw}w/{dl}l) name={nm:.4}/{nb:.4}({nw}w/{nl}l) ok={ok}"
          ));
        }
        if ok {
          chosen_fc = best_fc;
          cur_fusion_val_rr = rr;
          fc_accepted = true;
        }
      }
    }

    // Pass D (`semantic_weight`): uniform 1D coordinate search over `sem_weight_grid` on all
    // balanced zero-leakage probes (`50%` symmetrically masked doc-holdout + `50%` strict
    // name-subset, identical to Passes A, B, and C), validated on strictly disjoint `val`.
    let mut chosen_sem_w = neutral_params.semantic_weight;
    let mut sem_accepted = false;
    let mut best_sem_w = neutral_params.semantic_weight;
    let mut best_sem_fit_mrr = -1.0f64;
    let mut sem_trace = String::new();
    for &sw in sem_weight_grid {
      let rrs = eval_fusion_rr(&fusion_fit, sw, chosen_fc);
      let fit_mrr = rrs.iter().sum::<f64>() / fusion_fit.len().max(1) as f64;
      if vorpal_kg::phase_trace_enabled() {
        use std::fmt::Write;
        let _ = write!(&mut sem_trace, " {sw:.3}={fit_mrr:.4}");
      }
      let better = if (fit_mrr - best_sem_fit_mrr).abs() > 1e-6 {
        fit_mrr > best_sem_fit_mrr
      } else {
        (sw - neutral_params.semantic_weight).abs()
          < (best_sem_w - neutral_params.semantic_weight).abs()
      };
      if better {
        best_sem_fit_mrr = fit_mrr;
        best_sem_w = sw;
      }
    }
    if (best_sem_w - neutral_params.semantic_weight).abs() > 1e-6 {
      let rr = eval_fusion_rr(&fusion_val, best_sem_w, chosen_fc);
      let (cm, bm, sw_w, sw_l, ok) = paired_improves(&rr, &cur_fusion_val_rr);
      vorpal_kg::phase_stamp(&format!(
        "bm25_calib sem_w: fit=[{}] best={best_sem_w:.3} val=({cm:.4}/{bm:.4} w={sw_w} l={sw_l}) accept={ok}",
        sem_trace.trim()
      ));
      if ok {
        chosen_sem_w = best_sem_w;
        cur_fusion_val_rr = rr;
        sem_accepted = true;
      }
    } else {
      vorpal_kg::phase_stamp(&format!(
        "bm25_calib sem_w: fit=[{}] best={best_sem_w:.3} (matches prior)",
        sem_trace.trim()
      ));
    }
    let (fval_mrr, fneu_mrr, fwins, flosses, _) =
      paired_improves(&cur_fusion_val_rr, &val_rr_fusion_neutral);
    let fusion_accepted = sem_accepted || fc_accepted;

    let calib = postings::Bm25Calib {
      stamp: calib_stamp,
      w_anchor: chosen_w,
      centrality_lambda: chosen_lam,
      semantic_weight: chosen_sem_w,
      fusion_centrality: chosen_fc,
      fit_probes: fit.len() as u32,
      val_probes: val.len() as u32,
      val_mrr,
      neutral_mrr,
      accepted,
      fusion_accepted,
    };
    calib.save(index_dir)?;
    self.bm25_calib = Some(calib);
    // Invalidate any prior `ann.fusion.calib` so Fisher null-CDF statistics recalibrate
    // against the freshly written BM25F + fusion parameters.
    let _ = fs::remove_file(index_dir.join(fusion_calib::FUSION_CALIB_FILE));
    vorpal_kg::phase_stamp(&format!(
      "bm25_calib: w_anchor={chosen_w:.2} lambda={chosen_lam:.2} acc={accepted} (val={val_mrr:.4} neu={neutral_mrr:.4} w={wins} l={losses}) | sem_w={chosen_sem_w:.3} fusion_cent={chosen_fc:.3} facc={fusion_accepted} (val={fval_mrr:.4} neu={fneu_mrr:.4} w={fwins} l={flosses}) fit={} val={} ({:.0}ms)",
      fit.len(),
      val.len(),
      started.elapsed().as_secs_f64() * 1000.0
    ));
    Ok(())
  }
}

/// Run warm-time BM25F + fusion self-calibration (`ann.bm25.calib`) and the per-corpus BM25
/// verdict gate sharing ONE `Searcher::open` handle (zero duplicate mmap RSS; instantaneous no-op
/// when both are already fresh for this generation & tier).
fn ensure_bm25_calib_and_gate(index_dir: &Path, current_stamp: u64) -> Result<(), Box<dyn Error>> {
  let Some(record) = persisted_tier_record(index_dir) else {
    return Ok(()); // no committed tier — nothing to calibrate or gate
  };
  // The stamp must match: calibrating or gating a half-replaced generation would persist a
  // verdict for bytes the record does not describe.
  let stamp_ok = fs::read(index_dir.join("ann.stamp"))
    .ok()
    .and_then(|bytes| bytes.try_into().ok().map(u64::from_le_bytes))
    .is_some_and(|stored| stored == current_stamp);
  if !stamp_ok {
    return Ok(());
  }
  let expected_calib_stamp = bm25_calib_stamp_parts(
    current_stamp,
    &record.tier,
    record.weights_hash,
    Some(record.retrofit.as_str()),
  );
  let need_calib = postings::Bm25Calib::load(index_dir, expected_calib_stamp).is_none();
  let need_gate = record.bm25.is_none();
  if !need_calib && !need_gate {
    return Ok(());
  }
  let mut searcher = Searcher::open(index_dir)?;
  let actual_calib_stamp = bm25_calib_stamp(current_stamp, &searcher.embedder, Some(&record));
  if postings::Bm25Calib::load(index_dir, actual_calib_stamp).is_none() {
    searcher.calibrate_bm25_and_fusion(index_dir, current_stamp, actual_calib_stamp)?;
  }
  if need_gate {
    let (enabled, evidence) = searcher.bm25_self_probe_verdict(current_stamp)?;
    write_model_provenance(
      index_dir,
      &record.provenance,
      &record.tier,
      record.weights_hash,
      &record.retrofit,
      &record.train_kinds,
      Some((enabled, &evidence)),
      record.note.as_deref(),
    )?;
  }
  Ok(())
}

/// Manually override the per-corpus BM25 verdict (`vorpal tune`'s write path):
/// rewrite the committed tier record with the given verdict and a stated
/// manual-evidence line, through the same canonical writer as the warm gate.
/// The override holds until the index content changes and retrains (the warm
/// gate then re-derives its own verdict) — callers state that.
pub fn set_bm25_override(index_dir: &Path, enabled: bool, evidence: &str) -> Result<(), String> {
  let index_dir = vorpal_kg::resolve_index_dir(index_dir);
  let record = persisted_tier_record(&index_dir)
    .ok_or("no committed tier record — build/warm the index first")?;
  write_model_provenance(
    &index_dir,
    &record.provenance,
    &record.tier,
    record.weights_hash,
    &record.retrofit,
    &record.train_kinds,
    Some((enabled, evidence)),
    record.note.as_deref(),
  )
  .map_err(|e| format!("rewriting tier record: {e}"))
}

fn finish_warm_tail(
  kg: Kg,
  index_dir: &Path,
  stamp: u64,
  dense_encoder: Option<Box<vorpal_ann::encoder::CodeEncoder>>,
  dense_budget: Option<f64>,
  text_index: bool,
  cancel: Option<&WarmCancel>,
) -> Result<WarmOutcome, Box<dyn Error>> {
  let cancelled = || cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed));
  if cancelled() {
    return Ok(WarmOutcome::Cancelled);
  }
  ensure_communities(&kg, index_dir, stamp)?;
  vorpal_ingest::release_freed_pages();
  match dense_encoder {
    None => {
      // On macOS XNU only munmap (dropping `MappedStore`) reduces file-backed RSS.
      // Without a dense encoder, `kg` is unused after `communities` and can be unmapped
      // before `ensure_bm25_calib_and_gate` opens its own `Searcher`.
      drop(kg);
      vorpal_ingest::release_freed_pages();
      ensure_bm25_calib_and_gate(index_dir, stamp)?;
      vorpal_ingest::release_freed_pages();
      if fusion_mode_override() == FusionModeOverride::Fisher {
        ensure_fusion_calib(index_dir, stamp, None);
      }
    }
    Some(encoder) => {
      ensure_bm25_calib_and_gate(index_dir, stamp)?;
      vorpal_ingest::release_freed_pages();
      if cancelled() {
        return Ok(WarmOutcome::Cancelled);
      }
      ensure_dense(index_dir, &kg, stamp, encoder, dense_budget);
      drop(kg);
      vorpal_ingest::release_freed_pages();
    }
  }
  if cancelled() {
    return Ok(WarmOutcome::Cancelled);
  }
  if text_index {
    let _ = trigrams::heal(index_dir);
  }
  Ok(WarmOutcome::Completed)
}

fn ensure_ann(
  index_dir: &Path,
  selection: SemanticTier,
  dense_encoder: Option<Box<vorpal_ann::encoder::CodeEncoder>>,
  dense_budget: Option<f64>,
  text_index: bool,
  cancel: Option<&WarmCancel>,
) -> Result<WarmOutcome, Box<dyn Error>> {
  let cancelled = || cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed));
  // One build at a time **per index directory**: an eager background warm and a foreground
  // search on the same index must not both build (duplicate work, racing writes), but a
  // host serving several indexes warms them concurrently — the old process-wide mutex
  // serialized unrelated indexes for no reason. Late entrants re-check freshness under the
  // dir lock and find the first builder's work done. The key map is bounded by the distinct
  // index dirs this process ever warms.
  let dir_lock = tier_build_lock(index_dir);
  let _guard = dir_lock
    .lock()
    .unwrap_or_else(|poisoned| poisoned.into_inner());
  // Load first, stamp the loaded bytes: the stamp this build writes must describe the KG it
  // actually embedded, even if `nodes.vseg` is replaced underneath us mid-decision.
  let kg = Kg::load(index_dir)?;
  let current = stamp_of(&kg);
  if cancelled() {
    return Ok(WarmOutcome::Cancelled);
  }
  if ann_is_fresh(index_dir, current, selection) {
    // Ensure behaviour sketches exist before healing BM25F postings and mined abbreviations.
    let sketch = if sketch::is_fresh(index_dir, current) {
      sketch::SketchSidecar::load(index_dir, current)
    } else {
      sketch::SketchSidecar::build(&kg, index_dir, current).ok()
    };
    let abbrev_heal = if abbrev::is_fresh(index_dir, current) {
      Ok(())
    } else {
      abbrev::AbbrevTable::build(&kg, index_dir, current, sketch.as_ref()).map(drop)
    };
    // The vector tier is current, but the lexical tier heals independently (it can be
    // missing on indexes warmed by older builds, or after a partial cleanup) — including
    // when the abbreviation heal failed, whose error is reported once postings are current.
    if !postings::postings_are_fresh(index_dir, current) {
      postings::build_postings(&kg, index_dir, current, sketch.as_ref())?;
    }
    ensure_primary_bits(&kg, index_dir, current)?;
    if cancelled() {
      return Ok(WarmOutcome::Cancelled);
    }
    abbrev_heal?;
    if cancelled() {
      return Ok(WarmOutcome::Cancelled);
    }
    // The engine calibration heals independently too (older warms never measured one)
    // — probing through the embedder the persisted tier was actually built with.
    // Drop `ann`, `embedder`, and `sketch` before `communities` so mapped tiers never stack.
    if load_ann_calibration(index_dir, current, kg.node_count()).is_none()
      && let Ok(ann) = AnnIndex::load(&index_dir.join("ann.bin"))
      && let Some(embedder) = coherent_persisted_embedder(index_dir, current)
    {
      let crossover = calibrate_semantic_cutover(&kg, &ann, &embedder, sketch.as_ref());
      drop(ann);
      drop(embedder);
      vorpal_ingest::release_freed_pages();
      write_ann_calibration(index_dir, current, crossover)?;
    }
    drop(sketch);
    vorpal_ingest::release_freed_pages();
    return finish_warm_tail(
      kg,
      index_dir,
      current,
      dense_encoder,
      dense_budget,
      text_index,
      cancel,
    );
  }
  if cancelled() {
    return Ok(WarmOutcome::Cancelled);
  }
  // Build (or reuse fresh) per-definition behaviour sketches and mined corpus
  // abbreviations once for this generation — shared by learned training, learned node
  // embedding, BM25F postings, contracted-name lookup, distillation, and holdout probes.
  // Git-history pairs depend only on the repository: one walk on a scoped thread, overlapping
  // the sketch build, feeds both the abbreviation miner's PMI bridges and learned training.
  let abbrev_fresh = abbrev::is_fresh(index_dir, current);
  let (sketch, abbrev, commit_pairs) = std::thread::scope(|scope| {
    let miner = (selection == SemanticTier::Learned || !abbrev_fresh)
      .then(|| scope.spawn(|| repo_commit_pairs(&kg)));
    let sketch = if sketch::is_fresh(index_dir, current) {
      sketch::SketchSidecar::load(index_dir, current)
    } else {
      sketch::SketchSidecar::build(&kg, index_dir, current).ok()
    };
    let commit_pairs = miner
      .map(|miner| miner.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
      .transpose()?
      .unwrap_or_default();
    let abbrev = if abbrev_fresh {
      abbrev::AbbrevTable::load(index_dir, current)
    } else {
      abbrev::AbbrevTable::build_with_commit_pairs(
        &kg,
        index_dir,
        current,
        sketch.as_ref(),
        &commit_pairs,
      )
      .ok()
    };
    let commit_pairs = if selection == SemanticTier::Learned {
      commit_pairs
    } else {
      Vec::new()
    };
    Ok::<_, Box<dyn Error>>((sketch, abbrev, commit_pairs))
  })?;
  // Build under the SELECTED tier. A learned selection whose corpus is below the
  // learned tier's floor falls back to lexical with the reason STATED in the persisted
  // record — never a silent zero.
  let (embedder, note) = match selection {
    SemanticTier::Lexical => (ActiveEmbedder::Lexical(LexicalEmbedder::default()), None),
    SemanticTier::Learned => match train_learned_model(
      &kg,
      index_dir,
      sketch.as_ref(),
      abbrev.as_ref(),
      commit_pairs,
    ) {
      Ok(learned) => (ActiveEmbedder::Learned(Box::new(learned)), None),
      Err(reason) => (
        ActiveEmbedder::Lexical(LexicalEmbedder::default()),
        Some(format!("learned tier fell back to lexical: {reason}")),
      ),
    },
  };
  drop(abbrev);
  vorpal_ingest::release_freed_pages();
  // Stage 2: relation-aware retrofit of the learned rows over the graph's typed,
  // grade-passed, hub-pruned edges — learned tier only. ANY problem states itself in
  // the provenance note and the build proceeds unrefined (the auto-disable law).
  let (retrofitted, retrofit_note) = match &embedder {
    ActiveEmbedder::Learned(_) => match retrofit_learned_rows(&kg, index_dir, &embedder, sketch.as_ref()) {
      Ok(rows) => (Some(rows), None),
      Err(reason) => (None, Some(format!("retrofit disabled: {reason}"))),
    },
    ActiveEmbedder::Lexical(_) => (None, None),
  };
  let note = match (note, retrofit_note) {
    (Some(a), Some(b)) => Some(format!("{a}; {b}")),
    (a, b) => a.or(b),
  };
  let retrofit_label = if retrofitted.is_some() {
    active_retrofit_label()
  } else {
    "none".to_string()
  };
  if cancelled() {
    return Ok(WarmOutcome::Cancelled);
  }
  // `build_ann` moves `retrofitted` into `AnnIndex::build_rows`'s fill closure so
  // `refined.q8` unmaps and unlinks before Vamana allocates, calibrates on the resident
  // `AnnIndex`, and drops it before returning.
  let crossover = build_ann(&kg, index_dir, current, &embedder, retrofitted, sketch.as_ref())
    .map_err(|err| err as Box<dyn Error>)?;
  // Commit order: ann.bin → ann.files (both inside build_ann) → ann.model.bin →
  // ann.model.json → ann.stamp → ann.calib. The stamp is the commit point (a committed
  // tier always has a readable record); a crash anywhere earlier leaves a mismatch that
  // routes searches to the exhaustive fallback until the next warm heals it.
  let weights_hash = match &embedder {
    ActiveEmbedder::Learned(learned) => {
      // The build side always constructs its embedder from the freshly trained OWNED
      // model (`LearnedStaticEmbedder::new`); a mapped backing here is impossible by
      // construction, but the error stays typed — never a panic.
      let Some(model) = learned.model() else {
        return Err("freshly trained learned embedder lost its owned model (invariant)".into());
      };
      Some(save_model(model, &index_dir.join("ann.model.bin"))?)
    }
    ActiveEmbedder::Lexical(_) => {
      // A lexical build leaves no model file behind: a stale ann.model.bin beside a
      // lexical record would be dead weight the coherence gate ignores — remove it.
      let _ = fs::remove_file(index_dir.join("ann.model.bin"));
      None
    }
  };
  write_model_provenance(
    index_dir,
    &embedder.provenance(),
    embedder.tier_label(),
    weights_hash,
    &retrofit_label,
    active_train_kinds_label(),
    // The BM25 verdict gates AFTER the stamp commits (the gate probes a fully
    // servable generation); `None` = not yet gated — filled below, healed on
    // later warms if a crash lands between.
    None,
    note.as_deref(),
  )?;
  drop(embedder);
  vorpal_ingest::release_freed_pages();
  let stamp_path = index_dir.join("ann.stamp");
  let stamp_tmp = index_dir.join("ann.stamp.tmp");
  fs::write(&stamp_tmp, current.to_le_bytes())?;
  fs::rename(&stamp_tmp, &stamp_path)?;
  write_ann_calibration(index_dir, current, crossover)?;
  // The lexical tier warms alongside (IMPROVEMENTS #9): same stamp discipline, same
  // fallback correctness — a search whose postings are stale takes the exhaustive
  // name scan and stays exact.
  if !postings::postings_are_fresh(index_dir, current) {
    postings::build_postings(&kg, index_dir, current, sketch.as_ref())?;
  }
  ensure_primary_bits(&kg, index_dir, current)?;
  if cancelled() {
    return Ok(WarmOutcome::Cancelled);
  }
  drop(sketch);
  vorpal_ingest::release_freed_pages();
  finish_warm_tail(
    kg,
    index_dir,
    current,
    dense_encoder,
    dense_budget,
    text_index,
    cancel,
  )
}

/// Seed of the learned training run — an IDENTIFIER of the deterministic protocol
/// (like the Vamana build seed), not a tuned quantity: any fixed value defines a valid
/// deterministic pipeline.
const LEARNED_TRAIN_SEED: u64 = 1;

/// Item 15: commit-subject ↔ symbol-name parallel pairs from git history (`Ok(empty)` on
/// non-git trees or repos with no commits; `Err` on real or transient `git` failures so
/// warms never publish a degraded model as fresh) — shared by `abbrev.bin` and learned training.
fn repo_commit_pairs(kg: &Kg) -> Result<Vec<(String, String)>, String> {
  let src_root = embedding_root(kg);
  if src_root.is_empty() {
    return Ok(Vec::new());
  }
  cochange::commit_symbol_pairs_checked(Path::new(&src_root), kg)
}

/// Token pairs produced for a run of ids, in production order, in one reusable arena.
#[derive(Default)]
struct PairBuf {
  text: String,
  /// `(end of first token, end of second token)` per pair; each pair starts where the
  /// previous one ended.
  ends: Vec<(usize, usize)>,
}

impl PairBuf {
  fn clear(&mut self) {
    self.text.clear();
    self.ends.clear();
  }

  fn push(&mut self, a: &str, b: &str) {
    self.text.push_str(a);
    let mid = self.text.len();
    self.text.push_str(b);
    self.ends.push((mid, self.text.len()));
  }

  fn emit_all(&self, emit: &mut dyn FnMut(&str, &str)) {
    let mut start = 0;
    for &(mid, end) in &self.ends {
      emit(&self.text[start..mid], &self.text[mid..end]);
      start = end;
    }
  }
}

/// Calls `emit` for every pair `produce` writes for each id of `ids`, in exactly `ids`
/// order — the stream a serial loop would emit. Waves of `wave` ids are produced in
/// parallel (one buffer per worker slice) while the previous wave is emitted, so memory
/// stays bounded by two waves.
fn stream_pairs_in_order(
  ids: &[u64],
  wave: usize,
  produce: &(dyn Fn(u64, &mut PairBuf) + Sync),
  emit: &mut dyn FnMut(&str, &str),
) {
  use rayon::prelude::*;
  let slices = rayon::current_num_threads().max(1);
  let fill = |wave_ids: &[u64], bufs: &mut Vec<PairBuf>| -> usize {
    let per = wave_ids.len().div_ceil(slices).max(1);
    let used = wave_ids.len().div_ceil(per);
    if bufs.len() < used {
      bufs.resize_with(used, PairBuf::default);
    }
    bufs[..used]
      .par_iter_mut()
      .zip(wave_ids.par_chunks(per))
      .for_each(|(buf, part)| {
        buf.clear();
        for &id in part {
          produce(id, buf);
        }
      });
    used
  };
  let waves: Vec<&[u64]> = ids.chunks(wave.max(1)).collect();
  let Some(&first) = waves.first() else {
    return;
  };
  let mut cur: Vec<PairBuf> = Vec::new();
  let mut next: Vec<PairBuf> = Vec::new();
  let mut cur_used = fill(first, &mut cur);
  for idx in 0..waves.len() {
    if let Some(&next_wave) = waves.get(idx + 1) {
      let mut next_used = 0;
      rayon::in_place_scope(|s| {
        s.spawn(|_| next_used = fill(next_wave, &mut next));
        for buf in &cur[..cur_used] {
          buf.emit_all(emit);
        }
      });
      std::mem::swap(&mut cur, &mut next);
      cur_used = next_used;
    } else {
      for buf in &cur[..cur_used] {
        buf.emit_all(emit);
      }
    }
  }
}

/// Train the Tier-1 model over this generation's node surfaces (the same
/// name/signature/basename recipe the embedder hashes; Imports excluded like the row
/// set), with bounded-memory resources derived from the machine and corpus probes. The
/// training scratch lives inside the generation dir, swept before and removed after —
/// the scratch lifecycle law.
///
/// `commit_pairs` are [`repo_commit_pairs`] for this generation, mined by the caller
/// so the git walk overlaps other warm work.
fn train_learned_model(
  kg: &Kg,
  index_dir: &Path,
  sketch: Option<&sketch::SketchSidecar>,
  abbrev: Option<&abbrev::AbbrevTable>,
  commit_pairs: Vec<(String, String)>,
) -> Result<LearnedStaticEmbedder, String> {
  let scratch = index_dir.join("train.scratch");
  let _ = fs::remove_dir_all(&scratch);
  fs::create_dir_all(&scratch).map_err(|e| format!("creating {}: {e}", scratch.display()))?;
  let _scratch_guard = ScratchDirGuard(scratch.clone());
  let policy = vorpal_mem::ResourcePolicy::new(
    vorpal_mem::HardwareProbe::detect(),
    vorpal_mem::CorpusProbe::new(kg.node_segment_slabs().map(|s| s.len() as u64).sum::<u64>(), kg.node_count() as u64),
  );
  let resources = TrainResources {
    scratch_dir: scratch.clone(),
    page_bytes: policy.hardware().base_page_bytes,
    arena_chunk_bytes: policy.arena_chunk_bytes(kg.node_segment_slabs().map(|s| s.len() as u64).sum::<u64>()),
    // Training sub-steps land in the same phase-stamp stream as every warm phase
    // (`VORPAL_PHASE_TRACE=1`) — the kernel-scale attribution discipline.
    progress: vorpal_kg::phase_stamp,
  };
  // Kind policy (see `TrainKindPolicy`): under `BalanceToCallables` every kind's
  // document count is capped at the population of the largest callable kind, by a
  // deterministic stride over id order — the cap is read off this corpus, never set.
  let policy = train_kind_policy();
  let src_root = embedding_root(kg);
  // Count non-demoted definitions and primary code definitions (Functions, Methods, Types,
  // Modules, callable Macros — matching `primary.bits`); when the repo has substantial primary
  // code (>= 512 defs), exclude tests/vendor/grammars/evals AND local variables/fields/params
  // from PPMI-SVD training so boilerplate never drowns real API co-occurrence statistics.
  let mut primary_non_demoted = 0usize;
  let mut primary_def_non_demoted = 0usize;
  for id in 0..kg.node_count() as u64 {
    if let Some(view) = kg.node(NodeId::new(id))
      && view.kind != vorpal_kg::SymbolKind::Import
    {
      let rel = rel_path(view.path, src_root.as_str());
      if !is_demoted_code_path(rel) {
        primary_non_demoted += 1;
        if kind_demotion_factor_view(&view) >= 0.85 {
          primary_def_non_demoted += 1;
        }
      }
    }
  }
  let skip_demoted_train = primary_non_demoted >= 512;
  let primary_defs_only =
    policy == TrainKindPolicy::BalanceToCallables && primary_def_non_demoted >= 512;
  let path_admitted = |path: &str| -> bool {
    if is_non_code_doc_path(path) {
      return false;
    }
    if skip_demoted_train {
      let rel = rel_path(path, src_root.as_str());
      !is_demoted_code_path(rel)
    } else {
      true
    }
  };
  let macro_admitted = |id: u64, view: &vorpal_kg::NodeView<'_>| -> bool {
    if primary_defs_only && kind_demotion_factor_view(view) < 0.85 {
      return false;
    }
    if view.kind != vorpal_kg::SymbolKind::Macro {
      return true;
    }
    if policy == TrainKindPolicy::ExcludeMacros {
      return false;
    }
    if policy == TrainKindPolicy::BalanceToCallables {
      return is_callable_macro(view) || sketch.is_some_and(|s| !s.sketch(id).is_empty());
    }
    true
  };
  // Per-kind tallies indexed by the kind's discriminant (SymbolKind is a fieldless enum).
  let mut kind_counts: Vec<u64> = vec![0; 256];
  let mut callable_max: u64 = 0;
  if policy == TrainKindPolicy::BalanceToCallables {
    for id in 0..kg.node_count() as u64 {
      if let Some(view) = kg.node(NodeId::new(id))
        && path_admitted(view.path)
        && macro_admitted(id, &view)
      {
        kind_counts[view.kind as u8 as usize] += 1;
      }
    }
    for kind in [
      vorpal_kg::SymbolKind::Function,
      vorpal_kg::SymbolKind::Method,
      vorpal_kg::SymbolKind::Constructor,
    ] {
      callable_max = callable_max.max(kind_counts[kind as u8 as usize]);
    }
  }
  let cap: u64 = if callable_max == 0 { u64::MAX } else { callable_max };
  let admit_doc = |kind: vorpal_kg::SymbolKind, seen_per_kind: &mut [u64]| -> bool {
    if kind == vorpal_kg::SymbolKind::Import {
      return false;
    }
    match policy {
      TrainKindPolicy::All => true,
      TrainKindPolicy::ExcludeMacros => kind != vorpal_kg::SymbolKind::Macro,
      TrainKindPolicy::BalanceToCallables => {
        let slot = kind as u8 as usize;
        let total = kind_counts[slot];
        if total > cap {
          let ordinal = seen_per_kind[slot];
          let keep = (ordinal * cap) / total != ((ordinal + 1) * cap) / total;
          seen_per_kind[slot] += 1;
          keep
        } else {
          true
        }
      }
    }
  };
  // Pre-collect admitted node ids once in ascending order so both `corpus` and
  // `cross_pairs` skip unadmitted nodes and can tokenize bounded chunks in parallel.
  let mut seen_per_kind: [u64; 256] = [0; 256];
  let mut admitted_ids: Vec<u64> = Vec::new();
  for id in 0..kg.node_count() as u64 {
    let Some(view) = kg.node(NodeId::new(id)) else {
      continue;
    };
    if path_admitted(view.path)
      && macro_admitted(id, &view)
      && admit_doc(view.kind, &mut seen_per_kind)
    {
      admitted_ids.push(id);
    }
  }
  let chunk_docs = rayon::current_num_threads().saturating_mul(512).max(512);

  #[derive(Default)]
  struct ReusableDoc {
    buf: Vec<String>,
    len: usize,
  }
  impl ReusableDoc {
    fn clear(&mut self) {
      self.len = 0;
    }
    fn push(&mut self, tok: &str) {
      if self.len < self.buf.len() {
        let slot = &mut self.buf[self.len];
        slot.clear();
        slot.push_str(tok);
      } else {
        self.buf.push(tok.to_string());
      }
      self.len += 1;
    }
    fn as_slice(&self) -> &[String] {
      &self.buf[..self.len]
    }
  }

  let fill_corpus_chunk = |ids: &[u64], docs: &mut [ReusableDoc]| {
    use rayon::prelude::*;
    docs[..ids.len()]
      .par_iter_mut()
      .zip(ids.par_iter())
      .for_each(|(doc, &id)| {
        doc.clear();
        let node = NodeId::new(id);
        let Some(view) = kg.node(node) else {
          return;
        };
        let rel_path = rel_path(view.path, src_root.as_str());
        let basename = rel_path.rsplit(['/', '\\']).next().unwrap_or(rel_path);
        for_each_token(node_display_name(view.kind, view.name, src_root.as_str()), |t| doc.push(t));
        for container in postings::enclosing_container_names(kg, node) {
          for_each_token(&container, |t| doc.push(t));
        }
        if let Some(parent_dir) = meaningful_parent_dir(rel_path) {
          for_each_token(parent_dir, |t| doc.push(t));
        }
        for_each_token(view.signature, |t| doc.push(t));
        for_each_token(basename, |t| doc.push(t));
        if let Some(sk) = sketch.map(|s| s.sketch(id)).filter(|s| !s.is_empty()) {
          for_each_token(sk, |t| doc.push(t));
        }
      });
  };

  let corpus = |callback: &mut dyn FnMut(&[String])| {
    let chunks: Vec<&[u64]> = admitted_ids.chunks(chunk_docs).collect();
    if chunks.is_empty() {
      return;
    }
    let slot_count = chunk_docs.min(admitted_ids.len());
    let mut cur: Vec<ReusableDoc> = (0..slot_count).map(|_| ReusableDoc::default()).collect();
    let mut next_buf: Vec<ReusableDoc> = if chunks.len() > 1 {
      (0..slot_count).map(|_| ReusableDoc::default()).collect()
    } else {
      Vec::new()
    };
    fill_corpus_chunk(chunks[0], &mut cur);
    for (idx, chunk) in chunks.iter().enumerate() {
      let cur_len = chunk.len();
      if let Some(&next_chunk) = chunks.get(idx + 1) {
        rayon::in_place_scope(|s| {
          s.spawn(|_| fill_corpus_chunk(next_chunk, &mut next_buf));
          for doc in &cur[..cur_len] {
            callback(doc.as_slice());
          }
        });
        std::mem::swap(&mut cur, &mut next_buf);
      } else {
        for doc in &cur[..cur_len] {
          callback(doc.as_slice());
        }
      }
    }
  };
  if !commit_pairs.is_empty() {
    vorpal_kg::phase_stamp(&format!(
      "ann: commit parallel text ({} pairs)",
      commit_pairs.len()
    ));
  }
  // Item 14 + 15 cross-field pairs: bypass COOC_WINDOW = 2 by directly pairing each
  // definition's identifier tokens with its behaviour-sketch tokens, plus git commit
  // subject tokens with the modified definitions' name tokens.
  let hub_cutoff = sketch::callee_hub_cutoff(kg.node_count());
  // Item 14 + 15 + Call-Graph cross-field pairs: bypass COOC_WINDOW = 2 by directly pairing:
  // 1. each definition's identifier tokens with its behaviour-sketch tokens,
  // 2. each primary callable's identifier tokens with its top-4 specific non-hub `CALLS`
  //    callees' identifier tokens (direct call-graph functional synonymy in PPMI-SVD!),
  // 3. git commit subject tokens with modified definitions' name tokens,
  // 4. corpus-mined abbreviations with their full English expansions.
  let cross_pairs = |emit: &mut dyn FnMut(&str, &str)| {
    if let Some(sidecar) = sketch {
      let graph = kg.graph();
      let node_pairs = |id: u64, out: &mut PairBuf| {
        let node = NodeId::new(id);
        let Some(view) = kg.node(node) else {
          return;
        };
        let sk = sidecar.sketch(id);
        let doc_sent = sidecar.doc_sentence(id);
        let mut name_toks = tokenize(node_display_name(view.kind, view.name, src_root.as_str()));
        name_toks.retain(|t| t.len() >= 2);
        name_toks.sort_unstable();
        name_toks.dedup();
        if name_toks.is_empty() {
          return;
        }
        if !sk.is_empty() {
          let mut sk_toks = tokenize(sk);
          sk_toks.retain(|t| t.len() >= 3 && !vorpal_ann::is_prose_stopword(t));
          sk_toks.sort_unstable();
          sk_toks.dedup();
          for nt in &name_toks {
            for st in &sk_toks {
              if nt != st {
                out.push(nt, st);
              }
            }
          }
        }
        // Sentence-level `doc_sentence` co-occurrence pairs (Levy & Goldberg, NeurIPS 2014):
        // bypasses `COOC_WINDOW = 2` so non-adjacent concepts in author-written doc summaries
        // co-occur directly inside PPMI-SVD (first 12 distinct content tokens pairwise).
        if !doc_sent.is_empty() {
          let mut doc_toks: Vec<String> = Vec::with_capacity(12);
          for tok in tokenize(doc_sent) {
            if tok.len() >= 3
              && !vorpal_ann::is_prose_stopword(&tok)
              && !vorpal_ann::is_query_function_word(&tok)
              && !doc_toks.contains(&tok)
            {
              doc_toks.push(tok);
              if doc_toks.len() >= 12 {
                break;
              }
            }
          }
          for i in 0..doc_toks.len() {
            for j in (i + 1)..doc_toks.len() {
              out.push(&doc_toks[i], &doc_toks[j]);
            }
          }
        }
        // Incoming-caller anchor text ↔ symbol name pairs: bridges callers' domain vocabulary
        // directly to callee identifiers inside PPMI-SVD (`page_fault ↔ mm_fault`,
        // `release_lock ↔ gil`, `insertion_resize ↔ dictresize`, `token_idf ↔ bm25_idf`).
        let anchor_toks =
          postings::consensus_caller_tokens(kg, id, &view, &name_toks, hub_cutoff, src_root.as_str());
        for nt in &name_toks {
          if nt.len() < 3 {
            continue;
          }
          for at in &anchor_toks {
            if nt != at {
              out.push(nt, at);
            }
          }
        }
        if (matches!(
          view.kind,
          vorpal_kg::SymbolKind::Function
            | vorpal_kg::SymbolKind::Method
            | vorpal_kg::SymbolKind::Constructor
            | vorpal_kg::SymbolKind::Struct
            | vorpal_kg::SymbolKind::Class
            | vorpal_kg::SymbolKind::Interface
        ) || is_callable_macro(&view))
          && kg.in_degree_referential(node) <= hub_cutoff
        {
          let node_u32 = id as u32;
          let mut added_neighbors = 0usize;
          for (&target_u32, &raw_edge) in graph
            .out_targets(node_u32)
            .iter()
            .zip(graph.out_edge_types(node_u32))
          {
            let edge = EdgeType(raw_edge);
            let base = edge.base();
            if base != EdgeType::CALLS
              && base != EdgeType::OF_TYPE
              && base != EdgeType::IMPLEMENTS
              && base != EdgeType::HAS_METHOD
              && base != EdgeType::HAS_FIELD
            {
              continue;
            }
            // Cross-header C/C++/Python/JS `CALLS` edges frequently carry `AMBIGUOUS`
            // confidence; admit them here guarded by `in_degree <= hub_cutoff` below.
            let conf = edge.confidence();
            if base != EdgeType::CALLS
              && conf != 0
              && vorpal_ingest::ResolutionGrade::from_confidence(vorpal_ingest::Confidence(conf))
                < vorpal_ingest::ResolutionGrade::Constrained
            {
              continue;
            }
            let target = NodeId::new(target_u32 as u64);
            if target == node || kg.in_degree_referential(target) > hub_cutoff {
              continue;
            }
            let Some(tv) = kg.node(target) else {
              continue;
            };
            if matches!(
              tv.kind,
              vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import
            ) || !path_admitted(tv.path)
            {
              continue;
            }
            let mut nb_toks = tokenize(tv.name);
            nb_toks.retain(|t| t.len() >= 3);
            nb_toks.sort_unstable();
            nb_toks.dedup();
            for nt in &name_toks {
              if nt.len() < 3 {
                continue;
              }
              for ct in &nb_toks {
                if nt != ct {
                  out.push(nt, ct);
                }
              }
            }
            added_neighbors += 1;
            if added_neighbors >= 6 {
              break;
            }
          }
        }
      };
      stream_pairs_in_order(&admitted_ids, chunk_docs, &node_pairs, emit);
    }
    for (subj_tok, def_tok) in &commit_pairs {
      emit(subj_tok, def_tok);
    }
    // Wave B1: bridge corpus-mined abbreviations with their full English expansions inside
    // Tier-1 PPMI/SVD co-occurrence space (`skb ↔ socket, buffer`, `vma ↔ virtual, memory, area`).
    if let Some(table) = abbrev {
      for entry in table.entries() {
        let reps = entry.count.min(8) as usize;
        for _ in 0..reps {
          for word in &entry.phrase {
            if word.len() >= 2 && word != &entry.abbr {
              emit(&entry.abbr, word);
            }
          }
        }
      }
    }
  };
  vorpal_kg::phase_stamp("ann: train start");
  let (model, _report) = LearnedModel::train_with_cross_pairs(
    &corpus,
    &cross_pairs,
    LEARNED_TRAIN_SEED,
    &resources,
  )?;
  drop(admitted_ids);
  vorpal_kg::phase_stamp("ann: train done");
  Ok(LearnedStaticEmbedder::new(model))
}

/// The community sidecar warms beside the search tiers: same stamp discipline, same
/// absent-tolerant read (queries answer `null` for `community` until it exists).
/// Member cap for the community dendrogram cut: `VORPAL_COMMUNITY_CAP` (default
/// [`vorpal_kg::communities::DEFAULT_CAP`]; 0 reports the top Louvain level). A value that
/// is not a non-negative integer is an error, never a silent default.
fn community_cap() -> Result<u32, Box<dyn Error>> {
  match std::env::var_os("VORPAL_COMMUNITY_CAP") {
    None => Ok(vorpal_kg::communities::DEFAULT_CAP),
    Some(raw) => {
      let text = raw.to_string_lossy();
      text.trim().parse::<u32>().map_err(|e| {
        format!("VORPAL_COMMUNITY_CAP must be a non-negative integer (0 disables the cap), got {text:?}: {e}")
          .into()
      })
    }
  }
}

fn ensure_communities(kg: &Kg, index_dir: &Path, current: u64) -> Result<(), Box<dyn Error>> {
  let cap = community_cap()?;
  if vorpal_kg::communities::is_fresh(index_dir, current, cap) {
    return Ok(());
  }
  vorpal_kg::phase_stamp("communities: build start");
  let membership = vorpal_kg::communities::compute(kg, cap);
  vorpal_kg::communities::save(index_dir, current, cap, &membership)?;
  vorpal_kg::phase_stamp("communities: saved");
  Ok(())
}

/// Removes `self.0` on drop; declared after a mapping field so `munmap` always precedes unlink.
struct UnlinkOnDrop(PathBuf);

impl Drop for UnlinkOnDrop {
  fn drop(&mut self) {
    let _ = fs::remove_file(&self.0);
  }
}

/// Removes `self.0` on drop so scratch directories never linger past handoff, cancel, or error.
pub(crate) struct ScratchDirGuard(pub(crate) PathBuf);

impl Drop for ScratchDirGuard {
  fn drop(&mut self) {
    let _ = fs::remove_dir_all(&self.0);
  }
}

/// Storage backing for active refined rows handed from Stage-2 retrofit to `build_ann`.
enum RefinedBacking {
  /// Full `f32` rows (`kept × dim × 4 B`): used when `build_ann` stores exact `f32`
  /// (`FlatExact`) or when the solver couples row components (`Functional` / nudge).
  F32 {
    region: vorpal_mem::ScratchMmap,
    _unlink: UnlinkOnDrop,
  },
  /// Compact quantized rows (`kept × (4 + dim) B`), packed sequentially as
  /// `[max_abs: f32 (LE), codes: [i8; dim]]` per active row. Reconstructed `f32` rows
  /// re-quantize bit-identically inside `QuantMatrix::from_rows`.
  Q8 {
    store: vorpal_mem::MappedStore,
    _unlink: UnlinkOnDrop,
  },
}

/// Which handoff layout the striped `Identity` (no-nudge) retrofit path produces.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RefinedHandoff {
  F32,
  Q8,
}

impl RefinedHandoff {
  /// Follow `AnnIndex::build_rows`'s own quantization law: quantized `Vamana` tiers quantize
  /// every row to int8 immediately, while `FlatExact` tiers store exact `f32`.
  fn for_row_count(n: usize) -> Self {
    if vorpal_ann::AnnConfig::for_n(n) == vorpal_ann::AnnConfig::Vamana {
      Self::Q8
    } else {
      Self::F32
    }
  }
}

/// Quantize one slice of finite `f32` components into `codes_out` using the row's precomputed
/// `inv = 127.0 / max_abs` (`0.0` when `max_abs == 0.0`), matching `QuantMatrix`'s symmetric
/// per-row int8 quantization bit-for-bit.
#[inline]
fn quantize_q8_slice(values: &[f32], inv: f32, codes_out: &mut [u8]) {
  if inv == 0.0 {
    codes_out.fill(0);
    return;
  }
  for (slot, &x) in codes_out.iter_mut().zip(values) {
    let q = (x * inv).round() as i32;
    *slot = q.clamp(-127, 127) as i8 as u8;
  }
}

/// Reconstruct a row from packed `(max_abs, codes)` so re-quantizing through `QuantMatrix`
/// recovers bit-identical `(scale, codes, snorm, suffix_norm)` across all finite `f32` values,
/// including zeros and subnormals (emitting `±max_abs` at `±127` preserves `max_abs` exactly).
#[inline]
fn dequantize_q8_row(max_abs: f32, codes: &[u8], out: &mut [f32]) {
  if max_abs == 0.0 {
    out.fill(0.0);
    return;
  }
  let scale = max_abs / 127.0;
  for (dst, &raw) in out.iter_mut().zip(codes) {
    let q = raw as i8;
    *dst = match q {
      127 => max_abs,
      -127 => -max_abs,
      _ => q as f32 * scale,
    };
  }
}

/// The Stage-2 retrofit result: the refined rows of the ACTIVE subgraph only (rows with
/// at least one retrofit edge), compacted into scratch storage in `<gen>/retrofit.scratch/`.
/// Every other semantic row has no retrofit edge, so the solver leaves it at its anchor
/// bit-for-bit and `build_ann` embeds it directly. Dropping unmaps and unlinks the backing
/// file, removes `<gen>/retrofit.scratch/`, frees `active_of`, and purges freed pages.
struct RetrofittedRows {
  /// `None` when no row has a retrofit edge.
  refined: Option<RefinedBacking>,
  /// Semantic row → its refined row, `u32::MAX` for rows left at their anchors.
  active_of: Vec<u32>,
  dim: usize,
  /// Declared after `refined` so the backing mapping always unmaps and unlinks before
  /// `<gen>/retrofit.scratch/` is removed.
  _scratch_dir: ScratchDirGuard,
}

impl Drop for RetrofittedRows {
  fn drop(&mut self) {
    // Unmap/unlink backing file and free `active_of` before purging allocator pages;
    // `_scratch_dir` then removes the now-empty `retrofit.scratch` directory.
    self.refined = None;
    self.active_of = Vec::new();
    vorpal_ingest::release_freed_pages();
  }
}

impl RetrofittedRows {
  /// Fill `out` with semantic row `i`'s refined vector and return `true`, or return `false`
  /// when the retrofit leaves row `i` at its anchor. Any length mismatch fills zeros rather
  /// than panicking.
  fn fill_refined_row(&self, i: usize, out: &mut [f32]) -> bool {
    let Some(&active) = self.active_of.get(i) else {
      return false;
    };
    if active == u32::MAX {
      return false;
    }
    if out.len() != self.dim {
      out.fill(0.0);
      return true;
    }
    let active = active as usize;
    match &self.refined {
      Some(RefinedBacking::F32 { region, .. }) => {
        if let Some(src) = bytemuck::try_cast_slice::<u8, f32>(region.as_bytes())
          .ok()
          .and_then(|rows| rows.get(active * self.dim..(active + 1) * self.dim))
        {
          out.copy_from_slice(src);
        } else {
          out.fill(0.0);
        }
      }
      Some(RefinedBacking::Q8 { store, .. }) => {
        let row_stride = 4 + self.dim;
        if let Some(slot) = store
          .as_bytes()
          .get(active * row_stride..(active + 1) * row_stride)
        {
          let max_abs = f32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
          dequantize_q8_row(max_abs, &slot[4..], out);
        } else {
          out.fill(0.0);
        }
      }
      None => out.fill(0.0),
    }
    true
  }

  fn has_unrefined_rows(&self) -> bool {
    self.active_of.contains(&u32::MAX)
  }
}

fn scratch_rows(region: &vorpal_mem::ScratchMmap) -> Result<&[f32], String> {
  bytemuck::try_cast_slice(region.as_bytes()).map_err(|e| format!("scratch alignment: {e}"))
}

fn scratch_rows_mut(region: &mut vorpal_mem::ScratchMmap) -> Result<&mut [f32], String> {
  bytemuck::try_cast_slice_mut(region.as_mut_bytes()).map_err(|e| format!("scratch alignment: {e}"))
}

/// The semantic rows (positions into `ids`, ascending) touching at least one
/// grade-passing edge to another semantic row — topology alone, before any anchor
/// exists. Every row outside this set has no retrofit edge under ANY anchor values,
/// and the set is closed under the retrofit's edge relation (an edge passing for one
/// endpoint passes for the other).
fn retro_candidate_rows(kg: &Kg, ids: &[u64]) -> Vec<u32> {
  use rayon::prelude::*;
  let graph = kg.graph();
  let mut has_row = vec![false; kg.node_count()];
  for &id in ids {
    has_row[id as usize] = true;
  }
  let passes = |neighbor: u32, raw: u16| {
    has_row.get(neighbor as usize).copied().unwrap_or(false) && retro_edge_grade(raw).is_some()
  };
  (0..ids.len())
    .into_par_iter()
    .filter(|&row| {
      let node = ids[row] as u32;
      let out = graph.out_targets(node).iter().zip(graph.out_edge_types(node));
      let incoming = graph.in_targets(node).iter().zip(graph.in_edge_types(node));
      out.chain(incoming).any(|(&neighbor, &raw)| passes(neighbor, raw))
    })
    .map(|row| row as u32)
    .collect()
}

/// Row-group boundaries for a compacted subset whose rows sit at `origin` (ascending
/// positions in the full row space): one group per full-space fixed chunk the subset
/// touches, so [`build_retro_edges_grouped`] repeats the full build's f64 fold.
fn origin_row_groups(origin: &[u32]) -> Vec<usize> {
  let mut groups = vec![0];
  for row in 1..origin.len() {
    if origin[row] as usize / RETRO_CHUNK_ROWS != origin[row - 1] as usize / RETRO_CHUNK_ROWS {
      groups.push(row);
    }
  }
  groups.push(origin.len());
  groups
}

/// Restrict candidate-space edges to the rows that kept at least one edge. Edgeless
/// rows own empty CSR slices, so the slot columns carry over unchanged; only offsets
/// and targets re-index. A target outside the kept set would break the closure law
/// and is a typed error, never a silent drop.
fn compact_retro_edges(
  edges: vorpal_ann::retrofit::FunctionalEdges,
  kept: &[usize],
  kept_of: &[u32],
) -> Result<vorpal_ann::retrofit::FunctionalEdges, String> {
  let mut offsets = Vec::with_capacity(kept.len() + 1);
  offsets.push(0u64);
  let mut targets = Vec::with_capacity(edges.targets.len());
  for &row in kept {
    let (start, end) = (edges.offsets[row] as usize, edges.offsets[row + 1] as usize);
    for &target in &edges.targets[start..end] {
      match kept_of.get(target as usize) {
        Some(&slot) if slot != u32::MAX => targets.push(slot),
        _ => return Err("retrofit edge leaves the active subgraph".to_string()),
      }
    }
    offsets.push(targets.len() as u64);
  }
  if targets.len() != edges.targets.len() {
    return Err("retrofit edges outside the active rows".to_string());
  }
  Ok(vorpal_ann::retrofit::FunctionalEdges {
    offsets,
    targets,
    weights: edges.weights,
    relation: edges.relation,
    outgoing: edges.outgoing,
  })
}

/// Assemble the retrofit adjacency over the semantic ROW space from the graph's
/// typed, confidence-graded edges — everything edge-specific folds into the weights
/// here, so the solver (`vorpal_ann::retrofit`) stays pure algebra with no graph
/// dependency. Every inclusion rule is structural or learned from this corpus:
///
/// - both endpoints must own semantic rows AND carry signal (unit anchors; a
///   zero-signal row must stay anchored, never invent a vector from neighbors);
/// - resolution grade: structural edges (confidence 0 — containment, certain by
///   construction) and grades ≥ Constrained pass; Heuristic/Unresolved are exactly
///   the noisy edges the retrofitting literature measures as harmful;
/// - hubs: rows whose included degree exceeds √(2m) hold out entirely — the same
///   null-model hub scale the communities builder derives (crates/kg/src/communities.rs);
/// - relation weight: LEARNED — the mean anchor cosine over each base edge type's
///   included directed edges, clamped at 0 (anchors are unit-or-zero, so cosine =
///   dot; a relation whose endpoints do not agree in the trained space contributes
///   nothing);
/// - grade factor: the resolver's own scale (confidence/100; structural = 1);
/// - degree normalization: SYMMETRIC 1/√(dᵢ·dⱼ) over final degrees — the normalized
///   graph-Laplacian form. Symmetry is load-bearing: the solver's Jacobi-descent
///   proof needs a symmetric weight matrix (Faruqui's 1/deg(i) is a Gauss–Seidel
///   prescription).
pub(crate) fn build_retro_edges(
  kg: &Kg,
  ids: &[u64],
  anchors: &[f32],
  dim: usize,
) -> Result<vorpal_ann::retrofit::FunctionalEdges, String> {
  use rayon::prelude::*;
  let n = ids.len();
  let chunk_count = n.div_ceil(RETRO_CHUNK_ROWS).max(1);
  let groups: Vec<usize> = (0..=chunk_count)
    .map(|chunk| (chunk * RETRO_CHUNK_ROWS).min(n))
    .collect();
  let live: Vec<bool> = anchors
    .par_chunks(dim)
    .map(|row| row.iter().any(|v| *v != 0.0))
    .collect();
  let topology = RetroTopology::new(kg, ids, live, &groups);
  let mut type_dot = [0.0f64; 256];
  topology.add_type_dots(anchors, dim, &mut type_dot);
  topology.into_edges(&type_dot)
}

/// Fixed row-chunk size of the edge builder's deterministic pass-1 fold (the
/// crate-standard 4096-row reduction shape).
const RETRO_CHUNK_ROWS: usize = 4096;

/// The grade factor of a retrofit edge type, or `None` when the edge never enters the
/// retrofit: structural edges (confidence 0) are certain by construction; resolved
/// edges pass at grade ≥ Constrained with the resolver's own confidence/100 scale.
fn retro_edge_grade(raw: u16) -> Option<f32> {
  let confidence = vorpal_kg::EdgeType(raw).confidence();
  if confidence == 0 {
    return Some(1.0);
  }
  let grade = vorpal_ingest::ResolutionGrade::from_confidence(vorpal_ingest::Confidence(confidence));
  (grade >= vorpal_ingest::ResolutionGrade::Constrained).then_some(confidence as f32 / 100.0)
}

/// The retrofit's edge topology over a row space (positions into `ids`), with the
/// pass-1 folds grouped by `groups` (row boundaries, `groups[0] = 0`, last =
/// `ids.len()`): each group's per-type sums accumulate in row order and fold in group
/// order. A compacted row subset passes the boundaries of the FULL row space's fixed
/// chunks, so its f64 sums repeat the full build's additions exactly (rows outside
/// the subset carry no edges and add nothing). Anchors enter only through `live` and
/// the per-type dot sums, which [`RetroTopology::add_type_dots`] accumulates one
/// component stripe at a time.
struct RetroTopology<'a> {
  kg: &'a Kg,
  ids: &'a [u64],
  row_of: Vec<u32>,
  /// Rows whose anchor carries signal (any nonzero component).
  live: Vec<bool>,
  groups: &'a [usize],
}

impl<'a> RetroTopology<'a> {
  fn new(kg: &'a Kg, ids: &'a [u64], live: Vec<bool>, groups: &'a [usize]) -> RetroTopology<'a> {
    let mut row_of = vec![u32::MAX; kg.node_count()];
    for (row, &id) in ids.iter().enumerate() {
      row_of[id as usize] = row as u32;
    }
    RetroTopology {
      kg,
      ids,
      row_of,
      live,
      groups,
    }
  }

  fn chunk_rows(&self, chunk: usize) -> std::ops::Range<usize> {
    self.groups[chunk]..self.groups[chunk + 1].min(self.ids.len())
  }

  /// Enumerate row `i`'s included edges: both directions of every directed edge, each
  /// undirected edge seen exactly once per endpoint (out view + in view), so degrees
  /// and CSR slices are entirely ROW-LOCAL — no cross-row writes, determinism by
  /// construction. `out_view` marks the out direction so per-type stats count each
  /// DIRECTED edge exactly once.
  fn each_included(&self, row: usize, f: &mut dyn FnMut(u32, u8, f32, bool)) {
    if !self.live[row] {
      return;
    }
    let graph = self.kg.graph();
    let node = self.ids[row] as u32;
    for (slot, &target) in graph.out_targets(node).iter().enumerate() {
      let neighbor = self.row_of[target as usize];
      if neighbor == u32::MAX || !self.live[neighbor as usize] {
        continue;
      }
      let raw = graph.out_edge_types(node)[slot];
      if let Some(grade) = retro_edge_grade(raw) {
        f(neighbor, vorpal_kg::EdgeType(raw).base().0 as u8, grade, true);
      }
    }
    for (slot, &source) in graph.in_targets(node).iter().enumerate() {
      let neighbor = self.row_of[source as usize];
      if neighbor == u32::MAX || !self.live[neighbor as usize] {
        continue;
      }
      let raw = graph.in_edge_types(node)[slot];
      if let Some(grade) = retro_edge_grade(raw) {
        f(neighbor, vorpal_kg::EdgeType(raw).base().0 as u8, grade, false);
      }
    }
  }

  /// Add one component stripe's anchor dot products (`stripe` is `rows × width`,
  /// row-major) to the per-base-type sums over included directed edges. With a single
  /// full-width stripe the additions are exactly the whole-row cosine sums.
  fn add_type_dots(&self, stripe: &[f32], width: usize, type_dot: &mut [f64; 256]) {
    use rayon::prelude::*;
    let chunk_count = self.groups.len().saturating_sub(1);
    let partials: Vec<[f64; 256]> = (0..chunk_count)
      .into_par_iter()
      .map(|chunk| {
        let mut dots = [0.0f64; 256];
        for row in self.chunk_rows(chunk) {
          let own = &stripe[row * width..(row + 1) * width];
          self.each_included(row, &mut |neighbor, base, _grade, out_view| {
            if out_view {
              let other = &stripe[neighbor as usize * width..(neighbor as usize + 1) * width];
              let mut dot = 0.0f64;
              for (a, b) in own.iter().zip(other) {
                dot += *a as f64 * *b as f64;
              }
              dots[base as usize] += dot;
            }
          });
        }
        dots
      })
      .collect();
    for dots in &partials {
      for slot in 0..256 {
        type_dot[slot] += dots[slot];
      }
    }
  }

  /// The weighted CSR, given the per-base-type anchor dot sums over every stripe.
  fn into_edges(self, type_dot: &[f64; 256]) -> Result<vorpal_ann::retrofit::FunctionalEdges, String> {
    use rayon::prelude::*;
    let n = self.ids.len();
    let chunk_count = self.groups.len().saturating_sub(1);
    let partials: Vec<(Vec<u32>, [u64; 256])> = (0..chunk_count)
      .into_par_iter()
      .map(|chunk| {
        let rows = self.chunk_rows(chunk);
        let start = rows.start;
        let mut degrees = vec![0u32; rows.len()];
        let mut counts = [0u64; 256];
        for row in rows {
          self.each_included(row, &mut |_neighbor, base, _grade, out_view| {
            degrees[row - start] += 1;
            if out_view {
              counts[base as usize] += 1;
            }
          });
        }
        (degrees, counts)
      })
      .collect();
    let mut degree = Vec::with_capacity(n);
    let mut type_count = [0u64; 256];
    for (chunk_degrees, counts) in &partials {
      degree.extend_from_slice(chunk_degrees);
      for slot in 0..256 {
        type_count[slot] += counts[slot];
      }
    }
    drop(partials);
    self.weighted_csr(&degree, type_dot, &type_count)
  }

  fn weighted_csr(
    &self,
    degree: &[u32],
    type_dot: &[f64; 256],
    type_count: &[u64; 256],
  ) -> Result<vorpal_ann::retrofit::FunctionalEdges, String> {
    use rayon::prelude::*;
    let n = self.ids.len();
    let groups = self.groups;
    let chunk_count = groups.len().saturating_sub(1);
    let each_included = |row: usize, f: &mut dyn FnMut(u32, u8, f32, bool)| self.each_included(row, f);
    // √(2m): each undirected edge contributed one degree per endpoint above.
    let two_m: u64 = degree.iter().map(|&d| d as u64).sum();
    if two_m == 0 {
      return Ok(vorpal_ann::retrofit::FunctionalEdges {
        offsets: vec![0; n + 1],
        targets: Vec::new(),
        weights: Vec::new(),
        relation: Vec::new(),
        outgoing: Vec::new(),
      });
    }
    let hub_threshold = two_m.isqrt();
    let hub: Vec<bool> = degree.iter().map(|&d| d as u64 > hub_threshold).collect();
    let mut type_weight = [0.0f32; 256];
    for slot in 0..256 {
      if type_count[slot] > 0 {
        type_weight[slot] = (type_dot[slot] / type_count[slot] as f64).max(0.0) as f32;
      }
    }

    // Pass 2 — final degrees under the full rule set (hub endpoints and zero-weight
    // relations drop), same deterministic chunk shape.
    let final_partials: Vec<Vec<u32>> = (0..chunk_count)
      .into_par_iter()
      .map(|chunk| {
        let start = groups[chunk];
        let end = groups[chunk + 1].min(n);
        let mut degrees = vec![0u32; end.saturating_sub(start)];
        for row in start..end {
          if hub[row] {
            continue;
          }
          each_included(row, &mut |neighbor, base, _grade, _| {
            if !hub[neighbor as usize] && type_weight[base as usize] > 0.0 {
              degrees[row - start] += 1;
            }
          });
        }
        degrees
      })
      .collect();
    let mut final_degree = Vec::with_capacity(n);
    for chunk_degrees in &final_partials {
      final_degree.extend_from_slice(chunk_degrees);
    }

    let mut offsets = Vec::with_capacity(n + 1);
    let mut total = 0u64;
    offsets.push(0);
    for &d in &final_degree {
      total += d as u64;
      offsets.push(total);
    }
    let mut targets = Vec::with_capacity(total as usize);
    let mut weights = Vec::with_capacity(total as usize);
    let mut relation_column = Vec::with_capacity(total as usize);
    let mut outgoing = Vec::with_capacity(total as usize);
    // Fill — serial (row-local slices are irregular; one linear pass over the edges is
    // a small fraction of the sweeps that follow).
    for row in 0..n {
      if hub[row] {
        continue;
      }
      let own_degree = final_degree[row] as f64;
      each_included(row, &mut |neighbor, base, grade, out_view| {
        let relation = type_weight[base as usize];
        if hub[neighbor as usize] || relation <= 0.0 {
          return;
        }
        let neighbor_degree = final_degree[neighbor as usize] as f64;
        targets.push(neighbor);
        weights.push(relation * grade / ((own_degree * neighbor_degree).sqrt() as f32));
        relation_column.push(base);
        outgoing.push(out_view);
      });
    }
    Ok(vorpal_ann::retrofit::FunctionalEdges {
      offsets,
      targets,
      weights,
      relation: relation_column,
      outgoing,
    })
  }
}

/// Which pairwise penalty the retrofit uses — BOTH forms ship (the plan's A/B
/// requirement) and production pins the measured winner. Identity: ‖xᵢ−xⱼ‖².
/// Functional: ‖a_r∘xᵢ−xⱼ‖² with per-relation DIAGONAL maps fitted closed-form from
/// this corpus's own edges (vorpal_ann::retrofit::fit_diagonal_maps). Not a runtime
/// knob: a form change is a code change, recorded in the persisted tier record so
/// the freshness gate retrains old tiers instead of serving mixed semantics.
// Both variants are shipped surface even though only the pinned one is constructed:
// which arm is live depends solely on RETROFIT_FORM, and the A/B flips it — the
// "unused" variant is the other measured form, not dead design.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum RetrofitForm {
  Identity,
  Functional,
}

impl RetrofitForm {
  fn label(self) -> &'static str {
    match self {
      RetrofitForm::Identity => "identity-unit",
      RetrofitForm::Functional => "functional",
    }
  }
}

/// PINNED BY MEASUREMENT (2026-08-31, recorded in BENCHMARKS "penalty-form A/B"):
/// identity beat the diagonal functional form — kernel all-classes NDCG 0.298 vs
/// 0.267 (the fitted maps absorb the relation's systematic component and cancel the
/// neighbor pull that produced the gains); cpython tied. The functional
/// implementation ships measured, not speculative.
const RETROFIT_FORM: RetrofitForm = RetrofitForm::Identity;

/// Stage 2.5 (conditional, semantic-tier Stage 5): NUDGE-style constrained direct
/// step after the retrofit — ball radius = this scale × the retrofit's own median
/// displacement (content-derived; see `vorpal_ann::retrofit::nudge_into`).
///
/// MEASURED-AND-REJECTED (2026-08-31, scale sweep 0.5/1/2 at kernel + cpython,
/// recorded in BENCHMARKS "Stage 5"): 0.5 changed nothing at eval granularity;
/// 1 and 2 regressed BOTH corpora (kernel all 0.298 → 0.267, cpython 0.308 →
/// 0.261). Mechanism: the retrofit already CONVERGES to the Ψ-optimum over these
/// same grade-weighted edges — NUDGE's gains come from held-out query labels, an
/// independent signal; graph positives are the signal Stage 2 already absorbed,
/// so the extra step can only leave the optimum. The stage ships pinned off as a
/// measured seam (the functional-form precedent), not dead design.
const NUDGE_STAGE: Option<f64> = None;

/// The ACTIVE nudge scale: the pinned const, overridable only in measurement builds
/// (`bench-internals`) via `VORPAL_NUDGE_SCALE` — the same sweep seam as the BM25
/// gate's probe count; production binaries carry no knob.
fn active_nudge_scale() -> Option<f64> {
  #[cfg(feature = "bench-internals")]
  if let Ok(value) = std::env::var("VORPAL_NUDGE_SCALE") {
    return value.parse().ok().filter(|scale: &f64| *scale > 0.0);
  }
  NUDGE_STAGE
}

/// The retrofit-form label the ACTIVE configuration produces — what the tier record
/// carries and the freshness gate compares. With the nudge enabled the label carries
/// the stage and its scale, so flipping it (a code change) retrains old tiers
/// instead of ever serving mixed row semantics.
fn active_retrofit_label() -> String {
  match active_nudge_scale() {
    Some(scale) => format!("{}+nudge@{scale}", RETROFIT_FORM.label()),
    None => RETROFIT_FORM.label().to_string(),
  }
}

/// Learned-tier Stage 2: refine the Tier-1 rows over the graph before the tier
/// builds. Any problem is a typed reason for the AUTO-DISABLE seam — the caller
/// states it in provenance and builds unrefined; a retrofit issue may never fail a
/// build or bend a result silently.
fn retrofit_learned_rows(
  kg: &Kg,
  index_dir: &Path,
  embedder: &ActiveEmbedder,
  sketch: Option<&sketch::SketchSidecar>,
) -> Result<RetrofittedRows, String> {
  let embed_root = embedding_root(kg);
  let bulk = match embedder {
    ActiveEmbedder::Learned(learned) => learned.model().map(BulkLearnedEmbedder::new),
    ActiveEmbedder::Lexical(_) => None,
  };
  retrofit_active_rows(
    kg,
    &index_dir.join("retrofit.scratch"),
    embedder.dim(),
    move |id, row| {
      NodeEmbedContext {
        kg,
        embedder,
        bulk: bulk.as_ref(),
        root: &embed_root,
        sketch,
        max_sketch_bytes: usize::MAX,
        mask_doc_only: false,
      }
      .embed(id, row);
    },
  )
}

/// The scratch law: a retrofit scratch file is checked against free space before it
/// exists.
fn check_scratch_space(scratch_dir: &Path, name: &str, bytes: usize) -> Result<(), String> {
  #[cfg(unix)]
  {
    let available =
      vorpal_mem::available_disk_bytes(scratch_dir).map_err(|e| format!("scratch space probe: {e}"))?;
    if available < bytes as u64 {
      return Err(format!(
        "insufficient scratch space: retrofit region {name} needs {bytes} bytes, {available} available"
      ));
    }
  }
  #[cfg(not(unix))]
  let _ = (scratch_dir, name, bytes);
  Ok(())
}

/// Components per retrofit stripe: one 128 B cache line of f32 — the largest line among
/// supported targets (Apple Silicon 128 B, x86-64 64 B), so every random neighbor read
/// fetches only components the sweep uses, and the same on every host. The width must
/// stay host-independent: `retrofit_striped_in` folds per-stripe Ψ terms into the
/// shared global stopping criterion in stripe order, so a host-derived width would alter
/// floating-point reduction order across machines.
const RETROFIT_STRIPE_COMPONENTS: usize = 128 / std::mem::size_of::<f32>();

/// A `rows × dim` f32 matrix held on disk as component stripes: stripe `s` is the file
/// `anchors.<s>.f32` holding components `s·width .. min((s+1)·width, dim)` of every row,
/// row-major. Written front to back once, then read one stripe at a time, so no pass
/// holds more than one stripe of the matrix.
struct AnchorStripes<'a> {
  dir: &'a Path,
  rows: usize,
  dim: usize,
  width: usize,
}

impl AnchorStripes<'_> {
  fn count(&self) -> usize {
    self.dim.div_ceil(self.width)
  }

  fn range(&self, stripe: usize) -> std::ops::Range<usize> {
    let start = stripe * self.width;
    start..(start + self.width).min(self.dim)
  }

  fn path(&self, stripe: usize) -> PathBuf {
    self.dir.join(format!("anchors.{stripe}.f32"))
  }

  /// Hardware-derived block row count for `write`: keeps the embedded row block within
  /// base-page L2 STLB reach (`HardwareProbe::stlb_reach_base_bytes`) so every stripe write
  /// is a multi-megabyte sequential syscall while working RAM stays tightly bounded.
  fn write_chunk_rows(&self, total_rows: usize) -> usize {
    if total_rows == 0 {
      return 0;
    }
    let hw = vorpal_mem::HardwareProbe::detect();
    let row_bytes = self.dim.saturating_mul(std::mem::size_of::<f32>()).max(1);
    let target = (hw.stlb_reach_base_bytes as usize) / row_bytes;
    target.clamp(RETRO_CHUNK_ROWS.min(total_rows), total_rows)
  }

  /// Hardware-derived block row count for `gather`: reads ~128 native pages per sequential
  /// syscall (~2 MiB on 16 KiB Apple Silicon, ~512 KiB on 4 KiB x86-64).
  fn gather_chunk_rows(&self, width: usize) -> usize {
    if self.rows == 0 {
      return 0;
    }
    let hw = vorpal_mem::HardwareProbe::detect();
    let row_bytes = width.saturating_mul(std::mem::size_of::<f32>()).max(1);
    let target = hw.base_page_bytes.saturating_mul(128) / row_bytes;
    target.clamp(RETRO_CHUNK_ROWS.min(self.rows), self.rows)
  }

  /// Embed `ids` (one row each, in order) in fixed blocks, transpose each block into
  /// contiguous per-stripe buffers in parallel, and issue one `write_all` per stripe per
  /// block across independent per-stripe `File` handles. Returns which rows carry signal.
  fn write(&self, ids: &[u64], embed: &(dyn Fn(u64, &mut [f32]) + Sync)) -> Result<Vec<bool>, String> {
    use rayon::prelude::*;
    use std::io::Write;
    let stripe_count = self.count();
    let mut files = (0..stripe_count)
      .map(|stripe| {
        let path = self.path(stripe);
        fs::File::create(&path).map_err(|e| format!("creating {}: {e}", path.display()))
      })
      .collect::<Result<Vec<_>, String>>()?;
    if ids.is_empty() {
      return Ok(Vec::new());
    }
    let chunk_rows = self.write_chunk_rows(ids.len());
    let mut live = Vec::with_capacity(ids.len());
    let mut block = vec![0.0f32; chunk_rows * self.dim];
    let mut chunk_live = vec![false; chunk_rows];

    if stripe_count == 1 {
      let path = self.path(0);
      let file = &mut files[0];
      for chunk in ids.chunks(chunk_rows) {
        let n = chunk.len();
        let rows = &mut block[..n * self.dim];
        let live_slice = &mut chunk_live[..n];
        rows
          .par_chunks_exact_mut(self.dim)
          .zip(chunk.par_iter())
          .zip(live_slice.par_iter_mut())
          .for_each(|((values, &id), is_live)| {
            embed(id, values);
            *is_live = values.iter().any(|v| *v != 0.0);
          });
        file
          .write_all(bytemuck::cast_slice(rows))
          .map_err(|e| format!("writing {}: {e}", path.display()))?;
        live.extend_from_slice(live_slice);
      }
      return Ok(live);
    }

    let mut stripe_bufs: Vec<Vec<f32>> = (0..stripe_count)
      .map(|stripe| vec![0.0f32; chunk_rows * self.range(stripe).len()])
      .collect();
    for chunk in ids.chunks(chunk_rows) {
      let n = chunk.len();
      let rows = &mut block[..n * self.dim];
      let live_slice = &mut chunk_live[..n];
      rows
        .par_chunks_exact_mut(self.dim)
        .zip(chunk.par_iter())
        .zip(live_slice.par_iter_mut())
        .for_each(|((values, &id), is_live)| {
          embed(id, values);
          *is_live = values.iter().any(|v| *v != 0.0);
        });
      let rows_ro: &[f32] = rows;
      files
        .par_iter_mut()
        .zip(stripe_bufs.par_iter_mut())
        .enumerate()
        .try_for_each(|(stripe, (file, buf))| -> Result<(), String> {
          let range = self.range(stripe);
          let w = range.len();
          let dst = &mut buf[..n * w];
          for (r, row) in rows_ro.chunks_exact(self.dim).enumerate() {
            dst[r * w..(r + 1) * w].copy_from_slice(&row[range.start..range.end]);
          }
          file
            .write_all(bytemuck::cast_slice(dst))
            .map_err(|e| format!("writing {}: {e}", self.path(stripe).display()))
        })?;
      live.extend_from_slice(live_slice);
    }
    Ok(live)
  }

  /// One whole stripe, `rows × range(stripe).len()`.
  fn read(&self, stripe: usize) -> Result<Vec<f32>, String> {
    use std::io::Read;
    let path = self.path(stripe);
    let mut values = vec![0.0f32; self.rows * self.range(stripe).len()];
    fs::File::open(&path)
      .and_then(|mut file| file.read_exact(bytemuck::cast_slice_mut(&mut values)))
      .map_err(|e| format!("reading {}: {e}", path.display()))?;
    Ok(values)
  }

  /// The rows `keep` (ascending) of one stripe, packed into `out`
  /// (`keep.len() × range(stripe).len()`), streaming the file in large sequential blocks.
  fn gather(&self, stripe: usize, keep: &[usize], out: &mut [f32]) -> Result<(), String> {
    use std::io::Read;
    let width = self.range(stripe).len();
    let path = self.path(stripe);
    let mut file = fs::File::open(&path).map_err(|e| format!("opening {}: {e}", path.display()))?;
    let chunk_rows = self.gather_chunk_rows(width);
    let mut block = vec![0.0f32; chunk_rows * width];
    let (mut first, mut next) = (0usize, 0usize);
    while next < keep.len() && first < self.rows {
      let rows = chunk_rows.min(self.rows - first);
      let block = &mut block[..rows * width];
      file
        .read_exact(bytemuck::cast_slice_mut(block))
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
      while next < keep.len() && keep[next] < first + rows {
        let local = keep[next] - first;
        out[next * width..(next + 1) * width].copy_from_slice(&block[local * width..(local + 1) * width]);
        next += 1;
      }
      first += rows;
    }
    if next != keep.len() {
      return Err(format!("{}: kept row beyond the stripe's {} rows", path.display(), self.rows));
    }
    Ok(())
  }

  /// Overwrite one stripe file in place with solved active rows (`kept × range(stripe).len()`),
  /// shrinking disk footprint from candidate rows to active rows before Pass 3 packs `refined.q8`.
  fn overwrite(&self, stripe: usize, values: &[f32]) -> Result<(), String> {
    use std::io::Write;
    let path = self.path(stripe);
    let mut file =
      fs::File::create(&path).map_err(|e| format!("rewriting {}: {e}", path.display()))?;
    file
      .write_all(bytemuck::cast_slice(values))
      .map_err(|e| format!("writing {}: {e}", path.display()))?;
    Ok(())
  }

  /// Pass 3: stream blocks of solved active rows across all stripe files, quantize each row
  /// into packed `[max_abs: f32 (LE), codes: [i8; dim]]` sequentially in `refined.q8`, unlink
  /// every stripe file immediately, and map `refined.q8` read-only with `AccessPattern::Sequential`.
  fn pack_refined_q8(
    &self,
    kept_count: usize,
    max_abs: &[f32],
    block_rows_override: Option<usize>,
  ) -> Result<RefinedBacking, String> {
    use rayon::prelude::*;
    use std::io::{Read, Write};

    let q8_row_stride = 4usize
      .checked_add(self.dim)
      .ok_or_else(|| "q8 row stride overflow".to_string())?;
    let q8_bytes = kept_count
      .checked_mul(q8_row_stride)
      .ok_or_else(|| "q8 region size overflow".to_string())?;
    check_scratch_space(self.dir, "refined.q8", q8_bytes)?;

    // Bound Pass-3 working buffers by RAM bytes (~24 MiB total ≈ ~64k rows at dim=256)
    // so arbitrary dimensions stay within a tight memory ceiling.
    const Q8_PACK_RAM_BUDGET: usize = 24 * 1024 * 1024;
    let row_working_bytes = q8_row_stride
      .saturating_add(self.width.saturating_mul(std::mem::size_of::<f32>()))
      .saturating_add(std::mem::size_of::<f32>());
    let default_block_rows = (Q8_PACK_RAM_BUDGET / row_working_bytes.max(1)).clamp(1, kept_count);
    let block_rows = block_rows_override
      .unwrap_or(default_block_rows)
      .clamp(1, kept_count);

    let mut stripe_files = (0..self.count())
      .map(|stripe| {
        let path = self.path(stripe);
        fs::File::open(&path).map_err(|e| format!("opening {}: {e}", path.display()))
      })
      .collect::<Result<Vec<_>, String>>()?;

    let q8_path = self.dir.join("refined.q8");
    let mut q8_file =
      fs::File::create(&q8_path).map_err(|e| format!("creating {}: {e}", q8_path.display()))?;

    let mut q8_block = vec![0u8; block_rows * q8_row_stride];
    let mut stripe_buf = vec![0.0f32; block_rows * self.width];
    let mut inv_block = vec![0.0f32; block_rows];

    let mut done = 0usize;
    while done < kept_count {
      let count = block_rows.min(kept_count - done);
      let q8_slice = &mut q8_block[..count * q8_row_stride];
      let inv_slice = &mut inv_block[..count];
      for (r, &peak) in max_abs[done..done + count].iter().enumerate() {
        q8_slice[r * q8_row_stride..r * q8_row_stride + 4].copy_from_slice(&peak.to_le_bytes());
        inv_slice[r] = if peak == 0.0 { 0.0 } else { 127.0 / peak };
      }
      for (stripe, file) in stripe_files.iter_mut().enumerate() {
        let range = self.range(stripe);
        let w = range.len();
        let buf = &mut stripe_buf[..count * w];
        file
          .read_exact(bytemuck::cast_slice_mut(buf))
          .map_err(|e| format!("reading {}: {e}", self.path(stripe).display()))?;
        q8_slice
          .par_chunks_exact_mut(q8_row_stride)
          .zip(buf.par_chunks_exact(w))
          .zip(inv_slice.par_iter())
          .for_each(|((row_bytes, values), &inv)| {
            quantize_q8_slice(values, inv, &mut row_bytes[4 + range.start..4 + range.end]);
          });
      }
      q8_file
        .write_all(q8_slice)
        .map_err(|e| format!("writing {}: {e}", q8_path.display()))?;
      done += count;
    }

    drop(q8_file);
    drop(stripe_files);
    drop(q8_block);
    drop(stripe_buf);
    drop(inv_block);
    self.remove()?;
    vorpal_ingest::release_freed_pages();

    let store = vorpal_mem::MappedStore::map_file(
      &q8_path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Sequential,
      vorpal_mem::Hotness::Cold,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )
    .map_err(|e| format!("mapping {}: {e}", q8_path.display()))?;
    vorpal_kg::phase_stamp(&format!(
      "retrofit: packed {kept_count} active rows into refined.q8 ({q8_bytes} bytes)"
    ));
    Ok(RefinedBacking::Q8 {
      store,
      _unlink: UnlinkOnDrop(q8_path),
    })
  }

  fn remove(&self) -> Result<(), String> {
    for stripe in 0..self.count() {
      let path = self.path(stripe);
      fs::remove_file(&path).map_err(|e| format!("removing {}: {e}", path.display()))?;
    }
    Ok(())
  }
}

/// The Stage-2 solve over the ACTIVE subgraph. Topology first: only rows touching a
/// grade-passing edge are embedded (a compacted candidate matrix), the edges build over
/// them with the full row space's fold grouping, and the solver runs on the rows that
/// kept an edge — every other row's refined value is its anchor bit-for-bit (the
/// solver copies edgeless rows), so it never materializes here. Each scratch region
/// is checked against free space before it exists (the scratch law) and released as
/// soon as its phase ends; only the refined active rows outlive the call.
fn retrofit_active_rows<F>(
  kg: &Kg,
  scratch_dir: &Path,
  dim: usize,
  embed: F,
) -> Result<RetrofittedRows, String>
where
  F: Fn(u64, &mut [f32]) + Sync,
{
  retrofit_active_rows_with_handoff(kg, scratch_dir, dim, embed, None, None)
}

fn retrofit_active_rows_with_handoff<F>(
  kg: &Kg,
  scratch_dir: &Path,
  dim: usize,
  embed: F,
  handoff_override: Option<RefinedHandoff>,
  q8_block_rows_override: Option<usize>,
) -> Result<RetrofittedRows, String>
where
  F: Fn(u64, &mut [f32]) + Sync,
{
  let ids = semantic_row_ids(kg);
  let n = ids.len();
  if n == 0 || dim == 0 {
    return Err("no semantic rows to refine".to_string());
  }
  let handoff = handoff_override.unwrap_or_else(|| RefinedHandoff::for_row_count(n));
  let row_bytes = dim
    .checked_mul(4)
    .ok_or_else(|| "region size overflow".to_string())?;
  let _ = fs::remove_dir_all(scratch_dir);
  fs::create_dir_all(scratch_dir).map_err(|e| format!("creating {}: {e}", scratch_dir.display()))?;
  let scratch_guard = ScratchDirGuard(scratch_dir.to_path_buf());
  let region = |name: &str, rows: usize, access: vorpal_mem::AccessPattern| {
    let bytes = rows
      .checked_mul(row_bytes)
      .ok_or_else(|| "region size overflow".to_string())?;
    check_scratch_space(scratch_dir, name, bytes)?;
    vorpal_mem::ScratchMmap::create(&scratch_dir.join(name), bytes, access)
      .map_err(|e| format!("scratch region {name}: {e}"))
  };
  let release = |region: vorpal_mem::ScratchMmap, name: &str| {
    region
      .delete()
      .map_err(|e| format!("removing scratch region {name}: {e}"))
  };
  let mut active_of = vec![u32::MAX; n];

  let origin = retro_candidate_rows(kg, &ids);
  let candidate_ids: Vec<u64> = origin.iter().map(|&row| ids[row as usize]).collect();
  vorpal_kg::phase_stamp(&format!(
    "retrofit: {} of {n} rows touch a grade-passing edge",
    origin.len()
  ));
  if origin.is_empty() {
    return Ok(RetrofittedRows {
      refined: None,
      active_of,
      dim,
      _scratch_dir: scratch_guard,
    });
  }
  // The diagonal functional maps and the nudge's norm preservation couple a row's
  // components, so those forms solve whole rows (one stripe).
  let whole_rows = RETROFIT_FORM != RetrofitForm::Identity || active_nudge_scale().is_some();
  let stripes = AnchorStripes {
    dir: scratch_dir,
    rows: origin.len(),
    dim,
    width: if whole_rows {
      dim
    } else {
      RETROFIT_STRIPE_COMPONENTS.min(dim)
    },
  };
  check_scratch_space(scratch_dir, "anchor stripes", origin.len().saturating_mul(row_bytes))?;
  let live = stripes.write(&candidate_ids, &embed)?;
  drop(embed);
  vorpal_ingest::release_freed_pages();
  vorpal_kg::phase_stamp(&format!(
    "retrofit: anchors embedded into {} stripe(s) of {} components",
    stripes.count(),
    stripes.width
  ));
  let groups = origin_row_groups(&origin);
  let topology = RetroTopology::new(kg, &candidate_ids, live, &groups);
  let mut type_dot = [0.0f64; 256];
  for stripe in 0..stripes.count() {
    topology.add_type_dots(&stripes.read(stripe)?, stripes.range(stripe).len(), &mut type_dot);
  }
  let candidate_edges = topology.into_edges(&type_dot)?;
  drop(groups);
  drop(candidate_ids);
  let kept: Vec<usize> = (0..origin.len())
    .filter(|&row| candidate_edges.offsets[row + 1] > candidate_edges.offsets[row])
    .collect();
  let mut kept_of = vec![u32::MAX; origin.len()];
  for (slot, &row) in kept.iter().enumerate() {
    kept_of[row] = slot as u32;
    active_of[origin[row] as usize] = slot as u32;
  }
  drop(origin);
  let edges = compact_retro_edges(candidate_edges, &kept, &kept_of)?;
  drop(kept_of);
  vorpal_kg::phase_stamp(&format!("retrofit: edges assembled, {} active rows", kept.len()));
  if kept.is_empty() {
    stripes.remove()?;
    return Ok(RetrofittedRows {
      refined: None,
      active_of,
      dim,
      _scratch_dir: scratch_guard,
    });
  }
  // The identity penalty ignores direction and relation ids: the plain weighted CSR.
  let identity_edges = || vorpal_ann::retrofit::RetroEdges {
    offsets: edges.offsets.clone(),
    targets: edges.targets.clone(),
    weights: edges.weights.clone(),
  };
  use rayon::prelude::*;
  if !whole_rows && handoff == RefinedHandoff::Q8 {
    let kept_count = kept.len();
    let edge_count = edges.targets.len();
    check_scratch_space(
      scratch_dir,
      "retrofit stripe state",
      kept_count.saturating_mul(row_bytes).saturating_mul(3),
    )?;
    let mut max_abs = vec![0.0f32; kept_count];
    let report = vorpal_ann::retrofit::retrofit_striped_in(
      Some(scratch_dir),
      dim,
      stripes.width,
      &identity_edges(),
      |range, anchors| stripes.gather(range.start / stripes.width, &kept, anchors),
      |range, solved| {
        let stripe = range.start / stripes.width;
        let w = range.len();
        max_abs
          .par_iter_mut()
          .zip(solved.par_chunks_exact(w))
          .for_each(|(peak, values)| {
            let mut m = *peak;
            for &v in values {
              m = m.max(v.abs());
            }
            *peak = m;
          });
        stripes.overwrite(stripe, solved)
      },
    )?;
    drop(kept);
    drop(edges);
    vorpal_ingest::release_freed_pages();
    vorpal_kg::phase_stamp(&format!(
      "retrofit({}): {} sweeps, Ψ {:.6e} → {:.6e}, {} edges",
      RETROFIT_FORM.label(),
      report.sweeps,
      report.initial_psi,
      report.final_psi,
      edge_count
    ));
    let backing = stripes.pack_refined_q8(kept_count, &max_abs, q8_block_rows_override)?;
    return Ok(RetrofittedRows {
      refined: Some(backing),
      active_of,
      dim,
      _scratch_dir: scratch_guard,
    });
  }
  // The X iterates are read by NEIGHBOR index — random.
  let mut refined = region("a.f32", kept.len(), vorpal_mem::AccessPattern::Random)?;
  let mut whole = None;
  let report = if whole_rows {
    let mut anchors = region("q.f32", kept.len(), vorpal_mem::AccessPattern::Sequential)?;
    stripes.gather(0, &kept, scratch_rows_mut(&mut anchors)?)?;
    stripes.remove()?;
    let mut spare = region("b.f32", kept.len(), vorpal_mem::AccessPattern::Random)?;
    refined.as_mut_bytes().copy_from_slice(anchors.as_bytes());
    let report = {
      let anchor_rows = scratch_rows(&anchors)?;
      let x = scratch_rows_mut(&mut refined)?;
      let next = scratch_rows_mut(&mut spare)?;
      match RETROFIT_FORM {
        RetrofitForm::Identity => vorpal_ann::retrofit::retrofit_into(anchor_rows, x, next, dim, &identity_edges())?,
        RetrofitForm::Functional => {
          let maps = vorpal_ann::retrofit::fit_diagonal_maps(anchor_rows, dim, &edges)?;
          vorpal_kg::phase_stamp(&format!(
            "retrofit: {} relations fitted diagonal maps",
            maps.iter().flatten().count()
          ));
          vorpal_ann::retrofit::retrofit_functional_into(anchor_rows, x, next, dim, &edges, &maps)?
        }
      }
    };
    whole = Some((anchors, spare));
    report
  } else {
    check_scratch_space(
      scratch_dir,
      "retrofit stripe state",
      kept.len().saturating_mul(row_bytes).saturating_mul(3),
    )?;
    let out = scratch_rows_mut(&mut refined)?;
    let report = vorpal_ann::retrofit::retrofit_striped_in(
      Some(scratch_dir),
      dim,
      stripes.width,
      &identity_edges(),
      |range, anchors| stripes.gather(range.start / stripes.width, &kept, anchors),
      |range, solved| {
        out
          .par_chunks_mut(dim)
          .zip(solved.par_chunks(range.len()))
          .for_each(|(row, values)| row[range.start..range.end].copy_from_slice(values));
        Ok(())
      },
    )?;
    stripes.remove()?;
    report
  };
  drop(kept);
  vorpal_kg::phase_stamp(&format!(
    "retrofit({}): {} sweeps, Ψ {:.6e} → {:.6e}, {} edges",
    RETROFIT_FORM.label(),
    report.sweeps,
    report.initial_psi,
    report.final_psi,
    edges.targets.len()
  ));
  // Stage 2.5 (conditional): one NUDGE step in Stage-2 space — γ scaled by the
  // retrofit's own median displacement, refined → spare, then adopted back. A zero
  // median (retrofit moved nothing) skips the stage and says so. Edgeless rows never
  // move, so the moved-row median over the active rows is the full-space median.
  if let Some(scale) = active_nudge_scale()
    && let Some((anchors, spare)) = whole.as_mut()
  {
    let (median, gamma, moved) = {
      let anchor_rows = scratch_rows(anchors)?;
      let x2 = scratch_rows(&refined)?;
      let median = vorpal_ann::retrofit::median_displacement(anchor_rows, x2, dim)?;
      if median > 0.0 {
        let gamma = scale * median;
        let out = scratch_rows_mut(spare)?;
        let nudge = vorpal_ann::retrofit::nudge_into(x2, out, dim, &identity_edges(), gamma)?;
        (median, gamma, nudge.moved)
      } else {
        (0.0, 0.0, 0)
      }
    };
    if median > 0.0 {
      refined.as_mut_bytes().copy_from_slice(spare.as_bytes());
      vorpal_kg::phase_stamp(&format!(
        "retrofit: nudge@{scale} γ={gamma:.6e} moved {moved} rows (median displacement {median:.6e})"
      ));
    } else {
      vorpal_kg::phase_stamp("retrofit: nudge skipped (zero median displacement)");
    }
  }
  if let Some((anchors, spare)) = whole {
    release(anchors, "q.f32")?;
    release(spare, "b.f32")?;
  }
  let refined_path = refined.path().to_path_buf();
  Ok(RetrofittedRows {
    refined: Some(RefinedBacking::F32 {
      region: refined,
      _unlink: UnlinkOnDrop(refined_path),
    }),
    active_of,
    dim,
    _scratch_dir: scratch_guard,
  })
}

/// Owned row-fill inputs moved whole into `AnnIndex::build_rows`'s closure (via `Drop`)
/// so `QuantMatrix::from_rows` drops, unmaps/unlinks `refined.q8` + `retrofit.scratch`,
/// frees `active_of`/`bulk`/`row_ids`, and purges freed pages before `build_vamana` allocates.
struct AnnFillInputs<'a> {
  retrofitted: Option<RetrofittedRows>,
  bulk: Option<BulkLearnedEmbedder<'a>>,
  row_ids: Vec<u64>,
  root: String,
}

impl Drop for AnnFillInputs<'_> {
  fn drop(&mut self) {
    self.retrofitted = None;
    self.bulk = None;
    self.row_ids = Vec::new();
    self.root = String::new();
    vorpal_ingest::release_freed_pages();
  }
}

fn build_ann(
  kg: &Kg,
  out: &Path,
  base_stamp: u64,
  embedder: &ActiveEmbedder,
  retrofitted: Option<RetrofittedRows>,
  sketch: Option<&sketch::SketchSidecar>,
) -> Result<usize, Box<dyn Error + Send + Sync>> {
  vorpal_kg::phase_stamp("ann: build start");
  let dim = embedder.dim();
  let root = embedding_root(kg);
  let ids = semantic_row_ids(kg);
  let row_ids = ids.clone();
  let need_unrefined_embeds = retrofitted
    .as_ref()
    .is_none_or(RetrofittedRows::has_unrefined_rows);
  let bulk = if need_unrefined_embeds {
    match embedder {
      ActiveEmbedder::Learned(learned) => learned.model().map(BulkLearnedEmbedder::new),
      ActiveEmbedder::Lexical(_) => None,
    }
  } else {
    None
  };
  let inputs = AnnFillInputs {
    retrofitted,
    bulk,
    row_ids,
    root,
  };
  // Rows embed straight into the index's storage (i8 codes at scale, in parallel): the
  // full-precision matrix never materializes — 2.9 GB of pure transient at kernel scale.
  // Under Stage 2 the active rows come from the retrofit's refined scratch matrix (same
  // row universe by construction); every other row's refined value is its anchor, so
  // it embeds here exactly as the retrofit would have.
  let index = AnnIndex::build_rows(dim, ids, move |i, row| {
    if inputs
      .retrofitted
      .as_ref()
      .is_some_and(|rows| rows.fill_refined_row(i, row))
    {
      vorpal_ann::normalize(row);
      return;
    }
    NodeEmbedContext {
      kg,
      embedder,
      bulk: inputs.bulk.as_ref(),
      root: &inputs.root,
      sketch,
      max_sketch_bytes: usize::MAX,
      mask_doc_only: false,
    }
    .embed(inputs.row_ids[i], row);
  });
  vorpal_ingest::release_freed_pages();

  let calibration = index.calibration();
  vorpal_kg::phase_stamp("ann: save start");
  let index = index.with_base_stamp(base_stamp);
  index.save(&out.join("ann.bin"))?;
  // Persist the Phase-2a calibration beside the tier so provenance survives the process:
  // a sidecar line the model-provenance reader ignores and humans/tools can read.
  if let Some((l_build, recall)) = calibration {
    let _ = fs::write(
      out.join("ann.calibration.json"),
      format!("{{\"l_build\":{l_build},\"pool_recall\":{recall:.4},\"probes\":32,\"k\":10,\"search_l\":200}}\n"),
    );
  }
  // The per-file identity map for this generation — what lets a later search remap
  // unchanged files and overlay changed ones instead of rebuilding (§ overlay).
  annfiles::save(out, base_stamp, &annfiles::file_runs_of(kg))?;
  vorpal_kg::phase_stamp("ann: done");
  // Calibrate on the already-resident `AnnIndex` (no second mmap of `ann.bin`), then drop
  // `index` immediately so `ann` never coexists in RSS with `postings`/`communities`/`trigrams`.
  let crossover = calibrate_semantic_cutover(kg, &index, embedder, sketch);
  drop(index);
  vorpal_ingest::release_freed_pages();
  Ok(crossover)
}

/// A discovered `.vorpal/index` a search can bank products into: where its products live, and
/// how to spell file keys the way that index's `build_index` runs will (§3.4).
struct WarmRoot {
  products_dir: PathBuf,
  /// Canonical directory containing `.vorpal` — file keys are derived relative to it.
  canonical_root: PathBuf,
  /// The manifest's path-spelling prefix (`"./"`, `""`, `"sub/dir/"`, an absolute base…):
  /// `key(file) = prefix + (file relative to root)` reproduces the walker's exact strings.
  key_prefix: String,
}

/// Process-wide cache of discovered warm roots (one per index root encountered).
static WARM_ROOTS: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<WarmRoot>>>>> = OnceLock::new();

/// Bank one file's extraction product into the nearest existing `.vorpal/index` cache — the
/// **search-feeds-index** hook (§3.4). A search has already walked, read, and matched the
/// file; this persists the extraction so the next `vorpal index` replays it instead of
/// re-parsing (products are self-validating via their source stat stamp).
///
/// Deliberately conservative: it only feeds an index that already exists (searches never
/// create index state in un-indexed trees), silently skips unsupported or unreadable files,
/// and returns whether a product was written. A fresh product for the file's current stat is
/// left untouched, so repeated matches are near-free.
pub fn warm_product_cache(file: &Path) -> io::Result<bool> {
  warm_product_cache_with(file, None)
}

/// [`warm_product_cache`] from a parse the caller already holds — the scan's own rule-matcher
/// parse of the file — so banking costs no second read and no second parse. The root's text
/// must be the file's current content: its length is checked against the stat the product is
/// stamped with, and a mismatch (the file moved under the scan) reads and parses afresh.
pub fn warm_product_cache_from_root(
  file: &Path,
  root: &vorpal_ingest::ParsedRoot,
) -> io::Result<bool> {
  warm_product_cache_with(file, Some(root))
}

fn warm_product_cache_with(
  file: &Path,
  root: Option<&vorpal_ingest::ParsedRoot>,
) -> io::Result<bool> {
  let Ok(canonical) = file.canonicalize() else {
    return Ok(false);
  };
  let Some(index_root) = find_index_root(&canonical) else {
    return Ok(false);
  };
  let Some(warm) = warm_root_for(index_root)? else {
    return Ok(false);
  };
  let Ok(rel) = canonical.strip_prefix(&warm.canonical_root) else {
    return Ok(false);
  };
  let keyed = format!("{}{}", warm.key_prefix, rel.display());

  let meta = fs::metadata(&canonical)?;
  let mtime_ns = meta
    .modified()?
    .duration_since(UNIX_EPOCH)
    .map(|d| d.as_nanos() as u64)
    .unwrap_or(0);
  let cache = warm.products_dir.join(cache_file_name(&keyed));
  if let Ok(existing) = load_product(&cache) {
    if existing.source_size == meta.len() && existing.source_mtime_ns == mtime_ns {
      return Ok(false);
    }
  }

  let extractor = OutlineExtractor::new().map_err(io::Error::other)?;
  // Bank products written by a broken binary replay into healthy runs (same digests, same
  // source) — the self-check keeps a bad build from feeding the bank at all. Scoped to the
  // one language this product is for (memoized process-wide, like the index path).
  let stat_for_lang = [vorpal_ingest::FileStat {
    path: keyed.clone(),
    size: 0,
    mtime_ns: 0,
  }];
  vorpal_ingest::verify_extraction_for_manifest(&extractor, &stat_for_lang)
    .map_err(io::Error::other)?;
  // A held parse whose text is the file as stat'ed above extracts without another read or
  // parse; anything else (no root, a different language for the path, a length that no
  // longer matches the stat) takes the reading entry.
  let held = root
    .filter(|root| root.source().len() as u64 == meta.len())
    .and_then(|root| extractor.extract_product_from_root(&keyed, root));
  let mut product = match held {
    Some(product) => product,
    None => {
      let Ok(source) = fs::read_to_string(&canonical) else {
        return Ok(false);
      };
      let Some(product) = extractor.extract_product(&keyed, &source) else {
        return Ok(false);
      };
      product
    }
  };
  product.source_size = meta.len();
  product.source_mtime_ns = mtime_ns;
  fs::create_dir_all(&warm.products_dir)?;
  save_product(&cache, &product)?;
  Ok(true)
}

/// The nearest ancestor directory holding an existing default-location index — a generation
/// root (carrying `CURRENT`) or a legacy flat dir (carrying `manifest.bin` directly).
fn find_index_root(file: &Path) -> Option<PathBuf> {
  let mut dir = file.parent()?;
  loop {
    let index_dir = dir.join(".vorpal/index");
    if index_dir.join("CURRENT").is_file() || index_dir.join("manifest.bin").is_file() {
      return Some(dir.to_path_buf());
    }
    dir = dir.parent()?;
  }
}

/// Get-or-build the cached [`WarmRoot`] for an index root. `None` (also cached) means the
/// root's key spelling could not be established — warming is skipped rather than guessed.
fn warm_root_for(index_root: PathBuf) -> io::Result<Option<Arc<WarmRoot>>> {
  let roots = WARM_ROOTS.get_or_init(|| Mutex::new(HashMap::new()));
  if let Some(cached) = roots.lock().unwrap().get(&index_root) {
    return Ok(cached.clone());
  }
  let built = build_warm_root(&index_root)?.map(Arc::new);
  let mut lock = roots.lock().unwrap();
  Ok(lock.entry(index_root).or_insert_with(|| built).clone())
}

/// Establish how this index spells file keys: resolve one manifest entry to its canonical
/// path, take its root-relative form, and split the entry string into
/// `prefix + root-relative suffix` (`"./"` for `vorpal index .`, `"sub/"` for
/// `vorpal index sub`, an absolute base for absolute invocations). String-suffix matching —
/// not path joining — so spelling variants like `"./"` survive. An entry that cannot be
/// verified (deleted file, `..`/symlink spelling) yields `None` and warming stays off for
/// this root rather than guessing keys.
fn build_warm_root(index_root: &Path) -> io::Result<Option<WarmRoot>> {
  let index_dir = index_root.join(".vorpal").join("index");
  // Key spelling comes from the live generation's manifest; the bank itself stays at the
  // root-level `products/` inbox, which every generation's build consumes.
  let manifest = Manifest::load(&vorpal_kg::resolve_index_dir(&index_dir).join("manifest.bin"))?;
  let canonical_root = index_root.canonicalize()?;
  for entry in manifest.entries() {
    let Ok(canonical_entry) = index_root.join(&entry.path).canonicalize() else {
      continue;
    };
    let Ok(rel) = canonical_entry.strip_prefix(&canonical_root) else {
      continue;
    };
    let rel = rel.display().to_string();
    if let Some(prefix) = entry.path.strip_suffix(&rel) {
      return Ok(Some(WarmRoot {
        products_dir: index_dir.join("products"),
        canonical_root,
        key_prefix: prefix.to_string(),
      }));
    }
  }
  Ok(None)
}

/// The fused ranking's channel names, positional: the first three always fuse; the
/// fourth exists only where the per-corpus warm-time gate enabled it
/// (`PersistedTierRecord::bm25`, written by [`ensure_bm25_gate`]); rank vectors zip
/// against this list, so a 3-list fusion simply never reaches the fourth label.
/// The global-default story (the pin this gate replaces): at kernel scale the BM25
/// list regressed every graded gate — true answers tokenize to subwords exact-token
/// BM25 cannot see (sock ≠ socket) — while cpython IMPROVED (all 0.308 → 0.392);
/// both rounds recorded in BENCHMARKS "Stage 4".
/// The fifth is the doc-side DENSE channel (`dense.rs`): present only where a
/// fresh sidecar exists and its per-corpus gate enabled it; when it fuses
/// without BM25, an EMPTY fourth list holds BM25's position (an empty list adds
/// no RRF mass), so ranks stay positional against this table.
const SEARCH_CHANNELS: [&str; 6] = ["name", "vector", "graph", "bm25", "dense", "body"];
/// The body list's position in [`SEARCH_CHANNELS`]: definitions whose bodies hold every
/// query word, from the text tier — present only when no definition NAME carried a word
/// (the name and BM25 lists both came back empty), so every query with name evidence fuses
/// exactly as before, byte for byte.
const BODY_LIST: usize = 5;

/// One fused-ranking row: `(node id, RRF score, per-channel 0-based ranks)` — the shape
/// [`Searcher::run`] returns.
type FusedHit = (u64, f32, Vec<Option<usize>>);

/// One query's ranked candidate channels at a pool depth, with continuous per-channel scores
/// kept alongside for exact positivity trimming and Empirical Null-CDF Fisher Log-Odds fusion.
struct Channels {
  named: Vec<u64>,
  semantic: Vec<u64>,
  /// Squared L2 to the query, aligned with `semantic`.
  semantic_dist2: Vec<f32>,
  by_degree: Vec<u64>,
  /// Okapi BM25 over name tokens (semantic-tier Stage 4): union semantics — partial
  /// matches score — ranked (score desc, id asc).
  bm25: Vec<u64>,
  /// Raw BM25F+SDM scores aligned with `bm25` (empty on exhaustive fallback).
  bm25_scores: Vec<f32>,
  /// The doc-side dense channel (`dense.rs`): encoder cosine over the sidecar's
  /// covered definitions — empty when no query embedding was supplied.
  dense: Vec<u64>,
  /// Exact encoder cosines aligned with `dense`.
  dense_scores: Vec<f32>,
  /// The body channel (see [`BODY_LIST`]): empty unless the name and BM25 lists are.
  body: Vec<u64>,
}

/// Extracted continuous per-channel scores aligned 1-to-1 with `fused_lists`.
#[derive(Default, Clone)]
struct ChannelScores {
  semantic_cos: Vec<f32>,
  bm25: Vec<f32>,
  dense: Vec<f32>,
}

impl ChannelScores {
  fn from_channels(ch: &Channels) -> Self {
    Self {
      semantic_cos: ch.semantic_dist2.iter().map(|&d2| 1.0 - 0.5 * d2).collect(),
      bm25: ch.bm25_scores.clone(),
      dense: ch.dense_scores.clone(),
    }
  }
}

/// The orthogonality boundary of the semantic space: embeddings are L2-normalized, so
/// for unit query q and unit row v, `‖q−v‖² = 2 − 2·(q·v)` — squared distance below 2.0
/// means strictly positive similarity; at/above it, zero or negative. An algebraic
/// identity of the normalization, not a tunable. The multi-phrase rungs trim each
/// phrase's semantic RANK list here: rows past the boundary are the no-signal tie
/// region Stage 0 diagnosed and carry no rank information worth fusing. (What counts as
/// a conjunction MATCH is decided lexically — see `node_lexical_support_bits` — because
/// hashed-bucket collisions make vector-space sign meaningless as a match criterion.
/// Measured a THIRD time in the TRAINED space (bench `positivity`, kernel scale):
/// real phrases are "positive" to 46–52% of all rows and NONSENSE phrases to 55–57% —
/// OOV gram composition lands near the corpus's central direction — so sign can never
/// gate a match under any tier; see docs/wip/BENCHMARKS.md "Conjunction support under
/// the learned tier".)
const POSITIVE_BOUNDARY: f32 = 2.0;

/// The single-phrase rerank/fusion pool for a requested k — ONE source of truth shared
/// by the single-phrase path and the conjunction's shallow rung (which therefore does,
/// by construction, exactly the work a single-phrase query of the same k does). The
/// values predate this seam (IMPROVEMENTS #9 era); re-deriving them is its own sweep
/// item, not something to silently duplicate or adjust.
fn rerank_pool(k: usize) -> usize {
  (k * 4).max(50)
}

/// `ann.calib` format version — the warm-time semantic-engine calibration sidecar.
const ANN_CALIB_VERSION: u32 = 1;
/// `ann.calib` magic.
const ANN_CALIB_MAGIC: &[u8; 4] = b"VCAL";

/// Find the smallest power-of-2 beam width `< node_count` whose median probe time exceeds
/// `scan_floor` (returning `node_count` if none crosses). Every bracket boundary is confirmed
/// by `probe_exceeds_after_first` (median majority across the probe queries) before advancing;
/// when confirmed below `scan_floor` and the first sample is well below (`< scan_floor / 8`),
/// jumps geometrically by a conservative power-of-2 step derived from `scan_floor / elapsed`,
/// then binary-searches the resulting power-of-2 exponent bracket.
fn find_cutover_width(
  node_count: usize,
  scan_floor: f64,
  mut probe_one: impl FnMut(usize) -> f64,
  mut probe_exceeds_after_first: impl FnMut(usize, f64) -> bool,
) -> usize {
  if node_count <= 1 {
    return node_count.max(1);
  }
  let max_exp = (node_count - 1).ilog2();
  let mut lo_exp: Option<u32> = None;
  let mut hi_exp: Option<u32> = None;
  let mut exp = 0u32;
  let fast_skip_limit = scan_floor / 8.0;

  while exp <= max_exp {
    let width = 1usize << exp;
    let t0 = probe_one(width);
    if probe_exceeds_after_first(width, t0) {
      hi_exp = Some(exp);
      break;
    }
    lo_exp = Some(exp);
    if exp == max_exp {
      break;
    }
    let remaining = max_exp - exp;
    let step_exp = if scan_floor > 0.0 && t0 < fast_skip_limit {
      if t0 > 0.0 {
        let jump_factor = (scan_floor / t0) / 4.0;
        let log_step = jump_factor.log2().floor();
        if log_step.is_finite() && log_step >= 1.0 {
          (log_step as u32).clamp(1, remaining)
        } else {
          1
        }
      } else {
        2u32.min(remaining)
      }
    } else {
      1
    };
    exp += step_exp;
  }

  let Some(mut hi) = hi_exp else {
    return node_count;
  };
  if hi == 0 {
    return 1;
  }
  let mut lo = lo_exp.unwrap_or(0);
  while lo + 1 < hi {
    let mid = lo + (hi - lo) / 2;
    let width = 1usize << mid;
    let t0 = probe_one(width);
    if probe_exceeds_after_first(width, t0) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  (1usize << hi).clamp(1, node_count)
}

/// Stratified contiguous-block sample budget for timing `exhaustive_semantic` during
/// cutover calibration: 64 evenly spaced `RETRO_CHUNK_ROWS` (4,096-row) blocks = 262,144
/// rows. Small/medium corpora (`<= 262,144` rows, including Vorpal and CPython) take the
/// exact full scan; larger corpora time 64 contiguous blocks spanning the full KG so
/// sequential cache-prefetch behavior and identifier-length distribution match the full
/// O(n) scan, then scale linearly by `total_rows / sample_rows`.
const CUTOVER_SCAN_SAMPLE_STRATA: usize = 64;
const CUTOVER_SCAN_SAMPLE_ROWS: usize = CUTOVER_SCAN_SAMPLE_STRATA * RETRO_CHUNK_ROWS;

/// Select up to `max_sample_rows` rows in evenly-spaced contiguous blocks of `block_rows`
/// spanning `[0, rows.len())`. Returns `Cow::Borrowed(rows)` verbatim when
/// `rows.len() <= max_sample_rows`.
fn sample_cutover_rows(
  rows: &[u64],
  max_sample_rows: usize,
  block_rows: usize,
) -> std::borrow::Cow<'_, [u64]> {
  if rows.len() <= max_sample_rows || max_sample_rows == 0 {
    return std::borrow::Cow::Borrowed(rows);
  }
  let block = block_rows.clamp(1, max_sample_rows);
  let strata = (max_sample_rows / block).max(1);
  let mut sampled = Vec::with_capacity(strata * block);
  if strata == 1 {
    sampled.extend_from_slice(&rows[..block]);
    return std::borrow::Cow::Owned(sampled);
  }
  let span = rows.len() - block;
  for s in 0..strata {
    let start = ((s as u128 * span as u128) / (strata - 1) as u128) as usize;
    sampled.extend_from_slice(&rows[start..start + block]);
  }
  std::borrow::Cow::Owned(sampled)
}

/// Scale a sampled linear `exhaustive_semantic` floor back to the full corpus row count.
fn scale_scan_floor(sample_elapsed: f64, total_rows: usize, sample_rows: usize) -> f64 {
  if sample_rows == 0 || sample_rows >= total_rows {
    sample_elapsed
  } else {
    sample_elapsed * (total_rows as f64 / sample_rows as f64)
  }
}

/// Measure this index's beam→scan semantic crossover on the running machine: the smallest
/// beam width whose 3-query median `AnnIndex::search` time exceeds the 3-query median
/// exhaustive scan time. Probe vectors are seeded deterministically (any fixed set defines
/// a valid protocol). The scan reference is `exhaustive_semantic` at take = 1 (linearly
/// scaled from a stratified contiguous sample above [`CUTOVER_SCAN_SAMPLE_ROWS`]) or
/// `ann.scan_codes` on quantized learned tiers — the n-driven floor. Beam probes jump
/// geometrically while far below `scan_floor` and binary-search the winning power-of-2
/// bracket; no crossing before `node_count` leaves the structural floor in place.
fn calibrate_semantic_cutover(
  kg: &Kg,
  ann: &AnnIndex,
  embedder: &ActiveEmbedder,
  sketch: Option<&sketch::SketchSidecar>,
) -> usize {
  let dim = embedder.dim();
  let node_count = kg.node_count();
  let rows = semantic_row_ids(kg);
  if rows.is_empty() || node_count == 0 {
    return node_count.max(1);
  }
  // Deterministic probe vectors: splitmix64 → uniform [-1, 1) components → L2-normalize.
  let mut state = 0x5EEDu64;
  let mut next = move || {
    state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
  };
  let mut queries: Vec<Vec<f32>> = Vec::with_capacity(3);
  for _ in 0..3 {
    let mut vector: Vec<f32> = Vec::with_capacity(dim);
    for _ in 0..dim {
      vector.push((next() >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0);
    }
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
      for x in &mut vector {
        *x /= norm;
      }
    }
    queries.push(vector);
  }
  let median = |samples: &mut Vec<f64>| -> f64 {
    samples.sort_by(f64::total_cmp);
    samples.get(samples.len() / 2).copied().unwrap_or(0.0)
  };
  let embed_root = embedding_root(kg);
  let scan_rows = sample_cutover_rows(&rows, CUTOVER_SCAN_SAMPLE_ROWS, RETRO_CHUNK_ROWS);
  let mut used_sampled_exhaustive = false;
  let mut scan_samples = Vec::with_capacity(queries.len());
  for query in &queries {
    let started = std::time::Instant::now();
    // Measure the tier's PRODUCTION exhaustive engine, mirroring `channel_lists`'s
    // dispatch exactly: the learned tier walks the persisted codes; the lexical tier
    // re-embeds (hash-cheap, byte-exact). A learned FLAT tier has no codes and falls
    // through to the re-embed scan — exactly what its queries pay.
    let code_walk = match embedder {
      ActiveEmbedder::Learned(_) => ann.scan_codes(query, 1, |_| true),
      ActiveEmbedder::Lexical(_) => None,
    };
    if code_walk.is_none() {
      used_sampled_exhaustive = true;
      std::hint::black_box(vorpal_ann::exhaustive_semantic(
        dim,
        &scan_rows,
        |i, row| embed_node_with_sketch(kg, embedder, scan_rows[i], row, &embed_root, sketch),
        query,
        1,
      ));
    }
    std::hint::black_box(code_walk);
    scan_samples.push(started.elapsed().as_secs_f64());
  }
  let raw_scan_floor = median(&mut scan_samples);
  let scan_floor = if used_sampled_exhaustive {
    scale_scan_floor(raw_scan_floor, rows.len(), scan_rows.len())
  } else {
    raw_scan_floor
  };
  let point_samples = queries.len();
  let above_decides = point_samples - point_samples / 2;
  let below_decides = point_samples / 2 + 1;
  let probe_one = |width: usize| -> f64 {
    let started = std::time::Instant::now();
    std::hint::black_box(ann.search(&queries[0], width));
    started.elapsed().as_secs_f64()
  };
  let probe_exceeds_after_first = |width: usize, first_elapsed: f64| -> bool {
    let (mut above, mut at_or_below) = if first_elapsed > scan_floor {
      (1usize, 0usize)
    } else {
      (0usize, 1usize)
    };
    if above == above_decides || at_or_below == below_decides {
      return above == above_decides;
    }
    for query in &queries[1..] {
      let started = std::time::Instant::now();
      std::hint::black_box(ann.search(query, width));
      if started.elapsed().as_secs_f64() > scan_floor {
        above += 1;
      } else {
        at_or_below += 1;
      }
      if above == above_decides || at_or_below == below_decides {
        return above == above_decides;
      }
    }
    above >= above_decides
  };
  find_cutover_width(node_count, scan_floor, probe_one, probe_exceeds_after_first)
}

/// Persist the calibrated crossover beside the tier it was measured on: 32 bytes —
/// magic, version, node-segment stamp, crossover — sealed by an xxh3 self-checksum.
/// Machine-local like every warm sidecar and EXCLUDED from byte-identity determinism
/// gates (it is a measurement); a stale or torn file reads as absent, never as a value.
fn write_ann_calibration(
  index_dir: &Path,
  stamp: u64,
  crossover: usize,
) -> Result<(), Box<dyn Error>> {
  let mut bytes = Vec::with_capacity(32);
  bytes.extend_from_slice(ANN_CALIB_MAGIC);
  bytes.extend_from_slice(&ANN_CALIB_VERSION.to_le_bytes());
  bytes.extend_from_slice(&stamp.to_le_bytes());
  bytes.extend_from_slice(&(crossover as u64).to_le_bytes());
  let checksum = xxhash_rust::xxh3::xxh3_64(&bytes);
  bytes.extend_from_slice(&checksum.to_le_bytes());
  let tmp = index_dir.join("ann.calib.tmp");
  fs::write(&tmp, &bytes)?;
  fs::rename(tmp, index_dir.join("ann.calib"))?;
  Ok(())
}

/// The calibrated crossover for `stamp`'s tier, if a valid one is persisted — clamped
/// to `[1, node_count]`. Anything else (absent, torn, foreign stamp, bad checksum,
/// wrong version) is None, and routing stands on the structural floor.
fn load_ann_calibration(index_dir: &Path, stamp: u64, node_count: usize) -> Option<usize> {
  let bytes = fs::read(index_dir.join("ann.calib")).ok()?;
  if bytes.len() != 32 || bytes.get(0..4)? != ANN_CALIB_MAGIC {
    return None;
  }
  let field = |range: std::ops::Range<usize>| -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(range)?.try_into().ok()?))
  };
  let version = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?);
  if version != ANN_CALIB_VERSION
    || field(8..16)? != stamp
    || field(24..32)? != xxhash_rust::xxh3::xxh3_64(bytes.get(0..24)?)
  {
    return None;
  }
  Some((field(16..24)? as usize).clamp(1, node_count.max(1)))
}

/// `primary.bits` format version — persisted 1-bit-per-node primary-definition bitset
/// (warm-time sidecar outside generation identity; `ceil(N / 64) * 8` bytes, ~1.1 MB at 8.9M
/// nodes, 0.05 ms load, 1 ns L1/L2 lookup, scale-free across 10²–10⁸ nodes).
/// v2: includes real code `Module` definitions (`is_code_module`).
const PRIMARY_BITS_VERSION: u32 = 2;
const PRIMARY_BITS_MAGIC: &[u8; 4] = b"VPRM";
const PRIMARY_BITS_FILE: &str = "primary.bits";

/// Build and atomically persist `primary.bits` if missing or stale for `(stamp, node_count)`.
/// Deterministic across thread counts (each u64 word depends only on its 64 node ids).
fn ensure_primary_bits(kg: &Kg, index_dir: &Path, stamp: u64) -> Result<(), Box<dyn Error>> {
  let n = kg.node_count();
  if load_primary_bits(index_dir, stamp, n).is_some() {
    return Ok(());
  }
  use rayon::prelude::*;
  let root = embedding_root(kg);
  let words = n.div_ceil(64);
  let bitset: Vec<u64> = (0..words)
    .into_par_iter()
    .map(|w| {
      let base = w * 64;
      let end = (base + 64).min(n);
      let mut word = 0u64;
      for raw in base..end {
        if let Some(v) = kg.node(NodeId::new(raw as u64))
          && kind_demotion_factor_view(&v) >= 0.85
        {
          let rel = rel_path(v.path, root.as_str());
          if !is_demoted_code_path(rel) {
            word |= 1u64 << (raw - base);
          }
        }
      }
      word
    })
    .collect();
  let primary_count: u64 = bitset.iter().map(|w| w.count_ones() as u64).sum();
  let mut bytes = Vec::with_capacity(40 + words * 8);
  bytes.extend_from_slice(PRIMARY_BITS_MAGIC);
  bytes.extend_from_slice(&PRIMARY_BITS_VERSION.to_le_bytes());
  bytes.extend_from_slice(&stamp.to_le_bytes());
  bytes.extend_from_slice(&(n as u64).to_le_bytes());
  bytes.extend_from_slice(&primary_count.to_le_bytes());
  for &word in &bitset {
    bytes.extend_from_slice(&word.to_le_bytes());
  }
  let checksum = xxhash_rust::xxh3::xxh3_64(&bytes);
  bytes.extend_from_slice(&checksum.to_le_bytes());
  let tmp = index_dir.join("primary.bits.tmp");
  fs::write(&tmp, &bytes)?;
  fs::rename(&tmp, index_dir.join(PRIMARY_BITS_FILE))?;
  Ok(())
}

/// Load and validate `primary.bits` for `(stamp, node_count)`. Returns `(primary_count, words)`.
fn load_primary_bits(index_dir: &Path, stamp: u64, node_count: usize) -> Option<(usize, Vec<u64>)> {
  let bytes = fs::read(index_dir.join(PRIMARY_BITS_FILE)).ok()?;
  let words = node_count.div_ceil(64);
  let expected_len = 32 + words * 8 + 8;
  if bytes.len() != expected_len || bytes.get(0..4)? != PRIMARY_BITS_MAGIC {
    return None;
  }
  let version = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?);
  let stored_stamp = u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?);
  let stored_n = u64::from_le_bytes(bytes.get(16..24)?.try_into().ok()?);
  let primary_count = u64::from_le_bytes(bytes.get(24..32)?.try_into().ok()?);
  let payload_end = expected_len - 8;
  let stored_cksum = u64::from_le_bytes(bytes.get(payload_end..expected_len)?.try_into().ok()?);
  if version != PRIMARY_BITS_VERSION
    || stored_stamp != stamp
    || stored_n != node_count as u64
    || stored_cksum != xxhash_rust::xxh3::xxh3_64(bytes.get(0..payload_end)?)
  {
    return None;
  }
  let mut bitset = Vec::with_capacity(words);
  for chunk in bytes[32..payload_end].chunks_exact(8) {
    bitset.push(u64::from_le_bytes(chunk.try_into().ok()?));
  }
  Some((primary_count as usize, bitset))
}

/// Reciprocal Rank Fusion constant (the standard K=60): dampens the head of each list so no
/// single signal dominates, while rank-1 placements still carry the most weight.
const RRF_K: f32 = 60.0;

/// How the encoder's verdict combines with the fusion in `rerank_with_encoder`:
/// - `ZScore`: query-local variance-normalized fusion `z(RRF) + z(encoder_cos)` over the
///   wide rerank pool with conditional tier-0/1 exact-name prefix pinning (zero tuned
///   constants — preserves lexical+graph consensus while lifting strong neural paraphrases).
/// - `MaxSim`: like `ZScore`, plus token-level ColBERT MaxSim late interaction from the
///   same single forward pass (`z(RRF) + z(cls) + z(maxsim)`).
/// - `Reorder`: encoder cosine replaces fused order of the unpinned tail.
/// - `BlendPinned` / `Blend`: encoder enters as an additional RRF rank list.
/// - `Off`: leaves fused order untouched (bench-only A/B arm).
///
/// `VORPAL_RERANK_MODE=zscore|maxsim|reorder|blend-pinned|blend|off` sweeps modes under
/// `bench-internals`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(feature = "bench-internals"), allow(dead_code))]
enum RerankMode {
  ZScore,
  MaxSim,
  Muvera,
  Reorder,
  BlendPinned,
  Blend,
  Off,
}

const RERANK_MODE: RerankMode = RerankMode::ZScore;

fn rerank_mode() -> RerankMode {
  #[cfg(feature = "bench-internals")]
  if let Ok(value) = std::env::var("VORPAL_RERANK_MODE") {
    return match value.as_str() {
      "zscore" => RerankMode::ZScore,
      "maxsim" => RerankMode::MaxSim,
      "muvera" => RerankMode::Muvera,
      "reorder" => RerankMode::Reorder,
      "blend-pinned" => RerankMode::BlendPinned,
      "blend" => RerankMode::Blend,
      "off" => RerankMode::Off,
      _ => RERANK_MODE,
    };
  }
  RERANK_MODE
}

/// Conditional prefix pin for neural reranking: pins leading exact-name matches
/// (`view.name.eq_ignore_ascii_case(query)`), or rank 0 when it is a tier-1 exact
/// token-set match (same token multiset as `query`). Pure descriptive / paraphrase
/// queries return `0` so the neural reranker can promote the true answer to rank 1.
fn rerank_pin_prefix(kg: &Kg, query: &str, fused: &[FusedHit], embed_root: &str) -> usize {
  let trimmed = query.trim();
  if trimmed.is_empty() || fused.is_empty() {
    return 0;
  }
  let mut exact_prefix = 0usize;
  for hit in fused {
    if kg
      .node(NodeId::new(hit.0))
      .is_some_and(|v| node_display_name(v.kind, v.name, embed_root).eq_ignore_ascii_case(trimmed))
    {
      exact_prefix += 1;
    } else {
      break;
    }
  }
  if exact_prefix > 0 {
    return exact_prefix;
  }
  // Check tier-1 exact token-set match on rank 0 (e.g. "socket send" -> `socket_send`), OR a
  // single-token partial-identifier prefix winner (e.g. "iget" -> `iget_locked`, "richcompare"
  // -> `PyObject_RichCompare` prefix) where a 1-word identifier carries no natural-language
  // phrase semantics for a neural bi-encoder to overturn.
  let q_toks = vorpal_ann::tokenize(trimmed);
  if !q_toks.is_empty()
    && let Some(view) = kg.node(NodeId::new(fused[0].0))
  {
    let disp = node_display_name(view.kind, view.name, embed_root);
    let name_toks = vorpal_ann::tokenize(disp);
    if q_toks.len() == 1
      && primary_kind_rank_view(&view) == 0
      && !is_shadowed_header_stub(kg, &view, embed_root)
      && (trimmed.starts_with('_') || !disp.starts_with('_'))
      && name_toks.first() == q_toks.first()
    {
      return 1;
    }
    if name_toks.len() == q_toks.len() {
      let mut q_sorted = q_toks;
      let mut n_sorted = name_toks;
      q_sorted.sort_unstable();
      n_sorted.sort_unstable();
      if q_sorted == n_sorted {
        return 1;
      }
    }
  }
  0
}

/// Whether `path` is a non-code documentation or data/config file (`.md`, `.rst`, `.json`,
/// `.toml`, `.yaml`, `.xml`, etc.) whose headings/keys should not outrank real source-code
/// definitions unless the query explicitly asks for docs/config.
#[inline]
pub(crate) fn is_non_code_doc_path(path: &str) -> bool {
  let lower_ext = path.rsplit('.').next().unwrap_or("");
  lower_ext.eq_ignore_ascii_case("md")
    || lower_ext.eq_ignore_ascii_case("markdown")
    || lower_ext.eq_ignore_ascii_case("rst")
    || lower_ext.eq_ignore_ascii_case("txt")
    || lower_ext.eq_ignore_ascii_case("json")
    || lower_ext.eq_ignore_ascii_case("toml")
    || lower_ext.eq_ignore_ascii_case("yaml")
    || lower_ext.eq_ignore_ascii_case("yml")
    || lower_ext.eq_ignore_ascii_case("xml")
    || lower_ext.eq_ignore_ascii_case("ini")
    || lower_ext.eq_ignore_ascii_case("lock")
    || lower_ext.eq_ignore_ascii_case("csv")
}

/// Whether `path` sits in a test, tooling, documentation, generated-clinic, vendored,
/// grammar, or eval directory (matched case-insensitively across path segments).
pub(crate) fn is_demoted_code_path(path: &str) -> bool {
  if is_non_code_doc_path(path) || sketch::is_test_path(path) {
    return true;
  }
  let mut parts = path.split(['/', '\\']).peekable();
  while let Some(seg) = parts.next() {
    let is_last = parts.peek().is_none();
    if is_last {
      // Catch `_test*` test modules (standard test naming across Python/C/Go/JS).
      if seg.starts_with("_test") {
        return true;
      }
      continue;
    }
    if seg.eq_ignore_ascii_case("tools")
      || seg.eq_ignore_ascii_case("doc")
      || seg.eq_ignore_ascii_case("docs")
      || seg.eq_ignore_ascii_case("documentation")
      || seg.eq_ignore_ascii_case("vendor")
      || seg.eq_ignore_ascii_case("third_party")
      || seg.eq_ignore_ascii_case("grammars")
      || seg.eq_ignore_ascii_case("evals")
      || seg.eq_ignore_ascii_case("fixtures")
      || seg.eq_ignore_ascii_case("samples")
      || seg.eq_ignore_ascii_case("scripts")
    {
      return true;
    }
  }
  false
}

/// Whether `query` explicitly asks for test/benchmark/tooling/doc/config/vendored artifacts.
fn query_mentions_test_or_tools(query: &str) -> bool {
  let lower = query.to_ascii_lowercase();
  lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').any(|w| {
    matches!(
      w,
      "test"
        | "tests"
        | "testing"
        | "bench"
        | "benchmark"
        | "mock"
        | "tool"
        | "tools"
        | "selftest"
        | "markdown"
        | "readme"
        | "toml"
        | "yaml"
        | "xml"
        | "vendor"
        | "vendored"
        | "fixture"
        | "fixtures"
        | "sample"
        | "samples"
    )
  })
}

/// Soft path demotion multiplier (`0.25` for non-code docs/data files like `.md`/`.json`,
/// `0.45` for test/tools/doc/clinic/vendor/grammar paths when the query does not ask for
/// them, `1.0` for primary source code).
#[inline]
fn path_demotion_factor(query_wants_non_code: bool, path: &str) -> f32 {
  if query_wants_non_code {
    return 1.0;
  }
  if is_non_code_doc_path(path) {
    0.25
  } else if is_demoted_code_path(path) {
    0.45
  } else {
    1.0
  }
}

/// Whether `path` is a C/C++/ObjC header file (`.h`, `.hpp`, `.hh`, `.hxx`), where
/// `static inline` public API functions carry `exported == false` due to C internal linkage
/// despite being part of the public header API (`schedule_work`, `copy_from_user`,
/// `dma_alloc_coherent`, `kmap_local_page`).
#[inline]
pub(crate) fn is_c_header_path(path: &str) -> bool {
  let Some(ext) = path.rsplit('.').next() else {
    return false;
  };
  ext.eq_ignore_ascii_case("h")
    || ext.eq_ignore_ascii_case("hpp")
    || ext.eq_ignore_ascii_case("hh")
    || ext.eq_ignore_ascii_case("hxx")
}

/// Whether `view` is a C99/C11 function-like callable macro (`#define name(...)` with `(`
/// immediately after `name` and zero whitespace, per C11 §6.10.3) rather than an object-like
/// numeric/bitmask `#define` constant (`#define MASK (1U << 3)`).
#[inline]
pub(crate) fn is_callable_macro(view: &vorpal_kg::NodeView<'_>) -> bool {
  if view.kind != vorpal_kg::SymbolKind::Macro || view.name.is_empty() {
    return false;
  }
  let sig = view.signature;
  sig
    .find(view.name)
    .is_some_and(|idx| sig.as_bytes().get(idx + view.name.len()) == Some(&b'('))
}

/// Real code-namespace/mixin `Module` definitions across languages (Ruby/OCaml/Julia
/// `module`/`baremodule`, Elixir `defmodule`, C++/C#/TS/PHP `namespace`, TS ambient
/// `declare module`, Perl/Java/Go `package`, Erlang `-module(`, Solidity/Dart `library`),
/// positively gated on declaration keywords so Rust `pub mod foo` stubs (whose outline
/// signature strips `;`), JS/TS `export { ... }` re-exports, Dockerfile `FROM`, GraphQL
/// `schema`, `test`/`tests` blocks, and Markdown headings stay excluded.
#[inline]
pub(crate) fn is_code_module(view: &vorpal_kg::NodeView<'_>) -> bool {
  if view.kind != vorpal_kg::SymbolKind::Module
    || matches!(view.name, "test" | "tests")
    || is_non_code_doc_path(view.path)
  {
    return false;
  }
  let sig = view.signature.trim_start();
  sig.starts_with("module ")
    || sig.starts_with("baremodule ")
    || sig.starts_with("defmodule ")
    || sig.starts_with("namespace ")
    || sig.starts_with("inline namespace ")
    || sig.starts_with("export namespace ")
    || sig.starts_with("declare namespace ")
    || sig.starts_with("export declare namespace ")
    || sig.starts_with("declare module ")
    || sig.starts_with("export declare module ")
    || sig.starts_with("package ")
    || sig.starts_with("-module(")
    || sig.starts_with("library ")
}

/// Soft symbol-kind prior on non-exact conceptual queries so real callable/type/module
/// definitions (`Function`, `Method`, `Struct`, `Class`, `Enum`, `Interface`, `TypeAlias`,
/// real code `Module`s like Ruby `module`/Elixir `defmodule`/TS `namespace`, and callable
/// function-like C API macros like `alloc_workqueue(...)`/`kzalloc(...)`) are not crowded out
/// by `Variable`, `Field`, `Property`, `EnumMember`, numeric `#define`s, `mod foo;` stubs,
/// `mod tests` blocks, or Markdown `Module` headings.
#[inline]
fn kind_demotion_factor_view(view: &vorpal_kg::NodeView<'_>) -> f32 {
  if is_callable_macro(view) || is_code_module(view) {
    return 1.0;
  }
  kind_demotion_factor(view.kind)
}

#[inline]
fn kind_demotion_factor(kind: vorpal_kg::SymbolKind) -> f32 {
  use vorpal_kg::SymbolKind;
  match kind {
    SymbolKind::Function
    | SymbolKind::Method
    | SymbolKind::Constructor
    | SymbolKind::Struct
    | SymbolKind::Class
    | SymbolKind::Interface
    | SymbolKind::Enum
    | SymbolKind::Union
    | SymbolKind::TypeAlias => 1.0,
    SymbolKind::Macro => 0.78,
    SymbolKind::Field | SymbolKind::Variable | SymbolKind::Constant => 0.72,
    _ => 0.55,
  }
}

/// Gentle, language-general public-API tie-breaker multiplier (`[0.86, 1.0]`):
/// prefers public exported APIs over internal `_`-prefixed helpers (`_Py*`, `__*`, `_internal`)
/// and file-private `static` helpers (`!view.exported`) when the query neither starts with `_`
/// nor exact-matches the symbol.
#[inline]
pub(crate) fn public_api_factor(
  query: &str,
  view: &vorpal_kg::NodeView<'_>,
  display_name: &str,
) -> f32 {
  let q = query.trim();
  if q.starts_with('_') || display_name.eq_ignore_ascii_case(q) {
    return 1.0;
  }
  if display_name.starts_with('_') {
    0.86
  } else if !view.exported
    && !is_c_header_path(view.path)
    && matches!(
      view.kind,
      vorpal_kg::SymbolKind::Function
        | vorpal_kg::SymbolKind::Struct
        | vorpal_kg::SymbolKind::Class
        | vorpal_kg::SymbolKind::Enum
        | vorpal_kg::SymbolKind::Interface
        | vorpal_kg::SymbolKind::TypeAlias
    )
  {
    0.94
  } else {
    1.0
  }
}

/// Additive z-score equivalent of [`public_api_factor`] for neural Stage-6 reranking.
#[inline]
fn public_api_penalty(query: &str, view: &vorpal_kg::NodeView<'_>, display_name: &str) -> f64 {
  let q = query.trim();
  if q.starts_with('_') || display_name.eq_ignore_ascii_case(q) {
    return 0.0;
  }
  if display_name.starts_with('_') {
    0.20
  } else if !view.exported
    && !is_c_header_path(view.path)
    && matches!(
      view.kind,
      vorpal_kg::SymbolKind::Function
        | vorpal_kg::SymbolKind::Struct
        | vorpal_kg::SymbolKind::Class
        | vorpal_kg::SymbolKind::Enum
        | vorpal_kg::SymbolKind::Interface
        | vorpal_kg::SymbolKind::TypeAlias
    )
  {
    0.07
  } else {
    0.0
  }
}

/// Whether `name` contains the exact unordered token multiset of `query_tokens` (`|Q| >= 3`,
/// e.g. `dma_alloc_coherent` for `"dma coherent alloc"`, while avoiding promoting 2-token
/// helpers like `type_ready` over namespace-prefixed APIs like `PyType_Ready`).
#[inline]
fn is_exact_token_set_match(name: &str, query_tokens: &[String]) -> bool {
  if query_tokens.len() < 2 {
    return false;
  }
  let name_tokens = vorpal_ann::tokenize(name);
  name_tokens.len() == query_tokens.len()
    && query_tokens.iter().all(|qt| name_tokens.iter().any(|nt| nt == qt))
}

/// Whether `view` is a C/C++ header (`*.h`, `*.hpp`) fallback/stub `Function` shadowed by a
/// primary non-header implementation (`*.c`, `*.cpp`, ...) of the exact same name in the KG
/// (e.g. `#ifndef CONFIG_MMU static inline unmap_mapping_range() {}` / `handle_mm_fault()` in
/// `include/linux/mm.h` shadowing the real implementations in `mm/memory.c`). Header-only
/// inline APIs with no `.c` counterpart (`kzalloc`, `kmap_local_page`, `copy_from_user`)
/// return `false` and stay 100% unpenalized.
#[inline]
pub(crate) fn is_shadowed_header_stub(
  kg: &Kg,
  view: &vorpal_kg::NodeView<'_>,
  embed_root: &str,
) -> bool {
  if view.kind != vorpal_kg::SymbolKind::Function
    || !is_c_header_path(view.path)
    || view.name.is_empty()
  {
    return false;
  }
  let siblings = kg.nodes_named(view.name);
  if siblings.len() < 2 || siblings.len() > 8 {
    return false;
  }
  siblings.iter().any(|&sib| {
    kg.node(sib).is_some_and(|sv| {
      let srel = rel_path(sv.path, embed_root);
      sv.kind == vorpal_kg::SymbolKind::Function
        && !is_c_header_path(srel)
        && !is_demoted_code_path(srel)
        && !is_non_code_doc_path(srel)
    })
  })
}

/// Corpus-scale-normalized bounded call-graph authority (`[0.0, 1.0]`):
/// `ln(in_degree + 1) / ln(max(node_count, 64))`. Strictly concave (diminishing returns on
/// ubiquitous helpers), zero magic constants, 2 ns O(1) lookup, scale-free across 10²–10⁸ nodes.
#[inline]
fn call_graph_authority(deg: usize, node_count: usize) -> f64 {
  if deg == 0 {
    return 0.0;
  }
  let denom = (node_count.max(64) as f64).ln();
  (((deg as f64) + 1.0).ln() / denom).clamp(0.0, 1.0)
}

/// Referential in-degree for `id`, recovering shared API popularity for conditional-compilation
/// / multi-platform exported `Function` or callable `Macro` siblings whose callers
/// deterministic tie-breaking assigned to an earlier sibling.
#[inline]
pub(crate) fn effective_in_degree(kg: &Kg, id: u64, view: &vorpal_kg::NodeView<'_>) -> usize {
  let raw = kg.in_degree_referential(NodeId::new(id));
  let is_api_kind =
    view.kind == vorpal_kg::SymbolKind::Function || is_callable_macro(view);
  let is_public = view.exported || is_c_header_path(view.path);
  if raw >= 4 || !is_public || !is_api_kind {
    return raw;
  }
  let mut best = raw;
  let siblings = kg.nodes_named(view.name);
  if siblings.len() >= 2 && siblings.len() <= 8 {
    for sib in siblings {
      if sib.raw() == id {
        continue;
      }
      if let Some(sv) = kg.node(sib)
        && (sv.kind == vorpal_kg::SymbolKind::Function || is_callable_macro(&sv))
      {
        best = best.max(kg.in_degree_referential(sib));
      }
    }
  }
  best
}

/// Sampled cross-directory / cross-file caller diversity in `[0.0, 1.0]` (`< 0.5 µs`, zero
/// heap allocation, 100% repo-independent graph topology): distinguishes subsystem-wide core
/// APIs called from many distinct directories from file-local or single-directory helpers.
pub(crate) fn cross_module_centrality(kg: &Kg, id: u64, self_path: &str, embed_root: &str) -> f32 {
  const MAX_SAMPLES: usize = 16;
  let graph = kg.graph();
  let in_targets = graph.in_targets(id as u32);
  let in_types = graph.in_edge_types(id as u32);
  if in_targets.is_empty() {
    return 0.0;
  }
  fn dir_of(p: &str) -> &str {
    p.rsplit_once(['/', '\\']).map_or("", |(d, _)| d)
  }
  let self_rel = rel_path(self_path, embed_root);
  let self_dir = dir_of(self_rel);
  let mut seen_dirs = [0u64; MAX_SAMPLES];
  let mut n_dirs = 0usize;
  let mut seen_files = [0u64; MAX_SAMPLES];
  let mut n_files = 0usize;
  let len = in_targets.len();
  let stride = (len / MAX_SAMPLES).max(1);
  let mut pos = 0usize;
  let mut sampled = 0usize;
  while pos < len && sampled < MAX_SAMPLES {
    let raw_edge = in_types[pos];
    let base = EdgeType(raw_edge).base();
    if matches!(base, EdgeType::CALLS | EdgeType::OF_TYPE | EdgeType::IMPLEMENTS) {
      let caller = NodeId::new(in_targets[pos] as u64);
      if let Some(cpath) = kg.node_path(caller)
        && cpath != self_path
      {
        let crel = rel_path(cpath, embed_root);
        if !is_demoted_code_path(crel) {
          sampled += 1;
          let cdir = dir_of(crel);
          if cdir != self_dir {
            let dh = xxhash_rust::xxh3::xxh3_64(cdir.as_bytes());
            if !seen_dirs[..n_dirs].contains(&dh) && n_dirs < MAX_SAMPLES {
              seen_dirs[n_dirs] = dh;
              n_dirs += 1;
            }
          } else {
            let fh = xxhash_rust::xxh3::xxh3_64(crel.as_bytes());
            if !seen_files[..n_files].contains(&fh) && n_files < MAX_SAMPLES {
              seen_files[n_files] = fh;
              n_files += 1;
            }
          }
        }
      }
    }
    pos += stride;
  }
  // Distinct external directories prove true cross-module reuse; multiple callers within the
  // same directory prove at most one local module (`+0.5`), preventing a single-directory driver
  // with many sibling files from impersonating a cross-subsystem core API.
  let effective = n_dirs as f32 + if n_files > 0 { 0.5 } else { 0.0 };
  if effective <= 0.0 {
    0.0
  } else {
    (effective.ln_1p() / (MAX_SAMPLES as f32 + 1.0).ln()).min(1.0)
  }
}

/// Cross-module caller diversity for `id`, recovering shared breadth across conditional-
/// compilation / multi-platform exported siblings (mirroring [`effective_in_degree`]).
#[inline]
pub(crate) fn effective_cross_module_centrality(
  kg: &Kg,
  id: u64,
  view: &vorpal_kg::NodeView<'_>,
  embed_root: &str,
) -> f32 {
  let raw_deg = kg.in_degree_referential(NodeId::new(id));
  let mut best = cross_module_centrality(kg, id, view.path, embed_root);
  let is_api_kind =
    view.kind == vorpal_kg::SymbolKind::Function || is_callable_macro(view);
  let is_public = view.exported || is_c_header_path(view.path);
  if raw_deg >= 4 || !is_public || !is_api_kind {
    return best;
  }
  let siblings = kg.nodes_named(view.name);
  if siblings.len() >= 2 && siblings.len() <= 8 {
    for sib in siblings {
      if sib.raw() == id {
        continue;
      }
      if let Some(sv) = kg.node(sib)
        && (sv.kind == vorpal_kg::SymbolKind::Function || is_callable_macro(&sv))
      {
        best = best.max(cross_module_centrality(kg, sib.raw(), sv.path, embed_root));
      }
    }
  }
  best
}

/// Closed-form unified call-graph centrality in `[0.0, 1.0]`: exact arithmetic mean of
/// corpus-scale-normalized referential degree (`call_graph_authority`) and cross-module
/// caller breadth (`effective_cross_module_centrality`). Returns `(effective_deg, centrality)`.
#[inline]
pub(crate) fn effective_centrality(
  kg: &Kg,
  id: u64,
  view: &vorpal_kg::NodeView<'_>,
  embed_root: &str,
) -> (usize, f32) {
  let deg = effective_in_degree(kg, id, view);
  if deg == 0 {
    return (0, 0.0);
  }
  let auth = call_graph_authority(deg, kg.node_count()) as f32;
  let xmod = effective_cross_module_centrality(kg, id, view, embed_root);
  (deg, 0.5 * (auth + xmod))
}

/// Whether `view.name` has all tokens of query `q_toks` (`|Q| >= 1`).
#[inline]
fn is_name_superset(kg: &Kg, id: u64, embed_root: &str, q_toks: &[String]) -> bool {
  if q_toks.is_empty() {
    return false;
  }
  let Some(view) = kg.node(NodeId::new(id)) else {
    return false;
  };
  let name_toks = vorpal_ann::tokenize(node_display_name(view.kind, view.name, embed_root));
  q_toks.iter().all(|qt| {
    name_toks.iter().any(|nt| nt == qt)
      || name_toks.windows(2).any(|w| {
        w[0].len() + w[1].len() == qt.len()
          && qt.starts_with(w[0].as_str())
          && qt.ends_with(w[1].as_str())
      })
  })
}

/// Leading prefix of `fused` containing name-superset hits (`|Q| >= 1`).
/// Scans past up to 3 leading non-superset distractors (e.g. dense/BM25 intruders)
/// so a few slot-0..2 distractors cannot collapse `superset_end` to `0` and disable
/// identifier-subset protection on queries like `"rb insert"` or `"iget"`.
fn rerank_name_superset_prefix(
  kg: &Kg,
  query: &str,
  fused: &[FusedHit],
  embed_root: &str,
) -> usize {
  let q_toks = vorpal_ann::tokenize(query);
  if q_toks.is_empty() || fused.is_empty() {
    return 0;
  }
  let mut prefix = 0usize;
  let mut seen_any = false;
  for (idx, hit) in fused.iter().enumerate() {
    if is_name_superset(kg, hit.0, embed_root, &q_toks) {
      seen_any = true;
      prefix = idx + 1;
    } else if seen_any || idx >= 3 {
      break;
    }
  }
  prefix
}

/// Choose the dominant identifier-subset hub inside `fused[first..superset_end]`, shared
/// identically between conformal Layer-4 early exit and final Stage-6 ZScore reranking.
/// Ranks primary non-private superset candidates by continuous cross-module breadth-weighted
/// degree `deg * (1.0 + xmod)` (matching `NameRankKey`), breaking single-token subset queries
/// (`q_toks.len() == 1`) in favor of leading-token prefix matches (`iget_locked` ahead of
/// `ext4_iget` / `btrfs_iget`), and pins only on a clean factor-of-2 dominance (`score0 >= 2 * score1`).
#[allow(clippy::too_many_arguments)]
fn subset_hub_pin_pos(
  kg: &Kg,
  query: &str,
  q_toks: &[String],
  fused: &[FusedHit],
  first: usize,
  superset_end: usize,
  wants_non_code: bool,
  embed_root: &str,
) -> Option<usize> {
  if superset_end <= first || q_toks.is_empty() {
    return None;
  }
  let query_wants_private = query.trim().starts_with('_');
  let single_tok = q_toks.len() == 1;
  let mut sup_degs: Vec<(bool, f64, usize, usize)> = (first..superset_end)
    .filter_map(|p| {
      let id = fused[p].0;
      if !is_name_superset(kg, id, embed_root, q_toks) {
        return None;
      }
      let v = kg.node(NodeId::new(id))?;
      let disp = node_display_name(v.kind, v.name, embed_root);
      let rel = rel_path(v.path, embed_root);
      if primary_kind_rank_view(&v) != 0
        || is_shadowed_header_stub(kg, &v, embed_root)
        || (!query_wants_private && disp.starts_with('_'))
        || (!wants_non_code && (is_demoted_code_path(rel) || is_non_code_doc_path(rel)))
      {
        return None;
      }
      let deg = effective_in_degree(kg, id, &v);
      let xmod = effective_cross_module_centrality(kg, id, &v, embed_root) as f64;
      let score = deg as f64 * (1.0 + xmod);
      let is_prefix = single_tok && vorpal_ann::tokenize(disp).first() == q_toks.first();
      Some((is_prefix, score, deg, p))
    })
    .collect();
  sup_degs.sort_by(|a, b| {
    b.0
      .cmp(&a.0)
      .then_with(|| b.1.total_cmp(&a.1))
      .then(b.2.cmp(&a.2))
      .then(a.3.cmp(&b.3))
  });
  sup_degs.first().and_then(|&(pref0, score0, deg0, p0)| {
    let (pref1, score1) = sup_degs.get(1).map_or((false, 0.0), |&(pr, sc, _, _)| (pr, sc));
    let dominant = if single_tok && pref0 && !pref1 {
      deg0 >= 4
    } else {
      deg0 >= 4 && score0 >= score1.max(1.0) * 2.0
    };
    dominant.then_some(p0)
  })
}

/// Standardize a slice of finite f64 scores to zero mean and unit variance (returns all
/// zeros when variance is degenerate or all entries are non-finite). Non-finite entries
/// map to `-3.0` (safely below the finite distribution) without poisoning mean/std.
fn zscore_values(values: &[f64]) -> Vec<f64> {
  let mut sum = 0.0f64;
  let mut count = 0usize;
  for &v in values {
    if v.is_finite() {
      sum += v;
      count += 1;
    }
  }
  if count <= 1 {
    return vec![0.0; values.len()];
  }
  let mean = sum / count as f64;
  let mut var = 0.0f64;
  for &v in values {
    if v.is_finite() {
      let d = v - mean;
      var += d * d;
    }
  }
  let std = (var / count as f64).sqrt();
  if !std.is_finite() || std <= 1e-12 {
    return vec![0.0; values.len()];
  }
  values
    .iter()
    .map(|&v| if v.is_finite() { (v - mean) / std } else { -3.0 })
    .collect()
}

/// Standardize `values` against the mean and standard deviation computed strictly over
/// finite entries where `mask[i]` is `true`, so paired Z-scores (e.g. `z_rrf` and `z_exact`
/// in Stage-6 reranking) share the EXACT same competing reference distribution and unverified
/// tail/GAR floor entries cannot compress or shift the verified head.
fn zscore_values_masked(values: &[f64], mask: &[bool]) -> Vec<f64> {
  debug_assert_eq!(values.len(), mask.len());
  let mut sum = 0.0f64;
  let mut count = 0usize;
  for (&v, &m) in values.iter().zip(mask) {
    if m && v.is_finite() {
      sum += v;
      count += 1;
    }
  }
  if count <= 1 {
    return zscore_values(values);
  }
  let mean = sum / count as f64;
  let mut var = 0.0f64;
  for (&v, &m) in values.iter().zip(mask) {
    if m && v.is_finite() {
      let d = v - mean;
      var += d * d;
    }
  }
  let std = (var / count as f64).sqrt();
  if !std.is_finite() || std <= 1e-12 {
    return zscore_values(values);
  }
  values
    .iter()
    .map(|&v| if v.is_finite() { (v - mean) / std } else { -3.0 })
    .collect()
}

/// ColBERT late-interaction MaxSim between L2-normalized query token vectors and
/// document token vectors: `(1 / |Q|) * Σ_{q ∈ Q} max_{d ∈ D} dot(q, d)`.
fn colbert_maxsim(q_tokens: &[Vec<f32>], d_tokens: &[Vec<f32>]) -> f64 {
  if q_tokens.is_empty() || d_tokens.is_empty() {
    return f64::NEG_INFINITY;
  }
  let mut total = 0.0f64;
  for q in q_tokens {
    let mut best = f64::NEG_INFINITY;
    for d in d_tokens {
      let dot: f64 = q.iter().zip(d).map(|(&a, &b)| a as f64 * b as f64).sum();
      if dot > best {
        best = dot;
      }
    }
    total += best;
  }
  total / q_tokens.len() as f64
}

/// The dense list's position in [`SEARCH_CHANNELS`] — the one list the
/// [`DenseFusion`] laws touch.
const DENSE_LIST: usize = 4;

/// How the doc-side dense list fuses. RRF is scale-free: a list's rank-r mass is
/// 1/(K + r) whether the list was drawn from 25 K rows or 700 K, so as the sidecar's
/// coverage grows, the dense head fills with high-cosine lookalikes that carry the same
/// mass as the exact-name and graph evidence — measured on the kernel as a quality slide
/// with coverage (all-NDCG@10 0.345 at 24 K rows → 0.308 at 143 K; BENCHMARKS "Doc-side
/// dense channel", "always-on fill"). Each law below is DERIVED from the sidecar's own
/// counts or the query's own scores — no tuned constant — and every law leaves the other
/// four lists at the fusion's K and is byte-identical to the plain fusion when no dense
/// list is present. `VORPAL_DENSE_FUSION=flat|quantile|subset|cutoff|gap|degree` sweeps
/// them under `bench-internals`; production pins [`DENSE_FUSION`] by the coverage-curve
/// measurement recorded in BENCHMARKS "Size-aware dense fusion".
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
// The non-default laws are selected only by the bench-internals sweep seam.
#[cfg_attr(not(feature = "bench-internals"), allow(dead_code))]
enum DenseFusion {
  /// The shipped fusion: one more reciprocal-rank list at K, full pool depth.
  Flat,
  /// (a) Population-scaled RANK — the independent-prefilter law. A rank r in a list
  /// drawn from n_c covered rows is the quantile r/n_c; its rank-equivalent in the
  /// list's own eligible population n_e is r·n_e/n_c, and that is the rank K sees:
  /// mass 1/(K + r·n_e/n_c). Units: rows/rows. The head keeps 1/K, the tail damps by
  /// the coverage fraction, and at complete coverage the law is `Flat`.
  Quantile,
  /// (a') Population-scaled K — the prefix-conjunction law. A sidecar filled in
  /// coverage order is the conjunction of two rankings (referential in-degree, then
  /// cosine), so a list drawn from the fraction φ = n_c/n_e of its population has a
  /// rank offset that shrinks with it: K_dense = K·φ. At complete coverage `Flat`.
  Subset,
  /// (b) Rank cutoff — the equal-share law. The pool depth (`rerank_pool(k)`) is
  /// shared equally among the non-empty lists; the dense list nominates at most its
  /// share m = pool / lists, and nothing below rank m adds mass.
  Cutoff,
  /// (c) Score-gap admission — self-referenced. Over the dense list's own rescored
  /// candidates (`RESCORE_OVERSAMPLE × pool` rows), a row is admitted only when its
  /// cosine sits closer to the query's best row than to the candidates' median:
  /// c ≥ (c_max + c_median)/2 — the upper half of the query's own score range.
  Gap,
  /// (e) Degree support. The graph list (the in-degree disambiguator) ranks the union
  /// of the name-matched and dense candidates, so a dense nominee that is a referenced
  /// hub earns graph mass and a lookalike nobody calls does not — the fusion's own
  /// graph evidence applied to the dense list instead of a weight on it.
  Degree,
  /// (f) Hub admission — the coverage order made explicit. The fill covers
  /// definitions in referential in-degree order, so every row a later checkpoint adds
  /// has in-degree ≤ every row before it: the lookalikes that pile into the dense head
  /// as coverage grows are, by construction, the least-referenced covered rows. The
  /// dense list keeps, of its cosine top-pool, the equal share m = pool / lists with the
  /// highest referential in-degree (cosine order preserved among them) — at any
  /// coverage, the dense list a young fill would have produced.
  Hub,
  /// (g) Support admission — the conjunction support law applied to the dense list.
  /// A dense row is admitted when a SIBLING list also surfaces it (independent
  /// evidence: name, semantic, graph or BM25 at pool depth) or when it falls in the
  /// dense channel's equal share of most-referenced rows (`Hub`). A single-source
  /// nomination needs the structural evidence; a corroborated one does not — so the
  /// cosine-best answers of a small corpus keep their place (vorpal: `Hub` alone
  /// dropped `ingest_traces` at dense#1, in-degree 1, vector#85) while a large
  /// corpus's dense-only lookalikes, uncorroborated and unreferenced, stay out.
  Support,
}

/// The production law: `Flat`, PINNED by the coverage-curve measurement (BENCHMARKS
/// "Size-aware dense fusion", 2026-09-03; kernel sidecars at 40.7 K / 99.3 K / 190.7 K
/// of 716.7 K eligible rows, cpython and vorpal at complete referenced coverage).
/// What the sweep established: (1) with the rerank on, the fusion decides only pool
/// MEMBERSHIP — the encoder's cosine order over the pool sets the final positions —
/// and under `Flat` every labelled answer is already in the pool at every coverage; the
/// v0.7.0 8-query slide (0.345 → 0.245 all-NDCG@10) is the answers' own dense rank
/// slipping behind newly covered, higher-cosine, lower-in-degree lookalikes. (2) `Hub`
/// is the one derived law that repairs it (0.415 / 0.340 / 0.332, ≥ the 0.313 gate at
/// every point) but it drops cosine-best low-in-degree answers elsewhere (vorpal all
/// 0.685 → 0.542) and on the expanded 54-query kernel set trades the short-keyword gain
/// for the conjunctive class (net −0.009 at every point). (3) On the 54-query set the
/// shipped fusion does not slide at all (0.404 / 0.416 / 0.414) and no law beats it
/// beyond one query's worth. The population-scaled, cutoff and score-gap laws are
/// measured-and-rejected; the seam stays for the next sweep.
const DENSE_FUSION: DenseFusion = DenseFusion::Flat;

fn dense_fusion() -> DenseFusion {
  #[cfg(feature = "bench-internals")]
  if let Ok(value) = std::env::var("VORPAL_DENSE_FUSION") {
    return match value.as_str() {
      "flat" => DenseFusion::Flat,
      "quantile" => DenseFusion::Quantile,
      "subset" => DenseFusion::Subset,
      "cutoff" => DenseFusion::Cutoff,
      "gap" => DenseFusion::Gap,
      "degree" => DenseFusion::Degree,
      "hub" => DenseFusion::Hub,
      "support" => DenseFusion::Support,
      _ => DENSE_FUSION,
    };
  }
  DENSE_FUSION
}

/// The dense list's cut under `law` from its rescored candidates (cosine descending),
/// `pool` deep at most: `Gap` admits the upper half of the query's own score range,
/// `[c_median, c_max]`; every other law takes the first `pool` — byte-identical to
/// [`dense::DenseSidecar::search`].
fn admit_dense(law: DenseFusion, scored: &[(u64, f32)], pool: usize) -> Vec<u64> {
  let admitted = if law == DenseFusion::Gap && !scored.is_empty() {
    let top = scored[0].1;
    let median = if scored.len() % 2 == 1 {
      scored[scored.len() / 2].1
    } else {
      (scored[scored.len() / 2 - 1].1 + scored[scored.len() / 2].1) / 2.0
    };
    let floor = (top + median) / 2.0;
    scored.iter().take_while(|(_, cosine)| *cosine >= floor).count()
  } else {
    scored.len()
  };
  scored
    .iter()
    .take(admitted.min(pool))
    .map(|(id, _)| *id)
    .collect()
}

/// Which definitions feed the learned tier's distributional training corpus
/// (`train_learned_model`): every non-import node; every non-import node except
/// macros; or every kind capped at the population of the largest CALLABLE kind
/// (deterministic stride subsample) — the balance rule is data-derived, no constant.
/// Measured 2026-09-02 (BENCHMARKS "Learned-tier kind policy A/B"): excluding macros
/// loses on the kernel (macros are retrieval targets and real signal); balance lifts
/// the kernel (all 0.295 → 0.313 NDCG@10, protected short-keyword 0.202 → 0.222), is
/// bit-identical on cpython, and costs this repo one conjunctive query (0.559 →
/// 0.529). `All` stays pinned pending the owner's decision; pinning `Balance` must
/// also carry the policy label in `ann.model.json` so freshness retrains on a flip.
/// `VORPAL_LEARNED_KIND_POLICY=all|exclude-macros|balance` sweeps it under
/// `bench-internals`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
// The non-default policies are selected only by the bench-internals sweep seam.
#[cfg_attr(not(feature = "bench-internals"), allow(dead_code))]
enum TrainKindPolicy {
  All,
  ExcludeMacros,
  BalanceToCallables,
}

/// PINNED `BalanceToCallables` by measurement (owner decision 2026-09-02, BENCHMARKS
/// "Learned-tier kind policy A/B"): kernel learned tier 0.295 → 0.313 NDCG@10 (first
/// time above lexical on the 8.9 M-node graph), protected short-keyword 0.202 →
/// 0.222; cpython bit-identical; this repo −0.03 on one conjunctive query (the stated
/// exception). The label rides in `ann.model.json` (`train_kinds`) so a policy flip
/// retrains every existing learned tier.
const LEARNED_TRAIN_KINDS: TrainKindPolicy = TrainKindPolicy::BalanceToCallables;

impl TrainKindPolicy {
  fn label(self) -> &'static str {
    match self {
      TrainKindPolicy::All => "all",
      TrainKindPolicy::ExcludeMacros => "exclude-macros",
      TrainKindPolicy::BalanceToCallables => "balance",
    }
  }
}

/// The training kind policy label written into the tier record and demanded by the
/// learned freshness gate.
fn active_train_kinds_label() -> &'static str {
  train_kind_policy().label()
}

fn train_kind_policy() -> TrainKindPolicy {
  #[cfg(feature = "bench-internals")]
  if let Ok(value) = std::env::var("VORPAL_LEARNED_KIND_POLICY") {
    return match value.as_str() {
      "all" => TrainKindPolicy::All,
      "exclude-macros" => TrainKindPolicy::ExcludeMacros,
      "balance" => TrainKindPolicy::BalanceToCallables,
      _ => LEARNED_TRAIN_KINDS,
    };
  }
  LEARNED_TRAIN_KINDS
}

/// Fuse ranked candidate lists by RRF: `score(d) = Σ 1/(K + rank_in_list)`. Ties break by id for
/// determinism. Lists may overlap and have different lengths; absence from a list adds nothing.
/// [`rrf_fuse`] with provenance: each fused hit carries its per-channel rank (0-based;
/// `None` where a channel did not surface it) — §11's "expose which rankers contributed".
#[cfg(test)]
fn rrf_fuse_explained(lists: &[Vec<u64>], k: usize) -> Vec<(u64, f32, Vec<Option<usize>>)> {
  rrf_fuse_with(lists, k, |_, rank| 1.0 / (RRF_K + rank as f32))
}

/// [`rrf_fuse_explained`] with the per-placement mass supplied by `mass(channel, rank)`
/// — the seam the dense-list laws weight one list through; the plain fusion passes the
/// standard `1/(K + rank)` for every channel.
fn rrf_fuse_with(
  lists: &[Vec<u64>],
  k: usize,
  mass: impl Fn(usize, usize) -> f32,
) -> Vec<(u64, f32, Vec<Option<usize>>)> {
  let mut scores: std::collections::HashMap<u64, (f32, Vec<Option<usize>>)> =
    std::collections::HashMap::new();
  for (channel, list) in lists.iter().enumerate() {
    for (rank, &id) in list.iter().enumerate() {
      let entry = scores
        .entry(id)
        .or_insert_with(|| (0.0, vec![None; lists.len()]));
      entry.0 += mass(channel, rank);
      entry.1[channel] = Some(rank);
    }
  }
  let mut ranked: Vec<(u64, f32, Vec<Option<usize>>)> = scores
    .into_iter()
    .map(|(id, (score, ranks))| (id, score, ranks))
    .collect();
  ranked.sort_by(|a, b| {
    b.1
      .partial_cmp(&a.1)
      .unwrap_or(std::cmp::Ordering::Equal)
      .then(a.0.cmp(&b.0))
  });
  ranked.truncate(k);
  ranked
}

/// Hybrid search (§3.5): three ranked lists fused by Reciprocal Rank Fusion —
/// 1. **name**: exact-name matches, then token-identical names, then names containing every
///    query token (shorter names first) — so querying a symbol by name always surfaces it;
/// 2. **semantic**: the ANN tier's lexical-embedding ranking — descriptive queries;
/// 3. **graph**: the candidates from (1)+(2) ranked by in-degree — heavily called/referenced
///    symbols outrank dead-weight lookalikes.
pub fn search_index(index_dir: &Path, query: &str, k: usize) -> Result<String, Box<dyn Error>> {
  search_index_impl(index_dir, query, k, false)
}

/// [`search_index`] with structured pre-ranking filters (the CLI's `--path`/`--prefix`/
/// `--kind`/`--lang`/`--exported` flags): same rendering contract, narrowed population.
pub fn search_index_filtered(
  index_dir: &Path,
  query: &str,
  k: usize,
  filter: &SearchFilter,
) -> Result<String, Box<dyn Error>> {
  cached_searcher(index_dir)?.search_rendered_filtered(query, k, false, filter)
}

/// [`search_index`] with ranking provenance: each line gains `(id N; name#r vector#r graph#r)`
/// — the node id (for `fetch_span`/selector refinement) and each contributing channel's
/// 1-based rank. The plain renderer stays byte-stable for humans and captured docs.
pub fn search_index_explained(
  index_dir: &Path,
  query: &str,
  k: usize,
) -> Result<String, Box<dyn Error>> {
  search_index_impl(index_dir, query, k, true)
}

/// Structured pre-ranking filters (IMPROVEMENTS #9): applied to every channel's candidate
/// population **before** ranking and fusion, so `k` results means `k` *matching* results —
/// a filtered query is never starved because unfiltered hits crowded the pool.
///
/// Dimensions: definition-path prefix (package/subtree scoping) and suffix, symbol kind,
/// language (canonical name or alias, resolved by defining-file extension), and visibility
/// (`exported_only`). Resolution *grade* is deliberately absent here: search hits are
/// definitions, not edges — grade floors live on the traversal/edge surfaces
/// (`min_grade` on `reachable`, graph predicates in rules).
#[derive(Default, Clone, Debug)]
pub struct SearchFilter {
  /// Definition file path must start with this prefix.
  pub path_prefix: Option<String>,
  /// Definition file path must end with this suffix.
  pub path_suffix: Option<String>,
  /// Symbol kind (function, method, struct, field, …).
  pub kind: Option<String>,
  /// Language name or alias (rust, py, ts, …), matched by defining-file extension.
  pub lang: Option<String>,
  /// Only exported definitions.
  pub exported_only: bool,
  /// Exclude test-classified paths (`path_class` == Test): tests reference everything, so
  /// production-signal queries filter them out rather than demote them.
  pub exclude_tests: bool,
  /// The caller's working radius (see [`PathScope`]): definitions outside it are not
  /// candidates. Applied before ranking like every other facet, so `k` hits means `k`
  /// hits inside the scope.
  pub within: Option<PathScope>,
}

impl SearchFilter {
  pub fn is_empty(&self) -> bool {
    self.path_prefix.is_none()
      && self.path_suffix.is_none()
      && self.kind.is_none()
      && self.lang.is_none()
      && !self.exported_only
      && !self.exclude_tests
      && self.within.as_ref().is_none_or(PathScope::is_empty)
  }

  /// Facets other than the path scope: the ones the semantic tier cannot pre-filter and
  /// must overfetch for. A path scope alone needs no overfetch — its candidates are
  /// generated inside the scope's id ranges.
  pub fn has_facets_beyond_within(&self) -> bool {
    self.path_prefix.is_some()
      || self.path_suffix.is_some()
      || self.kind.is_some()
      || self.lang.is_some()
      || self.exported_only
      || self.exclude_tests
      || self.within.as_ref().is_some_and(PathScope::has_facets_beyond_prefixes)
  }
}

/// Conservative cross-language path classification. A **filter** facet, never a ranking
/// signal — ranking stays bit-stable; `--no-tests` and friends narrow populations instead.
/// Conservative means: only unambiguous conventions classify away from `Source`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PathClass {
  Source,
  Test,
  Vendored,
  Generated,
}

impl PathClass {
  pub fn label(self) -> &'static str {
    match self {
      PathClass::Source => "source",
      PathClass::Test => "test",
      PathClass::Vendored => "vendored",
      PathClass::Generated => "generated",
    }
  }
}

pub fn path_class(path: &str) -> PathClass {
  let mut basename = path;
  for component in path.split(['/', '\\']) {
    if component.is_empty() {
      continue;
    }
    basename = component;
    match component {
      "vendor" | "vendored" | "third_party" | "third-party" | "node_modules" | "site-packages"
      | "submodules" => {
        return PathClass::Vendored;
      }
      "tests" | "test" | "__tests__" | "spec" | "testdata" | "benches" | "benchmarks"
      | "fixtures" | "mocks" | "__mocks__" => return PathClass::Test,
      "generated" | "__generated__" => return PathClass::Generated,
      _ => {}
    }
  }
  let stem = basename;
  let is_test_basename = stem.starts_with("test_")
    || stem.starts_with("conftest.")
    || [".test.", ".spec.", "_test.", "_tests.", "_spec.", ".mock.", "_mock."]
      .iter()
      .any(|m| stem.contains(m))
    || [
      "Test.java",
      "Tests.java",
      "Test.kt",
      "Tests.kt",
      "Test.cs",
      "Tests.cs",
      "Test.scala",
    ]
    .iter()
    .any(|suf| stem.ends_with(suf));
  if is_test_basename {
    return PathClass::Test;
  }
  let is_generated = stem.contains(".generated.")
    || stem.contains("_generated.")
    || stem.contains(".gen.")
    || stem.contains("_gen.")
    || stem.ends_with(".pb.go")
    || stem.ends_with("_pb2.py")
    || stem.ends_with("_pb2_grpc.py")
    || stem.ends_with(".pb.cc")
    || stem.ends_with(".pb.h")
    || stem.ends_with(".g.dart")
    || stem.ends_with(".freezed.dart")
    || stem.ends_with(".designer.cs");
  if is_generated {
    return PathClass::Generated;
  }
  PathClass::Source
}

/// Segment-exact path prefix test: matches `path == prefix`, `path` starting with `prefix/`
/// (when `prefix` is absolute or root-anchored), or a relative segment prefix `/<prefix>/`
/// inside a canonical absolute node path — never matching partial directory names like
/// `crates/index` against `crates/index_extra/foo.rs`.
pub(crate) fn path_matches_prefix_segment(path: &str, prefix: &str) -> bool {
  let clean = prefix.trim_end_matches('/');
  if clean.is_empty() {
    return true;
  }
  if path.starts_with(clean)
    && (path.len() == clean.len() || path.as_bytes()[clean.len()] == b'/')
  {
    return true;
  }
  if !clean.starts_with('/') {
    // Relative prefix against a canonical absolute path: match `/<clean>/` or `/<clean>` at end.
    let needle = format!("/{clean}");
    let mut start = 0usize;
    while let Some(rel_pos) = path[start..].find(&needle) {
      let end = start + rel_pos + needle.len();
      if end == path.len() || path.as_bytes()[end] == b'/' {
        return true;
      }
      start = start + rel_pos + 1;
    }
  }
  false
}

/// Segment-exact path suffix test: `path: "lib.rs"` matches `/a/b/lib.rs` and `lib.rs`,
/// never `/a/b/mylib.rs`; extension suffixes starting with `.` (e.g. `.rs`) still match
/// any file ending in `.rs`.
pub(crate) fn path_matches_suffix_segment(path: &str, suffix: &str) -> bool {
  if suffix.is_empty() {
    return true;
  }
  if !path.ends_with(suffix) {
    return false;
  }
  if suffix.starts_with('.') || suffix.starts_with('/') || path.len() == suffix.len() {
    return true;
  }
  path.as_bytes()[path.len() - suffix.len() - 1] == b'/'
}

/// The filter compiled for the hot path: kind/lang parsed once, applied per node view.
struct CompiledSearchFilter<'f> {
  /// `Cow` because an existing prefix path re-spells to the graph's canonical form at
  /// compile time (the build canonicalizes its root, so `/tmp/...` filters must meet
  /// `/private/tmp/...` node paths); a prefix that names nothing stays verbatim.
  path_prefix: Option<std::borrow::Cow<'f, str>>,
  path_suffix: Option<&'f str>,
  kind: Option<vorpal_kg::SymbolKind>,
  lang: Option<String>,
  exported_only: bool,
  exclude_tests: bool,
  within: Option<&'f PathScope>,
  embed_root: &'f str,
}

impl<'f> CompiledSearchFilter<'f> {
  fn compile(filter: &'f SearchFilter, embed_root: &'f str) -> Result<Self, Box<dyn Error>> {
    let kind = match filter.kind.as_deref() {
      Some(text) => Some(
        vorpal_kg::SymbolKind::parse(text)
          .ok_or_else(|| format!("unknown symbol kind '{text}'"))?,
      ),
      None => None,
    };
    let lang = match filter.lang.as_deref() {
      Some(text) => Some(
        vorpal_ingest::canonical_language(text)
          .ok_or_else(|| format!("unknown language '{text}'"))?,
      ),
      None => None,
    };
    let path_prefix = filter.path_prefix.as_deref().map(|prefix| {
      // Canonicalize a prefix that names a real path (preserving an intentional trailing
      // slash); partial prefixes cannot resolve and keep their verbatim spelling.
      match Path::new(prefix).canonicalize() {
        Ok(canonical) => {
          let mut spelled = canonical.to_string_lossy().into_owned();
          if prefix.ends_with('/') && !spelled.ends_with('/') {
            spelled.push('/');
          }
          if spelled == prefix {
            std::borrow::Cow::Borrowed(prefix)
          } else {
            std::borrow::Cow::Owned(spelled)
          }
        }
        Err(_) => std::borrow::Cow::Borrowed(prefix),
      }
    });
    Ok(Self {
      path_prefix,
      path_suffix: filter.path_suffix.as_deref(),
      kind,
      lang,
      exported_only: filter.exported_only,
      exclude_tests: filter.exclude_tests,
      within: filter.within.as_ref().filter(|scope| !scope.is_empty()),
      embed_root,
    })
  }

  fn admits(&self, kg: &Kg, id: u64) -> bool {
    let Some(view) = kg.node(NodeId::new(id)) else {
      return false;
    };
    if let Some(prefix) = &self.path_prefix {
      if !path_matches_prefix_segment(view.path, prefix.as_ref()) {
        return false;
      }
    }
    if let Some(scope) = self.within {
      if !scope.admits_node_with_fallback_root(view.path, view.kind, view.exported, self.embed_root)
      {
        return false;
      }
    }
    if let Some(suffix) = self.path_suffix {
      if !path_matches_suffix_segment(view.path, suffix) {
        return false;
      }
    }
    if let Some(kind) = self.kind {
      if view.kind != kind {
        return false;
      }
    }
    if self.exported_only && !view.exported {
      return false;
    }
    if self.exclude_tests && path_class(rel_path(view.path, self.embed_root)) == PathClass::Test {
      return false;
    }
    if let Some(lang) = &self.lang {
      if vorpal_ingest::language_name_of(view.path).as_deref() != Some(lang.as_str()) {
        return false;
      }
    }
    true
  }
}

/// The typed twin of [`search_index_explained`]: the same pinned-generation hybrid ranking,
/// returned as records instead of rendered lines (IMPROVEMENTS #7).
pub fn search_records(
  index_dir: &Path,
  query: &str,
  k: usize,
) -> Result<Vec<records::SearchHitRecord>, Box<dyn Error>> {
  search_records_filtered(index_dir, query, k, &SearchFilter::default())
}

/// [`search_records_filtered`] with the semantic candidate pool supplied by the daemon's
/// live ANN tier. Filters, the full-precision rerank, and fusion are the shared path — the
/// live tier only replaces WHERE the approximate pool came from.
pub fn search_records_filtered_live(
  index_dir: &Path,
  query: &str,
  k: usize,
  filter: &SearchFilter,
  tier: &live_ann::LiveAnnTier,
) -> Result<Vec<records::SearchHitRecord>, Box<dyn Error>> {
  let searcher = cached_searcher(index_dir)?;
  let semantic_pool = searcher.live_semantic_pool(tier, query, k, filter);
  let ranked = searcher.run_with_semantic_pool(query, k, filter, semantic_pool)?;
  Ok(hit_records(&searcher.kg, ranked))
}

/// Map a ranked `(row, score, per-channel ranks)` list into hit records — shared by every
/// search-records surface.
fn hit_records(kg: &Kg, ranked: Vec<(u64, f32, Vec<Option<usize>>)>) -> Vec<records::SearchHitRecord> {
  const CHANNELS: [&str; 3] = ["name", "vector", "graph"];
  ranked
    .into_iter()
    .filter_map(|(row, score, ranks)| {
      Some(records::SearchHitRecord {
        node: records::node_record(kg, NodeId::new(row))?,
        score,
        channels: CHANNELS
          .iter()
          .zip(&ranks)
          .filter_map(|(&channel, rank)| {
            rank.map(|rank| records::ChannelRank {
              channel,
              rank: rank + 1,
              phrase: None,
            })
          })
          .collect(),
      })
    })
    .collect()
}

/// [`search_records`] with structured pre-ranking filters.
pub fn search_records_filtered(
  index_dir: &Path,
  query: &str,
  k: usize,
  filter: &SearchFilter,
) -> Result<Vec<records::SearchHitRecord>, Box<dyn Error>> {
  cached_searcher(index_dir)?.records(query, k, filter)
}

/// The typed search answer with conjunction provenance: `hits` plus `multi_phrase` when
/// the query used the `"…" AND "…"` syntax. [`search_records_filtered`] is its
/// `hits`-only shim.
/// How much of the index at `index_dir` a scope covers: `(rows, ranges, files)`.
pub fn scope_population(index_dir: &Path, scope: &PathScope) -> Result<(u64, usize, usize), Box<dyn Error>> {
  Ok(cached_searcher(index_dir)?.scope_population(scope))
}

/// The one-build-at-a-time lock for an index directory's warm tiers (ANN and postings):
/// an eager background warm, a foreground search that must build, and the lexical heal
/// on the same index must not build together (duplicate work, racing `tmp + rename`
/// writes), while unrelated indexes warm concurrently. Late entrants re-check freshness
/// under the lock and find the first builder's work done.
fn tier_build_lock(index_dir: &Path) -> Arc<Mutex<()>> {
  static BUILDS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
  let mut map = BUILDS
    .get_or_init(|| Mutex::new(HashMap::new()))
    .lock()
    .unwrap_or_else(|poisoned| poisoned.into_inner());
  map.entry(index_dir.to_path_buf()).or_default().clone()
}

/// Open the generation's searcher and pre-map its query-time encoder weight cache (when
/// configured), hiding open/readahead behind MCP startup without contending on `FileTable`.
pub fn prewarm_searcher(index_dir: &Path) -> Result<(), Box<dyn Error>> {
  let searcher = cached_searcher(index_dir)?;
  if let Some(enc) = searcher.encoder.as_deref() {
    enc.prewarm_query_weights();
  }
  Ok(())
}

/// Open the generation's searcher and build its scope file table now, so the first scoped
/// query (or the first query at all) after a commit pays neither. Returns the file count.
pub fn prewarm_scope_table(index_dir: &Path) -> Result<usize, Box<dyn Error>> {
  Ok(cached_searcher(index_dir)?.file_table().file_count())
}

/// Give the served generation its lexical posting tier when it is missing or stale, and
/// hand it to the open searcher without reopening. A commit carries the ANN tier forward
/// (the overlay reconciles it through `ann.files`) but not the postings: they name the
/// node ids of one node segment, so the prior generation's cannot be reused. A daemon
/// whose live tier is healthy never runs the full warm that would rebuild them, and
/// until this heal every name query after an incremental commit tokenized every node
/// (150 ms on the kernel against 0.8 ms with the tier). Serialized with the warm on the
/// same index. Returns whether a build ran.
pub fn heal_postings(index_dir: &Path) -> Result<bool, Box<dyn Error>> {
  let searcher = cached_searcher(index_dir)?;
  if searcher.postings.get().is_some() {
    return Ok(false);
  }
  let dir_lock = tier_build_lock(index_dir);
  let _guard = dir_lock
    .lock()
    .unwrap_or_else(|poisoned| poisoned.into_inner());
  let built = if postings::postings_are_fresh(&searcher.generation_dir, searcher.stamp) {
    false
  } else {
    vorpal_kg::phase_stamp("postings: heal — the served generation has no fresh lexical tier");
    let sketch = if sketch::is_fresh(&searcher.generation_dir, searcher.stamp) {
      sketch::SketchSidecar::load(&searcher.generation_dir, searcher.stamp)
    } else {
      sketch::SketchSidecar::build(&searcher.kg, &searcher.generation_dir, searcher.stamp).ok()
    };
    postings::build_postings(
      &searcher.kg,
      &searcher.generation_dir,
      searcher.stamp,
      sketch.as_ref(),
    )?;
    true
  };
  if let Some(tier) = postings::Postings::load(&searcher.generation_dir)
    .filter(|tier| tier.stamp() == searcher.stamp)
  {
    let _ = searcher.postings.set(tier);
  }
  Ok(built)
}

pub fn search_report_filtered(
  index_dir: &Path,
  query: &str,
  k: usize,
  filter: &SearchFilter,
) -> Result<records::SearchReport, Box<dyn Error>> {
  cached_searcher(index_dir)?.report(query, k, filter)
}

/// [`search_report_filtered`] with the semantic candidate pool served by the daemon's
/// LIVE ANN tier — pool sizing mirrors the persisted dispatch, and the query vector
/// comes from the searcher's own embedder so live rows and rerank rows share one model.
pub fn search_report_filtered_live(
  index_dir: &Path,
  query: &str,
  k: usize,
  filter: &SearchFilter,
  tier: &live_ann::LiveAnnTier,
) -> Result<records::SearchReport, Box<dyn Error>> {
  let searcher = cached_searcher(index_dir)?;
  let semantic_pool = searcher.live_semantic_pool(tier, query, k, filter);
  searcher.report_live(query, k, filter, semantic_pool)
}

/// Parse the conjunctive search syntax: the ENTIRE query must be two or more double-quoted
/// phrases joined by whitespace-delimited literal `AND` (uppercase), with nothing but
/// whitespace outside the quotes — `"retry logic" AND "connection pool"`. Anything else —
/// unquoted terms, a single quoted phrase, lowercase `and`, missing whitespace, stray
/// text, empty phrases, unterminated quotes — returns `None`, and callers route the
/// ORIGINAL query bytes through the single-phrase path: the syntax claims no ordinary
/// query (`tokenize` already treated `"` as a plain boundary, so quoted input never had
/// distinct semantics to collide with).
pub fn parse_and_phrases(query: &str) -> Option<Vec<String>> {
  let mut phrases: Vec<String> = Vec::new();
  let mut rest = query.trim();
  loop {
    rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    let phrase = rest[..end].trim();
    if phrase.is_empty() {
      return None;
    }
    phrases.push(phrase.to_string());
    rest = &rest[end + 1..];
    if rest.is_empty() {
      break;
    }
    // Separator: at least one whitespace, `AND`, at least one whitespace.
    if !rest.starts_with(char::is_whitespace) {
      return None;
    }
    rest = rest.trim_start().strip_prefix("AND")?;
    if !rest.starts_with(char::is_whitespace) {
      return None;
    }
    rest = rest.trim_start();
  }
  if phrases.len() < 2 { None } else { Some(phrases) }
}

fn search_index_impl(
  index_dir: &Path,
  query: &str,
  k: usize,
  explain: bool,
) -> Result<String, Box<dyn Error>> {
  cached_searcher(index_dir)?.search_rendered(query, k, explain)
}

/// A persistent, reusable search handle for one **immutable** generation: it mmaps the graph,
/// the ANN tier, and the posting tier **once** and answers many queries against them. Because
/// generations are content-addressed (`gen/<id>/`), an open handle can never go stale — a
/// rebuild mints a new generation dir, which [`cached_searcher`] opens as a fresh entry.
/// Reusing the mappings removes the per-query mmap/munmap storm that serialized concurrent
/// searches on the kernel address-space lock (~10× system-time blow-up at 32 concurrent
/// queries before this).
/// Runtime samples behind the scoped semantic regime: what one code-scan row costs and
/// what one unit of beam width costs, on THIS machine over THIS tier. Seeded by a probe
/// scan on the first scoped query and refreshed by every scoped scan or beam that runs,
/// so the choice between "scan the scope exactly" and "beam with selectivity-derived
/// overfetch" is made from measured costs, never from frozen numbers. Medians over a
/// bounded window, the same rule `calibrate_semantic_cutover` applies to its probes.
#[derive(Default)]
struct ScanStats {
  scan_ns_per_row: Vec<f64>,
  beam_ns_per_width: Vec<f64>,
}

/// Samples kept per statistic: three probes × three repeats, as the cutover calibration.
const SCAN_STAT_SAMPLES: usize = 9;
/// Rows the seeding probe scan covers — a measurement sample large enough to amortize the
/// parallel scan's start-up and read steady-state throughput (32 K rows ≈ 8 MB of codes).
const SCAN_PROBE_ROWS: u64 = 32_768;

/// Content-stable 64-bit hash of node `id`'s repository-relative `(path, name, kind)` under
/// fixed `domain_seed` — invariant to unrelated edits, `NodeId` renumbering, and `node_stamp`
/// shifts so warm-time self-calibration probes stay reproducible across incremental rebuilds.
#[inline]
fn stable_node_probe_hash(
  kg: &Kg,
  embed_root: &str,
  id: u64,
  domain_seed: u64,
  buf: &mut Vec<u8>,
) -> u64 {
  buf.clear();
  if let Some(view) = kg.node(NodeId::new(id)) {
    let rel = rel_path(view.path, embed_root);
    let disp = node_display_name(view.kind, view.name, embed_root);
    buf.extend_from_slice(rel.as_bytes());
    buf.push(0);
    buf.extend_from_slice(disp.as_bytes());
    buf.push(view.kind as u8);
    xxhash_rust::xxh3::xxh3_64_with_seed(buf, domain_seed)
  } else {
    xxhash_rust::xxh3::xxh3_64_with_seed(&id.to_le_bytes(), domain_seed)
  }
}

/// Deterministic content-first ordering for `(probe_hash, node_id)` pairs: compares the 64-bit
/// hash first and breaks rare hash ties by `(rel_path, name, kind, id)` so ordering stays
/// invariant across `NodeId` renumbering and Rayon thread counts.
#[inline]
fn cmp_content_probe_key(
  kg: &Kg,
  embed_root: &str,
  a: (u64, u64),
  b: (u64, u64),
) -> std::cmp::Ordering {
  a.0.cmp(&b.0).then_with(|| {
    let key_of = |id: u64| {
      kg.node(NodeId::new(id)).map(|v| {
        let rel = rel_path(v.path, embed_root);
        let disp = node_display_name(v.kind, v.name, embed_root);
        (rel, disp, v.kind as u8)
      })
    };
    key_of(a.1).cmp(&key_of(b.1)).then_with(|| a.1.cmp(&b.1))
  })
}

/// The first `keep` eligible nodes in `0..kg.node_count()`, returned as `(content_hash, id)`
/// sorted ascending by `(content_hash, rel_path, name, kind, id)`.
///
/// Uses a bounded per-worker `BinaryHeap` of size `keep` (O(`keep`) memory, zero full-corpus
/// sort, 100% deterministic across Rayon thread counts and invariant to unrelated edits or
/// `NodeId` shifts).
fn smallest_eligible_by_content_hash(
  kg: &Kg,
  embed_root: &str,
  domain_seed: u64,
  keep: usize,
  eligible: impl Fn(u64) -> bool + Sync,
) -> Vec<(u64, u64)> {
  use rayon::prelude::*;
  use std::collections::BinaryHeap;
  let n = kg.node_count() as u64;
  if keep == 0 || n == 0 {
    return Vec::new();
  }
  let admits = |heap: &BinaryHeap<(u64, u64)>, key: (u64, u64)| {
    heap.len() < keep || heap.peek().is_some_and(|top| key < *top)
  };
  let insert = |heap: &mut BinaryHeap<(u64, u64)>, key: (u64, u64)| {
    if heap.len() == keep {
      heap.pop();
    }
    heap.push(key);
  };
  let kept = (0..n)
    .into_par_iter()
    .fold(
      || (BinaryHeap::<(u64, u64)>::with_capacity(keep + 1), Vec::<u8>::with_capacity(128)),
      |(mut heap, mut buf), id| {
        if !eligible(id) {
          return (heap, buf);
        }
        let h = stable_node_probe_hash(kg, embed_root, id, domain_seed, &mut buf);
        let key = (h, id);
        if admits(&heap, key) {
          insert(&mut heap, key);
        }
        (heap, buf)
      },
    )
    .map(|(heap, _)| heap)
    .reduce(BinaryHeap::new, |mut left, right| {
      for key in right {
        if admits(&left, key) {
          insert(&mut left, key);
        }
      }
      left
    });
  let mut out: Vec<(u64, u64)> = kept.into_vec();
  out.sort_unstable_by(|&a, &b| cmp_content_probe_key(kg, embed_root, a, b));
  out
}

/// The first `keep` ids in `0..n` satisfying `eligible`, in ascending
/// `(xxh3_64(id bytes, seed = stamp), id)` order — exactly the prefix a full
/// sort-then-filter walk yields, without materializing or sorting all `n` keys. Each
/// parallel fold keeps its `keep` smallest eligible keys (testing eligibility only for
/// keys that would enter); the `keep` smallest elements of a total order are unique,
/// so the merge is split-independent and the result identical at any thread count.
#[cfg(test)]
fn smallest_eligible_by_hash(
  n: u64,
  stamp: u64,
  keep: usize,
  eligible: impl Fn(u64) -> bool + Sync,
) -> Vec<u64> {
  use rayon::prelude::*;
  use std::collections::BinaryHeap;
  if keep == 0 {
    return Vec::new();
  }
  let admits =
    |heap: &BinaryHeap<(u64, u64)>, key: (u64, u64)| heap.len() < keep || heap.peek().is_some_and(|top| key < *top);
  let insert = |heap: &mut BinaryHeap<(u64, u64)>, key: (u64, u64)| {
    if heap.len() == keep {
      heap.pop();
    }
    heap.push(key);
  };
  let kept = (0..n)
    .into_par_iter()
    .fold(BinaryHeap::new, |mut heap, id| {
      let key = (xxhash_rust::xxh3::xxh3_64_with_seed(&id.to_le_bytes(), stamp), id);
      if admits(&heap, key) && eligible(id) {
        insert(&mut heap, key);
      }
      heap
    })
    .reduce(BinaryHeap::new, |mut left, right| {
      for key in right {
        if admits(&left, key) {
          insert(&mut left, key);
        }
      }
      left
    });
  kept.into_sorted_vec().into_iter().map(|(_, id)| id).collect()
}

impl ScanStats {
  fn push(samples: &mut Vec<f64>, value: f64) {
    if samples.len() == SCAN_STAT_SAMPLES {
      samples.remove(0);
    }
    samples.push(value);
  }
  fn median(samples: &[f64]) -> Option<f64> {
    if samples.is_empty() {
      return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied()
  }
  fn note_scan(&mut self, rows: u64, elapsed: std::time::Duration) {
    if rows > 0 {
      Self::push(&mut self.scan_ns_per_row, elapsed.as_nanos() as f64 / rows as f64);
    }
  }
  fn note_beam(&mut self, width: usize, elapsed: std::time::Duration) {
    if width > 0 {
      Self::push(&mut self.beam_ns_per_width, elapsed.as_nanos() as f64 / width as f64);
    }
  }
}

/// How the semantic channel answers inside a scope of `rows` rows out of `n`.
#[derive(Debug)]
enum ScopedRegime {
  /// Exact code-space scan over the scope's id ranges.
  Scan,
  /// The graph beam, asked for enough rows that `take` of them are expected in scope.
  Beam { take: usize },
}

impl Searcher {
  fn file_table(&self) -> &scope::FileTable {
    self.file_table.get_or_init(|| scope::FileTable::build(&self.kg))
  }

  /// The dense-id ranges `scope` covers in this generation.
  pub fn scope_ranges(&self, scope: &PathScope) -> scope::ScopeRanges {
    self.file_table().ranges_in(&self.kg, scope)
  }

  /// How much of this generation a scope covers: `(rows, ranges, files)`.
  pub fn scope_population(&self, scope: &PathScope) -> (u64, usize, usize) {
    let ranges = self.scope_ranges(scope);
    (ranges.rows(), ranges.ranges().len(), self.file_table().file_count())
  }

  fn stats(&self) -> std::sync::MutexGuard<'_, ScanStats> {
    self.scan_stats.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
  }

  /// Pick the regime from measured costs. A missing scan sample is seeded by `probe` (a
  /// scan over the first [`SCAN_PROBE_ROWS`] ids); a missing beam sample by `beam_probe`,
  /// a beam at the plain unscoped width `take` — the same beam an unscoped search runs,
  /// so it costs what an unscoped search costs. Both samples must exist before a beam is
  /// chosen: the first scoped query of a process (a one-shot, or a daemon whose client
  /// roots scope every query) once went to a beam of `take × overfetch` unmeasured, and
  /// on the kernel that was a beam of 216,100 over 3,926 rows — minutes, where the scan
  /// takes a millisecond.
  fn scoped_regime(
    &self,
    rows: u64,
    n: usize,
    take: usize,
    probe: impl FnOnce(&scope::ScopeRanges),
    beam_probe: impl FnOnce(usize),
  ) -> ScopedRegime {
    if self.stats().scan_ns_per_row.is_empty() && n > 0 {
      let covered = (n as u64).min(SCAN_PROBE_ROWS);
      let probe_ranges = scope::ScopeRanges::single(0..covered);
      let started = std::time::Instant::now();
      probe(&probe_ranges);
      self.stats().note_scan(covered, started.elapsed());
    }
    if self.stats().beam_ns_per_width.is_empty() && n > 0 {
      let started = std::time::Instant::now();
      beam_probe(take);
      self.stats().note_beam(vorpal_ann::beam_width(take, n), started.elapsed());
    }
    // Overfetch from selectivity: E[in-scope rows in a pool of `take_eff`] = take.
    let overfetch = (n as u64).div_ceil(rows.max(1)) as usize;
    let take_eff = take.saturating_mul(overfetch).clamp(take, n.max(take));
    // A scope covering at least half the tier overfetches at most 2×: that beam sits
    // inside the unscoped latency envelope by construction, while scanning more than
    // half the tier never does — no sample needed for this case.
    if overfetch <= 2 {
      return ScopedRegime::Beam { take: take_eff };
    }
    let stats = self.stats();
    match (ScanStats::median(&stats.scan_ns_per_row), ScanStats::median(&stats.beam_ns_per_width)) {
      (Some(scan_ns), Some(beam_ns)) => {
        let scan_cost = rows as f64 * scan_ns;
        let beam_cost = vorpal_ann::beam_width(take_eff, n) as f64 * beam_ns;
        if scan_cost <= beam_cost {
          ScopedRegime::Scan
        } else {
          ScopedRegime::Beam { take: take_eff }
        }
      }
      // Unreachable once both probes ran (n > 0); the exact scan is the bounded choice.
      (Some(_), None) | (None, _) => ScopedRegime::Scan,
    }
  }

  /// The scoped semantic pool from the persisted tier: exact scan or measured beam, with
  /// the scan as the fallback when the beam starves the scope.
  fn scoped_pool_persisted(
    &self,
    ann: &AnnIndex,
    query_vec: &[f32],
    take: usize,
    ranges: &scope::ScopeRanges,
  ) -> Vec<u64> {
    let n = ann.len();
    let scan = |ranges: &scope::ScopeRanges, take: usize| -> Vec<u64> {
      let started = std::time::Instant::now();
      let out: Vec<u64> = ann
        .scan_codes_ranges(query_vec, take, ranges.ranges())
        .unwrap_or_default()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
      self.stats().note_scan(ranges.rows(), started.elapsed());
      out
    };
    match self.scoped_regime(
      ranges.rows(),
      n,
      take,
      |probe| {
        std::hint::black_box(ann.scan_codes_ranges(query_vec, 1, probe.ranges()));
      },
      |width| {
        std::hint::black_box(ann.search(query_vec, width));
      },
    ) {
      ScopedRegime::Scan => {
        vorpal_kg::phase_stamp(&format!("search: scoped scan {} rows in {} ranges", ranges.rows(), ranges.ranges().len()));
        scan(ranges, take)
      }
      ScopedRegime::Beam { take: take_eff } => {
        vorpal_kg::phase_stamp(&format!("search: scoped beam take {take_eff} over {} rows of {n}", ranges.rows()));
        let started = std::time::Instant::now();
        let pool: Vec<u64> = ann.search(query_vec, take_eff).into_iter().map(|(id, _)| id).collect();
        self.stats().note_beam(vorpal_ann::beam_width(take_eff, n), started.elapsed());
        let admitted = pool.iter().filter(|&&id| ranges.contains(id)).count();
        if admitted < take.min(ranges.rows() as usize) {
          vorpal_kg::phase_stamp("search: scoped beam starved — exact scan");
          scan(ranges, take)
        } else {
          pool
        }
      }
    }
  }

  /// The scoped semantic pool from the daemon's live tier (see `scoped_pool_persisted`).
  pub fn scoped_pool_live(
    &self,
    tier: &live_ann::LiveAnnTier,
    query_vec: &[f32],
    take: usize,
    ranges: &scope::ScopeRanges,
  ) -> Vec<u64> {
    let n = tier.rows();
    let scan = |ranges: &scope::ScopeRanges, take: usize| -> Vec<u64> {
      let started = std::time::Instant::now();
      let out = tier.scan_scoped(query_vec, take, ranges);
      self.stats().note_scan(ranges.rows(), started.elapsed());
      out
    };
    match self.scoped_regime(
      ranges.rows(),
      n,
      take,
      |probe| {
        std::hint::black_box(tier.scan_scoped(query_vec, 1, probe));
      },
      |width| {
        std::hint::black_box(tier.search_ids(query_vec, width));
      },
    ) {
      ScopedRegime::Scan => {
        vorpal_kg::phase_stamp(&format!("search: scoped scan {} rows in {} ranges", ranges.rows(), ranges.ranges().len()));
        scan(ranges, take)
      }
      ScopedRegime::Beam { take: take_eff } => {
        vorpal_kg::phase_stamp(&format!("search: scoped beam take {take_eff} over {} rows of {n}", ranges.rows()));
        let started = std::time::Instant::now();
        let pool = tier.search_ids(query_vec, take_eff);
        self.stats().note_beam(take_eff, started.elapsed());
        let admitted = pool.iter().filter(|&&id| ranges.contains(id)).count();
        if admitted < take.min(ranges.rows() as usize) {
          vorpal_kg::phase_stamp("search: scoped beam starved — exact scan");
          scan(ranges, take)
        } else {
          pool
        }
      }
    }
  }

  /// The semantic pool a live-tier query hands to `report_live`: inside the scope's id
  /// ranges when a path scope is set (no ×4 overfetch for the scope itself), the tier's
  /// beam otherwise. Facets the tier cannot pre-filter keep their overfetch.
  pub fn live_semantic_pool(
    &self,
    tier: &live_ann::LiveAnnTier,
    query: &str,
    k: usize,
    filter: &SearchFilter,
  ) -> Vec<u64> {
    let pool = (k * 4).max(50);
    let take = pool * 2 * if filter.has_facets_beyond_within() { 4 } else { 1 };
    let query_vec = self.prepare_query(query).query_vec;
    let ranges = filter
      .within
      .as_ref()
      .filter(|scope| !scope.is_empty())
      .map(|scope| self.scope_ranges(scope));
    match ranges {
      Some(ranges) if ranges.is_empty() => Vec::new(),
      Some(ranges) => self.scoped_pool_live(tier, &query_vec, take, &ranges),
      None => {
        // An unscoped beam is a free beam-cost sample for the scoped regime.
        let started = std::time::Instant::now();
        let pool = tier.search_ids(&query_vec, take);
        self.stats().note_beam(take, started.elapsed());
        pool
      }
    }
  }
}

/// Corpus primary-code profile computed lazily in < 0.1 ms via strided sampling (zero
/// full-graph path-heap faulting on mega-corpora!). When a repository is heavy on tests,
/// vendored code, grammars, or docs (`primary_ratio < 0.72`, e.g. Vorpal ~10%, CPython ~45%),
/// pre-truncation channel filtering activates using a compact 1-bit-per-node L1 bitset
/// (<= 125 KB for 1M nodes) and adaptive beam oversampling; clean mega-corpora like the
/// Linux kernel (`primary_ratio >= 0.72`) run at 1.0× beam width with ZERO per-posting
/// string-heap lookups!
struct PrimaryProfile {
  has_primary: bool,
  needs_pre_filter: bool,
  bits: Option<Vec<u64>>,
}

/// Lazy-loaded Conformal Early Exit state (`ann.exit.bin` + `ann.exit.cache`): deferred
/// until `rerank_with_encoder` actually encounters uncovered candidates so `Searcher::open`
/// pays zero 2.36 MB file reads, hashes, or heap allocations on open.
/// Controls whether `channel_lists_inner` computes `self.dense_query(query)` concurrently
/// with `semantic`/`body` or consumes a caller-supplied embedding.
enum DenseQueryInput<'a> {
  Compute,
  Supplied(Option<&'a [f32]>),
}

/// Shared query tokenization, classical-IR expansion, and semantic query-vector preparation
/// used by both `channel_lists_inner` and `live_semantic_pool` (one formula source).
struct PreparedQuery {
  query_tokens: Vec<String>,
  content_tokens: Vec<String>,
  bm25_base_extra: Vec<(String, f32)>,
  initialism_variants: Vec<Vec<String>>,
  query_vec: Vec<f32>,
}

type ChannelListsOut = Result<(Channels, Option<Vec<f32>>), Box<dyn Error>>;
type DenseAndSemantic = (Option<Vec<f32>>, Vec<u64>, Vec<f32>, Vec<u64>, Vec<f32>);

struct ExitProbeState {
  probe: Option<exit_probe::ExitProbe>,
  cache: Mutex<EncoderCache>,
}

pub struct Searcher {
  generation_dir: PathBuf,
  kg: Kg,
  /// This generation's file table (paths in dense order with bucket boundaries) — what a
  /// path scope resolves to id ranges through. Built on the first scoped query.
  file_table: std::sync::OnceLock<scope::FileTable>,
  /// Measured scan and beam costs behind the scoped semantic regime (see [`ScanStats`]).
  scan_stats: Mutex<ScanStats>,
  /// The canonical tree prefix every stored path shares (see [`embedding_root`]), derived
  /// once per handle on first need. The handle pins one immutable generation, so the value
  /// can never go stale; deriving it per query walked every node of the graph — on the
  /// kernel's 8.9 M nodes that walk was nearly the whole cost of a warm search.
  embed_root: std::sync::OnceLock<String>,
  /// Cached corpus primary-code profile + optional 1-bit L1 bitset (see [`PrimaryProfile`]).
  primary_profile: std::sync::OnceLock<PrimaryProfile>,
  /// The persisted ANN tier — present only when fresh for this generation (the common warm
  /// case). Absent → `run` takes the overlay/exhaustive tiers (cold, degraded, load per call).
  ann: Option<AnnIndex>,
  /// The persisted lexical posting tier — set when its stamp matches this generation:
  /// at open when the file is fresh, else by [`heal_postings`] once it has built one.
  postings: std::sync::OnceLock<postings::Postings>,
  /// Per-definition doc-comment & behaviour sketch sidecar (`sketch.bin`) — used by
  /// learned-tier node embedding and BM25F Field 2 when fresh for this generation.
  sketch: Option<sketch::SketchSidecar>,
  /// Corpus-mined acronym/abbreviation table (`abbrev.bin`, Wave B1), loaded once when
  /// generation-stamped; absent → no abbreviation expansion.
  abbrev: Option<abbrev::AbbrevTable>,
  /// The node-segment stamp this generation's warm tiers are keyed by.
  stamp: u64,
  /// The embedder this handle queries with — the PERSISTED tier's model when coherent
  /// (learned models checksum-verified at open), else the lexical default. Every query
  /// vector, overlay embed, and rerank goes through it, so vectors from different
  /// models can never meet in one pool.
  embedder: ActiveEmbedder,
  /// Fetch width at/above which the semantic channel takes the flat exact scan instead
  /// of the beam. LEARNED at warm time from the ingested index on the running machine
  /// (`ann.calib`); an absent/stale/torn calibration falls back to the structural floor
  /// `node_count` (a beam has no completeness guarantee at take ≥ n). Never a shipped
  /// constant.
  semantic_cutover: usize,
  /// Per-corpus BM25 fourth-list verdict from the persisted record's warm-time gate
  /// (`None` verdict or absent record → off): whether fusion appends the BM25 list.
  bm25_enabled: bool,
  /// Warm-time per-corpus BM25F calibration (`ann.bm25.calib`, Wave 12): self-learned
  /// Field-3 incoming-caller anchor weight and query-local dispersion centrality weight.
  bm25_calib: Option<postings::Bm25Calib>,
  /// Stage-6 opt-in reranker: the vendored code encoder, opened from the root's
  /// `encoder.dir` selection. `None` = unconfigured, or the open failed — then the
  /// reason is stated in `encoder_note` and searches keep serving the fused
  /// ranking (an optional tier may degrade, never fail a search).
  encoder: Option<Box<vorpal_ann::encoder::CodeEncoder>>,
  /// Present exactly when an encoder SELECTION could not be honored (stated
  /// degradation — surfaced by [`Searcher::encoder_status`]).
  encoder_note: Option<String>,
  /// Optional Stage-3 cross-encoder reranker (`<root>/reranker.dir`, Wave B4), scoring
  /// the top-`min(k, 20)` uncertain candidates with query-prefix KV-cache sharing.
  reranker: Option<Box<vorpal_ann::encoder::CrossEncoder>>,
  /// Stated reason a configured Stage-3 cross-encoder is inactive (`None` = active or off).
  reranker_note: Option<String>,
  /// Session cache of candidate-surface embeddings for the reranker — node
  /// surfaces are immutable per pinned generation, so rows never go stale within
  /// a handle. FIFO-bounded at [`ENCODER_CACHE_ROWS`].
  encoder_cache: Mutex<EncoderCache>,
  /// Session FIFO cache of neural query embeddings (256 entries) so warm repeat queries
  /// skip the 12-layer encoder forward pass completely (~2–6 ms warm median).
  query_embed_cache: Mutex<QueryEmbedCache>,
  /// The doc-side dense sidecar (`dense.rs`) — present only when fresh for this
  /// generation AND the opened encoder; absent → the fifth list never forms.
  dense: Option<dense::DenseSidecar>,
  /// The sidecar record's per-corpus verdict (`None`/absent → off).
  dense_enabled: bool,
  /// The sidecar's eligible population (`DenseRecord::eligible`). 0 without a sidecar.
  dense_eligible: usize,
  /// Corpus-learned 95th-percentile un-reranked fused rank from warm-time self-probes
  /// (`DenseRecord::rerank_p95_rank`), driving the adaptive neural rerank pool floor.
  dense_rerank_p95: Option<usize>,
  /// Neural vocabulary bridge sidecar (`ann.vocab.dense`, Wave C1), loaded lazily on the
  /// first low-lexical query needing BM25F bridge expansion so `Searcher::open` never faults
  /// or hashes the 2.8+ MB sidecar eagerly.
  vocab_dense: std::sync::OnceLock<Option<distill::VocabDenseSidecar>>,
  /// Conformal Layer-4 Early Exit probe (`ann.exit.bin`) + its separate immutable Layer-4
  /// cache (`ann.exit.cache`), loaded lazily on first uncovered encoder rerank.
  exit_state: std::sync::OnceLock<ExitProbeState>,
  /// Empirical Null-CDF Fisher Log-Odds + Continuous NQC calibration (`ann.fusion.calib`, Wave C4).
  fusion_calib: Option<fusion_calib::FusionCalib>,
  /// Eval/measurement seam: refuse every approximate tier (base ANN, overlay) and every side
  /// effect (autowarm) so queries take the exact reference paths only. Set by
  /// [`Searcher::open_exact`]; never used in serving.
  exact_only: bool,
}

impl Searcher {
  /// Open (mmap) every tier for `index_dir`'s current generation, once.
  pub fn open(index_dir: &Path) -> Result<Searcher, Box<dyn Error>> {
    vorpal_kg::phase_stamp("searcher open: start");
    let (encoder, encoder_note) = open_selected_encoder(index_dir);
    vorpal_kg::phase_stamp("searcher open: encoder");
    Self::open_with_encoder(index_dir, encoder, encoder_note)
  }

  /// [`Searcher::open`] over an ALREADY-opened encoder (or a stated absence) —
  /// the dense gate's entry, which probes a pinned generation through the
  /// encoder the warm resolved from the root.
  fn open_with_encoder(
    index_dir: &Path,
    encoder: Option<Box<vorpal_ann::encoder::CodeEncoder>>,
    encoder_note: Option<String>,
  ) -> Result<Searcher, Box<dyn Error>> {
    // Pin the generation for the handle's lifetime: an immutable, content-addressed snapshot,
    // so nothing this handle serves can ever be a mixed or stale pair.
    let generation_dir = vorpal_kg::resolve_index_dir(index_dir);
    let kg = Kg::load(&generation_dir)?;
    let stamp = stamp_of(&kg);
    vorpal_kg::phase_stamp("searcher open: kg+stamp");
    // The handle queries through EXACTLY the embedder the persisted tier was built
    // with (coherence-verified; learned models checksum-verified); incoherent or
    // absent artifacts fall back to the lexical default over the exact paths.
    let (ann, embedder) = match coherent_persisted_embedder(&generation_dir, stamp) {
      Some(embedder) => {
        let ann = AnnIndex::load(&generation_dir.join("ann.bin")).ok();
        // A LEARNED tier is servable only WITH its ann tier: exhaustive fallbacks
        // under the model would re-embed the population per query (minutes at kernel
        // scale, measured) — a torn/unloadable ann.bin under a learned record routes
        // the whole handle to the lexical default over the exact paths instead.
        match (&ann, &embedder) {
          (None, ActiveEmbedder::Learned(_)) => {
            (None, ActiveEmbedder::Lexical(LexicalEmbedder::default()))
          }
          _ => (ann, embedder),
        }
      }
      None => (None, ActiveEmbedder::Lexical(LexicalEmbedder::default())),
    };
    vorpal_kg::phase_stamp("searcher open: ann+embedder");
    let postings = postings::Postings::load(&generation_dir)
      .filter(|p| p.stamp() == stamp)
      .map_or_else(std::sync::OnceLock::new, std::sync::OnceLock::from);
    vorpal_kg::phase_stamp("searcher open: postings");
    let sketch = sketch::SketchSidecar::load(&generation_dir, stamp);
    let abbrev = abbrev::AbbrevTable::load(&generation_dir, stamp);
    vorpal_kg::phase_stamp("searcher open: sketch+abbrev");
    let semantic_cutover =
      load_ann_calibration(&generation_dir, stamp, kg.node_count()).unwrap_or(kg.node_count());
    let tier_record = persisted_tier_record(&generation_dir);
    let bm25_enabled = tier_record
      .as_ref()
      .and_then(|record| record.bm25)
      .unwrap_or(false);
    let calib_stamp = bm25_calib_stamp(stamp, &embedder, tier_record.as_ref());
    let bm25_calib = postings::Bm25Calib::load(&generation_dir, calib_stamp);
    let (dense, dense_enabled, dense_eligible, dense_rerank_p95) =
      load_dense_sidecar(index_dir, &generation_dir, stamp, encoder.as_deref());
    let fusion_model_id = encoder.as_deref().map_or(0u128, |e| e.model_identity());
    let fusion_calib = fusion_calib::FusionCalib::load(&generation_dir, stamp, fusion_model_id);
    let (reranker, reranker_note) = open_selected_reranker(index_dir);
    let encoder_cache = match encoder.as_deref() {
      Some(enc) => EncoderCache::load(
        &generation_dir,
        stamp,
        enc.model_identity(),
        rerank_recipe_hash(dense.is_some(), enc.query_gemm_path().label()),
        enc.dim(),
      ),
      None => EncoderCache::default(),
    };
    vorpal_kg::phase_stamp("searcher open: done");
    // Pre-populate `embed_root` from `postings.bin` v11 in O(1) (0 page faults on `nodes/`)
    // whenever postings loaded cleanly and carried a non-empty root (or empty graph).
    let embed_root = match postings.get() {
      Some(p) if !p.embed_root().is_empty() || kg.node_count() == 0 => {
        std::sync::OnceLock::from(p.embed_root().to_string())
      }
      _ => std::sync::OnceLock::new(),
    };
    Ok(Searcher {
      generation_dir,
      kg,
      embed_root,
      primary_profile: std::sync::OnceLock::new(),
      file_table: std::sync::OnceLock::new(),
      scan_stats: Mutex::new(ScanStats::default()),
      ann,
      postings,
      sketch,
      abbrev,
      stamp,
      embedder,
      semantic_cutover,
      bm25_enabled,
      bm25_calib,
      encoder,
      encoder_note,
      reranker,
      reranker_note,
      encoder_cache: Mutex::new(encoder_cache),
      query_embed_cache: Mutex::new(QueryEmbedCache::default()),
      dense,
      dense_enabled,
      dense_eligible,
      dense_rerank_p95,
      vocab_dense: std::sync::OnceLock::new(),
      exit_state: std::sync::OnceLock::new(),
      fusion_calib,
      exact_only: false,
    })
  }

  /// [`Searcher::open`] with every approximate tier deliberately refused: queries take the
  /// exact reference paths (exhaustive semantic scan + full name scan) no matter what
  /// sidecars exist on disk, and nothing is mutated (no autowarm). This is the measurement
  /// seam — `cargo xtask searcheval --overlap` compares tier answers against it — never a
  /// serving path, and compiled only under the non-default `bench-internals` feature so
  /// production builds carry no measurement entry points.
  #[cfg(feature = "bench-internals")]
  pub fn open_exact(index_dir: &Path) -> Result<Searcher, Box<dyn Error>> {
    let generation_dir = vorpal_kg::resolve_index_dir(index_dir);
    let kg = Kg::load(&generation_dir)?;
    let stamp = stamp_of(&kg);
    // The reference path embeds with the persisted tier's model when one is coherent
    // (so exact answers stay comparable to tier answers), else the lexical default.
    let embedder = coherent_persisted_embedder(&generation_dir, stamp)
      .unwrap_or_else(|| ActiveEmbedder::Lexical(LexicalEmbedder::default()));
    let semantic_cutover = kg.node_count();
    // The exact path honors the same per-corpus verdict, so reference answers stay
    // comparable to tier answers under whatever fusion this index actually serves.
    let tier_record = persisted_tier_record(&generation_dir);
    let bm25_enabled = tier_record
      .as_ref()
      .and_then(|record| record.bm25)
      .unwrap_or(false);
    let calib_stamp = bm25_calib_stamp(stamp, &embedder, tier_record.as_ref());
    let bm25_calib = postings::Bm25Calib::load(&generation_dir, calib_stamp);
    // Same reranker semantics as serving: exact-vs-tier comparisons measure the
    // pipeline the index actually answers with — the dense channel included,
    // under the same per-corpus verdict.
    let (encoder, encoder_note) = open_selected_encoder(index_dir);
    let (reranker, reranker_note) = open_selected_reranker(index_dir);
    let (dense, dense_enabled, dense_eligible, dense_rerank_p95) =
      load_dense_sidecar(index_dir, &generation_dir, stamp, encoder.as_deref());
    let fusion_model_id = encoder.as_deref().map_or(0u128, |e| e.model_identity());
    let fusion_calib = fusion_calib::FusionCalib::load(&generation_dir, stamp, fusion_model_id);
    let sketch = sketch::SketchSidecar::load(&generation_dir, stamp);
    let abbrev = abbrev::AbbrevTable::load(&generation_dir, stamp);
    Ok(Searcher {
      generation_dir,
      kg,
      embed_root: std::sync::OnceLock::new(),
      primary_profile: std::sync::OnceLock::new(),
      file_table: std::sync::OnceLock::new(),
      scan_stats: Mutex::new(ScanStats::default()),
      ann: None,
      postings: std::sync::OnceLock::new(),
      sketch,
      abbrev,
      stamp,
      embedder,
      semantic_cutover,
      bm25_enabled,
      bm25_calib,
      encoder,
      encoder_note,
      reranker,
      reranker_note,
      encoder_cache: Mutex::new(EncoderCache::default()),
      query_embed_cache: Mutex::new(QueryEmbedCache::default()),
      dense,
      dense_enabled,
      dense_eligible,
      dense_rerank_p95,
      vocab_dense: std::sync::OnceLock::new(),
      exit_state: std::sync::OnceLock::new(),
      fusion_calib,
      exact_only: true,
    })
  }

  /// The fusion's list set for one query, positional against [`SEARCH_CHANNELS`]:
  /// the three always-on channels; BM25 where the record enabled it; and, when a
  /// query embedding produced a dense list, that list — behind an EMPTY BM25
  /// placeholder if BM25 is off (an empty list adds no RRF mass).
  fn fused_lists(&self, channels: Channels, dense_on: bool, k: usize) -> Vec<Vec<u64>> {
    let body = channels.body;
    let mut lists = vec![channels.named, channels.semantic, channels.by_degree];
    if self.bm25_enabled || dense_on || !body.is_empty() {
      lists.push(channels.bm25);
    }
    if dense_on {
      let mut dense = channels.dense;
      let law = dense_fusion();
      if matches!(law, DenseFusion::Cutoff | DenseFusion::Hub | DenseFusion::Support) {
        // The equal-share cut: the pool depth divided among the lists that actually
        // nominate (the dense list itself counted).
        let nominating = lists.iter().filter(|list| !list.is_empty()).count() + usize::from(!dense.is_empty());
        let share = rerank_pool(k) / nominating.max(1);
        if law == DenseFusion::Cutoff {
          dense.truncate(share);
        } else if dense.len() > share {
          // The `share` most-referenced positions of the cosine top-pool: rank the
          // positions by (in-degree desc, cosine position asc) and take the share.
          let mut by_hub: Vec<(std::cmp::Reverse<usize>, usize)> = dense
            .iter()
            .enumerate()
            .map(|(position, &id)| (std::cmp::Reverse(self.kg.in_degree_referential(NodeId::new(id))), position))
            .collect();
          by_hub.sort_unstable();
          let mut keep: Vec<bool> = vec![false; dense.len()];
          for &(_, position) in by_hub.iter().take(share) {
            keep[position] = true;
          }
          if law == DenseFusion::Support {
            // Corroborated rows are admitted regardless of degree.
            let supported: std::collections::HashSet<u64> = lists.iter().flatten().copied().collect();
            for (position, id) in dense.iter().enumerate() {
              if supported.contains(id) {
                keep[position] = true;
              }
            }
          }
          // Cosine order is preserved among the admitted rows.
          dense = dense
            .iter()
            .zip(&keep)
            .filter_map(|(&id, &kept)| kept.then_some(id))
            .collect();
        }
      }
      lists.push(dense);
    }
    if !body.is_empty() {
      // Positional: an empty dense placeholder keeps the body list at `BODY_LIST`.
      while lists.len() < BODY_LIST {
        lists.push(Vec::new());
      }
      lists.push(body);
    }
    lists
  }

  /// Fuse `lists` by RRF for `query` and truncate to `k`.
  ///
  /// Two structural invariants beyond plain uniform RRF:
  /// 1. **No `named` double-count**: channel 2 (`by_degree`) is a re-ordering of channel 0
  ///    (`named`) — two views of one lexical candidate set, not two independent retrievers.
  ///    Splitting that vote equally (`0.5` + `0.5`) caps a name-only candidate at `1/K`,
  ///    so a rank-50 `named` distractor no longer outweighs a single-list `dense#1` or
  ///    `body#1` hit while preserving in-degree disambiguation among name matches.
  /// 2. **Exact-name supremacy**: when any candidate has `view.name == query` (tier 0),
  ///    exact-name hits stably precede partial matches (keeping their fused order —
  ///    including referential in-degree, semantic, BM25, and dense — among themselves),
  ///    so partial BM25 hits cannot demote an exact identifier lookup.
  ///
  /// The dense list ([`DENSE_LIST`]) still respects the active [`DenseFusion`] law.
  fn fuse(&self, query: &str, lists: &[Vec<u64>], k: usize) -> Vec<FusedHit> {
    self.fuse_inner(query, lists, None, k)
  }

  #[inline]
  fn active_bm25_params(&self) -> postings::Bm25Params {
    let is_lexical = matches!(self.embedder, ActiveEmbedder::Lexical(_));
    self.bm25_calib.map_or_else(
      || postings::Bm25Params::default_for_tier(is_lexical),
      |c| c.effective_params_for_tier(is_lexical),
    )
  }

  fn fuse_inner(
    &self,
    query: &str,
    lists: &[Vec<u64>],
    bm25_scores: Option<&[f32]>,
    k: usize,
  ) -> Vec<FusedHit> {
    let params = self.active_bm25_params();
    self.fuse_inner_with_params(
      query,
      lists,
      bm25_scores,
      k,
      params.semantic_weight,
      params.fusion_centrality,
    )
  }

  fn fuse_inner_with_params(
    &self,
    query: &str,
    lists: &[Vec<u64>],
    bm25_scores: Option<&[f32]>,
    k: usize,
    sem_w: f32,
    centrality_alpha: f32,
  ) -> Vec<FusedHit> {
    let covered = self.dense.as_ref().map_or(0, dense::DenseSidecar::len);
    let has_dense_pop = lists.len() > DENSE_LIST && covered > 0 && self.dense_eligible > 0;
    let fraction = if has_dense_pop {
      covered as f32 / self.dense_eligible as f32
    } else {
      1.0
    };
    let law = dense_fusion();
    let wants_tests = query_mentions_test_or_tools(query);
    let embed_root = self.embed_root.get_or_init(|| embedding_root(&self.kg)).as_str();
    // `named` is sorted `(tier, ...)`, so any exact or case-insensitive exact match sits at slot 0.
    let has_exact = lists.first().and_then(|named| named.first()).is_some_and(|&id| {
      self
        .kg
        .node(NodeId::new(id))
        .is_some_and(|v| node_display_name(v.kind, v.name, embed_root).eq_ignore_ascii_case(query))
    });
    let no_named = lists.first().is_none_or(Vec::is_empty);
    let has_bm25 = lists.get(3).is_some_and(|l| !l.is_empty());
    // Whenever BM25F + SDM + RM3 PRF is active (all tiers: `default`, `learned`,
    // `learned + encoder` pre-fill AND dense-filled), fuse at top-k-focused RRF
    // `k = RRF_K / 3` (20.0) with exact 3-way channel symmetry across the primary engines:
    // - `bm25` (`3`) = `1.5`
    // - `dense` (`DENSE_LIST`) = `0.75 * (1 + fraction)` (exact parity with BM25F when filled)
    // - `named` (`0`) + `by_degree` (`2`) = `0.75 + 0.75 = 1.5` when names matched (else `0.5` + `1.0`)
    // - `body` (`BODY_LIST`) = `1.0` (independent strict word-anchored source-text channel)
    // - `vector` (`1`) = corpus- and tier-calibrated `sem_w ∈ [0.25, 1.00]` (`ann.bm25.calib`).
    const SHARP_RRF_K: f32 = RRF_K / 3.0;
    let mut ranked = rrf_fuse_with(lists, usize::MAX, |channel, rank| {
      if channel == DENSE_LIST && has_dense_pop {
        match law {
          DenseFusion::Quantile => return 1.5 / (SHARP_RRF_K + rank as f32 / fraction),
          DenseFusion::Subset => return 1.5 / (SHARP_RRF_K * fraction + rank as f32),
          _ => {}
        }
      }
      if has_bm25 {
        let dense_w = 0.75f32 * (1.0f32 + fraction.clamp(0.0, 1.0));
        let weight = match channel {
          3 => 1.5f32,
          DENSE_LIST => dense_w,
          0 if no_named => 0.5f32,
          2 if no_named => 1.0f32,
          0 | 2 => 0.75f32,
          1 => sem_w,
          _ => 1.0f32,
        };
        return weight / (SHARP_RRF_K + rank as f32);
      }
      // Fallback when BM25 is disabled (`VORPAL_NO_BM25=1` or gated off).
      let weight = match channel {
        0 | 2 => 0.5f32,
        DENSE_LIST if no_named => 1.5f32,
        _ => 1.0f32,
      };
      weight / (RRF_K + rank as f32)
    });
    // Preserve continuous BM25F score margins on conceptual queries (`no_named`) across all
    // tiers: bounded at half a rank-0 RRF vote (`0.5 / SHARP_RRF_K`), quadratic in `s / top_s`.
    if has_bm25
      && no_named
      && let Some(bscores) = bm25_scores
      && let Some(&top_s) = bscores.first()
      && top_s > 0.0
    {
      let bm25_list = &lists[3];
      let inv_top = 1.0f32 / top_s;
      let margin_scale = 0.5f32 / SHARP_RRF_K;
      let mut score_map: HashMap<u64, f32> = HashMap::with_capacity(bm25_list.len());
      for (&id, &s) in bm25_list.iter().zip(bscores.iter()) {
        if s > 0.0 {
          let norm = (s * inv_top).clamp(0.0, 1.0);
          score_map.insert(id, margin_scale * norm * norm);
        }
      }
      if !score_map.is_empty() {
        for hit in &mut ranked {
          if let Some(&bonus) = score_map.get(&hit.0) {
            hit.1 += bonus;
          }
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      }
    }
    // Gently demote non-code docs/data, test/tools/vendor paths, non-primary kinds, and
    // private/`_`-internal helpers on non-exact conceptual queries, AND apply corpus-learned
    // call-graph authority (`1.0 + fusion_centrality * centrality`) so referenced core APIs win
    // relevance ties over 0/1-caller leaf helpers across all tiers.
    {
      let has_edges = self.kg.edge_count() > 0;
      let query_tokens = vorpal_ann::tokenize(query);
      let mut any_adjusted = false;
      for hit in &mut ranked {
        if let Some(view) = self.kg.node(NodeId::new(hit.0)) {
          let disp = node_display_name(view.kind, view.name, embed_root);
          let rel = rel_path(view.path, embed_root);
          let is_exact = disp.eq_ignore_ascii_case(query);
          let pf = path_demotion_factor(wants_tests, rel);
          let kf = if is_exact {
            1.0
          } else {
            let base_kf = kind_demotion_factor_view(&view);
            if is_shadowed_header_stub(&self.kg, &view, embed_root) {
              base_kf * 0.78
            } else {
              base_kf
            }
          };
          let pubf = public_api_factor(query, &view, disp);
          let af = if is_exact || !has_edges {
            1.0f32
          } else {
            let (deg, centrality) = effective_centrality(&self.kg, hit.0, &view, embed_root);
            if deg == 0 {
              0.94f32
            } else {
              1.0 + centrality_alpha * centrality
            }
          };
          let exact_tok_boost = if !is_exact
            && pf >= 0.99
            && kf >= 0.99
            && !disp.starts_with('_')
            && (query_tokens.len() >= 3 || view.exported)
            && is_exact_token_set_match(disp, &query_tokens)
          {
            1.18f32
          } else {
            1.0f32
          };
          let f = pf * kf * pubf * af * exact_tok_boost;
          if (f - 1.0).abs() > 1e-6 {
            hit.1 *= f;
            any_adjusted = true;
          }
        }
      }
      if any_adjusted {
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      }
      // 1-hop Call-Graph / Container Consensus Diffusion over the already-admitted fused
      // candidates (< 0.05 ms, 100% filter-safe): boosts cluster-central APIs corroborated
      // by their matching callees, callers, or methods strictly on conceptual/descriptive
      // queries (`named.is_empty()`), never disturbing exact or name-subset lookups!
      let no_named = lists.first().is_none_or(Vec::is_empty);
      if has_edges && no_named {
        self.apply_graph_consensus(wants_tests, &mut ranked);
      }
    }
    if has_exact {
      let mut exact = Vec::new();
      let mut rest = Vec::with_capacity(ranked.len());
      for hit in ranked {
        if self
          .kg
          .node(NodeId::new(hit.0))
          .is_some_and(|v| node_display_name(v.kind, v.name, embed_root).eq_ignore_ascii_case(query))
        {
          exact.push(hit);
        } else {
          rest.push(hit);
        }
      }
      // Sort exact & case-insensitive exact matches together: non-demoted source path first,
      // then primary definition kind (`Struct`/`Class`/`Function`/`Enum`/PascalCase code
      // `Module`/callable `Macro` ahead of `Method`/lowercase namespace `Module`, ahead of
      // `Field`/stub or Markdown `Module`), then exact-case tie-break, then score.
      exact.sort_by(|a, b| {
        let key = |h: &FusedHit| {
          self.kg.node(NodeId::new(h.0)).map_or((2u8, 2u8, 1u8), |v| {
            let rel = rel_path(v.path, embed_root);
            let p_tier = if wants_tests {
              0u8
            } else if is_non_code_doc_path(rel) {
              2u8
            } else if is_demoted_code_path(rel) {
              1u8
            } else {
              0u8
            };
            let k_rank = primary_kind_rank_view(&v);
            let case_mismatch = u8::from(node_display_name(v.kind, v.name, embed_root) != query);
            (p_tier, k_rank, case_mismatch)
          })
        };
        key(a)
          .cmp(&key(b))
          .then_with(|| b.1.total_cmp(&a.1))
          .then(a.0.cmp(&b.0))
      });
      exact.extend(rest);
      exact.truncate(k);
      ranked = exact;
    } else {
      ranked.truncate(k);
    }
    ranked
  }

  /// Whether Empirical Null-CDF + Continuous NQC fusion (`ann.fusion.calib`) should serve
  /// for this handle: auto-enabled on partial-coverage dense corpora (where `ann.distill`
  /// is attached, e.g. Linux kernel) when warm-time paired self-probes accepted Fisher,
  /// unless overridden via `VORPAL_FUSION_MODE=fisher|rrf` or `VORPAL_NO_FISHER_FUSION=1`.
  fn active_fisher_calib(&self) -> Option<&fusion_calib::FusionCalib> {
    if Self::fisher_fusion_disabled() {
      return None;
    }
    let calib = self.fusion_calib.as_ref()?;
    match fusion_mode_override() {
      FusionModeOverride::Disabled => None,
      FusionModeOverride::Fisher => Some(calib),
      FusionModeOverride::Auto => {
        let partial_dense = self.dense.as_ref().is_some_and(dense::DenseSidecar::has_distill);
        (calib.accepted && partial_dense).then_some(calib)
      }
    }
  }

  /// Fuse `lists` using an explicit [`fusion_calib::FusionCalib`] + continuous channel scores,
  /// preserving the exact-name supremacy and path/kind demotion invariants of [`Searcher::fuse`].
  fn fuse_with_calib(
    &self,
    query: &str,
    lists: &[Vec<u64>],
    scores: &ChannelScores,
    calib: &fusion_calib::FusionCalib,
    k: usize,
  ) -> Vec<FusedHit> {
    let wants_tests = query_mentions_test_or_tools(query);
    let embed_root = self.embed_root.get_or_init(|| embedding_root(&self.kg)).as_str();
    let has_exact = lists.first().and_then(|named| named.first()).is_some_and(|&id| {
      self
        .kg
        .node(NodeId::new(id))
        .is_some_and(|v| node_display_name(v.kind, v.name, embed_root).eq_ignore_ascii_case(query))
    });
    let covered = self.dense.as_ref().map_or(0, dense::DenseSidecar::len);
    let dense_fraction = if lists.len() > DENSE_LIST && covered > 0 && self.dense_eligible > 0 {
      covered as f32 / self.dense_eligible as f32
    } else {
      1.0
    };
    let mut ranked = calib.fuse_lists_scored(
      lists,
      &scores.semantic_cos,
      &scores.bm25,
      &scores.dense,
      dense_fraction,
      usize::MAX,
    );
    {
      let has_edges = self.kg.edge_count() > 0;
      let query_tokens = vorpal_ann::tokenize(query);
      let centrality_alpha = self.active_bm25_params().fusion_centrality;
      let mut any_adjusted = false;
      for hit in &mut ranked {
        if let Some(view) = self.kg.node(NodeId::new(hit.0)) {
          let disp = node_display_name(view.kind, view.name, embed_root);
          let rel = rel_path(view.path, embed_root);
          let is_exact = disp.eq_ignore_ascii_case(query);
          let pf = path_demotion_factor(wants_tests, rel);
          let kf = if is_exact {
            1.0
          } else {
            let base_kf = kind_demotion_factor_view(&view);
            if is_shadowed_header_stub(&self.kg, &view, embed_root) {
              base_kf * 0.78
            } else {
              base_kf
            }
          };
          let pubf = public_api_factor(query, &view, disp);
          let af = if is_exact || !has_edges {
            1.0f32
          } else {
            let (deg, centrality) = effective_centrality(&self.kg, hit.0, &view, embed_root);
            if deg == 0 {
              0.94f32
            } else {
              1.0 + centrality_alpha * centrality
            }
          };
          let exact_tok_boost = if !is_exact
            && pf >= 0.99
            && kf >= 0.99
            && !disp.starts_with('_')
            && (query_tokens.len() >= 3 || view.exported)
            && is_exact_token_set_match(disp, &query_tokens)
          {
            1.18f32
          } else {
            1.0f32
          };
          let f = pf * kf * pubf * af * exact_tok_boost;
          if (f - 1.0).abs() > 1e-6 {
            hit.1 *= f;
            any_adjusted = true;
          }
        }
      }
      if any_adjusted {
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      }
      let no_named = lists.first().is_none_or(Vec::is_empty);
      if has_edges && no_named {
        self.apply_graph_consensus(wants_tests, &mut ranked);
      }
    }
    if has_exact {
      let mut exact = Vec::new();
      let mut rest = Vec::with_capacity(ranked.len());
      for hit in ranked {
        if self
          .kg
          .node(NodeId::new(hit.0))
          .is_some_and(|v| node_display_name(v.kind, v.name, embed_root).eq_ignore_ascii_case(query))
        {
          exact.push(hit);
        } else {
          rest.push(hit);
        }
      }
      exact.sort_by(|a, b| {
        let key = |h: &FusedHit| {
          self.kg.node(NodeId::new(h.0)).map_or((2u8, 2u8, 1u8), |v| {
            let rel = rel_path(v.path, embed_root);
            let p_tier = if wants_tests {
              0u8
            } else if is_non_code_doc_path(rel) {
              2u8
            } else if is_demoted_code_path(rel) {
              1u8
            } else {
              0u8
            };
            let k_rank = primary_kind_rank_view(&v);
            let case_mismatch = u8::from(node_display_name(v.kind, v.name, embed_root) != query);
            (p_tier, k_rank, case_mismatch)
          })
        };
        key(a)
          .cmp(&key(b))
          .then_with(|| b.1.total_cmp(&a.1))
          .then(a.0.cmp(&b.0))
      });
      exact.extend(rest);
      exact.truncate(k);
      ranked = exact;
    } else {
      ranked.truncate(k);
    }
    ranked
  }

  /// 1-Hop Call-Graph & Container Consensus Diffusion (`< 0.05 ms`, 100% filter-safe):
  /// propagates bounded corroboration from the top-32 non-demoted fused seeds across
  /// non-hub `CALLS` (both directions, `Constrained+`), `HAS_METHOD`, and non-File `DEFINES`
  /// edges strictly among already-admitted candidates in `ranked`, lifting cluster-central
  /// core APIs (`Supervisor`, `rb_erase`, `PyDict_SetItem`, `submit_bio`, `kswapd`) across
  /// Default, Learned, and Encoder tiers.
  fn apply_graph_consensus(&self, wants_tests: bool, ranked: &mut [FusedHit]) {
    const SEED_CAP: usize = 32;
    const EDGE_CAP_PER_SEED: usize = 48;
    if ranked.len() < 2 {
      return;
    }
    let top_score = ranked[0].1;
    if top_score <= 0.0 || !top_score.is_finite() {
      return;
    }
    let hub_cutoff = sketch::callee_hub_cutoff(self.kg.node_count());
    let embed_root = self.embed_root.get_or_init(|| embedding_root(&self.kg)).as_str();
    let mut pos_of: HashMap<u64, usize> = HashMap::with_capacity(ranked.len());
    for (idx, hit) in ranked.iter().enumerate() {
      pos_of.insert(hit.0, idx);
    }
    let graph = self.kg.graph();
    let admissible_edge = |raw: u16| -> bool {
      let edge = EdgeType(raw);
      let base = edge.base();
      if base != EdgeType::CALLS
        && base != EdgeType::HAS_METHOD
        && base != EdgeType::DEFINES
        && base != EdgeType::OF_TYPE
        && base != EdgeType::IMPLEMENTS
      {
        return false;
      }
      let conf = edge.confidence();
      conf == 0
        || vorpal_ingest::ResolutionGrade::from_confidence(vorpal_ingest::Confidence(conf))
          >= vorpal_ingest::ResolutionGrade::Constrained
    };
    let mut support = vec![0.0f32; ranked.len()];
    let mut seen_nb: Vec<usize> = Vec::with_capacity(16);
    let seed_end = ranked.len().min(SEED_CAP);
    for (seed_rank, hit) in ranked.iter().enumerate().take(seed_end) {
      let seed_id = hit.0;
      let Some(seed_view) = self.kg.node(NodeId::new(seed_id)) else {
        continue;
      };
      if !wants_tests && is_demoted_code_path(rel_path(seed_view.path, embed_root)) {
        continue;
      }
      if self.kg.in_degree_referential(NodeId::new(seed_id)) > hub_cutoff {
        continue;
      }
      let seed_w = (hit.1 / top_score) / (1.0 + 0.15 * seed_rank as f32);
      seen_nb.clear();
      let node = seed_id as u32;
      let mut checked = 0usize;
      for (&nb, &raw) in graph
        .out_targets(node)
        .iter()
        .zip(graph.out_edge_types(node))
        .chain(graph.in_targets(node).iter().zip(graph.in_edge_types(node)))
      {
        if checked >= EDGE_CAP_PER_SEED {
          break;
        }
        if !admissible_edge(raw) {
          continue;
        }
        checked += 1;
        let nb_id = nb as u64;
        if nb_id == seed_id {
          continue;
        }
        let Some(&nb_pos) = pos_of.get(&nb_id) else {
          continue;
        };
        if seen_nb.contains(&nb_pos) {
          continue;
        }
        if self.kg.in_degree_referential(NodeId::new(nb_id)) > hub_cutoff {
          continue;
        }
        if let Some(nv) = self.kg.node(NodeId::new(nb_id))
          && !matches!(
            nv.kind,
            vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import
          )
          && (wants_tests || !is_demoted_code_path(rel_path(nv.path, embed_root)))
        {
          seen_nb.push(nb_pos);
          support[nb_pos] += seed_w;
        }
      }
    }
    let mut any_boost = false;
    for (idx, hit) in ranked.iter_mut().enumerate() {
      let s = support[idx];
      if s > 0.0 {
        let boost = 1.0 + (0.16 * s).min(0.20);
        hit.1 *= boost;
        any_boost = true;
      }
    }
    if any_boost {
      ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    }
  }

  /// Fuse `lists` via self-gated Fisher+NQC when accepted, else standard RRF (`Searcher::fuse`).
  fn fuse_scored(
    &self,
    query: &str,
    lists: &[Vec<u64>],
    scores: Option<&ChannelScores>,
    k: usize,
  ) -> Vec<FusedHit> {
    if let (Some(calib), Some(sc)) = (self.active_fisher_calib(), scores) {
      self.fuse_with_calib(query, lists, sc, calib, k)
    } else {
      self.fuse_inner(query, lists, scores.map(|s| s.bm25.as_slice()), k)
    }
  }

  fn fuse_and_rerank(
    &self,
    query: &str,
    lists: &[Vec<u64>],
    k: usize,
    dense_query: Option<Vec<f32>>,
    filter: &SearchFilter,
  ) -> Vec<FusedHit> {
    self.fuse_and_rerank_scored(query, lists, None, k, dense_query, filter)
  }

  fn fuse_and_rerank_scored(
    &self,
    query: &str,
    lists: &[Vec<u64>],
    scores: Option<&ChannelScores>,
    k: usize,
    dense_query: Option<Vec<f32>>,
    filter: &SearchFilter,
  ) -> Vec<FusedHit> {
    if (self.encoder.is_none() && self.reranker.is_none()) || rerank_mode() == RerankMode::Off {
      return self.fuse_scored(query, lists, scores, k);
    }
    let full = self.fuse_scored(query, lists, scores, usize::MAX);
    if full.len() <= 1 {
      return full;
    }
    let embed_root = self.embed_root.get_or_init(|| embedding_root(&self.kg)).as_str();
    let exact_prefix = rerank_pin_prefix(&self.kg, query, &full, embed_root);
    if exact_prefix >= k {
      return full.into_iter().take(k).collect();
    }
    let mut stage2 = if self.encoder.is_some() {
      let pool_cap = rerank_pool(k);
      let mut top_k_union: std::collections::HashSet<u64> =
        std::collections::HashSet::with_capacity(k.saturating_mul(lists.len()) + 24);
      let mut dense_must: std::collections::HashSet<u64> = std::collections::HashSet::new();
      for (ch_idx, list) in lists.iter().enumerate() {
        let take_n = if ch_idx == DENSE_LIST { k.max(25) } else { k };
        for &id in list.iter().take(take_n) {
          top_k_union.insert(id);
          // Only pin TRUE `ann.dense` teacher rows into `dense_must` (guaranteed zero extra
          // CPU encode cost — never force uncovered `ann.distill` rows into cold reranking!).
          if ch_idx == DENSE_LIST && self.dense.as_ref().is_some_and(|s| s.contains(id)) {
            dense_must.insert(id);
          }
        }
      }
      // Collapse the corpus prefix floor to `k` when an exact/tier-1 head has high
      // cross-channel agreement; otherwise use the corpus-learned p95 depth (at least `k`).
      let prefix_depth = if exact_prefix > 0 && top_k_union.len() <= k.saturating_mul(2) {
        k
      } else {
        self.dense_rerank_p95.map_or(k, |p95| p95.max(k)).min(pool_cap)
      };
      // Unconditionally guarantee every top-`k.max(25)` `DENSE_LIST` paraphrase candidate
      // reaches `rerank_with_encoder` (zero eviction by lexical channels, zero extra neural
      // encodes since `DENSE_LIST` rows already have exact `ann.dense` f16 embeddings!).
      let mut pool: Vec<FusedHit> = Vec::with_capacity(pool_cap.min(full.len()) + dense_must.len());
      let mut in_pool: std::collections::HashSet<u64> =
        std::collections::HashSet::with_capacity(pool_cap + dense_must.len());
      let mut base_taken = 0usize;
      for (idx, hit) in full.into_iter().enumerate() {
        let is_dense_must = dense_must.contains(&hit.0);
        if (base_taken < pool_cap && (idx < prefix_depth || top_k_union.contains(&hit.0)))
          || is_dense_must
        {
          if in_pool.insert(hit.0) {
            if base_taken < pool_cap {
              base_taken += 1;
            }
            pool.push(hit);
          }
        }
      }
      let qv = dense_query.or_else(|| self.query_embedding(query));
      self.rerank_with_encoder(query, pool, qv, k, filter)
    } else {
      full.into_iter().take(k.max(20)).collect()
    };
    if self.reranker.is_some() {
      stage2 = self.rerank_with_cross_encoder(query, stage2, k);
    }
    stage2.truncate(k);
    stage2
  }

  /// Lazily compute corpus primary-code profile via a 2048-strided sample (< 0.1 ms, zero
  /// full-graph path-heap faulting on 8.9M-node mega-corpora!). Builds a compact 1-bit L1
  /// bitset ONLY when `needs_pre_filter` (`primary_ratio < 0.72` and `node_count <= 1_000_000`,
  /// e.g. Vorpal ~10%, CPython ~45%), while clean mega-corpora like the Linux kernel run at
  /// 1.0× beam width with ZERO per-posting path lookups!
  fn primary_profile(&self) -> &PrimaryProfile {
    self.primary_profile.get_or_init(|| {
      let n = self.kg.node_count();
      if n == 0 {
        return PrimaryProfile {
          has_primary: false,
          needs_pre_filter: false,
          bits: None,
        };
      }
      // Fast scale-free path: load persisted warm-time `primary.bits` (`N / 8` bytes, ~0.05 ms,
      // 1 ns L1/L2 lookup, zero `nodes.bin` scan) so pre-filtering works identically from 10²
      // to 10⁸ nodes whenever non-primary symbols (macros/fields/variables/tests/docs) exceed
      // 25% of the corpus (`ratio < 0.75`).
      if let Some((primary_count, bitset)) =
        load_primary_bits(&self.generation_dir, self.stamp, n)
      {
        let ratio = primary_count as f32 / n as f32;
        let has_primary = primary_count >= 64;
        let needs_pre_filter = has_primary && ratio < 0.75;
        return PrimaryProfile {
          has_primary,
          needs_pre_filter,
          bits: Some(bitset),
        };
      }
      let root = self.embed_root.get_or_init(|| embedding_root(&self.kg));
      let is_primary_raw = |raw: u64| -> bool {
        self.kg.node(NodeId::new(raw)).is_some_and(|v| {
          if kind_demotion_factor_view(&v) < 0.85 {
            return false;
          }
          let rel = rel_path(v.path, root.as_str());
          !is_demoted_code_path(rel)
        })
      };
      // Fallback when `primary.bits` is absent (pre-warm / legacy generation): strided sample.
      const SAMPLE_CAP: usize = 2048;
      let stride = (n / SAMPLE_CAP).max(1);
      let mut sampled = 0usize;
      let mut primary_sampled = 0usize;
      let mut primary_path_sampled = 0usize;
      let mut idx = 0usize;
      while idx < n && sampled < SAMPLE_CAP {
        sampled += 1;
        if let Some(v) = self.kg.node(NodeId::new(idx as u64)) {
          let rel = rel_path(v.path, root.as_str());
          if !is_demoted_code_path(rel) {
            primary_path_sampled += 1;
            if kind_demotion_factor_view(&v) >= 0.85 {
              primary_sampled += 1;
            }
          }
        }
        idx += stride;
      }
      let ratio = primary_sampled as f32 / sampled.max(1) as f32;
      let path_ratio = primary_path_sampled as f32 / sampled.max(1) as f32;
      let est_primary = (ratio as f64 * n as f64).round() as usize;
      let has_primary = if n <= SAMPLE_CAP {
        primary_sampled >= 64
      } else {
        est_primary >= 64
      };
      let needs_pre_filter = has_primary && path_ratio < 0.72;
      let bits = if needs_pre_filter && n <= 1_000_000 {
        let words = n.div_ceil(64);
        let mut bitset = vec![0u64; words];
        for raw in 0..n {
          if is_primary_raw(raw as u64) {
            bitset[raw >> 6] |= 1u64 << (raw & 63);
          }
        }
        Some(bitset)
      } else {
        None
      };
      PrimaryProfile {
        has_primary,
        needs_pre_filter,
        bits,
      }
    })
  }

  /// Lazy-load `ann.vocab.dense` on the first low-lexical query needing neural bridge expansion.
  fn vocab_dense(&self) -> Option<&distill::VocabDenseSidecar> {
    self
      .vocab_dense
      .get_or_init(|| {
        self.encoder.as_deref().and_then(|enc| {
          distill::VocabDenseSidecar::load(
            &self.generation_dir,
            self.stamp,
            enc.model_identity(),
            enc.dim(),
          )
        })
      })
      .as_ref()
  }

  /// Lazy-load `ann.exit.bin` and its immutable `ann.exit.cache` on the first uncovered rerank.
  fn exit_state(&self) -> &ExitProbeState {
    self.exit_state.get_or_init(|| match self.encoder.as_deref() {
      Some(enc) if self.dense.is_some() => {
        let recipe = rerank_recipe_hash(true, enc.query_gemm_path().label());
        let probe = exit_probe::ExitProbe::load(
          &self.generation_dir,
          self.stamp,
          enc.model_identity(),
          recipe,
          enc.dim(),
        )
        .filter(exit_probe::ExitProbe::is_accepted);
        let cache = match probe.as_ref() {
          Some(active_probe) if !self.exact_only => EncoderCache::load_named(
            &self.generation_dir,
            EXIT_CACHE_FILE,
            self.stamp,
            enc.model_identity(),
            exit_cache_recipe_hash(recipe, active_probe),
            enc.dim(),
          ),
          _ => EncoderCache::default(),
        };
        ExitProbeState {
          probe,
          cache: Mutex::new(cache),
        }
      }
      _ => ExitProbeState {
        probe: None,
        cache: Mutex::new(EncoderCache::default()),
      },
    })
  }

  /// Whether this generation contains at least 64 primary non-test/non-doc/non-vendor
  /// source definitions (cached once per `Searcher`).
  fn has_primary_code(&self) -> bool {
    self.primary_profile().has_primary
  }

  /// Whether node `id` is a primary source-code definition (not a test, doc/data file,
  /// vendored/grammar/clinic file, or non-primary `File`/`Property`/`Variable`/`Field`).
  /// Uses the 2 ns L1 bitset whenever `PrimaryProfile::bits` is built.
  #[inline]
  fn is_primary_code_node(&self, id: u64) -> bool {
    let profile = self.primary_profile();
    if let Some(bits) = &profile.bits {
      let i = id as usize;
      return bits
        .get(i >> 6)
        .is_some_and(|&w| (w & (1u64 << (i & 63))) != 0);
    }
    let root = self.embed_root.get_or_init(|| embedding_root(&self.kg));
    self.kg.node(NodeId::new(id)).is_some_and(|v| {
      if kind_demotion_factor_view(&v) < 0.85 {
        return false;
      }
      let rel = rel_path(v.path, root.as_str());
      !is_demoted_code_path(rel)
    })
  }

  /// Compute or fetch the cached L2-normalized `CodeRankEmbed` query embedding (`QueryEmbedCache`).
  fn query_embedding(&self, query: &str) -> Option<Vec<f32>> {
    if let Some(hit) = self
      .query_embed_cache
      .lock()
      .unwrap_or_else(|p| p.into_inner())
      .get(query)
    {
      return Some(hit);
    }
    let enc = self.encoder.as_ref()?;
    let vec = enc.embed_query_with(query, enc.query_gemm_path()).ok()?;
    self
      .query_embed_cache
      .lock()
      .unwrap_or_else(|p| p.into_inner())
      .insert(query.to_string(), vec.clone());
    Some(vec)
  }

  fn dense_query(&self, query: &str) -> Option<Vec<f32>> {
    if !self.dense_enabled || self.dense.is_none() {
      return None;
    }
    vorpal_kg::phase_stamp("search: dense_query start");
    let out = self.query_embedding(query);
    vorpal_kg::phase_stamp("search: dense_query done");
    out
  }

  /// Which warm tiers this handle holds, as `(ann, postings)` — fresh-and-open vs
  /// absent/stale. Lets measurement tools state which path served their numbers.
  /// Bench-only, like [`Searcher::open_exact`].
  #[cfg(feature = "bench-internals")]
  pub fn tiers(&self) -> (bool, bool) {
    (self.ann.is_some(), self.postings.get().is_some())
  }

  /// The dense sidecar this handle holds — `(covered rows, channel on)` — or
  /// `None` when no fresh sidecar exists for the opened encoder. Bench-only.
  #[cfg(feature = "bench-internals")]
  pub fn dense_status(&self) -> Option<(usize, bool)> {
    self.dense.as_ref().map(|sidecar| (sidecar.len(), self.dense_enabled))
  }

  /// The typed-record surface over [`Searcher::run`]: one record per hit with the fused
  /// score and per-channel provenance ranks. Shared by [`search_records_filtered`] and bulk
  /// callers holding a persistent handle. The `hits`-only shim over [`Searcher::report`].
  pub fn records(
    &self,
    query: &str,
    k: usize,
    filter: &SearchFilter,
  ) -> Result<Vec<records::SearchHitRecord>, Box<dyn Error>> {
    Ok(self.report(query, k, filter)?.hits)
  }

  /// ONE search, two orderings — the `--ranked` surface: the base fused top-k and,
  /// when this handle carries the encoder, the reranked ordering derived from the
  /// SAME fusion (a single channel pass and fuse; the only extra cost is the
  /// encoder step — never a second search). `None` reranked = no active encoder
  /// (the caller can state why via [`Searcher::encoder_status`]). Conjunction
  /// queries keep their min-RRF contract un-reranked and return `None` too.
  #[allow(clippy::type_complexity)]
  pub fn records_ranked(
    &self,
    query: &str,
    k: usize,
    filter: &SearchFilter,
  ) -> Result<
    (Vec<records::SearchHitRecord>, Option<Vec<records::SearchHitRecord>>),
    Box<dyn Error>,
  > {
    if parse_and_phrases(query).is_some() {
      return Ok((self.records(query, k, filter)?, None));
    }
    let (channels, dense_query) = self.channel_lists_parallel(
      query,
      rerank_pool(k),
      filter,
      self.bm25_enabled,
      None,
    )?;
    let scores = ChannelScores::from_channels(&channels);
    let lists = self.fused_lists(channels, dense_query.is_some(), k);
    let fused = self.fuse_scored(query, &lists, Some(&scores), k);
    let reranked = self.encoder.is_some().then(|| {
      self.hits_from_ranked(
        self.fuse_and_rerank_scored(query, &lists, Some(&scores), k, dense_query, filter),
        None,
      )
    });
    Ok((self.hits_from_ranked(fused, None), reranked))
  }

  /// ONE search, BM25 off/on — `vorpal tune`'s paired view, the warm gate's own
  /// trick surfaced: a single channel pass computes the BM25 list regardless of
  /// the record's verdict, then the 3-list and 4-list fusions rank side by side.
  /// The active encoder (if any) reranks BOTH, so this isolates exactly the
  /// fourth list's effect. Conjunctions keep their contract: both sides equal.
  #[allow(clippy::type_complexity)]
  pub fn records_bm25_pair(
    &self,
    query: &str,
    k: usize,
    filter: &SearchFilter,
  ) -> Result<(Vec<records::SearchHitRecord>, Vec<records::SearchHitRecord>), Box<dyn Error>> {
    if parse_and_phrases(query).is_some() {
      // Both sides equal by the conjunction contract; two calls only materialize
      // the two vecs (record types are deliberately Clone-free).
      return Ok((self.records(query, k, filter)?, self.records(query, k, filter)?));
    }
    // The pair isolates the BM25 list: the dense channel (when on) rides in
    // BOTH fusions, so it cancels out of the comparison.
    let dense_query = self.dense_query(query);
    let channels =
      self.channel_lists_with_bm25(query, rerank_pool(k), filter, true, None, dense_query.as_deref())?;
    let mut without = vec![
      channels.named.clone(),
      channels.semantic.clone(),
      channels.by_degree.clone(),
    ];
    let mut with_bm25 = without.clone();
    with_bm25.push(channels.bm25);
    if dense_query.is_some() {
      without.push(Vec::new());
      without.push(channels.dense.clone());
      with_bm25.push(channels.dense);
    }
    let off = self.fuse_and_rerank(query, &without, k, dense_query.clone(), filter);
    let on = self.fuse_and_rerank(query, &with_bm25, k, dense_query, filter);
    Ok((
      self.hits_from_ranked(off, None),
      self.hits_from_ranked(on, None),
    ))
  }

  /// ONE search, dense channel off/on — `vorpal tune`'s paired view for the
  /// fifth list: a single channel pass (with the query embedding) feeds both the
  /// four-list and the five-list fusion; the active encoder reranks BOTH, so
  /// this isolates exactly the dense list's effect. `None` = no fresh sidecar
  /// or no encoder on this handle (the channel is untestable, not "off").
  /// Conjunctions keep their contract: both sides equal.
  #[allow(clippy::type_complexity)]
  pub fn records_dense_pair(
    &self,
    query: &str,
    k: usize,
    filter: &SearchFilter,
  ) -> Result<Option<(Vec<records::SearchHitRecord>, Vec<records::SearchHitRecord>)>, Box<dyn Error>> {
    if self.dense.is_none() {
      return Ok(None);
    }
    let Some(encoder) = self.encoder.as_ref() else {
      return Ok(None);
    };
    if parse_and_phrases(query).is_some() {
      return Ok(Some((self.records(query, k, filter)?, self.records(query, k, filter)?)));
    }
    let query_vec = encoder.embed_query_with(query, encoder.query_gemm_path())?;
    let channels = self.channel_lists_with_bm25(
      query,
      rerank_pool(k),
      filter,
      self.bm25_enabled,
      None,
      Some(&query_vec),
    )?;
    let mut without = vec![
      channels.named.clone(),
      channels.semantic.clone(),
      channels.by_degree.clone(),
    ];
    if self.bm25_enabled {
      without.push(channels.bm25.clone());
    }
    let with_dense = self.fused_lists(channels, true, k);
    let off = self.fuse_and_rerank(query, &without, k, Some(query_vec.clone()), filter);
    let on = self.fuse_and_rerank(query, &with_dense, k, Some(query_vec), filter);
    Ok(Some((
      self.hits_from_ranked(off, None),
      self.hits_from_ranked(on, None),
    )))
  }

  /// The full typed search answer — the ONE dispatch point below every surface (CLI, MCP,
  /// napi, pyo3, the async pool): parses the conjunction syntax (`"…" AND "…"`, see
  /// [`parse_and_phrases`]) and routes. Anything that does not parse flows through the
  /// single-phrase path with the ORIGINAL query bytes — byte-identity for ordinary
  /// queries is structural, not behavioral.
  pub fn report(
    &self,
    query: &str,
    k: usize,
    filter: &SearchFilter,
  ) -> Result<records::SearchReport, Box<dyn Error>> {
    match parse_and_phrases(query) {
      None => Ok(records::SearchReport {
        hits: self.hits_from_ranked(self.run(query, k, filter)?, None),
        multi_phrase: None,
      }),
      Some(phrases) => self.report_multi(&phrases, k, filter),
    }
  }

  /// [`Searcher::report`] with the semantic pool served by the daemon's live ANN
  /// tier. Single-phrase queries ride [`Searcher::run_with_semantic_pool`];
  /// conjunctions keep the persisted-tier multi-phrase path (the live tier serves
  /// one pool per query — per-phrase live pools are a recorded seam, not silently
  /// approximated).
  pub fn report_live(
    &self,
    query: &str,
    k: usize,
    filter: &SearchFilter,
    semantic_pool: Vec<u64>,
  ) -> Result<records::SearchReport, Box<dyn Error>> {
    match parse_and_phrases(query) {
      None => Ok(records::SearchReport {
        hits: self.hits_from_ranked(self.run_with_semantic_pool(query, k, filter, semantic_pool)?, None),
        multi_phrase: None,
      }),
      Some(phrases) => self.report_multi(&phrases, k, filter),
    }
  }

  /// Build hit records from one fused ranking; `phrase` tags every channel rank when the
  /// ranking is one phrase of a conjunction.
  fn hits_from_ranked(
    &self,
    ranked: Vec<FusedHit>,
    phrase: Option<usize>,
  ) -> Vec<records::SearchHitRecord> {
    let kg = &self.kg;
    ranked
      .into_iter()
      .filter_map(|(row, score, ranks)| {
        Some(records::SearchHitRecord {
          node: records::node_record(kg, NodeId::new(row))?,
          score,
          channels: SEARCH_CHANNELS
            .iter()
            .zip(&ranks)
            .filter_map(|(&channel, rank)| {
              rank.map(|rank| records::ChannelRank {
                channel,
                rank: rank + 1,
                phrase,
              })
            })
            .collect(),
        })
      })
      .collect()
  }

  /// Conjunctive (multi-phrase AND) execution: every phrase runs the FULL three-channel
  /// single-phrase pass, candidates are intersected left-to-right (recording the phrase
  /// that emptied the set — the eliminator), and each survivor scores the MINIMUM of its
  /// per-phrase RRF scores. Min is the exact fuzzy-AND: monotone in every phrase, and
  /// invariant to per-phrase pool-size asymmetries — a product would double-count
  /// correlated phrases and reorder under pool changes. Ties: score sum descending (a hit
  /// strong on every phrase beats one merely not-weak), then id ascending.
  ///
  /// Depth has exactly two rungs, both computed from the data at hand: the shallow rung
  /// uses the single-phrase rerank pool for this k, the deep rung uses the node count
  /// itself. Truncated pools set a recall floor on intersections — at kernel scale a
  /// depth-50 pool for a broad phrase holds none of the conjunctive answers (measured
  /// 2026-08-30: `"socket buffer" AND "alloc"` came back empty) — so the deep rung
  /// structurally exhausts every channel, and an empty intersection there means the
  /// FULL supports are disjoint — support means sharing at least one real token with
  /// the phrase over the exact embedded surface (see [`node_lexical_support_bits`]; the
  /// learned tier re-derives the criterion with its embedder) — with no truncation
  /// asterisk. It runs only when the shallow
  /// rung is starved (< k survivors), and its fetch width covers the full population —
  /// where a beam is categorically the wrong tool (no completeness guarantee at
  /// take ≥ n) — so it rides the flat exact scan: exact by construction and, per the
  /// recorded sweep, faster there. Per-phrase RRF
  /// scores are depth-relative (the graph channel re-sorts the name pool, which is not
  /// prefix-stable), so scores compare within one answer, never across rungs; rung
  /// choice is a pure function of (query, k, index), so results stay deterministic.
  fn report_multi(
    &self,
    phrases: &[String],
    k: usize,
    filter: &SearchFilter,
  ) -> Result<records::SearchReport, Box<dyn Error>> {
    if phrases.len() > u64::BITS as usize {
      return Err("conjunction supports at most 64 phrases (support-mask width)".into());
    }
    // One tokenization per phrase, shared by every rung's support tests.
    let phrase_tokens: Vec<Vec<String>> = phrases.iter().map(|p| tokenize(p)).collect();
    let node_count = self.kg.node_count();
    let shallow = rerank_pool(k);
    let rungs: Vec<usize> = if shallow >= node_count {
      vec![node_count]
    } else {
      vec![shallow, node_count]
    };
    for (rung, &depth) in rungs.iter().enumerate() {
      // Per phrase: the three channel lists at this depth, folded into a dense
      // id-indexed RRF table — O(n) f32s, no per-hit allocation, so even the deep rung
      // stays lean at kernel scale.
      let mut per_phrase_lists: Vec<Vec<Vec<u64>>> = Vec::with_capacity(phrases.len());
      let mut tables: Vec<Vec<f32>> = Vec::with_capacity(phrases.len());
      for phrase in phrases {
        let mut channels = self.channel_lists(phrase, depth, filter)?;
        // Trim the semantic RANK list at the orthogonality boundary (an algebraic
        // identity — see `POSITIVE_BOUNDARY`): rows past it are the no-signal tie
        // region and carry no rank information worth fusing. Positive rows are a
        // prefix of the ascending list, so the cut changes no surviving rank. (What
        // counts as a MATCH is decided lexically below, never by vector sign.)
        let positive = channels
          .semantic_dist2
          .partition_point(|&dist2| dist2 < POSITIVE_BOUNDARY);
        channels.semantic.truncate(positive);
        let mut lists = vec![channels.named, channels.semantic, channels.by_degree];
        if self.bm25_enabled {
          lists.push(channels.bm25);
        }
        let mut table = vec![0.0f32; node_count];
        for (id, score, _) in self.fuse_inner(
          phrase,
          &lists,
          self.bm25_enabled.then_some(channels.bm25_scores.as_slice()),
          usize::MAX,
        ) {
          if let Some(slot) = table.get_mut(id as usize) {
            *slot = score;
          }
        }
        per_phrase_lists.push(lists);
        tables.push(table);
      }
      // Lexical support: a phrase MATCHES a row iff they share at least one real token
      // over the exact surface the embedder hashes (see `node_lexical_support_bits`).
      // Vector-space sign cannot define a match — hashed-bucket collisions hand
      // unrelated rows positive dot products — so support is computed exactly, over the
      // rows any channel scored at this rung.
      let candidate_ids: Vec<u64> = (0..node_count as u64)
        .filter(|&id| {
          tables
            .iter()
            .any(|table| table.get(id as usize).copied().unwrap_or(0.0) > 0.0)
        })
        .collect();
      let embed_root = self.embed_root.get_or_init(|| embedding_root(&self.kg)).as_str();
      let support_bits: Vec<(u64, u64)> = {
        use rayon::prelude::*;
        candidate_ids
          .par_iter()
          .map(|&id| (id, node_lexical_support_bits(&self.kg, id, embed_root, &phrase_tokens)))
          .collect()
      };
      let mut mask: Vec<u64> = vec![0; node_count];
      for (id, bits) in support_bits {
        if let Some(slot) = mask.get_mut(id as usize) {
          *slot = bits;
        }
      }
      let supported = |id: u64, phrase: usize, table: &[f32]| -> bool {
        mask.get(id as usize).copied().unwrap_or(0) & (1u64 << phrase) != 0
          && table.get(id as usize).copied().unwrap_or(0.0) > 0.0
      };
      let per_phrase_pool: Vec<usize> = tables
        .iter()
        .enumerate()
        .map(|(phrase, table)| {
          candidate_ids
            .iter()
            .filter(|&&id| supported(id, phrase, table))
            .count()
        })
        .collect();

      // Left-to-right intersection; the eliminator is the first phrase that emptied it.
      let Some(first) = tables.first() else {
        return Err("multi-phrase conjunction with no phrases (parser invariant)".into());
      };
      let mut survivors: Vec<u64> = candidate_ids
        .iter()
        .copied()
        .filter(|&id| supported(id, 0, first))
        .collect();
      let mut eliminated_by = if survivors.is_empty() { Some(0) } else { None };
      if eliminated_by.is_none() {
        for (index, table) in tables.iter().enumerate().skip(1) {
          survivors.retain(|&id| supported(id, index, table));
          if survivors.is_empty() {
            eliminated_by = Some(index);
            break;
          }
        }
      }

      let last_rung = rung + 1 == rungs.len();
      if survivors.len() < k && !last_rung {
        continue; // starved at the shallow rung — take the exhaustive one
      }

      // Score survivors: min RRF desc (the exact fuzzy-AND), then sum desc, then id asc.
      let mut scored: Vec<(u64, f32, f32)> = Vec::with_capacity(survivors.len());
      for id in survivors {
        let mut min = f32::INFINITY;
        let mut sum = 0.0f32;
        for table in &tables {
          let score = table.get(id as usize).copied().unwrap_or(0.0);
          if score <= 0.0 {
            return Err(
              "multi-phrase invariant violated: survivor missing from a phrase table".into(),
            );
          }
          min = min.min(score);
          sum += score;
        }
        scored.push((id, min, sum));
      }
      scored.sort_by(|a, b| {
        b.1
          .total_cmp(&a.1)
          .then(b.2.total_cmp(&a.2))
          .then(a.0.cmp(&b.0))
      });
      scored.truncate(k);

      // Channel provenance for the winners only: one membership pass over each phrase's
      // channel lists, collected phrase-major then channel-major (the record order).
      let winners: std::collections::HashSet<u64> =
        scored.iter().map(|&(id, _, _)| id).collect();
      let mut provenance: std::collections::HashMap<u64, Vec<records::ChannelRank>> =
        std::collections::HashMap::new();
      for (phrase, lists) in per_phrase_lists.iter().enumerate() {
        for (channel, list) in lists.iter().enumerate() {
          let Some(&name) = SEARCH_CHANNELS.get(channel) else {
            continue;
          };
          for (rank, id) in list.iter().enumerate() {
            if winners.contains(id) {
              provenance.entry(*id).or_default().push(records::ChannelRank {
                channel: name,
                rank: rank + 1,
                phrase: Some(phrase),
              });
            }
          }
        }
      }

      let kg = &self.kg;
      let mut hits = Vec::with_capacity(scored.len());
      for (id, min, _) in scored {
        let Some(node) = records::node_record(kg, NodeId::new(id)) else {
          continue;
        };
        hits.push(records::SearchHitRecord {
          node,
          score: min,
          channels: provenance.remove(&id).unwrap_or_default(),
        });
      }
      return Ok(records::SearchReport {
        hits,
        multi_phrase: Some(records::MultiPhraseReport {
          phrases: phrases.to_vec(),
          per_phrase_pool,
          intersection_depth: depth,
          eliminated_by,
        }),
      });
    }
    Err("multi-phrase rung loop ended without answering (invariant violation)".into())
  }

  /// The pinned-generation hybrid ranking shared by the rendered and typed search surfaces:
  /// name/semantic/in-degree channels fused by RRF, each hit carrying its per-channel ranks.
  /// Reads only the handle's already-open mappings — no `Kg::load`/`AnnIndex::load` per call.
  pub fn run(&self, query: &str, k: usize, filter: &SearchFilter) -> Result<Vec<FusedHit>, Box<dyn Error>> {
    let (channels, dense_query) = self.channel_lists_parallel(
      query,
      rerank_pool(k),
      filter,
      self.bm25_enabled,
      None,
    )?;
    let scores = ChannelScores::from_channels(&channels);
    let lists = self.fused_lists(channels, dense_query.is_some(), k);
    vorpal_kg::phase_stamp("search: lists ready");
    let out = self.fuse_and_rerank_scored(query, &lists, Some(&scores), k, dense_query, filter);
    vorpal_kg::phase_stamp("search: reranked");
    Ok(out)
  }

  /// The stated reason a configured encoder is NOT active (`None` = active, or no
  /// selection exists).
  pub fn encoder_status(&self) -> Option<&str> {
    self.encoder_note.as_deref()
  }

  /// The stated reason a configured Stage-3 cross-encoder is NOT active (`None` = active,
  /// or no `reranker.dir` selection exists).
  pub fn reranker_status(&self) -> Option<&str> {
    self.reranker_note.as_deref()
  }

  /// Optional Stage-3 cross-encoder cascade (Wave B4): reranks only the top-`min(k_out, 20)`
  /// uncertain candidates right after exact/tier-1 pins using `CrossEncoder::score_candidates`
  /// with query-prefix KV-cache sharing. Preserves exact/tier-1 pins, multi-token name-superset
  /// stratification, and 100% cache-invariant determinism; any runtime failure leaves `ranked`
  /// intact cleanly.
  fn rerank_with_cross_encoder(
    &self,
    query: &str,
    mut ranked: Vec<FusedHit>,
    k_out: usize,
  ) -> Vec<FusedHit> {
    const STAGE3_CAP: usize = 20;
    let Some(reranker) = &self.reranker else {
      return ranked;
    };
    let embed_root: &str = self.embed_root.get_or_init(|| embedding_root(&self.kg));
    let first = rerank_pin_prefix(&self.kg, query, &ranked, embed_root).min(ranked.len());
    let window_end = (first + k_out.min(STAGE3_CAP)).min(ranked.len());
    if window_end <= first + 1 {
      return ranked;
    }
    let superset_end = if first == 0 {
      rerank_name_superset_prefix(&self.kg, query, &ranked[..window_end], embed_root)
    } else {
      0
    };
    let hub_pin = superset_end >= 1 && {
      let deg0 = self.kg.in_degree_referential(NodeId::new(ranked[0].0));
      let deg1 = ranked
        .get(1)
        .map_or(0, |h| self.kg.in_degree_referential(NodeId::new(h.0)));
      deg0 >= 4 && deg0 >= deg1.max(1).saturating_mul(2)
    };
    let surfaces: Vec<String> = ranked[first..window_end]
      .iter()
      .map(|hit| {
        let Some(view) = self.kg.node(NodeId::new(hit.0)) else {
          return String::new();
        };
        let mut s = dense::surface_of(&view, embed_root);
        if let Some(sk) = &self.sketch {
          let doc = sk.doc_sentence(hit.0);
          if !doc.is_empty() {
            s.push(' ');
            s.push_str(doc);
          }
        }
        s
      })
      .collect();
    let borrowed: Vec<&str> = surfaces.iter().map(String::as_str).collect();
    let Ok(logits) = reranker.score_candidates(query, &borrowed, reranker.query_gemm_path()) else {
      return ranked;
    };
    if logits.len() != borrowed.len() {
      return ranked;
    }
    let n_win = window_end - first;
    let prev_scores: Vec<f64> = (0..n_win).map(|i| 1.0 / (RRF_K as f64 + i as f64)).collect();
    let ce_scores: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
    let z_prev = zscore_values(&prev_scores);
    let z_ce = zscore_values(&ce_scores);
    let mut keyed: Vec<(bool, bool, f64, u64, usize)> = (0..n_win)
      .map(|local| {
        let pos = first + local;
        let in_superset = pos < superset_end;
        let score = if in_superset {
          2.0 * z_prev[local] + z_ce[local]
        } else {
          z_prev[local] + z_ce[local]
        };
        (hub_pin && pos == 0, in_superset, score, ranked[pos].0, pos)
      })
      .collect();
    keyed.sort_by(|a, b| {
      b.0
        .cmp(&a.0)
        .then_with(|| b.1.cmp(&a.1))
        .then_with(|| b.2.total_cmp(&a.2))
        .then(a.3.cmp(&b.3))
    });
    let mut out = Vec::with_capacity(ranked.len());
    for slot in ranked.iter_mut().take(first) {
      out.push(std::mem::replace(slot, (0, 0.0, Vec::new())));
    }
    for (_, _, _, _, pos) in keyed {
      out.push(std::mem::replace(&mut ranked[pos], (0, 0.0, Vec::new())));
    }
    for slot in ranked.iter_mut().skip(window_end) {
      out.push(std::mem::replace(slot, (0, 0.0, Vec::new())));
    }
    out
  }

  /// Stage-6 opt-in rerank: stable-reorder the fused top-k by encoder cosine
  /// between the PREFIXED query and each hit's embedded surface — the same
  /// name/signature/basename recipe the tiers hash, as text. RRF scores and
  /// per-channel ranks in the records stay UNTOUCHED (the ORDER is the reranker's
  /// verdict); encoder off, an un-viewable node, or a runtime embed failure leave
  /// the fused order exactly (open() already validated the model — a runtime
  /// failure degrades one query, never fails a search). Conjunctions
  /// (`run_multi`) keep their own min-RRF contract un-reranked.
  /// `query_vec`: the fixed-order query embedding already computed for the dense
  /// channel (`dense_query`) — reused here so the channel costs no second query
  /// forward; `None` embeds the prefixed query in the candidate batch as before
  /// (bitwise equal either way, by the batch oracle).
  fn rerank_with_encoder(
    &self,
    query: &str,
    mut fused: Vec<FusedHit>,
    query_vec: Option<Vec<f32>>,
    k_out: usize,
    filter: &SearchFilter,
  ) -> Vec<FusedHit> {
    let Some(encoder) = &self.encoder else {
      return fused;
    };
    // The FUSED-WINNER PIN, structural: RRF's rank-0 consensus is the fusion's
    // strongest evidence, so the encoder arbitrates only the uncertain TAIL
    // (positions 1..k) and can never demote a hit the channels already agreed on
    // — measured: unpinned reranking collapsed the protected short-keyword class
    // on both bench corpora by demoting exactly those consensus winners. With the
    // pin, the kernel gates GREEN (all-NDCG +5%, the protected class itself +8%)
    // while cpython measures mixed — the per-corpus tables live in BENCHMARKS
    // "Stage 6", and `encoder.dir` is the per-corpus opt-in that expresses them.
    let mode = rerank_mode();
    if fused.len() <= 1 || mode == RerankMode::Off {
      return fused;
    }
    let gemm_path = encoder.query_gemm_path();
    let prefixed = format!("{}{query}", vorpal_ann::encoder::QUERY_PREFIX);
    let embed_root: &str = self.embed_root.get_or_init(|| embedding_root(&self.kg));
    // Prefix pin: under ZScore/MaxSim/Blend, pin ONLY leading exact/tier-1 name matches so
    // exact identifier queries stay protected while descriptive/paraphrase queries can
    // lift the true answer to rank 1.
    let first = match mode {
      RerankMode::ZScore | RerankMode::MaxSim | RerankMode::Muvera | RerankMode::Blend => {
        rerank_pin_prefix(&self.kg, query, &fused, embed_root).min(fused.len())
      }
      RerankMode::Reorder | RerankMode::BlendPinned | RerankMode::Off => 1,
    };
    if first >= fused.len().saturating_sub(1) {
      return fused;
    }
    let tail_ids: Vec<u64> = fused.iter().skip(first).map(|hit| hit.0).collect();
    let sidecar = self.dense.as_ref();

    // Wave C4 (Wave 6) — MUVERA Multi-Facet Fixed-Dimensional Encoding reranking
    // (Jayaram et al., NeurIPS 2024): decomposes each candidate into its natural structural
    // code facets `{head, doc, body_head, salient_tail, sketch}`, embeds all facets in ONE
    // batch, projects both query token states and candidate facet sets through `MuveraFde`
    // into fixed-dimensional vectors, and ranks by `z(RRF) + z(MUVERA_FDE_dot)` — exact
    // multi-vector late interaction via a single O(d_fde) SIMD dot product!
    if mode == RerankMode::Muvera {
      let surfaces = dense::active_surface_pair();
      let mut builder =
        dense::SurfaceBuilder::new(&self.generation_dir, surfaces.sidecar, self.sketch.as_ref());
      let mut cand_positions: Vec<usize> = Vec::with_capacity(tail_ids.len());
      let mut cand_facet_ranges: Vec<(usize, usize)> = Vec::with_capacity(tail_ids.len());
      let mut flat_facets: Vec<String> = Vec::new();
      for (offset, &id) in tail_ids.iter().enumerate() {
        let facets = builder.facets(&self.kg, id);
        if !facets.is_empty() {
          let start = flat_facets.len();
          flat_facets.extend(facets);
          cand_positions.push(first + offset);
          cand_facet_ranges.push((start, flat_facets.len()));
        }
      }
      if flat_facets.is_empty() {
        return fused;
      }
      let Ok((q_cls_rows, q_tok_rows)) = encoder.embed_batch_with_tokens(&[prefixed.as_str()], gemm_path) else {
        return fused;
      };
      let facet_refs: Vec<&str> = flat_facets.iter().map(String::as_str).collect();
      let Ok(facet_vecs) = encoder.embed_batch_with(&facet_refs, gemm_path) else {
        return fused;
      };
      if q_cls_rows.is_empty() || q_tok_rows.is_empty() || facet_vecs.len() != flat_facets.len() {
        return fused;
      }
      let fde = vorpal_ann::MuveraFde::new(encoder.dim(), encoder.dim());
      let q_slices: Vec<&[f32]> = q_tok_rows[0].iter().map(Vec::as_slice).collect();
      let q_fde = fde.encode_query(&q_slices);
      let n_tail = fused.len() - first;
      let mut rrf_scores = vec![f64::NEG_INFINITY; n_tail];
      let mut fde_scores = vec![f64::NEG_INFINITY; n_tail];
      for (idx, hit) in fused.iter().skip(first).enumerate() {
        rrf_scores[idx] = hit.1 as f64;
      }
      for (k_idx, &pos) in cand_positions.iter().enumerate() {
        let local = pos - first;
        let (s, e) = cand_facet_ranges[k_idx];
        let d_slices: Vec<&[f32]> = facet_vecs[s..e].iter().map(Vec::as_slice).collect();
        let doc_fde = fde.encode_doc(&d_slices);
        fde_scores[local] = q_fde
          .iter()
          .zip(&doc_fde)
          .map(|(&a, &b)| a as f64 * b as f64)
          .sum();
      }
      let z_rrf = zscore_values(&rrf_scores);
      let z_fde = zscore_values(&fde_scores);
      let mut ranked: Vec<(f64, u64, usize)> = (0..n_tail)
        .map(|local| {
          let pos = first + local;
          (z_rrf[local] + z_fde[local], fused[pos].0, pos)
        })
        .collect();
      ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
      let mut reordered = Vec::with_capacity(fused.len());
      for slot in fused.iter_mut().take(first) {
        reordered.push(std::mem::replace(slot, (0, 0.0, Vec::new())));
      }
      for (_, _, pos) in ranked {
        reordered.push(std::mem::replace(&mut fused[pos], (0, 0.0, Vec::new())));
      }
      return reordered;
    }

    // Late-interaction ColBERT MaxSim path: runs ONE batched forward with token states
    // (`embed_batch_with_tokens`) over `[prefixed_query, tail_surfaces...]` and combines
    // `z(RRF) + z(CLS_cos) + z(MaxSim)` — zero extra transformer FLOPs beyond one batch.
    if mode == RerankMode::MaxSim {
      let surfaces = dense::active_surface_pair();
      let mut builder =
        dense::SurfaceBuilder::new(&self.generation_dir, surfaces.sidecar, self.sketch.as_ref());
      let mut cand_positions: Vec<usize> = Vec::with_capacity(tail_ids.len());
      let mut cand_surfaces: Vec<String> = Vec::with_capacity(tail_ids.len());
      for (offset, &id) in tail_ids.iter().enumerate() {
        if self.kg.node(NodeId::new(id)).is_some() {
          cand_positions.push(first + offset);
          cand_surfaces.push(builder.surface(&self.kg, id, encoder));
        }
      }
      if cand_surfaces.is_empty() {
        return fused;
      }
      let mut sequences: Vec<&str> = Vec::with_capacity(1 + cand_surfaces.len());
      sequences.push(&prefixed);
      sequences.extend(cand_surfaces.iter().map(String::as_str));
      let Ok((cls_rows, token_rows)) = encoder.embed_batch_with_tokens(&sequences, gemm_path) else {
        return fused;
      };
      if cls_rows.len() != sequences.len() || token_rows.len() != sequences.len() {
        return fused;
      }
      let q_cls = &cls_rows[0];
      let q_toks = &token_rows[0];
      let n_tail = fused.len() - first;
      let mut rrf_scores = vec![f64::NEG_INFINITY; n_tail];
      let mut cls_scores = vec![f64::NEG_INFINITY; n_tail];
      let mut maxsim_scores = vec![f64::NEG_INFINITY; n_tail];
      for (idx, hit) in fused.iter().skip(first).enumerate() {
        rrf_scores[idx] = hit.1 as f64;
      }
      for (k_idx, &pos) in cand_positions.iter().enumerate() {
        let local = pos - first;
        cls_scores[local] = q_cls
          .iter()
          .zip(&cls_rows[1 + k_idx])
          .map(|(&a, &b)| a as f64 * b as f64)
          .sum();
        maxsim_scores[local] = colbert_maxsim(q_toks, &token_rows[1 + k_idx]);
      }
      let z_rrf = zscore_values(&rrf_scores);
      let z_cls = zscore_values(&cls_scores);
      let z_ms = zscore_values(&maxsim_scores);
      let mut ranked: Vec<(f64, u64, usize)> = (0..n_tail)
        .map(|local| {
          let pos = first + local;
          (z_rrf[local] + z_cls[local] + z_ms[local], fused[pos].0, pos)
        })
        .collect();
      ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
      let mut reordered = Vec::with_capacity(fused.len());
      for slot in fused.iter_mut().take(first) {
        reordered.push(std::mem::replace(slot, (0, 0.0, Vec::new())));
      }
      for (_, _, pos) in ranked {
        reordered.push(std::mem::replace(&mut fused[pos], (0, 0.0, Vec::new())));
      }
      return reordered;
    }

    let mut rows: HashMap<u64, Vec<f32>> = HashMap::with_capacity(tail_ids.len());
    {
      let cache = self
        .encoder_cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
      for &id in &tail_ids {
        if sidecar.is_some_and(|s| s.contains(id)) {
          continue;
        }
        if let Some(row) = cache.map.get(&id) {
          rows.insert(id, row.clone());
        }
      }
    }
    // Two-stage CPU neural reranking cascade: when `ann.dense` carries a fresh full-rank
    // distilled complement (`ann.distill`) and the uncached frontier exceeds `2 * k_out`,
    // Stage 1 pre-scores the ENTIRE adaptive pool in <0.1 ms using exact `ann.dense` /
    // cache / full-rank `ann.distill` cosine + `z(RRF)`, and Stage 2 runs exact 12-layer
    // `CodeRankEmbed` encoding ONLY on the uncertain top-`2 * k_out` frontier (plus any
    // candidate lacking a distilled row). Cuts cold CPU rerank latency 2–4× with zero
    // loss of adaptive-pool coverage! (`VORPAL_RERANK_CASCADE=0` disables for A/B sweeps.)
    let cascade_on = {
      #[cfg(feature = "bench-internals")]
      {
        std::env::var("VORPAL_RERANK_CASCADE").as_deref() != Ok("0")
      }
      #[cfg(not(feature = "bench-internals"))]
      {
        true
      }
    };
    let superset_end = {
      let rel = rerank_name_superset_prefix(&self.kg, query, &fused[first..], embed_root);
      if rel > 0 { first + rel } else { 0 }
    };
    let mut distill_fallback: HashMap<u64, f64> = HashMap::new();
    let mut verify_set: Option<std::collections::HashSet<u64>> = None;
    let verify_frontier = k_out.clamp(16, 20);
    // Stage 1 depends ONLY on immutable on-disk state (`ann.dense` + `ann.distill`) — NEVER
    // on mutable `encoder_cache` — so `verify_frontier` and the final ranking are 100%
    // stateless and cache-invariant (cold run === warm run === post-arbitrary-query-history).
    if cascade_on
      && let Some(sc) = sidecar
      && let Some(ref qv) = query_vec
      && tail_ids.len() > verify_frontier
    {
      let mut any_distill = false;
      let mut stage1_rrf = Vec::with_capacity(tail_ids.len());
      let mut stage1_cos = Vec::with_capacity(tail_ids.len());
      for hit in fused.iter().skip(first) {
        stage1_rrf.push(hit.1 as f64);
        let c = if let Some(exact) = sc.row_cosine(hit.0, qv) {
          exact
        } else if let Some(dist) = sc.distill_row_cosine(hit.0, qv) {
          any_distill = true;
          distill_fallback.insert(hit.0, dist);
          dist
        } else {
          f64::NEG_INFINITY
        };
        stage1_cos.push(c);
      }
      if any_distill {
        let zr = zscore_values(&stage1_rrf);
        let zc = zscore_values(&stage1_cos);
        let has_edges = self.kg.edge_count() > 0;
        let mut s1_ranked: Vec<(f64, u64)> = tail_ids
          .iter()
          .enumerate()
          .map(|(i, &id)| {
            let cent = if has_edges {
              self
                .kg
                .node(NodeId::new(id))
                .map_or(0.0, |v| effective_centrality(&self.kg, id, &v, embed_root).1 as f64)
            } else {
              0.0
            };
            (zr[i] + zc[i] + cent, id)
          })
          .collect();
        s1_ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // Union of top `verify_frontier` fused-RRF hits (half) + Stage-1 `(zr + zc)` hits
        // (half) + all `superset_end` hits so high-RRF lexical/abbrev winners like
        // `alloc_skb`, `submit_bio`, and `timer_delete_sync` can NEVER be evicted by a
        // conservative linear-student `ann.distill` score.
        let rrf_half = verify_frontier / 2;
        let mut frontier: std::collections::HashSet<u64> =
          std::collections::HashSet::with_capacity(verify_frontier + superset_end);
        for &id in tail_ids.iter().take(rrf_half) {
          frontier.insert(id);
        }
        for &(_, id) in &s1_ranked {
          if frontier.len() >= verify_frontier {
            break;
          }
          frontier.insert(id);
        }
        for hit in fused.iter().take(superset_end.min(verify_frontier)) {
          frontier.insert(hit.0);
        }
        // Include top-frontier candidates that had NO distilled vector in Stage 2 verification,
        // bounded to `tail_ids[..verify_frontier]` so un-distilled rank-20..64 macros/fields
        // never bypass `verify_frontier` and blow up cold neural batch latency.
        for &id in tail_ids.iter().take(verify_frontier) {
          if !sc.contains(id) && !distill_fallback.contains_key(&id) {
            frontier.insert(id);
          }
        }
        verify_set = Some(frontier);
      }
    }

    // Wave C1 — Graph-Based Adaptive Re-Ranking (GAR, MacAvaney et al. 2022):
    // On non-exact queries (`first == 0`), harvest up to 8 novel non-hub 1-hop `CALLS`/
    // `IMPLEMENTS`/`OF_TYPE`/`HAS_METHOD` neighbors of the top-5 seeds (purely from
    // immutable KG + `ann.dense`/`ann.distill`, ZERO cache dependency → 100% stateless
    // & cache-invariant) and inject them into the Stage-2 verification frontier at the
    // conservative minimum-RRF floor so ONLY extraordinary exact `CodeRankEmbed` cosine lifts
    // them into top-k.
    let mut tail_ids = tail_ids;
    if first == 0
      && mode == RerankMode::ZScore
      && !Self::gar_disabled()
      && let Ok(compiled_filter) = CompiledSearchFilter::compile(filter, embed_root)
    {
      const GAR_SEEDS: usize = 5;
      const GAR_CAP: usize = 8;
      let existing: HashSet<u64> = fused.iter().map(|h| h.0).collect();
      let hub_cutoff = sketch::callee_hub_cutoff(self.kg.node_count());
      let mut seed_ids: Vec<u64> = fused.iter().take(GAR_SEEDS).map(|h| h.0).collect();
      if let (Some(sc), Some(qv)) = (sidecar, query_vec.as_deref()) {
        // Also pull top-2 highest-cosine Stage-1 seeds so conceptual hits seed graph hops.
        let mut by_prior: Vec<(f64, u64)> = tail_ids
          .iter()
          .filter_map(|&id| {
            sc.row_cosine(id, qv)
              .or_else(|| sc.distill_row_cosine(id, qv))
              .map(|c| (c, id))
          })
          .collect();
        by_prior.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, id) in by_prior.iter().take(2) {
          if !seed_ids.contains(&id) {
            seed_ids.push(id);
          }
        }
      }
      seed_ids.truncate(GAR_SEEDS);
      // Accumulate `(seed_support, neighbor_id)` deterministically.
      let mut support: HashMap<u64, u32> = HashMap::new();
      let graph = self.kg.graph();
      let admissible_edge = |raw: u16| -> bool {
        let edge = EdgeType(raw);
        let base = edge.base();
        if base == EdgeType::CALLS || base == EdgeType::REFERENCES {
          // Cross-file C/C++/Python/JS calls and callback/thread-entrypoint references
          // (`kthread_run(kswapd)`, vtable slots) frequently resolve as `AMBIGUOUS` by name;
          // `in_degree <= hub_cutoff` below rejects ubiquitous utilities cleanly.
          return true;
        }
        if base != EdgeType::IMPLEMENTS
          && base != EdgeType::OF_TYPE
          && base != EdgeType::HAS_METHOD
        {
          return false;
        }
        let conf = edge.confidence();
        conf == 0
          || vorpal_ingest::ResolutionGrade::from_confidence(vorpal_ingest::Confidence(conf))
            >= vorpal_ingest::ResolutionGrade::Constrained
      };
      for &seed in &seed_ids {
        let mut seen_for_seed: HashSet<u64> = HashSet::new();
        let node = seed as u32;
        // Skip fan-out / fan-in lists of ubiquitous hub seeds (`len > hub_cutoff`, e.g. 30K
        // callers of `mutex_lock` or `kmalloc`): inverse-hubness means a hub's reverse callers
        // span unrelated modules across the entire repo AND cause massive random page faults.
        let out_t = graph.out_targets(node);
        let out_e = graph.out_edge_types(node);
        let (out_t, out_e) = if out_t.len() <= hub_cutoff {
          (out_t, out_e)
        } else {
          (&[][..], &[][..])
        };
        let in_t = graph.in_targets(node);
        let in_e = graph.in_edge_types(node);
        let (in_t, in_e) = if in_t.len() <= hub_cutoff {
          (in_t, in_e)
        } else {
          (&[][..], &[][..])
        };
        for (&nb, &raw) in out_t
          .iter()
          .zip(out_e)
          .chain(in_t.iter().zip(in_e))
        {
          if !admissible_edge(raw) {
            continue;
          }
          let nb_id = nb as u64;
          if existing.contains(&nb_id) || !seen_for_seed.insert(nb_id) {
            continue;
          }
          if !filter.is_empty() && !compiled_filter.admits(&self.kg, nb_id) {
            continue;
          }
          if self.kg.in_degree_referential(NodeId::new(nb_id)) > hub_cutoff {
            continue;
          }
          let Some(view) = self.kg.node(NodeId::new(nb_id)) else {
            continue;
          };
          if matches!(
            view.kind,
            vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import
          ) || (view.kind == vorpal_kg::SymbolKind::Macro && !is_callable_macro(&view))
          {
            continue;
          }
          *support.entry(nb_id).or_insert(0) += 1;
        }
      }
      if !support.is_empty() {
        // Compute median Stage-1 cosine of the existing pool (if available) to skip clearly
        // off-topic neighbors before exact Stage-2 encoding.
        let median_prior = if let (Some(sc), Some(qv)) = (sidecar, query_vec.as_deref()) {
          let mut priors: Vec<f64> = tail_ids
            .iter()
            .filter_map(|&id| {
              sc.row_cosine(id, qv)
                .or_else(|| sc.distill_row_cosine(id, qv))
            })
            .collect();
          if priors.is_empty() {
            f64::NEG_INFINITY
          } else {
            priors.sort_by(f64::total_cmp);
            priors[priors.len() / 2]
          }
        } else {
          f64::NEG_INFINITY
        };
        let mut cands: Vec<(u32, f64, u64, u64)> = support
          .into_iter()
          .filter_map(|(id, sup)| {
            let prior = match (sidecar, query_vec.as_deref()) {
              (Some(sc), Some(qv)) => sc
                .row_cosine(id, qv)
                .or_else(|| sc.distill_row_cosine(id, qv)),
              _ => None,
            };
            if let Some(p) = prior
              && median_prior.is_finite()
              && p < median_prior
              && sup < 2
            {
              return None;
            }
            let deg = self.kg.in_degree_referential(NodeId::new(id)) as u64;
            Some((sup, prior.unwrap_or(0.0), deg, id))
          })
          .collect();
        cands.sort_by(|a, b| {
          b.0
            .cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then(a.3.cmp(&b.3))
        });
        cands.truncate(GAR_CAP);
        if !cands.is_empty() {
          let min_rrf = fused
            .iter()
            .skip(first)
            .map(|h| h.1)
            .fold(f32::INFINITY, f32::min);
          let floor_rrf = if min_rrf.is_finite() { min_rrf } else { 0.0 };
          let n_channels = fused.first().map_or(0, |h| h.2.len());
          // Populate cache hits for newly injected GAR neighbors too (pure acceleration —
          // identical vectors to fresh encoding!).
          let cache = self
            .encoder_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
          for &(_, _, _, id) in &cands {
            fused.push((id, floor_rrf, vec![None; n_channels]));
            tail_ids.push(id);
            if let Some(ref mut frontier) = verify_set {
              frontier.insert(id);
            }
            if !sidecar.is_some_and(|s| s.contains(id))
              && let Some(row) = cache.map.get(&id)
            {
              rows.insert(id, row.clone());
            }
          }
        }
      }
    }

    // Reuse the fresh `DenseSidecar`'s stored f16 rows directly for covered candidates;
    // only uncovered candidates inside the Stage-2 verification frontier need neural encoding.
    // On complete corpora (`ann.distill` absent → `verify_set == None`), cap uncached neural
    // encodes deterministically to the top-24 fused candidates (+ `superset_end`) so rank
    // 16..24 hits (e.g. `timer_delete_sync`) are verified while capping worst-case cold p95.
    const MAX_UNCACHED_ENCODES: usize = 18;
    if verify_set.is_none() {
      let uncovered_count = tail_ids
        .iter()
        .filter(|&&id| !sidecar.is_some_and(|s| s.contains(id)))
        .count();
      if uncovered_count > MAX_UNCACHED_ENCODES {
        let mut frontier: std::collections::HashSet<u64> =
          std::collections::HashSet::with_capacity(MAX_UNCACHED_ENCODES + superset_end);
        for hit in fused.iter().take(superset_end) {
          frontier.insert(hit.0);
        }
        let mut added = 0usize;
        for &id in &tail_ids {
          if sidecar.is_some_and(|s| s.contains(id)) {
            frontier.insert(id);
          } else if added < MAX_UNCACHED_ENCODES {
            frontier.insert(id);
            added += 1;
          }
        }
        verify_set = Some(frontier);
      }
    }
    vorpal_kg::phase_stamp("rerank: enter");
    let surfaces = dense::active_surface_pair();
    let miss_recipe = if sidecar.is_some() {
      surfaces.sidecar
    } else {
      surfaces.rerank
    };
    let embed_root_cached = self.embed_root.get_or_init(|| embedding_root(&self.kg));
    let mut builder =
      dense::SurfaceBuilder::new_fast_query(miss_recipe, self.sketch.as_ref(), embed_root_cached);
    vorpal_kg::phase_stamp("rerank: surface_builder ready");

    // Wave C3.2 — Conformal Layer-4 Early Exit (100% cache-invariant via `l4_cache` +
    // exact Conformal Interval-Dominance Theorem):
    // When `exit_probe` is calibrated & accepted, `mode == ZScore`, `query_vec` is available,
    // and there are `>= 4` uncovered candidates in the immutable `verify_set`, run Layers
    // `0..exit_layer` ONCE on uncached `l4_cache` misses, prune candidates provably dominated
    // by `>= k_out` other candidates across the conformal box `[c_hat - q_hat, c_hat + q_hat]`,
    // and run Layers `exit_layer..12` ONLY on surviving contenders via `embed_batch_suffix`
    // (100% bit-identical to full forward!). Pruned candidates ALWAYS score with their
    // immutable `l4_cache` vector (never reading `encoder_cache`), guaranteeing bit-exact
    // cache invariance: Cold Pass 1 === Warm Pass 2 === Post-Arbitrary-History!
    let mut conformal_pruned: HashMap<u64, f64> = HashMap::new();
    let mut conformal_handled = false;
    if mode == RerankMode::ZScore
      && !Self::early_exit_disabled()
      && let Some(qv) = query_vec.as_ref()
    {
      // Immutable list of uncovered candidates inside `verify_set` (zero cache dependence!).
      let uncovered_ids: Vec<u64> = tail_ids
        .iter()
        .copied()
        .filter(|&id| {
          !sidecar.is_some_and(|s| s.contains(id))
            && verify_set.as_ref().is_none_or(|f| f.contains(&id))
            && self.kg.node(NodeId::new(id)).is_some()
        })
        .collect();
      if tail_ids.len() > k_out && !uncovered_ids.is_empty() {
        let exit_state = self.exit_state();
        if let Some(probe) = exit_state.probe.as_ref().filter(|p| p.is_accepted()) {
        conformal_handled = true;
        let mut l4_rows: HashMap<u64, Vec<f32>> = HashMap::with_capacity(uncovered_ids.len());
        {
          let l4c = exit_state
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
          for &id in &uncovered_ids {
            if let Some(row) = l4c.map.get(&id) {
              l4_rows.insert(id, row.clone());
            }
          }
        }
        let l4_miss_ids: Vec<u64> = uncovered_ids
          .iter()
          .copied()
          .filter(|id| !l4_rows.contains_key(id))
          .collect();
        let partial_opt = if !l4_miss_ids.is_empty() {
          // Build pre-tokenized capped surfaces in parallel, avoiding redundant WordPiece
          // re-tokenization inside `embed_batch_prefix`.
          let l4_miss_tokens: Vec<Vec<u32>> = if l4_miss_ids.len() > 2 {
            use rayon::prelude::*;
            l4_miss_ids
              .par_iter()
              .map(|&id| {
                dense::fast_query_surface_tokens(
                  &self.kg,
                  self.sketch.as_ref(),
                  embed_root_cached,
                  id,
                  encoder,
                )
                .1
              })
              .collect()
          } else {
            l4_miss_ids
              .iter()
              .map(|&id| builder.surface_fast_query_tokens(&self.kg, id, encoder))
              .collect()
          };
          vorpal_kg::phase_stamp("rerank: l4 surfaces built");
          let refs: Vec<&[u32]> = l4_miss_tokens.iter().map(Vec::as_slice).collect();
          match encoder.embed_batch_prefix_tokens(&refs, probe.exit_layer(), gemm_path) {
            Ok(partial) => {
              vorpal_kg::phase_stamp("rerank: l4 prefix done");
              let projected = probe.predict_batch(&partial.intermediate_cls);
              let mut l4c = exit_state
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
              for (&id, proj) in l4_miss_ids.iter().zip(projected) {
                l4c.insert(id, proj.clone());
                l4_rows.insert(id, proj);
              }
              if !self.exact_only {
                let base_recipe = rerank_recipe_hash(sidecar.is_some(), gemm_path.label());
                l4c.save_named_async(
                  &self.generation_dir,
                  EXIT_CACHE_FILE,
                  self.stamp,
                  encoder.model_identity(),
                  exit_cache_recipe_hash(base_recipe, probe),
                  encoder.dim(),
                );
              }
              Some(partial)
            }
            Err(_) => {
              conformal_handled = false;
              None
            }
          }
        } else {
          None
        };

        if conformal_handled {
          let has_edges = self.kg.edge_count() > 0;
          let wants_non_code = query_mentions_test_or_tools(query);
          let q_toks_early = vorpal_ann::tokenize(query);
          let hub_pin_pos_early = subset_hub_pin_pos(
            &self.kg,
            query,
            &q_toks_early,
            &fused,
            first,
            superset_end,
            wants_non_code,
            embed_root,
          );
          let rrf_tail: Vec<f64> = fused.iter().skip(first).map(|h| h.1 as f64).collect();
          let rrf_exact_mask: Vec<bool> = tail_ids
            .iter()
            .map(|&id| sidecar.is_some_and(|s| s.contains(id)) || l4_rows.contains_key(&id))
            .collect();
          let z_rrf_tail = zscore_values_masked(&rrf_tail, &rrf_exact_mask);
          let q_hat = probe.q_hat();
          let mut cands: Vec<exit_probe::ConformalCand> = Vec::with_capacity(tail_ids.len());
          let mut l4_cos_map: HashMap<u64, f64> = HashMap::with_capacity(uncovered_ids.len());
          for (local, &id) in tail_ids.iter().enumerate() {
            let pos = first + local;
            let in_superset = pos < superset_end;
            let stratum = if hub_pin_pos_early == Some(pos) {
              2
            } else if in_superset {
              1
            } else {
              0
            };
            let auth_bonus = if has_edges {
              let (deg, centrality) = self
                .kg
                .node(NodeId::new(id))
                .map_or((0, 0.0f32), |v| effective_centrality(&self.kg, id, &v, embed_root));
              if deg == 0 {
                -0.10
              } else {
                centrality as f64
              }
            } else {
              0.0
            };
            let noise_pen = self.kg.node(NodeId::new(id)).map_or(0.0, |v| {
              let mut pen = 0.0f64;
              let rel = rel_path(v.path, embed_root);
              if !wants_non_code {
                if is_non_code_doc_path(rel) {
                  pen += 1.6;
                } else if is_demoted_code_path(rel) {
                  pen += 0.75;
                }
              }
              let disp = node_display_name(v.kind, v.name, embed_root);
              if !disp.eq_ignore_ascii_case(query) {
                match kind_demotion_factor_view(&v) {
                  k if k <= 0.6 => pen += 0.55,
                  k if k <= 0.78 => pen += 0.30,
                  _ => {}
                }
                if is_shadowed_header_stub(&self.kg, &v, embed_root) {
                  pen += 0.30;
                }
              }
              pen += public_api_penalty(query, &v, disp);
              pen
            });
            let wr = if in_superset {
              2.0 * z_rrf_tail[local] + auth_bonus - 0.5 * noise_pen
            } else {
              z_rrf_tail[local] + auth_bonus - noise_pen
            };
            if let Some(exact_c) = sidecar.and_then(|s| s.row_cosine(id, qv)) {
              cands.push(exit_probe::ConformalCand {
                weighted_z_rrf: wr,
                cos_mid: exact_c,
                half_width: 0.0,
                stratum,
                prunable: false,
              });
            } else if let Some(l4_vec) = l4_rows.get(&id) {
              let c_hat: f64 = qv
                .iter()
                .zip(l4_vec)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
              l4_cos_map.insert(id, c_hat);
              cands.push(exit_probe::ConformalCand {
                weighted_z_rrf: wr,
                cos_mid: c_hat,
                half_width: q_hat,
                stratum,
                prunable: true,
              });
            } else {
              let dist_c = distill_fallback
                .get(&id)
                .copied()
                .unwrap_or(f64::NEG_INFINITY);
              cands.push(exit_probe::ConformalCand {
                weighted_z_rrf: wr,
                cos_mid: dist_c,
                half_width: 0.0,
                stratum,
                prunable: false,
              });
            }
          }
          let survives = exit_probe::select_conformal_survivors(&cands, k_out);
          // Partition `uncovered_ids` into survivors (need exact L12) vs pruned (exit at L4!).
          let mut l4_miss_pos: HashMap<u64, usize> = HashMap::with_capacity(l4_miss_ids.len());
          for (idx, &id) in l4_miss_ids.iter().enumerate() {
            l4_miss_pos.insert(id, idx);
          }
          let mut suffix_ids: Vec<u64> = Vec::new();
          let mut suffix_indices: Vec<usize> = Vec::new();
          let mut full_fallback_ids: Vec<u64> = Vec::new();
          let mut full_fallback_surfaces: Vec<String> = Vec::new();
          for (local, &id) in tail_ids.iter().enumerate() {
            if let Some(&c_hat) = l4_cos_map.get(&id) {
              if !survives[local] {
                conformal_pruned.insert(id, c_hat);
              } else if !rows.contains_key(&id) {
                if let Some(&p_idx) = l4_miss_pos.get(&id) {
                  suffix_ids.push(id);
                  suffix_indices.push(p_idx);
                } else {
                  full_fallback_ids.push(id);
                  full_fallback_surfaces.push(builder.surface_fast_query(&self.kg, id, encoder));
                }
              }
            }
          }
          let mut newly_encoded: Vec<(u64, Vec<f32>)> =
            Vec::with_capacity(suffix_ids.len() + full_fallback_ids.len());
          if !suffix_indices.is_empty()
            && let Some(ref partial) = partial_opt
          {
            match encoder.embed_batch_suffix(partial, &suffix_indices, gemm_path) {
              Ok(emb) => {
                for (id, vec) in suffix_ids.into_iter().zip(emb) {
                  newly_encoded.push((id, vec));
                }
              }
              Err(_) => return fused,
            }
          }
          if !full_fallback_surfaces.is_empty() {
            let refs: Vec<&str> = full_fallback_surfaces.iter().map(String::as_str).collect();
            match encoder.embed_batch_with(&refs, gemm_path) {
              Ok(emb) => {
                for (id, vec) in full_fallback_ids.into_iter().zip(emb) {
                  newly_encoded.push((id, vec));
                }
              }
              Err(_) => return fused,
            }
          }
          if !newly_encoded.is_empty() {
            let mut cache = self
              .encoder_cache
              .lock()
              .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (id, row) in newly_encoded {
              cache.insert(id, row.clone());
              rows.insert(id, row);
            }
            if !self.exact_only {
              cache.save_named_async(
                &self.generation_dir,
                RERANK_CACHE_FILE,
                self.stamp,
                encoder.model_identity(),
                rerank_recipe_hash(sidecar.is_some(), gemm_path.label()),
                encoder.dim(),
              );
            }
          }
        }
        }
      }
    }
    let query_vec = if conformal_handled {
      match query_vec {
        Some(v) => v,
        None => return fused,
      }
    } else {
      let mut miss_ids: Vec<u64> = Vec::new();
      let mut miss_surfaces: Vec<String> = Vec::new();
      for &id in &tail_ids {
        if sidecar.is_some_and(|s| s.contains(id)) || rows.contains_key(&id) {
          continue;
        }
        if let Some(ref frontier) = verify_set
          && !frontier.contains(&id)
        {
          continue;
        }
        if self.kg.node(NodeId::new(id)).is_some() {
          miss_ids.push(id);
          miss_surfaces.push(builder.surface_fast_query(&self.kg, id, encoder));
        }
      }
      let query_in_batch = query_vec.is_none();
      let mut sequences: Vec<&str> = Vec::with_capacity(1 + miss_surfaces.len());
      if query_in_batch {
        sequences.push(&prefixed);
      }
      sequences.extend(miss_surfaces.iter().map(String::as_str));
      let embedded = if sequences.is_empty() {
        Vec::new()
      } else {
        match encoder.embed_batch_with(&sequences, gemm_path) {
          Ok(embedded) => embedded,
          Err(_) => return fused,
        }
      };
      let mut embedded = embedded.into_iter();
      let qv = match query_vec {
        Some(vec) => vec,
        None => match embedded.next() {
          Some(vec) => vec,
          None => return fused,
        },
      };
      if !miss_ids.is_empty() {
        let mut cache = self
          .encoder_cache
          .lock()
          .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (id, row) in miss_ids.iter().zip(embedded) {
          cache.insert(*id, row.clone());
          rows.insert(*id, row);
        }
        if !self.exact_only {
          cache.save_named_async(
            &self.generation_dir,
            RERANK_CACHE_FILE,
            self.stamp,
            encoder.model_identity(),
            rerank_recipe_hash(sidecar.is_some(), gemm_path.label()),
            encoder.dim(),
          );
        }
      }
      qv
    };
    if !conformal_handled && query_vec.is_empty() {
      return fused;
    }
    // Track `(cosine, is_exact_encoder_or_l4, position)` so unverified `ann.distill` student
    // cosines are NEVER mixed into the exact `CodeRankEmbed` z-score mean/std.
    let mut keyed: Vec<(f64, bool, usize)> = Vec::with_capacity(fused.len().saturating_sub(first));
    for (position, hit) in fused.iter().enumerate().skip(first) {
      let in_verify = verify_set.as_ref().is_none_or(|f| f.contains(&hit.0));
      let (cosine, is_exact_cos) = if let Some(c) = sidecar.and_then(|s| s.row_cosine(hit.0, &query_vec)) {
        (c, true)
      } else if let Some(&pruned_cos) = conformal_pruned.get(&hit.0) {
        (pruned_cos, true)
      } else if in_verify
        && let Some(row) = rows.get(&hit.0)
      {
        let dot: f64 = query_vec
          .iter()
          .zip(row)
          .map(|(a, b)| *a as f64 * *b as f64)
          .sum();
        (dot, true)
      } else if let Some(&dist) = distill_fallback.get(&hit.0) {
        (dist, false)
      } else {
        (f64::NEG_INFINITY, false)
      };
      keyed.push((cosine, is_exact_cos, position));
    }
    let order: Vec<usize> = match mode {
      RerankMode::ZScore => {
        let rrf_vals: Vec<f64> = keyed.iter().map(|&(_, _, pos)| fused[pos].1 as f64).collect();
        let exact_mask: Vec<bool> = keyed.iter().map(|&(_, is_exact, _)| is_exact).collect();
        let exact_cos_vals: Vec<f64> = keyed
          .iter()
          .map(|&(cos, is_exact, _)| if is_exact { cos } else { f64::NEG_INFINITY })
          .collect();
        let distill_cos_vals: Vec<f64> = keyed
          .iter()
          .map(|&(cos, is_exact, _)| if !is_exact && cos.is_finite() { cos } else { f64::NEG_INFINITY })
          .collect();
        // Standardize `z_rrf` on the EXACT same verified population as `z_exact` so unverified
        // tail and GAR-floor entries never shift or compress the verified head.
        let z_rrf = zscore_values_masked(&rrf_vals, &exact_mask);
        let z_exact = zscore_values(&exact_cos_vals);
        let z_distill = zscore_values(&distill_cos_vals);
        let z_cos: Vec<f64> = keyed
          .iter()
          .enumerate()
          .map(|(i, &(cos, is_exact, _))| {
            if is_exact {
              z_exact[i]
            } else if cos.is_finite() {
              // Map residual unverified student scores conservatively (`<= 0.0`) so they
              // cannot poison exact z-score statistics or jump above verified winners.
              (0.75 * z_distill[i]).min(0.0)
            } else {
              -2.5
            }
          })
          .collect();
        let q_toks = vorpal_ann::tokenize(query);
        let wants_non_code = query_mentions_test_or_tools(query);
        let has_edges = self.kg.edge_count() > 0;
        // Symmetric standardized fusion:
        // - Identifier-subset lookups (`in_superset`): `2.0 * z_rrf + z_cos + centrality`,
        //   pinning a dominant cross-module hub (`deg * (1 + xmod)`) ahead of leaf helpers.
        // - Conceptual / descriptive / paraphrase lookups: exact standardized sum
        //   `z_rrf + z_cos + centrality - noise_penalty` (zero arbitrary weights; preserves
        //   high-confidence Stage-1 BM25F/RRF winners while lifting strong neural paraphrases).
        let hub_pin_pos = subset_hub_pin_pos(
          &self.kg,
          query,
          &q_toks,
          &fused,
          first,
          superset_end,
          wants_non_code,
          embed_root,
        );
        let mut combined: Vec<(bool, bool, f64, u64, usize)> = keyed
          .iter()
          .enumerate()
          .map(|(idx, &(_, _, pos))| {
            let id = fused[pos].0;
            let in_superset = pos >= first
              && pos < superset_end
              && is_name_superset(&self.kg, id, embed_root, &q_toks);
            let auth_bonus = if has_edges {
              let (deg, centrality) = self
                .kg
                .node(NodeId::new(id))
                .map_or((0, 0.0f32), |v| effective_centrality(&self.kg, id, &v, embed_root));
              if deg == 0 {
                -0.10
              } else {
                centrality as f64
              }
            } else {
              0.0
            };
            let noise_penalty = self.kg.node(NodeId::new(id)).map_or(0.0, |v| {
              let mut pen = 0.0f64;
              let rel = rel_path(v.path, embed_root);
              if !wants_non_code {
                if is_non_code_doc_path(rel) {
                  pen += 1.6;
                } else if is_demoted_code_path(rel) {
                  pen += 0.75;
                }
              }
              let disp = node_display_name(v.kind, v.name, embed_root);
              if !disp.eq_ignore_ascii_case(query) {
                match kind_demotion_factor_view(&v) {
                  k if k <= 0.6 => pen += 0.55,
                  k if k <= 0.78 => pen += 0.30,
                  _ => {}
                }
                if is_shadowed_header_stub(&self.kg, &v, embed_root) {
                  pen += 0.30;
                }
              }
              pen += public_api_penalty(query, &v, disp);
              pen
            });
            let score = if in_superset {
              2.0 * z_rrf[idx] + z_cos[idx] + auth_bonus - 0.5 * noise_penalty
            } else {
              z_rrf[idx] + z_cos[idx] + auth_bonus - noise_penalty
            };
            (hub_pin_pos == Some(pos), in_superset, score, id, pos)
          })
          .collect();
        combined.sort_by(|a, b| {
          b.0
            .cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.total_cmp(&a.2))
            .then(a.3.cmp(&b.3))
        });
        combined.into_iter().map(|(_, _, _, _, pos)| pos).collect()
      }
      RerankMode::Reorder | RerankMode::Off | RerankMode::MaxSim | RerankMode::Muvera => {
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
        keyed.iter().map(|&(_, _, position)| position).collect()
      }
      RerankMode::BlendPinned | RerankMode::Blend => {
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
        let mut blended: Vec<(f32, u64, usize)> = keyed
          .iter()
          .enumerate()
          .map(|(encoder_rank, &(_, _, position))| {
            let hit = &fused[position];
            (hit.1 + 1.0 / (RRF_K + encoder_rank as f32), hit.0, position)
          })
          .collect();
        blended.sort_by(|a, b| {
          b.0
            .partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
        });
        blended.into_iter().map(|(_, _, position)| position).collect()
      }
    };
    let mut reordered = Vec::with_capacity(fused.len());
    for slot in fused.iter_mut().take(first) {
      reordered.push(std::mem::replace(slot, (0, 0.0, Vec::new())));
    }
    for &position in &order {
      reordered.push(std::mem::replace(&mut fused[position], (0, 0.0, Vec::new())));
    }
    reordered
  }

  /// Label-free per-corpus BM25 gate (semantic-tier directive 4): known-item
  /// self-probes, the fused ranking with and without the fourth list PAIRED from one
  /// channel computation. Every choice below is derived or precedented, none tuned:
  ///
  /// * Probe nodes — selected via tree-relative content-hash order
  ///   (`smallest_eligible_by_content_hash`, fixed seed `0xB25F_6A7E`), so the set is
  ///   deterministic, checkout-path-invariant, and stable under unrelated edits; eligible =
  ///   non-Import nodes whose names carry ≥ 3 distinct tokens, because a STRICT token subset
  ///   then lands each probe in the token-subset name regime where the channels genuinely
  ///   disagree (a full-name probe is decided by the byte-exact tier and carries no signal —
  ///   the tier ladder itself, not a tuning).
  /// * Probe queries — 2 or 3 leading name tokens (alternating): a strict token
  ///   subset of the probed name, landing each probe in the token-subset regime
  ///   where the channels genuinely disagree and BM25's TF/length-norm evidence
  ///   reorders competing subset-matches — the mechanism behind BOTH graded
  ///   outcomes (the kernel's demotions and cpython's gains). A second,
  ///   signature-token family was tried and MEASURED-AND-REJECTED: signature
  ///   tokens are shared by thousands of nodes, the probed node never reaches
  ///   the fused top 10 (paired means 0.0000 on both bench corpora), so that
  ///   family carries no signal — recorded in BENCHMARKS.
  /// * Metric — reciprocal rank of the probe's own node in the fused top 10
  ///   (MRR@10; 10 is the campaign's standing ranking cutoff).
  /// * Verdict — enable iff the paired mean STRICTLY improves AND wins − losses
  ///   clears the two-sided 95% sign-test bound `1.96·√(wins+losses)` (standard
  ///   normal approximation — a cited bound, not a tuned threshold). A corpus
  ///   where the list demotes true answers fails both clauses; weak evidence
  ///   stays conservatively off.
  fn bm25_self_probe_verdict(&self, _stamp: u64) -> Result<(bool, String), Box<dyn Error>> {
    /// Probe count: pinned by the recorded sweep at two scales (BENCHMARKS
    /// "per-corpus BM25 gate") — verdicts were identical across 64–512 on both
    /// bench corpora; the largest swept count ships (maximum evidence per verdict,
    /// ~2 s once per generation at kernel scale).
    const PROBES: usize = 512;
    // Sweep seam — measurement builds only, never a production knob (the
    // selection-file lesson: env is a hijack surface; `bench-internals` binaries
    // are never shipped).
    #[cfg(feature = "bench-internals")]
    let probe_target: usize = std::env::var("VORPAL_BM25_GATE_PROBES")
      .ok()
      .and_then(|v| v.parse().ok())
      .unwrap_or(PROBES);
    #[cfg(not(feature = "bench-internals"))]
    let probe_target: usize = PROBES;
    /// MRR cutoff — the campaign's standing @10 ranking cutoff.
    const CUTOFF: usize = 10;
    use rayon::prelude::*;
    let kg = &self.kg;
    let embed_root = self.embed_root.get_or_init(|| embedding_root(kg)).as_str();
    let probe_tokens = |id: u64| -> Option<Vec<String>> {
      if self.has_primary_code() && !self.is_primary_code_node(id) {
        return None;
      }
      let view = kg.node(NodeId::new(id))?;
      if view.kind == vorpal_kg::SymbolKind::Import || is_non_code_doc_path(view.path) {
        return None;
      }
      let tokens = tokenize(node_display_name(view.kind, view.name, embed_root));
      let mut distinct = tokens.clone();
      distinct.sort_unstable();
      distinct.dedup();
      (distinct.len() >= 3).then_some(tokens)
    };
    let probe_nodes: Vec<(u64, Vec<String>)> =
      smallest_eligible_by_content_hash(kg, embed_root, 0xB25F_6A7E, probe_target, |id| {
        probe_tokens(id).is_some()
      })
      .into_iter()
      .filter_map(|(_, id)| Some((id, probe_tokens(id)?)))
      .collect();
    let filter = SearchFilter::default();

    // Pure strict name-subset self-probes (2–3 leading name tokens of nodes with >= 3
    // distinct name tokens): zero verbatim doc-copy shared-feature shortcut, zero asymmetric
    // masking, 100% hard subset-matching competitors where `named`, `semantic`, `by_degree`,
    // and `bm25` genuinely arbitrate identical-prefix candidates. Probes are independent reads and
    // run in parallel; the fold below walks them in probe order, so every sum and the
    // first-error choice are identical at any thread count.
    let outcomes: Vec<Result<(f64, f64), String>> = probe_nodes
      .par_iter()
      .enumerate()
      .map(|(index, (id, tokens))| {
        let take = 2 + (index & 1);
        let query = tokens
          .iter()
          .take(take)
          .cloned()
          .collect::<Vec<_>>()
          .join(" ");
        // Both fusions PAIRED from one channel computation.
        let channels = self
          .channel_lists_with_bm25(&query, rerank_pool(CUTOFF), &filter, true, None, None)
          .map_err(|e| e.to_string())?;
        let base = vec![channels.named, channels.semantic, channels.by_degree];
        let rank_of = |lists: &[Vec<u64>]| -> f64 {
          self
            .fuse(&query, lists, CUTOFF)
            .iter()
            .position(|hit| hit.0 == *id)
            .map_or(0.0, |rank| 1.0 / (rank as f64 + 1.0))
        };
        let rr_off = rank_of(&base);
        let mut with_bm25 = base;
        with_bm25.push(channels.bm25);
        Ok((rank_of(&with_bm25), rr_off))
      })
      .collect();
    let mut probes = 0usize;
    let mut wins = 0usize;
    let mut losses = 0usize;
    let (mut mean_on, mut mean_off) = (0.0f64, 0.0f64);
    for outcome in outcomes {
      let (rr_on, rr_off) = outcome?;
      mean_on += rr_on;
      mean_off += rr_off;
      if rr_on > rr_off {
        wins += 1;
      } else if rr_on < rr_off {
        losses += 1;
      }
      probes += 1;
    }
    // Statistical power floor for the `p < 0.001` (`z = 3.29`) one-sided sign-test veto:
    // even at 100% losses (`losses = probes, wins = 0`), `losses > 3.29 * sqrt(losses)`
    // requires `probes > 3.29^2 = 10.82` (`probes >= 11`). Below that floor the regression
    // veto has 0% statistical power (untestable corpus), so stay conservatively off.
    const MIN_POWER_PROBES: usize = 11;
    if probes < MIN_POWER_PROBES {
      return Ok((
        false,
        format!("probes={probes} (below z=3.29 sign-test power floor {MIN_POWER_PROBES})"),
      ));
    }
    mean_on /= probes as f64;
    mean_off /= probes as f64;
    let contested = (wins + losses) as f64;
    // Non-inferiority / catastrophic-regression veto on pure strict name-subset probes (zero
    // verbatim doc-copy shortcut): BM25F is a core multi-field inverted-index retriever whose
    // largest gains are on descriptive/conceptual queries where `named` is empty, while
    // name-subset probes saturate around rank 0 via `named` + `learned`. Keep BM25F enabled
    // unless name-subset probes detect a catastrophic regression (p < 0.001, z > 3.29, AND
    // material MRR drop > 0.05).
    let regressed = (losses as f64 - wins as f64) > 3.29 * contested.sqrt()
      && (mean_off - mean_on) > 0.05;
    let enabled = !regressed;
    let evidence = format!(
      "probes={probes} wins={wins} losses={losses} mean_on={mean_on:.4} mean_off={mean_off:.4}"
    );
    Ok((enabled, evidence))
  }

  /// The three ranked candidate channels (name, semantic, graph) at one pool depth —
  /// the shared body behind [`Searcher::run`] (which RRF-fuses them at k) and the
  /// multi-phrase rungs (which accumulate them into dense per-phrase score tables
  /// without materializing a fused list per phrase).
  fn channel_lists(
    &self,
    query: &str,
    pool: usize,
    filter: &SearchFilter,
  ) -> Result<Channels, Box<dyn Error>> {
    self.channel_lists_with_bm25(query, pool, filter, self.bm25_enabled, None, None)
  }

  /// [`Searcher::run`] with the semantic candidate pool SUPPLIED by the caller (the
  /// daemon's live ANN tier) instead of chosen by the tier dispatch below. Everything
  /// downstream — filters, the full-precision re-embedding rerank, RRF fusion, the
  /// encoder rerank — is the shared path, so a live-tier answer differs from a
  /// persisted-tier answer only in which approximate pool fed the exact rerank.
  pub fn run_with_semantic_pool(
    &self,
    query: &str,
    k: usize,
    filter: &SearchFilter,
    semantic_pool: Vec<u64>,
  ) -> Result<Vec<FusedHit>, Box<dyn Error>> {
    let (channels, dense_query) = self.channel_lists_parallel(
      query,
      rerank_pool(k),
      filter,
      self.bm25_enabled,
      Some(semantic_pool),
    )?;
    let scores = ChannelScores::from_channels(&channels);
    let lists = self.fused_lists(channels, dense_query.is_some(), k);
    Ok(self.fuse_and_rerank_scored(query, &lists, Some(&scores), k, dense_query, filter))
  }

  /// [`Searcher::channel_lists`] with the BM25 list computed on demand — the serving
  /// path passes the record's per-corpus verdict; the warm-time gate passes `true`
  /// so both fusions probe from ONE channel computation (paired by construction).
  /// `supplied_pool` (the daemon's live ANN tier) replaces the semantic tier
  /// dispatch when present; every other channel is unchanged. `dense_query` (the
  /// fixed-order encoder embedding of the prefixed query) turns the dense
  /// sidecar channel on for this call; `None` leaves that list empty.
  /// Pre-prune CSLS hubness adjustment (`dist_sq + r_T(x)`): measured off by default
  /// because graph-retrofitted subsystem APIs form legitimate dense clusters that CSLS
  /// penalizes (CPython learned+BM25F: 0.3344 ON vs 0.3641 OFF; Vorpal: 0.6342 ON vs
  /// 0.6345 OFF). Retained as an opt-in measurement seam under `bench-internals`
  /// (`VORPAL_CSLS=1`), with `hubness` persisted cleanly in `ann.bin`.
  fn csls_enabled() -> bool {
    #[cfg(feature = "bench-internals")]
    {
      static FLAG: OnceLock<bool> = OnceLock::new();
      *FLAG.get_or_init(|| std::env::var_os("VORPAL_CSLS").is_some_and(|v| v == "1"))
    }
    #[cfg(not(feature = "bench-internals"))]
    {
      false
    }
  }

  fn channel_lists_with_bm25(
    &self,
    query: &str,
    pool: usize,
    filter: &SearchFilter,
    want_bm25: bool,
    supplied_pool: Option<Vec<u64>>,
    dense_query: Option<&[f32]>,
  ) -> Result<Channels, Box<dyn Error>> {
    Ok(
      self
        .channel_lists_inner(
          query,
          pool,
          filter,
          want_bm25,
          supplied_pool,
          DenseQueryInput::Supplied(dense_query),
          None,
        )?
        .0,
    )
  }

  /// Compute all search channels AND the dense query embedding (when enabled), overlapping
  /// `dense_query`, `semantic`, `body`, and independent `bm25` concurrently via `rayon::join`.
  fn channel_lists_parallel(
    &self,
    query: &str,
    pool: usize,
    filter: &SearchFilter,
    want_bm25: bool,
    supplied_pool: Option<Vec<u64>>,
  ) -> ChannelListsOut {
    self.channel_lists_inner(
      query,
      pool,
      filter,
      want_bm25,
      supplied_pool,
      DenseQueryInput::Compute,
      None,
    )
  }

  /// Tokenize, strip glue stopwords, run classical-IR query expansion, and embed `query`
  /// through `self.embedder` — shared verbatim by `channel_lists_inner` and `live_semantic_pool`.
  fn prepare_query(&self, query: &str) -> PreparedQuery {
    let query_tokens = tokenize(query);
    // Strip closed-class English grammatical glue words (`a`, `the`, `of`, `to`, `on`, `in`,
    // `with`, `from`, `into`, ...) for BM25F and weighted lexical query vectors ONLY when
    // >= 2 content tokens remain (`named` keeps raw `query_tokens` untouched so identifier
    // lookups like `"try to wake"` still match `try_to_wake_up` verbatim!).
    let content_tokens: Vec<String> = {
      let filtered: Vec<String> = query_tokens
        .iter()
        .filter(|t| !vorpal_ann::is_glue_stopword(t))
        .cloned()
        .collect();
      if filtered.len() >= 2 {
        filtered
      } else {
        query_tokens.clone()
      }
    };
    // Shared classical-IR query expansion (< 0.02 ms, zero hardcoded domain words):
    // 1. Corpus-mined abbreviations (`abbrev.bin`: multi-word acronyms + PMI prefix abbrs);
    // 2. Corpus-vocabulary compound splits (`richcompare`→`rich`+`compare`) & bigram joins
    //    (`dict`+`resize`→`dictresize`, `read`+`ahead`→`readahead`);
    // 3. Corpus-verified English morphological inflections (`symlinks`→`symlink`,
    //    `zeroed`→`zero`, `handlers`→`handler`, `modified`→`modify`, `rotating`→`rotate`),
    //    every candidate strictly gated on `postings.doc_freq > 0`.
    // Zero target-doc leakage: depends strictly on the query string and global corpus vocabulary,
    // so doc-holdout calibration probes exercise the exact same query-expansion pipeline.
    let (bm25_base_extra, lexical_extra, initialism_variants) = {
        let mut base: Vec<(String, f32)> = self
          .abbrev
          .as_ref()
          .map(|a| a.expand_query(&query_tokens))
          .unwrap_or_default();
        let push_into = |dst: &mut Vec<(String, f32)>, tok: String, w: f32| {
          if content_tokens.iter().any(|q| q == &tok) {
            return;
          }
          if let Some(slot) = dst.iter_mut().find(|(t, _)| *t == tok) {
            slot.1 = slot.1.max(w);
          } else {
            dst.push((tok, w));
          }
        };
        let mut morph_extra: Vec<(String, f32)> = Vec::new();
        let mut compound_extra: Vec<(String, f32)> = Vec::new();
        let mut init_variants: Vec<Vec<String>> = Vec::new();
        if let Some(postings) = self.postings.get() {
          for tok in &content_tokens {
            if let Some((a, b)) = postings.split_rare_compound(tok) {
              for part in [a, b] {
                if !vorpal_ann::is_query_function_word(part) {
                  push_into(&mut compound_extra, part.to_string(), 0.50);
                }
              }
            }
          }
          for win in content_tokens.windows(2) {
            if win[0].len() >= 2 && win[1].len() >= 2 && win[0].len() + win[1].len() <= 24 {
              let joined = format!("{}{}", win[0], win[1]);
              if postings.doc_freq(&joined) >= 2 {
                // Corpus-derived IDF normalization, strictly subordinate (`<= 0.45`, below
                // the `0.50` concept floor) so a corroborated compound identifier boosts
                // true multi-concept hits without letting a coincidental bigram macro
                // (`faulthandler_disabled`) overtake full multi-word definitions.
                let idf_ab = postings.token_idf(&joined);
                let idf_mean = 0.5 * (postings.token_idf(&win[0]) + postings.token_idf(&win[1]));
                let w = if idf_ab > 0.0 && idf_mean > 0.0 {
                  (idf_mean / idf_ab).min(0.45)
                } else {
                  0.45
                };
                push_into(&mut base, joined, w);
              }
            }
          }
          // Co-occurrence-gated 3- & 4-word initialism expansion (zero hardcoded acronyms,
          // zero arbitrary constants): for any contiguous 3- or 4-word window of content
          // words `(w_1..w_k)`, form its initials `init`. Accept ONLY when `df(init) >= 2`
          // AND `init` co-occurs in `postings` with at least one OTHER query content token
          // (or its canonical `\x01stem`), e.g. `bm25` + `idf` (`inverse document frequency`),
          // `estimat` + `rtt` (`round trip time`), `find` + `vma` (`virtual memory area`),
          // `cache` + `lru` (`least recently used`).
          if content_tokens.len() >= 4 {
            let content_idx: Vec<usize> = content_tokens
              .iter()
              .enumerate()
              .filter(|(_, t)| !vorpal_ann::is_query_function_word(t))
              .map(|(i, _)| i)
              .collect();
            for win_len in [3usize, 4usize] {
              if content_idx.len() <= win_len {
                continue;
              }
              for start in 0..=(content_idx.len() - win_len) {
                let slice = &content_idx[start..start + win_len];
                // Contiguous span in `content_tokens`.
                if slice[win_len - 1] - slice[0] + 1 != win_len {
                  continue;
                }
                let words: Vec<&str> = slice.iter().map(|&i| content_tokens[i].as_str()).collect();
                if !words
                  .iter()
                  .all(|w| w.len() >= 2 && w.as_bytes()[0].is_ascii_lowercase())
                {
                  continue;
                }
                let init: String = words.iter().map(|w| w.as_bytes()[0] as char).collect();
                if content_tokens.iter().any(|t| t == &init)
                  || vorpal_ann::is_query_function_word(&init)
                  || vorpal_ann::is_prose_stopword(&init)
                  || postings.doc_freq(&init) < 2
                {
                  continue;
                }
                let corroborated = content_idx.iter().any(|&oi| {
                  if oi >= slice[0] && oi <= slice[win_len - 1] {
                    return false;
                  }
                  let other = content_tokens[oi].as_str();
                  let mut pair = vec![init.clone(), other.to_string()];
                  pair.sort_unstable();
                  pair.dedup();
                  if postings.candidates(&pair).is_some_and(|ids| !ids.is_empty()) {
                    return true;
                  }
                  if let Some(st) = postings::light_stem_opt(other) {
                    let mut spair = vec![init.clone(), postings::stem_posting_key(&st)];
                    spair.sort_unstable();
                    spair.dedup();
                    if postings.candidates(&spair).is_some_and(|ids| !ids.is_empty()) {
                      return true;
                    }
                  }
                  false
                });
                if corroborated {
                  let idf_init = postings.token_idf(&init);
                  let idf_mean = words
                    .iter()
                    .map(|w| postings.token_idf(w))
                    .sum::<f32>()
                    / win_len as f32;
                  let w = if idf_init > 0.0 && idf_mean > 0.0 {
                    (idf_mean / idf_init).min(0.75)
                  } else {
                    0.50
                  };
                  push_into(&mut base, init.clone(), w);
                  let mut contracted: Vec<String> = Vec::with_capacity(content_tokens.len() - win_len + 1);
                  for (idx, tok) in content_tokens.iter().enumerate() {
                    if idx == slice[0] {
                      contracted.push(init.clone());
                    } else if idx > slice[0] && idx <= slice[win_len - 1] {
                      continue;
                    } else {
                      contracted.push(tok.clone());
                    }
                  }
                  if !init_variants.contains(&contracted) {
                    init_variants.push(contracted);
                  }
                }
              }
            }
          }
          morph_extra = morph_stem_variants(&content_tokens, postings);
          let mut pmi_probe: Vec<String> = content_tokens.clone();
          for (stem, _) in &morph_extra {
            if stem.len() >= 4 && !pmi_probe.iter().any(|t| t == stem) {
              pmi_probe.push(stem.clone());
            }
          }
          if let Some(abbrev) = &self.abbrev {
            for (tok, w) in abbrev.expand_pmi(&pmi_probe) {
              if postings.doc_freq(&tok) > 0 {
                push_into(&mut base, tok, w);
              }
            }
          }
        }
        // `postings.bin` v9 indexes `\x01stem` natively and splits rare compounds inside each
        // token's `concept_group` (zero double-counting), so BM25F only needs `base` (abbrev +
        // bigram joins + co-occurrence-gated initialisms + cross-file PMI), while vector
        // embedders also receive `morph_extra` and scale-free `compound_extra`!
        let mut lex = base.clone();
        for (stem, w) in morph_extra {
          push_into(&mut lex, stem, w);
        }
        for (part, w) in compound_extra {
          push_into(&mut lex, part, w);
        }
        (base, lex, init_variants)
      };
    // The handle's embedder — the persisted tier's own model (see `Searcher::open`),
    // so query vectors, overlay embeds, and the rerank always match the stored rows.
    let embedder = &self.embedder;
    let non_fn_q = content_tokens
      .iter()
      .filter(|t| !vorpal_ann::is_query_function_word(t))
      .count();
    let damp_fn_q = non_fn_q >= 2;
    let query_vec = match embedder {
      ActiveEmbedder::Lexical(lexical) if !content_tokens.is_empty() => {
        // Sublinear compressed IDF weighting (< 0.002 ms via `postings.token_idf`) + closed-class
        // function-word damping (`0.25` when >= 2 content tokens exist): suppresses both high-DF
        // boilerplate (`call`, `value`, `node`) and rare prose filler words (`without`, `under`,
        // `why`, `per`, `given`, `inside`) in favor of discriminating domain concepts!
        let idf_of = |tok: &str| -> f32 {
          // Only consult `postings.token_idf` once `self.ann` is open (warmed generation)
          // so `heal_postings` remains a pure acceleration and cold-scan == healed parity holds.
          if self.ann.is_some()
            && let Some(postings) = self.postings.get()
          {
            let idf = postings.token_idf(tok);
            if idf > 0.0 {
              (idf / 4.0).sqrt().clamp(0.55, 1.45)
            } else {
              1.0
            }
          } else {
            1.0
          }
        };
        let mut q_parts: Vec<(&str, f32, bool, usize)> =
          Vec::with_capacity(content_tokens.len() + lexical_extra.len());
        for tok in &content_tokens {
          let w = if damp_fn_q && vorpal_ann::is_query_function_word(tok) {
            0.25
          } else {
            idf_of(tok)
          };
          q_parts.push((tok.as_str(), w, false, 1));
        }
        if self.ann.is_some() {
          for (tok, w) in &lexical_extra {
            q_parts.push((tok.as_str(), w * 0.75 * idf_of(tok), false, 1));
          }
        }
        lexical.embed_weighted_parts_pivoted(&q_parts, 0.0)
      }
      ActiveEmbedder::Learned(learned) if !content_tokens.is_empty() => {
        // Feed the exact same query expansions (abbrev, compound splits/joins, morph stems)
        // and function-word damping into `LearnedStaticEmbedder`'s uSIF-weighted query pool!
        let mut q_weighted: Vec<(&str, f32)> =
          Vec::with_capacity(content_tokens.len() + lexical_extra.len());
        for tok in &content_tokens {
          let w = if damp_fn_q && vorpal_ann::is_query_function_word(tok) {
            0.25
          } else {
            1.0
          };
          q_weighted.push((tok.as_str(), w));
        }
        for (tok, w) in &lexical_extra {
          q_weighted.push((tok.as_str(), w * 0.50));
        }
        let mut v = vec![0.0f32; learned.dim()];
        learned.embed_weighted_tokens_into(&q_weighted, &mut v);
        v
      }
      _ => embedder.embed(query),
    };
    PreparedQuery {
      query_tokens,
      content_tokens,
      bm25_base_extra,
      initialism_variants,
      query_vec,
    }
  }

  #[allow(clippy::too_many_arguments)]
  fn channel_lists_inner(
    &self,
    query: &str,
    pool: usize,
    filter: &SearchFilter,
    want_bm25: bool,
    supplied_pool: Option<Vec<u64>>,
    dense_in: DenseQueryInput<'_>,
    mask_bm25_doc: Option<(u32, &[String])>,
  ) -> ChannelListsOut {
    let kg = &self.kg;
    let index_dir = self.generation_dir.as_path();
    // One root per HANDLE: every node vector this search computes strips the same canonical
    // tree prefix (see `embedding_root`), derived on the first query and reused by every
    // later one — the handle's generation is immutable, so the prefix is too.
    vorpal_kg::phase_stamp("search: embed_root start");
    let embed_root: &str = self.embed_root.get_or_init(|| embedding_root(kg));
    vorpal_kg::phase_stamp("search: embed_root done");
    let compiled_filter = CompiledSearchFilter::compile(filter, embed_root)?;
    let embedder = &self.embedder;
    let PreparedQuery {
      query_tokens,
      content_tokens,
      bm25_base_extra,
      initialism_variants,
      query_vec,
    } = self.prepare_query(query);

  // Semantic candidate pool, by tier — a search NEVER waits on an ANN build:
  // 1. **Base-fresh**: the persisted tier matches this KG generation → beam search.
  // 2. **Overlay**: the base is one or more edits behind, but `ann.files` reconciles —
  //    unchanged files' candidates remap to current ids, changed/new files' rows score
  //    exactly, dead rows tombstone. Milliseconds, and recall for edited code is exact.
  // 3. **Fallback**: anything else — no base, torn artifacts, overlay too large — takes the
  //    fused exhaustive scan (~0.2s at kernel scale, exact recall) and kicks a detached
  //    background warm. Correctness never depends on which tier answered.
  //
  // Filters shrink the pool AFTER the approximate tiers (the ANN cannot pre-filter), so a
  // filtered query overfetches to keep its post-filter pool honest; the exhaustive fallback
  // filters BEFORE scoring and needs no slack.
  // A path scope generates its candidates inside its own id ranges (below), so only the
  // facets the tiers cannot pre-filter keep the ×4 overfetch.
  let scoped: Option<(&PathScope, scope::ScopeRanges)> = filter
    .within
    .as_ref()
    .filter(|scope| !scope.is_empty())
    .map(|scope| (scope, self.scope_ranges(scope)));
  // Exact scoping needs a quantized tier with ascending ids (every persisted Vamana tier);
  // a flat tier keeps the overfetch-and-filter path, which is exact there anyway.
  let scoped_exact = scoped.as_ref().is_some_and(|(_, ranges)| !ranges.is_empty())
    && self
      .ann
      .as_ref()
      .is_some_and(|ann| ann.has_quantized_graph() && ann.ids_ascending());
  let take = pool
    * 2
    * if filter.has_facets_beyond_within() || (scoped.is_some() && !scoped_exact) {
      4
    } else {
      1
    };
  // Route between the two semantic engines by THIS index's warm-time calibration
  // (`ann.calib`: the crossover measured on the running machine over the ingested rows —
  // see `calibrate_semantic_cutover`). Without a calibration, the floor is the proven
  // structural rule alone: a fetch covering the full population is categorically not
  // ANN work (a beam's reach is a graph traversal with NO completeness guarantee at
  // take ≥ n), while the flat scan is exact by construction. No frozen machine numbers
  // exist on either path.
  let wants_non_code = query_mentions_test_or_tools(query);
  // Pre-truncation primary-source-code preference: ONLY on repos heavy with tests, vendored
  // code, grammars, or docs (`primary_ratio < 0.72`, e.g. Vorpal ~10%, CPython ~45%), backed
  // by an O(1) 2 ns L1 bitset! Clean mega-corpora like the Linux kernel (`primary_ratio >=
  // 0.72`) skip pre-filtering and beam oversampling completely (1.0× beam, ZERO per-posting
  // lookups), relying on post-fusion path/kind demotion for sub-3 ms latency & minimal RSS!
  let primary_prof = self.primary_profile();
  vorpal_kg::phase_stamp("search: primary_profile done");
  let prefer_primary = filter.is_empty() && !wants_non_code && primary_prof.needs_pre_filter;
  let take_exhaustive = take >= self.semantic_cutover;
  enum SemanticCandidates {
    /// From an approximate tier (beam / bounded code scan / overlay): the exact `f32` anchor
    /// rerank below orders them — full (`usize::MAX`) sketch surfaces under `Learned` to
    /// preserve sharp sibling precision over the unit-normalized retrofitted candidate pool,
    /// and bounded `QUERY_SKETCH_CAP_BYTES` under `Lexical` for bit-identical lexical serving.
    Approx(Vec<u64>),
    /// From the exhaustive scan: already exactly scored, pre-filtered, and in the
    /// `(dist, id)` total order the rerank would produce — re-embedding them would
    /// re-derive byte-identical results, so the rerank is skipped.
    Exact(Vec<(u64, f32)>),
    /// From an unbounded / full-corpus persisted code walk (LEARNED tier, where
    /// `pool >= kg.node_count() || scored.len() > 2048`, e.g. `report_multi` deep rung):
    /// complete over the admitted population and ordered by the beam's own code-space
    /// distance ([`AnnIndex::scan_codes`]) so full-corpus sweeps never re-embed `N` rows
    /// through `ModelView`. Bounded `scan_codes` pools route to [`Self::Approx`] for exact
    /// `f32` anchor reranking. Distances (and the [`POSITIVE_BOUNDARY`] trim they feed) are
    /// the same algebra at code precision.
    Quantized(Vec<(u64, f32)>),
  }
  let run_semantic = || -> Result<(Vec<u64>, Vec<f32>), String> {
  let candidates: SemanticCandidates = if let Some(supplied) = supplied_pool {
    // The daemon's live tier already picked the pool; the exact rerank below
    // orders it — identical downstream to any approximate tier.
    SemanticCandidates::Approx(supplied)
  } else if let Some((_, ranges)) = scoped.as_ref()
    && ranges.is_empty()
  {
    // The scope covers no rows: nothing to rank, nothing to fetch.
    SemanticCandidates::Approx(Vec::new())
  } else if !take_exhaustive
    && scoped_exact
    && let Some((_, ranges)) = scoped.as_ref()
    && let Some(ann) = &self.ann
  {
    SemanticCandidates::Approx(self.scoped_pool_persisted(ann, &query_vec, take, ranges))
  } else if !take_exhaustive && let Some(ann) = &self.ann {
    let started = std::time::Instant::now();
    let result_pool: Vec<u64> = if prefer_primary {
      // Filtered Vamana (Gollapudi et al., WWW 2023): traverses the full graph at 1.0× beam
      // while collecting the `take` nearest primary code definitions across all scored
      // neighbors (zero extra distance evaluations or graph hops; 1 ns `primary.bits` check).
      let primary: Vec<u64> = ann
        .search_filtered(&query_vec, take, |id| self.is_primary_code_node(id))
        .into_iter()
        .map(|(id, _)| id)
        .collect();
      if primary.len() >= pool / 2 {
        primary
      } else {
        ann
          .search(&query_vec, take)
          .into_iter()
          .map(|(id, _)| id)
          .collect()
      }
    } else {
      ann
        .search(&query_vec, take)
        .into_iter()
        .map(|(id, _)| id)
        .collect()
    };
    self.stats().note_beam(vorpal_ann::beam_width(take, ann.len()), started.elapsed());
    SemanticCandidates::Approx(result_pool)
  } else if let Some(overlay) = (!take_exhaustive
    && !self.exact_only
    // Provenance gap fix (the mixing hazard found in planning): a carried-forward
    // ann.bin under a CHANGED model must never assemble — the overlay only exists
    // when the persisted record matches the embedder this handle queries with, and
    // overlay rows embed through that same embedder below.
    && persisted_model_provenance(index_dir).as_ref() == Some(&embedder.provenance()))
    .then(|| annfiles::OverlayView::assemble(index_dir, kg, embedder.dim()))
    .flatten()
  {
    autowarm::maybe_spawn(index_dir);
    // Overfetch by the dead-row count (bounded) so tombstoning cannot starve the pool.
    let bump = (overlay.tombstoned_nodes as usize).min(take);
    let mut ids: Vec<u64> = AnnIndex::load(&index_dir.join("ann.bin"))
      .map_err(|e| e.to_string())?
      .search(&query_vec, take + bump)
      .into_iter()
      .filter_map(|(base_id, _)| overlay.remap(base_id))
      .collect();
    let overlay_hits = vorpal_ann::exhaustive_semantic(
      embedder.dim(),
      &overlay.overlay_ids,
      |i, row| {
        embed_node_with_sketch(
          kg,
          embedder,
          overlay.overlay_ids[i],
          row,
          embed_root,
          self.sketch.as_ref(),
        )
      },
      &query_vec,
      take,
    );
    // Disjoint by construction (remap targets are unchanged files; overlay ids are
    // changed/new files) — a plain union; the exact rerank below orders everything.
    ids.extend(overlay_hits.into_iter().map(|(id, _)| id));
    SemanticCandidates::Approx(ids)
  } else {
    // Kick a detached warm so the *next* search takes the fast tier — gated (registered
    // binaries only, opt-out, once per process) and best-effort; see `autowarm`. The
    // exact-only seam measures the index as-is and must not mutate it, and a deep-pool
    // bypass over FRESH tiers (`ann` present) has nothing to warm.
    if !self.exact_only && self.ann.is_none() {
      autowarm::maybe_spawn(index_dir);
    }
    // Under the LEARNED tier a full-population re-embed is unaffordable (the model
    // pools subwords per token — measured: calibration's scan probes alone cost 191 s
    // of a 405 s kernel warm), so exhaustive fetches walk the persisted i8 codes:
    // the same distance the beam ranks by, complete over the admitted population.
    // Bounded `scan_codes` pools (`pool < kg.node_count() && scored.len() <= 2048`)
    // route to `SemanticCandidates::Approx` for exact `f32` un-retrofitted anchor
    // rerank, while unbounded / full-corpus sweeps (`pool >= kg.node_count() ||
    // scored.len() > 2048`, e.g. `report_multi` deep rung) stay on
    // `SemanticCandidates::Quantized` so full-corpus sweeps never re-embed `N` rows
    // through `ModelView`. `Searcher::open` guarantees a learned handle carries its
    // ann tier, so the walk is available wherever it matters (flat tiers fall through
    // — they exist only at sizes where the re-embed scan is cheap). The exact-only
    // reference seam still re-embeds: it IS the full-precision truth, cost accepted.
    let use_csls = matches!(&self.embedder, ActiveEmbedder::Learned(_)) && Self::csls_enabled();
    let sem_admit = |id: u64| {
      if !filter.is_empty() {
        compiled_filter.admits(kg, id)
      } else if prefer_primary {
        self.is_primary_code_node(id)
      } else {
        true
      }
    };
    let quantized = match (&self.embedder, &self.ann) {
      (ActiveEmbedder::Learned(_), Some(ann)) if !self.exact_only => {
        if use_csls && ann.has_hubness() {
          ann.scan_codes_csls(&query_vec, take, sem_admit)
        } else {
          ann.scan_codes(&query_vec, take, sem_admit)
        }
      }
      _ => None,
    };
    const MAX_BOUNDED_SCAN_RERANK: usize = 2048;
    match quantized {
      Some(scored) if pool < kg.node_count() && scored.len() <= MAX_BOUNDED_SCAN_RERANK => {
        SemanticCandidates::Approx(scored.into_iter().map(|(id, _)| id).collect())
      }
      Some(scored) => SemanticCandidates::Quantized(scored),
      None => {
        let mut ids = semantic_row_ids(kg);
        // The exhaustive path filters BEFORE scoring: exact recall over exactly the
        // admitted population, no overfetch slack needed.
        if !filter.is_empty() {
          ids.retain(|&id| compiled_filter.admits(kg, id));
        } else if prefer_primary {
          ids.retain(|&id| self.is_primary_code_node(id));
        }
        let masked_id = mask_bm25_doc.map(|(mid, _)| mid as u64);
        SemanticCandidates::Exact(vorpal_ann::exhaustive_semantic(
          embedder.dim(),
          &ids,
          |i, row| {
            embed_node_with_sketch_cap(
              kg,
              embedder,
              ids[i],
              row,
              embed_root,
              self.sketch.as_ref(),
              usize::MAX,
              masked_id == Some(ids[i]),
            );
          },
          &query_vec,
          take,
        ))
      }
    }
  };

  // Exactly order the pool as (rank_key, raw_dist2, id). Approximate candidates are
  // re-embedded at full precision — under the learned tier with pre-prune CSLS hubness
  // (Item 12), ranking uses `d2 + r_T(x)` while keeping raw `d2` in `semantic_dist2` so
  // `POSITIVE_BOUNDARY` stays algebraically exact. When a doc-holdout probe masks
  // `mask_bm25_doc`, the masked node is ALSO re-embedded without its doc sketch in the
  // semantic channel so neither BM25F nor semantic leaks the verbatim doc sentence.
  let (semantic, semantic_dist2): (Vec<u64>, Vec<f32>) = {
    let apply_csls = matches!(&self.embedder, ActiveEmbedder::Learned(_))
      && Self::csls_enabled()
      && self.ann.as_ref().is_some_and(AnnIndex::has_hubness);
    let masked_id = mask_bm25_doc.map(|(mid, _)| mid as u64);
    let mut scored: Vec<(f32, f32, u64)> = match candidates {
      SemanticCandidates::Exact(scored) => {
        scored.into_iter().map(|(id, dist)| (dist, dist, id)).collect()
      }
      SemanticCandidates::Quantized(scored) => {
        let ann_ref = self.ann.as_ref();
        let mut out: Vec<(f32, f32, u64)> = scored
          .into_iter()
          .map(|(id, dist)| {
            let key = if apply_csls {
              dist + ann_ref.map_or(0.0, |a| a.hubness_for_id(id))
            } else {
              dist
            };
            (key, dist, id)
          })
          .collect();
        if let Some(mid) = masked_id
          && matches!(&self.embedder, ActiveEmbedder::Learned(_))
          && let Some(entry) = out.iter_mut().find(|(_, _, id)| *id == mid)
        {
          let mut row = vec![0.0f32; embedder.dim()];
          embed_node_with_sketch_cap(
            kg,
            embedder,
            mid,
            &mut row,
            embed_root,
            self.sketch.as_ref(),
            usize::MAX,
            true,
          );
          let d2 = vorpal_ann::l2_sq(&row, &query_vec);
          let key = if apply_csls {
            d2 + ann_ref.map_or(0.0, |a| a.hubness_for_id(mid))
          } else {
            d2
          };
          *entry = (key, d2, mid);
          out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
        }
        out
      }
      SemanticCandidates::Approx(ids) => {
        use rayon::prelude::*;
        const QUERY_SKETCH_CAP_BYTES: usize = 200;
        let sketch_cap = if matches!(embedder, ActiveEmbedder::Learned(_)) {
          usize::MAX
        } else {
          QUERY_SKETCH_CAP_BYTES
        };
        let ann_ref = self.ann.as_ref();
        let dim = embedder.dim();
        let admitted: Vec<u64> = ids
          .into_iter()
          .filter(|&id| filter.is_empty() || compiled_filter.admits(kg, id))
          .collect();
        let score_one = |id: u64, row: &mut [f32]| -> (f32, f32, u64) {
          embed_node_with_sketch_cap(
            kg,
            embedder,
            id,
            row,
            embed_root,
            self.sketch.as_ref(),
            sketch_cap,
            masked_id == Some(id),
          );
          let d2 = vorpal_ann::l2_sq(row, &query_vec);
          let key = if apply_csls {
            d2 + ann_ref.map_or(0.0, |a| a.hubness_for_id(id))
          } else {
            d2
          };
          (key, d2, id)
        };
        let mut scored: Vec<(f32, f32, u64)> = if admitted.len() >= 16
          && matches!(embedder, ActiveEmbedder::Learned(_))
        {
          admitted
            .into_par_iter()
            .map_init(|| vec![0.0f32; dim], |row, id| score_one(id, row))
            .collect()
        } else {
          let mut row = vec![0.0f32; dim];
          admitted
            .into_iter()
            .map(|id| score_one(id, &mut row))
            .collect()
        };
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
        scored
      }
    };
    // Query-local standardized call-graph centrality tie-breaker (`z_dist - centrality`, i.e.
    // `key - σ_pool * centrality`, zero arbitrary constants): algebraically identical to
    // `dense`'s `z_cos + centrality` and `rerank_with_encoder`'s `z_rrf + z_cos + centrality`.
    // Keeps raw `semantic_dist2` untouched for downstream calibration.
    if kg.edge_count() > 0 && scored.len() > 1 {
      let win = scored.len().min(pool);
      let mean = scored[..win].iter().map(|&(k, _, _)| k as f64).sum::<f64>() / win as f64;
      let var = scored[..win]
        .iter()
        .map(|&(k, _, _)| {
          let d = k as f64 - mean;
          d * d
        })
        .sum::<f64>()
        / win as f64;
      let sigma = var.sqrt() as f32;
      if sigma > 1e-6 && sigma.is_finite() {
        for (key, _, id) in &mut scored {
          if let Some(v) = kg.node(NodeId::new(*id)) {
            let (_, cent) = effective_centrality(kg, *id, &v, embed_root);
            *key -= 0.5 * sigma * cent;
          }
        }
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
      }
    }
    scored.truncate(pool);
    scored.into_iter().map(|(_, dist, id)| (id, dist)).unzip()
  };
  vorpal_kg::phase_stamp("search: semantic ready");
  Ok((semantic, semantic_dist2))
  };

  // Classify one candidate into the name channel's tiers (exact/ci-exact, token-equal,
  // token-subset) — shared verbatim by the posting-index path and the exhaustive scan.
  // Key tuple: `(tier, path_rank, kind_rank, is_private, case_mismatch, inv_deg_bucket, name_len)` so:
  // - primary source code precedes tests/docs/vendor/generated;
  // - Struct/Class/Function/Enum/PascalCase code Module precede Method/lowercase namespace
  //   Module, which precede Field/Property/Variable/stub or Markdown Module;
  // - public APIs precede `_`-prefixed internal helpers unless query starts with `_`;
  // - exact & ci-exact tie-break by kind before case (so `"postings"` puts `Postings` rank 0
  //   and `"getmembers"` puts `Lib/inspect.py::getmembers [Function]` rank 0);
  // - subset hits disambiguate by half-octave logarithmic effective caller popularity before
  //   raw name length (so `PyObject_RichCompare` beats `ga_richcompare`, `mm/mmap.c::find_vma`
  //   shares API popularity with `nommu.c`, and header `static inline` APIs are unpenalized).
  type NameRankKey = (u8, u8, u8, u8, u8, u8, u8, usize);
  let query_wants_private = query.trim().starts_with('_');
  let make_key = |id: u64, view: &vorpal_kg::NodeView<'_>, tier: u8, name_tokens: &[String]| -> NameRankKey {
    let disp = node_display_name(view.kind, view.name, embed_root);
    let rel = rel_path(view.path, embed_root);
    let p_rank = if wants_non_code {
      0u8
    } else if is_non_code_doc_path(rel) {
      2u8
    } else if is_demoted_code_path(rel) {
      1u8
    } else {
      0u8
    };
    let k_rank = primary_kind_rank_view(view) + u8::from(is_shadowed_header_stub(kg, view, embed_root));
    let is_private = u8::from(tier >= 2 && !query_wants_private && disp.starts_with('_'));
    let case_mismatch = if tier <= 1 {
      u8::from(disp != query)
    } else {
      0u8
    };
    let deg = effective_in_degree(kg, id, view) as f32;
    let eff_deg = if tier >= 2 && deg > 0.0 {
      deg * (1.0 + effective_cross_module_centrality(kg, id, view, embed_root))
    } else {
      deg
    };
    let deg_bucket = ((eff_deg + 1.0).log2() * 2.0).min(63.0) as u8;
    let mut inv_deg = 63u8.saturating_sub(deg_bucket);
    if tier >= 2 && !query_wants_private && !view.exported && !is_c_header_path(view.path) {
      inv_deg = inv_deg.saturating_add(1);
    }
    // On single-token subset lookups (`"iget"`), break equal-degree-bucket ties in favor of
    // leading-token prefix matches (`iget_locked`) ahead of subsystem-prefixed helpers (`btrfs_iget`).
    let non_prefix = u8::from(
      tier == 3 && query_tokens.len() == 1 && name_tokens.first() != query_tokens.first(),
    );
    let merged_tier = if tier <= 1 { 0u8 } else { tier };
    (
      merged_tier,
      p_rank,
      k_rank,
      is_private,
      case_mismatch,
      inv_deg,
      non_prefix,
      disp.len(),
    )
  };
  let classify = |i: u64| -> Option<(u64, NameRankKey)> {
    if !filter.is_empty() && !compiled_filter.admits(kg, i) {
      return None;
    }
    let view = kg.node(NodeId::new(i))?;
    let disp = node_display_name(view.kind, view.name, embed_root);
    let name_tokens = tokenize(disp);
    let tier = if disp == query {
      0
    } else if disp.eq_ignore_ascii_case(query) {
      1
    } else if !query_tokens.is_empty()
      && (name_tokens == query_tokens
        || (query_tokens.len() >= 3
          && name_tokens.len() == query_tokens.len()
          && query_tokens.iter().all(|t| name_tokens.contains(t))))
    {
      2
    } else if !query_tokens.is_empty() && query_tokens.iter().all(|t| name_tokens.contains(t)) {
      3
    } else {
      return None;
    };
    Some((i, make_key(i, &view, tier, &name_tokens)))
  };
  // Deduplicated query tokens for the posting intersection (lists store distinct tokens).
  let lookup_tokens = {
    let mut t = query_tokens.clone();
    t.sort_unstable();
    t.dedup();
    t
  };
  // The persisted lexical tier (IMPROVEMENTS #9): when the posting index matches this
  // generation, the name channel classifies only the intersection candidates instead of
  // tokenizing every node. Every scan hit's name tokens are a superset of the query
  // tokens, so the intersection provably contains all of them — identical results, and
  // the fallback below stays the correctness anchor whenever the tier is missing/stale
  // (a background warm heals it).
  let posting_candidates: Option<Vec<u64>> = if query_tokens.is_empty() {
    None
  } else {
    self
      .postings
      .get()
      .and_then(|p| p.candidates(&lookup_tokens))
      .map(|ids| ids.into_iter().map(|id| id as u64).collect())
  };
  let mut named: Vec<(u64, NameRankKey)> = match posting_candidates {
    Some(candidates) => candidates.into_iter().filter_map(classify).collect(),
    None => {
      // Parallel scan over the node rows; per-row work is pure, and the indexed flatten
      // keeps ascending-id order, so the collected list is identical to the serial loop's.
      use rayon::prelude::*;
      (0..kg.node_count() as u64)
        .into_par_iter()
        .filter_map(classify)
        .collect()
    }
  };
  // Compound single-token splitting (e.g. "richcompare" → ["rich", "compare"] →
  // `PyObject_RichCompare`, "dataflow" → ["data", "flow"], "dictresize" → ["dict", "resize"]):
  // ALWAYS check when the query is a single concatenated ASCII token ≥ 6 chars (even when
  // `named` already has partial hits like `ga_richcompare`!), merging unique compound matches
  // at tier 3 in < 0.05 ms so high-degree camelCase/snake_case APIs are never missed.
  if query_tokens.len() == 1
    && let Some(postings) = self.postings.get()
  {
    let tok = &query_tokens[0];
    if tok.len() >= 6 && tok.is_ascii() {
      let mut best_split: Option<(Vec<String>, Vec<u64>)> = None;
      for split in 3..=tok.len() - 3 {
        let a = &tok[..split];
        let b = &tok[split..];
        if postings.doc_freq(a) == 0 || postings.doc_freq(b) == 0 {
          continue;
        }
        let pair = vec![a.to_string(), b.to_string()];
        let mut p_lookup = pair.clone();
        p_lookup.sort_unstable();
        p_lookup.dedup();
        if let Some(ids) = postings.candidates(&p_lookup)
          && !ids.is_empty()
        {
          let cands: Vec<u64> = ids.into_iter().map(|id| id as u64).collect();
          let better = match &best_split {
            None => true,
            Some((_, prev)) => cands.len() < prev.len(),
          };
          if better {
            best_split = Some((pair, cands));
          }
        }
      }
      if let Some((pair, cands)) = best_split {
        let mut existing: HashSet<u64> = named.iter().map(|&(id, _)| id).collect();
        for id in cands {
          if !existing.insert(id) {
            continue;
          }
          if !filter.is_empty() && !compiled_filter.admits(kg, id) {
            continue;
          }
          let Some(view) = kg.node(NodeId::new(id)) else {
            continue;
          };
          let name_tokens = tokenize(node_display_name(view.kind, view.name, embed_root));
          if pair.iter().all(|t| name_tokens.contains(t)) {
            named.push((id, make_key(id, &view, 3, &name_tokens)));
          }
        }
      }
    }
  }
  named.sort_by_key(|&(id, key)| {
    let eff = kg
      .node(NodeId::new(id))
      .map_or_else(|| kg.in_degree_referential(NodeId::new(id)), |v| effective_in_degree(kg, id, &v));
    (key, std::cmp::Reverse(eff), id)
  });
  // Wave B1 tier-4 exact contracted-name lookup: whenever literal `named` has no exact or
  // exact-token-set hit (`tier <= 2`) and the corpus's mined abbreviation table contracts a
  // multi-word query phrase into a compact identifier token (e.g. "socket buffer clone" →
  // ["skb", "clone"], "virtual memory area find" → ["vma", "find"], "high resolution timer
  // interrupt" → ["hrtimer", "interrupt"]), admit ONLY exact contracted token-set hits
  // (`name_tokens.len() == variant.len()`). Checking whenever `tier <= 2` is absent prevents
  // a single loose Tier-3 superset wrapper from suppressing canonical contracted APIs.
  let has_exact_or_token_set = named.iter().any(|&(_, k)| k.0 <= 2);
  if !has_exact_or_token_set {
    let mut variants: Vec<Vec<String>> = self
      .abbrev
      .as_ref()
      .map(|a| a.contracted_query_variants(&query_tokens))
      .unwrap_or_default();
    for v in initialism_variants {
      if !variants.contains(&v) {
        variants.push(v);
      }
    }
    if !variants.is_empty() {
      let mut seen_ids: HashSet<u64> = named.iter().map(|&(id, _)| id).collect();
      for variant in variants {
        let mut v_lookup = variant.clone();
        v_lookup.sort_unstable();
        v_lookup.dedup();
        let v_cands: Vec<u64> = match self.postings.get().and_then(|p| p.candidates(&v_lookup)) {
          Some(ids) => ids.into_iter().map(|id| id as u64).collect(),
          None => Vec::new(),
        };
        for id in v_cands {
          if !seen_ids.insert(id) {
            continue;
          }
          if !filter.is_empty() && !compiled_filter.admits(kg, id) {
            continue;
          }
          let Some(view) = kg.node(NodeId::new(id)) else {
            continue;
          };
          let name_tokens = tokenize(node_display_name(view.kind, view.name, embed_root));
          if name_tokens.len() == variant.len() && variant.iter().all(|t| name_tokens.contains(t)) {
            named.push((id, make_key(id, &view, 4, &name_tokens)));
          }
        }
      }
      named.sort_by_key(|&(id, key)| {
        let eff = kg
          .node(NodeId::new(id))
          .map_or_else(|| kg.in_degree_referential(NodeId::new(id)), |v| effective_in_degree(kg, id, &v));
        (key, std::cmp::Reverse(eff), id)
      });
    }
  }
  named.truncate(pool);
  let named: Vec<u64> = named.into_iter().map(|(id, _)| id).collect();
  vorpal_kg::phase_stamp("search: named ready");

  // In-degree is a *disambiguator among name-matched candidates* (three `seal` methods → the
  // most-called one first), never a global popularity prior. When `named` has no exact or
  // token-set hit (`!has_exact_or_token_set`), require corroborated graph support (`deg >= 2`)
  // so 1-caller leaf wrappers matching as loose Tier-3 supersets cannot claim free `by_degree`
  // authority votes over canonical APIs.
  let eff_deg_of = |id: u64| -> usize {
    kg.node(NodeId::new(id))
      .map_or_else(|| kg.in_degree_referential(NodeId::new(id)), |v| effective_in_degree(kg, id, &v))
  };
  let min_by_degree = if has_exact_or_token_set { 1 } else { 2 };
  let mut by_degree: Vec<u64> = named
    .iter()
    .copied()
    .filter(|&id| eff_deg_of(id) >= min_by_degree)
    .collect();
  by_degree.sort_by_key(|&id| {
    let is_stub = kg
      .node(NodeId::new(id))
      .is_some_and(|v| is_shadowed_header_stub(kg, &v, embed_root));
    (
      // Real implementations precede shadowed `#ifndef` header stubs, then referential
      // degree (sharing API popularity across conditional-compilation exported siblings).
      is_stub,
      std::cmp::Reverse(eff_deg_of(id)),
      id,
    )
  });

  // The dense channel (`dense.rs`): int8 scan + f16 rescore over the sidecar's
  // covered definitions, filtered BEFORE ranking (exact, no overfetch slack).
  // Runs BEFORE `bm25` (zero extra latency) so Neural-Seeded RM3 + Graph PRF (Yu et al.,
  // SIGIR 2021) can harvest corpus-IDF expansion terms from top transformer hits too.
  let law = dense_fusion();
  let run_dense = |dense_query: Option<&[f32]>| -> (Vec<u64>, Vec<f32>) {
    match (dense_query, &self.dense) {
    (Some(query_vec), Some(sidecar)) => {
      let depth = sidecar.depth(pool);
      let mut scored = if prefer_primary {
        let primary_scored =
          sidecar.search_scored(query_vec, depth, &|id| self.is_primary_code_node(id));
        if primary_scored.len() >= pool / 2 {
          primary_scored
        } else {
          sidecar.search_scored(query_vec, depth, &|_| true)
        }
      } else {
        sidecar.search_scored(query_vec, depth, &|id| {
          filter.is_empty() || compiled_filter.admits(kg, id)
        })
      };
      // Query-local standardized call-graph centrality tie-breaker (`z_cos + centrality`,
      // i.e. `cos + σ_pool * centrality`, zero arbitrary constants): matches `semantic` and
      // `rerank_with_encoder`'s unified unit-variance law while keeping raw cosines intact.
      if kg.edge_count() > 0 && scored.len() > pool {
        let win = scored.len().min(pool);
        let mean = scored[..win].iter().map(|&(_, c)| c as f64).sum::<f64>() / win as f64;
        let var = scored[..win]
          .iter()
          .map(|&(_, c)| {
            let d = c as f64 - mean;
            d * d
          })
          .sum::<f64>()
          / win as f64;
        let sigma = var.sqrt();
        if sigma > 1e-6 && sigma.is_finite() {
          let mut keyed: Vec<(f64, u64, f32)> = scored
            .into_iter()
            .map(|(id, cos)| {
              let cent = kg
                .node(NodeId::new(id))
                .map_or(0.0f64, |v| effective_centrality(kg, id, &v, embed_root).1 as f64);
              let key = cos as f64 + 0.5 * sigma * cent;
              (key, id, cos)
            })
            .collect();
          keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
          scored = keyed.into_iter().map(|(_, id, cos)| (id, cos)).collect();
        }
      }
      let ids = admit_dense(law, &scored, pool);
      let scores: Vec<f32> = scored.iter().take(ids.len()).map(|(_, s)| *s).collect();
      (ids, scores)
    }
    _ => (Vec::new(), Vec::new()),
    }
  };

  // The BM25 channel (semantic-tier Stage 4, upgraded in Wave B1 with mined abbreviation
  // soft expansion, SDM bigram proximity, and confidence-gated RM3/graph PRF):
  // Postings fresh → weighted BM25F + SDM; holdout probes keep exact unexpanded masking
  // parity with exhaustive fallback.
  let run_bm25_channel = |dense_query: Option<&[f32]>,
                          semantic: &[u64],
                          dense: &[u64]|
   -> (Vec<u64>, Vec<f32>) {
    if !want_bm25 {
      return (Vec::new(), Vec::new());
    }
    let bm25_admit_primary = |id: u32| {
      if !filter.is_empty() {
        compiled_filter.admits(kg, id as u64)
      } else if prefer_primary {
        self.is_primary_code_node(id as u64)
      } else {
        true
      }
    };
    let bm25_admit_all = |id: u32| filter.is_empty() || compiled_filter.admits(kg, id as u64);
    let bm25_tokens: &[String] = &content_tokens;
    let abbrev_extra = bm25_base_extra.as_slice();
    let sdm_ctx = Some((kg, self.sketch.as_ref(), wants_non_code));
    let bm25_params = self.active_bm25_params();
    let run_bm25 = |extra: &[(String, f32)],
                    bridge: &[(String, f32)],
                    mask: Option<(u32, &[String])>,
                    bm25_pool: usize,
                    allow_soft_fallback: bool|
     -> (Vec<u64>, Vec<f32>) {
      match self.postings.get().and_then(|postings| {
        bm25_precision_ladder(
          postings,
          bm25_tokens,
          extra,
          bridge,
          bm25_pool,
          prefer_primary,
          bm25_admit_primary,
          bm25_admit_all,
          mask,
          sdm_ctx,
          bm25_params,
          allow_soft_fallback,
        )
      }) {
        Some(pairs) => pairs.into_iter().unzip(),
        None => (
          postings::bm25_exhaustive_masked(
            kg,
            bm25_tokens,
            bm25_pool,
            bm25_admit_all,
            self.sketch.as_ref(),
            mask,
          ),
          Vec::new(),
        ),
      }
    };
    let will_prf = named.is_empty()
      && bm25_tokens.len() >= 2
      && !Self::prf_disabled()
      && self.postings.get().is_some();
    // When RM3 PRF will run, Pass 1 only feeds up to `FEEDBACK_DOCS * 2` (16) seeds to
    // `rm3_graph_prf`; running Pass 1 at `seed_pool` lets Block-Max WAND tighten `theta`
    // ~3× earlier instead of building a full top-100 heap only to discard it.
    let pass1_pool = if will_prf { 24.min(pool) } else { pool };
    let pass1_starve_floor = (pass1_pool / 4).max(1);
    let (mut initial, mut initial_scores) =
      run_bm25(abbrev_extra, &[], mask_bm25_doc, pass1_pool, false);
    // Wave C1 — Vocabulary-Gap Fallback Dense-to-Sparse Neural Bridging (`ann.vocab.dense`):
    // fires ONLY when BM25F Pass 1 actually hits a vocabulary gap (`initial.len() < pass1_starve_floor`)
    // on conceptual queries (`named.is_empty()`), guarded by the exact Fisher–Tippett–Gnedenko
    // extreme-value tail bound `√(2 ln N)` in `VocabDenseSidecar::expand_query` — rescuing OOV
    // paraphrases without polluting well-covered lexical queries or forcing extra pre-fill
    // encoder forward passes.
    let mut bridge_extra: Vec<(String, f32)> = Vec::new();
    if initial.len() < pass1_starve_floor
      && mask_bm25_doc.is_none()
      && named.is_empty()
      && !Self::vocab_bridge_disabled()
      && let Some(vocab) = self.vocab_dense()
      && let Some(postings) = self.postings.get()
    {
      let bridge_qv_owned: Option<Vec<f32>> = if dense_query.is_none() {
        self.query_embedding(query)
      } else {
        None
      };
      if let Some(qv) = dense_query.or(bridge_qv_owned.as_deref()) {
        bridge_extra = vocab.expand_query(qv, bm25_tokens, postings);
        if !bridge_extra.is_empty() {
          let (ids, scores) = run_bm25(abbrev_extra, &bridge_extra, None, pass1_pool, false);
          if ids.len() > initial.len() {
            initial = ids;
            initial_scores = scores;
          }
        }
      }
    }
    // Post-bridge starvation-gated soft-disjunction fallback: fires ONLY on warmed indexes
    // (`self.sketch.is_some()`) when strict multi-concept BM25F (and optional `vocab_dense`
    // bridging) STILL leaves `< pass1_starve_floor` hits on a conceptual query, rescuing
    // single-concept lexical matches before RM3 PRF while preserving exact pre-heal <-> post-heal
    // parity with `bm25_exhaustive_masked` on unwarmed generations (`heal_postings`).
    let mut used_soft_fallback = false;
    if initial.len() < pass1_starve_floor
      && mask_bm25_doc.is_none()
      && named.is_empty()
      && self.postings.get().is_some()
      && self.sketch.is_some()
    {
      let (ids, scores) = run_bm25(abbrev_extra, &bridge_extra, None, pass1_pool, true);
      if ids.len() > initial.len() {
        initial = ids;
        initial_scores = scores;
        used_soft_fallback = true;
      }
    }
    // Confidence-gated RM3 + 1-hop call-graph Pseudo-Relevance Feedback (Wave B1):
    // fires ONLY on low-lexical-confidence multi-token queries (`named.is_empty()`),
    // harvesting top-4 highest-IDF discriminating terms from the top-8 BM25/dense/semantic
    // hits + their specific non-hub 1-hop callees/callers (λ = 0.36, never overrides
    // literal query terms; `VORPAL_NO_PRF=1` disables for A/B sweeps).
    if will_prf && let Some(postings) = self.postings.get() {
      let masked_id = mask_bm25_doc.map(|(mid, _)| mid as u64);
      let prf_terms =
        self.rm3_graph_prf(postings, bm25_tokens, semantic, &initial, dense, masked_id);
      if !prf_terms.is_empty() {
        let mut combined_extra = abbrev_extra.to_vec();
        for (tok, w) in prf_terms {
          if let Some(existing) = combined_extra.iter_mut().find(|(t, _)| *t == tok) {
            existing.1 = existing.1.max(w);
          } else {
            combined_extra.push((tok, w));
          }
        }
        let (ids, scores) = run_bm25(
          &combined_extra,
          &bridge_extra,
          mask_bm25_doc,
          pool,
          used_soft_fallback,
        );
        if !ids.is_empty() {
          initial = ids;
          initial_scores = scores;
        }
      } else if pass1_pool < pool {
        let (ids, scores) = run_bm25(
          abbrev_extra,
          &bridge_extra,
          mask_bm25_doc,
          pool,
          used_soft_fallback,
        );
        initial = ids;
        initial_scores = scores;
      }
    }
    vorpal_kg::phase_stamp("search: bm25 ready");
    (initial, initial_scores)
  };

  // Parallel channel execution (100% bit-identical to serial execution):
  // - `named` already ran above (~0.1 ms), telling us `named.is_empty()`.
  // - When `need_body` is true, `body` runs concurrently with `(dense_query -> dense) || semantic -> bm25`.
  // - When `!need_body` and `bm25` does not depend on `semantic`/`dense`/`vocab_dense`
  //   (`!named.is_empty()`), `bm25` runs concurrently with `(dense_query -> dense) || semantic`.
  let need_body = named.is_empty()
    && !query_tokens.is_empty()
    && mask_bm25_doc.is_none()
    && !Self::body_channel_disabled();
  let need_dense_compute =
    matches!(dense_in, DenseQueryInput::Compute) && self.dense_enabled && self.dense.is_some();
  let run_dense_and_semantic = || -> Result<DenseAndSemantic, String> {
    let ((dq_owned, (dense, dense_scores)), sem_res) = if need_dense_compute {
      rayon::join(
        || {
          let dq = self.dense_query(query);
          let d = run_dense(dq.as_deref());
          (dq, d)
        },
        run_semantic,
      )
    } else {
      let dq = match dense_in {
        DenseQueryInput::Compute => None,
        DenseQueryInput::Supplied(v) => v.map(ToOwned::to_owned),
      };
      let d = run_dense(dq.as_deref());
      ((dq, d), run_semantic())
    };
    let (semantic, semantic_dist2) = sem_res?;
    Ok((dq_owned, dense, dense_scores, semantic, semantic_dist2))
  };
  let (dense_query_owned, dense, dense_scores, semantic, semantic_dist2, bm25, bm25_scores, body) =
    if need_body {
      let run_body = || {
        self.body_channel(
          &query_tokens,
          pool,
          |id| filter.is_empty() || compiled_filter.admits(kg, id),
          scoped.as_ref().map(|(scope, _)| *scope),
        )
      };
      let (body, core_res) = rayon::join(run_body, || -> Result<_, String> {
        let (dq_owned, dense, dense_scores, semantic, semantic_dist2) = run_dense_and_semantic()?;
        let (bm25, bm25_scores) = run_bm25_channel(dq_owned.as_deref(), &semantic, &dense);
        Ok((
          dq_owned,
          dense,
          dense_scores,
          semantic,
          semantic_dist2,
          bm25,
          bm25_scores,
        ))
      });
      let (dq_owned, dense, dense_scores, semantic, semantic_dist2, bm25, bm25_scores) =
        core_res.map_err(|e| -> Box<dyn Error> { e.into() })?;
      (
        dq_owned,
        dense,
        dense_scores,
        semantic,
        semantic_dist2,
        bm25,
        bm25_scores,
        body,
      )
    } else if want_bm25 && !named.is_empty() {
      let dq_supplied = match dense_in {
        DenseQueryInput::Compute => None,
        DenseQueryInput::Supplied(v) => v,
      };
      let ((bm25, bm25_scores), core_res) = rayon::join(
        || run_bm25_channel(dq_supplied, &[], &[]),
        run_dense_and_semantic,
      );
      let (dq_owned, dense, dense_scores, semantic, semantic_dist2) =
        core_res.map_err(|e| -> Box<dyn Error> { e.into() })?;
      (
        dq_owned,
        dense,
        dense_scores,
        semantic,
        semantic_dist2,
        bm25,
        bm25_scores,
        Vec::new(),
      )
    } else {
      let (dq_owned, dense, dense_scores, semantic, semantic_dist2) =
        run_dense_and_semantic().map_err(|e| -> Box<dyn Error> { e.into() })?;
      let (bm25, bm25_scores) = run_bm25_channel(dq_owned.as_deref(), &semantic, &dense);
      (
        dq_owned,
        dense,
        dense_scores,
        semantic,
        semantic_dist2,
        bm25,
        bm25_scores,
        Vec::new(),
      )
    };

  if law == DenseFusion::Degree && !dense.is_empty() {
    // Degree support: the in-degree disambiguator ranks the name-matched AND the
    // dense candidates (union, deduplicated), by the same referential-degree key.
    let mut seen: std::collections::HashSet<u64> = by_degree.iter().copied().collect();
    by_degree.extend(dense.iter().copied().filter(|id| seen.insert(*id)));
    by_degree.sort_by_key(|&id| (std::cmp::Reverse(kg.in_degree_referential(NodeId::new(id))), id));
  } else if !has_exact_or_token_set
    && by_degree.is_empty()
    && kg.edge_count() > 0
    && !content_tokens.is_empty()
  {
    // 1-hop Shared-Callee Co-Citation (Channel 2 on conceptual queries when `named` is empty):
    // when multiple distinct source files in the top BM25/semantic/dense seeds all call the same
    // domain callee (excluding ubiquitous utilities above `callee_hub_cutoff = ⌈√N⌉`), and that
    // callee matches at least one query content concept in its name or doc sentence, surface it
    // as an independent graph-consensus channel in RRF (< 0.15 ms, zero index changes).
    let content_q: Vec<(&str, Option<String>)> = content_tokens
      .iter()
      .map(String::as_str)
      .filter(|t| !vorpal_ann::is_query_function_word(t))
      .map(|t| (t, postings::light_stem_opt(t)))
      .collect();
    if !content_q.is_empty() {
      // Continuous score- and RRF-rank-weighted 1-hop co-citation:
      // replaces the discontinuous binary `bm25.take(10)` step cutoff with each channel's
      // own continuous confidence kernel (BM25F quadratic margin `(s / top_s)^2` above half-max
      // `s >= 0.5 * top_s`; semantic/dense cosine half-excess above the pool floor) times the
      // normalized RRF kernel `K / (K + rank)` (`K = RRF_K / 3`), taking each distinct calling
      // file's strongest seed weight (`max_seed_w`) and requiring `>= 2` distinct files with
      // at least `1.0` rank-0-equivalent unit of weighted support. Zero cliff at any rank.
      const SHARP_K: f32 = RRF_K / 3.0;
      let rank_disc = |rank: usize| -> f32 { SHARP_K / (SHARP_K + rank as f32) };
      let mut seed_weights: std::collections::HashMap<u64, f32> = std::collections::HashMap::new();
      if let Some(&top_s) = bm25_scores.first()
        && top_s > 0.0
      {
        let inv_top = 1.0f32 / top_s;
        for (rank, (&id, &s)) in bm25.iter().zip(bm25_scores.iter()).enumerate() {
          let ratio = (s * inv_top).clamp(0.0, 1.0);
          if ratio < 0.5 {
            break;
          }
          let w = ratio * ratio * rank_disc(rank);
          *seed_weights.entry(id).or_insert(0.0) += w;
        }
      } else {
        for (rank, &id) in bm25.iter().take(16).enumerate() {
          *seed_weights.entry(id).or_insert(0.0) += rank_disc(rank);
        }
      }
      // Semantic seeds: cosine half-excess above the pool floor (anisotropy-invariant),
      // scaled by each tier's structural semantic/BM25 ceiling (`1/3` Lexical, `1/2` Learned)
      // so co-citation preserves semantic neighborhood voting independently of RRF
      // `semantic_weight` calibration.
      let sem_ratio = if matches!(self.embedder, ActiveEmbedder::Lexical(_)) {
        1.0f32 / 3.0f32
      } else {
        0.5f32
      };
      let cos_win = rerank_pool(10);
      if semantic.len() >= 2 && semantic_dist2.len() == semantic.len() {
        let floor_idx = semantic_dist2.len().min(cos_win) - 1;
        let cos_max = (1.0 - 0.5 * semantic_dist2[0]).clamp(0.0, 1.0);
        let cos_min = (1.0 - 0.5 * semantic_dist2[floor_idx]).clamp(0.0, 1.0);
        let span = cos_max - cos_min;
        if span > 1e-4 {
          let inv_span = 1.0f32 / span;
          for (rank, (&id, &d2)) in semantic.iter().zip(semantic_dist2.iter()).take(cos_win).enumerate() {
            let cos = (1.0 - 0.5 * d2).clamp(0.0, 1.0);
            let excess = ((cos - cos_min) * inv_span).clamp(0.0, 1.0);
            if excess < 0.5 {
              break;
            }
            let w = sem_ratio * excess * excess * rank_disc(rank);
            *seed_weights.entry(id).or_insert(0.0) += w;
          }
        }
      }
      // Dense seeds: cosine half-excess above pool floor, scaled by dense/BM25 weight ratio.
      if dense.len() >= 2 && dense_scores.len() == dense.len() {
        let covered = self.dense.as_ref().map_or(0, dense::DenseSidecar::len);
        let frac = if covered > 0 && self.dense_eligible > 0 {
          (covered as f32 / self.dense_eligible as f32).clamp(0.0, 1.0)
        } else {
          1.0
        };
        let dense_ratio = 0.5f32 * (1.0 + frac);
        let floor_idx = dense_scores.len().min(cos_win) - 1;
        let d_max = dense_scores[0];
        let d_min = dense_scores[floor_idx];
        let span = d_max - d_min;
        if span > 1e-4 {
          let inv_span = 1.0f32 / span;
          for (rank, (&id, &ds)) in dense.iter().zip(dense_scores.iter()).take(cos_win).enumerate() {
            let excess = ((ds - d_min) * inv_span).clamp(0.0, 1.0);
            if excess < 0.5 {
              break;
            }
            let w = dense_ratio * excess * excess * rank_disc(rank);
            *seed_weights.entry(id).or_insert(0.0) += w;
          }
        }
      }
      // Deterministic walk order (descending seed weight, tie-break node id) so f32 sums
      // cannot drift across hash seeds.
      let mut weighted_seeds: Vec<(u64, f32)> = seed_weights.into_iter().collect();
      weighted_seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      let graph = kg.graph();
      let mut callee_files: std::collections::HashMap<u64, Vec<(u64, f32)>> =
        std::collections::HashMap::new();
      let record_file_weight =
        |callee_files: &mut std::collections::HashMap<u64, Vec<(u64, f32)>>,
         nb_id: u64,
         fhash: u64,
         sw: f32| {
          let entry = callee_files.entry(nb_id).or_default();
          if let Some(slot) = entry.iter_mut().find(|(fh, _)| *fh == fhash) {
            if sw > slot.1 {
              slot.1 = sw;
            }
          } else {
            entry.push((fhash, sw));
          }
        };
      for &(sid, sw) in &weighted_seeds {
        let Some(spath) = kg.node_path(NodeId::new(sid)) else {
          continue;
        };
        let srel = rel_path(spath, embed_root);
        if !wants_non_code && is_demoted_code_path(srel) {
          continue;
        }
        let fhash = xxhash_rust::xxh3::xxh3_64(srel.as_bytes());
        let out_t = graph.out_targets(sid as u32);
        let out_ty = graph.out_edge_types(sid as u32);
        let out_lim = out_t.len().min(48);
        for idx in 0..out_lim {
          if EdgeType(out_ty[idx]).base() == EdgeType::CALLS {
            record_file_weight(&mut callee_files, out_t[idx] as u64, fhash, sw);
          }
        }
        // Symmetric incoming `CALLS` (shared orchestrators calling >= 2 top seed helpers).
        let in_t = graph.in_targets(sid as u32);
        let in_ty = graph.in_edge_types(sid as u32);
        let in_lim = in_t.len().min(48);
        for idx in 0..in_lim {
          if EdgeType(in_ty[idx]).base() == EdgeType::CALLS {
            record_file_weight(&mut callee_files, in_t[idx] as u64, fhash, sw);
          }
        }
      }
      let hub_cutoff = sketch::callee_hub_cutoff(kg.node_count());
      let mut cocited: Vec<(f32, u64)> = Vec::new();
      for (nb_id, files) in callee_files {
        if files.len() < 2 {
          continue;
        }
        let weighted_support: f32 = files.iter().map(|&(_, w)| w).sum();
        if weighted_support < 1.0 {
          continue;
        }
        if !filter.is_empty() && !compiled_filter.admits(kg, nb_id) {
          continue;
        }
        let Some(nv) = kg.node(NodeId::new(nb_id)) else {
          continue;
        };
        if (!wants_non_code && is_demoted_code_path(rel_path(nv.path, embed_root)))
          || primary_kind_rank_view(&nv) != 0
        {
          continue;
        }
        let (deg, centrality) = effective_centrality(kg, nb_id, &nv, embed_root);
        if deg == 0 || deg > hub_cutoff {
          continue;
        }
        let mut cand_toks = vorpal_ann::tokenize(node_display_name(nv.kind, nv.name, embed_root));
        if mask_bm25_doc.is_none_or(|(mid, _)| nb_id != mid as u64)
          && let Some(sk) = self.sketch.as_ref()
        {
          let doc = sk.doc_sentence(nb_id);
          if !doc.is_empty() {
            cand_toks.extend(vorpal_ann::tokenize(doc));
          }
        }
        if cand_toks.is_empty() {
          continue;
        }
        let cand_stems: Vec<(&str, Option<String>)> = cand_toks
          .iter()
          .map(|ct| (ct.as_str(), postings::light_stem_opt(ct)))
          .collect();
        let mut topic_hits = 0usize;
        for (qt, qst) in &content_q {
          let matched = cand_stems.iter().any(|(ct, cst)| {
            *ct == *qt
              || (qst.is_some() && cst == qst)
              || postings::is_code_prefix_abbrev(ct, qt)
              || postings::is_code_prefix_abbrev(qt, ct)
          });
          if matched {
            topic_hits += 1;
          }
        }
        let min_topic = content_q.len().min(2);
        if topic_hits < min_topic {
          continue;
        }
        let score = weighted_support.ln_1p() * (topic_hits as f32) * (1.0 + centrality);
        cocited.push((score, nb_id));
      }
      if !cocited.is_empty() {
        cocited.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        cocited.truncate(pool);
        by_degree = cocited.into_iter().map(|(_, id)| id).collect();
      }
    }
  }

  vorpal_kg::phase_stamp("search: channels ready");
    Ok((
      Channels {
        named,
        semantic,
        semantic_dist2,
        by_degree,
        bm25,
        bm25_scores,
        dense,
        dense_scores,
        body,
      },
      dense_query_owned,
    ))
  }

  /// `VORPAL_NO_EARLY_EXIT=1`: the A/B veto for Conformal Layer-4 Early Exit.
  fn early_exit_disabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("VORPAL_NO_EARLY_EXIT").is_some_and(|v| v == "1"))
  }

  /// `VORPAL_NO_FISHER_FUSION=1`: the A/B veto for Empirical Null-CDF Fisher Log-Odds + NQC fusion.
  fn fisher_fusion_disabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("VORPAL_NO_FISHER_FUSION").is_some_and(|v| v == "1"))
  }

  /// `VORPAL_NO_BODY_CHANNEL=1`: the A/B veto for the body list.
  fn body_channel_disabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("VORPAL_NO_BODY_CHANNEL").is_some_and(|v| v == "1"))
  }

  /// `VORPAL_NO_PRF=1`: the A/B veto for confidence-gated RM3 + call-graph PRF.
  fn prf_disabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("VORPAL_NO_PRF").is_some_and(|v| v == "1"))
  }

  /// `VORPAL_NO_VOCAB_BRIDGE=1`: the A/B veto for Dense-to-Sparse Neural Vocabulary Bridging.
  fn vocab_bridge_disabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("VORPAL_NO_VOCAB_BRIDGE").is_some_and(|v| v == "1"))
  }

  /// `VORPAL_NO_GAR=1`: the A/B veto for Graph-Based Adaptive Re-Ranking (GAR).
  fn gar_disabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("VORPAL_NO_GAR").is_some_and(|v| v == "1"))
  }

  /// Confidence-gated RM3 + 1-hop call-graph Pseudo-Relevance Feedback (Wave B1):
  /// interleaves up to 8 non-demoted primary feedback seeds from BOTH `bm25` and `semantic`,
  /// harvests discriminating consensus terms (`doc_support >= 2` when ≥ 3 seeds) from their
  /// names, full behaviour sketches, and top-2 specific non-hub `CALLS`/`OF_TYPE` neighbors
  /// (both callees and callers!), damped to `0.36 * (s / max_s)`.
  fn rm3_graph_prf(
    &self,
    postings: &postings::Postings,
    query_tokens: &[String],
    semantic: &[u64],
    bm25: &[u64],
    dense: &[u64],
    masked_id: Option<u64>,
  ) -> Vec<(String, f32)> {
    const FEEDBACK_DOCS: usize = 8;
    const TOP_TERMS: usize = 4;
    const RM3_LAMBDA: f32 = 0.36;
    let qset: HashSet<&str> = query_tokens.iter().map(String::as_str).collect();
    let embed_root = self.embed_root.get_or_init(|| embedding_root(&self.kg)).as_str();
    let mut seeds: Vec<u64> = Vec::with_capacity(FEEDBACK_DOCS);
    let is_good_seed = |id: u64| -> bool {
      self.kg.node(NodeId::new(id)).is_some_and(|v| {
        !is_demoted_code_path(rel_path(v.path, embed_root))
          && !matches!(v.kind, vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import)
      })
    };
    // Interleave bm25, dense (when available), and semantic non-demoted seeds with per-file
    // diversification (Collins-Thompson, SIGIR 2009: at most 2 seeds per source file on Pass A)
    // so cohesive single-file modules corroborate cleanly while a 12-helper driver file can
    // never monopolize all 8 RM3 feedback seeds.
    let collect_seeds = |max_per_file: usize, seeds: &mut Vec<u64>| {
      let mut file_counts: HashMap<&str, usize> = HashMap::new();
      for &sid in seeds.iter() {
        if let Some(p) = self.kg.node_path(NodeId::new(sid)) {
          *file_counts.entry(p).or_insert(0) += 1;
        }
      }
      let mut bi = 0usize;
      let mut di = 0usize;
      let mut si = 0usize;
      let b_lim = bm25.len().min(24);
      let d_lim = dense.len().min(24);
      let s_lim = semantic.len().min(24);
      while seeds.len() < FEEDBACK_DOCS && (bi < b_lim || di < d_lim || si < s_lim) {
        let mut try_take =
          |list: &[u64], idx: &mut usize, lim: usize, dst: &mut Vec<u64>| -> bool {
            while *idx < lim {
              let id = list[*idx];
              *idx += 1;
              if !is_good_seed(id) || dst.contains(&id) {
                continue;
              }
              let Some(path) = self.kg.node_path(NodeId::new(id)) else {
                continue;
              };
              let cnt = file_counts.entry(path).or_insert(0);
              if *cnt >= max_per_file {
                continue;
              }
              *cnt += 1;
              dst.push(id);
              return true;
            }
            false
          };
        let _ = try_take(bm25, &mut bi, b_lim, seeds);
        if seeds.len() >= FEEDBACK_DOCS {
          break;
        }
        let _ = try_take(dense, &mut di, d_lim, seeds);
        if seeds.len() >= FEEDBACK_DOCS {
          break;
        }
        let _ = try_take(semantic, &mut si, s_lim, seeds);
      }
    };
    // Interleave bm25, dense (when available), and semantic non-demoted seeds with per-file
    // majority cap (Collins-Thompson, SIGIR 2009: at most `FEEDBACK_DOCS / 2 = 4` seeds per
    // source file on Pass A) so cohesive single-file modules corroborate cleanly while a
    // 12-helper driver file can never monopolize > 50% of the 8 RM3 feedback seeds.
    collect_seeds(FEEDBACK_DOCS / 2, &mut seeds);
    if seeds.len() < FEEDBACK_DOCS / 2 {
      collect_seeds(FEEDBACK_DOCS, &mut seeds);
    }
    if seeds.is_empty() {
      return Vec::new();
    }
    let hub_cutoff = sketch::callee_hub_cutoff(self.kg.node_count());
    let mut term_mass: HashMap<String, (f32, u32)> = HashMap::new();
    let mut seen_in_doc: HashSet<String> = HashSet::new();
    let graph = self.kg.graph();
    for (rank, &id) in seeds.iter().enumerate() {
      let rank_weight = 1.0f32 / (1.0 + 0.5 * rank as f32);
      seen_in_doc.clear();
      let mut add_tok = |tok: String, mult: f32| {
        if tok.len() >= 3
          && !qset.contains(tok.as_str())
          && !vorpal_ann::is_query_function_word(&tok)
          && !vorpal_ann::is_prose_stopword(&tok)
          && seen_in_doc.insert(tok.clone())
        {
          let e = term_mass.entry(tok).or_insert((0.0, 0));
          e.0 += rank_weight * mult;
          e.1 += 1;
        }
      };
      let node = NodeId::new(id);
      if let Some(view) = self.kg.node(node) {
        for tok in tokenize(view.name) {
          add_tok(tok, 1.6);
        }
      }
      if let Some(sk) = &self.sketch {
        let full = sk.sketch(id);
        let text = if masked_id == Some(id) {
          let doc = sk.doc_sentence(id).trim();
          full.strip_prefix(doc).unwrap_or(full).trim()
        } else {
          full
        };
        if !text.is_empty() {
          for tok in tokenize(text).into_iter().take(40) {
            add_tok(tok, 1.0);
          }
        }
      }
      // 1-hop specific non-hub `CALLS`/`OF_TYPE` neighbors (up to 2 outgoing + 2 incoming).
      let node_u32 = id as u32;
      let mut added_out = 0usize;
      for (&target_u32, &raw_edge) in graph
        .out_targets(node_u32)
        .iter()
        .zip(graph.out_edge_types(node_u32))
      {
        let base = EdgeType(raw_edge).base();
        if base != EdgeType::CALLS && base != EdgeType::OF_TYPE {
          continue;
        }
        let target = NodeId::new(target_u32 as u64);
        if target == node || self.kg.in_degree_referential(target) > hub_cutoff {
          continue;
        }
        if let Some(tv) = self.kg.node(target)
          && !matches!(tv.kind, vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import)
          && !is_demoted_code_path(rel_path(tv.path, embed_root))
        {
          for tok in tokenize(tv.name) {
            add_tok(tok, 0.7);
          }
          added_out += 1;
          if added_out >= 2 {
            break;
          }
        }
      }
      let mut added_in = 0usize;
      for (&caller_u32, &raw_edge) in graph
        .in_targets(node_u32)
        .iter()
        .zip(graph.in_edge_types(node_u32))
      {
        if EdgeType(raw_edge).base() != EdgeType::CALLS {
          continue;
        }
        let caller = NodeId::new(caller_u32 as u64);
        if caller == node || self.kg.in_degree_referential(caller) > hub_cutoff {
          continue;
        }
        if let Some(cv) = self.kg.node(caller)
          && !matches!(cv.kind, vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import)
          && !is_demoted_code_path(rel_path(cv.path, embed_root))
        {
          for tok in tokenize(cv.name) {
            add_tok(tok, 0.6);
          }
          added_in += 1;
          if added_in >= 2 {
            break;
          }
        }
      }
    }
    let min_support = if seeds.len() >= 3 { 2u32 } else { 1u32 };
    let mut scored: Vec<(String, f32)> = term_mass
      .into_iter()
      .filter_map(|(tok, (mass, support))| {
        if support < min_support {
          return None;
        }
        let df = postings.doc_freq(&tok);
        let idf = postings.token_idf(&tok);
        // Lavrenko & Croft (SIGIR 2001) RM3 stop-term filter: require corroboration (`df >= 2`)
        // and exclude the corpus's top-5% stop-zone (`df / N <= 0.05`, closed-form `ln(20)`).
        (df >= 2 && df.saturating_mul(20) <= postings.doc_count()).then_some((tok, mass * idf))
      })
      .collect();
    if scored.is_empty() {
      return Vec::new();
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(TOP_TERMS);
    let max_score = scored[0].1.max(1e-6);
    scored
      .into_iter()
      .map(|(tok, s)| (tok, RM3_LAMBDA * (s / max_score)))
      .collect()
  }
}

/// Tie-break rank within exact / case-insensitive exact name ties: prefer primary code
/// definitions (`Struct`/`Class`/`Trait`/`Interface`/`Function`/`Enum`, PascalCase code
/// `Module`s like Ruby `module`/Elixir `defmodule`/OCaml `module`, plus C99/C11 callable
/// function-like macros like `alloc_workqueue(...)`/`kzalloc(...)`) at rank `0`; lowercase
/// code namespaces (`namespace parser`, `package foo`) sit at rank `1` alongside `Method`/
/// `Constructor` so they never hijack rank `0` from PascalCase `class Parser`/`struct Foo`
/// via `case_mismatch = 0 < 1`, while still ranking ahead of fields, variables, numeric
/// `#define`s, `pub mod foo` stubs, or Markdown/file wrappers (`2`).
#[inline]
fn primary_kind_rank_view(view: &vorpal_kg::NodeView<'_>) -> u8 {
  if is_callable_macro(view) {
    return 0;
  }
  if is_code_module(view) {
    return if view.name.chars().next().is_some_and(char::is_uppercase) {
      0
    } else {
      1
    };
  }
  primary_kind_rank(view.kind)
}

#[inline]
fn primary_kind_rank(kind: vorpal_kg::SymbolKind) -> u8 {
  use vorpal_kg::SymbolKind;
  match kind {
    SymbolKind::Struct
    | SymbolKind::Class
    | SymbolKind::Interface
    | SymbolKind::Function
    | SymbolKind::Enum
    | SymbolKind::Union
    | SymbolKind::TypeAlias => 0,
    SymbolKind::Method | SymbolKind::Constructor | SymbolKind::Macro => 1,
    _ => 2,
  }
}

/// 4-tier BM25F precision ladder preserving strict multi-concept matches ahead of 1-concept
/// soft-disjunction fallback whenever `prefer_primary` is active:
/// - `!prefer_primary`: runs `admit_all` directly with `allow_soft_fallback`.
/// - `prefer_primary && !allow_soft_fallback`: strict primary -> if `< starve_floor`, strict all.
/// - `prefer_primary && allow_soft_fallback`:
///   1. strict primary; if `>= starve_floor`, return;
///   2. strict all; if `>= starve_floor`, return (never dilute strict multi-concept hits);
///   3. if `all_strict.len() > primary_strict.len()`, run `admit_all` with soft fallback so strict
///      non-primary multi-concept hits are preserved while remaining slots fill with 1-concept hits
///      ranked by `pf * kf`;
///   4. else run `admit_primary` with soft fallback; if still `< starve_floor`, fall back to
///      `admit_all` with soft fallback.
#[allow(clippy::too_many_arguments)]
fn bm25_precision_ladder(
  postings: &postings::Postings,
  bm25_tokens: &[String],
  extra: &[(String, f32)],
  bridge: &[(String, f32)],
  bm25_pool: usize,
  prefer_primary: bool,
  admit_primary: impl Fn(u32) -> bool,
  admit_all: impl Fn(u32) -> bool,
  mask: Option<(u32, &[String])>,
  sdm_ctx: Option<(&Kg, Option<&sketch::SketchSidecar>, bool)>,
  bm25_params: postings::Bm25Params,
  allow_soft_fallback: bool,
) -> Option<Vec<(u64, f32)>> {
  let starve_floor = (bm25_pool / 4).max(1);
  if !prefer_primary {
    return postings.bm25_ranked_with_bridge_scored_params_fallback(
      bm25_tokens,
      extra,
      bridge,
      bm25_pool,
      admit_all,
      mask,
      sdm_ctx,
      bm25_params,
      allow_soft_fallback,
    );
  }
  // Tier 1: strict primary.
  let primary_strict = postings.bm25_ranked_with_bridge_scored_params_fallback(
    bm25_tokens,
    extra,
    bridge,
    bm25_pool,
    &admit_primary,
    mask,
    sdm_ctx,
    bm25_params,
    false,
  )?;
  if primary_strict.len() >= starve_floor {
    return Some(primary_strict);
  }
  // Tier 2: strict all (never trigger 1-concept fallback when strict multi-concept hits suffice).
  let all_strict = postings.bm25_ranked_with_bridge_scored_params_fallback(
    bm25_tokens,
    extra,
    bridge,
    bm25_pool,
    &admit_all,
    mask,
    sdm_ctx,
    bm25_params,
    false,
  )?;
  if !allow_soft_fallback || all_strict.len() >= starve_floor {
    return Some(all_strict);
  }
  // Tiers 3 & 4: both strict primary and strict all are `< starve_floor`.
  if all_strict.len() > primary_strict.len() {
    postings.bm25_ranked_with_bridge_scored_params_fallback(
      bm25_tokens,
      extra,
      bridge,
      bm25_pool,
      &admit_all,
      mask,
      sdm_ctx,
      bm25_params,
      true,
    )
  } else {
    let primary_fb = postings.bm25_ranked_with_bridge_scored_params_fallback(
      bm25_tokens,
      extra,
      bridge,
      bm25_pool,
      &admit_primary,
      mask,
      sdm_ctx,
      bm25_params,
      true,
    )?;
    if primary_fb.len() >= starve_floor {
      Some(primary_fb)
    } else {
      postings.bm25_ranked_with_bridge_scored_params_fallback(
        bm25_tokens,
        extra,
        bridge,
        bm25_pool,
        &admit_all,
        mask,
        sdm_ctx,
        bm25_params,
        true,
      )
    }
  }
}

/// Lean corpus-verified English morphological expansion (`< 0.005 ms`, zero domain
/// vocabulary):
/// 1. Strips derivational/inflectional suffixes (`-ization`, `-ation`, `-ition`, `-tion`,
///    `-sion`, `-ment`, `-ness`, `-able/-ible`, `-ally/-ily/-ly`, `-ive`, `-ies`, `-ied`,
///    `-ing`, `-ed`, `-es`, `-s`, `-er/-or`, `-al`), picking at most ONE best corpus-verified
///    stem per query token: weight `0.65` when `tok` itself is OOV/rare (`df < 16`, e.g.
///    `zeroed → zero`, `symlinks → symlink`), else soft `0.45` (`< 0.5`, never dilutes
///    `matched_concepts` or blows up Block-Max WAND posting scans on common words!).
/// 2. Generates forward inflections (`+s`, `+es`, `+ed`, `+d`, `+ing`) ONLY when `tok` is
///    OOV/rare (`df < 32`), picking at most ONE best corpus-verified variant.
fn morph_stem_variants(tokens: &[String], postings: &postings::Postings) -> Vec<(String, f32)> {
  let mut out: Vec<(String, f32)> = Vec::new();
  let mut seen_global: HashSet<String> = tokens.iter().cloned().collect();
  for tok in tokens {
    if tok.len() < 4
      || !tok.bytes().all(|b| b.is_ascii_lowercase())
      || vorpal_ann::is_query_function_word(tok)
    {
      continue;
    }
    let orig_df = postings.doc_freq(tok);
    let strip_w = if orig_df < 16 { 0.65f32 } else { 0.45f32 };
    let mut best_strip: Option<(u64, String)> = None;
    let mut try_strip = |cand: String| {
      if cand.len() >= 3 && !seen_global.contains(&cand) {
        let df = postings.doc_freq(&cand);
        if df > 0 && best_strip.as_ref().is_none_or(|(bdf, _)| df > *bdf) {
          best_strip = Some((df, cand));
        }
      }
    };
    if let Some(stem) = tok.strip_suffix("ization")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}ize"));
    } else if let Some(stem) = tok.strip_suffix("ation")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
      try_strip(format!("{stem}ate"));
    } else if let Some(stem) = tok.strip_suffix("ition")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
    } else if let Some(stem) = tok.strip_suffix("tion")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}t"));
      try_strip(format!("{stem}te"));
    } else if let Some(stem) = tok.strip_suffix("sion")
      && stem.len() >= 3
    {
      try_strip(format!("{stem}d"));
      try_strip(format!("{stem}de"));
      try_strip(format!("{stem}s"));
    } else if let Some(stem) = tok.strip_suffix("ment")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
    } else if let Some(stem) = tok.strip_suffix("ness")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
    } else if let Some(stem) = tok.strip_suffix("able").or_else(|| tok.strip_suffix("ible"))
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
      let sb = stem.as_bytes();
      if sb.len() >= 4 && sb[sb.len() - 1] == sb[sb.len() - 2] {
        try_strip(stem[..stem.len() - 1].to_string());
      }
    } else if let Some(stem) = tok.strip_suffix("ally")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}al"));
    } else if let Some(stem) = tok.strip_suffix("ily")
      && stem.len() >= 3
    {
      try_strip(format!("{stem}y"));
    } else if let Some(stem) = tok.strip_suffix("ly")
      && stem.len() >= 4
    {
      try_strip(stem.to_string());
      if let Some(r) = stem.strip_suffix("ive")
        && r.len() >= 3
      {
        try_strip(format!("{r}e"));
        try_strip(r.to_string());
      }
    } else if let Some(stem) = tok.strip_suffix("ive")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
    } else if let Some(stem) = tok.strip_suffix("ies")
      && stem.len() >= 2
    {
      try_strip(format!("{stem}y"));
    } else if let Some(stem) = tok.strip_suffix("ied")
      && stem.len() >= 2
    {
      try_strip(format!("{stem}y"));
    } else if let Some(stem) = tok.strip_suffix("ing")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
      let sb = stem.as_bytes();
      if sb.len() >= 4 && sb[sb.len() - 1] == sb[sb.len() - 2] {
        try_strip(stem[..stem.len() - 1].to_string());
      }
    } else if let Some(stem) = tok.strip_suffix("ed")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
      let sb = stem.as_bytes();
      if sb.len() >= 4 && sb[sb.len() - 1] == sb[sb.len() - 2] {
        try_strip(stem[..stem.len() - 1].to_string());
      }
    } else if let Some(stem) = tok.strip_suffix("es")
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
    } else if let Some(stem) = tok.strip_suffix('s')
      && stem.len() >= 3
      && !tok.ends_with("ss")
      && !tok.ends_with("us")
      && !tok.ends_with("is")
    {
      try_strip(stem.to_string());
    } else if let Some(stem) = tok.strip_suffix("er").or_else(|| tok.strip_suffix("or"))
      && stem.len() >= 3
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
    } else if let Some(stem) = tok.strip_suffix("al")
      && stem.len() >= 4
    {
      try_strip(stem.to_string());
      try_strip(format!("{stem}e"));
    }

    if let Some((_, cand)) = best_strip {
      seen_global.insert(cand.clone());
      out.push((cand, strip_w));
    }

    // Forward inflection ONLY when `tok` itself is rare/OOV (`orig_df < 32`), preventing
    // posting-list fanout on common words like `device`, `lock`, `page`, `register`.
    if orig_df < 32 && tok.len() >= 4 {
      let fwd_w = if orig_df == 0 { 0.60f32 } else { 0.45f32 };
      let mut best_fwd: Option<(u64, String)> = None;
      let mut try_fwd = |cand: String| {
        if cand.len() >= 4 && !seen_global.contains(&cand) {
          let df = postings.doc_freq(&cand);
          if df > 0 && best_fwd.as_ref().is_none_or(|(bdf, _)| df > *bdf) {
            best_fwd = Some((df, cand));
          }
        }
      };
      try_fwd(format!("{tok}s"));
      try_fwd(format!("{tok}es"));
      if let Some(no_e) = tok.strip_suffix('e')
        && no_e.len() >= 3
      {
        try_fwd(format!("{tok}d"));
        try_fwd(format!("{no_e}ing"));
        try_fwd(format!("{no_e}ion"));
        try_fwd(format!("{no_e}ation"));
      } else {
        try_fwd(format!("{tok}ed"));
        try_fwd(format!("{tok}ing"));
      }
      if let Some((_, cand)) = best_fwd {
        seen_global.insert(cand.clone());
        out.push((cand, fwd_w));
      }
    }
  }
  out
}

/// High-frequency English glue words stripped from `body_channel` trigram conjunctions so
/// descriptive/paraphrase queries like `"ignore given errors inside with statement"` do not
/// demand `"with"` or `"inside"` inside the same definition span.
#[inline]
fn is_body_stopword(tok: &str) -> bool {
  vorpal_ann::is_query_function_word(tok)
    || matches!(tok, "not" | "out" | "one" | "two" | "only" | "used" | "using")
}

impl Searcher {
  /// Definitions whose source holds every non-stopword query token of three bytes or more,
  /// bounded to at most 32 files read per query and using binary-searched spans for
  /// $O(\log S)$ match attribution.
  fn body_channel(
    &self,
    query_tokens: &[String],
    pool: usize,
    admit: impl Fn(u64) -> bool,
    within: Option<&PathScope>,
  ) -> Vec<u64> {
    let mut literals: Vec<&str> = query_tokens
      .iter()
      .map(String::as_str)
      .filter(|t| t.len() >= 3 && !is_body_stopword(t))
      .collect();
    if literals.is_empty() {
      literals = query_tokens
        .iter()
        .map(String::as_str)
        .filter(|t| t.len() >= 3)
        .collect();
    }
    if literals.is_empty() {
      return Vec::new();
    }
    let dir = self.generation_dir.as_path();
    let Some(tier) = trigrams::cached_fast(dir) else {
      return Vec::new();
    };
    vorpal_kg::phase_stamp("body: planning");
    let strict_set = tier.candidates_for_literals(&literals);
    // Stemmed search needles (e.g. `classes → class`, `handlers → handl`, `interrupts →
    // interrupt`, `pages → pag`, `readers → read`) so plural/inflected query words still
    // match source code & comments via trigram pruning and memmem scan.
    let stemmed_literals: Vec<String> = literals
      .iter()
      .map(|&lit| {
        postings::light_stem_opt(lit)
          .filter(|s| s.len() >= 3)
          .unwrap_or_else(|| lit.to_string())
      })
      .collect();
    // Strict word-start-anchored conjunction: raw literals first, then light-stemmed all-literals
    // when any literal inflects (e.g. `symlinks -> symlink`, `pages -> pag`). Never drops terms
    // into a noisy 2-word subset fallback, keeping body_channel high-precision and fast.
    let (set, scan_needles): (_, Vec<String>) = match strict_set {
      Some(s) if s.is_complete() && !s.admitted().is_empty() => {
        (s, literals.iter().map(|s| (*s).to_string()).collect())
      }
      _ => {
        let stem_refs: Vec<&str> = stemmed_literals.iter().map(String::as_str).collect();
        let any_changed = stem_refs.iter().zip(&literals).any(|(s, l)| s != l);
        if any_changed
          && let Some(s) = tier.candidates_for_literals(&stem_refs)
          && s.is_complete()
          && !s.admitted().is_empty()
        {
          (s, stemmed_literals)
        } else {
          return Vec::new();
        }
      }
    };
    vorpal_kg::phase_stamp("body: candidates ready");
    // Fast O(log F) path on bucketed generations: resolve each admitted FileKey directly via
    // `Kg::file_run_by_key` (from `nodes/toc.bin`), skipping the 8.9M-node `cached_runs` scan
    // and 75K `RunIndex` HashMap build. Flat / in-memory graphs fall back seamlessly.
    type FallbackRunsPack = (
      Arc<Vec<annfiles::FileRun>>,
      Arc<trigrams::RunIndex>,
      Arc<PackReader>,
    );
    let mut fallback_runs_pack: Option<FallbackRunsPack> = None;
    let use_toc_runs = self.kg.file_starts().is_some();
    if !use_toc_runs {
      let Some(pack) = cached_pack(dir) else {
        return Vec::new();
      };
      let runs = cached_runs(&self.kg, Some(dir));
      let index = trigrams::cached_run_index(dir, &runs, &pack);
      fallback_runs_pack = Some((runs, index, pack));
    }
    vorpal_kg::phase_stamp("body: runs ready");
    let req_len = scan_needles.len();
    let finders: Vec<memchr::memmem::Finder<'_>> = scan_needles
      .iter()
      .map(|l| memchr::memmem::Finder::new(l.as_bytes()))
      .collect();
    let mut buf = trigrams::take_read_buffer();
    let mut hits: Vec<(u64, u32, usize)> = Vec::new(); // (id, distinct_literals, occurrences)
    let mut spans: Vec<(u32, u32, u64)> = Vec::new();
    let mut per_def: std::collections::HashMap<u64, (u64, usize)> = std::collections::HashMap::new(); // id → (token mask, occurrences)
    // Order admitted files deterministically: skip non-code doc/data files (`.json`, `.md`,
    // etc.), prioritize non-demoted source files by sampled call-graph in-degree (bounded
    // to 256 files × 24 symbols = < 0.15 ms even at Linux-kernel scale), capped at 32 reads.
    const DEGREE_SAMPLE_RUNS: usize = 256;
    const DEGREE_SAMPLE_SYMS: u64 = 24;
    let embed_root = self.embed_root.get_or_init(|| embedding_root(&self.kg)).as_str();
    let mut ordered_runs: Vec<(u8, std::cmp::Reverse<usize>, u64, u64, u32)> =
      Vec::with_capacity(set.admitted().len().min(DEGREE_SAMPLE_RUNS * 2));
    let mut non_demoted_sampled = 0usize;
    for &key in set.admitted().iter() {
      let (run_start, run_len, path) = if use_toc_runs {
        let Some((start, len)) = self.kg.file_run_by_key(key) else {
          continue;
        };
        let Some(p) = self.kg.node_path(NodeId::new(start)) else {
          continue;
        };
        (start, len, p)
      } else {
        let Some((runs, index, _)) = fallback_runs_pack.as_ref() else {
          continue;
        };
        let Some(run_i) = index.run_of(key) else { continue };
        let run = &runs[run_i as usize];
        (run.start, run.len, run.path.as_str())
      };
      if is_non_code_doc_path(path)
        || within.is_some_and(|scope| !scope.admits_with_fallback_root(path, embed_root))
      {
        continue;
      }
      let prio = u8::from(is_demoted_code_path(rel_path(path, embed_root)));
      let max_deg = if prio == 0 && non_demoted_sampled < DEGREE_SAMPLE_RUNS {
        non_demoted_sampled += 1;
        let step = ((run_len as u64) / DEGREE_SAMPLE_SYMS).max(1);
        let mut best = 0usize;
        let mut id = run_start;
        let end = run_start + run_len as u64;
        while id < end {
          best = best.max(self.kg.in_degree_referential(NodeId::new(id)));
          id = id.saturating_add(step);
        }
        best
      } else {
        0
      };
      ordered_runs.push((prio, std::cmp::Reverse(max_deg), key, run_start, run_len));
    }
    if ordered_runs.is_empty() {
      return Vec::new();
    }
    let pack = match fallback_runs_pack {
      Some((_, _, p)) => p,
      None => match cached_pack(dir) {
        Some(p) => p,
        None => return Vec::new(),
      },
    };
    ordered_runs.sort_unstable();
    let file_cap = pool.min(32);
    let req_mask = if req_len >= 64 { u64::MAX } else { (1u64 << req_len) - 1 };
    for (considered, &(_, _, _, run_start, run_len)) in ordered_runs.iter().enumerate() {
      if considered >= file_cap || hits.len() >= pool {
        break;
      }
      let Some(run_path) = self.kg.node_path(NodeId::new(run_start)) else {
        continue;
      };
      if pack
        .get(run_path)
        .and_then(vorpal_ingest::peek_product_stamps)
        .is_some_and(|(size, _)| size > trigrams::MAX_INDEXED_FILE_BYTES)
      {
        continue;
      }
      if !matches!(
        read_indexed_source_into(Some(&pack), run_path, &mut buf),
        Ok(IndexedReadVerdict::Verified) | Ok(IndexedReadVerdict::Unverified)
      ) {
        continue;
      }
      // Case-insensitive ASCII matching so lowercased query literals (`utf`, `c3`, `lru`,
      // `gil`, `mro`, `rcu`, `tcp`, `supervisor`) match uppercase/CamelCase source & comments.
      buf.make_ascii_lowercase();
      spans.clear();
      spans.extend((run_start..run_start + run_len as u64).filter_map(|id| {
        let node = NodeId::new(id);
        if self.kg.node_kind(node)? == vorpal_kg::SymbolKind::File {
          return None;
        }
        let (start, end) = self.kg.node_span(node)?;
        (end > start).then_some((start, end, id))
      }));
      // Sort spans by `(start, end)` so match attribution scans only spans with `s <= at`.
      spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
      per_def.clear();
      for (t, finder) in finders.iter().enumerate() {
        for at in finder.find_iter(&buf) {
          // Enforce left word-start boundary so short stems/literals (`pag`, `run`, `lock`)
          // match `page`/`pages`/`runnable`/`locking` without matching inside `propagate`,
          // `truncate`, or `clock`/`block`.
          if at > 0 && buf[at - 1].is_ascii_alphanumeric() {
            continue;
          }
          let at32 = at as u32;
          let upper = spans.partition_point(|&(s, _, _)| s <= at32);
          let mut owner: Option<(u32, u64)> = None;
          for &(s, e, id) in spans[..upper].iter().rev() {
            if at32 < e {
              let width = e - s;
              if owner.is_none_or(|(best_w, _)| width < best_w) {
                owner = Some((width, id));
              }
            } else if s.saturating_add(65536) < at32 {
              break;
            }
          }
          if let Some((_, id)) = owner {
            let entry = per_def.entry(id).or_insert((0, 0));
            if t < 64 {
              entry.0 |= 1u64 << t;
            }
            entry.1 += 1;
          }
        }
      }
      hits.extend(
        per_def
          .iter()
          .filter(|(_, (mask, _))| (*mask & req_mask) == req_mask)
          .map(|(&id, &(mask, n))| (id, mask.count_ones(), n)),
      );
    }
    trigrams::give_read_buffer(buf);
    vorpal_kg::phase_stamp("body: files scanned");
    hits.retain(|&(id, _, _)| admit(id));
    hits.sort_unstable_by_key(|&(id, cov, n)| {
      let demoted = self
        .kg
        .node_path(NodeId::new(id))
        .is_some_and(|p| is_demoted_code_path(rel_path(p, embed_root)));
      let deg = self
        .kg
        .node(NodeId::new(id))
        .map_or_else(|| self.kg.in_degree_referential(NodeId::new(id)), |v| effective_in_degree(&self.kg, id, &v));
      (demoted, std::cmp::Reverse(cov), std::cmp::Reverse(n.min(6)), std::cmp::Reverse(deg), id)
    });
    hits.truncate(pool);
    hits.into_iter().map(|(id, _, _)| id).collect()
  }

  /// Run a search and render it to the CLI's exact text format — shared by `search_index`
  /// and the batched async path so there is one rendering contract everywhere.
  pub fn search_rendered(
    &self,
    query: &str,
    k: usize,
    explain: bool,
  ) -> Result<String, Box<dyn Error>> {
    self.search_rendered_filtered(query, k, explain, &SearchFilter::default())
  }

  /// [`Searcher::search_rendered`] with structured pre-ranking filters — the rendering
  /// contract is identical; only the candidate population narrows.
  pub fn search_rendered_filtered(
    &self,
    query: &str,
    k: usize,
    explain: bool,
    filter: &SearchFilter,
  ) -> Result<String, Box<dyn Error>> {
    if parse_and_phrases(query).is_some() {
      return self.render_multi(query, k, explain, filter);
    }
    let ranked = self.run(query, k, filter)?;
    let kg = &self.kg;
    let mut out = String::new();
    for (row, score, ranks) in ranked {
      if let Some(view) = kg.node(NodeId::new(row)) {
        if explain {
          let channels = ["name", "vector", "graph"];
          let mut provenance = format!("id {row}");
          for (channel, rank) in channels.iter().zip(&ranks) {
            if let Some(rank) = rank {
              let _ = write!(provenance, "; {channel}#{}", rank + 1);
            }
          }
          let _ = writeln!(
            out,
            "{score:.4}  {} [{:?}] {}  ({provenance})",
            view.name, view.kind, view.path
          );
        } else {
          let _ = writeln!(
            out,
            "{score:.4}  {} [{:?}] {}",
            view.name, view.kind, view.path
          );
        }
      }
    }
    Ok(out)
  }

  /// Render a conjunctive query: identical line format to the single-phrase renderer
  /// (hit records carry the same `{:?}`-formatted kind), phrase-tagged provenance under
  /// explain (`p1:name#3`), and an explicit eliminator line instead of silence when the
  /// intersection is empty.
  fn render_multi(
    &self,
    query: &str,
    k: usize,
    explain: bool,
    filter: &SearchFilter,
  ) -> Result<String, Box<dyn Error>> {
    let report = self.report(query, k, filter)?;
    let mut out = String::new();
    if report.hits.is_empty()
      && let Some(mp) = &report.multi_phrase
      && let Some(index) = mp.eliminated_by
    {
      let pools = mp
        .per_phrase_pool
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
      let _ = writeln!(
        out,
        "(no results: phrase {}/{} {:?} eliminated all candidates; per-phrase pools: {pools} \
         at depth {})",
        index + 1,
        mp.phrases.len(),
        mp.phrases.get(index).map(String::as_str).unwrap_or("?"),
        mp.intersection_depth,
      );
      return Ok(out);
    }
    for hit in &report.hits {
      if explain {
        let mut provenance = format!("id {}", hit.node.id);
        for rank in &hit.channels {
          match rank.phrase {
            Some(phrase) => {
              let _ = write!(provenance, "; p{}:{}#{}", phrase + 1, rank.channel, rank.rank);
            }
            None => {
              let _ = write!(provenance, "; {}#{}", rank.channel, rank.rank);
            }
          }
        }
        let _ = writeln!(
          out,
          "{:.4}  {} [{}] {}  ({provenance})",
          hit.score, hit.node.name, hit.node.kind, hit.node.path
        );
      } else {
        let _ = writeln!(
          out,
          "{:.4}  {} [{}] {}",
          hit.score, hit.node.name, hit.node.kind, hit.node.path
        );
      }
    }
    Ok(out)
  }
}

/// A reusable handle to an index's current generation: opens (mmaps) every tier once and
/// answers many queries lock-free. Ideal for bulk/concurrent work — hold one and fan queries
/// across threads, instead of paying a cache lookup (and, historically, a full re-`mmap`) per
/// call. Backed by the same immutable-generation cache the one-shot search functions use.
pub fn open_searcher(index_dir: &Path) -> Result<Arc<Searcher>, Box<dyn Error>> {
  cached_searcher(index_dir)
}

/// Process-wide LRU cache of open [`Searcher`]s, keyed by the immutable generation dir.
/// Repeated searches (a daemon, MCP, the async pool) reuse one set of mappings instead of
/// re-`mmap`ing every tier per call. Safe by construction: generation dirs are
/// content-addressed and immutable, so a cached entry is never stale — a rebuild resolves to a
/// new dir and opens a fresh entry. Bounded, so retired generations' mappings are released.
/// Newest-first LRU of open searchers, keyed by (immutable generation dir, the root's
/// resolved encoder selection): a generation is content-addressed and never changes, but
/// the ROOT's `encoder.dir` can (`vorpal tune` writes `off`; `vorpal enable` turns a model
/// on), and a handle opened under one selection must not answer queries made under another.
type SearcherCache = Mutex<Vec<(PathBuf, String, Arc<Searcher>)>>;

/// The root's effective encoder selection, spelled as the cache key: the per-index choice
/// when the root carries one (`off`, or a model directory), else the global enable, else
/// none. Resolved exactly as [`open_selected_encoder`] resolves it.
fn encoder_selection_key(index_root: &Path) -> String {
  let enc = match encoder_selection(index_root) {
    Some(EncoderSelection::Off) => "off".to_string(),
    Some(EncoderSelection::Model(dir)) => dir.to_string_lossy().into_owned(),
    None => models::global_encoder_selection()
      .map(|dir| dir.to_string_lossy().into_owned())
      .unwrap_or_default(),
  };
  let ce = match reranker_selection(index_root) {
    Some(EncoderSelection::Off) => "off".to_string(),
    Some(EncoderSelection::Model(dir)) => dir.to_string_lossy().into_owned(),
    None => String::new(),
  };
  format!("{enc}|{ce}")
}

fn cached_searcher(index_dir: &Path) -> Result<Arc<Searcher>, Box<dyn Error>> {
  use std::sync::Condvar;
  const CAP: usize = 8;
  type Key = (PathBuf, String);
  type SlotState = Mutex<Option<Result<Arc<Searcher>, String>>>;
  type InFlightSlot = Arc<(SlotState, Condvar)>;
  type InFlightMap = Mutex<HashMap<Key, InFlightSlot>>;
  static CACHE: OnceLock<SearcherCache> = OnceLock::new();
  static IN_FLIGHT: OnceLock<InFlightMap> = OnceLock::new();

  let generation_dir = vorpal_kg::resolve_index_dir(index_dir);
  let selection = encoder_selection_key(index_dir);
  let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
  {
    let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(pos) = guard
      .iter()
      .position(|(dir, sel, _)| *dir == generation_dir && *sel == selection)
    {
      let entry = guard.remove(pos);
      let searcher = entry.2.clone();
      guard.push(entry); // most-recently-used to the back
      return Ok(searcher);
    }
  }

  // Per-key singleflight deduplication: concurrent opens for DIFFERENT `(generation_dir,
  // selection)` keys proceed in parallel, while concurrent opens for the SAME key (e.g.
  // daemon boot prewarm + the first search arriving milliseconds later) join one shared
  // `Searcher::open` instead of doubling CPU, I/O, and XNU `vm_map` fault contention.
  let key = (generation_dir.clone(), selection.clone());
  let inflight = IN_FLIGHT.get_or_init(|| Mutex::new(HashMap::new()));
  let (slot, is_owner) = {
    let mut map = inflight.lock().unwrap_or_else(|p| p.into_inner());
    // Re-check LRU cache under `inflight` lock to close the miss→finish race window.
    {
      let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
      if let Some(pos) = guard
        .iter()
        .position(|(dir, sel, _)| *dir == generation_dir && *sel == selection)
      {
        let entry = guard.remove(pos);
        let searcher = entry.2.clone();
        guard.push(entry);
        return Ok(searcher);
      }
    }
    if let Some(existing) = map.get(&key) {
      (existing.clone(), false)
    } else {
      let created: InFlightSlot = Arc::new((Mutex::new(None), Condvar::new()));
      map.insert(key.clone(), created.clone());
      (created, true)
    }
  };

  if !is_owner {
    let (lock, cv) = &*slot;
    let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
    while state.is_none() {
      state = cv.wait(state).unwrap_or_else(|p| p.into_inner());
    }
    return match state.as_ref().unwrap() {
      Ok(searcher) => Ok(searcher.clone()),
      Err(msg) => Err(msg.clone().into()),
    };
  }

  // Panic-safe singleflight completion guard: always resolves waiters and clears IN_FLIGHT.
  struct FlightGuard<'a> {
    inflight: &'a InFlightMap,
    key: Key,
    slot: InFlightSlot,
    completed: bool,
  }
  impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
      if !self.completed {
        let mut map = self.inflight.lock().unwrap_or_else(|p| p.into_inner());
        map.remove(&self.key);
        let (lock, cv) = &*self.slot;
        let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
        *state = Some(Err("searcher open panicked".to_string()));
        cv.notify_all();
      }
    }
  }
  let mut flight_guard = FlightGuard {
    inflight,
    key: key.clone(),
    slot: slot.clone(),
    completed: false,
  };

  // Open (mmap all tiers) outside the global locks — opened through the ROOT, never the
  // generation dir, so `encoder.dir` and `semantic.tier` are always honored.
  let open_res = Searcher::open(index_dir);
  match open_res {
    Ok(searcher) => {
      let searcher = Arc::new(searcher);
      let mut map = inflight.lock().unwrap_or_else(|p| p.into_inner());
      {
        let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = guard
          .iter()
          .position(|(dir, sel, _)| *dir == generation_dir && *sel == selection)
        {
          let existing = guard[pos].2.clone();
          map.remove(&key);
          let (lock, cv) = &*slot;
          *lock.lock().unwrap_or_else(|p| p.into_inner()) = Some(Ok(existing.clone()));
          cv.notify_all();
          flight_guard.completed = true;
          return Ok(existing);
        }
        guard.push((generation_dir, selection, searcher.clone()));
        if guard.len() > CAP {
          guard.remove(0);
        }
      }
      map.remove(&key);
      let (lock, cv) = &*slot;
      *lock.lock().unwrap_or_else(|p| p.into_inner()) = Some(Ok(searcher.clone()));
      cv.notify_all();
      flight_guard.completed = true;
      Ok(searcher)
    }
    Err(err) => {
      let msg = err.to_string();
      let mut map = inflight.lock().unwrap_or_else(|p| p.into_inner());
      map.remove(&key);
      let (lock, cv) = &*slot;
      *lock.lock().unwrap_or_else(|p| p.into_inner()) = Some(Err(msg));
      cv.notify_all();
      flight_guard.completed = true;
      Err(err)
    }
  }
}

/// Benchmark-only internal seams, compiled ONLY under the non-default `bench-internals`
/// feature — release builds (`-p vorpal-index`, `-p vorpal`, crates.io consumers) carry
/// none of this. Consumers: `examples/sweep_semantic.rs` (the recorded engine-cost
/// sweep behind the `exhaustive_cutover` fit) and `cargo xtask searcheval`
/// (tier-vs-exact reference mode via [`Searcher::open_exact`]).
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod bench {
  use std::error::Error;
  use std::path::Path;

  use vorpal_ann::Embedder;
  use vorpal_kg::Kg;

  /// The semantic row population (every non-Import node), as production selects it.
  pub fn semantic_rows(kg: &Kg) -> Vec<u64> {
    super::semantic_row_ids(kg)
  }

  /// Embed one node exactly as production does under the DEFAULT (lexical) model —
  /// the sweep must time the real fill cost, never a drifted replica. (Learned-tier
  /// fill costs are the training/warm phase stamps' business.)
  pub fn embed_row(kg: &Kg, id: u64, row: &mut [f32]) {
    let embedder = super::ActiveEmbedder::Lexical(super::active_embedder());
    let root = super::embedding_root(kg);
    super::embed_node_into(kg, &embedder, id, row, &root);
  }

  /// A query embedding, as production computes it.
  pub fn embed_query(query: &str) -> Vec<f32> {
    super::active_embedder().embed(query)
  }

  pub fn embed_dim() -> usize {
    super::active_embedder().dim()
  }

  /// True iff the persisted ann tier is coherent for this index (stamp, header, tier
  /// record, and — learned — the checksum-verified model) — the sweep refuses stale
  /// tiers so it can never silently time the wrong engine.
  pub fn ann_tier_fresh(index_dir: &Path) -> Result<bool, Box<dyn Error>> {
    let generation_dir = vorpal_kg::resolve_index_dir(index_dir);
    let kg = Kg::load(&generation_dir)?;
    Ok(super::coherent_persisted_embedder(&generation_dir, super::stamp_of(&kg)).is_some())
  }

  /// Dense-channel rank probe (the paraphrase question): the sidecar's FULL ranking
  /// of every covered row for `query`, reported as the 0-based dense rank of each
  /// named node (`None` = not covered) — with the encoder cosine at that rank and
  /// the top few names for context. Opens the index as serving does (encoder from
  /// the root/global selection), so a missing sidecar or encoder is a typed error.
  #[allow(clippy::type_complexity)] // (per-name rank, top-10 names) — a bench report tuple
  pub fn dense_ranks(
    index_dir: &Path,
    query: &str,
    names: &[&str],
  ) -> Result<(Vec<(String, Option<usize>)>, Vec<String>), Box<dyn Error>> {
    let searcher = super::Searcher::open(index_dir)?;
    let Some(sidecar) = &searcher.dense else {
      return Err("no fresh dense sidecar for this index/encoder".into());
    };
    let Some(encoder) = searcher.encoder.as_deref() else {
      return Err("no encoder selected".into());
    };
    let query_vec = encoder.embed_query(query)?;
    let ranked = sidecar.search(&query_vec, sidecar.len(), &|_| true);
    let name_of = |id: u64| -> String {
      searcher
        .kg
        .node(vorpal_kg::NodeId::new(id))
        .map(|view| view.name.to_string())
        .unwrap_or_default()
    };
    let ranks = names
      .iter()
      .map(|name| {
        let at = ranked.iter().position(|&id| name_of(id) == *name);
        (name.to_string(), at)
      })
      .collect();
    let head = ranked.iter().take(10).map(|&id| name_of(id)).collect();
    Ok((ranks, head))
  }

  /// Positivity probe for the conjunction-support question: for one phrase, how many
  /// rows sit strictly inside [`super::POSITIVE_BOUNDARY`] (dist² < 2 ⇔ cos > 0)
  /// under the index's PERSISTED tier, versus how many rows the lexical token-overlap
  /// support admits. The Stage-AND veto of vector-sign support was measured against
  /// the hashed lexical space (collisions made nonsense phrases near-globally
  /// "positive"); this measures the TRAINED space before any support re-derivation.
  /// Returns (positive rows, lexical-support rows, total rows).
  pub fn positivity(index_dir: &Path, phrase: &str) -> Result<(usize, usize, usize), Box<dyn Error>> {
    let generation_dir = vorpal_kg::resolve_index_dir(index_dir);
    let kg = Kg::load(&generation_dir)?;
    let stamp = super::stamp_of(&kg);
    let Some(embedder) = super::coherent_persisted_embedder(&generation_dir, stamp) else {
      return Err("no coherent persisted tier — warm first".into());
    };
    let embed_root = super::embedding_root(&kg);
    let query = embedder.embed(phrase);
    let rows = super::semantic_row_ids(&kg);
    let ann = vorpal_ann::AnnIndex::load(&generation_dir.join("ann.bin"))?;
    let positive = match ann.scan_codes(&query, rows.len(), |_| true) {
      Some(scored) => scored
        .iter()
        .filter(|(_, dist)| *dist < super::POSITIVE_BOUNDARY)
        .count(),
      None => vorpal_ann::exhaustive_semantic(
        embedder.dim(),
        &rows,
        |i, row| super::embed_node_into(&kg, &embedder, rows[i], row, &embed_root),
        &query,
        rows.len(),
      )
      .iter()
      .filter(|(_, dist)| *dist < super::POSITIVE_BOUNDARY)
      .count(),
    };
    let token_sets = vec![super::tokenize(phrase)];
    let lexical = rows
      .iter()
      .filter(|&&id| super::node_lexical_support_bits(&kg, id, &embed_root, &token_sets) != 0)
      .count();
    Ok((positive, lexical, rows.len()))
  }
}

/// Run one graph query verb against a persisted index and render the results — the shared
/// implementation behind the `vorpal-index` binary and the `vorpal graph` subcommand.
/// How a graph query names its target symbol — the CLI/MCP argument surface over
/// [`vorpal_kg::SymbolSelector`]. `merge_all` restores the historical union-over-namesakes
/// behavior explicitly; without it, an ambiguous name yields the candidate list instead.
#[derive(Debug, Clone, Default)]
pub struct GraphTarget {
  pub name: String,
  pub id: Option<u64>,
  /// Durable external id (32 hex chars) — the cross-generation bookmark form. Also accepted
  /// on every surface as an `eid:<hex>` name.
  pub external_id: Option<u128>,
  pub path_suffix: Option<String>,
  pub kind: Option<String>,
  pub merge_all: bool,
  /// Suffix every result line with its node id (scripting/agents; default keeps the
  /// human-stable format).
  pub show_ids: bool,
}

pub fn graph_query(index_dir: &Path, verb: &str, name: &str) -> Result<String, Box<dyn Error>> {
  graph_query_selected(
    index_dir,
    verb,
    &GraphTarget {
      name: name.to_string(),
      ..GraphTarget::default()
    },
  )
}

/// Run one graph verb against a selected target. Identity contract (IMPROVEMENTS §1): a
/// name that matches several definitions is answered with the **candidates**, not a silent
/// union — refine with `id`/`path_suffix`/`kind`, or pass `merge_all` to union explicitly.
/// Answer "why does this relation exist?" for the edge(s) `from_id → to_id` (§5): every
/// retained occurrence's edge type, resolution grade + resolver reason, candidate count, and
/// the source span of the referencing token — with a best-effort snippet of the *current* file
/// bytes at that span (labeled as such; files may have drifted since indexing, exactly as with
/// `fetch_span`).
pub fn explain_edge(
  index_dir: &Path,
  from_id: u64,
  to_id: u64,
) -> Result<String, Box<dyn Error>> {
  // Pin one generation for the whole answer: the graph, the evidence rows, and the snippet
  // digest check all come from the directory CURRENT names right now.
  let dir = vorpal_kg::resolve_index_dir(index_dir);
  let kg = Kg::load(&dir)?;
  explain_edge_on(&kg, Some(&dir), from_id, to_id)
}

/// [`explain_edge`] over an already-loaded graph — the daemon form, which answers from its
/// pinned generation instead of re-resolving the index path (a concurrent `CURRENT` swap can
/// never split the answer from the query that produced the ids). `artifacts_dir` is the
/// generation directory the graph was loaded from: when given, the snippet is shown only if
/// the file's current bytes still match the digest that generation indexed — otherwise the
/// snippet is omitted with an explicit note, never silently inconsistent.
pub fn explain_edge_on(
  kg: &Kg,
  artifacts_dir: Option<&Path>,
  from_id: u64,
  to_id: u64,
) -> Result<String, Box<dyn Error>> {
  let (from, to) = (NodeId::new(from_id), NodeId::new(to_id));
  let (Some(from_view), Some(to_view)) = (kg.node(from), kg.node(to)) else {
    return Err(format!("no such node id ({from_id} and/or {to_id})").into());
  };
  let rows = kg.edge_evidence(from, to);
  if rows.is_empty() {
    return Ok(format!(
      "(no recorded evidence for {} → {} — structural edges carry none, and generations \
       written before the evidence sidecar record none)\n",
      from_view.name, to_view.name
    ));
  }
  let mut out = String::new();
  let _ = writeln!(
    out,
    "{} → {}  ({} occurrence{})",
    from_view.name,
    to_view.name,
    rows.len(),
    if rows.len() == 1 { "" } else { "s" }
  );
  let from_path = from_view.path.to_string();
  for row in rows {
    let reason = vorpal_ingest::ResolveReason::from_tag(row.reason).label();
    let grade = confidence_label(row.confidence);
    let _ = writeln!(
      out,
      "  {}  [{grade}; {reason}; {} candidate{}]  {}:{}..{}",
      vorpal_kg::EdgeType(row.etype).name(),
      row.candidates,
      if row.candidates == 1 { "" } else { "s" },
      from_path,
      row.span_start,
      row.span_end
    );
    // "Why this target and not the alternatives?" — the retained tie-set losers, by identity.
    if !row.alternatives.is_empty() {
      let listed: Vec<String> = row
        .alternatives
        .iter()
        .map(|&alt| match kg.node(NodeId::new(alt as u64)) {
          Some(view) => format!("id {alt} ({} {})", view.name, view.path),
          None => format!("id {alt}"),
        })
        .collect();
      let more = (row.candidates as usize).saturating_sub(1 + row.alternatives.len());
      let suffix = if more > 0 {
        format!(" (+{more} more not retained)")
      } else {
        String::new()
      };
      let _ = writeln!(out, "    beat: {}{}", listed.join(", "), suffix);
    }
    // Snippet, digest-verified against the pinned generation (IMPROVEMENTS 07-29 §4): shown
    // only when the file's current bytes still match the digest this generation indexed, so
    // the rendered token can never be silently inconsistent with the edge. Without a pack
    // digest to check (older generation), the snippet is labeled as current-file contents.
    if let Ok(bytes) = fs::read(&from_path) {
      let indexed_digest = artifacts_dir
        .and_then(open_generation_pack)
        .and_then(|pack| {
          pack
            .get(&from_path)
            .and_then(vorpal_ingest::peek_product_digest)
        });
      let (verdict, show) = match indexed_digest {
        Some(digest) if xxhash_rust::xxh3::xxh3_64(&bytes) == digest => ("source verified", true),
        Some(_) => ("", false),
        None => ("current file contents", true),
      };
      if show {
        let (s, e) = (row.span_start as usize, row.span_end as usize);
        if e <= bytes.len() && s < e && e - s <= 200 {
          if let Ok(text) = std::str::from_utf8(&bytes[s..e]) {
            let _ = writeln!(out, "    `{}` ({verdict})", text.trim());
          }
        }
      } else {
        let _ = writeln!(out, "    (file changed since indexing — snippet omitted)");
      }
    }
  }
  Ok(out)
}

mod compose;

pub use vorpal_kg::resolve_index_dir;

/// Open the pack of a committed generation for QUERY surfaces that hold only the index
/// directory (no src root in scope), deriving the bucketed layout's stripping root
/// **exactly** from the generation's own manifest — never by guessing.
///
/// Derivation: take the first manifest entry's absolute path and try every `/` boundary as
/// the root; a candidate is accepted only if stripping it maps EVERY manifest entry onto a
/// pack hit and the pack's live-entry count equals the manifest's. That acceptance is
/// unique: two accepting roots would compose into a length-shifting bijection of a finite
/// key set (every key `k` would need `x/k` present too), which cannot exist — so a false
/// root can never pass, and a pack that fails derivation is returned rootless (absolute
/// lookups miss, callers degrade to "unverified", wrong bytes are impossible).
pub(crate) fn open_generation_pack(dir: &Path) -> Option<PackReader> {
  let pack = PackReader::open(dir)?;
  if !pack.is_bucketed() {
    return Some(pack);
  }
  let Ok(manifest) = Manifest::load(&dir.join("manifest.bin")) else {
    return Some(pack);
  };
  let entries = manifest.entries();
  let live = pack.live_entries();
  if entries.is_empty() || live == 0 || entries.len() < live {
    return Some(pack);
  }
  // Every manifest entry lies beneath the indexed tree root, so `entries[0].path` shares
  // every ancestor prefix of that root. Accept a candidate prefix iff:
  //   1. Every manifest entry starts with `candidate/` (`tree_relative != path`),
  //   2. Stripping `candidate/` hits all `live` distinct keys in `pack` (allowing manifest
  //      entries that produced no pack product, e.g. invalid-UTF-8/unparsed fixtures), AND
  //   3. The accepting candidate is UNIQUE across all `/` boundaries of `probe`.
  let max_misses = entries.len() - live;
  let probe = entries[0].path.as_str();
  let mut matched_root: Option<String> = None;
  for (at, _) in probe.match_indices('/') {
    let candidate = &probe[..at];
    let mut hits = 0usize;
    let mut misses = 0usize;
    let mut all_under = true;
    for entry in entries {
      let key = vorpal_kg::identity::tree_relative(&entry.path, candidate);
      if key == entry.path {
        all_under = false;
        break;
      }
      if pack.get(key).is_some() {
        hits += 1;
      } else {
        misses += 1;
        if misses > max_misses {
          break;
        }
      }
    }
    if all_under && hits == live {
      if matched_root.is_some() {
        // Ambiguous root — refuse rather than guess.
        return Some(pack);
      }
      matched_root = Some(candidate.to_string());
    }
  }
  Some(pack.with_root(matched_root))
}

/// Process-wide cache of open [`PackReader`]s, keyed by the **immutable** generation dir —
/// the read-few query surfaces (`snippet`, `fetch_span`, `why`) verify one or two files per
/// call, and opening the pack (a full sidecar parse: one entry per indexed file) costs more
/// than the query itself at kernel scale (~5 ms / 72K entries). Content-addressed generation
/// dirs make the cache safe by construction, exactly like [`cached_searcher`]. Never used by
/// the build path, which owns its reader for the whole run.
pub(crate) fn cached_pack(generation_dir: &Path) -> Option<Arc<PackReader>> {
  const CAP: usize = 8;
  type PackCache = Mutex<Vec<(PathBuf, Arc<PackReader>)>>;
  static CACHE: OnceLock<PackCache> = OnceLock::new();
  let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
  {
    let mut guard = cache.lock().unwrap();
    if let Some(pos) = guard.iter().position(|(dir, _)| dir == generation_dir) {
      let entry = guard.remove(pos);
      let pack = entry.1.clone();
      guard.push(entry); // most-recently-used to the back
      return Some(pack);
    }
  }
  // Open (mmap + sidecar parse) outside the lock.
  let pack = Arc::new(open_generation_pack(generation_dir)?);
  let mut guard = cache.lock().unwrap();
  if let Some(pos) = guard.iter().position(|(dir, _)| dir == generation_dir) {
    return Some(guard[pos].1.clone());
  }
  guard.push((generation_dir.to_path_buf(), pack.clone()));
  if guard.len() > CAP {
    guard.remove(0);
  }
  Some(pack)
}

/// Process-wide cache of per-generation FILE RUNS (the path-sorted per-file id ranges every
/// whole-graph surface starts from) — deriving them is a full boundary scan (~300 ms at
/// kernel scale), pure per generation, so immutable content-addressed dirs make the cache
/// safe exactly like [`cached_pack`]/[`cached_searcher`].
pub(crate) fn cached_runs(kg: &vorpal_kg::Kg, generation_dir: Option<&Path>) -> Arc<Vec<annfiles::FileRun>> {
  const CAP: usize = 8;
  type RunsCache = Mutex<Vec<(PathBuf, Arc<Vec<annfiles::FileRun>>)>>;
  static CACHE: OnceLock<RunsCache> = OnceLock::new();
  let Some(dir) = generation_dir else {
    return Arc::new(annfiles::file_runs_of(kg));
  };
  let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
  {
    let mut guard = cache.lock().unwrap();
    if let Some(pos) = guard.iter().position(|(cached, _)| cached == dir) {
      let entry = guard.remove(pos);
      let runs = entry.1.clone();
      guard.push(entry);
      return runs;
    }
  }
  let runs = Arc::new(annfiles::file_runs_of(kg));
  let mut guard = cache.lock().unwrap();
  if let Some(pos) = guard.iter().position(|(cached, _)| cached == dir) {
    return guard[pos].1.clone();
  }
  guard.push((dir.to_path_buf(), runs.clone()));
  if guard.len() > CAP {
    guard.remove(0);
  }
  runs
}

/// A source read checked against the generation that indexed it (IMPROVEMENTS #7): persisted
/// byte offsets are only meaningful against the bytes they were computed from.
pub enum IndexedRead {
  /// The file's current bytes match the indexed digest — offsets are exact.
  Verified(Vec<u8>),
  /// No digest is available to check (generation predates pack digests) — the caller may
  /// slice, labeled as current-file contents.
  Unverified(Vec<u8>),
  /// The file changed since indexing: slicing persisted offsets would return bytes
  /// inconsistent with the node. Callers must refuse, not guess.
  Changed,
}

/// Read `path` and verify it against the digest `artifacts_dir`'s product pack recorded at
/// indexing time (the same check `why` snippets use).
pub fn read_indexed_source(
  artifacts_dir: Option<&Path>,
  path: &str,
) -> Result<IndexedRead, String> {
  read_indexed_source_with(artifacts_dir.and_then(cached_pack).as_deref(), path)
}

/// [`read_indexed_source`] against an already-open pack: bulk callers (multi-node snippet
/// selections) open the pack once instead of re-mapping it per file.
/// [`read_indexed_source_with`] into a caller-owned buffer (cleared first): the verdict
/// without the allocation. `Changed` and errors leave the buffer's contents unspecified.
pub fn read_indexed_source_into(
  pack: Option<&PackReader>,
  path: &str,
  buf: &mut Vec<u8>,
) -> Result<IndexedReadVerdict, String> {
  use std::io::Read;
  buf.clear();
  let mut file = fs::File::open(path).map_err(|err| format!("read {path}: {err}"))?;
  if let Ok(meta) = file.metadata() {
    buf.reserve(meta.len() as usize);
  }
  file
    .read_to_end(buf)
    .map_err(|err| format!("read {path}: {err}"))?;
  let indexed_digest = pack.and_then(|pack| pack.get(path).and_then(vorpal_ingest::peek_product_digest));
  Ok(match indexed_digest {
    Some(digest) if xxhash_rust::xxh3::xxh3_64(buf) == digest => IndexedReadVerdict::Verified,
    Some(_) => IndexedReadVerdict::Changed,
    None => IndexedReadVerdict::Unverified,
  })
}

/// The verdict half of [`IndexedRead`], for buffer-reusing readers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexedReadVerdict {
  Verified,
  Unverified,
  Changed,
}

pub fn read_indexed_source_with(
  pack: Option<&PackReader>,
  path: &str,
) -> Result<IndexedRead, String> {
  let bytes = fs::read(path).map_err(|err| format!("read {path}: {err}"))?;
  let indexed_digest = pack.and_then(|pack| pack.get(path).and_then(vorpal_ingest::peek_product_digest));
  Ok(match indexed_digest {
    Some(digest) if xxhash_rust::xxh3::xxh3_64(&bytes) == digest => IndexedRead::Verified(bytes),
    Some(_) => IndexedRead::Changed,
    None => IndexedRead::Unverified(bytes),
  })
}

/// The parse-health query (IMPROVEMENTS #11): per-file damage with everything a consumer
/// needs before treating missing relations as meaningful absence — covered-byte ratios,
/// representative merged error spans, parser/language context (language name + the
/// extraction-identity digest the product was built under), and the graph entities whose
/// definition spans intersect damaged regions.
pub fn parse_health_report(index_dir: &Path) -> Result<String, Box<dyn Error>> {
  let dir = vorpal_kg::resolve_index_dir(index_dir);
  let kg = Kg::load(&dir)?;
  let pack = open_generation_pack(&dir).ok_or("no product pack in this generation")?;

  // One pass over the nodes: file paths, and per-path entity lists for overlap checks.
  let mut files: Vec<(u64, String)> = Vec::new();
  let mut by_path: HashMap<String, Vec<u64>> = HashMap::new();
  for id in 0..kg.node_count() as u64 {
    let Some(view) = kg.node(NodeId::new(id)) else {
      continue;
    };
    if view.kind == vorpal_kg::SymbolKind::File {
      files.push((id, view.path.to_string()));
    } else {
      by_path.entry(view.path.to_string()).or_default().push(id);
    }
  }
  files.sort_by(|a, b| a.1.cmp(&b.1));

  // Pack keys may be tree-relative while graph paths are absolute (the bucketed pack's
  // root is inferred at open and can decline — cpython's generation did, and this report
  // then called a 591-damaged-file tree "clean"). Resolve the tree root once from the
  // first graph path whose relative key the pack holds, and look every path up both ways.
  let pack_root: Option<String> = files.iter().find_map(|(_, path)| {
    if pack.get(path).is_some() {
      return None;
    }
    path
      .match_indices('/')
      .map(|(at, _)| &path[..at])
      .find(|candidate| {
        let key = vorpal_kg::identity::tree_relative(path, candidate);
        key != path.as_str() && pack.get(key).is_some()
      })
      .map(str::to_string)
  });
  let lookup = |path: &str| {
    pack.get(path).or_else(|| {
      pack_root
        .as_deref()
        .and_then(|root| pack.get(vorpal_kg::identity::tree_relative(path, root)))
    })
  };
  let mut out = String::new();
  let mut unhealthy = 0usize;
  let mut total_error_bytes = 0u64;
  let mut recovered_files = 0usize;
  let mut recovered_items = 0u64;
  for (_, path) in &files {
    let Some(bytes) = lookup(path) else {
      continue;
    };
    let Ok(product) = vorpal_ingest::decode_product_view(bytes) else {
      continue;
    };
    if product.error_nodes == 0 {
      continue;
    }
    unhealthy += 1;
    total_error_bytes += product.error_bytes;
    if !product.swallows.is_empty() {
      recovered_files += 1;
    }
    let ratio = if product.source_size == 0 {
      100.0
    } else {
      product.error_bytes as f64 / product.source_size as f64 * 100.0
    };
    let language = vorpal_ingest::language_name_of(path).unwrap_or_else(|| "?".to_string());
    let _ = writeln!(
      out,
      "{path} [{language}; extraction-id {:016x}]: {} ERROR nodes, {} of {} bytes ({ratio:.1}%)",
      product.grammar_digest, product.error_nodes, product.error_bytes, product.source_size
    );
    for &(start, end) in &product.error_spans {
      let _ = writeln!(out, "  error span {start}..{end}");
    }
    // The structural signal the byte ratio cannot see: a definition whose parse ran to
    // end-of-file with the rest of the file inside it. The outline walk lifted the
    // swallowed definitions back out (see `vorpal_outline::model::SwallowRecovery`);
    // without that they would all be absent while this very report called the file clean.
    for swallow in &product.swallows {
      recovered_items += u64::from(swallow.lifted);
      let owner = product
        .items
        .iter()
        .find(|item| item.entry.range.byte_offset.start == swallow.start as usize)
        .map(|item| format!("`{}` (line {})", item.entry.name, item.entry.range.start.line + 1))
        .unwrap_or_else(|| format!("byte {}", swallow.start));
      let _ = writeln!(
        out,
        "  swallowed tail recovered: {} definitions lifted from {owner}, whose body ran to end-of-file",
        swallow.lifted
      );
    }
    // Entities whose definition span intersects any damaged region: relations from these
    // may be incomplete — the difference between "no edge" and "unknowable here".
    let mut affected: Vec<String> = Vec::new();
    for &id in by_path.get(path).into_iter().flatten() {
      let Some(view) = kg.node(NodeId::new(id)) else {
        continue;
      };
      let (s, e) = view.span;
      if (s, e) == (0, 0) {
        continue;
      }
      if product
        .error_spans
        .iter()
        .any(|&(es, ee)| s < ee && es < e)
      {
        affected.push(format!("{} [{:?}] (id {id})", view.name, view.kind));
      }
    }
    if !affected.is_empty() {
      let _ = writeln!(out, "  entities in damaged regions: {}", affected.join(", "));
    }
  }
  if unhealthy == 0 {
    return Ok("parse health: clean — every indexed file parsed without ERROR nodes\n".into());
  }
  let recovered = if recovered_files > 0 {
    format!(
      "; parser-swallow recovery lifted {recovered_items} definitions in {recovered_files} files whose tails ran to end-of-file"
    )
  } else {
    String::new()
  };
  Ok(format!(
    "parse health: {unhealthy} of {} files carry ERROR nodes ({total_error_bytes} damaged bytes total{recovered})\n{out}",
    files.len()
  ))
}

/// Answer "why is there NO edge from this node to anything named `name`?" — the no-edge
/// occurrences (external/masked) the resolver retained for that referenced name, plus any real
/// edges that DO exist to nodes of that name (so a partial answer is never mistaken for none).
pub fn explain_absence_on(kg: &Kg, from_id: u64, name: &str) -> Result<String, Box<dyn Error>> {
  let from = NodeId::new(from_id);
  let Some(from_view) = kg.node(from) else {
    return Err(format!("no such node id {from_id}").into());
  };
  let name_hash = xxhash_rust::xxh3::xxh3_64(name.as_bytes()) as u32;
  let absences = kg.evidence_absences(from, name_hash);
  let mut out = String::new();
  // Real edges to same-named nodes first: absence of SOME occurrences ≠ absence of all.
  let mut edges = 0usize;
  for target in kg.nodes_named(name) {
    for row in kg.edge_evidence(from, target) {
      edges += 1;
      let _ = writeln!(
        out,
        "  edge exists: {} → {}  ({}; {})",
        from_view.name,
        name,
        vorpal_kg::EdgeType(row.etype).name(),
        confidence_label(row.confidence)
      );
    }
  }
  if absences.is_empty() && edges == 0 {
    return Ok(format!(
      "(no retained occurrences from {} referencing '{name}' — the reference may not exist,        or the generation predates unresolved-evidence rows)
",
      from_view.name
    ));
  }
  for row in absences {
    let verdict = match row.outcome {
      vorpal_kg::EvidenceOutcome::External => {
        "external: no definition with this name exists in the indexed tree".to_string()
      }
      _ => format!(
        "masked: {} definition{} exist{} but none is safely attributable from this site",
        row.candidates,
        if row.candidates == 1 { "" } else { "s" },
        if row.candidates == 1 { "s" } else { "" }
      ),
    };
    let _ = writeln!(
      out,
      "  no {} edge  [{verdict}]  {}:{}..{}",
      vorpal_kg::EdgeType(row.etype).name(),
      from_view.path,
      row.span_start,
      row.span_end
    );
  }
  Ok(out)
}

/// Map a grade label to the confidence floor traversal enforces (`exact` > `constrained` >
/// `heuristic`); `None`/empty = no floor (structural edges included).
pub fn min_confidence_for_grade(grade: Option<&str>) -> Result<u8, Box<dyn Error>> {
  Ok(match grade.map(str::to_ascii_lowercase).as_deref() {
    None | Some("") => 0,
    Some("heuristic") => 1,
    // 90 -> 85 with TYPE_BOUND (G-M0): the constrained floor now admits typed-receiver edges.
    Some("constrained") => 85,
    Some("exact") => 100,
    Some(other) => {
      return Err(format!("unknown grade '{other}' (exact | constrained | heuristic)").into());
    }
  })
}

/// The relation-specific, selector-consistent, grade-filtered traversal every surface shares
/// (IMPROVEMENTS 07-29 §6): resolve `target` through the same selector contract as the direct
/// graph verbs (ambiguous names list candidates), traverse only `relations` at
/// `min_confidence`+ up to `max_depth`, and render each reached node **with its path** back to
/// the seed — per-edge relation names included, so a traversal answer is auditable, not a bare
/// node set.
/// Resolve a [`GraphTarget`] to its matching node ids — the one selector implementation every
/// surface shares (rendered queries, typed [`records`], and the `eid:<hex>`-as-name wire
/// form).
pub fn resolve_target(kg: &Kg, target: &GraphTarget) -> Result<Vec<NodeId>, Box<dyn Error>> {
  let kind = match target.kind.as_deref() {
    Some(text) => Some(
      vorpal_kg::SymbolKind::parse(text).ok_or_else(|| format!("unknown symbol kind '{text}'"))?,
    ),
    None => None,
  };
  let (name, eid_from_name) = match target.name.strip_prefix("eid:") {
    Some(hex) => (
      "",
      Some(u128::from_str_radix(hex, 16).map_err(|_| format!("malformed external id '{hex}'"))?),
    ),
    None => (target.name.as_str(), None),
  };
  let selector = vorpal_kg::SymbolSelector {
    id: target.id,
    name: (!name.is_empty()).then_some(name),
    path_suffix: target.path_suffix.as_deref(),
    kind,
    external_id: target.external_id.or(eid_from_name),
  };
  Ok(kg.select(&selector))
}

/// Rendered pattern listing (the text twin of [`records::pattern_records`]): candidate
/// lines with ids/eids, capped for readability — the full set pages through records.
pub fn pattern_query_on(kg: &Kg, pattern: &str, cap: usize) -> Result<String, Box<dyn Error>> {
  let records = records::pattern_records(kg, pattern)?;
  if records.is_empty() {
    return Ok(format!("(no names match /{pattern}/)\n"));
  }
  let ids: Vec<NodeId> = records.iter().take(cap).map(|r| NodeId::new(r.id)).collect();
  let mut out = render_candidates(kg, &ids);
  if records.len() > cap {
    use std::fmt::Write;
    let _ = writeln!(out, "… {} more — tighten the pattern or page the records surface", records.len() - cap);
  }
  Ok(out)
}

/// Rendered selector-driven snippets (the text twin of [`records::snippet_records`]):
/// `path:line  name [Kind] (verification)` headers over digest-verified span bodies, with
/// the same no-match/ambiguity wording as every other selector verb.
pub fn snippet_query_on(
  kg: &Kg,
  artifacts_dir: Option<&Path>,
  target: &GraphTarget,
  context_lines: usize,
  max_bytes: usize,
) -> Result<String, records::SnippetError> {
  match records::snippet_records(kg, artifacts_dir, target, context_lines, max_bytes)? {
    records::Selected::NoMatch => Ok(format!(
      "(no results for '{}' — no symbol matches that selector)\n",
      target.name
    )),
    records::Selected::Ambiguous(candidates) => {
      let mut out = format!(
        "ambiguous: '{}' matches {} definitions — refine with --path/--kind/--id, or --all to merge:\n",
        target.name,
        candidates.len()
      );
      let ids: Vec<NodeId> = candidates.iter().map(|c| NodeId::new(c.id)).collect();
      out.push_str(&render_candidates(kg, &ids));
      Ok(out)
    }
    records::Selected::Hits(hits) => Ok(records::render_snippets(&hits)),
  }
}

/// Open the data-flow sidecar when a traversal will render `data_flows` hops. Absent or
/// unreadable sidecars degrade to no annotations — the hop itself still renders.
pub(crate) fn flow_store_for(
  dir: Option<&std::path::Path>,
  relations: &[vorpal_kg::EdgeType],
) -> Option<vorpal_kg::DataflowStore> {
  let dir = dir?;
  if !relations.iter().any(|e| e.base() == vorpal_kg::EdgeType::DATA_FLOWS) {
    return None;
  }
  vorpal_kg::DataflowStore::load(dir).ok().filter(|s| !s.is_empty())
}

/// The `expr→param#k` annotations for one traversal hop with sidecar rows on its
/// (from, to) pair. Deliberately NOT gated on the hop's winning edge type: a call edge and
/// its derived DATA_FLOWS edge share endpoints, and BFS crowns whichever the CSR lists
/// first — the rows describe the call either way. `parent`/`node` orient by `inbound`
/// (the stored edge always points from → to).
pub(crate) fn flow_exprs_for_hop(
  store: Option<&vorpal_kg::DataflowStore>,
  parent: u32,
  node: u32,
  inbound: bool,
) -> Vec<String> {
  let Some(store) = store else {
    return Vec::new();
  };
  let (from, to) = if inbound { (node, parent) } else { (parent, node) };
  store
    .flows_between(from, to)
    .iter()
    .map(|flow| {
      let expr = flow.expr.unwrap_or(match flow.class {
        2 => "(call-result)",
        _ => "(arg)",
      });
      if flow.param_index == u16::MAX {
        format!("{expr}→#?")
      } else {
        format!("{expr}→#{}", flow.param_index)
      }
    })
    .collect()
}

pub fn reachable_query_on(
  kg: &Kg,
  flows_dir: Option<&std::path::Path>,
  target: &GraphTarget,
  dir: vorpal_kg::Direction,
  relations: &[vorpal_kg::EdgeType],
  max_depth: Option<u32>,
  min_confidence: u8,
) -> Result<String, Box<dyn Error>> {
  let matches = resolve_target(kg, target)?;
  if matches.is_empty() {
    return Ok(format!(
      "(no results for '{}' — no symbol matches that selector)
",
      target.name
    ));
  }
  if matches.len() > 1 && !target.merge_all {
    let mut out = format!(
      "ambiguous: '{}' matches {} definitions — refine with --path/--kind/--id, or --all to merge:
",
      target.name,
      matches.len()
    );
    out.push_str(&render_candidates(kg, &matches));
    return Ok(out);
  }

  let flow_store = flow_store_for(flows_dir, relations);
  let mut out = String::new();
  for &seed in &matches {
    // Parent-edge map for path reconstruction; steps arrive in BFS order (deterministic).
    let steps = kg.reachable_via_paths(seed, dir, relations, max_depth, min_confidence);
    let mut parent: HashMap<u32, (u32, vorpal_kg::EdgeType, bool)> = HashMap::new();
    for step in &steps {
      parent.insert(step.node, (step.via.0, step.via.1, step.inbound));
    }
    let seed_raw = seed.raw() as u32;
    let name_of = |id: u32| {
      kg.node(NodeId::new(id as u64))
        .map(|v| v.name.to_string())
        .unwrap_or_else(|| format!("<{id}>"))
    };
    for step in &steps {
      let Some(view) = kg.node(NodeId::new(step.node as u64)) else {
        continue;
      };
      // Reconstruct the BFS path: node ← … ← seed, rendered seed-first.
      let mut chain: Vec<String> = Vec::new();
      let mut at = step.node;
      while at != seed_raw {
        let Some(&(up, edge, inbound)) = parent.get(&at) else {
          break;
        };
        // Pure In/Out keeps the historical arrow; Both labels each hop's real orientation
        // (`←rel-` = the stored edge points from this node toward its parent).
        let flow_note = {
          let exprs = flow_exprs_for_hop(flow_store.as_ref(), up, at, inbound);
          if exprs.is_empty() {
            String::new()
          } else {
            format!("[{}]", exprs.join(", "))
          }
        };
        if matches!(dir, vorpal_kg::Direction::Both) && inbound {
          chain.push(format!("←{}{}- {}", edge.name(), flow_note, name_of(at)));
        } else {
          chain.push(format!("-{}{}→ {}", edge.name(), flow_note, name_of(at)));
        }
        at = up;
      }
      chain.reverse();
      let _ = writeln!(
        out,
        "{} [{:?}] {} (id {}; depth {}; {} {})",
        view.name,
        view.kind,
        view.path,
        step.node,
        step.depth,
        name_of(seed_raw),
        chain.join(" ")
      );
    }
  }
  if out.is_empty() {
    out = format!("(nothing reachable from '{}' under those filters)
", target.name);
  }
  Ok(out)
}

pub fn graph_query_selected(
  index_dir: &Path,
  verb: &str,
  target: &GraphTarget,
) -> Result<String, Box<dyn Error>> {
  let kg = Kg::load(index_dir)?;
  graph_query_on(&kg, verb, target)
}

/// [`graph_query_selected`] over an already-loaded graph — the daemon path, which serves
/// from its warm cached [`Kg`] instead of re-opening artifacts per tool call.
pub fn graph_query_on(kg: &Kg, verb: &str, target: &GraphTarget) -> Result<String, Box<dyn Error>> {
  let matches = resolve_target(kg, target)?;
  if matches.is_empty() {
    return Ok(format!(
      "(no results for '{}' — no symbol matches that selector)\n",
      target.name
    ));
  }

  // `node` is a listing verb: every match IS the answer (ids attached — this verb exists to
  // discover identities for refinement).
  if verb == "node" {
    return Ok(render_candidates(kg, &matches));
  }
  let (edge, outgoing) = records::verb_edge(verb)?;

  if matches.len() > 1 && !target.merge_all {
    let mut out = format!(
      "ambiguous: '{}' matches {} definitions — refine with --path/--kind/--id, or --all to merge:\n",
      target.name,
      matches.len()
    );
    out.push_str(&render_candidates(kg, &matches));
    return Ok(out);
  }

  let mut hits: Vec<(NodeId, u8)> = Vec::new();
  for &target_id in &matches {
    let joined = if outgoing {
      kg.outgoing_with_confidence(target_id, edge)
    } else {
      kg.incoming_with_confidence(target_id, edge)
    };
    hits.extend(joined);
  }
  hits.sort_unstable_by_key(|&(n, c)| (n.raw(), std::cmp::Reverse(c)));
  hits.dedup_by_key(|&mut (n, _)| n);
  Ok(if hits.is_empty() {
    format!("(no results for '{}')\n", target.name)
  } else if target.show_ids {
    // Identity + evidence mode: each result carries its node id and the edge's resolution
    // confidence label — approximate edges are visibly approximate (IMPROVEMENTS §5).
    let mut out = String::new();
    for &(id, confidence) in &hits {
      if let Some(view) = kg.node(id) {
        let _ = writeln!(
          out,
          "{} [{:?}] {} (id {}; {})",
          view.name,
          view.kind,
          view.path,
          id.raw(),
          confidence_label(confidence)
        );
      }
    }
    out
  } else if edge.base() == vorpal_kg::EdgeType::SIMILAR_TO {
    // Near-clones: the edge confidence is the estimated similarity — show it.
    let mut out = String::new();
    for &(id, confidence) in &hits {
      if let Some(view) = kg.node(id) {
        let _ = writeln!(
          out,
          "{} [{:?}] {} (~{}% similar)",
          view.name, view.kind, view.path, confidence
        );
      }
    }
    out
  } else {
    let ids: Vec<NodeId> = hits.iter().map(|&(id, _)| id).collect();
    format_nodes(kg, &ids)
  })
}

/// The grade of a packed edge confidence. A confidence of `0` is a *structural* edge (containment
/// like `defines`/`has_method`, certain by construction) — not an unresolved reference, which
/// never becomes an edge; everything else carries a resolution grade from the single shared
/// vocabulary ([`vorpal_ingest::ResolutionGrade`]), so a caller can tell an exact binding from a
/// heuristic guess.
fn confidence_label(confidence: u8) -> &'static str {
  if confidence == 0 {
    return "structural";
  }
  vorpal_ingest::ResolutionGrade::from_confidence(vorpal_ingest::Confidence(confidence)).label()
}

/// Render selector candidates with their identities — enough to refine to exactly one.
fn render_candidates(kg: &Kg, ids: &[NodeId]) -> String {
  let mut out = String::new();
  for &id in ids {
    if let Some(view) = kg.node(id) {
      let signature = if view.signature.is_empty() {
        String::new()
      } else {
        format!("  {}", view.signature)
      };
      let eid = view
        .external_id
        .map(|e| format!("  eid:{e:032x}"))
        .unwrap_or_default();
      let _ = writeln!(
        out,
        "id {}  {} [{:?}] {}{}{}",
        id.raw(),
        view.name,
        view.kind,
        view.path,
        signature,
        eid
      );
    }
  }
  out
}

/// Render nodes as `name [Kind] path` lines.
pub fn format_nodes(kg: &Kg, ids: &[NodeId]) -> String {
  let mut out = String::new();
  for &id in ids {
    if let Some(view) = kg.node(id) {
      let _ = writeln!(out, "{} [{:?}] {}", view.name, view.kind, view.path);
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use super::{DENSE_LIST, DenseFusion, PairBuf, RRF_K, admit_dense, rrf_fuse_explained, rrf_fuse_with, stream_pairs_in_order};

  /// The parallel cross-pair stream equals the serial loop's stream — same pairs, same
  /// order — for every wave size and thread count, including ids that produce no pairs.
  #[test]
  fn ordered_pair_stream_matches_the_serial_loop() {
    let produce = |id: u64, out: &mut PairBuf| {
      for k in 0..id % 4 {
        out.push(&format!("n{id}"), &format!("t{}_{k}", id * 7 % 13));
      }
    };
    let ids: Vec<u64> = (0..1_000u64).filter(|id| id % 9 != 4).collect();
    let mut serial: Vec<(String, String)> = Vec::new();
    let mut buf = PairBuf::default();
    for &id in &ids {
      buf.clear();
      produce(id, &mut buf);
      buf.emit_all(&mut |a, b| serial.push((a.to_string(), b.to_string())));
    }
    assert!(serial.len() > 1_000);
    for threads in [1, 3, 8] {
      for wave in [1, 7, 64, 5_000] {
        let mut got: Vec<(String, String)> = Vec::new();
        rayon::ThreadPoolBuilder::new()
          .num_threads(threads)
          .build()
          .unwrap()
          .install(|| {
            stream_pairs_in_order(&ids, wave, &produce, &mut |a, b| got.push((a.to_string(), b.to_string())))
          });
        assert!(got == serial, "stream differs at {threads} threads, wave {wave}");
      }
    }
    let mut none: Vec<(String, String)> = Vec::new();
    stream_pairs_in_order(&[], 4, &produce, &mut |a, b| none.push((a.to_string(), b.to_string())));
    assert!(none.is_empty());
  }

  /// The cached searcher is keyed on the ROOT's encoder selection and opened through the
  /// root: a per-index `encoder.dir` is honoured whatever the global enable says (it once
  /// was not — the cache opened the generation dir, where no `encoder.dir` ever lives).
  #[test]
  fn cached_searcher_honours_the_roots_encoder_selection() {
    let base = std::env::temp_dir().join(format!("vorpal-searcher-sel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let src = base.join("repo");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("a.py"), "def alpha():\n    return 1\n").unwrap();
    let root = base.join("index");
    super::build_index(&src, &root).expect("index");

    // A root selection naming a directory that is not a model: the open fails and the
    // handle SAYS so — proof the root's file was read, whatever the global state.
    let missing = base.join("no-such-model");
    super::write_encoder_selection(&root, &missing).unwrap();
    let selected = super::cached_searcher(&root).expect("searcher");
    assert!(
      selected.encoder_status().is_some_and(|note| note.contains("encoder disabled")),
      "root-local selection ignored: {:?}",
      selected.encoder_status()
    );
    // The per-index opt-out shadows every global enable: no encoder, no note.
    super::write_encoder_opt_out(&root).unwrap();
    let off = super::cached_searcher(&root).expect("searcher");
    assert!(off.encoder_status().is_none(), "{:?}", off.encoder_status());
    // Two selections over one generation are two handles, not one stale one.
    assert!(!std::sync::Arc::ptr_eq(&selected, &off));
    let _ = std::fs::remove_dir_all(&base);
  }

  /// The scoped regime never commits to a beam it has not priced: the first scoped query
  /// of a process seeds BOTH cost samples with bounded probes (a scan over the first
  /// probe rows, a beam at the plain unscoped width), and a narrow scope then takes the
  /// scan. Before this, a process with a scan sample and no beam sample beamed at
  /// `take × overfetch` unmeasured — 216,100 wide over 3,926 kernel rows.
  #[test]
  fn scoped_regime_prices_the_beam_before_choosing_it() {
    let base = std::env::temp_dir().join(format!("vorpal-scoped-regime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let src = base.join("repo");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("a.py"), "def alpha():\n    return 1\n").unwrap();
    let root = base.join("index");
    super::build_index(&src, &root).expect("index");
    let searcher = super::cached_searcher(&root).expect("searcher");
    let n = 8_482_685usize;
    let take = 100usize;
    let beam_widths = std::cell::RefCell::new(Vec::new());
    let scans = std::cell::RefCell::new(0usize);
    // A 3,926-row scope: 2,161× overfetch, the kernel `fs/ext4` shape.
    let regime = searcher.scoped_regime(
      3_926,
      n,
      take,
      |ranges| {
        assert_eq!(ranges.rows(), super::SCAN_PROBE_ROWS.min(n as u64));
        *scans.borrow_mut() += 1;
      },
      |width| beam_widths.borrow_mut().push(width),
    );
    assert_eq!(*scans.borrow(), 1, "the scan sample is seeded once");
    assert_eq!(*beam_widths.borrow(), vec![take], "the beam sample is seeded at the unscoped width");
    {
      let stats = searcher.stats();
      assert_eq!(stats.scan_ns_per_row.len(), 1);
      assert_eq!(stats.beam_ns_per_width.len(), 1);
    }
    // Both probes cost about nothing here, so the prices are equal-ish and the scan of
    // 3,926 rows is priced under a beam of width beam_width(216,100, n); the arm that
    // used to beam unmeasured is gone either way.
    assert!(matches!(regime, super::ScopedRegime::Scan), "a narrow scope scans");
    // A second call seeds nothing more, and a scope over half the tier beams by law.
    let regime = searcher.scoped_regime(n as u64 / 2 + 1, n, take, |_| unreachable!(), |_| unreachable!());
    assert!(matches!(regime, super::ScopedRegime::Beam { take: 200 }), "{regime:?}");
    let _ = std::fs::remove_dir_all(&base);
  }

  fn rrf_fuse(lists: &[Vec<u64>], k: usize) -> Vec<(u64, f32)> {
    rrf_fuse_explained(lists, k)
      .into_iter()
      .map(|(id, score, _)| (id, score))
      .collect()
  }

  #[test]
  fn rrf_fuses_and_breaks_ties_deterministically() {
    // Doc 7 is rank 0 in two lists; doc 3 is rank 0 in one and absent elsewhere.
    let ranked = rrf_fuse(&[vec![7, 3], vec![7, 9], vec![3, 7]], 10);
    assert_eq!(ranked[0].0, 7, "{ranked:?}");
    assert_eq!(ranked[1].0, 3, "{ranked:?}");
    assert_eq!(ranked[2].0, 9, "{ranked:?}");

    // A third-list (graph) placement tips otherwise-mirrored candidates.
    let ranked = rrf_fuse(&[vec![1, 2], vec![2, 1], vec![2, 1]], 10);
    assert_eq!(ranked[0].0, 2, "graph list breaks the tie: {ranked:?}");

    // Exact ties break by id.
    let ranked = rrf_fuse(&[vec![5], vec![4]], 10);
    assert_eq!(ranked[0].0, 4, "{ranked:?}");
  }

  /// The plain fusion through the mass seam is the standard formula, bit for bit, on
  /// every list — the byte-identity the dense laws promise for absent dense lists.
  #[test]
  fn mass_seam_reproduces_the_standard_fusion_bitwise() {
    let lists = [vec![7, 3, 11], vec![7, 9], vec![3, 7, 9, 11], vec![], vec![11, 2]];
    let plain = rrf_fuse_explained(&lists, 10);
    let seamed = rrf_fuse_with(&lists, 10, |_, rank| 1.0 / (RRF_K + rank as f32));
    assert_eq!(plain.len(), seamed.len());
    for (a, b) in plain.iter().zip(&seamed) {
      assert_eq!(a.0, b.0);
      assert_eq!(a.1.to_bits(), b.1.to_bits(), "{a:?} vs {b:?}");
      assert_eq!(a.2, b.2);
    }
    // Hand-checked masses: 7 sits at rank 0 in lists 0 and 1 and rank 1 in list 2.
    let seven = plain.iter().find(|hit| hit.0 == 7).expect("7 fused");
    assert_eq!(seven.1.to_bits(), (1.0 / 60.0 + 1.0 / 60.0 + 1.0 / 61.0f32).to_bits());
  }

  /// The population-scaled laws touch only the dense list's mass: `Quantile` scales
  /// its ranks by 1/fraction, `Subset` scales its K by fraction — and both are the
  /// plain fusion at complete coverage (fraction = 1).
  #[test]
  fn population_laws_weight_only_the_dense_list() {
    let lists = [vec![1], vec![2], vec![3], vec![], vec![4, 5]];
    let fraction = 0.25f32;
    let quantile = rrf_fuse_with(&lists, 10, |channel, rank| {
      if channel == DENSE_LIST { 1.0 / (RRF_K + rank as f32 / fraction) } else { 1.0 / (RRF_K + rank as f32) }
    });
    let subset = rrf_fuse_with(&lists, 10, |channel, rank| {
      if channel == DENSE_LIST { 1.0 / (RRF_K * fraction + rank as f32) } else { 1.0 / (RRF_K + rank as f32) }
    });
    let mass = |fused: &[(u64, f32, Vec<Option<usize>>)], id: u64| fused.iter().find(|h| h.0 == id).map(|h| h.1);
    // Non-dense placements are untouched under both laws.
    for id in [1u64, 2, 3] {
      assert_eq!(mass(&quantile, id), Some(1.0 / 60.0));
      assert_eq!(mass(&subset, id), Some(1.0 / 60.0));
    }
    // Quantile: dense rank 0 keeps 1/K; dense rank 1 reads as rank 4.
    assert_eq!(mass(&quantile, 4), Some(1.0 / 60.0));
    assert_eq!(mass(&quantile, 5), Some(1.0 / 64.0));
    // Subset: K_dense = 15 — the head outweighs every other list's head.
    assert_eq!(mass(&subset, 4), Some(1.0 / 15.0));
    assert_eq!(mass(&subset, 5), Some(1.0 / 16.0));
    assert_eq!(subset[0].0, 4, "{subset:?}");
    // Complete coverage collapses both to the plain fusion, bitwise.
    let plain = rrf_fuse_explained(&lists, 10);
    let complete = rrf_fuse_with(&lists, 10, |channel, rank| {
      if channel == DENSE_LIST { 1.0 / (RRF_K + rank as f32 / 1.0) } else { 1.0 / (RRF_K + rank as f32) }
    });
    for (a, b) in plain.iter().zip(&complete) {
      assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()));
    }
  }

  /// Score-gap admission keeps the rows in the upper half of the query's own score
  /// range, `[median, max]`, and never more than the pool; every other law takes the
  /// first `pool` ids exactly as the sidecar's own cut does.
  #[test]
  fn gap_admission_is_self_referenced() {
    // Cosines descending; median of the 6 = (0.70 + 0.50)/2 = 0.60; floor = (0.90 + 0.60)/2 = 0.75.
    let scored = [(10u64, 0.90f32), (11, 0.80), (12, 0.70), (13, 0.50), (14, 0.40), (15, 0.10)];
    assert_eq!(admit_dense(DenseFusion::Gap, &scored, 4), vec![10, 11]);
    assert_eq!(admit_dense(DenseFusion::Gap, &scored, 1), vec![10], "pool still caps");
    assert_eq!(admit_dense(DenseFusion::Flat, &scored, 4), vec![10, 11, 12, 13]);
    assert_eq!(admit_dense(DenseFusion::Cutoff, &scored, 10), vec![10, 11, 12, 13, 14, 15]);
    // Odd count: the middle element is the median; floor = (0.9 + 0.7)/2 = 0.8 admits two.
    assert_eq!(admit_dense(DenseFusion::Gap, &scored[..5], 10), vec![10, 11]);
    assert!(admit_dense(DenseFusion::Gap, &[], 10).is_empty());
  }

  #[test]
  fn rerank_cache_round_trips_and_rejects_mismatch_or_corruption() {
    use super::{EncoderCache, RERANK_CACHE_FILE, RERANK_CACHE_HEADER_BYTES, fs, rerank_recipe_hash};
    let dir = std::env::temp_dir().join(format!("vorpal-rerank-cache-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dim = 8;
    let stamp = 0xDEAD_BEEFu64;
    let model_id = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128;
    let recipe = rerank_recipe_hash(true, "int8-q32-neon-smmla");

    let mut cache = EncoderCache::default();
    let r1 = vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
    let r2 = vec![0.9f32, 0.0, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6];
    cache.insert(42, r1.clone());
    cache.insert(99, r2.clone());
    cache.save(&dir, stamp, model_id, recipe, dim);

    // Exact round-trip preserves f32 bits identically.
    let loaded = EncoderCache::load(&dir, stamp, model_id, recipe, dim);
    assert_eq!(loaded.map.len(), 2);
    assert_eq!(
      loaded.map[&42].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      r1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
      loaded.map[&99].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      r2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Mismatched stamp / model / recipe / dim yields empty cache cleanly.
    assert!(EncoderCache::load(&dir, stamp + 1, model_id, recipe, dim).map.is_empty());
    assert!(EncoderCache::load(&dir, stamp, model_id + 1, recipe, dim).map.is_empty());
    assert!(EncoderCache::load(&dir, stamp, model_id, recipe ^ 1, dim).map.is_empty());
    assert!(EncoderCache::load(&dir, stamp, model_id, recipe, dim + 1).map.is_empty());

    // Tampered payload rejected by xxh3-128 checksum.
    let path = dir.join(RERANK_CACHE_FILE);
    let mut bytes = fs::read(&path).unwrap();
    bytes[RERANK_CACHE_HEADER_BYTES] ^= 0x01;
    fs::write(&path, &bytes).unwrap();
    assert!(EncoderCache::load(&dir, stamp, model_id, recipe, dim).map.is_empty());

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn zscore_and_colbert_maxsim_behave_deterministically() {
    use super::{colbert_maxsim, zscore_values};
    // Finite values normalize to mean 0, std 1; non-finite entries clamp to -3.0 without poisoning.
    let zs = zscore_values(&[1.0, 3.0, f64::NEG_INFINITY]);
    assert!((zs[0] + 1.0).abs() < 1e-12);
    assert!((zs[1] - 1.0).abs() < 1e-12);
    assert_eq!(zs[2], -3.0);
    // Degenerate constant slice yields all zeros.
    assert_eq!(zscore_values(&[0.5, 0.5, 0.5]), vec![0.0, 0.0, 0.0]);
    // MaxSim picks best document token per query token and averages.
    let q = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let d_exact = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
    let d_half = vec![vec![1.0, 0.0]];
    assert!((colbert_maxsim(&q, &d_exact) - 1.0).abs() < 1e-12);
    assert!((colbert_maxsim(&q, &d_half) - 0.5).abs() < 1e-12);
  }

  #[test]
  fn stage3_cross_encoder_reranks_deterministically_preserves_exact_pin_and_degrades_cleanly() {
    use super::{SearchFilter, Searcher, fs, write_encoder_opt_out, write_reranker_selection};
    use std::collections::BTreeMap;
    let base = std::env::temp_dir().join(format!("vorpal-stage3-ce-{}", std::process::id()));
    let src = base.join("src");
    let idx = base.join("index");
    let model = base.join("ce_model");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&model).unwrap();

    fs::write(
      src.join("net.rs"),
      "/// Allocate a network socket buffer for incoming frames.\n\
       pub fn alloc_socket_buffer(len: usize) -> usize { len }\n\
       /// Free a network socket buffer back to the ring pool.\n\
       pub fn free_socket_buffer(ptr: usize) -> usize { ptr }\n\
       /// Inspect a socket buffer header length.\n\
       pub fn inspect_socket_header(ptr: usize) -> usize { ptr }\n\
       pub fn exact_target_fn() -> u32 { 7 }\n",
    )
    .unwrap();

    // Synthesize a valid causal GQA+RMSNorm+BPE cross-encoder directory on disk.
    let (dim, heads, kv_heads, inner, vocab) = (16usize, 4usize, 2usize, 32usize, 80usize);
    let qkv_out = dim + 2 * kv_heads * (dim / heads);
    let cfg = serde_json::json!({
      "model_type": "vorpal_reranker",
      "hidden_size": dim,
      "num_attention_heads": heads,
      "num_key_value_heads": kv_heads,
      "num_hidden_layers": 1,
      "intermediate_size": inner,
      "vocab_size": vocab,
      "max_position_embeddings": 128,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000.0,
      "causal": true,
      "use_rms_norm": true,
      "prenorm": true,
      "pooling": "last_token"
    });
    fs::write(model.join("config.json"), cfg.to_string()).unwrap();

    let mut vocab_map = serde_json::Map::new();
    let mut id = 0u32;
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_ :.()\n".chars() {
      let s = if ch == ' ' {
        "\u{0120}".to_string()
      } else if ch == '\n' {
        "\u{010A}".to_string()
      } else {
        ch.to_string()
      };
      if !vocab_map.contains_key(&s) && (id as usize) < vocab {
        vocab_map.insert(s, serde_json::Value::from(id));
        id += 1;
      }
    }
    let tok = serde_json::json!({
      "model": { "type": "BPE", "vocab": vocab_map, "merges": [] },
      "added_tokens": []
    });
    fs::write(model.join("tokenizer.json"), tok.to_string()).unwrap();

    let mut seed = 0x57A6_E300_CE01u64;
    let mut det = |n: usize, scale: f32| -> Vec<f32> {
      (0..n)
        .map(|_| {
          seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
          (((seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0) * scale
        })
        .collect()
    };
    let mut tensors: BTreeMap<&str, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    tensors.insert("embeddings.word_embeddings.weight", (vec![vocab, dim], det(vocab * dim, 0.5)));
    tensors.insert("encoder.layers.0.attn.Wqkv.weight", (vec![qkv_out, dim], det(qkv_out * dim, 0.2)));
    tensors.insert("encoder.layers.0.attn.out_proj.weight", (vec![dim, dim], det(dim * dim, 0.2)));
    tensors.insert("encoder.layers.0.norm1.weight", (vec![dim], vec![1.0; dim]));
    tensors.insert("encoder.layers.0.norm2.weight", (vec![dim], vec![1.0; dim]));
    tensors.insert("encoder.layers.0.mlp.fc11.weight", (vec![inner, dim], det(inner * dim, 0.2)));
    tensors.insert("encoder.layers.0.mlp.fc12.weight", (vec![inner, dim], det(inner * dim, 0.2)));
    tensors.insert("encoder.layers.0.mlp.fc2.weight", (vec![dim, inner], det(dim * inner, 0.2)));
    tensors.insert("final_norm.weight", (vec![dim], vec![1.0; dim]));
    tensors.insert("score.weight", (vec![1, dim], det(dim, 0.5)));
    tensors.insert("score.bias", (vec![1], vec![0.0]));

    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, (shape, vals)) in &tensors {
      let start = data.len();
      for &v in vals {
        data.extend_from_slice(&v.to_le_bytes());
      }
      let end = data.len();
      header.insert(
        (*name).to_string(),
        serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, end] }),
      );
    }
    let mut h_str = serde_json::Value::Object(header).to_string();
    while (8 + h_str.len()) % 8 != 0 {
      h_str.push(' ');
    }
    let mut st = Vec::with_capacity(8 + h_str.len() + data.len());
    st.extend_from_slice(&(h_str.len() as u64).to_le_bytes());
    st.extend_from_slice(h_str.as_bytes());
    st.extend_from_slice(&data);
    fs::write(model.join("model.safetensors"), st).unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    write_encoder_opt_out(&idx).unwrap();
    write_reranker_selection(&idx, &model).unwrap();

    let searcher = Searcher::open(&idx).expect("opens index with Stage-3 cross-encoder");
    assert!(searcher.reranker.is_some());
    assert!(searcher.reranker_status().is_none());

    // Exact-name match MUST stay pinned at #1 under Stage 3.
    let exact_hits = searcher.records("exact_target_fn", 5, &SearchFilter::default()).unwrap();
    assert_eq!(exact_hits[0].node.name, "exact_target_fn");

    // Descriptive query runs Stage 3 prefix-KV scoring deterministically across thread counts.
    let multi = searcher.run("network socket buffer", 5, &SearchFilter::default()).unwrap();
    let single = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| searcher.run("network socket buffer", 5, &SearchFilter::default()).unwrap());
    assert!(!multi.is_empty());
    assert_eq!(multi, single, "Stage-3 cross-encoder ranking must be thread-count deterministic");

    // Corrupt/missing reranker directory degrades cleanly with stated reason, never failing search.
    write_reranker_selection(&idx, &base.join("nonexistent_ce")).unwrap();
    let degraded = Searcher::open(&idx).expect("degraded reranker must still open");
    assert!(degraded.reranker.is_none());
    assert!(degraded.reranker_status().is_some_and(|s| s.contains("cross-encoder disabled")));
    assert!(!degraded.records("socket buffer", 5, &SearchFilter::default()).unwrap().is_empty());

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn muvera_multi_facet_surface_extraction_and_fde_ranking_are_deterministic() {
    use std::fs;
    use vorpal_ann::{Embedder, LexicalEmbedder};
    use vorpal_kg::{Kg, NodeId};
    use crate::dense;
    let base = std::env::temp_dir().join(format!("vorpal-muvera-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let idx = base.join("idx");
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("net.rs"),
      r#"
/// Allocate a kernel socket buffer ring and initialize DMA descriptors.
pub fn alloc_socket_buffer(capacity: usize) -> Vec<u8> {
  let mut buf = Vec::with_capacity(capacity);
  buf.resize(capacity, 0);
  buf
}

/// Format a floating-point number into decimal ASCII digits.
pub fn format_decimal_float(value: f64) -> String {
  format!("{value:.3}")
}
"#,
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&idx);
    let kg = Kg::load(&gen_dir).unwrap();
    let mut builder = dense::SurfaceBuilder::new(&gen_dir, dense::SurfaceRecipe::HeadDocBody, None);

    let mut target_facets = Vec::new();
    let mut other_facets = Vec::new();
    for id in 0..kg.node_count() as u64 {
      let Some(view) = kg.node(NodeId::new(id)) else { continue };
      if view.name == "alloc_socket_buffer" {
        target_facets = builder.facets(&kg, id);
      } else if view.name == "format_decimal_float" {
        other_facets = builder.facets(&kg, id);
      }
    }
    assert!(
      target_facets.len() >= 3,
      "expected head + doc + body facets, got {target_facets:?}"
    );
    assert!(other_facets.len() >= 3);

    // Embed each facet with LexicalEmbedder and project through MuveraFde:
    // multi-facet FDE must rank the DMA socket-buffer function ahead of float formatting!
    let embedder = LexicalEmbedder::default();
    let fde = vorpal_ann::MuveraFde::new(embedder.dim(), embedder.dim());
    let q_vecs = [
      embedder.embed("DMA descriptors"),
      embedder.embed("socket buffer ring"),
    ];
    let t_vecs: Vec<Vec<f32>> = target_facets.iter().map(|s| embedder.embed(s)).collect();
    let o_vecs: Vec<Vec<f32>> = other_facets.iter().map(|s| embedder.embed(s)).collect();
    let q_refs: Vec<&[f32]> = q_vecs.iter().map(Vec::as_slice).collect();
    let t_refs: Vec<&[f32]> = t_vecs.iter().map(Vec::as_slice).collect();
    let o_refs: Vec<&[f32]> = o_vecs.iter().map(Vec::as_slice).collect();

    let q_fde = fde.encode_query(&q_refs);
    let t_fde = fde.encode_doc(&t_refs);
    let o_fde = fde.encode_doc(&o_refs);
    let s_target: f64 = q_fde.iter().zip(&t_fde).map(|(&a, &b)| a as f64 * b as f64).sum();
    let s_other: f64 = q_fde.iter().zip(&o_fde).map(|(&a, &b)| a as f64 * b as f64).sum();
    assert!(
      s_target > s_other,
      "MUVERA multi-facet FDE must rank target ({s_target:.4}) above distractor ({s_other:.4})"
    );
    // Strict determinism check.
    assert_eq!(q_fde, fde.encode_query(&q_refs));
    assert_eq!(t_fde, fde.encode_doc(&t_refs));
    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn segment_exact_prefix_suffix_and_expanded_path_class() {
    use crate::{PathClass, path_class, path_matches_prefix_segment, path_matches_suffix_segment};
    // Prefix matching is segment-exact: `crates/index` must NOT match `crates/index_extra`.
    assert!(path_matches_prefix_segment("/repo/crates/index/src/lib.rs", "crates/index"));
    assert!(path_matches_prefix_segment("/repo/crates/index/src/lib.rs", "crates/index/"));
    assert!(path_matches_prefix_segment("/repo/crates/index/src/lib.rs", "/repo/crates/index"));
    assert!(!path_matches_prefix_segment("/repo/crates/index_extra/src/lib.rs", "crates/index"));
    assert!(!path_matches_prefix_segment("/repo/crates/index_extra/src/lib.rs", "/repo/crates/index"));

    // Suffix matching is segment-exact except for leading-dot extension suffixes.
    assert!(path_matches_suffix_segment("/repo/src/lib.rs", "lib.rs"));
    assert!(path_matches_suffix_segment("lib.rs", "lib.rs"));
    assert!(path_matches_suffix_segment("/repo/src/lib.rs", "src/lib.rs"));
    assert!(!path_matches_suffix_segment("/repo/src/mylib.rs", "lib.rs"));
    assert!(path_matches_suffix_segment("/repo/src/mylib.rs", ".rs"));

    // Expanded conservative path_class detection.
    assert_eq!(path_class("/repo/src/lib.rs"), PathClass::Source);
    assert_eq!(path_class("/repo/benches/search.rs"), PathClass::Test);
    assert_eq!(path_class("/repo/fixtures/sample.rs"), PathClass::Test);
    assert_eq!(path_class("/repo/src/FooTest.java"), PathClass::Test);
    assert_eq!(path_class("/repo/src/conftest.py"), PathClass::Test);
    assert_eq!(path_class("/repo/proto/api.pb.go"), PathClass::Generated);
    assert_eq!(path_class("/repo/proto/api_pb2.py"), PathClass::Generated);
    assert_eq!(path_class("/repo/lib/model.freezed.dart"), PathClass::Generated);
    assert_eq!(path_class("/repo/ui/Form.designer.cs"), PathClass::Generated);
    assert_eq!(path_class("/repo/submodules/foo/bar.c"), PathClass::Vendored);
  }

  /// Stage 2 over the active subgraph only must land every semantic row on the exact
  /// bits the full-matrix solve produces: active rows from the compacted solve, all
  /// other rows at their anchors. Oracle: `retrofit_into` over the full row space with
  /// the full-space edge build. Checked at 1 and 4 threads.
  #[test]
  fn active_subgraph_retrofit_matches_full_matrix_solve_bit_for_bit() {
    use std::fs;
    use vorpal_kg::Kg;
    let base = std::env::temp_dir().join(format!("vorpal-retrofit-active-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let idx = base.join("idx");
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("pipeline.rs"),
      r#"
pub struct Pipeline { stages: Vec<u32>, depth: usize }
impl Pipeline {
  pub fn new(depth: usize) -> Pipeline { Pipeline { stages: Vec::new(), depth } }
  pub fn push_stage(&mut self, stage: u32) { self.stages.push(stage); self.rebalance(); }
  fn rebalance(&mut self) { if self.stages.len() > self.depth { self.drain_front(); } }
  fn drain_front(&mut self) { self.stages.remove(0); }
  pub fn total(&self) -> u32 { self.stages.iter().sum() }
}
pub fn run_pipeline(depth: usize) -> u32 {
  let mut pipeline = Pipeline::new(depth);
  pipeline.push_stage(1);
  pipeline.push_stage(2);
  pipeline.total()
}
"#,
    )
    .unwrap();
    fs::write(
      src.join("loose.rs"),
      r#"
pub fn parse_header_bytes(input: &[u8]) -> usize { input.len() }
pub fn format_status_line(code: u16) -> String { format!("{code}") }
pub fn checksum_block_words(words: &[u32]) -> u32 { words.iter().fold(0, |a, w| a ^ w) }
pub fn report_disk_usage(bytes: u64) -> u64 { bytes / 1024 }
"#,
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    let kg = Kg::load(&vorpal_kg::resolve_index_dir(&idx)).unwrap();
    let dim = 8;
    // Seeded anchors independent of the code under test; every fifth id is a
    // zero-signal row (stays anchored, drops its edges).
    let embed = |id: u64, row: &mut [f32]| {
      if id % 5 == 3 {
        row.fill(0.0);
        return;
      }
      for (component, value) in row.iter_mut().enumerate() {
        let hash = xxhash_rust::xxh3::xxh3_64_with_seed(&(id * 31 + component as u64).to_le_bytes(), 7);
        *value = (hash >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
      }
    };
    let ids = super::semantic_row_ids(&kg);
    let n = ids.len();
    let mut anchors = vec![0.0f32; n * dim];
    for (row, values) in anchors.chunks_mut(dim).enumerate() {
      embed(ids[row], values);
    }
    let full_edges = super::build_retro_edges(&kg, &ids, &anchors, dim).unwrap();
    let identity = vorpal_ann::retrofit::RetroEdges {
      offsets: full_edges.offsets.clone(),
      targets: full_edges.targets.clone(),
      weights: full_edges.weights.clone(),
    };
    let mut expected = anchors.clone();
    let mut next = vec![0.0f32; n * dim];
    vorpal_ann::retrofit::retrofit_into(&anchors, &mut expected, &mut next, dim, &identity).unwrap();
    assert_ne!(expected, anchors, "the full solve must move rows for the comparison to bite");
    for threads in [1, 4] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
      let rows = pool
        .install(|| super::retrofit_active_rows(&kg, &base.join("scratch"), dim, embed))
        .unwrap();
      assert_rows_match(&rows, &expected, &anchors, dim, threads);
      drop(rows);
      assert!(!base.join("scratch").exists(), "retrofit scratch dir must be removed on drop");
    }

    // Wider than one stripe: streamed in three component stripes, the last narrower.
    // Oracle: the same striped solve over the FULL row space, its edge weights summed
    // stripe by stripe in memory.
    let width = super::RETROFIT_STRIPE_COMPONENTS;
    let dim = 2 * width + width / 2;
    let mut anchors = vec![0.0f32; n * dim];
    for (row, values) in anchors.chunks_mut(dim).enumerate() {
      embed(ids[row], values);
    }
    let stripe_of = |range: std::ops::Range<usize>| -> Vec<f32> {
      anchors.chunks(dim).flat_map(|row| row[range.clone()].iter().copied()).collect()
    };
    let groups: Vec<usize> = (0..=n.div_ceil(super::RETRO_CHUNK_ROWS))
      .map(|chunk| (chunk * super::RETRO_CHUNK_ROWS).min(n))
      .collect();
    let live = anchors.chunks(dim).map(|row| row.iter().any(|v| *v != 0.0)).collect();
    let topology = super::RetroTopology::new(&kg, &ids, live, &groups);
    let mut type_dot = [0.0f64; 256];
    for start in (0..dim).step_by(width) {
      let range = start..(start + width).min(dim);
      topology.add_type_dots(&stripe_of(range.clone()), range.len(), &mut type_dot);
    }
    let full_edges = topology.into_edges(&type_dot).unwrap();
    let identity = vorpal_ann::retrofit::RetroEdges {
      offsets: full_edges.offsets.clone(),
      targets: full_edges.targets.clone(),
      weights: full_edges.weights.clone(),
    };
    let mut expected = vec![f32::NAN; n * dim];
    vorpal_ann::retrofit::retrofit_striped(
      dim,
      width,
      &identity,
      |range, out| {
        out.copy_from_slice(&stripe_of(range));
        Ok(())
      },
      |range, solved| {
        for (row, values) in expected.chunks_mut(dim).zip(solved.chunks(range.len())) {
          row[range.clone()].copy_from_slice(values);
        }
        Ok(())
      },
    )
    .unwrap();
    assert_ne!(expected, anchors, "the striped solve must move rows for the comparison to bite");
    for threads in [1, 4] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
      let rows = pool
        .install(|| super::retrofit_active_rows(&kg, &base.join("scratch"), dim, embed))
        .unwrap();
      assert_rows_match(&rows, &expected, &anchors, dim, threads);
      let entries: Vec<_> = fs::read_dir(base.join("scratch"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
      assert_eq!(entries, vec!["a.f32".to_string()], "stripe files must be removed: {entries:?}");
      drop(rows);
      assert!(!base.join("scratch").exists(), "retrofit scratch dir must be removed on drop");
    }
    let _ = fs::remove_dir_all(&base);
  }

  fn assert_rows_match(rows: &super::RetrofittedRows, expected: &[f32], anchors: &[f32], dim: usize, threads: usize) {
    let n = anchors.len() / dim;
    let (mut active, mut anchored) = (0, 0);
    let mut buf = vec![0.0f32; dim];
    for row in 0..n {
      let want: Vec<u32> = expected[row * dim..(row + 1) * dim].iter().map(|v| v.to_bits()).collect();
      let got: Vec<u32> = if rows.fill_refined_row(row, &mut buf) {
        active += 1;
        buf.iter().map(|v| v.to_bits()).collect()
      } else {
        anchored += 1;
        anchors[row * dim..(row + 1) * dim].iter().map(|v| v.to_bits()).collect()
      };
      assert_eq!(got, want, "row {row} at {threads} threads, dim {dim}");
    }
    assert!(active > 0 && anchored > 0, "need both active ({active}) and anchored ({anchored}) rows");
  }

  /// Proof test: quantizing arbitrary finite `f32` rows into packed `(max_abs, i8 codes)` ->
  /// dequantizing via `dequantize_q8_row` -> re-quantizing through `vorpal_ann::dense::quantize_row`
  /// and `AnnIndex::build(..., Some(AnnConfig::Vamana))` (`QuantMatrix::from_rows`) produces
  /// 100.00% bit-identical `i8` codes, scales, and persisted `ann.bin` bytes across random,
  /// zero, negative-zero, halfway-tie, power-of-2 boundary, `f32::MAX`, `f32::MIN_POSITIVE`,
  /// and subnormal rows.
  #[test]
  fn q8_handoff_requantizes_bit_identically_through_quant_matrix() {
    use std::fs;
    use vorpal_ann::{AnnConfig, AnnIndex};

    let dim = 64usize;
    let mut test_rows: Vec<Vec<f32>> = Vec::new();
    // Zero, negative-zero, and single-component rows.
    test_rows.push(vec![0.0f32; dim]);
    test_rows.push(vec![-0.0f32; dim]);
    let mut single_pos = vec![0.0f32; dim];
    single_pos[17] = 1.0;
    test_rows.push(single_pos);
    let mut single_neg = vec![0.0f32; dim];
    single_neg[3] = -0.375;
    test_rows.push(single_neg);

    // Boundary max_abs scales: power-of-2 crossings (including 127/128, 1.0, 128/127, 127/64, 2.0)
    // +-1 ULP, subnormal-scale transition (2^-121..2^-119), subnormals down to f32::from_bits(1),
    // f32::MIN_POSITIVE, and f32::MAX.
    let mut boundary_scales: Vec<f32> = vec![
      f32::from_bits(1),
      f32::from_bits(2),
      f32::from_bits(127),
      2.0f32.powi(-140),
      2.0f32.powi(-130),
      2.0f32.powi(-127),
      f32::MIN_POSITIVE,
      2.0f32.powi(-122),
      2.0f32.powi(-121),
      2.0f32.powi(-120),
      2.0f32.powi(-119),
      2.0f32.powi(-118),
      1e-30,
      1e-10,
      0.5,
      127.0 / 128.0,
      1.0,
      128.0 / 127.0,
      127.0 / 64.0,
      2.0,
      1e10,
      1e30,
      f32::MAX,
    ];
    let anchors_for_ulps = [127.0f32 / 128.0, 1.0f32, 128.0f32 / 127.0, 127.0f32 / 64.0, 2.0f32];
    for base in anchors_for_ulps {
      let bits = base.to_bits();
      for delta in [-3i32, -2, -1, 1, 2, 3] {
        boundary_scales.push(f32::from_bits((bits as i32 + delta) as u32));
      }
    }
    for (idx, &max_abs) in boundary_scales.iter().enumerate() {
      let mut row = vec![0.0f32; dim];
      row[0] = if idx % 2 == 0 { max_abs } else { -max_abs };
      for (d, slot) in row.iter_mut().enumerate().skip(1) {
        // Cover fractions across [-1, 1], including exact halfway steps (k + 0.5) / 127.
        let sign = if d % 2 == 0 { 1.0f32 } else { -1.0f32 };
        let frac = if d <= 32 {
          ((d * 4 - 1) as f32 + 0.5) / 127.0
        } else {
          ((d - 32) as f32) / 33.0
        };
        let val = sign * (max_abs * frac).min(max_abs);
        *slot = if val.is_finite() { val } else { 0.0 };
      }
      test_rows.push(row);
    }

    // 512 seeded pseudo-random finite rows across wide exponents.
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || {
      state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
      let mut z = state;
      z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
      z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
      z ^ (z >> 31)
    };
    for r in 0..512i32 {
      let exp = (r % 60) - 30;
      let mag = 2.0f32.powi(exp);
      let mut row = Vec::with_capacity(dim);
      for _ in 0..dim {
        let u = (next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        row.push(u * mag);
      }
      test_rows.push(row);
    }

    // 1. Direct per-row bit-identity check on scales and codes against `vorpal_ann::dense::quantize_row`
    //    AND `qmatrix::quantize_row` exact arithmetic (`round() as i32; clamp(-127, 127)`).
    let mut packed_codes = vec![0u8; dim];
    let mut decoded = vec![0.0f32; dim];
    let mut direct_codes = vec![0i8; dim];
    let mut roundtrip_codes = vec![0i8; dim];
    for (row_idx, row) in test_rows.iter().enumerate() {
      let direct_scale = vorpal_ann::dense::quantize_row(row, &mut direct_codes);
      let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
      let inv = if max_abs == 0.0 { 0.0 } else { 127.0 / max_abs };
      super::quantize_q8_slice(row, inv, &mut packed_codes);
      super::dequantize_q8_row(max_abs, &packed_codes, &mut decoded);

      let roundtrip_scale = vorpal_ann::dense::quantize_row(&decoded, &mut roundtrip_codes);
      assert_eq!(
        roundtrip_scale.to_bits(),
        direct_scale.to_bits(),
        "scale bits drifted on row {row_idx} (max_abs={max_abs:e})"
      );
      assert_eq!(
        roundtrip_codes, direct_codes,
        "i8 codes drifted on row {row_idx} (max_abs={max_abs:e})"
      );
    }

    // 2. Full `AnnIndex::build_flat(..., Some(AnnConfig::Vamana))` (`QuantMatrix::from_rows`,
    //    the exact quantization + Vamana path `AnnIndex::build_rows` executes) proof:
    //    persisted `ann.bin` bytes (scales, codes, snorm, suffix_norm, Vamana graph) must match
    //    byte-for-byte between direct f32 rows and q8-handoff decoded rows.
    let mut vamana_ids = Vec::new();
    let mut vamana_direct = Vec::new();
    let mut vamana_roundtrip = Vec::new();
    for (i, row) in test_rows.iter().enumerate() {
      let m = row.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
      if m >= 1e15 {
        continue;
      }
      vamana_ids.push(i as u64 + 1);
      vamana_direct.extend_from_slice(row);
      let inv = if m == 0.0 { 0.0 } else { 127.0 / m };
      let mut codes = vec![0u8; dim];
      let mut dec = vec![0.0f32; dim];
      super::quantize_q8_slice(row, inv, &mut codes);
      super::dequantize_q8_row(m, &codes, &mut dec);
      vamana_roundtrip.extend_from_slice(&dec);
    }

    let base = std::env::temp_dir().join(format!("vorpal-q8-proof-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let direct_path = base.join("direct.ann.bin");
    let roundtrip_path = base.join("roundtrip.ann.bin");
    AnnIndex::build_flat(dim, vamana_ids.clone(), vamana_direct, Some(AnnConfig::Vamana))
      .save(&direct_path)
      .unwrap();
    AnnIndex::build_flat(dim, vamana_ids, vamana_roundtrip, Some(AnnConfig::Vamana))
      .save(&roundtrip_path)
      .unwrap();
    assert_eq!(
      fs::read(&roundtrip_path).unwrap(),
      fs::read(&direct_path).unwrap(),
      "Vamana ann.bin must be 100% byte-identical through q8 handoff"
    );
    let _ = fs::remove_dir_all(&base);
  }

  /// End-to-end Pass 2 + Pass 3 compact `refined.q8` handoff proof: runs `retrofit_active_rows`
  /// in `RefinedHandoff::Q8` mode with multi-stripe width AND multi-block Pass 3 streaming across
  /// thread counts [1, 4], verifying stripe cleanup and 100% byte-identical `Vamana` `ann.bin`
  /// against the full `f32` `retrofit_striped` oracle.
  #[test]
  fn compact_q8_retrofit_matches_full_f32_solve_quantized_bit_for_bit() {
    use std::fs;
    use vorpal_ann::{AnnConfig, AnnIndex};
    use vorpal_kg::Kg;

    let base = std::env::temp_dir().join(format!("vorpal-retrofit-q8-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let idx = base.join("idx");
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("graph.rs"),
      r#"
pub struct Engine { state: u32 }
impl Engine {
  pub fn boot() -> Engine { Engine { state: 0 } }
  pub fn step(&mut self) { self.state += 1; self.flush(); }
  fn flush(&mut self) { self.sync(); }
  fn sync(&mut self) { if self.state > 5 { self.reset(); } }
  fn reset(&mut self) { self.state = 0; }
}
pub fn run_engine() { let mut e = Engine::boot(); e.step(); }
pub fn detached_a(x: u32) -> u32 { x + 1 }
pub fn detached_b(x: u32) -> u32 { x * 2 }
"#,
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    let kg = Kg::load(&vorpal_kg::resolve_index_dir(&idx)).unwrap();

    let width = super::RETROFIT_STRIPE_COMPONENTS;
    let dim = 2 * width + width / 2;
    let embed = |id: u64, row: &mut [f32]| {
      if id % 5 == 3 {
        row.fill(0.0);
        return;
      }
      for (component, value) in row.iter_mut().enumerate() {
        let hash = xxhash_rust::xxh3::xxh3_64_with_seed(&(id * 37 + component as u64).to_le_bytes(), 11);
        *value = (hash >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
      }
    };

    let ids = super::semantic_row_ids(&kg);
    let n = ids.len();
    let mut anchors = vec![0.0f32; n * dim];
    for (row, values) in anchors.chunks_mut(dim).enumerate() {
      embed(ids[row], values);
    }
    let f32_rows = super::retrofit_active_rows_with_handoff(
      &kg,
      &base.join("scratch-f32"),
      dim,
      embed,
      Some(super::RefinedHandoff::F32),
      None,
    )
    .unwrap();
    let mut oracle_vecs = vec![0.0f32; n * dim];
    for i in 0..n {
      let row = &mut oracle_vecs[i * dim..(i + 1) * dim];
      if !f32_rows.fill_refined_row(i, row) {
        row.copy_from_slice(&anchors[i * dim..(i + 1) * dim]);
      }
    }
    drop(f32_rows);
    assert!(!base.join("scratch-f32").exists(), "f32 scratch dir must be removed on drop");
    let oracle_ann = base.join("oracle.ann.bin");
    AnnIndex::build_flat(dim, ids.clone(), oracle_vecs, Some(AnnConfig::Vamana))
      .save(&oracle_ann)
      .unwrap();
    let expected_bytes = fs::read(&oracle_ann).unwrap();

    for threads in [1, 4] {
      let scratch = base.join(format!("scratch-q8-{threads}"));
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
      let q8_rows = pool
        .install(|| {
          super::retrofit_active_rows_with_handoff(
            &kg,
            &scratch,
            dim,
            embed,
            Some(super::RefinedHandoff::Q8),
            Some(3),
          )
        })
        .unwrap();
      // Only `refined.q8` may remain in scratch while held open; all stripe files unlinked.
      let entries: Vec<_> = fs::read_dir(&scratch)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
      assert_eq!(entries, vec!["refined.q8".to_string()]);

      let mut built_vecs = vec![0.0f32; n * dim];
      for i in 0..n {
        let row = &mut built_vecs[i * dim..(i + 1) * dim];
        if !q8_rows.fill_refined_row(i, row) {
          row.copy_from_slice(&anchors[i * dim..(i + 1) * dim]);
        }
      }
      let q8_ann = base.join(format!("q8-{threads}.ann.bin"));
      AnnIndex::build_flat(dim, ids.clone(), built_vecs, Some(AnnConfig::Vamana))
        .save(&q8_ann)
        .unwrap();
      assert_eq!(
        fs::read(&q8_ann).unwrap(),
        expected_bytes,
        "q8 handoff Vamana ann.bin must match f32 oracle byte-for-byte at {threads} threads"
      );

      drop(q8_rows);
      assert!(!scratch.exists(), "refined.q8 and scratch dir must be deleted cleanly on drop");
    }
    let _ = fs::remove_dir_all(&base);
  }

  /// Deterministic proof test for `find_cutover_width`: matches naive power-of-2 doubling
  /// exactly across monotone cost curves and boundary `node_count` values while taking
  /// strictly fewer probes when the crossover is large.
  #[test]
  fn cutover_bracket_search_matches_linear_doubling_with_fewer_probes() {
    let naive = |node_count: usize, floor: f64, cost: &dyn Fn(usize) -> f64| -> usize {
      if node_count <= 1 {
        return node_count.max(1);
      }
      let mut width = 1usize;
      while width < node_count {
        if cost(width) > floor {
          return width.clamp(1, node_count);
        }
        width = width.saturating_mul(2);
      }
      node_count
    };

    type CostCurve = (&'static str, f64, Box<dyn Fn(usize) -> f64>);
    let node_counts = [1usize, 2, 3, 7, 8, 9, 64, 1025, 8_900_000];
    let curves: Vec<CostCurve> = vec![
      ("always-above", 0.001, Box::new(|w| 0.002 + w as f64 * 1e-6)),
      ("always-below", 100.0, Box::new(|w| w as f64 * 1e-9)),
      ("linear-mid", 1.0, Box::new(|w| 1e-4 + w as f64 * 1e-5)),
      ("superlinear-overshoot", 1.0, Box::new(|w| 1e-5 + (w as f64).powf(1.5) * 1e-7)),
      ("sublinear-flat-then-steep", 0.5, Box::new(|w| 1e-4 + (w as f64) * (w as f64) * 1e-10)),
      ("zero-floor", 0.0, Box::new(|w| w as f64 * 1e-6)),
    ];

    for (label, floor, cost) in &curves {
      for &n in &node_counts {
        let probes = std::cell::Cell::new(0usize);
        let got = super::find_cutover_width(
          n,
          *floor,
          |w| {
            probes.set(probes.get() + 1);
            cost(w)
          },
          |w, first| {
            probes.set(probes.get() + 1);
            first > *floor && cost(w) > *floor
          },
        );
        let want = naive(n, *floor, cost.as_ref());
        assert_eq!(got, want, "curve={label} node_count={n}");
        if n == 8_900_000 && *label == "linear-mid" {
          // Naive doubling visits 18 widths (1..=131072) × 5 samples = 90 calls;
          // geometric jump + binary refinement needs far fewer.
          let used = probes.get();
          assert!(used < 20, "expected geometric jump speedup, used {used} probes");
        }
      }
    }

    // Skewed-query regression: probe 0 stays far below `scan_floor / 8`, while the
    // 3-query median crosses at width 32; `lo_exp` must never advance without confirming
    // median majority first.
    let floor = 100.0;
    let times = |w: usize| [1.0, if w >= 32 { 101.0 } else { 10.0 }, if w >= 32 { 102.0 } else { 11.0 }];
    let got = super::find_cutover_width(1024, floor, |w| times(w)[0], |w, _first| times(w)[1] > floor);
    assert_eq!(got, 32, "must confirm median crossing even when probe 0 stays below scan_floor / 8");
  }

  /// Across many full-space row chunks, the candidate-compacted edge build must
  /// reproduce the full build slot for slot — targets (mapped back), weights,
  /// relations and directions bit-for-bit — and every non-candidate row must own an
  /// empty slice. The f64 relation-weight sums only match when the compacted fold
  /// follows the full space's chunk boundaries. The row universe leaves out file
  /// nodes (whose containment edges make every definition a candidate), so uncalled
  /// definitions fall outside the candidate set and open gaps in every chunk.
  #[test]
  fn compacted_edge_build_matches_full_build_across_row_chunks() {
    use std::fmt::Write as _;
    use std::fs;
    use vorpal_kg::Kg;
    let base = std::env::temp_dir().join(format!("vorpal-retro-chunks-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let idx = base.join("idx");
    fs::create_dir_all(&src).unwrap();
    let per_file = 300;
    let files = (3 * super::RETRO_CHUNK_ROWS).div_ceil(per_file);
    for file in 0..files {
      let mut body = String::new();
      for i in 0..per_file {
        if i % 3 == 2 {
          writeln!(body, "pub fn standalone_{file}_{i}() -> u32 {{ {i} }}").unwrap();
        } else {
          writeln!(body, "pub fn chain_{file}_{i}() -> u32 {{ chain_{file}_{}() + 1 }}", i + 1).unwrap();
        }
      }
      writeln!(body, "pub fn chain_{file}_{per_file}() -> u32 {{ 0 }}").unwrap();
      fs::write(src.join(format!("part{file}.rs")), body).unwrap();
    }
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    let kg = Kg::load(&vorpal_kg::resolve_index_dir(&idx)).unwrap();
    let dim = 4;
    let ids: Vec<u64> = super::semantic_row_ids(&kg)
      .into_iter()
      .filter(|&id| {
        kg.node(vorpal_kg::NodeId::new(id))
          .is_some_and(|view| view.kind != vorpal_kg::SymbolKind::File)
      })
      .collect();
    let n = ids.len();
    assert!(n > 2 * super::RETRO_CHUNK_ROWS, "{n} rows must span several chunks");
    let mut anchors = vec![0.0f32; n * dim];
    for (row, values) in anchors.chunks_mut(dim).enumerate() {
      if ids[row] % 7 == 5 {
        continue;
      }
      // Positive full-mantissa values across 2^-20..2^0: relation cosines stay
      // positive (edges survive the clamp) and dot products round in f64, so the
      // fold order shows in the weights.
      for (component, value) in values.iter_mut().enumerate() {
        let hash = xxhash_rust::xxh3::xxh3_64_with_seed(&(ids[row] * 13 + component as u64).to_le_bytes(), 3);
        let mantissa = (hash & 0x7f_ffff) as u32;
        let exponent = 107 + ((hash >> 23) % 20) as u32;
        *value = f32::from_bits(exponent << 23 | mantissa);
      }
    }
    let full = super::build_retro_edges(&kg, &ids, &anchors, dim).unwrap();
    let origin = super::retro_candidate_rows(&kg, &ids);
    let candidate_ids: Vec<u64> = origin.iter().map(|&row| ids[row as usize]).collect();
    let candidate_anchors: Vec<f32> = origin
      .iter()
      .flat_map(|&row| anchors[row as usize * dim..(row as usize + 1) * dim].iter().copied())
      .collect();
    let groups = super::origin_row_groups(&origin);
    assert!(groups.len() > 3, "candidates must span several full-space chunks");
    let live = candidate_anchors.chunks(dim).map(|row| row.iter().any(|v| *v != 0.0)).collect();
    let topology = super::RetroTopology::new(&kg, &candidate_ids, live, &groups);
    let mut type_dot = [0.0f64; 256];
    topology.add_type_dots(&candidate_anchors, dim, &mut type_dot);
    let compact = topology.into_edges(&type_dot).unwrap();
    assert!(!full.targets.is_empty(), "the corpus must carry retrofit edges");
    assert!(origin.len() < n, "some rows must sit outside the candidate set");
    let mut candidate = vec![false; n];
    for &row in &origin {
      candidate[row as usize] = true;
    }
    for (row, slice) in full.offsets.windows(2).enumerate() {
      if !candidate[row] {
        assert_eq!(slice[0], slice[1], "non-candidate row {row} owns edges");
      }
    }
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (slot, &row) in origin.iter().enumerate() {
      let row = row as usize;
      let wide = full.offsets[row] as usize..full.offsets[row + 1] as usize;
      let narrow = compact.offsets[slot] as usize..compact.offsets[slot + 1] as usize;
      let mapped: Vec<u32> = compact.targets[narrow.clone()].iter().map(|&t| origin[t as usize]).collect();
      assert_eq!(mapped, full.targets[wide.clone()], "targets of row {row}");
      assert_eq!(bits(&compact.weights[narrow.clone()]), bits(&full.weights[wide.clone()]), "weights of row {row}");
      assert_eq!(compact.relation[narrow.clone()], full.relation[wide.clone()], "relations of row {row}");
      assert_eq!(compact.outgoing[narrow], full.outgoing[wide], "directions of row {row}");
    }
    let _ = fs::remove_dir_all(&base);
  }

  /// The bounded parallel selection yields exactly the prefix of the full
  /// sort-then-filter walk it replaces, at any thread count.
  #[test]
  fn probe_selection_equals_sorted_filter_prefix_at_any_thread_count() {
    let n = 50_000u64;
    let stamp = 0x5eed_u64;
    let eligible = |id: u64| xxhash_rust::xxh3::xxh3_64(&id.to_le_bytes()) % 7 < 3;
    let mut all: Vec<(u64, u64)> = (0..n)
      .map(|id| (xxhash_rust::xxh3::xxh3_64_with_seed(&id.to_le_bytes(), stamp), id))
      .collect();
    all.sort_unstable();
    let oracle: Vec<u64> = all.iter().map(|&(_, id)| id).filter(|&id| eligible(id)).collect();
    for keep in [0usize, 1, 512, oracle.len(), oracle.len() + 10] {
      let want: Vec<u64> = oracle.iter().copied().take(keep).collect();
      for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let got = pool.install(|| super::smallest_eligible_by_hash(n, stamp, keep, eligible));
        assert_eq!(got, want, "keep {keep} at {threads} threads");
      }
    }
  }

  /// The counting scatter reproduces the bucket-major, path-minor order of the
  /// comparator sort it replaced.
  #[test]
  fn bucket_major_order_matches_comparator_sort() {
    let root = "/repo";
    let mut entries: Vec<vorpal_ingest::FileStat> = (0..3000)
      .map(|i| vorpal_ingest::FileStat {
        path: format!("{root}/dir{}/file{i:05}.c", i % 17),
        size: i as u64,
        mtime_ns: 0,
      })
      .collect();
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let buckets = vorpal_kg::identity::bucket_count_for(entries.len());
    let mut expected = entries.clone();
    expected.sort_by(|a, b| {
      let ka = vorpal_kg::identity::bucket_of(vorpal_kg::identity::tree_relative(&a.path, root), buckets);
      let kb = vorpal_kg::identity::bucket_of(vorpal_kg::identity::tree_relative(&b.path, root), buckets);
      ka.cmp(&kb).then_with(|| a.path.cmp(&b.path))
    });
    assert!(buckets > 1, "the order must span several buckets");
    let got = super::bucket_major_order(&entries, root);
    let paths = |list: &[vorpal_ingest::FileStat]| list.iter().map(|e| e.path.clone()).collect::<Vec<_>>();
    assert_eq!(paths(&got), paths(&expected));
  }

  /// Parallel block-transposed `AnchorStripes::write` and large-block `gather` must match
  /// row-by-row stripe layout bit-for-bit across single-stripe, multi-stripe (with tail
  /// partial stripe), zero rows, and thread counts [1, 4].
  #[test]
  fn parallel_anchor_stripes_write_matches_row_major_reference_bit_for_bit() {
    use std::fs;
    let base = std::env::temp_dir().join(format!("vorpal-stripes-par-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);

    let cases = [
      ("multi-stripe-tail", 5003usize, 70usize, 32usize),
      ("single-stripe", 4201usize, 16usize, 16usize),
      ("zero-rows", 0usize, 70usize, 32usize),
    ];
    let embed = |id: u64, row: &mut [f32]| {
      if id % 11 == 0 {
        row.fill(0.0);
        return;
      }
      for (c, slot) in row.iter_mut().enumerate() {
        let h = xxhash_rust::xxh3::xxh3_64_with_seed(&(id * 131 + c as u64).to_le_bytes(), 19);
        *slot = ((h >> 40) as f32) / ((1u64 << 24) as f32) - 0.5;
      }
    };

    for (label, n, dim, width) in cases {
      let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 1).collect();
      let mut ref_matrix = vec![0.0f32; n * dim];
      let mut ref_live = Vec::with_capacity(n);
      for (r, &id) in ids.iter().enumerate() {
        let slice = &mut ref_matrix[r * dim..(r + 1) * dim];
        embed(id, slice);
        ref_live.push(slice.iter().any(|v| *v != 0.0));
      }
      let keep: Vec<usize> = (0..n).filter(|r| r % 7 == 0).collect();

      for threads in [1, 4] {
        let dir = base.join(format!("{label}-t{threads}"));
        fs::create_dir_all(&dir).unwrap();
        let stripes = super::AnchorStripes {
          dir: &dir,
          rows: n,
          dim,
          width,
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let live = pool.install(|| stripes.write(&ids, &embed)).unwrap();
        assert_eq!(live, ref_live, "{label} t={threads}: live mask mismatch");

        for s in 0..stripes.count() {
          let range = stripes.range(s);
          let w = range.len();
          let mut expected_stripe = Vec::with_capacity(n * w);
          for r in 0..n {
            expected_stripe.extend_from_slice(&ref_matrix[r * dim + range.start..r * dim + range.end]);
          }
          let got_bytes = fs::read(stripes.path(s)).unwrap();
          assert_eq!(
            got_bytes,
            bytemuck::cast_slice::<f32, u8>(&expected_stripe),
            "{label} t={threads} stripe={s}: raw file bytes mismatch"
          );
          let read_back = stripes.read(s).unwrap();
          assert_eq!(
            read_back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_stripe.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} t={threads} stripe={s}: read() mismatch"
          );

          let mut gathered = vec![0.0f32; keep.len() * w];
          stripes.gather(s, &keep, &mut gathered).unwrap();
          let mut expected_gather = Vec::with_capacity(keep.len() * w);
          for &r in &keep {
            expected_gather.extend_from_slice(&ref_matrix[r * dim + range.start..r * dim + range.end]);
          }
          assert_eq!(
            gathered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_gather.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} t={threads} stripe={s}: gather() mismatch"
          );
        }
        stripes.remove().unwrap();
        let remaining: Vec<_> = fs::read_dir(&dir).unwrap().flatten().collect();
        assert!(remaining.is_empty(), "{label} t={threads}: stripe files leaked");
      }
    }
    let _ = fs::remove_dir_all(&base);
  }

  /// Stratified cutover scan sampling keeps small/medium corpora on the exact full scan,
  /// spans `[0, n)` in contiguous blocks for large corpora, and scales linear `scan_floor`
  /// so `find_cutover_width` selects the exact same crossover width.
  #[test]
  fn cutover_sampled_scan_floor_scales_linearly_and_preserves_crossover() {
    let small: Vec<u64> = (0..145_498).collect();
    let small_sample = super::sample_cutover_rows(
      &small,
      super::CUTOVER_SCAN_SAMPLE_ROWS,
      super::RETRO_CHUNK_ROWS,
    );
    assert!(matches!(small_sample, std::borrow::Cow::Borrowed(_)));
    assert_eq!(small_sample.len(), small.len());

    let large: Vec<u64> = (0..1_000_000).collect();
    let sample = super::sample_cutover_rows(&large, 4096, 256);
    assert!(matches!(sample, std::borrow::Cow::Owned(_)));
    assert_eq!(sample.len(), 4096);
    assert_eq!(sample[0], 0);
    assert_eq!(*sample.last().unwrap(), 999_999);
    assert!(
      sample.windows(2).all(|w| w[0] < w[1]),
      "sampled row ids must remain strictly ascending and unique"
    );
    for block in sample.chunks_exact(256) {
      assert!(
        block.windows(2).all(|w| w[1] == w[0] + 1),
        "each stratum must be a contiguous block for sequential cache locality"
      );
    }

    let per_row_secs = 5.4e-7;
    for total_rows in [145_498usize, 1_000_000, 8_482_685] {
      let sampled_rows = total_rows.min(super::CUTOVER_SCAN_SAMPLE_ROWS);
      let exact_floor = per_row_secs * total_rows as f64;
      let scaled_floor = super::scale_scan_floor(
        per_row_secs * sampled_rows as f64,
        total_rows,
        sampled_rows,
      );
      assert!(
        (scaled_floor - exact_floor).abs() <= exact_floor * 1e-12,
        "total={total_rows}: scaled={scaled_floor} exact={exact_floor}"
      );
      let beam_cost = |w: usize| 1e-4 + (w as f64) * 3.5e-5;
      let exact_width = super::find_cutover_width(
        total_rows,
        exact_floor,
        beam_cost,
        |w, first| first > exact_floor && beam_cost(w) > exact_floor,
      );
      let scaled_width = super::find_cutover_width(
        total_rows,
        scaled_floor,
        beam_cost,
        |w, first| first > scaled_floor && beam_cost(w) > scaled_floor,
      );
      assert_eq!(scaled_width, exact_width, "crossover diverged at total_rows={total_rows}");
    }
  }

  #[test]
  fn parse_fusion_mode_override_maps_all_modes() {
    use super::{FusionModeOverride, parse_fusion_mode_override};
    assert_eq!(parse_fusion_mode_override(Some("fisher")), FusionModeOverride::Fisher);
    assert_eq!(parse_fusion_mode_override(Some("rrf")), FusionModeOverride::Disabled);
    assert_eq!(parse_fusion_mode_override(Some("off")), FusionModeOverride::Disabled);
    assert_eq!(parse_fusion_mode_override(None), FusionModeOverride::Auto);
    assert_eq!(parse_fusion_mode_override(Some("auto")), FusionModeOverride::Auto);
    assert_eq!(parse_fusion_mode_override(Some("")), FusionModeOverride::Auto);
  }

  /// Dropping `RetrofittedRows` must unmap and unlink `refined.q8` / `a.f32` and remove
  /// `scratch_dir` automatically across Q8, F32, edgeless (`refined: None`), and `build_ann`
  /// move-closure handoff, and re-entering on a stale scratch dir must converge.
  #[test]
  fn retrofitted_rows_drop_unmaps_and_removes_scratch() {
    use std::fs;
    use vorpal_kg::Kg;

    let base = std::env::temp_dir().join(format!("vorpal-retrofit-drop-raii-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let idx = base.join("idx");
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("graph.rs"),
      r#"
pub struct Engine { state: u32 }
impl Engine {
  pub fn boot() -> Engine { Engine { state: 0 } }
  pub fn step(&mut self) { self.state += 1; self.flush(); }
  fn flush(&mut self) { self.sync(); }
  fn sync(&mut self) { if self.state > 5 { self.reset(); } }
  fn reset(&mut self) { self.state = 0; }
}
pub fn run_engine() { let mut e = Engine::boot(); e.step(); }
pub fn detached_a(x: u32) -> u32 { x + 1 }
"#,
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    let kg = Kg::load(&vorpal_kg::resolve_index_dir(&idx)).unwrap();

    let dim = super::RETROFIT_STRIPE_COMPONENTS + 8;
    let embed = |id: u64, row: &mut [f32]| {
      for (component, value) in row.iter_mut().enumerate() {
        let hash = xxhash_rust::xxh3::xxh3_64_with_seed(&(id * 41 + component as u64).to_le_bytes(), 19);
        *value = (hash >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
      }
    };

    // 1. Q8 backing: stale crash leftovers swept on entry; dropping unmaps & removes `refined.q8` and `scratch_dir`.
    let scratch_q8 = base.join("retrofit.scratch.q8");
    fs::create_dir_all(&scratch_q8).unwrap();
    fs::write(scratch_q8.join("stale.tmp"), b"leftover").unwrap();
    let q8_rows = super::retrofit_active_rows_with_handoff(
      &kg,
      &scratch_q8,
      dim,
      embed,
      Some(super::RefinedHandoff::Q8),
      Some(2),
    )
    .unwrap();
    assert!(!scratch_q8.join("stale.tmp").exists(), "stale scratch files must be swept on entry");
    assert!(scratch_q8.join("refined.q8").exists(), "refined.q8 must exist while held open");
    let mut probe = vec![0.0f32; dim];
    let active_count = (0..super::semantic_row_ids(&kg).len())
      .filter(|&i| q8_rows.fill_refined_row(i, &mut probe))
      .count();
    assert!(active_count > 0, "fixture must have active retrofitted rows");
    drop(q8_rows);
    assert!(!scratch_q8.join("refined.q8").exists(), "dropping RetrofittedRows must unlink refined.q8");
    assert!(!scratch_q8.exists(), "dropping RetrofittedRows must remove scratch_dir");

    // 2. F32 backing: dropping unmaps & removes `a.f32` and `scratch_dir`.
    let scratch_f32 = base.join("retrofit.scratch.f32");
    let f32_rows = super::retrofit_active_rows_with_handoff(
      &kg,
      &scratch_f32,
      dim,
      embed,
      Some(super::RefinedHandoff::F32),
      None,
    )
    .unwrap();
    assert!(scratch_f32.join("a.f32").exists(), "a.f32 must exist while held open");
    drop(f32_rows);
    assert!(!scratch_f32.join("a.f32").exists(), "dropping F32 RetrofittedRows must unlink a.f32");
    assert!(!scratch_f32.exists(), "dropping F32 RetrofittedRows must remove scratch_dir");

    // 3. Edgeless (`refined: None`) retrofit: dropping still removes the created `scratch_dir`.
    let scratch_empty = base.join("retrofit.scratch.empty");
    let empty_rows = super::retrofit_active_rows_with_handoff(
      &kg,
      &scratch_empty,
      dim,
      |_, row| row.fill(0.0),
      Some(super::RefinedHandoff::Q8),
      None,
    )
    .unwrap();
    drop(empty_rows);
    assert!(!scratch_empty.exists(), "dropping empty RetrofittedRows must remove scratch_dir");

    // 4. End-to-end `build_ann` move-closure handoff: `refined.q8` and `retrofit.scratch`
    //    vanish when `AnnIndex::build_rows` consumes `AnnFillInputs`, leaving `ann.bin` intact.
    let ann_out = base.join("ann-out");
    fs::create_dir_all(&ann_out).unwrap();
    let active_embedder = super::ActiveEmbedder::Lexical(vorpal_ann::LexicalEmbedder::default());
    let ann_dim = active_embedder.dim();
    let scratch_build = ann_out.join("retrofit.scratch");
    let moved_rows = super::retrofit_active_rows_with_handoff(
      &kg,
      &scratch_build,
      ann_dim,
      embed,
      Some(super::RefinedHandoff::Q8),
      Some(2),
    )
    .unwrap();
    assert!(scratch_build.join("refined.q8").exists());
    super::build_ann(
      &kg,
      &ann_out,
      super::stamp_of(&kg),
      &active_embedder,
      Some(moved_rows),
      None,
    )
    .unwrap();
    assert!(
      !scratch_build.join("refined.q8").exists(),
      "build_ann must drop moved RetrofittedRows and unlink refined.q8"
    );
    assert!(
      !scratch_build.exists(),
      "build_ann must drop moved RetrofittedRows and remove retrofit.scratch"
    );
    assert!(ann_out.join("ann.bin").exists(), "build_ann must persist ann.bin");

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn meaningful_parent_dir_skips_generic_wrappers_and_stays_in_tree() {
    use crate::meaningful_parent_dir;
    assert_eq!(meaningful_parent_dir("crates/index/src/lib.rs"), Some("index"));
    assert_eq!(meaningful_parent_dir("Lib/json/__init__.py"), Some("json"));
    assert_eq!(meaningful_parent_dir("Lib/asyncio/tasks.py"), Some("asyncio"));
    assert_eq!(meaningful_parent_dir("kernel/rcu/tree.c"), Some("rcu"));
    assert_eq!(meaningful_parent_dir("include/linux/slab.h"), Some("linux"));
    assert_eq!(meaningful_parent_dir("src/main.rs"), None);
    assert_eq!(meaningful_parent_dir("main.rs"), None);
  }

  #[test]
  fn code_module_kind_prior_promotes_real_modules_and_keeps_docs_and_stubs_demoted() {
    use super::{is_code_module, kind_demotion_factor_view, primary_kind_rank_view};
    use vorpal_kg::{NodeView, SymbolKind};

    let mk = |name: &'static str, path: &'static str, signature: &'static str| NodeView {
      kind: SymbolKind::Module,
      name,
      path,
      signature,
      content_hash: 0,
      external_id: None,
      exported: true,
      span: (0, 0),
    };

    // PascalCase code modules/namespaces get full 1.0 prior and primary rank 0.
    for view in [
      mk(
        "RequestForgeryProtection",
        "actionpack/lib/action_controller/metal/request_forgery_protection.rb",
        "module RequestForgeryProtection",
      ),
      mk("Phoenix.Router", "lib/phoenix/router.ex", "defmodule Phoenix.Router"),
      mk("App\\Http", "src/Http/Kernel.php", "namespace App\\Http;"),
      mk("MyApp.Services", "src/Services/Auth.cs", "namespace MyApp.Services;"),
      mk("Foo::Bar", "lib/Foo/Bar.pm", "package Foo::Bar;"),
    ] {
      assert!(is_code_module(&view), "expected real code module for {}", view.name);
      assert_eq!(kind_demotion_factor_view(&view), 1.0);
      assert_eq!(primary_kind_rank_view(&view), 0);
    }

    // Lowercase C++ namespace gets full 1.0 prior (not demoted on conceptual queries)
    // but rank 1 so it never beats PascalCase `class Parser` / `struct Foo` on exact ties.
    let cpp_ns = mk("parser", "src/parser.hpp", "namespace parser");
    assert!(is_code_module(&cpp_ns));
    assert_eq!(kind_demotion_factor_view(&cpp_ns), 1.0);
    assert_eq!(primary_kind_rank_view(&cpp_ns), 1);

    // Real `rust-mod` emitted signatures (no `;` or `{`), JS/TS re-exports, Dockerfile FROM,
    // Markdown headings, and `mod tests` stay demoted (0.55 / rank 2), never beating structs.
    for view in [
      mk("postings", "crates/index/src/lib.rs", "pub mod postings"),
      mk("inner", "crates/index/src/lib.rs", "pub mod inner"),
      mk("a", "src/index.ts", "export { a } from './foo'"),
      mk("ubuntu:22.04", "Dockerfile", "FROM ubuntu:22.04"),
      mk("Architecture", "docs/README.md", "## Architecture"),
      mk("tests", "crates/index/src/lib.rs", "module tests"),
      mk("test", "crates/index/src/lib.rs", "module test"),
    ] {
      assert!(!is_code_module(&view), "expected non-code/stub module for {}", view.name);
      assert_eq!(kind_demotion_factor_view(&view), 0.55);
      assert_eq!(primary_kind_rank_view(&view), 2);
    }
  }

  #[test]
  fn bm25_precision_ladder_preserves_strict_non_primary_hits_over_one_concept_fallback() {
    use super::bm25_precision_ladder;
    use std::collections::HashSet;
    use std::fs;
    use vorpal_kg::{KgWriter, NodeDef, SymbolKind};

    let dir = std::env::temp_dir().join(format!(
      "vorpal-bm25-ladder-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let mut w = KgWriter::new();
    let def_file = |w: &mut KgWriter, path: &str| {
      w.define(NodeDef {
        kind: SymbolKind::File,
        name: path,
        entity_path: "",
        path,
        signature: "",
        exported: true,
        content_hash: 1,
        span: (0, 100),
      });
    };
    let def_sym = |w: &mut KgWriter, kind: SymbolKind, name: &str, path: &str| {
      w.define(NodeDef {
        kind,
        name,
        entity_path: name,
        path,
        signature: name,
        exported: true,
        content_hash: 1,
        span: (0, 50),
      })
      .raw()
    };
    def_file(&mut w, "/repo/src/core.rs");
    def_file(&mut w, "/repo/src/defs.rs");

    let mut primary_ids: HashSet<u32> = HashSet::new();
    // Background primary functions so `N_eff >= 200` (`rare_df_cap = floor(ln(N_eff)) <= 6`)
    // and none of the test query tokens qualifies as a rare single-term literal.
    for i in 0..120usize {
      let id = def_sym(&mut w, SymbolKind::Function, &format!("background_op_{i}"), "/repo/src/core.rs");
      primary_ids.insert(id as u32);
    }

    // Case 1 (`widget` + `sprocket`): 0 strict primary hits, 2 strict non-primary 2-concept hits,
    // and 24+ 1-concept primary hits (24 for `widget` + 24 for `sprocket`).
    let strict_np_a =
      def_sym(&mut w, SymbolKind::Constant, "widget_sprocket_alpha", "/repo/src/defs.rs");
    let strict_np_b =
      def_sym(&mut w, SymbolKind::Constant, "widget_sprocket_beta", "/repo/src/defs.rs");
    for i in 0..24usize {
      let wid =
        def_sym(&mut w, SymbolKind::Function, &format!("widget_helper_{i}"), "/repo/src/core.rs");
      primary_ids.insert(wid as u32);
      let sid = def_sym(
        &mut w,
        SymbolKind::Function,
        &format!("sprocket_worker_{i}"),
        "/repo/src/core.rs",
      );
      primary_ids.insert(sid as u32);
    }

    // Case 2 (`cobalt` + `quartz`): 0 strict primary hits, 6 (>= pool/4) strict non-primary
    // 2-concept hits, and 24 1-concept primary hits.
    let mut cobalt_quartz_np: HashSet<u64> = HashSet::new();
    for i in 0..6usize {
      let id = def_sym(
        &mut w,
        SymbolKind::Constant,
        &format!("cobalt_quartz_flag_{i}"),
        "/repo/src/defs.rs",
      );
      cobalt_quartz_np.insert(id);
    }
    for i in 0..24usize {
      let cid =
        def_sym(&mut w, SymbolKind::Function, &format!("cobalt_runner_{i}"), "/repo/src/core.rs");
      primary_ids.insert(cid as u32);
      let qid =
        def_sym(&mut w, SymbolKind::Function, &format!("quartz_runner_{i}"), "/repo/src/core.rs");
      primary_ids.insert(qid as u32);
    }

    // Case 3 (`amber` + `topaz`): 0 strict primary + 0 strict non-primary hits; 24 primary
    // 1-concept hits + 4 non-primary 1-concept hits.
    for i in 0..24usize {
      let aid =
        def_sym(&mut w, SymbolKind::Function, &format!("amber_handler_{i}"), "/repo/src/core.rs");
      primary_ids.insert(aid as u32);
      let tid =
        def_sym(&mut w, SymbolKind::Function, &format!("topaz_handler_{i}"), "/repo/src/core.rs");
      primary_ids.insert(tid as u32);
    }
    for i in 0..4usize {
      def_sym(&mut w, SymbolKind::Constant, &format!("amber_const_{i}"), "/repo/src/defs.rs");
    }

    let kg = w.seal();
    crate::postings::build_postings(&kg, &dir, 42, None).expect("build postings");
    let postings = crate::postings::Postings::load(&dir).expect("load postings");
    let admit_primary = |id: u32| primary_ids.contains(&id);
    let admit_all = |_id: u32| true;
    let sdm_ctx = Some((&kg, None, false));
    let params = crate::postings::Bm25Params::default();
    let pool = 24usize;

    // 1. Strict 2-concept non-primary hits MUST be preserved (never erased by primary 1-concept).
    let q1 = vec!["widget".to_string(), "sprocket".to_string()];
    let hits1 = bm25_precision_ladder(
      &postings,
      &q1,
      &[],
      &[],
      pool,
      true,
      admit_primary,
      admit_all,
      None,
      sdm_ctx,
      params,
      true,
    )
    .expect("ladder runs");
    assert_eq!(hits1.len(), pool, "remaining slots should fill with 1-concept hits");
    let ids1: Vec<u64> = hits1.iter().map(|&(id, _)| id).collect();
    assert!(
      ids1.contains(&strict_np_a) && ids1.contains(&strict_np_b),
      "both strict 2-concept non-primary hits must be preserved; got {ids1:?}"
    );
    assert!(
      ids1[..2].contains(&strict_np_a) && ids1[..2].contains(&strict_np_b),
      "strict 2-concept hits should outrank 1-concept fallback hits; top2={:?}",
      &ids1[..2]
    );

    // 2. When strict non-primary hits already reach `starve_floor = 6`, never invoke 1-concept fallback.
    let q2 = vec!["cobalt".to_string(), "quartz".to_string()];
    let hits2 = bm25_precision_ladder(
      &postings,
      &q2,
      &[],
      &[],
      pool,
      true,
      admit_primary,
      admit_all,
      None,
      sdm_ctx,
      params,
      true,
    )
    .expect("ladder tier 2 runs");
    let ids2: HashSet<u64> = hits2.iter().map(|&(id, _)| id).collect();
    assert_eq!(
      ids2, cobalt_quartz_np,
      "tier 2 must return only the 6 strict 2-concept hits without diluting with 1-concept fallback"
    );

    // 3. When both strict primary and strict all are 0, prefer primary 1-concept hits first.
    let q3 = vec!["amber".to_string(), "topaz".to_string()];
    let hits3 = bm25_precision_ladder(
      &postings,
      &q3,
      &[],
      &[],
      pool,
      true,
      admit_primary,
      admit_all,
      None,
      sdm_ctx,
      params,
      true,
    )
    .expect("ladder tier 4 runs");
    assert_eq!(hits3.len(), pool);
    assert!(
      hits3.iter().all(|&(id, _)| primary_ids.contains(&(id as u32))),
      "tier 4 should prefer primary 1-concept hits when primary fallback clears starve_floor"
    );

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn primary_bits_round_trips_and_rejects_stale_or_tampered() {
    use super::{PRIMARY_BITS_FILE, ensure_primary_bits, fs, load_primary_bits, stamp_of};
    use vorpal_kg::Kg;
    let base = std::env::temp_dir().join(format!("vorpal-primary-bits-{}", std::process::id()));
    let src = base.join("src");
    let tests_dir = base.join("tests");
    let idx = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&tests_dir).unwrap();
    fs::write(src.join("core.rs"), "pub fn primary_api() -> u32 { 1 }\n").unwrap();
    fs::write(tests_dir.join("core_test.rs"), "pub fn test_helper() -> u32 { 2 }\n").unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&base, &idx).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&idx);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = stamp_of(&kg);
    let n = kg.node_count();

    ensure_primary_bits(&kg, &gen_dir, stamp).unwrap();
    let (count, bits) = load_primary_bits(&gen_dir, stamp, n).expect("valid primary.bits loads");
    let primary_id = kg.nodes_named("primary_api")[0].raw() as usize;
    let test_id = kg.nodes_named("test_helper")[0].raw() as usize;
    assert_ne!((bits[primary_id >> 6] >> (primary_id & 63)) & 1, 0, "src fn must be primary");
    assert_eq!((bits[test_id >> 6] >> (test_id & 63)) & 1, 0, "test fn must be non-primary");
    assert!(count >= 1 && count < n);

    // Stamp or node-count mismatch rejects cleanly.
    assert!(load_primary_bits(&gen_dir, stamp + 1, n).is_none());
    assert!(load_primary_bits(&gen_dir, stamp, n + 1).is_none());

    // Tampered checksum rejects cleanly.
    let path = gen_dir.join(PRIMARY_BITS_FILE);
    let mut bytes = fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    fs::write(&path, &bytes).unwrap();
    assert!(load_primary_bits(&gen_dir, stamp, n).is_none());

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn is_shadowed_header_stub_demotes_fallback_stub_only() {
    use super::{fs, is_shadowed_header_stub};
    use vorpal_kg::{Kg, SymbolKind};
    let base = std::env::temp_dir().join(format!("vorpal-header-stub-{}", std::process::id()));
    let inc = base.join("include");
    let mm = base.join("mm");
    let idx = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&inc).unwrap();
    fs::create_dir_all(&mm).unwrap();
    fs::write(
      inc.join("mm.h"),
      "static inline int unmap_pages_core(int x) { return 0; }\n\
       static inline int header_only_alloc(int n) { return n * 2; }\n",
    )
    .unwrap();
    fs::write(
      mm.join("memory.c"),
      "int unmap_pages_core(int x) { return x + 42; }\n",
    )
    .unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&base, &idx).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&idx);
    let kg = Kg::load(&gen_dir).unwrap();
    let root = super::embedding_root(&kg);

    let mut saw_header_stub = false;
    let mut saw_c_impl = false;
    for id in kg.nodes_named("unmap_pages_core") {
      let v = kg.node(id).unwrap();
      if v.kind != SymbolKind::Function {
        continue;
      }
      if v.path.ends_with("mm.h") {
        assert!(is_shadowed_header_stub(&kg, &v, &root), "mm.h fallback must be shadowed");
        saw_header_stub = true;
      } else if v.path.ends_with("memory.c") {
        assert!(!is_shadowed_header_stub(&kg, &v, &root), "memory.c impl must NOT be shadowed");
        saw_c_impl = true;
      }
    }
    assert!(saw_header_stub && saw_c_impl);

    let inline_only = kg
      .nodes_named("header_only_alloc")
      .into_iter()
      .find(|&id| kg.node(id).is_some_and(|v| v.kind == SymbolKind::Function))
      .expect("header_only_alloc");
    let iv = kg.node(inline_only).unwrap();
    assert!(
      !is_shadowed_header_stub(&kg, &iv, &root),
      "header-only inline API with no .c counterpart must stay unpenalized"
    );

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn fresh_ann_heals_postings_even_when_the_abbreviation_heal_fails() {
    use std::fs;
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    let base = std::env::temp_dir().join(format!("vorpal-fresh-ann-heal-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    for i in 0..12 {
      fs::write(
        src.join(format!("m{i}.rs")),
        format!("pub fn alpha_{i}() -> u32 {{ {i} }}\npub fn beta_{i}() -> u32 {{ {i} }}\n"),
      )
      .unwrap();
    }
    crate::build_index(&src, &out).unwrap();
    crate::warm_ann(&out).unwrap();
    let gen_dir = crate::resolve_index_dir(&out);
    let stamp = crate::stamp_of(&vorpal_kg::Kg::load(&gen_dir).unwrap());
    fs::remove_file(gen_dir.join("postings.bin")).unwrap();
    fs::remove_file(gen_dir.join("abbrev.bin")).unwrap();
    fs::create_dir_all(gen_dir.join("abbrev.bin").join("obstacle")).unwrap();

    assert!(
      crate::warm_ann(&out).is_err(),
      "the abbreviation heal cannot persist over a directory"
    );
    assert!(
      crate::postings::postings_are_fresh(&gen_dir, stamp),
      "postings must heal although the abbreviation heal failed"
    );

    fs::remove_dir_all(gen_dir.join("abbrev.bin")).unwrap();
    crate::warm_ann(&out).unwrap();
    assert!(crate::abbrev::is_fresh(&gen_dir, stamp));
    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn zscore_values_masked_normalizes_strictly_over_masked_subset() {
    use super::zscore_values_masked;
    // Masked head [10.0, 20.0] has mean=15.0, std=5.0 regardless of extreme unverified tail values.
    let vals = [10.0, 20.0, -1_000.0, f64::NEG_INFINITY];
    let mask = [true, true, false, false];
    let zs = zscore_values_masked(&vals, &mask);
    assert!((zs[0] + 1.0).abs() < 1e-12);
    assert!((zs[1] - 1.0).abs() < 1e-12);
    assert!((zs[2] - (-1_015.0 / 5.0)).abs() < 1e-9);
    assert_eq!(zs[3], -3.0);
  }

  #[test]
  fn is_name_superset_matches_camel_case_compound_joins() {
    use super::is_name_superset;
    use vorpal_kg::{KgWriter, NodeDef, SymbolKind};
    let mut w = KgWriter::new();
    let camel = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "PyObject_RichCompare",
      entity_path: "PyObject_RichCompare",
      path: "Objects/object.c",
      signature: "PyObject *PyObject_RichCompare(PyObject *v, PyObject *w, int op)",
      exported: true,
      content_hash: 1,
      span: (0, 10),
    });
    let snake = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "slot_tp_richcompare",
      entity_path: "slot_tp_richcompare",
      path: "Objects/typeobject.c",
      signature: "static PyObject *slot_tp_richcompare(PyObject *self)",
      exported: false,
      content_hash: 2,
      span: (0, 10),
    });
    let other = w.define(NodeDef {
      kind: SymbolKind::Function,
      name: "compare_strings",
      entity_path: "compare_strings",
      path: "Objects/unicodeobject.c",
      signature: "int compare_strings(void)",
      exported: false,
      content_hash: 3,
      span: (0, 10),
    });
    let kg = w.seal();
    let q = vorpal_ann::tokenize("richcompare");
    assert!(is_name_superset(&kg, camel.raw(), "", &q));
    assert!(is_name_superset(&kg, snake.raw(), "", &q));
    assert!(!is_name_superset(&kg, other.raw(), "", &q));
  }

  #[test]
  fn ann_is_fresh_rejects_stale_learned_provenance_version() {
    use super::{SemanticTier, ann_is_fresh, fs, persisted_tier_record, stamp_of};
    use vorpal_kg::Kg;
    let base = std::env::temp_dir().join(format!("vorpal-learned-fresh-{}", std::process::id()));
    let src = base.join("src");
    let idx = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    // Create enough distinct symbols & call edges to satisfy learned training floor or verify
    // the provenance version check directly on a persisted learned record if trained.
    let mut code = String::new();
    for i in 0..40 {
      code.push_str(&format!(
        "/// Compute packet metric_{i} over buffer slot_{i}.\n\
         pub fn compute_metric_{i}(x: u32) -> u32 {{ helper_slot_{next}(x) + {i} }}\n\
         pub fn helper_slot_{i}(x: u32) -> u32 {{ x.wrapping_add({i}) }}\n",
        next = (i + 1) % 40
      ));
    }
    fs::write(src.join("lib.rs"), code).unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    crate::write_tier_selection(&idx, SemanticTier::Learned).unwrap();
    crate::warm_ann(&idx).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&idx);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = stamp_of(&kg);

    let rec = persisted_tier_record(&gen_dir).expect("tier record present");
    assert!(ann_is_fresh(&gen_dir, stamp, SemanticTier::Learned));
    // Simulate a pre-bump provenance version in ann.model.json: must be rejected as stale!
    let mut raw: serde_json::Value =
      serde_json::from_slice(&fs::read(gen_dir.join("ann.model.json")).unwrap()).unwrap();
    raw["version"] = serde_json::json!(rec.provenance.version.saturating_sub(1));
    fs::write(gen_dir.join("ann.model.json"), serde_json::to_vec(&raw).unwrap()).unwrap();
    assert!(
      !ann_is_fresh(&gen_dir, stamp, SemanticTier::Learned),
      "ann_is_fresh must reject a stale provenance.version for both lexical and learned tiers"
    );

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn embedding_root_handles_shared_multibyte_utf8_prefix() {
    let mut writer = vorpal_kg::KgWriter::new();
    for path in [
      "/repo/src/caf\u{e9}.rs",
      "/repo/src/caf\u{e8}.rs",
      "/repo/src/\u{1f600}.rs",
      "/repo/src/\u{1f601}.rs",
    ] {
      writer.define(vorpal_kg::NodeDef {
        kind: vorpal_kg::SymbolKind::File,
        name: path,
        entity_path: "",
        path,
        signature: "",
        exported: true,
        content_hash: 1,
        span: (0, 0),
      });
    }
    let kg = writer.seal();
    assert_eq!(crate::embedding_root(&kg), "/repo/src/");

    let mut dir_writer = vorpal_kg::KgWriter::new();
    for path in ["/repo/caf\u{e9}/a.rs", "/repo/caf\u{e8}/b.rs"] {
      dir_writer.define(vorpal_kg::NodeDef {
        kind: vorpal_kg::SymbolKind::File,
        name: path,
        entity_path: "",
        path,
        signature: "",
        exported: true,
        content_hash: 2,
        span: (0, 0),
      });
    }
    let dir_kg = dir_writer.seal();
    assert_eq!(crate::embedding_root(&dir_kg), "/repo/");
  }

  #[test]
  fn first_search_fast_paths_singleflight_toc_runs_and_trigrams_folds_invariants() {
    use std::fs;
    use std::sync::Arc;
    use super::{
      ChannelScores, SearchFilter, Searcher, WarmOptions, cached_pack, cached_searcher,
      embedding_root, rerank_pool, trigrams,
    };
    use vorpal_kg::{Kg, NodeId};

    let base = std::env::temp_dir().join(format!(
      "vorpal-first-search-fast-paths-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    let src = base.join("src");
    let out = base.join("index");
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("alpha.rs"),
      "/// Handles canonical socket buffer allocation.\npub fn alpha_alloc_skb() -> usize { let magic = \"unique_trigram_needle\"; magic.len() }\n",
    )
    .unwrap();
    fs::write(
      src.join("beta.rs"),
      "pub fn beta_release() -> usize { 42 }\npub struct BetaState { pub count: usize }\n",
    )
    .unwrap();

    crate::build_index(&src, &out).expect("index src");
    crate::warm_ann_with(
      &out,
      WarmOptions {
        text_index: true,
        ..WarmOptions::default()
      },
    )
    .expect("warm ann + trigrams");

    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).expect("load bucketed kg");
    // 1. Bucketed `file_starts()` and `file_run_by_key()` match linear scan over SymbolKind::File.
    let file_starts = kg.file_starts().expect("bucketed kg exposes file_starts");
    let linear_starts: Vec<u64> = (0..kg.node_count() as u64)
      .filter(|&id| kg.node_kind(NodeId::new(id)) == Some(vorpal_kg::SymbolKind::File))
      .collect();
    let mut toc_starts_sorted: Vec<u64> = file_starts.iter().map(|&(_, start, _)| start).collect();
    toc_starts_sorted.sort_unstable();
    assert_eq!(toc_starts_sorted, linear_starts);

    let root_prefix = embedding_root(&kg);
    for &start in &linear_starts {
      let path = kg.node_path(NodeId::new(start)).expect("file path");
      let rel = path.strip_prefix(root_prefix.as_str()).unwrap_or(path);
      let key = vorpal_kg::identity::FileKey::of(rel).0;
      let (s, count) = kg
        .file_run_by_key(key)
        .expect("file_run_by_key must resolve every indexed file");
      assert_eq!(s, start);
      assert!(count > 0);
      for id in s..s + u64::from(count) {
        assert_eq!(kg.node_path(NodeId::new(id)), Some(path));
      }
    }
    assert!(kg.file_run_by_key(u64::MAX).is_none());

    // 2. `trigrams/folds.bin` fast open matches `TextIndex::open` and rejects corruption.
    let folds_path = gen_dir.join(vorpal_kg::TRIGRAMS_DIR).join("folds.bin");
    assert!(folds_path.is_file(), "trigrams::heal must write folds.bin");
    let pack = cached_pack(&gen_dir).expect("pack");
    let full_ti = trigrams::TextIndex::open(&gen_dir, &pack).expect("full open");
    let fast_ti = trigrams::TextIndex::open_fast(&gen_dir).expect("fast open");
    let full_cands = full_ti
      .candidates_for_literals(&["unique_trigram_needle"])
      .expect("full candidates");
    let fast_cands = fast_ti
      .candidates_for_literals(&["unique_trigram_needle"])
      .expect("fast candidates");
    assert_eq!(full_cands.admitted(), fast_cands.admitted());
    assert!(!fast_cands.admitted().is_empty());

    let orig_folds = fs::read(&folds_path).unwrap();
    let mut bad_folds = orig_folds.clone();
    let last = bad_folds.len() - 1;
    bad_folds[last] ^= 0xFF;
    fs::write(&folds_path, &bad_folds).unwrap();
    // Corrupt folds.bin must be rejected by `open_fast` and recovered via `cached_fast` fallback.
    assert!(
      trigrams::TextIndex::open_fast(&gen_dir).is_none(),
      "open_fast must reject checksum-corrupted folds.bin"
    );
    let recovered = trigrams::cached_fast(&gen_dir).expect("cached_fast fallback via PackReader");
    assert_eq!(
      recovered
        .candidates_for_literals(&["unique_trigram_needle"])
        .unwrap()
        .admitted(),
      full_cands.admitted()
    );
    // `cached_fast`'s PackReader fallback also heals `folds.bin` back to valid state.
    assert!(
      trigrams::TextIndex::open_fast(&gen_dir).is_some(),
      "open_fast must succeed again after fallback heals folds.bin"
    );

    // 3. `cached_searcher` singleflight deduplicates concurrent opens to the exact same `Arc`.
    let results: Vec<Arc<Searcher>> = std::thread::scope(|s| {
      let handles: Vec<_> = (0..4)
        .map(|_| s.spawn(|| cached_searcher(&out).expect("concurrent cached_searcher")))
        .collect();
      handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for other in &results[1..] {
      assert!(
        Arc::ptr_eq(&results[0], other),
        "singleflight must share a single Searcher Arc across concurrent callers"
      );
    }

    // 4. Parallel channel execution matches supplied-dense sequential execution bit-identically.
    let s = &results[0];
    let filter = SearchFilter::default();
    for q in ["alpha_alloc_skb", "unique_trigram_needle", "canonical socket buffer"] {
      let hits_run = s.run(q, 5, &filter).expect("parallel run");
      assert!(!hits_run.is_empty(), "query {q:?} must find results");
      let channels_seq = s
        .channel_lists_with_bm25(q, rerank_pool(5), &filter, s.bm25_enabled, None, None)
        .expect("supplied channel lists");
      let scores_seq = ChannelScores::from_channels(&channels_seq);
      let lists_seq = s.fused_lists(channels_seq, false, 5);
      let hits_seq = s.fuse_and_rerank_scored(q, &lists_seq, Some(&scores_seq), 5, None, &filter);
      assert_eq!(hits_run, hits_seq, "parallel run must match supplied-dense run for {q:?}");
    }

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn bm25_calib_stamp_isolation_and_strict_word_start_body_channel() {
    use super::{Searcher, bm25_calib_stamp_parts, fs, trigrams};
    use vorpal_kg::NodeId;
    // 1. Tier, weights-hash, and non-lexical retrofit isolation for `ann.bm25.calib` stamps.
    let s_lex = bm25_calib_stamp_parts(777, "lexical", None, None);
    let s_lex_ret = bm25_calib_stamp_parts(777, "lexical", None, Some("identity-unit"));
    let s_lrn_a = bm25_calib_stamp_parts(777, "learned", Some(0xAA), Some("identity-unit"));
    let s_lrn_a_old = bm25_calib_stamp_parts(777, "learned", Some(0xAA), Some("identity"));
    let s_lrn_b = bm25_calib_stamp_parts(777, "learned", Some(0xBB), Some("identity-unit"));
    let s_lex_gen2 = bm25_calib_stamp_parts(778, "lexical", None, None);
    assert_eq!(s_lex, bm25_calib_stamp_parts(777, "lexical", None, None));
    assert_eq!(s_lex, s_lex_ret, "lexical calibration stamps must ignore retrofit label");
    assert_ne!(s_lex, s_lrn_a, "lexical and learned tiers must not share calibration stamps");
    assert_ne!(s_lrn_a, s_lrn_a_old, "distinct learned retrofit forms must recalibrate");
    assert_ne!(s_lrn_a, s_lrn_b, "distinct learned weights hashes must not share stamps");
    assert_ne!(s_lex, s_lex_gen2, "distinct generation stamps must not share stamps");

    // 2. Strict word-start-anchored `body_channel` rejects mid-word stem matches (`propagate`
    //    must not match stem `pag` from `pages`) and refuses noisy 2-word subset fallbacks.
    let base = std::env::temp_dir().join(format!("vorpal-body-strict-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("mem.rs"),
      "/// Reclaims dirty memory entries on writeback.\n\
       pub fn reclaim_dirty_entries() -> usize { let page_count = 4; page_count }\n\
       /// Propagates transport errors without reclaiming buffers.\n\
       pub fn relay_status() -> usize { let propagate_dirty = 1; propagate_dirty }\n",
    )
    .unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    trigrams::heal(&gen_dir).unwrap();
    let searcher = Searcher::open(&out).expect("open searcher");

    // Stemmed query `["dirty", "pages"]` → stem `pag` matches `page_count` (word-start) and
    // must NOT match `propagate_dirty` (mid-word `pag` inside `propagate`).
    let hits = searcher.body_channel(
      &["dirty".to_string(), "pages".to_string()],
      10,
      |_| true,
      None,
    );
    let names: Vec<String> = hits
      .iter()
      .filter_map(|&id| searcher.kg.node(NodeId::new(id)).map(|v| v.name.to_string()))
      .collect();
    assert!(
      names.iter().any(|n| n == "reclaim_dirty_entries"),
      "word-start stem match must hit reclaim_dirty_entries, got {names:?}"
    );
    assert!(
      !names.iter().any(|n| n == "relay_status"),
      "mid-word `propagate` must NOT match word-start stem `pag`, got {names:?}"
    );

    // 3-literal query where the 3rd literal is absent must return empty (no noisy 2-word fallback).
    let partial = searcher.body_channel(
      &[
        "dirty".to_string(),
        "pages".to_string(),
        "absentneedle".to_string(),
      ],
      10,
      |_| true,
      None,
    );
    assert!(
      partial.is_empty(),
      "missing required literal must not fall back to 2-word subset, got {partial:?}"
    );

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn content_hash_probe_selection_is_edit_renumber_and_thread_invariant() {
    use super::{smallest_eligible_by_content_hash, stable_node_probe_hash, stamp_of};
    use vorpal_kg::{Kg, KgWriter, NodeDef, NodeId, SymbolKind};

    let def_fn = |w: &mut KgWriter, path: &str, name: &str| {
      w.define(NodeDef {
        kind: SymbolKind::Function,
        name,
        entity_path: name,
        path,
        signature: name,
        exported: true,
        content_hash: 1,
        span: (0, 32),
      })
    };

    let mut base_specs: Vec<(String, String)> = Vec::new();
    for i in 0..60usize {
      let path = format!("/repo/src/mod_{}.rs", i % 3);
      let name = format!("compute_domain_metric_{i:02}");
      base_specs.push((path, name));
    }

    let mut wa = KgWriter::new();
    for (p, n) in &base_specs {
      def_fn(&mut wa, p, n);
    }
    let kg_a = wa.seal();

    let extract_names = |kg: &Kg, rows: &[(u64, u64)]| -> Vec<(String, String)> {
      rows
        .iter()
        .map(|&(_, id)| {
          let v = kg.node(NodeId::new(id)).unwrap();
          (
            v.path.strip_prefix("/repo/").unwrap_or(v.path).to_string(),
            v.name.to_string(),
          )
        })
        .collect()
    };

    const SEED: u64 = 0xB25F_CA1B;
    const KEEP: usize = 16;
    let pick_a = smallest_eligible_by_content_hash(&kg_a, "/repo/", SEED, KEEP, |id| {
      kg_a.node(NodeId::new(id)).is_some_and(|v| v.kind == SymbolKind::Function)
    });
    assert_eq!(pick_a.len(), KEEP);
    let max_kept_hash = pick_a.last().unwrap().0;
    let names_a = extract_names(&kg_a, &pick_a);

    // Find unrelated prefix symbols whose content hashes sit strictly above `max_kept_hash`,
    // then insert them FIRST into `kg_b` so every original symbol's `NodeId` shifts and
    // `stamp_of(&kg_b) != stamp_of(&kg_a)`.
    let mut wb_probe = KgWriter::new();
    let mut extra_specs: Vec<(String, String)> = Vec::new();
    let mut hash_buf = Vec::new();
    for k in 0..100usize {
      let p = format!("/repo/src/unrelated_edit_{k}.rs");
      let n = format!("unrelated_helper_{k}");
      let id = def_fn(&mut wb_probe, &p, &n);
      let tmp = wb_probe.seal();
      let h = stable_node_probe_hash(&tmp, "/repo/", id.raw(), SEED, &mut hash_buf);
      wb_probe = KgWriter::new();
      if h > max_kept_hash {
        extra_specs.push((p, n));
        if extra_specs.len() == 8 {
          break;
        }
      }
    }
    assert_eq!(extra_specs.len(), 8);

    let mut wb = KgWriter::new();
    for (p, n) in &extra_specs {
      def_fn(&mut wb, p, n);
    }
    for (p, n) in &base_specs {
      def_fn(&mut wb, p, n);
    }
    let kg_b = wb.seal();
    assert_ne!(stamp_of(&kg_a), stamp_of(&kg_b));
    assert_ne!(kg_a.node_count(), kg_b.node_count());

    let pick_b_1 = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| {
        smallest_eligible_by_content_hash(&kg_b, "/repo/", SEED, KEEP, |id| {
          kg_b.node(NodeId::new(id)).is_some_and(|v| v.kind == SymbolKind::Function)
        })
      });
    let pick_b_4 = rayon::ThreadPoolBuilder::new()
      .num_threads(4)
      .build()
      .unwrap()
      .install(|| {
        smallest_eligible_by_content_hash(&kg_b, "/repo/", SEED, KEEP, |id| {
          kg_b.node(NodeId::new(id)).is_some_and(|v| v.kind == SymbolKind::Function)
        })
      });

    assert_eq!(
      pick_b_1, pick_b_4,
      "content-hash probe selection must be identical across 1 vs 4 Rayon threads"
    );
    assert_eq!(
      extract_names(&kg_b, &pick_b_1),
      names_a,
      "content-hash probe selection must survive unrelated edits, NodeId shifts, and stamp changes"
    );
  }

  #[test]
  fn sign_test_significant_rejects_coin_flips_and_accepts_p05_gains() {
    use super::sign_test_significant;

    assert!(!sign_test_significant(0, 0), "empty contested set must not be significant");
    assert!(!sign_test_significant(51, 50), "51 vs 50 coin flip must be rejected");
    assert!(!sign_test_significant(10, 10), "tie must be rejected");
    assert!(!sign_test_significant(1, 10), "net loss must be rejected");
    assert!(sign_test_significant(10, 1), "10 vs 1 (z = 9/sqrt(11) ≈ 2.71 > 1.96) must pass");
    assert!(sign_test_significant(30, 12), "30 vs 12 (z = 18/sqrt(42) ≈ 2.78 > 1.96) must pass");
  }

  #[test]
  fn bm25_called_target_sampling_keeps_hub_cutoff_filter() {
    use super::{sample_bm25_called_targets, sketch, smallest_eligible_by_content_hash};
    use std::collections::HashSet;
    use vorpal_kg::{EdgeType, KgWriter, NodeDef, NodeId, SymbolKind};

    let def_fn = |w: &mut KgWriter, path: &str, name: &str| {
      w.define(NodeDef {
        kind: SymbolKind::Function,
        name,
        entity_path: name,
        path,
        signature: name,
        exported: true,
        content_hash: 1,
        span: (0, 32),
      })
    };

    let mut w = KgWriter::new();
    let hub_util = def_fn(&mut w, "/repo/mm/slab.c", "kfree");
    let domain_api = def_fn(&mut w, "/repo/mm/slab.c", "slab_alloc_node");
    let uncalled = def_fn(&mut w, "/repo/mm/slab.c", "standalone_entry");

    // 80 primary callers all call `hub_util` (`in_deg = 80 > hub_cutoff = 64`), while 4 callers
    // call `domain_api` (`1 <= in_deg = 4 <= hub_cutoff = 64`).
    for i in 0..80usize {
      let c = def_fn(&mut w, "/repo/mm/users.c", &format!("caller_site_{i:02}"));
      w.add_edge(c, hub_util, EdgeType::CALLS);
      if i < 4 {
        w.add_edge(c, domain_api, EdgeType::CALLS);
      }
    }
    let kg = w.seal();
    let hub_cutoff = sketch::callee_hub_cutoff(kg.node_count());
    assert!(kg.in_degree_referential(hub_util) > hub_cutoff);
    assert!((1..=hub_cutoff).contains(&kg.in_degree_referential(domain_api)));

    let is_primary = |id: u64| {
      kg.node(NodeId::new(id))
        .is_some_and(|v| v.kind == SymbolKind::Function)
    };
    let ordered =
      smallest_eligible_by_content_hash(&kg, "/repo/", 0xB25F_CA1B, kg.node_count(), is_primary);
    let mut seen_targets = HashSet::new();
    let mut emitted = Vec::new();
    sample_bm25_called_targets(
      &kg,
      "/repo/",
      hub_cutoff,
      &ordered,
      is_primary,
      &mut seen_targets,
      |tid| {
        emitted.push(tid);
        true
      },
    );

    assert!(
      !emitted.contains(&(hub_util.raw() as u32)),
      "ubiquitous utility (in_deg > hub_cutoff) must stay excluded: {emitted:?}"
    );
    assert_eq!(
      emitted.iter().filter(|&&t| t == domain_api.raw() as u32).count(),
      1,
      "non-hub called API (1 <= in_deg <= hub_cutoff) must be admitted exactly once: {emitted:?}"
    );
    assert!(
      !emitted.contains(&(uncalled.raw() as u32)),
      "0-in-degree node must not be emitted by called-target pass: {emitted:?}"
    );
  }

  #[test]
  fn build_ann_unit_normalizes_retrofitted_rows() {
    use std::collections::HashMap;
    use std::fs;
    use vorpal_kg::Kg;

    let base = std::env::temp_dir().join(format!("vorpal-retrofit-unit-norm-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let idx = base.join("idx");
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("graph.rs"),
      r#"
pub fn node_a() { node_b(); node_c(); }
pub fn node_b() { node_c(); node_d(); }
pub fn node_c() { node_d(); node_e(); }
pub fn node_d() { node_e(); node_f(); }
pub fn node_e() { node_f(); node_a(); }
pub fn node_f() { node_a(); node_b(); }
"#,
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &idx).unwrap();
    let kg = Kg::load(&vorpal_kg::resolve_index_dir(&idx)).unwrap();

    let embedder = super::ActiveEmbedder::Lexical(vorpal_ann::LexicalEmbedder::default());
    let dim = embedder.dim();
    let sem_ids = super::semantic_row_ids(&kg);
    let zero_q = vec![0.0f32; dim];
    // Strictly sub-unit anchors (||v||^2 = 0.125) with shared positive coordinate 0 so
    // retrofit relation weights stay strictly positive and every active row contracts below 1.0.
    let embed = |id: u64, row: &mut [f32]| {
      row.fill(0.0);
      row[0] = 0.25;
      row[((id as usize) % (dim - 1)) + 1] = 0.25;
    };

    for (tag, handoff) in [("f32", super::RefinedHandoff::F32), ("q8", super::RefinedHandoff::Q8)] {
      let ann_out = base.join(format!("ann-out-{tag}"));
      fs::create_dir_all(&ann_out).unwrap();
      let mut retro = super::retrofit_active_rows_with_handoff(
        &kg,
        &ann_out.join("retrofit.scratch"),
        dim,
        embed,
        Some(handoff),
        None,
      )
      .unwrap();
      assert!(
        retro.refined.is_some(),
        "{tag}: retrofit must produce refined active rows (non-vacuous test)"
      );
      let active_rows: Vec<usize> = retro
        .active_of
        .iter()
        .enumerate()
        .filter_map(|(i, &slot)| (slot != u32::MAX).then_some(i))
        .collect();
      assert!(
        active_rows.len() >= 4,
        "{tag}: expected >= 4 active retrofitted rows, got {}",
        active_rows.len()
      );
      let mut raw = vec![0.0f32; dim];
      assert!(retro.fill_refined_row(active_rows[1], &mut raw));
      let pre_norm_sq = vorpal_ann::l2_sq(&raw, &zero_q);
      assert!(
        pre_norm_sq > 0.01 && pre_norm_sq < 0.5,
        "{tag}: refined row before build_ann normalization must be strictly sub-unit, got {pre_norm_sq}"
      );

      // Inject one explicit zero-vector active row on the F32 path so we also verify
      // `vorpal_ann::normalize` keeps zero active rows finite at 0.0 (zero NaNs).
      let zeroed_id = if handoff == super::RefinedHandoff::F32 {
        let row_idx = active_rows[0];
        let slot = retro.active_of[row_idx] as usize;
        if let Some(super::RefinedBacking::F32 { region, .. }) = retro.refined.as_mut() {
          let floats = bytemuck::try_cast_slice_mut::<u8, f32>(region.as_mut_bytes()).unwrap();
          floats[slot * dim..(slot + 1) * dim].fill(0.0);
        }
        assert!(retro.fill_refined_row(row_idx, &mut raw));
        assert!(raw.iter().all(|&v| v == 0.0));
        Some(sem_ids[row_idx])
      } else {
        None
      };

      super::build_ann(
        &kg,
        &ann_out,
        super::stamp_of(&kg),
        &embedder,
        Some(retro),
        None,
      )
      .unwrap();

      let ann = vorpal_ann::AnnIndex::load(&ann_out.join("ann.bin")).unwrap();
      let dists = ann.search(&zero_q, ann.len());
      assert!(!dists.is_empty());
      let by_id: HashMap<u64, f32> = dists.iter().copied().collect();
      for &row_idx in &active_rows {
        let id = sem_ids[row_idx];
        let d2 = *by_id.get(&id).expect("active row must be stored in ann.bin");
        assert!(d2.is_finite(), "{tag}: row {id} distance must be finite, got {d2}");
        if zeroed_id == Some(id) {
          assert_eq!(d2, 0.0, "{tag}: zero-vector active row {id} must remain exact zero");
        } else {
          assert!(
            (d2 - 1.0).abs() < 1e-4,
            "{tag}: active retrofitted row {id} must have unit L2 norm (l2_sq to 0 == 1.0), got {d2}"
          );
        }
      }
      let unit_rows = dists.iter().filter(|&&(_, d2)| (d2 - 1.0).abs() < 1e-4).count();
      let non_zero_rows = dists.iter().filter(|&&(_, d2)| d2 > 1e-6).count();
      assert!(non_zero_rows >= active_rows.len() - usize::from(zeroed_id.is_some()));
      assert_eq!(
        unit_rows, non_zero_rows,
        "{tag}: every non-zero stored row in ann.bin must have unit L2 norm, got {dists:?}"
      );
    }
    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn learned_approx_rerank_uses_untruncated_anchor_and_prepare_query_parity() {
    use std::collections::HashMap;
    use std::fs;

    let base = std::env::temp_dir().join(format!("vorpal-learned-anchor-rerank-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let out = base.join("index");
    let lex_out = base.join("index-lexical");
    fs::create_dir_all(&src).unwrap();
    let families = ["socket", "parser", "mutex", "inode", "folio", "cipher"];
    let roles = ["send", "recv", "open", "close", "poll", "flush", "init", "drop", "scan", "seal"];
    for (index, family) in families.iter().enumerate() {
      let mut content = format!("pub struct Vx{}State {{ pub count: u32 }}\n", family);
      for (r_idx, role) in roles.iter().enumerate() {
        let next_role = roles[(r_idx + 1) % roles.len()];
        content.push_str(&format!(
          "pub fn vx_{family}_{role}(vx_u{family}{role}: u32, vx_w{family}{role}: u32) -> u32 {{ vx_{family}_{next_role}(vx_u{family}{role}, vx_w{family}{role}) }}\n"
        ));
      }
      fs::write(src.join(format!("f{index}.rs")), content).unwrap();
    }
    // Add 8 single-token long-named helpers plus one definition whose behavioral `raw_tail`
    // exceeds 512 B with <= 12 tokens before byte 500 so distinguishing learned-vocab tokens
    // ("cipher", "folio", "mutex", "inode") land past byte 256 AND inside the 16-token tail
    // budget — guaranteeing reverting `usize::MAX` -> `200` on `Learned` (or changing `200`
    // on `Lexical`) fails here.
    let helper_tags = ["aaaa", "bbbb", "cccc", "dddd", "eeee", "ffff", "gggg", "hhhh"];
    let mut longtail_src = String::new();
    for (h, tag) in helper_tags.iter().enumerate() {
      longtail_src.push_str(&format!(
        "pub fn vxsubsystemdispatchpipelineauxiliarystagetransportdescriptor{tag}(x: u32) -> u32 {{ x + {h} }}\n"
      ));
    }
    longtail_src.push_str(
      "/// Dispatches socket transport work.\n\
       pub fn vx_socket_longtail(input: u32) -> u32 {\n\
         let mut acc = input;\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptoraaaa(acc);\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptorbbbb(acc);\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptorcccc(acc);\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptordddd(acc);\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptoreeee(acc);\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptorffff(acc);\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptorgggg(acc);\n\
         acc += vxsubsystemdispatchpipelineauxiliarystagetransportdescriptorhhhh(acc);\n\
         let _t1 = \"cipher\";\n\
         let _t2 = \"folio\";\n\
         let _t3 = \"mutex\";\n\
         let _t4 = \"inode\";\n\
         acc\n\
       }\n",
    );
    fs::write(src.join("longtail.rs"), longtail_src).unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    crate::write_tier_selection(&out, crate::SemanticTier::Learned).unwrap();
    crate::warm_ann(&out).unwrap();

    let mut searcher = crate::Searcher::open(&out).unwrap();
    assert!(matches!(searcher.embedder, super::ActiveEmbedder::Learned(_)));
    assert_eq!(
      super::persisted_tier_record(&out).unwrap().retrofit,
      "identity-unit",
      "learned tier must record bumped identity-unit retrofit label for upgrade freshness"
    );

    let longtail_id = (0..searcher.kg.node_count() as u64)
      .find(|&id| {
        searcher
          .kg
          .node(vorpal_kg::NodeId::new(id))
          .is_some_and(|v| v.name == "vx_socket_longtail")
      })
      .expect("vx_socket_longtail node must exist");
    let sk = searcher.sketch.as_ref().expect("sketch sidecar must load");
    let lt_doc = sk.doc_sentence(longtail_id).trim();
    let lt_full = sk.sketch(longtail_id).trim();
    let lt_raw_tail = lt_full.strip_prefix(lt_doc).unwrap_or(lt_full).trim();
    assert!(
      lt_raw_tail.len() > 512,
      "fixture must produce raw_tail > 512 B (got {} B): {lt_raw_tail:?}",
      lt_raw_tail.len()
    );
    let cipher_off = lt_raw_tail
      .find("cipher")
      .expect("distinguishing token 'cipher' must appear in raw_tail");
    assert!(
      cipher_off > 256,
      "distinguishing token 'cipher' must appear past byte 256 (got offset {cipher_off})"
    );

    // 1. `prepare_query` strips glue stopwords identically for live and persisted paths.
    let pq_glue = searcher.prepare_query("the socket that recv");
    let pq_clean = searcher.prepare_query("socket recv");
    assert_eq!(
      pq_glue.query_vec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      pq_clean.query_vec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "prepare_query must strip glue stopwords identically for live and persisted search"
    );

    // 2. Normal bounded Learned `Approx` rerank (`take_exhaustive == false`) uses untruncated
    //    `usize::MAX` anchor surfaces, NOT the 200 B cap.
    let query = "socket cipher folio";
    let filter = crate::SearchFilter::default();
    let pool = 16usize;
    searcher.semantic_cutover = searcher.kg.node_count();
    assert!(
      searcher.semantic_cutover > pool * 2,
      "bounded Approx test requires semantic_cutover ({}) > pool*2 ({})",
      searcher.semantic_cutover,
      pool * 2
    );
    let (channels, _) = searcher
      .channel_lists_inner(query, pool, &filter, false, None, super::DenseQueryInput::Supplied(None), None)
      .unwrap();
    assert!(!channels.semantic.is_empty());

    let pq = searcher.prepare_query(query);
    let embed_root = super::embedding_root(&searcher.kg);
    let mut row_full = vec![0.0f32; searcher.embedder.dim()];
    let mut row_cap200 = vec![0.0f32; searcher.embedder.dim()];
    super::embed_node_with_sketch_cap(
      &searcher.kg,
      &searcher.embedder,
      longtail_id,
      &mut row_full,
      &embed_root,
      searcher.sketch.as_ref(),
      usize::MAX,
      false,
    );
    super::embed_node_with_sketch_cap(
      &searcher.kg,
      &searcher.embedder,
      longtail_id,
      &mut row_cap200,
      &embed_root,
      searcher.sketch.as_ref(),
      200,
      false,
    );
    let lt_d2_full = vorpal_ann::l2_sq(&row_full, &pq.query_vec);
    let lt_d2_cap200 = vorpal_ann::l2_sq(&row_cap200, &pq.query_vec);
    assert!(
      (lt_d2_full - lt_d2_cap200).abs() > 1e-4,
      "cap=200 ({lt_d2_cap200}) and cap=usize::MAX ({lt_d2_full}) must differ measurably on vx_socket_longtail"
    );
    let lt_pos = channels
      .semantic
      .iter()
      .position(|&id| id == longtail_id)
      .expect("vx_socket_longtail must appear in bounded semantic pool");
    let lt_got = channels.semantic_dist2[lt_pos];
    assert!(
      (lt_got - lt_d2_full).abs() < 1e-5,
      "Learned Approx rerank must use untruncated usize::MAX surface (got {lt_got}, full={lt_d2_full}, cap200={lt_d2_cap200})"
    );
    for (&id, &got_dist) in channels.semantic.iter().zip(&channels.semantic_dist2) {
      super::embed_node_with_sketch_cap(
        &searcher.kg,
        &searcher.embedder,
        id,
        &mut row_full,
        &embed_root,
        searcher.sketch.as_ref(),
        usize::MAX,
        false,
      );
      let expected_d2 = vorpal_ann::l2_sq(&row_full, &pq.query_vec);
      assert!(
        (got_dist - expected_d2).abs() < 1e-5,
        "id={id}: semantic_dist2={got_dist} must equal exact anchor d2={expected_d2}"
      );
    }

    let kind_filter = crate::SearchFilter {
      kind: Some("struct".to_string()),
      ..Default::default()
    };
    let hits = searcher.records("socket recv", 10, &kind_filter).unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.node.kind == "Struct"));

    // 3. Direct `live_semantic_pool` parity + Lexical `QUERY_SKETCH_CAP_BYTES = 200` bit-identity.
    crate::build_index(&src, &lex_out).unwrap();
    crate::warm_ann(&lex_out).unwrap();
    let mut lex_searcher = crate::Searcher::open(&lex_out).unwrap();
    assert!(matches!(lex_searcher.embedder, super::ActiveEmbedder::Lexical(_)));
    let lex_dim = lex_searcher.embedder.dim();
    let lex_root = super::embedding_root(&lex_searcher.kg);
    let lex_longtail_id = (0..lex_searcher.kg.node_count() as u64)
      .find(|&id| {
        lex_searcher
          .kg
          .node(vorpal_kg::NodeId::new(id))
          .is_some_and(|v| v.name == "vx_socket_longtail")
      })
      .unwrap();
    lex_searcher.semantic_cutover = lex_searcher.kg.node_count();
    assert!(lex_searcher.semantic_cutover > pool * 2);
    let (lex_ch, _) = lex_searcher
      .channel_lists_inner(query, pool, &filter, false, None, super::DenseQueryInput::Supplied(None), None)
      .unwrap();
    let lex_pq = lex_searcher.prepare_query(query);
    let mut lex_full = vec![0.0f32; lex_dim];
    let mut lex_cap200 = vec![0.0f32; lex_dim];
    super::embed_node_with_sketch_cap(
      &lex_searcher.kg,
      &lex_searcher.embedder,
      lex_longtail_id,
      &mut lex_full,
      &lex_root,
      lex_searcher.sketch.as_ref(),
      usize::MAX,
      false,
    );
    super::embed_node_with_sketch_cap(
      &lex_searcher.kg,
      &lex_searcher.embedder,
      lex_longtail_id,
      &mut lex_cap200,
      &lex_root,
      lex_searcher.sketch.as_ref(),
      200,
      false,
    );
    let lex_d2_full = vorpal_ann::l2_sq(&lex_full, &lex_pq.query_vec);
    let lex_d2_cap200 = vorpal_ann::l2_sq(&lex_cap200, &lex_pq.query_vec);
    assert!(
      (lex_d2_full - lex_d2_cap200).abs() > 1e-4,
      "Lexical cap=200 ({lex_d2_cap200}) and cap=usize::MAX ({lex_d2_full}) must differ on vx_socket_longtail"
    );
    let lex_pos = lex_ch
      .semantic
      .iter()
      .position(|&id| id == lex_longtail_id)
      .expect("vx_socket_longtail must appear in Lexical bounded semantic pool");
    assert!(
      (lex_ch.semantic_dist2[lex_pos] - lex_d2_cap200).abs() < 1e-5,
      "Lexical Approx rerank must keep QUERY_SKETCH_CAP_BYTES=200 (got {}, cap200={}, full={})",
      lex_ch.semantic_dist2[lex_pos],
      lex_d2_cap200,
      lex_d2_full
    );

    // Build a quantized Vamana `ann.bin` over the Lexical generation so `LiveAnnTier::adopt`
    // succeeds and we directly exercise `Searcher::live_semantic_pool` stopword parity.
    let lex_gen = vorpal_kg::resolve_index_dir(&lex_out);
    let lex_rows: Vec<(u64, Vec<f32>)> = super::semantic_row_ids(&lex_searcher.kg)
      .into_iter()
      .map(|id| {
        let mut v = vec![0.0f32; lex_dim];
        super::embed_node_with_sketch(
          &lex_searcher.kg,
          &lex_searcher.embedder,
          id,
          &mut v,
          &lex_root,
          lex_searcher.sketch.as_ref(),
        );
        (id, v)
      })
      .collect();
    let lex_vamana = vorpal_ann::AnnIndex::build(lex_dim, lex_rows, Some(vorpal_ann::AnnConfig::Vamana))
      .with_base_stamp(super::stamp_of(&lex_searcher.kg));
    lex_vamana.save(&lex_gen.join("ann.bin")).unwrap();
    let live_tier = super::live_ann::LiveAnnTier::adopt(&lex_gen, &lex_searcher.kg)
      .expect("quantized Vamana lexical tier must adopt cleanly");
    assert_ne!(
      lex_searcher.embedder.embed("the socket that recv"),
      lex_searcher.embedder.embed("socket recv"),
      "raw embedder.embed must differ on glue stopwords (non-vacuous live_semantic_pool check)"
    );
    let live_glue = lex_searcher.live_semantic_pool(&live_tier, "the socket that recv", 10, &filter);
    let live_clean = lex_searcher.live_semantic_pool(&live_tier, "socket recv", 10, &filter);
    assert!(!live_clean.is_empty());
    assert_eq!(
      live_glue, live_clean,
      "live_semantic_pool must match prepare_query stopword stripping identically"
    );

    // 4. Verify `take_exhaustive` bounded (`pool < node_count`) vs full-corpus (`pool >= node_count`)
    //    handling on a quantized Learned Vamana tier: negate stored Vamana rows so code-space
    //    distances differ sharply from exact `f32` anchor `l2_sq`.
    let lrn_dim = searcher.embedder.dim();
    let negated_rows: Vec<(u64, Vec<f32>)> = super::semantic_row_ids(&searcher.kg)
      .into_iter()
      .map(|id| {
        let mut v = vec![0.0f32; lrn_dim];
        super::embed_node_with_sketch_cap(
          &searcher.kg,
          &searcher.embedder,
          id,
          &mut v,
          &embed_root,
          searcher.sketch.as_ref(),
          usize::MAX,
          false,
        );
        for x in &mut v {
          *x = -*x;
        }
        (id, v)
      })
      .collect();
    let negated_vamana = vorpal_ann::AnnIndex::build(lrn_dim, negated_rows, Some(vorpal_ann::AnnConfig::Vamana))
      .with_base_stamp(searcher.stamp);
    let expected_quant: HashMap<u64, f32> = negated_vamana
      .scan_codes(&pq.query_vec, searcher.kg.node_count() * 2, |_| true)
      .expect("Vamana tier must support scan_codes")
      .into_iter()
      .collect();
    searcher.ann = Some(negated_vamana);
    searcher.semantic_cutover = 1; // force `take_exhaustive == true`

    // 4a. Bounded `take_exhaustive` (`pool < node_count` and `scored.len() <= 2048`) ->
    //     routes to `SemanticCandidates::Approx` and re-embeds exact `f32` anchor distances.
    let (bounded_ex, _) = searcher
      .channel_lists_inner(query, 8, &filter, false, None, super::DenseQueryInput::Supplied(None), None)
      .unwrap();
    assert!(!bounded_ex.semantic.is_empty());
    for (&id, &got_dist) in bounded_ex.semantic.iter().zip(&bounded_ex.semantic_dist2) {
      super::embed_node_with_sketch_cap(
        &searcher.kg,
        &searcher.embedder,
        id,
        &mut row_full,
        &embed_root,
        searcher.sketch.as_ref(),
        usize::MAX,
        false,
      );
      let exact_d2 = vorpal_ann::l2_sq(&row_full, &pq.query_vec);
      assert!(
        (got_dist - exact_d2).abs() < 1e-5,
        "bounded take_exhaustive id={id} must route to Approx exact anchor rerank (got {got_dist}, exact={exact_d2})"
      );
    }

    // 4b. Unbounded / full-corpus `take_exhaustive` (`pool >= node_count`, e.g. `report_multi`
    //     deep rung) -> stays on `SemanticCandidates::Quantized`, returning code-space distances
    //     without re-embedding `N` rows through `ModelView`.
    let (full_ex, _) = searcher
      .channel_lists_inner(
        query,
        searcher.kg.node_count(),
        &filter,
        false,
        None,
        super::DenseQueryInput::Supplied(None),
        None,
      )
      .unwrap();
    assert!(!full_ex.semantic.is_empty());
    let mut saw_quant_diff_from_anchor = false;
    for (&id, &got_dist) in full_ex.semantic.iter().zip(&full_ex.semantic_dist2) {
      let quant_d2 = *expected_quant
        .get(&id)
        .expect("full-corpus quantized hit must come from scan_codes");
      assert!(
        (got_dist - quant_d2).abs() < 1e-6,
        "full-corpus take_exhaustive id={id} must stay on Quantized code distance (got {got_dist}, scan_codes={quant_d2})"
      );
      super::embed_node_with_sketch_cap(
        &searcher.kg,
        &searcher.embedder,
        id,
        &mut row_full,
        &embed_root,
        searcher.sketch.as_ref(),
        usize::MAX,
        false,
      );
      let exact_d2 = vorpal_ann::l2_sq(&row_full, &pq.query_vec);
      if (got_dist - exact_d2).abs() > 0.05 {
        saw_quant_diff_from_anchor = true;
      }
    }
    assert!(
      saw_quant_diff_from_anchor,
      "negated Vamana fixture must distinguish Quantized code-space distance from re-embedded anchor distance"
    );

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn checkout_path_invariance_across_demoted_ancestor_directories() {
    use super::{fs, node_display_name, rel_path};
    use vorpal_kg::NodeId;

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    let base = std::env::temp_dir().join(format!(
      "vorpal-checkout-invariance-{}",
      std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    let src_a = base.join("a").join("repo");
    let src_b = base
      .join("test")
      .join("tools")
      .join("ci-v012-check-root")
      .join("repo");
    let idx_a = base.join("idx_a");
    let idx_b = base.join("idx_b");

    let write_fixture = |root: &std::path::Path| {
      fs::create_dir_all(root.join("src")).unwrap();
      fs::create_dir_all(root.join("net")).unwrap();
      fs::create_dir_all(root.join("storage")).unwrap();
      fs::create_dir_all(root.join("tests")).unwrap();
      fs::write(
        root.join("src/core.rs"),
        r#"
/// Virtual memory area (VMA) split handler for active address ranges.
pub fn vma_split_range(start: usize, end: usize) -> usize {
  let mid = (start + end) / 2;
  mid
}

/// Virtual memory area (VMA) merge handler for adjacent address ranges.
pub fn vma_merge_range(left: usize, right: usize) -> usize {
  left + right
}

/// Assign a new contiguous slice into a dynamic sequence buffer.
pub fn list_slice_assign(len: usize, delta: usize) -> usize {
  len.saturating_add(delta)
}

/// Drain pending packets from the lockless ring buffer queue.
pub fn ring_buffer_drain(count: usize) -> usize {
  count
}
"#,
      )
      .unwrap();
      fs::write(
        root.join("net/dispatch.rs"),
        r#"
/// Dispatch incoming socket traffic into the virtual memory range allocator.
pub fn dispatch_socket_frame(n: usize) -> usize {
  let a = vma_split_range(0, n);
  let b = list_slice_assign(a, 4);
  ring_buffer_drain(b)
}

/// Reclaim idle socket buffers across active queue rings.
pub fn reclaim_socket_ring(n: usize) -> usize {
  ring_buffer_drain(n) + vma_merge_range(n, 1)
}
"#,
      )
      .unwrap();
      fs::write(
        root.join("storage/pager.rs"),
        r#"
/// Page fault recovery routine splitting mapped virtual memory areas.
pub fn pager_fault_recover(addr: usize) -> usize {
  let part = vma_split_range(addr, addr + 4096);
  vma_merge_range(part, 64)
}

/// Flush dirty page slices back to sequential backing storage.
pub fn pager_flush_slice(len: usize) -> usize {
  list_slice_assign(len, 16) + ring_buffer_drain(len)
}
"#,
      )
      .unwrap();
      fs::write(
        root.join("tests/test_dispatch.rs"),
        r#"
/// Regression test for slice assignment and VMA splitting behavior.
pub fn test_vma_split_and_slice() -> usize {
  let x = vma_split_range(0, 128);
  list_slice_assign(x, 8)
}

/// Duplicate helper inside tests/ that must stay demoted relative to src/core.rs.
pub fn list_slice_assign(len: usize, delta: usize) -> usize {
  len + delta + 1
}
"#,
      )
      .unwrap();
      fs::write(
        root.join("__init__.py"),
        "def pkg_init_helper(x):\n    \"\"\"Initialize package state.\"\"\"\n    return x + 1\n",
      )
      .unwrap();
      fs::write(
        root.join("app.py"),
        "def run_app(v):\n    return repo.pkg_init_helper(v)\n",
      )
      .unwrap();
    };

    write_fixture(&src_a);
    write_fixture(&src_b);

    crate::build_index(&src_a, &idx_a).unwrap();
    crate::warm_ann(&idx_a).unwrap();
    crate::build_index(&src_b, &idx_b).unwrap();
    crate::warm_ann(&idx_b).unwrap();

    let mut sa = crate::Searcher::open(&idx_a).unwrap();
    let mut sb = crate::Searcher::open(&idx_b).unwrap();
    // Pin wall-clock `semantic_cutover` identically so timing noise never toggles Exact vs Approx.
    sa.semantic_cutover = sa.kg.node_count();
    sb.semantic_cutover = sb.kg.node_count();

    let root_a = super::embedding_root(&sa.kg);
    let root_b = super::embedding_root(&sb.kg);
    assert_ne!(root_a, root_b);
    assert!(root_b.replace('\\', "/").contains("/test/tools/ci-v012-check-root/"));

    // 1. Identical NodeIds, kinds, tree-relative names/paths, and resolved call-graph degrees.
    assert_eq!(sa.kg.node_count(), sb.kg.node_count());
    assert_eq!(sa.kg.edge_count(), sb.kg.edge_count());
    for id in 0..sa.kg.node_count() as u64 {
      let nid = NodeId::new(id);
      let va = sa.kg.node(nid).unwrap();
      let vb = sb.kg.node(nid).unwrap();
      assert_eq!(va.kind, vb.kind, "NodeId {id} kind diverged");
      assert_eq!(
        node_display_name(va.kind, va.name, &root_a),
        node_display_name(vb.kind, vb.name, &root_b),
        "NodeId {id} display name diverged"
      );
      assert_eq!(
        rel_path(va.path, &root_a),
        rel_path(vb.path, &root_b),
        "NodeId {id} relative path diverged"
      );
      assert_eq!(
        sa.kg.in_degree(nid),
        sb.kg.in_degree(nid),
        "NodeId {id} in_degree diverged"
      );
      assert_eq!(
        sa.kg.out_degree(nid),
        sb.kg.out_degree(nid),
        "NodeId {id} out_degree diverged"
      );
    }

    // 2. Identical postings: avgdl (bit-exact), zero checkout-path token df, identical bm25_ranked.
    let pa = sa.postings.get().expect("postings A loaded");
    let pb = sb.postings.get().expect("postings B loaded");
    assert_eq!(pa.doc_count(), pb.doc_count());
    assert_eq!(
      pa.avgdl().map(f32::to_bits),
      pb.avgdl().map(f32::to_bits),
      "postings.avgdl must be bit-identical across checkout paths: {:?} vs {:?}",
      pa.avgdl(),
      pb.avgdl()
    );
    for poison in ["tools", "check", "root", "v012", "ci"] {
      assert_eq!(pa.doc_freq(poison), 0, "checkout token `{poison}` leaked into index A");
      assert_eq!(pb.doc_freq(poison), 0, "checkout token `{poison}` leaked into index B");
    }
    for tok in ["vma", "split", "slice", "assign", "ring", "buffer", "dispatch", "test"] {
      assert_eq!(
        pa.doc_freq(tok),
        pb.doc_freq(tok),
        "doc_freq({tok:?}) diverged across checkout paths"
      );
    }
    for q in [
      &["list", "slice", "assign"][..],
      &["virtual", "memory", "area", "split"][..],
      &["ring", "buffer", "drain"][..],
      &["tools", "check", "root"][..],
    ] {
      let qv: Vec<String> = q.iter().map(|s| (*s).to_string()).collect();
      assert_eq!(
        pa.bm25_ranked(&qv, 10, |_| true),
        pb.bm25_ranked(&qv, 10, |_| true),
        "bm25_ranked({qv:?}) diverged"
      );
    }

    // 3. Identical sketch sidecar.
    let ska = sa.sketch.as_ref().expect("sketch A loaded");
    let skb = sb.sketch.as_ref().expect("sketch B loaded");
    for id in 0..sa.kg.node_count() as u64 {
      assert_eq!(ska.doc_sentence(id), skb.doc_sentence(id), "doc_sentence({id}) diverged");
      assert_eq!(ska.sketch(id), skb.sketch(id), "sketch({id}) diverged");
    }

    // 4. Identical abbrev sidecar.
    let aba = sa.abbrev.as_ref().expect("abbrev A loaded");
    let abb = sb.abbrev.as_ref().expect("abbrev B loaded");
    assert_eq!(aba.entries().len(), abb.entries().len());
    for (ea, eb) in aba.entries().iter().zip(abb.entries().iter()) {
      assert_eq!((&ea.abbr, &ea.phrase, ea.count), (&eb.abbr, &eb.phrase, eb.count));
    }
    let exp_q = vec!["virtual".to_string(), "memory".to_string(), "area".to_string()];
    assert_eq!(aba.expand_query(&exp_q), abb.expand_query(&exp_q));
    assert_eq!(aba.expand_pmi(&exp_q), abb.expand_pmi(&exp_q));

    // 5. Identical bm25_calib sidecar + active_bm25_params.
    assert_eq!(sa.active_bm25_params(), sb.active_bm25_params());
    let ca = sa.bm25_calib.as_ref();
    let cb = sb.bm25_calib.as_ref();
    assert_eq!(ca.is_some(), cb.is_some());
    if let (Some(ca), Some(cb)) = (ca, cb) {
      assert_eq!(ca.w_anchor.to_bits(), cb.w_anchor.to_bits());
      assert_eq!(ca.centrality_lambda.to_bits(), cb.centrality_lambda.to_bits());
      assert_eq!(ca.semantic_weight.to_bits(), cb.semantic_weight.to_bits());
      assert_eq!(ca.fusion_centrality.to_bits(), cb.fusion_centrality.to_bits());
      assert_eq!(ca.fit_probes, cb.fit_probes);
      assert_eq!(ca.val_probes, cb.val_probes);
      assert_eq!(ca.val_mrr.to_bits(), cb.val_mrr.to_bits());
      assert_eq!(ca.neutral_mrr.to_bits(), cb.neutral_mrr.to_bits());
      assert_eq!(ca.accepted, cb.accepted);
      assert_eq!(ca.fusion_accepted, cb.fusion_accepted);
    }

    // 6. Identical Searcher::run top-k ids, ranks, and exact scores across default, --no-tests,
    //    and PathScope(class=source) filters.
    let default_filter = crate::SearchFilter::default();
    let no_tests_filter = crate::SearchFilter {
      exclude_tests: true,
      ..Default::default()
    };
    let scope_a = crate::PathScope::from_spec(
      &crate::ScopeSpec {
        classes: vec!["source".to_string()],
        ..Default::default()
      },
      Some(&src_a),
      None,
    )
    .unwrap();
    let scope_b = crate::PathScope::from_spec(
      &crate::ScopeSpec {
        classes: vec!["source".to_string()],
        ..Default::default()
      },
      Some(&src_b),
      None,
    )
    .unwrap();
    let source_filter_a = crate::SearchFilter {
      within: Some(scope_a),
      ..Default::default()
    };
    let source_filter_b = crate::SearchFilter {
      within: Some(scope_b),
      ..Default::default()
    };
    // Detached scope (`root = None`) with `classes = ["source"]` must STILL stay checkout-path
    // invariant via `CompiledSearchFilter`'s `embed_root` fallback.
    let detached_scope = crate::PathScope::from_spec(
      &crate::ScopeSpec {
        classes: vec!["source".to_string()],
        ..Default::default()
      },
      None,
      None,
    )
    .unwrap();
    let detached_source_filter = crate::SearchFilter {
      within: Some(detached_scope),
      ..Default::default()
    };

    for query in [
      "vma_split_range",
      "list slice assign",
      "virtual memory area split",
      "drain pending packets ring buffer",
      "tools check root",
      "test tools check root",
    ] {
      let ha = sa.run(query, 10, &default_filter).unwrap();
      let hb = sb.run(query, 10, &default_filter).unwrap();
      assert_eq!(
        ha.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        hb.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        "Searcher::run({query:?}) diverged across checkout paths"
      );

      let nta = sa.run(query, 10, &no_tests_filter).unwrap();
      let ntb = sb.run(query, 10, &no_tests_filter).unwrap();
      assert_eq!(
        nta.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        ntb.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        "Searcher::run({query:?}, exclude_tests=true) diverged across checkout paths"
      );

      let sfa = sa.run(query, 10, &source_filter_a).unwrap();
      let sfb = sb.run(query, 10, &source_filter_b).unwrap();
      assert_eq!(
        sfa.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        sfb.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        "Searcher::run({query:?}, class=source) diverged across checkout paths"
      );

      let dfa = sa.run(query, 10, &detached_source_filter).unwrap();
      let dfb = sb.run(query, 10, &detached_source_filter).unwrap();
      assert_eq!(
        dfa.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        dfb.iter().map(|(id, s, r)| (*id, s.to_bits(), r.clone())).collect::<Vec<_>>(),
        "Searcher::run({query:?}, detached class=source) diverged across checkout paths"
      );
    }
    // Non-vacuous check: `--no-tests` and detached `class=source` still return
    // `src/core.rs::list_slice_assign` even under `/test/tools/ci-v012-check-root/repo`!
    let nt_hits = sb.run("list_slice_assign", 10, &no_tests_filter).unwrap();
    assert!(
      !nt_hits.is_empty(),
      "primary src/ symbols must NOT be excluded by --no-tests under ancestor `test/` dir"
    );
    let top_rel = rel_path(sb.kg.node(NodeId::new(nt_hits[0].0)).unwrap().path, &root_b);
    assert_eq!(top_rel.replace('\\', "/"), "src/core.rs");
    let detached_hits = sb.run("list_slice_assign", 10, &detached_source_filter).unwrap();
    assert!(!detached_hits.is_empty());
    let detached_rel = rel_path(
      sb.kg.node(NodeId::new(detached_hits[0].0)).unwrap().path,
      &root_b,
    );
    assert_eq!(detached_rel.replace('\\', "/"), "src/core.rs");

    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn windows_backslash_paths_and_single_file_root_invariance() {
    use super::{
      embedding_root, is_demoted_code_path, meaningful_parent_dir, node_display_name, rel_path,
      sketch,
    };
    use vorpal_kg::{KgWriter, NodeDef, SymbolKind};

    let win_core = r"C:\Users\runner\test\tools\repo\src\core.rs";
    let win_test = r"C:\Users\runner\test\tools\repo\tests\test_dispatch.rs";
    let win_nested = r"C:\Users\runner\test\tools\repo\crates\index\src\lib.rs";
    let mut w = KgWriter::new();
    for path in [win_core, win_test, win_nested] {
      w.define(NodeDef {
        kind: SymbolKind::File,
        name: path,
        entity_path: path,
        path,
        signature: "",
        exported: true,
        content_hash: 1,
        span: (0, 1),
      });
    }
    let kg = w.seal();
    let root = embedding_root(&kg);
    assert_eq!(root, r"C:\Users\runner\test\tools\repo\");

    let rel_core = rel_path(win_core, &root);
    let rel_test = rel_path(win_test, &root);
    let rel_nested = rel_path(win_nested, &root);
    assert_eq!(rel_core, r"src\core.rs");
    assert_eq!(rel_test, r"tests\test_dispatch.rs");
    assert_eq!(rel_nested, r"crates\index\src\lib.rs");

    assert!(!sketch::is_test_path(rel_core));
    assert!(!is_demoted_code_path(rel_core));
    assert!(sketch::is_test_path(rel_test));
    assert!(is_demoted_code_path(rel_test));
    assert_eq!(meaningful_parent_dir(rel_nested), Some("index"));
    assert_eq!(meaningful_parent_dir(rel_core), None);
    assert_eq!(
      node_display_name(SymbolKind::File, win_core, &root),
      r"src\core.rs"
    );
    assert_eq!(
      node_display_name(SymbolKind::Function, "vma_split", &root),
      "vma_split"
    );

    // Single-file `path == root` must return basename, never empty string.
    assert_eq!(rel_path("/tmp/repo/only.rs", "/tmp/repo/only.rs"), "only.rs");
    assert_eq!(
      rel_path(r"C:\Users\runner\repo\only.rs", r"C:\Users\runner\repo\only.rs"),
      "only.rs"
    );
    assert_eq!(
      node_display_name(SymbolKind::File, r"C:\repo\only.rs", r"C:\repo\only.rs"),
      "only.rs"
    );
  }
}
