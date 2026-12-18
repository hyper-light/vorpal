//! Git co-change (temporal coupling) edges — ADOPTION #27's second half. Files that keep
//! changing together in recent history are coupled whether or not any static edge says so;
//! the pass reads `git log --name-only` over the last N non-merge commits, counts file
//! pairs, and emits symmetric `CHANGES_WITH` edges between File nodes at seal.
//!
//! Bounded and honest by construction: N commits (default 2,000; `VORPAL_COCHANGE_COMMITS`
//! overrides, `0` disables), commits touching more than 50 files — raw, before filtering to
//! the indexed set — are skipped (bulk moves and reformat sweeps couple nothing), a pair
//! needs at least two co-changes, every file keeps at most its 8 strongest partners, and
//! the distinct-pair table has a ceiling past which the pass declines whole rather than
//! answer from a partial count. Paths are interned to `u32` ids for the count, so the
//! table costs 12 bytes a pair, never two strings. Not a git repository, no `git`, or no
//! history: zero edges and a stated reason — never a silent nothing.
//!
//! Contract note: with this pass on, a generation's content id folds the repository's
//! recent HISTORY, not only its tree — a shallow clone seals a different id than a full one.
//! docs/INDEX_FORMAT.md states the policy; the switch is the environment variable above.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::path::Path;
use std::process::{Command, Stdio};

use rayon::prelude::*;

use crate::sketch::{FastMap, FastSet};

/// Default history window.
pub const DEFAULT_COMMITS: usize = 2_000;
/// Commits touching more files than this (before indexed-set filtering) are skipped.
const MAX_FILES_PER_COMMIT: usize = 50;
/// Minimum co-changes for a pair to become an edge.
const MIN_COUNT: u32 = 2;
/// Strongest partners kept per file.
const MAX_PARTNERS: usize = 8;
/// Distinct pairs the count table may hold (~48 MB at the 12-byte entry) before the pass
/// declines — stated on the report, never a truncated table.
const MAX_PAIRS: usize = 4_000_000;

/// One co-change edge: manifest paths of both files plus the packed confidence.
pub struct CochangeEdge {
  pub a: String,
  pub b: String,
  pub confidence: u8,
}

/// The pass outcome: edges (symmetric pairs listed once, `a < b`) and a human note when
/// nothing could be computed.
pub struct Cochange {
  pub edges: Vec<CochangeEdge>,
  pub commits_read: usize,
  pub note: Option<String>,
}

fn skipped(note: String) -> Cochange {
  Cochange {
    edges: Vec::new(),
    commits_read: 0,
    note: Some(note),
  }
}

fn commits_from_env() -> usize {
  std::env::var("VORPAL_COCHANGE_COMMITS")
    .ok()
    .and_then(|v| v.parse().ok())
    .unwrap_or(DEFAULT_COMMITS)
}

/// A `git` invocation rooted at `src`. `LC_ALL=C` without `LANGUAGE` keeps git's
/// diagnostics untranslated, so failures classify identically under every caller locale.
fn git_command(git_bin: &OsStr, src: &Path) -> Command {
  let mut cmd = Command::new(git_bin);
  cmd
    .env("LC_ALL", "C")
    .env_remove("LANGUAGE")
    .arg("-C")
    .arg(src);
  cmd
}

fn next_git_config_index(raw: Option<&OsStr>) -> Option<(usize, usize)> {
  let inherited = match raw {
    None => 0,
    Some(val) if val.is_empty() => 0,
    Some(val) => {
      let s = val.to_str()?;
      if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
      }
      s.parse::<usize>().ok()?
    }
  };
  if inherited >= i32::MAX as usize {
    return None;
  }
  let next = inherited.checked_add(1)?;
  Some((inherited, next))
}

fn verbatim_paths_from<'a>(cmd: &'a mut Command, raw: Option<&OsStr>) -> &'a mut Command {
  let Some((inherited, next)) = next_git_config_index(raw) else {
    return cmd;
  };
  cmd
    .env("GIT_CONFIG_COUNT", next.to_string())
    .env(format!("GIT_CONFIG_KEY_{inherited}"), "core.quotePath")
    .env(format!("GIT_CONFIG_VALUE_{inherited}"), "false")
}

/// Emit paths verbatim (`core.quotePath=false`) so non-ASCII names match the index's path
/// strings. The setting travels as a command-scope config pair (`GIT_CONFIG_COUNT`, git
/// 2.31+) appended after any pairs the caller's environment already carries; a malformed
/// or out-of-range inherited count is left for git itself to report.
fn verbatim_paths(cmd: &mut Command) -> &mut Command {
  let raw = std::env::var_os("GIT_CONFIG_COUNT");
  verbatim_paths_from(cmd, raw.as_deref())
}

fn git_output(src: &Path, args: &[&str]) -> Result<String, String> {
  let out = git_command(OsStr::new("git"), src)
    .args(args)
    .output()
    .map_err(|err| format!("git unavailable: {err}"))?;
  if !out.status.success() {
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    return Err(if stderr.is_empty() {
      format!("git exited with {}", out.status)
    } else {
      stderr
    });
  }
  Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Which stage of the commit-pair miner invoked `git`. Only `Discovery` (`rev-parse
/// --show-toplevel`) may classify "not a git repository" as `Unavailable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GitStage {
  Discovery,
  Mining,
}

/// Why the commit-pair miner got no history from `git`.
#[derive(Debug, PartialEq, Eq)]
enum GitFailure {
  /// Persistent for this tree: no repository, an owner git refuses (`safe.directory`), a
  /// partial clone whose promisor remote is unreachable, or no `git` binary. The miner
  /// yields nothing and the warm still publishes.
  Unavailable(&'static str),
  /// Everything else, including a configured repository (`GIT_DIR`, a `.git` entry) whose
  /// storage is unreachable: fails closed so the next warm retries.
  Failed(String),
}

impl GitFailure {
  fn spawn(step: &str, err: std::io::Error) -> Self {
    if err.kind() == std::io::ErrorKind::NotFound {
      Self::Unavailable("git not installed")
    } else {
      Self::Failed(format!("spawn {step}: {err}"))
    }
  }

  /// Classify a failed `git` exit by its untranslated stderr (see [`git_command`]).
  fn exited(
    stage: GitStage,
    step: &str,
    src: &Path,
    status: std::process::ExitStatus,
    stderr: &[u8],
  ) -> Self {
    let stderr = String::from_utf8_lossy(stderr);
    let detail = stderr.trim();
    let lower = detail.to_ascii_lowercase();
    if status.code() == Some(128) {
      if stage == GitStage::Discovery
        && lower.contains("not a git repository (or any")
        && no_configured_repository(src)
      {
        return Self::Unavailable("not a git repository");
      }
      if lower.contains("detected dubious ownership") || lower.contains("unsafe repository") {
        return Self::Unavailable("repository owned by another user");
      }
      if lower.contains("from promisor remote") {
        return Self::Unavailable("promisor remote unreachable");
      }
    }
    Self::Failed(if detail.is_empty() {
      format!("{step} exited with {status}")
    } else {
      format!("{step} ({status}): {detail}")
    })
  }
}

#[cfg(any(unix, test))]
fn parse_git_bool(raw: Option<&OsStr>) -> bool {
  let Some(val) = raw.and_then(OsStr::to_str) else {
    return false;
  };
  let val = val.trim();
  if val.is_empty()
    || val.eq_ignore_ascii_case("false")
    || val.eq_ignore_ascii_case("no")
    || val.eq_ignore_ascii_case("off")
  {
    return false;
  }
  if val.eq_ignore_ascii_case("true")
    || val.eq_ignore_ascii_case("yes")
    || val.eq_ignore_ascii_case("on")
  {
    return true;
  }
  val.parse::<i64>().is_ok_and(|n| n != 0)
}

fn no_configured_repository_with(
  src: &Path,
  git_dir: Option<&OsStr>,
  ceiling_dirs: Option<&OsStr>,
  across_fs_raw: Option<&OsStr>,
) -> bool {
  if git_dir.is_some() {
    return false;
  }
  let start = std::fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
  let ceilings: Vec<std::path::PathBuf> = ceiling_dirs
    .map(|raw| {
      std::env::split_paths(raw)
        .filter(|p| !p.as_os_str().is_empty() && p.is_absolute())
        .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
        .collect()
    })
    .unwrap_or_default();
  #[cfg(unix)]
  let across_fs = parse_git_bool(across_fs_raw);
  #[cfg(not(unix))]
  let _ = across_fs_raw;
  #[cfg(unix)]
  let start_dev = {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(&start).ok().map(|m| m.dev())
  };
  for (depth, dir) in start.ancestors().enumerate() {
    if depth > 0 {
      if ceilings.iter().any(|c| c == dir) {
        break;
      }
      #[cfg(unix)]
      if !across_fs {
        use std::os::unix::fs::MetadataExt;
        if let (Some(want), Ok(meta)) = (start_dev, std::fs::metadata(dir))
          && meta.dev() != want
        {
          break;
        }
      }
    }
    match std::fs::symlink_metadata(dir.join(".git")) {
      Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
      _ => return false,
    }
  }
  true
}

/// Git reports "not a git repository (or any of the parent directories)" (or "... any parent
/// up to mount point") only after discovery found nothing; an unreachable `GIT_DIR` or any
/// ancestor `.git` entry within git's discovery boundary counts as a configured repository
/// so the miner fails closed instead of publishing a no-history model.
fn no_configured_repository(src: &Path) -> bool {
  let git_dir = std::env::var_os("GIT_DIR");
  let ceiling = std::env::var_os("GIT_CEILING_DIRECTORIES");
  let across_fs = std::env::var_os("GIT_DISCOVERY_ACROSS_FILESYSTEM");
  no_configured_repository_with(
    src,
    git_dir.as_deref(),
    ceiling.as_deref(),
    across_fs.as_deref(),
  )
}

/// Run one miner `git` step to completion: stdout, or the classified failure.
fn git_stdout(
  cmd: &mut Command,
  stage: GitStage,
  step: &str,
  src: &Path,
) -> Result<String, GitFailure> {
  let out = cmd.output().map_err(|err| GitFailure::spawn(step, err))?;
  if out.status.success() {
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
  } else {
    Err(GitFailure::exited(stage, step, src, out.status, &out.stderr))
  }
}

/// Merge parallel `diff-tree` chunk outcomes in deterministic chunk order: any hard
/// `Failed` error always takes precedence over `Unavailable`.
fn merge_chunk_results<T>(outcomes: Vec<Result<T, GitFailure>>) -> Result<Vec<T>, GitFailure> {
  let mut collected = Vec::with_capacity(outcomes.len());
  let mut unavailable: Option<&'static str> = None;
  for outcome in outcomes {
    match outcome {
      Ok(value) => collected.push(value),
      Err(GitFailure::Failed(msg)) => return Err(GitFailure::Failed(msg)),
      Err(GitFailure::Unavailable(reason)) => {
        unavailable.get_or_insert(reason);
      }
    }
  }
  if let Some(reason) = unavailable {
    return Err(GitFailure::Unavailable(reason));
  }
  Ok(collected)
}

/// The pass in flight: either a cache hit already holding the edges, an early refusal, or
/// a `git log` child running CONCURRENTLY with extraction (it is I/O and single-threaded
/// tree diffing — a serial 1.1 s at kernel scale when run after the stream, ~free beside it).
pub struct Pending {
  commits: usize,
  head: String,
  prefix: String,
  cache_path: std::path::PathBuf,
  state: PendingState,
}

enum PendingState {
  Skipped(String),
  /// Raw counted pairs (git-relative paths) from the HEAD-keyed cache.
  Cached(Vec<RawPair>),
  /// The child plus the thread draining its stdout — without the drain, git would block on
  /// a full pipe after 64 KB and do its diffing only when joined, defeating the overlap.
  Running(std::process::Child, std::thread::JoinHandle<std::io::Result<String>>),
}

/// A co-changed pair as git reports it: toplevel-relative paths and the count. Manifest-
/// independent, which is what makes it cacheable across builds that index different sets.
struct RawPair {
  a: String,
  b: String,
  count: u32,
}

const CACHE_MAGIC: &str = "vorpal-cochange/1";

/// Whether the co-change derivation's inputs are provably unchanged since the prior
/// build — the composes' carry premise for CHANGES_WITH edges (respan and defs-stable
/// both carry them byte-identically). True when: co-change is disabled; or the tree is
/// not a git repository (both builds derive nothing); or the HEAD-keyed cache the prior
/// build read or wrote matches the CURRENT (head, commit-window) exactly — a commit's
/// ancestry is immutable, so header equality pins the pair set. Anything unprovable is
/// `false`: the caller declines and the full pipeline re-derives honestly.
pub(crate) fn inputs_unchanged(src: &Path, cache_path: &Path) -> bool {
  let commits = commits_from_env();
  if commits == 0 {
    return true;
  }
  if git_output(src, &["rev-parse", "--show-toplevel"]).is_err() {
    return true;
  }
  let Ok(head) = git_output(src, &["rev-parse", "HEAD"]) else {
    return false;
  };
  let Ok(text) = std::fs::read_to_string(cache_path) else {
    return false;
  };
  let Some(header) = text.lines().next() else {
    return false;
  };
  let mut parts = header.split(' ');
  parts.next() == Some(CACHE_MAGIC)
    && parts.next() == Some(head.trim())
    && parts.next().and_then(|c| c.parse::<usize>().ok()) == Some(commits)
}

/// Begin the pass: resolve the repository, consult the HEAD-keyed cache, else spawn
/// `git log`. Cheap (two `git rev-parse` calls) — call before the extraction stream.
pub fn start(src: &Path, cache_path: &Path) -> Pending {
  let commits = commits_from_env();
  let mut pending = Pending {
    commits,
    head: String::new(),
    prefix: String::new(),
    cache_path: cache_path.to_path_buf(),
    state: PendingState::Skipped(String::new()),
  };
  if commits == 0 {
    pending.state =
      PendingState::Skipped("co-change disabled (VORPAL_COCHANGE_COMMITS=0)".to_string());
    return pending;
  }
  let toplevel = match git_output(src, &["rev-parse", "--show-toplevel"]) {
    Ok(text) => text.trim().to_string(),
    Err(reason) => {
      pending.state =
        PendingState::Skipped(format!("co-change skipped: {}", short_reason(&reason)));
      return pending;
    }
  };
  pending.head = git_output(src, &["rev-parse", "HEAD"])
    .map(|t| t.trim().to_string())
    .unwrap_or_default();
  // Map git's toplevel-relative paths onto the index's path strings: the indexed root is
  // `toplevel/<prefix>` and manifest paths are `<src as given>/<rest>`.
  let src_canon = src
    .canonicalize()
    .map(|p| p.to_string_lossy().into_owned())
    .unwrap_or_default();
  let toplevel_canon = Path::new(&toplevel)
    .canonicalize()
    .map(|p| p.to_string_lossy().into_owned())
    .unwrap_or(toplevel.clone());
  pending.prefix = src_canon
    .strip_prefix(&toplevel_canon)
    .map(|rest| rest.trim_start_matches('/').to_string())
    .unwrap_or_default();

  if !pending.head.is_empty() {
    if let Some(edges) = load_cache(cache_path, &pending.head, commits) {
      pending.state = PendingState::Cached(edges);
      return pending;
    }
  }
  let count_arg = commits.to_string();
  match git_command(OsStr::new("git"), src)
    .args([
      "log",
      "--name-only",
      "--no-merges",
      "--format=%x01",
      "-n",
      &count_arg,
    ])
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::piped())
    .spawn()
  {
    Ok(mut child) => match child.stdout.take() {
      Some(mut stdout) => {
        let drain = std::thread::spawn(move || {
          use std::io::Read;
          let mut text = String::new();
          stdout.read_to_string(&mut text).map(|_| text)
        });
        pending.state = PendingState::Running(child, drain);
      }
      None => {
        pending.state = PendingState::Skipped("co-change skipped: git stdout unavailable".to_string());
      }
    },
    Err(err) => {
      pending.state = PendingState::Skipped(format!("co-change skipped: git unavailable: {err}"));
    }
  }
  pending
}

/// Complete the pass against the indexed paths (the exact strings the File nodes carry).
/// Call after the extraction stream; joins the child, counts, caches the raw pairs, and
/// finalizes them against this build's manifest.
pub fn finish<'a>(
  pending: Pending,
  src: &Path,
  manifest_paths: impl Iterator<Item = &'a str>,
) -> Cochange {
  let commits = pending.commits;
  let raw: Vec<RawPair> = match pending.state {
    PendingState::Skipped(note) => return skipped(note),
    PendingState::Cached(raw) => raw,
    PendingState::Running(mut child, drain) => {
      let text = match drain.join() {
        Ok(Ok(text)) => text,
        Ok(Err(err)) => return skipped(format!("co-change skipped: reading git: {err}")),
        Err(_) => return skipped("co-change skipped: git reader thread failed".to_string()),
      };
      match child.wait() {
        Ok(status) if status.success() => {}
        Ok(_) => {
          let mut reason = String::new();
          if let Some(mut err) = child.stderr.take() {
            use std::io::Read;
            let _ = err.read_to_string(&mut reason);
          }
          return skipped(format!("co-change skipped: {}", short_reason(reason.trim())));
        }
        Err(err) => return skipped(format!("co-change skipped: git failed: {err}")),
      }
      let (raw, commits_read) = match count_pairs(&text, commits) {
        Ok(counted) => counted,
        Err(note) => return skipped(note),
      };
      if commits_read == 0 {
        return skipped("co-change skipped: no git history".to_string());
      }
      if !pending.head.is_empty() {
        // Best-effort: a cache write failure only costs the next build a `git log`.
        let _ = save_cache(&pending.cache_path, &pending.head, commits, &raw);
      }
      raw
    }
  };
  let edges = finalize(raw, src, &pending.prefix, manifest_paths);
  Cochange {
    edges,
    commits_read: commits,
    note: None,
  }
}

/// Count co-changed pairs over git's own paths (interned to `u32` ids for the table) and
/// keep those at or above the floor — manifest-independent, so the result caches.
fn count_pairs(log: &str, commits: usize) -> Result<(Vec<RawPair>, usize), String> {
  let mut interned: Vec<&str> = Vec::new();
  let mut index_of: HashMap<&str, u32> = HashMap::new();
  let mut pairs: HashMap<(u32, u32), u32> = HashMap::new();
  let mut commits_read = 0usize;
  let mut files: Vec<u32> = Vec::new();
  for block in log.split('\u{1}') {
    let lines: Vec<&str> = block
      .lines()
      .map(str::trim)
      .filter(|l| !l.is_empty())
      .collect();
    if block.trim().is_empty() {
      continue;
    }
    commits_read += 1;
    // The sweep bound is judged on the RAW commit: a 300-file reformat that happens to
    // touch 30 indexed files still couples nothing.
    if lines.len() > MAX_FILES_PER_COMMIT {
      continue;
    }
    files.clear();
    for line in &lines {
      let id = match index_of.get(line) {
        Some(&id) => id,
        None => {
          let id = interned.len() as u32;
          interned.push(line);
          index_of.insert(line, id);
          id
        }
      };
      files.push(id);
    }
    files.sort_unstable();
    files.dedup();
    if files.len() < 2 {
      continue;
    }
    for i in 0..files.len() {
      for j in i + 1..files.len() {
        let key = (files[i], files[j]);
        if !pairs.contains_key(&key) && pairs.len() >= MAX_PAIRS {
          return Err(format!(
            "co-change skipped: more than {MAX_PAIRS} distinct file pairs in the last \
             {commits} commits (lower VORPAL_COCHANGE_COMMITS)"
          ));
        }
        *pairs.entry(key).or_insert(0) += 1;
      }
    }
  }
  let mut raw: Vec<RawPair> = pairs
    .into_iter()
    .filter(|(_, count)| *count >= MIN_COUNT)
    .map(|((a, b), count)| RawPair {
      a: interned[a as usize].to_string(),
      b: interned[b as usize].to_string(),
      count,
    })
    .collect();
  raw.sort_by(|x, y| x.a.cmp(&y.a).then_with(|| x.b.cmp(&y.b)));
  Ok((raw, commits_read))
}

/// Map raw pairs onto this build's indexed paths, keep each file's strongest partners,
/// and emit symmetric edges once each — deterministic ordering throughout.
fn finalize<'a>(
  raw: Vec<RawPair>,
  src: &Path,
  prefix: &str,
  manifest_paths: impl Iterator<Item = &'a str>,
) -> Vec<CochangeEdge> {
  let interned: Vec<&str> = manifest_paths.collect();
  let index_of: HashMap<&str, u32> = interned
    .iter()
    .enumerate()
    .map(|(i, p)| (*p, i as u32))
    .collect();
  let to_id = |git_path: &str| -> Option<u32> {
    let rest = if prefix.is_empty() {
      git_path
    } else {
      git_path.strip_prefix(prefix)?.strip_prefix('/')?
    };
    let candidate = src.join(rest);
    index_of.get(candidate.to_string_lossy().as_ref()).copied()
  };
  let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
  let mut by_file: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
  for pair in &raw {
    let (Some(a), Some(b)) = (to_id(&pair.a), to_id(&pair.b)) else {
      continue;
    };
    let (a, b) = (a.min(b), a.max(b));
    counts.insert((a, b), pair.count);
    by_file.entry(a).or_default().push((b, pair.count));
    by_file.entry(b).or_default().push((a, pair.count));
  }
  let mut kept: HashSet<(u32, u32)> = HashSet::new();
  for (&file, partners) in by_file.iter_mut() {
    partners.sort_by(|x, y| {
      y.1
        .cmp(&x.1)
        .then_with(|| interned[x.0 as usize].cmp(interned[y.0 as usize]))
    });
    for &(partner, _) in partners.iter().take(MAX_PARTNERS) {
      kept.insert((file.min(partner), file.max(partner)));
    }
  }
  let mut edges: Vec<CochangeEdge> = kept
    .into_iter()
    .map(|(a, b)| {
      let count = counts.get(&(a, b)).copied().unwrap_or(MIN_COUNT);
      CochangeEdge {
        a: interned[a as usize].to_string(),
        b: interned[b as usize].to_string(),
        confidence: count.saturating_mul(20).min(100) as u8,
      }
    })
    .collect();
  edges.sort_by(|x, y| x.a.cmp(&y.a).then_with(|| x.b.cmp(&y.b)));
  edges
}

/// The HEAD-keyed cache: `magic head commits` then `count\ta\tb` lines over git-relative
/// paths. A commit's ancestry is immutable, so (HEAD, window) fully determines the pairs;
/// mapping onto the indexed set happens at load, so the cache survives manifest changes.
fn load_cache(path: &Path, head: &str, commits: usize) -> Option<Vec<RawPair>> {
  let text = std::fs::read_to_string(path).ok()?;
  let mut lines = text.lines();
  let header = lines.next()?;
  let mut parts = header.split(' ');
  if parts.next()? != CACHE_MAGIC || parts.next()? != head {
    return None;
  }
  if parts.next()?.parse::<usize>().ok()? != commits {
    return None;
  }
  let mut raw = Vec::new();
  for line in lines {
    let mut fields = line.split('\t');
    let count: u32 = fields.next()?.parse().ok()?;
    let a = fields.next()?.to_string();
    let b = fields.next()?.to_string();
    raw.push(RawPair { a, b, count });
  }
  Some(raw)
}

fn save_cache(path: &Path, head: &str, commits: usize, raw: &[RawPair]) -> std::io::Result<()> {
  use std::io::Write;
  let tmp = path.with_extension("cache.tmp");
  {
    let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    writeln!(out, "{CACHE_MAGIC} {head} {commits}")?;
    for pair in raw {
      writeln!(out, "{}\t{}\t{}", pair.count, pair.a, pair.b)?;
    }
    out.flush()?;
  }
  std::fs::rename(&tmp, path)
}

fn short_reason(reason: &str) -> String {
  let first = reason.lines().next().unwrap_or("").trim();
  if first.contains("not a git repository") {
    "not a git repository".to_string()
  } else if first.is_empty() {
    "git failed".to_string()
  } else {
    first.to_string()
  }
}

/// Maximum commits read for warm-time commit-message ↔ symbol parallel text (Item 15).
const COMMIT_TEXT_LIMIT: usize = 5_000;
/// Skip commits modifying more than this many files (bulk refactors/reformats carry no
/// fine-grained intent-to-symbol link).
const MAX_COMMIT_TEXT_FILES: usize = 5;
/// Hard cap on emitted cross-field pairs so huge histories stay bounded in RAM.
const MAX_COMMIT_TEXT_PAIRS: usize = 500_000;

/// Extract a likely function/symbol identifier from a git unified-diff hunk context
/// tail (`@@ -10,0 +11,3 @@ pub fn foo_bar(x: u32) {` → `"foo_bar"`).
fn extract_hunk_symbol(ctx: &str) -> Option<&str> {
  let trimmed = ctx.trim();
  if trimmed.is_empty() {
    return None;
  }
  // Prefer the identifier immediately preceding `(` (covers C, C++, Rust, Python, Go, Java, JS/TS).
  let head = trimmed.split('(').next().unwrap_or(trimmed).trim_end();
  let mut best: Option<&str> = None;
  for part in head.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
    if part.len() >= 2 && part.bytes().any(|b| b.is_ascii_alphabetic()) {
      best = Some(part);
    }
  }
  best
}

/// Filter commit-subject tokens down to meaningful English/domain words (drops PR numbers,
/// short hex commit hashes, and pure numbers).
fn clean_subject_tokens(subject: &str) -> Vec<String> {
  let mut out = Vec::new();
  let mut seen: HashSet<String> = HashSet::new();
  for raw_word in subject.split_whitespace() {
    // Skip PR refs (`#1234`, `(#1234)`), revert boilerplate, and hex SHAs.
    let w = raw_word.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | ':' | ',' | '"' | '\''));
    if w.is_empty() || w.starts_with('#') || w.eq_ignore_ascii_case("revert") {
      continue;
    }
    if w.len() >= 7 && w.bytes().all(|b| b.is_ascii_hexdigit()) {
      continue;
    }
    for tok in vorpal_ann::tokenize(w) {
      if tok.len() < 3 || !tok.bytes().any(|b| b.is_ascii_alphabetic()) {
        continue;
      }
      if seen.insert(tok.clone()) {
        out.push(tok);
      }
    }
  }
  out
}

/// Warm-time parallel text from git history (Item 15): pairs commit subject words with
/// the tokens of definitions modified in that commit (via `-U0` hunk headers verified
/// against `kg` definitions in the touched file). Returns `Ok(Vec::new())` on non-git
/// trees, repos with no commits, persistently unavailable history ([`GitFailure::Unavailable`]),
/// or `VORPAL_NO_COMMIT_PAIRS=1`, and `Err(reason)` on every other `git` failure so callers
/// never publish a degraded model as fresh. Deterministic for a fixed `HEAD`.
pub(crate) fn commit_symbol_pairs_checked(
  src: &Path,
  kg: &vorpal_kg::Kg,
) -> Result<Vec<(String, String)>, String> {
  commit_symbol_pairs_with_git(OsStr::new("git"), src, kg)
}

fn commit_symbol_pairs_with_git(
  git_bin: &OsStr,
  src: &Path,
  kg: &vorpal_kg::Kg,
) -> Result<Vec<(String, String)>, String> {
  if std::env::var_os("VORPAL_NO_COMMIT_PAIRS").is_some_and(|v| v == "1") {
    return Ok(Vec::new());
  }
  if !src.is_dir() {
    return Ok(Vec::new());
  }
  match mine_commit_symbol_pairs(git_bin, src, kg) {
    Ok(pairs) => Ok(pairs),
    Err(GitFailure::Unavailable(reason)) => {
      vorpal_kg::phase_stamp(&format!("cochange: commit pairs unavailable ({reason})"));
      Ok(Vec::new())
    }
    Err(GitFailure::Failed(reason)) => {
      vorpal_kg::phase_stamp(&format!("cochange: commit_symbol_pairs failed closed ({reason})"));
      Err(reason)
    }
  }
}

fn mine_commit_symbol_pairs(
  git_bin: &OsStr,
  src: &Path,
  kg: &vorpal_kg::Kg,
) -> Result<Vec<(String, String)>, GitFailure> {
  let toplevel = git_stdout(
    git_command(git_bin, src).args(["rev-parse", "--show-toplevel"]),
    GitStage::Discovery,
    "git rev-parse --show-toplevel",
    src,
  )?;
  let head_out = git_command(git_bin, src)
    .args(["rev-parse", "--verify", "--quiet", "HEAD"])
    .output()
    .map_err(|err| GitFailure::spawn("git rev-parse HEAD", err))?;
  if !head_out.status.success() {
    if head_out.status.code() == Some(1) && head_out.stderr.trim_ascii().is_empty() {
      return Ok(Vec::new());
    }
    return Err(GitFailure::exited(
      GitStage::Mining,
      "git rev-parse --verify HEAD",
      src,
      head_out.status,
      &head_out.stderr,
    ));
  }

  let toplevel_canon = Path::new(toplevel.trim())
    .canonicalize()
    .map(|p| p.to_string_lossy().into_owned())
    .unwrap_or_else(|_| toplevel.trim().to_string());
  let src_canon = src
    .canonicalize()
    .map(|p| p.to_string_lossy().into_owned())
    .unwrap_or_default();
  let prefix = src_canon
    .strip_prefix(&toplevel_canon)
    .map(|rest| rest.trim_start_matches('/').to_string())
    .unwrap_or_default();

  // Pass 1: fast tree-only log (`--raw` reads tree objects without generating patches)
  // to collect commit subjects, SHAs, and content-modified paths (`old_oid != new_oid`).
  let limit = COMMIT_TEXT_LIMIT.to_string();
  let raw_log = git_stdout(
    verbatim_paths(git_command(git_bin, src).args([
      "log",
      "--no-merges",
      "--format=%x01%H%x02%s",
      "--raw",
      "--diff-filter=M",
      "--no-renames",
      "-n",
      &limit,
    ])),
    GitStage::Mining,
    "git log --raw",
    src,
  )?;

  struct RawCommit<'a> {
    sha: &'a str,
    subject_tokens: Vec<String>,
    files: Vec<&'a str>,
  }

  let mut raw_commits: Vec<RawCommit<'_>> = Vec::new();
  let mut cur_sha: Option<&str> = None;
  let mut cur_subj: Vec<String> = Vec::new();
  let mut cur_files: Vec<&str> = Vec::new();

  fn flush_raw<'a>(
    sha: Option<&'a str>,
    subj: &mut Vec<String>,
    files: &mut Vec<&'a str>,
    dst: &mut Vec<RawCommit<'a>>,
  ) {
    if let Some(sha) = sha
      && !subj.is_empty()
      && !files.is_empty()
    {
      dst.push(RawCommit {
        sha,
        subject_tokens: std::mem::take(subj),
        files: std::mem::take(files),
      });
    } else {
      subj.clear();
      files.clear();
    }
  }

  for line in raw_log.lines() {
    if let Some(rest) = line.strip_prefix('\x01') {
      flush_raw(cur_sha, &mut cur_subj, &mut cur_files, &mut raw_commits);
      if let Some((sha, subj)) = rest.split_once('\x02') {
        cur_sha = Some(sha);
        cur_subj = clean_subject_tokens(subj);
      } else {
        cur_sha = None;
        cur_subj.clear();
      }
      cur_files.clear();
      continue;
    }
    if cur_subj.is_empty() {
      continue;
    }
    if let Some(meta_and_path) = line.strip_prefix(':')
      && let Some((meta, path)) = meta_and_path.split_once('\t')
    {
      let mut parts = meta.split_whitespace();
      let _old_mode = parts.next();
      let _new_mode = parts.next();
      let old_oid = parts.next();
      let new_oid = parts.next();
      // Mode-only (`chmod`) changes share identical blob OIDs and emit no `+++ b/` diff.
      if old_oid.is_some() && old_oid != new_oid {
        cur_files.push(path);
      }
    }
  }
  flush_raw(cur_sha, &mut cur_subj, &mut cur_files, &mut raw_commits);
  if raw_commits.is_empty() {
    return Ok(Vec::new());
  }

  let mut touched_paths: FastSet<&str> = FastSet::default();
  for c in &raw_commits {
    for &p in &c.files {
      touched_paths.insert(p);
    }
  }

  // Pass 2: build `file_defs` in parallel ONLY for git-relative paths actually modified
  // by candidate commits, skipping File/Import/Macro via the flat kind-tag stripe and
  // caching path checks across contiguous per-file node runs (zero String clones).
  let node_count = kg.node_count();
  let nthreads = rayon::current_num_threads().max(1);
  let chunk_size = node_count.div_ceil(nthreads * 4).max(1);
  let chunk_count = node_count.div_ceil(chunk_size);
  let kind_lookup = kg.kind_tag_lookup();
  let file_tag = vorpal_kg::SymbolKind::File.tag();
  let import_tag = vorpal_kg::SymbolKind::Import.tag();
  let macro_tag = vorpal_kg::SymbolKind::Macro.tag();

  let file_defs: FastMap<&str, FastSet<&str>> = (0..chunk_count)
    .into_par_iter()
    .fold(
      || (FastMap::<&str, FastSet<&str>>::default(), String::with_capacity(128)),
      |(mut defs, mut rel_buf), chunk_idx| {
        let lo = chunk_idx * chunk_size;
        let hi = (lo + chunk_size).min(node_count);
        let mut last_path: Option<&str> = None;
        let mut last_git_rel: Option<&str> = None;
        for id in lo as u64..hi as u64 {
          let node = vorpal_kg::NodeId::new(id);
          let skip = match &kind_lookup {
            Some(kl) => match kl.get(id) {
              Some(tag) => tag == file_tag || tag == import_tag || tag == macro_tag,
              None => true,
            },
            None => match kg.node_kind(node) {
              Some(kind) => matches!(
                kind,
                vorpal_kg::SymbolKind::File
                  | vorpal_kg::SymbolKind::Import
                  | vorpal_kg::SymbolKind::Macro
              ),
              None => true,
            },
          };
          if skip {
            continue;
          }
          let Some(path) = kg.node_path(node) else {
            continue;
          };
          let git_rel = if last_path == Some(path) {
            last_git_rel
          } else {
            last_path = Some(path);
            if crate::is_non_code_doc_path(path) {
              last_git_rel = None;
              continue;
            }
            let rel = path
              .strip_prefix(&toplevel_canon)
              .or_else(|| path.strip_prefix(&src_canon))
              .map(|r| r.trim_start_matches('/'))
              .unwrap_or(path);
            let matched = if prefix.is_empty() || rel.starts_with(&prefix) {
              touched_paths.get(rel).copied()
            } else {
              rel_buf.clear();
              rel_buf.push_str(&prefix);
              rel_buf.push('/');
              rel_buf.push_str(rel);
              touched_paths.get(rel_buf.as_str()).copied()
            };
            last_git_rel = matched;
            matched
          };
          let Some(git_rel) = git_rel else {
            continue;
          };
          let Some(name) = kg.node_name(node) else {
            continue;
          };
          if !name.is_empty() {
            defs.entry(git_rel).or_default().insert(name);
          }
        }
        (defs, rel_buf)
      },
    )
    .map(|(defs, _)| defs)
    .reduce(FastMap::default, |mut a, b| {
      for (k, names) in b {
        let slot = a.entry(k).or_default();
        if slot.is_empty() {
          *slot = names;
        } else {
          slot.extend(names);
        }
      }
      a
    });
  if file_defs.is_empty() {
    return Ok(Vec::new());
  }

  // Keep every commit touching at least one indexed source file; `MAX_COMMIT_TEXT_FILES`
  // is enforced against actual emitted `+++ b/` text headers in `diff-tree` below because
  // indexed files with `-diff` attributes appear in `--raw` without emitting text patches.
  let candidates: Vec<RawCommit<'_>> = raw_commits
    .into_iter()
    .filter(|c| c.files.iter().any(|&p| file_defs.contains_key(p)))
    .collect();
  if candidates.is_empty() {
    return Ok(Vec::new());
  }

  // Ensures any spawned `git diff-tree` child is killed and reaped on early error return.
  struct ChildReaper(Option<std::process::Child>);
  impl ChildReaper {
    fn wait(mut self) -> std::io::Result<std::process::ExitStatus> {
      self
        .0
        .take()
        .ok_or_else(|| std::io::Error::other("git diff-tree child already reaped"))?
        .wait()
    }
  }
  impl Drop for ChildReaper {
    fn drop(&mut self) {
      if let Some(mut child) = self.0.take() {
        let _ = child.kill();
        let _ = child.wait();
      }
    }
  }

  // Pass 3: fan out `git diff-tree -U0 -p --stdin` across parallel chunks while preserving
  // exact commit log order and avoiding pipe deadlocks via scoped stdin writer threads.
  type ChunkSymbols = Vec<(usize, Vec<String>)>;
  let diff_chunk_size = candidates.len().div_ceil(nthreads).max(1);
  let chunk_outcomes: Vec<Result<ChunkSymbols, GitFailure>> = candidates
    .par_chunks(diff_chunk_size)
    .map(|chunk| -> Result<ChunkSymbols, GitFailure> {
      let sha_to_idx: FastMap<&str, usize> = chunk
        .iter()
        .enumerate()
        .map(|(i, c)| (c.sha, i))
        .collect();
      let bytes = std::thread::scope(|scope| -> Result<Vec<u8>, GitFailure> {
        let child = verbatim_paths(git_command(git_bin, src).args([
          "diff-tree",
          "--stdin",
          "--format=%x01%H",
          "-r",
          "--diff-filter=M",
          "--unified=0",
          "--no-color",
          "--no-ext-diff",
          "--no-textconv",
          "--no-renames",
          "-p",
        ]))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| GitFailure::spawn("git diff-tree", e))?;
        let mut reaper = ChildReaper(Some(child));
        let missing_pipe =
          |pipe: &str| GitFailure::Failed(format!("git diff-tree missing {pipe} pipe"));
        let mut stdin = reaper
          .0
          .as_mut()
          .and_then(|c| c.stdin.take())
          .ok_or_else(|| missing_pipe("stdin"))?;
        let mut stdout = reaper
          .0
          .as_mut()
          .and_then(|c| c.stdout.take())
          .ok_or_else(|| missing_pipe("stdout"))?;
        let mut stderr = reaper
          .0
          .as_mut()
          .and_then(|c| c.stderr.take())
          .ok_or_else(|| missing_pipe("stderr"))?;
        let stderr_drain = scope.spawn(move || {
          use std::io::Read;
          let mut diagnostics = Vec::new();
          stderr.read_to_end(&mut diagnostics).map(|_| diagnostics)
        });
        scope.spawn(move || {
          use std::io::Write;
          let mut bw = std::io::BufWriter::new(&mut stdin);
          for c in chunk {
            if bw.write_all(c.sha.as_bytes()).is_err() || bw.write_all(b"\n").is_err() {
              break;
            }
          }
          let _ = bw.flush();
        });
        let mut bytes = Vec::new();
        use std::io::Read;
        stdout
          .read_to_end(&mut bytes)
          .map_err(|e| GitFailure::Failed(format!("read git diff-tree stdout: {e}")))?;
        drop(stdout);
        let status = reaper
          .wait()
          .map_err(|e| GitFailure::Failed(format!("wait git diff-tree: {e}")))?;
        let diagnostics = match stderr_drain.join() {
          Ok(Ok(diagnostics)) => diagnostics,
          Ok(Err(e)) => {
            return Err(GitFailure::Failed(format!(
              "read git diff-tree stderr: {e}"
            )));
          }
          Err(_) => {
            return Err(GitFailure::Failed(
              "git diff-tree stderr reader panicked".to_string(),
            ));
          }
        };
        if !status.success() {
          return Err(GitFailure::exited(
            GitStage::Mining,
            "git diff-tree",
            src,
            status,
            &diagnostics,
          ));
        }
        Ok(bytes)
      })?;
      let stdout = String::from_utf8_lossy(&bytes);
      let mut results: Vec<(usize, Vec<String>)> = Vec::new();
      let mut cur_idx: Option<usize> = None;
      let mut commit_files: usize = 0;
      let mut current_defs: Option<&FastSet<&str>> = None;
      let mut commit_symbols: Vec<String> = Vec::new();

      let finish_one = |idx: Option<usize>,
                        files: usize,
                        syms: &mut Vec<String>,
                        out: &mut Vec<(usize, Vec<String>)>| {
        if let Some(i) = idx
          && files <= MAX_COMMIT_TEXT_FILES
          && !syms.is_empty()
        {
          out.push((i, std::mem::take(syms)));
        } else {
          syms.clear();
        }
      };

      for line in stdout.lines() {
        if let Some(sha) = line.strip_prefix('\x01') {
          finish_one(cur_idx, commit_files, &mut commit_symbols, &mut results);
          cur_idx = sha_to_idx.get(sha).copied();
          commit_files = 0;
          current_defs = None;
          continue;
        }
        if cur_idx.is_none() {
          continue;
        }
        if let Some(raw_path) = line.strip_prefix("+++ b/") {
          let path = raw_path.strip_suffix('\t').unwrap_or(raw_path);
          commit_files += 1;
          current_defs = if commit_files <= MAX_COMMIT_TEXT_FILES {
            file_defs.get(path)
          } else {
            None
          };
          continue;
        }
        if commit_files > MAX_COMMIT_TEXT_FILES {
          continue;
        }
        if line.starts_with("@@ ")
          && let Some(defs) = current_defs
          && let Some(after_second) =
            line.get(3..).and_then(|rest| rest.find("@@").map(|at| &rest[at + 2..]))
          && let Some(sym) = extract_hunk_symbol(after_second)
          && defs.contains(sym)
          && !commit_symbols.iter().any(|s| s == sym)
        {
          commit_symbols.push(sym.to_string());
        }
      }
      finish_one(cur_idx, commit_files, &mut commit_symbols, &mut results);
      Ok(results)
    })
    .collect();
  let per_chunk_symbols = merge_chunk_results(chunk_outcomes)?;

  // Pass 4: emit pairs in exact original commit-log order up to `MAX_COMMIT_TEXT_PAIRS`.
  let mut out: Vec<(String, String)> = Vec::new();
  let mut uniq_sym_toks: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
  for (chunk, chunk_syms) in candidates.chunks(diff_chunk_size).zip(per_chunk_symbols) {
    for (local_idx, syms) in chunk_syms {
      if out.len() >= MAX_COMMIT_TEXT_PAIRS {
        return Ok(out);
      }
      let subj = &chunk[local_idx].subject_tokens;
      if subj.is_empty() || syms.is_empty() {
        continue;
      }
      uniq_sym_toks.clear();
      for sym in &syms {
        for dt in vorpal_ann::tokenize(sym) {
          if dt.len() >= 2 {
            uniq_sym_toks.insert(dt);
          }
        }
      }
      for st in subj {
        for dt in &uniq_sym_toks {
          if st != dt {
            out.push((st.clone(), dt.clone()));
            if out.len() >= MAX_COMMIT_TEXT_PAIRS {
              return Ok(out);
            }
          }
        }
      }
    }
  }
  Ok(out)
}

#[cfg(test)]
mod commit_text_tests {
  use super::*;

  #[test]
  fn extracts_hunk_symbols_and_cleans_subjects() {
    assert_eq!(extract_hunk_symbol(" pub fn alloc_skb(size: usize) -> u32 {"), Some("alloc_skb"));
    assert_eq!(extract_hunk_symbol(" def merge_runs(a, b):"), Some("merge_runs"));
    let toks = clean_subject_tokens("net: fix socket leak (#4212) deadbeef123");
    assert!(toks.contains(&"net".to_string()));
    assert!(toks.contains(&"fix".to_string()));
    assert!(toks.contains(&"socket".to_string()));
    assert!(toks.contains(&"leak".to_string()));
    assert!(!toks.iter().any(|t| t == "4212" || t == "deadbeef123"));
  }

  /// Independent serial oracle mirroring the original single-process `git log -U0` pass.
  fn serial_git_log_oracle(src: &Path, kg: &vorpal_kg::Kg) -> Vec<(String, String)> {
    let Ok(toplevel) = git_output(src, &["rev-parse", "--show-toplevel"]) else {
      return Vec::new();
    };
    let toplevel_canon = Path::new(toplevel.trim())
      .canonicalize()
      .map(|p| p.to_string_lossy().into_owned())
      .unwrap_or_else(|_| toplevel.trim().to_string());
    let src_canon = src
      .canonicalize()
      .map(|p| p.to_string_lossy().into_owned())
      .unwrap_or_default();
    let prefix = src_canon
      .strip_prefix(&toplevel_canon)
      .map(|rest| rest.trim_start_matches('/').to_string())
      .unwrap_or_default();
    let mut file_defs: HashMap<String, HashSet<String>> = HashMap::new();
    for id in 0..kg.node_count() as u64 {
      let Some(view) = kg.node(vorpal_kg::NodeId::new(id)) else {
        continue;
      };
      if matches!(
        view.kind,
        vorpal_kg::SymbolKind::File | vorpal_kg::SymbolKind::Import | vorpal_kg::SymbolKind::Macro
      ) || view.name.is_empty()
        || crate::is_non_code_doc_path(view.path)
      {
        continue;
      }
      let rel = view
        .path
        .strip_prefix(&toplevel_canon)
        .or_else(|| view.path.strip_prefix(&src_canon))
        .map(|r| r.trim_start_matches('/'))
        .unwrap_or(view.path);
      let git_rel = if prefix.is_empty() || rel.starts_with(&prefix) {
        rel.to_string()
      } else {
        format!("{prefix}/{rel}")
      };
      file_defs.entry(git_rel).or_default().insert(view.name.to_string());
    }
    let limit = COMMIT_TEXT_LIMIT.to_string();
    let Ok(stdout) = git_output(
      src,
      &[
        "log",
        "--no-merges",
        "--format=%x01%s",
        "--diff-filter=M",
        "--unified=0",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "-n",
        &limit,
      ],
    ) else {
      return Vec::new();
    };
    let mut out = Vec::new();
    let mut subject_tokens = Vec::new();
    let mut commit_files = 0usize;
    let mut current_file: Option<String> = None;
    let mut commit_symbols: Vec<String> = Vec::new();
    let flush = |subj: &[String], syms: &[String], out: &mut Vec<(String, String)>| {
      if subj.is_empty() || syms.is_empty() {
        return;
      }
      let mut uniq = std::collections::BTreeSet::new();
      for sym in syms {
        for dt in vorpal_ann::tokenize(sym) {
          if dt.len() >= 2 {
            uniq.insert(dt);
          }
        }
      }
      for st in subj {
        for dt in &uniq {
          if st != dt {
            out.push((st.clone(), dt.clone()));
            if out.len() >= MAX_COMMIT_TEXT_PAIRS {
              return;
            }
          }
        }
      }
    };
    for line in stdout.lines() {
      if out.len() >= MAX_COMMIT_TEXT_PAIRS {
        break;
      }
      if let Some(subj) = line.strip_prefix('\x01') {
        if commit_files <= MAX_COMMIT_TEXT_FILES {
          flush(&subject_tokens, &commit_symbols, &mut out);
        }
        subject_tokens = clean_subject_tokens(subj);
        commit_files = 0;
        current_file = None;
        commit_symbols.clear();
        continue;
      }
      if let Some(path) = line.strip_prefix("+++ b/") {
        commit_files += 1;
        current_file = (commit_files <= MAX_COMMIT_TEXT_FILES).then(|| path.to_string());
        continue;
      }
      if commit_files > MAX_COMMIT_TEXT_FILES {
        continue;
      }
      if line.starts_with("@@ ")
        && let Some(after_second) =
          line.get(3..).and_then(|rest| rest.find("@@").map(|at| &rest[at + 2..]))
        && let Some(sym) = extract_hunk_symbol(after_second)
        && let Some(ref file) = current_file
        && file_defs.get(file).is_some_and(|defs| defs.contains(sym))
        && !commit_symbols.iter().any(|s| s == sym)
      {
        commit_symbols.push(sym.to_string());
      }
    }
    if out.len() < MAX_COMMIT_TEXT_PAIRS && commit_files <= MAX_COMMIT_TEXT_FILES {
      flush(&subject_tokens, &commit_symbols, &mut out);
    }
    out
  }

  #[test]
  fn commit_symbol_pairs_matches_serial_git_log_oracle_and_is_thread_invariant() {
    let base = std::env::temp_dir().join(format!("vorpal-cochange-parity-{}", std::process::id()));
    let repo = base.join("repo");
    let out = base.join("index");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&repo).unwrap();

    let git = |args: &[&str]| {
      let status = Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args(args)
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .status()
        .expect("git runs");
      assert!(status.success(), "git {args:?} failed");
    };
    git(&["init", "-q"]);

    // Initial commit with 6 Rust source files + 5 `-diff` generated Rust files + 2 binary blobs.
    for i in 0..6 {
      std::fs::write(
        repo.join(format!("m{i}.rs")),
        format!(
          "pub fn alpha_handler_{i}(x: u32) -> u32 {{\n  let a = x + 1;\n  let b = a + 2;\n  b\n}}\n"
        ),
      )
      .unwrap();
    }
    for i in 0..5 {
      std::fs::write(
        repo.join(format!("gen{i}.rs")),
        format!(
          "pub fn generated_stub_{i}(x: u32) -> u32 {{\n  let a = x + 1;\n  let b = a + 2;\n  b\n}}\n"
        ),
      )
      .unwrap();
    }
    std::fs::write(repo.join(".gitattributes"), "gen*.rs -diff\n").unwrap();
    std::fs::write(repo.join("img1.bin"), [0u8, 1, 2, 3, 0, 255]).unwrap();
    std::fs::write(repo.join("img2.bin"), [9u8, 0, 8, 7, 0, 254]).unwrap();
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "init: seed modules"]);

    // Commit 1: focused 2-file fix.
    std::fs::write(
      repo.join("m0.rs"),
      "pub fn alpha_handler_0(x: u32) -> u32 {\n  let a = x + 10;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    std::fs::write(
      repo.join("m1.rs"),
      "pub fn alpha_handler_1(x: u32) -> u32 {\n  let a = x + 11;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    git(&["commit", "-q", "-am", "net: fix packet timeout leak"]);

    // Commit 2: bulk 6-file sweep (must be skipped because > MAX_COMMIT_TEXT_FILES = 5).
    for i in 0..6 {
      std::fs::write(
        repo.join(format!("m{i}.rs")),
        format!(
          "pub fn alpha_handler_{i}(x: u32) -> u32 {{\n  let a = x + 20;\n  let b = a + 2;\n  b\n}}\n"
        ),
      )
      .unwrap();
    }
    git(&["commit", "-q", "-am", "chore: bulk reformat sweep"]);

    // Commit 3: 5 text source files + 2 binary files (7 raw files, 5 `+++ b/` headers -> MUST KEEP!).
    for i in 0..5 {
      std::fs::write(
        repo.join(format!("m{i}.rs")),
        format!(
          "pub fn alpha_handler_{i}(x: u32) -> u32 {{\n  let a = x + 30;\n  let b = a + 2;\n  b\n}}\n"
        ),
      )
      .unwrap();
    }
    std::fs::write(repo.join("img1.bin"), [0u8, 4, 5, 6, 0, 255]).unwrap();
    std::fs::write(repo.join("img2.bin"), [9u8, 0, 1, 2, 0, 254]).unwrap();
    git(&["commit", "-q", "-am", "vm: tighten boundary guard"]);

    // Commit 4: single-file commit.
    std::fs::write(
      repo.join("m2.rs"),
      "pub fn alpha_handler_2(x: u32) -> u32 {\n  let a = x + 40;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    git(&["commit", "-q", "-am", "sched: avoid deadlock stall"]);

    // Commit 5: 1 text Rust file + 5 `-diff` indexed Rust files (6 raw indexed files,
    // 1 emitted `+++ b/` header -> MUST KEEP!).
    std::fs::write(
      repo.join("m3.rs"),
      "pub fn alpha_handler_3(x: u32) -> u32 {\n  let a = x + 50;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    for i in 0..5 {
      std::fs::write(
        repo.join(format!("gen{i}.rs")),
        format!(
          "pub fn generated_stub_{i}(x: u32) -> u32 {{\n  let a = x + 50;\n  let b = a + 2;\n  b\n}}\n"
        ),
      )
      .unwrap();
    }
    git(&["commit", "-q", "-am", "tls: prevent handshake stall"]);

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&repo, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = vorpal_kg::Kg::load(&gen_dir).unwrap();

    let expected = serial_git_log_oracle(&repo, &kg);
    assert!(!expected.is_empty(), "fixture should produce non-empty commit-symbol pairs");
    let got_multi = commit_symbol_pairs_checked(&repo, &kg).expect("multi-thread commit mining");
    let got_single = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| commit_symbol_pairs_checked(&repo, &kg))
      .expect("single-thread commit mining");
    assert_eq!(got_multi, expected, "parallel diff-tree must match serial git log -U0 identically");
    assert_eq!(got_single, expected, "1-thread diff-tree must match serial git log -U0 identically");
    // Confirm the bulk 6-file commit was skipped while the 5-text+2-binary and 1-text+5-`-diff` commits survived.
    assert!(got_multi.iter().any(|(s, _)| s == "tighten"));
    assert!(got_multi.iter().any(|(s, _)| s == "handshake"));
    assert!(!got_multi.iter().any(|(s, _)| s == "reformat"));
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn commit_symbol_pairs_strips_trailing_tab_on_paths_with_spaces() {
    let base = std::env::temp_dir().join(format!(
      "vorpal-cochange-spaces-{}",
      std::process::id()
    ));
    let repo = base.join("repo");
    let out = base.join("index");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&repo).unwrap();

    let git = |args: &[&str]| {
      let status = Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args(args)
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .status()
        .expect("git runs");
      assert!(status.success(), "git {args:?} failed");
    };
    git(&["init", "-q"]);
    let spaced = repo.join("hand written.rs");
    std::fs::write(
      &spaced,
      "pub fn handshake_recovery(x: u32) -> u32 {\n  let a = x + 1;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "init: seed spaced file"]);

    std::fs::write(
      &spaced,
      "pub fn handshake_recovery(x: u32) -> u32 {\n  let a = x + 99;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    git(&["commit", "-q", "-am", "tls: repair stalled socket"]);

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&repo, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = vorpal_kg::Kg::load(&gen_dir).unwrap();

    let pairs = commit_symbol_pairs_checked(&repo, &kg).expect("spaced-path mining succeeds");
    assert!(
      pairs.contains(&("repair".to_string(), "handshake".to_string())),
      "expected (repair, handshake) from 'hand written.rs', got: {pairs:?}"
    );
    assert!(
      pairs.contains(&("stalled".to_string(), "recovery".to_string())),
      "expected (stalled, recovery) from 'hand written.rs', got: {pairs:?}"
    );
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn commit_symbol_pairs_distinguishes_absent_history_from_git_failures() {
    let base = std::env::temp_dir().join(format!(
      "vorpal-cochange-errors-{}",
      std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // Case 1: non-git directory -> Ok(empty).
    let nongit = base.join("nongit");
    let nongit_idx = base.join("nongit-idx");
    std::fs::create_dir_all(&nongit).unwrap();
    std::fs::write(
      nongit.join("lib.rs"),
      "pub fn orphan_fn(x: u32) -> u32 { x + 1 }\n",
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&nongit, &nongit_idx).unwrap();
    let nongit_kg = vorpal_kg::Kg::load(&vorpal_kg::resolve_index_dir(&nongit_idx)).unwrap();
    assert_eq!(
      commit_symbol_pairs_checked(&nongit, &nongit_kg),
      Ok(Vec::new()),
      "non-git directory must return Ok(empty)"
    );

    // Case 2: empty git repo with unborn HEAD -> Ok(empty).
    let empty_git = base.join("empty-git");
    let empty_idx = base.join("empty-idx");
    std::fs::create_dir_all(&empty_git).unwrap();
    let init_status = Command::new("git")
      .arg("-C")
      .arg(&empty_git)
      .args(["init", "-q"])
      .status()
      .expect("git init");
    assert!(init_status.success());
    std::fs::write(
      empty_git.join("lib.rs"),
      "pub fn unborn_fn(x: u32) -> u32 { x + 1 }\n",
    )
    .unwrap();
    crate::build_index(&empty_git, &empty_idx).unwrap();
    let empty_kg = vorpal_kg::Kg::load(&vorpal_kg::resolve_index_dir(&empty_idx)).unwrap();
    assert_eq!(
      commit_symbol_pairs_checked(&empty_git, &empty_kg),
      Ok(Vec::new()),
      "git repo with zero commits must return Ok(empty)"
    );

    // Case 3: real git repo with transient diff-tree / log failure -> Err, healthy -> Ok.
    #[cfg(unix)]
    {
      use std::os::unix::fs::PermissionsExt;
      let repo = base.join("repo");
      let repo_idx = base.join("repo-idx");
      std::fs::create_dir_all(&repo).unwrap();
      let git = |args: &[&str]| {
        let status = Command::new("git")
          .arg("-C")
          .arg(&repo)
          .args(args)
          .env("GIT_AUTHOR_NAME", "test")
          .env("GIT_AUTHOR_EMAIL", "test@example.com")
          .env("GIT_COMMITTER_NAME", "test")
          .env("GIT_COMMITTER_EMAIL", "test@example.com")
          .status()
          .expect("git runs");
        assert!(status.success(), "git {args:?} failed");
      };
      git(&["init", "-q"]);
      std::fs::write(
        repo.join("mod.rs"),
        "pub fn retry_probe(x: u32) -> u32 {\n  let a = x + 1;\n  let b = a + 2;\n  b\n}\n",
      )
      .unwrap();
      git(&["add", "."]);
      git(&["commit", "-q", "-m", "init: seed"]);
      std::fs::write(
        repo.join("mod.rs"),
        "pub fn retry_probe(x: u32) -> u32 {\n  let a = x + 5;\n  let b = a + 2;\n  b\n}\n",
      )
      .unwrap();
      git(&["commit", "-q", "-am", "net: avoid packet drop"]);
      crate::build_index(&repo, &repo_idx).unwrap();
      let kg = vorpal_kg::Kg::load(&vorpal_kg::resolve_index_dir(&repo_idx)).unwrap();

      let fail_diff_tree = base.join("git-fail-diff-tree.sh");
      std::fs::write(
        &fail_diff_tree,
        "#!/bin/sh\nif [ \"$3\" = diff-tree ]; then exit 75; fi\nexec git \"$@\"\n",
      )
      .unwrap();
      std::fs::set_permissions(&fail_diff_tree, std::fs::Permissions::from_mode(0o755)).unwrap();
      assert!(
        commit_symbol_pairs_with_git(fail_diff_tree.as_os_str(), &repo, &kg).is_err(),
        "transient git diff-tree failure must return Err"
      );

      let fail_log = base.join("git-fail-log.sh");
      std::fs::write(
        &fail_log,
        "#!/bin/sh\nif [ \"$3\" = log ]; then exit 75; fi\nexec git \"$@\"\n",
      )
      .unwrap();
      std::fs::set_permissions(&fail_log, std::fs::Permissions::from_mode(0o755)).unwrap();
      assert!(
        commit_symbol_pairs_with_git(fail_log.as_os_str(), &repo, &kg).is_err(),
        "transient git log failure must return Err"
      );

      let healthy = commit_symbol_pairs_checked(&repo, &kg).expect("healthy retry succeeds");
      assert!(healthy.contains(&("packet".to_string(), "retry".to_string())));
    }

    let _ = std::fs::remove_dir_all(&base);
  }

  struct Scratch(std::path::PathBuf);

  impl Scratch {
    fn new(tag: &str) -> Self {
      let dir = std::env::temp_dir().join(format!("vorpal-cochange-{tag}-{}", std::process::id()));
      let _ = std::fs::remove_dir_all(&dir);
      std::fs::create_dir_all(&dir).unwrap();
      Self(dir)
    }
  }

  impl Drop for Scratch {
    fn drop(&mut self) {
      let _ = std::fs::remove_dir_all(&self.0);
    }
  }

  fn run_git(repo: &Path, args: &[&str]) -> std::process::Output {
    Command::new("git")
      .arg("-C")
      .arg(repo)
      .args(args)
      .env("GIT_AUTHOR_NAME", "test")
      .env("GIT_AUTHOR_EMAIL", "test@example.com")
      .env("GIT_COMMITTER_NAME", "test")
      .env("GIT_COMMITTER_EMAIL", "test@example.com")
      .env("LC_ALL", "C")
      .output()
      .expect("git runs")
  }

  fn git_ok(repo: &Path, args: &[&str]) {
    let out = run_git(repo, args);
    assert!(
      out.status.success(),
      "git {args:?} failed: {}",
      String::from_utf8_lossy(&out.stderr)
    );
  }

  /// A repository whose `file` gains a hunk inside `handshake_recovery` in a commit titled
  /// "tls: repair stalled socket".
  fn seed_handshake_repo(repo: &Path, file: &str) {
    std::fs::create_dir_all(repo).unwrap();
    git_ok(repo, &["init", "-q"]);
    let path = repo.join(file);
    std::fs::write(
      &path,
      "pub fn handshake_recovery(x: u32) -> u32 {\n  let a = x + 1;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    git_ok(repo, &["add", "."]);
    git_ok(repo, &["commit", "-q", "-m", "init: seed"]);
    std::fs::write(
      &path,
      "pub fn handshake_recovery(x: u32) -> u32 {\n  let a = x + 99;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    git_ok(repo, &["commit", "-q", "-am", "tls: repair stalled socket"]);
  }

  fn indexed_kg(src: &Path, out: &Path) -> vorpal_kg::Kg {
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(src, out).unwrap();
    vorpal_kg::Kg::load(&vorpal_kg::resolve_index_dir(out)).unwrap()
  }

  #[cfg(unix)]
  fn git_shim(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let shim = dir.join(name);
    std::fs::write(&shim, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
    shim
  }

  #[test]
  fn commit_symbol_pairs_mines_non_ascii_paths_git_would_quote() {
    let scratch = Scratch::new("quoted");
    let mine = |label: &str, file: &str| {
      let repo = scratch.0.join(label);
      seed_handshake_repo(&repo, file);
      git_ok(&repo, &["config", "core.quotePath", "true"]);
      let kg = indexed_kg(&repo, &scratch.0.join(format!("{label}-index")));
      (
        repo.clone(),
        commit_symbol_pairs_checked(&repo, &kg).expect("mining succeeds"),
      )
    };
    let (_, ascii) = mine("ascii", "cafe client.rs");
    let (accented_repo, accented) = mine("accented", "caf\u{e9} client.rs");
    let plain_log = run_git(&accented_repo, &["log", "--raw", "--format=", "-n", "1"]);
    assert!(
      String::from_utf8_lossy(&plain_log.stdout).contains("\"caf\\303\\251 client.rs\""),
      "precondition: git's own log quotes the accented path"
    );

    assert!(ascii.contains(&("repair".to_string(), "handshake".to_string())));
    assert!(ascii.contains(&("stalled".to_string(), "recovery".to_string())));
    assert_eq!(
      accented, ascii,
      "an accented filename must mine like its ASCII spelling"
    );
  }

  #[cfg(unix)]
  #[test]
  fn commit_symbol_pairs_classifies_non_git_trees_under_any_caller_locale() {
    let scratch = Scratch::new("locale");
    let nongit = scratch.0.join("nongit");
    std::fs::create_dir_all(&nongit).unwrap();
    let localized = git_shim(
      &scratch.0,
      "git-de",
      "if [ \"$LC_ALL\" != C ] || [ -n \"$LANGUAGE\" ]; then\n  echo 'fatal: Kein Git-Repository (oder irgendeines der Elternverzeichnisse): .git' >&2\n  exit 128\nfi\nexec git \"$@\"",
    );
    let kg = vorpal_kg::KgWriter::new().seal();

    assert_eq!(
      commit_symbol_pairs_with_git(localized.as_os_str(), &nongit, &kg),
      Ok(Vec::new()),
      "a non-git tree must mine nothing whatever language git would speak"
    );
  }

  #[cfg(unix)]
  #[test]
  fn commit_symbol_pairs_fails_closed_on_unreachable_configured_repository() {
    let scratch = Scratch::new("configured");
    let kg = vorpal_kg::KgWriter::new().seal();
    let gitfile_tree = scratch.0.join("gitfile");
    std::fs::create_dir_all(&gitfile_tree).unwrap();
    std::fs::write(
      gitfile_tree.join(".git"),
      format!("gitdir: {}\n", scratch.0.join("offline-admin").display()),
    )
    .unwrap();
    let plain_tree = scratch.0.join("plain");
    std::fs::create_dir_all(&plain_tree).unwrap();
    let git_dir_env = git_shim(
      &scratch.0,
      "git-dir-env",
      &format!(
        "GIT_DIR='{}' exec git \"$@\"",
        scratch.0.join("offline-git-dir").display()
      ),
    );

    assert!(
      commit_symbol_pairs_checked(&gitfile_tree, &kg).is_err(),
      "a .git gitfile naming unreachable storage must fail closed"
    );
    assert!(
      commit_symbol_pairs_with_git(git_dir_env.as_os_str(), &plain_tree, &kg).is_err(),
      "an unreachable GIT_DIR must fail closed"
    );
    assert_eq!(
      commit_symbol_pairs_checked(&plain_tree, &kg),
      Ok(Vec::new()),
      "control: the same tree without repository configuration is plainly non-git"
    );
  }

  #[cfg(unix)]
  #[test]
  fn commit_symbol_pairs_treats_refused_repository_owner_as_unavailable() {
    let scratch = Scratch::new("owner");
    let repo = scratch.0.join("repo");
    seed_handshake_repo(&repo, "net.rs");
    let kg = indexed_kg(&repo, &scratch.0.join("index"));
    let foreign_owner = git_shim(
      &scratch.0,
      "git-foreign-owner",
      "unset GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT; GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TEST_ASSUME_DIFFERENT_OWNER=1 exec git \"$@\"",
    );
    let refused = Command::new(&foreign_owner)
      .arg("-C")
      .arg(&repo)
      .args(["rev-parse", "--show-toplevel"])
      .env("LC_ALL", "C")
      .output()
      .unwrap();
    assert!(
      String::from_utf8_lossy(&refused.stderr).contains("detected dubious ownership"),
      "precondition: this git refuses the repository's owner"
    );

    assert_eq!(
      commit_symbol_pairs_with_git(foreign_owner.as_os_str(), &repo, &kg),
      Ok(Vec::new())
    );
    assert!(
      !commit_symbol_pairs_checked(&repo, &kg)
        .expect("control: the owner's own git mines")
        .is_empty()
    );
  }

  #[test]
  fn commit_symbol_pairs_treats_unreachable_promisor_remote_as_unavailable() {
    let scratch = Scratch::new("promisor");
    let origin = scratch.0.join("origin");
    seed_handshake_repo(&origin, "net.rs");
    git_ok(&origin, &["config", "uploadpack.allowFilter", "true"]);
    git_ok(&origin, &["config", "uploadpack.allowAnySHA1InWant", "true"]);
    let clone = scratch.0.join("clone");
    let url = format!("file://{}", origin.display());
    let cloned = Command::new("git")
      .args(["clone", "-q", "--filter=blob:none", &url])
      .arg(&clone)
      .output()
      .unwrap();
    assert!(cloned.status.success(), "blobless clone");
    std::fs::rename(&origin, scratch.0.join("origin-offline")).unwrap();
    let kg = indexed_kg(&clone, &scratch.0.join("index"));
    let offline = run_git(&clone, &["log", "-p", "-n", "2"]);
    assert!(
      !offline.status.success()
        && String::from_utf8_lossy(&offline.stderr).contains("from promisor remote"),
      "precondition: historical blobs are only on the unreachable promisor"
    );

    assert_eq!(commit_symbol_pairs_checked(&clone, &kg), Ok(Vec::new()));
  }

  #[cfg(unix)]
  #[test]
  fn commit_symbol_pairs_fails_closed_on_post_discovery_not_a_repo() {
    let scratch = Scratch::new("post-discovery");
    let repo = scratch.0.join("repo");
    let sub = repo.join("src");
    std::fs::create_dir_all(&sub).unwrap();
    seed_handshake_repo(&repo, "src/net.rs");
    let kg = indexed_kg(&sub, &scratch.0.join("index"));

    for (label, target_step) in [
      ("rev-parse-head", "rev-parse"),
      ("log", "log"),
      ("diff-tree", "diff-tree"),
    ] {
      let body = if target_step == "rev-parse" {
        "if [ \"$3\" = rev-parse ] && [ \"$4\" = --verify ]; then\n  echo 'fatal: not a git repository (or any of the parent directories): .git' >&2\n  exit 128\nfi\nexec git \"$@\""
      } else {
        &format!(
          "if [ \"$3\" = {target_step} ]; then\n  echo 'fatal: not a git repository (or any of the parent directories): .git' >&2\n  exit 128\nfi\nexec git \"$@\""
        )
      };
      let shim = git_shim(&scratch.0, &format!("git-fail-{label}.sh"), body);
      assert!(
        commit_symbol_pairs_with_git(shim.as_os_str(), &sub, &kg).is_err(),
        "post-discovery {label} failure must fail closed even when emitting not-a-git-repository"
      );
    }
  }

  #[cfg(unix)]
  #[test]
  fn commit_symbol_pairs_fails_closed_on_broken_ancestor_dotgit() {
    use std::os::unix::fs::PermissionsExt;
    struct RestoreMode(std::path::PathBuf);
    impl Drop for RestoreMode {
      fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
      }
    }

    let scratch = Scratch::new("broken-ancestor");

    // 1. Dangling .git symlink at repo root while src is repo/src
    {
      let repo = scratch.0.join("dangling");
      let sub = repo.join("src");
      std::fs::create_dir_all(&sub).unwrap();
      seed_handshake_repo(&repo, "src/net.rs");
      let kg = indexed_kg(&repo, &scratch.0.join("idx-dangling"));
      std::fs::remove_dir_all(repo.join(".git")).unwrap();
      std::os::unix::fs::symlink(scratch.0.join("missing.git"), repo.join(".git")).unwrap();
      assert!(
        commit_symbol_pairs_checked(&sub, &kg).is_err(),
        "dangling ancestor .git symlink must fail closed"
      );
    }

    // 2. Unreadable (chmod 000) .git directory at repo root while src is repo/src
    //    (skip under uid 0 / root containers where DAC_OVERRIDE bypasses mode 000)
    let is_root = Command::new("id")
      .arg("-u")
      .output()
      .ok()
      .is_some_and(|out| out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "0");
    if !is_root {
      let repo = scratch.0.join("chmod0");
      let sub = repo.join("src");
      std::fs::create_dir_all(&sub).unwrap();
      seed_handshake_repo(&repo, "src/net.rs");
      let kg = indexed_kg(&repo, &scratch.0.join("idx-chmod0"));
      let dotgit = repo.join(".git");
      let _guard = RestoreMode(dotgit.clone());
      std::fs::set_permissions(&dotgit, std::fs::Permissions::from_mode(0o000)).unwrap();
      assert!(
        commit_symbol_pairs_checked(&sub, &kg).is_err(),
        "unreadable ancestor .git directory must fail closed"
      );
    }

    // 3. Empty/corrupt .git directory at repo root while src is repo/src
    {
      let repo = scratch.0.join("empty-git");
      let sub = repo.join("src");
      std::fs::create_dir_all(&sub).unwrap();
      seed_handshake_repo(&repo, "src/net.rs");
      let kg = indexed_kg(&repo, &scratch.0.join("idx-empty-git"));
      std::fs::remove_dir_all(repo.join(".git")).unwrap();
      std::fs::create_dir_all(repo.join(".git")).unwrap();
      assert!(
        commit_symbol_pairs_checked(&sub, &kg).is_err(),
        "empty ancestor .git directory must fail closed"
      );
    }
  }

  #[cfg(unix)]
  #[test]
  fn commit_symbol_pairs_handles_capitalized_not_a_repo_and_unsafe_repository() {
    let scratch = Scratch::new("legacy-wording");
    let nongit = scratch.0.join("nongit");
    std::fs::create_dir_all(&nongit).unwrap();
    let kg_empty = vorpal_kg::KgWriter::new().seal();
    let cap_shim = git_shim(
      &scratch.0,
      "git-capitalized.sh",
      "echo 'fatal: Not a git repository (or any of the parent directories): .git' >&2\nexit 128",
    );
    assert_eq!(
      commit_symbol_pairs_with_git(cap_shim.as_os_str(), &nongit, &kg_empty),
      Ok(Vec::new()),
      "capitalized git <= 2.16 non-repo message must classify as Unavailable"
    );

    let repo = scratch.0.join("repo");
    seed_handshake_repo(&repo, "net.rs");
    let kg = indexed_kg(&repo, &scratch.0.join("index"));
    let unsafe_shim = git_shim(
      &scratch.0,
      "git-unsafe-repo.sh",
      "echo \"fatal: unsafe repository ('/repo' is owned by someone else)\" >&2\nexit 128",
    );
    assert_eq!(
      commit_symbol_pairs_with_git(unsafe_shim.as_os_str(), &repo, &kg),
      Ok(Vec::new()),
      "git 2.30.3-2.37.0 unsafe repository owner message must classify as Unavailable"
    );
  }

  #[cfg(unix)]
  #[test]
  fn commit_symbol_pairs_parallel_diff_tree_failed_beats_unavailable() {
    let scratch = Scratch::new("parallel-precedence");
    let repo = scratch.0.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    git_ok(&repo, &["init", "-q"]);
    let file = repo.join("net.rs");
    std::fs::write(
      &file,
      "pub fn handshake_recovery(x: u32) -> u32 {\n  let a = x + 1;\n  let b = a + 2;\n  b\n}\n",
    )
    .unwrap();
    git_ok(&repo, &["add", "."]);
    git_ok(&repo, &["commit", "-q", "-m", "init: seed"]);
    for n in 1..=4u32 {
      std::fs::write(
        &file,
        format!(
          "pub fn handshake_recovery(x: u32) -> u32 {{\n  let a = x + {};\n  let b = a + 2;\n  b\n}}\n",
          n * 10
        ),
      )
      .unwrap();
      git_ok(&repo, &["commit", "-q", "-am", &format!("tls: repair socket step{n}")]);
    }
    let head_sha = String::from_utf8_lossy(&run_git(&repo, &["rev-parse", "HEAD"]).stdout)
      .trim()
      .to_string();
    let older_sha = String::from_utf8_lossy(&run_git(&repo, &["rev-parse", "HEAD~3"]).stdout)
      .trim()
      .to_string();
    let kg = indexed_kg(&repo, &scratch.0.join("index"));

    // Test both assignments: chunk 0 = Unavailable & chunk 1 = Failed, and vice versa.
    for (label, soft_sha, hard_sha) in [
      ("soft-first-chunk", head_sha.as_str(), older_sha.as_str()),
      ("hard-first-chunk", older_sha.as_str(), head_sha.as_str()),
    ] {
      let events = scratch.0.join(format!("events-{label}.log"));
      let shim = git_shim(
        &scratch.0,
        &format!("git-{label}.sh"),
        &format!(
          "if [ \"$3\" = diff-tree ]; then\n\
             input=$(cat)\n\
             case \"$input\" in\n\
               *{soft_sha}*) echo soft >> '{}'; echo 'fatal: could not fetch object from promisor remote' >&2; exit 128 ;;\n\
               *{hard_sha}*) echo hard >> '{}'; echo 'temporary I/O failure' >&2; exit 75 ;;\n\
             esac\n\
           fi\n\
           exec git \"$@\"",
          events.display(),
          events.display()
        ),
      );
      let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
      let res = pool.install(|| commit_symbol_pairs_with_git(shim.as_os_str(), &repo, &kg));
      let err = res.expect_err(&format!(
        "{label}: Failed chunk must always beat Unavailable chunk regardless of chunk/completion order"
      ));
      assert!(
        err.contains("temporary I/O failure"),
        "{label}: expected hard failure message, got: {err}"
      );
      let seen = std::fs::read_to_string(&events).unwrap_or_default();
      assert!(
        seen.contains("soft") && seen.contains("hard"),
        "{label}: expected both chunks to run, got events: {seen:?}"
      );
    }
  }

  #[test]
  fn merge_chunk_results_prefers_failed_over_unavailable_deterministically() {
    let soft_then_hard: Result<Vec<usize>, GitFailure> = merge_chunk_results(vec![
      Ok(1),
      Err(GitFailure::Unavailable("promisor remote unreachable")),
      Err(GitFailure::Failed("first hard".to_string())),
      Err(GitFailure::Failed("second hard".to_string())),
    ]);
    assert_eq!(soft_then_hard, Err(GitFailure::Failed("first hard".to_string())));

    let hard_then_soft: Result<Vec<usize>, GitFailure> = merge_chunk_results(vec![
      Err(GitFailure::Failed("first hard".to_string())),
      Err(GitFailure::Unavailable("promisor remote unreachable")),
    ]);
    assert_eq!(hard_then_soft, Err(GitFailure::Failed("first hard".to_string())));

    let only_soft: Result<Vec<usize>, GitFailure> = merge_chunk_results(vec![
      Ok(1),
      Err(GitFailure::Unavailable("promisor remote unreachable")),
      Ok(2),
    ]);
    assert_eq!(
      only_soft,
      Err(GitFailure::Unavailable("promisor remote unreachable"))
    );

    let all_ok: Result<Vec<usize>, GitFailure> = merge_chunk_results(vec![Ok(1), Ok(2)]);
    assert_eq!(all_ok, Ok(vec![1, 2]));
  }

  #[test]
  fn verbatim_paths_parses_git_config_count_strictly() {
    assert_eq!(next_git_config_index(None), Some((0, 1)));
    assert_eq!(next_git_config_index(Some(OsStr::new(""))), Some((0, 1)));
    assert_eq!(next_git_config_index(Some(OsStr::new("0"))), Some((0, 1)));
    assert_eq!(next_git_config_index(Some(OsStr::new("2"))), Some((2, 3)));
    let max_valid = (i32::MAX as usize - 1).to_string();
    assert_eq!(
      next_git_config_index(Some(OsStr::new(&max_valid))),
      Some((i32::MAX as usize - 1, i32::MAX as usize))
    );

    let i32_max = (i32::MAX as usize).to_string();
    let usize_max = usize::MAX.to_string();
    for malformed in [
      "   ",
      "1 ",
      " 1",
      "-0",
      "+0",
      "-1",
      "+1",
      "abc",
      i32_max.as_str(),
      usize_max.as_str(),
    ] {
      assert_eq!(
        next_git_config_index(Some(OsStr::new(malformed))),
        None,
        "GIT_CONFIG_COUNT={malformed:?} must be left untouched"
      );
      let mut cmd = Command::new("git");
      verbatim_paths_from(&mut cmd, Some(OsStr::new(malformed)));
      let envs: Vec<_> = cmd.get_envs().collect();
      assert!(
        envs.is_empty(),
        "malformed GIT_CONFIG_COUNT={malformed:?} must leave Command env untouched, got: {envs:?}"
      );
    }

    #[cfg(unix)]
    {
      use std::os::unix::ffi::OsStrExt;
      let non_utf8 = OsStr::from_bytes(&[0xff, 0x30]);
      assert_eq!(next_git_config_index(Some(non_utf8)), None);
    }

    // End-to-end oracle: real git rejects whitespace-only and overflow counts when left untouched.
    let scratch = Scratch::new("config-count");
    for bad in ["   ", "1 ", usize_max.as_str()] {
      let mut cmd = git_command(OsStr::new("git"), &scratch.0);
      cmd
        .args(["config", "--list"])
        .env("GIT_CONFIG_COUNT", bad);
      verbatim_paths_from(&mut cmd, Some(OsStr::new(bad)));
      let out = cmd.output().expect("git runs");
      assert_eq!(
        out.status.code(),
        Some(128),
        "real git must reject untouched malformed GIT_CONFIG_COUNT={bad:?}"
      );
    }
  }

  #[cfg(unix)]
  #[test]
  fn no_configured_repository_walks_ancestors_and_respects_ceiling() {
    let scratch = Scratch::new("ceiling-boundary");
    let outer = scratch.0.join("outer");
    let mid = outer.join("mid");
    let leaf = mid.join("leaf");
    std::fs::create_dir_all(&leaf).unwrap();
    // Broken/empty .git at outer
    std::fs::create_dir_all(outer.join(".git")).unwrap();

    // Without ceiling: finds outer/.git -> configured repo (false).
    assert!(!no_configured_repository_with(&leaf, None, None, None));
    // With GIT_DIR set: configured repo (false) even if ceiling blocks outer.
    assert!(!no_configured_repository_with(
      &leaf,
      Some(OsStr::new("/offline")),
      Some(mid.as_os_str()),
      None
    ));
    // Ceiling at outer stops before checking outer/.git -> no configured repo (true).
    assert!(no_configured_repository_with(
      &leaf,
      None,
      Some(outer.as_os_str()),
      None
    ));
    // Ceiling at intermediate dir `mid` stops before reaching outer -> true.
    assert!(no_configured_repository_with(
      &leaf,
      None,
      Some(mid.as_os_str()),
      None
    ));
    // Ceiling equal to `leaf` itself does NOT stop discovery (matches git's strict-ancestor rule).
    assert!(!no_configured_repository_with(
      &leaf,
      None,
      Some(leaf.as_os_str()),
      None
    ));
    // Symlinked ceiling pointing to `outer` resolves and stops before checking outer/.git.
    let alias = scratch.0.join("outer-alias");
    std::os::unix::fs::symlink(&outer, &alias).unwrap();
    assert!(no_configured_repository_with(
      &leaf,
      None,
      Some(alias.as_os_str()),
      None
    ));
  }
}
