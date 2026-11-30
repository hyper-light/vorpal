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

fn git_output_with(git_bin: &OsStr, src: &Path, args: &[&str]) -> Result<String, String> {
  let out = Command::new(git_bin)
    .arg("-C")
    .arg(src)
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

fn git_output(src: &Path, args: &[&str]) -> Result<String, String> {
  git_output_with(OsStr::new("git"), src, args)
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
  match Command::new("git")
    .arg("-C")
    .arg(src)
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
/// trees, repos with no commits, missing `git`, or `VORPAL_NO_COMMIT_PAIRS=1`, and
/// `Err(reason)` on real or transient `git` failures so callers never publish a degraded
/// model as fresh. Deterministic for a fixed `HEAD`.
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
  let toplevel_out = match Command::new(git_bin)
    .arg("-C")
    .arg(src)
    .args(["rev-parse", "--show-toplevel"])
    .output()
  {
    Ok(out) => out,
    Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
    Err(err) => {
      let reason = format!("spawn git rev-parse: {err}");
      vorpal_kg::phase_stamp(&format!("cochange: commit_symbol_pairs failed closed ({reason})"));
      return Err(reason);
    }
  };
  if !toplevel_out.status.success() {
    let stderr = String::from_utf8_lossy(&toplevel_out.stderr);
    if stderr.to_ascii_lowercase().contains("not a git repository") {
      return Ok(Vec::new());
    }
    let trimmed = stderr.trim();
    let reason = if trimmed.is_empty() {
      format!("git rev-parse --show-toplevel exited with {}", toplevel_out.status)
    } else {
      format!("git rev-parse --show-toplevel ({}): {trimmed}", toplevel_out.status)
    };
    vorpal_kg::phase_stamp(&format!("cochange: commit_symbol_pairs failed closed ({reason})"));
    return Err(reason);
  }
  let toplevel = String::from_utf8_lossy(&toplevel_out.stdout).into_owned();
  let head_out = match Command::new(git_bin)
    .arg("-C")
    .arg(src)
    .args(["rev-parse", "--verify", "--quiet", "HEAD"])
    .output()
  {
    Ok(out) => out,
    Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
    Err(err) => {
      let reason = format!("spawn git rev-parse HEAD: {err}");
      vorpal_kg::phase_stamp(&format!("cochange: commit_symbol_pairs failed closed ({reason})"));
      return Err(reason);
    }
  };
  if !head_out.status.success() {
    let stderr = String::from_utf8_lossy(&head_out.stderr);
    if head_out.status.code() == Some(1) && stderr.trim().is_empty() {
      return Ok(Vec::new());
    }
    let trimmed = stderr.trim();
    let reason = if trimmed.is_empty() {
      format!("git rev-parse --verify HEAD exited with {}", head_out.status)
    } else {
      format!("git rev-parse --verify HEAD ({}): {trimmed}", head_out.status)
    };
    vorpal_kg::phase_stamp(&format!("cochange: commit_symbol_pairs failed closed ({reason})"));
    return Err(reason);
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
  let raw_log = match git_output_with(
    git_bin,
    src,
    &[
      "log",
      "--no-merges",
      "--format=%x01%H%x02%s",
      "--raw",
      "--diff-filter=M",
      "--no-renames",
      "-n",
      &limit,
    ],
  ) {
    Ok(log) => log,
    Err(reason) => {
      let reason = format!("git log --raw: {reason}");
      vorpal_kg::phase_stamp(&format!("cochange: commit_symbol_pairs failed closed ({reason})"));
      return Err(reason);
    }
  };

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
  let diff_chunk_size = candidates.len().div_ceil(nthreads).max(1);
  let per_chunk_symbols: Vec<Vec<(usize, Vec<String>)>> = match candidates
    .par_chunks(diff_chunk_size)
    .map(|chunk| -> Result<Vec<(usize, Vec<String>)>, String> {
      let sha_to_idx: FastMap<&str, usize> = chunk
        .iter()
        .enumerate()
        .map(|(i, c)| (c.sha, i))
        .collect();
      let bytes = std::thread::scope(|scope| -> Result<Vec<u8>, String> {
        let child = Command::new(git_bin)
          .arg("-C")
          .arg(src)
          .args([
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
          ])
          .stdin(Stdio::piped())
          .stdout(Stdio::piped())
          .stderr(Stdio::null())
          .spawn()
          .map_err(|e| format!("spawn git diff-tree: {e}"))?;
        let mut reaper = ChildReaper(Some(child));
        let mut stdin = reaper
          .0
          .as_mut()
          .and_then(|c| c.stdin.take())
          .ok_or_else(|| "git diff-tree missing stdin pipe".to_string())?;
        let mut stdout = reaper
          .0
          .as_mut()
          .and_then(|c| c.stdout.take())
          .ok_or_else(|| "git diff-tree missing stdout pipe".to_string())?;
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
          .map_err(|e| format!("read git diff-tree stdout: {e}"))?;
        drop(stdout);
        let status = reaper
          .wait()
          .map_err(|e| format!("wait git diff-tree: {e}"))?;
        if !status.success() {
          return Err(format!("git diff-tree exited with {status}"));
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
    .collect::<Result<Vec<_>, _>>()
  {
    Ok(chunks) => chunks,
    Err(reason) => {
      vorpal_kg::phase_stamp(&format!("cochange: commit_symbol_pairs failed closed ({reason})"));
      return Err(reason);
    }
  };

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
}
