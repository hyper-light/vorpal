//! Per-definition behaviour sketches (`sketch.bin`, Wave 2 / Item 14): a compact,
//! generation-stamped warm sidecar capturing three language-general behavioural signals
//! per non-Import definition without touching cold-index `nodes.vseg` or generation IDs:
//!
//! 1. **Doc-comment / docstring first sentence**: leading comment block above the
//!    definition (via `dense::leading_comment`) or Python/Lisp/Julia body docstring, with
//!    Javadoc/Kerneldoc/Doxygen tag prefixes stripped and truncated to its first sentence
//!    (≤ 24 tokens — clean English intent, never raw code lines).
//! 2. **Top-8 non-hub callees**: outgoing `CALLS` targets whose referential in-degree is
//!    at or below the corpus-derived hub ceiling `max(64, ⌈√node_count⌉)` (filtering out
//!    ubiquitous loggers/allocators while keeping domain-specific callees), sorted by
//!    `(in_degree_referential asc, target_id asc)`.
//! 3. **Up to 6 distinct string/error literal tokens**: alphabetic tokens (len ≥ 3) from
//!    quoted string literals inside the definition's bounded source span (first 4 KiB).
//!
//! Layout (`sketch.bin`, little-endian, deterministic, atomic tmp+rename):
//!   `[VSKT][version u32 = 1][stamp u64][node_count u64]`
//!   `doc_offsets: (node_count + 1) × u32`
//!   `sketch_offsets: (node_count + 1) × u32`
//!   `doc_blob: u8 × doc_offsets[node_count]`
//!   `sketch_blob: u8 × sketch_offsets[node_count]`
//!
//! Absent, stale, or corrupt files read as `None` (never a panic, never blocks search).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::Path;

use rayon::prelude::*;
use vorpal_ann::tokenize;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::annfiles::FileRun;
use crate::dense::leading_comment;
use crate::trigrams;

const MAGIC: &[u8; 4] = b"VSKT";
pub(crate) const VERSION: u32 = 3;
const FILE_NAME: &str = "sketch.bin";
const HEADER_BYTES: usize = 24;

/// Files at or below this size run full monotone offset validation on `load`; larger files
/// validate endpoints + sampled strides so cold pages never fault into RSS.
const FULL_VALIDATE_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Maximum tokens retained from a doc comment summary (up to 3 sentences — captures
/// multi-sentence Python/Rust/Kerneldoc intent while stripping param/return boilerplate).
const MAX_DOC_TOKENS: usize = 64;
/// Maximum sentences retained in a doc summary.
const MAX_DOC_SENTENCES: usize = 3;
/// Maximum tokens retained from a file/module header comment for definitions in that file.
const MAX_FILE_DOC_TOKENS: usize = 36;
/// Maximum tokens inherited from `file_doc` when a definition already has its own doc comment.
const MAX_INHERITED_FILE_DOC_TOKENS: usize = 18;
/// Maximum non-hub callees retained per definition.
const MAX_CALLEES: usize = 8;
/// Maximum specific non-hub callers retained per definition (reverse domain context).
const MAX_CALLERS: usize = 4;
/// Maximum out-degree for a caller to be considered domain-specific (not a mega-dispatcher).
const MAX_CALLER_OUT_DEGREE: usize = 32;
/// Maximum distinct string-literal tokens retained per definition.
const MAX_STRING_TOKENS: usize = 6;
/// Maximum bytes scanned inside a single definition body for string literals / docstrings.
const MAX_BODY_SCAN_BYTES: usize = 4096;
/// Maximum bytes scanned at the top of a file for its module/file-header comment.
const MAX_FILE_HEADER_BYTES: usize = 4096;

/// Whether `path` looks like a test file across common repository layouts.
pub(crate) fn is_test_path(path: &str) -> bool {
  let lower = path.to_ascii_lowercase();
  let mut segments = lower.split('/');
  let last = lower.rsplit('/').next().unwrap_or(&lower);
  if segments.any(|seg| matches!(seg, "test" | "tests" | "__tests__" | "spec" | "specs" | "selftests")) {
    return true;
  }
  last.starts_with("test_")
    || last.ends_with("_test.rs")
    || last.ends_with("_test.go")
    || last.ends_with("_test.py")
    || last.ends_with("_test.c")
    || last.ends_with("_test.cc")
    || last.ends_with("_test.cpp")
    || last.ends_with(".test.ts")
    || last.ends_with(".test.tsx")
    || last.ends_with(".test.js")
    || last.ends_with(".test.jsx")
    || last.ends_with(".spec.ts")
    || last.ends_with(".spec.js")
    || last.ends_with("test.java")
}

/// Extract the first docstring or leading inline body comment inside a definition span:
/// - Python: skips multi-line `def foo(\n  ...\n) -> T:` / `class Foo(\n  ...\n):` headers
///   and extracts triple-quoted (`"""..."""`, `'''...'''`) OR single-quoted (`'...'`, `"..."`)
///   docstrings (with optional `r`/`u`/`f`/`b` string prefix).
/// - C/C++/Rust/JS/Go/Java: if no Python docstring is present, extracts the first inline
///   comment block right after `{` (e.g. `/* releasing the GIL */` inside `drop_gil`).
pub(crate) fn body_docstring(bytes: &[u8], span: (usize, usize)) -> String {
  let end = span.1.min(bytes.len());
  let start = span.0.min(end);
  if end <= start {
    return String::new();
  }
  let window = &bytes[start..end.min(start + MAX_BODY_SCAN_BYTES)];
  let text = String::from_utf8_lossy(window);
  let trimmed_head = text.trim_start();

  // Python `def` / `async def` / `class` header: advance past `:` at delimiter depth 0
  // so multi-line parameter lists and return annotations do not hide the docstring.
  let is_python_def = trimmed_head.starts_with("def ")
    || trimmed_head.starts_with("async def ")
    || trimmed_head.starts_with("class ")
    || trimmed_head.starts_with('@');
  if is_python_def {
    if let Some(after_colon) = skip_python_header(&text) {
      if let Some(doc) = extract_python_string_literal(after_colon) {
        return doc;
      }
    }
  }

  // Fallback Python-style single-line header (e.g. tests or other languages without `def`).
  if let Some(after_header) = text.find('\n').map(|nl| &text[nl + 1..]) {
    if let Some(doc) = extract_python_string_literal(after_header) {
      return doc;
    }
  }

  // Inline C/C++/Rust/Go/JS leading body comment right after opening `{`.
  extract_leading_body_comment(&text)
}

/// Advance past a Python definition header (including decorators and multi-line signatures)
/// to the slice immediately following the header's closing `:`.
fn skip_python_header(text: &str) -> Option<&str> {
  let bytes = text.as_bytes();
  let mut i = 0usize;
  // Skip leading decorator lines (`@...`) and blank/comment lines before `def`/`class`.
  while i < bytes.len() {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
      i += 1;
    }
    if i < bytes.len() && (bytes[i] == b'@' || bytes[i] == b'#') {
      // Advance past decorator (may span parens).
      let mut d = 0usize;
      while i < bytes.len() {
        match bytes[i] {
          b'(' | b'[' | b'{' => d += 1,
          b')' | b']' | b'}' => d = d.saturating_sub(1),
          b'\n' if d == 0 => {
            i += 1;
            break;
          }
          _ => {}
        }
        i += 1;
      }
      continue;
    }
    break;
  }
  let mut depth = 0usize;
  let mut in_str: Option<u8> = None;
  let mut escaped = false;
  while i < bytes.len() {
    let b = bytes[i];
    if let Some(q) = in_str {
      if escaped {
        escaped = false;
      } else if b == b'\\' {
        escaped = true;
      } else if b == q {
        in_str = None;
      }
      i += 1;
      continue;
    }
    match b {
      b'\'' | b'"' => in_str = Some(b),
      b'#' => {
        while i < bytes.len() && bytes[i] != b'\n' {
          i += 1;
        }
      }
      b'(' | b'[' | b'{' => depth += 1,
      b')' | b']' | b'}' => depth = depth.saturating_sub(1),
      b':' if depth == 0 => return Some(&text[i + 1..]),
      _ => {}
    }
    i += 1;
  }
  None
}

/// Parse a leading Python string literal docstring (`"""..."""`, `'''...'''`, `"..."`, `'...'`,
/// with optional 1–2 char raw/unicode prefix such as `r`, `u`, `ru`, `ur`).
fn extract_python_string_literal(after: &str) -> Option<String> {
  let mut s = after.trim_start();
  // Skip optional comment lines immediately between `:` and the docstring.
  while s.starts_with('#') {
    s = s.find('\n').map(|nl| s[nl + 1..].trim_start())?;
  }
  // Strip optional string prefix (`r`, `u`, `R`, `U`, `rf`, `fr`, `ru`, `ur`).
  let bytes = s.as_bytes();
  let mut p = 0usize;
  while p < 2
    && p < bytes.len()
    && matches!(bytes[p], b'r' | b'R' | b'u' | b'U' | b'f' | b'F')
  {
    p += 1;
  }
  let qslice = &s[p..];
  if let Some(rest) = qslice.strip_prefix("\"\"\"") {
    let body = rest.split("\"\"\"").next().unwrap_or("");
    return Some(join_doc_lines(body));
  }
  if let Some(rest) = qslice.strip_prefix("'''") {
    let body = rest.split("'''").next().unwrap_or("");
    return Some(join_doc_lines(body));
  }
  // Single-quoted or double-quoted one-line docstring (e.g. `Lib/functools.py:cache`).
  let quote = *qslice.as_bytes().first()?;
  if quote != b'\'' && quote != b'"' {
    return None;
  }
  let rest = &qslice[1..];
  let rb = rest.as_bytes();
  let mut i = 0usize;
  let mut escaped = false;
  while i < rb.len() {
    let b = rb[i];
    if escaped {
      escaped = false;
      i += 1;
      continue;
    }
    if b == b'\\' {
      escaped = true;
      i += 1;
      continue;
    }
    if b == quote {
      let body = &rest[..i];
      if body.len() >= 8 {
        return Some(join_doc_lines(body));
      }
      return None;
    }
    if b == b'\n' {
      return None;
    }
    i += 1;
  }
  None
}

fn join_doc_lines(body: &str) -> String {
  body
    .lines()
    .map(str::trim)
    .filter(|line| !line.is_empty())
    .collect::<Vec<_>>()
    .join(" ")
}

/// Extract a leading inline comment block near the start of a `{ ... }` function body
/// (within the first 8 non-empty lines after `{`, skipping local variable declarations).
fn extract_leading_body_comment(text: &str) -> String {
  let Some(open) = text.find('{') else {
    return String::new();
  };
  let after = &text[open + 1..];
  let mut collected: Vec<String> = Vec::new();
  let mut in_block = false;
  let mut seen_code_lines = 0usize;
  for raw_line in after.lines().take(14) {
    let line = raw_line.trim();
    if line.is_empty() {
      if !collected.is_empty() && !in_block {
        break;
      }
      continue;
    }
    if in_block {
      let clean = line
        .trim_start_matches('*')
        .trim_end_matches("*/")
        .trim();
      if !clean.is_empty() && !is_license_boilerplate(clean) {
        collected.push(clean.to_string());
      }
      if line.contains("*/") {
        break;
      }
      continue;
    }
    if let Some(rest) = line.strip_prefix("/*") {
      let end_here = rest.contains("*/");
      let clean = rest
        .trim_start_matches('*')
        .split("*/")
        .next()
        .unwrap_or("")
        .trim();
      if !clean.is_empty() && !is_license_boilerplate(clean) {
        collected.push(clean.to_string());
      }
      if end_here {
        if !collected.is_empty() {
          break;
        }
      } else {
        in_block = true;
      }
    } else if let Some(rest) = line.strip_prefix("//") {
      let clean = rest.trim_start_matches(['/', '!']).trim();
      if !clean.is_empty() && !is_license_boilerplate(clean) {
        collected.push(clean.to_string());
      }
    } else {
      if !collected.is_empty() {
        break;
      }
      seen_code_lines += 1;
      if seen_code_lines > 4 {
        break;
      }
    }
  }
  collected.join(" ")
}

/// Clean a raw doc comment or docstring down to its concise summary (up to
/// [`MAX_DOC_SENTENCES`] sentences, bounded to [`MAX_DOC_TOKENS`] words, stripping
/// Javadoc / Kerneldoc / Doxygen / Sphinx tag sections).
pub(crate) fn clean_doc_sentence(raw: &str) -> String {
  if raw.is_empty() {
    return String::new();
  }
  // Cut at the first structured doc tag or section marker (parameters, returns, notes).
  let mut clipped = raw.trim();
  for marker in [
    "@param", "@return", "@returns", "@throws", "@see", "@note", "\\param", "\\return",
    ":param", ":type", ":return", ":rtype", "Args:", "Arguments:", "Returns:", "Raises:",
    "Parameters:", "# Arguments", "# Returns", "# Panics", "# Safety", "# Examples",
    "Return:", "Context:", "Note:",
  ] {
    if let Some(at) = clipped.find(marker) {
      clipped = clipped[..at].trim();
    }
  }
  // Strip leading `@brief` / `\brief` / `fn_name() - ` kerneldoc prefix.
  if let Some(rest) = clipped
    .strip_prefix("@brief")
    .or_else(|| clipped.strip_prefix("\\brief"))
  {
    clipped = rest.trim();
  }
  // Kerneldoc first line often starts with `func_name() - actual summary`.
  if let Some(dash) = clipped.find("() - ")
    && dash < 80
  {
    clipped = clipped[dash + 5..].trim();
  }
  // Strip Kerneldoc parameter lines (`@arg_name: description`) — keep everything before them.
  let cbytes = clipped.as_bytes();
  let mut k = 0usize;
  while k + 2 < cbytes.len() {
    if cbytes[k] == b'@' && (k == 0 || cbytes[k - 1].is_ascii_whitespace()) {
      let mut j = k + 1;
      while j < cbytes.len() && (cbytes[j].is_ascii_alphanumeric() || cbytes[j] == b'_') {
        j += 1;
      }
      if j > k + 1 && j < cbytes.len() && cbytes[j] == b':' {
        clipped = clipped[..k].trim();
        break;
      }
    }
    k += 1;
  }
  // Take up to `MAX_DOC_SENTENCES` sentence boundaries (`. `, `? `, `! `) skipping common
  // Latin abbreviations (`e.g.`, `i.e.`) and tiny prefixes.
  let bytes = clipped.as_bytes();
  let mut sentence_end = clipped.len();
  let mut sentences = 0usize;
  for i in 12..bytes.len() {
    let b = bytes[i];
    if matches!(b, b'.' | b'?' | b'!')
      && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace())
    {
      if b == b'.' && i >= 2 && bytes[i - 2] == b'.' {
        continue;
      }
      sentences += 1;
      if sentences >= MAX_DOC_SENTENCES {
        sentence_end = i + 1;
        break;
      }
    }
  }
  let summary = clipped[..sentence_end].trim();
  let mut out = String::new();
  for word in summary.split_whitespace().take(MAX_DOC_TOKENS) {
    if !out.is_empty() {
      out.push(' ');
    }
    out.push_str(word);
  }
  out
}

/// Whether a file-header comment line looks like license/copyright boilerplate rather than
/// domain description.
fn is_license_boilerplate(line: &str) -> bool {
  let lower = line.to_ascii_lowercase();
  lower.contains("spdx-license")
    || lower.contains("copyright")
    || lower.contains("all rights reserved")
    || lower.contains("licensed under")
    || lower.contains("permission is hereby granted")
    || lower.contains("gnu general public license")
    || lower.contains("apache license")
    || lower.contains("mit license")
    || lower.contains("redistribution and use")
    || lower.contains("without warranty")
}

/// Extract a concise file/module-level header summary (≤ [`MAX_FILE_DOC_TOKENS`] words)
/// from the top of `bytes` — handles Rust `//!`, Python module docstrings, and leading
/// C/JS/Go/shell header comments while skipping license/copyright boilerplate.
pub(crate) fn file_header_doc(bytes: &[u8], path: &str) -> String {
  let slice = &bytes[..bytes.len().min(MAX_FILE_HEADER_BYTES)];
  let text = String::from_utf8_lossy(slice);
  let trimmed_all = text.trim_start();
  // Python top-of-file module docstring (skip optional `#!` / `# coding:` lines).
  if path.ends_with(".py") || path.ends_with(".pyi") {
    let mut rest = trimmed_all;
    while rest.starts_with('#') {
      match rest.find('\n') {
        Some(nl) => rest = rest[nl + 1..].trim_start(),
        None => break,
      }
    }
    for delim in ["\"\"\"", "'''", "r\"\"\"", "r'''"] {
      if let Some(after) = rest.strip_prefix(delim) {
        let close = &delim[delim.len() - 3..];
        let body = after.split(close).next().unwrap_or("");
        let clean_lines: Vec<&str> = body
          .lines()
          .map(str::trim)
          .filter(|l| !l.is_empty() && !is_license_boilerplate(l))
          .collect();
        let summary = clean_doc_sentence(&clean_lines.join(" "));
        return summary
          .split_whitespace()
          .take(MAX_FILE_DOC_TOKENS)
          .collect::<Vec<_>>()
          .join(" ");
      }
    }
  }
  // General leading comment block at top of file (Rust `//!`, C `/* ... */`, `# ...`).
  let mut lines: Vec<String> = Vec::new();
  let mut started = false;
  let mut rust_inner_doc = false;
  for raw_line in text.lines().take(56) {
    let line = raw_line.trim();
    if line.is_empty() {
      if started && !lines.is_empty() && !rust_inner_doc {
        break;
      }
      continue;
    }
    if line.starts_with("#!") {
      continue;
    }
    let stripped = if let Some(s) = line.strip_prefix("//!") {
      rust_inner_doc = true;
      Some(s)
    } else if let Some(s) = line.strip_prefix("///") {
      Some(s)
    } else if let Some(s) = line.strip_prefix("//") {
      Some(s)
    } else if let Some(s) = line.strip_prefix("/**") {
      Some(s)
    } else if let Some(s) = line.strip_prefix("/*") {
      Some(s)
    } else if line == "*/" {
      if started {
        break;
      }
      Some("")
    } else if started && let Some(s) = line.strip_prefix('*') {
      Some(s)
    } else if (path.ends_with(".py")
      || path.ends_with(".rb")
      || path.ends_with(".sh")
      || path.ends_with(".pl"))
      && let Some(s) = line.strip_prefix('#')
    {
      Some(s)
    } else {
      None
    };
    let Some(content) = stripped else {
      break;
    };
    started = true;
    let clean = content
      .trim_start_matches(['*', '!', '/', '#'])
      .trim_end_matches("*/")
      .trim();
    if !clean.is_empty() && !is_license_boilerplate(clean) {
      lines.push(clean.to_string());
    }
    if line.ends_with("*/") && !lines.is_empty() {
      break;
    }
  }
  if lines.is_empty() {
    return String::new();
  }
  let summary = clean_doc_sentence(&lines.join(" "));
  summary
    .split_whitespace()
    .take(MAX_FILE_DOC_TOKENS)
    .collect::<Vec<_>>()
    .join(" ")
}

/// Extract up to [`MAX_STRING_TOKENS`] distinct alphabetic tokens (len ≥ 3) from quoted
/// string literals inside `bytes[span.0..span.1]` (bounded to [`MAX_BODY_SCAN_BYTES`]).
pub(crate) fn extract_string_tokens(bytes: &[u8], span: (usize, usize)) -> Vec<String> {
  let end = span.1.min(bytes.len());
  let start = span.0.min(end);
  if end <= start {
    return Vec::new();
  }
  let slice = &bytes[start..end.min(start + MAX_BODY_SCAN_BYTES)];
  let mut out: Vec<String> = Vec::new();
  let mut seen: HashSet<String> = HashSet::new();
  let mut i = 0usize;
  while i < slice.len() && out.len() < MAX_STRING_TOKENS {
    let quote = slice[i];
    if quote != b'"' && quote != b'\'' {
      i += 1;
      continue;
    }
    // Skip triple-quoted docstrings here (already captured by `body_docstring`).
    if i + 2 < slice.len() && slice[i + 1] == quote && slice[i + 2] == quote {
      i += 3;
      while i + 2 < slice.len() {
        if slice[i] == quote && slice[i + 1] == quote && slice[i + 2] == quote {
          i += 3;
          break;
        }
        i += 1;
      }
      continue;
    }
    let lit_start = i + 1;
    i += 1;
    let mut escaped = false;
    while i < slice.len() {
      let b = slice[i];
      if escaped {
        escaped = false;
        i += 1;
        continue;
      }
      if b == b'\\' {
        escaped = true;
        i += 1;
        continue;
      }
      if b == quote || b == b'\n' {
        break;
      }
      i += 1;
    }
    let lit_end = i.min(slice.len());
    if i < slice.len() && slice[i] == quote {
      i += 1;
    }
    // Single-quoted literals shorter than 4 bytes are usually C/Rust char literals ('a').
    if quote == b'\'' && lit_end.saturating_sub(lit_start) < 4 {
      continue;
    }
    if lit_end <= lit_start || lit_end - lit_start > 160 {
      continue;
    }
    let Ok(lit) = std::str::from_utf8(&slice[lit_start..lit_end]) else {
      continue;
    };
    // Strip simple printf/format placeholders (%s, %d, %lld, \n, \t) before tokenizing.
    let cleaned = lit.replace("\\n", " ").replace("\\t", " ");
    for tok in tokenize(&cleaned) {
      if tok.len() < 3 || tok.len() > 32 {
        continue;
      }
      if !tok.bytes().any(|b| b.is_ascii_alphabetic()) {
        continue;
      }
      // Skip pure hex strings or format specifiers like "0x1f" / "llu".
      if tok.starts_with("0x") {
        continue;
      }
      if seen.insert(tok.clone()) {
        out.push(tok);
        if out.len() >= MAX_STRING_TOKENS {
          break;
        }
      }
    }
  }
  out
}

/// Top non-hub callees of `id`: outgoing `CALLS` targets with referential in-degree ≤
/// `hub_cutoff`, sorted by `(in_degree_referential asc, target_id asc)`, deduped by name.
fn non_hub_callees(kg: &Kg, id: NodeId, hub_cutoff: usize) -> Vec<String> {
  let mut targets: Vec<(usize, u64, String)> = Vec::new();
  for (target, _) in kg.outgoing_with_confidence(id, EdgeType::CALLS) {
    if target == id {
      continue;
    }
    let deg = kg.in_degree_referential(target);
    if deg > hub_cutoff {
      continue;
    }
    let Some(view) = kg.node(target) else {
      continue;
    };
    if matches!(view.kind, SymbolKind::File | SymbolKind::Import) || view.name.is_empty() {
      continue;
    }
    targets.push((deg, target.raw(), view.name.to_string()));
  }
  targets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
  let mut out = Vec::with_capacity(MAX_CALLEES);
  let mut seen: HashSet<String> = HashSet::new();
  for (_, _, name) in targets {
    if seen.insert(name.clone()) {
      out.push(name);
      if out.len() >= MAX_CALLEES {
        break;
      }
    }
  }
  out
}

/// Top specific non-hub callers of `id`: incoming `CALLS` sources with `out_degree <=
/// MAX_CALLER_OUT_DEGREE` and `in_degree <= hub_cutoff`, providing reverse domain context
/// for low-level helpers (`mro_internal`, `rb_erase`, `ingest_folded_stacks`).
fn non_hub_callers(kg: &Kg, id: NodeId, self_name: &str, hub_cutoff: usize) -> Vec<String> {
  let mut callers: Vec<(usize, u64, String)> = Vec::new();
  for caller in kg.incoming_of(id, EdgeType::CALLS) {
    if caller == id {
      continue;
    }
    let out_deg = kg.out_degree(caller);
    if out_deg > MAX_CALLER_OUT_DEGREE {
      continue;
    }
    if kg.in_degree_referential(caller) > hub_cutoff {
      continue;
    }
    let Some(view) = kg.node(caller) else {
      continue;
    };
    if matches!(view.kind, SymbolKind::File | SymbolKind::Import)
      || view.name.is_empty()
      || view.name == self_name
    {
      continue;
    }
    callers.push((out_deg, caller.raw(), view.name.to_string()));
  }
  callers.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
  let mut out = Vec::with_capacity(MAX_CALLERS);
  let mut seen: HashSet<String> = HashSet::new();
  for (_, _, name) in callers {
    if seen.insert(name.clone()) {
      out.push(name);
      if out.len() >= MAX_CALLERS {
        break;
      }
    }
  }
  out
}

/// Corpus-derived hub cutoff for callees: `max(64, ⌈√node_count⌉)` — filters ubiquitous
/// helpers (`kfree`, `printk`, `memcpy`) at kernel scale while preserving domain callees.
pub(crate) fn callee_hub_cutoff(node_count: usize) -> usize {
  ((node_count as f64).sqrt().ceil() as usize).max(64)
}

/// Strip common Sphinx/reST inline markup (`:c:func:`name``, ```` ``code`` ````, `*em*`)
/// so external `.rst` docs yield clean English prose.
fn strip_rst_markup(s: &str) -> String {
  let mut out = String::with_capacity(s.len());
  let bytes = s.as_bytes();
  let mut i = 0usize;
  while i < bytes.len() {
    // Strip `:role:` / `:domain:role:` prefixes immediately before backtick.
    if bytes[i] == b':' {
      if let Some(rel) = s[i + 1..].find(":`") {
        let role = &s[i + 1..i + 1 + rel];
        if !role.is_empty()
          && role.len() <= 24
          && role
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b':' || b == b'_' || b == b'-')
        {
          i += rel + 2;
          continue;
        }
      }
    }
    let ch = s[i..].chars().next().unwrap_or(' ');
    if !matches!(ch, '`' | '*' | '|') {
      out.push(ch);
    }
    i += ch.len_utf8();
  }
  out
}

/// Extract the symbol name from a Sphinx directive header such as:
/// - `.. c:function:: PyObject* PyObject_GenericGetAttr(PyObject *o, PyObject *name)`
/// - `.. function:: lru_cache(user_function)`
/// - `.. py:class:: suppress(*exceptions)`
/// - `.. c:macro:: Py_RETURN_NONE`
fn parse_rst_directive_symbol(line: &str) -> Option<String> {
  let rest = line.trim_start().strip_prefix(".. ")?;
  let (directive, after) = rest.split_once("::")?;
  let dir = directive.trim();
  let is_symbol_dir = matches!(
    dir,
    "c:function"
      | "c:macro"
      | "c:type"
      | "c:struct"
      | "function"
      | "py:function"
      | "method"
      | "py:method"
      | "class"
      | "py:class"
      | "decorator"
      | "py:decorator"
  );
  if !is_symbol_dir {
    return None;
  }
  let sig = after.trim();
  if sig.is_empty() {
    return None;
  }
  // Take everything before the first `(` (or whole header for macros/types).
  let head = sig.split('(').next().unwrap_or(sig).trim();
  // Take the last whitespace-delimited token, strip leading `*`, take last `.` segment.
  let last_tok = head.split_whitespace().last()?.trim_start_matches('*');
  let name = last_tok.rsplit('.').next().unwrap_or(last_tok);
  let clean = name.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
  if clean.len() >= 2 && clean.as_bytes()[0].is_ascii_alphabetic() || clean.starts_with('_') {
    Some(clean.to_string())
  } else {
    None
  }
}

/// Parse Sphinx `.rst` directives from `text`, returning `(symbol_name, clean_doc)` pairs.
pub(crate) fn extract_rst_docs(text: &str) -> Vec<(String, String)> {
  let mut out = Vec::new();
  let lines: Vec<&str> = text.lines().collect();
  let mut i = 0usize;
  while i < lines.len() {
    let trimmed = lines[i].trim_start();
    if let Some(sym) = parse_rst_directive_symbol(trimmed) {
      let dir_indent = lines[i].len() - trimmed.len();
      let mut syms = vec![sym];
      i += 1;
      // Collect stacked directives (multiple overloads/aliases sharing one description).
      while i < lines.len() {
        let t = lines[i].trim_start();
        if let Some(next_sym) = parse_rst_directive_symbol(t) {
          syms.push(next_sym);
          i += 1;
        } else {
          break;
        }
      }
      // Collect indented directive body up to the first non-indented line or 24 lines.
      let mut body_lines: Vec<String> = Vec::new();
      let mut seen_para = false;
      let mut scanned = 0usize;
      while i < lines.len() && scanned < 28 {
        let raw = lines[i];
        let t = raw.trim();
        if t.is_empty() {
          if seen_para && body_lines.len() >= 2 {
            break;
          }
          i += 1;
          scanned += 1;
          continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        if indent <= dir_indent {
          break;
        }
        // Skip directive options (`:noindex:`, `:module:`) and nested `.. versionadded::`.
        if t.starts_with(':') || t.starts_with(".. ") {
          if seen_para {
            break;
          }
          i += 1;
          scanned += 1;
          continue;
        }
        seen_para = true;
        body_lines.push(strip_rst_markup(t));
        i += 1;
        scanned += 1;
      }
      if !body_lines.is_empty() {
        let summary = clean_doc_sentence(&body_lines.join(" "));
        if summary.split_whitespace().count() >= 3 {
          for s in syms {
            out.push((s, summary.clone()));
          }
        }
      }
      continue;
    }
    i += 1;
  }
  out
}

/// Extract `PyDoc_STRVAR(name__doc__, "...")` / `PyDoc_STRVAR(name_doc, "...")` pairs from
/// CPython-style C files.
pub(crate) fn extract_pydoc_strvars(text: &str) -> Vec<(String, String)> {
  let mut out = Vec::new();
  let mut cursor = 0usize;
  while let Some(rel) = text[cursor..].find("PyDoc_STRVAR(") {
    let start = cursor + rel + "PyDoc_STRVAR(".len();
    let rest = &text[start..];
    let Some(comma) = rest.find(',') else {
      break;
    };
    let raw_var = rest[..comma].trim();
    let sym = raw_var
      .strip_suffix("__doc__")
      .or_else(|| raw_var.strip_suffix("_doc"))
      .or_else(|| raw_var.strip_suffix("_docstring"))
      .unwrap_or(raw_var);
    // Strip leading module prefix if present (`module_func__doc__` -> keep both `module_func` and `func`? Keep exact `sym` only to avoid false collisions).
    let after_comma = &rest[comma + 1..];
    let limit = after_comma.len().min(2048);
    let chunk = &after_comma[..limit];
    // Collect C adjacent string literals up to closing `)`.
    let mut doc = String::new();
    let cb = chunk.as_bytes();
    let mut j = 0usize;
    while j < cb.len() {
      match cb[j] {
        b')' => break,
        b'"' => {
          j += 1;
          while j < cb.len() {
            if cb[j] == b'\\' && j + 1 < cb.len() {
              match cb[j + 1] {
                b'n' | b't' => doc.push(' '),
                b'"' => doc.push('"'),
                b'\\' => doc.push('\\'),
                _ => {}
              }
              j += 2;
              continue;
            }
            if cb[j] == b'"' {
              j += 1;
              break;
            }
            doc.push(cb[j] as char);
            j += 1;
          }
        }
        _ => j += 1,
      }
    }
    // Clinic/PyDoc strings often start with `func(args)\n--\n\nSummary...`.
    let body = doc.split("--").nth(1).unwrap_or(&doc).trim();
    let summary = clean_doc_sentence(body);
    if sym.len() >= 2 && summary.split_whitespace().count() >= 3 {
      out.push((sym.to_string(), summary));
    }
    cursor = start + comma + 1;
  }
  out
}

/// Extract kerneldoc / doxygen `/** ... */` prototype documentation from C/C++ header files
/// (e.g. `include/crypto/hash.h: crypto_shash_digest`, `include/linux/highmem.h: kmap_local_page`).
pub(crate) fn extract_header_doc_prototypes(text: &str) -> Vec<(String, String)> {
  let mut out = Vec::new();
  let mut cursor = 0usize;
  while let Some(rel) = text[cursor..].find("/**") {
    let block_start = cursor + rel;
    let after_open = block_start + 3;
    let Some(end_rel) = text[after_open..].find("*/") else {
      break;
    };
    let raw_comment = &text[after_open..after_open + end_rel];
    let after_close = after_open + end_rel + 2;
    cursor = after_close;
    // Fast check: kerneldoc header comments start with `func_name() - ` or precede a C prototype.
    let mut lines: Vec<&str> = Vec::new();
    let mut kdoc_sym: Option<String> = None;
    for l in raw_comment.lines().take(32) {
      let c = l.trim().trim_start_matches('*').trim();
      if c.is_empty() {
        continue;
      }
      if kdoc_sym.is_none()
        && let Some(dash) = c.find("() - ")
        && dash < 80
      {
        let cand = c[..dash].trim();
        if cand.len() >= 2
          && cand
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
          kdoc_sym = Some(cand.to_string());
        }
      }
      lines.push(c);
    }
    if lines.is_empty() {
      continue;
    }
    let sym = kdoc_sym.or_else(|| {
      // Peek at the next non-empty, non-attribute line for `ret name(`.
      let tail = &text[after_close..text.len().min(after_close + 256)];
      for line in tail.lines().take(5) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') && !t.starts_with("#define ") {
          continue;
        }
        if let Some(rest) = t.strip_prefix("#define ") {
          let name = rest.split(['(', ' ', '\t']).next().unwrap_or("");
          if name.len() >= 2
            && name
              .bytes()
              .all(|b| b.is_ascii_alphanumeric() || b == b'_')
          {
            return Some(name.to_string());
          }
          return None;
        }
        if let Some(lparen) = t.find('(') {
          let before = t[..lparen].trim();
          let tok = before.split_whitespace().last()?.trim_start_matches('*');
          if tok.len() >= 2
            && tok
              .bytes()
              .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !matches!(tok, "if" | "for" | "while" | "switch" | "return" | "sizeof")
          {
            return Some(tok.to_string());
          }
        }
        break;
      }
      None
    });
    if let Some(sym) = sym {
      let summary = clean_doc_sentence(&lines.join(" "));
      if summary.split_whitespace().count() >= 3 {
        out.push((sym, summary));
      }
    }
  }
  out
}

/// Deterministically collect external symbol docs from:
/// 1. `Doc/**/*.rst` and `Documentation/**/*.rst` (if present under the corpus root),
/// 2. `.h`/`.hpp` header prototype doc comments (`/** ... */`), and
/// 3. `PyDoc_STRVAR(...)` blocks in `.c` files.
///
/// Tie-breaking is deterministic by lexicographically smallest source path.
fn collect_external_docs(
  kg: &Kg,
  runs: &[FileRun],
  pack: Option<&crate::PackReader>,
) -> HashMap<String, String> {
  let mut rst_files: Vec<std::path::PathBuf> = Vec::new();
  let root = crate::embedding_root(kg);
  if !root.is_empty() {
    let root_path = Path::new(&root);
    for sub in ["Doc", "Documentation"] {
      let doc_dir = root_path.join(sub);
      if doc_dir.is_dir() {
        let mut stack = vec![doc_dir];
        while let Some(d) = stack.pop() {
          let Ok(entries) = fs::read_dir(&d) else {
            continue;
          };
          for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
              stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rst") {
              rst_files.push(p);
            }
          }
        }
      }
    }
  }
  rst_files.sort();
  // Cap to 4,000 .rst files so warm time stays tiny even on huge doc trees.
  rst_files.truncate(4000);

  let rst_groups: Vec<(String, Vec<(String, String)>)> = rst_files
    .par_iter()
    .filter_map(|p| {
      let meta = fs::metadata(p).ok()?;
      if meta.len() > 2 * 1024 * 1024 {
        return None;
      }
      let text = fs::read_to_string(p).ok()?;
      let pairs = extract_rst_docs(&text);
      if pairs.is_empty() {
        None
      } else {
        Some((p.to_string_lossy().into_owned(), pairs))
      }
    })
    .collect();

  // Header prototype kerneldoc/doxygen & PyDoc_STRVAR from indexed .h/.hpp/.c files.
  let code_groups: Vec<(String, Vec<(String, String)>)> = runs
    .par_iter()
    .filter(|run| {
      run.path.ends_with(".h")
        || run.path.ends_with(".hpp")
        || run.path.ends_with(".c")
    })
    .filter(|run| !is_test_path(&run.path))
    .map_init(
      || Vec::<u8>::with_capacity(16 * 1024),
      |buf, run| {
        let file_too_big = pack
          .and_then(|p| p.get(&run.path))
          .and_then(vorpal_ingest::peek_product_stamps)
          .is_some_and(|(size, _)| size > trigrams::MAX_INDEXED_FILE_BYTES);
        if file_too_big {
          return None;
        }
        if !matches!(
          crate::read_indexed_source_into(pack, &run.path, buf),
          Ok(crate::IndexedReadVerdict::Verified) | Ok(crate::IndexedReadVerdict::Unverified)
        ) {
          return None;
        }
        let text = String::from_utf8_lossy(buf);
        let mut pairs = Vec::new();
        if run.path.ends_with(".h") || run.path.ends_with(".hpp") {
          if text.contains("/**") {
            pairs.extend(extract_header_doc_prototypes(&text));
          }
        } else if text.contains("PyDoc_STRVAR(") {
          pairs.extend(extract_pydoc_strvars(&text));
        }
        if pairs.is_empty() {
          None
        } else {
          Some((run.path.clone(), pairs))
        }
      },
    )
    .flatten()
    .collect();

  // Deterministic merge: prefer header/PyDoc docs first, then .rst docs (filling any gap
  // or replacing shorter summaries), sorted by source path.
  let mut map: HashMap<String, String> = HashMap::new();
  let mut code_groups = code_groups;
  code_groups.sort_by(|a, b| a.0.cmp(&b.0));
  for (_, pairs) in code_groups {
    for (sym, doc) in pairs {
      map.entry(sym).or_insert(doc);
    }
  }
  let mut rst_groups = rst_groups;
  rst_groups.sort_by(|a, b| a.0.cmp(&b.0));
  for (_, pairs) in rst_groups {
    for (sym, doc) in pairs {
      map.entry(sym).or_insert(doc);
    }
  }
  map
}

/// Backing storage for [`SketchSidecar`]: owned buffers immediately after `build()`, or
/// zero-copy `vorpal_mem::MappedStore` after `load()` (eliminating ~294 MiB permanent heap
/// copies and ~588 MiB open peak on the Linux kernel).
enum SketchStorage {
  Owned {
    doc_offsets: Vec<u32>,
    sketch_offsets: Vec<u32>,
    doc_blob: Vec<u8>,
    sketch_blob: Vec<u8>,
  },
  Mapped {
    store: vorpal_mem::MappedStore,
    doc_off_start: usize,
    sketch_off_start: usize,
    doc_blob_start: usize,
    sketch_blob_start: usize,
    end: usize,
  },
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
  u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Persisted per-definition behaviour sketches and doc sentences.
pub struct SketchSidecar {
  stamp: u64,
  node_count: usize,
  storage: SketchStorage,
}

impl SketchSidecar {
  pub fn stamp(&self) -> u64 {
    self.stamp
  }

  /// Leading doc comment / docstring first sentence for `id` (empty if none).
  pub fn doc_sentence(&self, id: u64) -> &str {
    let i = id as usize;
    if i >= self.node_count {
      return "";
    }
    match &self.storage {
      SketchStorage::Owned {
        doc_offsets,
        doc_blob,
        ..
      } => {
        let start = doc_offsets[i] as usize;
        let end = doc_offsets[i + 1] as usize;
        std::str::from_utf8(&doc_blob[start..end]).unwrap_or("")
      }
      SketchStorage::Mapped {
        store,
        doc_off_start,
        doc_blob_start,
        sketch_blob_start,
        ..
      } => {
        let mmap = store.as_bytes();
        let start = read_u32_le(mmap, doc_off_start + i * 4) as usize;
        let end = read_u32_le(mmap, doc_off_start + (i + 1) * 4) as usize;
        if end < start || doc_blob_start + end > *sketch_blob_start {
          return "";
        }
        std::str::from_utf8(&mmap[doc_blob_start + start..doc_blob_start + end]).unwrap_or("")
      }
    }
  }

  /// Full behaviour sketch for `id` (doc sentence + non-hub callees + string literals).
  pub fn sketch(&self, id: u64) -> &str {
    let i = id as usize;
    if i >= self.node_count {
      return "";
    }
    match &self.storage {
      SketchStorage::Owned {
        sketch_offsets,
        sketch_blob,
        ..
      } => {
        let start = sketch_offsets[i] as usize;
        let end = sketch_offsets[i + 1] as usize;
        std::str::from_utf8(&sketch_blob[start..end]).unwrap_or("")
      }
      SketchStorage::Mapped {
        store,
        sketch_off_start,
        sketch_blob_start,
        end: file_end,
        ..
      } => {
        let mmap = store.as_bytes();
        let start = read_u32_le(mmap, sketch_off_start + i * 4) as usize;
        let end = read_u32_le(mmap, sketch_off_start + (i + 1) * 4) as usize;
        if end < start || sketch_blob_start + end > *file_end {
          return "";
        }
        std::str::from_utf8(&mmap[sketch_blob_start + start..sketch_blob_start + end])
          .unwrap_or("")
      }
    }
  }

  /// Build and atomically persist `sketch.bin` for `kg` in `dir`, stamped with `base_stamp`.
  pub fn build(kg: &Kg, dir: &Path, base_stamp: u64) -> std::io::Result<SketchSidecar> {
    vorpal_kg::phase_stamp("sketch: build start");
    let node_count = kg.node_count();
    let hub_cutoff = callee_hub_cutoff(node_count);
    let runs = crate::cached_runs(kg, Some(dir));
    let pack = crate::cached_pack(dir);
    let ext_docs = collect_external_docs(kg, &runs, pack.as_deref());

    // Parallel per-file extraction (each file read once, verified against the pack,
    // deterministic per-node output regardless of scheduling).
    let per_run: Vec<Vec<(u32, String, String)>> = runs
      .par_iter()
      .map_init(
        || Vec::<u8>::with_capacity(16 * 1024),
        |buf, run| {
          let mut rows = Vec::new();
          let file_too_big = pack
            .as_deref()
            .and_then(|p| p.get(&run.path))
            .and_then(vorpal_ingest::peek_product_stamps)
            .is_some_and(|(size, _)| size > trigrams::MAX_INDEXED_FILE_BYTES);
          let has_bytes = !file_too_big
            && matches!(
              crate::read_indexed_source_into(pack.as_deref(), &run.path, buf),
              Ok(crate::IndexedReadVerdict::Verified) | Ok(crate::IndexedReadVerdict::Unverified)
            );
          let bytes: Option<&[u8]> = has_bytes.then_some(buf.as_slice());
          let path_is_test = is_test_path(&run.path);
          // Extract file/module-level header summary ONCE per file — inherited into
          // `sketch` (never `doc_sentence`) by non-test definitions in this file.
          let file_doc = bytes
            .map(|b| file_header_doc(b, &run.path))
            .unwrap_or_default();
          let short_file_doc: String = file_doc
            .split_whitespace()
            .take(MAX_INHERITED_FILE_DOC_TOKENS)
            .collect::<Vec<_>>()
            .join(" ");

          for id in run.start..run.start + run.len as u64 {
            let node = NodeId::new(id);
            let Some(kind) = kg.node_kind(node) else {
              continue;
            };
            // Always skip File and Import. For Macro (6.1M `#define`s at kernel scale),
            // keep only DOCUMENTED macros (e.g. `kzalloc` with leading kerneldoc or
            // external `.rst`/header doc) so build time stays fast while documented API
            // macros become fully searchable!
            if matches!(kind, SymbolKind::File | SymbolKind::Import) {
              continue;
            }
            let span = kg.node_span(node).unwrap_or((0, 0));
            let (start, end) = (span.0 as usize, span.1 as usize);
            let self_name = kg.node_name(node).unwrap_or("");

            if kind == SymbolKind::Macro {
              let own_doc = if let Some(b) = bytes
                && end > start
              {
                clean_doc_sentence(&leading_comment(b, start, &run.path))
              } else {
                String::new()
              };
              let doc = if !own_doc.is_empty() {
                own_doc
              } else if !path_is_test
                && let Some(ext) = ext_docs.get(self_name)
              {
                ext.clone()
              } else {
                continue;
              };
              if doc.is_empty() {
                continue;
              }
              let sketch = doc.clone();
              rows.push((id as u32, doc, sketch));
              continue;
            }

            let own_doc = if let Some(b) = bytes {
              if end > start {
                let raw = leading_comment(b, start, &run.path);
                let raw = if raw.is_empty() {
                  body_docstring(b, (start, end))
                } else {
                  raw
                };
                clean_doc_sentence(&raw)
              } else {
                String::new()
              }
            } else {
              String::new()
            };

            // Attach external docs (`.rst`, sibling `.h` prototype docs, `PyDoc_STRVAR`)
            // when a non-test primary definition has no own doc (or terse < 5 words).
            let doc = if own_doc.split_whitespace().count() < 5
              && !path_is_test
              && matches!(
                kind,
                SymbolKind::Function
                  | SymbolKind::Method
                  | SymbolKind::Class
                  | SymbolKind::Struct
                  | SymbolKind::Interface
              )
              && let Some(ext) = ext_docs.get(self_name)
            {
              if own_doc.is_empty() {
                ext.clone()
              } else {
                format!("{own_doc} {ext}")
              }
            } else {
              own_doc
            };

            let callees = non_hub_callees(kg, node, hub_cutoff);
            let callers = non_hub_callers(kg, node, self_name, hub_cutoff);
            let str_tokens = if let Some(b) = bytes {
              if end > start {
                extract_string_tokens(b, (start, end))
              } else {
                Vec::new()
              }
            } else {
              Vec::new()
            };

            // Inherit full file/module header when own doc has < 5 words, and a concise
            // 18-word module summary for every non-test definition so module-level intent
            // (e.g. `//! Observed calls from runtime traces...`) reaches its primary types.
            let own_words = doc.split_whitespace().count();
            let inherited_file: &str = if file_doc.is_empty() {
              ""
            } else if own_words < 5 {
              &file_doc
            } else if !path_is_test {
              &short_file_doc
            } else {
              ""
            };

            if doc.is_empty()
              && inherited_file.is_empty()
              && callees.is_empty()
              && callers.is_empty()
              && str_tokens.is_empty()
            {
              continue;
            }
            let mut sketch = String::new();
            if !doc.is_empty() {
              sketch.push_str(&doc);
            }
            if !inherited_file.is_empty() {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(inherited_file);
            }
            for callee in &callees {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(callee);
            }
            for caller in &callers {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(caller);
            }
            for tok in &str_tokens {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(tok);
            }
            rows.push((id as u32, doc, sketch));
          }
          rows
        },
      )
      .collect();

    // Assemble dense per-node tables in deterministic ascending node-id order.
    let mut per_node: Vec<(String, String)> = vec![(String::new(), String::new()); node_count];
    for group in per_run {
      for (id, doc, sketch) in group {
        if let Some(slot) = per_node.get_mut(id as usize) {
          *slot = (doc, sketch);
        }
      }
    }

    let mut doc_offsets = Vec::with_capacity(node_count + 1);
    let mut sketch_offsets = Vec::with_capacity(node_count + 1);
    let mut doc_blob = Vec::new();
    let mut sketch_blob = Vec::new();
    doc_offsets.push(0u32);
    sketch_offsets.push(0u32);
    for (doc, sketch) in &per_node {
      // Guard against u32 overflow on absurdly large corpora (>4 GB of sketches).
      if doc_blob.len().saturating_add(doc.len()) <= u32::MAX as usize {
        doc_blob.extend_from_slice(doc.as_bytes());
      }
      if sketch_blob.len().saturating_add(sketch.len()) <= u32::MAX as usize {
        sketch_blob.extend_from_slice(sketch.as_bytes());
      }
      doc_offsets.push(doc_blob.len() as u32);
      sketch_offsets.push(sketch_blob.len() as u32);
    }

    let tmp = dir.join(format!("{FILE_NAME}.tmp"));
    let path = dir.join(FILE_NAME);
    {
      let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
      out.write_all(MAGIC)?;
      out.write_all(&VERSION.to_le_bytes())?;
      out.write_all(&base_stamp.to_le_bytes())?;
      out.write_all(&(node_count as u64).to_le_bytes())?;
      for &off in &doc_offsets {
        out.write_all(&off.to_le_bytes())?;
      }
      for &off in &sketch_offsets {
        out.write_all(&off.to_le_bytes())?;
      }
      out.write_all(&doc_blob)?;
      out.write_all(&sketch_blob)?;
      out.flush()?;
    }
    fs::rename(&tmp, &path)?;
    vorpal_kg::phase_stamp("sketch: build done");

    Ok(SketchSidecar {
      stamp: base_stamp,
      node_count,
      storage: SketchStorage::Owned {
        doc_offsets,
        sketch_offsets,
        doc_blob,
        sketch_blob,
      },
    })
  }

  /// Zero-copy mmap load of `sketch.bin` if present, version-matched, stamp-matched,
  /// and structurally sound.
  pub fn load(dir: &Path, expected_stamp: u64) -> Option<SketchSidecar> {
    let path = dir.join(FILE_NAME);
    let store = vorpal_mem::MappedStore::map_file(
      &path,
      vorpal_mem::StoreKind::VectorsFull,
      vorpal_mem::AccessPattern::Random,
      vorpal_mem::Hotness::Cold,
      &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
    )
    .ok()?;
    let mmap = store.as_bytes();
    if mmap.len() < HEADER_BYTES || &mmap[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(mmap[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    let stamp = u64::from_le_bytes(mmap[8..16].try_into().ok()?);
    if stamp != expected_stamp {
      return None;
    }
    let node_count = u64::from_le_bytes(mmap[16..24].try_into().ok()?) as usize;
    let offsets_count = node_count.checked_add(1)?;
    let offsets_bytes = offsets_count.checked_mul(4)?;
    let doc_off_start = HEADER_BYTES;
    let sketch_off_start = doc_off_start.checked_add(offsets_bytes)?;
    let doc_blob_start = sketch_off_start.checked_add(offsets_bytes)?;
    if mmap.len() < doc_blob_start {
      return None;
    }
    if read_u32_le(mmap, doc_off_start) != 0 || read_u32_le(mmap, sketch_off_start) != 0 {
      return None;
    }
    let doc_len = read_u32_le(mmap, doc_off_start + node_count * 4) as usize;
    let sketch_len = read_u32_le(mmap, sketch_off_start + node_count * 4) as usize;
    let sketch_blob_start = doc_blob_start.checked_add(doc_len)?;
    let end = sketch_blob_start.checked_add(sketch_len)?;
    if mmap.len() != end {
      return None;
    }
    // Full monotone verification for small files (<= 4 MiB); sampled stride check for large
    // files so cold offset pages never fault into RSS on open.
    if mmap.len() <= FULL_VALIDATE_MAX_BYTES {
      for i in 0..node_count {
        if read_u32_le(mmap, doc_off_start + i * 4)
          > read_u32_le(mmap, doc_off_start + (i + 1) * 4)
          || read_u32_le(mmap, sketch_off_start + i * 4)
            > read_u32_le(mmap, sketch_off_start + (i + 1) * 4)
        {
          return None;
        }
      }
    } else if node_count > 1 {
      let stride = (node_count / 64).max(1);
      let mut prev_doc = 0u32;
      let mut prev_sk = 0u32;
      let mut i = stride;
      while i <= node_count {
        let cur_doc = read_u32_le(mmap, doc_off_start + i * 4);
        let cur_sk = read_u32_le(mmap, sketch_off_start + i * 4);
        if cur_doc < prev_doc || cur_sk < prev_sk {
          return None;
        }
        prev_doc = cur_doc;
        prev_sk = cur_sk;
        i += stride;
      }
    }
    Some(SketchSidecar {
      stamp,
      node_count,
      storage: SketchStorage::Mapped {
        store,
        doc_off_start,
        sketch_off_start,
        doc_blob_start,
        sketch_blob_start,
        end,
      },
    })
  }
}

/// Whether `sketch.bin` exists with current version and `expected_stamp` (O(1) 24-byte read).
pub fn is_fresh(dir: &Path, expected_stamp: u64) -> bool {
  let Ok(mut file) = fs::File::open(dir.join(FILE_NAME)) else {
    return false;
  };
  let mut header = [0u8; HEADER_BYTES];
  if file.read_exact(&mut header).is_err() {
    return false;
  }
  &header[0..4] == MAGIC
    && u32::from_le_bytes(header[4..8].try_into().unwrap()) == VERSION
    && u64::from_le_bytes(header[8..16].try_into().unwrap()) == expected_stamp
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn doc_sentence_strips_tags_and_kerneldoc_prefixes() {
    assert_eq!(
      clean_doc_sentence("alloc_skb() - Allocate a socket buffer. @size: bytes to allocate."),
      "Allocate a socket buffer."
    );
    assert_eq!(
      clean_doc_sentence(
        "@brief Shrink oversized text before display. Keeps second sentence. Keeps third sentence. Drops fourth sentence."
      ),
      "Shrink oversized text before display. Keeps second sentence. Keeps third sentence."
    );
    assert_eq!(
      clean_doc_sentence("Compute e.g. CRC32 over payload.\nArgs: buf"),
      "Compute e.g. CRC32 over payload."
    );
    let header = b"// SPDX-License-Identifier: GPL-2.0\n/* Copyright 2026 Kernel\n * Page reclaim daemon and LRU scanning.\n */\nint kswapd(void) {}\n";
    assert_eq!(
      file_header_doc(header, "mm/vmscan.c"),
      "Page reclaim daemon and LRU scanning."
    );
  }

  #[test]
  fn python_docstring_and_string_tokens_extract_cleanly() {
    let py = b"def merge_runs(a, b):\n    \"\"\"Combine two sorted sequences.\n\n    Returns merged list.\n    \"\"\"\n    if not a:\n        raise ValueError(\"empty input sequence\")\n    return a + b\n";
    let doc = clean_doc_sentence(&body_docstring(py, (0, py.len())));
    assert_eq!(doc, "Combine two sorted sequences. Returns merged list.");
    let toks = extract_string_tokens(py, (0, py.len()));
    assert!(toks.contains(&"empty".to_string()), "{toks:?}");
    assert!(toks.contains(&"input".to_string()), "{toks:?}");
    assert!(toks.contains(&"sequence".to_string()), "{toks:?}");

    // Multi-line Python signature (e.g. `Lib/traceback.py:format_exception`).
    let multiline = b"def format_exception(\n    exc,\n    value=None,\n    limit=None,\n) -> list[str]:\n    \"\"\"Format a stack trace and the exception information.\"\"\"\n    return []\n";
    assert_eq!(
      clean_doc_sentence(&body_docstring(multiline, (0, multiline.len()))),
      "Format a stack trace and the exception information."
    );

    // Single-quoted Python docstring (e.g. `Lib/functools.py:cache`).
    let single = b"def cache(user_function, /):\n    'Simple lightweight unbounded cache.  Sometimes called \"memoize\".'\n    return lru_cache(maxsize=None)(user_function)\n";
    let single_doc = clean_doc_sentence(&body_docstring(single, (0, single.len())));
    assert!(single_doc.contains("memoize"), "{single_doc:?}");

    // Inline C leading body comment (e.g. `drop_gil`).
    let c_body = b"static void drop_gil(struct _ceval_runtime_state *ceval)\n{\n    int x = 0;\n    /* Release the global interpreter lock so another thread can run. */\n    x++;\n}\n";
    let c_doc = clean_doc_sentence(&body_docstring(c_body, (0, c_body.len())));
    assert!(c_doc.contains("global interpreter lock"), "{c_doc:?}");

    // External `.rst` + `PyDoc_STRVAR` + header kerneldoc parsing.
    let rst = ".. c:function:: PyObject* PyObject_GenericGetAttr(PyObject *o, PyObject *name)\n\n   Generic attribute getter function that handles descriptors and instance dicts.\n";
    let rst_docs = extract_rst_docs(rst);
    assert_eq!(rst_docs.len(), 1);
    assert_eq!(rst_docs[0].0, "PyObject_GenericGetAttr");
    assert!(rst_docs[0].1.contains("descriptors"));

    let pydoc = "PyDoc_STRVAR(dict_update__doc__, \"update([E, ]**F) -> None\\n--\\n\\nUpdate dictionary from mapping or iterable.\");";
    let pydocs = extract_pydoc_strvars(pydoc);
    assert_eq!(pydocs.len(), 1);
    assert_eq!(pydocs[0].0, "dict_update");
    assert!(pydocs[0].1.contains("Update dictionary"));

    let hdr = "/**\n * crypto_shash_digest() - calculate message digest for buffer\n * @desc: operational state handle\n */\nint crypto_shash_digest(struct shash_desc *desc);\n";
    let hdr_docs = extract_header_doc_prototypes(hdr);
    assert_eq!(hdr_docs.len(), 1);
    assert_eq!(hdr_docs[0].0, "crypto_shash_digest");
    assert!(hdr_docs[0].1.contains("message digest"));
  }

  #[test]
  fn sidecar_builds_round_trips_and_rejects_corruption() {
    let base = std::env::temp_dir().join(format!("vorpal-sketch-test-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("cache.rs"),
      "/// Compute how long until a cache entry expires.\n\
       pub fn ttl_remaining(now: u64) -> u64 { helper_clock(now) }\n\
       pub fn helper_clock(now: u64) -> u64 { let _ = \"expired_ttl_entry\"; now }\n",
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let built = SketchSidecar::build(&kg, &gen_dir, stamp).unwrap();
    assert!(is_fresh(&gen_dir, stamp));
    assert!(!is_fresh(&gen_dir, stamp ^ 1));
    let loaded = SketchSidecar::load(&gen_dir, stamp).expect("loads");
    let ttl_id = (0..kg.node_count() as u64)
      .find(|&i| kg.node_name(NodeId::new(i)) == Some("ttl_remaining"))
      .unwrap();
    assert_eq!(loaded.doc_sentence(ttl_id), "Compute how long until a cache entry expires.");
    assert!(loaded.sketch(ttl_id).contains("helper_clock"), "{}", loaded.sketch(ttl_id));
    assert_eq!(built.sketch(ttl_id), loaded.sketch(ttl_id));
    // Corrupt file returns None cleanly (no panic).
    let path = gen_dir.join(FILE_NAME);
    let mut bytes = fs::read(&path).unwrap();
    bytes.truncate(bytes.len() - 3);
    fs::write(&path, &bytes).unwrap();
    assert!(SketchSidecar::load(&gen_dir, stamp).is_none());
    let _ = fs::remove_dir_all(&base);
  }
}
