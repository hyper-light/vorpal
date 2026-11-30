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
use std::hash::{BuildHasher, Hasher};
use std::io::{Read as _, Write as _};
use std::path::Path;

use rayon::prelude::*;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::dense::leading_comment;
use crate::trigrams;

#[derive(Clone, Default)]
pub(crate) struct FastBuildHasher;

pub(crate) struct FastHasher(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl BuildHasher for FastBuildHasher {
  type Hasher = FastHasher;
  #[inline]
  fn build_hasher(&self) -> FastHasher {
    FastHasher(0)
  }
}

impl Hasher for FastHasher {
  #[inline]
  fn write(&mut self, mut bytes: &[u8]) {
    let mut h = self.0;
    while bytes.len() >= 8 {
      let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
      h = (h.rotate_left(5) ^ w).wrapping_mul(FX_K);
      bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
      let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
      h = (h.rotate_left(5) ^ w).wrapping_mul(FX_K);
      bytes = &bytes[4..];
    }
    if bytes.len() >= 2 {
      let w = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
      h = (h.rotate_left(5) ^ w).wrapping_mul(FX_K);
      bytes = &bytes[2..];
    }
    if let Some(&b) = bytes.first() {
      h = (h.rotate_left(5) ^ b as u64).wrapping_mul(FX_K);
    }
    self.0 = h;
  }

  #[inline]
  fn write_u8(&mut self, i: u8) {
    self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(FX_K);
  }

  #[inline]
  fn write_u32(&mut self, i: u32) {
    self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(FX_K);
  }

  #[inline]
  fn write_u64(&mut self, i: u64) {
    self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(FX_K);
  }

  #[inline]
  fn write_usize(&mut self, i: usize) {
    self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(FX_K);
  }

  #[inline]
  fn finish(&self) -> u64 {
    let mut h = self.0;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
  }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
pub(crate) type FastSet<K> = HashSet<K, FastBuildHasher>;

/// Streaming tokenizer matching `vorpal_ann::tokenize` byte-for-byte without per-token heap
/// allocation (borrows lowercase ASCII slices directly; reuses `scratch` only when lowercasing).
#[inline]
pub(crate) fn for_each_token(text: &str, scratch: &mut String, mut emit: impl FnMut(&str)) {
  if text.is_ascii() {
    let bytes = text.as_bytes();
    let mut start: Option<usize> = None;
    let mut has_upper = false;
    let mut prev_lower = false;
    for (i, &b) in bytes.iter().enumerate() {
      if b.is_ascii_alphanumeric() {
        let is_upper = b.is_ascii_uppercase();
        if is_upper && prev_lower && let Some(s) = start {
          if has_upper {
            scratch.clear();
            for &ch in &bytes[s..i] {
              scratch.push(ch.to_ascii_lowercase() as char);
            }
            emit(scratch.as_str());
          } else {
            emit(&text[s..i]);
          }
          start = Some(i);
          has_upper = true;
          prev_lower = false;
          continue;
        }
        if start.is_none() {
          start = Some(i);
          has_upper = is_upper;
        } else if is_upper {
          has_upper = true;
        }
        prev_lower = b.is_ascii_lowercase() || b.is_ascii_digit();
      } else {
        if let Some(s) = start.take() {
          if has_upper {
            scratch.clear();
            for &ch in &bytes[s..i] {
              scratch.push(ch.to_ascii_lowercase() as char);
            }
            emit(scratch.as_str());
          } else {
            emit(&text[s..i]);
          }
          has_upper = false;
        }
        prev_lower = false;
      }
    }
    if let Some(s) = start {
      if has_upper {
        scratch.clear();
        for &ch in &bytes[s..] {
          scratch.push(ch.to_ascii_lowercase() as char);
        }
        emit(scratch.as_str());
      } else {
        emit(&text[s..]);
      }
    }
    return;
  }

  scratch.clear();
  let mut prev_lower = false;
  for c in text.chars() {
    if c.is_alphanumeric() {
      if c.is_uppercase() && prev_lower && !scratch.is_empty() {
        emit(scratch.as_str());
        scratch.clear();
      }
      scratch.extend(c.to_lowercase());
      prev_lower = c.is_lowercase() || c.is_numeric();
    } else {
      if !scratch.is_empty() {
        emit(scratch.as_str());
        scratch.clear();
      }
      prev_lower = false;
    }
  }
  if !scratch.is_empty() {
    emit(scratch.as_str());
    scratch.clear();
  }
}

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

#[inline]
fn starts_with_ascii_ci(haystack: &str, prefix: &str) -> bool {
  haystack.len() >= prefix.len()
    && haystack.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

#[inline]
fn ends_with_ascii_ci(haystack: &str, suffix: &str) -> bool {
  haystack.len() >= suffix.len()
    && haystack.as_bytes()[haystack.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

/// Whether `path` looks like a test file across common repository layouts (zero allocation).
pub(crate) fn is_test_path(path: &str) -> bool {
  let mut last = path;
  for seg in path.split('/') {
    last = seg;
    if seg.eq_ignore_ascii_case("test")
      || seg.eq_ignore_ascii_case("tests")
      || seg.eq_ignore_ascii_case("__tests__")
      || seg.eq_ignore_ascii_case("spec")
      || seg.eq_ignore_ascii_case("specs")
      || seg.eq_ignore_ascii_case("selftests")
    {
      return true;
    }
  }
  starts_with_ascii_ci(last, "test_")
    || ends_with_ascii_ci(last, "_test.rs")
    || ends_with_ascii_ci(last, "_test.go")
    || ends_with_ascii_ci(last, "_test.py")
    || ends_with_ascii_ci(last, "_test.c")
    || ends_with_ascii_ci(last, "_test.cc")
    || ends_with_ascii_ci(last, "_test.cpp")
    || ends_with_ascii_ci(last, ".test.ts")
    || ends_with_ascii_ci(last, ".test.tsx")
    || ends_with_ascii_ci(last, ".test.js")
    || ends_with_ascii_ci(last, ".test.jsx")
    || ends_with_ascii_ci(last, ".spec.ts")
    || ends_with_ascii_ci(last, ".spec.js")
    || ends_with_ascii_ci(last, "test.java")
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

fn extract_string_tokens_into(
  bytes: &[u8],
  span: (usize, usize),
  tok_scratch: &mut String,
  out: &mut Vec<String>,
) {
  out.clear();
  let end = span.1.min(bytes.len());
  let start = span.0.min(end);
  if end <= start {
    return;
  }
  let slice = &bytes[start..end.min(start + MAX_BODY_SCAN_BYTES)];
  let mut i = 0usize;
  while i < slice.len() && out.len() < MAX_STRING_TOKENS {
    let Some(rel_q) = memchr::memchr2(b'"', b'\'', &slice[i..]) else {
      break;
    };
    i += rel_q;
    let quote = slice[i];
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
    if quote == b'\'' && lit_end.saturating_sub(lit_start) < 4 {
      continue;
    }
    if lit_end <= lit_start || lit_end - lit_start > 160 {
      continue;
    }
    let Ok(lit) = std::str::from_utf8(&slice[lit_start..lit_end]) else {
      continue;
    };
    let cleaned_owned;
    let src_text = if memchr::memchr(b'\\', lit.as_bytes()).is_some() {
      cleaned_owned = lit.replace("\\n", " ").replace("\\t", " ");
      cleaned_owned.as_str()
    } else {
      lit
    };
    for_each_token(src_text, tok_scratch, |tok| {
      if out.len() >= MAX_STRING_TOKENS {
        return;
      }
      if tok.len() < 3 || tok.len() > 32 {
        return;
      }
      if !tok.bytes().any(|b| b.is_ascii_alphabetic()) || tok.starts_with("0x") {
        return;
      }
      if !out.iter().any(|existing| existing == tok) {
        out.push(tok.to_string());
      }
    });
  }
}

/// Extract up to [`MAX_STRING_TOKENS`] distinct alphabetic tokens (len ≥ 3) from quoted
/// string literals inside `bytes[span.0..span.1]` (bounded to [`MAX_BODY_SCAN_BYTES`]).
#[cfg(test)]
pub(crate) fn extract_string_tokens(bytes: &[u8], span: (usize, usize)) -> Vec<String> {
  let mut out = Vec::new();
  let mut scratch = String::new();
  extract_string_tokens_into(bytes, span, &mut scratch, &mut out);
  out
}

/// Every node's referential in-degree (the [`Kg::in_degree_referential`] edge families),
/// saturated at `hub_cutoff + 1`: exact for every non-hub and `> hub_cutoff` exactly for
/// hubs. One pass over the CSC type tags, so per-edge hub checks never rescan a hub's row.
fn bounded_referential_in_degrees(kg: &Kg, hub_cutoff: usize) -> Vec<u32> {
  let cap = (hub_cutoff.min(u32::MAX as usize - 1) as u32) + 1;
  (0..kg.node_count())
    .into_par_iter()
    .map(|id| {
      let mut count = 0u32;
      for &tag in kg.in_edge_types_of(NodeId::new(id as u64)) {
        if matches!(
          EdgeType(tag).base(),
          EdgeType::CALLS
            | EdgeType::REFERENCES
            | EdgeType::IMPORTS
            | EdgeType::IMPLEMENTS
            | EdgeType::OF_TYPE
            | EdgeType::OVERRIDES
            | EdgeType::REQUESTS
            | EdgeType::NOTIFIES
        ) {
          count += 1;
          if count >= cap {
            break;
          }
        }
      }
      count
    })
    .collect()
}

/// `(key, node_id)`: the sort key a sketch neighbour list is ranked by, ascending.
type NeighbourRank = (usize, u64);

/// The `K` best distinct names under a [`NeighbourRank`], kept in one streaming pass. Equal
/// to sorting every candidate by rank, keeping each name's first occurrence and truncating
/// to `K` — a rank names one node, so distinct names never tie and each name's entry
/// holds its best rank.
struct TopDistinctNames<'kg, const K: usize> {
  ranked: Vec<(NeighbourRank, &'kg str)>,
}

impl<'kg, const K: usize> TopDistinctNames<'kg, K> {
  fn new() -> Self {
    Self {
      ranked: Vec::with_capacity(K + 1),
    }
  }

  fn clear(&mut self) {
    self.ranked.clear();
  }

  fn is_empty(&self) -> bool {
    self.ranked.is_empty()
  }

  fn names(&self) -> impl Iterator<Item = &'kg str> + '_ {
    self.ranked.iter().map(|&(_, name)| name)
  }

  /// Whether a candidate at `rank` can change the result. Once `K` names are held, a rank
  /// no better than the K-th can neither displace it nor improve a held name's rank, so
  /// callers skip such candidates before resolving their names.
  fn admits(&self, rank: NeighbourRank) -> bool {
    self.ranked.len() < K || self.ranked.last().is_some_and(|&(worst, _)| rank < worst)
  }

  fn offer(&mut self, rank: NeighbourRank, name: &'kg str) {
    match self.ranked.iter().position(|&(_, held)| held == name) {
      Some(at) if rank < self.ranked[at].0 => {
        self.ranked.remove(at);
      }
      Some(_) => return,
      None if !self.admits(rank) => return,
      None => {}
    }
    let at = self.ranked.partition_point(|&(held, _)| held < rank);
    self.ranked.insert(at, (rank, name));
    self.ranked.truncate(K);
  }
}

/// Top non-hub callees of `id`: outgoing `CALLS` targets whose referential in-degree (read
/// from `ref_in_deg`, built by [`bounded_referential_in_degrees`] for this `hub_cutoff`) is
/// ≤ `hub_cutoff`, ranked by `(in_degree_referential asc, target_id asc)`, deduped by name.
fn non_hub_callees_into<'kg>(
  kg: &'kg Kg,
  ref_in_deg: &[u32],
  id: NodeId,
  hub_cutoff: usize,
  top: &mut TopDistinctNames<'kg, MAX_CALLEES>,
) {
  top.clear();
  let u = id.raw() as u32;
  for (&target, &tag) in kg
    .graph_out_targets(u)
    .iter()
    .zip(kg.graph_out_edge_types(u))
  {
    if EdgeType(tag).base() != EdgeType::CALLS || target == u {
      continue;
    }
    let Some(&deg) = ref_in_deg.get(target as usize) else {
      continue;
    };
    let rank = (deg as usize, u64::from(target));
    if rank.0 > hub_cutoff || !top.admits(rank) {
      continue;
    }
    let target = NodeId::new(rank.1);
    let Some(t_kind) = kg.node_kind(target) else {
      continue;
    };
    if matches!(t_kind, SymbolKind::File | SymbolKind::Import) {
      continue;
    }
    let Some(name) = kg.node_name(target) else {
      continue;
    };
    if name.is_empty() {
      continue;
    }
    top.offer(rank, name);
  }
}

/// Top specific non-hub callers of `id`: incoming `CALLS` sources with `out_degree <=
/// MAX_CALLER_OUT_DEGREE` and referential in-degree (from `ref_in_deg`, as for
/// [`non_hub_callees_into`]) ≤ `hub_cutoff`, ranked by `(out_degree asc, caller_id asc)`,
/// deduped by name and excluding `self_name` — reverse domain context.
fn non_hub_callers_into<'kg>(
  kg: &'kg Kg,
  ref_in_deg: &[u32],
  id: NodeId,
  self_name: &str,
  hub_cutoff: usize,
  top: &mut TopDistinctNames<'kg, MAX_CALLERS>,
) {
  top.clear();
  let graph = kg.graph();
  let u = id.raw() as u32;
  for (&caller, &tag) in graph.in_targets(u).iter().zip(graph.in_edge_types(u)) {
    if EdgeType(tag).base() != EdgeType::CALLS || caller == u {
      continue;
    }
    let rank = (graph.out_degree(caller), u64::from(caller));
    if rank.0 > MAX_CALLER_OUT_DEGREE || !top.admits(rank) {
      continue;
    }
    let Some(&deg) = ref_in_deg.get(caller as usize) else {
      continue;
    };
    if deg as usize > hub_cutoff {
      continue;
    }
    let caller = NodeId::new(rank.1);
    let Some(c_kind) = kg.node_kind(caller) else {
      continue;
    };
    if matches!(c_kind, SymbolKind::File | SymbolKind::Import) {
      continue;
    }
    let Some(name) = kg.node_name(caller) else {
      continue;
    };
    if name.is_empty() || name == self_name {
      continue;
    }
    top.offer(rank, name);
  }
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

/// Collect Sphinx `.rst` symbol docs from `Doc/**/*.rst` and `Documentation/**/*.rst` under
/// the corpus root, sorted by path for deterministic tie-breaking.
fn collect_rst_docs(kg: &Kg) -> Vec<(String, Vec<(String, String)>)> {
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
  rst_files.truncate(4000);

  let mut rst_groups: Vec<(String, Vec<(String, String)>)> = rst_files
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
  rst_groups.sort_by(|a, b| a.0.cmp(&b.0));
  rst_groups
}

#[derive(Clone, Copy)]
struct RunEntry {
  rel_id: u32,
  doc_off: u32,
  doc_len: u32,
  sk_off: u32,
  sk_len: u32,
}

#[derive(Clone, Copy)]
struct ExtCandidate {
  rel_id: u32,
  entry_pos: u32,
  own_doc_off: u32,
  own_doc_len: u32,
  tail_off: u32,
  tail_len: u32,
}

struct RunChunk {
  path_is_test: bool,
  has_undoc_macros: bool,
  file_doc: String,
  short_file_doc: String,
  doc_arena: Vec<u8>,
  sketch_arena: Vec<u8>,
  entries: Vec<RunEntry>,
  ext_candidates: Vec<ExtCandidate>,
  code_ext_pairs: Vec<(String, String)>,
}

#[inline]
fn write_u32_slice_le(out: &mut impl std::io::Write, slice: &[u32]) -> std::io::Result<()> {
  #[cfg(target_endian = "little")]
  {
    out.write_all(bytemuck::cast_slice(slice))
  }
  #[cfg(not(target_endian = "little"))]
  {
    for &v in slice {
      out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
  }
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
  u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Persisted per-definition behaviour sketches and doc sentences (always zero-copy mmap).
pub struct SketchSidecar {
  stamp: u64,
  node_count: usize,
  store: vorpal_mem::MappedStore,
  doc_off_start: usize,
  sketch_off_start: usize,
  doc_blob_start: usize,
  sketch_blob_start: usize,
  end: usize,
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
    let mmap = self.store.as_bytes();
    let start = read_u32_le(mmap, self.doc_off_start + i * 4) as usize;
    let end = read_u32_le(mmap, self.doc_off_start + (i + 1) * 4) as usize;
    if end < start || self.doc_blob_start + end > self.sketch_blob_start {
      return "";
    }
    std::str::from_utf8(&mmap[self.doc_blob_start + start..self.doc_blob_start + end])
      .unwrap_or("")
  }

  /// Full behaviour sketch for `id` (doc sentence + non-hub callees + string literals).
  pub fn sketch(&self, id: u64) -> &str {
    let i = id as usize;
    if i >= self.node_count {
      return "";
    }
    let mmap = self.store.as_bytes();
    let start = read_u32_le(mmap, self.sketch_off_start + i * 4) as usize;
    let end = read_u32_le(mmap, self.sketch_off_start + (i + 1) * 4) as usize;
    if end < start || self.sketch_blob_start + end > self.end {
      return "";
    }
    std::str::from_utf8(&mmap[self.sketch_blob_start + start..self.sketch_blob_start + end])
      .unwrap_or("")
  }

  /// Build and atomically persist `sketch.bin` for `kg` in `dir`, stamped with `base_stamp`.
  pub fn build(kg: &Kg, dir: &Path, base_stamp: u64) -> std::io::Result<SketchSidecar> {
    vorpal_kg::phase_stamp("sketch: build start");
    let node_count = kg.node_count();
    let hub_cutoff = callee_hub_cutoff(node_count);
    let runs = crate::cached_runs(kg, Some(dir));
    let pack = crate::cached_pack(dir);
    let kind_lookup = kg.kind_tag_lookup();
    let file_tag = SymbolKind::File.tag();
    let import_tag = SymbolKind::Import.tag();
    let macro_tag = SymbolKind::Macro.tag();

    let ref_in_deg = bounded_referential_in_degrees(kg, hub_cutoff);
    // Pass 1: read each source file ONCE in parallel (extracting header/PyDoc external docs
    // and per-node sketches into compact per-run arenas) alongside `.rst` doc collection.
    type DocFilePairs = (String, Vec<(String, String)>);
    let (rst_groups, mut run_chunks): (Vec<DocFilePairs>, Vec<RunChunk>) =
      rayon::join(
        || collect_rst_docs(kg),
        || {
          runs
            .par_iter()
            .map_init(
              || {
                (
                  Vec::<u8>::with_capacity(16 * 1024),
                  String::with_capacity(64),
                  TopDistinctNames::<MAX_CALLEES>::new(),
                  TopDistinctNames::<MAX_CALLERS>::new(),
                  Vec::<String>::with_capacity(MAX_STRING_TOKENS),
                  String::with_capacity(128),
                )
              },
              |(buf, tok_scratch, callees, callers, str_tokens, tail_buf), run| {
                let file_too_big = pack
                  .as_deref()
                  .and_then(|p| p.get(&run.path))
                  .and_then(vorpal_ingest::peek_product_stamps)
                  .is_some_and(|(size, _)| size > trigrams::MAX_INDEXED_FILE_BYTES);
                let has_bytes = !file_too_big
                  && matches!(
                    crate::read_indexed_source_into(pack.as_deref(), &run.path, buf),
                    Ok(crate::IndexedReadVerdict::Verified)
                      | Ok(crate::IndexedReadVerdict::Unverified)
                  );
                let bytes: Option<&[u8]> = has_bytes.then_some(buf.as_slice());
                let path_is_test = is_test_path(&run.path);

                let mut code_ext_pairs = Vec::new();
                if let Some(b) = bytes
                  && !path_is_test
                {
                  if run.path.ends_with(".h") || run.path.ends_with(".hpp") {
                    if memchr::memmem::find(b, b"/**").is_some() {
                      let text = String::from_utf8_lossy(b);
                      code_ext_pairs = extract_header_doc_prototypes(&text);
                    }
                  } else if run.path.ends_with(".c")
                    && memchr::memmem::find(b, b"PyDoc_STRVAR(").is_some()
                  {
                    let text = String::from_utf8_lossy(b);
                    code_ext_pairs = extract_pydoc_strvars(&text);
                  }
                }

                let file_doc = bytes
                  .map(|b| file_header_doc(b, &run.path))
                  .unwrap_or_default();
                let short_file_doc: String = if file_doc.is_empty() {
                  String::new()
                } else {
                  file_doc
                    .split_whitespace()
                    .take(MAX_INHERITED_FILE_DOC_TOKENS)
                    .collect::<Vec<_>>()
                    .join(" ")
                };

                let mut doc_arena: Vec<u8> = Vec::new();
                let mut sketch_arena: Vec<u8> = Vec::new();
                let mut entries: Vec<RunEntry> = Vec::new();
                let mut ext_candidates: Vec<ExtCandidate> = Vec::new();
                let mut has_undoc_macros = false;

                for rel_id in 0..run.len {
                  let id = run.start + rel_id as u64;
                  let node = NodeId::new(id);
                  let kind = match &kind_lookup {
                    Some(kl) => match kl.get(id) {
                      Some(tag) if tag == file_tag || tag == import_tag => continue,
                      Some(tag) if tag == macro_tag => SymbolKind::Macro,
                      Some(_) => match kg.node_kind(node) {
                        Some(k) => k,
                        None => continue,
                      },
                      None => continue,
                    },
                    None => match kg.node_kind(node) {
                      Some(SymbolKind::File | SymbolKind::Import) => continue,
                      Some(k) => k,
                      None => continue,
                    },
                  };

                  let span = kg.node_span(node).unwrap_or((0, 0));
                  let (start, end) = (span.0 as usize, span.1 as usize);

                  if kind == SymbolKind::Macro {
                    let own_doc = if let Some(b) = bytes
                      && end > start
                    {
                      clean_doc_sentence(&leading_comment(b, start, &run.path))
                    } else {
                      String::new()
                    };
                    if !own_doc.is_empty() {
                      let doc_off = doc_arena.len() as u32;
                      doc_arena.extend_from_slice(own_doc.as_bytes());
                      let sk_off = sketch_arena.len() as u32;
                      sketch_arena.extend_from_slice(own_doc.as_bytes());
                      entries.push(RunEntry {
                        rel_id,
                        doc_off,
                        doc_len: own_doc.len() as u32,
                        sk_off,
                        sk_len: own_doc.len() as u32,
                      });
                    } else if !path_is_test {
                      has_undoc_macros = true;
                    }
                    continue;
                  }

                  let self_name = kg.node_name(node).unwrap_or("");
                  let own_doc = if let Some(b) = bytes
                    && end > start
                  {
                    let raw = leading_comment(b, start, &run.path);
                    let raw = if raw.is_empty() {
                      body_docstring(b, (start, end))
                    } else {
                      raw
                    };
                    clean_doc_sentence(&raw)
                  } else {
                    String::new()
                  };

                  non_hub_callees_into(kg, &ref_in_deg, node, hub_cutoff, callees);
                  non_hub_callers_into(kg, &ref_in_deg, node, self_name, hub_cutoff, callers);
                  if let Some(b) = bytes
                    && end > start
                  {
                    extract_string_tokens_into(b, (start, end), tok_scratch, str_tokens);
                  } else {
                    str_tokens.clear();
                  }

                  let own_words = own_doc.split_whitespace().count();
                  let ext_eligible = own_words < 5
                    && !path_is_test
                    && matches!(
                      kind,
                      SymbolKind::Function
                        | SymbolKind::Method
                        | SymbolKind::Class
                        | SymbolKind::Struct
                        | SymbolKind::Interface
                    );

                  let inherited_file: &str = if file_doc.is_empty() {
                    ""
                  } else if own_words < 5 {
                    &file_doc
                  } else if !path_is_test {
                    &short_file_doc
                  } else {
                    ""
                  };

                  if own_doc.is_empty()
                    && inherited_file.is_empty()
                    && callees.is_empty()
                    && callers.is_empty()
                    && str_tokens.is_empty()
                  {
                    if ext_eligible {
                      ext_candidates.push(ExtCandidate {
                        rel_id,
                        entry_pos: u32::MAX,
                        own_doc_off: 0,
                        own_doc_len: 0,
                        tail_off: 0,
                        tail_len: 0,
                      });
                    }
                    continue;
                  }

                  let doc_off = doc_arena.len() as u32;
                  doc_arena.extend_from_slice(own_doc.as_bytes());

                  let sk_off = sketch_arena.len() as u32;
                  if !own_doc.is_empty() {
                    sketch_arena.extend_from_slice(own_doc.as_bytes());
                  }
                  if !inherited_file.is_empty() {
                    if sketch_arena.len() > sk_off as usize {
                      sketch_arena.push(b' ');
                    }
                    sketch_arena.extend_from_slice(inherited_file.as_bytes());
                  }

                  tail_buf.clear();
                  for callee in callees.names() {
                    if !tail_buf.is_empty() {
                      tail_buf.push(' ');
                    }
                    tail_buf.push_str(callee);
                  }
                  for caller in callers.names() {
                    if !tail_buf.is_empty() {
                      tail_buf.push(' ');
                    }
                    tail_buf.push_str(caller);
                  }
                  for tok in str_tokens.iter() {
                    if !tail_buf.is_empty() {
                      tail_buf.push(' ');
                    }
                    tail_buf.push_str(tok);
                  }
                  let tail_off = if !tail_buf.is_empty() {
                    if sketch_arena.len() > sk_off as usize {
                      sketch_arena.push(b' ');
                    }
                    let off = sketch_arena.len() as u32;
                    sketch_arena.extend_from_slice(tail_buf.as_bytes());
                    off
                  } else {
                    0
                  };
                  let sk_len = (sketch_arena.len() - sk_off as usize) as u32;
                  let entry_pos = entries.len() as u32;
                  entries.push(RunEntry {
                    rel_id,
                    doc_off,
                    doc_len: own_doc.len() as u32,
                    sk_off,
                    sk_len,
                  });
                  if ext_eligible {
                    ext_candidates.push(ExtCandidate {
                      rel_id,
                      entry_pos,
                      own_doc_off: doc_off,
                      own_doc_len: own_doc.len() as u32,
                      tail_off,
                      tail_len: tail_buf.len() as u32,
                    });
                  }
                }

                let keep_file_doc = !ext_candidates.is_empty();
                RunChunk {
                  path_is_test,
                  has_undoc_macros,
                  file_doc: if keep_file_doc { file_doc } else { String::new() },
                  short_file_doc: if keep_file_doc {
                    short_file_doc
                  } else {
                    String::new()
                  },
                  doc_arena,
                  sketch_arena,
                  entries,
                  ext_candidates,
                  code_ext_pairs,
                }
              },
            )
            .collect()
        },
      );
    drop(ref_in_deg);

    // Pass 2: deterministic merge of external docs (header/PyDoc first, then `.rst`), sorted by path.
    let mut code_groups: Vec<(&str, Vec<(String, String)>)> = runs
      .iter()
      .zip(run_chunks.iter_mut())
      .filter_map(|(run, chunk)| {
        let pairs = std::mem::take(&mut chunk.code_ext_pairs);
        (!pairs.is_empty()).then_some((run.path.as_str(), pairs))
      })
      .collect();
    code_groups.sort_by(|a, b| a.0.cmp(b.0));

    let mut ext_docs: FastMap<String, String> = FastMap::default();
    for (_, pairs) in code_groups {
      for (sym, doc) in pairs {
        ext_docs.entry(sym).or_insert(doc);
      }
    }
    for (_, pairs) in rst_groups {
      for (sym, doc) in pairs {
        ext_docs.entry(sym).or_insert(doc);
      }
    }

    // Pass 3: attach external docs in parallel without re-reading source files.
    if !ext_docs.is_empty() {
      run_chunks
        .par_iter_mut()
        .zip(runs.par_iter())
        .for_each(|(chunk, run)| {
          if chunk.path_is_test || (!chunk.has_undoc_macros && chunk.ext_candidates.is_empty()) {
            chunk.file_doc = String::new();
            chunk.short_file_doc = String::new();
            chunk.ext_candidates = Vec::new();
            return;
          }
          let mut new_entries: Vec<RunEntry> = Vec::new();
          if chunk.has_undoc_macros {
            let mut ep = 0usize;
            for rel_id in 0..run.len {
              while ep < chunk.entries.len() && chunk.entries[ep].rel_id < rel_id {
                ep += 1;
              }
              if ep < chunk.entries.len() && chunk.entries[ep].rel_id == rel_id {
                continue;
              }
              let id = run.start + rel_id as u64;
              let is_macro = match &kind_lookup {
                Some(kl) => kl.get(id) == Some(macro_tag),
                None => kg.node_kind(NodeId::new(id)) == Some(SymbolKind::Macro),
              };
              if !is_macro {
                continue;
              }
              let name = kg.node_name(NodeId::new(id)).unwrap_or("");
              if let Some(ext) = ext_docs.get(name)
                && !ext.is_empty()
              {
                let doc_off = chunk.doc_arena.len() as u32;
                chunk.doc_arena.extend_from_slice(ext.as_bytes());
                let sk_off = chunk.sketch_arena.len() as u32;
                chunk.sketch_arena.extend_from_slice(ext.as_bytes());
                new_entries.push(RunEntry {
                  rel_id,
                  doc_off,
                  doc_len: ext.len() as u32,
                  sk_off,
                  sk_len: ext.len() as u32,
                });
              }
            }
          }

          let candidates = std::mem::take(&mut chunk.ext_candidates);
          for cand in candidates {
            let id = run.start + cand.rel_id as u64;
            let name = kg.node_name(NodeId::new(id)).unwrap_or("");
            let Some(ext) = ext_docs.get(name) else {
              continue;
            };
            let doc_off = chunk.doc_arena.len() as u32;
            if cand.own_doc_len == 0 {
              chunk.doc_arena.extend_from_slice(ext.as_bytes());
            } else {
              let o0 = cand.own_doc_off as usize;
              let o1 = o0 + cand.own_doc_len as usize;
              chunk.doc_arena.extend_from_within(o0..o1);
              chunk.doc_arena.push(b' ');
              chunk.doc_arena.extend_from_slice(ext.as_bytes());
            }
            let doc_len = (chunk.doc_arena.len() - doc_off as usize) as u32;
            let new_doc = std::str::from_utf8(
              &chunk.doc_arena[doc_off as usize..doc_off as usize + doc_len as usize],
            )
            .unwrap_or("");
            let own_words = new_doc.split_whitespace().count();
            let inherited_file: &str = if chunk.file_doc.is_empty() {
              ""
            } else if own_words < 5 {
              &chunk.file_doc
            } else {
              &chunk.short_file_doc
            };
            if doc_len == 0 && inherited_file.is_empty() && cand.tail_len == 0 {
              continue;
            }
            let sk_off = chunk.sketch_arena.len() as u32;
            if doc_len > 0 {
              chunk
                .sketch_arena
                .extend_from_slice(&chunk.doc_arena[doc_off as usize..doc_off as usize + doc_len as usize]);
            }
            if !inherited_file.is_empty() {
              if chunk.sketch_arena.len() > sk_off as usize {
                chunk.sketch_arena.push(b' ');
              }
              chunk.sketch_arena.extend_from_slice(inherited_file.as_bytes());
            }
            if cand.tail_len > 0 {
              if chunk.sketch_arena.len() > sk_off as usize {
                chunk.sketch_arena.push(b' ');
              }
              let t0 = cand.tail_off as usize;
              let t1 = t0 + cand.tail_len as usize;
              chunk.sketch_arena.extend_from_within(t0..t1);
            }
            let sk_len = (chunk.sketch_arena.len() - sk_off as usize) as u32;
            let entry = RunEntry {
              rel_id: cand.rel_id,
              doc_off,
              doc_len,
              sk_off,
              sk_len,
            };
            if cand.entry_pos != u32::MAX {
              chunk.entries[cand.entry_pos as usize] = entry;
            } else {
              new_entries.push(entry);
            }
          }

          if !new_entries.is_empty() {
            chunk.entries.extend(new_entries);
            chunk.entries.sort_unstable_by_key(|e| e.rel_id);
          }
          chunk.file_doc = String::new();
          chunk.short_file_doc = String::new();
        });
    } else {
      for chunk in &mut run_chunks {
        chunk.file_doc = String::new();
        chunk.short_file_doc = String::new();
        chunk.ext_candidates = Vec::new();
      }
    }
    drop(ext_docs);

    // Pass 4: compute dense offset tables and stream `sketch.bin` directly from per-run
    // arenas (no dense `per_node` String table, no duplicate full-corpus blob copies).
    let contiguous = runs
      .iter()
      .try_fold(0u64, |acc, r| (r.start == acc).then_some(acc + r.len as u64))
      == Some(node_count as u64);

    let mut doc_offsets = Vec::with_capacity(node_count + 1);
    let mut sketch_offsets = Vec::with_capacity(node_count + 1);
    doc_offsets.push(0u32);
    sketch_offsets.push(0u32);

    let tmp = dir.join(format!("{FILE_NAME}.tmp"));
    let path = dir.join(FILE_NAME);
    if contiguous {
      let mut doc_total = 0usize;
      let mut sk_total = 0usize;
      for (run, chunk) in runs.iter().zip(&run_chunks) {
        let mut ep = 0usize;
        for rel_id in 0..run.len {
          if ep < chunk.entries.len() && chunk.entries[ep].rel_id == rel_id {
            let e = chunk.entries[ep];
            ep += 1;
            if doc_total.saturating_add(e.doc_len as usize) <= u32::MAX as usize {
              doc_total += e.doc_len as usize;
            }
            if sk_total.saturating_add(e.sk_len as usize) <= u32::MAX as usize {
              sk_total += e.sk_len as usize;
            }
          }
          doc_offsets.push(doc_total as u32);
          sketch_offsets.push(sk_total as u32);
        }
      }

      let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
      out.write_all(MAGIC)?;
      out.write_all(&VERSION.to_le_bytes())?;
      out.write_all(&base_stamp.to_le_bytes())?;
      out.write_all(&(node_count as u64).to_le_bytes())?;
      write_u32_slice_le(&mut out, &doc_offsets)?;
      write_u32_slice_le(&mut out, &sketch_offsets)?;
      for (run, chunk) in runs.iter().zip(&run_chunks) {
        for e in &chunk.entries {
          let id = (run.start + e.rel_id as u64) as usize;
          if doc_offsets[id + 1] > doc_offsets[id] {
            let s = e.doc_off as usize;
            out.write_all(&chunk.doc_arena[s..s + e.doc_len as usize])?;
          }
        }
      }
      for (run, chunk) in runs.iter().zip(&run_chunks) {
        for e in &chunk.entries {
          let id = (run.start + e.rel_id as u64) as usize;
          if sketch_offsets[id + 1] > sketch_offsets[id] {
            let s = e.sk_off as usize;
            out.write_all(&chunk.sketch_arena[s..s + e.sk_len as usize])?;
          }
        }
      }
      out.flush()?;
    } else {
      let mut slot_of: Vec<(u32, u32)> = vec![(u32::MAX, 0); node_count];
      for (ri, (run, chunk)) in runs.iter().zip(&run_chunks).enumerate() {
        for (ei, e) in chunk.entries.iter().enumerate() {
          let id = (run.start + e.rel_id as u64) as usize;
          if let Some(slot) = slot_of.get_mut(id) {
            *slot = (ri as u32, ei as u32);
          }
        }
      }
      let mut doc_total = 0usize;
      let mut sk_total = 0usize;
      for &(ri, ei) in &slot_of {
        if ri != u32::MAX {
          let e = run_chunks[ri as usize].entries[ei as usize];
          if doc_total.saturating_add(e.doc_len as usize) <= u32::MAX as usize {
            doc_total += e.doc_len as usize;
          }
          if sk_total.saturating_add(e.sk_len as usize) <= u32::MAX as usize {
            sk_total += e.sk_len as usize;
          }
        }
        doc_offsets.push(doc_total as u32);
        sketch_offsets.push(sk_total as u32);
      }

      let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
      out.write_all(MAGIC)?;
      out.write_all(&VERSION.to_le_bytes())?;
      out.write_all(&base_stamp.to_le_bytes())?;
      out.write_all(&(node_count as u64).to_le_bytes())?;
      write_u32_slice_le(&mut out, &doc_offsets)?;
      write_u32_slice_le(&mut out, &sketch_offsets)?;
      for (id, &(ri, ei)) in slot_of.iter().enumerate() {
        if ri != u32::MAX && doc_offsets[id + 1] > doc_offsets[id] {
          let chunk = &run_chunks[ri as usize];
          let e = chunk.entries[ei as usize];
          let s = e.doc_off as usize;
          out.write_all(&chunk.doc_arena[s..s + e.doc_len as usize])?;
        }
      }
      for (id, &(ri, ei)) in slot_of.iter().enumerate() {
        if ri != u32::MAX && sketch_offsets[id + 1] > sketch_offsets[id] {
          let chunk = &run_chunks[ri as usize];
          let e = chunk.entries[ei as usize];
          let s = e.sk_off as usize;
          out.write_all(&chunk.sketch_arena[s..s + e.sk_len as usize])?;
        }
      }
      out.flush()?;
    }
    drop(run_chunks);
    drop(doc_offsets);
    drop(sketch_offsets);
    fs::rename(&tmp, &path)?;
    vorpal_kg::phase_stamp("sketch: build done");

    Self::load(dir, base_stamp)
      .ok_or_else(|| std::io::Error::other("failed to mmap freshly persisted sketch.bin"))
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
      store,
      doc_off_start,
      sketch_off_start,
      doc_blob_start,
      sketch_blob_start,
      end,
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

  #[test]
  fn is_test_path_zero_alloc_matches_lowercase_reference() {
    let reference = |path: &str| -> bool {
      let lower = path.to_ascii_lowercase();
      let last = lower.rsplit('/').next().unwrap_or(&lower);
      lower
        .split('/')
        .any(|seg| matches!(seg, "test" | "tests" | "__tests__" | "spec" | "specs" | "selftests"))
        || last.starts_with("test_")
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
    };
    for p in [
      "",
      "src/lib.rs",
      "src/TESTS/foo.rs",
      "src/SelfTests/bar.c",
      "pkg/Test_Helper.py",
      "pkg/Foo_Test.RS",
      "pkg/Bar.Spec.TS",
      "pkg/MyTest.JAVA",
      "pkg/testing/not_a_test.rs",
      "pkg/my_test_helper.c",
    ] {
      assert_eq!(is_test_path(p), reference(p), "path: {p:?}");
    }
  }

  #[test]
  fn build_is_byte_identical_across_threads_and_exercises_external_docs_and_macros() {
    let base = std::env::temp_dir().join(format!("vorpal-sketch-parity-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let out_single = base.join("single");
    let out_multi = base.join("multi");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(src.join("Doc")).unwrap();
    fs::create_dir_all(&out_single).unwrap();
    fs::create_dir_all(&out_multi).unwrap();

    fs::write(
      src.join("Doc").join("api.rst"),
      ".. c:function:: int rst_only_fn(int x)\n\n   Compute hash digest over incoming packet payload.\n",
    )
    .unwrap();
    fs::write(
      src.join("api.h"),
      "/* Header declarations for packet subsystem. */\n\
       /**\n * hdr_documented_fn() - Allocate and initialize a zeroed packet ring.\n */\n\
       int hdr_documented_fn(int n);\n\
       /**\n * HDR_DOC_MACRO() - Compute aligned packet header length.\n */\n\
       #define HDR_DOC_MACRO(x) ((x) + 8)\n",
    )
    .unwrap();
    fs::write(
      src.join("api.c"),
      "/* Packet ring implementation module. */\n\n\
       #define UNDOC_MACRO(x) ((x) + 1)\n\
       /* Inline documented macro for ring slots. */\n\
       #define INLINE_DOC_MACRO(x) ((x) * 2)\n\n\
       #define HDR_DOC_MACRO(x) ((x) + 8)\n\
       PyDoc_STRVAR(pydoc_fn__doc__, \"pydoc_fn(x)\\n--\\n\\nFlush queued packets to output socket.\");\n\
       int helper_leaf(int x) { const char *msg = \"packet_ring_overflow\"; return x + 1; }\n\
       /* Short doc. */\n\
       int hdr_documented_fn(int n) { return helper_leaf(n); }\n\
       int rst_only_fn(int x) { return helper_leaf(x); }\n\
       int pydoc_fn(int x) { return x; }\n",
    )
    .unwrap();
    fs::write(
      src.join("api_test.c"),
      "int test_case(void) { return hdr_documented_fn(4); }\n",
    )
    .unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);

    let single = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| SketchSidecar::build(&kg, &out_single, stamp).unwrap());
    let multi = SketchSidecar::build(&kg, &out_multi, stamp).unwrap();

    let single_bytes = fs::read(out_single.join(FILE_NAME)).unwrap();
    let multi_bytes = fs::read(out_multi.join(FILE_NAME)).unwrap();
    assert_eq!(single_bytes, multi_bytes, "sketch.bin must be byte-identical across thread counts");

    // Verify all external-doc attachment paths fired cleanly.
    let find_id = |name: &str, path_suffix: &str| -> u64 {
      (0..kg.node_count() as u64)
        .find(|&id| {
          kg.node_name(NodeId::new(id)) == Some(name)
            && kg.node_path(NodeId::new(id)).is_some_and(|p| p.ends_with(path_suffix))
        })
        .unwrap_or_else(|| panic!("missing {name} in {path_suffix}"))
    };
    let hdr_fn = find_id("hdr_documented_fn", "api.c");
    assert!(multi.doc_sentence(hdr_fn).contains("Short doc."));
    assert!(multi.doc_sentence(hdr_fn).contains("zeroed packet ring"));
    assert!(multi.sketch(hdr_fn).contains("helper_leaf"));
    let rst_fn = find_id("rst_only_fn", "api.c");
    assert!(multi.doc_sentence(rst_fn).contains("incoming packet payload"));
    let pydoc_fn = find_id("pydoc_fn", "api.c");
    assert!(multi.doc_sentence(pydoc_fn).contains("Flush queued packets"));
    let hdr_macro = find_id("HDR_DOC_MACRO", "api.c");
    assert!(multi.doc_sentence(hdr_macro).contains("aligned packet header length"));
    let inline_macro = find_id("INLINE_DOC_MACRO", "api.c");
    assert!(multi.doc_sentence(inline_macro).contains("Inline documented macro"));
    let undoc_macro = find_id("UNDOC_MACRO", "api.c");
    assert!(multi.doc_sentence(undoc_macro).is_empty());
    assert_eq!(single.sketch(hdr_fn), multi.sketch(hdr_fn));
    let _ = fs::remove_dir_all(&base);
  }

  use vorpal_kg::{KgWriter, NodeDef};

  fn define(w: &mut KgWriter, kind: SymbolKind, name: &str, entity_path: &str) -> NodeId {
    w.define(NodeDef {
      kind,
      name,
      entity_path,
      path: "src/graph.c",
      signature: "",
      exported: true,
      content_hash: 1,
      span: (0, 0),
    })
  }

  /// Sort every candidate by `(key, node_id)`, keep each name's first occurrence, take `k`.
  fn first_distinct_names(mut ranked: Vec<(usize, u64, &str)>, k: usize) -> Vec<&str> {
    ranked.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (_, _, name) in ranked {
      if !out.contains(&name) {
        out.push(name);
        if out.len() >= k {
          break;
        }
      }
    }
    out
  }

  /// Reference callees: every qualifying out-neighbour through the allocating adjacency API
  /// and an unbounded `Kg::in_degree_referential` per neighbour.
  fn naive_callees(kg: &Kg, id: NodeId, hub_cutoff: usize) -> Vec<&str> {
    let mut ranked = Vec::new();
    for (target, kind) in kg.out_neighbors(id) {
      if kind.base() != EdgeType::CALLS || target == id {
        continue;
      }
      let deg = kg.in_degree_referential(target);
      if deg > hub_cutoff
        || matches!(
          kg.node_kind(target),
          None | Some(SymbolKind::File | SymbolKind::Import)
        )
      {
        continue;
      }
      match kg.node_name(target) {
        Some(name) if !name.is_empty() => ranked.push((deg, target.raw(), name)),
        _ => {}
      }
    }
    first_distinct_names(ranked, MAX_CALLEES)
  }

  /// Reference callers, built the same way as [`naive_callees`].
  fn naive_callers<'kg>(
    kg: &'kg Kg,
    id: NodeId,
    self_name: &str,
    hub_cutoff: usize,
  ) -> Vec<&'kg str> {
    let mut ranked = Vec::new();
    for (caller, kind) in kg.in_neighbors(id) {
      if kind.base() != EdgeType::CALLS || caller == id {
        continue;
      }
      let out_deg = kg.out_degree(caller);
      if out_deg > MAX_CALLER_OUT_DEGREE
        || kg.in_degree_referential(caller) > hub_cutoff
        || matches!(
          kg.node_kind(caller),
          None | Some(SymbolKind::File | SymbolKind::Import)
        )
      {
        continue;
      }
      match kg.node_name(caller) {
        Some(name) if !name.is_empty() && name != self_name => {
          ranked.push((out_deg, caller.raw(), name))
        }
        _ => {}
      }
    }
    first_distinct_names(ranked, MAX_CALLERS)
  }

  /// Runs both streaming selectors over every node with buffers reused across nodes (as the
  /// build does) and asserts each list equals the reference.
  fn assert_neighbours_match_reference(kg: &Kg, hub_cutoff: usize) {
    let ref_in_deg = bounded_referential_in_degrees(kg, hub_cutoff);
    let mut callees = TopDistinctNames::<MAX_CALLEES>::new();
    let mut callers = TopDistinctNames::<MAX_CALLERS>::new();
    for raw in 0..kg.node_count() as u64 {
      let id = NodeId::new(raw);
      let self_name = kg.node_name(id).unwrap_or("");
      non_hub_callees_into(kg, &ref_in_deg, id, hub_cutoff, &mut callees);
      non_hub_callers_into(kg, &ref_in_deg, id, self_name, hub_cutoff, &mut callers);
      assert_eq!(
        callees.names().collect::<Vec<_>>(),
        naive_callees(kg, id, hub_cutoff),
        "callees of node {raw} at hub_cutoff {hub_cutoff}"
      );
      assert_eq!(
        callers.names().collect::<Vec<_>>(),
        naive_callers(kg, id, self_name, hub_cutoff),
        "callers of node {raw} at hub_cutoff {hub_cutoff}"
      );
    }
  }

  #[test]
  fn bounded_referential_in_degrees_are_exact_up_to_the_cutoff_and_saturate_past_it() {
    let mut w = KgWriter::new();
    let file = define(&mut w, SymbolKind::File, "graph.c", "graph.c");
    let hub = define(&mut w, SymbolKind::Function, "hub", "hub");
    let mid = define(&mut w, SymbolKind::Function, "mid", "mid");
    let quiet = define(&mut w, SymbolKind::Function, "quiet", "quiet");
    let owner = define(&mut w, SymbolKind::Struct, "owner", "owner");
    let callers: Vec<NodeId> = (0..70)
      .map(|i| {
        let name = format!("caller_{i}");
        define(&mut w, SymbolKind::Function, &name, &name)
      })
      .collect();
    for &node in [hub, mid, quiet].iter().chain(&callers) {
      w.add_edge(file, node, EdgeType::DEFINES);
    }
    // hub: 70 distinct callers + 2 repeated calls + REFERENCES + confidence-tagged IMPORTS = 74.
    for &c in &callers {
      w.add_edge(c, hub, EdgeType::CALLS.with_confidence(100));
    }
    w.add_edge(callers[0], hub, EdgeType::CALLS);
    w.add_edge(callers[0], hub, EdgeType::CALLS);
    w.add_edge(callers[1], hub, EdgeType::REFERENCES);
    w.add_edge(callers[2], hub, EdgeType::IMPORTS.with_confidence(90));
    w.add_edge(callers[1], hub, EdgeType::DATA_FLOWS);
    w.add_edge(mid, hub, EdgeType::SIMILAR_TO);
    w.add_edge(mid, hub, EdgeType::CHANGES_WITH);
    w.add_edge(owner, hub, EdgeType::HAS_METHOD);
    // mid: one edge from each remaining referential family = 6.
    w.add_edge(callers[0], mid, EdgeType::CALLS);
    w.add_edge(callers[1], mid, EdgeType::OF_TYPE);
    w.add_edge(callers[2], mid, EdgeType::OVERRIDES.with_confidence(50));
    w.add_edge(callers[3], mid, EdgeType::IMPLEMENTS);
    w.add_edge(callers[4], mid, EdgeType::REQUESTS);
    w.add_edge(callers[5], mid, EdgeType::NOTIFIES);
    // quiet: non-referential in-edges only.
    w.add_edge(callers[0], quiet, EdgeType::DATA_FLOWS);
    w.add_edge(mid, quiet, EdgeType::SIMILAR_TO);
    w.add_edge(mid, quiet, EdgeType::CHANGES_WITH);
    w.add_edge(owner, quiet, EdgeType::HAS_FIELD);
    let kg = w.seal();

    assert_eq!(kg.in_degree_referential(hub), 74);
    assert_eq!(kg.in_degree_referential(mid), 6);
    assert_eq!(kg.in_degree_referential(quiet), 0);
    assert_eq!(kg.in_degree(quiet), 5);

    let at = |cutoff: usize, node: NodeId| {
      bounded_referential_in_degrees(&kg, cutoff)[node.raw() as usize]
    };
    assert_eq!(at(64, hub), 65, "a hub saturates at cutoff + 1");
    assert_eq!(at(73, hub), 74, "one past the cutoff still reads as a hub");
    assert_eq!(at(74, hub), 74, "at the cutoff the degree is exact");
    assert_eq!(at(1000, hub), 74);
    assert_eq!(at(0, hub), 1);
    assert_eq!(at(5, mid), 6);
    assert_eq!(at(6, mid), 6);
    assert_eq!(at(1000, quiet), 0, "non-referential families never count");
    assert_eq!(at(usize::MAX, hub), 74, "the cap cannot overflow");

    for cutoff in [0, 1, 5, 6, 7, 64, 72, 73, 74, 75, 1000, usize::MAX] {
      let bounded = bounded_referential_in_degrees(&kg, cutoff);
      assert_eq!(bounded.len(), kg.node_count());
      for raw in 0..kg.node_count() as u64 {
        let exact = kg.in_degree_referential(NodeId::new(raw));
        assert_eq!(
          bounded[raw as usize] as usize,
          exact.min(cutoff.saturating_add(1)),
          "node {raw} at cutoff {cutoff}"
        );
      }
    }
  }

  #[test]
  fn non_hub_neighbours_match_collect_sort_dedup_on_crafted_edges() {
    let mut w = KgWriter::new();
    let f = SymbolKind::Function;
    let main = define(&mut w, f, "main", "main");
    let t1 = define(&mut w, f, "t1", "t1");
    let t2a = define(&mut w, f, "t2a", "t2a");
    let t3 = define(&mut w, f, "t3", "t3");
    let t4 = define(&mut w, f, "t4", "t4");
    let dup_a = define(&mut w, f, "dup", "a::dup");
    let dup_b = define(&mut w, f, "dup", "b::dup");
    let s: Vec<NodeId> = (0..6)
      .map(|i| {
        let name = format!("s{i}");
        define(&mut w, f, &name, &name)
      })
      .collect();
    let hub = define(&mut w, f, "hub", "hub");
    let a_file = define(&mut w, SymbolKind::File, "afile", "afile");
    let an_import = define(&mut w, SymbolKind::Import, "animport", "animport");
    let unnamed = define(&mut w, f, "", "unnamed");
    let ref_only = define(&mut w, f, "refonly", "refonly");
    let s5_b = define(&mut w, f, "s5", "b::s5");
    let feeders: Vec<NodeId> = (0..12)
      .map(|i| define(&mut w, f, "feeder", &format!("feeder{i}")))
      .collect();

    // Worst ranks first so the stream fills, improves a held name (`dup`), evicts (`s5`,
    // `s4`, `t3`), and readmits an evicted name with a better rank (`s5` via `s5_b`).
    let calls = EdgeType::CALLS;
    for target in [
      s[5], s[4], t3, s[3], s[2], dup_b, t2a, t2a, t1, dup_a, s[0], s[1],
    ] {
      w.add_edge(main, target, calls);
    }
    for target in [hub, a_file, an_import, unnamed, main, t4] {
      w.add_edge(main, target, calls.with_confidence(70));
    }
    w.add_edge(main, ref_only, EdgeType::REFERENCES);
    w.add_edge(main, s5_b, calls);
    let feed = |target: NodeId, count: usize, w: &mut KgWriter| {
      for &feeder in feeders.iter().take(count) {
        w.add_edge(feeder, target, EdgeType::REFERENCES);
      }
    };
    feed(t3, 2, &mut w);
    feed(t4, 3, &mut w);
    feed(dup_b, 1, &mut w);
    feed(s[2], 1, &mut w);
    feed(s[3], 1, &mut w);
    feed(s[4], 2, &mut w);
    feed(s[5], 2, &mut w);
    feed(hub, 10, &mut w);

    let sink = define(&mut w, f, "sink", "sink");
    let sink2 = define(&mut w, f, "sink2", "sink2");
    let c_low = define(&mut w, f, "c_low", "c_low");
    let c_two = define(&mut w, f, "c_two", "c_two");
    let c_32 = define(&mut w, f, "c_32", "c_32");
    let c_33 = define(&mut w, f, "c_33", "c_33");
    let c_pop = define(&mut w, f, "c_pop", "c_pop");
    let impostor = define(&mut w, f, "sink", "other::sink");
    let c_dup_a = define(&mut w, f, "c_dup", "a::c_dup");
    let c_dup_b = define(&mut w, f, "c_dup", "b::c_dup");
    let c_file = define(&mut w, SymbolKind::File, "cfile", "cfile");
    let c_import = define(&mut w, SymbolKind::Import, "cimport", "cimport");
    let c_unnamed = define(&mut w, f, "", "c_unnamed");
    let r_only = define(&mut w, f, "r_only", "r_only");
    let c_extra = define(&mut w, f, "c_extra", "c_extra");
    let pad = define(&mut w, f, "pad", "pad");
    let pad_out = |from: NodeId, count: usize, w: &mut KgWriter| {
      for _ in 0..count {
        w.add_edge(from, pad, EdgeType::DATA_FLOWS);
      }
    };

    for caller in [c_32, c_33, c_extra, c_dup_a, c_pop, impostor, sink, c_file] {
      w.add_edge(caller, sink, calls);
    }
    w.add_edge(c_two, sink, calls);
    w.add_edge(c_two, sink, calls);
    for caller in [c_import, c_unnamed, c_dup_b, c_low] {
      w.add_edge(caller, sink, calls);
    }
    w.add_edge(r_only, sink, EdgeType::REFERENCES);
    for caller in [c_32, c_33, c_pop] {
      w.add_edge(caller, sink2, calls);
    }
    pad_out(c_32, 30, &mut w);
    pad_out(c_33, 31, &mut w);
    pad_out(c_extra, 2, &mut w);
    pad_out(c_dup_a, 1, &mut w);
    feed(c_pop, 4, &mut w);

    // Equal keys: the node id breaks the tie even when the smallest id streams in last.
    let tie_main = define(&mut w, f, "tie_main", "tie_main");
    let ties: Vec<NodeId> = (0..9)
      .map(|i| {
        let name = format!("q{i}");
        define(&mut w, f, &name, &name)
      })
      .collect();
    for &q in ties.iter().rev() {
      w.add_edge(tie_main, q, calls);
    }
    let kg = w.seal();

    assert_eq!(kg.out_degree(c_32), MAX_CALLER_OUT_DEGREE);
    assert_eq!(kg.out_degree(c_33), MAX_CALLER_OUT_DEGREE + 1);

    let hub_cutoff = 3;
    let ref_in_deg = bounded_referential_in_degrees(&kg, hub_cutoff);
    let mut callees = TopDistinctNames::<MAX_CALLEES>::new();
    non_hub_callees_into(&kg, &ref_in_deg, main, hub_cutoff, &mut callees);
    assert_eq!(
      callees.names().collect::<Vec<_>>(),
      ["t1", "dup", "s0", "s1", "s5", "t2a", "s2", "s3"]
    );
    non_hub_callees_into(&kg, &ref_in_deg, tie_main, hub_cutoff, &mut callees);
    assert_eq!(
      callees.names().collect::<Vec<_>>(),
      ["q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7"]
    );
    let mut callers = TopDistinctNames::<MAX_CALLERS>::new();
    non_hub_callers_into(&kg, &ref_in_deg, sink, "sink", hub_cutoff, &mut callers);
    assert_eq!(
      callers.names().collect::<Vec<_>>(),
      ["c_low", "c_dup", "c_two", "c_extra"]
    );
    non_hub_callers_into(&kg, &ref_in_deg, sink2, "sink2", hub_cutoff, &mut callers);
    assert_eq!(callers.names().collect::<Vec<_>>(), ["c_32"]);

    for cutoff in [0, 1, 2, 3, 4, 5, 11, 64] {
      assert_neighbours_match_reference(&kg, cutoff);
    }
  }

  #[test]
  fn non_hub_neighbours_match_collect_sort_dedup_on_seeded_random_graphs() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move |bound: u64| {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state % bound
    };
    const TYPES: [EdgeType; 8] = [
      EdgeType::CALLS,
      EdgeType::CALLS,
      EdgeType::CALLS,
      EdgeType::CALLS,
      EdgeType::REFERENCES,
      EdgeType::DEFINES,
      EdgeType::DATA_FLOWS,
      EdgeType::IMPORTS,
    ];
    let names: Vec<String> = (0..12)
      .map(|i| format!("n{i}"))
      .chain([String::new()])
      .collect();
    for _ in 0..40 {
      let mut w = KgWriter::new();
      let node_count = 20 + next(60);
      let ids: Vec<NodeId> = (0..node_count)
        .map(|i| {
          let kind = match next(10) {
            0 => SymbolKind::File,
            1 => SymbolKind::Import,
            _ => SymbolKind::Function,
          };
          let name = &names[next(names.len() as u64) as usize];
          define(&mut w, kind, name, &format!("e{i}"))
        })
        .collect();
      // Skewed endpoints: low ids collect most edges, giving hubs, repeated calls, and
      // callers on both sides of `MAX_CALLER_OUT_DEGREE`.
      for _ in 0..node_count * 12 {
        let src_span = next(node_count) + 1;
        let src = ids[next(src_span) as usize];
        let dst_span = next(node_count) + 1;
        let dst = ids[next(dst_span) as usize];
        let kind = TYPES[next(TYPES.len() as u64) as usize];
        w.add_edge(src, dst, kind.with_confidence(next(101) as u8));
      }
      let kg = w.seal();
      for cutoff in [0, 1, 2, 3, 5, 8, 13, 64] {
        assert_neighbours_match_reference(&kg, cutoff);
      }
    }
  }

  #[test]
  fn build_is_byte_identical_across_threads_with_a_hub_past_the_cutoff_floor() {
    let base = std::env::temp_dir().join(format!("vorpal-sketch-hub-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let out_single = base.join("single");
    let out_multi = base.join("multi");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&out_single).unwrap();
    fs::create_dir_all(&out_multi).unwrap();

    let mut code = String::from("int hub_fn(int x) { return x + 1; }\n");
    for leaf in 0..5 {
      code.push_str(&format!(
        "int leaf_{leaf}(int x) {{ return x * {leaf}; }}\n"
      ));
    }
    for caller in 0..70 {
      code.push_str(&format!(
        "int caller_{caller}(int x) {{ return hub_fn(x) + hub_fn(x + 1) + leaf_{}(x); }}\n",
        caller % 5
      ));
    }
    fs::write(src.join("hub.c"), code).unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let hub_cutoff = callee_hub_cutoff(kg.node_count());
    let find_id = |name: &str| -> u64 {
      (0..kg.node_count() as u64)
        .find(|&id| kg.node_name(NodeId::new(id)) == Some(name))
        .unwrap_or_else(|| panic!("missing {name}"))
    };
    let hub = find_id("hub_fn");
    assert!(
      kg.in_degree_referential(NodeId::new(hub)) > hub_cutoff,
      "hub_fn must cross the {hub_cutoff} hub floor"
    );
    assert_neighbours_match_reference(&kg, hub_cutoff);

    let single = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| SketchSidecar::build(&kg, &out_single, stamp).unwrap());
    let multi = SketchSidecar::build(&kg, &out_multi, stamp).unwrap();
    let single_bytes = fs::read(out_single.join(FILE_NAME)).unwrap();
    let multi_bytes = fs::read(out_multi.join(FILE_NAME)).unwrap();
    assert_eq!(
      single_bytes, multi_bytes,
      "sketch.bin must be byte-identical across thread counts"
    );

    let tokens = |id: u64| -> Vec<&str> { multi.sketch(id).split_whitespace().collect() };
    let caller_7 = tokens(find_id("caller_7"));
    assert!(caller_7.contains(&"leaf_2"), "{caller_7:?}");
    assert!(
      !caller_7.contains(&"hub_fn"),
      "hubs are never listed as callees: {caller_7:?}"
    );
    let hub_tokens = tokens(hub);
    let listed_callers = hub_tokens
      .iter()
      .filter(|t| t.starts_with("caller_"))
      .count();
    assert_eq!(listed_callers, MAX_CALLERS, "{hub_tokens:?}");
    assert_eq!(single.sketch(hub), multi.sketch(hub));
    let _ = fs::remove_dir_all(&base);
  }
}
