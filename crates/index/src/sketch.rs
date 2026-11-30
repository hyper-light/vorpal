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
use vorpal_ann::tokenize;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::annfiles::FileRun;
use crate::dense::leading_comment_lines;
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
pub(crate) const VERSION: u32 = 7;
const FILE_NAME: &str = "sketch.bin";
const HEADER_BYTES: usize = 24;

/// Files at or below this size run full monotone offset validation on `load`; larger files
/// validate endpoints + sampled strides so cold pages never fault into RSS.
const FULL_VALIDATE_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Maximum tokens retained from a doc comment summary (up to 5 sentences — captures
/// full Python/Rust/Kerneldoc intent & concise usage context while stripping boilerplate).
const MAX_DOC_TOKENS: usize = 96;
/// Maximum sentences retained in a doc summary.
const MAX_DOC_SENTENCES: usize = 5;
/// Maximum tokens retained from a file/module header comment for definitions in that file.
const MAX_FILE_DOC_TOKENS: usize = 36;
/// Maximum tokens inherited from `file_doc` when a definition already has its own doc comment.
const MAX_INHERITED_FILE_DOC_TOKENS: usize = 18;
/// Maximum non-hub callees retained per definition.
const MAX_CALLEES: usize = 8;
/// Maximum caller-consensus anchor tokens retained per definition (reverse domain context).
const MAX_CALLER_ANCHORS: usize = 6;
/// Maximum incoming callers deterministically strided per definition for anchor consensus.
const MAX_CALLERS_SAMPLED: usize = 64;
/// Maximum out-degree for a low-fan-in caller to contribute anchor tokens without ≥ 2 support.
const MAX_CALLER_OUT_DEGREE: usize = 32;
/// Maximum top container members (`HAS_METHOD` / `HAS_FIELD`) retained on type definitions.
const MAX_CONTAINER_MEMBERS: usize = 6;
/// Maximum non-hub `IMPLEMENTS` / `OF_TYPE` type targets retained per definition.
const MAX_TYPE_REFS: usize = 4;
/// Maximum distinct alphabetic domain tokens harvested from in-body explanatory comments.
const MAX_BODY_COMMENT_TOKENS: usize = 8;
/// Maximum bytes scanned inside a definition body for in-body comments.
const MAX_BODY_COMMENT_SCAN_BYTES: usize = 12_288;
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
  let joined = collected.join(" ");
  let trimmed = joined.trim();
  if trimmed.split_whitespace().count() < 6 && trimmed.len() < 40 {
    return String::new();
  }
  let upper = trimmed.to_ascii_uppercase();
  for prefix in [
    "TODO", "FIXME", "XXX", "HACK", "LINT", "NOLINT", "SAFETY:", "IMPORT ", "INCLUDE ",
  ] {
    if upper.starts_with(prefix) {
      return String::new();
    }
  }
  joined
}

/// Locate a kerneldoc title separator (`<ws>-<ws>`, matching both space and tab variants
/// like `skb_clone\t-\tduplicate an sk_buff` and `func() - summary`) within the first 96 B.
/// Returns `(ws_before_dash, after_ws_following_dash)`.
fn find_kdoc_dash(s: &str) -> Option<(usize, usize)> {
  let b = s.as_bytes();
  let limit = b.len().min(96);
  let mut i = 1usize;
  while i + 1 < limit {
    if b[i] == b'-'
      && matches!(b[i - 1], b' ' | b'\t')
      && matches!(b[i + 1], b' ' | b'\t')
    {
      let mut pre = i - 1;
      while pre > 0 && matches!(b[pre - 1], b' ' | b'\t') {
        pre -= 1;
      }
      let mut post = i + 2;
      while post < b.len() && matches!(b[post], b' ' | b'\t') {
        post += 1;
      }
      if pre > 0 && post < b.len() {
        return Some((pre, post));
      }
    }
    i += 1;
  }
  None
}

/// Strip a leading kerneldoc / brief title prefix (`func_name() - `, `func_name - `,
/// `func_name\t-\t`, `func_name: - `, `@brief `, `\brief `) from the first line of a doc comment.
fn strip_doc_title_prefix(line: &str) -> &str {
  let s = line
    .trim()
    .strip_prefix("@brief")
    .or_else(|| line.trim().strip_prefix("\\brief"))
    .unwrap_or(line.trim())
    .trim();
  // `func_name() - summary`, `func_name\t-\tsummary`, or `func_name: - summary`
  if let Some((pre, post)) = find_kdoc_dash(s)
    && pre < 80
  {
    let prefix = s[..pre].trim().trim_end_matches(':').trim_end_matches("()");
    if !prefix.is_empty()
      && prefix
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':'))
    {
      return s[post..].trim();
    }
  }
  s
}

/// Parse a kerneldoc / Javadoc / Doxygen / Sphinx parameter line (`@arg: desc`,
/// `@param arg desc`, `\param arg desc`, `:param arg: desc`), returning `Some(desc)`.
fn parse_param_doc_line(line: &str) -> Option<&str> {
  let t = line.trim();
  if let Some(rest) = t.strip_prefix('@') {
    // `@param name desc` / `@param[in] name desc`
    if let Some(after) = rest
      .strip_prefix("param")
      .filter(|r| r.starts_with(char::is_whitespace) || r.starts_with('['))
    {
      let after = after.trim_start();
      let after = if let Some(b) = after.strip_prefix('[') {
        b.split_once(']').map_or(after, |(_, r)| r).trim_start()
      } else {
        after
      };
      // Skip parameter name token.
      return Some(
        after
          .split_once(char::is_whitespace)
          .map_or("", |(_, d)| d.trim()),
      );
    }
    // Kerneldoc `@arg_name: description`
    let b = rest.as_bytes();
    let mut j = 0usize;
    while j < b.len() && (b[j].is_ascii_alphanumeric() || matches!(b[j], b'_' | b'.' | b'-')) {
      j += 1;
    }
    if j > 0 && b.get(j) == Some(&b':') {
      return Some(rest[j + 1..].trim());
    }
  }
  if let Some(rest) = t.strip_prefix("\\param")
    && rest.starts_with(char::is_whitespace)
  {
    let after = rest.trim_start();
    return Some(
      after
        .split_once(char::is_whitespace)
        .map_or("", |(_, d)| d.trim()),
    );
  }
  if let Some(rest) = t.strip_prefix(":param ") {
    return rest.split_once(':').map(|(_, d)| d.trim());
  }
  None
}

/// Whether `line` begins a boilerplate doc footer section that should end summary collection.
fn is_doc_footer_line(line: &str) -> bool {
  let t = line.trim();
  t.starts_with("@return")
    || t.starts_with("@throws")
    || t.starts_with("@see")
    || t.starts_with("@note")
    || t.starts_with("\\return")
    || t.starts_with(":return")
    || t.starts_with(":rtype")
    || t.starts_with(":type ")
    || t.starts_with("Args:")
    || t.starts_with("Arguments:")
    || t.starts_with("Returns:")
    || t.starts_with("Returns ")
    || t.starts_with("Return:")
    || t.starts_with("Raises:")
    || t.starts_with("Parameters:")
    || t.starts_with("Context:")
    || t.starts_with("Note:")
    || t.starts_with("Example:")
    || t.starts_with("Examples:")
    || t.starts_with("See also:")
    || t.starts_with("# Arguments")
    || t.starts_with("# Returns")
    || t.starts_with("# Panics")
    || t.starts_with("# Safety")
    || t.starts_with("# Examples")
}

/// Line-aware doc cleaner for Kerneldoc, Javadoc, Doxygen, Rustdoc, and Python docstrings:
/// preserves BOTH the summary line AND the main description paragraph(s) that follow
/// `@arg:` parameter blocks (fixing Linux kerneldoc where `@param:` sits between the
/// one-line title and the detailed description!), plus concise parameter descriptions
/// appended within [`MAX_DOC_TOKENS`].
pub(crate) fn clean_doc_sentence_lines(lines: &[String]) -> String {
  if lines.is_empty() {
    return String::new();
  }
  let mut lead_prose: Vec<String> = Vec::new();
  let mut body_prose: Vec<String> = Vec::new();
  let mut param_phrases: Vec<String> = Vec::new();
  let mut param_words = 0usize;
  let mut in_params = false;
  let mut past_params = false;
  let mut first_seen = false;

  for raw in lines {
    let t = raw.trim();
    if t.is_empty() {
      if in_params {
        in_params = false;
        past_params = true;
      } else if !body_prose.is_empty() {
        // One full post-param description paragraph is plenty; stop before footnotes.
        break;
      }
      continue;
    }
    if is_license_boilerplate(t) {
      continue;
    }
    if is_doc_footer_line(t) {
      // Footer lines like `Returns:` often sit between `@param:` and the real kerneldoc
      // body paragraph (e.g. `schedule_work`), OR at the end of a docstring. If we already
      // have body prose, stop; if only title+params so far, skip just this footer paragraph.
      if !body_prose.is_empty() || (!in_params && !past_params && lead_prose.len() >= 2) {
        break;
      }
      in_params = true;
      continue;
    }
    if let Some(pdesc) = parse_param_doc_line(t) {
      in_params = true;
      if !pdesc.is_empty() && param_words < 20 {
        let take_w = 20 - param_words;
        let kept: Vec<&str> = pdesc.split_whitespace().take(take_w).collect();
        if !kept.is_empty() {
          param_words += kept.len();
          param_phrases.push(kept.join(" "));
        }
      }
      continue;
    }
    if in_params {
      // Continuation line of a `@arg:` block — append briefly if room remains.
      if param_words < 20 {
        let take_w = 20 - param_words;
        let kept: Vec<&str> = t.split_whitespace().take(take_w).collect();
        if !kept.is_empty() {
          param_words += kept.len();
          param_phrases.push(kept.join(" "));
        }
      }
      continue;
    }
    let cleaned = if !first_seen {
      first_seen = true;
      strip_doc_title_prefix(t)
    } else {
      t
    };
    if cleaned.is_empty() {
      continue;
    }
    if past_params {
      body_prose.push(cleaned.to_string());
    } else {
      lead_prose.push(cleaned.to_string());
    }
  }

  let mut combined_parts: Vec<String> = Vec::new();
  if !lead_prose.is_empty() {
    combined_parts.push(lead_prose.join(" "));
  }
  if !body_prose.is_empty() {
    combined_parts.push(body_prose.join(" "));
  }
  let prose_words: usize = combined_parts
    .iter()
    .map(|p| p.split_whitespace().count())
    .sum();
  if prose_words < 14 && !param_phrases.is_empty() {
    combined_parts.push(param_phrases.join(" "));
  }
  let combined = combined_parts.join(" ");
  if combined.is_empty() {
    return String::new();
  }
  // Inline cut for flat single-line docstrings that contain inline markers or `@arg:`.
  let mut clipped = combined.as_str().trim();
  for marker in [
    "@param", "@return", "@returns", "@throws", "@see", "@note", "\\param", "\\return",
    ":param", ":type", ":return", ":rtype", "Args:", "Arguments:", "Returns:", "Raises:",
    "Parameters:", "# Arguments", "# Returns", "# Panics", "# Safety", "# Examples",
    "Return:", "Context:", "Note:",
  ] {
    if let Some(at) = clipped.find(marker) {
      let before = clipped[..at].trim();
      if before.split_whitespace().count() >= 4 {
        clipped = before;
      }
    }
  }
  {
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
  }
  // Take up to `MAX_DOC_SENTENCES` sentence boundaries (bounded by `MAX_DOC_TOKENS` words).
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

/// Clean a raw doc comment or docstring down to its concise summary (up to
/// [`MAX_DOC_SENTENCES`] sentences, bounded to [`MAX_DOC_TOKENS`] words, stripping
/// Javadoc / Kerneldoc / Doxygen / Sphinx tag sections).
pub(crate) fn clean_doc_sentence(raw: &str) -> String {
  if raw.is_empty() {
    return String::new();
  }
  let lines: Vec<String> = raw.lines().map(str::to_string).collect();
  clean_doc_sentence_lines(&lines)
}

/// Whether a file-header comment line looks like license/copyright/author/filename boilerplate
/// rather than domain description.
fn is_license_boilerplate(line: &str) -> bool {
  let t = line.trim();
  let lower = t.to_ascii_lowercase();
  lower.contains("spdx-license")
    || lower.contains("copyright")
    || lower.starts_with("(c) ")
    || lower.contains(" (c) ")
    || lower.contains("all rights reserved")
    || lower.contains("licensed under")
    || lower.contains("permission is hereby granted")
    || lower.contains("gnu general public license")
    || lower.contains("apache license")
    || lower.contains("mit license")
    || lower.contains("redistribution and use")
    || lower.contains("without warranty")
    || lower.starts_with("author:")
    || lower.starts_with("authors:")
    || lower.starts_with("contributors:")
    || lower.contains("written by")
    || lower.contains("corrections by")
    || lower.contains("ported by")
    || lower.contains("maintained by")
    || (t.contains('<') && t.contains('@') && t.contains('>'))
    || (!t.contains(' ')
      && (t.contains('/')
        || t.ends_with(".c")
        || t.ends_with(".h")
        || t.ends_with(".rs")
        || t.ends_with(".py")))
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
  // General leading comment block at top of file (Rust `//!`, C starred & unstarred
  // `/* ... */`, `# ...`), skipping license/copyright blocks to reach the first domain header.
  let mut lines: Vec<String> = Vec::new();
  let mut started = false;
  let mut in_block_comment = false;
  let mut rust_inner_doc = false;
  for raw_line in text.lines().take(56) {
    let line = raw_line.trim();
    if line.is_empty() {
      if started && !in_block_comment && !lines.is_empty() && !rust_inner_doc {
        break;
      }
      continue;
    }
    if line.starts_with("#!") {
      continue;
    }
    let stripped = if in_block_comment {
      if line.ends_with("*/") {
        in_block_comment = false;
      }
      Some(line.strip_prefix('*').unwrap_or(line))
    } else if let Some(s) = line.strip_prefix("//!") {
      rust_inner_doc = true;
      Some(s)
    } else if let Some(s) = line.strip_prefix("///") {
      Some(s)
    } else if let Some(s) = line.strip_prefix("//") {
      Some(s)
    } else if let Some(s) = line.strip_prefix("/**") {
      if !line.ends_with("*/") {
        in_block_comment = true;
      }
      Some(s)
    } else if let Some(s) = line.strip_prefix("/*") {
      if !line.ends_with("*/") {
        in_block_comment = true;
      }
      Some(s)
    } else if line == "*/" {
      if started && !lines.is_empty() {
        break;
      }
      Some("")
    } else if started && let Some(s) = line.strip_prefix('*') {
      Some(s)
    } else if matches!(
      path.rsplit('.').next().map(str::to_ascii_lowercase).as_deref(),
      Some(
        "py" | "pyi" | "rb" | "sh" | "bash" | "zsh" | "pl" | "pm" | "r" | "jl" | "nix" | "ex"
          | "exs" | "ps1" | "tf" | "hcl" | "cmake" | "mk" | "tcl" | "cr" | "gql" | "graphql"
      )
    ) && let Some(s) = line.strip_prefix('#')
    {
      Some(s)
    } else if matches!(
      path.rsplit('.').next().map(str::to_ascii_lowercase).as_deref(),
      Some("erl" | "hrl")
    ) && let Some(s) = line.strip_prefix('%')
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
      .trim_start_matches(['*', '!', '/', '#', '%'])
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

/// Extract up to [`MAX_BODY_COMMENT_TOKENS`] distinct domain words (`len >= 4`, excluding
/// boilerplate/stopwords and tokens already in `existing`) from ALL explanatory comments
/// (`/* ... */`, `// ...`, `# ...`, `-- ...`) inside a definition's body span (bounded to
/// [`MAX_BODY_COMMENT_SCAN_BYTES`]). Zero extra disk I/O; recovers rich algorithmic prose
/// inside multi-hundred-line functions (`_PyEval_EvalFrameDefault`, `mro_internal`, `kswapd`,
/// `select_bad_process`, `tcp_rtt_estimator`, `robust_prune`).
fn extract_body_comment_tokens(
  bytes: &[u8],
  span: (usize, usize),
  path: &str,
  existing: &HashSet<String>,
) -> Vec<String> {
  let end = span.1.min(bytes.len());
  let start = span.0.min(end);
  if end <= start {
    return Vec::new();
  }
  let ext = path
    .rsplit('.')
    .next()
    .map(str::to_ascii_lowercase)
    .unwrap_or_default();
  let use_hash = matches!(
    ext.as_str(),
    "py" | "pyi" | "rb" | "sh" | "bash" | "zsh" | "pl" | "pm" | "r" | "jl" | "nix" | "ex" | "exs"
  );
  let use_dash = matches!(ext.as_str(), "lua" | "hs" | "sql");
  let use_slash = !use_hash && !use_dash;

  let slice = &bytes[start..end.min(start + MAX_BODY_COMMENT_SCAN_BYTES)];
  let mut counts: HashMap<String, (u32, usize)> = HashMap::new();
  let mut pos_seq = 0usize;
  let mut feed_comment = |raw: &str| {
    let trimmed = raw.trim();
    if trimmed.len() < 4 || is_license_boilerplate(trimmed) {
      return;
    }
    let upper_prefix = trimmed.get(..6).unwrap_or(trimmed).to_ascii_uppercase();
    if upper_prefix.starts_with("TODO")
      || upper_prefix.starts_with("FIXME")
      || upper_prefix.starts_with("XXX")
      || upper_prefix.starts_with("HACK")
      || upper_prefix.starts_with("NOLINT")
    {
      return;
    }
    for tok in tokenize(trimmed) {
      if tok.len() < 4
        || tok.len() > 28
        || !tok.bytes().all(|b| b.is_ascii_lowercase())
        || is_anchor_noise_token(&tok)
        || vorpal_ann::is_query_function_word(&tok)
        || existing.contains(&tok)
      {
        continue;
      }
      pos_seq += 1;
      counts
        .entry(tok)
        .and_modify(|e| e.0 += 1)
        .or_insert((1, pos_seq));
    }
  };

  let mut i = 0usize;
  while i < slice.len() {
    let b = slice[i];
    // Skip quoted string literals so URLs (`"https://..."`) never fake `//` comments.
    if b == b'"' || b == b'\'' {
      let q = b;
      i += 1;
      let mut esc = false;
      while i < slice.len() {
        let c = slice[i];
        i += 1;
        if esc {
          esc = false;
          continue;
        }
        if c == b'\\' {
          esc = true;
          continue;
        }
        if c == q || c == b'\n' {
          break;
        }
      }
      continue;
    }
    if use_slash && b == b'/' && i + 1 < slice.len() {
      if slice[i + 1] == b'/' {
        let c_start = i + 2;
        i = c_start;
        while i < slice.len() && slice[i] != b'\n' {
          i += 1;
        }
        if let Ok(s) = std::str::from_utf8(&slice[c_start..i]) {
          feed_comment(s);
        }
        continue;
      } else if slice[i + 1] == b'*' {
        let c_start = i + 2;
        i = c_start;
        while i + 1 < slice.len() && !(slice[i] == b'*' && slice[i + 1] == b'/') {
          i += 1;
        }
        let c_end = i;
        if i + 1 < slice.len() {
          i += 2;
        }
        if let Ok(s) = std::str::from_utf8(&slice[c_start..c_end]) {
          for line in s.lines() {
            feed_comment(line.trim().trim_start_matches('*'));
          }
        }
        continue;
      }
    } else if use_hash && b == b'#' {
      let c_start = i + 1;
      i = c_start;
      while i < slice.len() && slice[i] != b'\n' {
        i += 1;
      }
      if let Ok(s) = std::str::from_utf8(&slice[c_start..i]) {
        feed_comment(s);
      }
      continue;
    } else if use_dash && b == b'-' && i + 1 < slice.len() && slice[i + 1] == b'-' {
      let c_start = i + 2;
      i = c_start;
      while i < slice.len() && slice[i] != b'\n' {
        i += 1;
      }
      if let Ok(s) = std::str::from_utf8(&slice[c_start..i]) {
        feed_comment(s);
      }
      continue;
    }
    i += 1;
  }

  if counts.is_empty() {
    return Vec::new();
  }
  let mut ranked: Vec<(u32, usize, String)> = counts
    .into_iter()
    .map(|(t, (c, pos))| (c, pos, t))
    .collect();
  ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
  ranked
    .into_iter()
    .take(MAX_BODY_COMMENT_TOKENS)
    .map(|(_, _, t)| t)
    .collect()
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

/// `id`'s referential in-degree from [`bounded_referential_in_degrees`]: exact up to the
/// hub cutoff, `hub_cutoff + 1` past it.
#[inline]
fn bounded_in_degree(ref_in_deg: &[u32], id: NodeId) -> usize {
  ref_in_deg.get(id.raw() as usize).copied().unwrap_or(0) as usize
}

/// Top non-hub callees of `id`: outgoing `CALLS` targets with referential in-degree ≤
/// `hub_cutoff`, sorted by `(in_degree_referential asc, target_id asc)`, deduped by name.
fn non_hub_callees(kg: &Kg, ref_in_deg: &[u32], id: NodeId, hub_cutoff: usize) -> Vec<String> {
  let mut targets: Vec<(usize, u64, String)> = Vec::new();
  for (target, _) in kg.outgoing_with_confidence(id, EdgeType::CALLS) {
    if target == id {
      continue;
    }
    let deg = bounded_in_degree(ref_in_deg, target);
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

/// Generic structural/verb identifier tokens suppressed from caller-consensus anchor text
/// so only domain-informative caller vocabulary attaches to callees.
fn is_anchor_noise_token(tok: &str) -> bool {
  tok.len() < 3
    || vorpal_ann::is_prose_stopword(tok)
    || matches!(
      tok,
      "get"
        | "set"
        | "init"
        | "exit"
        | "test"
        | "tests"
        | "main"
        | "run"
        | "call"
        | "impl"
        | "from"
        | "into"
        | "with"
        | "new"
        | "add"
        | "sub"
        | "check"
        | "helper"
        | "util"
        | "utils"
        | "common"
        | "base"
        | "core"
        | "default"
        | "internal"
        | "priv"
        | "private"
        | "static"
        | "inline"
        | "func"
        | "proc"
        | "ops"
        | "dev"
        | "drv"
        | "ctx"
        | "arg"
        | "args"
        | "val"
        | "ret"
        | "err"
        | "res"
        | "tmp"
        | "len"
        | "cnt"
        | "num"
        | "idx"
        | "max"
        | "min"
        | "flag"
        | "flags"
        | "mode"
        | "type"
        | "kind"
        | "info"
        | "data"
        | "state"
        | "status"
        | "sys"
        | "show"
        | "store"
        | "probe"
        | "setup"
    )
}

/// Caller-Consensus Anchor Text (zero disk I/O, deterministic O(64) strided CSR scan):
/// aggregates the top-6 consensus identifier tokens across up to 64 evenly-strided
/// non-demoted callers (`CALLS` for callables, `OF_TYPE` for types) so undocumented or
/// cryptically named core APIs inherit their callers' shared domain vocabulary (e.g.
/// `handle_mm_fault` ← `fault page user`, `select_bad_process` ← `oom kill out memory`,
/// `rb_erase` ← `remove tree node`, `drop_gil` ← `eval gil thread`).
fn caller_anchor_tokens(
  kg: &Kg,
  ref_in_deg: &[u32],
  id: NodeId,
  kind: SymbolKind,
  self_name: &str,
  hub_cutoff: usize,
) -> Vec<String> {
  let target_edge = if matches!(
    kind,
    SymbolKind::Struct
      | SymbolKind::Class
      | SymbolKind::Interface
      | SymbolKind::Enum
      | SymbolKind::Union
  ) {
    EdgeType::OF_TYPE
  } else {
    EdgeType::CALLS
  };
  let graph = kg.graph();
  let node_u32 = id.raw() as u32;
  let in_targets = graph.in_targets(node_u32);
  let in_types = graph.in_edge_types(node_u32);
  if in_targets.is_empty() {
    return Vec::new();
  }
  let self_toks: HashSet<String> = tokenize(self_name).into_iter().collect();
  let len = in_targets.len();
  let step = (len / (MAX_CALLERS_SAMPLED * 2)).max(1);

  let mut tok_counts: HashMap<String, u32> = HashMap::new();
  let mut tok_seen: HashSet<String> = HashSet::new();
  let mut sampled_total = 0usize;
  let mut specific_callers = 0usize;

  // Prefer high-confidence (`conf == 0 || grade >= Constrained`) non-demoted callers first;
  // if none exist (e.g. multi-platform ambiguous ties like `find_vma`/`synchronize_rcu`),
  // accept any non-demoted caller so consensus still fires cleanly.
  let mut pass_hi_conf = true;
  for _pass in 0..2 {
    let mut i = 0usize;
    while i < len && sampled_total < MAX_CALLERS_SAMPLED {
      let raw_edge = EdgeType(in_types[i]);
      if raw_edge.base() == target_edge {
        let conf = raw_edge.confidence();
        let is_hi = conf == 0
          || vorpal_ingest::ResolutionGrade::from_confidence(vorpal_ingest::Confidence(conf))
            >= vorpal_ingest::ResolutionGrade::Constrained;
        if !pass_hi_conf || is_hi {
          let caller = NodeId::new(in_targets[i] as u64);
          if caller != id
            && let Some(view) = kg.node(caller)
            && !matches!(view.kind, SymbolKind::File | SymbolKind::Import)
            && !view.name.is_empty()
            && view.name != self_name
            && !crate::is_demoted_code_path(view.path)
            && bounded_in_degree(ref_in_deg, caller) <= hub_cutoff
          {
            sampled_total += 1;
            let is_specific = kg.out_degree(caller) <= MAX_CALLER_OUT_DEGREE;
            if is_specific {
              specific_callers += 1;
            }
            tok_seen.clear();
            for tok in tokenize(view.name) {
              if !is_anchor_noise_token(&tok)
                && !self_toks.contains(&tok)
                && tok_seen.insert(tok.clone())
              {
                // Weight specific callers (out_degree <= 32) slightly higher than mega-dispatchers.
                let w = if is_specific { 2u32 } else { 1u32 };
                *tok_counts.entry(tok).or_insert(0) += w;
              }
            }
          }
        }
      }
      i += step;
    }
    if sampled_total >= 4 || !pass_hi_conf {
      break;
    }
    pass_hi_conf = false;
  }

  if tok_counts.is_empty() {
    return Vec::new();
  }
  // Require multi-caller consensus (`weight >= 3`, i.e. ≥ 2 callers) whenever we sampled ≥ 4
  // callers, preventing any single random driver caller from polluting a core API's sketch.
  let min_weight = if sampled_total >= 4 {
    3u32
  } else if specific_callers > 0 {
    2u32
  } else {
    return Vec::new();
  };
  let mut ranked: Vec<(u32, String)> = tok_counts
    .into_iter()
    .filter(|&(_, w)| w >= min_weight)
    .map(|(t, w)| (w, t))
    .collect();
  ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
  ranked
    .into_iter()
    .take(MAX_CALLER_ANCHORS)
    .map(|(_, t)| t)
    .collect()
}

/// Top non-trivial member names (`HAS_METHOD` ahead of `HAS_FIELD`) for type/container
/// definitions (`Struct`, `Class`, `Interface`, `Enum`, `Union`) — gives struct/class
/// definitions searchable vocabulary from their own methods and fields.
fn container_members(kg: &Kg, id: NodeId, self_name: &str) -> Vec<String> {
  let graph = kg.graph();
  let node_u32 = id.raw() as u32;
  let mut items: Vec<(u8, String)> = Vec::new();
  for (&target, &raw) in graph
    .out_targets(node_u32)
    .iter()
    .zip(graph.out_edge_types(node_u32))
  {
    let base = EdgeType(raw).base();
    let prio = if base == EdgeType::HAS_METHOD {
      0u8
    } else if base == EdgeType::HAS_FIELD {
      1u8
    } else {
      continue;
    };
    let Some(view) = kg.node(NodeId::new(target as u64)) else {
      continue;
    };
    let name = view.name;
    if name.len() < 3
      || name.starts_with('_')
      || name == self_name
      || matches!(
        name,
        "new" | "default" | "fmt" | "drop" | "clone" | "eq" | "hash" | "deref" | "len" | "is_empty"
      )
    {
      continue;
    }
    items.push((prio, name.to_string()));
  }
  if items.is_empty() {
    return Vec::new();
  }
  items.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
  items.dedup_by(|a, b| a.1 == b.1);
  items
    .into_iter()
    .take(MAX_CONTAINER_MEMBERS)
    .map(|(_, n)| n)
    .collect()
}

/// Top non-hub `IMPLEMENTS` (priority 0) and `OF_TYPE` (priority 1) type targets referenced
/// by `id` — gives functions and classes their domain struct/trait/interface names while
/// deduplicating against tokens already present in `signature` so the surface stays crisp.
fn non_hub_type_refs(
  kg: &Kg,
  ref_in_deg: &[u32],
  id: NodeId,
  self_name: &str,
  signature: &str,
  hub_cutoff: usize,
) -> Vec<String> {
  let graph = kg.graph();
  let node_u32 = id.raw() as u32;
  let mut refs: Vec<(u8, usize, u64, String)> = Vec::new();
  for (&target, &raw) in graph
    .out_targets(node_u32)
    .iter()
    .zip(graph.out_edge_types(node_u32))
  {
    let base = EdgeType(raw).base();
    let prio = if base == EdgeType::IMPLEMENTS {
      0u8
    } else if base == EdgeType::OF_TYPE {
      1u8
    } else {
      continue;
    };
    let tid = NodeId::new(target as u64);
    if tid == id {
      continue;
    }
    let deg = bounded_in_degree(ref_in_deg, tid);
    if deg > hub_cutoff {
      continue;
    }
    let Some(view) = kg.node(tid) else {
      continue;
    };
    if view.name.len() < 3
      || view.name == self_name
      || (prio == 1 && !signature.is_empty() && signature.contains(view.name))
      || matches!(view.kind, SymbolKind::File | SymbolKind::Import)
      || crate::is_demoted_code_path(view.path)
    {
      continue;
    }
    refs.push((prio, deg, tid.raw(), view.name.to_string()));
  }
  if refs.is_empty() {
    return Vec::new();
  }
  refs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
  let mut out = Vec::with_capacity(MAX_TYPE_REFS);
  let mut seen: HashSet<String> = HashSet::new();
  for (_, _, _, name) in refs {
    if seen.insert(name.clone()) {
      out.push(name);
      if out.len() >= MAX_TYPE_REFS {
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
///
/// Returns `(is_c_api, symbol_name)`.
fn parse_rst_directive_symbol(line: &str) -> Option<(bool, String)> {
  let rest = line.trim_start().strip_prefix(".. ")?;
  let (directive, after) = rest.split_once("::")?;
  let dir = directive.trim();
  let is_c_api = matches!(dir, "c:function" | "c:macro" | "c:type" | "c:struct");
  let is_symbol_dir = is_c_api
    || matches!(
      dir,
      "function"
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
  if clean.len() >= 2 && (clean.as_bytes()[0].is_ascii_alphabetic() || clean.starts_with('_')) {
    Some((is_c_api, clean.to_string()))
  } else {
    None
  }
}

/// Extract an active module name from a Sphinx `.. module::`, `.. py:module::`, or
/// `.. currentmodule::` directive, returning the lowercased leaf module identifier.
fn parse_rst_module_directive(line: &str) -> Option<String> {
  let rest = line.trim_start().strip_prefix(".. ")?;
  let (directive, after) = rest.split_once("::")?;
  if !matches!(directive.trim(), "module" | "py:module" | "currentmodule" | "py:currentmodule") {
    return None;
  }
  let mod_tok = after.split_whitespace().next()?;
  let leaf = mod_tok.rsplit('.').next().unwrap_or(mod_tok);
  let clean = leaf.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
  (clean.len() >= 2).then(|| clean.to_ascii_lowercase())
}

/// Parse Sphinx `.rst` directives from `text`, returning `(module_hint, symbol_name, clean_doc)`
/// triples. C-API directives carry `module_hint = None` (global C namespace); Python/module
/// directives carry the active `.. module::` / `.. currentmodule::` (or `default_module`) so
/// identically named APIs across modules (`json.loads` vs `pickle.loads`) never overwrite each other.
pub(crate) fn extract_rst_docs_scoped(
  text: &str,
  default_module: Option<&str>,
) -> Vec<(Option<String>, String, String)> {
  let mut out = Vec::new();
  let lines: Vec<&str> = text.lines().collect();
  let mut active_module: Option<String> = default_module.map(|m| m.to_ascii_lowercase());
  let mut i = 0usize;
  while i < lines.len() {
    let trimmed = lines[i].trim_start();
    if let Some(m) = parse_rst_module_directive(trimmed) {
      active_module = Some(m);
      i += 1;
      continue;
    }
    if let Some((is_c_api, sym)) = parse_rst_directive_symbol(trimmed) {
      let dir_indent = lines[i].len() - trimmed.len();
      let mut syms = vec![(is_c_api, sym)];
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
      // Collect indented directive body up to the first non-indented line or 48 lines.
      // Properly skip nested Sphinx directives (`.. index::`, `.. versionadded::`,
      // `.. note::`, etc.) together with their indented sub-blocks, plus `Declared in ...`
      // metadata lines, so the real API description is always captured.
      let mut body_lines: Vec<String> = Vec::new();
      let mut seen_para = false;
      let mut scanned = 0usize;
      let mut skip_nested_indent: Option<usize> = None;
      while i < lines.len() && scanned < 48 {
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
        if let Some(nest_indent) = skip_nested_indent {
          if indent > nest_indent {
            i += 1;
            scanned += 1;
            continue;
          }
          skip_nested_indent = None;
        }
        // Skip directive options (`:noindex:`, `:module:`) and nested `.. index::`/`.. versionadded::`.
        if t.starts_with(':') {
          if seen_para {
            break;
          }
          i += 1;
          scanned += 1;
          continue;
        }
        if t.starts_with(".. ") {
          if seen_para {
            break;
          }
          skip_nested_indent = Some(indent);
          i += 1;
          scanned += 1;
          continue;
        }
        // Skip Sphinx C-API header metadata (`Declared in ...` or `Part of the Stable ABI.`).
        if !seen_para
          && (t.starts_with("Declared in ")
            || t.starts_with("Part of the ")
            || t.starts_with("*Return value:"))
        {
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
          for (sym_is_c, s) in syms {
            let hint = if sym_is_c { None } else { active_module.clone() };
            out.push((hint, s, summary.clone()));
          }
        }
      }
      continue;
    }
    i += 1;
  }
  out
}

/// Parse Sphinx `.rst` directives from `text`, returning `(symbol_name, clean_doc)` pairs.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn extract_rst_docs(text: &str) -> Vec<(String, String)> {
  extract_rst_docs_scoped(text, None)
    .into_iter()
    .map(|(_, sym, doc)| (sym, doc))
    .collect()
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
    // Fast check: kerneldoc header comments start with `func_name() - `, `func_name - `,
    // or `func_name: - `, or precede a C prototype / `#define`.
    let mut lines: Vec<String> = Vec::new();
    let mut kdoc_sym: Option<String> = None;
    for l in raw_comment.lines().take(40) {
      let c = l.trim().trim_start_matches('*').trim();
      if c.is_empty() {
        if !lines.is_empty() {
          lines.push(String::new());
        }
        continue;
      }
      if kdoc_sym.is_none()
        && lines.is_empty()
        && let Some((pre, _)) = find_kdoc_dash(c)
        && pre < 80
      {
        let cand = c[..pre].trim().trim_end_matches(':').trim_end_matches("()");
        if cand.len() >= 2
          && cand
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
          kdoc_sym = Some(cand.to_string());
        }
      }
      lines.push(c.to_string());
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
      let summary = clean_doc_sentence_lines(&lines);
      if summary.split_whitespace().count() >= 3 {
        out.push((sym, summary));
      }
    }
  }
  out
}

/// External symbol documentation collected from `.rst` files, `.h`/`.hpp` prototypes,
/// and `PyDoc_STRVAR` blocks — module-scoped entries (`(module, sym)`) prevent cross-module
/// name collisions (`json.loads` vs `pickle.loads`), while unambiguous / C-global symbols
/// live in `unique`.
struct ExternalDocs {
  scoped: HashMap<(String, String), String>,
  unique: HashMap<String, String>,
}

impl ExternalDocs {
  fn lookup(&self, rel_path: &str, sym: &str) -> Option<&str> {
    let basename = rel_path.rsplit('/').next().unwrap_or(rel_path);
    let stem = basename
      .rsplit_once('.')
      .map_or(basename, |(s, _)| s)
      .to_ascii_lowercase();
    if !stem.is_empty() && stem != "__init__" && stem != "mod" && stem != "lib" && stem != "index"
      && let Some(doc) = self.scoped.get(&(stem, sym.to_string()))
    {
      return Some(doc.as_str());
    }
    if let Some(parent) = crate::meaningful_parent_dir(rel_path) {
      let parent_lower = parent.to_ascii_lowercase();
      if let Some(doc) = self.scoped.get(&(parent_lower, sym.to_string())) {
        return Some(doc.as_str());
      }
    }
    self.unique.get(sym).map(String::as_str)
  }
}

/// Merge an authoritative external API doc (`ext`, from `.rst` / `.h` prototype / `PyDoc_STRVAR`)
/// with a definition's own leading comment / docstring (`own_doc`):
/// - Empty `own_doc` → `ext`
/// - Terse `own_doc` (< 5 words) → `ext` + `own_doc`
/// - Substantive `own_doc` whose distinctive tokens (`len >= 4`) cover < 35% of `ext`'s
///   (e.g. an internal C locking/iteration note above a public API whose real summary lives
///   in `.rst` or `.h`) → prepend `ext`'s concise summary before `own_doc` (bounded by
///   `MAX_DOC_TOKENS`).
fn merge_external_doc(own_doc: &str, ext: &str) -> String {
  if own_doc.is_empty() {
    return ext.to_string();
  }
  let own_words = own_doc.split_whitespace().count();
  if own_words < 5 {
    return format!("{ext} {own_doc}")
      .split_whitespace()
      .take(MAX_DOC_TOKENS)
      .collect::<Vec<_>>()
      .join(" ");
  }
  let own_set: HashSet<String> = tokenize(own_doc)
    .into_iter()
    .filter(|t| t.len() >= 4)
    .collect();
  let ext_toks: Vec<String> = tokenize(ext)
    .into_iter()
    .filter(|t| t.len() >= 4)
    .collect();
  if ext_toks.is_empty() {
    return own_doc.to_string();
  }
  let shared = ext_toks.iter().filter(|t| own_set.contains(*t)).count();
  if shared * 100 < ext_toks.len() * 35 {
    let ext_prefix: String = ext
      .split_whitespace()
      .take(32)
      .collect::<Vec<_>>()
      .join(" ");
    format!("{ext_prefix} {own_doc}")
      .split_whitespace()
      .take(MAX_DOC_TOKENS)
      .collect::<Vec<_>>()
      .join(" ")
  } else {
    own_doc.to_string()
  }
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
) -> ExternalDocs {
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

  type RstDocGroup = (String, Vec<(Option<String>, String, String)>);
  let rst_groups: Vec<RstDocGroup> = rst_files
    .par_iter()
    .filter_map(|p| {
      let meta = fs::metadata(p).ok()?;
      if meta.len() > 2 * 1024 * 1024 {
        return None;
      }
      let text = fs::read_to_string(p).ok()?;
      let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
      // `asyncio-task.rst` → default module `"asyncio"`, `logging.handlers.rst` → `"handlers"`.
      let default_mod = stem
        .rsplit('.')
        .next()
        .unwrap_or(stem)
        .split('-')
        .next()
        .filter(|s| s.len() >= 2);
      let pairs = extract_rst_docs_scoped(&text, default_mod);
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
    .filter(|run| !crate::is_demoted_code_path(&run.path))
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

  // Deterministic merge:
  // 1. C header prototypes & PyDoc_STRVAR go into `unique` (global C namespace).
  // 2. `.rst` C-API entries (`module_hint == None`) go into `unique`.
  // 3. `.rst` module-scoped entries go into `scoped[(module, sym)]`, AND into `unique[sym]`
  //    ONLY if `sym` appears under strictly ONE distinct module (so `json.loads` and
  //    `pickle.loads` stay strictly module-scoped and never poison each other!).
  let mut unique: HashMap<String, String> = HashMap::new();
  let mut scoped: HashMap<(String, String), String> = HashMap::new();
  let mut code_groups = code_groups;
  code_groups.sort_by(|a, b| a.0.cmp(&b.0));
  for (_, pairs) in code_groups {
    for (sym, doc) in pairs {
      unique.entry(sym).or_insert(doc);
    }
  }
  let mut rst_groups = rst_groups;
  rst_groups.sort_by(|a, b| a.0.cmp(&b.0));
  let mut sym_modules: HashMap<String, HashSet<String>> = HashMap::new();
  let mut scoped_candidates: Vec<(String, String, String)> = Vec::new();
  for (_, entries) in rst_groups {
    for (mod_hint, sym, doc) in entries {
      match mod_hint {
        None => {
          unique.entry(sym).or_insert(doc);
        }
        Some(m) => {
          sym_modules.entry(sym.clone()).or_default().insert(m.clone());
          scoped.entry((m.clone(), sym.clone())).or_insert_with(|| doc.clone());
          scoped_candidates.push((m, sym, doc));
        }
      }
    }
  }
  for (_, sym, doc) in scoped_candidates {
    if sym_modules.get(&sym).is_some_and(|mods| mods.len() == 1) {
      unique.entry(sym).or_insert(doc);
    }
  }
  ExternalDocs { scoped, unique }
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
    let ref_in_deg = bounded_referential_in_degrees(kg, hub_cutoff);
    let runs = crate::cached_runs(kg, Some(dir));
    let pack = crate::cached_pack(dir);
    let embed_root = crate::embedding_root(kg);
    let ext_docs = collect_external_docs(kg, &runs, pack.as_deref());

    // Parallel per-file extraction (each file read once, verified against the pack,
    // deterministic per-node output regardless of scheduling).
    let per_run: Vec<Vec<(u32, String, String)>> = runs
      .par_iter()
      .map_init(
        || Vec::<u8>::with_capacity(16 * 1024),
        |buf, run| {
          let mut rows = Vec::new();
          if crate::is_non_code_doc_path(&run.path) {
            return rows;
          }
          let rel_path = run.path.strip_prefix(embed_root.as_str()).unwrap_or(&run.path);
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
              // Keep only DOCUMENTED C99/C11 function-like callable API macros (e.g.
              // `kzalloc(size, flags)`, `alloc_workqueue(fmt, ...)`) so undocumented wrapper
              // macros never flood BM25F or crowd out real functions (`iget_locked`,
              // `kmap_local_page`), while documented API macros get full sketches!
              let is_fn_macro = kg
                .node(node)
                .is_some_and(|v| crate::is_callable_macro(&v));
              if !is_fn_macro {
                continue;
              }
              let own_doc = if let Some(b) = bytes
                && end > start
              {
                clean_doc_sentence_lines(&leading_comment_lines(b, start, &run.path))
              } else {
                String::new()
              };
              let doc = if own_doc.split_whitespace().count() >= 2 {
                own_doc
              } else if !path_is_test
                && let Some(ext) = ext_docs.lookup(rel_path, self_name)
                && ext.split_whitespace().count() >= 2
              {
                ext.to_string()
              } else {
                continue;
              };
              let callees = non_hub_callees(kg, &ref_in_deg, node, hub_cutoff);
              let mut sketch = doc.clone();
              for callee in callees.iter().take(4) {
                sketch.push(' ');
                sketch.push_str(callee);
              }
              rows.push((id as u32, doc, sketch));
              continue;
            }

            let is_python_file = run.path.ends_with(".py") || run.path.ends_with(".pyi");
            let own_doc = if let Some(b) = bytes {
              if end > start {
                if is_python_file {
                  // In Python, the in-body docstring is the canonical API documentation;
                  // fall back to a leading `#` comment only when no docstring exists.
                  let body_doc = clean_doc_sentence(&body_docstring(b, (start, end)));
                  if !body_doc.is_empty() {
                    body_doc
                  } else {
                    clean_doc_sentence_lines(&leading_comment_lines(b, start, &run.path))
                  }
                } else {
                  let raw_lines = leading_comment_lines(b, start, &run.path);
                  let lead_doc = clean_doc_sentence_lines(&raw_lines);
                  if !lead_doc.is_empty() {
                    lead_doc
                  } else {
                    clean_doc_sentence(&body_docstring(b, (start, end)))
                  }
                }
              } else {
                String::new()
              }
            } else {
              String::new()
            };

            // Attach or merge authoritative external docs (`.rst`, sibling `.h` prototype
            // docs, `PyDoc_STRVAR`) onto non-test primary definitions — module-scoped lookup
            // prevents cross-module collisions (`json.loads` vs `pickle.loads`), and
            // `merge_external_doc` combines public API specs with unrelated internal caveats.
            let doc = if !path_is_test
              && matches!(
                kind,
                SymbolKind::Function
                  | SymbolKind::Method
                  | SymbolKind::Class
                  | SymbolKind::Struct
                  | SymbolKind::Interface
              )
              && let Some(ext) = ext_docs.lookup(rel_path, self_name)
            {
              merge_external_doc(&own_doc, ext)
            } else {
              own_doc
            };

            let own_words = doc.split_whitespace().count();
            let rich_doc = own_words >= 8;
            let mut callees = non_hub_callees(kg, &ref_in_deg, node, hub_cutoff);
            let mut callers = caller_anchor_tokens(kg, &ref_in_deg, node, kind, self_name, hub_cutoff);
            if rich_doc {
              // Preserve crisp Field-2 BM25F length normalization on well-documented APIs
              // (`d_lookup`, `skb_clone`, `PyObject_Str`, `folio_mark_dirty`) while still
              // giving undocumented/terse APIs full behavioral enrichment!
              callees.truncate(4);
              callers.truncate(3);
            }
            let members = if !rich_doc
              && matches!(
                kind,
                SymbolKind::Struct
                  | SymbolKind::Class
                  | SymbolKind::Interface
                  | SymbolKind::Enum
                  | SymbolKind::Union
              ) {
              container_members(kg, node, self_name)
            } else {
              Vec::new()
            };
            let sig_str = kg.node(node).map_or("", |v| v.signature);
            let type_refs = if !rich_doc
              && matches!(
                kind,
                SymbolKind::Function
                  | SymbolKind::Method
                  | SymbolKind::Constructor
                  | SymbolKind::Struct
                  | SymbolKind::Class
              ) {
              non_hub_type_refs(kg, &ref_in_deg, node, self_name, sig_str, hub_cutoff)
            } else {
              Vec::new()
            };
            let is_primary_def = matches!(
              kind,
              SymbolKind::Function
                | SymbolKind::Method
                | SymbolKind::Constructor
                | SymbolKind::Struct
                | SymbolKind::Class
                | SymbolKind::Enum
                | SymbolKind::Interface
            );
            let path_is_demoted = crate::is_demoted_code_path(rel_path);
            let str_tokens = if let Some(b) = bytes {
              if end > start {
                extract_string_tokens(b, (start, end))
              } else {
                Vec::new()
              }
            } else {
              Vec::new()
            };
            // Harvest up to 8 distinctive domain words from in-body explanatory comments ONLY
            // on referenced (`in_degree >= 1`) undocumented/terse primary definitions, keeping
            // BM25F crisp across mega-corpora while enriching undocumented core APIs
            // (`select_bad_process`, `mro_implementation_unlocked`, `drop_gil`).
            let body_comments = if is_primary_def
              && !path_is_demoted
              && own_words < 5
              && bounded_in_degree(&ref_in_deg, node) >= 1
              && let Some(b) = bytes
              && end > start
            {
              let mut existing_toks: HashSet<String> = HashSet::new();
              for t in tokenize(self_name) {
                existing_toks.insert(t);
              }
              for t in tokenize(&doc) {
                existing_toks.insert(t);
              }
              for c in &callees {
                for t in tokenize(c) {
                  existing_toks.insert(t);
                }
              }
              extract_body_comment_tokens(b, (start, end), &run.path, &existing_toks)
            } else {
              Vec::new()
            };

            // Inherit concise file/module header onto non-test primary definitions:
            // - When `own_words < 5`: inherit full `short_file_doc` (up to 18 words) right
            //   after `doc` (e.g. `rb_erase`, `hrtimer_interrupt`, `Supervisor`).
            // - When `own_words >= 5`: if `< 40%` of `short_file_doc`'s distinctive tokens
            //   already appear in `doc`, append up to 12 words at the tail of `sketch` so
            //   functions inherit their module's domain nouns (`observed.rs`, `cochange.rs`,
            //   `dictobject.c`) without diluting their own doc sentence!
            let mut inherited_file = String::new();
            let mut tail_file_doc = String::new();
            if !path_is_test && is_primary_def && !short_file_doc.is_empty() {
              if own_words < 5 {
                inherited_file = short_file_doc.clone();
              } else {
                let doc_set: HashSet<String> = tokenize(&doc)
                  .into_iter()
                  .filter(|t| t.len() >= 4)
                  .collect();
                let file_toks: Vec<String> = tokenize(&short_file_doc)
                  .into_iter()
                  .filter(|t| t.len() >= 4)
                  .collect();
                if !file_toks.is_empty() {
                  let shared = file_toks.iter().filter(|t| doc_set.contains(*t)).count();
                  if shared * 100 < file_toks.len() * 40 {
                    tail_file_doc = short_file_doc
                      .split_whitespace()
                      .take(12)
                      .collect::<Vec<_>>()
                      .join(" ");
                  }
                }
              }
            }

            if doc.is_empty()
              && inherited_file.is_empty()
              && tail_file_doc.is_empty()
              && callees.is_empty()
              && callers.is_empty()
              && members.is_empty()
              && type_refs.is_empty()
              && body_comments.is_empty()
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
              sketch.push_str(&inherited_file);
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
            for member in &members {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(member);
            }
            for tref in &type_refs {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(tref);
            }
            for tok in &body_comments {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(tok);
            }
            for tok in &str_tokens {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(tok);
            }
            if !tail_file_doc.is_empty() {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(&tail_file_doc);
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

    // Thin-wrapper callee doc inheritance (1-hop, reading strictly from immutable own-`doc`
    // strings so order is 100% deterministic with zero multi-hop drift):
    // When a compact non-test callable (`span <= 1024 B`, `out_degree <= 4`) has `< 4` words
    // of own doc (`robust_prune`, `schedule_work`, `request_irq`, `submit_bio`,
    // `PyDict_SetItemString`, `kern_path`), prepend up to 18 words of its primary non-hub
    // callee's own doc into `sketch` (never `doc_sentence`), preferring same-file callees.
    let inherited_wrapper_docs: Vec<(usize, String)> = (0..node_count)
      .into_par_iter()
      .filter_map(|i| {
        if per_node[i].0.split_whitespace().count() >= 4 {
          return None;
        }
        let node = NodeId::new(i as u64);
        let view = kg.node(node)?;
        let is_callable = matches!(
          view.kind,
          SymbolKind::Function | SymbolKind::Method | SymbolKind::Constructor
        ) || crate::is_callable_macro(&view);
        if !is_callable
          || crate::is_non_code_doc_path(view.path)
          || is_test_path(view.path)
          || view.name.starts_with('_')
        {
          return None;
        }
        let is_header = view.path.ends_with(".h")
          || view.path.ends_with(".hpp")
          || view.path.ends_with(".hh")
          || view.path.ends_with(".hxx");
        if !view.exported && !is_header {
          return None;
        }
        let span_len = view.span.1.saturating_sub(view.span.0);
        let out_deg = kg.out_degree(node);
        if span_len > 1024 || out_deg > 6 {
          return None;
        }
        let self_toks: Vec<String> = tokenize(view.name);
        let mut best: Option<(u8, usize, u64, &str)> = None;
        for (target, _) in kg.outgoing_with_confidence(node, EdgeType::CALLS) {
          if target == node {
            continue;
          }
          let tid = target.raw() as usize;
          let Some((callee_doc, _)) = per_node.get(tid) else {
            continue;
          };
          if callee_doc.split_whitespace().count() < 5 {
            continue;
          }
          let same_file = kg.node_path(target).is_some_and(|tp| tp == view.path);
          let shares_tok = kg.node_name(target).is_some_and(|cn| {
            tokenize(cn)
              .iter()
              .any(|ct| ct.len() >= 3 && self_toks.iter().any(|st| st == ct))
          });
          let bounded = bounded_in_degree(&ref_in_deg, target);
          if !shares_tok && bounded > hub_cutoff {
            continue;
          }
          let deg = if bounded > hub_cutoff {
            kg.in_degree_referential(target)
          } else {
            bounded
          };
          if !same_file && !shares_tok && out_deg > 2 {
            continue;
          }
          if out_deg > 4 && !shares_tok {
            continue;
          }
          let same_file_rank = u8::from(!same_file);
          let cand = (same_file_rank, deg, target.raw(), callee_doc.as_str());
          if best.is_none_or(|b| (cand.0, cand.1, cand.2) < (b.0, b.1, b.2)) {
            best = Some(cand);
          }
        }
        let (_, _, _, callee_doc) = best?;
        let snippet = callee_doc
          .split_whitespace()
          .take(18)
          .collect::<Vec<_>>()
          .join(" ");
        (!snippet.is_empty()).then_some((i, snippet))
      })
      .collect();
    for (i, snippet) in inherited_wrapper_docs {
      if per_node[i].1.is_empty() {
        per_node[i].1 = snippet;
      } else {
        per_node[i].1 = format!("{snippet} {}", per_node[i].1);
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
        "@brief Shrink oversized text before display. Keeps second sentence. Keeps third sentence. Keeps fourth sentence. Keeps fifth sentence. Drops sixth sentence."
      ),
      "Shrink oversized text before display. Keeps second sentence. Keeps third sentence. Keeps fourth sentence. Keeps fifth sentence."
    );
    assert_eq!(
      clean_doc_sentence("skb_clone\t-\tduplicate an sk_buff"),
      "duplicate an sk_buff"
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
    let unstarred = b"// SPDX-License-Identifier: GPL-2.0-or-later\n/*\n  Red Black Trees\n  (C) 1999 Author\n*/\nvoid rb_erase(void) {}\n";
    assert_eq!(file_header_doc(unstarred, "lib/rbtree.c"), "Red Black Trees");
    let kdoc_multiline: Vec<String> = vec![
      "wake_up_process - Wake up a specific process".into(),
      "@p: The process to be woken up.".into(),
      "".into(),
      "Attempt to wake up the nominated process and move it to the set of runnable processes.".into(),
    ];
    let cleaned_kdoc = clean_doc_sentence_lines(&kdoc_multiline);
    assert!(cleaned_kdoc.contains("Wake up a specific process"), "{cleaned_kdoc}");
    assert!(cleaned_kdoc.contains("runnable processes"), "{cleaned_kdoc}");
    let param_only: Vec<String> = vec![
      "hrtimer_start_range_ns - (re)start an hrtimer".into(),
      "@timer: the timer to be added".into(),
      "@tim: expiry time".into(),
      "@delta_ns: slack range for the timer".into(),
    ];
    let cleaned_po = clean_doc_sentence_lines(&param_only);
    assert!(cleaned_po.contains("expiry time"), "{cleaned_po}");
    assert!(cleaned_po.contains("slack range"), "{cleaned_po}");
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

    // Module-scoped `.rst` disambiguation prevents `json.loads` / `pickle.loads` collisions.
    let json_rst = ".. module:: json\n\n.. function:: loads(s)\n\n   Deserialize a JSON string document to a Python object.\n";
    let pickle_rst = ".. module:: pickle\n\n.. function:: loads(data)\n\n   Read a pickled object hierarchy from a bytes object.\n";
    let mut scoped: HashMap<(String, String), String> = HashMap::new();
    for (m, s, d) in extract_rst_docs_scoped(json_rst, Some("json"))
      .into_iter()
      .chain(extract_rst_docs_scoped(pickle_rst, Some("pickle")))
    {
      scoped.insert((m.unwrap(), s), d);
    }
    let ext = ExternalDocs {
      scoped,
      unique: HashMap::new(),
    };
    assert!(
      ext
        .lookup("Lib/json/__init__.py", "loads")
        .unwrap()
        .contains("JSON")
    );
    assert!(
      ext
        .lookup("Lib/pickle.py", "loads")
        .unwrap()
        .contains("pickled")
    );
    // `merge_external_doc` combines public API spec with an unrelated internal comment.
    let merged = merge_external_doc(
      "Safe to iterate over entries when replacing existing values.",
      "Insert val into the dictionary p with a key of key.",
    );
    assert!(merged.contains("Insert val into the dictionary"), "{merged}");
    assert!(merged.contains("Safe to iterate"), "{merged}");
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
}
