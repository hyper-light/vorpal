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
//!   `[VSKT][version u32 = 10][stamp u64][node_count u64]`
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
/// allocation (delegates to the single canonical `vorpal_ann::learned::for_each_token`).
#[inline]
pub(crate) fn for_each_token(text: &str, _scratch: &mut String, emit: impl FnMut(&str)) {
  vorpal_ann::learned::for_each_token(text, emit);
}

const MAGIC: &[u8; 4] = b"VSKT";
pub(crate) const VERSION: u32 = 10;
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
/// Maximum bytes scanned inside a callable body (after the signature head) for compound
/// domain identifiers.
const MAX_BODY_IDENT_SCAN_BYTES: usize = 2048;
/// Maximum Pass-1 candidate compound body identifiers retained per callable before corpus
/// `sqrt(callables)` hub filtering and rarest-first selection.
const MAX_BODY_IDENT_CANDIDATES: usize = 12;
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
  for seg in path.split(['/', '\\']) {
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
    || ends_with_ascii_ci(last, "_test.rb")
    || ends_with_ascii_ci(last, "_spec.rb")
    || ends_with_ascii_ci(last, "_test.exs")
    || ends_with_ascii_ci(last, "_test.swift")
    || ends_with_ascii_ci(last, "tests.swift")
    || ends_with_ascii_ci(last, "test.kt")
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

/// Whether `line` is a language-agnostic comment pragma, linter/formatter directive, RDoc
/// visibility/markup directive, or pure decorative divider line (never domain prose).
fn is_doc_pragma_or_directive(line: &str) -> bool {
  let t = line.trim();
  if t.is_empty() {
    return false;
  }
  if t.len() >= 3
    && t
      .bytes()
      .all(|b| matches!(b, b'-' | b'=' | b'*' | b'#' | b'_' | b'~'))
  {
    return true;
  }
  let lower = t.to_ascii_lowercase();
  let s = lower.as_str();
  if let Some(rest) = s.strip_prefix("typed:") {
    return matches!(rest.trim(), "ignore" | "false" | "true" | "strict" | "strong");
  }
  if let Some(rest) = s.strip_prefix("coding:").or_else(|| s.strip_prefix("encoding:")) {
    let tok = rest.trim().trim_end_matches("-*-").trim();
    return !tok.is_empty()
      && tok.len() <= 32
      && tok
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
  }
  const RDOC_DIRECTIVES: [&str; 11] = [
    ":nodoc:",
    ":markup:",
    ":call-seq:",
    ":yields:",
    ":category:",
    ":doc:",
    ":stopdoc:",
    ":startdoc:",
    ":method:",
    ":singleton-method:",
    ":include:",
  ];
  if RDOC_DIRECTIVES
    .iter()
    .any(|&d| s == d || s.strip_prefix(d).is_some_and(|r| r.starts_with(char::is_whitespace)))
  {
    return true;
  }
  s.starts_with("frozen_string_literal:")
    || s.starts_with("rubocop:")
    || (s.starts_with("-*-")
      && (s.contains("coding:")
        || s.contains("encoding:")
        || s.contains("frozen_string_literal:")))
    || s.starts_with("eslint-")
    || s.starts_with("pylint:")
    || s.starts_with("mypy:")
    || s.starts_with("noqa")
    || s.starts_with("type: ignore")
    || s.starts_with("shellcheck ")
    || s.starts_with("fmt: off")
    || s.starts_with("fmt: on")
    || s.starts_with("prettier-ignore")
    || s.starts_with("clang-format ")
}

/// Parse a CommonMark fenced code block delimiter line (` ``` ` or `~~~`, run length >= 3),
/// returning `(fence_byte, run_len, rest_after_fence)`.
fn parse_code_fence_line(t: &str) -> Option<(u8, usize, &str)> {
  let bytes = t.as_bytes();
  let &ch = bytes.first()?;
  if ch != b'`' && ch != b'~' {
    return None;
  }
  let run_len = bytes.iter().take_while(|&&b| b == ch).count();
  if run_len >= 3 {
    Some((ch, run_len, &t[run_len..]))
  } else {
    None
  }
}

/// Strip leading RDoc/Markdown heading markers (`= `, `== `, `=== `, `# `, `## `, `#### `, etc.)
/// only when followed by ASCII whitespace, leaving `#method` references untouched.
fn strip_doc_heading_marker(line: &str) -> &str {
  let b = line.as_bytes();
  let mut i = 0usize;
  while i < b.len() && matches!(b[i], b'=' | b'#') {
    i += 1;
  }
  if i > 0 && b.get(i).is_some_and(u8::is_ascii_whitespace) {
    line[i..].trim_start()
  } else {
    line
  }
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

/// Count leading visual indentation columns (`' '` = 1, `'\t'` = 4).
#[inline]
fn leading_indent(raw: &str) -> usize {
  let mut col = 0usize;
  for b in raw.bytes() {
    match b {
      b' ' => col += 1,
      b'\t' => col += 4,
      _ => break,
    }
  }
  col
}

/// Whether trimmed line `t` begins a Markdown/RDoc bullet or numbered list item.
#[inline]
fn is_list_item_line(t: &str) -> bool {
  if t.starts_with("- ") || t.starts_with("* ") || t.starts_with("+ ") {
    return true;
  }
  let bytes = t.as_bytes();
  let digits = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
  digits > 0 && bytes.get(digits) == Some(&b'.') && bytes.get(digits + 1) == Some(&b' ')
}

/// Whether `t` contains an identifier-adjacent call `ident(...)` (requiring `(` immediately
/// preceded by an identifier/subscript/call character, never whitespace-preceded English
/// parentheticals like `(returns NULL on OOM)`).
#[inline]
fn has_ident_call(t: &str) -> bool {
  let bytes = t.as_bytes();
  for (i, &b) in bytes.iter().enumerate() {
    if b == b'('
      && i > 0
      && {
        let prev = bytes[i - 1];
        prev.is_ascii_alphanumeric() || matches!(prev, b'_' | b')' | b']')
      }
      && bytes[i + 1..].contains(&b')')
    {
      return true;
    }
  }
  false
}

/// Whether `t` begins directly with an identifier call token (e.g. `remove_column(:t, :c)`,
/// `@person.try(:name)`, `User.find(1)`).
#[inline]
fn starts_with_ident_call(t: &str) -> bool {
  let first = t.split_whitespace().next().unwrap_or("");
  let bytes = first.as_bytes();
  let Some(open) = bytes.iter().position(|&b| b == b'(') else {
    return false;
  };
  open > 0
    && {
      let prev = bytes[open - 1];
      prev.is_ascii_alphanumeric() || matches!(prev, b'_' | b')' | b']')
    }
    && t.as_bytes()[open + 1..].contains(&b')')
}

/// Whether `t` starts like a normal English prose sentence: a capitalized word (`[A-Z][a-zA-Z]*`
/// with at least one lowercase letter, excluding ALL_CAPS SQL keywords like `ALTER`/`SELECT`)
/// immediately followed by whitespace (excluding `ClassName.method()` / `Foo::bar`).
#[inline]
fn starts_with_capitalized_prose_word(t: &str) -> bool {
  let bytes = t.as_bytes();
  if bytes.len() < 3 || !bytes[0].is_ascii_uppercase() {
    return false;
  }
  let mut i = 1usize;
  let mut has_lower = false;
  while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
    if bytes[i].is_ascii_lowercase() {
      has_lower = true;
    }
    i += 1;
  }
  has_lower && bytes.get(i).is_some_and(u8::is_ascii_whitespace)
}

/// Whether an indented RDoc/Sphinx line looks like code rather than wrapped prose.
#[inline]
fn looks_like_indented_code_line(t: &str) -> bool {
  let strong_code = t.starts_with("def ")
    || t.starts_with("class ")
    || t.starts_with("module ")
    || t == "end"
    || t.starts_with("end ")
    || t.starts_with("end.")
    || t.starts_with("end;")
    || t.starts_with("end)")
    || t.starts_with("ALTER ")
    || t.starts_with("SELECT ")
    || t.starts_with("CREATE ")
    || t.starts_with("INSERT ")
    || t.starts_with("fn ")
    || t.starts_with("let ")
    || t.starts_with("import ")
    || t.starts_with(">>>")
    || t.starts_with("$ ")
    || t.contains("= ")
    || t.contains("=>")
    || t.contains("::")
    || t.contains('{')
    || t.contains('}')
    || starts_with_ident_call(t);
  if strong_code {
    return true;
  }
  !starts_with_capitalized_prose_word(t) && (t.contains("->") || has_ident_call(t))
}

/// Line-aware doc cleaner for Kerneldoc, Javadoc, Doxygen, Rustdoc, RDoc, and Python docstrings:
/// preserves BOTH the summary line AND the main description paragraph(s) that follow
/// `@arg:` parameter blocks (fixing Linux kerneldoc where `@param:` sits between the
/// one-line title and the detailed description!), skips fenced and indented RDoc/Sphinx code
/// blocks and comment pragmas, and appends concise parameter descriptions within
/// [`MAX_DOC_TOKENS`].
pub(crate) fn clean_doc_sentence_lines(lines: &[String]) -> String {
  if lines.is_empty() {
    return String::new();
  }
  let base_indent = lines
    .iter()
    .filter(|l| !l.trim().is_empty())
    .map(|l| leading_indent(l))
    .min()
    .unwrap_or(0);
  let mut lead_prose: Vec<String> = Vec::new();
  let mut body_prose: Vec<String> = Vec::new();
  let mut param_phrases: Vec<String> = Vec::new();
  let mut param_words = 0usize;
  let mut in_params = false;
  let mut past_params = false;
  let mut first_seen = false;
  let mut open_fence: Option<(u8, usize)> = None;
  let mut after_blank_or_colon = false;
  let mut in_indented_code = false;
  let mut in_call_seq = false;

  for (idx, raw) in lines.iter().enumerate() {
    let t = raw.trim();
    let rel_indent = leading_indent(raw).saturating_sub(base_indent);
    if let Some((open_ch, open_len)) = open_fence {
      if let Some((ch, run_len, rest)) = parse_code_fence_line(t)
        && ch == open_ch
        && run_len >= open_len
        && rest.trim().is_empty()
      {
        open_fence = None;
        after_blank_or_colon = true;
        in_indented_code = false;
      }
      continue;
    }
    if let Some((ch, run_len, rest)) = parse_code_fence_line(t) {
      let is_inline_backticks = ch == b'`' && rest.contains('`');
      let is_tilde_underline = ch == b'~' && run_len > 3 && rest.trim().is_empty();
      if !is_inline_backticks && !is_tilde_underline {
        // Require a matching closing fence later in `lines` (respecting any intervening
        // info-tagged opening fences so an orphan closing ```` ``` ```` before a real
        // ```` ```lang ... ``` ```` block never swallows prose between them).
        let mut nested_info_opens = 0usize;
        let mut has_matching_close = false;
        for later in &lines[idx + 1..] {
          if let Some((c_ch, c_len, c_rest)) = parse_code_fence_line(later.trim())
            && c_ch == ch
            && c_len >= run_len
          {
            let c_inline = c_ch == b'`' && c_rest.contains('`');
            if !c_inline {
              if c_rest.trim().is_empty() {
                if nested_info_opens > 0 {
                  nested_info_opens -= 1;
                } else {
                  has_matching_close = true;
                  break;
                }
              } else {
                nested_info_opens += 1;
              }
            }
          }
        }
        if has_matching_close {
          open_fence = Some((ch, run_len));
          in_indented_code = false;
          continue;
        }
        if rest.trim().is_empty() {
          continue;
        }
      }
    }
    if t.is_empty() {
      after_blank_or_colon = true;
      in_call_seq = false;
      if in_params {
        in_params = false;
        past_params = true;
      } else if !body_prose.is_empty() {
        // One full post-param description paragraph is plenty; stop before footnotes.
        break;
      }
      continue;
    }
    if t == ":call-seq:" {
      in_call_seq = true;
      after_blank_or_colon = true;
      continue;
    }
    if in_call_seq {
      if rel_indent >= 1 {
        continue;
      }
      in_call_seq = false;
    }
    if is_license_boilerplate(t) || is_doc_pragma_or_directive(t) {
      continue;
    }
    if !in_params && (!lead_prose.is_empty() || !body_prose.is_empty()) {
      if rel_indent >= 2 && !is_list_item_line(t) {
        if in_indented_code || (after_blank_or_colon && looks_like_indented_code_line(t)) {
          in_indented_code = true;
          continue;
        }
      } else {
        in_indented_code = false;
      }
    }
    if is_doc_footer_line(t)
      || (t.starts_with("Returns ") && (!lead_prose.is_empty() || past_params))
    {
      // Footer lines like `Returns:` (or post-summary `Returns %false...`) often sit between
      // `@param:` and the real kerneldoc body paragraph (e.g. `schedule_work`), OR at the end
      // of a docstring. Opening summary lines starting with `Returns ` (when `lead_prose` is
      // still empty and `!past_params`, e.g. Ruby `presence`) are preserved as `lead_prose`.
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
    let t = strip_doc_heading_marker(t);
    if t.is_empty() {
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
    after_blank_or_colon = cleaned.ends_with(':');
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

/// Attribution / credit header prefixes (`mm/oom_kill.c:6-7`, etc.) that should not consume
/// the file-header token budget ahead of the real domain summary — strictly explicit prefixes
/// so mid-sentence domain prose (`"inspired by SwissTable"`, `"written by workers"`) survives.
#[inline]
fn is_credit_header_line(line: &str) -> bool {
  let lower = line.to_ascii_lowercase();
  lower.starts_with("thanks go out to")
    || lower.starts_with("author:")
    || lower.starts_with("authors:")
    || lower.starts_with("written by:")
    || lower.starts_with("copyright")
    || lower.starts_with("original author")
}

/// Extract a concise file/module-level header summary (≤ [`MAX_FILE_DOC_TOKENS`] words)
/// from the top of `bytes` — handles Rust `//!`, Python module docstrings, and leading
/// C/JS/Go/Ruby/shell header comments while skipping license/copyright/credit boilerplate
/// and stopping at the first non-comment code line.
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
        // Preserve relative indentation so `clean_doc_sentence_lines` strips indented examples
        // (e.g. `Lib/copy.py`) without affecting base prose.
        let clean_lines: Vec<String> = body.lines().map(|l| l.trim_end().to_string()).collect();
        let summary = clean_doc_sentence_lines(&clean_lines);
        if is_license_boilerplate(&summary) {
          return String::new();
        }
        return summary
          .split_whitespace()
          .take(MAX_FILE_DOC_TOKENS)
          .collect::<Vec<_>>()
          .join(" ");
      }
    }
  }
  // General leading comment block at top of file (Rust `//!`, C starred & unstarred
  // `/* ... */`, `# ...`), skipping license/copyright/credit blocks and breaking at the
  // first non-comment code line.
  let ext_lower = path.rsplit('.').next().map(str::to_ascii_lowercase);
  let allow_hash = matches!(
    ext_lower.as_deref(),
    Some(
      "py" | "pyi" | "rb" | "sh" | "bash" | "zsh" | "pl" | "pm" | "r" | "jl" | "nix" | "ex"
        | "exs" | "ps1" | "tf" | "hcl" | "cmake" | "mk" | "tcl" | "cr" | "gql" | "graphql"
    )
  );
  let allow_percent = matches!(ext_lower.as_deref(), Some("erl" | "hrl"));
  let mut lines: Vec<String> = Vec::new();
  let mut started = false;
  let mut in_block_comment = false;
  let mut rust_inner_doc = false;
  let mut in_credit_para = false;
  for raw_line in text.lines().take(56) {
    let line = raw_line.trim();
    if line.is_empty() {
      in_credit_para = false;
      if started && !in_block_comment && !lines.is_empty() && !rust_inner_doc {
        break;
      }
      continue;
    }
    if !in_block_comment && line.starts_with("#!") {
      continue;
    }
    let mut closed_here = false;
    let mut trailing_code_after_close = "";
    let stripped = if in_block_comment {
      if let Some(close_at) = line.find("*/") {
        in_block_comment = false;
        closed_here = true;
        trailing_code_after_close = line[close_at + 2..].trim();
        let before = &line[..close_at];
        Some(before.strip_prefix('*').unwrap_or(before))
      } else {
        Some(line.strip_prefix('*').unwrap_or(line))
      }
    } else if let Some(s) = line.strip_prefix("//!") {
      rust_inner_doc = true;
      Some(s)
    } else if let Some(s) = line.strip_prefix("///") {
      Some(s)
    } else if let Some(s) = line.strip_prefix("//") {
      Some(s)
    } else if let Some(s) = line.strip_prefix("/**") {
      if let Some(close_at) = s.find("*/") {
        closed_here = true;
        trailing_code_after_close = s[close_at + 2..].trim();
        Some(&s[..close_at])
      } else {
        in_block_comment = true;
        Some(s)
      }
    } else if let Some(s) = line.strip_prefix("/*") {
      if let Some(close_at) = s.find("*/") {
        closed_here = true;
        trailing_code_after_close = s[close_at + 2..].trim();
        Some(&s[..close_at])
      } else {
        in_block_comment = true;
        Some(s)
      }
    } else if line == "*/" {
      if started && !lines.is_empty() {
        break;
      }
      started = false;
      in_credit_para = false;
      Some("")
    } else if started && let Some(s) = line.strip_prefix('*') {
      Some(s)
    } else if allow_hash && let Some(s) = line.strip_prefix('#') {
      Some(s)
    } else if allow_percent && let Some(s) = line.strip_prefix('%') {
      Some(s)
    } else {
      None
    };
    let Some(content) = stripped else {
      break;
    };
    let clean = content
      .trim_start_matches(['*', '!', '/', '#', '%'])
      .trim_end_matches("*/")
      .trim();
    if is_doc_pragma_or_directive(clean) && !(started && clean == "~~~") {
      continue;
    }
    started = true;
    if clean.is_empty() {
      in_credit_para = false;
    } else if in_credit_para {
      if clean.ends_with(['.', '!', '?']) {
        in_credit_para = false;
      }
    } else if is_credit_header_line(clean) {
      if clean.to_ascii_lowercase().starts_with("thanks go out to")
        && !clean.ends_with(['.', '!', '?'])
      {
        in_credit_para = true;
      }
    } else if !is_license_boilerplate(clean) {
      lines.push(clean.to_string());
    }
    if closed_here {
      if !lines.is_empty() || !trailing_code_after_close.is_empty() {
        break;
      }
      started = false;
      in_credit_para = false;
    }
  }
  if lines.is_empty() {
    return String::new();
  }
  let summary = clean_doc_sentence_lines(&lines);
  if is_license_boilerplate(&summary) {
    return String::new();
  }
  summary
    .split_whitespace()
    .take(MAX_FILE_DOC_TOKENS)
    .collect::<Vec<_>>()
    .join(" ")
}

/// Parse a Ruby RDoc detached method directive line (`# :method: <name>` or
/// `# :singleton-method: <name>`), returning `<name>`.
#[inline]
fn parse_ruby_method_directive(trimmed: &str) -> Option<&str> {
  let after_hash = trimmed.strip_prefix('#')?.trim_start();
  let rest = after_hash
    .strip_prefix(":method:")
    .or_else(|| after_hash.strip_prefix(":singleton-method:"))?;
  rest.split_whitespace().next()
}

/// Extract detached Ruby RDoc method docs (`# :method: <name>` / `# :singleton-method: <name>`)
/// from a `.rb` file. Uses a fast `memmem` precheck so non-matching files pay zero cost.
pub(crate) fn extract_ruby_detached_method_docs(bytes: &[u8]) -> HashMap<String, String> {
  if memchr::memmem::find(bytes, b":method:").is_none()
    && memchr::memmem::find(bytes, b":singleton-method:").is_none()
  {
    return HashMap::new();
  }
  let text = String::from_utf8_lossy(bytes);
  let mut out: HashMap<String, String> = HashMap::new();
  let mut active: Option<(String, Vec<String>)> = None;
  let flush = |out: &mut HashMap<String, String>, entry: (String, Vec<String>)| {
    let (name, lines) = entry;
    if !lines.is_empty() && !out.contains_key(&name) {
      let cleaned = clean_doc_sentence_lines(&lines);
      if !cleaned.is_empty() {
        out.insert(name, cleaned);
      }
    }
  };
  for raw in text.lines() {
    let trimmed = raw.trim();
    if let Some(name) = parse_ruby_method_directive(trimmed) {
      if let Some(prev) = active.take() {
        flush(&mut out, prev);
      }
      active = Some((name.to_string(), Vec::new()));
      continue;
    }
    if let Some((_, ref mut lines)) = active {
      if let Some(after_hash) = trimmed.strip_prefix('#') {
        let body = after_hash.trim_end();
        let line = body
          .strip_prefix(' ')
          .or_else(|| body.strip_prefix('\t'))
          .unwrap_or(body);
        lines.push(line.to_string());
      } else if let Some(prev) = active.take() {
        flush(&mut out, prev);
      }
    }
  }
  if let Some(prev) = active.take() {
    flush(&mut out, prev);
  }
  out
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
    if trimmed.len() < 4 || is_license_boilerplate(trimmed) || is_doc_pragma_or_directive(trimmed) {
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

/// Comment and string-literal syntax family inferred from a source file path (zero allocation).
#[derive(Clone, Copy)]
struct BodyLexSyntax {
  hash_comment: bool,
  dash_comment: bool,
  slash_comment: bool,
  single_quote_string: bool,
  triple_single_quote: bool,
}

#[inline]
fn body_lex_syntax(path: &str) -> BodyLexSyntax {
  let file_name = path.rsplit(['/', '\\']).next().unwrap_or(path);
  let ext = file_name.rsplit_once('.').map_or("", |(_, e)| e);
  let hash_comment = ext.eq_ignore_ascii_case("py")
    || ext.eq_ignore_ascii_case("pyi")
    || ext.eq_ignore_ascii_case("rb")
    || ext.eq_ignore_ascii_case("sh")
    || ext.eq_ignore_ascii_case("bash")
    || ext.eq_ignore_ascii_case("zsh")
    || ext.eq_ignore_ascii_case("pl")
    || ext.eq_ignore_ascii_case("pm")
    || ext.eq_ignore_ascii_case("r")
    || ext.eq_ignore_ascii_case("jl")
    || ext.eq_ignore_ascii_case("nix")
    || ext.eq_ignore_ascii_case("ex")
    || ext.eq_ignore_ascii_case("exs")
    || ext.eq_ignore_ascii_case("yml")
    || ext.eq_ignore_ascii_case("yaml")
    || ext.eq_ignore_ascii_case("mk")
    || file_name.eq_ignore_ascii_case("Makefile")
    || file_name.eq_ignore_ascii_case("GNUmakefile");
  let dash_comment = ext.eq_ignore_ascii_case("lua")
    || ext.eq_ignore_ascii_case("hs")
    || ext.eq_ignore_ascii_case("sql");
  let slash_comment = !hash_comment && !dash_comment;
  let triple_single_quote = ext.eq_ignore_ascii_case("py")
    || ext.eq_ignore_ascii_case("pyi")
    || ext.eq_ignore_ascii_case("ex")
    || ext.eq_ignore_ascii_case("exs");
  let single_quote_string = triple_single_quote
    || ext.eq_ignore_ascii_case("rb")
    || ext.eq_ignore_ascii_case("js")
    || ext.eq_ignore_ascii_case("jsx")
    || ext.eq_ignore_ascii_case("ts")
    || ext.eq_ignore_ascii_case("tsx")
    || ext.eq_ignore_ascii_case("mjs")
    || ext.eq_ignore_ascii_case("cjs")
    || ext.eq_ignore_ascii_case("php")
    || ext.eq_ignore_ascii_case("sh")
    || ext.eq_ignore_ascii_case("bash")
    || ext.eq_ignore_ascii_case("zsh")
    || ext.eq_ignore_ascii_case("pl")
    || ext.eq_ignore_ascii_case("pm")
    || ext.eq_ignore_ascii_case("r")
    || ext.eq_ignore_ascii_case("sql")
    || ext.eq_ignore_ascii_case("lua")
    || ext.eq_ignore_ascii_case("yml")
    || ext.eq_ignore_ascii_case("yaml");
  BodyLexSyntax {
    hash_comment,
    dash_comment,
    slash_comment,
    single_quote_string,
    triple_single_quote,
  }
}

/// Whether `ident` is an unambiguous multi-part compound domain identifier (`5..=48` ASCII
/// bytes, `>= 4` ASCII letters, not purely hex/digits, and either an internal `_` with ASCII
/// letters on both sides or an internal `lower -> UPPER` CamelCase transition). Rejects
/// single-word locals (`ret`, `err`, `tmp`, `flags`, `result`), dunders (`__init__`), and
/// numbered slots (`slot_0`, `arg_1`).
#[inline]
fn is_compound_domain_ident(ident: &str) -> bool {
  let len = ident.len();
  if !(5..=48).contains(&len) {
    return false;
  }
  let core = ident.trim_matches('_');
  let cb = core.as_bytes();
  if cb.len() < 4 {
    return false;
  }
  let mut alpha_count = 0usize;
  let mut has_non_hex_alpha = false;
  let mut seen_alpha_before_underscore = false;
  let mut has_underscore_after_alpha = false;
  let mut has_alpha_underscore_alpha = false;
  let mut has_camel = false;
  let mut prev_lower = false;
  for &b in cb {
    if b.is_ascii_alphabetic() {
      alpha_count += 1;
      if !b.is_ascii_hexdigit() {
        has_non_hex_alpha = true;
      }
      if has_underscore_after_alpha {
        has_alpha_underscore_alpha = true;
      }
      seen_alpha_before_underscore = true;
      if prev_lower && b.is_ascii_uppercase() {
        has_camel = true;
      }
      prev_lower = b.is_ascii_lowercase();
    } else if b == b'_' {
      if seen_alpha_before_underscore {
        has_underscore_after_alpha = true;
      }
      prev_lower = false;
    } else {
      prev_lower = false;
    }
  }
  alpha_count >= 4 && has_non_hex_alpha && (has_alpha_underscore_alpha || has_camel)
}

#[inline]
fn hash_body_ident_tok(tok: &str) -> u64 {
  use std::hash::BuildHasher;
  FastBuildHasher.hash_one(tok)
}

/// Reusable per-worker scratch buffers for [`extract_body_ident_tokens`] so scanning callables
/// at mega-corpus scale performs zero per-node heap allocations.
#[derive(Default)]
struct BodyIdentScratch {
  seen: FastSet<u64>,
  out_spans: Vec<(usize, usize)>,
}

impl BodyIdentScratch {
  #[inline]
  fn idents<'a>(&'a self, bytes: &'a [u8]) -> impl Iterator<Item = &'a str> + 'a {
    self
      .out_spans
      .iter()
      .filter_map(|&(s, e)| std::str::from_utf8(&bytes[s..e]).ok())
  }
}

struct BodyIdentContext<'a> {
  path: &'a str,
  self_name: &'a str,
  sig_str: &'a str,
  doc: &'a str,
  callees: &'a [String],
}

/// Harvest up to `max_idents` novel Pass-1 candidate multi-part compound domain identifiers
/// from a callable definition's own body span (`bytes[span.0..span.1]`, bounded to
/// [`MAX_BODY_IDENT_SCAN_BYTES`] after skipping past the signature head). Skips comments,
/// string/char literals, and numeric literals in a single linear ASCII pass, deduplicating
/// exact case-insensitive identifiers and checking novelty ONLY against `self_name`, `sig_str`,
/// `doc`, and `callees` (never marking candidate sub-tokens into `seen` here so a ubiquitous
/// hub like `IS_ERR` or `Py_DEBUG` cannot suppress a rarer domain identifier before corpus
/// hub filtering in [`select_non_hub_body_idents`]).
fn extract_body_ident_tokens(
  bytes: &[u8],
  span: (usize, usize),
  ctx: &BodyIdentContext<'_>,
  max_idents: usize,
  scratch: &mut BodyIdentScratch,
) {
  scratch.out_spans.clear();
  if max_idents == 0 {
    return;
  }
  let full_end = span.1.min(bytes.len());
  let full_start = span.0.min(full_end);
  if full_end <= full_start {
    return;
  }
  let full = &bytes[full_start..full_end];
  // Advance past the signature head (first `{` or `\n`, whichever comes first) so we scan the
  // body rather than re-scanning the signature line; if neither exists, scan the slice as-is.
  let body_off = memchr::memchr2(b'{', b'\n', full).map_or(0, |p| p + 1);
  let scan_start = full_start + body_off;
  let scan_end = full_end.min(scan_start.saturating_add(MAX_BODY_IDENT_SCAN_BYTES));
  if scan_end <= scan_start {
    return;
  }
  let slice = &bytes[scan_start..scan_end];
  let syntax = body_lex_syntax(ctx.path);
  let mut seen_ready = false;

  let mut i = 0usize;
  while i < slice.len() && scratch.out_spans.len() < max_idents {
    let b = slice[i];

    // Skip double-quoted string literals (`"""..."""` and `"..."`).
    if b == b'"' {
      if i + 2 < slice.len() && slice[i + 1] == b'"' && slice[i + 2] == b'"' {
        i += 3;
        while i < slice.len() {
          if slice[i] == b'\\' {
            i = (i + 2).min(slice.len());
            continue;
          }
          if i + 2 < slice.len()
            && slice[i] == b'"'
            && slice[i + 1] == b'"'
            && slice[i + 2] == b'"'
          {
            i += 3;
            break;
          }
          i += 1;
        }
      } else {
        i += 1;
        while i < slice.len() {
          if slice[i] == b'\\' {
            i = (i + 2).min(slice.len());
            continue;
          }
          let c = slice[i];
          i += 1;
          if c == b'"' || c == b'\n' {
            break;
          }
        }
      }
      continue;
    }

    // Skip single-quoted strings (Python/Ruby/JS/Shell/SQL/...) or closed char literals
    // (`'x'`, `'\n'`, `'\''`, `'\x7f'`) without letting Rust lifetimes (`'a`, `'static`)
    // swallow the remainder of the body. Triple-single-quotes (`'''...'''`) are gated to
    // Python/Elixir so SQL escaped quotes (`''''`) never swallow the rest of a statement.
    if b == b'\'' {
      if syntax.single_quote_string {
        if syntax.triple_single_quote
          && i + 2 < slice.len()
          && slice[i + 1] == b'\''
          && slice[i + 2] == b'\''
        {
          i += 3;
          while i < slice.len() {
            if slice[i] == b'\\' {
              i = (i + 2).min(slice.len());
              continue;
            }
            if i + 2 < slice.len()
              && slice[i] == b'\''
              && slice[i + 1] == b'\''
              && slice[i + 2] == b'\''
            {
              i += 3;
              break;
            }
            i += 1;
          }
        } else {
          i += 1;
          while i < slice.len() {
            if slice[i] == b'\\' {
              i = (i + 2).min(slice.len());
              continue;
            }
            let c = slice[i];
            i += 1;
            if c == b'\'' || c == b'\n' {
              break;
            }
          }
        }
        continue;
      }
      if i + 2 < slice.len()
        && slice[i + 1] != b'\\'
        && slice[i + 1] != b'\n'
        && slice[i + 2] == b'\''
      {
        i += 3;
        continue;
      }
      if i + 1 < slice.len() && slice[i + 1] == b'\\' {
        let mut j = (i + 3).min(slice.len());
        let limit = (i + 6).min(slice.len());
        let mut closed = None;
        while j < limit {
          if slice[j] == b'\'' {
            closed = Some(j + 1);
            break;
          }
          if slice[j] == b'\n' {
            break;
          }
          j += 1;
        }
        if let Some(next_i) = closed {
          i = next_i;
          continue;
        }
      }
      i += 1;
      continue;
    }

    // Skip comments matching the source language family.
    if syntax.slash_comment && b == b'/' && i + 1 < slice.len() {
      if slice[i + 1] == b'/' {
        i = memchr::memchr(b'\n', &slice[i + 2..]).map_or(slice.len(), |off| i + 2 + off + 1);
        continue;
      }
      if slice[i + 1] == b'*' {
        i = memchr::memmem::find(&slice[i + 2..], b"*/")
          .map_or(slice.len(), |off| i + 2 + off + 2);
        continue;
      }
    } else if syntax.hash_comment && b == b'#' {
      i = memchr::memchr(b'\n', &slice[i + 1..]).map_or(slice.len(), |off| i + 1 + off + 1);
      continue;
    } else if syntax.dash_comment && b == b'-' && i + 1 < slice.len() && slice[i + 1] == b'-' {
      i = memchr::memchr(b'\n', &slice[i + 2..]).map_or(slice.len(), |off| i + 2 + off + 1);
      continue;
    }

    // Skip numeric literals (`0xdead_beef`, `0b1010_0101`, `1_000u64`) so hex/type suffixes
    // are never split off as fake identifiers.
    if b.is_ascii_digit() {
      i += 1;
      while i < slice.len() && (slice[i].is_ascii_alphanumeric() || slice[i] == b'_') {
        i += 1;
      }
      continue;
    }

    // Extract ASCII identifier span `[A-Za-z_][A-Za-z0-9_]*`.
    if b.is_ascii_alphabetic() || b == b'_' {
      let id_start = i;
      i += 1;
      while i < slice.len() && (slice[i].is_ascii_alphanumeric() || slice[i] == b'_') {
        i += 1;
      }
      let id_end = i;
      let Ok(ident) = std::str::from_utf8(&slice[id_start..id_end]) else {
        continue;
      };
      if !is_compound_domain_ident(ident) {
        continue;
      }
      let abs_start = scan_start + id_start;
      let abs_end = scan_start + id_end;
      if scratch
        .out_spans
        .iter()
        .any(|&(ps, pe)| pe - ps == ident.len() && bytes[ps..pe].eq_ignore_ascii_case(ident.as_bytes()))
      {
        continue;
      }
      if !seen_ready {
        seen_ready = true;
        scratch.seen.clear();
        let mut seed_text = |text: &str| {
          vorpal_ann::learned::for_each_token(text, |tok| {
            if tok.len() >= 3 && !vorpal_ann::is_prose_stopword(tok) {
              scratch.seen.insert(hash_body_ident_tok(tok));
            }
          });
        };
        seed_text(ctx.self_name);
        seed_text(ctx.sig_str);
        seed_text(ctx.doc);
        for callee in ctx.callees {
          seed_text(callee);
        }
      }
      let mut has_novel = false;
      vorpal_ann::learned::for_each_token(ident, |tok| {
        if !has_novel
          && tok.len() >= 3
          && !vorpal_ann::is_prose_stopword(tok)
          && !scratch.seen.contains(&hash_body_ident_tok(tok))
        {
          has_novel = true;
        }
      });
      if !has_novel {
        continue;
      }
      scratch.out_spans.push((abs_start, abs_end));
      continue;
    }

    i += 1;
  }
}

/// Corpus-scale hub ceiling for compound body identifiers (exact symmetric mirror of
/// [`callee_hub_cutoff`]): identifiers appearing in more than `sqrt(scanned_callables)`
/// callables (floored at 16) are ubiquitous boilerplate hubs (`is_empty`, `with_capacity`,
/// `IS_ERR`, `PTR_ERR`, `Py_DEBUG`, `SIZEOF_SIZE_T`).
#[inline]
fn body_ident_hub_cutoff(scanned_callables: usize) -> usize {
  ((scanned_callables.max(1) as f64).sqrt().ceil() as usize).max(16)
}

/// Deterministic zero-allocation 64-bit ASCII-case-folded hash for corpus DF lookup of
/// compound body identifiers.
#[inline]
fn hash_ascii_lower(s: &str) -> u64 {
  use std::hash::Hasher;
  let mut stack = [0u8; 64];
  let mut h = FastHasher(0);
  for chunk in s.as_bytes().chunks(stack.len()) {
    for (dst, &b) in stack[..chunk.len()].iter_mut().zip(chunk) {
      *dst = b.to_ascii_lowercase();
    }
    h.write(&stack[..chunk.len()]);
  }
  h.write_u8(0xff);
  h.finish()
}

struct BodyIdentCorpusStats {
  df: FastMap<u64, u32>,
  hub_cutoff: usize,
}

#[derive(Default)]
struct BodyIdentSelectScratch {
  seen: FastSet<u64>,
  ranked: Vec<(u32, usize, usize, usize)>,
}

/// Filter space-separated Pass-1 candidate body identifiers by corpus DF (`df <= hub_cutoff`),
/// sort stably rarest-first (`(df asc, orig_idx asc)`), and greedily emit up to `max_keep`
/// identifiers maximizing distinct novel sub-tokens (`len >= 3 && !is_prose_stopword`) beyond
/// `existing_texts` and earlier selected body identifiers.
fn select_non_hub_body_idents<'a>(
  candidates: &'a str,
  corpus: &BodyIdentCorpusStats,
  max_keep: usize,
  existing_texts: &[&str],
  scratch: &mut BodyIdentSelectScratch,
  mut emit: impl FnMut(&'a str),
) {
  if candidates.is_empty() || max_keep == 0 {
    return;
  }
  scratch.ranked.clear();
  let mut offset = 0usize;
  for (orig_idx, ident) in candidates.split(' ').enumerate() {
    let start = offset;
    let end = start + ident.len();
    offset = end + 1;
    if ident.is_empty() {
      continue;
    }
    let df = corpus
      .df
      .get(&hash_ascii_lower(ident))
      .copied()
      .unwrap_or(1);
    if (df as usize) <= corpus.hub_cutoff {
      scratch.ranked.push((df, orig_idx, start, end));
    }
  }
  if scratch.ranked.is_empty() {
    return;
  }
  // Rarest domain identifiers first; ties strictly preserve original source order.
  scratch
    .ranked
    .sort_unstable_by_key(|&(df, orig_idx, _, _)| (df, orig_idx));

  if scratch.ranked.len() == 1 || max_keep == 1 {
    let (_, _, s, e) = scratch.ranked[0];
    emit(&candidates[s..e]);
    return;
  }

  scratch.seen.clear();
  for &text in existing_texts {
    if text.is_empty() {
      continue;
    }
    vorpal_ann::learned::for_each_token(text, |tok| {
      if tok.len() >= 3 && !vorpal_ann::is_prose_stopword(tok) {
        scratch.seen.insert(hash_body_ident_tok(tok));
      }
    });
  }

  let mut kept = 0usize;
  for idx in 0..scratch.ranked.len() {
    if kept >= max_keep {
      break;
    }
    let (_, _, s, e) = scratch.ranked[idx];
    let ident = &candidates[s..e];
    // Candidate #0 is always novel (already verified against `self_name`/`sig`/`doc`/`callees`
    // in Pass 1); subsequent candidates must contribute at least one sub-token not yet covered
    // by `existing_texts` or earlier selected body identifiers.
    if kept > 0 {
      let mut has_novel = false;
      vorpal_ann::learned::for_each_token(ident, |tok| {
        if !has_novel
          && tok.len() >= 3
          && !vorpal_ann::is_prose_stopword(tok)
          && !scratch.seen.contains(&hash_body_ident_tok(tok))
        {
          has_novel = true;
        }
      });
      if !has_novel {
        continue;
      }
    }
    emit(ident);
    kept += 1;
    if kept < max_keep {
      vorpal_ann::learned::for_each_token(ident, |tok| {
        if tok.len() >= 3 && !vorpal_ann::is_prose_stopword(tok) {
          scratch.seen.insert(hash_body_ident_tok(tok));
        }
      });
    }
  }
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
  embed_root: &str,
) -> Vec<String> {
  let is_code_mod =
    kind == SymbolKind::Module && kg.node(id).is_some_and(|v| crate::is_code_module(&v));
  let target_edge = if matches!(
    kind,
    SymbolKind::Struct
      | SymbolKind::Class
      | SymbolKind::Interface
      | SymbolKind::Enum
      | SymbolKind::Union
  ) || is_code_mod
  {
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
            && !crate::is_demoted_code_path(crate::rel_path(view.path, embed_root))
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
  // When only 1–2 callers exist and all have `out_degree > 32` (e.g. `out_of_memory ->
  // select_bad_process`), allow `min_weight = 1` so sole callers still attach cleanly.
  let min_weight = if sampled_total >= 4 {
    3u32
  } else if specific_callers > 0 {
    2u32
  } else if (1..=2).contains(&sampled_total) {
    1u32
  } else if sampled_total == 3 {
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
  embed_root: &str,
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
      || crate::is_demoted_code_path(crate::rel_path(view.path, embed_root))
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
    let basename = rel_path.rsplit(['/', '\\']).next().unwrap_or(rel_path);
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
    .filter(|run| !crate::is_demoted_code_path(crate::rel_path(&run.path, &root)))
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

    #[inline]
    fn body_has_comment_delimiter(slice: &[u8], path: &str) -> bool {
      let ext = path.rsplit('.').next().unwrap_or("");
      if ext.eq_ignore_ascii_case("py")
        || ext.eq_ignore_ascii_case("pyi")
        || ext.eq_ignore_ascii_case("rb")
        || ext.eq_ignore_ascii_case("sh")
        || ext.eq_ignore_ascii_case("bash")
        || ext.eq_ignore_ascii_case("zsh")
        || ext.eq_ignore_ascii_case("pl")
        || ext.eq_ignore_ascii_case("pm")
        || ext.eq_ignore_ascii_case("r")
        || ext.eq_ignore_ascii_case("jl")
        || ext.eq_ignore_ascii_case("nix")
        || ext.eq_ignore_ascii_case("ex")
        || ext.eq_ignore_ascii_case("exs")
      {
        memchr::memchr(b'#', slice).is_some()
      } else if ext.eq_ignore_ascii_case("lua")
        || ext.eq_ignore_ascii_case("hs")
        || ext.eq_ignore_ascii_case("sql")
      {
        memchr::memmem::find(slice, b"--").is_some()
      } else {
        memchr::memmem::find(slice, b"//").is_some() || memchr::memmem::find(slice, b"/*").is_some()
      }
    }

    #[inline]
    fn push_first_n_words(dst: &mut String, src: &str, max_words: usize) {
      for w in src.split_whitespace().take(max_words) {
        if !dst.is_empty() {
          dst.push(' ');
        }
        dst.push_str(w);
      }
    }

    struct Pass1Row {
      id: u32,
      doc: String,
      file_ctx_mode: u8,
      rich_doc: bool,
      behav_tail: String,
      body_cands: String,
      str_tail: String,
    }

    #[inline]
    fn push_space_part(dst: &mut String, part: &str) {
      if !dst.is_empty() {
        dst.push(' ');
      }
      dst.push_str(part);
    }

    // Parallel per-file extraction (each file read once, verified against the pack,
    // deterministic per-node output regardless of scheduling).
    // Returns `(short_file_doc, scanned_callables, rows)` (`file_ctx_mode`: `0` = none,
    // `1` = front 18w for `own_words < 5`, `2` = tail 12w for `own_words >= 5`), avoiding
    // per-node `String` clones of file headers at mega-corpus scale.
    let per_run: Vec<(String, usize, Vec<Pass1Row>)> = runs
      .par_iter()
      .map_init(
        || (Vec::<u8>::with_capacity(16 * 1024), BodyIdentScratch::default()),
        |(buf, ident_scratch), run| {
          let mut rows = Vec::new();
          let mut run_scanned_callables = 0usize;
          if crate::is_non_code_doc_path(&run.path) {
            return (String::new(), 0, rows);
          }
          let rel_path = crate::rel_path(&run.path, embed_root.as_str());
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
          let path_is_test = is_test_path(rel_path);
          let is_ruby_file = run.path.ends_with(".rb");
          let ruby_method_docs = if is_ruby_file {
            bytes
              .map(extract_ruby_detached_method_docs)
              .unwrap_or_default()
          } else {
            HashMap::new()
          };
          // Extract file/module-level header summary ONCE per file — inherited into
          // `sketch` (never `doc_sentence`) by non-test primary definitions in this file.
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
              let mut behav_tail = String::new();
              for callee in callees.iter().take(4) {
                push_space_part(&mut behav_tail, callee);
              }
              rows.push(Pass1Row {
                id: id as u32,
                doc,
                file_ctx_mode: 0,
                rich_doc: false,
                behav_tail,
                body_cands: String::new(),
                str_tail: String::new(),
              });
              continue;
            }

            let is_python_file = run.path.ends_with(".py") || run.path.ends_with(".pyi");
            let mut own_doc = if let Some(b) = bytes {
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
            if own_doc.is_empty()
              && is_ruby_file
              && matches!(kind, SymbolKind::Method | SymbolKind::Function)
              && let Some(detached) = ruby_method_docs.get(self_name)
            {
              own_doc = detached.clone();
            }

            let node_view = kg.node(node);
            let is_code_mod =
              kind == SymbolKind::Module && node_view.as_ref().is_some_and(crate::is_code_module);

            // Attach or merge authoritative external docs (`.rst`, sibling `.h` prototype
            // docs, `PyDoc_STRVAR`) onto non-test primary definitions — module-scoped lookup
            // prevents cross-module collisions (`json.loads` vs `pickle.loads`), and
            // `merge_external_doc` combines public API specs with unrelated internal caveats.
            let doc = if !path_is_test
              && (matches!(
                kind,
                SymbolKind::Function
                  | SymbolKind::Method
                  | SymbolKind::Class
                  | SymbolKind::Struct
                  | SymbolKind::Interface
              ) || is_code_mod)
              && let Some(ext) = ext_docs.lookup(rel_path, self_name)
            {
              merge_external_doc(&own_doc, ext)
            } else {
              own_doc
            };

            let own_words = doc.split_whitespace().count();
            let rich_doc = own_words >= 8;
            let mut callees = non_hub_callees(kg, &ref_in_deg, node, hub_cutoff);
            let mut callers = caller_anchor_tokens(
              kg,
              &ref_in_deg,
              node,
              kind,
              self_name,
              hub_cutoff,
              embed_root.as_str(),
            );
            if rich_doc {
              // Preserve crisp Field-2 BM25F length normalization on well-documented APIs
              // (`d_lookup`, `skb_clone`, `PyObject_Str`, `folio_mark_dirty`) while still
              // giving undocumented/terse APIs full behavioral enrichment!
              callees.truncate(4);
              callers.truncate(3);
            }
            let members = if !rich_doc
              && (matches!(
                kind,
                SymbolKind::Struct
                  | SymbolKind::Class
                  | SymbolKind::Interface
                  | SymbolKind::Enum
                  | SymbolKind::Union
              ) || is_code_mod)
            {
              container_members(kg, node, self_name)
            } else {
              Vec::new()
            };
            let sig_str = node_view.as_ref().map_or("", |v| v.signature);
            let type_refs = if !rich_doc
              && matches!(
                kind,
                SymbolKind::Function
                  | SymbolKind::Method
                  | SymbolKind::Constructor
                  | SymbolKind::Struct
                  | SymbolKind::Class
              ) {
              non_hub_type_refs(
                kg,
                &ref_in_deg,
                node,
                self_name,
                sig_str,
                hub_cutoff,
                embed_root.as_str(),
              )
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
                | SymbolKind::Union
            ) || is_code_mod;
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
            // on referenced (`in_degree >= 1`) terse/undocumented (`own_words < 5`) non-demoted
            // primary definitions, prechecked via `memchr`/`memmem` to avoid `HashSet` allocations
            // when the bounded body slice has no comment delimiters.
            let body_comments = if is_primary_def
              && !path_is_demoted
              && own_words < 5
              && bounded_in_degree(&ref_in_deg, node) >= 1
              && let Some(b) = bytes
              && end > start
              && {
                let b_end = end.min(b.len());
                let b_start = start.min(b_end);
                let scan = &b[b_start..b_end.min(b_start + MAX_BODY_COMMENT_SCAN_BYTES)];
                body_has_comment_delimiter(scan, &run.path)
              }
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

            // Harvest up to `MAX_BODY_IDENT_CANDIDATES` (12) novel Pass-1 compound domain
            // identifiers from non-demoted callable bodies (`bytes[start..end]`, zero extra
            // disk I/O). Corpus-wide `sqrt(scanned_callables)` hub filtering and rarest-first
            // selection (capped at 2 for `rich_doc`, 4 for `!rich_doc`) run right after Pass 1
            // so ubiquitous boilerplate hubs (`is_empty`, `IS_ERR`, `Py_DEBUG`) never crowd out
            // domain identifiers.
            ident_scratch.out_spans.clear();
            let mut body_cands = String::new();
            if !path_is_demoted
              && matches!(
                kind,
                SymbolKind::Function | SymbolKind::Method | SymbolKind::Constructor
              )
              && let Some(b) = bytes
              && end > start
            {
              run_scanned_callables += 1;
              let ctx = BodyIdentContext {
                path: &run.path,
                self_name,
                sig_str,
                doc: &doc,
                callees: &callees,
              };
              extract_body_ident_tokens(
                b,
                (start, end),
                &ctx,
                MAX_BODY_IDENT_CANDIDATES,
                ident_scratch,
              );
              if !ident_scratch.out_spans.is_empty() {
                let total_bytes: usize = ident_scratch
                  .out_spans
                  .iter()
                  .map(|&(s, e)| e - s)
                  .sum::<usize>()
                  + ident_scratch.out_spans.len().saturating_sub(1);
                body_cands.reserve_exact(total_bytes);
                for ident in ident_scratch.idents(b) {
                  push_space_part(&mut body_cands, ident);
                }
              }
            }

            // Inherit concise file/module header onto non-test primary definitions:
            // - Mode `1` (`own_words < 5`): full `short_file_doc` (up to 18 words) right after
            //   `doc`, BEFORE `behav_tail`.
            // - Mode `2` (`own_words >= 5` & `< 40%` token overlap): 12-word `tail_file_doc` at
            //   the TAIL of `sketch`, AFTER `behav_tail`, preventing sibling dilution.
            let mut file_ctx_mode = 0u8;
            if !path_is_test && is_primary_def && !short_file_doc.is_empty() {
              if own_words < 5 {
                file_ctx_mode = 1;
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
                    file_ctx_mode = 2;
                  }
                }
              }
            }

            let mut behav_tail = String::new();
            for part in callees
              .iter()
              .chain(callers.iter())
              .chain(members.iter())
              .chain(type_refs.iter())
              .chain(body_comments.iter())
            {
              push_space_part(&mut behav_tail, part);
            }
            let mut str_tail = String::new();
            if !str_tokens.is_empty() {
              for part in &str_tokens {
                push_space_part(&mut str_tail, part);
              }
            }

            if doc.is_empty()
              && file_ctx_mode == 0
              && behav_tail.is_empty()
              && body_cands.is_empty()
              && str_tail.is_empty()
            {
              continue;
            }
            rows.push(Pass1Row {
              id: id as u32,
              doc,
              file_ctx_mode,
              rich_doc,
              behav_tail,
              body_cands,
              str_tail,
            });
          }
          (short_file_doc, run_scanned_callables, rows)
        },
      )
      .collect();

    // Pass 1.5 — Corpus-derived `sqrt(scanned_callables)` hub filter + rarest-first selection
    // for compound body identifiers (exact symmetric mirror of `non_hub_callees`), spliced into
    // `behav_tail` strictly after `body_comments` and before `str_tokens`.
    let scanned_callables: usize = per_run.iter().map(|(_, n, _)| *n).sum();
    let mut ident_df: FastMap<u64, u32> = FastMap::default();
    for (_, _, group) in &per_run {
      for row in group {
        if row.body_cands.is_empty() {
          continue;
        }
        for ident in row.body_cands.split(' ') {
          if !ident.is_empty() {
            let entry = ident_df.entry(hash_ascii_lower(ident)).or_insert(0);
            *entry = entry.saturating_add(1);
          }
        }
      }
    }
    let body_ident_corpus = BodyIdentCorpusStats {
      df: ident_df,
      hub_cutoff: body_ident_hub_cutoff(scanned_callables),
    };

    // Assemble dense per-node own-doc & behavioral-tail tables plus compact per-run file docs
    // (`(run_idx, is_tail)` per node — zero per-node `String` clones). `docs` stays immutable
    // across Pass 2.
    let mut docs: Vec<String> = vec![String::new(); node_count];
    let mut behav_tails: Vec<String> = vec![String::new(); node_count];
    let mut run_short_file_docs: Vec<String> = Vec::with_capacity(per_run.len());
    let mut file_refs: FastMap<usize, (u32, bool)> = FastMap::default();
    let mut select_scratch = BodyIdentSelectScratch::default();
    for (run_idx, (short_file_doc, _, group)) in per_run.into_iter().enumerate() {
      let ridx = run_idx as u32;
      run_short_file_docs.push(short_file_doc);
      for mut row in group {
        let idx = row.id as usize;
        if idx < node_count {
          if !row.body_cands.is_empty() {
            let node_view = kg.node(NodeId::new(row.id as u64));
            let self_name = node_view.as_ref().map_or("", |v| v.name);
            let sig_str = node_view.as_ref().map_or("", |v| v.signature);
            let max_keep = if row.rich_doc { 2 } else { 4 };
            let existing = [self_name, sig_str, row.doc.as_str()];
            let mut picked = [""; 4];
            let mut n_picked = 0usize;
            select_non_hub_body_idents(
              &row.body_cands,
              &body_ident_corpus,
              max_keep,
              &existing,
              &mut select_scratch,
              |ident| {
                if n_picked < picked.len() {
                  picked[n_picked] = ident;
                  n_picked += 1;
                }
              },
            );
            for ident in &picked[..n_picked] {
              push_space_part(&mut row.behav_tail, ident);
            }
          }
          if !row.str_tail.is_empty() {
            push_space_part(&mut row.behav_tail, &row.str_tail);
          }
          docs[idx] = row.doc;
          behav_tails[idx] = row.behav_tail;
          if row.file_ctx_mode != 0 {
            file_refs.insert(idx, (ridx, row.file_ctx_mode == 2));
          }
        }
      }
    }
    drop(body_ident_corpus);

    // Pass 2a — Thin-wrapper callee doc inheritance (1-hop, reading strictly from immutable
    // `docs` so order is 100% deterministic with zero multi-hop drift):
    // When a compact non-test callable (`span <= 1024 B`, `out_degree <= 4`) has `< 4` words
    // of own doc (`robust_prune`, `schedule_work`, `request_irq`, `submit_bio`,
    // `PyDict_SetItemString`, `kern_path`), inherit up to 18 words of its primary non-hub
    // callee's own doc into `sketch` (never `doc_sentence`), preferring same-file callees.
    let inherited_wrapper_docs: Vec<(usize, String)> = (0..node_count)
      .into_par_iter()
      .filter_map(|i| {
        if docs[i].split_whitespace().count() >= 4 {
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
          || is_test_path(crate::rel_path(view.path, embed_root.as_str()))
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
          let Some(callee_doc) = docs.get(tid) else {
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
    let mut wrapper_docs: FastMap<usize, String> =
      FastMap::with_capacity_and_hasher(inherited_wrapper_docs.len(), FastBuildHasher);
    for (i, snippet) in inherited_wrapper_docs {
      wrapper_docs.insert(i, snippet);
    }

    let mut doc_offsets = Vec::with_capacity(node_count + 1);
    let mut sketch_offsets = Vec::with_capacity(node_count + 1);
    let mut doc_blob = Vec::new();
    let mut sketch_blob = Vec::new();
    let mut sketch_buf = String::with_capacity(256);
    doc_offsets.push(0u32);
    sketch_offsets.push(0u32);
    for i in 0..node_count {
      let doc = &docs[i];
      sketch_buf.clear();
      if !doc.is_empty() {
        sketch_buf.push_str(doc);
      }
      if let Some(wrapper) = wrapper_docs.get(&i) {
        if !sketch_buf.is_empty() {
          sketch_buf.push(' ');
        }
        sketch_buf.push_str(wrapper);
      }
      // Front context (right after `doc`, BEFORE `behav_tail`):
      // for terse/undocumented defs (`own_words < 5`), full 18-word `short_file_doc`.
      let file_entry = file_refs.get(&i).copied();
      if let Some((ridx, false)) = file_entry {
        let fdoc = &run_short_file_docs[ridx as usize];
        if !fdoc.is_empty() {
          if !sketch_buf.is_empty() {
            sketch_buf.push(' ');
          }
          sketch_buf.push_str(fdoc);
        }
      }
      let tail = &behav_tails[i];
      if !tail.is_empty() {
        if !sketch_buf.is_empty() {
          sketch_buf.push(' ');
        }
        sketch_buf.push_str(tail);
      }
      // Tail context (AFTER `behav_tail`, preventing sibling dilution on `own_words >= 5`):
      // 12-word `tail_file_doc`.
      if let Some((ridx, true)) = file_entry {
        let fdoc = &run_short_file_docs[ridx as usize];
        if !fdoc.is_empty() {
          push_first_n_words(&mut sketch_buf, fdoc, 12);
        }
      }
      // Guard against u32 overflow on absurdly large corpora (>4 GB of sketches).
      if doc_blob.len().saturating_add(doc.len()) <= u32::MAX as usize {
        doc_blob.extend_from_slice(doc.as_bytes());
      }
      if sketch_blob.len().saturating_add(sketch_buf.len()) <= u32::MAX as usize {
        sketch_blob.extend_from_slice(sketch_buf.as_bytes());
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
        || last.ends_with("_test.rb")
        || last.ends_with("_spec.rb")
        || last.ends_with("_test.exs")
        || last.ends_with("_test.swift")
        || last.ends_with("tests.swift")
        || last.ends_with("test.kt")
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
      "app/Foo_Test.RB",
      "app/Foo_Spec.RB",
      "lib/Foo_Test.EXS",
      "Sources/FooTests.SWIFT",
      "Sources/foo_test.swift",
      "src/FooTest.KT",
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

  #[test]
  fn doc_cleaning_handles_long_line_comments_returns_pragmas_acronyms_and_test_paths() {
    // 1. 120-line `#` (Ruby) and `///` (Rust) doc blocks preserve opening summary sentences
    //    past the old 64-line cliff and skip fenced code blocks + heading markers.
    let mut rb_src = String::from(
      "# = Active Model Dirty\n\
       # Tracks unsaved attribute mutations before persistence.\n\
       # :nodoc:\n\
       # -----\n\
       # ```ruby\n\
       # secret_fenced_example_token = 1\n\
       # ```\n",
    );
    for i in 0..115usize {
      rb_src.push_str(&format!("# Additional detail line {i}.\n"));
    }
    let rb_def_start = rb_src.len();
    rb_src.push_str("def track_dirty\nend\n");
    let rb_lines = leading_comment_lines(rb_src.as_bytes(), rb_def_start, "app/dirty.rb");
    let rb_doc = clean_doc_sentence_lines(&rb_lines);
    assert!(
      rb_doc.contains("Active Model Dirty")
        && rb_doc.contains("Tracks unsaved attribute mutations before persistence"),
      "120-line Ruby doc block must preserve opening summary & stripped heading: {rb_doc:?}"
    );
    assert!(
      !rb_doc.contains("secret_fenced_example_token") && !rb_doc.contains(":nodoc:"),
      "fenced code blocks and RDoc directives must be skipped: {rb_doc:?}"
    );

    let mut rs_src = String::from(
      "/// Schedules background compaction across dirty buckets.\n\
       /// ```rust\n\
       /// rust_fenced_example_ident();\n\
       /// ```\n",
    );
    for i in 0..118usize {
      rs_src.push_str(&format!("/// Extended explanation line {i}.\n"));
    }
    let rs_def_start = rs_src.len();
    rs_src.push_str("pub fn compact_buckets() {}\n");
    let rs_lines = leading_comment_lines(rs_src.as_bytes(), rs_def_start, "src/store.rs");
    let rs_doc = clean_doc_sentence_lines(&rs_lines);
    assert!(
      rs_doc.contains("Schedules background compaction across dirty buckets"),
      "120-line Rust doc block must preserve opening summary: {rs_doc:?}"
    );
    assert!(
      !rs_doc.contains("rust_fenced_example_ident"),
      "Rustdoc fenced example must be skipped: {rs_doc:?}"
    );

    // 2. Context-aware `Returns ` handling:
    //    - Opening `Returns ...` prose sentence (e.g. Ruby `presence`) is preserved.
    //    - Linux Kerneldoc `schedule_work` shape (`title` + `@param:` + `Returns %false...` + body)
    //      skips the intermediate `Returns %false...` paragraph while keeping BOTH the title and
    //      the main body paragraph.
    //    - Trailing `Returns:` section after prose still stops collection.
    let returns_lines = vec![
      "Returns the receiver if it's present otherwise returns nil.".to_string(),
      "Useful for chaining fallback expressions cleanly.".to_string(),
      "Returns:".to_string(),
      "footer_trailing_marker_value".to_string(),
    ];
    let returns_doc = clean_doc_sentence_lines(&returns_lines);
    assert!(
      returns_doc.contains("Returns the receiver if it's present otherwise returns nil."),
      "opening `Returns ...` summary sentence must be preserved: {returns_doc:?}"
    );
    assert!(
      !returns_doc.contains("footer_trailing_marker_value"),
      "trailing `Returns:` section after prose must stop collection: {returns_doc:?}"
    );

    let kdoc_schedule_work = vec![
      "schedule_work - put work task in per-CPU workqueue".to_string(),
      "@work: job to be done".to_string(),
      String::new(),
      "Returns %false if @work was already queued.".to_string(),
      String::new(),
      "This puts a job in the system per-CPU workqueue.".to_string(),
    ];
    let kdoc_doc = clean_doc_sentence_lines(&kdoc_schedule_work);
    assert!(
      kdoc_doc.contains("put work task in per-CPU workqueue")
        && kdoc_doc.contains("This puts a job in the system per-CPU workqueue."),
      "Kerneldoc title and post-Returns body paragraph must both be retained: {kdoc_doc:?}"
    );
    assert!(
      !kdoc_doc.contains("Returns %false"),
      "intermediate Kerneldoc `Returns %false...` footer must be skipped: {kdoc_doc:?}"
    );

    // 3. `file_header_doc` ignores `# frozen_string_literal: true` (both alone and before real docs).
    let pragma_only = b"# frozen_string_literal: true\n\nclass EmptyHeader\nend\n";
    assert!(
      file_header_doc(pragma_only, "lib/empty.rb").is_empty(),
      "pragma-only file header must return empty"
    );
    let pragma_then_doc = b"# frozen_string_literal: true\n\n# Coordinates distributed lock leases.\nclass LockManager\nend\n";
    let hdr_doc = file_header_doc(pragma_then_doc, "lib/lock.rb");
    assert!(
      hdr_doc.contains("Coordinates distributed lock leases")
        && !hdr_doc.contains("frozen_string_literal"),
      "real header comment after pragma + blank line must be preserved without pragma: {hdr_doc:?}"
    );

    // 4. `extract_body_comment_tokens` keeps `len >= 4` domain words while filtering short
    //    3-letter fragments and linter pragmas (`rubocop:disable ...`).
    let c_body = b"void helper(void) {\n  /* Protect reader under lock, release killer; bit int map tmp err */\n}\n";
    let body_toks = extract_body_comment_tokens(c_body, (0, c_body.len()), "mm/vm.c", &HashSet::new());
    for expected in ["protect", "reader", "lock", "release", "killer"] {
      assert!(
        body_toks.iter().any(|t| t == expected),
        "domain word `{expected}` (len >= 4) must be retained, got {body_toks:?}"
      );
    }
    for short_or_noise in ["bit", "int", "map", "tmp", "err"] {
      assert!(
        !body_toks.iter().any(|t| t == short_or_noise),
        "3-letter fragment `{short_or_noise}` must stay filtered under len >= 4, got {body_toks:?}"
      );
    }

    // 5. CommonMark fence edge cases (reST `~~~~~~` underline, inline ```` ```foo``` ````,
    //    `~~~` inside ```` ``` ````, orphan closing ```` ``` ```` before a ```` ```ruby ... ``` ```` block).
    let rest_underline = clean_doc_sentence_lines(&[
      "Module Title".to_string(),
      "~~~~~~".to_string(),
      "Prose after reST tilde underline survives intact.".to_string(),
    ]);
    assert!(
      rest_underline.contains("Prose after reST tilde underline survives intact."),
      "reST tilde underline must not swallow prose: {rest_underline:?}"
    );
    let inline_ticks = clean_doc_sentence_lines(&["```foo``` explains behavior.".to_string()]);
    assert!(
      inline_ticks.contains("explains behavior"),
      "inline triple-backtick span must not open a fence: {inline_ticks:?}"
    );
    let mismatched_fence = clean_doc_sentence_lines(&[
      "Valid summary before fence.".to_string(),
      "```".to_string(),
      "~~~".to_string(),
      "hidden_code_after_tilde()".to_string(),
      "```".to_string(),
      "Trailing prose after close.".to_string(),
    ]);
    assert!(
      mismatched_fence.contains("Valid summary before fence.")
        && mismatched_fence.contains("Trailing prose after close.")
        && !mismatched_fence.contains("hidden_code_after_tilde"),
      "`~~~` inside backtick fence must not close it prematurely: {mismatched_fence:?}"
    );
    let orphan_close = clean_doc_sentence_lines(&[
      "```".to_string(),
      "Summary between orphan close and real fenced block.".to_string(),
      "```ruby".to_string(),
      "fenced_ruby_example_call()".to_string(),
      "```".to_string(),
    ]);
    assert!(
      orphan_close.contains("Summary between orphan close and real fenced block.")
        && !orphan_close.contains("fenced_ruby_example_call"),
      "orphan closing fence before ```ruby...``` must not swallow prose: {orphan_close:?}"
    );

    // 6. Tightened pragma/directive rules preserve domain prose starting with `Encoding:`,
    //    `Typed:`, and Sphinx `:doc:`guide`` roles, while still filtering real pragmas.
    assert!(is_doc_pragma_or_directive("typed: strict"));
    assert!(is_doc_pragma_or_directive("coding: utf-8"));
    assert!(is_doc_pragma_or_directive("encoding: latin-1 -*-"));
    assert!(is_doc_pragma_or_directive(":nodoc:"));
    assert!(is_doc_pragma_or_directive(":nodoc: all"));
    for prose in [
      "Encoding: UTF-8 length-prefixed frames.",
      "Typed: enforces schema contracts.",
      ":doc:`guide` explains usage.",
    ] {
      assert!(
        !is_doc_pragma_or_directive(prose),
        "legitimate prose must not match is_doc_pragma_or_directive: {prose:?}"
      );
      let out = clean_doc_sentence_lines(&[prose.to_string()]);
      assert!(!out.is_empty(), "prose must survive clean_doc_sentence_lines: {prose:?}");
    }

    // 7. `file_header_doc` strips fenced code blocks in both Python docstrings and line headers.
    let py_header = b"\"\"\"Manages worker pools.\n\n```python\nhidden_py_header_code()\n```\n\"\"\"\n";
    let py_hdr_doc = file_header_doc(py_header, "pkg/pool.py");
    assert!(
      py_hdr_doc.contains("Manages worker pools") && !py_hdr_doc.contains("hidden_py_header_code"),
      "Python file_header_doc must skip fenced code blocks: {py_hdr_doc:?}"
    );
    let rs_header = b"//! # Pool Engine\n//! Schedules jobs.\n//! ```rust\n//! hidden_rs_header_code();\n//! ```\n";
    let rs_hdr_doc = file_header_doc(rs_header, "src/pool.rs");
    assert!(
      rs_hdr_doc.contains("Pool Engine")
        && rs_hdr_doc.contains("Schedules jobs")
        && !rs_hdr_doc.contains("hidden_rs_header_code"),
      "line-comment file_header_doc must skip fenced code blocks and headings: {rs_hdr_doc:?}"
    );
    let multiline_gpl = b"/*\n * This file is subject to the terms and conditions of the GNU General\n * Public License. See the file COPYING.\n */\n";
    assert!(
      file_header_doc(multiline_gpl, "drivers/foo.c").is_empty(),
      "multi-line GPL boilerplate header must return empty"
    );
    let multiline_py_gpl = b"\"\"\"This file is subject to the terms and conditions of the GNU General\nPublic License. See the file COPYING.\n\"\"\"\n";
    assert!(
      file_header_doc(multiline_py_gpl, "pkg/foo.py").is_empty(),
      "multi-line Python docstring GPL boilerplate must return empty"
    );

    // 8. Expanded `is_test_path` language coverage.
    for path in [
      "app/models/foo_test.rb",
      "app/models/foo_spec.rb",
      "lib/foo_test.exs",
      "Sources/FooTests.swift",
      "Sources/foo_test.swift",
      "src/FooTest.kt",
    ] {
      assert!(is_test_path(path), "expected `{path}` to be classified as a test path");
    }
    assert!(!is_test_path("app/models/dirty.rb"));
  }

  #[test]
  fn arm_h3a_file_header_detached_ruby_and_indented_rdoc_cleaning() {
    // 1. `file_header_doc`: stops at the first non-comment code line (`#include`/`require`)
    //    while skipping license/copyright/credit boilerplate at the top of the file.
    let c_oom = br#"// SPDX-License-Identifier: GPL-2.0-only
/*
 * linux/mm/oom_kill.c
 *
 * Copyright (C) 1998,2000 Rik van Riel
 * Thanks go out to Claus Fischer for some serious inspiration and
 * for goading me into coding this file...
 *
 * The routines in this file are used to kill a process when
 * we're seriously out of memory.
 */
#include <linux/oom.h>
"#;
    let oom_doc = file_header_doc(c_oom, "mm/oom_kill.c");
    assert!(
      oom_doc.contains("routines in this file are used to kill a process")
        && !oom_doc.contains("Thanks go out")
        && !oom_doc.contains("goading"),
      "credit lines must be skipped in mm/oom_kill.c header: {oom_doc:?}"
    );

    let c_post_include_blank = b"#include <linux/mm.h>\n#include <linux/oom.h>\n\n/* Slab reclamation helpers for memory pressure. */\n\nstatic void reclaim_slab(void) {}\n";
    assert!(
      file_header_doc(c_post_include_blank, "mm/slab.c").is_empty(),
      "file_header_doc must stop at the first non-comment code line (#include)"
    );

    let c_post_include_steal = b"#include <linux/mm.h>\n\n/* Allocate one single cache slot. */\nstatic void *alloc_slot(void) {}\n";
    assert!(
      file_header_doc(c_post_include_steal, "mm/slab.c").is_empty(),
      "post-#include comment immediately above first definition must NOT be stolen"
    );

    let c_post_include_more_includes = b"#include <linux/mm.h>\n/* Virtual memory region primitives. */\n#include \"internal.h\"\nvoid vma_init(void) {}\n";
    assert!(
      file_header_doc(c_post_include_more_includes, "mm/vma.c").is_empty(),
      "file_header_doc must stop at the first #include without scanning past preamble"
    );

    let rb_post_require_blank = b"# frozen_string_literal: true\nrequire \"active_support/concern\"\n\n# Coordinates durable queue leases across workers.\n\nmodule ActiveJob\nend\n";
    assert!(
      file_header_doc(rb_post_require_blank, "lib/queue.rb").is_empty(),
      "file_header_doc must stop at the first non-comment code line (require)"
    );

    let rb_post_require_steal = b"# frozen_string_literal: true\nrequire \"active_support/concern\"\n\n# Validates individual key options.\ndef validate_keys\nend\n";
    assert!(
      file_header_doc(rb_post_require_steal, "lib/keys.rb").is_empty(),
      "post-require comment immediately above a def must NOT be stolen"
    );

    // 2. Detached Ruby `# :method: <name>` / `# :singleton-method: <name>` RDoc.
    let rb_detached = br#"
# :method: try
#
# :call-seq:
#   try(*a, &b)
#   try(&b)
#
# Invokes the public method whose name goes as first argument safely.
#
#   @person.try(:name)

# :singleton-method: fetch_global
# Looks up the global registry slot for the active tenant.
def try(*args)
end
"#;
    let map = extract_ruby_detached_method_docs(rb_detached);
    let try_doc = map.get("try").expect("`try` detached RDoc must be extracted");
    assert!(
      try_doc.contains("Invokes the public method whose name goes as first argument safely.")
        && !try_doc.contains("try(*a, &b)")
        && !try_doc.contains("@person.try(:name)"),
      "detached `# :method: try` must keep prose while stripping :call-seq: & indented code: {try_doc:?}"
    );
    assert!(
      map
        .get("fetch_global")
        .is_some_and(|d| d.contains("Looks up the global registry slot")),
      "detached `# :singleton-method:` must be extracted: {map:?}"
    );

    // 3. Indented RDoc/Sphinx code blocks stripped while preserving bullets & numbered lists.
    let rdoc_src = concat!(
      "# Removes the given column from the table:\n",
      "#\n",
      "#   remove_column(:suppliers, :qualification)\n",
      "#   ALTER TABLE suppliers DROP COLUMN qualification\n",
      "#\n",
      "# Accepts options:\n",
      "#   - :if_exists - skips missing columns safely\n",
      "#   1. Validates adapter schema locks\n",
      "def remove_column(table, col)\nend\n",
    );
    let def_at = rdoc_src.find("def remove_column").unwrap();
    let lines = leading_comment_lines(rdoc_src.as_bytes(), def_at, "lib/migration.rb");
    let cleaned = clean_doc_sentence_lines(&lines);
    assert!(
      cleaned.contains("Removes the given column from the table:")
        && cleaned.contains(":if_exists - skips missing columns safely")
        && cleaned.contains("Validates adapter schema locks"),
      "indented bullets and numbered lists must survive RDoc code stripping: {cleaned:?}"
    );
    assert!(
      !cleaned.contains("remove_column(:suppliers") && !cleaned.contains("ALTER TABLE"),
      "indented RDoc code examples must be stripped: {cleaned:?}"
    );

    // 3a. RDoc `:include:` directive lines (`:include: ../README.md`) must be skipped cleanly.
    assert!(
      is_doc_pragma_or_directive(":include: ../README.md")
        && is_doc_pragma_or_directive(":include:")
        && !is_doc_pragma_or_directive("include: regular prose"),
      ":include: RDoc directive must be classified as pragma/directive without matching prose"
    );
    let rdoc_inc_src = concat!(
      "# :include: ../README.md\n",
      "# Manages encrypted HTTP browser cookies across middleware requests.\n",
      "module Cookies\nend\n",
    );
    let mod_at = rdoc_inc_src.find("module Cookies").unwrap();
    let inc_lines = leading_comment_lines(rdoc_inc_src.as_bytes(), mod_at, "lib/cookies.rb");
    let inc_clean = clean_doc_sentence_lines(&inc_lines);
    assert!(
      inc_clean.contains("Manages encrypted HTTP browser cookies")
        && !inc_clean.contains("README.md")
        && !inc_clean.contains(":include:"),
      "RDoc `:include:` directive must be stripped while preserving module prose: {inc_clean:?}"
    );

    // 3b. Linux `*\t` kerneldoc with `(returns NULL on OOM)` AND `netif_receive_skb()` inside
    //     a prose paragraph must drop ZERO prose lines!
    let kdoc_tab_src = concat!(
      "/**\n",
      " *\tnetif_rx_ni - post buffer to network code\n",
      " *\t@skb: buffer to post\n",
      " *\n",
      " *\tMore direct receive version of netif_receive_skb().\n",
      " *\tAllocates descriptor (returns NULL on OOM).\n",
      " */\n",
      "int netif_rx_ni(struct sk_buff *skb) {}\n",
    );
    let kdoc_at = kdoc_tab_src.find("int netif_rx_ni").unwrap();
    let kdoc_lines = leading_comment_lines(kdoc_tab_src.as_bytes(), kdoc_at, "net/core/dev.c");
    let kdoc_clean = clean_doc_sentence_lines(&kdoc_lines);
    assert!(
      kdoc_clean.contains("post buffer to network code")
        && kdoc_clean.contains("More direct receive version of netif_receive_skb().")
        && kdoc_clean.contains("Allocates descriptor (returns NULL on OOM)."),
      "tab-after-star kerneldoc prose with netif_receive_skb() and (returns NULL on OOM) must survive: {kdoc_clean:?}"
    );

    // 3c. Uniformly 3-space padded `*   Prose (note).` comments must never trip indented-code mode.
    let padded_src = concat!(
      "/*\n",
      " *   Summary line:\n",
      " *\n",
      " *   Prose paragraph (note) with helper_fn() mention.\n",
      " */\n",
      "void padded_fn(void) {}\n",
    );
    let padded_at = padded_src.find("void padded_fn").unwrap();
    let padded_lines = leading_comment_lines(padded_src.as_bytes(), padded_at, "mm/pad.c");
    let padded_clean = clean_doc_sentence_lines(&padded_lines);
    assert!(
      padded_clean.contains("Summary line:")
        && padded_clean.contains("Prose paragraph (note) with helper_fn() mention."),
      "uniformly 3-space padded comment must not trip indented-code mode: {padded_clean:?}"
    );

    // 3d. Mid-sentence `"inspired by SwissTable"` preserved in `file_header_doc`, and post-`#include`
    //     `/** alloc_slot - ... */` kerneldoc followed by blank line NOT stolen as `file_header_doc`.
    let swisstable_hdr = b"/* Open-addressed hash table inspired by SwissTable SIMD probing. */\n\nstruct Map {};\n";
    assert!(
      file_header_doc(swisstable_hdr, "src/map.c").contains("inspired by SwissTable"),
      "mid-sentence `inspired by` must be preserved in file_header_doc"
    );
    let post_inc_kdoc = b"#include <linux/mm.h>\n\n/**\n * alloc_slot - allocate a single cache slot.\n * @size: bytes to reserve\n */\n\nvoid *alloc_slot(size_t size) {}\n";
    assert!(
      file_header_doc(post_inc_kdoc, "mm/slab.c").is_empty(),
      "post-#include /** kerneldoc */ followed by blank line must NOT be stolen as file_header_doc"
    );
    let py_copy_hdr = b"\"\"\"Generic (shallow and deep) copying operations.\n\nInterface summary:\n\n        import copy\n\n        x = copy.copy(y)\n\"\"\"\n";
    let py_copy_doc = file_header_doc(py_copy_hdr, "Lib/copy.py");
    assert!(
      py_copy_doc.contains("Generic (shallow and deep) copying operations.")
        && !py_copy_doc.contains("import copy")
        && !py_copy_doc.contains("copy.copy(y)"),
      "Python module docstring must strip indented example code while keeping prose: {py_copy_doc:?}"
    );

    // 4. `caller_anchor_tokens`:
    //    - sole caller with `out_degree > 32` attaches via `min_weight = 1`,
    //    - `sampled_total == 3 && specific_callers == 0` uses monotone `min_weight = 2`,
    //    - `is_code_module` uses `OF_TYPE` incoming edges.
    use vorpal_kg::KgWriter;
    let mut w = KgWriter::new();
    let def_n = |w: &mut KgWriter, kind: SymbolKind, name: &str, path: &str, sig: &str| {
      w.define(vorpal_kg::NodeDef {
        kind,
        name,
        entity_path: name,
        path,
        signature: sig,
        exported: true,
        content_hash: 1,
        span: (0, 20),
      })
    };
    let select_bad = def_n(&mut w, SymbolKind::Function, "select_bad_process", "mm/oom_kill.c", "select_bad_process()");
    let oom_caller = def_n(&mut w, SymbolKind::Function, "out_of_memory", "mm/oom_kill.c", "out_of_memory()");
    w.add_edge(oom_caller, select_bad, EdgeType::CALLS);
    // Give `out_of_memory` out_degree > 32 (`MAX_CALLER_OUT_DEGREE`).
    for i in 0..35usize {
      let d = def_n(&mut w, SymbolKind::Function, &format!("oom_aux_{i}"), "mm/oom_kill.c", "fn");
      w.add_edge(oom_caller, d, EdgeType::CALLS);
    }
    // 3 non-specific callers (`out_degree > 32`) all sharing `"reclaim"` (`weight = 3 >= 2`),
    // plus unique per-caller words (`alpha`, `beta`, `gamma` with `weight = 1 < 2`).
    let tri_target = def_n(&mut w, SymbolKind::Function, "shrink_zone", "mm/vmscan.c", "shrink_zone()");
    for (ci, cname) in [
      "reclaim_alpha_pass",
      "reclaim_beta_pass",
      "reclaim_gamma_pass",
    ]
    .iter()
    .enumerate()
    {
      let caller = def_n(&mut w, SymbolKind::Function, cname, "mm/vmscan.c", "fn");
      w.add_edge(caller, tri_target, EdgeType::CALLS);
      for j in 0..34usize {
        let d = def_n(&mut w, SymbolKind::Function, &format!("tri_aux_{ci}_{j}"), "mm/vmscan.c", "fn");
        w.add_edge(caller, d, EdgeType::CALLS);
      }
    }
    let code_mod = def_n(&mut w, SymbolKind::Module, "Cookies", "lib/cookies.rb", "module Cookies");
    let ref_a = def_n(&mut w, SymbolKind::Class, "DispatchRequest", "lib/dispatch.rb", "class DispatchRequest");
    w.add_edge(ref_a, code_mod, EdgeType::OF_TYPE);
    let kg = w.seal();
    let hub_cutoff = callee_hub_cutoff(kg.node_count());
    let ref_in_deg = bounded_referential_in_degrees(&kg, hub_cutoff);
    let anchors = caller_anchor_tokens(
      &kg,
      &ref_in_deg,
      select_bad,
      SymbolKind::Function,
      "select_bad_process",
      hub_cutoff,
      "",
    );
    assert!(
      anchors.iter().any(|t| t == "memory"),
      "sole caller with out_degree > 32 must attach anchor tokens via min_weight=1: {anchors:?}"
    );
    let tri_anchors = caller_anchor_tokens(
      &kg,
      &ref_in_deg,
      tri_target,
      SymbolKind::Function,
      "shrink_zone",
      hub_cutoff,
      "",
    );
    assert!(
      tri_anchors.iter().any(|t| t == "reclaim") && !tri_anchors.iter().any(|t| t == "alpha"),
      "sampled_total == 3 && specific_callers == 0 must require min_weight=2 consensus: {tri_anchors:?}"
    );
    let mod_anchors = caller_anchor_tokens(
      &kg,
      &ref_in_deg,
      code_mod,
      SymbolKind::Module,
      "Cookies",
      hub_cutoff,
      "",
    );
    assert!(
      mod_anchors.iter().any(|t| t == "dispatch"),
      "is_code_module must resolve caller anchors via OF_TYPE edges: {mod_anchors:?}"
    );
  }

  #[test]
  fn arm_h3a_build_container_inheritance_body_comments_and_rich_members() {
    use vorpal_kg::{KgWriter, NodeDef};
    let dir = std::env::temp_dir().join(format!(
      "vorpal-sketch-h3a-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. Ruby file with:
    //    - generic file header (front 18w on `own_words < 5`, 12w tail on `own_words >= 5`),
    //    - `module Cookies` with `:include: ../README.md` directive (stripped) and `def permanent`
    //      (must NOT inherit `Cookies`'s docstring),
    //    - `class CookieJar` (`rich_doc == true`, explicit `HAS_METHOD` edges to terse `signed`,
    //      documented `documented_sibling` (`own_words >= 5`), plus 6 `jar_member_*` methods
    //      verifying `!rich_doc` gates `container_members` and no container doc inheritance),
    //    - `module UndocMod` (`is_code_module == true`, `!rich_doc`) verifying undocumented code
    //      modules still populate `container_members`,
    //    - detached `# :method: try` adopted by undocumented `def try`.
    let rb_path = dir.join("cookies.rb");
    let rb_src = concat!(
      "# Generic file banner about transport pipelines.\n\n",
      "# :method: try\n",
      "# Invokes the named method safely on non-nil targets.\n\n",
      "# :include: ../README.md\n",
      "# Manages encrypted HTTP browser cookies across middleware requests.\n",
      "module Cookies\n",
      "  def permanent\n",
      "    cookie_store_helper()\n",
      "  end\n",
      "end\n\n",
      "# Stores signed session tokens for rotation keys and tamper verification.\n",
      "class CookieJar\n",
      "  # Returns jar handle.\n",
      "  def signed\n",
      "    jar_dispatch_helper()\n",
      "  end\n",
      "  # Decrypts incoming header payloads into immutable token structs.\n",
      "  def documented_sibling\n",
      "    jar_dispatch_helper()\n",
      "  end\n",
      "  def try\n",
      "  end\n",
      "end\n\n",
      "module UndocMod\n",
      "  def undoc_member_0\n",
      "  end\n",
      "  def undoc_member_1\n",
      "  end\n",
      "end\n",
    );
    fs::write(&rb_path, rb_src).unwrap();

    // 1b. Rust LSP file verifying undocumented methods (`on_code_action`) NEVER inherit
    //     arbitrary enclosing struct/field docstrings from `Backend` (no sibling dilution).
    let rs_path = dir.join("lsp.rs");
    let rs_src = concat!(
      "use std::collections::HashMap;\n\n",
      "/// Interner for rule ids to note, to avoid duplication across diagnostics.\n",
      "struct Backend {\n",
      "  fn on_code_action(&self) {\n",
      "    dispatch_lsp_action();\n",
      "  }\n",
      "}\n",
    );
    fs::write(&rs_path, rs_src).unwrap();

    // 2. C file with BOTH:
    //    - well-documented `select_victim` (`own_words >= 5`): keeps 12-word `tail_file_doc` at
    //      the TAIL (AFTER callees, avoiding sibling dilution) and skips body comments,
    //    - terse/undocumented `select_victim_terse` (`own_words < 5`, referenced): inherits full
    //      18-word `short_file_doc` BEFORE callees and harvests up to 8 body-comment tokens.
    let c_path = dir.join("reclaim.c");
    let c_src = concat!(
      "/* Coordinates virtual memory pageframe eviction heuristics across numa zones during allocation stalls and swapback pressure. */\n\n",
      "/* Scans candidate processes and picks one victim based on score. */\n",
      "int select_victim(void) {\n",
      "  /* Evaluate cgroup oomscoreadj threshold hysteresis throttling reclaimable watermark slabinfo. */\n",
      "  return helper_victim_eval();\n",
      "}\n\n",
      "int select_victim_terse(void) {\n",
      "  int score = helper_victim_eval();\n",
      "  if (score < 0) return -1;\n",
      "  score += 1;\n",
      "  score += 2;\n",
      "  score += 3;\n",
      "  score += 4;\n",
      "  score += 5;\n",
      "  score += 6;\n",
      "  score += 7;\n",
      "  score += 8;\n",
      "  /* Evaluate cgroup oomscoreadj threshold hysteresis throttling reclaimable watermark slabinfo. */\n",
      "  return score;\n",
      "}\n",
    );
    fs::write(&c_path, c_src).unwrap();

    let rb_p = rb_path.to_str().unwrap();
    let rs_p = rs_path.to_str().unwrap();
    let c_p = c_path.to_str().unwrap();
    let span_of = |src: &str, needle: &str, end_needle: &str| -> (u32, u32) {
      let s = src.find(needle).unwrap();
      let e = src[s..].find(end_needle).unwrap() + s + end_needle.len();
      (s as u32, e as u32)
    };

    let mut w = KgWriter::new();
    let def = |w: &mut KgWriter, kind: SymbolKind, name: &str, path: &str, sig: &str, span: (u32, u32)| {
      w.define(NodeDef {
        kind,
        name,
        entity_path: name,
        path,
        signature: sig,
        exported: true,
        content_hash: 1,
        span,
      })
    };

    let _rb_file = def(&mut w, SymbolKind::File, rb_p, rb_p, "", (0, rb_src.len() as u32));
    let mod_cookies = def(
      &mut w,
      SymbolKind::Module,
      "Cookies",
      rb_p,
      "module Cookies",
      span_of(rb_src, "module Cookies", "end\n"),
    );
    let fn_permanent = def(
      &mut w,
      SymbolKind::Function,
      "permanent",
      rb_p,
      "def permanent",
      span_of(rb_src, "def permanent", "  end"),
    );
    let cls_jar = def(
      &mut w,
      SymbolKind::Class,
      "CookieJar",
      rb_p,
      "class CookieJar",
      span_of(rb_src, "class CookieJar", "  end\nend"),
    );
    let m_signed = def(
      &mut w,
      SymbolKind::Method,
      "signed",
      rb_p,
      "def signed",
      span_of(rb_src, "def signed", "  end"),
    );
    let m_doc_sibling = def(
      &mut w,
      SymbolKind::Method,
      "documented_sibling",
      rb_p,
      "def documented_sibling",
      span_of(rb_src, "def documented_sibling", "  end"),
    );
    let m_try = def(
      &mut w,
      SymbolKind::Method,
      "try",
      rb_p,
      "def try",
      span_of(rb_src, "def try", "  end"),
    );
    let mod_undoc = def(
      &mut w,
      SymbolKind::Module,
      "UndocMod",
      rb_p,
      "module UndocMod",
      span_of(rb_src, "module UndocMod", "  end\nend"),
    );
    let undoc_m0 = def(
      &mut w,
      SymbolKind::Method,
      "undoc_member_0",
      rb_p,
      "def undoc_member_0",
      span_of(rb_src, "def undoc_member_0", "  end"),
    );
    let undoc_m1 = def(
      &mut w,
      SymbolKind::Method,
      "undoc_member_1",
      rb_p,
      "def undoc_member_1",
      span_of(rb_src, "def undoc_member_1", "  end"),
    );
    let callee_store = def(&mut w, SymbolKind::Function, "cookie_store_helper", rb_p, "def cookie_store_helper", (0, 0));
    let callee_jar = def(&mut w, SymbolKind::Function, "jar_dispatch_helper", rb_p, "def jar_dispatch_helper", (0, 0));
    // Extra methods on `CookieJar` (`rich_doc == true`) to confirm `!rich_doc` suppresses
    // `container_members` on well-documented containers.
    for i in 0..6usize {
      let extra_m = def(
        &mut w,
        SymbolKind::Method,
        &format!("jar_member_{i}"),
        rb_p,
        "def jar_member",
        (0, 0),
      );
      w.add_edge(cls_jar, extra_m, EdgeType::HAS_METHOD);
    }
    w.add_edge(cls_jar, m_signed, EdgeType::HAS_METHOD);
    w.add_edge(cls_jar, m_doc_sibling, EdgeType::HAS_METHOD);
    w.add_edge(mod_undoc, undoc_m0, EdgeType::HAS_METHOD);
    w.add_edge(mod_undoc, undoc_m1, EdgeType::HAS_METHOD);
    w.add_edge(fn_permanent, callee_store, EdgeType::CALLS);
    w.add_edge(m_signed, callee_jar, EdgeType::CALLS);
    w.add_edge(m_doc_sibling, callee_jar, EdgeType::CALLS);

    let _rs_file = def(&mut w, SymbolKind::File, rs_p, rs_p, "", (0, rs_src.len() as u32));
    let struct_backend = def(
      &mut w,
      SymbolKind::Struct,
      "Backend",
      rs_p,
      "struct Backend",
      span_of(rs_src, "struct Backend", "}\n"),
    );
    let fn_code_action = def(
      &mut w,
      SymbolKind::Method,
      "on_code_action",
      rs_p,
      "fn on_code_action(&self)",
      span_of(rs_src, "fn on_code_action(&self)", "  }"),
    );
    let callee_lsp = def(&mut w, SymbolKind::Function, "dispatch_lsp_action", rs_p, "fn dispatch_lsp_action()", (0, 0));
    w.add_edge(struct_backend, fn_code_action, EdgeType::HAS_METHOD);
    w.add_edge(fn_code_action, callee_lsp, EdgeType::CALLS);

    let _c_file = def(&mut w, SymbolKind::File, c_p, c_p, "", (0, c_src.len() as u32));
    let fn_victim = def(
      &mut w,
      SymbolKind::Function,
      "select_victim",
      c_p,
      "int select_victim(void)",
      span_of(c_src, "int select_victim(void)", "}\n"),
    );
    let fn_victim_terse = def(
      &mut w,
      SymbolKind::Function,
      "select_victim_terse",
      c_p,
      "int select_victim_terse(void)",
      span_of(c_src, "int select_victim_terse(void)", "}\n"),
    );
    let caller_oom = def(&mut w, SymbolKind::Function, "trigger_oom", c_p, "void trigger_oom(void)", (0, 0));
    let callee_eval = def(&mut w, SymbolKind::Function, "helper_victim_eval", c_p, "int helper_victim_eval(void)", (0, 0));
    w.add_edge(caller_oom, fn_victim, EdgeType::CALLS);
    w.add_edge(fn_victim, callee_eval, EdgeType::CALLS);
    w.add_edge(caller_oom, fn_victim_terse, EdgeType::CALLS);
    w.add_edge(fn_victim_terse, callee_eval, EdgeType::CALLS);

    let kg = w.seal();
    let built = SketchSidecar::build(&kg, &dir, 12345).expect("build sketch v9");

    // A. Undocumented/terse methods must NEVER inherit arbitrary enclosing struct/class/module
    //    docstrings (preventing sibling dilution like `Backend` -> `on_code_action`):
    let action_sk = built.sketch(fn_code_action.raw());
    assert!(
      !action_sk.contains("Interner") && !action_sk.contains("duplication"),
      "undocumented `on_code_action` must stay clean of enclosing `Backend` doc: {action_sk:?}"
    );
    assert!(
      action_sk.contains("dispatch_lsp_action"),
      "`on_code_action` must still retain its own callee context: {action_sk:?}"
    );

    assert!(
      built.doc_sentence(fn_permanent.raw()).is_empty(),
      "undocumented `permanent` doc_sentence must stay empty"
    );
    let perm_sk = built.sketch(fn_permanent.raw());
    assert!(
      !perm_sk.contains("encrypted HTTP browser cookies"),
      "undocumented `permanent` must NOT inherit enclosing `module Cookies` doc: {perm_sk:?}"
    );
    let perm_file_pos = perm_sk
      .find("Generic file banner")
      .expect("undocumented def (`own_words < 5`) gets front file_header_doc");
    let perm_callee_pos = perm_sk.find("cookie_store_helper").expect("callee present");
    assert!(
      perm_file_pos < perm_callee_pos,
      "front file_header_doc must precede callees on own_words < 5: {perm_sk:?}"
    );

    // B. Front (`own_words < 5`) vs 12-word tail (`own_words >= 5`) `file_header_doc` placement,
    //    with zero container docstring leakage onto child methods:
    let signed_sk = built.sketch(m_signed.raw());
    assert!(
      !signed_sk.contains("Stores signed session tokens"),
      "terse method `signed` must NOT inherit enclosing `CookieJar` doc: {signed_sk:?}"
    );
    let own_pos = signed_sk.find("Returns jar handle.").unwrap();
    let signed_file_pos = signed_sk
      .find("Generic file banner")
      .expect("terse method (`own_words < 5`) gets front file_header_doc");
    let jar_callee_pos = signed_sk.find("jar_dispatch_helper").unwrap();
    assert!(
      own_pos < signed_file_pos && signed_file_pos < jar_callee_pos,
      "front file_header_doc must sit right after own_doc and before callees: {signed_sk:?}"
    );
    assert_eq!(
      built.doc_sentence(m_signed.raw()),
      "Returns jar handle.",
      "own doc_sentence must stay unchanged"
    );

    let doc_sib_sk = built.sketch(m_doc_sibling.raw());
    assert!(
      !doc_sib_sk.contains("Stores signed session tokens"),
      "documented method (`own_words >= 5`) must NOT inherit enclosing container doc: {doc_sib_sk:?}"
    );
    let sib_callee_pos = doc_sib_sk.find("jar_dispatch_helper").unwrap();
    let sib_file_pos = doc_sib_sk
      .find("Generic file banner")
      .expect("documented method keeps normal 12-word tail file_header_doc");
    assert!(
      sib_callee_pos < sib_file_pos,
      "documented method tail file_header_doc must remain AFTER callees: {doc_sib_sk:?}"
    );

    // C. Detached Ruby `# :method: try` adopted into `own_doc` (`doc_sentence`), and `:include:`
    //    stripped cleanly from `module Cookies`'s `doc_sentence`:
    assert!(
      built
        .doc_sentence(m_try.raw())
        .contains("Invokes the named method safely on non-nil targets"),
      "detached Ruby `# :method: try` must populate own_doc: {:?}",
      built.doc_sentence(m_try.raw())
    );
    let cookies_doc = built.doc_sentence(mod_cookies.raw());
    assert!(
      cookies_doc.contains("Manages encrypted HTTP browser cookies")
        && !cookies_doc.contains("README.md")
        && !cookies_doc.contains(":include:"),
      "is_code_module `Cookies` must populate doc_sentence while stripping `:include:`: {cookies_doc:?}"
    );

    // D. `!rich_doc` gates `container_members`: `rich_doc` `CookieJar` emits 0 member names,
    //    while undocumented `is_code_module` `UndocMod` still emits its `container_members`.
    let jar_sk = built.sketch(cls_jar.raw());
    let member_hits = (0..6usize)
      .filter(|i| jar_sk.contains(&format!("jar_member_{i}")))
      .count();
    assert_eq!(
      member_hits, 0,
      "rich_doc container must NOT append container_members: {jar_sk:?}"
    );
    let undoc_sk = built.sketch(mod_undoc.raw());
    assert!(
      undoc_sk.contains("undoc_member_0") && undoc_sk.contains("undoc_member_1"),
      "undocumented is_code_module (!rich_doc) must populate container_members: {undoc_sk:?}"
    );

    // E. `select_victim` (`own_words >= 5`): keeps 12-word `tail_file_doc` at the TAIL (AFTER
    //    callees) and does NOT inject body comments; `select_victim_terse` (`own_words < 5`,
    //    referenced) gets full 18-word `short_file_doc` BEFORE callees + up to 8 body tokens.
    let victim_sk = built.sketch(fn_victim.raw());
    let file_pos = victim_sk
      .find("Coordinates virtual memory pageframe eviction")
      .expect("tail_file_doc must be appended for own_words >= 5");
    let eval_pos = victim_sk.find("helper_victim_eval").expect("callee present");
    assert!(
      eval_pos < file_pos,
      "own_words >= 5 tail_file_doc must stay at TAIL after callees: {victim_sk:?}"
    );
    assert!(
      !victim_sk.contains("swapback pressure"),
      "own_words >= 5 tail_file_doc must stay capped at 12 words: {victim_sk:?}"
    );
    assert!(
      !victim_sk.contains("oomscoreadj"),
      "own_words >= 5 must not inject body-comment tokens: {victim_sk:?}"
    );

    let terse_sk = built.sketch(fn_victim_terse.raw());
    let terse_file_pos = terse_sk
      .find("Coordinates virtual memory pageframe eviction")
      .expect("terse def inherits full 18-word short_file_doc");
    let terse_eval_pos = terse_sk.find("helper_victim_eval").expect("callee present");
    assert!(
      terse_file_pos < terse_eval_pos && terse_sk.contains("swapback pressure"),
      "terse def (own_words < 5) must keep full 18-word short_file_doc BEFORE callees: {terse_sk:?}"
    );
    assert!(
      terse_sk.contains("oomscoreadj") && terse_sk.contains("hysteresis"),
      "terse referenced def (own_words < 5) must harvest body-comment tokens: {terse_sk:?}"
    );

    let _ = fs::remove_dir_all(&dir);
  }

  fn harvest_body_idents_for_test(
    src: &str,
    path: &str,
    self_name: &str,
    sig_str: &str,
    doc: &str,
    callees: &[&str],
    max_idents: usize,
  ) -> Vec<String> {
    let callees_owned: Vec<String> = callees.iter().map(|s| (*s).to_string()).collect();
    let ctx = BodyIdentContext {
      path,
      self_name,
      sig_str,
      doc,
      callees: &callees_owned,
    };
    let mut scratch = BodyIdentScratch::default();
    extract_body_ident_tokens(
      src.as_bytes(),
      (0, src.len()),
      &ctx,
      MAX_BODY_IDENT_CANDIDATES,
      &mut scratch,
    );
    let mut cands = String::new();
    let mut df: FastMap<u64, u32> = FastMap::default();
    for ident in scratch.idents(src.as_bytes()) {
      if !cands.is_empty() {
        cands.push(' ');
      }
      cands.push_str(ident);
      *df.entry(hash_ascii_lower(ident)).or_insert(0) += 1;
    }
    let corpus = BodyIdentCorpusStats {
      df,
      hub_cutoff: body_ident_hub_cutoff(1),
    };
    let mut select_scratch = BodyIdentSelectScratch::default();
    let mut out = Vec::new();
    let existing = [self_name, sig_str, doc];
    select_non_hub_body_idents(
      &cands,
      &corpus,
      max_idents,
      &existing,
      &mut select_scratch,
      |ident| out.push(ident.to_string()),
    );
    out
  }

  #[test]
  fn body_ident_harvester_c_macros_and_flags() {
    // 1a. `unicode_hash`: `Py_HashBuffer` and `PyUnicode_DATA` contribute novel sub-tokens
    //     (`buffer`, `data`), while `PyUnicode_HASH` (`py` < 3, `unicode`/`hash` already in
    //     `self_name`) is deduplicated by the novelty filter; when the function name doesn't
    //     already cover `unicode`/`hash` (e.g. `string_digest`), `PyUnicode_HASH` IS harvested.
    let unicode_hash_src = "\
static Py_hash_t unicode_hash(PyObject *self) {
    Py_hash_t x = PyUnicode_HASH(self);
    if (x != -1) return x;
    void *data = PyUnicode_DATA(self);
    x = Py_HashBuffer(data, len);
    return x;
}";
    let got_uh = harvest_body_idents_for_test(
      unicode_hash_src,
      "Objects/unicodeobject.c",
      "unicode_hash",
      "static Py_hash_t unicode_hash(PyObject *self)",
      "",
      &[],
      4,
    );
    assert_eq!(
      got_uh,
      vec!["PyUnicode_DATA", "Py_HashBuffer"],
      "unicode_hash must harvest novel C macros while skipping sub-token-redundant PyUnicode_HASH: {got_uh:?}"
    );

    let digest_src = "\
static Py_hash_t string_digest(PyObject *obj) {
    Py_hash_t x = PyUnicode_HASH(obj);
    return Py_HashBuffer(obj, x);
}";
    let got_digest = harvest_body_idents_for_test(
      digest_src,
      "Objects/unicodeobject.c",
      "string_digest",
      "static Py_hash_t string_digest(PyObject *obj)",
      "",
      &[],
      4,
    );
    assert_eq!(
      got_digest,
      vec!["PyUnicode_HASH", "Py_HashBuffer"],
      "string_digest must harvest both PyUnicode_HASH and Py_HashBuffer: {got_digest:?}"
    );

    // 1b. `wake_up_process` -> `TASK_NORMAL`.
    let wake_src = "\
int wake_up_process(struct task_struct *p) {
    return try_to_wake_up(p, TASK_NORMAL, 0);
}";
    let got_wake = harvest_body_idents_for_test(
      wake_src,
      "kernel/sched/core.c",
      "wake_up_process",
      "int wake_up_process(struct task_struct *p)",
      "",
      &["try_to_wake_up"],
      4,
    );
    assert_eq!(
      got_wake,
      vec!["TASK_NORMAL"],
      "wake_up_process must harvest TASK_NORMAL while skipping callee try_to_wake_up: {got_wake:?}"
    );

    // 1c. `handle_mm_fault` -> `FAULT_FLAG_USER`, `is_vm_hugetlb_page`; also verify
    //     sub-token novelty dedup across slots (`USER_FLAG` skipped, `FAULT_FLAG_WRITE`
    //     admitted only when `write` is novel).
    let fault_src = "\
vm_fault_t handle_mm_fault(struct vm_area_struct *vma, unsigned long address, unsigned int flags) {
    if (is_vm_hugetlb_page(vma)) {
        flags |= FAULT_FLAG_USER;
        flags |= USER_FLAG;
        flags |= FAULT_FLAG_WRITE;
    }
    return 0;
}";
    let got_fault = harvest_body_idents_for_test(
      fault_src,
      "mm/memory.c",
      "handle_mm_fault",
      "vm_fault_t handle_mm_fault(struct vm_area_struct *vma, unsigned long address, unsigned int flags)",
      "",
      &[],
      4,
    );
    assert_eq!(
      got_fault,
      vec!["is_vm_hugetlb_page", "FAULT_FLAG_USER", "FAULT_FLAG_WRITE"],
      "handle_mm_fault must harvest is_vm_hugetlb_page, FAULT_FLAG_USER, and novel FAULT_FLAG_WRITE while skipping USER_FLAG: {got_fault:?}"
    );
    let got_fault_write_covered = harvest_body_idents_for_test(
      fault_src,
      "mm/memory.c",
      "handle_mm_fault",
      "vm_fault_t handle_mm_fault(struct vm_area_struct *vma, unsigned long address, unsigned int flags)",
      "Handles page write access.",
      &[],
      4,
    );
    assert_eq!(
      got_fault_write_covered,
      vec!["is_vm_hugetlb_page", "FAULT_FLAG_USER"],
      "FAULT_FLAG_WRITE must be skipped once `write` is already covered by doc: {got_fault_write_covered:?}"
    );

    // 1d. Candidate whose sub-tokens are split across `doc` and winner #0 (`PAGE_BUFFER`:
    //     `page` covered by winner #0 `PAGE_ALLOC`, `buffer` covered by `doc`)
    //     must NOT burn a second slot.
    let split_cov_src = "\
int prepare_slot(void) {
    alloc_buffer();
    return PAGE_ALLOC + PAGE_BUFFER + ZONE_WATERMARK;
}";
    let got_split = harvest_body_idents_for_test(
      split_cov_src,
      "mm/page_alloc.c",
      "prepare_slot",
      "int prepare_slot(void)",
      "Allocate buffer slot.",
      &["alloc_buffer"],
      4,
    );
    assert_eq!(
      got_split,
      vec!["PAGE_ALLOC", "ZONE_WATERMARK"],
      "PAGE_BUFFER (split across doc `buffer` and winner #0 `PAGE_ALLOC`) must be skipped: {got_split:?}"
    );
  }

  #[test]
  fn body_ident_harvester_ruby_and_python_dynamic_calls() {
    let strip_links_src = "\
def strip_links(html)
  # comment_ignored_ident should not be harvested
  link_sanitizer.sanitize(html)
end";
    assert_eq!(
      harvest_body_idents_for_test(
        strip_links_src,
        "actionview/lib/action_view/helpers/sanitize_helper.rb",
        "strip_links",
        "def strip_links(html)",
        "",
        &[],
        4,
      ),
      vec!["link_sanitizer"]
    );

    // One-liner Ruby method without `{` or `\n` still scans the slice as-is.
    let permanent_src = "def permanent; @permanent ||= PermanentCookieJar.new(self); end";
    assert_eq!(
      harvest_body_idents_for_test(
        permanent_src,
        "actionpack/lib/action_dispatch/middleware/cookies.rb",
        "permanent",
        "def permanent",
        "",
        &[],
        4,
      ),
      vec!["PermanentCookieJar"]
    );

    let lease_src = "\
def lease_connection
  msg = 'single_quoted_ignored_ident'
  @pinned_connection || checkout_lease
end";
    assert_eq!(
      harvest_body_idents_for_test(
        lease_src,
        "activerecord/lib/active_record/connection_adapters/abstract/connection_pool.rb",
        "lease_connection",
        "def lease_connection",
        "",
        &[],
        4,
      ),
      vec!["pinned_connection", "checkout_lease"]
    );

    // Python triple-quoted docstring, single-quoted string, and `#` comment must all be skipped.
    let py_src = "\
def track_changes(obj):
    \"\"\"Docstring mentioning FakeDocIdent and ignored_doc_token.\"\"\"
    note = '''triple_single_ignored_ident'''
    # comment_macro_ignored
    return AttributeMutationTracker(mutations_from_database(obj))
";
    assert_eq!(
      harvest_body_idents_for_test(
        py_src,
        "lib/tracker.py",
        "track_changes",
        "def track_changes(obj)",
        "",
        &[],
        4,
      ),
      vec!["AttributeMutationTracker", "mutations_from_database"]
    );
  }

  #[test]
  fn body_ident_harvester_rust_lifetimes_and_char_literals() {
    let rs_src = "\
pub fn encode_record<'a, 'b>(dst: &'a mut [u8], tag: &'b str, val: u64) -> &'static str {
    let sep = ',';
    let esc = '\\'';
    let slash = '\\\\';
    let raw: &'a [u8] = &val.to_le_bytes();
    if is_resolution_candidate(raw) {
        let _s: &'static str = tag;
        dst.copy_from_slice(raw);
    }
    \"STRING_IGNORED_IDENT\"
}";
    let got = harvest_body_idents_for_test(
      rs_src,
      "crates/index/src/codec.rs",
      "encode_record",
      "pub fn encode_record<'a, 'b>(dst: &'a mut [u8], tag: &'b str, val: u64) -> &'static str",
      "",
      &[],
      4,
    );
    assert_eq!(
      got,
      vec!["to_le_bytes", "is_resolution_candidate", "copy_from_slice"],
      "Rust lifetimes `'a`/`'b`/`'static` and escaped char literals must NOT swallow the body (and trailing string literal must be skipped): {got:?}"
    );
  }

  #[test]
  fn body_ident_harvester_exclusions_caps_and_sketch_build_placement() {
    // Exclusions: single-word locals, dunders, numbered slots, hex/numeric literals,
    // comments, string literals, and already-covered tokens.
    let noisy_src = "\
int check_item(int flags) {
    int ret = 0, err = 0, tmp = 0, len = 0, idx = 0, val = 0, ptr = 0, buf = 0;
    int state = 0, result = 0, slot_0 = 0, arg_1 = 0, __init__ = 0;
    unsigned int mask = 0xdead_beef | 0xFFFF_FFFFu;
    int magic = DEAD_BEEF + CAFE_BABE;
    // LINE_COMMENT_IDENT must be skipped
    /* BLOCK_COMMENT_IDENT must be skipped */
    const char *s = \"STRING_LITERAL_IDENT\";
    covered_by_sig_helper();
    covered_by_doc_helper();
    covered_by_callee_helper();
    return reclaim_order + LOOKUP_FOLLOW + RCU_LOCKDEP_WARN + PyDictKeysObject + extra_fifth_ident;
}";
    let got_four = harvest_body_idents_for_test(
      noisy_src,
      "mm/vmscan.c",
      "check_item",
      "int check_item(int flags, int covered_by_sig_helper)",
      "Uses covered_by_doc_helper internally.",
      &["covered_by_callee_helper"],
      4,
    );
    assert_eq!(
      got_four,
      vec![
        "reclaim_order",
        "LOOKUP_FOLLOW",
        "RCU_LOCKDEP_WARN",
        "PyDictKeysObject",
      ],
      "!rich_doc cap (4) must admit only novel compound domain idents and reject all noise: {got_four:?}"
    );
    let got_two = harvest_body_idents_for_test(
      noisy_src,
      "mm/vmscan.c",
      "check_item",
      "int check_item(int flags, int covered_by_sig_helper)",
      "Uses covered_by_doc_helper internally.",
      &["covered_by_callee_helper"],
      2,
    );
    assert_eq!(
      got_two,
      vec!["reclaim_order", "LOOKUP_FOLLOW"],
      "rich_doc cap (2) must stop after 2 novel compound domain idents: {got_two:?}"
    );

    // End-to-end `SketchSidecar::build`: verify `!rich_doc` (cap 4), `rich_doc` (cap 2),
    // placement in `behav_tail` AFTER callees/body_comments and BEFORE str_tokens, untouched
    // `doc_sentence`, and exclusion on demoted test paths.
    let dir = std::env::temp_dir().join(format!(
      "vorpal_sketch_h4c_{}_{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::create_dir_all(dir.join("tests")).unwrap();

    let prod_src = "\
// Brief note.
int terse_worker(int x) {
    /* hysteresis throttling */
    helper_callee(x);
    int a = reclaim_order + LOOKUP_FOLLOW + TASK_NORMAL + FAULT_FLAG_USER + fifth_overflow_ident;
    return puts(\"quorum_banner\") + a;
}

// Reclaims cold memory pages across NUMA zones under sustained allocation pressure with deterministic backoff.
int rich_worker(int x) {
    helper_callee(x);
    return reclaim_order + LOOKUP_FOLLOW + TASK_NORMAL + FAULT_FLAG_USER + fifth_overflow_ident;
}
";
    let test_src = "\
int test_only_worker(int x) {
    return reclaim_order + LOOKUP_FOLLOW;
}
";
    let prod_path = dir.join("src/vmscan.c");
    let test_path = dir.join("tests/vmscan_test.c");
    fs::write(&prod_path, prod_src).unwrap();
    fs::write(&test_path, test_src).unwrap();

    let span_of = |src: &str, needle: &str, end_needle: &str| -> (u32, u32) {
      let s = src.find(needle).expect(needle);
      let e = src[s..].find(end_needle).expect(end_needle) + s + end_needle.len();
      (s as u32, e as u32)
    };

    let mut w = KgWriter::new();
    let def = |w: &mut KgWriter,
               kind: SymbolKind,
               name: &str,
               path: &str,
               sig: &str,
               span: (u32, u32)| {
      w.define(NodeDef {
        kind,
        name,
        entity_path: name,
        path,
        signature: sig,
        exported: true,
        content_hash: 1,
        span,
      })
    };
    let prod_p = prod_path.to_str().unwrap();
    let test_p = test_path.to_str().unwrap();
    let _f1 = def(&mut w, SymbolKind::File, prod_p, prod_p, "", (0, prod_src.len() as u32));
    let fn_terse = def(
      &mut w,
      SymbolKind::Function,
      "terse_worker",
      prod_p,
      "int terse_worker(int x)",
      span_of(prod_src, "int terse_worker", "}\n"),
    );
    let fn_rich = def(
      &mut w,
      SymbolKind::Function,
      "rich_worker",
      prod_p,
      "int rich_worker(int x)",
      span_of(prod_src, "int rich_worker", "}\n"),
    );
    let fn_callee = def(
      &mut w,
      SymbolKind::Function,
      "helper_callee",
      prod_p,
      "void helper_callee(int x)",
      (0, 0),
    );
    let fn_caller = def(
      &mut w,
      SymbolKind::Function,
      "outer_driver",
      prod_p,
      "void outer_driver(void)",
      (0, 0),
    );
    let _f2 = def(&mut w, SymbolKind::File, test_p, test_p, "", (0, test_src.len() as u32));
    let fn_test = def(
      &mut w,
      SymbolKind::Function,
      "test_only_worker",
      test_p,
      "int test_only_worker(int x)",
      span_of(test_src, "int test_only_worker", "}\n"),
    );
    w.add_edge(fn_caller, fn_terse, EdgeType::CALLS);
    w.add_edge(fn_terse, fn_callee, EdgeType::CALLS);
    w.add_edge(fn_rich, fn_callee, EdgeType::CALLS);

    let kg = w.seal();
    let built = SketchSidecar::build(&kg, &dir, 54321).expect("build sketch");

    // `terse_worker`: `!rich_doc` harvests 4 body idents (never the 5th), placed AFTER
    // callees & body_comments and BEFORE str_tokens, with `doc_sentence` untouched.
    assert_eq!(built.doc_sentence(fn_terse.raw()), "Brief note.");
    let terse_sk = built.sketch(fn_terse.raw());
    let p_callee = terse_sk.find("helper_callee").expect("callee present");
    let p_comment = terse_sk.find("hysteresis").expect("body_comment present");
    let p_ident = terse_sk.find("reclaim_order").expect("body_ident #1 present");
    let p_str = terse_sk.find("quorum").expect("str_token present");
    assert!(
      p_callee < p_comment && p_comment < p_ident && p_ident < p_str,
      "ordering must be callees < body_comments < body_idents < str_tokens: {terse_sk:?}"
    );
    assert!(
      terse_sk.contains("LOOKUP_FOLLOW")
        && terse_sk.contains("TASK_NORMAL")
        && terse_sk.contains("FAULT_FLAG_USER")
        && !terse_sk.contains("fifth_overflow_ident"),
      "!rich_doc must cap body_idents at 4: {terse_sk:?}"
    );

    // `rich_worker`: `rich_doc` (`own_words >= 8`) caps body_idents at 2 and leaves
    // `doc_sentence` untouched.
    assert!(
      built.doc_sentence(fn_rich.raw()).contains("Reclaims cold memory pages")
        && !built.doc_sentence(fn_rich.raw()).contains("reclaim_order"),
      "doc_sentence must stay untouched: {:?}",
      built.doc_sentence(fn_rich.raw())
    );
    let rich_sk = built.sketch(fn_rich.raw());
    assert!(
      rich_sk.contains("reclaim_order")
        && rich_sk.contains("LOOKUP_FOLLOW")
        && !rich_sk.contains("TASK_NORMAL")
        && !rich_sk.contains("FAULT_FLAG_USER"),
      "rich_doc must cap body_idents at 2: {rich_sk:?}"
    );

    // Demoted test path must NOT harvest body idents.
    let test_sk = built.sketch(fn_test.raw());
    assert!(
      !test_sk.contains("reclaim_order") && !test_sk.contains("LOOKUP_FOLLOW"),
      "demoted test path must skip body_ident harvesting: {test_sk:?}"
    );

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn body_ident_harvester_hub_filter_rarest_first_and_sql_quotes() {
    // 1. SQL escaped single quotes (`''''`, `'it''s'`) must NOT be treated as Python
    //    triple-single-quoted strings (reviewer P4 fix), while real SQL strings are still
    //    skipped and Python/Elixir `'''...'''` remain skipped.
    let sql_src = "\
CREATE FUNCTION escape_quote() RETURNS text AS $$
    SELECT '''', query_plan_cache, 'it''s', 'single_quoted_ignored_ident', index_scan_cost
    FROM planner_stats;
$$;";
    assert_eq!(
      harvest_body_idents_for_test(
        sql_src,
        "db/queries.sql",
        "escape_quote",
        "CREATE FUNCTION escape_quote()",
        "",
        &[],
        4,
      ),
      vec!["query_plan_cache", "index_scan_cost", "planner_stats"],
      "SQL `''''` must not swallow following compound identifiers (while skipping single-quoted strings)"
    );

    let ex_src = "\
def inspect_record(row) do
  doc = '''triple_single_elixir_ignored'''
  resolve_schema_alias(row)
end";
    assert_eq!(
      harvest_body_idents_for_test(
        ex_src,
        "lib/schema.ex",
        "inspect_record",
        "def inspect_record(row)",
        "",
        &[],
        4,
      ),
      vec!["resolve_schema_alias"],
      "Elixir `'''...'''` triple-single-quoted string must still be skipped"
    );

    // 2. End-to-end `SketchSidecar::build` corpus-DF `sqrt(callables)` hub filtering &
    //    rarest-first selection across 20 non-demoted callables (`hub_cutoff == 16`):
    //    - `is_empty` and `IS_ERR` appear in all 20 callables (`df == 20 > 16`) -> DROPPED.
    //    - `shared_ctx_pool` appears in 6 callables (`df == 6 <= 16`).
    //    - `FAULT_FLAG_USER` appears in 2 callables (`df == 2 <= 16`).
    //    - `reclaim_order` (`df == 1`) and `set_err_io` (`df == 1`, sharing `"err"` with hub
    //      `IS_ERR` to prove Pass 1 never lets an early hub block a rarer ident!) appear in 1
    //      callable.
    let dir = std::env::temp_dir().join(format!(
      "vorpal_sketch_h4c_v2_{}_{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src")).unwrap();

    let mut src = String::new();
    let mut fn_specs: Vec<(String, String, usize, usize)> = Vec::new();
    let push_fn = |src: &mut String,
                   fn_specs: &mut Vec<(String, String, usize, usize)>,
                   doc_line: &str,
                   name: &str,
                   body: &str| {
      if !doc_line.is_empty() {
        src.push_str(doc_line);
        src.push('\n');
      }
      let start = src.len();
      let sig = format!("int {name}(int x)");
      src.push_str(&sig);
      src.push_str(" {\n");
      src.push_str(body);
      src.push_str("\n}\n\n");
      let end = src.len();
      fn_specs.push((name.to_string(), sig, start, end));
    };

    // Target #0 (`rich_doc`, cap 2): hubs `IS_ERR`/`is_empty` and mid-freq `shared_ctx_pool`
    // appear FIRST in source order, followed by rarer `FAULT_FLAG_USER` (`df=2`) and rarest
    // `reclaim_order` (`df=1`). Must drop hubs and select `reclaim_order` then `FAULT_FLAG_USER`.
    push_fn(
      &mut src,
      &mut fn_specs,
      "// Reclaims cold memory pages across NUMA zones under sustained allocation pressure with deterministic backoff.",
      "rich_target",
      "    if (IS_ERR(x) || is_empty(x)) return shared_ctx_pool(x) + FAULT_FLAG_USER + reclaim_order;",
    );

    // Target #1 (`!rich_doc`, cap 4, `self_name = "set_status"`): hub `IS_ERR` appears BEFORE
    // `set_err_io` (`df=1`, whose only novel sub-token beyond `set_status` is `"err"`!).
    // Must drop `IS_ERR`/`is_empty`, keep `set_err_io` (`df=1`) first, then `FAULT_FLAG_USER`
    // (`df=2`), then `shared_ctx_pool` (`df=6`).
    push_fn(
      &mut src,
      &mut fn_specs,
      "",
      "set_status",
      "    if (IS_ERR(x) || is_empty(x)) return shared_ctx_pool(x) + FAULT_FLAG_USER + set_err_io(x);",
    );

    // 4 more callables referencing `shared_ctx_pool` (total df = 6) + both hubs.
    for i in 0..4usize {
      push_fn(
        &mut src,
        &mut fn_specs,
        "",
        &format!("mid_worker_{i}"),
        "    return IS_ERR(x) + is_empty(x) + shared_ctx_pool(x);",
      );
    }

    // 14 more callables referencing both hubs (total 20 callables; hub df = 20 > cutoff 16).
    for i in 0..14usize {
      push_fn(
        &mut src,
        &mut fn_specs,
        "",
        &format!("filler_worker_{i}"),
        "    return IS_ERR(x) + is_empty(x);",
      );
    }

    let c_path = dir.join("src/mm.c");
    fs::write(&c_path, &src).unwrap();
    let c_p = c_path.to_str().unwrap();

    let mut w = KgWriter::new();
    let _f = w.define(NodeDef {
      kind: SymbolKind::File,
      name: c_p,
      entity_path: c_p,
      path: c_p,
      signature: "",
      exported: true,
      content_hash: 1,
      span: (0, src.len() as u32),
    });
    let mut ids = Vec::with_capacity(fn_specs.len());
    for (name, sig, start, end) in &fn_specs {
      let id = w.define(NodeDef {
        kind: SymbolKind::Function,
        name,
        entity_path: name,
        path: c_p,
        signature: sig,
        exported: true,
        content_hash: 1,
        span: (*start as u32, *end as u32),
      });
      ids.push(id);
    }

    let kg = w.seal();
    let built = SketchSidecar::build(&kg, &dir, 67890).expect("build sketch h4c-v2");

    // `rich_target` (cap 2): hubs dropped, rarest-first selects `reclaim_order` (df=1) then
    // `FAULT_FLAG_USER` (df=2), excluding `shared_ctx_pool` (df=6).
    let rich_sk = built.sketch(ids[0].raw());
    let p_reclaim = rich_sk
      .find("reclaim_order")
      .expect("rarest ident reclaim_order must be selected");
    let p_fault = rich_sk
      .find("FAULT_FLAG_USER")
      .expect("second-rarest ident FAULT_FLAG_USER must be selected");
    assert!(
      p_reclaim < p_fault,
      "rarest-first ordering must place df=1 before df=2: {rich_sk:?}"
    );
    assert!(
      !rich_sk.contains("IS_ERR")
        && !rich_sk.contains("is_empty")
        && !rich_sk.contains("shared_ctx_pool"),
      "rich_target must drop hubs (IS_ERR/is_empty) and cap at 2 rarest idents: {rich_sk:?}"
    );

    // `set_status` (cap 4): hubs dropped, Pass-1 did NOT let hub `IS_ERR` block `set_err_io`,
    // and ordering is rarest-first: `set_err_io` (df=1) < `FAULT_FLAG_USER` (df=2) <
    // `shared_ctx_pool` (df=6).
    let status_sk = built.sketch(ids[1].raw());
    let p_err_io = status_sk
      .find("set_err_io")
      .expect("hub IS_ERR must not block rarer set_err_io sharing sub-token `err`");
    let p_fault2 = status_sk
      .find("FAULT_FLAG_USER")
      .expect("FAULT_FLAG_USER present");
    let p_shared = status_sk
      .find("shared_ctx_pool")
      .expect("shared_ctx_pool present");
    assert!(
      p_err_io < p_fault2 && p_fault2 < p_shared,
      "rarest-first ordering must be df=1 < df=2 < df=6: {status_sk:?}"
    );
    assert!(
      !status_sk.contains("IS_ERR") && !status_sk.contains("is_empty"),
      "hubs must be excluded from set_status sketch: {status_sk:?}"
    );

    // Hub-only filler worker should have an empty sketch after dropping both hubs.
    let filler_sk = built.sketch(ids[6].raw());
    assert!(
      !filler_sk.contains("IS_ERR") && !filler_sk.contains("is_empty"),
      "filler worker must not retain hub idents: {filler_sk:?}"
    );

    let _ = fs::remove_dir_all(&dir);
  }
}
