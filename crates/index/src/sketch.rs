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

use std::collections::HashSet;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use rayon::prelude::*;
use vorpal_ann::tokenize;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::dense::leading_comment;
use crate::trigrams;

const MAGIC: &[u8; 4] = b"VSKT";
pub(crate) const VERSION: u32 = 2;
const FILE_NAME: &str = "sketch.bin";
const HEADER_BYTES: usize = 24;

/// Maximum tokens retained from a doc comment summary (up to 3 sentences — captures
/// multi-sentence Python/Rust/Kerneldoc intent while stripping param/return boilerplate).
const MAX_DOC_TOKENS: usize = 64;
/// Maximum sentences retained in a doc summary.
const MAX_DOC_SENTENCES: usize = 3;
/// Maximum tokens retained from a file/module header comment for undocumented definitions.
const MAX_FILE_DOC_TOKENS: usize = 20;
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

/// Extract the first docstring inside a definition span (Python `"""..."""` / `'''...'''`
/// on the first non-empty line after the header line). Returns empty if none is found.
pub(crate) fn body_docstring(bytes: &[u8], span: (usize, usize)) -> String {
  let end = span.1.min(bytes.len());
  let start = span.0.min(end);
  if end <= start {
    return String::new();
  }
  let window = &bytes[start..end.min(start + MAX_BODY_SCAN_BYTES)];
  let text = String::from_utf8_lossy(window);
  // Skip the definition header line (up to the first newline).
  let Some(after_header) = text.find('\n').map(|nl| &text[nl + 1..]) else {
    return String::new();
  };
  let trimmed = after_header.trim_start();
  let (delim, rest) = if let Some(r) = trimmed.strip_prefix("\"\"\"") {
    ("\"\"\"", r)
  } else if let Some(r) = trimmed.strip_prefix("'''") {
    ("'''", r)
  } else if let Some(r) = trimmed.strip_prefix("r\"\"\"") {
    ("\"\"\"", r)
  } else if let Some(r) = trimmed.strip_prefix("r'''") {
    ("'''", r)
  } else {
    return String::new();
  };
  let body = rest.split(delim).next().unwrap_or("");
  body
    .lines()
    .map(str::trim)
    .filter(|line| !line.is_empty())
    .collect::<Vec<_>>()
    .join(" ")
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
  for raw_line in text.lines().take(48) {
    let line = raw_line.trim();
    if line.is_empty() {
      if started && !lines.is_empty() {
        break;
      }
      continue;
    }
    if line.starts_with("#!") {
      continue;
    }
    let stripped = if let Some(s) = line.strip_prefix("//!") {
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

/// Persisted per-definition behaviour sketches and doc sentences.
pub struct SketchSidecar {
  stamp: u64,
  node_count: usize,
  doc_offsets: Vec<u32>,
  sketch_offsets: Vec<u32>,
  doc_blob: Vec<u8>,
  sketch_blob: Vec<u8>,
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
    let start = self.doc_offsets[i] as usize;
    let end = self.doc_offsets[i + 1] as usize;
    std::str::from_utf8(&self.doc_blob[start..end]).unwrap_or("")
  }

  /// Full behaviour sketch for `id` (doc sentence + non-hub callees + string literals).
  pub fn sketch(&self, id: u64) -> &str {
    let i = id as usize;
    if i >= self.node_count {
      return "";
    }
    let start = self.sketch_offsets[i] as usize;
    let end = self.sketch_offsets[i + 1] as usize;
    std::str::from_utf8(&self.sketch_blob[start..end]).unwrap_or("")
  }

  /// Build and atomically persist `sketch.bin` for `kg` in `dir`, stamped with `base_stamp`.
  pub fn build(kg: &Kg, dir: &Path, base_stamp: u64) -> std::io::Result<SketchSidecar> {
    vorpal_kg::phase_stamp("sketch: build start");
    let node_count = kg.node_count();
    let hub_cutoff = callee_hub_cutoff(node_count);
    let runs = crate::cached_runs(kg, Some(dir));
    let pack = crate::cached_pack(dir);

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
          // Extract file/module-level header summary ONCE per file — inherited into
          // `sketch` (never `doc_sentence`) by undocumented definitions in this file.
          let file_doc = bytes
            .map(|b| file_header_doc(b, &run.path))
            .unwrap_or_default();

          for id in run.start..run.start + run.len as u64 {
            let node = NodeId::new(id);
            let Some(kind) = kg.node_kind(node) else {
              continue;
            };
            // Skip File, Import, and Macro (macros are 6.1M `#define`s at kernel scale
            // with minimal behavioural body; skipping them keeps build time ~1-2 s).
            if matches!(kind, SymbolKind::File | SymbolKind::Import | SymbolKind::Macro) {
              continue;
            }
            let span = kg.node_span(node).unwrap_or((0, 0));
            let (start, end) = (span.0 as usize, span.1 as usize);

            let doc = if let Some(b) = bytes {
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

            let callees = non_hub_callees(kg, node, hub_cutoff);
            let self_name = kg.node_name(node).unwrap_or("");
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

            // Inherit concise file/module header when this definition has little or no
            // own doc comment (< 5 words), giving terse C/Python/Rust helpers their
            // module's domain context without diluting well-documented functions.
            let inherit_file_doc = !file_doc.is_empty() && doc.split_whitespace().count() < 5;

            if doc.is_empty()
              && !inherit_file_doc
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
            if inherit_file_doc {
              if !sketch.is_empty() {
                sketch.push(' ');
              }
              sketch.push_str(&file_doc);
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
      doc_offsets,
      sketch_offsets,
      doc_blob,
      sketch_blob,
    })
  }

  /// Load `sketch.bin` if present, version-matched, stamp-matched, and structurally sound.
  pub fn load(dir: &Path, expected_stamp: u64) -> Option<SketchSidecar> {
    let bytes = fs::read(dir.join(FILE_NAME)).ok()?;
    if bytes.len() < HEADER_BYTES || &bytes[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    let stamp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    if stamp != expected_stamp {
      return None;
    }
    let node_count = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
    let offsets_count = node_count.checked_add(1)?;
    let offsets_bytes = offsets_count.checked_mul(4)?;
    let doc_off_start = HEADER_BYTES;
    let sketch_off_start = doc_off_start.checked_add(offsets_bytes)?;
    let doc_blob_start = sketch_off_start.checked_add(offsets_bytes)?;
    if bytes.len() < doc_blob_start {
      return None;
    }
    let parse_u32s = |slice: &[u8]| -> Vec<u32> {
      slice
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
    };
    let doc_offsets = parse_u32s(&bytes[doc_off_start..sketch_off_start]);
    let sketch_offsets = parse_u32s(&bytes[sketch_off_start..doc_blob_start]);
    if doc_offsets.first().copied() != Some(0) || sketch_offsets.first().copied() != Some(0) {
      return None;
    }
    if doc_offsets.windows(2).any(|w| w[0] > w[1])
      || sketch_offsets.windows(2).any(|w| w[0] > w[1])
    {
      return None;
    }
    let doc_len = *doc_offsets.last()? as usize;
    let sketch_len = *sketch_offsets.last()? as usize;
    let sketch_blob_start = doc_blob_start.checked_add(doc_len)?;
    let end = sketch_blob_start.checked_add(sketch_len)?;
    if bytes.len() != end {
      return None;
    }
    let doc_blob = bytes[doc_blob_start..sketch_blob_start].to_vec();
    let sketch_blob = bytes[sketch_blob_start..end].to_vec();
    Some(SketchSidecar {
      stamp,
      node_count,
      doc_offsets,
      sketch_offsets,
      doc_blob,
      sketch_blob,
    })
  }
}

/// Whether `sketch.bin` exists with current version and `expected_stamp`.
pub fn is_fresh(dir: &Path, expected_stamp: u64) -> bool {
  let Ok(bytes) = fs::read(dir.join(FILE_NAME)) else {
    return false;
  };
  bytes.len() >= HEADER_BYTES
    && &bytes[0..4] == MAGIC
    && u32::from_le_bytes(bytes[4..8].try_into().unwrap()) == VERSION
    && u64::from_le_bytes(bytes[8..16].try_into().unwrap()) == expected_stamp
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
