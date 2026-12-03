//! Extraction self-check: prove this binary can extract before letting it build an index.
//!
//! Why this exists: an index build whose extraction machinery is internally broken — a stale
//! binary linked from a mid-refactor tree, a grammar bump that no longer matches the compiled
//! outline rules, a reference-spec dispatch table that resolved against the wrong kind ids —
//! does not crash. It parses every file, emits a plausible node count, resolves zero (or a
//! gutted subset of) references, prints healthy-looking stats, and seals the generation with
//! exit code 0. The damage is silent and, through the product bank, durable: products written
//! by a broken build carry the same grammar/rules digests as a correct build of the same
//! source, so they replay into later, healthy runs.
//!
//! The check: one tiny embedded canary source per supported language, extracted through the
//! exact same [`OutlineExtractor::extract_product`] path real files take. Every language must
//! yield at least its known minimum of outline items and references. Any shortfall fails the
//! build loudly, naming the broken languages, before a single artifact is staged. The floors
//! are deliberately minimums, not exact counts — a legitimate grammar or rule change may add
//! richer extraction without touching this table, but can never silently reduce a language to
//! nothing.
//!
//! Cost: the whole table is under two kilobytes of source and parses in single-digit
//! milliseconds, once per process (the verdict is cached). The warm unchanged-tree fast path
//! returns before the check runs, so a no-op re-index pays nothing.

use std::sync::OnceLock;

use vorpal_language::SupportLang;

use crate::OutlineExtractor;

/// One language's canary: a minimal source that must extract.
struct Canary {
  lang: SupportLang,
  /// Virtual path with the extension that routes to `lang` (never touches the filesystem).
  path: &'static str,
  source: &'static str,
  /// Minimum outline items (definitions) the canary must yield.
  min_items: usize,
  /// Minimum references (calls/imports/types) the canary must yield.
  min_refs: usize,
}

/// The full canary table: every language with compiled outline rules and/or a reference
/// spec. Pure-structural languages (CSS, HTML, JSON, Markdown, YAML) have no call/import
/// semantics, so their `min_refs` is 0 — the item floor still proves their rules bind.
const CANARIES: &[Canary] = &[
  Canary {
    lang: SupportLang::Rust,
    path: "vorpal-selfcheck/canary.rs",
    source: "use canary_dep::helper;\n\npub struct Canary {\n  pub field: u32,\n}\n\nfn canary() {\n  helper();\n}\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Python,
    path: "vorpal-selfcheck/canary.py",
    source: "from canary_dep import helper\n\nclass Canary:\n    def method(self):\n        helper()\n\ndef canary():\n    helper()\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Go,
    path: "vorpal-selfcheck/canary.go",
    source: "package canary\n\nimport \"canary/dep\"\n\ntype Canary struct{}\n\nfunc run() {\n\thelper()\n}\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::JavaScript,
    path: "vorpal-selfcheck/canary.js",
    source: "import { helper } from \"./dep\";\n\nclass Canary {}\n\nfunction canary() {\n  helper();\n}\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::TypeScript,
    path: "vorpal-selfcheck/canary.ts",
    source: "import { helper } from \"./dep\";\n\nclass Canary {}\n\nfunction canary(): void {\n  helper();\n}\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Tsx,
    path: "vorpal-selfcheck/canary.tsx",
    source: "import { helper } from \"./dep\";\n\nfunction canary(): void {\n  helper();\n}\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::C,
    path: "vorpal-selfcheck/canary.c",
    source: "void helper(void);\n\nstruct canary {\n  int field;\n};\n\nvoid canary_run(void) {\n  helper();\n}\n",
    min_items: 2,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Cpp,
    path: "vorpal-selfcheck/canary.cpp",
    source: "void helper();\n\nclass Canary {\npublic:\n  int field;\n};\n\nvoid canary_run() {\n  helper();\n}\n",
    min_items: 2,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Java,
    path: "vorpal-selfcheck/canary.java",
    source: "import canary.Helper;\n\nclass Canary {\n  void run() {\n    helper();\n  }\n}\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::CSharp,
    path: "vorpal-selfcheck/canary.cs",
    source: "using Canary.Dep;\n\nclass Canary {\n  void Run() {\n    Helper();\n  }\n}\n",
    min_items: 1,
    // The C# reference spec captures the invocation; `using` directives are not import refs.
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Kotlin,
    path: "vorpal-selfcheck/canary.kt",
    source: "import canary.helper\n\nclass Canary\n\nfun run() {\n  helper()\n}\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Swift,
    path: "vorpal-selfcheck/canary.swift",
    source: "import Foundation\n\nstruct Canary {}\n\nfunc run() {\n  helper()\n}\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Ruby,
    path: "vorpal-selfcheck/canary.rb",
    source: "require \"canary\"\n\nmodule CanaryMod\n  class Canary\n    def run\n      helper()\n    end\n  end\nend\n",
    min_items: 3,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Php,
    path: "vorpal-selfcheck/canary.php",
    source: "<?php\nuse Canary\\Helper;\n\nclass Canary {\n  function run() {\n    helper();\n  }\n}\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Dart,
    path: "vorpal-selfcheck/canary.dart",
    source: "import 'dep.dart';\n\nclass Canary {}\n\nvoid run() {\n  helper();\n}\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Scala,
    path: "vorpal-selfcheck/canary.scala",
    source: "import canary.helper\n\nclass Canary {\n  def run(): Unit = helper()\n}\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Lua,
    path: "vorpal-selfcheck/canary.lua",
    source: "local dep = require(\"dep\")\n\nfunction canary()\n  helper()\nend\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Bash,
    path: "vorpal-selfcheck/canary.sh",
    source: "canary() {\n  helper\n}\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Elixir,
    path: "vorpal-selfcheck/canary.ex",
    source: "defmodule Canary do\n  import Helper\n\n  def run do\n    helper()\n  end\nend\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Haskell,
    path: "vorpal-selfcheck/canary.hs",
    source: "module Canary where\n\nimport Helper\n\ncanary :: Int -> Int\ncanary x = helper x\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Solidity,
    path: "vorpal-selfcheck/canary.sol",
    source: "contract Canary {\n  function run() public {\n    helper();\n  }\n}\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Nix,
    path: "vorpal-selfcheck/canary.nix",
    source: "{ helper }:\n{\n  out = helper \"x\";\n}\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Hcl,
    path: "vorpal-selfcheck/canary.tf",
    source: "resource \"canary\" \"c\" {\n  value = helper(\"x\")\n}\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Css,
    path: "vorpal-selfcheck/canary.css",
    source: ".canary {\n  color: red;\n}\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Html,
    path: "vorpal-selfcheck/canary.html",
    source: "<html>\n<body>\n<div id=\"canary\"></div>\n</body>\n</html>\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Json,
    path: "vorpal-selfcheck/canary.json",
    source: "{\n  \"canary\": 1\n}\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Markdown,
    path: "vorpal-selfcheck/canary.md",
    source: "# Canary\n\nBody.\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Yaml,
    path: "vorpal-selfcheck/canary.yml",
    source: "canary: 1\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Dockerfile,
    path: "vorpal-selfcheck/Dockerfile",
    source: "FROM alpine:3\nARG VERSION=1\nENV KEY=value\n",
    min_items: 3,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Make,
    path: "vorpal-selfcheck/Makefile",
    source: "VAR := 1\n\nall: dep\n\techo hi\n",
    min_items: 2,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::CMake,
    path: "vorpal-selfcheck/CMakeLists.txt",
    source: "function(canary_fn arg)\nendfunction()\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Ini,
    path: "vorpal-selfcheck/canary.ini",
    source: "top = 1\n\n[section]\nkey = value\n",
    min_items: 2,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Xml,
    path: "vorpal-selfcheck/canary.xml",
    source: "<root><child attr=\"1\"/></root>\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Proto,
    path: "vorpal-selfcheck/canary.proto",
    source: "syntax = \"proto3\";\nmessage Canary {\n  string name = 1;\n}\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::GraphQL,
    path: "vorpal-selfcheck/canary.graphql",
    source: "type Canary {\n  id: ID\n}\n\nenum Kind {\n  A\n}\n",
    min_items: 2,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Sql,
    path: "vorpal-selfcheck/canary.sql",
    source: "CREATE TABLE canary (id INT);\nSELECT count(id) FROM canary;\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::ObjectiveC,
    path: "vorpal-selfcheck/canary.m",
    source: "#include \"dep.h\"\n\n@interface Canary : Base\n@end\n\n@implementation Canary\n- (void)run { helper(); }\n@end\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Perl,
    path: "vorpal-selfcheck/canary.pl",
    source: "use Canary::Dep;\n\nsub canary {\n  helper();\n}\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Zig,
    path: "vorpal-selfcheck/canary.zig",
    source: "const std = @import(\"std\");\n\nfn canary() void {\n    helper();\n}\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Erlang,
    path: "vorpal-selfcheck/canary.erl",
    source: "-module(canary).\n-behaviour(gen_server).\n\ncanary() ->\n    helper().\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::OCaml,
    path: "vorpal-selfcheck/canary.ml",
    source: "open Dep\n\nmodule CanaryMod = struct\n  let canary x = helper x\nend\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::R,
    path: "vorpal-selfcheck/canary.R",
    source: "library(dep)\n\ncanary <- function(x) {\n  helper(x)\n}\n",
    min_items: 1,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::Julia,
    path: "vorpal-selfcheck/canary.jl",
    source: "module CanaryMod\nusing Dep\n\nfunction canary(x)\n    helper(x)\nend\nend\n",
    min_items: 2,
    min_refs: 2,
  },
  Canary {
    lang: SupportLang::PowerShell,
    path: "vorpal-selfcheck/canary.ps1",
    source: "function Invoke-Canary {\n  Write-Host \"hi\"\n}\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Vue,
    path: "vorpal-selfcheck/canary.vue",
    source: "<template><div/></template>\n<script>\nfunction canary() { helper() }\n</script>\n",
    min_items: 2,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Svelte,
    path: "vorpal-selfcheck/canary.svelte",
    source: "<script>\nfunction canary() { helper() }\n</script>\n<div/>\n",
    min_items: 2,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::Astro,
    path: "vorpal-selfcheck/canary.astro",
    source: "---\nfunction canary() { helper() }\n---\n<div/>\n",
    min_items: 1,
    min_refs: 1,
  },
  Canary {
    lang: SupportLang::JsDoc,
    path: "vorpal-selfcheck/canary.jsdoc",
    // The jsdoc grammar parses comment CONTENT (injection ranges exclude the /** */ fence).
    source: "@param {number} x\n",
    min_items: 1,
    min_refs: 0,
  },
  Canary {
    lang: SupportLang::Toml,
    path: "vorpal-selfcheck/canary.toml",
    source: "top = 1\n\n[package]\nname = \"canary\"\n",
    // Top-level items only (the [package] member pair nests inside the table item).
    min_items: 2,
    min_refs: 0,
  },
];

/// Run every canary through `extractor` and report all shortfalls at once.
///
/// An `Err` means this binary's compiled-in extraction machinery cannot produce what it is
/// contractually able to produce — indexing with it would seal silently gutted generations
/// and poison the product bank. Nothing about the corpus being indexed can cause this.
pub fn verify_extraction(extractor: &OutlineExtractor) -> Result<(), String> {
  let mut broken: Vec<String> = Vec::new();
  for canary in CANARIES {
    // A slim build legitimately lacks some grammars; its selfcheck covers what it ships.
    if !canary.lang.is_enabled() {
      continue;
    }
    if let Err(shortfall) = check_canary(extractor, canary) {
      broken.push(shortfall);
    }
  }
  failure_message(broken)
}

/// Extract one canary and compare against its floors.
fn check_canary(extractor: &OutlineExtractor, canary: &Canary) -> Result<(), String> {
  let product = extractor.extract_product(canary.path, canary.source);
  let (items, refs) = product
    .as_ref()
    .map(|p| (p.items.len(), p.refs.len()))
    .unwrap_or((0, 0));
  if items < canary.min_items || refs < canary.min_refs {
    return Err(format!(
      "{} (items {items}, expected ≥{}; refs {refs}, expected ≥{})",
      canary.lang, canary.min_items, canary.min_refs
    ));
  }
  Ok(())
}

fn failure_message(broken: Vec<String>) -> Result<(), String> {
  if broken.is_empty() {
    return Ok(());
  }
  Err(format!(
    "extraction self-check failed for {}: {}. This binary's compiled-in grammars, outline \
     rules, and reference specs are inconsistent (a stale or mid-refactor build?) — indexing \
     with it would silently produce an incomplete knowledge graph. Rebuild from a clean tree. \
     VORPAL_NO_SELFCHECK=1 bypasses this check (unsafe; the damage it prevents is silent).",
    if broken.len() == 1 {
      "1 language".to_string()
    } else {
      format!("{} languages", broken.len())
    },
    broken.join("; ")
  ))
}

/// [`verify_extraction`] restricted to the languages a manifest actually contains, with
/// per-language verdicts memoized process-wide.
///
/// The threat model is per-language: a gutted extractor for a language with zero files in
/// this tree can poison nothing in this build's output or the product bank. Checking only
/// present languages is therefore exactly as protective for THIS build — and it is what
/// lets the lazy per-language rule compilation pay off (the full-table check compiled all
/// 49 languages' rules on every cold index of a two-language repo; the ledger measured
/// that at ~160 K allocations). A later build that adds a language checks it then, once.
/// Honors `VORPAL_NO_SELFCHECK=1` with the same warning as the full check.
pub fn verify_extraction_for_manifest(
  extractor: &OutlineExtractor,
  entries: &[crate::FileStat],
) -> Result<(), String> {
  if std::env::var_os("VORPAL_NO_SELFCHECK").is_some_and(|v| v == "1") {
    eprintln!(
      "warning: VORPAL_NO_SELFCHECK=1 — skipping the extraction self-check; a broken binary \
       will index silently"
    );
    return Ok(());
  }
  // Probed, never iterated — hash order is never observed.
  let present: std::collections::HashSet<SupportLang> = entries
    .iter()
    .filter_map(
      |entry| match vorpal_lang_registry::from_path(std::path::Path::new(&entry.path)) {
        Some(vorpal_lang_registry::SgLang::Builtin(lang)) => Some(lang),
        _ => None,
      },
    )
    .collect();
  static VERDICTS: OnceLock<std::sync::Mutex<std::collections::HashMap<SupportLang, Result<(), String>>>> =
    OnceLock::new();
  let verdicts = VERDICTS.get_or_init(Default::default);
  let mut broken: Vec<String> = Vec::new();
  for canary in CANARIES {
    if !canary.lang.is_enabled() || !present.contains(&canary.lang) {
      continue;
    }
    let cached = verdicts.lock().unwrap().get(&canary.lang).cloned();
    let verdict = match cached {
      Some(verdict) => verdict,
      None => {
        let verdict = check_canary(extractor, canary);
        verdicts
          .lock()
          .unwrap()
          .insert(canary.lang, verdict.clone());
        verdict
      }
    };
    if let Err(shortfall) = verdict {
      broken.push(shortfall);
    }
  }
  failure_message(broken)
}

/// [`verify_extraction`] for the default (built-in rules) extractor, cached process-wide.
///
/// The verdict is a pure function of the binary, so one check covers every build in this
/// process (the MCP daemon and embedded hosts pay it once). `VORPAL_NO_SELFCHECK=1` skips it
/// with a warning — an escape hatch for triage, never for production indexing.
pub fn verify_default_extraction(extractor: &OutlineExtractor) -> Result<(), String> {
  if std::env::var_os("VORPAL_NO_SELFCHECK").is_some_and(|v| v == "1") {
    eprintln!(
      "warning: VORPAL_NO_SELFCHECK=1 — skipping the extraction self-check; a broken binary \
       will index silently"
    );
    return Ok(());
  }
  static VERDICT: OnceLock<Result<(), String>> = OnceLock::new();
  VERDICT.get_or_init(|| verify_extraction(extractor)).clone()
}

/// The dynamic-language counterpart of the builtin canary gate (F-M4): each configured canary
/// extracts under the *environment's* extractor and must reach its floors, or the build refuses
/// exactly like a gutted builtin would. Not memoized — the verdict depends on the environment,
/// not just the binary. Honors `VORPAL_NO_SELFCHECK=1` with the same warning.
pub fn verify_env_extraction(
  extractor: &OutlineExtractor,
  canaries: &[crate::DynamicCanary],
) -> Result<(), String> {
  if canaries.is_empty() {
    return Ok(());
  }
  if std::env::var_os("VORPAL_NO_SELFCHECK").is_some_and(|v| v == "1") {
    eprintln!(
      "warning: VORPAL_NO_SELFCHECK=1 — skipping the dynamic-language extraction self-check; a \
       broken grammar or spec will index silently"
    );
    return Ok(());
  }
  for canary in canaries {
    let Some(product) = extractor.extract_product(&canary.path, &canary.source) else {
      return Err(format!(
        "extraction self-check failed for dynamic language '{}': canary '{}' produced no \
         product — the language is not extractable in this environment (missing rules/spec, or \
         the extension is not registered)",
        canary.lang, canary.path
      ));
    };
    if product.items.len() < canary.min_items {
      return Err(format!(
        "extraction self-check failed for dynamic language '{}': canary '{}' yielded {} outline \
         item(s), expected at least {} — grammar/rules mismatch",
        canary.lang,
        canary.path,
        product.items.len(),
        canary.min_items
      ));
    }
    if product.refs.len() < canary.min_refs {
      return Err(format!(
        "extraction self-check failed for dynamic language '{}': canary '{}' yielded {} \
         reference(s), expected at least {} — ref spec mismatch",
        canary.lang,
        canary.path,
        product.refs.len(),
        canary.min_refs
      ));
    }
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Every canary extracts at least its floor on this build — the check any healthy binary
  /// must pass, and the CI tripwire for a grammar bump or rule edit that guts a language.
  #[test]
  fn canaries_extract_on_this_build() {
    let extractor = OutlineExtractor::new().expect("default rules compile");
    if let Err(err) = verify_extraction(&extractor) {
      panic!("{err}");
    }
  }

  /// The check actually rejects a gutted binary: an extractor holding zero compiled rules is
  /// exactly the observed failure state (file nodes only, definitions silently gone), and it
  /// must fail the self-check rather than index.
  #[test]
  fn gutted_extraction_is_rejected() {
    // One lone Rust rule: every other language extracts nothing — the observed failure shape.
    let extractor = OutlineExtractor::from_rules(
      "id: canary-rust-struct\nlanguage: Rust\nrole: item\nsymbolType: struct\nrule:\n  pattern: 'struct $NAME { $$$BODY }'\nname: $NAME\n",
    )
    .expect("single-rule set compiles");
    let err = verify_extraction(&extractor).expect_err("gutted rules must fail the self-check");
    assert!(
      err.contains("extraction self-check failed"),
      "unexpected message: {err}"
    );
  }

  /// Diagnostic inventory: exact per-language counts, for updating the table deliberately.
  /// Run with `--ignored --nocapture`.
  #[test]
  #[ignore = "diagnostic: prints per-canary extraction counts"]
  fn probe_canary_counts() {
    let extractor = OutlineExtractor::new().expect("default rules compile");
    for canary in CANARIES {
      let product = extractor.extract_product(canary.path, canary.source);
      let (items, refs) = product
        .as_ref()
        .map(|p| (p.items.len(), p.refs.len()))
        .unwrap_or((0, 0));
      println!(
        "{:<12} items {items:>2} (min {}), refs {refs:>2} (min {})",
        canary.lang.to_string(),
        canary.min_items,
        canary.min_refs
      );
    }
  }

  /// The table stays in lockstep with the languages the extractor actually serves: every
  /// language with a reference spec must have a canary that demands at least one reference,
  /// and every canary language must be handled at all.
  #[test]
  fn canary_table_covers_every_extractable_language() {
    let extractor = OutlineExtractor::new().expect("default rules compile");
    for &lang in SupportLang::all_langs() {
      // all_langs() is the ENABLED set, so this coverage check matches what selfcheck runs.
      let canary = CANARIES.iter().find(|c| c.lang == lang);
      let has_ref_spec = crate::references::ref_spec(vorpal_lang_registry::SgLang::from(lang)).is_some();
      match canary {
        Some(canary) => {
          assert!(
            !has_ref_spec || canary.min_refs > 0,
            "{lang} has a reference spec but its canary demands no references"
          );
          assert!(
            extractor.handles(canary.path),
            "{lang} canary path {} is not handled — extension routing broke",
            canary.path
          );
        }
        None => {
          assert!(
            !has_ref_spec,
            "{lang} has a reference spec but no self-check canary"
          );
        }
      }
    }
  }
}
