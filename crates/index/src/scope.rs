//! Scope: the caller's working radius — directory or file prefixes to stay inside
//! (`within`), prefixes to leave out (`except`), and row facets (path class, language,
//! symbol kind, visibility, files changed since a git ref).
//!
//! A scope is a VIEW over an answer, never a change to the graph or to traversal: rows
//! whose defining file lies outside it are dropped from the page and counted, so a
//! complete answer stays complete as a number (`outsideScope`) instead of as rows an agent
//! feels obliged to visit. Traversals still pass through out-of-scope nodes — an in-scope
//! caller two hops away through an out-of-scope one is still reported, with its `via`.
//!
//! Entries are spelled the way a person types them (`fs/`, `drivers/net`, `mm/slab.c`, or
//! an absolute path) and resolved once against the index's source root, because node paths
//! are absolute and canonical. Matching is segment-exact: `fs` admits `fs/read_write.c` and
//! never `fsnotify/…`; a file entry admits exactly that file.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};

use regex::Regex;
use serde::Serialize;
use vorpal_kg::{Kg, NodeId};

/// Compiled path glob (strictly iterative compilation, zero runtime recursion).
#[derive(Clone, Debug)]
struct CompiledGlob {
  raw: String,
  re: Regex,
}

impl PartialEq for CompiledGlob {
  fn eq(&self, other: &Self) -> bool {
    self.raw == other.raw
  }
}

impl Eq for CompiledGlob {}

/// Whether an entry uses glob metacharacters (`*`, `?`, `{`) rather than naming a literal path.
fn is_glob_entry(entry: &str) -> bool {
  entry.contains('*') || entry.contains('?') || (entry.contains('{') && entry.contains('}'))
}

/// Compile a git/shell-style path glob (`**`, `*`, `?`, `{a,b}`) into an anchored `Regex`
/// using a strictly iterative linear scan (zero recursion).
/// - `**/` matches zero or more directory segments.
/// - `**` matches any characters including `/`.
/// - `*` matches any non-`/` characters.
/// - `?` matches any single non-`/` character.
/// - `{a,b}` matches either literal branch (non-nested).
fn compile_glob(entry: &str, root: Option<&Path>) -> Result<CompiledGlob, String> {
  let normalized = entry.trim().replace('\\', "/");
  let full_pattern = if normalized.starts_with('/') || normalized.starts_with("**/") {
    normalized.clone()
  } else if let Some(root) = root {
    let mut r = root.to_string_lossy().replace('\\', "/");
    while r.len() > 1 && r.ends_with('/') {
      r.pop();
    }
    format!("{r}/{normalized}")
  } else {
    format!("**/{normalized}")
  };

  let chars: Vec<char> = full_pattern.chars().collect();
  let mut rx = String::with_capacity(full_pattern.len() * 2 + 4);
  rx.push('^');
  let mut i = 0usize;
  while i < chars.len() {
    match chars[i] {
      '*' => {
        if i + 1 < chars.len() && chars[i + 1] == '*' {
          if i + 2 < chars.len() && chars[i + 2] == '/' {
            rx.push_str("(?:.*/)?");
            i += 3;
          } else {
            rx.push_str(".*");
            i += 2;
          }
        } else {
          rx.push_str("[^/]*");
          i += 1;
        }
      }
      '?' => {
        rx.push_str("[^/]");
        i += 1;
      }
      '{' => {
        if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '}') {
          let end = i + 1 + rel_end;
          let inner: String = chars[i + 1..end].iter().collect();
          rx.push_str("(?:");
          for (idx, branch) in inner.split(',').enumerate() {
            if idx > 0 {
              rx.push('|');
            }
            rx.push_str(&regex::escape(branch));
          }
          rx.push(')');
          i = end + 1;
        } else {
          rx.push_str("\\{");
          i += 1;
        }
      }
      c => {
        let mut buf = [0u8; 4];
        rx.push_str(&regex::escape(c.encode_utf8(&mut buf)));
        i += 1;
      }
    }
  }
  rx.push('$');
  let re = Regex::new(&rx).map_err(|e| format!("invalid glob pattern '{entry}': {e}"))?;
  Ok(CompiledGlob { raw: full_pattern, re })
}

/// A resolved scope: the entries as given (echoed back on every scoped answer) and the
/// absolute prefixes they resolve to, trailing slashes removed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PathScope {
  pub within: Vec<String>,
  #[serde(skip_serializing_if = "Vec::is_empty", default)]
  pub except: Vec<String>,
  /// Path classes admitted (`source`, `test`, `vendored`, `generated`); empty = all.
  #[serde(skip_serializing_if = "Vec::is_empty", default)]
  pub classes: Vec<String>,
  /// Path classes explicitly excluded (e.g. `["test", "generated", "vendored"]`).
  #[serde(rename = "excludeClasses", skip_serializing_if = "Vec::is_empty", default)]
  pub exclude_classes: Vec<String>,
  #[serde(skip_serializing_if = "Option::is_none", default)]
  pub kind: Option<String>,
  #[serde(skip_serializing_if = "Vec::is_empty", default)]
  pub kinds: Vec<String>,
  #[serde(rename = "exceptKinds", skip_serializing_if = "Vec::is_empty", default)]
  pub except_kinds: Vec<String>,
  #[serde(skip_serializing_if = "Option::is_none", default)]
  pub lang: Option<String>,
  #[serde(skip_serializing_if = "Vec::is_empty", default)]
  pub langs: Vec<String>,
  #[serde(skip_serializing_if = "Option::is_none", default)]
  pub exported: Option<bool>,
  /// A git ref (or `"worktree"`): only files changed since it.
  #[serde(rename = "changedSince", skip_serializing_if = "Option::is_none", default)]
  pub changed_since: Option<String>,
  /// How many files `changed_since` resolved to.
  #[serde(rename = "changedFiles", skip_serializing_if = "Option::is_none", default)]
  pub changed_files: Option<usize>,
  #[serde(skip)]
  prefixes: Vec<String>,
  #[serde(skip)]
  excludes: Vec<String>,
  #[serde(skip)]
  include_globs: Vec<CompiledGlob>,
  #[serde(skip)]
  exclude_globs: Vec<CompiledGlob>,
  /// Anchor-relative entries (`@file`, `@dir`, `@package`) in `within`, not yet bound.
  #[serde(skip)]
  deferred: Vec<String>,
  /// Anchor-relative entries (`@file`, `@dir`, `@package`) in `except`, not yet bound.
  #[serde(skip)]
  deferred_except: Vec<String>,
  #[serde(skip)]
  class_set: Vec<crate::PathClass>,
  #[serde(skip)]
  exclude_class_set: Vec<crate::PathClass>,
  #[serde(skip)]
  kind_set: Vec<vorpal_kg::SymbolKind>,
  #[serde(skip)]
  except_kind_set: Vec<vorpal_kg::SymbolKind>,
  #[serde(skip)]
  lang_set: Vec<String>,
  /// Absolute paths changed since `changed_since`, sorted for binary search.
  #[serde(skip)]
  changed: Option<Vec<String>>,
  /// Optional canonical source-root prefix so `path_class` evaluates tree-relative paths
  /// and never misclassifies repos checked out under ancestor `test/`/`vendor/` directories.
  #[serde(skip)]
  root_prefix: Option<String>,
  /// Optional immutable ceiling scope intersected with this scope (`self.intersect(other)`).
  /// Evaluated iteratively (zero recursion) in `admits` / `admits_node`.
  #[serde(skip)]
  ceiling: Option<Box<PathScope>>,
}

/// `(entries as spelled, absolute prefixes, compiled globs, deferred anchor-relative entries)`.
type ResolvedEntries = (Vec<String>, Vec<String>, Vec<CompiledGlob>, Vec<String>);

/// A scope as a caller states it, before resolution against a source root.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScopeSpec {
  pub within: Vec<String>,
  pub except: Vec<String>,
  pub classes: Vec<String>,
  pub exclude_classes: Vec<String>,
  pub kind: Option<String>,
  pub kinds: Vec<String>,
  pub except_kinds: Vec<String>,
  pub lang: Option<String>,
  pub langs: Vec<String>,
  pub exported: Option<bool>,
  pub changed_since: Option<String>,
}

impl ScopeSpec {
  pub fn is_empty(&self) -> bool {
    self.within.is_empty()
      && self.except.is_empty()
      && self.classes.is_empty()
      && self.exclude_classes.is_empty()
      && self.kind.is_none()
      && self.kinds.is_empty()
      && self.except_kinds.is_empty()
      && self.lang.is_none()
      && self.langs.is_empty()
      && self.exported.is_none()
      && self.changed_since.is_none()
  }
}

/// Manifest files that mark a package boundary for `@package`, nearest first walking up
/// from the anchor's directory. Kernel-style trees mark every subsystem with a Makefile
/// or Kbuild, so `@package` there is the subsystem directory.
const PACKAGE_MANIFESTS: &[&str] = &[
  "Cargo.toml",
  "package.json",
  "go.mod",
  "pyproject.toml",
  "setup.py",
  "pom.xml",
  "build.gradle",
  "build.gradle.kts",
  "CMakeLists.txt",
  "Kbuild",
  "Makefile",
];

fn parse_class(text: &str) -> Result<crate::PathClass, String> {
  match text.trim().to_ascii_lowercase().as_str() {
    "source" => Ok(crate::PathClass::Source),
    "test" | "tests" => Ok(crate::PathClass::Test),
    "vendored" | "vendor" => Ok(crate::PathClass::Vendored),
    "generated" => Ok(crate::PathClass::Generated),
    other => Err(format!("unknown path class '{other}' (source, test, vendored, generated)")),
  }
}

impl PathScope {
  /// Resolve `entries` against `root` (the index's source root, canonical). A relative
  /// entry needs a root, and every entry must name a directory or file that exists —
  /// otherwise it is an error naming the entry, never a silent empty answer later. Paths
  /// are canonicalized because the build canonicalizes its root (`/tmp/...` must meet
  /// `/private/tmp/...`).
  pub fn resolve(entries: &[String], root: Option<&Path>) -> Result<Self, String> {
    Self::from_spec(
      &ScopeSpec {
        within: entries.to_vec(),
        ..ScopeSpec::default()
      },
      root,
      None,
    )
  }

  /// Resolve one entry list to absolute prefixes, compiled globs, and deferred
  /// anchor-relative entries (`@file`, `@dir`, `@package`).
  fn resolve_entries(
    entries: &[String],
    root: Option<&Path>,
    anchor: Option<&str>,
    what: &str,
  ) -> Result<ResolvedEntries, String> {
    let mut prefixes = Vec::with_capacity(entries.len());
    let mut globs = Vec::new();
    let mut spelled_entries = Vec::with_capacity(entries.len());
    let mut deferred = Vec::new();
    for raw in entries {
      let entry = raw.trim();
      if entry.is_empty() {
        return Err(format!("{what} entry is empty"));
      }
      if is_glob_entry(entry) {
        let compiled = compile_glob(entry, root)?;
        if !globs.contains(&compiled) {
          globs.push(compiled);
          spelled_entries.push(entry.to_string());
        }
        continue;
      }
      let lexical: PathBuf = if let Some(relative) = entry.strip_prefix('@') {
        if !matches!(relative, "file" | "dir" | "package") {
          return Err(format!(
            "unknown anchor-relative scope entry '@{relative}' (one of: @file, @dir, @package)"
          ));
        }
        let Some(anchor) = anchor else {
          deferred.push(entry.to_string());
          continue;
        };
        let file = Path::new(anchor);
        let dir = file.parent().unwrap_or(file);
        match relative {
          "file" => file.to_path_buf(),
          "dir" => dir.to_path_buf(),
          "package" => package_root(dir, root).ok_or_else(|| {
            format!("scope entry '@package': no package manifest above {}", dir.display())
          })?,
          _ => unreachable!(),
        }
      } else if Path::new(entry).is_absolute() {
        PathBuf::from(entry)
      } else {
        let Some(root) = root else {
          return Err(format!(
            "{what} entry '{entry}' is relative and this index has no source root — pass an \
             absolute path"
          ));
        };
        root.join(entry)
      };
      let resolved = lexical.canonicalize().map_err(|_| match root {
        Some(root) if !Path::new(entry).is_absolute() => {
          format!("{what} entry '{entry}' names nothing under {}", root.display())
        }
        _ => format!("{what} entry '{entry}' names nothing"),
      })?;
      let mut spelled = resolved.to_string_lossy().into_owned();
      while spelled.len() > 1 && spelled.ends_with('/') {
        spelled.pop();
      }
      if !prefixes.contains(&spelled) {
        prefixes.push(spelled);
        spelled_entries.push(entry.to_string());
      }
    }
    Ok((spelled_entries, prefixes, globs, deferred))
  }

  /// Resolve a full spec against `root`, binding anchor-relative entries to `anchor`
  /// (a symbol's defining file) when given. Facets are validated here so a typo is an
  /// error at the call that made it. `changed_since` runs git once, now.
  pub fn from_spec(spec: &ScopeSpec, root: Option<&Path>, anchor: Option<&str>) -> Result<Self, String> {
    let root = root.map(|r| r.canonicalize().unwrap_or_else(|_| r.to_path_buf()));
    let (within, prefixes, include_globs, deferred) =
      Self::resolve_entries(&spec.within, root.as_deref(), anchor, "scope")?;
    let (except, excludes, exclude_globs, deferred_except) =
      Self::resolve_entries(&spec.except, root.as_deref(), anchor, "except")?;
    let class_set = spec.classes.iter().map(|c| parse_class(c)).collect::<Result<Vec<_>, _>>()?;
    let exclude_class_set = spec
      .exclude_classes
      .iter()
      .map(|c| parse_class(c))
      .collect::<Result<Vec<_>, _>>()?;
    let mut kind_set: Vec<vorpal_kg::SymbolKind> = Vec::new();
    for text in spec.kind.iter().chain(spec.kinds.iter()) {
      let parsed =
        vorpal_kg::SymbolKind::parse(text).ok_or_else(|| format!("unknown symbol kind '{text}'"))?;
      if !kind_set.contains(&parsed) {
        kind_set.push(parsed);
      }
    }
    let mut except_kind_set: Vec<vorpal_kg::SymbolKind> = Vec::new();
    for text in &spec.except_kinds {
      let parsed =
        vorpal_kg::SymbolKind::parse(text).ok_or_else(|| format!("unknown symbol kind '{text}'"))?;
      if !except_kind_set.contains(&parsed) {
        except_kind_set.push(parsed);
      }
    }
    let mut lang_set: Vec<String> = Vec::new();
    for text in spec.lang.iter().chain(spec.langs.iter()) {
      let parsed =
        vorpal_ingest::canonical_language(text).ok_or_else(|| format!("unknown language '{text}'"))?;
      if !lang_set.contains(&parsed) {
        lang_set.push(parsed);
      }
    }
    let (changed, changed_files) = match spec.changed_since.as_deref() {
      Some(reference) => {
        let Some(root) = &root else {
          return Err("changed_since needs a source root (a default-layout index)".to_string());
        };
        let since = (reference != "worktree").then_some(reference);
        let mut paths: Vec<String> = Vec::new();
        for rel in crate::impact::changed_paths(root, since)? {
          let abs = root.join(rel.trim_end_matches('/'));
          if abs.is_dir() {
            push_files_under(&abs, &mut paths);
          } else {
            paths.push(abs.to_string_lossy().into_owned());
          }
        }
        paths.sort();
        paths.dedup();
        let count = paths.len();
        (Some(paths), Some(count))
      }
      None => (None, None),
    };
    Ok(Self {
      within,
      except,
      classes: spec.classes.clone(),
      exclude_classes: spec.exclude_classes.clone(),
      kind: spec.kind.clone(),
      kinds: spec.kinds.clone(),
      except_kinds: spec.except_kinds.clone(),
      lang: spec.lang.clone(),
      langs: spec.langs.clone(),
      exported: spec.exported,
      changed_since: spec.changed_since.clone(),
      changed_files,
      prefixes,
      excludes,
      include_globs,
      exclude_globs,
      deferred,
      deferred_except,
      class_set,
      exclude_class_set,
      kind_set,
      except_kind_set,
      lang_set,
      changed,
      root_prefix: root.as_ref().map(|r| r.to_string_lossy().into_owned()),
      ceiling: None,
    })
  }

  /// The spec this scope was resolved from (for re-binding to a new anchor).
  pub fn spec(&self) -> ScopeSpec {
    ScopeSpec {
      within: self.within.iter().cloned().chain(self.deferred.iter().cloned()).collect(),
      except: self
        .except
        .iter()
        .cloned()
        .chain(self.deferred_except.iter().cloned())
        .collect(),
      classes: self.classes.clone(),
      exclude_classes: self.exclude_classes.clone(),
      kind: self.kind.clone(),
      kinds: self.kinds.clone(),
      except_kinds: self.except_kinds.clone(),
      lang: self.lang.clone(),
      langs: self.langs.clone(),
      exported: self.exported,
      changed_since: self.changed_since.clone(),
    }
  }

  /// Anchor-relative entries still waiting for a symbol (`@file`, `@dir`, `@package`),
  /// across both `within` and `except`.
  pub fn deferred(&self) -> Vec<String> {
    self
      .deferred
      .iter()
      .cloned()
      .chain(self.deferred_except.iter().cloned())
      .collect()
  }

  /// Whether any anchor-relative entries (`@file`, `@dir`, `@package`) are still unbound
  /// in this scope or its intersected ceiling. Strictly iterative (zero recursion).
  pub fn has_deferred(&self) -> bool {
    let mut cur = Some(self);
    while let Some(s) = cur {
      if !s.deferred.is_empty() || !s.deferred_except.is_empty() {
        return true;
      }
      cur = s.ceiling.as_deref();
    }
    false
  }

  /// Bind any deferred entries (`within` or `except`) to `anchor`, preserving every other
  /// facet and any intersected ceiling. Strictly iterative (zero recursion).
  pub fn bind(&self, root: Option<&Path>, anchor: &str) -> Result<Self, String> {
    if !self.has_deferred() {
      return Ok(self.clone());
    }
    // Collect the chain `[outermost .. innermost]` iteratively, bind each layer, and re-wrap.
    let mut chain: Vec<&PathScope> = Vec::new();
    let mut cur = Some(self);
    while let Some(s) = cur {
      chain.push(s);
      cur = s.ceiling.as_deref();
    }
    let mut built: Option<PathScope> = None;
    for s in chain.into_iter().rev() {
      let mut bound = if s.deferred.is_empty() && s.deferred_except.is_empty() {
        let mut copy = s.clone();
        copy.ceiling = None;
        copy
      } else {
        let mut b = Self::from_spec(&s.spec(), root, Some(anchor))?;
        if b.root_prefix.is_none() {
          b.root_prefix = s.root_prefix.clone();
        }
        b.changed = s.changed.clone();
        b.changed_files = s.changed_files;
        b
      };
      bound.ceiling = built.map(Box::new);
      built = Some(bound);
    }
    Ok(built.unwrap_or_default())
  }

  /// Monotonic scope narrowing (`self ∩ other`): admits a path/node iff **BOTH** `self`
  /// (the ceiling) AND `other` (the narrower working scope) admit it. An agent working
  /// under a ceiling scope can only tighten its view, never widen or escape it.
  pub fn intersect(&self, other: &PathScope) -> PathScope {
    if self.is_empty() {
      return other.clone();
    }
    if other.is_empty() {
      return self.clone();
    }
    let mut narrowed = other.clone();
    // Attach `self` at the bottom of `narrowed`'s ceiling chain (strictly iterative).
    let mut tail = &mut narrowed.ceiling;
    loop {
      match tail {
        Some(inner) => tail = &mut inner.ceiling,
        slot @ None => {
          *slot = Some(Box::new(self.clone()));
          break;
        }
      }
    }
    narrowed
  }

  /// Facets the semantic tier cannot generate candidates for via prefix ranges alone
  /// (globs, class, language, changed set, kind, visibility). Strictly iterative.
  pub fn has_facets_beyond_prefixes(&self) -> bool {
    let mut cur = Some(self);
    while let Some(s) = cur {
      if !s.include_globs.is_empty()
        || !s.exclude_globs.is_empty()
        || !s.class_set.is_empty()
        || !s.exclude_class_set.is_empty()
        || !s.lang_set.is_empty()
        || s.changed.is_some()
        || !s.kind_set.is_empty()
        || !s.except_kind_set.is_empty()
        || s.exported.is_some()
      {
        return true;
      }
      cur = s.ceiling.as_deref();
    }
    false
  }

  /// Single-layer path admission (prefixes, excludes, globs, classes, langs, changed_since).
  fn admits_layer(&self, path: &str, fallback_root: &str) -> bool {
    if self.excludes.iter().any(|prefix| under(path, prefix)) {
      return false;
    }
    if self.exclude_globs.iter().any(|g| g.re.is_match(path)) {
      return false;
    }
    if !self.prefixes.is_empty() || !self.include_globs.is_empty() {
      let in_prefix = self.prefixes.iter().any(|prefix| under(path, prefix));
      let in_glob = !in_prefix && self.include_globs.iter().any(|g| g.re.is_match(path));
      if !in_prefix && !in_glob {
        return false;
      }
    }
    if !self.class_set.is_empty() || !self.exclude_class_set.is_empty() {
      let root = self.root_prefix.as_deref().unwrap_or(fallback_root);
      let cls = crate::path_class(crate::rel_path(path, root));
      if !self.class_set.is_empty() && !self.class_set.contains(&cls) {
        return false;
      }
      if self.exclude_class_set.contains(&cls) {
        return false;
      }
    }
    if !self.lang_set.is_empty() {
      let Some(lang) = vorpal_ingest::language_name_of(path) else {
        return false;
      };
      if !self.lang_set.iter().any(|allowed| allowed == &lang) {
        return false;
      }
    }
    if let Some(changed) = &self.changed
      && changed.binary_search_by(|p| p.as_str().cmp(path)).is_err()
    {
      return false;
    }
    true
  }

  /// Row admission for a node: all intersected layers' path facets plus kind and visibility.
  /// Strictly iterative (zero runtime recursion).
  pub fn admits_node(&self, path: &str, kind: vorpal_kg::SymbolKind, exported: bool) -> bool {
    self.admits_node_with_fallback_root(path, kind, exported, "")
  }

  /// [`PathScope::admits_node`] with a caller-supplied fallback tree root (`embed_root`) used
  /// for path-class classification when a scope layer was constructed without a source root
  /// (detached index). Strictly iterative (zero runtime recursion).
  pub fn admits_node_with_fallback_root(
    &self,
    path: &str,
    kind: vorpal_kg::SymbolKind,
    exported: bool,
    fallback_root: &str,
  ) -> bool {
    let mut cur = Some(self);
    while let Some(s) = cur {
      if !s.kind_set.is_empty() && !s.kind_set.contains(&kind) {
        return false;
      }
      if s.except_kind_set.contains(&kind) {
        return false;
      }
      if s.exported.is_some_and(|want| want != exported) {
        return false;
      }
      if !s.admits_layer(path, fallback_root) {
        return false;
      }
      cur = s.ceiling.as_deref();
    }
    true
  }

  /// [`PathScope::resolve`] with exclusions: rows under an `except` prefix are dropped even
  /// when an include admits them. An empty `entries` with excludes means "everything but".
  pub fn resolve_with_except(
    entries: &[String],
    except: &[String],
    root: Option<&Path>,
  ) -> Result<Self, String> {
    Self::from_spec(
      &ScopeSpec {
        within: entries.to_vec(),
        except: except.to_vec(),
        ..ScopeSpec::default()
      },
      root,
      None,
    )
  }

  /// The absolute prefixes this scope excludes.
  pub fn excludes(&self) -> &[String] {
    &self.excludes
  }

  /// Nothing set at all: admits everything (the unscoped view). A scope whose only
  /// entries are still deferred is NOT empty — it must be bound before use.
  /// Strictly iterative (zero recursion).
  pub fn is_empty(&self) -> bool {
    let mut cur = Some(self);
    while let Some(s) = cur {
      let layer_non_empty = !s.prefixes.is_empty()
        || !s.excludes.is_empty()
        || !s.include_globs.is_empty()
        || !s.exclude_globs.is_empty()
        || !s.deferred.is_empty()
        || !s.deferred_except.is_empty()
        || !s.class_set.is_empty()
        || !s.exclude_class_set.is_empty()
        || !s.lang_set.is_empty()
        || s.changed.is_some()
        || !s.kind_set.is_empty()
        || !s.except_kind_set.is_empty()
        || s.exported.is_some();
      if layer_non_empty {
        return false;
      }
      cur = s.ceiling.as_deref();
    }
    true
  }

  /// The absolute prefixes this scope resolved to.
  pub fn prefixes(&self) -> &[String] {
    &self.prefixes
  }

  /// File-level admission across this scope and every intersected ceiling layer.
  /// Strictly iterative (zero runtime recursion).
  pub fn admits(&self, path: &str) -> bool {
    self.admits_with_fallback_root(path, "")
  }

  /// [`PathScope::admits`] with a caller-supplied fallback tree root (`embed_root`) used for
  /// path-class classification when a scope layer was constructed without a source root
  /// (detached index). Strictly iterative (zero runtime recursion).
  pub fn admits_with_fallback_root(&self, path: &str, fallback_root: &str) -> bool {
    let mut cur = Some(self);
    while let Some(s) = cur {
      if !s.admits_layer(path, fallback_root) {
        return false;
      }
      cur = s.ceiling.as_deref();
    }
    true
  }

  /// Keep the rows the scope admits; return them with the count of rows it excluded.
  pub fn split<T>(&self, rows: Vec<T>, path_of: impl Fn(&T) -> &str) -> (Vec<T>, usize) {
    if self.is_empty() {
      return (rows, 0);
    }
    let before = rows.len();
    let kept: Vec<T> = rows.into_iter().filter(|row| self.admits(path_of(row))).collect();
    let outside = before - kept.len();
    (kept, outside)
  }
}

/// The dense node-id ranges a path scope covers in one generation, sorted and disjoint.
///
/// Dense ids are contiguous per file and files are path-sorted within each bucket (the
/// pack's canonical v2 order), so one directory prefix is at most one contiguous run of
/// ids per bucket — a handful of ranges for the whole scope, and an exact row count. The
/// semantic and body channels use these to generate candidates inside the scope instead
/// of overfetching repository-wide and filtering afterwards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScopeRanges {
  ranges: Vec<Range<u64>>,
  rows: u64,
}

impl ScopeRanges {
  fn from_ranges(mut ranges: Vec<Range<u64>>) -> Self {
    ranges.retain(|r| r.end > r.start);
    ranges.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for r in ranges {
      match merged.last_mut() {
        Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
        _ => merged.push(r),
      }
    }
    let rows = merged.iter().map(|r| r.end - r.start).sum();
    Self { ranges: merged, rows }
  }

  /// One contiguous id range (a calibration probe, or a whole-tier view).
  pub fn single(range: Range<u64>) -> Self {
    Self::from_ranges(vec![range])
  }

  /// Rows (dense ids) inside the scope — the population a candidate generator must cover.
  pub fn rows(&self) -> u64 {
    self.rows
  }

  pub fn ranges(&self) -> &[Range<u64>] {
    &self.ranges
  }

  pub fn is_empty(&self) -> bool {
    self.rows == 0
  }

  /// Membership by binary search over the sorted disjoint ranges.
  pub fn contains(&self, id: u64) -> bool {
    let i = self.ranges.partition_point(|r| r.end <= id);
    self.ranges.get(i).is_some_and(|r| r.start <= id)
  }
}

/// One generation's file table: each file's dense-id block, in a path-sorted order —
/// without holding a single path. Paths live in the graph's own columns; the table keeps
/// two `u64` and one `u32` per file and reads a path through the caller's `path_of`
/// closure only while merging and while binary-searching a prefix (a few dozen reads per
/// scope). Built once per generation by merging the per-bucket runs, which the pack
/// already keeps path-sorted; a run that turns out unsorted is sorted on its own first,
/// so the order is exact whatever the layout.
#[derive(Debug)]
pub struct FileTable {
  starts: Vec<u64>,
  ends: Vec<u64>,
  /// File indices sorted by path.
  order: Vec<u32>,
}

impl FileTable {
  pub fn build(kg: &Kg) -> Self {
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut runs: Vec<Range<usize>> = Vec::new();
    if let Some(files) = kg.file_starts() {
      starts.reserve(files.len());
      ends.reserve(files.len());
      for &(_, row_start, rows) in files {
        starts.push(row_start);
        ends.push(row_start + u64::from(rows));
      }
      if !starts.is_empty() {
        runs.push(0..starts.len());
      }
      let path_of = |file: u32| kg.node_path(NodeId::new(starts[file as usize])).unwrap_or("");
      return Self::from_runs(starts.clone(), ends, runs, path_of);
    }
    let file_tag = vorpal_kg::SymbolKind::File.tag();
    // File rows open blocks: the block of file `i` runs to the next file row, or to the
    // stripe's end (one stripe per bucket, one for a flat graph).
    let stripes: Vec<(Vec<u64>, u64)> = match kg.kind_tag_stripes() {
      Some(stripes) => stripes
        .into_iter()
        .map(|(base, tags)| {
          let rows: Vec<u64> = tags
            .iter()
            .enumerate()
            .filter(|(_, tag)| **tag == file_tag)
            .map(|(i, _)| base + i as u64)
            .collect();
          (rows, base + tags.len() as u64)
        })
        .collect(),
      None => {
        let count = kg.node_count() as u64;
        let rows: Vec<u64> = (0..count)
          .filter(|&id| kg.node_kind(NodeId::new(id)) == Some(vorpal_kg::SymbolKind::File))
          .collect();
        vec![(rows, count)]
      }
    };
    for (rows, stripe_end) in stripes {
      let run_start = starts.len();
      for (i, &row) in rows.iter().enumerate() {
        starts.push(row);
        ends.push(rows.get(i + 1).copied().unwrap_or(stripe_end));
      }
      if starts.len() > run_start {
        runs.push(run_start..starts.len());
      }
    }
    let path_of = |file: u32| kg.node(NodeId::new(starts[file as usize])).map_or("", |view| view.path);
    Self::from_runs(starts.clone(), ends, runs, path_of)
  }

  /// Assemble the table from dense-id blocks grouped in runs that are each expected to be
  /// path-sorted (verified; an unsorted run is sorted first), merged into one order.
  fn from_runs<'p>(
    starts: Vec<u64>,
    ends: Vec<u64>,
    runs: Vec<Range<usize>>,
    path_of: impl Fn(u32) -> &'p str,
  ) -> Self {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut sorted_runs: Vec<Vec<u32>> = runs
      .into_iter()
      .map(|run| {
        let mut files: Vec<u32> = (run.start as u32..run.end as u32).collect();
        if !files.windows(2).all(|w| path_of(w[0]) <= path_of(w[1])) {
          files.sort_by(|&a, &b| path_of(a).cmp(path_of(b)));
        }
        files
      })
      .collect();
    let mut order = Vec::with_capacity(starts.len());
    // k-way merge: heap of (path, run index, position in run).
    let mut heap: BinaryHeap<Reverse<(&'p str, usize, usize)>> = BinaryHeap::new();
    for (r, files) in sorted_runs.iter().enumerate() {
      if let Some(&first) = files.first() {
        heap.push(Reverse((path_of(first), r, 0)));
      }
    }
    while let Some(Reverse((_, r, pos))) = heap.pop() {
      let files = &sorted_runs[r];
      order.push(files[pos]);
      if let Some(&next) = files.get(pos + 1) {
        heap.push(Reverse((path_of(next), r, pos + 1)));
      }
    }
    sorted_runs.clear();
    Self { starts, ends, order }
  }

  /// A table from explicit rows — tests only (a real table comes from [`FileTable::build`]).
  #[cfg(test)]
  fn from_rows(rows: &[(&str, u64, u64)]) -> Self {
    let starts: Vec<u64> = rows.iter().map(|(_, s, _)| *s).collect();
    let ends: Vec<u64> = rows.iter().map(|(_, _, e)| *e).collect();
    let whole = 0..rows.len();
    Self::from_runs(starts, ends, vec![whole], |f| rows[f as usize].0)
  }

  pub fn file_count(&self) -> usize {
    self.starts.len()
  }

  /// The dense-id blocks of the files under one absolute prefix (segment-exact: the entry
  /// itself when it is a file, and everything below `prefix/`).
  fn runs_under<'p>(&self, path_of: &impl Fn(u32) -> &'p str, prefix: &str, out: &mut Vec<Range<u64>>) {
    let below = format!("{prefix}/");
    let past = format!("{prefix}0");
    let exact_lo = self.order.partition_point(|&f| path_of(f) < prefix);
    let exact_hi = self.order.partition_point(|&f| path_of(f) <= prefix);
    let lo = self.order.partition_point(|&f| path_of(f) < below.as_str());
    let hi = self.order.partition_point(|&f| path_of(f) < past.as_str());
    for i in (exact_lo..exact_hi).chain(lo..hi) {
      let file = self.order[i] as usize;
      out.push(self.starts[file]..self.ends[file]);
    }
  }

  /// Intersect two sorted disjoint `ScopeRanges` sets in linear time (strictly iterative).
  fn intersect_ranges(a: &ScopeRanges, b: &ScopeRanges) -> ScopeRanges {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.ranges.len() && j < b.ranges.len() {
      let ra = &a.ranges[i];
      let rb = &b.ranges[j];
      let start = ra.start.max(rb.start);
      let end = ra.end.min(rb.end);
      if start < end {
        out.push(start..end);
      }
      if ra.end < rb.end {
        i += 1;
      } else {
        j += 1;
      }
    }
    ScopeRanges::from_ranges(out)
  }

  /// Single-layer dense-id ranges for one `PathScope` layer.
  fn ranges_for_layer<'p>(&self, path_of: &impl Fn(u32) -> &'p str, scope: &PathScope) -> ScopeRanges {
    let mut include = Vec::new();
    if scope.prefixes().is_empty() || !scope.include_globs.is_empty() {
      // No include prefixes OR glob includes present: start from all files, then subtract literal excludes.
      for file in 0..self.starts.len() {
        include.push(self.starts[file]..self.ends[file]);
      }
    } else {
      for prefix in scope.prefixes() {
        self.runs_under(path_of, prefix, &mut include);
      }
    }
    let included = ScopeRanges::from_ranges(include);
    if scope.excludes().is_empty() {
      return included;
    }
    let mut exclude = Vec::new();
    for prefix in scope.excludes() {
      self.runs_under(path_of, prefix, &mut exclude);
    }
    let excluded = ScopeRanges::from_ranges(exclude);
    let mut out = Vec::new();
    for r in included.ranges() {
      let mut cursor = r.start;
      for x in excluded.ranges() {
        if x.end <= cursor {
          continue;
        }
        if x.start >= r.end {
          break;
        }
        if x.start > cursor {
          out.push(cursor..x.start);
        }
        cursor = cursor.max(x.end);
      }
      if cursor < r.end {
        out.push(cursor..r.end);
      }
    }
    ScopeRanges::from_ranges(out)
  }

  /// The ranges `scope` covers across this scope and every intersected ceiling layer
  /// (strictly iterative, zero recursion).
  pub fn ranges_for<'p>(&self, path_of: impl Fn(u32) -> &'p str, scope: &PathScope) -> ScopeRanges {
    let mut acc = self.ranges_for_layer(&path_of, scope);
    let mut cur = scope.ceiling.as_deref();
    while let Some(layer) = cur {
      let next = self.ranges_for_layer(&path_of, layer);
      acc = Self::intersect_ranges(&acc, &next);
      if acc.is_empty() {
        break;
      }
      cur = layer.ceiling.as_deref();
    }
    acc
  }

  /// [`FileTable::ranges_for`] reading paths from `kg` (the table's own generation).
  pub fn ranges_in(&self, kg: &Kg, scope: &PathScope) -> ScopeRanges {
    let starts = &self.starts;
    self.ranges_for(|f| kg.node(NodeId::new(starts[f as usize])).map_or("", |view| view.path), scope)
  }
}

/// Every regular file under `dir`, skipping the index's and git's own directories.
fn push_files_under(dir: &Path, out: &mut Vec<String>) {
  let skipped = |path: &Path| path.file_name().is_some_and(|name| name == ".vorpal" || name == ".git");
  if skipped(dir) {
    return;
  }
  let mut stack = vec![dir.to_path_buf()];
  while let Some(dir) = stack.pop() {
    let Ok(entries) = std::fs::read_dir(&dir) else { continue };
    for entry in entries.flatten() {
      let path = entry.path();
      if skipped(&path) {
        continue;
      }
      if path.is_dir() {
        stack.push(path);
      } else if path.is_file() {
        out.push(path.to_string_lossy().into_owned());
      }
    }
  }
}

/// The nearest directory at or above `dir` (never above `root`) holding a package manifest.
fn package_root(dir: &Path, root: Option<&Path>) -> Option<PathBuf> {
  let mut at = Some(dir);
  while let Some(candidate) = at {
    if PACKAGE_MANIFESTS.iter().any(|name| candidate.join(name).is_file()) {
      return Some(candidate.to_path_buf());
    }
    if root.is_some_and(|root| candidate == root) {
      break;
    }
    at = candidate.parent();
  }
  None
}

/// `path` is `prefix` itself or lies below `prefix/`.
/// The source root a default-layout index directory implies: `<src>/.vorpal/index` names
/// `<src>`, and the bare relative `.vorpal/index` (every CLI default) names the current
/// directory. Canonical, as node paths are. `None` for any other layout: relative scope
/// entries then have nothing to resolve against and are refused; absolute ones still work.
pub fn default_layout_root(index_dir: &Path) -> Option<PathBuf> {
  let vorpal = index_dir.parent()?;
  if index_dir.file_name()? != "index" || vorpal.file_name()? != ".vorpal" {
    return None;
  }
  let src = vorpal.parent()?;
  let src = if src.as_os_str().is_empty() { Path::new(".") } else { src };
  std::fs::canonicalize(src).ok()
}

fn under(path: &str, prefix: &str) -> bool {
  path.len() >= prefix.len()
    && path.starts_with(prefix)
    && (path.len() == prefix.len() || path.as_bytes()[prefix.len()] == b'/')
}

/// Tally out-of-scope file paths by top-level directory relative to `source_root` (e.g.
/// `{"tests": 12, "crates/cli": 4}` — first two segments when under a container dir like
/// `crates/`/`packages/`/`src/`, or top segment otherwise), giving agents visibility into
/// WHERE hidden impact lives without exposing raw paths/lines that tempt out-of-scope edits.
pub fn outside_dir_summary<'a>(
  paths: impl IntoIterator<Item = &'a str>,
  source_root: Option<&Path>,
) -> BTreeMap<String, usize> {
  let root_str = source_root.map(|r| {
    let mut s = r.to_string_lossy().into_owned();
    while s.len() > 1 && s.ends_with('/') {
      s.pop();
    }
    s
  });
  let mut counts: BTreeMap<String, usize> = BTreeMap::new();
  for path in paths {
    let rel = root_str
      .as_deref()
      .and_then(|r| path.strip_prefix(r))
      .and_then(|rest| rest.strip_prefix('/'))
      .unwrap_or(path.trim_start_matches('/'));
    let bucket = match rel.split_once('/') {
      Some((first, rest)) => match rest.split_once('/') {
        Some((second, _)) if matches!(first, "crates" | "packages" | "apps" | "libs" | "modules" | "drivers") => {
          format!("{first}/{second}")
        }
        _ => first.to_string(),
      },
      None => ".".to_string(),
    };
    *counts.entry(bucket).or_insert(0) += 1;
  }
  counts
}

/// The number of leading directory segments `path` shares with `anchor_dir` — the path
/// proximity used to order a symbol's neighbours nearest-first (same file, then same
/// directory, then the longest shared ancestor).
pub fn shared_dir_segments(path: &str, anchor_dir: &str) -> usize {
  let dir = path.rsplit_once('/').map_or("", |(dir, _)| dir);
  if dir.starts_with('/') != anchor_dir.starts_with('/') {
    return 0;
  }
  dir
    .trim_start_matches('/')
    .split('/')
    .zip(anchor_dir.trim_start_matches('/').split('/'))
    .take_while(|(a, b)| a == b)
    .count()
}

#[cfg(test)]
mod tests {
  #[test]
  fn default_layout_root_names_the_tree_and_nothing_else() {
    let base = std::env::temp_dir().join(format!("vorpal-scope-root-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("tree/.vorpal/index")).unwrap();
    std::fs::create_dir_all(base.join("elsewhere")).unwrap();
    let root = super::default_layout_root(&base.join("tree/.vorpal/index")).expect("default layout");
    assert_eq!(root, std::fs::canonicalize(base.join("tree")).unwrap());
    assert!(super::default_layout_root(&base.join("elsewhere")).is_none());
    assert!(super::default_layout_root(&base.join("tree/.vorpal")).is_none());
    let _ = std::fs::remove_dir_all(&base);
  }

  use super::*;

  /// A real tree, because entries must exist: `<base>/fs/read_write.c`, `<base>/fsnotify/`,
  /// `<base>/mm/slab.c`, `<base>/mm/slab.h`.
  fn tree(tag: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!("vorpal-scope-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    for dir in ["fs", "fsnotify", "mm"] {
      std::fs::create_dir_all(base.join(dir)).unwrap();
    }
    for file in ["fs/read_write.c", "fsnotify/mark.c", "mm/slab.c", "mm/slab.h"] {
      std::fs::write(base.join(file), "").unwrap();
    }
    base.canonicalize().unwrap()
  }

  #[test]
  fn admits_is_segment_exact_and_files_admit_themselves() {
    let base = tree("admits");
    let scope = PathScope::resolve(&["fs".to_string(), "mm/slab.c".to_string()], Some(&base)).unwrap();
    let at = |rel: &str| base.join(rel).to_string_lossy().into_owned();
    assert!(scope.admits(&at("fs/read_write.c")));
    assert!(scope.admits(&at("fs")));
    assert!(!scope.admits(&at("fsnotify/mark.c")));
    assert!(scope.admits(&at("mm/slab.c")));
    assert!(!scope.admits(&at("mm/slab.h")));
    assert!(!scope.admits("/other/fs/x.c"));
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn entries_must_exist_relative_ones_need_a_root_and_trailing_slashes_do_not_matter() {
    let base = tree("resolve");
    assert!(PathScope::resolve(&["fs/".to_string()], None).is_err());
    assert!(PathScope::resolve(&["  ".to_string()], Some(&base)).is_err());
    let missing = PathScope::resolve(&["nope".to_string()], Some(&base)).unwrap_err();
    assert!(missing.contains("names nothing under"), "{missing}");
    assert!(PathScope::resolve(&["/definitely/not/here".to_string()], None).is_err());
    let a = PathScope::resolve(&["fs/".to_string()], Some(&base)).unwrap();
    let b = PathScope::resolve(&["fs".to_string()], Some(&base)).unwrap();
    assert_eq!(a.prefixes(), b.prefixes());
    assert_eq!(a.within, vec!["fs/".to_string()]);
    let abs = PathScope::resolve(&[base.join("mm").to_string_lossy().into_owned()], None).unwrap();
    assert!(abs.admits(&base.join("mm/slab.c").to_string_lossy()));
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn split_counts_the_excluded_rows() {
    let base = tree("split");
    let scope = PathScope::resolve(&["fs".to_string()], Some(&base)).unwrap();
    let at = |rel: &str| base.join(rel).to_string_lossy().into_owned();
    let rows = vec![at("fs/read_write.c"), at("mm/slab.c"), at("fs/sub/c.c")];
    let (kept, outside) = scope.split(rows, |p| p.as_str());
    assert_eq!(kept, vec![at("fs/read_write.c"), at("fs/sub/c.c")]);
    assert_eq!(outside, 1);
    let empty = PathScope::default();
    let (kept, outside) = empty.split(vec!["/x"], |p| p);
    assert_eq!((kept, outside), (vec!["/x"], 0));
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn scope_ranges_merge_contain_and_count() {
    let r = ScopeRanges::from_ranges(vec![10..20, 5..12, 30..31, 31..40, 50..50]);
    assert_eq!(r.ranges(), &[5..20, 30..40]);
    assert_eq!(r.rows(), 25);
    assert!(r.contains(5) && r.contains(19) && !r.contains(20) && r.contains(39) && !r.contains(40));
    assert!(!r.contains(0) && !r.contains(45));
    assert!(ScopeRanges::default().is_empty());
  }

  fn synthetic(within: &[&str], except: &[&str]) -> PathScope {
    PathScope {
      within: within.iter().map(|s| s.to_string()).collect(),
      except: except.iter().map(|s| s.to_string()).collect(),
      prefixes: within.iter().map(|s| format!("/r/{s}")).collect(),
      excludes: except.iter().map(|s| format!("/r/{s}")).collect(),
      ..PathScope::default()
    }
  }

  #[test]
  fn file_table_maps_a_scope_to_per_bucket_runs_minus_excludes() {
    // Two buckets, path-sorted within each; ids contiguous per file, file node first.
    // Two path-sorted buckets back to back — and the table must not care either way.
    let rows = [
      ("/r/fs/a.c", 0, 10),
      ("/r/fs/ext4/b.c", 10, 25),
      ("/r/fsnotify/m.c", 25, 30),
      ("/r/mm/slab.c", 30, 50),
      ("/r/fs/c.c", 50, 60),
      ("/r/fs/ext4/d.c", 60, 70),
      ("/r/mm/slab.h", 70, 80),
    ];
    let table = FileTable::from_rows(&rows);
    let path_of = |f: u32| rows[f as usize].0;
    let ranges = table.ranges_for(path_of, &synthetic(&["fs"], &[]));
    assert_eq!(ranges.ranges(), &[0..25, 50..70], "{ranges:?}");
    assert_eq!(ranges.rows(), 45);
    let ranges = table.ranges_for(path_of, &synthetic(&["fs"], &["fs/ext4"]));
    assert_eq!(ranges.ranges(), &[0..10, 50..60], "{ranges:?}");
    let slab = 30..50;
    assert_eq!(table.ranges_for(path_of, &synthetic(&["mm/slab.c"], &[])).ranges(), std::slice::from_ref(&slab));
    assert!(table.ranges_for(path_of, &synthetic(&["zz"], &[])).is_empty());
    assert_eq!(table.ranges_for(path_of, &synthetic(&["fs", "mm"], &[])).rows(), 75);
    // Excludes only: everything but.
    assert_eq!(table.ranges_for(path_of, &synthetic(&[], &["mm"])).ranges(), &[0..30, 50..70]);
    // An unsorted layout yields more, still exact, runs.
    let shuffled_rows = [
      ("/r/mm/slab.c", 0, 5),
      ("/r/fs/a.c", 5, 9),
      ("/r/x/y.c", 9, 12),
      ("/r/fs/b.c", 12, 20),
    ];
    let shuffled = FileTable::from_rows(&shuffled_rows);
    let shuffled_path = |f: u32| shuffled_rows[f as usize].0;
    assert_eq!(shuffled.ranges_for(shuffled_path, &synthetic(&["fs"], &[])).ranges(), &[5..9, 12..20]);
  }

  #[test]
  fn proximity_counts_shared_leading_directories() {
    assert_eq!(shared_dir_segments("/r/fs/a.c", "/r/fs"), 2);
    assert_eq!(shared_dir_segments("/r/fs/sub/a.c", "/r/fs"), 2);
    assert_eq!(shared_dir_segments("/r/mm/a.c", "/r/fs"), 1);
    assert_eq!(shared_dir_segments("/x/a.c", "/r/fs"), 0);
    assert_eq!(shared_dir_segments("a.c", "/r/fs"), 0);
  }

  #[test]
  fn globs_in_within_and_except_match_iteratively() {
    let base = tree("globs");
    let at = |rel: &str| base.join(rel).to_string_lossy().into_owned();
    let scope = PathScope::from_spec(
      &ScopeSpec {
        within: vec!["{fs,mm}/*.?".to_string()],
        except: vec!["**/*.h".to_string()],
        ..ScopeSpec::default()
      },
      Some(&base),
      None,
    )
    .unwrap();
    assert!(scope.has_facets_beyond_prefixes());
    assert!(scope.admits(&at("fs/read_write.c")));
    assert!(scope.admits(&at("mm/slab.c")));
    assert!(!scope.admits(&at("mm/slab.h")), "except glob must exclude headers");
    assert!(!scope.admits(&at("fsnotify/mark.c")), "brace glob only admits fs and mm");
    assert!(!scope.admits(&at("fs/nested/deep.c")), "single * must not cross /");

    let recursive = PathScope::from_spec(
      &ScopeSpec {
        within: vec!["**/*.c".to_string()],
        ..ScopeSpec::default()
      },
      Some(&base),
      None,
    )
    .unwrap();
    assert!(recursive.admits(&at("fs/read_write.c")));
    assert!(recursive.admits(&at("fs/nested/deep.c")));
    assert!(!recursive.admits(&at("mm/slab.h")));
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn anchor_tokens_work_in_except_and_bind_iteratively() {
    let base = tree("anchor-except");
    let at = |rel: &str| base.join(rel).to_string_lossy().into_owned();
    let anchor = at("fs/read_write.c");

    // Deferred `@file` and `@dir` in `except` must stay non-empty and report as deferred until bound.
    let deferred = PathScope::from_spec(
      &ScopeSpec {
        except: vec!["@dir".to_string()],
        ..ScopeSpec::default()
      },
      Some(&base),
      None,
    )
    .unwrap();
    assert!(!deferred.is_empty());
    assert!(deferred.has_deferred());
    assert_eq!(deferred.deferred(), vec!["@dir".to_string()]);

    let bound = deferred.bind(Some(&base), &anchor).unwrap();
    assert!(!bound.has_deferred());
    assert!(!bound.admits(&at("fs/read_write.c")));
    assert!(!bound.admits(&at("fs/other.c")));
    assert!(bound.admits(&at("mm/slab.c")));
    assert!(bound.admits(&at("fsnotify/mark.c")));

    // Direct binding with `@file` in `except` excludes only the anchor file itself.
    let except_file = PathScope::from_spec(
      &ScopeSpec {
        except: vec!["@file".to_string()],
        ..ScopeSpec::default()
      },
      Some(&base),
      Some(&anchor),
    )
    .unwrap();
    assert!(!except_file.admits(&anchor));
    assert!(except_file.admits(&at("fs/other.c")));
    assert!(except_file.admits(&at("mm/slab.c")));
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn multi_valued_kinds_except_kinds_langs_and_exclude_classes() {
    let base = tree("multi-facets");
    let at = |rel: &str| base.join(rel).to_string_lossy().into_owned();
    let scope = PathScope::from_spec(
      &ScopeSpec {
        exclude_classes: vec!["test".to_string(), "generated".to_string()],
        kinds: vec!["Function".to_string(), "Struct".to_string()],
        except_kinds: vec!["Struct".to_string()],
        langs: vec!["c".to_string(), "rust".to_string()],
        ..ScopeSpec::default()
      },
      Some(&base),
      None,
    )
    .unwrap();
    assert!(scope.admits_node(&at("fs/read_write.c"), vorpal_kg::SymbolKind::Function, true));
    assert!(
      !scope.admits_node(&at("fs/read_write.c"), vorpal_kg::SymbolKind::Struct, true),
      "except_kinds overrides kinds"
    );
    assert!(
      !scope.admits_node(&at("fs/read_write.c"), vorpal_kg::SymbolKind::Enum, true),
      "Enum not in kinds"
    );
    assert!(
      !scope.admits_node(&at("tests/read_write.c"), vorpal_kg::SymbolKind::Function, true),
      "exclude_classes drops test files"
    );
    assert!(
      !scope.admits_node(&at("fs/foo.pb.go"), vorpal_kg::SymbolKind::Function, true),
      "exclude_classes drops generated files and langs drops go"
    );
    assert!(
      !scope.admits_node(&at("fs/script.py"), vorpal_kg::SymbolKind::Function, true),
      "langs drops python"
    );

    // Unknown class or kind errors loudly.
    assert!(
      PathScope::from_spec(
        &ScopeSpec { exclude_classes: vec!["bogus".to_string()], ..ScopeSpec::default() },
        Some(&base),
        None
      )
      .is_err()
    );
    assert!(
      PathScope::from_spec(
        &ScopeSpec { except_kinds: vec!["NotAKind".to_string()], ..ScopeSpec::default() },
        Some(&base),
        None
      )
      .is_err()
    );
    let _ = std::fs::remove_dir_all(&base);
  }

  #[test]
  fn intersect_enforces_monotonic_narrowing_on_paths_nodes_and_ranges() {
    let ceiling = synthetic(&["fs"], &["fs/ext4"]);
    let narrower = synthetic(&["fs/a.c"], &[]);
    let wider_attempt = synthetic(&["mm"], &[]);

    let tight = ceiling.intersect(&narrower);
    assert!(tight.admits("/r/fs/a.c"));
    assert!(!tight.admits("/r/fs/b.c"));
    assert!(!tight.admits("/r/fs/ext4/b.c"));

    // Intersecting with a disjoint directory yields the empty set (never widens past ceiling).
    let disjoint = ceiling.intersect(&wider_attempt);
    assert!(!disjoint.admits("/r/mm/slab.c"));
    assert!(!disjoint.admits("/r/fs/a.c"));

    // FileTable::ranges_for respects the intersected ceiling too.
    let rows = [
      ("/r/fs/a.c", 0, 10),
      ("/r/fs/b.c", 10, 20),
      ("/r/fs/ext4/c.c", 20, 30),
      ("/r/mm/slab.c", 30, 50),
    ];
    let table = FileTable::from_rows(&rows);
    let path_of = |f: u32| rows[f as usize].0;
    assert_eq!(table.ranges_for(path_of, &tight).ranges(), std::slice::from_ref(&(0..10)));
    assert!(table.ranges_for(path_of, &disjoint).is_empty());
  }

  #[test]
  fn outside_dir_summary_buckets_by_top_dir_and_workspace_container() {
    let root = Path::new("/repo");
    let counts = outside_dir_summary(
      [
        "/repo/crates/index/src/lib.rs",
        "/repo/crates/index/src/scope.rs",
        "/repo/crates/cli/src/main.rs",
        "/repo/tests/integration.rs",
        "/repo/lib.rs",
      ],
      Some(root),
    );
    assert_eq!(counts.get("crates/index"), Some(&2));
    assert_eq!(counts.get("crates/cli"), Some(&1));
    assert_eq!(counts.get("tests"), Some(&1));
    assert_eq!(counts.get("."), Some(&1));
    assert_eq!(counts.len(), 4);
  }
}
