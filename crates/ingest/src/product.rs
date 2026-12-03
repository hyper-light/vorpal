//! Per-file extraction products — the incremental-rebuild cache unit (§3.4).
//!
//! A [`FileProduct`] is everything extraction learns from one file: its outline items and its
//! references, the latter keyed by the *entity path* of their enclosing definition (stable
//! across runs) rather than a `NodeId` (assigned per run). Re-indexing re-parses only changed
//! files and replays cached products for unchanged ones; the graph is always re-linked from the
//! complete product set, so removals and renames cannot leave stale nodes or edges behind.
//!
//! The on-disk form is a hand-rolled little-endian binary (`.vpb`), matching the repo's other
//! formats (manifest, edges, ANN): no field names, no escaping, no text numbers — the JSON it
//! replaced carried ~5.7× write amplification and a String-heavy parse on every replay. Every
//! decode is bounds-checked and versioned; any mismatch is an error the incremental path treats
//! as a cache miss.

use std::borrow::Cow;
use std::fs;
use std::io;
use std::path::Path;

use vorpal_outline::model::{
  EntryRole, OutlineEntry, OutlineItem, OutlineMember, SourcePosition, SourceRange,
  SwallowRecovery, SymbolType,
};
use vorpal_resolve::{RefForm, RefKind};

/// The extraction-product format generation. Bumped whenever extraction output changes shape or
/// semantics (fields, suppression rules, qualifier capture, encoding), so stale caches replay
/// as cache misses and re-parse — staleness is structural, never silent (§3.4). v8 adds the
/// grammar-generation digest to the header; v9 widens the parse-error flag to an error-node
/// count; v10 captures source-module qualifiers on import references (Python `from X import y`,
/// Rust `use a::b::c`); v11 adds affected-byte counts and representative merged error spans
/// (parse health beyond a scalar, IMPROVEMENTS #11); v12 carries the aliased-import local
/// rebinding (`from x import y as z` → alias `z`), so import bindings can key on the name
/// bare uses actually say; v13 adds the MethodHinted form — member-access receivers ride as
/// owner hints (`Foo.bar()` corroborates class Foo) instead of being discarded.
/// v14 (G-M1): refs carry receiver/receiver-type/args; products carry per-entity params.
/// The version check itself is this bump's invalidation — v13 bytes never decode, so every
/// file re-extracts exactly once.
// 18: SymbolType tags 28–30 (Macro/Union/TypeAlias — extraction-coverage campaign);
// older caches re-parse under the new rules rather than replaying pre-campaign
// products that lack the new symbol classes.
// 19: the two development lines merged — 17 (`struct X y;` staged type uses, lean
// records) and 18 (the coverage kinds) carried DIFFERENT semantics under different
// numbers, and the merged extraction differs from both; neither line's cached
// products may replay against it.
// 20: parser-swallow recoveries (`swallows`, after the error spans) — the structural
// coverage signal beside the byte ratio. The decoders reject trailing bytes, so no
// compatible extension existed; the bump costs nothing extra because the C rule edit
// that arms recovery re-keys every product through the rules digest anyway.
// 21 (never shipped; its layout moved three times under one number — a bench index written
// by one intermediate binary was misread by the next, so the number moved on):
// 22: top-level cuts (`cuts`, right after the parse-health header) — the byte offset of
// every direct child of the parse root, delta-LEB128 with the child's `has_error` flag in
// the low bit. A pattern match is one node, so it lies inside exactly one top-level child;
// the structural searches parse only the children that hold the pattern's literal (each
// alone, as a tree-sitter included range) and stay exact for error-free children — a child
// tree-sitter recovered is parsed with its file, because recovery is context-dependent.
// Header-relative so `peek_product_cuts` never decodes items or refs; a `refs_off` u32
// before the cuts (offset 52) lets `peek_product_refs` read the reference rows without the
// outline; every call reference carries its call shape (`arity << 2 | opaque << 1 | plain`).
pub const PRODUCT_FORMAT_VERSION: u32 = 25;

/// Cap on recorded top-level cuts per file: a file with more direct root children than this
/// records none (chunk-scoped parsing degrades to the whole-file parse, never to a wrong one).
pub const MAX_PRODUCT_CUTS: usize = 65_535;

/// `(local entity index, [(param name, type text?)])` — see `FileProduct::entity_params`.
pub type EntityParams = Vec<(u32, Vec<(String, Option<String>)>)>;
/// Borrowed twin of [`EntityParams`] for the zero-copy view.
pub type EntityParamsView<'a> = Vec<(u32, Vec<(&'a str, Option<&'a str>)>)>;

/// One file's extraction output, serializable for the on-disk product cache.
#[derive(Debug, Clone)]
pub struct FileProduct {
  /// Format generation this product was extracted under.
  pub version: u32,
  /// Stat identity (size, mtime) of the source bytes this product was extracted from — set by
  /// whoever persists the product. A product replays only while the file's current stat still
  /// matches, making every product **self-validating**: a full index run, an interrupted one,
  /// and a search that banked its matches all produce equally trustworthy cache entries. The
  /// `extract_product` default of `(0, 0)` matches no real file, so an unstamped product can
  /// never replay.
  pub source_size: u64,
  pub source_mtime_ns: u64,
  /// xxh3 of the exact source bytes this product was extracted from — the content identity
  /// behind staged cache validation (stat is the cheap hint; this digest is the truth used
  /// in the racy-mtime window and under `VORPAL_VERIFY_CACHE=1`).
  pub source_xxh3: u64,
  /// The extraction-identity digest this product was produced under: the language's grammar
  /// generation folded with the outline-rule digest (see [`crate::extraction_identity`]). A
  /// product replays only while it still matches, so editing *either* the grammar or the
  /// extraction rules invalidates exactly its stale products. (Field name is historical — it
  /// began as grammar-only in v8.)
  pub grammar_digest: u64,
  /// How many tree-sitter ERROR nodes the parse produced: `0` = clean, higher = worse (a rough
  /// "how bad" signal, not just "did it fail"). Some definitions in this file may be missing from
  /// the graph. Language-agnostic graceful-degradation telemetry — surfaced in
  /// `IndexReport::{error_files, error_nodes}`, never acted on (parsing is tree-sitter's job).
  pub error_nodes: u32,
  /// Total bytes covered by ERROR nodes, after merging nested/overlapping error ranges —
  /// with `source_size`, the covered-byte ratio a health policy thresholds on.
  pub error_bytes: u64,
  /// Up to eight representative merged error spans, document order — enough to LOOK at the
  /// damage without re-parsing.
  pub error_spans: Vec<(u32, u32)>,
  /// Parser-swallow recoveries (v20): each definition whose parse ran to end-of-file with
  /// the rest of the file inside it, and how many definitions the outline walk lifted back
  /// out (see [`vorpal_outline::model::SwallowRecovery`]). Empty for every file where the
  /// diagnosis did not fire — the structural coverage signal the byte ratio cannot see.
  pub swallows: Vec<SwallowRecovery>,
  /// Top-level cuts (v22): `(start byte, has_error)` of every direct child of the parse root
  /// (comments excluded), ascending. Empty when the file has no children or more than
  /// [`MAX_PRODUCT_CUTS`].
  pub cuts: Vec<(u32, bool)>,
  pub items: Vec<OutlineItem<'static>>,
  pub refs: Vec<ProductRef>,
  /// Per-entity parameter lists (G-M1): `(local entity index, [(name, type_text?)])`, sorted
  /// by entity index; captured for the typefacts launch languages, empty elsewhere.
  pub entity_params: EntityParams,
  /// `(function name, declared return type)` — v15, the chained-call return ledger. Name-
/// v16: near-clone signatures — per callable definition a 64-byte MinHash sketch + shingle
/// count (trailing section, absent for definitions under the 32-token floor).
/// v17: HTTP request records — per client call site the method + literal URL (trailing
/// section), matched against `Route` templates at link.
  /// keyed on purpose: link joins it against receiver "types" that are really callee names
  /// (`let x = make(); x.render()`), poisoning same-named functions with disagreeing
  /// returns. Only capture languages with a return annotation produce rows.
  pub returns: Vec<(String, String)>,
  /// Near-clone sketches per signed callable definition (v16), entity-ordered.
  pub signatures: Vec<ProductSignature>,
  /// HTTP client call sites with literal URLs (v17), in walk order.
  pub requests: Vec<ProductRequest>,
}

/// A reference keyed by its enclosing definition's position in the file's local layout
/// (index 0 = the file node, then items and members in extraction order — see
/// `local_layout`). An index, not an entity-path string: the strings already live in `items`,
/// and repeating them per reference dominated both the encode size and the apply-time
/// allocation count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductRef {
  pub from_entity_index: u32,
  pub name: String,
  pub kind: u8,
  /// Aliased-import local rebinding (`as z`), when the grammar provides one.
  pub alias: Option<String>,
  pub start: u32,
  pub end: u32,
  /// Grammar-provided qualifier evidence (owner/namespace), when any.
  pub qualifier: Option<String>,
  /// Syntactic form tag (see [`refform_tag`]).
  pub form: u8,
  /// Method-call receiver's simple spelling (`x.helper()` → `x`), when it is a bare name.
  pub receiver: Option<String>,
  /// The receiver's file-locally bound type text, when exactly one unpoisoned binding names
  /// it (G-M1 capture; consumed by typed-receiver resolution in G-M2).
  pub receiver_type: Option<String>,
  /// [`crate::typefacts::BindOrigin`] tag for `receiver_type`; `0xFF` when absent.
  pub receiver_type_origin: u8,
  /// Call shape (v22): `named argument count << 2 | has_error << 1 | plain callee`, where
  /// "plain callee" means the callee node is a bare identifier spelled exactly `name` and
  /// `has_error` says tree-sitter recovered somewhere inside the call. Arguments are the
  /// named, non-comment children of the call's argument list — what an ast-grep `$A` per
  /// argument counts under Smart strictness. `0` for every non-call reference. Lets a call
  /// pattern (`f($A, $B)`, `f($$$)`) be answered from the product without a parse.
  pub call_shape: u32,
  /// Call-site arguments (G-M1 capture; consumed by data-flow in G-M3).
  pub args: Vec<ProductArg>,
}

/// One definition's near-clone sketch (see `signature.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductSignature {
  pub entity_index: u32,
  pub shingles: u32,
  pub sketch: [u8; crate::signature::BINS],
}

/// Borrowed twin of [`ProductSignature`].
#[derive(Clone, Copy)]
pub struct SignatureView<'a> {
  pub entity_index: u32,
  pub shingles: u32,
  pub sketch: &'a [u8],
}

/// One HTTP client call site (v17): the enclosing entity, method, literal URL, span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductRequest {
  pub from_entity_index: u32,
  pub method: String,
  pub path: String,
  pub start: u32,
  pub end: u32,
}

/// Borrowed twin of [`ProductRequest`].
#[derive(Clone, Copy)]
pub struct RequestView<'a> {
  pub from_entity_index: u32,
  pub method: &'a str,
  pub path: &'a str,
  pub start: u32,
  pub end: u32,
}

/// One persisted call-site argument (see `references::RawArg`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductArg {
  pub index: u16,
  /// `references::ArgClass` discriminant.
  pub class: u8,
  pub kw_name: Option<String>,
  /// Expression text (≤64 bytes), traceable classes only.
  pub expr: Option<String>,
}

/// The tag [`refkind_tag`] gives `RefKind::Call` and [`refform_tag`] gives `RefForm::Bare` —
/// what a call-shape filter compares against without importing the resolve types.
pub const CALL_REF_TAG: u8 = 0;
pub const BARE_FORM_TAG: u8 = 0;

pub fn refkind_tag(kind: RefKind) -> u8 {
  match kind {
    RefKind::Call => 0,
    RefKind::Type => 1,
    RefKind::Import => 2,
    RefKind::Implements => 3,
    RefKind::Use => 4,
  }
}

pub(crate) fn tag_refkind(tag: u8) -> RefKind {
  match tag {
    1 => RefKind::Type,
    2 => RefKind::Import,
    3 => RefKind::Implements,
    4 => RefKind::Use,
    _ => RefKind::Call,
  }
}

pub fn refform_tag(form: RefForm) -> u8 {
  match form {
    RefForm::Bare => 0,
    RefForm::Static => 1,
    RefForm::Method => 2,
    RefForm::MethodHinted => 3,
  }
}

pub(crate) fn tag_refform(tag: u8) -> RefForm {
  match tag {
    1 => RefForm::Static,
    2 => RefForm::Method,
    3 => RefForm::MethodHinted,
    _ => RefForm::Bare,
  }
}

/// Detach an extracted item from its parse tree (owned strings) for caching.
pub(crate) fn own_item(item: OutlineItem<'_>) -> OutlineItem<'static> {
  OutlineItem {
    entry: own_entry(item.entry),
    is_import: item.is_import,
    is_exported: item.is_exported,
    members: item
      .members
      .into_iter()
      .map(|member| OutlineMember {
        entry: own_entry(member.entry),
        is_public: member.is_public,
      })
      .collect(),
  }
}

fn own_entry(entry: OutlineEntry<'_>) -> OutlineEntry<'static> {
  OutlineEntry {
    role: entry.role,
    symbol_type: entry.symbol_type,
    name: entry.name.into_owned().into(),
    range: entry.range,
    signature: entry.signature.into_owned().into(),
    ast_kind: std::borrow::Cow::Borrowed(intern_kind(&entry.ast_kind)),
  }
}

/// Intern a grammar node-kind name. Kinds are `'static` data inside tree-sitter grammars, but
/// the type system ties `node.kind()` to the tree lifetime — so detaching an entry used to
/// heap-copy the same few hundred names once per extracted definition. The interner is bounded
/// by the union of kind names across the compiled grammars (a few thousand short strings,
/// leaked once each) and is read-mostly after warmup.
fn intern_kind(name: &str) -> &'static str {
  use std::collections::HashSet;
  use std::sync::{OnceLock, RwLock};
  static KINDS: OnceLock<RwLock<HashSet<&'static str>>> = OnceLock::new();
  let kinds = KINDS.get_or_init(|| RwLock::new(HashSet::new()));
  if let Some(interned) = kinds.read().unwrap().get(name) {
    return interned;
  }
  let mut writable = kinds.write().unwrap();
  if let Some(interned) = writable.get(name) {
    return interned;
  }
  let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
  writable.insert(leaked);
  leaked
}

/// What the encoding finish reports back to the streaming work closure: the parse-health
/// numbers the admission policy reads before the encoded bytes ship.
#[derive(Clone, Copy, Debug)]
pub struct ProductStats {
  pub error_nodes: u32,
  pub error_bytes: u64,
}

/// One reference while the parse tree is still alive — the borrowed twin of [`ProductRef`],
/// with receiver typing already resolved so the two finishes cannot derive it differently.
pub(crate) struct RefParts<'a> {
  pub(crate) from_entity_index: u32,
  pub(crate) name: Cow<'a, str>,
  pub(crate) kind: u8,
  pub(crate) start: u32,
  pub(crate) end: u32,
  pub(crate) qualifier: Option<Cow<'a, str>>,
  pub(crate) form: u8,
  pub(crate) alias: Option<Cow<'a, str>>,
  pub(crate) receiver: Option<Cow<'a, str>>,
  pub(crate) receiver_type: Option<&'a str>,
  pub(crate) receiver_type_origin: u8,
  pub(crate) call_shape: u32,
  pub(crate) args: Vec<crate::references::RawArg<'a>>,
}

/// Extraction output while the parse tree is still alive — every string borrowed. Both
/// product finishes consume this one shape: the owning finish copies it into a
/// [`FileProduct`] (batch path, tests, single-file callers); the encoding finish serializes
/// it straight into `.vpb` bytes ([`encode_parts_into`]) without materializing an owned
/// product — the streaming hot path. All field derivation (receiver typing, entity params,
/// returns) happens once, upstream, so the finishes cannot disagree.
pub(crate) struct ExtractedParts<'a> {
  pub(crate) source_xxh3: u64,
  pub(crate) grammar_digest: u64,
  pub(crate) error_nodes: u32,
  pub(crate) error_bytes: u64,
  pub(crate) error_spans: Vec<(u32, u32)>,
  pub(crate) swallows: Vec<SwallowRecovery>,
  pub(crate) cuts: Vec<(u32, bool)>,
  pub(crate) items: Vec<OutlineItem<'a>>,
  pub(crate) refs: Vec<RefParts<'a>>,
  pub(crate) entity_params: EntityParamsView<'a>,
  pub(crate) returns: Vec<(&'a str, &'a str)>,
  pub(crate) signatures: Vec<ProductSignature>,
  pub(crate) requests: Vec<crate::references::RawRequest<'a>>,
}

/// Byte-for-byte twin of [`encode_product_into`] over borrowed [`ExtractedParts`] — the
/// streaming path's encoder, stamped with the caller's stat identity (the owned path stamps
/// after construction instead). `parts_encoding_is_byte_identical_to_owned_encoding` pins
/// the two encoders equal on real extractions; a divergence is a red test, never a corrupt
/// cache entry.
pub(crate) fn encode_parts_into(
  parts: &ExtractedParts<'_>,
  source_size: u64,
  source_mtime_ns: u64,
  buf: &mut Vec<u8>,
) {
  let rollback = buf.len();
  buf.reserve(64 + parts.items.len() * 64 + parts.refs.len() * 32);
  buf.extend_from_slice(PRODUCT_MAGIC);
  push_u32(buf, PRODUCT_FORMAT_VERSION);
  buf.extend_from_slice(&source_size.to_le_bytes());
  buf.extend_from_slice(&source_mtime_ns.to_le_bytes());
  buf.extend_from_slice(&parts.source_xxh3.to_le_bytes());
  buf.extend_from_slice(&parts.grammar_digest.to_le_bytes());
  push_u32(buf, parts.error_nodes);
  buf.extend_from_slice(&parts.error_bytes.to_le_bytes());
  // v22: the byte offset of the reference section, patched once the items are encoded, so
  // a reader that wants only references (`peek_product_refs`) never walks the outline.
  let refs_off_at = buf.len();
  push_u32(buf, 0);
  push_cuts(buf, &parts.cuts);
  push_u32(buf, parts.error_spans.len() as u32);
  for &(start, end) in &parts.error_spans {
    push_u32(buf, start);
    push_u32(buf, end);
  }
  push_u32(buf, parts.swallows.len() as u32);
  for swallow in &parts.swallows {
    push_u32(buf, swallow.start);
    push_u32(buf, swallow.lifted);
  }
  push_u32(buf, parts.items.len() as u32);
  for item in &parts.items {
    if push_entry(buf, &item.entry).is_err() {
      buf.truncate(rollback);
      return;
    }
    buf.push(u8::from(item.is_import) | (u8::from(item.is_exported) << 1));
    push_u32(buf, item.members.len() as u32);
    for member in &item.members {
      if push_entry(buf, &member.entry).is_err() {
        buf.truncate(rollback);
        return;
      }
      buf.push(u8::from(member.is_public));
    }
  }
  {
    let off = (buf.len() - rollback) as u32;
    buf[refs_off_at..refs_off_at + 4].copy_from_slice(&off.to_le_bytes());
  }
  push_u32(buf, parts.refs.len() as u32);
  for r in &parts.refs {
    push_u32(buf, r.from_entity_index);
    push_str(buf, &r.name);
    buf.push(r.kind);
    push_u32(buf, r.start);
    push_u32(buf, r.end);
    buf.push(r.form);
    match &r.qualifier {
      Some(q) => {
        buf.push(1);
        push_str(buf, q);
      }
      None => buf.push(0),
    }
    match &r.alias {
      Some(a) => {
        buf.push(1);
        push_str(buf, a);
      }
      None => buf.push(0),
    }
    let flags = u8::from(r.receiver.is_some())
      | (u8::from(r.receiver_type.is_some()) << 1)
      | (u8::from(!r.args.is_empty()) << 2);
    buf.push(flags);
    push_leb(buf, r.call_shape);
    if let Some(v) = &r.receiver {
      push_str(buf, v);
    }
    if let Some(v) = r.receiver_type {
      push_str(buf, v);
      buf.push(r.receiver_type_origin);
    }
    if !r.args.is_empty() {
      buf.extend_from_slice(&(r.args.len() as u16).to_le_bytes());
    }
    for arg in &r.args {
      buf.extend_from_slice(&arg.index.to_le_bytes());
      buf.push(arg.class as u8);
      match &arg.kw_name {
        Some(v) => {
          buf.push(1);
          push_str(buf, v);
        }
        None => buf.push(0),
      }
      match &arg.expr {
        Some(v) => {
          buf.push(1);
          push_str(buf, v);
        }
        None => buf.push(0),
      }
    }
  }
  push_u32(buf, parts.entity_params.len() as u32);
  for (entity, params) in &parts.entity_params {
    push_u32(buf, *entity);
    push_u32(buf, params.len() as u32);
    for (name, ty) in params {
      push_str(buf, name);
      match ty {
        Some(t) => {
          buf.push(1);
          push_str(buf, t);
        }
        None => buf.push(0),
      }
    }
  }
  push_u32(buf, parts.returns.len() as u32);
  for (name, ret) in &parts.returns {
    push_str(buf, name);
    push_str(buf, ret);
  }
  push_u32(buf, parts.signatures.len() as u32);
  for sig in &parts.signatures {
    push_u32(buf, sig.entity_index);
    push_u32(buf, sig.shingles);
    buf.extend_from_slice(&sig.sketch);
  }
  push_u32(buf, parts.requests.len() as u32);
  for req in &parts.requests {
    push_u32(buf, req.from.raw() as u32);
    push_u32(buf, req.start);
    push_u32(buf, req.end);
    push_str(buf, &req.method);
    push_str(buf, &req.path);
  }
  // When running inside a streaming worker with an armed direct-apply hook, apply the
  // borrowed parts straight to the per-file KgWriter while they are live so the worker
  // skips the redundant `decode_product_view(&bytes)` roundtrip. Gated on `error_nodes == 0`
  // so `ParseHealthMode::Exclude` can never intern symbols from an excluded unhealthy file.
  if rollback == 0 && !buf.is_empty() && parts.error_nodes == 0 {
    crate::pipeline::try_direct_apply_encoded(parts, buf.as_ptr() as usize, buf.len());
  }
}

/// Filename-safe cache key for a source path (`.vpb` = vorpal product binary; files with
/// superseded extensions are swept by the cache-hygiene pass).
pub fn cache_file_name(path: &str) -> String {
  format!("{}.vpb", blake3::hash(path.as_bytes()).to_hex())
}

pub fn save_product(path: &Path, product: &FileProduct) -> io::Result<()> {
  fs::write(path, encode_product(product))
}

/// [`save_product`] with a caller-owned encode buffer (cleared, filled, written) — streaming
/// workers reuse one buffer across every file they process instead of allocating per file
/// (§7.5 per-worker scratch).
pub fn save_product_with(path: &Path, product: &FileProduct, buf: &mut Vec<u8>) -> io::Result<()> {
  buf.clear();
  encode_product_into(product, buf);
  fs::write(path, buf)
}

/// Load a cached product; a product from any other format generation — or any malformed byte
/// stream — is an error, which the incremental path treats as a cache miss (the file
/// re-parses under the current format).
pub fn load_product(path: &Path) -> io::Result<FileProduct> {
  decode_product(&fs::read(path)?)
}

// --- binary codec -----------------------------------------------------------------------

const PRODUCT_MAGIC: &[u8; 4] = b"VPRD";

fn symbol_type_tag(sym: SymbolType) -> u8 {
  // Stable on-disk tags: append-only. Adding a `SymbolType` variant makes this match
  // non-exhaustive, forcing a new tag AND a `PRODUCT_FORMAT_VERSION` bump here.
  match sym {
    SymbolType::File => 0,
    SymbolType::Module => 1,
    SymbolType::Namespace => 2,
    SymbolType::Package => 3,
    SymbolType::Class => 4,
    SymbolType::Method => 5,
    SymbolType::Property => 6,
    SymbolType::Field => 7,
    SymbolType::Constructor => 8,
    SymbolType::Enum => 9,
    SymbolType::Interface => 10,
    SymbolType::Function => 11,
    SymbolType::Variable => 12,
    SymbolType::Constant => 13,
    SymbolType::String => 14,
    SymbolType::Number => 15,
    SymbolType::Boolean => 16,
    SymbolType::Array => 17,
    SymbolType::Object => 18,
    SymbolType::Key => 19,
    SymbolType::Null => 20,
    SymbolType::EnumMember => 21,
    SymbolType::Struct => 22,
    SymbolType::Event => 23,
    SymbolType::Operator => 24,
    SymbolType::TypeParameter => 25,
    SymbolType::Route => 26,
    SymbolType::Channel => 27,
    SymbolType::Macro => 28,
    SymbolType::Union => 29,
    SymbolType::TypeAlias => 30,
  }
}

fn tag_symbol_type(tag: u8) -> io::Result<SymbolType> {
  Ok(match tag {
    0 => SymbolType::File,
    1 => SymbolType::Module,
    2 => SymbolType::Namespace,
    3 => SymbolType::Package,
    4 => SymbolType::Class,
    5 => SymbolType::Method,
    6 => SymbolType::Property,
    7 => SymbolType::Field,
    8 => SymbolType::Constructor,
    9 => SymbolType::Enum,
    10 => SymbolType::Interface,
    11 => SymbolType::Function,
    12 => SymbolType::Variable,
    13 => SymbolType::Constant,
    14 => SymbolType::String,
    15 => SymbolType::Number,
    16 => SymbolType::Boolean,
    17 => SymbolType::Array,
    18 => SymbolType::Object,
    19 => SymbolType::Key,
    20 => SymbolType::Null,
    21 => SymbolType::EnumMember,
    22 => SymbolType::Struct,
    23 => SymbolType::Event,
    24 => SymbolType::Operator,
    25 => SymbolType::TypeParameter,
    26 => SymbolType::Route,
    27 => SymbolType::Channel,
    28 => SymbolType::Macro,
    29 => SymbolType::Union,
    30 => SymbolType::TypeAlias,
    other => return Err(corrupt(format!("unknown symbol type tag {other}"))),
  })
}

fn role_tag(role: EntryRole) -> u8 {
  match role {
    EntryRole::Item => 0,
    EntryRole::Member => 1,
  }
}

fn tag_role(tag: u8) -> io::Result<EntryRole> {
  Ok(match tag {
    0 => EntryRole::Item,
    1 => EntryRole::Member,
    other => return Err(corrupt(format!("unknown entry role tag {other}"))),
  })
}

fn corrupt(msg: impl Into<String>) -> io::Error {
  io::Error::other(msg.into())
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
  buf.extend_from_slice(&v.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
  push_u32(buf, s.len() as u32);
  buf.extend_from_slice(s.as_bytes());
}

/// Positions are `usize` in the model but tree-sitter itself is u32-bounded; encode with a
/// checked cast so an unrepresentable in-memory value can never truncate silently.
fn push_pos(buf: &mut Vec<u8>, v: usize) -> io::Result<()> {
  let v = u32::try_from(v).map_err(|_| corrupt("position exceeds u32"))?;
  push_u32(buf, v);
  Ok(())
}

fn push_entry(buf: &mut Vec<u8>, entry: &OutlineEntry<'_>) -> io::Result<()> {
  buf.push(role_tag(entry.role));
  buf.push(symbol_type_tag(entry.symbol_type));
  push_str(buf, &entry.name);
  push_pos(buf, entry.range.byte_offset.start)?;
  push_pos(buf, entry.range.byte_offset.end)?;
  push_pos(buf, entry.range.start.line)?;
  push_pos(buf, entry.range.start.column)?;
  push_pos(buf, entry.range.end.line)?;
  push_pos(buf, entry.range.end.column)?;
  push_str(buf, &entry.signature);
  push_str(buf, &entry.ast_kind);
  Ok(())
}

/// Encode a product into its `.vpb` byte form. Position casts cannot fail for real
/// extractions (tree-sitter is u32-bounded); a defensively caught overflow yields an empty
/// buffer, which can never decode — corruption is impossible, silent truncation more so.
fn encode_product(product: &FileProduct) -> Vec<u8> {
  let mut buf = Vec::with_capacity(256 + product.refs.len() * 48);
  encode_product_into(product, &mut buf);
  buf
}

/// [`encode_product`] into a caller-owned buffer (appended; clear first for a fresh encoding).
pub fn encode_product_into(product: &FileProduct, buf: &mut Vec<u8>) {
  let rollback = buf.len();
  buf.extend_from_slice(PRODUCT_MAGIC);
  push_u32(buf, product.version);
  buf.extend_from_slice(&product.source_size.to_le_bytes());
  buf.extend_from_slice(&product.source_mtime_ns.to_le_bytes());
  buf.extend_from_slice(&product.source_xxh3.to_le_bytes());
  buf.extend_from_slice(&product.grammar_digest.to_le_bytes());
  push_u32(buf, product.error_nodes);
  buf.extend_from_slice(&product.error_bytes.to_le_bytes());
  let refs_off_at = buf.len();
  push_u32(buf, 0);
  push_cuts(buf, &product.cuts);
  push_u32(buf, product.error_spans.len() as u32);
  for &(start, end) in &product.error_spans {
    push_u32(buf, start);
    push_u32(buf, end);
  }
  push_u32(buf, product.swallows.len() as u32);
  for swallow in &product.swallows {
    push_u32(buf, swallow.start);
    push_u32(buf, swallow.lifted);
  }
  push_u32(buf, product.items.len() as u32);
  for item in &product.items {
    if push_entry(buf, &item.entry).is_err() {
      buf.truncate(rollback);
      return;
    }
    buf.push(u8::from(item.is_import) | (u8::from(item.is_exported) << 1));
    push_u32(buf, item.members.len() as u32);
    for member in &item.members {
      if push_entry(buf, &member.entry).is_err() {
        buf.truncate(rollback);
        return;
      }
      buf.push(u8::from(member.is_public));
    }
  }
  {
    let off = (buf.len() - rollback) as u32;
    buf[refs_off_at..refs_off_at + 4].copy_from_slice(&off.to_le_bytes());
  }
  push_u32(buf, product.refs.len() as u32);
  for r in &product.refs {
    push_u32(buf, r.from_entity_index);
    push_str(buf, &r.name);
    buf.push(r.kind);
    push_u32(buf, r.start);
    push_u32(buf, r.end);
    buf.push(r.form);
    match &r.qualifier {
      Some(q) => {
        buf.push(1);
        push_str(buf, q);
      }
      None => buf.push(0),
    }
    match &r.alias {
      Some(a) => {
        buf.push(1);
        push_str(buf, a);
      }
      None => buf.push(0),
    }
    // Extras presence flags: bit0 receiver, bit1 receiver_type (+origin byte), bit2 args
    // (+u16 count). The overwhelmingly common no-extras ref costs ONE byte, not five.
    let flags = u8::from(r.receiver.is_some())
      | (u8::from(r.receiver_type.is_some()) << 1)
      | (u8::from(!r.args.is_empty()) << 2);
    buf.push(flags);
    push_leb(buf, r.call_shape);
    if let Some(v) = &r.receiver {
      push_str(buf, v);
    }
    if let Some(v) = &r.receiver_type {
      push_str(buf, v);
      buf.push(r.receiver_type_origin);
    }
    if !r.args.is_empty() {
      buf.extend_from_slice(&(r.args.len() as u16).to_le_bytes());
    }
    for arg in &r.args {
      buf.extend_from_slice(&arg.index.to_le_bytes());
      buf.push(arg.class);
      match &arg.kw_name {
        Some(v) => {
          buf.push(1);
          push_str(buf, v);
        }
        None => buf.push(0),
      }
      match &arg.expr {
        Some(v) => {
          buf.push(1);
          push_str(buf, v);
        }
        None => buf.push(0),
      }
    }
  }
  push_u32(buf, product.entity_params.len() as u32);
  for (entity, params) in &product.entity_params {
    push_u32(buf, *entity);
    push_u32(buf, params.len() as u32);
    for (name, ty) in params {
      push_str(buf, name);
      match ty {
        Some(t) => {
          buf.push(1);
          push_str(buf, t);
        }
        None => buf.push(0),
      }
    }
  }
  push_u32(buf, product.returns.len() as u32);
  for (name, ret) in &product.returns {
    push_str(buf, name);
    push_str(buf, ret);
  }
  push_u32(buf, product.signatures.len() as u32);
  for sig in &product.signatures {
    push_u32(buf, sig.entity_index);
    push_u32(buf, sig.shingles);
    buf.extend_from_slice(&sig.sketch);
  }
  push_u32(buf, product.requests.len() as u32);
  for req in &product.requests {
    push_u32(buf, req.from_entity_index);
    push_u32(buf, req.start);
    push_u32(buf, req.end);
    push_str(buf, &req.method);
    push_str(buf, &req.path);
  }
}

struct Reader<'a> {
  bytes: &'a [u8],
  off: usize,
}

impl<'a> Reader<'a> {
  fn leb(&mut self) -> io::Result<u32> {
    let mut value = 0u32;
    let mut shift = 0u32;
    loop {
      let byte = *self.bytes.get(self.off).ok_or_else(|| corrupt("truncated product"))?;
      self.off += 1;
      value |= u32::from(byte & 0x7f) << shift;
      if byte & 0x80 == 0 {
        return Ok(value);
      }
      shift += 7;
      if shift > 28 {
        return Err(corrupt("oversized varint"));
      }
    }
  }
  fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
    let end = self
      .off
      .checked_add(len)
      .ok_or_else(|| corrupt("truncated product"))?;
    let slice = self
      .bytes
      .get(self.off..end)
      .ok_or_else(|| corrupt("truncated product"))?;
    self.off = end;
    Ok(slice)
  }

  fn u8(&mut self) -> io::Result<u8> {
    Ok(self.take(1)?[0])
  }

  fn u16(&mut self) -> io::Result<u16> {
    Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2B")))
  }

  fn u32(&mut self) -> io::Result<u32> {
    Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4B")))
  }

  fn u64(&mut self) -> io::Result<u64> {
    Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8B")))
  }

  fn str(&mut self) -> io::Result<String> {
    Ok(self.str_borrowed()?.to_owned())
  }

  /// Borrowed variant for strings that get interned rather than owned (no temp allocation).
  fn str_borrowed(&mut self) -> io::Result<&'a str> {
    let len = self.u32()? as usize;
    let bytes = self.take(len)?;
    std::str::from_utf8(bytes).map_err(|_| corrupt("product string is not UTF-8"))
  }

  /// Bounded element count for `Vec::with_capacity` — a corrupt count must not allocate
  /// unboundedly before the per-element reads fail.
  fn count(&mut self) -> io::Result<usize> {
    let n = self.u32()? as usize;
    if n > self.bytes.len().saturating_sub(self.off) {
      return Err(corrupt("product count exceeds remaining bytes"));
    }
    Ok(n)
  }

  fn entry(&mut self) -> io::Result<OutlineEntry<'static>> {
    let entry = self.entry_view()?;
    let ast_kind: &'static str = match entry.ast_kind {
      std::borrow::Cow::Borrowed(kind) => intern_kind(kind),
      std::borrow::Cow::Owned(kind) => intern_kind(&kind),
    };
    Ok(OutlineEntry {
      role: entry.role,
      symbol_type: entry.symbol_type,
      name: entry.name.into_owned().into(),
      range: entry.range,
      signature: entry.signature.into_owned().into(),
      ast_kind: std::borrow::Cow::Borrowed(ast_kind),
    })
  }

  /// [`Reader::entry`] borrowing name/signature straight from the encoded bytes — the
  /// pack-replay decode, which materializes no strings at all (`ast_kind` was already an
  /// interned static).
  fn entry_view(&mut self) -> io::Result<OutlineEntry<'a>> {
    let role = tag_role(self.u8()?)?;
    let symbol_type = tag_symbol_type(self.u8()?)?;
    let name = self.str_borrowed()?;
    let byte_start = self.u32()? as usize;
    let byte_end = self.u32()? as usize;
    let start = SourcePosition {
      line: self.u32()? as usize,
      column: self.u32()? as usize,
    };
    let end = SourcePosition {
      line: self.u32()? as usize,
      column: self.u32()? as usize,
    };
    let signature = self.str_borrowed()?;
    let ast_kind = intern_kind(self.str_borrowed()?);
    Ok(OutlineEntry {
      role,
      symbol_type,
      name: std::borrow::Cow::Borrowed(name),
      range: SourceRange {
        byte_offset: byte_start..byte_end,
        start,
        end,
      },
      signature: std::borrow::Cow::Borrowed(signature),
      ast_kind: std::borrow::Cow::Borrowed(ast_kind),
    })
  }
}

/// A product decoded as **views into its encoded bytes** — the pack-replay form. No owned
/// strings: names, signatures, and qualifiers borrow the mapped pack; only the small view
/// vectors allocate. Item strings ride in `OutlineItem<'a>`'s existing `Cow` lifetime.
pub struct ProductView<'a> {
  pub source_size: u64,
  pub source_mtime_ns: u64,
  pub source_xxh3: u64,
  pub grammar_digest: u64,
  pub error_nodes: u32,
  pub error_bytes: u64,
  pub error_spans: Vec<(u32, u32)>,
  /// Parser-swallow recoveries (v20) — see `FileProduct::swallows`.
  pub swallows: Vec<SwallowRecovery>,
  /// Top-level cuts (v22), raw LEB128 deltas — decode with [`Cuts::new`].
  pub cuts: &'a [u8],
  pub items: Vec<OutlineItem<'a>>,
  pub refs: Vec<RefView<'a>>,
  /// Per-entity parameter lists, borrowed (see `FileProduct::entity_params`).
  pub entity_params: EntityParamsView<'a>,
  /// Borrowed twin of `FileProduct::returns` (v15).
  pub returns: Vec<(&'a str, &'a str)>,
  /// Borrowed twin of `FileProduct::signatures` (v16).
  pub signatures: Vec<SignatureView<'a>>,
  /// Borrowed twin of `FileProduct::requests` (v17).
  pub requests: Vec<RequestView<'a>>,
}

/// One reference occurrence as a borrowed view (see [`ProductRef`] for field semantics).
/// Receiver typing is decoded eagerly (two option-tagged slices — no allocation); the
/// argument records stay as raw encoded bytes decoded on demand via [`RefView::args`] — the
/// replay path applies millions of refs and must never pay for records it doesn't read.
#[derive(Clone, Copy)]
pub struct RefView<'a> {
  pub from_entity_index: u32,
  pub name: &'a str,
  pub kind: u8,
  pub start: u32,
  pub end: u32,
  pub qualifier: Option<&'a str>,
  pub form: u8,
  pub alias: Option<&'a str>,
  pub receiver: Option<&'a str>,
  pub receiver_type: Option<&'a str>,
  pub receiver_type_origin: u8,
  /// See `ProductRef::call_shape`.
  pub call_shape: u32,
  /// Argument records: encoded bytes (the replay path, decoded lazily) or a borrow of the
  /// owned records (the just-parsed bridge) — one accessor serves both.
  args: ArgsSrc<'a>,
}

#[derive(Clone, Copy)]
enum ArgsSrc<'a> {
  Encoded { bytes: &'a [u8], count: u16 },
  Owned(&'a [ProductArg]),
  Raw(&'a [crate::references::RawArg<'a>]),
}

/// One decoded argument view.
#[derive(Clone, Copy)]
pub struct ArgView<'a> {
  pub index: u16,
  pub class: u8,
  pub kw_name: Option<&'a str>,
  pub expr: Option<&'a str>,
}

impl<'a> RefView<'a> {
  /// Borrow directly from freshly extracted [`RefParts`] without encoding/decoding.
  pub(crate) fn from_ref_parts(r: &'a RefParts<'a>) -> Self {
    Self {
      from_entity_index: r.from_entity_index,
      name: r.name.as_ref(),
      kind: r.kind,
      start: r.start,
      end: r.end,
      qualifier: r.qualifier.as_deref(),
      form: r.form,
      alias: r.alias.as_deref(),
      receiver: r.receiver.as_deref(),
      receiver_type: r.receiver_type,
      receiver_type_origin: r.receiver_type_origin,
      call_shape: r.call_shape,
      args: ArgsSrc::Raw(&r.args),
    }
  }

  /// Bridge an owned ref into the shared apply path, argument records included (borrowed).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn bridge(
    from_entity_index: u32,
    name: &'a str,
    kind: u8,
    start: u32,
    end: u32,
    qualifier: Option<&'a str>,
    form: u8,
    alias: Option<&'a str>,
    receiver: Option<&'a str>,
    receiver_type: Option<&'a str>,
    receiver_type_origin: u8,
    call_shape: u32,
    args: &'a [ProductArg],
  ) -> Self {
    Self {
      from_entity_index,
      name,
      kind,
      start,
      end,
      qualifier,
      form,
      alias,
      receiver,
      receiver_type,
      call_shape,
      receiver_type_origin,
      args: ArgsSrc::Owned(args),
    }
  }

  /// Decode the argument records on demand. Errors surface as an early end (the encoder and
  /// the eager decoder guarantee well-formed bytes; a torn read yields fewer records, never
  /// junk).
  pub fn args(&self) -> impl Iterator<Item = ArgView<'a>> + 'a {
    let (bytes, count, owned, raw): (
      &'a [u8],
      u16,
      &'a [ProductArg],
      &'a [crate::references::RawArg<'a>],
    ) = match self.args {
      ArgsSrc::Encoded { bytes, count } => (bytes, count, &[], &[]),
      ArgsSrc::Owned(records) => (&[], 0, records, &[]),
      ArgsSrc::Raw(records) => (&[], 0, &[], records),
    };
    let mut r = Reader { bytes, off: 0 };
    let encoded = (0..count).map_while(move |_| {
      let index = r.u16().ok()?;
      let class = r.u8().ok()?;
      let kw_name = if r.u8().ok()? != 0 {
        Some(r.str_borrowed().ok()?)
      } else {
        None
      };
      let expr = if r.u8().ok()? != 0 {
        Some(r.str_borrowed().ok()?)
      } else {
        None
      };
      Some(ArgView {
        index,
        class,
        kw_name,
        expr,
      })
    });
    encoded
      .chain(owned.iter().map(|arg| ArgView {
        index: arg.index,
        class: arg.class,
        kw_name: arg.kw_name.as_deref(),
        expr: arg.expr.as_deref(),
      }))
      .chain(raw.iter().map(|arg| ArgView {
        index: arg.index,
        class: arg.class as u8,
        kw_name: arg.kw_name.as_deref(),
        expr: arg.expr.as_deref(),
      }))
  }

  pub fn args_len(&self) -> usize {
    match self.args {
      ArgsSrc::Encoded { count, .. } => count as usize,
      ArgsSrc::Owned(records) => records.len(),
      ArgsSrc::Raw(records) => records.len(),
    }
  }
}

/// The stat stamp of an encoded product, read from its fixed header — magic and format
/// version checked, nothing decoded. `None` for foreign or torn bytes (treat as cache miss).
pub fn peek_product_stamps(bytes: &[u8]) -> Option<(u64, u64)> {
  if bytes.len() < 44 || &bytes[0..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  Some((
    u64::from_le_bytes(bytes[8..16].try_into().ok()?),
    u64::from_le_bytes(bytes[16..24].try_into().ok()?),
  ))
}
/// Unsigned LEB128.
fn push_leb(buf: &mut Vec<u8>, mut value: u32) {
  loop {
    let byte = (value & 0x7f) as u8;
    value >>= 7;
    if value == 0 {
      buf.push(byte);
      return;
    }
    buf.push(byte | 0x80);
  }
}

/// The v22 cuts section: count, then per child LEB128 of `delta << 1 | has_error`, deltas
/// between ascending start offsets.
fn push_cuts(buf: &mut Vec<u8>, cuts: &[(u32, bool)]) {
  push_u32(buf, cuts.len() as u32);
  let mut prev = 0u32;
  for &(cut, has_error) in cuts {
    let mut delta = (cut.wrapping_sub(prev) << 1) | u32::from(has_error);
    prev = cut;
    loop {
      let byte = (delta & 0x7f) as u8;
      delta >>= 7;
      if delta == 0 {
        buf.push(byte);
        break;
      }
      buf.push(byte | 0x80);
    }
  }
}

/// Decode a cuts section starting at `off`; returns the raw section bytes (past the count)
/// and the offset after it. Bounds-checked: a truncated delta is a corrupt product.
fn cuts_section(bytes: &[u8], off: usize) -> io::Result<(&[u8], usize)> {
  let count = bytes
    .get(off..off + 4)
    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    .ok_or_else(|| corrupt("truncated product"))?;
  let start = off + 4;
  let mut at = start;
  for _ in 0..count {
    loop {
      let byte = *bytes.get(at).ok_or_else(|| corrupt("truncated cuts"))?;
      at += 1;
      if byte & 0x80 == 0 {
        break;
      }
    }
  }
  Ok((&bytes[start..at], at))
}

/// Iterate a cuts section as `(absolute start offset, has_error)`, ascending.
#[derive(Clone, Copy)]
pub struct Cuts<'a> {
  raw: &'a [u8],
  at: usize,
  prev: u32,
}

impl Iterator for Cuts<'_> {
  type Item = (u32, bool);
  fn next(&mut self) -> Option<(u32, bool)> {
    if self.at >= self.raw.len() {
      return None;
    }
    let mut packed = 0u32;
    let mut shift = 0u32;
    loop {
      let byte = *self.raw.get(self.at)?;
      self.at += 1;
      packed |= u32::from(byte & 0x7f) << shift;
      if byte & 0x80 == 0 {
        break;
      }
      shift += 7;
      if shift > 28 {
        return None;
      }
    }
    self.prev = self.prev.wrapping_add(packed >> 1);
    Some((self.prev, packed & 1 == 1))
  }
}

impl<'a> Cuts<'a> {
  pub fn new(raw: &'a [u8]) -> Self {
    Cuts { raw, at: 0, prev: 0 }
  }
  pub fn is_empty(&self) -> bool {
    self.raw.is_empty()
  }
}

/// The top-level cuts of a v22 product, straight from the header — no item or reference
/// decoding. `None` for any other format generation or a truncated product.
pub fn peek_product_cuts(bytes: &[u8]) -> Option<Cuts<'_>> {
  if bytes.len() < 52 || &bytes[0..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  let (raw, _) = cuts_section(bytes, 56).ok()?;
  Some(Cuts::new(raw))
}

/// One reference row read straight from the product's reference section — the fields a
/// call-shape filter and a symbol-attribution need, borrowed, no outline decoded and no
/// vector built. Argument records are skipped, not decoded.
#[derive(Clone, Copy, Debug)]
pub struct RefRow<'a> {
  pub from_entity_index: u32,
  pub name: &'a str,
  pub kind: u8,
  pub form: u8,
  pub has_qualifier: bool,
  pub start: u32,
  pub end: u32,
  pub call_shape: u32,
}

/// Lazy iterator over a product's reference rows ([`peek_product_refs`]).
pub struct RefRows<'a> {
  r: Reader<'a>,
  remaining: usize,
}

impl<'a> Iterator for RefRows<'a> {
  type Item = RefRow<'a>;
  fn next(&mut self) -> Option<RefRow<'a>> {
    if self.remaining == 0 {
      return None;
    }
    self.remaining -= 1;
    let r = &mut self.r;
    let from_entity_index = r.u32().ok()?;
    let name = r.str_borrowed().ok()?;
    let kind = r.u8().ok()?;
    let start = r.u32().ok()?;
    let end = r.u32().ok()?;
    let form = r.u8().ok()?;
    let has_qualifier = r.u8().ok()? != 0;
    if has_qualifier {
      r.str_borrowed().ok()?;
    }
    if r.u8().ok()? != 0 {
      r.str_borrowed().ok()?; // alias
    }
    let flags = r.u8().ok()?;
    let call_shape = r.leb().ok()?;
    if flags & 1 != 0 {
      r.str_borrowed().ok()?; // receiver
    }
    if flags & 2 != 0 {
      r.str_borrowed().ok()?; // receiver type
      r.u8().ok()?; // origin
    }
    let args = if flags & 4 != 0 { r.u16().ok()? } else { 0 };
    for _ in 0..args {
      r.u16().ok()?;
      r.u8().ok()?;
      if r.u8().ok()? != 0 {
        r.str_borrowed().ok()?;
      }
      if r.u8().ok()? != 0 {
        r.str_borrowed().ok()?;
      }
    }
    Some(RefRow {
      from_entity_index,
      name,
      kind,
      form,
      has_qualifier,
      start,
      end,
      call_shape,
    })
  }
}

/// The reference rows of a v22 product, straight from the header's section offset — no
/// outline decoded, no allocation. `None` for any other format generation or a truncated
/// product.
pub fn peek_product_refs(bytes: &[u8]) -> Option<RefRows<'_>> {
  if bytes.len() < 56 || &bytes[0..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  let refs_off = u32::from_le_bytes(bytes[52..56].try_into().ok()?) as usize;
  let mut r = Reader { bytes, off: refs_off };
  let remaining = r.count().ok()?;
  Some(RefRows { r, remaining })
}


/// The content digest (`xxh3` of the source bytes) from the product header — the identity
/// staged validation compares when stat alone cannot be trusted.
pub fn peek_product_digest(bytes: &[u8]) -> Option<u64> {
  if bytes.len() < 44 || &bytes[0..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  Some(u64::from_le_bytes(bytes[24..32].try_into().ok()?))
}

/// The grammar-generation digest from a v8 product header (offset 32) — the identity that
/// invalidates products whose grammar has since been edited/bumped.
pub fn peek_product_grammar_digest(bytes: &[u8]) -> Option<u64> {
  if bytes.len() < 44 || &bytes[0..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  Some(u64::from_le_bytes(bytes[32..40].try_into().ok()?))
}

/// The residual parse-error node count a cached product recorded (v9 header, offset 40..44).
/// `0` = clean; the replay paths sum it into `IndexReport::error_nodes` and count files with
/// any errors into `error_files`.
pub fn peek_product_error_nodes(bytes: &[u8]) -> Option<u32> {
  if bytes.len() < 44 || &bytes[0..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  Some(u32::from_le_bytes(bytes[40..44].try_into().ok()?))
}

/// Validate an encoded product without materializing anything: the exact walk
/// [`decode_product_view`] performs — every bounds check, tag check, and UTF-8 check —
/// with zero allocations. The pack-replay producer runs this so a corrupt entry still
/// falls back to a re-parse, while the (validated) real decode happens once, at apply.
/// The affected-byte count from a v11 header (offset 44..52) — replay paths sum it into
/// `IndexReport::error_bytes` beside the node count.
/// The parser-swallow recoveries of a product without decoding it (v20; see
/// `FileProduct::swallows`): skips the fixed header and the error-span list — the
/// health report's per-file structural signal, cheap enough for a whole-pack sweep.
pub fn peek_product_swallows(bytes: &[u8]) -> Option<Vec<SwallowRecovery>> {
  if bytes.len() < 8 || &bytes[..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  // magic 4 + version 4 + size 8 + mtime 8 + xxh3 8 + grammar 8 + error_nodes 4 + error_bytes 8
  let mut r = Reader { bytes, off: 52 };
  let span_count = r.count().ok()?;
  for _ in 0..span_count {
    r.u32().ok()?;
    r.u32().ok()?;
  }
  read_swallows(&mut r).ok()
}

fn read_swallows(r: &mut Reader<'_>) -> io::Result<Vec<SwallowRecovery>> {
  let count = r.count()?;
  let mut swallows = Vec::with_capacity(count.min(16));
  for _ in 0..count {
    swallows.push(SwallowRecovery {
      start: r.u32()?,
      lifted: r.u32()?,
    });
  }
  Ok(swallows)
}

pub fn peek_product_error_bytes(bytes: &[u8]) -> Option<u64> {
  if bytes.len() < 52 || &bytes[0..4] != PRODUCT_MAGIC {
    return None;
  }
  if u32::from_le_bytes(bytes[4..8].try_into().ok()?) != PRODUCT_FORMAT_VERSION {
    return None;
  }
  Some(u64::from_le_bytes(bytes[44..52].try_into().ok()?))
}

pub fn validate_product(bytes: &[u8]) -> bool {
  // ONE decoder. This used to be a hand-rolled byte walker mirroring the layout — and it
  // silently fell behind the v14/v15 reference extras (flags byte, args, entity params,
  // returns): every product with references failed validation and re-parsed, so incremental
  // builds re-extracted ~80% of the tree for weeks while cold builds looked fine. The view
  // decoder is exact by construction and allocates only the item/ref vectors.
  decode_product_view(bytes).is_ok()
}

/// Decode a product as views over `bytes` (see [`ProductView`]). Same validation as
/// [`decode_product`]; allocates only the item/ref vectors.
pub fn decode_product_view(bytes: &[u8]) -> io::Result<ProductView<'_>> {
  let mut r = Reader { bytes, off: 0 };
  if r.take(4)? != PRODUCT_MAGIC {
    return Err(corrupt("bad product magic"));
  }
  let version = r.u32()?;
  if version != PRODUCT_FORMAT_VERSION {
    return Err(corrupt("product from a different format generation"));
  }
  let source_size = r.u64()?;
  let source_mtime_ns = r.u64()?;
  let source_xxh3 = r.u64()?;
  let grammar_digest = r.u64()?;
  let error_nodes = r.u32()?;
  let error_bytes = r.u64()?;
  let refs_off = r.u32()? as usize;
  let (cuts_raw, after_cuts) = cuts_section(bytes, r.off)?;
  r.off = after_cuts;
  let span_count = r.count()?;
  let mut error_spans = Vec::with_capacity(span_count.min(16));
  for _ in 0..span_count {
    error_spans.push((r.u32()?, r.u32()?));
  }
  let swallows = read_swallows(&mut r)?;
  let item_count = r.count()?;
  let mut items = Vec::with_capacity(item_count);
  for _ in 0..item_count {
    let entry = r.entry_view()?;
    let flags = r.u8()?;
    let member_count = r.count()?;
    let mut members = Vec::with_capacity(member_count);
    for _ in 0..member_count {
      let entry = r.entry_view()?;
      let is_public = r.u8()? & 1 != 0;
      members.push(OutlineMember { entry, is_public });
    }
    items.push(OutlineItem {
      entry,
      is_import: flags & 1 != 0,
      is_exported: flags & 2 != 0,
      members,
    });
  }
  if r.off != refs_off {
    return Err(corrupt("reference section offset disagrees with the layout"));
  }
  let ref_count = r.count()?;
  let mut refs = Vec::with_capacity(ref_count);
  for _ in 0..ref_count {
    let from_entity_index = r.u32()?;
    let name = r.str_borrowed()?;
    let kind = r.u8()?;
    let start = r.u32()?;
    let end = r.u32()?;
    let form = r.u8()?;
    let qualifier = if r.u8()? != 0 {
      Some(r.str_borrowed()?)
    } else {
      None
    };
    let alias = if r.u8()? != 0 {
      Some(r.str_borrowed()?)
    } else {
      None
    };
    let flags = r.u8()?;
    let call_shape = r.leb()?;
    let receiver = if flags & 1 != 0 {
      Some(r.str_borrowed()?)
    } else {
      None
    };
    let (receiver_type, receiver_type_origin) = if flags & 2 != 0 {
      (Some(r.str_borrowed()?), r.u8()?)
    } else {
      (None, 0xFF)
    };
    // Args stay encoded: remember the region, skip past it.
    let args_count = if flags & 4 != 0 { r.u16()? } else { 0 };
    let args_start = r.off;
    for _ in 0..args_count {
      r.u16()?;
      r.u8()?;
      if r.u8()? != 0 {
        r.str_borrowed()?;
      }
      if r.u8()? != 0 {
        r.str_borrowed()?;
      }
    }
    let args_bytes = &bytes[args_start..r.off];
    refs.push(RefView {
      from_entity_index,
      name,
      kind,
      start,
      end,
      qualifier,
      form,
      alias,
      receiver,
      receiver_type,
      receiver_type_origin,
      call_shape,
      args: ArgsSrc::Encoded {
        bytes: args_bytes,
        count: args_count,
      },
    });
  }
  let entity_param_count = r.count()?;
  let mut entity_params = Vec::with_capacity(entity_param_count.min(1024));
  for _ in 0..entity_param_count {
    let entity = r.u32()?;
    let param_count = r.count()?;
    let mut params = Vec::with_capacity(param_count.min(64));
    for _ in 0..param_count {
      let name = r.str_borrowed()?;
      let ty = if r.u8()? != 0 {
        Some(r.str_borrowed()?)
      } else {
        None
      };
      params.push((name, ty));
    }
    entity_params.push((entity, params));
  }
  let return_count = r.count()?;
  let mut returns = Vec::with_capacity(return_count.min(1024));
  for _ in 0..return_count {
    let name = r.str_borrowed()?;
    let ret = r.str_borrowed()?;
    returns.push((name, ret));
  }
  let signature_count = r.count()?;
  let mut signatures = Vec::with_capacity(signature_count.min(1024));
  for _ in 0..signature_count {
    let entity_index = r.u32()?;
    let shingles = r.u32()?;
    let sketch = r.take(crate::signature::BINS)?;
    signatures.push(SignatureView {
      entity_index,
      shingles,
      sketch,
    });
  }
  let request_count = r.count()?;
  let mut requests = Vec::with_capacity(request_count.min(1024));
  for _ in 0..request_count {
    let from_entity_index = r.u32()?;
    let start = r.u32()?;
    let end = r.u32()?;
    let method = r.str_borrowed()?;
    let path = r.str_borrowed()?;
    requests.push(RequestView {
      from_entity_index,
      method,
      path,
      start,
      end,
    });
  }
  if r.off != bytes.len() {
    return Err(corrupt("trailing bytes after product"));
  }
  Ok(ProductView {
    source_size,
    source_mtime_ns,
    source_xxh3,
    grammar_digest,
    error_nodes,
    error_bytes,
    error_spans,
    swallows,
    cuts: cuts_raw,
    items,
    refs,
    entity_params,
    returns,
    signatures,
    requests,
  })
}

pub fn decode_product(bytes: &[u8]) -> io::Result<FileProduct> {
  let mut r = Reader { bytes, off: 0 };
  if r.take(4)? != PRODUCT_MAGIC {
    return Err(corrupt("bad product magic"));
  }
  let version = r.u32()?;
  if version != PRODUCT_FORMAT_VERSION {
    return Err(corrupt("product from a different format generation"));
  }
  let source_size = r.u64()?;
  let source_mtime_ns = r.u64()?;
  let source_xxh3 = r.u64()?;
  let grammar_digest = r.u64()?;
  let error_nodes = r.u32()?;
  let error_bytes = r.u64()?;
  let refs_off = r.u32()? as usize;
  let (cuts_raw, after_cuts) = cuts_section(bytes, r.off)?;
  r.off = after_cuts;
  let span_count = r.count()?;
  let mut error_spans = Vec::with_capacity(span_count.min(16));
  for _ in 0..span_count {
    error_spans.push((r.u32()?, r.u32()?));
  }
  let swallows = read_swallows(&mut r)?;
  let item_count = r.count()?;
  let mut items = Vec::with_capacity(item_count);
  for _ in 0..item_count {
    let entry = r.entry()?;
    let flags = r.u8()?;
    let member_count = r.count()?;
    let mut members = Vec::with_capacity(member_count);
    for _ in 0..member_count {
      let entry = r.entry()?;
      let is_public = r.u8()? & 1 != 0;
      members.push(OutlineMember { entry, is_public });
    }
    items.push(OutlineItem {
      entry,
      is_import: flags & 1 != 0,
      is_exported: flags & 2 != 0,
      members,
    });
  }
  if r.off != refs_off {
    return Err(corrupt("reference section offset disagrees with the layout"));
  }
  let ref_count = r.count()?;
  let mut refs = Vec::with_capacity(ref_count);
  for _ in 0..ref_count {
    let from_entity_index = r.u32()?;
    let name = r.str()?;
    let kind = r.u8()?;
    let start = r.u32()?;
    let end = r.u32()?;
    let form = r.u8()?;
    let qualifier = if r.u8()? != 0 { Some(r.str()?) } else { None };
    let alias = if r.u8()? != 0 { Some(r.str()?) } else { None };
    let flags = r.u8()?;
    let call_shape = r.leb()?;
    let receiver = if flags & 1 != 0 { Some(r.str()?) } else { None };
    let (receiver_type, receiver_type_origin) = if flags & 2 != 0 {
      (Some(r.str()?), r.u8()?)
    } else {
      (None, 0xFF)
    };
    let arg_count = if flags & 4 != 0 { r.u16()? as usize } else { 0 };
    let mut args = Vec::with_capacity(arg_count.min(64));
    for _ in 0..arg_count {
      let index = r.u16()?;
      let class = r.u8()?;
      let kw_name = if r.u8()? != 0 { Some(r.str()?) } else { None };
      let expr = if r.u8()? != 0 { Some(r.str()?) } else { None };
      args.push(ProductArg {
        index,
        class,
        kw_name,
        expr,
      });
    }
    refs.push(ProductRef {
      from_entity_index,
      name,
      kind,
      start,
      end,
      qualifier,
      form,
      alias,
      receiver,
      receiver_type,
      receiver_type_origin,
      call_shape,
      args,
    });
  }
  let entity_param_count = r.count()?;
  let mut entity_params = Vec::with_capacity(entity_param_count.min(1024));
  for _ in 0..entity_param_count {
    let entity = r.u32()?;
    let param_count = r.count()?;
    let mut params = Vec::with_capacity(param_count.min(64));
    for _ in 0..param_count {
      let name = r.str()?;
      let ty = if r.u8()? != 0 { Some(r.str()?) } else { None };
      params.push((name, ty));
    }
    entity_params.push((entity, params));
  }
  let return_count = r.count()?;
  let mut returns = Vec::with_capacity(return_count.min(1024));
  for _ in 0..return_count {
    let name = r.str()?;
    let ret = r.str()?;
    returns.push((name, ret));
  }
  let signature_count = r.count()?;
  let mut signatures = Vec::with_capacity(signature_count.min(1024));
  for _ in 0..signature_count {
    let entity_index = r.u32()?;
    let shingles = r.u32()?;
    let sketch: [u8; crate::signature::BINS] = r
      .take(crate::signature::BINS)?
      .try_into()
      .map_err(|_| corrupt("signature sketch width"))?;
    signatures.push(ProductSignature {
      entity_index,
      shingles,
      sketch,
    });
  }
  let request_count = r.count()?;
  let mut requests = Vec::with_capacity(request_count.min(1024));
  for _ in 0..request_count {
    let from_entity_index = r.u32()?;
    let start = r.u32()?;
    let end = r.u32()?;
    let method = r.str()?;
    let path = r.str()?;
    requests.push(ProductRequest {
      from_entity_index,
      method,
      path,
      start,
      end,
    });
  }
  if r.off != bytes.len() {
    return Err(corrupt("trailing bytes after product"));
  }
  Ok(FileProduct {
    version,
    source_size,
    source_mtime_ns,
    source_xxh3,
    grammar_digest,
    error_nodes,
    error_bytes,
    error_spans,
    swallows,
    cuts: Cuts::new(cuts_raw).collect(),
    items,
    refs,
    entity_params,
    returns,
    signatures,
    requests,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::OutlineExtractor;
  use vorpal_language::SupportLang;

  /// Structural equality for products (the model types don't derive `PartialEq`).
  fn assert_products_equal(a: &FileProduct, b: &FileProduct) {
    assert_eq!(a.version, b.version);
    assert_eq!(a.source_size, b.source_size);
    assert_eq!(a.source_mtime_ns, b.source_mtime_ns);
    assert_eq!(a.error_spans, b.error_spans);
    assert_eq!(a.swallows, b.swallows);
    assert_eq!(a.refs, b.refs);
    assert_eq!(a.items.len(), b.items.len());
    for (x, y) in a.items.iter().zip(&b.items) {
      assert_entries_equal(&x.entry, &y.entry);
      assert_eq!(x.is_import, y.is_import);
      assert_eq!(x.is_exported, y.is_exported);
      assert_eq!(x.members.len(), y.members.len());
      for (m, n) in x.members.iter().zip(&y.members) {
        assert_entries_equal(&m.entry, &n.entry);
        assert_eq!(m.is_public, n.is_public);
      }
    }
  }

  fn assert_entries_equal(a: &OutlineEntry<'_>, b: &OutlineEntry<'_>) {
    assert_eq!(a.role, b.role);
    assert_eq!(a.symbol_type, b.symbol_type);
    assert_eq!(a.name, b.name);
    assert_eq!(a.range, b.range);
    assert_eq!(a.signature, b.signature);
    assert_eq!(a.ast_kind, b.ast_kind);
  }

  #[test]
  fn round_trips_real_extractions_bit_exactly() {
    let extractor = OutlineExtractor::new().expect("rules compile");
    let sources: &[(&str, &str)] = &[
      (
        "a.rs",
        "impl<T: Clone> Kg<T> {\n  pub fn löad(&self) -> Self {\n    self.hélper();\n    Vec::new()\n  }\n}\nuse std::fs;\n",
      ),
      (
        "b.ts",
        "import { x } from \"./util\";\nexport class Ünïcode extends Base { m() { this.n(); } }\n",
      ),
      (
        "c.py",
        "from util import helper\nclass A:\n  def m(self):\n    helper()\n",
      ),
      ("d.json", "{\"key\": [1, 2]}\n"),
      ("empty.rs", ""),
    ];
    let _ = SupportLang::Rust; // anchor the language crate for the extractor's dispatch
    for (path, source) in sources {
      let Some(mut product) = extractor.extract_product(path, source) else {
        continue;
      };
      // Stamp as a persisting caller would; extreme values must survive the trip.
      product.source_size = source.len() as u64;
      product.source_mtime_ns = u64::MAX - 1;
      let bytes = encode_product(&product);
      let decoded = decode_product(&bytes).expect("round trip decodes");
      assert_products_equal(&product, &decoded);
      // Encoding is deterministic.
      assert_eq!(bytes, encode_product(&decoded), "{path}");
    }
  }

  #[test]
  fn rejects_corruption_truncation_and_foreign_versions() {
    let extractor = OutlineExtractor::new().expect("rules compile");
    let product = extractor
      .extract_product("t.rs", "pub fn a() { b(); }\nstruct S { f: Vec<u8> }\n")
      .expect("extracts");
    let bytes = encode_product(&product);
    assert!(decode_product(&bytes).is_ok());

    // Every strict prefix must error, never panic.
    for len in 0..bytes.len() {
      assert!(
        decode_product(&bytes[..len]).is_err(),
        "prefix {len} decoded"
      );
    }
    // Trailing garbage is rejected (a torn write can duplicate tails).
    let mut long = bytes.clone();
    long.push(0);
    assert!(decode_product(&long).is_err());
    // Wrong magic and wrong version are cache misses, not panics.
    let mut wrong_magic = bytes.clone();
    wrong_magic[0] ^= 0xFF;
    assert!(decode_product(&wrong_magic).is_err());
    let mut wrong_version = bytes.clone();
    wrong_version[4] ^= 0xFF;
    assert!(decode_product(&wrong_version).is_err());
    // A corrupt huge count fails fast instead of allocating unboundedly. The error-span
    // count sits after magic(4) + version(4) + stat stamp(16) + digest(8) +
    // grammar_digest(8) + error_nodes(4) + error_bytes(8) — v11 header layout.
    let mut huge_count = bytes.clone();
    huge_count[52..56].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_product(&huge_count).is_err());
  }

  /// The two encoders — [`encode_product_into`] over the owned product and
  /// [`encode_parts_into`] over borrowed parts — must produce IDENTICAL bytes for the same
  /// extraction: the streaming path ships parts-encoded bytes as the cache/pack truth. The
  /// battery covers every optional section: typed receivers, kwargs args, returns, entity
  /// params (Python), a ≥32-token callable (near-clone signature section), parse errors
  /// (error spans), unicode, and an empty file.
  #[test]
  fn parts_encoding_is_byte_identical_to_owned_encoding() {
    let extractor = OutlineExtractor::new().expect("rules compile");
    let sources: &[(&str, &str)] = &[
      (
        "a.rs",
        "impl<T: Clone> Kg<T> {\n  pub fn löad(&self) -> Self {\n    self.hélper();\n    Vec::new()\n  }\n}\nuse std::fs;\n",
      ),
      (
        "b.ts",
        "import { x } from \"./util\";\nexport class Ünïcode extends Base { m() { this.n(); } }\n",
      ),
      (
        "rich.py",
        "def make(a: int, b: str) -> Widget:\n    w = Widget()\n    w.paint(color=a, depth=b)\n    return w\n\nclass Widget:\n    def paint(self, color, depth):\n        helper(color)\n",
      ),
      (
        "sig.rs",
        "pub fn long_one(a: u32, b: u32, c: u32) -> u32 {\n  let x = a + b + c;\n  let y = x * a + b;\n  let z = y - c + a * b;\n  let w = z + x + y + a + b + c;\n  w + x + y + z\n}\n",
      ),
      ("broken.rs", "fn broken( {{{ 111\n"),
      ("d.json", "{\"key\": [1, 2]}\n"),
      ("empty.rs", ""),
    ];
    let _ = SupportLang::Rust;
    let mut checked = 0usize;
    for (path, source) in sources {
      let Some(mut owned) = extractor.extract_product(path, source) else {
        continue;
      };
      owned.source_size = source.len() as u64;
      owned.source_mtime_ns = 7;
      let via_owned = encode_product(&owned);
      let mut via_parts = Vec::new();
      let stats = extractor
        .extract_product_encoded(path, source, source.len() as u64, 7, &mut via_parts)
        .expect("extractable above, so encodable here");
      assert_eq!(via_parts, via_owned, "{path}: parts encoding diverged");
      assert_eq!(stats.error_nodes, owned.error_nodes, "{path}");
      assert_eq!(stats.error_bytes, owned.error_bytes, "{path}");
      checked += 1;
    }
    assert!(checked >= 6, "battery shrank to {checked} — extraction broke?");
  }

  #[test]
  fn call_and_bare_tags_match_the_encoders() {
    assert_eq!(refkind_tag(RefKind::Call), CALL_REF_TAG);
    assert_eq!(refform_tag(RefForm::Bare), BARE_FORM_TAG);
  }
}
