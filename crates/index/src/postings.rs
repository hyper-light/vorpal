//! The persisted lexical tier (IMPROVEMENTS #9, upgraded to BM25F in v3, Block-Max WAND
//! in v4, and **Iterative BP Graph Bisection + Adaptive SIMD-BP16 + VBMW** in v5, Wave C2): a
//! multi-field token → `(bp_id, tf0, tf1, tf2)` posting index serving BOTH:
//!
//! 1. **Exact/subset name lookup** (`Postings::candidates`): AND intersection strictly over
//!    Field 0 (`tf0 > 0`, node name tokens only) in BP-reordered space, mapped back to
//!    sorted original `node_id`s — **100% bit-identical** to the exhaustive name scan.
//! 2. **Exact Variable-Size Block-Max WAND Multi-Field Robertson BM25F** (`Postings::bm25_ranked`
//!    / `Postings::bm25_ranked_with_bridge`, Ding & Suel SIGIR 2011 + Mallia et al. SIGIR
//!    2017 VBMW + Dhulipala et al. KDD 2016 BP + Lemire & Boytsov SIMD-BP):
//!    - Field 0 (`name`, weight 2.0), Field 1 (`context`, weight 1.0), Field 2 (`sketch`, 1.0).
//!    - **Iterative BP doc-id reordering** (zero runtime recursion): groups files sharing
//!      subsystem vocabulary contiguously via deterministic level-by-level log-gap bipartite
//!      graph bisection, collapsing posting deltas with RLE-compressed `bp_runs`.
//!    - **Adaptive SIMD-BP16 / LEB128 bitpacking**: picks per-block minimum of 16-gap
//!      fixed-width SIMD bitpacking vs compact delta-varint + packed TF column.
//!    - **Iterative Variable-Size BMW (`VBMW`)**: explicit-stack splitting of 128-doc blocks
//!      down to 32-doc blocks whenever splitting cuts wasted upper-bound area
//!      `W(B) = |B|·max(B) - Σ(B)` by ≥ 50% (zero arbitrary score cutoffs, zero recursion),
//!      preserving **100% bit-identical** BM25F ranking vs exhaustive!
//!
//! Layout (`postings.bin` v11, little-endian, deterministic, atomic tmp+rename):
//!   `[VPST][version u32 = 11][stamp u64][node_count u64][doc_count u64]`
//!   `[avgdl_0 f64][avgdl_1 f64][avgdl_2 f64][token_count u64]`
//!   `doc_lengths_bp: node_count × [u8; 4]` (lengths indexed by `bp_id`)
//!   `bp_run_count: u64`, `bp_runs: bp_run_count × { orig_start u32, len u32 }` (RLE bijection `bp_id → orig_node_id`)
//!   `token_table: token_count × { token_len u16, token bytes (raw tokens + '\x01'-prefixed canonical stems), df u32, max_tf_score f32, block_start u32, block_count u32 }`
//!   `blocks_count u64`
//!   `blocks: blocks_count × { max_doc_id u32, max_block_tf f32, payload_offset u64, count_flags u32 }`
//!   `payload: adaptive SIMD-BP16 mini-frame bitpacked / LEB128 varint doc_ids + packed [tf0, tf1, tf2, tf3] column`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::Path;

use rayon::prelude::*;
use vorpal_ann::tokenize;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::sketch::{FastMap, FastSet, SketchSidecar, for_each_token, is_test_path};

const MAGIC: &[u8; 4] = b"VPST";
pub(crate) const VERSION: u32 = 11;
/// Leading control byte prefixing index-time canonical English stems in `postings.bin`
/// (`"\x01allocat"`, `"\x01interrupt"`, `"\x01pag"`, `"\x01request"`). Guarantees zero
/// collision with raw identifier/prose tokens (`candidates()`, `doc_freq()`, holdout probes).
const STEM_PREFIX: char = '\x01';
/// Maximum distinct concept groups tracked in stack arrays during Block-Max WAND.
const MAX_CONCEPT_GROUPS: usize = 16;
const HEADER_BYTES: usize = 104;
/// Byte width of one little-endian serialized token directory record (`str_off: u64`, `df: u32`,
/// `max_tf_score: f32`, `block_start: u32`, `block_count: u32`) in `postings.bin` v11.
const TOKEN_META_BYTES: usize = 24;
/// Byte width of one little-endian serialized [`BlockMeta`] record in `postings.bin`.
const BLOCK_META_BYTES: usize = 20;
/// Files at or below this size validate every block's `payload_offset` on `load`; larger
/// files validate endpoints + sampled blocks so cold block pages stay un-faulted.
const FULL_VALIDATE_BLOCKS_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Maximum postings per BMW skip block (standard Lucene/PISA SIMD-BP128 width).
const BLOCK_DOCS: usize = 128;
/// Minimum VBMW sub-block width after variance-driven splitting (1 SIMD-32 group).
const MIN_VBMW_DOCS: usize = 32;
/// High flag bit in `BlockMeta::count_flags` indicating ≥1 posting in this block has `tf0 > 0`.
const BLOCK_HAS_NAME_FLAG: u32 = 1 << 16;
/// Flag bit in `BlockMeta::count_flags` indicating 16-gap SIMD-BP mini-frames (`1`) vs
/// compact LEB128 delta-varint (`0`), chosen per block as the exact byte-length minimum.
const BLOCK_BITPACK_FLAG: u32 = 1 << 17;
const BLOCK_COUNT_MASK: u32 = 0xFFFF;
/// Conservative f32 rounding headroom for Block-Max WAND upper-bound comparisons so IEEE-754
/// summation order can never falsely prune a borderline or tied top-k candidate.
const BMW_EPS: f32 = 1e-4;

/// Okapi BM25F 4-field parameters — Robertson, Zaragoza & Taylor (CIKM 2004) / Robertson &
/// Zaragoza (FnTIR 2009) / Craswell et al. (SIGIR 2001) exact half-dyadic field hierarchy:
/// - Field 0 (`name`, `w = 2.0`, `b = 0.75`): crisp exact/short identifier matches;
/// - Field 1 (`context`: container + path + signature, `w = 1.0`, `b = 0.35`): structural context;
/// - Field 2 (`sketch`: symbol doc + module/file header + callees + anchors + strings + test
///   callers, `w = 1.5`, `b = 0.35`): unified definition & module documentation/behavior;
/// - Field 3 (`anchor`: support-weighted consensus incoming-caller anchor text,
///   `w_anchor ∈ [0.0, 1.5]` self-learned per corpus in `ann.bm25.calib`, `b = 0.25`): short
///   anchor-text vocabulary harvested from non-test incoming `CALLS` callers (Brin & Page 1998;
///   Craswell et al. SIGIR 2001) with base-2 log calling-file support (`tf ∈ 1..=3`).
///
/// BMW block upper bounds (`max_block_tf`, `max_tf_score`) are computed at [`FIELD_WEIGHTS_MAX`]
/// (`w_anchor = 1.5`), guaranteeing 100% mathematically sound Block-Max WAND pruning for ANY
/// corpus-learned `w_anchor ∈ [0.0, 1.5]` without rebuilding `postings.bin`.
const BM25_K1: f32 = 1.2;
const FIELD_B: [f32; 4] = [0.75, 0.35, 0.35, 0.25];
const FIELD_WEIGHTS_MAX: [f32; 4] = [2.0, 1.0, 1.5, 1.5];
/// Neutral uncalibrated BM25F + fusion parameters (tier-independent, zero arbitrary tier splits):
/// - `w_anchor = 0.00`: statistical null hypothesis (optional Field-3 incoming-caller anchor
///   text turns on only when held-out validation proves it improves over `0.00`);
/// - `centrality_lambda = 1.00`: unit Craswell-SIGIR-2005 proportional centrality prior;
/// - `semantic_weight = 0.50`: exact `BM25F / 3` (`1.50 / 3`) auxiliary semantic share across all
///   tiers until Pass D calibrates it up (Learned, up to `BM25F / 2 = 0.75`) or down (`>= 0.25`)
///   on held-out `val`;
/// - `fusion_centrality = 0.50`: exact RRF top-10 non-hijack bound (`CUTOFF / SHARP_RRF_K = 10 / 20`)
///   until Pass C calibrates it downward on held-out `val` if lower centrality wins.
pub const DEFAULT_W_ANCHOR: f32 = 0.00;
pub const DEFAULT_CENTRALITY_LAMBDA: f32 = 1.00;
pub const DEFAULT_SEMANTIC_WEIGHT: f32 = 0.50;
pub const DEFAULT_SEMANTIC_WEIGHT_LEXICAL: f32 = DEFAULT_SEMANTIC_WEIGHT;
pub const DEFAULT_SEMANTIC_WEIGHT_LEARNED: f32 = DEFAULT_SEMANTIC_WEIGHT;
pub const DEFAULT_FUSION_CENTRALITY: f32 = 0.50;
/// Maximum specific test callers included per definition in Field 2.
const MAX_TEST_CALLERS: usize = 4;
/// Maximum out-degree for a test caller to be considered specific (not a mega-runner).
const MAX_TEST_CALLER_OUT_DEGREE: usize = 32;
/// Maximum consensus incoming-caller anchor tokens retained per primary definition in Field 3.
const MAX_CALLER_ANCHOR_TOKENS: usize = 6;
/// Maximum incoming non-test callers inspected when computing consensus caller anchor text.
const MAX_CALLER_ANCHOR_SCAN: usize = 64;

/// Warm-time per-corpus BM25F + fusion self-calibration sidecar (`ann.bm25.calib`, v3):
/// learns `(w_anchor, centrality_lambda)` for BM25F and `(semantic_weight, fusion_centrality)`
/// for multi-channel RRF fusion strictly from corpus-intrinsic zero-leakage probes (masked
/// doc-holdout + name-subset) with independent held-out validation gates.
pub(crate) const BM25_CALIB_VERSION: u32 = 3;
const BM25_CALIB_MAGIC: &[u8; 4] = b"VBM2";
pub(crate) const BM25_CALIB_FILE: &str = "ann.bm25.calib";
const BM25_CALIB_BYTES: usize = 60;

/// Pre-centrality post-SDM BM25F row `(orig_id, base_score, deg, centrality, pfkf)`.
pub(crate) type PreCentralityRow = (u32, f32, usize, f32, f32);

/// Query-time BM25F + fusion parameters learned per corpus & active semantic tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bm25Params {
  pub w_anchor: f32,
  pub centrality_lambda: f32,
  pub semantic_weight: f32,
  pub fusion_centrality: f32,
}

impl Bm25Params {
  /// Neutral tier-appropriate defaults when calibration is absent or unaccepted.
  #[inline]
  pub fn default_for_tier(is_lexical: bool) -> Self {
    Self {
      w_anchor: DEFAULT_W_ANCHOR,
      centrality_lambda: DEFAULT_CENTRALITY_LAMBDA,
      semantic_weight: if is_lexical {
        DEFAULT_SEMANTIC_WEIGHT_LEXICAL
      } else {
        DEFAULT_SEMANTIC_WEIGHT_LEARNED
      },
      fusion_centrality: DEFAULT_FUSION_CENTRALITY,
    }
  }
}

impl Default for Bm25Params {
  fn default() -> Self {
    Self::default_for_tier(true)
  }
}

/// Persisted warm-time BM25F + fusion calibration record (`ann.bm25.calib`, 60 bytes checksummed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bm25Calib {
  pub stamp: u64,
  pub w_anchor: f32,
  pub centrality_lambda: f32,
  pub semantic_weight: f32,
  pub fusion_centrality: f32,
  pub fit_probes: u32,
  pub val_probes: u32,
  pub val_mrr: f32,
  pub neutral_mrr: f32,
  pub accepted: bool,
  pub fusion_accepted: bool,
}

impl Bm25Calib {
  /// Effective query-time parameters for the active tier: each pair (`(w_anchor, lambda)` and
  /// `(semantic_weight, fusion_centrality)`) serves its learned values iff its own held-out
  /// validation gate accepted them, else the neutral defaults for `is_lexical`.
  #[inline]
  pub fn effective_params_for_tier(&self, is_lexical: bool) -> Bm25Params {
    let base = Bm25Params::default_for_tier(is_lexical);
    Bm25Params {
      w_anchor: if self.accepted {
        self.w_anchor.clamp(0.0, FIELD_WEIGHTS_MAX[3])
      } else {
        base.w_anchor
      },
      centrality_lambda: if self.accepted {
        self.centrality_lambda.clamp(0.0, 1.25)
      } else {
        base.centrality_lambda
      },
      semantic_weight: if self.fusion_accepted {
        self.semantic_weight.clamp(0.25, 1.00)
      } else {
        base.semantic_weight
      },
      fusion_centrality: if self.fusion_accepted {
        self.fusion_centrality.clamp(0.0, 0.50)
      } else {
        base.fusion_centrality
      },
    }
  }

  /// Backward-compatible lexical-default accessor for callers that only need BM25 params.
  #[inline]
  pub fn effective_params(&self) -> Bm25Params {
    self.effective_params_for_tier(true)
  }

  /// Load and checksum-verify `ann.bm25.calib` for `stamp`. Absent, torn, stale, or
  /// version-mismatched files return `None` (serving neutral defaults).
  pub fn load(dir: &Path, stamp: u64) -> Option<Self> {
    let bytes = fs::read(dir.join(BM25_CALIB_FILE)).ok()?;
    if bytes.len() != BM25_CALIB_BYTES || bytes.get(0..4)? != BM25_CALIB_MAGIC {
      return None;
    }
    let version = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?);
    let stored_stamp = u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?);
    let stored_cksum = u64::from_le_bytes(bytes.get(52..60)?.try_into().ok()?);
    if version != BM25_CALIB_VERSION
      || stored_stamp != stamp
      || stored_cksum != xxhash_rust::xxh3::xxh3_64(bytes.get(0..52)?)
    {
      return None;
    }
    let w_anchor = f32::from_le_bytes(bytes.get(16..20)?.try_into().ok()?);
    let centrality_lambda = f32::from_le_bytes(bytes.get(20..24)?.try_into().ok()?);
    let semantic_weight = f32::from_le_bytes(bytes.get(24..28)?.try_into().ok()?);
    let fusion_centrality = f32::from_le_bytes(bytes.get(28..32)?.try_into().ok()?);
    let fit_probes = u32::from_le_bytes(bytes.get(32..36)?.try_into().ok()?);
    let val_probes = u32::from_le_bytes(bytes.get(36..40)?.try_into().ok()?);
    let val_mrr = f32::from_le_bytes(bytes.get(40..44)?.try_into().ok()?);
    let neutral_mrr = f32::from_le_bytes(bytes.get(44..48)?.try_into().ok()?);
    let flags = u32::from_le_bytes(bytes.get(48..52)?.try_into().ok()?);
    if !w_anchor.is_finite()
      || !centrality_lambda.is_finite()
      || !semantic_weight.is_finite()
      || !fusion_centrality.is_finite()
      || !val_mrr.is_finite()
      || !neutral_mrr.is_finite()
    {
      return None;
    }
    Some(Self {
      stamp: stored_stamp,
      w_anchor: w_anchor.clamp(0.0, FIELD_WEIGHTS_MAX[3]),
      centrality_lambda: centrality_lambda.clamp(0.0, 1.25),
      semantic_weight: semantic_weight.clamp(0.25, 1.00),
      fusion_centrality: fusion_centrality.clamp(0.0, 0.50),
      fit_probes,
      val_probes,
      val_mrr,
      neutral_mrr,
      accepted: (flags & 1) != 0,
      fusion_accepted: (flags & 2) != 0,
    })
  }

  /// Atomically persist `ann.bm25.calib` (`tmp + rename`).
  pub fn save(&self, dir: &Path) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(BM25_CALIB_BYTES);
    bytes.extend_from_slice(BM25_CALIB_MAGIC);
    bytes.extend_from_slice(&BM25_CALIB_VERSION.to_le_bytes());
    bytes.extend_from_slice(&self.stamp.to_le_bytes());
    bytes.extend_from_slice(&self.w_anchor.clamp(0.0, FIELD_WEIGHTS_MAX[3]).to_le_bytes());
    bytes.extend_from_slice(&self.centrality_lambda.clamp(0.0, 1.25).to_le_bytes());
    bytes.extend_from_slice(&self.semantic_weight.clamp(0.25, 1.00).to_le_bytes());
    bytes.extend_from_slice(&self.fusion_centrality.clamp(0.0, 0.50).to_le_bytes());
    bytes.extend_from_slice(&self.fit_probes.to_le_bytes());
    bytes.extend_from_slice(&self.val_probes.to_le_bytes());
    bytes.extend_from_slice(&self.val_mrr.to_le_bytes());
    bytes.extend_from_slice(&self.neutral_mrr.to_le_bytes());
    let flags: u32 = u32::from(self.accepted) | (u32::from(self.fusion_accepted) << 1);
    bytes.extend_from_slice(&flags.to_le_bytes());
    let checksum = xxhash_rust::xxh3::xxh3_64(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    debug_assert_eq!(bytes.len(), BM25_CALIB_BYTES);
    let tmp = dir.join("ann.bm25.calib.tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, dir.join(BM25_CALIB_FILE))?;
    Ok(())
  }
}

/// Lucene's nonnegative IDF: `ln(1 + (N − df + 0.5)/(df + 0.5))`.
fn bm25_idf(doc_count: u64, df: u64) -> f32 {
  (1.0 + (doc_count as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln() as f32
}

/// Deterministic, zero-domain-vocabulary light English inflectional/derivational stemmer
/// (standard Krovetz / S-stemmer rules). Maps morphologically related forms (`request`/`requests`,
/// `page`/`pages`/`paging`, `interrupt`/`interrupts`/`interruptions`, `handle`/`handler`/`handlers`,
/// `allocate`/`allocated`/`allocation`/`allocator`, `estimate`/`estimator`, `recurse`/`recursive`/
/// `recursively`, `modify`/`modified`, `zero`/`zeroed`) to one canonical stem (`len >= 3`).
/// Returns `None` for non-alphabetic or `< 4`-byte tokens.
pub(crate) fn light_stem_opt(tok: &str) -> Option<String> {
  if tok.len() < 4 || !tok.bytes().all(|b| b.is_ascii_lowercase()) {
    return None;
  }
  let undouble = |s: &str| -> String {
    let b = s.as_bytes();
    if b.len() >= 4
      && b[b.len() - 1] == b[b.len() - 2]
      && matches!(b[b.len() - 1], b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't')
    {
      s[..s.len() - 1].to_string()
    } else {
      s.to_string()
    }
  };
  let mut out: String = if let Some(s) = tok
    .strip_suffix("izations")
    .or_else(|| tok.strip_suffix("ization"))
    .or_else(|| tok.strip_suffix("izes"))
    .or_else(|| tok.strip_suffix("ized"))
    .or_else(|| tok.strip_suffix("izing"))
    .or_else(|| tok.strip_suffix("ize"))
    && s.len() >= 3
  {
    format!("{s}iz")
  } else if let Some(s) = tok
    .strip_suffix("ations")
    .or_else(|| tok.strip_suffix("ation"))
    .or_else(|| tok.strip_suffix("ators"))
    .or_else(|| tok.strip_suffix("ator"))
    .or_else(|| tok.strip_suffix("ates"))
    .or_else(|| tok.strip_suffix("ated"))
    .or_else(|| tok.strip_suffix("ating"))
    .or_else(|| tok.strip_suffix("ate"))
    && s.len() >= 3
  {
    format!("{s}at")
  } else if let Some(s) = tok.strip_suffix("itions").or_else(|| tok.strip_suffix("ition"))
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix("tions").or_else(|| tok.strip_suffix("tion"))
    && s.len() >= 3
  {
    format!("{s}t")
  } else if let Some(s) = tok.strip_suffix("sions").or_else(|| tok.strip_suffix("sion"))
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok
    .strip_suffix("ively")
    .or_else(|| tok.strip_suffix("iveness"))
    .or_else(|| tok.strip_suffix("ive"))
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix("ments").or_else(|| tok.strip_suffix("ment"))
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix("ness")
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix("able").or_else(|| tok.strip_suffix("ible"))
    && s.len() >= 4
  {
    undouble(s)
  } else if let Some(s) = tok.strip_suffix("ally")
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix("ily")
    && s.len() >= 3
  {
    format!("{s}y")
  } else if let Some(s) = tok.strip_suffix("ly")
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix("ies").or_else(|| tok.strip_suffix("ied"))
    && s.len() >= 3
  {
    format!("{s}y")
  } else if let Some(s) = tok.strip_suffix("ing")
    && s.len() >= 3
  {
    undouble(s)
  } else if let Some(s) = tok.strip_suffix("ed")
    && s.len() >= 3
  {
    undouble(s)
  } else if let Some(s) = tok.strip_suffix("ers").or_else(|| tok.strip_suffix("er"))
    && s.len() >= 4
  {
    undouble(s)
  } else if let Some(s) = tok.strip_suffix("ors").or_else(|| tok.strip_suffix("or"))
    && s.len() >= 4
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix("es")
    && s.len() >= 3
  {
    s.to_string()
  } else if let Some(s) = tok.strip_suffix('s')
    && s.len() >= 3
    && !tok.ends_with("ss")
    && !tok.ends_with("us")
    && !tok.ends_with("is")
  {
    s.to_string()
  } else {
    tok.to_string()
  };
  // Canonicalize trailing silent 'e' after a consonant so `page`/`pages`/`paging` → `pag`,
  // `handle`/`handler`/`handlers`/`handling` → `handl`, `compile`/`compiled`/`compiler` → `compil`,
  // `base`/`bases`/`based` → `bas`, while preserving `free`, `tree`, `queue`, `zero`.
  let ob = out.as_bytes();
  if ob.len() >= 4
    && ob[ob.len() - 1] == b'e'
    && !matches!(ob[ob.len() - 2], b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
  {
    out.pop();
  }
  if out.len() >= 3 {
    Some(out)
  } else {
    None
  }
}

#[inline]
pub(crate) fn stem_posting_key(stem: &str) -> String {
  let mut k = String::with_capacity(stem.len() + 1);
  k.push(STEM_PREFIX);
  k.push_str(stem);
  k
}

/// Robertson–Zaragoza BM25F per-field normalized pseudo-TF across fields 0..4 with explicit
/// Field-3 incoming-caller anchor weight `w_anchor ∈ [0.0, FIELD_WEIGHTS_MAX[3]]`.
#[inline]
fn bm25f_pseudo_tf_with_anchor(tf: [u8; 4], dl: [u8; 4], avgdl: [f32; 4], w_anchor: f32) -> f32 {
  let weights = [
    FIELD_WEIGHTS_MAX[0],
    FIELD_WEIGHTS_MAX[1],
    FIELD_WEIGHTS_MAX[2],
    w_anchor.clamp(0.0, FIELD_WEIGHTS_MAX[3]),
  ];
  let mut sum = 0.0f32;
  for f in 0..4 {
    if tf[f] > 0 && dl[f] > 0 && avgdl[f] > 0.0 && weights[f] > 0.0 {
      let b = FIELD_B[f];
      let norm = 1.0 - b + b * (dl[f] as f32 / avgdl[f]);
      sum += weights[f] * (tf[f] as f32 / norm);
    }
  }
  sum
}

/// Robertson–Zaragoza BM25F per-field normalized pseudo-TF using [`DEFAULT_W_ANCHOR`].
#[inline]
fn bm25f_pseudo_tf(tf: [u8; 4], dl: [u8; 4], avgdl: [f32; 4]) -> f32 {
  bm25f_pseudo_tf_with_anchor(tf, dl, avgdl, DEFAULT_W_ANCHOR)
}

/// Robertson BM25F single cross-field TF saturation.
#[inline]
fn bm25_term(pseudo_tf: f32) -> f32 {
  if pseudo_tf <= 0.0 {
    return 0.0;
  }
  pseudo_tf * (BM25_K1 + 1.0) / (pseudo_tf + BM25_K1)
}

/// Pack 8 `u32` gaps (each strictly `< 2^bit_width`) into exactly `bit_width` bytes
/// (`8 * bit_width` bits = exact byte boundary for EVERY `bit_width ∈ 0..=32`!).
#[inline]
fn pack_8_gaps(gaps: [u32; 8], bit_width: u8, out: &mut Vec<u8>) {
  let b = bit_width as usize;
  if b == 0 {
    return;
  }
  if b <= 16 {
    let mut word = 0u128;
    for (k, &g) in gaps.iter().enumerate() {
      word |= (g as u128) << (k * b);
    }
    out.extend_from_slice(&word.to_le_bytes()[..b]);
  } else {
    let mut lo = 0u128;
    let mut hi = 0u128;
    for (k, &g) in gaps.iter().enumerate() {
      let shift = k * b;
      if shift < 128 {
        lo |= (g as u128) << shift;
        if shift + b > 128 {
          hi |= (g as u128) >> (128 - shift);
        }
      } else {
        hi |= (g as u128) << (shift - 128);
      }
    }
    let mut buf = [0u8; 32];
    buf[..16].copy_from_slice(&lo.to_le_bytes());
    buf[16..].copy_from_slice(&hi.to_le_bytes());
    out.extend_from_slice(&buf[..b]);
  }
}

/// Branchlessly unpack up to 8 `u32` gaps from exactly `bit_width` packed bytes.
#[inline]
fn unpack_8_gaps(src: &[u8], bit_width: u8) -> [u32; 8] {
  let b = bit_width as usize;
  if b == 0 {
    return [0u32; 8];
  }
  let mask: u32 = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
  if b <= 16 {
    let mut buf = [0u8; 16];
    let take = b.min(src.len());
    buf[..take].copy_from_slice(&src[..take]);
    let word = u128::from_le_bytes(buf);
    [
      ((word) as u32) & mask,
      ((word >> b) as u32) & mask,
      ((word >> (2 * b)) as u32) & mask,
      ((word >> (3 * b)) as u32) & mask,
      ((word >> (4 * b)) as u32) & mask,
      ((word >> (5 * b)) as u32) & mask,
      ((word >> (6 * b)) as u32) & mask,
      ((word >> (7 * b)) as u32) & mask,
    ]
  } else {
    let mut buf = [0u8; 32];
    let take = b.min(src.len());
    buf[..take].copy_from_slice(&src[..take]);
    let lo = u128::from_le_bytes(buf[..16].try_into().unwrap());
    let hi = u128::from_le_bytes(buf[16..].try_into().unwrap());
    let mut out = [0u32; 8];
    for (k, slot) in out.iter_mut().enumerate() {
      let shift = k * b;
      let val = if shift + b <= 128 {
        (lo >> shift) as u32
      } else if shift >= 128 {
        (hi >> (shift - 128)) as u32
      } else {
        ((lo >> shift) | (hi << (128 - shift))) as u32
      };
      *slot = val & mask;
    }
    out
  }
}

#[inline]
fn varint_len(v: u32) -> usize {
  if v < (1 << 7) {
    1
  } else if v < (1 << 14) {
    2
  } else if v < (1 << 21) {
    3
  } else if v < (1 << 28) {
    4
  } else {
    5
  }
}

#[inline]
fn write_varint(mut v: u32, out: &mut Vec<u8>) {
  while v >= 0x80 {
    out.push(((v as u8) & 0x7F) | 0x80);
    v >>= 7;
  }
  out.push(v as u8);
}

#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u32> {
  let mut val = 0u32;
  let mut shift = 0u32;
  loop {
    let &b = buf.get(*pos)?;
    *pos += 1;
    val |= ((b & 0x7F) as u32) << shift;
    if (b & 0x80) == 0 {
      return Some(val);
    }
    shift += 7;
    if shift >= 35 {
      return None;
    }
  }
}

/// Encode one 1..=128 posting block into `payload` using adaptive per-block minimum of
/// **16-gap SIMD-BP mini-frames** (`1 + 2·bit_width` bytes per 16 gaps — immune to single
/// cross-subsystem outlier jumps) vs **LEB128 delta-varint** (zero padding on short blocks),
/// followed by compact 1-byte packed TFs (`0/1/2` inline, `3` escapes to trailing raw `u8`).
fn encode_block(
  postings: &[(u32, [u8; 4])],
  scores: &[f32],
  payload: &mut Vec<u8>,
) -> BlockMeta {
  debug_assert!(!postings.is_empty() && postings.len() <= BLOCK_DOCS);
  debug_assert_eq!(postings.len(), scores.len());
  let payload_offset = payload.len() as u64;
  let first_doc = postings[0].0;
  let count = postings.len();
  let m = count - 1;
  let mut gaps = [0u32; BLOCK_DOCS];
  let mut prev = first_doc;
  let mut var_bytes = 0usize;
  for i in 1..count {
    let id = postings[i].0;
    let g = id - prev - 1;
    gaps[i - 1] = g;
    var_bytes += varint_len(g);
    prev = id;
  }
  write_varint(first_doc, payload);

  let full_frames = m / 16;
  let mut frame_widths = [0u8; BLOCK_DOCS / 16];
  let mut bp_bytes = 0usize;
  if full_frames > 0 {
    for (f, width_slot) in frame_widths.iter_mut().take(full_frames).enumerate() {
      let base = f * 16;
      let mut max_g = 0u32;
      for &g in &gaps[base..base + 16] {
        if g > max_g {
          max_g = g;
        }
      }
      let bw: u8 = if max_g == 0 {
        0
      } else {
        (32 - max_g.leading_zeros()) as u8
      };
      *width_slot = bw;
      bp_bytes += 1 + 2 * (bw as usize);
    }
    for &g in &gaps[full_frames * 16..m] {
      bp_bytes += varint_len(g);
    }
  }
  let use_bitpack = full_frames > 0 && bp_bytes <= var_bytes;
  if use_bitpack {
    for (f, &bw) in frame_widths.iter().take(full_frames).enumerate() {
      let base = f * 16;
      payload.push(bw);
      pack_8_gaps(
        [
          gaps[base],
          gaps[base + 1],
          gaps[base + 2],
          gaps[base + 3],
          gaps[base + 4],
          gaps[base + 5],
          gaps[base + 6],
          gaps[base + 7],
        ],
        bw,
        payload,
      );
      pack_8_gaps(
        [
          gaps[base + 8],
          gaps[base + 9],
          gaps[base + 10],
          gaps[base + 11],
          gaps[base + 12],
          gaps[base + 13],
          gaps[base + 14],
          gaps[base + 15],
        ],
        bw,
        payload,
      );
    }
    for &g in &gaps[full_frames * 16..m] {
      write_varint(g, payload);
    }
  } else {
    for &g in &gaps[..m] {
      write_varint(g, payload);
    }
  }

  // Columnar TF section right after doc_id deltas (4 fields × 2 bits = exact 1-byte header).
  let mut max_block_tf = 0.0f32;
  let mut has_name = false;
  for (&(_, tf), &score) in postings.iter().zip(scores) {
    let c0 = tf[0].min(3);
    let c1 = tf[1].min(3);
    let c2 = tf[2].min(3);
    let c3 = tf[3].min(3);
    payload.push(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    if c0 == 3 {
      payload.push(tf[0]);
    }
    if c1 == 3 {
      payload.push(tf[1]);
    }
    if c2 == 3 {
      payload.push(tf[2]);
    }
    if c3 == 3 {
      payload.push(tf[3]);
    }
    if tf[0] > 0 {
      has_name = true;
    }
    if score > max_block_tf {
      max_block_tf = score;
    }
  }
  let count_flags = (count as u32)
    | if has_name { BLOCK_HAS_NAME_FLAG } else { 0 }
    | if use_bitpack { BLOCK_BITPACK_FLAG } else { 0 };
  BlockMeta {
    max_doc_id: prev,
    max_block_tf,
    payload_offset,
    count_flags,
  }
}

/// Decode one adaptive SIMD-BP16 / delta-varint skip block's postings into `out`.
#[inline]
fn decode_block(payload: &[u8], meta: BlockMeta, out: &mut Vec<(u32, [u8; 4])>) {
  out.clear();
  let count = (meta.count_flags & BLOCK_COUNT_MASK) as usize;
  if count == 0 {
    return;
  }
  let mut pos = meta.payload_offset as usize;
  let Some(first_doc) = read_varint(payload, &mut pos) else {
    return;
  };
  let m = count - 1;
  let mut ids = [0u32; BLOCK_DOCS];
  ids[0] = first_doc;
  let mut prev = first_doc;
  let mut idx = 1usize;
  if (meta.count_flags & BLOCK_BITPACK_FLAG) != 0 {
    let full_frames = m / 16;
    for _ in 0..full_frames {
      let Some(&bw) = payload.get(pos) else {
        break;
      };
      pos += 1;
      let b = bw as usize;
      if b == 0 {
        for _ in 0..16 {
          prev = prev.wrapping_add(1);
          ids[idx] = prev;
          idx += 1;
        }
      } else {
        let Some(chunk0) = payload.get(pos..pos + b) else {
          break;
        };
        pos += b;
        for g in unpack_8_gaps(chunk0, bw) {
          prev = prev.wrapping_add(g).wrapping_add(1);
          ids[idx] = prev;
          idx += 1;
        }
        let Some(chunk1) = payload.get(pos..pos + b) else {
          break;
        };
        pos += b;
        for g in unpack_8_gaps(chunk1, bw) {
          prev = prev.wrapping_add(g).wrapping_add(1);
          ids[idx] = prev;
          idx += 1;
        }
      }
    }
    while idx < count {
      let Some(g) = read_varint(payload, &mut pos) else {
        break;
      };
      prev = prev.wrapping_add(g).wrapping_add(1);
      ids[idx] = prev;
      idx += 1;
    }
  } else {
    while idx < count {
      let Some(g) = read_varint(payload, &mut pos) else {
        break;
      };
      prev = prev.wrapping_add(g).wrapping_add(1);
      ids[idx] = prev;
      idx += 1;
    }
  }
  for &id in ids.iter().take(count) {
    let Some(&flags) = payload.get(pos) else {
      break;
    };
    pos += 1;
    let mut tf = [flags & 3, (flags >> 2) & 3, (flags >> 4) & 3, (flags >> 6) & 3];
    for slot in &mut tf {
      if *slot == 3 {
        let Some(&raw) = payload.get(pos) else {
          break;
        };
        pos += 1;
        *slot = raw;
      }
    }
    out.push((id, tf));
  }
}

/// Parameter-free **Variable-Size Block-Max WAND (`VBMW`, Mallia et al. SIGIR 2017)**
/// strictly iterative block partitioner (explicit fixed stack, zero recursion): splits a
/// block `B` (`len ≥ 64`) in half iff splitting cuts exact wasted upper-bound area
/// `W(B) = |B|·max(B) − Σ(B)` by at least 50% (down to `MIN_VBMW_DOCS = 32`).
/// Scale-invariant, zero magic score threshold, bit-identical BM25F.
fn emit_vbmw_blocks(
  postings: &[(u32, [u8; 4])],
  scores: &[f32],
  blocks: &mut Vec<BlockMeta>,
  payload: &mut Vec<u8>,
) {
  let waste = |s: &[f32]| -> f64 {
    let mut mx = 0.0f64;
    let mut sum = 0.0f64;
    for &v in s {
      let vf = v as f64;
      if vf > mx {
        mx = vf;
      }
      sum += vf;
    }
    (s.len() as f64 * mx - sum).max(0.0)
  };
  // `BLOCK_DOCS = 128`, `MIN_VBMW_DOCS = 32` => max stack depth <= 4 (8 gives headroom).
  let mut stack: [(usize, usize); 8] = [(0, 0); 8];
  let mut sp = 1usize;
  stack[0] = (0, postings.len());
  while sp > 0 {
    sp -= 1;
    let (lo, hi) = stack[sp];
    let n = hi - lo;
    if n >= MIN_VBMW_DOCS * 2 {
      let s = &scores[lo..hi];
      let w_all = waste(s);
      if w_all > 0.0 {
        let mid = lo + n / 2;
        let w_split = waste(&scores[lo..mid]) + waste(&scores[mid..hi]);
        if w_split <= 0.5 * w_all {
          // Push right half first so left half pops and emits in exact ascending order.
          stack[sp] = (mid, hi);
          sp += 1;
          stack[sp] = (lo, mid);
          sp += 1;
          continue;
        }
      }
    }
    blocks.push(encode_block(&postings[lo..hi], &scores[lo..hi], payload));
  }
}

/// Exact binary entropy term `d · log2(size / d)` for Dhulipala et al. (KDD 2016) log-gap
/// bipartite graph bisection (`0` when `d == 0`).
#[inline]
fn bp_entropy(d: u32, size: f64) -> f64 {
  if d == 0 {
    0.0
  } else {
    let df = d as f64;
    df * (size / df).log2()
  }
}

/// Single non-recursive pass of Dhulipala et al. (KDD 2016) log-gap bipartite graph
/// bisection on one contiguous slice `groups`: partitions `groups` into `[0..mid]` and
/// `[mid..n]` minimizing exact posting-list log-gap entropy. Pure function of `(groups, terms_of)`.
fn bp_bisect_once(groups: &mut [usize], terms_of: &[Vec<u32>]) {
  const MAX_PASSES: usize = 4;
  let n = groups.len();
  let mid = n / 2;
  let left_sz = mid as f64;
  let right_sz = (n - mid) as f64;

  // Compact local term remapping over only terms touched in this partition -> O(|edges|) RAM!
  let mut touched: Vec<u32> = Vec::new();
  for &g in groups.iter() {
    touched.extend_from_slice(&terms_of[g]);
  }
  touched.sort_unstable();
  touched.dedup();
  let t_count = touched.len();
  if t_count == 0 {
    return;
  }
  let mut deg_l = vec![0u32; t_count];
  let mut deg_r = vec![0u32; t_count];
  let local_terms: Vec<Vec<u32>> = groups
    .iter()
    .map(|&g| {
      terms_of[g]
        .iter()
        .filter_map(|t| touched.binary_search(t).ok().map(|i| i as u32))
        .collect()
    })
    .collect();
  for lt in &local_terms[..mid] {
    for &t in lt {
      deg_l[t as usize] += 1;
    }
  }
  for lt in &local_terms[mid..] {
    for &t in lt {
      deg_r[t as usize] += 1;
    }
  }

  let mut cur_order: Vec<usize> = (0..n).collect();
  let mut gain_lr = vec![0.0f64; t_count];
  let mut gain_rl = vec![0.0f64; t_count];
  let mut l_scores: Vec<(f64, usize)> = Vec::with_capacity(mid);
  let mut r_scores: Vec<(f64, usize)> = Vec::with_capacity(n - mid);

  for _pass in 0..MAX_PASSES {
    for t in 0..t_count {
      let dl = deg_l[t];
      let dr = deg_r[t];
      let cur = bp_entropy(dl, left_sz) + bp_entropy(dr, right_sz);
      gain_lr[t] = if dl > 0 {
        cur - (bp_entropy(dl - 1, left_sz) + bp_entropy(dr + 1, right_sz))
      } else {
        0.0
      };
      gain_rl[t] = if dr > 0 {
        cur - (bp_entropy(dl + 1, left_sz) + bp_entropy(dr - 1, right_sz))
      } else {
        0.0
      };
    }
    l_scores.clear();
    for pos in 0..mid {
      let mut g = 0.0f64;
      for &t in &local_terms[cur_order[pos]] {
        g += gain_lr[t as usize];
      }
      l_scores.push((g, pos));
    }
    r_scores.clear();
    for pos in mid..n {
      let mut g = 0.0f64;
      for &t in &local_terms[cur_order[pos]] {
        g += gain_rl[t as usize];
      }
      r_scores.push((g, pos));
    }
    l_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    r_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut swaps = 0usize;
    let max_pairs = mid.min(n - mid);
    for k in 0..max_pairs {
      if l_scores[k].0 + r_scores[k].0 <= 1e-9 {
        break;
      }
      let lp = l_scores[k].1;
      let rp = r_scores[k].1;
      let li = cur_order[lp];
      let ri = cur_order[rp];
      for &t in &local_terms[li] {
        deg_l[t as usize] -= 1;
        deg_r[t as usize] += 1;
      }
      for &t in &local_terms[ri] {
        deg_r[t as usize] -= 1;
        deg_l[t as usize] += 1;
      }
      cur_order.swap(lp, rp);
      swaps += 1;
    }
    if swaps == 0 {
      break;
    }
  }

  let orig_groups: Vec<usize> = groups.to_vec();
  for (slot, &ord) in groups.iter_mut().zip(&cur_order) {
    *slot = orig_groups[ord];
  }
}

/// Strictly **iterative** level-by-level Bipartite Graph Bisection (`BP`, Dhulipala et al.
/// KDD 2016) with zero runtime recursion: processes all disjoint partitions at each tree
/// level in parallel via flat `par_iter_mut` (100% thread-count bit-identical, O(1) stack).
fn bp_bisect_iterative(groups: &mut [usize], terms_of: &[Vec<u32>], num_terms: usize) {
  const LEAF_SIZE: usize = 32;
  const MAX_DEPTH: usize = 16;
  if groups.len() <= LEAF_SIZE || num_terms == 0 {
    return;
  }
  let mut lengths: Vec<usize> = vec![groups.len()];
  for _depth in 0..MAX_DEPTH {
    if !lengths.iter().any(|&len| len > LEAF_SIZE) {
      break;
    }
    // Split `groups` iteratively into disjoint mutable slices matching `lengths`.
    let mut slices: Vec<&mut [usize]> = Vec::with_capacity(lengths.len());
    let mut rest: &mut [usize] = groups;
    for &len in &lengths {
      let (head, tail) = rest.split_at_mut(len);
      if head.len() > LEAF_SIZE {
        slices.push(head);
      }
      rest = tail;
    }
    if slices.len() == 1 {
      bp_bisect_once(slices[0], terms_of);
    } else {
      slices.into_par_iter().for_each(|slice| {
        bp_bisect_once(slice, terms_of);
      });
    }
    let mut next_lengths = Vec::with_capacity(lengths.len() * 2);
    for len in lengths {
      if len > LEAF_SIZE {
        let mid = len / 2;
        next_lengths.push(mid);
        next_lengths.push(len - mid);
      } else {
        next_lengths.push(len);
      }
    }
    lengths = next_lengths;
  }
}

/// Compute a deterministic BP document permutation `bp_to_orig` (`len == node_count`) from
/// `(groups, bp_terms)` where `bp_terms` holds `(token, unique_group_ids)` for all informative
/// tokens (`4 <= group_df <= groups.len() / 2`). Returns `(bp_to_orig, orig_to_bp)`.
fn compute_bp_order_from_terms(
  node_count: usize,
  groups: &[Vec<u32>],
  has_tokens: bool,
  mut bp_terms: Vec<(String, Vec<u32>)>,
) -> (Vec<u32>, Vec<u32>) {
  let num_groups = groups.len();
  if num_groups <= 64 || !has_tokens {
    let identity: Vec<u32> = (0..node_count as u32).collect();
    return (identity.clone(), identity);
  }
  bp_terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
  let mut group_terms: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_groups];
  let mut term_id = 0u32;
  for (_, seen_groups) in bp_terms {
    let gdf = seen_groups.len() as u32;
    let tid = term_id;
    term_id += 1;
    for g in seen_groups {
      group_terms[g as usize].push((gdf, tid));
    }
  }
  let terms_of: Vec<Vec<u32>> = group_terms
    .into_iter()
    .map(|mut ts| {
      ts.sort_unstable();
      ts.truncate(32);
      let mut ids: Vec<u32> = ts.into_iter().map(|(_, t)| t).collect();
      ids.sort_unstable();
      ids
    })
    .collect();

  let mut order: Vec<usize> = (0..num_groups).collect();
  bp_bisect_iterative(&mut order, &terms_of, term_id as usize);

  let mut bp_to_orig = Vec::with_capacity(node_count);
  let mut orig_to_bp = vec![u32::MAX; node_count];
  for gi in order {
    for &orig in &groups[gi] {
      let bp = bp_to_orig.len() as u32;
      bp_to_orig.push(orig);
      orig_to_bp[orig as usize] = bp;
    }
  }
  for (orig, slot) in orig_to_bp.iter_mut().enumerate() {
    if *slot == u32::MAX {
      let bp = bp_to_orig.len() as u32;
      bp_to_orig.push(orig as u32);
      *slot = bp;
    }
  }
  (bp_to_orig, orig_to_bp)
}

/// Enclosing non-File container name(s) of `node` (e.g. struct/class/module for a method
/// or field), in deterministic ascending parent-id order.
pub(crate) fn enclosing_container_names(kg: &Kg, node: NodeId) -> Vec<String> {
  if !kg.in_edge_types_of(node).iter().any(|&tag| {
    matches!(
      EdgeType(tag).base(),
      EdgeType::HAS_METHOD | EdgeType::HAS_FIELD | EdgeType::DEFINES
    )
  }) {
    return Vec::new();
  }
  let mut parents: Vec<u64> = Vec::new();
  for (parent, edge) in kg.in_neighbors(node) {
    if parent != node
      && matches!(
        edge.base(),
        EdgeType::HAS_METHOD | EdgeType::HAS_FIELD | EdgeType::DEFINES
      )
    {
      parents.push(parent.raw());
    }
  }
  parents.sort_unstable();
  parents.dedup();
  let mut out = Vec::with_capacity(parents.len());
  for raw in parents {
    let p = NodeId::new(raw);
    if let Some(pv) = kg.node(p)
      && !matches!(pv.kind, SymbolKind::File | SymbolKind::Import)
      && !pv.name.is_empty()
    {
      out.push(pv.name.to_string());
    }
  }
  out
}

/// Primary enclosing container name to attach to an embedding/dense surface for `node`:
/// - Always attaches for true members (`Method`, `Constructor`, `Field`, `Property`);
/// - Also attaches for `Function`s defined directly inside a real code module
///   (`crate::is_code_module`, e.g. Ruby `module`, Elixir `defmodule`, OCaml `module`,
///   TS/C++ `namespace`), while excluding Rust `mod`/`mod tests` and non-member type
///   declarations (`Struct`/`Class`/`Enum`) so dense surfaces stay unpolluted.
pub(crate) fn primary_enclosing_container_for_surface(
  kg: &Kg,
  node: NodeId,
  view: &vorpal_kg::NodeView<'_>,
) -> Option<String> {
  if matches!(
    view.kind,
    SymbolKind::Method | SymbolKind::Constructor | SymbolKind::Field | SymbolKind::Property
  ) {
    return enclosing_container_names(kg, node)
      .into_iter()
      .next()
      .filter(|c| !view.name.contains(c.as_str()));
  }
  if view.kind != SymbolKind::Function {
    return None;
  }
  if !kg.in_edge_types_of(node).iter().any(|&tag| {
    matches!(
      EdgeType(tag).base(),
      EdgeType::HAS_METHOD | EdgeType::HAS_FIELD | EdgeType::DEFINES
    )
  }) {
    return None;
  }
  let mut parents: Vec<u64> = Vec::new();
  for (parent, edge) in kg.in_neighbors(node) {
    if parent != node
      && matches!(
        edge.base(),
        EdgeType::HAS_METHOD | EdgeType::HAS_FIELD | EdgeType::DEFINES
      )
    {
      parents.push(parent.raw());
    }
  }
  parents.sort_unstable();
  parents.dedup();
  for raw in parents {
    let p = NodeId::new(raw);
    if let Some(pv) = kg.node(p)
      && crate::is_code_module(&pv)
      && !pv.name.is_empty()
      && !view.name.contains(pv.name)
    {
      return Some(pv.name.to_string());
    }
  }
  None
}

struct NodeTokenScratch<'kg> {
  tok_buf: String,
  name_toks: Vec<String>,
  containers: Vec<u64>,
  callers: Vec<(usize, u64, &'kg str)>,
  emitted_callers: Vec<&'kg str>,
}

impl<'kg> NodeTokenScratch<'kg> {
  fn new() -> Self {
    Self {
      tok_buf: String::with_capacity(64),
      name_toks: Vec::with_capacity(8),
      containers: Vec::with_capacity(8),
      callers: Vec::with_capacity(8),
      emitted_callers: Vec::with_capacity(MAX_TEST_CALLERS),
    }
  }
}

/// Stream the four BM25F token fields `[name, context, sketch, anchor]` for node `id` without
/// per-node `Vec<String>` allocations — ONE canonical source of truth shared by
/// [`build_postings`] and [`bm25_exhaustive`]. Returns `(node_path, [len0, len1, len2, len3])`.
fn for_each_node_field_token<'kg>(
  kg: &'kg Kg,
  id: u64,
  sketch: Option<&SketchSidecar>,
  embed_root: &str,
  hub_cutoff: usize,
  scratch: &mut NodeTokenScratch<'kg>,
  mut emit: impl FnMut(usize, &str),
) -> Option<(&'kg str, [u8; 4])> {
  let node = NodeId::new(id);
  let kind = kg.node_kind(node)?;
  let mut lens = [0usize; 4];

  if matches!(kind, SymbolKind::File | SymbolKind::Import) {
    let raw_name = kg.node_name(node)?;
    let name = crate::node_display_name(kind, raw_name, embed_root);
    let path = kg.node_path(node)?;
    for_each_token(name, &mut scratch.tok_buf, |tok| {
      lens[0] += 1;
      emit(0, tok);
    });
    return Some((path, [lens[0].min(u8::MAX as usize) as u8, 0, 0, 0]));
  }

  if kind == SymbolKind::Macro {
    let view = kg.node(node)?;
    scratch.name_toks.clear();
    for_each_token(view.name, &mut scratch.tok_buf, |tok| {
      lens[0] += 1;
      scratch.name_toks.push(tok.to_string());
      emit(0, tok);
    });
    let sk = sketch.map(|s| s.sketch(id)).unwrap_or("");
    let anchor =
      consensus_caller_tokens_weighted(kg, id, &view, &scratch.name_toks, hub_cutoff, embed_root);
    if sk.is_empty() && anchor.is_empty() {
      return Some((view.path, [lens[0].min(u8::MAX as usize) as u8, 0, 0, 0]));
    }
    let rel_path = crate::rel_path(view.path, embed_root);
    let basename = rel_path.rsplit(['/', '\\']).next().unwrap_or(rel_path);
    for_each_token(basename, &mut scratch.tok_buf, |tok| {
      lens[1] += 1;
      emit(1, tok);
    });
    if let Some(dir) = crate::meaningful_parent_dir(rel_path) {
      for_each_token(dir, &mut scratch.tok_buf, |tok| {
        lens[1] += 1;
        emit(1, tok);
      });
    }
    for_each_token(view.signature, &mut scratch.tok_buf, |tok| {
      lens[1] += 1;
      emit(1, tok);
    });
    if !sk.is_empty() {
      for_each_token(sk, &mut scratch.tok_buf, |tok| {
        lens[2] += 1;
        emit(2, tok);
      });
    }
    for (tok, tf) in anchor {
      for _ in 0..tf {
        lens[3] += 1;
        emit(3, &tok);
      }
    }
    return Some((
      view.path,
      [
        lens[0].min(u8::MAX as usize) as u8,
        lens[1].min(u8::MAX as usize) as u8,
        lens[2].min(u8::MAX as usize) as u8,
        lens[3].min(u8::MAX as usize) as u8,
      ],
    ));
  }

  let view = kg.node(node)?;
  scratch.name_toks.clear();
  for_each_token(view.name, &mut scratch.tok_buf, |tok| {
    lens[0] += 1;
    scratch.name_toks.push(tok.to_string());
    emit(0, tok);
  });

  // Single zero-copy scan of incoming edge tags gates ONE `in_neighbors` call for both
  // enclosing containers (Field 1) and specific test callers (Field 2).
  let mut has_container = false;
  let mut has_calls = false;
  for &raw_tag in kg.in_edge_types_of(node) {
    match EdgeType(raw_tag).base() {
      EdgeType::HAS_METHOD | EdgeType::HAS_FIELD | EdgeType::DEFINES => has_container = true,
      EdgeType::CALLS => has_calls = true,
      _ => {}
    }
  }
  scratch.containers.clear();
  scratch.callers.clear();
  if has_container || has_calls {
    for (src, edge) in kg.in_neighbors(node) {
      if src == node {
        continue;
      }
      match edge.base() {
        EdgeType::HAS_METHOD | EdgeType::HAS_FIELD | EdgeType::DEFINES if has_container => {
          scratch.containers.push(src.raw());
        }
        EdgeType::CALLS if has_calls => {
          let out_deg = kg.out_degree(src);
          if out_deg <= MAX_TEST_CALLER_OUT_DEGREE
            && let Some(cpath) = kg.node_path(src)
            && is_test_path(crate::rel_path(cpath, embed_root))
            && let Some(ckind) = kg.node_kind(src)
            && !matches!(ckind, SymbolKind::File | SymbolKind::Import)
            && let Some(cname) = kg.node_name(src)
            && !cname.is_empty()
          {
            scratch.callers.push((out_deg, src.raw(), cname));
          }
        }
        _ => {}
      }
    }
  }

  // Field 1: enclosing type/container + basename + meaningful parent dir + signature.
  if !scratch.containers.is_empty() {
    scratch.containers.sort_unstable();
    scratch.containers.dedup();
    for ci in 0..scratch.containers.len() {
      let p = NodeId::new(scratch.containers[ci]);
      if let Some(pv) = kg.node(p)
        && !matches!(pv.kind, SymbolKind::File | SymbolKind::Import)
        && !pv.name.is_empty()
      {
        for_each_token(pv.name, &mut scratch.tok_buf, |tok| {
          lens[1] += 1;
          emit(1, tok);
        });
      }
    }
  }
  let rel_path = crate::rel_path(view.path, embed_root);
  let basename = rel_path.rsplit(['/', '\\']).next().unwrap_or(rel_path);
  for_each_token(basename, &mut scratch.tok_buf, |tok| {
    lens[1] += 1;
    emit(1, tok);
  });
  if let Some(dir) = crate::meaningful_parent_dir(rel_path) {
    for_each_token(dir, &mut scratch.tok_buf, |tok| {
      lens[1] += 1;
      emit(1, tok);
    });
  }
  for_each_token(view.signature, &mut scratch.tok_buf, |tok| {
    lens[1] += 1;
    emit(1, tok);
  });

  // Field 2: behaviour sketch + specific test callers.
  if let Some(sidecar) = sketch {
    let text = sidecar.sketch(id);
    if !text.is_empty() {
      for_each_token(text, &mut scratch.tok_buf, |tok| {
        lens[2] += 1;
        emit(2, tok);
      });
    }
  }
  if !scratch.callers.is_empty() {
    scratch
      .callers
      .sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    scratch.emitted_callers.clear();
    for ci in 0..scratch.callers.len() {
      let cname = scratch.callers[ci].2;
      if !scratch.emitted_callers.contains(&cname) {
        scratch.emitted_callers.push(cname);
        for_each_token(cname, &mut scratch.tok_buf, |tok| {
          lens[2] += 1;
          emit(2, tok);
        });
        if scratch.emitted_callers.len() >= MAX_TEST_CALLERS {
          break;
        }
      }
    }
  }

  // Field 3: support-weighted consensus incoming-caller anchor text (Brin & Page 1998;
  // Craswell et al. 2001).
  for (tok, tf) in
    consensus_caller_tokens_weighted(kg, id, &view, &scratch.name_toks, hub_cutoff, embed_root)
  {
    for _ in 0..tf {
      lens[3] += 1;
      emit(3, &tok);
    }
  }

  Some((
    view.path,
    [
      lens[0].min(u8::MAX as usize) as u8,
      lens[1].min(u8::MAX as usize) as u8,
      lens[2].min(u8::MAX as usize) as u8,
      lens[3].min(u8::MAX as usize) as u8,
    ],
  ))
}

/// Brin & Page (1998) / Craswell et al. (SIGIR 2001) Anchor Text for Code Knowledge Graphs:
/// harvests up to [`MAX_CALLER_ANCHOR_TOKENS`] consensus identifier tokens from non-demoted,
/// non-test, non-hub incoming `CALLS` callers of a primary definition (`1 <= in_deg <= hub_cutoff`,
/// where `hub_cutoff = ⌈√N⌉` excludes ubiquitous utilities so they never absorb caller noise),
/// returning `(token, support_tf)` where `support_tf = 1 + (files >= 2) + (files >= 4) ∈ 1..=3`
/// encodes base-2 log cross-file corroboration directly in Field 3's 2-bit packed TF width.
///
/// - Mirrors [`crate::effective_in_degree`]: when an exported / C-header function or callable
///   macro has zero direct `CALLS` due to conditional-compilation sibling tie-breaking
///   (`2 <= siblings <= 8`), harvests anchor text from its highest-degree sibling.
/// - For indirect-dispatch `Function`s with zero direct `CALLS` (thread entrypoints / vtable
///   callbacks like `kthread_run(kswapd)` or `tp_hash = unicode_hash`), falls back cleanly to
///   incoming `REFERENCES` registrants without polluting structs/types or directly-called APIs.
pub(crate) fn consensus_caller_tokens_weighted(
  kg: &Kg,
  id: u64,
  view: &vorpal_kg::NodeView<'_>,
  name_toks: &[String],
  hub_cutoff: usize,
  embed_root: &str,
) -> Vec<(String, u8)> {
  if kg.edge_count() == 0 || crate::kind_demotion_factor_view(view) < 0.85 {
    return Vec::new();
  }
  let direct =
    consensus_caller_tokens_for_node(kg, id, name_toks, hub_cutoff, EdgeType::CALLS, embed_root);
  if !direct.is_empty() {
    return direct;
  }
  let is_api_kind = view.kind == SymbolKind::Function || crate::is_callable_macro(view);
  let is_public = view.exported || crate::is_c_header_path(view.path);
  if is_api_kind && is_public && !view.name.is_empty() {
    let siblings = kg.nodes_named(view.name);
    if siblings.len() >= 2 && siblings.len() <= 8 {
      let mut best_sib: Option<(usize, u64)> = None;
      for sib in siblings {
        if sib.raw() == id {
          continue;
        }
        if let Some(sv) = kg.node(sib)
          && (sv.kind == SymbolKind::Function || crate::is_callable_macro(&sv))
        {
          let d = kg.in_degree_referential(sib);
          if d > 0 && d <= hub_cutoff && best_sib.is_none_or(|(bd, _)| d > bd) {
            best_sib = Some((d, sib.raw()));
          }
        }
      }
      if let Some((_, sib_id)) = best_sib {
        let sib_toks = consensus_caller_tokens_for_node(
          kg,
          sib_id,
          name_toks,
          hub_cutoff,
          EdgeType::CALLS,
          embed_root,
        );
        if !sib_toks.is_empty() {
          return sib_toks;
        }
      }
    }
  }
  if view.kind == SymbolKind::Function {
    return consensus_caller_tokens_for_node(
      kg,
      id,
      name_toks,
      hub_cutoff,
      EdgeType::REFERENCES,
      embed_root,
    );
  }
  Vec::new()
}

fn consensus_caller_tokens_for_node(
  kg: &Kg,
  id: u64,
  name_toks: &[String],
  hub_cutoff: usize,
  edge_kind: EdgeType,
  embed_root: &str,
) -> Vec<(String, u8)> {
  let graph = kg.graph();
  let node_u32 = id as u32;
  let in_targets = graph.in_targets(node_u32);
  let in_edges = graph.in_edge_types(node_u32);
  if in_targets.is_empty() {
    return Vec::new();
  }
  let mut call_deg = 0usize;
  for &raw in in_edges {
    if EdgeType(raw).base() == edge_kind {
      call_deg += 1;
      if call_deg > hub_cutoff {
        return Vec::new();
      }
    }
  }
  if call_deg == 0 {
    return Vec::new();
  }
  let mut valid_callers = 0usize;
  let mut tight_callers = 0usize;
  // `tok -> (total_callers, tight_callers, distinct_files_vec)`
  let mut counts: HashMap<String, (u32, u32, Vec<u64>)> = HashMap::new();
  let mut seen_caller_ids: HashSet<u32> = HashSet::new();
  let mut seen_toks: HashSet<String> = HashSet::new();
  for (&caller_u32, &raw_edge) in in_targets.iter().zip(in_edges) {
    if EdgeType(raw_edge).base() != edge_kind
      || caller_u32 == node_u32
      || !seen_caller_ids.insert(caller_u32)
    {
      continue;
    }
    let caller = NodeId::new(caller_u32 as u64);
    let out_deg = kg.out_degree(caller);
    if out_deg > MAX_TEST_CALLER_OUT_DEGREE {
      continue;
    }
    let Some(cv) = kg.node(caller) else {
      continue;
    };
    let crel = crate::rel_path(cv.path, embed_root);
    if matches!(cv.kind, SymbolKind::File | SymbolKind::Import)
      || cv.name.is_empty()
      || is_test_path(crel)
      || crate::is_demoted_code_path(crel)
    {
      continue;
    }
    valid_callers += 1;
    let is_tight = out_deg <= 16;
    if is_tight {
      tight_callers += 1;
    }
    let file_h = xxhash_rust::xxh3::xxh3_64(crel.as_bytes());
    seen_toks.clear();
    for tok in tokenize(cv.name) {
      if tok.len() < 3
        || !tok.bytes().all(|b| b.is_ascii_lowercase())
        || vorpal_ann::is_prose_stopword(&tok)
        || vorpal_ann::is_query_function_word(&tok)
        || name_toks.iter().any(|n| n == &tok)
        || !seen_toks.insert(tok.clone())
      {
        continue;
      }
      let entry = counts.entry(tok).or_insert_with(|| (0, 0, Vec::new()));
      entry.0 += 1;
      if is_tight {
        entry.1 += 1;
      }
      if entry.2.len() < 64 && !entry.2.contains(&file_h) {
        entry.2.push(file_h);
      }
    }
    if valid_callers >= MAX_CALLER_ANCHOR_SCAN {
      break;
    }
  }
  if counts.is_empty() {
    return Vec::new();
  }
  let mut ranked: Vec<(usize, u32, String)> = counts
    .into_iter()
    .filter_map(|(tok, (cnt, tight_cnt, files))| {
      let ok = if valid_callers >= 4 {
        cnt >= 2
      } else if tight_callers > 0 {
        tight_cnt >= 1
      } else {
        false
      };
      ok.then_some((files.len(), cnt, tok))
    })
    .collect();
  if ranked.is_empty() {
    return Vec::new();
  }
  ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
  ranked.truncate(MAX_CALLER_ANCHOR_TOKENS);
  ranked
    .into_iter()
    .map(|(file_cnt, _, tok)| {
      let tf = 1u8 + u8::from(file_cnt >= 2) + u8::from(file_cnt >= 4);
      (tok, tf)
    })
    .collect()
}

/// Token-only view of [`consensus_caller_tokens_weighted`] for semantic/learned embedding and
/// co-occurrence pair extraction.
pub(crate) fn consensus_caller_tokens(
  kg: &Kg,
  id: u64,
  view: &vorpal_kg::NodeView<'_>,
  name_toks: &[String],
  hub_cutoff: usize,
  embed_root: &str,
) -> Vec<String> {
  consensus_caller_tokens_weighted(kg, id, view, name_toks, hub_cutoff, embed_root)
    .into_iter()
    .map(|(tok, _)| tok)
    .collect()
}

/// Materialized `[name, context, sketch, anchor]` token lists for [`bm25_exhaustive_masked`],
/// delegating to [`for_each_node_field_token`] so persisted and exhaustive paths share one
/// source of truth.
fn node_field_tokens(
  kg: &Kg,
  id: u64,
  sketch: Option<&SketchSidecar>,
  embed_root: &str,
) -> Option<[Vec<String>; 4]> {
  let hub_cutoff = crate::sketch::callee_hub_cutoff(kg.node_count());
  let mut scratch = NodeTokenScratch::new();
  let mut fields: [Vec<String>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
  for_each_node_field_token(kg, id, sketch, embed_root, hub_cutoff, &mut scratch, |f, tok| {
    fields[f].push(tok.to_string());
  })?;
  Some(fields)
}

#[inline]
fn write_packed_tf(tf: [u8; 4], out: &mut Vec<u8>) {
  let c0 = tf[0].min(3);
  let c1 = tf[1].min(3);
  let c2 = tf[2].min(3);
  let c3 = tf[3].min(3);
  out.push(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
  if c0 == 3 {
    out.push(tf[0]);
  }
  if c1 == 3 {
    out.push(tf[1]);
  }
  if c2 == 3 {
    out.push(tf[2]);
  }
  if c3 == 3 {
    out.push(tf[3]);
  }
}

#[inline]
fn read_packed_tf(buf: &[u8], pos: &mut usize) -> Option<[u8; 4]> {
  let &flags = buf.get(*pos)?;
  *pos += 1;
  let mut tf = [flags & 3, (flags >> 2) & 3, (flags >> 4) & 3, (flags >> 6) & 3];
  for slot in &mut tf {
    if *slot == 3 {
      let &raw = buf.get(*pos)?;
      *pos += 1;
      *slot = raw;
    }
  }
  Some(tf)
}

/// Per-chunk light-stem cache for [`build_postings`]: each distinct chunk-local token is
/// stemmed at most once, and every stem records whether ≥ 2 distinct raw surface forms
/// produced it (single-form stem lists are pruned before persistence).
#[derive(Default)]
struct StemScratch {
  /// `raw tid -> stem tid + 1`; `0` = not yet stemmed, `u32::MAX` = no stem.
  stem_of_tid: Vec<u32>,
  /// `stem tid -> first raw tid`, or `u32::MAX` once ≥ 2 distinct raw forms map to it.
  first_raw: FastMap<u32, u32>,
  /// `(stem tid, raw tf)` pairs of the current document.
  doc: Vec<(u32, [u8; 4])>,
  key_buf: String,
}

impl StemScratch {
  fn clear(&mut self) {
    self.stem_of_tid.clear();
    self.first_raw.clear();
    self.doc.clear();
  }

  /// The interned `STEM_PREFIX`-keyed stem tid of raw token `tid`, recording `tid` as one of
  /// the stem's surface forms.
  fn stem_of(
    &mut self,
    interner: &mut ChunkInterner,
    tok_counts: &mut Vec<u32>,
    tid: u32,
  ) -> Option<u32> {
    let idx = tid as usize;
    if self.stem_of_tid.len() <= idx {
      self.stem_of_tid.resize(idx + 1, 0);
    }
    let stem_tid = match self.stem_of_tid[idx] {
      u32::MAX => return None,
      0 => {
        let tok = std::str::from_utf8(interner.bytes(tid)).unwrap_or("");
        let Some(stem) = light_stem_opt(tok) else {
          self.stem_of_tid[idx] = u32::MAX;
          return None;
        };
        self.key_buf.clear();
        self.key_buf.push(STEM_PREFIX);
        self.key_buf.push_str(&stem);
        let st = interner.intern_bytes(self.key_buf.as_bytes());
        if st as usize == tok_counts.len() {
          tok_counts.push(0);
        }
        self.stem_of_tid[idx] = st + 1;
        st
      }
      cached => cached - 1,
    };
    match self.first_raw.get_mut(&stem_tid) {
      Some(first) => {
        if *first != tid {
          *first = u32::MAX;
        }
      }
      None => {
        self.first_raw.insert(stem_tid, tid);
      }
    }
    Some(stem_tid)
  }

  /// `(stem key bytes, Some(single raw form) | None)` for every stem seen in this chunk.
  fn surface_forms(&self, interner: &ChunkInterner) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
    self
      .first_raw
      .iter()
      .map(|(&stem_tid, &raw)| {
        (
          interner.bytes(stem_tid).to_vec(),
          (raw != u32::MAX).then(|| interner.bytes(raw).to_vec()),
        )
      })
      .collect()
  }
}

/// Effective definition count `N_eff`: count of rich non-stub nodes (`len1 + len2 + len3 > 0`),
/// falling back to `doc_count.max(1)` when all nodes have Field 0 only.
#[inline]
fn effective_doc_count(node_count: usize, doc_count: u64, lengths: &[[u8; 4]]) -> u64 {
  if node_count == 0 {
    0
  } else {
    let rich = lengths
      .iter()
      .filter(|dl| dl[1] > 0 || dl[2] > 0 || dl[3] > 0)
      .count() as u64;
    if rich == 0 {
      doc_count.max(1)
    } else {
      rich.clamp(1, doc_count.max(1))
    }
  }
}

/// Flat arena-backed string interner with open-addressed hashing (`xxh3_64` used for both
/// lookup and deterministic radix shard routing) — zero per-token heap allocations.
struct ChunkInterner {
  arena: Vec<u8>,
  /// `(byte_off, byte_len, shard_idx)` per interned token.
  spans: Vec<(u32, u32, u16)>,
  /// `(id_plus_1, hash_hi32)`; `0` = empty slot.
  slots: Vec<(u32, u32)>,
  mask: usize,
  shard_mask: usize,
}

impl ChunkInterner {
  fn with_capacity(initial_slots: usize, shard_mask: usize) -> Self {
    let cap = initial_slots.next_power_of_two().max(16);
    Self {
      arena: Vec::with_capacity(cap * 8),
      spans: Vec::with_capacity(cap / 2),
      slots: vec![(0, 0); cap],
      mask: cap - 1,
      shard_mask,
    }
  }

  fn clear(&mut self) {
    self.arena.clear();
    self.spans.clear();
    self.slots.fill((0, 0));
  }

  fn grow(&mut self) {
    let new_cap = self.slots.len() * 2;
    let new_mask = new_cap - 1;
    let mut new_slots = vec![(0u32, 0u32); new_cap];
    for (id, &(off, len, _)) in self.spans.iter().enumerate() {
      let bytes = &self.arena[off as usize..(off + len) as usize];
      let h = xxhash_rust::xxh3::xxh3_64(bytes);
      let tag = (h >> 32) as u32;
      let mut idx = (h as usize) & new_mask;
      while new_slots[idx].0 != 0 {
        idx = (idx + 1) & new_mask;
      }
      new_slots[idx] = (id as u32 + 1, tag);
    }
    self.slots = new_slots;
    self.mask = new_mask;
  }

  #[inline]
  fn intern_bytes(&mut self, bytes: &[u8]) -> u32 {
    if (self.spans.len() + 1) * 10 >= self.slots.len() * 7 {
      self.grow();
    }
    let h = xxhash_rust::xxh3::xxh3_64(bytes);
    let tag = (h >> 32) as u32;
    let mut idx = (h as usize) & self.mask;
    loop {
      let (id1, stag) = self.slots[idx];
      if id1 == 0 {
        let off = self.arena.len() as u32;
        let len = bytes.len() as u32;
        let shard = ((h as usize) & self.shard_mask) as u16;
        let id = self.spans.len() as u32;
        self.arena.extend_from_slice(bytes);
        self.spans.push((off, len, shard));
        self.slots[idx] = (id + 1, tag);
        return id;
      }
      if stag == tag {
        let id = id1 - 1;
        let (off, len, _) = self.spans[id as usize];
        if &self.arena[off as usize..(off + len) as usize] == bytes {
          return id;
        }
      }
      idx = (idx + 1) & self.mask;
    }
  }

  #[inline]
  fn bytes(&self, id: u32) -> &[u8] {
    let (off, len, _) = self.spans[id as usize];
    &self.arena[off as usize..(off + len) as usize]
  }
}

#[derive(Clone, Copy)]
struct MergedToken {
  tok_off: u32,
  tok_len: u32,
  df: u32,
  data_off: usize,
}

struct MergedShard {
  tok_arena: Vec<u8>,
  entries: Vec<MergedToken>,
  merged_bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
struct EncodedToken {
  tok_off: u32,
  tok_len: u32,
  df: u32,
  max_tf_score: f32,
  block_start: u32,
  block_count: u32,
  payload_start: u64,
  payload_len: usize,
}

struct EncodedShard {
  tok_arena: Vec<u8>,
  tokens: Vec<EncodedToken>,
  blocks: Vec<BlockMeta>,
  payload: Vec<u8>,
}

impl EncodedShard {
  #[inline]
  fn tok_bytes(&self, idx: u32) -> &[u8] {
    let t = self.tokens[idx as usize];
    &self.tok_arena[t.tok_off as usize..(t.tok_off + t.tok_len) as usize]
  }
}

struct MergeCursor<'a> {
  tok: &'a [u8],
  shard: u16,
  idx: u32,
}

impl PartialEq for MergeCursor<'_> {
  fn eq(&self, other: &Self) -> bool {
    self.tok == other.tok && self.shard == other.shard && self.idx == other.idx
  }
}
impl Eq for MergeCursor<'_> {}

impl PartialOrd for MergeCursor<'_> {
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    Some(self.cmp(other))
  }
}

impl Ord for MergeCursor<'_> {
  fn cmp(&self, other: &Self) -> Ordering {
    // Min-heap over lexicographical UTF-8 token order.
    other
      .tok
      .cmp(self.tok)
      .then_with(|| other.shard.cmp(&self.shard))
      .then_with(|| other.idx.cmp(&self.idx))
  }
}

#[derive(Clone, Copy, Debug)]
struct TokenMeta {
  df: u32,
  max_tf_score: f32,
  block_start: u32,
  block_count: u32,
}

#[derive(Clone, Copy, Debug)]
struct BlockMeta {
  max_doc_id: u32,
  max_block_tf: f32,
  payload_offset: u64,
  count_flags: u32,
}

impl BlockMeta {
  #[inline]
  fn has_name(self) -> bool {
    (self.count_flags & BLOCK_HAS_NAME_FLAG) != 0
  }
}

/// Build and atomically persist the v11 BP + SIMD-BP16 + VBMW 4-field posting index for `kg`
/// into `dir`, stamped with `base_stamp` using streaming sharded parallel passes (100%
/// byte-identical across thread counts).
pub fn build_postings(
  kg: &Kg,
  dir: &Path,
  base_stamp: u64,
  sketch: Option<&SketchSidecar>,
) -> std::io::Result<()> {
  vorpal_kg::phase_stamp("postings: build start");
  let node_count = kg.node_count();
  let embed_root = crate::embedding_root(kg);
  let hub_cutoff = crate::sketch::callee_hub_cutoff(node_count);
  let nthreads = rayon::current_num_threads().max(1);
  let num_shards = (nthreads * 4).next_power_of_two().clamp(16, 128);
  let shard_mask = num_shards - 1;
  // Exact `u16` relative-id domain (`65_536`) bounds per-chunk transient posting RAM
  // (`16 bits rel_idx + 4 × 8 bits tf = 48 <= 64 bits` in one `u64`).
  let max_u16_chunk = (u16::MAX as usize) + 1;
  let chunk_nodes = node_count.div_ceil(nthreads * 4).clamp(1, max_u16_chunk);

  let mut lengths = vec![[0u8; 4]; node_count];

  struct ChunkOutput<'kg> {
    doc_count: u64,
    field_docs: [u64; 4],
    field_len_sums: [u64; 4],
    file_runs: Vec<(&'kg str, Vec<u32>)>,
    shard_bufs: Vec<Vec<u8>>,
    /// `(stem_posting_key, Some(single raw form) | None = ≥ 2 distinct raw forms)`.
    stem_forms: Vec<(Vec<u8>, Option<Vec<u8>>)>,
  }

  // Pass 1: parallel chunked zero-alloc tokenization -> delta-compressed per-shard chunk runs.
  let chunk_outputs: Vec<ChunkOutput<'_>> = lengths
    .par_chunks_mut(chunk_nodes)
    .enumerate()
    .map_init(
      || {
        (
          NodeTokenScratch::new(),
          ChunkInterner::with_capacity(4096, shard_mask),
          Vec::<(u32, u8)>::with_capacity(64),
          Vec::<u32>::with_capacity(65_536),
          Vec::<u64>::with_capacity(65_536),
          Vec::<u32>::with_capacity(4096),
          Vec::<u32>::with_capacity(4096),
          Vec::<u64>::with_capacity(65_536),
          Vec::<u8>::with_capacity(256),
          StemScratch::default(),
        )
      },
      |(
        tok_scratch,
        interner,
        doc_toks,
        p_tok,
        p_val,
        tok_counts,
        offsets,
        grouped,
        tmp_postings,
        stems,
      ),
       (chunk_idx, lengths_chunk)| {
        let chunk_lo = chunk_idx * chunk_nodes;
        interner.clear();
        p_tok.clear();
        p_val.clear();
        tok_counts.clear();
        stems.clear();

        let mut doc_count = 0u64;
        let mut field_docs = [0u64; 4];
        let mut field_len_sums = [0u64; 4];
        let mut file_runs: Vec<(&str, Vec<u32>)> = Vec::new();

        for (rel_idx, len_slot) in lengths_chunk.iter_mut().enumerate() {
          let id = (chunk_lo + rel_idx) as u64;
          doc_toks.clear();
          let Some((path, lens)) = for_each_node_field_token(
            kg,
            id,
            sketch,
            &embed_root,
            hub_cutoff,
            tok_scratch,
            |f, tok| {
              let tid = interner.intern_bytes(tok.as_bytes());
              if tid as usize == tok_counts.len() {
                tok_counts.push(0);
              }
              doc_toks.push((tid, f as u8));
            },
          ) else {
            continue;
          };
          if lens == [0, 0, 0, 0] {
            continue;
          }
          doc_count += 1;
          *len_slot = lens;
          if let Some((last_path, ids)) = file_runs.last_mut()
            && *last_path == path
          {
            ids.push(id as u32);
          } else {
            file_runs.push((path, vec![id as u32]));
          }
          for f in 0..4 {
            if lens[f] > 0 {
              field_docs[f] += 1;
              field_len_sums[f] += lens[f] as u64;
            }
          }

          let rel_hi = (rel_idx as u64) << 32;
          let emit_stems = lens[1] > 0 || lens[2] > 0 || lens[3] > 0;
          stems.doc.clear();
          let mut push_posting = |tid: u32, tf: [u8; 4]| {
            p_tok.push(tid);
            p_val.push(
              rel_hi
                | ((tf[0] as u64) << 24)
                | ((tf[1] as u64) << 16)
                | ((tf[2] as u64) << 8)
                | (tf[3] as u64),
            );
            if emit_stems && let Some(stem_tid) = stems.stem_of(interner, tok_counts, tid) {
              stems.doc.push((stem_tid, tf));
            }
          };
          if doc_toks.len() == 1 {
            let (tid, f) = doc_toks[0];
            let mut tf = [0u8; 4];
            tf[f as usize] = 1;
            push_posting(tid, tf);
          } else if !doc_toks.is_empty() {
            doc_toks.sort_unstable_by_key(|&(tid, _)| tid);
            let mut cur_tid = doc_toks[0].0;
            let mut tf = [0u8; 4];
            for &(tid, f) in doc_toks.iter() {
              if tid != cur_tid {
                push_posting(cur_tid, tf);
                cur_tid = tid;
                tf = [0u8; 4];
              }
              tf[f as usize] = tf[f as usize].saturating_add(1);
            }
            push_posting(cur_tid, tf);
          }
          if !stems.doc.is_empty() {
            stems.doc.sort_unstable_by_key(|&(stem_tid, _)| stem_tid);
            let mut cur = stems.doc[0].0;
            let mut tf = [0u8; 4];
            for &(stem_tid, raw_tf) in stems.doc.iter() {
              if stem_tid != cur {
                p_tok.push(cur);
                p_val.push(
                  rel_hi
                    | ((tf[0] as u64) << 24)
                    | ((tf[1] as u64) << 16)
                    | ((tf[2] as u64) << 8)
                    | (tf[3] as u64),
                );
                cur = stem_tid;
                tf = [0u8; 4];
              }
              for f in 0..4 {
                tf[f] = tf[f].saturating_add(raw_tf[f]);
              }
            }
            p_tok.push(cur);
            p_val.push(
              rel_hi
                | ((tf[0] as u64) << 24)
                | ((tf[1] as u64) << 16)
                | ((tf[2] as u64) << 8)
                | (tf[3] as u64),
            );
          }
        }
        for &tid in p_tok.iter() {
          tok_counts[tid as usize] += 1;
        }

        // O(N) counting sort by `local_tok_id` preserves exact ascending `rel_id` order.
        let n_toks = tok_counts.len();
        offsets.clear();
        offsets.reserve(n_toks);
        let mut total_p = 0u32;
        for &c in tok_counts.iter() {
          offsets.push(total_p);
          total_p += c;
        }
        grouped.resize(total_p as usize, 0);
        for (&tid, &val) in p_tok.iter().zip(p_val.iter()) {
          let dst = offsets[tid as usize] as usize;
          grouped[dst] = val;
          offsets[tid as usize] = (dst + 1) as u32;
        }

        let mut shard_bufs: Vec<Vec<u8>> = (0..num_shards).map(|_| Vec::new()).collect();
        let mut start = 0usize;
        for (tid, &cnt_u32) in tok_counts.iter().enumerate() {
          let cnt = cnt_u32 as usize;
          if cnt == 0 {
            continue;
          }
          let slice = &grouped[start..start + cnt];
          start += cnt;
          let (off, len, shard) = interner.spans[tid];
          let tok_bytes = &interner.arena[off as usize..(off + len) as usize];

          tmp_postings.clear();
          let first = slice[0];
          let mut prev_rel = (first >> 32) as u32;
          write_varint(chunk_lo as u32 + prev_rel, tmp_postings);
          write_packed_tf(
            [
              (first >> 24) as u8,
              (first >> 16) as u8,
              (first >> 8) as u8,
              first as u8,
            ],
            tmp_postings,
          );
          for &val in &slice[1..] {
            let cur_rel = (val >> 32) as u32;
            write_varint(cur_rel - prev_rel - 1, tmp_postings);
            write_packed_tf(
              [(val >> 24) as u8, (val >> 16) as u8, (val >> 8) as u8, val as u8],
              tmp_postings,
            );
            prev_rel = cur_rel;
          }

          let dst = &mut shard_bufs[shard as usize];
          write_varint(len, dst);
          dst.extend_from_slice(tok_bytes);
          write_varint(cnt as u32, dst);
          write_varint(tmp_postings.len() as u32, dst);
          dst.extend_from_slice(tmp_postings);
        }

        let stem_forms = stems.surface_forms(interner);
        ChunkOutput {
          doc_count,
          field_docs,
          field_len_sums,
          file_runs,
          shard_bufs,
          stem_forms,
        }
      },
    )
    .collect();

  // Merge scalar totals, exact first-appearance `file_groups`, and transpose chunk buffers
  // into per-shard chunk lists in exact ascending chunk order.
  let mut doc_count = 0u64;
  let mut field_docs = [0u64; 4];
  let mut field_len_sums = [0u64; 4];
  let mut file_map: FastMap<&str, usize> = FastMap::default();
  let mut file_groups: Vec<Vec<u32>> = Vec::new();
  let mut shard_chunks: Vec<Vec<Vec<u8>>> = (0..num_shards).map(|_| Vec::new()).collect();
  // Stem key -> `Some(single raw form)` | `None` (≥ 2 distinct raw forms corpus-wide).
  let mut stem_raw: FastMap<Vec<u8>, Option<Vec<u8>>> = FastMap::default();

  for chunk in chunk_outputs {
    for (key, form) in chunk.stem_forms {
      match stem_raw.get_mut(&key) {
        Some(slot) => {
          if slot.is_some() && *slot != form {
            *slot = None;
          }
        }
        None => {
          stem_raw.insert(key, form);
        }
      }
    }
    doc_count += chunk.doc_count;
    for f in 0..4 {
      field_docs[f] += chunk.field_docs[f];
      field_len_sums[f] += chunk.field_len_sums[f];
    }
    for (path, ids) in chunk.file_runs {
      match file_map.get(path) {
        Some(&gi) => file_groups[gi].extend_from_slice(&ids),
        None => {
          let gi = file_groups.len();
          file_map.insert(path, gi);
          file_groups.push(ids);
        }
      }
    }
    for (s, buf) in chunk.shard_bufs.into_iter().enumerate() {
      if !buf.is_empty() {
        shard_chunks[s].push(buf);
      }
    }
  }
  drop(file_map);
  // Stem lists that only ever came from one single surface token are 100% redundant.
  let single_form_stems: FastSet<Vec<u8>> = stem_raw
    .into_iter()
    .filter_map(|(key, single)| single.is_some().then_some(key))
    .collect();
  let eff_doc_count = effective_doc_count(node_count, doc_count, &lengths);

  let avgdl_f64 = [
    if field_docs[0] > 0 { field_len_sums[0] as f64 / field_docs[0] as f64 } else { 0.0 },
    if field_docs[1] > 0 { field_len_sums[1] as f64 / field_docs[1] as f64 } else { 0.0 },
    if field_docs[2] > 0 { field_len_sums[2] as f64 / field_docs[2] as f64 } else { 0.0 },
    if field_docs[3] > 0 { field_len_sums[3] as f64 / field_docs[3] as f64 } else { 0.0 },
  ];
  let avgdl_f32 = [
    avgdl_f64[0] as f32,
    avgdl_f64[1] as f32,
    avgdl_f64[2] as f32,
    avgdl_f64[3] as f32,
  ];

  // Pass 2A: parallel per-shard merge (consuming and freeing chunk buffers per shard) +
  // exact BP informative-term extraction.
  let compute_bp = file_groups.len() > 64;
  let max_gdf = file_groups.len() / 2;
  let node_to_group: Vec<u32> = if compute_bp {
    let mut map = vec![u32::MAX; node_count];
    for (gi, nodes) in file_groups.iter().enumerate() {
      for &id in nodes {
        if (id as usize) < node_count {
          map[id as usize] = gi as u32;
        }
      }
    }
    map
  } else {
    Vec::new()
  };

  struct RunRec {
    chunk_idx: u32,
    byte_off: usize,
    count: u32,
    next: u32,
  }

  type BpTermGroups = Vec<(String, Vec<u32>)>;
  let merged_and_bp: Vec<(MergedShard, BpTermGroups)> = shard_chunks
    .into_par_iter()
    .map(|chunks| {
      if chunks.is_empty() {
        return (
          MergedShard {
            tok_arena: Vec::new(),
            entries: Vec::new(),
            merged_bytes: Vec::new(),
          },
          Vec::new(),
        );
      }
      let total_in_bytes: usize = chunks.iter().map(Vec::len).sum();
      let mut interner = ChunkInterner::with_capacity(1024, 0);
      let mut total_df: Vec<u32> = Vec::new();
      let mut heads: Vec<u32> = Vec::new();
      let mut tails: Vec<u32> = Vec::new();
      let mut runs: Vec<RunRec> = Vec::new();

      for (ci, buf) in chunks.iter().enumerate() {
        let mut pos = 0usize;
        while pos < buf.len() {
          let tok_len = read_varint(buf, &mut pos).unwrap_or(0) as usize;
          let tok_bytes = &buf[pos..pos + tok_len];
          pos += tok_len;
          let df = read_varint(buf, &mut pos).unwrap_or(0);
          let pay_len = read_varint(buf, &mut pos).unwrap_or(0) as usize;
          let pay_off = pos;
          pos += pay_len;

          let tid = interner.intern_bytes(tok_bytes);
          if tid as usize == total_df.len() {
            total_df.push(0);
            heads.push(u32::MAX);
            tails.push(u32::MAX);
          }
          total_df[tid as usize] += df;
          let rec_idx = runs.len() as u32;
          runs.push(RunRec {
            chunk_idx: ci as u32,
            byte_off: pay_off,
            count: df,
            next: u32::MAX,
          });
          let t = tails[tid as usize];
          if t == u32::MAX {
            heads[tid as usize] = rec_idx;
          } else {
            runs[t as usize].next = rec_idx;
          }
          tails[tid as usize] = rec_idx;
        }
      }

      let n_toks = total_df.len();
      let mut sorted_tids: Vec<u32> = (0..n_toks as u32).collect();
      sorted_tids.sort_unstable_by(|&a, &b| interner.bytes(a).cmp(interner.bytes(b)));

      let mut entries: Vec<MergedToken> = Vec::with_capacity(n_toks);
      let mut merged_bytes: Vec<u8> = Vec::with_capacity(total_in_bytes);
      let mut bp_terms: Vec<(String, Vec<u32>)> = Vec::new();
      let mut seen_groups: Vec<u32> = Vec::new();

      for tid in sorted_tids {
        if single_form_stems.contains(interner.bytes(tid)) {
          continue;
        }
        let df = total_df[tid as usize];
        let want_bp = compute_bp && df >= 4;
        if want_bp {
          seen_groups.clear();
        }
        let data_off = merged_bytes.len();
        let mut first_overall = true;
        let mut prev_doc = 0u32;
        let mut cur_rec = heads[tid as usize];
        while cur_rec != u32::MAX {
          let rec = &runs[cur_rec as usize];
          let buf = &chunks[rec.chunk_idx as usize];
          let mut pos = rec.byte_off;
          let mut local_doc = 0u32;
          for k in 0..rec.count {
            let v = read_varint(buf, &mut pos).unwrap_or(0);
            local_doc = if k == 0 {
              v
            } else {
              local_doc + v + 1
            };
            let tf = read_packed_tf(buf, &mut pos).unwrap_or([0; 4]);
            if first_overall {
              write_varint(local_doc, &mut merged_bytes);
              first_overall = false;
            } else {
              write_varint(local_doc - prev_doc - 1, &mut merged_bytes);
            }
            write_packed_tf(tf, &mut merged_bytes);
            prev_doc = local_doc;
            if want_bp {
              let g = node_to_group.get(local_doc as usize).copied().unwrap_or(u32::MAX);
              if g != u32::MAX {
                seen_groups.push(g);
              }
            }
          }
          cur_rec = rec.next;
        }
        let (tok_off, tok_len, _) = interner.spans[tid as usize];
        entries.push(MergedToken {
          tok_off,
          tok_len,
          df,
          data_off,
        });
        if want_bp {
          seen_groups.sort_unstable();
          seen_groups.dedup();
          let gdf = seen_groups.len();
          if gdf >= 4 && gdf <= max_gdf {
            let tok_str = std::str::from_utf8(interner.bytes(tid)).unwrap_or("");
            bp_terms.push((tok_str.to_string(), seen_groups.clone()));
          }
        }
      }
      drop(chunks);
      (
        MergedShard {
          tok_arena: interner.arena,
          entries,
          merged_bytes,
        },
        bp_terms,
      )
    })
    .collect();
  drop(node_to_group);

  let mut merged_shards: Vec<MergedShard> = Vec::with_capacity(merged_and_bp.len());
  let mut all_bp_terms: Vec<(String, Vec<u32>)> = Vec::new();
  for (shard, terms) in merged_and_bp {
    merged_shards.push(shard);
    all_bp_terms.extend(terms);
  }

  write_postings_from_shards(
    dir,
    base_stamp,
    &embed_root,
    node_count,
    doc_count,
    eff_doc_count,
    avgdl_f64,
    avgdl_f32,
    lengths,
    file_groups,
    merged_shards,
    all_bp_terms,
  )?;
  vorpal_kg::phase_stamp("postings: build done");
  Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_postings_from_shards(
  dir: &Path,
  base_stamp: u64,
  embed_root: &str,
  node_count: usize,
  doc_count: u64,
  eff_doc_count: u64,
  avgdl_f64: [f64; 4],
  avgdl_f32: [f32; 4],
  lengths: Vec<[u8; 4]>,
  groups: Vec<Vec<u32>>,
  merged_shards: Vec<MergedShard>,
  bp_terms: Vec<(String, Vec<u32>)>,
) -> std::io::Result<()> {
  let written_tokens: u64 = merged_shards.iter().map(|s| s.entries.len() as u64).sum();
  let (bp_to_orig, orig_to_bp) =
    compute_bp_order_from_terms(node_count, &groups, written_tokens > 0, bp_terms);
  drop(groups);

  let mut lengths_bp = vec![[0u8; 4]; node_count];
  for (bp, &orig) in bp_to_orig.iter().enumerate() {
    lengths_bp[bp] = lengths[orig as usize];
  }
  drop(lengths);

  // RLE-compress `bp_to_orig` into contiguous `(orig_start, len)` runs: shrinks 35.6 MB
  // uncompressed permutation table on Linux down to ~600 KB (58× smaller on disk & RAM!).
  let mut bp_runs: Vec<(u32, u32)> = Vec::new();
  for &orig in &bp_to_orig {
    if let Some(last) = bp_runs.last_mut()
      && last.0.wrapping_add(last.1) == orig
    {
      last.1 += 1;
    } else {
      bp_runs.push((orig, 1));
    }
  }
  drop(bp_to_orig);

  // Pass 2C: parallel per-shard remap + sort + VBMW block encoding (drops each MergedShard
  // as soon as its compact EncodedShard is ready).
  let encoded_shards: Vec<EncodedShard> = merged_shards
    .into_par_iter()
    .map(|shard| {
      let mut tokens = Vec::with_capacity(shard.entries.len());
      let mut blocks = Vec::new();
      let mut payload = Vec::with_capacity(shard.merged_bytes.len());
      let mut postings_buf: Vec<(u32, [u8; 4])> = Vec::new();
      let mut score_buf: Vec<f32> = Vec::with_capacity(BLOCK_DOCS);

      for entry in &shard.entries {
        postings_buf.clear();
        postings_buf.reserve(entry.df as usize);
        let mut pos = entry.data_off;
        let mut orig_doc = 0u32;
        for k in 0..entry.df {
          let v = read_varint(&shard.merged_bytes, &mut pos).unwrap_or(0);
          orig_doc = if k == 0 { v } else { orig_doc + v + 1 };
          let tf = read_packed_tf(&shard.merged_bytes, &mut pos).unwrap_or([0; 4]);
          postings_buf.push((orig_to_bp[orig_doc as usize], tf));
        }
        postings_buf.sort_unstable_by_key(|&(bp, _)| bp);

        let block_start = blocks.len() as u32;
        let payload_start = payload.len() as u64;
        for chunk in postings_buf.chunks(BLOCK_DOCS) {
          score_buf.clear();
          for &(bp_id, tf) in chunk {
            let dl = lengths_bp[bp_id as usize];
            // Compute BMW block upper bounds at `FIELD_WEIGHTS_MAX` (`w_anchor = 1.5`) so
            // Block-Max WAND pruning remains 100% sound for any calibrated `w_anchor ∈ [0.0, 1.5]`.
            score_buf.push(bm25_term(bm25f_pseudo_tf_with_anchor(
              tf,
              dl,
              avgdl_f32,
              FIELD_WEIGHTS_MAX[3],
            )));
          }
          emit_vbmw_blocks(chunk, &score_buf, &mut blocks, &mut payload);
        }
        let block_count = (blocks.len() as u32) - block_start;
        let payload_len = payload.len() - payload_start as usize;
        let max_tf_score = blocks[block_start as usize..blocks.len()]
          .iter()
          .fold(0.0f32, |m, b| m.max(b.max_block_tf));
        tokens.push(EncodedToken {
          tok_off: entry.tok_off,
          tok_len: entry.tok_len,
          df: entry.df,
          max_tf_score,
          block_start,
          block_count,
          payload_start,
          payload_len,
        });
      }
      EncodedShard {
        tok_arena: shard.tok_arena,
        tokens,
        blocks,
        payload,
      }
    })
    .collect();
  drop(orig_to_bp);

  // Pass 2D: k-way lexicographical merge index + streaming write directly to `postings.bin.tmp`
  // (zero duplicate `token_table`, `blocks`, or `payload` copies in RAM).
  let total_blocks: u64 = encoded_shards.iter().map(|s| s.blocks.len() as u64).sum();
  let mut merge_order: Vec<(u16, u32)> = Vec::with_capacity(written_tokens as usize);
  let mut heap: BinaryHeap<MergeCursor<'_>> = BinaryHeap::with_capacity(encoded_shards.len());
  for (si, shard) in encoded_shards.iter().enumerate() {
    if !shard.tokens.is_empty() {
      heap.push(MergeCursor {
        tok: shard.tok_bytes(0),
        shard: si as u16,
        idx: 0,
      });
    }
  }
  while let Some(top) = heap.pop() {
    merge_order.push((top.shard, top.idx));
    let next = top.idx + 1;
    let shard = &encoded_shards[top.shard as usize];
    if (next as usize) < shard.tokens.len() {
      heap.push(MergeCursor {
        tok: shard.tok_bytes(next),
        shard: top.shard,
        idx: next,
      });
    }
  }

  let mut first_byte_counts = [0u32; 256];
  let mut token_strings_bytes = 0u64;
  for &(si, ti) in &merge_order {
    let bytes = encoded_shards[si as usize].tok_bytes(ti);
    if let Some(&b0) = bytes.first() {
      first_byte_counts[b0 as usize] += 1;
    }
    token_strings_bytes += bytes.len() as u64;
  }
  let mut first_byte_buckets = [0u32; 257];
  let mut acc = 0u32;
  for b in 0..256 {
    first_byte_buckets[b] = acc;
    acc += first_byte_counts[b];
  }
  first_byte_buckets[256] = acc;
  let mut bp_starts_out: Vec<u32> = Vec::with_capacity(bp_runs.len());
  let mut orig_starts_out: Vec<u32> = Vec::with_capacity(bp_runs.len());
  let mut bp_acc = 0u32;
  for &(orig_start, len) in &bp_runs {
    bp_starts_out.push(bp_acc);
    orig_starts_out.push(orig_start);
    bp_acc += len;
  }

  let tmp = dir.join("postings.bin.tmp");
  let path = dir.join("postings.bin");
  {
    let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
    let mut written = 0usize;
    fn write_slice(
      out: &mut std::io::BufWriter<fs::File>,
      written: &mut usize,
      s: &[u8],
    ) -> std::io::Result<()> {
      out.write_all(s)?;
      *written += s.len();
      Ok(())
    }
    write_slice(&mut out, &mut written, MAGIC)?;
    write_slice(&mut out, &mut written, &VERSION.to_le_bytes())?;
    write_slice(&mut out, &mut written, &base_stamp.to_le_bytes())?;
    write_slice(&mut out, &mut written, &(node_count as u64).to_le_bytes())?;
    write_slice(&mut out, &mut written, &doc_count.to_le_bytes())?;
    write_slice(&mut out, &mut written, &eff_doc_count.to_le_bytes())?;
    for a in &avgdl_f64 {
      write_slice(&mut out, &mut written, &a.to_le_bytes())?;
    }
    write_slice(&mut out, &mut written, &written_tokens.to_le_bytes())?;
    write_slice(&mut out, &mut written, &token_strings_bytes.to_le_bytes())?;
    write_slice(&mut out, &mut written, &(bp_runs.len() as u64).to_le_bytes())?;
    write_slice(&mut out, &mut written, &total_blocks.to_le_bytes())?;
    debug_assert_eq!(written, HEADER_BYTES);

    let root_bytes = embed_root.as_bytes();
    write_slice(&mut out, &mut written, &(root_bytes.len() as u32).to_le_bytes())?;
    write_slice(&mut out, &mut written, root_bytes)?;
    let pad_root = (8 - (written & 7)) & 7;
    if pad_root > 0 {
      write_slice(&mut out, &mut written, &[0u8; 8][..pad_root])?;
    }

    write_slice(&mut out, &mut written, bytemuck::cast_slice(&lengths_bp))?;
    for &v in &bp_starts_out {
      write_slice(&mut out, &mut written, &v.to_le_bytes())?;
    }
    for &v in &orig_starts_out {
      write_slice(&mut out, &mut written, &v.to_le_bytes())?;
    }
    for &b in &first_byte_buckets {
      write_slice(&mut out, &mut written, &b.to_le_bytes())?;
    }
    let pad_meta = (8 - (written & 7)) & 7;
    if pad_meta > 0 {
      write_slice(&mut out, &mut written, &[0u8; 8][..pad_meta])?;
    }

    // Stream fixed-stride sorted `token_meta` + trailing string-end sentinel.
    let mut running_str_off = 0u64;
    let mut running_block_start = 0u32;
    for &(si, ti) in &merge_order {
      let shard = &encoded_shards[si as usize];
      let tok = shard.tokens[ti as usize];
      let bytes = shard.tok_bytes(ti);
      let mut meta = [0u8; TOKEN_META_BYTES];
      meta[0..8].copy_from_slice(&running_str_off.to_le_bytes());
      meta[8..12].copy_from_slice(&tok.df.to_le_bytes());
      meta[12..16].copy_from_slice(&tok.max_tf_score.to_le_bytes());
      meta[16..20].copy_from_slice(&running_block_start.to_le_bytes());
      meta[20..24].copy_from_slice(&tok.block_count.to_le_bytes());
      write_slice(&mut out, &mut written, &meta)?;
      running_str_off += bytes.len() as u64;
      running_block_start += tok.block_count;
    }
    write_slice(&mut out, &mut written, &running_str_off.to_le_bytes())?;

    // Stream concatenated UTF-8 `token_strings`, padded to 8-byte alignment.
    for &(si, ti) in &merge_order {
      let bytes = encoded_shards[si as usize].tok_bytes(ti);
      write_slice(&mut out, &mut written, bytes)?;
    }
    let pad_blocks = (8 - (written & 7)) & 7;
    if pad_blocks > 0 {
      write_slice(&mut out, &mut written, &[0u8; 8][..pad_blocks])?;
    }

    // Stream `blocks`.
    let mut running_payload_off = 0u64;
    for &(si, ti) in &merge_order {
      let shard = &encoded_shards[si as usize];
      let tok = shard.tokens[ti as usize];
      let b0 = tok.block_start as usize;
      let b1 = b0 + tok.block_count as usize;
      for b in &shard.blocks[b0..b1] {
        let global_off = running_payload_off + (b.payload_offset - tok.payload_start);
        let mut rec = [0u8; BLOCK_META_BYTES];
        rec[0..4].copy_from_slice(&b.max_doc_id.to_le_bytes());
        rec[4..8].copy_from_slice(&b.max_block_tf.to_le_bytes());
        rec[8..16].copy_from_slice(&global_off.to_le_bytes());
        rec[16..20].copy_from_slice(&b.count_flags.to_le_bytes());
        write_slice(&mut out, &mut written, &rec)?;
      }
      running_payload_off += tok.payload_len as u64;
    }

    // Stream `payload`.
    for &(si, ti) in &merge_order {
      let shard = &encoded_shards[si as usize];
      let tok = shard.tokens[ti as usize];
      let p0 = tok.payload_start as usize;
      write_slice(&mut out, &mut written, &shard.payload[p0..p0 + tok.payload_len])?;
    }
    out.flush()?;
  }
  fs::rename(&tmp, &path)?;
  Ok(())
}

/// The corpus-level statistics a hand-built v11 postings fixture carries beside its lists.
#[cfg(test)]
struct V5Corpus<'a> {
  node_count: usize,
  doc_count: u64,
  avgdl_f64: [f64; 4],
  avgdl_f32: [f32; 4],
  lengths: &'a [[u8; 4]],
  groups: &'a [Vec<u32>],
}

#[cfg(test)]
fn write_v5_postings(
  dir: &Path,
  base_stamp: u64,
  corpus: &V5Corpus,
  lists: HashMap<String, Vec<(u32, [u8; 4])>>,
) -> std::io::Result<()> {
  let V5Corpus {
    node_count,
    doc_count,
    avgdl_f64,
    avgdl_f32,
    lengths,
    groups,
  } = *corpus;
  type TokenPostings = (String, Vec<(u32, [u8; 4])>);
  let mut sorted: Vec<TokenPostings> =
    lists.into_iter().filter(|(_, p)| !p.is_empty()).collect();
  sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));

  let compute_bp = groups.len() > 64;
  let max_gdf = groups.len() / 2;
  let mut node_to_group = if compute_bp {
    vec![u32::MAX; node_count]
  } else {
    Vec::new()
  };
  if compute_bp {
    for (gi, nodes) in groups.iter().enumerate() {
      for &id in nodes {
        if (id as usize) < node_count {
          node_to_group[id as usize] = gi as u32;
        }
      }
    }
  }

  let mut tok_arena = Vec::new();
  let mut entries = Vec::with_capacity(sorted.len());
  let mut merged_bytes = Vec::new();
  let mut bp_terms = Vec::new();
  let mut seen_groups = Vec::new();

  for (tok, mut postings) in sorted {
    postings.sort_unstable_by_key(|&(id, _)| id);
    let tok_off = tok_arena.len() as u32;
    let tok_len = tok.len() as u32;
    tok_arena.extend_from_slice(tok.as_bytes());
    let data_off = merged_bytes.len();
    let mut prev_doc = 0u32;
    let want_bp = compute_bp && postings.len() >= 4;
    if want_bp {
      seen_groups.clear();
    }
    for (k, &(id, tf)) in postings.iter().enumerate() {
      if k == 0 {
        write_varint(id, &mut merged_bytes);
      } else {
        write_varint(id - prev_doc - 1, &mut merged_bytes);
      }
      write_packed_tf(tf, &mut merged_bytes);
      prev_doc = id;
      if want_bp {
        let g = node_to_group.get(id as usize).copied().unwrap_or(u32::MAX);
        if g != u32::MAX {
          seen_groups.push(g);
        }
      }
    }
    entries.push(MergedToken {
      tok_off,
      tok_len,
      df: postings.len() as u32,
      data_off,
    });
    if want_bp {
      seen_groups.sort_unstable();
      seen_groups.dedup();
      if seen_groups.len() >= 4 && seen_groups.len() <= max_gdf {
        bp_terms.push((tok, seen_groups.clone()));
      }
    }
  }

  let eff_doc_count = effective_doc_count(node_count, doc_count, lengths);
  write_postings_from_shards(
    dir,
    base_stamp,
    "",
    node_count,
    doc_count,
    eff_doc_count,
    avgdl_f64,
    avgdl_f32,
    lengths.to_vec(),
    groups.to_vec(),
    vec![MergedShard {
      tok_arena,
      entries,
      merged_bytes,
    }],
    bp_terms,
  )
}

/// Min-heap wrapper for top-`k` BM25F survivors: `.peek()` yields the WORST resident doc
/// (lowest `score`, tie-broken by largest `doc_id` — exact inverse of `(score desc, id asc)`).
#[derive(Clone, Copy)]
struct TopHeapDoc {
  score: f32,
  id: u32,
  matched_concepts: u16,
}

impl PartialEq for TopHeapDoc {
  fn eq(&self, other: &Self) -> bool {
    self.score.to_bits() == other.score.to_bits() && self.id == other.id
  }
}
impl Eq for TopHeapDoc {}

impl PartialOrd for TopHeapDoc {
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    Some(self.cmp(other))
  }
}

impl Ord for TopHeapDoc {
  fn cmp(&self, other: &Self) -> Ordering {
    // Max-heap keeps the WORST item at root: smaller score is "greater" (evicted first),
    // and on equal score larger id is "greater" (evicted first).
    other.score.total_cmp(&self.score).then(self.id.cmp(&other.id))
  }
}

/// Stateful Block-Max WAND posting-list cursor over 128-doc delta-varint blocks.
/// Zero-copy view over packed 20-byte little-endian [`BlockMeta`] records inside the
/// mmap'd `postings.bin` file (eliminating ~30 MiB heap copy + faulting on Linux kernel).
#[derive(Clone, Copy)]
struct BlocksSlice<'a>(&'a [u8]);

impl<'a> BlocksSlice<'a> {
  #[inline]
  fn len(self) -> usize {
    self.0.len() / BLOCK_META_BYTES
  }

  #[inline]
  fn is_empty(self) -> bool {
    self.len() == 0
  }

  #[inline]
  fn get(self, idx: usize) -> Option<BlockMeta> {
    let off = idx.checked_mul(BLOCK_META_BYTES)?;
    let b = self.0.get(off..off + BLOCK_META_BYTES)?;
    Some(BlockMeta {
      max_doc_id: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
      max_block_tf: f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
      payload_offset: u64::from_le_bytes([
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
      ]),
      count_flags: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
    })
  }

  #[inline]
  fn at(self, idx: usize) -> BlockMeta {
    let off = idx * BLOCK_META_BYTES;
    let b = &self.0[off..off + BLOCK_META_BYTES];
    BlockMeta {
      max_doc_id: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
      max_block_tf: f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
      payload_offset: u64::from_le_bytes([
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
      ]),
      count_flags: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
    }
  }

  #[inline]
  fn max_doc_at(self, idx: usize) -> u32 {
    let off = idx * BLOCK_META_BYTES;
    u32::from_le_bytes([
      self.0[off],
      self.0[off + 1],
      self.0[off + 2],
      self.0[off + 3],
    ])
  }

  #[inline]
  fn slice(self, start: usize, end: usize) -> Option<Self> {
    let lo = start.checked_mul(BLOCK_META_BYTES)?;
    let hi = end.checked_mul(BLOCK_META_BYTES)?;
    Some(Self(self.0.get(lo..hi)?))
  }

  /// First index `>= start` where `max_doc_id >= target` (binary search over mmap bytes).
  #[inline]
  fn partition_point_from(self, start: usize, target: u32) -> usize {
    let mut lo = start;
    let mut hi = self.len();
    while lo < hi {
      let mid = lo + ((hi - lo) >> 1);
      if self.max_doc_at(mid) < target {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    lo
  }
}

struct BmwCursor<'a> {
  orig_idx: usize,
  df: u32,
  idf: f32,
  max_score: f32,
  counts_as_concept: bool,
  is_literal: bool,
  is_bridge: bool,
  is_rare_literal: bool,
  /// Concept group index (`0..MAX_CONCEPT_GROUPS`) tying a raw query term and its
  /// index-time `\x01stem` fallback together so within-group scoring takes `max(raw, stem)`
  /// and counts the concept ONCE (zero double-counting, exact `coord(q, d)`).
  group_id: Option<u8>,
  blocks: BlocksSlice<'a>,
  payload: &'a [u8],
  /// Index into `blocks` of the currently decoded block (or `blocks.len()` when exhausted).
  block_idx: usize,
  /// Decoded postings for `blocks[block_idx]`.
  decoded: Vec<(u32, [u8; 4])>,
  /// Current position inside `decoded`.
  pos: usize,
  /// Current doc_id (`u32::MAX` when exhausted).
  cur_doc: u32,
  /// Current TF quad at `cur_doc`.
  cur_tf: [u8; 4],
}

impl<'a> BmwCursor<'a> {
  #[allow(clippy::too_many_arguments)]
  fn new(
    orig_idx: usize,
    meta: TokenMeta,
    idf: f32,
    counts_as_concept: bool,
    is_literal: bool,
    is_bridge: bool,
    is_rare_literal: bool,
    group_id: Option<u8>,
    all_blocks: BlocksSlice<'a>,
    payload: &'a [u8],
  ) -> Option<Self> {
    let start = meta.block_start as usize;
    let end = start.checked_add(meta.block_count as usize)?;
    let blocks = all_blocks.slice(start, end)?;
    if blocks.is_empty() {
      return None;
    }
    let mut cursor = Self {
      orig_idx,
      df: meta.df,
      idf,
      max_score: idf * meta.max_tf_score,
      counts_as_concept,
      is_literal,
      is_bridge,
      is_rare_literal,
      group_id,
      blocks,
      payload,
      block_idx: 0,
      decoded: Vec::with_capacity(BLOCK_DOCS),
      pos: 0,
      cur_doc: u32::MAX,
      cur_tf: [0; 4],
    };
    cursor.load_block(0);
    Some(cursor)
  }

  #[inline]
  fn load_block(&mut self, mut idx: usize) {
    while idx < self.blocks.len() {
      self.block_idx = idx;
      decode_block(self.payload, self.blocks.at(idx), &mut self.decoded);
      self.pos = 0;
      if let Some(&(id, tf)) = self.decoded.first() {
        self.cur_doc = id;
        self.cur_tf = tf;
        return;
      }
      idx += 1;
    }
    self.block_idx = self.blocks.len();
    self.decoded.clear();
    self.pos = 0;
    self.cur_doc = u32::MAX;
    self.cur_tf = [0; 4];
  }

  /// Advance by exactly one posting.
  #[inline]
  fn advance_one(&mut self) {
    if self.cur_doc == u32::MAX {
      return;
    }
    self.pos += 1;
    if let Some(&(id, tf)) = self.decoded.get(self.pos) {
      self.cur_doc = id;
      self.cur_tf = tf;
    } else {
      self.load_block(self.block_idx + 1);
    }
  }

  /// Advance to the first posting with `doc_id >= target`, skipping entire compressed blocks
  /// via binary search on `BlockMeta::max_doc_id` without decoding skipped blocks.
  #[inline]
  fn advance_to(&mut self, target: u32) {
    if self.cur_doc >= target || self.cur_doc == u32::MAX {
      return;
    }
    // If `target` lies past the currently decoded block, jump straight to the target block.
    if target > self.blocks.max_doc_at(self.block_idx) {
      let next_blk = self.blocks.partition_point_from(self.block_idx + 1, target);
      self.load_block(next_blk);
      if self.cur_doc == u32::MAX {
        return;
      }
    }
    // Binary search inside the decoded 128-doc block.
    let slice = &self.decoded[self.pos..];
    let rel = slice.partition_point(|&(id, _)| id < target);
    self.pos += rel;
    if let Some(&(id, tf)) = self.decoded.get(self.pos) {
      self.cur_doc = id;
      self.cur_tf = tf;
    } else {
      self.load_block(self.block_idx + 1);
    }
  }

  /// Shallow skip-block upper bound `(block_max_score, block_max_doc_id)` for `target`
  /// WITHOUT decoding any new block. Returns `(0.0, u32::MAX)` if `target` is past the
  /// end of this posting list.
  #[inline]
  fn shallow_block_bound(&self, target: u32) -> (f32, u32) {
    if self.block_idx >= self.blocks.len() {
      return (0.0, u32::MAX);
    }
    if target <= self.blocks.max_doc_at(self.block_idx) {
      let b = self.blocks.at(self.block_idx);
      return (self.idf * b.max_block_tf, b.max_doc_id);
    }
    let idx = self.blocks.partition_point_from(self.block_idx + 1, target);
    match self.blocks.get(idx) {
      Some(b) => (self.idf * b.max_block_tf, b.max_doc_id),
      None => (0.0, u32::MAX),
    }
  }
}

/// A loaded v11 zero-copy mmap BP + adaptive SIMD-BP16 + VBMW BM25F posting index.
/// `lengths`, `bp_starts`, `orig_starts`, `token_meta`, `token_strings`, `blocks`, and
/// `payload` ALL stay zero-copy inside `store` — O(1) open (`~0.03 ms`, zero per-token
/// heap allocations, eliminating ~50–80 MiB permanent RSS and ~25 ms warm / ~250 ms cold
/// open latency at Linux kernel scale).
pub struct Postings {
  stamp: u64,
  embed_root: String,
  store: std::sync::Arc<vorpal_mem::MappedStore>,
  lengths_start: usize,
  lengths_end: usize,
  token_meta_start: usize,
  token_strings_start: usize,
  first_byte_buckets: [u32; 257],
  blocks_start: usize,
  blocks_end: usize,
  /// RLE-compressed bijection `bp_id → original KG node_id`: zero-copy mmap `PodColumn<u32>`.
  bp_starts: vorpal_mem::PodColumn<u32>,
  orig_starts: vorpal_mem::PodColumn<u32>,
  /// Participating docs (nodes with ≥1 token in any field) — BM25F's N.
  doc_count: u64,
  /// Exact corpus definition count (nodes with non-empty context/sketch/anchor fields),
  /// persisted in the v11 header so open never touches cold `lengths_bp` pages.
  eff_doc_count: u64,
  /// Mean non-empty field lengths `[avgdl_0, avgdl_1, avgdl_2, avgdl_3]`, cast once from f64.
  avgdl: [f32; 4],
}

impl Postings {
  /// Canonical tree prefix persisted with this generation's postings (empty when absent).
  pub(crate) fn embed_root(&self) -> &str {
    &self.embed_root
  }

  #[inline]
  fn all_blocks(&self) -> BlocksSlice<'_> {
    BlocksSlice(&self.store.as_bytes()[self.blocks_start..self.blocks_end])
  }

  #[inline]
  fn payload(&self) -> &[u8] {
    &self.store.as_bytes()[self.blocks_end..]
  }

  #[inline]
  fn token_str_off(&self, idx: usize) -> usize {
    let mmap = self.store.as_bytes();
    let at = self.token_meta_start + idx * TOKEN_META_BYTES;
    u64::from_le_bytes(mmap[at..at + 8].try_into().expect("8B str_off")) as usize
  }

  #[inline]
  fn token_bytes_at(&self, idx: usize) -> &[u8] {
    let s = self.token_str_off(idx);
    let e = self.token_str_off(idx + 1);
    let mmap = self.store.as_bytes();
    mmap
      .get(self.token_strings_start + s..self.token_strings_start + e)
      .unwrap_or(&[])
  }

  #[inline]
  fn token_meta_at(&self, idx: usize) -> TokenMeta {
    let mmap = self.store.as_bytes();
    let at = self.token_meta_start + idx * TOKEN_META_BYTES;
    TokenMeta {
      df: u32::from_le_bytes(mmap[at + 8..at + 12].try_into().expect("4B")),
      max_tf_score: f32::from_le_bytes(mmap[at + 12..at + 16].try_into().expect("4B")),
      block_start: u32::from_le_bytes(mmap[at + 16..at + 20].try_into().expect("4B")),
      block_count: u32::from_le_bytes(mmap[at + 20..at + 24].try_into().expect("4B")),
    }
  }

  #[inline]
  fn token_meta(&self, token: &str) -> Option<TokenMeta> {
    let key = token.as_bytes();
    let &b0 = key.first()?;
    let mut lo = self.first_byte_buckets[b0 as usize] as usize;
    let mut hi = self.first_byte_buckets[b0 as usize + 1] as usize;
    while lo < hi {
      let mid = lo + ((hi - lo) >> 1);
      match self.token_bytes_at(mid).cmp(key) {
        std::cmp::Ordering::Less => lo = mid + 1,
        std::cmp::Ordering::Greater => hi = mid,
        std::cmp::Ordering::Equal => return Some(self.token_meta_at(mid)),
      }
    }
    None
  }

  #[inline]
  fn doc_lengths(&self, bp_id: u32) -> [u8; 4] {
    let mmap = self.store.as_bytes();
    let off = self.lengths_start + (bp_id as usize) * 4;
    if off + 4 <= self.lengths_end {
      [mmap[off], mmap[off + 1], mmap[off + 2], mmap[off + 3]]
    } else {
      [0; 4]
    }
  }

  #[inline]
  fn bp_to_orig_id(&self, bp: u32) -> u32 {
    let bp_starts: &[u32] = &self.bp_starts;
    let idx = bp_starts.partition_point(|&s| s <= bp);
    if idx == 0 {
      return bp;
    }
    let r = idx - 1;
    self.orig_starts[r].wrapping_add(bp.wrapping_sub(bp_starts[r]))
  }

  /// Inverse lookup `orig_id → bp_id` over RLE `bp_runs` (used only by warm-time masked
  /// holdout calibration probes so BMW pruning remains 100% sound on every unmasked block).
  fn orig_to_bp_id(&self, orig: u32) -> Option<u32> {
    let bp_starts: &[u32] = &self.bp_starts;
    let orig_starts: &[u32] = &self.orig_starts;
    if bp_starts.is_empty() {
      return Some(orig);
    }
    let total_nodes = (self.lengths_end.saturating_sub(self.lengths_start) / 4) as u32;
    for r in 0..bp_starts.len() {
      let start = orig_starts[r];
      let bp_s = bp_starts[r];
      let bp_e = bp_starts.get(r + 1).copied().unwrap_or(total_nodes);
      let len = bp_e.saturating_sub(bp_s);
      if orig >= start && orig < start.saturating_add(len) {
        return Some(bp_s + (orig - start));
      }
    }
    None
  }

  /// Zero-copy O(1) mmap load of `dir`'s posting index if present, v11, and structurally sound.
  /// `None` is always safe: callers fall back to exhaustive scans.
  pub fn load(dir: &Path) -> Option<Postings> {
    let path = dir.join("postings.bin");
    let store = std::sync::Arc::new(
      vorpal_mem::MappedStore::map_file(
        &path,
        vorpal_mem::StoreKind::AnnCodes,
        vorpal_mem::AccessPattern::Random,
        vorpal_mem::Hotness::Hot,
        &vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(0, 0)),
      )
      .ok()?,
    );
    let mmap = store.as_bytes();
    if mmap.len() < HEADER_BYTES + 4 || &mmap[0..4] != MAGIC {
      return None;
    }
    if u32::from_le_bytes(mmap[4..8].try_into().ok()?) != VERSION {
      return None;
    }
    let stamp = u64::from_le_bytes(mmap[8..16].try_into().ok()?);
    let node_count = u64::from_le_bytes(mmap[16..24].try_into().ok()?) as usize;
    let doc_count = u64::from_le_bytes(mmap[24..32].try_into().ok()?);
    let eff_doc_count = u64::from_le_bytes(mmap[32..40].try_into().ok()?);
    let avgdl = [
      f64::from_le_bytes(mmap[40..48].try_into().ok()?) as f32,
      f64::from_le_bytes(mmap[48..56].try_into().ok()?) as f32,
      f64::from_le_bytes(mmap[56..64].try_into().ok()?) as f32,
      f64::from_le_bytes(mmap[64..72].try_into().ok()?) as f32,
    ];
    let token_count = u64::from_le_bytes(mmap[72..80].try_into().ok()?) as usize;
    let token_strings_bytes = u64::from_le_bytes(mmap[80..88].try_into().ok()?) as usize;
    let bp_run_count = u64::from_le_bytes(mmap[88..96].try_into().ok()?) as usize;
    let blocks_count = u64::from_le_bytes(mmap[96..104].try_into().ok()?) as usize;

    let root_len = u32::from_le_bytes(mmap[HEADER_BYTES..HEADER_BYTES + 4].try_into().ok()?) as usize;
    let root_start = HEADER_BYTES + 4;
    let root_end = root_start.checked_add(root_len)?;
    let embed_root = std::str::from_utf8(mmap.get(root_start..root_end)?).ok()?.to_string();
    let lengths_start = root_end.checked_next_multiple_of(8)?;

    let lengths_bytes = node_count.checked_mul(4)?;
    let lengths_end = lengths_start.checked_add(lengths_bytes)?;
    let bp_bytes = bp_run_count.checked_mul(4)?;
    let bp_starts_start = lengths_end;
    let orig_starts_start = bp_starts_start.checked_add(bp_bytes)?;
    let buckets_start = orig_starts_start.checked_add(bp_bytes)?;
    let buckets_end = buckets_start.checked_add(257 * 4)?;
    let token_meta_start = buckets_end.checked_next_multiple_of(8)?;
    let token_meta_bytes = token_count.checked_mul(TOKEN_META_BYTES)?.checked_add(8)?;
    let token_strings_start = token_meta_start.checked_add(token_meta_bytes)?;
    let token_strings_end = token_strings_start.checked_add(token_strings_bytes)?;
    let blocks_start = token_strings_end.checked_next_multiple_of(8)?;
    let blocks_bytes = blocks_count.checked_mul(BLOCK_META_BYTES)?;
    let blocks_end = blocks_start.checked_add(blocks_bytes)?;
    if blocks_end > mmap.len() {
      return None;
    }

    let bp_starts = if bp_run_count == 0 {
      vorpal_mem::PodColumn::from_vec(Vec::new())
    } else {
      vorpal_mem::PodColumn::from_mapped_le(&store, bp_starts_start, bp_bytes, u32::from_le_bytes)
        .ok()?
    };
    let orig_starts = if bp_run_count == 0 {
      vorpal_mem::PodColumn::from_vec(Vec::new())
    } else {
      vorpal_mem::PodColumn::from_mapped_le(&store, orig_starts_start, bp_bytes, u32::from_le_bytes)
        .ok()?
    };
    if bp_run_count == 0 && node_count != 0 {
      return None;
    }
    if bp_run_count > 0 {
      let bs: &[u32] = &bp_starts;
      if bs[0] != 0 || (bs[bp_run_count - 1] as usize) >= node_count {
        return None;
      }
    }

    let mut first_byte_buckets = [0u32; 257];
    for (i, slot) in first_byte_buckets.iter_mut().enumerate() {
      let off = buckets_start + i * 4;
      *slot = u32::from_le_bytes(mmap[off..off + 4].try_into().ok()?);
    }
    if first_byte_buckets[0] != 0 || first_byte_buckets[256] as usize != token_count {
      return None;
    }
    if first_byte_buckets.windows(2).any(|w| w[0] > w[1]) {
      return None;
    }

    let sentinel_off = token_meta_start + token_count * TOKEN_META_BYTES;
    let sentinel = u64::from_le_bytes(mmap[sentinel_off..sentinel_off + 8].try_into().ok()?) as usize;
    if sentinel != token_strings_bytes {
      return None;
    }
    if token_count > 0 {
      let first_off =
        u64::from_le_bytes(mmap[token_meta_start..token_meta_start + 8].try_into().ok()?) as usize;
      if first_off != 0 {
        return None;
      }
    }

    let payload_len = mmap.len() - blocks_end;
    let blocks_slice = BlocksSlice(&mmap[blocks_start..blocks_end]);
    if mmap.len() <= FULL_VALIDATE_BLOCKS_MAX_BYTES {
      let mut prev_str_off = 0usize;
      for i in 0..token_count {
        let at = token_meta_start + i * TOKEN_META_BYTES;
        let str_off = u64::from_le_bytes(mmap[at..at + 8].try_into().ok()?) as usize;
        let next_off = u64::from_le_bytes(
          mmap[at + TOKEN_META_BYTES..at + TOKEN_META_BYTES + 8]
            .try_into()
            .ok()?,
        ) as usize;
        if str_off < prev_str_off || next_off < str_off || next_off > token_strings_bytes {
          return None;
        }
        prev_str_off = next_off;
        let block_start = u32::from_le_bytes(mmap[at + 16..at + 20].try_into().ok()?) as usize;
        let block_count = u32::from_le_bytes(mmap[at + 20..at + 24].try_into().ok()?) as usize;
        if block_start.checked_add(block_count)? > blocks_count {
          return None;
        }
      }
      for i in 0..blocks_count {
        if (blocks_slice.at(i).payload_offset as usize) > payload_len {
          return None;
        }
      }
    } else if blocks_count > 0 {
      if (blocks_slice.at(0).payload_offset as usize) > payload_len
        || (blocks_slice.at(blocks_count - 1).payload_offset as usize) > payload_len
      {
        return None;
      }
    }
    Some(Postings {
      stamp,
      embed_root,
      store,
      lengths_start,
      lengths_end,
      token_meta_start,
      token_strings_start,
      first_byte_buckets,
      blocks_start,
      blocks_end,
      bp_starts,
      orig_starts,
      doc_count,
      eff_doc_count,
      avgdl,
    })
  }

  pub fn stamp(&self) -> u64 {
    self.stamp
  }

  /// Corpus-derived rare-compound splitter (Koehn & Knight, EACL 2003): splits an ASCII
  /// token `tok` (`len >= 6`, not an inflected `-ing`/`-ed` word with an existing stem) ONLY
  /// when `tok` and its stem are rare (`effective_df < ⌈√N_eff⌉`) and there exists a split
  /// `(left, right)` (`len >= 3` each, non-suffix right half) whose geometric mean frequency
  /// clears `√N_eff` (`df(left) · df(right) > N_eff`, both strictly more common than `tok`).
  /// Zero arbitrary constants; prevents shredding common words into rare 3-letter noise.
  pub(crate) fn split_rare_compound<'a>(&self, tok: &'a str) -> Option<(&'a str, &'a str)> {
    if tok.len() < 6 || !tok.is_ascii() || self.eff_doc_count == 0 {
      return None;
    }
    let raw_df = self.doc_freq(tok);
    let stem_df = light_stem_opt(tok)
      .and_then(|st| self.token_meta(&stem_posting_key(&st)).map(|m| m.df as u64))
      .unwrap_or(0);
    let effective_df = raw_df.max(stem_df);
    let rare_df_cutoff = (self.eff_doc_count as f64).sqrt().ceil() as u64;
    if effective_df >= rare_df_cutoff
      || (stem_df > raw_df && (tok.ends_with("ing") || tok.ends_with("ed")))
    {
      return None;
    }
    let min_prod = self.eff_doc_count as u128;
    let mut best_prod = min_prod;
    let mut best_split: Option<(&'a str, &'a str)> = None;
    for cut in 3..=tok.len() - 3 {
      let left = &tok[..cut];
      let right = &tok[cut..];
      if matches!(
        right,
        "ing" | "ion" | "tion" | "ment" | "ness" | "able" | "ible" | "ity" | "ive" | "ous"
          | "ful" | "est" | "ers" | "ies" | "ied"
      ) {
        continue;
      }
      let df_l = self.doc_freq(left);
      let df_r = self.doc_freq(right);
      if df_l > effective_df && df_r > effective_df {
        let prod = (df_l as u128) * (df_r as u128);
        if prod > best_prod {
          best_prod = prod;
          best_split = Some((left, right));
        }
      }
    }
    best_split
  }

  /// Total participating documents (BM25F's `N`).
  pub fn doc_count(&self) -> u64 {
    self.doc_count
  }

  /// Mean non-empty field lengths `[avgdl_0, avgdl_1, avgdl_2, avgdl_3]`.
  #[cfg(test)]
  pub(crate) fn avgdl(&self) -> [f32; 4] {
    self.avgdl
  }

  /// Document frequency of `token` in the posting index (0 if absent).
  pub fn doc_freq(&self, token: &str) -> u64 {
    self.token_meta(token).map_or(0, |m| m.df as u64)
  }

  /// Nonnegative Lucene IDF of `token` (0.0 if absent or `doc_count == 0`).
  pub fn token_idf(&self, token: &str) -> f32 {
    let df = self.doc_freq(token);
    if df == 0 || self.doc_count == 0 {
      return 0.0;
    }
    bm25_idf(self.doc_count, df)
  }

  #[inline]
  fn blocks_of(&self, meta: TokenMeta) -> BlocksSlice<'_> {
    let start = meta.block_start as usize;
    let end = start + meta.block_count as usize;
    self.all_blocks().slice(start, end).unwrap_or(BlocksSlice(&[]))
  }

  /// Decode all Field-0 (`tf0 > 0`) node ids for one token, skipping entire blocks without
  /// any name hits via `BlockMeta::has_name`.
  fn decode_name_ids(&self, meta: TokenMeta) -> Vec<u32> {
    let mut out = Vec::new();
    let mut buf = Vec::with_capacity(BLOCK_DOCS);
    let blocks = self.blocks_of(meta);
    let payload = self.payload();
    for bi in 0..blocks.len() {
      let b = blocks.at(bi);
      if !b.has_name() {
        continue;
      }
      decode_block(payload, b, &mut buf);
      for &(id, tf) in &buf {
        if tf[0] > 0 {
          out.push(id);
        }
      }
    }
    out
  }

  /// Node ids whose **Field 0 (name)** contains **all** of `query_tokens` (ascending).
  /// Pure name-channel AND intersection — context and sketch postings (`tf0 == 0`) are
  /// excluded so name matching keeps exact scan semantics, using skip-block `HAS_NAME`
  /// pruning and galloping over larger lists.
  pub fn candidates(&self, query_tokens: &[String]) -> Option<Vec<u32>> {
    if query_tokens.is_empty() {
      return None;
    }
    let mut metas: Vec<TokenMeta> = Vec::with_capacity(query_tokens.len());
    for token in query_tokens {
      match self.token_meta(token) {
        Some(meta) => metas.push(meta),
        None => return Some(Vec::new()),
      }
    }
    metas.sort_by_key(|m| m.df);
    let mut out = self.decode_name_ids(metas[0]);
    if out.is_empty() {
      return Some(out);
    }
    if metas.len() > 1 {
      let payload = self.payload();
      let mut buf = Vec::with_capacity(BLOCK_DOCS);
      for &meta in &metas[1..] {
        let blocks = self.blocks_of(meta);
        let mut blk_idx = 0usize;
        let mut decoded_blk = usize::MAX;
        let mut write = 0usize;
        for read in 0..out.len() {
          let target = out[read];
          if blk_idx < blocks.len() && blocks.max_doc_at(blk_idx) < target {
            blk_idx = blocks.partition_point_from(blk_idx + 1, target);
          }
          let Some(b) = blocks.get(blk_idx) else {
            break;
          };
          if !b.has_name() {
            continue;
          }
          if decoded_blk != blk_idx {
            decode_block(payload, b, &mut buf);
            decoded_blk = blk_idx;
          }
          if let Ok(pos) = buf.binary_search_by_key(&target, |&(id, _)| id)
            && buf[pos].1[0] > 0
          {
            out[write] = target;
            write += 1;
          }
        }
        out.truncate(write);
        if out.is_empty() {
          break;
        }
      }
    }
    for slot in &mut out {
      *slot = self.bp_to_orig_id(*slot);
    }
    out.sort_unstable();
    Some(out)
  }

  /// Multi-field Robertson BM25F ranking over admitted nodes (sorted-token order,
  /// `(score desc, id asc)` under `total_cmp`, structural ≥ 2 distinct-token floor on
  /// multi-token queries).
  pub fn bm25_ranked(
    &self,
    query_tokens: &[String],
    pool: usize,
    admit: impl Fn(u32) -> bool,
  ) -> Option<Vec<u64>> {
    self.bm25_ranked_masked(query_tokens, pool, admit, None)
  }

  /// [`Postings::bm25_ranked`] with optional holdout masking (`Some((masked_id, doc_tokens))`):
  /// subtracts `doc_tokens`'s per-token counts from Field 2 of `masked_id` (and its Field-2
  /// length) so warm-time doc-comment holdout probes cannot leak verbatim doc matches.
  pub fn bm25_ranked_masked(
    &self,
    query_tokens: &[String],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
  ) -> Option<Vec<u64>> {
    self.bm25_ranked_weighted(query_tokens, &[], pool, admit, mask_doc, None)
  }

  /// Exact Block-Max WAND weighted BM25F with optional soft expansion terms (`extra_terms`,
  /// e.g. corpus-mined abbreviations or RM3 PRF terms) and optional Sequential Dependence
  /// Model (SDM) ordered-bigram / proximity rescoring over top-`2*pool` survivors
  /// (`sdm_ctx = Some((kg, sketch))`). Accumulates surviving docs in canonical sorted-token
  /// order — **100% bit-identical** to exhaustive BM25F.
  pub fn bm25_ranked_weighted(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>, bool)>,
  ) -> Option<Vec<u64>> {
    self.bm25_ranked_with_bridge(query_tokens, extra_terms, &[], pool, admit, mask_doc, sdm_ctx)
  }

  /// [`Postings::bm25_ranked_weighted`] with subordinate neural vocabulary-bridge terms
  /// (`bridge_terms`): bridge terms carry soft weights (`< 0.5`, strictly subordinate to
  /// literal query terms so 2-literal hits ALWAYS outrank 1-literal+1-bridge hits) AND
  /// count toward `required` concepts ONLY alongside at least one literal query term
  /// (`matched_literals >= 1` whenever any literal query term exists in the corpus),
  /// structurally preventing zero-literal-match synonym distractors from crowding out
  /// literal hits. Block-Max WAND pruning remains **100% bit-identical** to exhaustive scoring.
  #[allow(clippy::too_many_arguments)]
  pub fn bm25_ranked_with_bridge(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    bridge_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>, bool)>,
  ) -> Option<Vec<u64>> {
    self
      .bm25_ranked_with_bridge_scored(
        query_tokens,
        extra_terms,
        bridge_terms,
        pool,
        admit,
        mask_doc,
        sdm_ctx,
      )
      .map(|pairs| pairs.into_iter().map(|(id, _)| id).collect())
  }

  /// Like [`Postings::bm25_ranked_with_bridge`], returning `(node_id, bm25f_sdm_score)`
  /// pairs for Empirical Null-CDF Fisher Log-Odds Fusion + Continuous NQC (`ann.fusion.calib`),
  /// using [`Bm25Params::default`].
  #[allow(clippy::too_many_arguments)]
  pub fn bm25_ranked_with_bridge_scored(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    bridge_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>, bool)>,
  ) -> Option<Vec<(u64, f32)>> {
    self.bm25_ranked_with_bridge_scored_params(
      query_tokens,
      extra_terms,
      bridge_terms,
      pool,
      admit,
      mask_doc,
      sdm_ctx,
      Bm25Params::default(),
    )
  }

  /// [`Postings::bm25_ranked_with_bridge_scored`] with corpus-calibrated [`Bm25Params`]
  /// (`w_anchor` and query-local dispersion `centrality_lambda`, from `ann.bm25.calib`).
  #[allow(clippy::too_many_arguments)]
  pub fn bm25_ranked_with_bridge_scored_params(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    bridge_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>, bool)>,
    params: Bm25Params,
  ) -> Option<Vec<(u64, f32)>> {
    self.bm25_ranked_with_bridge_scored_params_fallback(
      query_tokens,
      extra_terms,
      bridge_terms,
      pool,
      admit,
      mask_doc,
      sdm_ctx,
      params,
      false,
    )
  }

  /// Like [`Postings::bm25_ranked_with_bridge_scored_params`], optionally enabling one
  /// starvation-gated soft-disjunction (`req_concepts = 1`) secondary Block-Max WAND pass
  /// when strict `required > 1` matching yields fewer than `(pool / 4).max(1)` candidates.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn bm25_ranked_with_bridge_scored_params_fallback(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    bridge_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>, bool)>,
    params: Bm25Params,
    allow_soft_fallback: bool,
  ) -> Option<Vec<(u64, f32)>> {
    let mut rows = self.bm25_scored_pre_centrality_with_fallback(
      query_tokens,
      extra_terms,
      bridge_terms,
      pool,
      admit,
      mask_doc,
      sdm_ctx,
      params.w_anchor,
      allow_soft_fallback,
    )?;
    if let Some((kg, _, _)) = sdm_ctx
      && kg.edge_count() > 0
      && rows.len() > 1
    {
      apply_bm25_dispersion_centrality(&mut rows, pool, params.centrality_lambda);
    }
    rows.truncate(pool);
    Some(rows.into_iter().map(|(id, score, _, _, _)| (id as u64, score)).collect())
  }

  /// Exact Block-Max WAND + post-WAND SDM (`coord`, `dice`, `doc_cov`, `bigrams`, `pf * kf`)
  /// BEFORE adding query-local dispersion centrality, returning `(orig_id, base_score, deg,
  /// centrality, pfkf)` sorted by `(base_score desc, orig_id asc)`. Shared verbatim between
  /// query-time scoring and warm-time `ann.bm25.calib` grid search (one WAND pass per `w_anchor`,
  /// evaluating all `centrality_lambda` values in memory with zero divergence).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn bm25_scored_pre_centrality(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    bridge_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>, bool)>,
    w_anchor: f32,
  ) -> Option<Vec<PreCentralityRow>> {
    self.bm25_scored_pre_centrality_with_fallback(
      query_tokens,
      extra_terms,
      bridge_terms,
      pool,
      admit,
      mask_doc,
      sdm_ctx,
      w_anchor,
      false,
    )
  }

  /// Internal implementation of [`Postings::bm25_scored_pre_centrality`] with optional
  /// starvation-gated soft-disjunction (`req_concepts = 1`) secondary WAND pass.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn bm25_scored_pre_centrality_with_fallback(
    &self,
    query_tokens: &[String],
    extra_terms: &[(String, f32)],
    bridge_terms: &[(String, f32)],
    pool: usize,
    admit: impl Fn(u32) -> bool,
    mask_doc: Option<(u32, &[String])>,
    sdm_ctx: Option<(&Kg, Option<&SketchSidecar>, bool)>,
    w_anchor: f32,
    allow_soft_fallback: bool,
  ) -> Option<Vec<PreCentralityRow>> {
    if query_tokens.is_empty() || self.doc_count == 0 || pool == 0 {
      return None;
    }
    let w_anchor = w_anchor.clamp(0.0, FIELD_WEIGHTS_MAX[3]);
    let mut sorted: Vec<&String> = query_tokens.iter().collect();
    sorted.sort_unstable();
    sorted.dedup();
    let non_fn_count = sorted
      .iter()
      .filter(|t| !vorpal_ann::is_query_function_word(t))
      .count();
    let damp_fn = mask_doc.is_none() && non_fn_count >= 2;
    let concept_count = if damp_fn { non_fn_count } else { sorted.len() };
    let required = concept_count.min(2);
    // `(token, weight, counts_as_concept, is_literal, is_bridge, group_id)`
    // Dual raw (`1.0`) + subordinate `\x01stem` (`0.75`) and Koehn & Knight (EACL 2003)
    // rare-compound splits (`0.50`) share one `concept_group` (`max` — preserves exact raw IDF
    // while recovering inflected and compound-split matches with zero double-counting).
    let enable_stems = sdm_ctx.is_some() && mask_doc.is_none();
    let mut terms: Vec<(String, f32, bool, bool, bool, Option<u8>)> = Vec::with_capacity(
      sorted.len() * 2 + extra_terms.len() + bridge_terms.len(),
    );
    let mut next_group: u8 = 0;
    let mut raw_content_tokens: Vec<&str> = Vec::with_capacity(sorted.len());
    for t in &sorted {
      if damp_fn && vorpal_ann::is_query_function_word(t) {
        terms.push(((*t).clone(), 0.25f32, false, false, false, None));
      } else {
        raw_content_tokens.push(t.as_str());
        let raw_df = self.doc_freq(t);
        let mut opened_stem = None;
        let mut group_id: Option<u8> = None;
        if enable_stems
          && (next_group as usize) < MAX_CONCEPT_GROUPS
          && let Some(st) = light_stem_opt(t)
        {
          let skey = stem_posting_key(&st);
          if let Some(smeta) = self.token_meta(&skey) {
            let stem_df = smeta.df as u64;
            // Scale-invariant Lavrenko & Croft (2001) 5% corpus stop-zone over effective
            // definitions: skip a secondary stem list only when the stem spans > 5% of real
            // definitions AND the raw surface form already covers > 50% of those postings.
            let zipf_redundant = stem_df.saturating_mul(20) > self.eff_doc_count
              && raw_df.saturating_mul(2) > stem_df;
            if stem_df > raw_df && !zipf_redundant {
              // Structural midpoint `3/4` of the concept weight band `[0.5, 1.0]`: subordinate
              // to exact raw surface matches (`1.0`) while recovering inflected forms.
              let g = next_group;
              next_group += 1;
              group_id = Some(g);
              opened_stem = Some((skey, 0.75f32, g));
            }
          }
        }
        // Corpus-derived rare-compound splitting (Koehn & Knight, EACL 2003): admits non-function
        // halves of rare/OOV compounds inside `t`'s `concept_group` at weight `0.50` (zero
        // double-counting against `t`, zero arbitrary constants).
        let mut compound_parts: Vec<&str> = Vec::new();
        if enable_stems
          && (group_id.is_some() || (next_group as usize) < MAX_CONCEPT_GROUPS)
          && let Some((left, right)) = self.split_rare_compound(t)
        {
          for part in [left, right] {
            if !vorpal_ann::is_query_function_word(part)
              && !sorted.iter().any(|s| s.as_str() == part)
              && !terms.iter().any(|(q, _, _, _, _, _)| q == part)
            {
              compound_parts.push(part);
            }
          }
          if !compound_parts.is_empty() && group_id.is_none() {
            group_id = Some(next_group);
            next_group += 1;
          }
        }
        terms.push(((*t).clone(), 1.0f32, true, true, false, group_id));
        if let Some((skey, stem_w, g)) = opened_stem {
          terms.push((skey, stem_w, true, true, false, Some(g)));
        }
        if let Some(g) = group_id {
          for part in compound_parts {
            terms.push((part.to_string(), 0.5f32, true, true, false, Some(g)));
          }
        }
      }
    }
    for (tok, weight) in extra_terms {
      if *weight > 0.0 && !terms.iter().any(|(q, _, _, _, _, _)| q == tok) {
        let is_concept = *weight >= 0.5;
        terms.push((tok.clone(), *weight, is_concept, is_concept, false, None));
      }
    }
    for (tok, weight) in bridge_terms {
      if *weight > 0.0 {
        if let Some(existing) = terms.iter_mut().find(|(q, _, _, _, _, _)| q == tok) {
          if !existing.3 {
            // Upgrade soft extra term (e.g. abbrev/RM3) to a non-literal bridge concept
            // while keeping the larger subordinate weight.
            existing.1 = existing.1.max(*weight);
            existing.2 = true;
            existing.4 = true;
          }
        } else {
          terms.push((tok.clone(), *weight, true, false, true, None));
        }
      }
    }
    terms.sort_by(|a, b| a.0.cmp(&b.0));

    // Precompute per-term holdout masking deltas if `mask_doc` is active.
    let mask_info: Vec<Option<(u32, u8, u8)>> = terms
      .iter()
      .map(|(token, _, _, _, _, _)| {
        mask_doc.map(|(mid, toks)| {
          let count = toks
            .iter()
            .filter(|t| t.as_str() == token.as_str())
            .count()
            .min(u8::MAX as usize) as u8;
          (mid, count, toks.len().min(u8::MAX as usize) as u8)
        })
      })
      .collect();

    let all_blocks = self.all_blocks();
    let payload = self.payload();
    // Compute total literal query IDF (one entry per raw literal, excluding `\x01` stems) so
    // an ultra-rare discriminating literal carrying >= 50% of total query IDF (and IDF >= 7.5)
    // satisfies admissibility on its own.
    let total_lit_idf: f32 = terms
      .iter()
      .filter(|(tok, _, _, is_lit, _, _)| *is_lit && !tok.starts_with(STEM_PREFIX))
      .filter_map(|(tok, w, _, _, _, _)| {
        self.token_meta(tok.as_str()).map(|m| bm25_idf(self.doc_count, m.df as u64) * w)
      })
      .sum();
    let rare_idf_floor = (total_lit_idf * 0.50).max(7.5);
    let rare_df_cap = rare_df_cap_for_corpus(self.eff_doc_count);
    let build_cursors = || -> Vec<BmwCursor<'_>> {
      let mut out: Vec<BmwCursor<'_>> = Vec::with_capacity(terms.len());
      for (orig_idx, (token, weight, counts_as_concept, is_literal, is_bridge, group_id)) in
        terms.iter().enumerate()
      {
        let Some(meta) = self.token_meta(token.as_str()) else {
          continue;
        };
        let idf = bm25_idf(self.doc_count, meta.df as u64) * *weight;
        if idf <= 0.0 {
          continue;
        }
        let is_stem = token.starts_with(STEM_PREFIX);
        // Only actual raw query content tokens (never synthetic expansions like bigram joins or
        // mined abbreviations) may satisfy single-term rare-literal admissibility on their own.
        let is_raw_literal = *is_literal && !is_stem && raw_content_tokens.contains(&token.as_str());
        let is_rare_literal =
          is_raw_literal && (idf >= rare_idf_floor || (meta.df as u64) <= rare_df_cap);
        if let Some(c) = BmwCursor::new(
          orig_idx,
          meta,
          idf,
          *counts_as_concept,
          *is_literal,
          *is_bridge,
          is_rare_literal,
          *group_id,
          all_blocks,
          payload,
        ) {
          out.push(c);
        }
      }
      out
    };
    let cursors = build_cursors();
    let had_cursors = !cursors.is_empty();
    // Require ≥1 literal query match whenever at least one literal query token exists in
    // the corpus — EXCEPT when ≥2 high-confidence neural bridge concepts match a doc
    // (unblocking pure paraphrases like "clone object recursively" -> `deepcopy`).
    let min_literals: usize = usize::from(cursors.iter().any(|c| c.is_literal));
    let allow_bridge_only: bool = cursors.iter().filter(|c| c.is_bridge).count() >= 2;
    let allow_rare_single: bool = cursors.iter().any(|c| c.is_rare_literal);

    // Structural 2× rerank overfetch (`pool * 2`, matching `take = pool * 2` in `lib.rs`)
    // for post-WAND static quality + SDM rescoring; collapse to `pool` when every literal
    // term lies in the corpus's > 5% Lavrenko & Croft Zipf stop-zone (`min_lit_df / N_eff > 0.05`)
    // so Block-Max WAND pruning stays tight at any corpus scale.
    let min_lit_df = cursors
      .iter()
      .filter(|c| c.is_literal)
      .map(|c| c.df as u64)
      .min()
      .unwrap_or(0);
    let heap_k = if sdm_ctx.is_some() {
      if min_lit_df.saturating_mul(20) > self.eff_doc_count {
        pool
      } else {
        pool.saturating_mul(2)
      }
    } else {
      pool
    };
    // Exact BMW pruning even under holdout masking: map `masked_id` to its single `mid_bp`
    // and never score-prune or skip past `mid_bp`, while pruning all other blocks at full
    // WAND speed (100% bit-identical to unpruned!).
    let mid_bp: Option<u32> = mask_doc.and_then(|(mid, _)| self.orig_to_bp_id(mid));
    let bmw_prune = mask_doc.is_none() || mid_bp.is_some();

    struct BmwPass<'a> {
      req_concepts: usize,
      allow_bridge_only: bool,
      allow_rare_single: bool,
      target_k: usize,
      mid_bp: Option<u32>,
      bmw_prune: bool,
      exclude: Option<&'a HashSet<u32>>,
    }
    let run_bmw_pass = |mut cursors: Vec<BmwCursor<'_>>, pass: &BmwPass<'_>| -> BinaryHeap<TopHeapDoc> {
      if pass.target_k == 0 || cursors.is_empty() {
        return BinaryHeap::new();
      }
      let clamp_target = |cur: u32, target: u32| -> u32 {
        match pass.mid_bp {
          Some(mbp) if cur < mbp && mbp < target => mbp,
          _ => target,
        }
      };

      let mut top: BinaryHeap<TopHeapDoc> = BinaryHeap::with_capacity(pass.target_k + 1);
      let mut eval_order: Vec<usize> = Vec::with_capacity(cursors.len());

      loop {
        cursors.retain(|c| c.cur_doc != u32::MAX);
        let mut active_c_mask = 0u32;
        let mut active_c_ungrouped = 0usize;
        let mut active_l_mask = 0u32;
        let mut active_l_ungrouped = 0usize;
        let mut active_bridge = 0usize;
        let mut active_rare = 0usize;
        for c in &cursors {
          if c.counts_as_concept {
            if let Some(g) = c.group_id {
              active_c_mask |= 1u32 << g;
            } else {
              active_c_ungrouped += 1;
            }
          }
          if c.is_literal {
            if let Some(g) = c.group_id {
              active_l_mask |= 1u32 << g;
            } else {
              active_l_ungrouped += 1;
            }
          }
          if c.is_bridge {
            active_bridge += 1;
          }
          if c.is_rare_literal {
            active_rare += 1;
          }
        }
        let active_concepts = active_c_mask.count_ones() as usize + active_c_ungrouped;
        let active_literals = active_l_mask.count_ones() as usize + active_l_ungrouped;
        let can_satisfy = (active_concepts >= pass.req_concepts && active_literals >= min_literals)
          || (pass.allow_bridge_only && active_bridge >= 2)
          || (pass.allow_rare_single && active_rare >= 1);
        if !can_satisfy {
          break;
        }
        cursors.sort_unstable_by(|a, b| a.cur_doc.cmp(&b.cur_doc).then(a.orig_idx.cmp(&b.orig_idx)));

        let at_masked = pass.mid_bp.is_some_and(|mbp| cursors.iter().any(|c| c.cur_doc == mbp));
        let theta = if pass.bmw_prune && !at_masked && top.len() >= pass.target_k {
          top.peek().map_or(0.0, |w| w.score)
        } else {
          0.0
        };

        // Locate pivot term `p`: first prefix whose group-deduped cumulative upper bound clears
        // `theta` and satisfies `(req_concepts, min_literals)`, `(>=2 bridge)`, or `(>=1 rare literal)`.
        let mut ub_sum = 0.0f32;
        let mut ub_group = [0.0f32; MAX_CONCEPT_GROUPS];
        let mut c_mask = 0u32;
        let mut c_ungrouped = 0usize;
        let mut l_mask = 0u32;
        let mut l_ungrouped = 0usize;
        let mut bridge_cnt = 0usize;
        let mut rare_cnt = 0usize;
        let mut pivot: Option<usize> = None;
        for (i, c) in cursors.iter().enumerate() {
          if let Some(g) = c.group_id {
            let gi = g as usize;
            if c.max_score > ub_group[gi] {
              ub_sum += c.max_score - ub_group[gi];
              ub_group[gi] = c.max_score;
            }
          } else {
            ub_sum += c.max_score;
          }
          if c.counts_as_concept {
            if let Some(g) = c.group_id {
              c_mask |= 1u32 << g;
            } else {
              c_ungrouped += 1;
            }
          }
          if c.is_literal {
            if let Some(g) = c.group_id {
              l_mask |= 1u32 << g;
            } else {
              l_ungrouped += 1;
            }
          }
          if c.is_bridge {
            bridge_cnt += 1;
          }
          if c.is_rare_literal {
            rare_cnt += 1;
          }
          let concept_cnt = c_mask.count_ones() as usize + c_ungrouped;
          let literal_cnt = l_mask.count_ones() as usize + l_ungrouped;
          let ok_terms = (concept_cnt >= pass.req_concepts && literal_cnt >= min_literals)
            || (pass.allow_bridge_only && bridge_cnt >= 2)
            || (pass.allow_rare_single && rare_cnt >= 1);
          if ok_terms && (theta == 0.0 || ub_sum + BMW_EPS >= theta) {
            pivot = Some(i);
            break;
          }
        }
        let Some(mut p) = pivot else {
          break;
        };
        let pivot_doc = cursors[p].cur_doc;
        while p + 1 < cursors.len() && cursors[p + 1].cur_doc == pivot_doc {
          p += 1;
        }

        // Exact Block-Max upper-bound pruning over `[pivot_doc ..= min_block_end]` without
        // decoding blocks that cannot beat `theta` or satisfy the term gate.
        if theta > 0.0 {
          let mut bm_ungrouped = 0.0f32;
          let mut bm_group = [0.0f32; MAX_CONCEPT_GROUPS];
          let mut bm_c_mask = 0u32;
          let mut bm_c_ungrouped = 0usize;
          let mut bm_l_mask = 0u32;
          let mut bm_l_ungrouped = 0usize;
          let mut bm_bridge = 0usize;
          let mut bm_rare = 0usize;
          let mut min_block_end = u32::MAX;
          for c in &cursors[..=p] {
            let (bmax, bend) = c.shallow_block_bound(pivot_doc);
            if bmax > 0.0 {
              if let Some(g) = c.group_id {
                let gi = g as usize;
                if bmax > bm_group[gi] {
                  bm_group[gi] = bmax;
                }
              } else {
                bm_ungrouped += bmax;
              }
              if c.counts_as_concept {
                if let Some(g) = c.group_id {
                  bm_c_mask |= 1u32 << g;
                } else {
                  bm_c_ungrouped += 1;
                }
              }
              if c.is_literal {
                if let Some(g) = c.group_id {
                  bm_l_mask |= 1u32 << g;
                } else {
                  bm_l_ungrouped += 1;
                }
              }
              if c.is_bridge {
                bm_bridge += 1;
              }
              if c.is_rare_literal {
                bm_rare += 1;
              }
            }
            if bend < min_block_end {
              min_block_end = bend;
            }
          }
          let bm_concepts = bm_c_mask.count_ones() as usize + bm_c_ungrouped;
          let bm_literals = bm_l_mask.count_ones() as usize + bm_l_ungrouped;
          let bm_sum = bm_ungrouped + bm_group[..next_group as usize].iter().sum::<f32>();
          let bm_ok = (bm_concepts >= pass.req_concepts && bm_literals >= min_literals)
            || (pass.allow_bridge_only && bm_bridge >= 2)
            || (pass.allow_rare_single && bm_rare >= 1);
          if !bm_ok || bm_sum + BMW_EPS < theta {
            let mut next_doc = min_block_end.saturating_add(1);
            if let Some(after) = cursors.get(p + 1) {
              next_doc = next_doc.min(after.cur_doc);
            }
            next_doc = next_doc.max(pivot_doc.saturating_add(1));
            // Advance the longest posting list in `0..=p` (maximum skip leverage).
            let mut pick = 0usize;
            let mut best_df = 0u32;
            for (i, c) in cursors[..=p].iter().enumerate() {
              if c.df >= best_df {
                best_df = c.df;
                pick = i;
              }
            }
            let target = clamp_target(cursors[pick].cur_doc, next_doc);
            cursors[pick].advance_to(target);
            continue;
          }
        }

        if cursors[0].cur_doc == pivot_doc {
          // Every cursor `0..=p` sits at `pivot_doc` (in BP space). Map back to `orig_id`
          // only for evaluated pivot survivors (zero translation cost on skipped blocks!).
          let dl_base = self.doc_lengths(pivot_doc);
          let orig_id = self.bp_to_orig_id(pivot_doc);
          let excluded = pass.exclude.is_some_and(|ex| ex.contains(&orig_id));
          if dl_base != [0, 0, 0, 0] && !excluded && admit(orig_id) {
            // Sort `0..=p` by canonical `orig_idx` so f32 additions run in IDENTICAL order
            // to non-BMW / exhaustive BM25F (bit-identical scores and tie-breaking).
            eval_order.clear();
            eval_order.extend(0..=p);
            eval_order.sort_unstable_by_key(|&idx| cursors[idx].orig_idx);

            let mut ungrouped_score = 0.0f32;
            let mut group_score = [0.0f32; MAX_CONCEPT_GROUPS];
            let mut g_c_mask = 0u32;
            let mut u_concepts = 0usize;
            let mut g_l_mask = 0u32;
            let mut u_literals = 0usize;
            let mut matched_bridge = 0usize;
            let mut matched_rare = 0usize;
            for &idx in &eval_order {
              let c = &cursors[idx];
              let mut tf = c.cur_tf;
              let mut dl = dl_base;
              if let Some((mid, sub_tf, sub_dl)) = mask_info[c.orig_idx]
                && orig_id == mid
              {
                tf[2] = tf[2].saturating_sub(sub_tf);
                dl[2] = dl[2].saturating_sub(sub_dl);
              }
              if tf == [0, 0, 0, 0] {
                continue;
              }
              let pseudo_tf = bm25f_pseudo_tf_with_anchor(tf, dl, self.avgdl, w_anchor);
              if pseudo_tf <= 0.0 {
                continue;
              }
              let term_s = c.idf * bm25_term(pseudo_tf);
              if let Some(g) = c.group_id {
                let gi = g as usize;
                if term_s > group_score[gi] {
                  group_score[gi] = term_s;
                }
              } else {
                ungrouped_score += term_s;
              }
              if c.counts_as_concept {
                if let Some(g) = c.group_id {
                  g_c_mask |= 1u32 << g;
                } else {
                  u_concepts += 1;
                }
              }
              if c.is_literal {
                if let Some(g) = c.group_id {
                  g_l_mask |= 1u32 << g;
                } else {
                  u_literals += 1;
                }
              }
              if c.is_bridge {
                matched_bridge += 1;
              }
              if c.is_rare_literal {
                matched_rare += 1;
              }
            }
            let score = ungrouped_score + group_score[..next_group as usize].iter().sum::<f32>();
            let matched = g_c_mask.count_ones() as usize + u_concepts;
            let matched_literals = g_l_mask.count_ones() as usize + u_literals;
            let doc_ok = (matched >= pass.req_concepts && matched_literals >= min_literals)
              || (pass.allow_bridge_only && matched_bridge >= 2)
              || (pass.allow_rare_single && matched_rare >= 1);
            if doc_ok {
              let candidate = TopHeapDoc {
                score,
                id: orig_id,
                matched_concepts: matched.min(u16::MAX as usize) as u16,
              };
              if top.len() < pass.target_k {
                top.push(candidate);
              } else if let Some(&worst) = top.peek()
                && candidate < worst
              {
                top.pop();
                top.push(candidate);
              }
            }
          }
          for c in &mut cursors[..=p] {
            c.advance_one();
          }
        } else {
          // Align a lagging cursor `< pivot_doc` to `pivot_doc` (pick longest list first).
          let mut pick = 0usize;
          let mut best_df = 0u32;
          for (i, c) in cursors[..p].iter().enumerate() {
            if c.cur_doc < pivot_doc && c.df >= best_df {
              best_df = c.df;
              pick = i;
            }
          }
          let target = clamp_target(cursors[pick].cur_doc, pivot_doc);
          cursors[pick].advance_to(target);
        }
      }
      top
    };

    let primary_pass = BmwPass {
      req_concepts: required,
      allow_bridge_only,
      allow_rare_single,
      target_k: heap_k,
      mid_bp,
      bmw_prune,
      exclude: None,
    };
    let top = run_bmw_pass(cursors, &primary_pass);

    let mut ranked: Vec<(u32, f32, u16)> = top
      .into_iter()
      .map(|d| (d.id, d.score, d.matched_concepts))
      .collect();
    // Starvation-gated soft-disjunction fallback: when strict multi-concept WAND yields
    // `< (pool / 4).max(1)` hits (even after neural bridging), run ONE secondary exact WAND
    // pass at `req_concepts = 1` (skipping primary hits) and merge BEFORE post-WAND SDM +
    // `coord` + `pf*kf` + centrality rescoring so all survivors are ranked uniformly.
    if allow_soft_fallback
      && required > 1
      && mask_doc.is_none()
      && had_cursors
      && ranked.len() < (pool / 4).max(1)
    {
      let fallback_k = heap_k.saturating_sub(ranked.len());
      if fallback_k > 0 {
        let existing: HashSet<u32> = ranked.iter().map(|&(id, _, _)| id).collect();
        let fallback_pass = BmwPass {
          req_concepts: 1,
          allow_bridge_only: false,
          allow_rare_single: false,
          target_k: fallback_k,
          mid_bp: None,
          bmw_prune: true,
          exclude: Some(&existing),
        };
        let fallback_top = run_bmw_pass(build_cursors(), &fallback_pass);
        ranked.extend(
          fallback_top
            .into_iter()
            .map(|d| (d.id, d.score, d.matched_concepts)),
        );
      }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    // Post-WAND rescoring over top-`min(ranked.len(), 192)` BM25F survivors (< 0.15 ms):
    // 1. Multi-concept query coverage coordination (`coord(q, d)`) when `|Q| >= 2`;
    // 2. Sequential Dependence Model (Metzler & Croft SIGIR 2005): ordered/window content-term
    //    bigrams inside `name` (1.25×) and `doc_sentence`;
    // 3. Query-independent static quality prior (Craswell et al. SIGIR 2005): path/kind class
    //    + corpus-scale-normalized call-graph authority (`1.0 + 0.36 * auth(deg)`) so widely
    //    referenced core APIs (`kzalloc`, `request_irq`, `find_vma`, `iget_locked`, `submit_bio`,
    //    `PyErr_Format`, `PyDict_SetItemString`) are never evicted by uncalled driver/leaf stubs.
    let rows: Vec<PreCentralityRow> = if let Some((kg, sketch, wants_tests)) = sdm_ctx
      && ranked.len() > 1
    {
      let sdm_window = ranked.len();
      let apply_coord = concept_count >= 2;
      let total_q = concept_count.max(1) as f32;
      let has_edges = kg.edge_count() > 0;
      let bigrams: Vec<(&str, &str)> = if query_tokens.len() >= 2 {
        let content_q: Vec<&str> = {
          let filtered: Vec<&str> = query_tokens
            .iter()
            .map(String::as_str)
            .filter(|t| !vorpal_ann::is_glue_stopword(t))
            .collect();
          if filtered.len() >= 2 {
            filtered
          } else {
            query_tokens.iter().map(String::as_str).collect()
          }
        };
        content_q
          .windows(2)
          .filter(|w| w[0] != w[1])
          .map(|w| (w[0], w[1]))
          .collect()
      } else {
        Vec::new()
      };
      let inv_n = if bigrams.is_empty() {
        0.0
      } else {
        1.0f32 / bigrams.len() as f32
      };
      // Precompute `(raw, stem)` specs for content query terms plus weighted expansion terms
      // (`w >= CONCEPT_WEIGHT_FLOOR` receives full `1.0` credit; subordinate bridges `< 0.50`
      // receive proportional credit equal to their own expansion weight `w`) for closed-form
      // Dice/F1 name-identity and doc-sentence concept coverage.
      let q_specs: Vec<(&str, Option<String>)> = raw_content_tokens
        .iter()
        .map(|&qt| (qt, light_stem_opt(qt)))
        .collect();
      let abbrev_toks: Vec<&str> = extra_terms
        .iter()
        .filter(|(_, w)| *w >= 0.50)
        .map(|(t, _)| t.as_str())
        .collect();
      let mut out = Vec::with_capacity(sdm_window);
      for &(id, mut score, matched_c) in &ranked[..sdm_window] {
        if apply_coord {
          let cov = (matched_c as f32 / total_q).min(1.0);
          score *= 0.76 + 0.48 * cov;
        }
        let id_u64 = id as u64;
        let Some(view) = kg.node(NodeId::new(id_u64)) else {
          out.push((id, score, 0, 0.0, 0.0));
          continue;
        };
        let embed_root = self.embed_root.as_str();
        let name_toks = tokenize(crate::node_display_name(view.kind, view.name, embed_root));
        let is_masked = mask_doc.is_some_and(|(mid, _)| mid == id);
        let doc_toks = if is_masked {
          Vec::new()
        } else {
          sketch
            .map(|s| s.doc_sentence(id_u64))
            .filter(|d| !d.is_empty())
            .map(tokenize)
            .unwrap_or_default()
        };
        // Closed-form Dice / F1 overlap `2·m / (|Q| + |Name|)` between query concepts and
        // symbol-name tokens (compensating for BM25F `k1 = 1.2` saturation where repeated
        // prose mentions otherwise tie exact symbol-name identity).
        if !name_toks.is_empty() && !q_specs.is_empty() {
          let mut matched_mass = 0.0f32;
          for nt in &name_toks {
            let nt_stem = light_stem_opt(nt);
            let mut best = 0.0f32;
            for (qt, qst) in &q_specs {
              let credit = if nt == qt || (nt_stem.is_some() && nt_stem == *qst) {
                1.0f32
              } else if is_code_prefix_abbrev(nt, qt) || is_code_prefix_abbrev(qt, nt) {
                0.75f32
              } else {
                0.0f32
              };
              if credit > best {
                best = credit;
              }
            }
            if best == 0.0 && abbrev_toks.iter().any(|&ab| nt == ab) {
              best = 1.0f32;
            }
            matched_mass += best;
          }
          if matched_mass > 0.0 {
            let dice = (2.0 * matched_mass / (total_q + name_toks.len() as f32)).min(1.0);
            score *= 1.0 + 0.25 * dice;
          }
        }
        // Symmetric closed-form query-concept coverage inside the symbol's own `doc_sentence`
        // (`1.0 + 0.25 * doc_cov`): distinguishes definitions whose own documentation states the
        // query concept from undocumented helpers matching via diluted Field-2 callees/anchors.
        if !doc_toks.is_empty() && !q_specs.is_empty() {
          let doc_stems: Vec<(&str, Option<String>)> = doc_toks
            .iter()
            .map(|dt| (dt.as_str(), light_stem_opt(dt)))
            .collect();
          let mut doc_matched = 0.0f32;
          for (qt, qst) in &q_specs {
            let mut best = 0.0f32;
            for (dt, dst) in &doc_stems {
              let credit = if dt == qt || (qst.is_some() && dst == qst) {
                1.0f32
              } else if is_code_prefix_abbrev(dt, qt) || is_code_prefix_abbrev(qt, dt) {
                0.75f32
              } else {
                0.0f32
              };
              if credit > best {
                best = credit;
                if best >= 1.0 {
                  break;
                }
              }
            }
            doc_matched += best;
          }
          if doc_matched > 0.0 {
            let doc_cov = (doc_matched / total_q).min(1.0);
            score *= 1.0 + 0.25 * doc_cov;
          }
        }
        if !bigrams.is_empty() {
          let mut hits = 0.0f32;
          for &(a, b) in &bigrams {
            let in_name = bigram_proximity(&name_toks, a, b) * 1.25;
            let in_doc = bigram_proximity(&doc_toks, a, b);
            hits += in_name.max(in_doc);
          }
          if hits > 0.0 {
            score *= 1.0 + 0.18 * (hits * inv_n);
          }
        }
        let pf = crate::path_demotion_factor(wants_tests, crate::rel_path(view.path, embed_root));
        let base_kf = crate::kind_demotion_factor_view(&view);
        let kf = if crate::is_shadowed_header_stub(kg, &view, embed_root) {
          base_kf * 0.78
        } else {
          base_kf
        };
        let pfkf = pf * kf;
        score *= pfkf;
        let (deg, centrality) = if has_edges {
          crate::effective_centrality(kg, id_u64, &view, embed_root)
        } else {
          (0, 0.0f32)
        };
        out.push((id, score, deg, centrality, pfkf));
      }
      out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      out
    } else {
      ranked
        .into_iter()
        .map(|(id, score, _)| (id, score, 0usize, 0.0f32, 1.0f32))
        .collect()
    };

    Some(rows)
  }
}

/// Craswell et al. (SIGIR 2005) proportional static quality prior with corpus-learned
/// strength `centrality_lambda ∈ [0.0, 1.25]` (`ann.bm25.calib`): scales each candidate's
/// post-SDM BM25F relevance score by `1.0 + λ · centrality` (or `1.0 - 0.10 · λ` when
/// `deg == 0`). Strictly proportional to lexical evidence (weak tail hubs can never
/// leapfrog crisp lexical leaders) and 100% `pool`- and `k`-invariant.
pub(crate) fn apply_bm25_dispersion_centrality(
  rows: &mut [PreCentralityRow],
  _pool: usize,
  centrality_lambda: f32,
) {
  if rows.len() <= 1 || centrality_lambda <= 0.0 || !centrality_lambda.is_finite() {
    return;
  }
  let lam = centrality_lambda.clamp(0.0, 1.25);
  for row in rows.iter_mut() {
    let af = if row.2 == 0 {
      (1.0 - 0.10 * lam).max(0.5)
    } else {
      1.0 + lam * row.3
    };
    row.1 *= af;
  }
  rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

/// Whether `name_tok` is a clean code prefix-abbreviation of `query_tok` (pure structural
/// string relation, zero domain dictionary — e.g. `eval` ← `evaluation`, `retro` ← `retrofit`,
/// `attr` ← `attribute`, `alloc` ← `allocate`, `dict` ← `dictionary`, `str` ← `string`,
/// `err` ← `error`, `mem` ← `memory`, `buf` ← `buffer`, `dev` ← `device`, `req` ← `request`).
#[inline]
pub(crate) fn is_code_prefix_abbrev(name_tok: &str, query_tok: &str) -> bool {
  if name_tok.len() < 3 || query_tok.len() < name_tok.len() + 2 || !query_tok.starts_with(name_tok)
  {
    return false;
  }
  if name_tok.len() >= 4 {
    return true;
  }
  // Exclude common 3-letter English prefixes/morphemes that collide across unrelated words.
  !matches!(
    name_tok,
    "int" | "for" | "pro" | "con" | "pre" | "per" | "com" | "dis" | "out" | "off" | "one"
      | "two" | "all" | "any" | "can" | "get" | "set" | "run" | "add" | "use" | "new" | "old"
      | "end" | "top" | "low" | "min" | "max" | "not" | "and" | "the" | "has" | "had" | "was"
      | "are" | "its" | "our" | "you" | "but" | "via" | "non" | "mis" | "tri" | "uni" | "par"
  )
}

/// Ordered/window bigram match score in `[0.0, 1.0]` for `(a, b)` inside `tokens`:
/// exact adjacent ordered pair → `1.0`; within 3-token window (ordered or unordered) → `0.6`.
fn bigram_proximity(tokens: &[String], a: &str, b: &str) -> f32 {
  if tokens.len() < 2 {
    return 0.0;
  }
  let mut best = 0.0f32;
  for i in 0..tokens.len() {
    if tokens[i] == a {
      let end = (i + 4).min(tokens.len());
      for (offset, tok) in tokens[i + 1..end].iter().enumerate() {
        if tok == b {
          if offset == 0 {
            return 1.0;
          }
          best = best.max(0.6);
        }
      }
    } else if tokens[i] == b {
      let end = (i + 3).min(tokens.len());
      if tokens[i + 1..end].iter().any(|tok| tok == a) {
        best = best.max(0.6);
      }
    }
  }
  best
}

/// Logarithmic ultra-rare single-term document-frequency cap (`floor(ln(N_eff))`), active
/// only when the cap itself lies strictly below Lavrenko & Croft's 5% Zipf stop-zone
/// (`cap * 20 <= N_eff`, matching the exact stop-zone predicate in `bm25_ranked`). On tiny
/// corpora (`N_eff < 80`), `floor(ln(N_eff))` spans 5%–20% of all documents and is not an
/// ultra-rare tail, so this returns `0` (disabling the `df`-cap shortcut while keeping the
/// `idf >= rare_idf_floor` rule intact). Shared verbatim by `bm25_ranked` and
/// `bm25_exhaustive_masked`.
#[inline]
fn rare_df_cap_for_corpus(eff_doc_count: u64) -> u64 {
  let cap = ((eff_doc_count.max(1) as f64).ln().floor() as u64).max(1);
  if cap.saturating_mul(20) <= eff_doc_count {
    cap
  } else {
    0
  }
}

/// Exhaustive BM25F parity path when `postings.bin` is missing or stale: computes the
/// IDENTICAL 4-field Robertson BM25F ranking and `rare_df_cap` admissibility in parallel
/// chunks over `kg` + `sketch`.
pub fn bm25_exhaustive(
  kg: &Kg,
  query_tokens: &[String],
  pool: usize,
  admit: impl Fn(u32) -> bool + Sync,
  sketch: Option<&SketchSidecar>,
) -> Vec<u64> {
  bm25_exhaustive_masked(kg, query_tokens, pool, admit, sketch, None)
}

/// [`bm25_exhaustive`] with optional holdout doc masking matching [`Postings::bm25_ranked_masked`].
pub fn bm25_exhaustive_masked(
  kg: &Kg,
  query_tokens: &[String],
  pool: usize,
  admit: impl Fn(u32) -> bool + Sync,
  sketch: Option<&SketchSidecar>,
  mask_doc: Option<(u32, &[String])>,
) -> Vec<u64> {
  use rayon::prelude::*;
  if query_tokens.is_empty() || pool == 0 {
    return Vec::new();
  }
  let mut sorted: Vec<&String> = query_tokens.iter().collect();
  sorted.sort_unstable();
  sorted.dedup();
  let node_count = kg.node_count();
  let embed_root = crate::embedding_root(kg);
  const CHUNK: usize = 4096;
  let chunk_count = node_count.div_ceil(CHUNK).max(1);
  type ExhaustiveStats = (Vec<u64>, u64, u64, [u64; 4], [u64; 4]);
  let partials: Vec<ExhaustiveStats> = (0..chunk_count)
    .into_par_iter()
    .map(|chunk| {
      let mut df = vec![0u64; sorted.len()];
      let mut docs = 0u64;
      let mut rich_docs = 0u64;
      let mut f_docs = [0u64; 4];
      let mut f_sums = [0u64; 4];
      for id in (chunk * CHUNK)..((chunk + 1) * CHUNK).min(node_count) {
        let Some(fields) = node_field_tokens(kg, id as u64, sketch, &embed_root) else {
          continue;
        };
        let lens = [
          fields[0].len().min(u8::MAX as usize) as u8,
          fields[1].len().min(u8::MAX as usize) as u8,
          fields[2].len().min(u8::MAX as usize) as u8,
          fields[3].len().min(u8::MAX as usize) as u8,
        ];
        if lens == [0, 0, 0, 0] {
          continue;
        }
        docs += 1;
        rich_docs += u64::from(lens[1] > 0 || lens[2] > 0 || lens[3] > 0);
        for f in 0..4 {
          if lens[f] > 0 {
            f_docs[f] += 1;
            f_sums[f] += lens[f] as u64;
          }
        }
        for (slot, token) in sorted.iter().enumerate() {
          if fields.iter().any(|list| list.iter().any(|t| t == *token)) {
            df[slot] += 1;
          }
        }
      }
      (df, docs, rich_docs, f_docs, f_sums)
    })
    .collect();

  let mut df = vec![0u64; sorted.len()];
  let mut doc_count = 0u64;
  let mut rich_docs = 0u64;
  let mut f_docs = [0u64; 4];
  let mut f_sums = [0u64; 4];
  for (chunk_df, docs, rdocs, fd, fs) in &partials {
    for (total, part) in df.iter_mut().zip(chunk_df) {
      *total += part;
    }
    doc_count += docs;
    rich_docs += rdocs;
    for f in 0..4 {
      f_docs[f] += fd[f];
      f_sums[f] += fs[f];
    }
  }
  if doc_count == 0 {
    return Vec::new();
  }
  let avgdl = [
    if f_docs[0] > 0 { (f_sums[0] as f64 / f_docs[0] as f64) as f32 } else { 0.0 },
    if f_docs[1] > 0 { (f_sums[1] as f64 / f_docs[1] as f64) as f32 } else { 0.0 },
    if f_docs[2] > 0 { (f_sums[2] as f64 / f_docs[2] as f64) as f32 } else { 0.0 },
    if f_docs[3] > 0 { (f_sums[3] as f64 / f_docs[3] as f64) as f32 } else { 0.0 },
  ];
  let idf: Vec<f32> = df.iter().map(|&d| bm25_idf(doc_count, d)).collect();
  let total_lit_idf: f32 = idf.iter().copied().sum();
  let rare_idf_floor = (total_lit_idf * 0.50).max(7.5);
  let eff_doc_count = if rich_docs == 0 { doc_count.max(1) } else { rich_docs };
  let rare_df_cap = rare_df_cap_for_corpus(eff_doc_count);

  let mut ranked: Vec<(u32, f32)> = (0..node_count as u64)
    .into_par_iter()
    .filter_map(|id| {
      if !admit(id as u32) {
        return None;
      }
      let fields = node_field_tokens(kg, id, sketch, &embed_root)?;
      let mut dl = [
        fields[0].len().min(u8::MAX as usize) as u8,
        fields[1].len().min(u8::MAX as usize) as u8,
        fields[2].len().min(u8::MAX as usize) as u8,
        fields[3].len().min(u8::MAX as usize) as u8,
      ];
      if dl == [0, 0, 0, 0] {
        return None;
      }
      if let Some((mid, toks)) = mask_doc
        && id as u32 == mid
      {
        dl[2] = dl[2].saturating_sub(toks.len().min(u8::MAX as usize) as u8);
      }
      let mut score = 0.0f32;
      let mut matched = 0usize;
      let mut matched_rare = false;
      for (slot, token) in sorted.iter().enumerate() {
        let mut tf = [
          fields[0].iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8,
          fields[1].iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8,
          fields[2].iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8,
          fields[3].iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8,
        ];
        if let Some((mid, toks)) = mask_doc
          && id as u32 == mid
        {
          let sub = toks.iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8;
          tf[2] = tf[2].saturating_sub(sub);
        }
        if tf == [0, 0, 0, 0] {
          continue;
        }
        let pseudo_tf = bm25f_pseudo_tf(tf, dl, avgdl);
        if pseudo_tf > 0.0 {
          matched += 1;
          if idf[slot] >= rare_idf_floor || df[slot] <= rare_df_cap {
            matched_rare = true;
          }
          score += idf[slot] * bm25_term(pseudo_tf);
        }
      }
      (matched >= sorted.len().min(2) || matched_rare).then_some((id as u32, score))
    })
    .collect();
  ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
  ranked.truncate(pool);
  ranked.into_iter().map(|(id, _)| id as u64).collect()
}

/// Whether the persisted posting index matches `current_stamp` and current format (O(1) 16-byte read).
pub fn postings_are_fresh(dir: &Path, current_stamp: u64) -> bool {
  let Ok(mut file) = fs::File::open(dir.join("postings.bin")) else {
    return false;
  };
  let mut header = [0u8; 16];
  if file.read_exact(&mut header).is_err() {
    return false;
  }
  &header[0..4] == MAGIC
    && u32::from_le_bytes(header[4..8].try_into().unwrap()) == VERSION
    && u64::from_le_bytes(header[8..16].try_into().unwrap()) == current_stamp
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Hand-encode a tiny v4 index: nodes 1 and 3 have 2-token names; "load" → node 1
  /// (name tf 1), node 3 (name tf 1); "kg" → node 3 (name tf 1); "docword" → node 1
  /// (sketch tf 1 ONLY, so `candidates` must ignore it while BM25F scores it).
  fn write_fixture(dir: &std::path::Path, stamp: u64) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let lengths = vec![[0u8, 0, 0, 0], [2, 0, 1, 0], [0, 0, 0, 0], [2, 0, 0, 0]];
    let mut lists: HashMap<String, Vec<(u32, [u8; 4])>> = HashMap::new();
    lists.insert("docword".into(), vec![(1, [0, 0, 1, 0])]);
    lists.insert("kg".into(), vec![(3, [1, 0, 0, 0])]);
    lists.insert("load".into(), vec![(1, [1, 0, 0, 0]), (3, [1, 0, 0, 0])]);
    let corpus = V5Corpus {
      node_count: 4,
      doc_count: 2,
      avgdl_f64: [2.0, 0.0, 1.0, 0.0],
      avgdl_f32: [2.0, 0.0, 1.0, 0.0],
      lengths: &lengths,
      groups: &[vec![1], vec![3]],
    };
    write_v5_postings(dir, stamp, &corpus, lists).unwrap();
  }

  #[test]
  fn intersection_matches_scan_semantics() {
    let dir = std::env::temp_dir().join(format!("vorpal-postings-{}", std::process::id()));
    write_fixture(&dir, 7);
    let postings = Postings::load(&dir).expect("loads");
    assert_eq!(postings.stamp(), 7);
    assert!(postings_are_fresh(&dir, 7));
    assert!(!postings_are_fresh(&dir, 8));
    assert_eq!(postings.candidates(&["load".into()]).unwrap(), vec![1, 3]);
    assert_eq!(
      postings.candidates(&["load".into(), "kg".into()]).unwrap(),
      vec![3],
      "intersection"
    );
    // Sketch-only token must NOT leak into Field-0 name candidates.
    assert_eq!(
      postings.candidates(&["docword".into()]).unwrap(),
      Vec::<u32>::new(),
      "Field-2-only token must not enter Field-0 candidates"
    );
    assert_eq!(
      postings.candidates(&["missing".into()]).unwrap(),
      Vec::<u32>::new()
    );
    assert!(postings.candidates(&[]).is_none());
    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn bm25_matches_the_hand_computed_golden() {
    let dir = std::env::temp_dir().join(format!("vorpal-postings-bm25-{}", std::process::id()));
    write_fixture(&dir, 7);
    let postings = Postings::load(&dir).expect("loads");
    let ranked = postings
      .bm25_ranked(&["load".into(), "kg".into()], 10, |_| true)
      .expect("tokens present");
    assert_eq!(ranked, vec![3], "only the 2-of-2 match survives the floor");
    // Cross-field match: node 1 matches "load" in Field 0 + "docword" in Field 2!
    let cross = postings
      .bm25_ranked(&["load".into(), "docword".into()], 10, |_| true)
      .expect("tokens present");
    assert_eq!(cross, vec![1], "cross-field name+sketch match clears ≥2 floor");
    // Masking node 1's doc token drops node 1 below the 2-token floor.
    let masked = postings
      .bm25_ranked_masked(
        &["load".into(), "docword".into()],
        10,
        |_| true,
        Some((1, &["docword".into()])),
      )
      .expect("tokens present");
    assert!(masked.is_empty(), "masked doc token must not leak: {masked:?}");
    assert!((bm25_idf(2, 2) as f64 - 0.182_321_556_8).abs() < 1e-6);
    assert!((bm25_idf(2, 1) as f64 - std::f64::consts::LN_2).abs() < 1e-6);
    // Name weight 2.0 at dl==avgdl → pseudo_tf = 2.0 → 2.0*2.2/(2.0+1.2) = 1.375.
    assert!(
      (bm25_term(bm25f_pseudo_tf([1, 0, 0, 0], [2, 0, 0, 0], [2.0, 0.0, 0.0, 0.0])) - 1.375).abs()
        < 1e-6
    );
    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn bmw_multi_block_matches_brute_force_reference_bit_identically() {
    // 1,200 documents spanning 10 BMW 128-doc skip blocks with skewed TF/dl, rare + common
    // terms, soft expansion weights (<0.5 and >=0.5), and selective admit filters.
    let dir = std::env::temp_dir().join(format!("vorpal-bmw-exact-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let n = 1_200usize;
    let mut state = 0x5EED_B311_CAFEu64;
    let mut next_u32 = || -> u32 {
      state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      (state >> 32) as u32
    };
    let vocab = ["alpha", "beta", "gamma", "delta", "eps", "zeta"];
    let mut lists: HashMap<String, Vec<(u32, [u8; 4])>> = HashMap::new();
    let mut lengths = vec![[0u8; 4]; n];
    let mut field_sums = [0u64; 4];
    let mut field_docs = [0u64; 4];
    for (id, len_slot) in lengths.iter_mut().enumerate().take(n) {
      let dl = [
        (next_u32() % 6 + 1) as u8,
        (next_u32() % 20 + 1) as u8,
        (next_u32() % 24) as u8,
        (next_u32() % 40) as u8,
      ];
      *len_slot = dl;
      for f in 0..4 {
        if dl[f] > 0 {
          field_docs[f] += 1;
          field_sums[f] += dl[f] as u64;
        }
      }
      // Varying posting densities across blocks so BMW skips aggressively.
      for (ti, &tok) in vocab.iter().enumerate() {
        let mod_v = match ti {
          0 => 2,  // very common (~600 docs = 5 blocks)
          1 => 3,  // common (~400 docs = 4 blocks)
          2 => 5,  // medium
          3 => 11, // rarer
          4 => 17, // soft expansion candidate
          _ => 23, // rare concept contraction
        };
        if (next_u32() as usize) % mod_v == 0 {
          // Exercise both inline (0..=2) and escaped (>=3) TF encoding across all 4 fields!
          let tf = [
            if next_u32() % 4 == 0 { (next_u32() % 5) as u8 } else { 0 },
            if next_u32() % 2 == 0 { (next_u32() % 6) as u8 } else { 0 },
            if dl[2] > 0 && next_u32() % 2 == 0 { (next_u32() % 4 + 1) as u8 } else { 0 },
            if dl[3] > 0 && next_u32() % 3 == 0 { (next_u32() % 4 + 1) as u8 } else { 0 },
          ];
          if tf != [0, 0, 0, 0] {
            lists.entry(tok.into()).or_default().push((id as u32, tf));
          }
        }
      }
    }
    let avgdl_f64 = [
      field_sums[0] as f64 / field_docs[0] as f64,
      field_sums[1] as f64 / field_docs[1] as f64,
      field_sums[2] as f64 / field_docs[2] as f64,
      field_sums[3] as f64 / field_docs[3] as f64,
    ];
    let avgdl_f32 = [
      avgdl_f64[0] as f32,
      avgdl_f64[1] as f32,
      avgdl_f64[2] as f32,
      avgdl_f64[3] as f32,
    ];
    // Exercise non-trivial BP reordering (1 group per doc so BP actively permutes ids!) +
    // VBMW + SIMD-BP128 end-to-end against brute-force exhaustive reference!
    let groups: Vec<Vec<u32>> = (0..n as u32).map(|id| vec![id]).collect();
    let corpus = V5Corpus {
      node_count: n,
      doc_count: n as u64,
      avgdl_f64,
      avgdl_f32,
      lengths: &lengths,
      groups: &groups,
    };
    write_v5_postings(&dir, 42, &corpus, lists.clone()).unwrap();
    let postings = Postings::load(&dir).expect("v5 BP+SIMD-BP128+VBMW loads");

    // Exhaustive brute-force reference scorer in exact canonical sorted-token order.
    let reference = |q: &[String], extra: &[(String, f32)], pool: usize, admit: &dyn Fn(u32) -> bool| -> Vec<u64> {
      let mut sorted: Vec<&String> = q.iter().collect();
      sorted.sort_unstable();
      sorted.dedup();
      let required = sorted.len().min(2);
      let mut terms: Vec<(&str, f32)> = sorted.iter().map(|t| (t.as_str(), 1.0)).collect();
      for (tok, w) in extra {
        if *w > 0.0 && !sorted.iter().any(|qt| qt.as_str() == tok.as_str()) {
          terms.push((tok.as_str(), *w));
        }
      }
      terms.sort_by(|a, b| a.0.cmp(b.0));
      let mut scores: HashMap<u32, (f32, usize)> = HashMap::new();
      for (tok, w) in terms {
        let Some(list) = lists.get(tok) else { continue };
        let idf = bm25_idf(n as u64, list.len() as u64) * w;
        for &(id, tf) in list {
          if !admit(id) {
            continue;
          }
          let ptf = bm25f_pseudo_tf(tf, lengths[id as usize], avgdl_f32);
          if ptf <= 0.0 {
            continue;
          }
          let e = scores.entry(id).or_insert((0.0, 0));
          e.0 += idf * bm25_term(ptf);
          if w >= 0.5 {
            e.1 += 1;
          }
        }
      }
      let mut ranked: Vec<(u32, f32)> = scores
        .into_iter()
        .filter(|&(_, (_, m))| m >= required)
        .map(|(id, (s, _))| (id, s))
        .collect();
      ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      ranked.truncate(pool);
      ranked.into_iter().map(|(id, _)| id as u64).collect()
    };

    type QueryCase = (Vec<String>, Vec<(String, f32)>, usize);
    let queries: Vec<QueryCase> = vec![
      (vec!["alpha".into()], vec![], 15),
      (vec!["alpha".into(), "beta".into()], vec![], 10),
      (vec!["alpha".into(), "beta".into(), "gamma".into()], vec![], 25),
      (vec!["alpha".into(), "beta".into()], vec![("eps".into(), 0.25)], 20),
      (vec!["alpha".into(), "delta".into()], vec![("zeta".into(), 0.75), ("eps".into(), 0.2)], 12),
    ];
    for (q, extra, pool) in queries {
      let got_all = postings
        .bm25_ranked_weighted(&q, &extra, pool, |_| true, None, None)
        .unwrap();
      let want_all = reference(&q, &extra, pool, &|_| true);
      assert_eq!(got_all, want_all, "BMW must match exhaustive reference bit-for-bit on {q:?} + {extra:?}");

      let got_even = postings
        .bm25_ranked_weighted(&q, &extra, pool, |id| id % 3 != 0, None, None)
        .unwrap();
      let want_even = reference(&q, &extra, pool, &|id| id % 3 != 0);
      assert_eq!(got_even, want_even, "filtered BMW must match reference bit-for-bit on {q:?}");

      // Also verify multi-block `candidates` AND intersection parity.
      let got_cands = postings.candidates(&q).unwrap();
      let mut want_cands: Vec<u32> = (0..n as u32)
        .filter(|&id| {
          q.iter().all(|tok| {
            lists
              .get(tok)
              .is_some_and(|l| l.binary_search_by_key(&id, |&(d, _)| d).is_ok_and(|p| l[p].1[0] > 0))
          })
        })
        .collect();
      want_cands.sort_unstable();
      assert_eq!(got_cands, want_cands, "skip-block candidates parity on {q:?}");
    }

    // Verify `bm25_ranked_with_bridge` matches brute-force `(matched >= required && matched_literals >= 1)`
    // bit-identically and NEVER admits zero-literal documents when literal terms exist!
    let bridge_q = vec!["alpha".to_string(), "delta".to_string()];
    let bridge_terms = vec![("eps".to_string(), 0.22f32), ("zeta".to_string(), 0.20f32)];
    let got_bridge = postings
      .bm25_ranked_with_bridge(&bridge_q, &[], &bridge_terms, 20, |_| true, None, None)
      .unwrap();
    let mut b_terms: Vec<(&str, f32, bool, bool)> = vec![
      ("alpha", 1.0, true, true),
      ("delta", 1.0, true, true),
      ("eps", 0.22, true, false),
      ("zeta", 0.20, true, false),
    ];
    b_terms.sort_by(|a, b| a.0.cmp(b.0));
    let mut b_scores: HashMap<u32, (f32, usize, usize)> = HashMap::new();
    for (tok, w, is_concept, is_lit) in b_terms {
      let Some(list) = lists.get(tok) else { continue };
      let idf = bm25_idf(n as u64, list.len() as u64) * w;
      for &(id, tf) in list {
        let ptf = bm25f_pseudo_tf(tf, lengths[id as usize], avgdl_f32);
        if ptf <= 0.0 {
          continue;
        }
        let e = b_scores.entry(id).or_insert((0.0, 0, 0));
        e.0 += idf * bm25_term(ptf);
        if is_concept {
          e.1 += 1;
        }
        if is_lit {
          e.2 += 1;
        }
      }
    }
    let mut b_ranked: Vec<(u32, f32)> = b_scores
      .into_iter()
      .filter(|&(_, (_, m, l))| m >= 2 && l >= 1)
      .map(|(id, (s, _, _))| (id, s))
      .collect();
    b_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    b_ranked.truncate(20);
    let want_bridge: Vec<u64> = b_ranked.into_iter().map(|(id, _)| id as u64).collect();
    assert_eq!(got_bridge, want_bridge, "BMW with bridge terms must match exact reference bit-for-bit");

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn ranked_and_exhaustive_agree_at_any_thread_count() {
    let base = std::env::temp_dir().join(format!("vorpal-bm25-parity-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::write(
      src.join("a.rs"),
      "/// Allocate a network packet ring.\n\
       pub fn socket_send() -> u32 { alloc() }\n\
       pub fn socket_recv_buffer() -> u32 { 2 }\n\
       pub fn buffer_pool_alloc() -> u32 { 3 }\n\
       pub fn alloc() -> u32 { 4 }\n",
    )
    .unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = SketchSidecar::build(&kg, &dir, stamp).unwrap();
    build_postings(&kg, &dir, stamp, Some(&sketch)).unwrap();
    let postings = Postings::load(&dir).expect("fresh postings");
    let cases: [&[&str]; 5] = [
      &["socket"],
      &["socket", "buffer"],
      &["socket", "pool"],
      &["network", "packet"],
      &["alloc", "pool", "zzz"],
    ];
    for tokens in cases {
      let tokens: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
      let ranked = postings.bm25_ranked(&tokens, 16, |_| true).unwrap();
      let wide = bm25_exhaustive(&kg, &tokens, 16, |_| true, Some(&sketch));
      assert_eq!(ranked, wide, "tier parity for {tokens:?}");
      let narrow = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| bm25_exhaustive(&kg, &tokens, 16, |_| true, Some(&sketch)));
      assert_eq!(wide, narrow, "thread-count invariance for {tokens:?}");
    }
    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn ranked_and_exhaustive_agree_when_rare_df_cap_active() {
    let base = std::env::temp_dir().join(format!("vorpal-bm25-rare-parity-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    // 100 documented functions (`N_eff >= 100 >= 80`) so `rare_df_cap = floor(ln(N_eff)) >= 4`
    // is active (`cap * 20 <= N_eff`), exercising single-term rare-literal parity between
    // `bm25_ranked` and `bm25_exhaustive`. Keep `rare.rs` separate from `workers.rs` so
    // `crystal` appears only on `crystal_alloc_ring` (`df_crystal == 1`).
    fs::write(
      src.join("rare.rs"),
      "/// Unique crystal allocator helper.\n\
       pub fn crystal_alloc_ring() -> u32 { 1 }\n",
    )
    .unwrap();
    let mut workers = String::new();
    for i in 0..100usize {
      workers.push_str(&format!(
        "/// Generic worker batch processor {i}.\n\
         pub fn worker_batch_{i}() -> u32 {{ {i} }}\n"
      ));
    }
    fs::write(src.join("workers.rs"), workers).unwrap();
    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = SketchSidecar::build(&kg, &dir, stamp).unwrap();
    build_postings(&kg, &dir, stamp, Some(&sketch)).unwrap();
    let postings = Postings::load(&dir).expect("fresh postings");
    // `"crystal"` has `df = 1 <= rare_df_cap` while `"worker"` has `df = 100 > rare_df_cap`,
    // and no document contains both — so ONLY `rare_df_cap` admits `crystal_alloc_ring`.
    let tokens = vec!["crystal".to_string(), "worker".to_string()];
    let ranked = postings.bm25_ranked(&tokens, 16, |_| true).unwrap();
    let exhaustive = bm25_exhaustive(&kg, &tokens, 16, |_| true, Some(&sketch));
    assert_eq!(
      ranked, exhaustive,
      "ranked ({}) and exhaustive ({}) must agree under rare_df_cap (eff={}, df_crystal={}, df_worker={})",
      ranked.len(),
      exhaustive.len(),
      postings.eff_doc_count,
      postings.doc_freq("crystal"),
      postings.doc_freq("worker"),
    );
    assert_eq!(
      ranked.len(),
      1,
      "rare_df_cap must admit the single rare literal match (eff={}, df_crystal={}, df_worker={})",
      postings.eff_doc_count,
      postings.doc_freq("crystal"),
      postings.doc_freq("worker"),
    );
    let _ = fs::remove_dir_all(&base);
  }

  /// Independent serial reference builder mirroring the original `build_postings` +
  /// `compute_bp_order` + `write_v5_postings` byte-for-byte.
  fn serial_oracle_build_postings(
    kg: &Kg,
    dir: &Path,
    base_stamp: u64,
    sketch: Option<&SketchSidecar>,
  ) -> Vec<u8> {
    let node_count = kg.node_count();
    let mut lists: HashMap<String, Vec<(u32, [u8; 4])>> = HashMap::new();
    let mut lengths = vec![[0u8; 4]; node_count];
    let mut doc_count = 0u64;
    let mut field_docs = [0u64; 4];
    let mut field_len_sums = [0u64; 4];
    let mut file_map: HashMap<&str, usize> = HashMap::new();
    let mut file_groups: Vec<Vec<u32>> = Vec::new();
    let mut per_doc: HashMap<String, [u8; 4]> = HashMap::new();
    let mut per_doc_stem: HashMap<String, [u8; 4]> = HashMap::new();
    let mut stem_raw: HashMap<String, Option<String>> = HashMap::new();
    let embed_root = crate::embedding_root(kg);
    let hub_cutoff = crate::sketch::callee_hub_cutoff(node_count);

    for id in 0..node_count as u64 {
      let node = NodeId::new(id);
      let Some(view) = kg.node(node) else { continue };
      let f0 = tokenize(crate::node_display_name(view.kind, view.name, embed_root.as_str()));
      let expand_anchor = |weighted: Vec<(String, u8)>| -> Vec<String> {
        let mut out = Vec::new();
        for (tok, tf) in weighted {
          for _ in 0..tf {
            out.push(tok.clone());
          }
        }
        out
      };
      let (f1, f2, f3) = if matches!(view.kind, SymbolKind::File | SymbolKind::Import) {
        (Vec::new(), Vec::new(), Vec::new())
      } else if view.kind == SymbolKind::Macro {
        let sk = sketch.map(|s| s.sketch(id)).unwrap_or("");
        let f3 = expand_anchor(consensus_caller_tokens_weighted(
          kg,
          id,
          &view,
          &f0,
          hub_cutoff,
          embed_root.as_str(),
        ));
        if sk.is_empty() && f3.is_empty() {
          (Vec::new(), Vec::new(), Vec::new())
        } else {
          let rel = crate::rel_path(view.path, embed_root.as_str());
          let mut f1 = tokenize(rel.rsplit(['/', '\\']).next().unwrap_or(rel));
          if let Some(dir) = crate::meaningful_parent_dir(rel) {
            f1.extend(tokenize(dir));
          }
          f1.extend(tokenize(view.signature));
          let f2 = if sk.is_empty() { Vec::new() } else { tokenize(sk) };
          (f1, f2, f3)
        }
      } else {
        let mut f1 = Vec::new();
        for c in enclosing_container_names(kg, node) {
          f1.extend(tokenize(&c));
        }
        let rel = crate::rel_path(view.path, embed_root.as_str());
        f1.extend(tokenize(rel.rsplit(['/', '\\']).next().unwrap_or(rel)));
        if let Some(dir) = crate::meaningful_parent_dir(rel) {
          f1.extend(tokenize(dir));
        }
        f1.extend(tokenize(view.signature));
        let mut f2 = Vec::new();
        if let Some(s) = sketch {
          let text = s.sketch(id);
          if !text.is_empty() {
            f2.extend(tokenize(text));
          }
        }
        let mut callers: Vec<(usize, u64, String)> = Vec::new();
        for caller in kg.incoming_of(node, EdgeType::CALLS) {
          if caller == node {
            continue;
          }
          let out_deg = kg.out_degree(caller);
          if out_deg > MAX_TEST_CALLER_OUT_DEGREE {
            continue;
          }
          let Some(cv) = kg.node(caller) else { continue };
          if matches!(cv.kind, SymbolKind::File | SymbolKind::Import) || cv.name.is_empty() {
            continue;
          }
          if is_test_path(crate::rel_path(cv.path, embed_root.as_str())) {
            callers.push((out_deg, caller.raw(), cv.name.to_string()));
          }
        }
        callers.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut emitted: Vec<String> = Vec::new();
        for (_, _, cname) in callers {
          if !emitted.contains(&cname) {
            emitted.push(cname);
            if emitted.len() >= MAX_TEST_CALLERS {
              break;
            }
          }
        }
        for cname in emitted {
          f2.extend(tokenize(&cname));
        }
        let f3 = expand_anchor(consensus_caller_tokens_weighted(
          kg,
          id,
          &view,
          &f0,
          hub_cutoff,
          embed_root.as_str(),
        ));
        (f1, f2, f3)
      };
      let lens = [
        f0.len().min(u8::MAX as usize) as u8,
        f1.len().min(u8::MAX as usize) as u8,
        f2.len().min(u8::MAX as usize) as u8,
        f3.len().min(u8::MAX as usize) as u8,
      ];
      if lens == [0, 0, 0, 0] {
        continue;
      }
      doc_count += 1;
      lengths[id as usize] = lens;
      let gi = match file_map.get(view.path) {
        Some(&g) => g,
        None => {
          let g = file_groups.len();
          file_map.insert(view.path, g);
          file_groups.push(Vec::new());
          g
        }
      };
      file_groups[gi].push(id as u32);
      for f in 0..4 {
        if lens[f] > 0 {
          field_docs[f] += 1;
          field_len_sums[f] += lens[f] as u64;
        }
      }
      per_doc.clear();
      for (f, toks) in [f0, f1, f2, f3].into_iter().enumerate() {
        for tok in toks {
          let e = per_doc.entry(tok).or_insert([0; 4]);
          e[f] = e[f].saturating_add(1);
        }
      }
      let emit_stems = lens[1] > 0 || lens[2] > 0 || lens[3] > 0;
      per_doc_stem.clear();
      for (tok, tfs) in per_doc.drain() {
        if emit_stems && let Some(st) = light_stem_opt(&tok) {
          match stem_raw.get_mut(&st) {
            Some(slot) => {
              if slot.as_deref().is_some_and(|first| first != tok) {
                *slot = None;
              }
            }
            None => {
              stem_raw.insert(st.clone(), Some(tok.clone()));
            }
          }
          let e = per_doc_stem.entry(st).or_insert([0; 4]);
          for f in 0..4 {
            e[f] = e[f].saturating_add(tfs[f]);
          }
        }
        lists.entry(tok).or_default().push((id as u32, tfs));
      }
      for (st, st_tfs) in per_doc_stem.drain() {
        lists.entry(stem_posting_key(&st)).or_default().push((id as u32, st_tfs));
      }
    }
    let eff_doc_count = effective_doc_count(node_count, doc_count, &lengths);
    for (st, single) in stem_raw {
      if single.is_some() {
        lists.remove(&stem_posting_key(&st));
      }
    }
    let avgdl_f64 = [
      if field_docs[0] > 0 { field_len_sums[0] as f64 / field_docs[0] as f64 } else { 0.0 },
      if field_docs[1] > 0 { field_len_sums[1] as f64 / field_docs[1] as f64 } else { 0.0 },
      if field_docs[2] > 0 { field_len_sums[2] as f64 / field_docs[2] as f64 } else { 0.0 },
      if field_docs[3] > 0 { field_len_sums[3] as f64 / field_docs[3] as f64 } else { 0.0 },
    ];
    let avgdl_f32 = [
      avgdl_f64[0] as f32,
      avgdl_f64[1] as f32,
      avgdl_f64[2] as f32,
      avgdl_f64[3] as f32,
    ];

    // Original BP order calculation directly over `lists`.
    let num_groups = file_groups.len();
    let (bp_to_orig, orig_to_bp) = if num_groups <= 64 || lists.is_empty() {
      let id: Vec<u32> = (0..node_count as u32).collect();
      (id.clone(), id)
    } else {
      let mut node_to_group = vec![u32::MAX; node_count];
      for (gi, nodes) in file_groups.iter().enumerate() {
        for &id in nodes {
          node_to_group[id as usize] = gi as u32;
        }
      }
      let mut sorted_tokens: Vec<&String> = lists.keys().collect();
      sorted_tokens.sort_unstable();
      let mut group_terms: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_groups];
      let mut term_id = 0u32;
      let max_gdf = num_groups / 2;
      let mut seen = Vec::new();
      for tok in sorted_tokens {
        let p = &lists[tok];
        if p.len() < 4 {
          continue;
        }
        seen.clear();
        for &(id, _) in p {
          let g = node_to_group[id as usize];
          if g != u32::MAX {
            seen.push(g);
          }
        }
        seen.sort_unstable();
        seen.dedup();
        let gdf = seen.len();
        if gdf < 4 || gdf > max_gdf {
          continue;
        }
        let tid = term_id;
        term_id += 1;
        for &g in &seen {
          group_terms[g as usize].push((gdf as u32, tid));
        }
      }
      let terms_of: Vec<Vec<u32>> = group_terms
        .into_iter()
        .map(|mut ts| {
          ts.sort_unstable();
          ts.truncate(32);
          let mut ids: Vec<u32> = ts.into_iter().map(|(_, t)| t).collect();
          ids.sort_unstable();
          ids
        })
        .collect();
      let mut order: Vec<usize> = (0..num_groups).collect();
      bp_bisect_iterative(&mut order, &terms_of, term_id as usize);
      let mut b2o = Vec::with_capacity(node_count);
      let mut o2b = vec![u32::MAX; node_count];
      for gi in order {
        for &orig in &file_groups[gi] {
          let bp = b2o.len() as u32;
          b2o.push(orig);
          o2b[orig as usize] = bp;
        }
      }
      for (orig, slot) in o2b.iter_mut().enumerate() {
        if *slot == u32::MAX {
          let bp = b2o.len() as u32;
          b2o.push(orig as u32);
          *slot = bp;
        }
      }
      (b2o, o2b)
    };
    let mut lengths_bp = vec![[0u8; 4]; node_count];
    for (bp, &orig) in bp_to_orig.iter().enumerate() {
      lengths_bp[bp] = lengths[orig as usize];
    }
    let mut bp_runs: Vec<(u32, u32)> = Vec::new();
    for &orig in &bp_to_orig {
      if let Some(last) = bp_runs.last_mut()
        && last.0.wrapping_add(last.1) == orig
      {
        last.1 += 1;
      } else {
        bp_runs.push((orig, 1));
      }
    }
    type TokenPostings = (String, Vec<(u32, [u8; 4])>);
    let mut tokens: Vec<TokenPostings> =
      lists.into_iter().filter(|(_, p)| !p.is_empty()).collect();
    tokens.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut token_meta_bytes = Vec::new();
    let mut token_strings = Vec::new();
    let mut first_byte_counts = [0u32; 256];
    let mut written_tokens = 0u64;
    let mut blocks = Vec::new();
    let mut payload = Vec::new();
    for (token, mut postings) in tokens {
      for (id, _) in &mut postings {
        *id = orig_to_bp[*id as usize];
      }
      postings.sort_unstable_by_key(|&(bp, _)| bp);
      let df = postings.len() as u32;
      let mut local_blocks = Vec::new();
      let mut local_payload = Vec::new();
      let mut score_buf = Vec::new();
      for chunk in postings.chunks(BLOCK_DOCS) {
        score_buf.clear();
        for &(bp_id, tf) in chunk {
          score_buf.push(bm25_term(bm25f_pseudo_tf_with_anchor(
            tf,
            lengths_bp[bp_id as usize],
            avgdl_f32,
            FIELD_WEIGHTS_MAX[3],
          )));
        }
        emit_vbmw_blocks(chunk, &score_buf, &mut local_blocks, &mut local_payload);
      }
      let max_tf_score = local_blocks
        .iter()
        .fold(0.0f32, |m, b| m.max(b.max_block_tf));
      let block_start = blocks.len() as u32;
      let block_count = local_blocks.len() as u32;
      let base_off = payload.len() as u64;
      for mut b in local_blocks {
        b.payload_offset += base_off;
        blocks.push(b);
      }
      payload.extend_from_slice(&local_payload);
      let bytes = token.as_bytes();
      if let Some(&b0) = bytes.first() {
        first_byte_counts[b0 as usize] += 1;
      }
      let str_off = token_strings.len() as u64;
      token_strings.extend_from_slice(bytes);
      token_meta_bytes.extend_from_slice(&str_off.to_le_bytes());
      token_meta_bytes.extend_from_slice(&df.to_le_bytes());
      token_meta_bytes.extend_from_slice(&max_tf_score.to_le_bytes());
      token_meta_bytes.extend_from_slice(&block_start.to_le_bytes());
      token_meta_bytes.extend_from_slice(&block_count.to_le_bytes());
      written_tokens += 1;
    }
    token_meta_bytes.extend_from_slice(&(token_strings.len() as u64).to_le_bytes());

    let mut first_byte_buckets = [0u32; 257];
    let mut acc = 0u32;
    for b in 0..256 {
      first_byte_buckets[b] = acc;
      acc += first_byte_counts[b];
    }
    first_byte_buckets[256] = acc;

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&base_stamp.to_le_bytes());
    out.extend_from_slice(&(node_count as u64).to_le_bytes());
    out.extend_from_slice(&doc_count.to_le_bytes());
    out.extend_from_slice(&eff_doc_count.to_le_bytes());
    for a in &avgdl_f64 {
      out.extend_from_slice(&a.to_le_bytes());
    }
    out.extend_from_slice(&written_tokens.to_le_bytes());
    out.extend_from_slice(&(token_strings.len() as u64).to_le_bytes());
    out.extend_from_slice(&(bp_runs.len() as u64).to_le_bytes());
    out.extend_from_slice(&(blocks.len() as u64).to_le_bytes());
    let root_bytes = embed_root.as_bytes();
    out.extend_from_slice(&(root_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(root_bytes);
    while out.len() & 7 != 0 {
      out.push(0);
    }
    for lens in &lengths_bp {
      out.extend_from_slice(lens);
    }
    let mut bp_acc = 0u32;
    for &(_, l) in &bp_runs {
      out.extend_from_slice(&bp_acc.to_le_bytes());
      bp_acc += l;
    }
    for &(s, _) in &bp_runs {
      out.extend_from_slice(&s.to_le_bytes());
    }
    for &b in &first_byte_buckets {
      out.extend_from_slice(&b.to_le_bytes());
    }
    while out.len() & 7 != 0 {
      out.push(0);
    }
    out.extend_from_slice(&token_meta_bytes);
    out.extend_from_slice(&token_strings);
    while out.len() & 7 != 0 {
      out.push(0);
    }
    for b in &blocks {
      out.extend_from_slice(&b.max_doc_id.to_le_bytes());
      out.extend_from_slice(&b.max_block_tf.to_le_bytes());
      out.extend_from_slice(&b.payload_offset.to_le_bytes());
      out.extend_from_slice(&b.count_flags.to_le_bytes());
    }
    out.extend_from_slice(&payload);
    let _ = dir;
    out
  }

  #[test]
  fn sharded_build_is_byte_identical_across_threads_and_matches_serial_oracle_with_bp() {
    let base = std::env::temp_dir().join(format!("vorpal-postings-bp-parity-{}", std::process::id()));
    let src = base.join("src");
    let out = base.join("index");
    let out_single = base.join("single");
    let out_multi = base.join("multi");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&out_single).unwrap();
    fs::create_dir_all(&out_multi).unwrap();

    // 72 files (> 64 group threshold) spanning 3 distinct subsystems so BP bisection actively
    // reorders file groups and exercises multi-chunk + multi-shard k-way merging.
    let subsystems = [
      ("net", "socket_ring", "packet_frame"),
      ("mm", "page_table", "virtual_arena"),
      ("fs", "inode_cache", "journal_block"),
    ];
    for i in 0..70usize {
      let (sub, t1, t2) = subsystems[i % 3];
      fs::write(
        src.join(format!("{sub}_{i:02}.rs")),
        format!(
          "pub struct {sub}Box{i} {{ pub slot: u32 }}\n\
           impl {sub}Box{i} {{\n\
             /// Manage {t1} entries and flush {t2} queue.\n\
             pub fn handle_{t1}_{i}(&self, n: u32) -> u32 {{ n + self.slot }}\n\
           }}\n"
        ),
      )
      .unwrap();
    }
    // C file with documented + undocumented macros + test caller file.
    fs::write(
      src.join("macros.c"),
      "#define RAW_UNDOC_FLAG(x) ((x) + 1)\n\n\
       /* Allocate zeroed socket_ring descriptor. */\n\
       #define ALLOC_RING_DESC(x) ((x) * 4)\n\
       int ring_submit_packet(int x) { return x + 1; }\n",
    )
    .unwrap();
    fs::write(
      src.join("ring_test.c"),
      "int test_ring_submit_overflow(void) { return ring_submit_packet(7); }\n",
    )
    .unwrap();

    unsafe { std::env::set_var("VORPAL_NO_AUTOWARM", "1") };
    crate::build_index(&src, &out).unwrap();
    let gen_dir = vorpal_kg::resolve_index_dir(&out);
    let kg = Kg::load(&gen_dir).unwrap();
    let stamp = crate::stamp_of(&kg);
    let sketch = SketchSidecar::build(&kg, &gen_dir, stamp).unwrap();

    rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| build_postings(&kg, &out_single, stamp, Some(&sketch)).unwrap());
    build_postings(&kg, &out_multi, stamp, Some(&sketch)).unwrap();

    let single_bytes = fs::read(out_single.join("postings.bin")).unwrap();
    let multi_bytes = fs::read(out_multi.join("postings.bin")).unwrap();
    let oracle_bytes = serial_oracle_build_postings(&kg, &out_multi, stamp, Some(&sketch));

    assert_eq!(
      single_bytes, multi_bytes,
      "postings.bin must be 100% byte-identical across thread counts"
    );
    assert_eq!(
      multi_bytes, oracle_bytes,
      "sharded streaming postings.bin must be 100% byte-identical to serial oracle (including active BP)"
    );

    // Confirm loaded postings agree bit-for-bit with exhaustive BM25F.
    let loaded = Postings::load(&out_multi).expect("loads freshly written postings.bin");
    for q in [
      vec!["socket".to_string(), "ring".to_string()],
      vec!["page".to_string(), "table".to_string()],
      vec!["alloc".to_string(), "ring".to_string()],
      vec!["ring".to_string(), "overflow".to_string()],
    ] {
      assert_eq!(
        loaded.bm25_ranked(&q, 16, |_| true).unwrap(),
        bm25_exhaustive(&kg, &q, 16, |_| true, Some(&sketch)),
        "BM25F parity on {q:?}"
      );
    }
    let _ = fs::remove_dir_all(&base);
  }

  #[test]
  fn light_stem_aligns_english_inflections() {
    for pair in [
      ("request", "requests"),
      ("page", "pages"),
      ("base", "bases"),
      ("class", "classes"),
      ("call", "called"),
      ("interrupt", "interruptions"),
      ("handle", "handlers"),
      ("estimate", "estimator"),
      ("allocate", "allocation"),
      ("recurse", "recursively"),
      ("modify", "modified"),
      ("zero", "zeroed"),
      ("linearize", "linearization"),
      ("compile", "compiler"),
      ("process", "processors"),
    ] {
      assert_eq!(
        light_stem_opt(pair.0),
        light_stem_opt(pair.1),
        "expected {:?} and {:?} to share one light stem",
        pair.0,
        pair.1
      );
    }
    assert_eq!(light_stem_opt("allocation").as_deref(), Some("allocat"));
  }

  #[test]
  fn bm25_calib_round_trips_clamps_and_rejects_corruption() {
    let dir = std::env::temp_dir().join(format!("vorpal-bm25-calib-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let accepted = Bm25Calib {
      stamp: 4242,
      w_anchor: 0.25,
      centrality_lambda: 0.75,
      semantic_weight: 0.375,
      fusion_centrality: 0.50,
      fit_probes: 128,
      val_probes: 128,
      val_mrr: 0.231,
      neutral_mrr: 0.219,
      accepted: true,
      fusion_accepted: true,
    };
    accepted.save(&dir).unwrap();
    let loaded = Bm25Calib::load(&dir, 4242).expect("valid calib loads");
    assert_eq!(loaded, accepted);
    assert_eq!(
      loaded.effective_params_for_tier(true),
      Bm25Params {
        w_anchor: 0.25,
        centrality_lambda: 0.75,
        semantic_weight: 0.375,
        fusion_centrality: 0.50,
      }
    );
    // Stamp mismatch rejects cleanly.
    assert!(Bm25Calib::load(&dir, 4243).is_none());

    // Independent acceptance gates: BM25 rejected still serves accepted fusion params, and
    // both rejected falls back to tier-appropriate neutral defaults.
    let bm25_rej = Bm25Calib {
      accepted: false,
      fusion_accepted: true,
      w_anchor: 1.0,
      centrality_lambda: 0.5,
      ..accepted
    };
    bm25_rej.save(&dir).unwrap();
    let loaded_bm25_rej = Bm25Calib::load(&dir, 4242).expect("partial calib loads");
    assert_eq!(
      loaded_bm25_rej.effective_params_for_tier(false),
      Bm25Params {
        w_anchor: DEFAULT_W_ANCHOR,
        centrality_lambda: DEFAULT_CENTRALITY_LAMBDA,
        semantic_weight: 0.375,
        fusion_centrality: 0.50,
      }
    );

    let both_rej = Bm25Calib {
      accepted: false,
      fusion_accepted: false,
      w_anchor: 0.5,
      centrality_lambda: 0.5,
      semantic_weight: 0.25,
      fusion_centrality: 0.50,
      ..accepted
    };
    both_rej.save(&dir).unwrap();
    let loaded_rej = Bm25Calib::load(&dir, 4242).expect("rejected calib still loads");
    assert_eq!(loaded_rej.effective_params_for_tier(true), Bm25Params::default_for_tier(true));
    assert_eq!(loaded_rej.effective_params_for_tier(false), Bm25Params::default_for_tier(false));
    assert_eq!(Bm25Params::default().w_anchor, 0.0);
    assert_eq!(Bm25Params::default().centrality_lambda, 1.0);
    assert_eq!(Bm25Params::default().semantic_weight, 0.50);
    assert_eq!(Bm25Params::default().fusion_centrality, 0.50);

    // Clamping bounds: `fusion_centrality` cannot exceed the RRF top-10 non-hijack bound `0.50`,
    // and `semantic_weight` clamps to `[0.25, 1.00]`.
    let out_of_range = Bm25Calib {
      w_anchor: 9.0,
      centrality_lambda: 9.0,
      semantic_weight: 2.5,
      fusion_centrality: 0.75,
      accepted: true,
      fusion_accepted: true,
      ..accepted
    };
    out_of_range.save(&dir).unwrap();
    let clamped = Bm25Calib::load(&dir, 4242).expect("clamped calib loads");
    assert_eq!(clamped.w_anchor, FIELD_WEIGHTS_MAX[3]);
    assert_eq!(clamped.centrality_lambda, 1.25);
    assert_eq!(clamped.semantic_weight, 1.00);
    assert_eq!(clamped.fusion_centrality, 0.50);

    // Tampered payload rejected by xxh3-64 checksum.
    let path = dir.join(BM25_CALIB_FILE);
    let mut bytes = fs::read(&path).unwrap();
    bytes[20] ^= 0xFF;
    fs::write(&path, &bytes).unwrap();
    assert!(Bm25Calib::load(&dir, 4242).is_none());

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn bmw_params_varied_w_anchor_and_masked_doc_match_exhaustive_bit_identically() {
    // Verify two critical Wave 12/13 BMW invariants on a 1,000-doc multi-block BP-permuted index:
    // 1. FIELD_WEIGHTS_MAX = [2.0, 1.0, 1.5, 1.5] upper bounds remain 100% sound across every
    //    self-calibrated `w_anchor ∈ [0.0, 0.25, 0.50, 0.75, 1.0, 1.5]`.
    // 2. The fast `mid_bp` BMW guard under `mask_doc = Some((mid, toks))` produces bit-identical
    //    rankings and scores to an unpruned exhaustive reference on both masked and unmasked docs.
    let dir = std::env::temp_dir().join(format!("vorpal-bmw-wanchor-mask-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let n = 1_000usize;
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u32 = || -> u32 {
      state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      (state >> 32) as u32
    };
    let vocab = ["alpha", "beta", "gamma", "delta"];
    let mut lists: HashMap<String, Vec<(u32, [u8; 4])>> = HashMap::new();
    let mut lengths = vec![[0u8; 4]; n];
    let mut field_sums = [0u64; 4];
    let mut field_docs = [0u64; 4];
    for (id, len_slot) in lengths.iter_mut().enumerate().take(n) {
      let dl = [
        (next_u32() % 5 + 1) as u8,
        (next_u32() % 12 + 1) as u8,
        (next_u32() % 16 + 1) as u8,
        (next_u32() % 10 + 1) as u8,
      ];
      *len_slot = dl;
      for f in 0..4 {
        field_docs[f] += 1;
        field_sums[f] += dl[f] as u64;
      }
      for (ti, &tok) in vocab.iter().enumerate() {
        let mod_v = [2usize, 3, 5, 7][ti];
        if (next_u32() as usize) % mod_v == 0 || id == 333 {
          let tf = [
            if next_u32() % 3 == 0 { (next_u32() % 3 + 1) as u8 } else { 0 },
            if next_u32() % 3 == 0 { (next_u32() % 4 + 1) as u8 } else { 0 },
            if id == 333 || next_u32() % 2 == 0 { (next_u32() % 3 + 1) as u8 } else { 0 },
            if next_u32() % 2 == 0 { (next_u32() % 3 + 1) as u8 } else { 0 },
          ];
          if tf != [0, 0, 0, 0] {
            lists.entry(tok.into()).or_default().push((id as u32, tf));
          }
        }
      }
    }
    let avgdl_f64 = [
      field_sums[0] as f64 / field_docs[0] as f64,
      field_sums[1] as f64 / field_docs[1] as f64,
      field_sums[2] as f64 / field_docs[2] as f64,
      field_sums[3] as f64 / field_docs[3] as f64,
    ];
    let avgdl_f32 = [
      avgdl_f64[0] as f32,
      avgdl_f64[1] as f32,
      avgdl_f64[2] as f32,
      avgdl_f64[3] as f32,
    ];
    let groups: Vec<Vec<u32>> = (0..n as u32).map(|id| vec![id]).collect();
    let corpus = V5Corpus {
      node_count: n,
      doc_count: n as u64,
      avgdl_f64,
      avgdl_f32,
      lengths: &lengths,
      groups: &groups,
    };
    write_v5_postings(&dir, 99, &corpus, lists.clone()).unwrap();
    let postings = Postings::load(&dir).expect("loads");

    let q = vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()];
    let mask_toks = vec!["alpha".to_string(), "beta".to_string()];
    let reference = |w_anchor: f32, mask: Option<(u32, &[String])>, pool: usize| -> Vec<(u64, u32)> {
      let mut sorted: Vec<&str> = q.iter().map(String::as_str).collect();
      sorted.sort_unstable();
      sorted.dedup();
      let mut scores: HashMap<u32, (f32, usize)> = HashMap::new();
      for tok in sorted {
        let Some(list) = lists.get(tok) else { continue };
        let idf = bm25_idf(n as u64, list.len() as u64);
        for &(id, mut tf) in list {
          let mut dl = lengths[id as usize];
          if let Some((mid, toks)) = mask
            && id == mid
          {
            let sub = toks.iter().filter(|t| t.as_str() == tok).count() as u8;
            tf[2] = tf[2].saturating_sub(sub);
            dl[2] = dl[2].saturating_sub(toks.len() as u8);
          }
          if tf == [0, 0, 0, 0] {
            continue;
          }
          let ptf = bm25f_pseudo_tf_with_anchor(tf, dl, avgdl_f32, w_anchor);
          if ptf <= 0.0 {
            continue;
          }
          let e = scores.entry(id).or_insert((0.0, 0));
          e.0 += idf * bm25_term(ptf);
          e.1 += 1;
        }
      }
      let mut ranked: Vec<(u32, f32)> = scores
        .into_iter()
        .filter(|&(_, (_, m))| m >= 2)
        .map(|(id, (s, _))| (id, s))
        .collect();
      ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
      ranked.truncate(pool);
      ranked.into_iter().map(|(id, s)| (id as u64, s.to_bits())).collect()
    };

    for w_anchor in [0.0f32, 0.25, 0.50, 0.75, 1.0, 1.5] {
      let params = Bm25Params {
        w_anchor,
        ..Bm25Params::default()
      };
      let got = postings
        .bm25_ranked_with_bridge_scored_params(&q, &[], &[], 20, |_| true, None, None, params)
        .unwrap()
        .into_iter()
        .map(|(id, s)| (id, s.to_bits()))
        .collect::<Vec<_>>();
      assert_eq!(got, reference(w_anchor, None, 20), "BMW w_anchor={w_anchor} parity");

      let got_masked = postings
        .bm25_ranked_with_bridge_scored_params(
          &q,
          &[],
          &[],
          20,
          |_| true,
          Some((333, &mask_toks)),
          None,
          params,
        )
        .unwrap()
        .into_iter()
        .map(|(id, s)| (id, s.to_bits()))
        .collect::<Vec<_>>();
      assert_eq!(
        got_masked,
        reference(w_anchor, Some((333, &mask_toks)), 20),
        "BMW masked w_anchor={w_anchor} parity"
      );
    }

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn split_rare_compound_obeys_koehn_knight_geometric_mean_gate() {
    let dir = std::env::temp_dir().join(format!("vorpal-split-compound-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // N = 100 docs (`sqrt(N) = 10`). `"deep"` df=20, `"copy"` df=20 => 20*20 = 400 > 100,
    // `"deepcopy"` df=1 (< 10) => splits into ("deep", "copy").
    // `"commonword"` df=12 (>= 10) => NOT split.
    // `"running"` / `"action"` suffix-like tail => NOT split.
    let n = 100usize;
    let lengths = vec![[2u8, 0, 0, 0]; n];
    let mut lists: HashMap<String, Vec<(u32, [u8; 4])>> = HashMap::new();
    lists.insert("deep".into(), (0..20u32).map(|i| (i, [1, 0, 0, 0])).collect());
    lists.insert("copy".into(), (10..30u32).map(|i| (i, [1, 0, 0, 0])).collect());
    lists.insert("deepcopy".into(), vec![(5, [1, 0, 0, 0])]);
    lists.insert("commonword".into(), (0..12u32).map(|i| (i, [1, 0, 0, 0])).collect());
    lists.insert("common".into(), (0..30u32).map(|i| (i, [1, 0, 0, 0])).collect());
    lists.insert("word".into(), (0..30u32).map(|i| (i, [1, 0, 0, 0])).collect());
    lists.insert("ing".into(), (0..40u32).map(|i| (i, [1, 0, 0, 0])).collect());
    lists.insert("tion".into(), (0..40u32).map(|i| (i, [1, 0, 0, 0])).collect());
    let groups: Vec<Vec<u32>> = (0..n as u32).map(|id| vec![id]).collect();
    let corpus = V5Corpus {
      node_count: n,
      doc_count: n as u64,
      avgdl_f64: [2.0, 0.0, 0.0, 0.0],
      avgdl_f32: [2.0, 0.0, 0.0, 0.0],
      lengths: &lengths,
      groups: &groups,
    };
    write_v5_postings(&dir, 11, &corpus, lists).unwrap();
    let postings = Postings::load(&dir).expect("loads");

    assert_eq!(postings.split_rare_compound("deepcopy"), Some(("deep", "copy")));
    assert_eq!(postings.split_rare_compound("commonword"), None);
    assert_eq!(postings.split_rare_compound("deep"), None); // < 6 bytes
    assert_eq!(postings.split_rare_compound("deeping"), None); // suffix right half blocked
    assert_eq!(postings.split_rare_compound("deeption"), None); // suffix right half blocked

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn consensus_caller_tokens_weights_file_support_and_gates_references_to_indirect_functions() {
    use vorpal_kg::{KgWriter, NodeDef};
    let mut w = KgWriter::new();
    let def_fn = |w: &mut KgWriter, kind: SymbolKind, name: &str, path: &str, exported: bool| {
      w.define(NodeDef {
        kind,
        name,
        entity_path: name,
        path,
        signature: name,
        exported,
        content_hash: 1,
        span: (0, 10),
      })
    };
    let target = def_fn(&mut w, SymbolKind::Function, "target_helper", "src/core.rs", true);
    let sibling_called = def_fn(&mut w, SymbolKind::Function, "arch_fence", "include/fence.h", true);
    let sibling_impl = def_fn(&mut w, SymbolKind::Function, "arch_fence", "arch/fence.c", true);
    let reaper = def_fn(&mut w, SymbolKind::Function, "bg_reaper", "src/core.rs", true);
    let state = def_fn(&mut w, SymbolKind::Struct, "ReaperState", "src/core.rs", true);

    for i in 0..4usize {
      let path = format!("src/caller_{i}.rs");
      let c_reclaim = def_fn(&mut w, SymbolKind::Function, &format!("reclaim_slab_{i}"), &path, true);
      w.add_edge(c_reclaim, target, EdgeType::CALLS);

      let c_ref = def_fn(&mut w, SymbolKind::Function, &format!("daemon_register_{i}"), &path, true);
      w.add_edge(c_ref, reaper, EdgeType::REFERENCES);
      w.add_edge(c_ref, state, EdgeType::REFERENCES);

      if i < 2 {
        let c_sib = def_fn(&mut w, SymbolKind::Function, &format!("barrier_sync_{i}"), &path, true);
        w.add_edge(c_sib, sibling_called, EdgeType::CALLS);
      }
    }
    let kg = w.seal();

    // 4 calling files -> support tf = 3 (`1 + (files>=2) + (files>=4)`).
    let tv = kg.node(target).unwrap();
    let helper_toks =
      consensus_caller_tokens_weighted(&kg, target.raw(), &tv, &tokenize(tv.name), 100, "");
    assert_eq!(
      helper_toks.iter().find(|(t, _)| t == "reclaim").map(|&(_, tf)| tf),
      Some(3),
      "4 calling files must yield support tf=3: {helper_toks:?}"
    );

    // Exported sibling `arch_fence` in `arch/fence.c` with 0 direct CALLS inherits from its
    // 2-file-called header sibling (`tf = 2`).
    let sv = kg.node(sibling_impl).unwrap();
    let sib_toks =
      consensus_caller_tokens_weighted(&kg, sibling_impl.raw(), &sv, &tokenize(sv.name), 100, "");
    assert_eq!(
      sib_toks.iter().find(|(t, _)| t == "barrier").map(|&(_, tf)| tf),
      Some(2),
      "conditional-compilation sibling must inherit 2-file support tf=2: {sib_toks:?}"
    );

    // Indirect-dispatch Function (`call_deg == 0`) recovers incoming REFERENCES registrant tokens.
    let rv = kg.node(reaper).unwrap();
    let reaper_toks =
      consensus_caller_tokens_weighted(&kg, reaper.raw(), &rv, &tokenize(rv.name), 100, "");
    assert_eq!(
      reaper_toks.iter().find(|(t, _)| t == "daemon").map(|&(_, tf)| tf),
      Some(3),
      "indirect-dispatch Function should inherit REFERENCES registrant tokens: {reaper_toks:?}"
    );

    // Struct with incoming REFERENCES must NOT inherit foreign reference tokens.
    let stv = kg.node(state).unwrap();
    let state_toks =
      consensus_caller_tokens_weighted(&kg, state.raw(), &stv, &tokenize(stv.name), 100, "");
    assert!(
      state_toks.is_empty(),
      "Struct must NOT inherit REFERENCES tokens: {state_toks:?}"
    );
  }

  #[test]
  fn postings_v10_zero_copy_roundtrips_embed_root_and_rejects_corruption() {
    use vorpal_kg::{KgWriter, NodeDef, SymbolKind};
    let dir = std::env::temp_dir().join(format!(
      "vorpal-postings-v10-test-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mut w = KgWriter::new();
    for (name, path) in [
      ("parse_socket_buffer", "/repo/src/net/skb.c"),
      ("alloc_socket_buffer", "/repo/src/net/alloc.c"),
      ("flush_writeback_pages", "/repo/src/mm/writeback.c"),
      ("alloc_page_table", "/repo/src/mm/pgtable.c"),
    ] {
      w.define(NodeDef {
        kind: SymbolKind::File,
        name: path,
        entity_path: "",
        path,
        signature: "",
        exported: true,
        content_hash: 1,
        span: (0, 100),
      });
      w.define(NodeDef {
        kind: SymbolKind::Function,
        name,
        entity_path: name,
        path,
        signature: name,
        exported: true,
        content_hash: 1,
        span: (0, 50),
      });
    }
    let kg = w.seal();
    let stamp = 0xDEAD_BEEF_1234_5678u64;
    build_postings(&kg, &dir, stamp, None).expect("build v10 postings");

    let loaded = Postings::load(&dir).expect("load v10 postings");
    assert_eq!(loaded.stamp(), stamp);
    assert_eq!(loaded.embed_root(), "/repo/src/");
    assert!(loaded.doc_count() >= 3);
    assert!(loaded.doc_freq("socket") >= 2);
    assert!(loaded.doc_freq("buffer") >= 2);
    assert_eq!(loaded.doc_freq("nonexistent_token_xyz"), 0);
    // Stem key (`\x01` prefix, first byte = 1) must look up cleanly via the 256-bucket index.
    let stem_key = stem_posting_key(&light_stem_opt("pages").expect("pages stems"));
    assert!(
      loaded.doc_freq(&stem_key) >= 1,
      "stem key {stem_key:?} must resolve through first-byte bucket binary search"
    );
    let cands = loaded
      .candidates(&["buffer".to_string(), "socket".to_string()])
      .expect("candidates");
    assert_eq!(cands.len(), 2);

    // Corrupting version or truncating the file must cleanly return None.
    let path = dir.join("postings.bin");
    let orig = std::fs::read(&path).unwrap();
    let mut bad_ver = orig.clone();
    bad_ver[4..8].copy_from_slice(&(VERSION - 1).to_le_bytes());
    std::fs::write(&path, &bad_ver).unwrap();
    assert!(Postings::load(&dir).is_none(), "stale version must be rejected");

    std::fs::write(&path, &orig[..HEADER_BYTES / 2]).unwrap();
    assert!(Postings::load(&dir).is_none(), "truncated header must be rejected");

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn rare_literal_log_df_cap_admits_single_token_match_below_half_total_idf() {
    let dir = std::env::temp_dir().join(format!(
      "vorpal-rare-log-df-cap-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();

    // `N_eff = 20_000` -> `rare_df_cap = floor(ln(20_000)) = 9`.
    // 3-token query `["memoize", "alpha", "beta"]`:
    // - `"memoize"` has `df = 5 <= 9` (`idf ≈ 8.20`),
    // - `"alpha"` and `"beta"` each have `df = 150` (`idf ≈ 4.89`),
    // so `idf("memoize") ≈ 8.20 < total_lit_idf * 0.50 ≈ 8.99`, yet `df <= floor(ln(N_eff))`
    // must still admit docs matching ONLY `"memoize"`.
    let n = 20_000usize;
    let lengths = vec![[2u8, 1u8, 0u8, 0u8]; n];
    let mut lists: HashMap<String, Vec<(u32, [u8; 4])>> = HashMap::new();
    lists.insert(
      "memoize".into(),
      (1..=5u32).map(|id| (id, [1, 0, 0, 0])).collect(),
    );
    lists.insert(
      "alpha".into(),
      (100..250u32).map(|id| (id, [1, 0, 0, 0])).collect(),
    );
    lists.insert(
      "beta".into(),
      (300..450u32).map(|id| (id, [1, 0, 0, 0])).collect(),
    );
    let groups: Vec<Vec<u32>> = vec![(0..n as u32).collect()];
    let corpus = V5Corpus {
      node_count: n,
      doc_count: n as u64,
      avgdl_f64: [2.0, 1.0, 0.0, 0.0],
      avgdl_f32: [2.0, 1.0, 0.0, 0.0],
      lengths: &lengths,
      groups: &groups,
    };
    write_v5_postings(&dir, 77, &corpus, lists).unwrap();
    let postings = Postings::load(&dir).expect("loads");

    let idf_memoize = bm25_idf(n as u64, 5);
    let total_lit_idf = idf_memoize + 2.0 * bm25_idf(n as u64, 150);
    assert!(
      idf_memoize < total_lit_idf * 0.50,
      "test setup must satisfy idf ({idf_memoize}) < 0.50 * total_lit_idf ({})",
      total_lit_idf * 0.50
    );

    let q = vec!["memoize".to_string(), "alpha".to_string(), "beta".to_string()];
    let hits = postings
      .bm25_ranked_with_bridge_scored_params_fallback(
        &q,
        &[],
        &[],
        20,
        |_| true,
        None,
        None,
        Bm25Params::default(),
        false,
      )
      .expect("bm25 runs");
    let mut ids: Vec<u64> = hits.into_iter().map(|(id, _)| id).collect();
    ids.sort_unstable();
    assert_eq!(
      ids,
      vec![1, 2, 3, 4, 5],
      "only docs matching ultra-rare literal `memoize` (df <= floor(ln(N_eff))) should be admitted"
    );

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn starvation_gated_soft_disjunction_fallback_rescues_starved_queries_only() {
    let dir = std::env::temp_dir().join(format!(
      "vorpal-soft-fallback-{}-{}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();

    // `N_eff = 500` -> `rare_df_cap = floor(ln(500)) = 6`. All terms below have `df >= 11 > 6`
    // and `idf < 4.0 < 7.5`, so none qualifies as a rare single-term literal.
    let n = 500usize;
    let lengths = vec![[2u8, 1u8, 0u8, 0u8]; n];
    let mut lists: HashMap<String, Vec<(u32, [u8; 4])>> = HashMap::new();
    // Disjoint pair (`widget` vs `sprocket`): 0 two-concept hits (starved).
    lists.insert("widget".into(), (10..30u32).map(|id| (id, [1, 0, 0, 0])).collect());
    lists.insert("sprocket".into(), (40..60u32).map(|id| (id, [1, 0, 0, 0])).collect());
    // Partially starved pair (`quartz` vs `cobalt`): 1 two-concept hit (doc 200) < pool/4 = 5,
    // plus 10 single-concept hits (`201..211` for `quartz`, `220..230` for `cobalt`).
    let mut quartz: Vec<(u32, [u8; 4])> = vec![(200, [1, 0, 0, 0])];
    quartz.extend((201..211u32).map(|id| (id, [1, 0, 0, 0])));
    let mut cobalt: Vec<(u32, [u8; 4])> = vec![(200, [1, 0, 0, 0])];
    cobalt.extend((220..230u32).map(|id| (id, [1, 0, 0, 0])));
    lists.insert("quartz".into(), quartz);
    lists.insert("cobalt".into(), cobalt);
    // Well-covered pair (`widget` vs `common`): 20 two-concept hits (`10..30`) >= pool/4 = 5,
    // plus single-concept-only docs (`30..40`) that must NOT leak in when not starved.
    lists.insert("common".into(), (10..40u32).map(|id| (id, [1, 0, 0, 0])).collect());

    let groups: Vec<Vec<u32>> = vec![(0..n as u32).collect()];
    let corpus = V5Corpus {
      node_count: n,
      doc_count: n as u64,
      avgdl_f64: [2.0, 1.0, 0.0, 0.0],
      avgdl_f32: [2.0, 1.0, 0.0, 0.0],
      lengths: &lengths,
      groups: &groups,
    };
    write_v5_postings(&dir, 88, &corpus, lists).unwrap();
    let postings = Postings::load(&dir).expect("loads");
    let params = Bm25Params::default();
    let pool = 20usize;

    // 1. Completely starved (`required = 2` returns 0 hits < pool / 4):
    let q_disjoint = vec!["widget".to_string(), "sprocket".to_string()];
    let strict_empty = postings
      .bm25_ranked_with_bridge_scored_params_fallback(
        &q_disjoint,
        &[],
        &[],
        pool,
        |_| true,
        None,
        None,
        params,
        false,
      )
      .expect("strict runs");
    assert!(strict_empty.is_empty(), "strict required=2 must return empty on disjoint pair");

    let rescued = postings
      .bm25_ranked_with_bridge_scored_params_fallback(
        &q_disjoint,
        &[],
        &[],
        pool,
        |_| true,
        None,
        None,
        params,
        true,
      )
      .expect("fallback runs");
    assert_eq!(rescued.len(), pool, "soft fallback must rescue up to `pool` 1-concept hits");
    for &(id, score) in &rescued {
      assert!(score > 0.0);
      assert!((10..30).contains(&id) || (40..60).contains(&id), "unexpected doc {id}");
    }

    // 2. Partially starved (1 two-concept hit < pool / 4): preserves primary hit with no dupes.
    let q_partial = vec!["quartz".to_string(), "cobalt".to_string()];
    let partial_strict = postings
      .bm25_ranked_with_bridge_scored_params_fallback(
        &q_partial,
        &[],
        &[],
        pool,
        |_| true,
        None,
        None,
        params,
        false,
      )
      .expect("partial strict");
    assert_eq!(partial_strict.len(), 1);
    assert_eq!(partial_strict[0].0, 200);

    let partial_fb = postings
      .bm25_ranked_with_bridge_scored_params_fallback(
        &q_partial,
        &[],
        &[],
        pool,
        |_| true,
        None,
        None,
        params,
        true,
      )
      .expect("partial fallback");
    assert_eq!(partial_fb.len(), pool);
    assert_eq!(partial_fb[0].0, 200, "2-concept primary hit must still outrank 1-concept fallback");
    let unique: HashSet<u64> = partial_fb.iter().map(|&(id, _)| id).collect();
    assert_eq!(unique.len(), partial_fb.len(), "fallback must never duplicate primary hits");

    // 3. Non-starved (20 two-concept hits >= pool / 4): `allow_soft_fallback` is a strict no-op.
    let q_full = vec!["widget".to_string(), "common".to_string()];
    let full_strict = postings
      .bm25_ranked_with_bridge_scored_params_fallback(
        &q_full,
        &[],
        &[],
        pool,
        |_| true,
        None,
        None,
        params,
        false,
      )
      .expect("full strict");
    let full_fb = postings
      .bm25_ranked_with_bridge_scored_params_fallback(
        &q_full,
        &[],
        &[],
        pool,
        |_| true,
        None,
        None,
        params,
        true,
      )
      .expect("full fallback");
    assert_eq!(full_strict, full_fb, "non-starved query must be 100% unaffected");
    assert!(
      full_fb.iter().all(|&(id, _)| (10..30).contains(&id)),
      "1-concept-only docs 30..40 must not enter non-starved results"
    );

    let _ = fs::remove_dir_all(&dir);
  }

  #[test]
  fn primary_enclosing_container_for_surface_scopes_functions_to_code_modules() {
    use vorpal_kg::{KgWriter, NodeDef};
    let mut w = KgWriter::new();
    let def = |w: &mut KgWriter, kind: SymbolKind, name: &str, path: &str, signature: &str| {
      w.define(NodeDef {
        kind,
        name,
        entity_path: name,
        path,
        signature,
        exported: true,
        content_hash: 1,
        span: (0, 10),
      })
    };

    // 1. Ruby `Function` (`changed?`) inside real code module `module Dirty`.
    let rb_file = def(&mut w, SymbolKind::File, "dirty.rb", "activemodel/lib/active_model/dirty.rb", "");
    let mod_dirty = def(
      &mut w,
      SymbolKind::Module,
      "Dirty",
      "activemodel/lib/active_model/dirty.rb",
      "module Dirty",
    );
    let fn_changed = def(
      &mut w,
      SymbolKind::Function,
      "changed?",
      "activemodel/lib/active_model/dirty.rb",
      "def changed?",
    );
    w.add_edge(rb_file, mod_dirty, EdgeType::DEFINES);
    w.add_edge(rb_file, fn_changed, EdgeType::DEFINES);
    w.add_edge(mod_dirty, fn_changed, EdgeType::DEFINES);

    // 2. True `Method` (`checkout`) inside `class Pool`.
    let cls_pool = def(&mut w, SymbolKind::Class, "Pool", "pool.py", "class Pool:");
    let meth_checkout = def(&mut w, SymbolKind::Method, "checkout", "pool.py", "def checkout(self):");
    w.add_edge(cls_pool, meth_checkout, EdgeType::HAS_METHOD);

    // 3. Rust `Function` inside `mod tests` or `pub mod helpers` (excluded by `is_code_module`).
    let mod_tests = def(&mut w, SymbolKind::Module, "tests", "crates/index/src/lib.rs", "mod tests");
    let rust_helper = def(
      &mut w,
      SymbolKind::Function,
      "build_fixture",
      "crates/index/src/lib.rs",
      "fn build_fixture()",
    );
    w.add_edge(mod_tests, rust_helper, EdgeType::DEFINES);
    let mod_helpers = def(&mut w, SymbolKind::Module, "helpers", "crates/index/src/lib.rs", "pub mod helpers");
    let rust_inner = def(
      &mut w,
      SymbolKind::Function,
      "parse_record",
      "crates/index/src/lib.rs",
      "fn parse_record()",
    );
    w.add_edge(mod_helpers, rust_inner, EdgeType::DEFINES);

    // 4. Nested `Class` (`Inner`) inside `class Outer` (non-member type declaration excluded).
    let cls_outer = def(&mut w, SymbolKind::Class, "Outer", "nested.py", "class Outer:");
    let cls_inner = def(&mut w, SymbolKind::Class, "Inner", "nested.py", "class Inner:");
    w.add_edge(cls_outer, cls_inner, EdgeType::DEFINES);

    let kg = w.seal();

    assert_eq!(
      primary_enclosing_container_for_surface(&kg, fn_changed, &kg.node(fn_changed).unwrap()),
      Some("Dirty".to_string()),
      "Ruby Function inside `module Dirty` must attach `Dirty`"
    );
    assert_eq!(
      primary_enclosing_container_for_surface(&kg, meth_checkout, &kg.node(meth_checkout).unwrap()),
      Some("Pool".to_string()),
      "Method inside `class Pool` must attach `Pool`"
    );
    assert_eq!(
      primary_enclosing_container_for_surface(&kg, rust_helper, &kg.node(rust_helper).unwrap()),
      None,
      "Rust Function inside `mod tests` must not attach `tests`"
    );
    assert_eq!(
      primary_enclosing_container_for_surface(&kg, rust_inner, &kg.node(rust_inner).unwrap()),
      None,
      "Rust Function inside `pub mod helpers` must not attach `helpers`"
    );
    assert_eq!(
      primary_enclosing_container_for_surface(&kg, cls_inner, &kg.node(cls_inner).unwrap()),
      None,
      "nested Class inside `class Outer` must not attach `Outer`"
    );
  }
}
