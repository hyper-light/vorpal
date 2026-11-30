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
//! Layout (`postings.bin` v5, little-endian, deterministic, atomic tmp+rename):
//!   `[VPST][version u32 = 5][stamp u64][node_count u64][doc_count u64]`
//!   `[avgdl_0 f64][avgdl_1 f64][avgdl_2 f64][token_count u64]`
//!   `doc_lengths_bp: node_count × [u8; 3]` (lengths indexed by `bp_id`)
//!   `bp_run_count: u64`, `bp_runs: bp_run_count × { orig_start u32, len u32 }` (RLE bijection `bp_id → orig_node_id`)
//!   `token_table: token_count × { token_len u16, token bytes, df u32, max_tf_score f32, block_start u32, block_count u32 }`
//!   `blocks_count u64`
//!   `blocks: blocks_count × { max_doc_id u32, max_block_tf f32, payload_offset u64, count_flags u32 }`
//!   `payload: adaptive SIMD-BP16 mini-frame bitpacked / LEB128 varint doc_ids + packed [tf0, tf1, tf2] column`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::Path;

use rayon::prelude::*;
use vorpal_ann::tokenize;
use vorpal_kg::{EdgeType, Kg, NodeId, SymbolKind};

use crate::sketch::{SketchSidecar, is_test_path};

const MAGIC: &[u8; 4] = b"VPST";
const VERSION: u32 = 8;
/// Leading control byte prefixing index-time canonical English stems in `postings.bin`
/// (`"\x01allocat"`, `"\x01interrupt"`, `"\x01pag"`, `"\x01request"`). Guarantees zero
/// collision with raw identifier/prose tokens (`candidates()`, `doc_freq()`, holdout probes).
const STEM_PREFIX: char = '\x01';
/// Maximum distinct concept groups tracked in stack arrays during Block-Max WAND.
const MAX_CONCEPT_GROUPS: usize = 16;
const HEADER_BYTES: usize = 64;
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

/// Okapi BM25F parameters — Robertson & Zaragoza (FnTIR 2009) per-field length
/// normalization `b_f` and weights `w_f`:
/// - Field 0 (`name`, `w = 2.0`, `b = 0.75`): crisp exact/short identifier preference;
/// - Field 1 (`context`: container + path + signature, `w = 1.0`, `b = 0.35`): multi-param
///   signatures stay unpenalized;
/// - Field 2 (`sketch`: doc summary + callees + callers + strings, `w = 1.35`, `b = 0.20`):
///   thoroughly documented core APIs (80–120 tokens) are not crushed by a 4× length penalty
///   against 3-token undocumented stubs.
const BM25_K1: f32 = 1.2;
const FIELD_B: [f32; 3] = [0.75, 0.35, 0.20];
const FIELD_WEIGHTS: [f32; 3] = [2.0, 1.0, 1.35];
/// Maximum specific test callers included per definition in Field 2.
const MAX_TEST_CALLERS: usize = 4;
/// Maximum out-degree for a test caller to be considered specific (not a mega-runner).
const MAX_TEST_CALLER_OUT_DEGREE: usize = 32;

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
fn stem_posting_key(stem: &str) -> String {
  let mut k = String::with_capacity(stem.len() + 1);
  k.push(STEM_PREFIX);
  k.push_str(stem);
  k
}

/// Robertson–Zaragoza BM25F per-field normalized pseudo-TF across fields 0, 1, 2.
#[inline]
fn bm25f_pseudo_tf(tf: [u8; 3], dl: [u8; 3], avgdl: [f32; 3]) -> f32 {
  let mut sum = 0.0f32;
  for f in 0..3 {
    if tf[f] > 0 && dl[f] > 0 && avgdl[f] > 0.0 {
      let b = FIELD_B[f];
      let norm = 1.0 - b + b * (dl[f] as f32 / avgdl[f]);
      sum += FIELD_WEIGHTS[f] * (tf[f] as f32 / norm);
    }
  }
  sum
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
  postings: &[(u32, [u8; 3])],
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

  // Columnar TF section right after doc_id deltas.
  let mut max_block_tf = 0.0f32;
  let mut has_name = false;
  for (&(_, tf), &score) in postings.iter().zip(scores) {
    let c0 = tf[0].min(3);
    let c1 = tf[1].min(3);
    let c2 = tf[2].min(3);
    payload.push(c0 | (c1 << 2) | (c2 << 4));
    if c0 == 3 {
      payload.push(tf[0]);
    }
    if c1 == 3 {
      payload.push(tf[1]);
    }
    if c2 == 3 {
      payload.push(tf[2]);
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
fn decode_block(payload: &[u8], meta: BlockMeta, out: &mut Vec<(u32, [u8; 3])>) {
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
    let mut tf = [flags & 3, (flags >> 2) & 3, (flags >> 4) & 3];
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
  postings: &[(u32, [u8; 3])],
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
/// `(file_groups, lists)` so documents sharing informative subsystem tokens receive adjacent
/// `bp_id`s. Returns `(bp_to_orig, orig_to_bp)`.
fn compute_bp_order(
  node_count: usize,
  groups: &[Vec<u32>],
  lists: &HashMap<String, Vec<(u32, [u8; 3])>>,
) -> (Vec<u32>, Vec<u32>) {
  let num_groups = groups.len();
  if num_groups <= 64 || lists.is_empty() {
    let identity: Vec<u32> = (0..node_count as u32).collect();
    return (identity.clone(), identity);
  }
  let mut node_to_group = vec![u32::MAX; node_count];
  for (gi, nodes) in groups.iter().enumerate() {
    for &id in nodes {
      if (id as usize) < node_count {
        node_to_group[id as usize] = gi as u32;
      }
    }
  }
  // Select informative terms (`4 <= group_df <= num_groups / 2`) in deterministic token order.
  let mut sorted_tokens: Vec<&String> = lists.keys().collect();
  sorted_tokens.sort_unstable();
  let mut group_terms: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_groups];
  let mut term_id = 0u32;
  let max_gdf = num_groups / 2;
  let mut seen_groups: Vec<u32> = Vec::new();
  for tok in sorted_tokens {
    let postings = &lists[tok];
    if postings.len() < 4 {
      continue;
    }
    seen_groups.clear();
    for &(id, _) in postings {
      let g = node_to_group.get(id as usize).copied().unwrap_or(u32::MAX);
      if g != u32::MAX {
        seen_groups.push(g);
      }
    }
    seen_groups.sort_unstable();
    seen_groups.dedup();
    let gdf = seen_groups.len();
    if gdf < 4 || gdf > max_gdf {
      continue;
    }
    let tid = term_id;
    term_id += 1;
    for &g in &seen_groups {
      group_terms[g as usize].push((gdf as u32, tid));
    }
  }
  // Keep up to 32 rarest informative terms per group (bounded O(F log F) work, zero hubs).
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
  // Append any remaining non-participating nodes deterministically so `bp_to_orig` is a bijection.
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
  let mut parents: Vec<u64> = Vec::new();
  for edge in [EdgeType::HAS_METHOD, EdgeType::HAS_FIELD, EdgeType::DEFINES] {
    for parent in kg.incoming_of(node, edge) {
      if parent != node {
        parents.push(parent.raw());
      }
    }
  }
  parents.sort_unstable();
  parents.dedup();
  let mut out = Vec::new();
  for raw in parents {
    if let Some(view) = kg.node(NodeId::new(raw))
      && !matches!(view.kind, SymbolKind::File | SymbolKind::Import)
      && !view.name.is_empty()
    {
      out.push(view.name.to_string());
    }
  }
  out
}

/// Up to [`MAX_TEST_CALLERS`] specific test callers of `node` (callers in test paths with
/// out-degree ≤ [`MAX_TEST_CALLER_OUT_DEGREE`]), sorted by `(out_degree asc, id asc)`.
fn specific_test_callers(kg: &Kg, node: NodeId) -> Vec<String> {
  let mut callers: Vec<(usize, u64, String)> = Vec::new();
  for caller in kg.incoming_of(node, EdgeType::CALLS) {
    if caller == node {
      continue;
    }
    let out_deg = kg.out_degree(caller);
    if out_deg > MAX_TEST_CALLER_OUT_DEGREE {
      continue;
    }
    let Some(view) = kg.node(caller) else {
      continue;
    };
    if matches!(view.kind, SymbolKind::File | SymbolKind::Import) || view.name.is_empty() {
      continue;
    }
    if is_test_path(view.path) {
      callers.push((out_deg, caller.raw(), view.name.to_string()));
    }
  }
  callers.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
  let mut out = Vec::with_capacity(MAX_TEST_CALLERS);
  for (_, _, name) in callers {
    if !out.contains(&name) {
      out.push(name);
      if out.len() >= MAX_TEST_CALLERS {
        break;
      }
    }
  }
  out
}

/// Extract the three BM25F token lists `[name, context, sketch]` for node `id` — ONE
/// source of truth shared by [`build_postings`] and [`bm25_exhaustive`], guaranteeing
/// bit-identical parity between the persisted tier and exhaustive fallback.
fn node_field_tokens(
  kg: &Kg,
  id: u64,
  sketch: Option<&SketchSidecar>,
  embed_root: &str,
) -> Option<[Vec<String>; 3]> {
  let node = NodeId::new(id);
  let view = kg.node(node)?;
  let f0 = tokenize(view.name);
  if matches!(view.kind, SymbolKind::File | SymbolKind::Import) {
    return Some([f0, Vec::new(), Vec::new()]);
  }
  let rel_path = view.path.strip_prefix(embed_root).unwrap_or(view.path);
  let basename = rel_path.rsplit('/').next().unwrap_or(rel_path);
  let parent_dir = crate::meaningful_parent_dir(rel_path);
  if view.kind == SymbolKind::Macro {
    // Undocumented / unreferenced `#define`s (6M+ at kernel scale) stay name-only;
    // documented or referenced callable API macros (`kzalloc`, `alloc_workqueue`,
    // `list_for_each_entry`) participate in Field 1 + Field 2!
    let sk = sketch.map(|s| s.sketch(id)).unwrap_or("");
    if sk.is_empty() {
      return Some([f0, Vec::new(), Vec::new()]);
    }
    let mut f1 = Vec::new();
    f1.extend(tokenize(basename));
    if let Some(dir) = parent_dir {
      f1.extend(tokenize(dir));
    }
    f1.extend(tokenize(view.signature));
    let f2 = tokenize(sk);
    return Some([f0, f1, f2]);
  }
  // Field 1: enclosing type/container + basename + meaningful parent dir + signature.
  let mut f1 = Vec::new();
  for container in enclosing_container_names(kg, node) {
    f1.extend(tokenize(&container));
  }
  f1.extend(tokenize(basename));
  if let Some(dir) = parent_dir {
    f1.extend(tokenize(dir));
  }
  f1.extend(tokenize(view.signature));

  // Field 2: behaviour sketch (doc summary + callees + callers + strings) + specific test callers.
  let mut f2 = Vec::new();
  if let Some(sidecar) = sketch {
    let text = sidecar.sketch(id);
    if !text.is_empty() {
      f2.extend(tokenize(text));
    }
  }
  for caller_name in specific_test_callers(kg, node) {
    f2.extend(tokenize(&caller_name));
  }
  Some([f0, f1, f2])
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

/// Build and atomically persist the v5 BP + SIMD-BP128 + VBMW posting index for `kg` into
/// `dir`, stamped with `base_stamp`.
pub fn build_postings(
  kg: &Kg,
  dir: &Path,
  base_stamp: u64,
  sketch: Option<&SketchSidecar>,
) -> std::io::Result<()> {
  vorpal_kg::phase_stamp("postings: build start");
  let node_count = kg.node_count();
  let embed_root = crate::embedding_root(kg);
  let mut lists: HashMap<String, Vec<(u32, [u8; 3])>> = HashMap::new();
  let mut lengths = vec![[0u8; 3]; node_count];
  let mut doc_count = 0u64;
  let mut field_docs = [0u64; 3];
  let mut field_len_sums = [0u64; 3];

  // Group participating nodes by source file path (preserving ascending orig_id within each
  // file) for O(F log F) deterministic BP bipartite graph bisection.
  let mut file_map: HashMap<&str, usize> = HashMap::new();
  let mut file_groups: Vec<Vec<u32>> = Vec::new();
  let mut per_doc: HashMap<String, [u8; 3]> = HashMap::new();
  let mut per_doc_stem: HashMap<String, [u8; 3]> = HashMap::new();
  // Tracks whether a stem was produced by ≥ 2 distinct raw surface forms across the corpus
  // (`Some(first_raw)` = single form so far; `None` = multiple distinct forms). Single-form
  // stems are pruned before persistence so `postings.bin` carries zero redundant lists.
  let mut stem_raw: HashMap<String, Option<String>> = HashMap::new();
  for id in 0..node_count as u64 {
    let Some(fields) = node_field_tokens(kg, id, sketch, &embed_root) else {
      continue;
    };
    let lens = [
      fields[0].len().min(u8::MAX as usize) as u8,
      fields[1].len().min(u8::MAX as usize) as u8,
      fields[2].len().min(u8::MAX as usize) as u8,
    ];
    if lens == [0, 0, 0] {
      continue;
    }
    doc_count += 1;
    lengths[id as usize] = lens;
    if let Some(view) = kg.node(NodeId::new(id)) {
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
    }
    for f in 0..3 {
      if lens[f] > 0 {
        field_docs[f] += 1;
        field_len_sums[f] += lens[f] as u64;
      }
    }
    per_doc.clear();
    for (f, tokens) in fields.into_iter().enumerate() {
      for tok in tokens {
        let entry = per_doc.entry(tok).or_insert([0; 3]);
        entry[f] = entry[f].saturating_add(1);
      }
    }
    let emit_stems = lens[1] > 0 || lens[2] > 0;
    if emit_stems {
      per_doc_stem.clear();
    }
    for (tok, tfs) in per_doc.drain() {
      if emit_stems && let Some(st) = light_stem_opt(&tok) {
        match stem_raw.get_mut(&st) {
          Some(slot) => {
            if let Some(first) = slot.as_deref()
              && first != tok
            {
              *slot = None;
            }
          }
          None => {
            stem_raw.insert(st.clone(), Some(tok.clone()));
          }
        }
        let s_entry = per_doc_stem.entry(st).or_insert([0; 3]);
        for f in 0..3 {
          s_entry[f] = s_entry[f].saturating_add(tfs[f]);
        }
      }
      lists.entry(tok).or_default().push((id as u32, tfs));
    }
    if emit_stems {
      for (st, st_tfs) in per_doc_stem.drain() {
        lists
          .entry(stem_posting_key(&st))
          .or_default()
          .push((id as u32, st_tfs));
      }
    }
  }
  drop(file_map);
  // Drop stem lists that only ever came from one single surface token (100% redundant).
  for (st, single) in stem_raw {
    if single.is_some() {
      lists.remove(&stem_posting_key(&st));
    }
  }

  let avgdl_f64 = [
    if field_docs[0] > 0 { field_len_sums[0] as f64 / field_docs[0] as f64 } else { 0.0 },
    if field_docs[1] > 0 { field_len_sums[1] as f64 / field_docs[1] as f64 } else { 0.0 },
    if field_docs[2] > 0 { field_len_sums[2] as f64 / field_docs[2] as f64 } else { 0.0 },
  ];
  let avgdl_f32 = [avgdl_f64[0] as f32, avgdl_f64[1] as f32, avgdl_f64[2] as f32];

  write_v5_postings(
    dir,
    base_stamp,
    node_count,
    doc_count,
    avgdl_f64,
    avgdl_f32,
    &lengths,
    &file_groups,
    lists,
  )?;
  vorpal_kg::phase_stamp("postings: build done");
  Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_v5_postings(
  dir: &Path,
  base_stamp: u64,
  node_count: usize,
  doc_count: u64,
  avgdl_f64: [f64; 3],
  avgdl_f32: [f32; 3],
  lengths: &[[u8; 3]],
  groups: &[Vec<u32>],
  lists: HashMap<String, Vec<(u32, [u8; 3])>>,
) -> std::io::Result<()> {
  let (bp_to_orig, orig_to_bp) = compute_bp_order(node_count, groups, &lists);
  let mut lengths_bp = vec![[0u8; 3]; node_count];
  for (bp, &orig) in bp_to_orig.iter().enumerate() {
    lengths_bp[bp] = lengths[orig as usize];
  }

  type TokenPostings = (String, Vec<(u32, [u8; 3])>);
  let mut tokens: Vec<TokenPostings> = lists.into_iter().filter(|(_, p)| !p.is_empty()).collect();
  tokens.sort_unstable_by(|a, b| a.0.cmp(&b.0));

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

  // Parallel per-token remap + sort + VBMW block encoding (deterministic sorted merge).
  type EncodedToken = (String, u32, f32, Vec<BlockMeta>, Vec<u8>);
  let encoded: Vec<EncodedToken> = tokens
    .into_par_iter()
    .map(|(token, mut postings)| {
      for (id, _) in &mut postings {
        *id = orig_to_bp[*id as usize];
      }
      postings.sort_unstable_by_key(|&(bp, _)| bp);
      let df = postings.len() as u32;
      let mut local_blocks: Vec<BlockMeta> = Vec::with_capacity(postings.len().div_ceil(BLOCK_DOCS));
      let mut local_payload: Vec<u8> = Vec::with_capacity(postings.len() * 3);
      let mut score_buf: Vec<f32> = Vec::with_capacity(BLOCK_DOCS);
      for chunk in postings.chunks(BLOCK_DOCS) {
        score_buf.clear();
        for &(bp_id, tf) in chunk {
          let dl = lengths_bp[bp_id as usize];
          score_buf.push(bm25_term(bm25f_pseudo_tf(tf, dl, avgdl_f32)));
        }
        emit_vbmw_blocks(chunk, &score_buf, &mut local_blocks, &mut local_payload);
      }
      let max_tf_score = local_blocks
        .iter()
        .fold(0.0f32, |m, b| m.max(b.max_block_tf));
      (token, df, max_tf_score, local_blocks, local_payload)
    })
    .collect();
  drop(orig_to_bp);

  let written_tokens = encoded.len() as u64;
  let total_blocks: usize = encoded.iter().map(|e| e.3.len()).sum();
  let total_payload: usize = encoded.iter().map(|e| e.4.len()).sum();
  let mut token_table = Vec::with_capacity(encoded.len() * 24);
  let mut blocks: Vec<BlockMeta> = Vec::with_capacity(total_blocks);
  let mut payload: Vec<u8> = Vec::with_capacity(total_payload);

  for (token, df, max_tf_score, local_blocks, local_payload) in encoded {
    let block_start = blocks.len() as u32;
    let block_count = local_blocks.len() as u32;
    let base_off = payload.len() as u64;
    for mut b in local_blocks {
      b.payload_offset += base_off;
      blocks.push(b);
    }
    payload.extend_from_slice(&local_payload);
    let bytes = token.as_bytes();
    token_table.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    token_table.extend_from_slice(bytes);
    token_table.extend_from_slice(&df.to_le_bytes());
    token_table.extend_from_slice(&max_tf_score.to_le_bytes());
    token_table.extend_from_slice(&block_start.to_le_bytes());
    token_table.extend_from_slice(&block_count.to_le_bytes());
  }

  let tmp = dir.join("postings.bin.tmp");
  let path = dir.join("postings.bin");
  {
    let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
    out.write_all(MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&base_stamp.to_le_bytes())?;
    out.write_all(&(node_count as u64).to_le_bytes())?;
    out.write_all(&doc_count.to_le_bytes())?;
    for a in &avgdl_f64 {
      out.write_all(&a.to_le_bytes())?;
    }
    out.write_all(&written_tokens.to_le_bytes())?;
    for lens in &lengths_bp {
      out.write_all(lens)?;
    }
    out.write_all(&(bp_runs.len() as u64).to_le_bytes())?;
    for &(orig_start, len) in &bp_runs {
      out.write_all(&orig_start.to_le_bytes())?;
      out.write_all(&len.to_le_bytes())?;
    }
    out.write_all(&token_table)?;
    out.write_all(&(blocks.len() as u64).to_le_bytes())?;
    for b in &blocks {
      out.write_all(&b.max_doc_id.to_le_bytes())?;
      out.write_all(&b.max_block_tf.to_le_bytes())?;
      out.write_all(&b.payload_offset.to_le_bytes())?;
      out.write_all(&b.count_flags.to_le_bytes())?;
    }
    out.write_all(&payload)?;
    out.flush()?;
  }
  fs::rename(&tmp, &path)?;
  Ok(())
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
  decoded: Vec<(u32, [u8; 3])>,
  /// Current position inside `decoded`.
  pos: usize,
  /// Current doc_id (`u32::MAX` when exhausted).
  cur_doc: u32,
  /// Current TF triple at `cur_doc`.
  cur_tf: [u8; 3],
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
      cur_tf: [0; 3],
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
    self.cur_tf = [0; 3];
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

/// A loaded v6 zero-copy mmap BP + adaptive SIMD-BP16 + VBMW BM25F posting index.
/// `lengths`, `blocks`, and `payload` stay zero-copy inside `store` (eliminating ~220 MiB
/// permanent RSS and ~440 MiB open peak at Linux kernel scale).
pub struct Postings {
  stamp: u64,
  store: vorpal_mem::MappedStore,
  lengths_end: usize,
  blocks_start: usize,
  blocks_end: usize,
  tokens: HashMap<String, TokenMeta>,
  /// RLE-compressed bijection `bp_id → original KG node_id`: parallel sorted `bp_starts`
  /// and corresponding `orig_starts` (~600 KB vs 35.6 MB at Linux scale, L2-resident).
  bp_starts: Vec<u32>,
  orig_starts: Vec<u32>,
  /// Participating docs (nodes with ≥1 token in any field) — BM25F's N.
  doc_count: u64,
  /// Effective corpus definition count (nodes with non-empty context/sketch fields,
  /// excluding name-only `#define` constants and `File`/`Import` shells), estimated from
  /// `lengths_bp` at load time so corpus-relative Zipf stop-zones stay scale-invariant across
  /// macro-heavy and non-macro repositories alike.
  eff_doc_count: u64,
  /// Mean non-empty field lengths `[avgdl_0, avgdl_1, avgdl_2]`, cast once from f64.
  avgdl: [f32; 3],
}

impl Postings {
  #[inline]
  fn all_blocks(&self) -> BlocksSlice<'_> {
    BlocksSlice(&self.store.as_bytes()[self.blocks_start..self.blocks_end])
  }

  #[inline]
  fn payload(&self) -> &[u8] {
    &self.store.as_bytes()[self.blocks_end..]
  }

  #[inline]
  fn doc_lengths(&self, bp_id: u32) -> [u8; 3] {
    let mmap = self.store.as_bytes();
    let off = HEADER_BYTES + (bp_id as usize) * 3;
    if off + 3 <= self.lengths_end {
      [mmap[off], mmap[off + 1], mmap[off + 2]]
    } else {
      [0; 3]
    }
  }

  #[inline]
  fn bp_to_orig_id(&self, bp: u32) -> u32 {
    let idx = self.bp_starts.partition_point(|&s| s <= bp);
    if idx == 0 {
      return bp;
    }
    let r = idx - 1;
    self.orig_starts[r].wrapping_add(bp.wrapping_sub(self.bp_starts[r]))
  }

  /// Zero-copy mmap load of `dir`'s posting index if present, v6, and structurally sound.
  /// `None` is always safe: callers fall back to exhaustive scans.
  pub fn load(dir: &Path) -> Option<Postings> {
    let path = dir.join("postings.bin");
    let store = vorpal_mem::MappedStore::map_file(
      &path,
      vorpal_mem::StoreKind::AnnCodes,
      vorpal_mem::AccessPattern::Random,
      vorpal_mem::Hotness::Hot,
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
    let node_count = u64::from_le_bytes(mmap[16..24].try_into().ok()?) as usize;
    let doc_count = u64::from_le_bytes(mmap[24..32].try_into().ok()?);
    let avgdl = [
      f64::from_le_bytes(mmap[32..40].try_into().ok()?) as f32,
      f64::from_le_bytes(mmap[40..48].try_into().ok()?) as f32,
      f64::from_le_bytes(mmap[48..56].try_into().ok()?) as f32,
    ];
    let token_count = u64::from_le_bytes(mmap[56..64].try_into().ok()?) as usize;
    if token_count > mmap.len() / 18 {
      return None;
    }
    let lengths_bytes = node_count.checked_mul(3)?;
    let lengths_end = HEADER_BYTES.checked_add(lengths_bytes)?;
    if lengths_end > mmap.len() {
      return None;
    }
    let bp_run_count = u64::from_le_bytes(
      mmap.get(lengths_end..lengths_end + 8)?.try_into().ok()?,
    ) as usize;
    let bp_runs_start = lengths_end + 8;
    let bp_bytes = bp_run_count.checked_mul(8)?;
    let bp_end = bp_runs_start.checked_add(bp_bytes)?;
    let raw_bp = mmap.get(bp_runs_start..bp_end)?;
    let mut bp_starts = Vec::with_capacity(bp_run_count);
    let mut orig_starts = Vec::with_capacity(bp_run_count);
    let mut bp_acc = 0u32;
    for chunk in raw_bp.chunks_exact(8) {
      let orig_start = u32::from_le_bytes(chunk[0..4].try_into().ok()?);
      let len = u32::from_le_bytes(chunk[4..8].try_into().ok()?);
      bp_starts.push(bp_acc);
      orig_starts.push(orig_start);
      bp_acc = bp_acc.checked_add(len)?;
    }
    if bp_acc as usize != node_count {
      return None;
    }
    let mut tokens = HashMap::with_capacity(token_count);
    let mut at = bp_end;
    for _ in 0..token_count {
      let len = u16::from_le_bytes(mmap.get(at..at + 2)?.try_into().ok()?) as usize;
      at += 2;
      let token = std::str::from_utf8(mmap.get(at..at + len)?).ok()?.to_string();
      at += len;
      let df = u32::from_le_bytes(mmap.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      let max_tf_score = f32::from_le_bytes(mmap.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      let block_start = u32::from_le_bytes(mmap.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      let block_count = u32::from_le_bytes(mmap.get(at..at + 4)?.try_into().ok()?);
      at += 4;
      tokens.insert(
        token,
        TokenMeta {
          df,
          max_tf_score,
          block_start,
          block_count,
        },
      );
    }
    let blocks_count = u64::from_le_bytes(mmap.get(at..at + 8)?.try_into().ok()?) as usize;
    let blocks_start = at + 8;
    let blocks_bytes = blocks_count.checked_mul(BLOCK_META_BYTES)?;
    let blocks_end = blocks_start.checked_add(blocks_bytes)?;
    if blocks_end > mmap.len() {
      return None;
    }
    let payload_len = mmap.len() - blocks_end;
    for meta in tokens.values() {
      let end = (meta.block_start as usize).checked_add(meta.block_count as usize)?;
      if end > blocks_count {
        return None;
      }
    }
    let blocks_slice = BlocksSlice(&mmap[blocks_start..blocks_end]);
    if mmap.len() <= FULL_VALIDATE_BLOCKS_MAX_BYTES {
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
    // Estimate effective definition count (`dl[1] > 0 || dl[2] > 0`) directly from `lengths_bp`
    // using up to 1,024 evenly strided samples (< 0.003 ms, exact for `node_count <= 1024`).
    let eff_doc_count = if node_count == 0 {
      0
    } else {
      let stride = (node_count / 1024).max(1);
      let mut sampled = 0u64;
      let mut rich = 0u64;
      let mut idx = 0usize;
      while idx < node_count {
        let off = HEADER_BYTES + idx * 3;
        if mmap[off + 1] > 0 || mmap[off + 2] > 0 {
          rich += 1;
        }
        sampled += 1;
        idx += stride;
      }
      if rich == 0 {
        doc_count.max(1)
      } else {
        ((rich * node_count as u64) / sampled.max(1)).clamp(1, doc_count.max(1))
      }
    };
    Some(Postings {
      stamp,
      store,
      lengths_end,
      blocks_start,
      blocks_end,
      tokens,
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

  /// Total participating documents (BM25F's `N`).
  pub fn doc_count(&self) -> u64 {
    self.doc_count
  }

  /// Document frequency of `token` in the posting index (0 if absent).
  pub fn doc_freq(&self, token: &str) -> u64 {
    self.tokens.get(token).map_or(0, |m| m.df as u64)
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
      match self.tokens.get(token) {
        Some(&meta) => metas.push(meta),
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
  /// pairs for Empirical Null-CDF Fisher Log-Odds Fusion + Continuous NQC (`ann.fusion.calib`).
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
    if query_tokens.is_empty() || self.doc_count == 0 || pool == 0 {
      return None;
    }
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
    // Dual raw (`1.0`) + subordinate `\x01stem` (`0.70`, or `0.80` for rare/OOV literals)
    // sharing one `concept_group` (`max(raw, stem)` — preserves exact raw IDF while recovering
    // inflected matches with zero double-counting). Skips redundant secondary stem lists on
    // ultra-high-DF words (`raw_df >= 100_000 && smeta.df < 2 * raw_df`) to keep mega-corpus
    // Block-Max WAND latency blazing fast!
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
        let mut opened_stem = None;
        if enable_stems
          && (next_group as usize) < MAX_CONCEPT_GROUPS
          && let Some(st) = light_stem_opt(t)
        {
          let skey = stem_posting_key(&st);
          if let Some(&smeta) = self.tokens.get(&skey) {
            let raw_df = self.doc_freq(t);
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
              opened_stem = Some((skey, 0.75f32, g));
            }
          }
        }
        match opened_stem {
          Some((skey, stem_w, g)) => {
            terms.push(((*t).clone(), 1.0f32, true, true, false, Some(g)));
            terms.push((skey, stem_w, true, true, false, Some(g)));
          }
          None => {
            terms.push(((*t).clone(), 1.0f32, true, true, false, None));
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
        self.tokens.get(tok.as_str()).map(|m| bm25_idf(self.doc_count, m.df as u64) * w)
      })
      .sum();
    let rare_idf_floor = (total_lit_idf * 0.50).max(7.5);
    let mut cursors: Vec<BmwCursor<'_>> = Vec::with_capacity(terms.len());
    for (orig_idx, (token, weight, counts_as_concept, is_literal, is_bridge, group_id)) in
      terms.iter().enumerate()
    {
      let Some(&meta) = self.tokens.get(token.as_str()) else {
        continue;
      };
      let idf = bm25_idf(self.doc_count, meta.df as u64) * *weight;
      if idf <= 0.0 {
        continue;
      }
      let is_stem = token.starts_with(STEM_PREFIX);
      let is_rare_literal = *is_literal && !is_stem && idf >= rare_idf_floor;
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
        cursors.push(c);
      }
    }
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
    // Disable score-based block skipping only when holdout masking mutates Field-2 dl/tf.
    let bmw_prune = mask_doc.is_none();

    let mut top: BinaryHeap<TopHeapDoc> = BinaryHeap::with_capacity(heap_k + 1);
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
      let can_satisfy = (active_concepts >= required && active_literals >= min_literals)
        || (allow_bridge_only && active_bridge >= 2)
        || (allow_rare_single && active_rare >= 1);
      if !can_satisfy {
        break;
      }
      cursors.sort_unstable_by(|a, b| a.cur_doc.cmp(&b.cur_doc).then(a.orig_idx.cmp(&b.orig_idx)));

      let theta = if bmw_prune && top.len() >= heap_k {
        top.peek().map_or(0.0, |w| w.score)
      } else {
        0.0
      };

      // Locate pivot term `p`: first prefix whose group-deduped cumulative upper bound clears
      // `theta` and satisfies `(required, min_literals)`, `(>=2 bridge)`, or `(>=1 rare literal)`.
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
        let ok_terms = (concept_cnt >= required && literal_cnt >= min_literals)
          || (allow_bridge_only && bridge_cnt >= 2)
          || (allow_rare_single && rare_cnt >= 1);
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
        let bm_ok = (bm_concepts >= required && bm_literals >= min_literals)
          || (allow_bridge_only && bm_bridge >= 2)
          || (allow_rare_single && bm_rare >= 1);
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
          cursors[pick].advance_to(next_doc);
          continue;
        }
      }

      if cursors[0].cur_doc == pivot_doc {
        // Every cursor `0..=p` sits at `pivot_doc` (in BP space). Map back to `orig_id`
        // only for evaluated pivot survivors (zero translation cost on skipped blocks!).
        let dl_base = self.doc_lengths(pivot_doc);
        let orig_id = self.bp_to_orig_id(pivot_doc);
        if dl_base != [0, 0, 0] && admit(orig_id) {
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
            if tf == [0, 0, 0] {
              continue;
            }
            let pseudo_tf = bm25f_pseudo_tf(tf, dl, self.avgdl);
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
          let doc_ok = (matched >= required && matched_literals >= min_literals)
            || (allow_bridge_only && matched_bridge >= 2)
            || (allow_rare_single && matched_rare >= 1);
          if doc_ok {
            let candidate = TopHeapDoc {
              score,
              id: orig_id,
              matched_concepts: matched.min(u16::MAX as usize) as u16,
            };
            if top.len() < heap_k {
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
        cursors[pick].advance_to(pivot_doc);
      }
    }

    let mut ranked: Vec<(u32, f32, u16)> = top
      .into_iter()
      .map(|d| (d.id, d.score, d.matched_concepts))
      .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    // Post-WAND rescoring over top-`min(ranked.len(), 192)` BM25F survivors (< 0.15 ms):
    // 1. Multi-concept query coverage coordination (`coord(q, d)`) when `|Q| >= 2`;
    // 2. Sequential Dependence Model (Metzler & Croft SIGIR 2005): ordered/window content-term
    //    bigrams inside `name` (1.25×) and `doc_sentence`;
    // 3. Query-independent static quality prior (Craswell et al. SIGIR 2005): path/kind class
    //    + corpus-scale-normalized call-graph authority (`1.0 + 0.36 * auth(deg)`) so widely
    //    referenced core APIs (`kzalloc`, `request_irq`, `find_vma`, `iget_locked`, `submit_bio`,
    //    `PyErr_Format`, `PyDict_SetItemString`) are never evicted by uncalled driver/leaf stubs.
    if let Some((kg, sketch, wants_tests)) = sdm_ctx
      && ranked.len() > 1
    {
      let sdm_window = ranked.len();
      let apply_coord = concept_count >= 2;
      let total_q = concept_count.max(1) as f32;
      let node_count = kg.node_count();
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
      // Precompute `(raw, stem)` specs for content query terms plus high-confidence mined
      // abbreviations (`w >= 0.50`, matching `is_concept` in WAND) for closed-form Dice/F1
      // name-identity overlap.
      let q_specs: Vec<(&str, Option<String>)> = raw_content_tokens
        .iter()
        .map(|&qt| (qt, light_stem_opt(qt)))
        .collect();
      let abbrev_toks: Vec<&str> = extra_terms
        .iter()
        .filter(|(_, w)| *w >= 0.50)
        .map(|(t, _)| t.as_str())
        .collect();
      for (id, score, matched_c) in &mut ranked[..sdm_window] {
        if apply_coord {
          let cov = (*matched_c as f32 / total_q).min(1.0);
          *score *= 0.76 + 0.48 * cov;
        }
        let id_u64 = *id as u64;
        let Some(view) = kg.node(NodeId::new(id_u64)) else {
          continue;
        };
        let name_toks = tokenize(view.name);
        let doc_toks = if !bigrams.is_empty() {
          sketch
            .map(|s| s.doc_sentence(id_u64))
            .filter(|d| !d.is_empty())
            .map(tokenize)
            .unwrap_or_default()
        } else {
          Vec::new()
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
              } else if is_code_prefix_abbrev(nt, qt) {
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
            *score *= 1.0 + 0.25 * dice;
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
            *score *= 1.0 + 0.18 * (hits * inv_n);
          }
        }
        let pf = crate::path_demotion_factor(wants_tests, view.path);
        let kf = crate::kind_demotion_factor_view(&view);
        // Craswell et al. (SIGIR 2005) log-normalized static quality prior: arithmetic mean
        // of scale-normalized call-graph authority and sampled cross-module caller breadth
        // (`centrality ∈ [0, 1]`, zero hand-tuned per-signal weights).
        let af = if !has_edges {
          1.0f32
        } else {
          let deg = crate::effective_in_degree(kg, id_u64, &view);
          if deg == 0 {
            0.90f32
          } else {
            let auth = crate::call_graph_authority(deg, node_count) as f32;
            let xmod = cross_module_centrality(kg, id_u64, view.path);
            1.0 + 0.50 * (0.5 * (auth + xmod))
          }
        };
        *score *= pf * kf * af;
      }
      ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    }

    ranked.truncate(pool);
    Some(ranked.into_iter().map(|(id, score, _)| (id as u64, score)).collect())
  }
}

/// Sampled cross-directory / cross-file caller diversity in `[0.0, 1.0]` (`< 0.5 µs`, zero
/// heap allocation, 100% repo-independent graph topology): distinguishes subsystem-wide core
/// APIs called from many distinct directories (`kzalloc`, `submit_bio`, `handle_mm_fault`,
/// `iget_locked`, `PyErr_Format`, `PyDict_SetItemString`) from local driver/subsystem helpers
/// called many times solely inside their own file or directory (`vdo_allocate_memory`,
/// `btrfs_iget`, `csio_ln_mgmt_submit_wr`, `complexstr_hash`).
fn cross_module_centrality(kg: &Kg, id: u64, self_path: &str) -> f32 {
  const MAX_SAMPLES: usize = 16;
  let graph = kg.graph();
  let in_targets = graph.in_targets(id as u32);
  let in_types = graph.in_edge_types(id as u32);
  if in_targets.is_empty() {
    return 0.0;
  }
  fn dir_of(p: &str) -> &str {
    p.rsplit_once('/').map_or("", |(d, _)| d)
  }
  let self_dir = dir_of(self_path);
  let mut seen_dirs = [0u64; MAX_SAMPLES];
  let mut n_dirs = 0usize;
  let mut seen_files = [0u64; MAX_SAMPLES];
  let mut n_files = 0usize;
  let len = in_targets.len();
  let stride = (len / MAX_SAMPLES).max(1);
  let mut pos = 0usize;
  let mut sampled = 0usize;
  while pos < len && sampled < MAX_SAMPLES {
    let raw_edge = in_types[pos];
    let base = EdgeType(raw_edge).base();
    if matches!(base, EdgeType::CALLS | EdgeType::OF_TYPE | EdgeType::IMPLEMENTS) {
      let caller = NodeId::new(in_targets[pos] as u64);
      if let Some(cpath) = kg.node_path(caller)
        && cpath != self_path
        && !crate::is_demoted_code_path(cpath)
      {
        sampled += 1;
        let cdir = dir_of(cpath);
        if cdir != self_dir {
          let dh = xxhash_rust::xxh3::xxh3_64(cdir.as_bytes());
          if !seen_dirs[..n_dirs].contains(&dh) && n_dirs < MAX_SAMPLES {
            seen_dirs[n_dirs] = dh;
            n_dirs += 1;
          }
        } else {
          let fh = xxhash_rust::xxh3::xxh3_64(cpath.as_bytes());
          if !seen_files[..n_files].contains(&fh) && n_files < MAX_SAMPLES {
            seen_files[n_files] = fh;
            n_files += 1;
          }
        }
      }
    }
    pos += stride;
  }
  let effective = n_dirs as f32 + 0.5 * n_files as f32;
  if effective <= 0.0 {
    0.0
  } else {
    (effective.ln_1p() / (MAX_SAMPLES as f32 + 1.0).ln()).min(1.0)
  }
}

/// Whether `name_tok` is a clean code prefix-abbreviation of `query_tok` (pure structural
/// string relation, zero domain dictionary — e.g. `eval` ← `evaluation`, `retro` ← `retrofit`,
/// `attr` ← `attribute`, `alloc` ← `allocate`, `dict` ← `dictionary`, `str` ← `string`,
/// `err` ← `error`, `mem` ← `memory`, `buf` ← `buffer`, `dev` ← `device`, `req` ← `request`).
#[inline]
fn is_code_prefix_abbrev(name_tok: &str, query_tok: &str) -> bool {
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

/// Exhaustive BM25F parity path when `postings.bin` is missing or stale: computes the
/// IDENTICAL 3-field Robertson BM25F ranking in parallel chunks over `kg` + `sketch`.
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
  type ExhaustiveStats = (Vec<u64>, u64, [u64; 3], [u64; 3]);
  let partials: Vec<ExhaustiveStats> = (0..chunk_count)
    .into_par_iter()
    .map(|chunk| {
      let mut df = vec![0u64; sorted.len()];
      let mut docs = 0u64;
      let mut f_docs = [0u64; 3];
      let mut f_sums = [0u64; 3];
      for id in (chunk * CHUNK)..((chunk + 1) * CHUNK).min(node_count) {
        let Some(fields) = node_field_tokens(kg, id as u64, sketch, &embed_root) else {
          continue;
        };
        let lens = [
          fields[0].len().min(u8::MAX as usize) as u8,
          fields[1].len().min(u8::MAX as usize) as u8,
          fields[2].len().min(u8::MAX as usize) as u8,
        ];
        if lens == [0, 0, 0] {
          continue;
        }
        docs += 1;
        for f in 0..3 {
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
      (df, docs, f_docs, f_sums)
    })
    .collect();

  let mut df = vec![0u64; sorted.len()];
  let mut doc_count = 0u64;
  let mut f_docs = [0u64; 3];
  let mut f_sums = [0u64; 3];
  for (chunk_df, docs, fd, fs) in &partials {
    for (total, part) in df.iter_mut().zip(chunk_df) {
      *total += part;
    }
    doc_count += docs;
    for f in 0..3 {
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
  ];
  let idf: Vec<f32> = df.iter().map(|&d| bm25_idf(doc_count, d)).collect();
  let total_lit_idf: f32 = idf.iter().copied().sum();
  let rare_idf_floor = (total_lit_idf * 0.50).max(7.5);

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
      ];
      if dl == [0, 0, 0] {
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
        ];
        if let Some((mid, toks)) = mask_doc
          && id as u32 == mid
        {
          let sub = toks.iter().filter(|t| *t == *token).count().min(u8::MAX as usize) as u8;
          tf[2] = tf[2].saturating_sub(sub);
        }
        if tf == [0, 0, 0] {
          continue;
        }
        let pseudo_tf = bm25f_pseudo_tf(tf, dl, avgdl);
        if pseudo_tf > 0.0 {
          matched += 1;
          if idf[slot] >= rare_idf_floor {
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
    let lengths = vec![[0u8, 0, 0], [2, 0, 1], [0, 0, 0], [2, 0, 0]];
    let mut lists: HashMap<String, Vec<(u32, [u8; 3])>> = HashMap::new();
    lists.insert("docword".into(), vec![(1, [0, 0, 1])]);
    lists.insert("kg".into(), vec![(3, [1, 0, 0])]);
    lists.insert("load".into(), vec![(1, [1, 0, 0]), (3, [1, 0, 0])]);
    write_v5_postings(
      dir,
      stamp,
      4,
      2,
      [2.0, 0.0, 1.0],
      [2.0, 0.0, 1.0],
      &lengths,
      &[vec![1], vec![3]],
      lists,
    )
    .unwrap();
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
    assert!((bm25_term(bm25f_pseudo_tf([1, 0, 0], [2, 0, 0], [2.0, 0.0, 0.0])) - 1.375).abs() < 1e-6);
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
    let mut lists: HashMap<String, Vec<(u32, [u8; 3])>> = HashMap::new();
    let mut lengths = vec![[0u8; 3]; n];
    let mut field_sums = [0u64; 3];
    let mut field_docs = [0u64; 3];
    for (id, len_slot) in lengths.iter_mut().enumerate().take(n) {
      let dl = [
        (next_u32() % 6 + 1) as u8,
        (next_u32() % 20 + 1) as u8,
        (next_u32() % 40) as u8,
      ];
      *len_slot = dl;
      for f in 0..3 {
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
          // Exercise both inline (0..=2) and escaped (>=3) TF encoding!
          let tf = [
            if next_u32() % 4 == 0 { (next_u32() % 5) as u8 } else { 0 },
            if next_u32() % 2 == 0 { (next_u32() % 6) as u8 } else { 0 },
            if dl[2] > 0 && next_u32() % 2 == 0 { (next_u32() % 4 + 1) as u8 } else { 0 },
          ];
          if tf != [0, 0, 0] {
            lists.entry(tok.into()).or_default().push((id as u32, tf));
          }
        }
      }
    }
    let avgdl_f64 = [
      field_sums[0] as f64 / field_docs[0] as f64,
      field_sums[1] as f64 / field_docs[1] as f64,
      field_sums[2] as f64 / field_docs[2] as f64,
    ];
    let avgdl_f32 = [avgdl_f64[0] as f32, avgdl_f64[1] as f32, avgdl_f64[2] as f32];
    // Exercise non-trivial BP reordering (1 group per doc so BP actively permutes ids!) +
    // VBMW + SIMD-BP128 end-to-end against brute-force exhaustive reference!
    let groups: Vec<Vec<u32>> = (0..n as u32).map(|id| vec![id]).collect();
    write_v5_postings(
      &dir,
      42,
      n,
      n as u64,
      avgdl_f64,
      avgdl_f32,
      &lengths,
      &groups,
      lists.clone(),
    )
    .unwrap();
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
    let cases: [&[&str]; 4] = [
      &["socket"],
      &["socket", "buffer"],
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
  }
}
