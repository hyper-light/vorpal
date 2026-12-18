//! `ann.model.bin` — the VMD1 persisted form of a trained [`LearnedModel`]. Warm-tier
//! sidecar rules apply: machine-local, provenance-gated, never part of a generation's
//! content id; a torn/foreign/corrupt file must read as an ERROR (the caller routes to
//! the lexical fallback and says so), never as a partial model.
//!
//! Bytes are DETERMINISTIC for a given model (the double-warm byte-identity gate):
//! word terms serialize in row order, the exact gram table in slot order, frequencies
//! sorted by term; every float is little-endian bit-exact. The file seals itself with
//! an xxh3-128 checksum over everything before the trailer; the checksum doubles as
//! the tier's `weights_hash` in `ann.model.json`.
//!
//! Layout (little-endian):
//! ```text
//! "VMD1" | version u32 | dim u32 | word_count u32 | gram_mode u8 (0 exact, 1 bucket)
//! | gram_slots u64 | freq_count u64 | abtt_components u32 | sentence_components u32
//! | usif_a f64
//! | word terms (len u32 + utf8, row order)
//! | word_rows f32 × word_count·dim (COMPOSED word vectors: factor row + Σ gram rows)
//! | gram terms (exact mode only: len u32 + utf8, slot order)
//! | gram_rows f32 × gram_slots·dim
//! | frequencies (len u32 + utf8 + p f64, sorted by term)
//! | abtt mean f32 × dim | abtt components f32 × abtt_components·dim
//! | sentence lambdas f32 × sentence_components
//! | sentence components f32 × sentence_components·dim
//! | xxh3_128 u128 over all preceding bytes
//! ```

use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::learned::model::{FxMap, GramTable, LearnedModel};
use crate::learned::pool::{Abtt, SentenceComponents, UsifWeighting};

/// VMD format version — bumped on ANY layout or semantics change so stale files can
/// never silently deserialize (docs INDEX_FORMAT row: mismatch → lexical fallback →
/// re-warm retrains). v2: `word_rows` carry COMPOSED word vectors (factor row + Σ gram
/// rows, precomputed at train). v3: the zero-copy layout — aligned numeric sections,
/// offset/permutation tables, term blobs. v4: eigenbasis-rotated rows with canonical
/// post-uSIF coordinate ordering and compact `sentence_mode` header field (mode 0 =
/// full sentence vectors, mode 1 = `u32` canonical coordinate indices). v6: checkout-path-
/// invariant File names, caller anchors, and Windows path splitting in training corpus.
pub const LEARNED_MODEL_VERSION: u32 = 6;

const MAGIC: &[u8; 4] = b"VMD1";

struct HashingWriter<W: Write> {
  inner: W,
  hasher: xxhash_rust::xxh3::Xxh3,
  written: usize,
}

impl<W: Write> HashingWriter<W> {
  fn new(inner: W) -> Self {
    Self {
      inner,
      hasher: xxhash_rust::xxh3::Xxh3::new(),
      written: 0,
    }
  }

  fn write_bytes(&mut self, buf: &[u8]) -> Result<(), String> {
    self
      .inner
      .write_all(buf)
      .map_err(|e| format!("writing model bytes: {e}"))?;
    self.hasher.update(buf);
    self.written += buf.len();
    Ok(())
  }

  fn write_f32_slice(&mut self, vals: &[f32]) -> Result<(), String> {
    #[cfg(target_endian = "little")]
    {
      self.write_bytes(bytemuck::cast_slice(vals))
    }
    #[cfg(target_endian = "big")]
    {
      let mut buf = [0u8; 4096];
      for chunk in vals.chunks(1024) {
        let mut at = 0;
        for &v in chunk {
          buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
          at += 4;
        }
        self.write_bytes(&buf[..at])?;
      }
      Ok(())
    }
  }

  fn write_u32_slice(&mut self, vals: &[u32]) -> Result<(), String> {
    #[cfg(target_endian = "little")]
    {
      self.write_bytes(bytemuck::cast_slice(vals))
    }
    #[cfg(target_endian = "big")]
    {
      let mut buf = [0u8; 4096];
      for chunk in vals.chunks(1024) {
        let mut at = 0;
        for &v in chunk {
          buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
          at += 4;
        }
        self.write_bytes(&buf[..at])?;
      }
      Ok(())
    }
  }

  fn write_u64_slice(&mut self, vals: &[u64]) -> Result<(), String> {
    #[cfg(target_endian = "little")]
    {
      self.write_bytes(bytemuck::cast_slice(vals))
    }
    #[cfg(target_endian = "big")]
    {
      let mut buf = [0u8; 4096];
      for chunk in vals.chunks(512) {
        let mut at = 0;
        for &v in chunk {
          buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
          at += 8;
        }
        self.write_bytes(&buf[..at])?;
      }
      Ok(())
    }
  }

  fn write_f64_slice(&mut self, vals: &[f64]) -> Result<(), String> {
    #[cfg(target_endian = "little")]
    {
      self.write_bytes(bytemuck::cast_slice(vals))
    }
    #[cfg(target_endian = "big")]
    {
      let mut buf = [0u8; 4096];
      for chunk in vals.chunks(512) {
        let mut at = 0;
        for &v in chunk {
          buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
          at += 8;
        }
        self.write_bytes(&buf[..at])?;
      }
      Ok(())
    }
  }

  fn pad_to8(&mut self) -> Result<(), String> {
    let rem = (8 - (self.written % 8)) % 8;
    if rem > 0 {
      let zeros = [0u8; 8];
      self.write_bytes(&zeros[..rem])?;
    }
    Ok(())
  }

  fn finish_with_checksum(mut self) -> Result<(W, u128), String> {
    let checksum = self.hasher.digest128();
    self
      .inner
      .write_all(&checksum.to_le_bytes())
      .map_err(|e| format!("writing model checksum: {e}"))?;
    Ok((self.inner, checksum))
  }
}

struct PreparedModel<'a> {
  dim: usize,
  word_count: usize,
  gram_mode: u8,
  gram_slots: usize,
  sentence_canonical: bool,
  sentence_count: usize,
  word_terms: Vec<&'a str>,
  gram_terms: Vec<&'a str>,
  frequencies: Vec<(&'a str, f64)>,
  word_sorted: Vec<u32>,
  gram_sorted: Vec<u32>,
  total_bytes: usize,
}

fn prepare_model<'a>(model: &'a LearnedModel) -> Result<PreparedModel<'a>, String> {
  let dim = model.dim;
  let word_count = model.word_terms.len();
  let (gram_mode, gram_slots, exact_grams) = match &model.gram_table {
    GramTable::Exact(map) => {
      let mut terms = vec![None::<&str>; map.len()];
      for (gram, &slot) in map {
        let cell = terms
          .get_mut(slot as usize)
          .ok_or_else(|| format!("gram slot {slot} out of range {}", map.len()))?;
        if cell.is_some() {
          return Err(format!("duplicate gram slot {slot}"));
        }
        *cell = Some(gram.as_str());
      }
      let terms: Vec<&str> = terms
        .into_iter()
        .enumerate()
        .map(|(slot, term)| term.ok_or_else(|| format!("gram slot {slot} unassigned")))
        .collect::<Result<_, String>>()?;
      (0u8, map.len(), Some(terms))
    }
    GramTable::Bucketed(buckets) => (1u8, *buckets, None),
  };
  if model.word_rows.len() != word_count * dim {
    return Err("word row table shape mismatch".to_string());
  }
  if model.gram_rows.len() != gram_slots * dim {
    return Err("gram row table shape mismatch".to_string());
  }
  if model.abtt.mean.len() != dim {
    return Err("ABTT mean shape mismatch".to_string());
  }
  for component in &model.abtt.components {
    if component.len() != dim {
      return Err("ABTT component shape mismatch".to_string());
    }
  }
  let sentence_canonical =
    model.sentence.components.is_empty() && !model.sentence.canonical_indices.is_empty();
  let sentence_count = model.sentence.lambdas.len();
  if sentence_canonical {
    if model.sentence.canonical_indices.len() != sentence_count {
      return Err("sentence canonical index shape mismatch".to_string());
    }
    for &idx in &model.sentence.canonical_indices {
      if (idx as usize) >= dim {
        return Err(format!("sentence canonical index {idx} out of range {dim}"));
      }
    }
  } else {
    if model.sentence.lambdas.len() != model.sentence.components.len() {
      return Err("sentence component shape mismatch".to_string());
    }
    for component in &model.sentence.components {
      if component.len() != dim {
        return Err("sentence component shape mismatch".to_string());
      }
    }
  }

  let word_terms: Vec<&str> = model.word_terms.iter().map(String::as_str).collect();
  let gram_terms: Vec<&str> = exact_grams.unwrap_or_default();
  let mut frequencies: Vec<(&str, f64)> = model
    .frequencies
    .iter()
    .map(|(k, &v)| (k.as_str(), v))
    .collect();
  let mut word_sorted: Vec<u32> = (0..word_terms.len() as u32).collect();
  let mut gram_sorted: Vec<u32> = if gram_mode == 0 {
    (0..gram_terms.len() as u32).collect()
  } else {
    Vec::new()
  };

  // All three key tables have strictly unique strings, so parallel unstable sort matches
  // the exact deterministic byte order.
  rayon::join(
    || {
      frequencies.par_sort_unstable_by(|a, b| {
        a.0
          .cmp(b.0)
          .then_with(|| a.1.to_bits().cmp(&b.1.to_bits()))
      });
    },
    || {
      rayon::join(
        || {
          word_sorted.par_sort_unstable_by(|&a, &b| {
            word_terms[a as usize]
              .as_bytes()
              .cmp(word_terms[b as usize].as_bytes())
              .then_with(|| a.cmp(&b))
          });
        },
        || {
          if gram_mode == 0 {
            gram_sorted.par_sort_unstable_by(|&a, &b| {
              gram_terms[a as usize]
                .as_bytes()
                .cmp(gram_terms[b as usize].as_bytes())
                .then_with(|| a.cmp(&b))
            });
          }
        },
      );
    },
  );

  let sent_payload = if sentence_canonical {
    sentence_count * 4
  } else {
    sentence_count * dim * 4
  };
  let numeric_end = HEADER_BYTES
    + frequencies.len() * 8
    + model.word_rows.len() * 4
    + model.gram_rows.len() * 4
    + dim * 4
    + model.abtt.components.len() * dim * 4
    + sentence_count * 4
    + sent_payload;
  let padded_numeric = (numeric_end + 7) & !7;
  let offsets_bytes = (word_count + 1) * 8
    + if gram_mode == 0 { (gram_slots + 1) * 8 } else { 0 }
    + (frequencies.len() + 1) * 8;
  let sorted_bytes = word_count * 4 + if gram_mode == 0 { gram_slots * 4 } else { 0 };
  let blob_bytes: usize = word_terms.iter().map(|s| s.len()).sum::<usize>()
    + gram_terms.iter().map(|s| s.len()).sum::<usize>()
    + frequencies.iter().map(|(s, _)| s.len()).sum::<usize>();
  let total_bytes = padded_numeric + offsets_bytes + sorted_bytes + blob_bytes + 16;

  Ok(PreparedModel {
    dim,
    word_count,
    gram_mode,
    gram_slots,
    sentence_canonical,
    sentence_count,
    word_terms,
    gram_terms,
    frequencies,
    word_sorted,
    gram_sorted,
    total_bytes,
  })
}

fn stream_model_to<W: Write>(
  model: &LearnedModel,
  prepared: &PreparedModel<'_>,
  inner: W,
) -> Result<(W, u128), String> {
  let mut hw = HashingWriter::new(inner);
  let mut header = [0u8; HEADER_BYTES];
  header[0..4].copy_from_slice(MAGIC);
  header[4..8].copy_from_slice(&LEARNED_MODEL_VERSION.to_le_bytes());
  header[8..12].copy_from_slice(&(prepared.dim as u32).to_le_bytes());
  header[12..16].copy_from_slice(&(prepared.word_count as u32).to_le_bytes());
  header[16..20].copy_from_slice(&(prepared.gram_mode as u32).to_le_bytes());
  header[20..24].copy_from_slice(&(model.abtt.components.len() as u32).to_le_bytes());
  header[24..28].copy_from_slice(&(prepared.sentence_count as u32).to_le_bytes());
  header[28..32].copy_from_slice(&u32::from(prepared.sentence_canonical).to_le_bytes());
  header[32..40].copy_from_slice(&(prepared.gram_slots as u64).to_le_bytes());
  header[40..48].copy_from_slice(&(prepared.frequencies.len() as u64).to_le_bytes());
  header[48..56].copy_from_slice(&model.usif.a.to_le_bytes());
  hw.write_bytes(&header)?;

  let mut f64_chunk = Vec::with_capacity(8192);
  for chunk in prepared.frequencies.chunks(8192) {
    f64_chunk.clear();
    for &(_, p) in chunk {
      f64_chunk.push(p);
    }
    hw.write_f64_slice(&f64_chunk)?;
  }
  hw.write_f32_slice(&model.word_rows)?;
  hw.write_f32_slice(&model.gram_rows)?;
  hw.write_f32_slice(&model.abtt.mean)?;
  for component in &model.abtt.components {
    hw.write_f32_slice(component)?;
  }
  hw.write_f32_slice(&model.sentence.lambdas)?;
  if prepared.sentence_canonical {
    hw.write_u32_slice(&model.sentence.canonical_indices)?;
  } else {
    for component in &model.sentence.components {
      hw.write_f32_slice(component)?;
    }
  }
  hw.pad_to8()?;

  let mut u64_chunk = Vec::with_capacity(8192);
  let write_offsets = |hw: &mut HashingWriter<W>, terms: &[&str], buf: &mut Vec<u64>| -> Result<(), String> {
    let mut offset = 0u64;
    buf.clear();
    buf.push(offset);
    for term in terms {
      offset += term.len() as u64;
      buf.push(offset);
      if buf.len() == 8192 {
        hw.write_u64_slice(buf)?;
        buf.clear();
      }
    }
    if !buf.is_empty() {
      hw.write_u64_slice(buf)?;
    }
    Ok(())
  };
  write_offsets(&mut hw, &prepared.word_terms, &mut u64_chunk)?;
  if prepared.gram_mode == 0 {
    write_offsets(&mut hw, &prepared.gram_terms, &mut u64_chunk)?;
  }
  {
    let mut offset = 0u64;
    u64_chunk.clear();
    u64_chunk.push(offset);
    for &(term, _) in &prepared.frequencies {
      offset += term.len() as u64;
      u64_chunk.push(offset);
      if u64_chunk.len() == 8192 {
        hw.write_u64_slice(&u64_chunk)?;
        u64_chunk.clear();
      }
    }
    if !u64_chunk.is_empty() {
      hw.write_u64_slice(&u64_chunk)?;
    }
  }
  hw.write_u32_slice(&prepared.word_sorted)?;
  if prepared.gram_mode == 0 {
    hw.write_u32_slice(&prepared.gram_sorted)?;
  }

  let mut blob_buf = Vec::with_capacity(64 * 1024);
  let write_blob = |hw: &mut HashingWriter<W>, bytes: &[u8], buf: &mut Vec<u8>| -> Result<(), String> {
    if buf.len() + bytes.len() > 64 * 1024 {
      if !buf.is_empty() {
        hw.write_bytes(buf)?;
        buf.clear();
      }
      if bytes.len() >= 64 * 1024 {
        return hw.write_bytes(bytes);
      }
    }
    buf.extend_from_slice(bytes);
    Ok(())
  };
  for term in &prepared.word_terms {
    write_blob(&mut hw, term.as_bytes(), &mut blob_buf)?;
  }
  for term in &prepared.gram_terms {
    write_blob(&mut hw, term.as_bytes(), &mut blob_buf)?;
  }
  for &(term, _) in &prepared.frequencies {
    write_blob(&mut hw, term.as_bytes(), &mut blob_buf)?;
  }
  if !blob_buf.is_empty() {
    hw.write_bytes(&blob_buf)?;
  }

  hw.finish_with_checksum()
}

/// Serialize `model` to deterministic VMD1 bytes (checksum trailer included).
pub fn model_to_bytes(model: &LearnedModel) -> Result<Vec<u8>, String> {
  let prepared = prepare_model(model)?;
  let bytes = Vec::with_capacity(prepared.total_bytes);
  let (bytes, _) = stream_model_to(model, &prepared, bytes)?;
  Ok(bytes)
}

/// Atomically persist `model` at `path` (streaming 1 MiB `BufWriter` + incremental
/// `xxh3_128`, tmp + rename). Returns the checksum — the tier's `weights_hash`.
pub fn save_model(model: &LearnedModel, path: &Path) -> Result<u128, String> {
  let prepared = prepare_model(model)?;
  let tmp = path.with_extension("bin.tmp");
  let write_result = (|| -> Result<u128, String> {
    let file =
      std::fs::File::create(&tmp).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
    let writer = BufWriter::with_capacity(1 << 20, file);
    let (mut writer, checksum) = stream_model_to(model, &prepared, writer)?;
    writer
      .flush()
      .map_err(|e| format!("flushing {}: {e}", tmp.display()))?;
    Ok(checksum)
  })();
  let checksum = match write_result {
    Ok(checksum) => checksum,
    Err(err) => {
      let _ = std::fs::remove_file(&tmp);
      return Err(err);
    }
  };
  std::fs::rename(&tmp, path).map_err(|e| format!("committing {}: {e}", path.display()))?;
  Ok(checksum)
}

struct Reader<'a> {
  bytes: &'a [u8],
  offset: usize,
}

impl<'a> Reader<'a> {
  fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
    let slice = self
      .bytes
      .get(self.offset..self.offset + len)
      .ok_or_else(|| format!("model file truncated at offset {}", self.offset))?;
    self.offset += len;
    Ok(slice)
  }

  fn u32(&mut self) -> Result<u32, String> {
    Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "u32")?))
  }

  fn u64(&mut self) -> Result<u64, String> {
    Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "u64")?))
  }

  fn f64(&mut self) -> Result<f64, String> {
    Ok(f64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "f64")?))
  }

  fn f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
    let bytes = self.take(count * 4)?;
    Ok(
      bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect(),
    )
  }

  fn u32_vec(&mut self, count: usize) -> Result<Vec<u32>, String> {
    let bytes = self.take(count * 4)?;
    Ok(
      bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect(),
    )
  }

  fn u64_vec(&mut self, count: usize) -> Result<Vec<u64>, String> {
    let bytes = self.take(count * 8)?;
    Ok(
      bytes
        .chunks_exact(8)
        .map(|chunk| {
          u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
          ])
        })
        .collect(),
    )
  }

  fn f64_vec(&mut self, count: usize) -> Result<Vec<f64>, String> {
    let bytes = self.take(count * 8)?;
    Ok(
      bytes
        .chunks_exact(8)
        .map(|chunk| {
          f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
          ])
        })
        .collect(),
    )
  }

  /// Skip (and verify) the zero padding up to the next 8-byte boundary.
  fn pad_to8(&mut self) -> Result<(), String> {
    let pad = (8 - self.offset % 8) % 8;
    let bytes = self.take(pad)?;
    if bytes.iter().any(|&byte| byte != 0) {
      return Err("nonzero section padding".to_string());
    }
    Ok(())
  }
}

/// Fixed v3 header length: magic + version + five u32 counters + reserved + two u64
/// counts + uSIF a.
const HEADER_BYTES: usize = 56;

/// The v4 header, parsed and sanity-checked — ONE parser shared by the owned loader
/// and the zero-copy view, so the two can never disagree about the layout.
struct Header {
  dim: usize,
  word_count: usize,
  gram_mode: u32,
  abtt_count: usize,
  sentence_count: usize,
  sentence_mode: u32,
  gram_slots: usize,
  freq_count: usize,
  usif_a: f64,
}

fn parse_header(body: &[u8]) -> Result<Header, String> {
  let mut reader = Reader {
    bytes: body,
    offset: 0,
  };
  if reader.take(4)? != MAGIC {
    return Err("bad model magic".to_string());
  }
  let version = reader.u32()?;
  if version != LEARNED_MODEL_VERSION {
    return Err(format!(
      "model version {version} ≠ supported {LEARNED_MODEL_VERSION}"
    ));
  }
  let dim = reader.u32()? as usize;
  let word_count = reader.u32()? as usize;
  let gram_mode = reader.u32()?;
  let abtt_count = reader.u32()? as usize;
  let sentence_count = reader.u32()? as usize;
  let sentence_mode = reader.u32()?;
  let gram_slots = reader.u64()? as usize;
  let freq_count = reader.u64()? as usize;
  let usif_a = reader.f64()?;
  if dim == 0 || !usif_a.is_finite() || usif_a <= 0.0 {
    return Err(format!("degenerate model header (dim {dim}, a {usif_a})"));
  }
  if gram_mode > 1 {
    return Err(format!("unknown gram mode {gram_mode}"));
  }
  if sentence_mode > 1 {
    return Err(format!("unknown sentence mode {sentence_mode}"));
  }
  Ok(Header {
    dim,
    word_count,
    gram_mode,
    abtt_count,
    sentence_count,
    sentence_mode,
    gram_slots,
    freq_count,
    usif_a,
  })
}

/// Load and FULLY validate a v3 model into the OWNED form: magic, version, shapes,
/// padding, sorted-table order, utf8, and the sealed checksum. Every failure is a
/// typed error — a damaged sidecar can only route to the lexical fallback, never
/// produce a partial model. (The query side uses [`ModelView::open`] instead; this
/// materialized form serves training round-trips and tests.)
pub fn load_model(path: &Path) -> Result<(LearnedModel, u128), String> {
  let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
  if bytes.len() < 16 + HEADER_BYTES {
    return Err("model file too short".to_string());
  }
  let body_len = bytes.len() - 16;
  let stored = u128::from_le_bytes(bytes[body_len..].try_into().map_err(|_| "trailer")?);
  let computed = xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]);
  if stored != computed {
    return Err("model checksum mismatch (torn or foreign ann.model.bin)".to_string());
  }
  let body = &bytes[..body_len];
  let header = parse_header(body)?;
  let dim = header.dim;
  let exact = header.gram_mode == 0;
  let mut reader = Reader {
    bytes: body,
    offset: HEADER_BYTES,
  };
  let freq_values = reader.f64_vec(header.freq_count)?;
  let cells = |rows: usize| -> Result<usize, String> {
    rows
      .checked_mul(dim)
      .ok_or_else(|| "model section size overflow".to_string())
  };
  let word_rows = reader.f32_vec(cells(header.word_count)?)?;
  let gram_rows = reader.f32_vec(cells(header.gram_slots)?)?;
  let mean = reader.f32_vec(dim)?;
  let mut components = Vec::with_capacity(header.abtt_count);
  for _ in 0..header.abtt_count {
    components.push(reader.f32_vec(dim)?);
  }
  let lambdas = reader.f32_vec(header.sentence_count)?;
  let (sentence_vectors, canonical_indices) = if header.sentence_mode == 1 {
    let indices = reader.u32_vec(header.sentence_count)?;
    if indices.iter().any(|&idx| (idx as usize) >= dim) {
      return Err("sentence canonical index out of range".to_string());
    }
    (Vec::new(), indices)
  } else {
    let mut vecs = Vec::with_capacity(header.sentence_count);
    for _ in 0..header.sentence_count {
      vecs.push(reader.f32_vec(dim)?);
    }
    (vecs, Vec::new())
  };
  reader.pad_to8()?;
  let word_offsets = reader.u64_vec(header.word_count + 1)?;
  let gram_offsets = if exact {
    reader.u64_vec(header.gram_slots + 1)?
  } else {
    Vec::new()
  };
  let freq_offsets = reader.u64_vec(header.freq_count + 1)?;
  let word_sorted = reader.u32_vec(header.word_count)?;
  let gram_sorted = if exact {
    reader.u32_vec(header.gram_slots)?
  } else {
    Vec::new()
  };
  let read_terms = |reader: &mut Reader, offsets: &[u64]| -> Result<Vec<String>, String> {
    let total = offsets.last().copied().unwrap_or(0) as usize;
    let blob = reader.take(total)?;
    let mut terms = Vec::with_capacity(offsets.len().saturating_sub(1));
    for window in offsets.windows(2) {
      let (start, end) = (window[0] as usize, window[1] as usize);
      if end < start || end > total {
        return Err("term offsets not monotone".to_string());
      }
      terms.push(
        String::from_utf8(blob[start..end].to_vec())
          .map_err(|_| "invalid utf8 in model string".to_string())?,
      );
    }
    Ok(terms)
  };
  let word_terms = read_terms(&mut reader, &word_offsets)?;
  let gram_terms = read_terms(&mut reader, &gram_offsets)?;
  let freq_terms = read_terms(&mut reader, &freq_offsets)?;
  if reader.offset != body_len {
    return Err(format!(
      "model file has {} trailing bytes before the checksum",
      body_len - reader.offset
    ));
  }
  // The sorted permutations must actually sort their terms (writer-bug insurance —
  // the mapped view binary-searches them blind).
  let check_sorted = |terms: &[String], order: &[u32]| -> Result<(), String> {
    if order.len() != terms.len() {
      return Err("sorted table length mismatch".to_string());
    }
    for window in order.windows(2) {
      let (a, b) = (window[0] as usize, window[1] as usize);
      if terms
        .get(a)
        .zip(terms.get(b))
        .is_none_or(|(x, y)| x.as_bytes() >= y.as_bytes())
      {
        return Err("sorted table out of order".to_string());
      }
    }
    if terms.len() == 1 && order.first().copied() != Some(0) {
      return Err("sorted table out of range".to_string());
    }
    Ok(())
  };
  check_sorted(&word_terms, &word_sorted)?;
  check_sorted(&gram_terms, &gram_sorted)?;
  for window in freq_terms.windows(2) {
    if window[0].as_bytes() >= window[1].as_bytes() {
      return Err("frequency terms not sorted".to_string());
    }
  }

  let gram_table = if exact {
    let mut map = FxMap::with_capacity_and_hasher(header.gram_slots, Default::default());
    for (slot, gram) in gram_terms.into_iter().enumerate() {
      if map.insert(gram, slot as u32).is_some() {
        return Err(format!("duplicate gram term at slot {slot}"));
      }
    }
    GramTable::Exact(map)
  } else {
    GramTable::Bucketed(header.gram_slots)
  };
  let mut frequencies = FxMap::with_capacity_and_hasher(header.freq_count, Default::default());
  for (term, probability) in freq_terms.into_iter().zip(freq_values) {
    if !(probability.is_finite() && probability >= 0.0) {
      return Err(format!("degenerate frequency for {term:?}: {probability}"));
    }
    frequencies.insert(term, probability);
  }
  let mut word_ids = FxMap::with_capacity_and_hasher(word_terms.len(), Default::default());
  for (id, term) in word_terms.iter().enumerate() {
    word_ids.insert(term.clone(), id as u32);
  }
  if word_ids.len() != word_terms.len() {
    return Err("duplicate word terms in model".to_string());
  }
  Ok((
    LearnedModel {
      dim,
      word_terms,
      word_ids,
      word_rows,
      gram_table,
      gram_rows,
      frequencies,
      usif: UsifWeighting { a: header.usif_a },
      abtt: Abtt { mean, components },
      sentence: SentenceComponents {
        lambdas,
        components: sentence_vectors,
        canonical_indices,
      },
    },
    stored,
  ))
}

use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

use vorpal_mem::{
  AccessPattern, CorpusProbe, Hotness, MappedStore, PodColumn, ResourcePolicy, StoreKind,
};

use crate::learned::model::{
  TokenLexicon, embed_text_via, embed_tokens_via, embed_weighted_tokens_via, fnv1a64,
};

/// Full `xxh3_128` verification threshold for [`ModelView::open`]: files at or below
/// 4 MiB hash in <0.3 ms (keeping eager byte-level tamper detection for small corpora
/// and unit tests), while large models (`> 4 MiB`, up to 1+ GiB on kernel scale) validate
/// header, alignment, section bounds/tiling, metadata, and trailer in O(1) without
/// faulting gigabytes of cold `gram_rows` pages into RSS. Call [`ModelView::open_verified`]
/// or [`ModelView::verify_checksum`] when explicit full-file hashing is required.
const EAGER_CHECKSUM_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Lock-free direct-mapped lookup cache size (4096 × 8 B = 32 KB, lazily allocated on first
/// lookup). Packs `(word_row: u32, freq_idx: u32)` into one `AtomicU64`; every hit verifies
/// exact term bytes against the immutable mmap (zero collision risk, zero mutex contention).
const TOKEN_CACHE_SLOTS: usize = 4096;
const TOKEN_CACHE_EMPTY: u64 = u64::MAX;
const NO_WORD_ROW: u32 = u32::MAX;

/// Zero-copy view over a persisted v4 model: bulk tables (word/gram rows, frequency
/// values, offset + permutation tables) are typed casts into ONE read-only mapping —
/// pages fault in lazily as queries touch them — and only the tiny post-processing
/// sections (ABTT, sentence PCs, uSIF a) materialize (a few KB). Lookups use a single
/// combined `word_row_and_freq` path backed by a lock-free verified slot cache and
/// order-bounded binary search over mapped term bytes. The view runs the SAME generic
/// pipeline as the owned model ([`crate::learned::model::TokenLexicon`]), so mapped and
/// owned embeddings are bit-identical — pinned by test.
pub struct ModelView {
  store: Arc<MappedStore>,
  dim: usize,
  word_count: usize,
  gram_slots: usize,
  freq_count: usize,
  /// `Some(buckets)` when the gram table is hash-bucketed (no strings on disk).
  bucketed_slots: Option<usize>,
  freq_values: PodColumn<f64>,
  word_rows: PodColumn<f32>,
  gram_rows: PodColumn<f32>,
  word_offsets: PodColumn<u64>,
  gram_offsets: Option<PodColumn<u64>>,
  freq_offsets: PodColumn<u64>,
  word_sorted: PodColumn<u32>,
  gram_sorted: Option<PodColumn<u32>>,
  word_blob: (usize, usize),
  gram_blob: (usize, usize),
  freq_blob: (usize, usize),
  usif: UsifWeighting,
  abtt: Abtt,
  sentence: SentenceComponents,
  /// Lazily allocated 32 KB lock-free `(word_row, freq_idx)` slot cache.
  token_cache: OnceLock<Box<[AtomicU64]>>,
}

impl ModelView {
  /// Map and validate a persisted v4 model file.
  /// - For files `<= 4 MiB`: runs full `xxh3_128` verification + full offset monotonicity
  ///   check (<0.3 ms).
  /// - For files `> 4 MiB` (e.g. 1+ GiB kernel models): validates header magic/version/
  ///   parameters, section alignment/bounds/zero-padding, offset endpoints & exact file
  ///   tiling, post-processing metadata, and trailer in O(1) WITHOUT faulting the cold
  ///   `gram_rows` / `word_rows` pages into RSS. Use [`Self::open_verified`] when an
  ///   explicit full-body `xxh3_128` verification pass is wanted regardless of file size.
  pub fn open(path: &Path) -> Result<(ModelView, u128), String> {
    Self::open_inner(path, false)
  }

  /// Like [`Self::open`], but ALWAYS verifies the full-body `xxh3_128` checksum and full
  /// offset-table monotonicity regardless of file size.
  pub fn open_verified(path: &Path) -> Result<(ModelView, u128), String> {
    Self::open_inner(path, true)
  }

  /// Explicitly hash the entire mapped body and verify it matches the 16-byte `xxh3_128`
  /// trailer (streaming across mapped pages — call only when full verification is needed).
  pub fn verify_checksum(&self) -> Result<u128, String> {
    let bytes = self.store.as_bytes();
    if bytes.len() < 16 + HEADER_BYTES {
      return Err("model file too short".to_string());
    }
    let body_len = bytes.len() - 16;
    let stored = u128::from_le_bytes(bytes[body_len..].try_into().map_err(|_| "trailer")?);
    let computed = xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]);
    if stored != computed {
      return Err("model checksum mismatch (torn or foreign ann.model.bin)".to_string());
    }
    Ok(stored)
  }

  fn open_inner(path: &Path, force_verify: bool) -> Result<(ModelView, u128), String> {
    let store = Arc::new(
      MappedStore::map_file(
        path,
        StoreKind::VectorsFull,
        AccessPattern::Random,
        Hotness::Hot,
        &ResourcePolicy::probe(CorpusProbe::new(0, 0)),
      )
      .map_err(|e| format!("mapping {}: {e}", path.display()))?,
    );
    let bytes = store.as_bytes();
    if bytes.len() < 16 + HEADER_BYTES {
      return Err("model file too short".to_string());
    }
    let body_len = bytes.len() - 16;
    let stored = u128::from_le_bytes(bytes[body_len..].try_into().map_err(|_| "trailer")?);
    let full_verify = force_verify || bytes.len() <= EAGER_CHECKSUM_MAX_BYTES;
    if full_verify {
      let computed = xxhash_rust::xxh3::xxh3_128(&bytes[..body_len]);
      if stored != computed {
        return Err("model checksum mismatch (torn or foreign ann.model.bin)".to_string());
      }
    }
    let header = parse_header(&bytes[..body_len])?;
    let dim = header.dim;
    let exact = header.gram_mode == 0;

    // Section walk — mirrors the writer exactly; the tiling equality at the end
    // seals the agreement. Checked arithmetic throughout.
    let overflow = || "model section size overflow".to_string();
    let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(overflow);
    let add = |a: usize, b: usize| a.checked_add(b).ok_or_else(overflow);
    let freq_values_at = HEADER_BYTES;
    let word_rows_at = add(freq_values_at, mul(header.freq_count, 8)?)?;
    let gram_rows_at = add(word_rows_at, mul(mul(header.word_count, dim)?, 4)?)?;
    let abtt_mean_at = add(gram_rows_at, mul(mul(header.gram_slots, dim)?, 4)?)?;
    let abtt_comp_at = add(abtt_mean_at, mul(dim, 4)?)?;
    let lambdas_at = add(abtt_comp_at, mul(mul(header.abtt_count, dim)?, 4)?)?;
    let sent_comp_at = add(lambdas_at, mul(header.sentence_count, 4)?)?;
    let sent_payload_bytes = if header.sentence_mode == 1 {
      mul(header.sentence_count, 4)?
    } else {
      mul(mul(header.sentence_count, dim)?, 4)?
    };
    let pad_at = add(sent_comp_at, sent_payload_bytes)?;
    let word_offsets_at = add(pad_at, (8 - pad_at % 8) % 8)?;
    let gram_offsets_at = add(word_offsets_at, mul(header.word_count + 1, 8)?)?;
    let freq_offsets_at = add(
      gram_offsets_at,
      if exact {
        mul(header.gram_slots + 1, 8)?
      } else {
        0
      },
    )?;
    let word_sorted_at = add(freq_offsets_at, mul(header.freq_count + 1, 8)?)?;
    let gram_sorted_at = add(word_sorted_at, mul(header.word_count, 4)?)?;
    let blobs_at = add(
      gram_sorted_at,
      if exact { mul(header.gram_slots, 4)? } else { 0 },
    )?;
    if blobs_at > body_len {
      return Err("model sections exceed the file".to_string());
    }
    if bytes
      .get(pad_at..word_offsets_at)
      .is_none_or(|pad| pad.iter().any(|&byte| byte != 0))
    {
      return Err("nonzero section padding".to_string());
    }
    let column_f64 = |offset: usize, count: usize| -> Result<PodColumn<f64>, String> {
      PodColumn::from_mapped_le::<8>(&store, offset, count * 8, f64::from_le_bytes)
        .map_err(|e| format!("model section: {e}"))
    };
    let column_f32 = |offset: usize, count: usize| -> Result<PodColumn<f32>, String> {
      PodColumn::from_mapped_le::<4>(&store, offset, count * 4, f32::from_le_bytes)
        .map_err(|e| format!("model section: {e}"))
    };
    let column_u64 = |offset: usize, count: usize| -> Result<PodColumn<u64>, String> {
      PodColumn::from_mapped_le::<8>(&store, offset, count * 8, u64::from_le_bytes)
        .map_err(|e| format!("model section: {e}"))
    };
    let column_u32 = |offset: usize, count: usize| -> Result<PodColumn<u32>, String> {
      PodColumn::from_mapped_le::<4>(&store, offset, count * 4, u32::from_le_bytes)
        .map_err(|e| format!("model section: {e}"))
    };
    let freq_values = column_f64(freq_values_at, header.freq_count)?;
    let word_rows = column_f32(word_rows_at, mul(header.word_count, dim)?)?;
    let gram_rows = column_f32(gram_rows_at, mul(header.gram_slots, dim)?)?;
    let word_offsets = column_u64(word_offsets_at, header.word_count + 1)?;
    let gram_offsets = if exact {
      Some(column_u64(gram_offsets_at, header.gram_slots + 1)?)
    } else {
      None
    };
    let freq_offsets = column_u64(freq_offsets_at, header.freq_count + 1)?;
    let word_sorted = column_u32(word_sorted_at, header.word_count)?;
    let gram_sorted = if exact {
      Some(column_u32(gram_sorted_at, header.gram_slots)?)
    } else {
      None
    };
    // Small/verified opens check every offset monotonically; large lazy opens check
    // endpoints (first == 0, last <= body_len) in O(1) without faulting multi-MB offset
    // tables (`term_bytes` bounds-checks every individual access).
    let bounded = |offsets: &PodColumn<u64>| -> Result<usize, String> {
      if full_verify {
        let mut previous = 0u64;
        for (index, &offset) in offsets.iter().enumerate() {
          if index == 0 && offset != 0 {
            return Err("offset table must start at 0".to_string());
          }
          if offset < previous {
            return Err("term offsets not monotone".to_string());
          }
          previous = offset;
        }
        usize::try_from(previous).map_err(|_| overflow())
      } else {
        if offsets.first().copied() != Some(0) {
          return Err("offset table must start at 0".to_string());
        }
        let last = offsets.last().copied().ok_or("empty offset table")?;
        usize::try_from(last).map_err(|_| overflow())
      }
    };
    let word_blob_len = bounded(&word_offsets)?;
    let gram_blob_len = match &gram_offsets {
      Some(offsets) => bounded(offsets)?,
      None => 0,
    };
    let freq_blob_len = bounded(&freq_offsets)?;
    let word_blob = (blobs_at, word_blob_len);
    let gram_blob = (add(blobs_at, word_blob_len)?, gram_blob_len);
    let freq_blob = (add(gram_blob.0, gram_blob_len)?, freq_blob_len);
    if add(freq_blob.0, freq_blob_len)? != body_len {
      return Err("model sections do not tile the file".to_string());
    }
    // The tiny post-processing sections materialize (a few KB at the D2 clamp).
    let f32s = |start: usize, count: usize| -> Vec<f32> {
      bytes[start..start + count * 4]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
    };
    let mean = f32s(abtt_mean_at, dim);
    let mut components = Vec::with_capacity(header.abtt_count);
    for index in 0..header.abtt_count {
      components.push(f32s(abtt_comp_at + index * dim * 4, dim));
    }
    let lambdas = f32s(lambdas_at, header.sentence_count);
    let (sentence_vectors, canonical_indices) = if header.sentence_mode == 1 {
      let indices: Vec<u32> = bytes[sent_comp_at..sent_comp_at + header.sentence_count * 4]
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
      if indices.iter().any(|&idx| (idx as usize) >= dim) {
        return Err("sentence canonical index out of range".to_string());
      }
      (Vec::new(), indices)
    } else {
      let mut vecs = Vec::with_capacity(header.sentence_count);
      for index in 0..header.sentence_count {
        vecs.push(f32s(sent_comp_at + index * dim * 4, dim));
      }
      (vecs, Vec::new())
    };
    Ok((
      ModelView {
        store: store.clone(),
        dim,
        word_count: header.word_count,
        gram_slots: header.gram_slots,
        freq_count: header.freq_count,
        bucketed_slots: (!exact).then_some(header.gram_slots),
        freq_values,
        word_rows,
        gram_rows,
        word_offsets,
        gram_offsets,
        freq_offsets,
        word_sorted,
        gram_sorted,
        word_blob,
        gram_blob,
        freq_blob,
        usif: UsifWeighting { a: header.usif_a },
        abtt: Abtt { mean, components },
        sentence: SentenceComponents {
          lambdas,
          components: sentence_vectors,
          canonical_indices,
        },
        token_cache: OnceLock::new(),
      },
      stored,
    ))
  }

  pub fn dim(&self) -> usize {
    self.dim
  }

  /// Embed arbitrary text through the ONE generic pipeline — bit-identical to the
  /// owned model's [`LearnedModel::embed_text`].
  pub fn embed_text(&self, text: &str, out: &mut [f32]) {
    embed_text_via(self, text, out);
  }

  /// Embed pre-tokenized words directly without re-tokenizing or allocating a `Vec<String>`.
  /// Uses the single-lookup `word_row_and_freq` path and stack scratch buffers (`dim <= 256`).
  pub fn embed_tokens_into<S: AsRef<str>>(&self, tokens: &[S], out: &mut [f32]) {
    embed_tokens_via(self, tokens, out);
  }

  /// Embed field-weighted `(token, weight)` pairs — bit-identical to [`LearnedModel`].
  pub fn embed_weighted_tokens_into<S: AsRef<str>>(&self, weighted: &[(S, f32)], out: &mut [f32]) {
    embed_weighted_tokens_via(self, weighted, out);
  }

  fn cache_slots(&self) -> &[AtomicU64] {
    self.token_cache.get_or_init(|| {
      (0..TOKEN_CACHE_SLOTS)
        .map(|_| AtomicU64::new(TOKEN_CACHE_EMPTY))
        .collect::<Vec<_>>()
        .into_boxed_slice()
    })
  }

  fn term_bytes(&self, blob: (usize, usize), offsets: &PodColumn<u64>, index: usize) -> Option<&[u8]> {
    let start = *offsets.get(index)? as usize;
    let end = *offsets.get(index + 1)? as usize;
    if end < start || end > blob.1 {
      return None;
    }
    self.store.as_bytes().get(blob.0 + start..blob.0 + end)
  }

  /// Binary search over a term table range `[low, high)`: `order` present = permuted
  /// (word/gram terms stay in row/slot order), absent = stored sorted (frequencies).
  /// Returns the ROW/SLOT index of the match.
  fn search_sorted_range(
    &self,
    blob: (usize, usize),
    offsets: &PodColumn<u64>,
    order: Option<&PodColumn<u32>>,
    mut low: usize,
    mut high: usize,
    needle: &[u8],
  ) -> Option<u32> {
    while low < high {
      let mid = low + (high - low) / 2;
      let index = match order {
        Some(order) => *order.get(mid)? as usize,
        None => mid,
      };
      match self.term_bytes(blob, offsets, index)?.cmp(needle) {
        Ordering::Less => low = mid + 1,
        Ordering::Greater => high = mid,
        Ordering::Equal => return Some(index as u32),
      }
    }
    None
  }

  fn search_sorted(
    &self,
    blob: (usize, usize),
    offsets: &PodColumn<u64>,
    order: Option<&PodColumn<u32>>,
    count: usize,
    needle: &[u8],
  ) -> Option<u32> {
    self.search_sorted_range(blob, offsets, order, 0, count, needle)
  }

  /// Single-lookup combined `(word_row, frequency)` accessor:
  /// 1. Checks the 32 KB lock-free direct-mapped cache (verified against raw mmap term
  ///    bytes — zero hash-collision risk, zero binary searches on warm/repeated tokens).
  /// 2. On miss, searches the contiguous sorted `freq_terms` table ONCE:
  ///    - Unseen OOV tokens miss immediately -> `(None, 0.0)` with ZERO `word_sorted` search.
  ///    - Known tokens get `freq = freq_values[f_rank]` and search `word_sorted` ONLY inside
  ///      the exact order-preserving window `[w_lo, w_hi)` (which collapses to a single O(1)
  ///      check when `word_count == freq_count`), then populate the lock-free cache slot.
  pub fn word_row_and_freq(&self, token: &str) -> (Option<&[f32]>, f64) {
    if self.freq_count == 0 || self.word_count > self.freq_count {
      return (TokenLexicon::word_row(self, token), TokenLexicon::frequency(self, token));
    }
    let needle = token.as_bytes();
    let slot_idx = (fnv1a64(token) as usize) & (TOKEN_CACHE_SLOTS - 1);
    let cache = self.cache_slots();
    let packed = cache[slot_idx].load(AtomicOrdering::Relaxed);
    if packed != TOKEN_CACHE_EMPTY {
      let row_idx = packed as u32;
      let freq_idx = (packed >> 32) as u32;
      if row_idx != NO_WORD_ROW {
        if self.term_bytes(self.word_blob, &self.word_offsets, row_idx as usize) == Some(needle) {
          let row = self
            .word_rows
            .get(row_idx as usize * self.dim..(row_idx as usize + 1) * self.dim);
          let freq = self.freq_values.get(freq_idx as usize).copied().unwrap_or(0.0);
          return (row, freq);
        }
      } else if self.term_bytes(self.freq_blob, &self.freq_offsets, freq_idx as usize)
        == Some(needle)
      {
        let freq = self.freq_values.get(freq_idx as usize).copied().unwrap_or(0.0);
        return (None, freq);
      }
    }

    // Search the contiguous sorted frequency table first: unseen OOV tokens exit in ONE
    // binary search without touching random pages in `word_sorted`/`word_offsets`/`word_blob`.
    let Some(freq_idx) = self.search_sorted(
      self.freq_blob,
      &self.freq_offsets,
      None,
      self.freq_count,
      needle,
    ) else {
      return (None, 0.0);
    };
    let f_rank = freq_idx as usize;
    let freq = self.freq_values.get(f_rank).copied().unwrap_or(0.0);
    if self.word_count == 0 {
      if freq_idx < NO_WORD_ROW {
        let entry = (NO_WORD_ROW as u64) | ((freq_idx as u64) << 32);
        cache[slot_idx].store(entry, AtomicOrdering::Relaxed);
      }
      return (None, freq);
    }

    // Because `word_terms ⊆ freq_terms` and both are strictly ascending by raw UTF-8 bytes,
    // `w_rank` must lie in `[word_count - (freq_count - f_rank), min(f_rank + 1, word_count))`.
    // When `word_count == freq_count`, this window has length 1 (zero binary search steps!).
    let w_lo = self.word_count.saturating_sub(self.freq_count - f_rank);
    let w_hi = (f_rank + 1).min(self.word_count);
    let row_opt = self.search_sorted_range(
      self.word_blob,
      &self.word_offsets,
      Some(&self.word_sorted),
      w_lo,
      w_hi,
      needle,
    );
    if freq_idx < NO_WORD_ROW {
      let stored_row = row_opt.filter(|&r| r < NO_WORD_ROW).unwrap_or(NO_WORD_ROW);
      let entry = (stored_row as u64) | ((freq_idx as u64) << 32);
      cache[slot_idx].store(entry, AtomicOrdering::Relaxed);
    }
    let row = row_opt.and_then(|r| {
      let r = r as usize;
      self.word_rows.get(r * self.dim..(r + 1) * self.dim)
    });
    (row, freq)
  }
}

impl TokenLexicon for ModelView {
  fn dim(&self) -> usize {
    self.dim
  }
  fn word_row(&self, token: &str) -> Option<&[f32]> {
    let row = self.search_sorted(
      self.word_blob,
      &self.word_offsets,
      Some(&self.word_sorted),
      self.word_count,
      token.as_bytes(),
    )? as usize;
    self.word_rows.get(row * self.dim..(row + 1) * self.dim)
  }
  fn word_row_and_freq(&self, token: &str) -> (Option<&[f32]>, f64) {
    ModelView::word_row_and_freq(self, token)
  }
  fn gram_slot(&self, gram: &str) -> Option<u32> {
    if let Some(buckets) = self.bucketed_slots {
      // The SAME bucketing formula the owned table uses — one source.
      return GramTable::Bucketed(buckets).slot(gram);
    }
    self.search_sorted(
      self.gram_blob,
      self.gram_offsets.as_ref()?,
      self.gram_sorted.as_ref(),
      self.gram_slots,
      gram.as_bytes(),
    )
  }
  fn gram_row(&self, slot: u32) -> Option<&[f32]> {
    let start = slot as usize * self.dim;
    self.gram_rows.get(start..start + self.dim)
  }
  fn frequency(&self, token: &str) -> f64 {
    self
      .search_sorted(
        self.freq_blob,
        &self.freq_offsets,
        None,
        self.freq_count,
        token.as_bytes(),
      )
      .and_then(|index| self.freq_values.get(index as usize).copied())
      .unwrap_or(0.0)
  }
  fn usif(&self) -> &UsifWeighting {
    &self.usif
  }
  fn abtt(&self) -> &Abtt {
    &self.abtt
  }
  fn sentence(&self) -> &SentenceComponents {
    &self.sentence
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::learned::model::{TrainResources, tests_support};

  /// Per-test scratch: cargo runs tests concurrently, so a shared directory would let
  /// one test's cleanup race another's training.
  fn trained(tag: &str) -> LearnedModel {
    let resources = TrainResources {
      scratch_dir: {
        let dir =
          std::env::temp_dir().join(format!("vorpal-persist-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
      },
      page_bytes: 4096,
      progress: |_| {},
      arena_chunk_bytes: 64 * 1024,
    };
    let (model, _) = LearnedModel::train(&tests_support::corpus, 42, &resources).unwrap();
    let _ = std::fs::remove_dir_all(&resources.scratch_dir);
    model
  }

  #[test]
  fn round_trip_preserves_embeddings_bitwise_and_bytes_are_deterministic() {
    let model = trained("round-trip");
    let bytes_a = model_to_bytes(&model).unwrap();
    let bytes_b = model_to_bytes(&model).unwrap();
    assert_eq!(bytes_a, bytes_b, "serialization must be byte-deterministic");

    let path = std::env::temp_dir().join(format!("vorpal-vmd1-{}.bin", std::process::id()));
    let checksum = save_model(&model, &path).unwrap();
    assert_eq!(
      std::fs::read(&path).unwrap(),
      bytes_a,
      "streaming save_model must match model_to_bytes byte-for-byte"
    );
    let (loaded, stored) = load_model(&path).unwrap();
    assert_eq!(checksum, stored);
    assert_eq!(loaded.dim, model.dim);

    for text in ["socket buffer", "grammar", "sockets oov compose", ""] {
      let mut original = vec![0.0f32; model.dim];
      let mut reloaded = vec![0.0f32; model.dim];
      model.embed_text(text, &mut original);
      loaded.embed_text(text, &mut reloaded);
      assert_eq!(
        original.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        reloaded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "embedding drifted after round trip for {text:?}"
      );
    }
    let _ = std::fs::remove_file(&path);
  }

  #[test]
  fn mapped_view_embeds_bit_identically_to_the_owned_model() {
    let model = trained("view-parity");
    let dir = std::env::temp_dir().join(format!("vorpal-persist-view-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ann.model.bin");
    let saved = save_model(&model, &path).unwrap();
    let (view, opened) = ModelView::open(&path).unwrap();
    assert_eq!(saved, opened, "open must return the sealed checksum");
    assert_eq!(view.dim(), model.dim);
    // In-vocab, OOV (gram composition), empty, multi-token — every path through the
    // shared pipeline must produce the SAME BITS from the mapped view.
    for text in [
      "socket buffer alloc",
      "wholly_unknown_zzqv token",
      "",
      "packet recv socket close",
      "socket",
    ] {
      let mut owned = vec![0.0f32; model.dim];
      let mut mapped = vec![0.0f32; model.dim];
      model.embed_text(text, &mut owned);
      view.embed_text(text, &mut mapped);
      assert_eq!(
        owned.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        mapped.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "mapped view diverged on {text:?}"
      );
    }
    // A flipped byte anywhere in the body must refuse the mapped open too.
    let mut tampered = std::fs::read(&path).unwrap();
    let middle = tampered.len() / 2;
    tampered[middle] ^= 0x01;
    std::fs::write(&path, &tampered).unwrap();
    match ModelView::open(&path) {
      Err(error) => assert!(error.contains("checksum"), "{error}"),
      Ok(_) => panic!("tampered model must not open"),
    }
    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn corruption_and_truncation_are_typed_errors() {
    let model = trained("corruption");
    let path = std::env::temp_dir().join(format!("vorpal-vmd1-bad-{}.bin", std::process::id()));
    save_model(&model, &path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();

    // Flip one payload byte → checksum mismatch.
    bytes[40] ^= 0x01;
    std::fs::write(&path, &bytes).unwrap();
    match load_model(&path) {
      Err(error) => assert!(error.contains("checksum"), "{error}"),
      Ok(_) => panic!("a corrupted model file must never load"),
    }

    // Truncate → typed error, never a partial model.
    bytes[40] ^= 0x01;
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(load_model(&path).is_err());

    // Wrong magic.
    let mut wrong = bytes.clone();
    wrong[0] = b'X';
    std::fs::write(&path, &wrong).unwrap();
    assert!(load_model(&path).is_err());
    let _ = std::fs::remove_file(&path);
  }

  #[test]
  fn word_row_and_freq_and_embed_tokens_match_owned_and_are_thread_safe() {
    use rayon::prelude::*;

    let model = trained("single-lookup");
    let path = std::env::temp_dir().join(format!("vorpal-vmd1-lookup-{}.bin", std::process::id()));
    save_model(&model, &path).unwrap();
    let (view, _) = ModelView::open(&path).unwrap();

    // Check every in-vocab word, every frequency-table word, and several unseen OOV tokens
    // across BOTH cold miss and warm cache hit + parallel threads!
    let mut tokens: Vec<String> = model.frequencies.keys().cloned().collect();
    tokens.sort();
    tokens.push("unseen_oov_xyzzy".to_string());
    tokens.push("another_missing_sym".to_string());

    let check_all = || {
      for tok in &tokens {
        let (row_fast, freq_fast) = view.word_row_and_freq(tok);
        let row_ref = model.word_row(tok);
        let freq_ref = model.frequency(tok);
        assert_eq!(row_fast.is_some(), row_ref.is_some(), "word_row mismatch on {tok:?}");
        if let (Some(a), Some(b)) = (row_fast, row_ref) {
          assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
          );
        }
        assert_eq!(freq_fast.to_bits(), freq_ref.to_bits(), "freq mismatch on {tok:?}");
      }
    };
    check_all(); // cold misses -> fills cache
    check_all(); // warm hits -> verifies cache

    // Concurrent lookups on shared `&ModelView` must agree bit-for-bit.
    tokens.par_iter().for_each(|tok| {
      let (row_fast, freq_fast) = view.word_row_and_freq(tok);
      assert_eq!(freq_fast.to_bits(), model.frequency(tok).to_bits());
      assert_eq!(row_fast.is_some(), model.word_row(tok).is_some());
    });

    // `embed_tokens_into` matches `embed_text` bit-for-bit (including OOV + repeated tokens).
    for text in [
      "socket buffer socket alloc",
      "wholly_unknown_zzqv socket wholly_unknown_zzqv",
      "",
      "packet recv close",
    ] {
      let words = crate::learned::subword::SubwordTokenizer::words(text);
      let borrowed: Vec<&str> = words.iter().map(String::as_str).collect();
      let mut via_text = vec![0.0f32; model.dim];
      let mut via_tokens = vec![0.0f32; model.dim];
      let mut via_owned = vec![0.0f32; model.dim];
      view.embed_text(text, &mut via_text);
      view.embed_tokens_into(&borrowed, &mut via_tokens);
      model.embed_tokens_into(&borrowed, &mut via_owned);
      assert_eq!(
        via_text.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        via_tokens.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
      );
      assert_eq!(
        via_owned.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        via_tokens.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
      );
    }
    let _ = std::fs::remove_file(&path);
  }

  #[test]
  fn large_model_uses_lazy_structural_open_and_open_verified_catches_body_tamper() {
    let mut model = trained("large-lazy");
    // Expand bucketed `gram_rows` so the serialized file exceeds `EAGER_CHECKSUM_MAX_BYTES`
    // (4 MiB) — exercising the lazy O(1) structural validation path without full-body hashing.
    let big_slots = (EAGER_CHECKSUM_MAX_BYTES / (model.dim * 4)) + 4096;
    model.gram_table = GramTable::Bucketed(big_slots);
    model.gram_rows = (0..big_slots * model.dim)
      .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
      .collect();

    let path = std::env::temp_dir().join(format!("vorpal-vmd1-large-{}.bin", std::process::id()));
    let saved = save_model(&model, &path).unwrap();
    assert!(
      std::fs::metadata(&path).unwrap().len() as usize > EAGER_CHECKSUM_MAX_BYTES,
      "synthetic large model must exceed eager checksum threshold"
    );

    // Lazy `open()` succeeds, returns sealed trailer checksum, and embeds bit-identically.
    let (view, opened) = ModelView::open(&path).unwrap();
    assert_eq!(saved, opened);
    assert_eq!(view.verify_checksum().unwrap(), saved);
    let mut a = vec![0.0f32; model.dim];
    let mut b = vec![0.0f32; model.dim];
    model.embed_text("socket wholly_unknown_zzqv buffer", &mut a);
    view.embed_text("socket wholly_unknown_zzqv buffer", &mut b);
    assert_eq!(
      a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Explicit `open_verified()` succeeds on untampered large file.
    let (_, verified) = ModelView::open_verified(&path).unwrap();
    assert_eq!(saved, verified);

    // Truncated large file is rejected immediately by lazy structural tiling check.
    let raw = std::fs::read(&path).unwrap();
    let trunc_path =
      std::env::temp_dir().join(format!("vorpal-vmd1-large-trunc-{}.bin", std::process::id()));
    std::fs::write(&trunc_path, &raw[..raw.len() - 1024]).unwrap();
    assert!(ModelView::open(&trunc_path).is_err(), "truncated large model must fail open()");
    let _ = std::fs::remove_file(&trunc_path);

    // Flipping a byte inside the bulk `gram_rows` body is caught by `open_verified()` AND
    // `verify_checksum()`.
    let mut tampered = raw;
    let body_mid = tampered.len() / 2;
    tampered[body_mid] ^= 0x01;
    std::fs::write(&path, &tampered).unwrap();
    let (lazy_view, _) = ModelView::open(&path).expect("lazy open skips bulk body hash");
    match lazy_view.verify_checksum() {
      Err(err) => assert!(err.contains("checksum"), "{err}"),
      Ok(_) => panic!("verify_checksum must catch body tamper"),
    }
    match ModelView::open_verified(&path) {
      Err(err) => assert!(err.contains("checksum"), "{err}"),
      Ok(_) => panic!("open_verified must catch body tamper"),
    }
    let _ = std::fs::remove_file(&path);
  }
}
