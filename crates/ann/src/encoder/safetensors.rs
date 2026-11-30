//! Strict safetensors loader for the vendored encoder weights (F32 or F16, one
//! dtype per file), plus the deterministic f32→f16 converter the installer uses.
//!
//! Layout: 8-byte LE header length, JSON tensor table, then the data region.
//! Validation is total and typed — every span must sit inside the data region
//! with `product(shape) × dtype size` bytes and dtype-aligned starts; a file
//! mixing dtypes (which the installer never writes) is refused. BOTH F32 and F16
//! files stay ZERO-COPY mmap'd (`StoreKind::VectorsFull`): quantized paths
//! (`GemmPath::Int8`, `Int4`, `Mixed48`, `Tmac`) decode only the tiny norm /
//! token_type vectors (~150 KB) and the handful of batch token embedding rows
//! on demand straight from the F16 mmap — NEVER allocating the 548 MB F32 arena!
//! A full F32 arena is materialized lazily ONLY if a caller explicitly requests
//! `&[f32]` slices from an F16 file (e.g. `FixedOrder` / `Throughput` / `Gpu`).

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use crate::encoder::f16::{decode_f16_le_to_f32, f16_bits_to_f32, f32_to_f16_bits};

/// Homogeneous element dtype stored in a validated safetensors file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SafeTensorDtype {
  F32,
  F16,
}

struct LazyF32Arena {
  arena: Vec<f32>,
  /// name → (cell_start, cell_len) into `arena`.
  offsets: HashMap<String, (usize, usize)>,
}

pub struct SafeTensors {
  store: vorpal_mem::MappedStore,
  data_start: usize,
  dtype: SafeTensorDtype,
  /// name → (byte_offset_in_data, byte_len, shape).
  table: HashMap<String, (usize, usize, Vec<usize>)>,
  /// Lazily upconverted full F32 arena for F16 files — built ONLY if a caller
  /// explicitly asks for `&[f32]` slices via `matrix()` / `vector()`.
  f32_arena: OnceLock<LazyF32Arena>,
}

/// Parse and validate a safetensors header: returns (data_start, table entries
/// as (name, dtype, shape, byte start, byte end)) with bounds/shape/alignment
/// checked against `data_len`.
#[allow(clippy::type_complexity)]
fn parse_header(
  bytes: &[u8],
) -> Result<(usize, Vec<(String, String, Vec<usize>, usize, usize)>), String> {
  if bytes.len() < 8 {
    return Err("safetensors: shorter than its header length field".to_string());
  }
  let header_len = u64::from_le_bytes(
    bytes[0..8]
      .try_into()
      .map_err(|_| "safetensors: unreadable header length".to_string())?,
  );
  let data_start = usize::try_from(header_len)
    .ok()
    .and_then(|len| len.checked_add(8))
    .filter(|start| *start <= bytes.len())
    .ok_or("safetensors: header length outside the file")?;
  let header: serde_json::Value = serde_json::from_slice(&bytes[8..data_start])
    .map_err(|e| format!("safetensors header parse: {e}"))?;
  let object = header
    .as_object()
    .ok_or("safetensors: header is not an object")?;
  let data_len = bytes.len() - data_start;
  let mut entries = Vec::with_capacity(object.len());
  for (name, meta) in object {
    if name == "__metadata__" {
      continue;
    }
    let dtype = meta
      .get("dtype")
      .and_then(|d| d.as_str())
      .ok_or_else(|| format!("safetensors: tensor {name} has no dtype"))?;
    let cell_bytes = match dtype {
      "F32" => 4usize,
      "F16" => 2usize,
      other => return Err(format!("safetensors: tensor {name} has unsupported dtype {other}")),
    };
    let shape: Vec<usize> = meta
      .get("shape")
      .and_then(|s| s.as_array())
      .ok_or_else(|| format!("safetensors: tensor {name} has no shape"))?
      .iter()
      .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
      .collect::<Option<_>>()
      .ok_or_else(|| format!("safetensors: tensor {name} has a bad dimension"))?;
    let offsets = meta
      .get("data_offsets")
      .and_then(|o| o.as_array())
      .filter(|o| o.len() == 2)
      .ok_or_else(|| format!("safetensors: tensor {name} has no data_offsets"))?;
    let byte = |i: usize| -> Result<usize, String> {
      offsets[i]
        .as_u64()
        .and_then(|b| usize::try_from(b).ok())
        .ok_or_else(|| format!("safetensors: tensor {name} has a bad offset"))
    };
    let (start, end) = (byte(0)?, byte(1)?);
    if start > end || end > data_len {
      return Err(format!("safetensors: tensor {name} spans outside the data region"));
    }
    let cells = shape
      .iter()
      .try_fold(1usize, |product, &d| product.checked_mul(d))
      .ok_or_else(|| format!("safetensors: tensor {name} shape overflows"))?;
    if cells.checked_mul(cell_bytes) != Some(end - start) {
      return Err(format!("safetensors: tensor {name} bytes disagree with its shape"));
    }
    if (data_start + start) % cell_bytes != 0 {
      return Err(format!("safetensors: tensor {name} is not {cell_bytes}-aligned (malformed writer)"));
    }
    entries.push((name.clone(), dtype.to_string(), shape, start, end));
  }
  Ok((data_start, entries))
}

/// The raw header (8-byte length + JSON tensor table) and the file length — the
/// structural identity the encoder handle hashes at open (`model_identity`).
pub(crate) fn header_bytes(path: &Path) -> Result<(Vec<u8>, u64), String> {
  let mut file = std::fs::File::open(path).map_err(|e| format!("weights {}: {e}", path.display()))?;
  let file_len = file
    .metadata()
    .map_err(|e| format!("weights {}: {e}", path.display()))?
    .len();
  let mut length = [0u8; 8];
  file
    .read_exact(&mut length)
    .map_err(|e| format!("weights {}: header length: {e}", path.display()))?;
  let header_len = usize::try_from(u64::from_le_bytes(length))
    .ok()
    .filter(|len| (*len as u64) + 8 <= file_len)
    .ok_or("safetensors: header length outside the file")?;
  let mut header = vec![0u8; 8 + header_len];
  header[..8].copy_from_slice(&length);
  file
    .read_exact(&mut header[8..])
    .map_err(|e| format!("weights {}: header: {e}", path.display()))?;
  Ok((header, file_len))
}

impl SafeTensors {
  pub fn open(path: &Path) -> Result<SafeTensors, String> {
    let file_len = std::fs::metadata(path)
      .map_err(|e| format!("weights {}: {e}", path.display()))?
      .len();
    let policy = vorpal_mem::ResourcePolicy::probe(vorpal_mem::CorpusProbe::new(file_len, 1));
    let store = vorpal_mem::MappedStore::map_file(
      path,
      vorpal_mem::StoreKind::VectorsFull,
      vorpal_mem::AccessPattern::Random,
      vorpal_mem::Hotness::Cold,
      &policy,
    )
    .map_err(|e| format!("mapping {}: {e}", path.display()))?;
    let (data_start, entries) = parse_header(store.as_bytes())?;
    let f16_count = entries.iter().filter(|(_, dtype, ..)| dtype == "F16").count();
    if f16_count != 0 && f16_count != entries.len() {
      return Err("safetensors: mixed F16/F32 dtypes (the installer never writes this)".to_string());
    }
    let dtype = if f16_count == 0 {
      SafeTensorDtype::F32
    } else {
      SafeTensorDtype::F16
    };
    let mut table = HashMap::with_capacity(entries.len());
    for (name, _, shape, start, end) in entries {
      table.insert(name, (start, end - start, shape));
    }
    Ok(SafeTensors {
      store,
      data_start,
      dtype,
      table,
      f32_arena: OnceLock::new(),
    })
  }

  /// The file's homogeneous dtype (`F32` or `F16`).
  pub fn dtype(&self) -> SafeTensorDtype {
    self.dtype
  }

  /// Whether this file holds F16 weights (kept zero-copy mmap'd; never eagerly upconverted).
  pub fn is_f16(&self) -> bool {
    self.dtype == SafeTensorDtype::F16
  }

  /// Whether the full lazy F32 arena has been materialized (always `false` for F32 files
  /// and for F16 files served exclusively through quantized / on-demand paths).
  pub fn has_f32_arena(&self) -> bool {
    self.f32_arena.get().is_some()
  }

  fn entry(&self, name: &str) -> Result<(usize, usize, &[usize]), String> {
    self
      .table
      .get(name)
      .map(|(offset, len, shape)| (*offset, *len, shape.as_slice()))
      .ok_or_else(|| format!("safetensors: no tensor named {name}"))
  }

  /// Validate a `[rows, cols]` tensor exists with the exact shape (zero page faults in data).
  pub fn check_matrix(&self, name: &str, rows: usize, cols: usize) -> Result<(), String> {
    let (_, _, shape) = self.entry(name)?;
    if shape != [rows, cols] {
      return Err(format!(
        "safetensors: {name} has shape {shape:?}, expected [{rows}, {cols}]"
      ));
    }
    Ok(())
  }

  /// Validate a `[len]` tensor exists with the exact shape (zero page faults in data).
  pub fn check_vector(&self, name: &str, len: usize) -> Result<(), String> {
    let (_, _, shape) = self.entry(name)?;
    if shape != [len] {
      return Err(format!(
        "safetensors: {name} has shape {shape:?}, expected [{len}]"
      ));
    }
    Ok(())
  }

  /// Zero-copy raw byte slice for a shape-checked `[rows, cols]` tensor straight from the mmap.
  pub fn raw_matrix_bytes(&self, name: &str, rows: usize, cols: usize) -> Result<&[u8], String> {
    let (offset, len, shape) = self.entry(name)?;
    if shape != [rows, cols] {
      return Err(format!(
        "safetensors: {name} has shape {shape:?}, expected [{rows}, {cols}]"
      ));
    }
    let start = self.data_start + offset;
    Ok(&self.store.as_bytes()[start..start + len])
  }

  /// Decode `raw` (F32 or F16 bytes per `self.dtype`) into `out` (length must match cell count).
  fn decode_raw_into(&self, name: &str, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match self.dtype {
      SafeTensorDtype::F32 => {
        let floats: &[f32] =
          bytemuck::try_cast_slice(raw).map_err(|e| format!("safetensors: cast {name}: {e}"))?;
        if floats.len() != out.len() {
          return Err(format!(
            "safetensors: {name} length {} disagrees with destination {}",
            floats.len(),
            out.len()
          ));
        }
        out.copy_from_slice(floats);
      }
      SafeTensorDtype::F16 => {
        if raw.len() != out.len() * 2 {
          return Err(format!(
            "safetensors: {name} byte length {} disagrees with destination {}",
            raw.len(),
            out.len()
          ));
        }
        decode_f16_le_to_f32(raw, out);
      }
    }
    Ok(())
  }

  /// Decode an entire tensor on demand from the mmap into a fresh `Vec<f32>` (never
  /// materializes the full F32 arena).
  pub fn decode_tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
    let (offset, len, shape) = self.entry(name)?;
    let cell_bytes = match self.dtype {
      SafeTensorDtype::F32 => 4usize,
      SafeTensorDtype::F16 => 2usize,
    };
    let cells = len / cell_bytes;
    let start = self.data_start + offset;
    let raw = &self.store.as_bytes()[start..start + len];
    let mut out = vec![0.0f32; cells];
    self.decode_raw_into(name, raw, &mut out)?;
    Ok((out, shape.to_vec()))
  }

  /// Decode a shape-checked `[len]` vector directly from the mmap into a `Vec<f32>`.
  pub fn decode_vector_f32(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let (offset, byte_len, shape) = self.entry(name)?;
    if shape != [len] {
      return Err(format!(
        "safetensors: {name} has shape {shape:?}, expected [{len}]"
      ));
    }
    let start = self.data_start + offset;
    let raw = &self.store.as_bytes()[start..start + byte_len];
    let mut out = vec![0.0f32; len];
    self.decode_raw_into(name, raw, &mut out)?;
    Ok(out)
  }

  /// Decode a shape-checked `[rows, cols]` matrix directly from the mmap into a reusable
  /// buffer `out` (resized to `rows * cols`), allowing streaming quantization without
  /// materializing a 548 MB full-model F32 arena.
  pub fn decode_matrix_f32_into(
    &self,
    name: &str,
    rows: usize,
    cols: usize,
    out: &mut Vec<f32>,
  ) -> Result<(), String> {
    let raw = self.raw_matrix_bytes(name, rows, cols)?;
    let cells = rows
      .checked_mul(cols)
      .ok_or_else(|| format!("safetensors: {name} matrix shape overflows"))?;
    out.resize(cells, 0.0);
    self.decode_raw_into(name, raw, out)
  }

  /// Advise the OS kernel that resident clean pages backing the safetensors mmap can be
  /// reclaimed (`madvise(MADV_DONTNEED)`). Keeps peak RSS from stacking the F16 safetensors
  /// mapping against the quantized Int8 model cache when transitioning phases.
  pub fn advise_dontneed(&self) {
    #[cfg(unix)]
    {
      let bytes = self.store.as_bytes();
      if bytes.is_empty() {
        return;
      }
      #[cfg(target_os = "macos")]
      const MADV_DONTNEED: std::ffi::c_int = 4;
      #[cfg(not(target_os = "macos"))]
      const MADV_DONTNEED: std::ffi::c_int = 4;
      unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
      }
      // SAFETY: `bytes` is a valid file-backed mapping owned by `self.store`; `MADV_DONTNEED`
      // on a read-only file mapping only hints page reclamation without modifying data.
      unsafe {
        let _ = madvise(bytes.as_ptr() as *mut std::ffi::c_void, bytes.len(), MADV_DONTNEED);
      }
    }
  }

  /// Decode a shape-checked `[rows, cols]` matrix directly from the mmap into a `Vec<f32>`.
  pub fn decode_matrix_f32(
    &self,
    name: &str,
    rows: usize,
    cols: usize,
  ) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    self.decode_matrix_f32_into(name, rows, cols, &mut out)?;
    Ok(out)
  }

  /// Decode ONE row (`row_idx` of `[rows, cols]`) directly from the mmap into `out`
  /// (length `cols`), touching only that row's pages and never materializing the F32 arena.
  pub fn decode_row_f32(
    &self,
    name: &str,
    rows: usize,
    cols: usize,
    row_idx: usize,
    out: &mut [f32],
  ) -> Result<(), String> {
    if row_idx >= rows {
      return Err(format!(
        "safetensors: {name} row {row_idx} out of range ({rows})"
      ));
    }
    if out.len() != cols {
      return Err(format!(
        "safetensors: {name} row output length {} disagrees with cols {cols}",
        out.len()
      ));
    }
    let raw = self.raw_matrix_bytes(name, rows, cols)?;
    let cell_bytes = match self.dtype {
      SafeTensorDtype::F32 => 4usize,
      SafeTensorDtype::F16 => 2usize,
    };
    let row_bytes = cols * cell_bytes;
    let row_start = row_idx * row_bytes;
    self.decode_raw_into(name, &raw[row_start..row_start + row_bytes], out)
  }

  /// Lazily upconvert an all-F16 file into one contiguous f32 arena in ascending
  /// file-offset order (deterministic layout) — triggered ONLY when a caller explicitly
  /// asks for `&[f32]` slices on an F16 file.
  fn ensure_f32_arena(&self) -> &LazyF32Arena {
    self.f32_arena.get_or_init(|| {
      let mut ordered: Vec<(&String, usize, usize)> = self
        .table
        .iter()
        .map(|(name, &(offset, len, _))| (name, offset, len))
        .collect();
      ordered.sort_by_key(|&(_, offset, _)| offset);
      let total_cells: usize = ordered.iter().map(|&(_, _, len)| len / 2).sum();
      let mut arena = Vec::with_capacity(total_cells);
      let mut offsets = HashMap::with_capacity(ordered.len());
      let bytes = self.store.as_bytes();
      for (name, offset, len) in ordered {
        let cell_start = arena.len();
        let start = self.data_start + offset;
        for pair in bytes[start..start + len].chunks_exact(2) {
          let bits = u16::from_le_bytes([pair[0], pair[1]]);
          arena.push(f16_bits_to_f32(bits));
        }
        offsets.insert(name.clone(), (cell_start, arena.len() - cell_start));
      }
      LazyF32Arena { arena, offsets }
    })
  }

  fn tensor(&self, name: &str) -> Result<(&[f32], &[usize]), String> {
    let (offset, len, shape) = self.entry(name)?;
    let floats: &[f32] = match self.dtype {
      SafeTensorDtype::F32 => {
        let start = self.data_start + offset;
        bytemuck::try_cast_slice(&self.store.as_bytes()[start..start + len])
          .map_err(|e| format!("safetensors: cast {name}: {e}"))?
      }
      SafeTensorDtype::F16 => {
        let lazy = self.ensure_f32_arena();
        let (cell_start, cell_len) = lazy.offsets[name];
        &lazy.arena[cell_start..cell_start + cell_len]
      }
    };
    Ok((floats, shape))
  }

  /// A `[rows, cols]` tensor, shape-checked.
  pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<&[f32], String> {
    let (floats, shape) = self.tensor(name)?;
    if shape != [rows, cols] {
      return Err(format!(
        "safetensors: {name} has shape {shape:?}, expected [{rows}, {cols}]"
      ));
    }
    Ok(floats)
  }

  /// A `[len]` tensor, shape-checked.
  pub fn vector(&self, name: &str, len: usize) -> Result<&[f32], String> {
    let (floats, shape) = self.tensor(name)?;
    if shape != [len] {
      return Err(format!(
        "safetensors: {name} has shape {shape:?}, expected [{len}]"
      ));
    }
    Ok(floats)
  }
}

/// Does `path` hold an (all-)F16 safetensors file? Reads only the header.
pub fn safetensors_is_f16(path: &Path) -> Result<bool, String> {
  let mut file = std::fs::File::open(path).map_err(|e| format!("opening {}: {e}", path.display()))?;
  let mut length = [0u8; 8];
  file
    .read_exact(&mut length)
    .map_err(|e| format!("reading {}: {e}", path.display()))?;
  let header_len = usize::try_from(u64::from_le_bytes(length))
    .map_err(|_| "safetensors: header length outside the file".to_string())?;
  let mut header = vec![0u8; header_len];
  file
    .read_exact(&mut header)
    .map_err(|e| format!("reading {}: {e}", path.display()))?;
  let value: serde_json::Value =
    serde_json::from_slice(&header).map_err(|e| format!("safetensors header parse: {e}"))?;
  let object = value
    .as_object()
    .ok_or("safetensors: header is not an object")?;
  let mut saw_f16 = false;
  for (name, meta) in object {
    if name == "__metadata__" {
      continue;
    }
    match meta.get("dtype").and_then(|d| d.as_str()) {
      Some("F16") => saw_f16 = true,
      Some("F32") => return Ok(false),
      other => return Err(format!("safetensors: unsupported dtype {other:?}")),
    }
  }
  Ok(saw_f16)
}

/// Deterministically convert an all-F32 safetensors file to all-F16
/// (round-to-nearest-even; tensor names sorted, offsets repacked densely, header
/// space-padded so the data region stays 8-aligned) — the installer's
/// `semantic-f16` step. The converted file reopens through [`SafeTensors::open`]
/// like any other.
pub fn convert_safetensors_f32_to_f16(source: &Path, target: &Path) -> Result<(), String> {
  let bytes = std::fs::read(source).map_err(|e| format!("reading {}: {e}", source.display()))?;
  let (data_start, mut entries) = parse_header(&bytes)?;
  if entries.iter().any(|(_, dtype, ..)| dtype != "F32") {
    return Err("f16 conversion: source is not an all-F32 safetensors file".to_string());
  }
  entries.sort_by(|a, b| a.0.cmp(&b.0)); // name order — deterministic layout
  let mut header = serde_json::Map::new();
  let mut running = 0usize;
  for (name, _, shape, start, end) in &entries {
    let cells = (end - start) / 4;
    header.insert(
      name.clone(),
      serde_json::json!({
        "dtype": "F16",
        "shape": shape,
        "data_offsets": [running * 2, (running + cells) * 2],
      }),
    );
    running += cells;
  }
  let mut header_text =
    serde_json::to_string(&serde_json::Value::Object(header)).map_err(|e| format!("f16 header: {e}"))?;
  while (8 + header_text.len()) % 8 != 0 {
    header_text.push(' ');
  }
  let mut out = Vec::with_capacity(8 + header_text.len() + running * 2);
  out.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
  out.extend_from_slice(header_text.as_bytes());
  for (_, _, _, start, end) in &entries {
    for quad in bytes[data_start + start..data_start + end].chunks_exact(4) {
      let value = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
      out.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
    }
  }
  std::fs::write(target, out).map_err(|e| format!("writing {}: {e}", target.display()))
}
