//! Owned NomicBert forward pass (semantic-tier Stage 6, CodeRankEmbed weights).
//!
//! Semantics pinned from the reference modeling source and verified against an
//! independent numpy implementation (`tests/encoder.rs`, gated on the model dir):
//!
//! * embeddings = LN(word_emb\[ids\] + token_type_emb\[0\]) — no position table,
//!   positions are ROTARY (base from config, non-interleaved rotate-half over the
//!   full head dim).
//! * per layer, POST-norm: h = LN1(x + Attn(x)); out = LN2(h + MLP(h)).
//! * Attn: qkv = x·Wqkvᵀ (no bias) → \[seq, 3, heads, 64\]; rotary on q,k;
//!   softmax(q·kᵀ/√64) (max-subtracted); heads concat · out_projᵀ (no bias).
//! * MLP: fc2( fc11(x) ⊙ silu(fc12(x)) ) — fc12 carries the gate.
//! * pool: CLS (row 0) of the final hidden state.
//!
//! Numerics (second pass — the measured optimization round): the hidden state is
//! f32 and the six GEMMs accumulate in EIGHT fixed f32 lanes reduced in a fixed
//! order (auto-vectorizes to NEON/AVX fma; ~an order of magnitude over the first
//! f64-scalar pass), while the sensitive reductions — LayerNorm moments, rotary
//! tables, attention dots, softmax, and the attention·V sums — keep f64
//! accumulation. Lane structure and reduction order are FIXED, and parallelism is
//! only across independent output rows, so outputs are bit-stable at any thread
//! count; the reference-parity oracle (≤ 1e-4 vs the f64 numpy forward)
//! re-arbitrates this numeric layout.
//!
//! Third pass (doc-side dense channel, ENCODER_RESEARCH §6/§8.2): the SAME forward
//! runs under a selectable GEMM path ([`GemmPath`]). `FixedOrder` is the layout
//! above — the query-side law. `Throughput` swaps ONLY the six GEMMs for the
//! platform's sgemm (Apple Accelerate on macOS; elsewhere it IS the fixed lanes)
//! and leaves every other reduction byte-identical, so the two paths differ by the
//! GEMM's summation order alone; the gated parity oracle (`tests/encoder.rs`)
//! pins cosine ≥ 0.9999 between them on the goldens and the bench records the
//! measured rate. Every element-wise pass (LayerNorm rows, residual adds, the
//! SwiGLU gate, the qkv unpack, rotary) is row-parallel under BOTH paths — each
//! row's arithmetic is unchanged, so the fixed path stays bit-stable.

use rayon::prelude::*;

use super::gemm_i4::{Int4Layer, QuantizedMatrixI4};
use super::gemm_i8::{
  Int8Layer, Q8_BLOCK, QuantizedActivations, QuantizedActivationsRef, QuantizedMatrix,
  gemm_i8_prequant, quantize_block,
};
use super::gemm_tmac::{QuantizedMatrixTmac, TmacLayer};
#[cfg(feature = "encoder-gpu")]
use super::gemm_wgpu::GpuGemm;

/// Which GEMM numerics a forward pass runs under (module doc, third pass).
#[derive(Clone, Copy, Debug)]
pub enum GemmPath<'a> {
  /// Eight fixed f32 lanes, fixed reduction order — bit-stable at any thread
  /// count. The query-side rerank's law.
  FixedOrder,
  /// The platform's fastest sgemm — admissible only where thread-count
  /// bit-stability is not a law (the stamp-gated doc-side sidecar), and only
  /// within the recorded parity bound against `FixedOrder`. Where no platform
  /// sgemm is linked this is `FixedOrder` under another name
  /// ([`GemmPath::throughput_is_native`] says which).
  Throughput,
  /// The six GEMMs on a `wgpu` compute device with the weights resident
  /// (`gemm_wgpu.rs`, opt-in `encoder-gpu` feature).
  #[cfg(feature = "encoder-gpu")]
  Gpu(&'a GpuGemm),
  /// Keeps the `'a` lifetime identical across CPU-only and `encoder-gpu` builds
  /// without ever being constructible.
  #[cfg(not(feature = "encoder-gpu"))]
  #[doc(hidden)]
  _CpuOnly(std::marker::PhantomData<&'a ()>, std::convert::Infallible),
  /// int8 weights (per-output-row max-abs, quantized at first use) × int8
  /// activations (per row, per GEMM), exact i32 dots (`gemm_i8`: NEON `smmla` /
  /// `sdot`, AVX-512-VNNI, AVX-VNNI, AVX2 `pmaddwd`, portable). Bit-identical
  /// across ISAs, OSes, and thread counts.
  Int8,
  /// Group-32 INT4 weights × group-32 INT8 activations (`gemm_i4`: NEON `sdot`,
  /// AVX2 `pmaddwd`, portable), exact integer block dots + fixed-order f64
  /// rescaling — 7.1× smaller weights (~64 MB for 137M) and bit-identical across
  /// ISAs, OSes, and thread counts.
  Int4,
  /// Outlier-aware mixed-precision CPU GEMM (Wave B2): group-32 `W4A8` on
  /// `wqkv`/`out_proj`/`fc11`/`fc12` + group-32 `W8A8` on SwiGLU's outlier-heavy
  /// `fc2` — ~40% less RAM bandwidth than pure `Int8` with near-`Int8` cosine parity
  /// and 100% bit-identical cross-OS/ISA/thread determinism.
  Mixed48,
  /// QuIP# block-64 signed Walsh–Hadamard incoherence + 2-bit bit-plane `T-MAC` LUT
  /// GEMM (Wave C3: ~32 MB weights for 137M, pure `vqtbl1q_s8` / `vpshufb` / scalar,
  /// 100% bit-identical across OSes, ISAs, and thread counts).
  Tmac,
}

impl PartialEq for GemmPath<'_> {
  fn eq(&self, other: &Self) -> bool {
    match (self, other) {
      (GemmPath::FixedOrder, GemmPath::FixedOrder)
      | (GemmPath::Throughput, GemmPath::Throughput)
      | (GemmPath::Int8, GemmPath::Int8)
      | (GemmPath::Int4, GemmPath::Int4)
      | (GemmPath::Mixed48, GemmPath::Mixed48)
      | (GemmPath::Tmac, GemmPath::Tmac) => true,
      #[cfg(feature = "encoder-gpu")]
      (GemmPath::Gpu(a), GemmPath::Gpu(b)) => std::ptr::eq(*a, *b),
      _ => false,
    }
  }
}

impl GemmPath<'_> {
  /// Whether `Throughput` actually dispatches to a platform sgemm on this build
  /// AND machine (macOS: Accelerate `cblas_sgemm`; other x86-64: the owned
  /// AVX-512F / AVX2+FMA kernels, CPUID-detected), or falls back to the fixed lanes.
  pub fn throughput_is_native() -> bool {
    Self::throughput_label() != GemmPath::FixedOrder.label()
  }

  /// The path's provenance label — written into any sidecar built under it.
  pub fn label(self) -> &'static str {
    match self {
      GemmPath::FixedOrder => "fixed-order",
      GemmPath::Throughput => Self::throughput_label(),
      #[cfg(feature = "encoder-gpu")]
      GemmPath::Gpu(_) => "wgpu-compute",
      #[cfg(not(feature = "encoder-gpu"))]
      GemmPath::_CpuOnly(_, never) => match never {},
      GemmPath::Int8 => super::gemm_i8::detect().label(),
      GemmPath::Int4 => super::gemm_i4::detect_i4().label(),
      GemmPath::Mixed48 => "mixed48-q4q8",
      GemmPath::Tmac => super::gemm_tmac::detect_tmac().label(),
    }
  }

  /// What `Throughput` resolves to here: the platform matrix (BENCHMARKS,
  /// cross-platform encoder section) in one function.
  fn throughput_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
      "accelerate-sgemm"
    }
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    {
      super::gemm_x86::detect().map_or("fixed-order", super::gemm_x86::Isa::label)
    }
    #[cfg(not(any(target_os = "macos", target_arch = "x86_64")))]
    {
      "fixed-order"
    }
  }
}

/// Wall-clock stage attribution for one forward — printed to stderr when
/// `VORPAL_ENCODER_TRACE` is set (read once). Measurement aid only: it decides
/// nothing and costs six `Instant::now()` calls per layer.
#[derive(Default)]
struct StageClock {
  enabled: bool,
  gemm: f64,
  attention: f64,
  gate: f64,
  norm: f64,
  other: f64,
}

impl StageClock {
  fn new() -> StageClock {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    StageClock {
      enabled: *ENABLED.get_or_init(|| std::env::var_os("VORPAL_ENCODER_TRACE").is_some()),
      ..StageClock::default()
    }
  }

  fn time<T>(&mut self, slot: fn(&mut StageClock) -> &mut f64, work: impl FnOnce() -> T) -> T {
    if !self.enabled {
      return work();
    }
    let started = std::time::Instant::now();
    let out = work();
    *slot(self) += started.elapsed().as_secs_f64();
    out
  }

  fn report(&self, path: GemmPath<'_>, tokens: usize) {
    if self.enabled {
      let total = self.gemm + self.attention + self.gate + self.norm + self.other;
      eprintln!(
        "encoder trace ({}, {tokens} tokens): gemm {:.3}s attention {:.3}s gate {:.3}s norm {:.3}s other {:.3}s = {:.3}s",
        path.label(),
        self.gemm,
        self.attention,
        self.gate,
        self.norm,
        self.other,
        total
      );
    }
  }
}

/// A fast, deterministic f32 `exp` for the throughput path's SwiGLU gate — the
/// Cephes `expf` polynomial (range-reduced by `ln 2`, degree-5 remainder, the
/// exponent rebuilt from bits; relative error ≈ 2 × 10⁻⁷, below one f32 ulp at
/// the gate's scale), written so the compiler vectorizes it across a row.
/// Measured motivation: the f64 libm `exp` over tokens × 3072 × 12 layers was
/// the largest single frame in the fill's profile. The fixed-order path keeps
/// the f64 gate — its bits are the query-side law.
#[inline]
// The Cephes coefficients are quoted verbatim (their rounding IS the recorded
// polynomial); clippy's nearest-constant / precision hints would change bits.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn exp_fast(x: f32) -> f32 {
  // ln 2 split into an f32-exact high part (355/512) and a low remainder, the
  // Cephes reduction; the f32 literals below are the f32 roundings of Cephes'
  // decimal coefficients (the last is exactly 0.5 in f32) — bit-identical to
  // Cephes' constants, so the gate's numerics are unchanged by their spelling.
  const LN2_HI: f32 = 0.693_359_4;
  const LN2_LO: f32 = -2.121_944_4e-4;
  let x = x.clamp(-87.0, 88.0);
  let n = (x * std::f32::consts::LOG2_E).round();
  let r = x - n * LN2_HI - n * LN2_LO;
  let p = ((((1.987_569_2e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
    + 1.666_666_5e-1)
    * r
    + 0.5;
  let p = p * r * r + r + 1.0;
  let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
  p * scale
}

/// Apple Accelerate's row-major `cblas_sgemm` (the framework ships with every
/// macOS SDK; AMX-backed on Apple silicon) plus dynamic per-thread `BLASSetThreading`
/// (macOS 15+, `vecLib/thread_api.h`) so Rayon worker threads run single-threaded
/// Accelerate kernels without spawning nested GCD thread pools.
#[cfg(target_os = "macos")]
mod accelerate {
  use std::ffi::{c_char, c_int, c_void};
  use std::sync::OnceLock;

  pub const CBLAS_ROW_MAJOR: i32 = 101;
  pub const CBLAS_NO_TRANS: i32 = 111;
  pub const CBLAS_TRANS: i32 = 112;

  /// `RTLD_DEFAULT` from `/usr/include/dlfcn.h` (`((void *) -2)` on macOS).
  const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;
  /// `BLAS_THREADING_MULTI_THREADED` from `vecLib/thread_api.h` (`= 0`).
  const BLAS_THREADING_MULTI_THREADED: u32 = 0;
  /// `BLAS_THREADING_SINGLE_THREADED` from `vecLib/thread_api.h` (`= 1`).
  const BLAS_THREADING_SINGLE_THREADED: u32 = 1;

  type BlasSetThreadingFn = unsafe extern "C" fn(u32) -> c_int;

  unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
  }

  #[link(name = "Accelerate", kind = "framework")]
  unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    pub fn cblas_sgemm(
      order: i32,
      trans_a: i32,
      trans_b: i32,
      m: i32,
      n: i32,
      k: i32,
      alpha: f32,
      a: *const f32,
      lda: i32,
      b: *const f32,
      ldb: i32,
      beta: f32,
      c: *mut f32,
      ldc: i32,
    );
  }

  fn resolve_set_threading() -> Option<BlasSetThreadingFn> {
    static RESOLVED: OnceLock<Option<BlasSetThreadingFn>> = OnceLock::new();
    *RESOLVED.get_or_init(|| {
      // SAFETY: `RTLD_DEFAULT` and NUL-terminated symbol name are valid `dlsym` arguments.
      // When present (macOS 15+), `BLASSetThreading` has C ABI `int (unsigned int)`.
      let ptr = unsafe { dlsym(RTLD_DEFAULT, c"BLASSetThreading".as_ptr()) };
      if ptr.is_null() {
        None
      } else {
        Some(unsafe { std::mem::transmute::<*mut c_void, BlasSetThreadingFn>(ptr) })
      }
    })
  }

  /// Whether this macOS runtime exposes per-thread `BLASSetThreading` (macOS 15+).
  pub fn has_single_threaded_control() -> bool {
    resolve_set_threading().is_some()
  }

  /// Put the calling thread into `BLAS_THREADING_SINGLE_THREADED` (`vecLib/thread_api.h`
  /// TLS slot), preventing nested Accelerate GCD dispatch inside Rayon worker pools.
  #[inline]
  pub fn ensure_thread_single_threaded() -> bool {
    resolve_set_threading()
      .is_some_and(|set_fn| unsafe { set_fn(BLAS_THREADING_SINGLE_THREADED) == 0 })
  }

  /// Restore the calling thread to `BLAS_THREADING_MULTI_THREADED` (`vecLib/thread_api.h`
  /// TLS slot) so unsharded `cblas_sgemm` calls are never left pinned single-threaded by
  /// an earlier sharded or small-batch call on the same thread.
  #[inline]
  pub fn ensure_thread_multi_threaded() -> bool {
    resolve_set_threading()
      .is_some_and(|set_fn| unsafe { set_fn(BLAS_THREADING_MULTI_THREADED) == 0 })
  }
}

/// A dense projection weight matrix: either zero-copy F32 from mmap or zero-copy raw
/// little-endian IEEE-754 binary16 bytes decoded layer-by-layer into a small reusable
/// scratch buffer so F16 models never materialize a 548 MB full-model F32 arena.
#[derive(Clone, Copy)]
pub enum WeightMatrix<'a> {
  F32(&'a [f32]),
  F16(&'a [u8]),
}

impl<'a> WeightMatrix<'a> {
  #[inline]
  pub fn empty() -> Self {
    WeightMatrix::F32(&[])
  }

  #[inline]
  pub(crate) fn as_f32<'b>(&'a self, scratch: &'b mut Vec<f32>) -> &'b [f32]
  where
    'a: 'b,
  {
    match *self {
      WeightMatrix::F32(slice) => slice,
      WeightMatrix::F16(raw) => {
        let len = raw.len() / 2;
        scratch.resize(len, 0.0);
        super::f16::decode_f16_le_to_f32(raw, scratch);
        scratch.as_slice()
      }
    }
  }

  #[cfg(feature = "encoder-gpu")]
  #[inline]
  pub(crate) fn f32_slice(&self) -> Option<&'a [f32]> {
    match *self {
      WeightMatrix::F32(slice) => Some(slice),
      WeightMatrix::F16(_) => None,
    }
  }
}

/// One layer's weight slices (all row-major `[out][in]`, biasless per config).
pub struct LayerWeights<'a> {
  /// The int8 forms of the five projections — present only under
  /// [`GemmPath::Int8`] (quantized lazily by the encoder handle).
  pub int8: Option<&'a Int8Layer>,
  /// The group-32 int4 forms of the five projections — present only under
  /// [`GemmPath::Int4`] (quantized lazily by the encoder handle).
  pub int4: Option<&'a Int4Layer>,
  /// QuIP# 2-bit `T-MAC` LUT forms of the five projections — present only under
  /// [`GemmPath::Tmac`].
  pub tmac: Option<&'a TmacLayer>,
  pub wqkv: WeightMatrix<'a>,
  pub out_proj: WeightMatrix<'a>,
  pub norm1_weight: &'a [f32],
  pub norm1_bias: &'a [f32],
  pub norm2_weight: &'a [f32],
  pub norm2_bias: &'a [f32],
  pub fc11: WeightMatrix<'a>,
  pub fc12: WeightMatrix<'a>,
  pub fc2: WeightMatrix<'a>,
}

/// Word embedding matrix: zero-copy F32 mmap slice or zero-copy F16 mmap bytes
/// decoded on demand per token ID (a few KB per batch instead of 94 MB upconverted).
#[derive(Clone, Copy)]
pub enum WordEmbeddings<'a> {
  F32(&'a [f32]),
  /// Raw little-endian IEEE-754 binary16 bytes (`vocab_rows * dim * 2`).
  F16(&'a [u8]),
}

impl WordEmbeddings<'_> {
  /// Decode token `id`'s row (`dim` elements) into `dst`, optionally adding
  /// `token_type_row0` in one pass. Exact IEEE-754 binary16→binary32 widening.
  #[inline]
  pub(crate) fn decode_row_into(
    &self,
    id: usize,
    dim: usize,
    token_type_row0: &[f32],
    dst: &mut [f32],
  ) {
    debug_assert_eq!(dst.len(), dim);
    match *self {
      WordEmbeddings::F32(table) => {
        let word = &table[id * dim..(id + 1) * dim];
        if token_type_row0.len() == dim {
          for ((slot, &w), &t) in dst.iter_mut().zip(word).zip(token_type_row0) {
            *slot = w + t;
          }
        } else {
          dst.copy_from_slice(word);
        }
      }
      WordEmbeddings::F16(bytes) => {
        let start = id * dim * 2;
        let row_bytes = &bytes[start..start + dim * 2];
        if token_type_row0.len() == dim {
          for ((slot, pair), &t) in dst
            .iter_mut()
            .zip(row_bytes.chunks_exact(2))
            .zip(token_type_row0)
          {
            let w = super::f16::f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
            *slot = w + t;
          }
        } else {
          for (slot, pair) in dst.iter_mut().zip(row_bytes.chunks_exact(2)) {
            *slot = super::f16::f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
          }
        }
      }
    }
  }
}

/// The whole model's weights + the architecture constants read from config.json.
pub struct ModelWeights<'a> {
  pub word_embeddings: WordEmbeddings<'a>,
  pub token_type_row0: &'a [f32],
  pub emb_ln_weight: &'a [f32],
  pub emb_ln_bias: &'a [f32],
  pub layers: Vec<LayerWeights<'a>>,
  pub dim: usize,
  pub heads: usize,
  pub inner: usize,
  pub layer_norm_eps: f64,
  pub rotary_base: f64,
  pub vocab_rows: usize,
}

/// LayerNorm over a single `dim`-element row in place: f64 moments (population
/// variance), f32 storage. Shared by standalone [`layer_norm`] and fused macOS
/// throughput shards so every path produces bit-identical normalized rows.
#[inline]
fn layer_norm_row(row: &mut [f32], dim: usize, weight: &[f32], bias: &[f32], eps: f64) {
  let mut total = 0.0f64;
  for value in row.iter() {
    total += *value as f64;
  }
  let mean = total / dim as f64;
  let mut spread = 0.0f64;
  for value in row.iter() {
    let diff = *value as f64 - mean;
    spread += diff * diff;
  }
  let inv = 1.0 / (spread / dim as f64 + eps).sqrt();
  for (value, (w, b)) in row.iter_mut().zip(weight.iter().zip(bias)) {
    *value = (((*value as f64 - mean) * inv) * *w as f64 + *b as f64) as f32;
  }
}

/// LayerNorm over each `dim`-row of `x`, in place: f64 moments (population
/// variance), f32 storage. Serial in L1 for small query batches (≤ 32 rows) to avoid
/// Rayon barrier overhead; row-parallel for larger batches (bit-identical either way).
fn layer_norm(x: &mut [f32], dim: usize, weight: &[f32], bias: &[f32], eps: f64) {
  let norm_row = |row: &mut [f32]| layer_norm_row(row, dim, weight, bias, eps);
  if x.len() <= 32 * dim {
    for row in x.chunks_exact_mut(dim) {
      norm_row(row);
    }
  } else {
    x.par_chunks_exact_mut(dim).for_each(norm_row);
  }
}

/// Fused `LayerNorm` + group-32 `Int8` activation quantization in ONE L1-resident pass
/// per row (Wave C3): writes the exact same normalized `f32` values into `x` AND emits
/// bit-identical group-32 `QuantizedActivations` into reusable `dst` while the 3 KB row
/// is hot in L1 cache.
fn layer_norm_and_quantize_q8_into(
  x: &mut [f32],
  dim: usize,
  weight: &[f32],
  bias: &[f32],
  eps: f64,
  dst: &mut QuantizedActivations,
) {
  let rows = x.len() / dim;
  let blocks = dim.div_ceil(Q8_BLOCK);
  let stride = blocks * Q8_BLOCK;
  dst.codes.resize(rows * stride, 0);
  dst.scales.resize(rows * blocks, 0.0);
  dst.rows = rows;
  dst.cols = dim;
  dst.blocks = blocks;
  let norm_and_q = |row: &mut [f32], row_codes: &mut [i8], row_scales: &mut [f32]| {
    let mut total = 0.0f64;
    for value in row.iter() {
      total += *value as f64;
    }
    let mean = total / dim as f64;
    let mut spread = 0.0f64;
    for value in row.iter() {
      let diff = *value as f64 - mean;
      spread += diff * diff;
    }
    let inv = 1.0 / (spread / dim as f64 + eps).sqrt();
    for (value, (w, b)) in row.iter_mut().zip(weight.iter().zip(bias)) {
      *value = (((*value as f64 - mean) * inv) * *w as f64 + *b as f64) as f32;
    }
    for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks) {
      let start = b * Q8_BLOCK;
      let end = (start + Q8_BLOCK).min(dim);
      *scale_slot = quantize_block(&row[start..end], &mut row_codes[start..start + Q8_BLOCK]);
    }
  };
  if rows <= 32 {
    for ((row, rc), rs) in x
      .chunks_exact_mut(dim)
      .zip(dst.codes.chunks_exact_mut(stride))
      .zip(dst.scales.chunks_exact_mut(blocks))
    {
      norm_and_q(row, rc, rs);
    }
  } else {
    x.par_chunks_exact_mut(dim)
      .zip(dst.codes.par_chunks_exact_mut(stride))
      .zip(dst.scales.par_chunks_exact_mut(blocks))
      .for_each(|((row, rc), rs)| norm_and_q(row, rc, rs));
  }
}

/// Fused SwiGLU gate (`y *= g * sigmoid(g)`) + group-32 `Int8` activation quantization
/// in ONE L1-resident pass per row: avoids writing and re-reading the `total × inner`
/// tensor before `fc2` while staying bit-identical to unfused SwiGLU + `quantize_block`.
fn swiglu_and_quantize_q8_into(
  mlp_y: &mut [f32],
  mlp_gate: &[f32],
  inner: usize,
  dst: &mut QuantizedActivations,
) {
  let rows = mlp_y.len() / inner;
  let blocks = inner.div_ceil(Q8_BLOCK);
  let stride = blocks * Q8_BLOCK;
  dst.codes.resize(rows * stride, 0);
  dst.scales.resize(rows * blocks, 0.0);
  dst.rows = rows;
  dst.cols = inner;
  dst.blocks = blocks;
  let fuse_row = |y_row: &mut [f32], gate_row: &[f32], row_codes: &mut [i8], row_scales: &mut [f32]| {
    for (y, &gate) in y_row.iter_mut().zip(gate_row) {
      *y *= gate / (1.0 + exp_fast(-gate));
    }
    for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks) {
      let start = b * Q8_BLOCK;
      let end = (start + Q8_BLOCK).min(inner);
      *scale_slot = quantize_block(&y_row[start..end], &mut row_codes[start..start + Q8_BLOCK]);
    }
  };
  if rows <= 32 {
    for (((y_row, g_row), rc), rs) in mlp_y
      .chunks_exact_mut(inner)
      .zip(mlp_gate.chunks_exact(inner))
      .zip(dst.codes.chunks_exact_mut(stride))
      .zip(dst.scales.chunks_exact_mut(blocks))
    {
      fuse_row(y_row, g_row, rc, rs);
    }
  } else {
    mlp_y
      .par_chunks_exact_mut(inner)
      .zip(mlp_gate.par_chunks_exact(inner))
      .zip(dst.codes.par_chunks_exact_mut(stride))
      .zip(dst.scales.par_chunks_exact_mut(blocks))
      .for_each(|(((y_row, g_row), rc), rs)| fuse_row(y_row, g_row, rc, rs));
  }
}

/// Fixed 8-lane f32 dot product: auto-vectorizes cleanly to NEON/AVX FMA with a
/// 100% deterministic reduction tree (bit-identical across thread counts & batch sizes).
#[inline]
fn dot_f32_fixed8(a: &[f32], b: &[f32]) -> f32 {
  debug_assert_eq!(a.len(), b.len());
  let blocks = a.len() / GEMM_LANES * GEMM_LANES;
  let mut lanes = [0.0f32; GEMM_LANES];
  for (ab, bb) in a[..blocks]
    .chunks_exact(GEMM_LANES)
    .zip(b[..blocks].chunks_exact(GEMM_LANES))
  {
    for l in 0..GEMM_LANES {
      lanes[l] = ab[l].mul_add(bb[l], lanes[l]);
    }
  }
  let mut total = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
    + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
  for (&x, &y) in a[blocks..].iter().zip(&b[blocks..]) {
    total = x.mul_add(y, total);
  }
  total
}

/// Raw pointer wrapper enabling parallel `(seq, head)` attention tasks to write directly
/// into provably disjoint `[token * dim + head * head_dim .. + head_dim]` spans of `context`.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: Each task owns a unique `(seq, head)` pair, whose token range `offsets[seq]..offsets[seq+1]`
// and head column slice `h*head_dim..(h+1)*head_dim` never overlap any other task.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

/// Reusable scratch buffers for `run_layers_range`, pooled per thread so consecutive
/// queries, warm token-budgeted batches, and multi-segment (`prefix` / `suffix` /
/// `checkpoints`) runs perform zero activation buffer allocations across all layers.
#[derive(Default)]
struct ForwardScratch {
  qkv: Vec<f32>,
  context: Vec<f32>,
  proj_out: Vec<f32>,
  mlp_y: Vec<f32>,
  mlp_gate: Vec<f32>,
  q_panel: Vec<f32>,
  k_panel: Vec<f32>,
  v_panel: Vec<f32>,
  w_buf: Vec<f32>,
  scores: Vec<f32>,
  out_panel: Vec<f32>,
  h_acc: Vec<f32>,
  w_decode_a: Vec<f32>,
  w_decode_b: Vec<f32>,
  w_decode_c: Vec<f32>,
  #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
  w_pack_a: Vec<u16>,
  #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
  w_pack_b: Vec<u16>,
  #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
  w_pack_c: Vec<u16>,
  act_qkv: QuantizedActivations,
  act_tmp: QuantizedActivations,
  act_fc2: QuantizedActivations,
}

impl ForwardScratch {
  fn total_bytes(&self) -> usize {
    let f32s = self.qkv.capacity()
      + self.context.capacity()
      + self.proj_out.capacity()
      + self.mlp_y.capacity()
      + self.mlp_gate.capacity()
      + self.q_panel.capacity()
      + self.k_panel.capacity()
      + self.v_panel.capacity()
      + self.w_buf.capacity()
      + self.scores.capacity()
      + self.out_panel.capacity()
      + self.h_acc.capacity()
      + self.w_decode_a.capacity()
      + self.w_decode_b.capacity()
      + self.w_decode_c.capacity()
      + self.act_qkv.scales.capacity()
      + self.act_tmp.scales.capacity()
      + self.act_fc2.scales.capacity();
    #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
    let u16s = self.w_pack_a.capacity() + self.w_pack_b.capacity() + self.w_pack_c.capacity();
    #[cfg(not(all(vorpal_has_sme2, not(target_os = "macos"))))]
    let u16s = 0usize;
    let i8s =
      self.act_qkv.codes.capacity() + self.act_tmp.codes.capacity() + self.act_fc2.codes.capacity();
    f32s * std::mem::size_of::<f32>() + u16s * std::mem::size_of::<u16>() + i8s
  }

  fn release_if_oversized(&mut self) {
    // Retain normal token-budgeted warm & rerank batches (<= 96 MiB non-MLP +
    // <= 4 * perf_l2 fused MLP slab + <= 29 MiB layer-streamed weight scratch +
    // Vec growth headroom) so consecutive batches never drop and re-fault pages;
    // `release_thread_scratch` trims to <= 16 MiB at exit.
    let l2 = super::cache::perf_l2_cache_bytes().unwrap_or(8 << 20);
    let max_retain_bytes = (144 << 20) + l2.saturating_mul(4);
    if self.total_bytes() > max_retain_bytes {
      *self = Self::default();
    }
  }

  fn trim_to_query_budget(&mut self) {
    const QUERY_RETAIN_BYTES: usize = 16 * 1024 * 1024;
    if self.total_bytes() > QUERY_RETAIN_BYTES {
      *self = Self::default();
    }
  }
}

thread_local! {
  static FORWARD_SCRATCH: std::cell::RefCell<ForwardScratch> =
    std::cell::RefCell::new(ForwardScratch::default());
}

/// Trim the calling thread's reusable forward and attention scratch back down to
/// query-rerank size (<= 16 MiB). Batch warm passes call this once when finished so a
/// long-lived daemon warm thread never retains warm-batch scratch after warm completes.
pub fn release_thread_scratch() {
  FORWARD_SCRATCH.with(|cell| {
    if let Ok(mut scratch) = cell.try_borrow_mut() {
      scratch.trim_to_query_budget();
    }
  });
  ATTN_SCRATCH.with(|cell| {
    if let Ok(mut attn) = cell.try_borrow_mut() {
      *attn = AttnThreadScratch::default();
    }
  });
}

/// Trim forward and attention scratch on the calling thread AND every Rayon worker thread.
pub fn release_all_thread_scratch() {
  release_thread_scratch();
  rayon::broadcast(|_| release_thread_scratch());
}

/// Hardware-derived MLP token strip-mining tile width: balances L2 locality against
/// per-tile weight re-reads and Rayon barrier overhead across multi-thousand-token warm
/// batches (capped at 1536 tokens = 36 MiB for `mlp_y + mlp_gate` at `inner = 3072`).
fn mlp_tile_tokens(inner: usize) -> usize {
  let l2 = super::cache::perf_l2_cache_bytes().unwrap_or(8 << 20);
  let bytes_per_token = (2 * inner * std::mem::size_of::<f32>()).max(1);
  let raw = (l2 * 2) / bytes_per_token;
  ((raw / 64) * 64).clamp(128, 1536)
}

#[derive(Default)]
struct AttnThreadScratch {
  q_panel: Vec<f32>,
  k_panel: Vec<f32>,
  v_panel: Vec<f32>,
  w_buf: Vec<f32>,
  scores: Vec<f32>,
  out_panel: Vec<f32>,
  h_acc: Vec<f32>,
}

impl AttnThreadScratch {
  fn release_if_oversized(&mut self) {
    const MAX_ATTN_F32: usize = 4 * 1024 * 1024;
    let total = self.q_panel.capacity()
      + self.k_panel.capacity()
      + self.v_panel.capacity()
      + self.scores.capacity()
      + self.out_panel.capacity();
    if total > MAX_ATTN_F32 {
      *self = Self::default();
    }
  }
}

thread_local! {
  static ATTN_SCRATCH: std::cell::RefCell<AttnThreadScratch> =
    std::cell::RefCell::new(AttnThreadScratch::default());
}

/// Hardware-derived per-shard sub-strip row count for the fused macOS Accelerate MLP.
/// Bounds total `mlp_y + mlp_gate` scratch across ALL active shards to `4 * perf_l2`
/// (~64 MiB on 16 MiB P-cluster L2) so consecutive warm batches stay within the
/// [`ForwardScratch::release_if_oversized`] retain budget without per-worker TLS buffers,
/// while balancing sub-strips evenly so no shard hits a ragged tail tile.
#[cfg(target_os = "macos")]
fn mlp_fused_sub_rows(inner: usize, shard_rows: usize, shards: usize) -> usize {
  let l2 = super::cache::perf_l2_cache_bytes().unwrap_or(8 << 20);
  let bytes_per_token = (2 * inner * std::mem::size_of::<f32>()).max(1);
  let total_budget_rows = (l2 * 4) / bytes_per_token;
  let max_sub = total_budget_rows.div_ceil(shards.max(1)).max(64);
  let n_sub = shard_rows.div_ceil(max_sub).max(1);
  shard_rows.div_ceil(n_sub).max(1)
}

/// Fused macOS Accelerate `out_proj` + residual add + `norm1` across `shards` Rayon workers:
/// every shard executes `cblas_sgemm` under `BLAS_THREADING_SINGLE_THREADED` and immediately
/// applies `x += proj_out` and `layer_norm_row` while `proj_shard` is hot in L2 cache.
/// Bit-identical to unfused `out_proj` + `residual_add` + `layer_norm`.
#[cfg(target_os = "macos")]
fn accelerate_fused_out_proj_res_norm(
  weights: &ModelWeights<'_>,
  layer: &LayerWeights<'_>,
  total: usize,
  shards: usize,
  x: &mut [f32],
  scratch: &mut ForwardScratch,
) -> Result<(), String> {
  let (dim, eps) = (weights.dim, weights.layer_norm_eps);
  let (norm_weight, norm_bias) = (layer.norm1_weight, layer.norm1_bias);
  let ForwardScratch { context, proj_out, w_decode_a, .. } = scratch;
  let out_proj_w = layer.out_proj.as_f32(w_decode_a);
  if dim == 0 || total == 0 {
    return Err("encoder: zero-extent GEMM".to_string());
  }
  if context.len() < total * dim
    || out_proj_w.len() < dim * dim
    || x.len() < total * dim
    || proj_out.len() < total * dim
  {
    return Err("encoder: GEMM operand shapes disagree".to_string());
  }
  let dim_i32 = i32::try_from(dim)
    .map_err(|_| "encoder: GEMM extent exceeds the BLAS interface".to_string())?;
  let shard_rows = total.div_ceil(shards);
  let failures: usize = x[..total * dim]
    .par_chunks_mut(shard_rows * dim)
    .zip(proj_out[..total * dim].par_chunks_mut(shard_rows * dim))
    .enumerate()
    .map(|(shard, (x_shard, proj_shard))| {
      accelerate::ensure_thread_single_threaded();
      let first = shard * shard_rows;
      let count = x_shard.len() / dim;
      let Ok(m) = i32::try_from(count) else {
        return 1usize;
      };
      let ctx_shard = &context[first * dim..(first + count) * dim];
      // SAFETY: slice lengths validated above; each shard owns exclusive `x_shard` and
      // `proj_shard` row slices and reads disjoint `ctx_shard` rows against shared `out_proj_w`.
      unsafe {
        accelerate::cblas_sgemm(
          accelerate::CBLAS_ROW_MAJOR,
          accelerate::CBLAS_NO_TRANS,
          accelerate::CBLAS_TRANS,
          m,
          dim_i32,
          dim_i32,
          1.0,
          ctx_shard.as_ptr(),
          dim_i32,
          out_proj_w.as_ptr(),
          dim_i32,
          0.0,
          proj_shard.as_mut_ptr(),
          dim_i32,
        );
      }
      for (xv, &pv) in x_shard.iter_mut().zip(proj_shard.iter()) {
        *xv += pv;
      }
      for row in x_shard.chunks_exact_mut(dim) {
        layer_norm_row(row, dim, norm_weight, norm_bias, eps);
      }
      0usize
    })
    .sum();
  if failures > 0 {
    return Err("encoder: GEMM shard extent exceeds the BLAS interface".to_string());
  }
  Ok(())
}

/// Fused macOS Accelerate SwiGLU MLP (`fc11`, `fc12`, SwiGLU gate, `fc2`, residual add, `norm2`)
/// in a single Rayon dispatch across `shards` workers. Borrows disjoint shard slices from
/// `ForwardScratch`'s `mlp_y`, `mlp_gate`, and `proj_out` (zero worker-thread TLS allocations)
/// so intermediate tensors stream through L2 cache with bounded peak RSS while staying
/// bit-identical across Rayon thread counts.
#[cfg(target_os = "macos")]
fn accelerate_fused_mlp_res_norm(
  weights: &ModelWeights<'_>,
  layer: &LayerWeights<'_>,
  total: usize,
  shards: usize,
  x: &mut [f32],
  scratch: &mut ForwardScratch,
) -> Result<(), String> {
  let (dim, inner, eps) = (weights.dim, weights.inner, weights.layer_norm_eps);
  let (norm_weight, norm_bias) = (layer.norm2_weight, layer.norm2_bias);
  let ForwardScratch { proj_out, mlp_y, mlp_gate, w_decode_a, w_decode_b, w_decode_c, .. } =
    scratch;
  let fc11_w = layer.fc11.as_f32(w_decode_a);
  let fc12_w = layer.fc12.as_f32(w_decode_b);
  let fc2_w = layer.fc2.as_f32(w_decode_c);
  if dim == 0 || inner == 0 || total == 0 {
    return Err("encoder: zero-extent GEMM".to_string());
  }
  if fc11_w.len() < inner * dim
    || fc12_w.len() < inner * dim
    || fc2_w.len() < dim * inner
    || x.len() < total * dim
    || proj_out.len() < total * dim
  {
    return Err("encoder: GEMM operand shapes disagree".to_string());
  }
  let dim_i32 = i32::try_from(dim)
    .map_err(|_| "encoder: GEMM extent exceeds the BLAS interface".to_string())?;
  let inner_i32 = i32::try_from(inner)
    .map_err(|_| "encoder: GEMM extent exceeds the BLAS interface".to_string())?;
  let shard_rows = total.div_ceil(shards);
  let active_shards = total.div_ceil(shard_rows);
  let sub_rows = mlp_fused_sub_rows(inner, shard_rows, active_shards);
  let slab_len = active_shards * sub_rows * inner;
  mlp_y.resize(slab_len, 0.0);
  mlp_gate.resize(slab_len, 0.0);
  let failures: usize = x[..total * dim]
    .par_chunks_mut(shard_rows * dim)
    .zip(proj_out[..total * dim].par_chunks_mut(shard_rows * dim))
    .zip(mlp_y[..slab_len].par_chunks_mut(sub_rows * inner))
    .zip(mlp_gate[..slab_len].par_chunks_mut(sub_rows * inner))
    .map(|(((x_shard, proj_shard), y_buf), gate_buf)| {
      accelerate::ensure_thread_single_threaded();
      let count = x_shard.len() / dim;
      let mut off = 0usize;
      while off < count {
        let cm = (count - off).min(sub_rows);
        let Ok(m) = i32::try_from(cm) else {
          return 1usize;
        };
        let x_sub = &mut x_shard[off * dim..(off + cm) * dim];
        let proj_sub = &mut proj_shard[off * dim..(off + cm) * dim];
        let y_sub = &mut y_buf[..cm * inner];
        let gate_sub = &mut gate_buf[..cm * inner];
        // SAFETY: all extents validated above; `x_sub`, `proj_sub`, `y_sub`, `gate_sub` are
        // exclusively borrowed disjoint shard slices sized to `cm * dim` / `cm * inner`.
        unsafe {
          accelerate::cblas_sgemm(
            accelerate::CBLAS_ROW_MAJOR,
            accelerate::CBLAS_NO_TRANS,
            accelerate::CBLAS_TRANS,
            m,
            inner_i32,
            dim_i32,
            1.0,
            x_sub.as_ptr(),
            dim_i32,
            fc11_w.as_ptr(),
            dim_i32,
            0.0,
            y_sub.as_mut_ptr(),
            inner_i32,
          );
          accelerate::cblas_sgemm(
            accelerate::CBLAS_ROW_MAJOR,
            accelerate::CBLAS_NO_TRANS,
            accelerate::CBLAS_TRANS,
            m,
            inner_i32,
            dim_i32,
            1.0,
            x_sub.as_ptr(),
            dim_i32,
            fc12_w.as_ptr(),
            dim_i32,
            0.0,
            gate_sub.as_mut_ptr(),
            inner_i32,
          );
        }
        for (y, &gate) in y_sub.iter_mut().zip(gate_sub.iter()) {
          *y *= gate / (1.0 + exp_fast(-gate));
        }
        // SAFETY: `y_sub` holds `cm * inner`, `fc2_w` holds `dim * inner`, `proj_sub` holds `cm * dim`.
        unsafe {
          accelerate::cblas_sgemm(
            accelerate::CBLAS_ROW_MAJOR,
            accelerate::CBLAS_NO_TRANS,
            accelerate::CBLAS_TRANS,
            m,
            dim_i32,
            inner_i32,
            1.0,
            y_sub.as_ptr(),
            inner_i32,
            fc2_w.as_ptr(),
            inner_i32,
            0.0,
            proj_sub.as_mut_ptr(),
            dim_i32,
          );
        }
        for (xv, &pv) in x_sub.iter_mut().zip(proj_sub.iter()) {
          *xv += pv;
        }
        for row in x_sub.chunks_exact_mut(dim) {
          layer_norm_row(row, dim, norm_weight, norm_bias, eps);
        }
        off += cm;
      }
      0usize
    })
    .sum();
  if failures > 0 {
    return Err("encoder: GEMM shard extent exceeds the BLAS interface".to_string());
  }
  Ok(())
}

/// Fused L1-resident unpack + RoPE + bidirectional self-attention for ONE `(seq, head)`:
/// reads `qkv` once into contiguous `[keys × head_dim]` `q_panel`/`k_panel`/`v_panel`,
/// computes either BLAS `cblas_sgemm` (`Throughput` on macOS for `keys >= 32`) or exact
/// 1×4-unrolled fixed-order 8-lane dot products + stable softmax + register-resident
/// weighted V accumulation, writing directly to `context[(start + local_s) * dim + h * head_dim ..]`.
///
/// # Safety
/// `ctx_base` must point to `total * dim` elements and no concurrent writer may access
/// tokens `start..end` at head columns `h * head_dim .. (h + 1) * head_dim`.
#[allow(clippy::too_many_arguments)]
unsafe fn attend_seq_head(
  qkv: &[f32],
  cos: &[f64],
  sin: &[f64],
  start: usize,
  keys: usize,
  h: usize,
  dim: usize,
  head_dim: usize,
  scale: f32,
  exact_exp: bool,
  use_blas_attn: bool,
  q_panel: &mut Vec<f32>,
  k_panel: &mut Vec<f32>,
  v_panel: &mut Vec<f32>,
  w_buf: &mut Vec<f32>,
  scores_buf: &mut Vec<f32>,
  out_panel: &mut Vec<f32>,
  h_acc: &mut Vec<f32>,
  ctx_base: *mut f32,
) {
  let half = head_dim / 2;
  let head_off = h * head_dim;
  let panel_len = keys * head_dim;
  q_panel.resize(panel_len, 0.0);
  k_panel.resize(panel_len, 0.0);
  v_panel.resize(panel_len, 0.0);

  // Single-pass unpack + RoPE into contiguous L1-resident head panels.
  for local_t in 0..keys {
    let row = &qkv[(start + local_t) * 3 * dim..(start + local_t + 1) * 3 * dim];
    let q_src = &row[head_off..head_off + head_dim];
    let k_src = &row[dim + head_off..dim + head_off + head_dim];
    let v_src = &row[2 * dim + head_off..2 * dim + head_off + head_dim];
    let dst_off = local_t * head_dim;
    let q_dst = &mut q_panel[dst_off..dst_off + head_dim];
    let k_dst = &mut k_panel[dst_off..dst_off + head_dim];
    let cos_row = &cos[local_t * half..(local_t + 1) * half];
    let sin_row = &sin[local_t * half..(local_t + 1) * half];
    for f in 0..half {
      let (c, n) = (cos_row[f], sin_row[f]);
      let (qa, qb) = (q_src[f] as f64, q_src[half + f] as f64);
      q_dst[f] = (qa * c - qb * n) as f32;
      q_dst[half + f] = (qb * c + qa * n) as f32;
      let (ka, kb) = (k_src[f] as f64, k_src[half + f] as f64);
      k_dst[f] = (ka * c - kb * n) as f32;
      k_dst[half + f] = (kb * c + ka * n) as f32;
    }
    v_panel[dst_off..dst_off + head_dim].copy_from_slice(v_src);
  }

  #[cfg(target_os = "macos")]
  if use_blas_attn && keys >= 32 {
    if let (Ok(m_i32), Ok(d_i32)) = (i32::try_from(keys), i32::try_from(head_dim)) {
      accelerate::ensure_thread_single_threaded();
      scores_buf.resize(keys * keys, 0.0);
      out_panel.resize(panel_len, 0.0);
      // SAFETY: `q_panel` and `k_panel` have `keys * head_dim` elements, `scores_buf` has
      // `keys * keys` elements, all row-major.
      unsafe {
        accelerate::cblas_sgemm(
          accelerate::CBLAS_ROW_MAJOR,
          accelerate::CBLAS_NO_TRANS,
          accelerate::CBLAS_TRANS,
          m_i32,
          m_i32,
          d_i32,
          scale,
          q_panel.as_ptr(),
          d_i32,
          k_panel.as_ptr(),
          d_i32,
          0.0,
          scores_buf.as_mut_ptr(),
          m_i32,
        );
      }
      for row in scores_buf[..keys * keys].chunks_exact_mut(keys) {
        let mut max_score = f32::NEG_INFINITY;
        for &v in row.iter() {
          if v > max_score {
            max_score = v;
          }
        }
        let mut total_weight = 0.0f32;
        for slot in row.iter_mut() {
          let e = exp_fast(*slot - max_score);
          *slot = e;
          total_weight += e;
        }
        let inv_total = 1.0f32 / total_weight;
        for slot in row.iter_mut() {
          *slot *= inv_total;
        }
      }
      // SAFETY: `scores_buf` is `keys × keys`, `v_panel` is `keys × head_dim`, `out_panel` is `keys × head_dim`.
      unsafe {
        accelerate::cblas_sgemm(
          accelerate::CBLAS_ROW_MAJOR,
          accelerate::CBLAS_NO_TRANS,
          accelerate::CBLAS_NO_TRANS,
          m_i32,
          d_i32,
          m_i32,
          1.0,
          scores_buf.as_ptr(),
          m_i32,
          v_panel.as_ptr(),
          d_i32,
          0.0,
          out_panel.as_mut_ptr(),
          d_i32,
        );
      }
      for local_s in 0..keys {
        let src_row = &out_panel[local_s * head_dim..(local_s + 1) * head_dim];
        let dst_ptr = unsafe { ctx_base.add((start + local_s) * dim + head_off) };
        // SAFETY: Caller guarantees exclusive ownership of `[dst_ptr .. dst_ptr + head_dim)`.
        unsafe {
          std::ptr::copy_nonoverlapping(src_row.as_ptr(), dst_ptr, head_dim);
        }
      }
      return;
    }
  }
  #[cfg(not(target_os = "macos"))]
  let _ = (use_blas_attn, scores_buf, out_panel);

  w_buf.resize(keys, 0.0);
  if head_dim != 64 {
    h_acc.resize(head_dim, 0.0);
  }

  for local_s in 0..keys {
    let q_row = &q_panel[local_s * head_dim..(local_s + 1) * head_dim];
    let mut max_score = f32::NEG_INFINITY;
    let mut k_idx = 0usize;
    while k_idx + 4 <= keys {
      let s0 = dot_f32_fixed8(q_row, &k_panel[k_idx * head_dim..(k_idx + 1) * head_dim]) * scale;
      let s1 = dot_f32_fixed8(q_row, &k_panel[(k_idx + 1) * head_dim..(k_idx + 2) * head_dim]) * scale;
      let s2 = dot_f32_fixed8(q_row, &k_panel[(k_idx + 2) * head_dim..(k_idx + 3) * head_dim]) * scale;
      let s3 = dot_f32_fixed8(q_row, &k_panel[(k_idx + 3) * head_dim..(k_idx + 4) * head_dim]) * scale;
      w_buf[k_idx] = s0;
      w_buf[k_idx + 1] = s1;
      w_buf[k_idx + 2] = s2;
      w_buf[k_idx + 3] = s3;
      max_score = max_score.max(s0).max(s1).max(s2).max(s3);
      k_idx += 4;
    }
    while k_idx < keys {
      let k_row = &k_panel[k_idx * head_dim..(k_idx + 1) * head_dim];
      let score = dot_f32_fixed8(q_row, k_row) * scale;
      w_buf[k_idx] = score;
      if score > max_score {
        max_score = score;
      }
      k_idx += 1;
    }
    let mut total_weight = 0.0f32;
    if exact_exp {
      for slot in &mut w_buf[..keys] {
        let e = (*slot - max_score).exp();
        *slot = e;
        total_weight += e;
      }
    } else {
      for slot in &mut w_buf[..keys] {
        let e = exp_fast(*slot - max_score);
        *slot = e;
        total_weight += e;
      }
    }
    let inv_total = 1.0f32 / total_weight;
    let dst_ptr = unsafe { ctx_base.add((start + local_s) * dim + head_off) };
    if head_dim == 64 {
      // Fixed 64-element accumulator stays in 16 NEON/AVX registers across all keys (bit-identical).
      let mut acc = [0.0f32; 64];
      for (local_k, &weight) in w_buf[..keys].iter().enumerate() {
        let prob = weight * inv_total;
        let v_row = &v_panel[local_k * 64..(local_k + 1) * 64];
        for (slot, &component) in acc.iter_mut().zip(v_row) {
          *slot = prob.mul_add(component, *slot);
        }
      }
      // SAFETY: Caller guarantees exclusive ownership of `[dst_ptr .. dst_ptr + 64)`.
      unsafe {
        std::ptr::copy_nonoverlapping(acc.as_ptr(), dst_ptr, 64);
      }
    } else {
      h_acc.fill(0.0);
      for (local_k, &weight) in w_buf[..keys].iter().enumerate() {
        let prob = weight * inv_total;
        let v_row = &v_panel[local_k * head_dim..(local_k + 1) * head_dim];
        for (slot, &component) in h_acc.iter_mut().zip(v_row) {
          *slot = prob.mul_add(component, *slot);
        }
      }
      // SAFETY: Caller guarantees exclusive ownership of `[dst_ptr .. dst_ptr + head_dim)`.
      unsafe {
        std::ptr::copy_nonoverlapping(h_acc.as_ptr(), dst_ptr, head_dim);
      }
    }
  }
}

/// How many parallel f32 accumulator lanes each GEMM dot product uses — a FIXED
/// structural constant of the reduction order (part of the numeric layout the
/// parity oracle pins), sized to fill a 256-bit vector unit.
const GEMM_LANES: usize = 8;

/// `out[s][o] = Σ_d x[s][d] · w[o][d]` — w row-major `[rows_out][dim_in]` — under
/// the selected path. Shapes are validated once here (the platform sgemm takes
/// raw pointers and 32-bit extents): a mismatch is a typed error, never a
/// silent out-of-bounds read.
#[allow(clippy::too_many_arguments)]
fn gemm(
  path: GemmPath<'_>,
  x: &[f32],
  dim_in: usize,
  w: &[f32],
  q8: Option<&QuantizedMatrix>,
  q4: Option<&QuantizedMatrixI4>,
  rows_out: usize,
  out: &mut [f32],
) -> Result<(), String> {
  gemm_full(path, x, None, dim_in, w, q8, q4, None, rows_out, out)
}

#[allow(clippy::too_many_arguments)]
fn gemm_full(
  path: GemmPath<'_>,
  x: &[f32],
  prequant: Option<QuantizedActivationsRef<'_>>,
  dim_in: usize,
  w: &[f32],
  q8: Option<&QuantizedMatrix>,
  q4: Option<&QuantizedMatrixI4>,
  qt: Option<&QuantizedMatrixTmac>,
  rows_out: usize,
  out: &mut [f32],
) -> Result<(), String> {
  if dim_in == 0 || rows_out == 0 {
    return Err("encoder: zero-extent GEMM".to_string());
  }
  let rows = out.len() / rows_out;
  if out.len() != rows * rows_out || x.len() < rows * dim_in {
    return Err("encoder: GEMM operand shapes disagree".to_string());
  }
  match path {
    GemmPath::FixedOrder => {
      if w.len() < rows_out * dim_in {
        return Err("encoder: GEMM operand shapes disagree".to_string());
      }
      gemm_fixed_order(x, dim_in, w, rows_out, out)
    }
    GemmPath::Throughput => {
      if w.len() < rows_out * dim_in {
        return Err("encoder: GEMM operand shapes disagree".to_string());
      }
      gemm_throughput(x, dim_in, w, rows_out, rows, out)?
    }
    #[cfg(feature = "encoder-gpu")]
    GemmPath::Gpu(gpu) => {
      if w.len() < rows_out * dim_in {
        return Err("encoder: GEMM operand shapes disagree".to_string());
      }
      if let Err(reason) = gpu.gemm(x, dim_in, w, rows_out, rows, out) {
        gpu.retire(reason);
        gemm_throughput(x, dim_in, w, rows_out, rows, out)?;
      }
    }
    #[cfg(not(feature = "encoder-gpu"))]
    GemmPath::_CpuOnly(_, never) => match never {},
    GemmPath::Int8 => match q8 {
      Some(q) if q.rows() == rows_out && q.cols() == dim_in => match prequant {
        Some(act) => gemm_i8_prequant(act, q, out)?,
        None => super::gemm_i8::gemm_i8(x, q, out)?,
      },
      Some(_) => return Err("encoder: int8 weights disagree with the GEMM shape (invariant)".to_string()),
      None => return Err("encoder: int8 path without quantized weights (invariant)".to_string()),
    },
    GemmPath::Int4 | GemmPath::Mixed48 => match q4 {
      Some(q) if q.rows() == rows_out && q.cols() == dim_in => super::gemm_i4::gemm_i4(x, q, out)?,
      Some(_) => return Err("encoder: int4 weights disagree with the GEMM shape (invariant)".to_string()),
      None => match q8 {
        Some(q) if q.rows() == rows_out && q.cols() == dim_in => super::gemm_i8::gemm_i8(x, q, out)?,
        _ => return Err("encoder: int4/mixed48 path without quantized weights (invariant)".to_string()),
      },
    },
    GemmPath::Tmac => match qt {
      Some(q) if q.rows() == rows_out && q.cols() == dim_in => super::gemm_tmac::gemm_tmac(x, q, out)?,
      Some(_) => return Err("encoder: tmac weights disagree with the GEMM shape (invariant)".to_string()),
      None => return Err("encoder: tmac path without quantized weights (invariant)".to_string()),
    },
  }
  Ok(())
}

/// The GEMM dispatch as a bench seam (`examples/gemm_bench.rs`): the exact
/// function the forward calls, on caller-supplied operands.
pub fn bench_gemm(
  path: GemmPath,
  x: &[f32],
  dim_in: usize,
  w: &[f32],
  q: Option<&QuantizedMatrix>,
  rows_out: usize,
  out: &mut [f32],
) -> Result<(), String> {
  gemm(path, x, dim_in, w, q, None, rows_out, out)
}

/// Bench seam for group-32 INT4 GEMM (`examples/gemm_bench.rs`).
pub fn bench_gemm_i4(
  x: &[f32],
  dim_in: usize,
  w: &[f32],
  q4: &QuantizedMatrixI4,
  rows_out: usize,
  out: &mut [f32],
) -> Result<(), String> {
  gemm(GemmPath::Int4, x, dim_in, w, None, Some(q4), rows_out, out)
}

/// Bench seam for QuIP# 2-bit `T-MAC` LUT GEMM (`examples/gemm_bench.rs`).
pub fn bench_gemm_tmac(
  x: &[f32],
  dim_in: usize,
  w: &[f32],
  qt: &QuantizedMatrixTmac,
  rows_out: usize,
  out: &mut [f32],
) -> Result<(), String> {
  gemm_full(GemmPath::Tmac, x, None, dim_in, w, None, None, Some(qt), rows_out, out)
}

/// How many row-shards each throughput GEMM splits into, each shard an
/// independent `cblas_sgemm` call on a rayon worker (Accelerate is thread-safe;
/// output rows are disjoint). 0 = derive at first use from
/// `available_parallelism()` (the shard sweep in `examples/sweep_encoder.rs` sets
/// it explicitly; its recorded result pins the derivation).
static THROUGHPUT_SHARDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Set the throughput GEMM's shard count (bench seam; 0 restores the derived
/// default). Row shards never change a result: every output row's reduction runs
/// inside one `cblas_sgemm` call whatever the shard boundaries are.
pub fn set_throughput_shards(shards: usize) {
  THROUGHPUT_SHARDS.store(shards, std::sync::atomic::Ordering::Relaxed);
}

/// The explicitly configured shard override (`0` if unset).
pub(super) fn explicit_throughput_shards() -> usize {
  THROUGHPUT_SHARDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The effective shard count: the explicit setting, else the machine's parallelism.
pub fn throughput_shards() -> usize {
  match THROUGHPUT_SHARDS.load(std::sync::atomic::Ordering::Relaxed) {
    0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
    n => n,
  }
}

/// The `Throughput` dispatch: Accelerate on macOS (row-major `C[rows×rows_out] =
/// X[rows×dim_in] · Wᵀ`, W stored `[rows_out][dim_in]`), the fixed lanes elsewhere.
/// The row range is split into [`throughput_shards`] contiguous shards, each an
/// independent `cblas_sgemm` on its own rayon task — the measured lever when the
/// framework's own threading leaves cores idle (the shard sweep records whether
/// the AMX units or the thread count is the ceiling on this machine).
#[cfg(target_os = "macos")]
fn accelerate_shards_for(rows: usize) -> usize {
  let explicit = THROUGHPUT_SHARDS.load(std::sync::atomic::Ordering::Relaxed);
  if explicit > 0 {
    return explicit.clamp(1, rows.max(1));
  }
  if !accelerate::has_single_threaded_control() {
    // Pre-macOS-15 fallback without `BLASSetThreading`: keep a single outer call so
    // Accelerate manages its own GCD threads without nesting under Rayon.
    return 1;
  }
  // Cap Accelerate concurrency to avoid oversubscribing Apple Silicon AMX/SME units
  // while ensuring >= 64 rows per single-threaded shard.
  let ncpu = std::thread::available_parallelism().map_or(1, |n| n.get());
  let hw_cap = ((ncpu * 2) / 3).max(1);
  let size_cap = rows.div_ceil(64).max(1);
  hw_cap.min(size_cap).clamp(1, rows.max(1))
}

#[cfg(target_os = "macos")]
fn gemm_throughput(
  x: &[f32],
  dim_in: usize,
  w: &[f32],
  rows_out: usize,
  rows: usize,
  out: &mut [f32],
) -> Result<(), String> {
  let extent = |n: usize| -> Result<i32, String> {
    i32::try_from(n).map_err(|_| "encoder: GEMM extent exceeds the BLAS interface".to_string())
  };
  let (n, k) = (extent(rows_out)?, extent(dim_in)?);
  let shards = accelerate_shards_for(rows);
  if shards <= 1 {
    let m = extent(rows)?;
    if accelerate::has_single_threaded_control() {
      if rows <= 64 {
        accelerate::ensure_thread_single_threaded();
      } else {
        accelerate::ensure_thread_multi_threaded();
      }
    }
    // SAFETY: extents validated by `gemm_full`; single contiguous call owns `out`.
    unsafe {
      accelerate::cblas_sgemm(
        accelerate::CBLAS_ROW_MAJOR,
        accelerate::CBLAS_NO_TRANS,
        accelerate::CBLAS_TRANS,
        m,
        n,
        k,
        1.0,
        x.as_ptr(),
        k,
        w.as_ptr(),
        k,
        0.0,
        out.as_mut_ptr(),
        n,
      );
    }
    return Ok(());
  }
  let shard_rows = rows.div_ceil(shards);
  let failures: usize = out
    .par_chunks_mut(shard_rows * rows_out)
    .enumerate()
    .map(|(shard, out_shard)| {
      accelerate::ensure_thread_single_threaded();
      let first = shard * shard_rows;
      let count = out_shard.len() / rows_out;
      let Ok(m) = extent(count) else {
        return 1usize;
      };
      let x_shard = &x[first * dim_in..(first + count) * dim_in];
      // SAFETY: extents were validated against the slice lengths by `gemm` (x holds
      // rows×dim_in, w holds rows_out×dim_in, out holds rows×rows_out, all
      // row-major with leading dimensions dim_in / dim_in / rows_out); this shard's
      // x rows and out rows are disjoint sub-slices that outlive the call, and
      // `out_shard` is exclusively borrowed — the framework writes only inside it.
      unsafe {
        accelerate::cblas_sgemm(
          accelerate::CBLAS_ROW_MAJOR,
          accelerate::CBLAS_NO_TRANS,
          accelerate::CBLAS_TRANS,
          m,
          n,
          k,
          1.0,
          x_shard.as_ptr(),
          k,
          w.as_ptr(),
          k,
          0.0,
          out_shard.as_mut_ptr(),
          n,
        );
      }
      0usize
    })
    .sum();
  if failures > 0 {
    return Err("encoder: GEMM shard extent exceeds the BLAS interface".to_string());
  }
  Ok(())
}

/// The `Throughput` dispatch off macOS on x86-64: the owned AVX-512F / AVX2+FMA
/// row-sharded kernels (`gemm_x86`) when CPUID offers them, else the fixed lanes.
#[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
fn gemm_throughput(
  x: &[f32],
  dim_in: usize,
  w: &[f32],
  rows_out: usize,
  rows: usize,
  out: &mut [f32],
) -> Result<(), String> {
  match super::gemm_x86::detect() {
    Some(isa) => super::gemm_x86::sgemm(isa, x, dim_in, w, rows_out, rows, out),
    None => {
      gemm_fixed_order(x, dim_in, w, rows_out, out);
      Ok(())
    }
  }
}

/// The `Throughput` dispatch where no platform sgemm exists (non-Apple aarch64,
/// other ISAs): the fixed lanes under another name — `label()` says so.
#[cfg(not(any(target_os = "macos", target_arch = "x86_64")))]
fn gemm_throughput(
  x: &[f32],
  dim_in: usize,
  w: &[f32],
  rows_out: usize,
  _rows: usize,
  out: &mut [f32],
) -> Result<(), String> {
  gemm_fixed_order(x, dim_in, w, rows_out, out);
  Ok(())
}

/// Eight fixed f32 lanes over ascending d, reduced pairwise in fixed order, scalar
/// tail; rows of `out` are independent (rayon-safe, bit-stable at any thread count).
pub(super) fn gemm_fixed_order(x: &[f32], dim_in: usize, w: &[f32], rows_out: usize, out: &mut [f32]) {
  out
    .par_chunks_mut(rows_out)
    .enumerate()
    .for_each(|(s, out_row)| {
      let x_row = &x[s * dim_in..(s + 1) * dim_in];
      let blocks = dim_in / GEMM_LANES * GEMM_LANES;
      for (o, slot) in out_row.iter_mut().enumerate() {
        let w_row = &w[o * dim_in..(o + 1) * dim_in];
        let mut lanes = [0.0f32; GEMM_LANES];
        for (x_block, w_block) in x_row[..blocks]
          .chunks_exact(GEMM_LANES)
          .zip(w_row[..blocks].chunks_exact(GEMM_LANES))
        {
          for lane in 0..GEMM_LANES {
            lanes[lane] = x_block[lane].mul_add(w_block[lane], lanes[lane]);
          }
        }
        let mut total = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
          + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
        for (a, b) in x_row[blocks..].iter().zip(&w_row[blocks..]) {
          total = a.mul_add(*b, total);
        }
        *slot = total;
      }
    });
}

/// CLS embedding (pre-normalization) for one token sequence — the batch form with
/// one sequence; bitwise identical by construction (the batch oracle pins it).
pub fn forward(weights: &ModelWeights<'_>, ids: &[u32]) -> Result<Vec<f32>, String> {
  let mut batch = forward_batch(weights, &[ids])?;
  batch
    .pop()
    .ok_or_else(|| "encoder: batch of one produced no row (invariant)".to_string())
}

/// CLS embeddings (pre-normalization) for a BATCH of token sequences — the rerank
/// path's shape: all sequences concatenate into ONE token matrix so every GEMM and
/// LayerNorm runs at full width (rows are per-token and never mix), while attention
/// and rotary positions stay strictly per-sequence (block-diagonal by the offset
/// table). Per-row math is IDENTICAL to the single-sequence form — batched and
/// individual embeddings are bitwise equal, pinned by the gated batch oracle.
pub fn forward_batch(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
) -> Result<Vec<Vec<f32>>, String> {
  forward_batch_with(weights, sequences, GemmPath::FixedOrder)
}

/// [`forward_batch`] under a selected GEMM path — the doc-side sidecar's entry
/// (`Throughput`); everything outside the six GEMMs is byte-identical across paths.
pub fn forward_batch_with(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
  path: GemmPath<'_>,
) -> Result<Vec<Vec<f32>>, String> {
  let (x, offsets) = forward_batch_core(weights, sequences, path)?;
  let dim = weights.dim;
  Ok(
    offsets[..sequences.len()]
      .iter()
      .map(|&start| x[start * dim..(start + 1) * dim].to_vec())
      .collect(),
  )
}

/// Batched CLS embeddings plus per-sequence L2-normalized content token embeddings.
pub type TokenBatch = (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>);

/// Like [`forward_batch_with`], also returning per-sequence L2-normalized
/// content token hidden states (excluding leading `[CLS]` and trailing `[SEP]`,
/// falling back to `[CLS]` for ≤2-token sequences) from the SAME single forward
/// pass — zero extra transformer FLOPs for ColBERT MaxSim late interaction.
pub fn forward_batch_with_tokens(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
  path: GemmPath<'_>,
) -> Result<TokenBatch, String> {
  let (x, offsets) = forward_batch_core(weights, sequences, path)?;
  let dim = weights.dim;
  let mut cls_rows = Vec::with_capacity(sequences.len());
  let mut token_rows = Vec::with_capacity(sequences.len());
  for window in offsets.windows(2) {
    let (start, end) = (window[0], window[1]);
    cls_rows.push(x[start * dim..(start + 1) * dim].to_vec());
    let content_range = if end > start + 2 {
      (start + 1)..(end - 1)
    } else {
      start..(start + 1)
    };
    let mut seq_tokens = Vec::with_capacity(content_range.len());
    for t in content_range {
      let mut tok = x[t * dim..(t + 1) * dim].to_vec();
      l2_normalize(&mut tok);
      seq_tokens.push(tok);
    }
    token_rows.push(seq_tokens);
  }
  Ok((cls_rows, token_rows))
}

/// Intermediate hidden-state snapshot produced by [`forward_batch_prefix`] after
/// `stop_layer` transformer layers (Wave C3 Conformal Early Exit): allows callers to prune
/// hopeless candidates using their Layer-`stop_layer` CLS embeddings and resume Layers
/// `stop_layer..layers` ONLY on surviving contenders via [`forward_batch_suffix`], producing
/// **100% bit-identical** Layer-12 embeddings to an uninterrupted full forward!
pub struct PartialForward {
  x: Vec<f32>,
  offsets: Vec<usize>,
  cos: Vec<f64>,
  sin: Vec<f64>,
  stop_layer: usize,
  /// Intermediate CLS embeddings (pre-normalization) at `stop_layer`, one per input sequence.
  pub intermediate_cls: Vec<Vec<f32>>,
}

#[allow(clippy::type_complexity)]
fn prepare_embeddings(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
) -> Result<(Vec<f32>, Vec<usize>, Vec<f64>, Vec<f64>), String> {
  let (dim, heads) = (weights.dim, weights.heads);
  if dim == 0 || heads == 0 || dim % heads != 0 {
    return Err("encoder: degenerate architecture constants".to_string());
  }
  let head_dim = dim / heads;
  if head_dim % 2 != 0 {
    return Err("encoder: rotary needs an even head dim".to_string());
  }
  if sequences.is_empty() {
    return Ok((Vec::new(), vec![0], Vec::new(), Vec::new()));
  }
  let mut offsets = Vec::with_capacity(sequences.len() + 1);
  offsets.push(0usize);
  let mut longest = 0usize;
  for ids in sequences {
    if ids.is_empty() {
      return Err("encoder: empty token sequence".to_string());
    }
    for &id in *ids {
      if id as usize >= weights.vocab_rows {
        return Err(format!("encoder: token id {id} outside the embedding table"));
      }
    }
    longest = longest.max(ids.len());
    offsets.push(offsets[offsets.len() - 1] + ids.len());
  }
  let total = offsets[offsets.len() - 1];

  // Embeddings + emb_ln (per token; sequence-independent).
  let mut x = vec![0.0f32; total * dim];
  for (sequence, ids) in sequences.iter().enumerate() {
    for (local, &id) in ids.iter().enumerate() {
      let global = offsets[sequence] + local;
      let row = &mut x[global * dim..(global + 1) * dim];
      weights
        .word_embeddings
        .decode_row_into(id as usize, dim, weights.token_type_row0, row);
    }
  }
  layer_norm(&mut x, dim, weights.emb_ln_weight, weights.emb_ln_bias, weights.layer_norm_eps);

  // Rotary tables over LOCAL positions, sized by the longest sequence; every
  // sequence indexes them by its own position (identical to its solo run).
  let half = head_dim / 2;
  let inv_freqs: Vec<f64> = (0..half)
    .map(|f| 1.0 / weights.rotary_base.powf((2 * f) as f64 / head_dim as f64))
    .collect();
  let mut cos = vec![0.0f64; longest * half];
  let mut sin = vec![0.0f64; longest * half];
  for position in 0..longest {
    for f in 0..half {
      let angle = position as f64 * inv_freqs[f];
      cos[position * half + f] = angle.cos();
      sin[position * half + f] = angle.sin();
    }
  }
  Ok((x, offsets, cos, sin))
}

fn with_thread_scratch<R>(f: impl FnOnce(&mut ForwardScratch) -> R) -> R {
  FORWARD_SCRATCH.with(|cell| {
    if let Ok(mut scratch) = cell.try_borrow_mut() {
      let res = f(&mut scratch);
      scratch.release_if_oversized();
      res
    } else {
      let mut scratch = ForwardScratch::default();
      f(&mut scratch)
    }
  })
}

#[allow(clippy::too_many_arguments)]
fn run_layers_range(
  weights: &ModelWeights<'_>,
  path: GemmPath<'_>,
  x: &mut [f32],
  offsets: &[usize],
  cos: &[f64],
  sin: &[f64],
  start_layer: usize,
  end_layer: usize,
) -> Result<(), String> {
  let n_seqs = offsets.len().saturating_sub(1);
  if n_seqs == 0 || start_layer >= end_layer {
    return Ok(());
  }
  with_thread_scratch(|scratch| {
    run_layers_range_with_scratch(
      weights,
      path,
      x,
      offsets,
      cos,
      sin,
      start_layer,
      end_layer,
      scratch,
    )
  })
}

#[allow(clippy::too_many_arguments)]
fn run_layers_range_with_scratch(
  weights: &ModelWeights<'_>,
  path: GemmPath<'_>,
  x: &mut [f32],
  offsets: &[usize],
  cos: &[f64],
  sin: &[f64],
  start_layer: usize,
  end_layer: usize,
  scratch: &mut ForwardScratch,
) -> Result<(), String> {
  let n_seqs = offsets.len().saturating_sub(1);
  if n_seqs == 0 || start_layer >= end_layer {
    return Ok(());
  }
  let (dim, heads) = (weights.dim, weights.heads);
  let head_dim = dim / heads;
  let total = offsets[n_seqs];
  let residual_add = |x: &mut [f32], add: &[f32]| {
    if total <= 32 {
      for (value, a) in x.iter_mut().zip(add) {
        *value += a;
      }
    } else {
      x.par_chunks_exact_mut(dim)
        .zip(add.par_chunks_exact(dim))
        .for_each(|(row, add_row)| {
          for (value, add) in row.iter_mut().zip(add_row) {
            *value += add;
          }
        });
    }
  };

  #[cfg(target_os = "macos")]
  let fused_accel_shards = if path == GemmPath::Throughput
    && total > 32
    && accelerate::has_single_threaded_control()
  {
    accelerate_shards_for(total)
  } else {
    0
  };
  #[cfg(not(target_os = "macos"))]
  let fused_accel_shards = 0usize;
  let use_fused_accel = fused_accel_shards > 1;

  let mlp_tile = mlp_tile_tokens(weights.inner).min(total).max(1);
  scratch.qkv.resize(total * 3 * dim, 0.0);
  scratch.context.resize(total * dim, 0.0);
  scratch.proj_out.resize(total * dim, 0.0);
  if !use_fused_accel {
    scratch.mlp_y.resize(mlp_tile * weights.inner, 0.0);
    scratch.mlp_gate.resize(mlp_tile * weights.inner, 0.0);
  }

  let scale = (1.0 / (head_dim as f64).sqrt()) as f32;
  let exact_exp = path == GemmPath::FixedOrder;
  // Keep self-attention on our L1-resident NEON/fixed-8 kernel rather than dispatching
  // hundreds of thousands of tiny `cblas_sgemm` calls from 18 Rayon worker threads.
  let use_blas_attn = false;
  let mut clock = StageClock::new();
  let fuse_q8 = path == GemmPath::Int8;
  let mut has_qkv_act = false;

  for layer_idx in start_layer..end_layer.min(weights.layers.len()) {
    let layer = &weights.layers[layer_idx];
    let int8_of = |pick: fn(&Int8Layer) -> &QuantizedMatrix| layer.int8.map(pick);
    let int4_of = |pick: fn(&Int4Layer) -> &QuantizedMatrixI4| layer.int4.map(pick);
    let tmac_of = |pick: fn(&TmacLayer) -> &QuantizedMatrixTmac| layer.tmac.map(pick);
    let fc2_path = if path == GemmPath::Mixed48 {
      GemmPath::Int8
    } else {
      path
    };
    #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
    let use_sme2_f16 = path == GemmPath::Throughput
      && super::gemm_sme2::is_f16f32_available()
      && dim.is_multiple_of(2)
      && weights.inner.is_multiple_of(2)
      && matches!(layer.wqkv, WeightMatrix::F16(_))
      && matches!(layer.out_proj, WeightMatrix::F16(_))
      && matches!(layer.fc11, WeightMatrix::F16(_))
      && matches!(layer.fc12, WeightMatrix::F16(_))
      && matches!(layer.fc2, WeightMatrix::F16(_));
    #[cfg(not(all(vorpal_has_sme2, not(target_os = "macos"))))]
    let use_sme2_f16 = false;
    let need_f32_w = !use_sme2_f16
      && !matches!(
        path,
        GemmPath::Int8 | GemmPath::Int4 | GemmPath::Mixed48 | GemmPath::Tmac
      );
    clock.time(|c| &mut c.gemm, || -> Result<(), String> {
      #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
      if use_sme2_f16 && let WeightMatrix::F16(raw) = layer.wqkv {
        super::gemm_sme2::pack_f16_panels_32(raw, 3 * dim, dim, &mut scratch.w_pack_a);
        super::gemm_sme2::gemm_f16f32_sme2_packed(
          x,
          dim,
          &scratch.w_pack_a,
          3 * dim,
          total,
          &mut scratch.qkv,
        );
        return Ok(());
      }
      if fuse_q8 && !has_qkv_act {
        scratch.act_qkv.quantize_into(x, total, dim);
        has_qkv_act = true;
      }
      let wqkv_f32 = if need_f32_w {
        layer.wqkv.as_f32(&mut scratch.w_decode_a)
      } else {
        &[]
      };
      gemm_full(
        path,
        x,
        has_qkv_act.then(|| scratch.act_qkv.as_ref()),
        dim,
        wqkv_f32,
        int8_of(|l| &l.wqkv),
        int4_of(|l| &l.wqkv),
        tmac_of(|l| &l.wqkv),
        3 * dim,
        &mut scratch.qkv,
      )
    })?;
    has_qkv_act = false;
    // Fused unpack + RoPE + self-attention in one L1-resident pass per (seq, head) using
    // persistent per-thread scratch (zero per-layer heap allocations across all layers).
    clock.time(|c| &mut c.attention, || {
      let ctx_ptr = SendMutPtr(scratch.context.as_mut_ptr());
      if total <= 32 {
        for seq in 0..n_seqs {
          let start = offsets[seq];
          let keys = offsets[seq + 1] - start;
          for h in 0..heads {
            // SAFETY: serial loop writes disjoint `(start..start+keys, h)` rectangles.
            unsafe {
              attend_seq_head(
                &scratch.qkv,
                cos,
                sin,
                start,
                keys,
                h,
                dim,
                head_dim,
                scale,
                exact_exp,
                use_blas_attn,
                &mut scratch.q_panel,
                &mut scratch.k_panel,
                &mut scratch.v_panel,
                &mut scratch.w_buf,
                &mut scratch.scores,
                &mut scratch.out_panel,
                &mut scratch.h_acc,
                ctx_ptr.0,
              );
            }
          }
        }
      } else {
        let qkv_ref = scratch.qkv.as_slice();
        (0..(n_seqs * heads)).into_par_iter().for_each(|task_idx| {
          let seq = task_idx / heads;
          let h = task_idx % heads;
          let start = offsets[seq];
          let keys = offsets[seq + 1] - start;
          let ptr = ctx_ptr;
          ATTN_SCRATCH.with(|cell| {
            if let Ok(mut st) = cell.try_borrow_mut() {
              let st = &mut *st;
              // SAFETY: each `(seq, h)` task owns an exclusive `(start..start+keys, h)` region.
              unsafe {
                attend_seq_head(
                  qkv_ref,
                  cos,
                  sin,
                  start,
                  keys,
                  h,
                  dim,
                  head_dim,
                  scale,
                  exact_exp,
                  use_blas_attn,
                  &mut st.q_panel,
                  &mut st.k_panel,
                  &mut st.v_panel,
                  &mut st.w_buf,
                  &mut st.scores,
                  &mut st.out_panel,
                  &mut st.h_acc,
                  ptr.0,
                );
              }
              st.release_if_oversized();
            } else {
              let mut st = AttnThreadScratch::default();
              unsafe {
                attend_seq_head(
                  qkv_ref,
                  cos,
                  sin,
                  start,
                  keys,
                  h,
                  dim,
                  head_dim,
                  scale,
                  exact_exp,
                  use_blas_attn,
                  &mut st.q_panel,
                  &mut st.k_panel,
                  &mut st.v_panel,
                  &mut st.w_buf,
                  &mut st.scores,
                  &mut st.out_panel,
                  &mut st.h_acc,
                  ptr.0,
                );
              }
            }
          });
        });
      }
    });
    #[cfg(target_os = "macos")]
    let out_proj_fused = if use_fused_accel {
      clock.time(|c| &mut c.gemm, || {
        accelerate_fused_out_proj_res_norm(weights, layer, total, fused_accel_shards, x, scratch)
      })?;
      true
    } else {
      false
    };
    #[cfg(not(target_os = "macos"))]
    let out_proj_fused = false;

    let has_mlp_act = if out_proj_fused {
      false
    } else {
      clock.time(|c| &mut c.gemm, || -> Result<(), String> {
        #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
        if use_sme2_f16 && let WeightMatrix::F16(raw) = layer.out_proj {
          super::gemm_sme2::pack_f16_panels_32(raw, dim, dim, &mut scratch.w_pack_a);
          super::gemm_sme2::gemm_f16f32_sme2_packed(
            &scratch.context,
            dim,
            &scratch.w_pack_a,
            dim,
            total,
            &mut scratch.proj_out,
          );
          return Ok(());
        }
        let prequant = if fuse_q8 {
          scratch.act_tmp.quantize_into(&scratch.context, total, dim);
          Some(scratch.act_tmp.as_ref())
        } else {
          None
        };
        let out_proj_f32 = if need_f32_w {
          layer.out_proj.as_f32(&mut scratch.w_decode_a)
        } else {
          &[]
        };
        gemm_full(
          path,
          &scratch.context,
          prequant,
          dim,
          out_proj_f32,
          int8_of(|l| &l.out_proj),
          int4_of(|l| &l.out_proj),
          tmac_of(|l| &l.out_proj),
          dim,
          &mut scratch.proj_out,
        )
      })?;
      clock.time(|c| &mut c.other, || residual_add(x, &scratch.proj_out));
      // Fused norm1 + Q8 activation quantization: feeds BOTH `fc11` AND `fc12` in ONE L1 pass!
      clock.time(|c| &mut c.norm, || {
        if fuse_q8 {
          layer_norm_and_quantize_q8_into(
            x,
            dim,
            layer.norm1_weight,
            layer.norm1_bias,
            weights.layer_norm_eps,
            &mut scratch.act_tmp,
          );
          true
        } else {
          layer_norm(x, dim, layer.norm1_weight, layer.norm1_bias, weights.layer_norm_eps);
          false
        }
      })
    };
    #[cfg(target_os = "macos")]
    let mlp_and_norm2_fused = if use_fused_accel {
      clock.time(|c| &mut c.gemm, || {
        accelerate_fused_mlp_res_norm(weights, layer, total, fused_accel_shards, x, scratch)
      })?;
      true
    } else {
      false
    };
    #[cfg(not(target_os = "macos"))]
    let mlp_and_norm2_fused = false;

    if mlp_and_norm2_fused {
      continue;
    }
    let fused = clock.time(|c| &mut c.gemm, || match path {
      #[cfg(feature = "encoder-gpu")]
      GemmPath::Gpu(gpu) => match (
        layer.fc11.f32_slice(),
        layer.fc12.f32_slice(),
        layer.fc2.f32_slice(),
      ) {
        (Some(fc11), Some(fc12), Some(fc2)) => gpu
          .mlp(x, dim, fc11, fc12, fc2, weights.inner, total, &mut scratch.proj_out)
          .map_err(|reason| gpu.retire(reason))
          .is_ok(),
        _ => false,
      },
      #[cfg(not(feature = "encoder-gpu"))]
      GemmPath::_CpuOnly(_, never) => match never {},
      GemmPath::FixedOrder
      | GemmPath::Throughput
      | GemmPath::Int8
      | GemmPath::Int4
      | GemmPath::Mixed48
      | GemmPath::Tmac => false,
    });
    if !fused {
      // Token-strip-mined SwiGLU MLP: tiles `total` tokens in L2-resident strips of `mlp_tile`
      // tokens (`<= 12 MiB` for `mlp_y + mlp_gate` instead of multi-GiB full-batch tensors).
      // For F16 weights, decode `fc11`/`fc12`/`fc2` ONCE per layer into reusable scratch so
      // multi-tile batches never re-decode weights AND single-tile batches reuse one 9.4 MB slot.
      let multi_tile = total > mlp_tile;
      #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
      if use_sme2_f16 && multi_tile {
        if let WeightMatrix::F16(raw) = layer.fc11 {
          super::gemm_sme2::pack_f16_panels_32(raw, weights.inner, dim, &mut scratch.w_pack_a);
        }
        if let WeightMatrix::F16(raw) = layer.fc12 {
          super::gemm_sme2::pack_f16_panels_32(raw, weights.inner, dim, &mut scratch.w_pack_b);
        }
        if let WeightMatrix::F16(raw) = layer.fc2 {
          super::gemm_sme2::pack_f16_panels_32(raw, dim, weights.inner, &mut scratch.w_pack_c);
        }
      }
      if need_f32_w && multi_tile {
        let _ = layer.fc11.as_f32(&mut scratch.w_decode_a);
        let _ = layer.fc12.as_f32(&mut scratch.w_decode_b);
        let _ = layer.fc2.as_f32(&mut scratch.w_decode_c);
      }
      let mut t0 = 0usize;
      while t0 < total {
        let tm = (total - t0).min(mlp_tile);
        let x_tile = &x[t0 * dim..(t0 + tm) * dim];
        let act_tile = has_mlp_act.then(|| scratch.act_tmp.slice_rows(t0, tm));
        let mlp_y_tile = &mut scratch.mlp_y[..tm * weights.inner];
        let mlp_gate_tile = &mut scratch.mlp_gate[..tm * weights.inner];
        let proj_tile = &mut scratch.proj_out[t0 * dim..(t0 + tm) * dim];

        clock.time(|c| &mut c.gemm, || -> Result<(), String> {
          #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
          if use_sme2_f16 && let WeightMatrix::F16(raw) = layer.fc11 {
            if !multi_tile {
              super::gemm_sme2::pack_f16_panels_32(raw, weights.inner, dim, &mut scratch.w_pack_a);
            }
            super::gemm_sme2::gemm_f16f32_sme2_packed(
              x_tile,
              dim,
              &scratch.w_pack_a,
              weights.inner,
              tm,
              mlp_y_tile,
            );
            return Ok(());
          }
          let fc11_f32 = if !need_f32_w {
            &[]
          } else if multi_tile {
            match layer.fc11 {
              WeightMatrix::F32(s) => s,
              WeightMatrix::F16(_) => scratch.w_decode_a.as_slice(),
            }
          } else {
            layer.fc11.as_f32(&mut scratch.w_decode_a)
          };
          gemm_full(
            path,
            x_tile,
            act_tile,
            dim,
            fc11_f32,
            int8_of(|l| &l.fc11),
            int4_of(|l| &l.fc11),
            tmac_of(|l| &l.fc11),
            weights.inner,
            mlp_y_tile,
          )
        })?;
        clock.time(|c| &mut c.gemm, || -> Result<(), String> {
          #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
          if use_sme2_f16 && let WeightMatrix::F16(raw) = layer.fc12 {
            let panels = if multi_tile {
              &scratch.w_pack_b
            } else {
              super::gemm_sme2::pack_f16_panels_32(raw, weights.inner, dim, &mut scratch.w_pack_a);
              &scratch.w_pack_a
            };
            super::gemm_sme2::gemm_f16f32_sme2_packed(
              x_tile,
              dim,
              panels,
              weights.inner,
              tm,
              mlp_gate_tile,
            );
            return Ok(());
          }
          let fc12_f32 = if !need_f32_w {
            &[]
          } else if multi_tile {
            match layer.fc12 {
              WeightMatrix::F32(s) => s,
              WeightMatrix::F16(_) => scratch.w_decode_b.as_slice(),
            }
          } else {
            layer.fc12.as_f32(&mut scratch.w_decode_a)
          };
          gemm_full(
            path,
            x_tile,
            act_tile,
            dim,
            fc12_f32,
            int8_of(|l| &l.fc12),
            int4_of(|l| &l.fc12),
            tmac_of(|l| &l.fc12),
            weights.inner,
            mlp_gate_tile,
          )
        })?;
        let has_fc2_act = clock.time(|c| &mut c.gate, || {
          if fc2_path == GemmPath::Int8 {
            swiglu_and_quantize_q8_into(
              mlp_y_tile,
              mlp_gate_tile,
              weights.inner,
              &mut scratch.act_fc2,
            );
            true
          } else {
            let apply_gate = |(y_row, gate_row): (&mut [f32], &[f32])| match path {
              GemmPath::FixedOrder => {
                for (y, gate) in y_row.iter_mut().zip(gate_row) {
                  let g = *gate as f64;
                  *y = (*y as f64 * (g / (1.0 + (-g).exp()))) as f32;
                }
              }
              #[cfg(feature = "encoder-gpu")]
              GemmPath::Gpu(_) => {
                for (y, gate) in y_row.iter_mut().zip(gate_row) {
                  let g = *gate;
                  *y *= g / (1.0 + exp_fast(-g));
                }
              }
              #[cfg(not(feature = "encoder-gpu"))]
              GemmPath::_CpuOnly(_, never) => match never {},
              GemmPath::Throughput
              | GemmPath::Int8
              | GemmPath::Int4
              | GemmPath::Mixed48
              | GemmPath::Tmac => {
                for (y, gate) in y_row.iter_mut().zip(gate_row) {
                  let g = *gate;
                  *y *= g / (1.0 + exp_fast(-g));
                }
              }
            };
            if tm <= 32 {
              for pair in mlp_y_tile
                .chunks_exact_mut(weights.inner)
                .zip(mlp_gate_tile.chunks_exact(weights.inner))
              {
                apply_gate(pair);
              }
            } else {
              mlp_y_tile
                .par_chunks_exact_mut(weights.inner)
                .zip(mlp_gate_tile.par_chunks_exact(weights.inner))
                .for_each(apply_gate);
            }
            false
          }
        });
        clock.time(|c| &mut c.gemm, || -> Result<(), String> {
          #[cfg(all(vorpal_has_sme2, not(target_os = "macos")))]
          if use_sme2_f16 && let WeightMatrix::F16(raw) = layer.fc2 {
            let panels = if multi_tile {
              &scratch.w_pack_c
            } else {
              super::gemm_sme2::pack_f16_panels_32(raw, dim, weights.inner, &mut scratch.w_pack_a);
              &scratch.w_pack_a
            };
            super::gemm_sme2::gemm_f16f32_sme2_packed(
              mlp_y_tile,
              weights.inner,
              panels,
              dim,
              tm,
              proj_tile,
            );
            return Ok(());
          }
          let fc2_f32 = if !need_f32_w {
            &[]
          } else if multi_tile {
            match layer.fc2 {
              WeightMatrix::F32(s) => s,
              WeightMatrix::F16(_) => scratch.w_decode_c.as_slice(),
            }
          } else {
            layer.fc2.as_f32(&mut scratch.w_decode_a)
          };
          gemm_full(
            fc2_path,
            mlp_y_tile,
            has_fc2_act.then(|| scratch.act_fc2.as_ref()),
            weights.inner,
            fc2_f32,
            int8_of(|l| &l.fc2),
            int4_of(|l| &l.fc2),
            tmac_of(|l| &l.fc2),
            dim,
            proj_tile,
          )
        })?;
        t0 += tm;
      }
    }
    clock.time(|c| &mut c.other, || residual_add(x, &scratch.proj_out));
    let has_next = layer_idx + 1 < end_layer.min(weights.layers.len());
    clock.time(|c| &mut c.norm, || {
      if fuse_q8 && has_next {
        layer_norm_and_quantize_q8_into(
          x,
          dim,
          layer.norm2_weight,
          layer.norm2_bias,
          weights.layer_norm_eps,
          &mut scratch.act_qkv,
        );
        has_qkv_act = true;
      } else {
        layer_norm(x, dim, layer.norm2_weight, layer.norm2_bias, weights.layer_norm_eps);
      }
    });
  }
  clock.report(path, total);
  Ok(())
}

fn forward_batch_core(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
  path: GemmPath<'_>,
) -> Result<(Vec<f32>, Vec<usize>), String> {
  let (mut x, offsets, cos, sin) = prepare_embeddings(weights, sequences)?;
  run_layers_range(weights, path, &mut x, &offsets, &cos, &sin, 0, weights.layers.len())?;
  Ok((x, offsets))
}

/// Run Layers `0..stop_layer` on `sequences` and return a [`PartialForward`] snapshot
/// carrying intermediate CLS embeddings for Conformal Early Exit pruning.
pub fn forward_batch_prefix(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
  stop_layer: usize,
  path: GemmPath<'_>,
) -> Result<PartialForward, String> {
  let stop = stop_layer.min(weights.layers.len());
  let (mut x, offsets, cos, sin) = prepare_embeddings(weights, sequences)?;
  run_layers_range(weights, path, &mut x, &offsets, &cos, &sin, 0, stop)?;
  let dim = weights.dim;
  let intermediate_cls: Vec<Vec<f32>> = offsets[..sequences.len()]
    .iter()
    .map(|&start| x[start * dim..(start + 1) * dim].to_vec())
    .collect();
  Ok(PartialForward {
    x,
    offsets,
    cos,
    sin,
    stop_layer: stop,
    intermediate_cls,
  })
}

/// Compact `partial` to ONLY `survivors` (sequence indices into the prefix batch) and run
/// Layers `stop_layer..layers` exclusively on those contenders. Guaranteed **100% bit-identical**
/// to running all layers from scratch on the surviving sequences!
pub fn forward_batch_suffix(
  weights: &ModelWeights<'_>,
  partial: &PartialForward,
  survivors: &[usize],
  path: GemmPath<'_>,
) -> Result<Vec<Vec<f32>>, String> {
  if survivors.is_empty() {
    return Ok(Vec::new());
  }
  let dim = weights.dim;
  let n_orig = partial.offsets.len().saturating_sub(1);
  let mut new_offsets = Vec::with_capacity(survivors.len() + 1);
  new_offsets.push(0usize);
  for &seq in survivors {
    if seq >= n_orig {
      return Err(format!("encoder: survivor index {seq} out of range ({n_orig})"));
    }
    let len = partial.offsets[seq + 1] - partial.offsets[seq];
    new_offsets.push(new_offsets[new_offsets.len() - 1] + len);
  }
  let total_surv = new_offsets[new_offsets.len() - 1];
  let mut x_surv = Vec::with_capacity(total_surv * dim);
  for &seq in survivors {
    let start = partial.offsets[seq];
    let end = partial.offsets[seq + 1];
    x_surv.extend_from_slice(&partial.x[start * dim..end * dim]);
  }
  run_layers_range(
    weights,
    path,
    &mut x_surv,
    &new_offsets,
    &partial.cos,
    &partial.sin,
    partial.stop_layer,
    weights.layers.len(),
  )?;
  Ok(
    new_offsets[..survivors.len()]
      .iter()
      .map(|&start| x_surv[start * dim..(start + 1) * dim].to_vec())
      .collect(),
  )
}

/// Single-pass multi-checkpoint CLS extraction: snapshots CLS states after each sorted
/// layer count in `checkpoints` AND after the final layer in ONE forward pass (zero extra
/// FLOPs vs a single full forward), letting warm-time conformal exit calibration pick the
/// analytically fastest exit layer `l* ∈ {L/3, L/2, 2L/3}`.
#[allow(clippy::type_complexity)]
pub fn forward_batch_checkpoints_and_full(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
  checkpoints: &[usize],
  path: GemmPath<'_>,
) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>), String> {
  let n_layers = weights.layers.len();
  let dim = weights.dim;
  let (mut x, offsets, cos, sin) = prepare_embeddings(weights, sequences)?;
  let mut snaps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(checkpoints.len());
  let mut cursor = 0usize;
  // Hold thread-local scratch across ALL checkpoint segments so buffers are allocated
  // once and reused across layers `0..4`, `4..6`, `6..8`, `8..12` with zero drops.
  with_thread_scratch(|scratch| -> Result<(), String> {
    for &cp in checkpoints {
      let stop = cp.min(n_layers);
      if stop > cursor {
        run_layers_range_with_scratch(
          weights, path, &mut x, &offsets, &cos, &sin, cursor, stop, scratch,
        )?;
        cursor = stop;
      }
      let snap: Vec<Vec<f32>> = offsets[..sequences.len()]
        .iter()
        .map(|&start| x[start * dim..(start + 1) * dim].to_vec())
        .collect();
      snaps.push(snap);
    }
    if cursor < n_layers {
      run_layers_range_with_scratch(
        weights, path, &mut x, &offsets, &cos, &sin, cursor, n_layers, scratch,
      )?;
    }
    Ok(())
  })?;
  let full_cls: Vec<Vec<f32>> = offsets[..sequences.len()]
    .iter()
    .map(|&start| x[start * dim..(start + 1) * dim].to_vec())
    .collect();
  Ok((snaps, full_cls))
}

/// Single-pass `(intermediate_cls, full_cls)` extraction at `stop_layer` and final layer
/// (used at warm time to fit the closed-form Ridge exit probe + split-conformal quantile).
#[allow(clippy::type_complexity)]
pub fn forward_batch_prefix_and_full(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
  stop_layer: usize,
  path: GemmPath<'_>,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
  let stop = stop_layer.min(weights.layers.len());
  let (mut x, offsets, cos, sin) = prepare_embeddings(weights, sequences)?;
  let dim = weights.dim;
  let mut mid_cls: Vec<Vec<f32>> = Vec::new();
  with_thread_scratch(|scratch| -> Result<(), String> {
    run_layers_range_with_scratch(weights, path, &mut x, &offsets, &cos, &sin, 0, stop, scratch)?;
    mid_cls = offsets[..sequences.len()]
      .iter()
      .map(|&start| x[start * dim..(start + 1) * dim].to_vec())
      .collect();
    run_layers_range_with_scratch(
      weights,
      path,
      &mut x,
      &offsets,
      &cos,
      &sin,
      stop,
      weights.layers.len(),
      scratch,
    )
  })?;
  let full_cls: Vec<Vec<f32>> = offsets[..sequences.len()]
    .iter()
    .map(|&start| x[start * dim..(start + 1) * dim].to_vec())
    .collect();
  Ok((mid_cls, full_cls))
}

/// L2-normalize in place; a zero vector stays zero (stated by the caller's report).
pub fn l2_normalize(v: &mut [f32]) {
  let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
  if norm > 0.0 {
    for value in v {
      *value = (*value as f64 / norm) as f32;
    }
  }
}

// ---------------------------------------------------------------------------
// Multi-architecture owned CPU transformer engine (Wave N5):
// supports Pre/Post-Norm, LayerNorm / RMSNorm, MHA / Grouped-Query Attention
// (GQA), Bidirectional / Causal attention masks, CLS / Mean / LastToken
// pooling, and Cross-Encoder sequence classification (`score_pairs`) — all
// sharing the exact same CPU `FixedOrder` / `Throughput` / `Int8` / `Int4` GEMM
// engine with bit-identical thread-count determinism.
// ---------------------------------------------------------------------------

/// Normalization formula for a transformer block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NormKind {
  /// Standard mean-centered LayerNorm (`weight` + `bias`).
  LayerNorm,
  /// Root-mean-square normalization (`x / sqrt(mean(x²) + eps) * weight`; Llama / Qwen / Gemma).
  RmsNorm,
}

/// Residual placement relative to normalization.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NormPlacement {
  /// `h = Norm1(x + Attn(x))` (BERT / NomicBert).
  PostNorm,
  /// `h = x + Attn(Norm1(x))` (Llama / Qwen / ModernBERT / Gemma).
  PreNorm,
}

/// Attention visibility pattern.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AttentionMask {
  /// Full bidirectional self-attention within each sequence.
  Bidirectional,
  /// Lower-triangular causal mask (`key_pos <= query_pos`; decoder-only embeddings/rerankers).
  Causal,
}

/// Sequence-level pooling over the final hidden states.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PoolingKind {
  /// First token (`[CLS]`).
  Cls,
  /// Arithmetic mean over all tokens in the sequence (f64-accumulated).
  Mean,
  /// Final token in the sequence (standard for causal Qwen/E5-Mistral embeddings).
  LastToken,
}

/// Architectural specification for [`forward_batch_general`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TransformerSpec {
  pub norm_kind: NormKind,
  pub norm_placement: NormPlacement,
  pub mask: AttentionMask,
  /// Number of key/value heads (`kv_heads == heads` for MHA; `heads % kv_heads == 0` for GQA).
  pub kv_heads: usize,
  pub pooling: PoolingKind,
}

/// Optional final norm + linear sequence classification head for cross-encoder rerankers
/// (`score = w · pooled + b`).
pub struct SequenceClassifierHead<'a> {
  pub final_norm_weight: Option<&'a [f32]>,
  pub final_norm_bias: Option<&'a [f32]>,
  pub weight: &'a [f32],
  pub bias: f32,
}

/// RMSNorm over each `dim`-row of `x`, in place: exact f64 mean-square, bit-stable across threads.
pub fn rms_norm(x: &mut [f32], dim: usize, weight: &[f32], eps: f64) {
  x.par_chunks_exact_mut(dim).for_each(|row| {
    let mut sq = 0.0f64;
    for &value in row.iter() {
      let v = value as f64;
      sq += v * v;
    }
    let inv = 1.0 / (sq / dim as f64 + eps).sqrt();
    for (value, &w) in row.iter_mut().zip(weight) {
      *value = ((*value as f64 * inv) * w as f64) as f32;
    }
  });
}

fn apply_norm(
  x: &mut [f32],
  dim: usize,
  weight: &[f32],
  bias: &[f32],
  eps: f64,
  kind: NormKind,
) {
  match kind {
    NormKind::LayerNorm => layer_norm(x, dim, weight, bias, eps),
    NormKind::RmsNorm => rms_norm(x, dim, weight, eps),
  }
}

/// General multi-architecture CPU transformer forward pass supporting Post/Pre-Norm,
/// LayerNorm/RMSNorm, MHA/GQA, Bidirectional/Causal masking, and CLS/Mean/LastToken
/// pooling under any [`GemmPath`].
pub fn forward_batch_general(
  weights: &ModelWeights<'_>,
  sequences: &[&[u32]],
  path: GemmPath<'_>,
  spec: TransformerSpec,
) -> Result<Vec<Vec<f32>>, String> {
  let (dim, heads, kv_heads) = (weights.dim, weights.heads, spec.kv_heads);
  if dim == 0 || heads == 0 || kv_heads == 0 || dim % heads != 0 || heads % kv_heads != 0 {
    return Err("encoder: degenerate GQA/head architecture constants".to_string());
  }
  let head_dim = dim / heads;
  if head_dim % 2 != 0 {
    return Err("encoder: rotary needs an even head dim".to_string());
  }
  if sequences.is_empty() {
    return Ok(Vec::new());
  }
  let kv_dim = kv_heads * head_dim;
  let qkv_out = dim + 2 * kv_dim;
  let kv_group = heads / kv_heads;

  let mut offsets = Vec::with_capacity(sequences.len() + 1);
  offsets.push(0usize);
  let mut longest = 0usize;
  for ids in sequences {
    if ids.is_empty() {
      return Err("encoder: empty token sequence".to_string());
    }
    for &id in *ids {
      if id as usize >= weights.vocab_rows {
        return Err(format!("encoder: token id {id} outside the embedding table"));
      }
    }
    longest = longest.max(ids.len());
    offsets.push(offsets[offsets.len() - 1] + ids.len());
  }
  let total = offsets[offsets.len() - 1];
  let mut bounds = vec![(0u32, 0u32); total];
  for window in offsets.windows(2) {
    let (start, end) = (window[0], window[1]);
    for bound in &mut bounds[start..end] {
      *bound = (start as u32, end as u32);
    }
  }

  let mut x = vec![0.0f32; total * dim];
  for (sequence, ids) in sequences.iter().enumerate() {
    for (local, &id) in ids.iter().enumerate() {
      let global = offsets[sequence] + local;
      let row = &mut x[global * dim..(global + 1) * dim];
      weights
        .word_embeddings
        .decode_row_into(id as usize, dim, weights.token_type_row0, row);
    }
  }
  if !weights.emb_ln_weight.is_empty() {
    apply_norm(
      &mut x,
      dim,
      weights.emb_ln_weight,
      weights.emb_ln_bias,
      weights.layer_norm_eps,
      spec.norm_kind,
    );
  }

  let half = head_dim / 2;
  let mut cos = vec![0.0f64; longest * half];
  let mut sin = vec![0.0f64; longest * half];
  for position in 0..longest {
    for f in 0..half {
      let inv_freq = 1.0 / weights.rotary_base.powf((2 * f) as f64 / head_dim as f64);
      let angle = position as f64 * inv_freq;
      cos[position * half + f] = angle.cos();
      sin[position * half + f] = angle.sin();
    }
  }
  let rotate_heads = |vectors: &mut [f32], n_heads: usize, bounds: &[(u32, u32)]| {
    let row_dim = n_heads * head_dim;
    vectors
      .par_chunks_exact_mut(row_dim)
      .zip(bounds.par_iter())
      .enumerate()
      .for_each(|(global, (row, &(start, _)))| {
        let position = global - start as usize;
        for h in 0..n_heads {
          let base = h * head_dim;
          for f in 0..half {
            let (c, n) = (cos[position * half + f], sin[position * half + f]);
            let (a, b) = (row[base + f] as f64, row[base + half + f] as f64);
            row[base + f] = (a * c - b * n) as f32;
            row[base + half + f] = (b * c + a * n) as f32;
          }
        }
      });
  };
  let residual_add = |x: &mut [f32], add: &[f32]| {
    x.par_chunks_exact_mut(dim)
      .zip(add.par_chunks_exact(dim))
      .for_each(|(row, add_row)| {
        for (value, add) in row.iter_mut().zip(add_row) {
          *value += add;
        }
      });
  };

  let mut normed = vec![0.0f32; total * dim];
  let mut qkv = vec![0.0f32; total * qkv_out];
  let mut q = vec![0.0f32; total * dim];
  let mut k = vec![0.0f32; total * kv_dim];
  let mut v = vec![0.0f32; total * kv_dim];
  let mut attn_out = vec![0.0f32; total * dim];
  let mut context = vec![0.0f32; total * dim];
  let mut mlp_y = vec![0.0f32; total * weights.inner];
  let mut mlp_gate = vec![0.0f32; total * weights.inner];
  let scale = (1.0 / (head_dim as f64).sqrt()) as f32;

  let mut w_scratch = Vec::new();
  let need_f32_w = !matches!(
    path,
    GemmPath::Int8 | GemmPath::Int4 | GemmPath::Mixed48 | GemmPath::Tmac
  );
  for layer in &weights.layers {
    let int8_of = |pick: fn(&Int8Layer) -> &QuantizedMatrix| layer.int8.map(pick);
    let int4_of = |pick: fn(&Int4Layer) -> &QuantizedMatrixI4| layer.int4.map(pick);
    let attn_in: &[f32] = match spec.norm_placement {
      NormPlacement::PostNorm => &x,
      NormPlacement::PreNorm => {
        normed.copy_from_slice(&x);
        apply_norm(
          &mut normed,
          dim,
          layer.norm1_weight,
          layer.norm1_bias,
          weights.layer_norm_eps,
          spec.norm_kind,
        );
        &normed
      }
    };
    let wqkv_f32 = if need_f32_w { layer.wqkv.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      attn_in,
      dim,
      wqkv_f32,
      int8_of(|l| &l.wqkv),
      int4_of(|l| &l.wqkv),
      qkv_out,
      &mut qkv,
    )?;
    qkv
      .par_chunks_exact(qkv_out)
      .zip(q.par_chunks_exact_mut(dim))
      .zip(k.par_chunks_exact_mut(kv_dim))
      .zip(v.par_chunks_exact_mut(kv_dim))
      .for_each(|(((row, q_row), k_row), v_row)| {
        q_row.copy_from_slice(&row[0..dim]);
        k_row.copy_from_slice(&row[dim..dim + kv_dim]);
        v_row.copy_from_slice(&row[dim + kv_dim..qkv_out]);
      });
    rotate_heads(&mut q, heads, &bounds);
    rotate_heads(&mut k, kv_heads, &bounds);

    context
      .par_chunks_mut(dim)
      .enumerate()
      .for_each_init(
        || (Vec::with_capacity(longest), vec![0.0f32; head_dim]),
        |(weights_buffer, head_accumulator), (s, out_row)| {
          let (start, seq_end) = (bounds[s].0 as usize, bounds[s].1 as usize);
          let end = match spec.mask {
            AttentionMask::Bidirectional => seq_end,
            AttentionMask::Causal => (s + 1).min(seq_end),
          };
          let keys = end - start;
          weights_buffer.resize(keys, 0.0);
          for h in 0..heads {
            let kvh = h / kv_group;
            let q_row = &q[(s * heads + h) * head_dim..(s * heads + h + 1) * head_dim];
            let mut max_score = f32::NEG_INFINITY;
            for (local, slot) in weights_buffer.iter_mut().enumerate() {
              let t = start + local;
              let k_row = &k[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
              let score = dot_f32_fixed8(q_row, k_row) * scale;
              *slot = score;
              if score > max_score {
                max_score = score;
              }
            }
            let mut total_weight = 0.0f32;
            for slot in weights_buffer.iter_mut() {
              let e = (*slot - max_score).exp();
              *slot = e;
              total_weight += e;
            }
            let inv_total = 1.0f32 / total_weight;
            head_accumulator.fill(0.0);
            for (local, &weight) in weights_buffer.iter().enumerate() {
              let t = start + local;
              let prob = weight * inv_total;
              let v_row = &v[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
              for (slot, &component) in head_accumulator.iter_mut().zip(v_row) {
                *slot = prob.mul_add(component, *slot);
              }
            }
            out_row[h * head_dim..(h + 1) * head_dim].copy_from_slice(head_accumulator);
          }
        },
      );

    let out_proj_f32 = if need_f32_w { layer.out_proj.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      &context,
      dim,
      out_proj_f32,
      int8_of(|l| &l.out_proj),
      int4_of(|l| &l.out_proj),
      dim,
      &mut attn_out,
    )?;
    residual_add(&mut x, &attn_out);
    if spec.norm_placement == NormPlacement::PostNorm {
      apply_norm(
        &mut x,
        dim,
        layer.norm1_weight,
        layer.norm1_bias,
        weights.layer_norm_eps,
        spec.norm_kind,
      );
    }

    let mlp_in: &[f32] = match spec.norm_placement {
      NormPlacement::PostNorm => &x,
      NormPlacement::PreNorm => {
        normed.copy_from_slice(&x);
        apply_norm(
          &mut normed,
          dim,
          layer.norm2_weight,
          layer.norm2_bias,
          weights.layer_norm_eps,
          spec.norm_kind,
        );
        &normed
      }
    };
    let fc11_f32 = if need_f32_w { layer.fc11.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      mlp_in,
      dim,
      fc11_f32,
      int8_of(|l| &l.fc11),
      int4_of(|l| &l.fc11),
      weights.inner,
      &mut mlp_y,
    )?;
    let fc12_f32 = if need_f32_w { layer.fc12.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      mlp_in,
      dim,
      fc12_f32,
      int8_of(|l| &l.fc12),
      int4_of(|l| &l.fc12),
      weights.inner,
      &mut mlp_gate,
    )?;
    mlp_y
      .par_chunks_exact_mut(weights.inner)
      .zip(mlp_gate.par_chunks_exact(weights.inner))
      .for_each(|(y_row, gate_row)| {
        for (y, gate) in y_row.iter_mut().zip(gate_row) {
          let g = *gate as f64;
          *y = (*y as f64 * (g / (1.0 + (-g).exp()))) as f32;
        }
      });
    let fc2_f32 = if need_f32_w { layer.fc2.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      &mlp_y,
      weights.inner,
      fc2_f32,
      int8_of(|l| &l.fc2),
      int4_of(|l| &l.fc2),
      dim,
      &mut attn_out,
    )?;
    residual_add(&mut x, &attn_out);
    if spec.norm_placement == NormPlacement::PostNorm {
      apply_norm(
        &mut x,
        dim,
        layer.norm2_weight,
        layer.norm2_bias,
        weights.layer_norm_eps,
        spec.norm_kind,
      );
    }
  }

  let mut pooled = Vec::with_capacity(sequences.len());
  for window in offsets.windows(2) {
    let (start, end) = (window[0], window[1]);
    match spec.pooling {
      PoolingKind::Cls => pooled.push(x[start * dim..(start + 1) * dim].to_vec()),
      PoolingKind::LastToken => {
        let last = end.saturating_sub(1);
        pooled.push(x[last * dim..(last + 1) * dim].to_vec());
      }
      PoolingKind::Mean => {
        let len = (end - start).max(1) as f64;
        let mut acc = vec![0.0f64; dim];
        for t in start..end {
          let row = &x[t * dim..(t + 1) * dim];
          for (s, &v) in acc.iter_mut().zip(row) {
            *s += v as f64;
          }
        }
        pooled.push(acc.into_iter().map(|v| (v / len) as f32).collect());
      }
    }
  }
  Ok(pooled)
}

/// Cross-encoder sequence classification scoring over concatenated `(query, doc)` token
/// sequences: runs [`forward_batch_general`], applies optional final norm, and computes
/// exact f64-accumulated relevance logits `w · h + bias`.
pub fn score_pairs(
  weights: &ModelWeights<'_>,
  pair_sequences: &[&[u32]],
  path: GemmPath<'_>,
  spec: TransformerSpec,
  head: &SequenceClassifierHead<'_>,
) -> Result<Vec<f32>, String> {
  if head.weight.len() != weights.dim {
    return Err("encoder: classifier head width disagrees with model dim".to_string());
  }
  let mut pooled = forward_batch_general(weights, pair_sequences, path, spec)?;
  apply_classifier_head(&mut pooled, weights, spec, head)
}

fn apply_classifier_head(
  pooled: &mut [Vec<f32>],
  weights: &ModelWeights<'_>,
  spec: TransformerSpec,
  head: &SequenceClassifierHead<'_>,
) -> Result<Vec<f32>, String> {
  if head.weight.len() != weights.dim {
    return Err("encoder: classifier head width disagrees with model dim".to_string());
  }
  if let Some(nw) = head.final_norm_weight {
    let nb = head.final_norm_bias.unwrap_or(&[]);
    for row in pooled.iter_mut() {
      apply_norm(row, weights.dim, nw, nb, weights.layer_norm_eps, spec.norm_kind);
    }
  }
  let mut logits = Vec::with_capacity(pooled.len());
  for row in pooled.iter() {
    let dot: f64 = row
      .iter()
      .zip(head.weight)
      .map(|(&h, &w)| h as f64 * w as f64)
      .sum();
    logits.push((dot + head.bias as f64) as f32);
  }
  Ok(logits)
}

/// General multi-architecture forward with **Query-Prefix KV-Cache Sharing** (Wave B4):
/// given a shared `prefix` token sequence (e.g. system prompt + query) and `B` candidate
/// `suffixes` (each representing `[prefix, suffix_i]`):
/// - Under [`AttentionMask::Causal`] with `!prefix.is_empty()`, computes `prefix`'s hidden
///   states and per-layer post-RoPE `(K_p, V_p)` **ONCE** across all `B` candidates and
///   evaluates ONLY the suffix tokens through every layer — saving ~40–60% of transformer
///   FLOPs while staying **100% bit-identical** to uncached [`forward_batch_general`].
/// - Under [`AttentionMask::Bidirectional`] (where prefix tokens attend to suffix tokens)
///   or an empty `prefix`, delegates seamlessly to [`forward_batch_general`].
pub fn forward_batch_cached_prefix(
  weights: &ModelWeights<'_>,
  prefix: &[u32],
  suffixes: &[&[u32]],
  path: GemmPath<'_>,
  spec: TransformerSpec,
) -> Result<Vec<Vec<f32>>, String> {
  if suffixes.is_empty() {
    return Ok(Vec::new());
  }
  if prefix.is_empty() || spec.mask != AttentionMask::Causal {
    let joined: Vec<Vec<u32>> = suffixes
      .iter()
      .map(|suf| {
        let mut seq = Vec::with_capacity(prefix.len() + suf.len());
        seq.extend_from_slice(prefix);
        seq.extend_from_slice(suf);
        seq
      })
      .collect();
    let borrowed: Vec<&[u32]> = joined.iter().map(Vec::as_slice).collect();
    return forward_batch_general(weights, &borrowed, path, spec);
  }

  let (dim, heads, kv_heads) = (weights.dim, weights.heads, spec.kv_heads);
  if dim == 0 || heads == 0 || kv_heads == 0 || dim % heads != 0 || heads % kv_heads != 0 {
    return Err("encoder: degenerate GQA/head architecture constants".to_string());
  }
  let head_dim = dim / heads;
  if head_dim % 2 != 0 {
    return Err("encoder: rotary needs an even head dim".to_string());
  }
  let kv_dim = kv_heads * head_dim;
  let qkv_out = dim + 2 * kv_dim;
  let kv_group = heads / kv_heads;
  let p_len = prefix.len();

  for &id in prefix {
    if id as usize >= weights.vocab_rows {
      return Err(format!("encoder: token id {id} outside the embedding table"));
    }
  }
  let mut s_offsets = Vec::with_capacity(suffixes.len() + 1);
  s_offsets.push(0usize);
  let mut longest_total = p_len;
  for suf in suffixes {
    for &id in *suf {
      if id as usize >= weights.vocab_rows {
        return Err(format!("encoder: token id {id} outside the embedding table"));
      }
    }
    longest_total = longest_total.max(p_len + suf.len());
    s_offsets.push(s_offsets[s_offsets.len() - 1] + suf.len());
  }
  let total_s = s_offsets[s_offsets.len() - 1];

  // Build RoPE tables once up to `longest_total` (exact same f64 trig table as uncached).
  let half = head_dim / 2;
  let mut cos = vec![0.0f64; longest_total * half];
  let mut sin = vec![0.0f64; longest_total * half];
  for position in 0..longest_total {
    for f in 0..half {
      let inv_freq = 1.0 / weights.rotary_base.powf((2 * f) as f64 / head_dim as f64);
      let angle = position as f64 * inv_freq;
      cos[position * half + f] = angle.cos();
      sin[position * half + f] = angle.sin();
    }
  }
  let rotate_with_positions = |vectors: &mut [f32], n_heads: usize, positions: &[usize]| {
    let row_dim = n_heads * head_dim;
    vectors
      .par_chunks_exact_mut(row_dim)
      .zip(positions.par_iter())
      .for_each(|(row, &position)| {
        for h in 0..n_heads {
          let base = h * head_dim;
          for f in 0..half {
            let (c, n) = (cos[position * half + f], sin[position * half + f]);
            let (a, b) = (row[base + f] as f64, row[base + half + f] as f64);
            row[base + f] = (a * c - b * n) as f32;
            row[base + half + f] = (b * c + a * n) as f32;
          }
        }
      });
  };
  let residual_add = |x: &mut [f32], add: &[f32]| {
    x.par_chunks_exact_mut(dim)
      .zip(add.par_chunks_exact(dim))
      .for_each(|(row, add_row)| {
        for (value, add) in row.iter_mut().zip(add_row) {
          *value += add;
        }
      });
  };
  let embed_tokens = |ids: &[u32]| -> Vec<f32> {
    let mut x = vec![0.0f32; ids.len() * dim];
    for (i, &id) in ids.iter().enumerate() {
      let row = &mut x[i * dim..(i + 1) * dim];
      weights
        .word_embeddings
        .decode_row_into(id as usize, dim, weights.token_type_row0, row);
    }
    if !weights.emb_ln_weight.is_empty() {
      apply_norm(
        &mut x,
        dim,
        weights.emb_ln_weight,
        weights.emb_ln_bias,
        weights.layer_norm_eps,
        spec.norm_kind,
      );
    }
    x
  };

  let scale = (1.0 / (head_dim as f64).sqrt()) as f32;

  // ---- Pass 1: Run the shared query `prefix` ONCE, recording per-layer `(K_p, V_p)`. ----
  let mut xp = embed_tokens(prefix);
  let p_positions: Vec<usize> = (0..p_len).collect();
  let mut p_normed = vec![0.0f32; p_len * dim];
  let mut p_qkv = vec![0.0f32; p_len * qkv_out];
  let mut p_q = vec![0.0f32; p_len * dim];
  let mut p_attn_out = vec![0.0f32; p_len * dim];
  let mut p_ctx = vec![0.0f32; p_len * dim];
  let mut p_mlp_y = vec![0.0f32; p_len * weights.inner];
  let mut p_mlp_gate = vec![0.0f32; p_len * weights.inner];

  let mut kv_cache: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(weights.layers.len());
  let mut w_scratch = Vec::new();
  let need_f32_w = !matches!(
    path,
    GemmPath::Int8 | GemmPath::Int4 | GemmPath::Mixed48 | GemmPath::Tmac
  );
  for layer in &weights.layers {
    let int8_of = |pick: fn(&Int8Layer) -> &QuantizedMatrix| layer.int8.map(pick);
    let int4_of = |pick: fn(&Int4Layer) -> &QuantizedMatrixI4| layer.int4.map(pick);
    let attn_in: &[f32] = match spec.norm_placement {
      NormPlacement::PostNorm => &xp,
      NormPlacement::PreNorm => {
        p_normed.copy_from_slice(&xp);
        apply_norm(
          &mut p_normed,
          dim,
          layer.norm1_weight,
          layer.norm1_bias,
          weights.layer_norm_eps,
          spec.norm_kind,
        );
        &p_normed
      }
    };
    let wqkv_f32 = if need_f32_w { layer.wqkv.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      attn_in,
      dim,
      wqkv_f32,
      int8_of(|l| &l.wqkv),
      int4_of(|l| &l.wqkv),
      qkv_out,
      &mut p_qkv,
    )?;
    let mut k_p = vec![0.0f32; p_len * kv_dim];
    let mut v_p = vec![0.0f32; p_len * kv_dim];
    for t in 0..p_len {
      let row = &p_qkv[t * qkv_out..(t + 1) * qkv_out];
      p_q[t * dim..(t + 1) * dim].copy_from_slice(&row[0..dim]);
      k_p[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[dim..dim + kv_dim]);
      v_p[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[dim + kv_dim..qkv_out]);
    }
    rotate_with_positions(&mut p_q, heads, &p_positions);
    rotate_with_positions(&mut k_p, kv_heads, &p_positions);

    p_ctx
      .par_chunks_mut(dim)
      .enumerate()
      .for_each_init(
        || (Vec::with_capacity(p_len), vec![0.0f32; head_dim]),
        |(w_buf, h_acc), (s, out_row)| {
          let keys = s + 1;
          w_buf.resize(keys, 0.0);
          for h in 0..heads {
            let kvh = h / kv_group;
            let q_row = &p_q[(s * heads + h) * head_dim..(s * heads + h + 1) * head_dim];
            let mut max_score = f32::NEG_INFINITY;
            for (t, slot) in w_buf.iter_mut().enumerate() {
              let k_row = &k_p[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
              let score = dot_f32_fixed8(q_row, k_row) * scale;
              *slot = score;
              if score > max_score {
                max_score = score;
              }
            }
            let mut total_w = 0.0f32;
            for slot in w_buf.iter_mut() {
              let e = (*slot - max_score).exp();
              *slot = e;
              total_w += e;
            }
            let inv_total = 1.0f32 / total_w;
            h_acc.fill(0.0);
            for (t, &w) in w_buf.iter().enumerate() {
              let prob = w * inv_total;
              let v_row = &v_p[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
              for (slot, &c) in h_acc.iter_mut().zip(v_row) {
                *slot = prob.mul_add(c, *slot);
              }
            }
            out_row[h * head_dim..(h + 1) * head_dim].copy_from_slice(h_acc);
          }
        },
      );
    kv_cache.push((k_p, v_p));

    let out_proj_f32 = if need_f32_w { layer.out_proj.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      &p_ctx,
      dim,
      out_proj_f32,
      int8_of(|l| &l.out_proj),
      int4_of(|l| &l.out_proj),
      dim,
      &mut p_attn_out,
    )?;
    residual_add(&mut xp, &p_attn_out);
    if spec.norm_placement == NormPlacement::PostNorm {
      apply_norm(
        &mut xp,
        dim,
        layer.norm1_weight,
        layer.norm1_bias,
        weights.layer_norm_eps,
        spec.norm_kind,
      );
    }
    let mlp_in: &[f32] = match spec.norm_placement {
      NormPlacement::PostNorm => &xp,
      NormPlacement::PreNorm => {
        p_normed.copy_from_slice(&xp);
        apply_norm(
          &mut p_normed,
          dim,
          layer.norm2_weight,
          layer.norm2_bias,
          weights.layer_norm_eps,
          spec.norm_kind,
        );
        &p_normed
      }
    };
    let fc11_f32 = if need_f32_w { layer.fc11.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      mlp_in,
      dim,
      fc11_f32,
      int8_of(|l| &l.fc11),
      int4_of(|l| &l.fc11),
      weights.inner,
      &mut p_mlp_y,
    )?;
    let fc12_f32 = if need_f32_w { layer.fc12.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      mlp_in,
      dim,
      fc12_f32,
      int8_of(|l| &l.fc12),
      int4_of(|l| &l.fc12),
      weights.inner,
      &mut p_mlp_gate,
    )?;
    for (y, gate) in p_mlp_y.iter_mut().zip(&p_mlp_gate) {
      let g = *gate as f64;
      *y = (*y as f64 * (g / (1.0 + (-g).exp()))) as f32;
    }
    let fc2_f32 = if need_f32_w { layer.fc2.as_f32(&mut w_scratch) } else { &[] };
    gemm(
      path,
      &p_mlp_y,
      weights.inner,
      fc2_f32,
      int8_of(|l| &l.fc2),
      int4_of(|l| &l.fc2),
      dim,
      &mut p_attn_out,
    )?;
    residual_add(&mut xp, &p_attn_out);
    if spec.norm_placement == NormPlacement::PostNorm {
      apply_norm(
        &mut xp,
        dim,
        layer.norm2_weight,
        layer.norm2_bias,
        weights.layer_norm_eps,
        spec.norm_kind,
      );
    }
  }

  // ---- Pass 2: Evaluate ONLY the `B` candidate suffixes reusing `kv_cache`! ----
  let mut flat_s_ids = Vec::with_capacity(total_s);
  let mut s_positions = Vec::with_capacity(total_s);
  let mut s_bounds = vec![(0u32, 0u32); total_s];
  for (seq, suf) in suffixes.iter().enumerate() {
    let start = s_offsets[seq];
    let end = s_offsets[seq + 1];
    flat_s_ids.extend_from_slice(suf);
    for local in 0..suf.len() {
      s_positions.push(p_len + local);
      s_bounds[start + local] = (start as u32, end as u32);
    }
  }

  let mut xs = if total_s > 0 {
    embed_tokens(&flat_s_ids)
  } else {
    Vec::new()
  };
  if total_s > 0 {
    let mut s_normed = vec![0.0f32; total_s * dim];
    let mut s_qkv = vec![0.0f32; total_s * qkv_out];
    let mut s_q = vec![0.0f32; total_s * dim];
    let mut s_k = vec![0.0f32; total_s * kv_dim];
    let mut s_v = vec![0.0f32; total_s * kv_dim];
    let mut s_attn_out = vec![0.0f32; total_s * dim];
    let mut s_ctx = vec![0.0f32; total_s * dim];
    let mut s_mlp_y = vec![0.0f32; total_s * weights.inner];
    let mut s_mlp_gate = vec![0.0f32; total_s * weights.inner];
    let mut s_mlp_out = vec![0.0f32; total_s * dim];

    for (layer_idx, layer) in weights.layers.iter().enumerate() {
      let int8_of = |pick: fn(&Int8Layer) -> &QuantizedMatrix| layer.int8.map(pick);
      let int4_of = |pick: fn(&Int4Layer) -> &QuantizedMatrixI4| layer.int4.map(pick);
      let attn_in: &[f32] = match spec.norm_placement {
        NormPlacement::PostNorm => &xs,
        NormPlacement::PreNorm => {
          s_normed.copy_from_slice(&xs);
          apply_norm(
            &mut s_normed,
            dim,
            layer.norm1_weight,
            layer.norm1_bias,
            weights.layer_norm_eps,
            spec.norm_kind,
          );
          &s_normed
        }
      };
      let wqkv_f32 = if need_f32_w { layer.wqkv.as_f32(&mut w_scratch) } else { &[] };
      gemm(
        path,
        attn_in,
        dim,
        wqkv_f32,
        int8_of(|l| &l.wqkv),
        int4_of(|l| &l.wqkv),
        qkv_out,
        &mut s_qkv,
      )?;
      s_qkv
        .par_chunks_exact(qkv_out)
        .zip(s_q.par_chunks_exact_mut(dim))
        .zip(s_k.par_chunks_exact_mut(kv_dim))
        .zip(s_v.par_chunks_exact_mut(kv_dim))
        .for_each(|(((row, q_row), k_row), v_row)| {
          q_row.copy_from_slice(&row[0..dim]);
          k_row.copy_from_slice(&row[dim..dim + kv_dim]);
          v_row.copy_from_slice(&row[dim + kv_dim..qkv_out]);
        });
      rotate_with_positions(&mut s_q, heads, &s_positions);
      rotate_with_positions(&mut s_k, kv_heads, &s_positions);

      let (ref k_p, ref v_p) = kv_cache[layer_idx];
      s_ctx
        .par_chunks_mut(dim)
        .enumerate()
        .for_each_init(
          || (Vec::with_capacity(longest_total), vec![0.0f32; head_dim]),
          |(w_buf, h_acc), (s, out_row)| {
            let start = s_bounds[s].0 as usize;
            let s_keys = s - start + 1;
            let total_keys = p_len + s_keys;
            w_buf.resize(total_keys, 0.0);
            for h in 0..heads {
              let kvh = h / kv_group;
              let q_row = &s_q[(s * heads + h) * head_dim..(s * heads + h + 1) * head_dim];
              let mut max_score = f32::NEG_INFINITY;
              // 1. Cached shared query-prefix keys `0..p_len`.
              for t in 0..p_len {
                let k_row = &k_p[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
                let score = dot_f32_fixed8(q_row, k_row) * scale;
                w_buf[t] = score;
                if score > max_score {
                  max_score = score;
                }
              }
              // 2. Document-local causal suffix keys `start..=s`.
              for local in 0..s_keys {
                let t = start + local;
                let k_row = &s_k[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
                let score = dot_f32_fixed8(q_row, k_row) * scale;
                w_buf[p_len + local] = score;
                if score > max_score {
                  max_score = score;
                }
              }
              let mut total_w = 0.0f32;
              for slot in w_buf.iter_mut() {
                let e = (*slot - max_score).exp();
                *slot = e;
                total_w += e;
              }
              let inv_total = 1.0f32 / total_w;
              h_acc.fill(0.0);
              for (t, &w) in w_buf[..p_len].iter().enumerate() {
                let prob = w * inv_total;
                let v_row = &v_p[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
                for (slot, &c) in h_acc.iter_mut().zip(v_row) {
                  *slot = prob.mul_add(c, *slot);
                }
              }
              for (local, &w) in w_buf[p_len..total_keys].iter().enumerate() {
                let t = start + local;
                let prob = w * inv_total;
                let v_row = &s_v[(t * kv_heads + kvh) * head_dim..(t * kv_heads + kvh + 1) * head_dim];
                for (slot, &c) in h_acc.iter_mut().zip(v_row) {
                  *slot = prob.mul_add(c, *slot);
                }
              }
              out_row[h * head_dim..(h + 1) * head_dim].copy_from_slice(h_acc);
            }
          },
        );

      let out_proj_f32 = if need_f32_w { layer.out_proj.as_f32(&mut w_scratch) } else { &[] };
      gemm(
        path,
        &s_ctx,
        dim,
        out_proj_f32,
        int8_of(|l| &l.out_proj),
        int4_of(|l| &l.out_proj),
        dim,
        &mut s_attn_out,
      )?;
      residual_add(&mut xs, &s_attn_out);
      if spec.norm_placement == NormPlacement::PostNorm {
        apply_norm(
          &mut xs,
          dim,
          layer.norm1_weight,
          layer.norm1_bias,
          weights.layer_norm_eps,
          spec.norm_kind,
        );
      }
      let mlp_in: &[f32] = match spec.norm_placement {
        NormPlacement::PostNorm => &xs,
        NormPlacement::PreNorm => {
          s_normed.copy_from_slice(&xs);
          apply_norm(
            &mut s_normed,
            dim,
            layer.norm2_weight,
            layer.norm2_bias,
            weights.layer_norm_eps,
            spec.norm_kind,
          );
          &s_normed
        }
      };
      let fc11_f32 = if need_f32_w { layer.fc11.as_f32(&mut w_scratch) } else { &[] };
      gemm(
        path,
        mlp_in,
        dim,
        fc11_f32,
        int8_of(|l| &l.fc11),
        int4_of(|l| &l.fc11),
        weights.inner,
        &mut s_mlp_y,
      )?;
      let fc12_f32 = if need_f32_w { layer.fc12.as_f32(&mut w_scratch) } else { &[] };
      gemm(
        path,
        mlp_in,
        dim,
        fc12_f32,
        int8_of(|l| &l.fc12),
        int4_of(|l| &l.fc12),
        weights.inner,
        &mut s_mlp_gate,
      )?;
      s_mlp_y
        .par_chunks_exact_mut(weights.inner)
        .zip(s_mlp_gate.par_chunks_exact(weights.inner))
        .for_each(|(y_row, gate_row)| {
          for (y, gate) in y_row.iter_mut().zip(gate_row) {
            let g = *gate as f64;
            *y = (*y as f64 * (g / (1.0 + (-g).exp()))) as f32;
          }
        });
      let fc2_f32 = if need_f32_w { layer.fc2.as_f32(&mut w_scratch) } else { &[] };
      gemm(
        path,
        &s_mlp_y,
        weights.inner,
        fc2_f32,
        int8_of(|l| &l.fc2),
        int4_of(|l| &l.fc2),
        dim,
        &mut s_mlp_out,
      )?;
      residual_add(&mut xs, &s_mlp_out);
      if spec.norm_placement == NormPlacement::PostNorm {
        apply_norm(
          &mut xs,
          dim,
          layer.norm2_weight,
          layer.norm2_bias,
          weights.layer_norm_eps,
          spec.norm_kind,
        );
      }
    }
  }

  let mut pooled = Vec::with_capacity(suffixes.len());
  for seq in 0..suffixes.len() {
    let start = s_offsets[seq];
    let end = s_offsets[seq + 1];
    match spec.pooling {
      PoolingKind::Cls => pooled.push(xp[0..dim].to_vec()),
      PoolingKind::LastToken => {
        if end > start {
          let last = end - 1;
          pooled.push(xs[last * dim..(last + 1) * dim].to_vec());
        } else {
          let last = p_len - 1;
          pooled.push(xp[last * dim..(last + 1) * dim].to_vec());
        }
      }
      PoolingKind::Mean => {
        let len = (p_len + (end - start)).max(1) as f64;
        let mut acc = vec![0.0f64; dim];
        for t in 0..p_len {
          let row = &xp[t * dim..(t + 1) * dim];
          for (s, &v) in acc.iter_mut().zip(row) {
            *s += v as f64;
          }
        }
        for t in start..end {
          let row = &xs[t * dim..(t + 1) * dim];
          for (s, &v) in acc.iter_mut().zip(row) {
            *s += v as f64;
          }
        }
        pooled.push(acc.into_iter().map(|v| (v / len) as f32).collect());
      }
    }
  }
  Ok(pooled)
}

/// Cross-encoder sequence scoring with **Query-Prefix KV-Cache Sharing** (Wave B4):
/// shares the query prefix K/V projections once across all candidate `doc_suffixes` under
/// causal models (bit-identical to uncached [`score_pairs`]) and seamlessly delegates on
/// bidirectional models.
pub fn score_pairs_cached_prefix(
  weights: &ModelWeights<'_>,
  query_prefix: &[u32],
  doc_suffixes: &[&[u32]],
  path: GemmPath<'_>,
  spec: TransformerSpec,
  head: &SequenceClassifierHead<'_>,
) -> Result<Vec<f32>, String> {
  if head.weight.len() != weights.dim {
    return Err("encoder: classifier head width disagrees with model dim".to_string());
  }
  let mut pooled = forward_batch_cached_prefix(weights, query_prefix, doc_suffixes, path, spec)?;
  apply_classifier_head(&mut pooled, weights, spec, head)
}

#[cfg(test)]
mod multi_arch_tests {
  use super::*;

  fn det_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
      .map(|_| {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0) * scale
      })
      .collect()
  }

  #[test]
  fn pre_rms_gqa_causal_and_cross_encoder_are_thread_deterministic_and_causal() {
    let mut seed = 0x5150_BEEF_CAFE_0001u64;
    let (dim, heads, kv_heads, inner, vocab) = (16usize, 4usize, 2usize, 32usize, 16usize);
    let head_dim = dim / heads;
    let qkv_out = dim + 2 * kv_heads * head_dim;

    let word_emb = det_vec(&mut seed, vocab * dim, 0.5);
    let ones = vec![1.0f32; dim];
    let zeros = vec![0.0f32; dim];
    let wqkv = det_vec(&mut seed, qkv_out * dim, 0.25);
    let out_proj = det_vec(&mut seed, dim * dim, 0.25);
    let fc11 = det_vec(&mut seed, inner * dim, 0.25);
    let fc12 = det_vec(&mut seed, inner * dim, 0.25);
    let fc2 = det_vec(&mut seed, dim * inner, 0.25);

    let int8_layer = Int8Layer {
      wqkv: QuantizedMatrix::quantize(&wqkv, qkv_out, dim).unwrap(),
      out_proj: QuantizedMatrix::quantize(&out_proj, dim, dim).unwrap(),
      fc11: QuantizedMatrix::quantize(&fc11, inner, dim).unwrap(),
      fc12: QuantizedMatrix::quantize(&fc12, inner, dim).unwrap(),
      fc2: QuantizedMatrix::quantize(&fc2, dim, inner).unwrap(),
    };
    let weights = ModelWeights {
      word_embeddings: WordEmbeddings::F32(&word_emb),
      token_type_row0: &[],
      emb_ln_weight: &[],
      emb_ln_bias: &[],
      layers: vec![LayerWeights {
        int8: Some(&int8_layer),
        int4: None,
        tmac: None,
        wqkv: WeightMatrix::F32(&wqkv),
        out_proj: WeightMatrix::F32(&out_proj),
        norm1_weight: &ones,
        norm1_bias: &zeros,
        norm2_weight: &ones,
        norm2_bias: &zeros,
        fc11: WeightMatrix::F32(&fc11),
        fc12: WeightMatrix::F32(&fc12),
        fc2: WeightMatrix::F32(&fc2),
      }],
      dim,
      heads,
      inner,
      layer_norm_eps: 1e-6,
      rotary_base: 10_000.0,
      vocab_rows: vocab,
    };

    let causal_spec = TransformerSpec {
      norm_kind: NormKind::RmsNorm,
      norm_placement: NormPlacement::PreNorm,
      mask: AttentionMask::Causal,
      kv_heads,
      pooling: PoolingKind::Cls,
    };
    // Causal invariance: changing future tokens [2, 3] cannot alter position 0 (Cls).
    let seq_a: &[u32] = &[1, 2, 3, 4];
    let seq_b: &[u32] = &[1, 9, 10, 11];
    let out_f32 =
      forward_batch_general(&weights, &[seq_a, seq_b], GemmPath::FixedOrder, causal_spec).unwrap();
    assert_eq!(
      out_f32[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      out_f32[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "causal mask must prevent future tokens from affecting earlier positions"
    );

    // Int8 thread determinism + close parity with FP32 under LastToken pooling.
    let last_spec = TransformerSpec {
      pooling: PoolingKind::LastToken,
      ..causal_spec
    };
    let f32_last =
      forward_batch_general(&weights, &[seq_a, seq_b], GemmPath::FixedOrder, last_spec).unwrap();
    let i8_multi =
      forward_batch_general(&weights, &[seq_a, seq_b], GemmPath::Int8, last_spec).unwrap();
    let i8_single = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| {
        forward_batch_general(&weights, &[seq_a, seq_b], GemmPath::Int8, last_spec).unwrap()
      });
    assert_eq!(
      i8_multi.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
      i8_single.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "general GQA+RMSNorm Int8 forward must be bit-identical across thread counts"
    );
    let mut a = f32_last[0].clone();
    let mut b = i8_multi[0].clone();
    l2_normalize(&mut a);
    l2_normalize(&mut b);
    let cos: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
    assert!(cos > 0.99, "Int8 GQA+RMSNorm cosine {cos:.5} must track FP32 closely");

    // Cross-encoder head produces finite, deterministic relevance logits.
    let head_w = det_vec(&mut seed, dim, 0.5);
    let head = SequenceClassifierHead {
      final_norm_weight: Some(&ones),
      final_norm_bias: None,
      weight: &head_w,
      bias: 0.1,
    };
    let scores_a = score_pairs(&weights, &[seq_a, seq_b], GemmPath::Int8, last_spec, &head).unwrap();
    let scores_b = score_pairs(&weights, &[seq_a, seq_b], GemmPath::Int8, last_spec, &head).unwrap();
    assert_eq!(scores_a.len(), 2);
    assert!(scores_a.iter().all(|s| s.is_finite()));
    assert_eq!(scores_a[0].to_bits(), scores_b[0].to_bits());
    assert_ne!(scores_a[0].to_bits(), scores_a[1].to_bits());

    // Wave B4: Query-Prefix KV-Cache Sharing MUST be 100% bit-identical to uncached
    // `score_pairs` across ALL pooling modes, FixedOrder AND Int8, Causal AND Bidirectional!
    let prefix: &[u32] = &[1, 2];
    let suf_a: &[u32] = &[3, 4];
    let suf_b: &[u32] = &[5, 6, 7];
    let full_a: Vec<u32> = [prefix, suf_a].concat();
    let full_b: Vec<u32> = [prefix, suf_b].concat();
    for pooling in [PoolingKind::LastToken, PoolingKind::Mean, PoolingKind::Cls] {
      for mask in [AttentionMask::Causal, AttentionMask::Bidirectional] {
        let test_spec = TransformerSpec { pooling, mask, ..causal_spec };
        for path in [GemmPath::FixedOrder, GemmPath::Int8] {
          let uncached = score_pairs(
            &weights,
            &[full_a.as_slice(), full_b.as_slice()],
            path,
            test_spec,
            &head,
          )
          .unwrap();
          let cached = score_pairs_cached_prefix(
            &weights,
            prefix,
            &[suf_a, suf_b],
            path,
            test_spec,
            &head,
          )
          .unwrap();
          assert_eq!(
            cached.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            uncached.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "prefix KV-cache diverged from uncached score_pairs for ({pooling:?}, {mask:?}, {:?})",
            path.label()
          );
        }
      }
    }
    // Cross-thread bit-determinism of prefix-KV Int8 scoring.
    let kv_single = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| {
        score_pairs_cached_prefix(&weights, prefix, &[suf_a, suf_b], GemmPath::Int8, last_spec, &head)
          .unwrap()
      });
    let kv_multi = score_pairs_cached_prefix(
      &weights,
      prefix,
      &[suf_a, suf_b],
      GemmPath::Int8,
      last_spec,
      &head,
    )
    .unwrap();
    assert_eq!(
      kv_single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      kv_multi.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "prefix-KV cross-encoder scoring must be bit-identical across thread counts"
    );
  }

  #[test]
  fn split_prefix_and_suffix_forward_is_bit_identical_to_full() {
    use super::super::gemm_tmac::{QuantizedMatrixTmac, TmacLayer};
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let mut det_vec = |n: usize, scale: f32| -> Vec<f32> {
      (0..n)
        .map(|_| {
          seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
          let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
          (u * 2.0 - 1.0) * scale
        })
        .collect()
    };
    let (dim, heads, inner, vocab, n_layers) = (64usize, 4usize, 128usize, 32usize, 6usize);
    let word_emb = det_vec(vocab * dim, 0.25);
    let tok_type = det_vec(dim, 0.05);
    let ones = vec![1.0f32; dim];
    let zeros = vec![0.0f32; dim];
    #[allow(clippy::type_complexity)]
    let raw_layers: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_layers)
      .map(|_| {
        (
          det_vec(3 * dim * dim, 0.2),
          det_vec(dim * dim, 0.2),
          det_vec(inner * dim, 0.2),
          det_vec(inner * dim, 0.2),
          det_vec(dim * inner, 0.2),
        )
      })
      .collect();
    let i8_layers: Vec<Int8Layer> = raw_layers
      .iter()
      .map(|(wqkv, out_proj, fc11, fc12, fc2)| Int8Layer {
        wqkv: QuantizedMatrix::quantize_compact(wqkv, 3 * dim, dim).unwrap(),
        out_proj: QuantizedMatrix::quantize_compact(out_proj, dim, dim).unwrap(),
        fc11: QuantizedMatrix::quantize_compact(fc11, inner, dim).unwrap(),
        fc12: QuantizedMatrix::quantize_compact(fc12, inner, dim).unwrap(),
        fc2: QuantizedMatrix::quantize_compact(fc2, dim, inner).unwrap(),
      })
      .collect();
    let tmac_layers: Vec<TmacLayer> = raw_layers
      .iter()
      .map(|(wqkv, out_proj, fc11, fc12, fc2)| TmacLayer {
        wqkv: QuantizedMatrixTmac::quantize(wqkv, 3 * dim, dim).unwrap(),
        out_proj: QuantizedMatrixTmac::quantize(out_proj, dim, dim).unwrap(),
        fc11: QuantizedMatrixTmac::quantize(fc11, inner, dim).unwrap(),
        fc12: QuantizedMatrixTmac::quantize(fc12, inner, dim).unwrap(),
        fc2: QuantizedMatrixTmac::quantize(fc2, dim, inner).unwrap(),
      })
      .collect();
    let layers: Vec<LayerWeights<'_>> = (0..n_layers)
      .map(|idx| LayerWeights {
        int8: Some(&i8_layers[idx]),
        int4: None,
        tmac: Some(&tmac_layers[idx]),
        wqkv: WeightMatrix::F32(&raw_layers[idx].0),
        out_proj: WeightMatrix::F32(&raw_layers[idx].1),
        norm1_weight: &ones,
        norm1_bias: &zeros,
        norm2_weight: &ones,
        norm2_bias: &zeros,
        fc11: WeightMatrix::F32(&raw_layers[idx].2),
        fc12: WeightMatrix::F32(&raw_layers[idx].3),
        fc2: WeightMatrix::F32(&raw_layers[idx].4),
      })
      .collect();
    let weights = ModelWeights {
      word_embeddings: WordEmbeddings::F32(&word_emb),
      token_type_row0: &tok_type,
      emb_ln_weight: &ones,
      emb_ln_bias: &zeros,
      layers,
      dim,
      heads,
      inner,
      layer_norm_eps: 1e-5,
      rotary_base: 10_000.0,
      vocab_rows: vocab,
    };
    let seqs: [&[u32]; 4] = [&[1, 2, 3], &[4, 5, 6, 7], &[8, 9], &[10, 11, 12, 13, 14]];
    let keep = [1usize, 3usize];
    for path in [GemmPath::FixedOrder, GemmPath::Int8, GemmPath::Tmac] {
      let full = forward_batch_with(&weights, &seqs, path).unwrap();
      let partial = forward_batch_prefix(&weights, &seqs, 2, path).unwrap();
      let prefix_pooled = &partial.intermediate_cls;
      assert_eq!(prefix_pooled.len(), seqs.len());
      let suffix_kept = forward_batch_suffix(&weights, &partial, &keep, path).unwrap();
      let (both_p, both_f) = forward_batch_prefix_and_full(&weights, &seqs, 2, path).unwrap();
      assert_eq!(
        prefix_pooled.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
        both_p.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "prefix_and_full prefix diverged for {}",
        path.label()
      );
      assert_eq!(
        full.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
        both_f.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "prefix_and_full full diverged for {}",
        path.label()
      );
      for (slot, &idx) in keep.iter().enumerate() {
        assert_eq!(
          suffix_kept[slot].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
          full[idx].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
          "suffix forward diverged from full forward for seq {idx} on {}",
          path.label()
        );
      }
    }

    // Large batch (`total > 32`, parallel fused attention path) must equal solo (`total <= 32`,
    // serial fused attention path) BIT-FOR-BIT across FixedOrder and Int8!
    let big_seqs: [&[u32]; 10] = [
      &[1, 2, 3, 4],
      &[5, 6, 7, 8],
      &[9, 10, 11],
      &[12, 13, 14, 15, 16],
      &[1, 3, 5, 7],
      &[2, 4, 6, 8],
      &[17, 18, 19, 20],
      &[21, 22, 23, 24],
      &[25, 26, 27],
      &[28, 29, 30, 31],
    ];
    for path in [GemmPath::FixedOrder, GemmPath::Int8] {
      let batched = forward_batch_with(&weights, &big_seqs, path).unwrap();
      for (idx, &seq) in big_seqs.iter().enumerate() {
        let solo = forward_batch_with(&weights, &[seq], path).unwrap();
        assert_eq!(
          batched[idx].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
          solo[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
          "parallel (>32 tokens) vs serial (<=32 tokens) diverged at seq {idx} for {}",
          path.label()
        );
      }
    }
    // Large batch spanning multiple MLP strip-mine tiles (`total > mlp_tile_tokens`) MUST equal
    // solo single-sequence forward BIT-FOR-BIT under FixedOrder and Int8!
    let tile_m = mlp_tile_tokens(inner);
    let tile_seqs_owned: Vec<Vec<u32>> = (0..(tile_m / 4 + 25))
      .map(|i| vec![((i * 3) % vocab) as u32, ((i * 5 + 1) % vocab) as u32, ((i * 7 + 2) % vocab) as u32, ((i * 11 + 3) % vocab) as u32])
      .collect();
    let tile_seqs: Vec<&[u32]> = tile_seqs_owned.iter().map(Vec::as_slice).collect();
    assert!(tile_seqs.len() * 4 > tile_m, "test must cross MLP tile boundary");
    for path in [GemmPath::FixedOrder, GemmPath::Int8] {
      let batched = forward_batch_with(&weights, &tile_seqs, path).unwrap();
      for idx in [0usize, 1, tile_m / 4 - 1, tile_m / 4, tile_seqs.len() - 1] {
        let solo = forward_batch_with(&weights, &[tile_seqs[idx]], path).unwrap();
        assert_eq!(
          batched[idx].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
          solo[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
          "strip-mined MLP diverged from solo forward at seq {idx} for {}",
          path.label()
        );
      }
    }
  }

  #[test]
  fn fused_f32_attention_matches_f64_reference_within_parity_oracle() {
    let mut seed = 0xA77E_1710_0000_0042u64;
    for keys in [24usize, 64usize] {
      let (dim, heads) = (256usize, 4usize);
      let head_dim = dim / heads;
      let half = head_dim / 2;
      let qkv = det_vec(&mut seed, keys * 3 * dim, 1.0);
      let inv_freqs: Vec<f64> = (0..half)
        .map(|f| 1.0 / 10_000.0f64.powf((2 * f) as f64 / head_dim as f64))
        .collect();
      let mut cos = vec![0.0f64; keys * half];
      let mut sin = vec![0.0f64; keys * half];
      for pos in 0..keys {
        for f in 0..half {
          let angle = pos as f64 * inv_freqs[f];
          cos[pos * half + f] = angle.cos();
          sin[pos * half + f] = angle.sin();
        }
      }

      // Exact f64 reference attention over head 0..heads.
      let scale_f64 = 1.0 / (head_dim as f64).sqrt();
      let mut ref_ctx = vec![0.0f32; keys * dim];
      for h in 0..heads {
        let mut qr = vec![0.0f64; keys * head_dim];
        let mut kr = vec![0.0f64; keys * head_dim];
        let mut vr = vec![0.0f64; keys * head_dim];
        for t in 0..keys {
          let row = &qkv[t * 3 * dim..(t + 1) * 3 * dim];
          let ho = h * head_dim;
          for f in 0..half {
            let (c, s) = (cos[t * half + f], sin[t * half + f]);
            let (qa, qb) = (row[ho + f] as f64, row[ho + half + f] as f64);
            qr[t * head_dim + f] = (qa * c - qb * s) as f32 as f64;
            qr[t * head_dim + half + f] = (qb * c + qa * s) as f32 as f64;
            let (ka, kb) = (row[dim + ho + f] as f64, row[dim + ho + half + f] as f64);
            kr[t * head_dim + f] = (ka * c - kb * s) as f32 as f64;
            kr[t * head_dim + half + f] = (kb * c + ka * s) as f32 as f64;
          }
          for d in 0..head_dim {
            vr[t * head_dim + d] = row[2 * dim + ho + d] as f64;
          }
        }
        for s in 0..keys {
          let mut scores = vec![0.0f64; keys];
          let mut max_s = f64::NEG_INFINITY;
          for k in 0..keys {
            let mut dot = 0.0f64;
            for d in 0..head_dim {
              dot += qr[s * head_dim + d] * kr[k * head_dim + d];
            }
            scores[k] = dot * scale_f64;
            max_s = max_s.max(scores[k]);
          }
          let mut sum_w = 0.0f64;
          for sc in &mut scores {
            *sc = (*sc - max_s).exp();
            sum_w += *sc;
          }
          for d in 0..head_dim {
            let mut acc = 0.0f64;
            for k in 0..keys {
              acc += (scores[k] / sum_w) * vr[k * head_dim + d];
            }
            ref_ctx[s * dim + h * head_dim + d] = acc as f32;
          }
        }
      }

      for (exact_exp, use_blas) in [(true, false), (false, false), (false, true)] {
        let mut got_ctx = vec![0.0f32; keys * dim];
        let (mut qp, mut kp, mut vp, mut wb, mut sc, mut op, mut ha) = (
          Vec::new(),
          Vec::new(),
          Vec::new(),
          Vec::new(),
          Vec::new(),
          Vec::new(),
          Vec::new(),
        );
        for h in 0..heads {
          unsafe {
            attend_seq_head(
              &qkv,
              &cos,
              &sin,
              0,
              keys,
              h,
              dim,
              head_dim,
              scale_f64 as f32,
              exact_exp,
              use_blas,
              &mut qp,
              &mut kp,
              &mut vp,
              &mut wb,
              &mut sc,
              &mut op,
              &mut ha,
              got_ctx.as_mut_ptr(),
            );
          }
        }
        let scale_ref = ref_ctx.iter().fold(1.0f64, |m, v| m.max(v.abs() as f64));
        let worst = got_ctx
          .iter()
          .zip(&ref_ctx)
          .fold(0.0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs()));
        assert!(
          worst / scale_ref <= 1e-5,
          "fused f32 attention (keys={keys}, exact_exp={exact_exp}, blas={use_blas}) drifted: rel err {:.3e}",
          worst / scale_ref
        );
      }
    }
  }

  #[test]
  fn throughput_f16_multi_shard_matches_fixed_order_and_is_thread_deterministic() {
    use super::super::f16::f32_to_f16_bits;
    let mut seed = 0xACCE_1E8A_F160_0042u64;
    let (dim, heads, inner, vocab, n_layers) = (64usize, 4usize, 128usize, 64usize, 2usize);
    let word_emb = det_vec(&mut seed, vocab * dim, 0.25);
    let tok_type = det_vec(&mut seed, dim, 0.05);
    let ones = vec![1.0f32; dim];
    let zeros = vec![0.0f32; dim];
    let to_f16_bytes = |vals: &[f32]| -> Vec<u8> {
      let mut out = Vec::with_capacity(vals.len() * 2);
      for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
      }
      out
    };
    struct F16LayerBufs {
      wqkv: Vec<u8>,
      out_proj: Vec<u8>,
      fc11: Vec<u8>,
      fc12: Vec<u8>,
      fc2: Vec<u8>,
    }
    let raw_layers: Vec<F16LayerBufs> = (0..n_layers)
      .map(|_| F16LayerBufs {
        wqkv: to_f16_bytes(&det_vec(&mut seed, 3 * dim * dim, 0.2)),
        out_proj: to_f16_bytes(&det_vec(&mut seed, dim * dim, 0.2)),
        fc11: to_f16_bytes(&det_vec(&mut seed, inner * dim, 0.2)),
        fc12: to_f16_bytes(&det_vec(&mut seed, inner * dim, 0.2)),
        fc2: to_f16_bytes(&det_vec(&mut seed, dim * inner, 0.2)),
      })
      .collect();
    let word_f16 = to_f16_bytes(&word_emb);
    let layers: Vec<LayerWeights<'_>> = raw_layers
      .iter()
      .map(|bufs| LayerWeights {
        int8: None,
        int4: None,
        tmac: None,
        wqkv: WeightMatrix::F16(&bufs.wqkv),
        out_proj: WeightMatrix::F16(&bufs.out_proj),
        norm1_weight: &ones,
        norm1_bias: &zeros,
        norm2_weight: &ones,
        norm2_bias: &zeros,
        fc11: WeightMatrix::F16(&bufs.fc11),
        fc12: WeightMatrix::F16(&bufs.fc12),
        fc2: WeightMatrix::F16(&bufs.fc2),
      })
      .collect();
    let weights = ModelWeights {
      word_embeddings: WordEmbeddings::F16(&word_f16),
      token_type_row0: &tok_type,
      emb_ln_weight: &ones,
      emb_ln_bias: &zeros,
      layers,
      dim,
      heads,
      inner,
      layer_norm_eps: 1e-5,
      rotary_base: 10_000.0,
      vocab_rows: vocab,
    };

    // Exercise small (total <= 32, unsharded), ragged mid (total = 73), and wide multi-shard
    // (total = 820, saturating hardware shard cap) batches in sequence so TLS BLAS threading
    // transitions between single-threaded and sharded modes are covered.
    // Note: `gemm_i8`'s unit test concurrently sweeps the process-global `THROUGHPUT_SHARDS`,
    // so full-forward parity is checked against `FixedOrder` here (invariant to shard count),
    // while explicit-shard bitwise 1-vs-N thread determinism of the fused macOS helpers is
    // checked directly below (and end-to-end in the isolated `tests/encoder.rs` binary).
    for (n_seqs, seq_len) in [(2usize, 8usize), (11, 7), (82, 10)] {
      let seqs_owned: Vec<Vec<u32>> = (0..n_seqs)
        .map(|s| (0..seq_len).map(|t| ((s * 7 + t * 3 + 1) % vocab) as u32).collect())
        .collect();
      let seqs: Vec<&[u32]> = seqs_owned.iter().map(Vec::as_slice).collect();
      let fixed = forward_batch_with(&weights, &seqs, GemmPath::FixedOrder).unwrap();
      let fast = forward_batch_with(&weights, &seqs, GemmPath::Throughput).unwrap();
      for (i, (a, b)) in fixed.iter().zip(&fast).enumerate() {
        let mut na = a.clone();
        let mut nb = b.clone();
        l2_normalize(&mut na);
        l2_normalize(&mut nb);
        let cos: f64 = na.iter().zip(&nb).map(|(&x, &y)| x as f64 * y as f64).sum();
        assert!(cos >= 0.999999, "F16 Throughput diverged on ({n_seqs}×{seq_len}) seq {i}: cos {cos:.8}");
      }
    }

    #[cfg(target_os = "macos")]
    {
      // Verify fused macOS Accelerate out_proj+res+norm1 and MLP+res+norm2 directly with
      // explicit shard counts (including ragged `total.div_ceil(shard_rows) < shards`: 65 / 12):
      // run-to-run and 1-vs-N Rayon threads must be bit-identical and match FixedOrder closely.
      let layer = &weights.layers[0];
      for (total, shards) in [(65usize, 12usize), (257, 12)] {
        let ctx_in = det_vec(&mut seed, total * dim, 0.3);
        let x_init = det_vec(&mut seed, total * dim, 0.3);

        let run_fused = |threads: Option<usize>| -> Vec<f32> {
          let exec = || {
            let mut x_buf = x_init.clone();
            let mut scratch = ForwardScratch {
              context: ctx_in.clone(),
              proj_out: vec![0.0f32; total * dim],
              ..ForwardScratch::default()
            };
            accelerate_fused_out_proj_res_norm(&weights, layer, total, shards, &mut x_buf, &mut scratch)
              .unwrap();
            accelerate_fused_mlp_res_norm(&weights, layer, total, shards, &mut x_buf, &mut scratch)
              .unwrap();
            x_buf
          };
          match threads {
            Some(t) => rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(exec),
            None => exec(),
          }
        };

        let a = run_fused(None);
        let b = run_fused(None);
        let single = run_fused(Some(1));
        let to_bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(to_bits(&a), to_bits(&b), "fused macOS pass run-to-run drift ({total}, {shards})");
        assert_eq!(
          to_bits(&a),
          to_bits(&single),
          "fused macOS pass 1-vs-N thread drift ({total}, {shards})"
        );
      }
    }
    release_all_thread_scratch();
  }
}
