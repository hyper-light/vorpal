//! IEEE 754 binary16 ⇄ binary32 conversion, owned (semantic-tier Stage 6
//! packaging: the f16 weight variant). Round-to-nearest-even on narrowing — the
//! IEEE default and the deterministic choice; NaNs narrow to the canonical quiet
//! half NaN and widen quiet. The exhaustive oracle below round-trips every one of
//! the 65 536 half bit patterns.

/// Narrow one f32 to half bits, round-to-nearest-even.
pub fn f32_to_f16_bits(value: f32) -> u16 {
  let bits = value.to_bits();
  let sign = ((bits >> 16) & 0x8000) as u16;
  let exponent = ((bits >> 23) & 0xff) as i32;
  let mantissa = bits & 0x007f_ffff;
  if exponent == 0xff {
    // Inf stays inf; NaN narrows to the canonical quiet NaN.
    return if mantissa == 0 { sign | 0x7c00 } else { sign | 0x7e00 };
  }
  let unbiased = exponent - 127;
  if unbiased > 15 {
    return sign | 0x7c00; // overflow → signed infinity
  }
  if unbiased >= -14 {
    // Normal half: keep 10 mantissa bits, RNE on the 13 dropped ones. A rounding
    // carry rolls cleanly into the exponent field (up to infinity) by layout.
    let kept = mantissa >> 13;
    let rest = mantissa & 0x1fff;
    let half = (((unbiased + 15) as u32) << 10) | kept;
    let round_up = rest > 0x1000 || (rest == 0x1000 && (kept & 1) == 1);
    return sign | (half + round_up as u32) as u16;
  }
  if unbiased < -25 {
    return sign; // underflow → signed zero (2⁻²⁵ itself ties to even = zero)
  }
  // Subnormal half: explicit leading 1, shifted into the 10-bit field, RNE. A
  // carry rolls into the smallest normal — again layout-correct.
  let mantissa = mantissa | 0x0080_0000;
  let shift = (13 - 14 - unbiased) as u32; // bits dropped: 13 + (-14 - unbiased)
  let kept = mantissa >> shift;
  let rest = mantissa & ((1u32 << shift) - 1);
  let halfway = 1u32 << (shift - 1);
  let round_up = rest > halfway || (rest == halfway && (kept & 1) == 1);
  sign | (kept + round_up as u32) as u16
}

/// Widen half bits to f32 (exact — every half value is representable).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
  let sign = ((bits & 0x8000) as u32) << 16;
  let exponent = ((bits >> 10) & 0x1f) as u32;
  let mantissa = (bits & 0x03ff) as u32;
  let value = match (exponent, mantissa) {
    (0, 0) => sign,
    (0, _) => {
      // Subnormal: normalize into f32's implicit-1 form.
      let mut biased = 113u32; // exponent of 2^-14 in f32 bias
      let mut wide = mantissa << 13;
      while wide & 0x0080_0000 == 0 {
        wide <<= 1;
        biased -= 1;
      }
      sign | (biased << 23) | (wide & 0x007f_ffff)
    }
    (0x1f, 0) => sign | 0x7f80_0000,
    (0x1f, _) => sign | 0x7fc0_0000 | (mantissa << 13), // quiet NaN, payload kept
    (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
  };
  f32::from_bits(value)
}

/// Widen a contiguous slice of little-endian IEEE-754 binary16 bytes (`raw.len() == out.len() * 2`)
/// into `out`, bit-identical to elementwise [`f16_bits_to_f32`]. Uses 4×-unrolled ARMv8 NEON
/// `fcvtl`/`fcvtl2` on `aarch64` (32 elements per loop iteration). Tensors whose f32 output fits
/// within one performance-cluster L2 cache decode serially on the calling thread to avoid Rayon
/// barrier and cross-cluster cache-coherency overhead; larger tensors split into coarse
/// hardware-parallel chunks.
pub fn decode_f16_le_to_f32(raw: &[u8], out: &mut [f32]) {
  debug_assert_eq!(raw.len(), out.len() * 2);
  if out.len() > serial_decode_elems() {
    use rayon::prelude::*;
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk_elems = out.len().div_ceil(workers).next_multiple_of(32);
    out
      .par_chunks_mut(chunk_elems)
      .zip(raw.par_chunks(chunk_elems * 2))
      .for_each(|(dst, src)| decode_f16_le_chunk(src, dst));
  } else {
    decode_f16_le_chunk(raw, out);
  }
}

/// Largest output, in `f32`s, [`decode_f16_le_to_f32`] decodes serially: one
/// performance-cluster L2 (8 MiB when the probe is unavailable).
fn serial_decode_elems() -> usize {
  super::cache::perf_l2_cache_bytes().unwrap_or(8 << 20) / std::mem::size_of::<f32>()
}

#[inline]
fn decode_f16_le_chunk(raw: &[u8], out: &mut [f32]) {
  #[cfg(target_arch = "aarch64")]
  {
    let n = out.len().min(raw.len() / 2);
    let vec32_n = n & !31usize;
    let vec8_n = n & !7usize;
    let src_ptr = raw.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: `aarch64` guarantees base ARMv8.0 AdvSIMD (`ldp`, `ldr`, `fcvtl`, `fcvtl2`, `stp`).
    // `n <= out.len()` and `2 * n <= raw.len()` for any inputs, so
    // `i + 32 <= n` guarantees 64 readable source bytes and 32 writable destination `f32`s;
    // `i + 8 <= n` guarantees 16 readable source bytes and 8 writable destination `f32`s.
    unsafe {
      while i < vec32_n {
        let sp = src_ptr.add(i * 2);
        let dp = dst_ptr.add(i);
        std::arch::asm!(
          "ldp q0, q1, [{src}]",
          "ldp q2, q3, [{src}, #32]",
          "fcvtl  v4.4s, v0.4h",
          "fcvtl2 v5.4s, v0.8h",
          "fcvtl  v6.4s, v1.4h",
          "fcvtl2 v7.4s, v1.8h",
          "stp q4, q5, [{dst}]",
          "stp q6, q7, [{dst}, #32]",
          "fcvtl  v4.4s, v2.4h",
          "fcvtl2 v5.4s, v2.8h",
          "fcvtl  v6.4s, v3.4h",
          "fcvtl2 v7.4s, v3.8h",
          "stp q4, q5, [{dst}, #64]",
          "stp q6, q7, [{dst}, #96]",
          src = in(reg) sp,
          dst = in(reg) dp,
          out("v0") _,
          out("v1") _,
          out("v2") _,
          out("v3") _,
          out("v4") _,
          out("v5") _,
          out("v6") _,
          out("v7") _,
          options(nostack),
        );
        i += 32;
      }
      while i < vec8_n {
        let sp = src_ptr.add(i * 2);
        let dp = dst_ptr.add(i);
        std::arch::asm!(
          "ldr q0, [{src}]",
          "fcvtl v1.4s, v0.4h",
          "fcvtl2 v2.4s, v0.8h",
          "stp q1, q2, [{dst}]",
          src = in(reg) sp,
          dst = in(reg) dp,
          out("v0") _,
          out("v1") _,
          out("v2") _,
          options(nostack),
        );
        i += 8;
      }
    }
    for j in vec8_n..n {
      out[j] = f16_bits_to_f32(u16::from_le_bytes([raw[j * 2], raw[j * 2 + 1]]));
    }
  }
  #[cfg(not(target_arch = "aarch64"))]
  {
    for (slot, pair) in out.iter_mut().zip(raw.chunks_exact(2)) {
      *slot = f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn known_values_narrow_exactly() {
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
    assert_eq!(f32_to_f16_bits(0.5), 0x3800);
    assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
    assert_eq!(f32_to_f16_bits(65504.0), 0x7bff, "largest finite half");
    assert_eq!(f32_to_f16_bits(65520.0), 0x7c00, "just past the cliff → inf");
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
    assert_eq!(f32_to_f16_bits(5.960_464_5e-8), 0x0001, "smallest subnormal");
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000, "halfway ties to even zero");
    // 1 + 2^-11 sits exactly between 0x3c00 and 0x3c01 → ties to even (0x3c00).
    assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3c00);
    // Nudge past the tie and it must round up.
    assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11) + 2.0f32.powi(-20)), 0x3c01);
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
  }

  #[test]
  fn widening_is_exact_and_round_trips_every_half() {
    assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
    assert_eq!(f16_bits_to_f32(0x3800), 0.5);
    assert_eq!(f16_bits_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_bits_to_f32(0x0001), 5.960_464_5e-8);
    assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
    // EXHAUSTIVE: every half value widens then narrows back to its own bits
    // (NaNs compare as NaN-ness — payloads canonicalize).
    for bits in 0..=u16::MAX {
      let wide = f16_bits_to_f32(bits);
      if wide.is_nan() {
        assert!(f16_bits_to_f32(f32_to_f16_bits(wide)).is_nan());
      } else {
        assert_eq!(
          f32_to_f16_bits(wide),
          bits,
          "round-trip broke at half bit pattern {bits:#06x}"
        );
      }
    }
  }

  #[test]
  fn bulk_f16_decode_matches_scalar_for_all_65536_bit_patterns_and_tails() {
    // All 65,536 patterns + 5 extra elements to exercise the SIMD tail.
    let mut raw = Vec::with_capacity((65_536 + 5) * 2);
    for bits in 0..=u16::MAX {
      raw.extend_from_slice(&bits.to_le_bytes());
    }
    for extra in [0x3c00u16, 0xbc00, 0x0001, 0x7bff, 0x7c00] {
      raw.extend_from_slice(&extra.to_le_bytes());
    }
    let mut got = vec![0.0f32; 65_536 + 5];
    decode_f16_le_to_f32(&raw, &mut got);
    for (idx, (&actual, pair)) in got.iter().zip(raw.chunks_exact(2)).enumerate() {
      let bits = u16::from_le_bytes([pair[0], pair[1]]);
      let want = f16_bits_to_f32(bits);
      if want.is_nan() {
        assert!(actual.is_nan(), "idx {idx} ({bits:#06x}): expected NaN, got {actual}");
      } else {
        assert_eq!(
          actual.to_bits(),
          want.to_bits(),
          "idx {idx} ({bits:#06x}): got {:#010x} vs want {:#010x}",
          actual.to_bits(),
          want.to_bits()
        );
      }
    }
  }

  fn assert_widened(actual: f32, bits: u16, at: &str) {
    let want = f16_bits_to_f32(bits);
    if want.is_nan() {
      assert!(actual.is_nan(), "{at} ({bits:#06x}): expected NaN, got {actual}");
    } else {
      assert_eq!(actual.to_bits(), want.to_bits(), "{at} ({bits:#06x})");
    }
  }

  #[test]
  fn bulk_f16_decode_past_the_serial_limit_matches_scalar() {
    // Every half pattern, cycled past the serial limit so the decode splits across Rayon.
    let n = serial_decode_elems() + 37;
    let raw: Vec<u8> = (0..n).flat_map(|i| ((i % 65_536) as u16).to_le_bytes()).collect();
    let mut got = vec![0.0f32; n];
    decode_f16_le_to_f32(&raw, &mut got);
    for (idx, (&actual, pair)) in got.iter().zip(raw.chunks_exact(2)).enumerate() {
      assert_widened(actual, u16::from_le_bytes([pair[0], pair[1]]), &format!("idx {idx}"));
    }
  }

  #[test]
  fn chunk_decode_stops_at_the_shorter_of_raw_and_out() {
    let halves: Vec<u16> = (0..100u16).map(|i| i.wrapping_mul(653) ^ 0x3c00).collect();
    let raw: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
    let sentinel = f32::from_bits(0x7fc0_dead);

    // 45 whole pairs plus a dangling byte feeding 80 slots: 32-wide, 8-wide, and scalar
    // steps decode exactly 45 values and leave every later slot untouched.
    let mut out = vec![sentinel; 80];
    decode_f16_le_chunk(&raw[..91], &mut out);
    for (j, &actual) in out[..45].iter().enumerate() {
      assert_widened(actual, halves[j], &format!("short raw, slot {j}"));
    }
    assert!(out[45..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "wrote past raw");

    let mut out = vec![sentinel; 41];
    decode_f16_le_chunk(&raw, &mut out);
    for (j, &actual) in out.iter().enumerate() {
      assert_widened(actual, halves[j], &format!("short out, slot {j}"));
    }
  }
}
