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
/// into `out`, bit-identical to elementwise [`f16_bits_to_f32`]. Uses ARMv8 NEON `fcvtl`/`fcvtl2`
/// on `aarch64` (8 elements per 2 instructions) and parallelizes across Rayon chunks for large
/// weight tensors so layer-streamed F16→F32 decode adds <0.5 ms per layer.
pub fn decode_f16_le_to_f32(raw: &[u8], out: &mut [f32]) {
  debug_assert_eq!(raw.len(), out.len() * 2);
  const PAR_ELEM_THRESHOLD: usize = 65_536;
  if out.len() >= PAR_ELEM_THRESHOLD {
    use rayon::prelude::*;
    const CHUNK_ELEMS: usize = 32_768;
    out
      .par_chunks_mut(CHUNK_ELEMS)
      .zip(raw.par_chunks(CHUNK_ELEMS * 2))
      .for_each(|(dst, src)| decode_f16_le_chunk(src, dst));
  } else {
    decode_f16_le_chunk(raw, out);
  }
}

#[inline]
fn decode_f16_le_chunk(raw: &[u8], out: &mut [f32]) {
  #[cfg(target_arch = "aarch64")]
  {
    let n = out.len();
    let vec_n = n & !7usize;
    let src_ptr = raw.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: `aarch64` guarantees base ARMv8.0 AdvSIMD (`ld1`, `fcvtl`, `fcvtl2`, `st1`).
    // `i + 8 <= n` implies `src_ptr.add(i * 2)` has 16 readable bytes and `dst_ptr.add(i)`
    // has 8 writable `f32`s.
    unsafe {
      while i < vec_n {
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
    for j in vec_n..n {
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
    // Include all 65,536 patterns + 5 extra elements to exercise both Rayon chunking and SIMD tail.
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
}
