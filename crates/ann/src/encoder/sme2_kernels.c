#include <arm_sme.h>
#include <stdint.h>
#include <stddef.h>

/* IEEE-754 non-fused multiply/add required for bit-identical Q8_BLOCK=32 parity. */
#pragma STDC FP_CONTRACT OFF

__arm_locally_streaming uint64_t vorpal_sme2_svcntb(void) {
  return svcntb();
}

/*
 * Exact Q8_BLOCK=32 SME2 SMOPA over 1..=12 rows x n_panels (each 16 cols).
 *
 * Layout:
 * - a_packed: [blocks][8][64] bytes (rows 0..16 x 4 consecutive K-bytes per k4 step)
 * - x_scales: [rows][blocks] f32
 * - b_packed: [n_panels][blocks][8][64] bytes (cols 0..16 x 4 consecutive K-bytes)
 * - b_scales: [n_panels][blocks][16] f32
 * - out:      row-major [rows][ldc], writes cols 0..(n_panels * 16)
 *
 * Runs the entire column panel sweep inside ONE streaming-mode entry to amortize
 * smstart/smstop while keeping all f64 accumulators resident in Z registers (zero spills).
 */
__arm_locally_streaming __arm_new("za")
void vorpal_sme2_q8b32_12x16_panels(
    const int8_t *a_packed,
    const float *x_scales,
    const int8_t *b_packed,
    const float *b_scales,
    size_t blocks,
    size_t n_panels,
    float *out,
    size_t ldc
) {
  svbool_t pg8 = svptrue_b8();
  svbool_t pg32 = svptrue_b32();
  svbool_t pg64 = svptrue_b64();
  size_t panel_c_stride = blocks * 512;
  size_t panel_s_stride = blocks * 16;

  for (size_t p = 0; p < n_panels; ++p) {
    const int8_t *bp_base = b_packed + p * panel_c_stride;
    const float *bs_base = b_scales + p * panel_s_stride;

    svfloat64_t a00 = svdup_f64(0.0), a01 = svdup_f64(0.0);
    svfloat64_t a10 = svdup_f64(0.0), a11 = svdup_f64(0.0);
    svfloat64_t a20 = svdup_f64(0.0), a21 = svdup_f64(0.0);
    svfloat64_t a30 = svdup_f64(0.0), a31 = svdup_f64(0.0);
    svfloat64_t a40 = svdup_f64(0.0), a41 = svdup_f64(0.0);
    svfloat64_t a50 = svdup_f64(0.0), a51 = svdup_f64(0.0);
    svfloat64_t a60 = svdup_f64(0.0), a61 = svdup_f64(0.0);
    svfloat64_t a70 = svdup_f64(0.0), a71 = svdup_f64(0.0);
    svfloat64_t a80 = svdup_f64(0.0), a81 = svdup_f64(0.0);
    svfloat64_t a90 = svdup_f64(0.0), a91 = svdup_f64(0.0);
    svfloat64_t aa0 = svdup_f64(0.0), aa1 = svdup_f64(0.0);
    svfloat64_t ab0 = svdup_f64(0.0), ab1 = svdup_f64(0.0);

    for (size_t b = 0; b < blocks; ++b) {
      svzero_za();
      const int8_t *ap = a_packed + b * 512;
      const int8_t *bp = bp_base + b * 512;
#pragma clang loop unroll(full)
      for (int k4 = 0; k4 < 8; ++k4) {
        svint8_t va = svld1_s8(pg8, ap + k4 * 64);
        svint8_t vb = svld1_s8(pg8, bp + k4 * 64);
        svmopa_za32_s8_m(0, pg8, pg8, va, vb);
      }
      svfloat32_t w = svld1_f32(pg32, bs_base + b * 16);
      svfloat64_t sw0 = svcvt_f64_f32_x(pg64, svzip1_f32(w, w));
      svfloat64_t sw1 = svcvt_f64_f32_x(pg64, svzip2_f32(w, w));

#define VORPAL_ACC_ROW(R, X0, X1)                                                       \
  do {                                                                                  \
    svfloat64_t sx = svdup_f64((double)x_scales[(R) * blocks + b]);                     \
    svint32_t d = svread_hor_za32_s32_m(svundef_s32(), pg32, 0, (R));                   \
    svfloat64_t d0 = svcvt_f64_s64_x(pg64, svunpklo_s64(d));                            \
    svfloat64_t d1 = svcvt_f64_s64_x(pg64, svunpkhi_s64(d));                            \
    (X0) = svadd_f64_x(pg64, (X0), svmul_f64_x(pg64, d0, svmul_f64_x(pg64, sx, sw0)));  \
    (X1) = svadd_f64_x(pg64, (X1), svmul_f64_x(pg64, d1, svmul_f64_x(pg64, sx, sw1)));  \
  } while (0)

      VORPAL_ACC_ROW(0, a00, a01);
      VORPAL_ACC_ROW(1, a10, a11);
      VORPAL_ACC_ROW(2, a20, a21);
      VORPAL_ACC_ROW(3, a30, a31);
      VORPAL_ACC_ROW(4, a40, a41);
      VORPAL_ACC_ROW(5, a50, a51);
      VORPAL_ACC_ROW(6, a60, a61);
      VORPAL_ACC_ROW(7, a70, a71);
      VORPAL_ACC_ROW(8, a80, a81);
      VORPAL_ACC_ROW(9, a90, a91);
      VORPAL_ACC_ROW(10, aa0, aa1);
      VORPAL_ACC_ROW(11, ab0, ab1);
#undef VORPAL_ACC_ROW
    }

    float *col_out = out + p * 16;
#define VORPAL_STORE_ROW(R, X0, X1)                                                     \
  svst1_f32(                                                                            \
      pg32,                                                                             \
      col_out + (R) * ldc,                                                              \
      svuzp1_f32(svcvt_f32_f64_x(pg64, (X0)), svcvt_f32_f64_x(pg64, (X1)))              \
  )
    VORPAL_STORE_ROW(0, a00, a01);
    VORPAL_STORE_ROW(1, a10, a11);
    VORPAL_STORE_ROW(2, a20, a21);
    VORPAL_STORE_ROW(3, a30, a31);
    VORPAL_STORE_ROW(4, a40, a41);
    VORPAL_STORE_ROW(5, a50, a51);
    VORPAL_STORE_ROW(6, a60, a61);
    VORPAL_STORE_ROW(7, a70, a71);
    VORPAL_STORE_ROW(8, a80, a81);
    VORPAL_STORE_ROW(9, a90, a91);
    VORPAL_STORE_ROW(10, aa0, aa1);
    VORPAL_STORE_ROW(11, ab0, ab1);
#undef VORPAL_STORE_ROW
  }
}

/* Tail variant for 1..=11 rows x n_panels (each 16 cols), bit-identical to scalar f64. */
__arm_locally_streaming __arm_new("za")
void vorpal_sme2_q8b32_mx16_panels(
    const int8_t *a_packed,
    const float *x_scales,
    size_t tile_rows,
    const int8_t *b_packed,
    const float *b_scales,
    size_t blocks,
    size_t n_panels,
    float *out,
    size_t ldc
) {
  svbool_t pg8 = svptrue_b8();
  svbool_t pg32 = svptrue_b32();
  svbool_t pg64 = svptrue_b64();
  size_t panel_c_stride = blocks * 512;
  size_t panel_s_stride = blocks * 16;

  for (size_t p = 0; p < n_panels; ++p) {
    const int8_t *bp_base = b_packed + p * panel_c_stride;
    const float *bs_base = b_scales + p * panel_s_stride;
    double acc[12][16];
    svfloat64_t zero = svdup_f64(0.0);
    for (size_t r = 0; r < tile_rows; ++r) {
      svst1_f64(pg64, &acc[r][0], zero);
      svst1_f64(pg64, &acc[r][8], zero);
    }
    for (size_t b = 0; b < blocks; ++b) {
      svzero_za();
      const int8_t *ap = a_packed + b * 512;
      const int8_t *bp = bp_base + b * 512;
#pragma clang loop unroll(full)
      for (int k4 = 0; k4 < 8; ++k4) {
        svint8_t va = svld1_s8(pg8, ap + k4 * 64);
        svint8_t vb = svld1_s8(pg8, bp + k4 * 64);
        svmopa_za32_s8_m(0, pg8, pg8, va, vb);
      }
      svfloat32_t w = svld1_f32(pg32, bs_base + b * 16);
      svfloat64_t sw0 = svcvt_f64_f32_x(pg64, svzip1_f32(w, w));
      svfloat64_t sw1 = svcvt_f64_f32_x(pg64, svzip2_f32(w, w));
      for (uint32_t r = 0; r < (uint32_t)tile_rows; ++r) {
        svfloat64_t sx = svdup_f64((double)x_scales[r * blocks + b]);
        svint32_t d = svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r);
        svfloat64_t d0 = svcvt_f64_s64_x(pg64, svunpklo_s64(d));
        svfloat64_t d1 = svcvt_f64_s64_x(pg64, svunpkhi_s64(d));
        svfloat64_t v0 = svadd_f64_x(pg64, svld1_f64(pg64, &acc[r][0]), svmul_f64_x(pg64, d0, svmul_f64_x(pg64, sx, sw0)));
        svfloat64_t v1 = svadd_f64_x(pg64, svld1_f64(pg64, &acc[r][8]), svmul_f64_x(pg64, d1, svmul_f64_x(pg64, sx, sw1)));
        svst1_f64(pg64, &acc[r][0], v0);
        svst1_f64(pg64, &acc[r][8], v1);
      }
    }
    float *col_out = out + p * 16;
    for (size_t r = 0; r < tile_rows; ++r) {
      svfloat32_t row = svuzp1_f32(
          svcvt_f32_f64_x(pg64, svld1_f64(pg64, &acc[r][0])),
          svcvt_f32_f64_x(pg64, svld1_f64(pg64, &acc[r][8]))
      );
      svst1_f32(pg32, col_out + r * ldc, row);
    }
  }
}

/*
 * Full-K per-row W8A8 SME2 SMOPA: 32 rows x 32 cols (4 ZA tiles) across n_pairs pairs
 * of 16-col panels (4.89 TOPS on Apple M5 Max). Exact i32 accumulation over K, single
 * f32 rescale at tile exit.
 */
__arm_locally_streaming __arm_new("za")
void vorpal_sme2_w8a8_32x32_pairs(
    const int8_t *a_p0,
    const int8_t *a_p1,
    const float *x_scales,
    const int8_t *b_packed,
    const float *b_scales,
    size_t k4_steps,
    size_t n_pairs,
    float *out,
    size_t ldc
) {
  svbool_t pg8 = svptrue_b8();
  svbool_t pg32 = svptrue_b32();
  size_t panel_bytes = k4_steps * 64;

  for (size_t pair = 0; pair < n_pairs; ++pair) {
    const int8_t *bp0 = b_packed + (2 * pair) * panel_bytes;
    const int8_t *bp1 = bp0 + panel_bytes;
    svzero_za();
    for (size_t k4 = 0; k4 < k4_steps; ++k4) {
      size_t off = k4 * 64;
      svint8_t va0 = svld1_s8(pg8, a_p0 + off);
      svint8_t va1 = svld1_s8(pg8, a_p1 + off);
      svint8_t vb0 = svld1_s8(pg8, bp0 + off);
      svint8_t vb1 = svld1_s8(pg8, bp1 + off);
      svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
      svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
      svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
      svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
    }
    svfloat32_t sw0 = svld1_f32(pg32, b_scales + pair * 32);
    svfloat32_t sw1 = svld1_f32(pg32, b_scales + pair * 32 + 16);
    float *col_out = out + pair * 32;
    for (uint32_t r = 0; r < 16; ++r) {
      svfloat32_t sx0 = svdup_f32(x_scales[r]);
      svfloat32_t sx1 = svdup_f32(x_scales[r + 16]);
      svfloat32_t d0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r));
      svfloat32_t d1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r));
      svfloat32_t d2 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r));
      svfloat32_t d3 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r));
      svst1_f32(pg32, col_out + r * ldc,            svmul_f32_x(pg32, d0, svmul_f32_x(pg32, sx0, sw0)));
      svst1_f32(pg32, col_out + r * ldc + 16,       svmul_f32_x(pg32, d1, svmul_f32_x(pg32, sx0, sw1)));
      svst1_f32(pg32, col_out + (r + 16) * ldc,     svmul_f32_x(pg32, d2, svmul_f32_x(pg32, sx1, sw0)));
      svst1_f32(pg32, col_out + (r + 16) * ldc + 16,svmul_f32_x(pg32, d3, svmul_f32_x(pg32, sx1, sw1)));
    }
  }
}

/*
 * Pack up to 32 rows of f32 [m_rem][k] (even k) into a_strip [k/2][64] __fp16:
 *   a_strip[k2 * 64 + 0..32]  = rows 0..16, interleaved (k, k+1) pairs
 *   a_strip[k2 * 64 + 32..64] = rows 16..32, interleaved (k, k+1) pairs
 * Unused tail rows (r >= m_rem) are zero-filled so the full 32x32 FMOPA stays clean.
 */
void vorpal_pack_f32_to_f16_strip32(
    const float *src,
    size_t m_rem,
    size_t k,
    __fp16 *dst
) {
  size_t k2_steps = k / 2;
  for (size_t k2 = 0; k2 < k2_steps; ++k2) {
    __fp16 *p0 = dst + k2 * 64;
    __fp16 *p1 = p0 + 32;
    size_t kk = k2 * 2;
    for (size_t r = 0; r < 16; ++r) {
      if (r < m_rem) {
        const float *row = src + r * k + kk;
        p0[r * 2]     = (__fp16)row[0];
        p0[r * 2 + 1] = (__fp16)row[1];
      } else {
        p0[r * 2]     = (__fp16)0.0f;
        p0[r * 2 + 1] = (__fp16)0.0f;
      }
      if (r + 16 < m_rem) {
        const float *row = src + (r + 16) * k + kk;
        p1[r * 2]     = (__fp16)row[0];
        p1[r * 2 + 1] = (__fp16)row[1];
      } else {
        p1[r * 2]     = (__fp16)0.0f;
        p1[r * 2 + 1] = (__fp16)0.0f;
      }
    }
  }
}

/*
 * Pack up to 32 rows of raw little-endian IEEE-754 binary16 [n_rem][k] (even k) into
 * one 32-col SME2 FMOPA panel [k/2][64] __fp16 (two 16-col subpanels per k2 step).
 */
void vorpal_pack_f16_panel32(
    const __fp16 *src,
    size_t n_rem,
    size_t k,
    __fp16 *dst
) {
  size_t k2_steps = k / 2;
  for (size_t k2 = 0; k2 < k2_steps; ++k2) {
    __fp16 *p0 = dst + k2 * 64;
    __fp16 *p1 = p0 + 32;
    size_t kk = k2 * 2;
    for (size_t c = 0; c < 16; ++c) {
      if (c < n_rem) {
        const __fp16 *row = src + c * k + kk;
        p0[c * 2]     = row[0];
        p0[c * 2 + 1] = row[1];
      } else {
        p0[c * 2]     = (__fp16)0.0f;
        p0[c * 2 + 1] = (__fp16)0.0f;
      }
      if (c + 16 < n_rem) {
        const __fp16 *row = src + (c + 16) * k + kk;
        p1[c * 2]     = row[0];
        p1[c * 2 + 1] = row[1];
      } else {
        p1[c * 2]     = (__fp16)0.0f;
        p1[c * 2 + 1] = (__fp16)0.0f;
      }
    }
  }
}

/*
 * 4-ZA-tile (32x32) SME2 FMOPA FP16xFP16 -> FP32 over a shard of consecutive 32-row
 * M-strips (`rows` total, strip s packed at a_strips + s * k2_steps * 64) and all 32-col
 * B panels covering n_cols output columns, inside ONE streaming-mode entry. Every output
 * element is one za32 tile lane reduced in strictly ascending K, so results do not depend
 * on how rows are split into shards.
 */
__arm_locally_streaming __arm_new("za")
void vorpal_sme2_f16f32_shard(
    const __fp16 *a_strips,
    const __fp16 *b_panels,
    size_t k2_steps,
    size_t rows,
    size_t n_cols,
    float *out,
    size_t ldc
) {
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  size_t panel_elems = k2_steps * 64;
  size_t n_tiles = (n_cols + 31) / 32;

  for (size_t r0 = 0; r0 < rows; r0 += 32) {
    const __fp16 *a_strip = a_strips + (r0 / 32) * panel_elems;
    size_t m_rem = rows - r0 < 32 ? rows - r0 : 32;
    uint32_t m0 = (uint32_t)(m_rem < 16 ? m_rem : 16);
    uint32_t m1 = (uint32_t)(m_rem > 16 ? m_rem - 16 : 0);
    float *strip_out = out + r0 * ldc;

    for (size_t nt = 0; nt < n_tiles; ++nt) {
      const __fp16 *bp = b_panels + nt * panel_elems;
      svzero_za();
      for (size_t k2 = 0; k2 < k2_steps; ++k2) {
        size_t off = k2 * 64;
        svfloat16_t va0 = svld1_f16(pg16, a_strip + off);
        svfloat16_t va1 = svld1_f16(pg16, a_strip + off + 32);
        svfloat16_t vb0 = svld1_f16(pg16, bp + off);
        svfloat16_t vb1 = svld1_f16(pg16, bp + off + 32);
        svmopa_za32_f16_m(0, pg16, pg16, va0, vb0);
        svmopa_za32_f16_m(1, pg16, pg16, va0, vb1);
        svmopa_za32_f16_m(2, pg16, pg16, va1, vb0);
        svmopa_za32_f16_m(3, pg16, pg16, va1, vb1);
      }
      size_t col = nt * 32;
      float *col_out = strip_out + col;
      if (col + 32 <= n_cols) {
        for (uint32_t r = 0; r < m0; ++r) {
          svst1_f32(pg32, col_out + r * ldc,      svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r));
          svst1_f32(pg32, col_out + r * ldc + 16, svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r));
        }
        for (uint32_t r = 0; r < m1; ++r) {
          svst1_f32(pg32, col_out + (r + 16) * ldc,      svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r));
          svst1_f32(pg32, col_out + (r + 16) * ldc + 16, svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r));
        }
      } else {
        svbool_t pn0 = svwhilelt_b32((uint64_t)col, (uint64_t)n_cols);
        svbool_t pn1 = svwhilelt_b32((uint64_t)(col + 16), (uint64_t)n_cols);
        for (uint32_t r = 0; r < m0; ++r) {
          svst1_f32(pn0, col_out + r * ldc,      svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r));
          svst1_f32(pn1, col_out + r * ldc + 16, svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r));
        }
        for (uint32_t r = 0; r < m1; ++r) {
          svst1_f32(pn0, col_out + (r + 16) * ldc,      svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r));
          svst1_f32(pn1, col_out + (r + 16) * ldc + 16, svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r));
        }
      }
    }
  }
}
