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
