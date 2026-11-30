#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Independent C competitors for Experiment 003 (Q4_0 x Q8_0 -> FP32 GEMV).
// Never called to implement any Forth numerical kernel.
// Build with -O3 -mcpu=native+dotprod -ffp-contract=fast (no -ffast-math).

#define QK4_0 32
#define QK8_0 32

typedef struct {
    uint16_t d;
    uint8_t qs[QK4_0 / 2];
} block_q4_0_ref;

typedef struct {
    uint16_t d;
    int8_t qs[QK8_0];
} block_q8_0_ref;

_Static_assert(sizeof(block_q4_0_ref) == 18, "block_q4_0_ref must be 18 bytes");
_Static_assert(sizeof(block_q8_0_ref) == 34, "block_q8_0_ref must be 34 bytes");

static inline float fp16_to_fp32(uint16_t h) {
    __fp16 tmp;
    memcpy(&tmp, &h, sizeof(tmp));
    return (float)tmp;
}

static inline float dot_q4_0_q8_0_neon_inline(const block_q4_0_ref *x,
                                              const block_q8_0_ref *y,
                                              size_t nb) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);

    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);
    float32x4_t sumv2 = vdupq_n_f32(0.0f);
    float32x4_t sumv3 = vdupq_n_f32(0.0f);

    size_t ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const uint8x16_t qx0 = vld1q_u8(x[ib + 0].qs);
        const uint8x16_t qx1 = vld1q_u8(x[ib + 1].qs);
        const uint8x16_t qx2 = vld1q_u8(x[ib + 2].qs);
        const uint8x16_t qx3 = vld1q_u8(x[ib + 3].qs);

        const int8x16_t x0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx0, m4b)), s8b);
        const int8x16_t x0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx0, 4)), s8b);
        const int8x16_t x1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx1, m4b)), s8b);
        const int8x16_t x1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx1, 4)), s8b);
        const int8x16_t x2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx2, m4b)), s8b);
        const int8x16_t x2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx2, 4)), s8b);
        const int8x16_t x3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx3, m4b)), s8b);
        const int8x16_t x3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx3, 4)), s8b);

        const int8x16_t y0l = vld1q_s8(y[ib + 0].qs);
        const int8x16_t y0h = vld1q_s8(y[ib + 0].qs + 16);
        const int8x16_t y1l = vld1q_s8(y[ib + 1].qs);
        const int8x16_t y1h = vld1q_s8(y[ib + 1].qs + 16);
        const int8x16_t y2l = vld1q_s8(y[ib + 2].qs);
        const int8x16_t y2h = vld1q_s8(y[ib + 2].qs + 16);
        const int8x16_t y3l = vld1q_s8(y[ib + 3].qs);
        const int8x16_t y3h = vld1q_s8(y[ib + 3].qs + 16);

        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0l, y0l), x0h, y0h);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x1l, y1l), x1h, y1h);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x2l, y2l), x2h, y2h);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x3l, y3l), x3h, y3h);

        sumv0 = vfmaq_n_f32(sumv0, vcvtq_f32_s32(p0), fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d));
        sumv1 = vfmaq_n_f32(sumv1, vcvtq_f32_s32(p1), fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d));
        sumv2 = vfmaq_n_f32(sumv2, vcvtq_f32_s32(p2), fp16_to_fp32(x[ib + 2].d) * fp16_to_fp32(y[ib + 2].d));
        sumv3 = vfmaq_n_f32(sumv3, vcvtq_f32_s32(p3), fp16_to_fp32(x[ib + 3].d) * fp16_to_fp32(y[ib + 3].d));
    }

    if (ib + 1 < nb) {
        const uint8x16_t qx0 = vld1q_u8(x[ib + 0].qs);
        const uint8x16_t qx1 = vld1q_u8(x[ib + 1].qs);
        const int8x16_t x0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx0, m4b)), s8b);
        const int8x16_t x0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx0, 4)), s8b);
        const int8x16_t x1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx1, m4b)), s8b);
        const int8x16_t x1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx1, 4)), s8b);
        const int8x16_t y0l = vld1q_s8(y[ib + 0].qs);
        const int8x16_t y0h = vld1q_s8(y[ib + 0].qs + 16);
        const int8x16_t y1l = vld1q_s8(y[ib + 1].qs);
        const int8x16_t y1h = vld1q_s8(y[ib + 1].qs + 16);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0l, y0l), x0h, y0h);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x1l, y1l), x1h, y1h);
        sumv0 = vfmaq_n_f32(sumv0, vcvtq_f32_s32(p0), fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d));
        sumv1 = vfmaq_n_f32(sumv1, vcvtq_f32_s32(p1), fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d));
        ib += 2;
    }

    if (ib < nb) {
        const uint8x16_t qx = vld1q_u8(x[ib].qs);
        const int8x16_t xl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx, m4b)), s8b);
        const int8x16_t xh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx, 4)), s8b);
        const int8x16_t yl = vld1q_s8(y[ib].qs);
        const int8x16_t yh = vld1q_s8(y[ib].qs + 16);
        const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), xl, yl), xh, yh);
        sumv0 = vfmaq_n_f32(sumv0, vcvtq_f32_s32(p), fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d));
    }

    return vaddvq_f32(vaddq_f32(vaddq_f32(sumv0, sumv1), vaddq_f32(sumv2, sumv3)));
}

__attribute__((noinline))
static float dot_q4_0_q8_0_c_single(const block_q4_0_ref *x, const block_q8_0_ref *y, size_t nb) {
    return dot_q4_0_q8_0_neon_inline(x, y, nb);
}

// C competitor 1: Repeated single-row dot-product function calls (non-inlined call per row).
__attribute__((noinline))
void gemv_q4_0_q8_0_c_dot_loop(const void *W, const void *x, float *y, size_t M, size_t K) {
    const size_t nb = K / QK4_0;
    const block_q4_0_ref *w = (const block_q4_0_ref *)W;
    const block_q8_0_ref *xv = (const block_q8_0_ref *)x;
    for (size_t r = 0; r < M; ++r) {
        y[r] = dot_q4_0_q8_0_c_single(w + r * nb, xv, nb);
    }
}

// C competitor 2: Whole-matrix single-row native C loop (inlined dot).
__attribute__((noinline))
void gemv_q4_0_q8_0_c_rowloop(const void *W, const void *x, float *y, size_t M, size_t K) {
    const size_t nb = K / QK4_0;
    const block_q4_0_ref *w = (const block_q4_0_ref *)W;
    const block_q8_0_ref *xv = (const block_q8_0_ref *)x;
    for (size_t r = 0; r < M; ++r) {
        y[r] = dot_q4_0_q8_0_neon_inline(w + r * nb, xv, nb);
    }
}

// C competitor 3: Competitive 4-row fused NEON+SDOT GEMV.
// Shares Q8_0 activation loads and scale conversion across 4 rows, packs 4 int32
// row sums via vpaddq_s32 into one float32x4_t accumulator (2-block K unrolled).
static inline float32x4_t fused4_step(
    float32x4_t acc,
    const block_q4_0_ref *w0, const block_q4_0_ref *w1,
    const block_q4_0_ref *w2, const block_q4_0_ref *w3,
    const block_q8_0_ref *xb,
    uint8x16_t m4b, int8x16_t s8b) {
    const int8x16_t xl = vld1q_s8(xb->qs);
    const int8x16_t xh = vld1q_s8(xb->qs + 16);

    const uint8x16_t q0 = vld1q_u8(w0->qs);
    const uint8x16_t q1 = vld1q_u8(w1->qs);
    const uint8x16_t q2 = vld1q_u8(w2->qs);
    const uint8x16_t q3 = vld1q_u8(w3->qs);

    const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b);
    const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b);
    const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b);
    const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b);
    const int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), s8b);
    const int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), s8b);
    const int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), s8b);
    const int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), s8b);

    const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, xl), w0h, xh);
    const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, xl), w1h, xh);
    const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, xl), w2h, xh);
    const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, xl), w3h, xh);

    const int32x4_t s01 = vpaddq_s32(p0, p1);
    const int32x4_t s23 = vpaddq_s32(p2, p3);
    const float32x4_t sumf = vcvtq_f32_s32(vpaddq_s32(s01, s23));

    __fp16 dw_h[4];
    memcpy(&dw_h[0], &w0->d, 2);
    memcpy(&dw_h[1], &w1->d, 2);
    memcpy(&dw_h[2], &w2->d, 2);
    memcpy(&dw_h[3], &w3->d, 2);
    const float32x4_t dw = vcvt_f32_f16(vld1_f16(dw_h));
    const float dx = fp16_to_fp32(xb->d);
    const float32x4_t scales = vmulq_n_f32(dw, dx);
    return vfmaq_f32(acc, sumf, scales);
}

__attribute__((noinline))
void gemv_q4_0_q8_0_c_fused4(const void *W, const void *x, float *y, size_t M, size_t K) {
    const size_t nb = K / QK4_0;
    const block_q4_0_ref *w = (const block_q4_0_ref *)W;
    const block_q8_0_ref *xv = (const block_q8_0_ref *)x;

    if (M == 0) return;
    if (nb == 0) {
        memset(y, 0, M * sizeof(float));
        return;
    }

    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);

    size_t r = 0;
    for (; r + 3 < M; r += 4) {
        const block_q4_0_ref *w0 = w + (r + 0) * nb;
        const block_q4_0_ref *w1 = w + (r + 1) * nb;
        const block_q4_0_ref *w2 = w + (r + 2) * nb;
        const block_q4_0_ref *w3 = w + (r + 3) * nb;

        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            acc0 = fused4_step(acc0, &w0[ib + 0], &w1[ib + 0], &w2[ib + 0], &w3[ib + 0], &xv[ib + 0], m4b, s8b);
            acc1 = fused4_step(acc1, &w0[ib + 1], &w1[ib + 1], &w2[ib + 1], &w3[ib + 1], &xv[ib + 1], m4b, s8b);
        }
        acc0 = vaddq_f32(acc0, acc1);
        if (ib < nb) {
            acc0 = fused4_step(acc0, &w0[ib], &w1[ib], &w2[ib], &w3[ib], &xv[ib], m4b, s8b);
        }
        vst1q_f32(y + r, acc0);
    }

    for (; r < M; ++r) {
        y[r] = dot_q4_0_q8_0_neon_inline(w + r * nb, xv, nb);
    }
}
