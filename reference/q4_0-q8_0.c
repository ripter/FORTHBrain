#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Independent C competitors for Experiment 002 (Q4_0 x Q8_0).
// Never called to implement any Forth numerical kernel.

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

// Exact integer dot product of one Q4_0 block and one Q8_0 block (unscaled).
__attribute__((noinline))
int32_t block_idot_q4_0_q8_0_scalar(const void *vx, const void *vy) {
    const block_q4_0_ref *x = (const block_q4_0_ref *)vx;
    const block_q8_0_ref *y = (const block_q8_0_ref *)vy;
    int32_t sumi0 = 0;
    int32_t sumi1 = 0;
    for (int j = 0; j < 16; ++j) {
        int32_t v0 = (int32_t)(x->qs[j] & 0x0F) - 8;
        int32_t v1 = (int32_t)(x->qs[j] >> 4) - 8;
        sumi0 += v0 * (int32_t)y->qs[j];
        sumi1 += v1 * (int32_t)y->qs[j + 16];
    }
    return sumi0 + sumi1;
}

// C. Scalar native C reference (FP32 accumulation).
// Build with -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off.
__attribute__((noinline))
float dot_q4_0_q8_0_scalar(const void *vx, const void *vy, size_t n) {
    const block_q4_0_ref *x = (const block_q4_0_ref *)vx;
    const block_q8_0_ref *y = (const block_q8_0_ref *)vy;
    const size_t nb = n / 32;
    float sumf = 0.0f;
    for (size_t ib = 0; ib < nb; ++ib) {
        int32_t sumi0 = 0;
        int32_t sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            int32_t v0 = (int32_t)(x[ib].qs[j] & 0x0F) - 8;
            int32_t v1 = (int32_t)(x[ib].qs[j] >> 4) - 8;
            sumi0 += v0 * (int32_t)y[ib].qs[j];
            sumi1 += v1 * (int32_t)y[ib].qs[j + 16];
        }
        int32_t sumi = sumi0 + sumi1;
        float d = fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d);
        sumf += (float)sumi * d;
    }
    return sumf;
}

// C2. Scalar native C reference (FP64 accumulation).
__attribute__((noinline))
double dot_q4_0_q8_0_scalar_f64(const void *vx, const void *vy, size_t n) {
    const block_q4_0_ref *x = (const block_q4_0_ref *)vx;
    const block_q8_0_ref *y = (const block_q8_0_ref *)vy;
    const size_t nb = n / 32;
    double sumf = 0.0;
    for (size_t ib = 0; ib < nb; ++ib) {
        int32_t sumi0 = 0;
        int32_t sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            int32_t v0 = (int32_t)(x[ib].qs[j] & 0x0F) - 8;
            int32_t v1 = (int32_t)(x[ib].qs[j] >> 4) - 8;
            sumi0 += v0 * (int32_t)y[ib].qs[j];
            sumi1 += v1 * (int32_t)y[ib].qs[j + 16];
        }
        int32_t sumi = sumi0 + sumi1;
        double d = (double)fp16_to_fp32(x[ib].d) * (double)fp16_to_fp32(y[ib].d);
        sumf += (double)sumi * d;
    }
    return sumf;
}

// D. Optimized ARM64 NEON + SDOT C reference.
// Build with -O3 -mcpu=native+dotprod -ffp-contract=fast (no -ffast-math).
// 4-block unrolled main loop with 4 independent FP32 accumulators + NEON SDOT tail.
__attribute__((noinline))
float dot_q4_0_q8_0_neon(const void *vx, const void *vy, size_t n) {
    const block_q4_0_ref *x = (const block_q4_0_ref *)vx;
    const block_q8_0_ref *y = (const block_q8_0_ref *)vy;
    const size_t nb = n / 32;

    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);

    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);
    float32x4_t sumv2 = vdupq_n_f32(0.0f);
    float32x4_t sumv3 = vdupq_n_f32(0.0f);

    size_t ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const block_q4_0_ref *x0 = &x[ib + 0];
        const block_q4_0_ref *x1 = &x[ib + 1];
        const block_q4_0_ref *x2 = &x[ib + 2];
        const block_q4_0_ref *x3 = &x[ib + 3];

        const block_q8_0_ref *y0 = &y[ib + 0];
        const block_q8_0_ref *y1 = &y[ib + 1];
        const block_q8_0_ref *y2 = &y[ib + 2];
        const block_q8_0_ref *y3 = &y[ib + 3];

        const uint8x16_t qx0 = vld1q_u8(x0->qs);
        const uint8x16_t qx1 = vld1q_u8(x1->qs);
        const uint8x16_t qx2 = vld1q_u8(x2->qs);
        const uint8x16_t qx3 = vld1q_u8(x3->qs);

        const int8x16_t x0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx0, m4b)), s8b);
        const int8x16_t x0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx0, 4)), s8b);
        const int8x16_t x1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx1, m4b)), s8b);
        const int8x16_t x1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx1, 4)), s8b);
        const int8x16_t x2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx2, m4b)), s8b);
        const int8x16_t x2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx2, 4)), s8b);
        const int8x16_t x3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx3, m4b)), s8b);
        const int8x16_t x3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx3, 4)), s8b);

        const int8x16_t y0l = vld1q_s8(y0->qs);
        const int8x16_t y0h = vld1q_s8(y0->qs + 16);
        const int8x16_t y1l = vld1q_s8(y1->qs);
        const int8x16_t y1h = vld1q_s8(y1->qs + 16);
        const int8x16_t y2l = vld1q_s8(y2->qs);
        const int8x16_t y2h = vld1q_s8(y2->qs + 16);
        const int8x16_t y3l = vld1q_s8(y3->qs);
        const int8x16_t y3h = vld1q_s8(y3->qs + 16);

        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0l, y0l), x0h, y0h);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x1l, y1l), x1h, y1h);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x2l, y2l), x2h, y2h);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x3l, y3l), x3h, y3h);

        sumv0 = vfmaq_n_f32(sumv0, vcvtq_f32_s32(p0), fp16_to_fp32(x0->d) * fp16_to_fp32(y0->d));
        sumv1 = vfmaq_n_f32(sumv1, vcvtq_f32_s32(p1), fp16_to_fp32(x1->d) * fp16_to_fp32(y1->d));
        sumv2 = vfmaq_n_f32(sumv2, vcvtq_f32_s32(p2), fp16_to_fp32(x2->d) * fp16_to_fp32(y2->d));
        sumv3 = vfmaq_n_f32(sumv3, vcvtq_f32_s32(p3), fp16_to_fp32(x3->d) * fp16_to_fp32(y3->d));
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

    const float32x4_t sum01 = vaddq_f32(sumv0, sumv1);
    const float32x4_t sum23 = vaddq_f32(sumv2, sumv3);
    return vaddvq_f32(vaddq_f32(sum01, sum23));
}
