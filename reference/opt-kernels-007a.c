// Independent optimized ARM64 NEON+SDOT C competitors for Experiment 007A.
// NEVER called by FORTHBrain; used exclusively as independent performance & correctness competitors.
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline float fp16_bits_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, sizeof(h));
    return (float)v;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

static inline uint16_t load_u16_unaligned(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store_u16_unaligned(uint8_t *p, uint16_t v) {
    memcpy(p, &v, sizeof(v));
}

// ---------------------------------------------------------------------------
// 1. Q8_0 x Q8_0: dot product + fused4 GEMV (independent C NEON+SDOT)
// ---------------------------------------------------------------------------

__attribute__((noinline))
float dot_q8_0_q8_0_c_neon(const void *vw, const void *vx, size_t n) {
    const uint8_t *w = (const uint8_t *)vw;
    const uint8_t *x = (const uint8_t *)vx;
    const size_t nb = n / 32;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 1 < nb; i += 2) {
        const uint8_t *w0 = w + i * 34;
        const uint8_t *x0 = x + i * 34;
        const uint8_t *w1 = w0 + 34;
        const uint8_t *x1 = x0 + 34;

        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(w0 + 2)),  vld1q_s8((const int8_t *)(x0 + 2)));
        d0           = vdotq_s32(d0,             vld1q_s8((const int8_t *)(w0 + 18)), vld1q_s8((const int8_t *)(x0 + 18)));
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(w1 + 2)),  vld1q_s8((const int8_t *)(x1 + 2)));
        d1           = vdotq_s32(d1,             vld1q_s8((const int8_t *)(w1 + 18)), vld1q_s8((const int8_t *)(x1 + 18)));

        float s0 = fp16_bits_to_f32(load_u16_unaligned(w0)) * fp16_bits_to_f32(load_u16_unaligned(x0));
        float s1 = fp16_bits_to_f32(load_u16_unaligned(w1)) * fp16_bits_to_f32(load_u16_unaligned(x1));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(d0), s0);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(d1), s1);
    }
    for (; i < nb; ++i) {
        const uint8_t *w0 = w + i * 34;
        const uint8_t *x0 = x + i * 34;
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(w0 + 2)),  vld1q_s8((const int8_t *)(x0 + 2)));
        d0           = vdotq_s32(d0,             vld1q_s8((const int8_t *)(w0 + 18)), vld1q_s8((const int8_t *)(x0 + 18)));
        float s0 = fp16_bits_to_f32(load_u16_unaligned(w0)) * fp16_bits_to_f32(load_u16_unaligned(x0));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(d0), s0);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

__attribute__((noinline))
void gemv_q8_0_q8_0_c_fused4(const void *vW, const void *vx, float *y, size_t M, size_t K) {
    if (M == 0) return;
    const size_t nb = K / 32;
    if (nb == 0) {
        memset(y, 0, M * sizeof(float));
        return;
    }
    const size_t rb = nb * 34;
    const uint8_t *W = (const uint8_t *)vW;
    const uint8_t *x = (const uint8_t *)vx;
    size_t r = 0;
    for (; r + 3 < M; r += 4) {
        const uint8_t *w0 = W + r * rb;
        const uint8_t *w1 = w0 + rb;
        const uint8_t *w2 = w1 + rb;
        const uint8_t *w3 = w2 + rb;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t *xb = x + i * 34;
            const float dx = fp16_bits_to_f32(load_u16_unaligned(xb));
            const int8x16_t xl = vld1q_s8((const int8_t *)(xb + 2));
            const int8x16_t xh = vld1q_s8((const int8_t *)(xb + 18));

            const uint8_t *p0 = w0 + i * 34;
            int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(p0 + 2)), xl), vld1q_s8((const int8_t *)(p0 + 18)), xh);
            a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(s0), fp16_bits_to_f32(load_u16_unaligned(p0)) * dx);

            const uint8_t *p1 = w1 + i * 34;
            int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(p1 + 2)), xl), vld1q_s8((const int8_t *)(p1 + 18)), xh);
            a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(s1), fp16_bits_to_f32(load_u16_unaligned(p1)) * dx);

            const uint8_t *p2 = w2 + i * 34;
            int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(p2 + 2)), xl), vld1q_s8((const int8_t *)(p2 + 18)), xh);
            a2 = vmlaq_n_f32(a2, vcvtq_f32_s32(s2), fp16_bits_to_f32(load_u16_unaligned(p2)) * dx);

            const uint8_t *p3 = w3 + i * 34;
            int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(p3 + 2)), xl), vld1q_s8((const int8_t *)(p3 + 18)), xh);
            a3 = vmlaq_n_f32(a3, vcvtq_f32_s32(s3), fp16_bits_to_f32(load_u16_unaligned(p3)) * dx);
        }
        y[r + 0] = vaddvq_f32(a0);
        y[r + 1] = vaddvq_f32(a1);
        y[r + 2] = vaddvq_f32(a2);
        y[r + 3] = vaddvq_f32(a3);
    }
    for (; r < M; ++r) {
        y[r] = dot_q8_0_q8_0_c_neon(W + r * rb, x, K);
    }
}

// ---------------------------------------------------------------------------
// 2. Q4_1 x Q8_1: dot product + fused4 GEMV (independent C NEON+SDOT)
// ---------------------------------------------------------------------------

__attribute__((noinline))
float dot_q4_1_q8_1_c_neon(const void *vw, const void *vx, size_t n) {
    const uint8_t *w = (const uint8_t *)vw;
    const uint8_t *x = (const uint8_t *)vx;
    const size_t nb = n / 32;
    const uint8x16_t mask = vdupq_n_u8(0x0f);
    float32x4_t acc = vdupq_n_f32(0.0f);
    float sm = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *wb = w + i * 20;
        const uint8_t *xb = x + i * 36;
        uint8x16_t q = vld1q_u8(wb + 4);
        int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(q, mask));
        int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
        int8x16_t xl = vld1q_s8((const int8_t *)(xb + 4));
        int8x16_t xh = vld1q_s8((const int8_t *)(xb + 20));
        int32x4_t idot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, xl), wh, xh);
        float d = fp16_bits_to_f32(load_u16_unaligned(wb + 0)) * fp16_bits_to_f32(load_u16_unaligned(xb + 0));
        float ms = fp16_bits_to_f32(load_u16_unaligned(wb + 2)) * fp16_bits_to_f32(load_u16_unaligned(xb + 2));
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(idot), d);
        sm += ms;
    }
    return vaddvq_f32(acc) + sm;
}

__attribute__((noinline))
void gemv_q4_1_q8_1_c_fused4(const void *vW, const void *vx, float *y, size_t M, size_t K) {
    if (M == 0) return;
    const size_t nb = K / 32;
    if (nb == 0) {
        memset(y, 0, M * sizeof(float));
        return;
    }
    const size_t rb = nb * 20;
    const uint8_t *W = (const uint8_t *)vW;
    const uint8_t *x = (const uint8_t *)vx;
    const uint8x16_t mask = vdupq_n_u8(0x0f);
    size_t r = 0;
    for (; r + 3 < M; r += 4) {
        const uint8_t *w0 = W + r * rb;
        const uint8_t *w1 = w0 + rb;
        const uint8_t *w2 = w1 + rb;
        const uint8_t *w3 = w2 + rb;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t *xb = x + i * 36;
            const float dx = fp16_bits_to_f32(load_u16_unaligned(xb + 0));
            const float sx = fp16_bits_to_f32(load_u16_unaligned(xb + 2));
            const int8x16_t xl = vld1q_s8((const int8_t *)(xb + 4));
            const int8x16_t xh = vld1q_s8((const int8_t *)(xb + 20));

            #define DO_Q41_ROW(wp, acc, sm) do { \
                const uint8_t *p = (wp) + i * 20; \
                uint8x16_t q = vld1q_u8(p + 4); \
                int32x4_t id = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q, mask)), xl), \
                                         vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), xh); \
                acc = vmlaq_n_f32(acc, vcvtq_f32_s32(id), fp16_bits_to_f32(load_u16_unaligned(p)) * dx); \
                sm += fp16_bits_to_f32(load_u16_unaligned(p + 2)) * sx; \
            } while (0)
            DO_Q41_ROW(w0, a0, m0);
            DO_Q41_ROW(w1, a1, m1);
            DO_Q41_ROW(w2, a2, m2);
            DO_Q41_ROW(w3, a3, m3);
            #undef DO_Q41_ROW
        }
        y[r + 0] = vaddvq_f32(a0) + m0;
        y[r + 1] = vaddvq_f32(a1) + m1;
        y[r + 2] = vaddvq_f32(a2) + m2;
        y[r + 3] = vaddvq_f32(a3) + m3;
    }
    for (; r < M; ++r) {
        y[r] = dot_q4_1_q8_1_c_neon(W + r * rb, x, K);
    }
}

// ---------------------------------------------------------------------------
// 3. Independent C NEON quantizers (FP32 -> Q8_0 and FP32 -> Q8_1)
// ---------------------------------------------------------------------------

__attribute__((noinline))
void quantize_q8_0_c_neon(const float *src, void *dst, size_t n) {
    const size_t nb = n / 32;
    uint8_t *out = (uint8_t *)dst;
    const int32x4_t c_hi = vdupq_n_s32(127);
    const int32x4_t c_lo = vdupq_n_s32(-127);
    for (size_t i = 0; i < nb; ++i) {
        const float *p = src + i * 32;
        float32x4_t v0 = vld1q_f32(p +  0), v1 = vld1q_f32(p +  4);
        float32x4_t v2 = vld1q_f32(p +  8), v3 = vld1q_f32(p + 12);
        float32x4_t v4 = vld1q_f32(p + 16), v5 = vld1q_f32(p + 20);
        float32x4_t v6 = vld1q_f32(p + 24), v7 = vld1q_f32(p + 28);

        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
        const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

        uint8_t *ob = out + i * 34;
        store_u16_unaligned(ob, f32_to_fp16_bits(d));
        int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id)), c_lo), c_hi);
        int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id)), c_lo), c_hi);
        int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id)), c_lo), c_hi);
        int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id)), c_lo), c_hi);
        int32x4_t q4 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id)), c_lo), c_hi);
        int32x4_t q5 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id)), c_lo), c_hi);
        int32x4_t q6 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id)), c_lo), c_hi);
        int32x4_t q7 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id)), c_lo), c_hi);

        int8x16_t b0 = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(q0), vmovn_s32(q1))),
                                   vmovn_s16(vcombine_s16(vmovn_s32(q2), vmovn_s32(q3))));
        int8x16_t b1 = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(q4), vmovn_s32(q5))),
                                   vmovn_s16(vcombine_s16(vmovn_s32(q6), vmovn_s32(q7))));
        vst1q_s8((int8_t *)(ob + 2),  b0);
        vst1q_s8((int8_t *)(ob + 18), b1);
    }
}

__attribute__((noinline))
void quantize_q8_1_c_neon(const float *src, void *dst, size_t n) {
    const size_t nb = n / 32;
    uint8_t *out = (uint8_t *)dst;
    const int32x4_t c_hi = vdupq_n_s32(127);
    const int32x4_t c_lo = vdupq_n_s32(-127);
    for (size_t i = 0; i < nb; ++i) {
        const float *p = src + i * 32;
        float32x4_t v0 = vld1q_f32(p +  0), v1 = vld1q_f32(p +  4);
        float32x4_t v2 = vld1q_f32(p +  8), v3 = vld1q_f32(p + 12);
        float32x4_t v4 = vld1q_f32(p + 16), v5 = vld1q_f32(p + 20);
        float32x4_t v6 = vld1q_f32(p + 24), v7 = vld1q_f32(p + 28);

        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
        const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

        uint8_t *ob = out + i * 36;
        store_u16_unaligned(ob + 0, f32_to_fp16_bits(d));
        int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id)), c_lo), c_hi);
        int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id)), c_lo), c_hi);
        int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id)), c_lo), c_hi);
        int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id)), c_lo), c_hi);
        int32x4_t q4 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id)), c_lo), c_hi);
        int32x4_t q5 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id)), c_lo), c_hi);
        int32x4_t q6 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id)), c_lo), c_hi);
        int32x4_t q7 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id)), c_lo), c_hi);

        int32x4_t acc = vaddq_s32(vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)),
                                  vaddq_s32(vaddq_s32(q4, q5), vaddq_s32(q6, q7)));
        store_u16_unaligned(ob + 2, f32_to_fp16_bits(d * (float)vaddvq_s32(acc)));

        int8x16_t b0 = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(q0), vmovn_s32(q1))),
                                   vmovn_s16(vcombine_s16(vmovn_s32(q2), vmovn_s32(q3))));
        int8x16_t b1 = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(q4), vmovn_s32(q5))),
                                   vmovn_s16(vcombine_s16(vmovn_s32(q6), vmovn_s32(q7))));
        vst1q_s8((int8_t *)(ob + 4),  b0);
        vst1q_s8((int8_t *)(ob + 20), b1);
    }
}
