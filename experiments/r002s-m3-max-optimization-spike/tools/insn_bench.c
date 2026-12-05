// R002.S — bounded hardware instruction throughput microbenchmarks (M3 Max).
// Memory-loaded varying inputs prevent constant folding / strength reduction.
// Measures: SDOT throughput (dependency-chain vs independent accumulators),
// SMMLA throughput, FP32/FP64 FMA throughput, FP16/BF16 conversion+accumulate.
// Warmup + median-of-N. Independent measurements; never linked into FORTHBrain.
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static double median(double *v, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (v[j] < v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; }
    return v[n / 2];
}

#define ITERS 2000000
static volatile uint32_t g_sink;

// 64-byte-aligned input buffers filled with nontrivial patterns.
static int8_t in8[64 * 4] __attribute__((aligned(64)));
static float in32[64] __attribute__((aligned(64)));

// SDOT: chains independent accumulators. Each iteration performs 8 sdot on
// registers loaded fresh from memory (varying, non-foldable).
static double bench_sdot(int chains) {
    int8x16_t a0 = vld1q_s8(in8 + 0),  b0 = vld1q_s8(in8 + 16);
    int8x16_t a1 = vld1q_s8(in8 + 32), b1 = vld1q_s8(in8 + 48);
    int8x16_t a2 = vld1q_s8(in8 + 64), b2 = vld1q_s8(in8 + 80);
    int8x16_t a3 = vld1q_s8(in8 + 96), b3 = vld1q_s8(in8 + 112);
    int32x4_t c0 = vdupq_n_s32(1), c1 = vdupq_n_s32(2), c2 = vdupq_n_s32(3), c3 = vdupq_n_s32(4);
    double *s = calloc(7, sizeof(double));
    for (int rep = 0; rep < 7; ++rep) {
        uint64_t t0 = now_ns();
        for (int it = 0; it < ITERS; ++it) {
            if (chains == 1) {
                c0 = vdotq_s32(c0, a0, b0); c0 = vdotq_s32(c0, a0, b0);
                c0 = vdotq_s32(c0, a0, b0); c0 = vdotq_s32(c0, a0, b0);
                c1 = vdotq_s32(c1, a1, b1); c1 = vdotq_s32(c1, a1, b1);
                c1 = vdotq_s32(c1, a1, b1); c1 = vdotq_s32(c1, a1, b1);
            } else {
                c0 = vdotq_s32(c0, a0, b0); c1 = vdotq_s32(c1, a1, b1);
                c2 = vdotq_s32(c2, a2, b2); c3 = vdotq_s32(c3, a3, b3);
                c0 = vdotq_s32(c0, a0, b0); c1 = vdotq_s32(c1, a1, b1);
                c2 = vdotq_s32(c2, a2, b2); c3 = vdotq_s32(c3, a3, b3);
            }
        }
        s[rep] = (double)(now_ns() - t0) / (ITERS * 8.0);
    }
    g_sink ^= (uint32_t)vgetq_lane_s32(c0,0) ^ (uint32_t)vgetq_lane_s32(c1,0);
    g_sink ^= (uint32_t)vgetq_lane_s32(c2,0) ^ (uint32_t)vgetq_lane_s32(c3,0);
    double med = median(s, 7);
    free(s);
    return med;
}

static double bench_smmla(int chains) {
    int8x16_t a0 = vld1q_s8(in8 + 0),  b0 = vld1q_s8(in8 + 16);
    int8x16_t a1 = vld1q_s8(in8 + 32), b1 = vld1q_s8(in8 + 48);
    int8x16_t a2 = vld1q_s8(in8 + 64), b2 = vld1q_s8(in8 + 80);
    int8x16_t a3 = vld1q_s8(in8 + 96), b3 = vld1q_s8(in8 + 112);
    int32x4_t c0 = vdupq_n_s32(1), c1 = vdupq_n_s32(2), c2 = vdupq_n_s32(3), c3 = vdupq_n_s32(4);
    double *s = calloc(7, sizeof(double));
    for (int rep = 0; rep < 7; ++rep) {
        uint64_t t0 = now_ns();
        for (int it = 0; it < ITERS; ++it) {
            if (chains == 1) {
                c0 = vmmlaq_s32(c0, a0, b0); c0 = vmmlaq_s32(c0, a0, b0);
                c0 = vmmlaq_s32(c0, a0, b0); c0 = vmmlaq_s32(c0, a0, b0);
                c1 = vmmlaq_s32(c1, a1, b1); c1 = vmmlaq_s32(c1, a1, b1);
                c1 = vmmlaq_s32(c1, a1, b1); c1 = vmmlaq_s32(c1, a1, b1);
            } else {
                c0 = vmmlaq_s32(c0, a0, b0); c1 = vmmlaq_s32(c1, a1, b1);
                c2 = vmmlaq_s32(c2, a2, b2); c3 = vmmlaq_s32(c3, a3, b3);
                c0 = vmmlaq_s32(c0, a0, b0); c1 = vmmlaq_s32(c1, a1, b1);
                c2 = vmmlaq_s32(c2, a2, b2); c3 = vmmlaq_s32(c3, a3, b3);
            }
        }
        s[rep] = (double)(now_ns() - t0) / (ITERS * 8.0);
    }
    g_sink ^= (uint32_t)vgetq_lane_s32(c0,0) ^ (uint32_t)vgetq_lane_s32(c1,0);
    g_sink ^= (uint32_t)vgetq_lane_s32(c2,0) ^ (uint32_t)vgetq_lane_s32(c3,0);
    double med = median(s, 7);
    free(s);
    return med;
}

static double bench_f64(int chains) {
    float64x2_t w = vld1q_f64((const double *)(in32 + 0));
    float64x2_t x = vld1q_f64((const double *)(in32 + 2));
    float64x2_t w2 = vld1q_f64((const double *)(in32 + 4));
    float64x2_t x2 = vld1q_f64((const double *)(in32 + 6));
    float64x2_t c0 = vdupq_n_f64(1.0), c1 = vdupq_n_f64(2.0), c2 = vdupq_n_f64(3.0), c3 = vdupq_n_f64(4.0);
    double *s = calloc(7, sizeof(double));
    for (int rep = 0; rep < 7; ++rep) {
        uint64_t t0 = now_ns();
        for (int it = 0; it < ITERS; ++it) {
            if (chains == 1) {
                c0 = vfmaq_f64(c0, w, x); c0 = vfmaq_f64(c0, w, x);
                c0 = vfmaq_f64(c0, w, x); c0 = vfmaq_f64(c0, w, x);
                c1 = vfmaq_f64(c1, w2, x2); c1 = vfmaq_f64(c1, w2, x2);
                c1 = vfmaq_f64(c1, w2, x2); c1 = vfmaq_f64(c1, w2, x2);
            } else {
                c0 = vfmaq_f64(c0, w, x); c1 = vfmaq_f64(c1, w2, x2);
                c2 = vfmaq_f64(c2, w, x); c3 = vfmaq_f64(c3, w2, x2);
                c0 = vfmaq_f64(c0, w, x); c1 = vfmaq_f64(c1, w2, x2);
                c2 = vfmaq_f64(c2, w, x); c3 = vfmaq_f64(c3, w2, x2);
            }
        }
        s[rep] = (double)(now_ns() - t0) / (ITERS * 8.0);
    }
    g_sink ^= (uint64_t)vgetq_lane_f64(c0,0) ^ (uint64_t)vgetq_lane_f64(c1,0);
    g_sink ^= (uint64_t)vgetq_lane_f64(c2,0) ^ (uint64_t)vgetq_lane_f64(c3,0);
    double med = median(s, 7);
    free(s);
    return med;
}

static double bench_f32(void) {
    float32x4_t w = vld1q_f32(in32 + 0), x = vld1q_f32(in32 + 4);
    float32x4_t w2 = vld1q_f32(in32 + 8), x2 = vld1q_f32(in32 + 12);
    float32x4_t c0 = vdupq_n_f32(1.0f), c1 = vdupq_n_f32(2.0f), c2 = vdupq_n_f32(3.0f), c3 = vdupq_n_f32(4.0f);
    double *s = calloc(7, sizeof(double));
    for (int rep = 0; rep < 7; ++rep) {
        uint64_t t0 = now_ns();
        for (int it = 0; it < ITERS; ++it) {
            c0 = vfmaq_f32(c0, w, x); c1 = vfmaq_f32(c1, w2, x2);
            c2 = vfmaq_f32(c2, w, x); c3 = vfmaq_f32(c3, w2, x2);
            c0 = vfmaq_f32(c0, w, x); c1 = vfmaq_f32(c1, w2, x2);
            c2 = vfmaq_f32(c2, w, x); c3 = vfmaq_f32(c3, w2, x2);
        }
        s[rep] = (double)(now_ns() - t0) / (ITERS * 8.0);
    }
    g_sink ^= (uint32_t)vgetq_lane_f32(c0,0) ^ (uint32_t)vgetq_lane_f32(c1,0);
    double med = median(s, 7);
    free(s);
    return med;
}

static double bench_bf16(void) {
    bfloat16x8_t w = vdupq_n_bf16(1.5f), x = vdupq_n_bf16(0.5f);
    float32x4_t c0 = vdupq_n_f32(1.0f), c1 = vdupq_n_f32(2.0f), c2 = vdupq_n_f32(3.0f), c3 = vdupq_n_f32(4.0f);
    double *s = calloc(7, sizeof(double));
    for (int rep = 0; rep < 7; ++rep) {
        uint64_t t0 = now_ns();
        for (int it = 0; it < ITERS; ++it) {
            c0 = vbfmlalbq_f32(c0, w, x); c1 = vbfmlalbq_f32(c1, w, x);
            c2 = vbfmlalbq_f32(c2, w, x); c3 = vbfmlalbq_f32(c3, w, x);
            c0 = vbfmlalbq_f32(c0, w, x); c1 = vbfmlalbq_f32(c1, w, x);
            c2 = vbfmlalbq_f32(c2, w, x); c3 = vbfmlalbq_f32(c3, w, x);
        }
        s[rep] = (double)(now_ns() - t0) / (ITERS * 8.0);
    }
    g_sink ^= (uint32_t)vgetq_lane_f32(c0,0) ^ (uint32_t)vgetq_lane_f32(c1,0);
    double med = median(s, 7);
    free(s);
    return med;
}

static double bench_f16(void) {
    float16x8_t w = vdupq_n_f16(1.5f), x = vdupq_n_f16(0.5f);
    float32x4_t c0 = vdupq_n_f32(1.0f), c1 = vdupq_n_f32(2.0f), c2 = vdupq_n_f32(3.0f), c3 = vdupq_n_f32(4.0f);
    double *s = calloc(7, sizeof(double));
    for (int rep = 0; rep < 7; ++rep) {
        uint64_t t0 = now_ns();
        for (int it = 0; it < ITERS; ++it) {
            c0 = vfmlalq_low_f16(c0, w, x); c1 = vfmlalq_low_f16(c1, w, x);
            c2 = vfmlalq_low_f16(c2, w, x); c3 = vfmlalq_low_f16(c3, w, x);
            c0 = vfmlalq_low_f16(c0, w, x); c1 = vfmlalq_low_f16(c1, w, x);
            c2 = vfmlalq_low_f16(c2, w, x); c3 = vfmlalq_low_f16(c3, w, x);
        }
        s[rep] = (double)(now_ns() - t0) / (ITERS * 8.0);
    }
    g_sink ^= (uint32_t)vgetq_lane_f32(c0,0) ^ (uint32_t)vgetq_lane_f32(c1,0);
    double med = median(s, 7);
    free(s);
    return med;
}

int main(void) {
    for (int i = 0; i < 256; ++i) in8[i] = (int8_t)((i * 2654435761u) >> 24);
    for (int i = 0; i < 64; ++i) in32[i] = (float)((i % 7) - 3) * 0.5f + 1.0f;

    printf("sdot_chain1_ns_per_sdot %.3f\n", bench_sdot(1));
    printf("sdot_chain4_ns_per_sdot %.3f\n", bench_sdot(4));
    printf("smmla_chain1_ns_per_smmla %.3f\n", bench_smmla(1));
    printf("smmla_chain4_ns_per_smmla %.3f\n", bench_smmla(4));
    printf("f64_chain1_ns_per_fma2 %.3f\n", bench_f64(1));
    printf("f64_chain4_ns_per_fma2 %.3f\n", bench_f64(4));
    printf("f32_ns_per_fma4 %.3f\n", bench_f32());
    printf("bf16_ns_per_fma2 %.3f\n", bench_bf16());
    printf("f16_ns_per_fma4 %.3f\n", bench_f16());
    printf("sink %u\n", g_sink);
    return 0;
}
