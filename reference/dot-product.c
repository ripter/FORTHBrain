#include <arm_neon.h>
#include <stddef.h>

// Independent competitors; never called to implement a Forth kernel.
// Build scalar with -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off.
__attribute__((noinline))
float dot_scalar(const float *x, const float *y, size_t n) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += x[i] * y[i];
    return s;
}

__attribute__((noinline))
double dot_scalar_f64(const float *x, const float *y, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)x[i] * (double)y[i];
    return s;
}

// Explicit 4x NEON accumulators, FP32 FMA, scalar FP32 tail.
__attribute__((noinline))
float dot_neon(const float *x, const float *y, size_t n) {
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a = vfmaq_f32(a, vld1q_f32(x+i),    vld1q_f32(y+i));
        b = vfmaq_f32(b, vld1q_f32(x+i+4),  vld1q_f32(y+i+4));
        c = vfmaq_f32(c, vld1q_f32(x+i+8),  vld1q_f32(y+i+8));
        d = vfmaq_f32(d, vld1q_f32(x+i+12), vld1q_f32(y+i+12));
    }
    a = vaddq_f32(vaddq_f32(a,b), vaddq_f32(c,d));
    float s = vaddvq_f32(a);
    for (; i < n; ++i) s += x[i]*y[i];
    return s;
}
