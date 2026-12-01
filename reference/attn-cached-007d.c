// Independent optimized ARM64 NEON C competitors for Experiment 007D cached attention.
// NEVER called by FORTHBrain; used exclusively as independent performance & correctness competitors.
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static void softmax_c_f32(float *x, size_t n) {
    if (n == 0) return;
    double m = (double)x[0];
    for (size_t i = 1; i < n; ++i) {
        if ((double)x[i] > m) m = (double)x[i];
    }
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = exp((double)x[i] - m);
        x[i] = (float)e;
        total += e;
    }
    double inv = 1.0 / total;
    for (size_t i = 0; i < n; ++i) {
        x[i] = (float)((double)x[i] * inv);
    }
}

__attribute__((noinline))
void attn_scores_1h_c_neon(const float *q, const float *k_base, float *scores,
                           size_t n_valid, size_t kv_stride, size_t hd, float scale) {
    const uint8_t *kp = (const uint8_t *)k_base;
    for (size_t s = 0; s < n_valid; ++s) {
        const float *k = (const float *)(kp + s * kv_stride);
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        size_t j = 0;
        for (; j + 15 < hd; j += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(q + j +  0), vld1q_f32(k + j +  0));
            a1 = vfmaq_f32(a1, vld1q_f32(q + j +  4), vld1q_f32(k + j +  4));
            a2 = vfmaq_f32(a2, vld1q_f32(q + j +  8), vld1q_f32(k + j +  8));
            a3 = vfmaq_f32(a3, vld1q_f32(q + j + 12), vld1q_f32(k + j + 12));
        }
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; j < hd; ++j) sum += q[j] * k[j];
        scores[s] = sum * scale;
    }
}

__attribute__((noinline))
void attn_vsum_1h_c_neon(const float *probs, const float *v_base, float *out,
                         size_t n_valid, size_t kv_stride, size_t hd) {
    memset(out, 0, hd * sizeof(float));
    const uint8_t *vp = (const uint8_t *)v_base;
    for (size_t s = 0; s < n_valid; ++s) {
        const float *v = (const float *)(vp + s * kv_stride);
        const float p = probs[s];
        const float32x4_t pv = vdupq_n_f32(p);
        size_t j = 0;
        for (; j + 15 < hd; j += 16) {
            vst1q_f32(out + j +  0, vfmaq_f32(vld1q_f32(out + j +  0), vld1q_f32(v + j +  0), pv));
            vst1q_f32(out + j +  4, vfmaq_f32(vld1q_f32(out + j +  4), vld1q_f32(v + j +  4), pv));
            vst1q_f32(out + j +  8, vfmaq_f32(vld1q_f32(out + j +  8), vld1q_f32(v + j +  8), pv));
            vst1q_f32(out + j + 12, vfmaq_f32(vld1q_f32(out + j + 12), vld1q_f32(v + j + 12), pv));
        }
        for (; j < hd; ++j) out[j] += v[j] * p;
    }
}

__attribute__((noinline))
void attn_cached_full_c_neon(const float *Q, const float *K_layer, const float *V_layer,
                             float *out, size_t pos, size_t nh, size_t nkv, size_t hd,
                             float *sbuf) {
    const size_t grp = nh / nkv;
    const size_t kv_stride = nkv * hd * sizeof(float);
    const size_t nvalid = pos + 1;
    const float scale = 1.0f / sqrtf((float)hd);
    for (size_t h = 0; h < nh; ++h) {
        const size_t hkv = h / grp;
        const float *qptr = Q + h * hd;
        const float *kbase = K_layer + hkv * hd;
        const float *vbase = V_layer + hkv * hd;
        attn_scores_1h_c_neon(qptr, kbase, sbuf, nvalid, kv_stride, hd, scale);
        softmax_c_f32(sbuf, nvalid);
        attn_vsum_1h_c_neon(sbuf, vbase, out + h * hd, nvalid, kv_stride, hd);
    }
}
