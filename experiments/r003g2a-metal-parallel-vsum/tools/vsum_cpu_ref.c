/* R003.G.2A independent host CPU reference for attention V accumulation.
 *
 * Implements the declared incumbent contract directly in C (not derived from
 * the Metal shader): sequential i=0..nvalid-1 binary32 fma chain per
 * (b,h,d), hkv = h/(nh/nkv), nvalid = slot0+b+1, starting from +0.0f.
 * Built with -ffp-contract=off so fmaf is the only fused operation.
 */
#include <stdint.h>
#include <string.h>
#include <math.h>

static inline float b2f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t f2b(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

void vsum_cpu_ref(uint32_t *out,
                  const uint32_t *probs,
                  const uint32_t *kv_v,
                  uint32_t B, uint32_t nh, uint32_t nkv, uint32_t hd,
                  uint32_t qdim, uint32_t kvdim, uint32_t prob_stride,
                  uint32_t slot0) {
    for (uint32_t b = 0; b < B; b++) {
        uint32_t nvalid = slot0 + b + 1u;
        for (uint32_t h = 0; h < nh; h++) {
            uint32_t hkv = h / (nh / nkv);
            const uint32_t *pr = probs + (size_t)(b * nh + h) * prob_stride;
            for (uint32_t d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (uint32_t i = 0; i < nvalid; i++) {
                    uint32_t vv = kv_v[(size_t)i * kvdim + (size_t)hkv * hd + d];
                    acc = fmaf(b2f(pr[i]), b2f(vv), acc);
                }
                out[(size_t)b * qdim + (size_t)h * hd + d] = f2b(acc);
            }
        }
    }
}
