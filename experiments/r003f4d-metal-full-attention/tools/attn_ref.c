#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* Independent C reference for R003.F.4D strict attention kernels.
 * Executed on the native CPU with the same IEEE helper operations as the
 * incumbent contracts (no FTZ, RNE, libm exp). */
static void read_all(const char *p, void **buf, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    *buf = malloc((size_t)sz);
    if (fread(*buf, 1, (size_t)sz, f) != (size_t)sz) { perror("read"); exit(1); }
    fclose(f); *n = (size_t)sz;
}
static void write_all(const char *p, const void *b, size_t n) {
    FILE *f = fopen(p, "wb");
    if (!f) { perror(p); exit(1); }
    if (fwrite(b, 1, n, f) != n) { perror("write"); exit(1); }
    fclose(f);
}
static inline float b2f(uint32_t b) { float f; memcpy(&f,&b,4); return f; }
static inline uint32_t f2b(float f) { uint32_t b; memcpy(&b,&f,4); return b; }
static inline double b2d(uint64_t b) { double d; memcpy(&d,&b,8); return d; }
static inline uint64_t d2b(double d) { uint64_t b; memcpy(&b,&d,8); return b; }
static inline float rf32(double d) { return (float)d; }

static float gforth_fmax_f32_bits(uint32_t a, uint32_t b) {
    float fa = b2f(a), fb = b2f(b);
    /* Gforth fmax: (r1 < r2) ? r2 : r1 */
    return (fa < fb) ? fb : fa;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: attn_ref op in out\n"); return 2; }
    const char *op = argv[1];
    void *in; size_t insz; read_all(argv[2], &in, &insz);
    uint32_t *h = (uint32_t *)in;
    const uint8_t *body = (const uint8_t *)in + 64;
    size_t body_n = insz - 64;

    if (!strcmp(op, "scores") || !strcmp(op, "softmax") || !strcmp(op, "rmshead")
        || !strcmp(op, "rope") || !strcmp(op, "vsum")) {
        if (!strcmp(op, "scores")) {
            uint32_t B = h[0], maxv = h[1], nh = h[2], nkv = h[3], hd = h[4];
            uint32_t qdim = h[5], kvdim = h[6], scale_bits = h[7], slot0 = h[8], stride = h[9];
            const uint32_t *Q = (const uint32_t *)body;
            const uint32_t *KVK = (const uint32_t *)(body + (size_t)B * qdim * 4);
            size_t nout = (size_t)B * nh * stride;
            uint32_t *out = (uint32_t *)calloc(nout, 4);
            float scale = b2f(scale_bits);
            for (uint32_t b = 0; b < B; b++) {
                for (uint32_t hh = 0; hh < nh; hh++) {
                    uint32_t nvalid = slot0 + b + 1;
                    uint32_t hkv = hh / (nh / nkv);
                    const uint32_t *qv = Q + (size_t)b * qdim + (size_t)hh * hd;
                    size_t row = (size_t)(b * nh + hh) * stride;
                    for (uint32_t i = 0; i < nvalid && i < maxv; i++) {
                        const uint32_t *kv = KVK + (size_t)i * kvdim + (size_t)hkv * hd;
                        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                        uint32_t j = 0;
                        for (; j + 4 <= hd; j += 4) {
                            l0 = fmaf(b2f(qv[j+0]), b2f(kv[j+0]), l0);
                            l1 = fmaf(b2f(qv[j+1]), b2f(kv[j+1]), l1);
                            l2 = fmaf(b2f(qv[j+2]), b2f(kv[j+2]), l2);
                            l3 = fmaf(b2f(qv[j+3]), b2f(kv[j+3]), l3);
                        }
                        float s01 = l0 + l1, s23 = l2 + l3, s = s01 + s23;
                        for (; j < hd; ++j) s = fmaf(b2f(qv[j]), b2f(kv[j]), s);
                        out[row + i] = f2b(s * scale);
                    }
                }
            }
            write_all(argv[3], out, nout * 4);
            free(out); free(in); return 0;
        }
        if (!strcmp(op, "softmax")) {
            uint32_t B = h[0], nh = h[1], slot0 = h[2], stride = h[3];
            uint32_t rows = B * nh;
            const uint32_t *scores = (const uint32_t *)body;
            uint32_t *maxb = (uint32_t *)calloc(rows, 4);
            uint64_t *expb = (uint64_t *)calloc((size_t)rows * stride, 8);
            uint32_t *probs = (uint32_t *)calloc((size_t)rows * stride, 4);
            for (uint32_t row = 0; row < rows; row++) {
                uint32_t b = row / nh;
                uint32_t nvalid = slot0 + b + 1;
                const uint32_t *src = scores + (size_t)row * stride;
                float m = b2f(src[0]);
                for (uint32_t i = 1; i < nvalid; i++) m = gforth_fmax_f32_bits(f2b(m), src[i]);
                maxb[row] = f2b(m);
                double total = 0.0;
                for (uint32_t i = 0; i < nvalid; i++) {
                    double d = (double)b2f(src[i]) - (double)m;
                    double e = exp(d);
                    expb[(size_t)row * stride + i] = d2b(e);
                    float yf = (float)e;
                    probs[(size_t)row * stride + i] = f2b(yf); /* stash yf32 temporarily */
                    total += e;
                }
                double inv = 1.0 / total;
                for (uint32_t i = 0; i < nvalid; i++) {
                    float yf = b2f(probs[(size_t)row * stride + i]);
                    double p = (double)yf * inv;
                    probs[(size_t)row * stride + i] = f2b((float)p);
                }
            }
            size_t outn = (size_t)rows * 4 + (size_t)rows * stride * 8 + (size_t)rows * stride * 4;
            uint8_t *out = (uint8_t *)malloc(outn);
            size_t o = 0;
            memcpy(out + o, maxb, (size_t)rows * 4); o += (size_t)rows * 4;
            memcpy(out + o, expb, (size_t)rows * stride * 8); o += (size_t)rows * stride * 8;
            memcpy(out + o, probs, (size_t)rows * stride * 4); o += (size_t)rows * stride * 4;
            write_all(argv[3], out, outn);
            free(out); free(maxb); free(expb); free(probs); free(in); return 0;
        }
        if (!strcmp(op, "rmshead")) {
            uint32_t rows = h[0], cols = h[1], xstride = h[2], ystride = h[3];
            uint64_t epsbits = ((uint64_t)h[5] << 32) | h[4];
            double eps = b2d(epsbits);
            const uint32_t *x = (const uint32_t *)body;
            const uint32_t *w = (const uint32_t *)(body + (size_t)rows * xstride * 4);
            uint32_t *y = (uint32_t *)calloc((size_t)rows * ystride, 4);
            for (uint32_t r = 0; r < rows; r++) {
                const uint32_t *rx = x + (size_t)r * xstride;
                double sum = 0.0;
                for (uint32_t i = 0; i < cols; i++) {
                    double v = (double)b2f(rx[i]);
                    sum += v * v;
                }
                double inv = 1.0 / sqrt(sum / (double)cols + eps);
                for (uint32_t i = 0; i < cols; i++) {
                    double t = (double)b2f(rx[i]) * inv;
                    double rres = t * (double)b2f(w[i]);
                    y[(size_t)r * ystride + i] = f2b((float)rres);
                }
            }
            write_all(argv[3], y, (size_t)rows * ystride * 4);
            free(y); free(in); return 0;
        }
        if (!strcmp(op, "rope")) {
            uint32_t B = h[0], heads = h[1], hd = h[2], nrot = h[3];
            uint32_t head_stride = h[4], npairs = h[5], pos0 = h[6], cap = h[8];
            const uint32_t *vec = (const uint32_t *)body;
            const uint64_t *tbl = (const uint64_t *)(body + (size_t)B * heads * head_stride * 4);
            size_t nvec = (size_t)B * heads * head_stride;
            uint32_t *out = (uint32_t *)malloc(nvec * 4);
            memcpy(out, vec, nvec * 4);
            for (uint32_t b = 0; b < B; b++) {
                uint32_t pos = pos0 + b;
                for (uint32_t hh = 0; hh < heads; hh++) {
                    uint32_t base = (b * heads + hh) * head_stride;
                    for (uint32_t kk = 0; kk < npairs; kk++) {
                        uint64_t sidx = ((uint64_t)pos * npairs + kk) * 2;
                        double sv = b2d(tbl[sidx]), cv = b2d(tbl[sidx + 1]);
                        double x0 = (double)b2f(vec[base + kk]);
                        double x1 = (double)b2f(vec[base + kk + nrot / 2]);
                        double r0 = (x0 * cv) - (x1 * sv);
                        double r1 = (x0 * sv) + (x1 * cv);
                        out[base + kk] = f2b((float)r0);
                        out[base + kk + nrot / 2] = f2b((float)r1);
                    }
                }
            }
            (void)cap;
            write_all(argv[3], out, nvec * 4);
            free(out); free(in); return 0;
        }
        if (!strcmp(op, "vsum")) {
            uint32_t B = h[0], nh = h[1], nkv = h[2], hd = h[3], qdim = h[4];
            uint32_t kvdim = h[5], stride = h[6], slot0 = h[7], groups = h[8];
            const uint32_t *probs = (const uint32_t *)body;
            const uint32_t *kvv = (const uint32_t *)(body + (size_t)B * nh * stride * 4);
            uint32_t *out = (uint32_t *)calloc((size_t)B * qdim, 4);
            for (uint32_t b = 0; b < B; b++) {
                for (uint32_t hh = 0; hh < nh; hh++) {
                    uint32_t nvalid = slot0 + b + 1;
                    uint32_t hkv = hh / (nh / nkv);
                    const uint32_t *pr = probs + (size_t)(b * nh + hh) * stride;
                    for (uint32_t g = 0; g < groups; g++) {
                        uint32_t d0 = g * 64;
                        if (d0 >= hd) continue;
                        uint32_t cnt = (hd - d0 < 64) ? (hd - d0) : 64;
                        float acc[64];
                        for (uint32_t j = 0; j < cnt; j++) acc[j] = 0.0f;
                        for (uint32_t i = 0; i < nvalid; i++) {
                            float p = b2f(pr[i]);
                            const uint32_t *vv = kvv + (size_t)i * kvdim + (size_t)hkv * hd + d0;
                            for (uint32_t j = 0; j < cnt; j++)
                                acc[j] = fmaf(p, b2f(vv[j]), acc[j]);
                        }
                        uint32_t *dst = out + (size_t)b * qdim + (size_t)hh * hd + d0;
                        for (uint32_t j = 0; j < cnt; j++) dst[j] = f2b(acc[j]);
                    }
                }
            }
            write_all(argv[3], out, (size_t)B * qdim * 4);
            free(out); free(in); return 0;
        }
    }
    if (!strcmp(op, "f32fma") || !strcmp(op, "f32add") || !strcmp(op, "f32mul")) {
        uint32_t n = *(uint32_t *)in;
        const uint32_t *a = (const uint32_t *)((const uint8_t *)in + 8);
        const uint32_t *b = a + n;
        const uint32_t *c = a + 2 * n;
        uint32_t *out = (uint32_t *)malloc((size_t)n * 4);
        for (uint32_t i = 0; i < n; i++) {
            float fa = b2f(a[i]), fb = b2f(b[i]);
            float r;
            if (!strcmp(op, "f32fma")) r = fmaf(fa, fb, b2f(c[i]));
            else if (!strcmp(op, "f32add")) r = fa + fb;
            else r = fa * fb;
            out[i] = f2b(r);
        }
        write_all(argv[3], out, (size_t)n * 4);
        free(out); free(in); return 0;
    }
    if (!strcmp(op, "b64add") || !strcmp(op, "b64mul") || !strcmp(op, "b64fma")) {
        uint32_t n = *(uint32_t *)in;
        const uint64_t *a = (const uint64_t *)((const uint8_t *)in + 8);
        const uint64_t *b = a + n;
        const uint64_t *c = a + 2 * n;
        uint64_t *out = (uint64_t *)malloc((size_t)n * 8);
        for (uint32_t i = 0; i < n; i++) {
            double da = b2d(a[i]), db = b2d(b[i]);
            double r;
            if (!strcmp(op, "b64fma")) r = fma(da, db, b2d(c[i]));
            else if (!strcmp(op, "b64add")) r = da + db;
            else r = da * db;
            out[i] = d2b(r);
        }
        write_all(argv[3], out, (size_t)n * 8);
        free(out); free(in); return 0;
    }
    if (!strcmp(op, "exp") || !strcmp(op, "skip")) {
        uint32_t n = *(uint32_t *)in;
        const uint64_t *a = (const uint64_t *)((const uint8_t *)in + 8);
        uint64_t *out = (uint64_t *)malloc((size_t)n * 8);
        for (uint32_t i = 0; i < n; i++) out[i] = d2b(exp(b2d(a[i])));
        write_all(argv[3], out, (size_t)n * 8);
        free(out); free(in); return 0;
    }
    if (!strcmp(op, "gate")) {
        uint32_t n = *(uint32_t *)in;
        const uint32_t *a = (const uint32_t *)((const uint8_t *)in + 8);
        const uint32_t *g = a + n;
        uint32_t *out = (uint32_t *)malloc((size_t)n * 4);
        for (uint32_t i = 0; i < n; i++) {
            double x = (double)b2f(a[i]);
            double gd = (double)b2f(g[i]);
            double s = 1.0 / (exp(-gd) + 1.0);
            double r = x * s;
            out[i] = f2b((float)r);
        }
        write_all(argv[3], out, (size_t)n * 4);
        free(out); free(in); return 0;
    }
    fprintf(stderr, "unsupported op %s\n", op);
    (void)body_n;
    return 2;
}
