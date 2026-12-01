// Independent pinned-GGML BF16 reference helper for Experiment 009D.
// Validation only; never linked into FORTHBrain.
#include "ggml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static void *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)sz); if (!p) { fclose(f); return NULL; }
    if (fread(p, 1, (size_t)sz, f) != (size_t)sz) { free(p); fclose(f); return NULL; }
    fclose(f); *n = (size_t)sz; return p;
}
static int write_file(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb"); if (!f) return 1;
    if (fwrite(p, 1, n, f) != n) { fclose(f); return 1; }
    fclose(f); return 0;
}
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (!strcmp(argv[1], "decode") && argc == 4) {
        size_t n; uint16_t *in = read_file(argv[2], &n); if (!in) return 1;
        size_t m = n / 2; float *out = malloc(m * 4);
        for (size_t i = 0; i < m; ++i) {
            ggml_bf16_t b = { .bits = in[i] };
            out[i] = ggml_bf16_to_fp32(b);
        }
        int rc = write_file(argv[3], out, m * 4); free(in); free(out); return rc;
    }
    if (!strcmp(argv[1], "round") && argc == 4) {
        size_t n; float *in = read_file(argv[2], &n); if (!in) return 1;
        size_t m = n / 4; uint16_t *out = malloc(m * 2);
        for (size_t i = 0; i < m; ++i) out[i] = ggml_fp32_to_bf16(in[i]).bits;
        int rc = write_file(argv[3], out, m * 2); free(in); free(out); return rc;
    }
    if (!strcmp(argv[1], "dot") && argc == 5) {
        size_t nw, nx; uint16_t *w = read_file(argv[2], &nw); float *x = read_file(argv[3], &nx);
        long k = atol(argv[4]); if (!w || !x || (size_t)k * 2 > nw || (size_t)k * 4 > nx) return 1;
        double s = 0;
        for (long i = 0; i < k; ++i) {
            ggml_bf16_t b = { .bits = w[i] };
            s += (double)ggml_bf16_to_fp32(b) * (double)x[i];
        }
        printf("%.17g\n", s); free(w); free(x); return 0;
    }
    if (!strcmp(argv[1], "gemv") && argc == 7) {
        size_t nw, nx; uint16_t *w = read_file(argv[2], &nw); float *x = read_file(argv[3], &nx);
        long m = atol(argv[4]), k = atol(argv[5]);
        if (!w || !x || (size_t)m * k * 2 > nw || (size_t)k * 4 > nx) return 1;
        float *y = malloc((size_t)m * 4);
        for (long r = 0; r < m; ++r) {
            double s = 0;
            for (long i = 0; i < k; ++i) {
                ggml_bf16_t b = { .bits = w[r * k + i] };
                s += (double)ggml_bf16_to_fp32(b) * (double)x[i];
            }
            y[r] = (float)s;
        }
        int rc = write_file(argv[6], y, (size_t)m * 4); free(w); free(x); free(y); return rc;
    }
    return 2;
}
