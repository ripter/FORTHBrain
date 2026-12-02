// Independent pinned GGML reference for FP16 decode and Q8_0 activation quantization.
// Validation-only: never linked into FORTHBrain.
//
// Usage:
//   f16q8-check decode <in-f16> <out-f32>
//   f16q8-check q8     <in-f32> <out-q8>      (n must be a multiple of 32)
//   f16q8-check q8dump <in-f32>               (prints per-block d and integer qs)
#include "ggml.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read failed\n"); exit(1); }
    fclose(f);
    *n = (size_t)sz;
    return buf;
}

static void dump(const char *path, const void *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    if (fwrite(buf, 1, n, f) != n) { fprintf(stderr, "write failed\n"); exit(1); }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "decode") == 0) {
        size_t n16 = 0;
        uint16_t *in = slurp(argv[2], &n16);
        size_t n = n16 / 2;
        float *out = malloc(n * sizeof(float));
        for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(in[i]);
        dump(argv[3], out, n * sizeof(float));
        return 0;
    }
    if (argc >= 4 && strcmp(argv[1], "q8") == 0) {
        size_t nb = 0;
        float *in = slurp(argv[2], &nb);
        size_t n = nb / sizeof(float);
        if (n % 32 != 0) { fprintf(stderr, "n not multiple of 32\n"); return 2; }
        size_t outsz = ggml_row_size(GGML_TYPE_Q8_0, (int64_t)n);
        void *out = malloc(outsz);
        size_t written = ggml_quantize_chunk(GGML_TYPE_Q8_0, in, out, 0, 1, (int64_t)n, NULL);
        if (written != outsz) { fprintf(stderr, "quantize size %zu != %zu\n", written, outsz); return 3; }
        dump(argv[3], out, outsz);
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "q8dump") == 0) {
        size_t nb = 0;
        float *in = slurp(argv[2], &nb);
        size_t n = nb / sizeof(float);
        size_t nblk = n / 32;
        size_t outsz = ggml_row_size(GGML_TYPE_Q8_0, (int64_t)n);
        unsigned char *out = malloc(outsz);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, in, out, 0, 1, (int64_t)n, NULL);
        for (size_t b = 0; b < nblk; ++b) {
            uint16_t d;
            memcpy(&d, out + b * 34, 2);
            printf("%zu %.9g", b, (double)ggml_fp16_to_fp32(d));
            for (int j = 0; j < 32; ++j) printf(" %d", (int)(int8_t)out[b * 34 + 2 + j]);
            printf("\n");
        }
        return 0;
    }
    fprintf(stderr, "usage: %s decode|q8|q8dump ...\n", argv[0]);
    return 2;
}
