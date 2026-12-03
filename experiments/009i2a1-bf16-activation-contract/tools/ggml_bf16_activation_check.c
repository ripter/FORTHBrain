// Experiment 009I.2A.1 — independent pinned-GGML BF16 activation-contract probe.
//
// Validation only. Never linked into FORTHBrain.
//
// Subcommands
//   round  <in.f32> <out.bf16>
//       Convert F32 to BF16 with pinned GGML's ggml_fp32_to_bf16_row.
//   mulmat <W.bf16> <x.f32> <y.f32> <M> <K> <workers>
//       Execute pinned ggml_mul_mat(BF16 weights, F32 activation) through the
//       real CPU graph path, including GGML's activation conversion.
//   vecgemv <W.bf16> <x.f32> <y.f32> <M> <K>
//       Convert x with ggml_cpu_fp32_to_bf16, then call ggml_vec_dot_bf16 per
//       row.  This isolates the vec_dot contract from graph construction.

#include "ggml.h"
#include "ggml-cpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    void *p = malloc((size_t) sz);
    if (!p) { fclose(f); return NULL; }
    if (fread(p, 1, (size_t) sz, f) != (size_t) sz) {
        free(p); fclose(f); return NULL;
    }
    fclose(f);
    *n = (size_t) sz;
    return p;
}

static int write_file(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    if (fwrite(p, 1, n, f) != n) { fclose(f); return 1; }
    fclose(f);
    return 0;
}

static int cmd_round(int argc, char **argv) {
    if (argc != 4) return 2;
    size_t n = 0;
    float *in = read_file(argv[2], &n);
    if (!in || (n % 4) != 0) { free(in); return 1; }
    size_t count = n / 4;
    ggml_bf16_t *out = malloc(count * sizeof(ggml_bf16_t));
    if (!out) { free(in); return 1; }
    ggml_fp32_to_bf16_row(in, out, (int64_t) count);
    int rc = write_file(argv[3], out, count * sizeof(ggml_bf16_t));
    free(in); free(out);
    return rc;
}

static int cmd_mulmat(int argc, char **argv) {
    if (argc != 8) return 2;
    long long M = atoll(argv[5]);
    long long K = atoll(argv[6]);
    int workers = atoi(argv[7]);
    if (M <= 0 || K <= 0 || workers <= 0) return 2;

    size_t nw = 0, nx = 0;
    uint16_t *w = read_file(argv[2], &nw);
    float *x = read_file(argv[3], &nx);
    if (!w || !x ||
        nw < (size_t) M * (size_t) K * 2 ||
        nx < (size_t) K * 4) {
        free(w); free(x); return 1;
    }

    // Tensor payloads plus graph/work buffers.  Data is allocated in-context.
    size_t data_bytes = (size_t) M * (size_t) K * 2 + (size_t) K * 4 +
                        (size_t) M * 4 + 1024;
    struct ggml_init_params ip = {
        .mem_size   = data_bytes + (size_t) 256 * 1024 * 1024,
        .mem_buffer = NULL,
        .no_alloc   = false,
    };
    struct ggml_context *ctx = ggml_init(ip);
    if (!ctx) { free(w); free(x); return 1; }

    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    memcpy(a->data, w, (size_t) M * (size_t) K * 2);
    memcpy(b->data, x, (size_t) K * 4);

    struct ggml_tensor *c = ggml_mul_mat(ctx, a, b);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    enum ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, workers);
    int rc = 1;
    if (st == GGML_STATUS_SUCCESS) {
        rc = write_file(argv[4], c->data, (size_t) M * 4);
    } else {
        fprintf(stderr, "ggml_graph_compute failed: %d\n", (int) st);
    }
    ggml_free(ctx);
    free(w); free(x);
    return rc;
}

// Internal-but-exported pinned CPU symbols, declared locally so this probe does
// not depend on the private vec.h header.
extern void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n);
extern void ggml_vec_dot_bf16(int n, float * s, size_t bs,
                              ggml_bf16_t * x, size_t bx,
                              ggml_bf16_t * y, size_t by, int nrc);

static int cmd_vecgemv(int argc, char **argv) {
    if (argc != 7) return 2;
    long long M = atoll(argv[5]);
    long long K = atoll(argv[6]);
    if (M <= 0 || K <= 0) return 2;

    size_t nw = 0, nx = 0;
    uint16_t *w = read_file(argv[2], &nw);
    float *x = read_file(argv[3], &nx);
    if (!w || !x ||
        nw < (size_t) M * (size_t) K * 2 ||
        nx < (size_t) K * 4) {
        free(w); free(x); return 1;
    }
    ggml_bf16_t *xb = malloc((size_t) K * sizeof(ggml_bf16_t));
    float *y = malloc((size_t) M * 4);
    if (!xb || !y) { free(w); free(x); free(xb); free(y); return 1; }
    ggml_cpu_fp32_to_bf16(x, xb, K);
    ggml_bf16_t *wb = (ggml_bf16_t *) w;
    for (long long r = 0; r < M; ++r) {
        ggml_vec_dot_bf16((int) K, &y[r], 0, wb + (size_t) r * (size_t) K, 0,
                          xb, 0, 1);
    }
    int rc = write_file(argv[4], y, (size_t) M * 4);
    free(w); free(x); free(xb); free(y);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (!strcmp(argv[1], "round"))   return cmd_round(argc, argv);
    if (!strcmp(argv[1], "mulmat"))  return cmd_mulmat(argc, argv);
    if (!strcmp(argv[1], "vecgemv")) return cmd_vecgemv(argc, argv);
    return 2;
}
