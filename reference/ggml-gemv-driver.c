// Independent competitor driver for pinned GGML CPU matrix-vector multiplication.
// Links ONLY against build/pinned-llama-build/bin/libggml-cpu.dylib and libggml-base.dylib.
// Never called to implement any Forth numerical kernel.
#include "ggml.h"
#include "ggml-cpu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Exported by pinned libggml-cpu.dylib (verified via nm)
extern void ggml_vec_dot_q4_0_q8_0(int n, float *s, size_t bs,
                                   const void *vx, size_t bx,
                                   const void *vy, size_t by, int nrc);
extern void quantize_row_q8_0(const float *x, void *vy, int64_t k);

// 1. Direct repeated single-row calls to ggml_vec_dot_q4_0_q8_0(..., nrc=1).
__attribute__((noinline))
void ggml_gemv_vecdot_loop(const void *W, const void *x_q8, float *y, size_t M, size_t K) {
    const size_t nb = K / 32;
    const size_t row_bytes = nb * 18;
    const uint8_t *w = (const uint8_t *)W;
    if (M == 0) return;
    if (nb == 0) {
        memset(y, 0, M * sizeof(float));
        return;
    }
    for (size_t r = 0; r < M; ++r) {
        float out = 0.0f;
        ggml_vec_dot_q4_0_q8_0((int)K, &out, 0, w + r * row_bytes, 0, x_q8, 0, 1);
        y[r] = out;
    }
}

// 2. Actual GGML CPU matrix multiplication via ggml_mul_mat + ggml_graph_compute (n_threads=1).
// Supports both prequantized Q8_0 activation (is_f32_x=0) and end-to-end FP32 activation (is_f32_x=1).
typedef struct {
    struct ggml_context *ctx;
    struct ggml_tensor *t_w;
    struct ggml_tensor *t_x;
    struct ggml_tensor *t_y;
    struct ggml_cgraph *gf;
    struct ggml_cplan cplan;
    int is_f32_x;
} ggml_gemv_plan;

ggml_gemv_plan *ggml_gemv_plan_create(size_t M, size_t K, int is_f32_x) {
    if (M == 0 || K == 0) return NULL;
    ggml_gemv_plan *p = (ggml_gemv_plan *)calloc(1, sizeof(ggml_gemv_plan));
    if (!p) return NULL;
    p->is_f32_x = is_f32_x;

    // Context holds only tensor/graph metadata (no_alloc = true: zero weight/activation copy).
    const size_t mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params params = {
        .mem_size   = mem_size,
        .mem_buffer = NULL,
        .no_alloc   = true,
    };
    p->ctx = ggml_init(params);
    if (!p->ctx) {
        free(p);
        return NULL;
    }

    p->t_w = ggml_new_tensor_2d(p->ctx, GGML_TYPE_Q4_0, (int64_t)K, (int64_t)M);
    p->t_x = ggml_new_tensor_2d(p->ctx, is_f32_x ? GGML_TYPE_F32 : GGML_TYPE_Q8_0, (int64_t)K, 1);
    p->t_y = ggml_mul_mat(p->ctx, p->t_w, p->t_x);

    p->gf = ggml_new_graph(p->ctx);
    ggml_build_forward_expand(p->gf, p->t_y);

    // Strictly single-threaded CPU execution (n_threads = 1, threadpool = NULL)
    p->cplan = ggml_graph_plan(p->gf, 1, NULL);
    if (p->cplan.work_size > 0) {
        p->cplan.work_data = (uint8_t *)malloc(p->cplan.work_size);
        if (!p->cplan.work_data) {
            ggml_free(p->ctx);
            free(p);
            return NULL;
        }
    }
    return p;
}

__attribute__((noinline))
void ggml_gemv_plan_run(ggml_gemv_plan *p, const void *W, const void *x, float *y) {
    p->t_w->data = (void *)W;
    p->t_x->data = (void *)x;
    p->t_y->data = (void *)y;
    ggml_graph_compute(p->gf, &p->cplan);
}

size_t ggml_gemv_plan_work_size(const ggml_gemv_plan *p) {
    return p ? p->cplan.work_size : 0;
}

void ggml_gemv_plan_destroy(ggml_gemv_plan *p) {
    if (!p) return;
    if (p->cplan.work_data) free(p->cplan.work_data);
    if (p->ctx) ggml_free(p->ctx);
    free(p);
}

// 3. Separate input activation quantization helper (GGML NEON quantize_row_q8_0).
__attribute__((noinline))
void ggml_quantize_x_q8_0(const float *x_f32, void *x_q8, size_t K) {
    quantize_row_q8_0(x_f32, x_q8, (int64_t)K);
}
