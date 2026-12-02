// Independent pinned GGML CPU driver for Experiment 009H FP16 and BF16 validation & benchmarking.
// Links ONLY against build/pinned-llama-build/bin/libggml-cpu.dylib and libggml-base.dylib.
// Never linked into FORTHBrain or used to implement any FORTHBrain numerical operation.
#include "ggml.h"
#include "ggml-cpu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern void ggml_vec_dot_f16_f32(int n, float *s, size_t bs,
                                 const ggml_fp16_t *x, size_t bx,
                                 const float *y, size_t by, int nrc);

__attribute__((noinline))
void ggml_decode_f16_row(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = ggml_fp16_to_fp32(src[i]);
    }
}

__attribute__((noinline))
void ggml_decode_bf16_row(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        ggml_bf16_t b = { .bits = src[i] };
        dst[i] = ggml_bf16_to_fp32(b);
    }
}

__attribute__((noinline))
float ggml_dot_f16_f32_one(const uint16_t *w, const float *x, size_t n) {
    float out = 0.0f;
    if (n == 0) return 0.0f;
    ggml_vec_dot_f16_f32((int)n, &out, 0, (const ggml_fp16_t *)w, 0, x, 0, 1);
    return out;
}

__attribute__((noinline))
void ggml_gemv_f16_f32_vecdot_loop(const uint16_t *W, const float *x, float *y, size_t M, size_t K) {
    if (M == 0) return;
    if (K == 0) { memset(y, 0, M * sizeof(float)); return; }
    for (size_t r = 0; r < M; ++r) {
        float out = 0.0f;
        ggml_vec_dot_f16_f32((int)K, &out, 0, (const ggml_fp16_t *)(W + r * K), 0, x, 0, 1);
        y[r] = out;
    }
}

typedef struct {
    struct ggml_context *ctx;
    struct ggml_tensor *t_w;
    struct ggml_tensor *t_x;
    struct ggml_tensor *t_y;
    struct ggml_cgraph *gf;
    struct ggml_cplan cplan;
    struct ggml_threadpool *tp;
} ggml_f16bf16_plan;

ggml_f16bf16_plan *ggml_f16bf16_plan_create(int w_type, size_t M, size_t K, int n_threads) {
    if (M == 0 || K == 0 || n_threads < 1) return NULL;
    ggml_f16bf16_plan *p = (ggml_f16bf16_plan *)calloc(1, sizeof(ggml_f16bf16_plan));
    if (!p) return NULL;
    const size_t mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params params = { .mem_size = mem_size, .mem_buffer = NULL, .no_alloc = true };
    p->ctx = ggml_init(params);
    if (!p->ctx) { free(p); return NULL; }

    enum ggml_type wt = (w_type == 30) ? GGML_TYPE_BF16 : GGML_TYPE_F16;
    p->t_w = ggml_new_tensor_2d(p->ctx, wt, (int64_t)K, (int64_t)M);
    p->t_x = ggml_new_tensor_2d(p->ctx, GGML_TYPE_F32, (int64_t)K, 1);
    p->t_y = ggml_mul_mat(p->ctx, p->t_w, p->t_x);

    p->gf = ggml_new_graph(p->ctx);
    ggml_build_forward_expand(p->gf, p->t_y);

    if (n_threads > 1) {
        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
        p->tp = ggml_threadpool_new(&tpp);
    }
    p->cplan = ggml_graph_plan(p->gf, n_threads, p->tp);
    if (p->cplan.work_size > 0) {
        p->cplan.work_data = (uint8_t *)malloc(p->cplan.work_size);
    }
    return p;
}

__attribute__((noinline))
void ggml_f16bf16_plan_run(ggml_f16bf16_plan *p, const void *W, const float *x_f32, float *y) {
    p->t_w->data = (void *)W;
    p->t_x->data = (void *)x_f32;
    p->t_y->data = (void *)y;
    ggml_graph_compute(p->gf, &p->cplan);
}

void ggml_f16bf16_plan_destroy(ggml_f16bf16_plan *p) {
    if (!p) return;
    if (p->cplan.work_data) free(p->cplan.work_data);
    if (p->tp) ggml_threadpool_free(p->tp);
    if (p->ctx) ggml_free(p->ctx);
    free(p);
}
