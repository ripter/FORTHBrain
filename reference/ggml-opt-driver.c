// Independent pinned GGML CPU driver for Experiment 007A (Q8_0 x Q8_0, Q4_1 x Q8_1, Q8_0/Q8_1 quant).
// Links ONLY against build/pinned-llama-build/bin/libggml-cpu.dylib and libggml-base.dylib.
// Never called to implement any FORTHBrain numerical operation.
#include "ggml.h"
#include "ggml-cpu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern void ggml_vec_dot_q8_0_q8_0(int n, float *s, size_t bs,
                                   const void *vx, size_t bx,
                                   const void *vy, size_t by, int nrc);
extern void ggml_vec_dot_q4_1_q8_1(int n, float *s, size_t bs,
                                   const void *vx, size_t bx,
                                   const void *vy, size_t by, int nrc);
extern void quantize_row_q8_0(const float *x, void *vy, int64_t k);
extern void quantize_row_q8_1(const float *x, void *vy, int64_t k);

__attribute__((noinline))
float ggml_dot_q8_0_q8_0_one(const void *w, const void *x, size_t n) {
    float out = 0.0f;
    ggml_vec_dot_q8_0_q8_0((int)n, &out, 0, w, 0, x, 0, 1);
    return out;
}

__attribute__((noinline))
float ggml_dot_q4_1_q8_1_one(const void *w, const void *x, size_t n) {
    float out = 0.0f;
    ggml_vec_dot_q4_1_q8_1((int)n, &out, 0, w, 0, x, 0, 1);
    return out;
}

__attribute__((noinline))
void ggml_gemv_q8_0_vecdot_loop(const void *W, const void *x, float *y, size_t M, size_t K) {
    const size_t nb = K / 32;
    const size_t rb = nb * 34;
    const uint8_t *w = (const uint8_t *)W;
    if (M == 0) return;
    if (nb == 0) { memset(y, 0, M * sizeof(float)); return; }
    for (size_t r = 0; r < M; ++r) {
        float out = 0.0f;
        ggml_vec_dot_q8_0_q8_0((int)K, &out, 0, w + r * rb, 0, x, 0, 1);
        y[r] = out;
    }
}

__attribute__((noinline))
void ggml_gemv_q4_1_vecdot_loop(const void *W, const void *x, float *y, size_t M, size_t K) {
    const size_t nb = K / 32;
    const size_t rb = nb * 20;
    const uint8_t *w = (const uint8_t *)W;
    if (M == 0) return;
    if (nb == 0) { memset(y, 0, M * sizeof(float)); return; }
    for (size_t r = 0; r < M; ++r) {
        float out = 0.0f;
        ggml_vec_dot_q4_1_q8_1((int)K, &out, 0, w + r * rb, 0, x, 0, 1);
        y[r] = out;
    }
}

__attribute__((noinline))
void ggml_quant_q8_0(const float *x, void *y, size_t K) {
    quantize_row_q8_0(x, y, (int64_t)K);
}

__attribute__((noinline))
void ggml_quant_q8_1(const float *x, void *y, size_t K) {
    quantize_row_q8_1(x, y, (int64_t)K);
}

// Generic GGML CPU ggml_mul_mat graph plan supporting Q8_0 (type=8) and Q4_1 (type=3)
// with configurable thread count (using ggml_threadpool when n_threads > 1).
typedef struct {
    struct ggml_context *ctx;
    struct ggml_tensor *t_w;
    struct ggml_tensor *t_x;
    struct ggml_tensor *t_y;
    struct ggml_cgraph *gf;
    struct ggml_cplan cplan;
    struct ggml_threadpool *tp;
} ggml_opt_plan;

ggml_opt_plan *ggml_opt_plan_create(int w_type, size_t M, size_t K, int n_threads) {
    if (M == 0 || K == 0 || n_threads < 1) return NULL;
    ggml_opt_plan *p = (ggml_opt_plan *)calloc(1, sizeof(ggml_opt_plan));
    if (!p) return NULL;
    const size_t mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params params = { .mem_size = mem_size, .mem_buffer = NULL, .no_alloc = true };
    p->ctx = ggml_init(params);
    if (!p->ctx) { free(p); return NULL; }

    enum ggml_type wt = (w_type == 8) ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_1;
    p->t_w = ggml_new_tensor_2d(p->ctx, wt, (int64_t)K, (int64_t)M);
    // Note: ggml_mul_mat takes F32 activation and quantizes internally (or Q8_0/Q8_1 via mul_mat_vec)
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
void ggml_opt_plan_run(ggml_opt_plan *p, const void *W, const void *x_f32, float *y) {
    p->t_w->data = (void *)W;
    p->t_x->data = (void *)x_f32;
    p->t_y->data = (void *)y;
    ggml_graph_compute(p->gf, &p->cplan);
}

void ggml_opt_plan_destroy(ggml_opt_plan *p) {
    if (!p) return;
    if (p->cplan.work_data) free(p->cplan.work_data);
    if (p->tp) ggml_threadpool_free(p->tp);
    if (p->ctx) ggml_free(p->ctx);
    free(p);
}
