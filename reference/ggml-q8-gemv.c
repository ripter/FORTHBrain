// Independent pinned GGML CPU Q8_0 x F32 GEMV reference (Experiment 009E).
// Validation-only: never linked into FORTHBrain.
//
// Exposes an execution-matched reference for a Q8_0 weight matrix multiplied by a
// raw FP32 activation vector, exactly as llama.cpp's `ggml_mul_mat` does (GGML
// quantizes the activation to Q8_0 internally, vec_dot_type of Q8_0 is Q8_0).
#include "ggml.h"
#include "ggml-cpu.h"

#include <stdlib.h>

typedef struct {
    struct ggml_context *ctx;
    struct ggml_tensor *t_w;
    struct ggml_tensor *t_x;
    struct ggml_tensor *t_y;
    struct ggml_cgraph *gf;
    struct ggml_cplan cplan;
} q8_gemv_plan;

q8_gemv_plan *q8_gemv_plan_create(size_t M, size_t K) {
    if (M == 0 || K == 0 || K % 32 != 0) return NULL;
    q8_gemv_plan *p = (q8_gemv_plan *)calloc(1, sizeof(q8_gemv_plan));
    if (!p) return NULL;
    const size_t mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params params = { .mem_size = mem_size, .mem_buffer = NULL, .no_alloc = true };
    p->ctx = ggml_init(params);
    if (!p->ctx) { free(p); return NULL; }
    p->t_w = ggml_new_tensor_2d(p->ctx, GGML_TYPE_Q8_0, (int64_t)K, (int64_t)M);
    p->t_x = ggml_new_tensor_2d(p->ctx, GGML_TYPE_F32, (int64_t)K, 1);
    p->t_y = ggml_mul_mat(p->ctx, p->t_w, p->t_x);
    p->gf = ggml_new_graph(p->ctx);
    ggml_build_forward_expand(p->gf, p->t_y);
    p->cplan = ggml_graph_plan(p->gf, 1, NULL);
    if (p->cplan.work_size > 0) {
        p->cplan.work_data = (uint8_t *)malloc(p->cplan.work_size);
        if (!p->cplan.work_data) { ggml_free(p->ctx); free(p); return NULL; }
    }
    return p;
}

void q8_gemv_plan_run(q8_gemv_plan *p, const void *W, const void *x, float *y) {
    p->t_w->data = (void *)W;
    p->t_x->data = (void *)x;
    p->t_y->data = (void *)y;
    ggml_graph_compute(p->gf, &p->cplan);
}

size_t q8_gemv_plan_work_size(const q8_gemv_plan *p) { return p ? p->cplan.work_size : 0; }

void q8_gemv_plan_destroy(q8_gemv_plan *p) {
    if (!p) return;
    if (p->cplan.work_data) free(p->cplan.work_data);
    if (p->ctx) ggml_free(p->ctx);
    free(p);
}
