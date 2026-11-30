// Independent multithreaded competitor driver for pinned GGML CPU GEMV.
// Uses a PERSISTENT ggml_threadpool (ggml_threadpool_new / ggml_threadpool_free)
// attached to ggml_cplan so GGML reuses worker threads across calls fairly.
#include "ggml.h"
#include "ggml-cpu.h"

#include <mach/mach_time.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    struct ggml_context *ctx;
    struct ggml_tensor *t_w;
    struct ggml_tensor *t_x;
    struct ggml_tensor *t_y;
    struct ggml_cgraph *gf;
    struct ggml_cplan cplan;
    struct ggml_threadpool *tp;
    int n_threads;
    int is_f32_x;
} ggml_mt_plan_t;

ggml_mt_plan_t *ggml_mt_plan_create(size_t M, size_t K, int n_threads, int is_f32_x) {
    if (M == 0 || K == 0 || n_threads < 1) return NULL;
    ggml_mt_plan_t *p = (ggml_mt_plan_t *)calloc(1, sizeof(ggml_mt_plan_t));
    if (!p) return NULL;
    p->n_threads = n_threads;
    p->is_f32_x = is_f32_x;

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

    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    p->tp = ggml_threadpool_new(&tpp);
    if (!p->tp) {
        ggml_free(p->ctx);
        free(p);
        return NULL;
    }

    p->cplan = ggml_graph_plan(p->gf, n_threads, p->tp);
    if (p->cplan.work_size > 0) {
        p->cplan.work_data = (uint8_t *)malloc(p->cplan.work_size);
        if (!p->cplan.work_data) {
            ggml_threadpool_free(p->tp);
            ggml_free(p->ctx);
            free(p);
            return NULL;
        }
    }
    return p;
}

__attribute__((noinline))
void ggml_mt_plan_run(ggml_mt_plan_t *p, const void *W, const void *x, float *y) {
    p->t_w->data = (void *)W;
    p->t_x->data = (void *)x;
    p->t_y->data = (void *)y;
    ggml_graph_compute(p->gf, &p->cplan);
}

void ggml_mt_plan_destroy(ggml_mt_plan_t *p) {
    if (!p) return;
    if (p->cplan.work_data) free(p->cplan.work_data);
    if (p->tp) ggml_threadpool_free(p->tp);
    if (p->ctx) ggml_free(p->ctx);
    free(p);
}

static uint64_t nanos_now(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

static volatile double ggml_mt_obs;

double timed_batch_ggml_mt(ggml_mt_plan_t *p, const void **W_arr, const void **x_arr,
                           float *y, size_t M, size_t buffers, size_t iterations) {
    double acc = 0.0;
    uint64_t t0 = nanos_now();
    for (size_t i = 0; i < iterations; ++i) {
        size_t j = i % buffers;
        ggml_mt_plan_run(p, W_arr[j], x_arr[j], y);
        if (M > 0) acc += y[i % M];
    }
    uint64_t t1 = nanos_now();
    for (size_t r = 0; r < M; ++r) acc += y[r];
    ggml_mt_obs = acc;
    return (double)(t1 - t0) / (double)iterations;
}

double timed_ggml_threadpool_create_destroy(int n_threads, size_t iterations) {
    uintptr_t acc = 0;
    uint64_t t0 = nanos_now();
    for (size_t i = 0; i < iterations; ++i) {
        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
        struct ggml_threadpool *tp = ggml_threadpool_new(&tpp);
        acc ^= (uintptr_t)tp;
        ggml_threadpool_free(tp);
    }
    uint64_t t1 = nanos_now();
    ggml_mt_obs = (double)acc;
    return (double)(t1 - t0) / (double)iterations;
}

double ggml_mt_observed(void) { return ggml_mt_obs; }
