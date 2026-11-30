// Measurement infrastructure only for Experiment 003: no numerical kernels.
#include <mach/mach_time.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*gemv_fn)(const void *, const void *, float *, size_t, size_t);
typedef void (*ggml_plan_run_fn)(void *, const void *, const void *, float *);
typedef void (*quant_fn)(const float *, void *, size_t);
typedef void *(*plan_create_fn)(size_t, size_t, int);
typedef void (*plan_destroy_fn)(void *);

static volatile double observed;

static uint64_t nanos(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

// Batched timing for direct GEMV ABI: void fn(W, x, y, M, K)
// Rotates through `buffers` distinct (W[j], x[j]) pairs; observes y[i % M] each
// iteration and sums all M output elements after the loop so every store is observable.
double timed_batch_gemv(void *fn, const void **W_arr, const void **x_arr,
                        float *y, size_t M, size_t K,
                        size_t buffers, size_t iterations) {
    gemv_fn f = (gemv_fn)fn;
    double acc = 0.0;
    uint64_t start = nanos();
    for (size_t i = 0; i < iterations; ++i) {
        size_t j = i % buffers;
        f(W_arr[j], x_arr[j], y, M, K);
        if (M > 0) acc += y[i % M];
    }
    uint64_t end = nanos();
    for (size_t r = 0; r < M; ++r) acc += y[r];
    observed = acc;
    return (double)(end - start) / (double)iterations;
}

// Batched timing for prebuilt GGML mul_mat plan (n_threads=1).
double timed_batch_ggml_plan(void *run_fn, void *plan,
                             const void **W_arr, const void **x_arr,
                             float *y, size_t M,
                             size_t buffers, size_t iterations) {
    ggml_plan_run_fn f = (ggml_plan_run_fn)run_fn;
    double acc = 0.0;
    uint64_t start = nanos();
    for (size_t i = 0; i < iterations; ++i) {
        size_t j = i % buffers;
        f(plan, W_arr[j], x_arr[j], y);
        if (M > 0) acc += y[i % M];
    }
    uint64_t end = nanos();
    for (size_t r = 0; r < M; ++r) acc += y[r];
    observed = acc;
    return (double)(end - start) / (double)iterations;
}

// Separate timing for input activation quantization (F32 -> Q8_0).
double timed_batch_quant_q8(void *qfn, const float *x_f32, void *x_q8,
                            size_t K, size_t iterations) {
    quant_fn f = (quant_fn)qfn;
    const uint8_t *qb = (const uint8_t *)x_q8;
    const size_t qbytes = (K / 32) * 34;
    double acc = 0.0;
    uint64_t start = nanos();
    for (size_t i = 0; i < iterations; ++i) {
        f(x_f32, x_q8, K);
        if (qbytes > 0) acc += qb[i % qbytes];
    }
    uint64_t end = nanos();
    for (size_t b = 0; b < qbytes; ++b) acc += qb[b];
    observed = acc;
    return (double)(end - start) / (double)iterations;
}

// Separate timing for GGML graph build + plan + destroy overhead.
double timed_batch_ggml_build(void *create_fn, void *destroy_fn,
                              size_t M, size_t K, int is_f32_x, size_t iterations) {
    plan_create_fn cf = (plan_create_fn)create_fn;
    plan_destroy_fn df = (plan_destroy_fn)destroy_fn;
    uintptr_t acc = 0;
    uint64_t start = nanos();
    for (size_t i = 0; i < iterations; ++i) {
        void *p = cf(M, K, is_f32_x);
        acc ^= (uintptr_t)p;
        df(p);
    }
    uint64_t end = nanos();
    observed = (double)acc;
    return (double)(end - start) / (double)iterations;
}

double observed_result_gemv(void) {
    return observed;
}
