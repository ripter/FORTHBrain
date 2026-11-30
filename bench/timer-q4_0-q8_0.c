// Measurement infrastructure only for Experiment 002: no numerical kernels.
#include <mach/mach_time.h>
#include <stddef.h>
#include <stdint.h>

typedef float  (*qdot_f32_fn)(const void *, const void *, size_t);
typedef double (*qdot_f64_fn)(const void *, const void *, size_t);
typedef void   (*ggml_qdot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);

static volatile double observed;

static uint64_t nanos(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

// Pointers supplied by Python are opaque to the C compiler; output is observable.
// kind: 0 = float(void*, void*, size_t), 1 = double(void*, void*, size_t),
//       2 = GGML vec_dot_q4_0_q8_0(..., nrc=1) ABI.
double timed_batch_q(void *fn, int kind, const void **x, const void **y,
                     size_t n, size_t buffers, size_t iterations) {
    double sum = 0.0;
    uint64_t start = nanos();
    for (size_t i = 0; i < iterations; ++i) {
        size_t j = i % buffers;
        if (kind == 0) {
            sum += ((qdot_f32_fn)fn)(x[j], y[j], n);
        } else if (kind == 1) {
            sum += ((qdot_f64_fn)fn)(x[j], y[j], n);
        } else {
            float out = 0.0f;
            ((ggml_qdot_fn)fn)((int)n, &out, 0, x[j], 0, y[j], 0, 1);
            sum += out;
        }
    }
    uint64_t end = nanos();
    observed = sum;
    return (double)(end - start) / (double)iterations;
}

double observed_result_q(void) {
    return observed;
}
