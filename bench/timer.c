// Measurement infrastructure only: no numerical kernels.
#include <mach/mach_time.h>
#include <stddef.h>
#include <stdint.h>
typedef float (*dot_fn)(const float *, const float *, size_t);
typedef double (*dot64_fn)(const float *, const float *, size_t);
typedef void (*ggml_fn)(int, float *, size_t, const float *, size_t, const float *, size_t, int);
static volatile double observed;
static uint64_t nanos(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}
// Pointers supplied by Python are opaque to the C compiler; output is observable.
// kind: 0=float ABI, 1=double ABI, 2=actual GGML vec function ABI.
double timed_batch(void *fn, int kind, const float **x, const float **y,
                   size_t n, size_t buffers, size_t iterations) {
    double sum = 0;
    uint64_t start = nanos();
    for (size_t i=0; i<iterations; ++i) {
        size_t j = i % buffers;
        if (kind == 0) sum += ((dot_fn)fn)(x[j],y[j],n);
        else if (kind == 1) sum += ((dot64_fn)fn)(x[j],y[j],n);
        else {
            float out;
            ((ggml_fn)fn)((int)n,&out,0,x[j],0,y[j],0,1);
            sum += out;
        }
    }
    uint64_t end = nanos();
    observed = sum;
    return (double)(end-start) / iterations;
}
double observed_result(void) { return observed; }
