// Independent Apple M3 Max Unified Memory Read Bandwidth Ceiling Probe
// Standalone measurement utility in ignored build/009i4a/; never linked into FORTHBrain.
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const uint8_t *base;
    size_t bytes;
    uint64_t sink;
} worker_arg_t;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void *read_slice(void *p) {
    worker_arg_t *a = (worker_arg_t *)p;
    const uint8_t *ptr = a->base;
    size_t n = a->bytes & ~(size_t)255;
    uint64x2_t acc0 = vdupq_n_u64(0);
    uint64x2_t acc1 = vdupq_n_u64(0);
    uint64x2_t acc2 = vdupq_n_u64(0);
    uint64x2_t acc3 = vdupq_n_u64(0);
    for (size_t i = 0; i < n; i += 256) {
        uint64x2_t v0 = vld1q_u64((const uint64_t *)(ptr + i + 0));
        uint64x2_t v1 = vld1q_u64((const uint64_t *)(ptr + i + 32));
        uint64x2_t v2 = vld1q_u64((const uint64_t *)(ptr + i + 64));
        uint64x2_t v3 = vld1q_u64((const uint64_t *)(ptr + i + 96));
        uint64x2_t v4 = vld1q_u64((const uint64_t *)(ptr + i + 128));
        uint64x2_t v5 = vld1q_u64((const uint64_t *)(ptr + i + 160));
        uint64x2_t v6 = vld1q_u64((const uint64_t *)(ptr + i + 192));
        uint64x2_t v7 = vld1q_u64((const uint64_t *)(ptr + i + 224));
        acc0 = veorq_u64(acc0, veorq_u64(v0, v4));
        acc1 = veorq_u64(acc1, veorq_u64(v1, v5));
        acc2 = veorq_u64(acc2, veorq_u64(v2, v6));
        acc3 = veorq_u64(acc3, veorq_u64(v3, v7));
    }
    acc0 = veorq_u64(veorq_u64(acc0, acc1), veorq_u64(acc2, acc3));
    a->sink = vgetq_lane_u64(acc0, 0) ^ vgetq_lane_u64(acc0, 1);
    return NULL;
}

int main(void) {
    const size_t total = 2ULL * 1024ULL * 1024ULL * 1024ULL; // 2 GiB >> caches
    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, 16384, total) != 0) return 1;
    memset(buf, 0x5A, total);

    const int counts[] = {1, 2, 4, 6, 8, 10, 12, 16};
    const int n_counts = (int)(sizeof(counts) / sizeof(counts[0]));
    const int reps = 7;

    for (int ci = 0; ci < n_counts; ++ci) {
        int nt = counts[ci];
        pthread_t th[16];
        worker_arg_t args[16];
        size_t chunk = (total / (size_t)nt) & ~(size_t)4095;
        // warmup
        for (int t = 0; t < nt; ++t) {
            args[t].base = buf + (size_t)t * chunk;
            args[t].bytes = (t == nt - 1) ? (total - (size_t)t * chunk) : chunk;
            args[t].sink = 0;
        }
        for (int t = 1; t < nt; ++t) pthread_create(&th[t], NULL, read_slice, &args[t]);
        read_slice(&args[0]);
        for (int t = 1; t < nt; ++t) pthread_join(th[t], NULL);

        double gbs[7];
        uint64_t us[7];
        uint64_t guard = 0;
        for (int r = 0; r < reps; ++r) {
            uint64_t t0 = now_ns();
            for (int t = 1; t < nt; ++t) pthread_create(&th[t], NULL, read_slice, &args[t]);
            read_slice(&args[0]);
            for (int t = 1; t < nt; ++t) pthread_join(th[t], NULL);
            uint64_t dt_ns = now_ns() - t0;
            us[r] = dt_ns / 1000ULL;
            gbs[r] = (double)total / (double)dt_ns; // bytes / ns == GB/s (10^9 B/s)
            for (int t = 0; t < nt; ++t) guard ^= args[t].sink;
        }
        // sort gbs for median
        for (int i = 0; i < reps; ++i)
            for (int j = i + 1; j < reps; ++j)
                if (gbs[j] < gbs[i]) { double tmp = gbs[i]; gbs[i] = gbs[j]; gbs[j] = tmp; }
        printf("DRAM_READ threads=%d bytes=%zu median_gbs=%.2f min_gbs=%.2f max_gbs=%.2f guard=%llx\n",
               nt, total, gbs[reps/2], gbs[0], gbs[reps-1], (unsigned long long)guard);
    }
    free(buf);
    return 0;
}
