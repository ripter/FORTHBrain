// Independent competitive C multithreaded GEMV competitor + memory bandwidth probe.
// Never called to implement any Forth numerical kernel or Forth worker pool.
// Build with -O3 -mcpu=native+dotprod -ffp-contract=fast -pthread (no -ffast-math).
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#define QK4_0 32
#define QK8_0 32
#define MAX_C_WORKERS 32

typedef struct {
    uint16_t d;
    uint8_t qs[QK4_0 / 2];
} block_q4_0_c;

typedef struct {
    uint16_t d;
    int8_t qs[QK8_0];
} block_q8_0_c;

static inline float fp16_to_fp32(uint16_t h) {
    __fp16 tmp;
    memcpy(&tmp, &h, sizeof(tmp));
    return (float)tmp;
}

// Reuse competitive single-row, 2-row fused, and 4-row fused C NEON+SDOT kernels
extern void gemv_q4_0_q8_0_c_rowloop(const void *W, const void *x, float *y, size_t M, size_t K);
extern void gemv_q4_0_q8_0_c_fused4 (const void *W, const void *x, float *y, size_t M, size_t K);

// Competitive 2-row fused C NEON+SDOT kernel (for apples-to-apples kernel selection vs Forth fused2)
__attribute__((noinline))
void gemv_q4_0_q8_0_c_fused2(const void *W, const void *x, float *y, size_t M, size_t K) {
    const size_t nb = K / QK4_0;
    const block_q4_0_c *w = (const block_q4_0_c *)W;
    const block_q8_0_c *xv = (const block_q8_0_c *)x;
    if (M == 0) return;
    if (nb == 0) {
        memset(y, 0, M * sizeof(float));
        return;
    }
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);

    size_t r = 0;
    for (; r + 1 < M; r += 2) {
        const block_q4_0_c *w0 = w + (r + 0) * nb;
        const block_q4_0_c *w1 = w + (r + 1) * nb;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
        float32x4_t b0 = vdupq_n_f32(0.0f), b1 = b0;
        size_t ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            for (int u = 0; u < 2; ++u) {
                const size_t k = ib + (size_t)u;
                const int8x16_t xl = vld1q_s8(xv[k].qs);
                const int8x16_t xh = vld1q_s8(xv[k].qs + 16);
                const uint8x16_t q0 = vld1q_u8(w0[k].qs);
                const uint8x16_t q1 = vld1q_u8(w1[k].qs);
                const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b);
                const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b);
                const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b);
                const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b);
                const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, xl), w0h, xh);
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, xl), w1h, xh);
                const float dx = fp16_to_fp32(xv[k].d);
                if (u == 0) {
                    a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(p0), fp16_to_fp32(w0[k].d) * dx);
                    b0 = vfmaq_n_f32(b0, vcvtq_f32_s32(p1), fp16_to_fp32(w1[k].d) * dx);
                } else {
                    a1 = vfmaq_n_f32(a1, vcvtq_f32_s32(p0), fp16_to_fp32(w0[k].d) * dx);
                    b1 = vfmaq_n_f32(b1, vcvtq_f32_s32(p1), fp16_to_fp32(w1[k].d) * dx);
                }
            }
        }
        a0 = vaddq_f32(a0, a1);
        b0 = vaddq_f32(b0, b1);
        if (ib < nb) {
            const int8x16_t xl = vld1q_s8(xv[ib].qs);
            const int8x16_t xh = vld1q_s8(xv[ib].qs + 16);
            const uint8x16_t q0 = vld1q_u8(w0[ib].qs);
            const uint8x16_t q1 = vld1q_u8(w1[ib].qs);
            const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b);
            const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b);
            const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b);
            const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, xl), w0h, xh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, xl), w1h, xh);
            const float dx = fp16_to_fp32(xv[ib].d);
            a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(p0), fp16_to_fp32(w0[ib].d) * dx);
            b0 = vfmaq_n_f32(b0, vcvtq_f32_s32(p1), fp16_to_fp32(w1[ib].d) * dx);
        }
        y[r + 0] = vaddvq_f32(a0);
        y[r + 1] = vaddvq_f32(b0);
    }
    if (r < M) {
        gemv_q4_0_q8_0_c_rowloop(w + r * nb, xv, y + r, 1, K);
    }
}

typedef void (*c_gemv_kernel_t)(const void *, const void *, float *, size_t, size_t);

static inline void partition_rows(size_t tid, size_t nw, size_t M, int align4, size_t *r0_out, size_t *cnt_out) {
    if (!align4 || M < 4 * nw) {
        size_t base = M / nw;
        size_t rem = M % nw;
        if (tid < rem) {
            *r0_out = tid * (base + 1);
            *cnt_out = base + 1;
        } else {
            *r0_out = rem * (base + 1) + (tid - rem) * base;
            *cnt_out = base;
        }
        return;
    }
    size_t q = M / 4;
    size_t base = q / nw;
    size_t rem = q % nw;
    size_t r0, cnt;
    if (tid < rem) {
        r0 = tid * (base + 1) * 4;
        cnt = (base + 1) * 4;
    } else {
        r0 = (rem * (base + 1) + (tid - rem) * base) * 4;
        cnt = base * 4;
    }
    if (tid == nw - 1) cnt += (M & 3);
    *r0_out = r0;
    *cnt_out = cnt;
}

typedef struct c_pool c_pool_t;

typedef struct {
    c_pool_t *pool;
    size_t tid;
} c_worker_arg_t;

struct c_pool {
    size_t nw;
    int spin_limit;
    int use_qos;
    pthread_t threads[MAX_C_WORKERS];
    c_worker_arg_t args[MAX_C_WORKERS];

    pthread_mutex_t mtx;
    pthread_cond_t go_cnd;
    pthread_cond_t fin_cnd;

    atomic_int stop;
    atomic_size_t epoch;
    atomic_size_t done;
    atomic_int sleeping;
    atomic_int main_sleeping;
    atomic_int busy;

    // Job descriptor (immutable during worker execution)
    const void *W;
    const void *x;
    float *y;
    size_t M;
    size_t K;
    size_t row_bytes;
    int kernel_id;  // 0=rowloop, 1=fused2, 2=fused4, -1=empty, -2=read_bw
    int align4;

    // Independent read-only memory bandwidth probe buffer & per-thread accumulators
    const uint8_t *bw_buf;
    size_t bw_bytes;
    uint64_t bw_out[MAX_C_WORKERS];
};

static inline uint64_t read_bw_slice(const uint8_t *buf, size_t nbytes) {
    uint64x2_t s0 = vdupq_n_u64(0), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 64 <= nbytes; i += 64) {
        s0 = vaddq_u64(s0, vld1q_u64((const uint64_t *)(buf + i + 0)));
        s1 = vaddq_u64(s1, vld1q_u64((const uint64_t *)(buf + i + 16)));
        s2 = vaddq_u64(s2, vld1q_u64((const uint64_t *)(buf + i + 32)));
        s3 = vaddq_u64(s3, vld1q_u64((const uint64_t *)(buf + i + 48)));
    }
    s0 = vaddq_u64(vaddq_u64(s0, s1), vaddq_u64(s2, s3));
    return vgetq_lane_u64(s0, 0) + vgetq_lane_u64(s0, 1);
}

static inline void c_run_slice(c_pool_t *p, size_t tid) {
    if (p->kernel_id == -1) return;
    if (p->kernel_id == -2) {
        size_t chunks = p->bw_bytes / 64;
        size_t c0, cnt;
        partition_rows(tid, p->nw, chunks, 0, &c0, &cnt);
        p->bw_out[tid] = read_bw_slice(p->bw_buf + c0 * 64, cnt * 64);
        return;
    }
    size_t r0 = 0, cnt = 0;
    partition_rows(tid, p->nw, p->M, p->align4, &r0, &cnt);
    if (cnt == 0) return;
    const uint8_t *wp = (const uint8_t *)p->W + r0 * p->row_bytes;
    float *yp = p->y + r0;
    if (p->kernel_id == 0) {
        gemv_q4_0_q8_0_c_rowloop(wp, p->x, yp, cnt, p->K);
    } else if (p->kernel_id == 1) {
        gemv_q4_0_q8_0_c_fused2(wp, p->x, yp, cnt, p->K);
    } else {
        gemv_q4_0_q8_0_c_fused4(wp, p->x, yp, cnt, p->K);
    }
}

static void *c_worker_main(void *arg) {
    c_worker_arg_t *wa = (c_worker_arg_t *)arg;
    c_pool_t *p = wa->pool;
    size_t tid = wa->tid;
#ifdef __APPLE__
    if (p->use_qos) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    }
#endif
    size_t my_epoch = 0;
    for (;;) {
        int spins = p->spin_limit;
        while (spins > 0 &&
               atomic_load_explicit(&p->epoch, memory_order_acquire) == my_epoch &&
               !atomic_load_explicit(&p->stop, memory_order_acquire)) {
            __asm__ volatile("yield" ::: "memory");
            --spins;
        }
        if (atomic_load_explicit(&p->epoch, memory_order_acquire) == my_epoch &&
            !atomic_load_explicit(&p->stop, memory_order_acquire)) {
            pthread_mutex_lock(&p->mtx);
            atomic_fetch_add_explicit(&p->sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&p->epoch, memory_order_seq_cst) == my_epoch &&
                   !atomic_load_explicit(&p->stop, memory_order_seq_cst)) {
                pthread_cond_wait(&p->go_cnd, &p->mtx);
            }
            atomic_fetch_sub_explicit(&p->sleeping, 1, memory_order_seq_cst);
            pthread_mutex_unlock(&p->mtx);
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) break;
        my_epoch = atomic_load_explicit(&p->epoch, memory_order_acquire);

        c_run_slice(p, tid);

        size_t finished = atomic_fetch_add_explicit(&p->done, 1, memory_order_seq_cst) + 1;
        if (finished == p->nw - 1) {
            if (atomic_load_explicit(&p->main_sleeping, memory_order_seq_cst)) {
                pthread_mutex_lock(&p->mtx);
                pthread_cond_signal(&p->fin_cnd);
                pthread_mutex_unlock(&p->mtx);
            }
        }
    }
    return NULL;
}

c_pool_t *c_pool_create(size_t nw, int spin_limit, int use_qos) {
    if (nw < 1 || nw > MAX_C_WORKERS) return NULL;
    c_pool_t *p = (c_pool_t *)calloc(1, sizeof(c_pool_t));
    if (!p) return NULL;
    p->nw = nw;
    p->spin_limit = spin_limit;
    p->use_qos = use_qos;
    pthread_mutex_init(&p->mtx, NULL);
    pthread_cond_init(&p->go_cnd, NULL);
    pthread_cond_init(&p->fin_cnd, NULL);
    atomic_init(&p->stop, 0);
    atomic_init(&p->epoch, 0);
    atomic_init(&p->done, 0);
    atomic_init(&p->sleeping, 0);
    atomic_init(&p->main_sleeping, 0);
    atomic_init(&p->busy, 0);

    for (size_t i = 1; i < nw; ++i) {
        p->args[i].pool = p;
        p->args[i].tid = i;
        if (pthread_create(&p->threads[i], NULL, c_worker_main, &p->args[i]) != 0) {
            atomic_store(&p->stop, 1);
            pthread_mutex_lock(&p->mtx);
            pthread_cond_broadcast(&p->go_cnd);
            pthread_mutex_unlock(&p->mtx);
            for (size_t j = 1; j < i; ++j) pthread_join(p->threads[j], NULL);
            free(p);
            return NULL;
        }
    }
    return p;
}

void c_pool_destroy(c_pool_t *p) {
    if (!p) return;
    if (p->nw > 1) {
        pthread_mutex_lock(&p->mtx);
        atomic_store_explicit(&p->stop, 1, memory_order_seq_cst);
        pthread_cond_broadcast(&p->go_cnd);
        pthread_mutex_unlock(&p->mtx);
        for (size_t i = 1; i < p->nw; ++i) {
            pthread_join(p->threads[i], NULL);
        }
    }
    pthread_cond_destroy(&p->go_cnd);
    pthread_cond_destroy(&p->fin_cnd);
    pthread_mutex_destroy(&p->mtx);
    free(p);
}

static void c_pool_dispatch(c_pool_t *p) {
    if (p->nw <= 1) {
        c_run_slice(p, 0);
        return;
    }
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_store_explicit(&p->main_sleeping, 0, memory_order_relaxed);
    if (p->spin_limit == 0) {
        pthread_mutex_lock(&p->mtx);
        atomic_fetch_add_explicit(&p->epoch, 1, memory_order_seq_cst);
        pthread_cond_broadcast(&p->go_cnd);
        pthread_mutex_unlock(&p->mtx);
    } else {
        atomic_fetch_add_explicit(&p->epoch, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&p->mtx);
            pthread_cond_broadcast(&p->go_cnd);
            pthread_mutex_unlock(&p->mtx);
        }
    }

    c_run_slice(p, 0);

    int spins = p->spin_limit;
    while (spins > 0 && atomic_load_explicit(&p->done, memory_order_acquire) < p->nw - 1) {
        __asm__ volatile("yield" ::: "memory");
        --spins;
    }
    if (atomic_load_explicit(&p->done, memory_order_acquire) < p->nw - 1) {
        pthread_mutex_lock(&p->mtx);
        atomic_store_explicit(&p->main_sleeping, 1, memory_order_seq_cst);
        while (atomic_load_explicit(&p->done, memory_order_seq_cst) < p->nw - 1) {
            pthread_cond_wait(&p->fin_cnd, &p->mtx);
        }
        atomic_store_explicit(&p->main_sleeping, 0, memory_order_seq_cst);
        pthread_mutex_unlock(&p->mtx);
    }
}

__attribute__((noinline))
int c_pool_gemv(c_pool_t *p, const void *W, const void *x, float *y, size_t M, size_t K, int kernel_id) {
    int expected = 0;
    if (!atomic_compare_exchange_strong(&p->busy, &expected, 1)) return -1;
    if (M > 0) {
        p->W = W;
        p->x = x;
        p->y = y;
        p->M = M;
        p->K = K;
        p->row_bytes = (K / QK4_0) * 18;
        p->kernel_id = kernel_id;
        p->align4 = (kernel_id == 2);
        c_pool_dispatch(p);
    }
    atomic_store_explicit(&p->busy, 0, memory_order_release);
    return 0;
}

__attribute__((noinline))
void c_pool_dispatch_empty(c_pool_t *p) {
    p->kernel_id = -1;
    c_pool_dispatch(p);
}

// Independent multi-threaded read-only memory bandwidth probe (STREAM-like read reduction)
static uint64_t nanos_now(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

static volatile uint64_t bw_observed;

double c_pool_measure_read_bw_gbs(c_pool_t *p, const uint8_t *buf, size_t nbytes, size_t iters) {
    p->bw_buf = buf;
    p->bw_bytes = nbytes;
    p->kernel_id = -2;
    uint64_t acc = 0;
    uint64_t t0 = nanos_now();
    for (size_t i = 0; i < iters; ++i) {
        c_pool_dispatch(p);
        acc += p->bw_out[0];
    }
    uint64_t t1 = nanos_now();
    for (size_t t = 0; t < p->nw; ++t) acc += p->bw_out[t];
    bw_observed = acc;
    double ns = (double)(t1 - t0) / (double)iters;
    return (double)nbytes / ns;  // GB/s (bytes / ns)
}

// Timing helpers for C pool GEMV and C pool empty sync
static volatile double c_observed;

double timed_batch_c_pool_gemv(c_pool_t *p, const void **W_arr, const void **x_arr,
                               float *y, size_t M, size_t K, int kernel_id,
                               size_t buffers, size_t iterations) {
    double acc = 0.0;
    uint64_t t0 = nanos_now();
    for (size_t i = 0; i < iterations; ++i) {
        size_t j = i % buffers;
        c_pool_gemv(p, W_arr[j], x_arr[j], y, M, K, kernel_id);
        if (M > 0) acc += y[i % M];
    }
    uint64_t t1 = nanos_now();
    for (size_t r = 0; r < M; ++r) acc += y[r];
    c_observed = acc;
    return (double)(t1 - t0) / (double)iterations;
}

double timed_batch_c_pool_empty(c_pool_t *p, size_t iterations) {
    uint64_t t0 = nanos_now();
    for (size_t i = 0; i < iterations; ++i) {
        c_pool_dispatch_empty(p);
    }
    uint64_t t1 = nanos_now();
    c_observed = (double)(t1 - t0);
    return (double)(t1 - t0) / (double)iterations;
}

double timed_c_pool_create_destroy(size_t nw, int spin_limit, int use_qos, size_t iterations) {
    uintptr_t acc = 0;
    uint64_t t0 = nanos_now();
    for (size_t i = 0; i < iterations; ++i) {
        c_pool_t *p = c_pool_create(nw, spin_limit, use_qos);
        acc ^= (uintptr_t)p;
        c_pool_destroy(p);
    }
    uint64_t t1 = nanos_now();
    c_observed = (double)acc;
    return (double)(t1 - t0) / (double)iterations;
}

double c_pool_observed(void) { return c_observed; }
