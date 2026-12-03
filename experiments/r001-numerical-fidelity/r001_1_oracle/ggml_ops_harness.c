/* Independent pinned-GGML CPU operations harness for Experiment R001.1.
 * Linked only against build/pinned-llama-build/bin/libggml*.dylib.
 * Never linked into FORTHBrain.
 */
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *read_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)(sz > 0 ? sz : 1));
    if (!buf) { fprintf(stderr, "oom\n"); exit(2); }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read: %s\n", path);
        exit(2);
    }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static void write_all(const char *path, const void *buf, size_t sz) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    if (sz > 0 && fwrite(buf, 1, sz, f) != sz) {
        fprintf(stderr, "short write: %s\n", path);
        exit(2);
    }
    fclose(f);
}

static void run_graph_1t(struct ggml_cgraph *gf) {
    struct ggml_cplan cplan = ggml_graph_plan(gf, 1, NULL);
    if (cplan.work_size > 0) {
        cplan.work_data = (uint8_t *)malloc(cplan.work_size);
        if (!cplan.work_data) { fprintf(stderr, "oom work\n"); exit(2); }
    }
    ggml_graph_compute(gf, &cplan);
    free(cplan.work_data);
}

static int cmd_rmsnorm(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "rmsnorm x w out n eps fused(0|1)\n"); return 1; }
    size_t xsz, wsz;
    float *x = (float *)read_all(argv[1], &xsz);
    float *w = (float *)read_all(argv[2], &wsz);
    int64_t n = atoll(argv[4]);
    float eps = (float)atof(argv[5]);
    int fused = atoi(argv[6]);

    size_t mem = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params p = { .mem_size = mem, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(p);
    struct ggml_tensor *tx = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor *tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor *tn = ggml_rms_norm(ctx, tx, eps);
    struct ggml_tensor *ty = ggml_mul(ctx, tn, tw);
    if (!fused) {
        /* Force unfused by also marking tn as output or reading tn */
        ggml_set_output(tn);
    }
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);

    float *tn_buf = (float *)malloc((size_t)n * sizeof(float));
    float *ty_buf = (float *)malloc((size_t)n * sizeof(float));
    tx->data = x;
    tw->data = w;
    tn->data = tn_buf;
    ty->data = ty_buf;

    run_graph_1t(gf);
    write_all(argv[3], ty_buf, (size_t)n * sizeof(float));
    free(tn_buf); free(ty_buf); free(x); free(w);
    ggml_free(ctx);
    return 0;
}

static int cmd_quant_q8_0(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "quant_q8_0 x.f32 out.q8 n\n"); return 1; }
    size_t xsz;
    float *x = (float *)read_all(argv[1], &xsz);
    int64_t n = atoll(argv[3]);
    size_t q8_bytes = (size_t)(n / 32) * 34;
    void *q8 = malloc(q8_bytes);
    const struct ggml_type_traits_cpu *traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    traits->from_float(x, q8, n);
    write_all(argv[2], q8, q8_bytes);
    free(q8); free(x);
    return 0;
}

static int cmd_gemv_q8_0(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "gemv_q8_0 W.q8 x.f32 out.f32 M K repack(0|1)\n"); return 1; }
    size_t wsz, xsz;
    void *W = read_all(argv[1], &wsz);
    float *x = (float *)read_all(argv[2], &xsz);
    int64_t M = atoll(argv[4]);
    int64_t K = atoll(argv[5]);
    int use_repack = atoi(argv[6]);

    size_t mem = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params p = { .mem_size = mem, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(p);
    struct ggml_tensor *tw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, M);
    struct ggml_tensor *tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    struct ggml_tensor *ty = ggml_mul_mat(ctx, tw, tx);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);

    float *y = (float *)malloc((size_t)M * sizeof(float));
    ggml_backend_buffer_t rbuf = NULL;
    if (use_repack) {
        ggml_backend_reg_t reg = ggml_backend_cpu_reg();
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
        ggml_backend_dev_get_extra_bufts_t get_extra =
            (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        ggml_backend_buffer_type_t rbuft = NULL;
        if (get_extra) {
            ggml_backend_buffer_type_t *bufts = get_extra(dev);
            if (bufts && bufts[0]) rbuft = bufts[0];
        }
        if (rbuft) {
            rbuf = ggml_backend_buft_alloc_buffer(rbuft, ggml_nbytes(tw));
            ggml_backend_tensor_alloc(rbuf, tw, ggml_backend_buffer_get_base(rbuf));
            ggml_backend_tensor_set(tw, W, 0, wsz);
        } else {
            fprintf(stderr, "warning: repack buft unavailable, using unrepacked\n");
            tw->data = W;
        }
    } else {
        tw->data = W;
    }
    tx->data = x;
    ty->data = y;
    run_graph_1t(gf);
    write_all(argv[3], y, (size_t)M * sizeof(float));
    if (rbuf) ggml_backend_buffer_free(rbuf);
    free(y); free(W); free(x);
    ggml_free(ctx);
    return 0;
}

static int cmd_gemv_bf16(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "gemv_bf16 W.bf16 x.f32 out.f32 M K\n"); return 1; }
    size_t wsz, xsz;
    void *W = read_all(argv[1], &wsz);
    float *x = (float *)read_all(argv[2], &xsz);
    int64_t M = atoll(argv[4]);
    int64_t K = atoll(argv[5]);

    size_t mem = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params p = { .mem_size = mem, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(p);
    struct ggml_tensor *tw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
    struct ggml_tensor *tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    struct ggml_tensor *ty = ggml_mul_mat(ctx, tw, tx);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);

    float *y = (float *)malloc((size_t)M * sizeof(float));
    tw->data = W;
    tx->data = x;
    ty->data = y;
    run_graph_1t(gf);
    write_all(argv[3], y, (size_t)M * sizeof(float));
    free(y); free(W); free(x);
    ggml_free(ctx);
    return 0;
}

static int cmd_deltanet(int argc, char **argv) {
    if (argc != 12) {
        fprintf(stderr, "deltanet state_in q k v g beta out state_out n_v n_k s_k\n");
        return 1;
    }
    size_t sz;
    float *st_in = (float *)read_all(argv[1], &sz);
    float *q = (float *)read_all(argv[2], &sz);
    float *k = (float *)read_all(argv[3], &sz);
    float *v = (float *)read_all(argv[4], &sz);
    float *g = (float *)read_all(argv[5], &sz);
    float *beta = (float *)read_all(argv[6], &sz);
    int64_t n_v = atoll(argv[9]);
    int64_t n_k = atoll(argv[10]);
    int64_t s_k = atoll(argv[11]);

    size_t mem = ggml_tensor_overhead() * 24 + ggml_graph_overhead() + 65536;
    struct ggml_init_params p = { .mem_size = mem, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(p);

    struct ggml_tensor *tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s_k, n_k, 1, 1);
    struct ggml_tensor *tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s_k, n_k, 1, 1);
    struct ggml_tensor *tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s_k, n_v, 1, 1);
    struct ggml_tensor *tg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, n_v, 1, 1);
    struct ggml_tensor *tb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, n_v, 1, 1);
    struct ggml_tensor *ts = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s_k, s_k, n_v, 1);
    struct ggml_tensor *td = ggml_gated_delta_net(ctx, tq, tk, tv, tg, tb, ts, 1);

    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, td);

    size_t out_elems = (size_t)(s_k * n_v);
    size_t st_elems  = (size_t)(s_k * s_k * n_v);
    float *dst_buf = (float *)malloc((out_elems + st_elems) * sizeof(float));
    tq->data = q; tk->data = k; tv->data = v; tg->data = g; tb->data = beta; ts->data = st_in;
    td->data = dst_buf;

    run_graph_1t(gf);
    write_all(argv[7], dst_buf, out_elems * sizeof(float));
    write_all(argv[8], dst_buf + out_elems, st_elems * sizeof(float));

    free(dst_buf); free(st_in); free(q); free(k); free(v); free(g); free(beta);
    ggml_free(ctx);
    return 0;
}

static int cmd_gated_norm(int argc, char **argv) {
    if (argc != 8) { fprintf(stderr, "gated_norm o w z out n_v s_k eps\n"); return 1; }
    size_t sz;
    float *o = (float *)read_all(argv[1], &sz);
    float *w = (float *)read_all(argv[2], &sz);
    float *z = (float *)read_all(argv[3], &sz);
    int64_t n_v = atoll(argv[5]);
    int64_t s_k = atoll(argv[6]);
    float eps = (float)atof(argv[7]);

    size_t mem = ggml_tensor_overhead() * 24 + ggml_graph_overhead() + 65536;
    struct ggml_init_params p = { .mem_size = mem, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(p);

    struct ggml_tensor *to = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s_k, n_v);
    struct ggml_tensor *tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s_k);
    struct ggml_tensor *tz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s_k, n_v);

    struct ggml_tensor *tn = ggml_rms_norm(ctx, to, eps);
    struct ggml_tensor *tm = ggml_mul(ctx, tn, tw);
    struct ggml_tensor *ts = ggml_silu(ctx, tz);
    struct ggml_tensor *ty = ggml_mul(ctx, tm, ts);

    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);

    size_t tot = (size_t)(s_k * n_v);
    float *b_n = (float *)malloc(tot * sizeof(float));
    float *b_m = (float *)malloc(tot * sizeof(float));
    float *b_s = (float *)malloc(tot * sizeof(float));
    float *b_y = (float *)malloc(tot * sizeof(float));
    to->data = o; tw->data = w; tz->data = z;
    tn->data = b_n; tm->data = b_m; ts->data = b_s; ty->data = b_y;

    run_graph_1t(gf);
    write_all(argv[4], b_y, tot * sizeof(float));

    free(b_n); free(b_m); free(b_s); free(b_y); free(o); free(w); free(z);
    ggml_free(ctx);
    return 0;
}

static int cmd_swiglu(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "swiglu gate up out n\n"); return 1; }
    size_t sz;
    float *gate = (float *)read_all(argv[1], &sz);
    float *up = (float *)read_all(argv[2], &sz);
    int64_t n = atoll(argv[4]);

    size_t mem = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params p = { .mem_size = mem, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(p);

    struct ggml_tensor *tg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor *tu = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor *ty = ggml_swiglu_split(ctx, tg, tu);

    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);

    float *y = (float *)malloc((size_t)n * sizeof(float));
    tg->data = gate; tu->data = up; ty->data = y;

    run_graph_1t(gf);
    write_all(argv[3], y, (size_t)n * sizeof(float));
    free(y); free(gate); free(up);
    ggml_free(ctx);
    return 0;
}

static int cmd_dot_f32(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "dot_f32 x y out n\n"); return 1; }
    size_t sz;
    float *x = (float *)read_all(argv[1], &sz);
    float *y = (float *)read_all(argv[2], &sz);
    int64_t n = atoll(argv[4]);
    float res = 0.0f;
    const struct ggml_type_traits_cpu *traits = ggml_get_type_traits_cpu(GGML_TYPE_F32);
    traits->vec_dot((int)n, &res, 0, x, 0, y, 0, 1);
    write_all(argv[3], &res, sizeof(float));
    free(x); free(y);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <rmsnorm|quant_q8_0|gemv_q8_0|gemv_bf16|deltanet|gated_norm|swiglu|dot_f32> ...\n", argv[0]);
        return 1;
    }
    ggml_cpu_init();
    const char *cmd = argv[1];
    if (strcmp(cmd, "rmsnorm") == 0)     return cmd_rmsnorm(argc - 1, argv + 1);
    if (strcmp(cmd, "quant_q8_0") == 0)  return cmd_quant_q8_0(argc - 1, argv + 1);
    if (strcmp(cmd, "gemv_q8_0") == 0)   return cmd_gemv_q8_0(argc - 1, argv + 1);
    if (strcmp(cmd, "gemv_bf16") == 0)   return cmd_gemv_bf16(argc - 1, argv + 1);
    if (strcmp(cmd, "deltanet") == 0)    return cmd_deltanet(argc - 1, argv + 1);
    if (strcmp(cmd, "gated_norm") == 0)  return cmd_gated_norm(argc - 1, argv + 1);
    if (strcmp(cmd, "swiglu") == 0)      return cmd_swiglu(argc - 1, argv + 1);
    if (strcmp(cmd, "dot_f32") == 0)     return cmd_dot_f32(argc - 1, argv + 1);
    fprintf(stderr, "unknown cmd: %s\n", cmd);
    return 1;
}
