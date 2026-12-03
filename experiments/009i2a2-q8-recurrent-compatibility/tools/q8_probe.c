#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>

static void *read_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { exit(2); }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static void write_all(const char *path, const void *buf, size_t sz) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    if (fwrite(buf, 1, sz, f) != sz) { exit(2); }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s W.q8 M K x.f32 out_q8.bin out_y.f32\n", argv[0]);
        return 1;
    }
    ggml_cpu_init();
    size_t M = (size_t)atoll(argv[2]);
    size_t K = (size_t)atoll(argv[3]);
    size_t wsz, xsz;
    void *W = read_all(argv[1], &wsz);
    float *x = (float *)read_all(argv[4], &xsz);
    size_t q8_bytes = (K / 32) * 34;
    void *xq8 = malloc(q8_bytes);
    const struct ggml_type_traits_cpu *traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    traits->from_float(x, xq8, (int64_t)K);
    write_all(argv[5], xq8, q8_bytes);

    size_t mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    struct ggml_init_params params = { .mem_size = mem_size, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(params);
    struct ggml_tensor *t_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, (int64_t)K, (int64_t)M);
    struct ggml_tensor *t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)K, 1);
    struct ggml_tensor *t_y = ggml_mul_mat(ctx, t_w, t_x);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_y);
    struct ggml_cplan cplan = ggml_graph_plan(gf, 1, NULL);
    if (cplan.work_size > 0) cplan.work_data = (uint8_t *)malloc(cplan.work_size);
    float *y = (float *)malloc(M * sizeof(float));
    t_w->data = W;
    t_x->data = x;
    t_y->data = y;
    ggml_graph_compute(gf, &cplan);
    write_all(argv[6], y, M * sizeof(float));
    return 0;
}
