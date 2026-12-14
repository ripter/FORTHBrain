// FORTHBrain 011A — Bounded CPU-only pinned llama.cpp benchmark driver.
// Uses only public llama.h API of pinned revision fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3.
// Forces n_gpu_layers = 0 (CPU only), F32 KV cache, flash_attn disabled, greedy argmax.
//
// Usage:
//   llama-bench-011a <model.gguf> <n_ctx> <repack:0|1> <warmup:0|1> <reps> <nt1> [nt2 ...]

#include "llama.h"
#include "ggml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void quiet_log(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level; (void)text; (void)user_data;
}

static int argmax_f32(const float *x, int n) {
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > bv) {
            bv = x[i];
            best = i;
        }
    }
    return best;
}

static int decode_tokens(struct llama_context *ctx, const llama_token *toks, int pos0, int n, int logits_last) {
    struct llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = pos0 + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (logits_last && i == n - 1) ? 1 : 0;
    }
    int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static void run_prompt(
    struct llama_context *ctx, int n_vocab, int nt, int repack,
    const char *wname, const llama_token *prompt, int n_prompt, int max_new, int warmup, int reps
) {
    int total_iters = warmup + reps;
    for (int it = 0; it < total_iters; ++it) {
        int is_warmup = (it < warmup);
        int rep_idx = it - warmup;
        llama_memory_clear(llama_get_memory(ctx), true);

        uint64_t t_all0 = now_ns();
        if (decode_tokens(ctx, prompt, 0, n_prompt, 1) != 0) exit(1);
        uint64_t prefill_us = (now_ns() - t_all0) / 1000ULL;

        uint64_t t_dec0 = now_ns();
        uint64_t ts0 = now_ns();
        const float *l0 = llama_get_logits_ith(ctx, -1);
        llama_token tok = (llama_token)argmax_f32(l0, n_vocab);
        uint64_t sample0_us = (now_ns() - ts0) / 1000ULL;
        uint64_t ttft_us = prefill_us + sample0_us;

        llama_token gen[64];
        gen[0] = tok;
        int n_gen = 1;
        int n_past = n_prompt;
        int fwd_calls = 0;
        uint64_t decode_fwd_us = 0;
        uint64_t sample_total_us = sample0_us;
        const struct llama_vocab *vocab = llama_model_get_vocab(llama_get_model(ctx));

        for (int s = 0; s < max_new - 1; ++s) {
            if (llama_vocab_is_eog(vocab, tok)) break;
            uint64_t td0 = now_ns();
            if (decode_tokens(ctx, &tok, n_past, 1, 1) != 0) exit(1);
            uint64_t dfwd = (now_ns() - td0) / 1000ULL;
            decode_fwd_us += dfwd;
            fwd_calls++;

            uint64_t tsm0 = now_ns();
            const float *ls = llama_get_logits_ith(ctx, -1);
            tok = (llama_token)argmax_f32(ls, n_vocab);
            uint64_t sm = (now_ns() - tsm0) / 1000ULL;
            sample_total_us += sm;
            gen[n_gen++] = tok;
            n_past++;
        }
        uint64_t t_now = now_ns();
        uint64_t decode_us = (t_now - t_dec0) / 1000ULL;
        uint64_t total_us = (t_now - t_all0) / 1000ULL;

        if (!is_warmup) {
            printf("BENCH engine=llama_cpp repack=%d nt=%d prompt=%s rep=%d np=%d gen=%d fwd_calls=%d prefill_us=%llu ttft_us=%llu decode_fwd_us=%llu decode_us=%llu sample_us=%llu total_us=%llu ids=",
                   repack, nt, wname, rep_idx, n_prompt, n_gen, fwd_calls,
                   (unsigned long long)prefill_us,
                   (unsigned long long)ttft_us,
                   (unsigned long long)decode_fwd_us,
                   (unsigned long long)decode_us,
                   (unsigned long long)sample_total_us,
                   (unsigned long long)total_us);
            for (int i = 0; i < n_gen; ++i) printf("%s%d", i ? "," : "", gen[i]);
            printf("\n");
            fflush(stdout);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <model.gguf> <n_ctx> <repack:0|1> <warmup:0|1> <reps> <nt1> [nt2 ...]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    int n_ctx = atoi(argv[2]);
    int repack = atoi(argv[3]);
    int warmup = atoi(argv[4]);
    int reps = atoi(argv[5]);

    llama_log_set(quiet_log, NULL);
    llama_backend_init();

    uint64_t t_m0 = now_ns();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.use_extra_bufts = (repack != 0);
    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) return 1;
    uint64_t model_load_us = (now_ns() - t_m0) / 1000ULL;

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    uint64_t t_c0 = now_ns();
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = atoi(argv[6]);
    cparams.n_threads_batch = atoi(argv[6]);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 1;
    uint64_t ctx_init_us = (now_ns() - t_c0) / 1000ULL;

    printf("BENCH_LOAD engine=llama_cpp repack=%d ctx=%d n_batch=512 n_ubatch=512 vocab=%d model_load_us=%llu ctx_init_us=%llu total_load_us=%llu\n",
           repack, n_ctx, n_vocab,
           (unsigned long long)model_load_us,
           (unsigned long long)ctx_init_us,
           (unsigned long long)(model_load_us + ctx_init_us));
    fflush(stdout);

    const llama_token w3_prompt[55] = {
        248045,8678,198,18844,10926,9522,321,57879,13,248046,198,248045,846,198,814,20139,
        303,2250,2716,16916,3387,3069,41275,4779,32288,2485,82,211342,45157,3349,3992,1558,
        3817,9191,383,13540,11,321,30982,829,7320,494,3074,33686,16401,13,248046,198,248045,
        74455,198,248068,271,248069,271
    };

    const llama_token card_prompt[185] = {
        248045,8678,198,2523,513,215330,629,3536,11,35644,4830,2225,314,264,1496,32247,3775,
        39686,5551,7803,791,2320,383,279,17631,2948,3045,55893,13,15174,5353,25,16570,36165,
        15127,9976,11456,10573,40670,16713,11,91893,440,3498,19786,17872,11,23116,22561,8794,
        11,70676,10106,11,321,8619,8785,7515,13,19427,25,23443,9506,9006,5101,3294,43299,
        1021,1332,12050,61249,3799,974,279,3289,1371,8582,364,5600,2756,506,264,14084,13,25823,
        5426,25,6266,56959,2460,11,37027,14991,31591,28299,11,30982,23185,37780,494,17009,11,
        321,60445,13234,6925,1973,44574,6005,13,248046,198,248045,846,198,50,2337,11,279,55893,
        449,334,19786,18137,12431,23145,888,1518,37119,321,1330,78902,314,54908,15264,7515,
        13235,279,3063,329,91152,1518,279,29262,7629,303,13,42470,680,17377,579,22193,1716,
        11,279,220,19,23,20580,11269,63582,286,9412,11,321,279,59661,3019,364,31665,279,18137,
        2957,22437,4523,13,248046,198,248045,74455,198,248068,271,248069,271
    };

    for (int a = 6; a < argc; ++a) {
        int nt = atoi(argv[a]);
        llama_set_n_threads(ctx, nt, nt);
        run_prompt(ctx, n_vocab, nt, repack, "W3", w3_prompt, 55, 8, warmup, reps);
        run_prompt(ctx, n_vocab, nt, repack, "CARD", card_prompt, 185, 8, warmup, reps);
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("BENCH_RSS engine=llama_cpp repack=%d max_rss_bytes=%ld\n", repack, ru.ru_maxrss);
    fflush(stdout);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
