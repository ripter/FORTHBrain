// Independent pinned llama.cpp CPU benchmark reference for Experiment 009I.4A.
// Uses only public llama.h API of pinned revision fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3.
// Lives in ignored build/009i4a/; never linked into FORTHBrain.
//
// Usage:
//   llama-bench-all <model.gguf> <n_ctx> <use_repack:0|1> <run_w3:0|1> <nt1> [nt2 ...]

#include "llama.h"
#include "ggml.h"

#include <math.h>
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

static void run_prompt_workload(
    struct llama_context *ctx, int n_vocab, int nt, int repack,
    const char *wname, const llama_token *prompt, int n_prompt, int max_new, int reps
) {
    for (int mode = 0; mode < 2; ++mode) {
        const char *mname = (mode == 0) ? "batch_prefill" : "seq_prefill";
        for (int r = 0; r < reps; ++r) {
            llama_memory_clear(llama_get_memory(ctx), true);
            uint64_t t_all0 = now_ns();
            if (mode == 0) {
                if (decode_tokens(ctx, prompt, 0, n_prompt, 1) != 0) exit(1);
            } else {
                for (int i = 0; i < n_prompt; ++i) {
                    if (decode_tokens(ctx, &prompt[i], i, 1, (i == n_prompt - 1) ? 1 : 0) != 0) exit(1);
                }
            }
            uint64_t prefill_us = (now_ns() - t_all0) / 1000ULL;

            uint64_t ts0 = now_ns();
            const float *l0 = llama_get_logits_ith(ctx, -1);
            llama_token tok = (llama_token)argmax_f32(l0, n_vocab);
            uint64_t sample0_us = (now_ns() - ts0) / 1000ULL;
            uint64_t ttft_us = prefill_us + sample0_us;

            llama_token gen[32];
            gen[0] = tok;
            int n_gen = 1;
            int n_past = n_prompt;
            uint64_t decode_fwd_us = 0;
            uint64_t sample_total_us = sample0_us;
            const struct llama_vocab *vocab = llama_model_get_vocab(llama_get_model(ctx));

            for (int s = 0; s < max_new - 1; ++s) {
                if (llama_vocab_is_eog(vocab, tok)) break;
                uint64_t td0 = now_ns();
                if (decode_tokens(ctx, &tok, n_past, 1, 1) != 0) exit(1);
                uint64_t dfwd = (now_ns() - td0) / 1000ULL;
                decode_fwd_us += dfwd;

                uint64_t tsm0 = now_ns();
                const float *ls = llama_get_logits_ith(ctx, -1);
                tok = (llama_token)argmax_f32(ls, n_vocab);
                uint64_t sm = (now_ns() - tsm0) / 1000ULL;
                sample_total_us += sm;
                gen[n_gen++] = tok;
                n_past++;
            }
            uint64_t total_us = (now_ns() - t_all0) / 1000ULL;
            printf("LLAMA_GEN work=%s mode=%s repack=%d nt=%d rep=%d prompt=%d gen=%d fwd_calls=%d prefill_us=%llu ttft_us=%llu decode_fwd_us=%llu sample_us=%llu total_us=%llu ids=",
                   wname, mname, repack, nt, r, n_prompt, n_gen, n_gen - 1,
                   (unsigned long long)prefill_us,
                   (unsigned long long)ttft_us,
                   (unsigned long long)decode_fwd_us,
                   (unsigned long long)sample_total_us,
                   (unsigned long long)total_us);
            for (int i = 0; i < n_gen; ++i) printf("%s%d", i ? "," : "", gen[i]);
            printf("\n");
            fflush(stdout);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <model.gguf> <n_ctx> <repack:0|1> <run_w3:0|1> <nt1> [nt2 ...]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    int n_ctx = atoi(argv[2]);
    int repack = atoi(argv[3]);
    int run_w3 = atoi(argv[4]);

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
    cparams.n_batch = (uint32_t)n_ctx;
    cparams.n_ubatch = (uint32_t)n_ctx;
    cparams.n_threads = atoi(argv[5]);
    cparams.n_threads_batch = atoi(argv[5]);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 1;
    uint64_t ctx_init_us = (now_ns() - t_c0) / 1000ULL;

    printf("LLAMA_LOAD repack=%d ctx=%d vocab=%d model_load_us=%llu ctx_init_us=%llu total_load_us=%llu\n",
           repack, n_ctx, n_vocab,
           (unsigned long long)model_load_us,
           (unsigned long long)ctx_init_us,
           (unsigned long long)(model_load_us + ctx_init_us));
    fflush(stdout);

    const llama_token single_tok = 760;
    const llama_token w2_prompt[13] = {
        248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
    };
    const llama_token w3_prompt[55] = {
        248045,8678,198,18844,10926,9522,321,57879,13,248046,198,248045,846,198,814,20139,
        303,2250,2716,16916,3387,3069,41275,4779,32288,2485,82,211342,45157,3349,3992,1558,
        3817,9191,383,13540,11,321,30982,829,7320,494,3074,33686,16401,13,248046,198,248045,
        74455,198,248068,271,248069,271
    };

    // Warmup once
    llama_set_n_threads(ctx, 8, 8);
    llama_memory_clear(llama_get_memory(ctx), true);
    if (decode_tokens(ctx, &single_tok, 0, 1, 1) != 0) return 1;

    for (int a = 5; a < argc; ++a) {
        int nt = atoi(argv[a]);
        int reps = (nt == 1) ? 2 : 3;
        llama_set_n_threads(ctx, nt, nt);

        for (int r = 0; r < reps; ++r) {
            llama_memory_clear(llama_get_memory(ctx), true);
            uint64_t t0 = now_ns();
            if (decode_tokens(ctx, &single_tok, 0, 1, 0) != 0) return 1;
            uint64_t trunk_us = (now_ns() - t0) / 1000ULL;

            llama_memory_clear(llama_get_memory(ctx), true);
            uint64_t t1 = now_ns();
            if (decode_tokens(ctx, &single_tok, 0, 1, 1) != 0) return 1;
            const float *l = llama_get_logits_ith(ctx, -1);
            int top1 = argmax_f32(l, n_vocab);
            uint64_t full_us = (now_ns() - t1) / 1000ULL;
            printf("LLAMA_W1 repack=%d nt=%d rep=%d trunk_us=%llu full_us=%llu top1=%d\n",
                   repack, nt, r, (unsigned long long)trunk_us, (unsigned long long)full_us, top1);
            fflush(stdout);
        }

        run_prompt_workload(ctx, n_vocab, nt, repack, "W2", w2_prompt, 13, 16, reps);
        if (run_w3 && (nt == 1 || nt == 6 || nt == 8 || nt == 10)) {
            run_prompt_workload(ctx, n_vocab, nt, repack, "W3", w3_prompt, 55, 8, 2);
        }
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("LLAMA_RSS repack=%d max_rss_bytes=%ld\n", repack, ru.ru_maxrss);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
