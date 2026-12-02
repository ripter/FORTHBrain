// Independent pinned llama.cpp CPU benchmark reference for Experiment 009H.
// Uses only public llama.h API of pinned revision fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3.
// Never linked into FORTHBrain.
//
// Usage:
//   llama-bench-qwen35 <model.gguf> <n_threads> <n_ctx> <reps>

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

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <model.gguf> <n_threads> <n_ctx> <reps>\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    int n_threads = atoi(argv[2]);
    int n_ctx = atoi(argv[3]);
    int reps = atoi(argv[4]);

    llama_log_set(NULL, NULL);
    llama_backend_init();

    uint64_t t_load0 = now_ns();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)n_ctx;
    cparams.n_ubatch = (uint32_t)n_ctx;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to init context\n");
        llama_model_free(model);
        return 1;
    }
    uint64_t load_us = (now_ns() - t_load0) / 1000ULL;

    const llama_token single_tok = 760;
    const llama_token prompt[13] = {
        248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
    };
    const int n_prompt = 13;
    const int max_new = 6;

    // Warmup
    llama_memory_clear(llama_get_memory(ctx), true);
    if (decode_tokens(ctx, &single_tok, 0, 1, 1) != 0) return 1;

    printf("LOAD_US=%llu THREADS=%d CTX=%d VOCAB=%d\n",
           (unsigned long long)load_us, n_threads, n_ctx, n_vocab);

    // 1. Single-token latency (with logits vs without logits)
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
        printf("SINGLE_REP=%d TRUNK_US=%llu FULL_US=%llu TOP1=%d\n",
               r, (unsigned long long)trunk_us, (unsigned long long)full_us, top1);
    }

    // 2. Chat prompt prefill (batch vs sequential 1-by-1) + 6 greedy decode steps
    for (int mode = 0; mode < 2; ++mode) {
        const char *mname = (mode == 0) ? "batch_prefill" : "seq_prefill";
        for (int r = 0; r < reps; ++r) {
            llama_memory_clear(llama_get_memory(ctx), true);
            uint64_t t_all0 = now_ns();
            if (mode == 0) {
                if (decode_tokens(ctx, prompt, 0, n_prompt, 1) != 0) return 1;
            } else {
                for (int i = 0; i < n_prompt; ++i) {
                    if (decode_tokens(ctx, &prompt[i], i, 1, (i == n_prompt - 1) ? 1 : 0) != 0) return 1;
                }
            }
            uint64_t prefill_us = (now_ns() - t_all0) / 1000ULL;

            uint64_t ts0 = now_ns();
            const float *l0 = llama_get_logits_ith(ctx, -1);
            llama_token tok = (llama_token)argmax_f32(l0, n_vocab);
            uint64_t sample0_us = (now_ns() - ts0) / 1000ULL;
            uint64_t ttft_us = prefill_us + sample0_us;

            llama_token gen[6];
            uint64_t step_us[5];
            gen[0] = tok;
            int n_past = n_prompt;
            uint64_t decode_fwd_us = 0;
            uint64_t sample_total_us = sample0_us;

            for (int s = 0; s < max_new - 1; ++s) {
                uint64_t td0 = now_ns();
                if (decode_tokens(ctx, &tok, n_past, 1, 1) != 0) return 1;
                uint64_t dfwd = (now_ns() - td0) / 1000ULL;
                decode_fwd_us += dfwd;

                uint64_t tsm0 = now_ns();
                const float *ls = llama_get_logits_ith(ctx, -1);
                tok = (llama_token)argmax_f32(ls, n_vocab);
                uint64_t sm = (now_ns() - tsm0) / 1000ULL;
                sample_total_us += sm;
                step_us[s] = dfwd + sm;
                gen[s + 1] = tok;
                n_past++;
            }
            uint64_t total_us = (now_ns() - t_all0) / 1000ULL;
            printf("GEN_MODE=%s REP=%d PREFILL_US=%llu TTFT_US=%llu DECODE5_FWD_US=%llu SAMPLE6_US=%llu TOTAL6_US=%llu STEPS_US=%llu,%llu,%llu,%llu,%llu TOKENS=%d,%d,%d,%d,%d,%d\n",
                   mname, r,
                   (unsigned long long)prefill_us,
                   (unsigned long long)ttft_us,
                   (unsigned long long)decode_fwd_us,
                   (unsigned long long)sample_total_us,
                   (unsigned long long)total_us,
                   (unsigned long long)step_us[0],
                   (unsigned long long)step_us[1],
                   (unsigned long long)step_us[2],
                   (unsigned long long)step_us[3],
                   (unsigned long long)step_us[4],
                   gen[0], gen[1], gen[2], gen[3], gen[4], gen[5]);
        }
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("MAX_RSS_BYTES=%ld\n", ru.ru_maxrss);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
