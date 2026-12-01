// Independent pinned llama.cpp full-model capture & tokenization tool for Experiment 007.
// Uses llama.h's public API and cb_eval callback on unmodified pinned libllama.dylib (fe14cad5).
// Never called to implement any FORTHBrain numerical operation.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const char *out_dir;
    int captured;
} capture_ctx_t;

static int should_capture(const char *name) {
    if (!name || !name[0]) return 0;
    if (strcmp(name, "embd") == 0) return 1;
    if (strcmp(name, "result_norm") == 0) return 1;
    if (strcmp(name, "result_output") == 0) return 1;
    if (strncmp(name, "l_out-", 6) == 0) return 1;
    if (strncmp(name, "attn_norm-", 10) == 0) return 1;
    return 0;
}

static bool eval_cb(struct ggml_tensor *t, bool ask, void *user_data) {
    capture_ctx_t *cc = (capture_ctx_t *)user_data;
    if (ask) {
        return should_capture(t->name);
    }
    if (t->type != GGML_TYPE_F32) return true;
    size_t nbytes = ggml_nbytes(t);
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", cc->out_dir, t->name);
    void *buf = malloc(nbytes);
    if (!buf) return false;
    ggml_backend_tensor_get(t, buf, 0, nbytes);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(buf, 1, nbytes, f);
        fclose(f);
        cc->captured++;
    }
    free(buf);
    return true;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int do_tokenize(const char *model_path, const char *text) {
    llama_backend_init();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model vocab: %s\n", model_path);
        return 1;
    }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    llama_token toks[256];
    int n = llama_tokenize(vocab, text, (int)strlen(text), toks, 256, false, true);
    if (n < 0) {
        fprintf(stderr, "Tokenization failed (%d)\n", n);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    printf("N_TOKENS=%d\n", n);
    printf("IDS=");
    for (int i = 0; i < n; ++i) {
        printf("%s%d", i ? "," : "", (int)toks[i]);
    }
    printf("\n");
    for (int i = 0; i < n; ++i) {
        char piece[128];
        int plen = llama_token_to_piece(vocab, toks[i], piece, (int)sizeof(piece) - 1, 0, true);
        if (plen < 0) plen = 0;
        piece[plen] = '\0';
        printf("TOK[%d]=%d PIECE=[%s]\n", i, (int)toks[i], piece);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--tokenize") == 0) {
        return do_tokenize(argv[2], argv[3]);
    }
    if (argc < 6) {
        fprintf(stderr,
                "Usage:\n"
                "  %s --tokenize <model.gguf> <text>\n"
                "  %s <model.gguf> <out_dir_or_-> <all_logits:0|1> <n_threads> <tok0> [tok1 ...]\n",
                argv[0], argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *out_dir = argv[2];
    int all_logits = atoi(argv[3]);
    int n_threads = atoi(argv[4]);
    int n_tok = argc - 5;
    int do_capture = (strcmp(out_dir, "-") != 0);

    llama_token *toks = (llama_token *)malloc((size_t)n_tok * sizeof(llama_token));
    for (int i = 0; i < n_tok; ++i) toks[i] = (llama_token)atoi(argv[5 + i]);

    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model %s\n", model_path);
        free(toks);
        return 1;
    }

    capture_ctx_t cc = { .out_dir = out_dir, .captured = 0 };
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = n_tok;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    if (do_capture) {
        cparams.cb_eval = eval_cb;
        cparams.cb_eval_user_data = &cc;
    }

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to init context\n");
        llama_model_free(model);
        free(toks);
        return 1;
    }

    struct llama_batch batch = llama_batch_init(n_tok, 0, 1);
    batch.n_tokens = n_tok;
    for (int i = 0; i < n_tok; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (all_logits || i == n_tok - 1) ? 1 : 0;
    }

    double t0 = now_us();
    int rc = llama_decode(ctx, batch);
    double dt_us = now_us() - t0;

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    if (rc == 0) {
        float *last_logits = llama_get_logits_ith(ctx, n_tok - 1);
        int top_idx[10];
        float top_val[10];
        for (int k = 0; k < 10; ++k) { top_idx[k] = -1; top_val[k] = -1e30f; }
        for (int v = 0; v < n_vocab; ++v) {
            float val = last_logits[v];
            if (val > top_val[9]) {
                int p = 9;
                while (p > 0 && val > top_val[p - 1]) {
                    top_val[p] = top_val[p - 1];
                    top_idx[p] = top_idx[p - 1];
                    p--;
                }
                top_val[p] = val;
                top_idx[p] = v;
            }
        }
        printf("DECODE_RC=0 N_TOK=%d N_VOCAB=%d ALL_LOGITS=%d THREADS=%d DECODE_US=%.2f CAPTURED=%d\n",
               n_tok, n_vocab, all_logits, n_threads, dt_us, cc.captured);
        for (int k = 0; k < 10; ++k) {
            char piece[128];
            int plen = llama_token_to_piece(vocab, top_idx[k], piece, (int)sizeof(piece) - 1, 0, true);
            if (plen < 0) plen = 0;
            piece[plen] = '\0';
            printf("TOP[%d] id=%d logit=%.6f piece=[%s]\n", k, top_idx[k], top_val[k], piece);
        }
    } else {
        printf("DECODE_RC=%d\n", rc);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    free(toks);
    return rc == 0 ? 0 : 1;
}
