// Independent pinned llama.cpp intermediate activation capture tool for Experiment 006.
// Uses llama.h's public cb_eval callback on unmodified pinned libllama.dylib (fe14cad5).
// Never called to implement any FORTHBrain numerical operation.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *out_dir;
    int captured;
} capture_ctx_t;

static int should_capture(const char *name) {
    if (!name || !name[0]) return 0;
    const char *wanted[] = {
        "embd",
        "attn_norm-0", "Qcur-0", "Kcur-0", "Vcur-0", "attn_out-0", "ffn_inp-0", "ffn_norm-0", "ffn_out-0", "l_out-0",
        "l_out-14",
        "attn_norm-15", "Qcur-15", "Kcur-15", "Vcur-15", "attn_out-15", "ffn_inp-15", "ffn_norm-15", "ffn_out-15", "l_out-15",
        "l_out-28",
        "attn_norm-29", "Qcur-29", "Kcur-29", "Vcur-29", "attn_out-29", "ffn_inp-29", "ffn_norm-29", "ffn_out-29", "l_out-29",
        NULL
    };
    for (int i = 0; wanted[i]; ++i) {
        if (strcmp(name, wanted[i]) == 0) return 1;
    }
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
    // Disambiguate duplicate names like ffn_out-0 (called before & after residual add in llama.cpp!)
    snprintf(path, sizeof(path), "%s/%s.bin", cc->out_dir, t->name);
    FILE *probe = fopen(path, "rb");
    if (probe) {
        fclose(probe);
        snprintf(path, sizeof(path), "%s/%s_post.bin", cc->out_dir, t->name);
    }
    void *buf = malloc(nbytes);
    if (!buf) return false;
    ggml_backend_tensor_get(t, buf, 0, nbytes);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(buf, 1, nbytes, f);
        fclose(f);
        printf("CAPTURED %s dims=[%lld,%lld,%lld,%lld] bytes=%zu file=%s\n",
               t->name, (long long)t->ne[0], (long long)t->ne[1],
               (long long)t->ne[2], (long long)t->ne[3], nbytes, path);
        cc->captured++;
    }
    free(buf);
    return true;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <model.gguf> <out_dir> <tok0> [tok1 ...]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *out_dir = argv[2];
    int n_tok = argc - 3;
    llama_token *toks = (llama_token *)malloc((size_t)n_tok * sizeof(llama_token));
    for (int i = 0; i < n_tok; ++i) toks[i] = (llama_token)atoi(argv[3 + i]);

    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // strictly CPU-only

    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model %s\n", model_path);
        return 1;
    }

    capture_ctx_t cc = { .out_dir = out_dir, .captured = 0 };
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = n_tok;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;  // standard causal reference attention
    cparams.type_k = GGML_TYPE_F32;  // apples-to-apples FP32 attention (no F16 KV truncation)
    cparams.type_v = GGML_TYPE_F32;
    cparams.cb_eval = eval_cb;
    cparams.cb_eval_user_data = &cc;

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    struct llama_batch batch = llama_batch_init(n_tok, 0, 1);
    batch.n_tokens = n_tok;
    for (int i = 0; i < n_tok; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;  // keep all tokens through final layer blk.29
    }
    int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    printf("DECODE_RC=%d CAPTURED_TOTAL=%d\n", rc, cc.captured);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    free(toks);
    return rc == 0 ? 0 : 1;
}
