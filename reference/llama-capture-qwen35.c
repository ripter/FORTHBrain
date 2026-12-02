// Independent pinned llama.cpp intermediate activation capture for Qwen3.5 (qwen35)
// full-attention blocks (Experiment 009E).
//
// Uses llama.h's public cb_eval callback on the unmodified pinned libllama
// (fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3). Never linked into FORTHBrain and
// never used to implement a FORTHBrain numerical operation.
//
// Usage:
//   llama-capture-qwen35 <model.gguf> <out_dir> <pos0> <layer,layer,...> <tok0> [tok1 ...]
//
// Captures F32 tensors whose callback name ends in "-<layer>" for every requested
// layer, plus the hidden state entering the first requested layer.
#include "llama.h"
#include "ggml.h"

#include <stdio.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LAYERS 64

typedef struct {
    const char *out_dir;
    int layers[MAX_LAYERS];
    int n_layers;
    int captured;
} capture_ctx_t;

static int layer_of(const char *name) {
    const char *dash = strrchr(name, '-');
    if (!dash) return -1;
    char *end = NULL;
    long v = strtol(dash + 1, &end, 10);
    if (end == dash + 1 || (end && *end != '\0')) return -1;
    return (int)v;
}

static int wanted_layer(const capture_ctx_t *cc, int il) {
    for (int i = 0; i < cc->n_layers; ++i) if (cc->layers[i] == il) return 1;
    return 0;
}

static int should_capture(const capture_ctx_t *cc, const char *name) {
    if (!name || !name[0]) return 0;
    if (strcmp(name, "model.input_embed") == 0) return 1;
    if (strcmp(name, "result_norm") == 0) return 1;
    if (strcmp(name, "result_output") == 0) return 1;
    if (strcmp(name, "h_nextn") == 0) return 1;
    int il = layer_of(name);
    if (il < 0) return 0;
    if (wanted_layer(cc, il)) return 1;
    // hidden state entering a requested layer = l_out of the previous layer
    if (strncmp(name, "l_out-", 6) == 0 && wanted_layer(cc, il + 1)) return 1;
    return 0;
}

static bool eval_cb(struct ggml_tensor *t, bool ask, void *user_data) {
    capture_ctx_t *cc = (capture_ctx_t *)user_data;
    if (ask) return should_capture(cc, t->name) != 0;
    if (t->type != GGML_TYPE_F32) return true;
    size_t nbytes = ggml_nbytes(t);
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.bin", cc->out_dir, t->name);
    // Disambiguate repeated callback names by writing the later occurrence with a suffix.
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
        printf("CAPTURED %s dims=[%lld,%lld,%lld,%lld] bytes=%zu\n",
               t->name, (long long)t->ne[0], (long long)t->ne[1],
               (long long)t->ne[2], (long long)t->ne[3], nbytes);
        cc->captured++;
    }
    free(buf);
    return true;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <model.gguf> <out_dir> <pos0> <layer,layer,...> <tok0> [tok1 ...]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *out_dir = argv[2];
    int pos0 = atoi(argv[3]);
    const int step_mode = getenv("LLAMA_CAP_STEP") && atoi(getenv("LLAMA_CAP_STEP")) != 0;
    capture_ctx_t cc = { .out_dir = out_dir, .n_layers = 0, .captured = 0 };
    {
        char *spec = strdup(argv[4]);
        char *save = NULL;
        for (char *tok = strtok_r(spec, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
            if (cc.n_layers >= MAX_LAYERS) { fprintf(stderr, "too many layers\n"); return 2; }
            cc.layers[cc.n_layers++] = atoi(tok);
        }
        free(spec);
    }
    int n_tok = argc - 5;
    llama_token *toks = (llama_token *)malloc((size_t)n_tok * sizeof(llama_token));
    for (int i = 0; i < n_tok; ++i) toks[i] = (llama_token)atoi(argv[5 + i]);

    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // strictly CPU-only

    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model %s\n", model_path);
        return 1;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = step_mode ? 1 : n_tok;
    cparams.n_ubatch = step_mode ? 1 : n_tok;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.cb_eval = eval_cb;
    cparams.cb_eval_user_data = &cc;

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    // Optional explicit absolute positions for gapped-position validation.
    int explicit_pos[4096];
    int n_explicit = 0;
    {
        const char *ps = getenv("LLAMA_CAP_POSITIONS");
        if (ps && *ps) {
            char *spec = strdup(ps);
            char *save = NULL;
            for (char *tok = strtok_r(spec, ",", &save); tok && n_explicit < 4096; tok = strtok_r(NULL, ",", &save)) {
                explicit_pos[n_explicit++] = atoi(tok);
            }
            free(spec);
        }
    }

    int rc = 0;
    if (!step_mode) {
        struct llama_batch batch = llama_batch_init(n_tok, 0, 1);
        batch.n_tokens = n_tok;
        for (int i = 0; i < n_tok; ++i) {
            batch.token[i] = toks[i];
            batch.pos[i] = (i < n_explicit) ? explicit_pos[i] : pos0 + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        printf("DECODE_RC=%d CAPTURED_TOTAL=%d N_TOK=%d POS0=%d\n", rc, cc.captured, n_tok, pos0);
    } else {
        char step_dir[1024];
        for (int i = 0; i < n_tok && rc == 0; ++i) {
            snprintf(step_dir, sizeof(step_dir), "%s/t%d", out_dir, i);
            mkdir(step_dir, 0777);
            cc.out_dir = step_dir;
            struct llama_batch batch = llama_batch_init(1, 0, 1);
            batch.n_tokens = 1;
            batch.token[0] = toks[i];
            batch.pos[0] = (i < n_explicit) ? explicit_pos[i] : pos0 + i;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            printf("STEP %d RC=%d CAPTURED=%d\n", i, rc, cc.captured);
        }
        printf("DECODE_RC=%d CAPTURED_TOTAL=%d N_TOK=%d POS0=%d STEP=1\n", rc, cc.captured, n_tok, pos0);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    free(toks);
    return rc == 0 ? 0 : 1;
}
