// Independent pinned llama.cpp greedy-generation / teacher-forced reference for
// Qwen3.5-0.8B (Experiment 009G.3).
//
// Uses only the public llama.h API of the unmodified pinned revision
// fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3. Never linked into FORTHBrain and
// never used to implement a FORTHBrain numerical operation.
//
// All modes take explicit token IDs so FORTHBrain and llama.cpp consume
// identical input buffers. No chat template or tokenizer reformatting is applied
// on the llama side.
//
// Usage:
//   llama-generate-qwen35 <model.gguf> tokenize <text>
//   llama-generate-qwen35 <model.gguf> greedy <max_new> <tok0> [tok1 ...]
//   llama-generate-qwen35 <model.gguf> forced <out.bin|-> <tok0> [tok1 ...]
//
// greedy: decodes the prompt as one batch, then emits up to <max_new> greedily
//         selected tokens one decode step at a time. An EOG token is recorded and
//         stops the loop, matching FORTHBrain's accounting.
// forced: decodes the whole sequence and prints the top-1 token and margin at
//         every position; writes F32 logits [n_tokens, n_vocab] when out.bin is
//         not "-".
// LLAMA_GEN_STEP=1 decodes prompt/forced tokens individually at explicit
// positions. LLAMA_GEN_LOGITS=<path> saves the greedy sampling rows as F32.
//
// Execution settings match the FORTHBrain portable acceptance configuration:
// CPU only, one thread, no flash attention, F32 K/V cache, batch = sequence.
#include "llama.h"
#include "ggml.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct llama_model *g_model = NULL;
static struct llama_context *g_ctx = NULL;
static const struct llama_vocab *g_vocab = NULL;
static int g_n_vocab = 0;

static int load_model(const char *path, int n_ctx, int n_batch) {
    llama_backend_init();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(path, mparams);
    if (!g_model) {
        fprintf(stderr, "failed to load model %s\n", path);
        return 0;
    }
    g_vocab = llama_model_get_vocab(g_model);
    g_n_vocab = llama_vocab_n_tokens(g_vocab);
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = (uint32_t) n_batch;
    cparams.n_ubatch = (uint32_t) n_batch;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        fprintf(stderr, "failed to init context\n");
        return 0;
    }
    printf("VOCAB=%d\n", g_n_vocab);
    return 1;
}

static void cleanup(void) {
    if (g_ctx) llama_free(g_ctx);
    if (g_model) llama_model_free(g_model);
    llama_backend_free();
}

static int decode_batch(const llama_token *tok, const int *pos, int n, int logits_all) {
    struct llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i] = tok[i];
        batch.pos[i] = pos ? pos[i] : i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = logits_all ? 1 : (i == n - 1 ? 1 : 0);
    }
    int rc = llama_decode(g_ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static int argmax_logits(const float *l, int n, float *top, float *second) {
    int best = 0;
    float bv = -INFINITY, sv = -INFINITY;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(l[i])) continue;
        if (l[i] > bv) {
            sv = bv;
            bv = l[i];
            best = i;
        } else if (l[i] > sv) {
            sv = l[i];
        }
    }
    if (top) *top = bv;
    if (second) *second = sv;
    return best;
}

static void print_piece(llama_token t) {
    char buf[512];
    int n = llama_token_to_piece(g_vocab, t, buf, sizeof(buf), 0, true);
    if (n < 0) n = 0;
    printf("PIECE_HEX=");
    for (int i = 0; i < n; ++i) printf("%02x", (unsigned char) buf[i]);
    printf("\nPIECE=");
    for (int i = 0; i < n; ++i) {
        unsigned char c = (unsigned char) buf[i];
        if (c >= 32 && c < 127 && c != '\\') putchar(c);
        else printf("\\x%02x", c);
    }
    putchar('\n');
}

static int mode_tokenize(const char *text) {
    int cap = (int) strlen(text) + 16;
    llama_token *toks = malloc((size_t) cap * sizeof(llama_token));
    int n = llama_tokenize(g_vocab, text, (int32_t) strlen(text), toks, cap, false, true);
    if (n < 0) {
        fprintf(stderr, "tokenize failed %d\n", n);
        free(toks);
        return 1;
    }
    printf("TOKENS=%d\nIDS=", n);
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", toks[i]);
    printf("\n");
    free(toks);
    return 0;
}

static int mode_greedy(int max_new, int argc, char **argv, int step) {
    int n_prompt = argc;
    if (n_prompt < 1) {
        fprintf(stderr, "greedy needs at least one prompt token\n");
        return 2;
    }
    llama_token *prompt = malloc((size_t) n_prompt * sizeof(llama_token));
    llama_token *gen = malloc((size_t) (max_new > 0 ? max_new : 1) * sizeof(llama_token));
    for (int i = 0; i < n_prompt; ++i) prompt[i] = (llama_token) atoi(argv[i]);
    int rc = 0;
    if (step) {
        for (int pos = 0; pos < n_prompt; ++pos) {
            rc = decode_batch(prompt + pos, &pos, 1, 0);
            if (rc) break;
        }
    } else {
        rc = decode_batch(prompt, NULL, n_prompt, 0);
    }
    if (rc) {
        fprintf(stderr, "prompt decode failed\n");
        free(prompt);
        free(gen);
        return 1;
    }
    const char *logits_path = getenv("LLAMA_GEN_LOGITS");
    FILE *logits = NULL;
    if (logits_path && !(logits = fopen(logits_path, "wb"))) {
        perror(logits_path);
        free(prompt);
        free(gen);
        return 1;
    }
    int n_past = n_prompt;
    int n_gen = 0;
    int tok = 0, eog = 0;
    for (int i = 0; i < max_new; ++i) {
        const float *l = llama_get_logits_ith(g_ctx, -1);
        if (logits && fwrite(l, sizeof(float), (size_t) g_n_vocab, logits) != (size_t) g_n_vocab) {
            perror(logits_path);
            rc = 1;
            break;
        }
        float top, second;
        tok = argmax_logits(l, g_n_vocab, &top, &second);
        eog = llama_vocab_is_eog(g_vocab, tok) ? 1 : 0;
        gen[n_gen++] = tok;
        printf("GEN_INDEX=%d TOKEN=%d EOG=%d LOGIT=%.9g MARGIN=%.9g\n",
               i, tok, eog, top, top - second);
        print_piece(tok);
        if (eog) break;
        if (i + 1 == max_new) break;
        int pos = n_past;
        if (decode_batch(&tok, &pos, 1, 0) != 0) {
            fprintf(stderr, "decode failed at generation step %d\n", i);
            rc = 1;
            break;
        }
        n_past++;
    }
    printf("GEN_TOKENS=");
    for (int i = 0; i < n_gen; ++i) printf("%s%d", i ? "," : "", gen[i]);
    printf("\nGEN_COUNT=%d\n", n_gen);
    if (logits && fclose(logits) != 0) {
        perror(logits_path);
        rc = 1;
    }
    free(prompt);
    free(gen);
    return rc;
}

static int mode_forced(const char *out_path, int argc, char **argv, int step) {
    int n = argc;
    if (n < 1) {
        fprintf(stderr, "forced needs at least one token\n");
        return 2;
    }
    llama_token *tok = malloc((size_t) n * sizeof(llama_token));
    for (int i = 0; i < n; ++i) tok[i] = (llama_token) atoi(argv[i]);
    if (!step && decode_batch(tok, NULL, n, 1) != 0) {
        fprintf(stderr, "forced decode failed\n");
        free(tok);
        return 1;
    }
    float *all = malloc((size_t) n * (size_t) g_n_vocab * sizeof(float));
    for (int i = 0; i < n; ++i) {
        if (step && decode_batch(tok + i, &i, 1, 1) != 0) {
            fprintf(stderr, "forced decode failed at position %d\n", i);
            free(all);
            free(tok);
            return 1;
        }
        const float *l = llama_get_logits_ith(g_ctx, step ? -1 : i);
        float top, second;
        int best = argmax_logits(l, g_n_vocab, &top, &second);
        printf("POS=%d TOP1=%d LOGIT=%.9g MARGIN=%.9g\n", i, best, top, top - second);
        memcpy(all + (size_t) i * g_n_vocab, l, (size_t) g_n_vocab * sizeof(float));
    }
    if (strcmp(out_path, "-") != 0) {
        FILE *f = fopen(out_path, "wb");
        if (!f) {
            fprintf(stderr, "cannot open %s\n", out_path);
            free(all);
            free(tok);
            return 1;
        }
        fwrite(all, sizeof(float), (size_t) n * g_n_vocab, f);
        fclose(f);
        printf("LOGITS_FILE=%s BYTES=%zu\n", out_path,
               (size_t) n * g_n_vocab * sizeof(float));
    }
    free(all);
    free(tok);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <model.gguf> tokenize <text>\n"
                "       %s <model.gguf> greedy <max_new> <tok0> [tok1 ...]\n"
                "       %s <model.gguf> forced <out.bin|-> <tok0> [tok1 ...]\n",
                argv[0], argv[0], argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *mode = argv[2];
    const char *step_env = getenv("LLAMA_GEN_STEP");
    int step = step_env && strcmp(step_env, "1") == 0;
    if (strcmp(mode, "tokenize") == 0) {
        if (!load_model(model_path, 512, 512)) { cleanup(); return 1; }
        int rc = mode_tokenize(argc >= 4 ? argv[3] : "");
        cleanup();
        return rc;
    }
    if (strcmp(mode, "greedy") == 0) {
        if (argc < 5) { fprintf(stderr, "greedy needs max_new and tokens\n"); return 2; }
        if (!load_model(model_path, 512, step ? 1 : 512)) { cleanup(); return 1; }
        int rc = mode_greedy(atoi(argv[3]), argc - 4, argv + 4, step);
        cleanup();
        return rc;
    }
    if (strcmp(mode, "forced") == 0) {
        if (argc < 5) { fprintf(stderr, "forced needs out path and tokens\n"); return 2; }
        if (!load_model(model_path, 512, step ? 1 : 512)) { cleanup(); return 1; }
        int rc = mode_forced(argv[3], argc - 4, argv + 4, step);
        cleanup();
        return rc;
    }
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
}
