// Independent pinned llama.cpp tokenizer, chat-template, and greedy generation reference tool
// for Experiment 007B. Links ONLY against unmodified pinned libllama.dylib (fe14cad5).
// Never called to implement any FORTHBrain tokenizer, sampler, or generation operation.
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);
    *out_len = nr;
    return buf;
}

static void print_hex(const unsigned char *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) printf("%02x", buf[i]);
}

static int cmd_encode(const char *model_path, int add_special, int parse_special, const char *in_file) {
    size_t len = 0;
    char *text = read_file_all(in_file, &len);
    if (!text) { fprintf(stderr, "Cannot read %s\n", in_file); return 1; }

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { free(text); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);

    int cap = (int)len + 64;
    if (cap < 64) cap = 64;
    llama_token *toks = (llama_token *)malloc((size_t)cap * sizeof(llama_token));
    int n = llama_tokenize(vocab, text, (int)len, toks, cap, add_special != 0, parse_special != 0);
    if (n < 0) {
        cap = -n + 16;
        toks = (llama_token *)realloc(toks, (size_t)cap * sizeof(llama_token));
        n = llama_tokenize(vocab, text, (int)len, toks, cap, add_special != 0, parse_special != 0);
    }
    printf("N=%d\nIDS=", n);
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", (int)toks[i]);
    printf("\n");

    // Also emit decoded bytes (special=0 and special=1) as hex for independent decoder validation!
    for (int sp = 0; sp <= 1; ++sp) {
        printf("DEC_HEX_%d=", sp);
        for (int i = 0; i < n; ++i) {
            char piece[512];
            int plen = llama_token_to_piece(vocab, toks[i], piece, (int)sizeof(piece), 0, sp != 0);
            if (plen > 0) print_hex((const unsigned char *)piece, (size_t)plen);
        }
        printf("\n");
    }

    free(toks);
    free(text);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int cmd_decode_ids(const char *model_path, int special, int argc, char **argv) {
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);

    printf("DEC_HEX=");
    for (int i = 0; i < argc; ++i) {
        llama_token tid = (llama_token)atoi(argv[i]);
        char piece[512];
        int plen = llama_token_to_piece(vocab, tid, piece, (int)sizeof(piece), 0, special != 0);
        if (plen > 0) print_hex((const unsigned char *)piece, (size_t)plen);
    }
    printf("\n");
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int cmd_chat_template(const char *model_path, const char *sys_file, const char *user_file, int add_ass) {
    size_t ulen = 0, slen = 0;
    char *user_txt = read_file_all(user_file, &ulen);
    char *sys_txt = (strcmp(sys_file, "-") != 0) ? read_file_all(sys_file, &slen) : NULL;
    if (!user_txt) return 1;

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;

    const char *tmpl = llama_model_chat_template(model, NULL);
    struct llama_chat_message msgs[2];
    int n_msgs = 0;
    if (sys_txt) {
        msgs[n_msgs].role = "system";
        msgs[n_msgs].content = sys_txt;
        n_msgs++;
    }
    msgs[n_msgs].role = "user";
    msgs[n_msgs].content = user_txt;
    n_msgs++;

    int need = llama_chat_apply_template(tmpl, msgs, (size_t)n_msgs, add_ass != 0, NULL, 0);
    char *out = (char *)malloc((size_t)need + 1);
    int written = llama_chat_apply_template(tmpl, msgs, (size_t)n_msgs, add_ass != 0, out, need + 1);
    out[written] = '\0';

    printf("CHAT_LEN=%d\nCHAT_HEX=", written);
    print_hex((const unsigned char *)out, (size_t)written);
    printf("\n");

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int cap = written + 64;
    llama_token *toks = (llama_token *)malloc((size_t)cap * sizeof(llama_token));
    int n = llama_tokenize(vocab, out, written, toks, cap, false, true);
    printf("CHAT_N_TOKS=%d\nCHAT_IDS=", n);
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", (int)toks[i]);
    printf("\n");

    free(toks);
    free(out);
    free(user_txt);
    if (sys_txt) free(sys_txt);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int cmd_greedy_gen(const char *model_path, int n_threads, int max_new, int uncached, const char *logits_dir, int n_prompt, char **tok_args) {
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 256;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;

    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return 1; }

    int total_cap = n_prompt + max_new + 4;
    llama_token *seq = (llama_token *)malloc((size_t)total_cap * sizeof(llama_token));
    for (int i = 0; i < n_prompt; ++i) seq[i] = (llama_token)atoi(tok_args[i]);
    int cur_len = n_prompt;

    double t_start = now_us();
    double ttft_us = 0.0;
    int gen_cnt = 0;
    int stopped_eog = 0;

    for (int step = 0; step < max_new; ++step) {
        if (uncached) {
            llama_memory_clear(llama_get_memory(ctx), true);
            struct llama_batch batch = llama_batch_init(cur_len, 0, 1);
            batch.n_tokens = cur_len;
            for (int i = 0; i < cur_len; ++i) {
                batch.token[i] = seq[i];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (i == cur_len - 1) ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) { llama_batch_free(batch); break; }
            llama_batch_free(batch);
        } else {
            int start_i = (step == 0) ? 0 : (cur_len - 1);
            int n_eval = cur_len - start_i;
            struct llama_batch batch = llama_batch_init(n_eval, 0, 1);
            batch.n_tokens = n_eval;
            for (int i = 0; i < n_eval; ++i) {
                batch.token[i] = seq[start_i + i];
                batch.pos[i] = start_i + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (i == n_eval - 1) ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) { llama_batch_free(batch); break; }
            llama_batch_free(batch);
        }

        float *logits = llama_get_logits_ith(ctx, -1);
        if (logits_dir && strcmp(logits_dir, "-") != 0) {
            char p[512];
            snprintf(p, sizeof(p), "%s/step_%d.bin", logits_dir, step);
            FILE *f = fopen(p, "wb");
            if (f) { fwrite(logits, sizeof(float), (size_t)n_vocab, f); fclose(f); }
        }

        int best = 0;
        float bval = logits[0];
        for (int v = 1; v < n_vocab; ++v) {
            if (logits[v] > bval) { bval = logits[v]; best = v; }
        }
        if (step == 0) ttft_us = now_us() - t_start;
        seq[cur_len++] = (llama_token)best;
        gen_cnt++;
        if (llama_vocab_is_eog(vocab, (llama_token)best)) {
            stopped_eog = 1;
            break;
        }
    }
    double total_us = now_us() - t_start;

    printf("GEN_N=%d STOPPED_EOG=%d UNCACHED=%d THREADS=%d TTFT_US=%.2f TOTAL_US=%.2f\n",
           gen_cnt, stopped_eog, uncached, n_threads, ttft_us, total_us);
    printf("GEN_IDS=");
    for (int i = 0; i < gen_cnt; ++i) printf("%s%d", i ? "," : "", (int)seq[n_prompt + i]);
    printf("\nGEN_HEX=");
    for (int i = 0; i < gen_cnt; ++i) {
        char piece[512];
        int plen = llama_token_to_piece(vocab, seq[n_prompt + i], piece, (int)sizeof(piece), 0, false);
        if (plen > 0) print_hex((const unsigned char *)piece, (size_t)plen);
    }
    printf("\n");

    free(seq);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s --encode|--decode|--chat|--gen ...\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "--encode") == 0 && argc == 6) {
        return cmd_encode(argv[2], atoi(argv[3]), atoi(argv[4]), argv[5]);
    }
    if (strcmp(argv[1], "--decode") == 0 && argc >= 4) {
        return cmd_decode_ids(argv[2], atoi(argv[3]), argc - 4, argv + 4);
    }
    if (strcmp(argv[1], "--chat") == 0 && argc == 6) {
        return cmd_chat_template(argv[2], argv[3], argv[4], atoi(argv[5]));
    }
    if (strcmp(argv[1], "--gen") == 0 && argc >= 8) {
        return cmd_greedy_gen(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), argv[6], argc - 7, argv + 7);
    }
    fprintf(stderr, "Invalid args\n");
    return 2;
}
