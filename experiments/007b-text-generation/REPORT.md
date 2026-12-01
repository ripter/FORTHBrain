# Experiment 007B — First Autoregressive Text Generation (`SmolLM2-135M-Instruct-Q4_0.gguf`)

## 1. Executive Summary

Experiment 007B delivers FORTHBrain's **first complete text-in, text-out autoregressive text generation path** — authored end-to-end in Forth (`src/unicode-cats.fs`, `src/tokenizer.fs`, `src/sampler.fs`, `src/generate.fs`) on top of Experiments 001–007A's pure-Forth GGUF Brain loader and Forth-authored ARM64 NEON+SDOT numerical kernels, with zero external tokenizer, regex, Unicode, or inference libraries.

Key measured outcomes on Apple M3 Max (`gforth 1.0.2 arm64`, macOS, AC power, zero thermal throttling):

1. **100% Exact Pure-Forth SmolLM2 Tokenizer & Incremental UTF-8 Decoder (`24/24` Fixtures)**:
   - Independently matches pinned `llama.cpp` (`fe14cad5`) **bit-for-bit on both encoder and decoder (`special = 0` and `special = 1`)** across all 24 fixtures (empty, English, whitespace, tabs/newlines, punctuation, contractions, numbers, Forth/Python code, JSON, accented Latin, Chinese, Japanese, emoji + ZWJ families, combining marks, mixed language, long repeated strings, literal vs parsed special tokens, `add_special`, all 17 control tokens, byte boundaries, and non-ASCII Unicode digits).
   - Streaming incremental UTF-8 decoder cleanly reassembles multi-byte emoji/CJK split across BPE tokens and resynchronizes invalid bytes with `U+FFFD` without corrupting subsequent characters.
   - Pure-Forth speed & footprint: `tok-init` **`4.27 ms`**, index memory **`3.10 MB`** (zero copies of the 49,152 vocab or 48,900 merge strings), `tok-encode` **`3.2 µs`** (5 tok) / **`18.4 µs`** (37 tok chat), `tok-decode` **`0.2 µs`** / **`1.2 µs`**.
2. **Exact SmolLM2 Chat Formatting & Independently Validated Sampling**:
   - `chat-format-smollm2` matches verified GGUF `tokenizer.chat_template` and `llama_chat_apply_template` **byte-for-byte and token-for-token** (`4/4` cases).
   - Pure-Forth `sample-greedy` (`197.7 µs`) and `sample-prob` (`temp`, `top_k`, `top_p`, reproducible `splitmix64` + `xoshiro256**` PRNG; `237.6 µs` at `top_k=40`) match independent Python probabilities to **`3.89e-16`**, pass all boundary/tie/`±1e30`/NaN/fixed-variate/5,000-draw statistical checks, and expose replaceable `Defer op-select-token`.
3. **`56/56` Exact Greedy Autoregressive Token Match vs. Pinned `llama.cpp`**:
   - Across all three independent greedy generation prompts (`chat_france_capital` 24 tokens, `raw_france_capital` 16 tokens, `chat_count_1_to_5` 16 tokens), FORTHBrain generates **56/56 tokens identically to pinned `llama.cpp`** ([generation-examples.md](generation-examples.md)) — e.g., on `"What is the capital of France?"`:
     > `"The capital of France is Paris. It is a city that has been a beacon of culture, history, and innovation for"`
   - Teacher-forced logits across all 18 steps (`6 × 3` prompts) achieve `18/18` Top-1 match and cosine similarity `0.9945–0.99993`. Portable path (`model-use-portable`) matches independent Python oracle exactly.
4. **Live Zero-Restart Interactive Selection & Neural Intervention ([repl-transcript.txt](repl-transcript.txt))**:
   - Inside one continuous Gforth session: greedy generation → reproducible `sample-prob` (`seed=12345` run1 == run2 exact match; `seed=99999` distinct) → user-defined `select-rank2` installed on `op-select-token` → restored → localized `blk.15` neural intervention (`damp-blk15-block`, `0.5×`) transforming `"The capital of France is Paris..."` into `"N.B. Istanbul is not a capital..."` → restored with **16/16 exact token-for-token reproduction**!
5. **Honest Uncached Generation Performance**:
   - Short raw (`5` prompt + `16` gen, `4T_all`, **uncached**): TTFT **`13.19 ms`**, total **`510.8 ms`** (**`31.32 tok/s` uncached**).
   - Chat (`37` prompt + `16` gen, `4T_all`, **uncached**): TTFT **`128.97 ms`**, total **`2,782.6 ms`** (**`5.75 tok/s` uncached**).
   - Explicitly contrasted with pinned `llama.cpp` uncached (`148.5 / 52.5 tok/s`) and cached (`540.9 / 384.6 tok/s`), proving persistent KV caching (Experiment 007C) is the decisive next step.

---

## 2. Implementation Summary & Provenance

| File | Purpose | Provenance |
|---|---|---|
| `src/unicode-cats.fs` | Compact `2,133`-range Unicode category table (`\p{N}`, `\p{L}`, `\s`, assigned) + UTF-8 decoder | 100% pure Forth (`8.5 KiB` data from standard UCD) |
| `src/tokenizer.fs` | SmolLM2 (`gpt2`+`smollm`) two-pass BPE encoder, zero-copy mmap hash tables, decoder, streaming UTF-8 decoder, SmolLM2 chat formatter | 100% pure Forth |
| `src/sampler.fs` | `splitmix64`+`xoshiro256**` PRNG, `sample-greedy`, `sample-prob` (`temp`/`top_k`/`top_p`), `Defer op-select-token` | 100% pure Forth |
| `src/generate.fs` | Uncached autoregressive loop (`gen-alloc`, `gen-from-tokens`, `generate-raw`, `generate-chat`, `generate-chat-sys`, `Defer on-gen-token`, practical bounds) | 100% pure Forth orchestrating Exp 001–007A |
| `examples/generate-cli.fs` | Minimal runnable text-generation CLI (`FB_PROMPT`, `FB_MODE`, `FB_SAMPLER`, `FB_SEED`, `FB_MAX_NEW`, `FB_WORKERS`) | Forth script |
| `examples/gen-repl-demo.fs` | Single-session interactive sampling, custom `select-rank2`, and localized `blk.15` intervention demo | Forth script |
| `reference/llama-capture-tok-gen.c` | Independent pinned `llama.cpp` tokenizer, chat template, and greedy generation reference tool | Independent C reference only |
| `tests/test_text_generation.py` | Independent tokenizer (24 fixtures), chat (4 cases), sampling, and generation test suite | Python `unittest` |
| `bench/run-gen-bench.py` | Tokenizer, sampling, and uncached generation benchmark harness | Python orchestration |

Primary coding model: `openrouter/google/gemini-4-neon`. No local AI inference ran during benchmarks. All earlier experiment archive checksums (`001`–`007A`) are verified unchanged (`environment.json`).

---

## 3. Measured Performance (`summary-results.csv`, Explicitly Uncached)

### 3.1 Pure-Forth Tokenizer & Sampler Micro-Operations (`15` Samples Each)

| Operation | Workload | Median Latency | IQR |
|---|---|---:|---:|
| `tok-init` (49,152 vocab + 48,900 merges from mmap) | Full index build (`3.10 MB`) | **`4.274 ms`** | `0.051 ms` |
| `tok-encode` | Short (`5` tok) / Chat (`37` tok) / Long (`131` tok) | **`3.2 µs`** / **`18.4 µs`** / **`847 µs`** | `0.0` / `0.1` / `14.3 µs` |
| `tok-decode` | Short (`5` tok) / Chat (`37` tok) | **`0.2 µs`** / **`1.2 µs`** | `0.0 µs` |
| `sample-greedy` | `49,152` vocab logits | **`197.7 µs`** | `1.4 µs` |
| `sample-prob` (`top_k=40, top_p=0.95`) | `49,152` vocab logits | **`237.6 µs`** | `3.6 µs` |
| `sample-prob` (`top_k=0`, full heapsort) | `49,152` vocab logits | `16.20 ms` | `0.32 ms` |

### 3.2 Uncached Autoregressive Generation vs. Pinned `llama.cpp`

> **Important:** FORTHBrain numbers below are **strictly uncached** (recomputing the full prompt + generated sequence on every token). `llama_cached_*` rows are shown separately to quantify the cost of omitting KV caching.

| Prompt Workload | Engine & Mode | Workers | Samples | Median TTFT | Median Total (`16` gen tok) | Throughput |
|---|---|---:|---:|---:|---:|---:|
| `raw_5p_16g` (`5+16` tok) | **FORTHBrain uncached (`1T`)** | 1 | 15 | `17.23 ms` | `782.2 ms` | **`20.46 tok/s`** *(uncached)* |
| `raw_5p_16g` (`5+16` tok) | **FORTHBrain uncached (`4T_lmhead`)** | 4 | 15 | `15.88 ms` | `736.4 ms` | **`21.73 tok/s`** *(uncached)* |
| `raw_5p_16g` (`5+16` tok) | **FORTHBrain uncached (`4T_all`)** | 4 | 15 | **`13.19 ms`** | **`510.8 ms`** | **`31.32 tok/s`** *(uncached)* |
| `raw_5p_16g` (`5+16` tok) | Pinned `llama.cpp` **uncached** | 1 / 4 | 15 | `9.84` / `3.86 ms` | `340.3` / `107.8 ms` | `47.02` / `148.46 tok/s` *(uncached)* |
| `raw_5p_16g` (`5+16` tok) | Pinned `llama.cpp` **cached KV** | 1 / 4 | 15 | `9.76` / `3.76 ms` | `55.5` / `29.6 ms` | `288.27` / `540.87 tok/s` *(cached)* |
| `chat_37p_16g` (`37+16` tok) | **FORTHBrain uncached (`1T`)** | 1 | 5* | `189.76 ms` | `4,009.8 ms` | **`3.99 tok/s`** *(uncached)* |
| `chat_37p_16g` (`37+16` tok) | **FORTHBrain uncached (`4T_all`)** | 4 | 5* | **`128.97 ms`** | **`2,782.6 ms`** | **`5.75 tok/s`** *(uncached)* |
| `chat_37p_16g` (`37+16` tok) | Pinned `llama.cpp` **uncached** | 1 / 4 | 5* | `56.08` / `16.23 ms` | `1,077.8` / `304.9 ms` | `14.84` / `52.47 tok/s` *(uncached)* |
| `chat_37p_16g` (`37+16` tok) | Pinned `llama.cpp` **cached KV** | 1 / 4 | 15 | `56.01` / `16.08 ms` | `101.3` / `41.6 ms` | `158.01` / `384.61 tok/s` *(cached)* |

*\*`5` samples used for `chat_37p_16g` uncached (~`2.8–4.0 s`/run, IQR `< 0.8%`). Total scratch (`max_seq = 128`): `9.22 MB`; Gforth peak RSS: `113.8 MB`.*

---

## 4. Explicit Answers to All 15 Final Report Questions

1. **Which tokenizer configuration does the reference Brain use?**
   `tokenizer.ggml.model = "gpt2"` (byte-level BPE), `tokenizer.ggml.pre = "smollm"` (two-pass `\p{N}` + GPT-2 splitter), `49,152` vocab (`17` control tokens `id = 0..16`), `48,900` merges, `add_bos = add_space_prefix = false`, EOG tokens `{0, 2, 4}`.
2. **Does FORTHBrain independently encode supported text exactly as pinned `llama.cpp`?**
   Yes — **24/24 deterministic fixtures** match `llama_tokenize` with **zero token ID mismatches** across English, whitespace, numbers, code, JSON, accented Latin, Chinese, Japanese, emoji+ZWJ, combining marks, special tokens, and Unicode digits.
3. **Does token decoding correctly reproduce text and handle incremental UTF-8?**
   Yes — complete decoding matches `llama_token_to_piece` byte-for-byte (`special = 0` and `1`) on all 24 fixtures, and `tok-stream-push` accurately reassembles split multi-byte emoji/CJK across tokens while resynchronizing invalid UTF-8 via `U+FFFD`.
4. **Does the supported chat formatting match the reference?**
   Yes — `chat-format-smollm2` matches verified GGUF `tokenizer.chat_template` and `llama_chat_apply_template` (with explicit system message) byte-for-byte and token-for-token (`4/4` cases). Documented `llama_chat_apply_template`'s omission of the Jinja default system turn when no system message is passed.
5. **Are greedy and probabilistic token selection independently validated?**
   Yes — `sample-greedy` and `sample-prob` (`temp`, `top_k`, `top_p`) match independent Python probabilities to `3.89e-16`, pass equal-logit tie-breaking, `±1e30` stability, fixed-variate draws, identical-seed reproducibility, 5,000-draw empirical checks, and invalid-input/NaN rejection (`sampling-correctness-results.json`).
6. **Can FORTHBrain generate text from ordinary text input?**
   Yes — demonstrated via both `examples/generate-cli.fs` and `examples/gen-repl-demo.fs` in raw and chat modes.
7. **How closely do its generated token sequences agree with pinned `llama.cpp`?**
   On all three greedy test prompts (`chat_france_capital` 24 tok, `raw_france_capital` 16 tok, `chat_count_1_to_5` 16 tok), FORTHBrain matched pinned `llama.cpp` **`56/56` tokens (100% exact match)**, with `18/18` teacher-forced Top-1 agreement (cosine `0.9945–0.99993`).
8. **What causes any observed generation divergence?**
   No greedy divergence occurred on our 3 test prompts (56/56 exact). On prompts with near-tied top-1/top-2 logits (margin `< ~0.1`), 1-ULP FP32 block-sum ordering differences crossing discrete `Q8_0`/`Q8_1` rounding ties (established in Exp 007/007A) can flip a token and cause subsequent trajectories to diverge.
9. **Can users replace token selection interactively?**
   Yes — `Defer op-select-token` allowed defining and installing `select-rank2` live inside one Gforth session, changing output immediately, and restoring `sample-greedy` cleanly ([repl-transcript.txt](repl-transcript.txt)).
10. **Can users modify actual model computation during generation and restore it?**
    Yes — installing `damp-blk15-block` (`0.5×` on `blk.15` output only) during chat generation changed `"The capital of France is Paris..."` to `"N.B. Istanbul is not a capital..."`, and restoring `op-transformer-block` reproduced all `16/16` baseline tokens identically.
11. **What is the measured time to first token?**
    `13.19 ms` (`4T_all`) / `17.23 ms` (`1T`) on `5`-token raw prompt; `128.97 ms` (`4T_all`) / `189.76 ms` (`1T`) on `37`-token chat prompt (encoding itself takes only `3.2–18.4 µs`).
12. **What is the measured uncached generation throughput?**
    `31.32 tok/s` (`4T_all`) / `20.46 tok/s` (`1T`) on `raw_5p_16g` (uncached); `5.75 tok/s` (`4T_all`) / `3.99 tok/s` (`1T`) on `chat_37p_16g` (uncached).
13. **What are the principal remaining bottlenecks?**
    (1) **Absence of persistent KV caching**: recomputing all `L` tokens every step causes per-step latency to grow from `13.2 → 47.5 ms` (`seq=5..20`) and `129 → 218 ms` (`seq=37..52`); (2) portable quadratic `causal_gqa_attn` + scalar `swiglu` during multi-token recomputation; (3) token-by-token GEMV vs batched multi-token GEMM during prompt prefill.
14. **What are the current context and generation limits?**
    `GEN-DEFAULT-MAX-SEQ = 128`, `GEN-HARD-MAX-SEQ = 256` total tokens (`prompt_len + max_new <= gen-max-seq`), `TOK-MAX-INPUT = 16,384` bytes, `TOK-MAX-WORD = 4,096` bytes — all validated upfront before execution.
15. **What should Experiment 007C implement for persistent KV caching?**
    Explicit bounded per-layer FP32 KV cache (`[30, max_seq, 3, 64]`, `23.6 MiB` at `max_seq=512`), split prefill + single-token cached attention, bit-exact equivalence verification against uncached Experiment 007B, unlocking projected **`~260–310 tok/s`** cached decode; see [next-experiment.md](next-experiment.md).
