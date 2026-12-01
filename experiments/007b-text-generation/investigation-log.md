# Experiment 007B — Investigation Log

Chronological engineering log of tokenizer verification, chat-template nuance discovery, bugs caught during testing, and generation findings.

## 1. Exact `smollm` Two-Pass Pre-Tokenizer Discovery
- Inspecting `build/pinned-ggml-source/src/llama-vocab.cpp:370–378` and `unicode.cpp:237–346` revealed that `SmolLM2` (`tokenizer.ggml.pre = "smollm"`) runs a two-pass pre-tokenizer: **Pass 1 (`\p{N}`)** splits every single Unicode digit into its own 1-codepoint fragment *before* **Pass 2** runs the GPT-2 state machine (`'s|'t|...`).
- Implementing this exact two-pass algorithm in pure Forth with a compact `2,133`-range Unicode category table (`src/unicode-cats.fs`, `8.5 KiB`, zero external regex/ICU dependencies) immediately achieved **24/24 bit-exact matches** against pinned `llama.cpp` across English, whitespace, numbers, code, JSON, accented Latin, CJK, emoji+ZWJ, combining marks, special tokens, and Unicode digits!

## 2. Chat Template Nuance: GGUF Jinja vs `llama_chat_apply_template`
- On `"What is the capital of France?"`, our initial chat run formatted `37` tokens (including SmolLM2's default system message specified in GGUF `tokenizer.chat_template`), while `llama_chat_apply_template` without a system message formatted `16` tokens (omitting the default system turn because `llama.cpp`'s C helper uses a built-in ChatML heuristic rather than evaluating the Jinja `if loop.first and messages[0]['role'] != 'system'` branch).
- Supplying SmolLM2's exact default system message explicitly to `llama_chat_apply_template` produced **byte-exact (`37` tokens)** agreement AND **24/24 identical greedy generated tokens**! Both behaviors are documented cleanly in `chat-format-results.json` and `tokenizer-methodology.md`.

## 3. Bugs Caught Immediately by Tests & Inspections
- **ASCII fast-path stack underflow (`rot` consuming `cp`)** in `src/unicode-cats.fs`: caught by manual stack trace before first run; fixed with `2 pick` + `drop`.
- **`2swap` stack shuffle bug in `generate-chat`** (`src/generate.fs:183`): caused SIGSEGV on first smoke test by passing `0` as `user-a`; replaced with locals `{ ua uu maxn } 0 0 ua uu maxn generate-chat-sys`.
- **`fover` instead of `fdup` in `sample-prob` `top_p > 1.0` validation** (`src/sampler.fs:183`): caught immediately by `test_03` (`HIGHP_OK` failed!); fixed to `fdup 0e f<= fdup 1e f> or`.
- **Two minor Gforth warnings** (redefined local names `slen`/`cur` in `src/tokenizer.fs`, `0.` double-cell literal in `examples/generate-cli.fs`): cleaned up for zero-warning loads.

## 4. Autoregressive Generation Agreement & Uncached Scaling Findings
- Across all three independent greedy benchmarks (`chat_france_capital` 24 tok, `raw_france_capital` 16 tok, `chat_count_1_to_5` 16 tok), FORTHBrain matched pinned `llama.cpp` **`56/56` tokens (100% exact match!)**, with teacher-forced logit cosine similarity `0.9945–0.99993` and `18/18` Top-1 match!
- **Uncached step-latency growth** (`environment.json`):
  - On `raw_5p_16g` (`4T_all`): step 0 (`seq=5`) = `13.2 ms` → step 15 (`seq=20`) = `47.5 ms` (total `510.8 ms` = `31.3 tok/s` uncached).
  - On `chat_37p_16g` (`4T_all`): step 0 (`seq=37`) = `129.0 ms` → step 15 (`seq=52`) = `217.5 ms` (total `2,782.6 ms` = `5.75 tok/s` uncached).
  - Compared to cached `llama.cpp 4T` (`540.9 tok/s` / `384.6 tok/s`), the `~17×–67×` throughput gap is dominated by uncached full-sequence recomputation (quadratic attention + linear per-token weight rereads), making **Experiment 007C (persistent per-layer KV caching)** the single highest-impact next step!
