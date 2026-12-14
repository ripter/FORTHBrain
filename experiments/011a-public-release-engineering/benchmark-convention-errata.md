# FORTHBrain 011A — Benchmark Convention Reconciliation & Errata (X2)

**Issue reference:** `009I.6.R2` item `X2` ("JSON and Markdown benchmark records use inconsistent decode timing conventions, including `4.27` versus `3.74` tok/s figures")  
**Applies to:** Historical archives (read-only additive errata; original files preserved byte-for-byte), FORTHBrain CLI/server telemetry, and all 011A / future benchmark reporting.

## 1. Origin of the `4.27` versus `3.74` tok/s Discrepancy

In Experiment `009I.6.R` (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, W3 55-token prompt, `nw=10`, `B=8`, Run A incumbent configuration, 8 generated tokens, `decode_ms.median = 1872.426 ms`):

- `experiments/009i6r-cpu-optimization-closure/independent-performance-results.json` (`decode_tok_per_s_median = 4.27`, line 1078) divided **all `8` sampled tokens** by `1.872426 s`:
  `8 / 1.872426 s = 4.2725 tok/s -> 4.27 tok/s`.
  Under the same denominator for `--gemm r002 --elem native` (`decode_ms.median = 1708.935 ms`), that JSON recorded `8 / 1.708935 = 4.68 tok/s`.
- `experiments/009i6r-cpu-optimization-closure/qwen27b-qualification.md` (line 105) divided **the `7` committed decode forward steps** (`generated - 1 = 7`) by the same `1.8724 s` (`decode_ms`) to align with the `llama.cpp` reference driver:
  `7 / 1.872426 s = 3.7385 tok/s -> 3.74 tok/s`.
  For `--gemm r002 --elem native`, it recorded `7 / 1.708935 = 4.0961 -> 4.10 tok/s`.

The same underlying `cgen-decode-us` wall-clock timer was used in both documents; only the token-count numerator differed (`generated` vs `generated - 1`).

## 2. Exact Timing Boundaries in FORTHBrain (`src/generate-cached.fs`)

Inspection of `src/generate-cached.fs` (lines 198–322) shows every phase boundary:

1. **Prefill (`cgen-prefill-us` / `fb-last-prefill-us`):**
   - Resets KV/recurrent state (`arch-reset`), executes `arch-prefill` over all `np` prompt tokens (for incremental calls, over `np - reused` new prompt tokens), and populates the next-token logits for token `0` in `cgen-logits-buf`.
   - Does **not** sample token `0`.
2. **Decode wall clock (`cgen-decode-us` / `fb-last-decode-us`):**
   - Wraps `(cgen-decode-loop)` starting with `have-lo = true`.
   - **Step `i = 0` (initial token generated from prefill logits):** `arch-step` is **skipped** because prefill already produced its logits. Only `op-select-token` (`cgen-sample-us`), EOG check, and optional streaming (`tok-stream-push`, `cgen-utf8-us`) / user callback run.
   - **Steps `i = 1 .. ng - 1` (committed decode steps):** Each iteration executes `arch-step` (`cgen-decode-fwd-us`), samples the next token (`cgen-sample-us`), checks EOG (`tok-eog?`), and streams/notifies.
   - **End-of-generation handling:** When `next-tok tok-eog?` is true, `cgen-n-gen` has already been incremented for that EOG token, and the loop immediately exits (`leave`) without dispatching an `arch-step` for EOG.
   - Therefore, for `ng = fb-last-token-count` generated tokens on a fresh prefill, **`max(0, ng - 1)` `arch-step` forward calls** occur inside `cgen-decode-us` (and **0** `arch-step` calls occur if `ng = 1` or EOG happens at `i = 0`).
3. **Forward-only decode timer (`cgen-decode-fwd-us`):**
   - Accumulates solely the `ng - 1` `arch-step` forward executions (`utime drop t0 - cgen-decode-fwd-us +!`), excluding `cgen-sample-us` (`op-select-token`) and `cgen-utf8-us`.
4. **Sampling overhead (`cgen-sample-us`):**
   - Greedy `argmax` over 248,320 vocab logits on 27B adds small sampling overhead per token (`ttft_ms - prefill_ms` on step 0 is roughly `0.88–0.92 ms` per argmax pass, i.e. ~`7 ms` across 8 tokens, ~`0.4 %` of `1.7–1.9 s`).
5. **CLI vs Server telemetry conventions (existing codebase):**
   - `tools/cli/cli.fs` (`cli-decode-rate`, lines 459–464) divides `(fb-last-token-count - 1) / fb-last-decode-us` (`3.74 tok/s` style: `0` printed as `n/a` if `<= 1` token).
   - `tools/server/api.fs` (`api-log-request-stats`, line 1364) prints `gen_tps = fb-last-token-count / fb-last-decode-us` (`4.27 tok/s` style: total sampled tokens divided by `decode_us`).

## 3. Timing Boundaries in Pinned `llama.cpp` Reference Driver

In the pinned `llama.cpp` C benchmark harness (`llama-bench-all.c` / `llama-bench-011a.c`):

- `prefill_us` measures `llama_decode` on the `np`-token prompt batch (which computes the logits for sampled token `0`). Token `0` is sampled via greedy argmax **after** `prefill_us` stops.
- `decode_fwd_us` accumulates ONLY the `ng - 1` subsequent `llama_decode` single-token forward calls (for `ng = 8`, `forward_calls = 7`).
- `sample_us` accumulates greedy sampling time across all `ng` sampled tokens separately.
- `llama_cpp` decode rate reported in `009I.6.R` (`matched-cpu-benchmark.md`) is `forward_calls / (decode_fwd_us / 1e6)` = `7 / decode_fwd_s`.

## 4. Canonical Benchmark Convention (FORTHBrain >= 011A)

To prevent mixing denominators or boundaries, all 011A and future FORTHBrain benchmarks MUST report three unambiguously named decode fields (and NEVER use an unlabeled "decode tok/s"):

1. **`committed_decode_step_fwd_tok_s`** (primary cross-engine apples-to-apples metric):
   - Formula: `(forward_calls) / (decode_fwd_us / 1e6)` where `forward_calls = committed_decode_steps = ng - 1` (for a run starting from prefill) and `decode_fwd_us` excludes sampling/streaming.
   - Matches `llama.cpp`'s `forward_calls / decode_fwd_s` directly.
2. **`committed_decode_step_e2e_tok_s`** (CLI `decode_rate` convention):
   - Formula: `(ng - 1) / (decode_us / 1e6)` where `decode_us = cgen-decode-us` includes sampling of all `ng` tokens plus streaming hooks.
3. **`sampled_tok_per_decode_s`** (server `gen_tps` / `009I.6.R` JSON convention — **never use alone for step timing**):
   - Formula: `ng / (decode_us / 1e6)`. Inflates apparent decode speed by `ng / (ng - 1)` (`+14.3 %` at `ng = 8`) because token `0` was already forwarded during prefill.
4. **Prefill throughput (`prefill_tok_per_s`):**
   - Formula: `new_prompt_tokens / (prefill_us / 1e6)`, including the final prompt forward producing token `0`'s logits and excluding sampling of token `0`.

## 5. Additive Errata for Historical `009I.6.R` Archives

Historical files under `experiments/009i6r-cpu-optimization-closure/` remain preserved byte-for-byte. Readers interpreting them should apply:

- In `independent-performance-results.json`, `decode_tok_per_s_median` in `qwen38_27b_complete_model_run_a_n3` (`4.27`, `4.67`, `4.68`) and `run_b_n5` used `8 / (decode_ms / 1000)` (`sampled_tok_per_decode_s`), whereas `matched-cpu-benchmark.md`, `qwen27b-qualification.md` (`3.74`, `4.09`, `4.10`), and `llama_cpp_pinned_*` used `7 / decode_s` (`committed_decode_steps / decode_s`).
- Short `8`-token decode windows amplify the `ng` vs `ng - 1` denominator gap to `14.3 %`; in `011A` CPU benchmarks (`ng = 16` recommended or `ng = 8` + `ng = 32`), all metrics are recorded raw alongside exact denominators.
