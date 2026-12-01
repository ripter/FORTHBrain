# Experiment 007C — Investigation Log

Chronological log of design choices, subtle catches, cached-vs-uncached forensic findings, and profiling discoveries.

## 1. Contiguous `[n_layer, cap, n_head_kv, head_dim]` Layout Gave Bit-Exact Cached == Uncached Equivalence
- Choosing `[30, kv_cap, 3, 64]` FP32 (position stride = `768` B, identical to Experiment 006's `tb-k`/`tb-v`) allowed `transformer-block-cached` to write `K_rope` and `V` directly into `kv-k-ptr(il, pos)` and `kv-v-ptr(il, pos)` with zero intermediate copies and execute the exact same attention reduction order as uncached `causal-gqa-attn-f32`.
- Result: across **every sequence length `1, 2, 3, 4 (repeat), 8, 16, 32, 64, 128`** (`incremental-logits-results.json`), Cached FORTHBrain matched Uncached FORTHBrain **`max_abs = 0.0` (bit-for-bit identical)** — and under `model-use-portable`, matched independent Python `SmolLM2CachedOracle` **`0.0` bit-for-bit across all 30 layers' K/V caches and all 49,152 logits**!

## 2. Subtle Bugs & Nuances Caught During Development
- **Init-order check in `cgen-alloc`** (`src/generate-cached.fs`): initially checked `model-ctx-len` before calling `1 model-alloc` (when `m-ctx-len` was still `0`); fixed to check `[1, 4096]` before `1 model-alloc`, followed by `kv-alloc` checking `model-ctx-len`.
- **`fail-once` arming order in `test_03` (`chk-atomic`)**: initially armed `fail-once = 1` before `model-cached-prefill`, causing failure during token 0 of prefill instead of step 4; moving `1 fail-once !` right before step 4 verified exact atomic rollback after layers `0..14` had written slot `3`!
- **`llama.cpp` itself flips step 19 (`" history"` vs `" art"`) between its own cached and uncached modes**:
  - Caught by `test_04` on `chat_france_capital` (`24` tokens): FORTHBrain cached == FORTHBrain uncached == `llama.cpp` uncached (`24/24`, token 19 = `1463 " history"`), while `llama.cpp` cached picked `984 " art"`.
  - Direct logit capture at step 19 proved `llama.cpp` uncached had `logit[1463] - logit[984] = +0.1229` (`23.0666` vs `22.9437`), whereas `llama.cpp` cached had `-0.0740` (`22.7621` vs `22.8361`) due to `llama.cpp` switching from batched `mul_mat` GEMM to single-token `mul_mat_vec`!

## 3. Profiling Revealed the Single Overwhelming Bottleneck for Experiment 007D
- Persistent KV caching delivered an immediate **`8.9×` end-to-end speedup** (`2,782.6 ms → 312.4 ms`) and **`22.3×` decode throughput jump** (`5.75 → 128.1 tok/s`) on `chat_37p_16g`, reaching **`259.4 tok/s`** (`3.855 ms/tok`) at `ctx = 5` (`4T_lmhead`)!
- However, `profiling-results.csv` exposed a stark context-scaling cliff caused by **portable scalar Forth `causal-gqa-attn-cached-f32`**:
  - Non-attention compute (`qkv+o + ffn + lm_head + rope + other`) stays completely flat at **`~3.04 ms/tok`** across ALL context lengths `8..512`!
  - Meanwhile, portable scalar `attn_dot` (`dot-f32`) + scalar `attn_vsum` grows linearly at **`~108 µs` per context token**:
    - `ctx = 8`: `0.93 ms` (`23.4%`)
    - `ctx = 37`: `3.92 ms` (`56.2%`)
    - `ctx = 128`: `13.28 ms` (`81.2%`)
    - `ctx = 256`: `27.45 ms` (`89.5%`)
    - `ctx = 512`: **`55.81 ms` (`94.6%`: `24.0 ms` dot + `30.4 ms` V-sum)**!
- This pinpoints **Forth-authored ARM64 NEON cached attention (`QK^T` dot + `axpy` weighted V-sum)** as the #1 high-leverage optimization for Experiment 007D — expected to cut `ctx = 512` decode latency from `59 ms` (`17 tok/s`) down to `~5.5–6 ms` (`~170–250+ tok/s`) AND speed up sequential prompt prefill by `~5–10×`!
