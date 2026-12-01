# Experiment 007C — Persistent KV Caching and Incremental Generation (`SmolLM2-135M-Instruct-Q4_0.gguf`)

## 1. Executive Summary

Experiment 007C implements **independently validated persistent FP32 key/value caching and incremental autoregressive generation** in pure Forth (`src/kv-cache.fs`, `src/generate-cached.fs`), reusing all Experiment 001–007B Forth numerical kernels, pure-Forth tokenizer, sampler, and replaceable `Defer` boundaries while preserving the uncached path intact as an independent diagnostic reference.

Key measured outcomes on Apple M3 Max (`gforth 1.0.2 arm64`, macOS, AC power, zero thermal throttling):

1. **Bit-Exact Persistent KV Cache Across All 30 Layers & `seq = 1..128`**:
   - Under `model-use-portable`, EVERY single one of all **30 layers' cached K (post-RoPE) and V vectors** and all **49,152 vocabulary logits** match our independent Python `SmolLM2CachedOracle` **`max_abs = 0.0` (bit-for-bit identical)**!
   - Under default Experiment 007A native kernels, **Cached FORTHBrain matches Uncached FORTHBrain `max_abs = 0.0` (bit-for-bit identical)** across ALL 9 tested sequence lengths (`1, 2, 3, 4 [repeat], 8, 16, 32, 64, 128`) and worker counts (`1T` vs `4T`), achieving **`9/9` exact Top-1 agreement** against pinned `llama.cpp` (`cos = 0.99872–1.00000`; `seq=128`: `cos = 0.999982`, `10/10` Top-10 overlap)!
   - Re-running all 3 Experiment 007B greedy prompts matches **Uncached FORTHBrain `56/56`**, **Pinned `llama.cpp` uncached `56/56`**, and **Pinned `llama.cpp` cached `51/56`** (with the single step-19 difference `" history"` vs `" art"` traced to `llama.cpp` itself shifting `0.30` logits on a `0.074`-logit tie between its own batched GEMM and vecdot paths); `8 + N` `cgen-continue` matches one-shot generation 100%.
2. **Conservative Cache-Validity Policy & Atomic Rollback (`26/26` Lifecycle Checks)**:
   - An 11-cell neural configuration signature (`kv-sig`) + `brain-map-addr` immediately detects and rejects stale reuse whenever ANY cache-affecting neural operation changes or the Brain closes, while allowing sampler/RNG replacement with **zero cache rebuilds** ([repl-transcript.txt](repl-transcript.txt)).
   - Mid-token failures (verified by injecting a fault inside `blk.15` after layers `0..14` wrote slot `3`) roll back atomically: `kv-len` stays uncommitted, dirty slot `pos` is zeroed across all 30 layers, and clean retry reproduces an uninterrupted run **bit-for-bit**.
3. **Massive Incremental Decode Speedups Over Experiment 007B Uncached Generation**:
   - **Short raw prompt (`raw_5p_16g`, `5` prompt + `16` gen, `4T_lmhead` / `8T_lmhead`)**:
     - Total time drops from `510.8 ms` (Exp 007B uncached `4T_all`) → **`85.85 ms` (`85.24 ms` at `8T`, `6.0×` faster)**!
     - **Incremental decode throughput**: **`225.3 tok/s` (`4T_lmhead`) / `227.2 tok/s` (`8T_lmhead`)** (`259.4 tok/s` at `ctx = 5`!).
   - **Chat prompt (`chat_37p_16g`, `37` prompt + `16` gen, `4T_lmhead`)**:
     - Total time drops from `2,782.6 ms` (Exp 007B uncached `4T_all`) → **`312.4 ms` (`8.9×` faster; `12.8×` vs `1T` uncached)**!
     - **Incremental decode throughput**: **`128.1 tok/s`** (**`22.3×` faster** than Exp 007B's `5.75 tok/s` uncached!), reaching `74.6 tok/s` end-to-end on `chat_37p_64g`!
4. **Clear Bottleneck Identification for Experiment 007D (`profiling-results.csv`)**:
   - Fixed projection/FFN/LM-head compute stays completely flat at **`~3.04 ms/tok`** across `ctx = 8..512`, while **portable scalar Forth cached attention (`dot-f32` + scalar `V`-accumulation)** grows linearly to **`56.2%` (`ctx=37`) → `81.2%` (`ctx=128`) → `94.6%` (`ctx=512`, `55.8 ms` of `59.0 ms`)**, cleanly pinpointing Forth-authored NEON cached attention as Experiment 007D's #1 target.

---

## 2. Measured Performance (`summary-results.csv`, `profiling-results.csv`)

### 2.1 Prompt Prefill, Incremental Decode & End-to-End Generation vs. Uncached & Pinned `llama.cpp`

> Prompt-processing (`prefill`), incremental decode (`decode_tok/s`), and end-to-end (`e2e_tok/s`) metrics are reported separately below.

| Workload (`prompt + gen`) | Engine & Workers | Samples | Median Prefill / TTFT | Median Decode | Median Total | Incremental Decode `tok/s` | End-to-End `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_5p_16g` (`5+16`) | Exp 007B **Uncached** (`4T_all`) | 15 | `13.19 ms` | — | `510.8 ms` | — | `31.32` *(uncached)* |
| `raw_5p_16g` (`5+16`) | **FORTHBrain Cached (`1T`)** | 15 | `17.45 ms` | `74.59 ms` | `94.81 ms` | **`201.11`** | `168.77` |
| `raw_5p_16g` (`5+16`) | **FORTHBrain Cached (`4T_lmhead`)** | 15 | **`16.46 ms`** | **`66.57 ms`** | **`85.85 ms`** | **`225.32`** | **`186.37`** |
| `raw_5p_16g` (`5+16`) | **FORTHBrain Cached (`8T_lmhead`)** | 15 | **`16.43 ms`** | **`66.02 ms`** | **`85.24 ms`** | **`227.19`** | **`187.70`** |
| `raw_5p_16g` (`5+16`) | Pinned `llama.cpp` Cached (`1T` / `4T`) | 15 | `9.69` / `3.72 ms` | `44.88` / `24.78 ms` | `54.70` / `28.49 ms` | `334.22` / `605.25` | `292.51` / `561.68` |
| `raw_5p_32g` (`5+32`) | **FORTHBrain Cached (`4T_lmhead`)** | 15 | `16.59 ms` | `165.88 ms` | `188.04 ms` | **`186.88`** | `170.18` |
| `raw_5p_64g` (`5+64`) | **FORTHBrain Cached (`4T_lmhead`)** | 5 | `16.73 ms` | `443.53 ms` | `471.67 ms` | **`142.04`** | `135.69` |
| `chat_37p_16g` (`37+16`) | Exp 007B **Uncached** (`4T_all`) | 5 | `128.97 ms` | — | `2,782.6 ms` | — | `5.75` *(uncached)* |
| `chat_37p_16g` (`37+16`) | **FORTHBrain Cached (`1T`)** | 15 | `209.15 ms` | `144.07 ms` | `356.73 ms` | **`104.12`** | `44.85` |
| `chat_37p_16g` (`37+16`) | **FORTHBrain Cached (`4T_lmhead`)** | 15 | **`191.32 ms`** | **`117.06 ms`** | **`312.38 ms`** | **`128.14`** | **`51.22`** |
| `chat_37p_16g` (`37+16`) | Pinned `llama.cpp` Cached (`1T` / `4T`) | 15 | `56.00` / `16.06 ms` | `44.96` / `25.00 ms` | `100.95` / `41.02 ms` | `333.64` / `600.10` | `158.49` / `390.03` |
| `chat_37p_32g` (`37+32`) | **FORTHBrain Cached (`4T_lmhead`)** | 5 | `192.58 ms` | `269.37 ms` | `467.72 ms` | **`115.08`** | `68.42` |
| `chat_37p_64g` (`37+64`) | **FORTHBrain Cached (`4T_lmhead`)** | 5 | `186.28 ms` | `653.73 ms` | `857.94 ms` | **`96.37`** | `74.60` |

### 2.2 Context-Length Scaling & Cached Decode Profiling (`4T_lmhead`, `profiling-results.csv`)

| Context Length (`pos`) | Single Decode Step (`summary`) | Decode `tok/s` | Fixed Compute (`qkv+o + ffn + lmh + rope + other`) | Portable `attn` (`dot + sm + vsum`) | `attn %` of Step |
|---:|---:|---:|---:|---:|---:|
| `5` / `8` | `3.855 ms` (`pos=5`) | **`259.4`** | `3.04 ms` (`pos=8`) | `0.93 ms` (`0.38` dot + `0.51` vsum) | `23.4%` |
| `32` / `37` | `6.623 ms` (`pos=32`) | **`151.0`** | `3.05 ms` (`pos=37`) | **`3.92 ms`** (`1.62` dot + `2.18` vsum) | **`56.2%`** |
| `64` | `9.990 ms` | **`100.1`** | — | — | — |
| `128` | `16.653 ms` | `60.1` | `3.07 ms` | **`13.28 ms`** (`5.50` dot + `7.42` vsum) | **`81.2%`** |
| `256` | `29.726 ms` | `33.6` | `3.23 ms` | **`27.45 ms`** (`11.78` dot + `15.00` vsum) | **`89.5%`** |
| `512` | `56.593 ms` | `17.7` | `3.16 ms` | **`55.81 ms`** (`24.00` dot + `30.41` vsum) | **`94.6%`** |

*Sequential prompt prefill (`4T_lmhead`): `5` tok = `16.47 ms` (`303.6 tok/s`), `16` tok = `62.29 ms` (`256.9 tok/s`), `37` tok = `187.31 ms` (`197.5 tok/s`), `64` tok = `461.9 ms` (`138.6 tok/s`), `128` tok = `1,350.9 ms` (`94.8 tok/s`), `256` tok = `4,544.7 ms` (`56.3 tok/s`).*

---

## 3. Explicit Answers to All 18 Final Report Questions

1. **What is the exact cache layout and memory cost?**
   Contiguous FP32 `[n_layer=30, kv_cap, n_head_kv=3, head_dim=64]` for `K` (post-RoPE) and `V` (raw), `768 B/pos/layer`, **`46,080` bytes/token** (`5.63 MiB` at `cap=128`, `11.25 MiB` at `256`, `22.50 MiB` at `512`, `45.00 MiB` at `1024`; `kv-alloc` takes `25–183 µs`; peak RSS at `cap=1024`: `198.5 MB`).
2. **Can FORTHBrain correctly populate the cache from a prompt?**
   Yes — `model-cached-prefill` populates all 30 layers sequentially, skipping final RMSNorm & LM head on tokens `0..n-2` and computing logits only for `n-1`.
3. **Can FORTHBrain execute one new token without recomputing the preceding transformer states?**
   Yes — `model-cached-step` runs a single token at `pos = kv-len` through all 30 layers, attending over cached `[0..pos]` and committing `kv-len += 1` only after completion.
4. **Do cached keys and values agree with independent reference calculations?**
   Yes — under `model-use-portable`, **all 30 layers' cached K and V vectors and all 49,152 logits** match independent Python `SmolLM2CachedOracle` **`0.0` (bit-for-bit)**; under native defaults, every layer matches with `cos >= 0.995` (`logits cos = 0.99963`).
5. **Do cached and uncached FORTHBrain logits agree?**
   Yes — **`max_abs = 0.0` (bit-for-bit identical)** across all 9 tested sequence lengths `1, 2, 3, 4 (repeat), 8, 16, 32, 64, 128` and across `1T` and `4T`.
6. **How closely does cached execution agree with pinned `llama.cpp`?**
   `9/9` exact Top-1 agreement across `seq = 1..128`, cosine similarity **`0.99872–1.00000`** (`seq = 128`: `cos = 0.999982`, `10/10` Top-10 overlap).
7. **Does cached generation reproduce the earlier greedy-generation fixtures?**
   Yes — **`56/56` exact match** against both uncached FORTHBrain and pinned `llama.cpp` uncached (`chat_france_capital` 24/24, `raw_france_capital` 16/16, `chat_count_1_to_5` 16/16), and `51/56` against `llama.cpp` cached (step 19 `" history"` vs `" art"` traced to `llama.cpp` itself flipping a `0.074`-logit near-tie between batched GEMM and vecdot).
8. **How are stale caches identified, invalidated, and reconstructed?**
   `kv-sig` snapshots 11 cache-affecting neural XTs + `brain-map-addr`; any mismatch sets `kv-valid = 0` and rejects stale steps. `kv-invalidate` manually invalidates; `kv-reset` zeros used slots and clears `kv-len`; `kv-rebuild` replays saved `kv-hist-ids` under current neural definitions.
9. **Can neural interventions still be performed interactively?**
   Yes — verified in `examples/kv-cache-repl-demo.fs` ([repl-transcript.txt](repl-transcript.txt)): installing `damp-blk15-cached` (`0.5×` on `blk.15` output) triggers stale-cache rejection, rebuilds cleanly via `kv-rebuild`, produces the exact intervened output, and restores to reproduce all `16/16` baseline tokens identically.
10. **Can sampler behavior be replaced without unnecessary cache reconstruction?**
    Yes — `op-select-token`, `rng-uniform`, and sampling parameters are excluded from `kv-sig`; switching `sample-greedy` ↔ `sample-prob` preserves `kv-valid? = true` with zero cache rebuilds.
11. **What is the new time to first token?**
    `16.46 ms` (`5`-token raw prompt, `4T_lmhead`) and `191.32 ms` (`37`-token chat prompt, `4T_lmhead`, sequential prefill).
12. **What is the new incremental decode throughput?**
    **`225.3 tok/s`** (`raw_5p_16g`, `4T_lmhead`; `227.2 tok/s` `8T_lmhead`; **`259.4 tok/s`** at `ctx=5`) and **`128.1 tok/s`** (`chat_37p_16g`, `4T_lmhead`, **`22.3×`** faster than Exp 007B uncached `5.75 tok/s`).
13. **How does decode latency scale with context length?**
    Linearly with `ctx`: `3.86 ms` (`ctx=5`) → `6.62 ms` (`ctx=32`) → `9.99 ms` (`ctx=64`) → `16.65 ms` (`ctx=128`) → `29.73 ms` (`ctx=256`) → `56.59 ms` (`ctx=512`), adding `~108 µs` per cached token purely from portable scalar attention.
14. **What are the best measured worker configurations?**
    **`4T`–`8T` LM head only (`model-parallel-lmhead-on`)** wins decisively for cached decode (`85.2–85.9 ms` on `raw_5p_16g` vs `94.8 ms` `1T` and `111.2 ms` `4T_all`) because single-token block GEMVs (`6–20 µs`) sit below pthread barrier crossover while the `30 MiB` LM head scales strongly.
15. **What is the new performance gap relative to `llama.cpp`?**
    On `raw_5p_16g` incremental decode: `225–227 tok/s` vs `llama.cpp 1T` (`334 tok/s`, **`1.47×` gap**) and `llama.cpp 4T` (`605 tok/s`, **`2.66×` gap**). On `chat_37p_16g`: `128 tok/s` vs `llama.cpp 1T` (`334 tok/s`, `2.60×`) and `4T` (`600 tok/s`, `4.68×`), widening at `ctx = 512` solely because attention is still scalar Forth.
16. **What are the principal remaining performance bottlenecks?**
    **Portable scalar Forth `causal-gqa-attn-cached-f32` (`56.2%` at `ctx=37`, `81.2%` at `ctx=128`, `94.6%` at `ctx=512`)** — split evenly between scalar `dot-f32` (`43%`) and scalar weighted `V`-accumulation (`54%`), plus sequential single-token prefill vs `llama.cpp`'s batched GEMM.
17. **What should Experiment 007D investigate?**
    A Forth-authored ARM64 NEON cached GQA attention kernel (`op-attn-cached`) vectorizing `QK^T` dot products and `V`-accumulation (`~15–20×` attention speedup, targeting `~170–300 tok/s` across `ctx = 32..512`), plus NEON `RMSNorm`/`SwiGLU` if justified; see [next-experiment.md](next-experiment.md).
18. **Are we ready for practical neural activation research?**
    **Yes!** At `100–260 tok/s` cached generation (up to `ctx = 64`), bit-exact KV caching, stale-cache detection, seamless continuation, and live zero-restart `Defer` interventions across every layer and operation, FORTHBrain is already practical for interactive mechanistic interpretability and activation steering from the Forth REPL.
