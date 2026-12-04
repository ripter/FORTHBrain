# Experiment 009I.4A — Complete-Model Performance Characterization and Worker Scaling

- **Starting commit:** `07a838c45d89864ffcaf0f9031b5a96a563e9797`
- **Implementation commits:**
  - Milestone 1 (Qwen block tensor-ID cache & shared activation prep): `1144eb41fb3cc23e7e402777bf262b6dd44f7122`
  - Milestone 2 (worker-pool SSM DeltaNet/conv, small-M GEMV bypass, spin window): `5a7b8c8692df43bae8c52d15f4e4b79344d75cc5`
  - Milestone 3 (engine `fb-set-workers`, CLI `/workers`, focused regression tests): `972f3346e8d66bd69f7dd13c70d45fe3d08f2891`
- **Implementation and measurements:** Gemini Carbon Latest (`openrouter`, `~google/gemini-carbon-latest`; no Claude or Anthropic model or subagent used)
- **Development duration:** `2 h 46 min` (`2026-12-04T18:04:18Z` to `2026-12-04T20:50Z`, including the `28 min 01 s` full `246`-test broad regression run)
- **Archive and regression verification:** GPT-6.2 Sol (`openai`, `gpt-6.2-sol`) verified `28/28` selected tests and archive checksums at `af80e66`; Gemini Carbon Latest completed the full `246/246` `unittest discover` run (`0` failed, `0` errors, `0` skipped).
- **Hardware:** Apple M3 Max (`12` Performance + `4` Efficiency cores, `128 GiB` unified memory, measured CPU DRAM read ceiling `127.15 GB/s`)
- **Primary Brain:** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- **Secondary Brain:** `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, SHA-256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
- **Pinned independent reference:** `llama.cpp` `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU-only, `GGML_METAL=OFF`, `GGML_BLAS=OFF`, `GGML_NATIVE=ON`)

## Executive Summary

Complete-model profiling and hardware-topology scaling characterization of FORTHBrain on Apple M3 Max identified why interactive `Qwen3.8-27B` inference previously ran at `~1.0–1.14 tokens/s` and delivered a **validated `3.18x–3.21x` sustained decode speedup (`1.14 -> 3.61–3.63 tokens/s`)**, a **`2.95x–3.00x` prompt prefill and TTFT speedup (`1.32 -> 3.91–3.94 tokens/s`)**, and a **`3.04x` end-to-end interactive CLI session speedup (`81.03 s -> 26.69 s` on the exact `009I.3` 2-turn COBALT session)** with **zero new assembly kernels**, **zero increase in memory footprint (`29.75 GB` RSS)**, and **bit-for-bit identical numerical outputs** across all worker counts.

On `Qwen3.8-27B` single-token CPU decode, FORTHBrain at **10 workers** (`277.1 ms/token`, `3.61 tokens/s`, `29.75 GB` RSS, `0.074 s` load) reaches **`84.7%` of the Apple M3 Max CPU's physical `127.15 GB/s` DRAM read floor (`234.6 ms/token`)** and is **`1.32x` faster than pinned 12-thread `llama.cpp` CPU (`366.6 ms/token`, `2.73 tokens/s`, `56.17 GB` RSS, `11.56 s` repack load)** while using **nearly half the RAM**. Conversely, pinned `llama.cpp` remains **`2.04x` faster on multi-token batched `27B` prefill** (`8.05` vs `3.94 tokens/s` via GEMM) and **`1.20x` faster on `0.8B` decode** (`85.5` vs `71.2 tokens/s`).

On `Qwen3.5-0.8B`, decode throughput improves from **`15.70 tokens/s`** (`gforth`, `1w`) / **`48.12 tokens/s`** (prior `8w` baseline) to **`71.17 tokens/s`** (`14.05 ms/token` total; **`76.48 tokens/s` / `13.07 ms/token` forward-only**, **`4.53x` faster** than `gforth 1w` and **`1.48x` faster** than the prior `009H.1` 8-worker best), while sequential prefill improves from `27.95` to **`108.58–111.44 tokens/s`** (`3.88x–3.99x`).

---

## 1. Before / After Headline Measurements

| Workload & Metric | Before (`009I.3` CLI config: `gforth`, `1w`) | Intermediate (`gforth-fast`, `10w`/`8w` pre-opt) | After (`009I.4A`: `gforth-fast`, `10w` 27B / `8w` 0.8B) | Speedup (After vs. Before) |
|---|---:|---:|---:|---:|
| **`27B` W2 Short (`13` prompt + `10` gen) Decode** | `1.14 tok/s` (`880.0 ms/tok`) | `3.31 tok/s` (`301.7 ms/tok`) | **`3.61 tok/s` (`277.1 ms/tok`)** | **`3.18x`** |
| **`27B` W2 Short (`13` tok) Prefill / TTFT** | `1.32 tok/s` (`9.82 s` TTFT) | `3.55 tok/s` (`3.66 s` TTFT) | **`3.91 tok/s` (`3.33 s` TTFT)** | **`2.95x`** |
| **`27B` W2 Total Turn Wall Time** | `17.73 s` | `6.38 s` | **`5.82 s`** | **`3.04x`** |
| **`27B` W3 Moderate (`55` prompt + `8` gen) Prefill** | `1.32 tok/s` (`41.80 s` TTFT) | `3.60 tok/s` (`15.27 s` TTFT) | **`3.94 tok/s` (`13.96 s` TTFT)** | **`3.00x`** |
| **`27B` W3 Moderate Decode** | `1.13 tok/s` (`884.1 ms/tok`) | `3.34 tok/s` (`299.6 ms/tok`) | **`3.63 tok/s` (`275.1 ms/tok`)** | **`3.21x`** |
| **`27B` CLI 2-Turn `"COBALT"` Session (`cli.fs`)** | `81.03 s` (`28.69 s` + `46.16 s` prefills) | — | **`26.69 s` (`9.34 s` + `15.99 s` prefills)** | **`3.04x`** |
| **`27B` Max RSS / Peak Dirty Footprint (`cap=128`)** | `29.75 GB` / `236.1 MB` | `29.75 GB` / `223.1 MB` | **`29.75 GB` / `225.0 MB`** | `1.00x` (unchanged) |
| **`0.8B` W2 Short (`13` prompt + `12` gen) Decode** | `15.70 tok/s` (`63.7 ms/tok`) | `48.12 tok/s` (`20.8 ms/tok`) | **`71.17 tok/s` (`14.05 ms/tok`)** | **`4.53x`** (`1.48x` vs 8w) |
| **`0.8B` W2 Short (`13` tok) Prefill / TTFT** | `27.95 tok/s` (`468.4 ms`) | `63.54 tok/s` (`205.5 ms`) | **`108.58 tok/s` (`120.6 ms`)** | **`3.88x`** (`1.71x` vs 8w) |
| **`0.8B` W3 Moderate (`55` tok) Prefill** | `29.17 tok/s` (`1,885.4 ms`) | — | **`111.44 tok/s` (`493.6 ms`)** | **`3.82x`** |

All raw samples, medians, IQRs, and `/usr/bin/time -l` counters are archived in [`baseline-performance.json`](baseline-performance.json) and [`optimization-results.json`](optimization-results.json).

---

## 2. Cold vs. Warm Execution and Context Capacities

- **Cold vs. Warm (`27B`, `nw=1`, `gforth`, Token `760`):**
  - **NVMe SSD-cold (Pass 0):** `33.82 s` (`1,681,339` hard page faults reading `27.55 GB` from SSD).
  - **OS-cache-warm / fresh-process-cold (Pass 0):** `2.49–2.85 s` (`1,817,810` soft `page reclaims` mapping 16 KiB pages into process page tables, `1.12 s` kernel `sys` time; drops to `~0.60 s` at `10` workers).
  - **In-process warm (Passes 2–5):** `876.4 ms` (`gforth 1w`) / `804.8 ms` (`gforth-fast 1w`) / **`274.3 ms` (`gforth-fast 10w`)** with `< 0.8%` spread.
- **Context capacities (`Qwen3.8-27B`, `16` full-attention KV layers + `48` fixed-size recurrent layers):**
  - `cap = 128`: `alloc = 174.8 MB`, `reset = 0.72 ms`, `RSS = 29.75 GB`, `footprint = 223.1 MB`.
  - `cap = 2048` (CLI default): `alloc = 426.5 MB`, `reset = 1.78 ms`, `RSS = 30.00 GB`, `footprint = 475.0 MB`.
  - `cap = 4096` (`CGEN-MAX-CONTEXT`): `alloc = 695.0 MB`, `reset = 2.92 ms`, `RSS = 30.27 GB`, `footprint = 743.6 MB`.
  - **Long-context attention scaling (`16` layers total):** `op-attn-cached` takes `0.06 ms` (`L=1`), `1.52 ms` (`L=64`), `12.0 ms` (`L=512`), `48.9 ms` (`L=2048`), and **`171.3 ms` (`L=4096`)** because `causal-gqa-attn-cached-neon-stages` is single-threaded and uses portable `softmax-f32`.

---

## 3. Complete-Model Component Profile (`Qwen3.8-27B` Decode Step at `pos=13`)

Full tables are in [`complete-model-profile.json`](complete-model-profile.json) and [`active-operations.json`](active-operations.json).

| Component | Active Implementation (Final `10w`) | Calls / Token | `gforth 1w` (`875.4 ms`) | `gforth-fast 8w` Pre-Opt (`304.8 ms`) | `gforth-fast 10w` Final (`282.4 ms`*) | Final Share |
|---|---|---:|---:|---:|---:|---:|
| **`Q8_0` GEMV (`op-matvec-q8_0`, `24.62 GB`)** | `pool-gemv-q8_0` (`fused2`, `M<=64` serial) | `448` | `504.24 ms` | `211.39 ms` (`M=48`: `2.82 ms`) | **`209.89 ms`** (`M=48`: **`0.67 ms`**) | **`74.3%`** |
| **`BF16` GEMV (`op-matvec-bf16`, `4.89 GB`)** | `pool-gemv-bf16` (`fused2`, incl. `21.4 ms` vocab) | `49` | `254.02 ms` | `43.27 ms` | **`42.44 ms`** | **`15.0%`** |
| **SwiGLU (`op-silu-mul`, `1.41M` elems)** | `silu-mul-f32` *(portable Forth)* | `112` | `46.20 ms` | `11.28 ms` | **`11.55 ms`** | **`4.1%`** |
| **RMSNorm (`op-rmsnorm`, main + per-head)** | `rms-norm-f32` *(portable Forth)* | `2,881` | `20.47 ms` | `6.04 ms` | **`6.32 ms`** | **`2.2%`** |
| **DeltaNet state update (`op-ssm-delta`, `302 MB` R/W)** | **`pool-ssm-delta`** *(NEON across workers)* | `48` | `17.89 ms` | `17.88 ms` *(1-thread!)* | **`3.62 ms`** (**`5.0x` faster**) | **`1.3%`** |
| **Causal `conv1d` (`op-ssm-conv`)** | **`pool-ssm-conv`** *(NEON across workers)* | `48` | `4.81 ms` | `5.09 ms` *(1-thread!)* | **`2.15 ms`** (**`2.4x` faster**) | **`0.8%`** |
| **Residual `vec-add-f32`** | `vec-add-f32` *(portable Forth)* | `128` | `6.38 ms` | `2.11 ms` | **`2.10 ms`** | **`0.7%`** |
| **Tensor-ID lookup (`q35-tid` -> `q35-ftid/rtid`)** | **Cached `O(1)` table** | `1,264` | `11.58 ms` | `2.58 ms` | **`~0.02 ms`** (**eliminated**) | **`0.01%`** |
| **`Q8_0` activation quant (`op-quant-q8_0`)** | `quantize-f32>q8_0-forth-neon` *(shared `x`)* | `448 -> 240` | `0.60 ms` | `1.06 ms` | **`0.55 ms`** | **`0.2%`** |
| **Recurrent L2 norm + `op-sigmoid-mul` + RoPE + attn** | Mixed (`attn` NEON, rest portable) | `1,600` | `6.65 ms` | `2.14 ms` | **`2.38 ms`** | **`0.8%`** |
| **Embedding (`dequant-q8_0-row`) + inactive hooks** | Portable (`64 µs` / `1 µs`) | `1` / `193` | `0.07 ms` | `0.02 ms` | **`0.01 ms`** | **`<0.01%`** |
| **Greedy / Top-40 sampler (outside `arch-step`)** | `sample-greedy` / `sample-prob` *(portable)* | `1` | `4.10 / 5.26 ms` | `0.94 / 1.12 ms` | **`0.88 / 1.13 ms`** | — |

*\*Uninstrumented median decode step at `spin = 30000` is **`276.0 ms` forward (`277.1 ms` with greedy sample)**.*

---

## 4. Worker Scaling and Memory Bandwidth (`1` to `16` Workers)

Complete data in [`worker-scaling-results.json`](worker-scaling-results.json) and [`memory-bandwidth-results.json`](memory-bandwidth-results.json).

| Workers (`nw`) | Hardware Placement (`12P + 4E`) | `27B` Prefill (`tok/s`) | `27B` Decode (`ms/tok`) | `27B` Decode (`tok/s`) | `27B` Logical Weight BW (`GB/s` / `%` of `127.15 GB/s` DRAM) | `0.8B` Prefill (`tok/s`) | `0.8B` Decode (`ms/tok`) | `0.8B` Decode (`tok/s`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | 1 P-core (serial native) | `1.45` | `812.7` | `1.23` | `36.3 GB/s` (`28.6%`) | `35.0` | `53.58` | `18.66` |
| **2** | 2 P-cores | `2.63` | `442.3` | `2.26` | `66.8 GB/s` (`52.5%`) | `61.6` | `29.22` | `34.23` |
| **4** | 4 P-cores (1 cluster) | `3.54` | `315.8` | `3.17` | `93.5 GB/s` (`73.5%`) | `86.9` | `18.91` | `52.87` |
| **6** | 1 full 6-P-core L2 cluster | `3.74` | `289.0` | `3.46` | `102.2 GB/s` (`80.3%`) | `102.3` | `15.28` | `65.45` |
| **8** | 2 P-core clusters (**`0.8B` optimal**) | `3.86` | `278.8` | `3.59` | `105.9 GB/s` (`83.3%`) | **`108.6`** | **`14.05`** | **`71.17`** |
| **10** | 10 P-cores, 2 free (**`27B` optimal**) | **`3.91`** | **`277.1`** | **`3.61`** | **`106.6 GB/s` (`83.8%`)** *(GEMVs: `116.8 GB/s` = `91.9%`)* | `106.8` | `14.31` | `69.89` |
| **12** | All 12 P-cores (OS contention) | `3.83` | `283.2` | `3.53` | `104.3 GB/s` (`82.0%`) | `103.1` | `15.63` | `63.98` |
| **16** | 12P + 4E (E-core stragglers) | `3.54` | `304.5` | `3.28` | `97.0 GB/s` (`76.3%`) | `51.9` | `24.09` | `41.51` |

---

## 5. CPU-Only Comparison Against Pinned `llama.cpp` (`fe14cad5`)

Full results (including both `use_extra_bufts = true` repacked weights and `use_extra_bufts = false` zero-copy `mmap`) are in [`llama-cpp-comparison.json`](llama-cpp-comparison.json). No GPU/Metal build was executed.

| Model & Engine Configuration (CPU-only) | Threads / Workers | Load Time | Max RSS | W2 Prefill (`13` tok) | W3 Prefill (`55` tok) | W2 Sustained Decode |
|---|---:|---:|---:|---:|---:|---:|
| **`27B` FORTHBrain (`009I.4A`, zero-copy `mmap`)** | **`1`** | **`0.08 s`** | **`29.75 GB`** | **`8.94 s`** (`1.45/s`) | **`36.92 s`** (`1.49/s`) | **`812.7 ms/tok` (`1.23 tok/s`)** |
| `27B` `llama.cpp` (default CPU repack) | `1` | `8.66 s` | `56.17 GB` | `13.59 s` batch / `15.93 s` seq | — | `2,014.5 ms/tok` (`0.50 tok/s`) |
| **`27B` FORTHBrain (`009I.4A`, zero-copy `mmap`)** | **`10`** | **`0.07 s`** | **`29.75 GB`** | `3.33 s` seq (`3.91/s`) | `13.95 s` seq (`3.94/s`) | **`277.1 ms/tok` (`3.61 tok/s`)** |
| `27B` `llama.cpp` (default CPU repack) | `10` | `11.56 s` | `55.74 GB` | **`1.91 s` batch (`6.82/s`)** / `4.00 s` seq | **`6.84 s` batch (`8.05/s`)** / `16.56 s` seq | `399.6 ms/tok` (`2.50 tok/s`) |
| `27B` `llama.cpp` (default CPU repack, best decode) | `12` | `11.56 s` | `55.74 GB` | **`1.67 s` batch (`7.77/s`)** / `3.76 s` seq | — | `366.6 ms/tok` (`2.73 tok/s`) |
| `27B` `llama.cpp` (`repack=0`, zero-copy `mmap`) | `10` | `1.13 s` | `31.54 GB` | `2.15 s` batch / `4.05 s` seq | — | `402.3 ms/tok` (`2.49 tok/s`) |
| **`0.8B` FORTHBrain (`009I.4A`, zero-copy `mmap`)** | **`8`** | **`0.06 s`** | **`1.25 GB`** | `119.7 ms` seq (`108.6/s`) | `493.6 ms` seq (`111.4/s`) | `14.05 ms/tok` (`71.2 tok/s`; `13.07 ms` fwd) |
| `0.8B` `llama.cpp` (default CPU repack) | `8` | `0.24 s` | `1.67 GB` | **`27.8 ms` batch (`468/s`)** / `102.1 ms` seq | **`87.7 ms` batch (`627/s`)** / `412.6 ms` seq | **`11.70 ms/tok` (`85.5 tok/s`)** |

**Summary of comparison:**
- **Where FORTHBrain is faster:** On `Qwen3.8-27B` single-token decode across **every thread count** (`2.46x` faster at `1` thread, **`1.32x` faster** comparing FORTHBrain's `10`-worker `3.61 tok/s` against `llama.cpp`'s best `12`-thread `2.73 tok/s`, and **`1.45x` faster** at equal `10` threads), on `27B` sequential prefill (`3.94` vs `3.32 tok/s`), on model load (`0.07 s` vs `11.56 s`), and on RAM (`29.75 GB` vs `55.74–56.17 GB`), because `4.89 GB` (`16.6%`) of `Qwen3.8-27B` is `BF16` where FORTHBrain's Forth-authored ARM64 NEON `BF16` GEMV vastly outperforms `llama.cpp`'s scalar `ggml_vec_dot_bf16`.
- **Where `llama.cpp` is faster:** On multi-token batched prompt prefill (`2.04x` faster on `27B` W3 via GEMM; `5.6x` faster on `0.8B` W3) and on `Qwen3.5-0.8B` decode (`85.5` vs `71.2 tok/s`, where zero `BF16` weights exist and C++ graph execution avoids Gforth's remaining `~2.5 ms/token` portable elementwise/sampling overhead).

---

## 6. Numerical Correctness, Conversation Prefill, and Launch Instructions

- **Numerical correctness ([`numerical-correctness-results.json`](numerical-correctness-results.json)):**
  - `27B` `precision` native `1w` vs. `10w` at `pos=0` (`tok=760`): **0 byte differences** across all `20,480` hidden bytes and all `993,280` logit bytes (`top1 = 2614`).
  - `27B` `reference` profile (`FORTHBRAIN_PORTABLE_CORE=1`) at `pos=0` (`tok=760`): **`100%` SHA-256 byte-identical** to R001/R001.M (`d6aa798f...` hidden, `4c9707b1...` logits).
  - Greedy token sequences on W2 and W3 match across all tested worker counts (`1..16`) and match pinned `llama.cpp` token-for-token on both `27B` and `0.8B`.
  - Historical R001 scientific qualifications, `0.8B` pure-Forth F03 (`16/19`), and `27B` multi-token Stage D / Gate E status remain unchanged and unrelaxed.
- **Conversation prefill ([`conversation-prefill-analysis.md`](conversation-prefill-analysis.md)):** `68.5%` of 5-turn chat prefill (`81.8%` by Turn 5) reprocesses already-committed prefix tokens; incremental prefix continuation + one `156.9 MB` pre-assistant recurrent checkpoint is prioritized as `009I.4B` (`~5.5x` Turn-5 TTFT speedup).
- **Recommended launch ([`recommended-runtime-configuration.md`](recommended-runtime-configuration.md)):**
  ```sh
  FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009" FORTHBRAIN_WORKERS=10 gforth-fast cli.fs
  ```
  Then `/context 256`, `/load-experimental-27b /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`, `/thinking off`.
- **Regressions and archive integrity ([`regression-results.json`](regression-results.json)):**
  - Pre-existing discovered test count: `241` (`220` at `009I.3` + `7` `009I.3A` + `7` `009I.3A.1` + `7` `009I.3A.2`), plus `5` new `009I.4A` tests = **`246` tests**.
  - Broad `unittest discover`: **`246` attempted, `246` passed, `0` failed, `0` errors, `0` skipped** (`1,681.05 s`).
  - All **`883` historical archive files** match their starting SHA-256 checksums (`c81b799b...` manifest unchanged), and both pre-existing untracked recovery drafts remain untracked and byte-identical.

---

## 7. Deliverables Index

- [`environment.json`](environment.json) · [`benchmark-methodology.md`](benchmark-methodology.md) · [`baseline-performance.json`](baseline-performance.json)
- [`active-operations.json`](active-operations.json) · [`complete-model-profile.json`](complete-model-profile.json)
- [`worker-scaling-results.json`](worker-scaling-results.json) · [`memory-bandwidth-results.json`](memory-bandwidth-results.json)
- [`numerical-correctness-results.json`](numerical-correctness-results.json) · [`optimization-results.json`](optimization-results.json)
- [`llama-cpp-comparison.json`](llama-cpp-comparison.json) · [`conversation-prefill-analysis.md`](conversation-prefill-analysis.md)
- [`recommended-runtime-configuration.md`](recommended-runtime-configuration.md) · [`regression-results.json`](regression-results.json)
- [`investigation-log.md`](investigation-log.md) · [`next-experiment.md`](next-experiment.md)
- [Original benchmark and test captures](evidence/) · [Benchmark and evidence-generation sources](tools/)
