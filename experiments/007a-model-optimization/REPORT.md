# Experiment 007A — Complete-Model Numerical Optimization (`SmolLM2-135M-Instruct-Q4_0.gguf`)

## 1. Executive Summary

Experiment 007A eliminates all three dominant numerical bottlenecks identified by Experiment 007 — `Q8_0 × Q8_0` tied vocabulary projection, `Q4_1 × Q8_1` FFN down projections (`blk.0, blk.1, blk.10`), and `FP32 → Q8_0 / Q8_1` activation quantization — using **Forth-authored ahead-of-time ARM64 NEON+SDOT kernels** integrated cleanly through existing Standard Forth `DEFER` boundaries and Experiment 003A's pure-Forth persistent worker pool (`pool-gemv-ex`), while preserving 100% of Experiment 007's portable reference paths and zero-restart interactive programmability.

Key measured outcomes on Apple M3 Max (`gforth 1.0.2 arm64`, macOS, AC power, `15` samples/config, zero thermal throttling):

1. **Forth-Authored Microkernels Beat or Match Optimized C & Pinned GGML**:
   - **Real `token_embd.weight` `Q8_0 × Q8_0` (`49,152 × 576`, `30.08 MiB`)**: Forth NEON `fused2` runs in **`446.5 µs` (`1T`)** — faster than optimized C `fused4` (`456.2 µs`), pinned GGML `vecdot` (`576.1 µs`, `1.29×`), and pinned GGML `ggml_mul_mat 1T` (`631.2 µs`, `1.41×`)! Via Forth `pool-gemv-q8_0`, it scales to **`151.4 µs` at `12T`** (`198.6 GB/s`), beating pinned GGML `ggml_mul_mat 8T` (`161.9 µs`).
   - **Real `blk.0.ffn_down.weight` `Q4_1 × Q8_1` (`576 × 1536`)**: Forth NEON `fused4` runs in **`19.83 µs` (`1T`)** (`fused2`: `20.66 µs`) — faster than pinned GGML `vecdot` (`23.88 µs`, `1.20×`) and `ggml_mul_mat 1T` (`27.32 µs`, `1.38×`), within `4.6%` of optimized C `fused4` (`18.96 µs`). Via Forth `pool-gemv-q4_1`, `4T` reaches **`5.75 µs`** (`3.62×` scaling), beating pinned GGML `ggml_mul_mat 4T` (`7.57 µs`, `1.32×`).
   - **Forth NEON `FP32 → Q8_0` & `Q8_1` Quantizers**: **bit-for-bit identical** to portable Forth, optimized C NEON, Python oracle, and pinned ARM64 GGML NEON across all tie/edge cases; **`89.5 ns` (`K=576`)** and **`238.9 ns` (`K=1536`)** (`44.3×` faster than portable Forth; within `12%–13%` of GGML NEON).
2. **`14.5×` End-to-End Single-Token Speedup — Beating `1T` Pinned `llama.cpp`**:
   - Complete uncached 30-layer `SmolLM2-135M` forward pass (`seq = 1, last_pos`) dropped from **`46.25 ms` (Stage 0)** → `8.19 ms` (`Stage 1: +Q8_0`, `5.65×`) → `4.38 ms` (`Stage 2: +Q4_1`, `10.56×`) → **`3.60 ms` (`Stage 3: +NEON quant, 1T`, `12.85×`)** → **`3.155 ms` (`Stage 3 + 4T LM head`, `14.50×`)** — **faster than single-threaded pinned `llama.cpp` (`3.312 ms`)** and within `1.51×` of `4T` pinned `llama.cpp` (`2.085 ms`)!
   - Multi-token uncached prefill (`last_pos`): `seq = 8` dropped from `98.65 ms` → **`19.46 ms` (`5.06×`, `4T_All`)**; `seq = 32` dropped from `332.13 ms` → **`100.06 ms` (`3.32×`, `4T_All`)**. All-position `seq = 8, 1T` dropped from `442.6 ms` → **`30.63 ms` (`14.4×`)**.
3. **Improved Full-Model Accuracy & Preserved Programmability**:
   - All 11 deterministic fixtures (`seq = 1..32`, repeated, vocab boundaries) pass with **`11/11` exact Top-1 token agreement** against pinned `llama.cpp` (up from `10/11` in Exp 007!), cosine similarity **`0.99872`–`1.00000`**, `4/5`–`5/5` Top-5 overlap, and `8/10`–`10/10` Top-10 overlap!
   - Portable reference path (`model-use-portable`) remains selectable live in the REPL and reproduces the FP64 Python oracle **`max_abs = 0.0` (bit-for-bit)**.
   - Single-session localized `blk.15` intervention (`examples/model-opt-repl-demo.fs`, [repl-transcript.txt](repl-transcript.txt)) shifts logits by `max_abs = 10.41` (`rms = 2.87`) and restores native baseline logits **bit-identically (`max_abs = 0.0`)**.

---

## 2. Microkernel Performance Comparison (`summary-results.csv`, `15` Samples Each)

Every timed buffer was independently validated before timing (`benchmark-buffer-validation.json`, all passed).

### 2.1 `Q8_0 × Q8_0` GEMV (Median Latency)

| Matrix Shape | Forth `rowloop` `1T` | Forth `fused2` `1T` | Forth `fused4` `1T` | Opt C `fused4` `1T` | GGML `vecdot` `1T` | GGML `mul_mat` `1T` | Forth Pool `4T` / `8T` / `12T` | GGML `mul_mat` `4T` / `8T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real `token_embd` `49152×576`** | `547.2 µs` | **`446.5 µs`** | `450.1 µs` | `456.2 µs` | `576.1 µs` | `631.2 µs` | `216.6` / `178.1` / **`151.4 µs`** | `198.6` / `161.9 µs` |
| `576 × 576` | `6.68 µs` | `5.54 µs` | **`5.18 µs`** | `5.29 µs` | `6.73 µs` | `10.74 µs` | — | — |
| `1536 × 576` | `17.43 µs` | `14.66 µs` | **`13.87 µs`** | `14.30 µs` | `17.96 µs` | `23.07 µs` | — | — |
| `4096 × 4096` | `342.5 µs` | **`301.1 µs`** | `311.6 µs` | `306.8 µs` | `361.1 µs` | `343.3 µs` | — | `91.2` / `49.5 µs` |

### 2.2 `Q4_1 × Q8_1` GEMV (Median Latency)

| Matrix Shape | Forth `rowloop` `1T` | Forth `fused2` `1T` | Forth `fused4` `1T` | Opt C `fused4` `1T` | GGML `vecdot` `1T` | GGML `mul_mat` `1T` | Forth Pool `2T` / `4T` / `8T` | GGML `mul_mat` `4T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real `blk.0.ffn_down` `576×1536`** | `22.65 µs` | `20.66 µs` | **`19.83 µs`** | `18.96 µs` | `23.88 µs` | `27.32 µs` | `10.85` / **`5.75`** / `9.89 µs` | `7.57 µs` |
| Synthetic `2048 × 2048` | `106.49 µs` | `98.03 µs` | **`94.37 µs`** | `88.74 µs` | `112.06 µs` | `115.43 µs` | — | `30.94 µs` |

### 2.3 Activation Quantizers (`FP32 → Q8_0` & `Q8_1`, Median Latency, All Bit-Exact)

| Format & Length | Portable Forth (Exp 006) | Forth NEON (`libforth_quantize`) | Opt C NEON | Pinned GGML NEON | Speedup vs Portable |
|---|---:|---:|---:|---:|---:|
| `Q8_0`, `K = 576` | `3,966 ns` | **`89.5 ns`** | `79.8 ns` | `79.2 ns` | **`44.3×`** |
| `Q8_0`, `K = 1536` | `10,613 ns` | **`238.9 ns`** | `212.7 ns` | `212.0 ns` | **`44.4×`** |
| `Q8_1`, `K = 576` | — | **`107.6 ns`** | `98.6 ns` | `97.7 ns` | — |
| `Q8_1`, `K = 1536` | `11,772 ns` | **`291.4 ns`** | `263.7 ns` | `260.5 ns` | **`40.4×`** |

---

## 3. Incremental Optimization Stage Attribution & Complete-Model Scaling

> **Scope reminder:** All complete-model timings measure **uncached full-sequence forward passes** (recomputing all `seq` tokens from scratch), NOT cached autoregressive decode tokens/sec.

### 3.1 Optimization Stage Attribution (`optimization-stages.csv`, `last_pos`, `15` Samples)

| Stage | `seq = 1` Median (Speedup) | `seq = 8` Median (Speedup) | `seq = 32` Median (Speedup) |
|---|---:|---:|---:|
| `Stage0_Exp007_1T` (Fresh baseline) | `46.25 ms` (`1.00×`) | `98.65 ms` (`1.00×`) | `332.13 ms` (`1.00×`) |
| `Stage1_Q8_only_1T` (`+ Q8_0` native) | `8.19 ms` (**`5.65×`**) | `63.26 ms` (`1.56×`) | `294.25 ms` (`1.13×`) |
| `Stage2_Q8+Q41_1T` (`+ Q4_1` native) | `4.38 ms` (**`10.56×`**) | `34.52 ms` (`2.86×`) | `186.73 ms` (`1.78×`) |
| `Stage3_AllNative_1T` (`+ NEON quant`) | `3.60 ms` (**`12.85×`**) | `27.88 ms` (`3.54×`) | `153.66 ms` (`2.16×`) |
| `Stage3_4T_LMHead` (1T blocks + 4T LM head) | **`3.19 ms` (`14.50×`)** | `25.52 ms` (`3.87×`) | `143.45 ms` (`2.32×`) |
| `Stage3_4T_All` (4T all GEMVs) | `4.07 ms` (`11.38×`) | **`19.49 ms` (`5.06×`)** | **`100.06 ms` (`3.32×`)** |

### 3.2 Complete-Model Sweep vs. Pinned `llama.cpp` (`summary-results.csv`, `last_pos`)

| `seq_len` | FORTHBrain `1T` | FORTHBrain `par_lmhead` Best (`T`) | FORTHBrain `par_all` Best (`T`) | Pinned `llama.cpp` `1T` | Pinned `llama.cpp` `4T` | Pinned `llama.cpp` `8T` |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | `3.573 ms` | **`3.155 ms`** (`4T`) | `3.296 ms` (`2T`) | `3.312 ms` | `2.085 ms` | `2.353 ms` |
| **2** | `6.693 ms` | `6.033 ms` (`4T`) | **`5.995 ms`** (`2T`) | `5.598 ms` | `2.647 ms` | — |
| **8** | `27.381 ms` | `25.546 ms` (`12T`) | **`19.461 ms`** (`4T`) | `13.702 ms` | `4.734 ms` | `3.780 ms` |
| **16** | `62.808 ms` | `59.088 ms` (`12T`) | **`39.901 ms`** (`4T`) | `24.326 ms` | `7.522 ms` | — |
| **32** | `159.195 ms` | `145.704 ms` (`4T`) | **`105.141 ms`** (`4T`) | `47.153 ms` | `13.620 ms` | `8.998 ms` |

*All-position logits (`model_forward_all`):* `seq=1, 1T`: `3.63 ms`; `seq=8, 1T`: `30.63 ms` (`4T_lmhead`: `28.32 ms`, vs `llama.cpp 1T`: `15.11 ms`); `seq=32, 1T`: `168.04 ms` (`4T_lmhead`: `152.11 ms`, vs `llama.cpp 1T`: `54.13 ms`).
*Memory:* reusable scratch `1,477,028` B (`1.41 MiB` for `max_seq=32`); Gforth peak RSS `117.1 MB` (including `87.6 MiB` `mmap`'d Brain).

### 3.3 Post-Optimization Profiling Breakdown (`profiling-results.csv`)

| Component | `Stage3_AllNative_1T`, `seq=1` (`3.64 ms`) | `Stage3_4T_LMHead`, `seq=1` (`3.26 ms`) | `Stage3_4T_All`, `seq=32` (`103.5 ms`) |
|---|---:|---:|---:|
| Native `gate_up + qkvo + down` GEMVs | **`2.03 ms` (`55.9%`)** | **`1.97 ms` (`60.5%`)** | `23.09 ms` (`22.3%`) |
| Native `Q8_0` LM head (`49,152 × 576`) | `0.46 ms` (`12.7%`) | `0.25 ms` (`7.6%`) | `0.26 ms` (`0.25%`) |
| Native NEON activation quantization | **`0.017 ms` (`0.47%`)** | **`0.016 ms` (`0.48%`)** | **`0.66 ms` (`0.64%`)** |
| Portable Forth `causal_gqa_attn` | `0.13 ms` (`3.5%`) | `0.11 ms` (`3.4%`) | **`53.88 ms` (`52.1%`)** |
| Portable Forth `swiglu` | `0.35 ms` (`9.7%`) | `0.36 ms` (`10.9%`) | **`12.41 ms` (`12.0%`)** |
| Portable Forth `rmsnorm` (blocks + final) | `0.26 ms` (`7.2%`) | `0.19 ms` (`5.8%`) | `5.96 ms` (`5.8%`) |
| Portable Forth `rope` + `residuals` + `embd` | `0.20 ms` (`5.4%`) | `0.19 ms` (`5.7%`) | `6.81 ms` (`6.6%`) |

---

## 4. Explicit Answers to All 14 Final Report Questions

1. **How fast is native `Q8_0 × Q8_0` compared with optimized C and actual GGML?**
   On real `token_embd.weight` (`49,152 × 576`), Forth NEON `fused2` runs in `446.5 µs` (`1T`), beating optimized C `fused4` (`456.2 µs`), pinned GGML `vecdot` (`576.1 µs`), and pinned GGML `ggml_mul_mat 1T` (`631.2 µs`). Multi-threaded via Forth `pool-gemv-q8_0`, it reaches `151.4 µs` at `12T` (beating GGML `8T` `161.9 µs`). Forth NEON also beats both C and GGML at `1T` on `576×576`, `1536×576`, and `4096×4096`.
2. **How fast is native `Q4_1 × Q8_1` compared with optimized C and actual GGML?**
   On real `blk.0.ffn_down.weight` (`576 × 1536`), Forth NEON `fused4` runs in `19.83 µs` (`fused2`: `20.66 µs`) — `1.20×` faster than pinned GGML `vecdot` (`23.88 µs`), `1.38×` faster than GGML `ggml_mul_mat 1T` (`27.32 µs`), and within `4.6%` of optimized C `fused4` (`18.96 µs`). At `4T`, Forth `pool-gemv-q4_1` achieves `5.75 µs`, beating GGML `4T` (`7.57 µs`).
3. **Which matrix-vector implementations perform best on the actual model tensors?**
   `fused2` is fastest on large streaming `Q8_0` matrices (`token_embd.weight` `49,152 × 576`: `446.5 µs` vs `fused4` `450.1 µs`; `4096×4096`: `301.1 µs` vs `311.6 µs`), whereas `fused4` slightly wins on cache-resident shapes (`576×1536` `Q4_1`: `19.83 µs` vs `20.66 µs`, `576×576` `Q8_0`: `5.18 µs` vs `5.54 µs`).
4. **Which worker counts are most effective?**
   For `seq = 1`, hybrid **`4T` LM head only** (`model-parallel-lmhead-on`, `3.155 ms`) is best because tiny block projections (`6–20 µs`) lose to thread barrier latency while the `30 MiB` LM head benefits strongly from `4T–12T`. For `seq >= 8`, **`4T` across all GEMVs** (`model-parallel-all-on`: `19.46 ms` at `seq=8`, `100.06–105.14 ms` at `seq=32`) is fastest; `8T` and `12T` `par_all` regress from synchronization overhead on small per-token matrices.
5. **Are every timed input and output independently validated?**
   Yes — every microkernel shape, quantizer buffer, and competitor output was checked against independent Python oracles (`benchmark-buffer-validation.json`, `correctness-results.json`, all passed).
6. **Was activation quantization optimization justified?**
   Overwhelmingly yes: Stage-2 reprofiling showed portable activation quantization consumed `16.8%` (`720 µs`) at `seq=1` and `17.3%` (`5.69 ms`) at `seq=8`. Stage 3 cut it `44×` to `17.2 µs` (`0.47%`) at `seq=1`, saving `0.78 ms` (`seq=1`), `6.64 ms` (`seq=8`), and `33.1 ms` (`seq=32`).
7. **Does optimized activation quantization preserve the required numerical behavior?**
   Yes — both `quantize-f32>q8_0-forth-neon` and `quantize-f32>q8_1-forth-neon` are **100% bit-for-bit identical** to portable Forth, optimized C NEON, Python even-rounding oracle, and ARM64 GGML NEON across all 1,536 stress elements including exact `.5` ties, subnormals, and zero blocks.
8. **Do complete-model correctness and prediction comparisons still pass?**
   Yes — agreement actually **improved** to **`11/11` exact Top-1 token matches** against pinned `llama.cpp` (`cos = 0.99872`–`1.00000`, `4/5`–`5/5` Top-5 overlap), causal masking is bit-identical (`t = 0..2`), `1T` vs `4T`/`8T` are bit-identical, and `model-use-portable` remains **`0.0` bit-exact** vs Python oracle.
9. **Does interactive operation replacement still work?**
   Yes — verified in `examples/model-opt-repl-demo.fs` ([repl-transcript.txt](repl-transcript.txt)): localized `blk.15` damping (`0.5×`) shifts logits (`max_abs = 10.41`), restores bit-identically (`0.0`), and live switching between `model-use-portable` and `model-use-native` works seamlessly with zero restarts.
10. **What is the new complete-model latency?**
    Uncached `model-forward-last`: **`3.155 ms`** (`seq=1, 4T_lmhead`; `3.573 ms` `1T`), **`5.995 ms`** (`seq=2, 2T_all`), **`19.46 ms`** (`seq=8, 4T_all`), **`39.90 ms`** (`seq=16, 4T_all`), **`100.06–105.14 ms`** (`seq=32, 4T_all`).
11. **How much improvement is attributable to each optimization stage?**
    At `seq=1` (`46.25 ms` baseline): Stage 1 (`Q8_0`) saves `38.06 ms` (`5.65×`), Stage 2 (`+Q4_1`) saves another `3.81 ms` (`10.56×` cumulative), Stage 3 (`+NEON quant`) saves `0.78 ms` (`12.85×` cumulative), and `4T` LM head saves `0.41 ms` (`14.50×` cumulative). At `seq=32`, cumulative speedup reaches `3.32×` (`332.1 ms → 100.1 ms`).
12. **How does complete-model CPU performance now compare with pinned `llama.cpp`?**
    At `seq = 1`, FORTHBrain (`3.155 ms` `4T_lmhead`; `3.573 ms` `1T`) **beats `1T` pinned `llama.cpp` (`3.312 ms`)** and sits within `1.51×` of `4T` `llama.cpp` (`2.085 ms`). At `seq = 8..32`, FORTHBrain (`19.5 ms` / `105 ms`) trails `4T` `llama.cpp` (`4.73 ms` / `13.62 ms`) by `4.1×`–`7.7×` due to unvectorized portable Forth attention/SwiGLU (`64%` of `seq=32`) and token-by-token GEMV vs `llama.cpp`'s batched multi-token GEMM.
13. **What are the remaining measured bottlenecks?**
    At `seq=1`: native block GEMVs (`60.5%`), portable Forth scalar `swiglu` (`10.9%`), `rmsnorm` (`5.8%`), `attn` (`3.4%`), `residuals` (`3.4%`), `rope` (`2.3%`), and native LM head (`7.6%`). At `seq=32`: portable quadratic `causal_gqa_attn` (`52.1%`, `53.9 ms`) and `swiglu` (`12.0%`, `12.4 ms`), plus token-by-token GEMV weight rereads.
14. **Are we ready to implement autoregressive text generation?**
    **Yes!** At `3.155 ms` per single-token forward pass, adding a bounded per-layer KV cache and minimal pure-Forth BPE tokenizer/detokenizer (Experiment 008) will immediately unlock `~250–310 tok/s` interactive text generation in FORTHBrain; see [next-experiment.md](next-experiment.md).
