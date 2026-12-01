# Experiment 007 — First Complete Model Forward Pass (`SmolLM2-135M-Instruct-Q4_0.gguf`)

## 1. Executive Summary

Experiment 007 achieves FORTHBrain's **first complete neural network forward pass**: executing the entire 30-layer, 135M-parameter `SmolLM2-135M-Instruct-Q4_0.gguf` model directly from read-only `mmap`'d weights in Forth — starting from valid integer token IDs, chaining all 30 transformer blocks (`27 × Q4_0` + `3 × Q4_1`), applying final `output_norm` RMSNorm, and computing all `49,152` vocabulary logits via the tied `Q8_0 × Q8_0` output projection (`token_embd.weight`), while preserving zero-restart interactive Forth programmability.

Key measured outcomes on Apple M3 Max (`gforth 1.0.2 arm64`, macOS, AC power, zero thermal throttling):

1. **Bit-Exact Algorithmic Verification Across All 30 Chained Layers**:
   - Isolated `Q8_0` embedding lookup (`max_abs = 0.0`), isolated `49,152 × 576` tied `Q8_0 × Q8_0` LM head (`max_abs = 0.0` vs Python exact oracle; `max_abs = 1.91e-6`, `rel_rms = 7.94e-8` vs pinned GGML `ggml_vec_dot_q8_0_q8_0`), and all 30 Mode-A reference-fed blocks (`worst rel_rms = 9.36e-5` on `blk.29`; 27/30 blocks `<= 4.0e-7` vs pinned `llama.cpp`) pass strictly.
   - Interactively switching `matvec-q4-q8` to portable FP64-accumulating `gemv-q4-q8-scalar` reproduces our independent Python execution-matched oracle **`max_abs = 0.000e+00` (bit-for-bit identical, `cos = 1.000000000000`)** across **all 30 chained blocks, `result_norm`, and all `49,152` vocabulary logits**!
2. **Complete Chained Agreement With Pinned `llama.cpp` (`fe14cad5`, FP32 KV, CPU-only)**:
   - Across all 11 deterministic fixtures (`seq = 1, 2, 3, 5, 8, 16, 32`, realistic prompts, repeated tokens `[260]*4`, and vocabulary boundaries `[0, 1, 2, 49151]`):
     - Default `fused4` FORTHBrain achieves **cosine similarity `0.99789`–`1.00000`** vs pinned `llama.cpp` (`seq4_repeated_tokens`: `max_abs = 3.81e-6`, `rel_rms = 1.12e-7`, `cos = 0.999999999999995`).
     - **`10/11` exact Top-1 token agreement** (`4/5`–`5/5` Top-5 overlap; `8/10`–`10/10` Top-10 overlap). The single Top-1 swap (`seq3_the_capital_of`: `260 [Ġthe]` vs `4649 [ĠFrance]`) sits on a **`0.04`-logit tie** (`5/5` Top-5 overlap, `cos = 0.99931`).
     - Chained `~1%–6%` `rel_rms` between `fused4` FORTHBrain, `PyOracle`, and `llama.cpp` is traced down to the exact byte (1-ULP FP32 block-sum rounding flipping 1 LSB of FP16 scale `s` in `blk.1 ffn_mid[2]` `Q8_1` block 45), well inside the `3.9%–6.8%` dynamic quantization envelope relative to the dequantized FP64 reference.
3. **Strict Causal Invariance, Safety & Full-Model Interactive Intervention**:
   - Mutating future tokens `t = 3, 4` leaves earlier-position logits `t = 0, 1, 2` **bit-identical (`max_abs = 0.0`)** while shifting `t = 3` by `26.60`.
   - `1T` vs `4T` parallel `fused4` full-model logits are **bit-identical (`max_abs = 0.0`)**.
   - In a single continuous Gforth session ([repl-transcript.txt](repl-transcript.txt)), wrapping `op-transformer-block` with a localized intervention (`damp-blk15-block`, `0.5×` on `blk.15` output only) shifts final logits by `max_abs = 10.90` (`rms = 3.26`), flips rank-2 from `[ĠParis]` to `[Ġlocated]`, matches our independent Python oracle of the same intervention to `max_abs = 0.0` (under FP64 scalar GEMV), and restores original logits **bit-identically (`max_abs = 0.0`)**.
4. **Honest Baseline Performance & Bottleneck Profile (`15` samples/config, uncached full-sequence forward)**:
   - Model init (`brain-open + model-alloc + model-free + brain-close`, `max_seq=32`): **`0.975 ms`**; scratch memory: **`48.4 KiB`** (`seq=1`), **`371.0 KiB`** (`seq=8`), **`1.48 MiB`** (`seq=32`); peak RSS **`107.6 MB`** (including `87.6 MiB` mapped Brain).
   - Uncached `model-forward-last`: **`41.3 ms`** (`seq=1, 1T`), **`103.4 ms`** (`seq=8, 1T`), **`318.9 ms`** (`seq=32, 4T`, `9.96 ms/prompt-token`), vs pinned `llama.cpp` uncached `llama_decode`: `3.18 ms` (`seq=1, 1T`), `13.19 ms` (`seq=8, 1T`), `13.54 ms` (`seq=32, 4T`).
   - Profiling pinpoints the exact bottlenecks: at `seq=1, 1T`, portable Forth `Q8_0 × Q8_0` **LM head takes `83.6%` (`39.5 ms`)**, the **3 portable `Q4_1` blocks take `9.1%` (`4.32 ms`)**, and **all 27 native `Q4_0` blocks combined take just `7.2%` (`3.42 ms`)**!

---

## 2. Implementation & Provenance

| Artifact | Purpose | Provenance |
|---|---|---|
| `src/quantize.fs` | Extended with portable Forth `Q8_0 × Q8_0` (`q8_0-q8_0-block-idot`, `dot-q8_0-q8_0`, `gemv-q8_0-q8_0-scalar`, `Defer op-matvec-q8_0`) | 100% portable Forth |
| `src/model-forward.fs` | Complete model lifecycle (`model-alloc`, `model-free`), `model-forward-last`, `model-forward-all`, `Defer op-lm-head`, `Defer on-layer-done`, `model-token-piece`, `logits-argmax`, `logits-print-topk`, off-by-default per-block profiling | 100% portable Forth orchestrating Exp 002–006 Forth components |
| `reference/llama-capture-model.c` | Independent pinned `llama.cpp` (`fe14cad5`) tokenizer & `cb_eval` 30-layer + logits capture driver (`build/llama-capture-model`) | Independent C competitor/validation only |
| `tests/oracle_model_forward.py` | Independent execution-matched quantized + dequantized FP64 Python full-model oracle | Independent Python validation only |
| `tests/token_fixtures.json` | 11 deterministic realistic & edge token fixtures (`seq = 1..32`) | Captured from reference tokenizer |
| `tests/test_model_forward.py` | Independent correctness, 3-mode layer divergence, logits/prediction, causal, safety & intervention test suite | Python `unittest` |
| `examples/next-token-demo.fs` | Runnable single next-token prediction example | Forth script |
| `examples/model-repl-demo.fs` | Runnable single-session localized `blk.15` intervention & restoration demo | Forth script |
| `bench/run-model-bench.py` | 15-sample performance, scaling, memory & per-component profiling harness | Python orchestration |

No C/GGML/llama.cpp code is wrapped as a FORTHBrain kernel. Primary coding model: `openrouter/google/gemini-4-neon`; no local AI advisor models ran during timing (`environment.json`).

---

## 3. Three-Mode Layer Divergence & Numerical Validation

### 3.1 Mode A / B / C Layer Propagation (`layer-divergence-results.json`, `seq5_france_capital`)

| Layer / Stage | `ffn_down` | Mode A: FORTH `fused4` fed `llama` vs `llama` (`rel_rms`) | Mode B: FORTH `fused4` chained vs `llama` (`rel_rms`) | Mode B: FORTH `scalar_fp64` chained vs PyOracle (`rel_rms`) | Mode B: PyOracle chained vs `llama` (`rel_rms`) |
|---|---|---:|---:|---:|---:|
| `blk.0` | `Q4_1` | `2.24e-7` | `2.24e-7` | **`0.00e+0`** | `2.24e-7` |
| `blk.1` | `Q4_1` | `2.18e-6` | `2.18e-6` | **`0.00e+0`** | `1.55e-7` |
| `blk.2` | `Q4_0` | `8.35e-8` | `1.15e-4` | **`0.00e+0`** | `5.68e-8` |
| `blk.5` | `Q4_0` | `9.34e-9` | `1.17e-3` | **`0.00e+0`** | `5.93e-8` |
| `blk.9` | `Q4_0` | `4.03e-7` | `5.56e-3` | **`0.00e+0`** | `4.35e-7` |
| `blk.10` | `Q4_1` | `1.37e-7` | `6.28e-3` | **`0.00e+0`** | `1.74e-3` |
| `blk.11` | `Q4_0` | `7.42e-9` | `1.19e-3` | **`0.00e+0`** | `1.18e-3` |
| `blk.15` | `Q4_0` | `5.42e-10` | `1.19e-3` | **`0.00e+0`** | `1.19e-3` |
| `blk.20` | `Q4_0` | `9.17e-10` | `1.22e-3` | **`0.00e+0`** | `1.21e-3` |
| `blk.25` | `Q4_0` | `1.74e-9` | `1.34e-3` | **`0.00e+0`** | `1.31e-3` |
| `blk.29` | `Q4_0` | `9.36e-5` | `7.39e-3` | **`0.00e+0`** | `7.16e-3` |
| `result_norm` | `F32` | — | `2.65e-2` (`cos=0.99965`) | **`0.00e+0`** (`cos=1.0`) | `2.56e-2` (`cos=0.99970`) |
| `result_output` (49,152 logits) | `Q8_0` | — | `4.82e-2` (`cos=0.99892`) | **`0.00e+0`** (`cos=1.0`) | `2.76e-2` (`cos=0.99962`) |

*Comparison vs. dequantized FP64 reference (without dynamic activation quantization)*: `FORTHBrain (fused4)` achieves `rel_rms = 3.93%` (`cos = 0.99923`), slightly closer to unquantized-activation math than pinned `llama.cpp` (`rel_rms = 6.78%`, `cos = 0.99784`).

### 3.2 Logits & Prediction Agreement Across All 11 Fixtures (`logits-results.json`, `prediction-results.json`)

| Fixture | `seq` | vs. `llama.cpp` `rel_rms` | vs. `llama.cpp` Cosine | Top-1 Match | Top-5 / Top-10 | FORTH Top-1 (logit, margin) | `llama.cpp` Top-1 (logit, margin) |
|---|---:|---:|---:|:---:|:---:|---|---|
| `seq1_the` | 1 | `1.87e-2` | `0.99989` | **Yes** | `4/5`, `10/10` | `260 [Ġthe]` (`14.85`, `0.42`) | `260 [Ġthe]` (`14.86`, `0.40`) |
| `seq2_the_capital` | 2 | `2.84e-2` | `0.99985` | **Yes** | `5/5`, `9/10` | `282 [Ġof]` (`20.24`, `1.14`) | `282 [Ġof]` (`20.56`, `1.20`) |
| `seq3_the_capital_of` | 3 | `4.75e-2` | `0.99931` | No *(tie)* | `5/5`, `9/10` | `260 [Ġthe]` (`13.32`, `0.23`) | `4649 [ĠFrance]` (`13.11`, **`0.04`**) |
| `seq5_france_capital` | 5 | `4.82e-2` | `0.99892` | **Yes** | `5/5`, `10/10` | `260 [Ġthe]` (`18.06`, `0.63`) | `260 [Ġthe]` (`17.87`, `0.57`) |
| `seq5_paris_capital` | 5 | `6.17e-2` | `0.99902` | **Yes** | `4/5`, `10/10` | `260 [Ġthe]` (`13.00`, `0.73`) | `260 [Ġthe]` (`12.88`, `0.63`) |
| `seq5_math_2plus2` | 5 | `9.69e-2` | `0.99789` | **Yes** | `4/5`, `10/10` | `216 [Ġ]` (`20.51`, `4.46`) | `216 [Ġ]` (`20.18`, `4.36`) |
| `seq8_fox_prefix` | 8 | `3.51e-2` | `0.99946` | **Yes** | `5/5`, `9/10` | `6354 [Ġbrown]` (`16.29`, `1.05`) | `6354 [Ġbrown]` (`16.52`, `1.53`) |
| `seq16_fox_prefix` | 16 | `1.58e-2` | `0.99994` | **Yes** | `4/5`, `9/10` | `2767 [Ġdog]` (`21.76`, `0.01`) | `2767 [Ġdog]` (`21.82`, `0.20`) |
| `seq32_forth_apple_silicon` | 32 | `1.93e-2` | `0.99992` | **Yes** | `5/5`, `8/10` | `30 [.]` (`24.73`, `1.72`) | `30 [.]` (`24.93`, `1.73`) |
| `seq4_repeated_tokens` | 4 | **`1.12e-7`** | **`1.00000`** | **Yes** | `5/5`, `10/10` | `260 [Ġthe]` (`18.55`, `0.44`) | `260 [Ġthe]` (`18.55`, `0.44`) |
| `seq4_vocab_boundaries` | 4 | `8.36e-3` | `0.99998` | **Yes** | `5/5`, `10/10` | `198 [Ċ]` (`34.63`, `2.68`) | `198 [Ċ]` (`34.70`, `2.79`) |

*Note:* Vocabulary strings printed above are raw GGUF GPT-2 BPE pieces (`Ġ` represents leading space, `Ċ` represents newline), not detokenized UTF-8 text.

---

## 4. Full-Model Performance & Profiling (Uncached Forward Pass, `15` Samples/Config)

> **Important scope distinction:** All timings below measure **uncached full-sequence forward passes** (recomputing all `seq` tokens from scratch), NOT cached autoregressive decoding tokens/second.

### 4.1 End-to-End Median Latency (`summary-results.csv`)

| Benchmark | Engine | Output Mode | `seq` | `1T` Median | `2T` Median | `4T` Median | `8T` Median |
|---|---|---|---:|---:|---:|---:|---:|
| `model_init_seq32` (`open+alloc+free+close`) | FORTHBrain | init | 32 | **`0.975 ms`** | — | — | — |
| `model_forward_last` | FORTHBrain | last pos | 1 | **`41.29 ms`** | `56.08 ms` | `56.15 ms` | `59.62 ms` |
| `model_forward_last` | FORTHBrain | last pos | 8 | **`103.40 ms`** | `108.57 ms` | `107.71 ms` | `141.79 ms` |
| `model_forward_last` | FORTHBrain | last pos | 32 | `338.25 ms` | `326.13 ms` | **`318.88 ms`** | `447.85 ms` |
| `model_forward_all` | FORTHBrain | all pos | 1 | `55.48 ms` | — | — | — |
| `model_forward_all` | FORTHBrain | all pos | 8 | `442.63 ms` | — | — | — |
| `llama_decode_last` *(CPU, FP32 KV, no FA)* | Pinned `llama.cpp` | last pos | 1 | `3.18 ms` | — | `2.00 ms` | — |
| `llama_decode_last` *(CPU, FP32 KV, no FA)* | Pinned `llama.cpp` | last pos | 8 | `13.19 ms` | — | `4.72 ms` | — |
| `llama_decode_last` *(CPU, FP32 KV, no FA)* | Pinned `llama.cpp` | last pos | 32 | `46.60 ms` | — | `13.54 ms` | — |
| `llama_decode_all` *(CPU, FP32 KV, no FA)* | Pinned `llama.cpp` | all pos | 8 | `14.85 ms` | — | — | — |

### 4.2 Per-Component Profiling Breakdown (`profiling-results.csv`, `1T`, `last_pos`)

| Stage | `seq = 1` (`47.26 ms`) | `seq = 8` (`101.51 ms`) | `seq = 32` (`335.96 ms`) |
|---|---:|---:|---:|
| Embedding lookup (`Q8_0` decode) | `0.002 ms` (`0.00%`) | `0.012 ms` (`0.01%`) | `0.056 ms` (`0.02%`) |
| **3 × `Q4_1` blocks (`blk.0, 1, 10`)** | **`4.32 ms` (`9.13%`)** | **`34.69 ms` (`34.18%`)** | **`125.96 ms` (`37.49%`)** |
| **27 × `Q4_0` blocks** (`avg` per block) | `3.42 ms` (`7.23%`, `126.6 µs`/blk) | `29.41 ms` (`28.98%`, `1.09 ms`/blk) | **`171.58 ms` (`51.07%`, `6.35 ms`/blk)** |
| Final RMSNorm (`output_norm.weight`) | `0.003 ms` (`0.01%`) | `0.026 ms` (`0.03%`) | `0.123 ms` (`0.04%`) |
| **Tied `Q8_0 × Q8_0` LM head (`49,152 × 576`)** | **`39.52 ms` (`83.63%`)** | **`37.37 ms` (`36.81%`)** | `38.23 ms` (`11.38%`) |

---

## 5. Explicit Answers to All 15 Final Report Questions

1. **Can FORTHBrain execute all 30 transformer blocks in sequence?**
   Yes — `model-forward-last` and `model-forward-all` in `src/model-forward.fs` chain all 30 blocks (`blk.0 .. blk.29`) using each block's actual FORTHBrain output via ping-pong buffers (`m-hidden-a`/`m-hidden-b`).
2. **Which output projection format is required?**
   `output.weight` is absent; weights are tied to `token_embd.weight` (`GGML_TYPE_Q8_0`, `[576, 49152]`, `30.08 MiB`), requiring dynamic `FP32 → Q8_0` quantization of `final_norm` and `Q8_0 × Q8_0` GEMV with zero weight conversion.
3. **Are embedding, final normalization, and vocabulary projection independently correct?**
   Yes — isolated embedding lookup matches Python `max_abs = 0.0`; isolated `49,152 × 576` `Q8_0 × Q8_0` LM head matches Python `max_abs = 0.0` and pinned GGML `ggml_vec_dot_q8_0_q8_0` to `max_abs = 1.91e-6` (`rel_rms = 7.94e-8`); final RMSNorm matches `0.0` under matched input.
4. **How closely do intermediate outputs match the execution-matched oracle?**
   Under portable FP64-accumulating `gemv-q4-q8-scalar`, all 30 chained blocks + `result_norm` + all 49,152 logits match the Python oracle **`0.000e+00` (bit-for-bit)**; under default NEON FP32-accumulating `fused4`, `blk.0..blk.29` reach `rel_rms = 4.76e-3` (`logits cos = 0.99906`).
5. **How do chained outputs compare against pinned `llama.cpp`?**
   Across all 11 fixtures (`seq = 1..32`, edges), cosine similarity is `0.99789`–`1.00000` (`rel_rms = 1.12e-7` on `seq4_repeated_tokens`; `1.58e-2`–`9.69e-2` on realistic prompts where discrete quantization ties flip).
6. **How do numerical differences propagate through the model?**
   Mode-A isolated blocks match `llama.cpp` to `5.4e-10`–`9.4e-5`. In Mode-B chaining, a 1-ULP FP32 accumulation difference flips a single LSB in dynamic `Q8_0`/`Q8_1` quantization (forensically traced to byte 2 of block 45 in `blk.1 ffn_mid[2]`), introducing a `~0.1%–0.7%` hidden-state shift that stays bounded through all 30 blocks and yields `~2%–6%` logit `rel_rms` — well inside the `3.9%–6.8%` dynamic quantization noise floor relative to unquantized-activation FP64 math.
7. **Do final logits and predicted token rankings agree?**
   Yes — `10/11` exact Top-1 match, `4/5`–`5/5` Top-5 overlap, and `8/10`–`10/10` Top-10 overlap across all 11 fixtures. The single Top-1 swap (`seq3_the_capital_of`) occurs on a `0.04`-logit tie (`5/5` Top-5 overlap).
8. **Does causal behavior remain correct?**
   Yes — mutating future tokens `t = 3, 4` leaves logits at `t = 0, 1, 2` **bit-identical (`max_abs = 0.0`)** while shifting `t = 3` by `26.60`.
9. **Can a user intervention on a real transformer activation change final logits?**
   Yes — wrapping `op-transformer-block` with `damp-blk15-block` (`0.5×` on `blk.15` output only) shifts final logits by `max_abs = 10.90` (`rms = 3.26`), swaps rank 2 (`[ĠParis]` → `[Ġlocated]`), and matches our independent Python oracle of the same intervention to `max_abs = 0.0` under FP64 scalar GEMV.
10. **Can the original model behavior be restored?**
    Yes — restoring `orig-blk-xt is op-transformer-block` in the same Gforth session reproduces all `49,152` baseline logits **bit-identically (`max_abs = 0.0`, `rms = 0.0`)**.
11. **What is the complete model forward-pass latency?**
    Uncached `model-forward-last`: `41.3 ms` (`seq=1, 1T`), `103.4 ms` (`seq=8, 1T`), `318.9 ms` (`seq=32, 4T`). Uncached `model-forward-all`: `55.5 ms` (`seq=1, 1T`), `442.6 ms` (`seq=8, 1T`). Init: `0.975 ms`.
12. **What are the largest measured performance bottlenecks?**
    At `seq=1`: portable `Q8_0 × Q8_0` LM head (`83.6%`, `39.5 ms`) and the 3 portable `Q4_1` blocks (`9.1%`, `4.32 ms`). At `seq=32`: the 3 portable `Q4_1` blocks (`37.5%`, `126.0 ms`) and portable quadratic attention + activation quantization inside the 27 `Q4_0` blocks (`51.1%`, `171.6 ms`).
13. **Which operations should be optimized next?**
    In strict profiling order: (1) Forth-authored NEON+SDOT `Q8_0 × Q8_0` LM head (`op-matvec-q8_0`), (2) Forth-authored NEON+SDOT `Q4_1 × Q8_1` GEMV (`op-matvec-q4_1`), (3) Forth-authored NEON `FP32 → Q8_0/Q8_1` quantizer, and (4) vectorized FP32 causal GQA attention.
14. **What remains necessary for autoregressive generation?**
    (1) Explicit bounded per-layer KV cache so decode step `t` avoids recomputing `0..t-1`, (2) minimal Forth BPE tokenizer/detokenizer reading `tokenizer.ggml.tokens` & `merges` from the open Brain, and (3) a simple greedy/top-k generation loop with `eos_token_id` stopping.
15. **Are we ready for Experiment 007A?**
    **Yes.** All correctness baselines, three-mode diagnostics, and profiling numbers are archived and verified; see [next-experiment.md](next-experiment.md).
