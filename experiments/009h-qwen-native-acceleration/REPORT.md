# Experiment 009H — Native Qwen35 Numerical Acceleration

- **Starting commit:** `efdaf222c7fa90b811d2ea89e45eb19723c081bd`
- **Preceding implementation commit:** `834188f38524a386dbd5f5d30f5fe002b6b2e9f3`
- **Experiment archive commit:** `baf9a482ba5c93f062430c6cd03c419490dc5c35` (this report hash/duration line is the following docs-only commit)
- **Development duration:** ~2 hours 25 minutes (`2026-12-02T15:06:46Z` to `2026-12-02T17:32:12Z`)
- **Model assistant used:** Gemini Carbon Latest (`openrouter`, `~google/gemini-carbon-latest`; no Claude or Anthropic model used)
- **Pinned independent reference:** `llama.cpp` `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU only, no Metal/BLAS)
- **Reference Brain (executed):** `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, SHA256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
- **Target Brain (read-only BF16 & metadata inspection only; not executed):** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)

**Result: complete.** Reusable Forth-authored ARM64 NEON numerical kernels for **FP16** and **BF16** were implemented and integrated alongside existing **Q8_0** and **cached-attention** native kernels through FORTHBrain's modular `backends/apple-arm64` package, with **zero Apple-specific identifiers in Qwen architecture code** and **zero architecture-specific changes to `forthbrain.fs` or `cli.fs`**. Incremental Qwen3.5-0.8B decode on Apple M3 Max improves from **`4.82 s/token` (`0.208 tok/s`)** in portable `gforth-fast` to **`123.7 ms/token` (`8.09 tok/s`, `39.0x` speedup)** on 1 worker and **`89.7 ms/token` (`11.15 tok/s`, `53.7x` speedup)** on 4 workers (`1.50 s` vs `55.60 s` for a 13-prompt + 6-token chat response), while preserving **bit-exact** agreement between native FP16/BF16 GEMVs and portable Forth, meeting **every** unchanged `009G.2` complete-model tolerance, and passing **`153/153`** regression tests (`145` unmodified baseline + `8` new `009H` tests).

---

## 1. Baseline Profiling (`Qwen3.5-0.8B`, `gforth-fast` Portable vs Pinned `llama.cpp`)

Before modifying any source file, portable `gforth-fast` (`cap=64`, 1 worker) was profiled on an idle Apple M3 Max (`12P + 4E` cores, `128 GB` RAM):

| Component (Single Decode Token at `pos=18`, `4,793 ms` total) | Calls / Token | Portable Latency | Share |
|---|---:|---:|---:|
| Tied `FP16` vocabulary projection (`248320 x 1024`) | 1 | `2,635.4 ms` | **55.0%** |
| Trunk `FP16` projections (`16..4096 x 1024..3584`) | 93 | `1,504.1 ms` | **31.4%** |
| Trunk `Q8_0` projections (`512..6144 x 1024..3584`) | 93 | `585.1 ms` | **12.2%** |
| Recurrent Gated DeltaNet update (`q35r-delta`, `[16, 128, 128]`) | 18 | `57.9 ms` | **1.2%** |
| Recurrent causal `conv1d` + split + L2 norm | 18 | `5.3 ms` | `0.11%` |
| Full-attention `op-attn-cached` (`8/2` GQA, `hd=256`) | 6 | `1.4 ms` | `0.03%` |
| `Q8_0` activation quantization (`op-quant-q8_0`) | 93 | `1.1 ms` | `0.02%` |
| Greedy / probabilistic sampling | 1 | `1.1 / 1.2 ms` | `0.02%` |
| Embedding + RMSNorms + RoPE + SwiGLU + residuals | — | `~2.7 ms` | `0.06%` |

`FP16` and `Q8_0` matrix-vector projections together accounted for **98.6%** (`4,724.6 ms`) of portable token latency.

---

## 2. Modular Native Implementation (`Q8_0`, `FP16`, `BF16`, and Cached Attention)

### Architectural Separation

- **Generic boundaries (`src/f16.fs`, `src/bf16.fs`, `src/backends.fs`, `src/qwen35-model.fs`):**
  - Added replaceable deferred boundaries `op-f16-row>f32`, `op-dot-f16`, `op-matvec-f16` in `src/f16.fs` and `op-bf16-row>f32`, `op-dot-bf16`, `op-matvec-bf16` in `src/bf16.fs`, tracked in `q35m-sig` (`15` cells) so any operation replacement conservatively invalidates persistent hybrid state.
  - Added `backend-best-xt` and `backend-activate-op` in `src/backends.fs`, plus fixes for three pre-existing `src/backends.fs` defects (`unloop` -> `leave` in `backend-load-first-compatible` and stack-depth leaks in `bk-load-dir` / `backend-has-op?`, verified with `FINAL_DEPTH = 0`).
  - `src/qwen35-*.fs` and `architectures/qwen35/arch.fs` contain **zero** Apple, ARM64, or NEON symbol names.
- **Forth-authored ARM64 NEON FP16 (`src/arm64/generate-f16.fs`, `src/f16-native.fs`):**
  - Uses baseline ARMv8.0-A AdvSIMD (`fcvtl`, `fcvtl2`, `fcvtn`, `fcvtn2`, `fmla .2d`) with caller-saved registers only (`v0-v7`, `v16-v31`) and zero stack spills.
  - Both `FP16` weights and `FP32` activations widen in-register to exact IEEE binary64 (`float64x2_t`) and accumulate across 8 binary64 lanes/row (`rowloop`, `fused2`) or 4 binary64 lanes/row (`fused4`).
  - **Why binary64 NEON (`v.2d`) was chosen:** Pure-FP32 (`v.4s`) and 64-element-FP32-chunk prototypes (`investigation-log.md`) drifted slightly outside `009G.2`'s 5-token layer bounds (`cos = 0.999469 < 0.9995` and `max_abs = 0.0603 > 0.05` at Layer 23). Full `v.2d` binary64 NEON FMA matches portable Forth with **`0.0` observed error across all `248,320` vocabulary rows** while still delivering a `105.7x` (`1w`) to `605.2x` (`8w`) vocabulary projection speedup.
- **Forth-authored ARM64 NEON BF16 (`src/arm64/generate-bf16.fs`, `src/bf16-native.fs`):**
  - Uses baseline ARMv8.0-A `shll`/`shll2 #16` + `v.2d` IEEE binary64 FMA rather than `FEAT_BF16` (`bfdot`), preserving full 24-bit `FP32` activation precision (`bfdot` truncates `x` to 7-bit BF16 mantissas).
  - Validated on exhaustive `65,536`-pattern decode (`0` non-NaN bit diffs vs portable and GGML, including all `254` BF16 subnormals) and read-only bounded `Qwen3.8-27B` tensors, including the **`2.54 GB` `output.weight` (`248,320 x 5,120` BF16)**: `0.0` diff vs portable (`4,096` slice), `2.66e-7` `max_abs` vs independent FP64 NumPy across all `248,320` rows, and **`148.0 ms` (`1w`) / `37.9 ms` (`8w`, `67.2 GB/s`)** — **`6.4x` to `24.9x` faster** than pinned single-threaded `GGML` (`943.6 ms`, which lacks an ARM64 SIMD `ggml_vec_dot_bf16` kernel).

---

## 3. Isolated Kernel Performance and Numerical Agreement

| Operation & Actual Model Tensor | Shape (`M x K`) | Portable (`us`) | Native `fused2` 1w (`us`) | Native 4w (`us`) | Pinned GGML 1w (`us`) | Native vs Portable `max_abs` | Native vs GGML `max_abs` |
|---|---|---:|---:|---:|---:|---:|---:|
| `quant.q8_0.f32` (`200` reps) | `K = 3584` | `5,254` | `124` (**42.4x**) | — | `110` | **0 B diff** | **0 B diff** |
| `0.8B` `blk.7.attn_k` (`Q8_0`) | `512 x 1024` | `699` | `9` (**77.7x**) | — | `17` | `4.47e-8` | `2.98e-8` |
| `0.8B` `blk.7.ffn_down` (`Q8_0`) | `1024 x 3584` | `6,419` | `65` (**98.8x**) | — | `84` | `2.38e-7` | `2.98e-8` |
| `0.8B` `blk.7.ffn_gate` (`Q8_0`) | `3584 x 1024` | `6,160` | `65` (**94.8x**) | `31` | `129` | `7.45e-8` | `5.96e-8` |
| `0.8B` `blk.0.attn_qkv` (`Q8_0`) | `6144 x 1024` | `10,767` | `107` (**100.6x**) | `45` | `143` | `1.79e-7` | `1.19e-7` |
| `0.8B` `blk.3.attn_k` (`FP16`) | `512 x 1024` | `5,668` | `57` (**99.4x**) | `17` | `52` | **0.0** | `4.77e-7` |
| `0.8B` `blk.3.attn_q` (`FP16`) | `4096 x 1024` | `47,377` | `449` (**105.5x**) | `120` | `221` | **0.0** | `9.54e-7` |
| `0.8B` `token_embd` (`FP16` vocab) | `248320 x 1024` | `2,840,606` | `26,879` (**105.7x**) | `8,354` (**340x**) | `14,044` | **0.0** | `9.54e-7` |
| `27B` `blk.3.attn_q` (`BF16`, r/o) | `12288 x 5120` | `~334,104`* | `7,246` (**46.1x**) | — | `47,955` | **0.0** | **0.0** |
| `27B` `output.weight` (`BF16`, r/o) | `248320 x 5120` | `~6,315,000`* | `148,004` (**42.7x**) | `54,291` (**116x**) | `943,627` | **0.0** | **0.0** |

*\*27B portable full-matrix times extrapolated linearly from measured `2,048`-row (`55.7 ms`) and `4,096`-row (`104.2 ms`) slices.*

---

## 4. Complete-Model Performance and Worker Scaling (`Qwen3.5-0.8B`)

Measured on the formal 13-token chat prompt (`"Hi"` with exact GGUF chat template) + 6 greedy generated tokens (`9419, 0, 2500, 628, 353, 1438` = `"Hello! How can I help"`), `cap=64`, 5 repetitions after warmup (`summary-results.csv`, `worker-scaling-results.json`):

| Configuration | Workers | Prefill 13 tok (`ms`) | Prefill (`tok/s`) | TTFT (`ms`) | Decode (`ms/tok`) | Decode (`tok/s`) | Decode Speedup vs Portable | 6-Token Response (`ms`) | Logical Weight BW (`GB/s`)* | Max RSS (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Portable (`gforth-fast`)** | 1 | `31,507.9` | `0.41` | `31,509.0` | `4,817.5` | `0.208` | `1.00x` | `55,601.5` | `0.24` | `1,184.2` |
| **B. Native `Q8_0` + Portable `FP16`** | 1 | `25,036.8` | `0.52` | `25,037.9` | `4,713.5` | `0.212` | `1.02x` | `48,604.3` | `0.25` | `1,184.9` |
| **C. Native `Q8_0` + `FP16` (1w)** | 1 | `1,286.3` | `10.11` | `1,287.3` | **`123.7`** | **`8.09`** | **`38.95x`** | **`1,905.8`** | `9.51` | `1,185.5` |
| **D. Parallel Native (2w)** | 2 | `1,107.1` | `11.74` | `1,108.1` | `97.3` | `10.28` | `49.50x` | `1,599.7` | `12.08` | `1,185.6` |
| **D. Parallel Native (4w, selected)** | **4** | **`1,049.3`** | **`12.39`** | **`1,050.2`** | **`89.7`** | **`11.15`** | **`53.70x`** | **`1,503.1`** | **`13.10`** | **`1,185.7`** |
| **D. Parallel Native (8w)** | 8 | `1,074.7` | `12.10` | `1,075.7` | `90.9` | `11.01` | `53.02x` | `1,533.8` | `12.94` | `1,185.9` |
| **D. Parallel Native (12w)** | 12 | `1,139.8` | `11.41` | `1,141.0` | `92.5` | `10.82` | `52.10x` | `1,620.5` | `12.71` | `1,186.2` |
| **E. Pinned `llama.cpp` (seq prefill)** | 1 | `214.7` | `60.54` | `215.0` | `28.4` | `35.25` | `169.8x` | `358.3` | `41.44` | `1,588.1` |
| **E. Pinned `llama.cpp` (batch prefill)** | 1 | `153.8` | `84.53` | `154.1` | `28.4` | `35.25` | `169.8x` | `298.2` | `41.44` | `1,588.1` |
| **E. Pinned `llama.cpp` (seq prefill)** | 4 | `104.9` | `123.87` | `105.2` | `12.3` | `81.40` | `392.1x` | `167.7` | `95.68` | `1,588.5` |
| **E. Pinned `llama.cpp` (batch prefill)** | 4 | `44.8` | `290.39` | `45.0` | `12.3` | `81.40` | `392.1x` | `107.9` | `95.68` | `1,588.5` |

*\*Logical weight bandwidth divides `1,175,481,600` weight bytes read per decode step by end-to-end decode step latency (not physical DRAM bus utilization; isolated 8-worker vocabulary GEMV reaches `108.3 GB/s` on `0.8B` FP16 and `67.2 GB/s` [`123.6 GB/s` in FP32] on `27B` BF16).*

### Parallel Policy Findings and Remaining Bottleneck

- **Synchronization overhead:** Empty persistent-pool dispatch (`pool-dispatch-empty`) costs `4.5–34.1 us` under pure condvar blocking (`spin=0`), but only **`0.22 us` at 4 workers** under bounded hybrid spin (`spin=5000`).
- **Complete-model vs isolated medians:** Because `spin=5000` keeps dispatch at `0.22 us`, `forthbrain-parallel-on` across all GEMVs at **4 workers** (`1,503.1 ms` total, `89.7 ms/tok`) outperforms vocabulary-only parallelization (`parallel_large_nw4`: `1,872.1 ms` total, `109.6 ms/tok`) by `20%`, while `partition-align4` guarantees **bit-for-bit identical** outputs across `1, 2, 4, 8, 12` workers (`0.0` byte diff).
- **Why FORTHBrain 4-worker decode (`89.7 ms/tok`) trails 4-thread `llama.cpp` (`12.3 ms/tok`):** Post-optimization profiling shows that **all 187 `Q8_0` + `FP16` projections combined now take only `~18 ms/tok` at 4 workers**, while **portable scalar Forth `q35r-delta` (`63.9 ms/tok`) and `q35r-conv-step` (`5.4 ms/tok`) account for `~77%` (`69.3 ms`) of the `89.7 ms` token**! Keeping recurrent state updates in portable Forth was intentional within 009H's Q8_0/FP16/BF16 kernel scope.

---

## 5. Complete-Model Correctness and Extended Discrepancy Investigation

- **5-token `009G.2` acceptance suite (`[760, 3841, 13477, 37550, 33075]`):** All bounds pass unchanged for Stages A, B, C (`1w`), and D (`4w`):
  - Per-layer worst: `max_abs = 0.0418 <= 0.05`, `max_rel = 0.0196 <= 0.05`, `min_cosine = 0.999564 >= 0.9995`.
  - Final norm: `max_abs = 0.1930 <= 0.5`, `max_rel = 0.0064 <= 0.02`, `cosine = 0.999905 >= 0.9995`.
  - Logits: `max_abs = 0.1971 <= 0.5`, `max_rel = 0.0113 <= 0.03`, `cosine = 0.999889 >= 0.9995`, top-1 `5/5`, top-5 set `5/5`.
  - Prefill vs sequential step, reset/replay, rebuild, and `1w` vs `4w` are **bit-for-bit identical**.
- **19-position forensic trace (`quantization-discrepancy-investigation.md`):**
  - Across `2,568,192` real reference activation elements (`80,256` `Q8_0` blocks), portable Forth, native NEON, and ARM64 GGML `quantize_row_q8_0` produce **`0` scale differences and `0` `int8` byte differences**.
  - Earliest numerical difference is `1 FP32 ULP` (`4.77e-7`) in `blk.0.attn_norm` (`RMSNorm` single binary64 rounding vs GGML's two-node `RMS_NORM` + `MUL` intermediate FP32 rounding).
  - Earliest `Layer 0` quantization flip occurs at **Token 9, `blk.0.attn_norm`, Block 21, Element 672** (`5.96e-8` = 1 ULP), flipping `fp16(d)` by 1 ULP and seeding Token 10's Layer 0 recurrent history at `2.26e-4`. Replaying `llama.cpp`'s `l_out-22` directly into FORTHBrain Layer 23 reduces Position 10's error from `0.205` to **`1.79e-4`**, proving zero block/state defects. Native execution reduces peak 19-token logit `max_abs` from `0.8201` to **`0.7106`** and raises `min_cosine` from `0.998079` to **`0.998404`**, while late-position breaches at `[6, 7, 9, 10]` remain explicitly documented without relaxing any bound.

---

## 6. Programmability, CLI Demonstration, and Regressions

- **Neural programmability (`tests/qwen-native-009h.fs`):** Loading `apple-arm64` preserves pre-existing user `op-matvec-f16` bindings (`USER_OP_PRESERVED_ON_BACKEND_LOAD=1`); native execution invokes user DEFER wrappers (`94` `op-matvec-f16` calls/token), preserves bit-identical observation hooks (`24` layers), responds to localized Layer-6 interventions (`top1: 11 -> 3709`), invalidates state on operation/hook switches, and restores portable execution **bit-for-bit** (`PORTABLE_RESTORED_BIT_EXACT=1`).
- **Standalone CLI (`repl-transcript.txt`):** Unmodified `gforth-fast cli.fs` auto-selects `NATIVE / NEON` on `/load qwen35-0.8b`, completes a 12-token turn (`"Hello! How can I help you today? 😊"`) in **`2.86 s`** (`1.40 s` prefill + `1.45 s` for 11 decode steps), demonstrates `/portable` <-> `/native` switching and `fb-rebuild` cache reconstruction (`24` committed tokens preserved, `cache_valid=-1`), and runs 4-worker parallel generation (`4 forthbrain-parallel-on`).
- **Regressions (`regression-results.json`):**
  - Focused `009H` suite: **`8/8` passed** (`54.4 s`).
  - Broad `unittest discover`: **`153/153` passed** in `832.2 s` (`145` unmodified baseline + `8` new tests; `0` historical archive changes across all `536` tracked files, manifest SHA256 `236624dbe149521963e53194f9fd29b6fd96906ffbfb114514791b59e6c817c5`).
- **27B readiness (`target-27b-implementation-plan.md`):** Audited all remaining 27B gaps (`Q8_0` embedding, `65 - 1 = 64` MTP block exclusion, `3:1` head-mapping check, and a critical `q35r-b-q8-len` buffer-sizing fix needed before `d_ff = 17,408` execution in Experiment 009I).

## Reproduction

```sh
# Build Apple ARM64 FP16 and BF16 native libraries + pinned reference helpers
sh backends/apple-arm64/build.sh

# Run focused Experiment 009H acceptance suite (8 tests, ~55 s)
python3 -m unittest -v tests.test_qwen_native_009h

# Run interactive standalone CLI with native acceleration
gforth-fast cli.fs

# Run complete 153-test regression discovery suite
python3 -m unittest discover -s tests -p 'test_*.py' -v
```
