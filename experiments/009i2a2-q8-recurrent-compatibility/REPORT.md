# Experiment 009I.2A.2 — Q8 Recurrent Numerical Compatibility

- **Starting commit:** `50bd4223c8cc87ab5136e1407a93b004b3784933`
- **Final commit:** recorded in the final completion report
- **Model assistant used:** Gemini Hydrogen Latest (`openrouter`, `~google/gemini-hydrogen-latest`); no Claude or Anthropic model used
- **Target:** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- **0.8B Diagnostic Model:** `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B)
- **Reference:** `llama.cpp` `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU 1 thread, `n_batch=1`, F32 K/V, flash attention disabled)
- **Scope:** actual target recurrent layers `0, 30, 62` (plus full-attention recheck `3, 31, 63`); no complete 64-layer trunk, no public 27B registration, no MTP, no generation, no GPU.

**Result (Completion Condition B): The Q8_0 packing and GEMV contracts are isolated and a selectable GGML-matched Q8_0 GEMV (`gemv-q8_0-q8_0-ggml`) is implemented. Combined with `rms-norm-f32-ggml`, it makes 20 of 24 token-layer outputs across Layers 0, 30, and 62 bit-identical (`0.00`) to pinned `llama-capture-qwen35`. However, Stage D remains blocked under the fixed unscaled `2e-3` absolute bound at Layer 30 token 4 (`2.38e-3`) and Layer 62 token 7 (`1.03e-2`), where a `~1e-10` DeltaNet (`q35r-delta`) difference is amplified `~1000x` by `ssm_norm` onto a `fp16(amax/127)` quantization midpoint. The public 27B guard remains enabled and F03 remains unresolved.**

---

## 1. Reproduced Baseline Discrepancies

Using the exact 009I.2A/009I.2A.1 9-token workload (`760 3841 13477 37550 33075 888 279 15217 5388`, 8 scored tokens):

| Layer | Role | Block Max Abs | Relative | Cosine | Unscaled `2e-3` Status |
|---:|---|---:|---:|---:|---|
| 0 | Stage B control | `9.384e-4` | `4.68e-5` | `0.99999995` | pass (Stage-B `x6.0785` rule) |
| 30 | Stage D recurrent | `7.594e-3` | `3.70e-5` | `0.999999853` | **fail** (`3.80x`) |
| 62 | Stage D recurrent | `1.026e-2` | `5.98e-5` | `0.999999983` | **fail** (`5.13x`) |

Relative (`<= 1e-3`) and cosine (`>= 0.9999`) criteria pass throughout.

## 2. Q8_0 Execution Contract Investigation

1. **Activation packing (`quantize_row_q8_0` vs `quantize-f32>q8_0-scalar`)**:
   On identical captured FP32 activations (`l30_t5_attn_norm`, `l30_t4_gated`, `l62_t7_gated`, `l62_t7_ffn_swiglu`), FORTHBrain and pinned GGML produce **0 byte differences** across all `fp16(d)` scales and all `int8` lanes.
2. **GEMV accumulation (`ggml_gemv_q8_0_4x8_q8_0` vs `gemv-q8_0-q8_0-scalar`)**:
   With `GGML_CPU_REPACK=ON` and `HAVE_DOTPROD=1`, pinned GGML executes `ggml_gemv_q8_0_4x8_q8_0` (`arch/arm/repack.cpp:1950`), computing `d_a * d_b` in FP32 and accumulating per-block products in FP32 FMA (`vfmaq_f32`). FORTHBrain's default `gemv-q8_0-q8_0-scalar` accumulates in binary64, differing by `1.19e-6` to `5.72e-6` on identical Q8_0 inputs.
   With the new `gemv-q8_0-q8_0-ggml`, isolated outputs on `blk.30.ssm_out.weight`, `blk.62.ssm_out.weight`, and `blk.62.ffn_down.weight` are **bit-identical (`0.0`, `bit_equal: true`)** to `llama-capture-qwen35`.

## 3. First Divergence and Controlled Causal Interventions

| Mode | Layer 0 Max Abs | Layer 30 Max Abs | Layer 62 Max Abs | Bit-Exact Tokens (of 24) |
|---|---:|---:|---:|---:|
| `baseline_portable` | `9.384e-4` | `7.594e-3` | `1.026e-2` | `0/24` |
| `ggml_norm_only` | — | `2.380e-3` | `1.026e-2` | — |
| `ggml_q8_only` | `1.196e-3` | `7.594e-3` | `1.026e-2` | `12/24` |
| `ggml_norm_and_q8` | `4.101e-4` | `2.380e-3` | `1.026e-2` | **`20/24`** |

- **`rms-norm-f32-ggml` alone** eliminates Layer 30 token 5 (`6.95e-3 -> 2.01e-5`, where a `3.81e-6` `attn_norm` diff flipped `blk 94 elem 13` `63 -> 64`).
- **`gemv-q8_0-q8_0-ggml` alone** eliminates Layer 62 tokens 2 (`3.27e-3 -> 0.00`) and 4 (`4.25e-4 -> 0.00`).
- **Combined `ggml_norm_and_q8`** makes 20/24 token outputs bit-identical (`0.00`). Only Layer 30 token 4 (`2.38e-3`) and Layer 62 token 7 (`1.03e-2`) remain over `2e-3`, caused by a `~1e-10` difference in `q35r-delta` (`attn_output`) amplified `~1000x` by `ssm_norm` to `~1e-7` (1 FP32 ULP) in `gated` at `blk 17` (`0x1d4f` vs `0x1d50`) and `blk 81` (`0x277d` vs `0x277c`).

## 4. Contract Changes, State, Full-Attention Recheck, and F03

- Added `dot-q8_0-q8_0-ggml` / `gemv-q8_0-q8_0-ggml` in `src/quantize.fs`, `q35m-use-q8-portable` / `q35m-use-q8-ggml` in `src/qwen35-model.fs`, and opt-in `FB_RMSNORM` / `FB_Q8_GEMV` in `tests/qwen27b-block-009i2a.fs`.
- All persistent-state invalidation, reset/replay, and hook checks pass (`tests/qwen27b-q8-state-009i2a2.fs`).
- Portable vs native SSM outputs remain byte-identical; recurrent state (`<= 5e-3`) and 9th-token convolution history (`<= 1e-3`) pass.
- Full-attention layers `3, 31, 63` continue to pass under `bf16-act-reference` with default Q8/RMSNorm (`<= 1.129e-3`).
- Bounded F03 0.8B 19-position diagnostic: `max_abs` improves from `0.765` to `0.635` (position 6 no longer breaches), but positions 9 and 10 still breach `0.5` and position 10 still falls below `0.9995`. F03 remains unresolved.

## 5. Regression and Archive Integrity

- Focused suite (`tests.test_qwen27b_q8_recurrent_009i2a2`): **6/6 passed**.
- Broad discovery (`python3 -m unittest discover -s tests -p 'test_*.py' -v`): **210/210 passed** in `1427.692 s` (204 baseline + 6 new).
- Archive integrity (`archive_integrity.py`): **729 files checked, 0 mismatches, 0 missing, 0 extra**, combined SHA-256 `e402cda59303a34038ab6ec9f19dc08df3a145e59f7ff6cfbdf49f82a2617628`.
