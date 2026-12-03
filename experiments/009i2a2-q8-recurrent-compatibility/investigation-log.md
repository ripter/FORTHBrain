# Investigation Log (009I.2A.2)

1. Verified clean Git working tree at starting commit `50bd4223c8cc87ab5136e1407a93b004b3784933`.
2. Read historical archives (`009I.1`, `009I.2A`, `009I.2A.1`, `009H`, `009H.1`, `009HR.2`, `009HR.3`).
3. Inspected per-token errors for Layers 0, 30, 62 from `build/009i2a1/reference{0,30,62}/` against `build/009i2a1/cap9/`. Observed discrete token-level jumps:
   - Layer 30: tokens 0, 1, 3 clean (`~1e-6`), token 2 `down=1.83e-4`, token 4 `out=6.06e-5 -> down=2.37e-3`, token 5 `attn_norm=3.81e-6 -> qkv=1.42e-3, gate=2.80e-3 -> down=7.38e-3`.
   - Layer 62: tokens 0, 1, 3, 5, 6 clean, token 2 `out=7.96e-5 -> down=3.26e-3`, token 4 `down=4.25e-4`, token 7 `out=4.97e-4 -> swiglu=1.21e-2 -> down=1.02e-2`.
4. Built `q8_probe` against pinned `libggml-cpu` / `libggml-base` (`fe14cad5`). Verified that on identical FP32 inputs, `quantize-f32>q8_0-scalar` and GGML `quantize_row_q8_0` produce **0 byte differences**.
5. Compared `gemv-q8_0-q8_0-scalar` (binary64) against `q8_probe` and `cap9` on identical Q8_0 inputs: `~1.4e-6` to `2.9e-6` difference.
6. Inspected pinned GGML source: `GGML_CPU_REPACK=ON` + `HAVE_DOTPROD=1` routes `Q8_0` GEMV through `ggml_gemv_q8_0_4x8_q8_0` (`arch/arm/repack.cpp:1950`), which accumulates per-block products in FP32 FMA (`vfmaq_f32`).
7. Ran controlled interventions:
   - `rms-norm-f32-ggml` alone: eliminated Layer 30 token 5 (`6.95e-3 -> 2.01e-5`), left Layer 30 token 4 (`2.38e-3`) and Layer 62 tokens 2 (`3.27e-3`), 7 (`1.03e-2`).
   - `gemv-q8_0-q8_0-ggml` alone: eliminated Layer 62 tokens 2, 4 (`0.00`), left Layer 30 token 5 (`6.97e-3`), token 4 (`2.38e-3`), Layer 62 token 7 (`1.03e-2`).
   - Combined `rms-norm-f32-ggml` + `gemv-q8_0-q8_0-ggml`: made **20/24** token outputs across Layers 0, 30, 62 **bit-identical (`0.00`)** to `llama-capture-qwen35`; left only `L30 tok 4` (`2.38e-3`) and `L62 tok 7` (`1.03e-2`).
8. Localized the 2 remaining tokens (`L30 tok 4`, `L62 tok 7`) to `~1e-10` difference in `q35r-delta` (`attn_output`), amplified `~1000x` by `ssm_norm` to `~1e-7` (1 FP32 ULP) in `gated` at `blk 17` (`amax_idx=572`) and `blk 81` (`amax_idx=2595`), flipping `fp16(d)` by 1 ULP.
9. Implemented selectable `dot-q8_0-q8_0-ggml` / `gemv-q8_0-q8_0-ggml` in `src/quantize.fs`, selectors in `src/qwen35-model.fs`, and `FB_RMSNORM`/`FB_Q8_GEMV` in `tests/qwen27b-block-009i2a.fs`.
10. Added `tests/qwen27b-q8-state-009i2a2.fs` and `tests/test_qwen27b_q8_recurrent_009i2a2.py`, verified all 6 focused tests, ran bounded F03 diagnostic, and verified archive integrity (729 files, 0 mismatches).
