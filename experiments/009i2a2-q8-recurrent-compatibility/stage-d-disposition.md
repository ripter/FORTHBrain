# Stage D Disposition (009I.2A.2)

**Disposition: Remain Stopped at Stage D (Completion Condition B).**

## Evidence Summary

1. **Baseline (default `rms-norm-f32` + `gemv-q8_0-q8_0-scalar`)**:
   - Layer 0 (Stage B control): `max_abs = 9.384e-4` (passes under predeclared `x6.0785` dynamic-range rule).
   - Layer 30: `max_abs = 7.594e-3`, `max_rel = 3.70e-5`, `cos = 0.999999853` (**fails** unscaled `2e-3` absolute bound).
   - Layer 62: `max_abs = 1.026e-2`, `max_rel = 5.98e-5`, `cos = 0.999999983` (**fails** unscaled `2e-3` absolute bound).

2. **With selectable `rms-norm-f32-ggml` + `gemv-q8_0-q8_0-ggml`**:
   - **20 of 24** token-layer outputs across Layers 0, 30, and 62 become **bit-identical (`0.00e+00`)** to pinned `llama-capture-qwen35`.
   - Layer 0: `max_abs = 4.101e-4` (tokens 1..7 bit-identical).
   - Layer 30: tokens 0, 1, 3, 5, 6, 7 bit-identical (`0.00e+00`); token 2 is `1.79e-4`; **token 4 remains `2.38e-3`** (> `2e-3`).
   - Layer 62: tokens 0..6 bit-identical (`0.00e+00`); **token 7 remains `1.03e-2`** (> `2e-3`).
   - Recurrent state (`<= 5e-3`) and 9th-token convolution history (`<= 1e-3`) pass for all three layers, and portable/native SSM outputs are byte-identical.

3. **Concrete Remaining Blocker**:
   - At Layer 30 token 4 (`blk 17`, `amax_idx = 572`) and Layer 62 token 7 (`blk 81`, `amax_idx = 2595`), `z` is bit-identical (`0.00e+00`) and `attn_output` differs by `~1e-10` (binary64 `q35r-delta` vs GGML FP32 DeltaNet).
   - `RMSNorm(attn_output, ssm_norm)` amplifies this `1e-10` difference by `~1000x` (`1 / rms(attn_output)`) to `~1e-7` (1 FP32 ULP) in `gated`.
   - Because `amax / 127` at those two blocks sits within `1e-7` of a binary16 midpoint, the 1-ULP difference flips `fp16(d)` by 1 binary16 ULP (`0x1d4f` vs `0x1d50` in Layer 30; `0x277d` vs `0x277c` in Layer 62), amplifying through `ssm_out` and the FFN to `2.38e-3` and `1.03e-2`.
   - Similarly, rechecking full-attention Layer 31 under `rms-norm-f32-ggml` + `gemv-q8_0-q8_0-ggml` moves `max_abs` from `1.626e-4` to `2.180e-3` (while Layer 63 improves from `1.129e-3` to `7.868e-5`).

4. **Rule Compliance**:
   - Per 009I.1, the Stage-D `2e-3` absolute bound is not widened retrospectively. Stage D remains blocked under the fixed unscaled absolute criterion, while relative (`<= 3.7e-5`) and cosine (`>= 0.99999985`) criteria pass throughout.
