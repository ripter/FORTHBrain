# Pre-Evaluation Hypotheses — Experiment R001

Documented before executing R001 numerical evaluations.

## H1 (Mathematical Superiority of FORTHBrain Precision-Preserving Kernels)
- **Hypothesis:** On identical FP32 inputs (Regime A) and identical quantized inputs (Regime B), FORTHBrain's existing precision-preserving binary64 kernels (`rms-norm-f32`, `gemv-q8_0-q8_0-scalar`, `gemv-bf16-f32` with `bf16-act-preserve`, `ssm-delta-f32`, `silu-mul-f32`) are mathematically closer to the exact arbitrary-precision oracle than pinned GGML's FP32/NEON/BF16-rounded kernels.
- **Specific sub-hypotheses:**
  - **H1a (BF16 activation preservation):** `bf16-act-preserve` eliminates ~3–4 orders of magnitude of activation-truncation error relative to `bf16-act-reference` / pinned GGML on Regime A, while both have near-zero arithmetic error on Regime B.
  - **H1b (Q8_0 GEMV accumulation):** Binary64 block accumulation (`gemv-q8_0-q8_0-scalar`) is strictly closer to the exact rational Regime-B oracle than FP32 FMA accumulation (`gemv-q8_0-q8_0-ggml` / pinned GGML), though on Regime A both are dominated by Q8_0 activation quantization error (`~1e-3` to `1e-2` vs `~1e-6` accumulation error).
  - **H1c (RMSNorm):** Single-rounded binary64 `rms-norm-f32` is strictly closer to exact 60-digit RMSNorm than pinned GGML's FP32-product / FP32-scale / two-stage `rms_norm + mul`, and `rms-norm-f32-ggml` currently still differs from pinned GGML because it computes `x^2` and `inv_rms` in binary64 rather than FP32.
  - **H1d (SiLU / SwiGLU):** Binary64 `exp` in FORTHBrain (`silu-mul-f32`, `ssm-conv-f32`, `q35r-gate-out`) is strictly more accurate (~0.5 ULP) than pinned GGML's ARM64 NEON `ggml_v_silu` polynomial `ggml_v_expf` approximation (documented up to `~1.95 ULP` in `expf`, plus FP32 division).
  - **H1e (DeltaNet):** Binary64 `ssm-delta-f32` is strictly closer to 60-digit exact DeltaNet than pinned GGML's FP32 `expf` + 16-way NEON FMA `ggml_vec_dot_f32` + FP32 `ggml_vec_mad_f32`.

## H2 (Stage-D Recurrent Discrepancy Root Cause)
- **Hypothesis:** The remaining Stage-D failures at Layer 30 token 4 (`2.38e-3`) and Layer 62 token 7 (`1.03e-2`) under `rms-norm-f32-ggml` + `gemv-q8_0-q8_0-ggml` are caused specifically by the difference between FORTHBrain's binary64 `ssm-delta-f32` (and/or `rms-norm-f32-ggml` binary64 scale / `q35r-gate-out` exact SiLU) and pinned GGML's FP32 DeltaNet + FP32 RMSNorm + NEON `ggml_v_silu`.
- **Testable prediction:** Matching pinned GGML's exact FP32 DeltaNet contract (and, if causally required by controlled substitution, exact FP32 RMSNorm / NEON SiLU) will eliminate the `fp16(d)` midpoint flips at Layer 30 token 4 (`blk 17`) and Layer 62 token 7 (`blk 81`), reducing block `max_abs` below `2e-3` (potentially to `0.0` bit-identical) without relaxing any Stage-D bound.

## H3 (Q8_0 Activation Quantizer Systematic Scale Mismatch)
- **Hypothesis:** Standard GGML `quantize_row_q8_0` divides by unrounded `d_f32 = amax / 127.0f` while storing `d_stored = fp16(d_f32)`. When `d_stored != d_f32`, all 32 dequantized elements inherit a coherent multiplicative bias `d_stored / d_f32` (up to `±0.049%`), and crossing a binary16 midpoint flips `d_stored` by `~0.098%` across the entire block simultaneously.
- **Testable prediction:** Quantizing `qs[j] = clamp(round(x[j] / f16_to_f32(d_stored)), -127, 127)` eliminates the systematic scale-mismatch bias and reduces block L2 / GEMV Regime-A error relative to standard `quantize_row_q8_0`, while necessarily differing from pinned GGML on Regime C.

## H4 (F03 19-Position 0.8B Discrepancy)
- **Hypothesis:** The F03 19-position failures (positions 9 and 10 exceeding `max_abs > 0.5` and `cos < 0.9995`) are NOT solely from RMSNorm or Q8 GEMV, because 009I.2A.2 already showed `rms-norm-f32-ggml + gemv-q8_0-q8_0-ggml` only reduced `max_abs` from `0.765` to `0.635`. Instead, F03 arises from accumulated small contract differences across DeltaNet FP32 vs FP64, RMSNorm FP32 vs FP64 scale, `build_gdn_l2_norm` two-step FP32 scaling, `ssm_conv` FP32 pre-SiLU rounding + NEON `ggml_v_silu`, and/or `f16` dot accumulation, amplified by discrete Q8_0 boundary flips over 24 layers and 19 sequential recurrent steps.
- **Testable prediction:** Layer-by-layer controlled substitution on `llama_cap19` will identify the exact first layers and operations where positions 9 and 10 diverge, and testing reference-compatible DeltaNet + exact GGML RMSNorm + Q8 GEMV will determine whether F03 can be fully resolved under unchanged criteria.

## H5 (Complete-Model 27B Fidelity & Gate E)
- **Hypothesis:** Under the frozen Gate-E metric (`max_i |x_i - r_i| / max(|r_i|, 1e-12) <= 0.04 / 0.05`), even a single residual ULP or Q8_0 quantization flip over 64 layers produces `O(1e-2)` additive noise that will still breach `0.05` on near-zero logits (`|r_i| ~ 1e-6`), UNLESS the complete 64-layer trunk achieves near-bit-exactness (`< 1e-7` absolute error) with pinned llama.cpp.
- **Testable prediction:** Reference-compatible DeltaNet + exact GGML RMSNorm + GGML Q8 GEMV + BF16 reference will substantially reduce 27B single-token and multi-token errors (max_abs, normalized L2, TV, KL) relative to 009I.2B.3 (`max_abs=0.0756`, `TV=0.00346`). Whether it achieves Gate-E pass depends on whether ALL 64 layers avoid discrete Q8_0 scale/lane flips.

## H6 (Behavioral Significance)
- **Hypothesis:** On well-conditioned prompts with clear top-1 margins, precision-preserving and reference-compatible modes will largely agree on greedy tokens and produce comparable objective task accuracy; differences will concentrate on low-margin decision points (where logit gap `< max_abs` error), without establishing superior general intelligence for either mode on a small prompt set.
