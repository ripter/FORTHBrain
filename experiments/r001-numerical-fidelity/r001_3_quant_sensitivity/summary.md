# Milestone R001.3 — Quantization Sensitivity Summary

## Controlled Experimental Findings

### 1. Exact Scaling Law: Scale-Only Flips vs Single-Lane Flips
Controlled single-block substitutions on real Qwen3.8-27B weight matrices (`blk.30.ssm_out`, `blk.62.ssm_out`, `blk.30.attn_qkv`) establish the exact relationship between a 1-binary16-ULP scale-only flip (`0` lane changes) and a single `±1` int8 lane flip (`0` scale changes):

| Workload | Trigger Block | `Δd/d` | `||q_blk||_2` | Scale-Only GEMV RMSE | Single-Lane GEMV RMSE | Empirical Ratio | Theoretical `|Δd/d|·||q||_2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `27b l30 t4 ssm_out` | 17 (`0x1d50`) | `0.0735%` | `212.6` | `1.226e-5` (`max 4.29e-5`) | `8.134e-5` (`max 2.85e-4`) | **`0.151`** | **`0.156`** |
| `27b l62 t7 ssm_out` | 81 (`0x277c`) | `0.0522%` | `234.5` | `5.831e-5` (`max 4.27e-4`) | `5.052e-4` (`max 1.88e-3`) | **`0.115`** | **`0.122`** |
| `27b l30 t5 attn_qkv` | 94 (`0x22b3`) | `0.0583%` | `314.8` | `3.971e-5` (`max 1.46e-4`) | `2.174e-4` (`max 7.77e-4`) | **`0.183`** | **`0.184`** |

- A single int8 lane flip (`±1`) causes **5.5x–8.7x larger** immediate GEMV RMSE than a 1-fp16-ULP scale-only flip.
- However, a scale-only flip STILL produces non-trivial coherent GEMV shifts (`4.3e-5` to `4.3e-4`), which downstream post-norm + SwiGLU FFN (`|dSwiGLU/dGate|` up to `4.30` on L30 t4) amplifies `20x–40x` into `2.38e-3` and `1.03e-2`.

### 2. Why ULP-Level Perturbations Trigger Scale Flips Across Depth
- On real 27B activations (`attn_norm`, `gated`, `ffn_swiglu`), `σ = 1e-6` relative perturbations flip `fp16(d)` at rate **`0.55e-3` to `3.91e-3` per block** (`~2000σ`), whereas int8 lanes flip at **`2.4e-5` to `7.8e-5` per element**.
- Both Stage-D trigger activations (`l30_t4_gated` blk 17 and `l62_t7_gated` blk 81) have `min_fp16_midpoint_dist = 0.000` (sitting on a binary16 midpoint to FP32 resolution).
- Across a 64-layer 27B forward pass (~90,000 Q8_0 block quantizations per token), ANY two distinct non-bit-identical execution contracts differing by `~1e-6` must mathematically expect `~50–200` discrete scale/lane flips per token. These discrepancies are **expected mathematical consequences of distinct valid execution contracts interacting with discontinuous quantization boundaries**, NOT numerical instability defects in FORTHBrain.

### 3. Normalization Amplification (`ssm_norm`)
- In 27B Layers 30 and 62, `attn_norm` has `inv_rms` gain `0.73x` and `0.22x`, whereas **all 48 of 48 heads of `ssm_norm`** have `inv_rms` gain `> 100x` (Layer 30 t4: median **`900.2x`**, max `999.1x`; Layer 62 t7: median **`516.9x`**, max `990.8x`).
- This ~500–1000x gain turns `~1e-10` DeltaNet differences directly into `~1e-7` (1 FP32 ULP) perturbations right before `ssm_out`'s Q8_0 quantizer.

### 4. Re-Verification of 0.8B Token-9 Block-21 Scale Flip
- Independently confirmed without repeating the erroneous element-672 / lane-change claim: `amax` is global index `679` (local lane `7`), scale flips `0x25f4 -> 0x25f5` with **0 integer lane changes**, shifting dequantized values by up to `1.938e-3` and perturbing `blk.0.attn_qkv` output by `max_abs = 5.233e-4`, `rmse = 7.741e-5` (`norm_l2 = 5.478e-5`).

### 5. Honest Negative Result on Alternative Q8_0 Quantizers (H3 Refuted)
- **`exact_stored_scale`** (`qs = clamp(rne(x / fp16(d)), -127, 127)`):
  - Vector reconstruction improvement is negligible (`<0.02%`), GEMV Regime-A RMSE is **mixed/slightly worse** on 3 of 4 real 27B projections (`+1.3%`, `+0.17%`, `-1.9%`, `+2.0%`), AND it **degrades perturbation stability**!
  - **Causal mechanism**: in standard GGML `quantize_row_q8_0`, computing `qs` from continuous `d_f32 = amax/127` **decouples `qs` from discrete `fp16(d)` midpoint jumps**. Computing `qs` from `fp16(d)` couples every `0.07%` binary16 midpoint jump into all 32 lanes simultaneously, triggering extra `±1` int8 lane flips and increasing `1e-6` perturbation GEMV max_abs by **`7.4x`** (`4.29e-5 -> 3.18e-4`) on `27b_l30_t4_ssm_out`.
- **`mse_optimal_scale`**: consistently reduces Regime-A GEMV RMSE by only `1%–3%` (`0.00833 -> 0.00807`) at ~30x quantization cost while breaking GGML compatibility — not justified for engine integration.
- **Conclusion**: Standard `quantize-f32>q8_0-scalar` (and its byte-identical NEON counterpart) should remain unchanged; no alternative Q8_0 quantizer is justified.
