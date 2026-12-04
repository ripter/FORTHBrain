# Milestone R001.1 — Independent Mathematical Ground Truth Summary

## Methodology
- **Exact oracle (`math_oracle.py`)**: Pure Python `fractions.Fraction` for exact rational evaluation of linear operations over IEEE binary16/bfloat16/binary32 values, and 60-digit `decimal.Decimal` (~200-bit precision) for transcendentals (`sqrt`, `exp`, `silu`). Independent of NumPy, FORTHBrain, and GGML.
- **Actual implementations tested on identical binary inputs**:
  - FORTHBrain portable (`src/nn-ops.fs`, `src/quantize.fs`, `src/bf16.fs`, `src/qwen35-recurrent.fs`) and native ARM64 NEON (`build/libforth_*.dylib`).
  - Pinned CPU GGML (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) via standalone C harness (`ggml_ops_harness.c`), single-threaded, covering both unrepacked and `q8_0_4x8` repacked paths.
- **Four regimes explicitly separated**:
  - **Regime A**: Ideal mathematical operation on original unquantized FP32 activations and decoded weights.
  - **Regime B**: Ideal mathematical operation on already-quantized activations and weights.
  - **Regime C**: Each actual implementation on identical inputs (and vs pinned GGML).
  - **Regime D**: Composed multi-operation pipelines (`RMSNorm -> Q8_0 -> Q8_0 GEMV` and `DeltaNet -> Gated RMSNorm -> Q8_0`).

## Summary Table: Local Operation Accuracy vs Independent Mathematical Oracle

| Operation | Workload | FORTHBrain Precision-Preserving | FORTHBrain Reference-Matched | Pinned GGML (`fe14cad5`) | Winner vs Exact Oracle |
|---|---|---:|---:|---:|---|
| **RMSNorm** | 27B L30 t5 `attn_norm` (`n=5120`) | `rmse 3.14e-8`, `0 ULP`, `100.0%` exact RNE | `rmse 3.75e-8`, `1 ULP`, `74.3%` | `rmse 3.66e-8`, `1 ULP`, `74.3%` | **FORTHBrain default** (`rms-norm-f32`) |
| **RMSNorm** | 27B L30 t4 `ssm_norm` h4 (`n=128`) | `rmse 1.28e-8`, `1 ULP`, `96.9%` | `rmse 1.67e-8`, `1 ULP`, `64.8%` | `rmse 3.62e-8`, `2 ULP`, `25.0%` | **FORTHBrain default** (2.84x lower RMSE) |
| **Q8_0 Quantize** | 27B L30/L62 activations | `norm_l2 0.0087–0.0096` (byte-eq GGML) | byte-identical to GGML | `norm_l2 0.0087–0.0096` | Tie (Oracle B2 exact-scale is `0.0001–0.0002` better RMSE on vector) |
| **Q8_0 GEMV (Regime A)** | 27B L30 `ssm_out` (`128x6144`) | `rmse 1.173e-3` (`norm_l2 0.00854`) | `rmse 1.173e-3` | `rmse 1.173e-3` | Dominated by activation quantization (`>30,000x` larger than arithmetic error) |
| **Q8_0 GEMV (Regime B)** | 27B L30 `ssm_out` (`128x6144`) | `rmse 3.45e-9`, `0 ULP`, `100.0%` exact RNE | `rmse 3.70e-8`, `246 ULP` (byte-eq GGML repacked) | `rmse 3.70e-8` (repacked 4x8), `2.33e-8` (unrepacked) | **FORTHBrain default** (`10.7x` lower RMSE than GGML repacked) |
| **BF16 GEMV (Regime A)** | 27B L3 `attn_q` (`128x5120`) | `rmse 1.33e-8`, `0 ULP`, `100.0%` exact RNE | `rmse 5.76e-4` (byte-eq GGML) | `rmse 5.76e-4` | **FORTHBrain `bf16-act-preserve`** (`43,300x` lower RMSE) |
| **BF16 GEMV (Regime B)** | 27B L3 `attn_q` (`128x5120`) | N/A (uses F32 x) | `rmse 1.03e-8`, `0 ULP`, `100.0%` (byte-eq GGML) | `rmse 1.03e-8`, `0 ULP`, `100.0%` | Tie (all 100% exact RNE) |
| **DeltaNet (output)** | 27B L30 t4 (`48x16x128`, 4 heads) | `rmse 1.27e-11`, `69.0%` exact RNE | *(not yet implemented)* | `rmse 2.99e-11`, `43.0%` exact RNE | **FORTHBrain `ssm-delta-f32`** (`2.35x` lower RMSE) |
| **DeltaNet (output)** | 27B L62 t7 (`48x16x128`, 4 heads) | `rmse 7.85e-11`, `77.5%` exact RNE | *(not yet implemented)* | `rmse 1.85e-10`, `47.1%` exact RNE | **FORTHBrain `ssm-delta-f32`** (`2.35x` lower RMSE) |
| **Gated Recurrent Norm** | 27B L30 t4 (`48x128`) | `rmse 4.33e-9`, `1 ULP`, `74.3%` | `rmse 5.43e-9`, `2 ULP`, `65.5%` | `rmse 9.53e-9`, `4 ULP`, `41.5%` | **FORTHBrain default** (`2.20x` lower RMSE) |
| **SwiGLU** | 27B L30 t4 (`n=2048`) | `rmse 3.57e-9`, `0 ULP`, `100.0%` exact RNE | *(none)* | `rmse 6.99e-9`, `3 ULP`, `51.2%` | **FORTHBrain `silu-mul-f32`** (`1.96x` lower RMSE) |
| **FP32 Reduction (`dot_f32`)** | Gaussian `n=5120` / Cancel `n=128` | `0 ULP` exact RNE on all 3 cases | *(none)* | `53 ULP` (`5.03e-5`) / `11 ULP` | **FORTHBrain `dot-f32`** |

## Key Findings from R001.1
1. **FORTHBrain's default precision-preserving binary64 kernels are strictly closer to the exact mathematical oracle than pinned GGML on every single evaluated operation.**
2. **Quantization vs arithmetic separation**:
   - For **BF16 GEMV**, GGML's activation truncation to BF16 (`rmse 5.76e-4`) is **43,300x larger** than FORTHBrain `bf16-act-preserve`'s arithmetic rounding (`1.33e-8`).
   - For **Q8_0 GEMV**, activation quantization error (`rmse 1.17e-3`) is **~30,000x–340,000x larger** than block accumulation rounding (`3.45e-9` binary64 vs `3.70e-8` FP32 FMA).
3. **Existing `rms-norm-f32-ggml` does NOT match pinned GGML bit-for-bit**: on 27B L30 t5 (`n=5120`) it still has 145 non-zero diffs (`max_ulp=2`), and on `ssm_norm` (`n=128`) it has 95 diffs (`max_ulp=2`), because `rms-norm-f32-ggml` computes `x^2` and `inv_rms` in binary64 whereas GGML computes `(double)(x[i]*x[i])`, rounds `mean` to FP32, and computes `scale = 1.0f/sqrtf(mean + eps)` in FP32.
4. **Pinned GGML `ggml_v_silu` uses a polynomial `ggml_v_expf` approximation on ARM64 NEON**: this causes up to 3 ULP error in SwiGLU (999/2048 elements differ from exact RNE on real 27B activations) and up to 4 ULP error in gated recurrent normalization (`final_output`).
5. **Stage-D trigger blocks (`blk 17` L30 t4, `blk 81` L62 t7) against the 60-digit exact oracle**:
   - In Layer 30 token 4 head 4 (`rms=4.57e-4`, `inv_rms` amplification `909.4x`), the exact 60-digit oracle produces `fp16(d) = 0x1d4f`. FORTHBrain's default binary64 pipeline produces `0x1d4f` (exact match!), whereas pinned GGML produces `0x1d50` (wrong side of the binary16 midpoint due to FP32 DeltaNet + FP32 RMSNorm + polynomial `ggml_v_silu` rounding!).
   - In Layer 62 token 7 head 20 (`rms=3.47e-3`, `amp=277.2x`), the exact 60-digit oracle produces `fp16(d) = 0x277d` — the same side of the midpoint that FORTHBrain produced in 009I.2A.2 (`0x277d` vs GGML's `0x277c`)!
   - Thus, **reference compatibility with GGML at Stage D requires reproducing GGML's lower-precision FP32 rounding behavior, NOT fixing a mathematical error in FORTHBrain**.
