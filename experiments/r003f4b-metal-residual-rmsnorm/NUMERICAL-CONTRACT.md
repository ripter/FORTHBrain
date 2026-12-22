# R003.F.4B — Numerical Qualification & Contract Preservation

## 1. Contract Policy

R003.F.4B introduces **no** relaxed numerical contracts, no approximate BF16 modes, and no fast-math Metal compilation flags (`compile_flags = 0`). Every newly integrated GPU operation preserves bit-exact parity with its incumbent CPU reference:

| Operation | Metal Kernel | Numerical Contract | Incumbent CPU Reference |
|---|---|---|---|
| Residual Addition (`res1`, `res2`) | `vec_add_f32_exact` | Exact IEEE-754 binary32 RNE via normal fast path + exact `sd_add_ieee` fallback (avoids Apple Silicon hardware DAZ/FTZ) | `vec-add-f32` (`src/nn-ops.fs`) / `vec-add-f32-forth-neon` (`src/backends/apple-arm64/elem-ops.fs`) |
| Layer & Output RMSNorm | `rmsnorm_f32_exact` | Exact bit-identical match to left-to-right binary64 sum + binary64 `mean`, `+ eps`, `sqrt`, `1/sqrt`, `x*inv*w -> f32` via 3-stage certified cascade (Stage 1 parallel DD + tie check -> Stage 2 parallel exact `Sd` + tight tie check -> Stage 3 exact left-to-right binary64 `Sd`) | `rmsnorm-f32` (`src/nn-ops.fs`) / `rmsnorm-f32-forth-neon` |
| FFN SwiGLU & Q8_0 Quant | `silu_mul_f32_exact`, `quantize_f32_q8_0_exact` | Preserved unchanged from R003.F.4A | `silu-mul-f32`, `quantize-f32>q8_0-scalar` |
| Q8_0 Linear Projections | `q8_0_projection_fused2_*` | Preserved unchanged (`TIER-METAL-FUSED2-EXP`) | `gemv-q8_0-f32-fused2` / `gemm-q8_0-f32-fused2` |
| BF16 Linear Projections | `bf16_a6_strict_dd_cert_s8(_b4)` | Preserved unchanged (`TIER-FUSED2`, note: standalone BF16 certification proof remains subject to separate independent review; R003.F.4B does not depend on BF16 error bounds for RMSNorm) | `gemv-bf16-f32-fused2` / `gemm-bf16-f32-fused2` |

---

## 2. Unit-Level Kernel Qualification Summary

1. **Residual Addition (`forth/qualify-residual.fs`, [`evidence/qualify-residual.log`](evidence/qualify-residual.log)):**
   - Executed under `MTL_DEBUG_LAYER=1` with zero Metal API validation errors.
   - `26 / 26` test suites passed with **0 bit diffs**: 32×32 IEEE-754 edge-value matrix (signed zeros, subnormals, normals, `FLT_MAX`, `±Inf`, `NaN`), cancellation stress, odd sizes `1..5121`, real 0.8B/27B shapes `B=1..32`, `1,048,576`-element batch, in-place aliasing (`dst==a`, `dst==b`, `dst==a==b`), 64-byte leading/trailing output canaries, repeatability, `live_bufs=0`, `live_grps=0`, `stack_balanced=1`.
   - Hardware probe (`vec_add_f32_hw_probe`) empirically confirmed Apple M3 Max Metal FP32 addition flushes subnormal inputs and outputs (`156/1024` edge diffs, `1024/4096` cancellation diffs), justifying the exact `sd_add_ieee` fallback.
2. **Strict RMSNorm (`forth/qualify-rmsnorm.fs`, [`evidence/qualify-rmsnorm.log`](evidence/qualify-rmsnorm.log)):**
   - Executed under `MTL_DEBUG_LAYER=1` with zero Metal API validation errors.
   - `42 / 42` test suites passed with **0 bit diffs**: odd widths `1..5121`, 0.8B (`1024`) and 27B (`5120`) widths across `B=1..32`, exact opposite-rounding left-to-right vs. parallel reduction-order killer (`x[0]=2^27, x[1..5119]=1.0, w[0]=0x3f801aa1`, out-of-place and in-place `y==x`/`y==w`), near-tie stress, subnormal/zero/large/extreme-weight/Inf/NaN/tiny-and-zero-epsilon fixtures, `y==x`/`y==w`/`y==x==w` aliasing, output canaries, repeatability, `live_bufs=0`, `live_grps=0`, `stack_balanced=1`.

---

## 3. Whole-Model Full-Logit Qualification (`248,320` FP32 Elements)

Raw evidence:
- Qwen3.5-0.8B: [`evidence/numerical-validation-08b.json`](evidence/numerical-validation-08b.json), [`evidence/numerical-validation-08b.log`](evidence/numerical-validation-08b.log)
- Qwen3.8-27B: [`evidence/numerical-validation-27b.json`](evidence/numerical-validation-27b.json), [`evidence/numerical-validation-27b.log`](evidence/numerical-validation-27b.log)
- Reproduce: `python3 experiments/r003f4b-metal-residual-rmsnorm/tools/verify_numerical_r003f4b.py`

| Case | Reference Compared Against `graph=2` | 0.8B Diffs (`/248,320`) | 27B Diffs (`/248,320`) | Max Abs | Non-Finite | Tok Diffs |
|---|---|---:|---:|---:|---:|---:|
| `auto_b1` (`B=1`, 4 decode) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `auto_b2` (`B=2`, 3 decode) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `auto_b4` (`B=4`, 3 decode) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `auto_b8` (`B=8`, 3 decode) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `auto_b16` (`B=16`, 3 decode) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `auto_b32` (`B=32`, 3 decode) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `auto_p17_b8` (partial batch) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `auto_p55_b32` (partial batch) | `graph=0` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `vs_g1_p55_b32` (4B vs 4A) | `graph=1` (`auto`) | `0` | `0` | `0.0` | `0` | `0` |
| `off_p55_b32` (BF16 off) | `graph=0` (`off`) | `0` | `0` | `0.0` | `0` | `0` |
| `output_p17_b8` (BF16 output) | `graph=0` (`output`) | — | `0` | `0.0` | `0` | `0` |
| `strict_b1` (BF16 strict) | `graph=0` (`strict`) | — | `0` | `0.0` | `0` | `0` |
| `strict_p17_b8` (BF16 strict) | `graph=0` (`strict`) | — | `0` | `0.0` | `0` | `0` |
| `strict_p55_b32` (BF16 strict) | `graph=0` (`strict`) | — | `0` | `0.0` | `0` | `0` |
| `vs_cpu_auto_p17_b8` | Native CPU R002 | `0` | `0` | `0.0` | `0` | `0` |
| `vs_cpu_auto_p55_b32` | Native CPU R002 | `0` | `0` | `0.0` | `0` | `0` |
| `vs_cpu_strict_p17_b8` | Native CPU R002 | — | `0` | `0.0` | `0` | `0` |
| `seeded_p17_g5` (prob sampler) | `graph=0` (`auto`, same seed) | `0` | `0` | `0.0` | `0` | `0` |
| `inc_vs_fresh_g0` (`reused=20`) | Fresh `graph=0` replay | `0` | `0` | `0.0` | `0` | `0` |
| `edited_history` (`full_replay=-1`) | Fresh `graph=0` replay | `0` | `0` | `0.0` | `0` | `0` |
| `mode_switch_roundtrip` | `g2->g1->g0->strict->off->native->portable->g2` | `0` | `0` | `0.0` | `0` | `0` |
| `overflow_recovery` (`ctx=16`, `caught=1`) | `graph=0` recovery | `0` | `0` | `0.0` | `0` | `0` |

Both models finished with `NQ_LIVE_BUFS_CLOSED=0`, `NQ_LIVE_GRPS_CLOSED=0`, `NQ_DEPTH=0`, and `NQ_FDEPTH=0`.

---

## 4. Lifecycle, Fault Injection & Durable Regression Qualification

Raw evidence: [`evidence/lifecycle-r003f4b.json`](evidence/lifecycle-r003f4b.json), [`evidence/lifecycle-r003f4b.log`](evidence/lifecycle-r003f4b.log).
Reproduce: `python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_lifecycle_r003f4b.py`

- **10 / 10 lifecycle & fault cases passed under `MTL_DEBUG_LAYER=1` (`mtl_validation_error=False` on every run):**
  - `normal`: multi-context `gx-ctx` isolation, invalid/unallocated slot rejection, unsafe partial overlapping host aliasing rejection, unsafe nonzero-offset in-place RMSNorm aliasing rejection + automatic abort, cancellation after 2 generated tokens, `B=32 <-> B=1` arena reuse without buffer growth (`19` live buffers constant), reset & state invalidation, custom `op-vec-add` (`48` hits) / `op-rmsnorm` (`397` hits) / `op-silu-mul` non-bypass fallback, full `g2 -> g1 -> g0 -> native -> portable -> metal g2` round-trip bit-exactness, `gx-abort` pending group cleanup, `live_bufs=0`, `live_grps=0`, `stack_balanced=1`.
  - `cpu_only`: startup and portable inference with `FORTHBRAIN_LIBDIR` pointing to a nonexistent directory (no Metal dylib loaded).
  - All 8 `FORTHBRAIN_METAL_FAIL` fault-injection phases (`buffer`, `group_command`, `group_encoder`, `group_encode`, `group_barrier`, `group_commit`, `group_wait`, `group_gpu_error`) under `graph=2`: caught cleanly, `LIVE_GRPS_MID=0`, `live_bufs=0`, `live_grps=0`, balanced Forth stacks.
- **Durable regression tests:** `tests/test_metal_residual_rmsnorm_r003f4b.py` and `tests/test_metal_exec_graph_r003f4a.py` (`4 / 4` tests passing in `1.73s`).
