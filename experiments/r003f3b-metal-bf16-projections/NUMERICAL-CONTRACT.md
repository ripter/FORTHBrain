# R003.F.3B — Numerical Contract & Qualification Evidence

## 1. Active Contracts

No historical acceptance thresholds were weakened. No new relaxed contract was activated in production.

| Backend / Mode | Contract Tier | Qualification Requirement | Batch Qualified | State Reuse Qualified |
|---|---|---|---|---|
| CPU portable / native BF16 | `TIER-FUSED2` | Bit-exact binary64 FUSED2 even/odd FMA + RNE f32 | Yes | Yes |
| Metal BF16 `auto` / `output` / `strict` / `qkv` | **`TIER-FUSED2`** | Bit-exact parity with CPU `TIER-FUSED2` (incl. NaN/Inf/subnormal/signed zero/ties) | Yes (`B=1..32`) | **Yes** (paired with Q8_0 contract) |
| Metal Q8_0 `opt` / `opt_f1` / `b1` | `TIER-METAL-FUSED2-EXP` | Unchanged from R003.F.2 | Yes (`B=1..32`) | Yes |
| Metal BF16 `dd_exp` / `f32_exp` | **`TIER-EXPERIMENTAL`** | Unqualified research only (`pool_safe=1, winv=1` for explicit sequential `B=1` eval) | **No** (`batch_capable=0`) | **No** (`mt-reuse-qualified? = false`) |

## 2. Projection-Level Qualification (`evidence/projection-qual-summary.json`)

Executed under **`MTL_DEBUG_LAYER=1`**:

```
QSUMMARY rows=839 track_a_fail=0 canary_fail=0 repeat_fail=0 stack_fail=0 stride_fail=0 live_bufs=0 live_grps=0 stack_balanced=1
QSTRIDE kernel=bf16_a6_strict_dd_cert_s8 B=4 M=7 ldy=11 K=24 fail=0
```

Coverage across all 9 Track A strict kernels:
- **Exhaustive BF16 `K=1`**: 65,536 BF16 values × 11 representative activations = **720,896 outputs per kernel**, 0 bit differences.
- **Adversarial arithmetic**: 25-bit and 49-bit catastrophic cancellation, exact halfway ties, `±2^60` reduction-order fixtures, `009I.5B` `3.875` fixture, subnormals, signed zeros (`+0.0` vs `-0.0`), extreme overflow/underflow.
- **Nonfinite & NaN priority**: Inf, `-Inf`, `Inf * 0`, quiet/signaling NaNs, and multi-NaN priority matching ARM64 `fmla.2d` (`FPMulAdd`).
- **Geometry & safety**: Odd `M`, odd `K`, `K=0`, partial batches across `B=1..32`, output stride `ldy=11` for `M=7`, guard canaries, repeatability across invocations, zero Metal resource leaks, balanced Forth `depth`/`fdepth`.
- **Activation preservation probes**: `ACT_PRESERVE_EXACT=-1`, `ACT_REFERENCE_EXACT=-1`.

## 3. Whole-Model Complete 248,320-Logit Qualification

Every strict mode was compared element-by-element (all 248,320 FP32 output logits) against native CPU R002:

- **`Qwen3.5-0.8B` (`evidence/numerical-validation-08b.json`, regression guard, 0 BF16 tensors)**:
  - ALL PASS (`metal_bf16_off B=32`, `auto B=1,2,4,8,16,32`, `p17_prefill` & `p55_after8`): `0/248,320` diffs, `max_abs=0.0`.
  - Incremental vs fresh: `0/248,320` diffs; `overflow_threw=1`.
  - Execution signature transitions: `TRANSITIONS v1=-1 v2_after_strict=0 v3_after_output=0 v4_after_off=0 v5_after_cpu=0`.
  - Clean release: `live_clean=True`.

- **`Qwen3.8-27B` (`evidence/numerical-validation-27b.json`, primary target, 49 BF16 tensors)**:
  - **11/11 strict configurations 100% BIT-EXACT (`0/248,320` diffs, `max_abs=0.0`, `nonfin=0`)**:
    - `metal_bf16_off` (`B=32`)
    - `metal_bf16_auto` (`B=1, 2, 4, 8, 16, 32`)
    - `metal_bf16_output` (`B=32`)
    - `metal_bf16_strict` (`B=32`, grouped: `bf16_gpu=148, bf16_cpu=0`)
    - `metal_bf16_strict_nogroup` (`B=32`, ungrouped: `bf16_gpu=148, bf16_cpu=0`)
    - `metal_bf16_qkv` (`B=32`, `bf16_gpu=144, bf16_cpu=4`)
  - Greedy & seeded token generation: exact match across all strict modes.
  - Execution signature transitions: `TRANSITIONS v1=-1 v2_after_strict=0 v3_after_output=0 v4_after_off=0 v5_after_cpu=0`.
  - Clean release: `live_clean=True`.
  - Note on `num-27b-metal_inc-b32.log`: The hardcoded `p17 -> p25` prompt triggered `prefix-mismatch` (`t2_reused=0, t2_full=1`) because Turn 1 actually generated EOS `248046` rather than the hardcoded continuation token; output logits still matched fresh replay `0/248,320`. Genuine prefix-matching incremental continuation is validated separately in `evidence/bench-27b-incremental.json`.

## 4. Lifecycle & Fault Recovery (`evidence/lifecycle-faults.log`)

Executed under `MTL_DEBUG_LAYER=1`:
```
LIFECYCLE_R003F3B_PASS live_bufs=0 live_grps=0 stack_balanced=1
```

## 5. ARM64 `FPMulAdd` NaN Priority Fix

During Milestone 3, 26 elements on `pat=9` failed Track A before the fix. A minimal 13-case ARM64 probe established that `fmla.2d` returns DefaultNaN `0x7fc00000` when computing `acc_qnan + Inf*0` (and `x_snan + Inf*0`), overriding the quiet-NaN payload of `acc`. Updating both `sd_fma_fast` and `sd_fma_ref` to check `Inf * 0` before returning `acc` fixed all 26 elements with zero performance penalty on the Certified-EFT fast path.
