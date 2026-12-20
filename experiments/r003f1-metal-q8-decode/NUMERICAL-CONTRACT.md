# R003.F.1 — Numerical Contract & Verification Results

Status: **FIXED PRE-EVALUATION — VERIFIED PASS (ALL GATES UNRELAXED)**  
Contract tier: `TIER-METAL-FUSED2-EXP` (7), opt-in binary32 experimental Metal Q8_0 fused2-order tier (not strict-parity, not binary64).  
CPU contracts and defaults remain completely unchanged.

## 1. Qualification Gates & Results Summary

| Scope | Gate (fixed before evaluation) | Result | Evidence |
|---|---|---|---|
| Real-tensor microbench sweep | Byte-identical (`byte_eq=1`, `mism=0`, `nonfin=0`) vs `b1` across 27B & 0.8B (`B=1, 16`, `tx=64, 128, 256`) | **306/306 PASS** (`0` failures) | [`evidence/kernel-bench-summary.json`](evidence/kernel-bench-summary.json) |
| Projection edge-case & adversarial suite | `M in {2,4,6,8,48,512}`, `K in {32..1024}`, `B in {1,2,3,4,7,8,16}`, 4 patterns (LCG, zero/subnormal/neg/max binary16, `-128*-128` extrema, `2e12` cancellation), 16B canaries, repeatability, stack balance | **111/111 PASS** (`f2_s32_r1` 37/37 & `f2_t8_r4` 37/37 byte-identical to `b1`, `nonfin=0`, `live_bufs=0`, `live_grps=0`) | [`evidence/projection-qualification.json`](evidence/projection-qualification.json) |
| Whole-model `Qwen3.5-0.8B` | Complete `248,320`-float (`993,280`-byte) logits across `cpu_r002`, `b1`, `opt`, `sync`, `B=1..32`, `metal_r002_b16`, greedy & seeded 8-tok streams, incremental reuse, overflow recovery, all transitions | **116/116 byte-identical** (`max_abs=0.0`, `nonfin=0`, `stream=True`, `trans_ok=True`) | [`evidence/numerical-validation-08b.json`](evidence/numerical-validation-08b.json) |
| Whole-model `Qwen3.8-27B` | Same complete matrix on `Qwen3.8-27B-UD-Q8_K_XL.gguf` | **116/116 byte-identical** (`max_abs=0.0`, `nonfin=0`, `stream=True`, `trans_ok=True`) | [`evidence/numerical-validation-27b.json`](evidence/numerical-validation-27b.json) |
| Fault injection & `MTL_DEBUG_LAYER=1` | Direct `brain-close` hook order, backend switch close, `buffer_nocopy` fault, all 6 `group_*` fault phases, zero leaks, zero Metal API validation errors | **10/10 PASS** (`live_bufs=0`, `live_grps=0`) | [`evidence/failure-validation.json`](evidence/failure-validation.json) |

## 2. Transition & Invalidation Verification (Verified Identical on Both Models)

| Transition | Expected Replay Reason | Observed (`0.8B` & `27B`) | Reused Tokens |
|---|---|---|---:|
| `opt -> b1` | `state-invalidated` | `state-invalidated` | 0 |
| `b1` repeat | `none` | `none` | 17 |
| `b1 -> opt` | `state-invalidated` | `state-invalidated` | 0 |
| `opt -> b4` | `state-invalidated` | `state-invalidated` | 0 |
| `b4` repeat | `backend-unqualified` | `backend-unqualified` | 0 |
| `b4 -> opt` | `state-invalidated` | `state-invalidated` | 0 |
| `opt -> simd_exp` | `state-invalidated` | `state-invalidated` | 0 |
| `simd_exp` repeat | `backend-unqualified` | `backend-unqualified` | 0 |
| `simd_exp -> opt` | `state-invalidated` | `state-invalidated` | 0 |
| `metal -> native -> metal` | `state-invalidated` | `state-invalidated` | 0 |
| `grouped -> sync -> grouped` | `state-invalidated` | `state-invalidated` | 0 |

## 3. Rejected Contrast Candidate (`simd_fast_r4` / `simd_exp`)

Evaluated against fixed R003.B/C whole-model gates (`nonfinite == 0`, `max_abs <= 0.25`, `max_scaled_rel <= 0.05`) in [`evidence/simd-unqualified-eval.json`](evidence/simd-unqualified-eval.json):

| Model | `max_abs_diff` | `max_scaled_rel_diff` | `nonfinite` | Greedy Match | R003.B/C Gate |
|---|---:|---:|---:|---|---|
| `Qwen3.5-0.8B` | `0.343737` (> `0.25`) | `0.299490` (> `0.05`) | 0 | True | **FAIL** |
| `Qwen3.8-27B` | `0.597193` (> `0.25`) | `0.434235` (> `0.05`) | 0 | True | **FAIL** |

`simd_exp` is **never** default and **never** reuse-qualified. Note: catastrophic-cancellation pattern `pat=3` (`2e12` vs `5e5`) in `projection-qual-test.fs` specifically confirms exact binary32 bit-identity between `opt` and incumbent `b1` (both differ equally from binary64 under extreme cancellation, as expected for a binary32 kernel).
