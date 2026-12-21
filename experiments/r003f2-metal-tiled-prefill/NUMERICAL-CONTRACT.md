# R003.F.2 — Numerical Contract & Verification Results

Status: **FIXED PRE-EVALUATION — VERIFIED PASS (ALL GATES UNRELAXED)**  
Contract tier: `TIER-METAL-FUSED2-EXP` (7), opt-in binary32 experimental Metal Q8_0 fused2-order tier (not strict-parity, not binary64).  
CPU contracts and defaults remain completely unchanged.

## 1. Qualification Gates & Summary

| Scope | Fixed Gate | Result | Evidence |
|---|---|---|---|
| Real-tensor microbench sweep | Byte-identical (`byte_eq=1`, `mism=0`, `nonfin=0`) vs `b1` across 27B & 0.8B (`B=1,2,3,4,7,8,13,16,32,64`) | **1,253/1,253 PASS** | [`evidence/kernel-bench-summary.json`](evidence/kernel-bench-summary.json) |
| Projection edge-case & adversarial suite | `M ∈ {2,4,6,8,14,16,30,32,48,512}`, `K ∈ {32..1024}`, `B ∈ {1,2,3,4,5,7,8,13,16,32}`, 4 adversarial patterns (LCG, special binary16, `-128*-128` extrema, `2e12` cancellation), 16B canaries, repeatability, stack balance | **195/195 PASS** (`f2_s32_r1`, `f2_t8_r4`, `f2_t8_r2_b8`, `f2_t8_r4_b4` ALL **39/39 byte-identical**, `0.0/0.0`, `nonfin=0`) | [`evidence/projection-qualification.json`](evidence/projection-qualification.json) |
| Whole-model `Qwen3.5-0.8B` (`B=1..16` matrix) | Complete `248,320`-float (`993,280`-byte) logits across `cpu_r002`, `b1`, `opt_f1`, `opt` (grouped & sync), `B=1..16`, partial `17`/`55`, `B=32` fallback (pre-promotion), greedy/seeded streams, incremental reuse, overflow recovery, all transitions | **122/122 byte-identical** (`max_abs=0.0`, `nonfin=0`, `stream=True`, `trans_ok=True`, `b32_fb_ok=True`) | [`evidence/numerical-validation-08b.json`](evidence/numerical-validation-08b.json) |
| Whole-model `Qwen3.8-27B` (`B=1..16` matrix) | Same complete matrix on `Qwen3.8-27B-UD-Q8_K_XL.gguf` | **122/122 byte-identical** (`max_abs=0.0`, `nonfin=0`, `stream=True`, `trans_ok=True`, `b32_fb_ok=True`) | [`evidence/numerical-validation-27b.json`](evidence/numerical-validation-27b.json) |
| `B=1..32` promotion addendum (`0.8B` & `27B`) | Complete logits `B=32 == B=16` on `p17`, `p55`, `card185`, reuse (`repeat`, `ext_p25`, `B=32↔16`), `B=33` rejection (`GATE-FAIL-MAX-B` + throw), `MTL_DEBUG_LAYER=1` debug & `group_wait` fault at `B=32` | **PASS on BOTH models** (12/12 byte-identical logits, `overmax=True`, `inc=True`, `debug=True`, `fault=True`, `live_bufs=0`, `live_grps=0`) | [`evidence/b32-qualification.json`](evidence/b32-qualification.json) |
| Fault injection & `MTL_DEBUG_LAYER=1` (`B=16` tiled) | Direct `brain-close` hook order, backend switch close, `buffer_nocopy` fault, all 6 `group_*` fault phases, zero leaks, zero Metal validation errors | **10/10 PASS** (`live_bufs=0`, `live_grps=0`) | [`evidence/failure-validation.json`](evidence/failure-validation.json) |

## 2. Transition & Invalidation Matrix (Verified Identical on `0.8B` & `27B`)

| Transition | Expected Reason | Observed |
|---|---|---|
| `opt → opt_f1` | `state-invalidated` | `state-invalidated` |
| `opt_f1` repeat | `none` (reused) | `none` |
| `opt_f1 → b1` | `state-invalidated` | `state-invalidated` |
| `b1` repeat | `none` (reused) | `none` |
| `b1 → opt` | `state-invalidated` | `state-invalidated` |
| `opt → b4` / `b4` repeat / `b4 → opt` | `state-invalidated` / `backend-unqualified` / `state-invalidated` | PASS |
| `opt → simd_exp` / repeat / `→ opt` | `state-invalidated` / `backend-unqualified` / `state-invalidated` | PASS |
| `opt → sgmm_exp` / repeat / `→ opt` | `state-invalidated` / `backend-unqualified` / `state-invalidated` | PASS |
| `metal → native → metal` | `state-invalidated` | `state-invalidated` |
| `grouped → sync → grouped` | `state-invalidated` | `state-invalidated` |

## 3. Rejected Hardware MMA Contrast (`sgmm_f32_exp` / `sgmm_exp`)

Evidence: [`evidence/sgmm-unqualified-eval.json`](evidence/sgmm-unqualified-eval.json).

| Model | Projection `max_abs` / `max_rel` (real tensors) | Adversarial Proj `max_abs` / `max_rel` | Whole-Model `max_abs` (`≤0.25`) | Whole-Model `max_srel` (`≤0.05`) | Greedy Match | R003.B/C Gate |
|---|---|---|---:|---:|---|---|
| `Qwen3.5-0.8B` | `1.53e-5` / `4.48e-6` | `5.37e8` / `0.0667` | **`0.347224`** | **`0.311640`** | `True` | **FAIL** |
| `Qwen3.8-27B` | `1.64e-4` / `4.22e-5` | `5.37e8` / `0.0667` | **`0.507755`** | **`0.442188`** | `True` | **FAIL** |

Even though `sgmm_exp` matched greedy 8-token streams on both models and had `~1e-4` error on single real projections, rounding-order drift amplified across 24–64 layers and **failed both R003.B/C complete-logit gates**. It remains strictly unqualified and excluded from state reuse.
