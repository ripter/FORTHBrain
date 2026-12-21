# R003.F.3B — Proposal: Optional Performance-Oriented BF16 Contract

> **Status: PROPOSAL ONLY — Requires explicit project-owner decision before any implementation or production activation.**
> R003.F.3B does **not** weaken any existing numerical contract, does **not** invent a production tolerance, and keeps `dd_exp` / `f32_exp` strictly locked behind `TIER-EXPERIMENTAL` (`batch_capable=0`, `reuse_qualified=no`).

## 1. Motivation

R003.F.3B's strict Certified-EFT kernel (`bf16_a6_strict_dd_cert_s8`) already solves **decode** BF16 (`output.weight`, `B=1`):
- `a6` = **9.65 ms** vs CPU **20.75 ms** (2.15× faster) vs raw FP32 ceiling **6.83 ms** (only **2.8 ms** gap!).

However, on **batched prefill** (`attn_q`, `12,288×5,120`, `B=16..32`), preserving strict `TIER-FUSED2` bit-exact parity leaves large compute headroom on the table because Certified-EFT cannot target Apple M3 Max's `simdgroup_matrix` hardware:

| Implementation | `attn_q` `B=16` | `attn_q` `B=32` | Speedup vs Strict `a6` | Whole-Model 27B Logits (`p17`/`p55`) | Adversarial Worst-Case (`proj-qual`) |
|---|---:|---:|---:|---|---|
| Strict `a6_cert_s8_b4` (`TIER-FUSED2`) | 7.416 ms | 13.721 ms | 1.00× | `0/248,320` diffs | `0` diffs |
| Track B `b1_dd_tree_s8_b4` (uncertified DD) | 2.653 ms | 5.027 ms | **2.73×–2.80×** | **`0/248,320` diffs (`max_abs=0.0`)** | `max_abs=3.969`, nonfinite mism on `Inf/NaN` |
| Track B `b3_dd_safe_s8` (guarded DD, no tie cert) | 4.564 ms | 8.873 ms | 1.55×–1.62× | (not tested whole-model) | `max_abs=3.815e-6`, `0` nonfinite mism |
| Track C `c2_f32_gemm_t8_r4_b4` (FP32 tiled) | 0.948 ms | **1.390 ms** | **7.82×–9.87×** | `248,320/248,320` diffs (`max_abs=0.434`) | `max_abs=800.0`, nonfinite mism |
| Track C `c3_sgmm_f32` (`simdgroup_float8x8`) | **0.888 ms** | 1.477 ms | **8.35×–9.29×** | (not tested whole-model) | `max_abs=798.75`, `0` nonfinite mism |

## 2. Proposed Opt-In Contract Tiers (Owner Choice Required)

Two distinct options merit consideration as **explicitly opt-in**, named contract tiers (never default, never silently aliased to `TIER-FUSED2`):

### Option A — `TIER-METAL-BF16-DD-FAST` (Recommended First Step)
- Uses double-single accumulation with exception/NaN guards (hybrid of `b1_dd_tree_s8_b4` speed + `b3_dd_safe_s8` nonfinite handling).
- **Numerical property**: Preserves FP64-like ~48-bit mantissa on finite normal inputs; eliminates the `2^-45` tie-margin fallback.
- **Residual risk**: Rare halfway-tie flips (~`3.8e-6` on adversarial 49-bit cancellation fixtures) and potential divergence on extreme subnormal flush regimes.
- **Expected payoff**: ~2.8× faster BF16 `attn_q` prefill; ~1.4× faster `output.weight` decode (`6.93 ms` vs `9.65 ms`).

### Option B — `TIER-METAL-BF16-F32-FAST` (Higher Speed, Larger Divergence)
- Uses `c3_sgmm_f32` (`simdgroup_float8x8`) for `B >= 8` and `c1_f32_gemv_s32` / `c2_f32_gemm` for smaller `B`.
- **Numerical property**: Matches standard FP32-accumulated inference engines (comparable to `llama.cpp` Metal's BF16/FP32 accumulation semantics).
- **Residual risk**: `max_abs ~ 0.43` logit shift on `p17_prefill` (though argmax and greedy token matched on the bounded test); potential divergence on long multi-turn greedy rollouts or tight-margin choices.
- **Expected payoff**: **8×–10× faster** BF16 `attn_q` prefill (`0.89–1.39 ms` vs `7.42–13.72 ms`), unlocking the largest BF16-side speedup before moving to GPU-resident attention/DeltaNet/norm.

## 3. Suggested Evaluation Methodology Before Adoption

Before promoting either option to a selectable qualified tier:
1. **Cross-prompt KL divergence & top-1/top-5 agreement** over a diverse corpus (≥100 prompts across code, prose, math, long-context `>=1024` tokens, and tight-margin logit pairs) against `TIER-FUSED2`.
2. **Perplexity / NLL delta** on standard evaluation text (e.g., WikiText-2 subset) vs `TIER-FUSED2` and `llama.cpp` Metal.
3. **Explicit contract separation**: Unique `exec-id` signature, explicit CLI/env flag (e.g., `--bf16-contract dd-fast`), automatic incremental-state invalidation when switching tiers, and `reuse_qualified` only after multi-turn stability qualification.
4. **Exception preservation**: Mandate NaN/Inf/subnormal safety tests equivalent to `b3_dd_safe_s8` or explicit finite-only fallback gates.

## 4. Implications for Researchers

- Researchers studying **exact reproducibility, differential debugging, or numerical stability** should keep `TIER-FUSED2` (`auto` default), which is now **strictly faster than CPU on Metal**.
- Researchers studying **system throughput or comparing directly against `llama.cpp` / vLLM / MLX** should note that `TIER-FUSED2` is deliberately stricter than typical GPU inference engines. An explicitly labeled opt-in `F32` / `SGMM` tier allows apples-to-apples speed comparisons without corrupting FORTHBrain's strict parity baseline.
