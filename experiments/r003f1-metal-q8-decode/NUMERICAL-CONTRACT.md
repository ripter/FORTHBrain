# R003.F.1 — Numerical Contract (Fixed Before Candidate Evaluation)

Status: **FIXED PRE-EVALUATION**  
Contract tier: `TIER-METAL-FUSED2-EXP` (7), opt-in binary32 experimental Metal Q8_0 fused2-order tier (not strict-parity, not binary64).  
CPU contracts and defaults remain completely unchanged.

## 1. Purpose

Define unrelaxed correctness gates **before** measuring or integrating any R003.F.1 Metal Q8_0 decode kernel candidate. A faster candidate that fails qualification may be archived as explicitly unqualified research evidence, never as the qualified default.

## 2. Qualification Gates for Adoption into `TIER-METAL-FUSED2-EXP`

### 2.1 Projection-Level Gates

Every candidate under evaluation for adoption into `TIER-METAL-FUSED2-EXP` must pass all checks on identical Q8_0 weight and activation bytes:

1. **Against independent portable binary64 reference (`matmul-q8_0-q8_0-scalar`):**
   - Zero nonfinite outputs (`NaN`, `Inf`).
   - Exact repeatability across repeated invocations.
   - Untouched 16-byte prefix and suffix output canaries.
   - R003.A bounds on standard-range fixtures:
     - `max_scaled_rel = max(|y - ref| / max(1, |ref|)) <= 1e-4`
     - `max_abs <= max(1e-4, K * 1e-5)`
2. **Against incumbent Metal `b1` (`q8_0_projection_fused2`):**
   - **Byte-identical FP32 output:** `max_abs_diff == 0.0`, `mismatched_elements == 0`, exact SHA-256 / byte equality on every tested shape, batch size, and adversarial fixture.
3. **Edge-case and adversarial coverage:**
   - Shapes: `M in {2, 4, 6, 8, 48, 512}` (covers `M % 4 == 2` and `M < 256`), `K in {32, 64, 96, 128, 224, 256, 288, 1024}` (covers odd `blocks = 1, 3, 5, 7, 9` and tail remainders mod 8), `B in {1, 2, 3, 4, 7, 8, 16}`.
   - Real tensors sliced zero-copy from both `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` and `Qwen3.8-27B-UD-Q8_K_XL.gguf`.
   - Adversarial Q8_0 patterns:
     - Mixed LCG values.
     - Zero, negative zero, subnormal, small normal, negative, and max-finite binary16 scales (`0x0000`, `0x8000`, `0x0001`, `0x8001`, `0x0400`, `0xBC00`, `0x7BFF`, `0xFBFF`).
     - Quantized int8 extrema (`-128`, `+127`, including all `-128 * -128` verifying no `int16` overflow).
     - Reduction-order-sensitive cancellation fixtures (large positive/negative block cancellation where altering accumulation or lane reduction order produces nonzero diff).
   - Executable Forth stack-balance checks (`depth`, `fdepth`).

### 2.2 Whole-Model Gates (`Qwen3.5-0.8B` AND `Qwen3.8-27B`)

Complete FP32 logit vectors (`248,320` floats = `993,280` bytes per step) compared across prefill (`step_0`) and 4 committed decode steps (`step_1..step_4`):

- **Byte-identical (`max_abs_diff == 0.0`, `mismatches == 0 / 248,320`, `nonfinite == 0`)** against both incumbent Metal `b1` and native R002 CPU (`cpu_r002`) across:
  - `metal_sync` (`B=1`), `metal_grouped` (`B=1, 2, 4, 8, 16`), exact batch `16`, partial trailing batches `17` and `55`, `B=32` fallback (`eff=1`, `batch-over-max`), and `metal_r002_b16` (R002 BF16 GEMM + native NEON elementwise).
  - Greedy and seeded 8-token streams (exact token-ID sequence equality).
  - Incremental state reuse (`repeat`, `samp_change`, `ext_p25`), edited-history replay (`p17_edit`), and context-overflow recovery.
  - Kernel and backend transitions:
    - `opt -> b1` (`state-invalidated`)
    - `b1 -> opt` (`state-invalidated`)
    - `opt -> b4` (`state-invalidated`), repeat `b4` (`backend-unqualified`)
    - `b4 -> opt` (`state-invalidated`)
    - `metal -> native -> metal` (`state-invalidated`)
    - `grouped -> sync -> grouped` (`state-invalidated`)
- Fast math remains **disabled** (`compile_flags = 0`).
- Zero Metal API validation errors/warnings under `MTL_DEBUG_LAYER=1`.

## 3. Unqualified Research Contrast Candidates

Candidates that intentionally alter reduction order (specifically `simd_fast_r4`, free-order `simd_sum`) are **not** eligible to replace `b1` under `TIER-METAL-FUSED2-EXP`. They are evaluated against the fixed R003.B/C whole-model gates purely as research evidence:

- Zero nonfinite values in either complete logit vector.
- `max_abs_diff <= 0.25`.
- `max_scaled_rel = max(|a - b| / max(1, |b|)) <= 0.05`.

Any failure is reported honestly; gates are never relaxed.
