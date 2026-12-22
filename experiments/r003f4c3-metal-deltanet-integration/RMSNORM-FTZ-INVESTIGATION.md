# R003.F.4C.3 — Targeted FTZ Investigation of Production RMSNorm

## 1. Question

The R003.F.4C.2 DeltaNet audit found that the recovered double-single fast
path's relative-only error guard certified wrong results when Apple GPU
DAZ/FTZ deleted subnormal residuals (F1) and when exact signed zeros depended
on reduction order (F2). Does the already-integrated R003.F.4B production
`rmsnorm_f32_exact` Stage-1 path, and the R003.F.4C `rmsnorm_head_f32_exact`,
have the same exposure?

## 2. Measured device behaviour

R003.F.4C.2 probe (`evidence/probe-ftz-results.bin`, reproduced bit-identically
by the R003.F.4C.3 capability probe hash `0x25de2457`): Metal f32 arithmetic
in strict mode (`fastMathEnabled = NO`) treats subnormal inputs as zero and
flushes subnormal results to zero (DAZ/FTZ), contracts `a*b+c` to FMA, does
not reassociate, and canonicalises NaN payloads in hardware. The exact Sd
fallback is integer arithmetic and is not affected.

## 3. Defect reproduced on the real GPU

### 3.1 Full-row production RMSNorm (archived R003.F.4B shader)

Deterministic 4096-row search fixture
(`rmsnorm_fixture_tool.py gen --kind ftz_boundary --rows 4096 --cols 128
--seed 7`) targeted results near biased exponent 25 (`|p| ∈ [2^-102,
2^-101)`), where both the `dd_mul_f32` FMA residual and the `t.lo * w` term
can be subnormal (`< 2^-126`) and flushed. On the **archived R003.F.4B
shader**:

- `diffs_gpu_cpu = 364` across 4096 rows (`diffs_gpu_neon = 364`,
  `diffs_cpu_neon = 0`).
- Archived minimal row 0 (`ftz-counterexample-full-row0.bin`):
  `x[0] = 0x55651327` (1.574e13), `x[1] = 0x28128b2f` (8.135e-15),
  `w[1] = 0x3852e6b4` (5.028e-5), `eps = f32 1e-6` widened.
  GPU produced `0x0cbe2d68`, incumbent CPU produced `0x0cbe2d69`
  (**1 ulp wrong**, output exponent biased 25). The Stage-1 certificate
  accepted: `r.lo` was flushed to 0 and `err = |r.hi|*delta_dd` was itself
  subnormal and flushed, while the true double-single residual crossed the
  half-ulp boundary.

### 3.2 Head-wise RMSNorm (archived R003.F.4C shader)

The same search fixture on `rmsnorm_head_f32_exact` produced 52 differing
elements across 4096 rows. Archived minimal row 279
(`ftz-counterexample-head-row279.bin`, `x[0] = 0x55bc3967`,
`x[1] = 0x28f5526e`, `w[1] = 0x3852e6b4`): GPU `0x0d4264bc` vs CPU `0x0d4264bb`
(**1 ulp wrong**).

This confirms the Stage-1 guard defect class in both production RMSNorm
kernels. Raw logs/fixtures:
`evidence/ftz-counterexample-{full,head}-{before,after}.log`,
`evidence/ftz-counterexample-full-row0.bin`,
`evidence/ftz-counterexample-head-row279.bin`.

## 4. Bounded correction

Both `rmsnorm_f32_exact` (production full-row kernel) and
`rmsnorm_head_f32_exact` (recurrent head kernel) were tightened in this
experiment's shader copy (historical R003.F.4B/R003.F.4C archive files remain
byte-for-byte unchanged):

1. **Pass-1 exponent gate** `xe ∈ [88, 174]` instead of `[80, 174]`. For
   `x = m·2^(E-23)`, the exact `x^2` rounding residual is a nonzero multiple
   of `2^(2E-46)`; requiring biased `xe ≥ 88` (`E ≥ -39`) keeps it
   `≥ 2^-124`, normal. Out-of-domain rows fall to Stage 2/3.
2. **`dd_inv_sqrt_fast` input gate** `ve_e ≥ 48` (`ve ≥ 2^-79`) keeps Newton
   step residuals normal across the union domain.
3. **Certificate result gate** `he ≥ 27` (`half_ulp ≥ 2^-124`).
4. **Absolute FTZ budget floor** `R4C3_RMS_FTZ_FLOOR = 2^-112`, added to
   `|r.hi| * delta_dd`. Rationale: every flushable intermediate loses
   `< 2^-126`; nested `dd_mul_f32` scaling has `< 32` flushable f32 results
   per element; `32·2^-126 = 2^-121`, and the floor gives a factor >500
   margin. With the floor, `err` is always normal (never deleted by DAZ) and
   `|r.lo| < half_ulp - err` implies the true double-single value is within
   `half_ulp - delta_dd·|r.hi|` of the incumbent, including the incumbent's
   own binary64 rounding error. Anything rejected goes to exact Stage 2
   (parallel positive-only integer Sd + tight tie check) or Stage 3 (exact
   left-to-right binary64 Sd).
5. **Stage-1 fast-path domain** remains conservative: result exponent
   `he ≥ 27` means small outputs (`|r| ≲ 2^-88`, where the 2^-112 floor
   dominates half-ulp) are handled by exact Stage 2/3; ordinary O(1)
   activations keep the fast path.

The `rmsnorm_f32_2pass_fast` experimental kernel (not used by production)
was left unchanged and is explicitly out of the qualified production path.

## 5. Post-fix evidence

- Both minimal counterexamples: **diffs 1 → 0** on fixed shader
  (`ftz-counterexample-*-after.log`).
- 4096-row FTZ grid: **364/52 diffs → 0** for full/head pipelines.
- Qualification campaign (39 cases, including real 27B/0.8B dims, B=1..32,
  irregular tails, edge/wide/rounding/subnormal-square/NaN/eps variants):
  **all pass**, 0 diffs vs native NEON incumbent; 0 leaks; balanced stacks
  (`evidence/rmsnorm-qualification.json`, `evidence/rmsnorm-logs/`).
- Corrected DeltaNet campaign re-run against this shader: 28/28 cases,
  0 output/state diffs.

## 6. Residual claims and limits

- The absolute floor is justified conditional on the measured device
  behaviour (DAZ/FTZ, contraction, no reassociation, canonical NaN) and the
  bounded flushable-operation count of the Stage-1 chain; it is reinforced by
  the startup `probe_ftz` signature check. It is not claimed for untested
  Apple GPU generations.
- Per-row Stage-1 acceptance rate on real model activations is not exposed as
  a runtime counter by the production `rmsnorm_f32_exact` /
  `rmsnorm_head_f32_exact` kernels (the experimental `*_2pass_fast` flag
  counter is not on the production path); no rejection storm would affect
  correctness because rejected rows fall back to exact Stage 2/3, only speed.
  Benchmark fast-path acceptance therefore records the qualified device
  probe, zero-copy weight mapping, GPU Q8 coverage and graph=3 recurrent-core
  layer/fallback counters.
- Portable Gforth RMSNorm and native NEON RMSNorm agree on all finite inputs
  and differ in NaN payload selection; GPU matches native NEON bit-for-bit
  including NaN payloads. This is recorded as an incumbent divergence, not a
  relaxation of the numerical contract.
- The R003.F.4B archive itself still contains the defective shader for
  historical reproducibility; the production backend in this branch loads
  the corrected R003.F.4C.3 shader (this is verified in the integration
  milestone tests).
