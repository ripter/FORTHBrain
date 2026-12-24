# R003.G.2C — Certification Analysis of the Strict BF16 Projection Cascade

Status labels used below: **[M]** mathematical argument about the written
arithmetic; **[C]** conditionally justified guarantee (holds when stated domain
guards hold — otherwise the row takes the exact level); **[E]** empirical
coverage only (qualified fixtures, not a proof).

## 1. What has to be certified

The reference is the CPU **binary64 tree value** `T` (BF16-NUMERICAL-CONTRACT.md),
not the exact real sum `v`. A certified result `hi` claims
`RN32(T) = hi`, where `RN32` is round-to-nearest-even to binary32. Two
independent deviations separate a fast-path value from `T`:

* `T = v + δ`, with `|δ| ≤ 2^-53 · S`, `S = Σ_i |a_i + p_i|` over every
  binary64 FMA of the main loop, the tree additions and the tail (each such
  operation rounds a real sum `a + b` with error ≤ `2^-53·|a + b|`).
* A double-single (L1) or triple-single (L2) accumulator holds
  `v' = v + ε` with `ε` bounded below.

Certification test (both levels): with `hi` the leading float and `lo` the
remaining part of the accumulated value,
`|v' − hi| ≤ |lo| + ε_b`, accept iff `|lo| + ε_b + δ_b < mid(hi)`, where
`mid(hi)` is the distance from `hi` to the nearest binary32 rounding midpoint
(`0.25 ulp` at a power of two, else `0.5 ulp`) and `ε_b + δ_b` is the
certified error bound.

## 2. Re-examination of the incumbent `a6` certificate

The incumbent `bf16_a6_strict_dd_cert_s8` (`df_fma_cert`) keeps a per-row
`sum_abs = Σ (|acc.hi| + |p_hi|)` over the incumbent lane order, the 3-float
errors `s.lo + (acc.lo + p_lo)` and an accepted margin
`2^-45 · sum_abs + 1e-33`.

* **[M]** Lanes are the incumbent lanes (`lane l ↔ k ≡ l mod 8`), so `acc.hi`
  tracks `a_i` and `Σ(|acc.hi| + |p_hi|) ≥ S`; the tree error is therefore
  bounded by the certified margin: `2^-53·S ≤ 2^-53·sum_abs`.
* **[M]** The double-single error per FMA is the rounding of
  `s.lo + (acc.lo + p_lo)` (two binary32 additions on quantities ≤ `2^-24·H`,
  `H = |acc.hi| + |p_hi|`), i.e. ≤ `3·2^-48·H` after normalization; TwoProd,
  both TwoSums and the tree's `df_add_cert` are error-free. Total
  `|ε| ≤ 3.12·2^-48·sum_abs`.
* **[M]** Combined bound `3.13·2^-48·sum_abs < 2^-45·sum_abs` (2.56× margin).
  So the incumbent certificate does bound differences from the CPU tree, not
  merely from the real sum. **No soundness defect was found in the ordinary
  domain.**
* **[C]** Flush-to-zero: every flushed binary32 value loses ≤ `2^-126`
  absolutely. The `1e-33` floor covers up to ~3 losses per element for
  `K ≤ 28,000` (27B: `K = 5,120`, 5.5× margin). Products/partials are guarded
  to `≤ 2^90` (`p_hi ∈ [2^-94, 2^90]`), and certification requires a result
  exponent in `[27, 247]`.
* **[C]** Exact-zero operands are skipped by a branch (not an arithmetic
  approximation); an `Inf`/`NaN` partner raises the flag. Zero rows return
  `+0.0`, the CPU value.
* **[E]** `evidence/…/kernel-qualification.json` re-runs the incumbent on all
  fixtures (0 differences vs CPU, including 961 non-finite words).

**Where the incumbent certificate is weak is cost, not soundness.** Its margin
(`2^-45·sum_abs`) is dominated by the double-single error term, which is ~2^5
times larger than the tree-error term it protects against. Because `|lo|` is
uniformly distributed in the rounding cell, a row fails with probability
`≈ 2·ε_b/ulp(result)`: the archived fallback rates (0.59–0.80 % of real rows)
and the 27B R003.G.2C measurements reproduce this. Each exact-integer fallback
row costs a single-SIMD-group serial chain (measured ≈ 0.7 ms per isolated
row), which dominates K/V and a large part of Q decode time
(`BASELINE-KERNEL-PROFILE.md`).

## 3. R003.G.2C cascade

### 3.1 L1 — vectorized double-single

`r2c_l1_fma4`: float4 lanes process 4 contiguous `k` per thread; component `c`
of the vector accumulates `k ≡ c (mod 8)` in ascending order, i.e. **each
component is exactly one incumbent lane**, so `sum_abs` is the incumbent's
magnitude sum while the end-of-row association (component reduction
`(c0+c2)+(c1+c3)`, then the 8-thread `xor 2,4,1` tree) is free — any
association of the same products has the same bound. Margin `2^-45·sum_abs`
(reasoning of §2), guard `!(|p_hi| ≤ 2^90)` per component (overflow, `Inf` and
`NaN` fail the comparison; `p_hi == 0` passes with only an absolute
`≤ 2^-126` loss, covered by the `1e-32` floor for `K ≤ 65,536`).
A separate partial-sum guard is unnecessary: `|partial| ≤ (K/8)·2^90 ≤ 2^103`.

### 3.2 L2 — triple-single with exact low-part handling

`r2c_l2_fma4` accumulates `(h, m, l)`; every intermediate sum is error-free
(`TwoSum`); only the fourth-order remainder `e2+e3+e4+e5` (`~2^-48·H`) is
rounded, giving **[M]** `|ε| ≤ 5·2^-72·H` per step. `sum_abs` is
`Σ |a_i + p_i|` (the quantity the binary64 rounding error is relative to; `hh`
agrees with `a_i + p_i` to a relative `2^-23`), so the margin is
`2^-53·(1 + 2^-20)·sum_abs + 1e-32`: **[M]** it dominates the CPU tree error
with a `2^-20` relative slack for the binary32 evaluation of the bound itself,
and dominates the L2 error by more than `2^16`.

### 3.3 L3 — exact integer binary64

Identical to the production fallback (`sd_fma_fast`, `sd_finish_row_s8`,
`sd_to_f32_bits`): incumbent order, ARM64 NaN priority, no GPU floating-point
arithmetic. Reached when a guard flag is set, the result exponent is outside
`[27, 247]`, or the margin test fails. `K = 0` or `K > 65,536` go straight to
L3.

### 3.4 Expected and measured acceptance

**[M/E]** With `lo` uniform in the rounding cell, `P(L1 fails) ≈ 2·2^-45·S/ulp`,
`P(L2 fails | L1 failed) ≈ (2^-53/2^-45) ≈ 1/256`, so `P(L3) ≈ 2^-45·S/ulp`.
Measured on isolated real-weight runs: 0.1–0.3 % of rows enter L2, `≈4e-5`
reach L3 (synthetic deterministic activations); on the real 27B graph=4 run
(first 65-token prompt, 8 new tokens, selector `a7all`), device counters:
**23,426 of 1,032,192 rows entered L2 (2.27 %) and 158 reached L3 (0.0153 %)**;
per Q decode call that is `≈1.9` L3 rows, per K/V decode call `≈0.16`.

## 4. Defects found and corrected during this assignment

1. **Candidate tail defect (new code, caught by the qualification harness).**
   The K-remainder loop (`k` in `[K & ~31, K)`) first ran on *every* lane of
   the row, so each lane added the whole remainder and the tree returned up to
   8× the true sum (tiny results were L1-certified). Detected by the
   `small_*`/`prodK_K*` fixtures (all outputs wrong for `K % 32 ≠ 0`) and by
   negative control `nc4`; fixed by applying the remainder on lane 0 only,
   after the tree. Durable regression fixtures remain in the suite
   (`k_tail` class, 61 fixtures).
2. **Stack-balance defect (generated production word).** The first version of
   `mt-bf16-stats-read` leaked one cell per call when the execution graph was
   idle; caught by the whole-model `DEPTH=0` checks (observed `DEPTH=74`),
   fixed with an explicit `drop`. The graph=2/graph=4/selectors drivers now
   report `DEPTH=0  FDEPTH=0`.
3. **Diagnostic twin layout defect (`a8b2d`).** Diagnostic per-level writes for
   the second token of a 2-token tile went to `row+1` of the first token
   instead of the next token's slot; the production kernel was unaffected
   (its atomic counters matched the per-token a7 levels exactly). Fixed with an
   explicit stride; the harness now cross-checks counters against per-row
   levels on every fixture (`counter_diag_mismatches = 0`).

4. **Encoder-binding defect (integration; found by whole-model qualification).**
   The graph=2/3 pre-projection slots (`mt-encode-pre-slot`) still encoded BF16
   projections with the 3-buffer incumbent encoder after the selector began to
   return the `a7` pipeline, so the kernel read its parameters from an unbound
   slot and every graph=2 batched-prefill BF16 Q projection (B ≥ 2) was wrong
   while graph=4 was exact. Detected by the 27B selector driver
   (`q8_b32_g2_p55`, `q8_long_g2_p166`: all 248,320 logits differed) and by the
   graph=2-vs-CPU driver; fixed with a shared 4-buffer encoder
   (`mt-gx-rec-bf16-proj-a7`) used by graph=2/3 slots and graph=4. After the
   fix all twelve whole-model drivers pass on both models. Kernel-level
   qualification cannot see this class of defect; the 27B selector cases are
   the durable guard (opt-in test in
   `tests/test_metal_bf16_projection_r003g2c.py`).

No defect was reproduced in the incumbent `a6` certificate or in the CPU
reference over the bounded domain tested.

## 5. What is established, and what is not

* **[M]** Bounds of §2–§3 given the stated guards; **[C]** absolute FTZ losses
  bounded by the floor for `K ≤ 65,536` (L1/L2) with results outside the
  certified exponent window taking L3; **[E]** fixture coverage including
  signed zeros, BF16/F32 subnormals, `±2^60` tree-order and lane-order
  fixtures, exact and near midpoints, overflow, `Inf`/`NaN` payloads, odd
  rows/K tails, exhaustive K=1 BF16 patterns, offsets/strides/canaries and
  repeat execution.
* Not established: a formal proof for `K > 65,536` (guarded to L3), behaviour
  of certification on signalling-NaN operands beyond the tested patterns (all
  such rows are flagged to L3 in production hardware), and performance of the
  L3 serial chain (bounded by §4 of `BASELINE-KERNEL-PROFILE.md`).
