# R003.F.4C.2 — Recurrent Head Normalization (`ssm_norm`)

Status: **not qualified in this assignment.** No defect was found in
`rmsnorm_head_f32_exact`, but no device qualification of it was completed
either: the session budget was consumed by the DeltaNet guard work (which
changed the fast-path contract). This document records the incumbent contract,
the candidate's design, what is inherited from R003.F.4B, what still needs new
justification, and the exact next steps.

## 1. Incumbent contract (from the production code)

`src/qwen35-recurrent.fs :: q35r-block-batch-rec-step` (lines 1019–1025) and the
single-token path apply, **per value head**, after the DeltaNet recurrence:

```
for i in 0 .. n_v-1:
    x  = attn + i*s_k*4          (the s_k-row output of that head)
    w  = ssm_norm.weight         (s_k elements, shared by all heads)
    y  = swiglu + i*s_k*4
    op-rmsnorm  ( x w y s_k ) ( F: eps )
z_gate · y  ->  op-silu-mul     (gating, separate operation)
```

Contract of `op-rmsnorm` → `rms-norm-f32` / `rmsnorm-f32-forth-neon`
(R003.F.4B `NUMERICAL-CONTRACT.md`): exact left-to-right binary64 sum of
squares, binary64 mean, `+ eps`, `sqrt`, `1/sqrt`, then `x*inv*w` rounded once
to binary32; weights, `eps` (an f32 model constant, widened exactly to f64)
and the row length come from the model, not from a GPU constant.

Elements that a GPU candidate must verify for the head case:

* `rows = n_v`, `cols = s_k = 128` (`27B`: `n_v = 48`; `0.8B`: `n_v = 16`), one
  reduction per head, no cross-head accumulation;
* row stride `s_k`, head stride `s_k`, both contiguous, and `w` shared;
* partial batches progress concurrently (`B` rows per head);
* the axis is the head axis only — the DeltaNet output rows of different heads
  must never be combined.

## 2. Candidate kernel

`rmsnorm_head_f32_exact` (`metal/r003f4c2-kernels.metal`, unchanged from
R003.F.4C): one SIMD group (32 threads) per row, four groups per threadgroup,
three stages —

1. double-single parallel reduction with a relative error budget and per-element
   tie checks (mirrors the R003.F.4B Stage 1 design, with `xe ∈ [80, 174]`
   i.e. `|x| ∈ [2⁻⁴⁷, 2⁴⁷)` and `x² ≥ 2⁻⁹⁴`, so the squares and their residues
   stay normal);
2. parallel exact `Sd` reduction with a tight tie check;
3. exact left-to-right binary64 `Sd` accumulation and scaling.

Stage 3 alone reproduces the incumbent; stages 1–2 are certified shortcuts.

## 3. Inherited properties

* The software-binary64 library (`Sd`, `sd_add_ieee`, `sd_mul_exact`,
  `sd_sqrt_exact`, `sd_div_exact`) is the R003.F.4B-certified implementation;
  it is integer arithmetic and therefore immune to the device DAZ/FTZ
  behaviour measured in this assignment.
* Stage 3's left-to-right association is the incumbent's.

## 4. What needs new justification

1. **Same device hazard class as DeltaNet F1.** The Stage-1 double-single
   shortcut uses hardware f32 arithmetic. Its own guard
   (`fabs(r.lo) < half_ulp − |r.hi|·delta_dd`, plus the `he ∈ (24, 253)` and
   exponent gates) is relative-only and contains **no absolute floor** for
   flushed intermediates, exactly like the rejected DeltaNet fast path. In the
   DeltaNet case that defect was reachable with two operand pairs; an analogous
   construction is possible for RMSNorm whenever a square's residual or an
   intermediate sum falls below `2⁻¹²⁶`. The head-normalization Stage 1 must
   therefore be treated as *unqualified until re-examined with the F1
   argument*, and any consequence for the already-integrated R003.F.4B
   `rmsnorm_f32_exact` must be assessed by R003.F.4C.3 — this assignment makes
   no claim about it.
2. **Signed zero.** The Stage-1/2 reductions use a different association from
   the incumbent's left-to-right sum; an exactly-zero sum of squares cannot
   occur (all terms are non-negative), but `x*inv*w` at a zero `x` with a
   zero signed weight (`ry[i] = (xb ^ wb) & 0x80000000`) is a hand-written
   special case, not a proven consequence of the incumbent, and must be
   exercised device-side.
3. **Geometry.** The 1-group-per-row reduction spans `cols = 128` in a single
   butterfly; the R003.F.4B certification was performed for its own reduction
   shapes (odd widths `1..5121`, `1024`, `5120`), not for this one. The
   tie-check constant `D_f` is derived from `cols` and `(cols+31)>>5`.
4. **Head/normalisation-weight aliasing** (`is_inplace` rejects `rx == ry` or
   `w_bits == ry`) must be exercised, including the production call pattern
   where the weight buffer is a borrowed page-aligned mmap buffer.
5. **Epsilon placement**: the GPU takes `eps` as binary64 bits
   (`eps_hi/eps_lo`) with an `eps_bad` range test (`eexp` outside `[920,1120]`
   → Stage 3). The CPU receives `q35r-eps` widened from f32; the widened
   binary64 value is exactly what the GPU receives through the recorder, but a
   per-case assertion is needed.

## 5. Plan for R003.F.4C.3 (bounded)

1. Build a fixture harness mirroring `qualify-delta-fixture.fs`: fixture file
   (rows × 128 `x` bits, 128 `w` bits, f64 `eps`), `gx-rec-rmsnorm-head` on the
   GPU against `op-rmsnorm` on the CPU, batch/partial-batch splits, canaries,
   repeatability, stack and leak counters.
2. Case list: real 27B/0.8B head counts; zero rows; zero weights; subnormal
   inputs; extreme finite; `±0`; Inf/NaN combos; tiny and zero epsilon;
   `x` values at rounding boundaries; wide dynamic range inside the Stage-1
   exponent window; and a **deliberately constructed F1-style case**
   (products/sums whose residues are subnormal) to test whether the current
   Stage-1 guard can be made to certify a wrong value.
3. If a counterexample appears, apply the same correction shape used for
   DeltaNet (absolute floor, minimum exponent, budget floor, zero exclusions)
   and re-qualify; if not, record the negative result with the searched domain.

## 6. What this assignment does *not* claim

* No certification of `rmsnorm_head_f32_exact`, `rmsnorm_f32_exact` or any
  other existing RMSNorm implementation.
* No claim that the R003.F.4B RMSNorm fast path is sound under the FTZ
  behaviour measured here; the observation in §4.1 is a *risk to be checked*,
  not a demonstrated defect.
