# R003.F.4C.2 — Fast-Path Guard Analysis

Scope: the `s_k == 128` SIMD fast path of `ssm_delta_f32_exact` (the recovered
R003.F.4C.1 kernel) and the corrected R003.F.4C.2 kernel. Companion reading:
`DELTANET-NUMERICAL-CONTRACT.md` (what the incumbent executes),
`CANDIDATE-DISPOSITIONS.md` (integration dispositions).

Question asked by the assignment: **does each guard provide a defensible
guarantee of identical rounded results to the incumbent CPU implementation?**

Answer: **no, as recovered** — two independent soundness defects were found and
are reproduced on hardware. A corrected guard is supplied and is defensible
over a clearly stated, narrower domain with exact fallback elsewhere.

---

## 1. What a guard has to prove

The fast path computes a value `V̂` and must equal the incumbent's binary32
result `fl32(V_inc)`. Both differ from the exact real value `V`:

```
V_exact  = exact real arithmetic on the f32 inputs
V_inc    = V_exact + e_inc      |e_inc| ≤ γ_inc · Σ|terms|      (binary64 chains)
V̂        = V_exact + e_dd       |e_dd|  ≤ γ_dd  · Σ|terms|      (float-float)
                                            + absolute losses not modelled by γ_dd
```

A correct certificate needs a bound `E ≥ |e_inc − e_dd| + (unmodelled losses)`
such that the observed distance of `V̂` from a candidate binary32 value is more
than `E` away from the rounding boundary. The recovered guard implements the
right *shape* of that argument (compare the double-single residual against the
half-unit-in-last-place distance, decreased by a budget) but its budget
covered only the two relative terms.

## 2. The recovered guards (transcription)

For each of the four fast-path steps the recovered kernel computes a
double-single result `(hi, lo)` and certifies it with

```
ulp      = fl32(2^(exp(hi) − 23))
half_ulp = (hi is a power of two and lo < 0) ? ulp/4 : ulp/2
accept   ⟺  he in (24, 253) ⋀ isfinite(hi, lo) ⋀ |lo| < half_ulp − err
```

with `err` built from `abs_sum = Σ|hi_term|`:

* delta / output: `err_dot = (48·2⁻⁴⁸ + 134.4·2⁻⁵³)·abs_sum·2`,
  `err_del = (err_dot + (|v| + |acc|)·1.5e-14)·|β| + |del.hi|·1.5e-14`, and
  the output variant scaled by `|scale|`;
* decay: `|hi|·1e-12`;
* correction: `(|md| + |dk.hi|)·1.5e-14 + |res.hi|·1.5e-14`.

The power-of-two/quarter-ulp tie handling, the finiteness requirement and the
upper exponent bound are correct. So is the inclusion of the *incumbent's* own
binary64 error in `err_dot`: it is what turns "agrees with the exact value"
into "agrees with the incumbent".

## 3. Findings

### F1 — The device drops subnormal values; the budget does not model it (unsound)

Measured on this machine (`evidence/probe-ftz.log`, `probe-ftz-results.bin`):
Apple-GPU f32 arithmetic in the *strict* compile configuration
(`fastMathEnabled = NO`) treats subnormal inputs as zero and flushes subnormal
outputs to zero. The error-free `two_prod` residual of a perfectly ordinary
product is silently destroyed when it falls below 2⁻¹²⁶ (probe case 3:
`x = 2⁻⁵¹(1+2⁻²³)` → residual `2⁻¹⁴⁸` reported as `0`; IEEE gives `2⁻¹⁴⁸`).

Consequence: for any row whose residues are subnormal the double-single dot
product degenerates to *float-precision accumulation of the rounded products*,
with an absolute error of up to `2⁻¹²⁶` per discarded value, while the guard's
budget is `≈ 3.7e-13 · Σ|terms|`, i.e. **15 to 80 orders of magnitude smaller
in this regime**. The certificate then *certifies a wrong value*: its residual
`lo` is (correctly) tiny, so `|lo| < half_ulp − err` holds vacuously.

Device-confirmed counterexample (`evidence/counterexample-record.json`,
`counterexample-fixture.bin`, `counterexample-device.log`):

* shape `B=1, n_v=2, n_k=1, s_k=128`; 64 columns hold the pair
  `(m, k) = (2⁻⁷⁷·1.x, 2⁻³⁰·1.y)` and 63 columns the same pair with `m`
  negated, so the float products cancel to one product's worth while the
  (subnormal) residues of both signs add coherently; `v = 0`, `β = 2⁵⁶`,
  `decay = 1.0`, `q = 1.0`;
* recovered kernel, **every one of the 256 rows takes the fast path**
  (`delta_fast = 256`, model-confirmed and device-consistent);
* GPU vs incumbent: **256/256 output elements wrong** (`0x99326b9e` vs
  `0x99326bb4`, 22 ulps) and **32 512/32 768 state elements wrong**.

The case is minimal in the sense that only two distinct operand pairs are used;
it is archived with its exact bit patterns and rebuilds byte-for-byte with
`tools/make_counterexample.py --from-json`.

### F2 — Signed zero under a different reduction order (unsound)

The incumbent's chains are ordered `c mod 4`; the fast path reduces per lane
and through a butterfly. When an accumulation is *exactly zero*, IEEE rules
make the sign order dependent (`(+0)+(−0) = +0` but `(−0)+(−0) = −0`). A
magnitude-only certificate cannot see the difference — its residual is `0`, so
the guard always accepts.

Device evidence: the `signed_zero` qualification case (state and `v` drawn
from `±0`) produced **8 192/32 768 differing state elements** with the
intermediate kernel that carried the F1 correction but still admitted exact
zeros (`evidence/signed-zero-recovered-kernel.log`, produced by re-running the same
fixture against the recovered R003.F.4C shader).

Correction: exact zeros are excluded from the fast domain and a fast step
additionally requires a non-zero accumulation, so any order-dependent signed
zero is produced by the exact transcription instead.

### F3 — The guard arithmetic itself can be flushed

`err` is proportional to the magnitudes; for small results it can fall below
2⁻¹²⁶ and be **deleted by DAZ**, which removes the safety margin in the unsafe
direction, while `half_ulp − err` flushing to zero pushes in the safe
direction. The corrected kernel enforces

* result exponent `he ≥ 27` → `half_ulp ≥ 2⁻¹²⁴` (margin and compared residual
  are never in the flushed range; a flushed residual of magnitude < 2⁻¹²⁶ then
  cannot change the rounding conclusion);
* `err ≥ 2⁻¹²⁰` → the budget itself is a normal number.

### F4 — Contraction

The device contracts `a*b + c` into an FMA (probe cases 4 and 5). In the
double-single library this touches only second-order terms (`dd_mul_f32`'s
`+ a.lo*b` and `dd_mul`'s `… + a.lo*b.hi`); the model reproduces the device
with contraction enabled and matches it bit-for-bit, and the corrected budget
absorbs the difference. No defect found, but the *recovered* budget did not
state this assumption explicitly.

### F5 — What the guards got right

* The relative budget is conservative in the ordinary domain: the bound
  `γ ≈ (48·2⁻⁴⁸ + 134.4·2⁻⁵³)·2` dominates the float-float accumulation error
  (nine sequential double-single additions, each ≤ 3u²·(|a|+|b|) with
  `u = 2⁻²⁴`, on 128 terms) and the incumbent's binary64 chain error
  (`γ₃₅ ≤ 1.05·128·2⁻⁵³`).
* Cancellation, ill-conditioned sums and large dynamic range are handled
  *inside the regular domain* because the budget scales with `Σ|terms|` while
  the acceptance threshold scales with the result magnitude: strongly
  cancelling rows fall back automatically.
* The quarter-ulp tie handling below powers of two is correct.
* Every fall-back recomputes the value through the exact software-binary64
  transcription, never an approximation.

## 4. The corrected guard

Guard obligations in the corrected kernel (`metal/r003f4c2-kernels.metal`):

1. **Domain**: every operand entering a fast step is a *non-zero* normal f32
   with biased exponent in `[50, 204]` (`|x| ∈ [2⁻⁷⁷, 2⁷⁸)`); the decay is a
   normal binary64 with unbiased exponent in `[−60, 60]`.
2. **Absolute floor**: each budget adds `SSM_FTZ_FLOOR = 2⁻¹¹²`
   (1.9259299443872359e-34f). For the dot products the floor is added to
   `err_dot`, so it scales with `|β|` (delta) and `|scale|` (output); the
   delta, correction and output budgets additionally add an unscaled floor for
   their own double-single operations.
3. **Normal margin**: `he ≥ 27` and `err ≥ 1e-36` (2⁻¹²⁰).
4. Unchanged: finiteness, exponent upper bound `he < 253`, the tie handling,
   the power-of-two branch, and all exact fallbacks.

**Justification of the floor constant.** Every flushed intermediate loses less
than `2⁻¹²⁶`. Counting the operations of one 128-element double-single dot
product plus its reduction: 128 products + 128 residues (two per `two_prod`),
plus at most ~20 float operations per `dd_add` over 32 lanes × 4 additions and
5 butterfly levels — a worst case of ≈ 2.3·10³ flushable values, i.e. a total
loss below `2.3·10³ · 2⁻¹²⁶ ≈ 2⁻¹¹⁵`. `2⁻¹¹²` keeps a factor-4 margin. Grouping
and rounding of the stale-budget sums do not change the argument: the floor is
added in float arithmetic to a budget that is at most a few ulps off.

**Fall-back domain of the corrected fast path.** Rows are rejected (and
computed exactly) whenever they contain an exact zero operand, a subnormal or
extreme operand, a non-normal/out-of-range decay, a zero accumulation, an
overflowing or non-finite accumulation, or when the certificate margin is not
exceeded. Empirically (campaign, §5) ordinary random data still takes the fast
path for every row.

## 5. Evidence

| Evidence | What it shows |
|---|---|
| `evidence/probe-ftz.{log,results.bin}` | device DAZ/FTZ, contraction, no reassociation, NaN canonicalisation |
| `evidence/counterexample-*` | recovered kernel certifies a 22-ulp-wrong output on every row |
| `evidence/counterexample-corrected-kernel.log` | corrected kernel: 0 differences on the same fixture |
| `evidence/delta-campaign.json` | 28-case bounded campaign (see `REPORT.md`) |
| `tools/delta_model.py` | bit-exact models of both sides, validated against hardware |

## 6. Separation of claims

**Formally justified** (derivation above, standard double-single error
analysis, plus the measured device behaviour):
* the incumbent contract (§3 of the contract document) and its double rounding;
* the correctness of the *structure* of the certificate, including the
  power-of-two/quarter-ulp branch and the cancellation argument;
* that a flushed residual below 2⁻¹²⁶ cannot change the rounding conclusion
  once `half_ulp ≥ 2⁻¹²⁴`;
* that the incumbent's and the double-single relative error terms are bounded
  by the constants used, in the absence of subnormal intermediates.

**Conditionally argued**:
* the absolute floor constant 2⁻¹¹² relies on a worst-case flush count
  (~2.3·10³ per dot product) and on the device deviating from IEEE *only*
  by DAZ/FTZ, contraction and NaN canonicalisation — the properties the probe
  measured;
* the double-single addition bound uses the sloppy-add error constant (3u²)
  from the error-free-transformation literature; it was not re-derived for the
  contracted variant of `dd_mul_f32`.

**Empirical**:
* the counterexamples (F1, F2) and their repair;
* the model's bit-exact agreement with hardware;
* fast-path acceptance/fallback statistics quoted in the reports are
  *model-derived* (the model reproduces the device's guard decisions on every
  fixture it was compared against).

**Unresolved**:
* NaN payload behaviour of the exact (software binary64) fallback versus the
  NEON reference — the device canonicalises payloads (probe case 9) and the
  exactness of the software path in the presence of NaN operands is only
  verified by the campaign's `inf_nan` case, not analysed;
* an independent formal proof that no other device deviation (for example
  future compiler or hardware changes) invalidates the floor assumption — the
  `probe_ftz` kernel is therefore proposed as a **durable start-up
  self-test**;
* acceptance-rate characterisation on real model activations (no production
  capture was run in this assignment).
