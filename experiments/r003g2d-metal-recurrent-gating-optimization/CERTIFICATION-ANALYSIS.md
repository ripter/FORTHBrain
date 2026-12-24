# R003.G.2D — Certification Analysis (Milestone 3)

Status labels: **[M]** mathematical argument about the written arithmetic;
**[C]** conditional on stated guards; **[E]** empirical coverage from
qualification fixtures (not a universal proof).

## 1. What is certified

For each selected fast-path element the kernel claims exact bit equality with
the Forth incumbent sequence (§1 of `GATING-NUMERICAL-CONTRACT.md`):

* g is certified by a binary32 rounding certificate: the TS value `g_ts` plus
  an absolute error bound `E_g` must lie strictly farther than `0.25` f32 ULP
  from the nearest binary32 rounding midpoint. Then RN32(CPU product) equals
  the leading component written.
* decay is not approximated: it is the bit-exact port of the host libm exp
  algorithm evaluated on the certified f32 g.

## 2. Error-bound derivation **[M]/[C]**

* **TS expansion error** (`[C]`): 64-entry table values/coefficients are
  generated in 140-digit Decimal and split to 3 binary32 components (plus a
  4th scalar for `ln2/64` and `ln(1+(j+0.5)/64)`). Measured TS
  exp/softplus errors vs 100-digit Decimal are ≤4.7e-21 relative (exp) and
  ≤3.5e-21 (softplus on x∈[-16,20]); the kernel uses a conservative
  `TS_REL=1e-18` slack (≥200×).
* **Operand sum rounding** (`[C]`): `x_cpu = RN64(alpha+dtb)` differs from
  exact real sum by ≤0.5 ULP64(x) ≤ 2^-53 |x| (Sterbenz makes cancellation
  exact); TS sum error negligible. Softplus derivative is sigmoid(x)≤1 for
  x≥0 and ≤z for x<0, so `|δsp| ≤ xerr` or `zmag*xerr` as coded.
* **Host libm error** (`[C]`/`[E]`): measured over 19,000/12,820 inputs
  (`evidence/numerical-bounds.json`, seed 20261224): 29/19,000 `exp` and
  2/12,820 `log` inputs differ from correctly rounded binary64 by 1 ULP;
  `max |exp_libm - exact| = 0.5057 ULP64` and `max |log_libm - exact| =
  0.5002 ULP64` (fractional ULP). Bounds used: `EPS_EXP = 2^-51` (2 ULP at
  unit scale), `EPS_LOG = 2^-50` (4 ULP), `EPS_ADD = 2^-52` for binary64 `+1`
  rounding. These margins (~4×/8× the measured fractional errors at unit
  scale) explicitly cover the non-correctly-rounded libm.
  The exponent/log bounds are applied in absolute-sp space:
  `sp_err = sp_xerr + sp_experr + EPS_ADD + (EPS_LOG+TS_REL)|sp|` with
  `sp_experr = EPS_EXP` for x≥0 and `zmag*EPS_EXP` for x<0 (`zmag` includes
  all TS components, not only leading h).
* **g multiply** (`[C]`): CPU binary64 multiply rounding ≤2^-53|g| included,
  plus TS multiply slack.
* **f32 certificate** (`[M]`): fixed-point accumulation of `g.h+m+l` at scale
  2^(47-eh) keeps exact bits of all components down to unit 2^-47 relative;
  `+16 + 2*dropped` units absorb truncation/float rounding of the margin.
  Using 0.25 ULP midpoint distance is conservative at powers of two
  (lower spacing is 0.5 ULP there).
* **Small-z grid certificate** (`[M]`/`[C]`): `z_rel = EPS_EXP + xerr +
  2^-68 + |x|*2^-71` bounds the relative difference between our TS `exp(x)`
  and the host libm `exp(x)` (including operand rounding and measured TS
  range-reduction error). `K = RN(z*2^52)` is accepted only when the 128-bit
  fixed-point value is farther from `0.5` grid units than
  `z_rel*zmag*2^76 + 16 + 2*dropped` units, so CPU's rounded `1+z` is exactly
  `1+K*2^-52`; then `log1p(K*2^-52)` is evaluated directly with TS series and
  only host-libm log error `EPS_LOG` remains. `K=0` shortcut has
  `z<2^-53` by the same certificate, so CPU `log(1.0)=+0`.
* **x<-38 shortcut** (`[M]`): `exp(-38)=3.14e-17 < 0.5 ULP64(1)=2^-53=
  1.11e-16`; with |operands|≤1e6 the f64 sum error ≤1e-10 changes exp by
  <1e-10 relative, still <3.2e-17; therefore `RN64(1+exp(x))=1` and sp=+0,
  g=signed zero with a's sign, decay=`exp(±0)=1`.
* **Sigmoid certificate** (`[C]`): measured DD error max 7.353e-15 relative
  over 5,000 `|x|∈[1e-12,36]` (`evidence/numerical-bounds.json`); margin 5e-13
  is ~68×; libm exp ≤2 ULP and
  add/div binary64 rounding ≤2^-52 included; outside range/special values use
  the bit-exact fallback. The `1e-11` reference margin is conservative.
* **Decay exactness** (`[M]`): decay uses `r4d_libm_exp_bits`, a bit-exact
  instruction-derived port of macOS arm64 libm exp; this is the actual
  incumbent behavior even where libm differs from correct rounding
  (counterexamples measured and tested in `decay-g-f32` fixture; 0/5,022
  diffs vs Gforth).

## 3. Stages and measured acceptance

This candidate has one certified fast stage (L1 TS/DD) and the exact fallback
(L3); no intermediate refinement stage (L2) was needed because the measured
fallback rate on real activations is zero and near-boundary rejection is
rare and handled exactly. Device-measured counters on qualification fixtures
(`evidence/kernel-qualification.json`):

| Fixture | Elements | Fast | Fallback | Guard | Cert | Rate |
|---|---:|---:|---:|---:|---:|---:|
| real 27B activations | 41,472 | 41,472 | **0** | 0 | 0 | 100 % |
| real 0.8B activations | 5,184 | 5,184 | **0** | 0 | 0 | 100 % |
| model shapes/batches B=1..32 | 5,696 | 5,696 | **0** | 0 | 0 | 100 % |
| wide/boundary/special fixture | 7,434 | 6,932 | 502 | 461 | 41 | 93.2 % |
| near-FP32-midpoint targeted | 36 | 2 | 34 | 0 | 34 | 5.6 % |
| sigmoid wide/special | 6,296 | 6,198 | 98 | — | — | 98.4 % |

Qualification real-activation fixtures have 0 fallback on both 27B and 0.8B.
Whole-model selector runs are also 0 except one request in 27B
(`q8_long_g4_p166`: 1 gate fallback of 382,464 request elements); real
whole-engine requests show tiny nonzero on-device fallbacks (4/6/24 gate and
11/19/44 sigmoid per 55/166/547-token primary request), with no host round
trips. Adversarial wide fixtures intentionally contain
subnormal/zero/Inf/NaN/extreme values outside the fast domain; even there
93–100 % of ordinary values pass.

## 4. Rounding-certificate self-consistency and negative controls

The certificate itself is evaluated in explicit integer/f32 operations with
`+16` fixed-point units of slack; it never infers error from an idealized
function only. The archived defective Sd/SdDD path is kept as a negative
control and fails as expected (142 g/12 decay diffs wide; 13 decay diffs real
0.8B). Seven synthetic negative-control kernels in
`metal/r003g2d-neg-controls.metal` confirm the harness detects: unsound
certificate (914 g + 914 decay word diffs), wrong exp rounding (1,024), lost
subnormal (296 g + 10 decay), wrong saturation (694 g + 150 decay),
signed-zero loss (3), wrong indexing (144 g + 144 decay = 288 words), and
out-of-bounds write (canary violation). Qualification also checks buffer
offsets, poisoned canaries and repeated execution.

## 5. What is not claimed

* No universal exactness on platforms where `libsystem_m.dylib` exp/log
  differ; the extractor `--check` and qualification must be rerun there.
* The exact `r2d_libm_log_bits` port covers finite positive normal x≥1 (the
  fallback calls it only on finite `1+exp(x)`); NaN/Inf exceptional cases use
  the previously qualified legacy path.
* TS approximation errors are bounded empirically and conservatively, not
  formally proven for all bit patterns; all near-midpoint uncertainty is
  rejected to the bit-exact fallback, and 119,644 gate words + 5,022 decay
  words were compared bit-for-bit against Gforth with zero differences.
