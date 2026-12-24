# R003.G.2D — Gating Numerical Contract (Milestone 2)

Date: 2026-12-24. Scope: strict Metal recurrent gating/decay/sigmoid on the
tested Apple M3 Max / macOS arm64 host. The contract is the executed portable
Forth binary64 arithmetic, not an idealized real-number formula. No claim of
universal exactness on untested hardware or OS/libm builds is made.

## 1. Incumbent executed arithmetic

### 1.1 `op-ssm-gate` + decay (`ssm-gate-f32` + `fexp`)

For each `(alpha, dtb, a)` as binary32 bit patterns:

1. Widen `alpha`, `dtb` exactly to binary64 (Forth `sf@`).
2. `x = RN64((double)alpha + (double)dtb)` (`f+`, ARM64 `fadd`; NaN priority in
   the incumbent is the second-operand `dtb` for two NaNs).
3. `sp = (x > 20.0) ? x : fl64(log_libm(fl64(exp_libm(x) + 1.0)))`. The
   comparison is a binary64 `f>`; when false (including NaN), the executed
   path is `fexp`, binary64 `f+ 1e`, `fln`.
4. `g = RN32(sp * (double)a)` (`f*` binary64, then `sf!` binary32 RNE).
5. `decay = exp_libm((double)(float)g)` stored as an IEEE-754 binary64 bit
   pattern (`g sf@ fexp df!`). Note the decay argument is the **rounded f32 g**
   widened exactly, not `sp*a`.

### 1.2 `ssm-sigmoid-f32`

`out = RN32(1.0 / RN64(exp_libm(-(double)x) + 1.0))`. `fnegate` flips the
binary64 sign (including NaN sign); `fexp`, `f+`, `fswap f/`, `sf!` follow the
Forth order. For NaN inputs the incumbent Metal contract preserves the
payload/quiet bit and flips the sign (`(bits ^ 0x80000000) | 0x00400000`),
matching the previously qualified R003.F.4C.3 exceptional fixtures.

### 1.3 `ssm-decay-from-g`

`decay = exp_libm((double)g_f32)` with the f32 g widened exactly.

### 1.4 Intermediate/final rounding and special cases

* Every binary64 operation is RNE; the final g/sigmoid store is one
  binary64→binary32 RNE (`sf!`), but `g` in gate/decay is first rounded to f32
  and then widened before `fexp`.
* FMA/contraction is not used in the CPU sequence; the bounded products in the
  gate contract are single binary64 multiplies with one intermediate rounding.
* Signed zeros: `+0 * negative a` is `-0`; `exp(-0)=exp(+0)=1.0`; NaN
  propagation in `f+`/`f*` follows ARM/Gforth operand priority as encoded in
  the archived qualified kernels.
* Subnormals: ARM64 host has FPCR.FZ=0 (preserved), both f32 input subnormals
  and f64 subnormal `exp` results are preserved. The Apple GPU flushes f32
  subnormals (DAZ/FTZ), so any subnormal operand or subnormal result must use
  the exact Sd/legacy path rather than hardware fast arithmetic.
* Overflow/underflow: `exp` saturates to binary64 `+Inf` above
  ~709.782712893384 and to subnormal/zero below ~-745.1332191019412, matching
  `fexp` bit-for-bit through the extracted libm port.

## 2. Host-libm non-correct rounding (must be accounted for)

The tested macOS arm64 `libm` `exp` and `log` are **not correctly rounded**
at every input:

* 29/19,000 random f32 `exp` inputs differed by 1 binary64 ULP from exact
  decimal rounding (0.153 %; max measured fractional error **0.5057 binary64
  ULP**, `evidence/numerical-bounds.json`, seed 20261224); e.g.
  `exp(38.73897933959961)` returns `0x436d9ee597d12ee5` while correctly rounded
  is `...e4`.
* 2/12,820 random `log` inputs differed by 1 ULP (0.0156 %; max measured
  fractional error **0.5002 ULP**); e.g. `log(9.21799373626709)` returns
  `0x4001c4ee2dbe39c2` in libm, one ULP off correctly rounded `...c1`.
* Gforth `fexp`/`fln` matched Python's libm bits on these counterexamples.

Consequences:

1. A decay fast path certified only against mathematical correct rounding is
   **not** a valid incumbent certificate. We implemented a bit-exact port of
   the arm64 `libsystem_m.dylib` `exp` main path (`r4d_libm_exp_bits`,
  extracted/verified by R003.F.4D) and used it for every decay in both the
   optimized and corrected exact kernels.
2. For g (f32 output), fast-path certificates include explicit binary64 error
   margins covering host libm exp (2 ULP) and log (4 ULP); rejected
   near-midpoint cases use a bit-exact port of the arm64 `libm` `log` main path
   (`r2d_libm_log_bits`, constants extracted by
   `tools/extract_log_constants.py`) plus the exact exp port.
3. The archived `sd_exp_exact_hi` helper has an incorrect Veltkamp split
   constant (`2^27+0.5` instead of `2^27+1`, inherited from R003.F.4C) and was
   already rejected as production authority by R003.F.4D (negative control
   `exp(-228.1379336486798)`; 7/5,000 mismatches). The archived `sd_ln_exact`
   also loses absolute accuracy (~1e-22) when its argument is very close to 1,
   which flips f32 g for tiny softplus `x < ~-25`.

## 3. Defects found in the existing strict production gating kernel

Two real violation classes were found and preserved
(`evidence/fixtures/`, `evidence/kernel-qualification.json`):

1. **Softplus cancellation defect (archived `ssm_gate_decay_f32_exact`).**
   Example `alpha=0x41da5919`, `dtb=0xc0b3d6d8` (x≈-32.922881), `a=...`:
   Gforth `ssm-gate-f32` produces `g=0xa3c4388b`, decay
   `0x3ff0000000000000`; archived GPU produced `g=0xa3c4388c`. Second example
   x≈-35.610695 produced `g=0xa736dc89` vs archived `0xa736dc8b` and wrong
   decay `0x3fefffffffffff6f` vs `0x3fefffffffffffe9`. Root cause: SdDD
   multiplication/split defect and near-1 `sd_ln_exact` cancellation.
   The corrected finite path evaluates `1+exp(x)` rounded to binary64 on the
   2^-52 grid and then `log1p` without cancellation; the optimized small-z
   fast branch does the same with a certified grid-rounding check.
2. **Decay exponential mismatch (archived `ssm_gate_decay_f32_exact` and
   `ssm_decay_from_g_exact`).** On real 0.8B activations, 13/5,184 archived
   decay words differed from Gforth; on the wide fixture 142 g words and 12
   decay words differed. Real 27B activations include e.g.
   `g=-4.772955417633057` where Gforth/libm gives `0x3f81510a6a7d95ad` and the
   archived kernel produced `...ae`; `g=-0.00017767118697520345` differ by one
   ULP. Root cause: `sd_exp_exact_hi` is not the libm contract. Both corrected
   production kernels now use `r4d_libm_exp_bits`.

Both the archived kernels (`*_archived` symbols in the merged shader) and the
new corrected exact kernels remain available for negative-control comparison;
the archived source file is untouched.

## 4. Supported domain and fallback rules

* Finite normal `alpha, dtb, a` with bounded operands and normal f32 output:
  certified fast path. Anything else (zero/subnormal inputs, NaN/Inf, operands
  outside the guard, `x` near the `20` branch boundary, g outside f32 exponent
  range, near-f32-midpoint certificates, near-grid-midpoint grid rounding)
  falls back to the bit-exact corrected path or legacy exceptional path.
* `x < -38` shortcut is exact: `exp(x) < 3.2e-17 < 2^-53`, so
  `RN64(1+exp(x)) == 1.0`, `log == +0.0`, g is signed zero with the sign of
  `a`, and decay is `1.0`.
* NaN payload/quieting behavior for `sigmoid` follows the previously qualified
  R003.F.4C.3 incumbent; finite sigmoid uses the exact libm port fallback.
* Platform scope: Apple M3 Max, macOS arm64, Gforth 1.0.2 with the extracted
  `libsystem_m.dylib` exp/log algorithms. Any other platform must re-extract
  (`--check`) and re-run qualification; no universal exactness is claimed.
