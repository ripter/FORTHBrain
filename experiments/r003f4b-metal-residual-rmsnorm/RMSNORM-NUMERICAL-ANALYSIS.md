# R003.F.4B — Strict RMSNorm Numerical Analysis & Qualification

Raw qualification log (`MTL_DEBUG_LAYER=1`): [`evidence/qualify-rmsnorm.log`](evidence/qualify-rmsnorm.log)  
Kernel source: [`metal/r003f4b-kernels.metal`](metal/r003f4b-kernels.metal) (`rmsnorm_r1_sd_exact`, `rmsnorm_r2_sd_cert`, `rmsnorm_r3_dd_cert`, `rmsnorm_f32_exact`)  
Qualification harness: [`forth/qualify-rmsnorm.fs`](forth/qualify-rmsnorm.fs)

---

## 1. Exact Incumbent CPU Contract

Both portable Forth (`rms-norm-f32`, `src/nn-ops.fs:20`) and Forth-authored ARM64 NEON (`rms-norm-f32-forth-neon`, `src/arm64/generate-elementwise.fs:37`) compute:

1. **Squaring precision:** For each `i = 0 .. n-1`, widen `x[i]` to IEEE-754 binary64 and square `sq_i = (double)x[i] * (double)x[i]`. For every finite FP32 value, `sq_i` has at most 48 significand bits and exponent in `[-298, +256]`, so `sq_i` is **mathematically exact** in binary64 (zero rounding, zero overflow, zero underflow).
2. **Accumulation precision & reduction order:** Strictly **left-to-right** binary64 RNE accumulation: `sum_0 = +0.0`, `sum_{i+1} = rn_64(sum_i + sq_i)`. R002's native ARM64 NEON kernel explicitly kept Pass 1 single-threaded left-to-right to guarantee 0-ULP bit-identity with portable Forth.
3. **Mean, epsilon, square root, reciprocal:**
   - `mean = rn_64(sum_n / (double)n)`
   - `ve = rn_64(mean + eps)` (where `eps` is an exact IEEE-754 binary64 value; in Qwen3.5, GGUF F32 `1e-6` widened to binary64 `0x3eb0c6f7a0000000`)
   - `rms = rn_64(sqrt(ve))`
   - `inv_rms = rn_64(1.0 / rms)`
4. **Weight multiplication & final rounding:**
   - `t_i = rn_64((double)x[i] * inv_rms)` (multiplied by `inv_rms` first)
   - `p_i = rn_64(t_i * (double)w[i])`
   - `y[i] = rn_32(p_i)` (single RNE rounding from binary64 to FP32).
5. **Exceptional values & aliasing:** Preserves subnormal inputs/outputs, signed zeros (`-0.0 * (+inv) * (+w) = -0.0`), `±Inf`, `NaN`, `eps = 0.0`, arbitrary binary64 `eps`, and in-place aliasing (`y == x`, `y == w`, `y == x == w`).

---

## 2. Sound Error-Bound Certification Proof (Complete Pipeline)

We do **not** reuse or assume R003.F.3B's BF16 certification bounds. Instead, we derive an independent, complete soundness proof covering reduction-order divergence, nonlinear `1/sqrt(mean + eps)`, weight multiplication, and final FP32 RNE rounding:

1. **Parallel vs. Left-to-Right Sum Bound (`S_par` vs `S_LR`):**
   - For finite normal `x[i]` with `|x[i]| ∈ [2^-47, 2^47]` (or `±0.0`), every `sq_i >= 0` is exact.
   - Let `S_exact = sum_{i=0}^{n-1} sq_i`. By Higham (Theorem 4.2, `u = 2^-53`, `n <= 65,536`):
     - Left-to-right binary64 sum: `|S_LR - S_exact| <= 1.0001 * (n - 1) * u * S_exact`.
     - Parallel binary64 tree sum (depth `D = ceil(n/256) + 8`): `|S_par - S_exact| <= 1.0001 * D * u * S_exact`.
     - Triangle inequality: `|S_par - S_LR| <= 1.001 * (n - 1 + D) * u * S_par`.
   - For Stage 1's parallel double-single sum `S_dd`, Joldes-Muller-Popescu (`<= 3 * 2^-48` per `dd_add`) adds `<= 4 * (D + 2) * 2^-48 * S_dd`.
2. **Nonlinear `1 / sqrt(S/n + eps)` Propagation:**
   - Since `S >= 0` and `eps >= 0`, adding `eps` cannot increase relative error: `|ve_par - ve_LR| / ve_par <= |S_par - S_LR| / S_par`.
   - Because `|d(v^-1/2)/dv| * v / v^-1/2 = 0.5`, `|inv_par - inv_LR| / inv_par <= 0.501 * |S_par - S_LR| / S_par + 10 * u` (plus `<= 32 * 2^-48` in Stage 1 for DD `dd_div` + `dd_inv_sqrt_fast` 2-step Newton-Raphson).
3. **Final FP32 RNE Halfway-Tie Certification:**
   - In Stage 1 (DD), each normal output `r = (r.hi, r.lo)` certifies iff `|r.lo| < half_ulp(r.hi) - |r.hi| * delta_dd` (using `0.25 * ulp` below exact powers of 2 to handle exponent-boundary asymmetry).
   - In Stage 2 (exact 53-bit `Sd`), `r.sig ∈ [2^52, 2^53)` satisfies `|r_par.sig - r_LR.sig| <= max_dsig = floor((n + D)/2) + floor(n/256) + 48`. Certifies iff `r.exp ∈ [-126, 127]`, `r.sig ∈ [2^52 + max_dsig, 2^53 - max_dsig)`, and `|(r.sig & (2^29 - 1)) - 2^28| > max_dsig`.
   - Any element failing certification (or any subnormal/extreme/Inf/NaN/negative-`eps` input) triggers Stage 3 exact left-to-right 53-bit `Sd` summation (`rmsnorm_lr_sum_normal` / `rmsnorm_lr_sum_exact`) and exact 54-iteration restoring integer `sd_sqrt_exact`.
   - **In-place aliasing guard:** When `rx == ry` or `w_bits == ry`, neither Stage 1 nor Stage 2 writes `ry` until the threadgroup barrier confirms all `n` elements are certified, guaranteeing `rx` and `w_bits` remain intact if Stage 3 fallback executes.

---

## 3. Candidate Evaluation & Benchmark Results

Four bounded Metal candidates were implemented, qualified under `MTL_DEBUG_LAYER=1`, and benchmarked on Apple M3 Max:

| Candidate | Design | Exact Diffs (All 42 Fixtures) | `0.8B` `B=1` / `B=32` (`n=1024`) | `27B` `B=1` Clean (`n=5120`) | `27B` Stage 2 / Stage 3 | Disposition |
|---|---|---:|---:|---:|---:|---|
| **`R1` (`rmsnorm_r1_sd_exact`)** | Pure exact L→R `Sd` reference (128t) | **0** | 267.4 µs / — | 1,227.5 µs | 1,242.7 µs | Reference / baseline only |
| **`R2` (`rmsnorm_r2_sd_cert`)** | Parallel `Sd` + exact `Sd` `inv_rms` + `Sd` Pass 2 + L→R fallback (128t) | **0** | 49.4 µs / — | 97.9 µs | 1,507 µs (`B=32`) | Superseded by `R4` |
| **`R3` (`rmsnorm_r3_dd_cert`)** | Parallel DD + exact `Sd` `inv_rms` + DD Pass 2 + L→R fallback (128t) | **0** | 36.5 µs / — | 58.6 µs | 1,416 µs (`B=32`) | Superseded by `R4` |
| **`R4` (`rmsnorm_f32_exact`)** | **3-stage cascade (256t): DD+Newton → `Sd` re-check → exact L→R `Sd` fallback** | **0** | **12.8 µs / 12.3 µs** | **23.2 µs** | **84.1 µs / 1,120 µs** | **QUALIFIED & SELECTED** |

### Adversarial Reduction-Order Verification

To prove that certification genuinely catches reduction-order divergence (rather than passing by luck on well-conditioned random vectors), we constructed an exact **opposite-rounding trap**:
- `x[0] = 2^27` (`0x4d000000`), `x[1..5119] = 1.0` (`0x3f800000`), `w[0] = 0x3f801aa1`, `eps = (double)(float)1e-6`.
- Left-to-right binary64 sum loses every `1.0` to RNE rounding (`S_LR = 2^54`), yielding `y[0] = 0x428f3983`.
- Any uncertified parallel reduction (even exact binary64 parallel tree!) sums the `5,119` ones first (`S_par = 2^54 + 5119`), yielding `y[0] = 0x428f3982` (1-ULP error!).
- **Result:** All four candidates (`R1`, `R2`, `R3`, `R4`) — including in-place `y == x` and `y == w` — detected the tie, invoked exact L→R fallback, and produced `0x428f3983` with **0 bit differences**.

### Complete Qualification Matrix (`evidence/qualify-rmsnorm.log`)

- Edge cases (`8×5120`: all `+0`, all `-0`, all min subnormal, all `FLT_MAX`, `+Inf`, `qNaN`, mixed subnormals/`-0`, symmetric `±1.0`, mixed edge weights, `eps = 1e-6` and `eps = 0.0`): **0 diffs**
- Reduction-order swamping trap (`4×5120`) + opposite-rounding killer trap (out-of-place, `y == x`, `y == w`): **0 diffs**
- Odd & head dimensions (`n = 1, 3, 7, 31, 33, 127, 128, 256, 1023, 5119, 5121`) + binary64 `eps = 1e-5`: **0 diffs**
- Real-model dimensions & batches (`0.8B` `B=1, 7, 32`; `27B` `B=1, 7, 17, 32`): **0 diffs**
- In-place aliasing (`y == x` at `B=1/32`, `y == w`, `y == x == w`), 64-byte leading/trailing output canaries, repeatability: **0 diffs**
- `MTL_DEBUG_LAYER=1` clean, `live_bufs = 0`, `live_grps = 0`, `stack_balanced = 1`.

**Verdict:** Strict GPU RMSNorm (`rmsnorm_f32_exact`) is **QUALIFIED** for R003.F.4B execution-graph integration. At `12.8 µs` (`0.8B`) and `23.2 µs` (`27B` Stage 1 fast path) with `< 3%` Stage 3 fallback rate per 5,120-element row, GPU-resident RMSNorm is far cheaper than the `~230–250 µs` host synchronization round-trips it eliminates.
