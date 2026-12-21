# R003.F.3A Milestone 2 — Numerical Feasibility

Evidence:
- [`evidence/cpu-arithmetic-probe.json`](evidence/cpu-arithmetic-probe.json) / [`evidence/cpu-arithmetic-probe.log`](evidence/cpu-arithmetic-probe.log) — independent ctypes/NumPy/`math.fma` characterization of the production CPU dylibs (`build/libforth_bf16.dylib`, `libforth_gemm.dylib`, R002 strict/GEMV/GEMM dylibs).
- [`evidence/cpu-portable-probe.log`](evidence/cpu-portable-probe.log) — actual Forth portable `gemv-bf16-f32` vs native `gemv-bf16-f32-forth-fused2`.
- [`evidence/metal-capability-probe.json`](evidence/metal-capability-probe.json) / [`evidence/metal-capability-probe.log`](evidence/metal-capability-probe.log) — runtime MSL compile and GPU behavior probes on the Apple M3 Max.
- [`evidence/qualification-summary.json`](evidence/qualification-summary.json) / [`evidence/qualification-raw.log`](evidence/qualification-raw.log) — bounded CPU-versus-Metal projection metrics.

## 1. Incumbent CPU Arithmetic (Exact Behavior)

Source inspection of `src/arm64/generate-bf16.fs`, `src/arm64/generate-gemm.fs`, `src/arm64/generate-r002-strict.fs`, `src/arm64/generate-r002-gemm.fs`, `src/bf16.fs`, and `src/batch-ops.fs`, confirmed by controlled execution:

### 1.1 BF16 decode and activation input

- **BF16 decode:** exact widening `f32_bits = (uint32)bf16_bits << 16` (`shll`/`shll2` on ARM64; exact in portable `bf16>f32`). Probe: all **65,536** BF16 patterns decoded by `bf16_row_to_f32_forth_neon` match `bits << 16` bit-for-bit (**0 diffs**), including all 254 BF16 subnormals and Inf/NaN bit patterns. Portable Gforth `bf16>f32` may quiet signaling NaNs when going through `sf@`; the native kernels and the Metal reference preserve raw shifted payloads.
- **Activation input:** IEEE binary32 `x` is widened exactly to binary64 (`fcvtl`/`fcvtl2`). Default contract `bf16-act-preserve` leaves `x` untouched; optional `bf16-act-reference` first rounds each `x` element by RNE to BF16 and widens back to F32 (`bf16-act-vector-round`). The latter matches GGML's `vec_dot_type = BF16` behavior and is an explicit deferred operation, not the default.

### 1.2 Product precision, accumulation precision, FMA, and final rounding

- **Product:** a BF16 weight has at most 8 significant bits (1 hidden + 7 explicit) and `F32` has at most 24 significant bits; the exact product has at most **32 significant bits**. It is therefore exactly representable in IEEE binary64 (53-bit significand). FMA `fmla.2d` and separate exact multiply + binary64 add coincide for each product; FMA's single rounding only matters for the product-plus-accumulator sum.
- **Accumulation:** IEEE binary64 (53-bit significand), never FP32 or FP16. Native kernels use `fmla.2d`/`fadd.2d` in `d` registers; portable scalar `gemv-bf16-f32` uses the Gforth binary64 FP stack (`f* f+` per element).
- **Final output rounding:** one binary64 → binary32 RNE conversion (`fcvt s0, d0`) per output row; output is stored as binary32. Overflow to `±Inf` and underflow to binary32 subnormals/signed zero follow IEEE RNE. Probe examples: smallest BF16 subnormal `0x0001 * 1.0` → `0x00010000`; `0x8001 * 1.0` → `0x80010000`; `0x8001 * min_f32_subnormal` → `-0.0` (`0x80000000`); `0x7f7f * max_f32` → `+Inf`; `0xff7f * max_f32` → `-Inf`. All 5 subnormal-weight cases × 5 widths (25 cases) and 5 F32-subnormal activation cases matched exact expectation.
- **Exhaustive K=1 verification:** for all 65,536 BF16 weights × `x ∈ {1.0, −2.5, f32(1/3)}`, `gemv_bf16_f32_forth_fused2` matches the exact Python product + final F32 RNE model on **all 196,608 outputs (0 diffs)**, including NaN quiet-payload behavior, Inf, signed zeros, and subnormals.

### 1.3 Exact accumulation order and the trailing-odd path

The production `TIER-FUSED2` tree is **not** a generic left-to-right binary64 sum. Verified exact model (`evidence/cpu-arithmetic-probe.json` §4 matches CPU on all cases):

1. **Paired rows (`M` even, or all rows except the last when `M` is odd):**
   - Four binary64 accumulators × two lanes = 8 independent binary64 FMA lanes.
   - Main loop processes **16 elements per iteration** in two 8-element halves:
     - acc0 = (elements `off+0`, `off+1`), acc1 = (`off+2`, `off+3`), acc2 = (`off+4`, `off+5`), acc3 = (`off+6`, `off+7`) for `off = k` and `off = k+8`; each lane performs an ascending binary64 `fmla.2d`.
   - If 8 elements remain: same four accumulators receive one more 8-element pair-wise FMA update.
   - Tree reduce: `r0 = (acc0 + acc1) + (acc2 + acc3)` lane-wise using **binary64 add**; then horizontal add `r0.lane0 + r0.lane1` (`faddp`).
   - Scalar tail (0–7 elements): ascending binary64 FMA of each single product into the scalar sum.
2. **Trailing odd row (last row when `M` is odd, including `M = 1`):** uses the single-row path. If `K >= 16`, the same 16-wide four-accumulator main loop runs and the same lane-wise tree reduces into `v0` **before** the 8-element tail. The 8-element tail is then folded sequentially into `v0`'s two lanes in order (`w0x0,w2x2,w4x4,w6x6` into lane 0 and `w1x1,w3x3,w5x5,w7x7` into lane 1), followed by horizontal add and the scalar tail. For `K < 16`, only `v0` lanes are used for an 8-element tail.
3. **GEMM parity:** `gemm_bf16_f32_forth_neon` mirrors the paired-row and trailing-odd-tree paths per row. Across the probe shapes (including odd `M`, `K ∈ {0,1,7,8,15,16,24,33,264,5120}`, `B` 1–4) GEMM output equals per-token `gemv-bf16-f32-forth-fused2` **byte-for-byte**, and R002 `r002_bf16_gemm_b4_pw` matches GEMM byte-for-byte. `r002-bf16-f2-pw-ldnp` matches fused2 byte-for-byte.
4. **Portable scalar vs FUSED2:** portable sequential binary64 and FUSED2 are distinct contract tiers (`TIER-SCALAR` vs `TIER-FUSED2`). Crafted dynamic-range fixture `K=8` (`products: +2^60, +1, −2^60, +1` arranged by lane):
   - `M=1` (single-row path): portable = `0x3f800000` (1.0), fused2 = `0x3f800000` (1.0), GEMM = `0x3f800000`.
   - `M=2` (paired path): portable = `0x3f800000` (1.0), fused2 = `0x00000000` (0.0), GEMM = `0x00000000`.
   - `M=3`: portable = `[1,1,1]`, fused2 = `[0,0,1]`, GEMM = `[0,0,1]`.
   - Random moderate rows at `M=8, K=5120` gave 0 value differences across three seeds because the binary64 order differences usually vanish on final F32 rounding; the crafted fixture proves they are not equivalent in general. Any exact GPU replacement must match the tree *and* the paired/trailing-odd path split.

### 1.4 Exceptional values and signed zeros

Measured on the production fused2 kernel:

| Case | Result bits |
|---|---|
| weight signaling NaN `0x7f81`, x=1 | `0x7fc10000` (payload preserved, quiet bit set) |
| weight quiet NaN `0x7fc2`, x=1 | `0x7fc20000` |
| x signaling NaN `0x7f810000`, w=1 | `0x7fc10000` |
| both weight NaN `0x7f81` and x NaN `0x7f820000` | `0x7fc10000` (weight NaN preferred) |
| `Inf * 0` | `0x7fc00000` (ARM default quiet NaN) |
| `Inf + (−Inf)` | `0x7fc00000` (ARM default quiet NaN) |
| accumulator already NaN vs new weight NaN (same lane, K=16) | existing accumulator NaN payload wins (`0x7fc10000` vs swapped `0x7fc20000`) |
| zero weight × finite x (all ±0 combinations) | `0x00000000` (+0.0) |
| finite tiny negative product underflow past F32 min subnormal | `0x80000000` (−0.0) |

NaN propagation priority observed: existing accumulator NaN → weight NaN → activation NaN; signaling payloads are quieted, preserved otherwise. The integer reference kernel implements this priority and matched CPU bit-for-bit on all qualification NaN/Inf fixtures.

## 2. What Metal on the M3 Max Can and Cannot Do Directly

Measured with [`tools/metal_capability_probe.py`](tools/metal_capability_probe.py) on the Apple M3 Max (`build/libforthbrain_metal_r003f3a.dylib`, runtime compilation with `fastMathEnabled = NO`, compile flags 0):

| CPU contract aspect | Direct Metal availability | Consequence |
|---|---|---|
| BF16 → F32 widening | **Yes**, exact via integer shift `as_type<float>(((uint)w) << 16)` | Bit-preserving decode including subnormals/NaN payloads. MSL `bfloat(float)` differs: it rounds to BF16 RNE but **flushes subnormal BF16/F32 values to zero** (`2^-133` → `0x0000`, `0x0001 * 1.0` → `0x0000`). |
| Exact BF16 × F32 product (32-bit significand) | **No** direct FP32 product; FP32 multiply/FMA rounds to 24-bit significand | Rounds the 32-bit product before accumulation. Hardware `bfloat` arithmetic rounds inputs to 8-bit significand and is even farther from the precision-preserving contract. |
| IEEE binary64 accumulation | **No**: MSL `double` compile fails with `'double' is not supported in Metal` | Cannot execute `fmla.2d`/`fadd.2d` directly on the GPU. |
| FP32 accumulation | Yes with explicit `fma()` / `+`, fast math off; bit-exact for normal FP32 multiply | Wrong precision (24 vs 53 bits). Apple M3 Max GPU **flushes subnormal operands and results to zero**: probe cases (subnormal input × 2, subnormal result, subnormal add, FMA with subnormal operand/result) all returned `0x00000000` instead of the IEEE result. |
| Accumulation order | Reproducible in thread code (e.g., four two-lane accumulators + tree + scalar tail) | `tree` reference mirrors the order structurally; still mismatches because operations are FP32/FTZ. |
| Binary64 intermediate rounding | Not directly; requires software emulation | Every step's RNE to 53 bits must be emulated to match the CPU tree in adversarial cancellation cases. |
| Final binary64 → binary32 RNE | No hardware double; can be computed with integer significand rounding + exponent/subnormal handling | Implemented in `sd_to_f32_bits`; validated including F32 subnormals, ±0, overflow and NaN payloads. |
| 64-bit integer arithmetic | **Yes**: MSL `ulong` multiply/add/shift/clz compile and produce exact 64-bit results (`ulong_exact_match=True`) | Enables an integer-only software binary64 FMA/add/convert path that performs **no GPU floating-point arithmetic** and therefore bypasses FTZ. |

**Do not infer numerical equivalence from BF16 hardware support.** The M3 Max `bfloat` path is RNE at BF16 width, flushes subnormals, quantizes activations if used for the multiply, and is not the CPU `W(BF16) × x(F32) → binary64` contract. The CPU contract also differs from ordinary FP32 FMA accumulation in reduction order, intermediate overflow, subnormals, and NaN payload propagation.

## 3. Empirical Discrepancy: Straightforward Metal FP32 vs CPU

Bounded qualification (`evidence/qualification-summary.json`; 41 cases per kernel, shapes covering `M=1..16`, `K=0..5120`, `B=1..7`, odd/partial dimensions, pattern classes 0–5, both direct-device and wrapper canaries):

| Kernel | Exact rows | Total differing elements | Differing bytes | Max abs error | Max scaled-relative error | Nonfinite GPU/CPU | Nonfinite bit diffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `seq` (sequential FP32 FMA) | 13 / 41 | 386 | 460 | 79.75 (cancellation fixture) | 1.0 (CPU 0 vs GPU nonzero / scaled) | 58 / 58 (0 class mismatches) | 32 |
| `tree` (CPU tree order in FP32) | 12 / 41 | 317 | 362 | 79.75 | 1.0 | 62 / 58 (30 class mismatches, 32 NaN/payload bit diffs) | 62 |
| `emu64` (integer exact binary64 tree) | **41 / 41** | **0** | **0** | **0.0** | **0.0** | **58 / 58 (0 mismatches)** | **0** |

Per-pattern observations:
- **Pattern 0 (normal finite ± values):** `seq` differs on 288/… elements across 19 cases (`max_abs 7.0`, `max_scaled_rel 5.97e-6`); `tree` differs on 211 elements (`max_abs 0.625`, `max_scaled_rel 6.04e-7`) — order matching reduces error ~10× but does not eliminate it. `emu64` exact.
- **Pattern 1 (zeros/subnormals):** `seq` and `tree` happened to match CPU on the executed pattern-1 rows because the subnormal contributions did not change the final F32 outputs in those combinations; the isolated Metal capability probe still confirms FTZ on subnormal operands/results, so this must not be generalized. `emu64` is exact (including signed-zero underflow cases in the fixture set).
- **Pattern 2 (K=8 reduction-order fixture):** `seq` fails on paired M=2/M=3 rows by 1.0 (`max_scaled_rel=1.0`); `tree` matches this fixture (order mirror) but is not generally exact (precision/FTZ); `emu64` exact.
- **Pattern 3 (009I.5B 3.875 cancellation + large dynamic range):** `seq` and `tree` both differ on 16/16 etc. elements with `max_abs 79.75` on the representative `K=5120` case; `emu64` exact.
- **Pattern 4 (extreme representable finite values):** `seq` output happened to be exact in the executed cases; `tree` **overflowed to nonfinite in FP32 intermediate tree sums** on 30 outputs where CPU binary64 stayed finite (30 nonfinite class mismatches); `emu64` exact.
- **Pattern 5 (NaN/Inf/payloads):** `seq` and `tree` produce 32 nonfinite bit differences (NaN sign/payload propagation differs from ARM64 binary64 FMA); `emu64` exact including NaN payload/quiet-bit behavior.

These results preserve the R003.F.2 precedent: even a kernel with small normal-data error (`tree` median max scaled rel ~1e-7) is **not** strict-parity qualified and cannot be activated as default or reuse-qualified without a new explicit contract tier and whole-model qualification. Exact equality is the fixed strict gate; approximate metrics are reported separately.

## 4. Strict-Parity Feasibility and Credible Strategies

### 4.1 Is strict parity achievable?

- **With direct Metal FP32/BF16 arithmetic: no.** No scalar binary64 exists on the M3 Max Metal target; FP32 loses precision and flushes subnormals; hardware `bfloat` rounds activations/products further; intermediate overflow and NaN payload rules differ. A straightforward FP32 kernel cannot reproduce strict byte parity (measured discrepancies above).
- **With software binary64 emulation on the GPU: yes, demonstrated.** `bf16_projection_binary64_emu_ref` implements exact binary64 FMA/add of the CPU FUSED2 tree using only 64-bit integer arithmetic (`Sd` 53-bit significand, exponent, sign, special class), exact BF16×F32 product decode (≤32-bit significand), stepwise RNE to binary64, exact paired/odd tree path, and final integer binary64→binary32 RNE conversion including subnormals, signed zero, Inf and NaN payload propagation. It performs **no GPU FP arithmetic**, so it is immune to FTZ. It matched the production CPU operation boundary bit-for-bit on **41/41** bounded qualification cases (123 total rows include 3 kernels; `emu64` row count 41, 0 differing elements/bytes, 0 nonfinite/NaN differences; plus exhaustive 65,536-pattern K=1 checks and subnormal/order fixtures). Strict parity therefore appears achievable on this hardware, but only through emulation or a future qualified arithmetic tier.
- **Performance caveat:** the emulation kernel is intentionally simple and slow (one thread/output, integer multi-word routines per element). It is a correctness reference/proof, not a performance candidate. No timing was used for any claim in this assignment.

### 4.2 Credible implementation strategies (ordered)

1. **Strict-parity software binary64 tree on Metal (reference path):** keep the integer emulation semantics, then optimize if strict parity is the product requirement. Options: narrower fixed-point significand arithmetic specialized for BF16 weight × F32 activation (32-bit product), two-word significand routines with explicit guard/sticky, replacing struct returns with register lanes, and warp-cooperative tiling. Preserve the exact IEEE binary64 FMA/add rounding tree and final F32 RNE; validate against the exhaustive/adversarial fixtures and whole-model complete-logit byte gates. Do not assume an optimization preserves parity without re-running the exact gates.
2. **CPU fallback for strict mode; GPU approximate tier explicitly opt-in:** keep the incumbent CPU FUSED2 path as default/strict-qualified. A fast Metal FP32 kernel (order-matched `tree` or tiled variant) is at best an experimental tier; it must be selected explicitly, never bound by default, excluded from state reuse (`backend-unqualified`), and documented with its measured error/FTZ/overflow behavior and separate acceptance gates. This mirrors R003.F.2's `sgmm_f32_exp` disposition.
3. **New qualified fast tier (research, requires owner/contract decision):** e.g., compensated/two-float accumulation approximating binary64, or integer product + software accumulation without full struct overhead. It must be evaluated against the fixed R003.B/C complete-logit gates (not only greedy token matches) and cannot be called strict parity unless byte-identical. The assignment does not authorize weakening existing gates.
4. **Hybrid:** use a fast FP32 kernel only for shapes/inputs where an exactness proof exists (none established yet), or use exact emulation only for small/edge outputs while a fast tier handles bulk with explicit contract selection; still requires registration of a distinct contract tier and state-signature/reuse changes.

**Recommendation for R003.F.3B:** Keep strict parity as the qualification baseline; use the integer `emu64` reference to validate any future optimized strict kernel; treat fast FP32/BF16 hardware kernels as explicitly unqualified research candidates until a new complete-logit contract tier is accepted. The existence proof shows strict parity is achievable in principle on M3 Max Metal; the open question is performance of a parity-preserving kernel, not arithmetic possibility.
