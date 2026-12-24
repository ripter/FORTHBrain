# R003.G.2C — BF16 Numerical Contract (incumbent native CPU `TIER-FUSED2`)

Scope: the arithmetic the 27B BF16 projections must reproduce bit-for-bit, as
implemented by the production Forth-authored ARM64 kernels
`r002_bf16_f2_pw_ldnp` (B=1, `src/arm64/generate-r002-strict.fs`) and
`gemm_bf16_f32_forth_neon` (B>1, `src/arm64/generate-gemm.fs`), with the
paired-row variant `gemv_bf16_f32_forth_fused2` in
`src/arm64/generate-bf16.fs` as a cross-check. All statements below were read
from those generators and were re-verified by an independent Python model
(`tools/bf16_harness.py::py_ref*`) against the compiled dylibs:
`evidence/contract-reference-check.json`, **272/272 cases, 0 bit
differences** (M in {1,2,3,7,8,9,16,31}, K in {8,12,15,16,17,23,24,31,32,33,
40,63,64,80,127,128,257}, B in {1,4}, plus a signed-zero probe).

## 1. Operand decoding and products

1. Weight: BF16 bit pattern `u16` is decoded exactly to binary32 as
   `f32_bits = u16 << 16` (sign, 8-bit exponent, 7-bit fraction; BF16
   subnormals become binary32 subnormals, zero stays signed zero, NaN payloads
   are preserved and quieted by the conversion).
2. Activation: binary32 value, used unmodified (`bf16-act-preserve`; the
   reference-compatible rounding contract B is not active for Metal
   execution — `mt-bf16-bindings-ok?` refuses it).
3. Both operands are widened to binary64 (exact). The product of an 8-bit and
   a 24-bit significand needs at most 32 significant bits, so `w·x` is **exact
   in binary64** whenever the binary64 exponent range is respected (always for
   finite inputs: |w·x| ≤ 2^256, ≥ 2^-282).
4. Each term is applied with a binary64 **fused** multiply-add
   (`fmla.2d`): one rounding of `acc + w·x` to nearest-even at 53 bits.

## 2. Accumulation tree (identical per output element and per batch token)

Per row (or per (token,row) element) there are eight scalar binary64 lanes:

| lane l | terms |
|---:|---|
| 0 | k ≡ 0 (mod 8), ascending |
| 1 | k ≡ 1 (mod 8), ascending |
| … | … |
| 7 | k ≡ 7 (mod 8), ascending |

The CPU kernel expresses these as four two-lane NEON accumulators
(`v0..v3`, even lane = even k, odd lane = odd k); the eight-lane numbering
covers all k in [0, K) exactly once when K is a multiple of 8.

Order of operations, written for a row that is **not** the trailing odd row:

1. `K_main = K & ~15`. While the remaining count is ≥ 16, process 16 elements
   per iteration in two 8-element halves; each half adds `w[k+j]·x[k+j]`
   (j = 0..7) to lane j with one FMA per element.
2. If `K - K_main ≥ 8` (8-element tail), the eight terms are added to lanes 0..7
   with one FMA each, **before** the tree.
3. Tree, all binary64 additions in this order:
   `s00 = (l0 + l2) + (l4 + l6)`, `s01 = (l1 + l3) + (l5 + l7)`,
   `sum = s00 + s01`.
4. Scalar tail: for the remaining `k` in `[K_main + 8·has_tail8, K)`,
   `sum = fma(w[k], x[k], sum)` in ascending k.
5. `y = round_to_nearest_even_binary32(sum)` (`fcvtn`).

**Trailing odd row** (`M` odd and `row = M-1`, including `M = 1`): the single-row
path reduces the tree first (if `K ≥ 16`), then folds the 8-element tail
alternately into `(s00, s01)` (even offset into `s00`, odd offset into
`s01`), adds `s00 + s01`, then applies the scalar tail and the rounding.
For `K < 16` the tree is skipped and the tail starts from `(+0.0, +0.0)`.

`K = 0` writes `+0.0`. `B > 1` (`gemm_bf16_f32_forth_neon`) applies the same
per-token structure for every token (NR=4/2/1 tiles only change register
blocking; the trailing-odd-row rule is per row, as in the GEMV).

## 3. Rounding boundaries and exceptional values

- Each FMA and each tree addition rounds to 53 bits (nearest-even). Those
  intermediate roundings are part of the contract: the reference result is the
  **binary64 tree value**, not the exact real sum (see
  `CERTIFICATION-ANALYSIS.md` §2 and the `treeorder_*` / `laneorder_*`
  fixtures).
- Final rounding is binary64 → binary32 nearest-even, including binary32
  subnormal results, overflow to ±Inf and underflow to ±0.
- Zero results are `+0.0`: accumulators start at `+0.0` and `(+0.0) + (−0.0)` is
  `+0.0`; a product that is exactly `−0.0` folded into `+0.0` stays `+0.0`.
- Subnormal BF16 weights and subnormal binary32 activations are exact operands
  (no flushing); their products are exact in binary64.
- Infinities: `Inf·finite` → `±Inf`; `Inf·0` → default quiet NaN
  `0x7fc00000` **even when the accumulator already holds a quiet NaN**
  (observed ARM64 `FPMulAdd` behaviour, fixed in R003.F.3B); `Inf + (−Inf)` in
  the tree → `0x7fc00000`.
- NaN payloads follow the ARM64 behaviour observed in R003.F.3B (accumulator
  NaN priority, weight-NaN over activation-NaN, quieting of signalling NaNs).

## 4. What a Metal implementation must therefore do

1. Sum exact products with an error-controlled scheme whose deviation from the
   **real** sum is bounded, and whose bound also dominates the deviation of the
   CPU binary64 tree from the real sum (`2^-53 · Σ|a_i + p_i|` over the
   incumbent-order partial sums).
2. Round to binary32 only when the certified interval lies strictly inside one
   binary32 rounding cell of the CPU tree value.
3. Otherwise fall back, for that row alone, to exact integer binary64
   emulation in the order above (no GPU floating-point arithmetic).

The R003.G.2C candidate implements exactly this as a three-level cascade
(`L1` double-single, `L2` triple-single, `L3` exact integer), and reproduces
the contract bit-for-bit on every qualified fixture including NaN payloads
(`evidence/kernel-qualification.json`).

## 5. Cross-check summary of the independent model

`evidence/contract-reference-check.json`: 272 finite cases, 0 bit differences
between the Python model and the production dylibs; a signed-zero row (all
`−0.0` products) returns `+0.0` in both. The model's association is written
directly from this document, not from Metal code.
