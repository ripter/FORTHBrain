# R003.G.2B — Strict Q8_0 Numerical Contract

This document specifies the existing production contract preserved by
R003.G.2B. It does not introduce a new tier or relax any arithmetic. The
production contract tier is `TIER-METAL-FUSED2-EXP` (7), matching the CPU
strict `fused2` tree for all qualifying operands; CPU execution defaults are
unchanged.

## 1. GGUF Q8_0 weight and activation representation

A Q8_0 block is 34 bytes:

- bytes 0..1: IEEE binary16 scale `d` (little-endian; can be ±0, subnormal,
  normal, ±Inf, NaN); loaded as 2-byte-aligned `half` and converted to binary32
  with `float(half)` (exact conversion).
- bytes 2..33: 32 signed two's-complement `int8` quantized values.

A matrix of `M` rows and `K` columns (`K > 0`, `K % 32 == 0`) is packed as
`[M, K/32]` blocks, row-major, with `row_bytes = (K/32)*34`. Activations are
packed identically as `[B, K/32]` blocks. Because 34 is not divisible by 4,
odd blocks begin at offsets `2 mod 4`; all loads are 2-byte-aligned `half` or
`short` (two `int8` bytes unpacked via `char2`). No 4-byte/vector cast is used.

## 2. Activation quantization and scale representation

The Metal projection kernel consumes already-quantized Q8_0 activation blocks
produced by the existing strict quantizer (`quantize_f32_q8_0_exact` in
graph paths; `quantize-f32>q8_0-scalar`/native on CPU). For each block and
output element the kernel computes:

```
scale_binary32 = float(w_d) * float(x_d)      // binary32 RN multiply
```

The multiply is rounded once to binary32 before use in the FMA, exactly as in
the incumbent Metal kernels and CPU `fused2` (`fmul` then `fmla`).

## 3. Integer multiplication, summation, and overflow bound

The 32 quantized products of a block are partitioned into four fixed SDOT
sub-lanes `sub = 0..3`:

- `sub` covers activation/weight bytes `[4*sub .. 4*sub+3]` and
  `[16+4*sub .. 16+4*sub+3]` (8 products total per sub-lane).
- Each product `int8 * int8` lies in `[-16256, 16384]` (note `(-128)*(-128) =
  16384`, which fits in signed int16, but the sum of two overflows int16).
- Products are widened to signed 32-bit `int` **before** addition. Each
  sub-dot therefore lies in `[-130048, 131072]` and fits int32. The full
  32-element block integer dot (`sum over 4 sub-lanes`) lies in
  `[-520192, 524288]`, also inside int32. Narrower int16 accumulation is
  invalid; a deliberate int16 negative control is detected by qualification.

## 4. Exact `fused2` floating-point accumulation tree

For one output element `(row, batch)` with `blocks = K/32`:

1. Four binary32 lane accumulators `even[0..3] = 0`, `odd[0..3] = 0`.
2. For each block pair `b = 0,2,4,...` while `b+1 < blocks`:
   - compute integer sub-dots `d_sub(b)` (int32) and scale `s(b)` =
     binary32(`w_d(b) * x_d(b)`);
   - for each `sub`: `even[sub] = fma(float(d_sub(b)), s(b), even[sub])`
     using a single-rounded IEEE binary32 fused multiply-add;
   - for block `b+1`, same into `odd[sub]` in ascending pair order.
3. Combine `acc[sub] = binary32_add(even[sub], odd[sub])` (one rounded add).
4. If `blocks` is odd, execute one tail block at index `blocks-1` on the
   combined accumulator:
   `acc[sub] = fma(float(d_sub), s, acc[sub])` (not on `even`).
5. Final scalar reduction must be
   `binary32_add(binary32_add(acc[0], acc[1]),
                 binary32_add(acc[2], acc[3]))`.

Decimal vs binary64 reference values are not part of this contract; order
matters. Reordering block accumulation, using `simd_sum`/reassociated trees,
using separate independent partial sums combined differently, or omitting the
FMA rounding all violate the contract even when greedy tokens agree.

All production and candidate kernels compile with `fastMathEnabled = NO`
(`compile_flags = 0`). Integer arithmetic never overflows; scale multiplies
and FMA/additions follow IEEE binary32 RN semantics supplied by Metal.

## 5. Tail and odd-row behavior

- `K` must be a multiple of 32 and > 0; `K/32` may have any remainder modulo
  16/8/2. `s32_r1_u16` handles 16-block main loop, then 8-block, then 2-block,
  then odd tail; `t8_r4_b8` handles 4-row tiles with guarded rows `v0..v3` and
  odd tail block on parity 0. Rows beyond `M` are clamped/predicated off;
  padded SIMD lanes execute uniform shuffles but never store OOB.
- `M` may be odd or non-multiple of tile rows; output placement is
  `Y[batch*M + row]`, contiguous token-major binary32. `B` is supported
  1..32 (production contract cap `MT-MAX-QUALIFIED-BATCH = 32`).
- `q8opt` selector policy selects `s32_r1_u16` for `B=1`, `t8_r2_b8` for
  `B=2..3`, `t8_r4_b8` for `B=32, M>=1024, K>=4096`, and `t8_r4_b4` otherwise.
  Every selected kernel has the identical contract across the full supported
  domain; missing optimized pipelines fall back to the incumbent dispatch and
  increment the fallback counter.

## 6. Exceptional values

- Zero and signed-zero scales: `0 * int8 = ±0`; FMA/adds preserve the
  incumbent bit patterns (including sign of zero) in the qualified domain.
- Subnormal/normal finite binary16 scales: converted exactly to binary32;
  scale product and FMA use binary32 RN; large extrema can overflow the
  accumulator to ±Inf, matching the incumbent (`0` bit differences in
  qualification including max finite 0x7BFF/0xFBFF patterns).
- NaN/Inf scales: candidates match the incumbent Metal kernel **bit-for-bit**
  (429 nonfinite output words observed across NaN/Inf fixtures). Native CPU
  `fused2` differs from Metal in NaN payload/sign encoding on 2 NaN/Inf
  fixtures (1,184 word diffs across 4 compared kernels); this is an existing
  CPU/Metal NaN-encoding difference, not a candidate divergence. The strict
  contract requires matching the incumbent Metal behavior and native CPU on
  finite patterns.

## 7. GEMV vs GEMM differences

All paths implement the same per-output contract; differences are mapping and
loop structure only:

- **GEMV (`B=1`, `s32_r1`/`s32_r1_u16`):** 32 lanes per row split one block
  across 4 sub-lanes; eight lanes hold the 4 even + 4 odd sub accumulators;
  `simd_shuffle_down(8/16/24)` routes block data into those lanes; epilogue
  `xor 4` combines even+odd, `xor 1`/`xor 2` computes the pairwise tree.
  `s32_r1_u16` computes two 8-block groups per loop iteration per lane and
  applies the eight sequential FMAs in exact ascending block order.
- **Batched GEMM (`t8_r2_b8`, `t8_r4_b4`, `t8_r4_b8`):** 8 lanes per row tile;
  sub8 0..3 accumulate even blocks and 4..7 odd blocks, eliminating inner-loop
  shuffles; each thread holds a register tile of 2×8, 4×4, or 4×8 outputs and
  performs the same per-output ascending FMA order, then uniform `xor 4`,
  odd-tail FMA on parity 0, and `xor 1`/`xor 2` epilogue.

## 8. Unsupported / out-of-contract domains

- `K` not a multiple of 32 or `K == 0` is rejected by the existing batch/Q8
  contract; kernels assume `blocks = K/32`.
- `B > 32` is outside the qualified Metal production batch contract
  (`GATE-FAIL-MAX-B`); `B=0`/`M=0` are no-ops/guarded.
- Kernels implement dense packed row-major Q8_0 layout only; there is no
  arbitrary per-row stride parameter. Nonzero buffer offsets are supported and
  tested (production scratches use aligned slot offsets); weights are
  zero-copy 64-byte-aligned file ranges.
- No approximate arithmetic, no reduced precision, and no hardware MMA
  (`simdgroup_matrix`) path is introduced or enabled.
