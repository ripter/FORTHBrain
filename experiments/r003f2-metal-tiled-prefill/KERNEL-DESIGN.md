# R003.F.2 — Tiled Q8_0 Metal Kernel Design

Source: [`metal/kernels.metal`](metal/kernels.metal).  
Dispatch policy: [`forth/metal-backend.fs`](forth/metal-backend.fs) (`mt-select-dispatch`).

## 1. Why Non-Tiled `f2_t8_r4` Stalled in Prefill

R003.F.1's prefill kernel `q8_0_projection_fused2_t8_r4` (`opt_f1`) mapped 8 threads per 4 output rows and **1 token per thread** (`grid_y = B`). Even though weights overlapped via GPU L2 cache, every token independently fetched, unpacked, and scaled the same Q8_0 weight blocks:
- On `Qwen3.8-27B` `176`-token prefill (`B=16`), `f2_t8_r4` spent **`65.30 ms/tok`** in GPU kernel execution (**`713.6 GFLOP/s`**, `23.57 GB/s` logical single-pass weight throughput).
- The bottleneck was redundant weight reads and integer unpacking across tokens — NOT DRAM bandwidth alone.

## 2. Mandatory Hardware & MSL Correctness Invariants

All exact-`fused2` kernels in R003.F.2 preserve every R003.F.1 correctness invariant:
1. **2-byte aligned device loads only:** `sizeof(block_q8_0) == 34` (`34 mod 4 == 2`), so odd blocks start on odd multiples of 2 bytes. Only `half` (scale) and `short` (pair of `int8` unpacked via `as_type<char2>`) are dereferenced on device pointers.
2. **Overflow-free `int32` dot accumulation:** Each product `wa * short4(xa)` lies in `[-16,256, 16,384]` (strictly inside signed `int16`). All 8 products are widened to 32-bit `int` **before** summation (`q8_0_dot8_s4_c4`).
3. **Uniform SIMD shuffles & barriers:** Zero early returns occur before `threadgroup_barrier` or `simd_shuffle_xor`. Invalid rows clamp to row 0 with predicated loads/stores; `count = min(BT, p.batch - b0)` is uniform across the threadgroup because `ty = 1`.
4. **Fast math OFF:** MSL compiles with `compile_flags = 0` (`fastMathEnabled = NO`).
5. **Exact `fused2` arithmetic order:** Parity-split ascending `block += 2` IEEE-754 binary32 `fma(float(dot), ws * xs, acc)`, uniform `simd_shuffle_xor(a, 4)` even/odd combine, optional odd tail block `(blocks & 1)` on `parity == 0`, then pairwise `(x+y)+(z+w)` via uniform `simd_shuffle_xor(a, 1)` and `simd_shuffle_xor(a, 2)`.

## 3. Why 2D Register Tiles Beat 1D & Threadgroup Tiles by 2×

Without altering arithmetic order, a thread computing an `MR × BT` register tile performs `MR × BT` FMAs per `MR + BT` block loads:
- **1D token tile (`f2_t8_r1_b16`, `MR=1, BT=16`):** `16 / 17 = 0.94` FMAs/load → **`1,167.7 GFLOP/s`** (`39.70 ms/tok`). Activation loads saturate.
- **Threadgroup-staged (`f2_t8_tg_r1_b16`, `f2_t8_tg_2d`):** Barrier + unpack + shared-memory traffic overhead matched or lagged pure register tiles (`39.97–42.49 ms/tok`).
- **2D register tile (`f2_t8_r2_b8`, `MR=2, BT=8`):** `16 / 10 = 1.60` FMAs/load, zero barriers → **`2,250.6 GFLOP/s`** (`20.59 ms/tok`).
- **2D register tile (`f2_t8_r4_b4`, `MR=4, BT=4`):** `16 / 8 = 2.00` FMAs/load, zero barriers, **16 float accumulators** (zero register spill!) → **`2,323.2 GFLOP/s`** (`19.95 ms/tok`).
- **Larger register tiles (`r4_b8` 32 accs, `r8_b4` 32 accs + 8 W arrays, `r4_b16` 64 accs):** `r4_b8` edged `r4_b4` by only `1.5%` at `B=16` (`19.65` vs `19.95 ms/tok`) while losing badly at `B=4` (`55.49` vs `32.47`) and `B=8` (`25.19` vs `22.47`). `r8_b4` and `r4_b16` spilled registers (`34.59` and `39.66 ms/tok`).

## 4. Accepted R003.F.2 Dispatch Policy (`opt`, `TIER-METAL-FUSED2-EXP`)

All 3 kernels are **100% byte-identical** to incumbent `b1`, compiled with `fastMathEnabled = NO`, and dispatched strictly from Forth (`mt-select-dispatch`):

| Batch `B` | Kernel | Mapping | Grid `(gx, gy)` | `tx` | Role |
|---|---|---|---|---:|---|
| `B = 1` | `q8_0_projection_fused2_s32_r1` | 32 thr/row, 8-blk/iter coalesced | `(M * 32, 1)` | `128` | Decode (unchanged R003.F.1 winner) |
| `B = 2..3` | `q8_0_projection_fused2_t8_r2_b8` | 8 thr / `2 rows × 8 tok`, 0 barriers | `(((M+15)/16)*64, (B+7)/8)` | `64` | Small prefill & partial final tails |
| `B >= 4` | `q8_0_projection_fused2_t8_r4_b4` | 8 thr / `4 rows × 4 tok`, 0 barriers | `(((M+31)/32)*64, (B+3)/4)` | `64` | Main prefill (`B=4..32`, partial tails) |

Every SIMD/tiled dispatch satisfies `gx % tx == 0`, `tx % 32 == 0`, and `ty == 1`.

## 5. Hardware `simdgroup_matrix` Contrast (`sgmm_f32_exp`)

`<metal_simdgroup_matrix>` is available on Apple M3 Max and compiles cleanly. Our contrast kernel `q8_0_projection_sgmm_f32_exp` (`MR=32, BT=16, BK=1 block, tx=128`, 4 SIMD groups each driving two `simdgroup_float8x8` accumulators after cooperative FP32 dequant into threadgroup memory) achieved **`5,658.9 GFLOP/s` (`8.19 ms/tok` at `B=16`)** and up to **`7,987 GFLOP/s` at `B=64`**. However, changing from `fused2`'s exact integer-dot + binary32 FMA tree to FP32 `simdgroup_multiply_accumulate` caused:
- Projection-level divergence (`22/39` byte-identical, `max_abs = 5.37e8`, `max_rel = 0.0667` on extreme binary16/cancellation fixtures).
- Whole-model R003.B/C gate failures on **both** `0.8B` (`max_abs = 0.3472`, `max_srel = 0.3116`) and `27B` (`max_abs = 0.5078`, `max_srel = 0.4422`).

It is therefore retained **strictly** as an unqualified research selector (`FORTHBRAIN_METAL_KERNEL=sgmm_exp`), never default, and rejected from incremental state reuse (`backend-unqualified`).

## 6. Reproducibility & Forth Ownership

`metal/bridge.m` is **byte-identical** to R003.F.1 — zero Objective-C scheduling or kernel logic. All 8 pipelines are owned, switched, hashed (`mt-exec-id`), and released in `forth/metal-backend.fs`. Switching between any pair of selectors (`opt`, `opt_f1`, `b1`, `b4`, `simd_exp`, `sgmm_exp`) deterministically invalidates cached neural state (`state-invalidated`).
