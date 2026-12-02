# Native ARM64 FP16 Numerical Contract (Experiment 009H)

## Modules and Build

- Forth AOT assembly generator: `src/arm64/generate-f16.fs`
- Minimal `libcc` ABI glue: `src/arm64/bind-f16.fs` (`libforth_f16.dylib`)
- Independently loadable native module: `src/f16-native.fs`
- Portable reference & generic boundaries: `src/f16.fs`
- Build command: `sh backends/apple-arm64/build.sh` (also invoked by `sh bench/build-all.sh`)

No C numerical kernel is wrapped; `libcc` generates ABI marshalling glue only, while all numerical instructions are emitted ahead-of-time from Forth (`src/arm64/generate-f16.fs`).

## Hardware Capabilities and Instruction Selection

Inspected via `sysctl` on Apple M3 Max (`Darwin arm64`):

- `hw.optional.arm.AdvSIMD = 1`
- `hw.optional.arm.AdvSIMD_HPFPCvt = 1`
- `hw.optional.arm.FEAT_FP16 = 1`
- `hw.optional.arm.FEAT_FHM = 1`
- `hw.optional.arm.FEAT_SVE_B16B16 = 0`, `hw.optional.arm.FEAT_SME = 0`

Selected instruction subset: **baseline ARMv8.0-A AdvSIMD** (`ldur`, `stur`, `fcvtl`, `fcvtl2`, `fcvtn`, `fcvtn2`, `fcvt`, `fmla`, `fmadd`, `fadd`, `faddp`). Neither `FEAT_FHM` (`fmlal`), SVE, nor SME is required: `FEAT_FHM` requires narrowing FP32 activations `x` to FP16, losing 13 mantissa bits on `x`, whereas widening FP16 weights in-register preserves full precision of both operands. Only caller-saved registers (`x0-x15`, `v0-v7`, `v16-v31`) are used, with zero stack spills.

## Versioned Operation Contracts and Registered Candidates

All candidates register under contract version `1` in `backends/apple-arm64/backend.fs` without modifying active deferred words at load time:

| Operation ID | Generic Boundary | Stack Effect | Registered Candidates (Rank) |
|---|---|---|---|
| `decode.f16.f32` | `op-f16-row>f32` | `( src-u16 dst-f32 n -- )` | `apple.f16.decode` -> `f16-row>f32-forth-neon` (0), `apple.f16.decode.scalar` -> `f16-row>f32` (1) |
| `dot.f16.f32` | `op-dot-f16` | `( w-u16 x-f32 n -- ) ( F: -- r )` | `apple.f16.dot` -> `dot-f16-f32-forth-neon` (0), `apple.f16.dot.scalar` -> `dot-f16-f32` (1) |
| `gemv.f16.f32` | `op-matvec-f16` | `( W-u16 x-f32 y-f32 M K -- )` | `apple.f16.fused2` -> `gemv-f16-f32-forth-fused2` (0), `apple.f16.fused4` -> `gemv-f16-f32-forth-fused4` (1), `apple.f16.rowloop` -> `gemv-f16-f32-forth-rowloop` (2), `apple.f16.scalar` -> `gemv-f16-f32` (3) |

Parallel execution reuses the persistent Forth pthread worker pool via `pool-gemv-f16` (`row-bytes = K * 2`, `partition-align4`).

## Layout, Alignment, and Edge Behavior

- Matrix layout matches FORTHBrain and GGML (`W` row-major, `ne[0]=K` contiguous binary16 elements per row, `ne[1]=M` rows, `row_bytes = 2 * K`).
- Unaligned valid pointers (2-byte aligned `u16` weights, 4-byte aligned `f32` vectors) are supported via `ldur`/`stur` and scalar `ldr h`/`ldr s` tails.
- Arbitrary non-negative dimensions (`n >= 0`, `M >= 0`, `K >= 0`, including odd tails `K % 16 != 0` and `M % 4 != 0`) are supported:
  - `M = 0` or `n = 0` is a safe no-op (`dot` returns `+0.0f`).
  - `K = 0` with `M > 0` writes `M` IEEE `+0.0f` values to `y`.

## Conversion, Accumulation, and Rounding Semantics

1. **Binary16 decode (`f16_row_to_f32_forth_neon`):**
   - Hardware `fcvtl`/`fcvtl2` (16-lane and 4-lane vector paths) and `fcvt s, h` (scalar tail) execute under Darwin arm64 default `FPCR` (`FZ=0`, `FZ16=0`).
   - Exhaustively verified over all `65,536` 16-bit values (`0x0000..0xffff`):
     - `+0` (`0x0000`) -> `+0.0f`, `-0` (`0x8000`) -> `-0.0f` (sign bit preserved).
     - All `2,046` binary16 subnormals (`0x0001..0x03ff`, `0x8001..0x83ff`) convert to exact normalized binary32 values with `0` bit differences vs portable `f16-row>f32` and pinned GGML `ggml_fp16_to_fp32`.
     - All normal values and `+-Inf` (`0x7c00`, `0xfc00`) match bit-for-bit (`0` bit differences).
     - All `2,046` NaN encodings convert to quiet binary32 NaNs (`0` NaN classification mismatches).

2. **Dot product and GEMV accumulation (`v.2d` IEEE binary64 NEON FMA):**
   - Both binary16 weights `w` (`fcvtl .4s` -> `fcvtl/fcvtl2 .2d`) and binary32 activations `x` (`fcvtl/fcvtl2 .2d`) widen in-register to exact IEEE binary64 (`float64x2_t`).
   - Because `11 + 24 = 35 <= 53` significand bits, every individual product `(double)w[i] * (double)x[i]` is exact prior to accumulation.
   - `rowloop` and `fused2` accumulate into 4 independent `float64x2_t` registers per row (8 binary64 lanes/row); `fused4` accumulates into 2 `float64x2_t` registers per row (4 binary64 lanes/row), then reduces pairwise (`fadd`/`faddp`) and converts once per row to IEEE binary32 round-to-nearest-even (`fcvtn` / `fcvt`).
   - Compared against pinned GGML (`ggml_vec_dot_f16_f32`, which computes 64-element 4-lane FP32 SIMD dot chunks and sums chunks into `double`), FORTHBrain's `v.2d` kernels avoid intermediate FP32 chunk rounding and match portable Forth (`gemv-f16-f32`) with **`0.0` observed error across all 8 actual `Qwen3.5-0.8B` FP16 tensor shapes** (including all `248,320` rows of `token_embd.weight`), while matching pinned GGML `ggml_mul_mat` within `2.38e-7 .. 1.91e-6` (`< 2e-7` relative).
   - Earlier pure-FP32 (`v.4s`) and 64-element-FP32-chunk candidates were evaluated and rejected during development because accumulated FP32 drift across 24 hybrid layers pushed token-2 layer-23 cosine (`0.999469`) or max_abs (`0.0603`) slightly outside the pre-declared `009G.2` bounds (`cos >= 0.9995`, `max_abs <= 0.05`); full `v.2d` binary64 NEON FMA satisfies every `009G.2` bound with zero tolerance relaxation (`investigation-log.md`).
