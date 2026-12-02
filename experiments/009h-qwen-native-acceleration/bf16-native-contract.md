# Native ARM64 BF16 Numerical Contract (Experiment 009H)

## Modules and Build

- Forth AOT assembly generator: `src/arm64/generate-bf16.fs`
- Minimal `libcc` ABI glue: `src/arm64/bind-bf16.fs` (`libforth_bf16.dylib`)
- Independently loadable native module: `src/bf16-native.fs`
- Portable reference & generic boundaries: `src/bf16.fs`
- Build command: `sh backends/apple-arm64/build.sh`

## Hardware Capabilities and Instruction Selection

Inspected via `sysctl` on Apple M3 Max (`Darwin arm64`):

- `hw.optional.arm.AdvSIMD = 1`
- `hw.optional.arm.FEAT_BF16 = 1` (`bfdot`, `bfmmla`, `bfmlalb`, `bfmlalt`, `bfcvt`, `bfcvtn`)
- `hw.optional.arm.FEAT_EBF16 = 0`, `hw.optional.arm.SME_B16F32 = 0`

**Why `shll`/`shll2` + `v.2d` FMA was selected instead of `FEAT_BF16` (`bfdot`):**

1. `FEAT_BF16` arithmetic (`bfdot`) requires **both** inputs in BF16, forcing the FP32 activation vector `x` to be rounded to 7 mantissa bits (`~3.9e-3` relative quantization noise on `x`), which violates FORTHBrain's `dot-bf16-f32` / `gemv-bf16-f32` contract (`W` in BF16, `x` in full FP32, `max_abs_error <= max(1e-4, max_abs(ref)*1e-5)`).
2. Because BF16 is the exact upper 16 bits of IEEE binary32, baseline ARMv8.0-A AdvSIMD integer shift-left-long instructions:
   ```asm
   shll  v24.4s, v22.4h, #16
   shll2 v25.4s, v22.8h, #16
   ```
   widen 8 BF16 weights to two exact IEEE binary32 vectors (`(uint32_t)u16 << 16`) in 1 instruction per 4 lanes without requiring `FEAT_BF16`.
3. Both widened weights and FP32 activations then widen via `fcvtl`/`fcvtl2` to `float64x2_t` (`v.2d`) and accumulate in 8-lane (`rowloop`, `fused2`) or 4-lane (`fused4`) IEEE binary64 NEON FMA registers before final `fcvtn` conversion to binary32, preventing running-sum drift at Qwen3.8-27B dimensions (`K = 5120`, `K = 10240`).

## Versioned Operation Contracts and Registered Candidates

| Operation ID | Generic Boundary | Stack Effect | Registered Candidates (Rank) |
|---|---|---|---|
| `decode.bf16.f32` | `op-bf16-row>f32` | `( src-u16 dst-f32 n -- )` | `apple.bf16.decode` -> `bf16-row>f32-forth-neon` (0), `apple.bf16.decode.scalar` -> `bf16-row>f32` (1) |
| `dot.bf16.f32` | `op-dot-bf16` | `( w-u16 x-f32 n -- ) ( F: -- r )` | `apple.bf16.dot` -> `dot-bf16-f32-forth-neon` (0), `apple.bf16.dot.scalar` -> `dot-bf16-f32` (1) |
| `gemv.bf16.f32` | `op-matvec-bf16` | `( W-u16 x-f32 y-f32 M K -- )` | `apple.bf16.fused2` -> `gemv-bf16-f32-forth-fused2` (0), `apple.bf16.fused4` -> `gemv-bf16-f32-forth-fused4` (1), `apple.bf16.rowloop` -> `gemv-bf16-f32-forth-rowloop` (2), `apple.bf16.scalar` -> `gemv-bf16-f32` (3) |

`apple.bf16.fused2` is ranked `0` based on measured performance at 27B row widths (`K = 5120`, `row_bytes = 10,240 B`): on `Qwen3.8-27B`'s `output.weight` (`248,320 x 5,120`), `fused2` completes in `137.6 ms` (`148.0 ms` in multi-policy sweep; `37.9 ms` at 8 workers) vs `174.7 ms` for `fused4` (where 4 simultaneous 10 KB-strided streams increase cache pressure) and `943.6 ms` for pinned single-threaded GGML (`ggml_vec_dot_bf16` in `vec.cpp` has no ARM64 SIMD path and falls back to scalar C).

## Special Values and Pinned GGML Comparison

1. **Exhaustive 65,536-pattern BF16 decode (`0x0000..0xffff`):**
   - `+0`, `-0`, all `254` BF16 subnormals (`0x0001..0x007f`, `0x8001..0x807f`), all normals, and `+-Inf` (`0x7f80`, `0xff80`): **`0` bit differences** vs both portable `bf16-row>f32` and pinned GGML `ggml_bf16_to_fp32` (aligned and `+2` unaligned).
   - NaN encodings (`254` total): **`0` NaN classification mismatches**, and **`0` bit differences** vs pinned GGML `ggml_bf16_to_fp32`. Note that portable `bf16>f32` passes shifted bits through Gforth `sf@`/`sf!`, which sets quiet bit 22 (`0x00400000`) on the `126` signaling NaN patterns (`0x7f81..0x7fbf`, `0xff81..0xffbf`), whereas raw `shll #16` and `ggml_bf16_to_fp32` preserve the exact shifted NaN payload bits; both remain IEEE NaNs.

2. **GGML `ggml_mul_mat(GGML_TYPE_BF16)` difference note for Experiment 009I:**
   - In pinned GGML (`ggml-cpu.c` line 407), `GGML_TYPE_BF16` sets `.vec_dot_type = GGML_TYPE_BF16`, so `ggml_mul_mat` converts the FP32 activation vector `x` to BF16 (`ggml_cpu_fp32_to_bf16`) before calling `ggml_vec_dot_bf16`.
   - FORTHBrain's `op-matvec-bf16` (`gemv-bf16-f32*`) retains full FP32 `x` precision (`max_abs = 2.66e-7` vs independent FP64 NumPy across all `248,320 x 5,120` rows of `Qwen3.8-27B` `output.weight`, and `0.0` vs portable `gemv-bf16-f32`). When comparing complete 27B layers against `llama.cpp` in Experiment 009I, this `~1e-3` BF16 activation-rounding distinction in GGML should be accounted for explicitly alongside execution-matched checks.
