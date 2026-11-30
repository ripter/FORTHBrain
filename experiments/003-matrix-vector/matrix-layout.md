# Experiment 003 — Matrix-Vector Interface and Data Layout

## 1. Operation

Single-threaded quantized matrix-vector multiplication:

```text
y = W × x
```

- `W`: `M × K` matrix of quantized weights stored in conventional GGML-compatible row-major `block_q4_0` format.
- `x`: `K`-element shared activation vector stored in conventional GGML-compatible `block_q8_0` format (prepared outside kernel-only timed regions).
- `y`: `M`-element contiguous IEEE 754 binary32 (`float`) output vector.

For each output row `r` in `0 .. M - 1`:

```text
y[r] = dot_q4_0_q8_0(W_row[r], x, K)
```

## 2. Quantized Block Formats and Strides

Reuses the verified Experiment 002 block definitions (`experiments/002-quantized-dot-product/block-format.md`, pinned GGML commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`):

- **Block size**: `QK4_0 = QK8_0 = 32` logical elements per block.
- **Blocks per row**: `nb = K / 32`.
- **`block_q4_0`**: `18` bytes (`uint16_t d` FP16 LE at offset `0`, `uint8_t qs[16]` at offset `2`; low nibbles decode `0..15` as `u - 8`, high nibbles decode `16..31` as `u - 8`; `d` may be negative).
- **`block_q8_0`**: `34` bytes (`uint16_t d` FP16 LE at offset `0`, `int8_t qs[32]` at offset `2`).
- **Weight row stride (`row_bytes`)**: `nb * 18` bytes, contiguous with zero inter-row padding (`W_row[r]` starts at `W + r * nb * 18`).
- **Total input/output byte sizes**:
  - Weights `W`: `M * nb * 18` bytes (`0.5625 * M * K` bytes).
  - Activation `x`: `nb * 34` bytes (`1.0625 * K` bytes).
  - Output `y`: `M * 4` bytes (`4 * M` bytes).
- **Logical traffic model (for bandwidth reporting)**:
  - Effective quantized weight bandwidth: `(M * nb * 18) / median_ns` (GB/s).
  - Effective total logical I/O bandwidth (reading `W` once, `x` once, writing `y` once): `(M * nb * 18 + nb * 34 + M * 4) / median_ns` (GB/s). Neither metric is claimed to equal measured hardware DRAM bus traffic.

## 3. Forth and Native Interfaces

### Forth Words (`src/gemv-q4_0-q8_0.fs`, `src/arm64/bind-gemv-q4_0-q8_0.fs`)

All Forth matrix-vector words share the same stack signature:

```forth
( W x y M K -- )
```

- `W`: address of contiguous `M × nb` `block_q4_0` weight matrix (read-only).
- `x`: address of contiguous `nb` `block_q8_0` activation vector (read-only).
- `y`: address of contiguous `M`-element binary32 (`float`) output buffer (written).
- `M`: non-negative integer row count (`M >= 0`, arbitrary — need not be divisible by 2 or 4).
- `K`: non-negative logical column count (`K >= 0`, `K % 32 == 0`).

Implemented Forth words:
- `gemv-q4-q8-scalar ( W x y M K -- )`: portable scalar Forth row loop calling `dot-q4-q8` (`fp64` internal accumulation rounded to binary32 via `sf!`).
- `gemv-q4-q8-opt ( W x y M K -- )`: ordinary Forth row loop calling `dot-q4-q8-opt` (`fp64` internal accumulation rounded to binary32 via `sf!`).
- `gemv-q4-q8-forth-orch ( W x y M K -- )`: Candidate A — ordinary Forth row orchestration loop calling Experiment 002's unmodified `dot-q4-q8-forth-native` (`libcc`), advancing `W` by `row-bytes` and `y` by `4` in Forth, storing binary32 via `sf!`.
- `gemv-q4-q8-forth-rowloop ( W x y M K -- )`: Candidate B — `libcc` ABI glue calling Forth-authored native whole-matrix single-row loop `gemv_q4_0_q8_0_forth_rowloop`.
- `gemv-q4-q8-forth-fused2 ( W x y M K -- )`: Candidate C (2-row variant) — `libcc` ABI glue calling Forth-authored native 2-row fused kernel `gemv_q4_0_q8_0_forth_fused2`.
- `gemv-q4-q8-forth-fused4 ( W x y M K -- )`: Candidate C (4-row variant) — `libcc` ABI glue calling Forth-authored native 4-row fused kernel `gemv_q4_0_q8_0_forth_fused4`.

### Native C ABI (`build/libforth_gemv_q4q8.dylib`)

```c
void gemv_q4_0_q8_0_forth_rowloop(const void *W, const void *x, float *y, size_t M, size_t K);
void gemv_q4_0_q8_0_forth_fused2 (const void *W, const void *x, float *y, size_t M, size_t K);
void gemv_q4_0_q8_0_forth_fused4 (const void *W, const void *x, float *y, size_t M, size_t K);
```

- Registers: `x0=W`, `x1=x`, `x2=y`, `x3=M`, `x4=K`. Uses caller-saved registers only (`x0..x15`, `v0..v7`, `v16..v31`); zero stack frame or callee-saved spills.

## 4. Alignment, Ownership, Edge Cases, and Aliasing

- **Alignment**: `W` and `x` require only 1-byte addressability (`ldur` unaligned-capable loads on ARM64; tested explicitly at offsets `+1, +2, +3`). `y` should be 4-byte aligned (standard `float *`; `str q0` / `str s0` also handle 4-byte-aligned addresses cleanly on ARM64).
- **Memory ownership**: Caller owns and manages `W`, `x`, and `y`. No dynamic allocation occurs inside any kernel.
- **Aliasing**: `y` must **not** overlap `W` or `x`. `W` and `x` are read-only and may never be modified (verified by checksum in tests).
- **Zero-size behavior**:
  - `M == 0`: valid no-op; `y` is untouched.
  - `M > 0, K == 0`: writes `+0.0f` to `y[0 .. M-1]`.
- **Invalid dimensions**: Negative `M` or `K`, `K % 32 != 0`, or mismatched buffer byte lengths are unsupported and rejected by the validation harness before any native invocation.
- **Output precision**: All candidates write IEEE 754 binary32 (`float`) values to `y`. Portable/optimized scalar Forth computes each row dot in binary64 before storing binary32 via `sf!`; all NEON+SDOT and GGML candidates accumulate in binary32.
- **Optional layout note (GGML repacking)**: GGML's repacked `ggml_gemv_q4_0_4x4_q8_0` / `4x8` / `8x8` kernels require a different offline-repacked interleaved weight layout (`block_q4_0x4` / `block_q4_0x8`) and `M % 4 == 0` (or `M % 8 == 0`). Primary comparisons in Experiment 003 use the identical conventional row-major `block_q4_0` layout; any repacked probe is reported strictly separately with packing overhead.
