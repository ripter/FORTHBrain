# Batch Numerical Operation Contract — Experiment 009I.4D

## 1. Design Principles

`src/batch-ops.fs` establishes architecture-independent, replaceable Standard Forth `Defer` boundaries for multi-vector (matrix-matrix) projections and batched activation preparation without introducing a general tensor library or separate inference engine:
- **Zero weight repacking:** Weight matrices `W` are read directly in their zero-copy `mmap` GGUF row-major storage layouts (`Q8_0`, `F16`, `BF16`, `F32`).
- **Contiguous token-major activations and outputs:** Activation inputs `X` have layout `[B, K]` (contiguous `K`-element vectors per token) and outputs `Y` have layout `[B, M]` (contiguous `M`-element `FP32` vectors per token). No transpose scratch or post-kernel data shuffling is required.
- **`B = 1` identity:** At `B = 1`, `X` (`[1, K]`) and `Y` (`[1, M]`) have identical memory layouts and arithmetic contracts to `op-matvec-* ( W x y M K -- )`.
- **Replaceable & optional native acceleration:** Portable Forth implementations are loaded by default; hardware backends (`backends/apple-arm64`) optionally register and bind native NEON/SDOT + worker-pool implementations.

---

## 2. Deferred Operation Signatures & Layouts

### 2.1 Batched Activation Preparation

```forth
Defer op-quant-q8_0-batch   ( X-f32 X-q8_0 B K -- )
Defer op-bf16-prepare-batch ( X-f32 scratch-f32 B K -- X-prepared )
```

1. **`op-quant-q8_0-batch ( X-f32 X-q8_0 B K -- )`**
   - **Inputs:**
     - `X-f32`: `B * K` contiguous IEEE binary32 elements (`B * K * 4` bytes; token `b` at `X-f32 + b * K * 4`).
     - `B`: batch count (`B >= 0`; `B = 0` or `K = 0` is a validated no-op).
     - `K`: inner dimension (`K >= 0`, `K mod 32 == 0`).
   - **Output:**
     - `X-q8_0`: `B * (K / 32) * 34` contiguous bytes (`block_q8_0`: `2`-byte little-endian `fp16` scale `d` + `32` signed `int8` `qs[0..31]`; token `b` at `X-q8_0 + b * (K / 32) * 34`).
   - **Semantics:** Applies `op-quant-q8_0` to each token row `b = 0 .. B-1`, producing byte-identical quantized blocks to `B` individual `op-quant-q8_0` calls.

2. **`op-bf16-prepare-batch ( X-f32 scratch-f32 B K -- X-prepared )`**
   - **Mode A (`bf16-act-preserve`, default `precision` profile):** Returns `X-f32` directly with zero copies and zero scratch usage (`scratch-f32` may be `0`).
   - **Mode B (`bf16-act-reference`, `reference` profile):** Requires `scratch-f32 <> 0` of at least `B * K * 4` bytes when `B > 0` and `K > 0`, rounds all `B * K` elements through `BF16` round-to-nearest-even (`bf16-act-vector-round`), and returns `scratch-f32`.

---

### 2.2 Batched Matrix Projections (`Y[B, M] = X[B, K] * W[M, K]^T`)

```forth
Defer op-matmul-q8_0 ( W-q8_0 X-q8_0 Y-f32 B M K -- )
Defer op-matmul-f16  ( W-f16  X-f32  Y-f32 B M K -- )
Defer op-matmul-bf16 ( W-bf16 X-f32  Y-f32 B M K -- )
Defer op-matmul-f32  ( W-f32  X-f32  Y-f32 B M K -- )
```

| Parameter | Meaning | Stride / Element Layout |
|---|---|---|
| `W` | Weight matrix `[M, K]` row-major (`ne[0] = K`, `ne[1] = M`) | Row `m` at `W + m * row_bytes(K)`, where `row_bytes(K)` is `(K/32)*34` (`Q8_0`), `K*2` (`F16`, `BF16`), or `K*4` (`F32`). |
| `X` | Batched input activations `[B, K]` token-major | Token `b` at `X + b * x_stride(K)`, where `x_stride(K)` is `(K/32)*34` (`Q8_0`) or `K*4` (`F16`, `BF16`, `F32` — IEEE binary32). |
| `Y` | Batched output activations `[B, M]` token-major | Token `b`, output unit `m` at `Y + (b * M + m) * 4` (IEEE binary32). |
| `B` | Token batch count | `B >= 0` (`B = 0`: immediate no-op, writes `0` bytes). |
| `M` | Output row count (`ne[1]`) | `M >= 0` (`M = 0`: immediate no-op, writes `0` bytes). |
| `K` | Reduction width (`ne[0]`) | `K >= 0` (`K mod 32 == 0` required for `Q8_0`; `K = 0` writes `B * M` IEEE `+0.0f` zeros). |

---

## 3. Accumulation, Rounding, and Numerical Policy Integration

1. **Portable Precision Contract (default):**
   - `matmul-q8_0-q8_0-scalar`: per block `int32` dot product scaled by `float64(d_w) * float64(d_x)` and accumulated in IEEE binary64 on the FP stack, rounded once to IEEE binary32 at `Y[b, m]` — identical to `gemv-q8_0-q8_0-scalar`.
   - `matmul-f16-f32`, `matmul-bf16-f32`, `matmul-f32-f32`: exact widen of weights and activations to IEEE binary64, accumulated in binary64, rounded once to IEEE binary32 at `Y[b, m]` — identical to `gemv-f16-f32`, `gemv-bf16-f32`, and `gemv-f32-f32`.
2. **Native ARM64 NEON + Worker-Pool Contract (`backends/apple-arm64`):**
   - **`gemm-q8_0-q8_0-forth-neon` / `pool-gemm-q8_0`:** Uses `sdot` (`int8 -> int32`), `scvtf`, `fcvt` binary32 block scales `d_w * d_x`, and 2-block-unrolled `v.4s` binary32 FMA accumulators with pairwise `faddp` reduction — **matching the exact arithmetic tree of `gemv-q8_0-q8_0-forth-fused2` (`0` ULP, `0`-byte difference across all `B >= 1`, `M >= 0`, `K = 32*nb`, and worker counts `1..32`)**.
   - **`gemm-bf16-f32-forth-neon` / `pool-gemm-bf16` and `gemm-f16-f32-forth-neon` / `pool-gemm-f16`:** Widens weights and FP32 activations in-register to exact IEEE binary64 (`float64x2_t`), accumulates across 4 `v.2d` accumulators (`8` binary64 lanes), reduces `(a0+a1)+(a2+a3)` + `faddp`, and rounds once via `fcvt` to binary32 — **matching the exact arithmetic tree of `gemv-bf16-f32-forth-fused2` and `gemv-f16-f32-forth-fused2` (`0` ULP, `0`-byte difference across all `B >= 1`, `M >= 0`, `K >= 0`, and worker counts `1..32`)**.
3. **Selectable GGML-Compatible Contract (`reference` profile):**
   - `matmul-q8_0-q8_0-ggml` and `matmul-f16-f32-ggml` are provided in `src/batch-ops.fs` and bound by `q35m-use-reference-compatible` alongside `op-bf16-prepare-batch`, maintaining complete symmetry with `q35m-use-portable`.
4. **State Validity & Invalidation:**
   - `q35m-sig` snapshots `op-quant-q8_0-batch`, `op-bf16-prepare-batch`, `op-matmul-q8_0`, `op-matmul-f16`, `op-matmul-bf16`, `op-matmul-f32`, and pool batch kernel XTs so any replacement automatically invalidates cached hybrid state until `fb-reset` or `fb-rebuild`.

---

## 4. Bounds Checking, Alignment, and Scratch Sizing

- **Bounds & Overflow Protection:**
  - Negative `B`, `M`, or `K` throws an explicit Forth exception (`batch: negative dimension`).
  - Non-multiple-of-32 `K` on `Q8_0` operations throws `batch: Q8_0 K must be a multiple of 32`.
  - Checked size helpers (`batch-q8-bytes ( B K -- bytes )` and `batch-f32-bytes ( B dim -- bytes )`) guard against 64-bit signed overflow and invalid dimensions before allocation or pointer arithmetic.
- **Alignment:**
  - All native ARM64 NEON loads/stores use unaligned-safe `ldur`/`stur`/`ldr`/`str`, matching the existing `007A`/`009H` unaligned safety contract.
- **Scratch Memory Accounting:**
  - `op-matmul-*` requires **0 bytes** of internal heap allocation.
  - `op-quant-q8_0-batch` requires caller-owned `X-q8_0` scratch of exact size `B * ((K + 31) / 32) * 34` bytes (`batch-q8-bytes`).
  - At batch size `1`, the model allocates **0 bytes** of extra batch workspace, preserving historical single-token scratch accounting byte-for-byte.
