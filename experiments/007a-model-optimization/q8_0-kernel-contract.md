# Experiment 007A — `Q8_0 × Q8_0` Native Kernel Contract

## 1. Verified Block Layout & Target Tensor

- **Format (`GGML_TYPE_Q8_0`, type `8`)**: `34` bytes per `32` logical elements:
  - Bytes `0..1`: IEEE 754 binary16 scale `d` (little-endian).
  - Bytes `2..33`: `32` signed `int8` values `qs[0..31]`.
- **Target model tensor**: `token_embd.weight`, dims `[576, 49152]` (`K = 576`, `18` blocks/row, `612` B/row; `M = 49,152` vocabulary rows; `30,081,024` bytes total), tied as LM head.
- **Arithmetic**: per block `b`, `sum_b = (float32(d_w[b]) * float32(d_x[b])) * float32(sum_{j=0..31} int32(w.qs[b,j]) * int32(x.qs[b,j]))`.
  - Maximum per-SDOT-lane integer magnitude even for raw synthetic `-128 × -128`: `8 × 16,384 = 131,072` (exact in `int32` and exact in IEEE `float32` 24-bit mantissa).
  - Note: raw valid `Q8_0` blocks allow `-128`, whereas `quantize_row_q8_0` emits `[-127, 127]`. Both are tested and exact.

## 2. Exported Forth-Authored Symbols & Bindings

Generated ahead-of-time by `src/arm64/generate-q8_0-q8_0.fs` → `build/libforth_q8_0.dylib`; bound via `src/arm64/bind-q8_0-q8_0.fs` (prewarmed on main thread before parallel use):

| Forth Word | C ABI Symbol | Description |
|---|---|---|
| `dot-q8_0-q8_0-forth-neon` | `dot_q8_0_q8_0_forth_neon(w, x, n) -> float` | 4-block unrolled NEON+SDOT dot (`v0..v3` independent accumulators, 2/1-block tails). |
| `gemv-q8_0-q8_0-forth-rowloop` | `gemv_q8_0_q8_0_forth_rowloop(W, x, y, M, K)` | Single-row native loop. |
| `gemv-q8_0-q8_0-forth-fused2` | `gemv_q8_0_q8_0_forth_fused2(W, x, y, M, K)` | 2-row fused kernel sharing `x` loads with 2-block inner unroll (**default for `op-matvec-q8_0`**, fastest on `49,152 × 576` DRAM streaming). |
| `gemv-q8_0-q8_0-forth-fused4` | `gemv_q8_0_q8_0_forth_fused4(W, x, y, M, K)` | 4-row fused kernel sharing `x` loads (fastest on cache-resident `576×576` and `1536×576`). |
| `pool-gemv-q8_0` | `( W x y M K -- )` | Reuses Experiment 003A pure-Forth persistent worker pool (`pool-gemv-ex`, `34` B/block). |
| `gemv-q8_0-q8_0-scalar` | `( W x y M K -- )` | Preserved portable FP64-accumulating reference path (`model-use-portable`). |

## 3. Invariants & Guarantees

- **ABI & Register Safety**: uses strictly caller-saved registers (`x0–x15`, `v0–v7`, `v16–v31`); zero stack spills.
- **Unaligned Addresses**: all weight/activation loads use `ldur`, safely supporting arbitrary byte alignment (tested at `+1` and `+3` offsets).
- **Boundary Handling**: `M = 0` is an immediate no-op; `K = 0` writes `M` zeros; arbitrary `M` (`1, 2, 3, 5, 7, 17, 49152`) and odd/even `nb = K / 32` (`K % 32 == 0`) are handled cleanly with zero out-of-bounds reads/writes (verified with 64-byte `0xA5` sentinel bands).
- **Parallel Consistency**: `T = 1, 2, 4, 8, 12` outputs on `token_embd.weight` are bit-identical (`max_abs = 0.0`).
