# Experiment 007A — `Q4_1 × Q8_1` Native Kernel Contract

## 1. Verified Block Layouts & Target Tensors

Verified against pinned GGML (`fe14cad5`, `ggml/src/ggml-cpu/arch/arm/quants.c` lines 593–685):

- **`block_q4_1` (GGML type `3`, `20` bytes per `32` elements)**:
  - Bytes `0..1`: IEEE binary16 scale `d`.
  - Bytes `2..3`: IEEE binary16 minimum/offset `m`.
  - Bytes `4..19`: `16` bytes of split-half **unsigned** 4-bit nibbles (`0..15`): low nibble `qs[i] & 0x0f` = elements `0..15`, high nibble `qs[i] >> 4` = elements `16..31`.
- **`block_q8_1` (`36` bytes per `32` elements)**:
  - Bytes `0..1`: IEEE binary16 scale `d`.
  - Bytes `2..3`: IEEE binary16 **stored sum** `s = fp16(d * sum(qs))`.
  - Bytes `4..35`: `32` signed `int8` values `qs[0..31]`.
- **Target model tensors**: `blk.0.ffn_down.weight`, `blk.1.ffn_down.weight`, `blk.10.ffn_down.weight`, each dims `[1536, 576]` (`K = 1536`, `48` blocks/row, `960` B/row; `M = 576`; `552,960` bytes each).
- **Exact Stored-`s` Arithmetic Contract**:
  - Per block `b`: `(float32(d_w[b]) * float32(d_x[b])) * float32(sum_j(u4(q4_j) * int8(q8_j))) + float32(m_w[b]) * float32(s_x[b])`.
  - Preserves GGML's stored FP16 `s_x` correction explicitly (verified with an adversarial synthetic fixture where stored `s_x` deliberately differs from `d_x * sum(qs)`), distinguishing it from a dequantized mathematical dot product.
  - Because `u4` values `0..15` are non-negative `int8` values, ARM64 `sdot` is 100% exact even when `x.qs = -128` (max per-lane sum `8 × 15 × 128 = 15,360`).

## 2. Exported Forth-Authored Symbols & Bindings

Generated ahead-of-time by `src/arm64/generate-q4_1-q8_1.fs` → `build/libforth_q4_1.dylib`; bound via `src/arm64/bind-q4_1-q8_1.fs`:

| Forth Word | C ABI Symbol | Description |
|---|---|---|
| `dot-q4_1-q8_1-forth-neon` | `dot_q4_1_q8_1_forth_neon(w, x, n) -> float` | 4-block unrolled NEON+SDOT dot with separate FP32 `m*s` accumulators (`s28/s29`). |
| `gemv-q4_1-q8_1-forth-rowloop` | `gemv_q4_1_q8_1_forth_rowloop(W, x, y, M, K)` | Single-row native loop. |
| `gemv-q4_1-q8_1-forth-fused2` | `gemv_q4_1_q8_1_forth_fused2(W, x, y, M, K)` | 2-row fused kernel sharing `x` loads (`d_x`, `s_x`, `x_lo`, `x_hi`) with 2-block inner unroll (**default for `op-matvec-q4_1`**). |
| `gemv-q4_1-q8_1-forth-fused4` | `gemv_q4_1_q8_1_forth_fused4(W, x, y, M, K)` | 4-row fused kernel sharing `x` loads (`v0..v3` dot accumulators, `s28..s31` `m*s` accumulators). |
| `pool-gemv-q4_1` | `( W x y M K -- )` | Reuses Experiment 003A pure-Forth persistent worker pool (`pool-gemv-ex`, `20` B/block). |
| `gemv-q4_1-q8_1-scalar` | `( W x y M K -- )` | Preserved portable FP64-accumulating reference path (`model-use-portable`). |

## 3. Invariants & Guarantees

- Strictly caller-saved registers (`x0–x15`, `v0–v7`, `v16–v31`), zero stack spills, safe `ldur` unaligned access, `M = 0`/`K = 0`/arbitrary `M`/odd `nb` safe, 64-byte sentinel bands verified, and bit-identical across `T = 1, 2, 4, 8` workers.
