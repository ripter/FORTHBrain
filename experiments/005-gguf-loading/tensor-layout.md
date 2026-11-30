# Experiment 005 — Tensor Layout & Dimension Conventions

## 1. GGML Dimension Order vs. Mathematical Matrix Notation

Verified directly against pinned GGML (`ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml.c`, `ggml/src/gguf.cpp`) and confirmed numerically on real weights from `SmolLM2-135M-Instruct-Q4_0.gguf`:

- GGML stores tensor dimensions in **column-major / innermost-contiguous order** `ne[0], ne[1], ne[2], ne[3]`:
  - **`ne[0]`** is the fastest-varying (contiguous in memory) dimension, and must be a multiple of the tensor type's quantization block size `blck_size` (`ne[0] % blck_size == 0`).
  - For a conventional 2D neural network weight matrix `W` computing `y = W × x` where `x` has `K` elements and `y` has `M` elements:
    - **`K = ne[0]`** (contiguous elements per weight row; `nb = K / blck_size` blocks per row; row stride = `nb * type_size` bytes).
    - **`M = ne[1]`** (number of output rows).
    - Conventional mathematical shape is **`M × K`** = **`ne[1] × ne[0]`**!
- Example verified on `SmolLM2-135M-Instruct-Q4_0.gguf`:
  - `blk.0.ffn_gate.weight`: GGUF `dims = [576, 1536]`, `type = q4_0` (`blck_size = 32`, `type_size = 18`).
  - Contiguous row elements `K = ne[0] = 576` (`18` blocks/row, row stride = `18 * 18 = 324` bytes).
  - Output rows `M = ne[1] = 1536`.
  - Total storage size: `1536 * 324 = 497,664` bytes (matches pinned GGML `gguf_get_tensor_size` identically!).
  - Invoking `matvec-q4-q8 ( W x y 1536 576 -- )` directly on the mapped bytes produced outputs matching both our independent Python/NumPy oracle and pinned GGML `ggml_mul_mat` to `~1.6e-6` across all `1,536` rows.

## 2. Recognized vs. Executable Tensor Types

`src/gguf.fs` recognizes all **36 active** GGML v3 tensor types (from `enum ggml_type` `0..43`, explicitly rejecting the 8 removed legacy/repacked enum IDs `4, 5, 31, 32, 33, 36, 37, 38` and out-of-range IDs `< 0` or `>= 44`):

| Category | GGML Types | Storage Size Computed? | Executable by `matvec-q4-q8`? |
|---|---|---|---|
| **Executable** | `q4_0` (`type = 2`, `n_dims = 2`, `ne[0] % 32 == 0`) | Yes (`(nelems / 32) * 18`) | **Yes** (`exec = yes`) |
| **Recognized, non-executable** | `f32 (0)`, `f16 (1)`, `q4_0` non-2D, `q4_1 (3)`, `q5_0 (6)`, `q5_1 (7)`, `q8_0 (8)`, `q8_1 (9)`, `q2_K..q8_K (10..15)`, `iq2_xxs..iq1_m (16..23, 29)`, `i8..f64 (24..28)`, `bf16 (30)`, `tq1_0 (34)`, `tq2_0 (35)`, `mxfp4 (39)`, `nvfp4 (40)`, `q1_0 (41)`, `q2_0 (42)`, `f8_e4m3 (43)` | Yes (exact block table verified against pinned `libggml-base.dylib`) | **No** (`exec = no`; rejected cleanly by `brain-matvec-q4-q8`) |
| **Removed / Unknown** | `4, 5, 31..33, 36..38`, `< 0`, `>= 44` | Rejected at parse time | Rejected |

## 3. Real Local Model Inventory Summary

Inspected read-only across 25 real `.gguf` files on the target machine:
- **24 pre-existing local models** (`~/dev/localGGUF`, `<local-model-dir>`, `~/dev/llama.cpp`): all GGUF v3, `align = 32`, spanning `5.7 MiB` (`ggml-vocab-qwen2.gguf`, 0 tensors) to `71.5 GiB` (`out.gguf`), using `q6_K`, `q8_0`, `bf16`, `f16`, `f32`, `q5_K`, and `q4_K` — **none contained `q4_0` tensors**.
- **User-approved real Q4_0 model (`build/models/SmolLM2-135M-Instruct-Q4_0.gguf`, kept out of Git)**:
  - Source: `https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF` (Apache-2.0, derived from `HuggingFaceTB/SmolLM2-135M-Instruct`).
  - Size: `91,893,088` bytes (`87.64 MiB`), SHA256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`.
  - Version 3, `align = 32`, `n_kv = 37`, `n_tensors = 272` (`207` `q4_0` 2D executable weight matrices, `61` `f32` norms, `3` `q4_1` FFN-down layers, `1` `q8_0` `token_embd.weight`).
