# Experiment 003 — Pinned GGML CPU Matrix Multiplication Reproduction

Experiment 003 reuses the isolated pinned GGML CPU build from Experiments 001A and 002 without modifying `/Users/<user>/dev/llama.cpp` or any earlier archive.

## Source Revision and Binary Provenance

- **Pinned `llama.cpp` commit**: `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`
- **Isolated source archive**: `build/pinned-ggml-source/`
- **Isolated build**: `build/pinned-llama-build/bin/`
  - `libggml-cpu.dylib` SHA256: `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`
  - `libggml-base.dylib` SHA256: recorded in `environment.json`
- Rebuild command (only needed if `build/pinned-llama-build/` is absent): `sh experiments/001a-validation/build-ggml.sh`

## Verified GGML CPU Execution Paths for Single-Vector `MUL_MAT` (`ne11 = 1, n_threads = 1`)

Inspected directly in `build/pinned-ggml-source/ggml/src/ggml-cpu/`:

1. **`ggml_compute_forward_mul_mat`** (`ggml-cpu.c` lines 1264–1484):
   - `ggml_compute_forward_mul_mat_tiled` (`tiled/tiled.cpp` line 1219): returns `false` because `ne11 = 1 < 8` (and Q4_0 is not a K-quant).
   - `llamafile_sgemm` (`llamafile/sgemm.cpp` line 3999): returns `false` on ARM64 because `n = ne11 = 1 < 2` (`// only enable sgemm for prompt processing`).
   - **Activation conversion** (`ggml-cpu.c` lines 1340–1389):
     - When `src1->type == GGML_TYPE_Q8_0` (`ggml-mulmat-q8`): `src1->type == vec_dot_type`, so GGML skips quantization and uses `src1->data` directly.
     - When `src1->type == GGML_TYPE_F32` (`ggml-mulmat-f32-e2e`): GGML quantizes `src1` into `cplan.work_data` via ARM64 NEON `quantize_row_q8_0` (`arch/arm/quants.c` line 41) before computing rows.
   - **Row execution** (`ggml-cpu.c` lines 1469–1476 & 1174–1262):
     - Because `ne11 == 1` (`ne11 % 2 != 0`), line 1473 forces `num_rows_per_vec_dot = 1` (GGML's `nrc = 2` `smmla` path is only used when `ne11 >= 2` and even).
     - `ggml_compute_forward_mul_mat_one_chunk` processes 16-row chunks, calling `ggml_vec_dot_q4_0_q8_0(K, &tmp[ir0 - iir0], 0, row_ptr, 0, src1_col, 0, 1)` once per row and `memcpy`-ing `tmp[0..15]` into `dst`.
2. **Offline-repacked CPU backend (not equivalent layout)**:
   - `ggml_backend_cpu_repack_buffer_type()` (`repack.cpp` lines 4352–4362, `arch/arm/repack.cpp` lines 230–446) provides `ggml_gemv_q4_0_4x4_q8_0`, `4x8`, and `8x8` kernels that require offline weight repacking into interleaved `block_q4_0x4`/`block_q4_0x8` layouts (`M % 4 == 0` or `M % 8 == 0`). Because that changes the weight memory layout, it is excluded from primary same-layout comparisons and noted as a separate future layout topic.

## Experiment 003 Full Reproduction Commands

Run from repository root:

```sh
sh bench/build-gemv-q4_0-q8_0.sh
python3 -m unittest tests/test_gemv_q4_0_q8_0.py -v
python3 bench/run-gemv-q4_0-q8_0.py --samples 15 --min-ms 15
```
