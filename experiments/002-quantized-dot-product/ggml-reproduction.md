# Experiment 002 — Pinned GGML CPU Reference Reproduction

Experiment 002 reuses the isolated pinned GGML CPU build established in Experiment 001A without modifying either the external `/Users/<user>/dev/llama.cpp` checkout or any Experiment 001 / 001A archive files.

## Source Revision and Binary Provenance

- **Pinned `llama.cpp` commit**: `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`
- **Isolated source archive**: `build/pinned-ggml-source/` (produced via `git archive`)
- **Isolated build directory**: `build/pinned-llama-build/`
- **CPU library**: `build/pinned-llama-build/bin/libggml-cpu.dylib`
  - SHA256: `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d` (unchanged from Experiment 001A)
- **Base library**: `build/pinned-llama-build/bin/libggml-base.dylib`
  - SHA256: recorded in `environment.json`

To rebuild the pinned GGML reference from scratch (if `build/pinned-llama-build/` is absent):

```sh
sh experiments/001a-validation/build-ggml.sh
```

## Inspected Functions and Compiler Settings

From `build/pinned-llama-build/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make` and `build.make`, `ggml/src/ggml-cpu/arch/arm/quants.c` was compiled with:

```
/usr/bin/cc -O3 -DNDEBUG -std=gnu11 -arch arm64 -fPIC \
  -U__ARM_FEATURE_SVE -U__ARM_FEATURE_SME \
  -mcpu=native+dotprod+i8mm+nosve+nosme
```

Verified directly from source and `native-code-disassembly.txt`:

1. **`ggml_vec_dot_q4_0_q8_0`** (`ggml/src/ggml-cpu/arch/arm/quants.c` lines 300–591):
   - Signature: `void ggml_vec_dot_q4_0_q8_0(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc)`.
   - `nrc == 2` branch: uses `__ARM_FEATURE_MATMUL_INT8` (`smmla`) to compute a 2×2 tile of 4 dot products across 2 rows of `x` and 2 rows of `y`. **Not** invoked in this single-dot benchmark.
   - `nrc == 1` branch (invoked in Experiment 002 with `bs = bx = by = 0, nrc = 1`):
     - Main loop (`ib + 1 < nb; ib += 2`): processes 2 blocks per iteration using `sdot.4s` (`vdotq_s32`), `movi #0xf8` + `usra.16b #4` for high nibbles, `and` + `add` for low nibbles, `scvtf.4s`, hardware `fcvt s, h`, `fmul`, and two independent `float32x4_t` accumulators (`fmla.4s`).
     - Odd-block tail (`ib < nb`, including `n == 32`): C scalar loop that Clang `-O3` auto-vectorized using `tbl.16b`, `usra.4s`, `smull.4s`/`smlal.4s`, `addv.4s`, `scvtf`, `fcvt s, h`, and `fmadd`.
2. **`ggml_vec_dot_q4_0_q8_0_generic`** (`ggml/src/ggml-cpu/quants.c` lines 230–264):
   - Portable C loop compiled under `-O3` without `-fno-vectorize`; Clang auto-vectorized it with `ushll.8h`, `usra.8h`, `smull.8h`, and `saddl.4s` (no `sdot`). Included as an additional reference point alongside our explicitly unvectorized `scalar-c-f32`.
3. **Quantizers used for realistic dataset generation only** (decoded independently by the Python oracle):
   - `quantize_row_q4_0_ref` and `quantize_row_q8_0_ref` from `libggml-base.dylib`.

## Experiment 002 Full Reproduction Commands

Run from repository root:

```sh
sh bench/build-q4_0-q8_0.sh
python3 -m unittest tests/test_q4_0_q8_0.py -v
python3 bench/run-q4_0-q8_0.py --samples 15 --min-ms 15
```

Note: `build-ggml.sh` carries the Experiment 001A CMake metadata caveat (embedded short commit string detected from parent repo); source content is strictly pinned by `git archive` to `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`.
