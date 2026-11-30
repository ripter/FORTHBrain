# Isolated GGML CPU reference

Run `sh experiments/001a-validation/build-ggml.sh` from repository root. The script archives llama.cpp commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` into ignored `build/pinned-ggml-source/` and performs a separate Release Unix-Makefiles build in `build/pinned-llama-build/`. It does **not** edit the existing `/Users/<user>/dev/llama.cpp` checkout or its build. Apple Clang 21, CMake 4.4.3 and system Make are existing dependencies. No Ninja installation.

Options: `GGML_NATIVE=ON`, `GGML_METAL=OFF`, `GGML_BLAS=OFF`, `GGML_CCACHE=OFF`, `BUILD_SHARED_LIBS=ON`, tests/examples off. The compiled CPU target still defines `GGML_USE_ACCELERATE` for other code paths on Apple Silicon, but the directly invoked `ggml_vec_dot_f32` is not BLAS or GPU in either comparison. `ggml-provenance.json` records the exact `vec.cpp` compiler invocation and dylib SHA256 (`7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`); the pre-existing binary differs (`75e560fb10886052692c1b02a0a9d6bde3a95b90438e14b55719354c7655aa5f`). `pinned-ggml-disassembly.txt` verifies NEON `fmla.4s`.

The first attempt configured the nested `ggml/` directory after archiving only `ggml` and `cmake`; that failed because this revision's standalone CMake expects absent `ggml/tests`, `ggml/examples`, and `ggml.pc.in`. Archiving the entire pinned tree and configuring the repository root succeeded. A second attempt reused the failed CMake cache with a changed source directory and failed; the final build uses a separate build path. These failures did not change the installed llama.cpp tree.

**Metadata caveat:** because the archived source lives beneath the FORTHBrain Git repository, GGML's CMake reported embedded commit `9cb4dae` from its parent, rather than the pinned llama.cpp revision. This is a build-info detection artifact; the *source archive input* is explicitly pinned by `git archive` to the full hash above. Do not identify the source from that embedded short commit. For stronger isolation of the embedded version string, build the archive outside a parent Git tree or pass a version override in a future experiment.

Revalidate and repeat:

```sh
GGML_CPU_LIB="$PWD/build/pinned-llama-build/bin/libggml-cpu.dylib" \
  python3 experiments/001a-validation/validate.py --ggml-only --stem pinned-
GGML_CPU_LIB="$PWD/build/pinned-llama-build/bin/libggml-cpu.dylib" \
  python3 experiments/001a-validation/reproduce.py --pinned-only
python3 experiments/001a-validation/compare.py
```

These commands write only under `experiments/001a-validation/`. The pinned binary passed all 40,597 benchmark input pairs under the stated thresholds, and its raw timing and contemporaneous competitor measurements are archived separately.
