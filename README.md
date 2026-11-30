# FORTHBrain — the programmable neural computer

An experimental, Forth-centered research project. Only Experiment 001 (FP32-input dot product) exists. This is not an inference engine.

## Reproduce on ARM64 macOS

Requires Gforth 1.0.2 (`gforth`, `gforth-fast`, `gforth-itc`), Apple Clang/objdump, Python 3 and NumPy (observed 2.5.3). No packages were installed for this experiment. The locally built GGML CPU library is optional; set `GGML_CPU_LIB` to its path. Run from the repository root:

```sh
sh bench/build.sh
python3 -m unittest discover -s tests -v
python3 bench/run.py --native --samples 15 --min-ms 15
python3 bench/run.py --forth --samples 15
```

`bench/run.py` appends to CSVs; remove only previously generated CSVs when intentionally starting a new run. The `--forth` pass includes the optional native binding for `gforth` and `gforth-fast`; it uses `FORTHBRAIN_LIBDIR` internally. To probe manually: `FORTHBRAIN_LIBDIR="$PWD/build" gforth -e 'include src/arm64/bind.fs bye'`. Tests write `correctness-results.json` independently. Compiled files go in ignored `build/`. See [methodology](experiments/001-dot-product/methodology.md) and [report](experiments/001-dot-product/REPORT.md). Do not treat FP64 Gforth baseline timing as a matched numerical-mode comparison to FP32 SIMD.

Source is MIT (see LICENSE); installed Gforth is GPL-licensed and remains a separate runtime, while the independently referenced GGML library has its own license. No GGML code is copied into the Forth kernels.
