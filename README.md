# FORTHBrain — the programmable neural computer

An experimental, Forth-centered research project. Experiments 001/001A (FP32 dot product), 002 (Q4_0 × Q8_0 quantized dot product), 003 (single-threaded Q4_0 × Q8_0 GEMV), 003A (parallel CPU Q4_0 × Q8_0 GEMV), and 004 (interactive numerical programmability) are archived. This is not an inference engine.

## Reproduce on ARM64 macOS

Requires Gforth 1.0.2 (`gforth`, `gforth-fast`, `gforth-itc`), Apple Clang/objdump, Python 3 and NumPy (observed 2.5.3). No packages were installed. The locally built pinned GGML CPU library (`build/pinned-llama-build/bin/libggml-cpu.dylib`, commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) is reproducible via `sh experiments/001a-validation/build-ggml.sh`.

### Experiment 004 — Interactive Numerical Programmability

Build the Forth-authored native GEMV libraries once (`sh bench/build-q4_0-q8_0.sh && sh bench/build-gemv-q4_0-q8_0.sh`), then run from the repository root:

```sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/repl-demo.fs
python3 -m unittest tests/test_interactive_gemv.py -v
python3 bench/run-interactive-gemv.py --samples 15 --min-ms 15
```

See [operation contract](experiments/004-interactive-programmability/operation-contract.md), [concurrency safety](experiments/004-interactive-programmability/concurrency-safety.md), [REPL transcript](experiments/004-interactive-programmability/repl-transcript.txt), and [report](experiments/004-interactive-programmability/REPORT.md).

### Experiment 003A — Parallel CPU Q4_0 × Q8_0 GEMV

Run from the repository root:

```sh
sh bench/build-parallel-gemv.sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast probes/probe-gforth-concurrency.fs
python3 -m unittest tests/test_parallel_gemv.py -v
python3 bench/run-parallel-gemv.py --samples 15 --min-ms 12
```

See [concurrency model](experiments/003a-parallel-gemv/concurrency-model.md), [methodology](experiments/003a-parallel-gemv/methodology.md), and [report](experiments/003a-parallel-gemv/REPORT.md).

### Experiment 003 — Q4_0 × Q8_0 Quantized Matrix-Vector Multiplication

Run from the repository root:

```sh
sh bench/build-gemv-q4_0-q8_0.sh
python3 -m unittest tests/test_gemv_q4_0_q8_0.py -v
python3 bench/run-gemv-q4_0-q8_0.py --samples 15 --min-ms 15
```

See [matrix layout](experiments/003-matrix-vector/matrix-layout.md), [methodology](experiments/003-matrix-vector/methodology.md), and [report](experiments/003-matrix-vector/REPORT.md).

### Experiment 002 — Q4_0 × Q8_0 Quantized Dot Product

Run from the repository root:

```sh
sh bench/build-q4_0-q8_0.sh
python3 -m unittest tests/test_q4_0_q8_0.py -v
python3 bench/run-q4_0-q8_0.py --samples 15 --min-ms 15
```

See [block format](experiments/002-quantized-dot-product/block-format.md), [methodology](experiments/002-quantized-dot-product/methodology.md), and [report](experiments/002-quantized-dot-product/REPORT.md).

### Experiment 001 — FP32 Dot Product

Set `GGML_CPU_LIB` if referencing an external GGML CPU build. Run from the repository root:

```sh
sh bench/build.sh
python3 -m unittest discover -s tests -v
python3 bench/run.py --native --samples 15 --min-ms 15
python3 bench/run.py --forth --samples 15
```

`bench/run.py` appends to CSVs; remove only previously generated CSVs when intentionally starting a new run. The `--forth` pass includes the optional native binding for `gforth` and `gforth-fast`; it uses `FORTHBRAIN_LIBDIR` internally. To probe manually: `FORTHBRAIN_LIBDIR="$PWD/build" gforth -e 'include src/arm64/bind.fs bye'`. Tests write `correctness-results.json` independently. Compiled files go in ignored `build/`. See [methodology](experiments/001-dot-product/methodology.md) and [report](experiments/001-dot-product/REPORT.md). Do not treat FP64 Gforth baseline timing as a matched numerical-mode comparison to FP32 SIMD.

Source is MIT (see LICENSE); installed Gforth is GPL-licensed and remains a separate runtime, while the independently referenced GGML library has its own license. No GGML code is copied into the Forth kernels.
