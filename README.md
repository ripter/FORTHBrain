# FORTHBrain — the programmable neural computer

An experimental, Forth-centered research project. Experiments 001/001A (FP32 dot product), 002 (Q4_0 × Q8_0 quantized dot product), 003 (single-threaded Q4_0 × Q8_0 GEMV), 003A (parallel CPU Q4_0 × Q8_0 GEMV), 004 (interactive numerical programmability), 005 (pure-Forth GGUF loading and real tensor execution), 006 (complete real transformer block execution), 007 (complete 30-layer `SmolLM2-135M-Instruct-Q4_0.gguf` model forward pass), 007A (Forth-authored ARM64 NEON+SDOT optimization), 007B (pure-Forth SmolLM2 BPE tokenization, sampling, and uncached generation), 007C (persistent FP32 KV caching), 007D (Forth-authored ARM64 NEON cached attention delivering `285–306 tok/s` decode), and 008 (first behavioral activation discovery and held-out causal intervention study conducted using FORTHBrain) are archived.

## Reproduce on ARM64 macOS

Requires Gforth 1.0.2 (`gforth`, `gforth-fast`, `gforth-itc`), Apple Clang/objdump, Python 3 and NumPy (observed 2.5.3). No packages were installed. The locally built pinned GGML CPU library (`build/pinned-llama-build/bin/libggml-cpu.dylib`, commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) is reproducible via `sh experiments/001a-validation/build-ggml.sh`.

### Experiment 008 — Behavioral Activation Discovery and Intervention

Ensure Experiment 007A and 007D native libraries (`sh bench/build-opt-007a.sh && sh bench/build-attn-007d.sh`) are built, then run from the repository root:

```sh
python3 -m unittest tests/test_act_probe.py -v
python3 bench/run-activation-research.py
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/activation-research-demo.fs
```

See [research protocol](experiments/008-activation-research/research-protocol.md), [intervention contract](experiments/008-activation-research/intervention-contract.md), [intervention config](experiments/008-activation-research/intervention-config.json), [held-out results](experiments/008-activation-research/held-out-results.json), [REPL transcript](experiments/008-activation-research/repl-transcript.txt), and [report](experiments/008-activation-research/REPORT.md).

### Experiment 007D — Native Cached Attention Optimization

Build the Forth-authored ARM64 NEON cached attention library (`libforth_attn_cached.dylib`) and independent C competitor once, then run from the repository root:

```sh
sh bench/build-attn-007d.sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/attn-repl-demo.fs
python3 -m unittest tests/test_attn_007d.py -v
python3 bench/run-attn-007d-bench.py --samples 15
```

See [attention contract](experiments/007d-native-attention/attention-contract.md), [methodology](experiments/007d-native-attention/methodology.md), [context scaling](experiments/007d-native-attention/context-scaling-results.csv), [REPL transcript](experiments/007d-native-attention/repl-transcript.txt), and [report](experiments/007d-native-attention/REPORT.md).

### Experiment 007C — Persistent KV Caching and Incremental Generation

Ensure Experiment 007A native libraries (`sh bench/build-opt-007a.sh`) and independent pinned `llama.cpp` reference tools (`build/llama-capture-model`, `build/llama-capture-tok-gen`) are built, then run from the repository root:

```sh
FORTHBRAIN_LIBDIR="$PWD/build" FB_PROMPT="What is the capital of France?" \
  FB_MODE="chat" FB_CACHED="1" FB_MAX_NEW="24" gforth-fast examples/generate-cli.fs
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/kv-cache-repl-demo.fs
python3 -m unittest tests/test_kv_cache.py -v
python3 bench/run-kv-bench.py --samples 15
```

See [KV cache contract](experiments/007c-kv-cache/kv-cache-contract.md), [cache layout](experiments/007c-kv-cache/cache-layout.md), [cache validity policy](experiments/007c-kv-cache/cache-validity-policy.md), [REPL transcript](experiments/007c-kv-cache/repl-transcript.txt), and [report](experiments/007c-kv-cache/REPORT.md).

### Experiment 007B — First Autoregressive Text Generation (Uncached)

Ensure Experiment 007A native libraries (`sh bench/build-opt-007a.sh`) and the independent pinned `llama.cpp` tokenizer/generation reference (`build/llama-capture-tok-gen`, compiled from `reference/llama-capture-tok-gen.c`) are built, then run from the repository root:

```sh
FORTHBRAIN_LIBDIR="$PWD/build" FB_PROMPT="What is the capital of France?" \
  FB_MODE="chat" FB_MAX_NEW="24" gforth-fast examples/generate-cli.fs
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/gen-repl-demo.fs
python3 -m unittest tests/test_text_generation.py -v
python3 bench/run-gen-bench.py --samples 15
```

See [tokenizer contract](experiments/007b-text-generation/tokenizer-contract.md), [sampling contract](experiments/007b-text-generation/sampling-contract.md), [generation contract](experiments/007b-text-generation/generation-contract.md), [generation examples](experiments/007b-text-generation/generation-examples.md), [REPL transcript](experiments/007b-text-generation/repl-transcript.txt), and [report](experiments/007b-text-generation/REPORT.md).

### Experiment 007A — Complete-Model Numerical Optimization

Build the Forth-authored Experiment 007A ARM64 NEON+SDOT libraries (`libforth_q8_0.dylib`, `libforth_q4_1.dylib`, `libforth_quantize.dylib`) and independent C/GGML competitors once, then run from the repository root:

```sh
sh bench/build-opt-007a.sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/model-opt-repl-demo.fs
python3 -m unittest tests/test_opt_007a.py -v
python3 bench/run-opt-007a-bench.py --samples 15
```

See [methodology](experiments/007a-model-optimization/methodology.md), [Q8_0 contract](experiments/007a-model-optimization/q8_0-kernel-contract.md), [Q4_1 contract](experiments/007a-model-optimization/q4_1-kernel-contract.md), [quantization contract](experiments/007a-model-optimization/quantization-contract.md), [REPL transcript](experiments/007a-model-optimization/repl-transcript.txt), and [report](experiments/007a-model-optimization/REPORT.md).

### Experiment 007 — First Complete Model Forward Pass (`SmolLM2-135M`)

Ensure `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`, native Forth GEMV libraries, and the independent pinned `llama.cpp` model capture binary (`build/llama-capture-model`, compiled from `reference/llama-capture-model.c` against `build/pinned-llama-build/bin/libllama.dylib`) are built, then run from the repository root:

```sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/next-token-demo.fs
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/model-repl-demo.fs
python3 -m unittest tests/test_model_forward.py -v
python3 bench/run-model-bench.py --samples 15
```

See [model architecture](experiments/007-model-forward/model-architecture.md), [model operation contract](experiments/007-model-forward/model-operation-contract.md), [reference methodology](experiments/007-model-forward/reference-methodology.md), [REPL transcript](experiments/007-model-forward/repl-transcript.txt), and [report](experiments/007-model-forward/REPORT.md).

### Experiment 006 — Real Transformer Block Execution

Ensure `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`, native Forth GEMV libraries, and the independent pinned `llama.cpp` capture binary (`build/llama-capture-block`, compiled from `reference/llama-capture-block.c` against `build/pinned-llama-build/bin/libllama.dylib`) are built, then run from the repository root:

```sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/block-repl-demo.fs
python3 -m unittest tests/test_transformer_block.py -v
python3 bench/run-block-bench.py --samples 15
```

See [architecture](experiments/006-transformer-block/architecture.md), [operation contracts](experiments/006-transformer-block/operation-contracts.md), [reference methodology](experiments/006-transformer-block/reference-methodology.md), [REPL transcript](experiments/006-transformer-block/repl-transcript.txt), and [report](experiments/006-transformer-block/REPORT.md).

### Experiment 005 — GGUF Loading and Real Tensor Execution

Model weights are kept out of Git (`build/` is ignored). To reproduce real-model tests, download Apache-2.0 `SmolLM2-135M-Instruct-Q4_0.gguf` (`87.6 MiB`, SHA256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`) into `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`, ensure native libraries are built (`sh bench/build-q4_0-q8_0.sh && sh bench/build-gemv-q4_0-q8_0.sh && sh bench/build-parallel-gemv.sh`), then run:

```sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/brain-repl-demo.fs
python3 -m unittest tests/test_gguf_loader.py -v
python3 bench/run-gguf-bench.py --samples 15
```

See [GGUF format](experiments/005-gguf-loading/gguf-format.md), [Brain interface](experiments/005-gguf-loading/brain-interface.md), [memory mapping](experiments/005-gguf-loading/memory-mapping.md), [REPL transcript](experiments/005-gguf-loading/repl-transcript.txt), and [report](experiments/005-gguf-loading/REPORT.md).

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
