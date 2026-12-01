# FORTHBrain — Experimental Research Preview

FORTHBrain is an **experimental, narrowly scoped Forth-centered neural inference and activation-research system** tested on Apple ARM64 macOS with a single reference model (`SmolLM2-135M-Instruct-Q4_0.gguf`).

> **Important status, erratum, and scope notices:**
> - Read the **[Scientific Erratum (Experiment 008B)](experiments/008b-review-remediation/scientific-erratum.md)**, **[Independent Review (Experiment 008A)](experiments/008a-independent-review/REPORT.md)**, **[Remediation Report (Experiment 008B)](experiments/008b-review-remediation/REPORT.md)**, and **[Revised Public Claim Matrix](experiments/008b-review-remediation/revised-claim-matrix.md)** before citing any experimental result.
> - **Not production-ready.** No security review, hostile-input audit, or cross-platform/multi-architecture compatibility testing has been performed.
> - **Experiment 008 claim scope:** Experiment 008 demonstrates a reproducible causal shift on a defined two-token choice-logit metric (`logit(" positive") - logit(" negative")`) in `SmolLM2-135M-Instruct-Q4_0.gguf` on the archived convenience prompt set. It does **not** establish validated semantic control, a dedicated sentiment neuron, or preserved general capability, and the original `all_5_criteria_met` preregistration claim is **withdrawn** because the stated Holm–Bonferroni correction was omitted (retrospective analysis is archived in [`experiments/008b-review-remediation/statistical-correction-results.json`](experiments/008b-review-remediation/statistical-correction-results.json)).

## Historical Experiment Archives (Immutable)

Experiments 001 through 008A are preserved unchanged as historical evidence:
001/001A (FP32 dot product), 002 (Q4_0 × Q8_0 dot product), 003 (single-threaded Q4_0 × Q8_0 GEMV), 003A (parallel CPU Q4_0 × Q8_0 GEMV), 004 (interactive numerical programmability), 005 (pure-Forth GGUF loading), 006 (real transformer block execution), 007 (30-layer `SmolLM2-135M` forward pass), 007A (Forth-authored ARM64 NEON+SDOT optimization), 007B (pure-Forth SmolLM2 BPE tokenization, sampling, and uncached generation), 007C (persistent FP32 KV caching), 007D (Forth-authored ARM64 NEON cached attention), 008 (behavioral activation discovery and held-out intervention — see [erratum](experiments/008b-review-remediation/scientific-erratum.md)), 008A (independent scientific and numerical review), and 008B (review remediation).

## Scoped Benchmark Summary & Qualifications

All archived timings are hardware-, model-, and workload-specific measurements collected on **Apple M3 Max (ARM64 macOS)** with **`SmolLM2-135M-Instruct-Q4_0.gguf`**. **FORTHBrain does not claim general `llama.cpp` performance parity.**

- **Isolated kernel vs. end-to-end:** Isolated GEMV/quantization benchmarks (Experiments 002–003A, 007A) report **logical byte throughput** (`bytes / time`), not hardware-counter measured DRAM/cache traffic.
- **Experiment 007D cached generation comparisons (`experiments/007d-native-attention/summary-results.csv`):**
  - The archived `chat_37p_16g` benchmark actually used a repeated prefix of `seq32_forth_apple_silicon` tokens (37 prompt tokens, 16 requested generated tokens), not the named chat prompt.
  - Worker counts and timing boundaries differ across engines: FORTHBrain's `forth_007d_lmh_4T` uses **4 workers on the LM head only** and measures **forward-call time only** (`cgen-decode-fwd-us`), whereas `llama_cached_1T` / `llama_cached_4T` run 1 or 4 workers across the full engine and include per-step argmax and loop overhead in `TOTAL_US - TTFT_US`.
  - On that specific `37p / 16g` workload (median of 15 samples):
    - `forth_007d_lmh_4T`: decode **`285.39 tok/s`**, end-to-end total **`171.165 ms`** (sequential cached prefill).
    - `llama_cached_1T`: decode **`328.38 tok/s`**, end-to-end total **`102.625 ms`** (batched prefill).
    - `llama_cached_4T`: decode **`598.30 tok/s`**, end-to-end total **`41.329 ms`** (batched prefill).
  - Historical 007D runs did not log actual emitted Forth token counts, and an untimed 4T-vs-4T replay of `5p / 64g` diverged between engines at token 35.
- **Experiment 007D C-vs-Forth attention microbenchmark limitation:** As confirmed in Experiment 008A (F05), the 007D C-vs-Forth attention microbenchmark compared synthetic buffers timed via Python `ctypes` against repeated real-activation buffers timed inside Gforth, and did not validate timed Forth buffers in `benchmark-buffer-validation.json`. Those microbenchmark ratios must **not** be cited as matched-buffer C-vs-Forth kernel comparisons.

## Reproducing on Apple ARM64 macOS

### 1. Required Host Dependencies (Not Hermetic)

Clean builds verify project source reproducibility using pre-installed host dependencies (no container/lockfile is bundled):
- **Platform:** Apple Silicon (ARM64) macOS (tested on macOS 27.2.1, Apple M3 Max).
- **Forth runtime:** Gforth 1.0.2 (`gforth`, `gforth-fast`, `gforth-itc`) with `libcc` support.
- **Build tools:** Apple Clang (Xcode toolchain), `objdump`, CMake, Make, Git.
- **Python stack:** Python 3 with NumPy (tested with Python 3.14.8, NumPy 2.5.3).

### 2. Download and Verify the Pinned Reference Model

Model weights are excluded from Git (`build/` is ignored). Download Bartowski's Q4_0 GGUF quantization of HuggingFaceTB's Apache-2.0 `SmolLM2-135M-Instruct` (pinned revision `09816acd5d99df7be770d85ea30822623dab342c`) and verify its SHA-256:

```sh
mkdir -p build/models
curl -L -o build/models/SmolLM2-135M-Instruct-Q4_0.gguf \
  "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf"
shasum -a 256 build/models/SmolLM2-135M-Instruct-Q4_0.gguf
# Expected: bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03
```

### 3. Build Pinned Reference Tools and Forth-Authored Native Libraries

All build scripts write exclusively into `build/` by default and **never overwrite** historical archives in `experiments/` (updating archived copies requires explicitly setting `FORTHBRAIN_UPDATE_ARCHIVES=1`).

```sh
# Optional: pass LLAMA_SOURCE=/path/to/local/llama.cpp to avoid network fetch.
# Builds pinned llama.cpp commit fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3
# (libggml-cpu.dylib, libllama.dylib, build/llama-capture-{model,block,tok-gen})
# plus all Forth-authored ARM64 libraries in build/.
sh bench/build-all.sh
```

To build only the pinned `llama.cpp` reference libraries and capture tools:

```sh
LLAMA_SOURCE=/path/to/local/llama.cpp sh bench/build-reference-llama.sh
```

### 4. Run Correctness and Regression Tests

Use an isolated `XDG_CACHE_HOME` for Gforth's `libcc` ABI wrapper cache and `OPENBLAS_NUM_THREADS=1` for deterministic NumPy oracles. Tests write fresh JSON reports under `build/test-reports/` by default without modifying `experiments/`.

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

# Core remediation, Q8_1 boundary contract, and fully portable selector tests
python3 -m unittest -v tests.test_remediation_008b

# KV cache correctness (including exact bit-for-bit portable oracle check) & lifecycle
python3 -m unittest -v tests.test_kv_cache

# Quantized kernels, activation quantizers, native attention, interactive replacement, activation probe
python3 -m unittest -v tests.test_opt_007a tests.test_attn_007d tests.test_interactive_gemv tests.test_act_probe
```

### 5. Execution Mode Selectors & Q8_1 Numerical Contract

- **Full-stack selectors** (defined in `src/kv-cache-native.fs`; automatically invalidate active KV caches until `kv-reset` or `kv-rebuild`):
  - `forthbrain-use-portable`: activates every portable Forth numerical implementation (`matvec-q4-q8`, `op-matvec-q4_1`, `op-matvec-q8_0`, `op-quant-q8_0`, `op-quant-q8_1`, `op-attn-cached`, `op-attn`, `op-rmsnorm`, `op-rope`, `op-silu-mul`, `op-transformer-block`, `op-transformer-block-cached`, `op-lm-head`).
  - `forthbrain-use-native`: activates the default Forth-authored ARM64 native model kernels and NEON cached attention (`neon-stages`).
  - `forthbrain-ops-info`: prints current bindings for all deferred numerical operations.
- **Narrower selectors** (`model-use-portable`, `model-use-native`, `attn-use-portable`, `attn-use-neon-stages`, `attn-use-neon-gqa3`) remain available and do not overwrite unrelated user-defined deferred words.
- **Q8_1 representability contract:** Both portable (`quantize-f32>q8_1-scalar`) and native ARM64 NEON (`quantize-f32>q8_1-forth-neon`) preserve exact GGML stored-`s` arithmetic on all representable blocks and explicitly reject non-finite inputs (`NaN`/`±Inf`, status `1`), `fp16(d)` overflow (status `2`), and `fp16(s)` overflow (status `3`) rather than emitting `+Inf`/`NaN` silently. See [`experiments/008b-review-remediation/q8_1-boundary-contract.md`](experiments/008b-review-remediation/q8_1-boundary-contract.md).

### 6. Text Generation & Activation Intervention Demos

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"

# Cached text generation CLI (SmolLM2-135M)
FB_PROMPT="What is the capital of France?" FB_MODE="chat" FB_CACHED="1" FB_MAX_NEW="24" \
  gforth-fast examples/generate-cli.fs

# Interactive single-session activation observation, sweep, and bit-exact restoration demo
gforth-fast examples/activation-research-demo.fs

# Interactive numerical operation replacement REPL demo
gforth-fast examples/repl-demo.fs
```

## Licensing, Attribution, and Provenance

See **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)** for the full component inventory, upstream licenses, attribution details, and unresolved distribution questions:
- FORTHBrain source is MIT-licensed (`LICENSE`).
- Gforth 1.0.2 is a separately installed GNU GPL-3.0-or-later runtime (consult upstream Gforth image-licensing guidance before saving or shipping images).
- Pinned `llama.cpp` / GGML (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) is MIT-licensed and used strictly as an independent reference.
- `SmolLM2-135M-Instruct-Q4_0.gguf` is Apache-2.0 (base model by HuggingFaceTB; Q4_0 GGUF quantization by Bartowski at revision `09816acd5d99df7be770d85ea30822623dab342c`).
- Technical verification does **not** constitute legal or licensing clearance for any packaged distribution.
