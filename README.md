# FORTHBrain — Experimental Research Preview

FORTHBrain is an **experimental, narrowly scoped Forth-centered neural inference and activation-research system** tested on Apple ARM64 macOS with two reference Brains: `SmolLM2-135M-Instruct-Q4_0.gguf` (dense Llama) and the Qwen3.5-0.8B text trunk (`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`).

> **Important status, erratum, and scope notices:**
> - Read the **[Reporting Erratum (Experiment 008D)](experiments/008d-release-blocker-closure/reporting-erratum.md)**, **[Scientific Erratum (Experiment 008B)](experiments/008b-review-remediation/scientific-erratum.md)**, **[Independent Review (Experiment 008A)](experiments/008a-independent-review/REPORT.md)**, **[Independent Verification (Experiment 008C)](experiments/008c-remediation-verification/REPORT.md)**, **[Release Blocker Closure Report (Experiment 008D)](experiments/008d-release-blocker-closure/REPORT.md)**, and **[Revised Public Claim Matrix](experiments/008b-review-remediation/revised-claim-matrix.md)** before citing any experimental result.
> - **Not production-ready.** No security review, hostile-input audit, or cross-platform/multi-architecture compatibility testing has been performed.
> - **Experiment 008 claim scope:** Experiment 008 demonstrates a reproducible causal shift on a defined two-token choice-logit metric (`logit(" positive") - logit(" negative")`) in `SmolLM2-135M-Instruct-Q4_0.gguf` on the archived convenience prompt set (including similar shifts on neutral prompts within the tested sentiment-classification task frame). It does **not** establish validated semantic control, a dedicated sentiment neuron, or preserved general capability, and the original `all_5_criteria_met` preregistration claim is **withdrawn** (the active runner `bench/run-activation-research.py` no longer emits `all_5_criteria_met` and explicitly marks unevaluated statistical criteria). Retrospective Holm–Bonferroni analysis is archived in [`experiments/008b-review-remediation/statistical-correction-results.json`](experiments/008b-review-remediation/statistical-correction-results.json) (corrected human-readable t-test values in [`experiments/008d-release-blocker-closure/reporting-erratum.md`](experiments/008d-release-blocker-closure/reporting-erratum.md)).

## Historical Experiment Archives (Immutable)

Experiments 001 through 008C are preserved unchanged as historical evidence:
001/001A (FP32 dot product), 002 (Q4_0 × Q8_0 dot product), 003 (single-threaded Q4_0 × Q8_0 GEMV), 003A (parallel CPU Q4_0 × Q8_0 GEMV), 004 (interactive numerical programmability), 005 (pure-Forth GGUF loading), 006 (real transformer block execution), 007 (30-layer `SmolLM2-135M` forward pass), 007A (Forth-authored ARM64 NEON+SDOT optimization), 007B (pure-Forth SmolLM2 BPE tokenization, sampling, and uncached generation), 007C (persistent FP32 KV caching), 007D (Forth-authored ARM64 NEON cached attention), 008 (behavioral activation discovery and held-out intervention — see [008B](experiments/008b-review-remediation/scientific-erratum.md) and [008D](experiments/008d-release-blocker-closure/reporting-erratum.md) errata), 008A (independent scientific and numerical review), 008B (review remediation), 008C (independent remediation verification), and 008D (targeted release blocker closure).

> **Archive safety note:** All active build scripts (`bench/build*.sh`), benchmark/research runners (`bench/run*.py`), and test suites (`tests/test_*.py`) default to writing outputs under ignored `build/` (`bench/output_paths.py`) and never modify `experiments/` unless `FORTHBRAIN_UPDATE_ARCHIVES=1` is explicitly set. Historical scripts stored *inside* `experiments/` (e.g., `experiments/008b-review-remediation/statistical-correction.py`, `experiments/001a-validation/*.py`) are preserved verbatim and write into their own archive directories; run them only in a disposable export.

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

## Experiment 009G.3 — Qwen3.5-0.8B Generation and CLI

The complete Qwen3.5-0.8B text trunk is now registered as the
`qwen35-0.8b` architecture package and is usable through the existing public
engine and CLI. Greedy generation and teacher-forced logits were compared with
pinned llama.cpp (`fe14cad5`) on identical token buffers. A six-token chat
completion matches llama.cpp token-for-token (`Hello! How can I help`), and the
first five teacher-forced positions meet the 009G.2 complete-model bounds. Longer
contexts expose the pre-existing Q8_0 activation-quantization sensitivity; the
relative logit bound and top-1 selection still hold, as documented in the
experiment report.

```sh
export XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
gforth cli.fs
# fb> /load qwen35-0.8b
# fb> /max-tokens 4
# fb> /temperature 0
# fb> Hi
```

`/load smollm2` keeps the existing SmolLM2 path. The Qwen reference file is not
committed; set `FORTHBRAIN_QWEN35_08B` or use `/load PATH`. The supported model is:

```text
/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
1,186,443,520 bytes
sha256 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
```

`gforth-fast cli.fs` is substantially faster than `gforth cli.fs`; portable Qwen
execution still costs seconds per generated token. See
[`experiments/009g3-qwen-generation-cli/REPORT.md`](experiments/009g3-qwen-generation-cli/REPORT.md).

## Experiment 009F — Qwen35 Gated DeltaNet Recurrent Blocks

The linear-attention blocks of the qwen35 hybrid architecture now execute in portable
Forth: qkv/gate projections, causal depthwise convolution with explicit history, L2
normalization, decay and update gates, the delta-rule recurrent state update, gated
RMSNorm, output projection, residuals and dense FFN, with persistent convolution and
per-head recurrent state. See [`src/qwen35-recurrent.fs`](src/qwen35-recurrent.fs)
and [`experiments/009f-qwen-gated-deltanet/REPORT.md`](experiments/009f-qwen-gated-deltanet/REPORT.md).

```sh
python3 -m unittest -v tests.test_qwen_recurrent_009f
```

The recurrent blocks are composed into complete text-trunk generation by Experiment
009G.3, which registers the validated `qwen35-0.8b` package.

## Experiment 009E — Qwen35 Full-Attention Blocks

The conventional full-attention block of the qwen35 hybrid architecture executes in
portable Forth: Q+gate projection with per-head interleaving, per-head Q/K RMSNorm,
text-only NEOpE, causal GQA (8/2 heads), sigmoid attention gating, dense SwiGLU FFN,
residuals and persistent FP32 KV state. See
[`src/qwen35-block.fs`](src/qwen35-block.fs),
[`architectures/qwen35/arch.fs`](architectures/qwen35/arch.fs) and
[`experiments/009e-qwen-full-attention/REPORT.md`](experiments/009e-qwen-full-attention/REPORT.md).

```sh
python3 -m unittest -v tests.test_qwen_full_attention_009e
```

The gated delta-net recurrent layers and complete model composition were added by
Experiments 009F and 009G.2; Experiment 009G.3 registers the validated 0.8B package.

## Experiment 009D — Qwen35 Numerical and Text-Processing Foundations

Portable BF16 operations live in [`src/bf16.fs`](src/bf16.fs): decode, RN-even
encode, row decode, BF16 × F32 dot, and BF16 × F32 GEMV. Qwen35 tokenization is
selected from GGUF metadata and loaded on demand from
[`src/tokenizer-qwen35.fs`](src/tokenizer-qwen35.fs). Reusable text-only Qwen chat
serialization is in [`src/qwen-chat.fs`](src/qwen-chat.fs).

```sh
python3 -m unittest -v tests.test_qwen_foundations_009d
```

The target 27B model is still not executed. See
[`experiments/009d-qwen-foundations/REPORT.md`](experiments/009d-qwen-foundations/REPORT.md),
[`experiments/009d-qwen-foundations/bf16-contract.md`](experiments/009d-qwen-foundations/bf16-contract.md),
[`experiments/009d-qwen-foundations/tokenizer-contract.md`](experiments/009d-qwen-foundations/tokenizer-contract.md),
and [`experiments/009d-qwen-foundations/architecture-implementation-plan.md`](experiments/009d-qwen-foundations/architecture-implementation-plan.md).

## Experiment 009C — Modular Brain Architectures

Model implementations are now selectively loadable architecture packages. The
public engine loads `src/architectures.fs` and the architecture-neutral generation
loop, but no Llama model code until `arch-select` matches the open GGUF. SmolLM2
remains the reference package under `architectures/smollm2/`. A non-production
fixture under `architectures/fixture/` demonstrates registration and dispatch.

```sh
python3 -m unittest -v tests.test_model_architectures_009c
python3 -m unittest -v tests.test_public_engine_009b
```

The real local Qwen3.8-27B `qwen35` GGUF matches the `qwen35` architecture name but is
rejected before allocation because only the validated Qwen3.5-0.8B configuration is
registered (24 trunk layers, width 1024, vocabulary 248320). See
[`experiments/009c-model-architectures/REPORT.md`](experiments/009c-model-architectures/REPORT.md),
[`experiments/009c-model-architectures/architecture-contract.md`](experiments/009c-model-architectures/architecture-contract.md),
and [`docs/architectures.md`](docs/architectures.md).

## Experiment 009B — Public Engine and Standalone CLI

The public engine entry point is [`forthbrain.fs`](forthbrain.fs). Applications
load it without terminal, keyboard, HTTP, or CLI code. The optional standalone
CLI is [`cli.fs`](cli.fs), implemented under [`tools/cli/`](tools/cli/).

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"   # optional: the CLI auto-detects build/ native libraries
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

gforth cli.fs          # /help, /load, then chat; /forth for live Forth, chat-resume to return
gforth examples/embed-engine.fs   # noninteractive engine embedding, no CLI
python3 -m unittest -v tests.test_public_engine_009b
```

The CLI starts without a Brain. `/load smollm2` and `/load qwen35-0.8b` load the named
reference Brains (`/brains` lists their local paths); `/load PATH` accepts any
supported GGUF. It supports multi-turn chat, capability-gated `/thinking on|off`
(Qwen3.5-0.8B only), sampling/context commands, examination of active operations, a
live Forth evaluator, and clean unload/reload. When `build/`
contains the native libraries, the CLI selects them automatically; otherwise it
falls back to portable execution and prints a warning, because portable generation
is much slower. Set `FORTHBRAIN_PORTABLE_CORE=1` to force portable mode. On a
terminal, `/load` and `/info` color-code the active execution path (green for
native/NEON, yellow for portable/CPU). The engine can also run portable without
Apple numerical libraries. See
[`experiments/009b-public-engine-cli/REPORT.md`](experiments/009b-public-engine-cli/REPORT.md)
and [`experiments/009b-public-engine-cli/public-engine-contract.md`](experiments/009b-public-engine-cli/public-engine-contract.md).

> **Gforth/libcc startup note:** the CLI runs a best-effort preflight that links
> Gforth's installed `libcc` base libraries into its cache so the usual
> `libgfmmap` cache-lookup notice does not appear. If Gforth prints a `dlopen`
> notice before the CLI starts, it comes from Gforth's `libcc` cache, not
> FORTHBrain, and does not indicate a failed model load. Setting
> `XDG_CACHE_HOME` to a writable project cache as shown above is recommended.

## Experiment 009A.1 — Backend-Independent Neural Execution

The neural execution core now loads portable contract implementations by default
and does **not** require Apple ARM64 numerical libraries. Native execution remains
available as an optional backend/selector. An isolated tree with copied source,
the reference model, and Gforth—but no `build/*.dylib` or `libforth*`—completes
portable tokenization, 30-block inference, FP32 KV caching, incremental decode,
sampling, activation observation/intervention, and baseline restoration, matching
the Python oracle with `max_abs_error = 0.0`.

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

python3 -m unittest -v tests.test_backend_independent_009a1
FORTHBRAIN_PORTABLE_CORE=1 gforth-fast tests/portable-complete.fs
FORTHBRAIN_PORTABLE_CORE=1 FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast tests/backend-switch-009a1.fs
gforth-fast tests/native-inference-009a1.fs
```

Experiment 009's negative optimization result is preserved unchanged. Details:
[`experiments/009a1-backend-independent-core/REPORT.md`](experiments/009a1-backend-independent-core/REPORT.md).

## Experiment 009A — Modular Hardware Backends

Experiment 009A adds a lightweight Forth backend catalog and candidate registry
(`src/backends.fs`). Package metadata is discovered without executing package
source; compatibility is checked before loading; only explicitly selected or
compatible built-in packages are loaded; registration does not activate an
operation. The Experiment 009 autotuner now imports candidates from this registry
instead of hardcoding every implementation.

The architecture supports independently supplied packages such as
`examples/backends/example-q4-rowloop/`, and rejects an incompatible example
without executing its entry point. Portable operations can run with no native
libraries, and inference works without loading `src/autotune.fs`.

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

python3 -m unittest -v tests.test_backend_modularity
python3 -m unittest -v tests.test_autotune
gforth-fast examples/backend-modularity-demo.fs
gforth-fast tests/backend-portable-only.fs     # no FORTHBRAIN_LIBDIR needed
gforth-fast tests/backend-no-autotune.fs
```

Contributor guide: [`docs/backends.md`](docs/backends.md). Experiment evidence:
[`experiments/009a-backend-modularity/REPORT.md`](experiments/009a-backend-modularity/REPORT.md).
The Experiment 009 negative optimization result is preserved unchanged.

## Experiment 009 — Hardware/Model-Specific Autotuning

Experiment 009 adds a small Forth-authored autotuner (`src/autotune.fs`) that
identifies the current Apple ARM64 host and loaded GGUF Brain, validates a bounded
set of existing GEMV and cached-attention candidates against portable references,
benchmarks representative Brain workloads, applies a selected configuration through
the existing DEFER boundaries, and persists a versioned non-executable profile.

The measured result on this host/model is **negative**: the autotuned profile was
about **15% slower** than the static native default on an independent cached
prefill/decode workload (88.4 ms vs 76.9 ms total), despite faster isolated
kernels. Tuning cost was about 1.02 s and profile load about 1.3 ms. Details:
[`experiments/009-autotuning/REPORT.md`](experiments/009-autotuning/REPORT.md).

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

# Focused autotuning acceptance tests (profile rejections, bad-candidate gate,
# cache invalidation, user-binding preservation, portable/generation checks)
python3 -m unittest -v tests.test_autotune

# Runnable demonstration: inspect, tune, apply, generate, save, restore, reload
gforth-fast examples/autotune-demo.fs

# Independent A/B/C/D evaluation (writes stdout; evidence is archived)
gforth-fast bench/autotune-evaluate.fs
```

Generated profiles, raw benchmark rows, and logs default to `build/autotune/`.
Historical archives under `experiments/` remain immutable unless
`FORTHBRAIN_UPDATE_ARCHIVES=1` is explicitly set.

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

The Qwen3.5-0.8B reference Brain is supplied separately (it is not downloaded by
this repository and is not committed):

```text
/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
1,186,443,520 bytes
sha256 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
```

Point `FORTHBRAIN_QWEN35_08B` at that file for the `/load qwen35-0.8b` alias, or pass
the path to `/load`. The Qwen3.8-27B GGUF is inspected only to verify fail-closed
rejection and is never executed.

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

# Focused release-blocker acceptance suite (F10, F02, F03, F09)
python3 -m unittest -v tests.test_release_blockers_008d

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
  - `forthbrain-use-native`: activates the default Forth-authored ARM64 native model kernels (`model-use-native`) and NEON cached attention (`attn-use-neon-stages`) while leaving unrelated custom deferred bindings intact.
  - `forthbrain-ops-info`: prints current bindings for all deferred numerical operations.
- **Narrower selectors** (`model-use-portable`, `model-use-native`, `attn-use-portable`, `attn-use-neon-stages`, `attn-use-neon-gqa3`) remain available and do not overwrite unrelated user-defined deferred words.
- **Q8_1 representability contract:** Both portable (`quantize-f32>q8_1-scalar`) and native ARM64 NEON (`quantize-f32>q8_1-forth-neon`) enforce identical behavior:
  - **Exact GGML byte-equivalence domain:** finite FP32 blocks with either `amax == 0` or `amax >= 3.732195461e-37` (`0x02fe0004`, so `1.0f / (amax / 127.0f)` is finite in FP32) and finite `fp16(d)` and `fp16(s)` match pinned ARM64 GGML `quantize_row_q8_1` bit-for-bit.
  - **Ultra-tiny reciprocal-overflow underflow regime (`0 < amax <= 3.732195236e-37`):** `fp16(d)` and `fp16(s)` both underflow to `0`; both Forth implementations emit the canonical zero block (`d=0x0000`, `s=0x0000`, `qs=0`) without intermediate `Inf`/`NaN`, yielding identical `0.0` decoded values and `0.0` downstream Q4_1 dot products (whereas pinned GGML ARM64 produces unclamped `qs=-1, s=0x8000` for `+1e-37`).
  - **Rejected domain:** non-finite inputs (`NaN`/`±Inf`, status `1`), `fp16(d)` overflow (status `2`), and `fp16(s)` overflow (status `3`) are rejected fail-fast rather than emitting `+Inf`/`NaN` silently.
  - See [`experiments/008b-review-remediation/q8_1-boundary-contract.md`](experiments/008b-review-remediation/q8_1-boundary-contract.md) and [`experiments/008d-release-blocker-closure/q8_1-contract-addendum.md`](experiments/008d-release-blocker-closure/q8_1-contract-addendum.md).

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
