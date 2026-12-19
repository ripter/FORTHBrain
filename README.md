<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/branding/readme-header-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/branding/readme-header-light.svg">
  <img alt="FORTHBrain — The programmable neural computer." src="assets/branding/readme-header-light.svg" width="600">
</picture>

**An embeddable, programmable neural computing engine written in Forth — with Forth-authored ARM64 kernels, live activation interventions, and an OpenAI-compatible inference server.**

*Experimental Developer Preview (`v0.1.0-alpha.2`) · CPU-Only · MIT License · Transparent AI-Assisted Development*

[Official Website](https://forthbrain.org) · [Repository](https://github.com/ripter/FORTHBrain) · [Release Notes](docs/releases/v0.1.0-alpha.2.md) · [Release Process](docs/releasing.md) · [Quick Start](#quick-start) · [Benchmarks](#cpu-benchmark-results) · [Programmable Neural Computation](#programmable-neural-computation) · [Architecture](#architecture-overview) · [Research](docs/research-index.md) · [AI Development](AI-DEVELOPMENT.md) · [Costs](docs/development-costs.md)

</div>

---

## What Is FORTHBrain?

FORTHBrain is **not** a wrapper around `llama.cpp`, a Python binding, or a black-box chatbot. It is a programmable neural computer written in Forth (running on Gforth `1.0.2`) where language-model inference is the first major application.

Instead of hiding tensor math inside an opaque compiled binary, FORTHBrain exposes neural execution as inspectable Forth words and replaceable `DEFER` boundaries:

- **Portable Forth core:** Load GGUF models, tokenize text, run inference, and start the CLI or HTTP server without any FORTHBrain kernel-library build (runtime wrappers may compile); no `llama.cpp`/GGML dependency.
- **Forth-authored native ARM64 kernels:** Optional ahead-of-time ARM64 NEON/SDOT instruction encoders written in Forth (`src/arm64/*.fs`), parallelized by a pure-Forth POSIX-thread worker pool.
- **Live neural observation & intervention:** Inspect SwiGLU activations without perturbing logits (`0` differing bytes), inject controlled interventions, measure exact logit changes, and restore the captured baseline logit buffer bit-for-bit (within the documented task-frame limits; not a dedicated sentiment neuron).
- **Replaceable numerical contracts:** Swap operations at runtime (`/ops`, `/native`, `/portable`, `/strict`, `/profile`) with automatic state-validity tracking.
- **Standalone OpenAI-compatible HTTP/SSE server:** Loopback `server.fs` supporting streaming, exact-prefix KV/SSM state reuse, fail-closed validation, and SillyTavern compatibility.
- **Genuine scientific record:** Every hypothesis, negative result, contaminated run, independent audit, and additive erratum is preserved in [`experiments/`](experiments/). *(Note: The public repository retains the chronological commit history, timestamps, and research record; historical commit SHA-1 hashes and machine-identifying log metadata were remapped during privacy remediation prior to public release. Full equivalence to the unavailable private original is an open verification question, not an independently demonstrated fact.)*

> **Alpha scope:** FORTHBrain is experimental, CPU-only on Apple Silicon (`arm64`) macOS, and has not undergone a security or hostile-input audit. Metal GPU, Qwen4, MoE, vision, tool calling, training, and Brainware are **not implemented**.

> **What changed in `v0.1.0-alpha.2`:** This developer preview follows the independent adversarial public review and its remediation cycle. It contains correctness, reliability, documentation, and reproducibility improvements: reliable recovery from handled exceptions, correct model-lifecycle rollback, improved allocation ownership, request-local seeded sampling, more efficient stop-sequence matching, more precise benchmark and memory reporting, and independently verified numerical preservation across the remediation diff. It does **not** introduce Metal support, additional model architectures, new inference acceleration, or scientifically established neuron-specific behavioral control.

---

## Quick Start (`SmolLM2-135M`, ~92 MB)

You do **not** need a 128 GiB workstation to try FORTHBrain.

### 1. Prerequisites

- **Gforth 1.0.2** (`gforth-fast` / `gforth`, built with Homebrew GCC — standard `brew install gforth` installs `0.7.3`, which is insufficient). See [`docs/installation.md`](docs/installation.md).
- **Optional native Apple ARM64 build:** Xcode Command Line Tools (`clang`) only — **no** `llama.cpp` or GGML dependency.
- **Optional regression/oracle tooling:** Python 3 with `numpy` and `requests` (`pip install -r requirements.txt`).

### 2. Download `SmolLM2-135M-Instruct-Q4_0.gguf` (`91.9 MB`, Apache-2.0)

```sh
mkdir -p build/models
curl -L -o build/models/SmolLM2-135M-Instruct-Q4_0.gguf \
  "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf"
shasum -a 256 build/models/SmolLM2-135M-Instruct-Q4_0.gguf
# Expected: bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03
```

### 3. Run Immediately in Portable Forth

```sh
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

FORTHBRAIN_CONFIG=portable gforth-fast cli.fs
```

```text
fb> /load smollm2
fb> /temperature 0
fb> /max-tokens 24
fb> /stats on
fb> Hello
fb> /quit
```

### 4. Build Optional Native Apple ARM64 Kernels & Run the Server

```sh
# Native Acceleration: assembles and links FORTHBrain's 16 optional libforth*.dylib
# libraries with the system clang (no llama.cpp/GGML):
sh bench/build-engine.sh

# Interactive CLI (auto-detects build/*.dylib):
gforth-fast cli.fs

# Standalone OpenAI-compatible HTTP/SSE server (loopback 127.0.0.1:18632):
./tools/server/run-server.sh --model smollm2 --context 512 --max-tokens 64 --log-stats
```

See [`docs/demonstrations.md`](docs/demonstrations.md) for copy-ready CLI, SillyTavern/server, and activation-intervention walkthroughs, and [`docs/troubleshooting.md`](docs/troubleshooting.md) if you hit setup issues.

---

## CPU Benchmark Results (`Qwen3.8-27B`)

Verified in Experiment `011A` (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, Apple M3 Max `16` cores `12 P + 4 E`, `128 GiB`, macOS `27.2.1`, **CPU-only**, `ctx=4096`, `F32` KV, Stage 2 `n = 5` medians). The eight generated IDs per prompt agree in all `128` timed rows of both engines; warmup outputs were suppressed and are unreported. Identical IDs do not establish identical logits or output quality. All figures are warm internal timings, not client latency or sustained generation.

- **FORTHBrain profile:** Opt-in **`--gemm r002 --elem native`**, batch `B = 8` (**not** compiled incumbent defaults; `--elem native` SiLU/sigmoid widen, call the scalar binary64 system `exp` per element, and narrow — not SIMD intrinsics).
- **Pinned `llama.cpp` reference:** Commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`GGML_METAL=OFF`, `GGML_BLAS=OFF`, `n_batch=512`, `n_ubatch=512`), tested with `repack=1` and `repack=0`. At this pin, Apple BLAS defaults on; the custom C driver used here did not attach a thread pool, and the generic GGML CPU BF16 dot path has no explicit ARM NEON implementation. Whether appropriate tuning would narrow the measured gap is an open question with a defined counterbenchmark protocol.

![Qwen3.8-27B CPU Throughput Comparison](assets/charts/benchmark-27b-prefill-decode.svg)

### Best Confirmed Median per Phase (screened over `{8, 10, 12, 16}` threads) & Observed Process-Peak RSS

| Comparison | Prompt | FORTHBrain (`r002 + elem`, `B=8`) | `llama.cpp` (`repack=1`) | Ratio / Difference |
|---|---|---:|---:|---:|
| **Best Prefill (tok/s)** | `W3` (`55` tok) | **`20.43`** (`12` thr) | `10.82` (`16` thr) | **`1.89×` (`+88.8%`)** |
| **Best Prefill (tok/s)** | `CARD` (`185` tok) | **`19.25`** (`12` thr) | `11.58` (`16` thr) | **`1.66×` (`+66.2%`)** |
| **Best `committed_fwd` Decode (tok/s)** | `W3` (`55` tok) | **`4.044`** (`10` thr) | `2.734` (`12` thr) | **`1.48×` (`+47.9%`)** |
| **Best `committed_fwd` Decode (tok/s)** | `CARD` (`185` tok) | **`4.004`** (`10` thr) | `2.733` (`12` thr) | **`1.47×` (`+46.5%`)** |
| **Matched `10`-Thread Prefill (tok/s)** | `W3` / `CARD` | **`19.40`** / **`18.31`** | `8.19` / `8.62` | `2.37×` / `2.12×` |
| **Matched `10`-Thread Decode (tok/s)** | `W3` / `CARD` | **`4.044`** / **`4.004`** | `2.504` / `2.504` | `1.62×` / `1.60×` |
| **Single-config whole-request total (s)** | `W3` / `CARD` | **`4.436645`** (`12` thr) / **`11.369451`** (`12` thr) | `8.051439` (`16` thr) / `18.899655` (`16` thr) | **`1.815×` / `1.662×` (`44.9%` / `39.8%` less)** |
| **Observed whole-process peak RSS (Stage 2)** | Both | **`27.72 GiB`** (ten-thread process) | `52.47 GiB` `repack=1` / `29.56 GiB` `repack=0` (process peaks over `10/12/16` threads, both prompts) | **`~47.2%` (`24.75 GiB`) vs `repack=1`; `~6.2%` (`1.83 GiB`) vs `repack=0`** |

> **Important boundaries & small-model limitation:**
> - The RSS values are **observed whole-process peaks, not isolated matched-thread memory measurements**: each `llama.cpp` process exercised `10`, `12` and `16` threads, and its peak is a stage-process maximum over that sweep. RSS is not minimum RAM, private footprint, steady-state usage, model size, or per-request cost. Most of the absolute gap (`92.6%`) disappears when the comparator changes from repacked to unrepacked; independently recalculated in [`experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json`](experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json).
> - On smaller **`Qwen3.5-0.8B` CPU prefill**, `llama.cpp` is **faster** than FORTHBrain. The historical **batched** `W3` comparison cited here is the **`009I.4D`** record (`W3` `55`-token prompt, `nw=8`, `B=8`): pinned `llama.cpp` `626.84` vs FORTHBrain `182.75 tok/s` (≈`3.43×`, not re-measured). A separate **sequential**-FORTHBrain comparison also exists in `009I.4A` (`111.4` vs `~627 tok/s`), so `009I.4D` is not the only archived cross-engine `0.8B` record; see the [011E benchmark-claims erratum](experiments/011e-final-publication-corrections/benchmark-claims-erratum.md) and the [012B correction matrix](experiments/012b-adversarial-claims-remediation/public-claims-correction-matrix.md). `009I.6.R` measured FORTHBrain 0.8B `CARD` prefill at `176.51–276.76 tok/s` (`--gemm r002 --elem native`: `275.89 tok/s`); it contains no `llama.cpp` 0.8B comparison. FORTHBrain does **not** claim general superiority over `llama.cpp`.
> - Do not combine `12`-thread prefill peaks, `10`-thread decode peaks, and observed process-peak RSS into one configuration, and do not assume `{8,10,12,16}` peaks are globally optimal.
> - Pooled worst-case ratios are reproducible under two aggregations of the same Stage-2 rows: single-row extrema (`1.721×`/`1.571×` prefill, `1.408×`/`1.392×` committed-forward decode; smaller, more conservative separation bound) and cell-median extrema (`1.79×`/`1.58×`, `1.47×`/`1.45×`; the median-based values used in published headline documentation). See the [012E additive erratum](experiments/012e-alpha2-release-preparation/ERRATA.md).
> - Full Stage 1 & Stage 2 tables, `committed_fwd` vs `sampled` timing definitions, and raw logs: [`docs/benchmarks.md`](docs/benchmarks.md) and [`experiments/011a-public-release-engineering/public-benchmark-results.md`](experiments/011a-public-release-engineering/public-benchmark-results.md).

---

## Programmable Neural Computation

FORTHBrain treats neural networks as live programs rather than opaque weights:

```sh
FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache" \
  gforth-fast examples/activation-research-demo.fs
```

In `SmolLM2-135M`, [`examples/activation-research-demo.fs`](examples/activation-research-demo.fs) uses `src/act-probe.fs` to:
1. **Observe** SwiGLU `blk.22 elem=75` (`-2.2986`) with **zero logit perturbation** (`obs_preserves_logits_bytes_differ = 0`).
2. **Intervene** additively (`-2.5653` / `+2.5653`) and measure exact logit shifts on both sentiment reviews (`+0.265` -> `+0.773` / `-0.142`) and neutral factual statements (`-0.388` -> `+0.074` / `-1.131`).
3. **Restore** baseline hooks and state **bit-for-bit** for the captured review's logit buffer (`|restored - baseline| = 0.`, `restored_bytes_differ = 0`) — this proves restoration of that buffer, not reversal of previously generated text and not equality of all internal state.

Per the `008B`/`008D` errata, both displayed prompts shifted the positive-minus-negative margin in the same direction under each dose: a consistent label-margin shift within this task frame that does not isolate sentiment, establish a dedicated semantic "sentiment neuron", or train weights. A development-fitted constant offset closely predicts the binary decisions on this sample (63/64), which limits claims of contextual selectivity. See [`docs/programmable-neural-computation.md`](docs/programmable-neural-computation.md).

---

## Supported Models & Hardware

| Shortcut | Model & Quantization | Architecture & Scope | Context Window | Memory Note |
|---|---|---|---|---|
| `smollm2` | `SmolLM2-135M-Instruct-Q4_0.gguf` (`91.9 MB`) | `llama` (`30` layers, `B=1` sequential prefill) | `1`–`4096` | ~`180 MiB` engine working set (`ctx=2048`) |
| `qwen35-0.8b` | `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1.19 GB`) | `qwen35` (`24` layers: 18 DeltaNet + 6 attn, `B=8`) | Tested: ~`8,269`–`8,291` occupied positions in the `16K`-capacity matrix (`010C.2`); `32K` exercised allocation/stepping only | `115–788 MiB` engine buffers + mmap |
| `qwen38-27b` | `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31.5 GB`) | `qwen35` (`64`-layer **text trunk only**, no MTP/vision) | Tested: capacity `16384` with a `217`-token starting prompt; a separate `8192`-capacity run committed `4,110` prompt tokens with exact replay logits (`010C.2.R`). `32K` was allocation/stepping only | Observed whole-process peak RSS ~`27.7 GiB` (ten-thread process, `ctx=4096`) |

- **Validated platform:** Apple Silicon (`arm64`) macOS (`27.2.1`) with GCC-built Gforth `1.0.2`.
- **Unvalidated:** Linux, x86_64, Windows, Raspberry Pi, other Forth runtimes.
- Download URLs, SHA-256 digests, and per-model limits: [`docs/models.md`](docs/models.md).

---

## Demonstrations

Three reproducible walkthroughs using `SmolLM2-135M` are documented in [`docs/demonstrations.md`](docs/demonstrations.md):

- **Demo A — Run a neural network in Forth:** CLI execution in Portable Forth mode and optional Native Acceleration mode (illustrative sessions, not matched trials).
- **Demo B — Use FORTHBrain with SillyTavern / OpenAI clients:** Standalone `server.fs` streaming SSE and exact-prefix KV reuse (`reused_tokens > 0`, `replayed: false`) plus [`docs/sillytavern.md`](docs/sillytavern.md).
- **Demo C — Change a brain's computation:** Live activation observation, intervention, and bit-exact restoration.

---

## Architecture Overview

![FORTHBrain System Architecture](assets/diagrams/architecture.svg)

FORTHBrain cleanly separates the embeddable public engine (`forthbrain.fs`), applications (`cli.fs`, `server.fs`, `examples/`), selective architecture packages (`architectures/`), `DEFER` operation contracts (`src/`), and hardware backends (`backends/portable`, `backends/apple-arm64`). See [`docs/architecture.md`](docs/architecture.md).

---

## Research & Reproducibility

The [`experiments/`](experiments/) archive preserves the full chronological engineering record—both successful optimizations and failed hypotheses, contaminated runs, and independent reviews. Corrections are issued as additive errata rather than overwriting history. Start with [`docs/research-index.md`](docs/research-index.md) and [`docs/research.md`](docs/research.md).

---

## AI-Assisted Development & Project Cost

FORTHBrain was conceived, architected, directed, and reviewed by **Chris Richards**, with extensive AI assistance across implementation, native code generation, numerical oracles, and independent verification (**Gemini 4 Neon/Carbon/Hydrogen**, **DeepSeek V4/V4.1 Flash / Flash Latest**, **OpenAI GPT-6.1 Terra / GPT-6.2 Sol / GPT-6.2 Astra**, **Kimi Pro Latest**, **MiniMax-M4**, and local **Qwen4-35B-A3B** as a release-claims auditor/remediation agent).

- **Development methodology & documented AI model contributors:** [`AI-DEVELOPMENT.md`](AI-DEVELOPMENT.md)
- **Public engineering narrative & documented failures:** [`docs/development-history.md`](docs/development-history.md)
- **Tracked documented expenditure (cutoff `2026-12-19`):** **At least `$311.78` USD in documented metered AI API charges** (`$86.45` USD in earlier archives prior to `008` + `$225.33` USD tracked since `008E`, including the `011D` independent review (`$1.55`), the `011E` OpenRouter DeepSeek charge (`$1.05`), the `012C` closeout Kimi Pro Latest charge (`$1.69`), the `012D` MiniMax-M4 verification charge (`$2.54`), and the owner-confirmed `012E` DeepSeek Flash Latest charge (`$0.51`, recorded by `012F`)), plus **`$67.40` USD for the 5-year `forthbrain.org` domain registration** (`$66.40` + `$1.00` ICANN; domain privacy `$0.00`), for a **documented combined expenditure subtotal of `$379.18` USD**. This is **not** the complete cost of building FORTHBrain: it excludes unrecorded API windows (`008`–`008D`, `009I.6.R`, `012F`), subscription plans and allowances (including the subscription-based December 2026 adversarial review preserved in [`experiments/012a-adversarial-public-review/`](experiments/012a-adversarial-public-review/), whose metered cost is unknown and is not estimated, and `012C` implementation on OpenAI GPT-6.2 Astra), local inference compute (including `012A`/`012B` local Qwen4), Apple M3 Max hardware, electricity, and human engineering time. These are reported owner metadata, not an audited build price. See [`docs/development-costs.md`](docs/development-costs.md) and [`docs/development-costs.json`](docs/development-costs.json).

---

## Roadmap & Known Alpha Limitations

- **Near-term roadmap:** Publish the `v0.1.0-alpha.2` developer-preview correction cycle (GitHub primary; Codeberg secondary mirror deferred pending LLM-policy review), then evaluate Metal GPU research, expanded architectures (e.g., Qwen4, MoE), multi-Brain concurrency, and security hardening. Exploratory directions (**Brainware**, **Core Brain**, **Neural Mapping**, **Continual Learning**) are described in [`docs/roadmap.md`](docs/roadmap.md) and [`docs/vision.md`](docs/vision.md).
- **Known alpha limitations:** CPU-only; Apple Silicon macOS only; single Brain and single-flight request state per process; 27B cross-engine multi-token equivalence remains unresolved beyond position-zero reference-profile checks and the bounded 012E engine/server validation (complete-logit preservation across baseline/HEAD/fresh replays, not llama.cpp logit equality); historical intermittent worker-slice mismatch and wider-module SIGILL caveats remain documented; no security or hostile-input audit completed.

---

## Contributing, License & Acknowledgments

- **Official website & visual identity:** [https://forthbrain.org](https://forthbrain.org) · [`docs/visual-identity.md`](docs/visual-identity.md)
- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`docs/faq.md`](docs/faq.md), and [`SECURITY.md`](SECURITY.md).
- **License:** MIT License (`Copyright (c) 2026 Chris Richards`), see [`LICENSE`](LICENSE).
- **Third-party notices:** Gforth `1.0.2` is a separately installed `GPL-3.0-or-later` runtime; optional pinned `llama.cpp` (`fe14cad5`) is MIT; supported GGUF models are Apache-2.0 (HuggingFaceTB/Bartowski and Qwen/Unsloth). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
