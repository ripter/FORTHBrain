# FORTHBrain `v0.1.0-alpha.1` (Developer Preview)

**FORTHBrain — The programmable neural computer.**

- **Official Website:** https://forthbrain.org
- **License:** MIT (`Copyright (c) 2026 Chris Richards`)
- **Platform Scope:** Experimental CPU-only developer preview on Apple Silicon (`arm64`) macOS (`27.2.1`) with GCC-built Gforth `1.0.2`

---

## Highlights

- **Zero-build portable Forth core:** Load GGUF models, tokenize text, and run the interactive CLI (`cli.fs`) or OpenAI-compatible HTTP/SSE server (`server.fs`) in pure Forth with zero compiled `.dylib` libraries and zero `llama.cpp`/GGML dependencies.
- **Forth-authored native ARM64 backend (`sh bench/build-engine.sh`):** Compiles `16` standalone `libforth*.dylib` libraries using system `clang` (`-lm`, `-lpthread`) and a pure-Forth POSIX-thread worker pool.
- **Programmable `DEFER` operations & activation probes (`src/act-probe.fs`):** Swap tensor operations at runtime (`/ops`, `/strict`, `/profile`), observe SwiGLU activations without perturbing logits (`0` differing bytes), apply controlled interventions (`examples/activation-research-demo.fs`), and restore baseline behavior bit-for-bit.
- **Standalone OpenAI/SSE server (`server.fs`):** Loopback `127.0.0.1:18632`, streaming UTF-8 SSE, exact-prefix KV/SSM reuse, disconnect cancellation, fail-closed HTTP `400` validation, and SillyTavern `v1.19.1` compatibility.

## Supported Models (Apache-2.0, Downloaded Separately)

| Shortcut | GGUF Artifact | Scope | Context |
|---|---|---|---|
| `smollm2` | `SmolLM2-135M-Instruct-Q4_0.gguf` (`91.9 MB`) | Dense 30-layer Llama transformer (`B=1` prefill) | `1`–`4096` |
| `qwen35-0.8b` | `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1.19 GB`) | 24-layer hybrid Gated DeltaNet + attention (`B=8`) | `1`–`32768` (`16K` verified) |
| `qwen38-27b` | `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31.5 GB`) | 64-layer hybrid text trunk only (no vision/MTP) | `1`–`16384` tested (`32K` alloc-only) |

See [`docs/models.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/models.md) for pinned Hugging Face URLs and SHA-256 digests, and [`docs/installation.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/installation.md) for Gforth `1.0.2` setup.

## Qualified CPU Benchmark Summary (`011A`, Apple M3 Max)

On `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`ctx=4096`, `F32` KV, CPU-only, `n=5` medians, 100% identical 8-token greedy outputs) comparing opt-in FORTHBrain (`--gemm r002 --elem native`, `B=8`) against pinned `llama.cpp` `fe14cad5` (`repack=1`) across `{8, 10, 12, 16}` threads:

- **Best measured per engine:** `20.43` / `19.25` tok/s prefill (`12` threads) and `4.044` / `4.004` `committed_fwd` decode (`10` threads) vs. `llama.cpp` `10.82` / `11.58` prefill (`16` threads) and `2.734` / `2.733` decode (`12` threads) — **66%–89% higher prefill** and **47%–48% higher decode** on those tested CPU workloads.
- **Matched `10` threads:** `27.72 GiB` peak RSS vs. `52.47 GiB` (`repack=1`) / `29.56 GiB` (`repack=0`).
- **Small-model limitation:** On smaller `Qwen3.5-0.8B` CPU prefill, pinned `llama.cpp` is **faster** than FORTHBrain (only archived cross-engine comparison is the historical `009I.4D` `W3` record: `626.84` vs. `182.75 tok/s`, ≈`3.4×`, not re-measured). FORTHBrain makes **no** general superiority claim over `llama.cpp`.

Full tables and boundary disclosures: [`docs/benchmarks.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/benchmarks.md).

## Transparency, History & Expenditure

- **Human-directed, extensively AI-assisted:** See [`AI-DEVELOPMENT.md`](https://github.com/ripter/FORTHBrain/blob/main/AI-DEVELOPMENT.md) for exact verified model contributions (`Gemini 4 Neon`, `Gemini 4 Carbon`, `Gemini 4 Hydrogen`, `DeepSeek V4/V4.1 Flash`, `OpenAI GPT-6.1 Terra`, `OpenAI GPT-6.2 Sol`, `MiniMax-M4`, and local `Qwen4-35B-A3B` as release-claims reviewer).
- **Documented expenditure (`2026-12-14`):** At least `$305.99` USD in documented metered AI API charges (`$86.45` pre-`008` + `$219.54` since `008E`, including the `011D` independent review) plus `$67.40` USD for 5-year `forthbrain.org` domain registration = `$373.39` USD combined documented subtotal (explicitly not complete project cost; excludes unrecorded API gaps, subscriptions, local compute, hardware, electricity, and human time). See [`docs/development-costs.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/development-costs.md).
- **Full research history:** All `experiments/`, negative results, and additive errata are preserved; public commit hashes were remapped from the private archival repository during privacy remediation.

## Known Limitations

- Apple Silicon (`arm64`) macOS only; Linux, Windows, and x86_64 are unvalidated.
- CPU-only (`Metal` GPU, `Qwen4` inference, MoE, vision, tool calling, training, and Brainware are not implemented).
- No security or hostile-input audit has been completed (`SECURITY.md`).
