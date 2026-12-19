# FORTHBrain Technical FAQ

---

### Why Forth?
Forth keeps the entire execution stack—words, data/FP stacks, memory buffers, `DEFER` operation boundaries, and even the ARM64 instruction encoders—simple, explicit, and interactively inspectable inside one small environment. Instead of hiding neural math inside a large C++/CUDA template framework, every kernel and hook can be swapped and probed at runtime.

### Is it actually written in Forth?
Yes. The public engine (`forthbrain.fs`), GGUF parser/tokenizer, chat serializers, OpenAI-compatible HTTP/SSE server (`server.fs`, `tools/server/`), interactive CLI (`cli.fs`, `tools/cli/`), portable numerical operations (`src/*.fs`), POSIX worker pool (`src/parallel-gemv-q4_0-q8_0.fs`), and the ARM64 machine-code generators (`src/arm64/*.fs`) are written in Forth (Gforth 1.0.2). Optional native acceleration compiles Forth-emitted ARM64 assembly (plus minimal C ABI/scalar-`libm` dispatch wrappers) into `libforth*.dylib` libraries using system `clang`. Python is used only for tests, exact mathematical oracles, and benchmark orchestration.

### Does it depend on `llama.cpp`?
No. FORTHBrain's portable mode and native engine build (`sh bench/build-engine.sh`) have **zero** runtime or build-time dependency on `llama.cpp` or GGML (`libllama` / `libggml`). Pinned `llama.cpp` (`fe14cad5`) is downloaded and built *only* if a developer opts into running cross-engine reference tests or competitor benchmarks (`sh bench/build-reference-llama.sh`).

### Is it faster than `llama.cpp`?
Not in general—it depends strongly on model size, workload, thread count, and hardware mode:
- On **CPU-only `Qwen3.8-27B-UD-Q8_K_XL.gguf`** (`Apple M3 Max`, `ctx=4096`, `W3` 55-token & `CARD` 185-token prompts), opt-in FORTHBrain (`--gemm r002 --elem native`, `B=8`) measured **66%–89% higher prefill (`1.66–1.89×`)** and **47%–48% higher `committed_fwd` decode (`1.47–1.48×`)** — best confirmed median per phase after a `{8, 10, 12, 16}`-thread screen; single-config whole-request totals were `44.9%`/`39.8%` lower than `repack=1` (`4.436645` vs `8.051439 s`; `11.369451` vs `18.899655 s`; warm internal timings). Observed Stage 2 whole-process peak RSS was **`27.72 GiB`** for FORTHBrain's ten-thread process versus **`52.47 GiB`** (`repack=1`) and **`29.56 GiB`** (`repack=0`); each `llama.cpp` process exercised `10`, `12` and `16` threads, so these are observed process peaks (~`47.2%` / ~`6.2%`), not isolated matched-thread memory measurements. Pooled worst-case ratios are reproducible under both aggregations: single-row extrema (`1.721×`/`1.571×` prefill, `1.408×`/`1.392×` decode; smaller, more conservative separation bound) and cell-median extrema (`1.79×`/`1.58×`, `1.47×`/`1.45×`; the median basis used for the headline figures).
- On **smaller `Qwen3.5-0.8B` CPU prefill**, pinned `llama.cpp` is **faster** than FORTHBrain. The historical **batched** `W3` comparison cited here is `009I.4D` (`626.84` vs `182.75 tok/s`, ≈`3.43×`, not re-measured); a separate sequential-FORTHBrain comparison also exists in `009I.4A` (`111.4` vs `~627 tok/s`), so `009I.4D` is not the only archived cross-engine `0.8B` record. See the [011E erratum](../experiments/011e-final-publication-corrections/benchmark-claims-erratum.md).
- Metal GPU execution on `llama.cpp` was not benchmarked and is vastly faster than CPU-only execution.

### How were benchmarks conducted?
Sequential, CPU-only, two-stage sweeps on a single Apple M3 Max (`16` cores: `12 P + 4 E`, `128 GiB`, macOS `27.2.1`, AC power) using identical pre-tokenized integer arrays (`W3` 55 tok, `CARD` 185 tok), greedy sampling (the eight generated IDs per prompt agree in all `128` timed rows of both engines; warmup outputs were suppressed; matching IDs do not establish identical logits or quality), 1 warmup + 5 timed repetitions in Stage 2, and `/usr/bin/time -l` for RSS. See [`docs/benchmarks.md`](benchmarks.md) and [`experiments/011a-public-release-engineering/cpu-benchmark-methodology.md`](../experiments/011a-public-release-engineering/cpu-benchmark-methodology.md).

### What models are supported?
Three exact, hash-verified GGUF configurations are supported in `v0.1.0-alpha.2` (Apache-2.0, downloaded separately from Hugging Face):
1. `SmolLM2-135M-Instruct-Q4_0.gguf` (`91.9 MB`) — dense 30-layer Llama transformer (quick-start model).
2. `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1.19 GB`) — 24-layer hybrid Gated DeltaNet + full-attention text trunk.
3. `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31.5 GB`) — 64-layer hybrid text trunk only (vision `mmproj` and MTP tensors excluded).
Other GGUF files and quantizations are rejected with a diagnostic during `/load`.

### Can it run on ordinary computers?
Currently, **Apple Silicon (`arm64`) macOS** with **Gforth 1.0.2** (built with GCC) is the only validated host platform; Forth implements inference and generates ARM64 assembly, but Gforth, OS interfaces, system math, and build tools remain dependencies, so support beyond this envelope is not established and no broader platform matrix is published. Using `SmolLM2-135M`, FORTHBrain runs in ~`180–200 MiB` of memory — that figure refers to SmolLM2, not a platform-wide requirement. Linux, x86_64, Windows, Raspberry Pi, and other Forth runtimes are unvalidated.

### Does it support GPUs?
No. `v0.1.0-alpha.2` is **CPU-only**. Metal GPU acceleration is planned for a future cycle after the initial public release.

### Can I inspect and modify neurons?
Yes—at inference time. Using `src/act-probe.fs` (see `examples/activation-research-demo.fs`), you can observe SwiGLU intermediate activations with zero logit perturbation (`0` differing bytes), apply additive/multiplicative/clamp/zero interventions (`ACT-OP-ADD`, etc.), measure exact logit shifts, and restore the captured baseline logit buffer bit-for-bit (`act-restore`). As documented in the `008B`/`008D` errata, both displayed prompts shifted the positive-minus-negative margin in the same direction under each dose on `blk.22 elem=75`: a consistent label-margin shift within this task frame that does not isolate sentiment and is not a dedicated semantic "sentiment neuron". A development-fitted constant offset closely predicts the binary decisions on this sample (63/64), which limits claims of contextual selectivity.

### Can it train models?
No. Training, fine-tuning, weight updates, and persistent continual learning are exploratory future research directions, not implemented features.

### How much of the project was written with AI assistance?
Extensively. Chris Richards conceived FORTHBrain, chose Forth, designed the architecture and constraints, directed every assignment, ran live applications, and made all engineering and release decisions, while AI models implemented most of the Forth/ARM64/Python code, tests, benchmarks, independent audits, and documentation under bounded specifications. See [`AI-DEVELOPMENT.md`](../AI-DEVELOPMENT.md).

### Which AI models contributed?
Documented contributors in the repository archives include **Gemini 4 Neon / Carbon / Hydrogen** (and Antigravity Gemini 4), **DeepSeek V4.1 Flash / V4 Flash / Flash Latest**, **OpenAI GPT-6.1 Terra**, **GPT-6.2 Sol**, and **GPT-6.2 Astra**, **Kimi Pro Latest**, **MiniMax-M4**, and locally hosted **Qwen4-35B-A3B** (as a skeptical release-claims auditor and 012A/012B remediation agent only—FORTHBrain does not run Qwen4 models). The 012A review used a fictional Anthropic-researcher framing; Anthropic did not commission, conduct, or participate. Claude/Anthropic models are prohibited by `AGENTS.md` / `CLAUDE.md`. See [`AI-DEVELOPMENT.md`](../AI-DEVELOPMENT.md).

### How much did development cost?
At least **`$311.78` USD** in documented non-overlapping metered AI API charges (`$86.45` USD documented in earlier archives prior to `008` + `$225.33` USD in owner-tracked metered AI API charges since experiment `008E`, including the `011D` independent review (`$1.55`), the `011E` OpenRouter DeepSeek charge (`$1.05`), the `012C` closeout Kimi Pro Latest charge (`$1.69`), the `012D` MiniMax-M4 verification charge (`$2.54`), and the owner-confirmed `012E` DeepSeek Flash Latest charge (`$0.51`, recorded by `012F`), as of `2026-12-19`), plus **`$67.40` USD** for the 5-year `forthbrain.org` domain registration on Namecheap (`$66.40` + `$1.00` ICANN; domain privacy `$0.00`), for a **documented combined expenditure subtotal of `$379.18` USD**. That is **not** the complete cost of building FORTHBrain: it excludes unrecorded API sessions (`008`–`008D`, `009I.6.R`, `012F`), subscription plans and allowances (including the subscription-based December 2026 adversarial review preserved in `experiments/012a-adversarial-public-review/`, whose metered cost is unknown and is not estimated, and `012C` implementation on OpenAI GPT-6.2 Astra), local inference compute (including `012A`/`012B` local Qwen4), Apple M3 Max hardware, electricity, and Chris Richards' human engineering time. These are reported owner metadata, not an audited build price. See [`docs/development-costs.md`](development-costs.md).

### What changed in `v0.1.0-alpha.2`?
`v0.1.0-alpha.2` is a correctness, reliability, documentation, and reproducibility release following the independent adversarial public review and remediation cycle. It fixes stack recovery after handled exceptions, model-lifecycle rollback, allocation ownership, request-local seeded sampling, bounded stop-sequence matching, and several documentation/benchmark-reporting errors, and adds independently verified numerical-preservation evidence including bounded Qwen3.8-27B validation. It does **not** add Metal support, new model architectures, new inference acceleration, or scientifically established neuron-specific behavioral control. See [`docs/releases/v0.1.0-alpha.2.md`](releases/v0.1.0-alpha.2.md) and [`experiments/012e-alpha2-release-preparation/`](../experiments/012e-alpha2-release-preparation/).

### How were AI-generated results verified?
Through automated checks and independent cross-verification—never by trusting an AI's report alone: Forth stack-depth assertions (`depth`/`fdepth`), Python IEEE-754 and exact rational/decimal mathematical oracles, byte-exact comparisons across portable and native paths, pinned `llama.cpp` differential tests, clean-checkout testing, the historical `375/375` mixed broad regression baseline (`011A` — Forth fixtures, synthetic oracle gates, incumbent-equivalence checks, and Python/llama.cpp comparisons in one count, not 375 independent model validations), the `012E` full discovered regression suite with all supported models configured (passed `380/380`, zero failures/errors/skips; evidence in `experiments/012e-alpha2-release-preparation/`), and adversarial audits by independent models.

### Did the AI models make mistakes?
Yes—multiple times, and they are preserved in the public archive. Examples include overstated "sentiment neuron" attribution in `008` (retracted via `008B`/`008D` errata), host-contaminated `009I.5C` speedup figures (caught and rejected in `009I.5C.R`), a broken `010B` HTTP server with misdiagnosed Gforth bugs (taken over and fixed in `010B.1`), and fixed-thread benchmark bias caught in `009I.6.R2` and fixed in `011A`.

### Why is the full development history public?
Because failed hypotheses, incorrect AI conclusions, numerical discrepancies, and corrective engineering are integral to scientific reproducibility and honest AI-assisted software engineering. The public repository ([https://github.com/ripter/FORTHBrain](https://github.com/ripter/FORTHBrain)) preserves the complete genuine commit sequence, timestamps, and `experiments/` record while remapping historical personal email metadata and machine-identifying log breadcrumbs for privacy (`experiments/011c-final-publication-preparation/git-metadata-remediation.md`).

### Where is the official website and repository?
- **Official website:** [https://forthbrain.org](https://forthbrain.org) (static site in `site/`, deployed from official `v*` version tags via GitHub Pages; see [`docs/releasing.md`](releasing.md)).
- **Primary repository:** [https://github.com/ripter/FORTHBrain](https://github.com/ripter/FORTHBrain) (secondary Codeberg mirroring is deferred pending review of its LLM-related hosting policies).

### What makes FORTHBrain different from existing inference engines?
Existing engines optimize for black-box throughput across many models. FORTHBrain treats neural computation as an interactive, inspectable Forth machine: you can run Portable Forth (no FORTHBrain kernel-library build required) or Forth-authored ARM64 machine code via Native Acceleration, swap `DEFER` numerical kernels mid-session, check exact mathematical contracts against rational oracles, and probe or intervene on activations directly.
