# FORTHBrain Launch Post — Reddit `r/Forth` Draft (Historical Alpha.1 Draft)

> **Status: HISTORICAL `v0.1.0-alpha.1` DRAFT — RETIRED, DO NOT POST.** Retained as a record of alpha.1 preparation; current alpha.2 copy lives in [`ready-to-post/reddit-r-forth.md`](ready-to-post/reddit-r-forth.md). Stale alpha.1 claims (matched-thread RSS, `libm expf`, "only archived", and alpha.1-era expenditure) have been corrected below or marked superseded.

---

## Full Version (`r/Forth` Text Post)

**Title:** FORTHBrain (`v0.1.0-alpha.1` preview) — A programmable neural computer in Gforth 1.0.2 (portable Forth + Forth-authored ARM64 kernels + full experiment history)

Hi `r/Forth`,

I've been building **FORTHBrain** — *the programmable neural computer* — an embeddable neural computing engine written in Forth (Gforth `1.0.2`) and released under the MIT license (`Copyright (c) 2026 Chris Richards`).

- **Repository:** https://github.com/ripter/FORTHBrain
- **Website:** https://forthbrain.org

### Why I chose Forth

I didn't build FORTHBrain in Forth as a novelty port of `llama.cpp`. I wanted a neural runtime where the model forward pass isn't locked inside an opaque C++/CUDA graph:

- **Interactive inspection:** `/forth` drops straight into the live Gforth session sharing the loaded model, buffers, and operation bindings.
- **Replaceable operations via `DEFER`:** Matrix multiplies, attention, RMSNorm, SwiGLU, and Gated DeltaNet recurrence all cross explicit `DEFER` boundaries (`/ops`, `/portable`, `/native`, `/strict`, `/profile`). You can swap an implementation mid-session and the engine tracks state compatibility automatically.
- **Forth-authored native machine code:** When pure Gforth scalar loops aren't fast enough, `src/arm64/*.fs` emits AArch64 NEON/SDOT/BF16/FP16 assembly directly from Forth and dispatches it across a pure-Forth POSIX-thread worker pool (`src/parallel-gemv-q4_0-q8_0.fs`).

### What is actually implemented today (`v0.1.0-alpha.1`)

- **Portable zero-build mode:** Runs CLI (`cli.fs`) and HTTP server (`server.fs`) on Apple Silicon macOS with zero compiled `.dylib`s and zero `llama.cpp`/GGML dependency.
- **Optional native Apple ARM64 engine (`sh bench/build-engine.sh`):** Builds 16 standalone `libforth*.dylib` libraries using only system `clang` (`-lm`, `-lpthread`).
- **Supported GGUF models:** `SmolLM2-135M-Instruct` (`Q4_0`, `91.9 MB` quick start), `Qwen3.5-0.8B` (`UD-Q8_K_XL`, 24-layer hybrid Gated DeltaNet + attention), and `Qwen3.8-27B` (`UD-Q8_K_XL`, 64-layer text trunk only).
- **Live activation research (`src/act-probe.fs`):** Observe SwiGLU activations with 0 differing logit bytes, inject controlled interventions, and restore the captured baseline logit buffer bit-for-bit (within documented task-frame limits; not sentiment-specific neurons).
- **OpenAI-compatible HTTP/1.1 + SSE server (`server.fs`):** Loopback-only, streaming, exact-prefix KV/SSM state reuse, tested with `curl` and SillyTavern `v1.19.1`.

### Honest benchmarks & where FORTHBrain is slower

On an Apple M3 Max (`16` cores `12 P + 4 E`, `128 GiB`, macOS `27.2.1`, **CPU-only**, `ctx=4096`, `F32` KV, `n=5` medians, 100% identical greedy tokens):

- **27B (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, opt-in `--gemm r002 --elem native`, `B=8`):** Comparing each engine's best confirmed median per phase over `{8, 10, 12, 16}` threads, FORTHBrain reached `20.43` / `19.25` tok/s prefill (`12t`) and `4.044` / `4.004` `committed_fwd` decode (`10t`) vs. pinned `llama.cpp` `fe14cad5` (`repack=1`) at `10.82` / `11.58` prefill (`16t`) and `2.734` / `2.733` decode (`12t`) — **1.66–1.89× prefill** and **1.47–1.48× decode** on those two tested CPU workloads. Observed Stage 2 whole-process peak RSS was `27.72 GiB` for FORTHBrain's ten-thread process vs. `52.47 GiB` (`repack=1`) / `29.56 GiB` (`repack=0`); each `llama.cpp` process exercised 10, 12 and 16 threads, so these are observed process peaks (`~47.2%` / `~6.2%`), not isolated matched-thread memory measurements.
- **Where FORTHBrain is slower or limited:** On smaller **`Qwen3.5-0.8B` CPU prefill**, pinned `llama.cpp` is **faster** than FORTHBrain. The historical **batched** `009I.4D` `W3` record is `626.84` vs `182.75 tok/s` (≈`3.4×`, not re-measured); a separate sequential-FORTHBrain `009I.4A` comparison also exists. FORTHBrain makes no general superiority claim over `llama.cpp`. Pure portable Forth is much slower than native on large models; compiled defaults are slower than opt-in `--gemm r002 --elem native`; Metal GPU, Linux/x86_64, Qwen4, MoE, vision, and training are **not** implemented yet; and `--elem native` SiLU/sigmoid widen, call the scalar binary64 system `exp` per element, and narrow (not SIMD vector intrinsics).

### Transparency: AI assistance, costs, and full history

Almost all implementation, test harnesses, and audits were written through an owner-directed multi-model AI workflow. I set the architecture, Forth constraints, and acceptance criteria, selected models by task (**Gemini 4 Neon/Carbon/Hydrogen**, **DeepSeek V4/V4.1 Flash**, **OpenAI GPT-6.1 Terra / GPT-6.2 Sol**, **MiniMax-M4**, and local **Qwen4-35B-A3B** as a skeptical release-claims auditor), tested the applications myself, and required independent verification and exact mathematical oracles.

I've also documented the project's expenditure: **at least `$307.04` USD in documented metered AI API charges** (`$86.45` archived prior to `008` + `$220.59` tracked since `008E`, including the `011D` independent review and the `011E` OpenRouter DeepSeek charge), plus **`$67.40` USD for the 5-year `forthbrain.org` domain registration**, for a **combined documented subtotal of `$374.44` USD**—while explicitly excluding unrecorded windows (`008`–`008D`, `009I.6.R`), subscription plans, local compute, hardware, electricity, and human time.

And rather than hiding messy history behind a squashed snapshot, the entire `experiments/` record is preserved—including a negative autotuning result (`-20.5%`), retracted activation overclaims (`008B`/`008D` errata), host-contaminated benchmarks caught by an independent reviewer (`009I.5C.R`), and a broken HTTP server attempt (`010B`) that had to be handed over and rewritten (`010B.1`).

### Long-term vision & feedback welcome

Right now FORTHBrain is a CPU-only developer preview on Apple Silicon macOS. Longer term, I want to explore Metal GPU acceleration, **Brainware** (persistent, shareable intervention/numerical profiles decoupled from model weights), continual learning, and smaller embedded Forth targets.

I would especially love technical feedback from Forth developers on the `DEFER` boundaries, stack/resource discipline, Gforth `1.0.2` patterns, and portable-vs-native separation.

---

## Optional Shorter Version (`r/Forth`)

**Title:** FORTHBrain (`v0.1.0-alpha.1` preview) — Programmable neural engine in Gforth 1.0.2 with Forth-authored ARM64 kernels

Hi `r/Forth`,

I'm sharing **FORTHBrain** (*the programmable neural computer*), an MIT-licensed neural computing engine written in Gforth `1.0.2` (`Copyright (c) 2026 Chris Richards`): https://github.com/ripter/FORTHBrain · https://forthbrain.org

Instead of treating neural inference as a black box, FORTHBrain exposes GGUF loading, tokenization, `DEFER`-bound tensor operations, live SwiGLU activation probes (`src/act-probe.fs`), and Forth-authored ARM64 NEON/SDOT encoders (`src/arm64/*.fs`) in an inspectable Forth environment, plus an OpenAI-compatible HTTP/SSE server (`server.fs`). Zero-build portable Forth runs `SmolLM2-135M` (`92 MB`) out of the box with no `llama.cpp` dependency.

On CPU-only `Qwen3.8-27B` (Apple M3 Max, `ctx=4096`), opt-in `--gemm r002 --elem native` measured `1.66–1.89×` prefill and `1.47–1.48×` `committed_fwd` decode against pinned `llama.cpp` `fe14cad5` (`repack=1`) using best measured threads in `{8, 10, 12, 16}` (`27.72` vs `52.47 GiB` RSS at `10` threads), while `llama.cpp` remains faster on smaller `Qwen3.5-0.8B` CPU prefill (historical `009I.4D` `W3` record: `626.84` vs `182.75 tok/s`, ≈`3.4×`, not re-measured) and Metal GPU is not yet implemented.

The project was built under my direction using multiple AI models (Gemini 4, DeepSeek V4, GPT-6.1/6.2, MiniMax-M4, and local Qwen4 for audit), with at least `$307.04` in documented metered AI API spend (`$86.45` pre-`008` + `$220.59` since `008E`, incl. the `011D` independent review and the `011E` OpenRouter DeepSeek charge) plus `$67.40` for 5-year domain registration (`$374.44` combined subtotal, excluding unrecorded gaps, subscriptions, hardware, electricity, and human time). All `experiments/`, negative results, and errata are preserved in full. Feedback from Forth engineers on architecture and portability is very welcome!
