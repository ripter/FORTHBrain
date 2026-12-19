Title: FORTHBrain (`v0.1.0-alpha.2` correction preview) — A programmable neural computer in Gforth 1.0.2 (portable Forth + Forth-authored ARM64 kernels + full experiment history)

Hi `r/Forth`,

I've been building **FORTHBrain** — *the programmable neural computer* — an embeddable neural computing engine written in Forth (Gforth `1.0.2`) and released under the MIT license (`Copyright (c) 2026 Chris Richards`).

- **Repository:** https://github.com/ripter/FORTHBrain
- **Website:** https://forthbrain.org

### Why I chose Forth

I didn't build FORTHBrain in Forth as a novelty port of `llama.cpp`. I wanted a neural runtime where the model forward pass isn't locked inside an opaque C++/CUDA graph:

- **Interactive inspection:** `/forth` drops straight into the live Gforth session sharing the loaded model, buffers, and operation bindings.
- **Replaceable operations via `DEFER`:** Matrix multiplies, attention, RMSNorm, SwiGLU, and Gated DeltaNet recurrence all cross explicit `DEFER` boundaries (`/ops`, `/portable`, `/native`, `/strict`, `/profile`). You can swap an implementation mid-session and the engine tracks state compatibility automatically.
- **Forth-authored native machine code:** When pure Gforth scalar loops aren't fast enough, `src/arm64/*.fs` emits AArch64 NEON/SDOT/BF16/FP16 assembly directly from Forth and dispatches it across a pure-Forth POSIX-thread worker pool (`src/parallel-gemv-q4_0-q8_0.fs`).

### What's new in `v0.1.0-alpha.2`

This is a correctness, reliability, documentation, and reproducibility release following an independent adversarial public review and remediation cycle. The review used a fictional Anthropic-researcher role-play framing; Anthropic did not commission, conduct, or author it. Changes include:

- Reliable recovery from handled exceptions (no stack drift after rejected HTTP requests or failed CLI loads).
- Correct model-lifecycle rollback after interrupted initialization/failed loads.
- Improved allocation ownership and cleanup on partial allocation failure.
- Request-local seeded sampling with exact RNG restoration and validated signed 64-bit seeds.
- More efficient bounded stop-sequence matching (algorithmic only; no timing claim).
- More precise benchmark and memory reporting, including independent reconciliation of pooled row-extrema versus cell-median ratios.
- Independently verified numerical preservation across the remediation diff, with bounded validation for all three supported models.

This release does **not** add Metal support, additional model architectures, new inference acceleration, or scientifically established neuron-specific behavioral control.

### What is actually implemented today (`v0.1.0-alpha.2`)

- **Portable Forth mode:** Runs CLI (`cli.fs`) and HTTP server (`server.fs`) on Apple Silicon macOS without any FORTHBrain kernel-library build (runtime wrappers may compile) and without any `llama.cpp`/GGML dependency.
- **Optional native Apple ARM64 engine (`sh bench/build-engine.sh`):** Builds 16 standalone `libforth*.dylib` libraries using only system `clang` (`-lm`, `-lpthread`).
- **Supported GGUF models:** `SmolLM2-135M-Instruct` (`Q4_0`, `91.9 MB` quick start), `Qwen3.5-0.8B` (`UD-Q8_K_XL`, 24-layer hybrid Gated DeltaNet + attention), and `Qwen3.8-27B` (`UD-Q8_K_XL`, 64-layer text trunk only).
- **Live activation research (`src/act-probe.fs`):** Observe SwiGLU activations with 0 differing logit bytes, inject controlled interventions, and restore the captured baseline logit buffer bit-for-bit (within documented task-frame limits; not a dedicated sentiment neuron).
- **OpenAI-compatible HTTP/1.1 + SSE server (`server.fs`):** Loopback-only, streaming, exact-prefix KV/SSM state reuse, validated request fields, and tested with `curl` and SillyTavern `v1.19.1`.

### Honest benchmarks & where FORTHBrain is slower

On an Apple M3 Max (`16` cores `12 P + 4 E`, `128 GiB`, macOS `27.2.1`, **CPU-only**, `ctx=4096`, `F32` KV, `n=5` medians, 100% identical greedy token IDs across the 128 timed rows — matching IDs do not establish identical logits or output quality):

- **27B (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, opt-in `--gemm r002 --elem native`, `B=8`):** Comparing each engine's best confirmed median per phase over `{8, 10, 12, 16}` threads, FORTHBrain reached `20.43` / `19.25` tok/s prefill (`12t`) and `4.044` / `4.004` `committed_fwd` decode (`10t`) vs. pinned `llama.cpp` `fe14cad5` (`repack=1`) at `10.82` / `11.58` prefill (`16t`) and `2.734` / `2.733` decode (`12t`) — **1.66–1.89× prefill** and **1.47–1.48× decode** on those two tested CPU workloads (warm internal timings). Observed Stage 2 whole-process peak RSS was `27.72 GiB` for FORTHBrain's ten-thread process vs. `52.47 GiB` (`repack=1`) / `29.56 GiB` (`repack=0`); each `llama.cpp` process exercised 10, 12 and 16 threads, so these are observed process peaks (`~47.2%` / `~6.2%`), not isolated matched-thread memory measurements. Pooled worst-case ratios reproduce under single-row extrema (`1.721×`/`1.571×` prefill, `1.408×`/`1.392×` decode; smaller, more conservative separation bound) and cell-median extrema (`1.79×`/`1.58×`, `1.47×`/`1.45×`; the published median basis).
- **Where FORTHBrain is slower or limited:** On smaller **`Qwen3.5-0.8B` CPU prefill**, pinned `llama.cpp` is **faster** than FORTHBrain. The historical **batched** `009I.4D` `W3` record is `626.84` vs `182.75 tok/s` (≈`3.4×`, not re-measured); a separate sequential-FORTHBrain `009I.4A` comparison also exists. FORTHBrain makes no general superiority claim over `llama.cpp`. Pure portable Forth is much slower than native on large models; compiled defaults are slower than opt-in `--gemm r002 --elem native`; Metal GPU, Linux/x86_64, Qwen4, MoE, vision, and training are **not** implemented yet; and `--elem native` SiLU/sigmoid widen, call the scalar binary64 system `exp` per element, and narrow (not SIMD vector intrinsics).

### Transparency: AI assistance, costs, and full history

Almost all implementation, test harnesses, and audits were written through an owner-directed multi-model AI workflow. I set the architecture, Forth constraints, and acceptance criteria, selected models by task (**Gemini 4 Neon/Carbon/Hydrogen**, **DeepSeek V4/V4.1 Flash/Flash Latest**, **OpenAI GPT-6.1 Terra / GPT-6.2 Sol / GPT-6.2 Astra**, **Kimi Pro Latest**, **MiniMax-M4**, and local **Qwen4-35B-A3B** as a skeptical release-claims auditor/remediation agent), tested the applications myself, and required independent verification and exact mathematical oracles.

I've also documented the project's expenditure: **at least `$311.78` USD in documented metered AI API charges** (`$86.45` archived prior to `008` + `$225.33` tracked since `008E`, including the `011D` independent review, `011E` OpenRouter DeepSeek charge, `012C` closeout Kimi Pro Latest charge, `012D` MiniMax-M4 verification charge, and the owner-confirmed `012E` DeepSeek Flash Latest charge of `$0.51` recorded by `012F`), plus **`$67.40` USD for the 5-year `forthbrain.org` domain registration**, for a **combined documented subtotal of `$379.18` USD**—while explicitly excluding unrecorded windows (`008`–`008D`, `009I.6.R`, and `012F` where no reliable telemetry exists), subscription plans and allowances (including `012C` implementation on OpenAI GPT-6.2 Astra), local compute (including `012A`/`012B` local Qwen4), hardware, electricity, and human time.

And rather than hiding messy history behind a squashed snapshot, the entire `experiments/` record is preserved—including a negative autotuning result (`-20.5%`), retracted activation overclaims (`008B`/`008D` errata), host-contaminated benchmarks caught by an independent reviewer (`009I.5C.R`), and a broken HTTP server attempt (`010B`) that had to be handed over and rewritten (`010B.1`), plus the 012 adversarial-review and correction cycle.

### Long-term vision & feedback welcome

Right now FORTHBrain is a CPU-only developer preview on Apple Silicon macOS. Longer term, I want to explore Metal GPU acceleration, **Brainware** (persistent, shareable intervention/numerical profiles decoupled from model weights), continual learning, and smaller embedded Forth targets.

I would especially love technical feedback from Forth developers on the `DEFER` boundaries, stack/resource discipline, Gforth `1.0.2` patterns, and portable-vs-native separation.
