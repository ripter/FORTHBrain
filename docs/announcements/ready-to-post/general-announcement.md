**FORTHBrain — The programmable neural computer.**

FORTHBrain is an open-source (MIT), embeddable neural computing engine written in Forth (Gforth `1.0.2`), with optional Forth-authored native ARM64 kernels on Apple Silicon. Rather than exposing only a prompt-in, text-out pipeline, FORTHBrain makes neural execution inspectable and modifiable at runtime.

- **Website:** https://forthbrain.org
- **Repository:** https://github.com/ripter/FORTHBrain

### What's New in `v0.1.0-alpha.2` (Developer Preview)

`v0.1.0-alpha.2` is a correctness, reliability, documentation, and reproducibility release following an independent adversarial public review and its remediation cycle. The review used a fictional Anthropic-researcher role-play framing; Anthropic did not commission, conduct, or author it. Substantive changes include:

- **Reliable recovery from handled exceptions:** rejected HTTP requests and failed CLI loads restore Forth data and floating-point stacks instead of leaking cells.
- **Correct model-lifecycle rollback:** interrupted model initialization and failed loads cleanly release mappings/state while preserving the incumbent model when appropriate.
- **Improved allocation ownership:** partial sampler/request-buffer allocations and CLI growth failures release acquired storage and publish capacity only after allocation succeeds.
- **Request-local seeded sampling:** explicit signed 64-bit seeds apply only to their request (including streams), with exact RNG restoration after success, cancellation, or handled failure.
- **More efficient stop-sequence matching:** buffered response scanning uses a bounded overlap cursor (algorithmic reduction only; no timing claim).
- **More precise benchmark and memory reporting:** corrected observed-process-peak RSS scope, row-extrema versus cell-median pooled-ratio reconciliation, and scalar binary64 system `exp` terminology.
- **Independently verified numerical preservation:** complete logit parity was checked across the remediation diff, with bounded validation for all three supported models.

This release does **not** introduce Metal support, additional model architectures, new inference acceleration, or scientifically established neuron-specific behavioral control. Activation observation/intervention claims remain scoped to the documented task frame; the project makes no general superiority claim over `llama.cpp`.

### Key Capabilities (`v0.1.0-alpha.2`, Developer Preview)

- **Portable Forth Core + Optional Native ARM64:** Start the CLI or standalone HTTP server in Portable Forth without building any FORTHBrain kernel `.dylib` libraries or depending on `llama.cpp` (runtime wrappers may compile), or compile FORTHBrain's 16 standalone ARM64 libraries via `sh bench/build-engine.sh`.
- **Supported GGUF Models:** `SmolLM2-135M-Instruct-Q4_0` (`91.9 MB` quick start), `Qwen3.5-0.8B-UD-Q8_K_XL` (`24`-layer hybrid Gated DeltaNet + attention), and `Qwen3.8-27B-UD-Q8_K_XL` (`64`-layer text trunk only).
- **Live Activation Inspection & Replaceable Operations:** Swap numerical implementations across `DEFER` boundaries (`/ops`, `/strict`, `/profile`), observe SwiGLU activations without changing logits, apply controlled interventions, and restore the captured baseline logit buffer bit-for-bit (within documented task-frame limits; not a dedicated sentiment neuron).
- **OpenAI-Compatible HTTP/SSE Server:** Loopback `server.fs` featuring streaming, exact-prefix KV/SSM reuse, validated request fields, and verified SillyTavern `v1.19.1` compatibility.
- **Bounded CPU Benchmarks (`Qwen3.8-27B`, M3 Max, `ctx=4096`):** Under opt-in `--gemm r002 --elem native` (`B=8`), FORTHBrain measured `1.66–1.89×` prefill (`19.25–20.43` vs `10.82–11.58 tok/s`) and `1.47–1.48×` `committed_fwd` decode (`4.004–4.044` vs `2.733–2.734 tok/s`) comparing best confirmed median per phase over `{8, 10, 12, 16}` threads against pinned `llama.cpp` `fe14cad5` (`repack=1`); warm internal timings, two prompts, one host. Observed Stage 2 whole-process peak RSS was `27.72 GiB` for FORTHBrain's ten-thread process versus `52.47 GiB` (`repack=1`) and `29.56 GiB` (`repack=0`); each `llama.cpp` process exercised 10, 12 and 16 threads, so these are observed process peaks (`~47.2%`/`~6.2%`), not isolated matched-thread memory measurements. Pooled worst-case ratios reproduce under single-row extrema (`1.721×`/`1.571×` prefill, `1.408×`/`1.392×` decode; the more conservative separation bound) and cell-median extrema (`1.79×`/`1.58×`, `1.47×`/`1.45×`; the published median basis). On smaller `Qwen3.5-0.8B` CPU prefill, `llama.cpp` is faster than FORTHBrain (historical batched `009I.4D` `W3` record: `626.84` vs `182.75 tok/s`, ≈`3.4×`, not re-measured; a separate sequential `009I.4A` comparison also exists).

### Built Transparently with AI Collaboration

FORTHBrain is published with complete AI-assisted development transparency (`AI-DEVELOPMENT.md`), a machine-readable expenditure ledger (`docs/development-costs.json` — at least `$311.78` USD in documented metered AI API charges [`$86.45` pre-`008` + `$225.33` since `008E`, incl. the `011D` independent review, `011E` OpenRouter DeepSeek charge, `012C` closeout Kimi Pro Latest charge, `012D` MiniMax-M4 verification charge, and the owner-confirmed `012E` DeepSeek Flash Latest charge of `$0.51` recorded by `012F`] plus `$67.40` USD for 5-year `forthbrain.org` domain registration = `$379.18` USD combined documented subtotal, explicitly excluding unrecorded windows including `012F` where no reliable telemetry exists, subscriptions and allowances including `012C` GPT-6.2 Astra, local compute including `012A`/`012B` local Qwen4, hardware, electricity, and human time), and its complete unvarnished experiment archive (`experiments/`), including negative results and independent errata.

**Scope note:** `v0.1.0-alpha.2` is experimental, CPU-only on Apple Silicon macOS, and has not undergone a security audit. GPU/Metal, Qwen4, MoE, vision, training, tool calling, and Brainware are future research directions, not implemented features.
