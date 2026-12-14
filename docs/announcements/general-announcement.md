# FORTHBrain `v0.1.0-alpha.1` — General Release Announcement

> **Status:** Pre-publication draft (**do not post until the owner publication push and website deployment are live**). Ready-to-post copy lives in [`ready-to-post/general-announcement.md`](ready-to-post/general-announcement.md).

---

**FORTHBrain — The programmable neural computer.**

FORTHBrain is an open-source (MIT), embeddable neural computing engine written in Forth (Gforth `1.0.2`), with optional Forth-authored native ARM64 kernels on Apple Silicon. Rather than exposing only a prompt-in, text-out pipeline, FORTHBrain makes neural execution inspectable and modifiable at runtime.

- **Website:** https://forthbrain.org
- **Repository:** https://github.com/ripter/FORTHBrain

### Key Capabilities in `v0.1.0-alpha.1` (Developer Preview)

- **Portable Forth Core + Optional Native ARM64:** Start the CLI or standalone HTTP server in pure Forth without building any `.dylib` libraries or depending on `llama.cpp`, or compile FORTHBrain's 16 standalone ARM64 libraries via `sh bench/build-engine.sh`.
- **Supported GGUF Models:** `SmolLM2-135M-Instruct-Q4_0` (`91.9 MB` quick start), `Qwen3.5-0.8B-UD-Q8_K_XL` (`24`-layer hybrid Gated DeltaNet + attention), and `Qwen3.8-27B-UD-Q8_K_XL` (`64`-layer text trunk only).
- **Live Activation Inspection & Replaceable Operations:** Swap numerical implementations across `DEFER` boundaries (`/ops`, `/strict`, `/profile`), observe SwiGLU activations without changing logits, apply controlled interventions, and restore baseline behavior bit-for-bit.
- **OpenAI-Compatible HTTP/SSE Server:** Loopback-only `server.fs` featuring streaming, exact-prefix KV/SSM reuse, and verified SillyTavern `v1.19.1` compatibility.
- **Bounded CPU Benchmarks (`Qwen3.8-27B`, M3 Max, `ctx=4096`):** Under opt-in `--gemm r002 --elem native` (`B=8`), FORTHBrain measured `1.66–1.89×` prefill (`19.25–20.43` vs `10.82–11.58 tok/s`) and `1.47–1.48×` `committed_fwd` decode (`4.004–4.044` vs `2.733–2.734 tok/s`) comparing best measured threads in `{8, 10, 12, 16}` against pinned `llama.cpp` `fe14cad5` (`repack=1`), with `47.2%` lower peak RSS (`27.72` vs `52.47 GiB`) at matched `10` threads. On smaller `Qwen3.5-0.8B` CPU prefill, `llama.cpp` is faster than FORTHBrain (historical `009I.4D` `W3` record: `626.84` vs `182.75 tok/s`, ≈`3.4×`, not re-measured).

### Built Transparently with AI Collaboration

FORTHBrain is published with complete AI-assisted development transparency (`AI-DEVELOPMENT.md`), a machine-readable expenditure ledger (`docs/development-costs.json` — at least `$305.99` USD in documented metered AI API charges [`$86.45` pre-`008` + `$219.54` since `008E`, incl. the `011D` independent review] plus `$67.40` USD for 5-year `forthbrain.org` domain registration = `$373.39` USD combined documented subtotal, explicitly excluding unrecorded windows, subscriptions, local compute, hardware, electricity, and human time), and its complete unvarnished experiment archive (`experiments/`), including negative results and independent errata.

**Scope note:** `v0.1.0-alpha.1` is experimental, CPU-only on Apple Silicon macOS, and has not undergone a security audit. GPU/Metal, Qwen4, MoE, vision, training, and Brainware are future research directions, not implemented features.
