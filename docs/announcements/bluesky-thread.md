# FORTHBrain Launch Thread — Bluesky Drafts (Historical Alpha.1 Draft)

> **Status: HISTORICAL `v0.1.0-alpha.1` DRAFT — RETIRED, DO NOT POST.** Retained as a record of alpha.1 preparation; current `v0.1.0-alpha.2` copy lives in [`ready-to-post/bluesky-thread.txt`](ready-to-post/bluesky-thread.txt). Stale alpha.1 wording/costs have been corrected below or superseded by the current ledger.  
> **Format check:** Every post below includes the actual URLs where applicable and stays strictly `<= 300` graphemes/characters. Voice: first-person owner perspective (Chris Richards). Ready-to-post copy without editorial headers lives in [`ready-to-post/bluesky-thread.txt`](ready-to-post/bluesky-thread.txt).

---

### Post 1 — Project Introduction
I built FORTHBrain, a programmable neural computer written in Forth (Gforth 1.0.2). It loads GGUF models, runs portable or Forth-authored ARM64 kernels, exposes live activation probes, and serves an OpenAI-compatible API. Developer preview (CPU-only, MIT): https://forthbrain.org

### Post 2 — CPU Benchmark Results
On Apple M3 Max (CPU, Qwen3.8-27B, ctx=4096), opt-in FORTHBrain (`--gemm r002 --elem native`) hit 19.25-20.43 prefill and 4.00-4.04 decode tok/s vs pinned llama.cpp's 10.82-11.58 and 2.73 tok/s (best of 8-16 threads). Note: llama.cpp is faster on 0.8B CPU prefill (historical, not re-measured).

### Post 3 — Forth Architecture
Why Forth? Because the engine, GGUF loader, tokenizer, HTTP/SSE server, POSIX worker pool, and even the ARM64 NEON/SDOT instruction encoders live in small, inspectable Forth modules. Zero-build portable Forth works out of the box; no llama.cpp dependency.

### Post 4 — Programmable Neural Computation
Most engines only let you submit prompts. FORTHBrain lets you swap DEFER neural ops mid-session, inspect SwiGLU activations with 0 differing logit bytes, inject controlled interventions, and restore the captured baseline logit buffer bit-for-bit (within documented task-frame limits; not sentiment-specific neurons). (All in the REPL or embeddable API.)

### Post 5 — SillyTavern & Server Compatibility
FORTHBrain includes a standalone OpenAI-compatible HTTP/SSE server (`server.fs`) tested with curl and SillyTavern v1.19.1. It supports streaming, exact-prefix KV/SSM reuse across turns, disconnect cancellation, and fail-closed HTTP 400 checks on unsupported params.

### Post 6 — AI-Assisted Engineering & Model Collaboration
I am publishing FORTHBrain with full AI transparency. I directed the architecture, Forth design, constraints, and testing; models across Gemini 4, DeepSeek V4, GPT-6.1/6.2, MiniMax-M4, and local Qwen4 handled coding, oracles, native kernels, and skeptical audits.

### Post 7 — Development Expenditure & Limitations
I'm also publishing a cost ledger: at least $307.04 in documented metered AI API spend ($86.45 pre-008 + $220.59 since 008E, incl. the 011D independent review and 011E OpenRouter DeepSeek charge) plus $67.40 for 5yr domain registration ($374.44 subtotal), excluding unrecorded gaps, subscriptions, local compute, hardware, and human time.

### Post 8 — Preserving the Full Development History
Instead of polishing a clean snapshot, I kept the genuine experiment archive: failed autotuning, retracted activation overclaims, host-contaminated benchmarks caught by reviewers, and handed-off bugs. Honest errata matter more than tidy marketing.

### Post 9 — Try It Small & Future Metal Research
You don't need a 128 GB Mac to try it—the quick start uses SmolLM2-135M (92 MB). Next up after this CPU developer preview: Metal GPU research and expanded architectures. Feedback welcome: https://github.com/ripter/FORTHBrain
