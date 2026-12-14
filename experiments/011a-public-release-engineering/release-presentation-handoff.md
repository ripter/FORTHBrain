# FORTHBrain 011A — Repository Presentation Handoff (`v0.1.0-alpha.1` Proposed)

**Prepared for:** Subsequent repository presentation & landing-page assignment  
**Scope boundary:** This assignment (`011A`) establishes technical release readiness and accurate engineering documentation without pushing, tagging, creating a GitHub release, or drafting final marketing visuals.

---

## 1. Proposed Initial Public Release Identity

- **Project name:** FORTHBrain — *The programmable neural computer.*
- **Proposed tag/version:** `v0.1.0-alpha.1` *(subject to owner approval)*
- **Target identity:** A programmable neural computing engine written in Forth, running on Gforth 1.0.2, with optional Forth-authored native ARM64 kernels on Apple Silicon. Large-language-model inference, an OpenAI-compatible HTTP/SSE server, and live activation inspection/intervention are its current implemented applications.

## 2. Authoritative Input Documents for Presentation Copy

Presentation writers MUST rely strictly on these verified `011A` documents rather than earlier pre-audit experiment reports:

1. **Public Claims Guardrails:** [`authoritative-release-claims.md`](authoritative-release-claims.md) (lists verified capabilities, qualified benchmark ranges, deferred validations, and seven explicit prohibited claims).
2. **CPU Benchmarks:** [`public-benchmark-results.md`](public-benchmark-results.md) and [`cpu-benchmark-methodology.md`](cpu-benchmark-methodology.md) (matched-thread and best-measured comparison against pinned `llama.cpp` `fe14cad5` across `8, 10, 12, 16` threads on `Qwen3.8-27B-UD-Q8_K_XL.gguf`, preserving the 0.8B `~3.4×` faster `llama.cpp` prefill disclosure).
3. **Decode Metric Reconciliation:** [`benchmark-convention-errata.md`](benchmark-convention-errata.md) (`committed_decode_step_fwd_tok_s` vs `committed_decode_step_e2e_tok_s` vs `sampled_tok_per_decode_s`).
4. **Quick Start & Demos:** [`docs/demonstrations.md`](../../docs/demonstrations.md) (SmolLM2-135M CLI portable/native, OpenAI/SillyTavern server with streaming & prefix reuse, and `examples/activation-research-demo.fs`).
5. **Installation & Models:** [`docs/installation.md`](../../docs/installation.md) and [`docs/models.md`](../../docs/models.md) (GCC-built Gforth 1.0.2, `bench/build-engine.sh`, pinned Hugging Face URLs & SHA-256 digests).
6. **Research Navigation:** [`docs/research-index.md`](../../docs/research-index.md) and [`docs/research.md`](../../docs/research.md).

## 3. Hard Presentation Constraints

- Distinguish **default execution** (incumbent kernels) from opt-in **`--gemm r002 --elem native`**.
- Present **`SmolLM2-135M-Instruct-Q4_0.gguf` (`91.9 MB`)** as the primary onboarding quick start so new users do not need a `128 GiB` Apple Silicon Mac to evaluate FORTHBrain.
- Clearly frame FORTHBrain as **CPU-only alpha research software** (`v0.1.0-alpha.1`), explicitly listing unsupported features (no GPU/Metal, no Qwen4/MoE, no vision/MTP execution, no tool calling, no Brainware/training yet, no security audit).
- Do NOT present `--elem native` SiLU/sigmoid as SIMD-vectorized (`libm expf` scalar C loops), do NOT claim general superiority over `llama.cpp`, and do NOT describe `blk.22 elem=75` as a semantic sentiment neuron.

## 4. Owner Approvals Required Before Any External Publication

Refer to [`publication-audit.md`](publication-audit.md) §4 and [`license-and-attribution-review.md`](license-and-attribution-review.md) §4:

1. **Version & Tag Approval:** Confirm `v0.1.0-alpha.1` tag naming and pre-release status.
2. **Git History / Privacy Option:** Choose between Option A (publish existing `217+`-commit repository with historical author metadata, `.claude/` policy files, and `experiments/` developer paths), Option B (fresh clean snapshot repository omitting personal email / pre-portability commits), or Option C (history-filtered mirror).
3. **Copyright Holder String:** Confirm `"Copyright (c) 2026 FORTHBrain contributors"` in [`LICENSE`](../../LICENSE).
4. **Presentation & Publication Authorization:** Authorize final README landing-page styling, remote target, and actual push/release creation (still **not** authorized in `011A`).
