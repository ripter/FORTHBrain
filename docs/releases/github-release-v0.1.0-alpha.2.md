# FORTHBrain `v0.1.0-alpha.2` (Developer Preview)

**FORTHBrain — The programmable neural computer.**

- **Official Website:** https://forthbrain.org
- **License:** MIT (`Copyright (c) 2026 Chris Richards`)
- **Platform Scope:** Experimental CPU-only developer preview on Apple Silicon (`arm64`) macOS with GCC-built Gforth `1.0.2`
- **Release type:** Correctness, reliability, documentation, and reproducibility correction cycle following independent adversarial review (`012A`–`012E`). The review used a fictional Anthropic-researcher role-play framing; Anthropic did not commission, conduct, or participate.

---

## What's New in `v0.1.0-alpha.2`

- **Reliable recovery from handled exceptions:** rejected HTTP requests, failed CLI loads, and strict-server paths restore Forth data and floating-point stacks.
- **Correct model-lifecycle rollback:** interrupted initialization/failed loads release mappings/state and preserve the incumbent model when appropriate.
- **Improved allocation ownership:** partial sampler/request-buffer allocations and CLI storage growth failures clean up acquired storage; capacity is published only after successful allocation.
- **Request-local seeded sampling:** signed 64-bit seeds apply only to their request (including streams), restore RNG/sampler state after success, cancellation, or handled failure, and reject out-of-range/invalid values.
- **More efficient stop-sequence matching:** bounded overlap cursor with per-request reset (algorithmic search-input reduction only; no timing claim); shared `1..64`-byte stop validation and eight-stop cap.
- **More precise benchmark and memory reporting:** observed whole-process peak RSS with thread scope, explicit single-row-extrema vs cell-median reconciliation, scalar binary64 system `exp` wording, mixed-suite labeling, and corrected/retired announcements.
- **Independently verified numerical preservation:** complete-logit parity checked across the remediation diff for the two small models and in bounded Qwen3.8-27B validation (loading, production server streaming/non-streaming, committed decode, incremental continuation, edited-history replay, request-local seed behavior, rejected-request recovery, clean shutdown, and complete-logit vectors versus fresh execution and the pre-remediation baseline). **380/380** discovered methods passed (`OK`, exit status 0, zero failures/errors/skips, 2493.910 s; independent discovery 380, 0 import errors).
- **Permanent tag-based release automation (`012F`):** official releases are published from immutable annotated `v*` semantic-version tags through `make release-check` / `make release`; pushing this tag validates the exact commit, deploys only `site/` from the tag, and creates this GitHub Release from its matching release-notes document. Engine production source and existing tests are unchanged since the recorded `012E` validation (evidence manifest: `docs/releases/v0.1.0-alpha.2.evidence.json`).

This release does **not** introduce Metal support, additional model architectures, new inference acceleration, or scientifically established neuron-specific behavioral control.

## Supported Models (Apache-2.0, Downloaded Separately)

| Shortcut | GGUF Artifact | Scope |
|---|---|---|
| `smollm2` | `SmolLM2-135M-Instruct-Q4_0.gguf` (`91.9 MB`) | Dense 30-layer Llama transformer (`B=1` prefill) |
| `qwen35-0.8b` | `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1.19 GB`) | 24-layer hybrid Gated DeltaNet + attention (`B=8`) |
| `qwen38-27b` | `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31.5 GB`) | 64-layer hybrid text trunk only (no vision/MTP) |

See [`docs/models.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/models.md) for pinned URLs/digests and [`docs/releases/v0.1.0-alpha.2.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/releases/v0.1.0-alpha.2.md) for full release notes and boundaries.

## Qualified CPU Benchmark Summary (`011A`, Apple M3 Max)

On `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`ctx=4096`, `F32` KV, CPU-only, `n=5` medians, warm internal timings; identical 8-token greedy IDs in 128 timed rows do not establish identical logits or quality) comparing opt-in FORTHBrain (`--gemm r002 --elem native`, `B=8`) against pinned `llama.cpp` `fe14cad5` (`repack=1`) across `{8, 10, 12, 16}` threads:

- **Best confirmed median per phase:** `20.43` / `19.25` tok/s prefill (`12` threads) and `4.044` / `4.004` `committed_fwd` decode (`10` threads) vs. `llama.cpp` `10.82` / `11.58` prefill (`16` threads) and `2.734` / `2.733` decode (`12` threads) — **1.66–1.89×** prefill and **1.47–1.48×** decode on those tested CPU workloads. Single-config whole-request totals: `4.436645` vs `8.051439 s` (W3) and `11.369451` vs `18.899655 s` (CARD), **44.9%**/**39.8%** less than `repack=1`.
- **Observed Stage 2 whole-process peak RSS:** FORTHBrain `27.72 GiB` (ten-thread process) vs `52.47 GiB` (`repack=1`) / `29.56 GiB` (`repack=0`); each `llama.cpp` process exercised `10`, `12` and `16` threads, so these are observed process peaks (`~47.2%`/`~6.2%`), not isolated matched-thread memory measurements; `92.6%` of the absolute gap disappears versus unrepacked.
- **Pooled worst-case ratios:** reproducible single-row extrema (`1.721×`/`1.571×` prefill, `1.408×`/`1.392×` decode; smaller, more conservative separation bound) and cell-median extrema (`1.79×`/`1.58×`, `1.47×`/`1.45×`; published median basis).
- **Small-model limitation:** On smaller `Qwen3.5-0.8B` CPU prefill, pinned `llama.cpp` is **faster** than FORTHBrain (historical batched `009I.4D` `W3`: `626.84` vs `182.75 tok/s`, ≈`3.4×`, not re-measured; separate sequential `009I.4A` comparison also exists). FORTHBrain makes **no general superiority claim** over `llama.cpp`.

Full tables and disclosures: [`docs/benchmarks.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/benchmarks.md).

## Transparency, History & Expenditure

- **Human-directed, extensively AI-assisted:** 012A/012B used local `Qwen4-35B-A3B`; 012C implementation used OpenAI GPT-6.2 Astra (interrupted twice by provider quota limits, handed off after report `47d8331`), with Kimi Pro Latest recovery/evidence closeout; 012D used MiniMax-M4; 012E used DeepSeek Flash Latest; 012F release infrastructure used DeepSeek Flash Latest. See [`AI-DEVELOPMENT.md`](https://github.com/ripter/FORTHBrain/blob/main/AI-DEVELOPMENT.md).
- **Documented expenditure (cutoff `2026-12-19`):** at least `$311.78` USD in documented metered AI API charges (`$86.45` pre-`008` + `$225.33` since `008E`, including `011D`, `011E`, `012C` closeout `$1.69`, `012D` `$2.54`, and the owner-confirmed `012E` charge of `$0.51` recorded by `012F`) plus `$67.40` USD for 5-year `forthbrain.org` domain registration = **`$379.18` USD** combined documented subtotal. Explicitly not complete project cost: excludes unrecorded windows (`008`–`008D`, `009I.6.R`, `012F` with no reliable telemetry), subscriptions/allowances (including `012A` review and `012C` GPT-6.2 Astra), local compute, hardware, electricity, and human time. See [`docs/development-costs.md`](https://github.com/ripter/FORTHBrain/blob/main/docs/development-costs.md).
- **Full research history:** all `experiments/`, negative results, and additive errata are preserved; the original adversarial review and historical archives are unchanged.

## Verification Summary

- **012E full regression:** **380/380** discovered methods passed (`OK`, exit status 0, zero failures/errors/skips, 2493.910 s; independent discovery 380, 0 import errors).
- **012E bounded 27B validation:** Verified model SHA-256; direct-engine complete-logit vectors at prefill, committed decode, incremental continuation, and edited-history replay were byte-identical across pre-remediation baseline, HEAD, and independent fresh full replays (3,973,120 B per revision, zero differing bytes); real `server.fs` passed loading, streaming/non-streaming parity, committed decode evidence, continuation/replay, request-local seeds, rejected-request recovery, and clean shutdown.
- **012F release-infrastructure verification:** Focused disposable-repository tests (local bare remote; no production remote contact) cover preflight blocking, annotated-tag creation, atomic push, failed-push recovery, existing-release idempotency, semantic-version precedence, and tag-only workflow configuration; production engine/test files remain unchanged since `012E` validation (see `experiments/012f-release-automation/` and `docs/releasing.md`).

## Known Limitations

- Apple Silicon (`arm64`) macOS only; Linux, Windows, and x86_64 are unvalidated.
- CPU-only (`Metal` GPU, `Qwen4` inference, MoE, vision, tool calling, training, and Brainware are not implemented).
- No security or hostile-input audit has been completed (`SECURITY.md`).
- Activation probes/interventions remain scoped to the documented task frame and do not establish neuron-specific behavioral control.
