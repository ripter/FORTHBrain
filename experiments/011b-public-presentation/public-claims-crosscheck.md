# FORTHBrain 011B — Public Claims Cross-Check Matrix

**Authoritative source of truth:** [`experiments/011a-public-release-engineering/authoritative-release-claims.md`](../011a-public-release-engineering/authoritative-release-claims.md)

Every technical, benchmark, AI-contribution, and expenditure claim across `README.md`, `site/*.html`, `assets/charts/*.svg`, `assets/diagrams/*.svg`, `docs/releases/v0.1.0-alpha.1.md`, `docs/announcements/*`, `docs/faq.md`, `docs/demonstrations.md`, `AI-DEVELOPMENT.md`, `docs/development-costs.*`, and `docs/development-history.md` was cross-checked against `011A` evidence:

| Claim / Surface | Supporting Evidence | Verification Result |
|---|---|---|
| **27B CPU best-measured prefill (`1.66–1.89×`, `+66%–89%`) & `committed_fwd` decode (`1.47–1.48×`, `+47%–48%`)** (`20.43`/`19.25` at `12t`, `4.044`/`4.004` at `10t` vs. `llama.cpp repack=1` `10.82`/`11.58` at `16t`, `2.734`/`2.733` at `12t`) | `011A` `public-benchmark-results.md` §B & `cpu-thread-sweep-results.json` | **Exact match** (`20.43/10.82=1.888`, `19.25/11.58=1.662`, `4.044/2.734=1.479`, `4.004/2.733=1.465`). Disclosed as opt-in `--gemm r002 --elem native` (`B=8`), CPU-only, `ctx=4096`, `F32` KV, pinned `fe14cad5`. |
| **Matched 10-thread 27B (`19.40`/`18.31` prefill, `4.044`/`4.004` decode, `27.72` vs `52.47 GiB` RSS = `47.2%` / `24.75 GiB` lower)** | `011A` `public-benchmark-results.md` §A | **Exact match**; never conflated with best-measured non-matched thread peaks in a single configuration claim. |
| **Small-model `0.8B` counter-example (`llama.cpp` `155.3` vs `45.3 tok/s`, ~`3.4×` faster)** | `009I.6.R` `independent-performance-results.json` & `011A` `authoritative-release-claims.md` §2 | **Disclosed prominently** in `README.md`, `docs/benchmarks.md`, `assets/charts/`, `site/benchmarks.html`, `docs/faq.md`, release notes, Bluesky, Reddit, and general announcement. |
| **Zero-build portable Forth core & optional 16-library native Apple ARM64 build** | `011A` `portable-startup-validation.json`, `engine-only-build-validation.md` | **Verified**; no `llama.cpp`/GGML dependency. |
| **Scalar `libm expf` loops in `--elem native` SiLU/sigmoid** | `009I.6.R2` & `011A` `authoritative-release-claims.md` §1, §6.4 | **Explicitly disclosed**; zero "vectorized SiLU" claims anywhere. |
| **Live activation probe & `008B`/`008D` interpretive bound** | `011B` Demo C log (`ACT_DEMO_PASS`), `008B` & `008D` errata | **Verified** (`obs_preserves_logits_bytes_differ=0`, `restored_bytes_differ=0`); explicitly framed as unconditional output-label logit bias, NOT a semantic sentiment neuron and NOT training. |
| **Server streaming, prefix reuse (`reused=48`, `replayed=false`), fail-closed `400`** | `011B` Demo B log & `010B`–`010C.2` | **Verified** on `SmolLM2-135M`. |
| **Prohibited roadmap items kept clearly unimplemented** | `authoritative-release-claims.md` §6.7 | **Verified**: Metal GPU, Qwen4 inference, MoE, vision, MTP, tool calling, Brainware, continual learning, multi-Brain concurrency never depicted as implemented. |
| **AI model contributions & Qwen4 reviewer distinction** | `ai-contribution-evidence.md` | **Verified**: Qwen4 explicitly marked as local audit reviewer (`009I.6.R2`), not a FORTHBrain inference target; Kimi/Inkling excluded (`0` hits). |
| **Development costs (`$217.99` post-`008E`, `$86.45` pre-`008`, `$304.44` lower bound)** | `development-cost-reconciliation.md` & `docs/development-costs.json` | **Verified**; never framed as total project cost; subscriptions, local compute, hardware, electricity, and human time explicitly excluded. |
