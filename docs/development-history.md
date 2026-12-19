# FORTHBrain Development History: Milestones, Failures, and Corrections

FORTHBrain's repository preserves its complete experimental history (`experiments/`) intentionally—including failed hypotheses, contaminated benchmarks, incorrect AI-generated conclusions, handed-off assignments, and independent audits. Preserving the genuine engineering record is part of the project's scientific methodology.

> **Methodological note:** Historical milestones across different models, prompt shapes, and engine revisions are **not** a controlled single-variable benchmark. For controlled cross-engine CPU benchmarks, see [`docs/benchmarks.md`](benchmarks.md).

---

## 1. Chronological Technical Narrative

### 1.1 The Original Dot-Product & Quantized Kernels (`001`–`003A`, `2026-11-30`)
FORTHBrain began with a focused question: can Forth author competitive AArch64 NEON/SDOT kernels without wrapping `llama.cpp` or GGML?
- **001 & 001A:** A Forth-authored ahead-of-time AArch64 NEON `FP32` dot-product kernel (`src/arm64/generate.fs`) reached 89–100% of explicit C NEON speed at `n=1024` warm (`53.6 ns` vs `50.8 ns`), independently validated across `40,597` buffer outputs.
- **002 & 003 / 003A:** Extended Forth-authored encoders to quantized `Q4_0 × Q8_0` SDOT dot products and 4-row fused GEMV (`forth-fused4`), plus a 297-line pure-Forth POSIX-thread worker pool (`src/parallel-gemv-q4_0-q8_0.fs`) that saturated Apple M3 Max DRAM read bandwidth (`~128 GB/s` at 12 workers) on large streaming shapes.

### 1.2 Portable Neural Computation & SmolLM2 Inference (`004`–`007D`, `2026-11-30`–`2026-12-01`)
- **004–005:** Built interactive `DEFER`-based operation boundaries and zero-copy `mmap` GGUF v3 loading (`src/gguf.fs`), opening 27.7 GiB GGUF headers in `~5.3 ms`.
- **006–007B:** Implemented a complete 30-layer Llama-style transformer (`SmolLM2-135M-Instruct-Q4_0.gguf`) in portable Forth (`gemv-q4-q8-scalar`) with a pure-Forth GPT-2 byte-level BPE tokenizer, matching reference logits and greedy tokens.
- **007A, 007C, 007D:** Added Forth-authored NEON kernels for `Q8_0 × Q8_0`, `Q4_1 × Q8_1`, quantization, FP32 KV caching, and cached GQA attention (`libforth_attn_cached.dylib`).

### 1.3 Activation Research & Independent Scientific Correction (`008`–`008E`, `2026-12-01`)
- **Initial claim (`008`):** Observed all `46,080` SwiGLU intermediate sites in SmolLM2-135M, intervened on `blk.22 elem=75`, restored baseline logits bit-for-bit, and initially reported `all_5_criteria_met` as a sentiment-related finding.
- **Independent review (`008A`, `openai/gpt-6.1-terra`):** Flagged 11 defects (`F01`–`F11`), including `Q8_1` overflow/NaN handling (`F03`), missing multiple-comparison correction (`F02`), prefix-vs-positionwise token reporting (`F09`), and archive protection (`F10`).
- **Remediation & errata (`008B`–`008E`):** Applied Holm-Bonferroni correction, enforced `bench/output_paths.py` archive protection, and published the [scientific erratum](../experiments/008b-review-remediation/scientific-erratum.md) and [reporting erratum](../experiments/008d-release-blocker-closure/reporting-erratum.md) withdrawing `all_5_criteria_met` and narrowing the finding away from a dedicated semantic sentiment neuron. (*012B wording update:* the corrected finding is a consistent label-margin shift within this task frame — both displayed prompts shifted the positive-minus-negative margin in the same direction under each dose; it does not isolate sentiment.)

### 1.4 Modular Engine, Qwen3.5 Hybrid Execution & Autotuning (`009`–`009H`, `2026-12-01`–`2026-12-02`)
- **009 (Negative result):** Built a pure-Forth autotuner (`src/autotune.fs`) evaluating 21 candidates. The autotuned profile was correct but `~20.5%` slower than static native defaults on an independent workload—preserved verbatim as a negative result.
- **009A–009C:** Decoupled `forthbrain.fs` from CLI code, introduced declarative `architectures/` and `backends/` packages.
- **009D–009G.3:** Implemented the 24-layer hybrid `Qwen3.5-0.8B` text trunk (18 Gated DeltaNet recurrent layers + 6 full-attention layers), chat serializers, and CLI generation.
- **009H–009HR.3:** Added native ARM64 FP16/BF16 and recurrent kernels (`009H` by Gemini Carbon, `009H.1` by DeepSeek Flash); independent review (`009HR`, `009HR.3` by GPT-6.2 Sol) caught and verified numerical fixes (`009HR.1`–`009HR.2`).

### 1.5 Exact Mathematical Oracles & 27B Scale (`R001`, `009I.1`–`009I.5B`, `2026-12-03`–`2026-12-07`)
- **R001 & R001R:** Gemini 4 Neon compared binary64 portable Forth kernels against pinned GGML using exact rational/decimal oracles (`31` wins, `10` ties, `2` marginal losses across `43` shared comparisons—later clarified in `R002E` `numerical-accuracy-erratum.md` so individual `1.96×`/`43,300×` ratios are not misread as suite-wide bounds). Added an opt-in reference-compatible profile matching `48/48` 27B blocks and position-0 logits byte-for-byte, verified independently by `openai/gpt-6.2-sol`.
- **009I.1–009I.4D:** Extended execution to `Qwen3.8-27B` (64-layer text trunk), interactive CLI (`009I.3`–`009I.3A.2`), incremental conversation reuse (`009I.4C`), and `B=8` batched prefill (`009I.4D`, where a 14-vs-16-core hardware typo was later caught and corrected in `009I.6.R`).
- **009I.5A–009I.5B.R:** Hardened numerical contract safety and state-validity signatures (`DeepSeek` + `GPT-6.2 Sol` + `MiniMax-M4`).

### 1.6 Hardware Optimization, Server Handoff & Independent Skeptical Audits (`R002`, `009I.5C`–`011A`, `2026-12-05`–`2026-12-13`)
- **R002 (`research/m3-max-optimization-r002`):** Gemini 4 Neon researched M3 Max DRAM ceilings and tiled BF16/FP16 GEMM (`0fc0338`) in an isolated worktree, preceded by `R002B`/`R002E`/`R002P`/`R002S`/`R002V`.
- **009I.5C & 009I.5C.R (Contaminated benchmark caught):** `009I.5C` integrated batched GEMM and initially reported a `1.471×` speedup. MiniMax-M4 (`009I.5C.R`) detected host contention during that run, re-ran cleanly (`1.036×` isolated), and discredited the contaminated figure.
- **010A–010C.2 (Unified loading & HTTP/SSE server):** DeepSeek (`010A`–`010A.1`, verified by MiniMax-M4 `010A.R`–`010A.2`) built unified metadata-driven `/load`. In `010B`, DeepSeek's initial server suffered `FILE*`/fd crashes and misdiagnosed a Gforth `libcc`/mmap quirk; assignment `010B.1` replaced the transport with raw POSIX `fd`s, empirically disproved the supposed Gforth quirks, and completed streaming, prefix reuse, SillyTavern compatibility, and dynamic `32K` capacity (`010B.2`–`010C.2`, verified by MiniMax-M4 `010B.R`, `010C.2.R`).
- **009I.6, 009I.6.R & 009I.6.R2:** Gemini 4 Neon implemented native elementwise kernels (`009I.6`), MiniMax-M4 qualified 27B and surfaced release blockers `RB-1`–`RB-5` (`009I.6.R`), and local `Qwen4-35B-A3B` (`009I.6.R2`) conducted a skeptical claims audit exposing fixed-10-thread `llama.cpp` bias, the `4.27` vs `3.74` decode denominator discrepancy (`X2`), and scalar-`libm` wording traps.
- **011A (Release Engineering):** Resolved `RB-1`–`RB-5` and `X1`–`X3`, conducted the multi-thread `{8, 10, 12, 16}` CPU benchmark sweep, passed the `375/375` mixed regression baseline (Forth fixtures, synthetic oracle gates, incumbent-equivalence checks, and Python/llama.cpp comparisons in one count; no external replication), and completed the baseline publication audit.

### 1.7 Adversarial Review & Alpha.2 Correction Cycle (`012A`–`012E`, `2026-12-15`–`2026-12-19`)
- **012A / 012B (Review preservation & claims remediation, local Qwen4-35B-A3B):** `012A` preserved a recovered adversarial public review and wrote its provenance/disposition record. The review used a fictional Anthropic-researcher role-play framing; Anthropic did not commission, conduct, or participate. `012B` corrected active public claims per the review register, recalculated benchmark statistics from raw rows, added the missing `011E` ledger row, and handed off runtime defects `RH-1`–`RH-6`/`N01` to `012C`. A later `012E` reconciliation established that the review's pooled ratios and the `012B` recalculation are both reproducible under different aggregations (single-row extrema vs cell medians).
- **012C (Runtime remediation, OpenAI GPT-6.2 Astra; closeout by Kimi Pro Latest):** Implemented handled-error stack recovery, model-lifecycle rollback, allocation ownership, request-local seeds/interface consistency, bounded stop-sequence matching, and the `N01` rename. Astra's session was interrupted twice by provider quota limits and handed off after the final report preserved at `47d8331`; Kimi Pro Latest (`~moonshotai/kimi-pro-latest`) performed the recovery and evidence closeout. The implementation produced byte-identical complete-logit captures for the two small models and left 27B validation outstanding for a suitable host.
- **012D (Independent final verification, MiniMax-M4):** Reproduced each deferred runtime defect before remediation and confirmed each correction at the evidence head; re-hashed the complete-logit captures; reconciled the benchmark-ratio discrepancy; documented regression coverage (66/380 methods not exercised in the 012D run) and the remaining 27B validation gap. It found no production implementation defect.
- **012E (Final corrections, validation & alpha.2 preparation, DeepSeek Flash Latest):** Corrected the remaining active article/announcement claims, added a portable successor for the 012B recalculation script, ran the full discovered regression suite with all supported models configured (380/380 passed, zero failures/errors/skips), completed bounded Qwen3.8-27B validation (ordinary loading, production server generation, committed decode, incremental continuation, edited-history replay, rejected-request recovery, request-local seeds, streaming/non-streaming parity, clean shutdown, and complete-logit comparison against fresh execution and the pre-remediation baseline), synchronized AI-development/expenditure records, and prepared the local `release/v0.1.0-alpha.2` candidate. The alpha.2 cycle contains no Metal support, additional model architectures, new inference acceleration, or scientifically established neuron-specific behavioral control.

---

## 2. Representative Human–AI Collaboration & Failure Patterns

### Documented Successes
1. **Oracle-guided precision (`R001` -> `R001M` -> `R001R`):** Research in Forth/Python exact arithmetic directly produced a reproducible `48/48`-block position-0 reference profile, verified independently by another model family (`GPT-6.2 Sol`).
2. **Adversarial review catching hidden bugs (`008A` -> `008B`–`008D`):** `GPT-6.1 Terra` caught `Q8_1` reciprocal-overflow edge cases (`1e-37`), missing Holm-Bonferroni correction, and archive-write hazards; subsequent remediation fixed both code and claims.
3. **Skeptical local review improving benchmark fairness (`009I.6.R2` -> `011A`):** Local `Qwen4-35B-A3B` challenged comparing both engines at a fixed 10 threads; `011A` ran a two-stage `{8, 10, 12, 16}` sweep showing `llama.cpp` peaks at `16` prefill / `12` decode threads (`1.66–1.89×` prefill, `1.47–1.48×` decode).

### Documented Failures & Corrections
1. **Contaminated speedup rejected (`009I.5C` -> `009I.5C.R`):** MiniMax-M4's clean re-run invalidated the `1.471×` claim (`1.036×` clean), establishing strict host-state snapshot discipline (`logs/host-state-*.txt`).
2. **Erroneous runtime diagnosis & handoff (`010B` -> `010B.1`):** DeepSeek attributed HTTP server crashes to Gforth `libcc`/mmap defects; `010B.1` proved the crashes came from Forth `FILE*`/fd and stack-order bugs, fixed them, and completed the server.
3. **Negative autotuning hypothesis (`009`):** Recorded honestly (`~20.5%` slower than static native default) rather than hidden or tuned to look favorable.
4. **Overstated scientific attribution (`008` -> `008B`/`008D`):** Withdrew `all_5_criteria_met` and reframed `blk.22 elem=75` via additive errata.
