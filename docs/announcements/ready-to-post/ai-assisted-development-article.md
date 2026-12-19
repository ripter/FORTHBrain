# Building a Forth Neural Computer with Multiple AI Models: Process, Failures, and Verification

**Author:** Chris Richards (Project Owner)  
**Scope:** Engineering methodology, model roles, verification discipline, costs, and documented failures behind FORTHBrain (`v0.1.0-alpha.2` correction cycle, following the `v0.1.0-alpha.1` preview)  
**Links:** [https://forthbrain.org](https://forthbrain.org) · [https://github.com/ripter/FORTHBrain](https://github.com/ripter/FORTHBrain)

---

## 1. Why Share How FORTHBrain Was Built?

When someone releases a complex systems project today—especially one combining Forth, ARM64 machine-code generation, GGUF parsing, hybrid Gated DeltaNet transformers, and an HTTP/SSE inference server—readers naturally ask how much of it was AI-assisted and whether the engineering claims can be trusted.

For FORTHBrain, the honest answer is two-sided:

1. **AI models wrote the vast majority of the code, test harnesses, and experiment reports** under bounded specifications.
2. **None of it happened autonomously.** Every architectural boundary, language choice, numerical constraint, model assignment, practical test, failure investigation, and release decision came from human direction—paired with adversarial cross-model verification and executable ground-truth checks.

Publishing the process openly—including the mistakes—matters just as much as publishing the Forth code.

---

## 2. Division of Responsibility: Owner vs. AI Agents

My role as project owner was not "prompting an agent once and shipping whatever compiled." It consisted of:

- **Choosing the foundation:** Deciding on Forth (Gforth `1.0.2`) and Forth-authored native ARM64 assembly rather than writing another C++ wrapper around GGML.
- **Defining hard rules (`AGENTS.md`):** Prohibiting wrapping C kernels as Forth, requiring stack-balance checks, banning silent edits to past experiment archives, and enforcing strict model-eligibility rules.
- **Scoping bounded assignments:** Breaking work into small, verifiable milestones (`001` through `011C`, `012A`–`012F`, `R001`, `R002`) with explicit numerical contracts and non-goals.
- **Matching models to roles:** Assigning heavy Forth implementation, numerical oracle work, native ARM64 assembly optimization, and skeptical independent verification to different models and providers.
- **Testing real applications and making the calls:** Running interactive CLI chats, connecting SillyTavern to `server.fs`, rejecting weak justifications, and ordering corrective assignments when reviews exposed gaps.

---

## 3. Model Selection by Assignment Type

Across the project's `90+` experiment directories, distinct model families played distinct roles:

- **Gemini 4 Neon / Carbon / Hydrogen (and Antigravity Gemini 4):** Primary SmolLM2 forward/generation (`007`, `007B`), exact rational/decimal oracle comparisons (`R001`), Apple M3 Max hardware research (`R002`), native Qwen kernels (`009H`, `009I.4D`, `009I.6`), SillyTavern compatibility (`010C.1`–`010C.2`), and release engineering (`011A`, `011B`, `011C`).
- **DeepSeek V4.1 Flash / V4 Flash / Flash Latest:** High-volume modular engine engineering (`009A`–`009C`), Qwen hybrid Gated DeltaNet + attention (`009D`–`009G.3`), native recurrent kernels (`009H.1`), contract safety (`009I.5A`–`009I.5B`), unified loading (`010A`), publication corrections (`011E`), final alpha.2 corrections/validation preparation (`012E`), and permanent tag-based release automation (`012F`).
- **OpenAI GPT-6.1 Terra, GPT-6.2 Sol, and GPT-6.2 Astra:** Independent reviews (`008A`, `008C`, `009HR.3`, `R001R`, `009I.5AR`), experimental 27B multi-token / CLI chat work (`009I.2B.3`–`009I.4A`), and `012C` runtime remediation implementation (`GPT-6.2 Astra`, interrupted twice by provider quota limits and handed off after report `47d8331`).
- **Kimi Pro Latest (`~moonshotai/kimi-pro-latest`):** `012C` recovery and evidence closeout after the Astra provider interruption; read-only follow-up audit, not a full production-source review or independent inference sign-off.
- **MiniMax-M4:** Rigorous verification and closure auditing (`009I.4R.2`, `009I.5A.4`, `009I.5B.R`, `009I.5C.R`, `009I.6.R`, `010A.R`, `010B.R`, `010C.2.R`, `011D`, `012D`, `R002B`, `R002E`, `R002V`).
- **Qwen4-35B-A3B (locally hosted via `llama-server`):** Skeptical release-claims audit (`009I.6.R2`), adversarial-review preservation/provenance (`012A`), and public-claims remediation (`012B`). Crucially, Qwen4 acted strictly as a *development reviewer/agent*; FORTHBrain does not yet implement Qwen4 model inference.

*(Note: Inkling has no documented contribution in the repository archives; Kimi Pro Latest is documented above for `012C` closeout. The `012A` adversarial review used a fictional Anthropic-researcher role-play framing; Anthropic did not commission, conduct, or author it. Claude/Anthropic models are prohibited by owner policy in `AGENTS.md` / `CLAUDE.md`.)*

---

## 4. Verification Discipline: Why AI Review Is Never Enough

An AI reviewer agreeing with an AI implementer proves nothing on its own. FORTHBrain relies on **observable, automated, independent checks**:

- **Forth stack invariants:** Explicit `depth` and `fdepth` assertions (`0 0`).
- **Exact mathematical oracles:** Python `fractions.Fraction` and high-precision `decimal.Decimal` references (`R001`) plus IEEE-754 NumPy checks (`009I.6.R`).
- **Contracted parity & negative injections:** Fault-injection tests proving validation harnesses actually catch sign flips, lane swaps, and NaN/overflow edge cases (`008D`, `009I.6.R`).
- **Pinned independent competitors:** Byte-for-byte token and logit comparisons against pinned `llama.cpp` `fe14cad5` compiled from source with `GGML_METAL=OFF`.
- **Clean-checkout & regression gating:** Isolated worktree builds (`011A`), the historical `375/375` mixed broad regression baseline (`011A`: Forth fixtures, synthetic oracle gates, incumbent-equivalence checks, and Python/llama.cpp comparisons in one count — not 375 independent model validations), and the `012E` full discovered regression suite with all supported models configured (results in `experiments/012e-alpha2-release-preparation/`).

---

## 5. Documented Failures, Mistakes, and Corrections

Preserving genuine failures is what turns AI-assisted logs into real engineering evidence:

1. **Overclaimed activation finding (`008` -> `008A`–`008D`):** The initial `008` report claimed `all_5_criteria_met` around `blk.22 elem=75`. Independent review (`GPT-6.1 Terra`) exposed missing Holm-Bonferroni correction and `Q8_1` `1e-37` reciprocal-overflow bugs (`F03`), and follow-up analysis showed `blk.22 elem=75` shifts neutral factual prompts in the same direction as sentiment prompts. The `008B`/`008D` errata withdrew `all_5_criteria_met` publicly.
2. **Negative autotuning result (`009`):** `src/autotune.fs` worked mechanically, yet selected a profile `~20.5%` slower than static native defaults—archived as a negative result rather than hidden.
3. **Host-contaminated benchmark (`009I.5C` -> `009I.5C.R`):** A reported `1.471×` batched GEMM speedup vanished to `1.036×` when MiniMax-M4 ran an isolated verification (`009I.5C.R`), proving host workload contamination and tightening pre/post host-snapshot rules.
4. **Misdiagnosed server crashes (`010B` -> `010B.1`):** DeepSeek's initial `010B` HTTP server crashed after one request and blamed Gforth `libcc`/mmap bugs. Takeover assignment `010B.1` traced the crashes to Forth `FILE*`/integer-`fd` confusion and reversed stack arguments, empirically disproved the claimed Gforth quirks, and built the reliable POSIX `fd` transport.
5. **Fixed-thread benchmark bias & wording traps (`009I.6.R2` -> `011A`):** Local `Qwen4-35B-A3B` flagged that comparing FORTHBrain vs. `llama.cpp` only at 10 threads understated `llama.cpp`'s 12–16 thread performance, exposed inconsistent decode denominators (`4.27` vs. `3.74` tok/s), and caught inaccurate "vectorized" wording on scalar binary64 system `exp` calls per element. Experiment `011A` resolved all three with a `{8, 10, 12, 16}` sweep and `benchmark-convention-errata.md`.
6. **Adversarial public review and correction cycle (`012A`–`012F`):** A recovered hostile review (GPT-6.3 Astra under a fictional Anthropic-researcher role-play; Anthropic not involved) led to public-claims remediation by local Qwen4 (`012B`), runtime remediation by OpenAI GPT-6.2 Astra (`012C`, interrupted twice by provider quota limits; Kimi Pro Latest closed out the evidence), independent verification by MiniMax-M4 (`012D`), final corrections/validation by DeepSeek Flash Latest (`012E`), and permanent tag-based release infrastructure plus recording the confirmed `$0.51` `012E` cost by DeepSeek Flash Latest (`012F`). Residual stale wording was corrected additively without rewriting experiment archives.

---

## 6. Real Development Costs & Limitations

AI-assisted development is not free, and incomplete accounting must never masquerade as a total:

- **Documented metered AI API lower bound (`2026-12-19`):** At least **`$311.78` USD** (`$86.45` USD confirmed in archived pre-`008` metadata + `$225.33` USD tracked since `008E`, `$215.43 + $2.56 + $1.55 + $1.05 + $1.69 + $2.54 + $0.51`; the `$0.51` `012E` charge was recorded by `012F` updating the prior unknown row without duplicate counting).
- **Domain registration (`2026-12-14`, kept separate from AI expenditure):** **`$67.40` USD** (`forthbrain.org`, Namecheap 5-year registration: `$66.40` + `$1.00` ICANN fee; domain privacy `$0.00`).
- **Combined documented subtotal:** **`$379.18` USD**.
- **What is excluded:** Unrecorded API gaps (`008`–`008D`, `009I.6.R`, `012F` where no reliable telemetry exists), subscription plans and allowances (Antigravity / Gemini; `012C` GPT-6.2 Astra; the subscription-based December 2026 adversarial review), local inference (`Qwen4-35B-A3B`, including `012A`/`012B`), Apple M3 Max hardware, electricity, and extensive human engineering hours.

### Limitations of the Methodology

Even disciplined multi-model workflows have real limits: models still produce subtle numerical-contract bugs, overstate prose without strict guardrails, and miss global architectural trade-offs unless a human keeps the system small, testable, and grounded in raw measurements. In FORTHBrain, AI multiplied implementation and verification throughput—while Forth's simplicity and human engineering discipline kept the system honest.
