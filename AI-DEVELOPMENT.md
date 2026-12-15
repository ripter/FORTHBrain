# AI-Assisted Development Transparency

FORTHBrain was built through an explicit, owner-directed human–AI engineering workflow. Chris Richards—the project creator, architect, and copyright holder—did not write every line of code manually, nor was FORTHBrain autonomously invented or self-directed by AI agents.

This document explains how responsibilities were divided, which AI models and providers actually participated, how claims and numerical correctness were verified, and where AI assistance failed or required correction.

---

## 1. Human Direction vs. AI Contribution

### The Project Owner's Role (Chris Richards)

Every foundational engineering and research decision came from the project owner:

- **Vision and architecture:** Establishing FORTHBrain as a programmable neural computer rather than a black-box chatbot, separating the portable engine (`forthbrain.fs`), architecture packages, hardware backends, and applications.
- **Language choice:** Choosing Forth (Gforth 1.0.2) and Forth-authored native assembly generators so operations, stacks, and buffers stay directly inspectable.
- **Constraints and discipline:** Defining `AGENTS.md` rules (no wrapping C/GGML kernels as Forth implementations, immutable historical `experiments/` archives, preserving failed attempts, strict stack-balance and numerical contracts).
- **Assignment design and model selection:** Scoping bounded implementation, optimization, and independent verification tasks, and assigning specific models (cloud API, subscription, or local `llama-server`) to each role.
- **Practical testing and final authority:** Running live applications (interactive CLI, standalone server with SillyTavern, 27B chat), reviewing audit evidence, ordering corrective assignments, and holding sole authority over releases and publication.

### AI Models' Documented Contributions

Across bounded assignments (`001`–`011C`, `R001`, `R002`, `H001`), AI models assisted with:

- **Implementation:** Forth engine words, GGUF parser/tokenizer, chat serializers, OpenAI-compatible HTTP/SSE server, CLI, and test suites.
- **Forth-authored native code generation:** ARM64 NEON/SDOT/BF16/FP16 machine-code encoders and batched GEMM / elementwise dispatch.
- **Numerical analysis:** Exact rational/decimal oracle comparisons (`R001`), boundary overflow/NaN contract design (`008B`–`008D`), and decode denominator reconciliation (`011A`).
- **Independent verification:** Writing adversarial differential probes, reproducing benchmarks, auditing release claims skeptically, and finding defects in prior agents' work.
- **Documentation and release engineering:** Experiment reports, additive errata, installation/model guides, privacy audits, and public presentation materials.

---

## 2. Engineering Workflow

FORTHBrain's workflow was developed and directed by the owner specifically to prevent unverified AI claims from silently becoming project doctrine:

1. **Bounded specification:** Define exact scope, acceptance criteria, numerical tolerances, and non-goals for an assignment.
2. **Model assignment:** Select an implementation model or an independent reviewer model (typically a different model family or provider than the implementer).
3. **Raw evidence preservation:** Archive logs, host snapshots, CSVs/JSONs, and negative results under `experiments/<id>/`.
4. **Automated & oracle verification:** Validate Forth stack balance (`depth` / `fdepth`), byte-exact portable-vs-native parity where contracted, Python IEEE-754 / exact rational oracles, and regression suites (`375/375` mixed regression baseline in `011A` — Forth fixtures, synthetic oracle gates, incumbent-equivalence checks, and Python/llama.cpp comparisons counted in one total; no external replication exists).
5. **Committed milestones:** Commit verified milestones explicitly on `main` without altering prior experiment archives.
6. **Independent adversarial review:** Have a separate model audit implementation claims, benchmark fairness, and numerical bounds (for example `008A`, `009HR.3`, `R001R`, `009I.6.R`, `009I.6.R2`).
7. **Corrective assignments and additive errata:** When reviews uncover bugs, host-contaminated benchmarks, or overstated conclusions, open a new bounded assignment and publish an additive erratum rather than rewriting history.

> **Verification principle:** AI review alone **never** guarantees correctness. Repeatable tests, independent mathematical oracles, raw benchmark logs, and observable execution outputs are the primary evidence.

---

## 3. Verified AI Model Contributor Inventory

The table below recovers model identities strictly from archived `experiments/` reports, `environment.json` metadata, commit records, and runtime-verified sessions. **Note the distinction between development agents and neural workloads:** for example, `Qwen4-35B-A3B` served locally as an independent *audit reviewer* in `009I.6.R2`; FORTHBrain does **not** implement Qwen4 model inference.

| Model / Family (As Documented) | Provider / Execution | Documented Assignments | Primary Role & Outcome | Evidence / Verification Status |
|---|---|---|---|---|
| **Gemini 4 Neon** (`openrouter/google/gemini-4-neon`, Antigravity `Gemini 4 Neon High`) | OpenRouter (early) & Antigravity subscription (`009I.6`, `011B`, `011C`) | `007`, `007B`, `R001`, `R002` (worktree), `009I.6`, `011B`, `011C` | Primary implementation & hardware research: SmolLM2 forward/generation, R001 exact oracles, R002 M3 Max optimization (`research/m3-max-optimization-r002`), native elementwise kernels, 011B presentation & privacy audit, 011C branding & publication preparation. | Documented in `REPORT.md` / `environment.json`; `009I.6` independently verified (`009I.6.R`). |
| **Gemini 4 Carbon** (`openrouter/~google/gemini-carbon-latest`, `Gemini 4 Carbon Medium`) | OpenRouter / Antigravity | `009H`, `009I.3A.1`, `009I.4D` | Qwen native acceleration (`009H`), terminal rendering (`009I.3A.1`), batched prefill (`009I.4D`). | Documented in `REPORT.md`; `009H` remediated in `009HR.1`–`009HR.3`; `009I.4D` core-count typo corrected in `009I.6.R`. |
| **Gemini 4 Hydrogen** (`openrouter/~google/gemini-hydrogen-latest`) | OpenRouter | `009I.2A.2` | 27B Q8 recurrent compatibility. | Documented in `009i2a2` `REPORT.md`. |
| **Gemini (Antigravity / Gemini 4 track, sub-variant unspecified)** | Antigravity subscription | `009I.5C`, `010C.1`, `010C.2`, `011A` | Batched GEMM integration (`009I.5C`, whose contaminated 1.471× benchmark was rejected by `009I.5C.R` and superseded cleanly), SillyTavern conversation compatibility (`010C.1`), dynamic context capacity (`010C.2`), public release engineering (`011A`). | Documented in `REPORT.md`; `010C.2` verified (`010C.2.R`); `011A` verified `375/375` mixed regression suite. |
| **DeepSeek V4.1 Flash 1017 / V4 Flash / Flash Latest** (`openrouter/deepseek/deepseek-v4.1-flash-1017`, `~deepseek/deepseek-v4-flash-latest`, `~deepseek/deepseek-flash-latest`) | OpenRouter (via OpenCode) | `008E`, `009`–`009G.3`, `009H.1`, `009HR.1`–`009HR.2`, `009I.1`–`009I.2A.1`, `009I.3A`, `009I.3A.2`, `009I.4R.1`, `009I.4R.3`, `009I.5A`–`009I.5A.1`, `009I.5B`, `010A`–`010A.1`, `010B` *(incomplete)*, `H001`, `R002P`, `R002S` | Extensive Forth implementation: modularity (`009A`–`009C`), Qwen hybrid engine (`009D`–`009G.3`), native recurrent (`009H.1`), contract safety (`009I.5A`–`009I.5B`), unified loading (`010A`). **Incomplete/handed off:** `010B` HTTP server had `FILE*`/fd and Forth stack bugs and was handed off to `010B.1` (`experiments/010b1-server-foundation/REPORT.md`). | Documented in `REPORT.md` files; negative `009` autotuning result preserved; `010B` failure documented in `010B.1`. |
| **OpenAI GPT-6.1 Terra** (`openai/gpt-6.1-terra`) | OpenAI API | `008A` (review), `008C` (verification) | Independent review & remediation verification of Experiment 008 activation research; flagged `Q8_1` overflow/NaN and multiplicity/statistical defects. | Documented in `008b` `REPORT.md` and `008c` `environment.json`. |
| **OpenAI GPT-6.2 Sol** (`openai/gpt-6.2-sol`) | OpenAI API | `009HR.3`, `009I.2B.3`, `009I.2B.3A`, `009I.2B.4`, `009I.3`, `009I.4A`, `009I.5A.2`, `009I.5A.3`, `009I.5A.5`, `009I.5AR`, `R001R` | Independent verification (`009HR.3`, `R001R`, `009I.5AR`), contract safety completion (`009I.5A.2`–`009I.5A.5`), experimental 27B multi-token/generation/CLI chat (`009I.2B.3`–`009I.3`), performance characterization (`009I.4A`). | Documented in `REPORT.md` files. |
| **MiniMax-M4** (`openrouter/minimax/minimax-m4`) | OpenRouter (via OpenCode) | `009I.4R.2`, `009I.5A.4`, `009I.5A.6`, `009I.5B.R`, `009I.5C.R`, `009I.6.R`, `010A.R`, `010A.2`, `010B.R`, `010C.2.R`, `R002B`, `R002E`, `R002V` | Independent verification & release-closure auditor across CPU optimization, strict parity, batched GEMM, unified loading, server, and dynamic context; caught contaminated `009I.5C` runs, identified release blockers `RB-1`–`RB-5`, and issued `R002E` numerical errata. | Documented in `REPORT.md` files; `$2.56` confirmed metered cost for `009I.5C.R` (`009I.6.R` dollar figure unrecorded in report). |
| **Qwen4-35B-A3B** (`Qwen4-35B-A3B-UD-Q8_K_XL.gguf`) | Local `llama-server` (Apple M3 Max GPU-offloaded, port `8080`) | `009I.6.R2` | Skeptical release-claims audit: verified arithmetic from raw logs, challenged fixed-10-thread `llama.cpp` fairness, caught X2 decode denominator discrepancy (`4.27` vs `3.74`), caught scalar-`libm` wording trap. | Runtime-verified in `009i6r2` `REPORT.md` §2. Local compute (no metered API fee). |

### Unsubstantiated or Unrecorded Records

- **Kimi / Inkling:** Searched across all tracked files and commit logs (`0` mentions found). No participation is claimed.
- **Unrecorded early/interim assignments:** Model identities were not explicitly recorded in `REPORT.md` for `001`–`006`, `007A`, `007C`, `007D`, `008`, `008B`, `008D`, `009HR`, `009I.2B`, `009I.4C`, `009I.4D.1`, `009I.4R`, `010B.1`–`010B.4`, and `R001M`. For the complete per-experiment recovery ledger, see [`experiments/011b-public-presentation/ai-contribution-evidence.md`](experiments/011b-public-presentation/ai-contribution-evidence.md). *(Additive correction, `012B`: for `007D` and `008` specifically, the archived `environment.json` files record `"primary_coding_model": "openrouter/google/gemini-4-neon"` even though the `REPORT.md` files omitted attribution; these two assignments are therefore recorded, not unrecorded, and are covered by the Gemini 4 Neon row above.)*
- **Inventory cutoff and non-development review:** This inventory is current as of the `012B` remediation (`2026-12-15`). The December 2026 adversarial public review preserved in [`experiments/012a-adversarial-public-review/`](experiments/012a-adversarial-public-review/) was performed by GPT-6.3 Astra (owner-reported, High reasoning effort, subscription access with no metered dollar cost recorded) under a fictional Anthropic-researcher role-play framing; Anthropic did not commission, conduct, or participate, and this review is a public-review artifact rather than a development assignment, so it is not listed as a contributor above. Its finding register and dispositions are in [`experiments/012a-adversarial-public-review/finding-disposition.md`](experiments/012a-adversarial-public-review/finding-disposition.md).

---

## 4. Model Authorization Policy

[`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), and [`.claude/settings.json`](.claude/settings.json) document an explicit project-owner policy prohibiting Claude and Anthropic models or subagents from participating in FORTHBrain development, testing, review, or documentation. This policy is preserved unchanged in the repository.

---

## 5. Related Documentation

- [`docs/development-costs.md`](docs/development-costs.md) and [`docs/development-costs.json`](docs/development-costs.json) — Development expenditure accounting and machine-readable ledger.
- [`docs/development-history.md`](docs/development-history.md) — Public narrative of technical milestones, failures, and corrections.
- [`docs/announcements/ai-assisted-development-article.md`](docs/announcements/ai-assisted-development-article.md) — Long-form article on the multi-model workflow.
- [`experiments/011b-public-presentation/ai-contribution-evidence.md`](experiments/011b-public-presentation/ai-contribution-evidence.md) — Full per-experiment evidence table.
