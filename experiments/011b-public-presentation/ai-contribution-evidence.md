# FORTHBrain 011B — AI Contribution Evidence Ledger

**Purpose:** Traceable per-assignment evidence backing [`../../AI-DEVELOPMENT.md`](../../AI-DEVELOPMENT.md). Only model identities explicitly recorded in `experiments/*/REPORT.md`, `environment.json`, commit logs, or runtime-verified sessions are attributed.

---

## 1. Per-Model Summary

| Model / Family | Provider / Runtime | Verified Assignments | Contribution Summary & Outcome |
|---|---|---|---|
| **Gemini 4 Neon** (`openrouter/google/gemini-4-neon`, Antigravity `Gemini 4 Neon High`) | OpenRouter / Antigravity subscription | `007`, `007B`, `R001`, `R002` (`research/m3-max-optimization-r002`), `009I.6`, `011B` | Core SmolLM2 forward/generation (`007`, `007B`), exact mathematical oracles & reference profile (`R001`), M3 Max tiled BF16/FP16 GEMM (`R002`), native elementwise kernels (`009I.6`, verified by `009I.6.R`), 011B presentation & privacy audit. |
| **Gemini 4 Carbon** (`openrouter/~google/gemini-carbon-latest`, `Gemini 4 Carbon Medium`) | OpenRouter / Antigravity | `009H`, `009I.3A.1`, `009I.4D` | Qwen native acceleration (`009H`, later remediated in `009HR.1`–`009HR.3`), terminal rendering (`009I.3A.1`), batched prefill (`009I.4D`, core-count typo fixed in `009I.6.R`). |
| **Gemini 4 Hydrogen** (`openrouter/~google/gemini-hydrogen-latest`) | OpenRouter | `009I.2A.2` | 27B Q8 recurrent compatibility (`009i2a2/REPORT.md`). |
| **Gemini (Antigravity / Gemini 4 track, sub-variant unspecified)** | Antigravity subscription | `009I.5C`, `010C.1`, `010C.2`, `011A` | Batched GEMM integration (`009I.5C`, contaminated 1.471× benchmark discredited by `009I.5C.R`), SillyTavern compat (`010C.1`), dynamic `32K` context (`010C.2`, verified `010C.2.R`), release engineering (`011A`, `375/375` regression). |
| **DeepSeek V4.1 Flash 1017** (`openrouter/deepseek/deepseek-v4.1-flash-1017`) | OpenRouter (OpenCode) | `008E`, `009`, `009A`, `009A.1`, `009B`, `009C`, `009D`, `009E`, `009F`, `009G.1`, `009I.4R.1` | Final acceptance (`008E`), negative autotuner (`009`), modularity (`009A`–`009C`), Qwen hybrid engine (`009D`–`009G.1`), perf remediation (`009I.4R.1`). |
| **DeepSeek V4 Flash / Flash Latest** (`openrouter/~deepseek/deepseek-v4-flash-latest`, `~deepseek/deepseek-flash-latest`) | OpenRouter (OpenCode) | `009G.2`, `009G.3`, `009H.1`, `009HR.1`, `009HR.2`, `009I.1`, `009I.2A`, `009I.2A.1`, `009I.3A`, `009I.3A.2`, `009I.4R.3`, `009I.5A`, `009I.5A.1`, `009I.5B`, `010A`, `010A.1`, `010B` *(incomplete)*, `H001`, `R002P`, `R002S` | Qwen execution/CLI (`009G.2`–`009G.3`), native recurrent (`009H.1`), 27B foundations (`009I.1`–`009I.2A.1`), contract safety (`009I.5A`–`009I.5B`), unified loading (`010A`–`010A.1`), workspace housekeeping (`H001`), R002 prep (`R002P`, `R002S`). **Unsuccessful/incomplete:** `010B` server had `FILE*`/fd and Forth stack bugs handed off to `010B.1`. |
| **OpenAI GPT-6.1 Terra** (`openai/gpt-6.1-terra`) | OpenAI API | `008A`, `008C` | Independent activation-research review (`008A`) & remediation verification (`008C`); flagged `Q8_1` overflow/NaN (`F03`), multiplicity (`F02`), archive protection (`F10`). |
| **OpenAI GPT-6.2 Sol** (`openai/gpt-6.2-sol`) | OpenAI API | `009HR.3`, `009I.2B.3`, `009I.2B.3A`, `009I.2B.4`, `009I.3`, `009I.4A`, `009I.5A.2`, `009I.5A.3`, `009I.5A.5`, `009I.5AR`, `R001R` | Independent verification (`009HR.3`, `R001R`, `009I.5AR`), contract safety completion (`009I.5A.2`–`009I.5A.5`), 27B experimental chat (`009I.2B.3`–`009I.3`), perf characterization (`009I.4A`). |
| **MiniMax-M4** (`openrouter/minimax/minimax-m4`) | OpenRouter (OpenCode) | `009I.4R.2`, `009I.5A.4`, `009I.5A.6`, `009I.5B.R`, `009I.5C.R`, `009I.6.R`, `010A.R`, `010A.2`, `010B.R`, `010C.2.R`, `R002B`, `R002E`, `R002V` | Independent verification & closure auditing; discredited contaminated `009I.5C`, flagged blockers `RB-1`–`RB-5`, issued `R002E` errata. `$2.56` confirmed cost for `009I.5C.R`. |
| **Qwen4-35B-A3B** (`Qwen4-35B-A3B-UD-Q8_K_XL.gguf`) | Local `llama-server` (Apple M3 Max) | `009I.6.R2` | Skeptical release-claims audit (development reviewer only; NOT an implemented FORTHBrain inference model). |

---

## 2. Checked Unsubstantiated / Unrecorded Records

- **Kimi / Inkling:** `git grep -i kimi` and `git grep -i inkling` returned **`0` hits** across the repository. Not claimed.
- **Experiments without explicit model attribution in `REPORT.md`:** `001`, `001A`, `002`, `003`, `003A`, `004`, `005`, `006`, `007A`, `007C`, `007D`, `008`, `008B`, `008D`, `009HR`, `009I.2B`, `009I.4C`, `009I.4D.1`, `009I.4R`, `010B.1`, `010B.2`, `010B.3`, `010B.4`, `R001M`. *(Note: `007D` and `008` `environment.json` record `"primary_coding_model": "openrouter/google/gemini-4-neon"`, while `REPORT.md` omitted it.)*
