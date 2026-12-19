# FORTHBrain Development Expenditure Accounting

**Accounting cutoff date:** `2026-12-19`  
**Machine-readable ledger:** [`docs/development-costs.json`](development-costs.json)  
**Reconciliation notes:** [`experiments/011b-public-presentation/development-cost-reconciliation.md`](../experiments/011b-public-presentation/development-cost-reconciliation.md), [`experiments/011c-final-publication-preparation/development-cost-update.md`](../experiments/011c-final-publication-preparation/development-cost-update.md), and [`experiments/012f-release-automation/REPORT.md`](../experiments/012f-release-automation/REPORT.md) (`012E` `$0.51` recorded without duplicate counting)

> **Summary statement:** **At least `$311.78` USD in documented metered AI API charges** (`$86.45` USD in earlier archives prior to experiment `008` + `$225.33` USD in tracked metered API expenditure since experiment `008E`, including the `011D` independent review, the `011E` OpenRouter DeepSeek V4 Flash Latest charge of `$1.05` recorded by `012B`, the `012C` recovery/closeout Kimi Pro Latest charge of `$1.69`, the `012D` MiniMax-M4 verification charge of `$2.54`, and the owner-confirmed `012E` DeepSeek Flash Latest charge of `$0.51` recorded by `012F`), plus **`$67.40` USD for the 5-year `forthbrain.org` domain registration** (kept separate from AI expenditure), for a **documented combined expenditure subtotal of `$379.18` USD**. This subtotal is **not** the complete cost of developing FORTHBrain: it explicitly excludes unrecorded API sessions (`008`–`008D`, `009I.6.R`, `012F`, and other unlogged sessions), subscription access and allowances (including `012C` implementation on OpenAI GPT-6.2 Astra, whose subscription allowance consumption is not an established dollar expenditure), local model computation (including `012A`/`012B` local Qwen4-35B-A3B), hardware acquisition, electricity, and human engineering time. The December 2026 adversarial public review preserved in `experiments/012a-adversarial-public-review/` ran on a subscription basis with no metered dollar cost recorded, and no figure is estimated for it. These totals are reported owner metadata, not an audited build price.

---

## 1. Cost Categories (Explicitly Separated)

| Category | Status in FORTHBrain Accounting |
|---|---|
| **A. Metered AI API charges** | Partially recorded: `$86.45` cumulative pre-`008` archive snapshot + `$225.33` owner-reported tracked subtotal since `008E` (incl. `011D`, `011E`, `012C` closeout, `012D`, and `012E` recorded by `012F`) = **`$311.78` USD** documented non-overlapping lower bound. |
| **B. Domain registration & infrastructure** | **`$67.40` USD** (`forthbrain.org`, Namecheap, `2026-12-14`, 5-year registration: `$66.40` registration + `$1.00` ICANN fees; domain privacy included at `$0.00`). Kept separate from AI expenditure. |
| **C. Subscription-based model access** | Used extensively (e.g. Antigravity / Gemini assignments `009I.5C`, `009I.6`, `010C.1`, `010C.2`, `011A`, `011B`, `011C`, and `012C` implementation on OpenAI GPT-6.2 Astra). **Not free**, and **not** converted into per-assignment dollar API figures or invented as dollar expenditure. |
| **D. Local model inference** | Used for `009I.6.R2`, `012A`, and `012B` (`Qwen4-35B-A3B` via local `llama-server` on Apple M3 Max), plus the owner-operated model host workloads. Zero metered API fee, but non-zero electricity, wear, and hardware utilization. |
| **E. Hardware acquisition** | Apple M3 Max (`16` cores, `128 GiB` unified memory) owned independently by Chris Richards; excluded from software/domain subtotals. |
| **F. Electricity and operating expenses** | Excluded / unquantified. |
| **G. Human time** | Extensive direction, architecture, testing, code review, and decision-making by Chris Richards; excluded / unquantified. |
| **H. Unknown or unrecorded API costs** | Any metered charges during unlogged windows (notably `008`–`008D`, `009I.6.R`, `012F`, or sessions without billing logs) remain **unknown** and are **never** silently estimated from current token prices. The `012F` session exposed no reliable session-cost telemetry, so no dollar figure is recorded or estimated for it; the earlier `012E` unknown row was updated in place to the owner-confirmed `$0.51` (recorded by `012F`) without duplicate counting. |

---

## 2. Verified & Reconstructed Ledger Summary

| Period / Record | Model / Scope | Amount (USD) | Basis | Verification Status | Source |
|---|---|---:|---|---|---|
| Pre-`007D` cumulative snapshot | Early kernel & SmolLM2 experiments (`001`–`007C`) | `72.94` | Cumulative *(superseded by `008` snapshot; do not add separately)* | `confirmed` (archived JSON) | `experiments/007d-native-attention/environment.json` |
| Pre-`008` cumulative snapshot | Experiments `001`–`007D` (includes the `$72.94` above + `$13.51` incremental delta for `007D`) | **`86.45`** | Cumulative (`001`–`007D`) | `confirmed` (archived JSON) | `experiments/008-activation-research/environment.json` |
| `008`–`008D` gap | `008`, `008A` (`gpt-6.1-terra`), `008B`, `008C`, `008D` | `unknown` | Unrecorded | `unknown` | No billing field archived |
| `008E` through `009I.5C` tracked subtotal | OpenRouter / OpenAI metered assignments since `008E` | **`215.43`** | Cumulative window (`008E`–`009I.5C`) | `owner_reported` | Owner-reported prior subtotal |
| `009I.5C.R` | `MiniMax-M4` (`openrouter/minimax/minimax-m4`) | **`2.56`** | Incremental assignment | `owner_reported` | Owner-reported review cost |
| `011D` | `MiniMax-M4` (`openrouter/minimax/minimax-m4`), OpenRouter — independent final publication verification (27 min 2 s, outcome B) | **`1.55`** | Incremental assignment | `owner_reported` | Owner-reported actual metered charge; adds bounded publication corrections |
| `011E` | `DeepSeek V4 Flash Latest` (`openrouter`), OpenRouter — final publication corrections | **`1.05`** | Incremental assignment | `owner_reported` | Owner-supplied amount; ledger row added by `012B` to close the completeness gap identified in the `011E` record |
| `012C` closeout | `Kimi Pro Latest` (`~moonshotai/kimi-pro-latest`), OpenRouter — recovery and evidence closeout after provider interruption | **`1.69`** | Incremental assignment | `owner_reported` | Owner-confirmed metered charge; no double counting |
| `012D` | `MiniMax-M4` (`openrouter/minimax/minimax-m4`), OpenRouter — independent final verification and release-readiness assessment | **`2.54`** | Incremental assignment | `owner_reported` | Owner-confirmed metered charge; no double counting |
| `012E` | `DeepSeek Flash Latest` (`~deepseek/deepseek-flash-latest`), OpenRouter via OpenCode — final corrections, validation, alpha.2 preparation | **`0.51`** | Incremental assignment | `owner_reported` | Owner-confirmed metered expenditure recorded by `012F` by updating the prior unknown `012E` row (no duplicate counting) |
| `012F` | `DeepSeek Flash Latest` (`~deepseek/deepseek-flash-latest`), OpenRouter via OpenCode — tag-based release infrastructure and alpha.2 release-material updates | `unknown` | Session metered API | `unknown` | Harness exposed no reliable session-cost telemetry; no figure estimated or invented; excluded from lower bound |
| **AI Metered Subtotal since `008E`** | `215.43 + 2.56 + 1.55 + 1.05 + 1.69 + 2.54 + 0.51` | **`225.33`** | Window subtotal (`>= 008E`) | `owner_reported` | Owner-confirmed arithmetic |
| `009I.6.R` | `MiniMax-M4` (`openrouter/minimax/minimax-m4`) | `unknown` | Unrecorded in completion report | `unknown` | `experiments/009i6r-cpu-optimization-closure/REPORT.md` |
| `009I.6.R2`, `012A`, `012B` | Local `Qwen4-35B-A3B` | `0.00` API (`excluded` local compute) | Local inference | `excluded` (non-API) | `009i6r2`, `012a`, `012b` records |
| `009I.6`, `011A`, `011B`, `011C`, `012C` implementation | Antigravity / Gemini; OpenAI GPT-6.2 Astra (`012C`) | `excluded` (subscription / allowance; no established dollar expenditure) | Subscription access | `excluded` (subscription) | `009i6`, `011a`, `011b`, `011c`, `012c` records |
| Adversarial public review (`012A` archive) | GPT-6.3 Astra (owner-reported, "High") | `excluded` (subscription; no metered cost known) | Subscription access | `excluded` (subscription) | `experiments/012a-adversarial-public-review/REVIEW-METHODOLOGY.md` |
| **Documented AI Metered Lower Bound** | `86.45` (pre-`008`) `+ 225.33` (since `008E`, incl. `011D`, `011E`, `012C` closeout, `012D`, and `012E` recorded by `012F`) | **`311.78`** | Lower bound across documented non-overlapping metered AI windows | `reconciled` (`confirmed` + `owner_reported`) | Reconciled in `development-cost-reconciliation.md`, `011E`, `012B`, `012E`, and `012F` |
| `forthbrain.org` domain (`2026-12-14`) | Namecheap 5-year registration (`$66.40` + `$1.00` ICANN; privacy `$0.00`) | **`67.40`** | Incremental infrastructure expense (non-AI) | `owner_reported` | Owner-provided checkout information |
| **Documented Combined Expenditure Subtotal** | `$311.78` (AI API) `+ $67.40` (domain registration) | **`379.18`** | Partial documented subtotal (AI API + domain only) | `reconciled` | Reconciled in `011C` `development-cost-update.md`, `011E`, `012B`, `012E`, and `012F` |

---

## 3. Accounting Rules

1. **No double-counting:** `$72.94` (`007D`) is strictly a subset of `$86.45` (`008`). Only `$86.45` enters the non-overlapping AI total.
2. **Keep domain registration separate from AI spend:** `$67.40` is an infrastructure/domain expense (`infrastructure_domain`), tracked separately from the `$311.78` metered AI API lower bound and combined only in the explicitly labeled `$379.18` combined subtotal.
3. **No silent estimation:** Missing API invoices (`008`–`008D`, `009I.6.R`, `012F`) are explicitly recorded as `unknown` (`null` in JSON), never backfilled with synthetic token estimates. Subscription-based sessions (including the `012A` adversarial review) are recorded as `excluded` with no dollar figure. The owner-confirmed `012E` `$0.51` figure was recorded by `012F` by updating that assignment's existing ledger row, not by adding a duplicate row.
4. **No misleading totals:** `$225.33`, `$311.78`, and `$379.18` must **never** be presented as "the complete cost of developing FORTHBrain."
5. **Subscriptions, local compute, and human time are not free:** Subscription fees, hardware depreciation, electricity, and human engineering hours are real costs excluded from the documented subtotal.
6. **Appending new entries:** Add new objects to `entries` in [`docs/development-costs.json`](development-costs.json) with an explicit `cost_basis` (`"incremental"` vs `"cumulative"`) and `verification_status`.
