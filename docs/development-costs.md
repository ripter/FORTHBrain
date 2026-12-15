# FORTHBrain Development Expenditure Accounting

**Accounting cutoff date:** `2026-12-14`  
**Machine-readable ledger:** [`docs/development-costs.json`](development-costs.json)  
**Reconciliation notes:** [`experiments/011b-public-presentation/development-cost-reconciliation.md`](../experiments/011b-public-presentation/development-cost-reconciliation.md) and [`experiments/011c-final-publication-preparation/development-cost-update.md`](../experiments/011c-final-publication-preparation/development-cost-update.md)

> **Summary statement:** **At least `$307.04` USD in documented metered AI API charges** (`$86.45` USD in earlier archives prior to experiment `008` + `$220.59` USD in tracked metered API expenditure since experiment `008E`, including the `011D` independent review and the `011E` OpenRouter DeepSeek V4 Flash Latest charge of `$1.05` recorded by `012B`), plus **`$67.40` USD for the 5-year `forthbrain.org` domain registration** (kept separate from AI expenditure), for a **documented combined expenditure subtotal of `$374.44` USD**. This subtotal is **not** the complete cost of developing FORTHBrain: it explicitly excludes unrecorded API sessions (`008`–`008D`, `009I.6.R`, and other unlogged sessions), subscription-based model access, local model computation, hardware acquisition, electricity, and human engineering time. The `011E` correction session's OpenRouter DeepSeek charge is now recorded (`$1.05`, owner-supplied); the December 2026 adversarial public review preserved in `experiments/012a-adversarial-public-review/` ran on a subscription basis with no metered dollar cost recorded, and no figure is estimated for it. These totals are reported owner metadata, not an audited build price.

---

## 1. Cost Categories (Explicitly Separated)

| Category | Status in FORTHBrain Accounting |
|---|---|
| **A. Metered AI API charges** | Partially recorded: `$86.45` cumulative pre-`008` archive snapshot + `$220.59` owner-reported tracked subtotal since `008E` (incl. `011D` and the `011E` DeepSeek charge) = **`$307.04` USD** documented non-overlapping lower bound. |
| **B. Domain registration & infrastructure** | **`$67.40` USD** (`forthbrain.org`, Namecheap, `2026-12-14`, 5-year registration: `$66.40` registration + `$1.00` ICANN fees; domain privacy included at `$0.00`). Kept separate from AI expenditure. |
| **C. Subscription-based model access** | Used extensively (e.g. Antigravity / Gemini assignments `009I.5C`, `009I.6`, `010C.1`, `010C.2`, `011A`, `011B`, `011C`). **Not free**, and **not** converted into per-assignment dollar API figures. |
| **D. Local model inference** | Used for `009I.6.R2` (`Qwen4-35B-A3B` via local `llama-server` on Apple M3 Max). Zero metered API fee, but non-zero electricity, wear, and hardware utilization. |
| **E. Hardware acquisition** | Apple M3 Max (`16` cores, `128 GiB` unified memory) owned independently by Chris Richards; excluded from software/domain subtotals. |
| **F. Electricity and operating expenses** | Excluded / unquantified. |
| **G. Human time** | Extensive direction, architecture, testing, code review, and decision-making by Chris Richards; excluded / unquantified. |
| **H. Unknown or unrecorded API costs** | Any metered charges during unlogged windows (notably `008`–`008D`, `009I.6.R`, or sessions without billing logs) remain **unknown** and are **never** silently estimated from current token prices. |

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
| **AI Metered Subtotal since `008E`** | `215.43 + 2.56 + 1.55 + 1.05` | **`220.59`** | Window subtotal (`>= 008E`) | `owner_reported` | Owner-confirmed arithmetic |
| `009I.6.R` | `MiniMax-M4` (`openrouter/minimax/minimax-m4`) | `unknown` | Unrecorded in completion report | `unknown` | `experiments/009i6r-cpu-optimization-closure/REPORT.md` |
| `009I.6.R2` | Local `Qwen4-35B-A3B` | `0.00` API (`excluded` local compute) | Local inference | `excluded` (non-API) | `experiments/009i6r2-local-release-claims-audit/REPORT.md` |
| `009I.6`, `011A`, `011B`, `011C` | Antigravity / Gemini | `excluded` (subscription) | Subscription access | `excluded` (subscription) | `009i6`, `011a`, `011b`, `011c` `REPORT.md` |
| Adversarial public review (`012A` archive) | GPT-6.3 Astra (owner-reported, "High") | `excluded` (subscription; no metered cost known) | Subscription access | `excluded` (subscription) | `experiments/012a-adversarial-public-review/REVIEW-METHODOLOGY.md` |
| **Documented AI Metered Lower Bound** | `86.45` (pre-`008`) `+ 220.59` (since `008E`, incl. `011D` and `011E`) | **`307.04`** | Lower bound across documented non-overlapping metered AI windows | `reconciled` (`confirmed` + `owner_reported`) | Reconciled in `development-cost-reconciliation.md`, `011E`, and the `012B` correction matrix |
| `forthbrain.org` domain (`2026-12-14`) | Namecheap 5-year registration (`$66.40` + `$1.00` ICANN; privacy `$0.00`) | **`67.40`** | Incremental infrastructure expense (non-AI) | `owner_reported` | Owner-provided checkout information |
| **Documented Combined Expenditure Subtotal** | `$307.04` (AI API) `+ $67.40` (domain registration) | **`374.44`** | Partial documented subtotal (AI API + domain only) | `reconciled` | Reconciled in `011C` `development-cost-update.md`, `011E`, and the `012B` correction matrix |

---

## 3. Accounting Rules

1. **No double-counting:** `$72.94` (`007D`) is strictly a subset of `$86.45` (`008`). Only `$86.45` enters the non-overlapping AI total.
2. **Keep domain registration separate from AI spend:** `$67.40` is an infrastructure/domain expense (`infrastructure_domain`), tracked separately from the `$307.04` metered AI API lower bound and combined only in the explicitly labeled `$374.44` combined subtotal.
3. **No silent estimation:** Missing API invoices (`008`–`008D`, `009I.6.R`) are explicitly recorded as `unknown` (`null` in JSON), never backfilled with synthetic token estimates. Subscription-based sessions (including the `012A` adversarial review) are recorded as `excluded` with no dollar figure.
4. **No misleading totals:** `$220.59`, `$307.04`, and `$374.44` must **never** be presented as "the complete cost of developing FORTHBrain."
5. **Subscriptions, local compute, and human time are not free:** Subscription fees, hardware depreciation, electricity, and human engineering hours are real costs excluded from the documented subtotal.
6. **Appending new entries:** Add new objects to `entries` in [`docs/development-costs.json`](development-costs.json) with an explicit `cost_basis` (`"incremental"` vs `"cumulative"`) and `verification_status`.
