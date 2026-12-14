# FORTHBrain Development Expenditure Accounting

**Accounting cutoff date:** `2026-12-14`  
**Machine-readable ledger:** [`docs/development-costs.json`](development-costs.json)  
**Reconciliation notes:** [`experiments/011b-public-presentation/development-cost-reconciliation.md`](../experiments/011b-public-presentation/development-cost-reconciliation.md)

> **Summary statement:** **At least `$217.99` USD in tracked metered AI API expenditure since experiment `008E`** (plus **`$86.45` USD** documented in earlier archives prior to experiment `008`, for at least **`$304.44` USD** in documented non-overlapping metered API charges), excluding unrecorded assignment windows (`008`–`008D`, `009I.6.R`, and other unlogged sessions), subscription-based model access, local model computation, hardware acquisition, electricity, and human engineering time.

---

## 1. Cost Categories (Explicitly Separated)

| Category | Status in FORTHBrain Accounting |
|---|---|
| **A. Metered API charges** | Partially recorded: `$86.45` cumulative pre-`008` archive snapshot + `$217.99` owner-reported tracked subtotal since `008E` = **`$304.44` USD** documented non-overlapping lower bound. |
| **B. Subscription-based model access** | Used extensively (e.g. Antigravity / Gemini assignments `009I.5C`, `009I.6`, `010C.1`, `010C.2`, `011A`, `011B`). **Not free**, and **not** converted into per-assignment dollar API figures. |
| **C. Local model inference** | Used for `009I.6.R2` (`Qwen4-35B-A3B` via local `llama-server` on Apple M3 Max). Zero metered API fee, but non-zero electricity, wear, and hardware utilization. |
| **D. Hardware acquisition** | Apple M3 Max (`16` cores, `128 GiB` unified memory) owned independently by Chris Richards; excluded from software API subtotals. |
| **E. Electricity and operating expenses** | Excluded / unquantified. |
| **F. Human time** | Extensive direction, architecture, testing, code review, and decision-making by Chris Richards; excluded / unquantified. |
| **G. Unknown or unrecorded API costs** | Any metered charges during unlogged windows (notably `008`–`008D`, `009I.6.R`, or sessions without billing logs) remain **unknown** and are **never** silently estimated from current token prices. |

---

## 2. Verified & Reconstructed Metered API Ledger Summary

| Period / Record | Model / Scope | Amount (USD) | Basis | Verification Status | Source |
|---|---|---:|---|---|---|
| Pre-`007D` cumulative snapshot | Early kernel & SmolLM2 experiments (`001`–`007C`) | `72.94` | Cumulative *(superseded by `008` snapshot; do not add separately)* | `confirmed` (archived JSON) | `experiments/007d-native-attention/environment.json` |
| Pre-`008` cumulative snapshot | Experiments `001`–`007D` (includes the `$72.94` above + `$13.51` incremental delta for `007D`) | **`86.45`** | Cumulative (`001`–`007D`) | `confirmed` (archived JSON) | `experiments/008-activation-research/environment.json` |
| `008`–`008D` gap | `008`, `008A` (`gpt-6.1-terra`), `008B`, `008C`, `008D` | `unknown` | Unrecorded | `unknown` | No billing field archived |
| `008E` through `009I.5C` tracked subtotal | OpenRouter / OpenAI metered assignments since `008E` | **`215.43`** | Cumulative window (`008E`–`009I.5C`) | `owner_reported` | Owner-reported prior subtotal |
| `009I.5C.R` | `MiniMax-M4` (`openrouter/minimax/minimax-m4`) | **`2.56`** | Incremental assignment | `owner_reported` | Owner-reported review cost |
| **Subtotal since `008E`** | `215.43 + 2.56` | **`217.99`** | Window subtotal (`>= 008E`) | `owner_reported` | Owner-confirmed arithmetic |
| `009I.6.R` | `MiniMax-M4` (`openrouter/minimax/minimax-m4`) | `unknown` | Unrecorded in completion report | `unknown` | `experiments/009i6r-cpu-optimization-closure/REPORT.md` |
| `009I.6.R2` | Local `Qwen4-35B-A3B` | `0.00` API (`excluded` local compute) | Local inference | `excluded` (non-API) | `experiments/009i6r2-local-release-claims-audit/REPORT.md` |
| `009I.6`, `011A`, `011B` | Antigravity / Gemini | `excluded` (subscription) | Subscription access | `excluded` (subscription) | `009i6`, `011a`, `011b` `REPORT.md` |
| **Documented Non-Overlapping Metered Lower Bound** | `86.45` (pre-`008`) `+ 217.99` (since `008E`) | **`304.44`** | Lower bound across documented non-overlapping metered windows | `reconciled` (`confirmed` + `owner_reported`) | Reconciled in `development-cost-reconciliation.md` |

---

## 3. Accounting Rules

1. **No double-counting:** `$72.94` (`007D`) is strictly a subset of `$86.45` (`008`). Only `$86.45` enters the non-overlapping total.
2. **No silent estimation:** Missing API invoices (`008`–`008D`, `009I.6.R`) are explicitly recorded as `unknown` (`null` in JSON), never backfilled with synthetic token estimates.
3. **No misleading totals:** `$217.99` (and `$304.44`) must never be presented as "the total cost of building FORTHBrain."
4. **Subscriptions and local models are not free:** Subscription fees, hardware depreciation, electricity, and human engineering hours are real costs excluded from the metered API subtotal.
5. **Appending new entries:** Add new objects to `entries` in [`docs/development-costs.json`](development-costs.json) with an explicit `cost_basis` (`"incremental"` vs `"cumulative"`) and `verification_status`.
