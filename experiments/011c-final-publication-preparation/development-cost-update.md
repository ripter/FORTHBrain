# FORTHBrain 011C — Development Cost Update & Reconciliation

**Cutoff date:** `2026-12-14`  
**Canonical machine-readable ledger:** [`docs/development-costs.json`](../../docs/development-costs.json)  
**Mirrored website ledger:** [`site/data/development-costs.json`](../../site/data/development-costs.json) *(byte-identical)*  
**Public accounting document:** [`docs/development-costs.md`](../../docs/development-costs.md)

---

## 1. Separated Expenditure Reconciliation

| Category | Item | Amount (USD) | Basis & Source |
|---|---|---:|---|
| **Metered AI API (Pre-`008`)** | Cumulative archive snapshot (`001`–`007D`) | `$86.45` | Confirmed (`experiments/008-activation-research/environment.json`; supersedes `$72.94` subset in `007D`) |
| **Metered AI API (`>= 008E`)** | Tracked subtotal (`$215.43` `008E`–`009I.5C` + `$2.56` `009I.5C.R`) | `$217.99` | Owner-reported non-overlapping metered subtotal |
| **Documented AI API Lower Bound** | `$86.45 + $217.99` | **`$304.44`** | Reconciled metered AI API lower bound |
| **Domain Registration (`infrastructure_domain`)** | `forthbrain.org` (Namecheap, `2026-12-14`, 5-year registration: `$66.40` registration + `$1.00` ICANN fee; privacy `$0.00`) | **`$67.40`** | Owner-provided checkout information (kept separate from AI spend; no registrar screenshots or payment details committed) |
| **Combined Documented Subtotal** | `$304.44` (AI API) + `$67.40` (Domain) | **`$371.84`** | Partial documented subtotal (`is_complete_project_cost: false`) |

---

## 2. Excluded & Unknown Cost Categories (Preserved)

`$371.84` USD is **explicitly not** the complete cost of developing FORTHBrain. Every public mention preserves the disclosure of excluded/unknown costs:
- Unrecorded metered API windows (`008`–`008D` incl. `gpt-6.1-terra`, `009I.6.R`, and any unlogged sessions).
- Subscription-based model access (Antigravity / Gemini assignments `009I.5C`, `009I.6`, `010C.1`, `010C.2`, `011A`, `011B`, `011C`).
- Local model inference (`Qwen4-35B-A3B` in `009I.6.R2`).
- Hardware acquisition (Apple M3 Max `128 GiB`).
- Electricity and operating expenses.
- Human engineering, architecture, testing, and review time (Chris Richards).
