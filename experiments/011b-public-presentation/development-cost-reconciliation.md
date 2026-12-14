# FORTHBrain 011B — Development Cost Reconciliation

**Cutoff date:** `2026-12-14`  
**Canonical ledger:** [`../../docs/development-costs.json`](../../docs/development-costs.json)  
**User-facing document:** [`../../docs/development-costs.md`](../../docs/development-costs.md)

---

## 1. Exact Arithmetic Reconciliation

1. **Owner-reported tracked metered API subtotal since experiment `008E`:**
   - Prior tracked subtotal (`008E` through `009I.5C`): **`$215.43` USD** (`owner_reported`)
   - Incremental MiniMax-M4 `009I.5C.R` verification review: **`$2.56` USD** (`owner_reported`)
   - Exact sum: `215.43 + 2.56` = **`$217.99` USD**
2. **Archived pre-`008` metered API reconstruction (`experiments/` metadata):**
   - `experiments/007d-native-attention/environment.json` (`2026-12-01T04:03Z`): `"reported_prior_project_spend_usd": 72.94` (cumulative snapshot prior to `007D`).
   - `experiments/008-activation-research/environment.json` (`2026-12-01T13:44Z`): `"reported_prior_project_spend_usd": 86.45` (cumulative snapshot prior to `008`).
   - Implied incremental delta between the two snapshots: `86.45 - 72.94` = **`$13.51` USD** (for `007D`).
   - **Non-overlapping pre-`008` amount:** **`$86.45` USD** (`confirmed`; `$72.94` is NOT added separately).
3. **Combined documented non-overlapping metered API lower bound:**
   - `86.45` (pre-`008`) `+ 217.99` (since `008E`) = **`$304.44` USD**

---

## 2. Explicitly Separated Unknown & Excluded Categories

- **Unknown metered API gap (`008`–`008D`):** No billing metadata archived between `$86.45` (`008` start) and the `$215.43` window starting at `008E` (includes `008`, `008A` `gpt-6.1-terra`, `008B`, `008C`, `008D`). Recorded as `null` (`unknown`).
- **Unknown `009I.6.R` cost:** MiniMax-M4's `009I.6.R` completion report omitted a confirmed dollar figure. Recorded as `null` (`unknown`).
- **Excluded non-API categories (never described as free):**
  - Subscription access (Antigravity / Gemini assignments `009I.5C`, `009I.6`, `010C.1`, `010C.2`, `011A`, `011B`).
  - Local inference (`Qwen4-35B-A3B` in `009I.6.R2`).
  - Hardware acquisition (`Apple M3 Max`, `128 GiB`).
  - Electricity & operating expenses.
  - Human engineering, architecture, testing, and review time by Chris Richards.
