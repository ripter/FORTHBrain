# Scientific Erratum — Experiments 007C, 007D, and 008

**Issued:** Experiment 008B (Review Remediation)  
**Basis:** Independent review in `experiments/008a-independent-review/` (commit `9aaac83fe10c77da3a2855675a7783766f63d5db`) and independent recalculation in `experiments/008b-review-remediation/statistical-correction.py`.  
**Archive integrity:** Historical experiment archives (`experiments/001-dot-product/` through `experiments/008a-independent-review/`) are preserved unmodified. This erratum corrects public reporting without silently rewriting historical records.

---

## 1. Experiment 008 — Misidentified Runner-Up Interventions (Finding F01)

### Incorrect original statements

- `experiments/008-activation-research/REPORT.md` line 25:
  > *"Runner-up `blk.22 elem=696` also generalized (`mean Δlogit = -0.3092`, 95% CI `[-0.340, -0.278]`, `31/32` consistent), indicating a distributed layer-22 cluster rather than a single isolated neuron."*
- `experiments/008-activation-research/REPORT.md` lines 49–50:
  > *"Dev Runner-Up 2 (`blk.22 e696 ADD +1.1076 ALL`) | `-0.3092` | `[-0.3401, -0.2783]` ... `31/32 (96.9%)`"*  
  > *"Dev Runner-Up 3 (`blk.22 e662 ADD -0.1566 ALL`) | `-0.0822` | `[-0.0993, -0.0643]` ... `30/32 (93.8%)`"*
- `experiments/008-activation-research/REPORT.md` line 81:
  > *"multiple layer-22 units (`elem=75, 696, 524`) show similar causal effects"*
- `bench/run-activation-research.py` line 602 comment:
  > *"largest bidirectional swing (`|push_pos - push_neg|` for additive, or `|mean_d_logit|` for mul)"* — the code actually sorted by individual single-arm `abs(mean_d_logit)`.

### Corrected attribution (verified directly from archived `intervention-results.csv`, `held-out-results.json`, and 760-row replay)

In `bench/run-activation-research.py` (lines 603–622), dev selection filtered candidate rows by non-identity, `mean_d_pvalid >= -0.10`, and same sign on `pos_first` and `neg_first`, then sorted by `|mean_d_logit|` and took the top 3 distinct `(blk, elem)` pairs. `held-out-results.json` stored only generic labels `"dev_top2"` and `"dev_top3"` without repeating `(blk, elem, op, pol, val)`, and the Experiment 008 report mistakenly wrote discovery ranks 2 (`e696`) and 1 (`e662`) instead of actual dev ranks 2 (`e524`) and 3 (`e801`).

| Condition | Dataset Split | Layer (`blk`) | Element (`elem`) | Operation | Strength (`val`) | Token Policy | Dev `mean Δlogit` (24 prompts, 6 fam.) | Held-Out `mean Δlogit` (32 prompts, 8 fam.) | Held-Out Family 95% CI | Direction Consistency |
|---|---|---:|---:|---|---:|---|---:|---:|---|---|
| **Frozen Primary** (`dev_rank 1`, `disc_rank 3`) | Dev -> Held-out | `22` | `75` | `ADD` | `+2.5653` (`+3σ` toward neg) | `ACT-POS-ALL` | `-0.63003` | **`-0.626304`** | `[-0.668589, -0.587751]` | `32/32` neg (`100%`) |
| **Frozen Opposite** | Held-out | `22` | `75` | `ADD` | `-2.5653` (`-3σ`) | `ACT-POS-ALL` | `+0.58932` | **`+0.586327`** | `[+0.525256, +0.642186]` | `32/32` pos (`100%` opp) |
| **Frozen Identity** | Held-out | `22` | `75` | `ADD` | `0.0` | `ACT-POS-ALL` | `0.00000` | **`0.000000`** | `[0.0, 0.0]` | exact |
| **Actual Dev Runner-Up 2** (`dev_top2`, `disc_rank 5`) | Dev -> Held-out | `22` | **`524`** | **`MUL`** | **`3.0`** | **`ACT-POS-EXACT`** | `-0.29773` | **`-0.309205`** | `[-0.340101, -0.278302]` | `31/32` neg (`96.9%`) |
| **Actual Dev Runner-Up 3** (`dev_top3`, `disc_rank 7`) | Dev -> Held-out | `22` | **`801`** | **`MUL`** | **`3.0`** | **`ACT-POS-EXACT`** | `-0.07534` | **`-0.082157`** | `[-0.099347, -0.064318]` | `30/32` neg (`93.8%`) |
| *Wrongly named in 008 Report* (`disc_rank 2`, actual `dev_rank 5`) | Held-out replay | `22` | `696` | `ADD` | `+1.1076` | `ACT-POS-ALL` | `+0.06226` | **`+0.052466`** | `[+0.023614, +0.080080]` | `25/32` pos (`7/32` neg) |
| *Wrongly named in 008 Report* (`disc_rank 1`, failed dev sign filter) | Held-out replay | `22` | `662` | `ADD` | `-0.1566` | `ACT-POS-ALL` | `-0.00154` | **`-0.005154`** | `[-0.032459, +0.016309]` | `17/32` neg (`15/32` pos) |

**Corrected interpretation:** Multiple layer-22 SwiGLU elements (`blk.22/e75`, `blk.22/e524`, and smaller `blk.22/e801`) exhibit reproducible shifts on this two-token choice-logit metric, with `e524` and `e801` tested under `MUL 3.0 ACT-POS-EXACT` rather than `ADD ALL`. The originally reported `e696` and `e662` held-out numbers are withdrawn.

---

## 2. Experiment 008 — Missing Holm–Bonferroni Correction & Preregistration Claim (Findings F02, F07)

### Incorrect original statements

- `experiments/008-activation-research/REPORT.md` line 18 & `held-out-results.json` line 129:
  > *"Passed all 5 predeclared acceptance criteria (`all_5_criteria_met: true`)"*
- `experiments/008-activation-research/research-protocol.md` line 3 & Section 5 Criterion 3:
  > *"Written prior to candidate discovery and held-out evaluation"* and *"Holm-Bonferroni adjusted across top tested candidates"*.

### Correction

1. **Holm–Bonferroni was not implemented in Experiment 008.** `bench/run-activation-research.py:697–725` checked only whether the primary arm's unadjusted 95% bootstrap CI excluded `0` and whether its point estimate exceeded the largest absolute control mean. **The claim `all_5_criteria_met: true` as preregistered is withdrawn.**
2. **Retrospective statistical correction (`experiments/008b-review-remediation/statistical-correction-results.json`):**
   - Original Experiment 008 per-prompt held-out observations and family means were not archived; per-family analyses use the deterministic 760-row replay in `experiments/008a-independent-review/replay-prompt-scores.csv` (verified to match archived aggregates to `< 1e-12`).
   - Using the protocol-indicated held-out family of `m = 3` distinct dev-selected candidates (`H1`: `blk.22/e75 ADD +2.5653 ALL`, `H2`: `blk.22/e524 MUL 3.0 EXACT`, `H3`: `blk.22/e801 MUL 3.0 EXACT`) at `alpha = 0.05`:
     - **Zero-null exact paired family sign-flip test (`n = 8` families, two-sided):** unadjusted `p = 0.0078125` for all 3; Holm-adjusted `p = 0.0234375` for all 3 (**3/3 rejected** at `alpha = 0.05`).
     - **Zero-null paired family t-test (`df = 7`, two-sided):** Holm-adjusted `p = 1.07e-7` (`H1`), `8.29e-7` (`H2`), `5.78e-5` (`H3`) (**3/3 rejected**).
     - **Paired family magnitude contrast vs per-family mean of 12 controls (two-sided exact sign-flip):** Holm-adjusted `p = 0.0234375` for all 3 (**3/3 rejected**); vs per-family max of 12 controls: `H1` and `H2` `p_holm = 0.0234375` (rejected), `H3` `p_holm = 0.140625` (**not rejected**). Note these contrasts do not correct for candidate selection.
     - **Empirical rank test against the 12 random controls:** With `K = 12` controls, the minimum possible empirical rank p-value is `1 / (12 + 1) = 0.076923` (`> 0.05` even before Holm adjustment; `p_holm = 0.230769` for `m = 3`) -> **0/3 rejected**.
     - **Sensitivity to `m = 12`** (if all 12 discovery candidates swept on dev were included): two-sided exact sign-flip floor `12 × (2/256) = 0.09375 > 0.05` (cannot reject any hypothesis).
   - Because the original protocol omitted the exact test statistic, alpha, and control-superiority test, and because protocol, dataset, and outcomes first appeared in the same commit (`eea1518b9382cb41a64ba783b2123860ed2fa74a`), **this retrospective correction does not certify preregistered compliance.**

---

## 3. Experiment 008 — Specificity, Neutral Controls, and Generosity Baseline Phrasing (Finding F08)

- **Scope of causal effect:** The supported finding is a reproducible causal shift in the two-token choice-logit metric `logit(2731 " positive") - logit(3524 " negative")` in `SmolLM2-135M-Instruct-Q4_0.gguf` on the archived convenience prompt set. Because the 12 neutral prompts (**6 factual statements × 2 label orders**, not 12 independent scenarios) shift by virtually identical magnitudes (`-0.6266` primary / `+0.6301` opposite), the evidence supports an **unconditional output-label logit bias**, not semantic specificity or a dedicated sentiment neuron.
- **`P(valid)` is not coherence or capability:** Preserving `P(valid) = P(" positive") + P(" negative")` (`ΔP(valid) = +0.0090`) measures only two-token format probability mass, not general fluency, factual accuracy, or off-task capability.
- **Generosity baseline diagnostics (`baseline-results.json`):** The reported `"92%–97% Option A"` and `"92% generous"` figures were **single-prompt conditional two-token probabilities** (`92.64%`, `88.80%`, `90.63%`, `89.57%` for Option A across the four A/B prompts; `92.00%` in one label ordering and `34.33%` in the reversed ordering for the hoarding prompt), not population frequencies. Furthermore, the `Yes/No` framing mentioned in `research-protocol.md` line 8 was not included among the 8 archived diagnostic prompts.
- **Opposite-arm `directional_consistency: 0.0`:** In `held-out-results.json`, `directional_consistency` used the primary arm's sign convention (negative), so `0.0` for `frozen_opposite` reflects `32/32` shifts in the opposite (positive) direction, not zero consistency.

---

## 4. Experiment 007C — Cached `llama.cpp` Regression Summary Discrepancy (Finding F09)

- In `experiments/007c-kv-cache/generation-regression-results.json`, the per-prompt record for `chat_france_capital` accurately records `exact_match_vs_llama_cached: false` (`matching_prefix_vs_llama_cached: 19` of `24`), while the summary object mistakenly hardcoded `all_56_greedy_tokens_exact_match_llama_cached: true`.
- **Correction:** Across the 3 Experiment 007C greedy prompts (56 generated tokens total), cached FORTHBrain matched **uncached FORTHBrain `56/56`** and **uncached pinned `llama.cpp` `56/56`**, and matched **cached pinned `llama.cpp` `51/56`** (16/16, 16/16, and 19/24 prefix on `chat_france_capital`). `tests/test_kv_cache.py` has been fixed to compute these aggregate booleans dynamically.

---

## 5. Experiment 007D — Bit-Exact Short-Sequence Scope & Benchmark Caveats (Findings F05, F06, F11)

- **Short-sequence bit-exactness (F11):** In `experiments/007d-native-attention/REPORT.md` lines 88–89, the statement that native cached attention matches portable bit-for-bit on `seq1..seq3` applies to **Candidate B (`neon-stages`, default)** (`max_abs = 0.0` for `seq1`, `seq2`, `seq3`). **Candidate C (`neon-gqa3`)** matches bit-for-bit on `seq1..seq2` (`max_abs = 0.0`) but differs from portable at `seq3` by `max_abs = 0.2623710632`, `rms_abs = 0.054216`, `rel_to_max = 0.010190`, `rel_rms = 0.006633`, `cosine = 0.999978`.
- **C-vs-Forth attention microbenchmark (F05):** The 007D C-vs-Forth attention microbenchmark used different Q/K/V buffers and different timing boundaries (Python `ctypes` loop on synthetic inputs vs Gforth loop on repeated real activations) and omitted Forth timed-buffer entries from `benchmark-buffer-validation.json`. Those ratios must not be interpreted as matched-buffer C-vs-Forth kernel parity or superiority.
- **Generation benchmark labels and worker counts (F06):** Nominal `raw_5p_*` and `chat_37p_*` runs used prefixes of `seq32_forth_apple_silicon` repeated to 1,024 tokens; historical Forth emitted token counts were not logged; and headline `forth_007d_lmh_4T` (`285.39 tok/s` forward-only decode, `171.165 ms` total) compared 4 LM-head-only workers against 1T (`328.38 tok/s`, `102.625 ms` total) and 4T (`598.30 tok/s`, `41.329 ms` total) full-engine `llama.cpp`.
