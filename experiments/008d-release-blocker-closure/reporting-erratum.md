# Reporting Erratum — Cached-Generation Agreement Metrics & Paired t-Test Values (Experiment 008D)

**Issued:** Experiment 008D (Targeted Release Blocker Closure)  
**Basis:** Experiment 008C independent verification (`experiments/008c-remediation-verification/REPORT.md`, `generation-recalculated.json`, `science-recalculated.json`) and independent recalculation in `tests/test_release_blockers_008d.py`.  
**Archive integrity:** Historical experiment archives (`experiments/001-dot-product/` through `experiments/008c-remediation-verification/`) are preserved unmodified. This erratum corrects public reporting without silently editing prior archived reports.

---

## 1. Cached-Generation Agreement Metrics (Finding F09)

### Incorrect statements in Experiment 008B documents

- `experiments/008b-review-remediation/scientific-erratum.md` line 77:
  > *"matched cached pinned `llama.cpp` `51/56` (16/16, 16/16, and 19/24 prefix on `chat_france_capital`)"*
- `experiments/008b-review-remediation/revised-claim-matrix.md` line 15:
  > *"Matches cached pinned `llama.cpp` on `51/56` tokens (`16/16`, `16/16`, `19/24` prefix)"*

Calling `51/56` a count of matching tokens conflates the **sum of matching-prefix lengths** (`16 + 16 + 19 = 51`) with **positionwise token agreement**.

### Corrected definitions and strictly separated metrics

Four distinct sequence-comparison metrics must never be conflated:

1. **Matching-prefix length:** Number of contiguous matching tokens starting at index `0` until the first divergence.
2. **Positionwise token agreement:** Total count of indices `i` where `seq_a[i] == seq_b[i]`. **Important caveat:** In free-running autoregressive generation, positionwise matches *after* a divergence occur under different preceding token histories and do **not** establish equivalent conditional next-token predictions.
3. **Exact whole-sequence agreement:** Whether `seq_a == seq_b` across all generated positions (`bool`).
4. **Teacher-forced next-token agreement:** Argmax agreement when both engines are fed identical prefix token IDs at every step (not evaluated in the Experiment 007C/008D free-running generation tests).

### Provenance-separated results (3 greedy prompts, 56 total tokens)

| Metric (Cached FORTHBrain vs Cached Pinned `llama.cpp`) | Historical 007C Archive (`experiments/007c-kv-cache/generation-regression-results.json`) | Fresh 008C & 008D Replay (`generation-recalculated.json` & `test_kv_cache.py`) |
|---|---|---|
| **Exact whole-sequence agreement** | `2/3` prompts (`raw_france_capital`, `chat_count_1_to_5`); aggregate `all_56_greedy_tokens_exact_match_llama_cached` should be **`false`** | `2/3` prompts; aggregate `all_56_greedy_tokens_exact_match_llama_cached: false` |
| **Sum of matching-prefix lengths** | **`51/56`** (`16/16` + `16/16` + `19/24` prefix on `chat_france_capital`) | **`51/56`** (`16/16` + `16/16` + `19/24` prefix on `chat_france_capital`) |
| **Positionwise token agreement** | **Not archived** (historical 007C JSON did not store full token ID arrays) | **`55/56`** (`16/16` + `16/16` + `23/24` on `chat_france_capital`; only zero-based index `19` differs: `1463 " history"` vs `984 " art"`, while indices `20..23` match free-running) |
| **Teacher-forced next-token agreement** | **Not evaluated** | **Not evaluated** |

Separately, cached FORTHBrain matches **uncached FORTHBrain `56/56`** (`3/3` exact whole-sequence) and **uncached pinned `llama.cpp` `56/56`** (`3/3` exact whole-sequence). Active reporting code in `tests/test_kv_cache.py` (`compare_token_sequences`) now records all four metrics under separate keys.

---

## 2. Paired `df = 7` Student-t Holm–Bonferroni Adjusted p-Values (Finding F09 / F02)

### Incorrect transcription in Experiment 008B prose

`experiments/008b-review-remediation/scientific-erratum.md` line 55 and `REPORT.md` line 12 wrote Holm-adjusted paired t-test (`df = 7`, two-sided) p-values for `H1` and `H2` as `1.07e-7` and `8.29e-7`. Those two numbers disagreed with Experiment 008B's own machine-readable `statistical-correction-results.json` and Experiment 008C's independent numerical integration (`science-recalculated.json`).

### Verified values (agreeing across `008B JSON`, `008C science-recalculated.json`, and `008D test_release_blockers_008d.py` to `< 1e-12`)

| Hypothesis (`m = 3` retrospective family, `df = 7`, two-sided) | Unadjusted `p` | Holm–Bonferroni Adjusted `p` | Rejected at `α = 0.05` |
|---|---:|---:|---|
| `H1` (`blk.22/e75 ADD +2.5653 ALL`) | `1.80822e-8` | **`5.42466e-8`** | Yes |
| `H2` (`blk.22/e524 MUL 3.0 EXACT`) | `3.79246e-7` | **`7.58493e-7`** | Yes |
| `H3` (`blk.22/e801 MUL 3.0 EXACT`) | `5.77629e-5` | **`5.77629e-5`** | Yes |

All rejection decisions remain unchanged (`3/3` rejected under the retrospective paired `t`-test sensitivity check; as documented in 008B/008C, this retrospective sensitivity check does not establish preregistered five-criterion compliance).
