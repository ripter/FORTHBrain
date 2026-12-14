# 011D — Public Claims and Expenditure Review

**Purpose:** Independently verify the public technical claims against the authoritative 011A
evidence, confirm that no prohibited claim is made, and verify the documented AI contribution and
expenditure records.

---

## 1. Headline Benchmark Claims — Verified

Source of truth: `experiments/011a-public-release-engineering/cpu-thread-sweep-results.json`
(Stage 2, `n=5` medians) and `authoritative-release-claims.md`.

| Published claim | Raw evidence | Result |
|---|---|---|
| Model `Qwen3.8-27B-UD-Q8_K_XL.gguf`, Apple M3 Max (16 cores: 12 P + 4 E, 128 GiB), macOS 27.2.1 | `model_filename`, host fields in 011A/009I.6.R records | Verified |
| CPU-only on both engines; pinned `llama.cpp` `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` | 011A methodology + probes | Verified |
| Workloads `W3` (55 tok) and `CARD` (185 tok); threads `{8, 10, 12, 16}` | `threads_tested`, per-prompt token counts | Verified |
| FORTHBrain opt-in `--gemm r002 --elem native`, `B=8` | methodology + probes | Verified |
| Best prefill `20.43` / `19.25` tok/s (12 threads) | `20.435` / `19.249` | Verified |
| `llama.cpp repack=1` best prefill `10.82` / `11.58` tok/s (16 threads) | `10.823` / `11.581` | Verified |
| Prefill ratio `1.66–1.89×` (`+66%–89%`) | `1.662` / `1.888`; `+66.2%` / `+88.8%` | Verified |
| Best `committed_fwd` decode `4.044` / `4.004` tok/s (10 threads) | `4.044` / `4.004` | Verified |
| `llama.cpp` best decode `2.734` / `2.733` tok/s (12 threads) | `2.734` / `2.733` | Verified |
| Decode ratio `1.47–1.48×` (`+47%–48%`) | `1.465` / `1.479`; `+46.5%` / `+47.9%` | Verified |
| Matched 10-thread peak RSS `27.72 GiB` vs `52.47 GiB` (`repack=1`), `29.56 GiB` (`repack=0`) | `29,766,434,816` B / `56,336,662,528` B / `31,735,595,008` B | Verified |
| `24.75 GiB` less, `47.2%` lower, `0.53×` | recomputed from the same values | Verified |
| Greedy 8-token outputs identical across all runs | `token_sequence_agreement` (`all_identical: true`) | Verified |

**Minor rounding note (non-material):** the published `20.43` is a truncation of the raw median
`20.435`; every ratio and percentage in the public materials is consistent with the published
(rounded) inputs and with the raw values.

---

## 2. Finding C-1 — 0.8B Counter-Example Figures Are Not Traceable (Material, Bounded)

**Published claim** (README, `docs/benchmarks.md`, `docs/faq.md`, `site/benchmarks.html`, both
release notes, the chart SVG, and three announcements):

> On smaller `Qwen3.5-0.8B` (`CARD` prefill, `009I.6.R`), pinned `llama.cpp` was **~3.4× faster**
> (`155.3` vs `45.3 tok/s`; FORTHBrain decode `68.5 tok/s`).

**Independent verification:**

1. The cited evidence file
   (`experiments/009i6r-cpu-optimization-closure/independent-performance-results.json`) records
   FORTHBrain 0.8B `CARD` (185 tokens, effective batch 8) **prefill of 176.51 tok/s (incumbent),
   179.18 (r002 gemm), 262.95 (elem native), 275.89 (r002 + elem native) and 276.76 (strict)** —
   i.e. **not 45.3** — and decode of **71.56–82.82 tok/s** — i.e. **not 68.5**.
2. That file contains **no `llama.cpp` 0.8B measurement at all**; its `llama.cpp` entries are 27B.
3. A search of **every blob in the repository history** (including decompressed archives) finds the
   strings `155.3` and `45.3` **only** in public presentation material and in the 011A/011B/011C
   claim documents — never in any raw measurement record.
4. The ~3.4× ratio is consistent with the **superseded** `009I.4D` pair (`llama.cpp` `626.84` vs
   FORTHBrain `182.75 tok/s` = `3.43×`), which the project's own
   `public-performance-claims.md` labels `HISTORICAL` / not re-measured.

**Assessment:** the qualitative disclosure — `llama.cpp` is faster on small-model CPU prefill — is
true and supported by `009I.4A`/`009I.4D`. The two absolute values and the cited evidence path are
not supported by the archive, and the FORTHBrain figure understates the archived measurement of the
same configuration by roughly 6×.

**Recommended bounded correction (owner decision):** either

- replace the pair with archived values and correct attribution, e.g.
  *"`009I.4D`: pinned `llama.cpp` `626.84` vs FORTHBrain `182.75 tok/s` 0.8B prefill (~3.4×, historical);
  `009I.6.R` measured FORTHBrain `275.89 tok/s` at `--gemm r002 --elem native`"*; **or**
- re-measure the pair at the release candidate and archive the raw record; **or**
- retain the ratio but remove the unsupported absolute values and the incorrect evidence citation.

---

## 3. Prohibited Claims — None Found

A full-text scan of `README.md`, `docs/`, `site/`, `AI-DEVELOPMENT.md`,
`PUBLICATION-CHECKLIST.md`, and all announcements found **no** instance of:

- unqualified "faster than llama.cpp" or universal superiority;
- universal cross-engine bitwise parity;
- vectorized/SIMD SiLU or sigmoid (all mentions explicitly state scalar `libm expf` loops);
- fully qualified 32K inference (27B is consistently "32K alloc-only");
- Metal acceleration, Qwen4 or MoE support, Brainware, or general-purpose adaptive/continual
  learning as implemented features (all are framed as not implemented or future research);
- the stale `008B` p-values or the rejected contaminated `009I.5C` benchmark.

The 0.8B disclosure is present in **every** public surface that makes a performance claim.

---

## 4. Development Transparency — Verified

`AI-DEVELOPMENT.md` accurately and explicitly discloses:

- the owner's direction (vision, language choice, constraints, assignment design, final authority);
- extensive AI assistance across implementation, native code generation, numerical analysis,
  verification, and documentation;
- the distinction between AI review and reproducible evidence ("AI review alone never guarantees
  correctness");
- failed and corrected AI-assisted work (`010B` server handed off, contaminated `009I.5C` runs
  rejected, `009` negative autotuning result preserved, `009HR` remediation);
- unrecorded model identities, and an explicit "no participation claimed" entry for models that were
  searched for and not found.

No unverified model contributor is invented. The model-authorization policy is disclosed.

---

## 5. Expenditure — Arithmetic Verified

| Figure | Verification |
|---|---|
| Early documented API expenditure `$86.45` | Ledger entry `001-to-007d-snapshot`, `included_in_lower_bound: true` |
| Tracked API since `008E` `$217.99` | `215.43 + 2.56 = 217.99` |
| Documented metered lower bound `$304.44` | `86.45 + 217.99 = 304.44` |
| Five-year domain registration `$67.40` | `66.40 + 1.00 + 0.00 = 67.40` |
| Combined documented subtotal `$371.84` | `304.44 + 67.40 = 371.84` |
| Superseded pre-`007D` figure `$72.94` | Excluded from the lower bound (subset); `86.45 − 72.94 = 13.51` matches the ledger note |

- `is_complete_project_cost: false` is present, and the exclusions (unrecorded `008`–`008D` and
  `009I.6.R` windows, subscriptions, local compute, hardware, electricity, human time) are stated in
  the ledger and in the public narrative.
- `site/data/development-costs.json` is **byte-identical** to `docs/development-costs.json`.
- The same figures appear consistently across `README.md`, `docs/development-costs.md`,
  `docs/faq.md`, both release notes, all announcements, and the website.
- **Finding C-2:** the ledger cutoff is `2026-12-14` and contains no `011D` entry for this review.
  The owner should append one (model `MiniMax-M4`, assignment `011D`, metered cost as recorded by
  the owner) so the ledger remains complete.
