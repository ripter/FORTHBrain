# 012D — Public claims verification

**Scope:** Qwen4's `012B` documentation corrections against the archived primary
evidence (`011A` raw stage logs, `010C.2`/`010C.2.R`, `008`–`008E`, `docs/development-costs.*`,
`AI-DEVELOPMENT.md`, `website`). Active surfaces enumerated per finding; historical
`alpha.1` material treated as immutable.

## 1. Verdict summary by claim category

| # | Category | Result |
|---|---|---|
| 1 | CPU-only benchmark qualification | **verified** (`docs/benchmarks.md:96`, `site/benchmarks.html:119` "No Metal or quantized-KV comparison here"; `docs/faq.md:16`, `site/faq.html:60` "Metal GPU was not benchmarked") |
| 2 | Matched-thread vs independently optimized configurations kept distinct | **verified on the corrected surfaces**; **four announcement files still assert matched-thread RSS** (see §3) |
| 3 | Peak RSS not falsely attributed to a thread configuration | **verified** on README:115, `docs/benchmarks.md:54`, `docs/faq.md:16`, `site/index.html:133`, `site/benchmarks.html:107`, `site/faq.html:60`, `site/assets/benchmark-27b-memory-and-08b-contrast.svg` — each states that each `llama.cpp` process exercised 10/12/16 threads, that the peak is a stage-process maximum, that the values are not isolated matched-thread measurements, and both comparands (`≈47.2%` vs repacked, `≈6.2%` vs unrepacked, `92.6%` of the gap disappears) |
| 4 | Sampled tokens vs committed decode steps distinct | **verified** — `docs/benchmarks.md:98–100` and `site/benchmarks.html:118` define `committed_fwd = 7 / decode_fwd_s` and `sampled = 8 / decode_e2e_s` and disclose that the sampled metric inflates short windows by `+14.3%`; the token-0 statement and "eighth choice never fed back" wording are present |
| 5 | Portable Forth / native acceleration dependencies | **verified** (`site/architecture.html:66`, `README.md:25/77`, `docs/faq.md:65`: no FORTHBrain kernel-library build required, runtime wrappers may compile, Gforth/OS/system math/build tools remain; 16 optional libraries assembled and linked with system `clang`) |
| 6 | Native SiLU/sigmoid not described as vectorized exponentiation | **verified on routed surfaces** (`docs/research-index.md:46`, `README.md`, `docs/benchmarks.md`, `site/benchmarks.html`), but **four announcement files still say "scalar `libm expf` loops"** (see §3) |
| 7 | Context allocation vs exercised inference positions | **verified** (`README.md:145`, `docs/models.md:52`, `site/index.html:123`: `16K`-capacity matrix exercised ~8,269–8,291 occupied positions, `32K` allocation/stepping only, "Capacity is not a qualification of every position") |
| 8 | Activation-intervention claims do not imply sentiment-specific neurons | **verified** (`README.md:136`, `docs/faq.md:37`, `docs/programmable-neural-computation.md:53`, `docs/demonstrations.md:166`: "consistent label-margin shift within this task frame that does not isolate sentiment"; 63/64 constant-offset limitation stated; `46,080` site claim is addressability, with evidence scoped to the selected sites and the 760-row replay, `docs/research-index.md:15`) |
| 9 | Historical benchmark results clearly labeled | **verified on the corrected surfaces** (`site/faq.html:60`, `docs/faq.md:16` cite `009I.4D` as the historical *batched* `W3` comparison and mention the separate sequential `009I.4A` comparison, both "not re-measured"); **two announcement files still use the corrected-away "only archived cross-engine comparison" phrasing** (see §3) |
| 10 | AI-development and expenditure claims accurate and qualified | **verified** — `$86.45 + $220.59 = $307.04` metered lower bound and `$307.04 + $67.40 = $374.44` combined subtotal agree across `README.md:184`, `docs/development-costs.md`, `docs/development-costs.json`, `docs/faq.md:49`, `site/`; every surface states the subtotal excludes unrecorded windows, subscriptions (including the subscription-based 012A review, metered cost unknown and not estimated), local compute, hardware and human time; `375/375` is labeled a mixed regression suite on `site/ai-development.html:61`, `site/history.html:67`, `AI-DEVELOPMENT.md:40/58`; reviewers are distinguished from external replication |
| 11 | Pooled worst-case benchmark ratios | **material publication defect** — see §2 |
| 12 | Minor label gaps | `docs/faq.md:52` and both `ai-assisted-development-article` drafts call the suite "`375/375` broad regression suite" without the mixed-suite qualifier required by R20/R70 (non-numeric, non-blocking) |

## 2. Benchmark-ratio reconciliation (the `1.721/1.571/1.408/1.392` vs `1.79/1.58/1.47/1.45` discrepancy)

Machine-readable result, including every source row:
[`benchmark-ratio-reconciliation.json`](benchmark-ratio-reconciliation.json);
arithmetic in [`probes/reconcile_ratios.py`](probes/reconcile_ratios.py).

**Source records.** `experiments/011a-public-release-engineering/logs/cpu-bench-stage1.log`
(48 timed rows) and `cpu-bench-stage2.log` (80 timed rows). Both SHA-256 digests match the
values recorded in `012B`'s `benchmark-recalculation.json`
(`b41d74d8…`, `d03cb8a4…`).

**Result — both sets are arithmetically correct; they measure different quantities.**

| Quantity | Definition | W3 prefill | CARD prefill | W3 decode | CARD decode |
|---|---|---|---|---|---|
| Review (`012A` REPORT.md:147, performance.md:43) | fastest **single llama.cpp row** ÷ slowest **single FORTHBrain row**, stage-2 confirmation rows, `prefill_us` and `decode_fwd_us` | `4,934,266 / 2,866,645` = **1.7213** | `15,920,241 / 10,134,588` = **1.5709** | `2,556,898 / 1,815,758` = **1.4082** | `2,557,804 / 1,837,518` = **1.3920** |
| 012B recalculation (correction matrix §5, `docs/benchmarks.md:38`) | fastest **llama.cpp cell median** ÷ slowest **FORTHBrain cell median**, same pool and same columns | `5,081,899 / 2,834,519` = **1.7929** | `15,974,274 / 10,106,196` = **1.5806** | `2,560,315 / 1,744,179` = **1.4679** | `2,561,055 / 1,765,473` = **1.4506** |

The review's quoted microsecond pairs are reproduced **exactly** by the row-extreme
definition, and the 012B figures exactly by the median-extreme definition. Row extrema
are necessarily further out than median extrema, so the review's ratios are the *smaller*
(more conservative) of the two. Independent cross-checks reproduced from the same rows:
the review's "including both stages" bounds (`15,920,241 / 13,899,563` = 1.1454 CARD
prefill; `2,554,945 / 2,024,812` = 1.2618 CARD decode) and the published best-per-engine
headline basis (`1.8881`/`1.6621` prefill, `1.4792`/`1.4651` committed-forward decode,
`1.4743`/`1.4603` seven-step including sampling).

**Therefore:** the 012B statement that "the review's pooled worst-case pairing figures
could not be reproduced from the archived raw rows" is **incorrect as written**. The
figures *are* reproducible; the 012B recalculation silently changed the aggregation
definition (rows → cell medians). The published number itself is correctly qualified in
`docs/benchmarks.md:38` and `site/benchmarks.html:61` (they say "median"), but it is the
less conservative of the two defensible bounds, and the archive now records a
non-reproducibility claim against the reviewer that the raw data does not support.

Required correction (documentation only, no code, no rerun):
`docs/announcements/ready-to-review/adversarial-review-article.md:43` must stop saying
the reviewer's pooled ratios "could not be recomputed from the archived raw rows" and
"failed reproduction", and the sentence "Later evidence governs — including evidence
against the reviewer" must be rewritten for this item. The accurate statement is that
the two figures use different aggregations (single-row extrema vs cell-median extrema),
that both are reproducible from the archived rows, and that the row-extreme bound
(`1.721×`/`1.571×`/`1.408×`/`1.392×`) is the stronger separation claim. The same wording
appears in `012B`'s `public-claims-correction-matrix.md` §5 and
`publication-validation.json:56`; those are historical archive records and are **not**
edited (additive policy) — this file governs over them.

Micro-note: `012B`'s `benchmark-recalculation.json` reports the W3 committed-forward
best-per-engine ratio as `1.4793` where the archived medians give `1.4792` (theirs appears
to divide rounded tok/s values). Published headlines are stated as `1.47–1.48×`, so no
published figure is affected.

## 3. Statements that must be corrected before any alpha.2 republication

`012B` deliberately excluded `docs/announcements/**` (correction matrix §3: "the
register does not route them to 012B … Flagged here for owner decision before any future
republication"). That deferral is documented, so these are **known** stale surfaces, not
012B errors — but they are live text in ready-to-post files and must be fixed before
alpha.2 is published or re-announced.

| File and line | Stale statement | Governing correction |
|---|---|---|
| `docs/announcements/ready-to-post/general-announcement.md:14` | "with `47.2%` lower peak RSS (`27.72` vs `52.47 GiB`) **at matched `10` threads**" | R01/R30: observed whole-process peaks with different thread scopes; must add the `~6.2%` vs unrepacked comparand and drop "matched" |
| `docs/announcements/general-announcement.md:20` | identical | same |
| `docs/announcements/ready-to-post/reddit-r-forth.md:30` | "**At matched `10` threads**, FORTHBrain used `27.72 GiB` peak RSS vs. `52.47 GiB` (`repack=1`) / `29.56 GiB` (`repack=0`)" | same |
| `docs/announcements/reddit-r-forth.md:38` | identical | same |
| `docs/announcements/ready-to-post/reddit-r-forth.md:31`, `docs/announcements/reddit-r-forth.md:39` | "only archived cross-engine comparison is the historical `009I.4D` `W3` record" | R04: "only archived" is contradicted by `009I.4A`; cite both with the batched/sequential distinction |
| `docs/announcements/ready-to-post/reddit-r-forth.md:31`, `:39`, `docs/announcements/ai-assisted-development-article.md:70`, `docs/announcements/ready-to-post/ai-assisted-development-article.md:68` | "scalar `libm expf` loops" | R42: "scalar binary64 system `exp` per element" |
| `docs/announcements/ready-to-review/adversarial-review-article.md:43` | "could not be recomputed from the archived raw rows … failed reproduction" | §2 above |
| `docs/faq.md:52` (and the two `ai-assisted-development-article` drafts) | "`375/375` broad regression suite" without the mixed-suite label | R20/R70 label |

Notes: (i) the archived `docs/announcements/*` (non-`ready-to-post`) copies are records
of the alpha.1 publication event and the same policy question applies to them — the
owner decides whether to correct or retire them; (ii) `012B`'s matrix rows R04 ("`Only
archived` removed everywhere") and R42 ("at all four routed locations plus additional
occurrences found") overstate completeness relative to §3's exclusion and should not be
read as a claim that no stale text remains anywhere.

## 4. Historical alpha.1 material (not rewritten — verified unchanged)

`docs/releases/v0.1.0-alpha.1.md` and `docs/releases/github-release-v0.1.0-alpha.1.md`
still carry "`--elem native` SiLU/sigmoid dispatch scalar `libm expf` loops" and
"`1`–`32768` (`16K` verified)". This is **correct handling**: the files are the published
record of the `v0.1.0-alpha.1` tag, `012B` excluded them explicitly (§3), and rewriting
them would desynchronize the repository copy from the published release text. Corrected
wording lives in the active surfaces (§1) and belongs in the alpha.2 release notes.
No historical experiment archive was edited; `012B` §6 flags the stale `155.3` vs `45.3`
pair inside `011a-public-release-engineering/public-benchmark-results.md` additively
instead.

## 5. Not performed

* No fresh `llama.cpp` benchmarking campaign (explicitly out of scope).
* No line-by-line audit of every `site/*.html` string beyond the claim families above;
  the surfaces listed in `012B` §1 were re-checked for the twelve categories, and
  targeted sweeps (`matched … threads`, `expf`, `only archived`, `375/375`,
  `Validated Context`) searched the whole of `README.md`, `docs/` and `site/`.
