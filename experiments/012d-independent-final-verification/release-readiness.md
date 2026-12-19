# 012D — Release readiness

**Overall assessment: B — specific bounded corrections or validation required before alpha.2.**

No production-code defect was found and no material correctness problem prevents a
developer-preview release. The required work is documentation/announcement accuracy
plus one outstanding validation item and its disclosure. Nothing here requires a code
change, a rerun of the benchmark campaign, or reopening a closed assignment.

## 1. Blocking items for alpha.2 preparation

| # | Item | Type | Bounded remediation |
|---|---|---|---|
| 1 | `docs/announcements/ready-to-review/adversarial-review-article.md:43` states that the review's pooled worst-case ratios "could not be reproduced / failed reproduction" from the archived raw rows, and adds "Later evidence governs — including evidence against the reviewer". Independent recalculation shows the reviewer's `1.721/1.571/1.408/1.392` reproduce **exactly** as single-row extrema over the stage-2 rows (`4,934,266/2,866,645`, `15,920,241/10,134,588`, `2,556,898/1,815,758`, `2,557,804/1,837,518`); 012B's `1.79/1.58/1.47/1.45` are cell-median extrema over the same pool. The claim is false as written. | publication accuracy (active, unpublished draft) | rewrite one paragraph: state that both figures are reproducible, that they use different aggregations (rows vs medians), that the row-extreme bound is the stronger separation claim, and keep the 012B figures as published, with the definition spelled out. Evidence: `benchmark-ratio-reconciliation.json` |
| 2 | Four announcement files retain the corrected-away **matched-10-thread RSS scope** (R01/R30): `docs/announcements/ready-to-post/general-announcement.md:14`, `docs/announcements/general-announcement.md:20`, `docs/announcements/ready-to-post/reddit-r-forth.md:30`, `docs/announcements/reddit-r-forth.md:38`. Two of them also retain the "**only archived** cross-engine comparison" phrasing (R04) and, with two article drafts, the "scalar `libm expf` loops" label (R42). 012B documented these files as out of scope and flagged them for owner decision before republication. | publication accuracy | correct before any alpha.2 republication, or retire the drafts; the canonical corrected wording already exists in `README.md:115`, `docs/benchmarks.md:54`, `docs/faq.md:16`, `site/index.html:133`, `site/benchmarks.html:107` |
| 3 | No Qwen3.8-27B inference was executed against the remediated code (012C deferred it; 012D deferred it again because two owner-operated inference servers were resident and swap was 40.7 of 42.0 GiB in use). The small-model evidence closes the numerical question for the two small models only. | outstanding validation + disclosure | either run the bounded 27B validation on a host free of the owner services, or state explicitly in the alpha.2 notes that 27B equivalence/logit parity remains unvalidated on the remediated build |
| 4 | 56 of 380 regression methods remain gated on the 27B model after the bounded metadata restoration (66 in the broad run, 10 restored). | disclosure | state `314/350` executed with `66` not exercised in the release notes, or rerun the full suite with the 27B configured |
| 5 | `experiments/012b-adversarial-claims-remediation/recalc.py:18` hardcodes an absolute developer home path. The file is inside `experiments/`, where the automated privacy bound permits it, but it contradicts `CONTRIBUTING.md`'s own guidance, breaks the script's portability, and would have been rejected by the privacy gate 012C applied to its own commits. | hygiene / reproducibility | one-line relative path; not a publication blocker |

## 2. Not blockers — correctly outside alpha.2

| Area | Disposition |
|---|---|
| Metal acceleration | never benchmarked and disclosed as such on every benchmark surface (`"No Metal or quantized-KV comparison here"`, "Metal GPU was not benchmarked") |
| Qwen4 architecture support | not implemented; announced as absent |
| Additional activation research (RB-2, RB-9) | the 008 errata already bound the claim; the constant-offset limitation (63/64) is stated on every act-probe surface |
| Longer CPU comparison campaigns (RB-1, RB-3, RB-5) | the measured scope is labeled as descriptive extrema on one host |
| Previously documented worker-instability limitations | already documented contract limitations |
| Further performance optimization | not a release-criterion; the stop-cursor change is algorithmic only and claims no timing |
| Accepted 012A register limitations and open questions (R09, R10, R32, R33, R34, R40, R59, R63, R78 and RB-1…RB-12) | unchanged by 012C and still documented; not reopened |
| Cold libcc cache warning noise | environment, reproduced identically in 012C's own archived logs |
| `alpha.1` release notes and archived documents | deliberately not rewritten (additive policy verified) |

## 3. Verified closed / no action

* RH-1…RH-6 and N01: each defect reproduced on `b661e97` and confirmed corrected at
  HEAD by independent probes, including boundaries the 012C fixtures do not reach.
* 13 public test-pins: each equals the 011C `commit_mapping` public SHA of the private
  original.
* Historical archives: 2,662 / 2,677 / 2,685 paths byte-identical at alpha.1 / 012A /
  012B; the ten review documents match their manifest; the protected untracked
  staging directory is unchanged; `main`, the release branch and the alpha.1 tag are
  unchanged.
* Numerical: all 24 archived paired vectors re-hashed and byte-identical; a fresh
  HEAD-epoch reproduction matches the archived per-phase digests on both small
  models; the fresh 010B.2 and 010B.3 complete-logit evidence is identical to the
  archived copies.

## 4. Known but acceptable residuals (record in the release notes, do not treat as blockers)

* The 010A 27B class guard converts a class-setup error into method skips, so a
  missing 27B is reported as a skip rather than an error.
* `allocation-012c.fs`'s third request boundary is vacuous (the fixture arms a
  two-acquisition window); the two real boundaries are exercised.
* The `api-serve` accept-loop error path and the outer transport guard are
  source-confirmed, not executed.
* Single-controller request ownership: concurrent requests are unsupported and untested.
* One fixture writes a transient temporary file into `build/tmp/012c/` during any
  broad run.
