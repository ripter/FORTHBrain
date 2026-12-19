# 012E — Additive errata note

Historical experiment archives are immutable. This note records corrections
that govern over stale historical text without rewriting it.

## E-1 — Benchmark-ratio aggregation (supersedes 012B §5 wording)

`experiments/012b-adversarial-claims-remediation/public-claims-correction-matrix.md`
§5 and `publication-validation.json` state that the review's pooled worst-case
ratios (`1.721×`/`1.571×`/`1.408×`/`1.392×`) "could not be reproduced from the
archived raw rows". That statement is incorrect and is superseded by the
independent reconciliation in
`experiments/012d-independent-final-verification/benchmark-ratio-reconciliation.json`.

The two published sets measure different statistics over the same archived
Stage-2 confirmation rows:

- Review (`012A`): fastest **single `llama.cpp` row** ÷ slowest **single
  FORTHBrain row** — `4,934,266/2,866,645 = 1.7213`,
  `15,920,241/10,134,588 = 1.5709`, `2,556,898/1,815,758 = 1.4082`,
  `2,557,804/1,837,518 = 1.3920`.
- `012B` recalculation: fastest **`llama.cpp` cell median** ÷ slowest
  **FORTHBrain cell median** — `5,081,899/2,834,519 = 1.7929`,
  `15,974,274/10,106,196 = 1.5806`, `2,560,315/1,744,179 = 1.4679`,
  `2,561,055/1,765,473 = 1.4506`.

Both are reproducible from the archived rows. Row extrema are further out, so
the review's smaller ratios are the more conservative separation bound. The
active article correction is in
`docs/announcements/ready-to-review/adversarial-review-article.md` §4.

## E-2 — Portable successor to 012B recalc script

`experiments/012b-adversarial-claims-remediation/recalc.py` contains an
absolute developer home path (recorded as a hygiene item by 012D). The 012B
archive file is not modified. A repository-relative successor is provided at
`experiments/012e-alpha2-release-preparation/probes/recalc_benchmarks.py`;
its recomputation matches the archived 012B JSON in every computed field (only
the free-text `method` provenance string differs). Raw evidence:
`experiments/012e-alpha2-release-preparation/raw/recalc-recheck-compare.txt`.
