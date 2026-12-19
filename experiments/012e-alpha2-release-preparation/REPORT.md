# 012E — Final corrections, validation and alpha.2 release preparation

**Status: IN PROGRESS** (incremental report; milestone checkpoints are kept in
`build/tmp/012e/PROGRESS.md`).

| | |
|---|---|
| Branch | `development/012-adversarial-review-remediation` |
| Starting commit | `777688f64e6f66cbf54cd1753ab4fe618c598848` (verified; ancestry `00cc7b7` → `dbbc816` → `b661e97` → `cc808d0` → `777688f`) |
| Final commit | the commit containing this finalized report |
| Runtime model | DeepSeek Flash Latest (`~deepseek/deepseek-flash-latest`) via OpenRouter/OpenCode (session runtime model; not a Claude/Anthropic model) |
| Subagents / local advisors | none |
| Expenditure telemetry | not exposed by this harness; no session cost is estimated or invented |

## Milestone 1 — Final evidence and publication corrections

- **Benchmark-ratio reconciliation:** corrected the false non-reproducibility
  paragraph in `docs/announcements/ready-to-review/adversarial-review-article.md`.
  The review's ratios are exact single-row extrema and the 012B figures are exact
  cell-median extrema; both reproduce from archived Stage-2 rows. The review's
  smaller ratios are the more conservative separation bound; median headlines
  remain labelled as medians. Additive erratum recorded in `ERRATA.md` E-1.
- **Announcements:** all four files identified by 012D corrected; historical
  alpha.1 top-level drafts explicitly retired. Current ready-to-post materials
  were swept for matched-thread RSS attribution, `expf` terminology, archived
  evidence wording, mixed-suite labeling, activation-restoration scope, and
  universal-superiority claims. Additive erratum recorded in `ERRATA.md` E-2.
- **Absolute path hygiene:** 012B `recalc.py` left byte-for-byte unchanged; a
  portable repository-relative successor (`probes/recalc_benchmarks.py`) reproduces
  every computed field of the archived calculation.
- Details: [`finding-resolution-matrix.md`](finding-resolution-matrix.md),
  [`ERRATA.md`](ERRATA.md), [`raw/recalc-recheck-compare.txt`](raw/recalc-recheck-compare.txt).

## Milestone 2 — Full regression coverage

Pending.

## Milestone 3 — Bounded 27B numerical closure

Pending.

## Milestone 4 — Alpha.2 preparation

Pending.

## Final validation and release preparation

Pending.
