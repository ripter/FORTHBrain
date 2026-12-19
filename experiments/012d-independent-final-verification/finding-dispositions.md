# 012D — Finding dispositions

Reconciliation of `RH-1`…`RH-6` and `N01` against the authoritative register
(`experiments/012a-adversarial-public-review/findings.json` and
`finding-disposition.md`), the 012B handoff
(`experiments/012b-adversarial-claims-remediation/runtime-remediation-handoff.md`)
and the 012C dispositions
(`experiments/012c-adversarial-runtime-remediation/finding-dispositions.md`).

## 1. Identifier consistency (checked, not assumed)

The register's `handoff_index_012c` is `["RH-1",…,"RH-6"]`, and every register entry
that defers runtime work names the RH identifier it is deferred to. Mapping each
register entry to the RH item quoted in the three documents:

| Register ID | Register `012c` action | 012B handoff section | 012C dispositions row | 012C `REPORT.md` row | Consistent |
|---|---|---|---|---|---|
| R02, R49 | `RH-1` (discard restored slots; `depth`/`fdepth`) | `RH-1 — Handled-error stack contract (R02, R49)` | `RH-1 / R02, R49` | `RH-1: handled failures` | yes |
| R07, R50 | `RH-2` (staged cleanup independent of readiness) | `RH-2 — Progress-callback … (R07, R50)` | `RH-2 / R07, R50` | `RH-2: interrupted load` | yes |
| R51 | `RH-3` (publish capacity last, free partial storage) | `RH-3 — Conditional allocation … (R51)` | `RH-3 / R51` | `RH-3: partial allocation` | yes |
| R52 | `RH-4` (`/v1/models` authoritative, share validation, boundary values) | `RH-4 — Interface consistency: seed / stop / model-ID (R52)` | `RH-4 / R52` | merged row `RH-4/RH-5: requests` | yes (merged in the summary only) |
| R05 (+ R55-policy) | `RH-5` (sentinel, signed range, generator lifetime) | `RH-5 — Seed policy … (R05, R55-policy)` | `RH-5 / R05, R55-policy` | merged row `RH-4/RH-5: requests` | yes (merged in the summary only) |
| R54 | `RH-6` (match cursor with `max-stop-length − 1` overlap) | `RH-6 — Stop-rescan cost (R54)` | `RH-6 / R54` | `RH-6: stop search` | yes |
| N01 (R56) | "Runner convention fix (low priority)" | "Low priority — N01 runner sign convention" | `N01 / R56` | `N01: historical metric` | yes |

**Finding:** the identifiers are consistently assigned in the register, the handoff and
the 012C dispositions. The only imprecision is presentational: the 012C `REPORT.md`
summary table merges RH-4 and RH-5 into one row whose "before" column mixes a seed
finding (RH-5) with a stop finding (RH-4), so a reader cannot tell from the summary which
evidence belongs to which item. `finding-dispositions.md` and
`independent-review-handoff.md` do separate them correctly. No identifier was
misassigned, and no disposition is missing.

## 2. Per-item disposition after independent verification

| Item | Register expectation | 012C correction | 012D independent result | 012D disposition |
|---|---|---|---|---|
| RH-1 | net-zero data/FP delta on handled throws (server `2drop`, CLI three slots) | implemented on all five discard sites | reproduced `+2`/`+3` per round at `b661e97`; `0`/`0` at HEAD; every drop confirmed inside the throw branch | **verified-sufficient**; outer transport and accept-loop paths remain source-confirmed only |
| RH-2 | rollback independent of readiness; throw at every notification; reload succeeds | `fb-init-mapped`/`fb-init-generation` split, identity+readiness rollback, mapping close | new probe: mapping stranded and reload rejected before; fully rolled back and reload+generation succeeded after; 10-boundary fixture clean | **verified-sufficient**; no OS-level free/unmap failure injected |
| RH-3 | publish capacity last, free partial storage, guard request lifetime, failed-acquisition-then-retry test | sampler `CATCH` rollback; server request blocks owned by the guard; CLI temporary buffer freed on growth failure | reproduced "incomplete sampler storage" before; 3 sampler + 2 request boundaries clean after; post-tokenization rejection releases both blocks | **verified-sufficient** with the documented single-controller assumption; fixture request boundary 3 is vacuous (no defect) |
| RH-4 | `/v1/models` authoritative, shared validation, boundary values | one shared `valid-stop-length?`; eight-stop cap; startup stops now validated | boundary values verified on both paths (empty array, 65-byte, nine stops → 400; eight admitted); legacy/case/empty model IDs → 404 | **verified-sufficient**; documented startup-visible behavior change (invalid `--stop`/`--seed` now throws instead of being ignored) |
| RH-5 | sentinel, signed range, generator lifetime, seeded-turn isolation | request-local RNG snapshot/restore; exact sampler XT restoration; signed 64-bit rejection | full contract verified on direct RNG state; added wrong-typed seed coverage (string, fractional → HTTP 400, never reach generation) | **verified-sufficient**; `fb-seed` direct interface unchanged |
| RH-6 | separate match cursor with `max-stop-length − 1` overlap; algorithmic argument only | `gq-search-from` cursor, reset per request | 8,256 → 506 haystack bytes independently confirmed (measured and derived); earliest-match correctness and the two added boundary cases verified | **verified-sufficient**; improvement is specific to buffered responses; no timing claim |
| N01 | runner sign convention fix or rename, with a supersession map | key renamed to `fraction_matching_primary_direction`; same calculation | recomputation from archived rows reproduces 1.0 / 0.0 / 0.0 for primary / opposite / identity; diff is a rename only | **verified-sufficient**; no activation research rerun |

## 3. Items outside the RH set that 012C also changed

| Area | Register link | 012D result |
|---|---|---|
| Cold-load stack gaps (`ml-strip-ws`, `ml-path-stat`, `ml-expand-path`, `arch-source-abs`) | R02-adjacent, found by 012C broad testing | three real defects independently confirmed from source and from the reproduced `+2` cold-load delta; corrections are correct |
| CLI prompt lifetime (`msg free throw`, temporary ID buffer) | R51 (CLI half) | correct; fixture confirms no retained prompt |
| Strict server setup (`api-apply-strict` extra `drop`) | R02-adjacent underflow found by 012C | source-confirmed as the cause of the first-broad errors; removal is correct |
| Public test prerequisites (13 history pins, 010A 27B guard, 009I.5A fixture path) | R71/R76 tooling, 012C discovery blocker | 13/13 pins verified against the 011C `commit_mapping`; the 010A guard converts a setup error into method skips (reporting change, documented) |
| 010B.2/010B.3 fixture additions (`gq-search-from` reset, two stop cases) | RH-6 | correct and purposeful |

## 4. Register items that remain open by design

Not reopened: R09/R55 (constant-offset comparator), R10/R33/R34 (BLAS, worker
lifetime, BF16 counterfactuals), R32 (host-state confound), R40/R78 (open questions),
R59/R63 (sample size, multiplicity), RB-1…RB-12 research backlog. These are recorded
limitations or queued research, not defects of the 012C delta. `012B`'s
`research-backlog.md` carries them forward unchanged.
