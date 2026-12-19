# 012D — Independent final verification and alpha.2 release readiness

**Assessment B — specific bounded corrections or validation are required before alpha.2.**
No material correctness problem was found in the 012C production changes, and nothing
found requires a code change. What is required is documentation accuracy on one active
article and four announcement drafts, plus the disclosure of one outstanding validation
item (27B) and the 66→56 regression methods that remain gated on it. Details in
[`release-readiness.md`](release-readiness.md).

| | |
|---|---|
| Branch | `development/012-adversarial-review-remediation` |
| Starting commit | `cc808d004197e76ec23077a29c81604976ab3f74` (verified) |
| Final commit | the commit containing this report: `git log -1 --format=%H -- experiments/012d-independent-final-verification/REPORT.md` |
| Runtime model | MiniMax-M4 — `minimax/minimax-m4` via OpenRouter (the reference resolves in the configured model catalog as `openrouter/minimax/minimax-m4`, "MiniMax-M4", status active). Not a Claude/Anthropic model; no subagent, no delegated reviewer, no local model advisor |
| Session window | `2026-12-19T03:45Z` → `04:39Z` (~54 min wall-clock), including a 41-min regression run that overlapped analysis |
| Expenditure | **not reported** — this harness exposes no session-cost or token-usage tool (verified), so no figure is estimated or invented |

## 1. Milestone 1 — repository and evidence integrity

Verified with [`probes/archive_integrity.py`](probes/archive_integrity.py) →
[`archive-integrity.json`](archive-integrity.json). Working-tree bytes were compared
against git blobs without trusting the index.

* Expected commits present and ancestors of `HEAD`: `00cc7b7` (alpha.1),
  `dbbc816` (012A), `b661e97` (012B), `517d3f4` (012C), `47d8331` (Astra closeout),
  `cc808d0` (starting HEAD).
* Every tracked path under `experiments/` still matches its blob at each milestone:
  **2,662** (alpha.1), **2,677** (012A), **2,685** (012B) — zero mismatches. 012C's own
  count of 2,685 historical blobs is reproduced. The single difference at `517d3f4` is
  the `focused-test-results.json` → `focused-regression-results.json` rename inside
  012C's own archive, **100% similarity, identical digest**.
* All **ten** original review documents match the 012A evidence manifest digests.
* Protected untracked `experiments/012a-adversarial-public-review:/` unchanged: 12
  files (10 Markdown + 2 `.DS_Store`), zero tracked paths, fingerprint
  `e9405ad1…24128` identical both to 012C's published value and to the baseline file
  012C recorded before starting.
* `main`, `release/v0.1.0-alpha.1` and the peeled tag are at `00cc7b7…`; the annotated
  tag object is still `24609968…`. No tag, no history rewrite, nothing pushed/merged.
* **Privacy screen:** no `012C` addition contains an absolute home path, a personal
  email address or a private repository path. One `012B` file does
  (`recalc.py:18`), inside `experiments/` where the automated bound permits it — recorded
  as a hygiene item, not a disclosure of credentials or weights.
* **Temporary evidence:** `build/tmp/012c/` is preserved and was neither cleaned nor
  written to by 012D (except that one committed fixture creates and removes a temporary
  file there per broad run). Its complete-logit captures exist **only** there; the
  archived digest rows are the permanent record. Recorded evidence that exists only in
  temporary storage: the 24 binary captures (28.5 MB). They were not copied into this
  archive (size policy); instead every digest was independently recomputed and
  `probes/README.md` records the regeneration path.

## 2. Milestone 2 — independent runtime review

Full detail: [`runtime-verification.md`](runtime-verification.md),
[`finding-dispositions.md`](finding-dispositions.md), raw matrix in
[`raw/probes/`](raw/probes/).

Every deferred defect was **reproduced on the `b661e97` source** and **confirmed
corrected at HEAD**, including two 012D-authored probes for boundaries the 012C
fixtures do not reach:

| Item | Before (`b661e97`) | After (HEAD) |
|---|---|---|
| RH-1 handled exceptions | `+2` data cells per HTTP rejection, `+3` per failed CLI load, FP 0 | `0` / `0` over three rounds; every discard site confirmed inside the throw branch only |
| RH-2 interrupted load | mapping stranded (`mapped=-1`, live map address), next load rejected "a Brain is already open" | `ready=0 mapped=0 map-addr=0 logits=0`; retry loads and generates; 10-boundary matrix clean |
| RH-3 allocation | "incomplete sampler storage" (capacity published without storage) | 3 sampler + 2 request boundaries: `-7112`, `acquired == released`, `cap 0`, all pointers clear |
| RH-4 interfaces | 65-byte startup stop silently accepted | shared `1..64` predicate, eight-stop cap, nine stops / empty array / 65-byte all rejected on the HTTP path too |
| RH-5 seed | explicit seed perturbed the shared four-cell RNG stream | omitted/`null`/`-1` continue the stream; explicit seeds are request-local and deterministic; out-of-range, fractional and string seeds are rejected before generation and map to HTTP 400 |
| RH-6 stop search | **8,256** haystack bytes (measured) | **506** (measured; derived `1+2+3+125·4`) — search-input length only, no timing claim |
| N01 runner convention | historical sign convention ambiguous | rename only; recomputation reproduces `1.0 / 0.0 / 0.0` |

Additional 012C corrections (cold-load stack leaks in `ml-strip-ws`, `ml-path-stat`,
`ml-expand-path`, `arch-source-abs`; CLI prompt lifetime; the `api-apply-strict`
underflow; the accept-loop guard) were reviewed and confirmed necessary and correct;
the `ml-expand-path` case was a real latent crash, not cosmetics.

**Identifier reconciliation:** RH-1…RH-6 and N01 are consistently assigned across the
register, the 012B handoff and the 012C dispositions. The only imprecision is that
012C's summary table merges RH-4 and RH-5 into one row.

## 3. Milestone 3 — public claims

Full detail: [`public-claims-verification.md`](public-claims-verification.md);
machine-readable arithmetic in
[`benchmark-ratio-reconciliation.json`](benchmark-ratio-reconciliation.json).

Eleven of the twelve claim families verify against the archived evidence (CPU-only
qualification, RSS scope, sampled-vs-committed, portable/native dependencies,
non-vectorized elementwise, context capacity vs exercised positions, activation
claims, historical benchmark labeling, expenditure arithmetic and its exclusions,
mixed-suite labeling). Two residual label gaps are minor.

**Material finding.** The 012B statement that the review's pooled worst-case ratios
"could not be reproduced from the archived raw rows" is **incorrect**. Both published
sets are reproducible from the archived `011A` rows (digests verified against 012B's
own record) and they measure **different quantities**:

* review: fastest **single llama.cpp row** ÷ slowest **single FORTHBrain row**, stage-2
  confirmation rows → `4,934,266/2,866,645 = 1.7213`, `15,920,241/10,134,588 = 1.5709`,
  `2,556,898/1,815,758 = 1.4082`, `2,557,804/1,837,518 = 1.3920` — matching the
  reviewer's own quoted microsecond pairs exactly;
* 012B: fastest **llama.cpp cell median** ÷ slowest **FORTHBrain cell median** over the
  same pool → `1.7929`, `1.5806`, `1.4679`, `1.4506`.

Row extrema are necessarily further out, so the review's is the *more conservative*
bound. `docs/benchmarks.md:38` and `site/benchmarks.html:61` correctly label the
published number as a median comparison and need no change; the **active**
`docs/announcements/ready-to-review/adversarial-review-article.md:43` must be corrected,
because it disparages the reviewer's arithmetic on a false premise ("Later evidence
governs — including evidence against the reviewer").

`012B` deliberately left `docs/announcements/**` out of scope and flagged it for owner
decision before republication; those files still carry the matched-10-thread RSS scope
(4 files), the `libm expf` label (4 files) and the "only archived cross-engine
comparison" phrasing (2 files). Historical `alpha.1` material was correctly left
unrewritten.

## 4. Milestone 4 — regression coverage

Full detail: [`regression-coverage-analysis.md`](regression-coverage-analysis.md),
[`regression-results.json`](regression-results.json), transcript
[`raw/broad-012d.log`](raw/broad-012d.log).

* Independent recount of the archived 012C final log reproduces **350 ran / 314 OK /
  0 failed / 0 errors / 36 method skips / 4 class-setup skips** exactly; the four
  class skips hold out 8 + 9 + 6 + 7 = 30 methods (verified by static per-class counts),
  giving 380 discovered.
* **My own broad run at HEAD** (`python3 -m unittest discover -s tests -p 'test_*.py' -v`):
  380 discovered (independent discovery: 380 methods, 0 import errors), **350 counted,
  314 passed, 0 failed, 0 errors, 36 method-level skips, 4 class-level exclusions
  (30 methods), 66 not exercised, exit status 0, 2470.432 s (41 min 10 s)**. Counts are
  identical to 012C's run on the same production/test bytes (`git diff 3100df1 HEAD`
  touches only `experiments/`).
* **Why each group was skipped:** every one of the 66 is 27B-gated; the reference
  capture tools are present, so the "capture tool" half of the 20-message is not the
  binding cause. Nothing was introduced or hidden by 012C: the 13 public pins are exact
  011C `commit_mapping` translations (13/13), and the one prerequisite 012C added
  converts a setup **error** into method-level **skips** for an already-documented
  optional model.
* **Restored without loading the model:** with the real 27B file configured,
  `tests.test_qwen27b_compatibility_009i1` (9 methods, OK, 10.281 s) and one 009HR1
  metadata method (OK, 0.067 s) pass; swap and system-free memory were unchanged across
  the run. **66 → 56 remain unexercised**, all requiring a 27B load or capture-binary
  run. Exact follow-up command recorded in the analysis file.
* A zero exit with 66 methods not exercised is **not** a completely passing suite.

## 5. Milestone 5 — numerical validation

Full detail: [`numerical-equivalence-results.json`](numerical-equivalence-results.json),
[`capture-verification.json`](capture-verification.json),
[`head-parity-reproduction.json`](head-parity-reproduction.json).

* Model identities verified: SmolLM2 91,893,088 B / `bcc3af28…04b03`; Qwen3.5-0.8B
  1,186,443,520 B / `167183ae…2805` (equal to the pinned `SMALL_SHA256`); 27B file size
  31,457,991,680 B (digest **not** recomputed — same limitation 012A recorded).
* Production bindings, comparable configuration (fresh process per revision/model/mode,
  one worker, batch one, greedy, capacity 32, state reuse), committed decode steps
  (`used=2/0`, `3/2`, `5/reused 3`, `5/full replay`), capture boundaries (4 sequential
  phases per file, per-phase sizes 196,608 / 993,280 bytes) and reference/candidate
  revisions (`b661e97`, `4415d72`) all verified against `raw/parity.log` and `probes/parity.fs`.
* All **24 paired complete-logit vectors independently re-hashed** from the preserved
  captures: every per-phase digest matches both archived digests, every pair is
  byte-identical, **14,278,656 bytes per revision** (28,557,312 compared).
* **Independent HEAD-epoch reproduction** (closes the gap that 012C's candidate was
  `4415d72`, not HEAD): `(smollm2, native)` and `(qwen08b, native)` re-measured at HEAD
  match the archived per-phase digests at **all four stages**, so the post-`4415d72`
  production changes are non-numerical on these paths.
* Fresh suite evidence at HEAD: 010B.2 (direct vs server-stream vs post-cancellation
  recovery, same SHA-256 `6375bf29…`, 0.0 max diff) and 010B.3 (10 API-vs-fresh cases,
  0.0 max diff, bitwise identical) are **identical to the archived 012C copies**.
* **27B remains the outstanding validation item**: model loading, ordinary server
  generation, a committed decode step, seeded/greedy inference, incremental
  continuation, rejected-request recovery and complete-logit equivalence were **not**
  performed. Deferred twice (012C, 012D) for host reasons: two owner-operated inference
  services were resident and swap was ~40.7 of 42.0 GiB in use with 30% system-free
  memory. No small-model result is being offered as a 27B result.

## 6. Release blockers (summary — see `release-readiness.md`)

1. Correct the false non-reproducibility paragraph in the active article draft.
2. Correct or retire the four announcement files before any alpha.2 republication
   (matched-10-thread RSS scope, `libm expf`, "only archived").
3. Run the 27B validation on a suitable host, or disclose that no 27B inference was
   executed against the remediated build.
4. State the regression coverage honestly (314 of 350 executed; 66 not exercised;
   56 after the bounded metadata restoration).
5. Optional hygiene: the absolute path in `012B`'s `recalc.py`.

Explicitly **not** blockers and correctly outside alpha.2: Metal acceleration, Qwen4
architecture support, additional activation research, longer CPU comparison campaigns,
documented worker-instability limitations, further performance optimization, the
accepted 012A limitations/open questions and the research backlog, and libcc cache noise.

## 7. Deliverables in this archive

`REPORT.md` · `runtime-verification.md` · `finding-dispositions.md` ·
`public-claims-verification.md` · `benchmark-ratio-reconciliation.json` ·
`regression-coverage-analysis.md` · `regression-results.json` ·
`numerical-equivalence-results.json` · `archive-integrity.json` ·
`release-readiness.md` · `capture-verification.json` ·
`head-parity-reproduction.json` · `probes/` (6 probes + README) ·
`raw/` (before/after matrix, broad transcript, fresh suite evidence, host snapshot).

Incremental milestone updates were kept in the resumable checkpoint
`build/tmp/012d/PROGRESS.md`; this report was written once at the end rather than
created at the start and updated per milestone.

## 8. Process and repository state

* Nothing merged, pushed, tagged, published or deployed; no history rewritten; the
  protected colon directory untouched; `build/tmp/012c/` preserved.
* No assignment-owned process remains: `build/tmp/012d/pids/` is empty and no `gforth`,
  `unittest` or driver process of 012D is alive. Owner-operated inference services were
  never signalled.
* Only intended files are staged; the only working-tree changes are the new
  `experiments/012d-independent-final-verification/` tree.
