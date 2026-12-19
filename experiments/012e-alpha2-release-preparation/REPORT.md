# 012E — Final corrections, validation and alpha.2 release preparation

**Verdict: A — Alpha.2 ready for owner publication.**

| | |
|---|---|
| Branch | `development/012-adversarial-review-remediation` |
| Starting commit | `777688f64e6f66cbf54cd1753ab4fe618c598848` (verified ancestry: `00cc7b7` alpha.1 → `dbbc816` 012A → `b661e97` 012B → `cc808d0` 012C → `777688f` 012D) |
| Milestone 4 content commit | `538a53b0e5be31954578bc9f4d5ab64db26ba410` |
| Final commit | evidence-closeout commit containing this finalized report; local release candidate branch `release/v0.1.0-alpha.2` points here |
| Runtime model | DeepSeek Flash Latest (`~deepseek/deepseek-flash-latest`) via OpenRouter/OpenCode (session runtime model; not Claude/Anthropic) |
| Subagents / local advisors | none |
| Budget / telemetry | no reliable session-cost telemetry exposed by the harness; no session cost estimated or invented. Owner-confirmed prior assignment metered charges ($1.69 `012C` closeout, $2.54 `012D`) are reconciled in the ledger; `012E` remains an `unknown` metered row. |

## 1. Milestone 1 — Final evidence and publication corrections

Committed as `23bed1c407065cf706b709ca7aa2bab211248f33`.

- **Benchmark-ratio reconciliation:** corrected the false non-reproducibility
  paragraph in `docs/announcements/ready-to-review/adversarial-review-article.md`.
  The review's `1.721/1.571/1.408/1.392` are reproducible single-row extrema over
  the archived Stage-2 confirmation rows; the `012B` `1.79/1.58/1.47/1.45` are
  reproducible cell-median extrema over the same pool. They are different
  statistics, not contradictory. The smaller row-extreme bound is retained as the
  more conservative separation claim; headline median figures remain labelled as
  medians. Additive erratum: `ERRATA.md` E-1.
- **Announcements:** corrected all four files identified by `012D` and explicitly
  retired the historical alpha.1 top-level drafts. Current ready-to-post materials
  were swept for matched-thread RSS attribution, `expf` terminology, "only
  archived", unsupported benchmark figures, activation-intervention scope,
  universal-superiority wording, and stale alpha.1 expenditure. Historical
  alpha.1 drafts are clearly distinguished from current alpha.2 material.
- **Absolute-path hygiene:** historical `012B` `recalc.py` left byte-for-byte
  unchanged. Repository-relative successor `probes/recalc_benchmarks.py` reproduces
  every computed field of `012B`'s `benchmark-recalculation.json` (only the free-text
  `method` provenance differs). Evidence: `benchmark-recalculation-recheck.json`,
  `raw/recalc-recheck-compare.json`, `ERRATA.md` E-2.
- Full row-by-row dispositions: [`finding-resolution-matrix.md`](finding-resolution-matrix.md).

## 2. Milestone 2 — Restored full regression coverage

Committed as `508b78198e76b3b2d976b107d2f7eae8802c3d7d`.

- **Host suitability before model load:** macOS 27.3 arm64, 16 CPU cores, 128 GiB
  unified memory, 85% system-wide memory free, one owner-operated `llama-server`
  observed and left untouched; model identities re-hashed before use:
  `SmolLM2-135M` 91,893,088 B, `Qwen3.5-0.8B` 1,186,443,520 B,
  `Qwen3.8-27B` 31,457,991,680 B (`af36ecb6…0377`). Evidence:
  `raw/host-snapshot-start.txt`, `raw/model-identity.json`.
- **Configuration:** documented ARM64 Gforth 1.0.2 (`gforth-fast`), native
  libraries (`FORTHBRAIN_LIBDIR=<repo>/build`), `TERM=xterm-256color`,
  `OPENBLAS_NUM_THREADS=1`, populated checkout-local libcc cache, all three
  supported models configured via `FORTHBRAIN_SMOLLM2`,
  `FORTHBRAIN_QWEN35_08B`, and the real `FORTHBRAIN_QWEN38_27B`, pinned reference
  tools present, fresh evidence directories under `build/tmp/012e/`.
- **Command:** `python3 -m unittest discover -s tests -p 'test_*.py' -v`
  with `environment` as above; sanitized transcript at `raw/broad-012e.log`.
- **Result:** **380/380 discovered methods passed** (`Ran 380 tests in 2493.910s`, `OK`, exit status 0; 0 failures, 0 errors, 0 method skips, 0 class `setUpClass` skips, 0 not exercised). Independent discovery at HEAD confirmed 380 methods and 0 import errors. Exact counts, durations, independent discovery,
  skip inventory (expected zero), and environment are in `regression-results.json`.
  Process note: an earlier outer shell wrapper hit a 600 s tool timeout (partial transcript preserved as `raw/broad-012e-interrupted-wrapper.log`), and a complete subsequent run exposed one missing gitignored prerequisite: `build/scratch-009g3/refstep/t0/l_out-0.bin` (379 passed / 1 failed, `raw/broad-012e-prerequisite-missing.log`). That historical 009G.3 reference-step fixture was restored read-only from the canonical private reference build; its SHA-256 `10de3e84afa8d01882edce909c4592aac37ff1b29127ec09c695ddd3683bab88` matches the archived 009I.5A2/5A3/5A4/5A5 build manifests (`raw/prerequisite-fixture-restoration.json`). No test or production code was modified; the clean full rerun above then passed 380/380.
- Fresh test evidence JSON produced during this run is archived under
  `raw/broad-evidence/`.

## 3. Milestone 3 — Bounded Qwen3.8-27B numerical closure

Committed as `9b2bcbd7d0bd7a7f292efeb4187b183575852d8c`.

- **Model provenance:** `Qwen3.8-27B-UD-Q8_K_XL.gguf`, `31,457,991,680` bytes,
  SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
  (complete digest recomputed, unlike 012D's size-only check), identity verified
  before both probes.
- **Direct-engine complete-logit validation:** `probes/qwen27b_parity.fs` ran in
  fresh processes for the pre-remediation baseline `b661e97` and HEAD, with
  identical numerical configuration (native backend, one worker, batch 1, greedy,
  capacity 32, state reuse enabled, streaming off). Four complete FP32 vectors
  (248,320 logits = 993,280 B each; 3,973,120 B per revision) were captured at:
  prefill (`used=2, sampled=0`), committed decode (`used=3, sampled=2`, one
  committed decode forward beyond prefill), compatible incremental continuation
  (`used=5, reused=3, replay=false`), and edited-history replay (`used=5,
  reused=0, replay=true`). An independent fresh process then performed forced
  full replays of the exact token histories for all four phases. All four complete vectors were byte-identical across baseline, HEAD, and fresh replays (3,973,120 B per revision; zero differing bytes; phase SHA-256 prefixes: prefill `7d5e0d46…`, decode `05eee52f…`, continuation `fd08df4c…`, edit `82cd698b…`). Baseline and HEAD state counters were identical at all phases; histories were prefill `[100,101]`, decode `[100,101,198]`, continuation `[100,101,198,200,200]`, edit `[123,101,198,200,271]`.
- **Production server validation:** real `server.fs` with `qwen38-27b`, context
  128, 4 workers, batch 1, native, `--gemm r002 --elem native`, thinking off, and
  `--log-stats` exercised: ordinary model load/banner (`qwen35-27b`, supported,
  native), non-streaming greedy generation with actual committed decode steps,
  streaming SSE parity with non-streaming (text/finish/usage exact, role/ID/model/
  created consistency, usage chunk before `[DONE]`), compatible incremental
  multi-turn continuation (`reused_tokens > 0`, `replayed=false`), edited-history
  replay (`replayed=true`, `reused_tokens=0`), request-local seeded sampling
  (same seed deterministic across stream/non-stream; post-seed greedy unchanged),
  four rejected requests (`repeat_penalty`, 65-byte stop, out-of-range seed,
  unknown streamed model) followed by healthy `/health` and matching greedy
  recovery, and clean `SIGTERM` shutdown (`returncode=0`, shutdown banner).
  Evidence: `27b-server-validation.json`, `raw/27b-server-requests.json`,
  `raw/27b-server.out`, `raw/27b-server.err`.
- **Numerical equivalence summary:** `numerical-equivalence-results.json` combines
  the inherited 012C/012D small-model complete-logit results (24 paired vectors,
  zero differing bytes, fresh HEAD-epoch reproduction, fresh 010B.2/010B.3
  evidence) with the new 27B baseline-vs-HEAD and independent-fresh results.
  All inherited small-model and new 27B checks pass (`all_verified: true`; small models 24 paired vectors / 14,278,656 B per revision; 27B 4 phases / 3,973,120 B per revision, zero differing bytes).
- **Scope boundary:** bounded validation only. No long-context stress campaign,
  fresh performance comparison, hardware optimization, cross-engine 27B logit
  equality claim, or new activation research was performed. Decode equivalence is
  not inferred from prefill-only captures.

## 4. Milestone 4 — Alpha.2 release preparation

Committed as `538a53b0e5be31954578bc9f4d5ab64db26ba410` (content); final report/validation evidence closeout is the commit containing this report.

- Updated README, website pages (`site/index.html`, `benchmarks.html`,
  `programmable.html`, `architecture.html`, `ai-development.html`, `history.html`,
  `faq.html`, `site/README.md`, architecture SVG label), docs (`benchmarks`,
  `faq`, `models`, `programmable-neural-computation`, `troubleshooting`,
  `development-history`, `research-index`, `roadmap`, `vision`, `visual-identity`,
  `development-costs.*`), Security, publication checklist, and announcements.
- Added `docs/releases/v0.1.0-alpha.2.md` and
  `docs/releases/github-release-v0.1.0-alpha.2.md`. Explained that alpha.2 follows
  independent adversarial scrutiny and contains correctness, reliability,
  documentation, and reproducibility improvements; highlighted handled-exception
  recovery, model-lifecycle rollback, allocation ownership, request-local seeded
  sampling, bounded stop-sequence matching, precise benchmark/memory reporting,
  and independently verified numerical preservation. Explicitly did not claim
  Metal, new model architectures, new inference acceleration, or scientifically
  established neuron-specific behavioral control.
- **AI-development transparency:** updated `AI-DEVELOPMENT.md`, FAQ/site/release
  notes with 012A/012B local Qwen4-35B-A3B, 012C implementation OpenAI GPT-6.2
  Astra (`openai/gpt-6.2-astra#high`) including the documented provider-quota
  interruption and handoff, 012C recovery/evidence closeout Kimi Pro Latest,
  012D MiniMax-M4, and 012E DeepSeek Flash Latest. Added `012E` as an unknown-cost
  metered row (no telemetry, no invented figure).
- **Expenditure reconciliation:** added owner-confirmed `012C` closeout `$1.69`
  and `012D` `$2.54` without duplicate counting; post-`008E` tracked metered
  subtotal `$224.82`; documented non-overlapping metered AI lower bound `$311.27`;
  domain `$67.40`; combined documented subtotal `$378.67`. Astra subscription
  allowance not monetized; local Qwen4, unrecorded API windows, local compute,
  hardware, electricity, and human time excluded. See
  `expenditure-reconciliation.md` and `docs/development-costs.*`.
- **GitHub Pages workflow:** `.github/workflows/deploy-pages.yml` now triggers on
  `release/v0.1.0-alpha.2` (and its job guard accepts it) with the same pinned
  actions, validation, and `site/` artifact upload. Remaining manual owner action:
  add/allow `release/v0.1.0-alpha.2` in repository
  **Settings -> Environments -> `github-pages` -> Deployment branches and tags**
  (Pages Source remains GitHub Actions; no DNS change if alpha.1 domain setup is
  complete). Details in `PUBLICATION-CHECKLIST.md`,
  `owner-release-instructions.md`, and `publication-preflight.md`.
- Historical alpha.1 release notes and experiment archives were left unchanged.
  The original ten-document adversarial review is intact and remains explicitly
  framed as a fictional role-play; Anthropic did not commission, conduct, or
  author it.

## 5. Final validation

- `probes/validate_012e_release.py` → `final-validation.json`:
  **all 9 checks passed** (`all_passed: true`): `archive_integrity`, `production_source_unchanged`, `links_and_site`, `privacy_new_material`, `cost_ledger_arithmetic`, `benchmark_wording_and_arithmetic`, `announcements_and_release_notes`, `workflow_and_preflight`, `validation_evidence`. Validated content commit `538a53b0e5be31954578bc9f4d5ab64db26ba410`; final evidence commit only updates this report and the validation/archive records.
- `probes/archive_integrity.py` → `archive-integrity.json`:
  historical milestone trees checked `2,662` (alpha.1), `2,677` (012A), `2,685` (012B), `2,744` (012C implementation), `2,772` (012C completion), `2,825` (012D completion) paths; zero mismatches except the documented 100%-identical rename `focused-test-results.json` → `focused-regression-results.json` inside 012C's own intermediate archive commit `517d3f4` (012D documented; 012C completion and later are zero-mismatch); all ten original adversarial-review documents match the 012A manifest digests; protected 12-file colon staging directory fingerprint `e9405ad1…24128` unchanged; `main`, `release/v0.1.0-alpha.1`, and annotated tag `v0.1.0-alpha.1` remain at `00cc7b73dc85ee37de948a1273708928ffdbb232` with tag object `24609968…`.
- `final-claims-validation.md` records the final claim-family checks (benchmarks,
  memory scope, activation scope, costs, release notes, announcement limits,
  links/assets, workflow, privacy, historical integrity).
- **No production code changed during 012E:** `git diff --name-status 777688f --`
  (and working-tree additions) contains no path under `src/`, `tools/`,
  `architectures/`, `backends/`, `chat/`, `tests/`, `bench/`, `assets/`, or any
  top-level production file. Only documentation/site/workflow/archive-012e changes.
- **Temporary evidence:** `build/tmp/012c/` was preserved and assessed read-only
  (`raw/012c-temp-evidence-assessment.json`: all 6 small-model binary capture pairs
  / 24 phase vectors re-hashed and matched; 28,557,312 bytes total). No file in
  `build/tmp/012c/` was deleted or modified by 012E. `build/tmp/012e/` contains
  assignment-owned scratch/caches/captures/logs (gitignored); pids verified empty.
- **Worktree/branch state:** development branch remains active for owner review;
  local `release/v0.1.0-alpha.2` created at this candidate; `main`,
  `release/v0.1.0-alpha.1`, and tag `v0.1.0-alpha.1` unchanged; no alpha.2 tag
  created; nothing pushed, published, deployed, or announced.

## 6. Deliverables in this archive

`REPORT.md` · `finding-resolution-matrix.md` · `regression-results.json` ·
`27b-validation-results.json` · `27b-server-validation.json` ·
`numerical-equivalence-results.json` · `final-validation.json` ·
`final-claims-validation.md` · `archive-integrity.json` ·
`publication-preflight.md` · `owner-release-instructions.md` · `ERRATA.md` ·
`expenditure-reconciliation.md` · `benchmark-recalculation-recheck.json` ·
`probes/` (reproduction scripts and README) · `raw/` (logs, sanitized host/model
snapshots, raw server request transcript, fresh test evidence).

## 7. Verdict

**A — Alpha.2 ready for owner publication.** All bounded release requirements identified by 012D are resolved with archived evidence; no production correctness defect or release-blocking publication problem remains. Local `release/v0.1.0-alpha.2` is prepared for the owner to tag and publish with the guarded commands in `owner-release-instructions.md` / `PUBLICATION-CHECKLIST.md`; nothing was pushed, tagged, published, deployed, or announced.
