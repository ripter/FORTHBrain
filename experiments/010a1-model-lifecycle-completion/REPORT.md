# 010A.1 — Model lifecycle and loading interface completion

**FORTHBrain — The programmable neural computer.**

Assignment 010A.1 resolves the ten findings (F1–F10) of the independent 010A.R
review, finishing the model-loading lifecycle and information interfaces as
reliable foundations for the future standalone API server. Unified loading
was not redesigned; the API server was not implemented.

**Result: the failed-replacement information surface is now consistent and
safe (F1); pre-flight is a complete structural admission gate for all three
supported configurations (F2); the pooled `/strict N` selection is verifiable
from `/ops` (F4); the graduated 27B no longer carries an experimental label
(F5); the durable 27B suite records its batch evidence at the prefill
boundary (F6); the historical evidence manifest is verifiable with a
documented command (F7); the duplicated dead block in `tools/bench-pids.py`
is removed (F8); the 27B working-set and decode-rate documentation is
corrected with verified, configuration-identified numbers (F3, F9); and
ordinary `/load` performs the requested validation exactly once per request
(F10).** All corrections are bounded application-lifecycle changes; numerical
kernels, the contract architecture, execution defaults and the
one-architecture-package-per-process restriction are untouched.

## 1. Repository state

| Item | Expected | Actual |
|---|---|---|
| Canonical HEAD at start | `5c4014983649b6ec1cd998db7643fa26a163507c` | `5c4014983649b6ec1cd998db7643fa26a163507c` |
| Canonical HEAD at completion | — | `7174912116ec56881b394caf158b6151cf38cdbf` (completion commit; closed by a one-line integrity-record commit) |
| Working tree at start | two untracked recovery drafts only | `tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs` (byte-identical to the recorded SHA-256s, untracked, never staged) |
| R002 research worktree | read-only at `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | unchanged, clean (start and completion) |

Model in use: DeepSeek V4 Flash Latest (`openrouter/~deepseek/deepseek-v4-flash-latest`).
Not a Claude or Anthropic model; eligible under AGENTS.md. No delegated
subagent and no local model advisor was used; no model ran concurrently with
timing work (this assignment ran no timing campaign).

## 2. F1 — failed replacement and engine information consistency

The review's reproduction is now byte-for-byte reproducible **before** the
correction: running the same probe against the pristine 010a baseline
(`git archive HEAD`, isolated checkout) ends in `SIGSEGV` (rc=139) at
`fb-support-class$` with stale identity strings and a corrupted throw code
(`evidence/f1-before-fix.out`). Investigation found **three** root causes:

1. **Gforth 1.0.2 aborts when a `case`/`of`/`endof` default branch contains a
   compiled string and no `of` matches.** `fb-support-class$` crashed for
   class 0 even in a fresh process with no load ever (minimal repro: a
   `case 1 of s" A" endof s" B" endcase` with selector 0 aborts). This is the
   review's observed "process aborts: Invalid memory address". The word is
   rewritten without `case`; the same latent abort pattern was fixed in
   `arch-batch-fallback$`, `cgen-replay-reason$`, `cli-prog-label` and
   `cli-stop-kind$`.
2. **The `(fb-open)` failure clauses (`brain-close nip throw`) displaced the
   throw value** across the catch boundary. They now use the codebase's own
   no-locals catch pattern (`>r … r> throw`, per `src/generate-cached.fs`),
   so the original diagnostic always surfaces.
3. **`fb-close` cleared only `ml-class-v` and `ml-bytes-v`.** It now clears
   the whole `ml-*` surface through the new engine word
   `fb-model-info-reset`; identity strings never describe a previously
   unloaded model.

After the correction the same probe runs fully: loaded → failed replacement →
consistent unloaded surface (class `none`, all `$`-words empty, params 0,
bytes 0) → recovery load → `PROBE_F1_010A1_OK` (rc=0;
`evidence/f1-after-fix.out`). The stable failure contract is the diagnostic
string — identical through `fb-load` and `fb-open` in one process
(`cgen: max-seq must be in [1, 4096]`) — while Gforth's numeric codes remain
documented as unstable (matching the review's §4 recommendation). Durable
regression: `tests/model-lifecycle-010a1.fs` + `tests/test_model_lifecycle_010a1.py`
(repeated failure and recovery ×3, normal unload, replacement, byte-identical
generation after recovery, `fb-load-swap` contract, inspection-count proof).

## 3. F2 — complete supported-model admission validation

New engine contract defer `arch-tensors-ok` (default: no requirements),
implemented by the packages as pure, allocation-free predicates built from
the same shape/type expectations as their initialization validation, sharing
`fb-tensor-req` (`src/model-load.fs`):

- **SmolLM2-135M**: global tensors (token_embd Q8_0, output_norm F32,
  optional tied output) + all 30 blocks × 9 suffixes with exact shapes and
  Q4_0/Q4_1 matmul formats.
- **Qwen3.5-0.8B**: global tensors + per-block checks (full-attention blocks:
  11 tensors; recurrent blocks: 14 tensors), dims derived from metadata
  exactly as `q35-init`/`q35r-init` (head-dim = key_length; conv-dim =
  2·state·group + state·dt_rank).
- **Qwen3.8-27B**: no new code — its configuration probe
  (`q35m-target-27b-profile?`) already validates the complete tensor layout;
  preserved unchanged.

`(fb-load-check)` evaluates the predicate on the scratch mapping; a loaded
model is never touched, and no replacement Brain is allocated to validate a
candidate. Verified per configuration (synthetic fixtures + real-model
positive controls; `admission-validation-results.json`): valid models pass;
missing required tensors fail; wrong dimensions fail; unsupported formats
fail; metadata-only and zero-tensor files fail — each with a symptom-naming
detail line plus the admission summary diagnostic; loaded models survive
every rejected replacement. Structural admission is explicitly distinguished
from runtime initialization failures (allocation, backend, `max-seq`
bounds), which remain swap-phase with the clean-unloaded rule. Durable
drivers: `tests/model-admission-010a1.fs`,
`tests/model-admission-qwen35-010a1.fs`,
`tests/test_model_lifecycle_010a1.py`; the fixture writer
(`tests/gguf_synth.py::synth_gguf_tensors`) now emits GGUF v3 tensor
directories with the engine's value-type codes.

## 4. F3–F10 — bounded corrections

Full disposition table with per-item changes: `finding-dispositions.md`.
Summary:

- **F3** — the 27B working set is capacity-dependent; verified
  165,324,032 B at capacity 64 and 425,410,560 B at capacity 2048 (this
  assignment's own bounded loads); corrected in this archive, the engine's
  limitation string, and the README, distinguishing context capacity from the
  associated allocated memory; the mmap'd 31.46 GB weight file is separate.
- **F4** — `/ops` (`q35m-ops-info`) now reports the live pool kernels
  (`pool-f16-kernel` etc.), so `/strict 4` shows
  `r002-f16-f2-pw-ldnp` / `r002-bf16-f2-pw-ldnp` versus the incumbent pool.
- **F5** — the 27B notice reads `note: Qwen3.8-27B active; large model —
  use /thinking off and small /max-tokens for faster turns.` (no
  "experimental:").
- **F6** — the durable 27B suite prints `eff=8 fb=none` at the prefill
  boundary, before the continuation (`evidence/qwen27b-f6.out`); its logit
  evidence remains byte-identical to the archived 010a captures
  (`80a3801a…` / `4b7ab782…`).
- **F7** — historical manifests untouched; this archive's manifest excludes
  itself, and the documented command verifies the 010a manifest with its
  self-entry excluded (22/22 OK; see `archive-integrity.json`).
- **F8** — duplicated dead block removed from
  `tools/bench-pids.py::record_child`; process-lifecycle regression 5/5.
- **F9** — 27B decode documented as ~2.6–3.6 tok/s at 10 workers / batch 8 /
  short prompts on the tested M3 Max (010A.R's 2.60 tok/s and this
  assignment's bounded 3.59 tok/s measurement), prefill reported separately,
  with the configuration identified; no new timing campaign.
- **F10** — new engine word `fb-load-swap` (check-free swap half); the CLI
  runs check + swap, so `/load` performs one full validation per request
  (`fb-load-check-count`, durable assertion), while `fb-load` keeps its
  complete validation guarantees for direct (server) callers.

## 5. Numerical and usability validation

- **27B**: `tests/qwen27b-load-010a.fs` reproduces the archived evidence
  byte-for-byte (prefill `80a3801a57e9c795…`, unified/legacy post
  `4b7ab782c2b0decb…`), with effective batch 8 / no fallback; unbounded
  ordinary `/load` (no experimental selector), `35->08` replacement.
- **0.8B**: `tests/qwen35-load-010a.fs` — unified/legacy byte parity,
  batched prefill, decode proof, incremental reuse, replacement.
- **SmolLM2**: lifecycle suite — generation byte-stable across failed
  replacements (baseline vs recovered captures identical).
- Strict-parity selection unchanged; `/strict`/`/workers` re-application
  intact (010a CLI suites pass).
- Portable/native and profile behavior untouched (covered by the preserved
  suites in the broad regression).

## 6. Regression

Focused suites run throughout implementation; one broad regression discovery
after stabilization (`python3 -m unittest discover -s tests -p 'test_*.py'`
with the established Gforth 1.0.2 environment, native build, isolated libcc
cache, `TERM=xterm-256color`):

- **discovered: 318 · executed: 318 · passed: 318**
- **failed: 0 · errored: 0 · skipped: 0 · exit code: 0**
- raw log preserved at `build/tmp/010a1/broad-regression-final.out`

Baseline at 010a HEAD was 310 passing; 010A.1 adds 8 durable tests
(`tests/test_model_lifecycle_010a1.py`: 5, `tests/test_cli_010a1.py`: 3).
The first broad discovery (318, 11 affected) is preserved too: every failure
shared one root cause — the shared tensor-admission helper initially lived in
`src/model-load.fs`, which the standalone architecture-package include paths
do not load; moving it to the contract module `src/architectures.fs` fixed all
11 (each re-verified in its suite), and the final discovery is clean. No
acceptance criterion was weakened (`regression-results.json`).

## 7. Update: no user-facing command names changed

The documented quick-start (`/load`, `/info`, `/ops`, `/strict`, `/unload`)
is unchanged; the following outputs changed and were verified:

```text
fb> /load <degenerate file with valid metadata, missing tensors>
model loading: required tensor token_embd.weight is missing
load failed: model loading: the candidate does not satisfy the required tensor layout of its validated configuration
fb> /info            <- loaded model preserved and still reported

fb> /load <Qwen3.8-27B>
note: Qwen3.8-27B active; large model — use /thinking off and small /max-tokens for faster turns.

fb> /strict 4
fb> /ops
  ...
  pool-f16-kernel  -> r002-f16-f2-pw-ldnp
  pool-bf16-kernel -> r002-bf16-f2-pw-ldnp
```

(The `/load smollm2`, `/load qwen35-0.8b`, `/load qwen35-27b` shortcuts, the
deprecated `/load-experimental-27b` alias, `/workers`, `/batch`, `/stats`
and `/info` workflows are unchanged and covered by the preserved 010a CLI
suites.)

## 8. Remaining limitations

- One architecture package per process (cross-package requires a restart);
  replacement within a package works in-process.
- Gforth's numeric throw codes are unstable across repeated caught failures;
  diagnostics are the contract.
- The historical intermittent worker-slice mismatch and the wider-module
  native SIGILL limitation remain documented as unresolved (not reopened).
- The kv-cache include-ordering rule keeps the qwen35 admission suite in its
  own process.
- `general.parameter_count` is absent from the recorded models (reported
  unknown).
- No HTTP/OpenAI endpoints, no automatic tuning, no new kernels, no new
  architectures, no Brainware, no GPU path — unchanged scope.

## 9. Files

- `REPORT.md` · `finding-dispositions.md` · `model-lifecycle-contract.md`
  · `execution-diagnostics.md` · `api-server-readiness.md`
- `admission-validation-results.json` · `failure-recovery-results.json`
  · `numerical-parity-results.json` · `regression-results.json`
  · `archive-integrity.json`
- `evidence/` — before/after F1 probe transcripts, lifecycle suite log,
  27B F6 transcript, admission transcripts, CLI F9 measurement log, logit
  capture pair (baseline vs recovered), `sha256.sum` manifest (non-self-
  referencing; verification command in `archive-integrity.json`)

## 10. Duration and workspace

Active work approximately 22:30–01:10 UTC (2026-12-07/08), including the
broad regression; temporary artifacts under `build/tmp/010a1/` (gitignored):
scripts, logs, pids (empty at completion), captures promoted into this
archive. No assignment-owned process remains running.
