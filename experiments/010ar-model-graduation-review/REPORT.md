# 010A.R — Independent verification of unified model loading and supported-model graduation

**FORTHBrain — The programmable neural computer.**

Targeted integration and application-usability review of assignment 010A
(`experiments/010a-unified-model-loading/`). No production code was modified.
No numerical kernel, no hardware benchmark campaign, no HTTP/OpenAI endpoint,
no Brainware, no new architecture, and no removal of the
one-architecture-package-per-process restriction was attempted.

## Overall assessment

**B — Specific correction or additional validation required.**

No material model-loading, resource-management or numerical-correctness defect
was found. Every claim in the 010A report that this review could test held,
including byte-exact reproduction of the archived 27B evidence. Two concrete
gaps in the **engine interface contract** (F1, F2) and four documentation /
evidence-precision defects (F3–F6) require correction before the engine words
are used as an admission gate and error-reporting surface by the planned
standalone server. The gaps do not affect the ordinary public `/load` path,
which this review exercised end to end for all three supported models.

## 1. Repository state

| Item | Expected | Actual |
|---|---|---|
| Canonical HEAD at start | `d18870e448de67879a94d2535e2516769c0dae1d` | `d18870e448de67879a94d2535e2516769c0dae1d` |
| 010A implementation start | `5b1fc8960752167880c86c37d23ccff15cc4a590` | ancestor of HEAD (verified) |
| Working tree at start | two untracked recovery drafts only | `tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs` (byte-identical, untracked) |
| R002 research worktree | read-only at `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | unchanged, clean (start and completion) |

Model used: MiniMax-M4 (`minimax/minimax-m4`) via OpenRouter. Not a Claude or
Anthropic model; eligible under `AGENTS.md`. No delegated subagent and no local
model advisor was used. No model ran concurrently with timing work; this
assignment performed no timing campaign.

## 2. What was verified independently

All checks below were produced by this review, not read from the 010A archive.
Scripts and raw logs are under `build/tmp/010ar/` (gitignored).

### 2.1 Unified loading (assignment §1)

| Claim | Independent result |
|---|---|
| `/load` uses metadata-driven architecture selection | **Verified.** A SmolLM2-135M file presented as `Qwen3.8-27B-UD-Q8_K_XL.gguf` loads as `arch=llama config=smollm2-135m class=supported`. `general.parameter_count` is absent from all three recorded models, yet classification is correct — so selection cannot depend on the parameter count. |
| Supported configurations accurately classified | **Verified.** SmolLM2-135M, Qwen3.5-0.8B and Qwen3.8-27B all report `supported` with their documented limitation strings; an unvalidated `llama` dimension set, an unknown architecture and a tokenizer mismatch are all refused. |
| Unsupported configurations fail with useful diagnostics | **Verified** for 7 failure classes (bad magic, unknown architecture, unvalidated configuration, tokenizer mismatch, missing file, empty/whitespace path, unsupported `~user` form) — each with a distinct, category-naming message. |
| Selection does not depend on filename or parameter count alone | **Verified** (misnamed-file probe, plus the absent `general.parameter_count`). |
| Tokenizer compatibility is checked | **Verified** (`tokenizer.ggml.pre` mismatch refused before the configuration probe). |
| Tensor and architecture requirements are validated | **Partially verified — see F2.** Architecture and metadata-dimension requirements are validated at pre-flight; tensor requirements are validated at pre-flight **only** for the 27B profile. |
| Existing models preserved when replacement pre-flight fails | **Verified, strongly.** After 40 same-package + 40 cross-package pre-flight cycles and all 7 failure classes, the live GGUF state (`brain-map-addr`, `brain-map-size`, `brain-fd`, `g-kv-tab`, `g-t-tab`, `g-nkv`, `g-ntensors`, `g-base`, `g-size`) is bit-identical, the model is still loaded, the classification is unchanged, and the post-failure logits are byte-identical to the pre-failure baseline. |
| Failed initialization leaves a recoverable unloaded state | **Verified for the load-failure case** (`fb-load` with `max-seq` 5000 → `fb-loaded?`=0, `brain-open?`=0, then a valid `fb-load` recovers and generates). **See F1** for the failed-*replacement* case. |
| Scratch mappings, temporary allocations and GGUF inspection resources are released | **Verified.** 60 zero-tensor + 40 same-package + 40 cross-package inspection cycles in one process with a live model: no state drift, no heap corruption, and a subsequent full load + generation produces byte-identical logits. |
| The corrected zero-tensor-file double-free is genuinely resolved | **Verified.** 60 consecutive inspections of a zero-tensor GGUF (the exact reported class) in one process, followed by a successful load and generation with byte-identical logits. The fix (`0 g-kv-tab ! 0 g-t-tab !` before the scratch parse) is present in `src/model-load.fs`. |
| Model replacement correctly invalidates incompatible neural state | **Verified.** Replacement of a model with active generation state: `fb-context-used` 18 → 0, cache valid, post-replacement logits byte-identical to a fresh baseline. 27B → 0.8B in-process replacement also verified. |
| Deprecated experimental command delegates to the unified mechanism | **Verified.** `/load-experimental-27b PATH` prints the deprecation notice and loads through the same mechanism (`config=smollm2-135m` for a SmolLM2 path). |

### 2.2 Real-model usability (assignment §2)

All three models through the ordinary public `/load` path, using the existing
local weights:

| Model | Result |
|---|---|
| SmolLM2-135M | `/load smollm2` → `class=supported config=smollm2-135m`, 30/576/49152, `quant=f32=61 q4_0=207 q4_1=3 q8_0=1`, `work=188802084 B`. Generation, `/info`, `/unload` all work. |
| Qwen3.5-0.8B | `/load <path>` → `class=supported config=qwen35-0.8b`, 24/1024/248320, `quant=f32=133 f16=94 q8_0=93`, `work=70582272 B`. Actual generation ("Hello! How can I help you today"), batch=8/8, prefill 0.11 s, decode 50.87 tok/s, `/info`, `/unload`. |
| Qwen3.8-27B (bounded) | `/load <path>` **without** any experimental command → `class=supported config=qwen35-27b`, 64/5120/248320, `quant=f32=360 q8_0=453 bf16=53`, `work=425410560 B`. Actual generation, batch=8/8, prefill 15.02 s (0.87 tok/s), decode 2.60 tok/s, `/info`. |

**27B evidence reproduced byte-for-byte.** An independent run of
`tests/qwen27b-load-010a.fs` produced exactly the archived SHA-256 values:

| Capture | Independent | Archive |
|---|---|---|
| `27-unified-prefill.bin` | `80a3801a57e9c795…` | `80a3801a57e9c795…` |
| `27-unified-post.bin` | `4b7ab782c2b0decb…` | `4b7ab782c2b0decb…` |
| `27-legacy-post.bin` | `4b7ab782c2b0decb…` | `4b7ab782c2b0decb…` |

The prefill-vs-post-decode difference is 763,515 of 993,280 bytes — matching the
010A report exactly — and unified vs legacy post-decode vectors are identical.
This independently confirms the N-1 correction: real committed decode steps
occurred.

Supported same-architecture model replacement (27B → 0.8B in one process) is
verified. The documented cross-package limitation is verified: a `qwen35` file
requested while `smollm2` is selected is refused 40/40 times with
`model loading: smollm2 is active; the requested file needs the qwen35-0.8b
package` / `arch: one architecture per process; restart to load a different
Brain`, and the loaded model survives. **The restriction was not removed.**

### 2.3 Execution configuration (assignment §3)

| Property | Independent result |
|---|---|
| `/strict` selects the qualified implementations through the existing contract mechanism | **Verified.** `arch-ops-summary` changes from `f16=gemv-f16-f32-forth-fused2 bf16=gemv-bf16-f32-forth-fused2` to `f16=r002-f16-f2-pw-ldnp bf16=r002-bf16-f2-pw-ldnp`; the live pool kernel xts change from `gemv-f16-f32-forth-fused2` to `r002-f16-f2-pw-ldnp` in the pooled form. |
| Incumbent defaults | **Preserved.** A fresh `/load` binds the incumbent family; `/strict` is opt-in only. |
| Numerical parity | **Verified.** Complete 993,280-byte logit vectors are byte-identical for incumbent-pool, strict-single, strict-pool-4 and incumbent-pool-4 (0 differing bytes in every pair). |
| Correct production batch eligibility | **Preserved.** `eff=8 fb=none` in every native configuration (incumbent, strict single, strict pool). |
| Persistent-state compatibility | Not re-derived here; covered by `tests/test_009i5b_acceptance.py` (fresh vs incremental parity), which remains in the broad regression. |
| Custom-operation fallback | Not re-derived here; the batch-gate `ARCH-BATCH-FB-CUSTOM-OP` path is pre-existing 009I.4C behavior covered by the existing suites. |
| Portable execution | **Verified unaffected.** Portable binds `q8=gemv-q8_0-q8_0-scalar f16=gemv-f16-f32 bf16=gemv-bf16-f32` and produces different logits from native (674,640 differing bytes) — i.e. the strict selection does not leak into portable. |
| Reversibility | **Verified.** `forthbrain-parallel-on` after strict restores the incumbent pool; logits byte-identical to the original incumbent vector. |
| Advanced Forth operation replacement | Available (`/forth`, defer boundaries untouched; `src/r002-strict-native.fs` and the backend words are unchanged). |
| Documented commands describe the implementation | **Partially — see F4 and F5.** |

### 2.4 API server readiness (assignment §4)

A future server can load a supported model without the CLI (`fb-load` on
`forthbrain.fs` alone — every 010A engine suite does exactly this), read model
metadata and capability information (`fb-model-*`, `fb-support-class*`),
configure execution (`fb-use-*`, `fb-set-workers`, `fb-set-batch-size`,
profiles, sampling), handle loading failures (throwable diagnostics) and manage
the loaded-model lifecycle (`fb-loaded?`, `fb-close`, `fb-reset`). Two gaps
(F1, F2) and one missing engine interface are recorded in
`engine-interface-assessment.md` and `integration-readiness.md`.

### 2.5 Process lifecycle (assignment §5)

`tools/bench-pids.py` and its five durable tests pass (5/5). Twelve additional
independent checks pass, covering: removal of records for dead pids with no
kill attempt; preservation of an unrelated live process whose pid matches a
stale record (`killed=0`, `skipped_unrelated=1`, record retained, process
untouched); `verify_no_owned` failing while an owned process is live and
passing after cleanup; exactly one identity-verified kill; and an empty pid
directory at completion. Cleanup is limited to assignment-owned processes and
stale ownership records are handled conservatively. No broader process
management subsystem was implemented or required.

### 2.6 Step-2 documentation closure (assignment §6)

The additive erratum addresses all five 009I.5B.R findings with an explicit
disposition table (N-1 material evidence defect corrected; P-1 qualified; D-1
manifest supplemented with 7 files + SHA-256s; D-2 identity guidance corrected;
D-3 prerequisites documented). Both historical Step-2 archives are unchanged
(`git diff 5b1fc89..HEAD -- experiments/` outside `010a-unified-model-loading/`
is empty). The hardware benchmark campaign was not repeated.
See `step2-errata-closure.md`.

### 2.7 Repository integrity incident (assignment §7)

All seven verification points hold. The pre-assignment commit
`5b1fc89…` is an ancestor of HEAD; historical archives are byte-for-byte
unchanged; both recovery drafts are byte-identical
(`14538532…`, `4f91d6a6…`) and untracked; neither draft appears in any commit
on any ref nor in any tree of the assignment history; the R002 worktree is
unchanged and clean. No history was rewritten, no reference deleted, no reflog
expired and no object removed by this review. Residual artifacts are documented
in `repository-integrity-review.md`.

### 2.8 Regression evidence (assignment §8)

The archived broad regression result (310 discovered / 310 executed / 310
passed, 0 failures, 0 errors, 0 skips) was reviewed, not rerun. The three
updated expectations were inspected in source:

- `tests/test_009hr1_remediation.py` — `test_04_27b_selection_metadata_only_after_graduation`
  replaces the pre-graduation guard assertion. The engine change (ordinary
  validation now accepts the 27B) is the intended graduation, not a weakened
  criterion.
- `tests/test_interactive_ux_009i3a.py` — the `/load` menu description changed
  to "load a supported Brain". Accurate.
- `tests/test_terminal_rendering_009i3a1.py` — the "... 16 more" count became
  "... 17 more" because `/strict` adds one command row. Accurate.

**No acceptance criterion was weakened.** The changes reflect intentional
supported-model graduation.

Focused independent tests run by this review (the complete broad suite was not
rerun, per scope):

| Suite | Result |
|---|---|
| `tests/test_bench_pids_010a.py` | 5/5 pass |
| `tests/test_model_load_010a.py` | 2/2 pass |
| `tests/test_cli_loading_010a.py` | 7/7 pass |
| `tests/test_qwen_loading_010a.py::TestQwen08BLoading010A` | 5/5 pass |
| `tests/test_qwen_loading_010a.py::TestQwen27BLoading010A` | 5/5 pass |
| 010A.R independent engine suite (SmolLM2 process) | T1–T6 pass; T7 aborts on F1 |
| 010A.R independent lifecycle checks | 12/12 pass |
| 010A.R independent `/strict` suite (0.8B) | pass, parity verified |
| 010A.R CLI sessions (SmolLM2 failure path, 0.8B, 27B) | 3/3 exit 0 |

## 3. Findings

### F1 — Engine information surface is inconsistent and partly unsafe after a failed in-process replacement (most significant)

After a model is loaded and a **replacement** fails during initialization
(e.g. `fb-load` with an out-of-range `max-seq`), the engine is correctly
unloaded (`fb-loaded?`=0, `brain-open?`=0) and a subsequent `fb-load` recovers
fully — but the 010A information words do not describe that state:

| Word | Value after a failed replacement | Correct? |
|---|---|---|
| `fb-loaded?` | 0 | yes |
| `brain-open?` | 0 | yes |
| `fb-support-class` | 0 | yes |
| `fb-model-bytes` | 0 | yes |
| `fb-model-params` | 0 | yes |
| `fb-model-config$` | `smollm2-135m` | **no — stale** |
| `fb-model-architecture$` | `llama` | **no — stale** |
| `fb-model-name$` | previous model name | **no — stale** |
| `fb-model-quant$` | previous tensor histogram | **no — stale** |
| `fb-model-limitations$` | previous limitations (155 chars) | **no — stale** |
| `fb-support-class$` | **process aborts: "Invalid memory address"** | **no — unsafe** |

Root cause is pre-existing, not introduced by 010A: both failure paths in
`(fb-open)` (`forthbrain.fs:319-325`) use `brain-close nip throw`, but
`brain-close` has stack effect `( -- )`. `nip` therefore underflows the data
stack and `throw` re-throws a garbage code instead of the original diagnostic.
Empirically the *same* failure yields `-2081` through `fb-load` and `-2082`
through `fb-open`, confirming the original exception code is lost. The line was
introduced in `b50f1b1` (009I.3). `fb-close` clears only `ml-class-v` and
`ml-bytes-v`, which is why the identity strings survive.

Impact and reach:

- The **user-facing CLI is not affected**: `/info` and `cli-model-info` guard on
  `fb-loaded?`, and a CLI session that loads SmolLM2, then fails a replacement
  on a degenerate file, then runs `/info`, `/strict`, `/ops`, `/workers`,
  `/portable`, `/native` exits 0 with correct output (verified).
- A **future API server is affected**: it would return stale model identity for
  a model that is no longer loaded, and would abort the process if it called
  `fb-support-class$` while mapping a load error.
- **Not covered by any durable 010A test**: `run-recovery` in
  `tests/model-load-010a.fs` exercises a failed load only with *nothing*
  loaded, which does not enter the `fb-loaded? if fb-close then` branch.

Required correction: make `fb-close` (and the failed-load path) clear the whole
`ml-*` information state, and replace `brain-close nip throw` with
`brain-close throw` so the original diagnostic survives. Add a durable test for
the failed-*replacement* window.

### F2 — `fb-load-check` does not validate tensor requirements for two of three supported configurations

A GGUF carrying the exact validated SmolLM2-135M metadata and **zero tensors**
passes `fb-load-check` (verified: `preflight=ACCEPTED_ZERO_TENSOR_FILE`, and 60
consecutive accepted inspections) and then fails during the swap with the
low-level message `brain: metadata index out of range`. The same probe through
the CLI produces `load failed: brain: metadata index out of range`.

- The 27B profile is protected: `q35m-target-27b-profile?` checks tensor shapes,
  byte sizes and the tensor-name prefix count, so a degenerate 27B file is
  refused at pre-flight.
- SmolLM2 (`smollm2-arch-config-id`) and Qwen3.5-0.8B
  (`qwen35-arch-supported?`) validate **metadata dimensions only**.

Consequences: `fb-load-check` cannot be used as a complete "would this load?"
admission gate for SmolLM2 or the 0.8B, and the resulting failure diagnostic is
an engine message rather than a model-loading diagnostic. Loading still fails
closed and leaves a clean unloaded state, so this is a contract/diagnostic
defect rather than a loading or resource defect.

Required correction: either extend the two configuration probes with tensor
requirements, or document `fb-load-check` explicitly as a metadata-level
pre-flight for those two configurations.

### F3 — Archived 27B working-set figure is mislabeled

`supported-model-matrix.md` reports the 27B working set as
`165,324,032 B (cap 2048)`. Measured on this host:

| Capacity | `fb-model-bytes` |
|---|---|
| 64 | 165,324,032 |
| 2048 (the documented default) | **425,410,560** |

The archived value corresponds to capacity 64 (the capacity used by the
archive's own 27B script), not 2048. The SmolLM2 (188,802,084 B) and 0.8B
(70,582,272 B) figures are correct at capacity 2048. The 27B row should be
corrected or the capacity stated.

### F4 — `/ops` cannot verify the pooled `/strict N` selection

`execution-configuration.md` states that verification is by `/ops` ("the live
bindings, e.g. `op-matvec-bf16 -> r002-bf16-f2-pw-ldnp`"). That holds for the
single-worker form. For `/strict N` with N > 1, both the strict and the
incumbent pool publish the same contract token names, so `arch-ops-summary`
prints `f16=pool-gemv-f16 bf16=pool-gemv-bf16` in **both** cases. Only the live
pool kernel xts differ (`r002-f16-f2-pw-ldnp` vs
`gemv-f16-f32-forth-fused2`), which `/ops` does not show. The selection is
correct; the documented verification method is incomplete for the pooled form.

### F5 — Stale "experimental" label on the graduated 27B

After `/load` of the graduated Qwen3.8-27B the CLI still prints:

```text
experimental: Qwen3.8-27B active; use /thinking off and small /max-tokens for faster turns.
```

The model is `class=supported config=qwen35-27b` in the same output. The notice
should be reworded or removed now that the 27B is graduated.

### F6 — The durable 27B suite prints its batch evidence after the decode continuation

`tests/qwen27b-load-010a.fs` prints `eff=` / `fb=` *after* `7 fb-continue`, so
the transcript shows `eff=0 fb=zero-new-tokens` (the continuation's state). The
in-script assertions (`fb-last-effective-batch 1 >`,
`ARCH-BATCH-FB-NONE`) do hold and are evaluated immediately after the prefill,
so the property is enforced — but the archived transcript does not show the
prefill's effective batch. The 0.8B suite prints its batch evidence immediately
after the prefill and is not affected.

### F7 — `evidence-manifest.txt` includes itself

`experiments/010a-unified-model-loading/evidence-manifest.txt` lists its own
SHA-256, so `shasum -c` can never verify clean. All 22 other entries verify
(`OK`); the single permanent mismatch is the self-entry. Removing the
self-entry (or excluding it from verification) would make the manifest
self-consistent.

### F8 — Duplicated dead code in `tools/bench-pids.py::record_child`

`record_child` installs its SIGINT/SIGTERM/SIGHUP handlers twice; the second
block is unreachable because `_installed` is already true. Harmless, but it
should be removed.

### F9 — Documented 27B decode rate is conservative

The 010A report and matrix state "native decode about 1 token/s on the tested
M3 Max". Measured on this host at 10 workers / batch 8: prefill 0.87 tok/s
(13 prompt tokens in 15.02 s) and **decode 2.60 tok/s**. The guidance is
conservative rather than wrong, and "keep workloads bounded" remains sound.

### F10 — `/load` runs the pre-flight twice

`cli-load-with` calls `fb-load-check` explicitly and then `fb-load` runs it
again, so each `/load` performs two full scratch GGUF metadata parses of the
candidate file. Functionally harmless (the second pass short-circuits the
package re-include); a minor efficiency and clarity issue.

## 4. Deliverables

- `model-loading-verification.md` — §1 unified loading, per-claim evidence
- `production-path-validation.json` — §2 real-model results, machine-readable
- `engine-interface-assessment.md` — §4 engine words, per-capability assessment
- `integration-readiness.md` — §4/§10 readiness, missing interfaces, scope
- `process-lifecycle-review.md` — §5 bench-pids review
- `step2-errata-closure.md` — §6 N-1/P-1/D-1/D-2/D-3 closure
- `repository-integrity-review.md` — §7 incident verification and residuals
- `verified-quick-start.md` — §9 copy-pasteable, independently verified sequences
- `archive-integrity.json` — historical archive preservation record

## 5. Duration, workspace and completion

Active review time: approximately 45 minutes of wall-clock work including model
runs (the 27B sessions dominate). Temporary artifacts live under
`build/tmp/010ar/` (gitignored): `scripts/` (independent Forth and Python
drivers), `data/` (fixtures, logit captures), `logs/` (raw transcripts),
`pids/` (ownership records). Reproducibility-critical evidence is promoted into
this archive; the remaining temporary artifacts are disposable and were left in
place for inspection (see the completion notes in
`repository-integrity-review.md`).

No assignment-owned benchmark or capture process remains running:
`build/tmp/010ar/pids/` and `build/tmp/010a/pids/` are both empty, and
`ps` shows zero stray `gforth` processes.
