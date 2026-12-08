# 010A.2 — Model lifecycle closure verification

**FORTHBrain — The programmable neural computer.**

Targeted, independent closure verification of findings F1–F10 from the 010A.R
model graduation review, and an assessment of whether the corrected engine is
ready to support a minimal standalone OpenAI-compatible inference server. This
is not a comprehensive engine audit.

**No production code was modified.** No model loading was redesigned, no
architecture was added, the one-architecture-package-per-process restriction was
not removed, no HTTP or SSE was implemented, R002.C Step 3 was not begun, no
numerical optimisation was attempted, and no performance benchmark campaign was
run.

## Overall assessment

**A — Model lifecycle findings closed; ready for initial standalone API server
implementation.**

F1 and F2 are independently reproduced as closed, using the previous review's own
reproduction tool plus new independent probes and independently generated
fixtures. F3–F10 are confirmed closed by implementation review, archived
evidence and focused tests. No material model-lifecycle or engine-correctness
defect was found. Every capability in the server's initial scope has an
engine-level entry point; the one interface 010A.R named as most valuable
(a machine-readable load-failure class) remains absent but is not required for
the initial scope — the stable diagnostic-string contract is sufficient, with a
documented coupling caveat.

## 1. Repository state

| Item | Expected | Actual |
|---|---|---|
| Canonical HEAD at start | `62b3fb8cb52033d2baa5b95f7986c01a897d2a12` | `62b3fb8cb52033d2baa5b95f7986c01a897d2a12` |
| Previous independent review commit | `5c4014983649b6ec1cd998db7643fa26a163507c` | ancestor of HEAD (verified) |
| Working tree at start | two untracked recovery drafts only | `tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs` (byte-identical, untracked) |
| R002 research worktree | read-only at `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | unchanged, clean (start and completion) |

**Model eligibility.** Model used: MiniMax-M4 (`minimax/minimax-m4`) via
OpenRouter. Not a Claude or Anthropic model; eligible under `AGENTS.md`. No
delegated subagent and no local model advisor was used, and no model ran
concurrently with timing work (this assignment ran no timing campaign).

## 2. What was verified independently

All checks below were produced by this assignment. Scripts are promoted to
`tools/`; raw transcripts and captures to `evidence/`. Temporary artifacts live
under `build/tmp/010a2/` (gitignored).

### 2.1 F1 — model lifecycle consistency

**Recovered previous reproduction tool.** The 010A.R review's own engine probe
was recovered from `build/tmp/010ar/scripts/indep-a-010ar.fs` and re-run
**unmodified** (`tools/indep-a-010a2.fs`, SHA-256
`a7ec5d30171e087670dcdbc5e33f18b9472d1927a9f1a21f352e3b745dbc80ec`, identical to
the original). The 010A.R run of this probe aborted inside T7; it now completes
with `INDEP_A_010AR_OK` (rc=0).

| 010A.R probe | 010A.R run (pre-correction) | 010A.2 run (corrected) |
|---|---|---|
| T3 zero-tensor pre-flights | `accepted=60  rejected=0` | `accepted=0  rejected=60` |
| T4 pre-flight | `ACCEPTED_ZERO_TENSOR_FILE` | `REJECTED` (tensor-admission diagnostic) |
| T4 load | failed mid-swap with a low-level engine message | `FAILED` at pre-flight; clean unloaded state |
| T7 information surface | **process aborted** at `fb-support-class$` | `class=none bytes=0 config=[] arch=[] name=[] quant=[] params=0 limlen=0`, recovery load succeeds |
| overall | aborted, no sentinel | `INDEP_A_010AR_OK` |

**New independent closure probe** (`tools/f1-closure-010a2.fs`, SmolLM2 process,
public engine words only, `F1_CLOSURE_010A2_OK` rc=0):

| Requirement | Result | Basis |
|---|---|---|
| Loaded-state indicators accurately reflect the current engine state | **verified** | V1: `fb-loaded?` 1, `brain-open?` 1, class 1 / `supported`, config `smollm2-135m`, arch `llama`, non-empty name/quant/limitations, working set 188,802,084 B, dims 30/576/49152, capacity 2048, profile `default`; re-asserted after recovery (V4) and after an ordinary reload (V6) |
| Unloaded model information is consistent and safe to query | **verified** | V0 queries every public information word in a fresh never-loaded process, including the previously aborting `fb-support-class$`; all report the documented unloaded values and none terminates the application |
| Previous model identity is not reported after unloading | **verified** | V2/V3/V5: config, architecture, name, quant histogram and limitations all empty; params 0; bytes 0; class 0 / `none` |
| The original loading diagnostic is preserved | **verified** | `diag1=[cgen: max-seq must be in [1, 4096]]` through `fb-load` and the byte-identical `diag2` through `fb-open` |
| A failed replacement leaves the documented recoverable state | **verified** | V2: `fb-loaded?` 0, `brain-open?` 0, class 0, all `$-words` empty, params 0, bytes 0, context cleared, cache invalid; a subsequent valid load succeeds |
| Subsequent valid loading and generation work | **verified** | V4 reloads and generates; the 196,608-byte logit vector after recovery is **byte-identical** to the pre-failure baseline (`02dcfb903500f74e…` for both) |
| Normal unloading produces the same consistent unloaded information surface | **verified** | V5 serialises the complete 20-field surface after `fb-close` and byte-compares it with the surface captured after the failed replacement — identical |

**Corrected failure-cleanup stack contract (reviewed and confirmed).** Both
failure clauses in `(fb-open)` previously used `brain-close nip throw`;
`brain-close` has stack effect `( -- )`, so `nip` underflowed the data stack and
`throw` re-threw a garbage code. `forthbrain.fs:332-337` now uses the codebase's
own no-locals catch pattern — `>r brain-close r> throw` and
`>r cgen-free brain-close r> throw`. Empirically the original diagnostic now
surfaces unchanged through both paths and the process never aborts. The numeric
codes still differ (`-2081` via `fb-load`, `-2082` via `fb-open`), which is the
documented residual: `error$` is the contract.

**Reported Gforth compiled-string issue (reproduced) and replacement
implementation (verified).** The minimal repro from the 010A.1 report
(`case 1 of s" A" endof s" B" endcase`, selector 0) was reproduced: selector 1
returns the correct string, selector 0 returns a corrupted pair and the process
dies with SIGSEGV (rc=139) after `error: Invalid memory address`. A bounded
mechanism probe established the rule — `endcase` compiles exactly one `drop`, so
a default branch must leave exactly one extra item (the selector); `s" …"` leaves
two, so `endcase` removes the length and the word returns `(selector, address)`,
which for class 0 is `(0, addr)` — the reported "Invalid memory address".
`drop s" …"` underflows; `s" …" rot` and an empty default branch are safe.

The replacement (`fb-support-class$`, `arch-batch-fallback$`,
`cgen-replay-reason$`, `cli-prog-label`, `cli-stop-kind$` rewritten without
`case`) is verified by source diff and by V0/V6 of the independent probe. Every
remaining engine `case` word was audited: all are safe by shape, except two
latent hazard-shape instances (`qchat-reasoning-instructions$`,
`cli-help-group-name`) that are unreachable because every selector value the
callers can produce has a matching `of` branch. **The correction is complete for
every reachable path.** No general Gforth runtime debugging was undertaken.

### 2.2 F2 — structural admission validation

**Independently generated fixtures** (`tools/make_fixtures_010a2.py` — this
assignment's own GGUF v3 writer, which does not import `tests/gguf_synth.py`; the
ggml type table is taken from `src/gguf.fs`). Each fixture is a structurally
complete layout except for one declared perturbation, so every rejection is
attributable to that perturbation alone.

**SmolLM2-135M** (`tools/f2-smollm2-010a2.fs`, `F2_SMOLLM2_010A2_OK`, real
SmolLM2 loaded throughout so every rejection is a rejected *replacement*):

| Class | Fixture | Rejected | Detail line |
|---|---|---|---|
| metadata-only | valid metadata, zero tensors | yes | `required tensor token_embd.weight is missing` |
| missing required tensor | `blk.29.attn_v.weight` removed | yes | `required tensor blk.29.attn_v.weight is missing` |
| incorrect tensor dimension | `blk.17.ffn_gate.weight` (576,1537) | yes | `has second dimension 1537  (expected 1536 )` |
| unsupported required format | `blk.8.attn_output.weight` F32 | yes | `has unsupported format 0` |
| incorrect tensor rank (extra class) | `blk.2.attn_norm.weight` rank 2 | yes | `has rank 2  (expected 1 )` |
| positive control | complete valid layout | **accepted** | — |
| positive control | real SmolLM2 model | **accepted** | — |

**Qwen3.5-0.8B** (`tools/f2-qwen35-010a2.fs`, `F2_QWEN35_010A2_OK`, own process,
real 0.8B loaded: `class=supported config=qwen35-0.8b`, 24/1024/248320):

| Class | Fixture | Rejected | Detail line |
|---|---|---|---|
| metadata-only | valid metadata, zero tensors | yes | `required tensor token_embd.weight is missing` |
| missing required tensor | `blk.22.ssm_out.weight` removed | yes | `required tensor blk.22.ssm_out.weight is missing` |
| incorrect tensor dimension | `blk.7.attn_k.weight` (1024,513) | yes | `has second dimension 513  (expected 512 )` |
| unsupported required format | `blk.11.attn_q.weight` Q4_0 | yes | `has unsupported format 2` |
| positive control | complete valid layout | **accepted** | — |
| positive control | real Qwen3.5-0.8B | **accepted** | — |

**Rejected replacement pre-flight preserves the currently loaded model.** For
both architectures the live GGUF state (`brain-map-addr`, `brain-map-size`,
`brain-fd`, `g-kv-tab`, `g-t-tab`, `g-nkv`, `g-ntensors`, `g-base`, `g-size`) is
bit-identical before and after every rejected and accepted pre-flight, the model
is still loaded, and the config and class are preserved. After all SmolLM2
rejections the 196,608-byte logit vector is **byte-identical** to the
pre-rejection baseline (`02dcfb903500f74e…`). A rejected replacement through
`fb-load` (not only `fb-load-check`) also preserves the loaded model.

**Qwen3.8-27B admission predicate preserved.** `git diff 5c40149..62b3fb8 --
src/qwen35-model.fs` changes only `q35m-ops-info`; `q35m-target-27b-profile?`
(`src/qwen35-model.fs:364-427`) is unchanged, and `architectures/qwen35/arch.fs`
only adds the 0.8B predicate plus the `is arch-tensors-ok` registration.
`qwen35-arch-tensors-ok` returns true when `qwen35-arch-supported?` is false, so
the 27B keeps its existing complete admission through the configuration probe.
Functionally, a file carrying the complete validated 27B profile metadata
(including the 248,320-entry tokenizer arrays) and zero tensors is still refused,
with `no validated configuration for architecture qwen35` and the diagnostic
`model loading: unsupported configuration`.

Scope honoured: five rejection classes per architecture plus positive controls;
no extensive malformed-file campaign and no second comprehensive GGUF parser
audit.

### 2.3 F3–F10 closure

Full per-item basis: `finding-dispositions.md`. Summary:

- **F3** — capacity-specific working-set documentation is correct: `README.md`,
  the engine's 27B limitation string and `execution-diagnostics.md` §2 distinguish
  165,324,032 B at capacity 64 from 425,410,560 B at capacity 2048, and separate
  both from the 31,457,991,680-byte mmap'd weight file. The lengthened limitation
  string is 423 bytes against the 512-byte buffer, so it is not truncated. Not
  re-measured here (no new 27B load was required).
- **F4** — actual pooled kernel diagnostics: `q35m-ops-info` reports
  `pool-q8-kernel`, `pool-f16-kernel`, `pool-bf16-kernel`; the durable test
  `test_pooled_strict_selection_reported_by_ops` passes in this run.
- **F5** — the obsolete experimental 27B notice is removed (`note: Qwen3.8-27B
  active; large model — …`); `test_27b_cli_notice_graduated` passes in this run
  (bounded 27B load at `/context 128`).
- **F6** — prefill-boundary batch evidence: `tests/qwen27b-load-010a.fs` prints
  `eff=` / `fb=` immediately after the prefill and before `7 fb-continue`; the
  archived transcript shows `eff=8 fb=none`. The 27B suite was not rerun here.
- **F7** — verifiable non-self-referencing manifests: the 010A.1 archive manifest
  verifies **9/9 OK**; the documented command for the historical 010a manifest
  (self-entry excluded) verifies **22/22 OK, 0 non-OK**. Historical manifests
  untouched.
- **F8** — duplicated process-tracking code removed: `record_child` has a single
  signal-installation block; `tests/test_bench_pids_010a.py` passes 5/5 in this
  run.
- **F9** — appropriately qualified throughput documentation: the verified range
  (~2.6–3.6 tok/s decode at 10 workers / batch 8 / short prompts on the tested
  M3 Max), prefill reported separately, configuration identified, universal
  claim disclaimed. No new timing campaign.
- **F10** — one admission validation per ordinary CLI loading request:
  `(cli-load-with)` calls `fb-load-check` once and `cli-load` passes
  `['] fb-load-swap`, so the swap half does not re-run the pre-flight. This
  assignment's V1 asserts `fb-load-check-count 1 =` after a `fb-load`.

### 2.4 Numerical and regression evidence

| Claim | Verification |
|---|---|
| Unified vs legacy loading parity | `tests/test_qwen_loading_010a.py::TestQwen08BLoading010A::test_unified_vs_legacy_parity` passes in this run; the archived 27B `27-unified-post.bin` and `27-legacy-post.bin` are byte-identical (same SHA-256 `4b7ab782c2b0decb…`) |
| Recovery generation parity | This assignment's own baseline vs recovered logit captures are byte-identical (`02dcfb903500f74e…`); the 010A.1 archived pair also verifies against its manifest |
| Byte-identical 27B numerical reproduction | The archived captures are unchanged at the starting HEAD (`80a3801a57e9c795…` prefill, `4b7ab782c2b0decb…` post). The 27B suite was **not rerun** here, per scope |
| 318 discovered, executed and passed; 0 failures, 0 errors, 0 skips | **Reviewed, not rerun**, per scope: `experiments/010a1-model-lifecycle-completion/regression-results.json` records discovered/executed/passed 318, failed 0, errored 0, skipped 0, exit 0, with the raw log preserved at `build/tmp/010a1/broad-regression-final.out` |
| Earlier failed run and documented helper-location correction | **Reviewed**: the first discovery (318, 10 failures + 1 error, one root cause) is preserved; the shared admission helper `fb-tensor-req` initially lived in `src/model-load.fs`, which the standalone architecture-package include paths do not load, and was moved to the contract module `src/architectures.fs`. Confirmed by this assignment's diff review, and the helper is present in `src/architectures.fs` |

**Focused independent tests run by this assignment** (the complete broad suite
was not rerun, per scope):

```
python3 -m unittest -v tests.test_model_lifecycle_010a1 tests.test_cli_010a1 \
  tests.test_bench_pids_010a tests.test_model_load_010a \
  tests.test_cli_loading_010a tests.test_qwen_loading_010a.TestQwen08BLoading010A
→ Ran 27 tests in 24.418s — OK (exit 0)
```

Plus this assignment's own probes: F1 closure (`F1_CLOSURE_010A2_OK`), F2
SmolLM2 (`F2_SMOLLM2_010A2_OK`), F2 Qwen3.5-0.8B (`F2_QWEN35_010A2_OK`), and the
recovered 010A.R probe (`INDEP_A_010AR_OK`). No 27B generation workload was run.

### 2.5 API server readiness

Full assessment: `api-server-readiness.md`. Every capability in the initial
scope has an engine-level entry point: `fb-load` for startup; the `fb-model-*`
words plus `arch-catalog-count` / `arch-package-*` for discovery;
`src/chat-session.fs` (`chat-add`, `chat-select-template`, `chat-build`) with
`fb-chat-template` / `fb-tokenize` / `fb-generate-tokens-incremental` for chat
completions; `fb-set-stream` / `fb-set-emit` for streaming; the
`fb-last-*-tokens` words for usage; `fb-set-token-hook` (returning true →
`GEN-STOP-USER`) for cancellation; category-prefixed diagnostics for errors;
engine-rejected reentrancy for sequential handling; and
`fb-generate-tokens-incremental` / `fb-set-state-reuse` for context reuse.

**No concrete missing engine interface is required for this initial scope.** The
one interface 010A.R named as most valuable — a machine-readable load-failure
classification — remains absent; 010A.1 deliberately superseded it with the
diagnostic-string contract. Independent judgement: not a blocker for the initial
server, but it creates a coupling (the server's prefix→status mapping depends on
engine message prefixes) that the API assignment should pin with a regression
test. This is server implementation work, not an engine defect.

## 3. Findings

No material model-lifecycle or engine-correctness defect was found.

Recorded observations (none blocking):

1. **Gforth numeric throw codes are unstable** across repeated caught failures in
   one process (`-2081` / `-2082` for the identical failure; `-2081 … -2086`
   across the F2 rejection classes). Diagnostics are accurate and the process
   never aborts. Documented by 010A.1; `error$` is the contract.
2. **Two latent instances of the `case`-default hazard shape remain**
   (`qchat-reasoning-instructions$`, `cli-help-group-name`), both unreachable by
   construction.
3. **`fb-model-quant$` and `fb-model-limitations$` are bounded buffers** (192 /
   512 bytes) that silently truncate; the lengthened 27B limitation string has
   89 bytes of headroom.
4. **`fb-model-params` is 0 for all three recorded models** (`general.parameter_count`
   absent) and must be read as "unknown".
5. **`fb-model-context` and `fb-context-capacity` differ** (8192 vs 2048 for
   SmolLM2 at max-seq 2048) and must not be conflated.
6. **No machine-readable load-failure class** (see §2.5).
7. **The aggregate SHA-256 recorded in `experiments/010ar-model-graduation-review/archive-integrity.json`
   is not reproducible** from its record: the file count (2061) and total byte
   count (120,641,001) match this assignment's independent computation exactly,
   but the aggregate did not match five common aggregation recipes and the record
   does not document its recipe. Documentation precision only; the per-file
   contents are verified here by this assignment's own documented aggregate. The
   historical 010ar archive was not edited.

## 4. Remaining limitations (unchanged)

- One architecture package per process; cross-package switching requires a
  restart. Replacement within a package works in-process.
- The historical intermittent worker-slice mismatch and the wider-module native
  SIGILL limitation remain documented and unresolved; they were not reopened.
- The kv-cache include-ordering rule keeps the qwen35 admission probe in its own
  process.
- `general.parameter_count` is absent from the recorded models.
- No HTTP/OpenAI endpoints, no automatic tuning, no new kernels, no new
  architectures, no Brainware, no GPU path — unchanged scope.

## 5. Deliverables

- `REPORT.md` — this document
- `finding-dispositions.md` — F1–F10 dispositions with independent basis
- `lifecycle-verification.json` — F1 verification record
- `admission-verification.json` — F2 verification record
- `api-server-readiness.md` — initial-scope capability assessment
- `archive-integrity.json` — archive, worktree and draft preservation record
- `tools/` — reproduction scripts (`f1-closure-010a2.fs`, `f2-smollm2-010a2.fs`,
  `f2-qwen35-010a2.fs`, `indep-a-010a2.fs`, `make_fixtures_010a2.py`,
  `run_010a2.py`, `gforth-case-repro.fs`, `gforth-case-shapes.fs`,
  `archive_integrity_010a2.py`)
- `evidence/` — probe transcripts, the recovered 010A.R probe before/after
  transcripts, the Gforth repro transcripts, the focused durable-test log, four
  logit captures, and a non-self-referencing `sha256.sum` manifest

Fixture binaries (about 2.5 GB) are not archived; `tools/make_fixtures_010a2.py`
reproduces them deterministically.

## 6. Duration, workspace and completion

Active verification time: approximately 40 minutes of wall-clock work, dominated
by the Qwen3.5-0.8B admission probe (four ~1 GB fixtures plus the real model) and
the 27B CLI notice test. Temporary artifacts live under `build/tmp/010a2/`
(gitignored): `scripts/`, `data/` (fixtures, captures), `logs/`, `pids/`,
`scratch/`. Reproducibility-critical evidence is promoted into this archive.

No assignment-owned benchmark or capture process remains running:
`build/tmp/010a2/pids/` and `build/tmp/010a1/pids/` are both empty, and `ps`
shows zero stray `gforth` processes.

The canonical repository was used directly (no new worktree was created for this
verification). The R002 research worktree was read-only and is unchanged.
