# 010B.R — Independent Standalone Server Verification

**Assignment:** FORTHBrain 010B.R — Independent standalone server verification
**Reviewer model:** MiniMax-M4 (`minimax/minimax-m4`) — no Claude/Anthropic
models or subagents were used
**Target:** Targeted implementation-closure review, not a comprehensive engine
audit or new development
**Starting commit:** `107dc4f04a004895eea495b340d9292dc37548d5`
**Final commit:** `3162206f48ca2069102281f1ebccb71a9497a89a`
(the verification-evidence commit; a small follow-up commit records this
field, so the repository tip is one commit later)
**Active review duration:** ~40 minutes of independent review and reproduction

---

## 1. Overall assessment

# **A — Initial standalone server verified; ready for ordinary local use.**

No material server, lifecycle or numerical correctness defect was found. Every
material claim in the 010B.1–010B.4 archives that this review independently
tested was reproduced. Two **minor** observations were recorded; neither is a
correctness defect, and neither warrants a correction to production code.

---

## 2. Repository state

| Item | Expected | Actual | Verdict |
|---|---|---|---|
| Canonical repo HEAD | `107dc4f04a004895eea495b340d9292dc37548d5` | `107dc4f04a004895eea495b340d9292dc37548d5` | ✅ match |
| Pre-server commit ancestor of HEAD | `f68af2a2cd46d5c3119ce4d0d5b45a7c000746de` | `merge-base --is-ancestor` true | ✅ |
| R002 worktree HEAD | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | ✅ match |
| R002 worktree clean | clean | clean | ✅ |
| Protected drafts byte-identical | `14538532…` / `4f91d6a6…` | both matched | ✅ |
| Protected drafts untracked | untracked | untracked | ✅ |
| Tracked experiment files dirty | none | none | ✅ |
| Engine files vs pre-server baseline | unchanged | `git diff` empty | ✅ |

---

## 3. Findings

### 3.1 Material findings

**None.**

### 3.2 Minor observations

#### OBS-1 — Expected client disconnects share the "request error" log prefix
**Severity: minor (cosmetic log classification)**

A mid-stream client disconnect produces
`[server] request error (-2049 ): Write to broken pipe` — the same prefix used
for genuine request failures. Two occurrences were observed, both corresponding
to client-initiated disconnects.

Investigation performed:
- `-2049` is Gforth's own `broken-pipe-error` constant
  (`share/gforth/1.0.2/errors.fs:137`), i.e. a **Gforth kernel output-path
  error, not an engine diagnostic**.
- libc `write` is a plain `c-function … -- n` returning `-1`
  (`unix/libc.fs:74`), and `errno-throw` yields `-512 - errno` codes
  (EPIPE=32 → `-544`), so `fd-write-all`'s own error handling is not the
  raiser.
- The exact raising word was **not identified** within this review's budget.
  This is recorded as an open diagnostic question, not a defect.

Impact: **none on correctness.** State cleanup is correct and was verified:
the following request reported `replay_reason = state-invalidated` and returned
correct output; the process shut down with `rc = 0`; no engine diagnostic
prefix appeared in any log.

#### OBS-2 — Stale docstring count in a durable test
**Severity: minor (documentation; already reconciled)**

`tests/test_server_reuse_010b3.py` line 1005 says *"across 8 API-driven
scenarios"*, while the preserved artifact contains **10** complete-logit
comparisons. Independently confirmed: 10 case keys, all
`max_abs_diff = 0.0` / `exact_bitwise_identical = true`, including the qualified
strict-parity `strict_cont` case.

This is **already reconciled additively** in
`experiments/010b4-server-integration-closure/original-010b-requirements-disposition.md`
§2, which is the correct handling under the archive-preservation policy (the
historical 010B.3 archive must remain unmodified). The test itself passes.

#### OBS-3 — 27B performance totals vs per-turn sums
**Severity: minor (reporting presentation)**

In `qwen27b-reuse-performance.json`, the reported `client_conversation_ms`
totals differ from the sum of the recorded per-turn `client_request_ms` values
by ~0.28 ms in both runs (fresh 31947.993 vs 31948.274; incremental 14197.420
vs 14197.708). All **engine-derived** totals (`engine_prefill_ms`,
`engine_total_ms`) recompute **exactly** from the microsecond counters. The
offset is consistent with the total being an independently measured wall-clock
span including inter-turn overhead. It does not affect the 2.25× or 2.617×
speedup figures at stated precision.

---

## 4. Independent validation results

### 4.1 Suites executed

| Suite | Result | Evidence |
|---|---|---|
| Protocol smoke (0.8B) | **70 / 70** | `repro/protocol-smoke.json` |
| Parameter matrix (0.8B) | **47 / 47** | `repro/parameter-matrix.json` |
| Serializer override reuse (0.8B) | **20 / 20** | `repro/override-reuse.json` |
| Context capacity (`--context 96`) | **18 / 18** | `repro/capacity.json` |
| Lifecycle / signals / single-flight | **22 / 22** | `repro/lifecycle.json` |
| Qwen3.8-27B smoke | **33 / 33** | `repro/qwen27b-smoke.json` |
| State / stop / lifecycle (0.8B) | 38 / 41 — 3 diagnosed, see §6.5 | `repro/state-lifecycle.json` |
| Request-state reuse, native serializer (0.8B) | 30 / 43 — 13 diagnosed, see §6.1 and §6.5 | `repro/reuse-corrected.json` |
| **Focused regression (27 methods)** | **27 / 27**, exit 0, 124.563 s | `repro/focused-regression.log` |

**294 independent checks were executed.** 278 passed outright. The 16
non-passing checks are **not server defects** and break down as:

- **12** assert multi-turn reuse under the `Qwen3.5-0.8B` **native** serializer.
  That serializer deliberately does not preserve prefixes across a new user
  message, so these checks encode the reviewer's incorrect expectation. The
  documented limitation was confirmed, and the same conversation under the
  documented override passes 20/20. See §6.1–§6.2.
- **4** are reviewer test-construction errors, diagnosed and corrected in
  §6.5. The corrected constructions were re-tested in separate suites
  (`override-reuse.json`, `capacity.json`) and pass.

The two suites containing diagnosed failures (`state-lifecycle.py`,
`reuse_corrected.py`) were **not re-run after diagnosis**; their raw results
are preserved unmodified in `repro/` so the diagnosis is auditable. Every claim
that depended on them was re-established by a correctly-constructed suite.

### 4.2 Protocol surface confirmed

Launcher startup; 3× health; 3× model discovery; non-streaming completion;
actual incremental SSE (first delta **0.6254 s**, terminal **3.3556 s** —
2.73 s gap, so content demonstrably arrives before generation completes);
valid UTF-8 including non-ASCII and no split codepoints in deltas;
stop-sequence truncation (non-streaming and streaming, earliest-of-many);
seeded determinism; usage reporting; 12 validation-error cases;
405/404 routing; malformed-JSON 400; subsequent successful inference
byte-identical to the pre-error result; clean shutdown.

### 4.3 Parameter matrix confirmed

Neutral values accepted **including integer JSON encodings** (`repetition_penalty: 1`,
`min_p: 0`, `top_p: 1`, `temperature: 0`), which matters because clients differ
in whether they emit `1` or `1.0`. All documented non-neutral rejections
returned the documented codes. `/v1/completions` returns **404** (deferred, not
aliased).

### 4.4 Focused regression re-executed

Independently re-ran all 27 focused server test methods: **27 passed, 0 failed,
0 errors, 0 skipped, exit status 0.** This includes two live complete-logit
numerical-equivalence tests and the executable stack-balance test, confirming
the archived logit harness is not stale on the current tree.

The broad regression (345/345, 62 modules, 1983.174 s, exit 0) was **reviewed,
not re-run**, per scope — no material finding warranted a full re-run. Its
recorded `per_module_counts` sum to exactly 345 across 62 modules, consistent
with the headline figures.

---

## 5. Numerical evidence assessment

**Sound, and correctly scoped.** See `numerical-evidence-review.md`.

- **010B.3 (0.8B): 10 comparisons**, all `max_abs_diff = 0.0` and bit-identical.
  7 distinct SHA-256 values; all three shared-hash pairs fully explained by
  identical prompts and identical generated ids.
- **010B.4 (27B): 5 comparisons**, all bit-identical. 3 distinct hashes; both
  shared pairs explained.
- **Not duplicate prefill captures**: in all 15 comparisons the two sides reach
  the same context boundary by *different* execution paths (`none` /
  `prefix-mismatch` / `state-invalidated` / `empty-state` vs `forced`), with
  different reused/new splits.
- **Arithmetic consistent everywhere**:
  `context_used == prompt_tokens + committed_decode_steps`, and the fresh side
  is always a forced full prefill.
- **Scope preserved**: cached-vs-fresh equivalence is claimed and validated only
  under the *same* serializer; native-vs-override is explicitly *not* claimed
  behaviourally identical.
- **27B four-turn performance**: all engine-derived totals recompute exactly;
  63.4% prompt reduction and 2.617× prefill speedup verified; one minor
  presentation discrepancy (OBS-3).

**Honest limitation recorded:** only 4 of 10 (0.8B) and 1 of 5 (27B)
comparisons exercise reuse; the rest validate replay/plumbing. The 27B
reuse-equivalence base is a single bit-exact logit comparison, supplemented by
the four-turn performance run and this review's independent smoke test.

---

## 6. Request state, isolation and context capacity

### 6.1 Native-serializer limitation — reproduced, documented, not a defect

Under `Qwen3.5-0.8B`'s exact native GGUF template, turns 2..5 of a growing
conversation **replay** (`prefix-mismatch`, `cached_tokens = 0`), while an
identical `max_tokens=1` repeat reuses 100% (`new_prompt_tokens = 0`) and an
identical `max_tokens=8` repeat replays with identical text.

This matches `serializer-behavior.md` (row 2) and `remaining-limitations.md`
item 4 **exactly**. The engine does not silently rewrite a model's native chat
template to inflate cache hit rates — a deliberate engineering choice.

### 6.2 Documented override — confirmed working

With `--chat-serializer qwen38-27b --thinking off --preserve on`, turns 2..5 all
reuse: `reused_tokens` equals the previous turn's `context_used`
(20, 48, 77, 103), `replayed = false`, `reused + new == prompt_tokens` on every
turn, and alternating conversations stay isolated (MARBLE-771 vs QUARTZ-449).

### 6.3 Invariants verified

- `reused_tokens + new_prompt_tokens == prompt_tokens` (every turn)
- `usage.prompt_tokens_details.cached_tokens == x_fb.reused_tokens`
- `reused_tokens == previous context_used` (override, turns 2..5)
- Edited history → `prefix-mismatch` replay
- Alternating unrelated conversations isolated, no cross-contamination
- Sampling-only changes do not leak (greedy→sampled→greedy byte-identical)
- Cancellation → `state-invalidated`; recovery matches fresh execution

### 6.4 Exact-capacity case — reproduced

On a `--context 96` server with a 96-token prompt:

| Quantity | Value |
|---|---|
| allocated capacity | 96 |
| prompt tokens | 96 |
| sampled completion tokens | **1** |
| `context_used` | **96** |
| `finish_reason` | `length` |

`prompt + completion = 97 > 96` while `context_used` stays at 96 — this is
precisely the **sampled versus committed** distinction: the single sampled
token is produced from logits at position 96 but is **not committed**, so no
engine operation exceeds allocated capacity. Overflow is a clean 400
`context_length_exceeded` in both non-streaming and streaming (no SSE headers
emitted), and post-overflow recovery inference is correct and deterministic.

### 6.5 Reviewer test-design corrections (recorded for transparency)

Four non-passing checks were traced to **reviewer test construction**, not
server defects:

1. `reuse_turn2_cache_nonzero`, `reuse_turn3_cache_nonzero`
   (`state-lifecycle.json`) — the growing conversation used `max_tokens: 24`,
   which **truncated** completions (`finish_reason = length`). A truncated
   assistant turn is not prefix-compatible with the engine's committed state,
   so replay is correct. (The same conversation under the native serializer
   also replays for the documented reason in §6.1.)
2. `sampling_only_s1_reuses_prompt` (`reuse-corrected.json`) — this asserted
   that an identical repeat with `max_tokens: 24` reuses its prompt. It
   correctly **replays**, per `serializer-behavior.md` §4 item 4 (identical
   repeat of a finished >1-token generation where committed state exceeds
   `np`).
3. `capacity_near_200` (`state-lifecycle.json`) — the 700-word padding
   prompt simply exceeded the 512-token capacity, so the 400 was correct.

Corrected constructions were re-tested: `override-reuse.json` (20/20) and
`capacity.json` (18/18) both pass.

---

## 7. Lifecycle, cancellation and shutdown

- **Cold-cache startup** 6.09 s; **warm-cache** 0.30 s. Relative
  `XDG_CACHE_HOME` normalisation in `signal.fs` works for both.
- **SIGINT**, **idle SIGTERM**, **mid-generation SIGTERM** and **cold-cache
  SIGTERM** all exit `rc = 0` with `server shutdown complete` and no fatal
  error.
- **Single-flight**: two concurrent requests both succeed, the second
  serialised behind the first — consistent with the documented
  single-active-generation model.
- **Bounded disconnect then valid request**: correct cleanup,
  `state-invalidated`, correct subsequent output, server healthy.
- **Expected closure vs engine exception**: no engine diagnostic prefix
  (`model loading:`, `chat:`, `tok:`, `cgen:`, `engine:`, `sampler:`, `brain:`,
  `arch:`, `ml:`) appeared in any server log across all suites. Only the
  Gforth-level `-2049` broken-pipe line (OBS-1) was observed.
- **No assignment-owned processes remain**; no unrelated user process was
  touched (no pre-existing gforth servers; all ports in the 187xx range).

---

## 8. Client readiness

**Ready for ordinary local text-chat use on loopback.** See
`client-readiness.md`.

Standard clients need no `x_fb` extension — all independent assertions use
OpenAI-standard fields only, and the archived SillyTavern streaming run
received `null` usage and `null` x_fb. Documented connection settings and
launcher commands are accurate against the implementation, including the
default `127.0.0.1:18632`, alias-based model validation, and the neutral-only
parameter requirements.

The three-way SillyTavern distinction is confirmed: actual SillyTavern
`v1.19.1` testing used **Qwen3.5-0.8B**; actual **Qwen3.8-27B** testing was over
HTTP/SSE; **combined SillyTavern + 27B** usage awaits the owner's own
experience. No private SillyTavern profile, character card or conversation
history was modified or inspected.

---

## 9. Remaining limitations

From `remaining-limitations.md`, all independently consistent with this review:

1. Single-flight serial execution; `/health` is queued during generation.
2. One model and one context per process; no multi-session caching.
3. 27B is text-trunk only (no MTP block, no vision); ~28 GiB RSS.
4. `Qwen3.5-0.8B` native template gives no multi-turn prefix reuse without the
   documented override.
5. Unsupported OpenAI features are explicitly rejected, not silently ignored.
6. The official `openai` Python SDK is not installed locally (unchanged).
7. No security review, TLS, authentication or hostile-input audit — bind to
   loopback only.
8. Validated on Apple Silicon / Gforth 1.0.2 only.

Additionally, per this review: the 27B reuse-equivalence logit evidence base is
a single bit-exact comparison, and the four-turn performance comparison is one
sequential pair of runs with no variance estimate.

---

## 10. Archive integrity

All verified independently (`archive-integrity.json`):

- `HANDOFF.md` SHA-256 `6464d9b41e927b1233d149ac13c53be54090d28ce3a98f60c5ec698ec6ca46cb`
  — matches the 010B.4 record.
- 010B.1 / 010B.2 / 010B.3 archive manifests: recomputed file counts and byte
  totals match the 010B.4 record **exactly** (10/37,820; 12/30,559; 12/125,807).
- No tracked experiment file is dirty.
- `forthbrain.fs` and `src/` byte-identical to the pre-server baseline.
- Engine has no mandatory networking dependency (`unix/mmap.fs` only).
- Pre-server commit `f68af2a2…` is an ancestor of HEAD.
- R002 worktree unchanged and clean at `0fc0338…`.
- Protected recovery drafts byte-identical and untracked.
- No history rewrite; no push.

---

## 11. Deliverables

```
experiments/010br-server-verification/
├── REPORT.md                          (this document)
├── server-architecture-verification.md
├── protocol-validation.json
├── request-state-verification.json
├── numerical-evidence-review.md
├── lifecycle-verification.json
├── client-readiness.md
├── original-requirements-closure.md
├── archive-integrity.json
└── repro/                             (independent reproduction evidence)
    ├── protocol_smoke.py / protocol-smoke.json
    ├── parameter_matrix.py / parameter-matrix.json
    ├── reuse_corrected.py / reuse-corrected.json
    ├── serializer_capacity.py / override-reuse.json / capacity.json
    ├── state_lifecycle.py / state-lifecycle.json
    ├── lifecycle.py / lifecycle.json
    ├── qwen27b_smoke.py / qwen27b-smoke.json
    ├── archive-integrity-recomputed.json
    ├── probe2049.fs
    └── probe_transport_epipe.fs
```

No production code was modified. No generated binaries, model weights,
credentials, private configuration or private conversations are included.

---

## 12. Model used

**MiniMax-M4** (`minimax/minimax-m4`). No Claude or Anthropic model or subagent
was used for any development, testing, review, documentation or delegation, in
accordance with `AGENTS.md`. Local model advisors were not run concurrently
with any timing measurement.

Review target models: **Qwen3.5-0.8B** (primary) and **Qwen3.8-27B** (small
smoke test), using existing local weights under `~/dev/localGGUF/`.
