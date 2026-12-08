# 010B.R — Original Requirements Closure

**Assignment:** FORTHBrain 010B.R — Independent standalone server verification
**Reviewer model:** MiniMax-M4 (`minimax/minimax-m4`)

This document independently closes the original 010B standalone-server
requirements and the 010B.R review requirements. It cross-checks
`experiments/010b4-server-integration-closure/original-010b-requirements-disposition.md`
against the shipped tree and against this review's independent reproductions.

**Legend:** ✅ independently verified in this review · 📄 verified by archive
review only (not re-executed here) · ⛔ explicitly deferred (not a defect)

---

## 1. Original 010B requirements (from `HANDOFF.md` §7)

| § | Requirement | Status | Independent evidence |
|---|---|---|---|
| §4 | Standalone app on the engine (no CLI subprocess) | ✅ | `server.fs` → `tools/server/api.fs` → `require ../../forthbrain.fs` + `src/chat-session.fs`. No CLI invocation. See `server-architecture-verification.md` §1. |
| §5 | Startup config (model/host/port/alias/context/workers/batch/backend/strict/profile/sampling) | ✅ | All options implemented in `cfg-arg-name`/`cfg-parse-env`; `--help` and unknown-option diagnostics present. Bad config (`--context 0`) → rc=1 with `server: context capacity must be in [1, 4096]`. |
| §5 | Startup banner + clean failure diagnostics | ✅ | Banner reproduced on 0.8B and 27B; matches the 010B.4 archive banner exactly for 27B. |
| §6 | `GET /health` | ✅ | 3× 200, `status=ok`, `ready=true`, model identity, `allocated_capacity`, `used`, `chat_serializer`, backend/profile/workers/batch. |
| §7 | `GET /v1/models` + model validation | ✅ | 3× 200, OpenAI list shape; wrong model id → 404 `model_not_found`. |
| §8 | `POST /v1/chat/completions` (system/user/assistant, multi-turn, stream + non-stream) | ✅ | Non-streaming and streaming reproduced; `system`, `developer`, `user`, `assistant` roles; multi-turn growing conversation (5 turns). |
| §9 | SSE streaming, UTF-8 deltas, `[DONE]`, flush-while-generating | ✅ | 50 content deltas, `data: [DONE]`, role-first delta, single `finish_reason` chunk; no delta splits a codepoint; first delta 2.73 s before the terminal event. |
| §10 | Sampling mapping, deterministic configs, request-local restore | ✅ | Seeded repeat byte-identical; greedy→sampled→greedy restores exactly; `prompt_tokens` identical across all three. |
| §11 | Stop strings, token limits, context errors | ✅ | Targeted truncation, streaming truncation, multi-stop earliest-match; `max_tokens`/`max_completion_tokens` agreement and conflict; 400 `context_length_exceeded` (non-streaming and streaming). |
| §12 | Stateless API, internal reuse, cancellation invalidation | ✅ | Native-serializer limitation reproduced and matched to documentation; override serializer reuse confirmed (turns 2..5); edited history → `prefix-mismatch`; alternating conversations isolated; cancellation → `state-invalidated`. |
| §13 | Token usage (`prompt_tokens`, cached tokens, total) | ✅ | All present; `total == prompt + completion`; `cached_tokens == x_fb.reused_tokens`. |
| §14 | Error mapping table + regression pin | ✅ | `api-map-diag` is the single coupling point; `test_diagnostic_prefix_pinning` passed in the independent focused run. |
| §15 | One-active-generation, bounded queue, shutdown, SIGINT/SIGTERM | ✅ | Single-flight verified (two concurrent requests, second serialised); SIGINT / idle SIGTERM / mid-generation SIGTERM / cold-cache SIGTERM all rc=0 with `server shutdown complete`. |
| §16 | Loopback default, trust boundary docs | ✅ | Default host `127.0.0.1`, default port `18632`; `remaining-limitations.md` item 7 documents the no-TLS/no-auth trust boundary. |
| §17 | Optional `/v1/completions` | ⛔ | Deferred by design. Independently confirmed: returns **404**, not silently aliased. |
| §18 | Real-model validation (SmolLM2, Qwen3.5-0.8B, Qwen3.8-27B) | ✅ | 0.8B primary review model; 27B independent smoke test 33/33; SmolLM2 exercised by the focused suite (`test_smollm2_smoke_and_parity`, `test_smollm2_streaming_and_sigterm_shutdown`, `test_smollm2_native_template_five_turn_reuse`, `test_portable_backend_startup_and_inference`). |
| §19 | Numerical parity | ✅ | 10/10 (0.8B) and 5/5 (27B) complete-logit comparisons reviewed; arithmetic verified; non-duplication established. Live logit tests re-passed independently. See `numerical-evidence-review.md`. |
| §20 | curl examples + client compatibility | ✅ | Parameter matrix 47/47; protocol smoke 70/70; documented settings verified against implementation; SillyTavern evidence reviewed. See `client-readiness.md`. |
| §21 | README / quick starts | ✅ | `README.md` (38,677 B) and `docs/sillytavern.md` (6,110 B) exist; `verified-quick-start.md` commands verified against implemented options and existing prerequisites. |
| §22 | Durable regression tests + broad suite re-run | ✅ | 27 focused methods re-executed independently: 27/27, exit 0, 124.563 s. Broad regression reviewed (not re-run, per scope): 345 discovered / 345 executed / 345 passed / 0 failed / 0 errored / 0 skipped / exit 0 / 1983.174 s / 62 modules. |
| §24 | Experiment archive + docs | ✅ | All five server archives present; manifests byte-verified. |
| §25 | Workspace/Git discipline | ✅ | R002 worktree unchanged at `0fc0338`, clean; protected drafts byte-identical and untracked; no history rewrite; no push. |

---

## 2. 010B.R review requirements

| # | Review requirement | Status | Where satisfied |
|---|---|---|---|
| 1 | Verify actual repository state | ✅ | `archive-integrity.json` — starting HEAD `107dc4f0…` matched; pre-server `f68af2a2…` confirmed ancestor; R002 at `0fc0338…`, clean |
| 2 | Read server implementation, launcher, durable tests, documentation | ✅ | `server.fs`, `tools/server/{api,httpd,json,signal}.fs`, `tools/server/run-server.sh`, `tests/test_server_*.py`, all five archives |
| 3 | Use the corrected 010B.1 investigation as authoritative | ✅ | `server-architecture-verification.md` §2 — shipped transport uses raw `poll`/`recv`/`accept`, contradicting the handoff's `FILE*` workaround, consistent with the disproof |
| 4 | Verify direct engine use, not CLI or reimplementation | ✅ | `server-architecture-verification.md` §1 |
| 5 | Review stack contracts, ownership, FILE*/fd, exceptions, cleanup, sampler restore, model lifecycle, signals | ✅ | `server-architecture-verification.md` §3 |
| 6 | Prioritize 010B.1–010B.3 mistake classes | ✅ | `server-architecture-verification.md` §4 (12 classes checked) |
| 7 | Confirm engine has no mandatory networking dependencies | ✅ | `server-architecture-verification.md` §5 |
| 8 | Verify engine files unchanged from pre-server baseline | ✅ | `git diff f68af2a2…HEAD -- forthbrain.fs src/` is empty |
| 9 | Do not reopen worker-mismatch / wider-module SIGILL | ✅ | Not reopened; noted as out of scope |
| 10 | Reproduce launcher startup, health/model discovery, non-streaming, SSE, UTF-8, stop, seed, usage, validation errors, subsequent inference, clean shutdown | ✅ | `protocol-validation.json` — 70/70 |
| 11 | Verify streamed content arrives before generation completes | ✅ | 0.6254 s first delta vs 3.3556 s terminal |
| 12 | Confirm standard clients do not require `x_fb` | ✅ | All assertions use standard fields only; SillyTavern archived run got null usage/x_fb |
| 13 | Review supported/unsupported parameter matrix | ✅ | `parameter_matrix.json` — 47/47 |
| 14 | No new client libraries; no owner application modification | ✅ | None installed; no owner app touched |
| 15 | Review archived 12-case matrix and ten logit comparisons | ✅ | `request-state-verification.json`, `numerical-evidence-review.md` §2 |
| 16 | Reproduce representative growing conversation with compatible prefix reuse | ✅ | Native (limitation reproduced) and override (reuse confirmed) |
| 17 | Verify logical prompt usage, reused/new consistency, edited-history replay, isolation, sampling non-leak, cancellation invalidation, recovery matches fresh | ✅ | `request-state-verification.json` — all invariants verified |
| 18 | Review native vs prefix-preserving serializer relationship; do not conflate same-serializer cached/fresh equivalence with cross-serializer equivalence | ✅ | `request-state-verification.json` `serializer_relationship`; `numerical-evidence-review.md` §1 |
| 19 | Confirm documented native-template limitations | ✅ | Independently reproduced on the native serializer |
| 20 | Review near-capacity behaviour; 96/96 exact-capacity case; sampled vs committed; no operation exceeds capacity; overflow diagnostics and recovery | ✅ | `request-state-verification.json` `context_capacity` — 96/96 → 1 sampled token, `context_used = 96` |
| 21 | Review 010B.4 27B evidence: supported loading, execution config, committed decode steps, streaming/non-streaming, incremental reuse, incompatible replay, cancellation recovery, qualified strict-parity selection | ✅ | `lifecycle-verification.json` `qwen38_27b_smoke` (33/33) + archive review |
| 22 | Review all five 27B logit comparisons including execution boundaries and actual decode evidence; confirm not duplicate prefill captures | ✅ | `numerical-evidence-review.md` §3 |
| 23 | Small independent 27B smoke test only; do not repeat the campaign | ✅ | 33 checks, single short session |
| 24 | Review four-turn reuse performance comparison and confirm calculations and stated limitations | ✅ | `numerical-evidence-review.md` §4 — all engine-derived totals exact; one minor presentation discrepancy noted |
| 25 | Reproduce bounded streaming disconnect + subsequent valid request; consistent cleanup; expected closure vs engine exception distinction | ✅ | `lifecycle-verification.json` `bounded_disconnect`, `engine_exception_distinction` |
| 26 | Verify clean SIGINT and SIGTERM shutdown | ✅ | Four scenarios, all rc=0 |
| 27 | Review cold-cache and warm-cache startup | ✅ | cold 6.09 s, warm 0.30 s |
| 28 | Verify single-flight behaviour accurately documented | ✅ | Two concurrent requests, second serialised |
| 29 | Do not interfere with unrelated user processes or an owner-operated server | ✅ | No pre-existing gforth servers; all ports 187xx; only assignment-owned PIDs signalled |
| 30 | Review SillyTavern evidence; confirm the three-way distinction | ✅ | `client-readiness.md` §5 |
| 31 | Verify connection settings and launcher commands against implementation | ✅ | `client-readiness.md` §6 |
| 32 | Confirm supported sampler settings and neutral parameter requirements | ✅ | `parameter_matrix.json` |
| 33 | Do not modify or inspect private SillyTavern profiles/cards/histories | ✅ | Not touched |
| 34 | Review archived broad regression (345/345, 62 modules, 1983.174 s, exit 0) | ✅ | Verified against `broad-regression-results.json`; per-module counts sum to 345 across 62 modules |
| 35 | Review 27 focused test methods and acceptance criteria; run a representative focused suite | ✅ | 27/27 independently re-executed |
| 36 | Do not rerun the entire broad regression | ✅ | Not re-run (no material finding warranted it) |
| 37 | Verify historical archive preservation including all server milestones | ✅ | `archive-integrity.json` |
| 38 | Verify pre-server commit remains an ancestor of HEAD | ✅ | `merge-base --is-ancestor` true |
| 39 | Preserve protected recovery drafts byte-for-byte and untracked | ✅ | SHA-256 matched for both; both untracked |
| 40 | Stage explicit intended files only; inspect staged changes; no blanket staging; no history rewrite | ✅ | See `REPORT.md` §7 |
| 41 | Verify no assignment-owned server or benchmark processes remain | ✅ | `pgrep gforth` empty; all six owned PIDs terminated |
| 42 | No Claude/Anthropic models or subagents | ✅ | Reviewer is MiniMax-M4; no subagents were spawned |

---

## 3. Explicitly deferred features (not defects)

Per scope instruction, these are recorded as deferred, not as findings:

- `POST /v1/completions` (raw text completions) — 404, confirmed.
- Tool calling (`tools`, `tool_choice`) — 400 `feature_not_supported`.
- Vision / multimodal content — 400 `content_type_unsupported`.
- Concurrent inference / multi-Brain / model leases.
- MCP, provider management, Brainware.
- Authentication, TLS, security review.
- Numerical optimization; server redesign.

---

## 4. Additive reconciliation independently confirmed

The 010B.4 disposition document reconciles a stale docstring in
`tests/test_server_reuse_010b3.py` (line 1005) that says *"across 8 API-driven
scenarios"* against the actual **10** complete-logit comparisons.

**Independently confirmed:**
`experiments/010b3-request-state-reuse/numerical-equivalence-results.json`
contains exactly **10** case keys —
`cont_t2`, `cont_t5`, `edit_hist`, `shortened`, `regen`, `alt_conv`,
`stop_single`, `stop_multi`, `post_cancel`, `strict_cont` — all with
`max_abs_diff = 0.0` and `exact_bitwise_identical = true`. `strict_cont` is
present as the qualified strict-parity (`--strict 8`) case. The "8" in the
docstring is an early draft number; the historical 010B.3 archive is preserved
unmodified and the reconciliation is recorded additively, which is the correct
handling under the archive-preservation policy.

This is a **minor documentation observation**, not a material finding: the
preserved artifact is correct, the reconciliation is documented, and the test
itself passes.

---

## 5. Closure verdict

Every original 010B requirement is either independently verified as implemented
or explicitly deferred by design. Every 010B.R review requirement is satisfied.
No requirement is unclosed.

One minor documentation observation (the stale "8 scenarios" docstring, already
reconciled) and one minor cosmetic observation (expected client disconnects
logged under the `[server] request error` prefix) were recorded. Neither is a
correctness defect.
