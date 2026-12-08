# 010B.R — Client Readiness

**Assignment:** FORTHBrain 010B.R — Independent standalone server verification
**Reviewer model:** MiniMax-M4 (`minimax/minimax-m4`)

Question answered here: *Is the initial standalone server ready for ordinary
local use through SillyTavern and other compatible chat clients?*

---

## 1. Answer

**Yes, for ordinary local text-chat use on loopback**, with the documented
limitations understood. Every protocol surface a standard OpenAI-compatible
client relies on was independently reproduced and behaves correctly. No
material client-compatibility defect was found.

The caveats that matter for a user are not defects; they are documented scope
boundaries (single-flight serial execution, text-only, no tool calling, no
vision, and — for `Qwen3.5-0.8B` specifically — no prefix reuse unless the
documented serializer override is selected).

---

## 2. Independently reproduced protocol surface

Primary review model: `qwen35-0.8b`, server started with
`tools/server/run-server.sh --model qwen35-0.8b --port 18731 --context 512`.

| Requirement | Result | Evidence |
|---|---|---|
| Launcher startup | **pass** — readiness banner with model identity, alias, listen address, backend/profile/workers/batch, context capacity, engine working set | `repro/protocol-smoke.json` |
| Repeated health requests | **pass** — 3× `GET /health`, all 200, `status=ok`, `ready=true` | same |
| Repeated model discovery | **pass** — 3× `GET /v1/models`, all 200, `object=list`, entry has `id`/`object`/`created`/`owned_by` | same |
| Non-streaming chat completion | **pass** — 200, `object=chat.completion`, `chatcmpl-` id, integer `created`, `model`, single choice, `index=0`, `role=assistant`, non-empty content, valid `finish_reason` | same |
| Actual incremental SSE streaming | **pass** — 200 with `text/event-stream`, role-first delta, 50 content deltas, exactly one `finish_reason` chunk, `data: [DONE]` | same |
| Streamed content arrives before generation completes | **pass** — first content delta at 0.6254 s, terminal event at 3.3556 s (2.7302 s gap) | same |
| Valid UTF-8 output | **pass** — non-ASCII produced (`桜`, accented French); no streaming delta splits a codepoint | same |
| Stop-sequence termination | **pass** — targeted truncation (`"alpha beta "` for stop `["gamma"]`), stop string absent from delivered text, `finish_reason=stop`; streaming truncation identical; multi-stop picks earliest match | `repro/state-lifecycle.json` |
| Seeded sampling | **pass** — two identical seeded requests produce byte-identical output; output differs from greedy | `repro/protocol-smoke.json` |
| Token usage reporting | **pass** — `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens` all present; `total == prompt + completion` | same |
| Ordinary request-validation errors | **pass** — 12 validation cases all 4xx with `error.{message,type,param,code}`; 405 on wrong method; 404 on unknown route | same |
| Subsequent successful inference | **pass** — post-error inference returns 200 and matches the pre-error greedy result byte-for-byte | same |
| Clean shutdown | **pass** — SIGINT, idle SIGTERM, mid-generation SIGTERM, cold-cache SIGTERM all `rc=0` with `server shutdown complete` | `repro/lifecycle.json` |

**Totals across the independent suites: 294 checks executed, 278 passed
outright.** All 16 non-passing checks are attributable to the documented
`Qwen3.5-0.8B` native-serializer reuse limitation (12) or to reviewer
test-construction errors that were diagnosed and re-tested correctly (4) — see
`REPORT.md` §4.1 and §6.5. Suites with no diagnosed failures:
70/70 protocol smoke; 47/47 parameter matrix; 20/20 override reuse;
18/18 context capacity; 22/22 lifecycle; 33/33 Qwen3.8-27B smoke;
**27/27 focused regression tests.**

---

## 3. Standard clients do not require `x_fb`

**Confirmed.** The server emits an `x_fb` diagnostics object on non-streaming
responses and on streaming usage chunks. Every assertion in all independent
suites uses **only OpenAI-standard fields** — `id`, `object`, `created`,
`model`, `choices[].index`, `choices[].message.role/content`,
`choices[].delta.role/content`, `choices[].finish_reason`, `usage.*`, and
`usage.prompt_tokens_details.cached_tokens` (which is itself a standard
OpenAI field).

The archived isolated SillyTavern v1.19.1 streaming run recorded
`streaming_turn2_usage: null` and `streaming_turn2_x_fb: null` — SillyTavern's
built-in Custom payload does not request `stream_options.include_usage`, and it
consumed the stream without needing the extension.

---

## 4. Supported / unsupported parameter matrix

Independently verified (`repro/parameter_matrix.json`, 47 checks). Neutral
values are accepted **including integer JSON encodings**, which matters because
clients differ in whether they emit `1` or `1.0`.

### 4.1 Accepted (neutral values)

`presence_penalty` 0 / 0.0 · `frequency_penalty` 0 · `min_p` 0 / 0.0 ·
`repetition_penalty` 1 / 1.0 · `repeat_penalty` 1 / 1.0 · `top_k` (int) ·
`top_p` (0,1] incl. integer `1` · `temperature` ≥ 0 incl. integer `0` ·
`seed` (int, incl. negative) · `n` = 1 · `stream` true/false ·
`max_tokens` / `max_completion_tokens` (equal values accepted) · `stop` string
or array · `stream_options.include_usage` · `response_format` `{"type":"text"}` ·
`logprobs` false or null · content as string, text-only array, null or missing ·
`system` and `developer` roles · unknown extra fields ignored.

### 4.2 Rejected with documented codes

All return HTTP 400 with `code = feature_not_supported` unless noted:

`presence_penalty` ≠ 0 · `frequency_penalty` ≠ 0 · `min_p` ≠ 0 ·
`repetition_penalty` ≠ 1.0 · `repeat_penalty` ≠ 1.0 · `logit_bias` ·
`logprobs: true` · `top_logprobs` · `n` ≠ 1 · `tools` · `tool_choice` ·
`response_format` non-text · multimodal content (`content_type_unsupported`) ·
assistant `reasoning` history · unknown role (`unsupported_role`) ·
unknown model (404 `model_not_found`) · `max_tokens`/`max_completion_tokens`
conflict (`bad_request`) · prompt longer than capacity
(`context_length_exceeded`).

`/v1/completions` returns **404** — deferred, not silently aliased. Confirmed.

**This matches `experiments/010b4-server-integration-closure/api-compatibility-matrix.md`
and `remaining-limitations.md` item 5 exactly.** Explicitly deferred features
are not treated as defects.

---

## 5. SillyTavern: what was actually tested

The required three-way distinction is confirmed by the archived evidence
(`experiments/010b4-server-integration-closure/client-compatibility-results.json`,
`sillytavern-connection-guide.md`):

| Claim | Status | Evidence |
|---|---|---|
| Actual SillyTavern testing using **Qwen3.5-0.8B** | **Done** | Isolated SillyTavern `v1.19.1` at `/Users/<user>/dev/SillyTavern`, isolated data root `build/tmp/010b4/st-isolated/data`, `--configPath`/`--dataRoot`/`--browserLaunchEnabled false`/`--disableCsrf true`. Model discovery returned `qwen35-0.8b`; non-streaming turn 1 → `"OK"`; streaming turn 2 → 6 SSE deltas forming `"COBALT"` with `data: [DONE]`; `presence_penalty: 0.5` surfaced as `{"error":{"message":"Bad Request"},"quota_error":false}` without crashing either server. `sillytavern_repo_unmodified: true`. |
| Actual **Qwen3.8-27B** HTTP server testing | **Done** | `qwen27b-server-validation.json`, `qwen27b-reuse-performance.json`, plus this review's independent smoke test (`repro/qwen27b-smoke.json`, 33/33). |
| Combined **SillyTavern + 27B** usage | **Not done — awaits the owner's own experience** | Explicitly stated in `sillytavern-connection-guide.md` §1 scope note: 27B was verified directly over HTTP/SSE rather than keeping SillyTavern attached for long multi-turn 27B runs; interactive browser UI click-through awaits the owner's own session. |

This review did **not** modify or inspect private SillyTavern profiles,
character cards or conversation histories, and did not modify the owner's
applications.

---

## 6. Documented connection settings vs implementation

Checked against `tools/server/api.fs` and verified live.

| Documented setting | Implementation | Verdict |
|---|---|---|
| Base URL `http://127.0.0.1:18632/v1` | `FB-DEFAULT-PORT = 18632`, default host `127.0.0.1` (`cfg-init`) | matches |
| Model ID must equal server `--alias` | `api-chat-impl` compares the request `model` against `cfg-alias`; mismatch → 404 `model_not_found`. `api-default-alias$` maps `qwen35-27b` → `qwen38-27b` | matches |
| `GET /v1/models` for discovery | `api-models` returns the alias as `data[0].id` | matches (verified: SillyTavern discovered `qwen35-0.8b`) |
| Context ≤ 2048 | default `FB-DEFAULT-CONTEXT = 2048`; capacity enforced with 400 `context_length_exceeded` | matches |
| Temperature ≥ 0, Top P ∈ (0,1], Top K ≥ 0, integer Seed | validated in `api-chat-impl` and `api-verify-config` | matches (verified) |
| Neutral-only: `frequency_penalty`=0, `presence_penalty`=0, `min_p`=0, `repetition_penalty`=1.0, `repeat_penalty`=1.0 | `api-require-unit` (unit) and `fabs > 1e-9` (zero) checks | matches (verified, incl. integer encodings) |
| Disabled: `logit_bias`, `logprobs`, tools, vision | explicit `feature_not_supported` rejections | matches (verified) |
| Custom API key empty or dummy | server never reads an auth header | matches |
| Launcher commands A–D in `verified-quick-start.md` | `--model`, `--port`, `--workers`, `--batch`, `--context`, `--backend`, `--strict`, `--thinking`, `--preserve`, `--chat-serializer`, `--max-tokens` all implemented in `cfg-arg-name`; `tools/server/run-server.sh` resolves Gforth and defaults `FORTHBRAIN_LIBDIR`/`XDG_CACHE_HOME`/`OPENBLAS_NUM_THREADS` | matches |
| Prerequisites | `bench/build-all.sh` exists; `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` exists (91,893,088 B); `build/libforth_*.dylib` present | matches |
| Stop with SIGINT/SIGTERM, rc=0, ≤250 ms accept slice | `fb-accept` polls in 250 ms slices; verified `rc=0` in four scenarios | matches |

**All documented client-facing settings and launcher commands are accurate.**

---

## 7. Practical limitations a user should know

From `remaining-limitations.md`, independently consistent with this review:

1. **Single-flight serial execution.** One active generation at a time; other
   connections wait in the kernel backlog (`--backlog`, default 8). A `/health`
   request during a long generation is queued, not served concurrently.
   Independently verified: two concurrent requests both succeed, with the
   second serialised behind the first.
2. **One model / one context per process.** No multi-session caching or
   concurrent model leases.
3. **27B is text-trunk only.** MTP block and vision tensors are not executed;
   ~28 GiB RSS (mostly mmap) plus context-dependent working set.
4. **`Qwen3.5-0.8B` native template gives no multi-turn prefix reuse.** Turn 2+
   replays. Independently reproduced. The documented override
   `--chat-serializer qwen38-27b --thinking off --preserve on` restores reuse
   and was independently confirmed to work.
5. **Unsupported OpenAI features** are rejected with 400/404, not silently
   reinterpreted.
6. **The official `openai` Python SDK is not installed locally** — unchanged
   from 010B.4. Client verification used `curl`, `requests`, `httpx`
   (sync + streaming), `urllib.request`, and live isolated SillyTavern.
7. **No security review, TLS, authentication or hostile-input audit.** Bind
   strictly to loopback. The server does default to `127.0.0.1`.
8. **Apple Silicon / Gforth 1.0.2 only.**

---

## 8. Client-readiness verdict

The server is ready for ordinary local use by standard OpenAI-compatible chat
clients on loopback. Model discovery, non-streaming and incremental SSE
streaming, UTF-8 safety, stop sequences, seeded sampling, usage reporting,
validation error shape, post-error recovery and clean shutdown all behave
correctly and were independently reproduced. Standard clients need no `x_fb`
extension. Documented connection settings and launcher commands are accurate.

The combined SillyTavern + Qwen3.8-27B experience remains untested by design
and awaits the owner's own use; this is a stated scope boundary, not a defect.
