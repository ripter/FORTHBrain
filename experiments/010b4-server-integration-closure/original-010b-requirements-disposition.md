# Original 010B Requirements — Consolidated Disposition

This document reconciles every original **010B** standalone OpenAI-compatible server requirement across milestones **010B.1** through **010B.4**, plus an additive clarification for **010B.3** numerical-equivalence accounting. Historical archives (`010b`, `010b1`, `010b2`, `010b3`) remain byte-identical.

---

## 1. Consolidated Requirements Matrix

| Original 010B Area | Disposition | Evidence & Notes |
|---|---|---|
| Standalone Forth app over unmodified engine (`server.fs`, `tools/server/`, no CLI subprocess) | **Implemented and verified** | `010B.1` (`server.fs`, `tools/server/{json,httpd,api}.fs`), `010B.4` (`tools/server/run-server.sh`); engine files unmodified vs start. |
| Startup configuration (env vars + CLI `--model`, `--alias`, `--host`, `--port`, `--context`, `--workers`, `--batch`, `--backend`, `--profile`, `--strict`, `--reuse`, sampling, `--thinking`, `--effort`, `--preserve`, `--chat-serializer`) & banner | **Implemented and verified** | Verified across `SmolLM2-135M`, `Qwen3.5-0.8B`, and `Qwen3.8-27B`, including portable, native, and `--strict 8` / `--strict 10`. |
| Clean signal handling & shutdown (`SIGINT`, `SIGTERM`, relative `XDG_CACHE_HOME` `libcc` cache hygiene) | **Implemented and verified** | `010B.2` (`signal.fs`), `010B.3` (`(fb-ensure-abs-libcc-dir)` cold & warm relative cache), `010B.4` (`test_launcher_cold_warm_and_sigint_sigterm_lifecycle`). |
| `GET /health` & `GET /v1/models` (readiness, model metadata vs `allocated_capacity`, `chat_serializer`, OpenAI model list) | **Implemented and verified** | Verified on `smollm2`, `qwen35-0.8b`, and `qwen38-27b`, plus live SillyTavern `v1.19.1` `/status` discovery. |
| `POST /v1/chat/completions` non-streaming (multi-turn `system`/`developer`/`user`/`assistant`, JSON validation) | **Implemented and verified** | `010B.1`–`010B.4` on `smollm2`, `qwen35-0.8b`, `qwen38-27b`, and live SillyTavern `v1.19.1`. |
| `POST /v1/chat/completions` SSE streaming (`text/event-stream`, UTF-8-safe deltas, `[DONE]`, `stream_options.include_usage`, pre-header `400` on overflow, post-header SSE error events) | **Implemented and verified** | `010B.2` (`gq-utf8-floor`, `gq-sse-error`), `010B.3`, `010B.4` (`httpx.stream`, SillyTavern `v1.19.1`, `Qwen3.8-27B` `turn2_stream` / `turn3_stream_recall`). |
| Request-local sampling isolation & strict reproducibility (`temperature`, `top_k`, `top_p`, `seed`) | **Implemented and verified** | `010B.2` + `010B.3` (`sampling-isolation-results.json`), sampling-only `L == np` reuse (`prefill_us=0`), `--strict 8` & `--strict 10`. |
| Stop strings & generation/context limits (`stop`, `max_tokens`, `max_completion_tokens`, clamping, `400 context_length_exceeded`) | **Implemented and verified** | Across-token stop holdback, uncommitted vs committed stop boundaries (`010B.2`, `010B.3` Matrix `I`/`J`, `context-capacity-validation.json`). |
| Stateless request semantics, exact-prefix reuse, conversation isolation, disconnect cancellation & failure recovery | **Implemented and verified** | `010B.3` `12/12` matrix (`A`–`L`), `Qwen3.8-27B` `2.25x` client speedup / `63.4%` prompt reduction (`qwen27b-reuse-performance.json`), SillyTavern cancel/recovery model behavior. |
| Logical token accounting & optional `x_fb` diagnostics (`usage`, `cached_tokens`, `x_fb`) | **Implemented and verified** | Verified non-streaming and streaming `include_usage`; ordinary clients & SillyTavern operate without parsing `x_fb`. |
| Single-flight request handling (`backlog` queuing, loopback default `127.0.0.1:18632`) | **Implemented and verified** | `010B.4` `test_single_flight_queued_second_request` (concurrent arrival -> serial `200`, `200`). |
| Centralized engine-diagnostic -> HTTP status mapping + pinning tests | **Implemented and verified** | `api-map-diag` + `test_diagnostic_prefix_pinning` (`010B.2`, rerun in `010B.4`). |
| Unsupported OpenAI parameters explicitly rejected (`400`, no silent ignoring) | **Implemented and verified** | `tools`, `tool_choice`, `response_format != text`, `logprobs`, `top_logprobs`, `n != 1`, `presence_penalty != 0`, `frequency_penalty != 0`, `min_p != 0`, `repeat_penalty != 1.0`, `repetition_penalty != 1.0` (`010B.4`), `logit_bias`, multimodal content, assistant `reasoning`. |
| Real-model `Qwen3.8-27B` startup, streaming, reuse & complete-logit parity | **Implemented and verified** | `010B.4` (`qwen27b-server-validation.json`, `numerical-equivalence-results.json` `5/5` bit-exact `0.0` diff with `>=2` committed decode steps, `qwen27b-reuse-performance.json`). |
| Client readiness (`curl`, `requests`, `httpx`, SillyTavern `v1.19.1` compatibility) & user docs (`README.md`, `docs/sillytavern.md`) | **Implemented and verified** | Isolated SillyTavern `v1.19.1` tested live against FORTHBrain (`status`, non-streaming, multi-turn SSE, error propagation); `openai` Python SDK was **not** installed locally (`client-compatibility-results.json` notes `"openai_sdk_installed": false` — protocol tested via raw HTTP, `curl`, `requests`, `httpx`, and SillyTavern instead). |
| Focused & full broad regression validation | **Implemented and verified** | Focused: `27/27` (`111.489 s`); Full broad discovery: `345/345` (`1983.174 s`, `0` failures/errors/skips). |
| `POST /v1/completions` (raw text completions) | **Explicitly deferred** | Outside initial 010B server scope (`404 not_found` on `/v1/completions`). |
| Concurrent multi-request / multi-Brain inference, auth/TLS, tool calling, vision, MCP, Brainware, model leases, `luaLLM`/OpenRouter providers, R002.C Step 3 | **Explicitly deferred / Unsupported** | Out of initial 010B scope; returns `400`/`404` as applicable or documented in `remaining-limitations.md`. |

---

## 2. Additive Reconciliation of 010B.3 Numerical-Equivalence Count

In `experiments/010b3-request-state-reuse/REPORT.md`, the numerical-equivalence summary reports **`10/10` cases** (`cont_t2`, `cont_t5`, `edit_hist`, `shortened`, `regen`, `alt_conv`, `stop_single`, `stop_multi`, `post_cancel`, plus `--strict 8` `strict_cont`) achieving `max_abs_diff = 0.0` against fresh direct-engine `fb-generate-tokens`. Meanwhile, the docstring of `test_qwen08b_complete_logit_numerical_equivalence` in `tests/test_server_reuse_010b3.py` (line 1003) says *"across 8 API-driven scenarios"*.

Reconciliation against the actual executed test and preserved artifact [`../010b3-request-state-reuse/numerical-equivalence-results.json`](../010b3-request-state-reuse/numerical-equivalence-results.json):
- The Python `cases` list contains **`9`** ordinary-native keys (`cont_t2`, `cont_t5` covering both Turn 2 and Turn 5 for the 7 matrix categories, `edit_hist`, `shortened`, `regen`, `alt_conv`, `stop_single`, `stop_multi` covering both stop-boundary types, and `post_cancel`).
- Plus **`1`** qualified strict-parity native key (`strict_cont`, `--strict 8`).
- `9 + 1 = 10` total verified complete-logit comparisons actually present in `numerical-equivalence-results.json` (all `10/10` passed with `max_abs_diff = 0.0`), while the docstring text in `test_server_reuse_010b3.py` was left as an early draft number ("8"). The historical `010B.3` archive is preserved unmodified per policy, and this document records the exact `10/10` inventory additively.
