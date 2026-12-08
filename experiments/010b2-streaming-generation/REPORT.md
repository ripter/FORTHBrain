# FORTHBrain 010B.2 — Streaming Inference and Generation Controls

## Summary

Assignment **010B.2** completed and validated real-time Server-Sent Events (SSE) streaming, UTF-8 boundary holdback, stop-sequence matching, request-local generation controls, disconnect cancellation, post-header SSE error handling, clean `SIGTERM` + `SIGINT` shutdown, and complete-logit FP32 numerical equivalence on the standalone FORTHBrain API server.

- **Previous 010B checkpoint**: `6a3602d50201125fb5acf449ed6eb12b140f31e3`
- **010B.2 starting commit (010B.1 HEAD)**: `0a8e229877e23bc4af78a0c01674c8c3e286aa8c`
- **010B.2 code checkpoint commits**: `cf6f825`, `7b27325` (on `main`)
- **Production engine modified**: No (`src/*` and `forthbrain.fs` untouched; 318/318 broad baseline remains valid and unchanged)

## Key Capabilities Implemented & Verified

1. **Incremental SSE streaming (`streaming-design.md`, `streaming-validation.json`)**:
   - `POST /v1/chat/completions` with `"stream": true` returns `HTTP/1.1 200 OK`, `Content-Type: text/event-stream`, consistent `id` / `model` / `created`, assistant role delta, live incremental content deltas while decoding (`88` chunks over `1.5529 s` between first content and `[DONE]` on `qwen35-0.8b`), `finish_reason` chunk, optional `stream_options.include_usage` chunk (`choices: []`) strictly before `data: [DONE]`.
2. **UTF-8 boundary safety (`utf8-validation.json`)**:
   - Engine `tok-stream-push` buffers incomplete 1..3-byte UTF-8 sequences across tokens and drops incomplete trailing sequences on `tok-stream-finish`.
   - Server `gq-utf8-floor` clamps every prospective SSE flush offset downward to a UTF-8 codepoint boundary so stop-string holdback (`hold = max_stop_len - 1`) never splits multibyte UTF-8 characters.
   - Verified on synthetic byte-split ASCII, 2-byte (`café`), 3-byte Chinese (`你好世界`), 4-byte emoji (`🚀😀`), incomplete trailing sequences, JSON escaping, and live `qwen35-0.8b` Chinese output (`大海是连接天地...`).
3. **Stop sequences (`stop-sequence-validation.json`)**:
   - Fixed `gq-scan-stops` to scan from `gq-flushed @` (preventing missed matches on multi-byte token appends) and guarded `gq-emit` against post-stop appends.
   - Verified single/multiple stops, intra-token, cross-token, cross-chunk, overlapping prefixes, partial prefix at normal termination, single-character stops, and live `qwen35-0.8b` `stop: ["Mercury"]` parity (`finish_reason: "stop"`, stop text excluded).
4. **Generation controls & sampling isolation (`sampling-validation.json`)**:
   - Validated `temperature`, `top_p`, `top_k`, `seed`, `max_tokens`, `max_completion_tokens`, `stop`, and `stream_options.include_usage`.
   - Explicitly rejected unsupported `repeat_penalty` (when `!= 1.0`), `logit_bias`, `presence_penalty` (`!= 0`), `frequency_penalty` (`!= 0`), `min_p` (`!= 0`), `n != 1`, `logprobs`, `tools`, `tool_choice`.
   - Verified seeded probabilistic streaming vs non-streaming parity (`"Greetings!"`) and clean default greedy restoration on subsequent requests.
5. **Disconnect cancellation, error handling & clean shutdown (`cancellation-validation.json`)**:
   - Checked `fd-disconnected?` before prefill/decode and on every committed token via `gq-token-hook`; invalidated partial rollout via `fb-invalidate`.
   - Verified pre-generation disconnect, active mid-stream disconnect (`5` chunks read, `0.8899 s`, stopped at slot `23 < 48`), subsequent recovery (`replay_reason: "state-invalidated"`, `cached_tokens: 0`, `"42"`), and post-header SSE error framing (`gq-sse-error` emitting a single HTTP header).
   - Added `tools/server/signal.fs` (`sigaction(SIGTERM)` with `sa_flags = 0`) so both `SIGTERM` and `SIGINT` perform clean Forth shutdown (`rc=0`, `"server shutdown complete"`), verified both idle and after a cancelled stream.
   - Fixed `?dup if` error-path stack leaks in `server.fs` and `tools/server/api.fs` caught by executable `depth`/`fdepth` checks.
6. **Complete-logit numerical equivalence (`numerical-equivalence-results.json`)**:
   - Captured all `248,320` FP32 logits (`993,280` bytes) of `qwen35-0.8b` across: (A) direct engine `fb-generate-tokens`, (B) server streaming hooks, and (C) post-cancellation (`fb-invalidate`) recovery.
   - All three runs produced identical token IDs `[19, 17, 248046]`, identical SHA-256 `6375bf291c7b32bae3005e17f263b7ab3ddd3cd08a97ba2567c33d880fe6a50e`, and `max_abs_diff = 0.0`.

## Exact Reproduction & Quick Start Commands

Start the server from the repository root (note: use an absolute `XDG_CACHE_HOME` on first `libcc` compile of `signal.fs`):

```sh
FORTHBRAIN_LIBDIR=build \
XDG_CACHE_HOME=/Users/<user>/dev/FORTHBrain/build/gforth-cache-010b \
  /Users/<user>/local/gforth-1.0.2/bin/gforth server.fs \
  --model qwen35-0.8b --port 18632 --context 512
```

Copy-ready `curl -N` streaming example:

```sh
curl -sN http://127.0.0.1:18632/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen35-0.8b","messages":[{"role":"user","content":"What is 6 multiplied by 7?"}],"temperature":0,"max_tokens":16,"stream":true,"stream_options":{"include_usage":true}}'
```

Observed representative `curl -sN` SSE transcript (excerpts from live run on `qwen35-0.8b`, `SIGTERM` shutdown `rc=0`):

```text
data: {"id":"chatcmpl-4bc900000000","object":"chat.completion.chunk","created":1796759478,"model":"qwen35-0.8b","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-4bc900000000","object":"chat.completion.chunk","created":1796759478,"model":"qwen35-0.8b","choices":[{"index":0,"delta":{"content":"T"},"finish_reason":null}]}
...
data: {"id":"chatcmpl-4bc900000000","object":"chat.completion.chunk","created":1796759478,"model":"qwen35-0.8b","choices":[{"index":0,"delta":{"content":"e"},"finish_reason":null}]}

data: {"id":"chatcmpl-4bc900000000","object":"chat.completion.chunk","created":1796759478,"model":"qwen35-0.8b","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}

data: {"id":"chatcmpl-4bc900000000","object":"chat.completion.chunk","created":1796759478,"model":"qwen35-0.8b","choices":[],"usage":{"prompt_tokens":21,"completion_tokens":16,"total_tokens":37,"prompt_tokens_details":{"cached_tokens":0}}}

data: [DONE]
```

Run the combined 010B.1 + 010B.2 durable focused regression suite (**16/16 passed in 43.162s**):

```sh
python3 -m unittest \
  tests/test_server_json_010b1.py \
  tests/test_server_http_010b1.py \
  tests/test_server_inference_010b1.py \
  tests/test_server_streaming_fixtures_010b2.py \
  tests/test_server_streaming_010b2.py -v
```

## Actual Tests vs. Implementation Assumptions / Scope Boundaries

- **Directly tested**: SSE framing, live incremental arrival timing, synthetic and real-model UTF-8 splitting, stop-sequence holdback and matching across all boundary cases, sampling parameter isolation and rejections, pre- and post-header errors, all 17 diagnostic prefixes, disconnect cancellation before/during/after content, `SIGTERM` and `SIGINT` clean shutdown, and bitwise FP32 complete-logit parity on `qwen35-0.8b`.
- **Assumptions / boundaries**:
  - Serial single-flight request handling only (no concurrent neural generation).
  - Cancellation granularity is per committed decode step (`gq-token-hook`); an individual forward/prefill step runs to completion before checking `fd-disconnected?` or `fb-term-requested?`.
  - If `server.fs` is launched for the very first time on an uncached relative `XDG_CACHE_HOME`, `signal.fs` falls back gracefully to default OS `SIGTERM` (`rc=143`) rather than failing startup; once compiled into `build/gforth-cache-010b` (or with absolute `XDG_CACHE_HOME`), `SIGTERM` triggers clean Forth shutdown (`rc=0`).
  - Comprehensive incremental KV context-reuse matrix and Qwen3.8-27B server validation remain scoped for `010B.3`.
