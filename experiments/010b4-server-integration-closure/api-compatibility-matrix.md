# 010B.4 — API Compatibility Matrix

## 1. HTTP Endpoints

| Method & Path | Status | Response / Behavior |
|---|---|---|
| `GET /health` | **Supported** | `200 application/json`: `status`, `ready`, `model` (`id`, `config`, `architecture`, `name`, `support_class`, `quant`, `limitations`, `params`, `workers`, `batch_size`, `context.{model_metadata, allocated_capacity, used}`, `backend`, `execution`, `strict`, `chat_serializer`, `engine_bytes`), `server.{uptime_s, address, port}`. |
| `GET /v1/models` | **Supported** | `200 application/json`: OpenAI list (`object: "list"`, `data: [{id, object: "model", created, owned_by: "FORTHBrain", ...}]`). |
| `POST /v1/chat/completions` | **Supported (text-only)** | `200 application/json` (`stream: false`) or `200 text/event-stream` (`stream: true`). Pre-prefill errors return JSON HTTP `400`/`404`/`413`. |
| `POST /v1/completions` | **Deferred** | Returns HTTP `404 not_found`. |
| Other paths / methods | **Rejected** | HTTP `404 not_found` or `405 method_not_allowed`. |
| Malformed JSON / oversized body / chunked transfer | **Rejected** | `400 bad_request` / `413` (`> --body-limit`, default `1048576` B) / `501`. |

## 2. Chat Completion Request Parameters

| Parameter | Disposition | Exact Behavior |
|---|---|---|
| `model` | **Supported (required)** | Must match configured `--alias` (exact string compare); mismatch returns HTTP `404 model_not_found`. |
| `messages` | **Supported (text-only)** | Non-empty array. Roles: `system`, `developer` (leading), `user`, `assistant`. `content` may be string, `[{"type":"text","text":...}]`, null, or omitted. Non-text multimodal parts or assistant `reasoning` return `400`. |
| `stream` | **Supported** | Boolean (`false` default). SSE sends `role: "assistant"` delta, UTF-8 content deltas, `finish_reason`, optional final usage chunk, and `data: [DONE]`. |
| `stream_options.include_usage` | **Supported** | Emits final chunk with `choices: []`, `usage`, and optional `x_fb`. |
| `max_tokens`, `max_completion_tokens` | **Supported** | Non-negative integer; conflicting values if both supplied return `400`. Clamped to `allocated_capacity - prompt_tokens + 1`. |
| `temperature` | **Supported** | Finite `>= 0.0` (`0` = greedy). |
| `top_k` | **Supported** | Non-negative integer (`0` disables top-k cutoff). |
| `top_p` | **Supported** | Finite `(0, 1.0]`. |
| `seed` | **Supported** | Signed 64-bit integer; applies per-request RNG seed when supplied. |
| `stop` | **Supported** | String or array of `1..8` strings (`1..64` bytes each). Tested across multi-byte UTF-8 and across-token boundaries. |
| `presence_penalty` | **Neutral only (`0`)** | Absent or `0` accepted; any `|v| > 1e-9` returns `400 feature_not_supported`. |
| `frequency_penalty` | **Neutral only (`0`)** | Absent or `0` accepted; any `|v| > 1e-9` returns `400 feature_not_supported`. |
| `min_p` | **Neutral only (`0`)** | Absent or `0` accepted; any `|v| > 1e-9` returns `400 feature_not_supported`. |
| `repeat_penalty` | **Neutral only (`1.0`)** | Absent or `1.0` accepted; any `|v - 1.0| > 1e-9` returns `400 feature_not_supported`. |
| `repetition_penalty` | **Neutral only (`1.0`)** | Absent or `1.0` accepted (added in `010B.4` for SillyTavern compatibility); any `|v - 1.0| > 1e-9` returns `400 feature_not_supported`. |
| `response_format` | **Text-only** | Absent or `{"type": "text"}` accepted; `json_object` / `json_schema` / non-object return `400 feature_not_supported`. |
| `n` | **Neutral only (`1`)** | Absent or `1` accepted; `n != 1` returns `400 feature_not_supported`. |
| `logprobs` | **Neutral only (`false`)** | Absent or `false` accepted; `true` returns `400 feature_not_supported`. |
| `top_logprobs`, `logit_bias`, `tools`, `tool_choice` | **Unsupported** | Rejected immediately with `400 feature_not_supported`. |
| `Authorization` header / unknown benign client keys | **Ignored cleanly** | Loopback-only server; clients may send dummy bearer keys without error. |
