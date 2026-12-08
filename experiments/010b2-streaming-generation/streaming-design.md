# 010B.2 — Streaming Design & Control Architecture

## 1. SSE Protocol & Pipeline (`tools/server/api.fs`, `tools/server/httpd.fs`)

- **Headers (`sse-head`)**: writes `HTTP/1.1 200 OK`, `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `Access-Control-Allow-Origin: *`, `Connection: close\r\n\r\n`, and sets `gq-headers-sent = 1`.
- **Role chunk (`gq-sse-role`)**: emits the initial chunk with `delta: {"role":"assistant"}` and `finish_reason: null`.
- **Incremental content deltas (`gq-emit` → `gq-sse-delta`)**: invoked by `src/tokenizer.fs`'s `tok-stream-push` on each complete UTF-8 codepoint emitted during `fb-generate-tokens-incremental`. Each flushed delta builds a RFC 8259 JSON object (`id`, `object: "chat.completion.chunk"`, `created`, `model`, `choices[0].delta.content`, `finish_reason: null`) and writes `data: <json>\r\n\r\n` immediately to the client socket (`fd-write-all`, unbuffered `write(2)`).
- **Termination (`gq-flush-tail` → `gq-sse-final` → optional `gq-sse-usage-chunk` → `sse-done`)**:
  - `gq-flush-tail` delivers any remaining held-back bytes strictly before `gq-stop-at` (if stopped) or `olen`.
  - `gq-sse-final` emits `delta: {}` and `finish_reason` (`"stop"` on EOG or stop-string match; `"length"` on `GEN-STOP-MAX`).
  - When `stream_options.include_usage` is `true`, `gq-sse-usage-chunk` emits `choices: []` with `usage` strictly before `data: [DONE]\r\n\r\n`.

## 2. UTF-8 & Stop-String Holdback (`gq-utf8-floor`, `gq-scan-stops`, `gq-emit`)

- **UTF-8 decode layer (`src/tokenizer.fs`)**: `tok-stream-feed-byte` buffers partial 1..3-byte UTF-8 prefixes until a complete valid codepoint arrives, replacing invalid byte sequences with U+FFFD and dropping incomplete valid prefixes at generation end via `tok-stream-finish`.
- **Stop-string scanning (`gq-scan-stops`)**: scans `gq-out[gq-flushed .. olen)` for all configured stop strings (`1..8` strings, `1..64` bytes), selecting the earliest start offset (`gq-best-pos`) and longest match on ties, setting `gq-stop-at` and `gq-stop-requested = 1`. Scanning from `gq-flushed @` ensures multi-byte token appends never skip an embedded stop match.
- **Holdback (`gq-emit`)**:
  - When no stop has matched yet, holds back `hold = max(0, gq-max-stop-len - 1)` bytes so no prefix of any stop string can be emitted prematurely.
  - Before flushing `[gq-flushed .. candidate)`, `gq-utf8-floor` clamps `candidate` downward while `(gq-out[candidate] & $c0) == $80` (with guard `candidate >= olen` returning `olen`), ensuring no multibyte UTF-8 sequence is ever split across SSE chunks.
  - Once `gq-stop-requested` is set, subsequent `gq-emit` calls return immediately without appending or emitting post-stop bytes.

## 3. Disconnect Cancellation & Error Handling

- **Pre-generation check (`api-chat-impl`)**: after `sse-head` + `gq-sse-role`, `fd fd-disconnected?` runs before `fb-generate-tokens-incremental`; if disconnected, `ids`/`pbuf` are freed and generation is skipped completely.
- **Per-token cancellation (`gq-token-hook`)**: checks `gq-transport-dead`, `gq-stop-requested`, `fb-term-requested?`, and `gq-fd @ fd-disconnected?` (non-consuming `poll(0)` + `recv(..., MSG_PEEK | MSG_DONTWAIT)`). Returning `true` triggers `GEN-STOP-USER`. Cancelled rollouts call `fb-invalidate`.
- **Granularity**: cancellation takes effect at the next committed token boundary (`on-gen-token`); an active prefill or single decode forward pass completes before the hook runs.
- **Pre- vs post-header errors (`api-chat-guarded`)**:
  - `gq-headers-sent = 0`: normal HTTP JSON error via `api-respond-error` (`400`/`404`/`405`/`413`/`501`/`503`/`500`), pinned by `api-map-diag`.
  - `gq-headers-sent = 1`: calls `fb-invalidate` and emits `gq-sse-error` (`data: {"error":...}` + `data: [DONE]`) without writing a second HTTP status line.

## 4. Signal Handling (`tools/server/signal.fs`, `tools/server/httpd.fs`, `server.fs`)

- `SIGINT` triggers Gforth's `-28` (`User interrupt`).
- `SIGTERM` sets a `volatile sig_atomic_t` flag (`sa_flags = 0`, no `SA_RESTART`) via `c-library fb-server-sig`.
- `fb-accept` polls `listen-fd` in 250ms slices and checks `fb-term-requested?` (and `EINTR`), throwing `-28` so `server-main` executes `api-shutdown` and exits `0`. `gq-token-hook` also checks `fb-term-requested?` so `SIGTERM` during active generation unwinds after the current step. Unrelated exceptions (`-9`, `-4`, etc.) are never suppressed.
