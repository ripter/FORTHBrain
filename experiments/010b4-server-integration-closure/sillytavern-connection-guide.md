# 010B.4 — SillyTavern Connection Guide & Live Verification Summary

For ordinary user setup instructions, see [`../../docs/sillytavern.md`](../../docs/sillytavern.md).

## 1. Live Isolated SillyTavern `v1.19.1` Smoke Test Evidence

Verified against `/Users/<user>/dev/SillyTavern` (`v1.19.1`) running in an isolated scratch directory (`build/tmp/010b4/st-isolated/data`) with `--configPath`, `--dataRoot`, `--browserLaunchEnabled false`, and `--disableCsrf true` (`sillytavern_repo_unmodified: true`, recorded in [`client-compatibility-results.json`](client-compatibility-results.json)):

1. **Model Discovery (`POST /api/backends/chat-completions/status`):**
   - `chat_completion_source: "custom"`, `custom_url: "http://127.0.0.1:<port>/v1"` -> SillyTavern queried `GET /v1/models` and returned `qwen35-0.8b`.
2. **Non-Streaming Turn 1 (`POST /api/backends/chat-completions/generate`, `stream: false`):**
   - With neutral defaults (`presence_penalty: 0`, `frequency_penalty: 0`, `top_p: 0.95`, `top_k: 40`) -> HTTP `200`, assistant reply `"OK"`.
3. **Multi-Turn Streaming Turn 2 (`POST /api/backends/chat-completions/generate`, `stream: true`):**
   - Full conversation `[system, user1, assistant1, user2]` streamed incrementally through SillyTavern (`6` SSE deltas forming `"COBALT"`, terminated by `data: [DONE]`). Note: SillyTavern's built-in `Custom` payload does not request `stream_options.include_usage` unless added by user YAML, confirming SillyTavern ignores `x_fb` cleanly (`streaming_turn2_usage: null`, `streaming_turn2_x_fb: null`).
4. **Unsupported Non-Neutral Option (`presence_penalty: 0.5`):**
   - FORTHBrain returned `400 feature_not_supported` JSON; SillyTavern surfaced `{"error": {"message": "Bad Request"}, "quota_error": false}` cleanly without crashing either server.

> **Scope note:** Isolated SillyTavern `v1.19.1` exercised SillyTavern's real Node.js backend endpoints against `qwen35-0.8b`; `Qwen3.8-27B` was verified directly over HTTP/SSE (`qwen27b-server-validation.json`, `qwen27b-reuse-performance.json`) rather than keeping SillyTavern attached for long multi-turn 27B runs. Interactive browser UI click-through awaits the owner's own SillyTavern session.

## 2. Exact Owner SillyTavern UI Configuration

- **API:** `Chat Completion`
- **Chat Completion Source:** `Custom (OpenAI-compatible)`
- **Custom Endpoint (Base URL):** `http://127.0.0.1:18632/v1`
- **Custom API Key:** empty or dummy value (e.g. `forthbrain`)
- **Model ID:** `qwen38-27b` (matching server `--alias`)
- **Streaming:** `On`
- **Context (tokens):** `<= 2048` (matching `--context`)
- **Max Response (tokens):** `128`–`512` (recommended `<= 256` on 27B)
- **Temperature:** `>= 0` (e.g., `0.7`) | **Top P:** `(0, 1.0]` (e.g., `0.95`) | **Top K:** `>= 0` (`40`) | **Seed:** integer (`-1` or fixed)
- **Neutral-only (keep at neutral or exclude):** `frequency_penalty = 0`, `presence_penalty = 0`, `min_p = 0`, `repetition_penalty = 1.0`, `repeat_penalty = 1.0`
- **Disabled / omitted:** `logit_bias` (none), `logprobs` (`false`), function/tool calling (`Off`), inline images/vision (`Off`).
