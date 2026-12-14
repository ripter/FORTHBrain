# Connecting SillyTavern to FORTHBrain

This guide explains how to connect **SillyTavern** (validated with isolated SillyTavern `v1.19.1` on the tested Apple Silicon macOS host) to the FORTHBrain standalone OpenAI-compatible inference server (`server.fs` / `tools/server/run-server.sh`).

---

## 1. Start the FORTHBrain Server First

From the `FORTHBrain` repository root, start the primary `Qwen3.8-27B` server on the default loopback port (`18632`, chosen to avoid conflicts with `8080` for `llama.cpp`, `5000`/`8081` for `luaLLM`, and `11434` for Ollama):

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --workers 10 \
  --batch 8 \
  --gemm r002 \
  --elem native \
  --context 16384 \
  --thinking off \
  --preserve on \
  --max-tokens 512 \
  --log-stats
```

For lower-memory 8K testing use `--context 8192`. Wait until the banner prints `stop with SIGINT or SIGTERM`. For rapid lightweight testing with `Qwen3.5-0.8B` at 8K or 16K instead, replace `--model qwen38-27b --workers 10` with `--model qwen35-0.8b --workers 8 --chat-serializer qwen38-27b`. Passing `--log-stats` (or setting `FORTHBRAIN_LOG_STATS=1`) is optional and prints one concise summary line per completed request without logging any prompt or message content.

> **Memory & first-turn prefill note:** On `Qwen3.8-27B`, `--context 16384` reserves `2.15 GiB` of engine state (`1.15 GiB` at 8K) lazily alongside the `29.3 GiB` mmap'd GGUF weights. Only `new` (un-cached) tokens are prefilled: Turn 1 on a large character card evaluates the full prompt on CPU (on tested Apple M3 Max at batch 8: opt-in `--gemm r002 --elem native` measured `18.3–20.4 tok/s` on 55–185 token prompts at 10–12 workers; compiled incumbent defaults run ~`13.6–14.0 tok/s`; `0.8B` runs ~`44–45 tok/s`), while subsequent turns with an unchanged prefix reuse cached KV/SSM state (`reused > 0`) and only evaluate the newly appended turn.

---

## 2. SillyTavern Connection Settings

Open SillyTavern's **API Connections** panel (plug icon):

| Field / Option | Exact Value | Notes |
|---|---|---|
| **API** | `Chat Completion` | Use Chat Completions, not Text Completion (`/v1/completions` is deferred). |
| **Chat Completion Source** | `Custom (OpenAI-compatible)` | Sends standard OpenAI Chat Completions JSON to your custom URL. |
| **Custom Endpoint (Base URL)** | `http://127.0.0.1:18632/v1` | SillyTavern appends `/models` and `/chat/completions`. If you passed `--port <N>`, use `<N>`. |
| **Custom API Key** | Leave empty or enter any dummy string (e.g. `forthbrain`) | FORTHBrain is loopback-only (`127.0.0.1`) with no built-in authentication and ignores `Authorization` headers. Do not expose it to untrusted networks. |
| **Enter a Model ID / Available Models** | `qwen38-27b` (or click Refresh / **Connect** to fetch `/v1/models`) | Must match the `--alias` (default matches `--model`, e.g. `qwen38-27b` or `qwen35-0.8b`). |
| **Streaming** | `On` (recommended) | Streams incremental UTF-8 SSE token deltas cleanly. |

Click **Connect** / **Test Message**. `GET /v1/models` should populate the model list and the test prompt should succeed.

---

## 3. Recommended SillyTavern Sampler & Context Settings

FORTHBrain prioritizes numerical honesty: if a client submits a non-neutral value for an unimplemented sampler or capability option, the server returns HTTP `400` (`feature_not_supported`) instead of silently ignoring it.

Configure SillyTavern's **AI Response Configuration** panel as follows:

| Parameter | Status in FORTHBrain | Recommended SillyTavern Setting |
|---|---|---|
| **Context (tokens)** | Allocated at startup via `--context` (`1`–`32768` Qwen3.5 [`16384` tested on 27B; `16384` long-execution + `32768` stretch on 0.8B]; `1`–`4096` SmolLM2; distinct from GGUF `model_metadata` `262144`) | Set SillyTavern `Context Size` slightly below `--context` so your `--max-tokens` reply headroom fits (for `--context 16384` + `--max-tokens 512`, set SillyTavern `Context Size` to `15360`–`15872`; for 8K, `7680`). FORTHBrain never truncates oversized prompts silently: prompts exceeding `allocated_capacity` return `400 context_length_exceeded` and leave prior cached KV/SSM state recoverable. |
| **Max Response (tokens)** | Supported (`max_tokens`, `max_completion_tokens`); clamped to `allocated_capacity - prompt_tokens + 1` | Set to `128`–`512` (on `Qwen3.8-27B`, opt-in `--gemm r002 --elem native` committed decode is ~`4.0 tok/s` and prefill is ~`18.3–20.4 tok/s` at 10–12 workers / batch 8 on Apple M3 Max; compiled incumbent defaults are ~`3.7 tok/s` decode and ~`13.6–14.0 tok/s` prefill, so keep responses and new-card lengths bounded). |
| **Temperature** | Supported (`>= 0`; `0` = greedy) | Any value `>= 0` (e.g., `0.7` creative or `0` deterministic). |
| **Top P** | Supported (`0 < top_p <= 1.0`) | e.g. `0.9`–`0.95` (never `0`). |
| **Top K** | Supported (`>= 0`; `0` disables top-k truncation) | `0`–`40`. |
| **Seed** | Supported (signed 64-bit integer; `-1` uses server RNG/unseeded step unless set) | Any integer (`-1` or fixed seed). |
| **Stop Strings (`stop`)** | Supported (string or up to `8` strings, `1..64` bytes each) | Standard SillyTavern stopping strings work. |
| **Frequency Penalty** | **Neutral only (`0`)** | Keep at **`0`**. Any non-zero value is rejected (`400`). |
| **Presence Penalty** | **Neutral only (`0`)** | Keep at **`0`**. Any non-zero value is rejected (`400`). |
| **Repetition Penalty (`repeat_penalty` / `repetition_penalty`)** | **Neutral only (`1.0`)** | Keep at **`1.0`** (or exclude it). Any value `!= 1.0` is rejected (`400`). |
| **Min P** | **Neutral only (`0`)** | Keep at **`0`**. Any non-zero value is rejected (`400`). |
| **Logit Bias** | **Unsupported** | Leave **Logit Bias** preset empty / disabled so `logit_bias` is omitted. |
| **Request Logprobs** | **Unsupported** | Keep **Request Logprobs** / `logprobs` disabled (`0` / `false`). |
| **Function / Tool Calling & Vision** | **Unsupported** | Disable **Function Calling**, **Send Inline Media/Images**, and JSON-schema `response_format` modes. |
| **Single-flight / Concurrency** | Single active generation | Avoid triggering parallel background requests (e.g., simultaneous summary/translation) during slow 27B turns; queued connections wait serially up to `--backlog` (default `8`). |

> **Tip (`Additional Parameters / Exclude Parameters`):** In SillyTavern's `Custom` source settings, if an extension injects unsupported body keys (for example `logit_bias`, `tools`, or `repetition_penalty`), you can add them under **Excluded Parameters (YAML)** so SillyTavern strips them before posting.

---

## 4. Inspecting API Errors

When FORTHBrain rejects an unsupported request or oversized prompt, it returns a JSON OpenAI error body with HTTP `400` or `404`, for example:

```json
{
  "error": {
    "message": "repetition_penalty is not supported (1.0 only)",
    "type": "invalid_request_error",
    "param": null,
    "code": "feature_not_supported"
  }
}
```

- **In SillyTavern:** Non-streaming errors show in SillyTavern's status toast and SillyTavern's Node terminal prints `Chat completion request error: Bad Request {"error":{"message":...,"code":...}}`.
- **In FORTHBrain's terminal:** Check `[server] request error (...)` or test directly with `curl -i` against `http://127.0.0.1:18632/v1/chat/completions` to see the exact JSON error `code` and `message`.
- **On disconnect/Stop button:** Aborting generation in SillyTavern closes the SSE HTTP stream; FORTHBrain detects the closed socket on the next token, stops decode, invalidates partial neural state (`state-invalidated`), and accepts the next request cleanly.

---

## 5. Conversation Compatibility & Editing Workflows

FORTHBrain supports standard SillyTavern editing, regeneration, continuation, Author's Note, and contextual-injection workflows:

- **Leading system/developer prompts:** Consecutive leading `system` and `developer` messages (such as character-card prompts and world info) are dynamically sized on `qwen38-27b` and `smollm2` with no 1 KiB / 8-message ceiling. (The `qwen35-0.8b` native serializer still enforces the Qwen3.5-0.8B GGUF template's 1-leading-system and >=1-user-message rules; pass `--chat-serializer qwen38-27b` when testing `qwen35-0.8b` with multi-system character cards or greeting-only continuations.)
- **Interspersed `system`/`developer` messages:** Trailing **Continue** nudges (`continue_prefill: false`), **Author's Note** / depth injections, and **Post-History Instructions** are preserved in exact chronological order and emitted as in-place ChatML `<|im_start|>system ... <|im_end|>` blocks rather than being rejected or moved to the top.
- **Prefix reuse vs. replay:** Editing an earlier message or injecting an instruction mid-history changes the tokenized prefix and triggers a full replay (`replay=prefix-mismatch`), preserving exact numerical equivalence with a fresh run. Appending a contextual reminder or continuing from an unchanged prefix reuses the matching KV/SSM prefix (`replay=none`, `reused > 0`).

---

## 6. Prompt-Processing Diagnostics (`--log-stats`)

SillyTavern's built-in `Custom` connection does not send `stream_options.include_usage: true` and ignores FORTHBrain's `x_fb` response extension. When started with `--log-stats` (or `FORTHBRAIN_LOG_STATS=1`), FORTHBrain prints one concise summary line to stdout after each completed or cancelled request:

```text
[stats] id=chatcmpl-... stream=1 finish=stop prompt=5120 reused=5090 new=30 batch=8 prefill_ms=1380.4 prompt_tps=21.7 ttft_ms=1392.1 gen=64 gen_tps=5.2 replay=none ctx=5184/16384
```

- `prompt`, `reused`, `new`: logical prompt tokens, KV/SSM-reused prefix tokens, and newly evaluated prompt tokens.
- `batch`: effective prefill batch size.
- `prefill_ms`, `prompt_tps`, `ttft_ms`, `gen`, `gen_tps`: prefill duration, prompt evaluation rate (`new / prefill_s`), time to first generated token, generated token count, and decode rate.
- `replay`: `none` on incremental reuse, or the replay reason (`empty-state`, `prefix-mismatch`, `state-invalidated`, etc.).
- **Privacy:** Only counts, timings, batch size, and replay metadata are logged—never prompt text, message contents, or character-card text.
