# 010C.1 — Prompt-Processing Observability (`x_fb` & `--log-stats`)

## 1. Review of Existing `x_fb` Diagnostics

Before this change, `tools/server/api.fs` (`gq-put-xfb-obj`, lines 1255–1270) and `gq-put-usage-obj` (lines 1237–1248) already computed and returned all prompt-processing metrics in API responses:
- Logical prompt tokens (`usage.prompt_tokens`)
- Reused prompt tokens (`x_fb.reused_tokens`, `usage.prompt_tokens_details.cached_tokens`)
- Newly evaluated prompt tokens (`x_fb.new_prompt_tokens`)
- Effective batch size (`x_fb.batch_effective`)
- Prefill duration (`x_fb.prefill_us`), TTFT (`x_fb.ttft_us`), decode duration (`x_fb.decode_us`)
- Replay flag & reason (`x_fb.replayed`, `x_fb.replay_reason`)

**Why the owner could not observe them during ordinary SillyTavern use:**
1. In streaming mode (SillyTavern's default), `gq-sse-usage-chunk` is emitted only when the client sends `"stream_options": {"include_usage": true}` (`api.fs:1612-1614`). SillyTavern's `Custom (OpenAI-compatible)` source does **not** set `stream_options.include_usage: true` unless manually added via custom YAML.
2. Even when `x_fb` is emitted in JSON or SSE chunks, SillyTavern ignores custom extension keys and displays nothing about prefill vs. decode or prefix reuse in its UI or Node console.
3. FORTHBrain's server terminal printed nothing per completed request (only startup banner and error lines).

---

## 2. Implemented Server-Side Statistics Option (`--log-stats`)

Added an opt-in, single-line stdout summary in `tools/server/api.fs` (`cfg-log-stats`, `api-print-ms1`, `api-print-rate1`, `api-log-request-stats`):

- **Activation:** Pass `--log-stats` (or `--log-stats on` / `--log-stats 1`) on the command line, or set `FORTHBRAIN_LOG_STATS=1` (or `on`). Default is **off (`0`)**, preserving silent server stdout and existing log expectations.
- **API isolation:** Emits to server `stdout` only; HTTP JSON and SSE response payloads are completely unchanged.
- **Privacy guarantee:** Never logs message text, character-card text, prompt strings, or generated content. Verified in both `tests/test_server_compat_010c1.py` and the isolated SillyTavern / Qwen3.8-27B runs using unique canary strings inside character cards.

### Metric Mapping

| Requested Metric | `--log-stats` Field | Source Engine Word |
|---|---|---|
| Logical prompt tokens | `prompt=<N>` | `fb-last-prompt-tokens` |
| Reused prompt tokens | `reused=<N>` | `fb-last-reused-tokens` |
| Newly evaluated prompt tokens | `new=<N>` | `fb-last-new-prompt-tokens` |
| Effective batch size | `batch=<N>` | `fb-last-effective-batch` |
| Prefill duration | `prefill_ms=<X.X>` | `fb-last-prefill-us` (rounded to 0.1 ms) |
| Prompt processing tok/s | `prompt_tps=<X.X>` | `new_prompt_tokens / prefill_us` (`0.0` when `new=0` or `us=0`) |
| Time to first generated content | `ttft_ms=<X.X>` | `fb-last-ttft-us` (rounded to 0.1 ms) |
| Generation tok/s | `gen_tps=<X.X>` | `fb-last-token-count / fb-last-decode-us` |
| Replay reason | `replay=<reason>` | `fb-last-replay-reason$` (`none`, `empty-state`, `prefix-mismatch`, etc.) |
| Extra operational context | `id=`, `stream=`, `finish=`, `gen=`, `ctx=<used>/<cap>` | `gq-id`, `cp-stream`, `api-finish-reason$` / `cancelled`, `fb-context-used` / `fb-context-capacity` |

---

## 3. Captured Real-World `[stats]` Samples

### Isolated SillyTavern `v1.19.1` (`Qwen3.5-0.8B`, `batch=8`, `workers=8`, `context=1024`)

```text
[stats] id=chatcmpl-764500000000 stream=0 finish=stop prompt=314 reused=0 new=314 batch=8 prefill_ms=2565.6 prompt_tps=122.3 ttft_ms=2567.0 gen=2 gen_tps=87.7 replay=empty-state ctx=315/1024
[stats] id=chatcmpl-0b9600000001 stream=1 finish=length prompt=349 reused=0 new=349 batch=8 prefill_ms=3238.9 prompt_tps=107.7 ttft_ms=3240.2 gen=10 gen_tps=61.8 replay=prefix-mismatch ctx=358/1024
[stats] id=chatcmpl-fa4000000002 stream=1 finish=stop prompt=348 reused=0 new=348 batch=8 prefill_ms=2989.0 prompt_tps=116.4 ttft_ms=2990.6 gen=2 gen_tps=79.4 replay=prefix-mismatch ctx=349/1024
```

### Bounded `Qwen3.8-27B` (`workers=10`, `batch=8`, `context=512`, `thinking=off`, `preserve=on`)

```text
[stats] id=chatcmpl-67ae00000000 stream=0 finish=stop prompt=329 reused=0 new=329 batch=8 prefill_ms=53505.8 prompt_tps=6.1 ttft_ms=53508.0 gen=2 gen_tps=4.7 replay=empty-state ctx=330/512
[stats] id=chatcmpl-487700000001 stream=0 finish=stop prompt=356 reused=330 new=26 batch=8 prefill_ms=4499.9 prompt_tps=5.7 ttft_ms=4502.0 gen=3 gen_tps=3.6 replay=none ctx=358/512
[stats] id=chatcmpl-63f100000002 stream=1 finish=stop prompt=357 reused=0 new=357 batch=8 prefill_ms=70176.4 prompt_tps=5.0 ttft_ms=70179.0 gen=6 gen_tps=2.1 replay=prefix-mismatch ctx=362/512
[stats] id=chatcmpl-b59700000003 stream=0 finish=stop prompt=390 reused=362 new=28 batch=8 prefill_ms=5357.8 prompt_tps=5.2 ttft_ms=5360.3 gen=2 gen_tps=4.6 replay=none ctx=391/512
```

Notice how directly this explains the owner's primary performance observation on `Qwen3.8-27B`:
- When prefix reuse hits (`replay=none`, `reused=330..362`, `new=26..28`), wait-before-first-token (`ttft_ms`) is **~4.5–5.4 s**.
- When full replay occurs (`empty-state` or `prefix-mismatch` on `329..357` tokens at `5.0–6.1 tok/s`), wait-before-first-token jumps to **53.5–70.2 s**.
