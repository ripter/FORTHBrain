# Timing definitions

All engine times are wall-clock microseconds measured with `utime`.

| Field | Definition |
| --- | --- |
| `tokenize` | CLI wall time around the `fb-tokenize` call, including the engine's tokenizer work for the serialized chat prompt. Chat serialization itself is outside this window. |
| `prefill` | `cgen-prefill-us`: time from immediately before `arch-prefill` until it returns. This processes every prompt token, including the final prompt token whose logits predict the first response token. Conversation replay is the prompt prefill; the CLI also prints the number of replayed turns. |
| `ttft` | `cgen-ttft-us`: prefill time plus the first sampling step that selects the first response token. For a continuation, it is the time from the start of the continuation to its first sampled token. |
| `generated` | `fb-last-token-count`: tokens appended by the engine, including a stop/EOG token when one was selected. The CLI does not render the stop token. |
| `decode` | `cgen-decode-us`: time from after prefill through the last decode step, including incremental forwards, sampling and streamed UTF-8 output. |
| `decode_rate` | `max(generated - 1, 0) / decode`. This counts incremental decode forwards after the first token selected at the end of prefill, matching the convention used in the 009I.3 performance report. Short replies are not a sustained-throughput measurement. |
| `engine_total` | `cgen-total-us`: prefill plus decode. It excludes tokenization, chat serialization, terminal rendering and the final statistics print. |
| `prefill_rate` | `prompt_tokens / prefill`. |

Progress ETA uses the elapsed time since the first `0 / total` progress event
and the completed-token rate. It is displayed only after at least two completed
tokens and 200 ms of measurement. It is an estimate, not a benchmark.

Loading progress reports GGUF metadata and tensor-directory records separately.
Those records are parser/validation work, not neural execution. The high-level
`load` line reports four stages: open Brain, select architecture, allocate
generation state, and ready.
