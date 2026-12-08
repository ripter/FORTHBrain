# 010B.2 — Token Accounting Contract

## Distinct Quantities Tracked

For every `POST /v1/chat/completions` request (streaming and non-streaming):

| Quantity | Source | Meaning |
|---|---|---|
| **Logical prompt tokens** (`usage.prompt_tokens`) | `fb-last-prompt-tokens` (`cgen-prompt-len`) | Total serialized + tokenized input prompt token count (`np`). |
| **Newly evaluated prompt tokens** (`x_fb.new_prompt_tokens`) | `fb-last-new-prompt-tokens` (`cgen-new-prompt-tokens`) | `np - reused`; tokens actually prefilled on this request. |
| **Reused prompt tokens** (`usage.prompt_tokens_details.cached_tokens`, `x_fb.reused_tokens`) | `fb-last-reused-tokens` (`cgen-reused-tokens`) | Exact-prefix KV tokens reused from prior valid state (`0` when replayed). |
| **Sampled completion tokens** (`usage.completion_tokens`) | `fb-last-token-count` (`cgen-n-gen`) | Number of tokens sampled by `op-select-token` in `(cgen-decode-loop)`, including EOG or stop-triggering token when sampled. |
| **Committed neural-state tokens** | `fb-context-used` (`arch-context-used`) | Tokens actually written into the engine KV/SSM state. Note: the final non-EOG sampled token remains pending in `cgen-pending-tok` (not yet committed into KV), whereas EOG is never fed back into `arch-step`. Thus after a non-EOG completion from fresh state, `committed = np + max(0, completion_tokens - 1)`. |
| **Visible response text** | `choices[0].message.content` / concatenated `delta.content` | Decoded UTF-8 bytes emitted after `tok-stream-finish` (dropping incomplete trailing UTF-8 prefix) and truncated at `gq-stop-at` when a stop string matches. |

## Boundary Cases Where Sampled Tokens, Committed Tokens, and Visible Text Differ

1. **End-of-generation (`EOG`) token**:
   - Sampled and counted in `completion_tokens` (e.g. `qwen35-0.8b` `"42"` emits tokens `[19, 17, 248046]`, so `completion_tokens = 3`, `total_tokens = 26 + 3 = 29`), renders as empty string (not emitted to visible text), and is not fed into `arch-step`.
2. **Stop-sequence match**:
   - Generation stops at `gq-token-hook` on the token whose emission completed the stop string (`GEN-STOP-USER`). That sampled token is counted in `completion_tokens` (never estimated from character counts), while `gq-emit` / `gq-respond-json` exclude the matched stop string and any trailing bytes at/after `gq-stop-at` from visible content (`finish_reason = "stop"`).
3. **`max_tokens` limit (`GEN-STOP-MAX`)**:
   - All `max_tokens` sampled tokens are counted in `completion_tokens` (`finish_reason = "length"`). If the final token ends mid-codepoint (incomplete UTF-8 prefix), `tok-stream-finish` drops the incomplete trailing prefix from visible text without altering `completion_tokens` or neural token IDs.
4. **Client disconnect cancellation**:
   - `gq-token-hook` stops decode at the next token boundary and `api-chat-impl` calls `fb-invalidate`, marking `arch-cache-valid? = 0` so the partial rollout (`arch-context-used`) is never reused (`replay_reason: "state-invalidated"`, `cached_tokens: 0` on the next request).

## Streaming `usage` Ordering (`stream_options.include_usage`)

When `stream: true` and `stream_options: {"include_usage": true}`:
1. Final `choices[0].finish_reason` chunk (`delta: {}`).
2. Usage chunk (`choices: []`, `usage: {"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": prompt + completion, "prompt_tokens_details": {"cached_tokens": ...}}`).
3. Terminal sentinel `data: [DONE]`.
