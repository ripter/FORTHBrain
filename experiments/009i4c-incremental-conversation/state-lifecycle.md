# State Lifecycle Inspection — Experiment 009I.4C

Baseline HEAD at inspection: `ca0b0d0fbf93b9a06a2ca1e8235fc86be918841a` (`009I.4A: record completed 246/246 broad regression result`).

## 1. Conversation Serialization Interface (`src/chat-session.fs`)

- **Session state:** Model-independent conversation arrays hold up to `CHAT-MAX-TURNS` (`16`) turns of up to `CHAT-TURN-CAP` (`4096`) bytes (`chat-roles`, `chat-lens`, `chat-texts`, `chat-turn-count`) plus up to `CHAT-MAX-SYS-MESSAGES` (`8`) leading system/developer messages (`chat-sys`, `chat-sys-len`, `chat-sys-set`, `chat-sys-msg-a`, `chat-sys-msg-n`, `chat-sys-msg-count`) within `CHAT-SYS-CAP` (`1024`) bytes.
- **Mutations:** `chat-init` resets turns, system messages, and settings and calls the active serializer's `init-xt`; `chat-clear` resets `chat-turn-count` only; `chat-system!` / `chat-system-append` replace or append leading system prompt bytes; `chat-add` appends user (`0`), assistant (`1`), or leading system (`2`) entries; `chat-pop` decrements `chat-turn-count`; `chat-setting!` updates `CHAT-SET-THINKING` (`0`), `CHAT-SET-EFFORT` (`1`), or `CHAT-SET-PRESERVE` (`2`).
- **Serializer selection:** `chat-select-template` hashes exact `tokenizer.chat_template` GGUF bytes via FNV-1a 32-bit and byte-compares against `chat/catalog.txt` template files; `chat-select-id` selects by ID. `chat-build ( dst max -- len )` invokes the selected serializer.

## 2. Chat Template Implementations & Prefix Stability (`chat/`, `src/qwen-chat.fs`)

- **`smollm2` (`chat/smollm2.fs`):** Emits `<|im_start|>system\n...\n<|im_end|>\n` (explicit system prompt or built-in default when turns > 0), each turn `<|im_start|>user|assistant\n<text><|im_end|>\n` verbatim, and trailing `<|im_start|>assistant\n`. Prior turns are byte-stable across turns.
- **`qwen38-27b` (`chat/qwen38-27b.fs` -> `src/qwen-chat.fs`):** Defaults to `thinking=1`, `effort=0 (xhigh)`, `preserve=1`. `qchat-build` emits leading system/reasoning instructions (`qchat-put-str` trims leading/trailing ASCII whitespace), each turn with `<think>\n\n</think>\n\n` preserved on historical assistant turns when `qchat-preserve` is non-zero, and the trailing generation prompt (`<|im_start|>assistant\n<think>\n` when thinking is on; `<|im_start|>assistant\n<think>\n\n</think>\n\n` when thinking is off). With `preserve=1` and `thinking=off`, if assistant replies have no trimmed leading/trailing whitespace and no cross-boundary BPE merge with `<|im_end|>`, Turn `k`'s committed tokens form an exact prefix of Turn `k+1`.
- **`qwen35-0.8b` (`chat/qwen35-0.8b.fs`):** Supports `CHAT-SET-THINKING` only (defaults to `0`, off). Tracks `lastu` (index of last user message). For historical assistant turns (`i <= lastu`, line 54 `i lastu >`), it omits `<think>\n\n</think>\n\n`, whereas Turn `k`'s generation prompt appended `<think>\n\n</think>\n\n`. When Turn `k+1` adds a user message, `lastu` advances and Turn `k`'s assistant prefix diverges by 4 tokens (`<think>\n\n</think>\n\n`). Exact-prefix checking detects this token mismatch and falls back to full replay.

## 3. Tokenization Interface (`src/tokenizer.fs`, `src/tokenizer-qwen35.fs`, `forthbrain.fs`)

- `tok-init` reads `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`, and special IDs directly from the open mmap'd GGUF (`brain-map-addr`, `brain-gen-id`). Pre-tokenization uses `tok-pre-mode` (`0=smollm`, `1=qwen35` via `src/tokenizer-qwen35.fs`).
- `fb-tokenize ( text-a text-u ids max-ids -- n-ids )` calls `true false tok-encode` (parse special tokens = true, add BOS = false).
- `fb-decode ( ids n dst max-len -- n-bytes )` calls `false tok-decode`.
- Streaming UTF-8 emission uses `tok-stream-reset`, `tok-stream-push`, `tok-stream-flush`, and `tok-eog?`.

## 4. Persistent Attention KV State (`src/kv-cache.fs`, `src/qwen35-block.fs`)

- **SmolLM2 (`src/kv-cache.fs`):** Contiguous FP32 buffers `kv-k-base` and `kv-v-base` (`[n_layer, kv_cap, n_head_kv, head_dim]`), `kv-scores`, `kv-hist-ids` (`[kv_cap]` committed token IDs), and single-token hidden buffers `kv-step-a`, `kv-step-b`, `kv-step-norm`. `kv-len` counts committed tokens; `kv-bound-map` and `kv-bound-gen` track Brain identity.
- **Qwen3.5 full-attention (`src/qwen35-block.fs`):** Contiguous FP32 `q35-k-base` and `q35-v-base` across `q35-n-full` full-attention layers, `q35-pos-base` (`[cap]` cells storing integer positions), `q35-kv-len-v`, `q35-bound-map`, `q35-bound-gen`. `q35-write-kv` enforces strictly increasing positions (`pos > prev`).

## 5. Persistent Gated DeltaNet Recurrent State & Causal Convolution History (`src/qwen35-recurrent.fs`)

- **Recurrent state:** `q35r-rec-base` (`[n_linear, n_v, s_k, s_k]` FP32 in transposed layout `M[i][j]=S[j][i]`), updated destructively in-place per token via `op-ssm-delta`.
- **Convolution history:** `q35r-conv-base` (`[n_linear, conv_dim, kernel-1]` FP32, oldest-first rolling window), updated per token via `op-ssm-conv` + copy of `q35r-b-newhist`.
- **Accounting:** `q35r-len`, `q35r-last-pos` (strictly increasing position check), `q35r-bound-map`, `q35r-bound-gen`.

## 6. Whole-Model Qwen3.5 Coordinator (`src/qwen35-model.fs`)

- Owns `q35m-len-v`, `q35m-pos0-v`, `q35m-toks` (`[cap]` committed token IDs), `q35m-x`/`q35m-y` (`[d_model]` FP32 activation buffers; `q35m-hidden` exposes `q35m-x` after final norm), `q35m-bound-map`, `q35m-bound-gen`.
- `q35m-lengths-consistent?` checks `q35m-len-v == q35-kv-len-v == q35r-len` and `q35r-last-pos == q35m-pos0-v + q35m-len-v - 1`.
- `q35m-txn-rollback` restores lengths on failed transactions and calls `q35m-invalidate` (clearing `q35m-valid`, `q35-kv-valid`, `q35r-valid`) while retaining `q35m-toks` for `q35m-rebuild`.

## 7. Generation Lifecycle & Pending-Token Accounting (`src/generate-cached.fs`, `forthbrain.fs`)

- **Current `cgen-from-tokens ( init-ids np maxn -- n-gen )`:** Always calls `arch-reset` (zeroing KV/recurrent/conv state and setting `arch-context-used = 0`), resets `cgen-pending-tok = -1`, runs `arch-prefill` over all `np` tokens (`cgen-logits-buf` receives logits for token `np-1`), and runs `(cgen-decode-loop)` with `have-logits? = true`.
- **Decode loop (`(cgen-decode-loop)`):**
  - Step `i = 0` with `have-lo = true` samples `next-tok` directly from `cgen-logits-buf` without calling `arch-step`.
  - If `next-tok` is EOG (`tok-eog?`), sets `cgen-pending-tok = -1`, `cgen-stop-reason = GEN-STOP-EOG`, and leaves. The EOG token was emitted to `cgen-out-ids` but **not** fed to `arch-step`.
  - Otherwise stores `next-tok` in `cgen-pending-tok` (emitted, **not** yet committed to KV/recurrent state), streams UTF-8, and checks `on-gen-token` (`GEN-STOP-USER` if true).
  - Step `i > 0` (or `i = 0` with `have-lo = false` in `cgen-continue`) feeds `cgen-pending-tok` into `arch-step` (committing it into KV/recurrent state and `arch-context-history`), clears `cgen-pending-tok = -1`, computes new logits, and samples the next token.
- **Invariant exploited by 009I.4C:** At the end of any turn (whether stopped by `GEN-STOP-EOG`, `GEN-STOP-MAX`, or `GEN-STOP-USER`), `arch-context-history[0..L-1]` (`L = arch-context-used`) holds the **exact** sequence of tokens actually processed by the neural engine. Neither `cgen-pending-tok` nor a generated EOG token is in `arch-context-history`. Therefore, when `init-ids[0..L-1] == arch-context-history[0..L-1]`, processing `init-ids[L..np-1]` feeds any pending token, EOG marker, role markers, and new user prompt tokens **exactly once** in the exact order required.
- **CLI interaction (`tools/cli/cli.fs`):** `(cli-generate-turn)` builds `cli-msg` via `chat-build`, tokenizes into `cli-ids` (`cli-np`), currently calls `fb-generate-tokens` (forcing full replay on every turn), and appends the assistant response via `1 cli-asst cli-asst-len @ chat-add`.

## 8. State Reset, Replay, Replacement, and Intervention Mechanisms

- **Reset & replay:** `fb-reset` -> `cgen-reset` -> `arch-reset` (`kv-reset` or `q35m-reset`), zeroing persistent caches and refreshing validity signatures. `fb-rebuild` -> `arch-rebuild` (`kv-rebuild` or `q35m-rebuild`) copies committed history, resets, and replays `arch-prefill`.
- **Operation signatures:**
  - `kv-sig` (`src/kv-cache.fs`, 11 cells): snapshots `matvec-q4-q8`, `op-matvec-q4_1`, `op-quant-q8_0`, `op-quant-q8_1`, `op-rmsnorm`, `op-rope`, `op-silu-mul`, `op-attn-cached`, `op-transformer-block-cached`, `job-kernel-xt @`, `pool-q41-kernel @`.
  - `q35-sig` (`src/qwen35-block.fs`, 10 cells), `q35r-sig` (`src/qwen35-recurrent.fs`, 15 cells), `q35m-sig` (`src/qwen35-model.fs`, 22 cells): snapshot `brain-map-addr @`, `brain-gen-id @`, all Qwen `op-*` `Defer` XTs, and intervention hooks (`q35-attn-gate-hook`, `q35r-conv-hook`, `q35-ffn-act-hook`, `q35m-layer-hook`).
  - **Gap identified in inspection:** `q35m-sig` did not snapshot `pool-q8-kernel @`, `pool-f16-kernel @`, or `pool-bf16-kernel @`, and `cgen` did not track changes to `on-layer-done` or `op-lm-head` across turns (relevant for zero-suffix `L == np` logit reuse). Both are addressed in 009I.4C.
- **Activation interventions:**
  - SmolLM2 (`src/act-probe.fs`): `act-install`, `act-restore`, `act-int-add`, `act-int-set`, `act-int-val!`, `act-int-clear` all call `act-invalidate-cache` -> `kv-invalidate`.
  - Qwen3.5 (`src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, `src/qwen35-model.fs`): `q35-attn-gate-hook`, `q35-ffn-act-hook`, `q35r-conv-hook`, `q35m-layer-hook` are all included in `q35m-sig`.
- **Prior experiment context:**
  - `009G` established `chat-session.fs` and `q35m` hybrid state ownership.
  - `009HR.1` fixed transactional rollback (`q35m-txn-rollback`, `cgen-pending-tok` preservation on `cgen-continue` failure) and subordinate state consistency (`q35m-lengths-consistent?`).
  - `R001` verified per-`Defer`-boundary invalidation (`tests/r001-2-state-validity.fs`).
  - `009I` / `009I.4A` established `27B` execution at `10` workers (`0.8B` at `8` workers), bit-exactness across worker counts, and measured `68.5%` redundant prefill across 5 turns (`81.8%` by Turn 5).
