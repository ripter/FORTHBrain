# Experiment 007B — Uncached Autoregressive Generation Contract (`src/generate.fs`)

## 1. Architecture & Execution Flow

Connects pure-Forth tokenization, Experiment 007A's optimized uncached complete-model forward pass, replaceable token selection, and incremental UTF-8 streaming:
1. Encode prompt text (`tok-encode`) — raw completion (`parse-special=0, add-special=0`) or SmolLM2 chat (`chat-format-smollm2` + `parse-special=1, add-special=0`).
2. For each step `0 .. max-new - 1`:
   - Execute uncached full-sequence `model-forward-last` on `gen-seq-buf[0 .. cur-len - 1]` (every step consumes the actual previously generated FORTHBrain tokens).
   - Select `next-tok` via replaceable `Defer op-select-token`.
   - Append `next-tok` to `gen-seq-buf` and record per-step latency (`gen-step-us`).
   - Stop cleanly on EOG (`tok-eog?`: `0`, `2`, `4`), user hook (`Defer on-gen-token`), or `max-new`.
   - Stream non-EOG tokens incrementally via `tok-stream-push` (flushing trailing incomplete UTF-8 at end-of-generation).

## 2. Explicit Practical Limits (Uncached Full-Sequence Recomputation)

Because Experiment 007B intentionally omits persistent KV caching, each step at sequence length `L` recomputes all `L` tokens (linear in projections, quadratic in portable causal GQA attention). Practical limits are therefore enforced explicitly before allocation/computation:

- **`GEN-DEFAULT-MAX-SEQ = 128`**, **`GEN-HARD-MAX-SEQ = 256`** (`gen-alloc` rejects `max-seq < 2` or `> 256`).
- **Combined sequence bound**: `prompt_len >= 1`, `max_new >= 0`, and `prompt_len + max_new <= gen-max-seq` are validated before running step 0.
- **Memory footprint (`max_seq = 128`)**: `gen-total-scratch-bytes = 9,216,868` B (`8.79 MiB`: `5.88 MiB` model/block scratch + `3.10 MiB` tokenizer index + `215 KiB` logits/seq/fmt buffers); measured Gforth peak RSS `113.8 MB` (including `87.6 MiB` `mmap`'d Brain).

## 3. Public Interface, Ownership & Concurrency Safety

| Word | Stack Effect | Contract |
|---|---|---|
| `gen-alloc` / `gen-free` | `( max-seq -- )` / `( -- )` | Allocates/frees model, tokenizer, sampler, and generation scratch; checks `?brain-open`, `?matvec-quiescent`, `gen-busy = 0`. |
| `gen-from-tokens` | `( init-ids n-prompt max-new -- n-gen )` | Core loop starting from validated token IDs; `init-ids` is read-only; rejects reentrancy (`gen-busy`) with `catch`-safe cleanup. |
| `generate-raw` | `( prompt-a prompt-u max-new -- n-gen )` | Raw text completion (streams decoded UTF-8 if `gen-stream-on` is nonzero). |
| `generate-chat` | `( user-a user-u max-new -- n-gen )` | SmolLM2 chat completion using default system prompt. |
| `generate-chat-sys` | `( sys-a sys-u user-a user-u max-new -- n-gen )` | SmolLM2 chat completion with explicit system prompt. |
| `on-gen-token` | `Defer ( tok-id step -- stop? )` | Optional per-token callback (default `gen-hook-noop`). |
| Timing / status vars | `gen-prompt-len`, `gen-n-gen`, `gen-stop-reason`, `gen-encode-us`, `gen-ttft-us`, `gen-total-us`, `gen-fwd-us`, `gen-sample-us`, `gen-decode-us`, `gen-step-us` | Read-only diagnostics populated per run. |
