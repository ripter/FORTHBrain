# Experiment 007 — Complete Model Interface & Operation Contract

Implemented in `src/model-forward.fs` and `src/quantize.fs` (reusing `src/brain.fs`, `src/transformer-block.fs`, `src/nn-ops.fs`, `src/interactive-gemv.fs`, and `src/parallel-gemv-q4_0-q8_0.fs`).

## 1. Public Complete-Model Interface (`src/model-forward.fs`)

| Word | Stack Effect | Contract & Behavior |
|---|---|---|
| `model-alloc` | `( max-seq -- )` | Requires an open Llama-architecture Brain (`?brain-open`, `?matvec-quiescent`, `m-busy = 0`). Calls `tb-alloc`, verifies `token_embd.weight` (`Q8_0 [576, 49152]`), `output_norm.weight` (`F32 [576]`), detects tied vs separate `output.weight`, binds `brain-map-addr` to detect stale mappings, and allocates reusable model scratch (`m-hidden-a`, `m-hidden-b`, `m-final-norm`, `m-q8-norm`). |
| `model-free` | `( -- )` | Verifies `?matvec-quiescent` and `m-busy = 0`; frees model scratch + calls `tb-free`. |
| `model-forward-last` | `( tok-ids logits-f32 pos0 seq -- )` | **Final-position-only logits.** Executes embedding → 30 blocks → final RMSNorm across all `seq` tokens, then runs `op-lm-head` ONLY for position `seq - 1`. Caller must supply `logits-f32` of at least `model-vocab-size * 4` bytes (`196,608` B). |
| `model-forward-all` | `( tok-ids logits-f32 pos0 seq -- )` | **All-position logits.** Same hidden-state stack, then runs `op-lm-head` for every position `0..seq-1`. Caller must supply `logits-f32` of at least `seq * model-vocab-size * 4` bytes (`[seq, vocab_size]` row-major FP32). |
| `model-lm-head-one` / `op-lm-head` | `( norm-f32 logits-f32 -- )` | Replaceable `Defer` vocabulary projection boundary. Default quantizes `norm-f32` via `op-quant-q8_0` and executes `op-matvec-q8_0` directly on mapped `token_embd.weight` (or `output.weight`). |
| `on-layer-done` | `( hidden-addr seq blk-idx -- )` | Replaceable `Defer` per-layer inspection hook invoked after each block `0..29` (default: `layer-hook-noop`). |
| `model-token-piece` | `( tok-id -- c-addr u )` | Returns a zero-copy `(addr, len)` slice of the raw GGUF `tokenizer.ggml.tokens` string inside the mapped Brain (raw BPE piece, not detokenized UTF-8 text). |
| `logits-argmax` | `( logits-f32 n -- best-idx )` | Simple Forth argmax returning index of maximum FP32 logit. |
| `logits-print-topk` | `( logits-f32 vocab k -- )` | Prints top-`k` (`k <= 16`) ranks, token IDs, FP32 logits, and raw GGUF pieces. |
| Introspection | `model-vocab-size`, `model-d-model`, `model-n-layer`, `model-max-seq`, `model-ctx-len`, `model-tied-output?`, `model-scratch-bytes` | Read-only metadata & memory queries. |

## 2. New Output-Projection Words (`src/quantize.fs`)

- `q8_0-q8_0-block-idot ( w-blk x-blk -- sumi )`: exact unrolled 32-element signed `int8 × int8` block dot product.
- `dot-q8_0-q8_0 ( w x n -- ) ( F: -- result )`: binary64 block-scaled dot product over `n/32` `Q8_0` blocks.
- `gemv-q8_0-q8_0-scalar ( W-q8 x-q8 y-f32 M K -- )`: portable Forth `Q8_0 × Q8_0` GEMV over read-only mapped weights.
- `Defer op-matvec-q8_0`: late-bound boundary (default `' gemv-q8_0-q8_0-scalar`).

## 3. Input Validation, Ownership, Scratch Memory & Concurrency Policy

- **Token IDs (`tok-ids`)**: cell array of `seq` signed integers (`8 B` each on 64-bit ARM64); read-only (immutability verified). Every ID is validated `0 <= id < 49152` before execution.
- **Sequence & Position Bounds**: `1 <= seq <= model-max-seq`, `pos0 >= 0`, `pos0 + seq <= 8192`. Violations throw Forth exceptions cleanly before touching weights or buffers.
- **Scratch Reuse & Footprint** (reused across all 30 blocks via `m-hidden-a`/`m-hidden-b` ping-pong + shared `tb-*` buffers):
  - `max_seq = 1`: `48,424` B (`47.3 KiB`)
  - `max_seq = 8`: `371,012` B (`362.3 KiB`)
  - `max_seq = 32`: `1,477,028` B (`1.41 MiB`)
  - Measured Gforth peak RSS during full benchmarks (including 87.6 MiB `mmap`'d Brain): `107.6 MB` (`107,577,344` B).
- **Lifetime & Stale-Mapping Protection**: `model-alloc` records `brain-map-addr @` in `m-bound-map`. Every model operation and every block iteration checks `?model-ready` (`?brain-open` AND `m-bound-map @ brain-map-addr @ =`), rejecting execution if the Brain was closed or replaced.
- **Single-Controller Concurrency & Reentrancy**:
  - `m-busy` rejects reentrant `model-forward-*` calls (even from inside `on-layer-done` or `op-transformer-block` hooks) and clears cleanly via `catch` on any exception.
  - Parallel `pool-gemv` finishes all workers before returning from each GEMV (`?matvec-quiescent` enforced on `model-alloc`, `model-free`, `brain-close`, and operation replacement).
  - Native symbols are resolved once at `require` time on the main thread before concurrent execution.
