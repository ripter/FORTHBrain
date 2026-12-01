# Experiment 007C — Persistent KV Cache & Incremental Execution Contract (`src/kv-cache.fs`, `src/generate-cached.fs`)

## 1. Cache Lifecycle & Inspection Interface (`src/kv-cache.fs`)

| Word | Stack Effect | Contract & Guarantees |
|---|---|---|
| `kv-alloc` | `( max-seq -- )` | Requires open Brain & `model-alloc`, `?matvec-quiescent`, `kv-busy = 0`. Validates `1 <= max-seq <= min(context_length, 4096)` (checked arithmetic). Allocates contiguous FP32 `K` and `V` arrays, score scratch, token history, and 1-token step buffers; zeros K/V; records `brain-map-addr` and 11-cell neural config signature (`kv-sig`); sets `kv-len = 0, kv-valid = 1`. |
| `kv-free` | `( -- )` | Requires `?matvec-quiescent`, `kv-busy = 0`; frees all cache memory and clears `kv-ready`, `kv-valid`, `kv-len`. |
| `kv-reset` | `( -- )` | Requires `?kv-ready`, `?matvec-quiescent`, `kv-busy = 0`. Zeros all previously populated K/V slots `[0..kv-len-1]` across all 30 layers and token history (preventing stale data leakage), sets `kv-len = 0`, refreshes `kv-sig`, sets `kv-valid = 1`. |
| `kv-invalidate` | `( -- )` | Marks `kv-valid = 0`, rejecting further incremental steps until `kv-reset` or `kv-rebuild`. |
| `kv-rebuild` | `( logits-or-0 -- )` | Saves committed `kv-hist-ids[0..kv-len-1]`, calls `kv-reset` (capturing current neural ops), and replays the exact history via `model-cached-prefill`. |
| `kv-capacity`, `kv-length`, `kv-valid?`, `kv-mem-bytes`, `kv-history`, `kv-info` | `( -- u / flag / addr len )` | Read-only state inspection. |
| `kv-k-ptr`, `kv-v-ptr` | `( layer pos -- addr )` | Bounds-checked pointer to FP32 `K` (post-RoPE) or `V` vector (`[n_head_kv, head_dim]`, `768` B) at `(layer, pos)`. |

## 2. Incremental Model & Cached Generation Interface

| Word | Stack Effect | Contract |
|---|---|---|
| `op-attn-cached` | `Defer ( Q K-layer V-layer out pos nh nkv hd sbuf -- )` | Replaceable single-token causal GQA attention over cached `[0..pos]` (default: `causal-gqa-attn-cached-f32`). Distinct from uncached `op-attn`. |
| `op-transformer-block-cached` | `Defer ( inp out pos blk-idx -- )` | Replaceable single-token cached transformer block (default: `transformer-block-cached`). Reuses `op-rmsnorm`, `op-quant-q8_0/1`, `matvec-q4-q8`, `op-matvec-q4_1`, `op-rope`, `op-silu-mul`, `op-attn-cached`. Distinct from uncached `op-transformer-block`. |
| `model-cached-step` | `( tok-id logits-or-0 -- )` | Validates `?kv-valid`, `kv-busy = 0`, `0 <= tok-id < vocab`, `kv-len < kv-cap`. Processes 1 token at `pos = kv-len`. Skips final RMSNorm & LM head when `logits-or-0 == 0`. Commits `kv-len = pos + 1` ONLY after full completion. On any exception mid-token, rolls back atomically: `kv-len` stays unchanged and uncommitted slot `pos` is zeroed across all 30 layers. |
| `model-cached-prefill` | `( tok-ids n-toks logits-or-0 -- )` | Validates all `n-toks` IDs and `kv-len + n-toks <= kv-cap` upfront; runs `0..n-toks-2` with `logits = 0` and final token with `logits-or-0`. |
| `cgen-alloc` / `cgen-free` / `cgen-reset` | `( max-seq -- )` / `( -- )` | Allocates `1 model-alloc` + `tok-init` + `max-seq kv-alloc` + generation buffers. |
| `cgen-from-tokens` | `( init-ids n-prompt max-new -- n-gen )` | Resets cache, prefills prompt (capturing final-position logits), emits token 0, and incrementally decodes tokens `1..max-new-1`. Tracks last emitted uncommitted token in `cgen-pending-tok`. |
| `cgen-continue` | `( max-new -- n-gen )` | Seamlessly continues generation from `cgen-pending-tok` and the current valid KV cache with zero duplicate or skipped tokens. |
| `generate-raw-cached`, `generate-chat-cached`, `generate-chat-sys-cached` | `( ... max-new -- n-gen )` | Text-in, streaming UTF-8 text-out cached autoregressive generation (preserving all Experiment 007B uncached words untouched). |

## 3. Single-Controller Concurrency & Lifetime Rules

- Preserves single-controller ownership: `kv-busy` and `cgen-busy` reject reentrant calls; `pool-gemv` finishes all workers before returning (`?matvec-quiescent` enforced on alloc/free/reset/rebuild/close).
- Stale Brain mappings (`brain-map-addr` changed or closed) immediately invalidate `kv-valid?` and throw on any cached step.
