# Recurrent State Contract

Implementation: `src/qwen35-recurrent.fs`.

## Layout

Per linear-attention layer (`slot = blk - (blk+1)/full_attention_interval`):

```text
conv_base : [n_linear, conv_dim, kernel-1] F32    oldest-first history
rec_base  : [n_linear, n_v, s_k, s_k]     F32    M[h][j][i] = S[i][j] per value head
```

Accessors: `q35r-conv-ptr ( blk ch -- addr )`, `q35r-state-ptr ( blk h -- addr )`.
The recurrent state is stored in exactly the pinned kernel's transposed layout, so a
capture of `new_state` can be compared elementwise without reorientation.

## Lifecycle

- `q35r-alloc ( max-seq -- )` allocates all per-layer state and block scratch,
  binds the Brain mapping/generation, and calls `q35r-reset`.
- `q35r-reset` zeroes the convolution history and recurrent state, clears the
  committed token count and position, and snapshots the execution signature.
- `q35r-block-token` validates the cache, the capacity and the position *before*
  mutating anything, then executes one token and commits.
- `q35r-len` is the number of committed tokens; positions must increase strictly
  (gaps allowed). Positions are bookkeeping only: this block has no rotary encoding
  or other position-dependent math, and the same inputs at different positions give
  the same result. The monotonic check exists to keep the committed history
  unambiguous and consistent with the full-attention KV contract.
- On an exception inside the block, the committed length and last position are
  rolled back and the state is marked invalid; a reset is required. Precondition
  rejections (capacity, duplicate position, invalid block) happen before any write
  and leave the state valid.
- `q35r-valid?` compares a snapshot of `brain-map-addr`, `op-rmsnorm`,
  `op-silu-mul`, `op-attn-cached`, `op-matvec-q8_0/f16/bf16`,
  `q35-ffn-act-hook` and `q35r-conv-hook`.

This is deliberately not modelled as a KV cache: there is no per-position key/value
store, the recurrence is a fixed matrix per head, and the convolution history has a
different granularity.

## Verified

27 checks in `tests/qwen35-recurrent-state-009f.fs`:
zero initial state and history, empty allocation, whole-sequence prefill,
bit-identical token-by-token replay (twice), capacity rejection with rollback,
precondition rejection preserving validity, inner-failure rollback and invalidation,
duplicate-position rejection, gapped-position acceptance, operation/hook invalidation,
reset restoration, and intentional direct state modification (valid state, changed
output). `FINAL_DEPTH=0`.

## Memory

| Model | conv/layer | recurrent/layer | linear layers | total |
|---|---|---|---|---|
| 0.8B | 73,728 B | 1,048,576 B | 18 | 20,201,472 B (19.3 MiB) |
| 27B | 122,880 B | 3,145,728 B | 48 | 156,893,184 B (149.6 MiB) |

Full-attention KV state is additional (see `state-memory-analysis.md`).
