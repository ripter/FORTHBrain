# qwen35 Full-Attention Persistent KV State Contract

Implementation: `src/qwen35-block.fs` (state and caching), reusing the shared
portable kernel `src/attn-cached.fs` (extracted unchanged from Experiment 007C).

## Layout

```text
K : [n_full_layers, cap, n_kv * head_dim] IEEE binary32, post-RoPE keys
V : [n_full_layers, cap, n_kv * head_dim] IEEE binary32, raw values
pos : [cap] cell, absolute position of each stored slot
scores : [cap] FP32 scratch
```

`n_full_layers` is derived from `full_attention_interval`; layer index `il` maps to
KV slot `il / interval`. Only conventional-attention layers own K/V state.

## Semantics

- Slots are filled contiguously; `q35-kv-len` is the number of committed slots.
- Positions must **increase strictly**; gaps are allowed, duplicates and decreases
  are rejected before any write.
- A query at absolute position `p` attends to the prefix of slots whose stored
  position is `<= p` (strictly causal). The shared kernel is called with
  `pos = nvalid - 1`.
- `q35-kv-reset` zeroes K/V/positions, clears the length and re-snapshots the
  execution signature.
- A failed token restores `q35-kv-len` and marks the cache invalid, so a partially
  written slot is never observed as committed.
- Capacity exhaustion is detected before writing and reported as an exception.

## Validity signature

`q35-kv-valid?` compares a snapshot taken at reset/alloc against the current
`brain-map-addr`, `op-rmsnorm`, `op-silu-mul`, `op-attn-cached`, `op-matvec-q8_0`,
`op-matvec-f16`, `op-matvec-bf16` and `q35-ffn-act-hook`. Any change to a numerical
operation, the Brain mapping, or an installed activation hook invalidates the cache
until an explicit reset. The Brain generation id and map address are also bound at
allocation time.

## Verified

`tests/qwen35-kv-009e.fs` (layer 3, 23 tokens) — 17/17 checks:

- whole-sequence prefill commits all tokens and stays valid;
- reset clears the length, marks the cache valid;
- token-by-token replay is **bit-identical** to one-shot prefill, twice;
- capacity 5 accepts 5 tokens and rejects the 6th, rolling back the length and
  invalidating the cache;
- duplicate positions are rejected and rolled back;
- gapped increasing positions are accepted;
- changing a numerical operation invalidates; restoring it does not resurrect the
  cache without reset;
- installing a different activation hook invalidates.

`FINAL_DEPTH=0` (stack hygiene) and `tests.test_kv_cache` (SmolLM2) remain green.

## Extension point for Experiment 009F

Recurrent layers need `conv_state` (kernel 4 × conv_dim) and `recurrent_state`
(48 value heads × 128 × 128) per linear layer. They should live in the same
architecture-owned state object, with the same snapshot/reset/rollback discipline,
but are deliberately absent here so the full-attention block could be validated
before recurrent execution exists.
