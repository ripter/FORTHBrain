# R003.F.4D — Graph=4 (Full Attention + Persistent KV) Design

## 1. Mode selection and defaults

Mode value `4` / `attn` / `attn-full` / `full-attention` selects graph=4.
Selection interfaces:

- Environment/Makefile: `FORTHBRAIN_METAL_GRAPH=4` (or `attn`,
  `attn-full`, `full-attention`), `METAL_GRAPH=4` for `make metal-chat`;
  `metal-use-graph-full` is the Forth selector.
- CLI: `/graph 4` (also `attn`, `full-attention`, `attn-full`), with `/graph`
  reporting the effective mode; `/graph 0|1|2|3` remain available.
- Server: `--graph 4` / `FORTHBRAIN_METAL_GRAPH=4`; startup banner reports
  `effective graph: attn-full` and the graph=4 scope.

Ordinary CPU remains the non-Metal default; **graph=2 remains the Metal
default**. Graph=4 is explicit opt-in and changes state with `/graph` resets.

## 2. Forth ownership and hooks

All graph=4 orchestration is in `forth/metal-full-attention.fs`; the archived
graph=3 backend (`gx-ctx`, slots, groups, residual/recurrent kernels) is
reused unchanged. New portable no-op defers in `src/batch-config.fs` and
`src/qwen35-block.fs`:

- `op-full-attn-block ( inp out pos blk -- handled? )`
- `op-full-attn-batch-block ( inp out pos0 B blk -- handled? )`
- `op-kv-state-reset ( -- )`
- `op-kv-state-invalidate ( -- )`

`metal-use-graph-full` enables the graph=3 core path, installs the graph=4
hooks, wraps backend release cleanup, and creates the attention pipelines.
`mt4-clear-hooks` restores the no-op hooks on deactivation/backend switching.
`op-kv-state-reset` is wired to `mt4-kv-reset`; `op-kv-state-invalidate` to
`mt4-kv-invalidate`; qwen35 reset/invalidate paths call them unconditionally
(no-ops on CPU).

## 3. Attention eligibility and fallback

`mt4-full-eligible? ( B blk -- flag )` requires: graph=4 enabled, active Metal
runtime and arithmetic probe pass, grouped execution, no hooks active, model
state ready, block is a full-attention block, batch `1..32`, supported Q8/BF16
weights for Q/K/V (with BF16 mode allowed), Q8 output/FFN weights, eligible
full-attention binding (`op-attn-cached` still a qualified incumbent), qualified
`op-sigmoid-mul`, existing Q8 projection bindings, qualified RMSNorm/SiLU/
quant/vec-add ops, and default `mt-rmsnorm-ok?` state. Any failure declines the
GPU block (`mt4-full-eligible? = false`) and calls `mt4-kv-prepare-cpu` to
download GPU-owned KV before the incumbent CPU attention path consumes it. On
0.8B, F16 Q/K full blocks are declined and counted as `attn_fallbacks`; on 27B
all 16 full blocks are eligible (`attn_fallbacks=0`).

Eligibility also declines when a custom `op-attn-cached`, `op-sigmoid-mul`,
`op-rmsnorm`, `q35-attn-gate-hook`, or other non-default binding/hook is
installed, so user programmability is never silently bypassed.

## 4. Per-forward execution flow

For each full-attention block (single token or causal chunk `B`):

1. Resolve per-context `g4-ctx` (lazily allocated at model dimensions) and
   `q35-kv-len-v` prior length `L0`.
2. If no compatible deferred GPU group is open, flush pending graph work,
   ensure layer slots and upload any CPU-owned KV layer (`owner=CPU && L0>0`),
   upload the input hidden state and open a group on the `gx-ctx`; if a prior
   linear GPU group is already open and KV is CPU-owned, fall back to CPU for
   that block (`attn_fallbacks+`).
3. Encode on the open command buffer in order: Q head RMSNorm, K head RMSNorm,
   RoPE on Q and K, KV write at `slot0=L0`, causal scores, softmax max, exact
   exp, exact normalization, V accumulation, exact sigmoid gate, then tap
   hook (`GX-TAP-ATTN-GATED`, tap 16).
4. Encode the existing graph=3 post-attention projection/residual/RMSNorm/FFN/
   residual chain on the same command buffer (`m4-encode-post`), preserving the
   existing residual and FFN taps.
5. Commit KV metadata (`positions[L0..L0+B-1]`, `q35-kv-len`, `q35-kv-dirty`,
   `g4 len/dirty`, layer owner=`GPU`). Because the residual chain remains
   deferred, subsequent linear/full blocks reuse the open group and sync only
   at host boundaries or explicit taps.

Whole-model group behavior: 27B graph=4 has **1 sync wait per forward** (the
final logits/host boundary) versus 17 for graph=3 and 65 for graph=2; 0.8B has
**58 waits/forward** versus 61 for graph=3 and 27 for graph=2 due to F16 CPU
full-block boundaries. The graph=4 CLI run (65 prompt tokens, 8 generated)
reported `sync_waits=10` = (3 prefill batches + 7 decode steps) × 1 and
`attn_blocks=160` = 16 layers × 10 forwards, with `attn_fallbacks=0`.

## 5. Taps and programmability

The GATED attention output tap is registered as tap `16`
(`GX-TAP-ATTN-GATED`) with row length `qdim = n_head*hd` and slot
`GX-SLOT-GATED`; it uses the existing `mt-tap-maybe-split` mechanism for
observation/intervention (sync, capture, apply SET/ADD/MUL, re-upload, reopen),
and the existing graph=3 taps (attention norm, residual, FFN, SSM taps) remain
available. Observation/intervention tests on both models:
`evidence/graph4-interactions/taps-custom-{08b,27b}.log`.

## 6. Per-context state and resource lifecycle

Graph=4 owns six Metal buffers and metadata in `g4-ctx` (KV-K, KV-V, probs,
exp, max, RoPE) with per-layer offset slices and 64 layer owner slots. Release
is reference counted/drained on `fb-close`; backend release destroys the
default context after draining `gx`; extra contexts are explicit
`g4-ctx-create`/`g4-ctx-destroy`. Full details and 58 unit checks are in
`KV-STATE-OWNERSHIP.md` and `evidence/state/qualify-state-units.log`.

## 7. Backend/interface transitions and diagnostics

- graph 4→3→2→1→0→4 cycle, native CPU↔Metal roundtrip, incremental 4→3 and
  3→4 transitions all force replay and match fresh runs (whole-model 17/17
  cases per model, zero logit diffs). Backend/mode changes reset or invalidate
  state; stale KV/conv/recurrent state is never consumed.
- CLI and server print `graph_mode=attn-full` / `effective graph: attn-full`;
  CLI stats and server `/health` expose g4 stats (`attn_blocks`,
  `attn_fallbacks`, `kv_writes`, KV allocated/populated/upload/download bytes,
  `attn_blocks`, `tap_splits`) alongside existing projection/wait metrics.
- No new bridge graph logic was added: `bridge.m` remains thin Objective-C
  interop; module loading/stat access uses the top-level hooks and existing
  `metal-backend.fs` infrastructure.
