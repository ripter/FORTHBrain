# R003.F.4D — Dependency Graph

## 1. Graph=3 baseline (before this assignment)

```
q35m-core-inner / q35m-chunk-core (Forth)
  |
  |-- linear block (blk 0,1,2,4,...) : graph=3 GPU-resident chain
  |     attn_norm -> [quant] -> 4 pre-proj -> sigmoid/gate/decay
  |     -> conv1d+silu -> commit hist -> L2 -> DeltaNet(state)
  |     -> ssm_norm -> silu_mul -> ssm_out -> res1 -> post_norm
  |     -> quant -> up/gate -> silu -> quant -> down -> res2
  |     [one open command buffer; persistent rec state GPU]
  |
  |-- full block (blk 3,7,...,63) : CPU island
  |     host wait/flush, download X -> CPU attn_norm -> CPU/GPU QKV
  |     -> split -> CPU Q/K RMSNorm -> CPU RoPE -> CPU KV write
  |     -> CPU scores/softmax/Vsum -> CPU gate -> attn_output
  |     -> CPU/GPU residual/post_norm/FFN/residual -> upload X
  |     (one host boundary per full block)
  |
  `-- final output_norm -> output.weight (BF16 GPU) -> FINAL WAIT
      27B waits/forward = 16 full blocks + 1 final = 17
```

## 2. Target graph=4 path (GPU-resident full attention + KV)

```
per context gx-ctx (25 arena slots, hazards, taps)          new per-context g4-ctx
  GX-SLOT-X   residual stream [B,d]  <---------------------  KV-K MTLBuffer [n_full,cap,kv_dim] f32
  GX-SLOT-NORM attn_norm / post norm                        KV-V MTLBuffer [n_full,cap,kv_dim] f32
  GX-SLOT-PRE0 QG [B,2*n_head*hd] (q,gate interleaved)      RoPE (s,c) binary64 table [cap,n_rot/2]
  GX-SLOT-PRE1 K  [B,n_kv*hd]                               scores/probs scratch [B*n_head,cap] f32
  GX-SLOT-PRE2 V  [B,n_kv*hd]                               exp scratch [B*n_head,cap] u64 bits
  GX-SLOT-GATED attention output/gated [B,n_head*hd]        max scratch [B*n_head] f32
  GX-SLOT-IN-Q8, UP, GATE, SWIGLU, SWIGLU-Q8, OUT, ...
  persistent rec state (existing graph=3, unchanged)
```

Full-attention block (Forth backend, single open command buffer for whole token
or chunk):

```
X (GPU, deferred from previous block)
 -> rmsnorm_f32_exact (attn_norm)                       [GPU dispatch]
 -> [quantize_f32_q8_0_exact if any Q8 input]            [GPU dispatch]
 -> attn_q  (BF16 a6 strict or Q8 fused2) -> PRE0         [GPU dispatch x1..3]
 -> attn_k  -> PRE1
 -> attn_v  -> PRE2
 -> attn_rmsnorm_head_f32_exact (Q: stride 2*hd; K)       [GPU dispatch x2]
 -> attn_rope_neox_exact (Q; K) from cached table        [GPU dispatch x2]
 -> attn_kv_write (K,V -> persistent KV-K/V layer offset) [GPU dispatch]
 -> BARRIER (buffer scope, GPU only)
 -> attn_scores_f32_exact (causal, GQA, NEON order)       [GPU dispatch]
 -> attn_softmax_max_f32                                  [GPU dispatch]
 -> attn_exp_f32_exact (binary64 exp per score)           [GPU dispatch]
 -> attn_softmax_norm_f32_exact (L->R binary64 total)     [GPU dispatch]
 -> attn_vsum_f32_exact (Vsum -> GATED)                   [GPU dispatch]
 -> attn_sigmoid_mul_f32_exact (GATED *= sigmoid(gate))   [GPU dispatch]
 -> quantize -> attn_output Q8 projection -> OUT          [GPU dispatch x2]
 -> vec_add_f32_exact (res1)                              [GPU dispatch]
 -> rmsnorm_f32_exact (post_attention_norm)               [GPU dispatch]
 -> quant -> FFN up/gate -> silu_mul_f32_exact
 -> quant -> FFN down -> vec_add_f32_exact (res2)         [GPU dispatch x6]
 -> defer open X for next block
```

Host synchronization boundaries for an ordinary 27B token / prefill chunk:

```
CPU encode (Forth): all 64 layers -> one open gx group ------------ no wait
GPU executes: linear rec chain + full attention blocks + final output.weight
FINAL host wait + logits download ---------------------------------- 1 wait
```

Unavoidable/conditional boundaries (documented, not removed artificially):

- final logits host wait (sampling needs logits): 1 per generated token;
- activation observation/intervention tap match: +1 split per matched tap;
- legacy `q35-attn-gate-hook` / `q35-ffn-act-hook` / `q35m-layer-hook`
  non-noop: graph=4 declines that block and runs CPU incumbent after KV
  GPU->CPU synchronization (correct fallback; not bypassed);
- custom op bindings (op-rmsnorm/op-silu-mul/op-sigmoid-mul/op-vec-add/
  op-matvec-q8_0/op-matmul-q8_0/op-matvec-bf16/op-matmul-bf16/op-attn-cached):
  eligibility declines, CPU fallback;
- unsupported block shapes (0.8B blocks 3/15/23 F16 Q/K or F16 FFN): CPU
  fallback for that block, per-layer KV ownership sync;
- graph=4 -> graph=3/2/CPU switch: KV GPU->CPU sync before CPU consumption;
- reset/teardown: one draining wait if a group is open.

## 3. Forth control boundaries

- Forth owns: graph mode selection, per-block eligibility, operation binding
  checks, slot allocation, persistent KV allocation/offsets/ownership,
  command-buffer sequencing, hazard barriers, taps/interventions, cache
  reset/invalidation, fallback decisions, diagnostics.
- Metal kernels perform: individual numerical operations listed above.
- Objective-C bridge: unchanged generic buffer/pipeline/group interop.
