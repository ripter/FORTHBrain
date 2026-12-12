\ FORTHBrain 009I.6 — Bounded Non-Overlapping Batched Prefill Residual Profiler
\
\ Measures:
\   Part A: Real Qwen3.5-0.8B prefill (nw=8, B=8, incumbent & r002 GEMM)
\     1) Uninstrumented baseline (warm-up + 3 runs) -> exact overhead reference
\     2) Instrumented non-overlapping breakdown across all categories
\     3) Logit byte-parity check between uninstrumented and instrumented runs
\     4) Long-prompt (~520 tok) scaling comparison
\     5) Empty-task pool sync latency (pool-dispatch-empty)
\   Part B: Exact Qwen3.8-27B synthetic-buffer residual measurement (nw=10, B=8)
\     Measures every residual op at the exact 27B shapes without loading 31.5 GB
\     weights alongside the owner's resident ~54 GB llama-server.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B
8 constant NW08B
8 constant B08B

fb-use-native NW08B fb-set-workers B08B fb-set-batch-size
M08B 4096 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

\ ---------------------------------------------------------------------------
\ Non-overlapping microsecond accumulators & call counters
\ ---------------------------------------------------------------------------
Variable p-total-us
Variable p-embed-us      Variable p-embed-n
Variable p-q8-quant-us   Variable p-q8-quant-n
Variable p-q8-gemm-us    Variable p-q8-gemm-n
Variable p-bf16-prep-us  Variable p-bf16-prep-n
Variable p-bf16-gemm-us  Variable p-bf16-gemm-n
Variable p-f16-gemm-us   Variable p-f16-gemm-n
Variable p-f32-gemm-us   Variable p-f32-gemm-n
Variable p-norm-dm-us    Variable p-norm-dm-n
Variable p-norm-qk-us    Variable p-norm-qk-n
Variable p-norm-ssm-us   Variable p-norm-ssm-n
Variable p-norm-fin-us   Variable p-norm-fin-n
Variable p-silu-ffn-us   Variable p-silu-ffn-n
Variable p-silu-gdn-us   Variable p-silu-gdn-n
Variable p-sigmul-us     Variable p-sigmul-n
Variable p-vecadd-us     Variable p-vecadd-n
Variable p-ssm-gate-us   Variable p-ssm-gate-n
Variable p-ssm-conv-us   Variable p-ssm-conv-n
Variable p-ssm-split-us  Variable p-ssm-split-n
Variable p-ssm-exp-us    Variable p-ssm-exp-n
Variable p-ssm-delta-us  Variable p-ssm-delta-n
Variable p-attn-us       Variable p-attn-n
Variable p-rope-us       Variable p-rope-n
Variable p-copy-us       Variable p-copy-n
Variable p-kvwrite-us    Variable p-kvwrite-n
Variable p-lmhead-us     Variable p-lmhead-n
Variable p-pool-calls

: prof-reset ( -- )
  0 p-total-us !
  0 p-embed-us !     0 p-embed-n !
  0 p-q8-quant-us !  0 p-q8-quant-n !
  0 p-q8-gemm-us !   0 p-q8-gemm-n !
  0 p-bf16-prep-us ! 0 p-bf16-prep-n !
  0 p-bf16-gemm-us ! 0 p-bf16-gemm-n !
  0 p-f16-gemm-us !  0 p-f16-gemm-n !
  0 p-f32-gemm-us !  0 p-f32-gemm-n !
  0 p-norm-dm-us !   0 p-norm-dm-n !
  0 p-norm-qk-us !   0 p-norm-qk-n !
  0 p-norm-ssm-us !  0 p-norm-ssm-n !
  0 p-norm-fin-us !  0 p-norm-fin-n !
  0 p-silu-ffn-us !  0 p-silu-ffn-n !
  0 p-silu-gdn-us !  0 p-silu-gdn-n !
  0 p-sigmul-us !    0 p-sigmul-n !
  0 p-vecadd-us !    0 p-vecadd-n !
  0 p-ssm-gate-us !  0 p-ssm-gate-n !
  0 p-ssm-conv-us !  0 p-ssm-conv-n !
  0 p-ssm-split-us ! 0 p-ssm-split-n !
  0 p-ssm-exp-us !   0 p-ssm-exp-n !
  0 p-ssm-delta-us ! 0 p-ssm-delta-n !
  0 p-attn-us !      0 p-attn-n !
  0 p-rope-us !      0 p-rope-n !
  0 p-copy-us !      0 p-copy-n !
  0 p-kvwrite-us !   0 p-kvwrite-n !
  0 p-lmhead-us !    0 p-lmhead-n !
  0 p-pool-calls ! ;

: pt0 ( -- t0 ) utime drop ;
: pt+ ( t0 uvar cvar -- )
  { t0 uv cv }
  utime drop t0 - uv +!
  1 cv +! ;

\ Timed GEMM helpers matching q35-gemm / q35-gemm-shared exactly
: prof-gemm ( tid X Y B -- )
  { tid X Y B | t0 }
  tid 0 brain-tensor-ne { K }
  tid 1 brain-tensor-ne { M }
  tid brain-tensor-type case
    0 of
      pt0 to t0 tid brain-tensor-data drop X Y B M K op-matmul-f32
      t0 p-f32-gemm-us p-f32-gemm-n pt+
    endof
    1 of
      pt0 to t0 tid brain-tensor-data drop X Y B M K op-matmul-f16
      t0 p-f16-gemm-us p-f16-gemm-n pt+
      M 64 > if 1 p-pool-calls +! then
    endof
    30 of
      tid brain-tensor-data drop
      pt0 to t0 X q35-gemm-bf16-scratch B K op-bf16-prepare-batch
      t0 p-bf16-prep-us p-bf16-prep-n pt+
      pt0 to t0 Y B M K op-matmul-bf16
      t0 p-bf16-gemm-us p-bf16-gemm-n pt+
      M 64 > if 1 p-pool-calls +! then
    endof
    8 of
      pt0 to t0 X q35-gemm-q8-scratch B K op-quant-q8_0-batch
      t0 p-q8-quant-us p-q8-quant-n pt+
      pt0 to t0 tid brain-tensor-data drop q35-gemm-q8-scratch Y B M K op-matmul-q8_0
      t0 p-q8-gemm-us p-q8-gemm-n pt+
      M 64 > if 1 p-pool-calls +! then
    endof
    dup s" prof-gemm: unsupported weight type" exception throw
  endcase ;

: prof-gemm-shared ( tid X Y B -- )
  { tid X Y B | t0 }
  tid 0 brain-tensor-ne { K }
  tid 1 brain-tensor-ne { M }
  tid brain-tensor-type case
    0 of
      pt0 to t0 tid brain-tensor-data drop X Y B M K op-matmul-f32
      t0 p-f32-gemm-us p-f32-gemm-n pt+
    endof
    1 of
      pt0 to t0 tid brain-tensor-data drop X Y B M K op-matmul-f16
      t0 p-f16-gemm-us p-f16-gemm-n pt+
      M 64 > if 1 p-pool-calls +! then
    endof
    30 of
      tid brain-tensor-data drop
      q35-bprep-bf16-ok @ 0= if
        pt0 to t0 X q35-gemm-bf16-scratch B K op-bf16-prepare-batch q35-bprep-bf16-x !
        t0 p-bf16-prep-us p-bf16-prep-n pt+
        1 q35-bprep-bf16-ok !
      then
      pt0 to t0 q35-bprep-bf16-x @ Y B M K op-matmul-bf16
      t0 p-bf16-gemm-us p-bf16-gemm-n pt+
      M 64 > if 1 p-pool-calls +! then
    endof
    8 of
      q35-bprep-q8-ok @ 0= if
        pt0 to t0 X q35-gemm-q8-scratch B K op-quant-q8_0-batch
        t0 p-q8-quant-us p-q8-quant-n pt+
        1 q35-bprep-q8-ok !
      then
      pt0 to t0 tid brain-tensor-data drop q35-gemm-q8-scratch Y B M K op-matmul-q8_0
      t0 p-q8-gemm-us p-q8-gemm-n pt+
      M 64 > if 1 p-pool-calls +! then
    endof
    dup s" prof-gemm-shared: unsupported weight type" exception throw
  endcase ;

: prof-full-attn-step ( t pos0 blk -- )
  { t pos0 blk | pos qg-t k-t v-t nvalid t0 }
  pos0 t + to pos
  pos q35-cur-pos !
  q35b-bufa t q35-fb-qdim @ 2 * * 4 * + to qg-t
  q35b-bufb t q35-fb-kvdim @ * 4 * +    to k-t
  q35b-bufb q35b-cap @ q35-fb-kvdim @ * 4 * +  t q35-fb-kvdim @ * 4 * + to v-t

  pt0 to t0
  q35-fb-nh @ 0 ?do
    qg-t i 2 * q35-fb-hd @ * 4 * +                  q35-b-q    i q35-fb-hd @ * 4 * +  q35-fb-hd @ q35-copy
    qg-t i 2 * q35-fb-hd @ * 4 * + q35-fb-hd @ 4 * + q35-b-gate i q35-fb-hd @ * 4 * +  q35-fb-hd @ q35-copy
  loop
  k-t q35-b-k q35-fb-kvdim @ q35-copy
  v-t q35-b-v q35-fb-kvdim @ q35-copy
  t0 p-copy-us p-copy-n pt+

  pt0 to t0
  q35-fb-nh @ 0 ?do
    q35-b-q i q35-fb-hd @ * 4 * +  q35-fb-qn @  q35-b-q i q35-fb-hd @ * 4 * +
    q35-fb-hd @ q35-eps f@ op-rmsnorm
  loop
  q35-fb-nkv @ 0 ?do
    q35-b-k i q35-fb-hd @ * 4 * +  q35-fb-kn @  q35-b-k i q35-fb-hd @ * 4 * +
    q35-fb-hd @ q35-eps f@ op-rmsnorm
  loop
  t0 p-norm-qk-us p-norm-qk-n pt+

  pt0 to t0
  q35-b-q q35-fb-nh @  q35-fb-hd @ pos q35-n-rot @ q35-rope-neox
  q35-b-k q35-fb-nkv @ q35-fb-hd @ pos q35-n-rot @ q35-rope-neox
  t0 p-rope-us p-rope-n pt+

  pt0 to t0
  blk pos q35-write-kv
  t0 p-kvwrite-us p-kvwrite-n pt+

  pt0 to t0
  pos q35-nvalid to nvalid
  nvalid q35-require-positions
  q35-b-q blk 0 q35-kv-k-ptr blk 0 q35-kv-v-ptr
  q35-b-attn nvalid 1- q35-fb-nh @ q35-fb-nkv @ q35-fb-hd @ q35-scores
  op-attn-cached
  t0 p-attn-us p-attn-n pt+

  pt0 to t0
  q35-b-attn q35-b-gate
  q35b-bufc t q35-fb-qdim @ * 4 * +
  q35-fb-qdim @ q35-sigmoid-mul
  t0 p-sigmul-us p-sigmul-n pt+ ;

: prof-full-block-inner ( inp out pos0 B blk -- )
  { inp out pos0 B blk | t0 }
  blk q35-require-full
  blk q35-cur-blk !
  q35-d-model @ q35-fb-d !
  q35-d-ff @    q35-fb-ff !
  q35-n-head @  q35-fb-nh !
  q35-n-kv @    q35-fb-nkv !
  q35-hd @      q35-fb-hd !
  q35-fb-nh @  q35-fb-hd @ * q35-fb-qdim !
  q35-fb-nkv @ q35-fb-hd @ * q35-fb-kvdim !
  q35b-q8   to q35-gemm-q8-scratch
  q35b-bf16 to q35-gemm-bf16-scratch

  pt0 to t0
  blk 0 s" attn_norm.weight" q35-ftid brain-tensor-data drop q35-fb-an !
  B 0 ?do
    inp       i q35-fb-d @ * 4 * +
    q35-fb-an @
    q35b-norm i q35-fb-d @ * 4 * +
    q35-fb-d @ q35-eps f@ op-rmsnorm
  loop
  t0 p-norm-dm-us p-norm-dm-n pt+

  q35-bprep-reset
  blk 2 s" attn_q.weight" q35-ftid q35b-norm q35b-bufa B prof-gemm-shared
  blk 3 s" attn_k.weight" q35-ftid q35b-norm q35b-bufb B prof-gemm-shared
  blk 4 s" attn_v.weight" q35-ftid q35b-norm
  q35b-bufb q35b-cap @ q35-fb-kvdim @ * 4 * + B prof-gemm-shared

  blk 6 s" attn_q_norm.weight" q35-ftid brain-tensor-data drop q35-fb-qn !
  blk 7 s" attn_k_norm.weight" q35-ftid brain-tensor-data drop q35-fb-kn !
  B 0 ?do
    i pos0 blk prof-full-attn-step
  loop

  blk 5 s" attn_output.weight" q35-ftid q35b-bufc q35b-norm B prof-gemm
  blk 1 s" post_attention_norm.weight" q35-ftid brain-tensor-data drop q35-fb-an !
  B 0 ?do
    pt0 to t0
    inp       i q35-fb-d @ * 4 * +
    q35b-norm i q35-fb-d @ * 4 * +
    q35b-res  i q35-fb-d @ * 4 * +
    q35-fb-d @ vec-add-f32
    t0 p-vecadd-us p-vecadd-n pt+
    pt0 to t0
    q35b-res  i q35-fb-d @ * 4 * +
    q35-fb-an @
    q35b-norm i q35-fb-d @ * 4 * +
    q35-fb-d @ q35-eps f@ op-rmsnorm
    t0 p-norm-dm-us p-norm-dm-n pt+
  loop

  q35-bprep-reset
  blk 9 s" ffn_up.weight"   q35-ftid q35b-norm q35b-bufa B prof-gemm-shared
  blk 8 s" ffn_gate.weight" q35-ftid q35b-norm q35b-bufb B prof-gemm-shared
  pt0 to t0
  B 0 ?do
    q35b-bufb i q35-fb-ff @ * 4 * +
    q35b-bufa i q35-fb-ff @ * 4 * +
    q35b-bufc i q35-fb-ff @ * 4 * +
    q35-fb-ff @ op-silu-mul
  loop
  t0 p-silu-ffn-us p-silu-ffn-n pt+
  blk 10 s" ffn_down.weight" q35-ftid q35b-bufc q35b-norm B prof-gemm
  pt0 to t0
  B 0 ?do
    q35b-res  i q35-fb-d @ * 4 * +
    q35b-norm i q35-fb-d @ * 4 * +
    out       i q35-fb-d @ * 4 * +
    q35-fb-d @ vec-add-f32
  loop
  t0 p-vecadd-us p-vecadd-n pt+ ;

: prof-rec-step ( t blk -- )
  { t blk | beta-t alpha-t qkv-t z-t gated-t nv sk vd t0 }
  q35r-n-v @       to nv
  q35r-s-k @       to sk
  q35r-value-dim @ to vd
  q35b-beta  t nv * 4 * +               to beta-t
  q35b-alpha t nv * 4 * +               to alpha-t
  q35b-bufa  t q35r-conv-dim @ * 4 * +  to qkv-t
  q35b-bufb  t vd * 4 * +               to z-t
  q35b-bufc  t vd * 4 * +               to gated-t

  pt0 to t0
  beta-t nv q35r-sigmoid
  alpha-t q35r-bb-dtb @ q35r-bb-a @ q35r-b-g nv q35r-gate
  t0 p-ssm-gate-us p-ssm-gate-n pt+

  pt0 to t0
  qkv-t
  blk 0 q35r-conv-ptr
  q35r-b-conv
  q35r-b-newhist
  q35r-bb-cw @
  q35r-conv-dim @ q35r-kernel @
  op-ssm-conv
  q35r-kernel @ 1 > if
    q35r-b-newhist  blk 0 q35r-conv-ptr  q35r-conv-layer-bytes  move
  then
  t0 p-ssm-conv-us p-ssm-conv-n pt+
  q35r-conv-dim @ 64 > if 1 p-pool-calls +! then

  pt0 to t0
  q35r-split
  t0 p-ssm-split-us p-ssm-split-n pt+

  pt0 to t0
  nv 0 ?do
    q35r-b-g i 4 * + sf@ fexp q35r-b-decay i 8 * + df!
  loop
  t0 p-ssm-exp-us p-ssm-exp-n pt+

  pt0 to t0
  blk 0 q35r-state-ptr
  q35r-b-q q35r-b-k q35r-b-v q35r-b-decay beta-t q35r-b-attn
  nv q35r-n-k @ sk
  op-ssm-delta
  t0 p-ssm-delta-us p-ssm-delta-n pt+
  nv 1 > if 1 p-pool-calls +! then

  pt0 to t0
  nv 0 ?do
    q35r-b-attn   i sk * 4 * +
    q35r-bb-nw @
    q35r-b-swiglu i sk * 4 * +
    sk q35r-eps f@ op-rmsnorm
  loop
  t0 p-norm-ssm-us p-norm-ssm-n pt+

  pt0 to t0
  z-t q35r-b-swiglu gated-t vd op-silu-mul
  t0 p-silu-gdn-us p-silu-gdn-n pt+ ;

: prof-rec-block-inner ( inp out B blk -- )
  { inp out B blk | d ff t0 }
  blk q35r-require-linear
  q35-d-model @ to d
  q35-d-ff @    to ff
  q35b-q8   to q35-gemm-q8-scratch
  q35b-bf16 to q35-gemm-bf16-scratch

  pt0 to t0
  blk 0 s" attn_norm.weight" q35r-rtid brain-tensor-data drop q35r-bb-an !
  B 0 ?do
    inp       i d * 4 * +
    q35r-bb-an @
    q35b-norm i d * 4 * +
    d q35r-eps f@ op-rmsnorm
  loop
  t0 p-norm-dm-us p-norm-dm-n pt+

  q35-bprep-reset
  blk 2 s" attn_qkv.weight"  q35r-rtid q35b-norm q35b-bufa  B prof-gemm-shared
  blk 3 s" attn_gate.weight" q35r-rtid q35b-norm q35b-bufb  B prof-gemm-shared
  blk 4 s" ssm_beta.weight"  q35r-rtid q35b-norm q35b-beta  B prof-gemm-shared
  blk 5 s" ssm_alpha.weight" q35r-rtid q35b-norm q35b-alpha B prof-gemm-shared

  blk 11 s" ssm_dt.bias"       q35r-rtid brain-tensor-data drop q35r-bb-dtb !
  blk 12 s" ssm_a"             q35r-rtid brain-tensor-data drop q35r-bb-a   !
  blk 10 s" ssm_conv1d.weight" q35r-rtid brain-tensor-data drop q35r-bb-cw  !
  blk 13 s" ssm_norm.weight"   q35r-rtid brain-tensor-data drop q35r-bb-nw  !
  B 0 ?do
    i blk prof-rec-step
  loop

  blk 6 s" ssm_out.weight" q35r-rtid q35b-bufc q35b-norm B prof-gemm
  blk 1 s" post_attention_norm.weight" q35r-rtid brain-tensor-data drop q35r-bb-an !
  B 0 ?do
    pt0 to t0
    inp       i d * 4 * +
    q35b-norm i d * 4 * +
    q35b-res  i d * 4 * +
    d vec-add-f32
    t0 p-vecadd-us p-vecadd-n pt+
    pt0 to t0
    q35b-res  i d * 4 * +
    q35r-bb-an @
    q35b-norm i d * 4 * +
    d q35r-eps f@ op-rmsnorm
    t0 p-norm-dm-us p-norm-dm-n pt+
  loop

  q35-bprep-reset
  blk 8 s" ffn_up.weight"   q35r-rtid q35b-norm q35b-bufa B prof-gemm-shared
  blk 7 s" ffn_gate.weight" q35r-rtid q35b-norm q35b-bufb B prof-gemm-shared
  pt0 to t0
  B 0 ?do
    q35b-bufb i ff * 4 * +
    q35b-bufa i ff * 4 * +
    q35b-bufc i ff * 4 * +
    ff op-silu-mul
  loop
  t0 p-silu-ffn-us p-silu-ffn-n pt+
  blk 9 s" ffn_down.weight" q35r-rtid q35b-bufc q35b-norm B prof-gemm
  pt0 to t0
  B 0 ?do
    q35b-res  i d * 4 * +
    q35b-norm i d * 4 * +
    out       i d * 4 * +
    d vec-add-f32
  loop
  t0 p-vecadd-us p-vecadd-n pt+ ;

: prof-chunk-core ( ids B last-chunk? -- )
  { ids B last? | L0 pos0 cur nxt d t0 }
  q35m-len-v @ to L0
  q35m-pos0-v @ L0 + to pos0
  q35-d-model @ to d

  pt0 to t0
  B 0 ?do
    ids i cells + @  q35b-xa i d * 4 * +  q35m-embedding
  loop
  t0 p-embed-us p-embed-n pt+

  q35b-xa to cur
  q35b-xb to nxt
  q35-n-layer @ 0 ?do
    i q35-full? if
      L0 q35-kv-len-v !
      cur nxt pos0 B i prof-full-block-inner
    else
      L0 q35r-len !
      L0 0= if -1 else q35m-pos0-v @ L0 + 1- then q35r-last-pos !
      cur nxt B i prof-rec-block-inner
    then
    cur nxt to cur to nxt
  loop

  last? if
    pt0 to t0
    cur B 1- d * 4 * +  q35m-x  d 4 *  move
    t0 p-copy-us p-copy-n pt+
    pt0 to t0
    q35m-final-norm
    t0 p-norm-fin-us p-norm-fin-n pt+
  then

  B 0 ?do
    ids i cells + @  q35m-toks L0 i + cells + !
  loop
  L0 B + q35m-len-v !
  L0 B + q35-kv-len-v !
  L0 B + q35r-len !
  pos0 B + 1- q35r-last-pos !
  1 q35m-valid ! ;

: prof-prefill ( ids n logits bcfg -- )
  { ids n logits bcfg | off bsz t0 t-all }
  prof-reset
  pt0 to t-all
  bcfg n min dup q35m-ensure-batch arch-last-eff-batch !
  0 to off
  begin off n < while
    n off - bcfg min to bsz
    bsz 1 = if
      ids off cells + @ q35m-core
    else
      ids off cells +  bsz  off bsz + n =  prof-chunk-core
    then
    off bsz + to off
  repeat
  pt0 to t0
  logits q35m-logits
  t0 p-lmhead-us p-lmhead-n pt+
  utime drop t-all - p-total-us ! ;

: sum-measured-us ( -- n )
  p-embed-us @
  p-q8-quant-us @ + p-q8-gemm-us @ +
  p-bf16-prep-us @ + p-bf16-gemm-us @ +
  p-f16-gemm-us @ + p-f32-gemm-us @ +
  p-norm-dm-us @ + p-norm-qk-us @ + p-norm-ssm-us @ + p-norm-fin-us @ +
  p-silu-ffn-us @ + p-silu-gdn-us @ + p-sigmul-us @ + p-vecadd-us @ +
  p-ssm-gate-us @ + p-ssm-conv-us @ + p-ssm-split-us @ + p-ssm-exp-us @ + p-ssm-delta-us @ +
  p-attn-us @ + p-rope-us @ + p-copy-us @ + p-kvwrite-us @ +
  p-lmhead-us @ + ;

: report-prof ( na nu -- )
  { na nu }
  sum-measured-us { msum }
  ." PROF_RESULT label=" na nu type
  ."  total_us=" p-total-us @ .
  ."  measured_sum_us=" msum .
  ."  unaccounted_us=" p-total-us @ msum - .
  ."  pool_calls=" p-pool-calls @ . cr
  ."   embed_us=" p-embed-us @ . ."  embed_n=" p-embed-n @ . cr
  ."   q8_quant_us=" p-q8-quant-us @ . ."  q8_quant_n=" p-q8-quant-n @ . cr
  ."   q8_gemm_us=" p-q8-gemm-us @ . ."  q8_gemm_n=" p-q8-gemm-n @ . cr
  ."   bf16_prep_us=" p-bf16-prep-us @ . ."  bf16_prep_n=" p-bf16-prep-n @ . cr
  ."   bf16_gemm_us=" p-bf16-gemm-us @ . ."  bf16_gemm_n=" p-bf16-gemm-n @ . cr
  ."   f16_gemm_us=" p-f16-gemm-us @ . ."  f16_gemm_n=" p-f16-gemm-n @ . cr
  ."   f32_gemm_us=" p-f32-gemm-us @ . ."  f32_gemm_n=" p-f32-gemm-n @ . cr
  ."   norm_dm_us=" p-norm-dm-us @ . ."  norm_dm_n=" p-norm-dm-n @ . cr
  ."   norm_qk_us=" p-norm-qk-us @ . ."  norm_qk_n=" p-norm-qk-n @ . cr
  ."   norm_ssm_us=" p-norm-ssm-us @ . ."  norm_ssm_n=" p-norm-ssm-n @ . cr
  ."   norm_fin_us=" p-norm-fin-us @ . ."  norm_fin_n=" p-norm-fin-n @ . cr
  ."   silu_ffn_us=" p-silu-ffn-us @ . ."  silu_ffn_n=" p-silu-ffn-n @ . cr
  ."   silu_gdn_us=" p-silu-gdn-us @ . ."  silu_gdn_n=" p-silu-gdn-n @ . cr
  ."   sigmul_us=" p-sigmul-us @ . ."  sigmul_n=" p-sigmul-n @ . cr
  ."   vecadd_us=" p-vecadd-us @ . ."  vecadd_n=" p-vecadd-n @ . cr
  ."   ssm_gate_us=" p-ssm-gate-us @ . ."  ssm_gate_n=" p-ssm-gate-n @ . cr
  ."   ssm_conv_us=" p-ssm-conv-us @ . ."  ssm_conv_n=" p-ssm-conv-n @ . cr
  ."   ssm_split_us=" p-ssm-split-us @ . ."  ssm_split_n=" p-ssm-split-n @ . cr
  ."   ssm_exp_us=" p-ssm-exp-us @ . ."  ssm_exp_n=" p-ssm-exp-n @ . cr
  ."   ssm_delta_us=" p-ssm-delta-us @ . ."  ssm_delta_n=" p-ssm-delta-n @ . cr
  ."   attn_us=" p-attn-us @ . ."  attn_n=" p-attn-n @ . cr
  ."   rope_us=" p-rope-us @ . ."  rope_n=" p-rope-n @ . cr
  ."   copy_us=" p-copy-us @ . ."  copy_n=" p-copy-n @ . cr
  ."   kvwrite_us=" p-kvwrite-us @ . ."  kvwrite_n=" p-kvwrite-n @ . cr
  ."   lmhead_us=" p-lmhead-us @ . ."  lmhead_n=" p-lmhead-n @ . cr flushout ;

\ ---------------------------------------------------------------------------
\ Part A: Qwen3.5-0.8B real model execution (uninstrumented vs instrumented)
\ ---------------------------------------------------------------------------
Create tok-card 1024 cells allot  Variable n-card
s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
tok-card 1024 fb-tokenize n-card !

\ Build ~512-tok synthetic card prompt by repeating the user scenario cleanly (aligned to B=8 -> 512 toks)
Create tok-long 1024 cells allot  Variable n-long
s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns. Include exact fuel counts for the north hut, reserve kerosene drums, barometer drift notes from the last three synoptic hours, winch cable inspection items, and radio schedule windows for both base camp and the lower relay.<|im_end|>\n<|im_start|>user\nAlso summarize the backup generator load table, frost-clearing rope anchor points, emergency ration tins in locker three, spare thermistor probes, copper grounding clamps, sled runner wax inventory, and cold-weather checklist for the night watch crew.<|im_end|>\n<|im_start|>user\nConfirm the morning barometer calibration offset, snow stake depth markers along the east ridge, emergency flare count, battery bank voltage floor before cutoff, and shift rotation times for all four observers through tomorrow noon.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
tok-long 1024 fb-tokenize n-long !
n-card @ 8 / 8 * constant n-card-b8
n-long @ 8 / 8 * constant n-long-b8

q35m-logits-bytes allocate throw constant logits-ref
q35m-logits-bytes allocate throw constant logits-prof

: bytes-diff ( a b n -- d ) { a b n } 0 { d } n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

: run-08b-suite ( ids n na nu -- )
  { ids n na nu | t0 dt }
  \ Uninstrumented warm-up + 3 measured runs
  fb-reset ids n logits-ref q35m-prefill
  3 0 ?do
    fb-reset
    pt0 to t0
    ids n logits-ref q35m-prefill
    utime drop t0 - to dt
    ." UNINST_RUN label=" na nu type ."  rep=" i . ."  toks=" n . ."  prefill_us=" dt . cr flushout
  loop
  \ Instrumented 3 runs + parity check against logits-ref
  3 0 ?do
    fb-reset
    ids n logits-prof B08B prof-prefill
    logits-ref logits-prof q35m-logits-bytes bytes-diff { dbad }
    ." PROF_PARITY label=" na nu type ."  rep=" i . ."  bytes_differ=" dbad . cr flushout
    dbad 0= s" profiler logits parity" check
    na nu report-prof
  loop ;

." INIT_08B card_toks=" n-card @ . ."  card_b8=" n-card-b8 .
."  long_toks=" n-long @ . ."  long_b8=" n-long-b8 . cr flushout

\ 1. Incumbent GEMM on 0.8B
NW08B forthbrain-parallel-on
tok-card n-card-b8 s" 08b_card_incumbent" run-08b-suite
tok-long n-long-b8 s" 08b_long_incumbent" run-08b-suite

\ 2. R002 GEMM on 0.8B
NW08B forthbrain-parallel-r002-gemm
tok-card n-card-b8 s" 08b_card_r002" run-08b-suite

\ 3. Empty-task pool sync probe at nw=8 and nw=10
: bench-pool-sync ( nw -- )
  { nw | t0 dt }
  nw forthbrain-parallel-on
  pool-dispatch-empty
  5 0 ?do
    pt0 to t0
    200 0 ?do pool-dispatch-empty loop
    utime drop t0 - to dt
    ." POOL_SYNC nw=" nw . ."  rep=" i . ."  calls=200  total_us=" dt . ."  per_call_us=" dt 200 / . cr flushout
  loop ;
8 bench-pool-sync
10 bench-pool-sync

fb-close

\ ---------------------------------------------------------------------------
\ Part B: Exact 27B synthetic-buffer residual op measurements (nw=10, B=8)
\ ---------------------------------------------------------------------------
\ 27B architecture (from GGUF header):
\   48 GDN layers, 16 FullAttn layers
\   d=5120, ff=17408, nh=24, nkv=4, hd=256, n_rot=64
\   nv=48, nk=16, sk=128, conv_dim=10240, kernel=4, value_dim=6144
10 forthbrain-parallel-on

5120  constant D27
17408 constant FF27
24    constant NH27
4     constant NKV27
256   constant HD27
64    constant NROT27
48    constant NV27
16    constant NK27
128   constant SK27
10240 constant CD27
4     constant KK27
6144  constant VD27
8     constant B27

\ Small synthetic buffers matching exact 27B per-layer footprint (few MB total)
CD27 B27 * 4 * allocate throw constant b27-qkv
CD27 KK27 1- * 4 * allocate throw constant b27-hist
CD27 4 * allocate throw constant b27-conv
CD27 KK27 1- * 4 * allocate throw constant b27-newhist
CD27 KK27 * 4 * allocate throw constant b27-cw
NV27 SK27 * SK27 * 4 * allocate throw constant b27-state
2048 4 * allocate throw constant b27-q
2048 4 * allocate throw constant b27-k
VD27 4 * allocate throw constant b27-v
NV27 8 * allocate throw constant b27-decay
NV27 4 * allocate throw constant b27-beta
NV27 4 * allocate throw constant b27-alpha
NV27 4 * allocate throw constant b27-dtb
NV27 4 * allocate throw constant b27-a
NV27 4 * allocate throw constant b27-g
VD27 4 * allocate throw constant b27-attn
VD27 4 * allocate throw constant b27-z
VD27 4 * allocate throw constant b27-gated
VD27 4 * allocate throw constant b27-normw
NH27 HD27 * 4 * allocate throw constant b27-fq
NKV27 HD27 * 4 * allocate throw constant b27-fk
NH27 HD27 * 4 * allocate throw constant b27-fattn
NH27 HD27 * 4 * allocate throw constant b27-fgate
NH27 HD27 * 4 * allocate throw constant b27-fgated
512 NKV27 * HD27 * 4 * allocate throw constant b27-kvk
512 NKV27 * HD27 * 4 * allocate throw constant b27-kvv
512 4 * allocate throw constant b27-scores
D27 B27 * 4 * allocate throw constant b27-a1
D27 B27 * 4 * allocate throw constant b27-a2
D27 B27 * 4 * allocate throw constant b27-a3
FF27 B27 * 4 * allocate throw constant b27-f1
FF27 B27 * 4 * allocate throw constant b27-f2
FF27 B27 * 4 * allocate throw constant b27-f3

: fill-synth-f32 ( addr n -- )
  { a n }
  n 0 ?do i 17 mod 8 - s>f 0.0625e f* a i 4 * + sf! loop ;

b27-qkv   CD27 B27 * fill-synth-f32
b27-hist  CD27 3 * fill-synth-f32
b27-cw    CD27 4 * fill-synth-f32
b27-state NV27 SK27 * SK27 * fill-synth-f32
b27-q     2048 fill-synth-f32
b27-k     2048 fill-synth-f32
b27-v     VD27 fill-synth-f32
b27-beta  NV27 fill-synth-f32
b27-alpha NV27 fill-synth-f32
b27-dtb   NV27 fill-synth-f32
b27-a     NV27 fill-synth-f32
b27-normw VD27 fill-synth-f32
b27-z     VD27 fill-synth-f32
b27-fq    NH27 HD27 * fill-synth-f32
b27-fk    NKV27 HD27 * fill-synth-f32
b27-fgate NH27 HD27 * fill-synth-f32
b27-kvk   512 NKV27 * HD27 * fill-synth-f32
b27-kvv   512 NKV27 * HD27 * fill-synth-f32
b27-a1    D27 B27 * fill-synth-f32
b27-a2    D27 B27 * fill-synth-f32
b27-f1    FF27 B27 * fill-synth-f32
b27-f2    FF27 B27 * fill-synth-f32
: init-b27-decay ( -- ) NV27 0 ?do 0.95e b27-decay i 8 * + df! loop ;
init-b27-decay

\ Measure per-op 27B costs (for a single B=8 batch unless noted)
: bench27-ssm-conv ( -- ) { | t0 dt }
  \ 8 tokens * 1 call/tok = 8 calls per GDN layer-batch
  b27-qkv b27-hist b27-conv b27-newhist b27-cw CD27 KK27 op-ssm-conv
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      b27-qkv i CD27 * 4 * + b27-hist b27-conv b27-newhist b27-cw CD27 KK27 op-ssm-conv
      b27-newhist b27-hist CD27 3 * 4 * move
    loop
    utime drop t0 - to dt
    ." S27B op=ssm_conv_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-ssm-delta ( -- ) { | t0 dt }
  b27-state b27-q b27-k b27-v b27-decay b27-beta b27-attn NV27 NK27 SK27 op-ssm-delta
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      b27-state b27-q b27-k b27-v b27-decay b27-beta b27-attn NV27 NK27 SK27 op-ssm-delta
    loop
    utime drop t0 - to dt
    ." S27B op=ssm_delta_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-ssm-gate-exp ( -- ) { | t0 dt }
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      b27-beta NV27 ssm-sigmoid-f32
      b27-alpha b27-dtb b27-a b27-g NV27 ssm-gate-f32
      NV27 0 ?do b27-g i 4 * + sf@ fexp b27-decay i 8 * + df! loop
    loop
    utime drop t0 - to dt
    ." S27B op=ssm_gate_exp_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-ssm-split-l2 ( -- ) { | t0 dt }
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      b27-conv b27-q 2048 4 * move
      b27-conv 2048 4 * + b27-k 2048 4 * move
      b27-conv 4096 4 * + b27-v VD27 4 * move
      NK27 0 ?do b27-q i SK27 * 4 * + SK27 1e-6 ssm-l2-f32 loop
      NK27 0 ?do b27-k i SK27 * 4 * + SK27 1e-6 ssm-l2-f32 loop
    loop
    utime drop t0 - to dt
    ." S27B op=ssm_split_l2_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-silu-gdn ( -- ) { | t0 dt }
  5 0 ?do
    pt0 to t0
    B27 0 ?do b27-z b27-attn b27-gated VD27 op-silu-mul loop
    utime drop t0 - to dt
    ." S27B op=silu_gdn_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-sigmoid-mul ( -- ) { | t0 dt }
  5 0 ?do
    pt0 to t0
    B27 0 ?do b27-fattn b27-fgate b27-fgated NH27 HD27 * op-sigmoid-mul loop
    utime drop t0 - to dt
    ." S27B op=sigmoid_mul_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-rope ( -- ) { | t0 dt }
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      b27-fq NH27 HD27 i NROT27 q35-rope-neox
      b27-fk NKV27 HD27 i NROT27 q35-rope-neox
    loop
    utime drop t0 - to dt
    ." S27B op=rope_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-attn-at-len ( nvalid -- ) { nv | t0 dt }
  b27-fq b27-kvk b27-kvv b27-fattn nv 1- NH27 NKV27 HD27 b27-scores op-attn-cached
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      b27-fq b27-kvk b27-kvv b27-fattn nv i + 1- NH27 NKV27 HD27 b27-scores op-attn-cached
    loop
    utime drop t0 - to dt
    ." S27B op=attn_cached_b8_L" nv . ."  rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-rmsnorm-all ( -- ) { | t0 dt }
  5 0 ?do
    pt0 to t0
    B27 0 ?do b27-a1 b27-normw b27-a3 D27 1e-6 op-rmsnorm loop
    utime drop t0 - to dt
    ." S27B op=rmsnorm_d5120_b8 rep=" i . ."  us=" dt . cr flushout
  loop
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      NH27 0 ?do b27-fq i HD27 * 4 * + b27-normw b27-fq i HD27 * 4 * + HD27 1e-6 op-rmsnorm loop
      NKV27 0 ?do b27-fk i HD27 * 4 * + b27-normw b27-fk i HD27 * 4 * + HD27 1e-6 op-rmsnorm loop
    loop
    utime drop t0 - to dt
    ." S27B op=rmsnorm_qk_b8 rep=" i . ."  us=" dt . cr flushout
  loop
  5 0 ?do
    pt0 to t0
    B27 0 ?do
      NV27 0 ?do b27-attn i SK27 * 4 * + b27-normw b27-gated i SK27 * 4 * + SK27 1e-6 op-rmsnorm loop
    loop
    utime drop t0 - to dt
    ." S27B op=rmsnorm_ssm_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

: bench27-elem-rest ( -- ) { | t0 dt }
  5 0 ?do
    pt0 to t0
    B27 0 ?do b27-f1 b27-f2 b27-f3 FF27 op-silu-mul loop
    utime drop t0 - to dt
    ." S27B op=silu_ffn_b8 rep=" i . ."  us=" dt . cr flushout
  loop
  5 0 ?do
    pt0 to t0
    B27 0 ?do b27-a1 b27-a2 b27-a3 D27 vec-add-f32 loop
    utime drop t0 - to dt
    ." S27B op=vecadd_d5120_b8 rep=" i . ."  us=" dt . cr flushout
  loop ;

bench27-ssm-conv
bench27-ssm-delta
bench27-ssm-gate-exp
bench27-ssm-split-l2
bench27-silu-gdn
bench27-sigmoid-mul
bench27-rope
100 bench27-attn-at-len
256 bench27-attn-at-len
500 bench27-attn-at-len
bench27-rmsnorm-all
bench27-elem-rest

." PROF_ALL_DONE" cr flushout bye
