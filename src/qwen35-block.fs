\ FORTHBrain Experiment 009E — qwen35 conventional full-attention transformer block.
\
\ Scope: the full-attention (non-recurrent) blocks of the qwen35 hybrid architecture,
\ executed with persistent FP32 KV state. Gated delta-net recurrent blocks are NOT
\ implemented here (Experiment 009F).
\
\ Verified against pinned llama.cpp fe14cad5 `src/models/qwen35.cpp`:
\   attn_norm = RMSNorm(x, attn_norm.weight)
\   QG        = attn_q.weight[2*n_head*head_dim, d_model] * attn_norm
\   per head h: Q[h] = QG[2*h*hd .. +hd], gate[h] = QG[2*h*hd+hd .. +hd]
\   Q         = RMSNorm(Q, attn_q_norm.weight) per head
\   K         = RMSNorm(attn_k.weight * attn_norm, attn_k_norm.weight) per head
\   V         = attn_v.weight * attn_norm
\   Q,K      <- text-only M-RoPE, which for a single position axis is NEOX RoPE
\               over the first `n_rot` dimensions of every head
\   attn      = causal GQA, scale 1/sqrt(head_dim)
\   gated     = attn * sigmoid(gate)
\   residual  = x + attn_output.weight * gated
\   post      = RMSNorm(residual, post_attention_norm.weight)
\   ffn       = ffn_down.weight * (silu(ffn_gate.weight*post) * (ffn_up.weight*post))
\   out       = residual + ffn
\
\ Quantization boundary: Q8_0 weights use the same activation quantization and
\ integer block dot as GGML (op-quant-q8_0 + op-matvec-q8_0); F16/BF16/F32 weights
\ read mapped bytes directly. All reduction accumulation is IEEE binary64 on the
\ Gforth FP stack with binary32 storage.
\
\ Interface:
\   q35-init            ( -- )             validate metadata and full-attention tensors
\   q35-alloc           ( max-seq -- )     allocate KV state + block scratch
\   q35-free            ( -- )
\   q35-block-token     ( inp out pos blk -- )  one full-attention block, one token
\   q35-kv-reset        ( -- )
\   q35-kv-len / q35-kv-cap / q35-kv-valid? / q35-kv-mem-bytes
\   q35-kv-k-ptr        ( blk slot -- addr )
\   q35-kv-v-ptr        ( blk slot -- addr )
\   q35-kv-pos          ( slot -- pos )
\
\ Replaceable boundaries (standard DEFER):
\   op-matvec-f16, op-matvec-bf16, op-matvec-f32   ( W x y M K -- )
\   q35-attn-gate-hook  ( addr n -- )   in-place activation intervention point
\   q35-ffn-act-hook    ( addr n -- )   in-place activation intervention point

require dot-product.fs
require nn-ops.fs
require quantize.fs
require f16.fs
require bf16.fs
require batch-ops.fs
require batch-config.fs
require attn-cached.fs
[defined] brain-open? [IF] [ELSE] require brain.fs [THEN]

\ --- Intervention / observation hooks (default: no-op) ---
Defer q35-attn-gate-hook ( addr n -- )
Defer q35-ffn-act-hook   ( addr n -- )
' 2drop is q35-attn-gate-hook
' 2drop is q35-ffn-act-hook

\ --- Optional projection command-grouping hooks (R003.D.1; default: no-op) ---
\ Forth backends may bind these to batch independent projections and/or overlap
\ GPU execution with independent CPU projections.  CPU backends leave them noop.
Defer op-proj-group-begin  ( -- )
Defer op-proj-group-commit ( -- )
Defer op-proj-group-wait   ( -- )
Defer op-proj-group-abort  ( -- )
' noop is op-proj-group-begin
' noop is op-proj-group-commit
' noop is op-proj-group-wait
' noop is op-proj-group-abort

\ ---------------------------------------------------------------------------
\ Metadata and tensor validation
\ ---------------------------------------------------------------------------
Variable q35-inited      0 q35-inited !
Variable q35-ready       0 q35-ready !
Variable q35-n-layer     0 q35-n-layer !      \ executable text-trunk layers
Variable q35-n-layer-all 0 q35-n-layer-all !  \ block_count, including MTP
Variable q35-n-nextn     0 q35-n-nextn !      \ trailing auxiliary MTP blocks
Variable q35-d-model     0 q35-d-model !
Variable q35-d-ff        0 q35-d-ff !
Variable q35-n-head      0 q35-n-head !
Variable q35-n-kv        0 q35-n-kv !
Variable q35-hd           0 q35-hd !
Variable q35-n-rot        0 q35-n-rot !
Variable q35-full-interval 0 q35-full-interval !
Variable q35-n-full       0 q35-n-full !
Variable q35-bound-map    0 q35-bound-map !
Variable q35-bound-gen    0 q35-bound-gen !
FVariable q35-eps
FVariable q35-rope-base
Create q35-sections 4 cells allot

: q35-meta-u32 ( c-addr u -- n )
  brain-kv-find dup 0< if drop s" q35: missing uint32 metadata" exception throw
  then brain-kv-u32 ;

: q35-meta-f32 ( c-addr u -- ) ( F: -- r )
  brain-kv-find dup 0< if drop s" q35: missing float metadata" exception throw
  then brain-kv-f32 ;

: q35-meta-u32-or ( c-addr u default -- n )
  { na nu dflt }
  na nu brain-kv-find dup 0< if drop dflt exit then
  brain-kv-u32 ;

: q35-string= ( a u b v -- flag )
  { a u b v } u v = if a u b v compare 0= else false then ;

Create q35-name-buf 128 allot
Variable q35-na 0 q35-na !
Variable q35-nu 0 q35-nu !

\ Compose "blk.<blk>.<suffix>" into q35-name-buf.
: q35-name ( blk c-addr u -- c-addr u )
  { blk sa su }
  s" blk." q35-name-buf swap move
  blk s>d <# #s #> q35-nu ! q35-na !
  q35-na @ q35-name-buf 4 + q35-nu @ move
  [char] . q35-name-buf 4 q35-nu @ + + c!
  sa q35-name-buf 5 q35-nu @ + + su move
  q35-name-buf 5 q35-nu @ + su + ;

: q35-tensor-present? ( blk c-addr u -- flag )
  q35-name brain-tensor-find 0>= ;

\ Return the tensor id for "blk.<blk>.<suffix>" (throws when absent).
: q35-tid ( blk c-addr u -- tid )
  { blk sa su | na nu }
  blk sa su q35-name to nu to na
  na nu brain-tensor-find
  dup 0< if drop s" q35: required tensor missing: " na nu type cr
    s" q35: required tensor missing" exception throw
  then ;

: ?q35-dim ( tid dim expect name-a name-u -- )
  { tid dim expect na nu }
  tid dim brain-tensor-ne expect <> if
    s" q35: unexpected tensor shape: " na nu type cr
    s" q35: tensor shape mismatch" exception throw
  then ;

: ?q35-type ( tid name-a name-u -- )
  { tid na nu }
  tid brain-tensor-type
  dup 0 = over 1 = or over 8 = or over 30 = or
  if drop exit then
  drop s" q35: unsupported tensor type: " na nu type cr
  s" q35: tensor type mismatch" exception throw ;

: q35-layers-all ( -- n ) q35-n-layer-all @ ;
: q35-nextn-layers ( -- n ) q35-n-nextn @ ;

\ Full-attention schedule is defined over the executable text trunk only.
: q35-full? ( blk -- flag )
  { b } b 1+ q35-full-interval @ mod 0= ;

: q35-slot ( blk -- slot )
  q35-full-interval @ / ;

\ Pre-resolved per-layer tensor ID cache (eliminates per-token string formatting
\ and linear GGUF directory scans in the hot block path; zero heap allocation).
128 constant Q35-MAX-CACHED-LAYERS
11  constant Q35-FTID-STRIDE
Create q35-ftids Q35-MAX-CACHED-LAYERS Q35-FTID-STRIDE * cells allot
Variable q35-ftids-gen -1 q35-ftids-gen !

: q35-ftid! ( tid blk field -- )
  { tid blk field }
  blk 0>= blk Q35-MAX-CACHED-LAYERS < and if
    tid q35-ftids blk Q35-FTID-STRIDE * field + cells + !
  then ;

: q35-ftid ( blk field c-addr u -- tid )
  { blk field sa su }
  blk 0>= blk Q35-MAX-CACHED-LAYERS < and
  q35-ftids-gen @ brain-gen-id @ = and if
    q35-ftids blk Q35-FTID-STRIDE * field + cells + @
  else
    blk sa su q35-tid
  then ;

: q35-check-full-block ( blk -- )
  { blk }
  q35-d-model @ { d }
  q35-d-ff @    { ff }
  q35-n-head @  { nh }
  q35-n-kv @    { nkv }
  q35-hd @      { hd }
  blk s" attn_norm.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: attn_norm shape" exception throw then
  dup brain-tensor-type 0 <> if drop s" q35: attn_norm must be F32" exception throw then
  blk 0 q35-ftid!
  blk s" post_attention_norm.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: post_attention_norm shape" exception throw then
  dup brain-tensor-type 0 <> if drop s" q35: post_attention_norm must be F32" exception throw then
  blk 1 q35-ftid!
  blk s" attn_q.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: attn_q K" exception throw then
  dup 1 brain-tensor-ne 2 nh * hd * <> if drop s" q35: attn_q M" exception throw then
  dup brain-tensor-type case
    1 of endof  8 of endof  30 of endof  0 of endof
    dup s" q35: attn_q type" exception throw
  endcase blk 2 q35-ftid!
  blk s" attn_k.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: attn_k K" exception throw then
  dup 1 brain-tensor-ne nkv hd * <> if drop s" q35: attn_k M" exception throw then
  dup brain-tensor-type case
    1 of endof  8 of endof  30 of endof  0 of endof
    dup s" q35: attn_k type" exception throw
  endcase blk 3 q35-ftid!
  blk s" attn_v.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: attn_v K" exception throw then
  dup 1 brain-tensor-ne nkv hd * <> if drop s" q35: attn_v M" exception throw then
  dup brain-tensor-type case
    1 of endof  8 of endof  30 of endof  0 of endof
    dup s" q35: attn_v type" exception throw
  endcase blk 4 q35-ftid!
  blk s" attn_output.weight" q35-tid
  dup 0 brain-tensor-ne nh hd * <> if drop s" q35: attn_output K" exception throw then
  dup 1 brain-tensor-ne d <> if drop s" q35: attn_output M" exception throw then
  dup brain-tensor-type case
    1 of endof  8 of endof  30 of endof  0 of endof
    dup s" q35: attn_output type" exception throw
  endcase blk 5 q35-ftid!
  blk s" attn_q_norm.weight" q35-tid
  dup 0 brain-tensor-ne hd <> if drop s" q35: attn_q_norm shape" exception throw then
  dup brain-tensor-type 0 <> if drop s" q35: attn_q_norm must be F32" exception throw then
  blk 6 q35-ftid!
  blk s" attn_k_norm.weight" q35-tid
  dup 0 brain-tensor-ne hd <> if drop s" q35: attn_k_norm shape" exception throw then
  dup brain-tensor-type 0 <> if drop s" q35: attn_k_norm must be F32" exception throw then
  blk 7 q35-ftid!
  blk s" ffn_gate.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: ffn_gate K" exception throw then
  dup 1 brain-tensor-ne ff <> if drop s" q35: ffn_gate M" exception throw then
  dup brain-tensor-type case
    1 of endof  8 of endof  30 of endof  0 of endof
    dup s" q35: ffn_gate type" exception throw
  endcase blk 8 q35-ftid!
  blk s" ffn_up.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: ffn_up K" exception throw then
  dup 1 brain-tensor-ne ff <> if drop s" q35: ffn_up M" exception throw then
  dup brain-tensor-type case
    1 of endof  8 of endof  30 of endof  0 of endof
    dup s" q35: ffn_up type" exception throw
  endcase blk 9 q35-ftid!
  blk s" ffn_down.weight" q35-tid
  dup 0 brain-tensor-ne ff <> if drop s" q35: ffn_down K" exception throw then
  dup 1 brain-tensor-ne d <> if drop s" q35: ffn_down M" exception throw then
  dup brain-tensor-type case
    1 of endof  8 of endof  30 of endof  0 of endof
    dup s" q35: ffn_down type" exception throw
  endcase blk 10 q35-ftid! ;

: q35-mtp-type-ok? ( type -- flag )
  dup 0 = over 1 = or over 8 = or over 30 = or nip ;

\ The trailing NextN/MTP block is dense full attention plus auxiliary tensors.
\ Validate its actual form; never infer its existence by subtracting one.
: q35-check-mtp-block ( blk -- )
  { blk }
  q35-d-model @ { d }
  blk q35-check-full-block
  blk s" nextn.eh_proj.weight" q35-tid
  dup 0 brain-tensor-ne 2 d * <> if drop s" q35: nextn.eh_proj K" exception throw then
  dup 1 brain-tensor-ne d <> if drop s" q35: nextn.eh_proj M" exception throw then
  dup brain-tensor-type q35-mtp-type-ok? 0= if
    drop s" q35: nextn.eh_proj type" exception throw
  then drop
  blk s" nextn.enorm.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: nextn.enorm shape" exception throw then
  dup brain-tensor-type 0 <> if drop s" q35: nextn.enorm must be F32" exception throw then drop
  blk s" nextn.hnorm.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: nextn.hnorm shape" exception throw then
  dup brain-tensor-type 0 <> if drop s" q35: nextn.hnorm must be F32" exception throw then drop
  blk s" nextn.shared_head_norm.weight" q35-tid
  dup 0 brain-tensor-ne d <> if drop s" q35: nextn.shared_head_norm shape" exception throw then
  dup brain-tensor-type 0 <> if drop s" q35: nextn.shared_head_norm must be F32" exception throw then drop ;

\ A NextN marker outside the declared trailing range is inconsistent metadata.
: q35-check-nextn-placement ( -- )
  { | trunk all nxt }
  q35-n-layer @ to trunk
  q35-n-layer-all @ to all
  q35-n-nextn @ to nxt
  all 0 ?do
    i s" nextn.eh_proj.weight" q35-tensor-present?
    if
      i trunk >= 0= if
        s" q35: NextN tensors appear inside the text trunk" exception throw
      then
      i all nxt - < if
        s" q35: NextN tensor count exceeds declared nextn_predict_layers" exception throw
      then
    else
      i trunk >= if
        s" q35: declared MTP block lacks nextn.eh_proj.weight" exception throw
      then
    then
  loop ;

: q35-init ( -- )
  ?brain-open
  q35-ready @ if s" q35: free the current q35 state first" exception throw then
  s" general.architecture" brain-kv-find dup 0< if drop s" q35: missing general.architecture" exception throw then
  brain-kv-str s" qwen35" q35-string= 0= if s" q35: architecture is not qwen35" exception throw then

  s" qwen35.block_count" q35-meta-u32 q35-n-layer-all !
  s" qwen35.nextn_predict_layers" 0 q35-meta-u32-or q35-n-nextn !
  s" qwen35.embedding_length" q35-meta-u32 q35-d-model !
  s" qwen35.feed_forward_length" q35-meta-u32 q35-d-ff !
  s" qwen35.attention.head_count" q35-meta-u32 q35-n-head !
  s" qwen35.attention.head_count_kv" q35-meta-u32 q35-n-kv !
  s" qwen35.attention.key_length" q35-meta-u32 q35-hd !
  s" qwen35.attention.value_length" q35-meta-u32
  q35-hd @ <> if s" q35: value_length != key_length" exception throw then
  s" qwen35.rope.dimension_count" q35-meta-u32 q35-n-rot !
  s" qwen35.attention.layer_norm_rms_epsilon" q35-meta-f32 q35-eps f!
  s" qwen35.rope.freq_base" q35-meta-f32 q35-rope-base f!
  q35-n-layer-all @ 0<= q35-d-model @ 0<= or q35-d-ff @ 0<= or if
    s" q35: invalid model dimensions" exception throw
  then
  q35-n-nextn @ 0< if s" q35: negative nextn_predict_layers" exception throw then
  q35-n-nextn @ q35-n-layer-all @ >= if
    s" q35: nextn_predict_layers leaves no text-trunk layers" exception throw
  then
  q35-n-layer-all @ q35-n-nextn @ - q35-n-layer !
  q35-check-nextn-placement
  q35-n-nextn @ 0> if
    q35-n-layer-all @ q35-n-layer @ ?do i q35-check-mtp-block loop
  then

  \ Text-only M-RoPE sections: all position axes carry the same text position, so
  \ the four section sizes must cover exactly n_rot/2 frequencies.
  s" qwen35.rope.dimension_sections" brain-kv-find dup 0< if drop
    s" q35: missing rope.dimension_sections" exception throw
  then
  dup brain-kv-arr-type GGUF-T-INT32 <> if drop s" q35: rope sections must be int32" exception throw then
  dup brain-kv-arr-len 4 <> if drop s" q35: rope sections must have 4 entries" exception throw then
  { si }
  si 0 brain-kv-arr-i32 q35-sections !
  si 1 brain-kv-arr-i32 q35-sections cell+ !
  si 2 brain-kv-arr-i32 q35-sections 2 cells + !
  si 3 brain-kv-arr-i32 q35-sections 3 cells + !
  q35-sections @ q35-sections cell+ @ + q35-sections 2 cells + @ + q35-sections 3 cells + @ +
  q35-n-rot @ 2/ <> if s" q35: rope section sum does not match rope.dimension_count/2" exception throw then

  s" qwen35.full_attention_interval" q35-meta-u32 q35-full-interval !
  q35-full-interval @ 0= if s" q35: full_attention_interval is zero" exception throw then
  q35-n-layer @ q35-full-interval @ mod 0<> if
    s" q35: block count is not a multiple of full_attention_interval" exception throw
  then
  q35-n-head @ q35-n-kv @ mod 0<> if s" q35: head_count not divisible by head_count_kv" exception throw then
  q35-n-rot @ 0= if s" q35: rope.dimension_count is zero" exception throw then
  q35-n-rot @ 1 and 0<> if s" q35: rope.dimension_count must be even" exception throw then
  q35-n-rot @ q35-hd @ > if s" q35: rope.dimension_count exceeds head_dim" exception throw then
  q35-hd @ 1 and 0<> if s" q35: head_dim must be even" exception throw then

  \ Explicit recurrent-layer arrays are not supported: fail closed.
  s" qwen35.attention.recurrent_layers" brain-kv-find dup 0>= if drop
    s" q35: explicit recurrent layer arrays are not implemented" exception throw
  then drop

  0 q35-n-full !
  -1 q35-ftids-gen !
  q35-n-layer @ 0 do
    i q35-full? if i q35-check-full-block 1 q35-n-full +! then
  loop
  brain-gen-id @ q35-ftids-gen !
  1 q35-inited ! ;

\ ---------------------------------------------------------------------------
\ Persistent FP32 KV state (full-attention layers only)
\ ---------------------------------------------------------------------------
Variable q35-kv-cap-v     0 q35-kv-cap-v !
Variable q35-kv-len-v     0 q35-kv-len-v !
Variable q35-kv-dirty     0 q35-kv-dirty !
Variable q35-last-reset-bytes 0 q35-last-reset-bytes !
Variable q35-kv-valid     0 q35-kv-valid !
Variable q35-kv-dim       0 q35-kv-dim !
Variable q35-kv-mem       0 q35-kv-mem !
Variable q35-save-len     0 q35-save-len !
Variable q35-prof-on      0 q35-prof-on !
Variable q35-prof-norm-us  0 q35-prof-norm-us !
Variable q35-prof-proj-us  0 q35-prof-proj-us !
Variable q35-prof-rope-us  0 q35-prof-rope-us !
Variable q35-prof-attn-us  0 q35-prof-attn-us !
Variable q35-prof-gate-us  0 q35-prof-gate-us !
Variable q35-prof-ffn-us   0 q35-prof-ffn-us !
Variable q35-prof-kv-us    0 q35-prof-kv-us !
Variable q35-prof-elem-us  0 q35-prof-elem-us !
Variable q35-prof-quant-us 0 q35-prof-quant-us !

0 Value q35-k-base   \ [n_full, cap, n_kv*head_dim] F32
0 Value q35-v-base
0 Value q35-pos-base \ [cap] cells: absolute position per stored slot
0 Value q35-scores   \ [cap] F32

\ Block scratch
0 Value q35-b-xnorm
0 Value q35-b-qg
0 Value q35-b-q
0 Value q35-b-gate
0 Value q35-b-k
0 Value q35-b-v
0 Value q35-b-attn
0 Value q35-b-gated
0 Value q35-b-attnout
0 Value q35-b-res
0 Value q35-b-post
0 Value q35-b-up
0 Value q35-b-ffngate
0 Value q35-b-swiglu
0 Value q35-b-down
0 Value q35-b-q8
Variable q35-b-q8-len 0 q35-b-q8-len !
0 Value q35-b-bf16            \ prepared BF16-activation scratch (mode B only)
0 Value q35-gemv-q8-scratch   \ shared Q8_0 activation scratch for q35-gemv
0 Value q35-gemv-bf16-scratch \ shared BF16-activation scratch for q35-gemv

\ Shared model-level batch workspace pointers (lazily allocated by q35m when B > 1;
\ 0 bytes allocated at B = 1 so single-token scratch accounting is unchanged).
Variable q35b-cap       0 q35b-cap !
Variable q35b-bytes     0 q35b-bytes !
0 Value q35b-xa
0 Value q35b-xb
0 Value q35b-norm
0 Value q35b-res
0 Value q35b-bufa
0 Value q35b-bufb
0 Value q35b-bufc
0 Value q35b-beta
0 Value q35b-alpha
0 Value q35b-q8
0 Value q35b-bf16
0 Value q35-gemm-q8-scratch
0 Value q35-gemm-bf16-scratch

: q35-prof-reset ( -- )
  0 q35-prof-norm-us !  0 q35-prof-proj-us !  0 q35-prof-rope-us !
  0 q35-prof-attn-us !  0 q35-prof-gate-us !  0 q35-prof-ffn-us !
  0 q35-prof-kv-us !    0 q35-prof-elem-us !  0 q35-prof-quant-us ! ;

: q35-t0 ( -- u ) q35-prof-on @ if utime drop else 0 then ;
: q35-t+ ( t0 var -- ) q35-prof-on @ if utime drop rot - swap +! else 2drop then ;

Create q35-sig 13 cells allot

: q35-snapshot ( -- )
  brain-map-addr @          q35-sig 0 cells + !
  action-of op-rmsnorm      q35-sig 1 cells + !
  action-of op-silu-mul     q35-sig 2 cells + !
  action-of op-attn-cached  q35-sig 3 cells + !
  action-of op-matvec-q8_0  q35-sig 4 cells + !
  action-of op-matvec-f16   q35-sig 5 cells + !
  action-of op-matvec-bf16  q35-sig 6 cells + !
  action-of q35-ffn-act-hook q35-sig 7 cells + !
  action-of op-bf16-prepare q35-sig 8 cells + !
  action-of op-sigmoid-mul  q35-sig 9 cells + !
  action-of op-vec-add      q35-sig 10 cells + !
  action-of op-proj-group-begin q35-sig 11 cells + !
  op-backend-exec-id        q35-sig 12 cells + ! ;

: q35-sig-matches? ( -- flag )
  brain-map-addr @          q35-sig 0 cells + @ <> if false exit then
  action-of op-rmsnorm      q35-sig 1 cells + @ <> if false exit then
  action-of op-silu-mul     q35-sig 2 cells + @ <> if false exit then
  action-of op-attn-cached  q35-sig 3 cells + @ <> if false exit then
  action-of op-matvec-q8_0  q35-sig 4 cells + @ <> if false exit then
  action-of op-matvec-f16   q35-sig 5 cells + @ <> if false exit then
  action-of op-matvec-bf16  q35-sig 6 cells + @ <> if false exit then
  action-of q35-ffn-act-hook q35-sig 7 cells + @ <> if false exit then
  action-of op-bf16-prepare q35-sig 8 cells + @ <> if false exit then
  action-of op-sigmoid-mul  q35-sig 9 cells + @ <> if false exit then
  action-of op-vec-add      q35-sig 10 cells + @ <> if false exit then
  action-of op-proj-group-begin q35-sig 11 cells + @ <> if false exit then
  op-backend-exec-id        q35-sig 12 cells + @ <> if false exit then
  true ;

: q35-kv-valid? ( -- flag )
  q35-kv-valid @ 0<> q35-sig-matches? and op-backend-state-ok? and ;

: ?q35-ready ( -- )
  ?brain-open
  q35-ready @ 0= if s" q35: call q35-alloc before executing a block" exception throw then
  q35-bound-map @ brain-map-addr @ <> q35-bound-gen @ brain-gen-id @ <> or if
    s" q35: Brain instance changed; re-allocate q35 state" exception throw
  then ;

: ?q35-kv-valid ( -- )
  ?q35-ready
  q35-kv-valid? 0= if s" q35: persistent state is invalid; call q35-kv-reset" exception throw then ;

: q35-kv-cap ( -- n ) q35-kv-cap-v @ ;
: q35-kv-len ( -- n ) q35-kv-len-v @ ;
: q35-kv-dirty-slots ( -- n ) q35-kv-dirty @ ;
: q35-kv-reset-bytes ( -- n ) q35-last-reset-bytes @ ;
: q35-kv-mem-bytes ( -- n ) q35-kv-mem @ ;
: q35-kv-dim-size ( -- n ) q35-kv-dim @ ;
: q35-kv-pos ( slot -- n ) q35-pos-base swap cells + @ ;

\ Activation scratch needed by the reference-compatible BF16 contract.  Mode A
\ allocates nothing here, preserving the historical 009I.2A scratch accounting
\ exactly; mode B adds the prepared-activation vector once per block.
: q35-bf16-act-bytes ( -- n ) q35-d-model @ q35-d-ff @ max 4 * ;
: q35-bf16-scratch-bytes ( -- n )
  q35-b-bf16 0<> if q35-bf16-act-bytes else 0 then ;

\ Full-attention block scratch, excluding the KV/position state and the
\ attention score buffer already counted by q35-kv-mem-bytes. Valid after
\ q35-alloc (q35-b-q8-len is set there).
: q35-scratch-bytes ( -- n )
  q35-d-model @ 4 *
  q35-n-head @ q35-hd @ * 2 * 4 * +
  q35-n-head @ q35-hd @ * 4 * 4 * +
  q35-n-kv @ q35-hd @ * 4 * 2 * +
  q35-d-model @ 4 * 4 * +
  q35-d-ff @ 4 * 3 * +
  q35-b-q8-len @ +
  q35-bf16-scratch-bytes + ;

1 cell 8 * 1- lshift 1- constant Q35-MAX-CELL
: q35-checked+ ( a b -- c )
  { a b }
  a 0< b 0< or if s" q35: allocation size overflow" exception throw then
  a b + dup a < if s" q35: allocation size overflow" exception throw then ;
: q35-checked* ( a b -- c )
  { a b }
  a 0< b 0< or if s" q35: allocation size overflow" exception throw then
  b 0= if 0 exit then
  a Q35-MAX-CELL b / > if s" q35: allocation size overflow" exception throw then
  a b * ;

: q35-kv-layer-bytes ( -- n )
  q35-kv-cap-v @ q35-kv-dim @ q35-checked* 4 q35-checked* ;
: q35-kv-offset ( blk slot -- off )
  { blk slot } blk q35-slot q35-kv-layer-bytes * slot q35-kv-dim @ * 4 * + ;
: q35-kv-k-ptr ( blk slot -- addr ) q35-kv-offset q35-k-base + ;
: q35-kv-v-ptr ( blk slot -- addr ) q35-kv-offset q35-v-base + ;

\ Reset only populated/dirty KV slots [0, max(q35-kv-dirty, q35-kv-len-v)),
\ avoiding multi-gigabyte full-capacity memsets at large context capacities.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: q35-kv-reset ( -- )
  q35-ready @ 0= if s" q35: q35-kv-reset before q35-alloc" exception throw then
  q35-kv-dirty @ q35-kv-len-v @ max q35-kv-cap-v @ min { nclear | slot-bytes tot-bytes }
  0 q35-kv-len-v !
  0 to tot-bytes
  nclear 0> if
    nclear q35-kv-dim @ * 4 * to slot-bytes
    q35-n-full @ 0 ?do
      q35-k-base i q35-kv-layer-bytes * + slot-bytes 0 fill
      q35-v-base i q35-kv-layer-bytes * + slot-bytes 0 fill
    loop
    q35-pos-base nclear cells 0 fill
    q35-n-full @ slot-bytes * 2 * nclear cells + to tot-bytes
  then
  tot-bytes q35-last-reset-bytes !
  0 q35-kv-dirty !
  ['] op-kv-state-reset catch drop
  q35-snapshot
  1 q35-kv-valid ! ;

: q35-kv-invalidate ( -- ) 0 q35-kv-valid ! ;

: q35-q8-scratch-bytes ( max-dim -- n )
  dup 0<= if s" q35: Q8 scratch dimension must be positive" exception throw then
  31 + 5 rshift 34 * ;

: q35-cell-grab ( n -- addr ) allocate throw ;

: q35-free-one ( addr -- ) ?dup if free throw then ;

: q35-free ( -- )
  q35-b-xnorm q35-free-one   0 to q35-b-xnorm
  q35-b-qg q35-free-one      0 to q35-b-qg
  q35-b-q q35-free-one       0 to q35-b-q
  q35-b-gate q35-free-one    0 to q35-b-gate
  q35-b-k q35-free-one       0 to q35-b-k
  q35-b-v q35-free-one       0 to q35-b-v
  q35-b-attn q35-free-one    0 to q35-b-attn
  q35-b-gated q35-free-one   0 to q35-b-gated
  q35-b-attnout q35-free-one 0 to q35-b-attnout
  q35-b-res q35-free-one     0 to q35-b-res
  q35-b-post q35-free-one    0 to q35-b-post
  q35-b-up q35-free-one      0 to q35-b-up
  q35-b-ffngate q35-free-one 0 to q35-b-ffngate
  q35-b-swiglu q35-free-one  0 to q35-b-swiglu
  q35-b-down q35-free-one    0 to q35-b-down
  q35-b-q8 q35-free-one      0 to q35-b-q8
  q35-b-bf16 q35-free-one    0 to q35-b-bf16
  0 to q35-gemv-q8-scratch
  0 to q35-gemv-bf16-scratch
  q35-k-base q35-free-one    0 to q35-k-base
  q35-v-base q35-free-one    0 to q35-v-base
  q35-pos-base q35-free-one  0 to q35-pos-base
  q35-scores q35-free-one    0 to q35-scores
  0 q35-kv-mem !
  0 q35-kv-len-v !
  0 q35-kv-dirty !
  0 q35-last-reset-bytes !
  0 q35-kv-valid !
  0 q35-ready ! ;

: q35-alloc-inner ( max-seq -- )
  { cap | kv-half }
  q35-inited @ 0= if s" q35: call q35-init before q35-alloc" exception throw then
  q35-ready @ if q35-free then
  cap 0 <= if s" q35: max-seq must be positive" exception throw then
  q35-n-kv @ q35-hd @ * q35-kv-dim !
  cap q35-kv-cap-v !
  q35-n-full @ q35-kv-layer-bytes q35-checked* to kv-half
  kv-half 2 q35-checked* cap cells q35-checked+ cap 4 q35-checked* q35-checked+ q35-kv-mem !
  kv-half q35-cell-grab to q35-k-base
  kv-half q35-cell-grab to q35-v-base
  cap cells q35-cell-grab to q35-pos-base
  cap 4 q35-checked* q35-cell-grab to q35-scores
  q35-d-model @ 4 * q35-cell-grab to q35-b-xnorm
  q35-n-head @ q35-hd @ * 2 * 4 * q35-cell-grab to q35-b-qg
  q35-n-head @ q35-hd @ * 4 * q35-cell-grab to q35-b-q
  q35-n-head @ q35-hd @ * 4 * q35-cell-grab to q35-b-gate
  q35-n-kv @ q35-hd @ * 4 * q35-cell-grab to q35-b-k
  q35-n-kv @ q35-hd @ * 4 * q35-cell-grab to q35-b-v
  q35-n-head @ q35-hd @ * 4 * q35-cell-grab to q35-b-attn
  q35-n-head @ q35-hd @ * 4 * q35-cell-grab to q35-b-gated
  q35-d-model @ 4 * q35-cell-grab to q35-b-attnout
  q35-d-model @ 4 * q35-cell-grab to q35-b-res
  q35-d-model @ 4 * q35-cell-grab to q35-b-post
  q35-d-ff @ 4 * q35-cell-grab to q35-b-up
  q35-d-ff @ 4 * q35-cell-grab to q35-b-ffngate
  q35-d-ff @ 4 * q35-cell-grab to q35-b-swiglu
  q35-d-model @ 4 * q35-cell-grab to q35-b-down
  q35-d-model @ q35-d-ff @ max q35-q8-scratch-bytes q35-b-q8-len !
  q35-b-q8-len @ q35-cell-grab to q35-b-q8
  q35-b-q8 to q35-gemv-q8-scratch
  bf16-act-reference? if
    q35-bf16-act-bytes q35-cell-grab to q35-b-bf16
  then
  q35-b-bf16 to q35-gemv-bf16-scratch
  brain-map-addr @ q35-bound-map !
  brain-gen-id @ q35-bound-gen !
  0 q35-kv-len-v !
  0 q35-kv-dirty !
  0 q35-last-reset-bytes !
  1 q35-ready !
  q35-kv-reset ;

: q35-alloc ( max-seq -- )
  ['] q35-alloc-inner catch ?dup if
    nip q35-free throw
  then ;

\ ---------------------------------------------------------------------------
\ Numerical helpers
\ ---------------------------------------------------------------------------
\ Lazy allocation keeps mode A's historical allocation accounting unchanged.
\ Mode B allocates the prepared-activation vector once per block state.
: q35-ensure-bf16-scratch ( -- )
  bf16-act-reference? 0= if exit then
  q35-gemv-bf16-scratch 0<> if exit then
  q35-bf16-act-bytes q35-cell-grab to q35-b-bf16
  q35-b-bf16 to q35-gemv-bf16-scratch ;

: q35-gemv ( tid x y -- )
  { tid x y }
  tid 0 brain-tensor-ne { K }
  tid 1 brain-tensor-ne { M }
  tid brain-tensor-type case
    0  of tid brain-tensor-data drop x y M K op-matvec-f32  endof
    1  of tid brain-tensor-data drop x y M K op-matvec-f16  endof
    30 of
      tid brain-tensor-data drop
      x q35-gemv-bf16-scratch K op-bf16-prepare
      y M K op-matvec-bf16
    endof
    8  of
      x q35-gemv-q8-scratch K op-quant-q8_0
      tid brain-tensor-data drop  q35-gemv-q8-scratch y M K op-matvec-q8_0
    endof
    dup s" q35-gemv: unsupported weight type" exception throw
  endcase ;

\ Shared-activation preparation for consecutive projections within a block that
\ consume the exact same immutable activation vector `x` and width `K`.
Variable q35-prep-q8-ok   0 q35-prep-q8-ok !
Variable q35-prep-bf16-ok 0 q35-prep-bf16-ok !
Variable q35-prep-bf16-x  0 q35-prep-bf16-x !

: q35-prep-reset ( -- )
  0 q35-prep-q8-ok !
  0 q35-prep-bf16-ok ! ;

: q35-gemv-shared ( tid x y -- )
  { tid x y }
  tid 0 brain-tensor-ne { K }
  tid 1 brain-tensor-ne { M }
  tid brain-tensor-type case
    0  of tid brain-tensor-data drop x y M K op-matvec-f32  endof
    1  of tid brain-tensor-data drop x y M K op-matvec-f16  endof
    30 of
      tid brain-tensor-data drop
      q35-prep-bf16-ok @ 0= if
        x q35-gemv-bf16-scratch K op-bf16-prepare q35-prep-bf16-x !
        1 q35-prep-bf16-ok !
      then
      q35-prep-bf16-x @ y M K op-matvec-bf16
    endof
    8  of
      q35-prep-q8-ok @ 0= if
        x q35-gemv-q8-scratch K op-quant-q8_0
        1 q35-prep-q8-ok !
      then
      tid brain-tensor-data drop  q35-gemv-q8-scratch y M K op-matvec-q8_0
    endof
    dup s" q35-gemv: unsupported weight type" exception throw
  endcase ;

\ Batched projection helpers (B tokens simultaneously, sharing weight reads)
Variable q35-bprep-q8-ok   0 q35-bprep-q8-ok !
Variable q35-bprep-bf16-ok 0 q35-bprep-bf16-ok !
Variable q35-bprep-bf16-x  0 q35-bprep-bf16-x !

: q35-bprep-reset ( -- )
  0 q35-bprep-q8-ok !
  0 q35-bprep-bf16-ok ! ;

: q35-gemm ( tid X Y B -- )
  { tid X Y B }
  tid 0 brain-tensor-ne { K }
  tid 1 brain-tensor-ne { M }
  tid brain-tensor-type case
    0  of tid brain-tensor-data drop X Y B M K op-matmul-f32 endof
    1  of tid brain-tensor-data drop X Y B M K op-matmul-f16 endof
    30 of
      tid brain-tensor-data drop
      X q35-gemm-bf16-scratch B K op-bf16-prepare-batch
      Y B M K op-matmul-bf16
    endof
    8  of
      X q35-gemm-q8-scratch B K op-quant-q8_0-batch
      tid brain-tensor-data drop q35-gemm-q8-scratch Y B M K op-matmul-q8_0
    endof
    dup s" q35-gemm: unsupported weight type" exception throw
  endcase ;

: q35-gemm-shared ( tid X Y B -- )
  { tid X Y B }
  tid 0 brain-tensor-ne { K }
  tid 1 brain-tensor-ne { M }
  tid brain-tensor-type case
    0  of tid brain-tensor-data drop X Y B M K op-matmul-f32 endof
    1  of tid brain-tensor-data drop X Y B M K op-matmul-f16 endof
    30 of
      tid brain-tensor-data drop
      q35-bprep-bf16-ok @ 0= if
        X q35-gemm-bf16-scratch B K op-bf16-prepare-batch q35-bprep-bf16-x !
        1 q35-bprep-bf16-ok !
      then
      q35-bprep-bf16-x @ Y B M K op-matmul-bf16
    endof
    8  of
      q35-bprep-q8-ok @ 0= if
        X q35-gemm-q8-scratch B K op-quant-q8_0-batch
        1 q35-bprep-q8-ok !
      then
      tid brain-tensor-data drop q35-gemm-q8-scratch Y B M K op-matmul-q8_0
    endof
    dup s" q35-gemm: unsupported weight type" exception throw
  endcase ;

: q35-copy ( src dst n -- ) 4 * move ;

\ Text-only M-RoPE reduces to NEOX RoPE over the first n_rot dimensions.
: q35-rope-neox ( vec nh hd pos n-rot -- )
  { vec nh hd pos nrot }
  nrot 2/ { half }
  hd 4 * { hdbytes }
  half 0 ?do
    i { kk }
    pos s>f q35-rope-base f@ -2e kk s>f f* nrot s>f f/ f** f*  ( F: theta )
    fsincos { F: s F: c }
    nh 0 ?do
      vec i hdbytes * + kk 4 * + { p }
      p sf@ { F: x0 }
      p half 4 * + sf@ { F: x1 }
      x0 c f* x1 s f* f- p sf!
      x0 s f* x1 c f* f+ p half 4 * + sf!
    loop
  loop ;

: q35-sigmoid-mul ( x gate dst n -- ) op-sigmoid-mul ;

: q35-nvalid ( pos -- n )
  { p }
  q35-kv-len-v @ { lim }
  lim 0 ?do
    q35-pos-base i cells + @ p > if i unloop exit then
  loop
  lim ;

\ ---------------------------------------------------------------------------
\ Full-attention block, one token
\ ---------------------------------------------------------------------------
Variable q35-cur-blk  -1 q35-cur-blk !
Variable q35-cur-pos  -1 q35-cur-pos !

: q35-write-kv ( blk pos -- )
  { blk pos }
  q35-kv-len-v @ { slot }
  slot q35-kv-cap-v @ >= if s" q35: KV capacity exhausted" exception throw then
  slot 0> if
    q35-pos-base slot 1- cells + @ pos >= if
      s" q35: KV positions must increase strictly" exception throw
    then
  else
    pos 0< if s" q35: negative KV position" exception throw then
  then
  q35-b-k  blk slot q35-kv-k-ptr  q35-kv-dim @ 4 * move
  q35-b-v  blk slot q35-kv-v-ptr  q35-kv-dim @ 4 * move
  pos q35-pos-base slot cells + !
  slot 1+ q35-kv-dirty @ max q35-kv-dirty !
  slot 1+ q35-kv-len-v ! ;

: q35-require-full ( blk -- )
  dup q35-n-layer @ >= if
    s" q35: block is outside the executable text trunk" exception throw
  then
  q35-full? 0= if s" q35: block is not a full-attention block" exception throw then ;

: q35-require-positions ( nvalid -- )
  0= if s" q35: no valid cached positions" exception throw then ;

: q35-block-inner ( inp out pos blk -- )
  { inp out pos blk }
  blk q35-require-full
  inp out pos blk op-full-attn-block if exit then
  pos q35-cur-pos !
  blk q35-cur-blk !
  q35-d-model @ { d }
  q35-d-ff @ { ff }
  q35-n-head @ { nh }
  q35-n-kv @ { nkv }
  q35-hd @ { hd }
  \ Keep the locals frame small: Gforth's catch/throw can corrupt the
  \ exception value when a word with a large locals frame throws.
  { | t nw-ptr }

  q35-t0 to t
  inp q35-b-xnorm q35-b-qg q35-b-k q35-b-v 0 1 blk pos true op-layer-pre if
    t q35-prof-proj-us q35-t+

    \ split per head: [q(hd), gate(hd)] interleaved
    nh 0 ?do
      q35-b-qg  i 2 * hd * 4 * +  q35-b-q  i hd * 4 * +  hd q35-copy
      q35-b-qg  i 2 * hd * 4 * + hd 4 * +  q35-b-gate  i hd * 4 * +  hd q35-copy
    loop

    \ per-head Q RMSNorm
    blk 6 s" attn_q_norm.weight" q35-ftid brain-tensor-data drop to nw-ptr
    nh 0 ?do
      q35-b-q i hd * 4 * +
      nw-ptr
      q35-b-q i hd * 4 * +
      hd q35-eps f@ op-rmsnorm
    loop

    blk 7 s" attn_k_norm.weight" q35-ftid brain-tensor-data drop to nw-ptr
    nkv 0 ?do
      q35-b-k i hd * 4 * +
      nw-ptr
      q35-b-k i hd * 4 * +
      hd q35-eps f@ op-rmsnorm
    loop

    q35-t0 to t
    q35-b-q  nh  hd pos q35-n-rot @ q35-rope-neox
    q35-b-k  nkv hd pos q35-n-rot @ q35-rope-neox
    t q35-prof-rope-us q35-t+
  else
  inp blk 0 s" attn_norm.weight" q35-ftid brain-tensor-data drop
  q35-b-xnorm d q35-eps f@ op-rmsnorm
  t q35-prof-norm-us q35-t+

  \ Q/K/V projections: when Q or K is Q8_0 (e.g. blk.7/11/19), group Q/K/V
  \ into one command buffer.  When Q/K are CPU F16 and V is Q8_0 (blk.3/15/23),
  \ enqueue+commit V first so GPU runs concurrently with CPU Q, split, Q norm,
  \ K, K norm, and Q/K RoPE, then wait before KV write.
  q35-t0 to t
  q35-prep-reset
  blk 2 s" attn_q.weight" q35-ftid brain-tensor-type dup 8 = swap 30 = op-proj-group-bf16? and or
  blk 3 s" attn_k.weight" q35-ftid brain-tensor-type dup 8 = swap 30 = op-proj-group-bf16? and or or if
    op-proj-group-begin
    blk 2 s" attn_q.weight" q35-ftid q35-b-xnorm q35-b-qg q35-gemv-shared
    blk 3 s" attn_k.weight" q35-ftid q35-b-xnorm q35-b-k q35-gemv-shared
    blk 4 s" attn_v.weight" q35-ftid q35-b-xnorm q35-b-v q35-gemv-shared
    op-proj-group-commit
    op-proj-group-wait
    t q35-prof-proj-us q35-t+

    \ split per head: [q(hd), gate(hd)] interleaved
    nh 0 ?do
      q35-b-qg  i 2 * hd * 4 * +  q35-b-q  i hd * 4 * +  hd q35-copy
      q35-b-qg  i 2 * hd * 4 * + hd 4 * +  q35-b-gate  i hd * 4 * +  hd q35-copy
    loop

    \ per-head Q RMSNorm
    blk 6 s" attn_q_norm.weight" q35-ftid brain-tensor-data drop to nw-ptr
    nh 0 ?do
      q35-b-q i hd * 4 * +
      nw-ptr
      q35-b-q i hd * 4 * +
      hd q35-eps f@ op-rmsnorm
    loop

    blk 7 s" attn_k_norm.weight" q35-ftid brain-tensor-data drop to nw-ptr
    nkv 0 ?do
      q35-b-k i hd * 4 * +
      nw-ptr
      q35-b-k i hd * 4 * +
      hd q35-eps f@ op-rmsnorm
    loop

    q35-t0 to t
    q35-b-q  nh  hd pos q35-n-rot @ q35-rope-neox
    q35-b-k  nkv hd pos q35-n-rot @ q35-rope-neox
    t q35-prof-rope-us q35-t+
  else
    op-proj-group-begin
    blk 4 s" attn_v.weight" q35-ftid q35-b-xnorm q35-b-v q35-gemv-shared
    op-proj-group-commit
    blk 2 s" attn_q.weight" q35-ftid q35-b-xnorm q35-b-qg q35-gemv-shared
    blk 3 s" attn_k.weight" q35-ftid q35-b-xnorm q35-b-k q35-gemv-shared
    t q35-prof-proj-us q35-t+

    \ split per head: [q(hd), gate(hd)] interleaved
    nh 0 ?do
      q35-b-qg  i 2 * hd * 4 * +  q35-b-q  i hd * 4 * +  hd q35-copy
      q35-b-qg  i 2 * hd * 4 * + hd 4 * +  q35-b-gate  i hd * 4 * +  hd q35-copy
    loop

    \ per-head Q RMSNorm
    blk 6 s" attn_q_norm.weight" q35-ftid brain-tensor-data drop to nw-ptr
    nh 0 ?do
      q35-b-q i hd * 4 * +
      nw-ptr
      q35-b-q i hd * 4 * +
      hd q35-eps f@ op-rmsnorm
    loop

    blk 7 s" attn_k_norm.weight" q35-ftid brain-tensor-data drop to nw-ptr
    nkv 0 ?do
      q35-b-k i hd * 4 * +
      nw-ptr
      q35-b-k i hd * 4 * +
      hd q35-eps f@ op-rmsnorm
    loop

    q35-t0 to t
    q35-b-q  nh  hd pos q35-n-rot @ q35-rope-neox
    q35-b-k  nkv hd pos q35-n-rot @ q35-rope-neox
    t q35-prof-rope-us q35-t+
    op-proj-group-wait
  then
  then

  q35-t0 to t
  blk pos q35-write-kv
  t q35-prof-kv-us q35-t+

  q35-t0 to t
  pos q35-nvalid { nvalid }
  nvalid q35-require-positions
  q35-b-q blk 0 q35-kv-k-ptr blk 0 q35-kv-v-ptr
  q35-b-attn nvalid 1- nh nkv hd q35-scores
  op-attn-cached
  t q35-prof-attn-us q35-t+

  q35-t0 to t
  q35-b-attn q35-b-gate q35-b-gated nh hd * q35-sigmoid-mul
  q35-b-gated nh hd * q35-attn-gate-hook
  q35-b-gated inp out 1 blk pos true op-layer-post if
    t q35-prof-ffn-us q35-t+
  else
    blk 5 s" attn_output.weight" q35-ftid q35-b-gated q35-b-attnout q35-gemv
    t q35-prof-proj-us q35-t+

    inp q35-b-attnout q35-b-res d op-vec-add

    q35-b-res
    blk 1 s" post_attention_norm.weight" q35-ftid brain-tensor-data drop
    q35-b-post d q35-eps f@ op-rmsnorm

    q35-t0 to t
    blk 9 s" ffn_up.weight" q35-ftid
    blk 8 s" ffn_gate.weight" q35-ftid
    blk 10 s" ffn_down.weight" q35-ftid
    q35-b-post q35-b-down 1 d ff blk pos op-ffn-chain 0= if
      q35-prep-reset
      op-proj-group-begin
      blk 9 s" ffn_up.weight" q35-ftid q35-b-post q35-b-up q35-gemv-shared
      blk 8 s" ffn_gate.weight" q35-ftid q35-b-post q35-b-ffngate q35-gemv-shared
      op-proj-group-commit
      op-proj-group-wait
      q35-b-ffngate q35-b-up q35-b-swiglu ff op-silu-mul
      q35-b-swiglu ff q35-ffn-act-hook
      blk 10 s" ffn_down.weight" q35-ftid q35-b-swiglu q35-b-down q35-gemv
    then
    t q35-prof-ffn-us q35-t+

    q35-b-res q35-b-down out d op-vec-add
  then ;

: q35-block-token ( inp out pos blk -- )
  ?q35-kv-valid
  q35-ensure-bf16-scratch
  q35-kv-len-v @ q35-save-len !
  ['] q35-block-inner catch ?dup if
    \ Stack: inp out pos blk code. Preserve the exception code.
    >r 2drop 2drop
    ['] op-proj-group-abort catch drop
    ['] op-kv-state-invalidate catch drop
    q35-save-len @ q35-kv-len-v !
    0 q35-kv-valid !
    r> throw
  then ;

\ Sequence helper: run `seq` consecutive tokens of one full-attention block.
: q35-block-seq ( inp out pos0 seq blk -- )
  { inp out pos0 seq blk }
  seq 0 ?do
    inp i q35-d-model @ * 4 * +
    out i q35-d-model @ * 4 * +
    pos0 i +
    blk
    q35-block-token
  loop ;

\ ---------------------------------------------------------------------------
\ Batched full-attention block (`B` causal tokens `[pos0 .. pos0+B-1]`)
\ Shares weight reads across all `B` tokens on attn_q, attn_k, attn_v,
\ attn_output, ffn_up, ffn_gate, and ffn_down while advancing KV slots and
\ causal GQA attention strictly in causal order `t = 0 .. B-1`.
\ ---------------------------------------------------------------------------
Variable q35-fb-d
Variable q35-fb-ff
Variable q35-fb-nh
Variable q35-fb-nkv
Variable q35-fb-hd
Variable q35-fb-qdim
Variable q35-fb-kvdim
Variable q35-fb-qn
Variable q35-fb-kn
Variable q35-fb-an

: q35-block-batch-attn-step ( t pos0 blk -- )
  { t pos0 blk | pos qg-t k-t v-t nvalid }
  pos0 t + to pos
  pos q35-cur-pos !
  q35b-bufa t q35-fb-qdim @ 2 * * 4 * + to qg-t
  q35b-bufb t q35-fb-kvdim @ * 4 * +    to k-t
  q35b-bufb q35b-cap @ q35-fb-kvdim @ * 4 * +  t q35-fb-kvdim @ * 4 * + to v-t

  q35-fb-nh @ 0 ?do
    qg-t i 2 * q35-fb-hd @ * 4 * +                  q35-b-q    i q35-fb-hd @ * 4 * +  q35-fb-hd @ q35-copy
    qg-t i 2 * q35-fb-hd @ * 4 * + q35-fb-hd @ 4 * + q35-b-gate i q35-fb-hd @ * 4 * +  q35-fb-hd @ q35-copy
  loop
  k-t q35-b-k q35-fb-kvdim @ q35-copy
  v-t q35-b-v q35-fb-kvdim @ q35-copy

  q35-fb-nh @ 0 ?do
    q35-b-q i q35-fb-hd @ * 4 * +  q35-fb-qn @  q35-b-q i q35-fb-hd @ * 4 * +
    q35-fb-hd @ q35-eps f@ op-rmsnorm
  loop
  q35-fb-nkv @ 0 ?do
    q35-b-k i q35-fb-hd @ * 4 * +  q35-fb-kn @  q35-b-k i q35-fb-hd @ * 4 * +
    q35-fb-hd @ q35-eps f@ op-rmsnorm
  loop

  q35-b-q q35-fb-nh @  q35-fb-hd @ pos q35-n-rot @ q35-rope-neox
  q35-b-k q35-fb-nkv @ q35-fb-hd @ pos q35-n-rot @ q35-rope-neox

  blk pos q35-write-kv
  pos q35-nvalid to nvalid
  nvalid q35-require-positions
  q35-b-q blk 0 q35-kv-k-ptr blk 0 q35-kv-v-ptr
  q35-b-attn nvalid 1- q35-fb-nh @ q35-fb-nkv @ q35-fb-hd @ q35-scores
  op-attn-cached

  q35-b-attn q35-b-gate
  q35b-bufc t q35-fb-qdim @ * 4 * +
  q35-fb-qdim @ q35-sigmoid-mul ;

: q35-block-batch-inner ( inp out pos0 B blk -- )
  { inp out pos0 B blk }
  blk q35-require-full
  inp out pos0 B blk op-full-attn-batch-block if exit then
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

  \ 1 & 2. Batched input RMSNorm + QG, K, V projections
  q35-t0 { tp }
  inp q35b-norm q35b-bufa q35b-bufb
  q35b-bufb q35b-cap @ q35-fb-kvdim @ * 4 * + 0 B blk pos0 true op-layer-pre if
    tp q35-prof-proj-us q35-t+
  else
  blk 0 s" attn_norm.weight" q35-ftid brain-tensor-data drop q35-fb-an !
  B 0 ?do
    inp       i q35-fb-d @ * 4 * +
    q35-fb-an @
    q35b-norm i q35-fb-d @ * 4 * +
    q35-fb-d @ q35-eps f@ op-rmsnorm
  loop
  tp q35-prof-norm-us q35-t+

  \ 2. Batched QG, K, V projections (single weight sweep per matrix, grouped/overlapped)
  q35-t0 to tp
  q35-bprep-reset
  blk 2 s" attn_q.weight" q35-ftid brain-tensor-type dup 8 = swap 30 = op-proj-group-bf16? and or
  blk 3 s" attn_k.weight" q35-ftid brain-tensor-type dup 8 = swap 30 = op-proj-group-bf16? and or or if
    op-proj-group-begin
    blk 2 s" attn_q.weight" q35-ftid q35b-norm q35b-bufa B q35-gemm-shared
    blk 3 s" attn_k.weight" q35-ftid q35b-norm q35b-bufb B q35-gemm-shared
    blk 4 s" attn_v.weight" q35-ftid q35b-norm
    q35b-bufb q35b-cap @ q35-fb-kvdim @ * 4 * + B q35-gemm-shared
    op-proj-group-commit
    op-proj-group-wait
  else
    op-proj-group-begin
    blk 4 s" attn_v.weight" q35-ftid q35b-norm
    q35b-bufb q35b-cap @ q35-fb-kvdim @ * 4 * + B q35-gemm-shared
    op-proj-group-commit
    blk 2 s" attn_q.weight" q35-ftid q35b-norm q35b-bufa B q35-gemm-shared
    blk 3 s" attn_k.weight" q35-ftid q35b-norm q35b-bufb B q35-gemm-shared
    op-proj-group-wait
  then
  tp q35-prof-proj-us q35-t+
  then

  \ 3. Causal per-token Q/K norm, RoPE, KV write, causal GQA, sigmoid gate -> q35b-bufc
  q35-t0 to tp
  blk 6 s" attn_q_norm.weight" q35-ftid brain-tensor-data drop q35-fb-qn !
  blk 7 s" attn_k_norm.weight" q35-ftid brain-tensor-data drop q35-fb-kn !
  B 0 ?do
    i pos0 blk q35-block-batch-attn-step
  loop
  tp q35-prof-attn-us q35-t+

  \ 4 & 5. Batched attn_output + res1 + post_attn_norm + FFN + final residual -> out
  q35-t0 to tp
  q35b-bufc inp out B blk pos0 true op-layer-post if
    tp q35-prof-ffn-us q35-t+
  else
    blk 5 s" attn_output.weight" q35-ftid q35b-bufc q35b-norm B q35-gemm
    tp q35-prof-proj-us q35-t+
    q35-t0 to tp
    blk 1 s" post_attention_norm.weight" q35-ftid brain-tensor-data drop q35-fb-an !
    inp q35b-norm q35b-res B q35-fb-d @ * op-vec-add
    tp q35-prof-elem-us q35-t+
    q35-t0 to tp
    B 0 ?do
      q35b-res  i q35-fb-d @ * 4 * +
      q35-fb-an @
      q35b-norm i q35-fb-d @ * 4 * +
      q35-fb-d @ q35-eps f@ op-rmsnorm
    loop
    tp q35-prof-norm-us q35-t+

    q35-t0 to tp
    blk 9 s" ffn_up.weight" q35-ftid
    blk 8 s" ffn_gate.weight" q35-ftid
    blk 10 s" ffn_down.weight" q35-ftid
    q35b-norm q35b-norm B q35-fb-d @ q35-fb-ff @ blk pos0 op-ffn-chain 0= if
      q35-bprep-reset
      op-proj-group-begin
      blk 9 s" ffn_up.weight"   q35-ftid q35b-norm q35b-bufa B q35-gemm-shared
      blk 8 s" ffn_gate.weight" q35-ftid q35b-norm q35b-bufb B q35-gemm-shared
      op-proj-group-commit
      op-proj-group-wait
      q35b-bufb q35b-bufa q35b-bufc B q35-fb-ff @ * op-silu-mul
      blk 10 s" ffn_down.weight" q35-ftid q35b-bufc q35b-norm B q35-gemm
    then
    tp q35-prof-ffn-us q35-t+
    q35-t0 to tp
    q35b-res q35b-norm out B q35-fb-d @ * op-vec-add
    tp q35-prof-elem-us q35-t+
  then ;

: q35-block-batch ( inp out pos0 B blk -- )
  ?q35-kv-valid
  q35-kv-len-v @ q35-save-len !
  ['] q35-block-batch-inner catch ?dup if
    >r 2drop 2drop drop
    ['] op-proj-group-abort catch drop
    ['] op-kv-state-invalidate catch drop
    q35-save-len @ q35-kv-len-v !
    0 q35-kv-valid !
    r> throw
  then ;
