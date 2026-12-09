\ FORTHBrain Experiment 009G.2/009G.3 — complete qwen35 text-trunk architecture package.
\
\ Experiments 009E and 009F validated the full-attention and gated delta-net
\ blocks. Experiment 009G.2 composes them into a complete text-trunk pass
\ (embedding -> all trunk layers -> final norm -> vocabulary projection) with
\ whole-model hybrid state in src/qwen35-model.fs.
\
\ 010A: ordinary selection accepts the two independently validated qwen35
\ configurations — the Qwen3.5-0.8B text trunk and the graduated Qwen3.8-27B
\ text trunk (previously experimental-only). Every other qwen35 configuration
\ fails closed. The experimental selector remains as a deprecated engine-level
\ alias that additionally demands the exact recorded 27B profile.

require ../../src/qwen35-model.fs

: qwen35-arch-loaded ( -- ) ;

\ Null-safe u32 metadata read: -1 when the key is absent or not a uint32.
: q35-meta-u32-safe ( c-addr u -- n | -1 )
  { na nu }
  na nu brain-kv-find dup 0< if drop -1 exit then
  dup brain-kv-type GGUF-T-UINT32 <> if drop -1 exit then
  brain-kv-u32 ;
: q35-meta-u32-is? ( c-addr u n -- flag )
  >r q35-meta-u32-safe r> = ;

\ The registry entry is intentionally configuration-scoped. These are the
\ validated 0.8B text-trunk dimensions; a different qwen35 model fails closed.
: qwen35-arch-supported? ( -- flag )
  s" qwen35.block_count" 24 q35-meta-u32-is? 0= if false exit then
  s" qwen35.embedding_length" 1024 q35-meta-u32-is? 0= if false exit then
  s" qwen35.feed_forward_length" 3584 q35-meta-u32-is? 0= if false exit then
  s" qwen35.attention.head_count" 8 q35-meta-u32-is? 0= if false exit then
  s" qwen35.attention.head_count_kv" 2 q35-meta-u32-is? 0= if false exit then
  s" qwen35.full_attention_interval" 4 q35-meta-u32-is? 0= if false exit then
  true ;

\ 010A: configuration identity of the currently visible Brain (pure metadata
\ probe; safe to run against scratch inspection tables). Empty when no
\ validated configuration matches.
: qwen35-arch-config-id ( -- c-addr u )
  ?brain-open
  qwen35-arch-supported? if s" qwen35-0.8b" exit then
  q35m-target-27b-profile? if s" qwen35-27b" exit then
  0 0 ;

\ --- 010A.1: complete structural tensor admission for the 0.8B -------------
\ Pure predicate (no allocation, no state writes; safe against the scratch
\ inspection tables during a pre-flight that must not disturb a loaded
\ model). Mirrors the tensor expectations of q35m-init / q35-check-full-block
\ / q35r-check-block for the validated Qwen3.5-0.8B layout (24 blocks,
\ full attention every 4th, head_dim = qwen35.attention.key_length):
\
\   token_embd.weight  F32/F16/Q8_0/BF16 (1024, vocab)
\   output_norm.weight F32 (1024)
\   output.weight      F32/F16/Q8_0/BF16 (1024, vocab) when present (tied)
\   full-attention block: attn_norm.post_attention_norm F32 (1024),
\     attn_q (1024, 2*nh*hd) attn_k/v (1024, nkv*hd)
\     attn_output (nh*hd, 1024) attn_q_norm / attn_k_norm F32 (hd)
\     ffn_gate/up (1024, 3584) ffn_down (3584, 1024)  {F32,F16,Q8_0,BF16}
\   recurrent block: attn_norm / post_attention_norm F32 (1024)
\     attn_qkv (1024, conv-dim) attn_gate (1024, value-dim)
\     ssm_beta/ssm_alpha (1024, dt_rank) ssm_out (value-dim, 1024)
\     ffn_gate/up (1024, 3584) ffn_down (3584, 1024)
\     ssm_conv1d F32 (kernel, conv-dim) ssm_dt.bias / ssm_a F32 (dt_rank)
\     ssm_norm.weight F32 (state_size)
\
\ The 27B configuration needs nothing here: its configuration probe
\ (q35m-target-27b-profile?) already validates the complete 27B tensor
\ layout, so pre-flight admission for the 27B is unchanged.

1073742083 constant Q35-TY-OK   \ bits {F32=0, F16=1, Q8_0=8, BF16=30}

: qwen35-full-block-ok? ( i hd -- flag )
  { i hd }
  i s" attn_norm.weight" q35-name 1 1 1024 0 fb-tensor-req 0= if false exit then
  i s" post_attention_norm.weight" q35-name 1 1 1024 0 fb-tensor-req 0= if false exit then
  i s" attn_q.weight" q35-name Q35-TY-OK 2 1024 hd 16 * fb-tensor-req 0= if false exit then
  i s" attn_k.weight" q35-name Q35-TY-OK 2 1024 hd 2 * fb-tensor-req 0= if false exit then
  i s" attn_v.weight" q35-name Q35-TY-OK 2 1024 hd 2 * fb-tensor-req 0= if false exit then
  i s" attn_output.weight" q35-name Q35-TY-OK 2 hd 8 * 1024 fb-tensor-req 0= if false exit then
  i s" attn_q_norm.weight" q35-name 1 1 hd 0 fb-tensor-req 0= if false exit then
  i s" attn_k_norm.weight" q35-name 1 1 hd 0 fb-tensor-req 0= if false exit then
  i s" ffn_gate.weight" q35-name Q35-TY-OK 2 1024 3584 fb-tensor-req 0= if false exit then
  i s" ffn_up.weight" q35-name Q35-TY-OK 2 1024 3584 fb-tensor-req 0= if false exit then
  i s" ffn_down.weight" q35-name Q35-TY-OK 2 3584 1024 fb-tensor-req ;

: qwen35-rec-block-ok? ( i sk nv nk kwn -- flag )
  { i sk nv nk kwn | vd kd cd }
  sk nv * to vd
  sk nk * to kd
  kd 2 * vd + to cd
  i s" attn_norm.weight" q35-name 1 1 1024 0 fb-tensor-req 0= if false exit then
  i s" post_attention_norm.weight" q35-name 1 1 1024 0 fb-tensor-req 0= if false exit then
  i s" attn_qkv.weight" q35-name Q35-TY-OK 2 1024 cd fb-tensor-req 0= if false exit then
  i s" attn_gate.weight" q35-name Q35-TY-OK 2 1024 vd fb-tensor-req 0= if false exit then
  i s" ssm_beta.weight" q35-name Q35-TY-OK 2 1024 nv fb-tensor-req 0= if false exit then
  i s" ssm_alpha.weight" q35-name Q35-TY-OK 2 1024 nv fb-tensor-req 0= if false exit then
  i s" ssm_out.weight" q35-name Q35-TY-OK 2 vd 1024 fb-tensor-req 0= if false exit then
  i s" ffn_gate.weight" q35-name Q35-TY-OK 2 1024 3584 fb-tensor-req 0= if false exit then
  i s" ffn_up.weight" q35-name Q35-TY-OK 2 1024 3584 fb-tensor-req 0= if false exit then
  i s" ffn_down.weight" q35-name Q35-TY-OK 2 3584 1024 fb-tensor-req 0= if false exit then
  i s" ssm_conv1d.weight" q35-name 1 2 kwn cd fb-tensor-req 0= if false exit then
  i s" ssm_dt.bias" q35-name 1 1 nv 0 fb-tensor-req 0= if false exit then
  i s" ssm_a" q35-name 1 1 nv 0 fb-tensor-req 0= if false exit then
  i s" ssm_norm.weight" q35-name 1 1 sk 0 fb-tensor-req ;

: qwen35-arch-tensors-ok ( -- flag )
  brain-open? 0= if true exit then
  \ Only the 0.8B needs structural tensor requirements here (see above).
  qwen35-arch-supported? 0= if true exit then
  s" qwen35.attention.key_length" q35-meta-u32-safe { hd }
  s" qwen35.ssm.state_size" q35-meta-u32-safe { sk }
  s" qwen35.ssm.group_count" q35-meta-u32-safe { nk }
  s" qwen35.ssm.time_step_rank" q35-meta-u32-safe { nv }
  s" qwen35.ssm.conv_kernel" q35-meta-u32-safe { kwn }
  hd 0<= sk 0<= nk 0<= nv 0<= kwn 0<= or or or or if
    s" qwen35: missing ssm/head metadata for tensor admission (Qwen3.5-0.8B)" exception throw
  then
  s" token_embd.weight" brain-tensor-find { etid }
  etid 0< if
    ." model loading: required tensor token_embd.weight is missing" cr
    false exit
  then
  etid brain-tensor-ndims 2 <> if
    ." model loading: required tensor token_embd.weight has rank " etid brain-tensor-ndims . ."  (expected 2)" cr
    false exit
  then
  etid brain-tensor-type 1 swap lshift Q35-TY-OK and 0= if
    ." model loading: required tensor token_embd.weight has unsupported format " etid brain-tensor-type . cr
    false exit
  then
  etid 0 brain-tensor-ne 1024 <> if
    ." model loading: required tensor token_embd.weight has dimension " etid 0 brain-tensor-ne . ."  (expected 1024)" cr
    false exit
  then
  etid 1 brain-tensor-ne 0<= if
    ." model loading: required tensor token_embd.weight has no rows" cr
    false exit
  then
  etid 1 brain-tensor-ne { vocab }
  s" output_norm.weight" 1 1 1024 0 fb-tensor-req 0= if false exit then
  s" output.weight" brain-tensor-find dup 0>= if
    drop
    s" output.weight" Q35-TY-OK 2 1024 vocab fb-tensor-req 0= if false exit then
  else
    drop
  then
  24 0 ?do
    i 1+ 4 mod 0= if
      i hd qwen35-full-block-ok? 0= if false unloop exit then
    else
      i sk nv nk kwn qwen35-rec-block-ok? 0= if false unloop exit then
    then
  loop
  true ;

: qwen35-arch-validate ( -- )
  ?brain-open
  qwen35-arch-config-id dup 0= if
    2drop
    s" qwen35: unsupported configuration; supported configurations: Qwen3.5-0.8B (24 layers, width 1024, vocab 248320) and the Qwen3.8-27B text trunk"
    exception throw
  then
  2drop
  q35m-init ;
: qwen35-arch-validate-experimental-27b ( -- )
  q35m-validate-target-27b q35m-init ;
: qwen35-arch-alloc ( max-seq -- ) q35m-alloc ;
: qwen35-arch-free ( -- ) q35m-free ;

32768 constant Q35-MAX-CONTEXT
: qwen35-arch-vocab ( -- n ) q35m-vocab ;
: qwen35-arch-context ( -- n ) q35m-context ;
: qwen35-arch-max-context ( -- n )
  ?brain-open
  s" qwen35.context_length" q35-meta-u32-safe dup 0<= if
    drop Q35-MAX-CONTEXT exit
  then
  Q35-MAX-CONTEXT min ;
: qwen35-arch-layers ( -- n ) q35m-layers ;
: qwen35-arch-width ( -- n ) q35-d-model @ ;
: qwen35-arch-scratch ( -- n ) q35m-scratch-bytes ;
: qwen35-arch-batch-scratch ( -- n ) q35m-batch-scratch-bytes ;

: qwen35-arch-alloc-hybrid ( max-seq -- ) q35m-alloc ;

: qwen35-arch-recurrent-layers ( -- n ) q35r-n-linear @ ;
: qwen35-arch-recurrent-bytes ( -- n ) q35r-mem-bytes ;
: qwen35-arch-recurrent-valid? ( -- f ) q35r-valid? ;
: qwen35-arch-recurrent-reset ( -- ) q35r-reset ;
: qwen35-arch-context-used ( -- n ) q35m-len ;
: qwen35-arch-history ( -- addr len ) q35m-history ;
: qwen35-arch-pos0 ( -- n ) q35m-pos0 ;
: qwen35-arch-context-cap ( -- n ) q35m-cap ;
: qwen35-arch-context-bytes ( -- n ) q35m-state-bytes ;
: qwen35-arch-cache-valid? ( -- f ) q35m-valid? ;
: qwen35-arch-invalidate ( -- ) q35m-invalidate ;
: qwen35-arch-reset ( -- ) q35m-reset ;
: qwen35-arch-rebuild ( logits -- ) q35m-rebuild ;
: qwen35-arch-prefill ( ids n logits -- ) q35m-prefill ;
: qwen35-arch-forward-last ( ids logits pos0 seq -- ) q35m-forward-last ;
: qwen35-arch-step ( tok logits -- ) q35m-step ;

: qwen35-arch-use-precision ( -- ) q35m-use-portable bf16-act-preserve ;

: qwen35-arch-ops-summary ( -- )
  ."  q8=" action-of op-matvec-q8_0 .xt-name
  ."  f16=" action-of op-matvec-f16 .xt-name
  ."  bf16=" action-of op-matvec-bf16 .xt-name
  ."  attn=" action-of op-attn-cached .xt-name ;
: qwen35-arch-ops ( -- ) q35m-ops-info ;
: qwen35-arch-execution-kind ( -- n )
  native-backend-active @ 0= if 0 exit then
  action-of op-matvec-q8_0 ['] gemv-q8_0-q8_0-scalar <> { q8n }
  action-of op-matvec-f16  ['] gemv-f16-f32          <> { f16n }
  q8n f16n and if 2 exit then
  q8n f16n or  if 1 exit then
  0 ;

' qwen35-arch-validate        is arch-validate
' qwen35-arch-validate-experimental-27b is arch-validate-experimental-27b
' qwen35-arch-alloc           is arch-alloc
' qwen35-arch-free            is arch-free
' qwen35-arch-vocab           is arch-model-vocab
' qwen35-arch-context         is arch-model-context
' qwen35-arch-max-context     is arch-max-context
' qwen35-arch-layers          is arch-model-layers
' qwen35-arch-width           is arch-model-width
' qwen35-arch-scratch         is arch-model-scratch-bytes
' qwen35-arch-batch-scratch   is arch-batch-scratch-bytes
' qwen35-arch-context-used    is arch-context-used
' qwen35-arch-history         is arch-context-history
' qwen35-arch-pos0            is arch-context-pos0
' qwen35-arch-context-cap     is arch-context-capacity
' qwen35-arch-context-bytes   is arch-context-bytes
' qwen35-arch-cache-valid?    is arch-cache-valid?
' qwen35-arch-invalidate      is arch-invalidate
' qwen35-arch-reset           is arch-reset
' qwen35-arch-rebuild         is arch-rebuild
' qwen35-arch-prefill         is arch-prefill
' qwen35-arch-forward-last    is arch-forward-last
' qwen35-arch-step            is arch-step
' qwen35-arch-ops             is arch-ops-info
' qwen35-arch-ops-summary     is arch-ops-summary
' qwen35-arch-execution-kind  is arch-execution-kind
' qwen35-arch-use-precision   is arch-use-precision
' q35m-use-reference-compatible is arch-use-reference
' qwen35-arch-config-id       is arch-config-id
' qwen35-arch-tensors-ok      is arch-tensors-ok
