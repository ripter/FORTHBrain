\ FORTHBrain Experiment 009C — SmolLM2/Llama architecture package.
\
\ The existing verified Llama dense-transformer implementation remains in
\ src/model-forward.fs, src/transformer-block.fs, src/kv-cache.fs and
\ src/act-probe.fs. This package is the registration/adapter boundary; it does
\ not duplicate the transformer or numerical kernels.

require ../../src/model-forward.fs
require ../../src/kv-cache.fs
require ../../src/act-probe.fs

: smollm2-arch-loaded ( -- ) ;

\ 010A: configuration identity of the currently visible Brain (pure metadata
\ probe; safe to run against scratch inspection tables). The graduated,
\ validated configuration is the SmolLM2-135M dimension set; any other llama
\ model reports the empty configuration and fails closed in ordinary loading.
: smollm2-meta-u32-is? { na nu exp }
  na nu brain-kv-find dup 0< if drop false exit then
  brain-kv-u32 exp = ;
: smollm2-arch-config-id ( -- c-addr u )
  ?brain-open
  s" llama.block_count" 30 smollm2-meta-u32-is? 0= if 0 0 exit then
  s" llama.embedding_length" 576 smollm2-meta-u32-is? 0= if 0 0 exit then
  s" llama.feed_forward_length" 1536 smollm2-meta-u32-is? 0= if 0 0 exit then
  s" llama.attention.head_count" 9 smollm2-meta-u32-is? 0= if 0 0 exit then
  s" llama.attention.head_count_kv" 3 smollm2-meta-u32-is? 0= if 0 0 exit then
  s" llama.vocab_size" 49152 smollm2-meta-u32-is? 0= if 0 0 exit then
  s" smollm2-135m" ;

\ --- 010A.1: complete structural tensor admission --------------------------
\ Pure predicate (no allocation, no state writes; safe against the scratch
\ inspection tables during a pre-flight that must not disturb a loaded
\ model). Mirrors the tensor expectations of model-alloc / tb-bind-block /
\ transformer-block-forward: the validated SmolLM2-135M layout is
\
\   token_embd.weight  Q8_0 (576, 49152)
\   output_norm.weight F32  (576)
\   output.weight      Q8_0 (576, 49152) when present (tied otherwise)
\   per block (30):
\     attn_norm / ffn_norm            F32 (576)
\     attn_q (576,576) attn_k (576,192) attn_v (576,192)
\     attn_output (576,576) ffn_gate (576,1536) ffn_up (576,1536)
\     ffn_down (1536,576)             Q4_0 or Q4_1

Create sm2-name-buf 64 allot
Variable sm2-name-len 0 sm2-name-len !

: sm2-blk-name ( i a u -- c-addr u )
  { i na nu | da dn }
  s" blk." sm2-name-buf swap move
  4 sm2-name-len !
  i s>d <# #s #> to dn to da
  da sm2-name-buf sm2-name-len @ + dn move
  dn sm2-name-len +!
  [char] . sm2-name-buf sm2-name-len @ + c!
  1 sm2-name-len +!
  na sm2-name-buf sm2-name-len @ + nu move
  nu sm2-name-len +!
  sm2-name-buf sm2-name-len @ ;

1 constant SM2-TY-F32       \ bit 0
12 constant SM2-TY-Q4       \ bits 2|3 (Q4_0 | Q4_1)
256 constant SM2-TY-Q8_0    \ bit 8

: smollm2-block-tensors-ok? ( i -- flag )
  { i }
  i s" attn_norm.weight" sm2-blk-name SM2-TY-F32 1 576 0 fb-tensor-req 0= if false exit then
  i s" ffn_norm.weight" sm2-blk-name SM2-TY-F32 1 576 0 fb-tensor-req 0= if false exit then
  i s" attn_q.weight" sm2-blk-name SM2-TY-Q4 2 576 576 fb-tensor-req 0= if false exit then
  i s" attn_k.weight" sm2-blk-name SM2-TY-Q4 2 576 192 fb-tensor-req 0= if false exit then
  i s" attn_v.weight" sm2-blk-name SM2-TY-Q4 2 576 192 fb-tensor-req 0= if false exit then
  i s" attn_output.weight" sm2-blk-name SM2-TY-Q4 2 576 576 fb-tensor-req 0= if false exit then
  i s" ffn_gate.weight" sm2-blk-name SM2-TY-Q4 2 576 1536 fb-tensor-req 0= if false exit then
  i s" ffn_up.weight" sm2-blk-name SM2-TY-Q4 2 576 1536 fb-tensor-req 0= if false exit then
  i s" ffn_down.weight" sm2-blk-name SM2-TY-Q4 2 1536 576 fb-tensor-req ;

: smollm2-arch-tensors-ok ( -- flag )
  brain-open? 0= if true exit then
  s" token_embd.weight" SM2-TY-Q8_0 2 576 49152 fb-tensor-req 0= if false exit then
  s" output_norm.weight" SM2-TY-F32 1 576 0 fb-tensor-req 0= if false exit then
  \ output.weight is optional (tied to the embedding when absent); when it is
  \ present model-alloc demands the same Q8_0 (576, 49152) contract.
  s" output.weight" brain-tensor-find dup 0>= if
    drop
    s" output.weight" SM2-TY-Q8_0 2 576 49152 fb-tensor-req 0= if false exit then
  else
    drop
  then
  30 0 ?do
    i smollm2-block-tensors-ok? 0= if false unloop exit then
  loop
  true ;

: smollm2-arch-validate ( -- )
  ?brain-open
  s" general.architecture" brain-kv-find dup 0< if
    drop s" smollm2: missing general.architecture" exception throw
  then
  brain-kv-str s" llama" str= 0= if
    s" smollm2: architecture metadata is not llama" exception throw
  then
  smollm2-arch-config-id dup 0= if
    2drop
    s" smollm2: unsupported configuration; only the validated SmolLM2-135M (30 layers, width 576, vocab 49152) is registered"
    exception throw
  then
  2drop ;

: smollm2-arch-alloc ( max-seq -- )
  { n }
  n model-alloc
  n kv-alloc ;

: smollm2-arch-free ( -- )
  kv-ready @ if kv-free then
  m-ready  @ if model-free then ;

4096 constant SMOLLM2-MAX-CONTEXT
: smollm2-arch-vocab ( -- n ) model-vocab-size ;
: smollm2-arch-context ( -- n ) model-ctx-len ;
: smollm2-arch-max-context ( -- n )
  ?brain-open
  s" llama.context_length" brain-kv-find dup 0< if
    drop SMOLLM2-MAX-CONTEXT exit
  then
  brain-kv-u32 SMOLLM2-MAX-CONTEXT min ;
: smollm2-arch-layers ( -- n ) model-n-layer ;
: smollm2-arch-width ( -- n ) model-d-model ;
: smollm2-arch-scratch ( -- n ) model-scratch-bytes ;
: smollm2-arch-context-used ( -- n ) kv-length ;
: smollm2-arch-history ( -- addr len ) kv-history ;
: smollm2-arch-context-cap ( -- n ) kv-capacity ;
: smollm2-arch-context-bytes ( -- n ) kv-mem-bytes ;
: smollm2-arch-cache-valid? ( -- f ) kv-valid? ;
: smollm2-arch-invalidate ( -- ) kv-ready @ if kv-invalidate then ;
: smollm2-arch-reset ( -- ) kv-reset ;
: smollm2-arch-rebuild ( logits -- ) kv-rebuild ;
: smollm2-arch-prefill ( ids n logits -- )
  1 arch-last-eff-batch !
  arch-prefill-batch-cfg @ 1 <= if
    ARCH-BATCH-FB-SEQUENTIAL
  else
    over 1 <= if ARCH-BATCH-FB-SINGLE-TOKEN else ARCH-BATCH-FB-UNSUPPORTED then
  then arch-last-batch-fb !
  model-cached-prefill ;
: smollm2-arch-forward-last ( ids logits pos0 seq -- ) model-forward-last ;
: smollm2-arch-step ( tok logits -- ) model-cached-step ;
: smollm2-arch-ops ( -- )
  s" forthbrain-ops-info" find-name ?dup if name>interpret execute else ." ops-info unavailable" cr then ;
: smollm2-arch-ops-summary ( -- )
  ."  q4=" action-of matvec-q4-q8 .xt-name
  ."  attn=" action-of op-attn-cached .xt-name ;
: smollm2-arch-execution-kind ( -- n )
  native-backend-active @ 0= if 0 exit then
  action-of matvec-q4-q8 >name name>string s" scalar" search nip nip if 0 exit then
  action-of op-attn-cached >name name>string s" neon" search nip nip if 2 else 1 then ;

' smollm2-arch-validate      is arch-validate
' smollm2-arch-alloc         is arch-alloc
' smollm2-arch-free          is arch-free
' smollm2-arch-vocab         is arch-model-vocab
' smollm2-arch-context       is arch-model-context
' smollm2-arch-max-context   is arch-max-context
' smollm2-arch-layers        is arch-model-layers
' smollm2-arch-width         is arch-model-width
' smollm2-arch-scratch       is arch-model-scratch-bytes
' smollm2-arch-context-used  is arch-context-used
' smollm2-arch-history       is arch-context-history
' arch-zero-pos0             is arch-context-pos0
' smollm2-arch-context-cap   is arch-context-capacity
' smollm2-arch-context-bytes is arch-context-bytes
' smollm2-arch-cache-valid?  is arch-cache-valid?
' smollm2-arch-invalidate    is arch-invalidate
' smollm2-arch-reset         is arch-reset
' smollm2-arch-rebuild       is arch-rebuild
' smollm2-arch-prefill       is arch-prefill
' smollm2-arch-forward-last  is arch-forward-last
' smollm2-arch-step          is arch-step
' smollm2-arch-ops           is arch-ops-info
' smollm2-arch-ops-summary   is arch-ops-summary
' smollm2-arch-execution-kind is arch-execution-kind
' smollm2-arch-config-id     is arch-config-id
' smollm2-arch-tensors-ok    is arch-tensors-ok
