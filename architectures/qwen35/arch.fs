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

: qwen35-arch-vocab ( -- n ) q35m-vocab ;
: qwen35-arch-context ( -- n ) q35m-context ;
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
