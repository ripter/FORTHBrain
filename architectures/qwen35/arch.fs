\ FORTHBrain Experiment 009E — qwen35 architecture package (partial).
\
\ Experiment 009E implemented the conventional full-attention blocks and their
\ persistent FP32 KV state; Experiment 009F added the gated delta-net recurrent
\ blocks and their convolution/recurrent state. The two block types are validated
\ independently, but the complete hybrid forward pass (embedding -> all blocks ->
\ final norm -> vocabulary projection), context rebuild and tokenizer/template
\ selection are Experiment 009G. This package therefore still does NOT support
\ complete generation and remains absent from architectures/catalog.txt, preserving
\ Experiment 009C's rejection contract until 009G lands.
\
\ The block/KV words are exercised directly by Experiment 009E tests, the recurrent
\ words by Experiment 009F tests, and the arch-* contract when this file is loaded
\ explicitly.

require ../../src/qwen35-block.fs
require ../../src/qwen35-recurrent.fs

: qwen35-arch-loaded ( -- ) ;

: qwen35-arch-validate ( -- )
  q35-init
  q35r-init ;

: qwen35-arch-alloc ( max-seq -- )
  q35-alloc ;

: qwen35-arch-free ( -- )
  q35r-ready @ if q35r-free then
  q35-ready @ if q35-free then ;

: qwen35-arch-vocab ( -- n )
  s" tokenizer.ggml.tokens" brain-kv-find dup 0< if
    drop s" qwen35: missing tokenizer.ggml.tokens" exception throw
  then brain-kv-arr-len ;

: qwen35-arch-context ( -- n ) s" qwen35.context_length" brain-kv-find brain-kv-u32 ;
: qwen35-arch-layers ( -- n ) q35-n-layer @ ;
: qwen35-arch-width ( -- n ) q35-d-model @ ;
: qwen35-arch-scratch ( -- n )
  q35-d-model @ 4 * 9 * q35-d-ff @ 4 * 4 * + q35-b-q8-len @ +
  q35r-mem-bytes + ;

\ Hybrid state: full-attention KV plus per-linear-layer convolution/recurrent state.
: qwen35-arch-alloc-hybrid ( max-seq -- )
  { n } n q35-alloc  n q35r-alloc ;

: qwen35-arch-recurrent-layers ( -- n ) q35r-n-linear @ ;
: qwen35-arch-recurrent-bytes ( -- n ) q35r-mem-bytes ;
: qwen35-arch-recurrent-valid? ( -- f ) q35r-valid? ;
: qwen35-arch-recurrent-reset ( -- ) q35r-reset ;
: qwen35-arch-context-used ( -- n ) q35-kv-len ;
: qwen35-arch-history ( -- addr len ) 0 0 ;
: qwen35-arch-context-cap ( -- n ) q35-kv-cap ;
: qwen35-arch-context-bytes ( -- n ) q35-kv-mem-bytes ;
: qwen35-arch-cache-valid? ( -- f ) q35-kv-valid? ;
: qwen35-arch-reset ( -- ) q35-kv-reset ;

: q35-unsupported ( -- )
  s" qwen35: complete generation requires gated delta-net recurrent layers (not implemented)" exception throw ;

: qwen35-arch-rebuild ( logits -- ) drop q35-unsupported ;
: qwen35-arch-prefill ( ids n logits -- ) 2drop drop q35-unsupported ;
: qwen35-arch-forward-last ( ids logits pos0 seq -- ) 2drop 2drop q35-unsupported ;
: qwen35-arch-step ( tok logits -- ) 2drop q35-unsupported ;
: qwen35-arch-execution-kind ( -- n ) 0 ;

\ Bind the 009C architecture contract. Full-architecture selection stays disabled
\ until 009F adds the recurrent layers and the catalog entry.
' qwen35-arch-validate        is arch-validate
' qwen35-arch-alloc           is arch-alloc
' qwen35-arch-free            is arch-free
' qwen35-arch-vocab           is arch-model-vocab
' qwen35-arch-context         is arch-model-context
' qwen35-arch-layers          is arch-model-layers
' qwen35-arch-width           is arch-model-width
' qwen35-arch-scratch         is arch-model-scratch-bytes
' qwen35-arch-context-used    is arch-context-used
' qwen35-arch-history         is arch-context-history
' qwen35-arch-context-cap     is arch-context-capacity
' qwen35-arch-context-bytes   is arch-context-bytes
' qwen35-arch-cache-valid?    is arch-cache-valid?
' qwen35-arch-reset           is arch-reset
' qwen35-arch-rebuild         is arch-rebuild
' qwen35-arch-prefill         is arch-prefill
' qwen35-arch-forward-last    is arch-forward-last
' qwen35-arch-step            is arch-step
' qwen35-arch-execution-kind  is arch-execution-kind
