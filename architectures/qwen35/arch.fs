\ FORTHBrain Experiment 009G.2 — complete qwen35 text-trunk architecture package.
\
\ Experiments 009E and 009F validated the full-attention and gated delta-net
\ blocks. Experiment 009G.2 composes them into a complete text-trunk pass
\ (embedding -> all trunk layers -> final norm -> vocabulary projection) with
\ whole-model hybrid state in src/qwen35-model.fs.
\
\ The package is deliberately NOT listed in architectures/catalog.txt yet:
\ Experiment 009G.3 owns CLI integration and complete-generation lifecycle
\ validation. Explicit loading of `architectures/qwen35/arch.fs` binds the full
\ arch-* contract for embedding/tests without making qwen35 a production-selectable
\ architecture.

require ../../src/qwen35-model.fs

: qwen35-arch-loaded ( -- ) ;

: qwen35-arch-validate ( -- ) q35m-init ;
: qwen35-arch-alloc ( max-seq -- ) q35m-alloc ;
: qwen35-arch-free ( -- ) q35m-free ;

: qwen35-arch-vocab ( -- n ) q35m-vocab ;
: qwen35-arch-context ( -- n ) q35m-context ;
: qwen35-arch-layers ( -- n ) q35m-layers ;
: qwen35-arch-width ( -- n ) q35-d-model @ ;
: qwen35-arch-scratch ( -- n ) q35m-scratch-bytes ;

: qwen35-arch-alloc-hybrid ( max-seq -- ) q35m-alloc ;

: qwen35-arch-recurrent-layers ( -- n ) q35r-n-linear @ ;
: qwen35-arch-recurrent-bytes ( -- n ) q35r-mem-bytes ;
: qwen35-arch-recurrent-valid? ( -- f ) q35r-valid? ;
: qwen35-arch-recurrent-reset ( -- ) q35r-reset ;
: qwen35-arch-context-used ( -- n ) q35m-len ;
: qwen35-arch-history ( -- addr len ) q35m-history ;
: qwen35-arch-context-cap ( -- n ) q35m-cap ;
: qwen35-arch-context-bytes ( -- n ) q35m-state-bytes ;
: qwen35-arch-cache-valid? ( -- f ) q35m-valid? ;
: qwen35-arch-reset ( -- ) q35m-reset ;
: qwen35-arch-rebuild ( logits -- ) q35m-rebuild ;
: qwen35-arch-prefill ( ids n logits -- ) q35m-prefill ;
: qwen35-arch-forward-last ( ids logits pos0 seq -- ) q35m-forward-last ;
: qwen35-arch-step ( tok logits -- ) q35m-step ;

: qwen35-arch-ops-summary ( -- )
  ."  q8=" action-of op-matvec-q8_0 .xt-name
  ."  f16=" action-of op-matvec-f16 .xt-name
  ."  bf16=" action-of op-matvec-bf16 .xt-name
  ."  attn=" action-of op-attn-cached .xt-name ;
: qwen35-arch-ops ( -- ) qwen35-arch-ops-summary ;
: qwen35-arch-execution-kind ( -- n ) 0 ;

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
' qwen35-arch-ops             is arch-ops-info
' qwen35-arch-ops-summary     is arch-ops-summary
' qwen35-arch-execution-kind  is arch-execution-kind
