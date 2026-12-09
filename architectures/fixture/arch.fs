\ FORTHBrain Experiment 009C — non-production architecture registration fixture.
\
\ Demonstrates catalog discovery, explicit loading, contract binding, and public
\ dispatch without providing a language model. This is not a supported model.

: fixture-arch-loaded ( -- ) ;

Variable fixture-alloc-count 0 fixture-alloc-count !
Variable fixture-step-count  0 fixture-step-count !

: fixture-arch-validate ( -- ) ;
: fixture-arch-alloc ( max-seq -- ) drop 1 fixture-alloc-count ! ;
: fixture-arch-free ( -- ) 0 fixture-alloc-count ! ;
: fixture-arch-vocab ( -- n ) 3 ;
: fixture-arch-context ( -- n ) 16 ;
: fixture-arch-max-context ( -- n ) 16 ;
: fixture-arch-layers ( -- n ) 1 ;
: fixture-arch-width ( -- n ) 2 ;
: fixture-arch-scratch ( -- n ) 0 ;
: fixture-arch-context-used ( -- n ) fixture-step-count @ ;
: fixture-arch-history ( -- addr len ) 0 0 ;
: fixture-arch-context-cap ( -- n ) 16 ;
: fixture-arch-context-bytes ( -- n ) 0 ;
: fixture-arch-cache-valid? ( -- f ) true ;
: fixture-arch-invalidate ( -- ) ;
: fixture-arch-reset ( -- ) 0 fixture-step-count ! ;
: fixture-arch-rebuild ( logits -- ) drop ;
: fixture-arch-prefill ( ids n logits -- ) 2drop drop ;
: fixture-arch-forward-last ( ids logits pos0 seq -- ) 2drop 2drop ;
: fixture-arch-step ( tok logits -- ) 2drop 1 fixture-step-count +! ;
: fixture-arch-ops ( -- ) ." fixture architecture (non-production)" cr ;
: fixture-arch-ops-summary ( -- ) ."  q4=fixture attn=fixture" ;
: fixture-arch-execution-kind ( -- n ) 3 ;

' fixture-arch-validate      is arch-validate
' fixture-arch-alloc         is arch-alloc
' fixture-arch-free          is arch-free
' fixture-arch-vocab         is arch-model-vocab
' fixture-arch-context       is arch-model-context
' fixture-arch-max-context   is arch-max-context
' fixture-arch-layers        is arch-model-layers
' fixture-arch-width         is arch-model-width
' fixture-arch-scratch       is arch-model-scratch-bytes
' fixture-arch-context-used  is arch-context-used
' fixture-arch-history       is arch-context-history
' arch-zero-pos0             is arch-context-pos0
' fixture-arch-context-cap   is arch-context-capacity
' fixture-arch-context-bytes is arch-context-bytes
' fixture-arch-cache-valid?  is arch-cache-valid?
' fixture-arch-invalidate    is arch-invalidate
' fixture-arch-reset         is arch-reset
' fixture-arch-rebuild       is arch-rebuild
' fixture-arch-prefill       is arch-prefill
' fixture-arch-forward-last  is arch-forward-last
' fixture-arch-step          is arch-step
' fixture-arch-ops           is arch-ops-info
' fixture-arch-ops-summary   is arch-ops-summary
' fixture-arch-execution-kind is arch-execution-kind
