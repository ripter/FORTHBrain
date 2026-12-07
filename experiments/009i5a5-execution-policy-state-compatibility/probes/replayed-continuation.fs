\ After a numerically distinct policy change, sample from replayed logits
\ and commit that pending token through the public continuation entry point.
require ../../../forthbrain.fs

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
0 fb-set-stream true fb-set-state-reuse
: fixed-token ( logits vocab -- tok ) 2drop 9419 ;
' fixed-token sampler-use

Create ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
           198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,

' gemv-q8_0-q8_0-forth-fused2 contract-forwarder: selected-gemv
' selected-gemv dup pool-q8-kernel ! kernel-contract-q8 contract-conc-gemv-xt !
: select-rowloop ( -- )
  ['] gemv-q8_0-q8_0-forth-rowloop ['] selected-gemv >body ! ;

: first-token ( -- )
  s" TEST_STATE_ORDER" getenv s" fresh" str= if
    select-rowloop
    ids 16 1 fb-generate-tokens
  else
    ids 8 1 fb-generate-tokens 1 <> abort" expected incumbent pending token"
    select-rowloop
    fb-cache-valid? abort" stale cache remained valid"
    ids 16 1 fb-generate-tokens-incremental
    fb-last-reused-tokens 0<> abort" stale tokens reused"
    fb-last-replay-reason$ s" state-invalidated" str= 0= abort" expected full replay"
  then
  1 <> abort" expected one new pending token"
  cgen-pending-tok @ 9419 <> abort" missing pending token from final policy"
  fb-context-used 16 <> abort" expected the full prompt committed"
  fb-last-effective-batch 1 <> abort" expected sequential fallback" ;

: verify-continuation ( -- )
  9419 tok-eog? abort" fixed token must be non-EOG"
  first-token
  1 fb-continue 1 <> abort" expected one token from continuation"
  fb-context-used 17 <> abort" continuation must commit the pending token once"
  fb-cache-valid? 0= abort" continued state must be usable"
  s" TEST_LOGITS" getenv w/o bin create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw r> close-file throw
  ." REPLAYED_CONTINUATION_OK committed=" fb-context-used . cr ;

verify-continuation fb-close bye
