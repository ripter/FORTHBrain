\ 009I.5A.6 — bounded boundary check: requested chunk size.
\ Not part of the three documented F-1 mutations. Measures whether changing the
\ requested prefill chunk size between the cached prefix and the continuation
\ invalidates the cached neural state on the current HEAD.
require ../../../forthbrain.fs

: check ( flag message-a message-u -- )
  rot if 2drop else ."  FAIL  " type cr abort then ;

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                   198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,

: incumbent ( -- )
  8 forthbrain-parallel-on contract-profile-clear
  ['] gemm-q8_0-q8_0-raw kernel-contract-q8 contract-gemm-raw-xt !
  1 kernel-contract-q8 contract-batch-capable ! ;

: seed-prefix ( -- )
  prompt-ids 8 1 fb-generate-tokens 1 = s" one pending token emitted" check
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" pending provenance is live" check ;
: one-more ( -- ) 1 fb-continue drop ;

: main ( -- )
  incumbent
  seed-prefix
  ['] one-more catch 0= s" baseline continuation accepted" check
  seed-prefix
  1 fb-set-batch-size
  q35m-ops-batch-compatible? 0<> { gate }
  q35m-sig-matches? 0<> { sig }
  fb-cache-valid? 0<> { cache }
  ['] one-more catch { pending }
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  ." CHUNKSIZE gate=" gate . ."  signature=" sig . ."  cache=" cache .
  ."  pending_throw=" pending .
  ."  reused=" fb-last-reused-tokens . ."  new=" fb-last-new-prompt-tokens .
  ."  full_replay=" fb-last-full-replay? abs . ."  reason=" fb-last-replay-reason$ type
  ."  batch=" fb-last-effective-batch . ."  fallback=" fb-last-batch-fallback$ type cr ;

main
pool-busy @ 0= s" end: pool released" check
fb-close
." 009I5A6_CHUNKSIZE_OK" cr bye
