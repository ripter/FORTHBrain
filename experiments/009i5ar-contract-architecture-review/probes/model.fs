\ Load forthbrain.fs from the checkout under test before this driver.
: assert ( f a u -- ) rot if 2drop else exception throw then ;
: setting= ( a u a u -- f ) 2swap getenv str= ;
Create w2 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
          198 , 248068 , 271 , 248069 , 271 ,
Create long32 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
              198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
              198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
              198 , 248068 , 271 , 248069 , 271 , 846 , 271 , 271 ,

: review-prompt ( -- ids n )
  s" REVIEW_PROMPT" s" long32" setting= if long32 32 else w2 13 then ;

: open-fixture ( -- )
  s" REVIEW_MODE" s" native" setting= if
    fb-use-native
    s" REVIEW_SIZE" s" 27b" setting= if 10 else 8 then fb-set-workers
  else
    fb-use-portable 1 fb-set-workers
  then
  s" REVIEW_MODE" s" serial" setting= if 1 else 8 then fb-set-batch-size
  s" REVIEW_MODEL" getenv
  s" REVIEW_SIZE" s" 27b" setting= if 128 fb-open-experimental-27b else 320 fb-open then
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse ;

open-fixture

: gate. ( -- )
  ."  workers=" fb-worker-count .
  ."  eff=" fb-last-effective-batch .
  ."  fallback=" fb-last-batch-fallback$ type
  ."  compatible=" q35m-ops-batch-compatible? abs .
  ."  committed=" fb-context-used . ;

: dump-logits ( path-a path-u -- )
  w/o create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;

[defined] kernel-contract-bf16 [IF]
: .dispatch-record ( rec -- )
  dup contract-gemm-single-xt @ .xt-name space
  contract-gemm-raw-xt @ .xt-name cr ;
[THEN]

: bindings. ( -- )
  q35m-ops-info
  ." NATIVE_WORD=" s" pool-gemm-bf16" find-name 0<> abs . cr
  ." POOL_STATE=" fb-worker-count . pool-partition-compat-nw . cr
  ." GEMV_SLOTS " pool-q8-kernel @ ?dup if .xt-name then space
  pool-f16-kernel @ ?dup if .xt-name then space pool-bf16-kernel @ ?dup if .xt-name then cr
  [defined] kernel-contract-bf16 [IF]
    ." GEMM_RECORD q8 " kernel-contract-q8 .dispatch-record
    ." GEMM_RECORD f16 " kernel-contract-f16 .dispatch-record
    ." GEMM_RECORD bf16 " kernel-contract-bf16 .dispatch-record
  [THEN] ;

Variable hook-calls
: intervene ( addr n layer -- )
  2drop dup sf@ 0.125e f+ sf! 1 hook-calls +! ;
: set-hook ( -- ) ['] intervene is q35m-layer-hook ;
: fixed-non-eog ( logits vocab -- token ) 2drop 9419 ;
: decode-count ( -- n )
  s" REVIEW_ACTION" s" force-step" setting= if
    9419 tok-eog? 0= s" fixed token must not be EOG" assert
    ['] fixed-non-eog sampler-use
    2
  else
    8
  then ;

: capture ( -- )
  s" REVIEW_HOOK" s" 1" setting= if set-hook then
  ." PROMPT_TOKENS=" review-prompt nip .
  ."  VOCAB=" fb-model-vocab . cr
  review-prompt 0 fb-generate-tokens drop
  ." PREFILL" gate. cr
  s" REVIEW_PREFILL" getenv dump-logits
  review-prompt decode-count fb-generate-tokens
  ." DECODE emitted=" dup . ."  stop=" fb-stop-reason . gate.
  ."  pending=" cgen-pending-tok @ . ."  ids=" 0 ?do i fb-last-token-id . loop cr
  s" REVIEW_ACTION" s" force-step" setting= if
    sampler-restore
    fb-context-used 33 = s" fixed decode committed one real step" assert
  then
  ." HOOK_CALLS=" hook-calls @ . cr
  s" REVIEW_DECODE" getenv dump-logits ;

: sample ( -- )
  w2 13 8 fb-generate-tokens 8 = s" expected seven real decode steps" assert
  fb-context-used 20 = s" expected committed boundary 13 + 7" assert
  ." TIMING prefill_us=" fb-last-prefill-us .
  ."  decode_us=" fb-last-decode-us . gate. cr
  fb-last-effective-batch 8 = s" expected batch 8" assert ;

[defined] pool-gemm-bf16 [IF]
Create dispatch-w 96 32 * 2 * allot
Create dispatch-x 2 32 * 4 * allot
Create dispatch-y 2 96 * 4 * allot
: init-dispatch ( -- )
  96 32 * 0 do $3f80 i 2 * dispatch-w + w! loop
  2 32 * 0 do $3f800000 i 4 * dispatch-x + l! loop ;
: dispatch-sample ( m reps -- )
  { m reps }
  utime drop { start }
  reps 0 do dispatch-w dispatch-x dispatch-y 2 m 32 op-matmul-bf16 loop
  ." DISPATCH m=" m . ."  reps=" reps . ."  elapsed_us=" utime drop start - . cr
  dispatch-y 2 m * 1- 4 * + sf@ 32e f= s" GEMM timing output" assert ;
: measure-dispatch ( -- )
  init-dispatch
  8 1000 dispatch-sample 96 1000 dispatch-sample
  3 0 do 8 100000 dispatch-sample 96 5000 dispatch-sample loop ;
[ELSE]
: measure-dispatch ( -- ) ;
[THEN]

: model-review ( -- )
  bindings.
  s" REVIEW_ACTION" s" timing" setting= if
    sample sample sample sample sample measure-dispatch
  else
    capture
  then
  fb-close
  ." MODEL_REVIEW_OK" cr ;
model-review
bye
