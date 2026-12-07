\ Same prompt and Q8_0 raw perturbation as the earlier independent reproduction.
\ Load forthbrain.fs first; TEST_MODE=incremental or fresh.
: assert ( f a u -- ) rot if 2drop else exception throw then ;
Create ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
           198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
Variable changed-calls

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

: changed-q8-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 changed-calls atomic+!@ drop
  W X Y B M K ldy gemm-q8_0-q8_0-raw
  B 0 ?do
    M 0 ?do
      Y j ldy * i + 4 * + dup sf@ 0.025e f+ sf!
    loop
  loop ;

: install-perturbation ( -- )
  ['] changed-q8-raw kernel-contract-q8 contract-gemm-raw-xt ! ;
: seed ( -- )
  ids 8 1 fb-generate-tokens 1 = s" seed emitted one token" assert
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" seed has pending boundary" assert ;
: state. ( a u -- )
  type ."  valid=" fb-cache-valid? abs . ."  signature=" q35m-sig-matches? abs .
  ."  committed=" fb-context-used . ."  pending=" cgen-pending-tok @ .
  ."  boundary=" cgen-pending-len @ . cr ;
: replay. ( a u -- )
  type ."  reused=" fb-last-reused-tokens . ."  new=" fb-last-new-prompt-tokens .
  ."  replay=" fb-last-full-replay? abs . ."  reason=" fb-last-replay-reason$ type
  ."  batch=" fb-last-effective-batch . ."  fallback=" fb-last-batch-fallback$ type
  ."  workers=" fb-worker-count . ."  changed_calls=" changed-calls @ . cr ;
: one-more ( -- ) 1 fb-continue drop ;
: status. ( -- )
  ['] one-more catch ." CONTINUE_THROW=" . cr ;
: dump-logits ( -- )
  s" TEST_LOGITS" getenv w/o bin create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;

: incremental ( -- )
  seed s" UNCHANGED_PENDING" state. status.
  seed
  ids 16 0 fb-generate-tokens-incremental drop s" UNCHANGED_EXTENSION" replay.
  seed install-perturbation s" RAW_CHANGED" state. status.
  8 forthbrain-parallel-on seed
  0 changed-calls ! install-perturbation
  ids 16 0 fb-generate-tokens-incremental drop s" RAW_CHANGED_INCREMENTAL" replay.
  dump-logits

  8 forthbrain-parallel-on
  seed
  kernel-contract-q8 contract-gemm-single-xt @
  ['] matmul-q8_0-q8_0-scalar kernel-contract-q8 contract-gemm-single-xt !
  s" INLINE_CHANGED" state. status.
  kernel-contract-q8 contract-gemm-single-xt !
  seed TIER-ALT-BINARY64 kernel-contract-bf16 contract-tier-field !
  s" TIER_CHANGED" state. status.
  8 forthbrain-parallel-on
  TIER-ALT-ROWLOOP contract-profile! seed contract-profile-clear
  s" PROFILE_CHANGED" state. status.
  8 forthbrain-parallel-on
  ids 16 0 fb-generate-tokens drop
  ids 16 0 fb-generate-tokens-incremental drop s" RESTORED_INCUMBENT" replay. ;

: fresh ( -- )
  install-perturbation
  ids 16 0 fb-generate-tokens drop s" FRESH_REPLAY" replay.
  dump-logits ;

s" TEST_MODE" getenv s" fresh" str= [IF] fresh [ELSE] incremental [THEN]
fb-close
." FINAL_DEPTH=" depth . cr
bye
