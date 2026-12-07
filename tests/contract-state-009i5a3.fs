\ Independent-process control for the Q8_0 raw-token signature.
require ../forthbrain.fs

: check ( flag message-a message-u -- ) rot if 2drop else exception throw then ;
fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
Variable replacement-calls
: replacement-raw ( W X Y B M K ldy -- )
  1 replacement-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
kernel-contract-q8 CONTRACT-RAW ' replacement-raw TIER-FUSED2 contract-qualify-kernel

\ The original stale-state perturbation is now deliberately unqualified.
Variable incompatible-calls
: incompatible-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 incompatible-calls atomic+!@ drop
  W X Y B M K ldy gemm-q8_0-q8_0-raw
  B 0 do M 0 do Y j ldy * i + 4 * + dup sf@ 0.025e f+ sf! loop loop ;

Variable rowloop-calls
: rowloop-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 rowloop-calls atomic+!@ drop
  B 0 do
    W X i K 5 rshift 34 * * + Y i ldy * 4 * + M K gemv-q8_0-q8_0-forth-rowloop
  loop ;
: rowloop-inline ( W X Y B M K -- ) over rowloop-raw ;
kernel-contract-q8 CONTRACT-RAW ' rowloop-raw TIER-ALT-ROWLOOP contract-qualify-kernel
kernel-contract-q8 CONTRACT-INLINE ' rowloop-inline TIER-ALT-ROWLOOP contract-qualify-kernel

: select-raw ( xt -- ) kernel-contract-q8 contract-gemm-raw-xt ! ;
: restore ( -- ) 8 forthbrain-parallel-on contract-profile-clear ;
: seed-prefix ( -- )
  prompt-ids 8 1 fb-generate-tokens 1 = s" one pending token emitted" check
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" pending provenance is live" check ;
: one-more ( -- ) 1 fb-continue drop ;
: invalidated ( -- )
  fb-cache-valid? 0= q35m-sig-matches? 0= and s" changed signature invalidates state" check
  ['] one-more catch dup 0<> s" pending continuation refused" check
  ." pending_throw=" . cr ;
: dump-logits ( -- )
  s" TEST_LOGITS" getenv w/o bin create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;
: .replay ( -- )
  ." STATE reused=" fb-last-reused-tokens . ."  new=" fb-last-new-prompt-tokens .
  ."  full_replay=" fb-last-full-replay? abs . ."  reason=" fb-last-replay-reason$ type
  ."  batch=" fb-last-effective-batch . ."  fallback=" fb-last-batch-fallback$ type
  ."  raw=" kernel-contract-q8 contract-gemm-raw-xt @ .xt-name
  ."  replacement_calls=" replacement-calls @ .
  ."  incompatible_calls=" incompatible-calls @ .
  ."  rowloop_calls=" rowloop-calls @ . cr ;
: selected-raw ( -- xt )
  s" TEST_STATE_CASE" getenv 2dup s" incompatible" str= if 2drop ['] incompatible-raw exit then
  s" rowloop" str= if ['] rowloop-raw else ['] replacement-raw then ;
: select-trial ( -- )
  selected-raw dup select-raw
  ['] rowloop-raw = if
    ['] gemv-q8_0-q8_0-forth-rowloop dup pool-q8-kernel ! kernel-contract-q8 contract-conc-gemv-xt !
    ['] rowloop-inline kernel-contract-q8 contract-gemm-single-xt !
    TIER-ALT-ROWLOOP dup kernel-contract-q8 contract-tier-field ! contract-profile!
  then ;
: check-replay-mode ( -- )
  selected-raw ['] incompatible-raw = if
    fb-last-effective-batch 1 = fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = and
      s" unqualified raw falls back" check
    incompatible-calls @ 0= s" unqualified raw never entered" check
  else
    fb-last-effective-batch 8 = fb-last-batch-fallback ARCH-BATCH-FB-NONE = and
      s" qualified raw keeps batching" check
    replacement-calls @ rowloop-calls @ or 0> s" replay enters the new raw binding" check
  then ;
: unchanged ( -- )
  seed-prefix ['] one-more catch 0= s" compatible pending continuation" check
  seed-prefix prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-full-replay? 0= and s" compatible prefix reuse" check
  ." unchanged " .replay ;
: incremental ( -- )
  unchanged
  seed-prefix select-trial invalidated
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 0= fb-last-new-prompt-tokens 16 = and
  fb-last-full-replay? and s" no incompatible prefix reused" check
  fb-last-replay-reason$ s" state-invalidated" str= s" replay cause recorded" check
  check-replay-mode .replay dump-logits
  restore seed-prefix
  ['] matmul-q8_0-q8_0-scalar kernel-contract-q8 contract-gemm-single-xt !
  ." inline " invalidated
  restore seed-prefix TIER-ALT-BINARY64 kernel-contract-q8 contract-tier-field !
  ." tier " invalidated
  restore TIER-ALT-ROWLOOP contract-profile! seed-prefix contract-profile-clear
  ." profile " invalidated
  restore prompt-ids 16 0 fb-generate-tokens drop
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 16 = fb-last-full-replay? 0= and s" restored incumbent reuses exact prefix" check
  ." restored " .replay ;
: fresh-replay ( -- )
  select-trial
  prompt-ids 16 0 fb-generate-tokens drop
  check-replay-mode .replay dump-logits ;

s" TEST_STATE_ORDER" getenv s" fresh" str= [IF] fresh-replay [ELSE] incremental [THEN]
fb-close depth 0= s" stack balanced" check ." 009I5A3_STATE_OK" cr bye
