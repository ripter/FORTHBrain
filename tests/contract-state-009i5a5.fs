\ One model process per numerical policy and order. The fresh order installs
\ the same final policy, including the forwarder target, before any prefill.
require ../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

8 constant batch-size
s" TEST_STATE_CASE" getenv 2constant state-case
s" TEST_STATE_ORDER" getenv 2constant state-order
s" TEST_STATE_OBSERVE" getenv s" 1" str= constant observe-only

fb-use-native 8 fb-set-workers batch-size fb-set-batch-size
s" REVIEW_LARGE" getenv s" 1" str= [IF]
  s" REVIEW_MODEL" getenv 64 fb-open-experimental-27b
[ELSE]
  s" REVIEW_MODEL" getenv 64 fb-open
[THEN]
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                   198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,

Variable replacement-calls
Variable unqualified-calls
: replacement-raw ( W X Y B M K ldy -- )
  1 replacement-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
: initially-unqualified-raw ( W X Y B M K ldy -- )
  1 unqualified-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
kernel-contract-q8 CONTRACT-RAW ' replacement-raw TIER-FUSED2 contract-qualify-kernel
' replacement-raw contract-forwarder: state-raw
' gemv-q8_0-q8_0-forth-fused2 contract-forwarder: state-gemv

: select-raw ( xt -- ) kernel-contract-q8 contract-gemm-raw-xt ! ;
: qualify-raw ( -- )
  kernel-contract-q8 CONTRACT-RAW ['] initially-unqualified-raw TIER-FUSED2 contract-qualify-kernel ;

: initial-policy ( -- )
  state-case s" gap-qualify" str= if ['] initially-unqualified-raw select-raw then
  state-case s" gap-forwarder" str= if ['] state-raw select-raw then
  state-case s" forwarded-gemv" str= if
    ['] state-gemv dup pool-q8-kernel ! kernel-contract-q8 contract-conc-gemv-xt !
  then ;

: final-policy ( -- )
  state-case s" gap-batchcapable" str= if 0 kernel-contract-q8 contract-batch-capable ! then
  state-case s" gap-qualify" str= if qualify-raw then
  state-case s" incompatible" str= if ['] initially-unqualified-raw select-raw then
  \ Deliberately mutate the body to exercise the review's diagnostic boundary.
  state-case s" gap-forwarder" str= if ['] initially-unqualified-raw ['] state-raw >body ! then
  state-case s" forwarded-gemv" str= if
    ['] gemv-q8_0-q8_0-forth-rowloop ['] state-gemv >body !
  then
  \ Registration of a dormant token must not change the active identity.
  state-case s" unchanged" str= if qualify-raw then ;

: final-gate? ( -- flag )
  state-case s" unchanged" str= state-case s" gap-qualify" str= or ;

: test-gate ( expected -- )
  q35m-ops-batch-compatible? dup abs ." GATE eligible=" . ." diagnostic=" q35m-gate-diagnostic$ type cr
  = s" gate selects the expected policy" check ;

: one-more ( -- ) 1 fb-continue drop ;

: run-incremental ( -- )
  state-case s" gap-qualify" str= 0= test-gate
  prompt-ids 8 1 fb-generate-tokens 1 = s" pending token created" check
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" pending provenance is live" check
  final-policy final-gate? test-gate
  q35m-sig-matches? { matches }
  fb-cache-valid? { valid }
  ['] one-more catch { pending-error }
  ." COMPAT signature=" matches abs . ." cache=" valid abs . ." pending_throw=" pending-error . cr
  state-case s" unchanged" str= { unchanged }
  observe-only 0= if
    matches unchanged = valid unchanged = and
      pending-error 0= unchanged = and s" cache and pending continuation follow the signature" check
  then
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  observe-only 0= if
    unchanged if
      fb-last-reused-tokens 9 = fb-last-new-prompt-tokens 7 = and fb-last-full-replay? 0= and
        s" unchanged policy reuses the prompt and committed continuation" check
    else
      fb-last-reused-tokens 0= fb-last-new-prompt-tokens 16 = and fb-last-full-replay? and
        s" replay recomputes the whole prompt" check
      fb-last-replay-reason$ s" state-invalidated" str= s" replay records invalid state" check
    then
  then ;

: run-fresh ( -- )
  final-policy final-gate? test-gate
  prompt-ids 16 0 fb-generate-tokens drop ;

: finish ( -- )
  ." STATE reused=" fb-last-reused-tokens . ." new=" fb-last-new-prompt-tokens .
  ." full_replay=" fb-last-full-replay? abs . ." reason=" fb-last-replay-reason$ type
  ."  batch=" fb-last-effective-batch . ." fallback=" fb-last-batch-fallback$ type
  ."  replacement_calls=" replacement-calls @ . ." qualified_raw_calls=" unqualified-calls @ . cr
  final-gate? if
    fb-last-effective-batch 1 > fb-last-batch-fallback ARCH-BATCH-FB-NONE = and
      s" compatible choices keep batched prefill" check
  else
    fb-last-effective-batch 1 = fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = and
      s" incompatible choices use sequential fallback" check
  then
  state-case s" gap-qualify" str= if
    unqualified-calls @ 0> s" the newly qualified kernel runs" check
  else
    unqualified-calls @ 0= s" the unused or unqualified kernel never runs" check
  then
  fb-cache-valid? pool-busy @ 0= and s" replay leaves usable neural state and an idle pool" check
  s" TEST_LOGITS" getenv w/o bin create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw r> close-file throw
  fb-close depth 0= s" stack balanced" check
  ." 009I5A5_STATE_OK" cr ;

initial-policy
state-order s" fresh" str= [IF] run-fresh [ELSE] run-incremental [THEN]
finish bye
