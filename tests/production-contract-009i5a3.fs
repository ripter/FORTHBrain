\ Run through the engine to bind the model-specific modules and native backend.
require ../forthbrain.fs

: check ( flag message-a message-u -- ) rot if 2drop else exception throw then ;
fb-use-native 2 fb-set-workers 8 fb-set-batch-size
s" REVIEW_LARGE" getenv s" 1" str= [IF]
  10 fb-set-workers
  s" REVIEW_MODEL" getenv 64 fb-open-experimental-27b
[ELSE]
  s" REVIEW_MODEL" getenv 64 fb-open
[THEN]
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
Create incumbent-logits 248320 4 * allot
Create sequential-logits 248320 4 * allot
Create alternate-logits 248320 4 * allot
Variable raw-calls
Variable inline-calls
Variable custom-calls

: capture-to ( addr -- ) cgen-logits-buf swap fb-model-vocab 4 * move ;
: logits= ( addr -- flag ) fb-model-vocab 4 * cgen-logits-buf over compare 0= ;
: capture ( -- ) prompt-ids 8 0 fb-generate-tokens 0= s" no decode requested" check ;
: incumbent ( -- ) fb-configured-workers forthbrain-parallel-on contract-profile-clear ;

: check-batch ( B reason -- ) { B reason }
  fb-last-effective-batch B = s" expected effective batch" check
  fb-last-batch-fallback reason = s" expected fallback reason" check ;
: case. ( a u -- )
  type ."  batch=" fb-last-effective-batch .
  ."  workers=" fb-worker-count .
  ."  fallback=" fb-last-batch-fallback$ type
  ."  compatible=" q35m-ops-batch-compatible? abs .
  ."  diagnostic=" q35m-gate-diagnostic$ type
  ."  gemv=" action-of op-matvec-q8_0 .xt-name
  ."  gemm=" action-of op-matmul-q8_0 .xt-name
  ."  concrete_gemv=" pool-q8-kernel @ .xt-name
  ."  raw=" kernel-contract-q8 contract-gemm-raw-xt @ .xt-name
  ."  inline=" kernel-contract-q8 contract-gemm-single-xt @ .xt-name
  ."  raw_calls=" raw-calls @ . ."  inline_calls=" inline-calls @ . cr ;

: missing ( rec field-xt code -- )
  { rec field code }
  rec field execute { addr }
  addr @ { saved }
  0 addr !
  capture 1 ARCH-BATCH-FB-CUSTOM-OP check-batch
  q35m-ops-batch-compatible? 0= s" B2 refuses batch" check
  contract-gate-fail-rec @ rec = contract-gate-fail-code @ code = and
    s" B2 identifies family and missing field" check
  ." B2 " q35m-gate-diagnostic$ type cr
  saved addr ! ;
: missing-family ( rec -- )
  dup ['] contract-gemv-xt GATE-FAIL-GEMV-UNSET missing
  dup ['] contract-gemm-raw-xt GATE-FAIL-RAW-UNSET missing
  ['] contract-gemm-single-xt GATE-FAIL-SINGLE-UNSET missing ;

\ Rowloop alternative reconstructed from the earlier independent reproduction.
\ Each worker preserves the global Y stride; the inline adapter uses M.
: rowloop-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 raw-calls atomic+!@ drop
  B 0 do
    W X i K 5 rshift 34 * * + Y i ldy * 4 * + M K gemv-q8_0-q8_0-forth-rowloop
  loop ;
: rowloop-inline ( W X Y B M K -- )
  1 inline-calls atomic+!@ drop over rowloop-raw ;

\ The same audited raw ABI as the incumbent, with an observational counter.
: measured-fused2-raw ( W X Y B M K ldy -- )
  1 raw-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
kernel-contract-q8 CONTRACT-RAW ' measured-fused2-raw TIER-FUSED2 contract-qualify-kernel

' pool-gemv-q8_0 contract-forwarder: equivalent-gemv
' pool-gemm-q8_0 contract-forwarder: equivalent-gemm
: opaque-gemm ( W X Y B M K -- ) rowloop-inline ;
: custom-gemv ( W X Y M K -- ) 1 custom-calls +! pool-gemv-q8_0 ;

: publish-rowloop ( -- )
  kernel-contract-q8 ['] pool-gemv-q8_0 ['] rowloop-raw ['] rowloop-inline
  ['] pool-gemm-q8_0 pool-q8-kernel
  s" gemv-q8_0-q8_0-forth-fused2" s" rowloop" contract-publish-pooled-fused2 ;
: no-mixed-execution ( -- )
  0 raw-calls ! 0 inline-calls !
  capture 1 ARCH-BATCH-FB-CUSTOM-OP check-batch
  raw-calls @ inline-calls @ or 0= s" no unqualified GEMM executed" check
  sequential-logits logits= s" fallback matches complete sequential output" check ;

: mixed ( -- )
  \ Independently qualify the numerical implementations under their true tier.
  kernel-contract-q8 CONTRACT-RAW ['] rowloop-raw TIER-ALT-ROWLOOP contract-qualify-kernel
  kernel-contract-q8 CONTRACT-INLINE ['] rowloop-inline TIER-ALT-ROWLOOP contract-qualify-kernel
  publish-rowloop no-mixed-execution s" C5 mixed publication" case.
  incumbent
  ['] rowloop-raw kernel-contract-q8 contract-gemm-raw-xt !
  no-mixed-execution s" C5 raw-only mixed" case.
  incumbent
  ['] rowloop-inline kernel-contract-q8 contract-gemm-single-xt !
  no-mixed-execution s" C5 inline-only mixed" case.
  incumbent
  ['] opaque-gemm is op-matmul-q8_0
  ['] opaque-gemm kernel-contract-q8 contract-op-mm-xt !
  no-mixed-execution s" C5 opaque wrapper" case.
  incumbent
  ['] gemv-q8_0-q8_0-forth-rowloop pool-q8-kernel !
  capture 1 ARCH-BATCH-FB-CUSTOM-OP check-batch
  s" C5 hidden GEMV" case.
  publish-rowloop
  capture 1 ARCH-BATCH-FB-CUSTOM-OP check-batch
  s" C5 republished GEMV as FUSED2" case.
  TIER-ALT-ROWLOOP kernel-contract-q8 contract-tier-field !
  capture 1 ARCH-BATCH-FB-CUSTOM-OP check-batch s" B4/B5 no rowloop profile" case.
  alternate-logits capture-to
  TIER-ALT-ROWLOOP contract-profile!
  0 raw-calls ! capture 8 ARCH-BATCH-FB-NONE check-batch
  raw-calls @ 0> s" matching rowloop profile executes raw" check
  alternate-logits logits= s" rowloop batch equals same-profile sequential" check
  incumbent-logits logits= 0= s" rowloop full logits differ from fused2" check
  s" B5 profiled rowloop: serial_equal=1 incumbent_equal=0" case. ;

: replacement ( -- )
  incumbent
  ['] equivalent-gemv is op-matvec-q8_0
  ['] equivalent-gemm is op-matmul-q8_0
  kernel-contract-q8 ['] equivalent-gemv ['] measured-fused2-raw ['] gemm-q8_0-q8_0-forth-neon
  ['] equivalent-gemm pool-q8-kernel s" equivalent-gemv" s" equivalent-gemm" contract-publish-pooled-fused2
  0 raw-calls ! capture 8 ARCH-BATCH-FB-NONE check-batch
  raw-calls @ 0> s" registered wrapper reached replacement raw kernel" check
  incumbent-logits logits= s" registered replacement preserves all logits" check
  s" C5 registered equivalent: incumbent_equal=1" case. ;

: ordinary ( -- )
  kernel-contract-q8 missing-family
  kernel-contract-f16 missing-family
  kernel-contract-bf16 missing-family
  0 custom-calls ! ['] custom-gemv is op-matvec-q8_0
  capture 1 ARCH-BATCH-FB-CUSTOM-OP check-batch
  custom-calls @ 0> s" B1 custom GEMV actually called" check
  sequential-logits logits= s" transparent custom GEMV matches sequential" check
  ." B1 custom_GEMV_calls=" custom-calls @ . cr
  incumbent
  mixed
  replacement ;

: bounded-27b ( -- )
  publish-rowloop no-mixed-execution s" C5 27B mixed declaration" case.
  replacement ;

capture 8 ARCH-BATCH-FB-NONE check-batch s" incumbent" case.
incumbent-logits capture-to
1 fb-set-batch-size capture sequential-logits capture-to 8 fb-set-batch-size
s" REVIEW_LARGE" getenv s" 1" str= [IF] bounded-27b [ELSE] ordinary [THEN]
fb-close depth 0= s" engine and gate preserve stack" check
." 009I5A3_PRODUCTION_CONTRACT_OK" cr bye
