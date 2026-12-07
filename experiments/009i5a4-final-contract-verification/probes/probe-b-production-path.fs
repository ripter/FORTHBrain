\ 009I.5A.4 independent probe B — production path on Qwen3.5-0.8B.
\ B2 binding diagnostics, C5 numerical qualification, and full-logit
\ comparisons through the public engine entry points. Independent of the
\ 009I.5A.3 fixtures.
require ../../../forthbrain.fs

: check ( flag message-a message-u -- )
  rot if 2drop else ."  FAIL  " type cr abort then ;
: ok ( a u -- ) ."  PASS  " type cr ;

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
Variable logits-incumbent  Variable logits-sequential
Variable logits-equivalent Variable logits-rowloop
Variable logits-opaque     Variable logits-decode-inc
Variable logits-decode-eq
: new-logits ( -- addr ) fb-model-vocab 4 * allocate throw ;
new-logits logits-incumbent  !  new-logits logits-sequential !
new-logits logits-equivalent !  new-logits logits-rowloop   !
new-logits logits-opaque     !  new-logits logits-decode-inc !
new-logits logits-decode-eq  !

Variable raw-calls    0 raw-calls !
Variable inline-calls 0 inline-calls !
Variable custom-calls 0 custom-calls !

: capture-to ( addr -- ) cgen-logits-buf swap fb-model-vocab 4 * move ;
: logits= ( addr -- flag ) fb-model-vocab 4 * cgen-logits-buf over compare 0= ;
: prefill ( -- ) prompt-ids 8 0 fb-generate-tokens drop ;
: incumbent ( -- ) fb-configured-workers forthbrain-parallel-on contract-profile-clear ;
: expect-batch ( B reason -- )
  { B reason }
  fb-last-effective-batch B = s" expected effective batch" check
  fb-last-batch-fallback reason = s" expected fallback reason" check ;
: report ( a u -- )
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

\ ------------------------------------------------------ B2 missing tokens
: missing ( rec field-xt code -- )
  { rec field code }
  rec field execute { addr }
  addr @ { saved }
  0 addr !
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch
  q35m-ops-batch-compatible? 0= s" B2 refuses batch" check
  contract-gate-fail-rec @ rec = s" B2 identifies the failing family" check
  contract-gate-fail-code @ code = s" B2 identifies the failing field" check
  ." B2 " q35m-gate-diagnostic$ type cr
  saved addr !
  q35m-ops-batch-compatible? s" B2 restored record is eligible again" check
  contract-gate-fail-code @ GATE-FAIL-NONE = s" B2 diagnostic cleared after restore" check ;
: missing-family ( rec la lu -- )
  { rec la lu }
  ."  family=" la lu type cr
  rec ['] contract-gemv-xt        GATE-FAIL-GEMV-UNSET   missing
  rec ['] contract-gemm-raw-xt    GATE-FAIL-RAW-UNSET    missing
  rec ['] contract-gemm-single-xt GATE-FAIL-SINGLE-UNSET missing ;

\ B2 boundary: two simultaneous defects must report the FIRST relevant failure,
\ and a later successful family check must not clear it.
: b2-first-failure ( -- )
  kernel-contract-q8  contract-gemm-raw-xt @ { q8raw }
  kernel-contract-f16 contract-gemv-xt     @ { f16gemv }
  0 kernel-contract-q8  contract-gemm-raw-xt !
  0 kernel-contract-f16 contract-gemv-xt     !
  q35m-ops-batch-compatible? 0= s" B2.2 both-defect gate refuses" check
  contract-gate-fail-rec @ kernel-contract-q8 =
    s" B2.2 first failing family reported (q8 before f16)" check
  contract-gate-fail-code @ GATE-FAIL-RAW-UNSET =
    s" B2.2 first failing field reported" check
  ." B2.2 " q35m-gate-diagnostic$ type cr
  \ Restore only f16: the q8 defect must still be the reported failure.
  f16gemv kernel-contract-f16 contract-gemv-xt !
  q35m-ops-batch-compatible? 0= s" B2.3 q8 defect alone still refuses" check
  contract-gate-fail-rec @ kernel-contract-q8 = s" B2.3 q8 still reported" check
  contract-gate-fail-code @ GATE-FAIL-RAW-UNSET = s" B2.3 q8 field still reported" check
  q8raw kernel-contract-q8 contract-gemm-raw-xt !
  q35m-ops-batch-compatible? s" B2.3 fully restored" check
  s" B2.2/B2.3 first relevant failure is not overwritten" ok ;

\ B2 boundary: the pre-gate checks must report their own family and reason.
: b2-pregate ( -- )
  ['] quantize-f32>q8_0-batch-default { qbatch }
  action-of op-quant-q8_0-batch { saved }
  ['] quantize-f32>q8_0-scalar is op-quant-q8_0-batch
  q35m-ops-batch-compatible? 0= s" B2.4 mutated quantizer refuses" check
  contract-gate-fail-rec @ kernel-contract-q8 = s" B2.4 quantizer family reported" check
  contract-gate-fail-code @ GATE-FAIL-QUANT-BATCH = s" B2.4 quantizer reason reported" check
  ." B2.4 " q35m-gate-diagnostic$ type cr
  saved is op-quant-q8_0-batch
  q35m-ops-batch-compatible? s" B2.4 quantizer restored" check
  ['] gemv-f32-f32 { f32mv }
  action-of op-matvec-f32 { savedmv }
  ['] matmul-f32-f32 is op-matvec-f32
  q35m-ops-batch-compatible? 0= s" B2.5 mutated f32 GEMV refuses" check
  contract-gate-fail-code @ GATE-FAIL-F32-MV = s" B2.5 f32 GEMV reason reported" check
  ." B2.5 " q35m-gate-diagnostic$ type cr
  savedmv is op-matvec-f32
  q35m-ops-batch-compatible? s" B2.5 f32 GEMV restored" check
  s" B2.4/B2.5 pre-gate failures identify their own reason" ok ;

\ ------------------------------------------------------ C5 implementations
: rowloop-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 raw-calls atomic+!@ drop
  B 0 do
    W X i K 5 rshift 34 * * + Y i ldy * 4 * + M K gemv-q8_0-q8_0-forth-rowloop
  loop ;
: rowloop-inline ( W X Y B M K -- ) 1 inline-calls atomic+!@ drop over rowloop-raw ;
: measured-fused2-raw ( W X Y B M K ldy -- )
  1 raw-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
kernel-contract-q8 CONTRACT-RAW ' measured-fused2-raw TIER-FUSED2 contract-qualify-kernel
kernel-contract-q8 CONTRACT-RAW ' rowloop-raw TIER-ALT-ROWLOOP contract-qualify-kernel
kernel-contract-q8 CONTRACT-INLINE ' rowloop-inline TIER-ALT-ROWLOOP contract-qualify-kernel

: unqualified-raw ( W X Y B M K ldy -- ) 1 raw-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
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
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch
  raw-calls @ inline-calls @ or 0= s" no incompatible GEMM executed" check
  logits-sequential @ logits= s" fallback matches the forced-sequential output" check ;

: c5-mixed ( -- )
  publish-rowloop no-mixed-execution s" C5.1 mixed publication" report
  incumbent
  ['] rowloop-raw kernel-contract-q8 contract-gemm-raw-xt ! no-mixed-execution
  s" C5.2 raw-only mixed" report
  incumbent
  ['] rowloop-inline kernel-contract-q8 contract-gemm-single-xt ! no-mixed-execution
  s" C5.3 inline-only mixed" report
  incumbent
  ['] opaque-gemm is op-matmul-q8_0
  ['] opaque-gemm kernel-contract-q8 contract-op-mm-xt ! no-mixed-execution
  s" C5.4 opaque wrapper declared as the pool wrapper" report
  incumbent
  ['] gemv-q8_0-q8_0-forth-rowloop pool-q8-kernel !
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch
  s" C5.5 hidden GEMV substitution" report
  publish-rowloop
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch
  s" C5.6 rowloop republished as FUSED2" report
  TIER-ALT-ROWLOOP kernel-contract-q8 contract-tier-field !
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch s" C5.7 no rowloop profile" report
  s" C5.1-C5.7 mixed numerical tiers fall back before execution" ok ;

: c5-rowloop-profile ( -- )
  logits-rowloop @ capture-to
  TIER-ALT-ROWLOOP contract-profile!
  0 raw-calls ! prefill 8 ARCH-BATCH-FB-NONE expect-batch
  raw-calls @ 0> s" C5.8 matching rowloop profile executes its raw kernel" check
  logits-rowloop @ logits= s" C5.8 rowloop batch equals its own sequential replay" check
  logits-incumbent @ logits= 0= s" C5.8 rowloop logits differ from FUSED2" check
  s" C5.8 profiled rowloop (own contract)" report
  contract-profile-clear incumbent ;

: c5-equivalent ( -- )
  incumbent
  ['] equivalent-gemv is op-matvec-q8_0
  ['] equivalent-gemm is op-matmul-q8_0
  kernel-contract-q8 ['] equivalent-gemv ['] measured-fused2-raw ['] gemm-q8_0-q8_0-forth-neon
  ['] equivalent-gemm pool-q8-kernel
  s" equivalent-gemv" s" equivalent-gemm" contract-publish-pooled-fused2
  0 raw-calls ! prefill 8 ARCH-BATCH-FB-NONE expect-batch
  raw-calls @ 0> s" C5.9 registered wrapper reached the replacement raw kernel" check
  logits-equivalent @ capture-to
  logits-incumbent @ logits= s" C5.9 registered equivalent preserves every logit byte" check
  s" C5.9 registered equivalent replacement" report
  \ decode path under the same replacement
  prompt-ids 8 1 fb-generate-tokens drop
  logits-decode-eq @ capture-to
  logits-decode-inc @ logits= s" C5.10 replacement decode logits match the incumbent" check
  incumbent ;

: c5-opaque-pooled ( -- )
  incumbent
  ['] opaque-gemm is op-matmul-q8_0
  kernel-contract-q8 ['] pool-gemv-q8_0 ['] measured-fused2-raw ['] gemm-q8_0-q8_0-forth-neon
  ['] opaque-gemm pool-q8-kernel
  s" gemv-q8_0-q8_0-forth-fused2" s" opaque" contract-publish-pooled-fused2
  0 raw-calls ! 0 inline-calls !
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch
  raw-calls @ inline-calls @ or 0= s" C5.11 opaque pooled wrapper never executed" check
  logits-opaque @ capture-to
  logits-sequential @ logits= s" C5.11 opaque wrapper falls back to sequential" check
  s" C5.11 opaque wrapper cannot acquire pooled compatibility" report
  incumbent
  s" C5.11 opaque wrapper cannot acquire pooled compatibility" ok ;

: c5-unqualified-raw ( -- )
  incumbent
  ['] unqualified-raw kernel-contract-q8 contract-gemm-raw-xt !
  0 raw-calls !
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch
  raw-calls @ 0= s" C5.12 an unqualified raw token never executes" check
  s" C5.12 unqualified raw token refused" report
  incumbent
  s" C5.12 an unqualified concrete token cannot batch" ok ;

: b1-custom ( -- )
  0 custom-calls ! ['] custom-gemv is op-matvec-q8_0
  prefill 1 ARCH-BATCH-FB-CUSTOM-OP expect-batch
  custom-calls @ 0> s" B1 custom GEMV actually called" check
  logits-sequential @ logits= s" B1 transparent custom GEMV matches sequential" check
  ." B1 custom_GEMV_calls=" custom-calls @ . cr
  incumbent
  s" B1 unknown custom operation still falls back" ok ;

\ ------------------------------------------------------------------ driver
." === 009I.5A.4 independent probe B (Qwen3.5-0.8B) ===" cr
." --- incumbent and forced-sequential reference ---" cr
prefill 8 ARCH-BATCH-FB-NONE expect-batch
logits-incumbent @ capture-to
s" incumbent" report
prompt-ids 8 1 fb-generate-tokens drop
logits-decode-inc @ capture-to
1 fb-set-batch-size prefill 1 ARCH-BATCH-FB-SEQUENTIAL expect-batch
logits-sequential @ capture-to
s" forced-sequential" report
8 fb-set-batch-size
prefill 8 ARCH-BATCH-FB-NONE expect-batch
logits-incumbent @ logits= s" incumbent prefill is reproducible" check
." --- B2 binding diagnostics ---" cr
kernel-contract-q8  s" q8"  missing-family
kernel-contract-f16 s" f16" missing-family
kernel-contract-bf16 s" bf16" missing-family
s" B2 all nine family x missing-token cases identify family and field" ok
b2-first-failure
b2-pregate
." --- B1 ---" cr
b1-custom
." --- C5 ---" cr
c5-mixed
c5-rowloop-profile
c5-equivalent
c5-opaque-pooled
c5-unqualified-raw

\ ------------------------------------------------------------ logit vectors
Create path-buf 1024 allot
Variable dump-addr  Variable dump-na  Variable dump-nu  Variable to-dir
: dump ( addr name-a name-u -- )
  dump-nu ! dump-na ! dump-addr !
  s" PROBE_OUT" getenv { dir-a dir-u }
  dir-u to-dir !
  dir-u 0= if ."  dump: PROBE_OUT unset" cr exit then
  dir-a path-buf dir-u move
  [char] / path-buf to-dir @ + c!  to-dir @ 1+ to-dir !
  dump-na @ path-buf to-dir @ + dump-nu @ move
  path-buf to-dir @ dump-nu @ + w/o bin create-file throw >r
  dump-addr @ fb-model-vocab 4 * r@ write-file throw
  r> close-file throw
  ."  wrote " path-buf to-dir @ dump-nu @ + type cr ;
logits-incumbent @   s" incumbent-prefill.f32"    dump
logits-sequential @  s" sequential-prefill.f32"   dump
logits-equivalent @  s" equivalent-prefill.f32"   dump
logits-rowloop @     s" rowloop-prefill.f32"      dump
logits-opaque @     s" opaque-prefill.f32"       dump
logits-decode-inc @  s" incumbent-decode.f32"     dump
logits-decode-eq @   s" equivalent-decode.f32"    dump

pool-busy @ 0= s" end: pool released" check
pool-row-plan-active @ 0= s" end: no frozen plan left active" check
fb-close
." 009I5A4_PROBE_B_OK" cr bye
