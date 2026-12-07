\ 009I.5A.4 independent probe C — persistent-state safety on Qwen3.5-0.8B.
\ One process per (case, order). Independent of the 009I.5A.3 fixtures.
\ Required cases: unchanged compatible reuse, incompatible binding change.
\ Review cases: execution-policy mutations that may evade q35m-sig.
require ../../../forthbrain.fs

: check ( flag message-a message-u -- )
  rot if 2drop else ."  FAIL  " type cr abort then ;
: ok ( a u -- ) ."  PASS  " type cr ;

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                   198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
Variable replacement-calls 0 replacement-calls !
Variable bad-calls         0 bad-calls !

: replacement-raw ( W X Y B M K ldy -- )
  1 replacement-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
: unqualified-raw ( W X Y B M K ldy -- )
  1 bad-calls atomic+!@ drop gemm-q8_0-q8_0-raw ;
kernel-contract-q8 CONTRACT-RAW ' replacement-raw TIER-FUSED2 contract-qualify-kernel
' replacement-raw contract-forwarder: state-forwarder

Create path-buf 1024 allot
: dump-logits ( -- )
  s" TEST_LOGITS" getenv { la lu }
  lu 0= if exit then
  la path-buf lu move
  path-buf lu w/o bin create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;

: incumbent ( -- )
  8 forthbrain-parallel-on contract-profile-clear
  ['] gemm-q8_0-q8_0-raw kernel-contract-q8 contract-gemm-raw-xt !
  1 kernel-contract-q8 contract-batch-capable ! ;
: select-raw ( xt -- ) kernel-contract-q8 contract-gemm-raw-xt ! ;
: seed-prefix ( -- )
  prompt-ids 8 1 fb-generate-tokens 1 = s" one pending token emitted" check
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" pending provenance is live" check ;
: one-more ( -- ) 1 fb-continue drop ;
: replay-line ( a u -- )
  type ."  reused=" fb-last-reused-tokens .
  ."  new=" fb-last-new-prompt-tokens .
  ."  full_replay=" fb-last-full-replay? abs .
  ."  reason=" fb-last-replay-reason$ type
  ."  batch=" fb-last-effective-batch .
  ."  fallback=" fb-last-batch-fallback$ type
  ."  raw=" kernel-contract-q8 contract-gemm-raw-xt @ .xt-name
  ."  replacement_calls=" replacement-calls @ .
  ."  bad_calls=" bad-calls @ . cr ;

\ ------------------------------------------------- required: unchanged
: case-unchanged ( -- )
  incumbent
  seed-prefix ['] one-more catch 0= s" compatible pending continuation accepted" check
  seed-prefix prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-full-replay? 0= and
    s" compatible prefix reuse retained" check
  fb-last-effective-batch 8 = s" unchanged configuration keeps effective batch 8" check
  s" unchanged" replay-line dump-logits ;

\ ---------------------------------------------- required: incompatible change
: case-incompatible ( -- )
  incumbent
  seed-prefix ['] one-more catch 0= s" compatible baseline continuation" check
  seed-prefix
  ['] unqualified-raw select-raw
  fb-cache-valid? 0= q35m-sig-matches? 0= and
    s" incompatible binding change invalidates the cached state" check
  ['] one-more catch dup 0<> s" incompatible pending continuation refused" check
  ."  pending_throw=" . cr
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 0= fb-last-new-prompt-tokens 16 = and
    s" no incompatible prefix reused" check
  fb-last-full-replay? s" full replay performed" check
  fb-last-replay-reason$ s" state-invalidated" str= s" replay cause recorded" check
  fb-last-effective-batch 1 = fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = and
    s" incompatible binding falls back" check
  bad-calls @ 0= s" incompatible raw kernel never entered" check
  s" incompatible" replay-line dump-logits ;

\ --------------------------------- review: eligibility flip, same signature
: case-gap-batchcapable ( -- )
  incumbent
  seed-prefix
  0 kernel-contract-q8 contract-batch-capable !
  q35m-ops-batch-compatible? 0= s" batch-capable=0 refuses batching" check
  q35m-sig-matches? s" GAP batch-capable: signature still matches" check
  ['] one-more catch 0= s" GAP batch-capable: pending continuation accepted" check
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" GAP batch-capable: incremental path taken" check
  fb-last-reused-tokens 0> s" GAP batch-capable: prefix reused across the flip" check
  fb-last-effective-batch 1 = s" GAP batch-capable: new tokens sequential" check
  ."  GAP-OBSERVED batch-capable reused=" fb-last-reused-tokens .
    ." new=" fb-last-new-prompt-tokens . cr
  s" gap-batchcapable" replay-line dump-logits ;

: case-gap-qualify ( -- )
  incumbent
  ['] unqualified-raw select-raw
  seed-prefix
  q35m-ops-batch-compatible? 0= s" unqualified raw refuses batching" check
  kernel-contract-q8 CONTRACT-RAW ['] unqualified-raw TIER-FUSED2 contract-qualify-kernel
  q35m-ops-batch-compatible? s" qualification flips the gate to eligible" check
  q35m-sig-matches? s" GAP qualify: signature still matches" check
  ['] one-more catch 0= s" GAP qualify: pending continuation accepted" check
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" GAP qualify: incremental path taken" check
  fb-last-reused-tokens 0> s" GAP qualify: prefix reused across the flip" check
  fb-last-effective-batch 1 <> s" GAP qualify: new tokens batched" check
  ."  GAP-OBSERVED qualify reused=" fb-last-reused-tokens .
    ." new=" fb-last-new-prompt-tokens . cr
  s" gap-qualify" replay-line dump-logits ;

: case-gap-forwarder ( -- )
  incumbent
  ['] state-forwarder select-raw
  seed-prefix
  q35m-ops-batch-compatible? s" registered forwarder is eligible" check
  ['] unqualified-raw ['] state-forwarder >body !
  q35m-ops-batch-compatible? 0= s" retargeted forwarder refuses batching" check
  q35m-sig-matches? s" GAP forwarder: signature still matches" check
  ['] one-more catch 0= s" GAP forwarder: pending continuation accepted" check
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" GAP forwarder: incremental path taken" check
  fb-last-reused-tokens 0> s" GAP forwarder: prefix reused across the retarget" check
  fb-last-effective-batch 1 = s" GAP forwarder: new tokens sequential" check
  ."  GAP-OBSERVED forwarder reused=" fb-last-reused-tokens .
    ." new=" fb-last-new-prompt-tokens . cr
  s" gap-forwarder" replay-line dump-logits ;

\ ------------------------------------------------------- independent fresh
: case-fresh ( -- )
  incumbent
  s" TEST_STATE_CASE" getenv s" incompatible" str= if ['] unqualified-raw select-raw then
  s" TEST_STATE_CASE" getenv s" gap-qualify" str= if
    ['] unqualified-raw select-raw
    kernel-contract-q8 CONTRACT-RAW ['] unqualified-raw TIER-FUSED2 contract-qualify-kernel
  then
  s" TEST_STATE_CASE" getenv s" gap-forwarder" str= if ['] state-forwarder select-raw then
  s" TEST_STATE_CASE" getenv s" gap-batchcapable" str= if
    0 kernel-contract-q8 contract-batch-capable ! then
  prompt-ids 16 0 fb-generate-tokens drop
  s" fresh" replay-line dump-logits ;

: main ( -- )
  s" TEST_STATE_ORDER" getenv s" fresh" str= if case-fresh exit then
  s" TEST_STATE_CASE" getenv s" unchanged" str= if case-unchanged exit then
  s" TEST_STATE_CASE" getenv s" incompatible" str= if case-incompatible exit then
  s" TEST_STATE_CASE" getenv s" gap-batchcapable" str= if case-gap-batchcapable exit then
  s" TEST_STATE_CASE" getenv s" gap-qualify" str= if case-gap-qualify exit then
  s" TEST_STATE_CASE" getenv s" gap-forwarder" str= if case-gap-forwarder exit then
  s" unknown case" abort ;

." === 009I.5A.4 probe C ===" cr
main
pool-busy @ 0= s" end: pool released" check
fb-close
." 009I5A4_PROBE_C_OK" cr bye
