\ 009I.5A.6 — assignment-local adaptation of the archived 009I.5A.4 probe C.
\
\ Base: experiments/009i5a4-final-contract-verification/probes/probe-c-persistent-state.fs
\ (independent reproduction tool). Same prompt, same sentinel kernels, same
\ production entry points (fb-generate-tokens, fb-continue,
\ fb-generate-tokens-incremental, q35m-ops-batch-compatible?, q35m-sig-matches?,
\ fb-cache-valid?). No production code is modified.
\
\ Adaptations, all confined to this scratch file:
\   1. The three F-1 cases invert their expectations: the corrected signature
\      must now MISMATCH, the cache must be invalid, the pending continuation
\      must throw, and the replay must recompute the whole prompt.
\   2. The `unchanged` case additionally registers a dormant qualification in
\      the final policy, so "unchanged retains incremental reuse" is tested
\      against a real non-active configuration write.
\   3. A `forwarded-gemv` case (FUSED2 -> rowloop forwarder retarget) is added
\      using the fixture published by 009I.5A.5; it is the numerically
\      non-benign control for the F-1 class.
\   4. Every case prints one machine-readable RESULT line and dumps the full
\      logit vector to TEST_LOGITS.
require ../../../forthbrain.fs

: check ( flag message-a message-u -- )
  rot if 2drop else ."  FAIL  " type cr abort then ;

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

s" TEST_STATE_CASE" getenv 2constant state-case
s" TEST_STATE_ORDER" getenv 2constant state-order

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
' gemv-q8_0-q8_0-forth-fused2 contract-forwarder: state-gemv

: incumbent ( -- )
  8 forthbrain-parallel-on contract-profile-clear
  ['] gemm-q8_0-q8_0-raw kernel-contract-q8 contract-gemm-raw-xt !
  1 kernel-contract-q8 contract-batch-capable ! ;
: select-raw ( xt -- ) kernel-contract-q8 contract-gemm-raw-xt ! ;

: is-case ( a u -- flag ) state-case str= ;

: initial-policy ( -- )
  s" gap-qualify" is-case if ['] unqualified-raw select-raw then
  s" gap-forwarder" is-case if ['] state-forwarder select-raw then
  s" forwarded-gemv" is-case if
    ['] state-gemv dup pool-q8-kernel ! kernel-contract-q8 contract-conc-gemv-xt !
  then ;

: final-policy ( -- )
  s" gap-batchcapable" is-case if 0 kernel-contract-q8 contract-batch-capable ! then
  s" gap-qualify" is-case if
    kernel-contract-q8 CONTRACT-RAW ['] unqualified-raw TIER-FUSED2 contract-qualify-kernel then
  s" incompatible" is-case if ['] unqualified-raw select-raw then
  s" gap-forwarder" is-case if ['] unqualified-raw ['] state-forwarder >body ! then
  s" forwarded-gemv" is-case if
    ['] gemv-q8_0-q8_0-forth-rowloop ['] state-gemv >body ! then
  s" unchanged" is-case if
    kernel-contract-q8 CONTRACT-RAW ['] unqualified-raw TIER-FUSED2 contract-qualify-kernel then ;

: unchanged? ( -- flag ) s" unchanged" is-case ;
: qualify?   ( -- flag ) s" gap-qualify" is-case ;
\ Final gate must be eligible for the unchanged policy and for the newly
\ qualified equivalent replacement; every other case must fall back.
: final-gate-expected ( -- flag ) unchanged? qualify? or ;
: initial-gate-expected ( -- flag ) qualify? 0= ;

: seed-prefix ( -- )
  prompt-ids 8 1 fb-generate-tokens 1 = s" one pending token emitted" check
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" pending provenance is live" check ;
: one-more ( -- ) 1 fb-continue drop ;

Create path-buf 1024 allot
: dump-logits ( -- )
  s" TEST_LOGITS" getenv { la lu }
  lu 0= if exit then
  la path-buf lu move
  path-buf lu w/o bin create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;

Variable sig-match 0 sig-match !
Variable cache-ok  0 cache-ok !
Variable pending-e 0 pending-e !
Variable gate-ok   0 gate-ok !
Variable ran-fresh 0 ran-fresh !

: read-gate ( -- )
  q35m-ops-batch-compatible? 0<> gate-ok ! ;

: run-incremental ( -- )
  initial-gate-expected read-gate gate-ok @ =
    s" initial policy gate as documented" check
  seed-prefix
  ['] one-more catch 0= s" compatible baseline continuation accepted" check
  seed-prefix
  final-policy
  read-gate final-gate-expected gate-ok @ =
    s" final gate as documented" check
  q35m-sig-matches? 0<> sig-match !  fb-cache-valid? 0<> cache-ok !
  ['] one-more catch pending-e !
  unchanged? if
    sig-match @ s" unchanged: signature still matches" check
    cache-ok @ s" unchanged: cache still valid" check
    pending-e @ 0= s" unchanged: pending continuation accepted" check
  else
    sig-match @ 0= s" changed policy: signature mismatches" check
    cache-ok @ 0= s" changed policy: cached state invalidated" check
    pending-e @ 0<> s" changed policy: pending continuation refused" check
  then
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  unchanged? if
    fb-last-full-replay? 0= fb-last-reused-tokens 0> and
      s" unchanged: incremental prefix reuse retained" check
    fb-last-effective-batch 1 > fb-last-batch-fallback ARCH-BATCH-FB-NONE = and
      s" unchanged: batched prefill retained" check
    bad-calls @ 0= s" unchanged: dormant kernel never entered" check
  else
    fb-last-reused-tokens 0= fb-last-new-prompt-tokens 16 = and
      s" changed policy: no incompatible prefix reused" check
    fb-last-full-replay? s" changed policy: full replay performed" check
    fb-last-replay-reason$ s" state-invalidated" str=
      s" changed policy: replay cause recorded" check
    qualify? if
      fb-last-effective-batch 8 = fb-last-batch-fallback ARCH-BATCH-FB-NONE = and
        s" qualified equivalent replacement retains batching" check
      bad-calls @ 0> s" the newly qualified kernel runs" check
    else
      fb-last-effective-batch 1 = fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = and
        s" changed policy: sequential fallback" check
      bad-calls @ 0= s" unqualified kernel never entered" check
    then
  then ;

: run-fresh ( -- )
  initial-policy final-policy
  read-gate final-gate-expected gate-ok @ =
    s" fresh final gate as documented" check
  prompt-ids 16 0 fb-generate-tokens drop
  fb-last-reused-tokens 0= fb-last-full-replay? and
    s" fresh order really evaluated the whole prompt from scratch" check ;

: report ( -- )
  ." RESULT case=" state-case type ."  order=" state-order type
  ."  path=" ran-fresh @ if s" fresh" else s" incremental" then type
  ."  gate=" gate-ok @ .
  ."  signature=" sig-match @ . ."  cache=" cache-ok @ .
  ."  pending_throw=" pending-e @ .
  ."  reused=" fb-last-reused-tokens . ."  new=" fb-last-new-prompt-tokens .
  ."  full_replay=" fb-last-full-replay? abs . ."  reason=" fb-last-replay-reason$ type
  ."  batch=" fb-last-effective-batch . ."  fallback=" fb-last-batch-fallback$ type
  ."  replacement_calls=" replacement-calls @ . ."  bad_calls=" bad-calls @ . cr ;

: main ( -- )
  incumbent
  state-order s" fresh" str= if -1 ran-fresh ! run-fresh
  else initial-policy run-incremental then
  report dump-logits ;

." === 009I.5A.6 corrected-expectation probe ===" cr
main
pool-busy @ 0= s" end: pool released" check
fb-close
." 009I5A6_PROBE_OK" cr bye
