\ 009I.5A.1 — AFTER-correction verification probe.
\ Uses the corrected publisher signature (slot argument) and explicit forwarding
\ registration for the valid registered alternative. Asserts corrected behavior.
: assert ( f a u -- ) rot if 2drop else exception throw then ;

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 320 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create input-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                 198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
Create first-logits 248320 4 * allot

Variable alt-matmul-calls
Variable changed-raw-calls

: review-q8-mv ( W x y M K -- ) pool-gemv-q8_0 ;
: review-q8-mm ( W X Y B M K -- ) 1 alt-matmul-calls +! pool-gemm-q8_0 ;
: review-bf16-mv ( W x y M K -- ) pool-gemv-bf16 ;
: review-bf16-mm ( W X Y B M K -- ) 1 alt-matmul-calls +! pool-gemm-bf16 ;

: incumbent ( -- ) contract-profile-clear 8 forthbrain-parallel-on ;
: .xt ( xt -- ) ?dup if .xt-name else ." zero" then space ;
: cases. ( a u -- )
  ." CASE " type
  ."  q8_mv=" action-of op-matvec-q8_0 .xt
  ."  q8_mm=" action-of op-matmul-q8_0 .xt
  ."  q8_pool_mv=" pool-q8-kernel @ .xt
  ."  q8_tier=" kernel-contract-q8 contract-tier-field @ .
  ."  eff=" fb-last-effective-batch .
  ."  fallback=" fb-last-batch-fallback$ type
  ."  compatible=" q35m-ops-batch-compatible? abs .
  ."  diag=" q35m-gate-diagnostic$ type
  ."  alt_matmul_calls=" alt-matmul-calls @ . cr ;

: trial ( a u -- )
  0 alt-matmul-calls !
  input-ids 8 0 fb-generate-tokens drop cases. ;

\ ---- gate fail-closed cases (all must be B=1 / custom-op now) ----
: gate-cases ( -- )
  s" incumbent" trial
  fb-last-effective-batch 8 = s" incumbent eff=8" assert
  incumbent
  ['] gemv-q8_0-q8_0-forth-rowloop pool-q8-kernel !
  s" unregistered_hidden_q8_gemv" trial
  fb-last-effective-batch 1 = s" hidden q8 gemv falls back" assert
  incumbent
  ['] gemv-bf16-f32-forth-rowloop pool-bf16-kernel !
  s" unregistered_hidden_gemv" trial
  fb-last-effective-batch 1 = s" hidden bf16 gemv falls back" assert
  incumbent
  ['] gemv-q8_0-q8_0-forth-rowloop is op-matvec-q8_0
  kernel-contract-q8 ['] gemv-q8_0-q8_0-forth-rowloop ['] gemm-q8_0-q8_0-raw
  ['] gemm-q8_0-q8_0-forth-neon ['] pool-gemm-q8_0 pool-q8-kernel
  s" gemv-q8_0-q8_0-forth-fused2" s" mixed" contract-publish-pooled-fused2
  s" mixed_pair_claimed_fused2" trial
  fb-last-effective-batch 1 = s" mixed rowloop/FUSED2 pair refused" assert
  incumbent
  ['] gemm-bf16-f32-forth-neon is op-matmul-bf16
  s" concrete_single_bypasses_pooled_record" trial
  fb-last-effective-batch 1 = s" inline concrete cannot substitute pooled op" assert
  incumbent
  TIER-ALT-BINARY64 kernel-contract-bf16 contract-tier-field !
  s" changed_tier_inplace" trial
  fb-last-effective-batch 8 = s" tier->ALT-BINARY64 still eligible" assert
  incumbent
  0 kernel-contract-bf16 contract-gemm-raw-xt !
  s" incomplete_record" trial
  fb-last-effective-batch 1 = s" incomplete record refuses" assert
  q35m-ops-batch-compatible? 0=
  q35m-gate-diagnostic$ s" bf16" search nip nip 0<> s" incomplete-record diagnostic names bf16" assert
  incumbent ;

\ ---- valid registered replacement stays eligible (forwarding declared) ----
: variant-cases ( -- )
  incumbent
  ['] review-q8-mv is op-matvec-q8_0
  ['] review-q8-mm is op-matmul-q8_0
  kernel-contract-q8 ['] review-q8-mv ['] gemm-q8_0-q8_0-raw
  ['] gemm-q8_0-q8_0-forth-neon ['] review-q8-mm pool-q8-kernel
  s" review-q8-mv" s" review-q8-mm" contract-publish-pooled-fused2
  ['] review-q8-mv pool-q8-kernel contract-register-forwarding
  s" equivalent_q8_alternative" trial
  fb-last-effective-batch 8 = s" registered alternative keeps eff=8" assert
  alt-matmul-calls @ 0> s" alternative matmul actually ran" assert
  incumbent ;

\ ---- persistent-state invalidation (D2) ----
: state. ( a u -- )
  ." STATE " type
  ."  valid=" fb-cache-valid? abs .
  ."  sig=" q35m-sig-matches? abs .
  ."  used=" fb-context-used .
  ."  pending=" cgen-pending-tok @ .
  ."  boundary=" cgen-pending-len @ . cr ;

: continue-one ( -- ) 1 fb-continue drop ;
: pending-rejected ( -- f ) ['] continue-one catch 0<> ;
: seed-state ( -- )
  input-ids 8 1 fb-generate-tokens 1 = s" seed emitted one token" assert
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" live pending boundary" assert ;

: replay. ( a u -- )
  ." REUSE " type ."  reused=" fb-last-reused-tokens .
  ."  replay=" fb-last-full-replay? abs . ."  reason=" fb-last-replay-reason$ type cr ;

: logits-diff ( -- n )
  0 fb-model-vocab 4 * 0 do
    first-logits i + c@ cgen-logits-buf i + c@ <> if 1+ then
  loop ;

: changed-q8-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 changed-raw-calls atomic+!@ drop
  W X Y B M K ldy gemm-q8_0-q8_0-raw
  B 0 ?do
    M 0 ?do
      Y j ldy * i + 4 * + dup sf@ 0.025e f+ sf!
    loop
  loop ;

: raw-state ( -- )
  incumbent seed-state
  ['] changed-q8-raw kernel-contract-q8 contract-gemm-raw-xt !
  s" changed_raw_only" state.
  fb-cache-valid? 0= s" raw change invalidates cache" assert
  ." PENDING changed_raw_only rejected=" pending-rejected abs . cr
  pending-rejected s" pending continuation rejected after raw change" assert
  \ replay under the new binding must be a full replay, zero reuse
  incumbent seed-state
  0 changed-raw-calls !
  ['] changed-q8-raw kernel-contract-q8 contract-gemm-raw-xt !
  input-ids 16 0 fb-generate-tokens-incremental drop
  s" changed_raw_only" replay.
  fb-last-reused-tokens 0 = s" zero tokens reused after raw change" assert
  fb-last-full-replay? s" full replay forced after raw change" assert
  changed-raw-calls @ 0> s" replay executed under the new binding" assert
  ." CHANGED_RAW calls_during_suffix=" changed-raw-calls @ . cr
  \ byte identity vs an independent fresh replay under the SAME new binding
  cgen-logits-buf first-logits fb-model-vocab 4 * move
  input-ids 16 0 fb-generate-tokens drop
  ." COMPARE raw_reuse_vs_fresh_bytes_differ=" logits-diff . cr
  logits-diff 0 = s" replay matches an independent fresh replay under the new binding" assert
  \ restoring the incumbent binding (republish) restores incremental reuse
  incumbent
  input-ids 16 0 fb-generate-tokens drop
  input-ids 16 0 fb-generate-tokens-incremental drop
  s" restored_incumbent" replay.
  fb-last-reused-tokens 16 = s" restored incumbent reuses the whole prefix" assert
  incumbent ;

\ ---- profile VALUE invalidation (D2) ----
: profile-state ( -- )
  incumbent seed-state
  TIER-ALT-ROWLOOP kernel-contract-bf16 contract-tier-field !
  TIER-ALT-ROWLOOP contract-profile!
  seed-state
  0 kernel-contract-profile !
  s" changed_profile" state.
  fb-cache-valid? 0= s" profile value change invalidates cache" assert
  pending-rejected s" pending rejected after profile change" assert
  incumbent ;

gate-cases
variant-cases
raw-state
profile-state
fb-close
." AFTER_VERIFY_COMPLETE" cr
bye