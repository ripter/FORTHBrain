\ gforth-fast forthbrain.fs production.fs with REVIEW_MODEL and FORTHBRAIN_LIBDIR.
: assert ( f a u -- ) rot if 2drop else exception throw then ;
fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create input-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                 198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
Create first-logits 248320 4 * allot

Variable alt-matmul-calls
Variable changed-raw-calls
: review-bf16-mv ( W x y M K -- ) pool-gemv-bf16 ;
: review-bf16-mm ( W X Y B M K -- ) 1 alt-matmul-calls +! pool-gemm-bf16 ;
: review-bf16-prep ( input scratch K -- prepared ) bf16-prepare-f32 ;
: review-q8-mv ( W x y M K -- ) pool-gemv-q8_0 ;
: review-q8-mm ( W X Y B M K -- ) 1 alt-matmul-calls +! pool-gemm-q8_0 ;
: review-layer-hook ( addr n layer -- ) 2drop drop ;

: incumbent ( -- ) contract-profile-clear 8 forthbrain-parallel-on ;
: .xt ( xt -- ) ?dup if .xt-name else ." zero" then space ;
: cases. ( a u -- )
  ." CASE " type
  ."  bf16_mv=" action-of op-matvec-bf16 .xt
  ."  bf16_mm=" action-of op-matmul-bf16 .xt
  ."  bf16_pool_mv=" pool-bf16-kernel @ .xt
  ."  bf16_gemm_single=" kernel-contract-bf16 contract-gemm-single-xt @ .xt
  ."  bf16_gemm_raw=" kernel-contract-bf16 contract-gemm-raw-xt @ .xt
  ."  bf16_tier=" kernel-contract-bf16 contract-tier-field @ .
  ."  profile=" kernel-contract-profile @ .
  ."  bf16_prep=" action-of op-bf16-prepare .xt
  ."  bf16_batch_prep=" action-of op-bf16-prepare-batch .xt
  ."  q8_mv=" action-of op-matvec-q8_0 .xt
  ."  q8_mm=" action-of op-matmul-q8_0 .xt
  ."  q8_pool_mv=" pool-q8-kernel @ .xt
  ."  q8_gemm_single=" kernel-contract-q8 contract-gemm-single-xt @ .xt
  ."  q8_gemm_raw=" kernel-contract-q8 contract-gemm-raw-xt @ .xt
  ."  q8_tier=" kernel-contract-q8 contract-tier-field @ .
  ."  f16_mv=" action-of op-matvec-f16 .xt
  ."  f16_mm=" action-of op-matmul-f16 .xt
  ."  f16_pool_mv=" pool-f16-kernel @ .xt
  ."  f16_gemm_single=" kernel-contract-f16 contract-gemm-single-xt @ .xt
  ."  f16_gemm_raw=" kernel-contract-f16 contract-gemm-raw-xt @ .xt
  ."  f16_tier=" kernel-contract-f16 contract-tier-field @ .
  ."  workers=" fb-worker-count .
  ."  eff=" fb-last-effective-batch .
  ."  fallback=" fb-last-batch-fallback$ type
  ."  compatible=" q35m-ops-batch-compatible? abs .
  ."  alternative_matmul_calls=" alt-matmul-calls @ . cr ;

: trial ( a u -- )
  0 alt-matmul-calls !
  input-ids 8 0 fb-generate-tokens drop cases. ;

: logits-diff ( -- n )
  0 fb-model-vocab 4 * 0 do
    first-logits i + c@ cgen-logits-buf i + c@ <> if 1+ then
  loop ;

: alternate ( -- )
  ['] review-bf16-mv is op-matvec-bf16
  ['] review-bf16-mm is op-matmul-bf16
  kernel-contract-bf16 ['] review-bf16-mv ['] gemm-bf16-f32-raw
  ['] gemm-bf16-f32-forth-neon ['] review-bf16-mm
  s" review-bf16-mv" s" review-bf16-mm" contract-publish-pooled-fused2 ;

: cases ( -- )
  s" incumbent" trial
  cgen-logits-buf first-logits fb-model-vocab 4 * move
  ['] review-q8-mv is op-matvec-q8_0
  ['] review-q8-mm is op-matmul-q8_0
  kernel-contract-q8 ['] review-q8-mv ['] gemm-q8_0-q8_0-raw
  ['] gemm-q8_0-q8_0-forth-neon ['] review-q8-mm
  s" review-q8-mv" s" review-q8-mm" contract-publish-pooled-fused2
  s" equivalent_q8_alternative" trial
  ." COMPARE equivalent_q8_bytes_differ=" logits-diff . cr
  incumbent
  ['] gemv-q8_0-q8_0-forth-rowloop pool-q8-kernel !
  s" unregistered_hidden_q8_gemv" trial
  incumbent
  alternate
  s" equivalent_bf16_alternative" trial
  ['] gemm-bf16-f32-forth-neon is op-matmul-bf16
  s" concrete_single_bypasses_pooled_record" trial
  ['] pool-gemm-bf16 is op-matmul-bf16
  s" operations_from_different_pairs" trial
  incumbent
  ['] review-bf16-mv is op-matvec-bf16
  s" unknown_op" trial
  incumbent
  ['] review-bf16-prep is op-bf16-prepare
  s" changed_prepare" trial
  ['] bf16-prepare-f32 is op-bf16-prepare
  ['] gemv-bf16-f32-forth-rowloop pool-bf16-kernel !
  s" unregistered_hidden_gemv" trial
  incumbent
  ['] gemv-q8_0-q8_0-forth-rowloop is op-matvec-q8_0
  kernel-contract-q8 ['] gemv-q8_0-q8_0-forth-rowloop ['] gemm-q8_0-q8_0-raw
  ['] gemm-q8_0-q8_0-forth-neon ['] pool-gemm-q8_0
  s" gemv-q8_0-q8_0-forth-fused2" s" mixed" contract-publish-pooled-fused2
  s" mixed_pair_claimed_fused2" trial
  TIER-ALT-ROWLOOP kernel-contract-q8 contract-tier-field !
  s" spoofed_diagnostic_name" trial
  TIER-ALT-ROWLOOP contract-profile!
  s" explicit_rowloop_profile" trial
  TIER-EXPERIMENTAL kernel-contract-q8 contract-tier-field !
  s" experimental_with_profile" trial
  incumbent
  0 kernel-contract-bf16 contract-gemm-raw-xt !
  s" incomplete_record" trial
  incumbent
  0 kernel-contract-bf16 contract-pool-safe !
  s" pool_unsafe_gate" trial
  incumbent
  0 kernel-contract-bf16 contract-worker-invariant !
  s" worker_variant_gate" trial
  incumbent
  s" restored" trial ;

: state. ( a u -- )
  ." STATE " type
  ."  valid=" fb-cache-valid? abs .
  ."  sig=" q35m-sig-matches? abs .
  ."  used=" fb-context-used .
  ."  pending=" cgen-pending-tok @ .
  ."  boundary=" cgen-pending-len @ .
  ."  partition=" pool-partition-identity .xt
  ."  nw=" fb-worker-count . ."  nw_key=" pool-partition-compat-nw . cr ;

: continue-one ( -- ) 1 fb-continue drop ;
: pending-rejected ( -- f ) ['] continue-one catch 0<> ;
: seed-state ( -- )
  input-ids 8 1 fb-generate-tokens 1 = s" seed emitted one token" assert
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" live pending boundary" assert ;

: replay. ( a u -- )
  ." REUSE " type ."  reused=" fb-last-reused-tokens .
  ."  replay=" fb-last-full-replay? abs . ."  reason=" fb-last-replay-reason$ type cr ;

: compare-to-full ( -- n )
  cgen-logits-buf first-logits fb-model-vocab 4 * move
  input-ids 16 0 fb-generate-tokens drop
  logits-diff ;

: changed-q8-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 changed-raw-calls atomic+!@ drop
  W X Y B M K ldy gemm-q8_0-q8_0-raw
  B 0 ?do
    M 0 ?do
      Y j ldy * i + 4 * + dup sf@ 0.025e f+ sf!
    loop
  loop ;

: check-state ( -- )
  seed-state s" incumbent" state.
  ['] review-bf16-mv is op-matvec-bf16
  s" changed_operation" state.
  ." PENDING changed_operation rejected=" pending-rejected abs . cr
  input-ids 16 0 fb-generate-tokens-incremental drop
  s" changed_operation" replay.
  ." COMPARE change_replay_bytes_differ=" compare-to-full . cr
  incumbent seed-state
  TIER-ALT-BINARY64 kernel-contract-bf16 contract-tier-field !
  s" changed_tier" state.
  incumbent seed-state
  ['] review-layer-hook is q35m-layer-hook
  s" changed_hook" state.
  s" hook_active" trial
  ['] q35m-noop-layer-hook is q35m-layer-hook
  seed-state
  3 fb-set-workers s" align4_workers_8_to_3" state.
  input-ids 16 0 fb-generate-tokens-incremental drop
  s" align4_workers_8_to_3" replay.
  ['] partition-uniform pool-set-partitioner s" changed_partitioner" state.
  ['] partition-align4 pool-set-partitioner
  incumbent seed-state
  cgen-pending-tok @ 0 arch-step
  ." PENDING advanced_boundary rejected=" pending-rejected abs . cr
  incumbent
  TIER-ALT-ROWLOOP kernel-contract-bf16 contract-tier-field !
  TIER-ALT-ROWLOOP contract-profile!
  seed-state
  contract-profile-clear s" changed_profile" state.
  ." PROFILE eligible_after_clear=" q35m-ops-batch-compatible? abs .
  ."  pending_rejected=" pending-rejected abs . cr
  incumbent seed-state
  ['] changed-q8-raw kernel-contract-q8 contract-gemm-raw-xt !
  s" changed_raw_only" state.
  ." PENDING changed_raw_only rejected=" pending-rejected abs . cr
  \ Fresh state under incumbent, then change only the actual raw dispatch token.
  incumbent seed-state
  0 changed-raw-calls !
  ['] changed-q8-raw kernel-contract-q8 contract-gemm-raw-xt !
  input-ids 16 0 fb-generate-tokens-incremental drop
  s" changed_raw_only" replay.
  ." CHANGED_RAW calls_during_suffix=" changed-raw-calls @ . cr
  ." COMPARE raw_reuse_vs_fresh_bytes_differ=" compare-to-full . cr
  incumbent ;

cases
check-state
fb-close
." PRODUCTION_OBSERVATIONS_COMPLETE" cr
bye
