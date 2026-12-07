\ Run after forthbrain.fs with REVIEW_MODEL set. Use the real engine entry
\ point to bind the architecture and avoid loading duplicate logical modules.
fb-use-native 2 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
Create original-logits 248320 4 * allot
Variable replacement-calls
Variable rowloop-raw-calls
Variable rowloop-inline-calls

: incumbent-bytes? ( -- flag )
  original-logits fb-model-vocab 4 * cgen-logits-buf over compare 0= ;

: gate. ( a u -- )
  0 rowloop-raw-calls ! 0 rowloop-inline-calls !
  prompt-ids 8 0 fb-generate-tokens drop
  type ."  batch=" fb-last-effective-batch .
  ."  fallback=" fb-last-batch-fallback$ type
  ."  compatible=" q35m-ops-batch-compatible? abs .
  ."  diagnostic=" q35m-gate-diagnostic$ type cr ;

s" incumbent" gate.
fb-last-effective-batch 8 <> throw
cgen-logits-buf original-logits fb-model-vocab 4 * move

0 kernel-contract-q8 contract-gemm-raw-xt !
s" B2 q8 raw absent" gate.
2 forthbrain-parallel-on
0 kernel-contract-f16 contract-gemv-xt !
s" B2 f16 gemv absent" gate.
2 forthbrain-parallel-on
0 kernel-contract-bf16 contract-gemm-single-xt !
s" B2 bf16 single absent" gate.
2 forthbrain-parallel-on

\ Manufacture a different accumulation path from the existing rowloop GEMV:
\ the raw worker ABI must keep the global Y stride (ldy), even for M < ldy.
: review-alt-rowloop-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 rowloop-raw-calls atomic+!@ drop
  B 0 ?do
    W X i K 32 / * 34 * + Y i ldy * 4 * + M K
    gemv-q8_0-q8_0-forth-rowloop
  loop ;
: review-alt-rowloop-single ( W X Y B M K -- )
  1 rowloop-inline-calls atomic+!@ drop
  over review-alt-rowloop-raw ;

: mixed-result. ( -- )
  ."   rowloop_entries=" rowloop-raw-calls @ .
  ."  inline_entries=" rowloop-inline-calls @ .
  ."  incumbent_logits_equal=" incumbent-bytes? abs . cr ;

\ First show the rowloop record is eligible with its explicit profile.
: alt-record ( -- )
  ['] gemv-q8_0-q8_0-forth-rowloop pool-q8-kernel !
  kernel-contract-q8 ['] pool-gemv-q8_0
  ['] review-alt-rowloop-raw ['] review-alt-rowloop-single ['] pool-gemm-q8_0
  pool-q8-kernel s" rowloop" s" rowloop" contract-publish-pooled-fused2
  TIER-ALT-ROWLOOP kernel-contract-q8 contract-tier-field ! ;
alt-record
s" B5 rowloop without profile" gate.
TIER-ALT-ROWLOOP contract-profile!
s" B5 rowloop with profile" gate.
contract-profile-clear

\ Publish the same rowloop GEMMs together with the incumbent FUSED2 GEMV.
: mixed-record ( -- )
  kernel-contract-q8 ['] pool-gemv-q8_0
  ['] review-alt-rowloop-raw ['] review-alt-rowloop-single ['] pool-gemm-q8_0
  pool-q8-kernel s" fused2" s" mixed" contract-publish-pooled-fused2 ;
2 forthbrain-parallel-on
mixed-record
s" C5 fused2 gemv with published rowloop raw and inline" gate.
mixed-result.
2 forthbrain-parallel-on
' review-alt-rowloop-raw kernel-contract-q8 contract-gemm-raw-xt !
s" C5 raw-only substitution" gate.
mixed-result.
2 forthbrain-parallel-on
' review-alt-rowloop-single kernel-contract-q8 contract-gemm-single-xt !
s" C5 inline-only substitution" gate.
mixed-result.
2 forthbrain-parallel-on
' gemv-q8_0-q8_0-forth-rowloop pool-q8-kernel !
s" C5 hidden GEMV substitution without republication" gate.
mixed-record
s" C5 rowloop GEMV republished as fused2" gate.
2 forthbrain-parallel-on
' gemm-q8_0-q8_0-forth-neon is op-matmul-q8_0
s" C5 replacing outer pooled GEMM with direct GEMM" gate.

: q8-forward-mv ( W x Y M K -- ) pool-gemv-q8_0 ;
: q8-forward-mm ( W X Y B M K -- ) 1 replacement-calls +! pool-gemm-q8_0 ;
: equivalent-record ( -- )
  ['] q8-forward-mv is op-matvec-q8_0
  ['] q8-forward-mm is op-matmul-q8_0
  kernel-contract-q8 ['] q8-forward-mv ['] gemm-q8_0-q8_0-raw
  ['] gemm-q8_0-q8_0-forth-neon ['] q8-forward-mm pool-q8-kernel
  s" q8-forward-mv" s" q8-forward-mm" contract-publish-pooled-fused2
  ['] q8-forward-mv pool-q8-kernel contract-register-forwarding ;
2 forthbrain-parallel-on
equivalent-record
s" equivalent registered forwarder" gate.
." replacement_calls=" replacement-calls @ .
."  logits_equal=" incumbent-bytes? abs . cr
fb-close
." FINAL_DEPTH=" depth . cr
bye
