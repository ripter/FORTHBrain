\ Read-only 0.8B engine exercise. No mutation of mapped weights.
require ../../../forthbrain.fs
s" FORTHBRAIN_QWEN35_08B" getenv 16 fb-open
: .field ( n -- ) 0 .r cr ;
Create review-ids 9419 ,
Variable fail-head
Variable silu-calls
' op-matvec-f16 defer@ Constant saved-f16
: sometimes-fail { w x y m k -- }
  m q35m-vocab = fail-head @ and if -777 throw then
  w x y m k saved-f16 execute ;
: observe-silu 1 silu-calls +! silu-mul-f32 ;
' sometimes-fail is op-matvec-f16
' observe-silu is op-silu-mul
fb-reset fb-sampler-greedy false fb-set-stream
review-ids 1 1 fb-generate-tokens drop
." length_before=" fb-context-used .field
." pending_before=" cgen-pending-tok @ .field
." silu_calls=" silu-calls @ .field
true fail-head !
: advance 1 fb-continue drop ;
." projection_exception=" ' advance catch .field
." length_after_error=" fb-context-used .field
." pending_after_error=" cgen-pending-tok @ .field
." valid_after_error=" fb-cache-valid? .field
false fail-head !
advance
: .history fb-context-history 0 ?do dup i cells + @ . loop drop cr ;
." history_after_retry=" .history
q35r-reset
." length_after_component_reset=" fb-context-used .field
." recurrent_length=" q35r-length .field
." valid_after_component_reset=" fb-cache-valid? .field
\ Switch a parameter without replacing its hook. Rebuild should preserve the
\ committed IDs even if the intervention rejects the first replayed token.
Variable reject-conv
: policy-hook ( a n -- ) 2drop reject-conv @ if -888 throw then ;
' policy-hook is q35r-conv-hook
fb-rebuild
true reject-conv !
." valid_after_policy_change=" fb-cache-valid? .field
." length_before_failed_rebuild=" fb-context-used .field
." hook_exception_preserved=" ' fb-rebuild catch -888 = .field
." length_after_failed_rebuild=" fb-context-used .field
." valid_after_failed_rebuild=" fb-cache-valid? .field
16 q35m-alloc
." realloc_ready=" q35m-ready? .field
." realloc_embedding_present=" q35m-tok-data 0<> .field
." realloc_norm_present=" q35m-norm-data 0<> .field
fb-close bye
