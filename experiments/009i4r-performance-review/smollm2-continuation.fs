\ Compare continuation after a hook replacement with replay under that hook.
require ../../forthbrain.fs

fb-use-portable
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 16 fb-open

: check ( flag a u -- ) rot if 2drop else exception throw then ;
Create input-ids 760 , 123 , 42 , 0 ,
Create mixed-logits fb-model-vocab 4 * allot
Variable observed-hook-calls

: clear-layer-zero ( addr seq blk -- )
  0= if
    fb-model-width * 4 * erase
    1 observed-hook-calls +!
  else 2drop then ;

: fail-after-first-replayed-token ( phase done total -- )
  drop 1 = swap PROGRESS-PREFILL = and if -942 throw then ;

: failed-rebuild ( -- )
  input-ids 3 1 fb-generate-tokens drop
  cgen-pending-tok @ { pending }
  pending 0>= s" baseline has pending non-EOG to continue" check
  ['] fail-after-first-replayed-token fb-set-progress
  ['] fb-rebuild catch -942 = s" rebuild failed after one replayed token" check
  fb-progress-off
  ." SMOLL_FAILED_REBUILD_USED=" fb-context-used .
  ."  CACHE_VALID=" fb-cache-valid? 0<> abs . cr
  1 fb-continue 1 = s" continuation accepted after failed rebuild" check
  fb-context-history { history used }
  ." SMOLL_REBUILD_CONTINUE_USED=" used .
  ."  SECOND_TOKEN_IS_OLD_PENDING=" history cell+ @ pending = abs . cr ;

: run-review ( -- )
  0 fb-set-stream
  fb-sampler-greedy
  input-ids 3 1 fb-generate-tokens 1 = s" baseline emitted one token" check
  cgen-pending-tok @ dup 0>= s" baseline has pending non-EOG" check
  input-ids 3 cells + !
  action-of on-layer-done { old-hook }
  ['] clear-layer-zero is on-layer-done
  fb-cache-valid? s" old KV accepted by architecture before continuation" check
  1 fb-continue 1 = s" continuation accepted after hook change" check
  fb-context-used 4 = s" pending token committed" check
  observed-hook-calls @ 1 = s" new hook ran only on pending token" check
  cgen-logits-buf mixed-logits fb-model-vocab 4 * move
  0 observed-hook-calls !
  input-ids 4 0 fb-generate-tokens drop
  observed-hook-calls @ 4 = s" full replay ran the new hook on all tokens" check
  ." SMOLL_CONTINUE_LOGITS_EQUAL_REPLAY=" mixed-logits fb-model-vocab 4 *
     cgen-logits-buf fb-model-vocab 4 * compare 0= abs . cr
  old-hook is on-layer-done
  failed-rebuild
  fb-close ;

run-review
." SMOLLM2_CONTINUATION_COMPLETE" cr
bye
