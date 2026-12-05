\ FORTHBrain 009I.4R.1 — SmolLM2 continuation and failed-rebuild remediation.
\ Covers R2 (hook-sensitive continuation) and R3 (failed rebuild accounting).

require ../forthbrain.fs

fb-use-portable
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 16 fb-open

: check ( flag a u -- ) rot if 2drop else exception throw then ;
Create input-ids 760 , 123 , 42 , 0 ,
Create expected-logits fb-model-vocab 4 * allot
Variable observed-hook-calls 0 observed-hook-calls !

: clear-layer-zero ( addr seq blk -- )
  0= if
    fb-model-width * 4 * erase
    1 observed-hook-calls +!
  else 2drop then ;

: fail-after-first-replayed-token ( phase done total -- )
  drop 1 = swap PROGRESS-PREFILL = and if -942 throw then ;

: hook-change-continuation ( -- )
  input-ids 3 1 fb-generate-tokens 1 = s" baseline emitted one token" check
  fb-context-used 3 = s" baseline committed boundary" check
  cgen-pending-tok @ 0>= s" baseline has pending token" check

  \ Unchanged compatible hook: continuation must remain reusable.
  1 fb-continue 1 = s" unchanged hook continuation accepted" check
  fb-context-used 4 = s" unchanged hook continuation advanced" check
  ." SMOLL_UNCHANGED_HOOK_REUSABLE=1" cr

  input-ids 3 1 fb-generate-tokens 1 = s" second baseline emitted one token" check
  action-of on-layer-done { old-hook }
  ['] clear-layer-zero is on-layer-done
  fb-cache-valid? s" old KV is still numerically valid before continuation" check
  1 ['] fb-continue catch { probe-err }
  probe-err 0<> s" changed hook rejects continuation" check
  ." SMOLL_CHANGED_HOOK_CONTINUATION_REJECTED=1" cr

  \ Explicit rebuild under the new hook re-establishes the committed sequence.
  ['] fb-rebuild catch { probe-err }
  probe-err 0= s" explicit rebuild succeeds under new hook" check
  fb-context-used 3 = s" rebuild restored committed boundary" check
  fb-cache-valid? s" rebuild produced valid cache" check
  cgen-pending-tok @ { pending }
  pending 0>= s" rebuild preserved pending token" check
  0 observed-hook-calls !
  1 fb-continue 1 = s" continuation accepted after same-sequence rebuild" check
  fb-context-used 4 = s" rebuilt continuation advanced boundary" check
  observed-hook-calls @ 1 = s" continuation ran new hook only on pending token" check
  cgen-logits-buf expected-logits fb-model-vocab 4 * move

  pending input-ids 3 cells + !
  0 observed-hook-calls !
  input-ids 4 0 fb-generate-tokens drop
  fb-context-used 4 = s" forced replay reached the same boundary" check
  observed-hook-calls @ 4 = s" forced replay ran new hook on all tokens" check
  expected-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0=
    s" rebuilt continuation logits match forced replay" check
  ." SMOLL_REBUILT_CONTINUATION_LOGITS_EQUAL_REPLAY=1" cr
  old-hook is on-layer-done ;

: failed-rebuild-recovery ( -- )
  input-ids 3 1 fb-generate-tokens 1 = s" recovery baseline emitted one token" check
  cgen-pending-tok @ { pending }
  pending 0>= s" recovery baseline has pending token" check
  ['] fail-after-first-replayed-token fb-set-progress
  ['] fb-rebuild catch -942 = s" rebuild failed after one replayed token" check
  fb-progress-off
  fb-context-used 3 = s" failed rebuild restored committed boundary" check
  fb-cache-valid? 0= s" failed rebuild invalidated numerical cache" check
  1 ['] fb-continue catch { probe-err }
  probe-err 0<> s" continuation rejected after failed rebuild" check
  fb-context-history { probe-haddr probe-hlen }
  probe-hlen 3 = s" failed rebuild preserved committed token count" check
  probe-haddr 3 cells input-ids 3 cells compare 0=
    s" failed rebuild preserved committed token history" check
  ." SMOLL_FAILED_REBUILD_RESTORED_BOUNDARY=1" cr

  ['] fb-rebuild catch { probe-err }
  probe-err 0= s" rebuild retry succeeds" check
  fb-cache-valid? s" retry produced valid cache" check
  1 fb-continue 1 = s" continuation accepted after successful retry" check
  fb-context-used 4 = s" successful retry continuation boundary" check
  fb-context-history { probe-haddr probe-hlen }
  probe-hlen 4 = s" retry committed exactly four tokens" check
  probe-haddr 3 cells + @ pending = s" retry history ends with old pending token" check
  cgen-logits-buf expected-logits fb-model-vocab 4 * move

  pending input-ids 3 cells + !
  input-ids 4 0 fb-generate-tokens drop
  expected-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0=
    s" recovered continuation logits match forced full replay" check
  fb-context-history { probe-haddr probe-hlen }
  probe-hlen 4 = s" forced replay committed four tokens" check
  probe-haddr 4 cells input-ids 4 cells compare 0=
    s" recovered history matches forced replay sequence" check
  ." SMOLL_FAILED_REBUILD_RECOVERY_MATCHES_REPLAY=1" cr ;

: run-review ( -- )
  0 fb-set-stream
  fb-sampler-greedy
  hook-change-continuation
  failed-rebuild-recovery
  fb-close ;

run-review
." 009I4R1_SMOLLM2_OK" cr
bye
