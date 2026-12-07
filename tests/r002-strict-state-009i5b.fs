\ FORTHBrain 009I.5B — persistent-state and batch-size parity driver for the
\ strict-parity candidate selection.
\
\ Mirrors the 009I.5A.5 driver structure. Each case runs the real production
\ entry points (fb-generate-tokens / fb-generate-tokens-incremental) and writes
\ the complete logit vector for byte comparison.
\
\ Cases (TEST_STATE_CASE):
\   unchanged     incumbent control; incremental reuse expected.
\   cand          incumbent prefix, then candidate selected mid-sequence:
\                 signature mismatch -> cache invalidated -> pending
\                 continuation refused -> full replay, byte-identical to fresh.
\   cand-fresh    candidate selected before any inference (clean candidate run).
\ TEST_STATE_BATCH selects the requested prefill chunk size (default 8).
\ TEST_STATE_ORDER: incremental | fresh.

require ../forthbrain.fs

: check ( flag a u -- ) rot 0= if type cr abort" 009I5B CHECK FAILED" else 2drop then ;

s" TEST_STATE_CASE" getenv 2constant state-case
s" TEST_STATE_ORDER" getenv 2constant state-order
: state-batch$ ( -- a u )
  s" TEST_STATE_BATCH" getenv dup 0= if 2drop s" 8" then ;
state-batch$ 2constant state-batch

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                   198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,

: env-int-parse ( a u -- n ) 0 0 2swap >number nip 0= if d>s else 2drop 8 then ;

fb-use-native 8 fb-set-workers state-batch env-int-parse fb-set-batch-size

s" REVIEW_LARGE" getenv s" 1" str= [IF]
  s" REVIEW_MODEL" getenv 64 fb-open-experimental-27b
[ELSE]
  s" REVIEW_MODEL" getenv 64 fb-open
[THEN]
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

\ Candidate selection helpers.
\ select-candidate ( -- )   selection + signature re-snapshot: subsequent runs
\                           are clean candidate runs (no replay).
\ bind-candidate ( -- )     selection only: the saved signature still records
\                           the incumbent bindings, so the next inference must
\                           detect the mismatch and replay (selection change).
: select-candidate ( -- )
  s" forthbrain-parallel-r002-strict" find-name dup 0= if
    2drop s" strict backend word missing" exception throw
  then
  8 swap name>interpret execute
  fb-reset ;

: bind-candidate ( -- )
  s" forthbrain-parallel-r002-strict" find-name dup 0= if
    2drop s" strict backend word missing" exception throw
  then
  8 swap name>interpret execute ;

: select-incumbent ( -- )
  s" forthbrain-parallel-on" find-name dup 0= if
    2drop s" backend word missing" exception throw
  then
  8 swap name>interpret execute
  fb-reset ;

\ Initial policy: any case that must START with the candidate selects it here.
: initial-policy ( -- )
  state-case s" cand-fresh" str= if select-candidate then ;

\ Final policy: applied mid-sequence for the `cand` case (no re-snapshot).
: final-policy ( -- )
  state-case s" cand" str= if bind-candidate then ;

\ One decoding step for the pending-continuation check only.
: one-more ( -- ) 1 fb-continue drop ;

: run-incremental ( -- )
  prompt-ids 8 1 fb-generate-tokens 1 = s" pending token created" check
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" pending provenance is live" check
  final-policy
  q35m-sig-matches? { matches }
  fb-cache-valid? { valid }
  ['] one-more catch { pending-error }
  ." COMPAT signature=" matches abs . ." cache=" valid abs . ." pending_throw=" pending-error . cr
  state-case s" cand" str= { is-cand }
  is-cand if
    matches 0= valid 0= and pending-error 0<> and
      s" selection change invalidates cache and pending continuation" check
  then
  prompt-ids 16 0 fb-generate-tokens-incremental drop
  is-cand if
    fb-last-reused-tokens 0= fb-last-new-prompt-tokens 16 = and fb-last-full-replay? and
      s" replay recomputes the whole prompt under the new policy" check
    fb-last-replay-reason$ s" state-invalidated" str= s" replay records invalid state" check
  then ;

: run-fresh ( -- )
  final-policy
  prompt-ids 16 0 fb-generate-tokens drop ;

: finish ( -- )
  ." STATE reused=" fb-last-reused-tokens . ." new=" fb-last-new-prompt-tokens .
  ." full_replay=" fb-last-full-replay? abs . ." reason=" fb-last-replay-reason$ type
  ."  req_batch=" state-batch type
  ."  batch=" fb-last-effective-batch . ." fallback=" fb-last-batch-fallback$ type cr
  \ Candidate configurations must remain batch-eligible at their worker count,
  \ except when a batch of 1 is explicitly requested (sequential mode).
  state-case s" unchanged" str= 0= state-batch env-int-parse 1 > and if
    fb-last-effective-batch 1 > s" candidate keeps batched prefill" check
  then
  fb-cache-valid? pool-busy @ 0= and s" run leaves usable neural state and an idle pool" check
  s" TEST_LOGITS" getenv w/o bin create-file throw >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw r> close-file throw
  fb-close depth 0= s" stack balanced" check
  ." 009I5B_STATE_OK case=" state-case type ."  batch=" state-batch type ."  order=" state-order type cr ;

initial-policy
state-order s" fresh" str= [IF] run-fresh [ELSE] run-incremental [THEN]
finish bye