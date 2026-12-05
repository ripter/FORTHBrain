\ Experiment 009I.4D Milestone C — SmolLM2 Sequential Fallback & Intervention Regression.
\ Verifies that conventional Llama/SmolLM2 transformer execution remains 0-byte-diff
\ correct and reports `arch-sequential` when configured batch size > 1, including
\ active SwiGLU intervention via src/act-probe.fs.

require ../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;

Create sm-ids 16 cells allot
Create sm-ref-lo 200000 allot
Create sm-ref-gen 16 cells allot

: init-sm-ids ( -- )
  1 sm-ids 0 cells + !     450 sm-ids 1 cells + !   3437 sm-ids 2 cells + !
  310 sm-ids 3 cells + !   278 sm-ids 4 cells + !   1904 sm-ids 5 cells + !
  338 sm-ids 6 cells + !   29889 sm-ids 7 cells + ! 315 sm-ids 8 cells + ! ;

: run-smollm2-batch-reg ( -- )
  init-sm-ids
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 128 fb-open
  fb-sampler-greedy  0 fb-set-stream

  1 fb-set-batch-size
  sm-ids 9 4 fb-generate-tokens { ng1 }
  fb-last-effective-batch 1 = s" smollm2 B=1 eff=1" check
  fb-last-batch-fallback$ s" batch-size-1" str= s" smollm2 B=1 reason" check
  cgen-logits-buf sm-ref-lo fb-model-vocab 4 * move
  cgen-out-ids sm-ref-gen ng1 cells move

  8 fb-set-batch-size
  sm-ids 9 4 fb-generate-tokens { ng8 }
  ng8 ng1 = s" smollm2 ng8==ng1" check
  fb-last-effective-batch 1 = s" smollm2 B=8 eff=1" check
  fb-last-batch-fallback$ s" arch-sequential" str= s" smollm2 B=8 arch-sequential" check
  cgen-logits-buf sm-ref-lo fb-model-vocab 4 * bytes-eq? s" smollm2 logits 0-byte diff" check
  cgen-out-ids sm-ref-gen ng1 cells bytes-eq? s" smollm2 tokens 0-byte diff" check

  \ Incremental suffix + SwiGLU intervention invalidation (max-new=1 keeps kv-len==5)
  fb-reset
  sm-ids 5 1 fb-generate-tokens-incremental drop
  sm-ids 9 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" smollm2 incremental reuse preserved" check
  fb-last-batch-fallback$ s" arch-sequential" str= s" smollm2 suffix arch-sequential" check

  s" act-install" evaluate
  s" 2 10 ACT-OP-ADD ACT-POS-ALL 0 1.5e act-int-set" evaluate
  fb-cache-valid? 0= s" act-int-set invalidated smollm2 cache" check
  sm-ids 9 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" act-int-set triggered full replay" check
  act-restore
  fb-cache-valid? 0= s" act-restore invalidated smollm2 cache" check

  fb-close ;

run-smollm2-batch-reg
." 009I4D_SMOLLM2_REGRESSION_OK" cr
bye
