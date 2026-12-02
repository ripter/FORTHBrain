\ Experiment 009G.3 — bounded Qwen intervention through existing hooks.
\
\ Observation-only hook: counts 24 layer calls, leaves logits bit-identical.
\ Changing the hook invalidates the hybrid state until reset (reconstruction).
\ Localized intervention: scale the layer-6 hidden state only; output changes.
\ Restoring the original hook, resetting, and replaying reproduces the baseline
\ bit-for-bit.
\
\ One token (9419 "Hello"), no generation loop.

require ../forthbrain.fs
: .flag ( f -- ) if 1 . else 0 . then ;
: err$ ( n -- ) error$ type ;
Variable obs
Variable lbase
Variable lexp
Variable tbase
Variable texp

: observe ( addr n layer -- ) { a n l } 1 obs +! ;
: scale6 ( addr n layer -- )
  { a n l }
  l 6 = if n 4 / 0 ?do a i 4 * + dup sf@ 0.5e f* sf! loop then ;

: step$ ( tok dst -- ) s" q35m-step" evaluate ;
: same? ( a b -- flag ) { a b }
  a fb-model-vocab 4 * b fb-model-vocab 4 * compare 0= ;
: top1 ( a -- tok ) fb-model-vocab op-select-token ;
: dump-logits ( pa pu a -- ) { pa pu a } pa pu w/o create-file throw >r
  a fb-model-vocab 4 * r@ write-file throw r> close-file throw ;

: run ( -- )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then 16 ['] fb-open catch ?dup if
    drop ." OPEN_FAILED=1" cr fb-close bye
  then
  fb-model-vocab 4 * allocate throw lbase !
  fb-model-vocab 4 * allocate throw lexp !
  fb-sampler-greedy
  0 fb-set-stream

  fb-reset
  9419 lbase @ step$
  lbase @ top1 tbase !
  ." BASELINE_TOP1=" tbase @ . cr

  s" ' observe is q35m-layer-hook" evaluate
  ." VALID_AFTER_HOOK_CHANGE=" fb-cache-valid? .flag cr
  fb-reset
  ." VALID_AFTER_RESET=" fb-cache-valid? .flag cr
  0 obs !
  9419 lexp @ step$
  ." OBS_COUNT=" obs @ . ." OBS_TOP1=" lexp @ top1 . cr
  ." OBS_BIT_IDENTICAL=" lbase @ lexp @ same? .flag cr

  s" ' scale6 is q35m-layer-hook" evaluate
  ." VALID_AFTER_SCALE_HOOK=" fb-cache-valid? .flag cr
  fb-reset
  9419 lexp @ step$
  lexp @ top1 texp !
  ." SCALE_TOP1=" texp @ . cr
  ." SCALE_CHANGED=" lbase @ lexp @ same? 0= .flag cr
  s" FB_INTERV_SCALE" getenv dup 0= if 2drop else lexp @ dump-logits then

  s" ' q35m-noop-layer-hook is q35m-layer-hook" evaluate
  fb-reset
  9419 lexp @ step$
  ." RESTORED_TOP1=" lexp @ top1 . cr
  ." RESTORED_BIT_IDENTICAL=" lbase @ lexp @ same? .flag cr
  ." RESTORED_VALID=" fb-cache-valid? .flag cr
  s" FB_INTERV_BASE" getenv dup 0= if 2drop else lbase @ dump-logits then

  fb-close
  ." CLOSED=" fb-loaded? 0= .flag cr
  ." INTERVENTION_DONE" cr ;
run
bye
