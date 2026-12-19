\ 012D independent probe — progress-callback interruption of model init.
\ Run from the repository root (or from a source-archive root of the same
\ layout) with FORTHBRAIN_SMOLLM2 and FORTHBRAIN_LIBDIR configured.
\ Data stack: ( -- )   FP stack: ( -- )
\ Prints the observable state after an interrupted load and after a retry:
\ readiness flag, mapping owner flag and the catch diagnostic of each attempt.
require ../../../forthbrain.fs

Variable target-phase
Variable target-done
: throw-progress { phase done total -- } ( F: -- )
  phase target-phase @ = done target-done @ = and if -7111 throw then ;
: show ( code -- ) ( F: -- ) dup . ?dup if error$ type then cr ;
: load-smol ( -- ) ( F: -- ) s" FORTHBRAIN_SMOLLM2" getenv 64 fb-load ;
: load-swap ( -- ) ( F: -- ) s" FORTHBRAIN_SMOLLM2" getenv 64 fb-load-swap ;

: check-stranded ( -- ) ( F: -- )
  depth fdepth { ds fs }
  PROGRESS-LOAD target-phase ! 1 target-done !
  ['] throw-progress fb-set-progress
  ['] load-swap catch show
  ." after interrupted load: ready=" fb-loaded? . ." mapped=" brain-open? .
  ." map-addr=" brain-map-addr @ . ." logits=" cgen-logits-buf . cr
  ." interrupted delta=" depth ds - . fdepth fs - . cr
  fb-progress-off
  ['] load-swap catch show
  ." after retry: ready=" fb-loaded? . ." mapped=" brain-open? . cr
  ." retry delta=" depth ds - . fdepth fs - . cr
  s" Hello" 3 fb-generate-text drop
  ." retry generation samples=" fb-last-token-count . cr
  ." generation delta=" depth ds - . fdepth fs - . cr
  depth ds <> fdepth fs <> or abort" D7 interrupted-load stack imbalance" ;
check-stranded bye
