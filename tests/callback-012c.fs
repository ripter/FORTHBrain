require ../forthbrain.fs
require test-paths.fs
require load-catch.fs

Variable target-phase
Variable target-done
: throw-progress { phase done total -- } ( F: -- )
  phase target-phase @ = done target-done @ = and if -7111 throw then ;
: load-smol ( -- ) ( F: -- ) fb-test-smollm2$ 64 fb-load ;
: one-boundary { phase done preflight -- } ( F: -- )
  depth fdepth { ds fs }
  phase target-phase ! done target-done !
  ['] throw-progress fb-set-progress
  fb-test-smollm2$ 64
  preflight if ['] fb-load else ['] fb-load-swap then catch-load3 { code }
  fb-progress-off
  ." phase/done/preflight/code/ready/mapped " phase . done . preflight .
  code . fb-loaded? . brain-open? . cr
  code -7111 <> abort" callback diagnostic lost"
  preflight if
    fb-loaded? brain-open? and 0= abort" preflight lost incumbent"
  else
    fb-loaded? brain-open? or abort" failed swap left model open"
    brain-map-addr @ brain-fd @ or cgen-logits-buf or cgen-out-ids or
    cgen-step-us or cgen-ready @ or abort" resources still owned"
    fb-model-config$ nip fb-model-name$ nip or abort" stale identity"
  then
  ." failure delta " depth ds - . fdepth fs - . cr
  load-smol
  ." reload delta " depth ds - . fdepth fs - . cr
  s" Hello" 3 fb-generate-text drop
  ." generated delta " depth ds - . fdepth fs - . cr
  depth ds <> fdepth fs <> or abort" callback/reload stack imbalance" ;

: run-boundaries ( -- ) ( F: -- )
  load-smol
  5 0 do PROGRESS-LOAD i false one-boundary loop
  PROGRESS-LOAD-METADATA 1 true one-boundary
  PROGRESS-LOAD-TENSORS 1 true one-boundary
  PROGRESS-LOAD-METADATA 1 false one-boundary
  PROGRESS-LOAD-TENSORS 1 false one-boundary
  PROGRESS-LOAD-TENSORS brain-n-tensors 1+ false one-boundary
  fb-close ;
run-boundaries bye
