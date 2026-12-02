\ FORTHBrain Experiment 009F — recurrent activation observation and intervention demo.
\
\ Environment: FB_QWEN_MODEL, FB_LAYER, FB_INP
\
\ Demonstrates the smallest useful intervention at the convolution activation
\ boundary, plus intentional recurrent-state modification. Numerical demonstration
\ only; no claim about behaviour-associated activations.

require ../src/qwen35-recurrent.fs

1 22 lshift allocate throw Value iv-in
1 22 lshift allocate throw Value iv-base
1 22 lshift allocate throw Value iv-out
1 22 lshift allocate throw Value iv-scratch
1 22 lshift allocate throw Value iv-state
Variable iv-seq 0 iv-seq !
Variable iv-layer 0 iv-layer !
Variable iv-fails 0 iv-fails !
Variable iv-seen 0 iv-seen !
Variable iv-infd 0 iv-infd !

: env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" missing environment variable" exception throw then ;
: env-n ( c-addr u -- n ) env-str 0 0 2swap >number 2drop drop ;

: check ( flag c-addr u -- ) { f na nu }
  f if ." PASS " na nu type cr else ." FAIL " na nu type cr 1 iv-fails +! then ;

: read-all ( c-addr u dst -- n ) { fa fu dst }
  fa fu r/o open-file throw iv-infd !
  dst 1 24 lshift iv-infd @ read-file throw
  iv-infd @ close-file throw ;

: bytes= ( a n b m -- flag ) { a n b m } n m <> if false exit then a n b m compare 0= ;

: fmaxdiff ( a b n -- ) ( F: -- r )
  { a b n } 0e n 0 ?do a i 4 * + sf@ b i 4 * + sf@ f- fabs fmax loop ;

: hook-observe ( addr n -- ) { addr n }
  n 0 ?do addr i 4 * + sf@ f0<> if 1 iv-seen +! then loop ;

: hook-identity ( addr n -- ) { addr n }
  addr iv-scratch n 4 * move
  iv-scratch addr n 4 * move ;

: hook-scale ( addr n -- ) { addr n }
  n 0 ?do addr i 4 * + sf@ 1.5e f* addr i 4 * + sf! loop ;

\ Save the final layer state for the current layer.
: save-state ( -- )
  q35r-rec-base iv-layer @ q35r-slot q35r-rec-layer-bytes * + q35r-rec-layer-bytes
  iv-state swap move ;

: run-pass ( -- )
  q35r-reset
  iv-in iv-out 0 iv-seq @ iv-layer @ q35r-block-seq ;

: run ( -- )
  s" FB_QWEN_MODEL" env-str brain-open
  q35-init q35r-init
  s" FB_LAYER" env-n iv-layer !
  s" FB_INP" env-str iv-in read-all q35-d-model @ 4 * / iv-seq !
  iv-seq @ q35r-alloc

  run-pass
  save-state
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base swap move
  q35r-valid? s" baseline_state_valid" check

  \ Observation only: no writes.
  ['] hook-observe is q35r-conv-hook
  q35r-valid? 0= s" hook_install_invalidates_state" check
  run-pass
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  s" observation_preserves_output" check
  iv-state q35r-rec-layer-bytes
  q35r-rec-base iv-layer @ q35r-slot q35r-rec-layer-bytes * +
  q35r-rec-layer-bytes bytes= s" observation_preserves_state" check
  0 iv-seen ! run-pass
  iv-seen @ 0<> s" observation_saw_conv_activations" check

  \ Identity intervention: copy out and back.
  ['] hook-identity is q35r-conv-hook
  run-pass
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  s" identity_intervention_preserves_output" check
  iv-state q35r-rec-layer-bytes
  q35r-rec-base iv-layer @ q35r-slot q35r-rec-layer-bytes * +
  q35r-rec-layer-bytes bytes= s" identity_intervention_preserves_state" check

  \ Localized intervention: scale the convolution activation.
  ['] hook-scale is q35r-conv-hook
  run-pass
  iv-out iv-base iv-seq @ q35-d-model @ 4 * * fmaxdiff
  ." SCALE_MAXDIFF=" f. cr
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  0= s" localized_intervention_changes_output" check
  iv-state q35r-rec-layer-bytes
  q35r-rec-base iv-layer @ q35r-slot q35r-rec-layer-bytes * +
  q35r-rec-layer-bytes bytes= 0= s" localized_intervention_changes_state" check

  \ Restoration reproduces the baseline output and state.
  ['] 2drop is q35r-conv-hook
  run-pass
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  s" restoration_reproduces_output" check
  iv-state q35r-rec-layer-bytes
  q35r-rec-base iv-layer @ q35r-slot q35r-rec-layer-bytes * +
  q35r-rec-layer-bytes bytes= s" restoration_reproduces_state" check
  q35r-valid? s" restored_state_valid" check

  ." IV_FAILS=" iv-fails @ . cr
  q35r-free q35-free brain-close
  ." Q35R_INTERVENTION_DONE" cr ;

run
." FINAL_DEPTH=" depth . cr
bye
