\ FORTHBrain Experiment 009E — qwen35 interactive activation intervention driver.
\
\ Demonstrates small user-defined interventions at a full-attention / feed-forward
\ activation boundary. This is a numerical programmability demonstration only; it
\ makes no claim about behaviour-associated activations.
\
\ Environment: FB_QWEN_MODEL, FB_LAYER, FB_INP

require ../src/qwen35-block.fs

1 22 lshift allocate throw Value iv-in
1 22 lshift allocate throw Value iv-base
1 22 lshift allocate throw Value iv-out
1 22 lshift allocate throw Value iv-scratch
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

\ Maximum absolute elementwise difference between two FP32 buffers.
: fmaxdiff ( a b n -- ) ( F: -- r )
  { a b n }
  0e
  n 0 ?do
    a i 4 * + sf@ b i 4 * + sf@ f- fabs fmax
  loop ;

\ --- intervention hooks ---
: hook-observe ( addr n -- ) { addr n }
  n 0 ?do addr i 4 * + sf@ f0<> if 1 iv-seen +! then loop ;

: hook-identity ( addr n -- ) { addr n }
  addr iv-scratch n 4 * move
  iv-scratch addr n 4 * move ;

: hook-scale-3-2 ( addr n -- ) { addr n }
  n 0 ?do
    addr i 4 * + sf@ 1.5e f* addr i 4 * + sf!
  loop ;

: run-pass ( -- )
  q35-kv-reset
  iv-in iv-out 0 iv-seq @ iv-layer @ q35-block-seq ;

: run ( -- )
  s" FB_QWEN_MODEL" env-str brain-open
  q35-init
  s" FB_LAYER" env-n iv-layer !
  s" FB_INP" env-str iv-in read-all q35-d-model @ 4 * / iv-seq !
  iv-seq @ q35-alloc

  \ Baseline (default no-op hooks).
  run-pass
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base swap move
  q35-kv-valid? s" baseline_cache_valid" check

  \ Observation-only hook: no writes, output must be identical.
  ['] hook-observe is q35-ffn-act-hook
  q35-kv-valid? 0= s" hook_install_invalidates_cache" check
  run-pass
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  s" observation_preserves_output" check
  0 iv-seen !  run-pass
  iv-seen @ 0<> s" observation_saw_activations" check
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  s" observation_without_write_preserves_output" check

  \ Identity intervention: copy out and back, output must be identical.
  ['] hook-identity is q35-ffn-act-hook
  run-pass
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  s" identity_intervention_preserves_output" check

  \ Localized intervention: scale the FFN activation, output must change.
  ['] hook-scale-3-2 is q35-ffn-act-hook
  run-pass
  iv-out iv-base iv-seq @ q35-d-model @ 4 * *
  fmaxdiff
  ." SCALE_MAXDIFF=" f. cr
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  0= s" localized_intervention_changes_output" check

  \ Restoration reproduces the original output.
  ['] 2drop is q35-ffn-act-hook
  run-pass
  iv-out iv-seq @ q35-d-model @ 4 * * iv-base iv-seq @ q35-d-model @ 4 * * bytes=
  s" restoration_reproduces_output" check
  q35-kv-valid? s" restored_cache_valid_after_reset" check

  ." IV_FAILS=" iv-fails @ . cr
  q35-free brain-close
  ." Q35_INTERVENTION_DONE" cr ;

run
." FINAL_DEPTH=" depth . cr
bye
