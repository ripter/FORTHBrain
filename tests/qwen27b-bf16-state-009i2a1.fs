\ FORTHBrain Experiment 009I.2A.1 — BF16 activation-mode state and intervention probe.
\
\ Environment: FB_QWEN_MODEL, FB_LAYER, FB_INP
\
\ Checks that the selectable activation contract participates in persistent-state
\ validity, supports reset/replay, preserves the original mode, and does not
\ bypass activation hooks.  Prints PASS/FAIL lines.

require ../src/qwen35-recurrent.fs

1 22 lshift allocate throw Value st-in
1 22 lshift allocate throw Value st-out
1 22 lshift allocate throw Value st-ref-p
1 22 lshift allocate throw Value st-ref-a
1 22 lshift allocate throw Value st-ref-b
1 22 lshift allocate throw Value st-ref-t
Variable st-seq 0 st-seq !
Variable st-layer 0 st-layer !
Variable st-fails 0 st-fails !
Variable st-infd 0 st-infd !
Variable st-ffn-calls 0 st-ffn-calls !
Variable st-gate-calls 0 st-gate-calls !

: st-env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" st: missing environment variable" exception throw then ;
: st-env-n ( c-addr u -- n ) st-env-str 0 0 2swap >number 2drop drop ;

: st-check ( flag c-addr u -- )
  { f na nu }
  f if ." PASS " na nu type cr else ." FAIL " na nu type cr 1 st-fails +! then ;

: st-bytes= ( a b n -- flag )
  { a b n } a n b n compare 0= ;

: st-read-all ( c-addr u -- )
  { fa fu }
  fa fu r/o open-file throw st-infd !
  st-in st-seq @ q35-d-model @ 4 * * st-infd @ read-file throw drop
  st-infd @ close-file throw ;

: st-full? ( -- flag ) st-layer @ q35-full? ;
: st-valid? ( -- flag ) st-full? if q35-kv-valid? else q35r-valid? then ;

: st-noop-ffn ( addr n -- ) 2drop ;
: st-count-ffn ( addr n -- ) 2drop 1 st-ffn-calls +! ;
: st-count-gate ( addr n -- ) 2drop 1 st-gate-calls +! ;
: st-bump-ffn ( addr n -- )
  { addr n }
  n 0 ?do
    addr i 4 * + sf@ 0.5e f+ addr i 4 * + sf!
  loop ;

: st-run ( -- )
  st-in st-out 0 st-seq @ st-layer @
  st-full? if q35-block-seq else q35r-block-seq then ;

: st-try-run ( -- flag )
  ['] st-run catch 0<> ;

: st-save ( addr -- )
  { dst } st-out dst st-seq @ q35-d-model @ 4 * * move ;

: st-reset ( -- )
  st-full? if q35-kv-reset else q35r-reset then ;

: st-mode ( -- )
  s" FB_BF16_ACT" getenv dup if
    s" reference" compare 0= if bf16-act-reference else bf16-act-preserve then
  else
    2drop bf16-act-preserve
  then ;

: st-init ( -- )
  s" FB_QWEN_MODEL" st-env-str brain-open
  q35-init q35r-init
  s" FB_LAYER" st-env-n st-layer !
  s" FB_INP" st-env-str r/o open-file throw st-infd !
  st-infd @ file-size throw drop
  q35-d-model @ 4 * / st-seq !
  st-infd @ close-file throw
  s" FB_INP" st-env-str st-read-all
  st-seq @ st-full? if q35-alloc else q35r-alloc then
  st-reset
  ." SEQ=" st-seq @ . cr
  ." LAYER=" st-layer @ . cr
  ." FULL=" st-full? if 1 else 0 then . cr ;

 : st-run-all ( -- )
  st-init
  bf16-act-preserve
  st-reset
  st-run st-ref-p st-save
  st-reset
  st-run st-ref-t st-save
  st-ref-p st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes=
  s" preserve_baseline_replay_bit_identical" st-check

  bf16-act-reference
  st-valid? 0= s" reference_mode_invalidates_state" st-check
  st-try-run s" reference_invalid_state_rejects_step" st-check
  st-reset
  st-valid? s" reference_reset_marks_valid" st-check
  st-run st-ref-a st-save
  st-reset
  st-run st-ref-t st-save
  st-ref-a st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes=
  s" reference_replay_bit_identical" st-check

  bf16-act-preserve
  st-valid? 0= s" restore_mode_invalidates_state" st-check
  st-reset
  st-run st-ref-t st-save
  st-ref-p st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes=
  s" restore_mode_reproduces_original" st-check

  bf16-act-reference
  st-reset
  ['] st-count-ffn is q35-ffn-act-hook
  st-full? if ['] st-count-gate is q35-attn-gate-hook then
  st-reset
  0 st-ffn-calls !  0 st-gate-calls !
  st-run st-ref-t st-save
  st-ffn-calls @ 0> s" ffn_hook_called_in_reference_mode" st-check
  st-full? if st-gate-calls @ 0> s" gate_hook_called_in_reference_mode" st-check then
  st-ref-a st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes=
  s" counting_hooks_do_not_change_output" st-check

  ['] st-bump-ffn is q35-ffn-act-hook
  st-valid? 0= s" hook_change_invalidates_state" st-check
  st-reset
  st-run st-ref-t st-save
  st-ref-a st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes= 0=
  s" intervention_changes_reference_output" st-check

  ['] st-noop-ffn is q35-ffn-act-hook
  st-reset
  st-run st-ref-t st-save
  st-ref-a st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes=
  s" intervention_restore_reproduces_reference" st-check

  bf16-act-preserve
  st-reset
  st-run st-ref-t st-save
  st-full? if
    st-ref-a st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes= 0=
    s" preserve_differs_from_reference_on_affected_layer" st-check
  else
    st-ref-a st-ref-t st-seq @ q35-d-model @ 4 * * st-bytes=
    s" modes_identical_on_q8_recurrent_layer" st-check
  then
  ." ST_FAILS=" st-fails @ . cr ;

st-run-all
." FINAL_DEPTH=" depth . cr
bye
