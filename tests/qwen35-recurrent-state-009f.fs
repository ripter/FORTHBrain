\ FORTHBrain Experiment 009F — qwen35 recurrent state lifecycle driver.
\
\ Environment: FB_QWEN_MODEL, FB_LAYER, FB_INP
\
\ Exercises zero state, capacity, positions, replay determinism, rollback,
\ invalidation and intentional state modification. Prints PASS/FAIL lines.

require ../src/qwen35-recurrent.fs

1 22 lshift allocate throw Value rs-in
1 22 lshift allocate throw Value rs-out
1 22 lshift allocate throw Value rs-ref
Variable rs-seq 0 rs-seq !
Variable rs-layer 0 rs-layer !
Variable rs-fails 0 rs-fails !
Variable rs-infd 0 rs-infd !

: env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" missing environment variable" exception throw then ;
: env-n ( c-addr u -- n ) env-str 0 0 2swap >number 2drop drop ;

: check ( flag c-addr u -- )
  { f na nu }
  f if ." PASS " na nu type cr else ." FAIL " na nu type cr 1 rs-fails +! then ;

: bytes= ( a n b m -- flag )
  { a n b m } n m <> if false exit then a n b m compare 0= ;

: read-all ( c-addr u dst -- n )
  { fa fu dst }
  fa fu r/o open-file throw rs-infd !
  dst 1 24 lshift rs-infd @ read-file throw
  rs-infd @ close-file throw ;

: noop-drop-hook ( addr n -- ) 2drop ;
: boom-hook ( addr n -- ) 2drop s" forced failure" exception throw ;

: try-token ( inp out pos blk -- flag )
  ['] q35r-block-token catch
  if 2drop 2drop true else false then ;

: run ( -- )
  s" FB_QWEN_MODEL" env-str brain-open
  q35-init
  q35r-init
  s" FB_BF16_ACT" getenv dup if
    s" reference" compare 0= if bf16-act-reference else bf16-act-preserve then
  else
    2drop bf16-act-preserve
  then
  s" FB_LAYER" env-n rs-layer !
  s" FB_INP" env-str rs-in read-all q35-d-model @ 4 * / rs-seq !
  ." SEQ=" rs-seq @ . cr
  ." N_LINEAR=" q35r-n-linear @ . cr
  rs-seq @ q35r-alloc
  ." MEM_BYTES=" q35r-mem-bytes . cr
  0 q35r-length = s" alloc_starts_empty" check
  q35r-valid? s" alloc_marks_valid" check

  \ Zero state / zero conv history before the first token.
  0 0 q35r-conv-ptr dup sf@ f0= swap 4 + sf@ f0= and
  s" initial_conv_history_zero" check
  0 0 q35r-state-ptr dup sf@ f0= swap 4 + sf@ f0= and
  s" initial_recurrent_state_zero" check

  \ 1. One-shot prefill.
  rs-in rs-out 0 rs-seq @ rs-layer @ q35r-block-seq
  rs-out rs-seq @ q35-d-model @ 4 * * rs-ref swap move
  rs-seq @ q35r-length = s" prefill_committed_all_tokens" check
  q35r-valid? s" prefill_valid" check

  \ 2. Reset + replay token by token: bit-identical.
  q35r-reset
  0 q35r-length = s" reset_clears_length" check
  q35r-valid? s" reset_marks_valid" check
  rs-seq @ 0 ?do
    rs-in  i q35-d-model @ * 4 * +
    rs-out i q35-d-model @ * 4 * +
    i rs-layer @ q35r-block-token
  loop
  rs-out rs-seq @ q35-d-model @ 4 * * rs-ref rs-seq @ q35-d-model @ 4 * *
  bytes= s" step_replay_bit_identical" check

  \ 3. Reset + replay again.
  q35r-reset
  rs-seq @ 0 ?do
    rs-in  i q35-d-model @ * 4 * +
    rs-out i q35-d-model @ * 4 * +
    i rs-layer @ q35r-block-token
  loop
  rs-out rs-seq @ q35-d-model @ 4 * * rs-ref rs-seq @ q35-d-model @ 4 * *
  bytes= s" second_replay_bit_identical" check

  \ 4. Capacity boundary.
  q35r-free
  5 q35r-alloc
  rs-in rs-out 0 5 rs-layer @ q35r-block-seq
  q35r-length 5 = s" capacity_5_accepts_5" check
  rs-in 5 q35-d-model @ * 4 * + rs-out 5 q35-d-model @ * 4 * + 5 rs-layer @
  try-token s" capacity_5_rejects_6" check
  q35r-length 5 = s" capacity_failure_rolls_back_length" check
  q35r-valid? s" capacity_precondition_keeps_state_valid" check

  \ 4b. A failure inside the block (intervention hook) invalidates the state and
  \     rolls the committed length back.
  q35r-reset
  ['] boom-hook is q35r-conv-hook
  q35r-reset
  rs-in rs-out 0 rs-layer @ try-token s" inner_failure_reported" check
  q35r-length 0 = s" inner_failure_rolls_back_length" check
  q35r-valid? 0= s" inner_failure_invalidates_state" check
  ['] 2drop is q35r-conv-hook
  q35r-reset

  \ 5. Position handling: duplicates rejected before mutation, gaps accepted.
  q35r-reset
  rs-in rs-out 0 rs-layer @ q35r-block-token
  rs-in rs-out 0 rs-layer @
  try-token s" duplicate_position_rejected" check
  q35r-length 1 = s" duplicate_position_keeps_length" check
  q35r-valid? s" duplicate_position_keeps_state_valid" check
  rs-in q35-d-model @ 4 * + rs-out q35-d-model @ 4 * + 100 rs-layer @ q35r-block-token
  q35r-length 2 = s" gapped_position_accepted" check

  \ 6. Invalidation on a numerical operation change and on a hook change.
  q35r-reset
  ['] rms-norm-f32 is op-rmsnorm
  q35r-valid? s" same_operation_keeps_valid" check
  ['] softmax-f32 is op-rmsnorm
  q35r-valid? 0= s" operation_change_invalidates" check
  ['] rms-norm-f32 is op-rmsnorm
  q35r-reset
  ['] noop-drop-hook is q35r-conv-hook
  q35r-valid? 0= s" hook_change_invalidates" check
  q35r-reset
  q35r-valid? s" reset_after_hook_restores_valid" check

  \ 7. Intentional direct state modification changes the computation while the
  \    state stays valid; the unmodified replay is reproducible.
  q35r-reset
  rs-in rs-out 0 3 rs-layer @ q35r-block-seq
  rs-out 2 q35-d-model @ * 4 * + rs-ref q35-d-model @ 4 * move
  q35r-reset
  rs-in rs-out 0 2 rs-layer @ q35r-block-seq
  q35r-rec-base rs-layer @ q35r-slot q35r-rec-layer-bytes * + q35r-rec-layer-bytes 0 fill
  q35r-valid? s" direct_state_modification_keeps_valid" check
  rs-in 2 q35-d-model @ * 4 * + rs-out 2 q35-d-model @ * 4 * + 2 rs-layer @ q35r-block-token
  rs-out 2 q35-d-model @ * 4 * + q35-d-model @ 4 *
  rs-ref q35-d-model @ 4 *
  bytes= 0= s" direct_state_modification_changes_output" check

  ." RS_FAILS=" rs-fails @ . cr
  q35r-free q35-free brain-close
  ." Q35R_STATE_DONE" cr ;

run
." FINAL_DEPTH=" depth . cr
bye
