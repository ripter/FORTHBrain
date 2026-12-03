\ FORTHBrain Experiment 009E — qwen35 persistent KV state lifecycle driver.
\
\ Environment:
\   FB_QWEN_MODEL, FB_LAYER, FB_INP
\
\ Exercises capacity, sequential/gapped positions, reset/replay, atomic rollback,
\ cache invalidation and failure handling. Prints PASS/FAIL lines.

require ../src/qwen35-block.fs

1 22 lshift allocate throw Value kv-in
1 22 lshift allocate throw Value kv-out
1 22 lshift allocate throw Value kv-ref
Variable kv-seq 0 kv-seq !
Variable kv-layer 0 kv-layer !
Variable kv-fails 0 kv-fails !
Variable kv-infd 0 kv-infd !

: env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" missing environment variable" exception throw then ;
: env-n ( c-addr u -- n ) env-str 0 0 2swap >number 2drop drop ;

: check ( flag c-addr u -- )
  { f na nu }
  f if ." PASS " na nu type cr else ." FAIL " na nu type cr 1 kv-fails +! then ;

: bytes= ( a n b m -- flag )
  { a n b m } n m <> if false exit then a n b m compare 0= ;

: read-all ( c-addr u dst -- n )
  { fa fu dst }
  fa fu r/o open-file throw kv-infd !
  dst 1 24 lshift kv-infd @ read-file throw
  kv-infd @ close-file throw ;

: noop-drop-hook ( addr n -- ) 2drop ;

\ Run one token; on exception discard the restored arguments and report failure.
: try-token ( inp out pos blk -- flag )
  ['] q35-block-token catch
  if true else false then
  >r 2drop 2drop r> ;

: run ( -- )
  s" FB_QWEN_MODEL" env-str brain-open
  q35-init
  s" FB_BF16_ACT" getenv dup if
    s" reference" compare 0= if bf16-act-reference else bf16-act-preserve then
  else
    2drop bf16-act-preserve
  then
  s" FB_LAYER" env-n kv-layer !
  s" FB_INP" env-str kv-in read-all  q35-d-model @ 4 * / kv-seq !
  ." SEQ=" kv-seq @ . cr
  ." N_FULL=" q35-n-full @ . cr

  kv-seq @ q35-alloc

  \ 1. Whole-sequence prefill.
  kv-in kv-out 0 kv-seq @ kv-layer @ q35-block-seq
  kv-out kv-seq @ q35-d-model @ 4 * * kv-ref swap move
  kv-seq @ q35-kv-len = s" prefill_committed_all_tokens" check
  q35-kv-valid? s" prefill_cache_valid" check

  \ 2. Reset + replay token by token must be bit-identical.
  q35-kv-reset
  0 q35-kv-len = s" reset_clears_length" check
  q35-kv-valid? s" reset_marks_valid" check
  kv-seq @ 0 ?do
    kv-in  i q35-d-model @ * 4 * +
    kv-out i q35-d-model @ * 4 * +
    i kv-layer @ q35-block-token
  loop
  kv-out kv-seq @ q35-d-model @ 4 * * kv-ref kv-seq @ q35-d-model @ 4 * *
  bytes= s" step_replay_bit_identical" check

  \ 3. Reset + replay again (replay determinism).
  q35-kv-reset
  kv-seq @ 0 ?do
    kv-in  i q35-d-model @ * 4 * +
    kv-out i q35-d-model @ * 4 * +
    i kv-layer @ q35-block-token
  loop
  kv-out kv-seq @ q35-d-model @ 4 * * kv-ref kv-seq @ q35-d-model @ 4 * *
  bytes= s" second_replay_bit_identical" check

  \ 4. Capacity boundary: cap 5 accepts 5 tokens, rejects the 6th.
  q35-free
  5 q35-alloc
  kv-in kv-out 0 5 kv-layer @ q35-block-seq
  q35-kv-len 5 = s" capacity_5_accepts_5" check
  kv-in 5 q35-d-model @ * 4 * + kv-out 5 q35-d-model @ * 4 * + 5 kv-layer @
  try-token s" capacity_5_rejects_6" check
  q35-kv-len 5 = s" capacity_failure_rolls_back_length" check
  q35-kv-valid? 0= s" capacity_failure_invalidates_cache" check

  \ 5. Non-increasing positions are rejected (and roll back).
  q35-kv-reset
  kv-in kv-out 0 kv-layer @ q35-block-token
  q35-kv-reset
  kv-in kv-out 0 kv-layer @ q35-block-token
  kv-in kv-out 0 kv-layer @
  try-token s" equal_position_rejected" check
  q35-kv-len 1 = s" equal_position_rolls_back" check

  \ 6. Gapped but increasing positions are accepted.
  q35-kv-reset
  kv-in kv-out 0 kv-layer @ q35-block-token
  kv-in q35-d-model @ 4 * + kv-out q35-d-model @ 4 * + 100 kv-layer @ q35-block-token
  q35-kv-len 2 = s" gapped_positions_accepted" check

  \ 7. Cache invalidation on a neural operation change and on a hook change.
  q35-kv-reset
  ['] rms-norm-f32 is op-rmsnorm
  q35-kv-valid? s" same_operation_keeps_valid" check
  ['] softmax-f32 is op-rmsnorm
  q35-kv-valid? 0= s" operation_change_invalidates" check
  ['] rms-norm-f32 is op-rmsnorm
  q35-kv-reset
  ['] 2drop is q35-ffn-act-hook
  q35-kv-valid? s" same_hook_keeps_valid" check
  ['] noop-drop-hook is q35-ffn-act-hook
  q35-kv-valid? 0= s" hook_change_invalidates" check
  ['] 2drop is q35-ffn-act-hook
  q35-kv-reset

  ." KV_FAILS=" kv-fails @ . cr
  q35-free brain-close
  ." Q35_KV_DONE" cr ;

run
." FINAL_DEPTH=" depth . cr
bye
