\ FORTHBrain Experiment 009I.2A — full-attention KV slot byte identity probe.
\
\ Runs one target full-attention block over eight actual predecessor rows and
\ checks that each committed K/V cache slot is byte-identical to the block's
\ post-RoPE K/V activation buffers for the same token.  Prints PASS/FAIL lines.

require ../src/qwen35-recurrent.fs

1 22 lshift allocate throw Value ks-in
1 22 lshift allocate throw Value ks-out
Variable ks-n 0 ks-n !
Variable ks-fd 0 ks-fd !
Variable ks-layer 0 ks-layer !
Variable ks-fails 0 ks-fails !

: ks-env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" ks: missing environment variable" exception throw then ;
: ks-env-n ( c-addr u -- n ) ks-env-str 0 0 2swap >number 2drop drop ;

: bytes= ( a n b m -- flag )
  { a n b m } n m <> if false exit then a n b m compare 0= ;

: ks-check-token ( flag token -- ) { f tk }
  f if ." PASS " else ." FAIL " 1 ks-fails +! then
  ." k_slot_bytes_match_t" tk . cr ;

: ks-check-v ( flag token -- ) { f tk }
  f if ." PASS " else ." FAIL " 1 ks-fails +! then
  ." v_slot_bytes_match_t" tk . cr ;

: run ( -- )
  s" FB_QWEN_MODEL" ks-env-str brain-open
  q35-init q35r-init
  s" FB_BF16_ACT" getenv dup if
    s" reference" compare 0= if bf16-act-reference else bf16-act-preserve then
  else
    2drop bf16-act-preserve
  then
  s" FB_LAYER" ks-env-n ks-layer !
  s" FB_INP" ks-env-str r/o open-file throw ks-fd !
  ks-fd @ file-size throw drop ks-n !
  ks-fd @ close-file throw 0 ks-fd !
  ks-n @ q35-d-model @ 4 * / ks-n !
  s" FB_INP" ks-env-str r/o open-file throw ks-fd !
  ks-in ks-n @ q35-d-model @ 4 * * ks-fd @ read-file throw drop
  ks-fd @ close-file throw 0 ks-fd !
  ks-n @ q35-alloc
  q35-kv-reset
  ." SEQ=" ks-n @ . cr
  ." LAYER=" ks-layer @ . cr
  ." KV_DIM=" q35-kv-dim @ . cr
  ks-n @ 0 ?do
    ks-in  i q35-d-model @ * 4 * +
    ks-out i q35-d-model @ * 4 * +
    i
    ks-layer @
    q35-block-token
    ks-layer @ i q35-kv-k-ptr q35-kv-dim @ 4 *  q35-b-k q35-kv-dim @ 4 * bytes= i ks-check-token
    ks-layer @ i q35-kv-v-ptr q35-kv-dim @ 4 *  q35-b-v q35-kv-dim @ 4 * bytes= i ks-check-v
  loop
  q35-free brain-close
  ." KS_FAILS=" ks-fails @ . cr
  ks-fails @ 0= if ." Q27_KV_SLOT_OK" cr then
  ." FINAL_DEPTH=" depth . cr ;

run
bye
