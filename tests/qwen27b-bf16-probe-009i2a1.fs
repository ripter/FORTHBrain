\ FORTHBrain Experiment 009I.2A.1 — focused BF16 activation-contract probe.
\
\ Exercises the explicit activation contract independently of a transformer block:
\   * optionally dumps the prepared activation vector;
\   * runs the selected BF16 GEMV (portable or native pool) on actual target
\     tensor rows;
\   * reports the active operation and worker count.
\
\ Environment:
\   FB_QWEN_MODEL  path to the qwen35 GGUF
\   FB_TENSOR      tensor name (BF16; optional if only preparing an activation)
\   FB_X           input F32 vector [K]
\   FB_Y           optional output F32 vector [M]
\   FB_PREPARED    optional output path for the prepared activation [K]
\   FB_BF16_ACT    "preserve" (default) or "reference"
\   FB_NATIVE      "1" to load and select the Apple ARM64 backend
\   FB_WORKERS     native worker count (default 1)
\
\ Prints machine-readable KEY=value lines only.

require ../src/qwen35-block.fs

s" FB_NATIVE" getenv nip [IF]
  require ../src/bf16-native.fs
  require ../src/backends.fs
  s" apple-arm64" backend-load drop
  : q27b-workers ( -- n )
    s" FB_WORKERS" getenv dup if
      0 0 2swap >number 2drop d>s
    else
      2drop 1
    then ;
  q27b-workers dup ." WORKERS=" . cr forthbrain-parallel-on
[THEN]

1 20 lshift allocate throw Value q27b-x
1 20 lshift allocate throw Value q27b-y
1 20 lshift allocate throw Value q27b-scratch
Variable q27b-K 0 q27b-K !
Variable q27b-M 0 q27b-M !
Variable q27b-N 0 q27b-N !
Variable q27b-xp 0 q27b-xp !
Variable q27b-W 0 q27b-W !
Variable q27b-bytes 0 q27b-bytes !
Variable q27b-rep 0 q27b-rep !
Variable q27b-t0 0 q27b-t0 !
Variable q27b-fd 0 q27b-fd !
Variable q27b-outfd 0 q27b-outfd !

: q27b-env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" q27b: missing environment variable" exception throw then ;
: q27b-env-n ( c-addr u -- n )
  q27b-env-str 0 0 2swap >number 2drop d>s ;

: q27b-write-bin ( addr n c-addr u -- )
  { addr n fa fu }
  fa fu w/o create-file throw q27b-outfd !
  addr n q27b-outfd @ write-file throw
  q27b-outfd @ close-file throw ;

: q27b-read ( c-addr u addr max -- n )
  { ca cu dst max }
  ca cu r/o open-file throw q27b-fd !
  dst max q27b-fd @ read-file throw
  q27b-fd @ close-file throw ;

: q27b-mode ( -- )
  s" FB_BF16_ACT" getenv dup if
    s" reference" compare 0= if bf16-act-reference else bf16-act-preserve then
  else
    2drop bf16-act-preserve
  then ;

: q27b-prepare ( -- )
  s" FB_X" q27b-env-str q27b-x 1048576 q27b-read
  4 / q27b-K !
  q27b-K @ 0<= if s" q27b: empty activation" exception throw then
  q27b-x q27b-scratch q27b-K @ op-bf16-prepare q27b-xp !
  s" FB_PREPARED" getenv dup if
    q27b-xp @ q27b-K @ 4 * 2swap q27b-write-bin
  else
    2drop
  then
  ." BF16_ACT=" bf16-act-mode . cr
  ." K=" q27b-K @ . cr
  ." PREPARED_DIFFERS=" q27b-xp @ q27b-x <> if 1 else 0 then . cr
  ." PREPARE_KERNEL=" bf16-act-reference? if 1 else 0 then . cr
  ." GEMV_KERNEL_NATIVE=" s" FB_NATIVE" getenv nip if 1 else 0 then . cr ;

: q27b-run-gemv ( -- )
  ." M=" q27b-M @ . cr
  ." N=" q27b-K @ . cr
  q27b-W @ q27b-xp @ q27b-y q27b-M @ q27b-K @ op-matvec-bf16
  ." BACKEND=" action-of op-matvec-bf16 .xt-name cr
  s" FB_Y" getenv dup if
    2drop q27b-y q27b-M @ 4 * s" FB_Y" q27b-env-str q27b-write-bin
  else
    2drop
  then ;

: q27b-gemv ( -- )
  s" FB_WFILE" getenv dup if
    2drop
    s" FB_WM" q27b-env-n q27b-M !
    s" FB_WK" q27b-env-n q27b-K @ <> if s" q27b: tensor K mismatch" exception throw then
    q27b-M @ q27b-K @ * 2 * q27b-bytes !
    q27b-bytes @ allocate throw q27b-W !
    s" FB_WFILE" q27b-env-str q27b-W @ q27b-bytes @ q27b-read
    q27b-bytes @ <> if s" q27b: short weight file" exception throw then
    ." WEIGHTS=FILE" cr
    q27b-run-gemv
  else
    2drop
    s" FB_TENSOR" getenv dup if
      2drop
      s" FB_TENSOR" q27b-env-str brain-tensor-find
      dup 0< if drop s" q27b: tensor not found" exception throw then
      dup brain-tensor-type 30 <> if drop s" q27b: tensor is not BF16" exception throw then
      dup 0 brain-tensor-ne q27b-K @ <> if
        drop s" q27b: tensor K mismatch" exception throw
      then
      dup 1 brain-tensor-ne q27b-M !
      dup brain-tensor-data drop q27b-W !
      drop
      ." WEIGHTS=MODEL" cr
      q27b-run-gemv
    else
      2drop
    then
  then ;

: q27b-bench ( -- )
  s" FB_REPEAT" getenv dup if
    2drop
    s" FB_REPEAT" q27b-env-n q27b-rep !
    q27b-rep @ 0> if
      utime drop q27b-t0 !
      q27b-rep @ 0 ?do
        q27b-x q27b-scratch q27b-K @ op-bf16-prepare q27b-xp !
        q27b-W @ q27b-xp @ q27b-y q27b-M @ q27b-K @ op-matvec-bf16
      loop
      utime drop q27b-t0 @ - q27b-rep @ /
      ." GEMV_US_AVG=" . cr
    then
  else
    2drop
  then ;

: q27b-run ( -- )
  s" FB_QWEN_MODEL" q27b-env-str brain-open
  q27b-mode
  q27b-prepare
  q27b-gemv
  q27b-bench
  brain-close
  ." Q27B_BF16_PROBE_OK" cr ;

q27b-run
." FINAL_DEPTH=" depth . cr
bye
