\ FORTHBrain Experiment 009I.2A.1 — portable BF16 activation-contract checks.
\
\ Reads an F32 vector and writes:
\   FB_OUT     F32 vector after bf16-act-vector-round
\   FB_ROUND   raw BF16 (u16) after f>bf16
\ Also checks both selectable op-bf16-prepare contracts on the same buffers.
\
\ Prints machine-readable PASS/FAIL lines.

require ../src/bf16.fs

20000 constant BA-MAX
Create ba-in    BA-MAX cells allot
Create ba-out   BA-MAX cells allot
Create ba-scratch BA-MAX cells allot
Create ba-round BA-MAX cells allot
Create ba-path  1024 allot
Variable ba-n 0 ba-n !
Variable ba-fd 0 ba-fd !

: ba-env ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" ba: missing environment variable" exception throw then ;

: ba-read ( c-addr u -- n )
  { ca cu }
  ca cu r/o open-file throw ba-fd !
  ba-in BA-MAX cells ba-fd @ read-file throw
  ba-fd @ close-file throw
  4 / ;

: ba-write ( addr n c-addr u -- )
  { addr n ca cu }
  ca cu w/o create-file throw ba-fd !
  addr n ba-fd @ write-file throw
  ba-fd @ close-file throw ;

: ba-bytes-equal? ( a b n -- flag )
  { a b n }
  n 0 ?do
    a i + c@ b i + c@ <> if false unloop exit then
  loop
  true ;

: ba-run ( -- )
  s" FB_IN" ba-env ba-read ba-n !
  ba-n @ 0<= if s" ba: empty input" exception throw then
  ba-in ba-out ba-n @ bf16-act-vector-round
  ba-out ba-n @ 4 * s" FB_OUT" ba-env ba-write
  ba-n @ 0 ?do
    ba-in i 4 * + sf@ f>bf16 ba-round i 2 * + w!
  loop
  ba-round ba-n @ 2 * s" FB_ROUND" ba-env ba-write

  bf16-act-preserve
  ba-in ba-scratch ba-n @ op-bf16-prepare ba-in =
  if ." PASS preserve_prepare_returns_input" else ." FAIL preserve_prepare_returns_input" then cr
  bf16-act-reference
  ba-in ba-scratch ba-n @ op-bf16-prepare ba-scratch =
  ba-out ba-scratch ba-n @ 4 * ba-bytes-equal? and
  if ." PASS reference_prepare_fills_scratch" else ." FAIL reference_prepare_fills_scratch" then cr
  ." reference_mode_flag=" bf16-act-reference? if 1 else 0 then . cr
  bf16-act-preserve
  ." preserve_mode_restored=" bf16-act-reference? 0= if 1 else 0 then . cr
  ." BA_ACT_OK" cr ;

ba-run
." FINAL_DEPTH=" depth . cr
bye
