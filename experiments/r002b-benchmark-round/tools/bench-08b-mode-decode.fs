\ FORTHBrain R002.B — bounded 0.8B decode measurement with selectable backend.
\
\ Mirrors experiments/r002s-m3-max-optimization-spike/tools/bench-08b-decode.fs
\ (same 13-token "Hi" prompt, same greedy sampler, same public engine API) but
\ selects the numerical backend and worker count from the environment so that
\ portable and native execution can be compared on identical inputs, token
\ limits, and threading.
\
\ This exists to re-measure, at the current HEAD, the README claim that 0.8B
\ decode moves from "seconds per token in portable Forth" to "tens of
\ milliseconds per token" with native kernels. The 009H portable baseline was
\ recorded as "gforth-fast 1.0.2 (1 worker, portable Forth)" with a sequential
\ (batch 1) prefill, so the default here is 1 worker and batch 1.
\
\ Environment:
\   FB_BENCH_BACKEND   portable | native          (default portable)
\   FB_BENCH_WORKERS   1..16                       (default 1)
\   FB_BENCH_BATCH     prefill batch size           (default 1)
\   FB_BENCH_MAXNEW    generated-token limit        (default 6)
\   FB_BENCH_PASSES    total passes incl. warmup    (default 3)
\
\ Prints one line per pass; the first pass is a warmup.

require ../../../forthbrain.fs
require ../../../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

: env-u-or ( c-addr u default -- u )
  { ca cu def }
  ca cu getenv dup 0= if 2drop def exit then
  0 0 2swap >number 2drop d>s ;

: env-str-eq ( c-addr u value-a value-u -- flag )
  { ca cu va vu }
  ca cu getenv dup 0= if 2drop false exit then
  va vu str= ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant m08

Create pids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,

Variable r002-nt
Variable r002-backend-native

: emit-label ( n -- )
  dup 0= if drop ." warmup" exit then
  ." pass" dup . ;

: one-pass ( n -- )
  { n | nw batch maxnew }
  s" FB_BENCH_WORKERS" 1 env-u-or to nw
  s" FB_BENCH_BATCH" 1 env-u-or to batch
  s" FB_BENCH_MAXNEW" 6 env-u-or to maxnew
  s" FB_BENCH_BACKEND" s" native" env-str-eq r002-backend-native !
  r002-backend-native @ if fb-use-native else fb-use-portable then
  nw fb-set-workers
  batch fb-set-batch-size
  m08 320 fb-open
  fb-worker-count nw = s" worker count did not apply" check
  fb-reset
  pids 13 maxnew fb-generate-tokens drop
  fb-last-token-count r002-nt !
  ." R002B_08B_MODE backend=" r002-backend-native @ if ." native" else ." portable" then
  ."  nw=" nw . ."  batch=" batch .
  ."  " n emit-label
  ."  tokens=" r002-nt @ . ."  prefill_us=" fb-last-prefill-us .
  ."  decode_us=" fb-last-decode-us .
  ."  eff_batch=" fb-last-effective-batch .
  ."  batch_fb=" fb-last-batch-fallback$ type
  r002-nt @ 1 > if
    r002-nt @ 1 - s>f fb-last-decode-us s>f f/ 1000000e0 f* f. ."  tok/s(incl_sample)"
    fb-last-decode-us s>f r002-nt @ 1 - s>f f/ 1000e0 f/ f. ."  ms/token(incl_sample)"
  then
  ."  ids=" r002-nt @ 0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop
  cr mark
  fb-close ;
." R002B_08B_MODE_START" cr mark
Variable r002-passes
s" FB_BENCH_PASSES" 3 env-u-or r002-passes !

: run-passes ( -- )
  r002-passes @ 0 ?do i one-pass loop ;

run-passes
." R002B_08B_MODE_DONE" cr mark
bye
