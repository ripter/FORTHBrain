\ FORTHBrain 009I.4R.3 — bounded performance sanity for the pool exception-safety correction.
\
\ Measures the pool GEMV inline (M <= 64) and dispatch (M > 64) paths plus the
\ GEMM singleton path, before and after the exception-safety wrapping. The
\ M <= 64 inline paths gain a catch boundary; this probe quantifies that cost.
\ Dispatch-path code (M > 64) is unchanged and is measured as a control.
\
\ Fixture fills use explicit outer/inner loop indices (i inside the inner loop,
\ j outside it is invalid Forth), and bench targets are compiled wrapper words
\ because `[']` is compile-only in Gforth 1.0.2.

require ../../../forthbrain.fs
require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/model-native.fs
require ../../../src/gemm-native.fs

\ Fixtures use allocate (16-byte aligned like real model/scratch buffers).
0 Value wbuf16   0 Value wbuf257
0 Value xbuf
0 Value y16      0 Value y257
Create fp16-scales
  $3C00 , $3C01 , $3BFF , $3D00 , $3E00 , $3DFF , $3C02 , $3BFE ,

: fill-q8 ( addr nblk seed -- )
  { addr nblk seed }
  nblk 0 ?do
    fp16-scales i 7 and cells + @  addr i 34 * + w!
    32 0 ?do
      seed i 31 * + j 67 * + i j * 13 * + 255 mod 127 - addr j 34 * + i + 2 + c!
    loop
  loop ;

: alloc-fixtures ( -- )
  16  128 5 rshift * allocate throw to wbuf16
  257 128 5 rshift * allocate throw to wbuf257
  128 5 rshift           allocate throw to xbuf
  16  4 * 64 +           allocate throw to y16
  257 4 * 64 +           allocate throw to y257
  wbuf16  16  128 5 rshift * 37  fill-q8
  wbuf257 257 128 5 rshift * 911 fill-q8
  xbuf 128 5 rshift 113 fill-q8 ;

: free-fixtures ( -- )
  wbuf16 free throw  wbuf257 free throw  xbuf free throw
  y16 free throw  y257 free throw ;

: bench-ns ( xt n -- ns-per-op )
  { xt n }
  utime drop { t0 }
  n 0 ?do xt execute loop
  utime drop { t1 }
  t1 t0 - 1000 * n / ;

\ `[']` is compile-only; these wrappers keep bench targets compiled.
\ gemm-xbuf is a B=2 quantized Q8_0 x (2 * 4 blocks).
0 Value gemm-xbuf
: bench-inline-q8 ( -- ) wbuf16 xbuf y16 16 128 pool-gemv-q8_0 ;
: bench-dispatch-q8 ( -- ) wbuf257 xbuf y257 257 128 pool-gemv-q8_0 ;
: bench-gemm16 ( -- ) wbuf16 gemm-xbuf y16 2 16 32 pool-gemm-q8_0 ;

: run-benches-q8 ( nw -- )
  { nw }
  nw pool-init
  5000 pool-set-spin
  ." BENCH_SESSION nw=" nw . ." spin=" pool-spin-limit @ . cr
  alloc-fixtures
  2 4 * 34 * allocate throw to gemm-xbuf
  gemm-xbuf 8 55 fill-q8
  ['] bench-inline-q8 60000 bench-ns
  ." BENCH_INLINE_Q8_M16_NS=" . cr
  ['] bench-dispatch-q8 2000 bench-ns
  ." BENCH_DISPATCH_Q8_M257_NS=" . cr
  ['] bench-gemm16 2000 bench-ns
  ." BENCH_GEMM_SINGLETON_M16_NS=" . cr
  gemm-xbuf free throw
  free-fixtures
  pool-destroy ;

1 run-benches-q8
3 run-benches-q8
." 009I4R3_PERF_SANITY_DONE" cr
bye
