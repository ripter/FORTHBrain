\ FORTHBrain 009I.4R.2 — independent R4 check.
\
\ The 009I.4R.1 compatibility token treats the built-in `partition-align4`
\ policy as reduction-tree-invariant across worker counts: `pool-partition-compat-nw`
\ returns 0 whenever the live partitioner XT is `partition-align4`, so a worker
\ count change cannot invalidate reusable state.
\
\ `partition-align4` itself delegates to `partition-uniform` whenever
\ M < 4*nw. This probe measures whether that internal fallback changes the
\ effective row partition (and therefore which rows land in an odd GEMV tail)
\ while the recorded identity and compatibility token stay unchanged.

require ../../src/model-native.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

\ --- Part 1: partition shapes for an in-window matrix ------------------------
65 constant ROWS

: tail-rows ( nw M -- n )   \ rows in a chunk whose count is not a multiple of 4
  { nw M }
  0
  nw 0 ?do
    i nw M partition-align4 { r0 cnt }
    cnt 3 and +
  loop ;

: interior-tail-rows ( nw M -- n )  \ tail rows in any chunk except the last worker's
  { nw M }
  0
  nw 1- 0 ?do
    i nw M partition-align4 { r0 cnt }
    cnt 3 and +
  loop ;

: print-ranges ( nw M -- )
  { nw M }
  nw 0 ?do
    i nw M partition-align4 { r0 cnt }
    ."   tid=" i . ."  r0=" r0 . ."  count=" cnt .
    cnt 3 and 0<> if ."  TAIL=" cnt 3 and . then
    cr
  loop ;

: report-shapes ( -- )
  ." PARTITION_SHAPES M=" ROWS . cr
  3  ROWS print-ranges
  16 ROWS print-ranges
  17 ROWS print-ranges
  ." TAIL_ROWS nw=3 " 3  ROWS tail-rows . cr
  ." TAIL_ROWS nw=16 " 16 ROWS tail-rows . cr
  ." TAIL_ROWS nw=17 " 17 ROWS tail-rows . cr
  ." INTERIOR_TAIL_ROWS nw=3 " 3  ROWS interior-tail-rows . cr
  ." INTERIOR_TAIL_ROWS nw=16 " 16 ROWS interior-tail-rows . cr
  ." INTERIOR_TAIL_ROWS nw=17 " 17 ROWS interior-tail-rows . cr
  3  ROWS interior-tail-rows 0= s" nw=3 keeps interior chunks 4-row aligned" check
  16 ROWS interior-tail-rows 0= s" nw=16 keeps interior chunks 4-row aligned" check
  17 ROWS interior-tail-rows 0<> s" nw=17 moves rows into interior tails" check ;

\ --- Part 2: identity and compatibility token are blind to the fallback ------
: report-identity ( -- )
  3 pool-init
  ." IDENTITY nw=3 xt=" pool-partition-identity >name name>string type
  ."  compat_nw=" pool-partition-compat-nw . cr
  pool-partition-identity ['] partition-align4 =
    s" nw=3 identity is align4" check
  pool-partition-compat-nw 0= s" nw=3 compatibility token ignores worker count" check
  pool-destroy
  17 pool-init
  ." IDENTITY nw=17 xt=" pool-partition-identity >name name>string type
  ."  compat_nw=" pool-partition-compat-nw . cr
  pool-partition-identity ['] partition-align4 =
    s" nw=17 identity is still align4" check
  pool-partition-compat-nw 0= s" nw=17 compatibility token still ignores worker count" check
  pool-destroy ;

\ --- Part 3: do the bytes differ on an in-window shape? ---------------------
\ Fixtures use `allocate` (16-byte aligned like real model/scratch buffers)
\ rather than dictionary `allot`; the NEON kernels require aligned buffers.
128 constant K1
K1 5 rshift 34 * constant RB1
0 Value wbuf   0 Value xbuf
0 Value out-nw3  0 Value out-nw16  0 Value out-nw17  0 Value out-uni3  0 Value out-scalar

Create fp16-scales
  $3C00 , $3C01 , $3BFF , $3D00 , $3E00 , $3DFF , $3C02 , $3BFE ,

: alloc-fixtures ( -- )
  ROWS RB1 * allocate throw to wbuf
  RB1        allocate throw to xbuf
  ROWS 4 * 64 + allocate throw to out-nw3
  ROWS 4 * 64 + allocate throw to out-nw16
  ROWS 4 * 64 + allocate throw to out-nw17
  ROWS 4 * 64 + allocate throw to out-uni3
  ROWS 4 * 64 + allocate throw to out-scalar ;

: free-fixtures ( -- )
  wbuf free throw  xbuf free throw
  out-nw3 free throw  out-nw16 free throw  out-nw17 free throw
  out-uni3 free throw  out-scalar free throw ;

: fill-q8 ( addr nblocks seed -- )
  { addr nblk seed }
  nblk 0 ?do
    addr i 34 * + { blk }
    fp16-scales i 7 and cells + @  blk w!
    32 0 ?do
      seed i 31 * + j 67 * + i j * 13 * + 255 mod 127 - blk i + 2 + c!
    loop
  loop ;

: differing-rows ( a b -- n )
  { a b }
  0
  ROWS 0 ?do
    a i 4 * + 4  b i 4 * + 4 compare 0<> if 1+ then
  loop ;

: run-shape ( -- )
  alloc-fixtures
  wbuf ROWS K1 5 rshift * 37 fill-q8
  xbuf K1 5 rshift 113 fill-q8
  wbuf xbuf out-scalar ROWS K1 gemv-q8_0-q8_0-scalar
  ['] partition-align4 pool-set-partitioner
  3 pool-init
  wbuf xbuf out-nw3 ROWS K1 pool-gemv-q8_0
  pool-destroy
  16 pool-init
  wbuf xbuf out-nw16 ROWS K1 pool-gemv-q8_0
  pool-destroy
  17 pool-init
  wbuf xbuf out-nw17 ROWS K1 pool-gemv-q8_0
  pool-destroy
  ['] partition-uniform pool-set-partitioner
  3 pool-init
  wbuf xbuf out-uni3 ROWS K1 pool-gemv-q8_0
  pool-destroy
  ['] partition-align4 pool-set-partitioner
  ." SHAPE M=" ROWS . ." K=" K1 . cr
  ." NATIVE_NW3_VS_SCALAR_DIFFERENT_ROWS=" out-nw3 out-scalar differing-rows . cr
  ." ALIGN4_NW3_VS_NW16_DIFFERENT_ROWS=" out-nw3 out-nw16 differing-rows . cr
  ." ALIGN4_NW3_VS_NW17_DIFFERENT_ROWS=" out-nw3 out-nw17 differing-rows . cr
  ." ALIGN4_NW17_VS_UNIFORM_NW3_DIFFERENT_ROWS=" out-nw17 out-uni3 differing-rows . cr
  ." ALIGN4_NW3_VS_UNIFORM_NW3_DIFFERENT_ROWS=" out-nw3 out-uni3 differing-rows . cr
  free-fixtures ;

report-shapes
report-identity
run-shape
." 009I4R2_R4_PARTITION_WINDOW_DONE" cr
bye
