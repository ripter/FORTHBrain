\ FORTHBrain 009I.4R.3 — partition compatibility token regression (V2).
\
\ `partition-align4` delegates to `partition-uniform` whenever M < 4*nw, so its
\ effective row partition is only worker-count invariant while the bound
\ model's smallest partitioned matrix height (min-m over 2-D tensors with more
\ than 64 rows) satisfies min-m >= 4*nw. The compatibility token must:
\   - return the worker count when no bound is published (conservative),
\   - return 0 across worker counts entirely inside the aligned regime,
\   - change exactly when a worker count crosses the fallback boundary,
\   - capture the worker count for non-align4 policies regardless of bound.

require ../src/model-native.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

: token-at-nw ( nw -- n )
  { nw }
  nw pool-init
  pool-partition-compat-nw { tok }
  pool-destroy
  tok ;

\ --- Part 1: token behaviour versus published bound and worker count ---------

: check-tokens ( -- )
  \ No published bound: every worker count is captured (conservative).
  0 pool-partition-min-m !
  ." TOKEN no-bound nw3=" 3 token-at-nw . ." nw16=" 16 token-at-nw .
  ."  nw17=" 17 token-at-nw . cr
  3 token-at-nw 3 = s" no bound: align4 captures nw=3" check
  16 token-at-nw 16 = s" no bound: align4 captures nw=16" check
  17 token-at-nw 17 = s" no bound: align4 captures nw=17" check

  \ Bound 65 (the synthetic in-window matrix): 4*16 = 64 <= 65 stays aligned,
  \ 4*17 = 68 > 65 falls back. The token changes exactly at that boundary.
  65 pool-partition-min-m !
  ." TOKEN bound65 nw3=" 3 token-at-nw . ." nw16=" 16 token-at-nw .
  ."  nw17=" 17 token-at-nw . cr
  3 token-at-nw 0 = s" bound65: nw=3 in aligned regime (token 0)" check
  16 token-at-nw 0 = s" bound65: nw=16 in aligned regime (token 0)" check
  17 token-at-nw 17 = s" bound65: nw=17 crosses the fallback (token nw)" check
  16 token-at-nw 17 token-at-nw <> s" bound65: boundary crossing changes the token" check
  3 token-at-nw 16 token-at-nw = s" bound65: within-regime reuse preserved" check

  \ Bound 192 (validated SmolLM2 shape): every supported worker count is
  \ aligned (4*32 = 128 <= 192), so worker changes stay eligible.
  192 pool-partition-min-m !
  ." TOKEN bound192 nw3=" 3 token-at-nw . ." nw16=" 16 token-at-nw .
  ."  nw32=" 32 token-at-nw . cr
  3 token-at-nw 0 = s" bound192: nw=3 aligned" check
  16 token-at-nw 0 = s" bound192: nw=16 aligned" check
  32 token-at-nw 0 = s" bound192: nw=32 aligned" check

  \ Custom policy: worker count always captured, bound or not.
  ['] partition-uniform pool-set-partitioner
  ." TOKEN uniform-bound192 nw3=" 3 token-at-nw . ." nw17=" 17 token-at-nw . cr
  3 token-at-nw 3 = s" uniform: token captures nw=3" check
  17 token-at-nw 17 = s" uniform: token captures nw=17" check
  ['] partition-align4 pool-set-partitioner
  0 pool-partition-min-m ! ;

\ --- Part 2: synthetic M=65 K=128 reproduction across the boundary -------------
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

65 constant M-ROWS
128 constant K-ROWS
0 Value wbuf   0 Value xbuf
0 Value out3  0 Value out16  0 Value out17

: alloc-fixtures ( -- )
  M-ROWS 34 * allocate throw to wbuf
  4 34 * allocate throw to xbuf
  M-ROWS 4 * 64 + allocate throw to out3
  M-ROWS 4 * 64 + allocate throw to out16
  M-ROWS 4 * 64 + allocate throw to out17
  wbuf M-ROWS 4 * 37 fill-q8
  xbuf 4 113 fill-q8 ;

: free-fixtures ( -- )
  wbuf free throw  xbuf free throw
  out3 free throw  out16 free throw  out17 free throw ;

: differing-rows ( a b -- n )
  { a b }
  0
  M-ROWS 0 ?do
    a i 4 * + 4  b i 4 * + 4 compare 0<> if 1+ then
  loop ;

: run-shapes ( -- )
  alloc-fixtures
  65 pool-partition-min-m !
  3 pool-init
  wbuf xbuf out3 M-ROWS K-ROWS pool-gemv-q8_0
  pool-destroy
  16 pool-init
  wbuf xbuf out16 M-ROWS K-ROWS pool-gemv-q8_0
  pool-destroy
  17 pool-init
  wbuf xbuf out17 M-ROWS K-ROWS pool-gemv-q8_0
  pool-destroy
  ." ROWS_M65 nw3_vs_nw16_diff=" out3 out16 differing-rows .
  ."  nw3_vs_nw17_diff=" out3 out17 differing-rows . cr
  out3 out16 differing-rows 0= s" aligned regime nw=3 vs nw=16 byte-identical" check
  out3 out17 differing-rows 0<> s" fallback nw=17 changes output rows" check
  \ The token must distinguish exactly those two configurations:
  3 token-at-nw 16 token-at-nw =
    s" token equal within the aligned regime" check
  16 token-at-nw 17 token-at-nw <>
    s" token differs across the fallback boundary" check
  free-fixtures ;

check-tokens
run-shapes
0 pool-partition-min-m !
." 009I4R3_PARTITION_COMPAT_OK" cr
mark
bye
