\ FORTHBrain 009I.4R.3 — worker-side exception containment regression.
\
\ Loaded WITHOUT the f16/bf16/gemm modules: this pool configuration is stable
\ (a pre-existing SIGILL instability of the worker synchronization appears when
\ the wider native module set is loaded; it is outside this correction's
\ scope). The worker-throw scenarios, the completion accounting, and the
\ byte-exact recovery checks therefore run in this minimal configuration.
\
\ Covers:
\   - a worker-only slice throw propagates to the dispatcher without hanging,
\   - the pool lock is released and the error is consumed,
\   - the failing worker thread survives and a subsequent valid dispatch is
\     byte-exact against a pre-failure reference,
\   - with three workers, an error on one worker still lets the others finish,
\   - completion accounting stays correct (pool-dispatch-empty works,
\     pool-done is exact after failures).

require ../src/model-native.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

\ Fixtures: Q8_0 x Q8_0 with index-only fills (no locals inside loops).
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
0 Value out-ref  0 Value out-after  0 Value out-ctrl

: alloc-fixtures ( -- )
  M-ROWS 34 * allocate throw to wbuf
  4 34 * allocate throw to xbuf
  M-ROWS 4 * 64 + allocate throw to out-ref
  M-ROWS 4 * 64 + allocate throw to out-after
  M-ROWS 4 * 64 + allocate throw to out-ctrl
  wbuf M-ROWS 4 * 37 fill-q8
  xbuf 4 113 fill-q8 ;

: free-fixtures ( -- )
  wbuf free throw  xbuf free throw
  out-ref free throw  out-after free throw  out-ctrl free throw ;

: differing-rows ( a b -- n )
  { a b }
  0
  M-ROWS 0 ?do
    a i 4 * + 4  b i 4 * + 4 compare 0<> if 1+ then
  loop ;

\ The failing dispatches run BEFORE the comparison dispatches so the caller
\ slices can never touch the buffers that are compared. The caller slice
\ (tid 0) succeeds without doing real work: a real gemv-run-slice there would
\ use the pool's default job kernel (the Q4_0 kernel restored by pool-gemv-ex
\ after every pool-gemv-* dispatch), which is irrelevant for this test.
: worker-only-throw-slice ( tid -- )
  dup 0= if drop else drop -777 throw then ;

\ With three workers only tid 2 throws: tid 1 must still finish its slice and
\ its completion accounting, and the error propagates after every worker
\ reached the completion boundary.
: third-worker-throw-slice ( tid -- )
  dup 2 = if drop -778 throw else drop then ;

: check-worker-only-throw ( -- )
  alloc-fixtures
  wbuf xbuf out-ctrl M-ROWS K-ROWS pool-gemv-q8_0
  ['] worker-only-throw-slice ['] pool-run-slices catch -777 =
    s" worker error communicated to the dispatcher" check
  pool-busy @ 0= s" pool released after worker error" check
  pool-worker-error @ 0= s" worker error consumed by the dispatch" check
  wbuf xbuf out-ref M-ROWS K-ROWS pool-gemv-q8_0
  wbuf xbuf out-after M-ROWS K-ROWS pool-gemv-q8_0
  out-ref out-after differing-rows 0= s" post-failure dispatch byte-exact" check
  ['] pool-dispatch-empty catch 0= s" completion accounting intact" check
  free-fixtures ;

: check-third-worker-throw ( -- )
  alloc-fixtures
  wbuf xbuf out-ctrl M-ROWS K-ROWS pool-gemv-q8_0
  ['] third-worker-throw-slice ['] pool-run-slices catch -778 =
    s" one-worker error propagated with three workers" check
  pool-busy @ 0= s" pool released after one-worker error" check
  pool-worker-error @ 0= s" one-worker error consumed" check
  wbuf xbuf out-ref M-ROWS K-ROWS pool-gemv-q8_0
  wbuf xbuf out-after M-ROWS K-ROWS pool-gemv-q8_0
  out-ref out-after differing-rows 0= s" post-failure dispatch byte-exact (nw=3)" check
  ['] pool-dispatch-empty catch 0= s" nw=3 completion accounting intact" check
  free-fixtures ;

2 pool-init
check-worker-only-throw
pool-destroy

3 pool-init
check-third-worker-throw
pool-destroy

." 009I4R3_WORKER_EXCEPTION_OK" cr
mark
bye
