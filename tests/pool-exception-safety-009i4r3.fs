\ FORTHBrain 009I.4R.3 — pool exception-safety regression (V1 + live rejection).
\
\ Covers:
\   V1  the four pool GEMV inline (M <= 64) paths release the pool lock when a
\       replaceable kernel throws, propagate the original error, and leave the
\       pool reusable; the kernel slot is untouched; M = 0 stays a no-op.
\   D   the dispatch path (M > 64) releases the pool and restores the job
\       kernel XT on a kernel throw; a retry is byte-exact (runs with one
\       worker so no worker thread is involved).
\   N   nested-submission rejection with a live worker remains correct
\       (identical scenario to the archived R8 live-worker probe).
\
\ Worker-side exception containment lives in tests/pool-worker-exception-009i4r3.fs
\ (this probe's module set exhibits a pre-existing, out-of-scope SIGILL
\ instability of the worker synchronization; the minimal module set does not).

require ../forthbrain.fs
require ../src/f16-native.fs
require ../src/bf16-native.fs
require ../src/model-native.fs
require ../src/gemm-native.fs
require ../src/ssm-native.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

: throwing-kernel ( w x y m k -- ) 2drop 2drop drop -943 throw ;

\ ---------------------------------------------------------------------------
\ V1 — inline paths: throw, release, restore, reuse.
\ ---------------------------------------------------------------------------

\ One check per wrapper: error code propagated, pool released, kernel slot
\ untouched (the inline path never writes it), pool reusable afterwards.
: check-q8-inline-throw ( -- )
  pool-q8-kernel @ { old }
  ['] throwing-kernel pool-q8-kernel !
  0 0 0 16 32 ['] pool-gemv-q8_0 catch -943 = s" q8 inline propagated kernel error" check
  pool-q8-kernel @ ['] throwing-kernel = s" q8 inline untouched kernel slot" check
  pool-busy @ 0= s" q8 inline released the pool" check
  ['] pool-dispatch-empty catch 0= s" q8 inline pool reusable" check
  old pool-q8-kernel ! ;

: check-q41-inline-throw ( -- )
  pool-q41-kernel @ { old }
  ['] throwing-kernel pool-q41-kernel !
  0 0 0 16 32 ['] pool-gemv-q4_1 catch -943 = s" q41 inline propagated kernel error" check
  pool-busy @ 0= s" q41 inline released the pool" check
  ['] pool-dispatch-empty catch 0= s" q41 inline pool reusable" check
  old pool-q41-kernel ! ;

: check-f16-inline-throw ( -- )
  pool-f16-kernel @ { old }
  ['] throwing-kernel pool-f16-kernel !
  0 0 0 16 32 ['] pool-gemv-f16 catch -943 = s" f16 inline propagated kernel error" check
  pool-busy @ 0= s" f16 inline released the pool" check
  ['] pool-dispatch-empty catch 0= s" f16 inline pool reusable" check
  old pool-f16-kernel ! ;

: check-bf16-inline-throw ( -- )
  pool-bf16-kernel @ { old }
  ['] throwing-kernel pool-bf16-kernel !
  0 0 0 16 32 ['] pool-gemv-bf16 catch -943 = s" bf16 inline propagated kernel error" check
  pool-busy @ 0= s" bf16 inline released the pool" check
  ['] pool-dispatch-empty catch 0= s" bf16 inline pool reusable" check
  old pool-bf16-kernel ! ;

\ M = 0 must stay a no-op that never calls the kernel.
: check-zero-rows-inline ( -- )
  pool-q8-kernel @ { old }
  ['] throwing-kernel pool-q8-kernel !
  0 0 0 0 32 ['] pool-gemv-q8_0 catch 0= s" M=0 inline no-op even with throwing kernel" check
  pool-busy @ 0= s" M=0 inline released the pool" check
  old pool-q8-kernel ! ;

\ ---------------------------------------------------------------------------
\ Fixtures for the byte-exact dispatch retry check (Q8_0 x Q8_0).
\ ---------------------------------------------------------------------------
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
0 Value out-ref  0 Value out-after

: alloc-fixtures ( -- )
  \ 009I.5A.1 — correct the pre-existing fixture defect: M-ROWS 34 * under-allocates
  \ the Q8_0 weight buffer. fill-q8 writes M-ROWS * (K-ROWS/32) blocks of 34 bytes
  \ (65 * 4 * 34 = 8,840 bytes), i.e. 6,630 bytes past a 2,210-byte allocation,
  \ which can contaminate adjacent heap and flake the post-failure retry check.
  M-ROWS K-ROWS 32 / * 34 * allocate throw to wbuf
  4 34 * allocate throw to xbuf
  M-ROWS 4 * 64 + allocate throw to out-ref
  M-ROWS 4 * 64 + allocate throw to out-after
  wbuf M-ROWS 4 * 37 fill-q8
  xbuf 4 113 fill-q8 ;

: free-fixtures ( -- )
  wbuf free throw  xbuf free throw
  out-ref free throw  out-after free throw ;

: differing-rows ( a b -- n )
  { a b }
  0
  M-ROWS 0 ?do
    a i 4 * + 4  b i 4 * + 4 compare 0<> if 1+ then
  loop ;

\ Kernel-throwing dispatch (M = 65 > 64) with a one-worker pool: every slice
\ throws on the caller thread; the pool is released, the job kernel XT is
\ restored (pool-gemv-ex contract), and a retry with the restored kernel is
\ byte-exact against the pre-failure reference.
: check-dispatch-kernel-throw ( -- )
  pool-q8-kernel @ { old }
  job-kernel-xt @ { old-kxt }
  alloc-fixtures
  wbuf xbuf out-ref M-ROWS K-ROWS pool-gemv-q8_0
  ['] throwing-kernel pool-q8-kernel !
  wbuf xbuf out-after M-ROWS K-ROWS ['] pool-gemv-q8_0 catch -943 =
    s" dispatch-path kernel error propagated" check
  job-kernel-xt @ old-kxt = s" dispatch path restored the job kernel XT" check
  pool-busy @ 0= s" dispatch path released the pool" check
  old pool-q8-kernel !
  wbuf xbuf out-after M-ROWS K-ROWS pool-gemv-q8_0
  out-ref out-after differing-rows 0= s" post-failure retry byte-exact" check
  pool-q8-kernel @ old = s" kernel slot restored before retry" check
  free-fixtures ;

\ ---------------------------------------------------------------------------
\ N — nested-submission rejection with a live worker stays correct.
\ ---------------------------------------------------------------------------
Variable worker-entered 0 worker-entered !
Variable caller-signal  0 caller-signal !
Variable worker-finished 0 worker-finished !
Variable rejections 0 rejections !

: submit-gemm ( -- ) 0 0 0 3 65 32 pool-gemm-q8_0 ;
: submit-delta ( -- ) 0 0 0 0 0 0 0 3 1 32 pool-ssm-delta ;
: submit-conv  ( -- ) 0 0 0 0 0 65 4 pool-ssm-conv ;
: attempt ( xt -- ) catch if 1 rejections +! then ;

: live-slice ( tid -- )
  0= if
    begin worker-entered @ 0= while 1 ms repeat
    ['] submit-gemm  attempt
    ['] submit-delta attempt
    ['] submit-conv  attempt
    1 caller-signal atomic!@ drop
    -942 throw
  else
    1 worker-entered atomic!@ drop
    begin caller-signal @ 0= while 1 ms repeat
    20 ms
    pool-busy @ 0= if s" live worker saw the pool released" exception throw then
    1 worker-finished atomic!@ drop
  then ;

: check-live-rejection ( -- )
  2 pool-init
  action-of pool-slice-fn { old-slice }
  ['] live-slice ['] pool-run-slices catch -942 =
    s" controller exception propagated" check
  rejections @ 3 = s" all three nested submissions rejected" check
  worker-finished @ 1 = s" worker finished before the exception propagated" check
  pool-busy @ 0= s" pool lock released after propagating" check
  pool-worker-error @ 0= s" no worker error recorded for the live probe" check
  action-of pool-slice-fn old-slice = s" slice XT restored" check
  ['] pool-dispatch-empty catch 0= s" pool reusable after live rejection" check
  pool-destroy ;

\ ---------------------------------------------------------------------------

1 pool-init
check-q8-inline-throw
check-q41-inline-throw
check-f16-inline-throw
check-bf16-inline-throw
check-zero-rows-inline
check-dispatch-kernel-throw
pool-destroy

check-live-rejection

." 009I4R3_POOL_EXCEPTION_SAFETY_OK" cr
mark
bye
