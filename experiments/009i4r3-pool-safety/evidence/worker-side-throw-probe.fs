\ FORTHBrain 009I.4R.3 — BEFORE-state reproduction of the worker-side failure.
\
\ With the pre-fix worker body, a worker slice that throws terminates the
\ worker thread while the dispatcher waits for its completion forever: the
\ process hangs. This probe is driven by a bounded subprocess timeout; the
\ hang itself is the measured result.
\
\ A throwing worker kernel is exercised through the real dispatch path
\ (M = 65 > 64) with a live two-worker pool. All slices throw; the caller
\ slice error also fires, but the worker thread must survive the failure —
\ which it cannot before 009I.4R.3.

require ../../../forthbrain.fs
require ../../../src/model-native.fs

: mark ( -- ) outfile-id flush-file drop ;
: throwing-kernel ( w x y m k -- ) 2drop 2drop drop -943 throw ;
: report-hang ( -- ) ." WORKER_THROW_COMPLETED" cr mark ;
0 Value wbuf   0 Value xbuf   0 Value ybuf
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

: setup ( -- )
  65 34 * allocate throw to wbuf
  4 34 * allocate throw to xbuf
  65 4 * 64 + allocate throw to ybuf
  wbuf 65 4 * 5 fill-q8
  xbuf 4 9 fill-q8 ;

: run ( -- )
  2 pool-init
  setup
  ['] throwing-kernel job-kernel-xt !
  wbuf xbuf ybuf 65 128 ['] pool-gemv catch ." WORKER_THROW_ERR=" . cr mark
  report-hang
  pool-destroy ;
run
bye
