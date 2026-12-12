require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require ../../../src/batch-ops.fs
s" apple-arm64" backend-load
: flushout ( -- ) outfile-id flush-file drop ;
Variable t-us
: med3 ( a b c -- n ) 2dup min -rot 2dup max -rot min max min ;
: lm-head ( qB qreps -- us ) { qB qreps }
  5120 248320 2 * * allocate throw { qW }
  qB 5120 * 4 *     allocate throw { qX }
  qB 248320 * 4 *   allocate throw { qY }
  qW 5120 248320 2 * * 0 fill
  qX qB 5120 * 4 * 0 fill
  qY qB 248320 * 4 * 0 fill
  qW qX qY qB 248320 5120 pool-gemm-bf16
  3 0 ?do
    utime drop { t0 }
    qreps 0 ?do qW qX qY qB 248320 5120 pool-gemm-bf16 loop
    utime drop t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qW free throw qX free throw qY free throw ;
: main ( -- )
  10 forthbrain-parallel-on
  1 1 lm-head ." LMHEAD bf16 M=248320 K=5120 B=1 us=" . cr flushout
  8 1 lm-head ." LMHEAD bf16 M=248320 K=5120 B=8 us=" . cr flushout
  forthbrain-parallel-off
  ." LMHEAD_DONE" cr flushout ;
main bye
