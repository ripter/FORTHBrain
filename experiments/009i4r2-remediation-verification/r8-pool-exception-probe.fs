\ FORTHBrain 009I.4R.2 — independent R8 checks.
\
\ R8's corrected ordering is re-tested with a LIVE worker (the 009I.4R review
\ probe tested rejection with no live dispatch), and the exception paths of the
\ pool wrappers are compared:
\   * pool-dispatch-and-wait holds a caller-slice exception until workers finish
\   * the GEMM singleton path (M <= 64) releases the pool before rethrowing
\   * the pool GEMV dispatch path releases the pool and restores the kernel XT
\   * the pool GEMV inline paths (M <= 64) are checked for the same guarantee
\
\ Kernel-throw checks run with a one-worker pool: a worker-side exception is not
\ contained by the pool (observed separately), so those checks must not dispatch
\ to a live worker thread.

require ../../forthbrain.fs
require ../../src/f16-native.fs
require ../../src/bf16-native.fs
require ../../src/model-native.fs
require ../../src/gemm-native.fs
require ../../src/ssm-native.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

Variable worker-entered   0 worker-entered !
Variable caller-signal    0 caller-signal !
Variable worker-finished  0 worker-finished !
Variable worker-saw-busy  -1 worker-saw-busy !
Variable rejections       0 rejections !

: submit-gemm  ( -- ) 0 0 0 3 65 32 pool-gemm-q8_0 ;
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
    pool-busy @ worker-saw-busy !
    1 worker-finished atomic!@ drop
  then ;

: check-live-rejection ( -- )
  111 gemm-j-M !  112 ssm-j-nv !  113 ssm-c-cd !
  action-of pool-slice-fn { old-slice }
  ['] live-slice ['] pool-run-slices catch -942 =
    s" controller exception propagated" check
  rejections @ 3 = s" all three nested submissions rejected" check
  gemm-j-M @ 111 = s" rejected GEMM submission kept job rows" check
  ssm-j-nv @ 112 = s" rejected SSM delta submission kept head count" check
  ssm-c-cd @ 113 = s" rejected SSM convolution kept channel count" check
  worker-finished @ 1 = s" worker finished before the exception propagated" check
  pool-done @ 1 = s" dispatch waited for the worker" check
  worker-saw-busy @ 1 = s" pool lock still held while the worker ran" check
  pool-busy @ 0= s" pool lock released after propagating" check
  action-of pool-slice-fn old-slice = s" slice XT restored" check
  pool-dispatch-empty
  ." LIVE_REJECTIONS=3 DESCRIPTORS_UNCHANGED=1 WORKER_DONE_BEFORE_THROW=1"
  ."  POOL_RELEASED=1 SLICE_XT_RESTORED=1 POOL_REUSABLE=1" cr mark ;

: throwing-kernel ( w x y m k -- ) 2drop 2drop drop -943 throw ;

: check-gemm-singleton-throw ( -- )
  pool-q8-gemm-kernel @ { old }
  ['] throwing-kernel pool-q8-gemm-kernel !
  0 0 0 2 16 32 ['] pool-gemm-q8_0 catch -943 =
    s" GEMM singleton path propagated the kernel error" check
  ." GEMM_SINGLETON_M16_B2_THROW_POOL_BUSY=" pool-busy @ . cr mark
  pool-busy @ 0= s" GEMM singleton path released the pool" check
  old pool-q8-gemm-kernel ! ;

: check-gemv-dispatch-throw ( -- )
  pool-q8-kernel @ { old-q8 }
  job-kernel-xt @ { old-job-xt }
  ['] throwing-kernel pool-q8-kernel !
  0 0 0 65 32 ['] pool-gemv-q8_0 catch -943 =
    s" GEMV dispatch path propagated the kernel error" check
  ." GEMV_Q8_DISPATCH_M65_THROW_POOL_BUSY=" pool-busy @ .
  ."  KERNEL_XT_RESTORED=" job-kernel-xt @ old-job-xt = abs . cr mark
  pool-busy @ 0= s" GEMV dispatch path released the pool" check
  job-kernel-xt @ old-job-xt = s" GEMV dispatch path restored the kernel XT" check
  old-q8 pool-q8-kernel ! ;

: check-gemv-inline-throw ( -- )
  pool-q8-kernel @ { old-q8 }
  ['] throwing-kernel pool-q8-kernel !
  0 0 0 16 32 ['] pool-gemv-q8_0 catch -943 =
    s" GEMV inline path propagated the kernel error" check
  ." GEMV_Q8_INLINE_M16_THROW_POOL_BUSY=" pool-busy @ . cr mark
  ['] pool-dispatch-empty catch 0<> if
    ." GEMV_Q8_INLINE_SUBSEQUENT_POOL_CALL_REJECTED=1" cr mark
  else
    ." GEMV_Q8_INLINE_SUBSEQUENT_POOL_CALL_REJECTED=0" cr mark
  then
  pool-busy @ if pool-release then
  old-q8 pool-q8-kernel !

  pool-q41-kernel @ { old-q41 }
  ['] throwing-kernel pool-q41-kernel !
  0 0 0 16 32 ['] pool-gemv-q4_1 catch -943 =
    s" Q4_1 GEMV inline path propagated the kernel error" check
  ." GEMV_Q41_INLINE_M16_THROW_POOL_BUSY=" pool-busy @ . cr mark
  pool-busy @ if pool-release then
  old-q41 pool-q41-kernel ! ;

: check-f16-bf16-inline-throw ( -- )
  pool-f16-kernel @ { old-f16 }
  ['] throwing-kernel pool-f16-kernel !
  0 0 0 16 32 ['] pool-gemv-f16 catch -943 =
    s" F16 GEMV inline path propagated the kernel error" check
  ." GEMV_F16_INLINE_M16_THROW_POOL_BUSY=" pool-busy @ . cr mark
  pool-busy @ if pool-release then
  old-f16 pool-f16-kernel !

  pool-bf16-kernel @ { old-bf16 }
  ['] throwing-kernel pool-bf16-kernel !
  0 0 0 16 32 ['] pool-gemv-bf16 catch -943 =
    s" BF16 GEMV inline path propagated the kernel error" check
  ." GEMV_BF16_INLINE_M16_THROW_POOL_BUSY=" pool-busy @ . cr mark
  pool-busy @ if pool-release then
  old-bf16 pool-bf16-kernel ! ;

2 pool-init
check-live-rejection
pool-destroy

1 pool-init
check-gemm-singleton-throw
check-gemv-dispatch-throw
check-gemv-inline-throw
check-f16-bf16-inline-throw
pool-destroy
." 009I4R2_R8_POOL_DONE" cr mark
bye
