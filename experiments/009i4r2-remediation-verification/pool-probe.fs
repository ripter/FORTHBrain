\ R8: reject descriptor publication while a worker is live; wait before
\ propagating the caller-slice exception; exercise the GEMM B=1 shortcut.
require ../../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
Variable worker-entered
Variable caller-throwing
Variable worker-saw-lock
Variable worker-finished
Variable rejections
: submit-gemm ( -- ) 0 0 0 3 65 32 pool-gemm-q8_0 ;
: submit-delta ( -- ) 0 0 0 0 0 0 0 3 1 32 pool-ssm-delta ;
: submit-conv ( -- ) 0 0 0 0 0 65 4 pool-ssm-conv ;
: sample-rejection ( xt -- )
  catch if 1 rejections +! then ;

: live-slice ( tid -- )
  if
    1 worker-entered atomic!@ drop
    begin caller-throwing @ 0= while 1 ms repeat
    30 ms
    pool-busy @ worker-saw-lock !
    1 worker-finished atomic!@ drop
  else
    begin worker-entered @ 0= while 1 ms repeat
    ['] submit-gemm sample-rejection
    ['] submit-delta sample-rejection
    ['] submit-conv sample-rejection
    1 caller-throwing atomic!@ drop
    -942 throw
  then ;
: dispatch-failure ( -- ) ['] live-slice pool-run-slices ;

: check-live-failure ( -- )
  111 gemm-j-M ! 112 ssm-j-nv ! 113 ssm-c-cd !
  action-of pool-slice-fn { old-slice }
  ['] dispatch-failure catch -942 = s" controller exception propagated" check
  rejections @ 3 = s" all nested submissions rejected" check
  gemm-j-M @ 111 = s" rejected GEMM kept job rows" check
  ssm-j-nv @ 112 = s" rejected delta kept job heads" check
  ssm-c-cd @ 113 = s" rejected convolution kept job channels" check
  worker-finished @ 1 = pool-done @ 1 = and s" return waited for worker" check
  worker-saw-lock @ 1 = s" lock still held during worker slice" check
  pool-busy @ 0= s" pool unlocked after propagating error" check
  action-of pool-slice-fn old-slice = s" dispatch XT restored" check
  pool-dispatch-empty
  ." LIVE_REJECTIONS=3 DESCRIPTORS_UNCHANGED=1 WORKER_DONE_BEFORE_THROW=1 POOL_REUSABLE=1" cr ;

: throwing-gemv ( w x y m k -- ) 2drop 2drop drop -943 throw ;
: submit-singleton ( -- ) 0 0 0 1 16 32 pool-gemm-q8_0 ;
: check-small-gemv ( -- )
  pool-q8-kernel @ { old-kernel }
  ['] throwing-gemv pool-q8-kernel !
  ['] submit-singleton catch -943 = s" singleton GEMM propagated kernel error" check
  ." SINGLETON_GEMM_B1_M16_THROW_POOL_BUSY=" pool-busy @ . cr
  old-kernel pool-q8-kernel !
  \ Recover the probe process if the inspected path stranded the lock.
  pool-busy @ if pool-release then ;

2 pool-init
check-live-failure
check-small-gemv
pool-destroy
bye
