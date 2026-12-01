\ FORTHBrain 009A.1 — Optional persistent worker-pool integration.
\ This is a runtime/hardware-adjacent module, not part of the portable core.
require interactive-gemv.fs
require parallel-gemv-q4_0-q8_0.fs

: pool-quiescent ( -- )
  pool-busy @ 0<> if
    s" cannot modify matvec binding while parallel execution is active" exception throw
  then ;
' pool-quiescent is ?matvec-quiescent

: matvec-parallel-on ( nw -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  5000 pool-set-spin
  pool-init
  ['] pool-gemv matvec-use ;
: matvec-parallel-kernel ( worker-xt -- )
  ?matvec-quiescent
  dup 0= if drop s" invalid null worker kernel xt" exception throw then
  pool-set-kernel ;
: matvec-parallel-off ( -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  matvec-current ['] pool-gemv = if matvec-restore then ;
: matvec-info ( -- )
  ." matvec-q4-q8 -> " matvec-current .xt-name
  ."  (saved-depth=" mv-sp @ 0 .r ." )" cr
  pool-info ;
