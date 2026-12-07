\ FORTHBrain 009A.1 — Optional persistent worker-pool integration.
\ This is a runtime/hardware-adjacent module, not part of the portable core.
require interactive-gemv.fs
require parallel-gemv-q4_0-q8_0.fs
require kernel-contract.fs

: pool-plan-contract-slice ( tid rec rb M W -- )
  { tid rec rb M W }
  tid pool-nw @ M pool-partitioner { r0 count }
  count if
    r0 M u> count M r0 - u> or abort" contract: invalid worker range"
    rec count W r0 rb * + contract-check-row-shape
  then
  r0 tid pool-row-plan-entry !
  count tid pool-row-plan-entry cell+ ! ;

\ The controller owns the pool. Freeze each checked range so workers use the
\ exact start/count checked here, even if a custom partitioner has state.
: pool-prepare-contract-slices ( rec rb M W -- )
  { rec rb M W }
  rec contract-m-parity @ 0= rec contract-min-align-field @ 0= and if exit then
  0 begin dup pool-nw @ < while
    dup rec rb M W pool-plan-contract-slice
    1+
  repeat drop
  1 pool-row-plan-active ! ;

: pool-contract-gemv ( W x y M K row-bytes kernel-xt rec -- )
  { W x y M K rb xt rec }
  rec M K W contract-check-gemv
  pool-acquire
  M 64 <= if
    M 0> if
      W x y M K xt ['] (gemv-dispatch-single) catch ?dup if
        >r pool-release r> throw
      then
    then
  else
    rec ['] contract-check-worker catch ?dup if >r pool-release r> throw then
    rec rb M W ['] pool-prepare-contract-slices catch ?dup if >r pool-release r> throw then
    W x y M K rb xt ['] (pool-gemv-rows-acquired) catch ?dup if
      >r pool-release r> throw
    then
  then
  pool-release ;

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
