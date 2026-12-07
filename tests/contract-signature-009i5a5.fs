\ Model-free coverage of the signature shared by reset and validity checks.
require ../forthbrain.fs
require ../src/qwen35-model.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

: changes-signature ( addr -- )
  { addr }
  addr @ { original }
  original 1 xor addr !
  q35m-sig-matches? 0= s" execution policy cell must affect the signature" check
  original addr !
  q35m-sig-matches? s" restored policy matches" check ;

: family-fields ( rec -- )
  { rec }
  rec contract-tier-field         changes-signature
  rec contract-min-align-field    changes-signature
  rec contract-batch-capable       changes-signature
  rec contract-worker-invariant   changes-signature
  rec contract-m-parity            changes-signature
  rec contract-min-k               changes-signature
  rec contract-max-b               changes-signature
  rec contract-pool-safe           changes-signature
  rec contract-abi-class           changes-signature
  rec contract-k-blk               changes-signature
  rec contract-gemv-xt             changes-signature
  rec contract-op-mm-xt            changes-signature
  rec contract-pool-gemv-slot       changes-signature
  rec contract-pool-descriptor     changes-signature
  rec contract-pool-descriptor cell+ changes-signature
  rec contract-pool-descriptor 2 cells + changes-signature ;

: equivalent-boolean ( addr -- )
  dup @ >r -1 over !
  q35m-sig-matches? s" equivalent truth value retains identity" check
  r> swap ! ;

: target-a ( -- ) ;
: target-b ( -- ) ;
' target-a contract-forwarder: selected-target
' target-a contract-forwarder: dormant-target

: test-signature ( -- )
  q35m-cur-sig q35m-write-sig q35m-cur-sig - /q35m-sig =
    s" writer fills exactly the allocated signature" check
  q35m-snapshot
  q35m-sig-matches? s" portable snapshot matches" check
  kernel-contract-q8 family-fields
  kernel-contract-f16 family-fields
  kernel-contract-bf16 family-fields
  kernel-contract-profile changes-signature
  kernel-contract-q8 contract-batch-capable equivalent-boolean
  123 kernel-contract-q8 contract-name-u !
  q35m-sig-matches? s" diagnostic metadata does not change the signature" check
  kernel-contract-q8 GATE-FAIL-RAW-UNSET pair-fail drop
  q35m-sig-matches? s" gate diagnostics do not enter the signature" check
  contract-gate-fail-code @ GATE-FAIL-RAW-UNSET =
    s" reading the signature leaves gate diagnostics alone" check
  ['] selected-target is op-rmsnorm
  q35m-sig-matches? 0= s" changed active op invalidates" check
  q35m-snapshot
  ['] target-b ['] dormant-target >body !
  q35m-sig-matches? s" dormant forwarder is ignored" check
  ['] target-b ['] selected-target >body !
  q35m-sig-matches? 0= s" changed active op target invalidates" check
  ['] selected-target kernel-contract-bf16 contract-gemm-single-xt !
  q35m-snapshot
  kernel-contract-bf16 CONTRACT-RAW ['] target-b TIER-SCALAR contract-qualify-kernel
  q35m-sig-matches? s" dormant ABI qualification is ignored" check
  kernel-contract-bf16 CONTRACT-INLINE ['] target-b TIER-SCALAR contract-qualify-kernel
  q35m-sig-matches? 0= s" qualification of active resolved inline token invalidates" check
  q35m-snapshot
  kernel-contract-bf16 CONTRACT-INLINE ['] target-b TIER-SCALAR contract-qualify-kernel
  q35m-sig-matches? s" idempotent qualification retains identity" check
  depth 0= s" stack balanced" check
  ." 009I5A5_SIGNATURE_OK" cr ;

test-signature bye
