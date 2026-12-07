\ FORTHBrain 009I.5B — model-free smoke probe: strict candidate selection through
\ the real production backend words, record publication, gate eligibility and a
\ real pooled dispatch through the production pool wrapper.
\
\ Top-level scripts only: no `{ }` locals at top level (this Gforth maps them
\ in reverse order), no `[']` outside a definition.

require ../../../forthbrain.fs
require ../../../src/kernel-contract.fs
require ../../../src/batch-ops.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs

: check ( flag a u -- ) rot 0= if type cr abort" 009I5B CHECK FAILED" else 2drop then ;

s" apple-arm64" backend-load s" apple backend loaded" check

\ --- pooled selection: 8 workers --------------------------------------------
8 forthbrain-parallel-r002-strict

\ Pooled op-level tokens are the pool wrappers (record gemv-xt / op-mm-xt).
action-of op-matvec-bf16 ' pool-gemv-bf16 = s" pooled op-matvec-bf16 -> pool wrapper" check
action-of op-matvec-f16  ' pool-gemv-f16  = s" pooled op-matvec-f16 -> pool wrapper" check
action-of op-matmul-bf16 ' pool-gemm-bf16 = s" pooled op-matmul-bf16 -> pool wrapper" check
action-of op-matmul-f16  ' pool-gemm-f16  = s" pooled op-matmul-f16 -> pool wrapper" check

\ The concrete GEMV tokens resolved by the pool slots are the candidates.
pool-bf16-kernel @ ' r002-bf16-f2-pw-ldnp = s" pool-bf16-kernel -> candidate" check
pool-f16-kernel @ ' r002-f16-f2-pw-ldnp  = s" pool-f16-kernel -> candidate" check

kernel-contract-bf16 contract-conc-gemv-xt @ ' r002-bf16-f2-pw-ldnp = s" bf16 record concrete GEMV -> candidate" check
kernel-contract-f16  contract-conc-gemv-xt @ ' r002-f16-f2-pw-ldnp  = s" f16 record concrete GEMV -> candidate" check

kernel-contract-bf16 contract-tier-field @ TIER-FUSED2 = s" bf16 record tier FUSED2" check
kernel-contract-f16  contract-tier-field @ TIER-FUSED2 = s" f16 record tier FUSED2" check

\ GEMM tokens of both records must remain the incumbent fused2 pair.
kernel-contract-bf16 contract-gemm-raw-xt @ ' gemm-bf16-f32-raw = s" bf16 raw GEMM unchanged" check
kernel-contract-bf16 contract-gemm-single-xt @ ' gemm-bf16-f32-forth-neon = s" bf16 single GEMM unchanged" check
kernel-contract-f16  contract-gemm-raw-xt @ ' gemm-f16-f32-raw = s" f16 raw GEMM unchanged" check
kernel-contract-f16  contract-gemm-single-xt @ ' gemm-f16-f32-forth-neon = s" f16 single GEMM unchanged" check

\ Batch gate must pass with the candidates selected (R002.C E2); exercised
\ model-free at the family level (the q35m gate is model-loaded).
kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16
contract-pair-eligible? s" bf16 pair eligible with candidate" check
kernel-contract-f16 action-of op-matvec-f16 action-of op-matmul-f16
contract-pair-eligible? s" f16 pair eligible with candidate" check
kernel-contract-q8 action-of op-matvec-q8_0 action-of op-matmul-q8_0
contract-pair-eligible? s" q8 pair eligible unchanged" check

\ Real dispatch through the production pool wrapper (pool-gemv-bf16).
Variable w-buf  Variable x-buf  Variable y-buf
Variable bad 0 bad !
: disp-check ( -- )
  w-buf @ x-buf @ y-buf @ 4096 512 pool-gemv-bf16
  \ verify dispatch produced finite output (NaN check via the archived cell
  \ round-trip: sf! stores the fp32, sf@ re-reads it)
  0 bad !
  4096 0 ?do
    y-buf @ i 4 * + sf@ r002p-f1 sf!
    r002p-f1 sf@ r002p-f1 sf@ f<> if 1 bad +! then
  loop
  bad @ 0<> if s" pooled dispatch produced non-finite output" type cr abort" 009I5B CHECK FAILED" then ;
4096 512 2 * * allocate throw w-buf !
512 4 * allocate throw x-buf !
4096 4 * allocate throw y-buf !
$12345678 r002p-seed
w-buf @ 4096 512 r002e-fill-w-u16-finite
x-buf @ 512 fill-x-f32
y-buf @ 4096 4 * 0 fill
disp-check
w-buf @ free throw  x-buf @ free throw  y-buf @ free throw

\ --- single-worker selection -------------------------------------------------
forthbrain-use-r002-strict

\ Single mode binds the candidate directly into the op defer.
action-of op-matvec-bf16 ' r002-bf16-f2-pw-ldnp = s" single op-matvec-bf16 -> candidate" check
action-of op-matvec-f16  ' r002-f16-f2-pw-ldnp  = s" single op-matvec-f16 -> candidate" check
kernel-contract-bf16 contract-conc-gemv-xt @ ' r002-bf16-f2-pw-ldnp = s" single bf16 concrete GEMV -> candidate" check
kernel-contract-f16  contract-conc-gemv-xt @ ' r002-f16-f2-pw-ldnp  = s" single f16 concrete GEMV -> candidate" check
kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16
contract-pair-eligible? s" single bf16 pair eligible" check
kernel-contract-f16 action-of op-matvec-f16 action-of op-matmul-f16
contract-pair-eligible? s" single f16 pair eligible" check

\ --- incumbent restoration: selection is reversible ---------------------------
forthbrain-use-native
action-of op-matvec-bf16 ' gemv-bf16-f32-forth-fused2 = s" restored bf16 op binding" check
action-of op-matvec-f16  ' gemv-f16-f32-forth-fused2  = s" restored f16 op binding" check
kernel-contract-bf16 contract-conc-gemv-xt @ ' gemv-bf16-f32-forth-fused2 = s" restored bf16 record" check
kernel-contract-f16  contract-conc-gemv-xt @ ' gemv-f16-f32-forth-fused2  = s" restored f16 record" check
kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16
contract-pair-eligible? s" restored bf16 pair eligible" check
kernel-contract-f16 action-of op-matvec-f16 action-of op-matmul-f16
contract-pair-eligible? s" restored f16 pair eligible" check

." 009I5B_SMOKE_OK" cr bye