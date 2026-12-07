\ FORTHBrain 009I.5A.1 — Step-1 acceptance: B2 diagnostic + dispatch restrictions.
\ Runs under the full engine load. The actual-binding gate cases are asserted by
\ the model-driven probe (009i5a1-verify-after.fs) on the production path.
\ Exit criterion: every check passes; any failure -> exception -> exit status 1.

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs
require ../../../src/model-native.fs
require ../../../src/backends.fs
require ../../../src/kernel-contract.fs

Variable fails 0 fails !
: check ( flag a u -- ) rot if 2drop else
  cr ." 009I.5A.1 CHECK FAIL: " type cr
  1 fails +! then ;

\ ---------- B2 : incomplete record diagnostic (production bf16 record) --------
fb-use-native 1 fb-set-workers 1 fb-set-batch-size
kernel-contract-bf16 contract-gemm-raw-xt 0 swap !
kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible? 0=
  s" B2 zero raw token fails closed" check
." B2 diag=" q35m-gate-diagnostic$ type cr
q35m-gate-diagnostic$ s" bf16" search nip nip 0<>
  s" B2 diagnostic names the family" check
q35m-gate-diagnostic$ s" gemm-raw token unset" search nip nip 0<>
  s" B2 diagnostic names the missing field" check
' gemm-bf16-f32-raw kernel-contract-bf16 contract-gemm-raw-xt !

\ ---------- Dispatch restrictions on the ACTUAL execution path ----------------
Create w-raw 64 32 * 2 * 16 + allot
Create x-fix 2 32 * 4 * allot
Create y-slot 2 64 * 4 * 16 + allot
: wbuf ( -- addr ) w-raw 15 + -16 and ;
: ybuf ( -- addr ) y-slot 8 + ;
32 constant K-FIX
\ refused-xt: executes ( ... xt ) under catch; returns flag (refused?)
: refused? ( ... xt -- flag ) catch 0<> ;
: allowed? ( ... xt -- flag ) catch 0= ;
3 pool-init

\ C1 -- odd M refused at the pooled path; even-M with even worker slices permitted
1 kernel-contract-q8 contract-m-parity !
wbuf x-fix ybuf 2 7 32 ' pool-gemm-q8_0 refused? s" C1 odd M pooled refused" check
wbuf x-fix ybuf 2 12 32 ' pool-gemm-q8_0 allowed? s" C1 even-M even-slices pooled permitted" check
0 kernel-contract-q8 contract-m-parity !

\ C2 -- alignment precondition enforced; a 16-aligned base with mod-8 slices passes
16 kernel-contract-q8 contract-min-align-field !
wbuf 2 + x-fix ybuf 2 8 32 ' pool-gemm-q8_0 refused? s" C2 unaligned W refused" check
0 kernel-contract-q8 contract-min-align-field !
8 kernel-contract-q8 contract-min-align-field !
wbuf x-fix ybuf 2 16 32 ' pool-gemm-q8_0 allowed? s" C2 aligned W permitted" check
0 kernel-contract-q8 contract-min-align-field !

\ C3 -- Q8_0 8-block granularity on the record
8 kernel-contract-q8 contract-k-blk !
wbuf x-fix ybuf 2 12 288 ' pool-gemm-q8_0 refused? s" C3 K=9 blocks refused" check
wbuf x-fix ybuf 2 12 256 ' pool-gemm-q8_0 allowed? s" C3 K=8 blocks permitted" check
0 kernel-contract-q8 contract-k-blk !

\ C4 -- batch cap enforced on the pooled wrapper and the direct op word
1 kernel-contract-q8 contract-max-b !
wbuf x-fix ybuf 2 8 32 ' pool-gemm-q8_0 refused? s" C4 B>max-b pooled refused" check
wbuf x-fix ybuf 2 8 32 ' gemm-q8_0-q8_0-forth-neon refused? s" C4 B>max-b direct op refused" check
wbuf x-fix ybuf 1 8 32 ' gemm-q8_0-q8_0-forth-neon allowed? s" C4 B=max-b direct op permitted" check
0 kernel-contract-q8 contract-max-b !

\ D3/D4 -- unsafe / worker-dependent records refuse pooled dispatch
0 kernel-contract-q8 contract-pool-safe !
wbuf x-fix ybuf 2 8 32 ' pool-gemm-q8_0 refused? s" D3 pool-unsafe pooled dispatch refused" check
1 kernel-contract-q8 contract-pool-safe !
0 kernel-contract-q8 contract-worker-invariant !
wbuf x-fix ybuf 2 8 32 ' pool-gemm-q8_0 refused? s" D4 worker-variant pooled dispatch refused" check
1 kernel-contract-q8 contract-worker-invariant !

pool-destroy

fails @ 0= s" 009I.5A.1 acceptance: zero failures" check
: finish ( -- ) fails @ 0<> if 1 (bye) then
  ." 009I5A1_ACCEPTANCE_OK" cr bye ;
finish