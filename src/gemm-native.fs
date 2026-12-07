s" gemm-q8_0-q8_0-forth-neon" find-name 0= [IF]
\ FORTHBrain Experiment 009I.4D — Independently Loadable Native ARM64 Batched GEMM Module.
\
\ Loads and prewarms the Forth-authored ARM64 NEON+SDOT batched GEMM kernels
\ (Q8_0 x Q8_0, BF16 x F32, FP16 x F32) and provides row-partitioned worker-pool
\ dispatchers that reuse the existing Experiment 003A persistent worker pool.

require batch-ops.fs
require interactive-parallel.fs
require arm64/bind-gemm.fs
require pool-state.fs

\ Prewarm all libcc bindings on the main thread (B=0 safe no-op)
0 0 0 0 0 32 0 gemm-q8_0-q8_0-raw
0 0 0 0 0 32 0 gemm-bf16-f32-raw
0 0 0 0 0 32 0 gemm-f16-f32-raw

\ Bounds-checked single-worker native wrappers matching op-matmul-* stack effect:
\ ( W X Y B M K -- )
\ 009I.5A.1 — these are "direct supported operation invocation" entries that can
\ execute a batched GEMM above a published cap, so they enforce the record's
\ dispatch preconditions (C4) before invoking the kernel. Incumbent records are
\ permissive; a restrictive record refuses rather than silently switching path.
: gemm-q8_0-q8_0-forth-neon ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-q8 B M K W contract-check-dispatch
  K ?batch-q8-k
  B 1 = if W X Y M K gemv-q8_0-q8_0-forth-fused2 exit then
  W X Y B M K M gemm-q8_0-q8_0-raw ;

: gemm-bf16-f32-forth-neon ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-bf16 B M K W contract-check-dispatch
  B 1 = if W X Y M K gemv-bf16-f32-forth-fused2 exit then
  W X Y B M K M gemm-bf16-f32-raw ;

: gemm-f16-f32-forth-neon ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-f16 B M K W contract-check-dispatch
  B 1 = if W X Y M K gemv-f16-f32-forth-fused2 exit then
  W X Y B M K M gemm-f16-f32-raw ;

' gemm-q8_0-q8_0-forth-neon pool-q8-gemm-kernel !
' gemm-f16-f32-forth-neon   pool-f16-gemm-kernel !
' gemm-bf16-f32-forth-neon  pool-bf16-gemm-kernel !

\ Qualify the known numerical implementations without changing the active
\ portable or native bindings while this module is being loaded.
kernel-contract-q8 ' gemv-q8_0-q8_0-forth-fused2 ' gemm-q8_0-q8_0-raw ' gemm-q8_0-q8_0-forth-neon
TIER-FUSED2 contract-qualify-pair
kernel-contract-f16 ' gemv-f16-f32-forth-fused2 ' gemm-f16-f32-raw ' gemm-f16-f32-forth-neon
TIER-FUSED2 contract-qualify-pair
kernel-contract-bf16 ' gemv-bf16-f32-forth-fused2 ' gemm-bf16-f32-raw ' gemm-bf16-f32-forth-neon
TIER-FUSED2 contract-qualify-pair
kernel-contract-q8 CONTRACT-GEMV ' gemv-q8_0-q8_0-forth-rowloop TIER-ALT-ROWLOOP contract-qualify-kernel
kernel-contract-f16 CONTRACT-GEMV ' gemv-f16-f32-forth-rowloop TIER-ALT-ROWLOOP contract-qualify-kernel
kernel-contract-bf16 CONTRACT-GEMV ' gemv-bf16-f32-forth-rowloop TIER-ALT-ROWLOOP contract-qualify-kernel

: pool-gemm-tokens ( rec default-raw default-inline -- raw inline )
  { rec default-raw default-inline }
  rec contract-gemm-raw-xt @ { raw }
  rec contract-gemm-single-xt @ { inline }
  \ Standalone native dispatch is available before selecting a native
  \ backend. Portable records carry one direct token for both fields.
  raw inline = rec contract-pool-gemv-slot @ 0= and if
    default-raw default-inline exit
  then
  raw inline ;

\ Persistent worker-pool slice state for batched GEMM
Variable gemm-j-W
Variable gemm-j-X
Variable gemm-j-Y
Variable gemm-j-B
Variable gemm-j-M
Variable gemm-j-K
Variable gemm-j-rb
Variable gemm-j-raw-xt

: gemm-run-slice ( tid -- )
  gemm-j-M @ pool-row-range { r0 cnt }
  cnt 0 <= if exit then
  gemm-j-W @ r0 gemm-j-rb @ * +
  gemm-j-X @
  gemm-j-Y @ r0 4 * +
  gemm-j-B @
  cnt
  gemm-j-K @
  gemm-j-M @
  gemm-j-raw-xt @ execute ;

: (gemm-dispatch-single) ( W X Y B M K sxt -- ) execute ;

: pool-gemm-dispatch ( W X Y B M K row-bytes raw-xt single-xt rec -- )
  { W X Y B M K rb rxt sxt rec }
  B 0= M 0= or if exit then
  rxt 0= sxt 0= or rxt sxt = or abort" contract: invalid pooled GEMM tokens"
  pool-active @ 0= if
    W X Y B M K sxt execute exit
  then
  M 64 <= if
    pool-acquire
    W X Y B M K sxt ['] (gemm-dispatch-single) catch ?dup if
      >r pool-release r> throw
    then
    pool-release
    exit
  then
  pool-acquire
  rec rb M W ['] pool-prepare-contract-slices catch ?dup if
    >r pool-release r> throw
  then
  W   gemm-j-W !
  X   gemm-j-X !
  Y   gemm-j-Y !
  B   gemm-j-B !
  M   gemm-j-M !
  K   gemm-j-K !
  rb  gemm-j-rb !
  rxt gemm-j-raw-xt !
  ['] gemm-run-slice ['] (pool-run-slices-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;

: pool-gemm-q8_0 ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  K ?batch-q8-k
  kernel-contract-q8 B M K W contract-check-dispatch
  B 1 = if W X Y M K pool-gemv-q8_0 exit then
  W X Y B M K  K 5 rshift 34 *
  kernel-contract-q8 ['] gemm-q8_0-q8_0-raw ['] gemm-q8_0-q8_0-forth-neon pool-gemm-tokens
  kernel-contract-q8
  pool-gemm-dispatch ;

: pool-gemm-bf16 ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-bf16 B M K W contract-check-dispatch
  B 1 = if W X Y M K pool-gemv-bf16 exit then
  W X Y B M K  K 2 *
  kernel-contract-bf16 ['] gemm-bf16-f32-raw ['] gemm-bf16-f32-forth-neon pool-gemm-tokens
  kernel-contract-bf16
  pool-gemm-dispatch ;

: pool-gemm-f16 ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-f16 B M K W contract-check-dispatch
  B 1 = if W X Y M K pool-gemv-f16 exit then
  W X Y B M K  K 2 *
  kernel-contract-f16 ['] gemm-f16-f32-raw ['] gemm-f16-f32-forth-neon pool-gemm-tokens
  kernel-contract-f16
  pool-gemm-dispatch ;

kernel-contract-q8 pool-q8-kernel ' pool-gemv-q8_0 ' pool-gemm-q8_0 contract-register-pool
kernel-contract-f16 pool-f16-kernel ' pool-gemv-f16 ' pool-gemm-f16 contract-register-pool
kernel-contract-bf16 pool-bf16-kernel ' pool-gemv-bf16 ' pool-gemm-bf16 contract-register-pool

[THEN]
