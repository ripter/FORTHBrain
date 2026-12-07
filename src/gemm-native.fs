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

\ 009I.5A / R002.C Step 1 — publish the concrete GEMM dispatch tokens into the
\ kernel-contract records so pool-gemm-* dispatches the published raw/single pair
\ (architecture section 2.4). The op-level tokens (gemv-xt / op-mm-xt) are
\ completed by the binding layer (backends/apple-arm64/backend.fs).
kernel-contract-q8   ' gemm-q8_0-q8_0-raw  pool-q8-gemm-kernel @  contract-publish-gemm-tokens
kernel-contract-f16  ' gemm-f16-f32-raw   pool-f16-gemm-kernel @ contract-publish-gemm-tokens
kernel-contract-bf16 ' gemm-bf16-f32-raw  pool-bf16-gemm-kernel @ contract-publish-gemm-tokens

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
  pool-nw @ gemm-j-M @ pool-partitioner { r0 cnt }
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

\ 009I.5A.1 — validate every worker slice the selected partitioner will execute
\ against the family record's restrictions (C1 odd worker slices, C2 slice W
\ alignment). Runs on the controller before any job field is published and before
\ any worker is invoked; it uses the same partitioner the workers will use.
Variable contract-slice-tid 0 contract-slice-tid !
Variable contract-slice-r0  0 contract-slice-r0 !
Variable contract-slice-cnt 0 contract-slice-cnt !
: ?gemm-slices-ok ( rec rb M K W -- )
  { rec rb M K W }
  rec contract-m-parity @ 0= rec contract-min-align-field @ 0= and if exit then
  0 contract-slice-tid !
  begin
    contract-slice-tid @ pool-nw @ < while
      contract-slice-tid @ pool-nw @ M pool-partitioner
      contract-slice-r0 !  contract-slice-cnt !
      contract-slice-cnt @ 1 and rec contract-m-parity @ and if
        s" contract: odd worker slice violates m-parity precondition" exception throw
      then
      rec contract-min-align-field @ dup 0<> if
        W contract-slice-r0 @ rb * + dup 0= if
          s" contract: worker slice W null violates min-align" exception throw
        then
        swap mod 0<> if
          s" contract: worker slice W misaligned below min-align" exception throw
        then
      then
      contract-slice-tid @ 1+ contract-slice-tid !
  repeat ;

: pool-gemm-dispatch ( W X Y B M K row-bytes raw-xt single-xt rec -- )
  { W X Y B M K rb rxt sxt rec }
  B 0= M 0= or if exit then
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
  \ Validate every worker slice before publishing any worker-visible job field.
  \ A rejected slice must not disturb a job owned by another controller.
  rec rb M K W ?gemm-slices-ok
  \ Acquire before publishing any worker-visible job field. A rejected
  \ submission must not disturb a job owned by another controller.
  pool-acquire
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
  kernel-contract-q8 contract-gemm-raw-xt    @
  kernel-contract-q8 contract-gemm-single-xt @
  kernel-contract-q8
  pool-gemm-dispatch ;

: pool-gemm-bf16 ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-bf16 B M K W contract-check-dispatch
  B 1 = if W X Y M K pool-gemv-bf16 exit then
  W X Y B M K  K 2 *
  kernel-contract-bf16 contract-gemm-raw-xt    @
  kernel-contract-bf16 contract-gemm-single-xt @
  kernel-contract-bf16
  pool-gemm-dispatch ;

: pool-gemm-f16 ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-f16 B M K W contract-check-dispatch
  B 1 = if W X Y M K pool-gemv-f16 exit then
  W X Y B M K  K 2 *
  kernel-contract-f16 contract-gemm-raw-xt    @
  kernel-contract-f16 contract-gemm-single-xt @
  kernel-contract-f16
  pool-gemm-dispatch ;

[THEN]
