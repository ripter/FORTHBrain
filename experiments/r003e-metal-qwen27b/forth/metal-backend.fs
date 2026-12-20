\ R003.E experimental hybrid Qwen3.5-0.8B / Qwen3.8-27B Metal execution backend
\ with Forth-controlled command grouping, optional CPU/GPU overlap, batched
\ Q8_0 prefill projections, safe zero-copy mmap weight wrapping (default),
\ state-compatibility contract, per-request GPU counter deltas, and qualified
\ incremental conversation-state reuse.
\
\ Scheduling modes (controlled explicitly by Forth):
\   grouped (default) : independent projections in a group share one
\                       MTLCommandBuffer + MTLComputeCommandEncoder and reuse
\                       uploaded quantized activations; async groups commit
\                       before independent CPU BF16/F16 work and wait before use.
\   sync              : one-projection-per-command-buffer synchronous path
\                       (reference and diagnostics).
\
\ Weight ownership modes (FORTHBRAIN_METAL_WEIGHT_MODE):
\   nocopy (default)  : wraps the page-aligned read-only GGUF mmap once via
\                       newBufferWithBytesNoCopy: with zero additional weight
\                       copy; drained and released via brain-before-unmap
\                       strictly before munmap().
\   copy              : copies each accelerated Q8_0 tensor once into a
\                       persistent shared MTLBuffer (R003.D.3 behavior).
\
\ Kernel selection (controlled explicitly by Forth / FORTHBRAIN_METAL_KERNEL):
\   b1 (default)      : q8_0_projection_fused2 with 2D grid (M, B, 1) — faster
\                       on Apple M3 Max via GPU L2 weight sharing and higher
\                       thread occupancy.
\   b4 (diagnostic)   : q8_0_projection_fused2_b4 for B >= 2 (weight-reusing
\                       4-token register tile; bit-identical but slower on
\                       M3 Max). Not qualified for incremental reuse.
\
\ State-reuse qualification contract (R003.D.3 / R003.E):
\   Reusing Metal-generated KV/recurrent/conv state requires ALL of:
\     1. mt-state-quiescent? (initialized, active, no open/committed group,
\        zero live group handles, matching brain-gen-id).
\     2. arch-config-id is "qwen35-0.8b" or "qwen35-27b".
\     3. Default kernel b1 (mt-use-b4 == 0).
\     4. Active numerical profile TIER-METAL-FUSED2-EXP.
\     5. q35m-ops-batch-compatible? passes (live bindings & contract records).
\     6. Signature match across op-backend-exec-id (includes mode, weight mode,
\        kernel, device, pipelines), all op bindings, contract records, and
\        Brain gen.

s" metal-backend-active" find-name 0= [IF]
s" experiments/r003e-metal-qwen27b/forth/metal.fs" arch-source-abs included

1024    constant MT-MAX-WEIGHTS
8       constant MT-GROUP-MAX-OPS
524288  constant MT-DEFAULT-INPUT-CAP
4194304 constant MT-DEFAULT-OUTPUT-CAP
16      constant MT-MAX-QUALIFIED-BATCH

$811c9dc5 constant MT-FNV-OFFSET
$01000193 constant MT-FNV-PRIME
$ffffffff constant MT-FNV-MASK

0 Value mt-device
0 Value mt-queue
0 Value mt-library
0 Value mt-pipeline
0 Value mt-pipeline-batch
0 Value mt-source-z
0 Value mt-entry-z
0 Value mt-entry-batch-z
0 Value mt-input
0 Value mt-output
0 Value mt-input-cap
0 Value mt-output-cap
0 Value mt-input-bytes
0 Value mt-output-bytes

Variable metal-backend-active 0 metal-backend-active !
Variable mt-ready 0 mt-ready !
Variable mt-grouping-enabled 1 mt-grouping-enabled !
Variable mt-weight-mode 1 mt-weight-mode !  \ 1=nocopy mmap wrapper (default), 0=copy
Variable mt-use-b4 0 mt-use-b4 !
Variable mt-weight-gen 0 mt-weight-gen !
Variable mt-weight-count 0 mt-weight-count !
Variable mt-weight-bytes 0 mt-weight-bytes !
Variable mt-weight-upload-us 0 mt-weight-upload-us !
0 Value mt-mapped-buf
Variable mt-mapped-base 0 mt-mapped-base !
Variable mt-mapped-size 0 mt-mapped-size !
Variable mt-mapped-bytes 0 mt-mapped-bytes !
Variable mt-nocopy-hits 0 mt-nocopy-hits !
Variable mt-copy-hits 0 mt-copy-hits !

Create mt-weight-key MT-MAX-WEIGHTS cells allot
Create mt-weight-m MT-MAX-WEIGHTS cells allot
Create mt-weight-k MT-MAX-WEIGHTS cells allot
Create mt-weight-handle MT-MAX-WEIGHTS cells allot
Create mt-handles 3 cells allot
Create mt-offsets 3 cells allot
Create mt-params 16 allot

\ Group scheduling state: 0=IDLE, 1=OPEN, 2=COMMITTED
Variable mt-grp-state 0 mt-grp-state !
0 Value mt-grp-handle
Variable mt-grp-depth 0 mt-grp-depth !
Variable mt-grp-count 0 mt-grp-count !
Variable mt-grp-in-used 0 mt-grp-in-used !
Variable mt-grp-out-used 0 mt-grp-out-used !
Variable mt-grp-last-x 0 mt-grp-last-x !
Variable mt-grp-last-b 0 mt-grp-last-b !
Variable mt-grp-last-k 0 mt-grp-last-k !
Variable mt-grp-last-in-off 0 mt-grp-last-in-off !
Variable mt-grp-commit-utime 0 mt-grp-commit-utime !
Create mt-grp-dst   MT-GROUP-MAX-OPS cells allot
Create mt-grp-off   MT-GROUP-MAX-OPS cells allot
Create mt-grp-bytes MT-GROUP-MAX-OPS cells allot

\ Separate cumulative counters (do not conflate projections/dispatches with cmd buffers/syncs)
Variable mt-gpu-calls 0 mt-gpu-calls !                     \ GPU projection calls (GEMV + GEMM)
Variable mt-gemv-calls 0 mt-gemv-calls !                   \ op-matvec-q8_0 calls
Variable mt-gemm-calls 0 mt-gemm-calls !                   \ op-matmul-q8_0 calls
Variable mt-gpu-token-projections 0 mt-gpu-token-projections ! \ sum of B across projections
Variable mt-gpu-dispatches 0 mt-gpu-dispatches !           \ GPU compute dispatches encoded
Variable mt-cmd-buffers 0 mt-cmd-buffers !                 \ MTLCommandBuffers submitted
Variable mt-cmd-commits 0 mt-cmd-commits !                 \ MTLCommandBuffer commits
Variable mt-sync-waits 0 mt-sync-waits !                   \ blocking waitUntilCompleted calls
Variable mt-grouped-cmds 0 mt-grouped-cmds !               \ cmd buffers with >= 2 dispatches
Variable mt-overlapped-cmds 0 mt-overlapped-cmds !         \ async groups with CPU work before wait
Variable mt-input-uploads 0 mt-input-uploads !             \ quantized activation uploads
Variable mt-cpu-q8-calls 0 mt-cpu-q8-calls !

Variable mt-gpu-encode-us 0 mt-gpu-encode-us !
Variable mt-gpu-commit-us 0 mt-gpu-commit-us !
Variable mt-gpu-wait-us 0 mt-gpu-wait-us !
Variable mt-gpu-command-us 0 mt-gpu-command-us !
Variable mt-gpu-exec-us 0 mt-gpu-exec-us !

\ Per-request delta counters (captured via mt-req-begin / mt-req-end)
Variable mt-req-active 0 mt-req-active !
Variable mt-base-gpu-calls 0 mt-base-gpu-calls !
Variable mt-base-gemv-calls 0 mt-base-gemv-calls !
Variable mt-base-gemm-calls 0 mt-base-gemm-calls !
Variable mt-base-tok-proj 0 mt-base-tok-proj !
Variable mt-base-dispatches 0 mt-base-dispatches !
Variable mt-base-cmd-buffers 0 mt-base-cmd-buffers !
Variable mt-base-cmd-commits 0 mt-base-cmd-commits !
Variable mt-base-sync-waits 0 mt-base-sync-waits !
Variable mt-base-grouped-cmds 0 mt-base-grouped-cmds !
Variable mt-base-overlapped-cmds 0 mt-base-overlapped-cmds !
Variable mt-base-input-uploads 0 mt-base-input-uploads !
Variable mt-base-cpu-q8-calls 0 mt-base-cpu-q8-calls !
Variable mt-base-encode-us 0 mt-base-encode-us !
Variable mt-base-commit-us 0 mt-base-commit-us !
Variable mt-base-wait-us 0 mt-base-wait-us !
Variable mt-base-command-us 0 mt-base-command-us !
Variable mt-base-exec-us 0 mt-base-exec-us !

Variable mt-req-gpu-calls 0 mt-req-gpu-calls !
Variable mt-req-gemv-calls 0 mt-req-gemv-calls !
Variable mt-req-gemm-calls 0 mt-req-gemm-calls !
Variable mt-req-tok-proj 0 mt-req-tok-proj !
Variable mt-req-dispatches 0 mt-req-dispatches !
Variable mt-req-cmd-buffers 0 mt-req-cmd-buffers !
Variable mt-req-cmd-commits 0 mt-req-cmd-commits !
Variable mt-req-sync-waits 0 mt-req-sync-waits !
Variable mt-req-grouped-cmds 0 mt-req-grouped-cmds !
Variable mt-req-overlapped-cmds 0 mt-req-overlapped-cmds !
Variable mt-req-input-uploads 0 mt-req-input-uploads !
Variable mt-req-cpu-q8-calls 0 mt-req-cpu-q8-calls !
Variable mt-req-encode-us 0 mt-req-encode-us !
Variable mt-req-commit-us 0 mt-req-commit-us !
Variable mt-req-wait-us 0 mt-req-wait-us !
Variable mt-req-command-us 0 mt-req-command-us !
Variable mt-req-exec-us 0 mt-req-exec-us !

: mt-align256 ( n -- n' ) 255 + -256 and ;
: mt-free ( addr -- ) ?dup if free drop then ;
: mt-release ( handle -- ) ?dup if fbm-release then ;
: mt-release-buffer ( handle -- ) ?dup if fbm-buffer-release then ;

: mt-init-mode-env ( -- )
  s" FORTHBRAIN_METAL_MODE" getenv dup 0= if 2drop else
    2dup s" sync" str= if 2drop 0 mt-grouping-enabled ! else
      2dup s" grouped" str= if 2drop 1 mt-grouping-enabled ! else 2drop then
    then
  then
  s" FORTHBRAIN_METAL_WEIGHT_MODE" getenv dup 0= if 2drop else
    2dup s" copy" str= if 2drop 0 mt-weight-mode ! else
      2dup s" nocopy" str= if 2drop 1 mt-weight-mode ! else 2drop then
    then
  then
  s" FORTHBRAIN_METAL_KERNEL" getenv dup 0= if 2drop exit then
  2dup s" b1" str= if 2drop 0 mt-use-b4 ! exit then
  2dup s" b4" str= if 2drop 1 mt-use-b4 ! exit then
  2drop ;

: metal-mode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-grouping-enabled @ if s" grouped" else s" sync" then ;

: metal-weight-mode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-weight-mode @ if s" nocopy" else s" copy" then ;

: metal-kernel$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-use-b4 @ if s" b4" else s" b1" then ;

\ Supported model configurations for the experimental hybrid Metal backend.
\   Data stack:  ( -- flag )
\   FP stack:    ( -- )
: mt-config-supported? ( -- flag )
  arch-config-id 2dup s" qwen35-0.8b" str= if 2drop true exit then
  s" qwen35-27b" str= ;

: mt-group-reset-fields ( -- )
  0 mt-grp-state !
  0 to mt-grp-handle
  0 mt-grp-depth !
  0 mt-grp-count !
  0 mt-grp-in-used !
  0 mt-grp-out-used !
  0 mt-grp-last-x !
  0 mt-grp-last-b !
  0 mt-grp-last-k !
  0 mt-grp-last-in-off !
  0 mt-grp-commit-utime ! ;

\ Safe, idempotent abort/drain.  If a group is COMMITTED, fbm_group_release
\ calls waitUntilCompleted before releasing Metal objects so no GPU write can
\ target freed or reused buffers.  Destination Y buffers are never touched.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: mt-group-abort ( -- )
  mt-grp-handle ?dup if
    metal-group-release
  then
  mt-group-reset-fields ;

: mt-uninstall-group-hooks ( -- )
  ['] noop is op-proj-group-begin
  ['] noop is op-proj-group-commit
  ['] noop is op-proj-group-wait
  ['] noop is op-proj-group-abort ;

\ Mix one cell-sized value into a 32-bit FNV-1a style accumulator.
\   Data stack:  ( hash val -- hash' )
\   FP stack:    ( -- )
: mt-hash-step ( hash val -- hash' )
  xor MT-FNV-PRIME * MT-FNV-MASK and ;

\ Deterministic execution-identity token for Qwen3.5 state-signature checks.
\ Captures readiness, active flag, scheduling mode (grouped vs sync), kernel
\ selection (b1 vs b4), and live Metal device/pipeline handles.
\   Data stack:  ( -- u )
\   FP stack:    ( -- )
: mt-exec-id ( -- u )
  MT-FNV-OFFSET
  mt-ready @ 0<> 1 and mt-hash-step
  metal-backend-active @ 0<> 1 and mt-hash-step
  mt-grouping-enabled @ 0<> 1 and mt-hash-step
  mt-weight-mode @ 0<> 1 and mt-hash-step
  mt-use-b4 @ 0<> 1 and mt-hash-step
  mt-device mt-hash-step
  mt-pipeline mt-hash-step
  mt-pipeline-batch mt-hash-step ;

\ Verify Metal backend is initialized, active, bound to the current Brain
\ generation, and completely quiescent (no open/committed/live command groups).
\   Data stack:  ( -- flag )
\   FP stack:    ( -- )
: mt-state-quiescent? ( -- flag )
  mt-ready @ 0<>
  metal-backend-active @ 0<> and
  mt-grp-state @ 0= and
  mt-grp-handle 0= and
  mt-grp-depth @ 0= and
  metal-live-groups 0= and
  mt-weight-gen @ brain-gen-id @ = and ;

\ Verify current Metal configuration is explicitly qualified for incremental
\ neural state reuse. Preserves contract-gate-fail-code/rec only when not
\ called inside q35m-sig-matches? (it is called by cgen-check-reuse instead).
\   Data stack:  ( -- flag )
\   FP stack:    ( -- )
: mt-reuse-qualified? ( -- flag )
  mt-state-quiescent? 0= if false exit then
  mt-config-supported? 0= if false exit then
  mt-use-b4 @ 0<> if false exit then
  TIER-METAL-FUSED2-EXP contract-profile-active? 0= if false exit then
  q35m-ops-batch-compatible? ;

\ Clear per-request delta counters to zero.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: mt-req-clear ( -- )
  0 mt-req-active !
  0 mt-req-gpu-calls !      0 mt-req-gemv-calls !   0 mt-req-gemm-calls !
  0 mt-req-tok-proj !       0 mt-req-dispatches !
  0 mt-req-cmd-buffers !    0 mt-req-cmd-commits !  0 mt-req-sync-waits !
  0 mt-req-grouped-cmds !   0 mt-req-overlapped-cmds !
  0 mt-req-input-uploads !  0 mt-req-cpu-q8-calls !
  0 mt-req-encode-us !      0 mt-req-commit-us !    0 mt-req-wait-us !
  0 mt-req-command-us !     0 mt-req-exec-us ! ;

\ Snapshot cumulative GPU counters at the start of an engine request.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: mt-req-begin ( -- )
  mt-req-clear
  mt-gpu-calls @            mt-base-gpu-calls !
  mt-gemv-calls @           mt-base-gemv-calls !
  mt-gemm-calls @           mt-base-gemm-calls !
  mt-gpu-token-projections @ mt-base-tok-proj !
  mt-gpu-dispatches @       mt-base-dispatches !
  mt-cmd-buffers @          mt-base-cmd-buffers !
  mt-cmd-commits @          mt-base-cmd-commits !
  mt-sync-waits @           mt-base-sync-waits !
  mt-grouped-cmds @         mt-base-grouped-cmds !
  mt-overlapped-cmds @      mt-base-overlapped-cmds !
  mt-input-uploads @        mt-base-input-uploads !
  mt-cpu-q8-calls @         mt-base-cpu-q8-calls !
  mt-gpu-encode-us @        mt-base-encode-us !
  mt-gpu-commit-us @        mt-base-commit-us !
  mt-gpu-wait-us @          mt-base-wait-us !
  mt-gpu-command-us @       mt-base-command-us !
  mt-gpu-exec-us @          mt-base-exec-us !
  1 mt-req-active ! ;

\ Finalize per-request GPU counter deltas at normal or exception exit.
\ Idempotent when mt-req-active is already 0.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: mt-req-end ( -- )
  mt-req-active @ 0= if exit then
  0 mt-req-active !
  mt-gpu-calls @            mt-base-gpu-calls @ -            0 max mt-req-gpu-calls !
  mt-gemv-calls @           mt-base-gemv-calls @ -           0 max mt-req-gemv-calls !
  mt-gemm-calls @           mt-base-gemm-calls @ -           0 max mt-req-gemm-calls !
  mt-gpu-token-projections @ mt-base-tok-proj @ -            0 max mt-req-tok-proj !
  mt-gpu-dispatches @       mt-base-dispatches @ -           0 max mt-req-dispatches !
  mt-cmd-buffers @          mt-base-cmd-buffers @ -          0 max mt-req-cmd-buffers !
  mt-cmd-commits @          mt-base-cmd-commits @ -          0 max mt-req-cmd-commits !
  mt-sync-waits @           mt-base-sync-waits @ -           0 max mt-req-sync-waits !
  mt-grouped-cmds @         mt-base-grouped-cmds @ -         0 max mt-req-grouped-cmds !
  mt-overlapped-cmds @      mt-base-overlapped-cmds @ -      0 max mt-req-overlapped-cmds !
  mt-input-uploads @        mt-base-input-uploads @ -        0 max mt-req-input-uploads !
  mt-cpu-q8-calls @         mt-base-cpu-q8-calls @ -         0 max mt-req-cpu-q8-calls !
  mt-gpu-encode-us @        mt-base-encode-us @ -            0 max mt-req-encode-us !
  mt-gpu-commit-us @        mt-base-commit-us @ -            0 max mt-req-commit-us !
  mt-gpu-wait-us @          mt-base-wait-us @ -              0 max mt-req-wait-us !
  mt-gpu-command-us @       mt-base-command-us @ -           0 max mt-req-command-us !
  mt-gpu-exec-us @          mt-base-exec-us @ -              0 max mt-req-exec-us ! ;

\ Release the zero-copy mmap MTLBuffer wrapper if held. Idempotent.
\ Caller must ensure no GPU command buffer referencing it is in flight.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: mt-release-mapped ( -- )
  mt-mapped-buf mt-release-buffer
  0 to mt-mapped-buf
  0 mt-mapped-base !
  0 mt-mapped-size !
  0 mt-mapped-bytes ! ;

: mt-release-weights ( -- )
  mt-weight-count @ 0 ?do
    mt-weight-handle i cells + @ mt-release-buffer
    0 mt-weight-handle i cells + !
    0 mt-weight-key i cells + !
  loop
  0 mt-weight-count !  0 mt-weight-bytes !  0 mt-weight-gen ! ;

\ brain-before-unmap hook: drains any active/committed GPU group and releases
\ both the zero-copy mmap wrapper and cached copied weights strictly before
\ src/brain.fs calls munmap().
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: mt-before-brain-unmap ( -- )
  mt-group-abort
  mt-release-mapped
  mt-release-weights
  0 mt-weight-gen ! ;

: mt-release-runtime ( -- )
  mt-group-abort
  mt-uninstall-group-hooks
  op-backend-hooks-reset
  contract-clear-metal-profile
  0 mt-ready !  0 metal-backend-active !
  ['] noop is brain-before-unmap
  mt-release-mapped
  mt-release-weights
  mt-output mt-release-buffer  0 to mt-output  0 to mt-output-cap
  mt-input mt-release-buffer   0 to mt-input   0 to mt-input-cap
  mt-pipeline-batch mt-release 0 to mt-pipeline-batch
  mt-pipeline mt-release       0 to mt-pipeline
  mt-library mt-release        0 to mt-library
  mt-entry-batch-z mt-free     0 to mt-entry-batch-z
  mt-entry-z mt-free           0 to mt-entry-z
  mt-source-z mt-free          0 to mt-source-z
  mt-queue if mt-device mt-queue metal-close then
  0 to mt-queue  0 to mt-device ;

: metal-model-close ( -- )
  mt-release-runtime
  ['] fb-backend-release-none is fb-backend-release ;

: metal-stats-reset ( -- )
  0 mt-gpu-calls !      0 mt-gemv-calls !   0 mt-gemm-calls !
  0 mt-gpu-token-projections !
  0 mt-gpu-dispatches !
  0 mt-cmd-buffers !    0 mt-cmd-commits !
  0 mt-sync-waits !     0 mt-grouped-cmds !
  0 mt-overlapped-cmds ! 0 mt-input-uploads !
  0 mt-cpu-q8-calls !
  0 mt-nocopy-hits !    0 mt-copy-hits !
  0 mt-gpu-encode-us !  0 mt-gpu-commit-us !
  0 mt-gpu-wait-us !    0 mt-gpu-command-us !
  0 mt-gpu-exec-us !    0 mt-weight-upload-us !
  mt-req-clear ;

: mt-time-us ( index -- us ) metal-timing 1000e f* fround f>s ;

: mt-record-success ( -- )
  0 mt-time-us mt-gpu-encode-us +!
  1 mt-time-us mt-gpu-commit-us +!
  2 mt-time-us mt-gpu-wait-us +!
  3 mt-time-us mt-gpu-command-us +!
  4 mt-time-us mt-gpu-exec-us +! ;

: mt-ensure-input ( bytes -- )
  { bytes | fresh }
  bytes mt-input-cap <= if exit then
  mt-device bytes 4096 max metal-buffer to fresh
  mt-input mt-release-buffer
  fresh to mt-input  bytes 4096 max to mt-input-cap ;

: mt-ensure-output ( bytes -- )
  { bytes | fresh }
  bytes mt-output-cap <= if exit then
  mt-device bytes 4096 max metal-buffer to fresh
  mt-output mt-release-buffer
  fresh to mt-output  bytes 4096 max to mt-output-cap ;

: mt-open-inner ( -- )
  metal-open to mt-queue to mt-device
  s" experiments/r003e-metal-qwen27b/metal/kernels.metal"
  load-shader to mt-source-z
  s" q8_0_projection_fused2" >z to mt-entry-z
  s" q8_0_projection_fused2_b4" >z to mt-entry-batch-z
  mt-device mt-source-z 0 metal-library to mt-library
  mt-device mt-library mt-entry-z metal-pipeline to mt-pipeline
  mt-device mt-library mt-entry-batch-z metal-pipeline to mt-pipeline-batch
  MT-DEFAULT-INPUT-CAP mt-ensure-input
  MT-DEFAULT-OUTPUT-CAP mt-ensure-output
  mt-init-mode-env
  mt-group-reset-fields
  brain-gen-id @ mt-weight-gen !
  metal-stats-reset
  1 mt-ready !
  ['] mt-before-brain-unmap is brain-before-unmap
  ['] metal-model-close is fb-backend-release ;

: mt-open ( -- )
  mt-ready @ if exit then
  ['] mt-open-inner catch ?dup if
    >r mt-release-runtime r> throw
  then ;

: metal-device$ ( -- addr len )
  mt-device if mt-device metal-device-name else s" none" then ;

: mt-check-brain ( -- )
  brain-open? 0= if s" metal: no open Brain" exception throw then
  mt-weight-gen @ brain-gen-id @ = if exit then
  mt-group-abort
  mt-release-mapped
  mt-release-weights
  brain-gen-id @ mt-weight-gen ! ;

\ Lazily wrap the currently mapped read-only GGUF region in a shared zero-copy
\ MTLBuffer when nocopy mode is active. Registers mt-before-brain-unmap before
\ returning so munmap() can never outlive the wrapper.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
\   Exceptions:  throws on bridge failure or non-page-aligned mmap address.
: mt-ensure-mapped ( -- )
  mt-weight-mode @ 0= if exit then
  brain-open? 0= if exit then
  mt-check-brain
  mt-mapped-buf 0<> if
    mt-mapped-base @ brain-map-addr @ =
    mt-mapped-size @ brain-map-size @ = and if exit then
    mt-group-abort
    mt-release-mapped
  then
  mt-device brain-map-addr @ brain-map-size @ metal-buffer-wrap-nocopy
  dup to mt-mapped-buf
  fbm-buffer-allocated-size mt-mapped-bytes !
  brain-map-addr @ mt-mapped-base !
  brain-map-size @ mt-mapped-size !
  ['] mt-before-brain-unmap is brain-before-unmap ;

: mt-find-weight ( W M K -- idx )
  { W M K | found }
  -1 to found
  mt-weight-count @ 0 ?do
    mt-weight-key i cells + @ W =
    mt-weight-m i cells + @ M = and
    mt-weight-k i cells + @ K = and if i to found then
  loop
  found ;

: mt-cache-weight ( W M K -- buffer )
  { W M K | idx bytes handle started }
  W M K mt-find-weight to idx
  idx 0>= if mt-weight-handle idx cells + @ exit then
  mt-weight-count @ MT-MAX-WEIGHTS >= if
    s" metal: Q8 weight cache capacity exceeded" exception throw
  then
  K 5 rshift 34 * M * to bytes
  utime drop to started
  mt-device bytes metal-buffer to handle
  W handle fbm-buffer-contents bytes move
  utime drop started - mt-weight-upload-us +!
  mt-weight-count @ to idx
  W mt-weight-key idx cells + !
  M mt-weight-m idx cells + !
  K mt-weight-k idx cells + !
  handle mt-weight-handle idx cells + !
  idx 1+ mt-weight-count !
  bytes mt-weight-bytes +!
  handle ;

\ Resolve a Q8_0 weight tensor (W, M, K) to a (MTLBuffer, byte-offset) pair.
\ In nocopy mode, weights inside the wrapped GGUF mmap at 4-byte-aligned
\ offsets are addressed directly with zero copying; anything outside falls
\ back safely to the persistent copy cache.
\   Data stack:  ( W M K -- buf offset )
\   FP stack:    ( -- )
: mt-resolve-weight ( W M K -- buf offset )
  { W M K | bytes base off }
  mt-weight-mode @ 0<> if
    mt-ensure-mapped
    mt-mapped-buf 0<> if
      mt-mapped-base @ to base
      K 5 rshift 34 * M * to bytes
      W base >= if
        W base - to off
        off bytes + mt-mapped-size @ <=
        off 3 and 0= and if
          1 mt-nocopy-hits +!
          mt-mapped-buf off exit
        then
      then
    then
  then
  1 mt-copy-hits +!
  W M K mt-cache-weight 0 ;

\ Select pipeline and 2D grid geometry for (B, M).
: mt-select-dispatch ( B M -- pipeline gx gy )
  { B M }
  B 1 > mt-use-b4 @ and if
    mt-pipeline-batch M B 3 + 4 /
  else
    mt-pipeline M B
  then ;

\ ---------------------------------------------------------------------------
\ Grouped command buffer lifecycle words
\ ---------------------------------------------------------------------------
: mt-group-begin ( -- )
  mt-grp-state @ 2 = if
    mt-group-abort
    s" metal: group-begin called while previous group is still committed" exception throw
  then
  1 mt-grp-depth +! ;

\ Commit currently queued dispatches without blocking.  No-op if no Q8_0 op
\ was queued in this group (e.g. an all-F16 layer).
: mt-group-commit ( -- )
  mt-grp-state @ 1 <> if exit then
  mt-grp-count @ 0= if
    mt-group-abort exit
  then
  mt-grp-handle ['] metal-group-commit catch ?dup if
    >r mt-group-abort r> throw
  then
  2 mt-grp-state !
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  mt-grp-count @ 1 > if 1 mt-grouped-cmds +! then
  utime drop mt-grp-commit-utime ! ;

\ Block until committed GPU work finishes, record stats, copy each output slice
\ into its Forth destination buffer, and release the group handle.
: mt-group-wait ( -- )
  mt-grp-depth @ 0> if -1 mt-grp-depth +! then
  mt-grp-state @ 0= if exit then
  mt-grp-state @ 1 = if
    mt-group-commit
  then
  mt-grp-handle ['] metal-group-wait catch ?dup if
    >r mt-group-abort r> throw
  then
  mt-record-success
  1 mt-sync-waits +!
  mt-grp-count @ 1 = if
    mt-grp-commit-utime @ 0> if 1 mt-overlapped-cmds +! then
  then
  mt-grp-count @ 0 ?do
    mt-output fbm-buffer-contents mt-grp-off i cells + @ +
    mt-grp-dst i cells + @
    mt-grp-bytes i cells + @
    move
  loop
  mt-grp-handle metal-group-release
  mt-group-reset-fields ;

: mt-group-flush-if-open ( -- )
  mt-grp-state @ 1 = if
    mt-group-commit
    mt-group-wait
    1 mt-grp-depth +! \ preserve caller's open group depth
  then ;

: mt-group-ensure-open ( -- )
  mt-grp-handle 0<> if exit then
  mt-queue metal-group-begin to mt-grp-handle
  1 mt-grp-state !
  0 mt-grp-count !
  0 mt-grp-in-used !
  0 mt-grp-out-used !
  0 mt-grp-last-x !
  0 mt-grp-last-b !
  0 mt-grp-last-k !
  0 mt-grp-last-in-off ! ;

: mt-project-sync ( W X Y B M K -- )
  { W X Y B M K | weight woff }
  W M K mt-resolve-weight to woff to weight
  K 5 rshift 34 * B * to mt-input-bytes
  B M * 4 * to mt-output-bytes
  mt-input-bytes mt-ensure-input
  mt-output-bytes mt-ensure-output
  X mt-input fbm-buffer-contents mt-input-bytes move
  1 mt-input-uploads +!
  weight    mt-handles 0 cells + !
  mt-input  mt-handles 1 cells + !
  mt-output mt-handles 2 cells + !
  woff      mt-offsets 0 cells + !
  0         mt-offsets 1 cells + !
  0         mt-offsets 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!
  1 mt-gpu-calls +!
  B mt-gpu-token-projections +!
  1 mt-gpu-dispatches +!
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  mt-queue  B M mt-select-dispatch  { pipe gx gy }
  pipe mt-handles mt-offsets 3 mt-params 16
  gx gy 1 64 1 1 metal-dispatch-offsets
  mt-record-success
  mt-output fbm-buffer-contents Y mt-output-bytes move ;

: mt-project-grouped ( W X Y B M K -- )
  { W X Y B M K | weight woff in-bytes out-bytes in-off out-off slot }
  mt-grp-state @ 2 = if
    mt-group-abort
    s" metal: cannot enqueue projection while previous group is committed" exception throw
  then
  K 5 rshift 34 * B * to in-bytes
  B M * 4 * to out-bytes
  \ Flush safely if group is full or scratch buffers would need to grow.
  mt-grp-count @ MT-GROUP-MAX-OPS >=
  mt-grp-in-used @ in-bytes mt-align256 + mt-input-cap > or
  mt-grp-out-used @ out-bytes mt-align256 + mt-output-cap > or
  if
    mt-group-flush-if-open
  then
  \ Grow buffers only when GPU is guaranteed idle (group handle == 0).
  mt-grp-handle 0= if
    in-bytes mt-align256 mt-ensure-input
    out-bytes mt-align256 mt-ensure-output
  then
  W M K mt-resolve-weight to woff to weight
  mt-group-ensure-open
  \ Deduplicate quantized input upload when consecutive ops share (X, B, K).
  mt-grp-count @ 0>
  mt-grp-last-x @ X = and
  mt-grp-last-b @ B = and
  mt-grp-last-k @ K = and
  if
    mt-grp-last-in-off @ to in-off
  else
    mt-grp-in-used @ to in-off
    X mt-input fbm-buffer-contents in-off + in-bytes move
    1 mt-input-uploads +!
    in-off in-bytes mt-align256 + mt-grp-in-used !
    X mt-grp-last-x !  B mt-grp-last-b !  K mt-grp-last-k !
    in-off mt-grp-last-in-off !
  then
  mt-grp-out-used @ to out-off
  out-off out-bytes mt-align256 + mt-grp-out-used !

  weight    mt-handles 0 cells + !
  mt-input  mt-handles 1 cells + !
  mt-output mt-handles 2 cells + !
  woff      mt-offsets 0 cells + !
  in-off    mt-offsets 1 cells + !
  out-off   mt-offsets 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!

  mt-grp-count @ to slot
  Y         mt-grp-dst slot cells + !
  out-off   mt-grp-off slot cells + !
  out-bytes mt-grp-bytes slot cells + !

  mt-grp-handle  B M mt-select-dispatch { pipe gx gy }
  pipe mt-handles mt-offsets 3 mt-params 16
  gx gy 1 64 1 1 ['] metal-group-encode catch ?dup if
    >r mt-group-abort r> throw
  then
  slot 1+ mt-grp-count !
  1 mt-gpu-calls +!
  B mt-gpu-token-projections +!
  1 mt-gpu-dispatches +! ;

: mt-project ( W X Y B M K -- )
  { W X Y B M K }
  B 0= M 0= or if exit then
  K 0> K 31 and 0= and 0= if
    s" metal: Q8_0 K must be a positive multiple of 32" exception throw
  then
  mt-ready @ 0= if s" metal: backend is not initialized" exception throw then
  mt-check-brain
  mt-grouping-enabled @ mt-grp-depth @ 0> and if
    W X Y B M K mt-project-grouped
  else
    mt-grp-state @ 2 = if
      mt-group-abort
      s" metal: sync projection attempted while async group is committed" exception throw
    then
    W X Y B M K mt-project-sync
  then ;

: (metal-gemv) ( W X Y M K -- )
  { W X Y M K }
  M 0< K 0< or if s" metal: negative dimension" exception throw then
  M 0= if exit then
  kernel-contract-q8 1 M K W contract-check-dispatch
  1 mt-gemv-calls +!
  W X Y 1 M K mt-project ;

: (metal-gemm) ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  B 0= M 0= or if exit then
  kernel-contract-q8 B M K W contract-check-dispatch
  1 mt-gemm-calls +!
  W X Y B M K mt-project ;

: mt-install-group-hooks ( -- )
  mt-grouping-enabled @ if
    ['] mt-group-begin is op-proj-group-begin
    ['] mt-group-commit is op-proj-group-commit
    ['] mt-group-wait is op-proj-group-wait
    ['] mt-group-abort is op-proj-group-abort
  else
    mt-uninstall-group-hooks
  then ;

: metal-use-grouped ( -- )
  mt-group-abort
  1 mt-grouping-enabled !
  mt-ready @ if mt-install-group-hooks then ;

: metal-use-sync ( -- )
  mt-group-abort
  0 mt-grouping-enabled !
  mt-uninstall-group-hooks ;

: metal-use-b4 ( -- ) 1 mt-use-b4 ! ;
: metal-use-b1 ( -- ) 0 mt-use-b4 ! ;

: metal-use-nocopy ( -- )
  mt-group-abort
  1 mt-weight-mode ! ;

: metal-use-copy ( -- )
  mt-group-abort
  mt-release-mapped
  0 mt-weight-mode ! ;

: mt-publish-metal-batch-contract ( -- )
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) ['] (metal-gemm)
  TIER-METAL-FUSED2-EXP contract-qualify-pair
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) ['] (metal-gemm)
  ['] (metal-gemm) 0 TIER-METAL-FUSED2-EXP contract-publish-tokens
  kernel-contract-q8 0 1 1 1 32 MT-MAX-QUALIFIED-BATCH 1 contract-publish-props
  kernel-contract-q8 s" metal-gemv-q8_0-f32-fused2-exp"
  s" metal-gemm-q8_0-f32-fused2-exp" contract-publish-names
  kernel-contract-q8 ['] (metal-gemv) 0 1 contract-publish-actual
  TIER-METAL-FUSED2-EXP contract-profile! ;

: mt-install-backend-hooks ( -- )
  ['] mt-state-quiescent? is op-backend-state-ok?
  ['] mt-exec-id          is op-backend-exec-id
  ['] mt-reuse-qualified? is op-backend-reuse-ok?
  ['] mt-req-begin        is op-backend-req-begin
  ['] mt-req-end          is op-backend-req-end ;

\ Overlay Metal Q8_0 ops, grouping hooks, backend hooks, and batch contract
\ on top of an already-bound native CPU base (preserving BF16/F16/elementwise
\ selections such as R002 GEMM and native NEON elementwise).
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: mt-overlay-q8 ( -- )
  ?matvec-quiescent
  mt-config-supported? 0= if
    s" metal: experimental backend supports qwen35-0.8b and qwen35-27b only" exception throw
  then
  mt-open
  mt-ensure-mapped
  ['] (metal-gemv) is op-matvec-q8_0
  ['] (metal-gemm) is op-matmul-q8_0
  mt-install-group-hooks
  mt-install-backend-hooks
  mt-publish-metal-batch-contract
  1 metal-backend-active ! ;

: forthbrain-use-metal ( -- )
  ?matvec-quiescent
  mt-config-supported? 0= if
    s" metal: experimental backend supports qwen35-0.8b and qwen35-27b only" exception throw
  then
  (fb-apply-native-workers) 0= if
    s" metal: native CPU backend required for unsupported operations" exception throw
  then
  mt-overlay-q8 ;

: metal-stats ( -- )
  ." Metal (experimental hybrid, model=" arch-config-id type
  ." , mode=" metal-mode$ type
  ." , weights=" metal-weight-mode$ type
  ." , kernel=" metal-kernel$ type
  ." , reuse_qualified=" mt-reuse-qualified? if ." yes" else ." no" then ." )" cr
  ."   GPU device: " metal-device$ type cr
  ."   Q8 projections (cum): " mt-gpu-calls @ .
  ."  (gemv=" mt-gemv-calls @ . ."  gemm=" mt-gemm-calls @ .
  ."  tok_proj=" mt-gpu-token-projections @ . ." )"
  ."  dispatches: " mt-gpu-dispatches @ . cr
  ."   cmd buffers: " mt-cmd-buffers @ .
  ."  commits: " mt-cmd-commits @ .
  ."  sync waits: " mt-sync-waits @ . cr
  ."   grouped cmds: " mt-grouped-cmds @ .
  ."  overlapped cmds: " mt-overlapped-cmds @ .
  ."  input uploads: " mt-input-uploads @ . cr
  ."   CPU Q8 fallbacks: " mt-cpu-q8-calls @ . cr
  ."   mapped nocopy: " mt-mapped-bytes @ . ."  bytes"
  ."  (hits=" mt-nocopy-hits @ . ."  copy_hits=" mt-copy-hits @ . ." )" cr
  ."   persistent Q8 weight buffers (copy): " mt-weight-count @ .
  ."  (" mt-weight-bytes @ . ."  bytes)" cr
  ."   weight upload+copy: " mt-weight-upload-us @ . ."  us" cr
  ."   GPU execution: " mt-gpu-exec-us @ . ."  us" cr
  ."   GPU blocking overhead: " mt-gpu-command-us @ .
  ."  us (encode=" mt-gpu-encode-us @ .
  ."  commit=" mt-gpu-commit-us @ .
  ."  wait=" mt-gpu-wait-us @ . ."  us; execution overlaps wait)" cr ;

[THEN]
