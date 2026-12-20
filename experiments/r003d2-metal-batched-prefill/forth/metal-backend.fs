\ R003.D.2 experimental hybrid Qwen3.5-0.8B Metal execution backend with
\ Forth-controlled command grouping, optional CPU/GPU overlap, and batched
\ Q8_0 prefill projections.
\
\ Scheduling modes (controlled explicitly by Forth):
\   grouped (default) : independent projections in a group share one
\                       MTLCommandBuffer + MTLComputeCommandEncoder and reuse
\                       uploaded quantized activations; async groups commit
\                       before independent CPU F16 work and wait before use.
\   sync              : one-projection-per-command-buffer synchronous path
\                       (reference and diagnostics).
\
\ Kernel selection (controlled explicitly by Forth / FORTHBRAIN_METAL_KERNEL):
\   b1 (default)      : q8_0_projection_fused2 with 2D grid (M, B, 1) — faster
\                       on Apple M3 Max via GPU L2 weight sharing and higher
\                       thread occupancy.
\   b4 (diagnostic)   : q8_0_projection_fused2_b4 for B >= 2 (weight-reusing
\                       4-token register tile; bit-identical but slower on
\                       M3 Max due to register pressure / lower occupancy).
\
\ Contract:
\   Registers under TIER-METAL-FUSED2-EXP (narrowly scoped opt-in experimental
\   binary32 Metal Q8_0 fused2-order tier; NOT strict-parity or binary64).
\   Requires explicit TIER-METAL-FUSED2-EXP profile, even M (m-parity=1),
\   K >= 32 and multiple of 32 (min-k=32, k-blk=1), and B <= 16 (max-b=16).
\   Requests with batch size > max-b fall back cleanly to sequential prefill
\   at the model batch gate (ARCH-BATCH-FB-OVER-MAX-B).

s" metal-backend-active" find-name 0= [IF]
s" experiments/r003d2-metal-batched-prefill/forth/metal.fs" arch-source-abs included

512     constant MT-MAX-WEIGHTS
8       constant MT-GROUP-MAX-OPS
262144  constant MT-DEFAULT-INPUT-CAP
2097152 constant MT-DEFAULT-OUTPUT-CAP
16      constant MT-MAX-QUALIFIED-BATCH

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
Variable mt-use-b4 0 mt-use-b4 !
Variable mt-weight-gen 0 mt-weight-gen !
Variable mt-weight-count 0 mt-weight-count !
Variable mt-weight-bytes 0 mt-weight-bytes !
Variable mt-weight-upload-us 0 mt-weight-upload-us !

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

\ Separate counters (do not conflate projections/dispatches with cmd buffers/syncs)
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
  s" FORTHBRAIN_METAL_KERNEL" getenv dup 0= if 2drop exit then
  2dup s" b1" str= if 2drop 0 mt-use-b4 ! exit then
  2dup s" b4" str= if 2drop 1 mt-use-b4 ! exit then
  2drop ;

: metal-mode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-grouping-enabled @ if s" grouped" else s" sync" then ;

: metal-kernel$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-use-b4 @ if s" b4" else s" b1" then ;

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

: mt-release-weights ( -- )
  mt-weight-count @ 0 ?do
    mt-weight-handle i cells + @ mt-release-buffer
    0 mt-weight-handle i cells + !
    0 mt-weight-key i cells + !
  loop
  0 mt-weight-count !  0 mt-weight-bytes !  0 mt-weight-gen ! ;

: mt-release-runtime ( -- )
  mt-group-abort
  mt-uninstall-group-hooks
  contract-clear-metal-profile
  0 mt-ready !  0 metal-backend-active !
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
  0 mt-gpu-encode-us !  0 mt-gpu-commit-us !
  0 mt-gpu-wait-us !    0 mt-gpu-command-us !
  0 mt-gpu-exec-us !    0 mt-weight-upload-us ! ;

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
  s" experiments/r003d2-metal-batched-prefill/metal/kernels.metal"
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
  mt-release-weights
  brain-gen-id @ mt-weight-gen ! ;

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
  { W X Y B M K | weight }
  W M K mt-cache-weight to weight
  K 5 rshift 34 * B * to mt-input-bytes
  B M * 4 * to mt-output-bytes
  mt-input-bytes mt-ensure-input
  mt-output-bytes mt-ensure-output
  X mt-input fbm-buffer-contents mt-input-bytes move
  1 mt-input-uploads +!
  weight mt-handles 0 cells + !
  mt-input mt-handles 1 cells + !
  mt-output mt-handles 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!
  1 mt-gpu-calls +!
  B mt-gpu-token-projections +!
  1 mt-gpu-dispatches +!
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  mt-queue  B M mt-select-dispatch  { pipe gx gy }
  pipe mt-handles 3 mt-params 16
  gx gy 1 64 1 1 metal-dispatch
  mt-record-success
  mt-output fbm-buffer-contents Y mt-output-bytes move ;

: mt-project-grouped ( W X Y B M K -- )
  { W X Y B M K | weight in-bytes out-bytes in-off out-off slot }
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
  W M K mt-cache-weight to weight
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
  0         mt-offsets 0 cells + !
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

: forthbrain-use-metal ( -- )
  ?matvec-quiescent
  arch-config-id s" qwen35-0.8b" str= 0= if
    s" metal: experimental backend supports qwen35-0.8b only" exception throw
  then
  (fb-apply-native-workers) 0= if
    s" metal: native CPU backend required for unsupported operations" exception throw
  then
  mt-open
  ['] (metal-gemv) is op-matvec-q8_0
  ['] (metal-gemm) is op-matmul-q8_0
  mt-install-group-hooks
  mt-publish-metal-batch-contract
  1 metal-backend-active ! ;

: metal-stats ( -- )
  ." Metal (experimental hybrid, mode=" metal-mode$ type
  ." , kernel=" metal-kernel$ type ." )" cr
  ."   GPU device: " metal-device$ type cr
  ."   Q8 projections: " mt-gpu-calls @ .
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
  ."   persistent Q8 weight buffers: " mt-weight-count @ .
  ."  (" mt-weight-bytes @ . ."  bytes)" cr
  ."   weight upload+copy: " mt-weight-upload-us @ . ."  us" cr
  ."   GPU execution: " mt-gpu-exec-us @ . ."  us" cr
  ."   GPU blocking overhead: " mt-gpu-command-us @ .
  ."  us (encode=" mt-gpu-encode-us @ .
  ."  commit=" mt-gpu-commit-us @ .
  ."  wait=" mt-gpu-wait-us @ . ."  us; execution overlaps wait)" cr ;

[THEN]