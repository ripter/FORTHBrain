\ R003.B/C experimental hybrid Qwen3.5-0.8B Metal execution backend.
\
\ Forth retains model execution, operation selection and all scheduling. The
\ Objective-C bridge only owns MTL objects and dispatches the grid selected
\ here. Immutable GGUF weights are copied once into shared MTLBuffers and are
\ independent of conversation/KV state. Unsupported shapes use the saved CPU
\ operation; GPU errors throw before any output is copied into neural state.
\
\ Public selection: fb-use-metal ( -- ), normally via --backend metal.
\ Public statistics: metal-device$, metal-stats-reset, metal-stats ( -- ).
\ All other words are internal to this experiment.

s" metal-backend-active" find-name 0= [IF]
s" experiments/r003bc-first-hybrid-inference/forth/metal.fs" arch-source-abs included

512 constant MT-MAX-WEIGHTS
0 Value mt-device
0 Value mt-queue
0 Value mt-library
0 Value mt-pipeline
0 Value mt-source-z
0 Value mt-entry-z
0 Value mt-input
0 Value mt-output
0 Value mt-input-cap
0 Value mt-output-cap
0 Value mt-input-bytes
0 Value mt-output-bytes
0 Value mt-cpu-gemv-xt
0 Value mt-cpu-gemm-xt
Variable metal-backend-active 0 metal-backend-active !
Variable mt-ready 0 mt-ready !
Variable mt-weight-gen 0 mt-weight-gen !
Variable mt-weight-count 0 mt-weight-count !
Variable mt-weight-bytes 0 mt-weight-bytes !
Variable mt-weight-upload-us 0 mt-weight-upload-us !
Create mt-weight-key MT-MAX-WEIGHTS cells allot
Create mt-weight-m MT-MAX-WEIGHTS cells allot
Create mt-weight-k MT-MAX-WEIGHTS cells allot
Create mt-weight-handle MT-MAX-WEIGHTS cells allot
Create mt-handles 3 cells allot
Create mt-params 16 allot

Variable mt-gpu-calls 0 mt-gpu-calls !
Variable mt-cpu-q8-calls 0 mt-cpu-q8-calls !
Variable mt-gpu-encode-us 0 mt-gpu-encode-us !
Variable mt-gpu-commit-us 0 mt-gpu-commit-us !
Variable mt-gpu-wait-us 0 mt-gpu-wait-us !
Variable mt-gpu-command-us 0 mt-gpu-command-us !
Variable mt-gpu-exec-us 0 mt-gpu-exec-us !

: mt-free ( addr -- ) ?dup if free drop then ;
: mt-release ( handle -- ) ?dup if fbm-release then ;
: mt-release-buffer ( handle -- ) ?dup if fbm-buffer-release then ;

\ Release every GPU-owned model/scratch allocation. Safe and idempotent; does
\ not consult or mutate KV, recurrent, convolution, logits or sampler state.
: mt-release-weights ( -- )
  mt-weight-count @ 0 ?do
    mt-weight-handle i cells + @ mt-release-buffer
    0 mt-weight-handle i cells + !
    0 mt-weight-key i cells + !
  loop
  0 mt-weight-count !  0 mt-weight-bytes !  0 mt-weight-gen ! ;

: mt-release-runtime ( -- )
  0 mt-ready !  0 metal-backend-active !
  mt-release-weights
  mt-output mt-release-buffer  0 to mt-output  0 to mt-output-cap
  mt-input mt-release-buffer   0 to mt-input   0 to mt-input-cap
  mt-pipeline mt-release       0 to mt-pipeline
  mt-library mt-release        0 to mt-library
  mt-entry-z mt-free           0 to mt-entry-z
  mt-source-z mt-free          0 to mt-source-z
  mt-queue if mt-device mt-queue metal-close then
  0 to mt-queue  0 to mt-device ;

: metal-model-close ( -- )
  mt-release-runtime
  ['] fb-backend-release-none is fb-backend-release ;

: metal-stats-reset ( -- )
  0 mt-gpu-calls !  0 mt-cpu-q8-calls !
  0 mt-gpu-encode-us !  0 mt-gpu-commit-us !
  0 mt-gpu-wait-us !  0 mt-gpu-command-us !  0 mt-gpu-exec-us !
  0 mt-weight-upload-us ! ;

: mt-open-inner ( -- )
  metal-open to mt-queue to mt-device
  s" experiments/r003bc-first-hybrid-inference/metal/kernels.metal"
  load-shader to mt-source-z
  s" q8_0_projection_fused2" >z to mt-entry-z
  mt-device mt-source-z 0 metal-library to mt-library
  mt-device mt-library mt-entry-z metal-pipeline to mt-pipeline
  brain-gen-id @ mt-weight-gen !
  metal-stats-reset
  1 mt-ready !
  ['] metal-model-close is fb-backend-release ;

\ Initialize once per process/model. Failure releases every partial resource
\ before rethrowing; no deferred operation is changed until this succeeds.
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
  \ A direct brain-close/open outside fb-close cannot leave stale mapped
  \ pointers or buffers associated with the new GGUF generation.
  mt-release-weights
  brain-gen-id @ mt-weight-gen ! ;

\ ( W M K -- index-or--1 ); linear immutable-weight catalog lookup.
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

\ Grow shared scratch without disturbing the old allocation on allocation
\ failure. Buffers are reused across all projections and conversations.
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

: mt-time-us ( index -- us ) metal-timing 1000e f* fround f>s ;

: mt-record-success ( -- )
  0 mt-time-us mt-gpu-encode-us +!
  1 mt-time-us mt-gpu-commit-us +!
  2 mt-time-us mt-gpu-wait-us +!
  3 mt-time-us mt-gpu-command-us +!
  4 mt-time-us mt-gpu-exec-us +! ;

\ Common projection. cpu-xt is the native operation saved before Metal binding.
\ ( W X Y B M K cpu-xt -- ), F: --. GPU completion and output retrieval are
\ synchronous. Any bridge/MSL error throws before Y is modified.
: mt-project ( W X Y B M K cpu-xt -- )
  { W X Y B M K cpu-xt | weight }
  B 0= M 0= or if exit then
  K 0> K 31 and 0= and 0= if
    1 mt-cpu-q8-calls +!
    W X Y B M K cpu-xt execute exit
  then
  mt-ready @ 0= if s" metal: backend is not initialized" exception throw then
  mt-check-brain
  W M K mt-cache-weight to weight
  K 5 rshift 34 * B * to mt-input-bytes
  B M * 4 * to mt-output-bytes
  mt-input-bytes mt-ensure-input
  mt-output-bytes mt-ensure-output
  X mt-input fbm-buffer-contents mt-input-bytes move
  weight mt-handles 0 cells + !
  mt-input mt-handles 1 cells + !
  mt-output mt-handles 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!
  1 mt-gpu-calls +!
  mt-queue mt-pipeline mt-handles 3 mt-params 16
  M B 1 64 1 1 metal-dispatch
  mt-record-success
  mt-output fbm-buffer-contents Y mt-output-bytes move ;

\ Separate wrappers keep exact stack effects explicit.
: (metal-gemv) ( W X Y M K -- )
  { W X Y M K }
  W X Y 1 M K mt-cpu-gemv-xt mt-project ;

: (metal-gemm) ( W X Y B M K -- )
  { W X Y B M K }
  W X Y B M K mt-cpu-gemm-xt mt-project ;

: mt-publish-experimental-contract ( -- )
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) ['] (metal-gemm)
  ['] (metal-gemm) 0 TIER-EXPERIMENTAL contract-publish-tokens
  kernel-contract-q8 0 0 0 0 0 0 0 contract-publish-props
  kernel-contract-q8 s" metal-gemv-q8_0-f32-experimental"
  s" metal-gemm-q8_0-f32-experimental" contract-publish-names
  kernel-contract-q8 ['] (metal-gemv) 0 0 contract-publish-actual ;

\ Bind only Q8_0 projections after the selected native CPU configuration has
\ been installed. TIER-EXPERIMENTAL deliberately fails the established batch
\ gate, so model prefill uses its safe sequential path in this first prototype.
: forthbrain-use-metal ( -- )
  ?matvec-quiescent
  arch-config-id s" qwen35-0.8b" str= 0= if
    s" metal: experimental backend supports qwen35-0.8b only" exception throw
  then
  (fb-apply-native-workers) 0= if
    s" metal: native CPU backend required for unsupported operations" exception throw
  then
  mt-open
  action-of op-matvec-q8_0 to mt-cpu-gemv-xt
  action-of op-matmul-q8_0 to mt-cpu-gemm-xt
  ['] (metal-gemv) is op-matvec-q8_0
  ['] (metal-gemm) is op-matmul-q8_0
  mt-publish-experimental-contract
  1 metal-backend-active ! ;

: metal-stats ( -- )
  ." Metal (experimental hybrid)" cr
  ."   GPU device: " metal-device$ type cr
  ."   GPU Q8 projection submissions: " mt-gpu-calls @ . cr
  ."   CPU Q8 projection fallbacks: " mt-cpu-q8-calls @ . cr
  ."   persistent Q8 weight buffers: " mt-weight-count @ .
  ."  (" mt-weight-bytes @ . ."  bytes)" cr
  ."   weight upload+copy: " mt-weight-upload-us @ . ."  us" cr
  ."   GPU execution: " mt-gpu-exec-us @ . ."  us" cr
  ."   GPU command total: " mt-gpu-command-us @ .
  ."  us (encode=" mt-gpu-encode-us @ .
  ."  commit=" mt-gpu-commit-us @ .
  ."  wait=" mt-gpu-wait-us @ . ."  us; phases overlap execution)" cr ;

[THEN]
