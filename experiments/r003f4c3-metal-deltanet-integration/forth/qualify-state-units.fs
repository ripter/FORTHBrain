\ R003.F.4C.3 Milestone 3 — independent contexts, two-layer offsets,
\ persistent recurrent state ownership and state allocation failure cleanup.
require ../../../forthbrain.fs
require ../../../src/ssm-native.fs
require ../../../src/kernel-contract.fs
require metal.fs
require metal-exec-graph.fs

0 Value dev  0 Value que  0 Value lib  0 Value src-z
0 Value p-delta 0 Value p-conv 0 Value p-commit
Variable pass-cnt 0 pass-cnt !
Variable fail-cnt 0 fail-cnt !
Variable rng-s $9e3779b9 rng-s !
: rng-u32 ( -- u )
  rng-s @ dup 13 lshift xor dup 17 rshift xor dup 5 lshift xor $ffffffff and
  dup rng-s ! ;
: rng-f32 ( -- ) ( F: -- r )
  rng-u32 $fffff and 524288 - s>f 524288e f/ ;
: check ( flag na nu -- )
  { fl na nu }
  fl if 1 pass-cnt +! ." PASS " na nu type cr
  else 1 fail-cnt +! ." FAIL " na nu type cr then ;
: diff32 ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing" exception throw then name>interpret ;
: try-ensure ( ctx nlin cdim nh nv nk sk -- code )
  { a b c d e f g | rc }
  a b c d e f g ['] gx-rec-ensure catch to rc
  rc 0<> if 7 0 ?do drop loop then rc ;

: run-delta-unit ( -- )
  { | c1 c2 nv nk sk B state-layer state-bytes
      sA sB sA0 sB0 stRefA stRefB refA refB qkA vA decA betA qkB vB decB betB
      outA outB gpuA gpuB key-dim qks vstr d0 f0
      live0 live1 caught own0 own1 }
  depth to d0 fdepth to f0
  2 to nv  1 to nk  128 to sk  2 to B
  nk sk * to key-dim
  key-dim 2 * to qks
  nv sk * to vstr
  nv sk * sk * 4 * to state-layer
  state-layer 2 * to state-bytes

  state-bytes allocate throw to sA
  state-bytes allocate throw to sB
  state-bytes allocate throw to sA0
  state-bytes allocate throw to sB0
  state-bytes allocate throw to stRefA
  state-bytes allocate throw to stRefB
  B nv * sk * 4 * allocate throw to refA
  B nv * sk * 4 * allocate throw to refB
  B qks * 4 * allocate throw to qkA
  B qks * 4 * allocate throw to qkB
  B vstr * 4 * allocate throw to vA
  B vstr * 4 * allocate throw to vB
  B nv * 8 * allocate throw to decA
  B nv * 8 * allocate throw to decB
  B nv * 4 * allocate throw to betA
  B nv * 4 * allocate throw to betB
  B nv * sk * 4 * allocate throw to outA
  B nv * sk * 4 * allocate throw to outB
  B nv * sk * 4 * allocate throw to gpuA
  B nv * sk * 4 * allocate throw to gpuB

  state-bytes 0 ?do
    rng-f32 0.25e f* sA i 4 * + sf!
    rng-f32 0.5e f*  sB i 4 * + sf!
  loop
  sA sA0 state-bytes move
  sB sB0 state-bytes move
  sA0 stRefA state-bytes move
  sB0 stRefB state-bytes move
  B qks * 0 ?do rng-f32 qkA i 4 * + sf! rng-f32 qkB i 4 * + sf! loop
  B vstr * 0 ?do rng-f32 vA i 4 * + sf! rng-f32 vB i 4 * + sf! loop
  B nv * 0 ?do rng-f32 fabs 3e f* fnegate fexp decA i 8 * + df!
              rng-f32 fabs 2e f* fnegate fexp decB i 8 * + df! loop
  B nv * 0 ?do rng-f32 0.4e f* betA i 4 * + sf! rng-f32 0.6e f* betB i 4 * + sf! loop

  \ CPU references: A layer 1 (offset +state-layer), B layer 0 (offset 0)
  B 0 ?do
    stRefA state-layer +
    qkA i qks * 4 * +  qkA i qks * 4 * + key-dim 4 * +
    vA i vstr * 4 * +  decA i nv * 8 * +  betA i nv * 4 * +
    refA i nv * sk * 4 * +  nv nk sk ssm-delta-f32-native
  loop
  B 0 ?do
    stRefB
    qkB i qks * 4 * +  qkB i qks * 4 * + key-dim 4 * +
    vB i vstr * 4 * +  decB i nv * 8 * +  betB i nv * 4 * +
    refB i nv * sk * 4 * +  nv nk sk ssm-delta-f32-native
  loop

  fb-gpu-live-buffers to live0
  dev s" gx-ctx-create" dyn-xt execute to c1
  dev s" gx-ctx-create" dyn-xt execute to c2
  c1 2 8 3 nv nk sk s" gx-rec-ensure" dyn-xt execute
  c2 2 8 3 nv nk sk s" gx-rec-ensure" dyn-xt execute
  c1 sA sA s" gx-rec-upload-from-cpu" dyn-xt execute
  c2 sB sB s" gx-rec-upload-from-cpu" dyn-xt execute

  c1 0 B qks * 4 * s" gx-ensure-slot" dyn-xt execute
  c1 1 B vstr * 4 * s" gx-ensure-slot" dyn-xt execute
  c1 2 B nv * 8 * s" gx-ensure-slot" dyn-xt execute
  c1 3 B nv * 4 * s" gx-ensure-slot" dyn-xt execute
  c1 4 B nv * sk * 4 * s" gx-ensure-slot" dyn-xt execute
  c2 0 B qks * 4 * s" gx-ensure-slot" dyn-xt execute
  c2 1 B vstr * 4 * s" gx-ensure-slot" dyn-xt execute
  c2 2 B nv * 8 * s" gx-ensure-slot" dyn-xt execute
  c2 3 B nv * 4 * s" gx-ensure-slot" dyn-xt execute
  c2 4 B nv * sk * 4 * s" gx-ensure-slot" dyn-xt execute

  c1 0 qkA B qks * 4 * s" gx-upload-slot" dyn-xt execute
  c1 1 vA B vstr * 4 * s" gx-upload-slot" dyn-xt execute
  c1 2 decA B nv * 8 * s" gx-upload-slot" dyn-xt execute
  c1 3 betA B nv * 4 * s" gx-upload-slot" dyn-xt execute
  c2 0 qkB B qks * 4 * s" gx-upload-slot" dyn-xt execute
  c2 1 vB B vstr * 4 * s" gx-upload-slot" dyn-xt execute
  c2 2 decB B nv * 8 * s" gx-upload-slot" dyn-xt execute
  c2 3 betB B nv * 4 * s" gx-upload-slot" dyn-xt execute

  c1 1 s" gx-begin" dyn-xt execute
  c2 2 s" gx-begin" dyn-xt execute
  c1 p-delta state-layer 0 1 2 3 4 B nv nk sk vstr 0 s" gx-rec-ssm-delta" dyn-xt execute
  c2 p-delta 0 0 1 2 3 4 B nv nk sk vstr 0 s" gx-rec-ssm-delta" dyn-xt execute
  c1 s" gx-sync" dyn-xt execute
  c2 s" gx-sync" dyn-xt execute
  c1 s" gx-rec-owner" dyn-xt execute to own0
  c2 s" gx-rec-owner" dyn-xt execute to own1

  c1 4 gpuA B nv * sk * 4 * s" gx-download-slot" dyn-xt execute
  c2 4 gpuB B nv * sk * 4 * s" gx-download-slot" dyn-xt execute
  refA gpuA B nv * sk * diff32 0= s" ctxA_layer1_outputs" check
  refB gpuB B nv * sk * diff32 0= s" ctxB_layer0_outputs" check
  own0 2 = s" ctxA_owner_gpu_after_encode" check
  own1 2 = s" ctxB_owner_gpu_after_encode" check

  c1 sA sA s" gx-rec-download-to-cpu" dyn-xt execute
  c2 sB sB s" gx-rec-download-to-cpu" dyn-xt execute
  stRefA state-layer +  sA state-layer +  state-layer 4 / diff32 0= s" ctxA_layer1_state" check
  stRefB sB state-layer 4 / diff32 0= s" ctxB_layer0_state" check
  sA0 sA state-layer 4 / diff32 0= s" ctxA_layer0_state_untouched" check
  sB0 state-layer + sB state-layer + state-layer 4 / diff32 0= s" ctxB_layer1_state_untouched" check
  c1 s" gx-rec-owner" dyn-xt execute 3 = s" owner_both_clean_after_download" check

  \ Independent reset: zero context A (read back through GPU owner path),
  \ verify context B still holds its updated state.
  c1 s" gx-rec-zero" dyn-xt execute
  c1 GX-OFF-REC-OWNER + GX-REC-GPU swap !
  c1 sA sA s" gx-rec-download-to-cpu" dyn-xt execute
  0 to caught
  state-bytes 4 / 0 ?do sA i 4 * + l@ 0<> if 1 to caught leave then loop
  caught 0= s" ctxA_zero_after_independent_reset" check
  c2 GX-OFF-REC-OWNER + GX-REC-GPU swap !
  c2 sB sB s" gx-rec-download-to-cpu" dyn-xt execute
  stRefB sB state-bytes 4 / diff32 0= s" ctxB_state_survives_A_reset" check

  c1 0 8 3 nv nk sk try-ensure 0<> s" zero_nlin_rejected" check
  c1 s" gx-ctx-destroy" dyn-xt execute
  c2 s" gx-ctx-destroy" dyn-xt execute
  fb-gpu-live-buffers to live1
  live0 live1 = s" live_buffers_return_to_baseline" check
  fb-gpu-live-groups 0= s" live_groups_zero_after_destroy" check
  depth d0 = fdepth f0 = and s" delta_unit_stack_balanced" check

  \ Fault injection: allocation failure after conv buffer allocation releases it.
  dev s" gx-ctx-create" dyn-xt execute to c1
  dev s" gx-ctx-create" dyn-xt execute to c2
  fb-gpu-live-buffers to live0
  s" gx-fault-rec-alloc" dyn-xt execute 1 swap !
  c1 2 8 3 nv nk sk try-ensure 0<> to caught
  s" gx-fault-rec-alloc" dyn-xt execute 0 swap !
  caught s" injected_state_alloc_failure_caught" check
  live0 fb-gpu-live-buffers = s" state_alloc_failure_no_buffer_leak" check
  c1 2 8 3 nv nk sk try-ensure 0= s" retry_alloc_after_fault_ok" check
  c1 s" gx-ctx-destroy" dyn-xt execute
  c2 s" gx-ctx-destroy" dyn-xt execute
  fb-gpu-live-buffers live0 = s" fault_cleanup_live_buffers" check
  fb-gpu-live-groups 0= s" fault_cleanup_no_live_groups" check

  sA free throw sB free throw sA0 free throw sB0 free throw
  stRefA free throw stRefB free throw refA free throw refB free throw
  qkA free throw qkB free throw vA free throw vB free throw
  decA free throw decB free throw betA free throw betB free throw
  outA free throw outB free throw gpuA free throw gpuB free throw ;

: main ( -- )
  { | d0 f0 }
  depth to d0 fdepth to f0
  metal-open to que to dev
  s" experiments/r003f4c3-metal-deltanet-integration/metal/kernels.metal" load-shader to src-z
  dev src-z 0 metal-library to lib
  src-z free throw
  dev lib s" ssm_delta_f32_exact" >z metal-pipeline to p-delta
  run-delta-unit
  p-delta fbm-release lib fbm-release dev que metal-close
  ." SUMMARY passed=" pass-cnt @ . ." failed=" fail-cnt @ .
  ." live_bufs=" fbm-live-buffer-count . ." live_grps=" fbm-live-group-count .
  ." depth=" depth d0 - . ." fdepth=" fdepth f0 - . cr
  fail-cnt @ 0<> if 1 (bye) then ;
main bye
