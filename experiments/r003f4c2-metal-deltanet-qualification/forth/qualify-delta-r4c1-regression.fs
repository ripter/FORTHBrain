\ R003.F.4C.2 — re-run of the R003.F.4C.1 DeltaNet qualification suite
\ against the corrected R003.F.4C.2 shader (regression).  The body is the
\ R003.F.4C.1 harness verbatim except for the two require paths and the
\ shader path; see experiments/r003f4c-metal-deltanet-conv1d/forth/
\ qualify-delta.fs for the original.
\ GPU `ssm_delta_f32_exact` vs the NEON contract `ssm-delta-f32-native`
\ (ssm_delta_f32_forth_neon, called once per token), covering:
\   - bit-exact per-token outputs and final persistent recurrent state,
\   - multi-token sequential dependency (state persists across tokens),
\   - partial sub-batches (B = 1 + 2 + 2 over five consecutive tokens) with a
\     non-zero initial state, executed twice (repeatability + reset-by-upload),
\   - real 0.8B / 27B model shapes (n_k=16, s_k=128, n_v=16/48, conv strides)
\     and synthetic s_k != 128 tail shapes,
\   - adversarial injections: decay 1.0 / exp(-70) (below the fast-path guard),
\     beta 0.0 / subnormal / 1.0, all-zero and subnormal state rows, a
\     cancellation pair placed across the four accumulation lanes of the
\     contracted 4-lane binary64 reduction, and a large v element.
\
\ Run from the repository root (Metal validation layer on):
\   MTL_DEBUG_LAYER=1 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
\     ~/local/gforth-1.0.2/bin/gforth-fast \
\     experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-delta.fs

require ../../../src/qwen35-recurrent.fs
require ../../../src/ssm-native.fs
require ../../../src/elementwise-native.fs
require ../../../src/kernel-contract.fs
require ../../r003f4c-metal-deltanet-conv1d/forth/metal.fs
require ../../r003f4c-metal-deltanet-conv1d/forth/metal-exec-graph.fs

0 Value dev
0 Value lib
0 Value src-z
0 Value p-delta
0 Value ctx

Variable pass-cnt  0 pass-cnt !
Variable fail-cnt  0 fail-cnt !
Variable rng-s     $243f6a88 rng-s !

: rng-u32 ( -- u )
  rng-s @ dup 13 lshift xor dup 17 rshift xor dup 5 lshift xor $ffffffff and
  dup rng-s ! ;
: rng-f32 ( -- ) ( F: -- r )
  rng-u32 $fffff and 524288 - s>f 524288e f/ ;

: record-check ( diffs na nu -- )
  { d na nu }
  d 0= if
    1 pass-cnt +!
    ." PASS " na nu type ."  diffs=0" cr
  else
    1 fail-cnt +!
    ." FAIL " na nu type ."  diffs=" d . cr
  then ;

: diff-u32 ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

\ Store 32-bit `val` at F32 element `idx` of buffer `arr`.
\   Data stack:  ( arr idx val -- )
: u32-arr! ( arr idx val -- ) -rot 4 * + l! ;

: canary-fill ( buf bytes -- )
  { b n } n 4 / 0 ?do $deadbeef b i 4 * + l! loop ;

: check-canary ( buf bytes -- bad )
  { b n | bad } 0 to bad
  n 4 / 0 ?do b i 4 * + l@ $ffffffff and $deadbeef <> if bad 1+ to bad then loop bad ;

\ ---------------------------------------------------------------------------
\ One full five-token sequential pass in three GPU sub-batches (1, 2, 2)
\ against the persistent per-context recurrent state.  The GPU state is
\ initialized once from `state` and then lives only on the GPU between
\ sub-batches; `outbuf` receives B*n_v*s_k F32 outputs and `stateout` the
\ final n_v*s_k*s_k F32 persistent state.
\   Data stack:  ( ctx qk vv dec bet state outbuf stateout
\                  B nv nk sk vstr vco -- )
\   FP stack:    ( -- )
: run-delta-pass
  ( ctx qk vv dec bet state outbuf stateout B nv nk sk vstr vco -- )
  { ctx qk vv dec bet state outbuf stateout B nv nk sk vstr vco | key-dim qks }
  nk sk * to key-dim
  key-dim 2 * to qks
  ctx 1 sk 0 nv nk sk gx-rec-ensure
  ctx state state gx-rec-upload-from-cpu
  ctx 4 B nv * sk * 4 * gx-ensure-slot
  \ sub-batch 1 of 3: token 0 (B=1)
  ctx 0 qk qks 4 * gx-upload-slot
  ctx 1 vv vstr 4 * gx-upload-slot
  ctx 2 dec nv 8 * gx-upload-slot
  ctx 3 bet nv 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-delta 0 0 1 2 3 4 1 nv nk sk vstr vco gx-rec-ssm-delta
  ctx gx-sync
  ctx 4 outbuf nv sk * 4 * gx-download-slot
  \ sub-batch 2 of 3: tokens 1..2 (B=2)
  ctx 0 qk qks 4 * + 2 qks * 4 * gx-upload-slot
  ctx 1 vv vstr 4 * + 2 vstr * 4 * gx-upload-slot
  ctx 2 dec nv 8 * + 2 nv * 8 * gx-upload-slot
  ctx 3 bet nv 4 * + 2 nv * 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-delta 0 0 1 2 3 4 2 nv nk sk vstr vco gx-rec-ssm-delta
  ctx gx-sync
  ctx 4 outbuf nv sk * 4 * + 2 nv * sk * 4 * gx-download-slot
  \ sub-batch 3 of 3: tokens 3..4 (B=2)
  ctx 0 qk 3 qks * 4 * + 2 qks * 4 * gx-upload-slot
  ctx 1 vv 3 vstr * 4 * + 2 vstr * 4 * gx-upload-slot
  ctx 2 dec 3 nv * 8 * + 2 nv * 8 * gx-upload-slot
  ctx 3 bet 3 nv * 4 * + 2 nv * 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-delta 0 0 1 2 3 4 2 nv nk sk vstr vco gx-rec-ssm-delta
  ctx gx-sync
  ctx 4 outbuf 3 nv * sk * 4 * + 2 nv * sk * 4 * gx-download-slot
  \ final persistent recurrent state
  ctx stateout stateout gx-rec-download-to-cpu ;

\ ---------------------------------------------------------------------------
\ One DeltaNet case.  B must be >= 3 (injections use tokens 0..3).  The fixed
\ 1 + 2 + 2 sub-batch split requires B = 5.
\   Data stack:  ( B nv nk sk vstr vco na nu -- )
\   FP stack:    ( -- )
: run-delta-case ( B nv nk sk vstr vco na nu -- )
  { B nv nk sk vstr vco na nu | qk vv dec bet state st-ref oref ogpu sgpu key-dim d0 f0 }
  depth to d0  fdepth to f0
  nk sk * to key-dim
  B key-dim * 2 * 4 * allocate throw to qk
  B vstr * 4 * allocate throw to vv
  B nv * 8 * allocate throw to dec
  B nv * 4 * allocate throw to bet
  nv sk * sk * 4 * allocate throw to state
  nv sk * sk * 4 * allocate throw to st-ref
  B nv * sk * 4 * allocate throw to oref
  B nv * sk * 4 * 128 + allocate throw to ogpu
  nv sk * sk * 4 * 128 + allocate throw to sgpu

  B key-dim * 2 * 0 ?do rng-f32 qk i 4 * + sf! loop
  B vstr * 0 ?do rng-f32 vv i 4 * + sf! loop
  B nv * 0 ?do rng-f32 fabs fnegate 6e f* fexp dec i 8 * + df! loop
  B nv * 0 ?do rng-f32 fabs bet i 4 * + sf! loop
  nv sk * sk * 0 ?do rng-f32 0.5e f* state i 4 * + sf! loop

  \ --- adversarial injections (all case dimensions have nv >= 2, sk >= 6) ---
  \ (t0,h0): decay exactly 1.0; beta exactly 0.0
  1e dec df!
  bet 0 $00000000 u32-arr!
  \ (t0,h1): decay exp(-70) is far below the fast-path guard -> exact decay
  \ path; beta subnormal -> forces the exact delta fallback for this head
  -70e fexp dec 8 + df!
  bet 1 $00000001 u32-arr!
  \ (t1,h0): beta = 1.0
  1e bet 1 nv * 4 * + sf!
  \ state (h0,row0): all zero -> zero dot product path
  sk 0 ?do 0 state i 4 * + l! loop
  \ state (h0,row1): cancellation pair across accumulation lanes 0/1
  1e3 state 1 sk * 4 * + sf!
  -1e3 state 1 sk * 4 * + 4 + sf!
  \ k (t0,h0) lanes 0/1 = 1.0 so the pair cancels exactly in the reduction
  1e qk key-dim 4 * + sf!
  1e qk key-dim 4 * + 4 + sf!
  \ state (h0,row2) c0 normal, c1 subnormal -> forces the exact path
  1e state 3 sk * 4 * + sf!
  state 3 sk * 4 * + 4 + 1 $00000001 u32-arr!
  \ q (t0,h0) lanes 0/1 = 1.0 (output reduction also exercises both lanes)
  1e qk sf!
  1e qk 4 + sf!
  \ large v element (t0,h0,row1)
  1e4 vv vco 4 * + sk 4 * + sf!

  \ CPU contract reference: one native call per token, state updated in place.
  state st-ref nv sk * sk * 4 * move
  B 0 ?do
    st-ref
    qk i key-dim * 2 * 4 * +
    qk i key-dim * 2 * 4 * + key-dim 4 * +
    vv i vstr * 4 * + vco 4 * +
    dec i nv * 8 * +
    bet i nv * 4 * +
    oref i nv * sk * 4 * +
    nv nk sk
    ssm-delta-f32-native
  loop

  ogpu B nv * sk * 4 * 128 + canary-fill
  sgpu nv sk * sk * 4 * 128 + canary-fill

  \ pass 1
  ctx qk vv dec bet state ogpu 64 + sgpu 64 + B nv nk sk vstr vco run-delta-pass
  oref ogpu 64 + B nv * sk * diff-u32 s" delta_outputs" record-check
  st-ref sgpu 64 + nv sk * sk * diff-u32 s" delta_state" record-check

  \ pass 2 (reset by re-uploading the pristine host state; must reproduce
  \ both outputs and final state bit-identically)
  ctx qk vv dec bet state ogpu 64 + sgpu 64 + B nv nk sk vstr vco run-delta-pass
  oref ogpu 64 + B nv * sk * diff-u32 s" delta_repeat_outputs" record-check
  st-ref sgpu 64 + nv sk * sk * diff-u32 s" delta_repeat_state" record-check

  ogpu 64 check-canary  ogpu 64 + B nv * sk * 4 * + 64 check-canary +
  sgpu 64 check-canary  sgpu 64 + nv sk * sk * 4 * + 64 check-canary + +
  s" delta_canaries" record-check
  depth d0 - abs  fdepth f0 - abs + s" delta_stack_balance" record-check

  qk free throw vv free throw dec free throw bet free throw
  state free throw st-ref free throw oref free throw
  ogpu free throw sgpu free throw ;

: test-delta ( -- )
   5  48 16 128  10240  4096  s" delta_27b_t5"  run-delta-case
   5  16 16 128   6144  4096  s" delta_08b_t5"  run-delta-case
   5   3  1   6     40     8  s" delta_sk6_t5"  run-delta-case
   5   2  2   7     20     6  s" delta_sk7_t5"  run-delta-case ;

\ ---------------------------------------------------------------------------
\ Microbenchmark: 27B-shape (n_v=48, n_k=16, s_k=128) B=1 DeltaNet step.
\ Deliberately reuses a single command-buffer encode+sync per iteration.
\ ---------------------------------------------------------------------------
: bench-delta ( -- )
  { | t0 iters nv nk sk }
  48 to nv  16 to nk  128 to sk
  20 to iters
  ctx 1 sk 0 nv nk sk gx-rec-ensure
  ctx gx-rec-zero
  ctx 0 2 nk * sk * 4 * gx-ensure-slot          \ qk
  ctx 1 10240 4 * gx-ensure-slot                 \ v slice (B=1)
  ctx 2 nv 8 * gx-ensure-slot                    \ decay F64
  ctx 3 nv 4 * gx-ensure-slot                    \ beta
  ctx 4 nv sk * 4 * gx-ensure-slot               \ out
  ctx 1 gx-begin
  ctx p-delta 0 0 1 2 3 4 1 nv nk sk 10240 4096 gx-rec-ssm-delta
  ctx gx-sync
  utime drop to t0
  iters 0 ?do
    ctx 1 gx-begin
    ctx p-delta 0 0 1 2 3 4 1 nv nk sk 10240 4096 gx-rec-ssm-delta
    ctx gx-sync
  loop
  ." BENCH delta B=1 nv=48 nk=16 sk=128 us="
  utime drop t0 - s>f iters s>f f/ f. cr ;

: main ( -- )
  { | d0 fd0 }
  depth to d0 fdepth to fd0
  metal-open drop to dev
  s" experiments/r003f4c2-metal-deltanet-qualification/metal/kernels.metal" load-shader to src-z
  dev src-z 0 metal-library to lib
  dev lib s" ssm_delta_f32_exact" >z metal-pipeline to p-delta
  dev gx-ctx-create to ctx
  ." PIPELINES_OK" cr

  test-delta
  ." DELTA_DONE" cr

  bench-delta

  ctx gx-ctx-destroy
  p-delta fbm-release
  lib fbm-release dev fbm-release
  src-z free drop

  ." SUMMARY passed=" pass-cnt @ . ." failed=" fail-cnt @ .
  ." live_bufs=" fbm-live-buffer-count .
  ." live_grps=" fbm-live-group-count .
  ." depth=" depth d0 - .
  ." fdepth=" fdepth fd0 - . cr
  fail-cnt @ 0<> if 1 (bye) then ;

main bye
