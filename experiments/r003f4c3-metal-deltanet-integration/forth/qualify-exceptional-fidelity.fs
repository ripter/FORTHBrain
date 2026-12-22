\ R003.F.4C.3 — exceptional-value fidelity probes for the linear-attention
\ production kernels (sigmoid, gate/decay, decay-from-g, Conv1D+SiLU, L2).
\ Compares exact IEEE-754 bit patterns against the incumbent CPU contracts:
\   sigmoid / gate / decay / L2 -> portable binary64 Forth words
\   conv1d                     -> native NEON incumbent (portable diffs recorded)
\
\ Run from repository root:
\   MTL_DEBUG_LAYER=1 FORTHBRAIN_LIBDIR=build XDG_CACHE_HOME=build/cache \
\     ~/local/gforth-1.0.2/bin/gforth-fast \
\     experiments/r003f4c3-metal-deltanet-integration/forth/qualify-exceptional-fidelity.fs

require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require ../../../src/qwen35-recurrent.fs
require ../../../src/ssm-native.fs
require ../../../src/elementwise-native.fs
require ../../../src/kernel-contract.fs
require metal.fs
require metal-exec-graph.fs

0 Value dev  0 Value que  0 Value lib  0 Value src-z  0 Value ctx
0 Value p-sig 0 Value p-gate 0 Value p-dfromg 0 Value p-conv 0 Value p-commit 0 Value p-l2
Variable pass-cnt 0 pass-cnt !
Variable fail-cnt 0 fail-cnt !
Create rec-scratch 4096 allot

: ok-check ( diffs na nu -- )
  { d na nu }
  d 0= if 1 pass-cnt +! ." PASS " na nu type ." diffs=0" cr
  else 1 fail-cnt +! ." FAIL " na nu type ." diffs=" d . cr then ;

: diff-u32 ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ $ffffffff and b i 4 * + l@ $ffffffff and <> if nd 1+ to nd then loop nd ;

: u32! ( addr idx val -- ) -rot 4 * + l! ;

: test-sigmoid ( -- )
  { | n raw ref gpu }
  64 to n
  n 4 * allocate throw to raw
  n 4 * allocate throw to ref
  n 4 * allocate throw to gpu
  raw 0 $7fc00000 u32!  raw 1 $7fc00001 u32!  raw 2 $ffc00001 u32!
  raw 3 $7f800001 u32!  raw 4 $ff800001 u32!  raw 5 $7f800000 u32!
  raw 6 $ff800000 u32!  raw 7 $00000000 u32!  raw 8 $80000000 u32!
  raw 9 $00000001 u32!  raw 10 $3f800000 u32! raw 11 $bf800000 u32!
  raw 12 $7f7fffff u32! raw 13 $ff7fffff u32! raw 14 $7fffffff u32!
  raw 15 $ffffffff u32! raw 16 $7fc00002 u32! raw 17 $ffc00003 u32!
  raw 18 $ff800002 u32! raw 19 $3eaaaaab u32! raw 20 $beaaaaab u32!
  64 21 ?do raw i 4 * + $3f800000 swap l! loop
  raw ref n 4 * move
  n 0 ?do ref i 4 * + 1 ssm-sigmoid-f32 loop
  ctx 0 raw n 4 * gx-upload-slot
  ctx 1 n 4 * gx-ensure-slot
  ctx 1 gx-begin
  ctx p-sig 0 1 n gx-rec-ssm-sigmoid
  ctx gx-sync
  ctx 1 gpu n 4 * gx-download-slot
  ref gpu n diff-u32 s" sigmoid_exceptional_bits" ok-check
  raw free throw ref free throw gpu free throw ;

: test-gate ( -- )
  { | B nv tot al dt a gref dref ggpu dgpu }
  8 to B  8 to nv  B nv * to tot
  tot 4 * allocate throw to al
  nv 4 * allocate throw to dt
  nv 4 * allocate throw to a
  tot 4 * allocate throw to gref
  tot 8 * allocate throw to dref
  tot 4 * allocate throw to ggpu
  tot 8 * allocate throw to dgpu
  dt 0 $00000000 u32!  dt 1 $3f800000 u32!  dt 2 $7fc00001 u32!
  dt 3 $ffc00001 u32!  dt 4 $7f800001 u32!  dt 5 $7f800000 u32!
  dt 6 $00000001 u32!  dt 7 $41a00000 u32!
  a 0 $3f800000 u32!   a 1 $ffc00003 u32!  a 2 $00000000 u32!
  a 3 $bf800000 u32!   a 4 $7f800000 u32!  a 5 $3f000000 u32!
  a 6 $80000000 u32!   a 7 $7fc00002 u32!
  tot 0 ?do al i 4 * + $3f000000 swap l! loop
  al 0 $7fc00001 u32!          al 1 $7fc00004 u32!
  al 2 $ffc00005 u32!          al 3 $7f800000 u32!
  al 4 $ff800000 u32!          al 5 $7fc00000 u32!
  al 6 $3f800000 u32!          al 7 $bf800000 u32!
  al 8 $ffc00001 u32!          al 9 $7fc00009 u32!
  al 16 $3f800000 u32!         al 24 $7f800001 u32!
  al 32 $7f800000 u32!         al 40 $ff800000 u32!
  al 48 $41a00000 u32!         al 56 $00000000 u32!

  B 0 ?do
    al i nv * 4 * +  dt  a  gref i nv * 4 * +  nv  ssm-gate-f32
  loop
  tot 0 ?do gref i 4 * + sf@ fexp dref i 8 * + df! loop

  ctx 0 al tot 4 * gx-upload-slot
  ctx 5 dt nv 4 * gx-upload-slot
  ctx 6 a  nv 4 * gx-upload-slot
  ctx 1 tot 4 * gx-ensure-slot
  ctx 2 tot 8 * gx-ensure-slot
  ctx 1 gx-begin
  ctx p-gate 0  ctx 5 gx-slot-buf 0  ctx 6 gx-slot-buf 0  1 2 B nv gx-rec-ssm-gate-decay
  ctx gx-sync
  ctx 1 ggpu tot 4 * gx-download-slot
  ctx 2 dgpu tot 8 * gx-download-slot
  gref ggpu tot diff-u32 s" gate_exceptional_g_bits" ok-check
  dref dgpu tot 2 * diff-u32 s" gate_exceptional_decay_bits" ok-check

  ctx 0 gref tot 4 * gx-upload-slot
  ctx 2 tot 8 * gx-ensure-slot
  ctx 1 gx-begin
  ctx p-dfromg 0 2 tot gx-rec-ssm-decay-from-g
  ctx gx-sync
  ctx 2 dgpu tot 8 * gx-download-slot
  dref dgpu tot 2 * diff-u32 s" decay_from_g_exceptional_bits" ok-check

  al free throw dt free throw a free throw gref free throw
  dref free throw ggpu free throw dgpu free throw ;

: test-conv ( -- )
  { | cd kk nh B qkv host_w hist_n hist_p href_n hnew_n oref_n oref_p
      nhref_n ogpu nhgpu hgpu pdiff }
  16 to cd  4 to kk  3 to nh  1 to B
  B cd * 4 * allocate throw to qkv
  cd kk * 4 * allocate throw to host_w
  cd nh * 4 * allocate throw to hist_n
  cd nh * 4 * allocate throw to hist_p
  cd nh * 4 * allocate throw to href_n
  cd nh * 4 * allocate throw to hnew_n
  B cd * 4 * allocate throw to oref_n
  B cd * 4 * allocate throw to oref_p
  cd nh * 4 * allocate throw to nhref_n
  B cd * 4 * allocate throw to ogpu
  cd nh * 4 * allocate throw to nhgpu
  cd nh * 4 * allocate throw to hgpu

  hist_n cd nh * 4 * 0 fill
  host_w cd kk * 4 * 0 fill
  cd kk * 0 ?do $3f800000 host_w i 4 * + l! loop

  qkv 0 $3f800000 u32!   hist_n 0 $7fc00001 u32!
  qkv 1 $3f800000 u32!   hist_n 3 $ffc00001 u32!
  qkv 2 $ffc00003 u32!   hist_n 6 0 u32!
  qkv 3 $7fc00002 u32!   hist_n 9 $ffc00001 u32!
  qkv 4 $ffc00001 u32!   hist_n 12 $7fc00002 u32!
  qkv 5 $7f800000 u32!   hist_n 15 0 u32!
  qkv 6 $ff800000 u32!   hist_n 18 0 u32!
  qkv 7 $3f800000 u32!   host_w 31 $7fc00003 u32!
  qkv 8 $ffc00007 u32!   host_w 35 $7fc00005 u32!
  qkv 9 $7f800000 u32!   host_w 39 0 u32!
  qkv 10 $3f800000 u32!  hist_n 31 $7fc00006 u32!
  qkv 11 $7f800002 u32!  hist_n 33 0 u32!
  qkv 12 $00000001 u32!  hist_n 36 0 u32!
  qkv 13 $80000000 u32!  hist_n 39 $00000000 u32!
  qkv 14 $42b00000 u32!  hist_n 42 $00000000 u32!
  qkv 15 $3f800000 u32!  hist_n 47 $ffc00008 u32!

  hist_n href_n cd nh * 4 * move
  B 0 ?do
    qkv i cd * 4 * +  href_n  oref_n i cd * 4 * +  hnew_n  host_w  cd kk
    ssm-conv-f32-forth-neon
    nh 0> if hnew_n href_n cd nh * 4 * move then
  loop
  hnew_n nhref_n cd nh * 4 * move

  hist_n hist_p cd nh * 4 * move
  B 0 ?do
    qkv i cd * 4 * +  hist_p  oref_p i cd * 4 * +  hnew_n  host_w  cd kk
    ssm-conv-f32
    nh 0> if hnew_n hist_p cd nh * 4 * move then
  loop
  oref_n oref_p B cd * diff-u32 to pdiff
  ." INFO conv_portable_vs_neon_diffs=" pdiff . cr

  ctx 9 host_w cd kk * 4 * gx-upload-slot
  ctx 0 qkv B cd * 4 * gx-upload-slot
  ctx 1 B cd * 4 * gx-ensure-slot
  ctx 2 cd nh * 4 * gx-ensure-slot
  ctx 1 cd nh 1 1 1 gx-rec-ensure
  ctx hist_n hist_n gx-rec-upload-from-cpu
  ctx 1 gx-begin
  ctx p-conv 0 0 ctx 9 gx-slot-buf 0 1 2 B cd kk gx-rec-ssm-conv1d
  nh 0> if ctx p-commit 2 0 cd nh * gx-rec-ssm-commit-hist then
  ctx gx-sync
  ctx 1 ogpu B cd * 4 * gx-download-slot
  ctx 2 nhgpu cd nh * 4 * gx-download-slot
  ctx hgpu rec-scratch gx-rec-download-to-cpu

  oref_n ogpu B cd * diff-u32 s" conv_out_vs_neon_exceptional" ok-check
  nhref_n nhgpu cd nh * diff-u32 s" conv_newhist_logical" ok-check
  nhref_n hgpu cd nh * diff-u32 s" conv_persistent_hist" ok-check

  qkv free throw host_w free throw hist_n free throw hist_p free throw
  href_n free throw hnew_n free throw oref_n free throw oref_p free throw
  nhref_n free throw ogpu free throw nhgpu free throw hgpu free throw ;

: test-l2 ( -- )
  { | B nk sk nheads cdim conv ref gpu }
  1 to B  1 to nk  8 to sk
  nk 2 * B * to nheads
  nheads sk * to cdim
  cdim 4 * allocate throw to conv
  cdim 4 * allocate throw to ref
  cdim 4 * allocate throw to gpu
  conv 0 $7fc00001 u32!  conv 1 $ffc00002 u32!  conv 2 $3f800000 u32!
  conv 3 $7f800000 u32!  conv 4 $00000000 u32!
  conv 8 $ffc00001 u32!  conv 9 $7fc00002 u32!  conv 10 $3f800000 u32!
  conv 11 $00000000 u32! conv 12 $40000000 u32!

  conv ref cdim 4 * move
  ref 8 1e-6 ssm-l2-f32
  ref 32 + 8 1e-6 ssm-l2-f32

  ctx 0 conv cdim 4 * gx-upload-slot
  ctx 1 cdim 4 * gx-ensure-slot
  ctx 1 gx-begin
  ctx p-l2 0 1 B cdim nk sk 1e-6 gx-rec-ssm-l2
  ctx gx-sync
  ctx 1 gpu cdim 4 * gx-download-slot
  ref gpu cdim diff-u32 s" l2_exceptional_bits" ok-check

  conv free throw ref free throw gpu free throw ;

: main ( -- )
  { | d0 fd0 }
  depth to d0 fdepth to fd0
  metal-open to que to dev
  s" experiments/r003f4c3-metal-deltanet-integration/metal/kernels.metal" load-shader to src-z
  dev src-z 0 metal-library to lib
  src-z free throw
  dev lib s" ssm_sigmoid_f32_exact" >z metal-pipeline to p-sig
  dev lib s" ssm_gate_decay_f32_exact" >z metal-pipeline to p-gate
  dev lib s" ssm_decay_from_g_exact" >z metal-pipeline to p-dfromg
  dev lib s" ssm_conv1d_silu_f32_exact" >z metal-pipeline to p-conv
  dev lib s" ssm_conv1d_commit_hist" >z metal-pipeline to p-commit
  dev lib s" ssm_l2_norm_f32_exact" >z metal-pipeline to p-l2
  dev gx-ctx-create to ctx
  test-sigmoid
  test-gate
  test-conv
  test-l2
  ctx gx-ctx-destroy
  p-sig fbm-release p-gate fbm-release p-dfromg fbm-release
  p-conv fbm-release p-commit fbm-release p-l2 fbm-release
  lib fbm-release dev que metal-close
  ." SUMMARY passed=" pass-cnt @ . ." failed=" fail-cnt @ .
  ." live_bufs=" fbm-live-buffer-count . ." live_grps=" fbm-live-group-count .
  ." depth=" depth d0 - . ." fdepth=" fdepth fd0 - . cr
  fail-cnt @ 0<> if 1 (bye) then ;

main bye
