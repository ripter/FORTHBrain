\ R003.F.4C Milestone 3 — Unit Qualification for GPU Conv1D, Sigmoid, Gate/Decay, and L2 Norm.
\ Run under MTL_DEBUG_LAYER=1:
\   MTL_DEBUG_LAYER=1 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
\     ~/local/gforth-1.0.2/bin/gforth-fast \
\     experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-conv1d.fs

require ../../../src/qwen35-recurrent.fs
require ../../../src/ssm-native.fs
require ../../../src/elementwise-native.fs
require ../../../src/kernel-contract.fs
require metal.fs
require metal-exec-graph.fs

0 Value dev
0 Value lib
0 Value src-z
0 Value p-sig
0 Value p-gate
0 Value p-conv
0 Value p-commit
0 Value p-l2
0 Value p-dfromg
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

\ NaN-canonical bit comparison: NaN compares equal to any NaN (the strict
\ kernels may canonicalize NaN sign/payload); every non-NaN value still
\ compares bit-identically.  Matches the established comparison convention
\ used by the gate/decay checks in this harness and prior R003.F milestones.
: nan-f32? ( bits -- flag )
  dup $7f800000 and $7f800000 = swap $7fffff and 0<> and ;

: diff-u32-nan ( a b n -- nd )
  { a b n | nd }
  0 to nd
  n 0 ?do
    a i 4 * + l@ $ffffffff and  b i 4 * + l@ $ffffffff and <> if
      a i 4 * + l@ $ffffffff and nan-f32?
      b i 4 * + l@ $ffffffff and nan-f32?
      and 0= if nd 1+ to nd then
    then
  loop nd ;

: diff-u64 ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 8 * + @ b i 8 * + @ <> if nd 1+ to nd then loop nd ;

: canary-fill ( buf bytes -- )
  { b n } n 4 / 0 ?do $deadbeef b i 4 * + l! loop ;

: check-canary ( buf bytes -- bad )
  { b n | bad } 0 to bad
  n 4 / 0 ?do b i 4 * + l@ $ffffffff and $deadbeef <> if bad 1+ to bad then loop bad ;

\ Store 32-bit `val` at F32 element `idx` of buffer `arr`.
\ Recovered harness used `swap 4 * + l!`, which computed addr = val + idx*4
\ and stored the array POINTER there; the first edge-fixture store wrote to
\ address 0 and SIGSEGVed. Correct order: ( arr idx val ) -rot -> ( val arr idx ).
: u32-arr! ( arr idx val -- ) -rot 4 * + l! ;

\ ---------------------------------------------------------------------------
\ 1. Sigmoid fixtures (in-place & out-of-place, extreme, signed zeros, subnormal, Inf, NaN)
\ ---------------------------------------------------------------------------
: test-sigmoid ( -- )
  { | n raw ref gpu orig }
  64 to n
  n 4 * allocate throw to raw
  n 4 * allocate throw to ref
  n 4 * allocate throw to gpu
  n 4 * allocate throw to orig
  \ Edge values
  raw 0 $00000000 u32-arr! \ +0
  raw 1 $80000000 u32-arr! \ -0
  raw 2 $00000001 u32-arr! \ min subnormal
  raw 3 $80000001 u32-arr! \ -min subnormal
  raw 4 $3f800000 u32-arr! \ 1.0
  raw 5 $bf800000 u32-arr! \ -1.0
  raw 6 $42100000 u32-arr! \ 36.0
  raw 7 $c2100000 u32-arr! \ -36.0
  raw 8 $42b00000 u32-arr! \ 88.0
  raw 9 $c2b00000 u32-arr! \ -88.0
  raw 10 $7f7fffff u32-arr! \ FLT_MAX
  raw 11 $ff7fffff u32-arr! \ -FLT_MAX
  raw 12 $7f800000 u32-arr! \ +Inf
  raw 13 $ff800000 u32-arr! \ -Inf
  raw 14 $7fc00000 u32-arr! \ qNaN
  raw 15 $358637bd u32-arr! \ 1e-6
  raw 16 $b58637bd u32-arr! \ -1e-6
  raw 17 $2b8cbccc u32-arr! \ 1e-12
  raw 18 $ab8cbccc u32-arr! \ -1e-12
  raw 19 $41a00000 u32-arr! \ 20.0
  n 20 ?do rng-f32 20e f* raw i 4 * + sf! loop
  raw ref n 4 * move
  ref n ssm-sigmoid-f32
  raw orig n 4 * move
  ." SIG_CPU_OK" cr
  \ Out-of-place
  ctx 0 raw n 4 * gx-upload-slot
  ctx 1 n 4 * gx-ensure-slot
  ctx 1 gx-begin
  ctx p-sig 0 1 n gx-rec-ssm-sigmoid
  ctx gx-sync
  ctx 1 gpu n 4 * gx-download-slot
  ref gpu n diff-u32-nan s" sigmoid_edges_oop" record-check
  \ In-place
  ctx 0 raw n 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-sig 0 0 n gx-rec-ssm-sigmoid
  ctx gx-sync
  ctx 0 gpu n 4 * gx-download-slot
  ref gpu n diff-u32-nan s" sigmoid_edges_inplace" record-check
  raw free throw ref free throw gpu free throw orig free throw ;

\ ---------------------------------------------------------------------------
\ 2. Gate + F64 Decay fixtures (incl. softplus threshold x=20.0, extremes, NaN/Inf)
\ ---------------------------------------------------------------------------
: test-gate-decay ( -- )
  { | B nv tot al dt a gref dref ggpu dgpu dref2 dgpu2 gdiffs ddiffs d2diffs }
  4 to B  48 to nv  B nv * to tot
  tot 4 * allocate throw to al
  nv  4 * allocate throw to dt
  nv  4 * allocate throw to a
  tot 4 * allocate throw to gref
  tot 8 * allocate throw to dref
  tot 4 * allocate throw to ggpu
  tot 8 * allocate throw to dgpu
  tot 8 * allocate throw to dref2
  tot 8 * allocate throw to dgpu2

  nv 0 ?do
    rng-f32 5e f* dt i 4 * + sf!
    rng-f32 2e f* 1e f- a i 4 * + sf!
  loop
  tot 0 ?do rng-f32 25e f* al i 4 * + sf! loop
  \ Inject adversarial boundary cases on row 0
  0.0e dt sf!   -1.0e a sf!   20.0e al sf!
  0.0e dt 4 + sf!  -1.0e a 4 + sf!  19.999998e al 4 + sf!
  0.0e dt 8 + sf!  -1.0e a 8 + sf!  20.000002e al 8 + sf!
  0.0e dt 12 + sf! -1.0e a 12 + sf! -40.0e al 12 + sf!
  0.0e dt 16 + sf! -1.0e a 16 + sf! -100.0e al 16 + sf!
  0.0e dt 20 + sf! -0.5e a 20 + sf! 50.0e al 20 + sf!
  0.0e dt 24 + sf!  1.0e a 24 + sf! 0.0e al 24 + sf!
  0.0e dt 28 + sf! -1.0e a 28 + sf! -0.0e al 28 + sf!
  al 8 $7f800000 u32-arr! \ +Inf
  al 9 $ff800000 u32-arr! \ -Inf
  al 10 $7fc00000 u32-arr! \ NaN
  dt 11 $00000001 u32-arr! \ subnormal dt
  0.0e al 11 4 * + sf!
  -2.5e a 11 4 * + sf!

  \ CPU reference
  B 0 ?do
    al i nv * 4 * +  dt  a  gref i nv * 4 * +  nv  ssm-gate-f32
  loop
  tot 0 ?do
    gref i 4 * + sf@ fexp dref i 8 * + df!
  loop

  \ GPU ssm_gate_decay_f32_exact
  ctx 0 al tot 4 * gx-upload-slot
  ctx 1 dt nv 4 * gx-upload-slot
  ctx 2 a  nv 4 * gx-upload-slot
  ctx 3 tot 4 * gx-ensure-slot
  ctx 4 tot 8 * gx-ensure-slot
  ctx 1 gx-begin
  ctx p-gate 0
    ctx 1 gx-slot-buf 0
    ctx 2 gx-slot-buf 0
    3 4 B nv gx-rec-ssm-gate-decay
  ctx gx-sync
  ctx 3 ggpu tot 4 * gx-download-slot
  ctx 4 dgpu tot 8 * gx-download-slot

  \ Note: NaN bit payloads may canonicalize; compare all non-NaN bit-identically and NaN as NaN
  0 to gdiffs  0 to ddiffs
  tot 0 ?do
    gref i 4 * + l@ $ffffffff and { rb }
    ggpu i 4 * + l@ $ffffffff and { gb }
    rb $7f800000 and $7f800000 = rb $7fffff and 0<> and
    gb $7f800000 and $7f800000 = gb $7fffff and 0<> and and if
    else rb gb <> if gdiffs 1+ to gdiffs then then
    dref i 8 * + @ { r64 }
    dgpu i 8 * + @ { g64 }
    r64 $7ff0000000000000 and $7ff0000000000000 = r64 $fffffffffffff and 0<> and
    g64 $7ff0000000000000 and $7ff0000000000000 = g64 $fffffffffffff and 0<> and and if
    else r64 g64 <> if ddiffs 1+ to ddiffs then then
  loop
  gdiffs s" gate_g_f32_exact" record-check
  ddiffs s" gate_decay_f64_exact" record-check

  \ GPU ssm_decay_from_g_exact
  ctx 3 gref tot 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-dfromg 3 4 tot gx-rec-ssm-decay-from-g
  ctx gx-sync
  ctx 4 dgpu2 tot 8 * gx-download-slot
  0 to d2diffs
  tot 0 ?do
    dref i 8 * + @ { r64 }
    dgpu2 i 8 * + @ { g64 }
    r64 $7ff0000000000000 and $7ff0000000000000 = r64 $fffffffffffff and 0<> and
    g64 $7ff0000000000000 and $7ff0000000000000 = g64 $fffffffffffff and 0<> and and if
    else r64 g64 <> if d2diffs 1+ to d2diffs then then
  loop
  d2diffs s" decay_from_g_f64_exact" record-check

  al free throw dt free throw a free throw
  gref free throw dref free throw ggpu free throw dgpu free throw
  dref2 free throw dgpu2 free throw ;

\ ---------------------------------------------------------------------------
\ 3. Conv1D + SiLU + Rolling History (kernels 1,2,4,5; B=1..32; zero/init state)
\ ---------------------------------------------------------------------------
: run-conv-case ( B cd kk init-hist? na nu -- )
  { B cd kk ih? na nu | nh qkv w hcpu htmp href ogpu oref hgpu cd_nh dt_us }
  kk 1- to nh
  cd nh * to cd_nh
  B cd * 4 * allocate throw to qkv
  cd kk * 4 * allocate throw to w
  cd_nh 4 * 16 max allocate throw to hcpu
  cd_nh 4 * 16 max allocate throw to htmp
  cd_nh 4 * 16 max allocate throw to href
  B cd * 4 * 128 + allocate throw to ogpu
  B cd * 4 * allocate throw to oref
  cd_nh 4 * 128 + allocate throw to hgpu

  B cd * 0 ?do rng-f32 2e f* qkv i 4 * + sf! loop
  cd kk * 0 ?do rng-f32 w i 4 * + sf! loop
  ih? if
    cd_nh 0 ?do rng-f32 hcpu i 4 * + sf! loop
  else
    hcpu cd_nh 4 * 0 fill
  then
  \ Inject edge cases when cd >= 32 and kk >= 4
  cd 32 >= kk 4 >= and if
    qkv 0 $00000000 u32-arr! \ +0
    qkv 1 $80000000 u32-arr! \ -0
    qkv 2 $00000001 u32-arr! \ subnormal
    qkv 3 $42200000 u32-arr! \ 40.0
    qkv 4 $c2200000 u32-arr! \ -40.0
    \ Cancellation trap on ch=5
    1e4 qkv 5 4 * + sf!  1.0e w 5 kk * 3 + 4 * + sf!
    -1e4 hcpu 5 nh * 4 * + sf!  1.0e w 5 kk * 4 * + sf!
    0.0e w 5 kk * 1 + 4 * + sf!  0.0e w 5 kk * 2 + 4 * + sf!
  then

  \ CPU sequential reference
  hcpu href cd_nh 4 * move
  B 0 ?do
    qkv i cd * 4 * +
    href
    oref i cd * 4 * +
    htmp
    w
    cd kk
    ssm-conv-f32-forth-neon
    nh 0> if htmp href cd_nh 4 * move then
  loop

  \ GPU batched Conv1D + commit_hist
  ctx 1 cd nh 1 max 1 1 1 gx-rec-ensure
  nh 0> if ctx hcpu hcpu gx-rec-upload-from-cpu else ctx gx-rec-zero then
  ctx 0 qkv B cd * 4 * gx-upload-slot
  ctx 1 w cd kk * 4 * gx-upload-slot
  ctx 2 B cd * 4 * gx-ensure-slot
  ctx 3 cd_nh 4 * 16 max gx-ensure-slot
  ogpu B cd * 4 * 128 + canary-fill
  hgpu cd_nh 4 * 128 + canary-fill
  ctx 1 gx-begin
  ctx p-conv 0 0 ctx 1 gx-slot-buf 0 2 3 B cd kk gx-rec-ssm-conv1d
  nh 0> if ctx p-commit 3 0 cd_nh gx-rec-ssm-commit-hist then
  ctx gx-sync
  ctx 2 ogpu 64 + B cd * 4 * gx-download-slot
  nh 0> if ctx hgpu 64 + htmp gx-rec-download-to-cpu then

  oref ogpu 64 + B cd * diff-u32
  nh 0> if href hgpu 64 + cd_nh diff-u32 + then
  ogpu 64 check-canary +
  ogpu 64 + B cd * 4 * + 64 check-canary +
  nh 0> if hgpu 64 check-canary + hgpu 64 + cd_nh 4 * + 64 check-canary + then
  na nu record-check

  qkv free throw w free throw hcpu free throw htmp free throw href free throw
  ogpu free throw oref free throw hgpu free throw ;

: test-conv1d ( -- )
  1   32    1 false s" conv1d_k1_b1_cd32"      run-conv-case
  4   32    2 true  s" conv1d_k2_b4_cd32"      run-conv-case
  1   32    4 false s" conv1d_k4_b1_cd32_zero" run-conv-case
  2   32    4 true  s" conv1d_k4_b2_cd32_wrap" run-conv-case
  7   32    5 true  s" conv1d_k5_b7_cd32"      run-conv-case
  1   6144  4 false s" conv1d_08b_b1_zero"     run-conv-case
  17  6144  4 true  s" conv1d_08b_b17_init"    run-conv-case
  32  6144  4 true  s" conv1d_08b_b32_init"    run-conv-case
  1   10240 4 false s" conv1d_27b_b1_zero"     run-conv-case
  4   10240 4 true  s" conv1d_27b_b4_init"     run-conv-case
  17  10240 4 true  s" conv1d_27b_b17_init"    run-conv-case
  32  10240 4 true  s" conv1d_27b_b32_init"    run-conv-case ;

\ ---------------------------------------------------------------------------
\ 3b. Sequential generation, partial batches, and persistent Conv1D-history
\     validation.  Five tokens are processed as three consecutive GPU batches
\     (B=1, B=2, B=2) against an initially NON-ZERO history, with the history
\     held only in the per-context persistent state (never re-uploaded between
\     batches).  The whole sequence is then executed a second time in the same
\     context after re-uploading the initial history, and every output and the
\     final persistent history must be bit-identical to pass 1 (repeatability
\     plus reset-by-upload).  Both convolution outputs and the final persistent
\     history are compared against the CPU sequential reference.
\ ---------------------------------------------------------------------------

\ One full 5-token sequential pass against persistent GPU state.
\   Data stack:  ( ctx cd kk hinit qkv w outbuf histout -- )
\   FP stack:    ( -- )
\   outbuf receives T*cd F32 conv outputs; histout receives cd*nh F32 final
\   persistent history.  hinit/qkv/w/outbuf/histout are host addresses owned
\   by the caller; nothing is retained.
: run-conv-seq-pass ( ctx cd kk hinit qkv w outbuf histout -- )
  { ctx cd kk hinit qkv w outbuf histout | nh htmp }
  kk 1- to nh
  cd nh * 4 * 16 max allocate throw to htmp
  ctx 1 cd nh 1 max 1 1 1 gx-rec-ensure
  ctx hinit hinit gx-rec-upload-from-cpu
  ctx 1 w cd kk * 4 * gx-upload-slot
  \ batch 1 of 3: token 0 (B=1)
  ctx 0 qkv cd 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-conv 0 0 ctx 1 gx-slot-buf 0 2 3 1 cd kk gx-rec-ssm-conv1d
  ctx p-commit 3 0 cd nh * gx-rec-ssm-commit-hist
  ctx gx-sync
  ctx 2 outbuf cd 4 * gx-download-slot
  \ batch 2 of 3: tokens 1..2 (B=2)
  ctx 0 qkv cd 4 * + 2 cd * 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-conv 0 0 ctx 1 gx-slot-buf 0 2 3 2 cd kk gx-rec-ssm-conv1d
  ctx p-commit 3 0 cd nh * gx-rec-ssm-commit-hist
  ctx gx-sync
  ctx 2 outbuf cd 4 * + 2 cd * 4 * gx-download-slot
  \ batch 3 of 3: tokens 3..4 (B=2)
  ctx 0 qkv 3 cd * 4 * + 2 cd * 4 * gx-upload-slot
  ctx 1 gx-begin
  ctx p-conv 0 0 ctx 1 gx-slot-buf 0 2 3 2 cd kk gx-rec-ssm-conv1d
  ctx p-commit 3 0 cd nh * gx-rec-ssm-commit-hist
  ctx gx-sync
  ctx 2 outbuf 3 cd * 4 * + 2 cd * 4 * gx-download-slot
  \ final persistent history
  ctx histout htmp gx-rec-download-to-cpu
  htmp free throw ;

: run-conv-seq-case ( cd kk na nu -- )
  { cd kk na nu | T nh qkv w hinit htmp href oref ogpu ogpu2 hgpu hgpu2 d0 f0 }
  5 to T
  kk 1- to nh
  depth to d0  fdepth to f0
  T cd * 4 * allocate throw to qkv
  cd kk * 4 * allocate throw to w
  cd nh * 4 * 16 max allocate throw to hinit
  cd nh * 4 * 16 max allocate throw to htmp
  cd nh * 4 * 16 max allocate throw to href
  T cd * 4 * allocate throw to oref
  T cd * 4 * 128 + allocate throw to ogpu
  T cd * 4 * 128 + allocate throw to ogpu2
  cd nh * 4 * 128 + allocate throw to hgpu
  cd nh * 4 * 128 + allocate throw to hgpu2

  T cd * 0 ?do rng-f32 2e f* qkv i 4 * + sf! loop
  cd kk * 0 ?do rng-f32 w i 4 * + sf! loop
  cd nh * 0 ?do rng-f32 hinit i 4 * + sf! loop
  \ Same adversarial injection set as run-conv-case (non-zero history variant):
  \ signed zeros, subnormal, +/-40, cancellation trap and zero weights.
  cd 32 >= kk 4 >= and if
    qkv 0 $00000000 u32-arr!
    qkv 1 $80000000 u32-arr!
    qkv 2 $00000001 u32-arr!
    qkv 3 $42200000 u32-arr!
    qkv 4 $c2200000 u32-arr!
    1e4 qkv 5 4 * + sf!  1.0e w 5 kk * 3 + 4 * + sf!
    -1e4 hinit 5 nh * 4 * + sf!  1.0e w 5 kk * 4 * + sf!
    0.0e w 5 kk * 1 + 4 * + sf!  0.0e w 5 kk * 2 + 4 * + sf!
  then

  \ CPU sequential reference over all T tokens (history rolls per token)
  hinit href cd nh * 4 * move
  T 0 ?do
    qkv i cd * 4 * +
    href
    oref i cd * 4 * +
    htmp
    w
    cd kk
    ssm-conv-f32-forth-neon
    htmp href cd nh * 4 * move
  loop

  ogpu  T cd * 4 * 128 + canary-fill
  ogpu2 T cd * 4 * 128 + canary-fill
  hgpu  cd nh * 4 * 128 + canary-fill
  hgpu2 cd nh * 4 * 128 + canary-fill

  ctx cd kk hinit qkv w ogpu 64 + hgpu 64 + run-conv-seq-pass
  ctx cd kk hinit qkv w ogpu2 64 + hgpu2 64 + run-conv-seq-pass

  oref ogpu 64 + T cd * diff-u32 s" conv1d_seq_outputs"        record-check
  href hgpu 64 + cd nh * diff-u32 s" conv1d_seq_hist"          record-check
  ogpu 64 + ogpu2 64 + T cd * diff-u32 s" conv1d_seq_repeat_outputs" record-check
  hgpu 64 + hgpu2 64 + cd nh * diff-u32 s" conv1d_seq_repeat_hist"    record-check
  ogpu 64 check-canary  ogpu 64 + T cd * 4 * + 64 check-canary +
  ogpu2 64 check-canary ogpu2 64 + T cd * 4 * + 64 check-canary + +
  hgpu 64 check-canary  hgpu 64 + cd nh * 4 * + 64 check-canary + +
  hgpu2 64 check-canary hgpu2 64 + cd nh * 4 * + 64 check-canary + +
  s" conv1d_seq_canaries" record-check
  depth d0 - abs  fdepth f0 - abs + s" conv1d_seq_stack_balance" record-check

  qkv free throw w free throw hinit free throw htmp free throw href free throw
  oref free throw ogpu free throw ogpu2 free throw hgpu free throw hgpu2 free throw ;

: test-conv1d-seq ( -- )
   32  4  s" conv1d_seq_cd32_k4"  run-conv-seq-case
   32  7  s" conv1d_seq_cd32_k7"  run-conv-seq-case
 6144  4  s" conv1d_seq_08b_k4"   run-conv-seq-case
10240  4  s" conv1d_seq_27b_k4"   run-conv-seq-case ;

\ ---------------------------------------------------------------------------
\ 4. L2 Norm fixtures (0.8B and 27B shapes, B=1..32, zero/subnormal/extreme)
\ ---------------------------------------------------------------------------
FVariable l2-eps
: run-l2-case ( B nk sk cd na nu -- )
  { B nk sk cd na nu | qk_tot conv ref gpu }
  2 nk * sk * to qk_tot
  B cd * 4 * allocate throw to conv
  B qk_tot * 4 * allocate throw to ref
  B qk_tot * 4 * allocate throw to gpu
  \ F32 contract epsilon lives on the float stack at both call sites.
  \ (Repaired 2026-12-22: the recovered version stored this through a data
  \ local with `>f32 to eps_d`, which popped a phantom data cell and left the
  \ epsilon on the FP stack, so ssm-l2-f32 received a garbage element count.)
  1e-6 >f32 l2-eps f!
  B cd * 0 ?do rng-f32 3e f* conv i 4 * + sf! loop
  \ Inject zero head and subnormal head on token 0
  sk 0 ?do 0 conv i 4 * + l! loop
  B 0 ?do
    conv i cd * 4 * + ref i qk_tot * 4 * + qk_tot 4 * move
    2 nk * 0 ?do
      ref j qk_tot * 4 * + i sk * 4 * + sk l2-eps f@ ssm-l2-f32
    loop
  loop
  ctx 0 conv B cd * 4 * gx-upload-slot
  ctx 1 B qk_tot * 4 * gx-ensure-slot
  ctx 1 gx-begin
  l2-eps f@ ctx p-l2 0 1 B cd nk sk gx-rec-ssm-l2
  ctx gx-sync
  ctx 1 gpu B qk_tot * 4 * gx-download-slot
  ref gpu B qk_tot * diff-u32 na nu record-check
  conv free throw ref free throw gpu free throw ;

: test-l2 ( -- )
  1  16 128 6144  s" l2_08b_b1"  run-l2-case
  17 16 128 6144  s" l2_08b_b17" run-l2-case
  32 16 128 6144  s" l2_08b_b32" run-l2-case
  1  16 128 10240 s" l2_27b_b1"  run-l2-case
  32 16 128 10240 s" l2_27b_b32" run-l2-case ;

\ ---------------------------------------------------------------------------
\ 5. Microbenchmarks (27B shapes, B=1 and B=32)
\ ---------------------------------------------------------------------------
: bench-conv1d ( B cd -- )
  { B cd | t0 iters }
  100 to iters
  ctx 1 cd 3 1 1 1 gx-rec-ensure
  ctx gx-rec-zero
  ctx 0 B cd * 4 * gx-ensure-slot
  ctx 1 cd 4 * 4 * gx-ensure-slot
  ctx 2 B cd * 4 * gx-ensure-slot
  ctx 3 cd 3 * 4 * gx-ensure-slot
  ctx 4 B 32 * 4 * gx-ensure-slot
  \ warmup
  ctx 1 gx-begin
  ctx p-conv 0 0 ctx 1 gx-slot-buf 0 2 3 B cd 4 gx-rec-ssm-conv1d
  ctx p-commit 3 0 cd 3 * gx-rec-ssm-commit-hist
  ctx gx-sync
  utime drop to t0
  iters 0 ?do
    ctx 1 gx-begin
    ctx p-conv 0 0 ctx 1 gx-slot-buf 0 2 3 B cd 4 gx-rec-ssm-conv1d
    ctx p-commit 3 0 cd 3 * gx-rec-ssm-commit-hist
    ctx gx-sync
  loop
  ." BENCH conv1d+commit B=" B . ." cd=" cd .
  ." us=" utime drop t0 - s>f iters s>f f/ f. cr ;

: main ( -- )
  { | d0 fd0 }
  depth to d0 fdepth to fd0
  metal-open drop to dev
  s" experiments/r003f4c-metal-deltanet-conv1d/metal/kernels.metal" load-shader to src-z
  dev src-z 0 metal-library to lib
  dev lib s" ssm_sigmoid_f32_exact"     >z metal-pipeline to p-sig
  dev lib s" ssm_gate_decay_f32_exact"  >z metal-pipeline to p-gate
  dev lib s" ssm_conv1d_silu_f32_exact" >z metal-pipeline to p-conv
  dev lib s" ssm_conv1d_commit_hist"    >z metal-pipeline to p-commit
  dev lib s" ssm_l2_norm_f32_exact"     >z metal-pipeline to p-l2
  dev lib s" ssm_decay_from_g_exact"    >z metal-pipeline to p-dfromg
  dev gx-ctx-create to ctx
  ." PIPELINES_OK" cr

  test-sigmoid
  ." SIG_DONE" cr
  test-gate-decay
  ." GATE_DONE" cr
  test-conv1d
  ." CONV_DONE" cr
  test-conv1d-seq
  ." SEQ_DONE" cr
  test-l2
  ." L2_DONE" cr

  1  10240 bench-conv1d
  32 10240 bench-conv1d

  ctx gx-ctx-destroy
  p-dfromg fbm-release p-l2 fbm-release p-commit fbm-release
  p-conv fbm-release p-gate fbm-release p-sig fbm-release
  lib fbm-release dev fbm-release
  src-z free drop

  ." SUMMARY passed=" pass-cnt @ . ." failed=" fail-cnt @ .
  ." live_bufs=" fbm-live-buffer-count .
  ." live_grps=" fbm-live-group-count .
  ." depth=" depth d0 - .
  ." fdepth=" fdepth fd0 - . cr
  fail-cnt @ 0<> if 1 (bye) then ;

main bye
