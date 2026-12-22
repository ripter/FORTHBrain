\ R003.F.4B Milestone 2 — Strict qualification & hardware probe for Metal
\ residual addition (`vec_add_f32_exact` and empirical `vec_add_f32_hw_probe`).
\ Compares bit-for-bit against both portable `vec-add-f32` and native ARM64 NEON
\ `vec-add-f32-forth-neon` under MTL_DEBUG_LAYER=1.
require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require metal.fs
s" apple-arm64" backend-load drop

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

0 Value qdev  0 Value qque  0 Value qlib
0 Value p-hw  0 Value p-exact
0 Value b-a   0 Value b-b   0 Value b-d
0 Value h-a   0 Value h-b   0 Value h-dc  0 Value h-dp  0 Value h-dg  0 Value h-dg2

Create qparams 16 allot
Create qhandles 3 cells allot
Create qoffsets 3 cells allot
Variable qseed 987654321 qseed !
: lcg ( -- u ) qseed @ 1664525 * 1013904223 + $ffffffff and dup qseed ! ;
: lcg-f32 ( -- u32 )
  lcg 20 rshift 2048 - s>f 100e f/
  here sf! here l@ $ffffffff and ;

: f32-nan? ( u -- flag ) $7fffffff and $7f800000 > ;
: f32-eq-strict? ( a b -- flag )
  2dup = if 2drop true exit then
  \ Both NaN (quiet NaN canonicalization permitted per IEEE-754)
  f32-nan? swap f32-nan? and ;

\ Dispatch with optional 64-byte leading canary offset on dst buffer.
: add-dispatch ( pipe ba bb bd off-a off-b off-d n -- )
  { pipe ba bb bd oa ob od n | gx }
  ba qhandles 0 cells + !
  bb qhandles 1 cells + !
  bd qhandles 2 cells + !
  oa qoffsets 0 cells + !
  ob qoffsets 1 cells + !
  od qoffsets 2 cells + !
  qparams 16 0 fill  n qparams l!
  n 127 + 128 / 128 * to gx
  qque pipe qhandles qoffsets 3 qparams 16 gx 1 1 128 1 1 metal-dispatch-offsets ;

: check-canaries ( buf lead-off nbytes -- )
  { buf lo nb }
  lo 0 ?do buf i + c@ $5a = s" leading canary intact" must loop
  64 0 ?do buf lo + nb + i + c@ $a5 = s" trailing canary intact" must loop ;

\ Compare pipe output vs CPU native & portable; fail-on-diff? controls must().
: compare-add ( pipe n label-a label-u fail? -- diffs )
  { pipe n la lu fail? | diffs p-diffs first-i first-a first-b }
  h-a h-b h-dc n vec-add-f32-forth-neon
  h-a h-b h-dp n vec-add-f32
  \ Verify native == portable bit-for-bit first
  0 to p-diffs
  n 0 ?do
    h-dc i 4 * + l@ $ffffffff and
    h-dp i 4 * + l@ $ffffffff and f32-eq-strict? 0= if p-diffs 1+ to p-diffs then
  loop
  p-diffs 0= s" cpu native == portable" must

  h-a b-a fbm-buffer-contents n 4 * move
  h-b b-b fbm-buffer-contents n 4 * move
  b-d fbm-buffer-contents 64 $5a fill
  b-d fbm-buffer-contents 64 + n 4 * $cc fill
  b-d fbm-buffer-contents 64 + n 4 * + 64 $a5 fill

  pipe b-a b-b b-d 0 0 64 n add-dispatch
  b-d fbm-buffer-contents 64 n 4 * check-canaries
  b-d fbm-buffer-contents 64 + h-dg n 4 * move

  0 to diffs -1 to first-i 0 to first-a 0 to first-b
  n 0 ?do
    h-dc i 4 * + l@ $ffffffff and { ca }
    h-dg i 4 * + l@ $ffffffff and { ga }
    ca ga f32-eq-strict? 0= if
      diffs 0= if i to first-i ca to first-a ga to first-b then
      diffs 1+ to diffs
    then
  loop
  ." ADD " la lu type ."  n=" n 0 .r ."  diffs=" diffs 0 .r
  ."  gpu_us=" 4 metal-timing 1000e f* fround f>s 0 .r
  diffs 0> if
    ."  first_i=" first-i 0 .r
    ."  a=" h-a first-i 4 * + l@ $ffffffff and hex.
    ." b=" h-b first-i 4 * + l@ $ffffffff and hex.
    ." cpu=" first-a hex. ." gpu=" first-b hex. decimal
  then cr
  fail? if diffs 0= s" vec_add exact parity failed" must then
  diffs ;

\ Test in-place aliasing modes: mode=0 (dst==a), mode=1 (dst==b), mode=2 (dst==a==b).
: test-inplace ( n mode label-a label-u -- )
  { n mode la lu | diffs }
  mode 2 = if
    h-a h-a h-dc n vec-add-f32-forth-neon
    h-a b-a fbm-buffer-contents 64 + n 4 * move
    b-a fbm-buffer-contents 64 $5a fill
    b-a fbm-buffer-contents 64 + n 4 * + 64 $a5 fill
    p-exact b-a b-a b-a 64 64 64 n add-dispatch
    b-a fbm-buffer-contents 64 n 4 * check-canaries
    b-a fbm-buffer-contents 64 + h-dg n 4 * move
  else mode 0 = if
    h-a h-b h-dc n vec-add-f32-forth-neon
    b-a fbm-buffer-contents 64 $5a fill
    h-a b-a fbm-buffer-contents 64 + n 4 * move
    b-a fbm-buffer-contents 64 + n 4 * + 64 $a5 fill
    h-b b-b fbm-buffer-contents n 4 * move
    p-exact b-a b-b b-a 64 0 64 n add-dispatch
    b-a fbm-buffer-contents 64 n 4 * check-canaries
    b-a fbm-buffer-contents 64 + h-dg n 4 * move
  else
    h-a h-b h-dc n vec-add-f32-forth-neon
    h-a b-a fbm-buffer-contents n 4 * move
    b-b fbm-buffer-contents 64 $5a fill
    h-b b-b fbm-buffer-contents 64 + n 4 * move
    b-b fbm-buffer-contents 64 + n 4 * + 64 $a5 fill
    p-exact b-a b-b b-b 0 64 64 n add-dispatch
    b-b fbm-buffer-contents 64 n 4 * check-canaries
    b-b fbm-buffer-contents 64 + h-dg n 4 * move
  then then
  0 to diffs
  n 0 ?do
    h-dc i 4 * + l@ $ffffffff and
    h-dg i 4 * + l@ $ffffffff and f32-eq-strict? 0= if diffs 1+ to diffs then
  loop
  ." INPLACE " la lu type ."  n=" n 0 .r ."  diffs=" diffs 0 .r cr
  diffs 0= s" inplace vec_add failed" must ;

\ 32 edge values covering +0, -0, subnormals, min/max normal, Inf, NaN, double-rounding edges
Create edge-vals
  $00000000 l, $80000000 l, $00000001 l, $80000001 l,
  $00000002 l, $80000002 l, $00400000 l, $80400000 l,
  $007fffff l, $807fffff l, $00800000 l, $80800000 l,
  $00800001 l, $80800001 l, $3f800000 l, $bf800000 l,
  $3f800001 l, $bf800001 l, $33800000 l, $b3800000 l,
  $33000001 l, $b3000001 l, $33800001 l, $b3800001 l,
  $7f000000 l, $ff000000 l, $7f7fffff l, $ff7fffff l,
  $7f800000 l, $ff800000 l, $7fc00000 l, $7f800001 l,

: run-qual ( -- )
  { | d0 fd0 maxn src hw-diffs }
  depth to d0 fdepth to fd0
  1048576 to maxn
  metal-open to qque to qdev
  s" experiments/r003f4b-metal-residual-rmsnorm/metal/kernels.metal" load-shader to src
  qdev src 0 metal-library to qlib
  src free throw
  s" vec_add_f32_hw_probe" >z dup qdev qlib rot metal-pipeline to p-hw free throw
  s" vec_add_f32_exact"    >z dup qdev qlib rot metal-pipeline to p-exact free throw

  qdev maxn 4 * 256 + metal-buffer to b-a
  qdev maxn 4 * 256 + metal-buffer to b-b
  qdev maxn 4 * 256 + metal-buffer to b-d
  maxn 4 * allocate throw to h-a
  maxn 4 * allocate throw to h-b
  maxn 4 * allocate throw to h-dc
  maxn 4 * allocate throw to h-dp
  maxn 4 * allocate throw to h-dg
  maxn 4 * allocate throw to h-dg2

  \ 1. 32x32 cartesian edge fixture (1024 pairs)
  32 0 ?do
    32 0 ?do
      edge-vals j 4 * + l@ h-a j 32 * i + 4 * + l!
      edge-vals i 4 * + l@ h-b j 32 * i + 4 * + l!
    loop
  loop
  p-hw    1024 s" hw_probe_edge_cartesian" false compare-add to hw-diffs
  ." HW_PROBE_EDGE_DIFFS=" hw-diffs 0 .r cr
  p-exact 1024 s" exact_edge_cartesian"    true  compare-add drop

  \ 2. Cancellation & double-rounding stress fixture (4096 pairs)
  4096 0 ?do
    i 4 mod case
      0 of $00800000 i 4 / +          dup $80000000 xor endof \ exact cancel near min normal
      1 of $00800000 i 4 / +          $80800000 i 4 / 1+ + endof \ cancel into subnormal!
      2 of $3f800000 i 4 / +          $33000000 i 4 / + endof \ exp diff 25 tie stress
      3 of $3f800000 i 4 / +          $25000000 i 4 / + endof \ exp diff 53 double-round stress
    endcase
    h-b i 4 * + l!
    h-a i 4 * + l!
  loop
  p-hw    4096 s" hw_probe_cancel_stress" false compare-add drop
  p-exact 4096 s" exact_cancel_stress"    true  compare-add drop

  \ 3. Random normal + odd dimensions + partial batches + real model sizes
  maxn 0 ?do lcg-f32 h-a i 4 * + l! lcg-f32 h-b i 4 * + l! loop
  p-exact 1       s" odd_1"          true compare-add drop
  p-exact 3       s" odd_3"          true compare-add drop
  p-exact 7       s" odd_7"          true compare-add drop
  p-exact 17      s" odd_17"         true compare-add drop
  p-exact 31      s" odd_31"         true compare-add drop
  p-exact 33      s" odd_33"         true compare-add drop
  p-exact 127     s" odd_127"        true compare-add drop
  p-exact 129     s" odd_129"        true compare-add drop
  p-exact 1023    s" odd_1023"       true compare-add drop
  p-exact 1024    s" m08b_d_b1"      true compare-add drop
  p-exact 5120    s" m27b_d_b1"      true compare-add drop
  p-exact 5121    s" odd_5121"       true compare-add drop
  p-exact 7 5120 *  s" m27b_d_b7"    true compare-add drop
  p-exact 17 5120 * s" m27b_d_b17"   true compare-add drop
  p-exact 32 1024 * s" m08b_d_b32"   true compare-add drop
  p-exact 32 5120 * s" m27b_d_b32"   true compare-add drop
  p-exact maxn    s" lcg_1m"         true compare-add drop

  \ 4. In-place aliasing tests (dst==a, dst==b, dst==a==b) on real + odd sizes
  5120 0 s" dst_eq_a_5120" test-inplace
  5120 1 s" dst_eq_b_5120" test-inplace
  5120 2 s" dst_eq_ab_5120" test-inplace
  163840 0 s" dst_eq_a_27b_b32" test-inplace
  5121 0 s" dst_eq_a_odd_5121" test-inplace

  \ 5. Repeatability check on 27B B=32 (163840)
  p-exact 163840 s" repeat_run1" true compare-add drop
  h-dg h-dg2 163840 4 * move
  p-exact 163840 s" repeat_run2" true compare-add drop
  163840 0 ?do
    h-dg i 4 * + l@ h-dg2 i 4 * + l@ = s" repeatability exact match" must
  loop
  ." REPEATABILITY_OK=1" cr

  \ Cleanup
  h-a free throw h-b free throw h-dc free throw h-dp free throw h-dg free throw h-dg2 free throw
  b-a fbm-buffer-release b-b fbm-buffer-release b-d fbm-buffer-release
  p-hw fbm-release p-exact fbm-release qlib fbm-release qdev qque metal-close
  fbm-live-buffer-count 0= s" live buffers == 0" must
  fbm-live-group-count 0= s" live groups == 0" must
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." QUALIFY_RESIDUAL_PASS live_bufs=0 live_grps=0 stack_balanced=1" cr ;

run-qual bye
