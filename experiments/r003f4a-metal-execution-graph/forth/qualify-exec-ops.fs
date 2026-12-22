\ R003.F.4A Milestone 6 — Qualification & microbenchmark for exact auxiliary
\ Metal kernels: silu_mul_f32_exact and quantize_f32_q8_0_exact.
\ Verifies 0 bit/byte differences vs CPU Forth-authored ARM64 NEON kernels.
require ../../../forthbrain.fs
require metal.fs
s" apple-arm64" backend-load drop

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

0 Value qdev  0 Value qque  0 Value qlib
0 Value p-silu  0 Value p-q8
0 Value b-g  0 Value b-u  0 Value b-d
0 Value b-q8
0 Value h-g  0 Value h-u  0 Value h-dc  0 Value h-dg
0 Value h-q8c  0 Value h-q8g

Create qparams 16 allot
Create qhandles 3 cells allot
Create qoffsets 3 cells allot
Variable qseed 123456789 qseed !
: lcg ( -- u ) qseed @ 1664525 * 1013904223 + $ffffffff and dup qseed ! ;
: lcg-f32 ( -- u32 )
  lcg 20 rshift 2048 - s>f 100e f/  \ [-20.48, 20.47]
  here sf! here l@ $ffffffff and ;
: lcg-f32-wide ( -- u32 )
  lcg 20 rshift 2048 - s>f 12e f/
  here sf! here l@ $ffffffff and ;

: silu-dispatch ( n -- )
  { n | gx }
  b-g qhandles 0 cells + !
  b-u qhandles 1 cells + !
  b-d qhandles 2 cells + !
  0 qoffsets 0 cells + !
  0 qoffsets 1 cells + !
  0 qoffsets 2 cells + !
  qparams 16 0 fill  n qparams l!
  n 127 + 128 / 128 * to gx
  qque p-silu qhandles qoffsets 3 qparams 16 gx 1 1 128 1 1 metal-dispatch-offsets ;

: q8-dispatch ( n -- )
  { n | nblk sgs tgs gx }
  n 5 rshift to nblk
  4 to sgs  \ 4 SIMD groups = 128 threads/threadgroup -> 4 blocks/tg
  nblk sgs 1- + sgs / to tgs
  tgs 128 * to gx
  b-g qhandles 0 cells + !
  b-q8 qhandles 1 cells + !
  0 qoffsets 0 cells + !
  0 qoffsets 1 cells + !
  qparams 16 0 fill  n qparams l!
  qque p-q8 qhandles qoffsets 2 qparams 16 gx 1 1 128 1 1 metal-dispatch-offsets ;

: f32-nan-eq? ( a b -- flag )
  2dup = if 2drop true exit then
  \ Accept canonical quiet NaN match if both are NaN
  $7fffffff and $7f800000 > swap $7fffffff and $7f800000 > and ;

: compare-silu ( n label-a label-u -- )
  { n la lu | diffs first-i first-a first-b }
  h-g h-u h-dc n silu-mul-f32-forth-neon
  h-g b-g fbm-buffer-contents n 4 * move
  h-u b-u fbm-buffer-contents n 4 * move
  b-d fbm-buffer-contents n 4 * $aa fill
  n silu-dispatch
  b-d fbm-buffer-contents h-dg n 4 * move
  0 to diffs -1 to first-i 0 to first-a 0 to first-b
  n 0 ?do
    h-dc i 4 * + l@ $ffffffff and { ca }
    h-dg i 4 * + l@ $ffffffff and { ga }
    ca ga <> if
      ca ga f32-nan-eq? 0= if
        diffs 0= if i to first-i ca to first-a ga to first-b then
        diffs 1+ to diffs
      then
    then
  loop
  ." SILU " la lu type ."  n=" n 0 .r ."  diffs=" diffs 0 .r
  ."  gpu_us=" 4 metal-timing 1000e f* fround f>s 0 .r
  diffs 0> if
    ."  first_i=" first-i 0 .r ."  g=" h-g first-i 4 * + l@ hex.
    ." u=" h-u first-i 4 * + l@ hex. ." cpu=" first-a hex. ." gpu=" first-b hex. decimal
  then cr
  diffs 0= s" silu exact parity failed" must ;

: compare-q8 ( n label-a label-u -- )
  { n la lu | nb diffs first-i first-a first-b }
  n 5 rshift 34 * to nb
  h-g h-q8c n quantize-f32>q8_0-forth-neon
  h-g b-g fbm-buffer-contents n 4 * move
  b-q8 fbm-buffer-contents nb 16 + $aa fill
  n q8-dispatch
  b-q8 fbm-buffer-contents h-q8g nb move
  0 to diffs -1 to first-i 0 to first-a 0 to first-b
  nb 0 ?do
    h-q8c i + c@ { ca }
    h-q8g i + c@ { ga }
    ca ga <> if
      diffs 0= if i to first-i ca to first-a ga to first-b then
      diffs 1+ to diffs
    then
  loop
  \ Canary check past end of Q8 buffer
  16 0 ?do
    b-q8 fbm-buffer-contents nb + i + c@ $aa = s" q8 canary intact" must
  loop
  ." Q8_0 " la lu type ."  n=" n 0 .r ."  bytes=" nb 0 .r ."  diffs=" diffs 0 .r
  ."  gpu_us=" 4 metal-timing 1000e f* fround f>s 0 .r
  diffs 0> if
    ."  first_byte=" first-i 0 .r ."  blk=" first-i 34 / 0 .r ."  off=" first-i 34 mod 0 .r
    ."  cpu=" first-a hex. ." gpu=" first-b hex. decimal
  then cr
  diffs 0= s" q8_0 exact parity failed" must ;

Create edge-g
  $00000000 l, $80000000 l, $00000001 l, $80000001 l,
  $007fffff l, $807fffff l, $00800000 l, $80800000 l,
  $7f7fffff l, $ff7fffff l, $7f800000 l, $ff800000 l,
  $7fc00000 l, $7fc01234 l, $7f800001 l, $3f800000 l,
  $bf800000 l, $41a00000 l, $c1a00000 l, $42100000 l,
  $c2100000 l, $42200000 l, $c2200000 l, $42b00000 l,
  $c2b00000 l, $42f00000 l, $c2f00000 l, $44314000 l,
  $c4314000 l, $443b8000 l, $c43b8000 l, $2b8cbccc l,
Create edge-u
  $3f800000 l, $3f800000 l, $bf800000 l, $00000000 l,
  $80000000 l, $7f7fffff l, $00000001 l, $7f800000 l,
  $ff800000 l, $3f000000 l, $3fc00000 l, $40000000 l,
  $c0000000 l, $7fc00000 l, $7f800002 l, $3f800000 l,
  $3f800000 l, $bf800000 l, $3f800000 l, $40400000 l,
  $c0400000 l, $33800000 l, $7e800000 l, $01000000 l,
  $3f800000 l, $3f800000 l, $3f800000 l, $3f800000 l,
  $3f800000 l, $3f800000 l, $3f800000 l, $3f800000 l,

: run-qual ( -- )
  { | d0 fd0 maxn src }
  depth to d0 fdepth to fd0
  1048576 to maxn
  metal-open to qque to qdev
  s" experiments/r003f4a-metal-execution-graph/metal/kernels.metal" load-shader to src
  qdev src 0 metal-library to qlib
  src free throw
  s" silu_mul_f32_exact" >z dup qdev qlib rot metal-pipeline to p-silu free throw
  s" quantize_f32_q8_0_exact" >z dup qdev qlib rot metal-pipeline to p-q8 free throw

  qdev maxn 4 * metal-buffer to b-g
  qdev maxn 4 * metal-buffer to b-u
  qdev maxn 4 * metal-buffer to b-d
  qdev maxn 5 rshift 34 * 64 + metal-buffer to b-q8
  maxn 4 * allocate throw to h-g
  maxn 4 * allocate throw to h-u
  maxn 4 * allocate throw to h-dc
  maxn 4 * allocate throw to h-dg
  maxn 5 rshift 34 * 64 + allocate throw to h-q8c
  maxn 5 rshift 34 * 64 + allocate throw to h-q8g

  \ 1. Edge cases (32x32 cartesian = 1024 pairs for SiLU; edge blocks for Q8_0)
  32 0 ?do
    32 0 ?do
      edge-g j 4 * + l@ h-g j 32 * i + 4 * + l!
      edge-u i 4 * + l@ h-u j 32 * i + 4 * + l!
    loop
  loop
  1024 s" edge_cartesian" compare-silu

  \ Q8_0 special blocks: all-zero, all-subnormal, extreme finite, mixed ties
  edge-g h-g 32 4 * move
  32 0 ?do 0 h-g 32 i + 4 * + l! loop
  32 0 ?do $00000001 h-g 64 i + 4 * + l! loop
  32 0 ?do $7f7fffff h-g 96 i + 4 * + l! loop
  32 0 ?do $3f800000 i 2 and if $80000000 or then h-g 128 i + 4 * + l! loop
  \ Odd-block alignment & halfway ties
  32 0 ?do i 63 - s>f 127e f/ h-g 160 i + 4 * + sf! loop
  32 0 ?do i 31 - s>f 0.5e f+ h-g 192 i + 4 * + sf! loop
  224 s" edge_blocks" compare-q8

  \ 2. Shapes including 27B B=1 (5120, 17408) and B=32 (557056) and 1M!
  maxn 0 ?do lcg-f32 h-g i 4 * + l! lcg-f32 h-u i 4 * + l! loop
  32 s" lcg_32" compare-silu
  96 s" lcg_96" compare-silu
  3584 s" lcg_08b_ff" compare-silu
  17408 s" lcg_27b_b1" compare-silu
  557056 s" lcg_27b_b32" compare-silu
  maxn s" lcg_1m" compare-silu

  \ Wide range for SiLU (|g| > 20, near thresholds)
  131072 0 ?do lcg-f32-wide h-g i 4 * + l! lcg-f32 h-u i 4 * + l! loop
  131072 s" wide_128k" compare-silu

  32 s" lcg_32" compare-q8
  96 s" lcg_96" compare-q8
  1024 s" lcg_08b_d" compare-q8
  5120 s" lcg_27b_d" compare-q8
  17408 s" lcg_27b_ff_b1" compare-q8
  163840 s" lcg_27b_d_b32" compare-q8
  557056 s" lcg_27b_ff_b32" compare-q8
  maxn s" lcg_1m" compare-q8

  \ Cleanup
  h-g free throw h-u free throw h-dc free throw h-dg free throw
  h-q8c free throw h-q8g free throw
  b-g fbm-buffer-release b-u fbm-buffer-release b-d fbm-buffer-release b-q8 fbm-buffer-release
  p-silu fbm-release p-q8 fbm-release qlib fbm-release qdev qque metal-close
  fbm-live-buffer-count 0= s" live buffers == 0" must
  fbm-live-group-count 0= s" live groups == 0" must
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." QUALIFY_EXEC_OPS_PASS live_bufs=0 live_grps=0 stack_balanced=1" cr ;

run-qual bye
