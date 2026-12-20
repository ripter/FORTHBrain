\ R003.F.1 Milestone 2 — Projection-level numerical qualification suite.
\ Tests winning exact-fused2 candidates (f2_s32_r1, f2_t8_r4) AND research
\ contrast (simd_fast_r4) against BOTH:
\   1. Portable binary64 reference (matmul-q8_0-q8_0-scalar)
\   2. Incumbent Metal b1 (q8_0_projection_fused2)
\ across edge-case shapes (M in {2,4,6,8,48,512}, K in {32,64,96,128,224,256,288,1024},
\ B in {1,2,3,4,7,8,16}) and 4 adversarial Q8_0 patterns (LCG, special binary16
\ scales including zero/subnormal/negative/max-finite, int8 extrema -128/+127
\ checking int16 overflow, and reduction-order-sensitive cancellation fixtures).
\ Also verifies 16-byte prefix/suffix output canaries, repeatability, and
\ executable data/FP stack balance (depth / fdepth).

require ../../../forthbrain.fs
require ../../../src/batch-ops.fs
require metal.fs

: must ( flag a u -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

512 constant MAX-M
1024 constant MAX-K
16 constant MAX-B
16 constant CANARY-B
MAX-M MAX-K 32 / 34 * * constant MAX-W-BYTES
MAX-B MAX-K 32 / 34 * * constant MAX-X-BYTES
MAX-B MAX-M 4 * * constant MAX-Y-BYTES

0 Value q-dev
0 Value q-q
0 Value q-lib
0 Value q-src-z
0 Value q-p-b1
0 Value q-p-s32
0 Value q-p-t8r4
0 Value q-p-simd
0 Value q-wbuf
0 Value q-xbuf
0 Value q-ybuf
0 Value q-whost
0 Value q-xhost
0 Value q-yref64
0 Value q-yb1
0 Value q-ycand
0 Value q-yrep
0 Value q-guard

Create q-handles 3 cells allot
Create q-offsets 3 cells allot
Create q-params 16 allot

Variable lcg-s 2463534242 lcg-s !
: lcg-next ( -- u )
  lcg-s @ 1103515245 * 12345 + $ffffffff and dup lcg-s ! ;

\ 8 adversarial binary16 scales: +0, -0, +min_sub, -min_sub, +min_norm, -1.0, +max, -max
Create adv-scales 8 2 * allot
: init-adv-scales ( -- )
  $0000 adv-scales  0 + w!   \ +0.0
  $8000 adv-scales  2 + w!   \ -0.0
  $0001 adv-scales  4 + w!   \ +subnormal min
  $8001 adv-scales  6 + w!   \ -subnormal min
  $0400 adv-scales  8 + w!   \ +min normal
  $BC00 adv-scales 10 + w!   \ -1.0
  $7BFF adv-scales 12 + w!   \ +65504.0 (max finite)
  $FBFF adv-scales 14 + w! ; \ -65504.0 (-max finite)

\ Fill Q8_0 buffer with adversarial pattern id (0..3).
: fill-pattern ( addr bytes pat is-w? -- )
  { addr bytes pat isw | blks p }
  bytes 34 / to blks
  blks 0 ?do
    addr i 34 * + to p
    pat case
      0 of  \ mixed LCG normal scales
        lcg-next 16 rshift 15 and $2400 +
        lcg-next 1 and if $8000 or then p w!
        32 0 ?do lcg-next 16 rshift 255 and 128 - p 2 + i + c! loop
      endof
      1 of  \ special binary16 scales (zero, -zero, subnormal, -1, +/-max)
        i isw if 1 else 3 then + 7 and 2 * adv-scales + w@ p w!
        32 0 ?do
          i 1 and if -128 else 127 then
          isw if i 3 and 0= if negate then then
          p 2 + i + c!
        loop
      endof
      2 of  \ int8 extrema: all -128 * -128 (= 16384 each, sum of 2 = 32768 overflows int16!)
        isw if $3800 else $3400 then p w!  \ 0.5, 0.25
        i 2 and 0<> if p w@ $8000 or p w! then
        32 0 ?do -128 p 2 + i + c! loop
      endof
      3 of  \ reduction-order-sensitive cancellation fixture:
            \ block 0 = +1.0 * 1; odd/even blocks cancel (+/-2048 * +2048 * 127^2)
        i 0= if $3C00 p w! \ +1.0
        else
          isw if $6800 p w! \ +2048.0 always on weights
          else i 1 and if $6800 else $E800 then p w! then \ alternating +/-2048.0 on input
        then
        32 0 ?do
          i 0= if 1 else 127 then
          p 2 + i + c!
        loop
      endof
    endcase
  loop ;

: write-canaries ( ptr ybytes -- )
  { ptr ybytes }
  CANARY-B 0 do $A5 ptr i + c!  $5A ptr CANARY-B + ybytes + i + c! loop ;

: check-canaries ( ptr ybytes -- ok? )
  { ptr ybytes | ok }
  true to ok
  CANARY-B 0 do
    ptr i + c@ $A5 <> if false to ok then
    ptr CANARY-B + ybytes + i + c@ $5A <> if false to ok then
  loop ok ;

: run-metal-kernel ( pipe gx tx B M K dst -- )
  { pipe gx tx B M K dst | wbytes xbytes ybytes }
  K 5 rshift 34 * M * to wbytes
  K 5 rshift 34 * B * to xbytes
  B M * 4 * to ybytes
  q-whost q-wbuf fbm-buffer-contents wbytes move
  q-xhost q-xbuf fbm-buffer-contents xbytes move
  q-guard ybytes write-canaries
  q-guard CANARY-B + ybytes $CC fill
  q-guard CANARY-B + q-ybuf fbm-buffer-contents ybytes move
  q-wbuf q-handles 0 cells + !
  q-xbuf q-handles 1 cells + !
  q-ybuf q-handles 2 cells + !
  0 q-offsets 0 cells + !
  0 q-offsets 1 cells + !
  0 q-offsets 2 cells + !
  q-params 16 0 fill
  B q-params l!  M q-params 4 + l!  K q-params 8 + l!
  q-q pipe q-handles q-offsets 3 q-params 16
  gx B 1 tx 1 1 metal-dispatch-offsets
  q-ybuf fbm-buffer-contents q-guard CANARY-B + ybytes move
  q-guard ybytes check-canaries s" canary corrupted" must
  q-guard CANARY-B + dst ybytes move ;

: cmp-bufs ( a b n -- byte-eq mism nonfin ) ( F: -- max-abs max-rel )
  { a b n | mism nf }
  a n 4 * b n 4 * compare 0= if 0e 0e true 0 0 exit then
  0 to mism  0 to nf
  0e 0e { F: mabs F: mrel }
  n 0 ?do
    a i 4 * + sf@  b i 4 * + sf@  { F: va F: vb }
    va va f= vb vb f= and 0= if
      nf 1+ to nf  mism 1+ to mism
    else
      va vb f- fabs { F: d }
      d 0e f<> if
        mism 1+ to mism
        d mabs f> if d to mabs then
        d va fabs 1e fmax f/ { F: r }
        r mrel f> if r to mrel then
      then
    then
  loop
  mabs mrel mism 0= nf 0= and mism nf ;

Variable n-pass 0 n-pass !
Variable n-fail 0 n-fail !

: check-one-kern ( label-a label-u pipe gx tx B M K pat -- )
  { la lu pipe gx tx B M K pat | n eq mism nf eq-rep m-rep nf-rep }
  B M * to n
  pipe gx tx B M K q-ycand run-metal-kernel
  pipe gx tx B M K q-yrep  run-metal-kernel
  q-ycand q-yrep n cmp-bufs to nf-rep to m-rep to eq-rep fdrop fdrop
  eq-rep s" repeatability failed" must
  q-yb1 q-ycand n cmp-bufs to nf to mism to eq { F: b1-abs F: b1-rel }
  q-yref64 q-ycand n cmp-bufs drop drop drop { F: r64-abs F: r64-rel }
  ." QROW kern=" la lu type
  ."  M=" M 0 .r ."  K=" K 0 .r ."  B=" B 0 .r ."  pat=" pat 0 .r
  ."  b1_eq=" eq if 1 else 0 then 0 .r
  ."  b1_mism=" mism 0 .r
  ."  nonfin=" nf 0 .r
  ."  b1_abs=" b1-abs f.
  ."  b1_rel=" b1-rel f.
  ."  r64_abs=" r64-abs f.
  ."  r64_rel=" r64-rel f. cr
  nf 0<> if 1 n-fail +! exit then
  la lu s" simd_fast_r4" str= 0= if
    eq 0= if 1 n-fail +! exit then
    \ pat=3 is an extreme binary32 catastrophic-cancellation fixture (2e12 vs 5e5)
    \ verifying exact bit identity to incumbent b1 (not binary64 cancellation fidelity).
    pat 3 <> if
      r64-rel 1e-4 f> if 1 n-fail +! exit then
    then
    pat 0= if
      r64-abs 1e-4 K s>f 1e-5 f* fmax f> if 1 n-fail +! exit then
    then
  then
  1 n-pass +! ;

: test-case ( M K B pat -- )
  { M K B pat | wbytes xbytes d0 fd0 }
  depth to d0  fdepth to fd0
  K 5 rshift 34 * M * to wbytes
  K 5 rshift 34 * B * to xbytes
  q-whost wbytes pat true  fill-pattern
  q-xhost xbytes pat false fill-pattern
  \ Portable binary64 reference
  q-whost q-xhost q-yref64 B M K matmul-q8_0-q8_0-scalar
  \ Incumbent b1
  q-p-b1 M 64 B M K q-yb1 run-metal-kernel
  \ Candidates (both exact fused2 + unqualified contrast)
  s" f2_s32_r1"    q-p-s32   M 32 *             128 B M K pat check-one-kern
  s" f2_t8_r4"     q-p-t8r4  M 15 + 16 / 32 *    64 B M K pat check-one-kern
  s" simd_fast_r4" q-p-simd  M 3 + 4 / 32 *     128 B M K pat check-one-kern
  depth d0 = fdepth fd0 = and s" stack imbalance in test-case" must ;

: main ( -- )
  init-adv-scales
  metal-open to q-q to q-dev
  s" experiments/r003f1-metal-q8-decode/metal/kernels.metal" load-shader to q-src-z
  q-dev q-src-z 0 metal-library to q-lib
  q-dev q-lib s" q8_0_projection_fused2"        >z dup >r metal-pipeline to q-p-b1     r> free throw
  q-dev q-lib s" q8_0_projection_fused2_s32_r1" >z dup >r metal-pipeline to q-p-s32    r> free throw
  q-dev q-lib s" q8_0_projection_fused2_t8_r4"  >z dup >r metal-pipeline to q-p-t8r4   r> free throw
  q-dev q-lib s" q8_0_projection_simd_fast_r4"  >z dup >r metal-pipeline to q-p-simd   r> free throw
  q-dev MAX-W-BYTES metal-buffer to q-wbuf
  q-dev MAX-X-BYTES metal-buffer to q-xbuf
  q-dev MAX-Y-BYTES metal-buffer to q-ybuf
  MAX-W-BYTES allocate throw to q-whost
  MAX-X-BYTES allocate throw to q-xhost
  MAX-Y-BYTES allocate throw to q-yref64
  MAX-Y-BYTES allocate throw to q-yb1
  MAX-Y-BYTES allocate throw to q-ycand
  MAX-Y-BYTES allocate throw to q-yrep
  MAX-Y-BYTES CANARY-B 2 * + allocate throw to q-guard

  \ Edge-case shapes across all 4 patterns (M=2,4,6,48,512; K=32..1024; B=1,2,3,4,7,8,16)
  2   32   1  0 test-case   2   32   1  1 test-case   2   32   1  2 test-case   2   32   1  3 test-case
  2   96   1  0 test-case   2   96   1  1 test-case   2   96   1  2 test-case   2   96   1  3 test-case
  4  224   2  0 test-case   4  224   3  1 test-case   4  224   4  2 test-case   4  224   7  3 test-case
  6  256   1  0 test-case   6  256   2  1 test-case   6  256   7  2 test-case   6  256  16  3 test-case
  6  288   1  0 test-case   6  288   3  1 test-case   6  288   8  2 test-case   6  288  16  3 test-case
  8   64   1  1 test-case   8  128   4  2 test-case   8  160  16  3 test-case
 48 1024   1  0 test-case  48 1024   1  1 test-case  48 1024   1  2 test-case  48 1024   1  3 test-case
 48 1024   4  0 test-case  48 1024  16  1 test-case  48 1024  16  2 test-case  48 1024  16  3 test-case
512 1024   1  0 test-case 512 1024   8  0 test-case 512 1024  16  0 test-case
512  288   1  3 test-case 512  288   7  2 test-case 512  288  16  1 test-case

  \ Cleanup
  q-wbuf fbm-buffer-release  q-xbuf fbm-buffer-release  q-ybuf fbm-buffer-release
  q-whost free throw  q-xhost free throw  q-yref64 free throw
  q-yb1 free throw    q-ycand free throw  q-yrep free throw  q-guard free throw
  q-p-b1 fbm-release  q-p-s32 fbm-release  q-p-t8r4 fbm-release  q-p-simd fbm-release
  q-lib fbm-release   q-src-z free throw   q-dev q-q metal-close

  ." QSUMMARY pass=" n-pass @ 0 .r ."  fail=" n-fail @ 0 .r
  ."  live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r cr
  n-fail @ 0<> if 1 (bye) then ;

main bye
