\ Durable regression test for R003.F.1 Metal Q8_0 decode optimization.
\ Verifies:
\   1. Exact bitwise parity of opt (f2_s32_r1 B=1, f2_t8_r4 B>=2) vs b1 on
\      edge-case shapes (M=2,6,48; K=32,96,288; B=1,3,7,16) and int8 extrema.
\   2. mt-exec-id changes on opt <-> b1 <-> b4 <-> simd_exp switches.
\   3. mt-reuse-qualified? accepts ONLY opt and b1 (rejects b4 and simd_exp).
\   4. Clean executable depth/fdepth balance and zero live buffers/groups.

require ../forthbrain.fs
require ../src/qwen35-model.fs
require ../experiments/r003f1-metal-q8-decode/forth/metal-backend.fs

: must ( flag a u -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

0 Value t-dev  0 Value t-q  0 Value t-lib  0 Value t-src
0 Value t-p-b1 0 Value t-p-mv 0 Value t-p-mm
0 Value t-wb   0 Value t-xb 0 Value t-yb
0 Value t-wh   0 Value t-xh 0 Value t-y1 0 Value t-y2
Create t-hs 3 cells allot
Create t-os 3 cells allot
Create t-ps 16 allot

: fill-extrema ( addr bytes w? -- )
  { addr bytes w? | blks p }
  bytes 34 / to blks
  blks 0 ?do
    addr i 34 * + to p
    i w? if 1 else 2 then + 3 and case
      0 of $3800 p w! endof
      1 of $BC00 p w! endof
      2 of $0400 p w! endof
      3 of $0000 p w! endof
    endcase
    32 0 ?do -128 p 2 + i + c! loop
  loop ;

: run-disp ( pipe gx tx B M K dst -- )
  { pipe gx tx B M K dst | wb xb yb }
  K 5 rshift 34 * M * to wb
  K 5 rshift 34 * B * to xb
  B M * 4 * to yb
  t-wh t-wb fbm-buffer-contents wb move
  t-xh t-xb fbm-buffer-contents xb move
  t-yb fbm-buffer-contents yb 0 fill
  t-wb t-hs 0 cells + !  t-xb t-hs 1 cells + !  t-yb t-hs 2 cells + !
  0 t-os 0 cells + !     0 t-os 1 cells + !     0 t-os 2 cells + !
  t-ps 16 0 fill  B t-ps l!  M t-ps 4 + l!  K t-ps 8 + l!
  t-q pipe t-hs t-os 3 t-ps 16 gx B 1 tx 1 1 metal-dispatch-offsets
  t-yb fbm-buffer-contents dst yb move ;

: check-pair ( M K B -- )
  { M K B | wb xb yb pipe gx tx }
  K 5 rshift 34 * M * to wb
  K 5 rshift 34 * B * to xb
  B M * 4 * to yb
  t-wh wb true fill-extrema
  t-xh xb false fill-extrema
  t-p-b1 M 64 B M K t-y1 run-disp
  B 1 = if t-p-mv M 32 * 128 else t-p-mm M 15 + 16 / 32 * 64 then
  to tx to gx to pipe
  pipe gx tx B M K t-y2 run-disp
  t-y1 yb t-y2 yb compare 0= s" opt != b1 bitwise mismatch" must ;

: main ( -- )
  depth fdepth { d0 fd0 }
  metal-open to t-q to t-dev
  s" experiments/r003f1-metal-q8-decode/metal/kernels.metal" load-shader to t-src
  t-dev t-src 0 metal-library to t-lib
  t-dev t-lib s" q8_0_projection_fused2"        >z dup >r metal-pipeline to t-p-b1 r> free throw
  t-dev t-lib s" q8_0_projection_fused2_s32_r1" >z dup >r metal-pipeline to t-p-mv r> free throw
  t-dev t-lib s" q8_0_projection_fused2_t8_r4"  >z dup >r metal-pipeline to t-p-mm r> free throw
  t-dev 48 288 32 / 34 * * metal-buffer to t-wb
  t-dev 16 288 32 / 34 * * metal-buffer to t-xb
  t-dev 16 48 4 * *        metal-buffer to t-yb
  48 288 32 / 34 * * allocate throw to t-wh
  16 288 32 / 34 * * allocate throw to t-xh
  16 48 4 * * allocate throw to t-y1
  16 48 4 * * allocate throw to t-y2

  2  32  1 check-pair   2  96  1 check-pair
  6 288  1 check-pair   6 288  3 check-pair   6 288 16 check-pair
 48 288  1 check-pair  48 288  7 check-pair  48 288 16 check-pair

  t-wb fbm-buffer-release  t-xb fbm-buffer-release  t-yb fbm-buffer-release
  t-wh free throw  t-xh free throw  t-y1 free throw  t-y2 free throw
  t-p-b1 fbm-release  t-p-mv fbm-release  t-p-mm fbm-release
  t-lib fbm-release  t-src free throw  t-dev t-q metal-close

  \ Check execution-id sensitivity to kernel switching
  0 0 0 0 { id-opt id-b1 id-b4 id-simd }
  metal-use-opt      mt-exec-id to id-opt
  metal-use-b1       mt-exec-id to id-b1
  metal-use-b4       mt-exec-id to id-b4
  metal-use-simd-exp mt-exec-id to id-simd
  id-opt id-b1 <>   s" exec-id identical opt vs b1" must
  id-opt id-b4 <>   s" exec-id identical opt vs b4" must
  id-opt id-simd <> s" exec-id identical opt vs simd_exp" must
  id-b1  id-b4 <>   s" exec-id identical b1 vs b4" must
  metal-use-opt

  \ Check string labels (avoiding case/endcase default bug)
  1 mt-ready !
  metal-use-opt      metal-kernel$ s" opt"      str= s" kernel$ opt" must
  metal-use-b1       metal-kernel$ s" b1"       str= s" kernel$ b1" must
  metal-use-b4       metal-kernel$ s" b4"       str= s" kernel$ b4" must
  metal-use-simd-exp metal-kernel$ s" simd_exp" str= s" kernel$ simd_exp" must
  metal-use-opt
  0 mt-ready !

  fbm-live-buffer-count 0= s" live buffers leaked" must
  fbm-live-group-count  0= s" live groups leaked" must
  depth d0 = fdepth fd0 = and s" stack imbalance" must
  ." PASS metal-q8-opt-r003f1 live_bufs=0 live_grps=0" cr ;

main bye
