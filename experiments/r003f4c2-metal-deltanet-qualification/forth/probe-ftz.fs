\ R003.F.4C.2 — Apple GPU FP32 arithmetic behaviour probe (DAZ/FTZ, FMA
\ contraction, reassociation, NaN payload, signed zero) for the strict-kernel
\ compile configuration (fastMathEnabled = NO / compile_flags = 0).
\
\ Run from the repository root (Metal validation layer on):
\   MTL_DEBUG_LAYER=1 FORTHBRAIN_LIBDIR=build/tmp/r003f4c2/lib \
\     ~/local/gforth-1.0.2/bin/gforth-fast \
\     experiments/r003f4c2-metal-deltanet-qualification/forth/probe-ftz.fs
\
\ Output: N-CASES lines of 10 hex u32 values (raw GPU bit patterns).

require ../../../src/qwen35-recurrent.fs
require ../../../src/ssm-native.fs
require ../../../src/elementwise-native.fs
require ../../../src/kernel-contract.fs
require ../../r003f4c-metal-deltanet-conv1d/forth/metal.fs
require ../../r003f4c-metal-deltanet-conv1d/forth/metal-exec-graph.fs

0 Value dev
0 Value lib
0 Value src-z
0 Value p-probe
0 Value ctx

16 constant N-CASES
Create in-buf  N-CASES 12 * allot
Create out-buf N-CASES 40 * allot

: put-case ( i a b c -- )
  { i a b c }
  a in-buf i 12 * + l!
  b in-buf i 12 * + 4 + l!
  c in-buf i 12 * + 8 + l! ;

\ Bit patterns (see tools/analyze_probe.py for the IEEE-754 expectations).
: fill-cases
   0 $1C800000 $1C800000 $00000000 put-case   \ 2^-70 * 2^-70   -> 2^-140 (subnormal)
   1 $00800000 $00400000 $00000000 put-case   \ 2^-126 + 2^-127  (DAZ on operand)
   2 $00800000 $00C00000 $00000000 put-case   \ 2^-126 - 1.5*2^-126 = -2^-149 (FTZ result)
   3 $26000001 $26000001 $00000000 put-case   \ two_prod residue 2^-148 (subnormal)
   4 $3F800001 $3F800001 $BF800002 put-case   \ x*y + z   (contraction -> fma)
   5 $3F800001 $3F800001 $3F800002 put-case   \ z - x*y   (contraction -> fma)
   6 $00000001 $3F800000 $00000000 put-case   \ 2^-149 * 1.0 (DAZ input)
   7 $7E967699 $7E967699 $00000000 put-case   \ 3e38 * 3e38 -> +Inf
   8 $3F800000 $33800000 $33800000 put-case   \ (x+y)+z vs x+(y+z)
   9 $7FC00001 $3F800000 $00000000 put-case   \ quiet NaN payload propagation
  10 $7F800000 $00000000 $00000000 put-case   \ Inf * 0 -> NaN
  11 $80000000 $3F800000 $80000000 put-case   \ -0 * 1, -0 + -0, -0 - -0
  12 $00000000 $00400000 $00000000 put-case   \ +0 + 2^-127
  13 $00800000 $00000001 $00000000 put-case   \ 2^-126 + 2^-149
  14 $3F800001 $26000001 $00000000 put-case   \ normal * small -> residue
  15 $00800000 $00800000 $00000000 put-case ; \ 2^-126 * 2^-126 -> 0 under both

: .h8 ( u -- ) base @ >r hex <# # # # # # # # # #> type r> base ! ;

0 Value case-i

: save-bin ( addr n c-addr u -- )
  { addr n na nu | fd }
  na nu w/o create-file throw to fd
  addr n fd write-file throw
  fd close-file throw ;

: main ( -- )
  { | d0 fd0 }
  depth to d0 fdepth to fd0
  metal-open drop to dev
  s" experiments/r003f4c2-metal-deltanet-qualification/metal/probe_ftz.metal" load-shader to src-z
  dev src-z 0 metal-library to lib
  dev lib s" probe_ftz_f32" >z metal-pipeline to p-probe
  dev gx-ctx-create to ctx
  ." PIPELINES_OK" cr

  ctx 0 N-CASES 12 * gx-ensure-slot
  ctx 1 N-CASES 40 * gx-ensure-slot
  fill-cases
  ctx 0 in-buf N-CASES 12 * gx-upload-slot
  ctx 1 gx-begin
  ctx 0 gx-slot-buf gx-handles 0 cells + !
  ctx 1 gx-slot-buf gx-handles 1 cells + !
  0 gx-offsets 0 cells + !
  0 gx-offsets 1 cells + !
  gx-params 16 0 fill
  N-CASES gx-params l!
  ctx GX-OFF-GROUP + @ p-probe gx-handles gx-offsets 2 gx-params 16
    N-CASES 1 1 1 1 1 ['] metal-group-encode catch ?dup if
      ." ENCODE_ERROR=" . cr
      metal-error$ type cr
      ctx gx-abort 0 (bye)
    then
  ." ENCODED" cr
  ctx gx-sync
  ." SYNCED" cr
  ctx 1 out-buf N-CASES 40 * gx-download-slot
  ." DOWNLOADED" cr

  0 to case-i
  out-buf N-CASES 40 * s" build/tmp/r003f4c2/probe-out.bin" save-bin
  ." PROBE_DUMPED" cr
  ctx gx-ctx-destroy
  p-probe fbm-release
  lib fbm-release dev fbm-release
  src-z free drop
  ." SUMMARY live_bufs=" fbm-live-buffer-count .
  ." live_grps=" fbm-live-group-count .
  ." depth=" depth d0 - .
  ." fdepth=" fdepth fd0 - . cr ;

main bye
