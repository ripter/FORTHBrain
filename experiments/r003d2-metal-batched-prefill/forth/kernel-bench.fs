\ R003.D.2 microbenchmark and bit-identity check:
\   q8_0_projection_fused2_b4 (weight-reusing B=4 register tile)
\   vs q8_0_projection_fused2 (1 thread per (row, token)).
\ Measures real Qwen3.5-0.8B shapes at B = 1, 2, 4, 8, 16 (plus partial 3, 7).

require ../../../forthbrain.fs

s" experiments/r003d2-metal-batched-prefill/forth/metal.fs" arch-source-abs included

0 Value kb-dev
0 Value kb-q
0 Value kb-src
0 Value kb-lib
0 Value kb-p1
0 Value kb-p4
0 Value kb-e1
0 Value kb-e4
Create kb-handles 3 cells allot
Create kb-params 16 allot
Create kb-fbuf 4 allot

: kb-f32>f16 ( -- u16 ) ( F: r -- )
  kb-fbuf sf!  kb-fbuf l@ { bits }
  bits 16 rshift $8000 and { s }
  bits 23 rshift $ff and 127 - 15 + { exp }
  bits $7fffff and 13 rshift { mant }
  exp 0<= if s exit then
  exp 31 >= if s $7c00 or exit then
  s exp 10 lshift or mant or ;

: kb-fill-q8 ( addr nblocks seed -- )
  { addr nb seed | st blk }
  seed to st
  nb 0 ?do
    addr i 34 * + to blk
    st 1103515245 * 12345 + $7fffffff and to st
    st 16 rshift 7 and 1+ s>f 16e f/
    st 20 rshift 1 and if fnegate then
    kb-f32>f16 blk w!
    32 0 ?do
      st 1103515245 * 12345 + $7fffffff and to st
      st 16 rshift $ff and 128 -  blk 2 + i + c!
    loop
  loop ;

: kb-run-kernel ( pipe wb xb yb B M K gx gy -- cmd-us exec-us )
  { pipe wb xb yb B M K gx gy }
  wb kb-handles 0 cells + !
  xb kb-handles 1 cells + !
  yb kb-handles 2 cells + !
  kb-params 16 0 fill
  B kb-params l!  M kb-params 4 + l!  K kb-params 8 + l!
  kb-q pipe kb-handles 3 kb-params 16 gx gy 1 64 1 1 metal-dispatch
  3 metal-timing 1000e f* fround f>s
  4 metal-timing 1000e f* fround f>s ;

Variable kb-m
Variable kb-k
Variable kb-b
Variable kb-reps
Variable kb-wb
Variable kb-xb
Variable kb-yb1
Variable kb-yb4
Variable kb-ybytes
Variable kb-tc1
Variable kb-te1
Variable kb-tc4
Variable kb-te4
Variable kb-diff

: kb-bench-shape ( M K B reps -- )
  kb-reps ! kb-b ! kb-k ! kb-m !
  kb-k @ 5 rshift 34 * kb-m @ * { wbytes }
  kb-k @ 5 rshift 34 * kb-b @ * { xbytes }
  kb-b @ kb-m @ * 4 * kb-ybytes !
  kb-dev wbytes metal-buffer kb-wb !
  kb-dev xbytes metal-buffer kb-xb !
  kb-dev kb-ybytes @ metal-buffer kb-yb1 !
  kb-dev kb-ybytes @ metal-buffer kb-yb4 !
  kb-wb @ fbm-buffer-contents kb-k @ 5 rshift kb-m @ * 42 kb-fill-q8
  kb-xb @ fbm-buffer-contents kb-k @ 5 rshift kb-b @ * 99 kb-fill-q8
  kb-yb1 @ fbm-buffer-contents kb-ybytes @ $a5 fill
  kb-yb4 @ fbm-buffer-contents kb-ybytes @ $5a fill
  kb-p1 kb-wb @ kb-xb @ kb-yb1 @ kb-b @ kb-m @ kb-k @ kb-m @ kb-b @ kb-run-kernel 2drop
  kb-p4 kb-wb @ kb-xb @ kb-yb4 @ kb-b @ kb-m @ kb-k @ kb-m @ kb-b @ 3 + 4 / kb-run-kernel 2drop
  kb-yb1 @ fbm-buffer-contents kb-ybytes @ kb-yb4 @ fbm-buffer-contents kb-ybytes @ compare 0<> kb-diff !
  0 kb-tc1 ! 0 kb-te1 ! 0 kb-tc4 ! 0 kb-te4 !
  kb-reps @ 0 ?do
    kb-p1 kb-wb @ kb-xb @ kb-yb1 @ kb-b @ kb-m @ kb-k @ kb-m @ kb-b @ kb-run-kernel
    kb-te1 +! kb-tc1 +!
    kb-p4 kb-wb @ kb-xb @ kb-yb4 @ kb-b @ kb-m @ kb-k @ kb-m @ kb-b @ 3 + 4 / kb-run-kernel
    kb-te4 +! kb-tc4 +!
  loop
  ." SHAPE M=" kb-m @ 0 .r ."  K=" kb-k @ 0 .r ."  B=" kb-b @ 0 .r
  ."  b1_cmd_us=" kb-tc1 @ kb-reps @ / 0 .r ."  b1_exec_us=" kb-te1 @ kb-reps @ / 0 .r
  ."  b4_cmd_us=" kb-tc4 @ kb-reps @ / 0 .r ."  b4_exec_us=" kb-te4 @ kb-reps @ / 0 .r
  ."  byte_eq=" kb-diff @ 0= if 1 else 0 then 0 .r cr
  kb-wb @ fbm-buffer-release kb-xb @ fbm-buffer-release
  kb-yb1 @ fbm-buffer-release kb-yb4 @ fbm-buffer-release
  kb-diff @ if s" b4 vs b1 output bytes differ!" exception throw then ;

: kb-main ( -- )
  metal-open to kb-q to kb-dev
  s" experiments/r003d2-metal-batched-prefill/metal/kernels.metal" load-shader to kb-src
  s" q8_0_projection_fused2" >z to kb-e1
  s" q8_0_projection_fused2_b4" >z to kb-e4
  kb-dev kb-src 0 metal-library to kb-lib
  kb-dev kb-lib kb-e1 metal-pipeline to kb-p1
  kb-dev kb-lib kb-e4 metal-pipeline to kb-p4
  ." DEVICE=" kb-dev metal-device-name type cr
  3584 1024 1  10 kb-bench-shape
  3584 1024 2  10 kb-bench-shape
  3584 1024 4  10 kb-bench-shape
  3584 1024 8  10 kb-bench-shape
  3584 1024 16 10 kb-bench-shape
  6144 1024 1  10 kb-bench-shape
  6144 1024 2  10 kb-bench-shape
  6144 1024 4  10 kb-bench-shape
  6144 1024 8  10 kb-bench-shape
  6144 1024 16 10 kb-bench-shape
  1024 3584 1  10 kb-bench-shape
  1024 3584 2  10 kb-bench-shape
  1024 3584 4  10 kb-bench-shape
  1024 3584 8  10 kb-bench-shape
  1024 3584 16 10 kb-bench-shape
  3584 1024 3  5 kb-bench-shape
  3584 1024 7  5 kb-bench-shape
  kb-p4 fbm-release kb-p1 fbm-release kb-lib fbm-release
  kb-e4 free drop kb-e1 free drop kb-src free drop
  kb-dev kb-q metal-close
  ." LIVE_BUFFERS=" fbm-live-buffer-count 0 .r cr
  fbm-live-buffer-count 0<> if s" leaked buffers" exception throw then
  depth 0= 0= if s" stack imbalance" exception throw then
  ." KERNEL_BENCH_OK" cr ;

kb-main bye