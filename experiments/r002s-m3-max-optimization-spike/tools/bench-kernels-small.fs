\ R002.S — bounded current-state kernel microbenchmark on Qwen3.5-0.8B real tensors.
\ Measures Q8_0 GEMV, F16 GEMV, BF16 GEMV effective bandwidth, and the portable
\ elementwise ops (silu-mul, vec-add, rms-norm) at realistic model dimensions,
\ 1 vs 8 workers. Warmup + 3 reps; reports medians. Read-only on the model.
\ GGUF dims: ne0 = inner/cols (K), ne1 = rows (M) for 2-D tensors.

require ../../../src/brain.fs
require ../../../src/backends.fs
require ../../../src/model-native.fs
require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/gemm-native.fs
require ../../../src/nn-ops.fs

: mark ( -- ) outfile-id flush-file drop ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant mpath
mpath brain-open

\ ---- helpers ---------------------------------------------------------------
: med3 ( a b c -- n ) 2dup min -rot 2dup max -rot min max min ;
0 Value xf32  0 Value xq8  0 Value ybuf

: alloc-buffers ( K M -- )
  { K M }
  K 4 * allocate throw to xf32
  1 K batch-q8-bytes allocate throw to xq8
  M 4 * allocate throw to ybuf ;

: fill-x ( K -- )
  0 ?do i 31 * 97 mod 48 - s>f 0.03125e f* xf32 i 4 * + sf! loop ;

Create kname-buf 128 allot
: blk-tensor-tid ( blk suffix-a suffix-u -- tid )
  { blk sa su | na nu }
  s" blk." kname-buf swap move
  blk s>d <# #s #> to nu to na
  na kname-buf 4 + nu move
  [char] . kname-buf 4 nu + + c!
  sa kname-buf 5 nu + + su move
  kname-buf 5 nu + su + brain-tensor-find
  dup 0< if s" bench-kernels: tensor not found" exception throw then ;

\ ---- GEMV bench: fmt 8 = q8_0, 30 = bf16, 1 = f16 ----------------------------
: bench-gemv ( blk suffix-a suffix-u fmt nw -- )
  { blk sa su fmt nw | tid w M K r1 r2 r3 t0 t1 t2 med }
  blk sa su blk-tensor-tid to tid
  tid brain-tensor-data drop to w
  tid 1 brain-tensor-ne to M   \ rows
  tid 0 brain-tensor-ne to K   \ cols
  ." GEMV blk=" blk . ." fmt=" fmt . ." M=" M . ." K=" K . ." nw=" nw .
  K M alloc-buffers
  K fill-x
  fmt 8 = if
    xf32 xq8 1 K quantize-f32>q8_0-batch-default
    w xq8 ybuf M K pool-gemv-q8_0
    w xq8 ybuf M K pool-gemv-q8_0
    utime drop to t0 w xq8 ybuf M K pool-gemv-q8_0 utime drop t0 - to r1
    utime drop to t1 w xq8 ybuf M K pool-gemv-q8_0 utime drop t1 - to r2
    utime drop to t2 w xq8 ybuf M K pool-gemv-q8_0 utime drop t2 - to r3
  else
    fmt 30 = if
      w xf32 ybuf M K pool-gemv-bf16
      w xf32 ybuf M K pool-gemv-bf16
      utime drop to t0 w xf32 ybuf M K pool-gemv-bf16 utime drop t0 - to r1
      utime drop to t1 w xf32 ybuf M K pool-gemv-bf16 utime drop t1 - to r2
      utime drop to t2 w xf32 ybuf M K pool-gemv-bf16 utime drop t2 - to r3
    else
      w xf32 ybuf M K pool-gemv-f16
      w xf32 ybuf M K pool-gemv-f16
      utime drop to t0 w xf32 ybuf M K pool-gemv-f16 utime drop t0 - to r1
      utime drop to t1 w xf32 ybuf M K pool-gemv-f16 utime drop t1 - to r2
      utime drop to t2 w xf32 ybuf M K pool-gemv-f16 utime drop t2 - to r3
    then
  then
  r1 r2 r3 med3 to med
  med 0 > if
    fmt 8 = if
      M K 32 / 34 * * s>f med s>f f/ 1000e0 f* f. ."  GB/s" cr
    else
      M K 2 * * s>f med s>f f/ 1000e0 f* f. ."  GB/s" cr
    then
  then
  ybuf free throw  xq8 free throw  xf32 free throw ;

\ ---- portable elementwise ops at d_ff = 17408 --------------------------------
0 Value ew-x  0 Value ew-w  0 Value ew-y
: bench-elementwise ( -- )
  17408 4 * allocate throw to ew-x
  17408 4 * allocate throw to ew-w
  17408 4 * allocate throw to ew-y
  17408 0 do i s>f ew-x i 4 * + sf! loop
  17408 0 do i s>f ew-w i 4 * + sf! loop
  ew-x ew-w ew-y 17408 silu-mul-f32
  utime drop { t0 } ew-x ew-w ew-y 17408 silu-mul-f32 utime drop t0 - { r1 }
  utime drop { t1 } ew-x ew-w ew-y 17408 silu-mul-f32 utime drop t1 - { r2 }
  utime drop { t2 } ew-x ew-w ew-y 17408 silu-mul-f32 utime drop t2 - { r3 }
  ." SILU_MUL n=17408 ns=" r1 r2 r3 med3 . cr
  ew-x ew-w ew-y 17408 vec-add-f32
  utime drop { t0 } ew-x ew-w ew-y 17408 vec-add-f32 utime drop t0 - { r1 }
  utime drop { t1 } ew-x ew-w ew-y 17408 vec-add-f32 utime drop t1 - { r2 }
  utime drop { t2 } ew-x ew-w ew-y 17408 vec-add-f32 utime drop t2 - { r3 }
  ." VEC_ADD n=17408 ns=" r1 r2 r3 med3 . cr
  ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32
  utime drop { t0 } ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32 utime drop t0 - { r1 }
  utime drop { t1 } ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32 utime drop t1 - { r2 }
  utime drop { t2 } ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32 utime drop t2 - { r3 }
  ." RMS_NORM n=17408 ns=" r1 r2 r3 med3 . cr
  ew-y free throw ew-w free throw ew-x free throw ;

\ ---- run --------------------------------------------------------------------
: run-with-pool ( nw blk suffix-a suffix-u fmt -- )
  { nw blk sa su fmt }
  pool-active @ if pool-destroy then
  nw pool-init
  blk sa su fmt nw bench-gemv ;
." R002S_KBENCH_START" cr mark
bench-elementwise
1 0 s" ffn_gate.weight" 8 run-with-pool
8 0 s" ffn_gate.weight" 8 run-with-pool
1 3 s" attn_q.weight" 1 run-with-pool
8 3 s" attn_q.weight" 1 run-with-pool
1 3 s" attn_q.weight" 30 run-with-pool
8 3 s" attn_q.weight" 30 run-with-pool
pool-active @ if pool-destroy then
." R002S_KBENCH_DONE" cr mark
brain-close
bye
