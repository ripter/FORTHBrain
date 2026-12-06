\ FORTHBrain R002.E — corrected small-model kernel benchmark.
\
\ Corrected replacement for
\   experiments/r002s-m3-max-optimization-spike/tools/bench-kernels-small.fs
\ (historical file preserved byte-for-byte).
\
\ Corrections:
\   1. Bandwidth units. The historical tool printed `bytes / median_us * 1000`
\      under the label "GB/s", which is 10^6 times decimal GB/s. This tool
\      reports decimal GB/s and binary GiB/s correctly and always echoes the raw
\      (bytes, microseconds) pair so every derived value can be audited.
\   2. Byte accounting. `wbytes` is the weight bytes touched by one call;
\      `bytes` adds the activation and output bytes. Both are reported, so
\      "weight bandwidth" and "total bandwidth" cannot be confused.
\   3. Machine-readable keys matching the R002.S JSON entry names, so the
\      archived values can be reconciled line by line.
\
\ Same model, same tensors, same worker counts, same warmup + median-of-3
\ protocol as the historical tool. Read-only on the model.

require r002e-common.fs
require ../../../src/nn-ops.fs

: mark ( -- ) outfile-id flush-file drop ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant mpath
mpath brain-open

0 Value xf32  0 Value xq8  0 Value ybuf

: alloc-buffers ( K M -- )
  { K M }
  K 4 * allocate throw to xf32
  K batch-q8-bytes allocate throw to xq8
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
  dup 0< if s" r002e-kernel-bench: tensor not found" exception throw then ;

\ fmt 8 = q8_0, 30 = bf16, 1 = f16
: bench-gemv ( key-a key-u blk suffix-a suffix-u fmt nw -- )
  { ka ku blk sa su fmt nw | tid w M K r1 r2 r3 t0 t1 t2 med wbytes bytes }
  blk sa su blk-tensor-tid to tid
  tid brain-tensor-data drop to w
  tid 1 brain-tensor-ne to M
  tid 0 brain-tensor-ne to K
  K M alloc-buffers
  K fill-x
  fmt 8 = if
    xf32 xq8 1 K quantize-f32>q8_0-batch-default
    w xq8 ybuf M K pool-gemv-q8_0
    w xq8 ybuf M K pool-gemv-q8_0
    utime drop to t0 w xq8 ybuf M K pool-gemv-q8_0 utime drop t0 - to r1
    utime drop to t1 w xq8 ybuf M K pool-gemv-q8_0 utime drop t1 - to r2
    utime drop to t2 w xq8 ybuf M K pool-gemv-q8_0 utime drop t2 - to r3
    M K 32 / 34 * * to wbytes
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
    M K 2 * * to wbytes
  then
  r1 r2 r3 med3 to med
  wbytes K 4 * + M 4 * + to bytes
  ." R002E KBENCH key=" ka ku type
  ."  blk=" blk . ."  fmt=" fmt .
  ."  M=" M . ."  K=" K . ."  nw=" nw .
  ."  wbytes=" wbytes . ."  bytes=" bytes .
  ."  med_us=" med .
  ."  w_gbs=" wbytes med r002e-gbs f.
  ."  gbs=" bytes med r002e-gbs f.
  ."  gibs=" bytes med r002e-gibs f. cr mark
  ybuf free throw  xq8 free throw  xf32 free throw ;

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
  ." R002E KELEM op=silu_mul n=17408 med_ns=" r1 r2 r3 med3 . cr mark
  ew-x ew-w ew-y 17408 vec-add-f32
  utime drop { t0 } ew-x ew-w ew-y 17408 vec-add-f32 utime drop t0 - { r1 }
  utime drop { t1 } ew-x ew-w ew-y 17408 vec-add-f32 utime drop t1 - { r2 }
  utime drop { t2 } ew-x ew-w ew-y 17408 vec-add-f32 utime drop t2 - { r3 }
  ." R002E KELEM op=vec_add n=17408 med_ns=" r1 r2 r3 med3 . cr mark
  ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32
  utime drop { t0 } ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32 utime drop t0 - { r1 }
  utime drop { t1 } ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32 utime drop t1 - { r2 }
  utime drop { t2 } ew-x ew-w ew-y 17408 1.0e-5 rms-norm-f32 utime drop t2 - { r3 }
  ." R002E KELEM op=rms_norm n=17408 med_ns=" r1 r2 r3 med3 . cr mark
  ew-y free throw ew-w free throw ew-x free throw ;

: run-with-pool ( nw blk suffix-a suffix-u fmt key-a key-u -- )
  { nw blk sa su fmt ka ku }
  pool-active @ if pool-destroy then
  nw pool-init
  ka ku blk sa su fmt nw bench-gemv ;

." R002E KBENCH_BEGIN" cr mark
bench-elementwise
1 0 s" ffn_gate.weight" 8 s" q8_0_ffn_gate_M3584_K1024_nw1" run-with-pool
8 0 s" ffn_gate.weight" 8 s" q8_0_ffn_gate_M3584_K1024_nw8" run-with-pool
1 3 s" attn_q.weight"   1 s" f16_attn_q_M4096_K1024_nw1"   run-with-pool
8 3 s" attn_q.weight"   1 s" f16_attn_q_M4096_K1024_nw8"   run-with-pool
1 3 s" attn_q.weight"  30 s" bf16_attn_q_M4096_K1024_nw1" run-with-pool
8 3 s" attn_q.weight"  30 s" bf16_attn_q_M4096_K1024_nw8" run-with-pool
pool-active @ if pool-destroy then
." R002E KBENCH_DONE" cr mark
brain-close
bye
