\ FORTHBrain 009I.5C.R — Per-shape production kernel cost measurement at
\ Qwen3.8-27B and Qwen3.5-0.8B shapes, using synthetic buffers (no model load).
\
\ Measures the ACTUAL production dispatch paths (pooled, nw=10, B=8) for:
\   - Q8_0 batched GEMM and Q8_0 GEMV (B=1)
\   - BF16 batched GEMM (incumbent and r002)
\   - activation quantization (op-quant-q8_0-batch)
\   - BF16 activation preparation (op-bf16-prepare-batch)
\   - RMS norm, SiLU-mul, vector add at production widths
\ All timings are medians of 3 blocks of `reps` calls, in microseconds.
\ Local names are prefixed to avoid Gforth case-insensitive collisions.

require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require ../../../src/batch-ops.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

s" apple-arm64" backend-load s" apple backend loaded" check

10 constant NWORK
8  constant B8

Variable t-us
: now-us ( -- u ) utime drop ;
: med3 ( a b c -- n ) 2dup min -rot 2dup max -rot min max min ;

: q8-wbytes ( qM qK -- n ) 32 / 34 * * ;

\ --- Q8_0 GEMM (pooled) -----------------------------------------------------
: bench-q8-gemm ( M K B reps -- us ) { qM qK qB qreps }
  qM qK q8-wbytes    allocate throw { qW }
  qB qK q8-wbytes    allocate throw { qX }
  qB qM * 4 *        allocate throw { qY }
  qW qM qK q8-wbytes 0 fill
  qX qB qK q8-wbytes 0 fill
  qY qB qM * 4 * 0 fill
  qW qX qY qB qM qK pool-gemm-q8_0
  qreps 0 ?do qW qX qY qB qM qK pool-gemm-q8_0 loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qW qX qY qB qM qK pool-gemm-q8_0 loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qW free throw qX free throw qY free throw ;

\ --- Q8_0 GEMV (pooled, B=1) ------------------------------------------------
: bench-q8-gemv ( M K reps -- us ) { qM qK qreps }
  qM qK q8-wbytes allocate throw { qW }
  qK 32 / 34 *    allocate throw { qX }
  qM 4 *          allocate throw { qY }
  qW qM qK q8-wbytes 0 fill  qX qK 32 / 34 * 0 fill  qY qM 4 * 0 fill
  qW qX qY qM qK pool-gemv-q8_0
  qreps 0 ?do qW qX qY qM qK pool-gemv-q8_0 loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qW qX qY qM qK pool-gemv-q8_0 loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qW free throw qX free throw qY free throw ;

\ --- BF16 GEMM (pooled) -----------------------------------------------------
: bench-bf16-gemm ( M K B reps -- us ) { qM qK qB qreps }
  qM qK 2 * * allocate throw { qW }
  qB qK * 4 * allocate throw { qX }
  qB qM * 4 * allocate throw { qY }
  qW qM qK 2 * * 0 fill  qX qB qK * 4 * 0 fill  qY qB qM * 4 * 0 fill
  qW qX qY qB qM qK pool-gemm-bf16
  qreps 0 ?do qW qX qY qB qM qK pool-gemm-bf16 loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qW qX qY qB qM qK pool-gemm-bf16 loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qW free throw qX free throw qY free throw ;

\ --- activation quantization ------------------------------------------------
: bench-quant ( K B reps -- us ) { qK qB qreps }
  qB qK * 4 *     allocate throw { qX }
  qB qK q8-wbytes allocate throw { qXq }
  qX qB qK * 4 * 0 fill  qXq qB qK q8-wbytes 0 fill
  qX qXq qB qK op-quant-q8_0-batch
  qreps 0 ?do qX qXq qB qK op-quant-q8_0-batch loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qX qXq qB qK op-quant-q8_0-batch loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qX free throw qXq free throw ;

\ --- BF16 activation preparation --------------------------------------------
: bench-bf16-prep ( K B reps -- us ) { qK qB qreps }
  qB qK * 4 * allocate throw { qX }
  qB qK * 4 * allocate throw { qS }
  qX qB qK * 4 * 0 fill  qS qB qK * 4 * 0 fill
  qX qS qB qK op-bf16-prepare-batch drop
  qreps 0 ?do qX qS qB qK op-bf16-prepare-batch drop loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qX qS qB qK op-bf16-prepare-batch drop loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qX free throw qS free throw ;

\ --- elementwise / normalization --------------------------------------------
: bench-rmsnorm ( n B reps -- us ) { qn qB qreps }
  qn 4 * qB * allocate throw { qa }
  qn 4 *      allocate throw { qw }
  qn 4 * qB * allocate throw { qc }
  qa qn 4 * qB * 0 fill  qw qn 4 * 0 fill  qc qn 4 * qB * 0 fill
  qa qw qc qn 1e-6 op-rmsnorm
  qreps 0 ?do qB 0 ?do qa qw qc qn 1e-6 op-rmsnorm loop loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qB 0 ?do qa qw qc qn 1e-6 op-rmsnorm loop loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qa free throw qw free throw qc free throw ;

: bench-silu-mul ( n B reps -- us ) { qn qB qreps }
  qn 4 * qB * allocate throw { qa }
  qn 4 * qB * allocate throw { qw }
  qn 4 * qB * allocate throw { qc }
  qa qn 4 * qB * 0 fill  qw qn 4 * qB * 0 fill  qc qn 4 * qB * 0 fill
  qa qw qc qn op-silu-mul
  qreps 0 ?do qB 0 ?do qa qw qc qn op-silu-mul loop loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qB 0 ?do qa qw qc qn op-silu-mul loop loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qa free throw qw free throw qc free throw ;

: bench-vecadd ( n B reps -- us ) { qn qB qreps }
  qn 4 * qB * allocate throw { qa }
  qn 4 * qB * allocate throw { qw }
  qn 4 * qB * allocate throw { qc }
  qa qn 4 * qB * 0 fill  qw qn 4 * qB * 0 fill  qc qn 4 * qB * 0 fill
  qa qw qc qn vec-add-f32
  qreps 0 ?do qB 0 ?do qa qw qc qn vec-add-f32 loop loop
  3 0 ?do
    now-us { t0 }
    qreps 0 ?do qB 0 ?do qa qw qc qn vec-add-f32 loop loop
    now-us t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qa free throw qw free throw qc free throw ;

\ ---------------------------------------------------------------------------
: main ( -- )
  ." COST_BEGIN nw=" NWORK . ."  B=" B8 . cr flushout
  NWORK forthbrain-parallel-on

  17408 5120  B8 3 bench-q8-gemm ." COST q8_gemm M=17408 K=5120 B=8 us=" . cr flushout
  5120  17408 B8 3 bench-q8-gemm ." COST q8_gemm M=5120 K=17408 B=8 us=" . cr flushout
  10240 5120  B8 3 bench-q8-gemm ." COST q8_gemm M=10240 K=5120 B=8 us=" . cr flushout
  6144  5120  B8 3 bench-q8-gemm ." COST q8_gemm M=6144 K=5120 B=8 us=" . cr flushout
  5120  6144  B8 3 bench-q8-gemm ." COST q8_gemm M=5120 K=6144 B=8 us=" . cr flushout
  48    5120  B8 3 bench-q8-gemm ." COST q8_gemm M=48 K=5120 B=8 us=" . cr flushout

  17408 5120  3 bench-q8-gemv ." COST q8_gemv M=17408 K=5120 B=1 us=" . cr flushout
  5120  17408 3 bench-q8-gemv ." COST q8_gemv M=5120 K=17408 B=1 us=" . cr flushout
  10240 5120  3 bench-q8-gemv ." COST q8_gemv M=10240 K=5120 B=1 us=" . cr flushout
  5120  6144  3 bench-q8-gemv ." COST q8_gemv M=5120 K=6144 B=1 us=" . cr flushout

  12288 5120  B8 3 bench-bf16-gemm ." COST bf16_gemm_inc M=12288 K=5120 B=8 us=" . cr flushout
  1024  5120  B8 3 bench-bf16-gemm ." COST bf16_gemm_inc M=1024 K=5120 B=8 us=" . cr flushout

  NWORK forthbrain-parallel-r002-gemm
  12288 5120  B8 3 bench-bf16-gemm ." COST bf16_gemm_r002 M=12288 K=5120 B=8 us=" . cr flushout
  1024  5120  B8 3 bench-bf16-gemm ." COST bf16_gemm_r002 M=1024 K=5120 B=8 us=" . cr flushout
  NWORK forthbrain-parallel-on

  5120  B8 5 bench-quant     ." COST quant_q8 K=5120 B=8 us=" . cr flushout
  6144  B8 5 bench-quant     ." COST quant_q8 K=6144 B=8 us=" . cr flushout
  17408 B8 5 bench-quant     ." COST quant_q8 K=17408 B=8 us=" . cr flushout
  5120  B8 5 bench-bf16-prep ." COST bf16_prep K=5120 B=8 us=" . cr flushout

  5120  B8 5 bench-rmsnorm  ." COST rmsnorm n=5120 B=8 us=" . cr flushout
  256   B8 5 bench-rmsnorm  ." COST rmsnorm n=256 B=8 us=" . cr flushout
  128   B8 5 bench-rmsnorm  ." COST rmsnorm n=128 B=8 us=" . cr flushout
  17408 B8 5 bench-silu-mul ." COST silu_mul n=17408 B=8 us=" . cr flushout
  5120  B8 5 bench-vecadd   ." COST vec_add n=5120 B=8 us=" . cr flushout

  3584 1024 B8 5 bench-q8-gemm ." COST q8_gemm M=3584 K=1024 B=8 us=" . cr flushout
  1024 3584 B8 5 bench-q8-gemm ." COST q8_gemm M=1024 K=3584 B=8 us=" . cr flushout
  6144 1024 B8 5 bench-q8-gemm ." COST q8_gemm M=6144 K=1024 B=8 us=" . cr flushout
  2048 1024 B8 5 bench-q8-gemm ." COST q8_gemm M=2048 K=1024 B=8 us=" . cr flushout
  1024 2048 B8 5 bench-q8-gemm ." COST q8_gemm M=1024 K=2048 B=8 us=" . cr flushout
  3584 1024 5 bench-q8-gemv    ." COST q8_gemv M=3584 K=1024 B=1 us=" . cr flushout
  4096 1024 B8 5 bench-bf16-gemm ." COST bf16_gemm_inc M=4096 K=1024 B=8 us=" . cr flushout
  NWORK forthbrain-parallel-r002-gemm
  4096 1024 B8 5 bench-bf16-gemm ." COST bf16_gemm_r002 M=4096 K=1024 B=8 us=" . cr flushout
  NWORK forthbrain-parallel-on
  1024 B8 5 bench-rmsnorm  ." COST rmsnorm n=1024 B=8 us=" . cr flushout
  3584 B8 5 bench-silu-mul ." COST silu_mul n=3584 B=8 us=" . cr flushout
  1024 B8 5 bench-vecadd   ." COST vec_add n=1024 B=8 us=" . cr flushout

  forthbrain-parallel-off
  ." COST_END" cr flushout ;
main
bye
