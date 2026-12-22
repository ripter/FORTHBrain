\ R003.F.4C.3 — fixture-driven strict RMSNorm comparison (GPU vs incumbent CPU).
\
\ Works for both production kernels:
\   R4C3_PIPELINE=rmsnorm_f32_exact       (rows x cols, 256 threads/row)
\   R4C3_PIPELINE=rmsnorm_head_f32_exact  (rows x cols, 128 threads/TG, 4 rows/TG)
\
\ Fixture (little-endian):
\   offset 0  u32 magic = $334e4d52 ("RMN3")
\   offset 4  u32 rows
\   offset 8  u32 cols
\   offset 12 u32 flags (unused)
\   offset 16 u64 eps (IEEE-754 binary64 bits, exact widening of the f32 model eps)
\   offset 24 u64 pad (must be 0)
\   offset 32 u32 x[rows*cols]
\   offset 32+rows*cols*4  u32 w[cols]
\
\ Results (little-endian):
\   same 32-byte header, then y_gpu[rows*cols], y_cpu[rows*cols], y_neon[rows*cols]
\
\ Environment:
\   R4C3_FIXTURE   input fixture (required)
\   R4C3_RESULTS   output results (default build/tmp/r003f4c3/rmsnorm-results.bin)
\   R4C3_SHADER    shader source (default this experiment's merged kernels.metal)
\   R4C3_PIPELINE  kernel entry (default rmsnorm_f32_exact)
\
\ Run from repository root:
\   MTL_DEBUG_LAYER=1 FORTHBRAIN_LIBDIR=build \
\     R4C3_FIXTURE=... ~/local/gforth-1.0.2/bin/gforth-fast \
\     experiments/r003f4c3-metal-deltanet-integration/forth/qualify-rmsnorm-fixture.fs

require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require ../../../src/elementwise-native.fs
require ../../../src/kernel-contract.fs
require metal.fs

0 Value dev  0 Value que  0 Value lib  0 Value src-z
0 Value p-kernel  0 Value b-x  0 Value b-w  0 Value b-y

Create rparams 16 allot
Create rhandles 3 cells allot
Create roffsets 3 cells allot
Create f64tmp 8 allot
FVariable eps-fv

: env-or ( ca cu da du -- addr u )
  { ca cu da du | a u }
  ca cu getenv to u to a
  u 0= if da du else a u then ;

: f32-nan? ( u -- flag )
  $7fffffff and $7f800000 > ;

: nan-eq ( a b -- flag )
  2dup = if 2drop true exit then
  f32-nan? swap f32-nan? and ;

: diff-u32 ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do
    a i 4 * + l@ b i 4 * + l@ nan-eq 0= if nd 1+ to nd then
  loop nd ;

: diff-u32-strict ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do
    a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then
  loop nd ;

: run-fixture ( -- )
  { | d0 fd0 fix fix-a fix-u n-bytes fd res-a res-u xbytes wbytes ovb
      x-a w-a gpu-a cpu-a neon-a nrows ncols nelem
      dgc dgn dcn dgcn first-i first-x first-w first-cpu first-gpu
      eps64 tpg grid pipe-a pipe-u is-head? }
  depth to d0 fdepth to fd0
  0 to dgc  0 to dgn  0 to dcn  0 to dgcn
  -1 to first-i  0 to first-x  0 to first-w  0 to first-cpu  0 to first-gpu

  s" R4C3_FIXTURE" getenv dup 0= if drop
    s" R4C3_FIXTURE not set" type cr 2 (bye) then
  2dup to fix-u to fix-a  2drop
  fix-a fix-u slurp-file to n-bytes to fix
  n-bytes 32 < if s" fixture too short" type cr 2 (bye) then
  fix l@ $334e4d52 <> if s" fixture magic mismatch" type cr 2 (bye) then
  fix 4 +  l@ to nrows
  fix 8 +  l@ to ncols
  fix 16 + @ to eps64
  fix 24 + @ 0 <> if s" fixture pad nonzero" type cr 2 (bye) then
  nrows 0<= ncols 0<= or if s" invalid dims" type cr 2 (bye) then
  nrows ncols * to nelem
  nelem 4 * to xbytes
  ncols 4 * to wbytes
  xbytes wbytes max to ovb
  fix 32 + to x-a
  fix 32 + xbytes + to w-a

  s" R4C3_PIPELINE" s" rmsnorm_f32_exact" env-or to pipe-u to pipe-a
  pipe-a pipe-u s" rmsnorm_head_f32_exact" str= to is-head?

  xbytes allocate throw to gpu-a
  xbytes allocate throw to cpu-a
  xbytes allocate throw to neon-a

  \ incumbent CPU references: binary64 L-to-R rms-norm-f32 and NEON
  eps64 f64tmp ! f64tmp df@ eps-fv f!
  nrows 0 ?do
    x-a i ncols * 4 * +  w-a  cpu-a  i ncols * 4 * +  ncols  eps-fv f@  rms-norm-f32
    x-a i ncols * 4 * +  w-a  neon-a i ncols * 4 * +  ncols  eps-fv f@  rms-norm-f32-forth-neon
  loop

  \ GPU kernel via strict Metal bridge
  metal-open to que to dev
  s" R4C3_SHADER"
  s" experiments/r003f4c3-metal-deltanet-integration/metal/kernels.metal"
  env-or load-shader to src-z
  dev src-z 0 metal-library to lib
  src-z free throw
  dev lib pipe-a pipe-u >z metal-pipeline to p-kernel

  dev xbytes metal-buffer to b-x
  dev wbytes metal-buffer to b-w
  dev ovb metal-buffer to b-y
  x-a b-x fbm-buffer-contents xbytes move
  w-a b-w fbm-buffer-contents wbytes move

  b-x rhandles 0 cells + !
  b-w rhandles 1 cells + !
  b-y rhandles 2 cells + !
  0 roffsets 0 cells + !
  0 roffsets 1 cells + !
  0 roffsets 2 cells + !
  nrows rparams l!
  ncols rparams 4 + l!
  eps64 rparams 8 + !
  is-head? if
    128 to tpg
    nrows 3 + 4 / 128 * to grid
  else
    256 to tpg
    nrows 256 * to grid
  then
  que p-kernel rhandles roffsets 3 rparams 16
    grid 1 1 tpg 1 1 metal-dispatch-offsets
  b-y fbm-buffer-contents gpu-a xbytes move

  gpu-a cpu-a nelem diff-u32-strict to dgc
  gpu-a neon-a nelem diff-u32-strict to dgn
  cpu-a neon-a nelem diff-u32-strict to dcn
  gpu-a cpu-a nelem diff-u32 to dgcn
  nelem 0 ?do
    gpu-a i 4 * + l@ $ffffffff and
    cpu-a i 4 * + l@ $ffffffff and <> if
      first-i 0< if
        i to first-i
        cpu-a i 4 * + l@ $ffffffff and to first-cpu
        gpu-a i 4 * + l@ $ffffffff and to first-gpu
        x-a i 4 * + l@ $ffffffff and to first-x
        w-a i ncols mod 4 * + l@ $ffffffff and to first-w
      then
    then
  loop

  s" R4C3_RESULTS" s" build/tmp/r003f4c3/rmsnorm-results.bin" env-or to res-u to res-a
  res-a res-u w/o create-file throw to fd
  fix 32 fd write-file throw
  gpu-a xbytes fd write-file throw
  cpu-a xbytes fd write-file throw
  neon-a xbytes fd write-file throw
  fd close-file throw

  ." SUMMARY rows=" nrows . ." cols=" ncols .
  ." pipeline=" pipe-a pipe-u type space
  ." eps_hi=" eps64 32 rshift $ffffffff and . ." eps_lo=" eps64 $ffffffff and .
  ." diffs_gpu_cpu=" dgc . ." diffs_gpu_neon=" dgn .
  ." diffs_cpu_neon=" dcn . ." diffs_gpu_cpu_nan_eq=" dgcn .
  ." first_i=" first-i . ." first_x=" first-x . ." first_w=" first-w .
  ." first_cpu=" first-cpu . ." first_gpu=" first-gpu . cr

  gpu-a free throw cpu-a free throw neon-a free throw
  b-x fbm-buffer-release b-w fbm-buffer-release b-y fbm-buffer-release
  p-kernel fbm-release lib fbm-release dev que metal-close
  ." LIVE live_bufs=" fbm-live-buffer-count . ." live_grps=" fbm-live-group-count .
  ." depth=" depth d0 - . ." fdepth=" fdepth fd0 - . cr
  fix free throw ;

run-fixture bye
