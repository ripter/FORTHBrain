\ FORTHBrain 009I.6 — Alternating Clean-Host Operation Benchmarks
\
\ Benchmarks incumbent portable vs native serial vs native pooled (nw=8, nw=10)
\ across representative 0.8B and 27B dimensions with alternating execution order.

require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require ../../../src/parallel-gemv-q4_0-q8_0.fs
require ../../../src/elementwise-native.fs

: flushout ( -- ) outfile-id flush-file drop ;

139264 constant MAXN
MAXN 4 * allocate throw constant b-a
MAXN 4 * allocate throw constant b-b
MAXN 4 * allocate throw constant b-dst

: init-bufs ( -- )
  MAXN 0 ?do
    i 31 mod 15 - s>f 0.125e f* b-a i 4 * + sf!
    i 29 mod 14 - s>f 0.125e f* b-b i 4 * + sf!
  loop ;
init-bufs

: time-op3 ( xt n iters -- us )
  { xt n iters | t0 }
  b-a b-b b-dst n xt execute
  utime drop to t0
  iters 0 ?do
    b-a b-b b-dst n xt execute
  loop
  utime drop t0 - ;

: time-rms ( xt n iters -- us )
  { xt n iters | t0 }
  b-a b-b b-dst n 1e-6 xt execute
  utime drop to t0
  iters 0 ?do
    b-a b-b b-dst n 1e-6 xt execute
  loop
  utime drop t0 - ;

Variable b-inc  Variable b-ser  Variable b-pool

: bench-rms-pair ( n iters -- )
  { n iters }
  7 0 ?do
    i 1 and 0= if
      ['] rms-norm-f32 n iters time-rms b-inc !
      ['] rms-norm-f32-forth-neon n iters time-rms b-ser !
    else
      ['] rms-norm-f32-forth-neon n iters time-rms b-ser !
      ['] rms-norm-f32 n iters time-rms b-inc !
    then
    ." OBENCH op=rmsnorm n=" n . ."  iters=" iters . ."  rep=" i .
    ."  cand_us=" b-ser @ . ."  inc_us=" b-inc @ . cr flushout
  loop ;

: bench-3mode ( op-a op-u xt-inc xt-ser xt-pool n iters nw -- )
  { oa ou xi xs xp n iters nw }
  pool-active @ if pool-destroy then
  nw 1 > if 30000 pool-set-spin nw pool-init then
  7 0 ?do
    i 3 mod case
      0 of
        xi n iters time-op3 b-inc !
        xs n iters time-op3 b-ser !
        xp n iters time-op3 b-pool !
      endof
      1 of
        xs n iters time-op3 b-ser !
        xp n iters time-op3 b-pool !
        xi n iters time-op3 b-inc !
      endof
      2 of
        xp n iters time-op3 b-pool !
        xi n iters time-op3 b-inc !
        xs n iters time-op3 b-ser !
      endof
    endcase
    ." OBENCH3 op=" oa ou type ."  n=" n . ."  iters=" iters . ."  nw=" nw . ."  rep=" i .
    ."  pool_us=" b-pool @ . ."  ser_us=" b-ser @ . ."  inc_us=" b-inc @ . cr flushout
  loop
  pool-active @ if pool-destroy then ;

\ 1. RMSNorm across 0.8B and 27B dimensions
128  2000 bench-rms-pair
256  2000 bench-rms-pair
1024 1000 bench-rms-pair
5120  200 bench-rms-pair

\ 2. SiLU-mul across single-token, per-layer, and batched B=8 contiguous dimensions
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul    256    2000  8 bench-3mode
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul   1024    1000  8 bench-3mode
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul   2048     500  8 bench-3mode
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul   2816     500  8 bench-3mode
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul   6144     200 10 bench-3mode
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul  17408     100 10 bench-3mode
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul  22528     100  8 bench-3mode
s" silu_mul" ' silu-mul-f32 ' silu-mul-f32-forth-neon ' pool-silu-mul 139264      20 10 bench-3mode

\ 3. Sigmoid-mul across 0.8B and 27B dimensions
s" sigmoid_mul" ' sigmoid-mul-f32 ' sigmoid-mul-f32-forth-neon ' pool-sigmoid-mul  2048 500  8 bench-3mode
s" sigmoid_mul" ' sigmoid-mul-f32 ' sigmoid-mul-f32-forth-neon ' pool-sigmoid-mul  6144 200 10 bench-3mode

\ 4. Vec-add across single-token and batched B=8 contiguous dimensions
s" vec_add" ' vec-add-f32 ' vec-add-f32-forth-neon ' pool-vec-add  1024 1000  8 bench-3mode
s" vec_add" ' vec-add-f32 ' vec-add-f32-forth-neon ' pool-vec-add  5120  500 10 bench-3mode
s" vec_add" ' vec-add-f32 ' vec-add-f32-forth-neon ' pool-vec-add  8192  500  8 bench-3mode
s" vec_add" ' vec-add-f32 ' vec-add-f32-forth-neon ' pool-vec-add 40960  100 10 bench-3mode
s" vec_add" ' vec-add-f32 ' vec-add-f32-forth-neon ' pool-vec-add 40960  100  8 bench-3mode

." OBENCH_DONE" cr bye
