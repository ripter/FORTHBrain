\ FORTHBrain 009I.6 — Durable Native Elementwise & Normalization Contract Test
\
\ Verifies numerical equivalence (0 differing bytes), ABI/stack balance,
\ independent 6-buffer guard regions (pre/post on all 3 buffers), odd lengths,
\ zero/negative lengths, unaligned offsets, aliasing, adversarial binary64
\ fixtures, and negative self-tests (TEST_INJECT=1..7) for:
\   - op-rmsnorm (`rms-norm-f32-forth-neon`)
\   - op-silu-mul (`silu-mul-f32-forth-neon`, `pool-silu-mul`)
\   - op-sigmoid-mul (`sigmoid-mul-f32-forth-neon`, `pool-sigmoid-mul`)
\   - op-vec-add (`vec-add-f32-forth-neon`, `pool-vec-add`)

require ../forthbrain.fs
require ../src/nn-ops.fs
backend-ensure-default

64 constant GUARD_SZ
$A5 constant GUARD_BYTE

Variable ec-fails 0 ec-fails !
Variable ec-inject 0 ec-inject !
Variable ec-armed 0 ec-armed !

: init-inject ( -- )
  s" TEST_INJECT" getenv dup 0= if 2drop exit then
  0 0 2swap >number nip 0= if
    d>s dup ec-inject ! 0<> if 1 ec-armed ! then
  else 2drop then ;
init-inject

: check ( flag a u -- )
  rot 0= if type ."  FAIL" cr 1 ec-fails +! else 2drop then ;
: fill-guard ( a n -- ) GUARD_BYTE fill ;
: check-guard ( a n -- bad )
  { a n } 0 { b } n 0 ?do a i + c@ GUARD_BYTE <> if b 1+ to b then loop b ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d } n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

Variable ec-rng $5A17C391 ec-rng !
: next-u32 ( -- u )
  ec-rng @ 13 lshift ec-rng @ xor dup 7 rshift xor dup 17 lshift xor
  dup ec-rng ! $9E3779B9 xor ;

: fill-mix ( a n -- )
  { a n } n 0 ?do next-u32 4096 mod 2048 - s>f 0.015625e f* a i 4 * + sf! loop ;

: check-contract-reg ( -- )
  s" rmsnorm.f32"    backend-has-op? s" rmsnorm.f32 registered" check
  s" silu_mul.f32"   backend-has-op? s" silu_mul.f32 registered" check
  s" sigmoid_mul.f32" backend-has-op? s" sigmoid_mul.f32 registered" check
  s" vecadd.f32"     backend-has-op? s" vecadd.f32 registered" check
  forthbrain-use-native
  action-of op-rmsnorm ['] rms-norm-f32 = s" incumbent rmsnorm default" check
  forthbrain-elem-on
  action-of op-rmsnorm     ['] rms-norm-f32-forth-neon     = s" native rmsnorm bound" check
  action-of op-silu-mul    ['] silu-mul-f32-forth-neon     = s" native silu serial bound" check
  action-of op-sigmoid-mul ['] sigmoid-mul-f32-forth-neon  = s" native sigmul serial bound" check
  action-of op-vec-add     ['] vec-add-f32-forth-neon      = s" native vecadd serial bound" check
  4 forthbrain-parallel-on forthbrain-elem-on
  action-of op-silu-mul    ['] pool-silu-mul               = s" pooled silu bound" check
  action-of op-sigmoid-mul ['] pool-sigmoid-mul            = s" pooled sigmul bound" check
  pool-destroy
  forthbrain-elem-off
  action-of op-rmsnorm     ['] rms-norm-f32                = s" elem-off rmsnorm restored" check
  action-of op-silu-mul    ['] silu-mul-f32                = s" elem-off silu restored" check
  action-of op-sigmoid-mul ['] sigmoid-mul-f32             = s" elem-off sigmul restored" check
  action-of op-vec-add     ['] vec-add-f32                 = s" elem-off vecadd restored" check ;

: run-tri-case ( op kind n off mode -- )
  \ op: 0=rms 1=silu-ser 2=silu-pool 3=sig-ser 4=sig-pool 5=add-ser
  \ mode: 0=disjoint 1=dst==a 2=dst==b
  { op n off mode | bbytes araw braw draw a b d ref db d0 fd0 }
  n 1 max 4 * { pbytes }
  pbytes off + GUARD_SZ 2 * + { abytes }
  abytes allocate throw to araw
  abytes allocate throw to braw
  abytes allocate throw to draw
  pbytes allocate throw to ref

  araw abytes fill-guard
  braw abytes fill-guard
  draw abytes fill-guard
  araw GUARD_SZ + off + to a
  braw GUARD_SZ + off + to b
  mode case
    0 of draw GUARD_SZ + off + to d endof
    1 of a to d endof
    2 of b to d endof
  endcase

  n 0> if
    a n fill-mix
    b n fill-mix
    ref pbytes $55 fill
  then

  n 0> if
    op case
      0 of a b ref n 1e-6 rms-norm-f32 endof
      1 of a b ref n silu-mul-f32 endof
      2 of a b ref n silu-mul-f32 endof
      3 of a b ref n sigmoid-mul-f32 endof
      4 of a b ref n sigmoid-mul-f32 endof
      5 of a b ref n vec-add-f32 endof
    endcase
  then

  depth to d0  fdepth to fd0
  op case
    0 of a b d n 1e-6 rms-norm-f32-forth-neon endof
    1 of a b d n silu-mul-f32-forth-neon endof
    2 of a b d n pool-silu-mul endof
    3 of a b d n sigmoid-mul-f32-forth-neon endof
    4 of a b d n pool-sigmoid-mul endof
    5 of a b d n vec-add-f32-forth-neon endof
  endcase
  depth d0 = fdepth fd0 = and s" stack balanced" check

  \ Fault injection only for first valid disjoint test when armed
  ec-armed @ 0<> mode 0= and n 0> and off 0= and if
    0 ec-armed !
    ec-inject @ case
      1 of $11 araw c! endof
      2 of $11 araw GUARD_SZ + pbytes + c! endof
      3 of $11 braw c! endof
      4 of $11 braw GUARD_SZ + pbytes + c! endof
      5 of $11 draw c! endof
      6 of $11 draw GUARD_SZ + pbytes + c! endof
      7 of d sf@ 1e f+ d sf! endof
    endcase
  then

  araw GUARD_SZ check-guard 0= s" a-pre guard" check
  araw GUARD_SZ + off + pbytes + GUARD_SZ check-guard 0= s" a-post guard" check
  braw GUARD_SZ check-guard 0= s" b-pre guard" check
  braw GUARD_SZ + off + pbytes + GUARD_SZ check-guard 0= s" b-post guard" check
  draw GUARD_SZ check-guard 0= s" d-pre guard" check
  draw GUARD_SZ + off + pbytes + GUARD_SZ check-guard 0= s" d-post guard" check

  n 0> if
    ref d pbytes bytes-diff to db
    db 0= s" 0-byte output parity" check
  then

  araw free throw braw free throw draw free throw ref free throw ;

: test-dimensions-and-variants ( -- )
  4 forthbrain-parallel-on
  \ Zero & negative n safety
  6 0 do
    i -1 0 0 run-tri-case
    i  0 0 0 run-tri-case
  loop
  \ Odd, SIMD, unaligned, aliasing, and model sizes
  6 0 do
    i { op }
    op   1  0 0 run-tri-case
    op   7  0 0 run-tri-case
    op   9  4 0 run-tri-case
    op  17  8 1 run-tri-case
    op  31 12 2 run-tri-case
    op 128  0 0 run-tri-case
    op 576  0 0 run-tri-case
    op 1024 0 0 run-tri-case
    op 2816 0 0 run-tri-case
    op 5120 0 0 run-tri-case
  loop
  pool-destroy ;

: test-adversarial-and-edges ( -- )
  16 { n }
  n 4 * allocate throw { A }
  n 4 * allocate throw { B }
  n 4 * allocate throw { D }
  n 4 * allocate throw { R }

  \ Binary64-accumulator RMSNorm test with x[i]=1e20 (x^2=1e40 overflows f32)
  n 0 ?do 1e20 A i 4 * + sf! 1e B i 4 * + sf! loop
  A B R n 1e-6 rms-norm-f32
  A B D n 1e-6 rms-norm-f32-forth-neon
  R D n 4 * bytes-diff 0= s" adv 1e20 rmsnorm parity" check

  \ Edges on silu_mul & sigmoid_mul (+-0, subnormal, +-100, +-709.78, +Inf, -Inf, qNaN)
  0.0e0      A 0  4 * + sf!  -0.0e0     A 1  4 * + sf!
  1e-40      A 2  4 * + sf!  -1e-40     A 3  4 * + sf!
  -88.7e0    A 4  4 * + sf!   88.7e0    A 5  4 * + sf!
  -100.0e0   A 6  4 * + sf!   100.0e0   A 7  4 * + sf!
  -709.78e0  A 8  4 * + sf!   709.78e0  A 9  4 * + sf!
  1e0 0e0 f/ A 10 4 * + sf!  -1e0 0e0 f/ A 11 4 * + sf!
  0e0 0e0 f/ A 12 4 * + sf!   1e-38     A 13 4 * + sf!
  -1e-38     A 14 4 * + sf!   0.5e0     A 15 4 * + sf!
  n 0 ?do 1.25e0 B i 4 * + sf! loop

  A B R n silu-mul-f32
  A B D n silu-mul-f32-forth-neon
  R D n 4 * bytes-diff 0= s" silu extreme edges parity" check

  A B R n sigmoid-mul-f32
  A B D n sigmoid-mul-f32-forth-neon
  R D n 4 * bytes-diff 0= s" sigmoid extreme edges parity" check

  A B R n vec-add-f32
  A B D n vec-add-f32-forth-neon
  R D n 4 * bytes-diff 0= s" vecadd extreme edges parity" check

  A free throw B free throw D free throw R free throw ;

check-contract-reg
test-dimensions-and-variants
test-adversarial-and-edges

: finish-contract-tests ( -- )
  depth 0= fdepth 0= and s" top-level stack balanced" check
  ec-fails @ 0= if
    ." ELEM_CONTRACT_009I6_PASS" cr bye
  else
    ." ELEM_CONTRACT_009I6_FAIL fails=" ec-fails @ . cr 1 (bye)
  then ;
finish-contract-tests
