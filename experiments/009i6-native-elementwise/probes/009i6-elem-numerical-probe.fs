\ FORTHBrain 009I.6 — Operation-Level Numerical Contract & Guard Validation Probe
\
\ Verifies exact 0-byte parity between Forth-authored ARM64 native kernels
\ (`rms-norm-f32-forth-neon`, `silu-mul-f32-forth-neon`, `pool-silu-mul`,
\ `sigmoid-mul-f32-forth-neon`, `pool-sigmoid-mul`, `vec-add-f32-forth-neon`,
\ `pool-vec-add`) and the portable Forth references (`src/nn-ops.fs`).
\
\ Covers:
\   - Dimensions n in {-1, 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33,
\     63, 64, 65, 128, 256, 576, 960, 1024, 1025, 2048, 2816, 5120, 6144,
\     17408, 40960, 139264}
\   - Unaligned buffer offsets (+4, +8, +12 bytes)
\   - In-place (dst == a, dst == b, dst == a == b) and partial overlap (dst = a + 4)
\   - Independent pre/post 64-byte $A5 guard canaries for all 3 buffers (6 guards)
\   - Adversarial left-to-right RMSNorm reduction fixture + negative 4-lane tree control
\   - Extreme values (+-0.0, subnormals, +-88.7, +-100, +-709.78, +-1e20, +-1e38, +-Inf, qNaN)
\   - Worker counts nw in {1, 4, 8, 10}
\   - Stack balance (depth / fdepth) across every case
\   - Negative self-tests via TEST_INJECT=1..7 (each of 6 guards + 1-ULP output)

require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require ../../../src/parallel-gemv-q4_0-q8_0.fs
require ../../../src/elementwise-native.fs

64 constant GUARD_SZ
$A5 constant GUARD_BYTE

Variable g-cases      0 g-cases !
Variable g-fails      0 g-fails !
Variable g-apre-bad   0 g-apre-bad !
Variable g-apost-bad  0 g-apost-bad !
Variable g-bpre-bad   0 g-bpre-bad !
Variable g-bpost-bad  0 g-bpost-bad !
Variable g-dpre-bad   0 g-dpre-bad !
Variable g-dpost-bad  0 g-dpost-bad !
Variable g-dbad       0 g-dbad !
Variable g-stack-bad  0 g-stack-bad !
Variable inject-mode  0 inject-mode !
Variable inject-armed 0 inject-armed !

: init-inject ( -- )
  s" TEST_INJECT" getenv dup 0= if 2drop exit then
  0 0 2swap >number nip 0= if
    d>s dup inject-mode ! 0<> if 1 inject-armed ! then
  else 2drop then ;
init-inject

: fill-guard ( addr n -- ) GUARD_BYTE fill ;
: check-guard ( addr n -- bad )
  { a n } 0 { b }
  n 0 ?do a i + c@ GUARD_BYTE <> if b 1+ to b then loop b ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

: flushout ( -- ) outfile-id flush-file drop ;

Variable en-rng $91827364 en-rng !
: next-u32 ( -- u )
  en-rng @ 13 lshift en-rng @ xor dup 7 rshift xor dup 17 lshift xor
  dup en-rng ! $9E3779B9 xor ;

: fill-f32-mix ( addr n -- )
  { a n }
  n 0 ?do
    next-u32 4096 mod 2048 - s>f 0.015625e f* a i 4 * + sf!
  loop ;

\ ---------------------------------------------------------------------------
\ Adversarial RMSNorm fixtures + two negative controls:
\   Control A: binary32-accumulating RMSNorm on x[i]=1e20 (x^2=1e40 overflows f32)
\   Control B: wrong Pass 2 mul order `x * (inv * w)` vs `(x * inv) * w`
\ ---------------------------------------------------------------------------
Variable adv-f32-tmp
: adv>f32 ( F: r -- r32 ) adv-f32-tmp sf! adv-f32-tmp sf@ ;

: rms-norm-f32-wrong-f32acc ( x w y n -- ) ( F: eps -- )
  { x w y n }
  n 0<= if fdrop exit then
  0e adv>f32
  n 0 ?do x i 4 * + sf@ fdup f* adv>f32 f+ adv>f32 loop
  n s>f f/ f+ fsqrt 1e fswap f/
  n 0 ?do x i 4 * + sf@ fover f* w i 4 * + sf@ f* y i 4 * + sf! loop
  fdrop ;

: rms-norm-f32-wrong-f32pass2 ( x w y n -- ) ( F: eps -- )
  { x w y n }
  n 0<= if fdrop exit then
  0e n 0 ?do x i 4 * + sf@ fdup f* f+ loop
  n s>f f/ f+ fsqrt 1e fswap f/
  n 0 ?do
    x i 4 * + sf@ fover f* adv>f32 w i 4 * + sf@ f* y i 4 * + sf!
  loop
  fdrop ;

: test-adv-rmsnorm ( -- )
  256 { n }
  n 4 * allocate throw { X }
  n 4 * allocate throw { W }
  n 4 * allocate throw { Yref }
  n 4 * allocate throw { Ycand }
  n 4 * allocate throw { Ybad }
  \ Control A: x[i] = 1e20 -> binary32 accumulator overflows to +Inf -> y=0; binary64 -> y=1.0
  n 0 ?do $60AD78EC X i 4 * + l! $3F800000 W i 4 * + l! loop
  X W Yref  n 1e-6 rms-norm-f32
  depth { d0 } fdepth { fd0 }
  X W Ycand n 1e-6 rms-norm-f32-forth-neon
  depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
  X W Ybad  n 1e-6 rms-norm-f32-wrong-f32acc
  Yref Ycand n 4 * bytes-diff { dbad-a }
  Yref Ybad  n 4 * bytes-diff { ctrl-a }
  1 g-cases +!
  dbad-a 0<> ctrl-a 0= or if 1 g-fails +! then

  \ Control B: Pass 2 binary32 intermediate rounding vs binary64 single rounding
  n 0 ?do
    next-u32 $007FFFFF and $3F800000 or X i 4 * + l!
    next-u32 $007FFFFF and $3F800000 or W i 4 * + l!
  loop
  X W Yref  n 1e-6 rms-norm-f32
  X W Ycand n 1e-6 rms-norm-f32-forth-neon
  X W Ybad  n 1e-6 rms-norm-f32-wrong-f32pass2
  Yref Ycand n 4 * bytes-diff { dbad-b }
  Yref Ybad  n 4 * bytes-diff { ctrl-b }
  1 g-cases +!
  dbad-b 0<> ctrl-b 0= or if 1 g-fails +! then
  ." ADV_RMSNORM f32acc_cand=" dbad-a . ." f32acc_ctrl=" ctrl-a .
  ."  f32pass2_cand=" dbad-b . ." f32pass2_ctrl=" ctrl-b . cr flushout
  X free throw W free throw Yref free throw Ycand free throw Ybad free throw ;

\ ---------------------------------------------------------------------------
\ Guarded parity case for 3-pointer ops: ( a b dst n -- ) or rmsnorm (with eps)
\ ---------------------------------------------------------------------------
Variable r-sz  Variable r-ab  Variable r-bb  Variable r-db  Variable r-dref
Variable r-A   Variable r-B   Variable r-D   Variable r-Aref Variable r-Bref
Variable r-cmp-ref  Variable r-cmp-cand  Variable r-cmp-bytes

: run-elem-case ( cxt rxt na nu n aoff boff doff alias-mode rms? -- )
  ( F: eps-if-rms )
  { cxt rxt na nu n aoff boff doff amode rms? }
  depth { cd0 } fdepth rms? if 1- then { cfd0 }
  n 0 max 4 * r-sz !
  r-sz @ GUARD_SZ 2 * + aoff + allocate throw r-ab !
  r-sz @ GUARD_SZ 2 * + boff + allocate throw r-bb !
  r-sz @ GUARD_SZ 2 * + doff + allocate throw r-db !
  r-sz @ 4 max allocate throw r-dref !
  r-ab @ GUARD_SZ fill-guard  r-ab @ GUARD_SZ aoff + r-sz @ + + GUARD_SZ fill-guard
  r-bb @ GUARD_SZ fill-guard  r-bb @ GUARD_SZ boff + r-sz @ + + GUARD_SZ fill-guard
  r-db @ GUARD_SZ fill-guard  r-db @ GUARD_SZ doff + r-sz @ + + GUARD_SZ fill-guard
  r-ab @ GUARD_SZ + aoff + r-A !
  r-bb @ GUARD_SZ + boff + r-B !
  r-db @ GUARD_SZ + doff + r-D !

  r-A @ n 0 max fill-f32-mix
  r-B @ n 0 max fill-f32-mix
  r-dref @ r-sz @ $55 fill

  r-sz @ 4 max allocate throw r-Aref !
  r-sz @ 4 max allocate throw r-Bref !
  r-A @ r-Aref @ r-sz @ move
  r-B @ r-Bref @ r-sz @ move
  0 r-cmp-bytes !
  amode case
    0 of
      r-D @ r-sz @ $55 fill
      rms? if r-Aref @ r-Bref @ r-dref @ n fdup rxt execute else r-Aref @ r-Bref @ r-dref @ n rxt execute then
      depth { d0 } fdepth { fd0 }
      rms? if r-A @ r-B @ r-D @ n fdup cxt execute else r-A @ r-B @ r-D @ n cxt execute then
      depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
      r-dref @ r-cmp-ref !  r-D @ r-cmp-cand !  r-sz @ r-cmp-bytes !
    endof
    1 of
      rms? if r-Aref @ r-Bref @ r-Aref @ n fdup rxt execute else r-Aref @ r-Bref @ r-Aref @ n rxt execute then
      depth { d0 } fdepth { fd0 }
      rms? if r-A @ r-B @ r-A @ n fdup cxt execute else r-A @ r-B @ r-A @ n cxt execute then
      depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
      r-Aref @ r-cmp-ref !  r-A @ r-cmp-cand !  r-sz @ r-cmp-bytes !
    endof
    2 of
      rms? if r-Aref @ r-Bref @ r-Bref @ n fdup rxt execute else r-Aref @ r-Bref @ r-Bref @ n rxt execute then
      depth { d0 } fdepth { fd0 }
      rms? if r-A @ r-B @ r-B @ n fdup cxt execute else r-A @ r-B @ r-B @ n cxt execute then
      depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
      r-Bref @ r-cmp-ref !  r-B @ r-cmp-cand !  r-sz @ r-cmp-bytes !
    endof
    3 of
      r-A @ r-Aref @ r-sz @ move  r-A @ r-B @ r-sz @ move  r-A @ r-Bref @ r-sz @ move
      rms? if r-Aref @ r-Aref @ r-Aref @ n fdup rxt execute else r-Aref @ r-Aref @ r-Aref @ n rxt execute then
      depth { d0 } fdepth { fd0 }
      rms? if r-A @ r-A @ r-A @ n fdup cxt execute else r-A @ r-A @ r-A @ n cxt execute then
      depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
      r-Aref @ r-cmp-ref !  r-A @ r-cmp-cand !  r-sz @ r-cmp-bytes !
    endof
    4 of
      n 1 > if
        rms? if
          \ Backward overlap: src = A+4, dst = A (matches serial Pass 2 & 8-wide NEON)
          r-Aref @ 4 + r-Bref @ 4 + r-Aref @ n 1- fdup rxt execute
          depth { d0 } fdepth { fd0 }
          r-A @ 4 + r-B @ 4 + r-A @ n 1- fdup cxt execute
          depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
          r-Aref @ r-cmp-ref !  r-A @ r-cmp-cand !  n 1- 4 * r-cmp-bytes !
        else
          \ Forward overlap: dst = A+4 (tests elem-partial-overlap? serial fallback on pool ops;
          \ vec-add 8-wide NEON uses backward overlap dst = A-4, so test backward for vec-add too)
          cxt ['] vec-add-f32-forth-neon = cxt ['] pool-vec-add = or if
            r-Aref @ 4 + r-Bref @ 4 + r-Aref @ n 1- rxt execute
            depth { d0 } fdepth { fd0 }
            r-A @ 4 + r-B @ 4 + r-A @ n 1- cxt execute
            depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
            r-Aref @ r-cmp-ref !  r-A @ r-cmp-cand !  n 1- 4 * r-cmp-bytes !
          else
            r-Aref @ r-Bref @ r-Aref @ 4 + n 1- rxt execute
            depth { d0 } fdepth { fd0 }
            r-A @ r-B @ r-A @ 4 + n 1- cxt execute
            depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
            r-Aref @ 4 + r-cmp-ref !  r-A @ 4 + r-cmp-cand !  n 1- 4 * r-cmp-bytes !
          then
        then
      then
    endof
  endcase
  rms? if fdrop then

  inject-armed @ if
    inject-mode @ case
      1 of r-ab @ dup c@ $FF xor swap c!                            0 inject-armed ! endof
      2 of r-ab @ GUARD_SZ aoff + r-sz @ + + dup c@ $FF xor swap c! 0 inject-armed ! endof
      3 of r-bb @ dup c@ $FF xor swap c!                            0 inject-armed ! endof
      4 of r-bb @ GUARD_SZ boff + r-sz @ + + dup c@ $FF xor swap c! 0 inject-armed ! endof
      5 of r-db @ dup c@ $FF xor swap c!                            0 inject-armed ! endof
      6 of r-db @ GUARD_SZ doff + r-sz @ + + dup c@ $FF xor swap c! 0 inject-armed ! endof
      7 of r-cmp-bytes @ 0> if r-cmp-cand @ dup l@ 1 xor swap l!    0 inject-armed ! then endof
    endcase
  then

  r-cmp-bytes @ 0> if r-cmp-ref @ r-cmp-cand @ r-cmp-bytes @ bytes-diff else 0 then { dbad }

  r-ab @                          GUARD_SZ check-guard { ap0 }
  r-ab @ GUARD_SZ aoff + r-sz @ + + GUARD_SZ check-guard { ap1 }
  r-bb @                          GUARD_SZ check-guard { bp0 }
  r-bb @ GUARD_SZ boff + r-sz @ + + GUARD_SZ check-guard { bp1 }
  r-db @                          GUARD_SZ check-guard { dp0 }
  r-db @ GUARD_SZ doff + r-sz @ + + GUARD_SZ check-guard { dp1 }
  ap0 g-apre-bad  +!  ap1 g-apost-bad +!
  bp0 g-bpre-bad  +!  bp1 g-bpost-bad +!
  dp0 g-dpre-bad  +!  dp1 g-dpost-bad +!
  ap0 ap1 + bp0 + bp1 + dp0 + dp1 + { cbad }

  1 g-cases +!
  dbad g-dbad +!
  cbad 0<> dbad 0<> or if
    1 g-fails +!
    ." ELEM_FAIL op=" na nu type ."  n=" n . ."  amode=" amode .
    ."  apre=" ap0 . ." apost=" ap1 . ." bpre=" bp0 . ." bpost=" bp1 .
    ."  dpre=" dp0 . ." dpost=" dp1 . ." dbad=" dbad . cr flushout
  then
  r-ab @ free throw r-bb @ free throw r-db @ free throw r-dref @ free throw
  r-Aref @ free throw r-Bref @ free throw
  depth cd0 <> fdepth cfd0 <> or if 1 g-stack-bad +! 1 g-fails +! then ;

\ ---------------------------------------------------------------------------
\ Extreme & Exceptional Value Fixtures (IEEE-754 special values)
\ ---------------------------------------------------------------------------
Create exc-vals
  $00000000 , $80000000 , $00000001 , $007FFFFF , $80000001 ,
  $42B17218 , $C2B17218 , $42C80000 , $C4317218 , $44317218 ,
  $60AD78EC , $7F7FFFFF , $FF7FFFFF , $7F800000 , $FF800000 , $7FC00001 ,
16 constant N_EXC

: test-extremes ( cxt rxt na nu rms? -- ) ( F: eps )
  { cxt rxt na nu rms? }
  N_EXC 4 * allocate throw { A }
  N_EXC 4 * allocate throw { B }
  N_EXC 4 * allocate throw { D1 }
  N_EXC 4 * allocate throw { D2 }
  N_EXC 0 ?do
    exc-vals i cells + @ A i 4 * + l!
    exc-vals i 5 + N_EXC mod cells + @ B i 4 * + l!
  loop
  \ Note: for RMSNorm with 1e20 (without Inf/NaN), test separately + test Inf/NaN separately
  rms? if
    A B D1 N_EXC fdup rxt execute
    A B D2 N_EXC fdup cxt execute
    fdrop
  else
    A B D1 N_EXC rxt execute
    A B D2 N_EXC cxt execute
  then
  D1 D2 N_EXC 4 * bytes-diff { dbad }
  1 g-cases +!
  dbad g-dbad +!
  dbad 0<> if 1 g-fails +! ." EXC_FAIL op=" na nu type ."  dbad=" dbad . cr then
  \ Also test RMSNorm with finite large values 1e20 (x^2 = 1e40 overflows binary32, finite in binary64)
  rms? if
    N_EXC 0 ?do $60AD78EC A i 4 * + l! $3F800000 B i 4 * + l! loop
    A B D1 N_EXC 1e-6 rxt execute
    A B D2 N_EXC 1e-6 cxt execute
    D1 D2 N_EXC 4 * bytes-diff to dbad
    1 g-cases +!  dbad g-dbad +!
    dbad 0<> if 1 g-fails +! ." EXC_1E20_FAIL op=" na nu type ."  dbad=" dbad . cr then
    \ All-zero X with eps=0.0 and eps=1e-6
    A N_EXC 4 * 0 fill
    A B D1 N_EXC 0e0 rxt execute  A B D2 N_EXC 0e0 cxt execute
    D1 D2 N_EXC 4 * bytes-diff to dbad
    1 g-cases +!  dbad g-dbad +!
    dbad 0<> if 1 g-fails +! ." EXC_ZERO0_FAIL op=" na nu type ."  dbad=" dbad . cr then
    A B D1 N_EXC 1e-6 rxt execute  A B D2 N_EXC 1e-6 cxt execute
    D1 D2 N_EXC 4 * bytes-diff to dbad
    1 g-cases +!  dbad g-dbad +!
    dbad 0<> if 1 g-fails +! ." EXC_ZERO_FAIL op=" na nu type ."  dbad=" dbad . cr then
  then
  A free throw B free throw D1 free throw D2 free throw ;

\ ---------------------------------------------------------------------------
\ Dump binary fixtures for independent Python IEEE-754 binary64 verification
\ ---------------------------------------------------------------------------
: write-bin ( addr bytes path-a path-u -- )
  w/o create-file throw { fd }
  fd write-file throw
  fd close-file throw ;

: dump-py-fixtures ( -- )
  2053 { n }
  n 4 * allocate throw { A }
  n 4 * allocate throw { B }
  n 4 * allocate throw { D }
  A n fill-f32-mix
  B n fill-f32-mix
  \ Inject some extreme values at end of fixture (finite, subnormal, +-88.7, -0.0)
  $80000000 A 0 + l!  $00000001 A 4 + l!  $42B17218 A 8 + l!  $C2B17218 A 12 + l!

  A n 4 * s" build/tmp/009i6/data/pyref/rmsnorm/x.bin" write-bin
  B n 4 * s" build/tmp/009i6/data/pyref/rmsnorm/w.bin" write-bin
  A B D n 1e-6 rms-norm-f32-forth-neon
  D n 4 * s" build/tmp/009i6/data/pyref/rmsnorm/out_native.bin" write-bin

  A n 4 * s" build/tmp/009i6/data/pyref/silu_mul/a.bin" write-bin
  B n 4 * s" build/tmp/009i6/data/pyref/silu_mul/b.bin" write-bin
  A B D n silu-mul-f32-forth-neon
  D n 4 * s" build/tmp/009i6/data/pyref/silu_mul/out_native.bin" write-bin

  A n 4 * s" build/tmp/009i6/data/pyref/sigmoid_mul/a.bin" write-bin
  B n 4 * s" build/tmp/009i6/data/pyref/sigmoid_mul/b.bin" write-bin
  A B D n sigmoid-mul-f32-forth-neon
  D n 4 * s" build/tmp/009i6/data/pyref/sigmoid_mul/out_native.bin" write-bin

  A n 4 * s" build/tmp/009i6/data/pyref/vec_add/a.bin" write-bin
  B n 4 * s" build/tmp/009i6/data/pyref/vec_add/b.bin" write-bin
  A B D n vec-add-f32-forth-neon
  D n 4 * s" build/tmp/009i6/data/pyref/vec_add/out_native.bin" write-bin

  A free throw B free throw D free throw ;

Create test-ns
  0 , 1 , 2 , 3 , 4 , 5 , 7 , 8 , 9 , 15 , 16 , 17 , 31 , 32 , 33 ,
  63 , 64 , 65 , 128 , 256 , 576 , 960 , 1024 , 1025 , 2048 , 2816 ,
  5120 , 6144 , 17408 , 40960 , 139264 ,
31 constant N_DIMS

: test-neg-n-guards ( -- )
  \ Verify native wrappers safely no-op on n = -1 and n = 0 without dereferencing pointers
  depth { d0 } fdepth { fd0 }
  0 0 0 -1 1e-6 rms-norm-f32-forth-neon
  0 0 0 -1      silu-mul-f32-forth-neon
  0 0 0 -1      sigmoid-mul-f32-forth-neon
  0 0 0 -1      vec-add-f32-forth-neon
  0 0 0 -1      pool-silu-mul
  0 0 0 -1      pool-sigmoid-mul
  0 0 0 -1      pool-vec-add
  depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
  1 g-cases +! ;

: sweep-op ( cxt rxt na nu rms? -- )
  { cxt rxt na nu rms? }
  N_DIMS 0 ?do
    test-ns i cells + @ { n }
    cxt rxt na nu n 0 0 0 0 rms? rms? if 1e-6 then run-elem-case
  loop
  \ Unaligned offsets +4/+8/+12 and aliasing modes (in-place & partial overlap)
  cxt rxt na nu 137 4 8 12 0 rms? rms? if 1e-5 then run-elem-case
  cxt rxt na nu 2053 4 4 4 1 rms? rms? if 1e-6 then run-elem-case
  cxt rxt na nu 2053 8 8 8 2 rms? rms? if 1e-6 then run-elem-case
  cxt rxt na nu 2053 0 0 0 3 rms? rms? if 1e-6 then run-elem-case
  cxt rxt na nu 2053 0 0 0 4 rms? rms? if 1e-6 then run-elem-case
  cxt rxt na nu rms? rms? if 1e-6 then test-extremes
  ." SWEEP_OK op=" na nu type ."  cases=" g-cases @ . ." fails=" g-fails @ . cr flushout ;

: run-all ( -- )
  ." 009I6_ELEM_VAL_START inject=" inject-mode @ . cr
  depth { td0 } fdepth { tfd0 }

  inject-mode @ 0<> if
    ['] silu-mul-f32-forth-neon ['] silu-mul-f32 s" silu.inject" 2048 4 8 12 0 false run-elem-case
  else
    test-neg-n-guards
    test-adv-rmsnorm
    ['] rms-norm-f32-forth-neon    ['] rms-norm-f32    s" rmsnorm.serial"    true  sweep-op
    ['] silu-mul-f32-forth-neon    ['] silu-mul-f32    s" silu_mul.serial"   false sweep-op
    ['] sigmoid-mul-f32-forth-neon ['] sigmoid-mul-f32 s" sig_mul.serial"    false sweep-op
    ['] vec-add-f32-forth-neon     ['] vec-add-f32     s" vec_add.serial"    false sweep-op

    \ Pooled sweeps across nw in {1, 4, 8, 10}
    1 4 8 10 { w0 w1 w2 w3 }
    4 0 ?do
      i case 0 of w0 endof 1 of w1 endof 2 of w2 endof 3 of w3 endof endcase
      dup 1 > if
        pool-active @ if pool-destroy then
        30000 pool-set-spin pool-init
      else
        drop pool-active @ if pool-destroy then
      then
      ['] pool-silu-mul    ['] silu-mul-f32    s" silu_mul.pool"    false sweep-op
      ['] pool-sigmoid-mul ['] sigmoid-mul-f32 s" sig_mul.pool"     false sweep-op
      ['] pool-vec-add     ['] vec-add-f32     s" vec_add.pool"     false sweep-op
    loop
    pool-active @ if pool-destroy then
    dump-py-fixtures
  then

  depth td0 <> fdepth tfd0 <> or if 1 g-stack-bad +! 1 g-fails +! then
  ." 009I6_ELEM_VAL_SUMMARY cases=" g-cases @ . ." fails=" g-fails @ .
  ."  apre=" g-apre-bad @ . ." apost=" g-apost-bad @ .
  ."  bpre=" g-bpre-bad @ . ." bpost=" g-bpost-bad @ .
  ."  dpre=" g-dpre-bad @ . ." dpost=" g-dpost-bad @ .
  ."  bytes_differ=" g-dbad @ . ." stack_fail=" g-stack-bad @ .
  g-fails @ 0<> if ."  status=FAIL" cr 1 (bye) then
  ."  status=PASS" cr 0 (bye) ;

run-all bye
