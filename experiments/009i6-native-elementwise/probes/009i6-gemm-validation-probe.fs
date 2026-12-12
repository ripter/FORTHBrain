\ FORTHBrain 009I.6 — Corrected GEMM Numerical & Guard Validation Probe
\ (Additive successor to 009I.5C / 009I.5C.R probes; historical archives untouched.)
\
\ Verifies:
\   - All 6 buffer guard regions independently (W-pre, W-post, X-pre, X-post,
\     Y-pre, Y-post) without collapsing or discarding any guard check.
\   - Data-stack (`depth`) and floating-point stack (`fdepth`) balance both
\     across the kernel invocation and across the complete guarded case.
\   - Adversarial binary64 cancellation fixtures (K=264 -> 3.875, K=520 -> 7.875)
\     plus negative control (binary32-accumulating GEMV).
\   - Raw kernels (`b4_pw`, `l1tile`), production dispatchers (`r002-gemm-*-raw`),
\     B=1 fused2 GEMV parity, unaligned offsets, ldy > M, and exceptional values.
\
\ Self-test modes via TEST_INJECT:
\   0 (default) = normal run
\   1 = corrupt 1 byte in W-pre guard   (must exit 1, w_pre_bad=1)
\   2 = corrupt 1 byte in W-post guard  (must exit 1, w_post_bad=1)
\   3 = corrupt 1 byte in X-pre guard   (must exit 1, x_pre_bad=1)
\   4 = corrupt 1 byte in X-post guard  (must exit 1, x_post_bad=1)
\   5 = corrupt 1 byte in Y-pre guard   (must exit 1, y_pre_bad=1)
\   6 = corrupt 1 byte in Y-post guard  (must exit 1, y_post_bad=1)
\   7 = corrupt 1 ULP in Y output       (must exit 1, bytes_differ>=1)

require ../../../forthbrain.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-wrong-candidates.fs
require ../../../src/r002-gemm-native.fs

64 constant CANARY_SZ
$A5 constant CANARY_BYTE

Variable g-fail       0 g-fail !
Variable g-cases      0 g-cases !
Variable g-wpre-bad   0 g-wpre-bad !
Variable g-wpost-bad  0 g-wpost-bad !
Variable g-xpre-bad   0 g-xpre-bad !
Variable g-xpost-bad  0 g-xpost-bad !
Variable g-ypre-bad   0 g-ypre-bad !
Variable g-ypost-bad  0 g-ypost-bad !
Variable g-dbad       0 g-dbad !
Variable g-stack-bad  0 g-stack-bad !
Variable inject-mode  0 inject-mode !
Variable inject-armed 0 inject-armed !

: init-inject ( -- )
  s" TEST_INJECT" getenv dup 0= if 2drop exit then
  0 0 2swap >number nip 0= if
    d>s dup inject-mode !
    0<> if 1 inject-armed ! then
  else
    2drop
  then ;
init-inject

: fill-canary ( addr n -- ) CANARY_BYTE fill ;
: check-canary ( addr n -- bad )
  { a n }
  0 { bad }
  n 0 ?do a i + c@ CANARY_BYTE <> if bad 1+ to bad then loop
  bad ;

\ ---------------------------------------------------------------------------
\ 1. Adversarial binary64 cancellation fixtures (K=264 -> 3.875, K=520 -> 7.875)
\ ---------------------------------------------------------------------------
: u16-bf16-1.0    $3F80 ;
: u16-bf16--1.0   $BF80 ;
: u16-bf16-0.0625 $3D80 ;
: u16-f16-1.0     $3C00 ;
: u16-f16--1.0    $BC00 ;
: u16-f16-0.0625  $2C00 ;

: fill-adv-gemm ( W X B M K bf16? -- )
  { W X B M K bf16? }
  M 0 ?do
    K 0 ?do
      i 8 < if
        bf16? if u16-bf16-1.0 else u16-f16-1.0 then
      else
        i K 8 - >= if
          bf16? if u16-bf16--1.0 else u16-f16--1.0 then
        else
          bf16? if u16-bf16-0.0625 else u16-f16-0.0625 then
        then
      then
      W j K 2 * * + i 2 * + w!
    loop
  loop
  B 0 ?do
    K 0 ?do
      i 8 < i K 8 - >= or if
        16777216e0
      else
        0.25e0
      then
      X j K 4 * * + i 4 * + sf!
    loop
  loop ;

Create exp-buf 4 allot
: f32>u32-bits ( F: r -- ) ( -- u32 ) exp-buf sf! exp-buf l@ $FFFFFFFF and ;

: test-adv-gemm ( xt na nu B M K bf16? raw-abi? -- ) ( F: expect -- )
  { xt na nu B M K bf16? raw? }
  f32>u32-bits { expect-u32 }
  M K 2 * * allocate throw { W }
  B K * 4 * allocate throw { X }
  B M * 4 * allocate throw { Y }
  W X B M K bf16? fill-adv-gemm
  Y B M * 4 * 0 fill
  depth { d0 } fdepth { fd0 }
  raw? if
    W X Y B M K M xt execute
  else
    W X Y B M K xt execute
  then
  depth d0 <> fdepth fd0 <> or if
    1 g-stack-bad +!
    1 g-fail +!
    ." 009I6_STACK_FAIL adv=" na nu type cr
  then
  0 { nbad }
  B M * 0 ?do
    Y i 4 * + l@ $FFFFFFFF and expect-u32 <> if nbad 1+ to nbad then
  loop
  1 g-cases +!
  nbad 0<> if 1 g-fail +! then
  ." 009I6_ADV_GEMM kernel=" na nu type ."  B=" B . ."  K=" K .
  ."  expected_u32=" expect-u32 hex.
  ."  got_r0_u32=" Y l@ $FFFFFFFF and hex. ."  mismatches=" nbad . cr mark
  W free throw X free throw Y free throw ;

: test-adv-control ( M K -- ) ( F: expect -- )
  { M K }
  f32>u32-bits { expect-u32 }
  M K 2 * * allocate throw { W }
  K 4 * allocate throw { x }
  M 4 * allocate throw { y }
  W x 1 M K true fill-adv-gemm
  y M 4 * 0 fill
  depth { d0 } fdepth { fd0 }
  W x y M K wrong-gemv-bf16-f32acc
  depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fail +! then
  0 { nbad }
  M 0 ?do y i 4 * + l@ $FFFFFFFF and expect-u32 <> if nbad 1+ to nbad then loop
  1 g-cases +!
  nbad M <> if 1 g-fail +! then
  ." 009I6_ADV_CTRL kernel=wrong.bf16.f32acc K=" K . ."  mismatches=" nbad . cr mark
  W free throw x free throw y free throw ;

\ ---------------------------------------------------------------------------
\ 2. Independent 6-guard parity, alignment, ldy, and K>16384 checks
\ ---------------------------------------------------------------------------
: total-guards-bad ( -- n )
  g-wpre-bad @ g-wpost-bad @ +
  g-xpre-bad @ + g-xpost-bad @ +
  g-ypre-bad @ + g-ypost-bad @ + ;

: test-gemm-parity-case ( cxt rxt na nu B M K ldy woff xoff -- )
  { cxt rxt na nu B M K ldy woff xoff }
  depth { case-d0 } fdepth { case-fd0 }
  M K 2 * * { wsz }
  B K * 4 * { xsz }
  B ldy * 4 * { ysz }
  wsz CANARY_SZ 2 * + woff + allocate throw { wb }
  xsz CANARY_SZ 2 * + xoff + allocate throw { xb }
  ysz CANARY_SZ 2 * +        allocate throw { yb }
  ysz allocate throw { yref }

  wb CANARY_SZ fill-canary  wb CANARY_SZ woff + wsz + + CANARY_SZ fill-canary
  xb CANARY_SZ fill-canary  xb CANARY_SZ xoff + xsz + + CANARY_SZ fill-canary
  yb CANARY_SZ fill-canary  yb CANARY_SZ ysz + +        CANARY_SZ fill-canary
  wb CANARY_SZ + woff + { W }
  xb CANARY_SZ + xoff + { X }
  yb CANARY_SZ +        { Y }

  $13579BDF r002p-seed
  W M K r002e-fill-w-u16-finite
  X B K * fill-x-f32
  Y    ysz $55 fill
  yref ysz $55 fill

  depth { d0 } fdepth { fd0 }
  W X yref B M K ldy rxt execute
  W X Y    B M K ldy cxt execute
  depth d0 <> fdepth fd0 <> or if
    1 g-stack-bad +!
    1 g-fail +!
    ." 009I6_STACK_FAIL kernel=" na nu type cr
  then

  \ Negative self-test injection (targets each of the 6 guards or 1-ULP output)
  inject-armed @ if
    inject-mode @ case
      1 of wb dup c@ $FF xor swap c!                          0 inject-armed ! endof
      2 of wb CANARY_SZ woff + wsz + + dup c@ $FF xor swap c! 0 inject-armed ! endof
      3 of xb dup c@ $FF xor swap c!                          0 inject-armed ! endof
      4 of xb CANARY_SZ xoff + xsz + + dup c@ $FF xor swap c! 0 inject-armed ! endof
      5 of yb dup c@ $FF xor swap c!                          0 inject-armed ! endof
      6 of yb CANARY_SZ ysz + + dup c@ $FF xor swap c!        0 inject-armed ! endof
      7 of ysz 0> if Y dup l@ 1 xor swap l! 0 inject-armed ! then endof
    endcase
  then

  \ Verify all 6 guard regions independently (no shared/collapsed accumulation)
  wb                        CANARY_SZ check-canary { wp0 }
  wb CANARY_SZ woff + wsz + + CANARY_SZ check-canary { wp1 }
  xb                        CANARY_SZ check-canary { xp0 }
  xb CANARY_SZ xoff + xsz + + CANARY_SZ check-canary { xp1 }
  yb                        CANARY_SZ check-canary { yp0 }
  yb CANARY_SZ ysz + +      CANARY_SZ check-canary { yp1 }
  wp0 g-wpre-bad  +!
  wp1 g-wpost-bad +!
  xp0 g-xpre-bad  +!
  xp1 g-xpost-bad +!
  yp0 g-ypre-bad  +!
  yp1 g-ypost-bad +!
  wp0 wp1 + xp0 + xp1 + yp0 + yp1 + { cbad }
  yref Y ysz bytes-differ { dbad }
  1 g-cases +!
  dbad g-dbad +!
  cbad 0<> dbad 0<> or if
    1 g-fail +!
    ." 009I6_FAIL kernel=" na nu type
    ."  B=" B . ." M=" M . ." K=" K . ." ldy=" ldy .
    ."  woff=" woff . ." xoff=" xoff .
    ."  wpre=" wp0 . ." wpost=" wp1 .
    ."  xpre=" xp0 . ." xpost=" xp1 .
    ."  ypre=" yp0 . ." ypost=" yp1 .
    ."  dbad=" dbad . cr mark
  then
  wb free throw xb free throw yb free throw yref free throw
  depth case-d0 <> fdepth case-fd0 <> or if
    1 g-stack-bad +!
    1 g-fail +!
    ." 009I6_CASE_STACK_FAIL kernel=" na nu type cr
  then ;

Create edge-bs 0 , 1 , 2 , 3 , 4 , 5 , 8 ,
Create edge-ms 0 , 1 , 2 , 7 , 31 , 32 , 33 , 64 , 65 ,
Create edge-ks 0 , 1 , 7 , 8 , 9 , 15 , 16 , 17 , 33 , 513 , 1023 , 1024 , 1025 , 1032 , 1033 , 5120 , 5121 , 6144 , 8200 , 16384 ,

: sweep-gemm-kernel ( cxt rxt na nu -- )
  { cxt rxt na nu }
  0 { nchk }
  7 0 ?do
    edge-bs i cells + @ { B }
    9 0 ?do
      edge-ms i cells + @ { M }
      20 0 ?do
        edge-ks i cells + @ { K }
        cxt rxt na nu B M K M 0 0 test-gemm-parity-case
        nchk 1+ to nchk
      loop
    loop
  loop
  \ Extra checks: non-trivial ldy > M, unaligned W+2 and X+4, large odd M
  cxt rxt na nu 5 33   1033 40   2 4 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 4 65   8200 72   2 4 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 2 7   16384 12   2 0 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 8 33   5120 96   2 4 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 8 1025 5120 1025 0 0 test-gemm-parity-case  nchk 1+ to nchk
  ." 009I6_SWEEP kernel=" na nu type ."  cases=" nchk . ." cum_fails=" g-fail @ . cr mark ;

: sweep-dispatcher-bounds ( cxt rxt na nu -- )
  { cxt rxt na nu }
  0 { nchk }
  cxt rxt na nu 2  7   16385 11 0 0 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 5  33  16385 33 0 0 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 9  33  1033  33 0 0 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 16 65  2048  65 0 0 test-gemm-parity-case  nchk 1+ to nchk
  ." 009I6_BOUNDS kernel=" na nu type ."  cases=" nchk . ." cum_fails=" g-fail @ . cr mark ;

\ Verify B=1 matches production fused2 GEMV byte-for-byte
: verify-b1-gemv-parity ( cxt gxt na nu M K -- )
  { cxt gxt na nu M K }
  M K 2 * * allocate throw { W }
  K 4 * allocate throw { X }
  M 4 * allocate throw { Y1 }
  M 4 * allocate throw { Y2 }
  $2468ACE1 r002p-seed
  W M K r002e-fill-w-u16-finite
  X K fill-x-f32
  Y1 M 4 * 0 fill
  Y2 M 4 * 0 fill
  depth { d0 } fdepth { fd0 }
  W X Y1 M K gxt execute
  W X Y2 1 M K M cxt execute
  depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fail +! then
  Y1 Y2 M 4 * bytes-differ { dbad }
  1 g-cases +!
  dbad g-dbad +!
  dbad 0<> if 1 g-fail +! then
  ." 009I6_B1_GEMV kernel=" na nu type ."  M=" M . ." K=" K . ." dbad=" dbad . cr mark
  W free throw X free throw Y1 free throw Y2 free throw ;

\ ---------------------------------------------------------------------------
\ 3. Exceptional values (NaN, +Inf, -Inf, -0.0, subnormals, large finite)
\ ---------------------------------------------------------------------------
Create exc-bf16
  $7FC1 , $7F80 , $FF80 , $8000 , $0001 , $7F7F , $3F80 , $BF80 ,
Create exc-f16
  $7E01 , $7C00 , $FC00 , $8000 , $0001 , $7BFF , $3C00 , $BC00 ,
Create exc-f32
  $7FC00001 , $7F800000 , $FF800000 , $80000000 , $00000001 , $7F7FFFFF , $3F800000 , $BF800000 ,

: test-exceptional ( cxt rxt na nu bf16? B M K -- )
  { cxt rxt na nu bf16? B M K }
  M K 2 * * allocate throw { W }
  B K * 4 * allocate throw { X }
  B M * 4 * allocate throw { Y }
  B M * 4 * allocate throw { Yref }
  M 0 ?do
    K 0 ?do
      j 3 * i + 7 and cells
      bf16? if exc-bf16 else exc-f16 then + @
      W j K 2 * * + i 2 * + w!
    loop
  loop
  B 0 ?do
    K 0 ?do
      j 5 * i + 7 and cells exc-f32 + @
      X j K 4 * * + i 4 * + l!
    loop
  loop
  Y B M * 4 * 0 fill
  Yref B M * 4 * 0 fill
  depth { d0 } fdepth { fd0 }
  W X Yref B M K M rxt execute
  W X Y    B M K M cxt execute
  depth d0 <> fdepth fd0 <> or if 1 g-stack-bad +! 1 g-fail +! then
  Yref Y B M * 4 * bytes-differ { dbad }
  1 g-cases +!
  dbad g-dbad +!
  dbad 0<> if 1 g-fail +! then
  ." 009I6_EXC kernel=" na nu type ."  B=" B . ." M=" M . ." K=" K . ." dbad=" dbad . cr mark
  W free throw X free throw Y free throw Yref free throw ;

: run-all ( -- )
  ." 009I6_GEMM_VAL_START inject=" inject-mode @ . cr mark
  depth { top-d0 } fdepth { top-fd0 }

  \ When injecting, fast-forward directly to a non-zero case that exercises all 6 guards
  inject-mode @ 0<> if
    ['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.inject" 4 33 1033 40 2 4 test-gemm-parity-case
  else
    8 264 3.875e0 test-adv-control
    8 520 7.875e0 test-adv-control

    ['] matmul-bf16-f32           s" bf16.portable"          1 8 264 true  false 3.875e0 test-adv-gemm
    ['] matmul-f16-f32            s" f16.portable"           1 8 264 false false 3.875e0 test-adv-gemm
    ['] gemm-bf16-f32-raw         s" bf16.gemm.raw"          4 8 264 true  true  3.875e0 test-adv-gemm
    ['] gemm-f16-f32-raw          s" f16.gemm.raw"           4 8 264 false true  3.875e0 test-adv-gemm
    ['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.gemm_b4_pw"   4 8 264 true  true  3.875e0 test-adv-gemm
    ['] r002-f16-gemm-b4-pw-raw   s" f16.r002.gemm_b4_pw"    4 8 264 false true  3.875e0 test-adv-gemm
    ['] r002-bf16-gemm-l1tile-raw s" bf16.r002.gemm_l1tile"  4 8 264 true  true  3.875e0 test-adv-gemm
    ['] r002-f16-gemm-l1tile-raw  s" f16.r002.gemm_l1tile"   4 8 264 false true  3.875e0 test-adv-gemm
    ['] r002-gemm-bf16-raw        s" bf16.r002.gemm_raw"     8 8 264 true  true  3.875e0 test-adv-gemm
    ['] r002-gemm-f16-raw         s" f16.r002.gemm_raw"      8 8 264 false true  3.875e0 test-adv-gemm

    ['] gemm-bf16-f32-raw         s" bf16.gemm.raw"          4 8 520 true  true  7.875e0 test-adv-gemm
    ['] gemm-f16-f32-raw          s" f16.gemm.raw"           4 8 520 false true  7.875e0 test-adv-gemm
    ['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.gemm_b4_pw"   4 8 520 true  true  7.875e0 test-adv-gemm
    ['] r002-f16-gemm-b4-pw-raw   s" f16.r002.gemm_b4_pw"    4 8 520 false true  7.875e0 test-adv-gemm
    ['] r002-bf16-gemm-l1tile-raw s" bf16.r002.gemm_l1tile"  4 8 520 true  true  7.875e0 test-adv-gemm
    ['] r002-f16-gemm-l1tile-raw  s" f16.r002.gemm_l1tile"   4 8 520 false true  7.875e0 test-adv-gemm
    ['] r002-gemm-bf16-raw        s" bf16.r002.gemm_raw"     8 8 520 true  true  7.875e0 test-adv-gemm
    ['] r002-gemm-f16-raw         s" f16.r002.gemm_raw"      8 8 520 false true  7.875e0 test-adv-gemm

    ['] r002-bf16-gemm-b4-pw-raw  ['] gemm-bf16-f32-raw s" bf16.r002.gemm_b4_pw"  sweep-gemm-kernel
    ['] r002-bf16-gemm-l1tile-raw ['] gemm-bf16-f32-raw s" bf16.r002.gemm_l1tile" sweep-gemm-kernel
    ['] r002-gemm-bf16-raw        ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw"    sweep-gemm-kernel
    ['] r002-f16-gemm-b4-pw-raw   ['] gemm-f16-f32-raw  s" f16.r002.gemm_b4_pw"   sweep-gemm-kernel
    ['] r002-f16-gemm-l1tile-raw  ['] gemm-f16-f32-raw  s" f16.r002.gemm_l1tile"  sweep-gemm-kernel
    ['] r002-gemm-f16-raw         ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"     sweep-gemm-kernel

    ['] r002-gemm-bf16-raw        ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw"    sweep-dispatcher-bounds
    ['] r002-gemm-f16-raw         ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"     sweep-dispatcher-bounds

    ['] r002-gemm-bf16-raw ['] gemv-bf16-f32-forth-fused2 s" bf16.r002.gemm_raw" 65 1033 verify-b1-gemv-parity
    ['] r002-gemm-f16-raw  ['] gemv-f16-f32-forth-fused2  s" f16.r002.gemm_raw"  65 1033 verify-b1-gemv-parity
    ['] r002-gemm-bf16-raw ['] gemv-bf16-f32-forth-fused2 s" bf16.r002.gemm_raw" 65 5121 verify-b1-gemv-parity
    ['] r002-gemm-f16-raw  ['] gemv-f16-f32-forth-fused2  s" f16.r002.gemm_raw"  65 5121 verify-b1-gemv-parity

    ['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw" true  2 7 16   test-exceptional
    ['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw" true  5 33 1033 test-exceptional
    ['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw" true  8 33 2055 test-exceptional
    ['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"  false 2 7 16   test-exceptional
    ['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"  false 5 33 1033 test-exceptional
    ['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"  false 8 33 2055 test-exceptional
  then

  depth top-d0 <> fdepth top-fd0 <> or if
    1 g-stack-bad +!
    1 g-fail +!
  then

  ." 009I6_GEMM_VAL_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
  ."  w_pre_bad=" g-wpre-bad @ . ." w_post_bad=" g-wpost-bad @ .
  ."  x_pre_bad=" g-xpre-bad @ . ." x_post_bad=" g-xpost-bad @ .
  ."  y_pre_bad=" g-ypre-bad @ . ." y_post_bad=" g-ypost-bad @ .
  ."  guards_total_bad=" total-guards-bad .
  ."  bytes_differ=" g-dbad @ .
  ."  stack_fail=" g-stack-bad @ .
  g-fail @ 0<> if ."  status=FAIL" cr mark 1 (bye) then
  ."  status=PASS" cr mark 0 (bye) ;

run-all bye
