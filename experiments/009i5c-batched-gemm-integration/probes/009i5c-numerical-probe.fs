\ FORTHBrain 009I.5C — Numerical contract, adversarial, canary, exceptional-value,
\ unaligned-stride, K>16384 fallback, and stack-balance validation for the
\ qualified R002 BF16/FP16 batched GEMM candidates.
\
\ References:
\   - Production incumbents `gemm-bf16-f32-raw` / `gemm-f16-f32-raw` (serial)
\   - Production fused2 GEMVs `gemv-bf16-f32-forth-fused2` / `gemv-f16-f32-forth-fused2`
\   - Portable serial references `matmul-bf16-f32` / `matmul-f16-f32`
\
\ Self-test modes via TEST_INJECT:
\   0 (default) = normal run
\   1 = inject 1 corrupted canary byte (must exit 1)
\   2 = inject 1-ULP output corruption (must exit 1)

require ../../../forthbrain.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-wrong-candidates.fs
require ../../../src/r002-gemm-native.fs

64 constant CANARY_SZ
$A5 constant CANARY_BYTE

Variable g-fail  0 g-fail !
Variable g-cases 0 g-cases !
Variable g-cbad  0 g-cbad !
Variable g-dbad  0 g-dbad !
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
\ 1. Adversarial binary64 cancellation fixture (K=264, M=8, exact 3.875)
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
3.875e0 exp-buf sf!
: exp-u32 ( -- u ) exp-buf l@ ;

: test-adv-gemm ( xt na nu B bf16? raw-abi? -- )
  { xt na nu B bf16? raw? }
  8 { M } 264 { K }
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
    1 g-fail +!
    ." 009I5C_STACK_FAIL adv=" na nu type cr
  then
  0 { nbad }
  B M * 0 ?do
    Y i 4 * + l@ exp-u32 <> if nbad 1+ to nbad then
  loop
  1 g-cases +!
  nbad 0<> if 1 g-fail +! then
  ." 009I5C_ADV_GEMM kernel=" na nu type ."  B=" B .
  ."  expected_u32=" exp-u32 hex.
  ."  got_r0_u32=" Y l@ hex. ."  mismatches=" nbad . cr mark
  W free throw X free throw Y free throw ;

: test-adv-control ( -- )
  8 { M } 264 { K }
  M K 2 * * allocate throw { W }
  K 4 * allocate throw { x }
  M 4 * allocate throw { y }
  W x 1 M K true fill-adv-gemm
  y M 4 * 0 fill
  W x y M K wrong-gemv-bf16-f32acc
  0 { nbad }
  M 0 ?do y i 4 * + l@ exp-u32 <> if nbad 1+ to nbad then loop
  1 g-cases +!
  nbad 8 <> if 1 g-fail +! then
  ." 009I5C_ADV_CTRL kernel=wrong.bf16.f32acc mismatches=" nbad . cr mark
  W free throw x free throw y free throw ;

\ ---------------------------------------------------------------------------
\ 2. Exhaustive canary, edge, alignment, ldy, and K>16384 parity checks
\ ---------------------------------------------------------------------------
: test-gemm-parity-case ( cxt rxt na nu B M K ldy woff xoff -- )
  { cxt rxt na nu B M K ldy woff xoff }
  M K 2 * * { wsz }
  B K * 4 * { xsz }
  B ldy * 4 * { ysz }
  wsz CANARY_SZ 2 * + woff + allocate throw { wb }
  xsz CANARY_SZ 2 * + xoff + allocate throw { xb }
  ysz CANARY_SZ 2 * + allocate throw { yb }
  ysz allocate throw { yref }
  wb CANARY_SZ fill-canary  wb CANARY_SZ woff + wsz + + CANARY_SZ fill-canary
  xb CANARY_SZ fill-canary  xb CANARY_SZ xoff + xsz + + CANARY_SZ fill-canary
  yb CANARY_SZ fill-canary  yb CANARY_SZ ysz + + CANARY_SZ fill-canary
  wb CANARY_SZ + woff + { W }
  xb CANARY_SZ + xoff + { X }
  yb CANARY_SZ + { Y }
  $13579BDF r002p-seed
  W M K r002e-fill-w-u16-finite
  X B K * fill-x-f32
  Y    ysz $55 fill
  yref ysz $55 fill
  depth { d0 } fdepth { fd0 }
  W X yref B M K ldy rxt execute
  W X Y    B M K ldy cxt execute
  depth d0 <> fdepth fd0 <> or if
    1 g-fail +!
    ." 009I5C_STACK_FAIL case=" na nu type cr
  then
  inject-armed @ inject-mode @ 1 = and if
    wb CANARY_SZ woff + wsz + + dup c@ $A5 xor swap c!
    0 inject-armed !
  then
  inject-armed @ inject-mode @ 2 = and ysz 0> and if
    Y dup l@ 1 xor swap l!
    0 inject-armed !
  then
  wb CANARY_SZ check-canary
  wb CANARY_SZ woff + wsz + + CANARY_SZ check-canary +
  xb CANARY_SZ check-canary +
  xb CANARY_SZ xoff + xsz + + CANARY_SZ check-canary +
  yb CANARY_SZ check-canary +
  yb CANARY_SZ ysz + + CANARY_SZ check-canary + { cbad }
  yref Y ysz bytes-differ { dbad }
  1 g-cases +!
  cbad g-cbad +!  dbad g-dbad +!
  cbad 0<> dbad 0<> or if
    1 g-fail +!
    ." 009I5C_FAIL kernel=" na nu type
    ."  B=" B . ." M=" M . ." K=" K . ." ldy=" ldy .
    ."  woff=" woff . ." xoff=" xoff .
    ."  cbad=" cbad . ." dbad=" dbad . cr mark
  then
  wb free throw xb free throw yb free throw yref free throw ;

Create edge-bs 0 , 1 , 2 , 3 , 4 , 5 , 8 ,
Create edge-ms 0 , 1 , 2 , 7 , 31 , 32 , 33 , 64 , 65 ,
Create edge-ks 0 , 1 , 7 , 8 , 9 , 15 , 16 , 17 , 33 , 513 , 1023 , 1024 , 1025 , 1032 , 1033 , 5120 ,

: sweep-gemm-kernel ( cxt rxt na nu -- )
  { cxt rxt na nu }
  0 { nchk }
  7 0 ?do
    edge-bs i cells + @ { B }
    9 0 ?do
      edge-ms i cells + @ { M }
      16 0 ?do
        edge-ks i cells + @ { K }
        cxt rxt na nu B M K M 0 0 test-gemm-parity-case
        nchk 1+ to nchk
      loop
    loop
  loop
  \ Extra checks: non-trivial ldy > M, unaligned W+2 and X+4, K=8200, K=16384
  cxt rxt na nu 5 33 1033 40 2 4 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 4 65 8200 72 2 4 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 2 7 16384 12 2 0 test-gemm-parity-case  nchk 1+ to nchk
  ." 009I5C_SWEEP kernel=" na nu type ."  cases=" nchk . ." cum_fails=" g-fail @ . cr mark ;

: sweep-dispatcher-bounds ( cxt rxt na nu -- )
  { cxt rxt na nu }
  0 { nchk }
  \ K > 16384 must route safely to incumbent and match byte-for-byte
  cxt rxt na nu 2 7 16385 11 0 0 test-gemm-parity-case  nchk 1+ to nchk
  cxt rxt na nu 5 33 16385 33 0 0 test-gemm-parity-case nchk 1+ to nchk
  \ B > 8 must route safely to incumbent and match byte-for-byte
  cxt rxt na nu 9 33 1033 33 0 0 test-gemm-parity-case   nchk 1+ to nchk
  cxt rxt na nu 16 65 2048 65 0 0 test-gemm-parity-case  nchk 1+ to nchk
  ." 009I5C_BOUNDS kernel=" na nu type ."  cases=" nchk . ." cum_fails=" g-fail @ . cr mark ;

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
  W X Y1 M K gxt execute
  W X Y2 1 M K M cxt execute
  Y1 Y2 M 4 * bytes-differ { dbad }
  1 g-cases +!
  dbad 0<> if 1 g-fail +! then
  ." 009I5C_B1_GEMV kernel=" na nu type ."  M=" M . ." K=" K . ." dbad=" dbad . cr mark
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
  W X Yref B M K M rxt execute
  W X Y    B M K M cxt execute
  Yref Y B M * 4 * bytes-differ { dbad }
  1 g-cases +!
  dbad 0<> if 1 g-fail +! then
  ." 009I5C_EXC kernel=" na nu type ."  B=" B . ." M=" M . ." K=" K . ." dbad=" dbad . cr mark
  W free throw X free throw Y free throw Yref free throw ;

: run-all ( -- )
  ." 009I5C_NUM_START" cr mark
  test-adv-control
  \ Portable & incumbent references + candidates across B=1,2,4,8
  ['] matmul-bf16-f32           s" bf16.portable"          1 true  false test-adv-gemm
  ['] matmul-f16-f32            s" f16.portable"           1 false false test-adv-gemm
  ['] gemm-bf16-f32-raw         s" bf16.gemm.raw"          4 true  true  test-adv-gemm
  ['] gemm-f16-f32-raw          s" f16.gemm.raw"           4 false true  test-adv-gemm
  ['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.gemm_b4_pw"   4 true  true  test-adv-gemm
  ['] r002-f16-gemm-b4-pw-raw   s" f16.r002.gemm_b4_pw"    4 false true  test-adv-gemm
  ['] r002-bf16-gemm-l1tile-raw s" bf16.r002.gemm_l1tile"  4 true  true  test-adv-gemm
  ['] r002-f16-gemm-l1tile-raw  s" f16.r002.gemm_l1tile"   4 false true  test-adv-gemm
  ['] r002-gemm-bf16-raw        s" bf16.r002.gemm_raw"     8 true  true  test-adv-gemm
  ['] r002-gemm-f16-raw         s" f16.r002.gemm_raw"      8 false true  test-adv-gemm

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

  ['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw" true  2 7 16   test-exceptional
  ['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw" true  5 33 1033 test-exceptional
  ['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.gemm_raw" true  8 33 2055 test-exceptional
  ['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"  false 2 7 16   test-exceptional
  ['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"  false 5 33 1033 test-exceptional
  ['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.gemm_raw"  false 8 33 2055 test-exceptional

  ." 009I5C_NUM_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
  ."  canary_bad=" g-cbad @ . ." bytes_differ=" g-dbad @ .
  g-fail @ 0<> if ."  status=FAIL" cr mark 1 (bye) then
  ."  status=PASS" cr mark 0 (bye) ;

run-all bye
