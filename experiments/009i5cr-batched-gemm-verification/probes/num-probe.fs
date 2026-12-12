\ FORTHBrain 009I.5C.R — INDEPENDENT numerical-contract verification probe.
\
\ Independent of the 009I.5C archive harness: own deterministic weight and
\ activation generators, own guard/canary layout, own comparison and accounting,
\ own negative control kernel, own negative self-tests. Production code is NOT
\ modified; only production words are invoked.
\
\ Reference incumbent = the actual production raw GEMM kernels
\   gemm-bf16-f32-raw / gemm-f16-f32-raw (gemv-*-f32-forth-fused2 for B=1).
\
\ INJECT env: absent/0 = normal, 1 = corrupt one guard canary,
\             2 = flip one output ULP. Modes 1 and 2 MUST exit 1.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

s" apple-arm64" backend-load s" apple backend loaded" check

Variable v-cases 0 v-cases !
Variable v-fails 0 v-fails !
Variable v-cbad  0 v-cbad !
Variable v-dbad  0 v-dbad !
Variable v-stack 0 v-stack !
Variable inject-mode   0 inject-mode !
Variable v-trace 0 v-trace !
Variable inject-armed  0 inject-armed !

: init-inject ( -- )
  s" INJECT" getenv dup 0= if 2drop exit then
  0 0 2swap >number nip 0= if
    d>s dup inject-mode ! 0<> if 1 inject-armed ! then
  else
    2drop
  then ;
: init-trace ( -- )
  s" VTRACE" getenv dup 0= if 2drop exit then 2drop 1 v-trace ! ;
init-inject
init-trace

\ ---------------------------------------------------------------------------
\ Independent deterministic generator (32-bit xorshift)
\ ---------------------------------------------------------------------------
Variable v-rng  $1F2E3D4C v-rng !
: v-seed ( u -- ) dup 0= if drop $1F2E3D4C then v-rng ! ;
: v-next ( -- u )
  v-rng @ 13 lshift v-rng @ xor
  dup 7 rshift xor
  dup 17 lshift xor
  dup v-rng !
  $9E3779B9 xor ;

: v-bf16 ( -- u16 )   \ exponent field clamped to [0x70,0x8F] => finite
  v-next $7FFFFFFF and
  dup $7F800000 and $70000000 < if drop $70000000 then
  dup $7F800000 and $8F000000 > if drop $8F000000 then
  16 rshift $FFFF and ;
: v-f16 ( -- u16 )    \ exponent field clamped to [8,20] => finite
  v-next $7FFFFFFF and
  dup $7C000000 and $20000000 < if drop $20000000 then
  dup $7C000000 and $50000000 > if drop $50000000 then
  16 rshift $FFFF and ;

: v-fill-w ( W n bf16? -- ) { W n bf16? }
  n 0 ?do bf16? if v-bf16 else v-f16 then W i 2 * + w! loop ;
: v-fill-x ( X n -- ) { X n }
  n 0 ?do
    v-next $7FFFFFFF and
    dup $7F800000 and $3F000000 < if drop $3F000000 then
    dup $7F800000 and $41000000 > if drop $41000000 then
    X i 4 * + l!
  loop ;

64 constant GUARD
$A5 constant GUARD-BYTE
: guard-fill ( a n -- ) GUARD-BYTE fill ;
: guard-bad ( a n -- bad ) { a n } 0 { b }
  n 0 ?do a i + c@ GUARD-BYTE <> if b 1+ to b then loop b ;
: bytes-diff ( a b n -- cnt ) { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

\ ---------------------------------------------------------------------------
\ Independent negative control: binary32-accumulating BF16 GEMV.
\ Deliberately violates the binary64 accumulation contract; used only to prove
\ that the adversarial fixtures below genuinely discriminate.
\ ---------------------------------------------------------------------------
Create v-scr 4 allot
Create v-acc 4 allot
: v-bf16>f32 ( u16 -- ) ( F: -- r ) 16 lshift v-scr l! v-scr sf@ ;
: v-wrong-f32acc-gemv ( W x y M K -- )
  { W x y M K } K 2 * { rb }
  M 0 ?do
    0e0 v-acc sf!
    K 0 ?do
      W j rb * + i 2 * + w@ v-bf16>f32
      x i 4 * + sf@
      f* v-acc sf@ f+ v-acc sf!
    loop
    v-acc sf@ y i 4 * + sf!
  loop ;

\ ---------------------------------------------------------------------------
\ Core guarded comparison case
\ ---------------------------------------------------------------------------
: v-case ( cxt rxt na nu bf16? B M K ldy woff xoff -- )
  { cxt rxt na nu bf16? B M K ldy woff xoff }
  M K 2 * *   { wsz }
  B K * 4 *   { xsz }
  B ldy * 4 * { ysz }
  wsz GUARD 2 * + woff + allocate throw { wb }
  xsz GUARD 2 * + xoff + allocate throw { xb }
  ysz GUARD 2 * +        allocate throw { yb }
  ysz                     allocate throw { yref }
  wb GUARD guard-fill  wb GUARD woff + wsz + + GUARD guard-fill
  xb GUARD guard-fill  xb GUARD xoff + xsz + + GUARD guard-fill
  yb GUARD guard-fill  yb GUARD ysz + + GUARD guard-fill
  wb GUARD + woff + { W }
  xb GUARD + xoff + { X }
  yb GUARD +        { Y }
  v-trace @ if ." V_TRACE " na nu type ."  B=" B . ."  M=" M . ."  K=" K .
    ."  ldy=" ldy . cr flushout then
  $C0FFEE11 v-seed
  W M K * bf16? v-fill-w
  X B K * v-fill-x
  Y    ysz $5A fill
  yref ysz $5A fill
  depth { d0 } fdepth { fd0 }
  W X yref B M K ldy rxt execute
  v-trace @ if ." V_TRACE_REF_DONE " na nu type cr flushout then
  W X Y    B M K ldy cxt execute
  v-trace @ if ." V_TRACE_CAND_DONE " na nu type cr flushout then
  depth d0 <> fdepth fd0 <> or if 1 v-stack +! 1 v-fails +!
    ." V_STACK_FAIL kernel=" na nu type cr flushout then
  inject-armed @ inject-mode @ 1 = and if
    wb GUARD woff + wsz + + dup c@ $A5 xor swap c!  0 inject-armed ! then
  inject-armed @ inject-mode @ 2 = and ysz 0> and if
    Y dup l@ 1 xor swap l!  0 inject-armed ! then
  wb GUARD guard-bad
  wb GUARD woff + wsz + + GUARD guard-bad +
  xb GUARD guard-bad +
  xb GUARD xoff + xsz + + GUARD guard-bad +
  yb GUARD guard-bad +
  yb GUARD ysz + + GUARD guard-bad + { cbad }
  yref Y ysz bytes-diff { dbad }
  1 v-cases +!  cbad v-cbad +!  dbad v-dbad +!
  cbad 0<> dbad 0<> or if 1 v-fails +!
    ." V_FAIL kernel=" na nu type ."  B=" B . ." M=" M . ." K=" K .
    ."  ldy=" ldy . ."  woff=" woff . ."  xoff=" xoff .
    ."  cbad=" cbad . ."  dbad=" dbad . cr flushout then
  wb free throw xb free throw yb free throw yref free throw ;

\ ---------------------------------------------------------------------------
\ Adversarial binary64 cancellation fixtures (independent construction)
\   W row: k<8 -> +1.0 ; k>=K-8 -> -1.0 ; else 0.0625
\   X row: k<8 or k>=K-8 -> 2^24 ; else 0.25
\   Exact result = (K-16) * 0.015625
\     K=264 -> 3.875   (same target value as the 009I.5C fixture)
\     K=520 -> 7.875   (independent variant)
\   A binary32 accumulator loses every 0.015625 term once the running sum
\   reaches 2^27 (ulp 16.0) and returns 0.
\ ---------------------------------------------------------------------------
: u16-bf16-p1 $3F80 ;  : u16-bf16-m1 $BF80 ;  : u16-bf16-s $3D80 ;
: u16-f16-p1  $3C00 ;  : u16-f16-m1  $BC00 ;  : u16-f16-s  $2C00 ;

: fill-adv ( W X B M K bf16? -- ) { W X B M K bf16? }
  M 0 ?do
    K 0 ?do
      i 8 < if bf16? if u16-bf16-p1 else u16-f16-p1 then
      else i K 8 - >= if bf16? if u16-bf16-m1 else u16-f16-m1 then
        else bf16? if u16-bf16-s else u16-f16-s then then then
      W j K 2 * * + i 2 * + w!
    loop
  loop
  B 0 ?do
    K 0 ?do
      i 8 < i K 8 - >= or if 16777216e0 else 0.25e0 then
      X j K 4 * * + i 4 * + sf!
    loop
  loop ;

: v-adv ( xt na nu B bf16? M K raw? expect -- )
  { xt na nu B bf16? M K raw? expect }
  M K 2 * *   allocate throw { W }
  B K * 4 *   allocate throw { X }
  B M * 4 *   allocate throw { Y }
  W X B M K bf16? fill-adv
  Y B M * 4 * 0 fill
  depth { d0 } fdepth { fd0 }
  raw? if W X Y B M K M xt execute else W X Y B M K xt execute then
  depth d0 <> fdepth fd0 <> or if 1 v-stack +! 1 v-fails +!
    ." V_STACK_FAIL adv=" na nu type cr flushout then
  0 { nbad }
  B M * 0 ?do Y i 4 * + l@ expect <> if nbad 1+ to nbad then loop
  1 v-cases +!
  nbad 0<> if 1 v-fails +! then
  ." V_ADV kernel=" na nu type ."  B=" B . ."  M=" M . ."  K=" K .
  ."  expected_u32=" expect hex. ."  got_u32=" Y l@ hex.
  ."  mismatches=" nbad . cr flushout
  W free throw X free throw Y free throw ;

: v-adv-ctrl ( na nu M K expect -- ) { na nu M K expect }
  M K 2 * * allocate throw { W }
  K 4 *     allocate throw { X }
  M 4 *     allocate throw { Y }
  W X 1 M K true fill-adv
  Y M 4 * 0 fill
  W X Y M K v-wrong-f32acc-gemv
  0 { nbad }
  M 0 ?do Y i 4 * + l@ expect <> if nbad 1+ to nbad then loop
  1 v-cases +!
  \ The control MUST mismatch; that is what makes the fixture adversarial.
  nbad 0= if 1 v-fails +!
    ." V_CTRL_NOT_ADVERSARIAL kernel=" na nu type cr flushout then
  ." V_ADV_CTRL kernel=" na nu type ."  M=" M . ."  K=" K .
  ."  expected_u32=" expect hex. ."  got_u32=" Y l@ hex.
  ."  mismatches=" nbad . cr flushout
  W free throw X free throw Y free throw ;

\ ---------------------------------------------------------------------------
\ Sweeps
\ ---------------------------------------------------------------------------
Create v-bs-raw  0 , 1 , 2 , 3 , 4 , 5 , 8 ,
Create v-bs-disp 0 , 1 , 2 , 3 , 4 , 5 , 8 , 9 , 16 ,
Create v-ms  0 , 1 , 2 , 7 , 31 , 32 , 33 , 64 , 65 ,
Create v-ks-raw  0 , 1 , 7 , 8 , 9 , 15 , 16 , 17 , 33 , 513 , 1023 , 1024 ,
                1025 , 1032 , 1033 , 5120 , 5121 , 6144 , 8200 , 16384 ,
Create v-ks-disp 0 , 1 , 7 , 8 , 9 , 15 , 16 , 17 , 33 , 513 , 1023 , 1024 ,
                1025 , 1032 , 1033 , 5120 , 5121 , 6144 , 8200 , 16384 , 16385 ,

Variable sB  Variable sM  Variable sK

: v-sweep ( cxt rxt na nu bf16? bs ks nb nk -- ) { cxt rxt na nu bf16? bs ks nb nk }
  0 { n }
  nb 0 ?do
    bs i cells + @ sB !
    9 0 ?do
      v-ms i cells + @ sM !
      nk 0 ?do
        ks i cells + @ sK !
        cxt rxt na nu bf16? sB @ sM @ sK @ sM @ 0 0 v-case
        n 1+ to n
      loop
    loop
  loop
  \ non-trivial ldy > M, unaligned W+2 / X+4, and a larger odd M
  cxt rxt na nu bf16? 5 33 1033 40 2 4 v-case   n 1+ to n
  cxt rxt na nu bf16? 4 65 8200 72 2 4 v-case   n 1+ to n
  cxt rxt na nu bf16? 8 33 5120 96 2 4 v-case   n 1+ to n
  cxt rxt na nu bf16? 8 1025 5120 1025 0 0 v-case  n 1+ to n
  ." V_SWEEP kernel=" na nu type ."  cases=" n .
  ."  cum_fails=" v-fails @ . cr flushout ;

\ ---------------------------------------------------------------------------
\ B=1 GEMV parity against the production fused2 GEMV
\ ---------------------------------------------------------------------------
: v-b1 ( cxt gxt na nu bf16? M K -- ) { cxt gxt na nu bf16? M K }
  M K 2 * * allocate throw { W }
  K 4 *     allocate throw { X }
  M 4 *     allocate throw { Y1 }
  M 4 *     allocate throw { Y2 }
  $5EED0001 v-seed
  W M K * bf16? v-fill-w
  X K v-fill-x
  Y1 M 4 * 0 fill  Y2 M 4 * 0 fill
  W X Y1 M K gxt execute
  W X Y2 1 M K M cxt execute
  Y1 Y2 M 4 * bytes-diff { dbad }
  1 v-cases +!  dbad v-dbad +!
  dbad 0<> if 1 v-fails +! then
  ." V_B1 kernel=" na nu type ."  M=" M . ."  K=" K . ."  dbad=" dbad . cr flushout
  W free throw X free throw Y1 free throw Y2 free throw ;

\ ---------------------------------------------------------------------------
\ Exceptional-value parity (NaN / +-Inf / -0.0 / subnormal / max finite)
\ ---------------------------------------------------------------------------
Create exc-bf16 $7FC1 , $7F80 , $FF80 , $8000 , $0001 , $7F7F , $3F80 , $BF80 ,
Create exc-f16  $7E01 , $7C00 , $FC00 , $8000 , $0001 , $7BFF , $3C00 , $BC00 ,
Create exc-f32  $7FC00001 , $7F800000 , $FF800000 , $80000000 ,
                $00000001 , $7F7FFFFF , $3F800000 , $BF800000 ,

: v-exc ( cxt rxt na nu bf16? B M K -- ) { cxt rxt na nu bf16? B M K }
  M K 2 * * allocate throw { W }
  B K * 4 * allocate throw { X }
  B M * 4 * allocate throw { Y }
  B M * 4 * allocate throw { Yr }
  M 0 ?do K 0 ?do
    j 3 * i + 7 and cells bf16? if exc-bf16 else exc-f16 then + @
    W j K 2 * * + i 2 * + w!
  loop loop
  B 0 ?do K 0 ?do
    j 5 * i + 7 and cells exc-f32 + @
    X j K 4 * * + i 4 * + l!
  loop loop
  Y B M * 4 * 0 fill  Yr B M * 4 * 0 fill
  W X Yr B M K M rxt execute
  W X Y  B M K M cxt execute
  Yr Y B M * 4 * bytes-diff { dbad }
  1 v-cases +!  dbad v-dbad +!
  dbad 0<> if 1 v-fails +! then
  ." V_EXC kernel=" na nu type ."  B=" B . ."  M=" M . ."  K=" K .
  ."  dbad=" dbad . cr flushout
  W free throw X free throw Y free throw Yr free throw ;

\ ---------------------------------------------------------------------------
\ Run
\ ---------------------------------------------------------------------------
Create exp-a 4 allot
Create exp-b 4 allot

: v-run ( -- )
." V_BEGIN" cr flushout

3.875e0 exp-a sf!  7.875e0 exp-b sf!

\ --- adversarial fixtures, target 3.875 (K=264) --------------------------------
s" CTRL.wrong.f32acc" 8 264 exp-a l@ v-adv-ctrl
['] matmul-bf16-f32           s" bf16.portable"      1 true  8 264 false exp-a l@ v-adv
['] matmul-f16-f32            s" f16.portable"       1 false 8 264 false exp-a l@ v-adv
['] gemm-bf16-f32-raw         s" bf16.incumbent"     4 true  8 264 true  exp-a l@ v-adv
['] gemm-f16-f32-raw          s" f16.incumbent"      4 false 8 264 true  exp-a l@ v-adv
['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.b4_pw"    4 true  8 264 true  exp-a l@ v-adv
['] r002-f16-gemm-b4-pw-raw   s" f16.r002.b4_pw"     4 false 8 264 true  exp-a l@ v-adv
['] r002-bf16-gemm-l1tile-raw s" bf16.r002.l1tile"   4 true  8 264 true  exp-a l@ v-adv
['] r002-f16-gemm-l1tile-raw  s" f16.r002.l1tile"    4 false 8 264 true  exp-a l@ v-adv
['] r002-gemm-bf16-raw        s" bf16.r002.dispatch" 8 true  8 264 true  exp-a l@ v-adv
['] r002-gemm-f16-raw         s" f16.r002.dispatch"  8 false 8 264 true  exp-a l@ v-adv

\ --- adversarial fixtures, target 7.875 (K=520, independent variant) -----------
s" CTRL.wrong.f32acc" 8 520 exp-b l@ v-adv-ctrl
['] gemm-bf16-f32-raw         s" bf16.incumbent"     8 true  8 520 true  exp-b l@ v-adv
['] gemm-f16-f32-raw          s" f16.incumbent"      8 false 8 520 true  exp-b l@ v-adv
['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.b4_pw"    8 true  8 520 true  exp-b l@ v-adv
['] r002-f16-gemm-b4-pw-raw   s" f16.r002.b4_pw"     8 false 8 520 true  exp-b l@ v-adv
['] r002-bf16-gemm-l1tile-raw s" bf16.r002.l1tile"   8 true  8 520 true  exp-b l@ v-adv
['] r002-f16-gemm-l1tile-raw  s" f16.r002.l1tile"    8 false 8 520 true  exp-b l@ v-adv
['] r002-gemm-bf16-raw        s" bf16.r002.dispatch" 8 true  8 520 true  exp-b l@ v-adv
['] r002-gemm-f16-raw         s" f16.r002.dispatch"  8 false 8 520 true  exp-b l@ v-adv

\ --- domain sweeps (direct raw kernels: B<=8, K<=16384) ------------------------
['] r002-bf16-gemm-b4-pw-raw  ['] gemm-bf16-f32-raw s" bf16.r002.b4_pw"  true
  v-bs-raw v-ks-raw 7 20 v-sweep
['] r002-bf16-gemm-l1tile-raw ['] gemm-bf16-f32-raw s" bf16.r002.l1tile" true
  v-bs-raw v-ks-raw 7 20 v-sweep
['] r002-f16-gemm-b4-pw-raw   ['] gemm-f16-f32-raw  s" f16.r002.b4_pw"   false
  v-bs-raw v-ks-raw 7 20 v-sweep
['] r002-f16-gemm-l1tile-raw  ['] gemm-f16-f32-raw  s" f16.r002.l1tile"  false
  v-bs-raw v-ks-raw 7 20 v-sweep

\ --- dispatcher sweeps (includes B>8 and K>16384 fallback regimes) -------------
['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.dispatch" true
  v-bs-disp v-ks-disp 9 21 v-sweep
['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.dispatch"  false
  v-bs-disp v-ks-disp 9 21 v-sweep

\ --- B=1 GEMV parity ---------------------------------------------------------
['] r002-gemm-bf16-raw ['] gemv-bf16-f32-forth-fused2 s" bf16.r002.dispatch" true  65 1033 v-b1
['] r002-gemm-f16-raw  ['] gemv-f16-f32-forth-fused2  s" f16.r002.dispatch"  false 65 1033 v-b1
['] r002-gemm-bf16-raw ['] gemv-bf16-f32-forth-fused2 s" bf16.r002.dispatch" true  1025 5120 v-b1
['] r002-gemm-f16-raw  ['] gemv-f16-f32-forth-fused2  s" f16.r002.dispatch"  false 1025 5120 v-b1

\ --- exceptional values ------------------------------------------------------
['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.dispatch" true  2 7  16   v-exc
['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.dispatch" true  5 33 1033 v-exc
['] r002-gemm-bf16-raw ['] gemm-bf16-f32-raw s" bf16.r002.dispatch" true  8 33 2055 v-exc
['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.dispatch"  false 2 7  16   v-exc
['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.dispatch"  false 5 33 1033 v-exc
['] r002-gemm-f16-raw  ['] gemm-f16-f32-raw  s" f16.r002.dispatch"  false 8 33 2055 v-exc

." V_SUMMARY cases=" v-cases @ . ."  fails=" v-fails @ .
."  guard_bad=" v-cbad @ . ."  bytes_differ=" v-dbad @ .
."  stack_fail=" v-stack @ .
v-fails @ 0<> if ."  status=FAIL" cr flushout 1 (bye) then
."  status=PASS" cr flushout 0 (bye) ;
v-run
bye
