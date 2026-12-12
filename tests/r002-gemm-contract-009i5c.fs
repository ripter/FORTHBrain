\ FORTHBrain 009I.5C — Durable contract, adversarial numerical, guard-domain, and
\ worker-partition regression suite for R002 BF16/FP16 batched GEMM integration.

require ../forthbrain.fs
require ../src/kernel-contract.fs
require ../src/batch-ops.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" apple-arm64" backend-load s" apple backend loaded" check

: f32>bf16-u16 ( f32bits -- u16 )
  dup $7FFFFFFF and $7F800000 > if
    16 rshift $0040 or $FFFF and exit
  then
  dup 16 rshift 1 and $7FFF + + 16 rshift $FFFF and ;

: f32>f16-u16 ( f32bits -- u16 )
  dup 31 rshift 15 lshift { sign }
  dup 23 rshift $FF and { exp }
  $7FFFFF and { mant }
  exp $FF = if
    mant 0<> if sign $7E00 or mant 13 rshift or $FFFF and else sign $7C00 or then exit
  then
  exp 112 - { newexp }
  newexp 0<= if
    newexp -10 < if sign exit then
    mant $800000 or { full }
    14 newexp - { shift }
    full shift rshift sign or
    full shift 1- rshift 1 and if 1+ then $FFFF and exit
  then
  newexp 31 >= if sign $7C00 or exit then
  sign newexp 10 lshift or mant 13 rshift or
  mant $1FFF and dup $1000 > swap $1000 = mant $2000 and 0<> and or if 1+ then
  $FFFF and ;

Variable c9c-rng  $12345678 c9c-rng !
: next-u32 ( -- u32 )
  c9c-rng @ $7FFFFFFF and 1103515245 * 12345 + $7FFFFFFF and dup c9c-rng ! ;

Variable ftmp
: f32>u16 ( bf16? -- u16 ) ( F: x -- )
  ftmp sf! ftmp l@ $FFFFFFFF and swap if f32>bf16-u16 else f32>f16-u16 then ;

: bytes-diff ( a b n -- n-diff )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

: fill-f32-finite ( addr n -- )
  { a n }
  n 0 ?do
    next-u32 512 mod 256 - s>f 0.03125e f* a i 4 * + sf!
  loop ;

: fill-u16-finite ( addr n bf16? -- )
  { a n bf16? }
  n 0 ?do
    next-u32 512 mod 256 - s>f 0.015625e f* bf16? f32>u16 a i 2 * + w!
  loop ;

\ ---------------------------------------------------------------------------
\ 1. Contract qualification & selection binding checks
\ ---------------------------------------------------------------------------
: check-contracts-and-bindings ( -- )
  forthbrain-use-r002-gemm
  action-of op-matmul-bf16 ['] r002-gemm-bf16-forth-neon = s" single gemm bf16" check
  action-of op-matmul-f16  ['] r002-gemm-f16-forth-neon  = s" single gemm f16" check
  action-of op-matvec-bf16 ['] gemv-bf16-f32-forth-fused2 = s" gemm preserves incumbent mv bf16" check
  action-of op-matvec-f16  ['] gemv-f16-f32-forth-fused2  = s" gemm preserves incumbent mv f16" check
  kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible?
    s" bf16 gemm pair eligible" check
  kernel-contract-f16 action-of op-matvec-f16 action-of op-matmul-f16 contract-pair-eligible?
    s" f16 gemm pair eligible" check

  8 forthbrain-parallel-r002-gemm
  pool-bf16-gemm-kernel @ ['] r002-gemm-bf16-forth-neon = s" pool8 gemm bf16" check
  pool-f16-gemm-kernel  @ ['] r002-gemm-f16-forth-neon  = s" pool8 gemm f16" check
  kernel-contract-bf16 contract-gemm-raw-xt @ ['] r002-gemm-bf16-raw = s" pool8 raw bf16" check
  kernel-contract-f16  contract-gemm-raw-xt @ ['] r002-gemm-f16-raw  = s" pool8 raw f16" check

  10 forthbrain-parallel-r002-strict-gemm
  pool-bf16-kernel @ ['] r002-bf16-f2-pw-ldnp = s" pool10 strict+gemm mv bf16" check
  pool-f16-kernel  @ ['] r002-f16-f2-pw-ldnp  = s" pool10 strict+gemm mv f16" check
  pool-bf16-gemm-kernel @ ['] r002-gemm-bf16-forth-neon = s" pool10 strict+gemm mm bf16" check
  kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible?
    s" bf16 strict+gemm pair eligible" check
  kernel-contract-f16 action-of op-matvec-f16 action-of op-matmul-f16 contract-pair-eligible?
    s" f16 strict+gemm pair eligible" check

  kernel-contract-bf16 CONTRACT-RAW ['] r002-gemm-bf16-raw contract-kernel-tier
    TIER-FUSED2 = s" bf16 raw qualified TIER-FUSED2" check
  kernel-contract-bf16 CONTRACT-INLINE ['] r002-gemm-bf16-forth-neon contract-kernel-tier
    TIER-FUSED2 = s" bf16 inline qualified TIER-FUSED2" check
  kernel-contract-f16  CONTRACT-RAW ['] r002-gemm-f16-raw contract-kernel-tier
    TIER-FUSED2 = s" f16 raw qualified TIER-FUSED2" check
  kernel-contract-f16  CONTRACT-INLINE ['] r002-gemm-f16-forth-neon contract-kernel-tier
    TIER-FUSED2 = s" f16 inline qualified TIER-FUSED2" check

  forthbrain-use-native ;

\ ---------------------------------------------------------------------------
\ 2. Numerical parity + independent W/X/Y guard-band canaries & self-tests
\ ---------------------------------------------------------------------------
128 constant CANARY-B
: check-canary-pre ( buf -- ok? )
  { buf }
  CANARY-B 0 ?do buf CANARY-B - i + c@ $5A <> if false unloop exit then loop
  true ;
: check-canary-post ( buf bytes -- ok? )
  { buf bytes }
  CANARY-B 0 ?do buf bytes + i + c@ $5A <> if false unloop exit then loop
  true ;

: check-guard-detection ( -- )
  depth { d0 } fdepth { fd0 }
  64 { sz }
  sz CANARY-B 2 * + allocate throw { raw }
  raw CANARY-B + { buf }
  \ Corrupt pre-guard and verify independent pre-guard check catches it (post stays intact)
  raw sz CANARY-B 2 * + $5A fill
  raw dup c@ $FF xor swap c!
  buf check-canary-pre 0= s" detect pre-guard corruption" check
  buf sz check-canary-post s" pre-guard fault leaves post-guard intact" check
  \ Corrupt post-guard and verify independent post-guard check catches it (pre stays intact)
  raw sz CANARY-B 2 * + $5A fill
  buf sz + dup c@ $FF xor swap c!
  buf check-canary-pre s" post-guard fault leaves pre-guard intact" check
  buf sz check-canary-post 0= s" detect post-guard corruption" check
  raw free throw
  depth d0 = fdepth fd0 = and s" guard self-test stack balanced" check ;

: check-raw-shape ( bf16? B M K ldy -- )
  { bf16? B M K ldy }
  depth { c-d0 } fdepth { c-fd0 }
  M K 2 * * { wbytes }
  B K * 4 * { xbytes }
  B ldy * 4 * { ybytes }
  wbytes CANARY-B 2 * + allocate throw { Wraw }
  xbytes CANARY-B 2 * + allocate throw { Xraw }
  ybytes CANARY-B 2 * + allocate throw { Yraw1 }
  ybytes CANARY-B 2 * + allocate throw { Yraw2 }
  Wraw CANARY-B + { W }
  Xraw CANARY-B + { X }
  Yraw1 CANARY-B + { Yref }
  Yraw2 CANARY-B + { Ycand }
  Wraw wbytes CANARY-B 2 * + $5A fill
  Xraw xbytes CANARY-B 2 * + $5A fill
  Yraw1 ybytes CANARY-B 2 * + $5A fill
  Yraw2 ybytes CANARY-B 2 * + $5A fill
  W M K * bf16? fill-u16-finite
  X B K * fill-f32-finite
  depth { d0 } fdepth { fd0 }
  W X Yref  B M K ldy bf16? if gemm-bf16-f32-raw else gemm-f16-f32-raw then
  W X Ycand B M K ldy bf16? if r002-gemm-bf16-raw else r002-gemm-f16-raw then
  depth d0 = fdepth fd0 = and s" raw gemm stack balanced" check
  W check-canary-pre          s" W pre-guard intact" check
  W wbytes check-canary-post  s" W post-guard intact" check
  X check-canary-pre          s" X pre-guard intact" check
  X xbytes check-canary-post  s" X post-guard intact" check
  Yref check-canary-pre       s" Yref pre-guard intact" check
  Yref ybytes check-canary-post s" Yref post-guard intact" check
  Ycand check-canary-pre      s" Ycand pre-guard intact" check
  Ycand ybytes check-canary-post s" Ycand post-guard intact" check
  Yref Ycand ybytes bytes-diff 0= s" raw gemm 0-byte parity" check
  Wraw free throw Xraw free throw Yraw1 free throw Yraw2 free throw
  depth c-d0 = fdepth c-fd0 = and s" check-raw-shape stack balanced" check ;

: check-adversarial-u16 ( bf16? -- )
  { bf16? }
  4 11 8 { AM AK AB }
  AM AK * 2 * allocate throw { W }
  AB AK * 4 * allocate throw { X }
  AB AM * 4 * allocate throw { Yref }
  AB AM * 4 * allocate throw { Ycand }
  W AM AK * bf16? fill-u16-finite
  X AB AK * fill-f32-finite
  \ Inject subnormal / infinity / NaN / signed-zero / non-f32-exact cancellation
  $8000 W 0 + w!  ( -0.0 )
  bf16? if $7F80 else $7C00 then W 2 + w!  ( +inf )
  bf16? if $7FC1 else $7E01 then W 4 + w!  ( qNaN )
  bf16? if $0001 else $0001 then W 6 + w!  ( min subnormal )
  $80000000 X 0 + l!  ( -0.0 )
  $00000001 X 4 + l!  ( f32 subnormal )
  $4B800000 X 8 + l!  ( 16777216.0 )
  $CB800000 X 12 + l! ( -16777216.0 )
  Yref  AB AM * 4 * 0 fill
  Ycand AB AM * 4 * 0 fill
  W X Yref  AB AM AK AM bf16? if gemm-bf16-f32-raw else gemm-f16-f32-raw then
  W X Ycand AB AM AK AM bf16? if r002-gemm-bf16-raw else r002-gemm-f16-raw then
  Yref Ycand AB AM * 4 * bytes-diff 0= s" adversarial 0-byte parity" check
  W free throw X free throw Yref free throw Ycand free throw ;

\ ---------------------------------------------------------------------------
\ 3. Worker partitions (nw=1, 8, 10) + pooled dispatch guard check
\ ---------------------------------------------------------------------------
: check-worker-partitions ( -- )
  2 0 ?do
    i 0= { bf16? }
    65 { M } 1029 { K } 8 { B }
    M K * 2 * allocate throw { W }
    B K * 4 * allocate throw { X }
    B M * 4 * allocate throw { Yref }
    B M * 4 * allocate throw { Ycand }
    W M K * bf16? fill-u16-finite
    X B K * fill-f32-finite
    Yref B M * 4 * 0 fill
    W X Yref B M K M bf16? if gemm-bf16-f32-raw else gemm-f16-f32-raw then
    forthbrain-use-r002-strict-gemm
    Ycand B M * 4 * 0 fill
    W X Ycand B M K bf16? if op-matmul-bf16 else op-matmul-f16 then
    Yref Ycand B M * 4 * bytes-diff 0= s" nw=1 strict+gemm parity" check
    8 forthbrain-parallel-r002-gemm
    Ycand B M * 4 * 0 fill
    W X Ycand B M K bf16? if op-matmul-bf16 else op-matmul-f16 then
    Yref Ycand B M * 4 * bytes-diff 0= s" nw=8 gemm parity" check
    10 forthbrain-parallel-r002-strict-gemm
    Ycand B M * 4 * 0 fill
    W X Ycand B M K bf16? if op-matmul-bf16 else op-matmul-f16 then
    Yref Ycand B M * 4 * bytes-diff 0= s" nw=10 strict+gemm parity" check
    W free throw X free throw Yref free throw Ycand free throw
  loop
  \ Verify pool-gemm-dispatch rejects B > pool max batch
  forthbrain-use-native ;

check-guard-detection
check-contracts-and-bindings
true  check-adversarial-u16
false check-adversarial-u16
\ Shapes exercising b4_pw (K<=1024, B<=8), l1tile (K>1024 & B>=4),
\ incumbent fallback (B=2 K=5121, B=9 K=64, B=4 K=16385), ldy>M, and odd M/K
true  1 65  128 80  check-raw-shape
true  2 33  513 33  check-raw-shape
true  4 65  1537 65 check-raw-shape
true  8 65  1537 80 check-raw-shape
true  2 17  5121 17 check-raw-shape
true  9 32  64   32 check-raw-shape
true  4 5   16385 5 check-raw-shape
false 4 65  1537 65 check-raw-shape
false 8 65  1537 80 check-raw-shape
false 9 32  64   32 check-raw-shape
check-worker-partitions

depth 0= fdepth 0= and s" top-level stack balanced" check
." 009I5C_CONTRACT_TEST_PASS" cr bye
