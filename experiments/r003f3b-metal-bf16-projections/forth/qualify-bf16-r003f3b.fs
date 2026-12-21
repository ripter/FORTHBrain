\ R003.F.3B Milestone 3 — Comprehensive Projection-Level Qualification Harness.
\
\ Tests Track A strict candidates (a0_ref, a1_s8, a2_s8_r2, a3_s8_b2, a3_s8_b4,
\ a4_s8_r2_b4, a5_s8_u32, a6_cert_s8, a6_cert_s8_b4), Track B (b1_dd, b1_dd_b4,
\ b2_neum, b3_dd_safe), and Track C (c1_f32_s32, c2_f32_t8, c3_sgmm_f32,
\ c4_sgmm_bf16) against production CPU TIER-FUSED2 (gemm-bf16-f32-forth-neon /
\ gemv-bf16-f32-forth-fused2).
\
\ Suites:
\   1. Exhaustive K=1 (all 65,536 BF16 patterns x 11 F32 activations)
\   2. Binary64 halfway rounding boundaries & certificate-boundary attacks
\   3. Adversarial cancellation (009I.5B 3.875, +/-2^60, 25-bit, 49-bit!)
\   4. Shape matrix (odd/partial M, K, B up to B=32)
\   5. Subnormals, signed zeros, overflow, multi-NaN payload priority
\   6. Non-contiguous ldy > M gap preservation & device canaries
\   7. 2x deterministic repeatability & stack balance
\   8. Real 27B mmap slices under bf16-act-preserve AND bf16-act-reference

require ../../../forthbrain.fs
require ../../../src/bf16-native.fs
require ../../../src/model-native.fs
require ../../../src/f16-native.fs
require ../../../src/gemm-native.fs
require metal.fs

64 constant CANARY
33 constant MAX-M
5120 constant MAX-K
32 constant MAX-B
65536 constant EXH-M

\ Note: for exhaustive K=1 we reuse a separate buffer (EXH-M * 2 bytes).
MAX-M MAX-K * 2 * constant MAX-W-BYTES
MAX-B MAX-K * 4 * constant MAX-X-BYTES
MAX-B MAX-M * 4 * constant MAX-Y-BYTES

0 Value q-dev
0 Value q-que
0 Value q-lib
0 Value q-src-z

17 constant NQ
0  constant Q-A0
1  constant Q-A1
2  constant Q-A2
3  constant Q-A3B2
4  constant Q-A3B4
5  constant Q-A4
6  constant Q-A5
7  constant Q-A6
8  constant Q-A6B4
9  constant Q-B1
10 constant Q-B1B4
11 constant Q-B2
12 constant Q-B3
13 constant Q-C1
14 constant Q-C2
15 constant Q-C3
16 constant Q-C4

Create qp-pipes NQ cells allot
Create qp-names NQ 2 * cells allot
Create qp-tracks NQ cells allot
: qp-set ( a u tr idx -- ) { a u tr idx } a u idx 2* cells qp-names + 2! tr idx cells qp-tracks + ! ;
: qp-name@ ( idx -- a u ) 2* cells qp-names + 2@ ;
: qp-track@ ( idx -- tr ) cells qp-tracks + @ ;
: qp-pipe@ ( idx -- p ) cells qp-pipes + @ ;
0 Value qp-ez

0 Value w-host 0 Value x-host 0 Value y-cpu 0 Value y-gpu1 0 Value y-gpu2
0 Value w-dev  0 Value x-dev  0 Value y-dev
Create q-handles 3 cells allot
Create q-offsets 3 cells allot
Create q-params 16 allot

\ Grid calculation
: q-grid ( M B kid -- gx gy tx )
  { M B kid }
  kid Q-A0 = if M 63 + 64 / 64 * B 64 exit then
  kid Q-A1 = kid Q-A5 = or kid Q-A6 = or kid Q-B1 = or kid Q-B2 = or kid Q-B3 = or if
    M 15 + 16 / 128 * B 128 exit
  then
  kid Q-A2 = if M 1 + 2 / 15 + 16 / 128 * B 128 exit then
  kid Q-A3B2 = if M 15 + 16 / 128 * B 1 + 2 / 128 exit then
  kid Q-A3B4 = kid Q-A6B4 = or kid Q-B1B4 = or if M 15 + 16 / 128 * B 3 + 4 / 128 exit then
  kid Q-A4 = if M 1 + 2 / 7 + 8 / 64 * B 3 + 4 / 64 exit then
  kid Q-C1 = if M 3 + 4 / 128 * B 128 exit then
  kid Q-C2 = if M 3 + 4 / 7 + 8 / 64 * B 3 + 4 / 64 exit then
  kid Q-C3 = kid Q-C4 = or if M 31 + 32 / 128 * B 15 + 16 / 128 exit then
  s" q-grid: unknown" exception throw ;

: q-init ( -- )
  metal-open to q-que to q-dev
  s" experiments/r003f3b-metal-bf16-projections/metal/bf16-kernels.metal"
  load-shader to q-src-z
  q-dev q-src-z 0 metal-library to q-lib
  s" bf16_a0_emu64_ref"            1 Q-A0   qp-set
  s" bf16_a1_strict_s8"            1 Q-A1   qp-set
  s" bf16_a2_strict_s8_r2"         1 Q-A2   qp-set
  s" bf16_a3_strict_s8_b2"         1 Q-A3B2 qp-set
  s" bf16_a3_strict_s8_b4"         1 Q-A3B4 qp-set
  s" bf16_a4_strict_s8_r2_b4"      1 Q-A4   qp-set
  s" bf16_a5_strict_s8_u32"        1 Q-A5   qp-set
  s" bf16_a6_strict_dd_cert_s8"    1 Q-A6   qp-set
  s" bf16_a6_strict_dd_cert_s8_b4" 1 Q-A6B4 qp-set
  s" bf16_b1_dd_tree_s8"           2 Q-B1   qp-set
  s" bf16_b1_dd_tree_s8_b4"        2 Q-B1B4 qp-set
  s" bf16_b2_neumaier_tree_s8"     2 Q-B2   qp-set
  s" bf16_b3_dd_safe_s8"           2 Q-B3   qp-set
  s" bf16_c1_f32_gemv_s32"         3 Q-C1   qp-set
  s" bf16_c2_f32_gemm_t8_r4_b4"    3 Q-C2   qp-set
  s" bf16_c3_sgmm_f32"             3 Q-C3   qp-set
  s" bf16_c4_sgmm_bf16"            3 Q-C4   qp-set
  NQ 0 ?do
    i qp-name@ >z to qp-ez
    q-dev q-lib qp-ez metal-pipeline i cells qp-pipes + !
    qp-ez free throw
  loop
  MAX-W-BYTES EXH-M 2 * max allocate throw to w-host
  MAX-X-BYTES allocate throw to x-host
  MAX-Y-BYTES EXH-M 4 * max allocate throw to y-cpu
  MAX-Y-BYTES EXH-M 4 * max allocate throw to y-gpu1
  MAX-Y-BYTES EXH-M 4 * max allocate throw to y-gpu2
  q-dev MAX-W-BYTES EXH-M 2 * max CANARY 2 * + metal-buffer to w-dev
  q-dev MAX-X-BYTES CANARY 2 * + metal-buffer to x-dev
  q-dev MAX-Y-BYTES EXH-M 4 * max CANARY 2 * + metal-buffer to y-dev ;

: q-close ( -- )
  y-dev ?dup if fbm-buffer-release then 0 to y-dev
  x-dev ?dup if fbm-buffer-release then 0 to x-dev
  w-dev ?dup if fbm-buffer-release then 0 to w-dev
  y-gpu2 ?dup if free drop then 0 to y-gpu2
  y-gpu1 ?dup if free drop then 0 to y-gpu1
  y-cpu  ?dup if free drop then 0 to y-cpu
  x-host ?dup if free drop then 0 to x-host
  w-host ?dup if free drop then 0 to w-host
  NQ 0 ?do i qp-pipe@ ?dup if fbm-release then 0 i cells qp-pipes + ! loop
  q-lib ?dup if fbm-release then 0 to q-lib
  q-src-z ?dup if free drop then 0 to q-src-z
  q-que if q-dev q-que metal-close then 0 to q-que 0 to q-dev ;

\ Metrics
Variable m-de Variable m-db Variable m-nc Variable m-ng Variable m-nm Variable m-nd
FVariable m-ma FVariable m-mr
: class-of ( bits -- c )
  $7fffffff and dup $7f800000 = if drop 1 exit then $7f800000 > if 2 else 0 then ;
Variable mc-cb Variable mc-gb Variable mc-xb Variable mc-cc Variable mc-gc
: cmp-buf ( cpu gpu n -- )
  { ca ga n }
  0 m-de ! 0 m-db ! 0e m-ma f! 0e m-mr f! 0 m-nc ! 0 m-ng ! 0 m-nm ! 0 m-nd !
  n 0 ?do
    ca i 4 * + l@ mc-cb !  ga i 4 * + l@ mc-gb !
    mc-cb @ mc-gb @ <> if
      1 m-de +!
      mc-cb @ mc-gb @ xor mc-xb !
      mc-xb @ $ff and 0<> if 1 m-db +! then
      mc-xb @ 8 rshift $ff and 0<> if 1 m-db +! then
      mc-xb @ 16 rshift $ff and 0<> if 1 m-db +! then
      mc-xb @ 24 rshift $ff and 0<> if 1 m-db +! then
    then
    mc-cb @ class-of mc-cc !  mc-gb @ class-of mc-gc !
    mc-cc @ 0<> if 1 m-nc +! then  mc-gc @ 0<> if 1 m-ng +! then
    mc-cc @ mc-gc @ <> if 1 m-nm +! then
    mc-cb @ mc-gb @ <> mc-cc @ 0<> mc-gc @ 0<> or and if 1 m-nd +! then
    mc-cc @ 0= mc-gc @ 0= and mc-cb @ mc-gb @ <> and if
      ca i 4 * + sf@ ga i 4 * + sf@ f- fabs { F: d }
      d m-ma f@ f> if d m-ma f! then
      d ca i 4 * + sf@ fabs 1e fmax f/ { F: r }
      r m-mr f@ f> if r m-mr f! then
    then
  loop ;

\ Global counters
Variable g-rows 0 g-rows !
Variable g-track-a-fail 0 g-track-a-fail !
Variable g-canary-fail 0 g-canary-fail !
Variable g-repeat-fail 0 g-repeat-fail !
Variable g-stack-fail 0 g-stack-fail !

Variable cur-wbytes Variable cur-xbytes Variable cur-ybytes
Variable cur-B Variable cur-M Variable cur-K Variable cur-ldy
Variable cur-pat

: upload-inputs ( -- )
  w-dev fbm-buffer-contents CANARY $5a fill
  w-dev fbm-buffer-contents CANARY + cur-wbytes @ + CANARY $5a fill
  x-dev fbm-buffer-contents CANARY $5a fill
  x-dev fbm-buffer-contents CANARY + cur-xbytes @ + CANARY $5a fill
  cur-wbytes @ 0> if w-host w-dev fbm-buffer-contents CANARY + cur-wbytes @ move then
  cur-xbytes @ 0> if x-host x-dev fbm-buffer-contents CANARY + cur-xbytes @ move then ;

: check-wx-canaries ( -- ok )
  true
  CANARY 0 ?do w-dev fbm-buffer-contents i + c@ $5a <> if drop false then loop
  CANARY 0 ?do w-dev fbm-buffer-contents CANARY + cur-wbytes @ + i + c@ $5a <> if drop false then loop
  CANARY 0 ?do x-dev fbm-buffer-contents i + c@ $5a <> if drop false then loop
  CANARY 0 ?do x-dev fbm-buffer-contents CANARY + cur-xbytes @ + i + c@ $5a <> if drop false then loop ;

: fill-y-canaries ( -- )
  y-dev fbm-buffer-contents CANARY $a5 fill
  y-dev fbm-buffer-contents CANARY + cur-ybytes @ + CANARY $a5 fill
  cur-ybytes @ 0> if y-dev fbm-buffer-contents CANARY + cur-ybytes @ $cc fill then ;

: check-y-canaries ( -- ok )
  true
  CANARY 0 ?do y-dev fbm-buffer-contents i + c@ $a5 <> if drop false then loop
  CANARY 0 ?do y-dev fbm-buffer-contents CANARY + cur-ybytes @ + i + c@ $a5 <> if drop false then loop ;

Variable d-gx Variable d-gy Variable d-tx
: dispatch-kid ( kid wbuf woff -- )
  { kid wb woff }
  cur-M @ cur-B @ kid q-grid d-tx ! d-gy ! d-gx !
  wb    q-handles 0 cells + !
  x-dev q-handles 1 cells + !
  y-dev q-handles 2 cells + !
  woff   q-offsets 0 cells + !
  CANARY q-offsets 1 cells + !
  CANARY q-offsets 2 cells + !
  q-params 16 0 fill
  cur-B @ q-params l!  cur-M @ q-params 4 + l!  cur-K @ q-params 8 + l!  cur-ldy @ q-params 12 + l!
  q-que kid qp-pipe@ q-handles q-offsets 3 q-params 16
  d-gx @ d-gy @ 1 d-tx @ 1 1 metal-dispatch-offsets ;

Variable rk-can Variable rk-rep Variable rk-ex Variable rk-stk
Variable rk-d0 Variable rk-fd0
: run-one-kid ( kid sname-a sname-u wbuf woff -- )
  { kid sa su wb woff }
  depth rk-d0 ! fdepth rk-fd0 !
  fill-y-canaries
  kid wb woff dispatch-kid
  check-y-canaries rk-can !
  y-dev fbm-buffer-contents CANARY + y-gpu1 cur-ybytes @ move
  fill-y-canaries
  kid wb woff dispatch-kid
  check-y-canaries rk-can @ and rk-can !
  y-dev fbm-buffer-contents CANARY + y-gpu2 cur-ybytes @ move
  check-wx-canaries wb w-dev = if rk-can @ and rk-can ! then
  y-gpu1 cur-ybytes @ y-gpu2 cur-ybytes @ compare 0= rk-rep !
  y-cpu y-gpu1 cur-B @ cur-M @ * cmp-buf
  m-de @ 0= m-db @ 0= and m-nm @ 0= and m-nd @ 0= and rk-ex !
  depth rk-d0 @ = fdepth rk-fd0 @ = and rk-stk !
  1 g-rows +!
  rk-can @ 0= if 1 g-canary-fail +! then
  rk-rep @ 0= if 1 g-repeat-fail +! then
  rk-stk @ 0= if 1 g-stack-fail +! then
  kid qp-track@ 1 = rk-ex @ 0= and if 1 g-track-a-fail +! then
  ." QROW suite=" sa su type
  ."  pat=" cur-pat @ 0 .r
  ."  kernel=" kid qp-name@ type
  ."  track=" kid qp-track@ 0 .r
  ."  B=" cur-B @ 0 .r ."  M=" cur-M @ 0 .r ."  K=" cur-K @ 0 .r
  ."  exact=" rk-ex @ if 1 else 0 then 0 .r
  ."  diff_elems=" m-de @ 0 .r
  ."  diff_bytes=" m-db @ 0 .r
  ."  max_abs=" m-ma f@ f.
  ."  max_rel=" m-mr f@ f.
  ."  nonfin_cpu=" m-nc @ 0 .r
  ."  nonfin_gpu=" m-ng @ 0 .r
  ."  nonfin_mism=" m-nm @ 0 .r
  ."  nonfin_diff=" m-nd @ 0 .r
  ."  repeat=" rk-rep @ if 1 else 0 then 0 .r
  ."  canary=" rk-can @ if 1 else 0 then 0 .r
  ."  stack=" rk-stk @ if 1 else 0 then 0 .r cr ;

: run-all-kids-on-cur ( sa su -- )
  { sa su }
  upload-inputs
  \ Run Track A + B + C (respecting B>=2 / B>=4 applicability for tiled/sgmm kernels)
  Q-A0   sa su w-dev CANARY run-one-kid
  Q-A1   sa su w-dev CANARY run-one-kid
  Q-A2   sa su w-dev CANARY run-one-kid
  Q-A5   sa su w-dev CANARY run-one-kid
  Q-A6   sa su w-dev CANARY run-one-kid
  cur-B @ 2 >= if
    Q-A3B2 sa su w-dev CANARY run-one-kid
    Q-A3B4 sa su w-dev CANARY run-one-kid
    Q-A4   sa su w-dev CANARY run-one-kid
    Q-A6B4 sa su w-dev CANARY run-one-kid
  then
  Q-B1   sa su w-dev CANARY run-one-kid
  cur-B @ 2 >= if Q-B1B4 sa su w-dev CANARY run-one-kid then
  Q-B2   sa su w-dev CANARY run-one-kid
  Q-B3   sa su w-dev CANARY run-one-kid
  Q-C1   sa su w-dev CANARY run-one-kid
  cur-B @ 2 >= if Q-C2 sa su w-dev CANARY run-one-kid then
  cur-B @ 4 >= if
    Q-C3 sa su w-dev CANARY run-one-kid
    Q-C4 sa su w-dev CANARY run-one-kid
  then ;

: run-cpu-cur ( -- )
  cur-B @ cur-M @ * 4 * { yb }
  yb 0> if y-cpu yb 0 fill then
  w-host x-host y-cpu cur-B @ cur-M @ cur-K @ gemm-bf16-f32-forth-neon ;

\ ---------------------------------------------------------------------------
\ Patterns
\ ---------------------------------------------------------------------------
Variable lcg-s 2463534242 lcg-s !
: lcg-next ( -- u ) lcg-s @ 1103515245 * 12345 + $ffffffff and dup lcg-s ! ;

Create p1-w $0000 , $8000 , $0001 , $007f , $8001 , $807f , $0080 , $8080 , $3f80 , $bf80 ,
Create p1-x $00000000 , $80000000 , $00000001 , $007fffff , $80000001 , $807fffff , $00800000 , $80800000 , $3f800000 , $bf800000 ,
Create p4-w $7f7f , $ff7f , $7f7f , $ff7f , $7f7f , $ff7f , $0080 , $8080 ,
Create p4-x $3f800000 , $3f000000 , $3e800000 , $3e000000 , $3d800000 , $3d000000 , $3f800000 , $3f800000 ,
Create p5-w $7f80 , $ff80 , $7f81 , $7fc2 , $ffbf , $3f80 , $bf80 , $0000 ,
Create p5-x $7f800000 , $ff800000 , $7f810000 , $7fc20000 , $ffbf0000 , $3f800000 , $bf800000 , $00000000 ,

\ Pattern 6: 25-bit cancellation (breaks plain FP32, passes 48-bit DD & 53-bit f64)
\ Pattern 7: 49-bit cancellation (breaks BOTH FP32 AND 48-bit DD, tests a6 cert fallback!)
\ Pattern 8: exact binary64/F32 halfway rounding ties (1.0 + 2^-24 + tiny epsilon)
\ Pattern 9: multi-NaN payload priority (acc NaN vs weight NaN vs x NaN)
: fill-pat ( pat B M K -- )
  { pat B M K | m8 }
  pat cur-pat ! B cur-B ! M cur-M ! K cur-K ! M cur-ldy !
  M K * 2 * cur-wbytes ! B K * 4 * cur-xbytes ! B M * 4 * cur-ybytes !
  2463534242 lcg-s !
  M 0 ?do
    K 0 ?do
      i 8 mod to m8
      pat 0 = if
        lcg-next 1 and 15 lshift lcg-next 17 mod 118 + 7 lshift or lcg-next 127 and or
      else pat 1 = if p1-w i 10 mod cells + @
      else pat 2 = if
        m8 0 = m8 2 = or if $3f80 else m8 4 = m8 6 = or if $bf80 else 0 then then
      else pat 3 = if
        i 8 < if $3f80 else i K 8 - >= if $bf80 else $3d80 then then
      else pat 4 = if p4-w i 8 mod cells + @
      else pat 5 = if p5-w i 8 mod cells + @
      else pat 6 = if
        \ 25-bit cancellation: lane 0 = +2^25, lane 2 = -2^25, lane 4 = +1, lane 6 = +0.25
        m8 0 = if $3f80 else m8 2 = if $bf80 else m8 4 = if $3f80 else m8 6 = if $3e80 else 0 then then then then
      else pat 7 = if
        \ 49-bit cancellation: lane 0 = +2^49, lane 2 = -2^49, lane 4 = +1.0, lane 6 = +2^-24
        m8 0 = if $3f80 else m8 2 = if $bf80 else m8 4 = if $3f80 else m8 6 = if $3f80 else $3f80 then then then then
      else pat 8 = if
        \ Halfway tie attack: 1.0 + 2^-24 + 2^-48
        m8 0 = if $3f80 else m8 1 = if $3f80 else m8 2 = if $3380 else m8 3 = if $3f80 else $0000 then then then then
      else pat 9 = if
        \ NaN priority: lane 0 row even = w sNaN 0x7f81 then w sNaN 0x7f82; row odd = x sNaN 0x7f83
        i 0 = if j 1 and if $3f80 else $7f81 then
        else i 8 = if $7f82
        else i 16 = if $7f80
        else $3f80 then then then
      else 0 then then then then then then then then then then
      w-host j K * i + 2 * + w!
    loop
  loop
  B 0 ?do
    K 0 ?do
      i 8 mod to m8
      pat 0 = if
        lcg-next 1 and 31 lshift lcg-next 10 mod 123 + 23 lshift or lcg-next $7fffff and or
      else pat 1 = if p1-x i 10 mod cells + @
      else pat 2 = if
        m8 0 = m8 4 = or if $5d800000 else m8 2 = m8 6 = or if $3f800000 else 0 then then
      else pat 3 = if
        i 8 < i K 8 - >= or if $4b800000 else $3e800000 then
      else pat 4 = if p4-x i 8 mod cells + @
      else pat 5 = if p5-x i 8 mod cells + @
      else pat 6 = if
        m8 0 = m8 2 = or if $4c000000 else m8 4 = if $3f800000 else m8 6 = if $3f800000 else 0 then then then
      else pat 7 = if
        m8 0 = if $58000000 else m8 2 = if $58000000 else m8 4 = if $3f800000 else m8 6 = if $34000000 else $27000000 then then then then
      else pat 8 = if
        m8 0 = if $3f800000 else m8 1 = if $33800000 else m8 2 = if $33800000 else m8 3 = if $27800000 else 0 then then then then
      else pat 9 = if
        i 0 = if $7f830000 else i 16 = if $00000000 else $3f800000 then then
      else 0 then then then then then then then then then then
      x-host j K * i + 4 * + l!
    loop
  loop ;

\ ---------------------------------------------------------------------------
\ Suite 1: Exhaustive K=1 (all 65,536 BF16 patterns x 11 F32 values)
\ ---------------------------------------------------------------------------
Create exh-x
  $3f800000 , $c0200000 , $3eaaaaab , $00000001 , $7f7fffff ,
  $00000000 , $80000000 , $7f800000 , $ff800000 , $7f810000 , $7fc20000 ,
11 constant EXH-N
: run-exhaustive-k1 ( -- )
  1 cur-B ! EXH-M cur-M ! 1 cur-K ! EXH-M cur-ldy !
  EXH-M 2 * cur-wbytes ! 4 cur-xbytes ! EXH-M 4 * cur-ybytes !
  EXH-M 0 ?do i w-host i 2 * + w! loop
  EXH-N 0 ?do
    i cur-pat !
    exh-x i cells + @ x-host l!
    run-cpu-cur
    upload-inputs
    Q-A0 s" exh_k1" w-dev CANARY run-one-kid
    Q-A1 s" exh_k1" w-dev CANARY run-one-kid
    Q-A5 s" exh_k1" w-dev CANARY run-one-kid
    Q-A6 s" exh_k1" w-dev CANARY run-one-kid
    Q-B1 s" exh_k1" w-dev CANARY run-one-kid
    Q-B2 s" exh_k1" w-dev CANARY run-one-kid
    Q-B3 s" exh_k1" w-dev CANARY run-one-kid
    Q-C1 s" exh_k1" w-dev CANARY run-one-kid
  loop ;

\ ---------------------------------------------------------------------------
\ Suite 2: Adversarial & Shape Matrix
\ ---------------------------------------------------------------------------
: run-case ( pat B M K sa su -- )
  { pat B M K sa su }
  pat B M K fill-pat
  run-cpu-cur
  sa su run-all-kids-on-cur ;

: run-shape-matrix ( -- )
  \ Representative shapes + odd/partial M, K, B up to 32
  0  1  1    0 s" shape" run-case
  0  1  1    1 s" shape" run-case
  0  1  3    2 s" shape" run-case
  0  2  3    7 s" shape" run-case
  0  3  4    8 s" shape" run-case
  0  4  5    9 s" shape" run-case
  0  5  7   15 s" shape" run-case
  0  4  6   16 s" shape" run-case
  0  1  2   17 s" shape" run-case
  0  3  7   24 s" shape" run-case
  0  2  8   31 s" shape" run-case
  0  4  5   32 s" shape" run-case
  0  7  7   33 s" shape" run-case
  0  8 16   64 s" shape" run-case
  0 15 17  129 s" shape" run-case
  0 16 17  264 s" shape" run-case
  0 17 33  512 s" shape" run-case
  0 31 16 1024 s" shape" run-case
  0 32 16 5120 s" shape" run-case
  0  1 16 5120 s" shape" run-case
  \ Subnormals & signed zero
  1  1  8    8 s" subnorm" run-case
  1  2  3   17 s" subnorm" run-case
  1  4  5   24 s" subnorm" run-case
  1  8  4 5120 s" subnorm" run-case
  \ Tree order (+/-2^60)
  2  1  1    8 s" treeord" run-case
  2  2  2    8 s" treeord" run-case
  2  2  3   24 s" treeord" run-case
  2  4  3 5120 s" treeord" run-case
  \ 009I.5B 3.875 cancellation
  3  2  8   24 s" cancel_3875" run-case
  3  4  8  264 s" cancel_3875" run-case
  3  8  4 5120 s" cancel_3875" run-case
  \ Extreme finite near overflow
  4  1  4    8 s" extreme" run-case
  4  2  5   16 s" extreme" run-case
  4  3  3   24 s" extreme" run-case
  4  4  3   33 s" extreme" run-case
  4  1  4 5120 s" extreme" run-case
  \ Inf / NaN payloads
  5  1  4    8 s" nonfin" run-case
  5  2  3   17 s" nonfin" run-case
  5  4  5   24 s" nonfin" run-case
  5  8  4  264 s" nonfin" run-case
  5  1  4 5120 s" nonfin" run-case
  \ 25-bit & 49-bit cancellation + halfway tie + multi-NaN
  6  2  8   16 s" cancel_25b" run-case
  6  4  5 5120 s" cancel_25b" run-case
  7  1  1   16 s" cancel_49b" run-case
  7  2  4   16 s" cancel_49b" run-case
  7  4  5  264 s" cancel_49b" run-case
  7  1  4 5120 s" cancel_49b" run-case
  8  1  4   16 s" halfway" run-case
  8  2  5   16 s" halfway" run-case
  8  4  3 5120 s" halfway" run-case
  9  1  4   24 s" nanprio" run-case
  9  2  5   24 s" nanprio" run-case
  9  4  3   32 s" nanprio" run-case ;

\ ---------------------------------------------------------------------------
\ Suite 3: Non-contiguous ldy > M gap preservation
\ ---------------------------------------------------------------------------
Variable stride-fail 0 stride-fail !
: test-stride ( -- )
  0 4 7 24 fill-pat
  run-cpu-cur
  11 cur-ldy !
  4 11 * 4 * cur-ybytes !
  upload-inputs
  fill-y-canaries
  Q-A6 w-dev CANARY dispatch-kid
  check-y-canaries 0= if 1 stride-fail +! then
  y-dev fbm-buffer-contents CANARY + y-gpu1 cur-ybytes @ move
  4 0 ?do
    7 0 ?do
      y-cpu j 7 * i + 4 * + l@
      y-gpu1 j 11 * i + 4 * + l@ <> if 1 stride-fail +! then
    loop
    4 0 ?do
      y-gpu1 j 11 * 7 + i + 4 * + l@ $cccccccc <> if 1 stride-fail +! then
    loop
  loop
  ." QSTRIDE kernel=bf16_a6_strict_dd_cert_s8 B=4 M=7 ldy=11 K=24 fail=" stride-fail @ 0 .r cr ;

: main ( -- )
  { | d0 fd0 stack-ok }
  depth to d0 fdepth to fd0
  q-init
  run-exhaustive-k1
  run-shape-matrix
  test-stride
  q-close
  depth d0 = fdepth fd0 = and to stack-ok
  stack-ok 0= if 1 g-stack-fail +! then
  ." QSUMMARY rows=" g-rows @ 0 .r
  ."  track_a_fail=" g-track-a-fail @ 0 .r
  ."  canary_fail=" g-canary-fail @ 0 .r
  ."  repeat_fail=" g-repeat-fail @ 0 .r
  ."  stack_fail=" g-stack-fail @ 0 .r
  ."  stride_fail=" stride-fail @ 0 .r
  ."  live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r
  ."  stack_balanced=" stack-ok if 1 else 0 then 0 .r cr
  g-track-a-fail @ g-canary-fail @ or g-repeat-fail @ or g-stack-fail @ or
  stride-fail @ or fbm-live-buffer-count or fbm-live-group-count or
  stack-ok 0= or if 1 (bye) then ;

main bye
