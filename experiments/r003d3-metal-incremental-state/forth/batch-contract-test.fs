\ R003.D.2 batch contract gate, precondition enforcement, and adversarial
\ Q8_0 projection validation (against portable binary64 reference).

require ../../../forthbrain.fs
require ../../../tests/test-paths.fs
fb-test-qwen08b$ 64 fb-load
fb-use-metal

: check ( flag a u -- ) rot if 2drop else exception throw then ;

\ --- 1. Contract tier & profile gating tests (model-free) ---
: dummy-mv ( W X Y M K -- ) 2drop 2drop drop ;
: dummy-mm ( W X Y B M K -- ) 2drop 2drop 2drop ;
: try-qualify-exp ( -- )
  kernel-contract-q8 CONTRACT-GEMV ['] dummy-mv TIER-EXPERIMENTAL contract-qualify-kernel ;
: try-profile-exp ( -- )
  TIER-EXPERIMENTAL contract-profile! ;

: test-contract-gates ( -- )
  ['] try-qualify-exp catch 0<> s" TIER-EXPERIMENTAL must not be qualifiable" check
  ['] try-profile-exp catch 0<> s" TIER-EXPERIMENTAL profile must be refused" check

  \ Publish experimental Metal contract against real (metal-gemv)/(metal-gemm)
  contract-profile-clear
  mt-publish-metal-batch-contract
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) contract-pair-eligible?
    s" TIER-METAL-FUSED2-EXP eligible when explicit profile active" check

  \ Without explicit profile, Metal pair must fail closed
  contract-profile-clear
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) contract-pair-eligible? 0=
    s" TIER-METAL-FUSED2-EXP refused without explicit profile" check
  contract-gate-fail-code @ GATE-FAIL-TIER =
    s" gate reports GATE-FAIL-TIER without profile" check

  \ contract-clear-metal-profile must clear Metal profile, NOT rowloop profile
  TIER-METAL-FUSED2-EXP contract-profile!
  contract-clear-metal-profile
  kernel-contract-profile @ 0= s" contract-clear-metal-profile clears Metal profile" check
  TIER-ALT-ROWLOOP contract-profile!
  contract-clear-metal-profile
  kernel-contract-profile @ TIER-ALT-ROWLOOP = s" contract-clear-metal-profile preserves rowloop" check
  contract-profile-clear

  \ TIER-EXPERIMENTAL record must remain ineligible even if Metal profile active
  TIER-METAL-FUSED2-EXP contract-profile!
  TIER-EXPERIMENTAL kernel-contract-q8 contract-tier-field !
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) contract-pair-eligible? 0=
    s" TIER-EXPERIMENTAL still refused under Metal profile" check
  contract-profile-clear

  \ Restore valid Metal contract + profile for precondition checks
  mt-publish-metal-batch-contract
  s" R003D2_CONTRACT_GATES_OK" type cr ;

\ --- 2. Dispatch preconditions & adversarial Q8_0 projections ---
Create adv-fbuf 4 allot
Create adv-ref-w  64 112 * 34 * allot   \ max M=64, K=3584 (112 blocks)
Create adv-ref-x  16 112 * 34 * allot   \ max B=16, K=3584
Create adv-y-ref  16 64 * 4 * 32 + allot
Create adv-y-gpu  16 64 * 4 * 32 + allot
Create adv-y-rep  16 64 * 4 * 32 + allot
Create adv-y-b4   16 64 * 4 * 32 + allot

: adv-f32>f16 ( -- u16 ) ( F: r -- )
  adv-fbuf sf!  adv-fbuf l@ { bits }
  bits 16 rshift $8000 and { s }
  bits 23 rshift $ff and 127 - 15 + { exp }
  bits $7fffff and 13 rshift { mant }
  exp 0<= if s exit then
  exp 31 >= if s $7c00 or exit then
  s exp 10 lshift or mant or ;

\ Pattern modes: 0=mixed LCG, 1=alternating +-127 w/ negative scales,
\                2=large/subnormal/zero scales, 3=exact cancellation
: adv-fill-q8 ( addr nblocks mode seed -- )
  { addr nb mode seed | st blk }
  seed to st
  nb 0 ?do
    addr i 34 * + to blk
    mode case
      0 of
        st 1103515245 * 12345 + $7fffffff and to st
        st 16 rshift 7 and 1+ s>f 32e f/
        st 20 rshift 1 and if fnegate then
        adv-f32>f16 blk w!
        32 0 ?do
          st 1103515245 * 12345 + $7fffffff and to st
          st 16 rshift $ff and 128 -  blk 2 + i + c!
        loop
      endof
      1 of
        i 1 and if $bc00 else $3c00 then blk w! \ -1.0 / +1.0 in fp16
        32 0 ?do
          i 1 and if -127 else 127 then blk 2 + i + c!
        loop
      endof
      2 of
        i 4 mod case
          0 of $0000 endof  \ +0.0
          1 of $0001 endof  \ min positive subnormal fp16 (5.96e-8)
          2 of $5000 endof  \ 32.0
          3 of $c400 endof  \ -4.0
        endcase blk w!
        32 0 ?do
          i 3 mod 0= if 127 else i 3 mod 1 = if -128 else 1 then then
          blk 2 + i + c!
        loop
      endof
      3 of
        $3800 blk w! \ +0.5
        32 0 ?do
          i 16 < if 100 else -100 then blk 2 + i + c!
        loop
      endof
    endcase
  loop ;

: adv-canary-ok? ( base bytes -- flag )
  { base bytes }
  16 0 do
    base i + c@ $a5 <> if false unloop exit then
    base 16 + bytes + i + c@ $5a <> if false unloop exit then
  loop
  true ;

FVariable adv-ma
FVariable adv-mr
FVariable adv-mmag
: adv-check-gates ( ref gpu count K mode -- )
  { ref gpu count K mode | ok }
  true to ok
  0e adv-ma f!
  0e adv-mr f!
  0e adv-mmag f!
  count 0 ?do
    ref i 4 * + sf@ { F: rv }
    gpu i 4 * + sf@ { F: gv }
    gv gv f= 0= if false to ok then
    rv fabs adv-mmag f@ fmax adv-mmag f!
    gv rv f- fabs { F: d }
    d adv-ma f@ fmax adv-ma f!
    rv fabs 1e fmax { F: denom }
    d denom f/ adv-mr f@ fmax adv-mr f!
  loop
  adv-mr f@ 1e-4 f> if false to ok then
  \ Extreme-magnitude mode 2 (scale=32.0, |ref|~1e10): 1 binary32 ULP exceeds
  \ K*1e-5; verify scaled-rel <= 1e-4 and <= 1 binary32 ULP (2e-7 rel), plus
  \ native CPU agreement printed separately.
  mode 2 = if
    adv-mr f@ 2e-7 f> if false to ok then
  else
    K s>f 1e-5 f* 1e-4 fmax { F: alim }
    adv-ma f@ alim f> if false to ok then
  then
  ok 0= if
    ." FAIL mode=" mode . ." K=" K . ." count=" count .
    ." max_ref=" adv-mmag f@ f. ." max_abs=" adv-ma f@ f. ." max_rel=" adv-mr f@ f. cr
    s" adversarial projection gate failed" exception throw
  then ;

: adv-run-case ( B M K mode -- )
  { B M K mode | bytes }
  K 5 rshift M * { nw }
  K 5 rshift B * { nx }
  B M * 4 * to bytes
  adv-ref-w nw mode 1337 adv-fill-q8
  adv-ref-x nx mode 7331 adv-fill-q8
  adv-y-ref 16 $a5 fill  adv-y-ref 16 + bytes + 16 $5a fill
  adv-y-gpu 16 $a5 fill  adv-y-gpu 16 + bytes + 16 $5a fill
  adv-y-rep 16 $a5 fill  adv-y-rep 16 + bytes + 16 $5a fill
  adv-y-b4  16 $a5 fill  adv-y-b4  16 + bytes + 16 $5a fill

  adv-ref-w adv-ref-x adv-y-ref 16 + B M K matmul-q8_0-q8_0-scalar

  metal-use-b1
  adv-ref-w adv-ref-x adv-y-gpu 16 + B M K (metal-gemm)
  adv-ref-w adv-ref-x adv-y-rep 16 + B M K (metal-gemm)
  adv-y-gpu bytes adv-canary-ok? s" gpu canary intact" check
  adv-y-gpu 16 + bytes adv-y-rep 16 + bytes compare 0= s" gpu repeatable" check

  \ Compare b4 vs b1 bit-identity
  metal-use-b4
  adv-ref-w adv-ref-x adv-y-b4 16 + B M K (metal-gemm)
  adv-y-b4 bytes adv-canary-ok? s" b4 canary intact" check
  adv-y-gpu 16 + bytes adv-y-b4 16 + bytes compare 0= s" b4 byte-identical to b1" check
  metal-use-b1

  \ Check against independent portable binary64 reference
  adv-y-ref 16 + adv-y-gpu 16 + B M * K mode adv-check-gates
  mode 2 = B 16 = and K 3584 = and if
    ." ADV_EXTREME mode=2 B=16 M=" M 0 .r ."  K=" K 0 .r
    ."  max_ref=" adv-mmag f@ f. ."  max_abs=" adv-ma f@ f.
    ."  max_rel=" adv-mr f@ f. cr
  then
  mt-release-weights ;

: try-odd-m ( -- )  adv-ref-w adv-ref-x adv-y-gpu 16 + 2 3 32 (metal-gemm) ;
: try-small-k ( -- ) adv-ref-w adv-ref-x adv-y-gpu 16 + 2 4 16 (metal-gemm) ;
: try-bad-k ( -- )  adv-ref-w adv-ref-x adv-y-gpu 16 + 2 4 48 (metal-gemm) ;
: try-over-b ( -- ) adv-ref-w adv-ref-x adv-y-gpu 16 + 17 4 32 (metal-gemm) ;

: test-preconditions ( -- )
  ['] try-odd-m   catch 0<> s" odd M rejected (m-parity=1)" check
  ['] try-small-k catch 0<> s" K<32 rejected (min-k=32)" check
  ['] try-bad-k   catch 0<> s" K%32!=0 rejected (k-blk=1)" check
  ['] try-over-b  catch 0<> s" B=17 rejected (max-b=16)" check
  s" R003D2_PRECONDITIONS_OK" type cr ;

: run-adv-suite ( -- )
  \ Test exact, partial, and max batches across odd/even block counts & all 4 modes
  test-preconditions
  \ B = 1, 2, 3, 4, 7, 8, 16 on K = 32, 64, 96, 1024, 3584 (M = 8 for speed)
  4 0 ?do
    1  8   32 i adv-run-case
    2  8   64 i adv-run-case
    3  8   96 i adv-run-case
    4  8  128 i adv-run-case
    7  8   96 i adv-run-case
    8  8 1024 i adv-run-case
    16 8 1024 i adv-run-case
    16 4 3584 i adv-run-case
  loop
  fb-close
  fb-gpu-live-buffers 0= s" zero leaked buffers" check
  fb-gpu-live-groups 0= s" zero leaked groups" check
  s" R003D2_ADVERSARIAL_OK" type cr ;

test-contract-gates
run-adv-suite
depth 0= s" stack balanced" check
fdepth 0= s" fstack balanced" check
." R003D2_BATCH_CONTRACT_TEST_OK" cr bye