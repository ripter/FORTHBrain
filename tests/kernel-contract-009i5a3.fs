\ Model-free contract and real worker-dispatch regressions.
require ../src/f16-native.fs
require ../src/bf16-native.fs
require ../src/model-native.fs
require ../src/gemm-native.fs

: check ( flag message-a message-u -- ) rot if 2drop else exception throw then ;

: test-mv ( W X Y M K -- ) 2drop 2drop drop ;
: test-raw ( W X Y B M K ldy -- ) 2drop 2drop 2drop drop ;
: test-mm ( W X Y B M K -- ) 2drop 2drop 2drop ;
: unqualified-mm ( W X Y B M K -- ) test-mm ;
Create test-record /kernel-contract allot
test-record /kernel-contract erase
test-record ' test-mv ' test-raw ' test-mm TIER-ALT-ROWLOOP contract-qualify-pair
test-record ' test-mv ' test-raw ' test-mm ' test-mm 0 TIER-ALT-ROWLOOP contract-publish-tokens
test-record ' test-mv 0 0 contract-publish-actual
test-record 0 1 1 0 0 0 1 contract-publish-props
test-record s" gemv-bf16-f32-forth-fused2" s" diagnostic only" contract-publish-names

: test-eligible? ( -- flag ) test-record ['] test-mv ['] test-mm contract-pair-eligible? ;
: try-relabel ( -- ) test-record CONTRACT-GEMV ['] test-mv TIER-FUSED2 contract-qualify-kernel ;

test-eligible? 0= s" B4: diagnostic name cannot enable rowloop" check
TIER-ALT-ROWLOOP contract-profile!
test-eligible? s" B5: qualified rowloop enabled by explicit profile" check
TIER-EXPERIMENTAL test-record contract-tier-field !
test-eligible? 0= s" B3: experimental pair refused under active profile" check
TIER-FUSED2 test-record contract-tier-field !
test-eligible? 0= s" C5: relabelled record refused" check
' try-relabel catch 0<> s" C5: conflicting qualification refused" check
TIER-ALT-ROWLOOP test-record contract-tier-field !
test-record ' test-mv ' unqualified-mm contract-pair-eligible? 0=
s" B1: undeclared direct GEMM refused" check
0 test-record contract-pool-safe !
test-eligible? 0= s" D3: unsafe gate refused" check
1 test-record contract-pool-safe !
0 test-record contract-worker-invariant !
test-eligible? 0= s" D4: worker-variant gate refused" check
contract-profile-clear

\ The fixture uses sentinels for dispatch shape/address checking only; no
\ arithmetic kernel is falsely qualified. Guards bracket the maximum output.
Create weights 100 288 * 2 * 16 + allot
Create activations 2 288 * 4 * allot
Create output-buffer 100 2 * 4 * 48 + allot
: W-base ( -- W ) weights 15 + -16 and ;
: Y-base ( -- Y ) output-buffer 31 + -16 and ;
Variable selected
Variable rec
Variable rows
Variable cols
Variable batch
Variable W-offset
Variable Y-offset
Variable calls
Variable expected-calls
Variable expected-byte
Variable parts

: stamp-mv ( W X Y M K -- )
  { W X Y M K }
  1 calls atomic+!@ drop Y M 4 * $31 fill ;
: stamp-inline ( W X Y B M K -- )
  { W X Y B M K }
  1 calls atomic+!@ drop Y B M * 4 * $62 fill ;
: stamp-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 calls atomic+!@ drop
  B 0 do Y i ldy * 4 * + M 4 * $93 fill loop ;

: invoke ( -- )
  W-base W-offset @ + activations Y-base Y-offset @ +
  batch @ rows @ cols @ selected @ execute ;
: all-bytes? ( addr size byte -- flag )
  { addr size byte }
  size 0 do addr i + c@ byte <> if false unloop exit then loop true ;
: verify-output ( -- )
  Y-base Y-offset @ + { Y }
  batch @ rows @ * 4 * { bytes }
  Y 8 - 8 $a5 all-bytes? s" prefix guard" check
  Y bytes expected-byte @ all-bytes? s" complete output extent" check
  Y bytes + 8 $a5 all-bytes? s" suffix guard" check ;
: try-dispatch ( expect-calls byte -- )
  expected-byte ! expected-calls !
  output-buffer 100 2 * 4 * 48 + $a5 fill 0 calls !
  depth ['] invoke catch 0<> expected-calls @ 0= = swap depth 2 - =
  s" stack balanced after dispatch" check
  s" expected dispatch status" check
  calls @ expected-calls @ = s" exact invocation count" check
  pool-busy @ pool-row-plan-active @ or 0= s" pool released with no stale plan" check
  verify-output ;
: refused ( -- ) 0 $a5 try-dispatch ;

: empty-first ( tid nw M -- r0 count )
  { tid nw M } tid 1 = if 0 M else M 0 then ;
: partition-once ( tid nw M -- r0 count )
  1 parts atomic+!@ drop partition-align4 ;

: check-family ( record gemv-slot gemm-op K -- )
  { record slot mm K }
  record rec ! mm selected ! K cols ! 0 Y-offset ! 0 W-offset !
  ['] stamp-mv slot !
  rec @ ['] stamp-raw ['] stamp-inline contract-publish-gemm-tokens
  2 batch ! 64 rows ! 1 $62 try-dispatch
  66 rows ! 2 $93 try-dispatch
  ['] partition-uniform pool-set-partitioner
  1 rec @ contract-m-parity !
  7 rows ! refused 1 batch ! refused
  8 rows ! 1 $31 try-dispatch
  66 rows ! refused 2 batch ! refused
  68 rows ! 2 $93 try-dispatch 1 batch ! 2 $31 try-dispatch
  ['] empty-first pool-set-partitioner 1 $31 try-dispatch 2 batch ! 1 $93 try-dispatch
  0 rec @ contract-m-parity !
  ['] partition-align4 pool-set-partitioner ;

2 pool-init
kernel-contract-q8 pool-q8-kernel ' pool-gemm-q8_0 32 check-family
kernel-contract-f16 pool-f16-kernel ' pool-gemm-f16 1 check-family
kernel-contract-bf16 pool-bf16-kernel ' pool-gemm-bf16 1 check-family

: check-align ( record gemm-op K -- )
  { record mm K }
  record rec ! mm selected ! K cols !
  16 rec @ contract-min-align-field !
  1 batch ! 8 rows ! 2 W-offset ! refused
  0 W-offset ! 4 Y-offset ! 1 $31 try-dispatch
  0 Y-offset ! 66 rows !
  ['] partition-uniform pool-set-partitioner refused 2 batch ! refused
  ['] partition-once pool-set-partitioner
  0 parts ! 2 $93 try-dispatch parts @ 2 = s" GEMM checked each range once" check
  0 parts ! 1 batch ! 2 $31 try-dispatch parts @ 2 = s" GEMV checked each range once" check
  0 rec @ contract-min-align-field ! ;
kernel-contract-q8 ' pool-gemm-q8_0 32 check-align
kernel-contract-f16 ' pool-gemm-f16 1 check-align
kernel-contract-bf16 ' pool-gemm-bf16 1 check-align

kernel-contract-q8 rec !
\ Adapt the public GEMV ABI to the fixture's invocation word.
: direct-mv ( W X Y B M K -- ) rot drop pool-gemv-q8_0 ;
' direct-mv selected !
8 rows ! 1 batch ! 32 cols !
16 rec @ contract-min-align-field ! 2 W-offset ! refused
0 W-offset ! 0 rec @ contract-min-align-field !
256 rec @ contract-min-k ! 8 rec @ contract-k-blk !
224 cols ! refused 288 cols ! refused 256 cols ! 1 $31 try-dispatch
' pool-gemm-q8_0 selected !
2 batch ! 224 cols ! refused 288 cols ! refused 256 cols ! 1 $62 try-dispatch
0 rec @ contract-min-k ! 0 rec @ contract-k-blk ! 32 cols !
1 rec @ contract-max-b ! refused
' gemm-q8_0-q8_0-forth-neon selected ! refused
0 rec @ contract-max-b !
' pool-gemm-q8_0 selected ! 68 rows !
0 rec @ contract-worker-invariant ! refused 1 batch ! refused
1 rec @ contract-worker-invariant ! 0 rec @ contract-pool-safe ! refused
2 batch ! refused
pool-destroy
depth 0= s" test data stack clean" check
." 009I5A3_CONTRACT_OK" cr bye
