\ FORTHBrain 009I.5A — Group B/C/D acceptance tests (synthetic records).
\
\ Unit-level validation of the kernel-contract record semantics from R002.C Step 1
\ (production-integration-architecture.md section 2). Synthetic records verified
\ through the contract core words; deterministic and binding-independent.
\
\ Exit criterion: every check passes; any failure -> exception -> exit status 1.

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs
require ../../../src/model-native.fs
require ../../../src/backends.fs
require ../../../src/kernel-contract.fs

Variable fails 0 fails !

: check ( flag a u -- ) rot if 2drop else
  cr ." 009I.5A CHECK FAIL: " type cr
  1 fails +! then ;

\ ---------- synthetic kernel tokens (never executed) ----------
: fake-gemv-a ( W x y M K -- ) 2drop 2drop 2drop ;
: fake-gemm-a ( W X Y B M K -- ) 2drop 2drop 2drop 2drop 2drop 2drop ;
: fake-gemm-raw-a ( W X Y B M K ldy -- ) 2drop 2drop 2drop 2drop 2drop 2drop 2drop ;
: fake-gemv-b ( W x y M K -- ) 2drop 2drop 2drop ;
: fake-gemm-b' ( W X Y B M K -- ) 2drop 2drop 2drop 2drop 2drop 2drop ;
: fake-gemv-c ( W x y M K -- ) 2drop 2drop 2drop ;

Create rec-test 16 cells allot

: publish-test ( tier bc wi pool mparity mink maxb align -- )
  { tier bc wi ps mp mk mx al }
  rec-test ['] fake-gemv-a ['] fake-gemm-raw-a ['] fake-gemm-a ['] fake-gemm-a 2 tier
  contract-publish-tokens
  rec-test al bc wi mp mk mx ps
  contract-publish-props
  rec-test s" test-gemv-a" s" test-gemm-a"
  contract-publish-names ;

contract-profile-clear

\ ---------- B2 : incomplete record (zero raw token) fails closed ----------
rec-test 16 cells 0 fill
\ publish a full record, then publish an incomplete variant with raw = 0
rec-test ' fake-gemv-a ' fake-gemm-raw-a ' fake-gemm-a ' fake-gemm-a 2 TIER-FUSED2
contract-publish-tokens
rec-test 0 1 1 0 0 0 1 contract-publish-props
rec-test s" test-gemv-a" s" test-gemm-a" contract-publish-names
rec-test contract-gemm-raw-xt 0 swap !   \ zero the raw token
rec-test ' fake-gemv-a ' fake-gemm-a
contract-pair-eligible? 0= s" B2 zero raw token fails closed" check

\ ---------- B3 : TIER-EXPERIMENTAL never batch-eligible ----------
TIER-EXPERIMENTAL 1 1 1 0 0 0 0 publish-test
rec-test ' fake-gemv-a ' fake-gemm-a
contract-pair-eligible? 0= s" B3 experimental tier never batch-eligible" check

\ ---------- B4/B5 : ALT-ROWLOOP requires explicit profile ----------
TIER-ALT-ROWLOOP 1 1 1 0 0 0 0 publish-test
rec-test ' fake-gemv-a ' fake-gemm-a
contract-pair-eligible? 0= s" B4 ALT-ROWLOOP refused without profile" check
TIER-ALT-ROWLOOP contract-profile!
rec-test ' fake-gemv-a ' fake-gemm-a
contract-pair-eligible? s" B5 ALT-ROWLOOP eligible under explicit profile" check
contract-profile-clear
TIER-EXPERIMENTAL ' contract-profile! catch 0<> s" experimental profile not selectable" check
drop

\ ---------- B1 : custom / undeclared tokens refused ----------
TIER-FUSED2 1 1 1 0 0 0 0 publish-test
rec-test ' fake-gemv-a ' fake-gemm-b'
contract-pair-eligible? 0= s" B1 custom gemm refused" check
rec-test ' fake-gemv-c ' fake-gemm-a
contract-pair-eligible? 0= s" B1 custom gemv refused" check

\ ---------- C5 : pair spanning two records is refused ----------
\ The gate reads ONE record per family. An op pair whose gemv comes from record A
\ and whose gemm comes from a different record can never be eligible.
rec-test 16 cells 0 fill
rec-test ' fake-gemv-b ' fake-gemm-raw-a ' fake-gemm-b' ' fake-gemm-b' 2 TIER-FUSED2
contract-publish-tokens
rec-test 0 1 1 0 0 0 1 contract-publish-props
rec-test s" test-gemv-b" s" test-gemm-b" contract-publish-names
rec-test ' fake-gemv-a ' fake-gemm-b'
contract-pair-eligible? 0= s" C5 mixed-record pair refused" check

\ ---------- D3 : pool-safe? = false refuses the gate ----------
TIER-FUSED2 1 1 0 0 0 0 0 publish-test
rec-test ' fake-gemv-a ' fake-gemm-a
contract-pair-eligible? 0= s" D3 pool-safe=false refuses gate" check

\ ---------- D4 : worker-invariant? = false refuses the gate ----------
TIER-FUSED2 1 0 1 0 0 0 0 publish-test
rec-test ' fake-gemv-a ' fake-gemm-a
contract-pair-eligible? 0= s" D4 worker-invariant=false refuses gate" check

\ ---------- C1/C3/C4/C2 : dispatch-time precondition enforcement ----------
: publish-dispatch ( mparity mink maxb align -- )
  { mp mk mx al }
  rec-test ['] fake-gemv-a ['] fake-gemm-raw-a ['] fake-gemm-a ['] fake-gemm-a 2 TIER-FUSED2
  contract-publish-tokens
  rec-test al 1 1 mp mk mx 1 contract-publish-props ;

\ C1/C3/C4/C2 helpers: expect-ok passes if dispatch returns; expect-throw passes if
\ dispatch throws (refuses).
: expect-ok ( rec B M K W -- ) contract-check-dispatch ;
: expect-throw ( rec B M K W -- flag ) ['] contract-check-dispatch catch 0<> ;

\ C1 — even-M precondition (m-parity = 1)
1 0 0 0 publish-dispatch
rec-test 2 8  1024 8 expect-ok
true s" C1 even M permitted" check
rec-test 2 7  1024 8 expect-throw s" C1 odd M dispatch refused" check

\ C3 — min-k precondition
0 4 0 0 publish-dispatch
rec-test 1 3 64 8 expect-ok
true s" C3 K >= min-k permitted" check
0 8 0 0 publish-dispatch
rec-test 1 3 64 8 expect-ok
true s" C3 K above min-k permitted" check
rec-test 1 3 4 8 expect-throw s" C3 K below min-k refused" check

\ C4 — batch cap
0 0 4 0 publish-dispatch
rec-test 3 3  64 8 expect-ok
true s" C4 B <= max-b permitted" check
rec-test 5 3  64 8 expect-throw s" C4 B > max-b refused" check

\ C2 — alignment precondition
0 0 0 16 publish-dispatch
rec-test 1 3 64 64 expect-ok
true s" C2 aligned W permitted" check
rec-test 1 3 64 63 expect-throw s" C2 unaligned W refused" check

\ restore a permissive FUSED2 record
TIER-FUSED2 1 1 1 0 0 0 0 publish-test

fails @ 0= s" 009I.5A BCD: zero failures" check

: bcd-exit ( -- ) fails @ 0<> if 1 (bye) then ;
bcd-exit
." 009I5A_BCD_OK" cr
bye