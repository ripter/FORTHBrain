\ FORTHBrain 009I.5A — Group A3/A4 acceptance (raw-xt coupling resolution).
\
\ A3: a replacement pooled GEMM kernel published in a record must actually be used
\     for M > 64 AND for M <= 64 (sentinel appears in both regimes). Pre-change this
\     fails for M > 64, because src/gemm-native.fs hardcoded `['] gemm-*-raw`.
\ A4: the raw token is used only for M > 64 and the single token only for M <= 64
\     (distinct sentinel patterns), proving raw and single are never conflated.
\
\ Uses the load pattern of tests/gemm-native-009i4d.fs (native modules, no backend).

require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/model-native.fs
require ../../../src/gemm-native.fs
require ../../../src/kernel-contract.fs

Variable fails 0 fails !

: check ( flag a u -- ) rot if 2drop else
  cr ." 009I.5A CHECK FAIL: " type cr
  1 fails +! then ;

\ ---------- sentinel kernels ----------
\ raw token signature: ( W X Y B M K ldy -- )  -> fills the whole Y region with $A5.
\ The pooled raw path passes M = per-worker row slice, so the sentinel fills the
\ full 96-row extent (B * 96 * 4 bytes) to cover every slice regardless of split.
: sentinel-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  Y B 96 * 4 * $A5 fill ;
\ single token signature: ( W X Y B M K -- )  -> fills the whole Y buffer with $5A
: sentinel-single ( W X Y B M K -- )
  { W X Y B M K }
  Y B M * 4 * $5A fill ;

Create wbuf 4096 allot
Create xbuf 4096 allot
Create ybuf 8192 allot

: all-bytes? ( addr n byte -- flag )
  { addr n byte }
  n 0= if true exit then
  true { ok }
  n 0 ?do
    addr i + c@ byte <> if false to ok leave then
  loop
  ok ;

\ publish a test record on the bf16 family slot with the two sentinels.
: publish-sentinel-bf16 ( -- )
  kernel-contract-bf16
  ['] sentinel-raw ['] sentinel-raw ['] sentinel-single ['] sentinel-single 0 TIER-FUSED2
  contract-publish-tokens
  kernel-contract-bf16 0 1 1 0 0 0 1 contract-publish-props
  kernel-contract-bf16 s" sentinel-raw" s" sentinel-single" contract-publish-names ;

: run-a34 ( -- )
  \ M > 64 (96): raw sentinel ($A5) must appear; single sentinel ($5A) must not.
  wbuf xbuf ybuf 2 96 16 pool-gemm-bf16
  ybuf 2 96 * 4 * $A5 all-bytes? s" A3 raw sentinel present for M>64" check
  ybuf 2 96 * 4 * $5A all-bytes? 0= s" A3 single sentinel absent for M>64" check

  \ M <= 64 (32): single sentinel ($5A) must appear; raw sentinel ($A5) must not.
  wbuf xbuf ybuf 2 32 16 pool-gemm-bf16
  ybuf 2 32 * 4 * $5A all-bytes? s" A3 single sentinel present for M<=64" check
  ybuf 2 32 * 4 * $A5 all-bytes? 0= s" A4 raw sentinel absent for M<=64" check ;

30000 pool-set-spin
2 pool-init
publish-sentinel-bf16
run-a34
pool-destroy

fails @ 0= s" 009I.5A A34: zero failures" check
: a34-exit ( -- ) fails @ 0<> if 1 (bye) then ;
a34-exit
." 009I5A_A34_OK" cr
bye