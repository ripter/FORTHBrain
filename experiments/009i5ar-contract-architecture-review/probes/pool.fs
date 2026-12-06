\ Loaded after forthbrain.fs from repository root with FORTHBRAIN_LIBDIR configured.
require ../../../src/qwen35-model.fs

: assert ( f a u -- ) rot if 2drop else exception throw then ;
Create weights 96 32 * 2 * 16 + allot
Create input-q8 2 34 * allot
Create input-u16 2 32 * 4 * allot
Create output-guard 96 2 * 4 * 8 + allot
Create oracle 96 2 * 4 * allot
: wbuf ( -- addr ) weights 15 + -16 and ;
: ybuf ( -- addr ) output-guard 4 + ;
2 constant batch-count
Variable family
Variable rowbytes
Variable selected-mm
Variable selected-oracle
Variable record
Variable slices
Variable expected-m
Variable current-k
Variable odd-slices
Variable misaligned-slices
: activations ( -- addr ) family @ 1 = if input-q8 else input-u16 then ;
: guard-output ( -- ) output-guard 96 2 * 4 * 8 + $a5 fill ;
: guards-ok ( -- f )
  output-guard l@ $a5a5a5a5 = ybuf expected-m @ 2 * 4 * + l@ $a5a5a5a5 = and ;

: sentinel ( Y B M ldy row-start tag -- )
  { Y B M ldy start tag }
  B 0 ?do
    M 0 ?do
      tag j 1000 * + start + i + Y j ldy * i + 4 * + l!
    loop
  loop ;

: review-inline ( W X Y B M K -- )
  { W X Y B M K }
  pool-busy @ 1 = s" inline ownership" assert
  W wbuf = X activations = and Y ybuf = and s" inline addresses" assert
  B batch-count = M expected-m @ = and K current-k @ = and s" inline dimensions" assert
  1 slices atomic+!@ drop
  Y B M M 0 family @ 10000 * 100000 + sentinel ;

: review-slice ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  pool-busy @ 1 = s" raw ownership" assert
  ldy expected-m @ = K current-k @ = and B batch-count = and s" raw ABI" assert
  X activations = s" input same across slices" assert
  W wbuf - rowbytes @ /mod swap 0= s" weight row offset" assert
  dup 4 * ybuf + Y = s" corresponding output row offset" assert
  dup M + ldy <= s" no row outside extent" assert
  M 1 and if 1 odd-slices atomic+!@ drop then
  W 15 and if 1 misaligned-slices atomic+!@ drop then
  >r 1 slices atomic+!@ drop
  Y B M ldy r> family @ 10000 * 200000 + sentinel ;

: verify-sentinel ( tag -- )
  family @ 10000 * + { tag }
  batch-count 0 do
    expected-m @ 0 do
      ybuf j expected-m @ * i + 4 * + l@ tag j 1000 * + i + =
      s" every output element has its own sentinel" assert
    loop
  loop
  guards-ok s" output guards intact" assert ;

: invoke ( -- )
  wbuf activations ybuf batch-count expected-m @ current-k @ selected-mm @ execute ;

: verify-native ( M -- )
  expected-m ! guard-output
  invoke
  wbuf activations oracle batch-count expected-m @ current-k @ selected-oracle @ execute
  ybuf expected-m @ 8 * oracle over compare 0= s" exact serial oracle on integer fixture" assert
  guards-ok s" restored native output guards" assert ;

: fixture ( u16-one -- )
  family @ 1 = if
    96 0 do $3c00 wbuf i 34 * + w! wbuf i 34 * + 2 + 32 1 fill loop
    2 0 do $3c00 input-q8 i 34 * + w! input-q8 i 34 * + 2 + 32 2 fill loop
    drop
  else
    96 32 * 0 do dup wbuf i 2 * + w! loop drop
    2 32 * 0 do $40000000 input-u16 i 4 * + l! loop
  then ;

: check-family ( id rec mm reference weight-one bytes-per-row -- )
  { id rec mm reference one rb }
  id family ! rec record ! mm selected-mm ! reference selected-oracle ! rb rowbytes !
  32 current-k !
  one fixture
  rec contract-gemm-raw-xt @ >r
  rec contract-gemm-single-xt @ >r
  rec ['] review-slice ['] review-inline contract-publish-gemm-tokens
  64 expected-m ! 0 slices ! guard-output invoke
  100000 verify-sentinel
  slices @ 1 = s" exactly one inline call" assert
  ." GEMM family=" id . ."  M=64 calls=" slices @ . ."  inline=1 canaries=1" cr
  67 expected-m ! 0 slices ! guard-output invoke
  200000 verify-sentinel
  slices @ 3 = s" all three worker slices ran" assert
  ." GEMM family=" id . ."  M=67 calls=" slices @ . ."  raw=1 ldy=67 canaries=1" cr
  r> r> swap rec -rot contract-publish-gemm-tokens
  64 verify-native 67 verify-native
  ." RESTORED family=" id . ."  exact_serial_oracle=1" cr ;

: inline-throw ( W X Y B M K -- ) 2drop 2drop 2drop -9421 throw ;
: worker-throw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  W wbuf <> if -9422 throw then
  W X Y B M K ldy review-slice ;
: nested ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  W wbuf = if
    gemm-j-raw-xt @ >r
    ['] invoke catch 0<> s" nested GEMM rejected" assert
    gemm-j-W @ wbuf = gemm-j-X @ activations = and gemm-j-Y @ ybuf = and
    gemm-j-raw-xt @ r> = and s" nested job did not overwrite outer job" assert
  then
  W X Y B M K ldy review-slice ;

: pool-exceptions ( -- )
  record @ contract-gemm-raw-xt @ >r
  record @ contract-gemm-single-xt @ >r
  action-of pool-slice-fn >r
  record @ ['] worker-throw ['] inline-throw contract-publish-gemm-tokens
  64 expected-m ! ['] invoke catch -9421 = s" exact inline throw" assert
  pool-busy @ 0= s" inline throw releases ownership" assert
  67 expected-m ! ['] invoke catch -9422 = s" exact worker throw" assert
  pool-busy @ 0= pool-worker-error @ 0= and s" worker throw drained and released" assert
  action-of pool-slice-fn r@ = s" slice action restored" assert
  ['] nested record @ contract-gemm-raw-xt !
  guard-output invoke 200000 verify-sentinel
  action-of pool-slice-fn r> = s" slice action restored after nested rejection" assert
  r> r> swap record @ -rot contract-publish-gemm-tokens
  67 verify-native
  ." POOL_ERRORS inline=-9421 worker=-9422 nesting=rejected actual_retry=exact" cr ;

: refused? ( -- f ) ['] invoke catch 0<> ;
: misaligned-invoke ( -- )
  wbuf 2 + activations ybuf batch-count expected-m @ current-k @ selected-mm @ execute ;
: filled-output? ( -- f )
  expected-m @ batch-count * 4 * 0 do
    ybuf i + c@ $a5 <> if false unloop exit then
  loop true ;

: restrictions ( -- )
  \ Run against the Q8_0 pooled wrapper with probes that only touch Y.
  kernel-contract-q8 record ! ['] pool-gemm-q8_0 selected-mm !
  1 family ! 34 rowbytes ! 32 current-k !
  record @ ['] review-slice ['] review-inline contract-publish-gemm-tokens
  1 record @ contract-m-parity !
  7 expected-m ! 0 slices !
  ." RESTRICT odd_m_refused=" refused? abs . ."  calls=" slices @ . cr
  8 expected-m ! invoke
  ." RESTRICT even_m_calls=" slices @ . cr
  68 expected-m ! 0 odd-slices !
  ['] partition-uniform pool-set-partitioner invoke
  ." RESTRICT odd_worker_slices_with_even_m=" odd-slices @ . cr
  ['] partition-align4 pool-set-partitioner
  0 record @ contract-m-parity !
  16 record @ contract-min-align-field !
  8 expected-m ! guard-output
  ." RESTRICT unaligned_base_refused=" ['] misaligned-invoke catch 0<> abs .
  ."  output_untouched=" filled-output? abs . cr
  67 expected-m ! 0 misaligned-slices ! invoke
  ." RESTRICT misaligned_worker_slices_with_aligned_base=" misaligned-slices @ . cr
  0 record @ contract-min-align-field !
  256 record @ contract-min-k !
  ." RESTRICT below_k_min_refused=" refused? abs . cr
  \ Only test K acceptance/refusal here, without accessing undersized W/X.
  288 current-k ! 8 expected-m !
  ." RESTRICT k_288_refused_for_8_block_granularity=" refused? abs . cr
  32 current-k ! 0 record @ contract-min-k !
  1 record @ contract-max-b !
  ." RESTRICT over_b_cap_refused=" refused? abs . cr
  guard-output
  ['] gemm-q8_0-q8_0-forth-neon is op-matmul-q8_0
  wbuf input-q8 ybuf batch-count expected-m @ 32 op-matmul-q8_0
  ." RESTRICT direct_mm_over_b_cap_executed=" ybuf sf@ 64e f= abs . cr
  ['] pool-gemm-q8_0 is op-matmul-q8_0
  0 record @ contract-max-b !
  0 record @ contract-worker-invariant ! 0 record @ contract-pool-safe !
  67 expected-m ! 0 slices ! invoke
  ." RESTRICT unsafe_noninvariant_direct_worker_calls=" slices @ . cr
  \ B=1 routes to GEMV before restricted-record checking.
  1 record @ contract-m-parity ! guard-output
  wbuf input-q8 ybuf 1 7 32 pool-gemm-q8_0
  ." RESTRICT b1_odd_m_executed=" ybuf sf@ 64e f= abs . cr ;

3 forthbrain-parallel-on
2 kernel-contract-bf16 ' pool-gemm-bf16 ' matmul-bf16-f32 $3f80 64 check-family
3 kernel-contract-f16 ' pool-gemm-f16 ' matmul-f16-f32 $3c00 64 check-family
1 kernel-contract-q8 ' pool-gemm-q8_0 ' matmul-q8_0-q8_0-scalar 0 34 check-family
pool-exceptions
restrictions
forthbrain-parallel-off
." POOL_OBSERVATIONS_COMPLETE" cr
bye
