\ Appended to the definitions of the 009I.5A.R pool probe; see run_pool.py.

: b1-invoke ( -- )
  wbuf input-q8 ybuf 1 expected-m @ current-k @ pool-gemm-q8_0 ;
: direct-invoke ( -- )
  wbuf input-q8 ybuf batch-count expected-m @ current-k @ gemm-q8_0-q8_0-forth-neon ;
Create aligned-output 96 4 * 16 + allot
: aligned-y ( -- addr ) aligned-output 15 + -16 and ;
: wrong-w-invoke ( -- )
  wbuf 2 + input-q8 aligned-y 8 32 pool-gemv-q8_0 ;
: aligned-b1-invoke ( -- )
  wbuf input-q8 aligned-y expected-m @ 32 pool-gemm-q8_0 ;
: gemv-slice ( W x y M K -- )
  { W x y M K }
  M 1 and if 1 odd-slices atomic+!@ drop then
  W 15 and if 1 misaligned-slices atomic+!@ drop then
  1 slices atomic+!@ drop
  Y M 4 * $5a fill ;
: attempt. ( xt a u -- )
  type
  0 slices ! 0 odd-slices ! 0 misaligned-slices ! guard-output
  catch
  ."  refused=" 0<> abs .
  ."  calls=" slices @ .
  ."  odd=" odd-slices @ .
  ."  unaligned=" misaligned-slices @ .
  ."  untouched=" filled-output? abs .
  ."  canaries=" guards-ok abs . cr ;

: verify-restrictions ( -- )
  2 forthbrain-parallel-on
  kernel-contract-q8 record ! ['] pool-gemm-q8_0 selected-mm !
  1 family ! 34 rowbytes ! 32 current-k !
  record @ ['] review-slice ['] review-inline contract-publish-gemm-tokens
  ['] gemv-slice pool-q8-kernel !
  ['] partition-uniform pool-set-partitioner
  1 record @ contract-m-parity !
  7 expected-m ! ['] invoke s" C1 odd whole GEMM" attempt.
  ['] b1-invoke s" C1 odd whole B=1" attempt.
  8 expected-m ! ['] invoke s" C1 even inline GEMM" attempt.
  66 expected-m ! ['] invoke s" C1 two odd GEMM slices" attempt.
  ['] b1-invoke s" C1 two odd B=1 GEMV slices" attempt.
  depth ." C1 even worker path depth before=" .
  68 expected-m ! ['] invoke s" C1 two even GEMM slices" attempt.
  ." C1 even worker path depth after=" depth . cr
  0 record @ contract-m-parity !
  16 record @ contract-min-align-field !
  ['] misaligned-invoke s" C2 misaligned GEMM base" attempt.
  ['] invoke s" C2 aligned base with misaligned GEMM slice" attempt.
  ['] b1-invoke s" C2 aligned base with misaligned B=1 GEMV slice" attempt.
  ['] aligned-b1-invoke s" C2 misaligned B=1 slices with aligned Y" attempt.
  ['] wrong-w-invoke s" C2 direct GEMV misaligned W with aligned Y" attempt.
  ['] partition-align4 pool-set-partitioner
  66 expected-m ! ['] invoke s" C2 aligned GEMM slice starts (rows 0,32; counts 32,34)" attempt.
  64 expected-m ! ['] invoke s" C2 aligned inline control" attempt.
  0 record @ contract-min-align-field !
  256 record @ contract-min-k ! 8 record @ contract-k-blk !
  8 expected-m ! 224 current-k ! ['] invoke s" C3 K=224" attempt.
  288 current-k ! ['] invoke s" C3 K=288" attempt.
  256 current-k ! ['] invoke s" C3 K=256" attempt.
  0 record @ contract-min-k ! 0 record @ contract-k-blk ! 32 current-k !
  1 record @ contract-max-b !
  ['] invoke s" C4 pooled B above cap" attempt.
  ['] direct-invoke s" C4 direct B above cap" attempt.
  ['] b1-invoke s" C4 pooled B at cap" attempt.
  0 record @ contract-max-b !
  0 record @ contract-worker-invariant ! 68 expected-m !
  ['] invoke s" D4 worker-dependent GEMM" attempt.
  ['] b1-invoke s" D4 worker-dependent GEMV" attempt.
  1 record @ contract-worker-invariant !
  0 record @ contract-pool-safe !
  ['] invoke s" D3 unsafe GEMM" attempt.
  ['] b1-invoke s" D3 unsafe GEMV" attempt.
  forthbrain-parallel-off ;

3 forthbrain-parallel-on
2 kernel-contract-bf16 ' pool-gemm-bf16 ' matmul-bf16-f32 $3f80 64 check-family
3 kernel-contract-f16 ' pool-gemm-f16 ' matmul-f16-f32 $3c00 64 check-family
1 kernel-contract-q8 ' pool-gemm-q8_0 ' matmul-q8_0-q8_0-scalar 0 34 check-family
pool-exceptions
verify-restrictions
." FINAL_DEPTH=" depth . cr
bye
