\ FORTHBrain 009I.5C — Worker invariance, partition boundary, C4 max-b rejection,
\ visible binding dump, and actual invocation proxy validation.

require ../../../forthbrain.fs
require ../../../src/kernel-contract.fs
require ../../../src/batch-ops.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" apple-arm64" backend-load s" apple backend loaded" check

Variable g-fail  0 g-fail !
Variable g-cases 0 g-cases !

\ ---------------------------------------------------------------------------
\ 1. Visible binding dump in every selection mode
\ ---------------------------------------------------------------------------
: dump-state ( a u -- )
  type
  ."  op_mv_bf16=" action-of op-matvec-bf16 >name name>string type
  ."  op_mm_bf16=" action-of op-matmul-bf16 >name name>string type
  ."  op_mv_f16="  action-of op-matvec-f16  >name name>string type
  ."  op_mm_f16="  action-of op-matmul-f16  >name name>string type
  ."  pool_bf16_mv=" pool-bf16-kernel @ >name name>string type
  ."  pool_bf16_mm=" pool-bf16-gemm-kernel @ >name name>string type
  ."  rec_bf16_raw=" kernel-contract-bf16 contract-gemm-raw-xt @ >name name>string type
  ."  rec_bf16_inl=" kernel-contract-bf16 contract-gemm-single-xt @ >name name>string type
  ."  rec_bf16_tier=" kernel-contract-bf16 contract-tier-field @ .
  ."  bf16_elig=" kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible? .
  ."  f16_elig="  kernel-contract-f16  action-of op-matvec-f16  action-of op-matmul-f16  contract-pair-eligible? .
  ."  q8_elig="   kernel-contract-q8   action-of op-matvec-q8_0 action-of op-matmul-q8_0 contract-pair-eligible? .
  cr mark ;

: check-all-elig ( -- )
  kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible?
  s" bf16 pair eligible" check
  kernel-contract-f16  action-of op-matvec-f16  action-of op-matmul-f16  contract-pair-eligible?
  s" f16 pair eligible" check
  kernel-contract-q8   action-of op-matvec-q8_0 action-of op-matmul-q8_0 contract-pair-eligible?
  s" q8 pair eligible" check ;

: verify-bindings ( -- )
  forthbrain-use-native
  s" BINDING incumbent_single" dump-state check-all-elig
  8 forthbrain-parallel-on
  s" BINDING incumbent_pool8" dump-state check-all-elig
  8 forthbrain-parallel-r002-strict
  s" BINDING strict_pool8" dump-state check-all-elig
  pool-bf16-kernel @ ['] r002-bf16-f2-pw-ldnp = s" strict pool bf16 mv" check
  pool-bf16-gemm-kernel @ ['] gemm-bf16-f32-forth-neon = s" strict pool bf16 mm incumbent" check
  forthbrain-use-r002-gemm
  s" BINDING r002_gemm_single" dump-state check-all-elig
  action-of op-matmul-bf16 ['] r002-gemm-bf16-forth-neon = s" single gemm bf16" check
  action-of op-matmul-f16  ['] r002-gemm-f16-forth-neon  = s" single gemm f16" check
  action-of op-matvec-bf16 ['] gemv-bf16-f32-forth-fused2 = s" single gemm preserves incumbent mv bf16" check
  10 forthbrain-parallel-r002-gemm
  s" BINDING r002_gemm_pool10" dump-state check-all-elig
  pool-bf16-gemm-kernel @ ['] r002-gemm-bf16-forth-neon = s" pool10 gemm bf16" check
  kernel-contract-bf16 contract-gemm-raw-xt @ ['] r002-gemm-bf16-raw = s" pool10 raw bf16" check
  forthbrain-use-r002-strict-gemm
  s" BINDING r002_strict_gemm_single" dump-state check-all-elig
  action-of op-matvec-bf16 ['] r002-bf16-f2-pw-ldnp = s" single strict+gemm mv bf16" check
  action-of op-matmul-bf16 ['] r002-gemm-bf16-forth-neon = s" single strict+gemm mm bf16" check
  10 forthbrain-parallel-r002-strict-gemm
  s" BINDING r002_strict_gemm_pool10" dump-state check-all-elig
  pool-bf16-kernel @ ['] r002-bf16-f2-pw-ldnp = s" pool10 strict+gemm mv bf16" check
  kernel-contract-bf16 contract-gemm-raw-xt @ ['] r002-gemm-bf16-raw = s" pool10 strict+gemm raw bf16" check
  forthbrain-use-native
  s" BINDING restored_incumbent" dump-state check-all-elig ;

\ ---------------------------------------------------------------------------
\ 2. Worker invariance (nw=1, 8, 10) vs serial incumbent across production shapes
\ ---------------------------------------------------------------------------
: test-worker-shape ( la lu bf16? B M K nw -- )
  { la lu bf16? B M K nw }
  M K 2 * * allocate throw { W }
  B K * 4 * allocate throw { X }
  B M * 4 * allocate throw { Yref }
  B M * 4 * allocate throw { Ycand }
  $5A5A1234 r002p-seed
  W M K r002e-fill-w-u16-finite
  X B K * fill-x-f32
  Yref  B M * 4 * 0 fill
  Ycand B M * 4 * 0 fill
  \ Serial incumbent reference (raw ABI with ldy=M)
  W X Yref B M K M bf16? if gemm-bf16-f32-raw else gemm-f16-f32-raw then
  nw 1 <= if
    forthbrain-use-r002-strict-gemm
  else
    nw forthbrain-parallel-r002-strict-gemm
  then
  depth { d0 } fdepth { fd0 }
  W X Ycand B M K bf16? if op-matmul-bf16 else op-matmul-f16 then
  depth d0 = fdepth fd0 = and s" worker dispatch stack balanced" check
  pool-busy @ 0= pool-row-plan-active @ 0= and s" pool idle after dispatch" check
  Yref Ycand B M * 4 * bytes-differ { dbad }
  1 g-cases +!
  dbad 0<> if 1 g-fail +! then
  ." 009I5C_WORKERS shape=" la lu type ."  fmt=" bf16? if ." bf16" else ." f16" then
  ."  B=" B . ." M=" M . ." K=" K . ." nw=" nw . ." dbad=" dbad . cr mark
  W free throw X free throw Yref free throw Ycand free throw ;

: run-worker-matrix ( -- )
  \ Test nw in {1, 8, 10} and B in {1, 2, 4, 8, 16} across key shapes
  \ including M=64 (inline), M=65 (partitioned boundary), M=1025 (odd M),
  \ 08b_attn_q (4096x1024), and 27b_attn_q (12288x5120 at B=1,2,4,8)
  s" small_m64" true  4 64   2048 8  test-worker-shape
  s" small_m64" false 4 64   2048 10 test-worker-shape
  s" edge_m65"  true  4 65   1033 8  test-worker-shape
  s" edge_m65"  false 8 65   1033 10 test-worker-shape
  s" odd_m1025" true  1 1025 5120 1  test-worker-shape
  s" odd_m1025" true  2 1025 5120 8  test-worker-shape
  s" odd_m1025" true  4 1025 5120 10 test-worker-shape
  s" odd_m1025" true  8 1025 5120 10 test-worker-shape
  s" odd_m1025" false 4 1025 1033 8  test-worker-shape
  s" odd_m1025" false 8 1025 1033 10 test-worker-shape
  s" 08b_attn_q" true  1  4096 1024 8  test-worker-shape
  s" 08b_attn_q" true  2  4096 1024 8  test-worker-shape
  s" 08b_attn_q" true  4  4096 1024 8  test-worker-shape
  s" 08b_attn_q" true  8  4096 1024 8  test-worker-shape
  s" 08b_attn_q" true  16 4096 1024 8  test-worker-shape
  s" 08b_attn_q" false 4  4096 1024 8  test-worker-shape
  s" 08b_attn_q" false 8  4096 1024 8  test-worker-shape
  s" 08b_attn_q" false 16 4096 1024 8  test-worker-shape
  s" 27b_attn_q" true  2  12288 5120 1  test-worker-shape
  s" 27b_attn_q" true  2  12288 5120 10 test-worker-shape
  s" 27b_attn_q" true  4  12288 5120 10 test-worker-shape
  s" 27b_attn_q" true  8  12288 5120 10 test-worker-shape
  s" 27b_attn_q" false 4  12288 5120 10 test-worker-shape
  s" 27b_attn_q" false 8  12288 5120 10 test-worker-shape ;

\ ---------------------------------------------------------------------------
\ 3. Contract C4 max-b enforcement check
\ ---------------------------------------------------------------------------
: test-max-b-c4 ( -- )
  64 512 2 * * allocate throw { W }
  16 512 * 4 * allocate throw { X }
  16 64 * 4 * allocate throw { Y }
  8 forthbrain-parallel-r002-gemm
  8 kernel-contract-bf16 contract-max-b !
  depth { d0 }
  W X Y 16 64 512 ['] op-matmul-bf16 catch { err }
  depth d0 - 6 = s" C4 catch leaves 6 args on stack" check
  2drop 2drop 2drop
  err 0<> s" C4 B=16 refused when max-b=8" check
  pool-busy @ 0= pool-row-plan-active @ 0= and s" pool clean after C4 refusal" check
  0 kernel-contract-bf16 contract-max-b !
  W X Y 8 64 512 op-matmul-bf16
  1 g-cases +!
  ." 009I5C_C4_MAXB err=" err . ." status=PASS" cr mark
  W free throw X free throw Y free throw ;

\ ---------------------------------------------------------------------------
\ 4. Actual invocation & sub-kernel routing verification
\ ---------------------------------------------------------------------------
Variable raw-calls   0 raw-calls !
Variable inl-calls   0 inl-calls !
: proxy-bf16-raw ( W X Y B M K ldy -- )
  1 raw-calls atomic+!@ drop
  r002-gemm-bf16-raw ;
: proxy-bf16-inl ( W X Y B M K -- )
  1 inl-calls atomic+!@ drop
  r002-gemm-bf16-forth-neon ;
kernel-contract-bf16 CONTRACT-RAW    ' proxy-bf16-raw TIER-FUSED2 contract-qualify-kernel
kernel-contract-bf16 CONTRACT-INLINE ' proxy-bf16-inl TIER-FUSED2 contract-qualify-kernel

: test-invocation ( -- )
  256 2048 2 * * allocate throw { W }
  8 2048 * 4 * allocate throw { X }
  8 256 * 4 * allocate throw { Y }
  $12345678 r002p-seed
  W 256 2048 r002e-fill-w-u16-finite
  X 8 2048 * fill-x-f32
  8 forthbrain-parallel-r002-gemm
  ['] proxy-bf16-inl pool-bf16-gemm-kernel !
  kernel-contract-bf16 ['] pool-gemv-bf16 ['] proxy-bf16-raw ['] proxy-bf16-inl
  ['] pool-gemm-bf16 pool-bf16-kernel s" pool-gemv-bf16" s" pool-gemm-bf16" contract-publish-pooled-fused2
  kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible?
  s" proxy pair eligible" check
  \ M <= 64 dispatches inline token (once)
  0 raw-calls ! 0 inl-calls !
  W X Y 4 64 2048 op-matmul-bf16
  inl-calls @ 1 = raw-calls @ 0= and s" M<=64 invokes inline token" check
  \ M > 64 dispatches raw token across all 8 worker slices
  0 raw-calls ! 0 inl-calls !
  W X Y 4 256 2048 op-matmul-bf16
  raw-calls @ 8 = inl-calls @ 0= and s" M>64 invokes raw token on all 8 slices" check
  1 g-cases +!
  ." 009I5C_INVOCATION_PROXY m64_inl=1 m256_raw_slices=" raw-calls @ . ." status=PASS" cr mark
  W free throw X free throw Y free throw ;

verify-bindings
run-worker-matrix
test-max-b-c4
test-invocation
forthbrain-parallel-off
depth 0= fdepth 0= and s" final stack balanced" check
." 009I5C_WD_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
g-fail @ 0<> [IF] ."  status=FAIL" cr 1 (bye) [ELSE] ."  status=PASS" cr 0 (bye) [THEN]
bye
