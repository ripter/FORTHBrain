\ Run with FORTHBRAIN_PORTABLE_CORE=1 and FORTHBRAIN_LIBDIR set for explicit load.
require ../../../src/qwen35-model.fs
: assert ( f a u -- ) rot if 2drop else exception throw then ;
: .pair ( rec -- )
  dup contract-gemv-xt @ .xt-name space
  dup contract-gemm-single-xt @ .xt-name space contract-op-mm-xt @ .xt-name space ;
: observe ( a u -- )
  ." LIFECYCLE " type
  ."  compatible=" q35m-ops-batch-compatible? abs .
  ."  actual_mv=" action-of op-matvec-bf16 .xt-name
  ."  actual_mm=" action-of op-matmul-bf16 .xt-name
  ."  record_mv_single_op_mm=" kernel-contract-bf16 .pair cr ;

q35m-use-portable
s" portable" backend-load s" portable package loaded" assert
s" portable_package" observe
." LIFECYCLE apple_currently_loaded=" s" pool-gemm-bf16" find-name 0<> abs . cr
s" apple-arm64" backend-load s" Apple package loaded explicitly" assert
s" after_apple_load_before_selection" observe
s" forthbrain-use-native" find-name name>interpret execute
s" native_single_selected" observe
: native-pool ( -- ) 3 forthbrain-parallel-on ;
native-pool
s" native_pool_selected" observe
q35m-use-portable
s" portable_restored" observe
q35m-use-q8-ggml q35m-use-f16-ggml
s" q8_and_f16_ggml_selected" observe
q35m-use-portable

: check-permissive ( -- ) kernel-contract-bf16 2 8 32 16 contract-check-dispatch ;
." LIFECYCLE permissive_zero_alignment_throw=" ' check-permissive catch . cr
." LIFECYCLE abi_cell_after_publication=" kernel-contract-bf16 contract-abi-class @ . cr
." LIFECYCLE_OBSERVATIONS_COMPLETE" cr
bye
