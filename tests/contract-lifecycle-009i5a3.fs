\ Exercise package load and selection with a portable core already bound.
require ../forthbrain.fs
require ../src/qwen35-model.fs

: check ( flag message-a message-u -- ) rot if 2drop else exception throw then ;
: compatible ( -- ) q35m-ops-batch-compatible? s" D6: active family contracts eligible" check ;

q35m-use-portable
s" portable" backend-load s" portable package loaded" check
compatible
' op-matvec-q8_0 constant q8-op-before
kernel-contract-q8 contract-gemm-raw-xt @ constant q8-raw-before
s" apple-arm64" backend-load s" native package loaded independently" check
' op-matvec-q8_0 q8-op-before = s" native load preserves identity of existing Q8 operation" check
kernel-contract-q8 contract-gemm-raw-xt @ q8-raw-before =
s" native load preserves the active portable dispatch record" check
compatible

forthbrain-use-native compatible
3 forthbrain-parallel-on compatible
q35m-use-portable compatible
q35m-use-q8-ggml q35m-use-f16-ggml compatible
depth 0= s" stack preserved across load and selection" check
." 009I5A3_LIFECYCLE_OK" cr bye
