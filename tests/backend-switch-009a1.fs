\ 009A.1 — portable core, explicit Apple registration, select native, restore portable.
require ../src/generate-cached.fs
require ../src/backends.fs

Create ids 32 cells allot
Variable np
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
128 cgen-alloc
s" The capital of France is" ids 32 true false tok-encode np !
forthbrain-use-portable
." PORTABLE_Q4=" action-of matvec-q4-q8 .xt-name cr

cgen-reset
ids np @ 1 cgen-from-tokens Value portable-n
cgen-out-ids 0 cells + @ Value portable-tok

." LOAD_APPLE=" s" apple-arm64" backend-load . cr
." AFTER_LOAD_Q4=" action-of matvec-q4-q8 .xt-name cr
." AFTER_LOAD_ATTN=" action-of op-attn-cached .xt-name cr
." REGISTRATION_DID_NOT_ACTIVATE=" action-of matvec-q4-q8 ' gemv-q4-q8-scalar = . cr

forthbrain-use-native
." NATIVE_Q4=" action-of matvec-q4-q8 .xt-name cr
." NATIVE_ATTN=" action-of op-attn-cached .xt-name cr
cgen-reset
ids np @ 1 cgen-from-tokens Value native-n
cgen-out-ids 0 cells + @ Value native-tok

forthbrain-use-portable
." RESTORED_Q4=" action-of matvec-q4-q8 .xt-name cr
." RESTORED_ATTN=" action-of op-attn-cached .xt-name cr
cgen-reset
ids np @ 1 cgen-from-tokens Value restored-n
cgen-out-ids 0 cells + @ Value restored-tok
." PORTABLE_TOK=" portable-tok . ." NATIVE_TOK=" native-tok . ." RESTORED_TOK=" restored-tok . cr
." PORTABLE_RESTORED_EXACT=" portable-tok restored-tok = portable-n restored-n = and . cr
." SWITCH_OK" cr
cgen-free brain-close
bye
