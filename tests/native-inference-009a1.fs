require ../src/model-forward.fs
require ../src/kv-cache.fs
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
8 model-alloc
1024 kv-alloc
forthbrain-use-native
Create ids 16 cells allot
Create logits 49152 floats allot
Create out 8 cells allot
Variable ngen
: init-ids 16 0 do 100 i 100 * + ids i cells + ! loop ;
: prefill ids 16 logits model-cached-prefill ;
: decode logits 49152 logits-argmax out 0 cells + ! 1 ngen ! 7 0 do out i cells + @ logits model-cached-step logits 49152 logits-argmax out i 1+ cells + ! 1 ngen +! loop ;
init-ids
kv-reset prefill decode
kv-reset
utime drop prefill
utime drop swap - ." PREFILL_US=" . cr
utime drop decode
utime drop swap - ." DECODE_US=" . cr
." NATIVE_Q4=" action-of matvec-q4-q8 .xt-name ." Q8=" action-of op-matvec-q8_0 .xt-name ." Q41=" action-of op-matvec-q4_1 .xt-name ." Q=" action-of op-quant-q8_0 .xt-name ." ATTN=" action-of op-attn-cached .xt-name cr
." NATIVE_OK" cr
kv-free model-free brain-close
bye
