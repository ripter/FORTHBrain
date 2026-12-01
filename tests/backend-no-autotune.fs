\ 009A — minimal execution without src/autotune.fs.
require ../src/backends.fs
require ../src/model-forward.fs
require ../src/kv-cache.fs
: .flag if 1 . else 0 . then ;
." AUTOTUNE_WORD_ABSENT=" s" at-tune" find-name 0= .flag cr
." BACKEND_CANDIDATES=" backend-count . cr

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
8 model-alloc
1024 kv-alloc
forthbrain-use-portable
attn-use-portable

Create ids 16 cells allot
Create logits 49152 floats allot
Create out 8 cells allot
Variable ngen
: init-ids 16 0 do 100 i 100 * + ids i cells + ! loop ;
: prefill ids 16 logits model-cached-prefill ;
: decode
  logits 49152 logits-argmax out 0 cells + !
  1 ngen !
  7 0 do
    out i cells + @ logits model-cached-step
    logits 49152 logits-argmax out i 1+ cells + !
    1 ngen +!
  loop ;
: show-ids ngen @ 0 do out i cells + @ . loop ;
init-ids
kv-reset prefill decode          \ warm-up
kv-reset
utime drop prefill
utime drop swap - ." PREFILL_US=" . cr
utime drop decode
utime drop swap - ." DECODE_US=" . cr
." TOKENS=" ngen @ . ." IDS=" show-ids cr
." NO_AUTOTUNE_OK" cr
kv-free model-free brain-close
bye
