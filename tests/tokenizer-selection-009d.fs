\ 009D — tokenizer implementation selection by GGUF metadata.
require ../src/tokenizer.fs
: .flag if 1 . else 0 . then ;
: run ( -- )
  ." QWEN_MARKER_BEFORE=" s" tok-encode-raw-span-qwen35" find-name 0<> .flag cr
  s" FB_MODEL" getenv dup 0= if 2drop ." TOKENIZER_MODEL_MISSING" cr exit then brain-open
  tok-init
  ." QWEN_MARKER_AFTER=" s" tok-encode-raw-span-qwen35" find-name 0<> .flag cr
  ." PRE_MODE=" tok-pre-mode @ . cr
  ." EOS=" tok-eos-id @ . cr
  tok-free brain-close
  ." TOKENIZER_SELECTION_DONE" cr ;
run
bye
