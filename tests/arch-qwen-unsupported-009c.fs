\ 009C — reject the real Qwen architecture before execution.
require ../forthbrain.fs

: .flag if 1 . else 0 . then ;
: run ( -- )
  s" FB_QWEN_MODEL" getenv dup 0= if 2drop ." QWEN_MODEL_MISSING" cr exit then
  brain-open
  ." QWEN_ARCH=" s" general.architecture" brain-kv-find brain-kv-str type cr
  ." QWEN_REJECTED=" ['] arch-select catch 0<> .flag cr
  ." QWEN_SELECTED=" arch-selected? .flag cr
  ." QWEN_MODEL_ALLOC_ABSENT=" s" model-alloc" find-name 0<> 0= .flag cr
  brain-close
  ." QWEN_REJECTION_DONE" cr ;
run
bye
