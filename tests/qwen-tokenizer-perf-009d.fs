require ../src/tokenizer.fs
: run ( -- )
  s" FB_QWEN_MODEL" getenv dup 0= if 2drop ." QWEN_MODEL_MISSING" cr exit then brain-open
  tok-init
  ." TOK_INIT_US=" tok-init-us @ . cr
  ." TOK_MEM_BYTES=" tok-mem-usage . cr
  ." TOK_VOCAB=" tok-vocab-size . cr
  ." TOK_SPECIALS=" tok-n-special @ . cr
  tok-free brain-close
  ." TOKENIZER_PERF_OK" cr ;
run
bye
