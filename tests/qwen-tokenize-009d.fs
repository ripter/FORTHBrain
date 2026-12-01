\ 009D — Qwen35 tokenizer fixture driver.
require ../src/tokenizer.fs
Create txtbuf 131072 allot
Create ids 131072 cells allot
Create decbuf 131072 allot
Variable tokn
Variable nd
Variable infile
: slurp ( a u -- n ) r/o open-file throw dup >r txtbuf 131072 rot read-file throw r> close-file throw ;
: write-dec ( -- ) s" FB_DEC" getenv 0= if exit then s" FB_DEC" getenv w/o create-file throw dup >r decbuf nd @ rot write-file throw r> close-file throw ;
: run ( -- )
  s" FB_QWEN_MODEL" getenv dup 0= if 2drop ." QWEN_MODEL_MISSING" cr exit then brain-open
  tok-init
  s" FB_INPUT" getenv dup 0= if 2drop s" tok: FB_INPUT missing" exception throw then slurp { n }
  txtbuf n ids 131072 true false tok-encode tokn !
  ids tokn @ decbuf 131072 false tok-decode nd !
  ." PRE_MODE=" tok-pre-mode @ . cr
  ." TOK_N=" tokn @ . cr
  ." TOK_IDS=" tokn @ 0 ?do i if [char] , emit then ids i cells + @ 0 .r loop cr
  ." TOK_DEC_N=" nd @ . cr
  ." EOS=" tok-eos-id @ . cr
  ." EOG_EOS=" tok-eos-id @ tok-eog? if 1 else 0 then . cr
  write-dec
  tok-free brain-close
  ." QWEN_TOKENIZER_OK" cr ;
run
bye
