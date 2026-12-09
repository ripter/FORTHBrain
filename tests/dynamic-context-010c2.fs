\ 010C.2 — Dynamic tokenizer, efficient Qwen3.5 KV reset, and per-architecture
\ context-capacity contract regression tests.

require ../forthbrain.fs
require ../src/qwen35-model.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path ( a u -- a u ) getenv dup 0= if 2drop s" " then ;
: m-qwen08 ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" env-path dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

Create dc-text 70000 allot
Create dc-dec  70000 allot
Create dc-ids  70000 cells allot

: dc-fill-pattern { len | pos rem }
  0 to pos
  begin pos len < while
    len pos - to rem
    rem 14 >= if
      s" Hello 世界! " dc-text pos + swap move
      pos 14 + to pos
    else
      [char] a dc-text pos + c!
      pos 1+ to pos
    then
  repeat ;

: test-dynamic-tokenizer ( -- )
  depth { d0 } fdepth { fd0 }
  m-qwen08 brain-open
  tok-init
  tok-pt-cap @ TOK-PT-INIT-CAP = s" initial tok-pt-cap is TOK-PT-INIT-CAP" check
  \ Test growth through 8192, 20000 (>16 KiB), and 65536 bytes with UTF-8 + special tokens
  65536 dc-fill-pattern
  s" <|im_start|>user" dc-text swap move
  10 dc-text 16 + c!
  s" <|im_end|>" dc-text 65500 + swap move
  dc-text 65536 dc-ids 70000 1 0 tok-encode { nt }
  nt 5000 > s" 64 KiB text encoded >5000 tokens" check
  tok-pt-cap @ 65536 >= s" tok-pt-cap grew dynamically >= 65536" check
  dc-ids nt dc-dec 70000 1 tok-decode { dlen }
  dlen 65536 = s" 64 KiB roundtrip byte length matches" check
  dc-text 65536 dc-dec 65536 compare 0= s" 64 KiB UTF-8+special roundtrip exact" check
  \ Reject > TOK-MAX-INPUT cleanly
  dc-text TOK-MAX-INPUT 1+ dc-ids 70000 0 0 ['] tok-encode catch >r 2drop 2drop 2drop r> 0<> s" >TOK-MAX-INPUT rejected" check
  tok-free
  tok-pt-cap @ 0= s" tok-free clears tok-pt-cap" check
  tok-mem-usage 0= s" tok-free clears tok-mem-usage" check
  brain-close
  depth d0 = s" tokenizer data stack balanced" check
  fdepth fd0 = s" tokenizer fp stack balanced" check
  ." DYN_TOK_OK=1" cr ;

: test-q35-reset-and-dirty ( -- )
  m-qwen08 brain-open
  q35m-init
  4096 q35m-alloc
  q35-kv-dirty-slots 0= s" fresh alloc has 0 dirty slots" check
  q35-kv-reset-bytes 0= s" fresh alloc reset touches 0 KV bytes" check
  12 0 do 100 0 q35m-step loop
  q35-kv-dirty-slots 12 = s" 12 steps mark 12 dirty slots" check
  q35m-reset
  q35-kv-dirty-slots 0= s" reset clears dirty slots" check
  q35-kv-reset-bytes 0> s" reset cleared >0 bytes for 12 slots" check
  q35-kv-reset-bytes q35-kv-mem-bytes < s" reset cleared far less than full 4096 capacity" check
  ." Q35_RESET_BYTES_12=" q35-kv-reset-bytes 0 .r
  ."  Q35_KV_MEM_4096=" q35-kv-mem-bytes 0 .r cr
  q35m-reset
  q35-kv-reset-bytes 0= s" second consecutive reset clears 0 bytes" check
  \ Verify rollback after an invalid token still leaves dirty tracking intact if written,
  \ and full cleanup on q35m-free.
  100 0 q35m-step
  5000000 0 ['] q35m-step catch >r 2drop r> 0<> s" invalid token rejected" check
  q35m-reset
  q35-kv-reset-bytes 0> s" post-error reset clears previously touched slots" check
  q35m-free
  brain-close
  ." Q35_RESET_OK=1" cr ;

: test-arch-limits ( -- )
  \ Qwen3.5-0.8B: max context is 32768 (metadata 262144)
  m-qwen08 16384 fb-load
  fb-max-context 32768 = s" qwen08 fb-max-context is 32768" check
  fb-context-capacity 16384 = s" qwen08 allocated 16384" check
  fb-model-context 262144 = s" qwen08 metadata 262144" check
  m-qwen08 32768 fb-load
  fb-context-capacity 32768 = s" qwen08 allocated 32768" check
  m-qwen08 32769 ['] fb-load catch >r drop 2drop r> { err_q }
  err_q 0<> s" qwen08 32769 rejected" check
  err_q error$ s" cgen: max-seq must be in [1, 32768]" str= s" qwen08 32769 diagnostic" check
  fb-loaded? 0= s" failed qwen08 load leaves unloaded" check
  ." ARCH_LIMITS_OK=1" cr ;

test-dynamic-tokenizer
test-q35-reset-and-dirty
test-arch-limits
." DYN_CONTEXT_010C2_DONE" cr
bye
