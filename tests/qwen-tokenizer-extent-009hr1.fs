\ Experiment 009HR.1 — tokenizer metadata extent validation helpers.
\ Exercises the bounds predicates with map-relative addresses only; it does not
\ dereference any out-of-range pointer.

require ../src/tokenizer.fs

: .flag ( f -- ) if 1 . else 0 . then ;
: model-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

model-path brain-open
." MAP_VALID=" brain-map-addr @ 8 tok-string-in-map? .flag cr
." MAP_BEFORE=" brain-map-addr @ 1- 8 tok-string-in-map? .flag cr
." MAP_PAST_END=" brain-map-addr @ brain-map-size @ + 1 tok-string-in-map? .flag cr
." MAP_OVERFLOW=" brain-map-addr @ -1 tok-string-in-map? .flag cr

100 tok-n-vocab !
: try-id ( id -- ) ['] tok-check-id catch ." ID_EXC=" . cr ;
99 try-id
100 try-id
-1 try-id
brain-close
." TOKENIZER_EXTENT_DONE=1" cr
bye
