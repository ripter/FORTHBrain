\ Minimal noninteractive Qwen3.5-0.8B embedding example (Experiment 009G.3).
\ Consumes forthbrain.fs only; does not load the CLI or chat-session code.
require ../forthbrain.fs

: .flag ( f -- ) if 1 . else 0 . then ;
Create ids 256 cells allot
Variable np
Variable ngen
Variable nbytes
: embed-emit ( addr len -- ) { a n } nbytes @ n + nbytes ! a n type ;
: run-embed ( -- )
  ['] embed-emit fb-set-emit
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then 128 fb-open
  1 fb-set-stream
  fb-sampler-greedy
  0 nbytes !
  s" Hello" ids 256 fb-tokenize np !
  ." EMBED_PROMPT_TOKENS=" np @ . cr
  ids np @ 2 fb-generate-tokens ngen !
  cr
  ." EMBED_GEN_TOKENS=" ngen @ . ." EMBED_BYTES=" nbytes @ . cr
  fb-close
  ." CLI_WORD_ABSENT=" s" cli-main" find-name 0<> if 0 else 1 then . cr
  ." CHAT_WORD_ABSENT=" s" chat-init" find-name 0<> if 0 else 1 then . cr
  ." EMBED_OK" cr ;
run-embed
bye
