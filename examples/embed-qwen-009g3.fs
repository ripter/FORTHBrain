\ Minimal noninteractive Qwen3.5-0.8B embedding example (Experiment 009G.3).
\ Consumes forthbrain.fs only; does not load the CLI or chat-session code.
require ../forthbrain.fs

: .flag ( f -- ) if 1 . else 0 . then ;
Create ids 256 cells allot
Variable np
Variable ngen
Variable nbytes
: embed-emit ( addr len -- ) { a n } nbytes @ n + nbytes ! a n type ;
Create embed-qwen-buf 512 allot
: embed-join-dir ( da du fa fu dst -- c-addr u )
  { da du fa fu dst | len }
  du fu + 1+ 511 min to len
  da dst du 511 min move
  du 511 < if [char] / dst du + c! then
  du 1+ len < if fa dst du 1+ + len du 1+ - move then
  dst len ;
: embed-qwen-path ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0> if exit then
  2drop
  s" FORTHBRAIN_MODELS_DIR" getenv { da du }
  du 0> if
    da du s" Qwen3.5-0.8B-UD-Q8_K_XL.gguf" embed-qwen-buf embed-join-dir
    2dup file-status nip 0= if exit then
    2drop
  then
  s" build/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  2dup file-status nip 0= if exit then
  du 0> if 2drop da du s" Qwen3.5-0.8B-UD-Q8_K_XL.gguf" embed-qwen-buf embed-join-dir then ;
: run-embed ( -- )
  ['] embed-emit fb-set-emit
  embed-qwen-path 128 fb-open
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
