\ 009B — CLI conversation formatting matches the verified SmolLM2 formatter.
require ../tools/cli/cli.fs

Create expected-msg 32768 allot
Variable got-n
Variable exp-n

: format-check ( -- )
  cli-init
  0 s" Hello" chat-add
  cli-msg 32768 chat-build got-n !
  chat-system$ s" Hello" true expected-msg 32768 chat-format-smollm2 exp-n !
  ." MATCH="
  got-n @ exp-n @ = if
    cli-msg got-n @ expected-msg got-n @ compare 0= if 1 . else 0 . then
  else
    0 .
  then
  cr ;

format-check
." CHAT_FORMAT_DONE" cr
bye
