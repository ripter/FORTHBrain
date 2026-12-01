require ../tools/cli/cli.fs
: try ( a n -- )
  ['] cli-dispatch catch ?dup if ." REJECTED=" . cr else ." OK" cr then ;
: flag. if 1 . else 0 . then ;
cli-init
." START_LOADED=" fb-loaded? flag. cr
s" /context" try
s" hello without brain" try
s" /bogus" try
s" /max-tokens 0" try
s" /temperature 0.5" try
s" /top-k 8" try
s" /top-p 0.9" try
s" /seed 99" try
s" /max-tokens 2" try
s" /load" try
." AFTER_LOAD=" fb-loaded? flag. cr
s" /info" try
s" /new" try
." TURNS_AFTER_NEW=" chat-turns . cr
s" /unload" try
." AFTER_UNLOAD=" fb-loaded? flag. cr
s" /load" try
." AFTER_RELOAD=" fb-loaded? flag. cr
s" /unload" try
." CLI_COMMANDS_OK" cr
bye
