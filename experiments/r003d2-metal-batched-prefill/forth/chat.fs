\ Copy-ready R003.D.2 terminal chat. Build/launcher: make metal-chat.
require unix/libc.fs
require ../../../tools/cli/cli.fs

: metal-chat-loop ( -- )
  begin
    cli-prompt
    ['] cli-read-line catch ?dup if
      drop cli-restore-terminal cli-unload bye
    else
      dup 0= if drop else
        cli-line swap ['] cli-dispatch catch ?dup if
          >r 2drop r> cli-style-err ." error: " cli-error cli-style-reset cr
        then
      then
    then
  again ;

: metal-chat-main ( -- )
  cli-init
  0e cli-temp f!       \ predictable default; /temperature changes it
  1 cli-stats !
  cli-style-brand ." FORTHBrain Metal chat (batched prefill)" cli-style-reset cr
  cli-style-muted ." Experimental binary32 Q8_0 projections (TIER-METAL-FUSED2-EXP); all other operations remain on CPU." cli-style-reset cr
  s" qwen35-0.8b" cli-load
  fb-loaded? 0= if ." Metal chat could not load the Brain." cr bye then
  ." Backend: Metal (experimental hybrid, mode=" fb-gpu-mode$ type
  ." , batch=" fb-batch-size 0 .r ." )" cr
  ." GPU device: " fb-gpu-device$ type cr
  ." Incremental state reuse: disabled (full replay each turn)" cr
  ." Greedy sampling is active. /temperature 0.8 enables seeded sampling; /quit exits." cr
  metal-chat-loop ;

metal-chat-main
bye