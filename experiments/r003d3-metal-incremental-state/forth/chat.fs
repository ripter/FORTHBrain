\ Copy-ready R003.D.3 terminal chat. Build/launcher: make metal-chat.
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
  cli-style-brand ." FORTHBrain Metal chat (batched prefill + incremental state reuse)" cli-style-reset cr
  cli-style-muted ." Experimental binary32 Q8_0 projections (TIER-METAL-FUSED2-EXP); all other operations remain on CPU." cli-style-reset cr
  s" qwen35-0.8b" cli-load
  fb-loaded? 0= if ." Metal chat could not load the Brain." cr bye then
  ." Backend: Metal (experimental hybrid, mode=" fb-gpu-mode$ type
  ." , batch=" fb-batch-size 0 .r
  ." , reuse=" fb-state-reuse? if ." on" else ." off" then
  ." , serializer=" chat-active-id type ." )" cr
  ." GPU device: " fb-gpu-device$ type cr
  chat-active-id s" qwen35-0.8b" str= if
    ." Note: native qwen35-0.8b serializer strips <think> blocks from historical assistant turns; multi-turn prompts replay cleanly." cr
    ."       For prefix-preserving multi-turn reuse: make metal-chat METAL_CHAT_SERIALIZER=qwen38-27b FORTHBRAIN_THINKING=off FORTHBRAIN_PRESERVE=on" cr
  then
  ." Use /reuse on|off to toggle reuse, /temperature 0.8 for seeded sampling, /quit to exit." cr
  metal-chat-loop ;

metal-chat-main
bye
