\ Experiment 009I.4D.1 — long small-Qwen conversation with exact-prefix reuse,
\ batched prefill, context clamping, reset, and unload/reload.

require ../forthbrain.fs
require ../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: small$ ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

Create cr-msg 65536 allot
Create cr-ids 4096 cells allot
Create cr-asst 4096 allot
Create cr-over 20000 allot
Create cr-over-ids 20000 cells allot
Variable cr-np 0 cr-np !
Variable cr-turn 0 cr-turn !

: commit-reply ( ng -- )
  { ng | ntext alen }
  fb-stop-reason GEN-STOP-EOG = if ng 1- else ng then to ntext
  cgen-out-ids ntext cr-asst 4096 fb-decode to alen
  1 cr-asst alen chat-add ;

: build-tokens ( -- np )
  cr-msg 65536 chat-build { mlen }
  cr-msg mlen cr-ids 4096 fb-tokenize ;

: run-turn ( a n -- )
  { a n | np reused suffix ng }
  0 a n chat-add
  build-tokens to np
  np cr-np !
  fb-context-used to reused
  np reused - to suffix
  cr-ids np 2 fb-generate-tokens-incremental to ng
  ng 0> s" generated at least one token" check
  cr-turn @ 0= if
    fb-last-full-replay? s" first turn is full replay" check
    fb-last-replay-reason$ s" empty-state" str= s" first turn empty-state" check
  else
    fb-last-full-replay? 0= s" long-history turn is incremental" check
    fb-last-reused-tokens reused = s" exact previous context reused" check
    fb-last-reused-tokens 0> s" nonzero reuse" check
    fb-last-new-prompt-tokens suffix = s" only suffix is new" check
    fb-last-effective-batch 1 > s" batched prefill after history growth" check
    fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" no batch fallback" check
  then
  ng commit-reply
  cr-turn @ 1+ cr-turn !
  fb-context-used reused > s" context advanced" check ;

: run-conversation ( -- )
  fb-use-native
  8 fb-set-workers
  small$ 2048 fb-open
  fb-sampler-greedy
  0 fb-set-stream
  8 fb-set-batch-size
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!

  0 s" Remember COBALT. Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" Reply only OK." run-turn
  0 s" What was the codeword? Reply with just the word." run-turn

  chat-turns 24 = s" twelve exchanges recorded" check
  chat-turns 16 > s" beyond previous 16-turn limit" check
  chat-turn-capacity chat-turns >= s" dynamic capacity" check
  ." LONG_TURNS=" chat-turns . ." CAPACITY=" chat-turn-capacity .
  ." PROMPT_TOKENS=" cr-np @ . ." CONTEXT_USED=" fb-context-used . cr
  ." LONG_CONVERSATION_REUSE_OK" cr

  \ Context exhaustion is rejected before touching the neural state.
  fb-context-used { used-before }
  fb-cache-valid? { valid-before }
  12000 0 do i 2 mod 0= if [char] q else bl then cr-over i + c! loop
  0 cr-over 12000 chat-add
  cr-msg 65536 chat-build { over-len }
  cr-msg over-len cr-over-ids 20000 fb-tokenize { over-np }
  over-np fb-context-capacity > s" synthetic prompt exceeds capacity" check
  cr-over-ids over-np 1 ['] fb-generate-tokens-incremental catch 0<> 
    s" engine rejects over-capacity request" check
  chat-pop
  fb-context-used used-before = s" rejected request preserves context" check
  fb-cache-valid? valid-before = s" rejected request preserves cache" check
  ." EXHAUSTION_SAFE=1" cr

  \ /new equivalent: clear history and reset neural state.
  chat-clear fb-reset
  chat-turns 0= s" /new clears turns" check
  chat-turn-capacity 0= s" /new releases metadata" check
  0 cr-turn !
  0 s" Hello after reset. Reply only OK." run-turn
  ." RESET_OK=1" cr

  \ Unload releases the model; reload starts from empty state again.
  fb-close
  chat-clear
  small$ 2048 fb-open
  fb-sampler-greedy
  0 fb-set-stream
  8 fb-set-batch-size
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  0 cr-turn !
  0 s" Reloaded. Reply only OK." run-turn
  ." RELOAD_OK=1" cr

  \ Configured generation limit remains explicit: three generated tokens.
  chat-clear fb-reset
  0 s" Write a short greeting." chat-add
  build-tokens cr-ids swap 3 fb-generate-tokens-incremental
  fb-last-token-count 3 = s" explicit limit honored" check
  fb-stop-reason GEN-STOP-MAX = s" explicit limit stopped on MAX" check
  ." EXPLICIT_LIMIT_3_OK=1" cr

  fb-close
  chat-clear ;

run-conversation
." 009I4D1_CONVERSATION_REUSE_OK" cr
bye
