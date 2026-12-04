\ Experiment 009I.4C Milestone A — deterministic full-replay conversation baseline.
\ Establishes repeatable 5-turn baseline outputs and state consistency on
\ SmolLM2-135M and Qwen3.5-0.8B prior to incremental-reuse implementation.

require ../forthbrain.fs
require ../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: small$ ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;
: smollm$ ( -- a u ) s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" ;

Create bl-msg 32768 allot
Create bl-ids 1024 cells allot
Create bl-asst 4096 allot
Create bl-turn5-ids 1024 cells allot
Variable bl-turn5-np 0 bl-turn5-np !
Create bl-gen-a 32 cells allot
Create bl-gen-b 32 cells allot

: run-5turn-turn ( idx -- ng )
  case
    0 of 0 s" Remember the codeword COBALT. Reply only OK." chat-add endof
    1 of 0 s" How many bytes are in one Q8_0 block of 32 weights? Reply with just the number." chat-add endof
    2 of 0 s" What does GEMV stand for? Reply in four words." chat-add endof
    3 of 0 s" On Apple M3 Max, how many Performance CPU cores exist? Reply with just the number." chat-add endof
    4 of 0 s" What was the codeword from my first message? Reply with just the word." chat-add endof
  endcase
  bl-msg 32768 chat-build { mlen }
  bl-msg mlen bl-ids 1024 fb-tokenize { np }
  np bl-turn5-np !
  bl-ids bl-turn5-ids np cells move
  bl-ids np 12 fb-generate-tokens { ng }
  fb-stop-reason GEN-STOP-EOG = if ng 1- else ng then { ntext }
  cgen-out-ids ntext bl-asst 4096 fb-decode { alen }
  1 bl-asst alen chat-add
  ng ;

: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;

: check-smollm-baseline ( -- )
  smollm$ 256 fb-open
  s" smollm2" chat-select-id drop
  chat-init
  s" Keep answers brief." chat-system!
  fb-sampler-greedy
  0 fb-set-stream
  5 0 do i run-5turn-turn drop loop
  fb-last-token-count { ng1 }
  cgen-out-ids bl-gen-a ng1 cells move
  fb-model-vocab 4 * allocate throw { lo-a }
  cgen-logits-buf lo-a fb-model-vocab 4 * move

  \ Repeat Turn-5 forced replay and verify bit-exact logits and generated tokens
  fb-reset
  bl-turn5-ids bl-turn5-np @ 12 fb-generate-tokens { ng2 }
  ng1 ng2 = s" smollm2 baseline repeatable token count" check
  bl-gen-a cgen-out-ids ng1 cells bytes-eq? s" smollm2 baseline repeatable gen ids" check
  lo-a cgen-logits-buf fb-model-vocab 4 * bytes-eq? s" smollm2 baseline repeatable logits" check
  lo-a free throw
  fb-close ;

: check-qwen08b-baseline ( -- )
  fb-use-native
  8 fb-set-workers
  small$ 256 fb-open
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  s" Keep answers brief." chat-system!
  fb-sampler-greedy
  0 fb-set-stream
  5 0 do
    i run-5turn-turn drop
    ." QWEN08B_BL_TURN=" i 1+ . ." NP=" bl-turn5-np @ . ." GEN=" fb-last-token-count . cr
  loop
  fb-last-token-count { ng1 }
  cgen-out-ids bl-gen-a ng1 cells move
  fb-model-vocab 4 * allocate throw { lo-a }
  cgen-logits-buf lo-a fb-model-vocab 4 * move
  fb-model-width 4 * allocate throw { hi-a }
  s" q35m-hidden" evaluate drop hi-a fb-model-width 4 * move

  \ Repeat Turn-5 forced replay and verify bit-exact hidden, logits, and tokens
  fb-reset
  bl-turn5-ids bl-turn5-np @ 12 fb-generate-tokens { ng2 }
  ng1 ng2 = s" qwen08b baseline repeatable token count" check
  bl-gen-a cgen-out-ids ng1 cells bytes-eq? s" qwen08b baseline repeatable gen ids" check
  hi-a s" q35m-hidden" evaluate drop fb-model-width 4 * bytes-eq? s" qwen08b baseline repeatable hidden" check
  lo-a cgen-logits-buf fb-model-vocab 4 * bytes-eq? s" qwen08b baseline repeatable logits" check
  lo-a free throw
  hi-a free throw
  fb-close ;

: run-selected-baseline ( -- )
  s" FB_BL_MODEL" getenv dup 0= if 2drop s" smollm2" then
  2dup s" qwen08b" str= if
    2drop check-qwen08b-baseline ." BASELINE_QWEN08B_OK" cr
  else
    2drop check-smollm-baseline ." BASELINE_SMOLLM2_OK" cr
  then ;

run-selected-baseline
." 009I4C_BASELINE_OK" cr
bye
