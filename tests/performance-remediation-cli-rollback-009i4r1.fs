\ FORTHBrain 009I.4R.1 — R10: failed assistant commit must not leave a stale
\ advanced neural sequence silently reusable.

Variable fault-countdown 0 fault-countdown !
: allocate ( bytes -- addr ior )
  fault-countdown @ if
    -1 fault-countdown +!
    fault-countdown @ 0= if drop 0 -59 exit then
  then
  allocate ;

require ../tools/cli/cli.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
Variable ascii-tok
Create ascii-ids 8 cells allot
: fixed-answer ( addr n -- tok ) 2drop ascii-tok @ ;
: fail-next-allocation ( tok i -- stop? ) 2drop 1 fault-countdown ! false ;
: normal-token-hook ( tok i -- stop? ) 2drop false ;

: run-rollback ( -- )
  cli-init
  fb-use-portable
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 96 fb-open
  s" A" ascii-ids 8 fb-tokenize 1 = s" single ASCII fixture token" check
  ascii-ids @ ascii-tok !
  ['] fixed-answer is op-select-token
  1 cli-max-tokens !
  s" first request" cli-ask
  chat-turns 2 = s" baseline exchange committed" check
  fb-context-used { initial-used }
  ['] fail-next-allocation fb-set-token-hook
  s" rejected request" cli-ask
  ['] normal-token-hook fb-set-token-hook
  fault-countdown @ 0= s" final assistant insertion hit injected fault" check
  chat-turns 2 = s" failed exchange rolled back textual turn" check
  0 chat-turn$ s" first request" str= s" prior user text intact" check
  1 chat-turn$ s" A" str= s" prior assistant text intact" check
  fb-cache-valid? 0= s" failed assistant commit invalidated neural cache" check
  cgen-pending-tok @ 0< cgen-pending-len @ 0< and s" failed assistant commit dropped pending state" check
  ." ASSISTANT_OOM_HISTORY_TURNS=" chat-turns .
  ."  CONTEXT_BEFORE=" initial-used . ."  AFTER=" fb-context-used .
  ."  CACHE_VALID=" fb-cache-valid? 0<> abs . cr
  s" replacement request" cli-ask
  fb-last-full-replay? s" retry performed a full replay" check
  fb-last-reused-tokens 0= s" retry reused no stale tokens" check
  fb-last-replay-reason CGEN-REPLAY-INVALID = s" retry rejected invalidated state" check
  chat-turns 4 = s" retry committed full exchange" check
  ." ASSISTANT_OOM_RETRY_FULL_REPLAY=1" cr
  cli-unload
  chat-turns 0= cli-asst 0= and s" unload released storage" check ;

run-rollback
." 009I4R1_CLI_ROLLBACK_OK" cr
bye
