\ Deterministic allocation faults and a byte-level CLI growth check.
Variable fault-countdown 0 fault-countdown !
: allocate ( bytes -- addr ior )
  fault-countdown @ if
    -1 fault-countdown +!
    fault-countdown @ 0= if drop 0 -59 exit then
  then
  allocate ;

require ../../tools/cli/cli.fs
s" qwen38-27b" chat-select-id drop

: check ( flag a u -- ) rot if 2drop else exception throw then ;

: grow-reply ( -- )
  cli-assistant-reset
  4096 cli-assistant-grow
  cli-asst 4096 [char] A fill
  4096 cli-asst-len !
  s" Z" cli-emit cr
  cli-asst-len @ 4097 = s" grew to 4097 bytes" check
  cli-asst 4096 + c@ [char] Z = s" new appended byte is correct" check
  0 { matches }
  4096 0 do cli-asst i + c@ [char] A = if matches 1+ to matches then loop
  ." GROWTH_PREFIX_MATCHED_BYTES=" matches . ." /4096" cr
  ." GROWTH_FIRST_RETAINED_BYTE=" cli-asst c@ . cr
  cli-assistant-reset ;

: failed-serializer-copy ( -- )
  s" qwen38-27b" chat-select-id drop chat-init
  0 s" first message" chat-add
  1 s" second message" chat-add
  \ Build buffer, formatter metadata, first message, then fail the second message.
  4 fault-countdown !
  ['] chat-build-alloc catch { ior }
  ior -59 = s" injected formatter allocation failure reached caller" check
  chat-turns 2 = s" source history survived formatter failure" check
  ." FORMAT_OOM=" ior . ."  TRANSIENT_TURNS=" qchat-turns .
  ."  TRANSIENT_CAPACITY=" qchat-turn-cap @ . cr
  chat-clear
  ." TRANSIENT_TURNS_AFTER_GENERIC_CLEAR=" qchat-turns . cr
  0 s" retry after failure" chat-add
  chat-build-alloc 0> s" serializer recovered" check free throw
  qchat-turns 0= s" successful retry cleaned formatter storage" check
  chat-clear ;

: metadata-size-overflow ( -- )
  64 cell 8 * = s" probe expects 64-bit cells" check
  \ Both helpers multiply a requested count by 24. This count wraps to 24 bytes.
  1 61 lshift 1+ dup chat-turn-grow qchat-turn-grow
  ." WRAPPED_GENERIC_CAP=" chat-turn-capacity .
  ."  WRAPPED_QWEN_CAP=" qchat-turn-cap @ . cr
  \ No writes through the falsely advertised capacity.
  chat-clear qchat-clear ;

Variable ascii-tok
Create ascii-ids 8 cells allot
: fixed-answer ( addr n -- tok ) 2drop ascii-tok @ ;
: fail-next-allocation ( tok i -- stop? ) 2drop 1 fault-countdown ! false ;
: normal-token-hook ( tok i -- stop? ) 2drop false ;

: cli-rollback ( -- )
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
  fault-countdown @ 0= s" final insertion hit injected fault" check
  chat-turns 2 = s" failed exchange rolled back textual turn" check
  0 chat-turn$ s" first request" str= s" prior user text intact" check
  1 chat-turn$ s" A" str= s" prior assistant text intact" check
  ." ASSISTANT_OOM_HISTORY_TURNS=" chat-turns .
  ."  CONTEXT_BEFORE=" initial-used . ."  AFTER=" fb-context-used .
  ."  CACHE_VALID=" fb-cache-valid? 0<> abs . cr
  s" replacement request" cli-ask
  fb-last-replay-reason CGEN-REPLAY-PREFIX-MISMATCH = s" retry rejected stale prefix" check
  chat-turns 4 = s" retry committed full exchange" check
  ." ASSISTANT_OOM_RETRY_FULL_REPLAY=1" cr
  cli-unload
  chat-turns 0= cli-asst 0= and s" unload released storage" check ;

grow-reply
failed-serializer-copy
metadata-size-overflow
cli-rollback
." CONVERSATION_PROBES_COMPLETE" cr
bye
