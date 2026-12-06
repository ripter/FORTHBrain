\ FORTHBrain 009I.5A — A1 acceptance driver (production path).
\
\ A1: incumbent batch eligibility through q35m-prefill-exec / fb-generate-tokens.
\ Runs: model = I5A_MODEL (08b | 27b), prompt = I5A_PROMPT (w2 | long32),
\ through the exact production bindings (fb-use-native + fb-set-workers + fb-open).
\
\ NOTE: single `{ }` local groups only (Gforth maps multiple groups in reverse).

require ../../../forthbrain.fs
require ../../../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

: env-str ( name-a name-u def-a def-u -- a2 u2 )
  { na nu da du }
  na nu getenv dup 0= if
    2drop da du exit
  then ;

Create opt-buf-om 32 allot
Create opt-buf-pm 32 allot
Variable opt-len

: opt-copy ( env-name-a env-name-u def-a def-u buf -- a u )
  { na nu da du buff }
  na nu da du env-str ( va vu )
  opt-len !  buff  opt-len @  move
  buff opt-len @ ;

s" I5A_MODEL"  s" 08b" opt-buf-om  opt-copy 2constant opt-model
s" I5A_PROMPT" s" w2"  opt-buf-pm  opt-copy 2constant opt-pmode

Create pids-w2
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,
Create pids-long32
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 248068 , 271 , 248069 , 271 , 846 , 271 , 271 ,

\ dynamic lookups mirror the R002R probe (gate words exist only after model open)
: xt-of ( a u -- xt ) find-name dup 0= abort" 009I.5A: missing word" name>interpret ;

Variable p-ids
Variable p-np
Variable p-nw

: a1-probe ( -- )
  opt-model s" 27b" str= if 10 else 8 then p-nw !
  fb-use-native
  p-nw @ fb-set-workers
  8  fb-set-batch-size
  opt-model s" 27b" str= if
    s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 128 fb-open-experimental-27b
  else
    s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 320 fb-open
  then
  fb-worker-count p-nw @ = s" worker count" check

  opt-pmode s" long32" str= if
    pids-long32 p-ids ! 32 p-np !
  else
    pids-w2     p-ids ! 13 p-np !
  then

  fb-reset
  p-ids @ p-np @ 0 fb-generate-tokens drop

  \ A1 assertions through the production entry point
  fb-last-effective-batch 8 = s" A1 eff_batch=8" check
  fb-last-batch-fallback$ s" none" str= s" A1 fb=none" check
  s" q35m-ops-batch-compatible?" xt-of execute s" A1 batch-compatible" check
  s" q35m-q8-paired?"   xt-of execute s" A1 q8 paired"   check
  s" q35m-f16-paired?"  xt-of execute s" A1 f16 paired"  check
  s" q35m-bf16-paired?" xt-of execute s" A1 bf16 paired" check

  ." I5A_A1 model=" opt-model type
  ."  prompt=" opt-pmode type
  ."  workers=" p-nw @ .
  ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type cr

  fb-close ;

a1-probe
." I5A_A1_DONE" cr
bye