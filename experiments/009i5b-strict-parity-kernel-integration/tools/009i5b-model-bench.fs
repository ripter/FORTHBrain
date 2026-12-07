\ FORTHBrain 009I.5B — bounded complete-model performance comparison.
\
\ ABBA order at the model level: for each trial the incumbent configuration is
\ measured first, then the candidate twice, then the incumbent again. All
\ measurements use the production entry points (fb-generate-tokens), recording
\ the engine's own prefill/decode/total microseconds per call plus the actual
\ effective batch and fallback reason.
\
\ Env vars:
\   I5B_MODEL  : 08b | 27b
\   I5B_PROMPT : w2 | long32
\   I5B_TRIALS : ABBA trials (default 3)
\   I5B_GEN    : generated tokens per decode measurement (default 7 for 08b,
\                1 committed decode step for 27b)
\
\ Single `{ }` locals group per definition (this Gforth maps multiple groups
\ in reverse order).

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if type cr abort" 009I5B CHECK FAILED" else 2drop then ;

: env-str ( name-a name-u def-a def-u -- a2 u2 )
  { na nu da du }
  na nu getenv dup 0= if
    2drop da du exit
  then ;

: env-int-or ( name-a name-u dflt -- n )
  { dflt }
  getenv dup 0= if 2drop dflt exit then
  0 0 2swap >number nip 0= if d>s else 2drop dflt then ;

Create opt-buf-om 32 allot
Create opt-buf-pm 32 allot
Variable opt-len

: opt-copy ( env-name-a env-name-u def-a def-u buf -- a u )
  { na nu da du buff }
  na nu da du env-str ( va vu )
  opt-len !  buff  opt-len @  move
  buff opt-len @ ;

s" I5B_MODEL"  s" 08b" opt-buf-om  opt-copy 2constant opt-model
s" I5B_PROMPT" s" w2"  opt-buf-pm  opt-copy 2constant opt-pmode

Create pids-w2
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,
Create pids-long32
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 248068 , 271 , 248069 , 271 , 846 , 271 , 271 ,

Variable p-ids
Variable p-nw
Variable p-nids
Variable p-ngen
: bind-and-run ( cfg -- )
  { cfg }
  cfg 1 = if
    p-nw @ 1 > if
      s" forthbrain-parallel-r002-strict" find-name dup 0= if
        2drop s" strict backend word missing" exception throw
      then
      p-nw @ swap name>interpret execute
    else
      s" forthbrain-use-r002-strict" find-name dup 0= if
        2drop s" strict backend word missing" exception throw
      then
      name>interpret execute
    then
  else
    p-nw @ 1 > if
      s" forthbrain-parallel-on" find-name dup 0= if
        2drop s" backend word missing" exception throw
      then
      p-nw @ swap name>interpret execute
    else
      s" forthbrain-use-native" find-name dup 0= if
        2drop s" backend word missing" exception throw
      then
      name>interpret execute
    then
  then
  fb-reset
  p-ids @ p-nids @ p-ngen @ fb-generate-tokens drop
  ." I5B_BENCH cfg=" cfg .
  ."  pref_us=" fb-last-prefill-us .
  ."  dec_us=" fb-last-decode-us .
  ."  total_us=" fb-last-total-us .
  ."  ttft_us=" fb-last-ttft-us .
  ."  eff_batch=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type
  ."  ngen=" fb-last-token-count . cr ;

: i5b-main ( -- )
  opt-model s" 27b" str= if 1 else 0 then { is27 }
  is27 if 10 else 8 then p-nw !
  p-nw @ fb-set-workers
  fb-use-native
  s" I5B_GEN" is27 if 1 else 7 then env-int-or p-ngen !
  s" I5B_TRIALS" 3 env-int-or { trials }
  is27 if
    s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 128 fb-open-experimental-27b
  else
    s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 320 fb-open
  then
  fb-worker-count p-nw @ = s" worker count" check
  8 fb-set-batch-size

  opt-pmode s" long32" str= if
    pids-long32 p-ids ! 32 p-nids !
  else
    pids-w2     p-ids ! 13 p-nids !
  then

  fb-sampler-greedy 0 fb-set-stream
  ." I5B_BENCH_START model=" opt-model type ."  prompt=" opt-pmode type
  ."  nw=" p-nw @ . ."  gen=" p-ngen @ . ."  trials=" trials . cr
  trials 0 ?do
    \ ABBA: incumbent, candidate, candidate, incumbent
    0 bind-and-run
    1 bind-and-run
    1 bind-and-run
    0 bind-and-run
  loop
  ." I5B_BENCH_DONE" cr
  fb-close ;

i5b-main
bye