\ FORTHBrain 009I.5A — Incumbent logit-capture driver (pre/post change reference).
\
\ Drives prefill and decode through the PRODUCTION entry points only:
\   fb-generate-tokens -> cgen-from-tokens -> arch-prefill -> q35m-prefill-exec
\
\ For each (model, prompt-mode) run it writes:
\   <out>/<model>-<prompt>-prefill.bin  (vocab*4 bytes; last prefill-token logits)
\   <out>/<model>-<prompt>-decode.bin   (vocab*4 bytes; final decode-token logits)
\ and appends a gate probe line to I5A_PROBE_FILE (if set).
\
\ Env vars:
\   I5A_MODEL  : 08b | 27b
\   I5A_PROMPT : w2 | long32
\   I5A_OUT    : output directory
\   I5A_GEN    : generated tokens for the decode capture (default 8)
\
\ NOTE: this driver deliberately avoids multiple independent `{ }` local groups,
\ which this Gforth maps in reverse order. State is carried in variables.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

\ name-a name-u def-a def-u -> a2 u2  (env value if set, else default)
\ This Gforth's `getenv ( c-addr u -- c-addr2 u2 )` returns (0 0) on miss.
: env-str ( name-a name-u def-a def-u -- a2 u2 )
  { na nu da du }
  na nu getenv dup 0= if
    2drop da du exit
  then ;

\ name-a name-u dflt -> n  (parsed env value if set, else default)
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

s" I5A_MODEL"  s" 08b" opt-buf-om  opt-copy 2constant opt-model
s" I5A_PROMPT" s" w2"  opt-buf-pm  opt-copy 2constant opt-pmode

\ R002 prompt tables (byte-identical to the R002 M5 harness; valid in 0.8B and 27B).
Create pids-w2
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,
Create pids-long32
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 248068 , 271 , 248069 , 271 , 846 , 271 , 271 ,

Create path-buf 512 allot
Variable pn-v

: path-append ( a u -- )
  { a u }
  a path-buf pn-v @ + u move
  u pn-v +! ;

: path-char ( c -- )
  path-buf pn-v @ + c!
  1 pn-v +! ;

: build-path ( suffix-a suffix-u -- path-a path-u )
  0 pn-v !
  s" I5A_OUT" s" ." env-str path-append
  [char] / path-char
  opt-model s" 27b" str= if s" 27b-" else s" 08b-" then path-append
  opt-pmode s" long32" str= if s" long32-" else s" w2-" then path-append
  path-append
  path-buf pn-v @ ;

: write-bin ( addr bytes path-a path-u -- )
  w/o create-file throw >r
  r@ write-file throw
  r> close-file throw ;

Variable probe-fd 0 probe-fd !

: num>str ( n -- a u ) s>d <# #s #> ;

: probe-begin ( -- )
  s" I5A_PROBE_FILE" getenv dup 0= if 2drop exit then
  { pf pu }
  pf pu w/o create-file throw probe-fd ! ;

: probe-emit ( a u -- )
  probe-fd @ 0= if 2drop exit then
  probe-fd @ write-file throw
  s" \n" probe-fd @ write-file throw ;

: probe-end ( -- )
  probe-fd @ 0= if exit then
  probe-fd @ close-file throw
  0 probe-fd ! ;

Variable p-ids
Variable p-np
Variable p-ngen
Variable p-nw

: dump-pre ( -- )
  fb-reset
  p-ids @ p-np @ 0 fb-generate-tokens drop
  cgen-logits-buf fb-model-vocab 4 * s" prefill.bin" build-path write-bin ;

: dump-dec ( -- )
  fb-reset
  p-ids @ p-np @ p-ngen @ fb-generate-tokens drop
  cgen-logits-buf fb-model-vocab 4 * s" decode.bin" build-path write-bin ;

: i5a-main ( -- )
  opt-model s" 27b" str= if 1 else 0 then { is27 }
  is27 if 10 else 8 then p-nw !
  p-nw @ fb-set-workers
  fb-use-native
  8 fb-set-batch-size

  is27 if
    s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 128 fb-open-experimental-27b
  else
    s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 320 fb-open
  then
  fb-worker-count p-nw @ = s" worker count" check

  fb-sampler-greedy
  0 fb-set-stream

  probe-begin

  opt-pmode s" long32" str= if
    pids-long32 p-ids ! 32 p-np !
  else
    pids-w2     p-ids ! 13 p-np !
  then

  s" I5A_GEN" 8 env-int-or p-ngen !

  dump-pre

  \ gate probe after a production prefill
  s" I5A_PROBE model=" probe-emit  opt-model probe-emit
  s" prompt=" probe-emit    opt-pmode probe-emit
  s" workers=" probe-emit   p-nw @ num>str probe-emit
  s" eff_batch=" probe-emit fb-last-effective-batch num>str probe-emit
  s" fb=" probe-emit        fb-last-batch-fallback$ probe-emit
  s" compatible=" probe-emit
  s" q35m-ops-batch-compatible?" find-name dup 0= if
    drop s" unavailable" probe-emit
  else
    name>interpret execute
    if s" true" else s" false" then
    probe-emit
  then

  probe-end

  dump-dec

  fb-close
  ." I5A_DONE model=" opt-model type
  ."  prompt=" opt-pmode type
  ."  nw=" p-nw @ .
  ."  ngen=" p-ngen @ . cr ;

i5a-main
bye