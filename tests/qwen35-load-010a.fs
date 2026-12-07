\ 010A — Qwen3.5-0.8B unified loading: support classification, model info,
\ batched prefill, committed decode steps, incremental reuse, logit parity
\ with the legacy path, unload/reload.
\
\ Bounded: 0.8B only; three loads in one process (unified, legacy, unified
\ reload) with brief generations.
require ../forthbrain.fs

\ Ambient-stack hygiene: a cold libcc cache can leave garbage below the
\ script's own data while its ABI modules compile at require time; purge
\ both stacks so argument passing is deterministic.
: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u }
  a u getenv dup 0= if 2drop s" " then ;
: ev-out ( -- a u ) s" FB_ML_OUT" env-path ;
: m-08 ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" env-path dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

Create ml-ids 512 cells allot
Create ml-o-buf 320 allot
Variable ml-o-len 0 ml-o-len !

: ml-o-append ( a u -- )
  { a u }
  ml-o-len @ u + 320 > if drop exit then
  a ml-o-buf ml-o-len @ + u move
  u ml-o-len +! ;
: ml-o-reset ( -- ) 0 ml-o-len ! ;
: dump-logits ( name-a name-u -- )
  ml-o-reset
  ev-out ml-o-append
  s" /" ml-o-append
  ml-o-append
  ml-o-buf ml-o-len @ w/o create-file throw dup >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;

: p-np ( -- n )
  s" Hello Hello Hello Hello Hello Hello Hello Hello Hello Hello"
  ml-ids 512 fb-tokenize ;
: ids ( -- a ) ml-ids ;

: np-check ( n -- n )
  dup 8 >= s" prompt token count" check ;

\ Execution configuration is provided by the driver environment
\ (FORTHBRAIN_WORKERS=8, FORTHBRAIN_BATCH_SIZE=8): the engine applies it at
\ load time, so no runtime configuration literals are needed.
: setup-native-b8 ( -- ) fb-use-native ;

: continue-7 ( -- )
  7 fb-continue drop ;

: check-batch ( -- )
  fb-last-effective-batch 1 > s" batched prefill active" check
  fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" no batch fallback" check ;

\ The decode-proof is the byte-differing logit pair (compared driver-side);
\ here we require at least two committed tokens, which implies at least one
\ decode forward step (iteration 0 samples the prefill logits).
: check-decoded ( -- )
  fb-last-token-count 2 >= s" two committed tokens (>=1 decode step)" check ;

: check-info ( -- )
  fb-support-class 1 = s" support class" check
  fb-support-class$ s" supported" str= s" class name" check
  fb-model-config$ s" qwen35-0.8b" str= s" config id" check
  fb-model-architecture$ s" qwen35" str= s" architecture" check
  fb-model-name$ nip 0> s" model name" check
  fb-model-quant$ nip 0> s" quant summary" check
  fb-model-bytes 0> s" working set" check ;

: run-incremental ( -- )
  ml-ids p-np 1+ 1 fb-generate-tokens-incremental drop ;
: run-unified ( -- )
  ." unified-load: " m-08 2048 ['] fb-load catch 0= s" fb-load 08b" check
  check-info
  ."  class=" fb-support-class$ type ."  config=" fb-model-config$ type ."  quant=" fb-model-quant$ type cr
  setup-native-b8
  fb-sampler-greedy
  ids p-np np-check 1 fb-generate-tokens drop
  check-batch
  ."  batch-eff=" fb-last-effective-batch . ."  fb=" fb-last-batch-fallback$ type cr
  s" 08-unified-prefill.bin" dump-logits
  continue-7
  check-decoded
  s" 08-unified-post.bin" dump-logits
  ."  tokens=" fb-last-token-count . cr
  \ incremental conversation reuse: extending the prompt with the first
  \ generated token should reuse the cached prefix (hard assertion lives in
  \ the dedicated reuse suites 009I.4C/009I.5B; here it is reported as
  \ evidence through the unified loading path)
  0 ['] fb-last-token-id catch if
    ."  reuse-skip" cr
  else
    ml-ids p-np cells + !
    ['] run-incremental catch if
      ."  reuse-fail:" error$ type cr
    else
      ."  reused=" fb-last-reused-tokens . cr
    then
  then
  fb-close ;

: run-legacy ( -- )
  ." legacy-open: " m-08 2048 ['] fb-open catch 0= s" fb-open 08b" check
  check-info
  setup-native-b8
  fb-sampler-greedy
  ids p-np np-check 1 fb-generate-tokens drop
  check-batch
  continue-7
  check-decoded
  s" 08-legacy-post.bin" dump-logits
  fb-close ;

: run-reload ( -- )
  ." unified-reload: " m-08 2048 ['] fb-load catch 0= s" fb-load reload" check
  check-info
  fb-close ;

run-unified
run-legacy
run-reload
." QWEN35_LOAD_010A_OK" cr
bye
