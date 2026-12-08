\ 010A — Qwen3.8-27B unified loading (graduated: ordinary /load, no
\ experimental selector): support classification, model info, batched
\ prefill, committed decode steps, logit parity with the legacy experimental
\ path, and replacement by Qwen3.5-0.8B.
\
\ Bounded representative workloads: 10 workers, batch 8, short prompt,
\ 8 committed tokens, two 27B loads per process (unified + legacy).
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
: m-27 ( -- a u )
  s" FB_ML_QWEN38_27B" env-path dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;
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
  s" Hello Hello Hello Hello Hello Hello Hello Hello"
  ml-ids 512 fb-tokenize ;
: ids ( -- a ) ml-ids ;

\ Execution configuration is provided by the driver environment
\ (FORTHBRAIN_WORKERS=10, FORTHBRAIN_BATCH_SIZE=8): the engine applies it at
\ load time, so no runtime configuration literals are needed.
: setup-native-b10 ( -- ) fb-use-native ;

: check-info-27 ( -- )
  fb-support-class 1 = s" 27B support class" check
  fb-model-config$ s" qwen35-27b" str= s" 27B config id" check
  fb-model-architecture$ s" qwen35" str= s" 27B architecture" check
  fb-model-name$ nip 0> s" 27B name" check
  fb-model-layers 64 = s" 27B layers" check
  fb-model-width 5120 = s" 27B width" check
  fb-model-vocab 248320 = s" 27B vocab" check
  fb-model-bytes 0> s" 27B working set" check ;

: run-unified ( -- )
  ." unified-load: " m-27 64 ['] fb-load catch 0= s" fb-load 27B (no experimental selector)" check
  check-info-27
  ."  class=" fb-support-class$ type ."  config=" fb-model-config$ type cr
  setup-native-b10
  fb-sampler-greedy
  ids p-np 1 fb-generate-tokens drop
  fb-last-effective-batch 1 > s" 27B batched prefill active" check
  fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" 27B no batch fallback" check
  \ batch evidence is recorded at the prefill boundary (010A.1, F6): printing
  \ after the decode continuation below would report the continuation's
  \ post-commit state instead of the prefill's effective batch.
  ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type cr
  s" 27-unified-prefill.bin" dump-logits
  7 fb-continue drop
  \ decode-proof: at least one committed decode step (2+ tokens imply >=1
  \ arch-step because iteration 0 samples the prefill logits); the logit-pair
  \ byte difference is asserted driver-side.
  fb-last-token-count 2 >= s" 27B committed decode tokens" check
  s" 27-unified-post.bin" dump-logits
  ."  tokens=" fb-last-token-count . cr
  fb-close ;

: run-legacy-exp ( -- )
  ." legacy-experimental-open: " m-27 64 ['] fb-open-experimental-27b catch 0= s" legacy experimental open" check
  check-info-27
  setup-native-b10
  fb-sampler-greedy
  ids p-np 1 fb-generate-tokens drop
  7 fb-continue drop
  fb-last-token-count 2 >= s" legacy 27B committed tokens" check
  s" 27-legacy-post.bin" dump-logits
  fb-close ;

: run-replace-08 ( -- )
  ." replace-27->08: " m-27 64 ['] fb-load catch 0= s" unified 27B load" check
  ." replace-27->08: " m-08 2048 ['] fb-load catch 0= s" unified 0.8B load" check
  fb-model-config$ s" qwen35-0.8b" str= s" replacement config" check
  fb-support-class$ s" supported" str= s" replacement class" check
  fb-experimental-27b? 0= s" 27B identity flag cleared" check
  fb-close ;

run-unified
run-legacy-exp
run-replace-08
." QWEN27B_LOAD_010A_OK" cr
bye
