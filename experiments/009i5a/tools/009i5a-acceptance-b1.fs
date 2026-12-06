\ FORTHBrain 009I.5A — B1 acceptance: custom-operation fallback retained.
\
\ A user-supplied op-matvec-bf16 (genuine kernel, but published in NO contract
\ record) must force sequential prefill: eff_batch=1, fb=custom-op, no crash,
\ through the production entry point.

require ../../../forthbrain.fs
require ../../../src/bf16.fs
require ../../../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

Create pids-w2
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,

: b1-run ( -- )
  fb-use-native
  8 fb-set-workers
  8 fb-set-batch-size
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 320 fb-open
  fb-sampler-greedy
  0 fb-set-stream

  \ genuine bf16 kernel bound as a custom op; not declared in any record.
  \ Resolved at runtime: the native bf16 module loads with the backend at open.
  s" gemv-bf16-f32-forth-fused4" find-name dup 0= abort" 009I.5A: missing fused4"
  name>interpret is op-matvec-bf16

  fb-reset
  pids-w2 13 0 fb-generate-tokens drop

  fb-last-effective-batch 1 = s" B1 eff_batch=1" check
  fb-last-batch-fallback$ s" custom-op" str= s" B1 fb=custom-op" check

  ." I5A_B1 eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type cr

  fb-close ;

b1-run
." I5A_B1_DONE" cr
bye