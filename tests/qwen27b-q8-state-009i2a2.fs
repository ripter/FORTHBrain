\ FORTHBrain Experiment 009I.2A.2 — Q8_0 GEMV mode state invalidation and hook test.
\
\ Verifies that switching op-matvec-q8_0 between gemv-q8_0-q8_0-scalar and
\ gemv-q8_0-q8_0-ggml invalidates persistent recurrent/full/model state,
\ rejects steps on invalid state, restores determinism after reset, preserves
\ hooks, and restores scalar output bit-for-bit.

require ../src/qwen35-model.fs

Variable q8s-hook-count 0 q8s-hook-count !
: q8s-count-hook ( addr n -- ) 2drop 1 q8s-hook-count +! ;

: q8s-buf= ( a b n -- flag )
  { a b n }
  true
  n 0 ?do
    a i + c@ b i + c@ <> if drop false leave then
  loop ;

: q8s-run ( -- )
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" brain-open
  q35m-init
  8 q35m-alloc
  q35-d-model @ 4 * { dbytes }
  dbytes allocate throw { x }
  dbytes allocate throw { out-a }
  dbytes allocate throw { out-b }
  dbytes allocate throw { out-c }
  q35m-vocab 4 * allocate throw { logits }

  \ Fill deterministic input x
  q35-d-model @ 0 ?do
    i 17 mod 8 - s>f 0.05e f* x i 4 * + sf!
  loop

  \ 1. Scalar Q8_0 mode on recurrent block 0
  q35m-use-q8-portable
  q35r-reset
  x out-a 0 0 q35r-block-token
  ." SCALAR_VALID_BEFORE=" q35r-valid? if 1 else 0 then . cr

  \ 2. Switch to GGML Q8_0 mode -> must invalidate q35r-valid?
  q35m-use-q8-ggml
  ." GGML_INVALIDATED_REC=" q35r-valid? if 0 else 1 then . cr

  \ 3. Stepping while invalid must throw
  x out-b 1 0 ['] q35r-block-token catch
  ." INVALID_STEP_THREW=" 0<> if 1 else 0 then . cr 2drop 2drop

  \ 4. Reset, step in GGML mode, verify valid
  q35r-reset
  x out-b 0 0 q35r-block-token
  ." GGML_VALID_AFTER_RESET=" q35r-valid? if 1 else 0 then . cr

  \ 5. Switch back to scalar, reset, replay -> bit-identical to out-a
  q35m-use-q8-portable
  ." SCALAR_INVALIDATED_REC=" q35r-valid? if 0 else 1 then . cr
  q35r-reset
  x out-c 0 0 q35r-block-token
  ." SCALAR_REPLAY_BIT_EQUAL=" out-a out-c dbytes q8s-buf= if 1 else 0 then . cr

  \ 6. Model-level invalidation check
  q35m-reset
  760 logits q35m-step
  ." MODEL_VALID_BEFORE=" q35m-valid? if 1 else 0 then . cr
  q35m-use-q8-ggml
  ." MODEL_INVALIDATED=" q35m-valid? if 0 else 1 then . cr
  q35m-use-q8-portable
  q35m-reset

  \ 7. Hook firing in GGML Q8_0 mode
  q35m-use-q8-ggml
  0 q8s-hook-count !
  ['] q8s-count-hook is q35-ffn-act-hook
  q35r-reset
  x out-b 0 0 q35r-block-token
  ." HOOK_FIRED=" q8s-hook-count @ 1 = if 1 else 0 then . cr
  ['] 2drop is q35-ffn-act-hook
  q35m-use-q8-portable

  logits free throw
  out-c free throw out-b free throw out-a free throw x free throw
  q35m-free brain-close
  ." Q8_STATE_OK" cr
  ." FINAL_DEPTH=" depth . cr ;

q8s-run
bye
