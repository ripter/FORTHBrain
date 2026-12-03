\ Experiment 009I.2B recovery: token 760 at position 0, RC, capacity 64.
\ Uses the previously validated bit-identical ARM64 native BF16 GEMV.
\ Requires FB_EXPERIMENTAL_27B=1, FB_QWEN_MODEL (the pinned target GGUF),
\ and FB_OUTDIR (an existing directory for checkpoints, hidden state and logits).

require ../src/qwen35-model.fs

: q27s-require-auth ( -- )
  s" FB_EXPERIMENTAL_27B" getenv s" 1" compare 0<> if
    s" 009I.2B: set FB_EXPERIMENTAL_27B=1 for the single-token replay" exception throw
  then ;

q27s-require-auth
require ../src/bf16-native.fs

create q27s-path 1024 allot
variable q27s-outdir-len
variable q27s-path-len
variable q27s-layer-count

: q27s-path+ ( addr n -- )
  { addr n }
  q27s-path-len @ n + 1024 > if
    s" 009I.2B: checkpoint path too long" exception throw
  then
  addr q27s-path q27s-path-len @ + n move
  n q27s-path-len +! ;

: q27s-file ( addr n -- )
  { addr n }
  q27s-path q27s-path-len @ w/o create-file throw { fd }
  addr n fd write-file  fd close-file  swap throw throw ;

: q27s-dump ( addr n suffix-addr suffix-n -- )
  q27s-outdir-len @ q27s-path-len !
  q27s-path+
  q27s-file ;

: q27s-layer-hook ( addr n blk -- )
  { addr n blk }
  blk q27s-layer-count @ <> if
    s" 009I.2B: unexpected layer order" exception throw
  then
  q27s-outdir-len @ q27s-path-len !
  s" /tok0-l_out-" q27s-path+
  blk s>d <# #s #> q27s-path+
  s" .bin" q27s-path+
  addr n q27s-file
  1 q27s-layer-count +! ;

: q27s-run ( -- )
  s" FB_OUTDIR" getenv dup 0= if
    s" 009I.2B: set FB_OUTDIR to an existing checkpoint directory" exception throw
  then
  0 q27s-path-len !
  q27s-path+
  q27s-path-len @ q27s-outdir-len !
  s" FB_QWEN_MODEL" getenv brain-open
  brain-map-size @ 31457991680 <> if
    s" 009I.2B: target file size does not match the experimental profile" exception throw
  then
  q35m-validate-target-27b
  bf16-act-reference
  ['] rms-norm-f32-ggml is op-rmsnorm
  ['] gemv-q8_0-q8_0-ggml is op-matvec-q8_0
  ['] gemv-bf16-f32-forth-fused2 is op-matvec-bf16
  ['] q27s-layer-hook is q35m-layer-hook
  q35m-init
  64 q35m-alloc
  0 q27s-layer-count !
  q35m-logits-bytes allocate throw { logits }

  760 logits q35m-step
  q35m-hidden s" /tok0-hidden.bin" q27s-dump
  logits q35m-logits-bytes s" /tok0-logits.bin" q27s-dump
  ." LAYERS=" q27s-layer-count @ . cr
  ." REC_LAYERS=" q35r-n-linear @ . cr
  ." FULL_LAYERS=" q35-n-full @ . cr
  ." VOCAB=" q35m-vocab . cr
  ." OP_BF16=" action-of op-matvec-bf16 .xt-name cr
  ." ALLOC_BYTES=" q35m-alloc-bytes . cr
  ." LEN=" q35m-len . cr
  ." VALID=" q35m-valid? if 1 else 0 then . cr
  ." LAST_POS=" q35r-last-pos @ . cr
  ." DEPTH=" depth . cr

  logits free throw
  q35m-free
  brain-close
  ." FINAL_DEPTH=" depth . cr
  ." Q27B_SINGLE_OK" cr ;

q27s-run
bye
