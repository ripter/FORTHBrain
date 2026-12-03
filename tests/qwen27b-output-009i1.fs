\ Experiment 009I.1 — bounded untied BF16 vocabulary projection on the 27B target.
\
\ Allocates one small model state (cap 1) and runs only:
\   deterministic F32 activation -> final RMSNorm -> full vocabulary projection.
\ No transformer layer is executed. The Python validator independently applies
\ the same norm and BF16 matrix rows read directly from the GGUF.
\
\ Outputs: build/009i1/output-norm.bin, build/009i1/output-logits.bin

require ../src/qwen35-model.fs

Variable dfd
: dump-file ( addr n a u -- )
  w/o create-file throw dfd !  dfd @ write-file throw  dfd @ close-file throw ;

: target-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;

: fill-x ( -- )
  q35-d-model @ 0 ?do
    i 37 * 101 mod 50 - s>f 100e f/ q35m-x i 4 * + sf!
  loop ;

target-path brain-open
q35m-validate-target-27b
q35m-init
1 q35m-alloc

." OUT_TID=" q35m-out-tid @ . cr
." TOK_TID=" q35m-tok-tid @ . cr
." TIED=" q35m-tied @ . cr
." OUT_TYPE=" q35m-out-type @ . cr
." OUT_NE0=" q35m-out-tid @ 0 brain-tensor-ne . cr
." OUT_NE1=" q35m-out-tid @ 1 brain-tensor-ne . cr
." OUT_NBYTES=" q35m-out-tid @ brain-tensor-nbytes . cr
." NORM_TYPE=" q35m-norm-tid @ brain-tensor-type . cr
." NORM_NE0=" q35m-norm-tid @ 0 brain-tensor-ne . cr
." VOCAB=" q35m-vocab . cr
." LOGITS_BYTES=" q35m-logits-bytes . cr
." BF16_DISPATCH=" action-of op-matvec-bf16 .xt-name cr

fill-x
q35m-final-norm
q35m-x q35-d-model @ 4 * s" build/009i1/output-norm.bin" dump-file

Variable logits
q35m-logits-bytes allocate throw logits !
logits @ q35m-logits
logits @ q35m-logits-bytes s" build/009i1/output-logits.bin" dump-file
logits @ free throw
." OUTPUT_DONE=1" cr
q35m-free brain-close bye
