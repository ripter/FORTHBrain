\ FORTHBrain Experiment 007 — Minimal Next-Token Prediction Demonstration
\
\ Executes the complete 30-layer SmolLM2-135M reference Brain from a fixed
\ valid token sequence ("The capital of France is" -> [504, 3575, 282, 4649, 314])
\ through embedding lookup, all 30 transformer blocks, final RMSNorm, and tied
\ Q8_0 vocabulary projection to print top-10 candidate next tokens.
\
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/next-token-demo.fs

require ../src/model-forward.fs

." === FORTHBrain Experiment 007: Complete SmolLM2-135M Next-Token Prediction ===" cr
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
brain-info
8 model-alloc
: .yn ( f -- ) if ." yes" else ." no" then ;
."   n_layer=" model-n-layer 0 .r
."  d_model=" model-d-model 0 .r
."  vocab=" model-vocab-size 0 .r
."  tied_output=" model-tied-output? .yn
."  scratch_bytes=" model-scratch-bytes 0 .r cr

5 constant PROMPT-SEQ
Create prompt-toks 504 , 3575 , 282 , 4649 , 314 ,

." Input prompt token IDs (seq=5): "
: .prompt-toks ( -- )
  PROMPT-SEQ 0 do
    prompt-toks i cells + @ dup 0 .r
    ." [" model-token-piece type ." ] "
  loop cr ;
.prompt-toks

model-vocab-size 4 * allocate throw constant demo-logits

utime drop
prompt-toks demo-logits 0 PROMPT-SEQ model-forward-last
utime drop swap -
." Forward pass (30 blocks + final norm + tied Q8_0 LM head, last pos) elapsed_us=" 0 .r cr

." Top-10 predicted next tokens (raw GGUF vocabulary pieces, not detokenized text):" cr
demo-logits model-vocab-size 10 logits-print-topk

." Top-1 argmax token ID = " demo-logits model-vocab-size logits-argmax dup 0 .r
."  raw_piece=[" model-token-piece type ." ]" cr

demo-logits free throw
model-free
brain-close
." Clean shutdown: brain-open?=" brain-open? . ." m-ready=" m-ready @ . cr
bye
