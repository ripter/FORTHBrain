\ FORTHBrain Experiment 007 — Interactive Full-Model Programmability Demo
\
\ Single continuous Gforth session (zero restarts):
\   1. Open SmolLM2-135M and run the complete 30-layer model on "The capital of France is".
\   2. Capture baseline final-position vocabulary logits (49,152 FP32 values) & top-5.
\   3. Define a localized single-block intervention (`damp-blk15-block`) that intercepts
\      ONLY blk.15 (leaving blk.0..14 and blk.16..29 unmodified) and scales blk.15's
\      output hidden state by 0.5.
\   4. Re-run the complete 30-layer model, measure exact logit delta, and inspect new top-5.
\   5. Restore the original `op-transformer-block`, re-run, and confirm 0.0 (bit-identical)
\      reproduction of all 49,152 baseline logits.
\
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/model-repl-demo.fs

require ../src/model-forward.fs

." === 1. Open SmolLM2-135M & allocate reusable full-model scratch (max_seq=8) ===" cr
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
brain-info
8 model-alloc
: .yn ( f -- ) if ." yes" else ." no" then ;
."   n_layer=" model-n-layer 0 .r ."  vocab=" model-vocab-size 0 .r
."  tied_output=" model-tied-output? .yn
."  scratch_bytes=" model-scratch-bytes 0 .r cr

5 constant DEMO-SEQ
Create demo-toks 504 , 3575 , 282 , 4649 , 314 ,
model-vocab-size 4 * allocate throw constant logits-base
model-vocab-size 4 * allocate throw constant logits-mod
model-vocab-size 4 * allocate throw constant logits-rest

: logits-max-abs-diff ( a b n -- ) ( F: -- maxd )
  { a b n }
  0e
  n 0 do
    a i 4 * + sf@  b i 4 * + sf@  f- fabs fmax
  loop ;

: logits-rms-diff ( a b n -- ) ( F: -- rmsd )
  { a b n }
  0e
  n 0 do
    a i 4 * + sf@  b i 4 * + sf@  f- fdup f* f+
  loop
  n s>f f/ fsqrt ;

." === 2. Baseline complete 30-layer forward pass (default operations) ===" cr
."   op-transformer-block -> " action-of op-transformer-block .xt-name cr
."   op-lm-head           -> " action-of op-lm-head .xt-name cr
demo-toks logits-base 0 DEMO-SEQ model-forward-last
."   Baseline top-5 candidates (raw GGUF pieces):" cr
logits-base model-vocab-size 5 logits-print-topk

." === 3. Install localized single-block intervention on blk.15 (0.5x blk.15 output) ===" cr
0 Value orig-blk-xt
: damp-blk15-block ( inp out pos0 seq blk-idx -- )
  { inp out pos0 seq blk }
  inp out pos0 seq blk orig-blk-xt execute
  blk 15 = if
    seq model-d-model * 0 do
      out i 4 * + dup sf@ 0.5e f* sf!
    loop
  then ;

action-of op-transformer-block to orig-blk-xt
' damp-blk15-block is op-transformer-block
."   op-transformer-block -> " action-of op-transformer-block .xt-name cr

demo-toks logits-mod 0 DEMO-SEQ model-forward-last
."   Intervened top-5 candidates (blk.15 output scaled by 0.5x):" cr
logits-mod model-vocab-size 5 logits-print-topk
."   Logit delta vs baseline: max_abs=" logits-mod logits-base model-vocab-size logits-max-abs-diff f.
."  rms=" logits-mod logits-base model-vocab-size logits-rms-diff f. cr

." === 4. Restore original op-transformer-block & verify exact reproduction ===" cr
orig-blk-xt is op-transformer-block
."   op-transformer-block -> " action-of op-transformer-block .xt-name cr
demo-toks logits-rest 0 DEMO-SEQ model-forward-last
."   Restored top-5 candidates:" cr
logits-rest model-vocab-size 5 logits-print-topk
."   Restored vs baseline: max_abs=" logits-rest logits-base model-vocab-size logits-max-abs-diff f.
."  rms=" logits-rest logits-base model-vocab-size logits-rms-diff f. cr

." === 5. Clean shutdown ===" cr
logits-base free throw
logits-mod  free throw
logits-rest free throw
model-free
brain-close
."   brain-open?=" brain-open? . ." m-ready=" m-ready @ . cr
bye
