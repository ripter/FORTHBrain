\ FORTHBrain Experiment 007A — Interactive Full-Model Programmability Demo (Optimized)
\
\ Single continuous Gforth session (zero restarts):
\   1. Open SmolLM2-135M with Experiment 007A Forth-authored native defaults
\      (Q4_0 fused4, Q4_1 fused2, Q8_0 fused2, NEON Q8_0/Q8_1 activation quantizers).
\   2. Execute the complete 30-layer model on "The capital of France is" (seq=5).
\   3. Install a localized single-block intervention (`damp-blk15-block`, 0.5x on
\      blk.15 output only), re-run, and observe logit & ranking changes.
\   4. Restore `op-transformer-block` and verify bit-exact (0.0) reproduction.
\   5. Switch live to `model-use-portable` (preserving portable reference paths),
\      re-run, measure difference vs native, restore `model-use-native`, and shut down.
\
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/model-opt-repl-demo.fs

require ../src/model-forward.fs

: .yn ( f -- ) if ." yes" else ." no" then ;

." === 1. Open SmolLM2-135M & inspect Experiment 007A native operation bindings ===" cr
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
brain-info
8 model-alloc
."   n_layer=" model-n-layer 0 .r ."  vocab=" model-vocab-size 0 .r
."  tied_output=" model-tied-output? .yn
."  scratch_bytes=" model-scratch-bytes 0 .r cr
model-ops-info

5 constant DEMO-SEQ
Create demo-toks 504 , 3575 , 282 , 4649 , 314 ,
model-vocab-size 4 * allocate throw constant logits-nat
model-vocab-size 4 * allocate throw constant logits-mod
model-vocab-size 4 * allocate throw constant logits-rest
model-vocab-size 4 * allocate throw constant logits-port

: logits-max-abs-diff ( a b n -- ) ( F: -- maxd )
  { a b n }
  0e
  n 0 do a i 4 * + sf@ b i 4 * + sf@ f- fabs fmax loop ;

: logits-rms-diff ( a b n -- ) ( F: -- rmsd )
  { a b n }
  0e
  n 0 do a i 4 * + sf@ b i 4 * + sf@ f- fdup f* f+ loop
  n s>f f/ fsqrt ;

." === 2. Optimized native 30-layer forward pass (seq=5, last_pos) ===" cr
demo-toks logits-nat 0 DEMO-SEQ model-forward-last   \ warmup
utime drop
demo-toks logits-nat 0 DEMO-SEQ model-forward-last
utime drop swap - ."   elapsed_us=" 0 .r cr
."   Native baseline top-5 candidates (raw GGUF pieces):" cr
logits-nat model-vocab-size 5 logits-print-topk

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
."   Logit delta vs native baseline: max_abs=" logits-mod logits-nat model-vocab-size logits-max-abs-diff f.
."  rms=" logits-mod logits-nat model-vocab-size logits-rms-diff f. cr

." === 4. Restore original op-transformer-block & verify bit-exact reproduction ===" cr
orig-blk-xt is op-transformer-block
."   op-transformer-block -> " action-of op-transformer-block .xt-name cr
demo-toks logits-rest 0 DEMO-SEQ model-forward-last
."   Restored vs native baseline: max_abs=" logits-rest logits-nat model-vocab-size logits-max-abs-diff f.
."  rms=" logits-rest logits-nat model-vocab-size logits-rms-diff f. cr

." === 5. Live switch to portable reference paths (`model-use-portable`) ===" cr
model-use-portable
model-ops-info
utime drop
demo-toks logits-port 0 DEMO-SEQ model-forward-last
utime drop swap - ."   portable elapsed_us=" 0 .r cr
."   Portable top-5 candidates:" cr
logits-port model-vocab-size 5 logits-print-topk
."   Portable vs native logits: max_abs=" logits-port logits-nat model-vocab-size logits-max-abs-diff f.
."  rms=" logits-port logits-nat model-vocab-size logits-rms-diff f. cr

." === 6. Restore native defaults & clean shutdown ===" cr
model-use-native
logits-nat  free throw
logits-mod  free throw
logits-rest free throw
logits-port free throw
model-free
brain-close
."   brain-open?=" brain-open? . ." m-ready=" m-ready @ . cr
bye
