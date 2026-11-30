\ FORTHBrain Experiment 005 — Interactive REPL Demonstration on a Real GGUF Model
\
\ Prerequisites:
\   1. Build Forth-authored native GEMV libraries once from repo root:
\        sh bench/build-q4_0-q8_0.sh && sh bench/build-gemv-q4_0-q8_0.sh
\   2. Have build/models/SmolLM2-135M-Instruct-Q4_0.gguf available (not tracked in Git).
\
\ Run from repository root (no restart between steps):
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/brain-repl-demo.fs

require ../src/brain.fs
require ../src/interactive-wrappers.fs

." === 1. Open real GGUF Brain (read-only mmap, zero weight copy) ===" cr
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
brain-info

." === 2. Inspect representative metadata & real tensors ===" cr
s" llama.block_count" brain-kv-find brain-kv-u32 ."   llama.block_count = " . cr
s" llama.embedding_length" brain-kv-find brain-kv-u32 ."   llama.embedding_length = " . cr
s" llama.feed_forward_length" brain-kv-find brain-kv-u32 ."   llama.feed_forward_length = " . cr
s" tokenizer.ggml.tokens" brain-kv-find dup ."   vocab_size = " brain-kv-arr-len .
."  tok[0]=" 0 brain-kv-arr-str type cr

s" blk.0.ffn_gate.weight" brain-tensor-find constant GATE-TID
GATE-TID brain-tensor-info
s" blk.0.ffn_down.weight" brain-tensor-find brain-tensor-info

." === 3. Prepare deterministic Q8_0 activation vector (K = 576 = 18 blocks) ===" cr
GATE-TID 0 brain-tensor-ne constant REAL-K
GATE-TID 1 brain-tensor-ne constant REAL-M
REAL-K 5 rshift constant REAL-NB
REAL-NB 34 * allocate throw constant act-x
REAL-M  4 *  allocate throw constant out-y

\ Deterministic activation: block b has d = 0.0625 (0x2C00), qs[j] = ((b*7 + j*3) mod 19) - 9
: init-real-act ( -- )
  REAL-NB 0 do
    act-x i 34 * + { blk }
    $00 blk c!  $2c blk 1+ c!
    32 0 do
      j 7 * i 3 * + 19 mod 9 -
      blk 2 + i + c!
    loop
  loop ;

init-real-act

: .sample-y ( -- )
  ."   y[0..4] = [ "
  5 0 do out-y i 4 * + sf@ f. loop
  ." ]  y[M-1] = " out-y REAL-M 1- 4 * + sf@ f. cr ;

." === 4. Execute default optimized GEMV (fused4) directly on mapped model bytes ===" cr
matvec-info
GATE-TID act-x out-y brain-matvec-q4-q8
.sample-y

." === 5. Switch interactively to portable scalar Forth & parallel 4T pool ===" cr
' gemv-q4-q8-scalar matvec-use
matvec-info
GATE-TID act-x out-y brain-matvec-q4-q8
.sample-y

4 matvec-parallel-on
' gemv-q4-q8-forth-rowloop matvec-parallel-kernel
matvec-info
GATE-TID act-x out-y brain-matvec-q4-q8
.sample-y
matvec-parallel-off
matvec-reset

." === 6. Define a NEW user intervention at runtime & apply it to real weights ===" cr
0 Value real-base-xt
: user-real-intervention ( W x y M K -- )
  { W x y M K }
  W x y M K real-base-xt execute
  M 0> if
    y sf@ 2e f* y sf!
    M 0 do
      y i 4 * + dup sf@ 1.5e f+ sf!
    loop
  then ;

matvec-current to real-base-xt
' user-real-intervention matvec-use
enable-check-finite
enable-stats
matvec-info
GATE-TID act-x out-y brain-matvec-q4-q8
."   stats: " .matvec-stats
."   nonfinite_detected=" nonfinite-count @ . cr
.sample-y

." === 7. Restore default implementation & re-run on real weights ===" cr
matvec-reset
matvec-info
GATE-TID act-x out-y brain-matvec-q4-q8
.sample-y

." === 8. Safely close Brain and free activation/output buffers ===" cr
brain-close
."   brain-open? = " brain-open? . cr
act-x free throw
out-y free throw
bye
