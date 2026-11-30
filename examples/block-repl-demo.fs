\ FORTHBrain Experiment 006 — Interactive Transformer Block REPL Demonstration
\
\ Prerequisites:
\   1. Native Forth-authored GEMV libs built (sh bench/build-gemv-q4_0-q8_0.sh)
\   2. Reference Brain present at build/models/SmolLM2-135M-Instruct-Q4_0.gguf
\
\ Run from repository root (one continuous Gforth session, zero restarts):
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/block-repl-demo.fs

require ../src/transformer-block.fs

." === 1. Open SmolLM2-135M Brain & allocate reusable block scratch (max_seq=8) ===" cr
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
brain-info
8 tb-alloc
."   scratch_bytes=" tb-scratch-bytes . ."  d_model=" tb-d-model @ . ."  d_ff=" tb-d-ff @ .
."  heads=" tb-n-head @ . ." /" tb-n-head-kv @ . cr

." === 2. Extract real token embeddings for 4 tokens [1, 450, 338, 263] ===" cr
4 constant DEMO-SEQ
Create demo-toks 1 , 450 , 338 , 263 ,
DEMO-SEQ tb-d-model @ * 4 * allocate throw constant demo-inp
DEMO-SEQ tb-d-model @ * 4 * allocate throw constant demo-out
demo-toks demo-inp DEMO-SEQ brain-embed-tokens

: .vec4 ( addr -- )
  ." [ " 4 0 do dup i 4 * + sf@ f. loop drop ." ]" ;

."   embd[t=0, 0..3]     = " demo-inp .vec4 cr
."   embd[t=3, 0..3]     = " demo-inp 3 tb-d-model @ * 4 * + .vec4 cr

." === 3. Execute complete transformer block blk.0 (pos0=0, seq=4) ===" cr
demo-inp demo-out 0 DEMO-SEQ 0 op-transformer-block
."   attn_norm[t=3,0..3] = " tb-attn-norm 3 tb-d-model @ * 4 * + .vec4 cr
."   q_rope[t=3,0..3]    = " tb-q         3 tb-d-model @ * 4 * + .vec4 cr
."   ffn_mid[t=3,0..3]   = " tb-ffn-mid   3 tb-d-ff    @ * 4 * + .vec4 cr
."   block_out[t=3,0..3] = " demo-out     3 tb-d-model @ * 4 * + .vec4 cr

." === 4. Install user-defined replacement for op-silu-mul (scale FFN mid by 0.5) ===" cr
0 Value orig-silu-xt
: scaled-silu-mul ( gate up dst n -- )
  { g u d n }
  g u d n orig-silu-xt execute
  n 0 ?do
    d i 4 * + dup sf@ 0.5e f* sf!
  loop ;

action-of op-silu-mul to orig-silu-xt
' scaled-silu-mul is op-silu-mul
."   op-silu-mul -> " action-of op-silu-mul .xt-name cr

demo-inp demo-out 0 DEMO-SEQ 0 op-transformer-block
."   ffn_mid[t=3,0..3]   = " tb-ffn-mid   3 tb-d-ff    @ * 4 * + .vec4 cr
."   block_out[t=3,0..3] = " demo-out     3 tb-d-model @ * 4 * + .vec4 cr

." === 5. Restore original op-silu-mul & confirm exact reproduction ===" cr
orig-silu-xt is op-silu-mul
."   op-silu-mul -> " action-of op-silu-mul .xt-name cr
demo-inp demo-out 0 DEMO-SEQ 0 op-transformer-block
."   ffn_mid[t=3,0..3]   = " tb-ffn-mid   3 tb-d-ff    @ * 4 * + .vec4 cr
."   block_out[t=3,0..3] = " demo-out     3 tb-d-model @ * 4 * + .vec4 cr

." === 6. Also execute middle block blk.15 and final block blk.29 ===" cr
demo-inp demo-out 0 DEMO-SEQ 15 op-transformer-block
."   blk.15 out[t=3,0..3]= " demo-out 3 tb-d-model @ * 4 * + .vec4 cr
demo-inp demo-out 0 DEMO-SEQ 29 op-transformer-block
."   blk.29 out[t=3,0..3]= " demo-out 3 tb-d-model @ * 4 * + .vec4 cr

." === 7. Clean shutdown ===" cr
demo-inp free throw
demo-out free throw
tb-free
brain-close
."   brain-open?=" brain-open? . ."  tb-ready=" tb-ready @ . cr
bye
