\ FORTHBrain Experiment 007B — Interactive Sampling & Full-Model Intervention Demo
\
\ Single continuous Gforth session (zero restarts):
\   1. Open SmolLM2-135M, initialize tokenizer & uncached generation (max_seq=128).
\   2. Greedy raw completion & greedy SmolLM2 chat completion.
\   3. Reproducible probabilistic sampling (temp=0.8, top_k=40, top_p=0.95):
\      confirm identical output under same seed and distinct output under different seed.
\   4. Programmable token selection (`op-select-token`): define `select-rank2`
\      interactively, install it, observe changed output, then restore greedy.
\   5. Localized full-model neural intervention during generation (`op-transformer-block`):
\      baseline chat generation -> `damp-blk15-block` (0.5x on blk.15 only) -> restore
\      original block -> verify exact token-for-token reproduction of baseline!
\
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/gen-repl-demo.fs

require ../src/generate.fs

Create saved-ids 64 cells allot
Variable saved-ngen

: save-gen-ids ( -- )
  gen-n-gen @ saved-ngen !
  gen-n-gen @ 0 ?do
    gen-seq-buf gen-prompt-len @ i + cells + @  saved-ids i cells + !
  loop ;

: .gen-ids ( -- )
  ."   gen_ids=[ "
  gen-n-gen @ 0 ?do
    gen-seq-buf gen-prompt-len @ i + cells + @ 0 .r space
  loop ." ]" cr ;

: gen-ids-match-saved? ( -- flag )
  gen-n-gen @ saved-ngen @ <> if false exit then
  gen-n-gen @ 0 ?do
    gen-seq-buf gen-prompt-len @ i + cells + @
    saved-ids i cells + @ <> if false unloop exit then
  loop
  true ;

\ Custom user-defined token selector: selects the 2nd-highest finite logit (rank 2)!
: select-rank2 ( logits-f32 vocab -- tok-id )
  { buf nv }
  -1 { b1 } -1 { b2 }
  -1e30 { F: v1 } -1e30 { F: v2 }
  nv 0 do
    buf i 4 * + sf@ fdup f-finite? if
      fdup v1 f> if
        v1 to v2  b1 to b2
        to v1     i  to b1
      else
        fdup v2 f> if
          to v2   i to b2
        else
          fdrop
        then
      then
    else fdrop then
  loop
  b2 0>= if b2 else b1 then ;

\ Localized single-block neural intervention: scales ONLY blk.15 output by 0.5x!
0 Value orig-blk-xt
: damp-blk15-block ( inp out pos0 seq blk-idx -- )
  { inp out pos0 seq blk }
  inp out pos0 seq blk orig-blk-xt execute
  blk 15 = if
    seq model-d-model * 0 do
      out i 4 * + dup sf@ 0.5e f* sf!
    loop
  then ;

: run-demo ( -- )
  ." === 1. Open SmolLM2-135M & initialize tokenizer + generation (max_seq=128, 4T) ===" cr
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
  128 gen-alloc
  4 model-parallel-all-on
  brain-info
  ."   tok_init_us=" tok-init-us @ 0 .r ."  tok_mem=" tok-mem-usage 0 .r
  ."  total_scratch=" gen-total-scratch-bytes 0 .r cr
  model-ops-info
  sampler-info

  ." === 2. Greedy raw completion (12 tokens) ===" cr
  ."   Output: The capital of France is"
  s" The capital of France is" 12 generate-raw drop cr
  .gen-ids

  ." === 3. Reproducible probabilistic sampling (temp=0.8, top_k=40, top_p=0.95) ===" cr
  40 0.8e 0.95e sampler-use-prob
  sampler-info
  12345 sampler-seed
  ."   [seed=12345 run 1]: The capital of France is"
  s" The capital of France is" 10 generate-raw drop cr
  save-gen-ids .gen-ids

  12345 sampler-seed
  ."   [seed=12345 run 2]: The capital of France is"
  s" The capital of France is" 10 generate-raw drop cr
  ."   seed=12345 run1==run2: " gen-ids-match-saved? if ." EXACT_MATCH" else ." MISMATCH" then cr

  99999 sampler-seed
  ."   [seed=99999 run 1]: The capital of France is"
  s" The capital of France is" 10 generate-raw drop cr
  .gen-ids

  ." === 4. Interactive replacement of op-select-token (`select-rank2`) ===" cr
  sampler-use-greedy
  ['] select-rank2 sampler-use
  sampler-info
  ."   [select-rank2]: The capital of France is"
  s" The capital of France is" 8 generate-raw drop cr
  .gen-ids
  sampler-restore
  ."   Restored sampler:" cr
  sampler-info

  ." === 5. Localized neural intervention on blk.15 during chat generation ===" cr
  ."   User: What is the capital of France?" cr
  ."   [Baseline greedy]: "
  s" What is the capital of France?" 16 generate-chat drop cr
  save-gen-ids .gen-ids

  action-of op-transformer-block to orig-blk-xt
  ['] damp-blk15-block is op-transformer-block
  ."   op-transformer-block -> " action-of op-transformer-block .xt-name cr
  ."   [Intervened blk.15 0.5x]: "
  s" What is the capital of France?" 16 generate-chat drop cr
  .gen-ids

  orig-blk-xt is op-transformer-block
  ."   op-transformer-block -> " action-of op-transformer-block .xt-name cr
  ."   [Restored greedy]: "
  s" What is the capital of France?" 16 generate-chat drop cr
  .gen-ids
  ."   Restored==Baseline exact token match: "
  gen-ids-match-saved? if ." EXACT_MATCH" else ." MISMATCH" then cr

  ." === 6. Clean shutdown ===" cr
  model-parallel-off
  gen-free
  brain-close
  ."   brain-open?=" brain-open? . ." gen-ready=" gen-ready @ . cr ;

run-demo bye
