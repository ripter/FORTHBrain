\ FORTHBrain Experiment 007C — Cache-Aware Interactive REPL Demonstration
\
\ Single continuous Gforth session (zero restarts):
\   1. Open SmolLM2-135M and allocate persistent FP32 KV cache (capacity = 512).
\   2. Prefill chat prompt "What is the capital of France?" (37 tokens), inspect cache
\      state & selected cached K/V entries, and generate 16 baseline greedy tokens.
\   3. Demonstrate that replacing ONLY the sampler (`sample-prob` / `seed=12345`) does NOT
\      invalidate the neural KV cache (`kv-valid?` remains true; prompt reused without rebuild!).
\   4. Install a localized neural intervention on blk.15 (`damp-blk15-cached`, 0.5x on blk.15
\      output only): show `kv-valid?` immediately detects the stale cache and rejects stale
\      steps -> explicitly rebuild cache via `kv-rebuild` -> generate 16 intervened tokens.
\   5. Restore original `op-transformer-block-cached` -> `kv-rebuild` -> regenerate 16 greedy
\      tokens and verify EXACT 16/16 token-for-token reproduction of the baseline!
\   6. Demonstrate seamless continuation (`cgen-continue`) + clean `kv-reset` & shutdown.
\
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/kv-cache-repl-demo.fs

require ../src/generate-cached.fs

Create base-ids 64 cells allot
Variable base-ngen

: save-cgen-ids ( -- )
  cgen-n-gen @ base-ngen !
  cgen-n-gen @ 0 ?do cgen-out-ids i cells + @ base-ids i cells + ! loop ;

: .cgen-ids ( -- )
  ."   gen_ids=[ " cgen-n-gen @ 0 ?do cgen-out-ids i cells + @ 0 .r space loop ." ]" cr ;

: cgen-matches-base? ( -- flag )
  cgen-n-gen @ base-ngen @ <> if false exit then
  cgen-n-gen @ 0 ?do
    cgen-out-ids i cells + @ base-ids i cells + @ <> if false unloop exit then
  loop true ;

: .vec4 ( addr -- ) ." [ " 4 0 do dup i 4 * + sf@ f. loop drop ." ]" ;

\ Localized single-block intervention on blk.15 for cached execution
0 Value orig-cblk-xt
: damp-blk15-cached ( inp out pos blk-idx -- )
  { inp out pos blk }
  inp out pos blk orig-cblk-xt execute
  blk 15 = if
    model-d-model 0 do
      out i 4 * + dup sf@ 0.5e f* sf!
    loop
  then ;

: run-demo ( -- )
  ." === 1. Open SmolLM2-135M & allocate persistent FP32 KV cache (cap=512) ===" cr
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
  512 cgen-alloc
  4 model-parallel-lmhead-on
  brain-info
  kv-info
  ."   total_scratch=" cgen-total-scratch-bytes 0 .r ."  B  kv_alloc_us=" kv-alloc-us @ 0 .r cr

  ." === 2. Baseline cached greedy chat generation (37 prompt + 16 gen) ===" cr
  ."   User: What is the capital of France?" cr
  ."   [Baseline greedy]: "
  s" What is the capital of France?" 16 generate-chat-cached drop cr
  save-cgen-ids .cgen-ids
  kv-info
  ."   Inspect K[layer=0, pos=36, 0..3]=" 0 36 kv-k-ptr .vec4 cr
  ."   Inspect V[layer=0, pos=36, 0..3]=" 0 36 kv-v-ptr .vec4 cr
  ."   prefill_us=" cgen-prefill-us @ 0 .r ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
  ."  total_us=" cgen-total-us @ 0 .r cr

  ." === 3. Sampler change does NOT invalidate neural KV cache ===" cr
  \ Prefill prompt once (37 tokens) and verify switching sampler keeps kv-valid? = true!
  kv-reset
  0 0 s" What is the capital of France?" true cgen-fmt-buf GEN-FMT-CAP chat-format-smollm2 { flen }
  512 cells allocate throw { pbuf }
  cgen-fmt-buf flen pbuf 512 true false tok-encode { np }
  pbuf np cgen-logits-buf model-cached-prefill
  ."   After prefill: kv-valid?=" kv-valid? if ." yes" else ." no" then
  ."  kv-length=" kv-length 0 .r cr
  40 0.8e 0.95e sampler-use-prob  12345 sampler-seed
  ."   After switching to sample-prob: kv-valid?=" kv-valid? if ." yes (NO rebuild needed!)" else ." no" then cr
  cgen-logits-buf model-vocab-size op-select-token { s0 }
  ."   Sampled first token directly from cached prompt logits (seed=12345): id=" s0 0 .r
  ."  raw_piece=[" s0 model-token-piece type ." ]" cr
  sampler-use-greedy
  ."   Switched back to sample-greedy: kv-valid?=" kv-valid? if ." yes" else ." no" then cr
  cgen-logits-buf model-vocab-size op-select-token { g0 }
  ."   Greedy first token from same cached prompt logits: id=" g0 0 .r
  ."  raw_piece=[" g0 model-token-piece type ." ]" cr

  ." === 4. Neural intervention on blk.15 -> stale detection -> explicit kv-rebuild ===" cr
  action-of op-transformer-block-cached to orig-cblk-xt
  ['] damp-blk15-cached is op-transformer-block-cached
  ."   op-transformer-block-cached -> " action-of op-transformer-block-cached .xt-name cr
  ."   kv-valid? after neural change = " kv-valid? if ." yes" else ." no (STALE DETECTED!)" then cr
  504 cgen-logits-buf ['] model-cached-step catch 0<> if
    2drop ."   Stale model-cached-step cleanly rejected!" cr
  then
  ."   Calling kv-rebuild under damp-blk15-cached..." cr
  cgen-logits-buf kv-rebuild
  ."   After kv-rebuild: kv-valid?=" kv-valid? if ." yes" else ." no" then
  ."  kv-length=" kv-length 0 .r cr
  ."   [Intervened blk.15 0.5x]: "
  pbuf np 16 cgen-from-tokens drop cr
  .cgen-ids

  ." === 5. Restore original op-transformer-block-cached -> rebuild -> exact reproduction ===" cr
  orig-cblk-xt is op-transformer-block-cached
  ."   op-transformer-block-cached -> " action-of op-transformer-block-cached .xt-name cr
  ."   kv-valid? after restore = " kv-valid? if ." yes" else ." no (STALE DETECTED!)" then cr
  ."   [Restored greedy]: "
  pbuf np 16 cgen-from-tokens drop cr
  .cgen-ids
  ."   Restored==Baseline exact token match: "
  cgen-matches-base? if ." EXACT_MATCH" else ." MISMATCH" then cr

  ." === 6. Seamless continuation (+8 tokens, zero duplicate/skip) & clean shutdown ===" cr
  ."   [Continue +8]: "
  8 cgen-continue drop cr
  .cgen-ids
  kv-info
  pbuf free throw
  cgen-reset
  ."   After cgen-reset: " kv-info
  model-parallel-off
  cgen-free
  brain-close
  ."   brain-open?=" brain-open? . ." kv-ready=" kv-ready @ . cr ;

run-demo bye
