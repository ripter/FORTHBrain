\ Experiment 009I.4D Milestone D — Bounded Qwen3.8-27B Batched Prefill + Incremental Reuse Test.
\ Verifies 0-byte-diff numerical identity across hidden states, 248,320 vocabulary logits,
\ full-attention KV cache, Gated DeltaNet recurrent state, causal conv history, and greedy
\ token generation for B=8 vs B=1 on uneven prompt (9 tokens) + incremental suffix (+4 tokens).

require ../forthbrain.fs
require ../src/qwen35-model.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;
: big$ ( -- a u )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;

0 Value b27-hidden
0 Value b27-logits
0 Value b27-kv-k
0 Value b27-kv-v
0 Value b27-kv-pos
0 Value b27-rec
0 Value b27-conv
0 Value b27-hist
Variable b27-used      0 b27-used !
Variable b27-kv-len    0 b27-kv-len !
Variable b27-r-len     0 b27-r-len !
Variable b27-r-lastpos 0 b27-r-lastpos !
Variable b27-tok0      0 b27-tok0 !

0 Value b27-kv-layer-bytes
0 Value b27-kv-slot-bytes
0 Value b27-kv-nfull
0 Value b27-rec-bytes
0 Value b27-conv-bytes
0 Value b27-hidden-bytes
0 Value b27-logits-bytes

: alloc-b27 ( -- )
  fb-model-width 4 * to b27-hidden-bytes
  fb-model-vocab 4 * to b27-logits-bytes
  q35-n-full @ to b27-kv-nfull
  q35-kv-layer-bytes to b27-kv-layer-bytes
  q35-kv-dim @ 4 * to b27-kv-slot-bytes
  q35r-n-linear @ q35r-rec-layer-bytes * to b27-rec-bytes
  q35r-n-linear @ q35r-conv-layer-bytes * to b27-conv-bytes
  b27-hidden-bytes allocate throw to b27-hidden
  b27-logits-bytes allocate throw to b27-logits
  b27-kv-nfull fb-context-capacity * b27-kv-slot-bytes * allocate throw to b27-kv-k
  b27-kv-nfull fb-context-capacity * b27-kv-slot-bytes * allocate throw to b27-kv-v
  fb-context-capacity cells allocate throw to b27-kv-pos
  b27-rec-bytes allocate throw to b27-rec
  b27-conv-bytes allocate throw to b27-conv
  fb-context-capacity cells allocate throw to b27-hist ;

: free-b27 ( -- )
  b27-hidden free throw  b27-logits free throw
  b27-kv-k free throw    b27-kv-v free throw  b27-kv-pos free throw
  b27-rec free throw     b27-conv free throw  b27-hist free throw ;

: capture-b27 ( -- )
  fb-context-used b27-used !
  q35-kv-len b27-kv-len !
  q35r-len @ b27-r-len !
  q35r-last-pos @ b27-r-lastpos !
  cgen-out-ids @ b27-tok0 !
  q35m-hidden drop b27-hidden b27-hidden-bytes move
  cgen-logits-buf b27-logits b27-logits-bytes move
  b27-kv-nfull 0 ?do
    q35-k-base i b27-kv-layer-bytes * +
    b27-kv-k i b27-used @ b27-kv-slot-bytes * * +
    b27-used @ b27-kv-slot-bytes * move
    q35-v-base i b27-kv-layer-bytes * +
    b27-kv-v i b27-used @ b27-kv-slot-bytes * * +
    b27-used @ b27-kv-slot-bytes * move
  loop
  q35-pos-base b27-kv-pos b27-used @ cells move
  q35r-rec-base b27-rec b27-rec-bytes move
  q35r-conv-base b27-conv b27-conv-bytes move
  fb-context-history drop b27-hist b27-used @ cells move ;

: verify-b27 ( msg-a msg-u -- )
  { ma mu }
  fb-context-used b27-used @ = ma mu check
  q35-kv-len b27-kv-len @ = ma mu check
  q35r-len @ b27-r-len @ = ma mu check
  q35r-last-pos @ b27-r-lastpos @ = ma mu check
  cgen-out-ids @ b27-tok0 @ = ma mu check
  q35m-hidden drop b27-hidden b27-hidden-bytes bytes-eq? ma mu check
  cgen-logits-buf b27-logits b27-logits-bytes bytes-eq? ma mu check
  b27-kv-nfull 0 ?do
    q35-k-base i b27-kv-layer-bytes * +
    b27-kv-k i b27-used @ b27-kv-slot-bytes * * +
    b27-used @ b27-kv-slot-bytes * bytes-eq? ma mu check
    q35-v-base i b27-kv-layer-bytes * +
    b27-kv-v i b27-used @ b27-kv-slot-bytes * * +
    b27-used @ b27-kv-slot-bytes * bytes-eq? ma mu check
  loop
  q35-pos-base b27-kv-pos b27-used @ cells bytes-eq? ma mu check
  q35r-rec-base b27-rec b27-rec-bytes bytes-eq? ma mu check
  q35r-conv-base b27-conv b27-conv-bytes bytes-eq? ma mu check
  fb-context-history drop b27-hist b27-used @ cells bytes-eq? ma mu check ;

Create t27-ids 32 cells allot
: fill-t27 ( -- )
  760   t27-ids 0 cells + !
  3841  t27-ids 1 cells + !
  13477 t27-ids 2 cells + !
  2614  t27-ids 3 cells + !
  315   t27-ids 4 cells + !
  279   t27-ids 5 cells + !
  1614  t27-ids 6 cells + !
  374   t27-ids 7 cells + !
  220   t27-ids 8 cells + ! ;

: run-27b-two-turn ( batch -- )
  { b }
  b fb-set-batch-size
  fb-reset
  fill-t27
  t27-ids 9 1 fb-generate-tokens-incremental drop
  0 fb-last-token-id t27-ids 9 cells + !
  198   t27-ids 10 cells + !
  3838  t27-ids 11 cells + !
  374   t27-ids 12 cells + !
  220   t27-ids 13 cells + !
  t27-ids 14 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" 27b incremental" check
  fb-last-reused-tokens 9 = s" 27b reused=9" check
  fb-last-new-prompt-tokens 5 = s" 27b new=5" check ;

: run-test ( -- )
  fb-use-native
  10 fb-set-workers
  true fb-set-state-reuse
  1 fb-set-batch-size
  big$ 32 fb-open-experimental-27b
  fb-sampler-greedy
  0 fb-set-stream
  fb-batch-scratch-bytes 0= s" 27b lazy scratch 0 at B=1" check
  alloc-b27

  1 run-27b-two-turn
  fb-batch-scratch-bytes 0= s" 27b still 0 scratch after B=1" check
  capture-b27

  8 run-27b-two-turn
  fb-last-effective-batch 5 = s" 27b turn2 eff batch=5" check
  fb-last-batch-fallback$ s" none" str= s" 27b fallback none" check
  fb-batch-scratch-bytes 2477568 = s" 27b scratch=2477568 at B=8" check
  s" 27b B=8 uneven+inc 0-byte-diff" verify-b27

  free-b27
  fb-close
  ." 009I4D_QWEN27B_INTEGRATION_OK" cr ;

run-test
bye
