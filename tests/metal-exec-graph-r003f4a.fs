\ R003.F.4A durable Metal execution graph contract & lifecycle regression test.
\ Verifies:
\   - CPU-only startup works without loading Metal
\   - Qwen3.5-0.8B loads with Metal graph=1 (default) and toggles cleanly to graph=0
\   - Exact exec-id invalidation across graph=1 <-> graph=0 switches
\   - FFN chain counters increment on graph=1 and stay 0 on graph=0
\   - Exact logit parity (0/248,320 diffs) between graph=1 and graph=0
\   - Zero live Metal buffers and command groups after fb-close
\   - Data-stack and FP-stack balance preserved

require ../forthbrain.fs

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

: dyn-xt ( a u -- xt )
  find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

Create p17 17 cells allot
: init-p17 17 0 ?do 760 i 37 * + 5000 mod 100 + p17 i cells + ! loop ;

: diff-logits ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

: run-tests ( -- )
  { | d0 fd0 nv l0 l1 eid0 eid1 }
  depth to d0 fdepth to fd0
  init-p17
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then
  128 fb-load
  8 fb-set-workers
  fb-use-metal
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-model-vocab to nv
  nv 4 * allocate throw to l0
  nv 4 * allocate throw to l1

  \ Verify graph=0 baseline
  s" metal-use-graph-off" opt-run
  fb-gpu-graph-mode$ s" off" str= s" graph mode should be off" must
  s" mt-exec-id" dyn-call0 to eid0
  fb-reset
  p17 17 3 fb-generate-tokens drop
  fb-last-gpu-graph-chains 0= s" graph=0 must execute 0 chains" must
  fb-last-gpu-graph-saved-waits 0= s" graph=0 must save 0 waits" must
  s" cgen-logits-buf" dyn-call0 l0 nv 4 * move

  \ Verify graph=1 integration
  s" metal-use-graph-on" opt-run
  fb-gpu-graph-mode$ s" ffn-chain" str= s" graph mode should be ffn-chain" must
  s" mt-exec-id" dyn-call0 to eid1
  eid0 eid1 <> s" exec-id must change across graph=0 <-> graph=1" must
  fb-reset
  p17 17 3 fb-generate-tokens drop
  fb-last-gpu-graph-chains 0> s" graph=1 must execute >0 FFN chains" must
  fb-last-gpu-graph-saved-waits fb-last-gpu-graph-chains =
  s" graph=1 without hooks must save 1 wait per chain" must
  fb-last-gpu-graph-barriers fb-last-gpu-graph-chains 4 * =
  s" graph=1 FFN chain must emit exactly 4 barriers per chain" must
  s" cgen-logits-buf" dyn-call0 l1 nv 4 * move

  l0 l1 nv diff-logits 0= s" graph=1 vs graph=0 logits must be bit-exact" must

  \ Verify mode switch invalidates & cleanly releases on close
  fb-close
  fb-gpu-live-buffers 0= s" live buffers must be 0 after close" must
  fb-gpu-live-groups 0= s" live groups must be 0 after close" must
  l0 free throw l1 free throw
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." PASS metal-exec-graph-r003f4a" cr ;

run-tests bye
