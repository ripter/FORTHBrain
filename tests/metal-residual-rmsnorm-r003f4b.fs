\ R003.F.4B durable Metal connected residual + RMSNorm execution graph regression test.
\ Verifies on Qwen3.5-0.8B:
\   - Graph modes: off (0), ffn-chain (1 / R003.F.4A), layer-chain (2 / R003.F.4B default)
\   - Exact wait-count reduction: 68 (g0) -> 49 (g1) -> 27 (g2) per token
\   - Exact 248,320-element FP32 logit parity (g2 == g1 == g0, 0 diffs)
\   - Exact exec-id invalidation across g0/g1/g2 and gx-int-set-tap/gx-int-clear
\   - Targeted observation (+1 sync, 0 logit diffs) & intervention across residual/norm taps
\   - Custom op-vec-add and op-rmsnorm replacement non-bypass
\   - Slot/aliasing safety guards, zero leaked Metal buffers/groups, balanced stacks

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

Variable add-hits  Variable norm-hits
0 Value orig-add   0 Value orig-norm
: wrap-add  ( a b c n -- ) 1 add-hits +! orig-add execute ;
: wrap-norm ( x w y n -- ) ( F: eps -- ) 1 norm-hits +! orig-norm execute ;

: run-tests ( -- )
  { | d0 fd0 nv l0 l1 l2 ltmp eid0 eid1 eid2 eidi ctx w0 w1 w2 wobs caught }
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
  nv 4 * allocate throw to l2
  nv 4 * allocate throw to ltmp
  s" gx-default-ctx" dyn-call0 to ctx
  s" op-vec-add" dyn-xt defer@ to orig-add
  s" op-rmsnorm" dyn-xt defer@ to orig-norm

  \ 1. Verify default graph=2 (layer-conn) mode name and waits (27 per single token)
  fb-gpu-graph-mode$ s" layer-conn" str= s" default graph mode should be layer-conn" must
  s" mt-exec-id" dyn-call0 to eid2

  \ Compare single-token wait counts across g0 (68), g1 (49), g2 (27)
  s" metal-use-graph-off" opt-run
  s" mt-exec-id" dyn-call0 to eid0
  fb-reset p17 1 1 fb-generate-tokens drop
  fb-last-gpu-sync-waits to w0

  s" metal-use-graph-ffn" opt-run
  s" mt-exec-id" dyn-call0 to eid1
  fb-reset p17 1 1 fb-generate-tokens drop
  fb-last-gpu-sync-waits to w1

  s" metal-use-graph-layer" opt-run
  fb-reset p17 1 1 fb-generate-tokens drop
  fb-last-gpu-sync-waits to w2

  eid0 eid1 <> eid1 eid2 <> and eid0 eid2 <> and s" exec-id must distinguish g0/g1/g2" must
  w0 68 = s" 0.8B g0 waits should be 68" must
  w1 49 = s" 0.8B g1 waits should be 49" must
  w2 27 = s" 0.8B g2 waits should be 27" must

  \ 2. Batched prefill + 3 decode steps bit-exactness: g0 == g1 == g2
  s" metal-use-graph-off" opt-run
  fb-reset p17 17 3 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 l0 nv 4 * move

  s" metal-use-graph-ffn" opt-run
  fb-reset p17 17 3 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 l1 nv 4 * move

  s" metal-use-graph-layer" opt-run
  fb-reset p17 17 3 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 l2 nv 4 * move

  l0 l1 nv diff-logits 0= s" g1 vs g0 batched logits must be bit-exact" must
  l0 l2 nv diff-logits 0= s" g2 vs g0 batched logits must be bit-exact" must

  \ 3. Targeted observation & intervention on POST-RES1 (tap=2) and POST-NORM (tap=3)
  fb-reset p17 1 1 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 l0 nv 4 * move

  ctx 2 5 0 s" gx-obs-enable-tap" dyn-xt execute
  fb-reset p17 1 1 fb-generate-tokens drop
  fb-last-gpu-sync-waits to wobs
  s" cgen-logits-buf" dyn-call0 ltmp nv 4 * move
  ctx s" gx-obs-disable" dyn-xt execute
  wobs 28 = s" targeted POST-RES1 obs should insert +1 sync (27->28)" must
  l0 ltmp nv diff-logits 0= s" targeted obs must not alter logits" must

  12.5e ctx 2 5 0 7 2 s" gx-int-set-tap" dyn-xt execute
  s" mt-exec-id" dyn-call0 to eidi
  eidi eid2 <> s" gx-int-set-tap must change mt-exec-id" must
  fb-reset p17 1 1 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 ltmp nv 4 * move
  l0 ltmp nv diff-logits 0> s" POST-RES1 intervention must alter logits" must
  ctx s" gx-int-clear" dyn-xt execute
  fb-reset p17 1 1 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 ltmp nv 4 * move
  l0 ltmp nv diff-logits 0= s" clearing intervention must restore bit-exact logits" must

  \ 4. Custom op-vec-add and op-rmsnorm replacement non-bypass
  0 add-hits !
  ['] wrap-add s" op-vec-add" dyn-xt defer!
  fb-reset p17 1 1 fb-generate-tokens drop
  orig-add s" op-vec-add" dyn-xt defer!
  add-hits @ 48 = s" custom op-vec-add must run all 48 times" must

  0 norm-hits !
  ['] wrap-norm s" op-rmsnorm" dyn-xt defer!
  fb-reset p17 1 1 fb-generate-tokens drop
  orig-norm s" op-rmsnorm" dyn-xt defer!
  norm-hits @ 300 > s" custom op-rmsnorm must not be bypassed" must

  \ 5. Invalid slot & partial aliasing safety guards
  \ R003.F.4C.3 extends the shared gx-ctx slot space from 16 to 25 slots
  \ (0..24); slot 25 remains invalid.
  ctx 25 s" gx-check-slot" dyn-xt catch if 2drop 1 to caught else 0 to caught then
  caught 1 = s" invalid slot index must throw" must
  l0 l0 4 + 64 s" gx-check-no-partial-overlap" dyn-xt catch if 2drop drop 1 to caught else 0 to caught then
  caught 1 = s" partial overlapping buffer must throw" must

  \ 6. Clean release & stack balance
  fb-close
  fb-gpu-live-buffers 0= s" live buffers must be 0 after close" must
  fb-gpu-live-groups 0= s" live groups must be 0 after close" must
  l0 free throw l1 free throw l2 free throw ltmp free throw
  depth d0 = fdepth fd0 = and s" stack balanced" must
  cr ." PASS metal-residual-rmsnorm-r003f4b" cr ;

run-tests bye
