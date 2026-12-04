\ Experiment 009I.4C Milestone B — Conventional transformer incremental reuse on SmolLM2-135M.
\ Validates exact-prefix reuse, byte-identity, zero redundant passes, act-probe.fs,
\ on-layer-done, op-lm-head, and failure invalidation against forced full replay.

require ../forthbrain.fs
require ../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;
: smollm$ ( -- a u ) s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" ;

0 Value sm-hidden
0 Value sm-logits
0 Value sm-kv-k
0 Value sm-kv-v
0 Value sm-hist
Variable sm-used 0 sm-used !
Variable sm-ng   0 sm-ng !
Create sm-gen-ids 64 cells allot

0 Value sm-nlayer
0 Value sm-lstride
0 Value sm-pstride
0 Value sm-hidden-bytes
0 Value sm-logits-bytes

: alloc-sm-snap ( -- )
  fb-model-width 4 * to sm-hidden-bytes
  fb-model-vocab 4 * to sm-logits-bytes
  fb-model-layers to sm-nlayer
  s" kv-layer-stride @" evaluate to sm-lstride
  s" kv-pos-stride @" evaluate to sm-pstride
  sm-hidden-bytes allocate throw to sm-hidden
  sm-logits-bytes allocate throw to sm-logits
  sm-nlayer fb-context-capacity * sm-pstride * allocate throw to sm-kv-k
  sm-nlayer fb-context-capacity * sm-pstride * allocate throw to sm-kv-v
  fb-context-capacity cells allocate throw to sm-hist ;

: free-sm-snap ( -- )
  sm-hidden free throw  sm-logits free throw
  sm-kv-k free throw    sm-kv-v free throw  sm-hist free throw ;

: capture-sm-snap ( -- )
  fb-context-used sm-used !
  fb-last-token-count sm-ng !
  cgen-out-ids sm-gen-ids sm-ng @ 64 min cells move
  s" kv-step-norm" evaluate sm-hidden sm-hidden-bytes move
  cgen-logits-buf sm-logits sm-logits-bytes move
  sm-nlayer 0 ?do
    s" kv-k-base" evaluate i sm-lstride * +
    sm-kv-k i sm-used @ sm-pstride * * +
    sm-used @ sm-pstride * move
    s" kv-v-base" evaluate i sm-lstride * +
    sm-kv-v i sm-used @ sm-pstride * * +
    sm-used @ sm-pstride * move
  loop
  fb-context-history drop sm-hist sm-used @ cells move ;

: verify-sm-snap ( ma mu -- )
  { ma mu }
  fb-context-used sm-used @ = ma mu check
  fb-last-token-count sm-ng @ = ma mu check
  cgen-out-ids sm-gen-ids sm-ng @ 64 min cells bytes-eq? ma mu check
  s" kv-step-norm" evaluate sm-hidden sm-hidden-bytes bytes-eq? ma mu check
  cgen-logits-buf sm-logits sm-logits-bytes bytes-eq? ma mu check
  sm-nlayer 0 ?do
    s" kv-k-base" evaluate i sm-lstride * +
    sm-kv-k i sm-used @ sm-pstride * * +
    sm-used @ sm-pstride * bytes-eq? ma mu check
    s" kv-v-base" evaluate i sm-lstride * +
    sm-kv-v i sm-used @ sm-pstride * * +
    sm-used @ sm-pstride * bytes-eq? ma mu check
  loop
  fb-context-history drop sm-hist sm-used @ cells bytes-eq? ma mu check ;

Create s-msg 32768 allot
Create s-ids 1024 cells allot
Create s-ids2 1024 cells allot
Create s-asst 4096 allot

Variable s-layer-calls 0 s-layer-calls !
: count-sm-layer ( addr seq blk -- ) 2drop drop 1 s-layer-calls +! ;

Variable s-fail-layer 0 s-fail-layer !
: fail-sm-layer ( addr seq blk -- )
  nip nip 4 = s-fail-layer @ and if 0 s-fail-layer ! -921 throw then ;

Variable s-fail-emit 0 s-fail-emit !
: fail-sm-emit ( a n -- ) 2drop s-fail-emit @ if 0 s-fail-emit ! -922 throw then ;

0 Value orig-lmhead
: wrap-lmhead ( norm logits -- ) orig-lmhead execute ;

: sm-turn-tok ( -- np )
  s-msg 32768 chat-build { mlen }
  s-msg mlen s-ids 1024 fb-tokenize ;

: sm-commit ( ng -- )
  { ng }
  fb-stop-reason GEN-STOP-EOG = if ng 1- else ng then { ntext }
  cgen-out-ids ntext s-asst 4096 fb-decode { alen }
  1 s-asst alen chat-add ;

: run-smollm2-tests ( -- )
  smollm$ 256 fb-open
  alloc-sm-snap
  fb-sampler-greedy
  0 fb-set-stream

  \ ---- 5-turn exact-prefix conversation + 0 redundant layer calls ----
  s" smollm2" chat-select-id drop
  chat-init
  s" Keep answers brief." chat-system!
  ['] count-sm-layer s" on-layer-done" find-name name>interpret defer!
  fb-reset

  0 s" Remember the codeword COBALT. Reply only OK." chat-add
  sm-turn-tok { np1 }
  0 s-layer-calls !
  s-ids np1 8 fb-generate-tokens-incremental { ng1 }
  fb-last-full-replay? s" sm turn1 full replay" check
  fb-last-replay-reason$ s" empty-state" str= s" sm turn1 reason" check
  s-layer-calls @ np1 ng1 1- 0 max + fb-model-layers * = s" sm turn1 exact layer calls" check
  ng1 sm-commit

  fb-context-used { prev }
  0 s" What is 2+2?" chat-add
  sm-turn-tok { np2 }
  0 s-layer-calls !
  s-ids np2 8 fb-generate-tokens-incremental { ng2 }
  fb-last-full-replay? 0= s" sm turn2 incremental" check
  fb-last-reused-tokens prev = s" sm turn2 reused" check
  fb-last-new-prompt-tokens np2 prev - = s" sm turn2 new" check
  s-layer-calls @ np2 prev - ng2 1- 0 max + fb-model-layers * = s" sm turn2 zero redundant calls" check
  ng2 sm-commit

  0 s" Name a planet." chat-add
  sm-turn-tok { np3 }
  s-ids np3 8 fb-generate-tokens-incremental sm-commit
  fb-last-full-replay? 0= s" sm turn3 incremental" check

  0 s" Name an ocean." chat-add
  sm-turn-tok { np4 }
  s-ids np4 8 fb-generate-tokens-incremental sm-commit
  fb-last-full-replay? 0= s" sm turn4 incremental" check

  0 s" Repeat the codeword COBALT." chat-add
  sm-turn-tok { np5 }
  s-ids np5 8 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" sm turn5 incremental" check
  capture-sm-snap

  s-ids np5 8 fb-generate-tokens drop
  s" sm turn5 incremental vs forced" verify-sm-snap

  s" layer-hook-noop" find-name name>interpret s" on-layer-done" find-name name>interpret defer!

  \ ---- on-layer-done change detected -> hook-changed ----
  fb-reset
  1 s-ids !  200 s-ids 1 cells + !  300 s-ids 2 cells + !
  s-ids 3 1 fb-generate-tokens-incremental drop
  ['] count-sm-layer s" on-layer-done" find-name name>interpret defer!
  s-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" on-layer-done change triggers full replay" check
  fb-last-replay-reason$ s" hook-changed" str= s" on-layer-done change reason" check
  s" layer-hook-noop" find-name name>interpret s" on-layer-done" find-name name>interpret defer!

  \ ---- pending token handling ----
  fb-reset
  1 s-ids !  200 s-ids 1 cells + !  300 s-ids 2 cells + !
  s-ids 3 2 fb-generate-tokens-incremental drop
  fb-context-used 4 = s" sm pending left 4 committed" check
  s-ids s-ids2 3 cells move
  0 fb-last-token-id s-ids2 3 cells + !
  1 fb-last-token-id s-ids2 4 cells + !
  400 s-ids2 5 cells + !
  s-ids2 6 3 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" sm pending continuation incremental" check
  fb-last-reused-tokens 4 = s" sm pending reused 4" check
  capture-sm-snap
  s-ids2 6 3 fb-generate-tokens drop
  s" sm pending continuation vs forced" verify-sm-snap

  \ ---- op-lm-head change when L == np -> logits-unavailable ----
  fb-reset
  s-ids 3 1 fb-generate-tokens-incremental drop
  s" op-lm-head" find-name name>interpret defer@ to orig-lmhead
  ['] wrap-lmhead s" op-lm-head" find-name name>interpret defer!
  s-ids 3 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" op-lm-head change on L==np triggers full replay" check
  fb-last-replay-reason$ s" logits-unavailable" str= s" op-lm-head change reason" check
  orig-lmhead s" op-lm-head" find-name name>interpret defer!

  \ ---- act-probe.fs intervention invalidation ----
  fb-reset
  s-ids 3 1 fb-generate-tokens-incremental drop
  s" act-install" evaluate
  s" 10.0e 0 0 ACT-OP-SET ACT-POS-ALL 0 act-int-set" evaluate
  fb-cache-valid? 0= s" act-int-set invalidates kv" check
  s-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" act-int-set triggers full replay" check
  fb-last-replay-reason$ s" state-invalidated" str= s" act-int-set reason" check
  capture-sm-snap
  s-ids 4 1 fb-generate-tokens drop
  s" sm intervened incremental vs forced" verify-sm-snap
  s" 20.0e 0 act-int-val!" evaluate
  s-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" act-int-val! triggers full replay" check
  s" act-int-clear act-restore" evaluate
  s-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" act-restore triggers full replay" check
  capture-sm-snap
  s-ids 4 1 fb-generate-tokens drop
  s" sm restored incremental vs forced" verify-sm-snap

  \ ---- portable vs native switch ----
  fb-use-portable
  fb-cache-valid? 0= s" fb-use-portable invalidates smollm2 cache" check
  s-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" portable switch triggers full replay" check
  fb-use-native

  \ ---- capacity exhaustion & mid-prefill / mid-decode failures ----
  fb-reset
  s-ids 3 1 fb-generate-tokens-incremental drop
  s-ids 3 fb-context-capacity 1+ ['] fb-generate-tokens-incremental catch 0<> s" sm capacity check" check
  2drop drop
  fb-cache-valid? s" sm over-capacity preserves valid cache" check

  ['] fail-sm-layer s" on-layer-done" find-name name>interpret defer!
  fb-reset
  1 s-fail-layer !
  s-ids 3 1 ['] fb-generate-tokens-incremental catch 0<> s" sm mid-prefill fail caught" check
  2drop drop
  fb-cache-valid? 0= s" sm mid-prefill fail invalidates cache" check
  s" layer-hook-noop" find-name name>interpret s" on-layer-done" find-name name>interpret defer!
  s-ids 3 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" sm post-prefill-fail full replay" check

  ['] fail-sm-emit fb-set-emit
  1 fb-set-stream
  1 s-fail-emit !
  s-ids 4 2 ['] fb-generate-tokens-incremental catch 0<> s" sm mid-decode fail caught" check
  2drop drop
  0 fb-set-stream
  fb-cache-valid? 0= s" sm mid-decode fail invalidates cache" check
  s-ids 4 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" sm post-decode-fail full replay" check

  free-sm-snap
  fb-close ;

run-smollm2-tests
." 009I4C_SMOLLM2_CORRECTNESS_OK" cr
bye
