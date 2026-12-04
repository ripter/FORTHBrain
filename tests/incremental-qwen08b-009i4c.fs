\ Experiment 009I.4C Milestone B — Comprehensive incremental reuse correctness on Qwen3.5-0.8B.
\ Validates all 11 Section 9 scenarios against forced full replay with 0-byte diff.

require ../forthbrain.fs
require ../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;
: small$ ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

\ Snapshot of full Qwen3.5 hybrid state for 0-byte-diff comparison
0 Value snap-hidden
0 Value snap-logits
0 Value snap-kv-k
0 Value snap-kv-v
0 Value snap-kv-pos
0 Value snap-rec
0 Value snap-conv
0 Value snap-hist
Variable snap-used      0 snap-used !
Variable snap-kv-len    0 snap-kv-len !
Variable snap-r-len     0 snap-r-len !
Variable snap-r-lastpos 0 snap-r-lastpos !
Variable snap-ng        0 snap-ng !
Create snap-gen-ids 64 cells allot

0 Value snap-kv-layer-bytes
0 Value snap-kv-used-bytes
0 Value snap-kv-nfull
0 Value snap-rec-bytes
0 Value snap-conv-bytes
0 Value snap-hidden-bytes
0 Value snap-logits-bytes

: alloc-snap ( -- )
  fb-model-width 4 * to snap-hidden-bytes
  fb-model-vocab 4 * to snap-logits-bytes
  s" q35-n-full @" evaluate to snap-kv-nfull
  s" q35-kv-layer-bytes" evaluate to snap-kv-layer-bytes
  s" q35-kv-dim @ 4 *" evaluate to snap-kv-used-bytes
  s" q35r-n-linear @ q35r-rec-layer-bytes *" evaluate to snap-rec-bytes
  s" q35r-n-linear @ q35r-conv-layer-bytes *" evaluate to snap-conv-bytes
  snap-hidden-bytes allocate throw to snap-hidden
  snap-logits-bytes allocate throw to snap-logits
  snap-kv-nfull fb-context-capacity * snap-kv-used-bytes * allocate throw to snap-kv-k
  snap-kv-nfull fb-context-capacity * snap-kv-used-bytes * allocate throw to snap-kv-v
  fb-context-capacity cells allocate throw to snap-kv-pos
  snap-rec-bytes allocate throw to snap-rec
  snap-conv-bytes allocate throw to snap-conv
  fb-context-capacity cells allocate throw to snap-hist ;

: free-snap ( -- )
  snap-hidden free throw  snap-logits free throw
  snap-kv-k free throw    snap-kv-v free throw  snap-kv-pos free throw
  snap-rec free throw     snap-conv free throw  snap-hist free throw ;

: capture-snap ( -- )
  fb-context-used snap-used !
  s" q35-kv-len" evaluate snap-kv-len !
  s" q35r-len @" evaluate snap-r-len !
  s" q35r-last-pos @" evaluate snap-r-lastpos !
  fb-last-token-count snap-ng !
  cgen-out-ids snap-gen-ids snap-ng @ 64 min cells move
  s" q35m-hidden" evaluate drop snap-hidden snap-hidden-bytes move
  cgen-logits-buf snap-logits snap-logits-bytes move
  snap-kv-nfull 0 ?do
    s" q35-k-base" evaluate i snap-kv-layer-bytes * +
    snap-kv-k i snap-used @ snap-kv-used-bytes * * +
    snap-used @ snap-kv-used-bytes * move
    s" q35-v-base" evaluate i snap-kv-layer-bytes * +
    snap-kv-v i snap-used @ snap-kv-used-bytes * * +
    snap-used @ snap-kv-used-bytes * move
  loop
  s" q35-pos-base" evaluate snap-kv-pos snap-used @ cells move
  s" q35r-rec-base" evaluate snap-rec snap-rec-bytes move
  s" q35r-conv-base" evaluate snap-conv snap-conv-bytes move
  fb-context-history drop snap-hist snap-used @ cells move ;

: verify-matches-snap ( msg-a msg-u -- )
  { ma mu }
  fb-context-used snap-used @ = ma mu check
  s" q35-kv-len" evaluate snap-kv-len @ = ma mu check
  s" q35r-len @" evaluate snap-r-len @ = ma mu check
  s" q35r-last-pos @" evaluate snap-r-lastpos @ = ma mu check
  fb-last-token-count snap-ng @ = ma mu check
  cgen-out-ids snap-gen-ids snap-ng @ 64 min cells bytes-eq? ma mu check
  s" q35m-hidden" evaluate drop snap-hidden snap-hidden-bytes bytes-eq? ma mu check
  cgen-logits-buf snap-logits snap-logits-bytes bytes-eq? ma mu check
  snap-kv-nfull 0 ?do
    s" q35-k-base" evaluate i snap-kv-layer-bytes * +
    snap-kv-k i snap-used @ snap-kv-used-bytes * * +
    snap-used @ snap-kv-used-bytes * bytes-eq? ma mu check
    s" q35-v-base" evaluate i snap-kv-layer-bytes * +
    snap-kv-v i snap-used @ snap-kv-used-bytes * * +
    snap-used @ snap-kv-used-bytes * bytes-eq? ma mu check
  loop
  s" q35-pos-base" evaluate snap-kv-pos snap-used @ cells bytes-eq? ma mu check
  s" q35r-rec-base" evaluate snap-rec snap-rec-bytes bytes-eq? ma mu check
  s" q35r-conv-base" evaluate snap-conv snap-conv-bytes bytes-eq? ma mu check
  fb-context-history drop snap-hist snap-used @ cells bytes-eq? ma mu check ;

Create q-msg 32768 allot
Create q-ids 1024 cells allot
Create q-ids2 1024 cells allot
Create q-asst 4096 allot

Variable q-layer-calls 0 q-layer-calls !
: count-q-layer ( addr n layer -- ) 2drop drop 1 q-layer-calls +! ;

Variable q-hook-calls 0 q-hook-calls !
: noop-count-conv ( addr n -- ) 2drop 1 q-hook-calls +! ;
: perturb-ffn ( addr n -- ) drop dup sf@ 0.5e f+ sf! ;

Variable q-fail-layer 0 q-fail-layer !
: fail-on-layer ( addr n layer -- )
  nip nip 5 = q-fail-layer @ and if 0 q-fail-layer ! -911 throw then ;

Variable q-fail-emit 0 q-fail-emit !
: fail-on-emit ( a n -- ) 2drop q-fail-emit @ if 0 q-fail-emit ! -912 throw then ;

: chat-turn-tokenize ( -- np )
  q-msg 32768 chat-build { mlen }
  q-msg mlen q-ids 1024 fb-tokenize ;

: commit-reply ( ng -- )
  { ng }
  fb-stop-reason GEN-STOP-EOG = if ng 1- else ng then { ntext }
  cgen-out-ids ntext q-asst 4096 fb-decode { alen }
  1 q-asst alen chat-add ;

: run-qwen08b-tests ( -- )
  fb-use-native
  8 fb-set-workers
  small$ 256 fb-open
  alloc-snap
  fb-sampler-greedy
  0 fb-set-stream

  \ ---- Scenario 1, 2, 3: 5-turn exact-prefix conversation + 0-redundant-passes check ----
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  s" Keep answers brief." chat-system!

  ['] count-q-layer s" q35m-layer-hook" find-name name>interpret defer!
  fb-reset

  \ Turn 1
  0 s" Remember the codeword COBALT. Reply only OK." chat-add
  chat-turn-tokenize { np1 }
  0 q-layer-calls !
  q-ids np1 12 fb-generate-tokens-incremental { ng1 }
  fb-last-full-replay? s" turn1 full replay" check
  fb-last-replay-reason$ s" empty-state" str= s" turn1 reason empty-state" check
  fb-last-reused-tokens 0= s" turn1 reused=0" check
  fb-last-new-prompt-tokens np1 = s" turn1 new=np1" check
  q-layer-calls @ np1 ng1 1- 0 max + fb-model-layers * = s" turn1 exact layer calls" check
  ng1 commit-reply

  \ Turn 2: exact-prefix reuse + zero redundant forward passes
  fb-context-used { prev-used }
  0 s" How many bytes are in one Q8_0 block of 32 weights? Reply with just the number." chat-add
  chat-turn-tokenize { np2 }
  0 q-layer-calls !
  q-ids np2 12 fb-generate-tokens-incremental { ng2 }
  fb-last-full-replay? 0= s" turn2 incremental" check
  fb-last-replay-reason$ s" none" str= s" turn2 reason none" check
  fb-last-reused-tokens prev-used = s" turn2 reused=prev-used" check
  fb-last-new-prompt-tokens np2 prev-used - = s" turn2 new=suffix" check
  q-layer-calls @ np2 prev-used - ng2 1- 0 max + fb-model-layers * = s" turn2 zero redundant layer calls" check
  ng2 commit-reply

  \ Turns 3..5
  0 s" What does GEMV stand for? Reply in four words." chat-add
  chat-turn-tokenize { np3 }
  fb-context-used { u2 }
  q-ids np3 12 fb-generate-tokens-incremental { ng3 }
  fb-last-full-replay? 0= s" turn3 incremental" check
  fb-last-reused-tokens u2 = s" turn3 reused" check
  ng3 commit-reply

  0 s" On Apple M3 Max, how many Performance CPU cores exist? Reply with just the number." chat-add
  chat-turn-tokenize { np4 }
  fb-context-used { u3 }
  q-ids np4 12 fb-generate-tokens-incremental { ng4 }
  fb-last-full-replay? 0= s" turn4 incremental" check
  fb-last-reused-tokens u3 = s" turn4 reused" check
  ng4 commit-reply

  0 s" What was the codeword from my first message? Reply with just the word." chat-add
  chat-turn-tokenize { np5 }
  fb-context-used { u4 }
  0 q-layer-calls !
  q-ids np5 12 fb-generate-tokens-incremental { ng5 }
  fb-last-full-replay? 0= s" turn5 incremental" check
  fb-last-reused-tokens u4 = s" turn5 reused" check
  q-layer-calls @ np5 u4 - ng5 1- 0 max + fb-model-layers * = s" turn5 zero redundant layer calls" check
  capture-snap

  \ Compare Turn 5 incremental state byte-for-byte against forced full replay
  q-ids np5 12 fb-generate-tokens { ng5f }
  fb-last-full-replay? s" forced replay flag" check
  fb-last-replay-reason$ s" forced" str= s" forced replay reason" check
  ng5f ng5 = s" turn5 forced vs inc count" check
  s" turn5 incremental vs forced full replay" verify-matches-snap

  \ Restore noop layer hook for clean tests below
  s" q35m-noop-layer-hook" find-name name>interpret s" q35m-layer-hook" find-name name>interpret defer!

  \ ---- Scenario 4a: qwen35-0.8b template history rewrite -> prefix-mismatch ----
  s" qwen35-0.8b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  fb-reset
  0 s" Hi" chat-add
  chat-turn-tokenize { npq1 }
  q-ids npq1 4 fb-generate-tokens-incremental commit-reply
  0 s" Name one color." chat-add
  chat-turn-tokenize { npq2 }
  q-ids npq2 4 fb-generate-tokens-incremental { ngq2 }
  fb-last-full-replay? s" qwen35-0.8b turn2 strips <think> so triggers full replay" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" qwen35-0.8b turn2 reason prefix-mismatch" check
  capture-snap
  q-ids npq2 4 fb-generate-tokens drop
  s" qwen35-0.8b turn2 mismatch vs forced" verify-matches-snap

  \ ---- Scenario 4b: shorter prompt & earlier token change ----
  fb-reset
  760 q-ids !  3841 q-ids 1 cells + !  13477 q-ids 2 cells + !  2614 q-ids 3 cells + !
  q-ids 4 1 fb-generate-tokens-incremental drop
  \ Shorter prompt (3 < 4)
  q-ids 3 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" shorter prompt triggers full replay" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" shorter prompt reason" check
  \ Same length modified token 1
  q-ids q-ids2 4 cells move
  999 q-ids2 1 cells + !
  q-ids2 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" modified earlier token triggers full replay" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" modified earlier token reason" check
  capture-snap
  q-ids2 4 1 fb-generate-tokens drop
  s" modified earlier token vs forced" verify-matches-snap

  \ ---- Scenario 5: EOG stop, pending-token stop (MAX), max-new=0, L==np ----
  \ 5a: GEN-STOP-EOG
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  fb-reset
  0 s" Say OK." chat-add
  chat-turn-tokenize { npe1 }
  q-ids npe1 16 fb-generate-tokens-incremental { nge1 }
  fb-stop-reason GEN-STOP-EOG = s" EOG stop observed" check
  cgen-pending-tok @ -1 = s" EOG leaves no pending token" check
  nge1 commit-reply
  0 s" Next?" chat-add
  chat-turn-tokenize { npe2 }
  q-ids npe2 4 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" EOG turn2 incremental" check
  capture-snap
  q-ids npe2 4 fb-generate-tokens drop
  s" EOG turn2 vs forced" verify-matches-snap

  \ 5b: GEN-STOP-MAX with pending token (max-new=2, then prompt extends with both tokens!)
  fb-reset
  760 q-ids !  3841 q-ids 1 cells + !  13477 q-ids 2 cells + !
  q-ids 3 2 fb-generate-tokens-incremental { ngp }
  ngp 2 = s" pending test generated 2" check
  fb-stop-reason GEN-STOP-MAX = s" pending test stopped on MAX" check
  cgen-pending-tok @ 0>= s" pending test has pending token" check
  fb-context-used 4 = s" 3 prompt + 1 committed = 4 used (pending not committed)" check
  \ Extend prompt with both generated tokens (out[0], out[1]) plus token 760
  q-ids q-ids2 3 cells move
  0 fb-last-token-id q-ids2 3 cells + !
  1 fb-last-token-id q-ids2 4 cells + !
  760 q-ids2 5 cells + !
  q-ids2 6 3 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" pending-token continuation incremental" check
  fb-last-reused-tokens 4 = s" pending-token reused 4" check
  fb-last-new-prompt-tokens 2 = s" pending-token processed pending + new token (2)" check
  capture-snap
  q-ids2 6 3 fb-generate-tokens drop
  s" pending-token continuation vs forced" verify-matches-snap

  \ 5c: L == np (0 new prompt tokens) with valid logits, then after fb-rebuild (stale logits)
  fb-reset
  q-ids 3 0 fb-generate-tokens-incremental drop
  q-ids 3 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" L==np reuses valid logits" check
  fb-last-reused-tokens 3 = s" L==np reused=3" check
  fb-last-new-prompt-tokens 0= s" L==np new=0" check
  capture-snap
  q-ids 3 2 fb-generate-tokens drop
  s" L==np vs forced" verify-matches-snap

  fb-reset
  q-ids 3 1 fb-generate-tokens-incremental drop
  fb-rebuild
  q-ids 3 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" L==np after fb-rebuild triggers full replay" check
  fb-last-replay-reason$ s" logits-unavailable" str= s" L==np after fb-rebuild reason" check

  \ ---- Scenario 6: System prompt change ----
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  s" System A." chat-system!
  0 s" Hello" chat-add
  chat-turn-tokenize { nps1 }
  q-ids nps1 2 fb-generate-tokens-incremental drop
  s" System B." chat-system!
  chat-turn-tokenize { nps2 }
  q-ids nps2 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" system prompt change triggers full replay" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" system prompt change reason" check
  capture-snap
  q-ids nps2 2 fb-generate-tokens drop
  s" system prompt change vs forced" verify-matches-snap

  \ ---- Scenario 7: Numerical policy & mode toggles ----
  \ 7a: reuse toggle off/on
  fb-reset
  q-ids 3 1 fb-generate-tokens-incremental drop
  false fb-set-state-reuse
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" disabled reuse triggers full replay" check
  fb-last-replay-reason$ s" reuse-disabled" str= s" disabled reuse reason" check
  true fb-set-state-reuse

  \ 7b: op replacement (q35m-use-rmsnorm-ggml)
  q-ids 3 1 fb-generate-tokens-incremental drop
  s" q35m-use-rmsnorm-ggml" evaluate
  fb-cache-valid? 0= s" op replacement invalidated cache" check
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" op replacement triggers full replay" check
  fb-last-replay-reason$ s" state-invalidated" str= s" op replacement reason" check
  capture-snap
  q-ids 4 1 fb-generate-tokens drop
  s" op replacement vs forced" verify-matches-snap
  s" q35m-use-rmsnorm-portable" evaluate

  \ 7c: fb-use-reference / fb-use-precision
  fb-use-reference
  q-ids 3 1 fb-generate-tokens-incremental drop
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" reference profile supports exact-prefix reuse" check
  capture-snap
  q-ids 4 1 fb-generate-tokens drop
  s" reference profile incremental vs forced" verify-matches-snap
  fb-use-precision
  fb-worker-count 8 = s" precision restored 8 workers" check

  \ 7d: 8w -> 1w (serial) invalidates; 8w -> 4w (parallel->parallel) stays valid and bit-exact
  q-ids 3 1 fb-generate-tokens-incremental drop
  1 fb-set-workers
  fb-cache-valid? 0= s" 8w->1w invalidated cache" check
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" 8w->1w triggers full replay" check
  fb-last-replay-reason$ s" state-invalidated" str= s" 8w->1w reason" check
  8 fb-set-workers
  fb-reset
  q-ids 3 1 fb-generate-tokens-incremental drop
  4 fb-set-workers
  fb-cache-valid? s" 8w->4w stays valid" check
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" 8w->4w incremental" check
  capture-snap
  q-ids 4 1 fb-generate-tokens drop
  s" 8w->4w vs forced" verify-matches-snap
  8 fb-set-workers

  \ 7e: nonzero pos0
  q-ids cgen-logits-buf 5 3 s" q35m-forward-last" evaluate
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" nonzero pos0 triggers full replay" check
  fb-last-replay-reason$ s" nonzero-pos0" str= s" nonzero pos0 reason" check

  \ ---- Scenario 8: Activation intervention hooks ----
  fb-reset
  q-ids 3 1 fb-generate-tokens-incremental drop
  ['] perturb-ffn s" q35-ffn-act-hook" find-name name>interpret defer!
  fb-cache-valid? 0= s" ffn hook invalidated cache" check
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" ffn hook triggers full replay" check
  fb-last-replay-reason$ s" state-invalidated" str= s" ffn hook reason" check
  capture-snap
  q-ids 4 1 fb-generate-tokens drop
  s" ffn hook vs forced" verify-matches-snap
  ['] 2drop s" q35-ffn-act-hook" find-name name>interpret defer!
  fb-cache-valid? 0= s" removing ffn hook invalidated cache" check
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" removing ffn hook triggers full replay" check
  capture-snap
  q-ids 4 1 fb-generate-tokens drop
  s" removed ffn hook vs forced" verify-matches-snap

  \ ---- Scenario 9: New conversation reset ----
  fb-reset
  q-ids 3 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" reset triggers full replay" check
  fb-last-replay-reason$ s" empty-state" str= s" reset reason empty-state" check

  \ ---- Scenario 10: Context capacity exhaustion preserves valid state ----
  fb-reset
  q-ids 3 1 fb-generate-tokens-incremental drop
  q-ids 3 fb-context-capacity 1+ ['] fb-generate-tokens-incremental catch 0<> s" over-capacity rejected" check
  2drop drop
  fb-cache-valid? s" over-capacity keeps cache valid" check
  fb-context-used 3 = s" over-capacity preserves used=3" check
  q-ids 4 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" subsequent valid request still reuses" check

  \ ---- Scenario 11: Interrupted / failed prefill and decode ----
  \ 11a: fail mid-prefill
  fb-reset
  q-ids 3 1 fb-generate-tokens-incremental drop
  ['] fail-on-layer s" q35m-layer-hook" find-name name>interpret defer!
  fb-reset
  1 q-fail-layer !
  q-ids 3 1 ['] fb-generate-tokens-incremental catch 0<> s" mid-prefill failure caught" check
  2drop drop
  fb-cache-valid? 0= s" mid-prefill failure invalidates cache" check
  cgen-busy @ 0= s" mid-prefill failure clears busy" check
  cgen-pending-tok @ -1 = s" mid-prefill failure clears pending" check
  s" q35m-noop-layer-hook" find-name name>interpret s" q35m-layer-hook" find-name name>interpret defer!
  q-ids 3 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" post-prefill-failure triggers full replay" check
  capture-snap
  q-ids 3 1 fb-generate-tokens drop
  s" post-prefill-failure vs forced" verify-matches-snap

  \ 11b: fail mid-decode
  ['] fail-on-emit fb-set-emit
  1 fb-set-stream
  1 q-fail-emit !
  q-ids 4 2 ['] fb-generate-tokens-incremental catch 0<> s" mid-decode failure caught" check
  2drop drop
  0 fb-set-stream
  fb-cache-valid? 0= s" mid-decode failure invalidates cache" check
  cgen-busy @ 0= s" mid-decode failure clears busy" check
  cgen-pending-tok @ -1 = s" mid-decode failure clears pending" check
  q-ids 4 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" post-decode-failure triggers full replay" check
  fb-last-replay-reason$ s" state-invalidated" str= s" post-decode-failure reason" check
  capture-snap
  q-ids 4 2 fb-generate-tokens drop
  s" post-decode-failure vs forced" verify-matches-snap

  free-snap
  fb-close ;

run-qwen08b-tests
." 009I4C_QWEN08B_CORRECTNESS_OK" cr
bye
