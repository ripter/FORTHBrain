\ FORTHBrain 009I.5C — Durable Qwen3.5-0.8B production dispatch, batch-size,
\ persistent-state, and dynamic-context compatibility test suite.

require ../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
M08B 512 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

248320 4 * constant LOGIBS
LOGIBS allocate throw Constant ref15-pre
LOGIBS allocate throw Constant ref15-dec
LOGIBS allocate throw Constant ref16-pre
LOGIBS allocate throw Constant ref16-dec
LOGIBS allocate throw Constant ref16-cont
LOGIBS allocate throw Constant tmp-buf

Create p15  64 cells allot  Variable len15
Create p16  64 cells allot  Variable len16
Create p250 300 cells allot

s\" <|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p15 64 fb-tokenize len15 !
len15 @ 15 = s" p15 = 15 tokens" check

s\" <|im_start|>user\nCount to five.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p16 64 fb-tokenize len16 !
len16 @ 16 = s" p16 = 16 tokens" check

: fill-250 ( -- )
  248045 p250 0 cells + !  846 p250 1 cells + !  198 p250 2 cells + !
  300 3 ?do 100 i 97 mod + p250 i cells + ! loop ;
fill-250

: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

\ Capture sequential incumbent baseline (nw=8, B=1)
8 forthbrain-parallel-on q35m-snapshot 1 fb-set-batch-size
p15 15 0 fb-generate-tokens drop cgen-logits-buf ref15-pre LOGIBS move
p15 15 4 fb-generate-tokens 4 = s" ref15 gen 4" check cgen-logits-buf ref15-dec LOGIBS move
p16 16 0 fb-generate-tokens drop cgen-logits-buf ref16-pre LOGIBS move
p16 16 4 fb-generate-tokens 4 = s" ref16 gen 4" check cgen-logits-buf ref16-dec LOGIBS move
fb-reset
p16 8 1 fb-generate-tokens 1 = s" ref cont seed" check
1 fb-continue 1 = s" ref cont step" check cgen-logits-buf ref16-cont LOGIBS move

\ 1. Counting proxy invocation + custom-op fail-closed
Variable f16-raw-calls 0 f16-raw-calls !
Variable f16-inl-calls 0 f16-inl-calls !
: proxy-f16-raw ( W X Y B M K ldy -- ) 1 f16-raw-calls atomic+!@ drop r002-gemm-f16-raw ;
: proxy-f16-inl ( W X Y B M K -- )     1 f16-inl-calls atomic+!@ drop r002-gemm-f16-forth-neon ;
kernel-contract-f16 CONTRACT-RAW    ' proxy-f16-raw TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16 CONTRACT-INLINE ' proxy-f16-inl TIER-FUSED2 contract-qualify-kernel

: test-dispatch-and-custom-fb ( -- )
  8 forthbrain-parallel-r002-gemm
  ['] proxy-f16-inl pool-f16-gemm-kernel !
  kernel-contract-f16 ['] pool-gemv-f16 ['] proxy-f16-raw ['] proxy-f16-inl
  ['] pool-gemm-f16 pool-f16-kernel s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  q35m-snapshot fb-reset 8 fb-set-batch-size
  q35m-ops-batch-compatible? s" r002-gemm compatible" check
  0 f16-raw-calls ! 0 f16-inl-calls !
  p16 16 0 fb-generate-tokens drop
  fb-last-effective-batch 8 = s" cand eff=8" check
  fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" cand fb=none" check
  f16-raw-calls @ 0> f16-inl-calls @ 0> and s" both r002 gemm paths invoked" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff 0= s" cand pre 0 diff" check ;

: unqual-f16-mm ( W X Y B M K -- ) r002-gemm-f16-forth-neon ;
: test-unqual-custom ( -- )
  8 forthbrain-parallel-r002-gemm
  ['] unqual-f16-mm pool-f16-gemm-kernel !
  kernel-contract-f16 ['] pool-gemv-f16 ['] r002-gemm-f16-raw ['] unqual-f16-mm
  ['] pool-gemm-f16 pool-f16-kernel s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  q35m-ops-batch-compatible? 0= s" unqual refused" check
  p16 16 0 fb-generate-tokens drop
  fb-last-effective-batch 1 = s" unqual eff=1" check
  fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = s" unqual fb=custom-op" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff 0= s" unqual 0 diff" check ;

\ 2. Batch sizes {1,2,4,8,16} on full16 and partial15 under r002-gemm & r002-strict-gemm
: sel-cfg ( cfg nw -- )
  { cfg nw }
  nw fb-set-workers
  cfg 0 = if nw forthbrain-parallel-r002-gemm then
  cfg 1 = if nw forthbrain-parallel-r002-strict-gemm then
  q35m-snapshot ;

: test-batch-sizes ( -- )
  2 0 ?do
    i 8 sel-cfg
    1 fb-set-batch-size p15 15 0 fb-generate-tokens drop
    fb-last-effective-batch 1 = fb-last-batch-fallback ARCH-BATCH-FB-SEQUENTIAL = and s" B=1 fb" check
    ref15-pre cgen-logits-buf LOGIBS bytes-diff 0= s" B=1 p15 0 diff" check

    2 fb-set-batch-size p15 15 0 fb-generate-tokens drop
    fb-last-effective-batch 2 = fb-last-batch-fallback ARCH-BATCH-FB-NONE = and s" B=2 eff=2" check
    ref15-pre cgen-logits-buf LOGIBS bytes-diff 0= s" B=2 p15 0 diff" check

    4 fb-set-batch-size p15 15 4 fb-generate-tokens 4 = s" B=4 gen 4" check
    fb-last-effective-batch 4 = s" B=4 eff=4" check
    ref15-dec cgen-logits-buf LOGIBS bytes-diff 0= s" B=4 p15 dec 0 diff" check

    8 fb-set-batch-size p15 15 4 fb-generate-tokens 4 = s" B=8 gen 4" check
    fb-last-effective-batch 8 = s" B=8 eff=8" check
    ref15-dec cgen-logits-buf LOGIBS bytes-diff 0= s" B=8 p15 dec 0 diff" check

    16 fb-set-batch-size p15 15 0 fb-generate-tokens drop
    fb-last-effective-batch 15 = s" B=16 p15 eff=15" check
    ref15-pre cgen-logits-buf LOGIBS bytes-diff 0= s" B=16 p15 0 diff" check

    16 fb-set-batch-size p16 16 4 fb-generate-tokens 4 = s" B=16 full16 gen 4" check
    fb-last-effective-batch 16 = s" B=16 full16 eff=16" check
    ref16-dec cgen-logits-buf LOGIBS bytes-diff 0= s" B=16 full16 dec 0 diff" check
  loop ;

\ 3. Persistent state reuse, mid-conversation invalidation, and batch-size change
: one-more ( -- ) 1 fb-continue drop ;
: test-state ( -- )
  0 8 sel-cfg fb-reset 8 fb-set-batch-size
  p16 8 1 fb-generate-tokens 1 = s" state seed" check
  q35m-sig-matches? fb-cache-valid? and s" state clean valid" check
  p16 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-new-prompt-tokens 8 = and fb-last-full-replay? 0= and s" state incr reuse" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff 0= s" state incr 0 diff" check

  \ fb-continue parity
  fb-reset p16 8 1 fb-generate-tokens 1 = s" cont seed" check
  1 fb-continue 1 = s" cont step" check
  ref16-cont cgen-logits-buf LOGIBS bytes-diff 0= s" cont 0 diff" check

  \ Mid-conversation switch r002-gemm -> r002-strict-gemm without snapshot invalidates state
  fb-reset 0 8 sel-cfg p16 8 1 fb-generate-tokens 1 = s" sw seed" check
  8 forthbrain-parallel-r002-strict-gemm
  q35m-sig-matches? 0= fb-cache-valid? 0= and s" switch invalidates sig & cache" check
  ['] one-more catch 0<> s" switch refuses pending continuation" check
  p16 16 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? fb-last-replay-reason$ s" state-invalidated" str= and s" switch full replay" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff 0= s" switch replay 0 diff" check

  \ Batch size change B=8 -> B=4 preserves sig and incremental reuse
  1 8 sel-cfg fb-reset 8 fb-set-batch-size
  p16 8 1 fb-generate-tokens 1 = s" bchg seed" check
  4 fb-set-batch-size
  q35m-sig-matches? fb-cache-valid? and s" bchg preserves sig" check
  p16 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-effective-batch 4 = and s" bchg reuse at B=4" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff 0= s" bchg 0 diff" check ;

\ 4. Dynamic context capacity parity + poison dirty-slot reset + cancel recovery
Variable cancel-at 8 cancel-at !
: cancel-hook ( ph dn tot -- )
  { ph dn tot } ph PROGRESS-PREFILL = dn cancel-at @ >= and if s" test cancel" exception throw then ;

: poison-kv ( val -- )
  { v }
  q35-n-full @ 0 ?do
    q35-k-base i q35-kv-layer-bytes * + q35-kv-layer-bytes v fill
    q35-v-base i q35-kv-layer-bytes * + q35-kv-layer-bytes v fill
  loop
  q35-pos-base q35-kv-cap-v @ cells v fill ;

: tail-intact? ( dirty val -- flag )
  { d v }
  q35-kv-cap-v @ { cap }
  q35-kv-dim @ 4 * { sbytes }
  q35-n-full @ 0 ?do
    q35-k-base i q35-kv-layer-bytes * + d sbytes * +  cap d - sbytes * { a n }
    n 0 ?do a i + c@ v <> if false unloop unloop exit then loop
    q35-v-base i q35-kv-layer-bytes * + d sbytes * +  cap d - sbytes * { av nv }
    nv 0 ?do av i + c@ v <> if false unloop unloop exit then loop
  loop true ;

: test-dynamic-context ( -- )
  fb-close
  \ Capacity 4096 parity + dirty poison boundary + cancel recovery + short-after-long
  M08B 4096 fb-open
  1 8 sel-cfg fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse 8 fb-set-batch-size
  fb-reset $A5 poison-kv
  p15 15 0 fb-generate-tokens drop
  q35-kv-dirty-slots 15 = s" dyn 4096 dirty=15" check
  15 $A5 tail-intact? s" dyn 4096 tail untouched" check
  ref15-pre cgen-logits-buf LOGIBS bytes-diff 0= s" dyn 4096 p15 0 diff" check
  fb-reset
  q35-kv-reset-bytes 15 24584 * = s" dyn reset exact 15 slots" check
  15 $A5 tail-intact? s" dyn post-reset tail untouched" check

  ['] cancel-hook fb-set-progress
  p250 24 0 ['] fb-generate-tokens catch 0<> s" dyn cancel threw" check 2drop drop
  fb-progress-off
  q35-kv-dirty-slots 8 = s" dyn cancelled dirty=8" check
  fb-cache-valid? 0= s" dyn cancel invalidated" check
  fb-reset
  q35-kv-reset-bytes 8 24584 * = s" dyn post-cancel reset 8 slots" check

  \ Long 250 -> unrelated 15 reset
  p250 250 0 fb-generate-tokens-incremental drop
  q35-kv-dirty-slots 250 = s" dyn 250 dirty" check
  p15 15 0 fb-generate-tokens-incremental drop
  q35-kv-reset-bytes 250 24584 * = s" dyn short-after-long cleared 250 slots" check
  ref15-pre cgen-logits-buf LOGIBS bytes-diff 0= s" dyn recovery 0 diff" check
  fb-close ;

test-dispatch-and-custom-fb
test-unqual-custom
test-batch-sizes
test-state
test-dynamic-context

depth 0= fdepth 0= and s" stack balanced" check
." 009I5C_STATE_TEST_PASS" cr bye
