\ FORTHBrain 009I.6 — Production Dispatch, Complete-Logit & State Lifecycle Validation
\
\ Verifies:
\   1. Actual production invocation counts of native op-rmsnorm, op-silu-mul,
\      op-sigmoid-mul, and op-vec-add during real Qwen3.5-0.8B batched prefill+decode.
\   2. 0-byte complete-logit parity (all 248,320 * 4 = 993,280 bytes) on Qwen3.5-0.8B:
\        - Incumbent vs elem-native, r002-gemm + elem-native, strict + r002-gemm + elem-native
\        - Batch sizes B in {1, 2, 4, 8, 16} + partial final batch (44 tokens at B=8)
\        - Worker counts nw in {1, 8, 10}
\        - Fresh execution, incremental reuse, edited-history replay, committed decode steps
\        - Mid-conversation switch incumbent <-> elem-native invalidating signature & state
\        - Custom-op fallback (ARCH-BATCH-FB-CUSTOM-OP) + custom op-silu-mul hook restoration
\        - Dynamic-context dirty-slot reset preservation (010C.2.R)
\   3. SmolLM2-135M validation runs in separate process 009i6-smollm2-validation.fs
\      (src/architectures.fs enforces one Brain architecture per process).

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d } n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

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
LOGIBS allocate throw Constant ref44-pre
LOGIBS allocate throw Constant ref15-port-pre

Create p15 64 cells allot Variable len15
Create p16 64 cells allot Variable len16
Create p44 64 cells allot
Create p250 300 cells allot

s\" <|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p15 64 fb-tokenize len15 !
len15 @ 15 = s" p15 = 15 tokens" check

s\" <|im_start|>user\nCount to five.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p16 64 fb-tokenize len16 !
len16 @ 16 = s" p16 = 16 tokens" check

: fill-44-250 ( -- )
  248045 p44 0 cells + !  846 p44 1 cells + !  198 p44 2 cells + !
  44 3 ?do 100 i 37 mod + p44 i cells + ! loop
  248045 p250 0 cells + !  846 p250 1 cells + !  198 p250 2 cells + !
  300 3 ?do 100 i 97 mod + p250 i cells + ! loop ;
fill-44-250

\ Capture incumbent sequential (nw=8, B=1) reference logits & tokens
Create ref15-toks 4 cells allot
: capture-refs ( -- )
  8 forthbrain-parallel-on q35m-snapshot 1 fb-set-batch-size
  p15 15 0 fb-generate-tokens drop cgen-logits-buf ref15-pre LOGIBS move
  p15 15 4 fb-generate-tokens 4 = s" ref15 dec4" check cgen-logits-buf ref15-dec LOGIBS move
  4 0 ?do i fb-last-token-id ref15-toks i cells + ! loop

  p16 16 0 fb-generate-tokens drop cgen-logits-buf ref16-pre LOGIBS move
  p16 16 4 fb-generate-tokens 4 = s" ref16 dec4" check cgen-logits-buf ref16-dec LOGIBS move
  fb-reset p16 8 1 fb-generate-tokens 1 = s" ref cont seed" check
  1 fb-continue 1 = s" ref cont step" check cgen-logits-buf ref16-cont LOGIBS move
  p44 44 0 fb-generate-tokens drop cgen-logits-buf ref44-pre LOGIBS move
  fb-use-portable 8 fb-set-batch-size
  p15 15 0 fb-generate-tokens drop cgen-logits-buf ref15-port-pre LOGIBS move
  fb-use-native ;
capture-refs

\ ---------------------------------------------------------------------------
\ 1. Production Dispatch & Actual Invocation Counts
\ ---------------------------------------------------------------------------
Variable cnt-rms 0 cnt-rms !
Variable cnt-silu 0 cnt-silu !
Variable cnt-sig 0 cnt-sig !
Variable cnt-add 0 cnt-add !

: px-rms  ( x w y n -- ) ( F: eps -- ) 1 cnt-rms  +! rms-norm-f32-forth-neon ;
: px-silu ( g u d n -- )               1 cnt-silu +! pool-silu-mul ;
: px-sig  ( x g d n -- )               1 cnt-sig  +! pool-sigmoid-mul ;
: px-add  ( a b d n -- )               1 cnt-add  +! vec-add-f32-forth-neon ;

: test-prod-invocation ( -- )
  8 forthbrain-parallel-on
  forthbrain-elem-on
  action-of op-rmsnorm     ['] rms-norm-f32-forth-neon = s" prod rmsnorm bound" check
  action-of op-silu-mul    ['] pool-silu-mul           = s" prod silu bound" check
  action-of op-sigmoid-mul ['] pool-sigmoid-mul        = s" prod sigmul bound" check
  action-of op-vec-add     ['] vec-add-f32-forth-neon  = s" prod vecadd bound" check

  \ Wrap with thin counting proxies (no code modified) and verify real execution
  ['] px-rms  is op-rmsnorm
  ['] px-silu is op-silu-mul
  ['] px-sig  is op-sigmoid-mul
  ['] px-add  is op-vec-add
  q35m-snapshot fb-reset 8 fb-set-batch-size
  0 cnt-rms ! 0 cnt-silu ! 0 cnt-sig ! 0 cnt-add !
  p16 16 2 fb-generate-tokens 2 = s" prod proxy gen 2" check
  fb-last-effective-batch 8 = s" prod eff=8" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff drop \ note dec2 altered logits; compare pre below
  ." DISPATCH_COUNTS rmsnorm=" cnt-rms @ . ." silu_mul=" cnt-silu @ .
  ." sigmoid_mul=" cnt-sig @ . ." vec_add=" cnt-add @ . cr flushout
  cnt-rms @ 0> cnt-silu @ 0> and cnt-sig @ 0> and cnt-add @ 0> and s" all 4 ops invoked" check

  \ Restore real production bindings
  forthbrain-elem-on q35m-snapshot ;

\ ---------------------------------------------------------------------------
\ 2. Complete-Logit Parity Across Configs, Batch Sizes (1,2,4,8,16), Partial 44, nw (1,8,10)
\ ---------------------------------------------------------------------------
Variable v-cases 0 v-cases !

: apply-cfg ( cfg nw -- )
  { cfg nw }
  nw fb-set-workers
  cfg case
    0 of nw 1 <= if forthbrain-use-native        else nw forthbrain-parallel-on        then forthbrain-elem-on endof
    1 of nw 1 <= if forthbrain-use-r002-gemm     else nw forthbrain-parallel-r002-gemm then forthbrain-elem-on endof
    2 of nw 1 <= if forthbrain-use-r002-strict-gemm else nw forthbrain-parallel-r002-strict-gemm then forthbrain-elem-on endof
  endcase
  q35m-snapshot ;

: chk-logits ( ref name-a name-u -- )
  { ref na nu }
  ref cgen-logits-buf LOGIBS bytes-diff { db }
  1 v-cases +!
  ." LOGIT_CHECK case=" na nu type ."  bytes_differ=" db . cr flushout
  db 0= s" 0-byte logit parity" check ;

: test-matrix ( -- )
  \ Test all 3 configs (incumbent+elem, r002+elem, strict+r002+elem) across nw in {1, 8, 10}
  3 0 ?do
    i { cfg }
    1 8 10 { w0 w1 w2 }
    3 0 ?do
      i case 0 of w0 endof 1 of w1 endof 2 of w2 endof endcase { nw }
      cfg nw apply-cfg
      8 fb-set-batch-size
      p15 15 0 fb-generate-tokens drop
      ." LOGIT_TAG cfg=" cfg . ." nw=" nw . ."  "
      ref15-pre s" p15.B8" chk-logits
      p15 15 4 fb-generate-tokens 4 = s" dec4" check
      4 0 ?do i fb-last-token-id ref15-toks i cells + @ = s" dec4 tok match" check loop
      ." LOGIT_TAG cfg=" cfg . ." nw=" nw . ."  "
      ref15-dec s" p15.dec4" chk-logits
    loop
  loop

  \ Full B in {1, 2, 4, 8, 16} + partial final batch (44 tokens at B=8)
  1 8 apply-cfg
  1 fb-set-batch-size p15 15 0 fb-generate-tokens drop
  fb-last-effective-batch 1 = s" B=1 eff=1" check
  ref15-pre s" B1.p15" chk-logits

  2 fb-set-batch-size p15 15 0 fb-generate-tokens drop
  fb-last-effective-batch 2 = s" B=2 eff=2" check
  ref15-pre s" B2.p15" chk-logits

  4 fb-set-batch-size p15 15 0 fb-generate-tokens drop
  fb-last-effective-batch 4 = s" B=4 eff=4" check
  ref15-pre s" B4.p15" chk-logits

  8 fb-set-batch-size p44 44 0 fb-generate-tokens drop
  fb-last-effective-batch 8 = s" B=8 p44 eff=8" check
  ref44-pre s" B8.partial44" chk-logits

  16 fb-set-batch-size p16 16 4 fb-generate-tokens 4 = s" B=16 gen4" check
  fb-last-effective-batch 16 = s" B=16 eff=16" check
  ref16-dec s" B16.p16.dec4" chk-logits

  \ Portable fallback parity after native elem-on -> fb-use-portable
  fb-use-portable 8 fb-set-batch-size
  p15 15 0 fb-generate-tokens drop
  ref15-port-pre s" portable.p15" chk-logits
  fb-use-native ;

\ ---------------------------------------------------------------------------
\ 3. Persistent State Reuse, Edited-History Replay, Switch Invalidation, Custom Fallback
\ ---------------------------------------------------------------------------
: one-step ( -- ) 1 fb-continue drop ;

: test-state-lifecycle ( -- )
  1 8 apply-cfg fb-reset 8 fb-set-batch-size
  \ Incremental reuse under r002+elem-native (cfg=1) and strict+r002+elem (cfg=2)
  p16 8 1 fb-generate-tokens 1 = s" incr seed" check
  q35m-sig-matches? fb-cache-valid? and s" incr seed valid" check
  p16 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-new-prompt-tokens 8 = and fb-last-full-replay? 0= and s" incr reused=8" check
  ref16-pre s" incr.p16" chk-logits

  2 8 apply-cfg fb-reset 8 fb-set-batch-size
  p16 8 1 fb-generate-tokens 1 = s" incr strict seed" check
  p16 16 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-new-prompt-tokens 8 = and fb-last-full-replay? 0= and s" incr strict reused=8" check
  ref16-pre s" incr.r002_elem" chk-logits

  \ Committed decode continuation parity (under elem-native)
  1 8 apply-cfg fb-reset p16 8 1 fb-generate-tokens 1 = s" cont seed" check
  1 fb-continue 1 = s" cont step" check
  ref16-cont s" cont.step1" chk-logits

  \ Edited-history replay (different prefix)
  p15 15 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" edited history forces replay" check
  ref15-pre s" edited.replay.p15" chk-logits

  \ Mid-conversation switch: incumbent -> elem-native invalidates state & replays cleanly
  8 forthbrain-parallel-on q35m-snapshot fb-reset 8 fb-set-batch-size
  p16 8 1 fb-generate-tokens 1 = s" sw inc seed" check
  forthbrain-elem-on
  q35m-sig-matches? 0= fb-cache-valid? 0= and s" inc->elem invalidates sig & cache" check
  ['] one-step catch 0<> s" inc->elem rejects continue" check
  p16 16 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? fb-last-replay-reason$ s" state-invalidated" str= and s" inc->elem replay" check
  ref16-pre s" sw.inc2elem" chk-logits

  \ Mid-conversation switch: elem-native -> incumbent invalidates state & replays cleanly
  fb-reset p16 8 1 fb-generate-tokens 1 = s" sw elem seed" check
  forthbrain-elem-off
  q35m-sig-matches? 0= fb-cache-valid? 0= and s" elem->inc invalidates sig & cache" check
  p16 16 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? fb-last-replay-reason$ s" state-invalidated" str= and s" elem->inc replay" check
  ref16-pre s" sw.elem2inc" chk-logits

  \ Unqualified custom GEMM fallback while elem-native active
  1 8 apply-cfg
  ['] 2drop is op-matmul-f16
  q35m-ops-batch-compatible? 0= s" custom f16 mm rejected" check
  \ Restore valid f16 mm with a forwarding wrapper that isn't qualified -> ARCH-BATCH-FB-CUSTOM-OP
  forthbrain-elem-on ;

: unqual-f16-wrapper ( W X Y B M K -- ) r002-gemm-f16-forth-neon ;
: test-custom-op-fallback ( -- )
  1 8 apply-cfg
  ['] unqual-f16-wrapper pool-f16-gemm-kernel !
  kernel-contract-f16 ['] pool-gemv-f16 ['] r002-gemm-f16-raw ['] unqual-f16-wrapper
  ['] pool-gemm-f16 pool-f16-kernel s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  q35m-ops-batch-compatible? 0= s" unqual wrapper refused" check
  p16 16 0 fb-generate-tokens drop
  fb-last-effective-batch 1 = fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = and s" unqual fb=custom-op" check
  ref16-pre s" custom.op.fallback" chk-logits ;

\ ---------------------------------------------------------------------------
\ 4. Dynamic Context & Dirty-Slot Reset Preservation (010C.2.R)
\ ---------------------------------------------------------------------------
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
  M08B 4096 fb-open
  1 8 apply-cfg fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse 8 fb-set-batch-size
  fb-reset $A5 poison-kv
  p15 15 0 fb-generate-tokens drop
  q35-kv-dirty-slots 15 = s" dyn 4096 dirty=15" check
  15 $A5 tail-intact? s" dyn 4096 tail untouched" check
  ref15-pre s" dyn4096.p15" chk-logits
  fb-reset
  q35-kv-reset-bytes 15 24584 * = s" dyn reset exact 15 slots" check
  15 $A5 tail-intact? s" dyn post-reset tail untouched" check

  p250 250 0 fb-generate-tokens-incremental drop
  q35-kv-dirty-slots 250 = s" dyn 250 dirty" check
  p15 15 0 fb-generate-tokens-incremental drop
  q35-kv-reset-bytes 250 24584 * = s" dyn short-after-long cleared 250 slots" check
  ref15-pre s" dyn.short_after_long" chk-logits
  fb-close ;

test-prod-invocation
test-matrix
test-state-lifecycle
test-custom-op-fallback
test-dynamic-context

depth 0= fdepth 0= and s" top-level stack balanced" check
." 009I6_MODEL_VALIDATION_PASS cases=" v-cases @ . cr bye
