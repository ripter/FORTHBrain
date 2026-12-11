\ FORTHBrain 009I.5C — Qwen3.5-0.8B persistent neural-state compatibility probe.
\ Tests:
\   1. Clean r002-gemm & r002-strict-gemm incremental reuse (9 reused, 7 new, eff=7)
\   2. Mid-conversation implementation switch (inc -> r002-gemm, r002-gemm -> inc,
\      r002-gemm -> r002-strict-gemm): sig mismatch, cache invalid, -2081 pending
\      refused, state-invalidated full replay, 0-byte logit parity vs fresh
\   3. Mid-conversation requested batch-size change (B=8 -> B=4, B=8 -> B=1):
\      sig match, incremental reuse preserved, 0-byte logit parity vs fresh
\   4. Custom-op fallback preserves state and sequential parity.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
M08B 512 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

248320 4 * constant LOGIBS
Create pbuf 16 cells allot
: init-pbuf ( -- )
  248045 pbuf 0 cells + !   846 pbuf 1 cells + !   198 pbuf 2 cells + !   12675 pbuf 3 cells + !
  248046 pbuf 4 cells + !   198 pbuf 5 cells + !   248045 pbuf 6 cells + ! 74455 pbuf 7 cells + !
  198 pbuf 8 cells + !      846 pbuf 9 cells + !   271 pbuf 10 cells + !  12675 pbuf 11 cells + !
  198 pbuf 12 cells + !     846 pbuf 13 cells + !  271 pbuf 14 cells + !  12675 pbuf 15 cells + ! ;
init-pbuf

LOGIBS allocate throw Constant ref-pre
LOGIBS allocate throw Constant ref-cont
LOGIBS allocate throw Constant tmp-buf

: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

: one-more ( -- ) 1 fb-continue drop ;

: apply-mode ( mode -- )
  dup 0 = if drop 8 forthbrain-parallel-on exit then
  dup 1 = if drop 8 forthbrain-parallel-r002-gemm exit then
  2 = if 8 forthbrain-parallel-r002-strict-gemm exit then ;

\ Fresh 16-token reference + 8-token + 1 continue reference
0 apply-mode q35m-snapshot fb-reset
pbuf 16 0 fb-generate-tokens drop  cgen-logits-buf ref-pre LOGIBS move
pbuf 8 1 fb-generate-tokens 1 = s" ref pending 1" check
1 fb-continue 1 = s" ref cont 1" check  cgen-logits-buf ref-cont LOGIBS move

Variable g-cases 0 g-cases !
Variable g-fail  0 g-fail !

\ Clean reuse case: start in mode, 8-tok + 1 gen (9 tokens in cache), incr 16 -> reuse 9, new 7
: test-clean-reuse ( mode la lu -- )
  { mode la lu }
  mode apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pbuf 8 1 fb-generate-tokens 1 = s" seed 8+1" check
  q35m-sig-matches? s" clean sig matches" check
  fb-cache-valid? s" clean cache valid" check
  pbuf 16 0 fb-generate-tokens-incremental drop
  cgen-logits-buf tmp-buf LOGIBS move
  ref-pre tmp-buf LOGIBS bytes-diff { diff }
  1 g-cases +!
  fb-last-reused-tokens 8 <> fb-last-new-prompt-tokens 8 <> or
  fb-last-full-replay? or fb-last-effective-batch 8 <> or diff 0<> or if
    1 g-fail +!
  then
  ." STATE_CLEAN case=" la lu type ."  reused=" fb-last-reused-tokens .
  ."  new=" fb-last-new-prompt-tokens . ."  replay=" fb-last-full-replay? abs .
  ."  eff=" fb-last-effective-batch . ."  fb=" fb-last-batch-fallback$ type
  ."  diff=" diff . cr
  \ Also verify fb-continue produces identical post-continue logits
  fb-reset
  pbuf 8 1 fb-generate-tokens 1 = s" clean gen 1" check
  1 fb-continue 1 = s" clean cont 1" check
  ref-cont cgen-logits-buf LOGIBS bytes-diff { cdiff }
  cdiff 0<> if 1 g-fail +! then
  ." STATE_CLEAN_CONT case=" la lu type ."  cont_diff=" cdiff . cr ;

\ Mid-conversation switch: seed in m1 (8+1), switch to m2 (no snapshot), check invalidation & replay
: test-switch ( m1 m2 la lu -- )
  { m1 m2 la lu | sigm cachev perr diff }
  m1 apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pbuf 8 1 fb-generate-tokens 1 = s" switch seed 8+1" check
  cgen-pending-tok @ 0>= cgen-pending-len @ 8 = and s" pending live" check
  m2 apply-mode
  q35m-sig-matches? to sigm
  fb-cache-valid? to cachev
  ['] one-more catch to perr
  pbuf 16 0 fb-generate-tokens-incremental drop
  cgen-logits-buf tmp-buf LOGIBS move
  ref-pre tmp-buf LOGIBS bytes-diff to diff
  1 g-cases +!
  sigm 0<> cachev 0<> or perr 0= or
  fb-last-reused-tokens 0<> or fb-last-new-prompt-tokens 16 <> or
  fb-last-full-replay? 0= or fb-last-replay-reason$ s" state-invalidated" str= 0= or
  fb-last-effective-batch 8 <> or diff 0<> or if
    1 g-fail +!
  then
  ." STATE_SWITCH case=" la lu type ."  sig=" sigm abs . ." cache=" cachev abs .
  ."  perr=" perr . ." reused=" fb-last-reused-tokens .
  ."  reason=" fb-last-replay-reason$ type ."  eff=" fb-last-effective-batch .
  ."  diff=" diff . cr ;

\ Mid-conversation batch-size change: B=8 seed (8+1) -> B=newB incremental 16
: test-batch-change ( newB la lu -- )
  { newB la lu | diff }
  1 apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pbuf 8 1 fb-generate-tokens 1 = s" bchg seed 8+1" check
  newB fb-set-batch-size
  q35m-sig-matches? s" bchg sig matches" check
  fb-cache-valid? s" bchg cache valid" check
  pbuf 16 0 fb-generate-tokens-incremental drop
  cgen-logits-buf tmp-buf LOGIBS move
  ref-pre tmp-buf LOGIBS bytes-diff to diff
  1 g-cases +!
  fb-last-reused-tokens 8 <> fb-last-new-prompt-tokens 8 <> or
  fb-last-full-replay? or diff 0<> or if
    1 g-fail +!
  then
  ." STATE_BCHG case=" la lu type ."  reused=" fb-last-reused-tokens .
  ."  new=" fb-last-new-prompt-tokens . ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type ."  diff=" diff . cr ;

\ Custom-op fallback state check
: unqual-mm ( W X Y B M K -- ) r002-gemm-f16-forth-neon ;
: test-custom-fallback ( -- )
  1 apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pbuf 8 1 fb-generate-tokens 1 = s" fb seed" check
  ['] unqual-mm pool-f16-gemm-kernel !
  kernel-contract-f16 ['] pool-gemv-f16 ['] r002-gemm-f16-raw pool-f16-gemm-kernel @
  ['] pool-gemm-f16 pool-f16-kernel s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  q35m-sig-matches? 0= s" custom op invalidates sig" check
  pbuf 16 0 fb-generate-tokens-incremental drop
  ref-pre cgen-logits-buf LOGIBS bytes-diff { diff }
  1 g-cases +!
  fb-last-effective-batch 1 <> fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP <> or
  fb-last-full-replay? 0= or diff 0<> or if
    1 g-fail +!
  then
  ." STATE_CUSTOM_FB eff=" fb-last-effective-batch . ." fb=" fb-last-batch-fallback$ type
  ."  reason=" fb-last-replay-reason$ type ."  diff=" diff . cr ;

0 s" inc_clean"         test-clean-reuse
1 s" r002_gemm_clean"   test-clean-reuse
2 s" strict_gemm_clean" test-clean-reuse
0 1 s" inc_to_gemm"     test-switch
1 0 s" gemm_to_inc"     test-switch
1 2 s" gemm_to_strict"  test-switch
4 s" b8_to_b4"          test-batch-change
1 s" b8_to_b1"          test-batch-change
test-custom-fallback

fb-close
depth 0= fdepth 0= and s" stack balanced" check
." 009I5C_STATE_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
g-fail @ 0<> [IF] ."  status=FAIL" cr 1 (bye) [ELSE] ."  status=PASS" cr 0 (bye) [THEN]
bye
