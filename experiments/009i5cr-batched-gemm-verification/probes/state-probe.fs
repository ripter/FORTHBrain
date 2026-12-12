\ FORTHBrain 009I.5C.R — INDEPENDENT persistent-state / lifecycle verification
\ on Qwen3.5-0.8B.
\
\ Independent of the 009I.5C archive probe: own synthetic prompts (tokenized at
\ run time, not hard-coded ids), own case set, own accounting, own reference
\ construction. All equivalence checks are COMPLETE-LOGIT byte comparisons
\ (248,320 float32 = 993,280 bytes), never generated-text comparisons.
\
\ Cases:
\   S1 clean incremental reuse            (incumbent, r002-gemm)
\   S2 implementation-change invalidation (inc -> r002, r002 -> inc)
\   S3 requested batch-size change        (B8 -> B4, B8 -> B2)
\   S4 partial final batch                (prompt length not a multiple of B)
\   S5 long-to-short conversation reset

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B
8 constant NWORK

fb-use-native NWORK fb-set-workers 8 fb-set-batch-size
M08B 512 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

248320 4 * constant LOGIBS
LOGIBS allocate throw Constant ref-full
LOGIBS allocate throw Constant ref-short
LOGIBS allocate throw Constant ref-cont
LOGIBS allocate throw Constant cap-buf

Create pL 600 cells allot  Variable lenL
Create pS 400 cells allot  Variable lenS

s" <|im_start|>user\nA barometer on a mountain ridge falls as a cold front approaches. Describe the instrument response, then list three ways a quartermaster can store drinking water above timberline, and finally explain why lantern wicks are trimmed before a storm.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
pL 600 fb-tokenize lenL !
s" <|im_start|>user\nSay OK.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
pS 400 fb-tokenize lenS !

20 constant N1
44 constant N2

." ST_INIT lenL=" lenL @ . ."  N1=" N1 . ."  N2=" N2 . ."  lenS=" lenS @ . cr flushout
N2 lenL @ <= s" N2 within tokenized length" check

: bytes-diff ( a b n -- cnt ) { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;
: apply-mode ( m -- ) { m }
  m 0 = if NWORK forthbrain-parallel-on exit then
  m 1 = if NWORK forthbrain-parallel-r002-gemm exit then ;
: one-more ( -- ) 1 fb-continue drop ;

Variable g-cases 0 g-cases !
Variable g-fail  0 g-fail !

\ --- S1: clean incremental reuse ------------------------------------------
: s1 ( m la lu -- ) { m la lu | diff cdiff }
  m apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pL N1 1 fb-generate-tokens 1 = s" S1 seed" check
  q35m-sig-matches? s" S1 sig matches" check
  fb-cache-valid? s" S1 cache valid" check
  pL N2 0 fb-generate-tokens-incremental drop
  cgen-logits-buf cap-buf LOGIBS move
  ref-full cap-buf LOGIBS bytes-diff to diff
  1 g-cases +!
  diff 0<> fb-last-full-replay? 0<> or
  fb-last-reused-tokens 0= or if 1 g-fail +! then
  ." ST_S1 mode=" la lu type ."  reused=" fb-last-reused-tokens .
  ."  new=" fb-last-new-prompt-tokens .
  ."  replay=" fb-last-full-replay? abs .
  ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type
  ."  logit_diff=" diff . cr flushout
  \ post-continue logits must match the fresh reference too
  fb-reset
  pL N1 1 fb-generate-tokens 1 = s" S1 reseed" check
  cgen-logits-buf cap-buf LOGIBS move
  ref-cont cap-buf LOGIBS bytes-diff to cdiff
  cdiff 0<> if 1 g-fail +! then
  ." ST_S1_SEED mode=" la lu type ."  seed_logit_diff=" cdiff . cr flushout ;

\ --- S2: implementation-change invalidation -------------------------------
: s2 ( m1 m2 la lu -- ) { m1 m2 la lu | sigm cachev perr diff }
  m1 apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pL N1 1 fb-generate-tokens 1 = s" S2 seed" check
  cgen-pending-len @ { plen }
  m2 apply-mode
  q35m-sig-matches? to sigm
  fb-cache-valid? to cachev
  ['] one-more catch to perr
  pL N2 0 fb-generate-tokens-incremental drop
  cgen-logits-buf cap-buf LOGIBS move
  ref-full cap-buf LOGIBS bytes-diff to diff
  1 g-cases +!
  sigm 0<> cachev 0<> or perr 0= or
  fb-last-reused-tokens 0<> or fb-last-full-replay? 0= or
  fb-last-replay-reason$ s" state-invalidated" str= 0= or
  diff 0<> or if 1 g-fail +! then
  ." ST_S2 " la lu type ."  sig_match=" sigm abs . ."  cache_valid=" cachev abs .
  ."  pending_len=" plen . ."  pending_err=" perr . ."  reused=" fb-last-reused-tokens .
  ."  new=" fb-last-new-prompt-tokens .
  ."  reason=" fb-last-replay-reason$ type
  ."  eff=" fb-last-effective-batch .
  ."  logit_diff=" diff . cr flushout ;

\ --- S3: requested batch-size change --------------------------------------
: s3 ( newB la lu -- ) { newB la lu | diff }
  1 apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pL N1 1 fb-generate-tokens 1 = s" S3 seed" check
  newB fb-set-batch-size
  q35m-sig-matches? s" S3 sig matches" check
  fb-cache-valid? s" S3 cache valid" check
  pL N2 0 fb-generate-tokens-incremental drop
  cgen-logits-buf cap-buf LOGIBS move
  ref-full cap-buf LOGIBS bytes-diff to diff
  1 g-cases +!
  diff 0<> fb-last-full-replay? 0<> or
  fb-last-reused-tokens 0= or if 1 g-fail +! then
  ." ST_S3 " la lu type ."  reused=" fb-last-reused-tokens .
  ."  new=" fb-last-new-prompt-tokens .
  ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type
  ."  logit_diff=" diff . cr flushout ;

\ --- S4: partial final batch ----------------------------------------------
: s4 ( m la lu -- ) { m la lu | diff }
  m apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pL N2 0 fb-generate-tokens drop
  cgen-logits-buf cap-buf LOGIBS move
  ref-full cap-buf LOGIBS bytes-diff to diff
  1 g-cases +!
  diff 0<> if 1 g-fail +! then
  ." ST_S4 mode=" la lu type ."  toks=" N2 .
  ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type
  ."  logit_diff=" diff . cr flushout ;

\ --- S5: long-to-short conversation reset ---------------------------------
: s5 ( m la lu -- ) { m la lu | diff }
  m apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
  pL N2 1 fb-generate-tokens 1 = s" S5 long seed" check
  pS lenS @ 0 fb-generate-tokens drop
  cgen-logits-buf cap-buf LOGIBS move
  ref-short cap-buf LOGIBS bytes-diff to diff
  1 g-cases +!
  diff 0<> if 1 g-fail +! then
  ." ST_S5 mode=" la lu type ."  long_toks=" N2 . ."  short_toks=" lenS @ .
  ."  reused=" fb-last-reused-tokens .
  ."  reason=" fb-last-replay-reason$ type
  ."  eff=" fb-last-effective-batch .
  ."  logit_diff=" diff . cr flushout ;

\ --- references ------------------------------------------------------------
0 apply-mode q35m-snapshot fb-reset 8 fb-set-batch-size
pL N2 0 fb-generate-tokens drop  cgen-logits-buf ref-full LOGIBS move
fb-reset
pL N1 1 fb-generate-tokens 1 = s" ref seed" check  cgen-logits-buf ref-cont LOGIBS move
fb-reset
pS lenS @ 0 fb-generate-tokens drop  cgen-logits-buf ref-short LOGIBS move
." ST_REF built" cr flushout

0 s" incumbent" s1
1 s" r002_gemm" s1
0 1 s" inc_to_r002" s2
1 0 s" r002_to_inc" s2
4 s" b8_to_b4" s3
2 s" b8_to_b2" s3
0 s" incumbent" s4
1 s" r002_gemm" s4
0 s" incumbent" s5
1 s" r002_gemm" s5

fb-close
depth 0= fdepth 0= and s" stack balanced" check
: st-finish ( -- )
  ." ST_SUMMARY cases=" g-cases @ . ."  fails=" g-fail @ .
  g-fail @ 0<> if ."  status=FAIL" cr flushout 1 (bye) then
  ."  status=PASS" cr flushout 0 (bye) ;
st-finish
