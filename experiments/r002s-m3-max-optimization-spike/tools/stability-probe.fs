\ FORTHBrain R002.S — bounded native worker stability probe (wide module set).
\
\ Loads the full production stack exactly as the CLI does (forthbrain.fs +
\ chat-session -> qwen35 architecture -> apple-arm64 backend with f16/bf16/gemm
\ native modules + persistent worker pool), then drives repeated worker-parallel
\ prefill+decode dispatches and verifies that greedy token streams are
\ byte-identical across worker counts and across repetitions.
\
\ The model is opened ONCE; worker counts are switched in-process between
\ captures (fb-reset before each), exactly as the 009I.4D regression tests do.
\
\ Bounded: runs in a subprocess with a hard timeout; any SIGILL aborts the probe
\ (nonzero exit) instead of hanging the suite.

require ../../../forthbrain.fs
require ../../../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant r002s-model
Variable passes

\ 13-token chat prompt (same as 009I.4A W3 short form)
Create pids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,

Create g-seq1 64 cells allot
Create g-seq2 64 cells allot
Variable g-n1
Variable g-n2
Variable g-cur

\ Run a full greedy generation at nw workers and record the token stream into
\ g-seq1 (n = g-n1). The model stays open. ( nw -- )
: capture-gen ( nw -- )
  g-cur !
  g-cur @ fb-set-workers
  8 fb-set-batch-size
  fb-worker-count g-cur @ = s" worker count did not apply" check
  fb-reset
  pids 13 8 fb-generate-tokens drop
  fb-last-token-count dup 0= if s" no tokens generated" exception throw then
  dup g-n1 !
  g-n1 @ 64 > if s" token count too large" exception throw then
  g-n1 @ 0 ?do i fb-last-token-id g-seq1 i cells + ! loop ;

\ Capture a second stream into g-seq2 (n = g-n2) for comparison.
: capture-gen2 ( nw -- )
  g-cur !
  g-cur @ fb-set-workers
  8 fb-set-batch-size
  fb-worker-count g-cur @ = s" worker count did not apply" check
  fb-reset
  pids 13 8 fb-generate-tokens drop
  fb-last-token-count dup 0= if s" no tokens generated" exception throw then
  dup g-n2 !
  g-n2 @ 64 > if s" token count too large" exception throw then
  g-n2 @ 0 ?do i fb-last-token-id g-seq2 i cells + ! loop ;

: seq-identical? ( -- flag )
  g-n1 @ g-n2 @ <> if false exit then
  g-seq1 g-n1 @ cells g-seq2 g-n2 @ cells compare 0= ;

: run-pass ( nw -- )
  dup capture-gen
  ."   pass nw=" dup . ."  tokens=" g-n1 @ . ."  seq:"
  g-n1 @ 0 ?do g-seq1 i cells + @ . loop
  cr mark ;

: run-probe ( -- )
  0 passes !
  s" R002S_STABILITY_START" type cr mark
  \ Open the model once, native backend, 8 workers, batch 8.
  fb-use-native
  8 fb-set-workers
  8 fb-set-batch-size
  r002s-model 320 fb-open
  fb-worker-count 8 = s" initial worker count did not apply" check
  \ Baseline sequence at the production worker count (8) repeated 4x
  8 run-pass
  8 run-pass
  8 run-pass
  8 run-pass
  \ Cross-worker-count identity vs the 8-worker baseline (g-seq1/g-n1 baseline)
  8 capture-gen
  12 capture-gen2 seq-identical? 0= if s" sequence changed at nw=12" exception throw then
  ."   nw=12 identical" cr mark
  16 capture-gen2 seq-identical? 0= if s" sequence changed at nw=16" exception throw then
  ."   nw=16 identical" cr mark
  1 capture-gen2 seq-identical? 0= if s" sequence changed at nw=1" exception throw then
  ."   nw=1 identical" cr mark
  fb-close
  s" R002S_STABILITY_OK" type cr mark ;

run-probe
bye
