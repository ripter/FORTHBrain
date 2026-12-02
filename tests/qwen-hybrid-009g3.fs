\ Experiment 009G.3 — Qwen hybrid-state lifecycle through the public engine.
\
\ Distinguishes hybrid state from a KV-only cache:
\   * committed length and pending token accounting;
\   * rebuild from committed token history (recurrent + conv + KV replay);
\   * continuation after rebuild without duplicating or skipping a token;
\   * reset/replay equivalence.
\
\ Uses only forthbrain.fs. Short raw prompt "Hello" (1 token), greedy.

require ../forthbrain.fs
: .flag ( f -- ) if 1 . else 0 . then ;
: err$ ( n -- ) error$ type ;
Variable np
Variable gAn
Variable gBn
Create ids 64 cells allot
Create gA 8 cells allot
Create gB 8 cells allot
Create one 2 cells allot

: save ( dst -- n ) { dst | n }
  fb-last-token-count to n
  n 0 ?do i fb-last-token-id dst i cells + ! loop n ;
: .ids ( a n -- ) { a n } n 0 ?do a i cells + @ . loop ;
: gen ( max -- n ) { m } ids np @ m ['] fb-generate-tokens catch ?dup if
  ." GEN_ERR=" err$ cr 0 exit then ;

: run ( -- )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then 32 ['] fb-open catch ?dup if
    drop ." OPEN_FAILED=1" cr fb-close bye
  then
  ." OPEN_OK=1" cr
  s" Hello" ids 64 fb-tokenize np !
  ." PROMPT_TOKENS=" np @ . cr
  fb-sampler-greedy
  0 fb-set-stream

  \ ---- baseline: three greedy tokens ----------------------------------
  fb-reset
  3 gen drop
  gA save gAn !
  ." BASELINE_IDS=" gA gAn @ .ids cr
  ." BASELINE_USED=" fb-context-used . ." BASELINE_VALID=" fb-cache-valid? .flag cr

  \ ---- reset / replay --------------------------------------------------
  fb-reset
  3 gen drop
  gB save gBn !
  ." REPLAY_MATCH=" gAn @ gBn @ = if
    gAn @ 0 ?do
      i fb-last-token-id gA i cells + @ <> if false unloop exit then
    loop true
  else false then .flag cr

  \ ---- two tokens, rebuild from history, continue ----------------------
  fb-reset
  2 gen drop
  gB save gBn !
  ." BEFORE_REBUILD_USED=" fb-context-used . ." BEFORE_REBUILD_VALID=" fb-cache-valid? .flag cr
  fb-rebuild
  ." AFTER_REBUILD_USED=" fb-context-used . ." AFTER_REBUILD_VALID=" fb-cache-valid? .flag cr
  ." REBUILD_LEN_KEPT=" fb-context-used 2 = .flag cr
  1 ['] fb-continue catch ?dup if
    ." REBUILD_CONT_ERR=" err$ cr
  else
    one save drop
  then
  ." REBUILT_IDS=" gB @ . gB 1 cells + @ . one @ . cr
  ." REBUILD_MATCH=" gB @ gA @ = gB 1 cells + @ gA 1 cells + @ = and
    one @ gA 2 cells + @ = and .flag cr

  \ ---- pending-token accounting after a length-limited response --------
  fb-reset
  1 gen drop
  ." LIMIT1_USED=" fb-context-used . ." LIMIT1_PENDING_CONT_OK="
  1 ['] fb-continue catch ?dup if 0 else drop 1 then .flag cr
  ." POST_CONT_USED=" fb-context-used . cr

  fb-close
  ." CLOSED=" fb-loaded? 0= .flag cr
  ." HYBRID_DONE" cr ;
run
bye
