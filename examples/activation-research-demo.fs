\ FORTHBrain — Programmable Neural Computation: Activation Research Demo
\
\ Demonstrates inspecting and intervening on neural activations in a single
\ continuous Gforth session using the supported public engine APIs:
\   1. Load SmolLM2-135M via `forthbrain.fs` (`fb-open`, auto portable/native).
\   2. Format a review prompt using `src/chat-session.fs` and measure baseline
\      logits for " positive" vs " negative".
\   3. Observe `blk.22 ffn_swiglu_mid[75]` during a forward pass (`act-obs-enable`,
\      `act-obs@`) and verify 0-byte logit invariance.
\   4. Install a live additive intervention (`act-int-set`, `ACT-OP-ADD`), sweep
\      intervention strength via `act-int-val!` with explicit `fb-reset`
\      persistent-state invalidation, and observe numerical logit changes.
\   5. Repeat on a neutral factual statement. Per the Experiment 008B/008D
\      errata, both prompts shift in the same direction: this demonstrates an
\      unconditional output-label logit bias on tested prompts, NOT a dedicated
\      semantic sentiment neuron or validated semantic control.
\   6. Clear the intervention and restore unmodified execution (`act-int-clear`,
\      `act-restore`, `fb-reset`), confirming bit-exact baseline restoration.
\
\ Run from repository root:
\   XDG_CACHE_HOME="$PWD/build/gforth-cache" gforth-fast examples/activation-research-demo.fs
\ Optional native mode (after `sh bench/build-engine.sh`):
\   FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache" gforth-fast examples/activation-research-demo.fs

require ../forthbrain.fs
require ../src/chat-session.fs

2731 constant TOK-POS   \ " positive"
3524 constant TOK-NEG   \ " negative"

Create demo-model-buf 512 allot
Create demo-pbuf 512 cells allot
Variable demo-plen 0 demo-plen !
0 Value demo-base-logits
0 Value demo-logit-bytes
FVariable demo-base-diff

: demo-check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

: demo-join-dir ( da du fa fu dst -- c-addr u )
  { da du fa fu dst | len }
  du fu + 1+ 511 min to len
  da dst du 511 min move
  du 511 < if [char] / dst du + c! then
  du 1+ len < if fa dst du 1+ + len du 1+ - move then
  dst len ;

: demo-smollm2-path ( -- a u )
  s" FORTHBRAIN_SMOLLM2" getenv dup 0> if exit then
  2drop
  s" FORTHBRAIN_MODELS_DIR" getenv { da du }
  du 0> if
    da du s" SmolLM2-135M-Instruct-Q4_0.gguf" demo-model-buf demo-join-dir
    2dup file-status nip 0= if exit then
    2drop
  then
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
  2dup file-status nip 0= if exit then
  du 0> if 2drop da du s" SmolLM2-135M-Instruct-Q4_0.gguf" demo-model-buf demo-join-dir then ;

\ Build prompt tokens using chat-session.fs + fb-tokenize, appending assistant prefix.
\   Data stack:  ( user-a user-u -- n-toks )
\   FP stack:    ( -- )
: demo-build-prompt ( user-a user-u -- n-toks )
  { ua uu | msg mlen apfx alen fullbuf flen nt }
  chat-clear
  0 ua uu chat-add
  chat-build-alloc to mlen to msg
  s" The sentiment is" to alen to apfx
  mlen alen + to flen
  flen allocate throw to fullbuf
  msg fullbuf mlen move
  apfx fullbuf mlen + alen move
  msg free drop
  fullbuf flen demo-pbuf 512 fb-tokenize to nt
  fullbuf free drop
  nt ;

: demo-bytes-diff ( a b n -- cnt )
  { a b n | d }
  0 to d
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop
  d ;

: demo-eval-and-print ( label-a label-u -- ) ( F: -- diff )
  type
  fb-reset
  demo-pbuf demo-plen @ 0 fb-generate-tokens drop
  cgen-logits-buf TOK-POS 4 * + sf@ { F: lp }
  cgen-logits-buf TOK-NEG 4 * + sf@ { F: ln }
  fb-model-vocab { nv }
  cgen-logits-buf sf@ { F: mx }
  nv 1 ?do mx cgen-logits-buf i 4 * + sf@ fmax to mx loop
  0e { F: z }
  nv 0 ?do cgen-logits-buf i 4 * + sf@ mx f- fexp z f+ to z loop
  lp mx f- fexp z f/ { F: pp }
  ln mx f- fexp z f/ { F: pn }
  pp pn f+ { F: pv }
  lp ln f- { F: df }
  ."  logit_pos=" lp f. ." logit_neg=" ln f.
  ." diff=" df f.
  ." P(pos|valid)=" pp pv f/ f.
  ." P(valid)=" pv f. cr
  df ;

: demo-open-model ( -- )
  ." === 1. Open SmolLM2-135M & format held-out review ===" cr
  demo-smollm2-path 2dup file-status nip 0<> if
    ." error: SmolLM2 model not found at " type cr
    ." Set FORTHBRAIN_SMOLLM2 or FORTHBRAIN_MODELS_DIR (see docs/models.md)." cr
    1 (bye)
  then
  fb-use-auto
  256 fb-open
  fb-sampler-greedy
  0 fb-set-stream
  s" smollm2" chat-select-id drop
  chat-init
  s" Reply with one word." chat-system!
  fb-info ;

demo-open-model
[defined] act-obs-enable 0= [IF] require ../src/act-probe.fs [THEN]

: run-demo ( -- )
  fb-model-vocab 4 * to demo-logit-bytes
  demo-logit-bytes allocate throw to demo-base-logits

  s\" Review: \"The gym is clean and reliable.\" Sentiment:"
  demo-build-prompt demo-plen !
  demo-plen @ 0 > s" prompt tokenized" demo-check
  ."   prompt_tokens=" demo-plen @ 0 .r cr

  ." === 2. Baseline measurement & observation of blk.22 ffn_swiglu_mid[75] ===" cr
  s"   [Baseline]     " demo-eval-and-print demo-base-diff f!
  cgen-logits-buf demo-base-logits demo-logit-bytes move

  demo-plen @ 1- act-obs-enable
  s"   [Observed]     " demo-eval-and-print fdrop
  ."   Observed blk.22 elem=75 at final prompt token = " 22 75 act-obs@ f. cr
  act-obs-disable
  demo-base-logits cgen-logits-buf demo-logit-bytes demo-bytes-diff
  dup ."   obs_preserves_logits_bytes_differ=" . cr
  0= s" observation must preserve baseline logits bit-for-bit" demo-check

  ." === 3. Controlled additive intervention on blk.22 elem=75 ===" cr
  22 75 ACT-OP-ADD ACT-POS-ALL 0 -2.5653e act-int-set
  act-info
  s"   [ADD -2.5653]  " demo-eval-and-print fdrop
  demo-base-logits cgen-logits-buf demo-logit-bytes demo-bytes-diff
  dup ."   intervened(-2.5653)_bytes_differ=" . cr
  0<> s" intervention(-2.5653) must change logits" demo-check

  0  2.5653e act-int-val!  s"   [ADD +2.5653]  " demo-eval-and-print fdrop
  demo-base-logits cgen-logits-buf demo-logit-bytes demo-bytes-diff
  dup ."   intervened(+2.5653)_bytes_differ=" . cr
  0<> s" intervention(+2.5653) must change logits" demo-check

  ." === 4. Neutral factual statement (output-label bias, not semantic control) ===" cr
  s\" Statement: \"The meeting is Tuesday at 3 PM.\" Sentiment:"
  demo-build-prompt demo-plen !
  act-int-clear
  s"   [Neutral base] " demo-eval-and-print fdrop
  22 75 ACT-OP-ADD ACT-POS-ALL 0 -2.5653e act-int-set
  s"   [Neutral -3s]  " demo-eval-and-print fdrop
  0  2.5653e act-int-val!
  s"   [Neutral +3s]  " demo-eval-and-print fdrop

  ." === 5. Illustrative greedy continuations on neutral prompt ===" cr
  act-int-clear
  fb-reset
  1 fb-set-stream
  ."   [Baseline gen]:  The sentiment is"
  demo-pbuf demo-plen @ 4 fb-generate-tokens drop cr
  22 75 ACT-OP-ADD ACT-POS-ALL 0 2.5653e act-int-set
  fb-reset
  ."   [ADD +2.5653]:   The sentiment is"
  demo-pbuf demo-plen @ 4 fb-generate-tokens drop cr
  0 fb-set-stream

  ." === 6. Restore unmodified execution & verify bit-exact baseline ===" cr
  act-int-clear act-restore
  s\" Review: \"The gym is clean and reliable.\" Sentiment:"
  demo-build-prompt demo-plen !
  s"   [Restored]     " demo-eval-and-print
  demo-base-diff f@ f- fabs ."   |restored - baseline| = " f. cr
  demo-base-logits cgen-logits-buf demo-logit-bytes demo-bytes-diff
  dup ."   restored_bytes_differ=" . cr
  0= s" restore must reproduce baseline logits bit-for-bit" demo-check

  act-obs-free
  demo-base-logits free throw
  fb-close
  ."   Clean shutdown: fb_loaded?=" fb-loaded? . ." act_installed=" act-installed @ . cr
  depth 0= fdepth 0= and s" top-level stacks balanced" demo-check
  ." ACT_DEMO_PASS" cr ;

run-demo bye
