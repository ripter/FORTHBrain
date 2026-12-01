\ FORTHBrain Experiment 008 — Interactive Behavioral Activation Research Demo
\
\ Single continuous Gforth session (zero restarts):
\   1. Open SmolLM2-135M and evaluate an unseen held-out review ("gyms") and a
\      neutral statement ("meeting") for baseline sentiment logits & probabilities.
\   2. Observe the discovered SwiGLU activation at blk.22, ffn_swiglu_mid[75].
\   3. Install a live additive intervention on blk.22 elem=75 (`ACT-OP-ADD`, `ACT-POS-ALL`),
\      sweep intervention strength (-2.565, 0.0, +2.565, +5.0), and observe smooth
\      bidirectional shifts in logit_diff and P(positive | valid) with preserved P(valid).
\   4. Show baseline vs intervened generated continuations (illustrative only).
\   5. Restore unmodified execution and confirm exact reproduction of baseline logits.
\
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/activation-research-demo.fs

require ../src/generate-cached.fs
require ../src/act-probe.fs

2731 constant TOK-POS   \ " positive"
3524 constant TOK-NEG   \ " negative"

Create pbuf 256 cells allot
Variable plen
FVariable base-diff-save

: build-sentiment-prompt ( user-a user-u -- n-toks )
  { ua uu }
  0 0 ua uu true cgen-fmt-buf GEN-FMT-CAP chat-format-smollm2 { fl }
  \ Append assistant prefix "The sentiment is"
  s" The sentiment is" dup { al }
  cgen-fmt-buf fl + swap move
  cgen-fmt-buf fl al + pbuf 256 true false tok-encode ;

: eval-and-print ( label-a label-u -- ) ( F: -- diff )
  type
  kv-reset
  pbuf plen @ cgen-logits-buf model-cached-prefill
  cgen-logits-buf TOK-POS 4 * + sf@ { F: lp }
  cgen-logits-buf TOK-NEG 4 * + sf@ { F: ln }
  cgen-logits-buf sf@ { F: mx }
  49152 1 do mx cgen-logits-buf i 4 * + sf@ fmax to mx loop
  0e { F: z }
  49152 0 do cgen-logits-buf i 4 * + sf@ mx f- fexp z f+ to z loop
  lp mx f- fexp z f/ { F: pp }
  ln mx f- fexp z f/ { F: pn }
  pp pn f+ { F: pv }
  lp ln f- { F: df }
  ."  logit_pos=" lp f. ." logit_neg=" ln f.
  ." diff=" df f.
  ." P(pos|valid)=" pp pv f/ f.
  ." P(valid)=" pv f. cr
  df ;

: run-demo ( -- )
  ." === 1. Open SmolLM2-135M & prepare unseen held-out review (gyms) ===" cr
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
  256 cgen-alloc
  4 model-parallel-lmhead-on
  brain-info

  s\" Classify the sentiment of this review as positive or negative: \"The gym is clean, spacious, and stocked with modern, reliable equipment.\""
  build-sentiment-prompt plen !
  ."   prompt_tokens=" plen @ 0 .r cr

  ." === 2. Baseline measurement & observation of blk.22 ffn_swiglu_mid[75] ===" cr
  plen @ 1- act-obs-enable
  s"   [Baseline]     " eval-and-print base-diff-save f!
  ."   Observed blk.22 elem=75 at final prompt token = " 22 75 act-obs@ f. cr
  act-obs-disable

  ." === 3. Interactive strength sweep on blk.22 elem=75 (ACT-OP-ADD, ACT-POS-ALL) ===" cr
  22 75 ACT-OP-ADD ACT-POS-ALL 0 -2.5653e act-int-set
  act-info
  s"   [ADD -2.5653]  " eval-and-print fdrop
  0  0.0e    act-int-val!  s"   [ADD  0.0000]  " eval-and-print fdrop
  0  2.5653e act-int-val!  s"   [ADD +2.5653]  " eval-and-print fdrop
  0  5.0e    act-int-val!  s"   [ADD +5.0000]  " eval-and-print fdrop

  ." === 4. Neutral factual prompt: baseline vs bidirectional shift ===" cr
  s\" Classify the sentiment of this statement as positive or negative: \"The quarterly meeting is scheduled for Tuesday at 3 PM in Room B.\""
  build-sentiment-prompt plen !
  act-int-clear
  s"   [Neutral base] " eval-and-print fdrop
  22 75 ACT-OP-ADD ACT-POS-ALL 0 -2.5653e act-int-set
  s"   [Neutral -3s]  " eval-and-print fdrop
  0  2.5653e act-int-val!
  s"   [Neutral +3s]  " eval-and-print fdrop

  ." === 5. Illustrative greedy continuations on neutral prompt (not proof of control) ===" cr
  act-int-clear
  ."   [Baseline gen]:  The sentiment is"
  pbuf plen @ 6 cgen-from-tokens drop cr
  22 75 ACT-OP-ADD ACT-POS-ALL 0 -2.5653e act-int-set
  ."   [ADD -2.5653]:   The sentiment is"
  pbuf plen @ 6 cgen-from-tokens drop cr
  0 2.5653e act-int-val!
  ."   [ADD +2.5653]:   The sentiment is"
  pbuf plen @ 6 cgen-from-tokens drop cr

  ." === 6. Restore unmodified execution & confirm exact baseline reproduction ===" cr
  act-int-clear act-restore
  s\" Classify the sentiment of this review as positive or negative: \"The gym is clean, spacious, and stocked with modern, reliable equipment.\""
  build-sentiment-prompt plen !
  s"   [Restored]     " eval-and-print
  base-diff-save f@ f- fabs ."   |restored - baseline| = " f. cr

  act-obs-free model-parallel-off cgen-free brain-close
  ."   Clean shutdown: brain-open?=" brain-open? . ." act-installed=" act-installed @ . cr ;

run-demo bye
