\ Experiment 009I.3A — generic engine progress and timing measurements.
require ../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

Variable seen-tokenize 0 seen-tokenize !
Variable seen-prefill  0 seen-prefill !
Variable seen-decode   0 seen-decode !
Variable prefill-total 0 prefill-total !
Variable prefill-last  0 prefill-last !
Variable decode-total  0 decode-total !
Variable decode-last   0 decode-last !
Variable decode-calls  0 decode-calls !

: progress-cb ( phase done total -- )
  { phase done total }
  phase PROGRESS-TOKENIZE = if 1 seen-tokenize ! then
  phase PROGRESS-PREFILL = if
    1 seen-prefill !  total prefill-total !  done prefill-last !
  then
  phase PROGRESS-DECODE = if
    1 seen-decode !  total decode-total !  done decode-last !
    1 decode-calls +!
  then ;

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 64 fb-open
' progress-cb fb-set-progress
s" Hi" 2 fb-generate-text drop
fb-progress-off

seen-tokenize @ s" tokenize progress missing" check
seen-prefill @ s" prefill progress missing" check
seen-decode @ s" decode progress missing" check
prefill-total @ 0> s" prefill total" check
prefill-last @ prefill-total @ = s" prefill did not finish" check
decode-total @ 0> s" decode total" check
decode-last @ decode-total @ <= s" decode overran total" check
decode-calls @ 0> s" decode callbacks missing" check
fb-last-prompt-tokens 0> s" prompt token count missing" check
fb-last-prefill-us 0> s" prefill timing missing" check
fb-last-ttft-us 0> s" ttft timing missing" check
fb-last-total-us 0> s" total timing missing" check
fb-last-decode-us 0>= s" decode timing missing" check
fb-last-token-count 0> s" generated token count missing" check

fb-close
." 009I3A_PROGRESS_OK" cr
bye
