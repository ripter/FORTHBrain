\ 012E — Qwen3.8-27B bounded complete-logit parity probe.
\ Adapted from experiments/012c-adversarial-runtime-remediation/probes/parity.fs.
\ Run after loading forthbrain.fs. Raw output consists of four complete
\ consecutive FP32 logit vectors (one per phase).
\ Fixed numerical configuration: native backend, one worker, batch 1, greedy,
\ capacity 32, state reuse enabled, streaming off.
Create prompt 100 , 101 , 0 , 200 ,
Variable capture-file
: print-history { la lu -- }
  ." history " la lu type ." ="
  fb-context-history drop
  fb-context-used 0 ?do
    i 0> if [char] , emit then
    dup i cells + @ 0 .r
  loop drop cr ;
: capture { label len -- } ( F: -- )
  label len type
  ."  used=" fb-context-used .
  ."  sampled=" fb-last-token-count .
  ."  reused=" fb-last-reused-tokens .
  ."  replay=" fb-last-full-replay? .
  ."  batch=" fb-last-effective-batch . cr
  label len print-history
  cgen-logits-buf fb-model-vocab 4 * capture-file @ write-file throw ;
: parity ( -- ) ( F: -- )
  s" MODE" getenv s" portable" str= if fb-use-portable else fb-use-native then
  1 fb-set-workers 1 fb-set-batch-size
  s" MODEL_FILE" getenv 32 fb-load
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
  s" CAPTURE" getenv w/o create-file throw capture-file !
  prompt 2 0 fb-generate-tokens drop
  fb-context-used 2 <> abort" missing prefill"
  s" prefill" capture
  prompt 2 2 fb-generate-tokens 2 <> abort" expected two samples"
  fb-context-used 3 <> abort" missing committed decode forward"
  cgen-out-ids @ prompt 2 cells + !
  s" decode" capture
  prompt 4 2 fb-generate-tokens-incremental 2 <> abort" continuation samples"
  fb-context-used 5 <> fb-last-reused-tokens 3 <> or abort" continuation state"
  fb-last-full-replay? 0<> abort" continuation unexpectedly replayed"
  s" continuation" capture
  123 prompt !
  prompt 4 2 fb-generate-tokens-incremental 2 <> abort" edited samples"
  fb-context-used 5 <> fb-last-full-replay? 0= or abort" edited replay"
  s" edit" capture
  capture-file @ close-file throw
  ." QWEN27B_PARITY_DONE config=" fb-model-config$ type cr
  fb-close ;
parity bye
