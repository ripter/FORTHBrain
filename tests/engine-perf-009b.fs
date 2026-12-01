require ../forthbrain.fs
Create ids 256 cells allot
Variable np
Variable ng
Variable t0
Variable load-us
Variable tok-us
Variable gen-us
: sink ( a n -- ) drop ;
: run ( -- )
  ['] sink fb-set-emit
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 512
  utime drop t0 !
  fb-open
  utime drop t0 @ - load-us !
  1 fb-set-stream
  s" The capital of France is" ids 256
  utime drop t0 !
  fb-tokenize np !
  utime drop t0 @ - tok-us !
  s" SAMPLE" 
  utime drop t0 !
  ids np @ 4 fb-generate-tokens ng !
  utime drop t0 @ - gen-us !
  ." LOAD_US=" load-us @ . cr
  ." TOKENIZE_US=" tok-us @ . cr
  ." GENERATE_US=" gen-us @ . cr
  ." CGEN_PREFILL_US=" cgen-prefill-us @ . cr
  ." CGEN_DECODE_FWD_US=" cgen-decode-fwd-us @ . cr
  ." CGEN_TTFT_US=" cgen-ttft-us @ . cr
  ." CGEN_TOTAL_US=" cgen-total-us @ . cr
  ." TOKENS=" ng @ . cr
  fb-close
  ." ENGINE_PERF_OK" cr ;
run
bye
