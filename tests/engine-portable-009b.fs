require ../forthbrain.fs
Create ids 64 cells allot
Variable np
Variable ng
: sink ( a n -- ) drop ;
: run ( -- )
  ['] sink fb-set-emit
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 512 fb-open
  s" Hello" ids 64 fb-tokenize np !
  ." PROMPT=" np @ . cr
  ids np @ 1 fb-generate-tokens ng !
  ." GEN=" ng @ . cr
  ." Q4=" action-of matvec-q4-q8 .xt-name cr
  ." ATTN=" action-of op-attn-cached .xt-name cr
  fb-close
  ." ENGINE_PORTABLE_OK" cr ;
run
bye
