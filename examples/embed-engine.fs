\ Minimal noninteractive embedding example (Experiment 009B).
\ Consumes forthbrain.fs only; does not load the CLI.
require ../forthbrain.fs

Create ids 256 cells allot
Variable np
Variable embed-ngen
: embed-emit ( addr len -- ) type ;
: run-embed ( -- )
  ['] embed-emit fb-set-emit
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 512 fb-open
  1 fb-set-stream
  s" The capital of France is" ids 256 fb-tokenize np !
  ." EMBED_PROMPT_TOKENS=" np @ . cr
  ids np @ 2 fb-generate-tokens embed-ngen !
  cr
  ." EMBED_GEN_TOKENS=" embed-ngen @ . cr
  fb-close
  ." CLI_WORD_ABSENT=" s" cli-main" find-name 0<> if 0 else 1 then . cr
  ." EMBED_OK" cr ;
run-embed
bye
