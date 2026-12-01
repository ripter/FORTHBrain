\ 009C — SmolLM2 architecture selection and public dispatch.
require ../forthbrain.fs

: .flag if 1 . else 0 . then ;
: run ( -- )
  ." ARCH_CATALOG=" arch-catalog-count . cr
  ." MODEL_WORD_BEFORE=" s" model-alloc" find-name 0<> .flag cr
  ." FIXTURE_MARKER_BEFORE=" s" fixture-arch-loaded" find-name 0<> .flag cr
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 2048 fb-open
  ." SELECTED=" arch-selected-id type cr
  ." SELECTED_OK=" arch-selected-id s" smollm2" str= .flag cr
  ." VOCAB=" fb-model-vocab . cr
  ." EXEC_KIND=" fb-execution-kind . cr
  ." MODEL_WORD_AFTER=" s" model-alloc" find-name 0<> .flag cr
  ." FIXTURE_MARKER_AFTER=" s" fixture-arch-loaded" find-name 0<> .flag cr
  s" Hello" 4 fb-generate-text drop
  ." GEN_COUNT=" fb-last-token-count . cr
  fb-close
  ." ARCH_SELECTION_OK" cr ;
run
bye
