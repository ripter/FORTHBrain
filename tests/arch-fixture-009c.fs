\ 009C — architecture-registration fixture and explicit loading.
require ../forthbrain.fs

: .flag if 1 . else 0 . then ;
: run ( -- )
  ." CATALOG=" arch-catalog-count . cr
  ." FIXTURE_BEFORE=" s" fixture-arch-loaded" find-name 0<> .flag cr
  ." LOAD=" s" fixture" arch-load-package .flag cr
  ." FIXTURE_AFTER=" s" fixture-arch-loaded" find-name 0<> .flag cr
  ." SELECTED=" arch-selected-id type cr
  ." SELECTED_FIXTURE=" arch-selected-id s" fixture" str= .flag cr
  ." VOCAB=" arch-model-vocab . cr
  ." CAP=" arch-context-capacity . cr
  0 0 arch-step
  ." USED=" arch-context-used . cr
  ." EXEC_KIND=" arch-execution-kind . cr
  arch-free
  ." FIXTURE_OK" cr ;
run
bye
