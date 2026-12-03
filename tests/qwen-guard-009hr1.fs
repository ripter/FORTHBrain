\ Experiment 009HR.1 — 27B execution guard remains enabled (metadata-only).
\ Opens the GGUF directory and attempts architecture selection. Validation must
\ reject the configuration before any model-state allocation or execution.

require ../forthbrain.fs

: try-select ( -- n ) ['] arch-select catch ;
s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" brain-open
try-select ." GUARD_EXC=" . ." SELECTED=" arch-selected-id type cr
brain-close
." GUARD_DONE=1" cr
bye
