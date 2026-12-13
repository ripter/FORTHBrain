\ 010A — graduated 27B selection remains metadata-only.
\ Opens the GGUF directory and attempts architecture selection. Since 010A
\ the Qwen3.8-27B is a supported configuration, ordinary selection succeeds
\ at metadata level; it must NOT allocate any model state or execute.
\ (The configuration-rejection guard itself still fires for unvalidated
\ qwen35 configurations — covered by the 010A diagnostics suites.)
require ../forthbrain.fs
require test-paths.fs

: try-select ( -- n ) ['] arch-select catch ;
fb-test-qwen27b$ brain-open
try-select ." GUARD_EXC=" . ." SELECTED=" arch-selected-id type cr
." MODEL_ALLOC_ABSENT=" q35m-ready @ 0= . cr
brain-close
." GUARD_DONE=1" cr
bye
