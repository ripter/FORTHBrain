\ 009A — independently supplied backend discovered/benchmarked by the autotuner.
require ../src/autotune.fs

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
8 model-alloc
5 at-set-reps
at-alloc at-prepare-workloads
at-register-defaults
." BASE_CANDIDATES=" at-ncand @ . cr

s" example-q4-rowloop" backend-load Value example-ok
." LOAD_EXAMPLE=" example-ok . cr
at-register-defaults
." ALL_CANDIDATES=" at-ncand @ . cr
s" example.q4.rowloop" at-cand-find Value ex-idx
." EXAMPLE_IDX=" ex-idx . cr
." EXAMPLE_FOUND=" ex-idx 0>= . cr

0 at-bench-kind
0 at-select-kind Value sel
." Q4_SELECTED=" sel . cr
." EXAMPLE_VALID=" ex-idx at-cand-valid? . cr
." EXAMPLE_MED_US=" ex-idx at-cand-med@ f. cr
." SELECTED_MED_US=" sel at-cand-med@ f. cr
." EXAMPLE_SELECTED=" ex-idx sel = . cr
." EXAMPLE_NOT_SELECTED=" ex-idx sel <> . cr
." EXAMPLE_DISCOVERY_OK" cr
at-free model-free brain-close
bye
