\ Experiment 009A — modular backend discovery/loading demonstration.
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/backend-modularity-demo.fs

require ../src/autotune.fs

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
8 model-alloc
at-alloc at-prepare-workloads
at-register-defaults

." === 1. Declarative package catalog (metadata only) ===" cr
backend-catalog-show

." === 2. Built-in compatible package candidates (Apple ARM64) ===" cr
." discovered_candidates=" at-ncand @ . cr
backend-show

." === 3. Explicitly load an independently supplied backend ===" cr
s" example-q4-rowloop" backend-load ." load_result=" . cr
at-register-defaults
." candidates_after_example=" at-ncand @ . cr
backend-show

." === 4. Existing autotuner discovers and benchmarks the new candidate ===" cr
5 at-set-reps
0 at-bench-kind
0 at-select-kind Value sel
s" example.q4.rowloop" at-cand-find Value ex
." example_idx=" ex . ." valid=" ex at-cand-valid? . ." med_us=" ex at-cand-med@ f. cr
." selected_idx=" sel . ." selected_med_us=" sel at-cand-med@ f. cr
." example_selected=" ex sel = . cr

." === 5. Apply the selected Q4 candidate through the existing boundary ===" cr
at-config-save
s" apple.q4.fused4" at-cand-find at-cand-xt@ Value q4xt
q4xt is matvec-q4-q8
." q4=" action-of matvec-q4-q8 .xt-name cr
at-config-restore
." restored_q4=" action-of matvec-q4-q8 .xt-name cr
." done" cr
at-free model-free brain-close
bye
