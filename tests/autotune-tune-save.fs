\ Experiment 009 focused autotune test — tuning, bad-candidate rejection, profile save.
require ../src/autotune.fs

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
8 model-alloc
5 at-set-reps
at-tune
at-default-profile-path at-profile-save
at-sel-q4 @ Value good-q4

\ Deliberately incorrect candidate, isolated to this test file.
: bad-fast-zero ( W x y M K -- )
  { W x y M K }
  M 0 ?do 0e y i 4 * + sf! loop ;

Variable bad-idx
' bad-fast-zero s" bad-fast-zero" 0 0 at-cand-add bad-idx !
0 at-bench-kind
0 at-select-kind Value bad-selected
bad-idx @ at-cand-valid? Value bad-valid
bad-selected bad-idx @ <> Value not-selected

." TUNE_OK" cr
." BAD_IDX=" bad-idx @ . cr
." BAD_VALID=" bad-valid . cr
." BAD_SELECTED=" bad-selected . cr
." GOOD_Q4=" good-q4 . cr
." BAD_NOT_SELECTED=" not-selected . cr
." PROFILE_SAVED=1" cr
at-free model-free brain-close
bye
