\ 010A.1 — durable admission regression for the qwen35 package: complete
\ structural tensor validation for Qwen3.5-0.8B (finding F2), the preserved
\ 27B profile admission, positive control with the recorded 0.8B/27B models,
\ and preservation of a loaded model across rejected replacements.
\
\ Process rule: the qwen35 package pulls in the Apple native backend, which
\ the legacy kv-cache/kv-cache-native include ordering only tolerates when
\ the SmolLM2 family was included first; this suite therefore runs in its
\ own process (matching the one-package-per-process loading rule).
\
\ Fixtures from tests/test_model_admission_010a1.py:
\   FB_QAD_DIR with zero-08b.gguf (valid 0.8B dims, zero tensors),
\   missing-08b.gguf (blk.3.attn_q.weight removed from a complete set),
\   wrongdim-08b.gguf (token_embd ne1 altered), wrongfmt-08b.gguf
\   (token_embd Q4_1), profile-27b.gguf (complete 27B profile metadata,
\   zero tensors).
require ../forthbrain.fs
require load-catch.fs

: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u }
  a u getenv dup 0= if 2drop s" " then ;
: m-08 ( -- a u ) s" FB_ML_QWEN08" env-path ;
: f-zero ( -- a u ) s" FB_QAD_ZERO" env-path ;
: f-missing ( -- a u ) s" FB_QAD_MISSING" env-path ;
: f-wrongdim ( -- a u ) s" FB_QAD_WRONGDIM" env-path ;
: f-wrongfmt ( -- a u ) s" FB_QAD_WRONGFMT" env-path ;
: f-27profile ( -- a u ) s" FB_QAD_27PROFILE" env-path ;

: expects-reject ( a u needle-a needle-u -- )
  { a u na nu }
  a u ['] fb-load-check catch-load2 { n }
  n 0= if s" expected preflight to reject" exception throw then
  n error$ na nu search nip nip s" rejection diagnostic missing" check ;

: run-08-negatives ( -- )
  ." Q1 0.8B tensor-layout rejections" cr
  \ the thrown summary identifies the admission stage; the printed detail
  \ lines name the failing tensor and symptom (asserted driver-side)
  f-zero s" required tensor layout" expects-reject
  f-missing s" required tensor layout" expects-reject
  f-wrongdim s" required tensor layout" expects-reject
  f-wrongfmt s" required tensor layout" expects-reject ;

: run-08-positive ( -- )
  ." Q2 recorded 0.8B positive control" cr
  m-08 2048 ['] fb-load catch 0= s" 0.8B loads" check
  fb-model-config$ s" qwen35-0.8b" str= s" 0.8B config" check
  fb-support-class$ s" supported" str= s" 0.8B class" check
  \ rejected replacements preserve the loaded model
  f-zero s" required tensor layout" expects-reject
  f-missing s" required tensor layout" expects-reject
  f-wrongdim s" required tensor layout" expects-reject
  f-wrongfmt s" required tensor layout" expects-reject
  fb-loaded? s" 0.8B preserved" check
  fb-model-config$ s" qwen35-0.8b" str= s" preserved config" check
  ." Q2 class=" fb-support-class$ type ."  config=" fb-model-config$ type cr
  fb-close ;

: run-27-admission ( -- )
  ." Q3 27B profile admission" cr
  \ complete validated 27B profile metadata with zero tensors must not
  \ pass admission (the profile predicate validates the tensor layout and
  \ therefore the configuration probe refuses the file; the printed detail
  \ names the failing requirement and is asserted driver-side)
  f-27profile s" unsupported configuration" expects-reject ;

run-08-negatives
run-08-positive
run-27-admission
." MODEL_ADMISSION_QWEN35_010A1_OK" cr
bye
