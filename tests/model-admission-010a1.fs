\ 010A.1 — durable admission regression: complete structural tensor
\ validation for the validated SmolLM2-135M configuration (finding F2 of
\ the 010A.R review). Pre-flight must reject files whose metadata matches
\ the supported configuration but whose tensor layout does not, must keep
\ a loaded model untouched, and must admit a structurally complete file.
\
\ Engine-level, SmolLM2 process. Fixtures are synthesized by
\ tests/test_model_admission_010a1.py:
\   FB_AD_ZERO         zero tensors (valid dims)
\   FB_AD_MISSING      missing blk.29.ffn_down.weight
\   FB_AD_WRONGDIM     token_embd ne1 changed
\   FB_AD_WRONGFMT     attn_q.weight F32 instead of Q4_0/Q4_1
\   FB_AD_INVALID      a structurally complete valid-layout file (passes)
require ../forthbrain.fs
require load-catch.fs

: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u }
  a u getenv dup 0= if 2drop s" " then ;
: m-smollm2 ( -- a u ) s" FB_ML_SMOLLM2" env-path ;
\ fixed fixture names provided by the driver
: f-zero ( -- a u ) s" FB_AD_ZERO" env-path ;
: f-missing ( -- a u ) s" FB_AD_MISSING" env-path ;
: f-wrongdim ( -- a u ) s" FB_AD_WRONGDIM" env-path ;
: f-wrongfmt ( -- a u ) s" FB_AD_WRONGFMT" env-path ;
: f-invalid ( -- a u ) s" FB_AD_INVALID" env-path ;

: expects-reject ( a u needle-a needle-u -- )
  { a u na nu }
  a u ['] fb-load-check catch-load2 { n }
  n 0= if s" expected preflight to reject" exception throw then
  n error$ na nu search nip nip s" rejection diagnostic missing" check ;

: run-fresh-rejections ( -- )
  ." A1 fresh-process rejection classes" cr
  \ The thrown summary identifies the admission stage; the printed detail
  \ lines name the failing tensor and the exact symptom (missing /
  \ dimension / format) and are asserted driver-side on the transcript.
  f-zero s" required tensor layout" expects-reject
  f-missing s" required tensor layout" expects-reject
  f-wrongdim s" required tensor layout" expects-reject
  f-wrongfmt s" required tensor layout" expects-reject
  \ complete structural layout admits
  f-invalid ['] fb-load-check catch 0= s" valid layout passes preflight" check ;

: run-preservation ( -- )
  ." A2 loaded model survives rejected replacements" cr
  m-smollm2 2048 ['] fb-load catch 0= s" load reference" check
  f-zero s" required tensor layout" expects-reject
  f-missing s" required tensor layout" expects-reject
  f-wrongdim s" required tensor layout" expects-reject
  f-wrongfmt s" required tensor layout" expects-reject
  fb-loaded? s" model preserved through rejections" check
  fb-model-config$ s" smollm2-135m" str= s" preserved classification" check
  fb-model-name$ nip 0> s" preserved name" check
  fb-model-bytes 0> s" preserved working set" check
  fb-close ;

run-fresh-rejections
run-preservation
." MODEL_ADMISSION_010A1_OK" cr
bye
