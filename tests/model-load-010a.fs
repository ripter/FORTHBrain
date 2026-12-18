\ 010A — durable unified model loading tests (engine level, model-free + SmolLM2).
\
\ Exercises fb-load / fb-load-check: path forms (absolute, relative, ~, spaces),
\ architecture identification, configuration classification, failure
\ diagnostics (missing file, invalid GGUF, unsupported architecture,
\ unsupported configuration, tokenizer mismatch, cross-package refusal, swap
\ failure), failed-load recovery and model replacement. The candidate files
\ for the diagnostic branches are synthetic GGUF skeletons prepared by
\ tests/test_model_load_010a.py (which also creates the symlinks).
require ../forthbrain.fs
require load-catch.fs

\ Ambient-stack hygiene: a cold libcc cache can leave garbage below the
\ script's own data while its ABI modules compile at require time; purge
\ both stacks so argument passing is deterministic.
: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: expects-fail ( a u n -- )   \ load must throw
  { a u n }
  a u n ['] fb-load catch-load3 0<> s" expected this load to fail" check ;
: expects-check-fail ( a u -- )   \ pre-flight must throw
  ['] fb-load-check catch-load2 0<> s" expected this pre-flight to fail" check ;
\ Pre-flight must throw and the diagnostic message must contain the needle.
: expects-check-fail-msg ( a u needle-a needle-u -- )
  { a u na nu }
  a u ['] fb-load-check catch-load2 { n }
  n 0= if s" expected this pre-flight to fail" exception throw then
  n error$ na nu search nip nip s" diagnostic message missing" check ;
: env-path { a u }
  a u getenv dup 0= if 2drop s" " then ;

\ ---- fixture paths (all provided by the python driver) ---------------------
: m-smollm2 ( -- a u ) s" FB_ML_SMOLLM2" env-path ;
: m-badmagic ( -- a u ) s" FB_ML_BAD_MAGIC" env-path ;
: m-badarch ( -- a u ) s" FB_ML_BAD_ARCH" env-path ;
: m-tokmismatch ( -- a u ) s" FB_ML_TOK_MISMATCH" env-path ;
: m-tilde ( -- a u ) s" FB_ML_TILDE" env-path ;
: m-spaced ( -- a u ) s" FB_ML_SPACED" env-path ;
: m-longpath ( -- a u ) s" FB_ML_LONGPATH" env-path ;
: m-qwen08 ( -- a u ) s" FB_ML_QWEN08" env-path ;

: check-load ( a u n -- )
  { a u n }
  a u n ['] fb-load catch 0= s" fb-load should succeed" check ;
: check-load-check ( a u -- )
  ['] fb-load-check catch 0= s" fb-load-check should succeed" check ;

: check-info ( -- )
  fb-loaded? s" loaded" check
  fb-support-class 1 = s" support class" check
  fb-support-class$ s" supported" str= s" support class name" check
  fb-model-config$ s" smollm2-135m" str= s" config id" check
  fb-model-architecture$ s" llama" str= s" architecture" check
  fb-model-name$ nip 0> s" model name" check
  fb-model-quant$ s" q4_0=" search nip nip s" quant summary" check
  fb-model-bytes 0> s" working set" check ;

: gen-smoke ( -- )
  fb-sampler-greedy
  s" Hello" 4 ['] fb-generate-text catch 0= s" generation" check
  fb-last-token-count 1 >= s" generated tokens" check ;

: run-path-forms ( -- )
  \ absolute path (env provides an absolute path)
  m-smollm2 check-load-check
  m-smollm2 2048 check-load
  check-info
  gen-smoke
  fb-close
  fb-loaded? 0= s" closed" check
  \ relative path
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 2048 check-load
  fb-model-config$ s" smollm2-135m" str= s" relative path load" check
  fb-close
  \ home-directory path (~ expansion with the driver-provided HOME)
  m-tilde 2048 check-load
  fb-model-config$ s" smollm2-135m" str= s" tilde path load" check
  fb-close
  \ path with spaces
  m-spaced 2048 check-load
  fb-model-config$ s" smollm2-135m" str= s" spaced path load" check
  fb-close ;

\ The qwen35-architecture configuration diagnostics live in
\ tests/model-load-qwen35-diag-010a.fs: including the qwen35 package in this
\ process would load the native backend first, which the legacy
\ kv-cache/kv-cache-native include ordering (src/kv-cache.fs:482) only tolerates
\ when the SmolLM2 package is included first. Keeping the two package
\ families in separate processes also matches the one-package-per-process
\ loading rule.
: run-failure-diagnostics ( -- )
  \ each pre-flight failure names its category; run twice to prove the
  \ diagnostics are stable (no state contamination)
  2 0 ?do
    m-badmagic s" invalid magic" expects-check-fail-msg
    m-badarch s" unsupported model architecture" expects-check-fail-msg
    m-tokmismatch s" tokenizer metadata does not match" expects-check-fail-msg
    s" /dev/null/no/such/model.gguf" s" file not found" expects-check-fail-msg
  loop ;

: run-preservation ( -- )
  \ load the reference Brain, then fail every pre-flight: the loaded model
  \ and its classification must survive.
  m-smollm2 2048 check-load
  \ cross-package refusal: real qwen35-0.8b file while smollm2 is selected
  m-qwen08 expects-check-fail
  fb-loaded? s" cross-package refusal preserved the model" check
  m-badmagic expects-check-fail
  m-badarch expects-check-fail
  m-tokmismatch expects-check-fail
  s" /no/such/model.gguf" expects-check-fail
  fb-loaded? s" model preserved through failures" check
  fb-model-config$ s" smollm2-135m" str= s" preserved classification" check
  fb-close ;

: run-recovery ( -- )
  \ a failed load must leave a clean unloaded state, then a good load works.
  m-badmagic 2048 expects-fail
  fb-loaded? 0= s" clean unloaded after failed load" check
  brain-open? 0= s" no Brain mapped after failed load" check
  m-smollm2 2048 check-load
  fb-close
  \ swap-phase failure (cgen rejects max-seq > 4096 after a passing check):
  \ the engine must return to a clean unloaded state.
  m-smollm2 5000 expects-fail
  fb-loaded? 0= s" clean unloaded after swap failure" check
  brain-open? 0= s" no Brain mapped after swap failure" check
  m-smollm2 2048 check-load
  gen-smoke
  fb-close ;

: run-replacement ( -- )
  m-smollm2 2048 check-load
  m-smollm2 2048 check-load
  fb-model-config$ s" smollm2-135m" str= s" replacement config" check
  fb-close ;

: run-path-guards ( -- )
  m-longpath expects-check-fail
  s"     " expects-check-fail
  s" ~nosuchuser/x" expects-check-fail ;

: run-info-surface ( -- )
  m-smollm2 2048 check-load
  fb-info
  fb-close ;

\ Diagnostics first: no package has been selected in this process yet, so the
\ qwen35-architecture fixtures reach the configuration gate (once smollm2 is
\ selected they would be refused earlier by the one-package-per-process rule,
\ which run-preservation exercises deliberately).
run-failure-diagnostics
run-path-forms
run-preservation
run-recovery
run-replacement
run-path-guards
run-info-surface
." MODEL_LOAD_010A_OK" cr
bye
