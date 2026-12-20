\ Focused shared-engine regression for R003.B/C backend selection and fallback.
require ../../../forthbrain.fs
require ../../../tests/test-paths.fs

: check ( flag -- ) 0= if s" R003BC backend-test assertion" exception throw then ;
: enable-reuse ( -- ) true fb-set-state-reuse ;
: two-tokens ( -- ) fb-sampler-greedy s" Hello" 2 fb-generate-text drop ;
: call-q8-projection ( W X Y M K -- )
  s" op-matvec-q8_0" find-name ?dup if
    name>interpret defer@ execute
  else
    s" Q8 projection operation unavailable" exception throw
  then ;

0 Value bad-w  0 Value bad-x  0 Value bad-y
: invalid-q8-call ( -- ) bad-w bad-x bad-y 1 1 call-q8-projection ;
: test-invalid-shape ( -- )
  34 allocate throw to bad-w  34 allocate throw to bad-x
  4 allocate throw to bad-y
  bad-w 34 0 fill  bad-x 34 0 fill  bad-y 4 $a5 fill
  ['] invalid-q8-call catch 0<> check
  bad-y l@ $a5a5a5a5 = check
  fb-cpu-q8-projection-calls 0= check
  bad-w free throw  bad-x free throw  bad-y free throw
  0 to bad-w 0 to bad-x 0 to bad-y ;

: backend-test-main ( -- )
  fb-use-native
  fb-test-qwen08b$ 128 fb-load
  false fb-set-state-reuse
  two-tokens
  fb-use-metal
  fb-state-reuse? 0= check
  fb-cache-valid? 0= check
  ['] enable-reuse catch 0<> check
  fb-gpu-projection-calls 0= check
  two-tokens
  fb-gpu-projection-calls 0> check
  fb-gpu-weight-buffers 0> check
  ." R003BC_TEST stage=invalid-shape" cr
  test-invalid-shape
  ." R003BC_TEST stage=invalid-shape-ok" cr
  fb-use-native
  fb-cache-valid? 0= check
  two-tokens
  fb-use-metal
  two-tokens
  fb-close
  fb-gpu-live-buffers 0= check
  depth 0= check  fdepth 0= check
  ." R003BC_BACKEND_TEST_OK" cr ;

: backend-test-entry ( -- )
  ['] backend-test-main catch { status }
  fb-loaded? if ['] fb-close catch drop then
  status 0<> if
    ." R003BC_BACKEND_TEST_ERROR=" status 0 .r ."  " status error$ type cr
    1 (bye)
  then ;
backend-test-entry
bye
