\ Run with FORTHBRAIN_METAL_FAIL=dispatch. Verifies failed GPU work cannot
\ silently leave reusable partially updated neural state or live GPU buffers.
require ../../../forthbrain.fs
require ../../../tests/test-paths.fs

: check ( flag -- ) 0= if s" R003BC failure-state assertion" exception throw then ;
: fail-generation ( -- ) fb-sampler-greedy s" Hello" 2 fb-generate-text drop ;

: failure-test-main ( -- )
  fb-use-metal
  fb-test-qwen08b$ 128 fb-load
  ['] fail-generation catch { status }
  status 0<> check
  fb-cache-valid? 0= check
  fb-close
  fb-gpu-live-buffers 0= check
  depth 0= check  fdepth 0= check
  ." R003BC_FAILURE_STATE_OK" cr ;

: failure-test-entry ( -- )
  ['] failure-test-main catch { status }
  fb-loaded? if ['] fb-close catch drop then
  status 0<> if
    ." R003BC_FAILURE_STATE_ERROR=" status 0 .r ."  " status error$ type cr
    1 (bye)
  then ;
failure-test-entry
bye
