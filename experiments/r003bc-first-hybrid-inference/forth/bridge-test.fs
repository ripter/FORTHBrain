\ Model-free Metal ABI validation: invalid parameters, lifetime and stack balance.
require metal.fs

0 Value bt-device  0 Value bt-queue  0 Value bt-library  0 Value bt-pipeline
0 Value bt-source  0 Value bt-entry
: check ( flag -- ) 0= if s" R003BC bridge-test assertion" exception throw then ;
: release-bt ( handle -- ) ?dup if fbm-release then ;
: free-bt ( addr -- ) ?dup if free drop then ;
: bt-cleanup ( -- )
  bt-pipeline release-bt 0 to bt-pipeline
  bt-library release-bt 0 to bt-library
  bt-entry free-bt 0 to bt-entry
  bt-source free-bt 0 to bt-source
  bt-queue if bt-device bt-queue metal-close then
  0 to bt-queue 0 to bt-device ;
: invalid-zero-buffer ( -- ) bt-device 0 metal-buffer drop ;
: invalid-zero-grid ( -- )
  bt-queue bt-pipeline 0 0 0 0 0 1 1 32 1 1 metal-dispatch ;

: bridge-test-main ( -- )
  metal-open to bt-queue to bt-device
  bt-device metal-device-name s" Apple M3 Max" str= check
  ['] invalid-zero-buffer catch 0<> check
  fbm-live-buffer-count 0= check
  32 0 ?do
    bt-device 256 metal-buffer { buffer }
    buffer fbm-buffer-length 256 = check
    buffer fbm-buffer-contents 0<> check
    buffer fbm-buffer-release
    fbm-live-buffer-count 0= check
  loop
  s" experiments/r003bc-first-hybrid-inference/metal/kernels.metal"
  load-shader to bt-source
  s" q8_0_projection_fused2" >z to bt-entry
  bt-device bt-source 0 metal-library to bt-library
  bt-device bt-library bt-entry metal-pipeline to bt-pipeline
  ['] invalid-zero-grid catch 0<> check
  fbm-live-buffer-count 0= check
  bt-cleanup
  depth 0= check  fdepth 0= check
  ." R003BC_BRIDGE_TEST_OK" cr ;

: bridge-test-entry ( -- )
  ['] bridge-test-main catch { status }
  bt-cleanup
  status 0<> if
    ." R003BC_BRIDGE_TEST_ERROR=" status 0 .r ."  " status error$ type cr
    1 (bye)
  then ;
bridge-test-entry
bye
