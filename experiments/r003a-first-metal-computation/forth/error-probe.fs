\ R003.A controlled error/numerical-capability probes.
require metal.fs
0 Value device  0 Value queue  0 Value library
0 Value source-z  0 Value invalid-z  0 Value missing-z

: free-if ( address -- ) dup if free throw else drop then ;
: cleanup ( -- )
  library dup if fbm-release else drop then 0 to library
  missing-z free-if 0 to missing-z
  invalid-z free-if 0 to invalid-z
  source-z free-if 0 to source-z
  queue if device queue metal-close 0 to queue 0 to device then ;

: expect-zero ( handle -- )
  dup if fbm-release ." operation unexpectedly succeeded" cr -2 throw else drop then ;

: show-error ( -- ) metal-error-buffer cstring>sstring type cr ;

: run ( -- )
  metal-open to queue to device
  device 0 metal-error-buffer metal-error-capacity fbm-buffer-create expect-zero
  ." Zero-length buffer correctly rejected: " show-error

  \ MSL has no binary64 scalar type.  Verify the actual runtime compiler rejects
  \ it instead of inferring GPU arithmetic capability from CPU/device names.
  s" kernel void invalid_double(device double *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 1.0; }"
  >z to invalid-z
  device invalid-z 0 metal-error-buffer metal-error-capacity fbm-library-create
  expect-zero
  ." binary64 MSL scalar correctly rejected: " show-error

  s" experiments/r003a-first-metal-computation/metal/kernels.metal"
  load-shader to source-z
  device source-z 0 metal-error-buffer metal-error-capacity fbm-library-create
  dup 0= if show-error -2 throw then to library
  s" r003_no_such_entry" >z to missing-z
  device library missing-z metal-error-buffer metal-error-capacity fbm-pipeline-create
  expect-zero
  ." Missing shader entry correctly rejected: " show-error
  depth 0= fdepth 0= and 0= if ." stack imbalance" cr -2 throw then
  ." R003A_ERROR_CONTRACT_OK" cr ;

: entry ( -- )
  ['] run catch { status } cleanup
  status if ." R003A_ERROR_PROBE_EXIT=" status 0 .r cr 1 (bye) then ;
entry bye
