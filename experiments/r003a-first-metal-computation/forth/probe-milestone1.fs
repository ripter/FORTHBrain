\ R003.A minimal executable interface/vector-add probe.
require metal.fs

0 Value device  0 Value queue  0 Value library  0 Value pipeline
0 Value source-z  0 Value entry-z
0 Value lhs  0 Value rhs  0 Value output
Create handles 3 cells allot
Create parameters 4 allot

: release-object ( handle -- ) dup if fbm-release then ;
: release-buffer ( handle -- ) dup if fbm-buffer-release then ;
: cleanup ( -- )
  pipeline release-object  0 to pipeline
  library release-object  0 to library
  output release-buffer  0 to output
  rhs release-buffer  0 to rhs
  lhs release-buffer  0 to lhs
  entry-z if entry-z free throw 0 to entry-z then
  source-z if source-z free throw 0 to source-z then
  queue if device queue metal-close 0 to queue 0 to device then ;

: run ( -- )
  depth 0= if else ." initial data stack not empty" cr -2 throw then
  fdepth 0= if else ." initial float stack not empty" cr -2 throw then
  metal-open to queue to device
  ." GPU device capabilities (actual MTLDevice queries):" cr
  device metal-device-info type cr
  device 8 4 * metal-buffer to lhs
  device 8 4 * metal-buffer to rhs
  device 8 4 * metal-buffer to output
  lhs fbm-buffer-contents  rhs fbm-buffer-contents
  8 0 do
    i s>f 0.5e f* over i 4 * + sf!
    i s>f 0.25e f* dup i 4 * + sf!
  loop 2drop
  s" experiments/r003a-first-metal-computation/metal/kernels.metal"
  load-shader to source-z
  s" vector_add" >z to entry-z
  utime drop device source-z 0 metal-library to library utime drop swap -
  ." runtime shader compile: " . ." us" cr
  utime drop device library entry-z metal-pipeline to pipeline utime drop swap -
  ." pipeline creation:       " . ." us" cr
  ." max threads/group=" pipeline fbm-pipeline-max-threads .
  ." execution width=" pipeline fbm-pipeline-execution-width . cr
  lhs handles 0 cells + !  rhs handles 1 cells + !
  output handles 2 cells + !  8 parameters l!
  queue pipeline handles 3 parameters 4 8 1 1 8 1 1 metal-dispatch
  ." vector_add GPU result:" cr
  output fbm-buffer-contents 8 0 do dup i 4 * + sf@ f. loop drop cr
  ." timings ms: encode=" 0 metal-timing f.
  ." commit=" 1 metal-timing f. ." wait=" 2 metal-timing f.
  ." cpu-total=" 3 metal-timing f. ." gpu=" 4 metal-timing f. cr
  depth 0= if else ." final data stack not empty: " depth . cr -3 throw then
  fdepth 0= if else ." final float stack not empty: " fdepth . cr -3 throw then
  ." R003A_M1_OK" cr ;

: main ( -- )
  ['] run catch { status }
  cleanup
  status if ." R003A_M1_FAILED status=" status . cr status throw then ;
main
bye
