\ R003.A owner demonstration and focused correctness/measurement harness.
\ Run through the experiment Makefile, not as a production FORTHBrain engine.
require metal.fs
require cpu-reference.fs

: env-int-or ( address length default -- n )
  { default } getenv dup 0= if 2drop default exit then
  0 0 2swap >number nip 0= if d>s else 2drop default then ;

s" R003_M"       64 env-int-or Value dim-m
s" R003_K"      256 env-int-or Value dim-k
s" R003_N"       32 env-int-or Value dim-n
s" R003_B"        2 env-int-or Value dim-b
s" R003_REPEATS"  5 env-int-or Value repeats
s" R003_CSV"      0 env-int-or Value csv-enabled
s" R003_TEST"     0 env-int-or Value test-mode

0 Value device  0 Value queue  0 Value library
0 Value pipe-vector  0 Value pipe-dot  0 Value pipe-gemv  0 Value pipe-gemm
0 Value source-z  0 Value entry-z
0 Value g-a  0 Value g-b  0 Value g-output
0 Value host-a  0 Value host-b  0 Value host-cpu  0 Value host-gpu
0 Value host-first
0 Value a-count  0 Value b-count  0 Value output-count
0 Value a-bytes  0 Value b-bytes  0 Value output-bytes
0 Value opcode  0 Value upload-us  0 Value allocation-us
0 Value allocation-before
0 Value exact-values  0 Value invalid-values
0 Value repeat-errors  0 Value canary-errors  0 Value failures
Create handles 3 cells allot
Create parameters 16 allot
FVariable maximum-absolute  FVariable maximum-relative
FVariable sum-cpu-us  FVariable sum-command-us  FVariable sum-execution-us
FVariable sum-e2e-us  FVariable sum-retrieval-us

: op-name ( op -- address length )
  dup 0= if drop s" vector_add" exit then
  dup 1 = if drop s" dot_product" exit then
  dup 2 = if drop s" dense_gemv" exit then
  drop s" dense_batched_gemm" ;

: selected-operation ( -- op ) \ -1 means all
  s" R003_OP" getenv dup 0= if 2drop -1 exit then
  2dup s" all" compare 0= if 2drop -1 exit then
  2dup s" vector_add" compare 0= if 2drop 0 exit then
  2dup s" dot_product" compare 0= if 2drop 1 exit then
  2dup s" gemv" compare 0= if 2drop 2 exit then
  2dup s" gemm" compare 0= if 2drop 3 exit then
  ." unknown R003_OP: " type cr -1 throw ;

: release-handle ( handle -- ) dup if fbm-release else drop then ;
: release-gbuffer ( handle -- ) dup if fbm-buffer-release else drop then ;
: free-host ( address -- ) dup if free throw else drop then ;

\ Releases every case-owned resource.  Zero values make repeated cleanup safe.
: case-cleanup ( -- )
  g-output release-gbuffer 0 to g-output
  g-b release-gbuffer 0 to g-b
  g-a release-gbuffer 0 to g-a
  host-first free-host 0 to host-first
  host-gpu free-host 0 to host-gpu
  host-cpu free-host 0 to host-cpu
  host-b free-host 0 to host-b
  host-a free-host 0 to host-a ;

\ Releases pipelines before their library, then queue/device and Forth strings.
: global-cleanup ( -- )
  pipe-gemm release-handle 0 to pipe-gemm
  pipe-gemv release-handle 0 to pipe-gemv
  pipe-dot release-handle 0 to pipe-dot
  pipe-vector release-handle 0 to pipe-vector
  library release-handle 0 to library
  entry-z free-host 0 to entry-z
  source-z free-host 0 to source-z
  queue if device queue metal-close 0 to queue 0 to device then ;

: compile-entry ( address length -- pipeline )
  >z to entry-z
  device library entry-z metal-pipeline
  entry-z free throw 0 to entry-z ;

: startup ( -- )
  metal-open to queue to device
  ." === FORTHBrain R003.A: Forth-controlled Metal ===" cr
  device metal-device-info type cr
  s" experiments/r003a-first-metal-computation/metal/kernels.metal"
  load-shader to source-z
  utime drop { started }
  device source-z 0 metal-library to library
  utime drop started - { compile-us }
  utime drop to started
  s" vector_add" compile-entry to pipe-vector
  s" dot_product" compile-entry to pipe-dot
  s" dense_gemv" compile-entry to pipe-gemv
  s" dense_batched_gemm" compile-entry to pipe-gemm
  utime drop started - { pipeline-us }
  ." Runtime MSL compile: " compile-us 0 .r ." us; four pipelines: "
  pipeline-us 0 .r ." us (process-cold; OS shader cache may be warm)." cr
  csv-enabled if
    ." R003STARTUP," compile-us 0 .r ." ," pipeline-us 0 .r cr
  then ;

: validate-dimensions ( -- )
  dim-m 0<= dim-k 0<= dim-n 0<= dim-b 0<= repeats 0<= or or or or if
    ." dimensions and repeats must be positive" cr -2 throw then ;

: set-sizes ( -- )
  opcode 0= opcode 1 = or if
    dim-m dim-k * dup to a-count to b-count
    opcode 0= if a-count else 1 then to output-count
  else opcode 2 = if
    dim-m dim-k * to a-count  dim-k to b-count  dim-m to output-count
  else
    dim-m dim-k * to a-count
    dim-b dim-k * dim-n * to b-count
    dim-b dim-m * dim-n * to output-count
  then then
  a-count 100000000 > b-count 100000000 > or
  output-count 100000000 > or if
    ." R003 safety limit: at most 100000000 elements per buffer" cr -2 throw then
  a-count 4 * to a-bytes  b-count 4 * to b-bytes
  output-count 4 * to output-bytes ;

: fill-a ( address count -- )
  { address count }
  count 0 ?do
    i 131 * 17 + 257 mod 128 - s>f 255e f/
    address i 4 * + sf!
  loop ;

: fill-b ( address count -- )
  { address count }
  count 0 ?do
    i 197 * 29 + 263 mod 127 - s>f 509e f/
    address i 4 * + sf!
  loop ;

: prepare-case ( -- )
  set-sizes
  device fbm-device-current-allocated-size to allocation-before
  utime drop { started }
  device a-bytes metal-buffer to g-a
  device b-bytes metal-buffer to g-b
  device output-bytes 16 + metal-buffer to g-output
  utime drop started - to allocation-us
  a-bytes allocate throw to host-a  b-bytes allocate throw to host-b
  output-bytes allocate throw to host-cpu
  output-bytes allocate throw to host-gpu
  output-bytes allocate throw to host-first
  host-a a-count fill-a  host-b b-count fill-b
  utime drop to started
  host-a g-a fbm-buffer-contents a-bytes move
  host-b g-b fbm-buffer-contents b-bytes move
  utime drop started - to upload-us
  \ Extra shared-buffer bytes are a canary, not output padding used by kernels.
  g-output fbm-buffer-contents output-bytes + 16 $a5 fill
  g-a handles 0 cells + !  g-b handles 1 cells + !
  g-output handles 2 cells + !
  parameters 16 0 fill
  opcode 0= opcode 1 = or if a-count parameters l! then
  opcode 2 = if dim-m parameters l! dim-k parameters 4 + l! then
  opcode 3 = if
    dim-b parameters l!  dim-m parameters 4 + l!
    dim-n parameters 8 + l!  dim-k parameters 12 + l!
  then ;

: current-pipeline ( -- pipeline )
  opcode 0= if pipe-vector exit then
  opcode 1 = if pipe-dot exit then
  opcode 2 = if pipe-gemv exit then
  pipe-gemm ;

\ Forth selects shader, buffers, scalar layout, grid, and workgroup geometry.
: dispatch-current ( -- )
  opcode 0= if
    queue current-pipeline handles 3 parameters 4
    a-count 1 1 256 1 1 metal-dispatch exit
  then
  opcode 1 = if
    queue current-pipeline handles 3 parameters 4
    256 1 1 256 1 1 metal-dispatch exit
  then
  opcode 2 = if
    queue current-pipeline handles 3 parameters 8
    dim-m 1 1 64 1 1 metal-dispatch exit
  then
  queue current-pipeline handles 3 parameters 16
  dim-n dim-m dim-b 8 8 1 metal-dispatch ;

: cpu-current ( -- )
  opcode 0= if host-a host-b host-cpu a-count cpu-vector-add exit then
  opcode 1 = if
    host-a host-b a-count cpu-dot-product host-cpu sf! exit
  then
  opcode 2 = if
    host-a host-b host-cpu dim-m dim-k cpu-dense-gemv exit
  then
  host-a host-b host-cpu dim-b dim-m dim-n dim-k cpu-dense-batched-gemm ;

: retrieve-output ( destination -- )
  g-output fbm-buffer-contents swap output-bytes move ;

: compare-results ( -- )
  0e maximum-absolute f!  0e maximum-relative f!
  0 to exact-values  0 to invalid-values
  output-count 0 ?do
    host-cpu i 4 * + l@  host-gpu i 4 * + l@ = if
      exact-values 1+ to exact-values
    then
    host-cpu i 4 * + sf@ { F: expected }
    host-gpu i 4 * + sf@ { F: actual }
    expected expected f<>  actual actual f<>  or if
      invalid-values 1+ to invalid-values
    else
      expected actual f- fabs
      fdup maximum-absolute f@ fmax maximum-absolute f!
      expected fabs 1e fmax f/ maximum-relative f@ fmax maximum-relative f!
    then
  loop ;

: check-repeatability ( -- )
  output-count 0 ?do
    host-first i 4 * + l@  host-gpu i 4 * + l@ <> if
      repeat-errors 1+ to repeat-errors
    then
  loop ;

: check-canary ( -- )
  16 0 ?do
    g-output fbm-buffer-contents output-bytes + i + c@ $a5 <> if
      canary-errors 1+ to canary-errors
    then
  loop ;

: emit-case-record ( -- )
  csv-enabled 0= if exit then
  ." R003CASE," opcode op-name type ." ," allocation-us 0 .r
  ." ," upload-us 0 .r ." ," g-a fbm-buffer-length 0 .r
  ." ," g-b fbm-buffer-length 0 .r ." ," g-output fbm-buffer-length 0 .r cr ;

: emit-result-record ( repetition cpu-us retrieval-us e2e-us -- )
  { repetition cpu-us retrieval-us e2e-us }
  csv-enabled 0= if exit then
  ." R003CSV," opcode op-name type ." ," repetition 0 .r
  ." ," dim-m 0 .r ." ," dim-k 0 .r ." ," dim-n 0 .r ." ," dim-b 0 .r
  ." ," cpu-us 0 .r ." ," 0 metal-timing f. ." ," 1 metal-timing f.
  ." ," 2 metal-timing f. ." ," 3 metal-timing f. ." ," 4 metal-timing f.
  ." ," retrieval-us 0 .r ." ," e2e-us 0 .r
  ." ," maximum-absolute f@ f. ." ," maximum-relative f@ f.
  ." ," exact-values 0 .r ." ," invalid-values 0 .r
  ." ," repeat-errors 0 .r ." ," canary-errors 0 .r cr ;

: mean-cpu-us ( -- ) ( F: -- us ) sum-cpu-us f@ repeats s>f f/ ;
: mean-command-us ( -- ) ( F: -- us )
  sum-command-us f@ 1000e f* repeats s>f f/ ;
: mean-execution-us ( -- ) ( F: -- us )
  sum-execution-us f@ 1000e f* repeats s>f f/ ;
: mean-e2e-us ( -- ) ( F: -- us ) sum-e2e-us f@ repeats s>f f/ ;

: print-summary ( -- )
  ." Mean CPU " mean-cpu-us 1000e f/ f.
  ." ms | GPU command " mean-command-us 1000e f/ f.
  ." ms | GPU execution " mean-execution-us 1000e f/ f.
  ." ms | GPU end-to-end+read " mean-e2e-us 1000e f/ f. ." ms" cr
  ." Speedup: CPU/GPU-command=" mean-cpu-us mean-command-us f/ f.
  ." CPU/GPU-end-to-end=" mean-cpu-us mean-e2e-us f/ f. cr
  ." Difference: max-abs=" maximum-absolute f@ f.
  ." max-relative=" maximum-relative f@ f.
  ." exact-binary32 =" exact-values 0 .r ." /" output-count 0 .r cr
  csv-enabled if
    ." R003SUMMARY," opcode op-name type ." ," mean-cpu-us f.
    ." ," mean-command-us f. ." ," mean-execution-us f. ." ," mean-e2e-us f. cr
  then ;

: assess-case ( -- )
  0 { bad }
  invalid-values 0<> if 1 to bad then
  repeat-errors 0<> if 1 to bad then
  canary-errors 0<> if 1 to bad then
  opcode 0= if exact-values output-count <> if 1 to bad then then
  opcode 0<> if
    maximum-relative f@ 1e-4 f> if 1 to bad then
    maximum-absolute f@ dim-k s>f 1e-6 f* 1e-5 fmax f> if 1 to bad then
  then
  ." Case result: " bad if ." FAIL" failures 1+ to failures else ." PASS" then
  ." ; repeat-errors=" repeat-errors 0 .r
  ."  canary-errors=" canary-errors 0 .r
  ."  invalid=" invalid-values 0 .r cr
  csv-enabled if
    ." R003TEST," opcode op-name type ." ," dim-m 0 .r ." ," dim-k 0 .r
    ." ," dim-n 0 .r ." ," dim-b 0 .r ." ," bad 0 .r cr
  then ;

\ ( op M K N B repeats -- ); both data and float stacks are balanced on return.
\ The caller transfers all case resources to this word until it returns/throws;
\ safe-case invokes case-cleanup on both normal and exceptional exits.
: run-case ( op M K N B repetition-count -- )
  { selected m k n batch repetition-count }
  selected to opcode  m to dim-m  k to dim-k  n to dim-n
  batch to dim-b  repetition-count to repeats
  validate-dimensions prepare-case
  ." --- " opcode op-name type ." : M=" dim-m 0 .r ."  K=" dim-k 0 .r
  ."  N=" dim-n 0 .r ."  B=" dim-b 0 .r ."  repeats=" repeats 0 .r cr
  ." GPU buffers allocated in " allocation-us 0 .r ." us; host->shared staging "
  upload-us 0 .r ." us; output canary=16 bytes." cr
  emit-case-record
  0 to repeat-errors  0 to canary-errors
  0e sum-cpu-us f!  0e sum-command-us f!  0e sum-execution-us f!
  0e sum-e2e-us f!  0e sum-retrieval-us f!
  cpu-current                    \ CPU warm-up and independent reference
  dispatch-current              \ GPU warm-up, excluded from timed repetitions
  host-first retrieve-output
  repeats 0 ?do
    utime drop { cpu-started }
    cpu-current
    utime drop cpu-started - { cpu-us }
    utime drop { gpu-started }
    dispatch-current
    utime drop gpu-started - { command-plus-call-us }
    host-gpu retrieve-output
    utime drop gpu-started - { e2e-us }
    e2e-us command-plus-call-us - { retrieval-us }
    compare-results check-repeatability check-canary
    cpu-us s>f sum-cpu-us f@ f+ sum-cpu-us f!
    3 metal-timing sum-command-us f@ f+ sum-command-us f!
    4 metal-timing sum-execution-us f@ f+ sum-execution-us f!
    e2e-us s>f sum-e2e-us f@ f+ sum-e2e-us f!
    retrieval-us s>f sum-retrieval-us f@ f+ sum-retrieval-us f!
    i cpu-us retrieval-us e2e-us emit-result-record
  loop
  print-summary assess-case
  case-cleanup
  fbm-live-buffer-count 0= if
    ." Cleanup: all 3 buffer handles released; device allocated bytes "
    allocation-before 0 .r ." -> " device fbm-device-current-allocated-size 0 .r
    ."  (allocator pool may retain pages)." cr
  else
    ." Cleanup FAIL: live bridge buffer count=" fbm-live-buffer-count 0 .r cr
    failures 1+ to failures
  then ;

: safe-case ( op M K N B repetition-count -- )
  ['] run-case catch { status }
  case-cleanup
  status if
    ." Case exception status=" status 0 .r cr
    failures 1+ to failures
  then ;

: run-test-suite ( -- )
  ." === Focused odd-size/boundary/repeatability suite ===" cr
  0 1 1 1 1 2 safe-case
  0 3 1 1 1 2 safe-case
  0 257 1 1 1 2 safe-case
  1 257 1 1 1 2 safe-case
  1 3 33 1 1 2 safe-case
  2 3 33 1 1 2 safe-case
  2 1 32 1 1 2 safe-case
  3 3 33 5 2 2 safe-case
  3 1 1 1 1 2 safe-case ;

: run-selected ( -- )
  validate-dimensions
  selected-operation { selected }
  selected 0< if
    4 0 ?do i dim-m dim-k dim-n dim-b repeats safe-case loop
  else
    selected dim-m dim-k dim-n dim-b repeats safe-case
  then ;

: main ( -- )
  ['] startup catch { startup-status }
  startup-status if
    ." Startup failed status=" startup-status 0 .r cr
    global-cleanup startup-status throw
  then
  test-mode if run-test-suite else run-selected then
  global-cleanup
  depth 0= if else ." data stack leak: " depth 0 .r cr failures 1+ to failures then
  fdepth 0= if else ." float stack leak: " fdepth 0 .r cr failures 1+ to failures then
  failures 0= if
    ." R003A_ALL_OK" cr
  else
    ." R003A_FAILURES=" failures 0 .r cr -3 throw
  then ;

: entry ( -- )
  ['] main catch { main-status }
  global-cleanup case-cleanup
  main-status if ." R003A_EXIT_STATUS=" main-status 0 .r cr 1 (bye) then ;
entry
bye
