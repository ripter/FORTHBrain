\ R003.B/C Q8_0 projection benchmark. This file directly invokes existing
\ CPU implementations; it does not change any production DEFER binding.
require metal.fs
require ../../../src/brain.fs
require ../../../src/batch-ops.fs
require ../../../src/model-native.fs
require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/gemm-native.fs
require ../../../tests/test-paths.fs

: env-int-or ( address length default -- n )
  { default } getenv dup 0= if 2drop default exit then
  0 0 2swap >number nip 0= if d>s else 2drop default then ;
s" R003_NEURAL_REPEATS" 3 env-int-or Value configured-repeats
s" R003_CPU_WORKERS" 8 env-int-or Value configured-cpu-workers
s" R003_NEURAL_TEST" 0 env-int-or Value neural-test-mode
s" R003_ADVERSARIAL" 0 env-int-or Value neural-adversarial
s" R003_NEURAL_CSV" 1 env-int-or Value neural-csv

: neural-mode$ ( -- address length )
  s" R003_NEURAL_MODE" getenv dup 0= if 2drop s" all" then ;

0 Value device  0 Value queue  0 Value library  0 Value pipeline
0 Value source-z  0 Value entry-z
0 Value g-weight  0 Value g-input  0 Value g-output
0 Value weight-host  0 Value input-f32  0 Value input-q8
0 Value output-scalar  0 Value output-native  0 Value output-pool  0 Value output-gpu
0 Value output-first
0 Value nm  0 Value nk  0 Value nb  0 Value nrepeats
0 Value weight-bytes  0 Value input-q8-bytes  0 Value output-bytes
0 Value label-a  0 Value label-u
0 Value scalar-us  0 Value allocation-us  0 Value upload-us
0 Value exact-values  0 Value invalid-values
0 Value gpu-invalid-values  0 Value native-invalid-values  0 Value pool-invalid-values
0 Value repeat-errors  0 Value canary-errors  0 Value failures
Create handles 3 cells allot
Create parameters 16 allot
FVariable maximum-absolute  FVariable maximum-relative
FVariable gpu-maximum-absolute  FVariable gpu-maximum-relative
FVariable native-maximum-absolute  FVariable native-maximum-relative
FVariable pool-maximum-absolute  FVariable pool-maximum-relative
FVariable sum-native-us  FVariable sum-pool-us  FVariable sum-command-us
FVariable sum-execution-us  FVariable sum-e2e-us

: release-handle ( handle -- ) dup if fbm-release else drop then ;
: release-gbuffer ( handle -- ) dup if fbm-buffer-release else drop then ;
: free-host ( address -- ) dup if free throw else drop then ;

: case-cleanup ( -- )
  g-output release-gbuffer 0 to g-output
  g-input release-gbuffer 0 to g-input
  g-weight release-gbuffer 0 to g-weight
  output-first free-host 0 to output-first
  output-gpu free-host 0 to output-gpu
  output-pool free-host 0 to output-pool
  output-native free-host 0 to output-native
  output-scalar free-host 0 to output-scalar
  input-q8 free-host 0 to input-q8
  input-f32 free-host 0 to input-f32 ;

: shape-cleanup ( -- )
  case-cleanup weight-host free-host 0 to weight-host ;

: global-cleanup ( -- )
  shape-cleanup
  pool-active @ if pool-destroy then
  pipeline release-handle 0 to pipeline
  library release-handle 0 to library
  entry-z free-host 0 to entry-z
  source-z free-host 0 to source-z
  brain-open? if brain-close then
  queue if device queue metal-close 0 to queue 0 to device then ;

: startup ( -- )
  metal-open to queue to device
  ." === R003.B/C Q8_0 neural projection (single/eight-worker CPU comparisons) ===" cr
  device metal-device-info type cr
  s" experiments/r003bc-first-hybrid-inference/metal/kernels.metal"
  load-shader to source-z
  s" R003_METAL_KERNEL" getenv dup 0= if 2drop s" q8_0_projection_simd" then
  >z to entry-z
  utime drop { started }
  device source-z 0 metal-library to library
  utime drop started - { compile-us }
  utime drop to started
  device library entry-z metal-pipeline to pipeline
  utime drop started - { pipeline-us }
  ." Q8_0 MSL compile=" compile-us 0 .r ." us pipeline=" pipeline-us 0 .r ." us" cr
  neural-csv if ." R003NEURAL_STARTUP," compile-us 0 .r ." ," pipeline-us 0 .r cr then
  \ Main-thread prewarm required by the existing native ABI modules.
  0 0 0 0 32 gemv-q8_0-q8_0-forth-fused2
  0 0 0 0 0 32 0 gemm-q8_0-q8_0-raw
  ['] gemv-q8_0-q8_0-forth-fused2 pool-q8-kernel !
  ['] gemm-q8_0-q8_0-forth-neon pool-q8-gemm-kernel !
  pool-active @ if pool-destroy then
  configured-cpu-workers pool-init
  ." Persistent native CPU workers=" configured-cpu-workers 0 .r cr ;

: fill-q8-weight ( address blocks -- )
  { address blocks }
  blocks 0 ?do
    address i 34 * + { block }
    i 13 mod 1+ s>f 1000e f/ f>f16 block u16!
    32 0 ?do
      i 5 * j 3 * + 17 mod 8 - block 2 + i + c!
    loop
  loop ;

: adversarial-scale ( block-index -- binary16-bits )
  5 mod case
    0 of $0000 endof  \ exact zero
    1 of $0001 endof  \ smallest positive subnormal
    2 of $1400 endof  \ small normal
    3 of $9400 endof  \ negative small normal (adversarial but finite)
    4 of $1c00 endof  \ second small normal
  endcase ;

\ Fill valid finite Q8_0 bytes with scale and signed-int8 edge cases.
\ ( address block-count salt -- ); no F32/FP stack effect.
: fill-q8-adversarial ( address blocks salt -- )
  { address blocks salt }
  blocks 0 ?do
    address i 34 * + { block }
    i salt + adversarial-scale block u16!
    32 0 ?do
      i 5 * j 3 * + salt + 255 mod 128 - block 2 + i + c!
    loop
  loop ;

: allocate-synthetic-weight ( rows cols -- )
  { rows cols }
  rows to nm  cols to nk
  nk 31 and if ." Q8_0 cols must be a multiple of 32" cr -2 throw then
  nm nk 32 / 34 * * to weight-bytes
  weight-bytes allocate throw to weight-host
  weight-host nm nk 32 / * fill-q8-weight ;

\ Copies one real tensor, then closes the model before any GPU/CPU comparison.
: load-real-weight ( -- )
  fb-test-qwen08b$ 2dup ." Real tensor source model: " type cr
  brain-open
  s" blk.0.ffn_gate.weight" brain-tensor-find { tid }
  tid 0< if ." real Q8_0 tensor not found" cr -2 throw then
  tid brain-tensor-type 8 <> if ." selected tensor is not Q8_0" cr -2 throw then
  tid 1 brain-tensor-ne to nm  tid 0 brain-tensor-ne to nk
  tid brain-tensor-nbytes to weight-bytes
  weight-bytes allocate throw to weight-host
  tid brain-tensor-data drop weight-host weight-bytes move
  ." Copied blk.0.ffn_gate.weight: M=" nm 0 .r ."  K=" nk 0 .r
  ."  Q8_0 bytes=" weight-bytes 0 .r cr
  neural-csv if ." R003NEURAL_TENSOR," nm 0 .r ." ," nk 0 .r ." ," weight-bytes 0 .r cr then
  brain-close ;

: fill-activations ( address count -- )
  { address count }
  count 0 ?do
    i 197 * 29 + 263 mod 127 - s>f 509e f/
    address i 4 * + sf!
  loop ;

: prepare-case ( -- )
  nk 31 and if ." Q8_0 K must be a multiple of 32" cr -2 throw then
  nb nk batch-q8-bytes to input-q8-bytes
  nb nm * 4 * to output-bytes
  utime drop { started }
  device weight-bytes metal-buffer to g-weight
  device input-q8-bytes metal-buffer to g-input
  device output-bytes 16 + metal-buffer to g-output
  utime drop started - to allocation-us
  nb nk * 4 * allocate throw to input-f32
  input-q8-bytes allocate throw to input-q8
  output-bytes allocate throw to output-scalar
  output-bytes allocate throw to output-native
  output-bytes allocate throw to output-pool
  output-bytes allocate throw to output-gpu
  output-bytes allocate throw to output-first
  input-f32 nb nk * fill-activations
  input-f32 input-q8 nb nk quantize-f32>q8_0-batch-default
  neural-adversarial if
    weight-host nm nk 32 / * 0 fill-q8-adversarial
    input-q8 nb nk 32 / * 1 fill-q8-adversarial
  then
  utime drop to started
  weight-host g-weight fbm-buffer-contents weight-bytes move
  input-q8 g-input fbm-buffer-contents input-q8-bytes move
  utime drop started - to upload-us
  g-output fbm-buffer-contents output-bytes + 16 $a5 fill
  g-weight handles 0 cells + !  g-input handles 1 cells + !
  g-output handles 2 cells + !
  parameters 16 0 fill
  nb parameters l!  nm parameters 4 + l!  nk parameters 8 + l! ;

: cpu-scalar ( -- )
  weight-host input-q8 output-scalar nb nm nk matmul-q8_0-q8_0-scalar ;

: cpu-native ( -- )
  nb 1 = if
    weight-host input-q8 output-native nm nk gemv-q8_0-q8_0-forth-fused2
  else
    weight-host input-q8 output-native nb nm nk nm gemm-q8_0-q8_0-raw
  then ;

: cpu-pool ( -- )
  weight-host input-q8 output-pool nb nm nk pool-gemm-q8_0 ;

: dispatch-current ( -- )
  entry-z cstring>sstring s" q8_0_projection_simd" str= if
    queue pipeline handles 3 parameters 16 nm 32 * nb 1 32 1 1 metal-dispatch
  else
    queue pipeline handles 3 parameters 16 nm nb 1 64 1 1 metal-dispatch
  then ;

: retrieve-output ( destination -- )
  g-output fbm-buffer-contents swap output-bytes move ;

\ Standalone finite check (this harness does not load the server math helpers).
\ ( F: r -- flag ); rejects both NaN and infinities without external libraries.
: neural-finite? ( F: r -- flag )
  fdup fdup f= if
    fabs 1e300 f<
  else
    fdrop false
  then ;

: compare-pair ( reference actual count -- )
  { reference actual count }
  0e maximum-absolute f!  0e maximum-relative f!
  0 to exact-values  0 to invalid-values
  count 0 ?do
    reference i 4 * + l@ actual i 4 * + l@ = if exact-values 1+ to exact-values then
    reference i 4 * + sf@ { F: expected }
    actual i 4 * + sf@ { F: actual-value }
    expected neural-finite? 0= actual-value neural-finite? 0= or if
      invalid-values 1+ to invalid-values
    else
      expected actual-value f- fabs
      fdup maximum-absolute f@ fmax maximum-absolute f!
      expected fabs 1e fmax f/ maximum-relative f@ fmax maximum-relative f!
    then
  loop ;

: check-repeatability ( -- )
  nb nm * 0 ?do
    output-first i 4 * + l@ output-gpu i 4 * + l@ <> if
      repeat-errors 1+ to repeat-errors
    then
  loop ;

: check-canary ( -- )
  16 0 ?do
    g-output fbm-buffer-contents output-bytes + i + c@ $a5 <> if
      canary-errors 1+ to canary-errors
    then
  loop ;

: mean-native-us ( -- ) ( F: -- us ) sum-native-us f@ nrepeats s>f f/ ;
: mean-pool-us ( -- ) ( F: -- us ) sum-pool-us f@ nrepeats s>f f/ ;
: mean-command-us ( -- ) ( F: -- us )
  sum-command-us f@ 1000e f* nrepeats s>f f/ ;
: mean-execution-us ( -- ) ( F: -- us )
  sum-execution-us f@ 1000e f* nrepeats s>f f/ ;
: mean-e2e-us ( -- ) ( F: -- us ) sum-e2e-us f@ nrepeats s>f f/ ;

: emit-case-record ( -- )
  neural-csv 0= if exit then
  ." R003NEURAL_CASE," label-a label-u type ." ," nm 0 .r ." ," nk 0 .r
  ." ," nb 0 .r ." ," weight-bytes 0 .r ." ," scalar-us 0 .r
  ." ," allocation-us 0 .r ." ," upload-us 0 .r cr ;

: emit-result ( repetition native-us pool-us retrieval-us e2e-us -- )
  { repetition native-us pool-us retrieval-us e2e-us }
  neural-csv 0= if exit then
  ." R003NEURAL," label-a label-u type ." ," repetition 0 .r
  ." ," nm 0 .r ." ," nk 0 .r ." ," nb 0 .r ." ," native-us 0 .r
  ." ," pool-us 0 .r ." ," 0 metal-timing f. ." ," 1 metal-timing f. ." ," 2 metal-timing f.
  ." ," 3 metal-timing f. ." ," 4 metal-timing f.
  ." ," retrieval-us 0 .r ." ," e2e-us 0 .r
  ." ," gpu-maximum-absolute f@ f. ." ," gpu-maximum-relative f@ f.
  ." ," native-maximum-absolute f@ f. ." ," native-maximum-relative f@ f.
  ." ," pool-maximum-absolute f@ f. ." ," pool-maximum-relative f@ f.
  ." ," exact-values 0 .r ." ," invalid-values 0 .r
  ." ," repeat-errors 0 .r ." ," canary-errors 0 .r cr ;

: assess-case ( -- )
  0 { bad }
  invalid-values 0<> repeat-errors 0<> or canary-errors 0<> or if 1 to bad then
  gpu-maximum-relative f@ 1e-4 f> if 1 to bad then
  gpu-maximum-absolute f@ nk s>f 1e-5 f* 1e-4 fmax f> if 1 to bad then
  native-maximum-relative f@ 1e-4 f> if 1 to bad then
  native-maximum-absolute f@ nk s>f 1e-5 f* 1e-4 fmax f> if 1 to bad then
  pool-maximum-relative f@ 1e-4 f> if 1 to bad then
  pool-maximum-absolute f@ nk s>f 1e-5 f* 1e-4 fmax f> if 1 to bad then
  ." Case result: " bad if ." FAIL" failures 1+ to failures else ." PASS" then
  ."  repeat=" repeat-errors 0 .r ."  canary=" canary-errors 0 .r
  ."  invalid=" invalid-values 0 .r cr
  neural-csv if
    ." R003NEURAL_TEST," label-a label-u type ." ," nm 0 .r ." ," nk 0 .r
    ." ," nb 0 .r ." ," bad 0 .r cr
  then ;

: print-summary ( -- )
  ." Mean native-CPU " mean-native-us 1000e f/ f.
  ." ms | pool-CPU " mean-pool-us 1000e f/ f.
  ." ms | GPU command " mean-command-us 1000e f/ f.
  ." ms | GPU execution " mean-execution-us 1000e f/ f.
  ." ms | GPU e2e+read " mean-e2e-us 1000e f/ f. ." ms" cr
  ." Speedup native/GPU-command=" mean-native-us mean-command-us f/ f.
  ." native/GPU-e2e=" mean-native-us mean-e2e-us f/ f. cr
  ." GPU vs binary64-reference: max-abs=" gpu-maximum-absolute f@ f.
  ." max-rel=" gpu-maximum-relative f@ f.
  ." | native vs reference max-abs=" native-maximum-absolute f@ f. cr
  neural-csv if
    ." R003NEURAL_SUMMARY," label-a label-u type ." ," mean-native-us f.
    ." ," mean-pool-us f. ." ," mean-command-us f. ." ," mean-execution-us f. ." ," mean-e2e-us f. cr
  then ;

\ ( label-a label-u batch repetitions -- ); weight-host/weight-bytes/nm/nk are
\ shape inputs owned by caller.  All case-owned handles are released on return.
: run-case ( label-a label-u batch repetitions -- )
  { la lu batch repetition-count }
  la to label-a lu to label-u batch to nb repetition-count to nrepeats
  prepare-case
  ." --- " label-a label-u type ."  M=" nm 0 .r ."  K=" nk 0 .r
  ."  B=" nb 0 .r ."  repeats=" nrepeats 0 .r cr
  ." GPU allocation=" allocation-us 0 .r ." us; weight+Q8 host->shared="
  upload-us 0 .r ." us" cr
  utime drop { started } cpu-scalar utime drop started - to scalar-us
  ." Portable binary64 reference (untimed warmup plus one timed call)="
  scalar-us 0 .r ." us" cr
  emit-case-record
  0 to repeat-errors 0 to canary-errors
  0e sum-native-us f! 0e sum-pool-us f! 0e sum-command-us f! 0e sum-execution-us f! 0e sum-e2e-us f!
  cpu-native cpu-pool dispatch-current output-first retrieve-output
  nrepeats 0 ?do
    utime drop to started cpu-native utime drop started - { native-us }
    utime drop to started cpu-pool utime drop started - { pool-us }
    utime drop to started dispatch-current
    utime drop started - { command-call-us }
    output-gpu retrieve-output utime drop started - { e2e-us }
    e2e-us command-call-us - { retrieval-us }
    output-scalar output-gpu nb nm * compare-pair
    maximum-absolute f@ gpu-maximum-absolute f!
    maximum-relative f@ gpu-maximum-relative f!
    invalid-values to gpu-invalid-values
    output-scalar output-native nb nm * compare-pair
    maximum-absolute f@ native-maximum-absolute f!
    maximum-relative f@ native-maximum-relative f!
    invalid-values to native-invalid-values
    output-scalar output-pool nb nm * compare-pair
    maximum-absolute f@ pool-maximum-absolute f!
    maximum-relative f@ pool-maximum-relative f!
    invalid-values to pool-invalid-values
    gpu-invalid-values native-invalid-values + pool-invalid-values + to invalid-values
    check-repeatability check-canary
    native-us s>f sum-native-us f@ f+ sum-native-us f!
    pool-us s>f sum-pool-us f@ f+ sum-pool-us f!
    3 metal-timing sum-command-us f@ f+ sum-command-us f!
    4 metal-timing sum-execution-us f@ f+ sum-execution-us f!
    e2e-us s>f sum-e2e-us f@ f+ sum-e2e-us f!
    i native-us pool-us retrieval-us e2e-us emit-result
  loop
  print-summary assess-case case-cleanup
  fbm-live-buffer-count 0<> if
    ." Cleanup FAIL live buffers=" fbm-live-buffer-count 0 .r cr
    failures 1+ to failures
  then ;

: safe-case ( label-a label-u batch repetitions -- )
  ['] run-case catch { status } case-cleanup
  status if ." Case exception=" status 0 .r cr failures 1+ to failures then ;

: run-real ( -- )
  load-real-weight
  s" real-0.8B-ffn-gate" 1 configured-repeats safe-case
  s" real-0.8B-ffn-gate" 2 configured-repeats safe-case
  s" real-0.8B-ffn-gate" 4 configured-repeats safe-case
  s" real-0.8B-ffn-gate" 8 configured-repeats safe-case
  shape-cleanup ;

: run-controls ( -- )
  64 256 allocate-synthetic-weight
  s" synthetic-control" 1 configured-repeats safe-case
  s" synthetic-control" 2 configured-repeats safe-case
  shape-cleanup ;

: run-large ( -- )
  6144 5120 allocate-synthetic-weight
  s" synthetic-27B-attn-gate-shape" 1 configured-repeats safe-case
  s" synthetic-27B-attn-gate-shape" 2 configured-repeats safe-case
  s" synthetic-27B-attn-gate-shape" 4 configured-repeats safe-case
  s" synthetic-27B-attn-gate-shape" 8 configured-repeats safe-case
  shape-cleanup ;

: run-selected-neural ( -- )
  neural-test-mode if run-controls exit then
  neural-mode$ { mode-a mode-u }
  mode-a mode-u s" large" compare 0= if run-large exit then
  mode-a mode-u s" real" compare 0= if run-real exit then
  mode-a mode-u s" controls" compare 0= if run-controls exit then
  mode-a mode-u s" all" compare 0= if run-controls run-real run-large exit then
  ." unknown R003_NEURAL_MODE: " mode-a mode-u type cr -2 throw ;

: main ( -- )
  ['] startup catch { status }
  status if global-cleanup ." startup status=" status 0 .r cr status throw then
  run-selected-neural
  global-cleanup
  depth 0= if else ." data stack leak=" depth 0 .r cr failures 1+ to failures then
  fdepth 0= if else ." float stack leak=" fdepth 0 .r cr failures 1+ to failures then
  failures 0= if ." R003A_NEURAL_OK" cr else
    ." R003A_NEURAL_FAILURES=" failures 0 .r cr -3 throw then ;

: entry ( -- )
  ['] main catch { status } global-cleanup
  status if ." R003A_NEURAL_EXIT=" status 0 .r cr 1 (bye) then ;
entry bye
