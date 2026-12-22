\ R003.F.4C.2 — fixture-driven DeltaNet comparison (GPU vs incumbent NEON).
\
\ Reads a binary fixture (layout in tools/delta_model.py), runs it through the
\ Metal kernel in *chunks* (the GPU owns the persistent recurrent stbuf across
\ every chunk; no CPU stbuf is uploaded between chunks), runs the incumbent
\ native CPU contract once per token, writes a binary results file and prints
\ element-level differences, repeatability and resource counters.
\
\ Environment:
\   R4C2_FIXTURE   input fixture path   (required)
\   R4C2_RESULTS   results path         (default build/tmp/r003f4c2/fixture-results.bin)
\   R4C2_SHADER    Metal source path    (default: this experiment's merged shader)
\   R4C2_PIPELINE  kernel entry name    (default ssm_delta_f32_exact)
\   R4C2_CHUNK     chunk split, e.g. "1 2 2" (default: one chunk holding all B)
\   R4C2_REPEAT    "1" re-runs the whole GPU sequence after a stbuf re-upload
\
\ Run from the repository root:
\   MTL_DEBUG_LAYER=1 FORTHBRAIN_LIBDIR=build/tmp/r003f4c2/lib \
\     R4C2_FIXTURE=<path> ~/local/gforth-1.0.2/bin/gforth-fast \
\     experiments/r003f4c2-metal-deltanet-qualification/forth/qualify-delta-fixture.fs

require ../../../src/qwen35-recurrent.fs
require ../../../src/ssm-native.fs
require ../../../src/elementwise-native.fs
require ../../../src/kernel-contract.fs
require ../../r003f4c-metal-deltanet-conv1d/forth/metal.fs
require ../../r003f4c-metal-deltanet-conv1d/forth/metal-exec-graph.fs

0 Value dev      0 Value lib      0 Value src-z    0 Value p-delta  0 Value ctx
0 Value bt       0 Value nv       0 Value nk       0 Value sk
0 Value vstr     0 Value vco      0 Value qks      0 Value key-dim
0 Value qk       0 Value vv       0 Value dec      0 Value bet
0 Value stbuf    0 Value st-ref   0 Value st-pristine
0 Value ogpu     0 Value ogpu2    0 Value sgpu     0 Value sgpu2
0 Value ocpu     0 Value scpu
0 Value nchunks
0 Value repflag

Create hbuf 8 cells allot
Create chunk-arr 64 cells allot

: env-or ( ca cu da du -- addr u )
  { ca cu da du | a u }
  ca cu getenv to u to a
  u 0= if da du else a u then ;

: report-diffs ( a b n -- nd ) { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

: parse-chunks ( c-addr u -- )
  { a u | p c val have }
  0 to nchunks  0 to val  0 to have  a to p  a u + to c
  begin
    p c < while
      p c@ dup bl = swap [char] , = or if
        have if val chunk-arr nchunks cells + ! nchunks 1+ to nchunks
               0 to have 0 to val then
      else
        p c@ [char] 0 - val 10 * + to val  1 to have
      then
      p 1+ to p
  repeat
  have if val chunk-arr nchunks cells + ! nchunks 1+ to nchunks then ;

\ Execute all tokens on the GPU, one command buffer per chunk.  The
\ persistent recurrent stbuf is uploaded exactly once per call (inside main)
\ and stays GPU-owned across chunks.
: run-gpu-chunks ( -- )
  { | t0 b }
  0 to t0
  nchunks 0 ?do
    chunk-arr i cells + @ to b
    ctx 0 qk  t0 qks * 4 * +   b qks * 4 *  gx-upload-slot
    ctx 1 vv  t0 vstr * 4 * +  b vstr * 4 * gx-upload-slot
    ctx 2 dec t0 nv * 8 * +    b nv * 8 *   gx-upload-slot
    ctx 3 bet t0 nv * 4 * +    b nv * 4 *   gx-upload-slot
    ctx 1 gx-begin
    ctx p-delta 0 0 1 2 3 4 b nv nk sk vstr vco gx-rec-ssm-delta
    ctx gx-sync
    ctx 4 ogpu t0 nv * sk * 4 * + b nv * sk * 4 * gx-download-slot
    t0 b + to t0
  loop ;

: main ( -- )
  { | d0 fd0 fix res pa pu pz fd n-bytes fix-a fix-u
      out-diffs st-diffs rep-out rep-st ca cu repflag }
  depth to d0 fdepth to fd0
  0 to rep-out  0 to rep-st

  s" R4C2_FIXTURE" getenv dup 0= if drop
    s" R4C2_FIXTURE not set" type cr 1 (bye) then
  2dup to fix-u to fix-a 2drop
  fix-a fix-u slurp-file to n-bytes to fix
  n-bytes 40 < if s" fixture too short" type cr 1 (bye) then
  fix l@ $32433446 <> if s" fixture magic mismatch" type cr 1 (bye) then
  fix 4 +  l@ to bt
  fix 8 +  l@ to nv
  fix 12 + l@ to nk
  fix 16 + l@ to sk
  fix 20 + l@ to vstr
  fix 24 + l@ to vco
  fix 28 + l@ to qks
  nk sk * to key-dim

  bt qks * 4 * allocate throw to qk
  bt vstr * 4 * allocate throw to vv
  bt nv * 8 * allocate throw to dec
  bt nv * 4 * allocate throw to bet
  nv sk * sk * 4 * allocate throw to stbuf
  nv sk * sk * 4 * allocate throw to st-ref
  nv sk * sk * 4 * allocate throw to st-pristine
  bt nv * sk * 4 * allocate throw to ogpu
  bt nv * sk * 4 * allocate throw to ogpu2
  nv sk * sk * 4 * allocate throw to sgpu
  nv sk * sk * 4 * allocate throw to sgpu2
  bt nv * sk * 4 * allocate throw to ocpu
  nv sk * sk * 4 * allocate throw to scpu

  fix 32 +                          qk bt qks * 4 * move
  fix 32 + bt qks * 4 * +            vv bt vstr * 4 * move
  fix 32 + bt qks * 4 * + bt vstr * 4 * +   dec bt nv * 8 * move
  fix 32 + bt qks * 4 * + bt vstr * 4 * + bt nv * 8 * +   bet bt nv * 4 * move
  fix 32 + bt qks * 4 * + bt vstr * 4 * + bt nv * 8 * + bt nv * 4 * +
       stbuf nv sk * sk * 4 * move
  stbuf st-pristine nv sk * sk * 4 * move

  \ --- incumbent CPU reference: one native call per token, stbuf in place ---
  stbuf st-ref nv sk * sk * 4 * move
  bt 0 ?do
    st-ref
    qk i qks * 4 * +
    qk i qks * 4 * + key-dim 4 * +
    vv i vstr * 4 * + vco 4 * +
    dec i nv * 8 * +
    bet i nv * 4 * +
    ocpu i nv * sk * 4 * +
    nv nk sk
    ssm-delta-f32-native
  loop
  st-ref scpu nv sk * sk * 4 * move

  \ --- GPU ---
  metal-open drop to dev
  s" R4C2_SHADER"
  s" experiments/r003f4c2-metal-deltanet-qualification/metal/kernels.metal"
  env-or load-shader to src-z
  dev src-z 0 metal-library to lib
  s" R4C2_PIPELINE" s" ssm_delta_f32_exact" env-or to pu to pa
  pa pu >z to pz
  dev lib pz metal-pipeline to p-delta
  pz free drop
  dev gx-ctx-create to ctx
  ctx 1 sk 0 nv nk sk gx-rec-ensure

  s" R4C2_CHUNK" s" " env-or to cu to ca
  ca cu parse-chunks
  nchunks 0= if bt chunk-arr 0 cells + !  1 to nchunks then

  ctx 0 bt qks * 4 * gx-ensure-slot
  ctx 1 bt vstr * 4 * gx-ensure-slot
  ctx 2 bt nv * 8 * gx-ensure-slot
  ctx 3 bt nv * 4 * gx-ensure-slot
  ctx 4 bt nv * sk * 4 * gx-ensure-slot

  ctx st-pristine st-pristine gx-rec-upload-from-cpu
  run-gpu-chunks
  ctx stbuf stbuf gx-rec-download-to-cpu
  stbuf sgpu nv sk * sk * 4 * move

  0 to repflag
  s" R4C2_REPEAT" getenv dup 0<> if s" 1" str= if 1 to repflag then
                           else 2drop then
  repflag if
    ogpu ogpu2 bt nv * sk * 4 * move
    sgpu sgpu2 nv sk * sk * 4 * move
    ctx st-pristine st-pristine gx-rec-upload-from-cpu
    run-gpu-chunks
    ctx stbuf stbuf gx-rec-download-to-cpu
    stbuf sgpu nv sk * sk * 4 * move
    ogpu ogpu2 bt nv * sk * report-diffs to rep-out
    sgpu sgpu2 nv sk * sk * report-diffs to rep-st
  then

  \ --- results file ---
  s" R4C2_RESULTS" s" build/tmp/r003f4c2/fixture-results.bin" env-or to res
  res w/o create-file throw to fd
  $32433446 hbuf l!  bt hbuf 4 + l!  nv hbuf 8 + l!  nk hbuf 12 + l!
  sk hbuf 16 + l!
  hbuf 20 fd write-file throw
  ogpu bt nv * sk * 4 * fd write-file throw
  sgpu nv sk * sk * 4 * fd write-file throw
  ocpu bt nv * sk * 4 * fd write-file throw
  scpu nv sk * sk * 4 * fd write-file throw
  fd close-file throw

  ogpu ocpu bt nv * sk * report-diffs to out-diffs
  sgpu scpu nv sk * sk * report-diffs to st-diffs
  ." FIXTURE B=" bt . ." nv=" nv . ." nk=" nk . ." sk=" sk .
  ." vstr=" vstr . ." vco=" vco . ." chunks=" nchunks . cr
  ." SUMMARY out_diffs=" out-diffs .
  ." state_diffs=" st-diffs .
  ." repeat_out_diffs=" rep-out .
  ." repeat_state_diffs=" rep-st .
  ." out_elems=" bt nv * sk * .
  ." state_elems=" nv sk * sk * .
  ." depth=" depth d0 - .
  ." fdepth=" fdepth fd0 - . cr

  qk free throw  vv free throw  dec free throw  bet free throw
  stbuf free throw  st-ref free throw  st-pristine free throw
  ogpu free throw  ogpu2 free throw  sgpu free throw  sgpu2 free throw
  ocpu free throw  scpu free throw  fix free throw

  ctx gx-ctx-destroy
  p-delta fbm-release
  lib fbm-release dev fbm-release
  src-z free drop
  ." LEAKS live_bufs=" fbm-live-buffer-count .
  ." live_grps=" fbm-live-group-count . cr ;

main bye
