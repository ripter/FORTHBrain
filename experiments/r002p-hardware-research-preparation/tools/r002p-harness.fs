\ FORTHBrain R002.P — parametric kernel comparison harness (driver).
\
\ Loads the common core, registers the incumbent BF16/FP16 kernels plus any
\ experimental kernels from FB_R002P_KERNEL_FILE, selects reference/candidate
\ from the environment, and runs a bounded matrix of comparison cases:
\   - single-vector GEMV at representative real and synthetic M x K,
\   - batched GEMM at B in {2,4,8} (raw kernels),
\   - worker counts {1, 2, 8},
\   - deterministic, exceptional-value, tail, and alignment cases.
\ For each case it reports byte identity, max-abs difference, NaN count,
\ median execution time, effective weight bandwidth, and scratch.
\
\ No production binding is modified: kernels are invoked directly by xt or
\ through pool-gemv-rowbytes / pool-gemm-dispatch with an explicit kernel xt.
\
\ Selection:
\   FB_R002P_REF / FB_R002P_CANDIDATE        GEMV kernels (kind 0)
\   FB_R002P_REF_GEMM / FB_R002P_CAND_GEMM   raw GEMM kernels (kind 1)
\   FB_R002P_GATE        byte | oracle | none

require ../../../src/brain.fs
require ../../../src/backends.fs
require ../../../src/model-native.fs
require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/gemm-native.fs
require ../../../src/batch-ops.fs
require r002p-common.fs

\ ---------------------------------------------------------------------------
\ Register incumbent kernels (no selection yet)
\ ---------------------------------------------------------------------------
' gemv-bf16-f32-forth-rowloop s" bf16.rowloop"  0 r002p-register
' gemv-bf16-f32-forth-fused2  s" bf16.fused2"   0 r002p-register
' gemv-bf16-f32-forth-fused4  s" bf16.fused4"   0 r002p-register
' gemv-f16-f32-forth-rowloop  s" f16.rowloop"   0 r002p-register
' gemv-f16-f32-forth-fused2   s" f16.fused2"    0 r002p-register
' gemv-f16-f32-forth-fused4   s" f16.fused4"    0 r002p-register
' gemm-bf16-f32-raw           s" bf16.gemm.raw" 1 r002p-register
' gemm-f16-f32-raw            s" f16.gemm.raw"  1 r002p-register
\ Portable binary64 oracle kernels (independent mathematical reference)
' gemv-bf16-f32                s" bf16.portable" 0 r002p-register
' gemv-f16-f32                 s" f16.portable"  0 r002p-register

\ Optional experimental kernel file (may register additional kernels).
: r002p-load-experimental ( -- )
  s" FB_R002P_KERNEL_FILE" getenv dup 0= if 2drop s" " then
  2dup s" " str= if
    2drop ." R002P INFO no experimental kernel file" cr mark
  else
    2dup file-status nip 0= if
      included
    else
      ." R002P WARN experimental file missing: " 2dup type 2drop cr mark
    then
  then ;
r002p-load-experimental

\ ---------------------------------------------------------------------------
\ Selection state (GEMV and GEMM selections independent)
\ ---------------------------------------------------------------------------
0 Value r002p-gemm-ref-xt
0 Value r002p-gemm-cand-xt
2Variable r002p-gemm-ref-name
2Variable r002p-gemm-cand-name

: r002p-select-gemm-ref ( a u -- )
  r002p-find dup 0= if
    drop s" r002p: unknown GEMM reference kernel" exception throw
  then
  drop
  to r002p-gemm-ref-xt
  r002p-gemm-ref-xt r002p-name$ r002p-gemm-ref-name 2! ;

: r002p-select-gemm-cand ( a u -- )
  r002p-find dup 0= if
    drop s" r002p: unknown GEMM candidate kernel" exception throw
  then
  drop
  to r002p-gemm-cand-xt
  r002p-gemm-cand-xt r002p-name$ r002p-gemm-cand-name 2! ;

: r002p-init-selection ( -- )
  r002p-gate-init
  s" FB_R002P_REF" getenv dup 0= if 2drop s" bf16.fused2" then
  { refa refu }
  s" FB_R002P_CANDIDATE" getenv dup 0= if 2drop refa refu then
  { cana canu }
  s" FB_R002P_REF_GEMM" getenv dup 0= if 2drop s" bf16.gemm.raw" then
  { grefa grefu }
  s" FB_R002P_CAND_GEMM" getenv dup 0= if 2drop grefa grefu then
  { gcana gcanu }
  refa refu r002p-select-ref
  cana canu r002p-select-cand
  grefa grefu r002p-select-gemm-ref
  gcana gcanu r002p-select-gemm-cand
  ." R002P GEMV ref=" r002p-ref-name 2@ type ."  cand=" r002p-cand-name 2@ type cr
  ." R002P GEMM ref=" r002p-gemm-ref-name 2@ type ."  cand=" r002p-gemm-cand-name 2@ type
  ."  gate=" r002p-gate @ . cr mark ;

\ ---------------------------------------------------------------------------
\ Buffer management
\ ---------------------------------------------------------------------------
0 Value buf-w
0 Value buf-x
0 Value buf-yref
0 Value buf-ycand
0 Value buf-x2          \ [B,K] f32 for GEMM
0 Value buf-y2ref       \ [B,M] f32
0 Value buf-y2cand
Variable cur-scratch 0 cur-scratch !

: alloc-case-buffers ( M K -- )
  \ pure stack, no locals (avoids nested-locals frame issues with ?do callers)
  { M K }   \ callers already declare M K; locals here are safe in isolation
  M K 2 * * allocate throw to buf-w
  K 4 * allocate throw to buf-x
  M 4 * allocate throw to buf-yref
  M 4 * allocate throw to buf-ycand
  M 4 * K 4 * + 2 * cur-scratch ! ;

: free-case-buffers ( -- )
  buf-w free throw  buf-x free throw  buf-yref free throw  buf-ycand free throw
  0 to buf-w  0 to buf-x  0 to buf-yref  0 to buf-ycand  0 cur-scratch ! ;

: alloc-gemm-buffers ( M K B -- )
  { M K B }   \ called only from GEMM runners (same-frame locals); keep for clarity
  M K 2 * * allocate throw to buf-w
  B K 4 * * allocate throw to buf-x2
  B M 4 * * allocate throw to buf-y2ref
  B M 4 * * allocate throw to buf-y2cand
  B K 4 * * B M 4 * * + 2 * cur-scratch ! ;

: free-gemm-buffers ( -- )
  buf-w free throw  buf-x2 free throw  buf-y2ref free throw  buf-y2cand free throw
  0 to buf-w  0 to buf-x2  0 to buf-y2ref  0 to buf-y2cand  0 cur-scratch ! ;

\ ---------------------------------------------------------------------------
\ Timing accumulator (utime -> microseconds)
\ ---------------------------------------------------------------------------
Variable t-acc  0 t-acc !
Variable t-n    0 t-n !
Variable t-start
: tic ( -- ) utime drop t-start ! 0 t-acc ! 0 t-n ! ;
: toc ( -- ) utime drop t-start @ - t-acc @ + t-acc ! 1 t-n +! ;

Variable r-med  Variable c-med  Variable r-gbs  Variable c-gbs
Variable ndiff-v  Variable nann-v
FVariable maxabs-f

: report-verdict ( nb gate -- )
  { nb g }
  g 0 = if
    nb 0 = if ." R002P PASS " else ." R002P FAIL " then
  else
    g 1 = if
      maxabs-f f@ 1e-5 f< if ." R002P PASS " else ." R002P FAIL " then
    else
      ." R002P INFO "
    then
  then ;

\ ---------------------------------------------------------------------------
\ GEMV case runner. Stack: ( M K nw special? reps label-a label-u -- )
\ ---------------------------------------------------------------------------
: run-gemv-case ( M K nw special? reps label-a label-u -- )
  { la lu M K nw sp reps }
  M K alloc-case-buffers
  $12345678 r002p-seed
  buf-w M K fill-w-u16-finite
  buf-x K fill-x-f32
  sp if
    buf-w M K 2 * * fill-w-u16-special
    buf-x K fill-x-f32-special
  then
  \ Ref pass
  buf-yref M 4 * 0 fill   \ zero before both passes
  buf-ycand M 4 * 0 fill
  nw pool-init
  nw 1 = if
    buf-w buf-x buf-yref M K r002p-ref-xt execute
  else
    buf-w buf-x buf-yref M K K 2 * r002p-ref-xt pool-gemv-rowbytes
  then
  \ Candidate pass
  nw 1 = if
    buf-w buf-x buf-ycand M K r002p-cand-xt execute
  else
    buf-w buf-x buf-ycand M K K 2 * r002p-cand-xt pool-gemv-rowbytes
  then
  \ Compare
  buf-yref buf-ycand M 4 * bytes-differ ndiff-v !
  buf-yref buf-ycand M f32-maxabsdiff nann-v ! maxabs-f f!
  \ Time ref
  tic reps 0 do
    nw 1 = if
      buf-w buf-x buf-yref M K r002p-ref-xt execute
    else
      buf-w buf-x buf-yref M K K 2 * r002p-ref-xt pool-gemv-rowbytes
    then
    toc
  loop
  t-acc @ t-n @ / r-med !
  \ Time cand
  tic reps 0 do
    nw 1 = if
      buf-w buf-x buf-ycand M K r002p-cand-xt execute
    else
      buf-w buf-x buf-ycand M K K 2 * r002p-cand-xt pool-gemv-rowbytes
    then
    toc
  loop
  t-acc @ t-n @ / c-med !
  r-med @ 0 > if
    M K 2 * * s>f r-med @ s>f f/ 1000e0 f* r-gbs f!
  else
    0e0 r-gbs f!
  then
  c-med @ 0 > if
    M K 2 * * s>f c-med @ s>f f/ 1000e0 f* c-gbs f!
  else
    0e0 c-gbs f!
  then
  ndiff-v @ r002p-gate @ report-verdict
  ." GEMV label=" la lu type
  ."  M=" M . ." K=" K . ." nw=" nw . ." special=" sp .
  ."  ref=" r002p-ref-name 2@ type ."  cand=" r002p-cand-name 2@ type
  ."  bytes_differ=" ndiff-v @ .
  ."  maxabs=" maxabs-f f@ f.
  ."  nan=" nann-v @ .
  ."  ref_us=" r-med @ . ."  cand_us=" c-med @ .
  ."  ref_gbs=" r-gbs f@ f. ."  cand_gbs=" c-gbs f@ f.
  ."  scratch=" cur-scratch @ . cr mark
  pool-destroy
  free-case-buffers ;

\ ---------------------------------------------------------------------------
\ GEMM case runner. Stack: ( M K B nw reps label-a label-u -- )
\ Uses raw GEMM kernels ( W X Y B M K ldy -- ) with ldy = M.
\ ---------------------------------------------------------------------------
: run-gemm-case ( M K B nw reps label-a label-u -- )
  { la lu M K B nw reps }
  M K B alloc-gemm-buffers
  $2468ACE r002p-seed
  buf-w M K fill-w-u16-finite
  B 0 ?do buf-x2 i K 4 * * + K fill-x-f32 loop
  buf-y2ref B M 4 * * 0 fill   \ zero before both passes
  buf-y2cand B M 4 * * 0 fill
  \ Ref
  nw pool-init
  nw 1 = if
    buf-w buf-x2 buf-y2ref B M K M r002p-gemm-ref-xt execute
  else
    buf-w buf-x2 buf-y2ref B M K K 2 * r002p-gemm-ref-xt r002p-gemm-ref-xt pool-gemm-dispatch
  then
  \ Candidate
  nw 1 = if
    buf-w buf-x2 buf-y2cand B M K M r002p-gemm-cand-xt execute
  else
    buf-w buf-x2 buf-y2cand B M K K 2 * r002p-gemm-cand-xt r002p-gemm-cand-xt pool-gemm-dispatch
  then
  buf-y2ref buf-y2cand B M 4 * * bytes-differ ndiff-v !
  buf-y2ref buf-y2cand B M * f32-maxabsdiff nann-v ! maxabs-f f!
  tic reps 0 do
    nw 1 = if
      buf-w buf-x2 buf-y2ref B M K M r002p-gemm-ref-xt execute
    else
      buf-w buf-x2 buf-y2ref B M K K 2 * r002p-gemm-ref-xt r002p-gemm-ref-xt pool-gemm-dispatch
    then
    toc
  loop
  t-acc @ t-n @ / r-med !
  tic reps 0 do
    nw 1 = if
      buf-w buf-x2 buf-y2cand B M K M r002p-gemm-cand-xt execute
    else
      buf-w buf-x2 buf-y2cand B M K K 2 * r002p-gemm-cand-xt r002p-gemm-cand-xt pool-gemm-dispatch
    then
    toc
  loop
  t-acc @ t-n @ / c-med !
  r-med @ 0 > if
    M K 2 * * B * s>f r-med @ s>f f/ 1000e0 f* r-gbs f!
  else
    0e0 r-gbs f!
  then
  c-med @ 0 > if
    M K 2 * * B * s>f c-med @ s>f f/ 1000e0 f* c-gbs f!
  else
    0e0 c-gbs f!
  then
  ndiff-v @ r002p-gate @ report-verdict
  ." GEMM label=" la lu type
  ."  M=" M . ." K=" K . ." B=" B . ." nw=" nw .
  ."  ref=" r002p-gemm-ref-name 2@ type ."  cand=" r002p-gemm-cand-name 2@ type
  ."  bytes_differ=" ndiff-v @ .
  ."  maxabs=" maxabs-f f@ f.
  ."  nan=" nann-v @ .
  ."  ref_us=" r-med @ . ."  cand_us=" c-med @ .
  ."  ref_gbs=" r-gbs f@ f. ."  cand_gbs=" c-gbs f@ f.
  ."  scratch=" cur-scratch @ . cr mark
  pool-destroy
  free-gemm-buffers ;

\ ---------------------------------------------------------------------------
\ Main matrix of cases (bounded)
\ ---------------------------------------------------------------------------
: run-cases ( -- )
  r002p-init-selection
  r002p-list
  \ --- BF16-style GEMV, representative real dims ---
  s" real-attn-q" 4096 1024 1 0 3 run-gemv-case
  s" real-attn-q" 4096 1024 8 0 3 run-gemv-case
  s" real-ffn"    3584 1024 1 0 3 run-gemv-case
  s" real-ffn"    3584 1024 8 0 3 run-gemv-case
  \ --- synthetic / tail / boundary dims ---
  s" tail-M65"    65   1024 1 0 3 run-gemv-case
  s" tail-M65"    65   1024 8 0 3 run-gemv-case
  s" tail-M128"   128  1024 1 0 3 run-gemv-case
  s" tail-K33"    512  33   1 0 3 run-gemv-case
  s" tail-K33"    512  33   8 0 3 run-gemv-case
  s" tail-M1"     1    1024 1 0 3 run-gemv-case
  s" small-M8"    8    128  1 0 3 run-gemv-case
  \ --- exceptional values ---
  s" special"     128  256  1 1 3 run-gemv-case
  s" special"     128  256  8 1 3 run-gemv-case
  \ --- batched GEMM ---
  s" gemm-real"   4096 1024 2  1 3 run-gemm-case
  s" gemm-real"   4096 1024 4  1 3 run-gemm-case
  s" gemm-real"   4096 1024 8  1 3 run-gemm-case
  s" gemm-real"   4096 1024 8  8 3 run-gemm-case
  s" gemm-ffn"    3584 1024 4  8 3 run-gemm-case
  s" gemm-B1"     4096 1024 1  1 3 run-gemm-case
  ." R002P DONE" cr mark ;

run-cases
bye
