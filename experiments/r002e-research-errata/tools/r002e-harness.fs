\ FORTHBrain R002.E — corrected kernel-comparison harness (driver).
\
\ Corrected replacement for
\   experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
\ (historical file preserved byte-for-byte).
\
\ Corrections:
\   1. Pre-dispatch pool-safety gate. A case at nw > 1 is skipped, before any
\      buffer allocation or dispatch, when the selected candidate kernel is not
\      registered pool-safe. The historical driver dispatched such kernels
\      through `pool-gemv-rowbytes`, which faults the process (R002.V 7.1).
\   2. Deterministic reference. The reference buffer used for the verdict is
\      always computed serially (nw = 1 semantics). The historical driver
\      computed the reference through the pool as well, which for a portable
\      reference is subject to a demonstrated shared-scratch race in
\      `src/bf16.fs` `bf16>f32` (R002.E oracle-repeatability-assessment.md).
\   3. Correct bandwidth units and raw echo: decimal GB/s, binary GiB/s, and the
\      raw (bytes, microseconds) pair.
\   4. Pooled reference timing is reported only when the reference is pool-safe.
\
\ Selection environment is unchanged from R002.P:
\   FB_R002P_KERNEL_FILE   optional Forth file included before registration
\   FB_R002P_REF / FB_R002P_CANDIDATE        GEMV kernels (kind 0)
\   FB_R002P_REF_GEMM / FB_R002P_CAND_GEMM   raw GEMM kernels (kind 1)
\   FB_R002P_GATE          byte | oracle | none
\ Additional:
\   FB_R002E_UNIT_SELFTEST=1   print the bandwidth unit self-test and exit
\
\ Output prefix is R002E so corrected logs cannot be confused with historical
\ R002P captures.

require r002e-common.fs

\ ---------------------------------------------------------------------------
\ Register incumbent kernels.
\ Native kernels are dispatched through the production worker pool and are
\ therefore pool-safe. The portable binary64 kernels use the shared `bf16-tmp`
\ scratch cell in src/bf16.fs and are NOT pool-safe; they stay unregistered as
\ safe so the harness refuses to dispatch them through the pool.
\ ---------------------------------------------------------------------------
' gemv-bf16-f32-forth-rowloop s" bf16.rowloop"  0 r002e-register-safe
' gemv-bf16-f32-forth-fused2  s" bf16.fused2"   0 r002e-register-safe
' gemv-bf16-f32-forth-fused4  s" bf16.fused4"   0 r002e-register-safe
' gemv-f16-f32-forth-rowloop  s" f16.rowloop"   0 r002e-register-safe
' gemv-f16-f32-forth-fused2   s" f16.fused2"    0 r002e-register-safe
' gemv-f16-f32-forth-fused4   s" f16.fused4"    0 r002e-register-safe
' gemm-bf16-f32-raw           s" bf16.gemm.raw" 1 r002e-register-safe
' gemm-f16-f32-raw            s" f16.gemm.raw"  1 r002e-register-safe
\ Portable binary64 oracles: registered through the historical (fail-closed)
\ word, i.e. NOT pool-safe.
' gemv-bf16-f32                s" bf16.portable" 0 r002p-register
' gemv-f16-f32                 s" f16.portable"  0 r002p-register

\ ---------------------------------------------------------------------------
\ Optional experimental kernel file.
\ ---------------------------------------------------------------------------
: r002e-load-experimental ( -- )
  s" FB_R002P_KERNEL_FILE" getenv dup 0= if 2drop s" " then
  2dup s" " str= if
    2drop ." R002E INFO no experimental kernel file" cr mark
  else
    2dup file-status nip 0= if
      included
    else
      ." R002E WARN experimental file missing: " 2dup type 2drop cr mark
    then
  then ;

r002e-load-experimental

\ ---------------------------------------------------------------------------
\ GEMM selection state (mirrors the historical driver)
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

: r002e-init-selection ( -- )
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
  ." R002E GEMV ref=" r002p-ref-name 2@ type ."  cand=" r002p-cand-name 2@ type
  ."  cand_pool_safe=" r002p-cand-name 2@ r002e-pool-safe? . cr
  ." R002E GEMM ref=" r002p-gemm-ref-name 2@ type ."  cand=" r002p-gemm-cand-name 2@ type
  ."  cand_pool_safe=" r002p-gemm-cand-name 2@ r002e-pool-safe? .
  ."  gate=" r002p-gate @ . cr mark ;

\ ---------------------------------------------------------------------------
\ Buffer management
\ ---------------------------------------------------------------------------
0 Value buf-w
0 Value buf-x
0 Value buf-yref
0 Value buf-ycand
0 Value buf-x2
0 Value buf-y2ref
0 Value buf-y2cand
Variable cur-scratch 0 cur-scratch !

: alloc-case-buffers ( M K -- )
  { M K }
  M K 2 * * allocate throw to buf-w
  K 4 * allocate throw to buf-x
  M 4 * allocate throw to buf-yref
  M 4 * allocate throw to buf-ycand
  M K 2 * * K 4 * + M 4 * 2 * + cur-scratch ! ;

: free-case-buffers ( -- )
  buf-w free throw  buf-x free throw  buf-yref free throw  buf-ycand free throw
  0 to buf-w  0 to buf-x  0 to buf-yref  0 to buf-ycand  0 cur-scratch ! ;

: alloc-gemm-buffers ( M K B -- )
  { M K B }
  M K 2 * * allocate throw to buf-w
  B K 4 * * allocate throw to buf-x2
  B M 4 * * allocate throw to buf-y2ref
  B M 4 * * allocate throw to buf-y2cand
  M K 2 * * B K 4 * * + B M 4 * 2 * + cur-scratch ! ;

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

Variable r-med      Variable c-med
Variable r-med-nw   Variable c-med-nw
Variable ndiff-v    Variable nann-v
FVariable maxabs-f

Variable n-pass 0 n-pass !
Variable n-fail 0 n-fail !
Variable n-skip 0 n-skip !
Variable n-info 0 n-info !

: report-verdict ( nb gate -- )
  { nb g }
  g 0 = if
    nb 0 = if 1 n-pass +! ." R002E PASS " else 1 n-fail +! ." R002E FAIL " then
  else
    g 1 = if
      maxabs-f f@ 1e-5 f< if 1 n-pass +! ." R002E PASS " else 1 n-fail +! ." R002E FAIL " then
    else
      1 n-info +! ." R002E INFO "
    then
  then ;

\ ---------------------------------------------------------------------------
\ GEMV case runner. Stack: ( M K nw special? reps label-a label-u -- )
\ ---------------------------------------------------------------------------
: run-gemv-case ( M K nw special? reps label-a label-u -- )
  { la lu M K nw sp reps }
  \ --- pre-dispatch pool-safety gate: never dispatch an unsafe candidate ---
  nw 1 > r002p-cand-name 2@ r002e-pool-safe? 0= and if
    1 n-skip +!
    ." R002E SKIP GEMV label=" la lu type
    ."  M=" M . ." K=" K . ." nw=" nw .
    ."  ref=" r002p-ref-name 2@ type ."  cand=" r002p-cand-name 2@ type
    ."  reason=candidate-not-pool-safe" cr mark
    exit
  then
  M K alloc-case-buffers
  $12345678 r002p-seed
  buf-w M K r002e-fill-w-u16-finite
  buf-x K fill-x-f32
  sp if
    buf-w M K * r002e-fill-w-u16-special
    buf-x K fill-x-f32-special
  then
  buf-yref  M 4 * 0 fill
  buf-ycand M 4 * 0 fill
  \ --- reference: always serial, so the verdict uses a deterministic buffer ---
  buf-w buf-x buf-yref M K r002p-ref-xt execute
  \ --- candidate at the case worker count ---
  nw 1 > if nw pool-init then
  nw 1 = if
    buf-w buf-x buf-ycand M K r002p-cand-xt execute
  else
    buf-w buf-x buf-ycand M K K 2 * r002p-cand-xt pool-gemv-rowbytes
  then
  buf-yref buf-ycand M 4 * bytes-differ ndiff-v !
  buf-yref buf-ycand M f32-maxabsdiff nann-v ! maxabs-f f!
  \ --- timing: reference serial, candidate at nw, reference pooled if safe ---
  tic reps 0 do buf-w buf-x buf-yref M K r002p-ref-xt execute toc loop
  t-acc @ t-n @ / r-med !
  tic reps 0 do
    nw 1 = if
      buf-w buf-x buf-ycand M K r002p-cand-xt execute
    else
      buf-w buf-x buf-ycand M K K 2 * r002p-cand-xt pool-gemv-rowbytes
    then
    toc
  loop
  t-acc @ t-n @ / c-med !
  0 r-med-nw !
  nw 1 > r002p-ref-name 2@ r002e-pool-safe? and if
    tic reps 0 do
      buf-w buf-x buf-yref M K K 2 * r002p-ref-xt pool-gemv-rowbytes
      toc
    loop
    t-acc @ t-n @ / r-med-nw !
  then
  nw 1 > if pool-destroy then
  ndiff-v @ r002p-gate @ report-verdict
  ." GEMV label=" la lu type
  ."  M=" M . ." K=" K . ." nw=" nw . ." special=" sp .
  ."  ref=" r002p-ref-name 2@ type ."  cand=" r002p-cand-name 2@ type
  ."  ref_mode=serial"
  ."  bytes_differ=" ndiff-v @ .
  ."  maxabs=" maxabs-f f@ f.
  ."  nan=" nann-v @ .
  ."  ref_us=" r-med @ . ."  cand_us=" c-med @ .
  ."  ref_us_nw=" r-med-nw @ .
  ."  wbytes=" M K 2 * * .
  ."  bytes=" M K 2 * * K 4 * + M 4 * + .
  ."  cand_gbs=" M K 2 * * K 4 * + M 4 * + c-med @ r002e-gbs f.
  ."  cand_gibs=" M K 2 * * K 4 * + M 4 * + c-med @ r002e-gibs f.
  ."  cand_w_gbs=" M K 2 * * c-med @ r002e-gbs f.
  ."  scratch=" cur-scratch @ . cr mark
  free-case-buffers ;

\ ---------------------------------------------------------------------------
\ GEMM case runner. Stack: ( M K B nw reps label-a label-u -- )
\ ---------------------------------------------------------------------------
: run-gemm-case ( M K B nw reps label-a label-u -- )
  { la lu M K B nw reps }
  nw 1 > r002p-gemm-cand-name 2@ r002e-pool-safe? 0= and if
    1 n-skip +!
    ." R002E SKIP GEMM label=" la lu type
    ."  M=" M . ." K=" K . ." B=" B . ." nw=" nw .
    ."  ref=" r002p-gemm-ref-name 2@ type ."  cand=" r002p-gemm-cand-name 2@ type
    ."  reason=candidate-not-pool-safe" cr mark
    exit
  then
  M K B alloc-gemm-buffers
  $2468ACE r002p-seed
  buf-w M K r002e-fill-w-u16-finite
  B 0 ?do buf-x2 i K 4 * * + K fill-x-f32 loop
  buf-y2ref  B M 4 * * 0 fill
  buf-y2cand B M 4 * * 0 fill
  \ reference: always serial
  buf-w buf-x2 buf-y2ref B M K M r002p-gemm-ref-xt execute
  nw 1 > if nw pool-init then
  nw 1 = if
    buf-w buf-x2 buf-y2cand B M K M r002p-gemm-cand-xt execute
  else
    buf-w buf-x2 buf-y2cand B M K K 2 * r002p-gemm-cand-xt r002p-gemm-cand-xt pool-gemm-dispatch
  then
  buf-y2ref buf-y2cand B M 4 * * bytes-differ ndiff-v !
  buf-y2ref buf-y2cand B M * f32-maxabsdiff nann-v ! maxabs-f f!
  tic reps 0 do buf-w buf-x2 buf-y2ref B M K M r002p-gemm-ref-xt execute toc loop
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
  0 r-med-nw !
  nw 1 > r002p-gemm-ref-name 2@ r002e-pool-safe? and if
    tic reps 0 do
      buf-w buf-x2 buf-y2ref B M K K 2 * r002p-gemm-ref-xt r002p-gemm-ref-xt pool-gemm-dispatch
      toc
    loop
    t-acc @ t-n @ / r-med-nw !
  then
  nw 1 > if pool-destroy then
  ndiff-v @ r002p-gate @ report-verdict
  ." GEMM label=" la lu type
  ."  M=" M . ." K=" K . ." B=" B . ." nw=" nw .
  ."  ref=" r002p-gemm-ref-name 2@ type ."  cand=" r002p-gemm-cand-name 2@ type
  ."  ref_mode=serial"
  ."  bytes_differ=" ndiff-v @ .
  ."  maxabs=" maxabs-f f@ f.
  ."  nan=" nann-v @ .
  ."  ref_us=" r-med @ . ."  cand_us=" c-med @ .
  ."  ref_us_nw=" r-med-nw @ .
  ."  wbytes=" M K 2 * * .
  ."  bytes=" M K 2 * * B K 4 * * + B M 4 * 2 * + .
  ."  cand_gbs=" M K 2 * * B K 4 * * + B M 4 * 2 * + c-med @ r002e-gbs f.
  ."  cand_gibs=" M K 2 * * B K 4 * * + B M 4 * 2 * + c-med @ r002e-gibs f.
  ."  cand_w_gbs=" M K 2 * * c-med @ r002e-gbs f.
  ."  scratch=" cur-scratch @ . cr mark
  free-gemm-buffers ;

\ ---------------------------------------------------------------------------
\ Main matrix of cases (identical to the historical driver)
\ ---------------------------------------------------------------------------
: run-cases ( -- )
  r002e-init-selection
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
  ." R002E SUMMARY pass=" n-pass @ . ." fail=" n-fail @ .
  ."  skip=" n-skip @ . ." info=" n-info @ . cr
  ." R002E DONE" cr mark ;

: r002e-maybe-selftest ( -- )
  s" FB_R002E_UNIT_SELFTEST" getenv dup 0= if 2drop s" 0" then
  s" 1" str= if r002e-unit-selftest bye then ;

r002e-maybe-selftest
run-cases
bye
