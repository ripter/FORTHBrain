s" gemv-f16-f32-forth-fused4" find-name 0= [IF]
\ FORTHBrain Experiment 009H — Independently Loadable Native ARM64 FP16 Module.
\
\ Loads and prewarms the Forth-authored ARM64 NEON FP16 kernels on the main thread
\ without overriding any active DEFER operation until explicitly selected.

require f16.fs
require interactive-parallel.fs
require kernel-contract.fs
require arm64/bind-f16.fs
require pool-state.fs

\ Prewarm all libcc bindings on the main thread (M=0 / n=0 safe no-op)
0 0 0 f16-row>f32-forth-neon
0 0 0 dot-f16-f32-forth-neon fdrop
' gemv-f16-f32-forth-rowloop prewarm-gemv-xt
' gemv-f16-f32-forth-fused2  prewarm-gemv-xt
' gemv-f16-f32-forth-fused4  prewarm-gemv-xt

' gemv-f16-f32-forth-fused4 pool-f16-kernel !

: pool-gemv-f16 ( W x y M K -- )
  kernel-contract-f16 2 pick 1 pick 5 pick contract-check-gemv
  over 64 <= if
    pool-acquire
    { W x y M K }
    M 0> if
      W x y M K pool-f16-kernel @ ['] (gemv-dispatch-single) catch ?dup if
        >r pool-release r> throw
      then
    then
    pool-release
    exit
  then
  kernel-contract-f16 contract-layout-extended? if
    kernel-contract-f16 contract-pool-safe @ 0= if
      s" pool-gemv-f16: selected GEMV is not pool-safe (worker dispatch refused)" exception throw
    then
    kernel-contract-f16 contract-worker-invariant @ 0= if
      s" pool-gemv-f16: selected GEMV is not worker-invariant (worker dispatch refused)" exception throw
    then
  then
  dup 2 * pool-f16-kernel @ pool-gemv-rowbytes ;

[THEN]
