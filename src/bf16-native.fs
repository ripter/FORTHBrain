s" gemv-bf16-f32-forth-fused2" find-name 0= [IF]
\ FORTHBrain Experiment 009H — Independently Loadable Native ARM64 BF16 Module.
\
\ Loads and prewarms the Forth-authored ARM64 NEON BF16 kernels on the main thread
\ without overriding any active DEFER operation until explicitly selected.

require bf16.fs
require interactive-parallel.fs
require kernel-contract.fs
require arm64/bind-bf16.fs
require pool-state.fs

\ Prewarm all libcc bindings on the main thread (M=0 / n=0 safe no-op)
0 0 0 bf16-row>f32-forth-neon
0 0 0 dot-bf16-f32-forth-neon fdrop
' gemv-bf16-f32-forth-rowloop prewarm-gemv-xt
' gemv-bf16-f32-forth-fused2  prewarm-gemv-xt
' gemv-bf16-f32-forth-fused4  prewarm-gemv-xt

' gemv-bf16-f32-forth-fused2 pool-bf16-kernel !

: pool-gemv-bf16 ( W x y M K -- )
  kernel-contract-bf16 2 pick 1 pick 5 pick contract-check-gemv
  over 64 <= if
    pool-acquire
    { W x y M K }
    M 0> if
      W x y M K pool-bf16-kernel @ ['] (gemv-dispatch-single) catch ?dup if
        >r pool-release r> throw
      then
    then
    pool-release
    exit
  then
  kernel-contract-bf16 contract-layout-extended? if
    kernel-contract-bf16 contract-pool-safe @ 0= if
      s" pool-gemv-bf16: selected GEMV is not pool-safe (worker dispatch refused)" exception throw
    then
    kernel-contract-bf16 contract-worker-invariant @ 0= if
      s" pool-gemv-bf16: selected GEMV is not worker-invariant (worker dispatch refused)" exception throw
    then
  then
  dup 2 * pool-bf16-kernel @ pool-gemv-rowbytes ;

[THEN]
