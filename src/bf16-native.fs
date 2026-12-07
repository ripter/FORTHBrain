s" gemv-bf16-f32-forth-fused2" find-name 0= [IF]
\ FORTHBrain Experiment 009H — Independently Loadable Native ARM64 BF16 Module.
\
\ Loads and prewarms the Forth-authored ARM64 NEON BF16 kernels on the main thread
\ without overriding any active DEFER operation until explicitly selected.

[defined] op-matvec-bf16 [IF] [ELSE] require bf16.fs [THEN]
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
  dup 2 * pool-bf16-kernel @ kernel-contract-bf16 pool-contract-gemv ;

[THEN]
