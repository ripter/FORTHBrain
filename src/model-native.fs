s" model-use-native" find-name 0= [IF]
\ FORTHBrain Experiment 007A — Native ARM64 Kernel Integration & Interactive Policies
\
\ Integrates Forth-authored ARM64 NEON+SDOT kernels (Q8_0 x Q8_0, Q4_1 x Q8_1)
\ through the existing Standard Forth DEFER boundaries (`op-matvec-q8_0`,
\ `op-matvec-q4_1`, `matvec-q4-q8`) while preserving all portable reference words.
\
\ All native libcc symbols are prewarmed on the main thread at load time
\ before any worker thread is created.

require model-portable.fs
require interactive-parallel.fs
require kernel-contract.fs
require arm64/bind-q8_0-q8_0.fs
require arm64/bind-q4_1-q8_1.fs
require arm64/bind-quantize.fs

\ Prewarm all new libcc bindings on the main thread (M=0 / n=0 safe no-op)
' gemv-q8_0-q8_0-forth-rowloop prewarm-gemv-xt
' gemv-q8_0-q8_0-forth-fused2  prewarm-gemv-xt
' gemv-q8_0-q8_0-forth-fused4  prewarm-gemv-xt
' gemv-q4_1-q8_1-forth-rowloop prewarm-gemv-xt
' gemv-q4_1-q8_1-forth-fused2  prewarm-gemv-xt
' gemv-q4_1-q8_1-forth-fused4  prewarm-gemv-xt
0 0 0 quantize-f32>q8_0-forth-neon
0 0 0 quantize-f32>q8_1-forth-neon

\ Parallel worker-pool dispatchers for Q8_0 (34 B/blk) and Q4_1 (20 B/blk)
require pool-state.fs
' gemv-q8_0-q8_0-forth-fused2 pool-q8-kernel !
' gemv-q4_1-q8_1-forth-fused2 pool-q41-kernel !

\ 009I.5A.1 — the pooled GEMV wrappers resolve their concrete kernel from the
\ family pool slot.

: pool-gemv-q8_0 ( W x y M K -- )
  kernel-contract-q8 2 pick 1 pick 5 pick contract-check-gemv
  over 64 <= if
    pool-acquire
    { W x y M K }
    M 0> if
      W x y M K pool-q8-kernel @ ['] (gemv-dispatch-single) catch ?dup if
        >r pool-release r> throw
      then
    then
    pool-release
    exit
  then
  kernel-contract-q8 contract-layout-extended? if
    kernel-contract-q8 contract-pool-safe @ 0= if
    s" pool-gemv-q8_0: selected GEMV is not pool-safe (worker dispatch refused)" exception throw
    then
    kernel-contract-q8 contract-worker-invariant @ 0= if
    s" pool-gemv-q8_0: selected GEMV is not worker-invariant (worker dispatch refused)" exception throw
    then
  then
  34 pool-q8-kernel @ pool-gemv-ex ;

: pool-gemv-q4_1 ( W x y M K -- )
  over 64 <= if
    pool-acquire
    { W x y M K }
    M 0> if
      W x y M K pool-q41-kernel @ ['] (gemv-dispatch-single) catch ?dup if
        >r pool-release r> throw
      then
    then
    pool-release
    exit
  then
  20 pool-q41-kernel @ pool-gemv-ex ;

\ The pooled GEMV wrapper -> pool-slot association is resolved live by name at
\ gate time (see contract-pooled-gemv-slot in kernel-contract.fs), so no load
\ order registration is required here.

: model-use-exp007-baseline ( -- )
  ?matvec-quiescent
  ['] gemv-q4-q8-forth-fused4  is matvec-q4-q8
  ['] gemv-q4_1-q8_1-scalar    is op-matvec-q4_1
  ['] gemv-q8_0-q8_0-scalar    is op-matvec-q8_0
  ['] quantize-f32>q8_0-scalar is op-quant-q8_0
  ['] quantize-f32>q8_1-scalar is op-quant-q8_1 ;

: model-use-native-gemv ( -- )
  ?matvec-quiescent
  ['] gemv-q4-q8-forth-fused4     is matvec-q4-q8
  ['] gemv-q4_1-q8_1-forth-fused2 is op-matvec-q4_1
  ['] gemv-q8_0-q8_0-forth-fused2 is op-matvec-q8_0
  ['] quantize-f32>q8_0-scalar    is op-quant-q8_0
  ['] quantize-f32>q8_1-scalar    is op-quant-q8_1 ;

: model-use-native ( -- )
  ?matvec-quiescent
  ['] gemv-q4-q8-forth-fused4      is matvec-q4-q8
  ['] gemv-q4_1-q8_1-forth-fused2  is op-matvec-q4_1
  ['] gemv-q8_0-q8_0-forth-fused2  is op-matvec-q8_0
  ['] quantize-f32>q8_0-forth-neon is op-quant-q8_0
  ['] quantize-f32>q8_1-forth-neon is op-quant-q8_1 ;

: model-parallel-all-on ( nw -- )
  ?matvec-quiescent
  dup matvec-parallel-on
  ['] gemv-q4-q8-forth-fused4 matvec-parallel-kernel
  drop
  ['] pool-gemv-q4_1               is op-matvec-q4_1
  ['] pool-gemv-q8_0               is op-matvec-q8_0
  ['] quantize-f32>q8_0-forth-neon is op-quant-q8_0
  ['] quantize-f32>q8_1-forth-neon is op-quant-q8_1 ;

: model-parallel-lmhead-on ( nw -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  5000 pool-set-spin
  pool-init
  ['] gemv-q4-q8-forth-fused4      is matvec-q4-q8
  ['] gemv-q4_1-q8_1-forth-fused2  is op-matvec-q4_1
  ['] pool-gemv-q8_0               is op-matvec-q8_0
  ['] quantize-f32>q8_0-forth-neon is op-quant-q8_0
  ['] quantize-f32>q8_1-forth-neon is op-quant-q8_1 ;

: model-parallel-off ( -- )
  ?matvec-quiescent
  matvec-parallel-off
  model-use-native ;

: model-ops-info ( -- )
  ."   matvec-q4-q8   -> " action-of matvec-q4-q8   .xt-name cr
  ."   op-matvec-q4_1 -> " action-of op-matvec-q4_1 .xt-name cr
  ."   op-matvec-q8_0 -> " action-of op-matvec-q8_0 .xt-name cr
  ."   op-quant-q8_0  -> " action-of op-quant-q8_0  .xt-name cr
  ."   op-quant-q8_1  -> " action-of op-quant-q8_1  .xt-name cr ;


[THEN]
