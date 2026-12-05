s" native-backend-active" find-name 0= [IF]
\ FORTHBrain 009A.1 / 009I.4D — portable placeholders for optional worker-pool state.
\ The portable core never initializes a pool; native/parallel modules set these.
Variable job-kernel-xt         0 job-kernel-xt !
Variable pool-q8-kernel        0 pool-q8-kernel !
Variable pool-q41-kernel       0 pool-q41-kernel !
Variable pool-f16-kernel       0 pool-f16-kernel !
Variable pool-bf16-kernel      0 pool-bf16-kernel !
Variable pool-q8-gemm-kernel   0 pool-q8-gemm-kernel !
Variable pool-f16-gemm-kernel  0 pool-f16-gemm-kernel !
Variable pool-bf16-gemm-kernel 0 pool-bf16-gemm-kernel !
Variable native-backend-active 0 native-backend-active !

[THEN]

\ ---------------------------------------------------------------------------
\ Numerical worker-partition identity for persistent-state compatibility.
\
\ A partition policy can change which rows share a worker slice and therefore
\ which reduction tree an odd/internal tail uses. The identity below is part of
\ Qwen's model signature and the SmolLM2 KV signature.
\
\ `partition-align4` is the built-in default. It keeps interior worker
\ boundaries at multiples of 4 rows while M >= 4*nw, which makes the effective
\ row partition worker-count invariant, but it delegates to `partition-uniform`
\ whenever M < 4*nw, which does NOT. The compatibility token therefore returns
\ the live worker count for align4 unless the bound architecture has published
\ a minimum partitioned matrix height (`pool-partition-min-m`; the pool
\ GEMV/GEMM wrappers run M <= 64 single-caller, so only M > 64 matrices are
\ ever partitioned) that proves M >= 4*nw for every partitioned shape. Without
\ a published bound the rule is conservative: worker-count changes invalidate.
\ ---------------------------------------------------------------------------
s" pool-partition-identity" find-name 0= [IF]
Variable pool-partition-min-m 0 pool-partition-min-m !
: pool-partition-identity ( -- xt|0 )
  s" pool-partitioner" find-name ?dup if name>interpret defer@ else 0 then ;
: pool-partition-align4-xt ( -- xt|0 )
  s" partition-align4" find-name ?dup if name>interpret else 0 then ;
: pool-partition-compat-nw ( -- n )
  pool-partition-identity { p }
  s" pool-nw" find-name ?dup if name>interpret @ else 1 then { nw }
  p 0<> p pool-partition-align4-xt = and if
    pool-partition-min-m @ { min-m }
    min-m 0<> min-m nw 4 * >= and if 0 exit then
  then
  nw ;
[THEN]

\ R8/009I.4R.3-V1 — caller-slice execution shim for the M <= 64 inline GEMV
\ paths of the pool wrappers. The replaceable kernel is run under `catch` so
\ the wrapper can release the pool lock before rethrowing, the same pattern
\ the GEMM singleton path already uses.
s" (gemv-dispatch-single)" find-name 0= [IF]
: (gemv-dispatch-single) ( W x y M K kxt -- ) execute ;
[THEN]
