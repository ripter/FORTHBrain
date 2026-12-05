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
\ Qwen's model signature and the SmolLM2 KV signature. The built-in align4
\ policy is treated as reduction-tree-invariant across worker counts on the
\ tested model shapes; any other (including custom) policy also captures the
\ live worker count so changes invalidate conservatively.
\ ---------------------------------------------------------------------------
s" pool-partition-identity" find-name 0= [IF]
: pool-partition-identity ( -- xt|0 )
  s" pool-partitioner" find-name ?dup if name>interpret defer@ else 0 then ;
: pool-partition-align4-xt ( -- xt|0 )
  s" partition-align4" find-name ?dup if name>interpret else 0 then ;
: pool-partition-compat-nw ( -- n )
  pool-partition-identity { p }
  p 0<> p pool-partition-align4-xt = and if 0 exit then
  s" pool-nw" find-name ?dup if name>interpret @ else 1 then ;
[THEN]
