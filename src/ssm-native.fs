s" ssm-conv-f32-forth-neon" find-name 0= [IF]
\ FORTHBrain Experiment 009H.1 — Independently Loadable Native SSM Module.
\
\ Loads the Forth-authored ARM64 NEON Gated DeltaNet and causal-convolution
\ kernels on the main thread.  It does not touch any active DEFER operation;
\ callers select the candidates through the modular backend registry.

require arm64/bind-ssm.fs

\ Explicit-dimension descriptor for the eight-argument native ABI.
Create ssm-dims 3 cells allot

: ssm-delta-f32-native ( state q k v decay beta out n-v n-k s-k -- )
  { st qp kp vp dv bp outp nvh nkh skh }
  nvh ssm-dims !
  nkh ssm-dims cell+ !
  skh ssm-dims 2 cells + !
  st qp kp vp dv bp outp ssm-dims ssm-delta-f32-forth-neon ;

\ Prewarm the libcc bindings on the main thread (zero dimensions are no-ops).
0 0 0 0 0 0 0 0 0 0 ssm-delta-f32-native
0 0 0 0 0 0 0 ssm-conv-f32-forth-neon
[THEN]

s" pool-ssm-delta" find-name 0= s" pool-run-slices" find-name 0<> and [IF]
\ Head- and channel-partitioned worker-pool wrappers over the existing
\ Forth-authored ARM64 NEON SSM kernels. Each worker writes strictly disjoint
\ output/state slices and produces bit-identical results to 1-worker native.

Create ssm-w-dims MAX-WORKERS 3 * cells allot
Variable ssm-j-st
Variable ssm-j-q
Variable ssm-j-k
Variable ssm-j-v
Variable ssm-j-dv
Variable ssm-j-bp
Variable ssm-j-out
Variable ssm-j-nv
Variable ssm-j-nk
Variable ssm-j-sk

: ssm-delta-slice ( tid -- )
  { tid }
  tid pool-nw @ ssm-j-nv @ partition-uniform { h0 cnt }
  cnt 0 <= if exit then
  ssm-j-sk @ { sk }
  ssm-j-nk @ { nk }
  sk 4 * { vec-b }
  sk sk * 4 * { mat-b }
  ssm-w-dims tid 3 * cells + { dptr }
  1  dptr !
  1  dptr cell+ !
  sk dptr 2 cells + !
  cnt 0 do
    h0 i + { h }
    h nk mod { hk }
    ssm-j-st  @ h  mat-b * +
    ssm-j-q   @ hk vec-b * +
    ssm-j-k   @ hk vec-b * +
    ssm-j-v   @ h  vec-b * +
    ssm-j-dv  @ h  8 *     +
    ssm-j-bp  @ h  4 *     +
    ssm-j-out @ h  vec-b * +
    dptr
    ssm-delta-f32-forth-neon
  loop ;

: pool-ssm-delta ( state q k v decay beta out n-v n-k s-k -- )
  pool-active @ 0= if ssm-delta-f32-native exit then
  { st qp kp vp dv bp outp nvh nkh skh }
  nvh 1 <= skh 0 <= or if
    st qp kp vp dv bp outp nvh nkh skh ssm-delta-f32-native exit
  then
  \ Acquire before publishing any worker-visible field.
  pool-acquire
  st   ssm-j-st  !
  qp   ssm-j-q   !
  kp   ssm-j-k   !
  vp   ssm-j-v   !
  dv   ssm-j-dv  !
  bp   ssm-j-bp  !
  outp ssm-j-out !
  nvh  ssm-j-nv  !
  nkh  ssm-j-nk  !
  skh  ssm-j-sk  !
  ['] ssm-delta-slice ['] (pool-run-slices-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;

Variable ssm-c-x
Variable ssm-c-hist
Variable ssm-c-out
Variable ssm-c-nh
Variable ssm-c-w
Variable ssm-c-cd
Variable ssm-c-k

: ssm-conv-slice ( tid -- )
  { tid }
  tid pool-nw @ ssm-c-cd @ partition-uniform { c0 cnt }
  cnt 0 <= if exit then
  ssm-c-k @ { kk }
  kk 1- { nh }
  ssm-c-x    @ c0 4 * +
  ssm-c-hist @ c0 nh * 4 * +
  ssm-c-out  @ c0 4 * +
  ssm-c-nh   @ c0 nh * 4 * +
  ssm-c-w    @ c0 kk * 4 * +
  cnt
  kk
  ssm-conv-f32-forth-neon ;

: pool-ssm-conv ( x hist out newhist w conv-dim kernel -- )
  pool-active @ 0= if ssm-conv-f32-forth-neon exit then
  { xp hp outp nhp wp cd kk }
  cd 64 <= if
    xp hp outp nhp wp cd kk ssm-conv-f32-forth-neon exit
  then
  \ Acquire before publishing any worker-visible field.
  pool-acquire
  xp   ssm-c-x    !
  hp   ssm-c-hist !
  outp ssm-c-out  !
  nhp  ssm-c-nh   !
  wp   ssm-c-w    !
  cd   ssm-c-cd   !
  kk   ssm-c-k    !
  ['] ssm-conv-slice ['] (pool-run-slices-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;
[THEN]
