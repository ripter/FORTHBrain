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
