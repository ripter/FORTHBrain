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
