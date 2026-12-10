\ FORTHBrain 009I.5C — Production emit driver for the qualified R002 BF16 batched
\ GEMM candidates (`_r002_bf16_gemm_b4_pw` and `_r002_bf16_gemm_l1tile`, with
\ internal callee `_r002_bf16_gemm_f64x`).
\
\ `generate-r002-gemm.fs` is a verbatim copy of the R002 research generator
\ (`experiments/r002-m3-max-hardware-optimization/kernels/generate-r002-u16-gemm.fs`)
\ with only its standalone entrypoint guarded. `_r002_f32_to_f64` is omitted.

1 constant R002-GEMM-LIB-ONLY
require generate-r002-gemm.fs

s" .text" line

true  s" _r002_bf16_gemm_f64x"   s" Lbgx" emit-gemm-f64x
s" _r002_bf16_gemm_b4_pw" s" _r002_bf16_gemm_f64x" s" Lbgw" emit-gemm-b4-pw-wrapper
true  s" _r002_bf16_gemm_l1tile" s" _r002_bf16_gemm_b4_pw" s" Lbgl" emit-gemm-l1tile

bye
