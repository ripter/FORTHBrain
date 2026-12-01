\ Portable Forth backend package — no libcc, no native library, no POSIX threads.

\ Thin backend-owned row loop over the existing portable Q4_0 x Q8_0 dot word.
\ This is not a new numerical primitive; the numerical reduction is dot-q4-q8.
: portable-gemv-q4 ( W x y M K -- )
  dup 5 rshift 18 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q4-q8
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;

' portable-gemv-q4        s" portable.q4.rowloop"  s" gemv.q4_0.q8_0" s" any" 2 backend-register drop
' gemv-q8_0-q8_0-scalar   s" portable.q8.scalar"   s" gemv.q8_0.q8_0" s" any" 2 backend-register drop
' gemv-q4_1-q8_1-scalar   s" portable.q41.scalar"  s" gemv.q4_1.q8_1" s" any" 2 backend-register drop
' quantize-f32>q8_0-scalar s" portable.quant.q8_0" s" quant.q8_0.f32" s" any" 0 backend-register drop
' quantize-f32>q8_1-scalar s" portable.quant.q8_1" s" quant.q8_1.f32" s" any" 0 backend-register drop

." PORTABLE_BACKEND_LOADED" cr
