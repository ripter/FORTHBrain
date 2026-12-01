\ Independent diagnostic; include the checkout's src/model-forward.fs first.
\ The finite 2048 vector needs a Q8_1 sum of about 65536, beyond FP16 range.
create input 128 allot
create portable 36 allot
create native 36 allot
create weights 20 allot
: fill-input ( n -- )
  32 0 do dup s>f input i 4 * + sf! loop drop ;
: quantize-both ( -- )
  input portable 32 quantize-f32>q8_1-scalar
  input native 32 quantize-f32>q8_1-forth-neon ;
: show-q8 ( addr -- ) dup u16@ . 2 + u16@ . ;
2047 fill-input quantize-both
." finite_2047_d_s_portable_native " portable show-q8 native show-q8 cr
2048 fill-input quantize-both
." finite_2048_d_s_portable_native " portable show-q8 native show-q8 cr
weights 20 $11 fill $3c00 weights u16! 0 weights 2 + u16!
." finite_2048_q4_1_dot " weights native 32 dot-q4_1-q8_1 f. cr
1 fill-input $7fc00000 input l! quantize-both
." nan_d_s_portable_native " portable show-q8 native show-q8 cr
bye
