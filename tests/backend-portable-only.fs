\ 009A — portable-only backend execution without native libraries or libcc.
require ../src/backends.fs
s" portable" backend-load Value portable-ok
." LOAD_PORTABLE=" portable-ok . cr
." PORTABLE_CANDIDATES=" backend-count . cr

\ Zero-filled Q4_0/Q8_0 blocks at the documented layouts; the numerical result is 0.
Create w4 36 allot
Create x8 34 allot
Create y8 8 allot
w4 36 0 fill
x8 34 0 fill
y8 8 0 fill
w4 x8 y8 2 32 portable-gemv-q4
." DOT0=" y8 sf@ f. ." DOT1=" y8 4 + sf@ f. cr

\ Portable quantizer and Q4_1/Q8_1 scalar path.
Create f32src 32 floats allot
Create q81 36 allot
f32src 32 4 * 0 fill
f32src q81 32 quantize-f32>q8_1-scalar
." QUANT_D=" q81 w@ . cr
." PORTABLE_ONLY_OK" cr
bye
