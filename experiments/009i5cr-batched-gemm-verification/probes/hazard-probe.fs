\ FORTHBrain 009I.5C.R — Guard-necessity hazard probe.
\
\ Calls the raw research kernels DIRECTLY, bypassing the production bounded
\ dispatchers, at the shapes the dispatchers are documented to exclude:
\   B > 8, K > 16384, and B <= 3 with K > 5120.
\
\ Purpose: establish independently that the documented hazards are real and
\ that the production dispatcher guard (src/r002-gemm-native.fs) is what
\ prevents them. This probe is intentionally hazardous and is run in its own
\ process. Output buffers are over-allocated so that any out-of-range write
\ lands inside this process's own allocation rather than corrupting the heap.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

s" apple-arm64" backend-load s" apple backend loaded" check

$10000 constant PAD

: hz2 ( xt na nu B M K -- ) { xt na nu B M K }
  M K 2 * * PAD + allocate throw { W }
  B K * 4 * PAD + allocate throw { X }
  B M * 4 * PAD + allocate throw { Yb }
  B M * 4 * PAD + allocate throw { Yr }
  W M K * 2 * 0 fill
  X B K * 4 * 0 fill
  Yb B M * 4 * PAD + $77 fill
  Yr B M * 4 * PAD + $77 fill
  W X Yr B M K M gemm-bf16-f32-raw
  W X Yb B M K M xt execute
  0 { ndiff }
  B M * 4 * 0 ?do Yb i + c@ Yr i + c@ <> if ndiff 1+ to ndiff then loop
  0 { npad }
  B M * 4 * PAD + B M * 4 * ?do Yb i + c@ $77 <> if npad 1+ to npad then loop
  ." HZ kernel=" na nu type ."  B=" B . ."  M=" M . ."  K=" K .
  ."  out_bytes_differing_from_incumbent=" ndiff .
  ."  pad_bytes_written=" npad . cr flushout
  W free throw X free throw Yb free throw Yr free throw ;

: main ( -- )
  ." HZ_BEGIN" cr flushout
  \ --- K > 16384 (documented b4_pw silent-return hazard) -------------------
  ['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.b4_pw"   2 7  16385 hz2
  ['] r002-f16-gemm-b4-pw-raw   s" f16.r002.b4_pw"    2 7  16385 hz2
  ['] r002-bf16-gemm-l1tile-raw s" bf16.r002.l1tile"  2 7  16385 hz2
  ['] r002-f16-gemm-l1tile-raw  s" f16.r002.l1tile"   2 7  16385 hz2
  \ --- B > 8 (unmeasured regime) --------------------------------------------
  ['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.b4_pw"   9  33 1033 hz2
  ['] r002-f16-gemm-b4-pw-raw   s" f16.r002.b4_pw"    16 65 2048 hz2
  ['] r002-bf16-gemm-l1tile-raw s" bf16.r002.l1tile"  9  33 1033 hz2
  ['] r002-f16-gemm-l1tile-raw  s" f16.r002.l1tile"   16 65 2048 hz2
  \ --- B <= 3 with K > 5120 (documented -37% regression regime) -------------
  ['] r002-bf16-gemm-b4-pw-raw  s" bf16.r002.b4_pw"   2 33 6144 hz2
  ['] r002-f16-gemm-b4-pw-raw   s" f16.r002.b4_pw"    3 33 6144 hz2
  \ --- control: production dispatcher at the same shapes --------------------
  ['] r002-gemm-bf16-raw        s" bf16.r002.dispatch" 2 7  16385 hz2
  ['] r002-gemm-bf16-raw        s" bf16.r002.dispatch" 9  33 1033 hz2
  ['] r002-gemm-bf16-raw        s" bf16.r002.dispatch" 16 65 2048 hz2
  ['] r002-gemm-bf16-raw        s" bf16.r002.dispatch" 2 33 6144  hz2
  ['] r002-gemm-f16-raw         s" f16.r002.dispatch"  2 7  16385 hz2
  ['] r002-gemm-f16-raw         s" f16.r002.dispatch"  16 65 2048 hz2
  ." HZ_END" cr flushout ;
main
bye
