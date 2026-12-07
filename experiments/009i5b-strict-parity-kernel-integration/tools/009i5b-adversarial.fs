\ FORTHBrain 009I.5B — Adversarial binary64-contract fixture for the qualified
\ strict-parity candidates.
\
\ Adapted from the R002 tool
\ (experiments/r002-m3-max-hardware-optimization/tools/r002-adversarial-f64-test.fs).
\ K=264, M=8: the exact mathematical sum of every row is 3.875, which a
\ binary32 accumulator loses completely (2^24 + 0.015625 == 2^24 in binary32).
\ The deliberate wrong.bf16.f32acc control MUST remain detectable (mismatches =
\ all rows); the candidates, production incumbents and portable serial
\ references must all produce the exact binary32 value 0x40780000.
\
\ Exit status is decided in a colon definition and is non-zero when the
\ deliberate control fails to be detected or any candidate mismatches.

require r002e-common.fs
require r002e-wrong-candidates.fs
require ../../../src/arm64/bind-r002-strict.fs

: mark ( -- ) outfile-id flush-file drop ;

: u16-bf16-1.0    $3F80 ;
: u16-bf16--1.0   $BF80 ;
: u16-bf16-0.0625 $3D80 ;  \ 0.0625 exact in BF16 (2^-4)
: u16-f16-1.0     $3C00 ;
: u16-f16--1.0    $BC00 ;
: u16-f16-0.0625  $2C00 ;  \ 0.0625 exact in FP16

: fill-adv-inputs ( W x M K bf16? -- )
  { W x M K bf16? }
  M 0 ?do
    K 0 ?do
      i 8 < if
        bf16? if u16-bf16-1.0 else u16-f16-1.0 then
      else
        i K 8 - >= if
          bf16? if u16-bf16--1.0 else u16-f16--1.0 then
        else
          bf16? if u16-bf16-0.0625 else u16-f16-0.0625 then
        then
      then
      W j K 2 * * + i 2 * + w!
    loop
  loop
  K 0 ?do
    i 8 < i K 8 - >= or if
      16777216e0
    else
      0.25e0
    then
    x i 4 * + sf!
  loop ;

Create exp-buf 4 allot
3.875e0 exp-buf sf!
: exp-u32 ( -- u ) exp-buf l@ ;

Variable g-fail   0 g-fail !
Variable g-cases  0 g-cases !

\ If expect-bad? is true the kernel MUST mismatch (deliberate control); if
\ false it must match the exact binary32 value exactly.
: test-adv-gemv ( xt na nu bf16? expect-bad? -- )
  { xt na nu bf16? ebad }
  8 { M }  264 { K }
  M K 2 * * allocate throw { W }
  K 4 * allocate throw { x }
  M 4 * allocate throw { y }
  W x M K bf16? fill-adv-inputs
  y M 4 * 0 fill
  W x y M K xt execute
  0 { nbad }
  M 0 ?do
    y i 4 * + l@ exp-u32 <> if nbad 1+ to nbad then
  loop
  1 g-cases +!
  nbad 0<> ebad 0<> xor if 1 g-fail +! then
  ." 009I5B_ADV_GEMV kernel=" na nu type
  ."  expected_f32=3.875 expected_u32=" exp-u32 hex.
  ."  got_r0_u32=" y l@ hex. ."  mismatches=" nbad .
  ."  expect_bad=" ebad . cr mark
  W free throw x free throw y free throw ;

: i5b-exit ( -- )
  g-fail @ 0<> if
    ." 009I5B_ADV_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
    ."  status=FAIL" cr mark
    1 (bye)
  then
  ." 009I5B_ADV_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
  ."  status=PASS" cr mark
  0 (bye) ;

." 009I5B_ADV_START" cr mark

\ The deliberate binary32-accumulation control MUST be detected.
' wrong-gemv-bf16-f32acc   s" wrong.bf16.f32acc"    true  true   test-adv-gemv
\ Portable serial binary64 references (numerical oracle).
' gemv-bf16-f32            s" bf16.portable"        true  false  test-adv-gemv
' gemv-f16-f32             s" f16.portable"         false false  test-adv-gemv
\ Production incumbents.
' gemv-bf16-f32-forth-fused2 s" bf16.fused2"        true  false  test-adv-gemv
' gemv-f16-f32-forth-fused2  s" f16.fused2"         false false  test-adv-gemv
\ The qualified strict candidates.
' r002-bf16-f2-pw-ldnp     s" bf16.r002.f2_pw_ldnp" true  false  test-adv-gemv
' r002-f16-f2-pw-ldnp      s" f16.r002.f2_pw_ldnp"  false false  test-adv-gemv

." 009I5B_ADV_DONE" cr mark
i5b-exit
bye