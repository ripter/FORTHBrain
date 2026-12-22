require ../../../src/nn-ops.fs
: env-or ( ca cu da du -- addr u )
  { ca cu da du | a u } ca cu getenv to u to a u 0= if da du else a u then ;

Create hdr 64 allot
Create f32tmp 4 allot
Variable ib Variable nb Variable Bv Variable nhv Variable slot0v Variable stridev
Variable rowsv Variable outbuf Variable explen Variable maxlen Variable probslen
Variable rcur Variable nvalidv
FVariable mvar FVariable tot FVariable invv FVariable ev

: h32 ( idx -- n ) 4 * hdr + l@ $ffffffff and ;
: exp-ptr ( row i -- addr )
  { row i } outbuf @ maxlen @ + row stridev @ * 8 * + i 8 * + ;
: prob-ptr ( row i -- addr )
  { row i } outbuf @ maxlen @ + explen @ + row stridev @ * 4 * + i 4 * + ;
: max-ptr ( row -- addr ) 4 * outbuf @ + ;
: score-ptr ( row i -- addr )
  { row i } ib @ 64 + row stridev @ * 4 * + i 4 * + ;

: main ( -- )
  { | in-a in-u in-b nbytes }
  s" R4D_IN" s" " env-or to in-u to in-a
  in-a in-u slurp-file to nbytes to in-b
  in-b ib ! nbytes nb !
  in-b hdr 64 move
  0 h32 Bv !  1 h32 nhv !  2 h32 slot0v !  3 h32 stridev !
  Bv @ nhv @ * rowsv !
  rowsv @ 4 * maxlen !
  rowsv @ stridev @ * 8 * explen !
  rowsv @ stridev @ * 4 * probslen !
  maxlen @ explen @ + probslen @ +
  allocate throw outbuf !
  outbuf @ maxlen @ explen @ + probslen @ + 0 fill
  rowsv @ 0 ?do
    i rcur !
    i nhv @ / slot0v @ + 1 + nvalidv !
    rcur @ 0 score-ptr sf@ mvar f!
    nvalidv @ 1 ?do
      mvar f@ rcur @ i score-ptr sf@ fmax mvar f!
    loop
    mvar f@ f32tmp sf! f32tmp l@ rcur @ max-ptr !
    0e tot f!
    nvalidv @ 0 ?do
      rcur @ i score-ptr sf@ mvar f@ f- fexp ev f!
      ev f@ f32tmp sf! f32tmp l@ rcur @ i prob-ptr !
      tot f@ ev f@ f+ tot f!
      ev f@ rcur @ i exp-ptr df!
    loop
    1e tot f@ f/ invv f!
    nvalidv @ 0 ?do
      rcur @ i exp-ptr df@ f32tmp sf! f32tmp sf@ invv f@ f* f32tmp sf!
      f32tmp l@ rcur @ i prob-ptr !
    loop
  loop
  s" R4D_OUT" s" build/tmp/r003f4d/out.bin" env-or w/o create-file throw { fd }
  outbuf @ maxlen @ explen @ + probslen @ + fd write-file throw
  fd close-file throw
  ." SOFTMAX_GFORTH_DONE" cr ;

main bye
