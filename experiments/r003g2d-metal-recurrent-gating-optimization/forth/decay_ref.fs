\ R003.G.2D — native CPU incumbent reference for f32-g decay fixtures.
\ Reads N x f32 g from IN_FILE, writes N x f64 fexp(g) to OUT_FILE.
require ../../../forthbrain.fs
: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;
: run ( -- )
  { | ina inu fa fn buf n bytes out outa outu fd }
  s" IN_FILE" s" " env-s to inu to ina
  s" OUT_FILE" s" " env-s to outu to outa
  ina inu slurp-file to fn to fa
  fn to bytes fa to buf
  bytes 4 / to n
  n 16 * allocate throw to out
  n 0 ?do
    buf i 4 * + sf@ fexp out i 16 * + df!
  loop
  outa outu w/o create-file throw to fd
  out n 16 * fd write-file throw
  fd close-file throw
  out free throw fa free throw
  cr ." DECAY_REF_DONE n=" n 0 .r cr ;
run bye
