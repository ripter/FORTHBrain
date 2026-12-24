\ R003.G.2D — native CPU incumbent reference for binary f32 sigmoid fixtures.
\ Reads N x f32 from IN_FILE, runs portable Forth `ssm-sigmoid-f32` in place,
\ writes N x f32 bits to OUT_FILE.
require ../../../forthbrain.fs
require ../../../src/qwen35-recurrent.fs
: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;
: run ( -- )
  { | ina inu fa fn buf n bytes out outa outu fd }
  s" IN_FILE" s" " env-s to inu to ina
  s" OUT_FILE" s" " env-s to outu to outa
  ina inu slurp-file to fn to fa
  fn to bytes fa to buf
  bytes 4 / to n
  n 4 * allocate throw to out
  buf out bytes move
  out n ssm-sigmoid-f32
  outa outu w/o create-file throw to fd
  out bytes fd write-file throw
  fd close-file throw
  out free throw fa free throw
  cr ." SIGMOID_REF_DONE n=" n 0 .r cr ;
run bye
