\ R003.G.2D — native CPU incumbent reference for binary triple fixtures.
\ Reads N x (alpha f32, dtb f32, a f32) [12 B/element] from IN_FILE, runs the
\ actual portable Forth `ssm-gate-f32` (binary64 libm exp/log) and writes
\ N x 16 B records: g f32 bits at +0, decay f64 bits at +8 (4 B pad).
\ Usage: IN_FILE=... OUT_FILE=... gforth gating_ref.fs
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
  bytes 12 / to n
  n 16 * allocate throw to out
  n 0 ?do
    buf i 12 * + { p }
    out i 16 * + { gp }
    p p 4 + p 8 + gp 1 ssm-gate-f32
    gp sf@ fexp gp 8 + df!
  loop
  outa outu w/o create-file throw to fd
  out n 16 * fd write-file throw
  fd close-file throw
  out free throw fa free throw
  cr ." GATE_REF_DONE n=" n 0 .r cr ;

run bye
