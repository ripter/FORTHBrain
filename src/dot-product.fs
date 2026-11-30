\ Input: IEEE binary32 contiguous buffers, 4-byte aligned; n>=0.
\ Results on the Gforth floating stack are binary64. Neither word is FP32 arithmetic.
\ Memory remains owned by caller. Empty vector returns +0.
: dot-f32 ( x y n -- ) ( F: -- result )
  { x y n }
  0e
  n 0 ?do
    x i 4 * + sf@ y i 4 * + sf@ f* f+
  loop ;

\ Pointer-advancing optimization; no repeated index multiplication.
: dot-f32-ptr ( x y n -- ) ( F: -- result )
  { x y n }
  0e
  n 0 ?do
    x sf@ y sf@ f* f+
    x 4 + to x
    y 4 + to y
  loop ;
