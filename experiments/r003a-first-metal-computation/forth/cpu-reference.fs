\ R003.A independent portable Forth CPU references.
\ Inputs and outputs are binary32 arrays.  Every multiply and accumulation is
\ performed on Gforth's binary64 float stack; only the final result is rounded
\ to binary32.  No production deferred operation is called or modified.

: cpu-vector-add ( lhs rhs output count -- )
  { lhs rhs output count }
  count 0 ?do
    lhs i 4 * + sf@  rhs i 4 * + sf@  f+
    output i 4 * + sf!
  loop ;

\ ( lhs rhs count -- ) ( F: -- binary64-sum ).  Caller owns final rounding.
: cpu-dot-product ( lhs rhs count -- ) ( F: -- sum )
  { lhs rhs count }
  0e
  count 0 ?do
    lhs i 4 * + sf@  rhs i 4 * + sf@  f*  f+
  loop ;

: cpu-dense-gemv ( weights input output rows cols -- )
  { weights input output rows cols }
  rows 0 ?do
    0e
    cols 0 ?do
      weights j cols * i + 4 * + sf@
      input i 4 * + sf@ f* f+
    loop
    output i 4 * + sf!
  loop ;

\ Shared row-major A[M,K] times independent row-major X[B,K,N],
\ output row-major C[B,M,N].  The four-level batch problem is reduced to
\ three nested loops by deriving each batch's base pointers first.
: cpu-dense-batched-gemm ( weights input output batch rows cols inner -- )
  { weights input output batch rows cols inner }
  batch 0 ?do
    input i inner cols * * 4 * + { input-batch }
    output i rows cols * * 4 * + { output-batch }
    rows 0 ?do
      cols 0 ?do
        0e
        inner 0 ?do
          weights k inner * i + 4 * + sf@
          input-batch i cols * j + 4 * + sf@ f* f+
        loop
        output-batch j cols * i + 4 * + sf!
      loop
    loop
  loop ;
