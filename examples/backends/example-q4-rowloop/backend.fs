\ Independently supplied example backend outside the built-in package directories.
\ It provides one valid Q4_0 x Q8_0 candidate using the portable dot primitive.

: example-gemv-q4 ( W x y M K -- )
  dup 5 rshift 18 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q4-q8
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;

' example-gemv-q4 s" example.q4.rowloop" s" gemv.q4_0.q8_0" s" any" 5 backend-register drop
." EXAMPLE_BACKEND_LOADED" cr
