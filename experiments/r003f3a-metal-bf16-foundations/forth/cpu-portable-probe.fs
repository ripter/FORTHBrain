\ R003.F.3A — Portable CPU scalar vs production native BF16 arithmetic probe.
\ Small bounded executable evidence for NUMERICAL-FEASIBILITY.md.
require ../../../forthbrain.fs
require ../../../src/bf16-native.fs

8 constant K
8 constant M
M K * 2 * allocate throw value W
K 4 * allocate throw value X
M 4 * allocate throw value YP
M 4 * allocate throw value YF

: set-w ( base idx bits -- ) { a idx bits } bits a idx 2 * + w! ;
: set-x ( base idx bits -- ) { a idx bits } bits a idx 4 * + l! ;

: init-fixture ( -- )
  W M K * 2 * 0 fill
  X K 4 * 0 fill
  M 0 ?do
    W i K * 2 * + 0 $3f80 set-w
    W i K * 2 * + 2 $3f80 set-w
    W i K * 2 * + 4 $bf80 set-w
    W i K * 2 * + 6 $3f80 set-w
  loop
  X 0 $5d800000 set-x
  X 2 $3f800000 set-x
  X 4 $5d800000 set-x
  X 6 $3f800000 set-x ;

: show-pair ( label-a label-u Mrows -- )
  { la lu mm }
  W X YP mm K gemv-bf16-f32
  W X YF mm K gemv-bf16-f32-forth-fused2
  ." CPUPORT " la lu type ."  M=" mm 0 .r
  mm 0 ?do
    ."  row" i 0 .r ." _portable=" YP i 4 * + l@ hex.
    ."  row" i 0 .r ." _fused2=" YF i 4 * + l@ hex.
    ."  eq" i 0 .r ." =" YP i 4 * + l@ YF i 4 * + l@ = if 1 else 0 then 0 .r
  loop cr ;

: init-subnormal ( -- )
  W M K * 2 * 0 fill
  X K 4 * 0 fill
  W 0 $0001 set-w
  X 0 $3f800000 set-x ;

: main ( -- )
  depth fdepth { d0 fd0 }
  init-fixture
  s" tree_order_fixture" 1 show-pair
  s" tree_order_fixture" 2 show-pair
  init-subnormal
  s" subnormal_min" 1 show-pair
  depth d0 = fdepth fd0 = and 0= if ." CPUPORT_STACK_FAIL" cr 1 (bye) then
  ." CPUPORT_DONE" cr ;

main bye
