\ R003.F.3A — CPU-versus-Metal BF16 projection qualification harness.
\
\ Bounded, deterministic synthetic fixtures executed on the actual M3 Max GPU.
\ Compares the three explicit Metal reference variants against the production
\ CPU BF16 operation boundary:
\   * B=1 CPU reference: gemv-bf16-f32-forth-fused2 (production GEMV)
\   * B>1 CPU reference: gemm-bf16-f32-forth-neon   (production batched GEMM;
\     B=1 delegates to the same fused2 GEMV)
\ Reports exact differing element/byte counts, max absolute error, max scaled
\ relative error (denominator max(|cpu|,1)), nonfinite counts/mismatches,
\ repeatability, device output canaries, and data/FP stack balance.
\
\ Exact numerical qualification applies ONLY to kernel=emu64 (strict parity).
\ kernel=seq and kernel=tree are approximate research results; their metrics are
\ recorded without relaxing any exact gate. No production binding is changed.

require ../../../forthbrain.fs
require ../../../src/bf16-native.fs
require ../../../src/model-native.fs
require ../../../src/f16-native.fs
require ../../../src/gemm-native.fs
require metal-bf16-ref.fs

64 constant CANARY
20 constant MAX-M
5120 constant MAX-K
16 constant MAX-B
MAX-M MAX-K * 2 * constant MAX-W-BYTES
MAX-B MAX-K * 4 * constant MAX-X-BYTES
MAX-B MAX-M * 4 * constant MAX-Y-BYTES
MAX-W-BYTES CANARY 2 * + constant MAX-W-DEV
MAX-X-BYTES CANARY 2 * + constant MAX-X-DEV
MAX-Y-BYTES CANARY 2 * + constant MAX-Y-DEV

Create W-HOST MAX-W-BYTES allot
Create X-HOST MAX-X-BYTES allot
Create Y-CPU  MAX-Y-BYTES allot
Create Y-GPU1 MAX-Y-BYTES allot
Create Y-GPU2 MAX-Y-BYTES allot

Variable c-pat Variable c-B Variable c-M Variable c-K
Variable c-wbytes Variable c-xbytes Variable c-ybytes Variable c-n
0 Value q-wdb 0 Value q-xdb 0 Value q-ydb

Variable lcg-state 2463534242 lcg-state !
: lcg-reset ( -- ) 2463534242 lcg-state ! ;
: lcg-next ( -- u )
  lcg-state @ 1103515245 * 12345 + $ffffffff and
  dup lcg-state ! ;

Create p1-w
  $0000 , $8000 , $0001 , $007f , $8001 ,
  $807f , $0080 , $8080 , $3f80 , $bf80 ,
10 constant P1N
Create p1-x
  $00000000 , $80000000 , $00000001 , $007fffff , $80000001 ,
  $807fffff , $00800000 , $80800000 , $3f800000 , $bf800000 ,
Create p4-w
  $7f7f , $ff7f , $7f7f , $ff7f , $7f7f , $ff7f , $0080 , $8080 ,
8 constant P4N
Create p4-x
  $3f800000 , $3f000000 , $3e800000 , $3e000000 ,
  $3d800000 , $3d000000 , $3f800000 , $3f800000 ,
Create p5-w
  $7f80 , $ff80 , $7f81 , $7fc2 , $ffbf , $3f80 , $bf80 , $0000 ,
8 constant P5N
Create p5-x
  $7f800000 , $ff800000 , $7f810000 , $7fc20000 ,
  $ffbf0000 , $3f800000 , $bf800000 , $00000000 ,

: arr@ ( arr idx n -- bits ) { a idx nn } a idx nn mod cells + @ ;

: pat-w-bits ( pat row col K -- bits )
  { pat r c Kk | m }
  c 8 mod to m
  pat 0 = if
    lcg-next 1 and 15 lshift
    lcg-next 17 mod 118 + 7 lshift or
    lcg-next 127 and or
    exit
  then
  pat 1 = if p1-w c P1N arr@ exit then
  pat 2 = if
    m 0 = if $3f80 exit then
    m 2 = if $3f80 exit then
    m 4 = if $bf80 exit then
    m 6 = if $3f80 exit then
    0 exit
  then
  pat 3 = if
    c 8 < if $3f80 exit then
    c Kk 8 - >= if $bf80 exit then
    $3d80 exit
  then
  pat 4 = if p4-w c P4N arr@ exit then
  pat 5 = if p5-w c P5N arr@ exit then
  0 ;

: pat-x-bits ( pat row col K -- bits )
  { pat r c Kk | m }
  c 8 mod to m
  pat 0 = if
    lcg-next 1 and 31 lshift
    lcg-next 10 mod 123 + 23 lshift or
    lcg-next $7fffff and or
    exit
  then
  pat 1 = if p1-x c P1N arr@ exit then
  pat 2 = if
    m 0 = if $5d800000 exit then
    m 2 = if $3f800000 exit then
    m 4 = if $5d800000 exit then
    m 6 = if $3f800000 exit then
    0 exit
  then
  pat 3 = if
    c 8 < c Kk 8 - >= or if $4b800000 exit then
    $3e800000 exit
  then
  pat 4 = if p4-x c P4N arr@ exit then
  pat 5 = if p5-x c P5N arr@ exit then
  0 ;

: fill-inputs ( pat B M K -- )
  { pat Bb Mm Kk }
  lcg-reset
  Mm 0 ?do
    Kk 0 ?do
      pat j i Kk pat-w-bits
      W-HOST j Kk * i + 2 * + w!
    loop
  loop
  Bb 0 ?do
    Kk 0 ?do
      pat j i Kk pat-x-bits
      X-HOST j Kk * i + 4 * + l!
    loop
  loop ;

\ ---------------------------------------------------------------------------
\ Metrics
\ ---------------------------------------------------------------------------
Variable c-diff-elems Variable c-diff-bytes
FVariable c-max-abs FVariable c-max-rel
Variable c-nonfin-cpu Variable c-nonfin-gpu Variable c-nonfin-mism
Variable c-nonfin-diff

: reset-metrics ( -- )
  0 c-diff-elems ! 0 c-diff-bytes !
  0e c-max-abs f! 0e c-max-rel f!
  0 c-nonfin-cpu ! 0 c-nonfin-gpu !
  0 c-nonfin-mism ! 0 c-nonfin-diff ! ;

: class-of ( bits -- class )
  $7fffffff and
  dup $7f800000 = if drop 1 exit then
  $7f800000 > if 2 else 0 then ;

: cmp-outputs ( cpu gpu n -- )
  { ca ga n }
  reset-metrics
  n 0 ?do
    ca i 4 * + l@ { cb }
    ga i 4 * + l@ { gb }
    cb gb <> if
      1 c-diff-elems +!
      cb gb xor { xb }
      xb $ff and 0<> if 1 c-diff-bytes +! then
      xb 8 rshift $ff and 0<> if 1 c-diff-bytes +! then
      xb 16 rshift $ff and 0<> if 1 c-diff-bytes +! then
      xb 24 rshift $ff and 0<> if 1 c-diff-bytes +! then
    then
    cb class-of { cbcl }
    gb class-of { gbcl }
    cbcl 0<> if 1 c-nonfin-cpu +! then
    gbcl 0<> if 1 c-nonfin-gpu +! then
    cbcl gbcl <> if 1 c-nonfin-mism +! then
    cb gb <> cbcl 0<> gbcl 0<> or and if 1 c-nonfin-diff +! then
    cbcl 0= gbcl 0= and cb gb <> and if
      ca i 4 * + sf@ ga i 4 * + sf@ f- fabs { F: d }
      d c-max-abs f@ f> if d c-max-abs f! then
      d ca i 4 * + sf@ fabs 1e fmax f/ { F: r }
      r c-max-rel f@ f> if r c-max-rel f! then
    then
  loop ;

\ ---------------------------------------------------------------------------
\ Device buffer helpers
\ ---------------------------------------------------------------------------
: alloc-dev-buffers ( -- )
  bf16ref-dev MAX-W-DEV metal-buffer to q-wdb
  bf16ref-dev MAX-X-DEV metal-buffer to q-xdb
  bf16ref-dev MAX-Y-DEV metal-buffer to q-ydb ;

: free-dev-buffers ( -- )
  q-ydb fbm-buffer-release 0 to q-ydb
  q-xdb fbm-buffer-release 0 to q-xdb
  q-wdb fbm-buffer-release 0 to q-wdb ;



: fill-dev-y-guards ( ybytes -- )
  { yb | yp }
  q-ydb fbm-buffer-contents to yp
  yp CANARY $a5 fill
  yp CANARY + yb + CANARY $a5 fill
  yp CANARY + yb $cc fill ;

: dev-y-guards-ok? ( ybytes -- flag )
  { yb | yp ok }
  q-ydb fbm-buffer-contents to yp
  true to ok
  CANARY 0 ?do yp i + c@ $a5 <> if false to ok then loop
  CANARY 0 ?do yp CANARY + yb + i + c@ $a5 <> if false to ok then loop
  ok ;

: dev-wx-guards-ok? ( -- flag )
  { | ok wp xp }
  true to ok
  q-wdb fbm-buffer-contents to wp
  q-xdb fbm-buffer-contents to xp
  CANARY 0 ?do wp i + c@ $5a <> if false to ok then loop
  CANARY 0 ?do wp CANARY + c-wbytes @ + i + c@ $5a <> if false to ok then loop
  CANARY 0 ?do xp i + c@ $5a <> if false to ok then loop
  CANARY 0 ?do xp CANARY + c-xbytes @ + i + c@ $5a <> if false to ok then loop
  ok ;

: upload-dev-wx ( -- )
  { | wp xp }
  q-wdb fbm-buffer-contents to wp
  q-xdb fbm-buffer-contents to xp
  wp CANARY $5a fill
  wp CANARY + c-wbytes @ + CANARY $5a fill
  xp CANARY $5a fill
  xp CANARY + c-xbytes @ + CANARY $5a fill
  c-wbytes @ 0> if W-HOST wp CANARY + c-wbytes @ move then
  c-xbytes @ 0> if X-HOST xp CANARY + c-xbytes @ move then ;

\ ---------------------------------------------------------------------------
\ Case runner
\ ---------------------------------------------------------------------------
Variable g-cases 0 g-cases !
Variable g-exact-fail 0 g-exact-fail !
Variable g-eng-fail 0 g-eng-fail !
Variable g-canary-fail 0 g-canary-fail !
Variable g-repeat-fail 0 g-repeat-fail !
Variable g-stack-fail 0 g-stack-fail !
Variable case-d0 Variable case-fd0

: run-kernel-and-measure ( kid -- )
  { kid | can1 can2 rep_ok exact stack_ok }
  kid bf16ref-select
  c-ybytes @ fill-dev-y-guards
  q-wdb CANARY q-xdb CANARY q-ydb CANARY
    c-M @ c-B @ c-M @ c-K @ bf16ref-dispatch
  c-ybytes @ dev-y-guards-ok? to can1
  q-ydb fbm-buffer-contents CANARY + Y-GPU1 c-ybytes @ move

  c-ybytes @ fill-dev-y-guards
  q-wdb CANARY q-xdb CANARY q-ydb CANARY
    c-M @ c-B @ c-M @ c-K @ bf16ref-dispatch
  c-ybytes @ dev-y-guards-ok? can1 and to can2
  q-ydb fbm-buffer-contents CANARY + Y-GPU2 c-ybytes @ move

  Y-GPU1 c-ybytes @ Y-GPU2 c-ybytes @ compare 0= to rep_ok
  Y-CPU Y-GPU1 c-n @ cmp-outputs
  c-diff-elems @ 0= c-diff-bytes @ 0= and c-nonfin-mism @ 0= and to exact
  depth case-d0 @ = fdepth case-fd0 @ = and to stack_ok

  1 g-cases +!
  can2 0= if 1 g-canary-fail +! then
  rep_ok 0= if 1 g-repeat-fail +! then
  stack_ok 0= if 1 g-stack-fail +! then
  kid 2 = exact 0= and if 1 g-exact-fail +! then
  can2 0= rep_ok 0= or stack_ok 0= or if 1 g-eng-fail +! then

  ." BF16ROW kernel=" bf16ref-kernel$ type
  ."  pattern=" c-pat @ 0 .r
  ."  B=" c-B @ 0 .r ."  M=" c-M @ 0 .r ."  K=" c-K @ 0 .r
  ."  exact=" exact if 1 else 0 then 0 .r
  ."  diff_elems=" c-diff-elems @ 0 .r
  ."  diff_bytes=" c-diff-bytes @ 0 .r
  ."  max_abs=" c-max-abs f@ f.
  ."  max_scaled_rel=" c-max-rel f@ f.
  ."  nonfin_cpu=" c-nonfin-cpu @ 0 .r
  ."  nonfin_gpu=" c-nonfin-gpu @ 0 .r
  ."  nonfin_mismatch=" c-nonfin-mism @ 0 .r
  ."  nonfin_bitdiff=" c-nonfin-diff @ 0 .r
  ."  repeat=" rep_ok if 1 else 0 then 0 .r
  ."  canary=" can2 if 1 else 0 then 0 .r
  ."  stack=" stack_ok if 1 else 0 then 0 .r cr ;

: run-case ( pat B M K -- )
  { pat Bb Mm Kk }
  pat c-pat ! Bb c-B ! Mm c-M ! Kk c-K !
  Mm Kk * 2 * c-wbytes !
  Bb Kk * 4 * c-xbytes !
  Bb Mm * 4 * c-ybytes !
  Bb Mm * c-n !
  depth case-d0 ! fdepth case-fd0 !
  pat Bb Mm Kk fill-inputs
  c-ybytes @ 0> if Y-CPU c-ybytes @ 0 fill then
  W-HOST X-HOST Y-CPU Bb Mm Kk gemm-bf16-f32-forth-neon
  upload-dev-wx
  3 0 ?do
    i run-kernel-and-measure
    dev-wx-guards-ok? 0= if
      1 g-canary-fail +!
      ." BF16_INPUT_CANARY_FAIL case=" c-pat @ 0 .r
      ."  kernel=" i 0 .r cr
    then
  loop ;

\ ---------------------------------------------------------------------------
\ Bounded case set
\ ---------------------------------------------------------------------------
: run-all-cases ( -- )
  0  1 16 5120 run-case
  0  3  8 5120 run-case
  0  2  4 5120 run-case
  0  1  1 0    run-case
  0  1  1 1    run-case
  0  2  3 7    run-case
  0  3  4 8    run-case
  0  5  7 15   run-case
  0  4  6 16   run-case
  0  1  2 17   run-case
  0  3  7 24   run-case
  0  2  8 31   run-case
  0  4  5 32   run-case
  0  7  7 33   run-case
  0  5 16 64   run-case
  0  2  3 129  run-case
  0  3  8 264  run-case
  0  4  7 512  run-case
  0  2 16 1024 run-case
  1  1  8 8    run-case
  1  2  3 17   run-case
  1  3  5 24   run-case
  1  1  4 5120 run-case
  2  1  1 8    run-case
  2  2  2 8    run-case
  2  2  3 24   run-case
  2  2  4 264  run-case
  2  2  3 5120 run-case
  3  2  8 24   run-case
  3  2  8 264  run-case
  3  3  4 5120 run-case
  4  1  4 8    run-case
  4  2  5 16   run-case
  4  3  3 24   run-case
  4  1  3 33   run-case
  4  1  4 5120 run-case
  5  1  4 8    run-case
  5  2  3 17   run-case
  5  2  5 24   run-case
  5  2  4 264  run-case
  5  1  4 5120 run-case ;

\ ---------------------------------------------------------------------------
\ Strided output (ldy > M) and gap preservation
\ ---------------------------------------------------------------------------
Variable stride-fail 0 stride-fail !
Variable st-m Variable st-k Variable st-b Variable st-ldy
Variable st-ybytes Variable st-d0 Variable st-fd0
Variable st-out-ok Variable st-gap-ok Variable st-guard-ok
: test-strided-output ( -- )
  7 st-m !  24 st-k !  2 st-b !  10 st-ldy !
  st-m @ st-k @ * 2 * c-wbytes !
  st-b @ st-k @ * 4 * c-xbytes !
  st-b @ st-ldy @ * 4 * st-ybytes !
  depth st-d0 !  fdepth st-fd0 !
  lcg-reset
  st-m @ 0 ?do
    st-k @ 0 ?do
      j 3 mod 2 - 16 * 128 +
      W-HOST j st-k @ * i + 2 * + w!
    loop
  loop
  st-b @ 0 ?do
    st-k @ 0 ?do
      X-HOST j st-k @ * i + 4 * +
      i 5 mod 2 - s>f 0.75e f* j 100 mod 3 - s>f f+ sf!
    loop
  loop
  Y-CPU st-b @ st-m @ * 4 * 0 fill
  W-HOST X-HOST Y-CPU st-b @ st-m @ st-k @ gemm-bf16-f32-forth-neon
  st-m @ st-k @ * 2 * c-wbytes !
  st-b @ st-k @ * 4 * c-xbytes !
  upload-dev-wx
  \ Strided output with seq selector (gap/canary safety).
  q-ydb fbm-buffer-contents CANARY + st-ybytes @ $cc fill
  q-ydb fbm-buffer-contents CANARY + st-ybytes @ + CANARY $a5 fill
  q-ydb fbm-buffer-contents CANARY $a5 fill
  bf16ref-select-seq
  q-wdb CANARY q-xdb CANARY q-ydb CANARY
    st-ldy @ st-b @ st-m @ st-k @ bf16ref-dispatch
  q-ydb fbm-buffer-contents CANARY + Y-GPU1 st-ybytes @ move
  \ Strided output with exact emu64 selector.
  bf16ref-select-emu64
  q-ydb fbm-buffer-contents CANARY + st-ybytes @ $cc fill
  q-ydb fbm-buffer-contents CANARY + st-ybytes @ + CANARY $a5 fill
  q-wdb CANARY q-xdb CANARY q-ydb CANARY
    st-ldy @ st-b @ st-m @ st-k @ bf16ref-dispatch
  q-ydb fbm-buffer-contents CANARY + Y-GPU2 st-ybytes @ move
  true st-out-ok !  true st-gap-ok !
  st-b @ 0 ?do
    st-m @ 0 ?do
      Y-CPU j st-m @ * i + 4 * + l@
      Y-GPU2 j st-ldy @ * i + 4 * + l@ <> if false st-out-ok ! then
    loop
    st-ldy @ st-m @ - 0 ?do
      Y-GPU2 j st-ldy @ * st-m @ + i + 4 * + l@ $cccccccc <>
      if false st-gap-ok ! then
    loop
  loop
  true st-guard-ok !
  CANARY 0 ?do
    q-ydb fbm-buffer-contents CANARY + st-ybytes @ + i + c@ $a5 <>
    if false st-guard-ok ! then
  loop
  depth st-d0 @ = fdepth st-fd0 @ = and st-guard-ok @ and
  st-gap-ok @ and st-out-ok @ and 0= if 1 stride-fail +! then
  ." BF16STRIDE ldy=" st-ldy @ 0 .r ."  B=" st-b @ 0 .r
  ."  M=" st-m @ 0 .r ."  K=" st-k @ 0 .r
  ."  emu64_rows_exact=" st-out-ok @ if 1 else 0 then 0 .r
  ."  gaps_preserved=" st-gap-ok @ if 1 else 0 then 0 .r
  ."  guard=" st-guard-ok @ if 1 else 0 then 0 .r
  ."  stack=" depth st-d0 @ = fdepth st-fd0 @ = and if 1 else 0 then 0 .r cr ;

\ ---------------------------------------------------------------------------
\ High-level wrapper host canaries + overlay + lifecycle tests
\ ---------------------------------------------------------------------------
Variable host-canary-fail 0 host-canary-fail !
Variable overlay-fail 0 overlay-fail !
Variable lifecycle-fail 0 lifecycle-fail !
Variable selector-fail 0 selector-fail !

: test-wrapper-canaries ( -- )
  { | mm kk bb ybytes yp ok }
  5 to mm  24 to kk  3 to bb
  mm kk * 2 * c-wbytes ! bb kk * 4 * c-xbytes ! bb mm * 4 * to ybytes
  lcg-reset
  mm 0 ?do kk 0 ?do
    j 7 mod 3 - 16 * 128 +
    W-HOST j kk * i + 2 * + w!
  loop loop
  bb 0 ?do kk 0 ?do
    X-HOST j kk * i + 4 * +
    i 5 mod 2 - s>f 0.75e f* j 100 mod 3 - s>f f+ sf!
  loop loop
  ybytes CANARY 2 * + allocate throw to yp
  yp ybytes CANARY 2 * + $a5 fill
  true to ok
  \ gemv uses first token, host canaries at both ends.
  yp CANARY + ybytes $cc fill
  yp CANARY $a5 fill
  yp CANARY + ybytes + CANARY $a5 fill
  bf16ref-select-emu64
  W-HOST X-HOST yp CANARY + mm kk bf16ref-gemv
  CANARY 0 ?do yp i + c@ $a5 <> if false to ok then loop
  CANARY 0 ?do yp CANARY + ybytes + i + c@ $a5 <> if false to ok then loop
  \ gemm uses all tokens, host canaries at both ends.
  yp CANARY + ybytes $cc fill
  yp CANARY $a5 fill
  yp CANARY + ybytes + CANARY $a5 fill
  W-HOST X-HOST yp CANARY + bb mm kk bf16ref-gemm
  CANARY 0 ?do yp i + c@ $a5 <> if false to ok then loop
  CANARY 0 ?do yp CANARY + ybytes + i + c@ $a5 <> if false to ok then loop
  ok 0= if 1 host-canary-fail +! then
  ." BF16WRAPPER host_canaries=" ok if 1 else 0 then 0 .r cr
  yp free throw ;

: test-overlay ( -- )
  { | mm kk ybytes orig-mv orig-mm changed ok }
  3 to mm  17 to kk
  mm kk * 2 * c-wbytes ! 1 kk * 4 * c-xbytes ! mm 4 * to ybytes
  lcg-reset
  mm 0 ?do kk 0 ?do
    j 7 mod 3 - 16 * 128 +
    W-HOST j kk * i + 2 * + w!
  loop loop
  kk 0 ?do
    X-HOST i 4 * +
    i 5 mod 2 - s>f 0.75e f* i 100 mod 3 - s>f f+ sf!
  loop
  W-HOST X-HOST Y-CPU mm kk gemv-bf16-f32-forth-fused2
  action-of op-matvec-bf16 to orig-mv
  action-of op-matmul-bf16 to orig-mm
  bf16ref-select-emu64
  bf16ref-activate
  action-of op-matvec-bf16 orig-mv <> to changed
  W-HOST X-HOST Y-GPU1 mm kk op-matvec-bf16
  bf16ref-restore
  action-of op-matvec-bf16 orig-mv =
  action-of op-matmul-bf16 orig-mm = and to ok
  ok 0= if 1 overlay-fail +! then
  changed 0= if 1 overlay-fail +! then
  Y-CPU ybytes Y-GPU1 ybytes compare 0= 0= if 1 overlay-fail +! then
  ." BF16OVERLAY changed=" changed if 1 else 0 then 0 .r
  ."  restored=" ok if 1 else 0 then 0 .r
  ."  num_eq=" Y-CPU ybytes Y-GPU1 ybytes compare 0= if 1 else 0 then 0 .r cr ;

: non-throw ( xt -- ) ( -- )
  catch 0= if s" expected exception" exception throw then ;

: bad-select ( -- ) 99 bf16ref-select ;
: bad-gemv ( -- ) 0 0 0 -1 8 bf16ref-gemv ;

Variable save-d0 Variable save-fd0
: test-lifecycle ( -- )
  { | ok }
  true to ok
  bf16ref-close
  fbm-live-buffer-count 0= fbm-live-group-count 0= and 0= if false to ok then
  2 0 ?do
    depth save-d0 ! fdepth save-fd0 !
    bf16ref-open
    1 bf16ref-select
    bf16ref-selected 1 <> if false to ok then
    2 bf16ref-select
    bf16ref-selected 2 <> if false to ok then
    W-HOST X-HOST Y-GPU1 3 17 bf16ref-gemv
    ['] bad-select non-throw
    ['] bad-gemv non-throw
    bf16ref-close
    fbm-live-buffer-count 0<> if false to ok then
    fbm-live-group-count 0<> if false to ok then
    depth save-d0 @ <> fdepth save-fd0 @ <> or if false to ok then
  loop
  ok 0= if 1 lifecycle-fail +! then
  ." BF16LIFECYCLE ok=" ok if 1 else 0 then 0 .r
  ."  live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r cr ;

\ ---------------------------------------------------------------------------
\ Top-level orchestration
\ ---------------------------------------------------------------------------
: main ( -- )
  { | d0 fd0 stack-ok }
  depth to d0 fdepth to fd0
  bf16ref-open
  alloc-dev-buffers
  run-all-cases
  test-strided-output
  test-wrapper-canaries
  test-overlay
  free-dev-buffers
  test-lifecycle
  ['] bad-select non-throw
  ['] bad-gemv non-throw
  0 bf16ref-select
  0 bf16ref-selected <> if 1 selector-fail +! then
  depth d0 = fdepth fd0 = and to stack-ok
  stack-ok 0= if 1 g-stack-fail +! then

  ." BF16SUMMARY cases=" g-cases @ 0 .r
  ."  exact_fail=" g-exact-fail @ 0 .r
  ."  engineering_fail=" g-eng-fail @ 0 .r
  ."  canary_fail=" g-canary-fail @ 0 .r
  ."  repeat_fail=" g-repeat-fail @ 0 .r
  ."  stack_fail=" g-stack-fail @ 0 .r
  ."  stride_fail=" stride-fail @ 0 .r
  ."  host_canary_fail=" host-canary-fail @ 0 .r
  ."  overlay_fail=" overlay-fail @ 0 .r
  ."  lifecycle_fail=" lifecycle-fail @ 0 .r
  ."  selector_fail=" selector-fail @ 0 .r
  ."  live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r
  ."  stack_balanced=" stack-ok if 1 else 0 then 0 .r cr

  g-exact-fail @ g-eng-fail @ or stride-fail @ or host-canary-fail @ or
  overlay-fail @ or lifecycle-fail @ or selector-fail @ or
  fbm-live-buffer-count or fbm-live-group-count or
  stack-ok 0= or if 1 (bye) then ;

main bye
