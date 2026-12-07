\ FORTHBrain 009I.5B — Corrected buffer-canary, edge-shape and worker-invariance
\ tool for the qualified strict-parity candidates, against the PRODUCTION
\ fused2 incumbents.
\
\ Adapted from the pinned R002.C tool
\ (experiments/r002c-hardware-research-corrections/tools/r002c-canary-test.fs)
\ for the canonical checkout: only the two qualified candidates
\ (r002-bf16-f2-pw-ldnp, r002-f16-f2-pw-ldnp) are swept, the reference is the
\ production incumbent (gemv-bf16-f32-forth-fused2 / gemv-f16-f32-forth-fused2),
\ and worker invariance is additionally verified at the production worker count
\ (nw=10) and on the odd-M 27B shape.
\
\ The corrected exit-status discipline (R002.C F1) is retained: the exit
\ decision lives in a colon definition and the self-test modes induce real
\ failures with non-zero exits.

require r002e-common.fs
require ../../../src/arm64/bind-r002-strict.fs

64 constant CANARY_SZ
$A5 constant CANARY_BYTE

: fill-canary ( addr n -- ) CANARY_BYTE fill ;
: check-canary ( addr n -- bad )
  { a n }
  0 { bad }
  n 0 ?do a i + c@ CANARY_BYTE <> if bad 1+ to bad then loop
  bad ;

Variable g-fail   0 g-fail !
Variable g-cases  0 g-cases !
Variable g-cbad   0 g-cbad !
Variable g-dbad   0 g-dbad !

\ Self-test injection mode: 0 = normal, 1 = corrupt a canary byte,
\ 2 = perturb one candidate output element by 1 ULP.
Variable inject-mode  0 inject-mode !
Variable inject-armed 0 inject-armed !

\ Resolve and print the actual execution token names for a candidate/reference pair.
: report-binding ( cxt rxt na nu -- )
  { cxt rxt na nu }
  ." 009I5B_BINDING sweep=" na nu type
  ."  candidate_xt=" cxt >name name>string type
  ."  reference_xt=" rxt >name name>string type
  cr mark ;

: report-config ( na nu nw batch -- )
  { na nu nw batch }
  ." 009I5B_CONFIG sweep=" na nu type
  ."  effective_workers=" nw .
  ."  effective_batch=" batch .
  ."  pool_active=" pool-active @ .
  ."  pool_nw=" pool-nw @ .
  cr mark ;

\ ---------------------------------------------------------------------------
\ GEMV edge case
\ ---------------------------------------------------------------------------
: test-edge-gemv ( cand-xt ref-xt na nu M K -- )
  { cxt rxt na nu M K }
  M K 2 * * { wsz }
  K 4 * { xsz }
  M 4 * { ysz }
  wsz CANARY_SZ 2 * + allocate throw { wb }
  xsz CANARY_SZ 2 * + allocate throw { xb }
  ysz CANARY_SZ 2 * + allocate throw { yb }
  ysz allocate throw { yref }
  wb CANARY_SZ fill-canary  wb CANARY_SZ + wsz + CANARY_SZ fill-canary
  xb CANARY_SZ fill-canary  xb CANARY_SZ + xsz + CANARY_SZ fill-canary
  yb CANARY_SZ fill-canary  yb CANARY_SZ + ysz + CANARY_SZ fill-canary
  wb CANARY_SZ + { W }
  xb CANARY_SZ + { x }
  yb CANARY_SZ + { y }
  $13579BDF r002p-seed
  W M K r002e-fill-w-u16-finite
  x K fill-x-f32
  y ysz $55 fill
  yref ysz $55 fill
  \ Serial reference, then candidate. Neither uses the pool.
  W x yref M K rxt execute
  W x y    M K cxt execute

  \ Deliberate-failure injection, armed once per self-test run.
  inject-armed @ inject-mode @ 1 = and if
    wb CANARY_SZ + wsz + 0 + dup c@ $A5 xor swap c!
    0 inject-armed !
  then
  inject-armed @ inject-mode @ 2 = and ysz 0> and if
    y 0 + dup l@ 1 xor swap l!
    0 inject-armed !
  then

  wb CANARY_SZ check-canary
  wb CANARY_SZ + wsz + CANARY_SZ check-canary +
  xb CANARY_SZ check-canary +
  xb CANARY_SZ + xsz + CANARY_SZ check-canary +
  yb CANARY_SZ check-canary +
  yb CANARY_SZ + ysz + CANARY_SZ check-canary + { cbad }
  yref y ysz bytes-differ { dbad }
  1 g-cases +!
  cbad g-cbad +!  dbad g-dbad +!
  cbad 0<> dbad 0<> or if
    1 g-fail +!
    ." 009I5B_FAIL kind=gemv sweep=" na nu type
    ."  M=" M . ." K=" K .
    ."  canary_bytes_bad=" cbad . ." bytes_differ_vs_reference=" dbad .
    cr mark
  then
  wb free throw xb free throw yb free throw yref free throw ;

Create edge-ms 0 , 1 , 2 , 3 , 4 , 5 , 7 , 65 ,
Create edge-ks 0 , 1 , 7 , 8 , 9 , 15 , 16 , 17 , 33 , 513 , 5120 , 8200 ,

: sweep-gemv ( cxt rxt na nu -- )
  { cxt rxt na nu }
  cxt rxt na nu report-binding
  0 { nchk }
  8 0 ?do
    edge-ms i cells + @ { M }
    12 0 ?do
      edge-ks i cells + @ { K }
      cxt rxt na nu M K test-edge-gemv
      nchk 1+ to nchk
    loop
  loop
  ." 009I5B_SWEEP kind=gemv sweep=" na nu type
  ."  cases=" nchk . ." cumulative_fails=" g-fail @ . cr mark ;

\ ---------------------------------------------------------------------------
\ Worker-count invariance: serial reference vs pooled dispatch
\ ---------------------------------------------------------------------------
: test-nw-inv ( xt na nu M K nw -- )
  { xt na nu M K nw }
  M K 2 * * allocate throw { W }
  K 4 * allocate throw { x }
  M 4 * allocate throw { y1 }
  M 4 * allocate throw { yn }
  $12345678 r002p-seed
  W M K r002e-fill-w-u16-finite
  x K fill-x-f32
  y1 M 4 * 0 fill  yn M 4 * 0 fill
  \ Serial reference (no pool).
  W x y1 M K xt execute
  nw pool-init
  na nu nw 1 report-config
  W x yn M K K 2 * xt pool-gemv-rowbytes
  pool-destroy
  y1 yn M 4 * bytes-differ { df }
  1 g-cases +!
  df 0<> if 1 g-fail +! then
  df 0<> if
    ." 009I5B_FAIL kind=nw_invariance sweep=" na nu type
    ."  M=" M . ." K=" K . ." nw=" nw . ." bytes_differ=" df . cr mark
  then
  ." 009I5B_NW_INVARIANCE sweep=" na nu type
  ."  M=" M . ." K=" K . ." nw=" nw . ." bytes_differ=" df . cr mark
  W free throw x free throw y1 free throw yn free throw ;

\ ---------------------------------------------------------------------------
\ Fail-closed exit. This MUST be a colon definition (R002 defect D1).
\ ---------------------------------------------------------------------------
: i5b-exit ( -- )
  g-fail @ 0<> if
    ." 009I5B_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
    ."  canary_bytes_bad_total=" g-cbad @ . ." bytes_differ_total=" g-dbad @ .
    ."  status=FAIL" cr mark
    1 (bye)
  then
  ." 009I5B_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
  ."  canary_bytes_bad_total=" g-cbad @ . ." bytes_differ_total=" g-dbad @ .
  ."  status=PASS" cr mark
  0 (bye) ;

\ ---------------------------------------------------------------------------
\ Main
\ ---------------------------------------------------------------------------
: i5b-main ( -- )
  ." 009I5B_CANARY_START" cr mark
  s" 009I5B_SELFTEST" getenv dup 0= if 2drop s" none" then
  2dup s" canary" str= if 2drop 1 inject-mode ! 1 inject-armed ! then
  2dup s" numeric" str= if 2drop 2 inject-mode ! 1 inject-armed ! then
  2drop
  ." 009I5B_MODE selftest_injection=" inject-mode @ . cr mark

  \ Strict candidates vs the production fused2 incumbents (byte parity, 96
  \ edge cases each with canary guards).
  ['] r002-bf16-f2-pw-ldnp ['] gemv-bf16-f32-forth-fused2 s" bf16.r002.f2_pw_ldnp"  sweep-gemv
  ['] r002-f16-f2-pw-ldnp  ['] gemv-f16-f32-forth-fused2  s" f16.r002.f2_pw_ldnp"   sweep-gemv

  \ Worker-count invariance at nw=8 (production 0.8B worker count) and nw=10
  \ (production 27B worker count), including the odd-M 27B attention shape.
  ['] r002-bf16-f2-pw-ldnp s" bf16.r002.f2_pw_ldnp" 4096 1024 8  test-nw-inv
  ['] r002-bf16-f2-pw-ldnp s" bf16.r002.f2_pw_ldnp" 1025 5120 8  test-nw-inv
  ['] r002-bf16-f2-pw-ldnp s" bf16.r002.f2_pw_ldnp" 1025 5120 10 test-nw-inv
  ['] r002-f16-f2-pw-ldnp  s" f16.r002.f2_pw_ldnp"  4096 1024 8  test-nw-inv
  ['] r002-f16-f2-pw-ldnp  s" f16.r002.f2_pw_ldnp"  1025 5120 8  test-nw-inv
  ['] r002-f16-f2-pw-ldnp  s" f16.r002.f2_pw_ldnp"  1025 5120 10 test-nw-inv

  ." 009I5B_CANARY_DONE" cr mark
  i5b-exit ;

i5b-main
bye