\ FORTHBrain 009I.5B — Paired alternating A/B benchmark for the qualified
\ strict-parity candidates against the production incumbents.
\
\ Adapted from the R002.R probe (r002r-ab-bench.fs) but dispatching through the
\ ACTUAL production op bindings (`action-of op-matvec-{bf16,f16}`), so each
\ timed call is exactly what production executes: the direct kernel binding at
\ nw=1 and the production pool wrapper at nw>1.
\
\ Method (unchanged from R002C): buffers are allocated and deterministically
\ filled ONCE; per round the incumbent configuration is timed first, then the
\ candidate configuration, back to back (A,B,A,B,...). The paired speedup
\ distribution is the statistic of interest; a claim is supported only if the
\ minimum paired speedup exceeds 1.0. A strict byte-parity check between A and
\ B outputs is computed per comparison. Raw samples are preserved; failed
\ trials are counted, never dropped. Exit status is decided in a colon
\ definition.

require ../../../forthbrain.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs
require ../../../src/arm64/bind-r002-strict.fs

: mark ( -- ) outfile-id flush-file drop ;

s" apple-arm64" backend-load s" apple backend load failed" abort" 009I5B AB: apple backend unavailable"

\ --- configuration switching --------------------------------------------------
\ Incumbent (production default) vs candidate (explicit strict selection).
: i5b-use-incumbent ( nw -- )
  dup 1 <= if drop forthbrain-use-native exit then
  forthbrain-parallel-on ;

: i5b-use-candidate ( nw -- )
  dup 1 <= if drop forthbrain-use-r002-strict exit then
  forthbrain-parallel-r002-strict ;

\ Executes the current production op binding for one GEMV call.
: run-bf16 ( W x y M K -- ) action-of op-matvec-bf16 execute ;
: run-f16  ( W x y M K -- ) action-of op-matvec-f16  execute ;

\ Resolved binding names for reporting.
: xt-name$ ( xt -- a u )
  >name ?dup if name>string else s" <unnamed-libcc-word>" then ;

32 constant RMAX
Create ab-sa RMAX cells allot
Create ab-sb RMAX cells allot
Create ab-sp RMAX cells allot
Variable ab-t0
Variable g-fail  0 g-fail !

: sort-into ( addr n -- ) { a n }
  n 1 ?do
    a i cells + @ { key }
    i 1- { j }
    begin j 0>= while
      a j cells + @ key > while
      a j cells + @ a j 1+ cells + !
      j 1- to j
    repeat then
    key a j 1+ cells + !
  loop ;
: min-of ( addr n -- m ) { a n } a n sort-into a 0 cells + @ ;
: med-of ( addr n -- m ) { a n } a n sort-into a n 2 / cells + @ ;
: max-of ( addr n -- m ) { a n } a n sort-into a n 1- cells + @ ;

: report-binding ( axt anu bxt bnu -- )
  { axt ana anu bxt bna bnu }
  ." 009I5B_BINDING A_xt=" axt xt-name$ type ."  B_xt=" bxt xt-name$ type
  ."  A_label=" ana anu type ."  B_label=" bna bnu type
  cr mark ;

: report-config ( na nu nw batch -- )
  { na nu nw batch }
  ." 009I5B_CONFIG comparison=" na nu type
  ."  effective_workers=" nw .
  ."  effective_batch=" batch .
  ."  pool_active=" pool-active @ .
  ."  pool_nw=" pool-nw @ .
  ."  note=workers_and_batch_are_independent_dimensions" cr mark ;

: i5b-exit ( -- )
  g-fail @ 0<> if
    ." 009I5B_AB_SUMMARY status=FAIL fails=" g-fail @ . cr mark
    1 (bye)
  then
  ." 009I5B_AB_SUMMARY status=PASS fails=0" cr mark
  0 (bye) ;

\ ---------------------------------------------------------------------------
\ u16 (BF16/FP16) GEMV paired alternating A/B through the production bindings
\ ---------------------------------------------------------------------------
\ ( la lu M K nw R fmt -- )  fmt: 0 = bf16, 1 = f16
\ Single `{ }` group with uninitialized locals after `|` (this Gforth maps
\ multiple local groups in reverse order; one group only).
: ab-gemv-u16 ( la lu M K nw R fmt -- )
  { la lu M K nw R fmt | W x y yA yB }
  M K 2 * * allocate throw to W
  K 4 * allocate throw to x
  M 4 * allocate throw to y
  M 4 * allocate throw to yA
  M 4 * allocate throw to yB
  $12345678 r002p-seed
  W M K r002e-fill-w-u16-finite
  x K fill-x-f32
  y M 4 * 0 fill
  yA M 4 * 0 fill  yB M 4 * 0 fill

  \ Prime both libcc bindings on the main thread before any worker thread runs
  \ them: Gforth patches c-function words lazily on first call, which is not
  \ thread-safe under concurrent first invocation (documented in
  \ parallel-gemv-q4_0-q8_0.fs). The canary tool has the same property via its
  \ serial-reference-first order.
  W x y M K gemv-bf16-f32-forth-fused2
  W x y M K r002-bf16-f2-pw-ldnp
  W x y M K gemv-f16-f32-forth-fused2
  W x y M K r002-f16-f2-pw-ldnp

  \ strict byte-parity self-check between the incumbent and candidate outputs
  nw i5b-use-incumbent
  W x yA M K fmt 0 = if run-bf16 else run-f16 then
  nw i5b-use-candidate
  W x yB M K fmt 0 = if run-bf16 else run-f16 then
  yA yB M 4 * bytes-differ { bd }
  bd 0<> if 1 g-fail +! then
  ." 009I5B_PARITY comparison=" la lu type ."  bytes_differ=" bd . cr mark

  \ report the actual resolved bindings
  fmt 0 = if
    action-of op-matvec-bf16 s" bf16.fused2" s" bf16.r002.f2_pw_ldnp" report-binding
  else
    action-of op-matvec-f16  s" f16.fused2"  s" f16.r002.f2_pw_ldnp"  report-binding
  then

  la lu nw 1 report-config

  \ warm up both configurations
  fmt 0 = if
    nw i5b-use-incumbent  W x y M K run-bf16
    nw i5b-use-candidate  W x y M K run-bf16
  else
    nw i5b-use-incumbent  W x y M K run-f16
    nw i5b-use-candidate  W x y M K run-f16
  then

  \ A = incumbent, B = candidate, interleaved per round
  R 0 ?do
    fmt 0 = if
      nw i5b-use-incumbent
      utime drop ab-t0 !
      W x y M K run-bf16
      utime drop ab-t0 @ - ab-sa i cells + !
      nw i5b-use-candidate
      utime drop ab-t0 !
      W x y M K run-bf16
      utime drop ab-t0 @ - ab-sb i cells + !
    else
      nw i5b-use-incumbent
      utime drop ab-t0 !
      W x y M K run-f16
      utime drop ab-t0 @ - ab-sa i cells + !
      nw i5b-use-candidate
      utime drop ab-t0 !
      W x y M K run-f16
      utime drop ab-t0 @ - ab-sb i cells + !
    then
    ab-sa i cells + @ 1000 * ab-sb i cells + @ / ab-sp i cells + !
  loop

  M K 2 * * { wb }
  ab-sa R min-of { amin }  ab-sa R med-of { amed }  ab-sa R max-of { amax }
  ab-sb R min-of { bmin }  ab-sb R med-of { bmed }  ab-sb R max-of { bmax }
  ab-sp R min-of { pmin }  ab-sp R med-of { pmed }  ab-sp R max-of { pmax }
  ." 009I5B_AB kind=gemv_u16 label=" la lu type
  ."  M=" M . ." K=" K . ." workers=" nw . ." batch=1 rounds=" R .
  ."  wbytes=" wb .
  ."  A=incumbent A_min_us=" amin . ." A_med_us=" amed . ." A_max_us=" amax .
  ."  A_med_gbs=" wb amed r002e-gbs f.
  ."  B=candidate B_min_us=" bmin . ." B_med_us=" bmed . ." B_max_us=" bmax .
  ."  B_med_gbs=" wb bmed r002e-gbs f.
  ."  paired_speedup_min=" pmin s>f 1000e0 f/ f.
  ."  paired_speedup_med=" pmed s>f 1000e0 f/ f.
  ."  paired_speedup_max=" pmax s>f 1000e0 f/ f.
  ."  ranges_overlap=" amin bmax <= .
  cr mark
  W free throw x free throw y free throw yA free throw yB free throw ;

\ ---------------------------------------------------------------------------
\ Main
\ ---------------------------------------------------------------------------
\ 009I5B_AB_ONLY selects a single comparison index (1-based) so each comparison
\ can run as its own process with a fresh pool; absent, all run in sequence.
\ name-a name-u dflt -> n  (parsed env value if set, else default)
: env-int-or ( name-a name-u dflt -- n )
  { dflt }
  getenv dup 0= if 2drop dflt exit then
  0 0 2swap >number nip 0= if d>s else 2drop dflt then ;
Variable ab-only 0 ab-only !
: ab-run ( i la lu M K nw R fmt -- )
  { i la lu M K nw r fmt }
  ab-only @ 0<> ab-only @ i <> and if exit then
  la lu M K nw r fmt ab-gemv-u16 ;

: i5b-main ( -- )
  ." 009I5B_AB_START" cr mark
  s" 009I5B_AB_ROUNDS" 11 env-int-or { R }
  s" 009I5B_AB_ONLY" 0 env-int-or ab-only !
  ." 009I5B_AB_ROUNDS_SET rounds=" R . cr mark
  ." 009I5B_AB_ONLY_SET only=" ab-only @ . cr mark

  \ --- BF16 candidate vs production fused2 incumbent -------------------------
  1  s" 27b_attn_q"       12288 5120  1  R 0 ab-run
  2  s" 27b_attn_q"       12288 5120  8  R 0 ab-run
  3  s" 27b_attn_q"       12288 5120 10  R 0 ab-run
  4  s" 27b_output_slice" 32768 5120 10  R 0 ab-run
  5  s" 08b_attn_q"       4096  1024  8  R 0 ab-run
  6  s" 08b_attn_q"       4096  1024  1  R 0 ab-run

  \ --- FP16 candidate vs production fused2 incumbent --------------------------
  7  s" 27b_attn_q"       12288 5120  1  R 1 ab-run
  8  s" 27b_attn_q"       12288 5120  8  R 1 ab-run
  9  s" 27b_output_slice" 32768 5120 10  R 1 ab-run
  10 s" 08b_attn_q"       4096  1024  8  R 1 ab-run
  11 s" 08b_attn_q"       4096  1024  1  R 1 ab-run

  ." 009I5B_AB_DONE" cr mark
  i5b-exit ;

i5b-main
bye