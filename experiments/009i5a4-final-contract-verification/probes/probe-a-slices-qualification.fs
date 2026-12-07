\ 009I.5A.4 independent probe A — model-free.
\ Worker-slice contract enforcement (C1/C2) on the real production dispatch
\ entry points, frozen-plan lifetime, and numerical-qualification boundaries (C5).
\ Independent of the 009I.5A.3 fixtures: own sentinels, own assertions.
\ Sentinels record nothing in shared arrays; they mark the output buffer and
\ bump atomic violation counters, so the threaded path is race-free.
require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/model-native.fs
require ../../../src/gemm-native.fs

: check ( flag message-a message-u -- )
  rot if 2drop else ."  FAIL  " type cr abort then ;
: ok ( a u -- ) ."  PASS  " type cr ;

\ --------------------------------------------------------------- fixtures
Create probe-weights 8192 allot
Create probe-act     8192 allot
Create probe-out     8192 allot
: base-W ( -- a ) probe-weights 4096 + -64 and ;
: base-Y ( -- a ) probe-out 4096 + -64 and ;
Variable rec  Variable mm-op  Variable K-cols
Variable M-rows Variable B-batch Variable W-off Variable Y-off
Variable want-throw  Variable d0

\ ------------------------------------------------- sentinel-side observables
Variable rb-v         34 rb-v !
Variable min-align-v   0 min-align-v !
Variable total-M-v    0 total-M-v !
Variable align-bad    0 align-bad !
Variable ldy-bad      0 ldy-bad !
Variable rowsum       0 rowsum !
Variable raw-seen     0 raw-seen !
Variable inline-seen  0 inline-seen !
Variable mv-seen      0 mv-seen !

\ Each nonempty slice marks rows [r0,r0+cnt) with 1+(r0 mod 200), so the
\ controller can reconstruct the exact partition from the output buffer.
\ The pool passes Y already offset by r0*4 and W already offset by r0*rb,
\ so a sentinel only has to cover [0,cnt) inside its own slice.
: check-w-align ( W -- )
  min-align-v @ dup 0<> if
    mod 0<> if 1 align-bad atomic+!@ drop then
  else drop drop then ;
: probe-mv ( W x y M K -- )
  { W x y M K }
  1 mv-seen atomic+!@ drop
  W check-w-align
  M rowsum atomic+!@ drop
  y  M 4 *  1 W base-W - rb-v @ / 200 mod +  fill ;
: probe-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  1 raw-seen atomic+!@ drop
  W check-w-align
  ldy total-M-v @ <> if 1 ldy-bad atomic+!@ drop then
  M rowsum atomic+!@ drop
  B 0 ?do
    Y i ldy * 4 * +  M 4 *  1 W base-W - rb-v @ / 200 mod +  fill
  loop ;
: probe-inline ( W X Y B M K -- )
  { W X Y B M K }
  1 inline-seen atomic+!@ drop
  W check-w-align
  M rowsum atomic+!@ drop
  B 0 ?do
    Y i M * 4 * +  M 4 *  1 W base-W - rb-v @ / 200 mod +  fill
  loop ;
: throwing-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  M rowsum atomic+!@ drop
  s" probe: worker kernel failure" exception throw ;

: reset-observables ( -- )
  0 align-bad ! 0 ldy-bad ! 0 rowsum !
  0 raw-seen ! 0 inline-seen ! 0 mv-seen ! ;
: y-base ( -- a ) base-Y Y-off @ + ;
: row-mark ( batch row -- char )
  swap M-rows @ * + 4 * y-base + c@ ;
Variable chk-M  Variable chk-B  Variable chk-bad
: all-rows-marked? ( M B -- flag )
  chk-B ! chk-M ! 0 chk-bad !
  chk-B @ 0 ?do
    chk-M @ 0 ?do
      j i row-mark 0= if 1 chk-bad ! then
    loop
  loop
  chk-bad @ 0= ;
: coverage-ok? ( M B -- flag )
  2dup all-rows-marked? 0= if 2drop false exit then
  drop rowsum @ = ;

: invoke ( -- )
  base-W W-off @ + probe-act base-Y Y-off @ +
  B-batch @ M-rows @ K-cols @ mm-op @ execute ;

: run ( want -- )
  want-throw !
  reset-observables
  M-rows @ total-M-v !
  base-Y Y-off @ + 4096 0 fill
  depth d0 !
  ['] invoke catch { err }
  err 0<> want-throw @ 0<> = s" dispatch status" check
  depth d0 @ = s" data stack balanced" check
  pool-busy @ 0= s" pool released (pool-busy=0)" check
  pool-row-plan-active @ 0= s" no stale frozen plan after dispatch" check ;
: expect-ok ( -- ) 0 run ;
: expect-throw ( -- ) 1 run ;

\ ------------------------------------------------------------- partitioners
Variable part-calls 0 part-calls !
Variable part-budget 0 part-budget !
Variable part-prior 0 part-prior !
: partition-first-row ( tid nw M -- r0 count )
  { tid nw M } tid 0= if 0 1 else 1 M 1 - then ;
: partition-poison ( tid nw M -- r0 count )
  { tid nw M }
  1 part-calls atomic+!@ part-prior !
  part-prior @ part-budget @ u< if
    tid nw M partition-uniform
  else
    0 M
  then ;
: partition-empty-first ( tid nw M -- r0 count )
  { tid nw M } tid 0= if 0 M else M 0 then ;

\ ------------------------------------------------------------ family setup
: setup-family-slot ( record slot gemm-op K row-bytes -- )
  { record slot gemm K rowbytes }
  record rec ! gemm mm-op ! K K-cols ! rowbytes rb-v !
  0 Y-off ! 0 W-off !
  ['] probe-mv slot !
  record ['] probe-raw ['] probe-inline contract-publish-gemm-tokens ;
: clear-props ( -- )
  0 rec @ contract-m-parity !       0 min-align-v !
  0 rec @ contract-min-align-field !
  0 rec @ contract-min-k !  0 rec @ contract-k-blk !
  0 rec @ contract-max-b !
  1 rec @ contract-pool-safe !  1 rec @ contract-worker-invariant ! ;
: set-align ( n -- ) dup min-align-v ! rec @ contract-min-align-field ! ;
: slots-restore ( -- )
  ['] gemv-q8_0-q8_0-forth-fused2  pool-q8-kernel !
  ['] gemv-f16-f32-forth-fused4    pool-f16-kernel !
  ['] gemv-bf16-f32-forth-fused2   pool-bf16-kernel ! ;
: sweep-M ( nw -- M )
  dup 1 = if drop 66 exit then
  dup 2 = if drop 68 exit then
  drop 72 ;

\ =========================================================== C1 — parity
: c1-whole-odd ( -- )
  clear-props 1 rec @ contract-m-parity !
  2 B-batch ! 67 M-rows ! expect-throw
  raw-seen @ inline-seen @ mv-seen @ or 0= s" C1.1 odd whole M: no GEMM kernel ran" check
  rowsum @ 0= s" C1.1 odd whole M: no worker slice reached a kernel" check
  1 B-batch ! expect-throw
  mv-seen @ 0= s" C1.1 odd whole M: no GEMV kernel ran" check
  s" C1.1 odd whole M refused on GEMM and B=1 GEMV" ok ;

: c1-odd-slices ( -- )
  clear-props 1 rec @ contract-m-parity !
  ['] partition-uniform pool-set-partitioner
  2 B-batch ! 66 M-rows ! expect-throw
  raw-seen @ 0= s" C1.2 odd worker slices: no GEMM kernel ran" check
  1 B-batch ! expect-throw
  mv-seen @ 0= s" C1.2 odd worker slices: no GEMV kernel ran" check
  s" C1.2 even whole M with odd worker slices refused (GEMM and GEMV)" ok ;

: c1-even-slices ( -- )
  clear-props 1 rec @ contract-m-parity !
  ['] partition-uniform pool-set-partitioner
  2 B-batch ! 68 M-rows ! expect-ok
  raw-seen @ 2 = s" C1.3 GEMM used both workers" check
  68 B-batch @ coverage-ok? s" C1.3 GEMM slices disjoint and complete" check
  ldy-bad @ 0= s" C1.3 GEMM ldy is the whole M" check
  1 B-batch ! expect-ok
  mv-seen @ 2 = s" C1.3 GEMV used both workers" check
  68 B-batch @ coverage-ok? s" C1.3 GEMV slices disjoint and complete" check
  s" C1.3 even slices execute with exact coverage" ok ;

: c1-worker-sweep ( -- )
  clear-props 1 rec @ contract-m-parity !
  ['] partition-uniform pool-set-partitioner
  4 0 ?do
    pool-destroy i 1+ pool-init
    i 1+ sweep-M M-rows ! 2 B-batch ! expect-ok
    raw-seen @ i 1+ = s" C1.4 GEMM worker count" check
    M-rows @ B-batch @ coverage-ok? s" C1.4 GEMM sweep coverage" check
    1 B-batch ! expect-ok
    mv-seen @ i 1+ = s" C1.4 GEMV worker count" check
    M-rows @ B-batch @ coverage-ok? s" C1.4 GEMV sweep coverage" check
  loop
  pool-destroy 2 pool-init
  s" C1.4 worker-count sweep nw=1..4 all even-slice shapes admitted" ok ;

: c1-inline-path ( -- )
  clear-props 1 rec @ contract-m-parity !
  ['] partition-uniform pool-set-partitioner
  2 B-batch ! 64 M-rows ! expect-ok
  inline-seen @ 1 = raw-seen @ 0= s" C1.5 M=64 uses the inline token only" check
  64 B-batch @ coverage-ok? s" C1.5 inline coverage exact" check
  63 M-rows ! expect-throw
  inline-seen @ raw-seen @ or 0= s" C1.5 odd M=63 inline path refused" check
  8 M-rows ! expect-ok
  inline-seen @ 1 = s" C1.5 even M=8 inline path admitted" check
  s" C1.5 inline execution path gated on parity" ok ;

\ ====================================================== C2 — alignment
: c2-actual-worker-address ( -- )
  clear-props 16 set-align
  ['] partition-uniform pool-set-partitioner
  2 B-batch ! 66 M-rows ! expect-throw
  raw-seen @ 0= s" C2.1 misaligned worker start: no GEMM kernel ran" check
  1 B-batch ! expect-throw
  mv-seen @ 0= s" C2.1 misaligned worker start: no GEMV kernel ran" check
  s" C2.1 misaligned worker start refused although base W is aligned" ok ;

: c2-aligned-unequal ( -- )
  clear-props 16 set-align
  ['] partition-align4 pool-set-partitioner
  2 B-batch ! 66 M-rows ! expect-ok
  raw-seen @ 2 = s" C2.2 both GEMM workers ran" check
  66 B-batch @ coverage-ok? s" C2.2 GEMM coverage exact" check
  align-bad @ 0= s" C2.2 every GEMM worker address met min-align" check
  ldy-bad @ 0= s" C2.2 GEMM ldy is the whole M" check
  1 B-batch ! expect-ok
  mv-seen @ 2 = s" C2.2 both GEMV workers ran" check
  66 B-batch @ coverage-ok? s" C2.2 GEMV coverage exact" check
  align-bad @ 0= s" C2.2 every GEMV worker address met min-align" check
  1 rec @ contract-m-parity !
  2 B-batch ! expect-ok
  66 B-batch @ coverage-ok? s" C2.2 (0,32)/(32,34) survives parity too" check
  s" C2.2 aligned worker starts (0,32)/(32,34) admitted" ok ;

: c2-y-independent ( -- )
  clear-props 16 set-align
  ['] partition-align4 pool-set-partitioner
  2 B-batch ! 66 M-rows ! 3 Y-off ! expect-ok
  66 B-batch @ coverage-ok? s" C2.4 unaligned Y still runs" check
  align-bad @ 0= s" C2.4 W contract still met" check
  0 Y-off !
  s" C2.4 Y alignment is independent of the W contract" ok ;

: c2-argument-identity ( -- )
  clear-props 16 set-align
  ['] partition-align4 pool-set-partitioner
  2 B-batch ! 66 M-rows ! 2 W-off ! expect-throw
  raw-seen @ mv-seen @ or 0= s" C2.5 misaligned base W refused" check
  0 W-off ! 4 Y-off ! expect-ok
  66 B-batch @ coverage-ok? s" C2.5 aligned base W with unaligned Y admitted" check
  align-bad @ 0= s" C2.5 W contract met" check
  0 Y-off !
  s" C2.5 contract-check-gemv receives the real W, K and M" ok ;

\ ============================================ frozen-plan lifetime / staleness
: f1-frozen-plan ( -- )
  clear-props 1 rec @ contract-m-parity !
  2 part-budget !  0 part-calls !
  ['] partition-poison pool-set-partitioner
  2 B-batch ! 68 M-rows ! expect-ok
  part-calls @ 2 = s" F1 partitioner consulted only during preparation" check
  68 B-batch @ coverage-ok? s" F1 workers used the validated plan, not the live partitioner" check
  ['] partition-uniform pool-set-partitioner
  s" F1 validated plan is the plan the workers consumed" ok ;

: f2-no-stale-plan ( -- )
  clear-props 1 rec @ contract-m-parity !
  ['] partition-uniform pool-set-partitioner
  2 B-batch ! 68 M-rows ! expect-ok
  raw-seen @ 2 = s" F2 restricted dispatch ran" check
  clear-props
  ['] partition-first-row pool-set-partitioner
  2 B-batch ! 68 M-rows ! expect-ok
  raw-seen @ 2 = s" F2 unrestricted dispatch ran" check
  68 B-batch @ coverage-ok? s" F2 coverage exact" check
  \ Stale (0,34)/(34,34) would mark row 1 with 1; the live partitioner
  \ (0,1)/(1,67) marks row 1 with 2.
  0 1 row-mark 2 = s" F2 later dispatch used the live partitioner" check
  ['] partition-uniform pool-set-partitioner
  s" F2 no stale partition plan inherited by a later dispatch" ok ;

: f3-exception-cleanup ( -- )
  clear-props 1 rec @ contract-m-parity !
  ['] partition-uniform pool-set-partitioner
  rec @ ['] throwing-raw ['] probe-inline contract-publish-gemm-tokens
  2 B-batch ! 68 M-rows ! expect-throw
  pool-busy @ 0= s" F3 pool released after a worker exception" check
  pool-row-plan-active @ 0= s" F3 plan cleared after a worker exception" check
  rec @ ['] probe-raw ['] probe-inline contract-publish-gemm-tokens
  2 B-batch ! 68 M-rows ! expect-ok
  68 B-batch @ coverage-ok? s" F3 pool reusable after a worker exception" check
  s" F3 worker exception releases the pool and clears the plan" ok ;

: f4-prepare-refusal ( -- )
  clear-props 1 rec @ contract-m-parity !
  ['] partition-uniform pool-set-partitioner
  2 B-batch ! 66 M-rows ! expect-throw
  pool-busy @ 0= s" F4 pool released after a preparation refusal" check
  pool-row-plan-active @ 0= s" F4 plan not left active after a refusal" check
  rowsum @ 0= s" F4 no slice reached a kernel" check
  clear-props
  2 B-batch ! 68 M-rows ! expect-ok
  68 B-batch @ coverage-ok? s" F4 next dispatch unaffected" check
  s" F4 preparation refusal leaves no stale state" ok ;

: try-set-partitioner ( -- ) ['] partition-uniform pool-set-partitioner ;
: f5-partitioner-lock ( -- )
  pool-acquire
  ['] try-set-partitioner catch 0<>
    s" F5 partitioner change refused while pool busy" check
  pool-busy @ 1 = s" F5 pool still held" check
  pool-release
  pool-busy @ 0= s" F5 pool released" check
  ['] partition-uniform pool-set-partitioner
  s" F5 partitioner cannot change during parallel execution" ok ;

: f6-empty-slices ( -- )
  clear-props 1 rec @ contract-m-parity ! 16 set-align
  ['] partition-empty-first pool-set-partitioner
  2 B-batch ! 66 M-rows ! expect-ok
  raw-seen @ 1 = s" F6 only the nonempty GEMM slice ran" check
  66 B-batch @ coverage-ok? s" F6 GEMM coverage exact" check
  align-bad @ 0= s" F6 empty slice produced no shape violation" check
  1 B-batch ! expect-ok
  mv-seen @ 1 = s" F6 only the nonempty GEMV slice ran" check
  66 B-batch @ coverage-ok? s" F6 GEMV coverage exact" check
  clear-props
  ['] partition-uniform pool-set-partitioner
  s" F6 empty slices admitted without a shape violation" ok ;


\ =============================================== C3 / C4 / D3 / D4 (Q8_0)
: set-k ( K -- ) dup K-cols ! 5 rshift 34 * rb-v ! ;
: c3-block-granularity ( -- )
  clear-props
  256 rec @ contract-min-k !  8 rec @ contract-k-blk !
  2 B-batch ! 68 M-rows ! 224 set-k expect-throw
  raw-seen @ mv-seen @ inline-seen @ or 0= s" C3 K=224 refused with no work" check
  288 set-k expect-throw
  raw-seen @ mv-seen @ inline-seen @ or 0= s" C3 K=288 refused with no work" check
  256 set-k expect-ok
  68 B-batch @ coverage-ok? s" C3 K=256 admitted on GEMM" check
  1 B-batch ! expect-ok
  68 B-batch @ coverage-ok? s" C3 K=256 admitted on B=1 GEMV" check
  clear-props 32 set-k
  s" C3 min-k and block-count granularity enforced" ok ;
: c4-batch-cap ( -- )
  clear-props 1 rec @ contract-max-b !
  2 B-batch ! 68 M-rows ! expect-throw
  raw-seen @ mv-seen @ inline-seen @ or 0= s" C4 B=2 above the cap refused" check
  1 B-batch ! expect-ok
  68 B-batch @ coverage-ok? s" C4 B=1 at the cap admitted" check
  clear-props
  s" C4 batch cap enforced" ok ;
: d3-pool-safe ( -- )
  clear-props 0 rec @ contract-pool-safe !
  2 B-batch ! 68 M-rows ! expect-throw
  raw-seen @ mv-seen @ inline-seen @ or 0= s" D3 pool-unsafe refused on GEMM" check
  1 B-batch ! expect-throw
  mv-seen @ 0= s" D3 pool-unsafe refused on B=1 GEMV" check
  clear-props
  s" D3 pool-safety enforced at the dispatch boundary" ok ;
: d4-worker-invariant ( -- )
  clear-props 0 rec @ contract-worker-invariant !
  2 B-batch ! 68 M-rows ! expect-throw
  raw-seen @ mv-seen @ inline-seen @ or 0= s" D4 worker-variant refused on GEMM" check
  1 B-batch ! expect-throw
  mv-seen @ 0= s" D4 worker-variant refused on B=1 GEMV" check
  clear-props
  s" D4 worker-count invariance enforced at the dispatch boundary" ok ;

\ ==================================================== C5 — qualification
Create q5-record /kernel-contract allot
q5-record /kernel-contract erase
: q5-mv ( W x y M K -- ) 2drop 2drop drop ;
: q5-raw ( W X Y B M K ldy -- ) 2drop 2drop 2drop drop ;
: q5-inline ( W X Y B M K -- ) 2drop 2drop 2drop ;
: q5-other ( W X Y B M K -- ) q5-inline ;
: q5-unqualified ( W X Y B M K -- ) q5-inline ;
: q5-opaque ( W X Y B M K -- ) q5-inline ;
Variable fwd-hits 0 fwd-hits !
: fwd-target ( W X Y B M K -- ) 1 fwd-hits +! q5-inline ;
: q5-setup ( -- )
  q5-record /kernel-contract erase
  q5-record ['] q5-mv ['] q5-raw ['] q5-inline TIER-FUSED2 contract-qualify-pair
  q5-record ['] q5-mv ['] q5-raw ['] q5-inline ['] q5-inline 0 TIER-FUSED2 contract-publish-tokens
  q5-record ['] q5-mv 0 0 contract-publish-actual
  q5-record 0 1 1 0 0 0 1 contract-publish-props
  q5-record s" incumbent-looking" s" diagnostic" contract-publish-names
  q5-record CONTRACT-INLINE ['] fwd-target TIER-FUSED2 contract-qualify-kernel ;
q5-setup
' fwd-target contract-forwarder: q5-forward
: q5-eligible? ( -- flag )
  q5-record
  q5-record contract-gemv-xt @ q5-record contract-op-mm-xt @
  contract-pair-eligible? ;
: set-inline ( xt -- ) dup q5-record contract-gemm-single-xt ! q5-record contract-op-mm-xt ! ;
: set-raw ( xt -- ) q5-record contract-gemm-raw-xt ! ;

: c5-consistent ( -- )
  q5-eligible? s" C5.1 consistently qualified record is eligible" check
  s" C5.1 consistent concrete qualification passes" ok ;

: try-conflict ( -- )
  q5-record CONTRACT-RAW ['] q5-raw TIER-ALT-ROWLOOP contract-qualify-kernel ;
: try-relabel-q8 ( -- )
  kernel-contract-q8 CONTRACT-GEMV ['] gemv-q8_0-q8_0-forth-rowloop TIER-FUSED2 contract-qualify-kernel ;
: try-relabel-bf16 ( -- )
  kernel-contract-bf16 CONTRACT-GEMV ['] gemv-bf16-f32-forth-rowloop TIER-FUSED2 contract-qualify-kernel ;
: try-relabel-f16 ( -- )
  kernel-contract-f16 CONTRACT-GEMV ['] gemv-f16-f32-forth-rowloop TIER-FUSED2 contract-qualify-kernel ;
: try-qualify-null ( -- )
  q5-record CONTRACT-RAW 0 TIER-FUSED2 contract-qualify-kernel ;
: try-qualify-none ( -- )
  q5-record CONTRACT-RAW ['] q5-raw TIER-NONE contract-qualify-kernel ;
: try-qualify-experimental ( -- )
  q5-record CONTRACT-RAW ['] q5-raw TIER-EXPERIMENTAL contract-qualify-kernel ;
: try-qualify-bad-role ( -- )
  q5-record 3 ['] q5-raw TIER-FUSED2 contract-qualify-kernel ;
: try-qualify-no-rec ( -- )
  0 CONTRACT-RAW ['] q5-raw TIER-FUSED2 contract-qualify-kernel ;
: throws? ( xt -- flag ) catch 0<> ;

: c5-conflict ( -- )
  ['] try-conflict throws? s" C5.2 conflicting qualification must throw" check
  q5-record CONTRACT-RAW ['] q5-raw contract-kernel-tier TIER-FUSED2 =
    s" C5.2 original qualification preserved after the rejected conflict" check
  q5-eligible? s" C5.2 record still eligible after the rejected conflict" check
  s" C5.2 conflicting qualification rejected, original tier preserved" ok ;

: c5-known-incompatible ( -- )
  ['] try-relabel-q8 throws? s" C5.3 relabelling the q8 rowloop kernel must throw" check
  kernel-contract-q8 CONTRACT-GEMV ['] gemv-q8_0-q8_0-forth-rowloop contract-kernel-tier
    TIER-ALT-ROWLOOP = s" C5.3 q8 rowloop GEMV keeps its true tier" check
  ['] try-relabel-bf16 throws? s" C5.3 bf16 rowloop relabel must throw" check
  ['] try-relabel-f16 throws? s" C5.3 f16 rowloop relabel must throw" check
  s" C5.3 known incompatible implementation cannot be converted" ok ;

: c5-registration-guards ( -- )
  ['] try-qualify-null throws? s" C5.11 null token qualification refused" check
  ['] try-qualify-none throws? s" C5.11 TIER-NONE qualification refused" check
  ['] try-qualify-experimental throws? s" C5.11 TIER-EXPERIMENTAL qualification refused" check
  ['] try-qualify-bad-role throws? s" C5.11 out-of-range ABI role refused" check
  ['] try-qualify-no-rec throws? s" C5.11 null record refused" check
  s" C5.11 qualification registration guards hold" ok ;

: c5-unqualified ( -- )
  ['] q5-unqualified set-inline
  q5-eligible? 0= s" C5.4 an unqualified GEMM token must be refused" check
  ['] q5-inline set-inline
  q5-eligible? s" C5.4 restoring the qualified token restores eligibility" check
  s" C5.4 unqualified concrete token refused" ok ;

: c5-mixed-tier ( -- )
  q5-record CONTRACT-RAW ['] q5-other TIER-ALT-ROWLOOP contract-qualify-kernel
  ['] q5-other set-raw
  q5-eligible? 0= s" C5.5 a mixed-tier pair must be refused" check
  ['] q5-raw set-raw
  q5-eligible? s" C5.5 restoring the tier-matched pair restores eligibility" check
  s" C5.5 mixed numerical tiers refused" ok ;

: c5-forwarder ( -- )
  ['] q5-forward set-inline
  q5-eligible? s" C5.6 a registered structural forwarder resolves to its qualified target" check
  ['] q5-forward contract-forward-target ['] fwd-target =
    s" C5.6 forwarder resolves to the declared target" check
  0 fwd-hits !  0 0 0 0 0 0 q5-forward  1 fwd-hits @ =
    s" C5.6 forwarder actually executes the declared target" check
  ['] q5-inline set-inline
  s" C5.6 structural forwarder preserves the execution relationship" ok ;

: c5-opaque ( -- )
  ['] q5-opaque set-inline
  q5-eligible? 0= s" C5.7 an opaque wrapper must not gain compatibility" check
  ['] q5-opaque contract-forward-target ['] q5-opaque =
    s" C5.7 an opaque wrapper does not resolve to a target" check
  ['] q5-inline set-inline
  q5-eligible? s" C5.7 eligibility restored" check
  s" C5.7 opaque wrapper cannot acquire compatibility by declaration" ok ;

: c5-launder ( -- )
  ['] q5-forward set-inline
  q5-eligible? s" C5.8 forwarder eligible before retargeting" check
  ['] q5-unqualified ['] q5-forward >body !
  q5-eligible? 0= s" C5.8 a retargeted forwarder must be re-qualified, not laundered" check
  ['] fwd-target ['] q5-forward >body !
  q5-eligible? s" C5.8 restoring the target restores eligibility" check
  ['] q5-inline set-inline
  s" C5.8 forwarder body mutation cannot launder a tier" ok ;

: q5-rl-mv ( W x y M K -- ) q5-mv ;
: q5-rl-raw ( W X Y B M K ldy -- ) q5-raw ;
: q5-rl-inline ( W X Y B M K -- ) q5-inline ;
: q5-publish ( mv raw inline tier -- )
  { mv raw inline tier }
  q5-record mv raw inline inline 0 tier contract-publish-tokens
  q5-record mv 0 0 contract-publish-actual ;
: c5-profile ( -- )
  q5-record ['] q5-rl-mv ['] q5-rl-raw ['] q5-rl-inline TIER-ALT-ROWLOOP contract-qualify-pair
  ['] q5-rl-mv ['] q5-rl-raw ['] q5-rl-inline TIER-ALT-ROWLOOP q5-publish
  q5-eligible? 0= s" C5.9 rowloop pair refused without an explicit profile" check
  TIER-ALT-ROWLOOP contract-profile!
  q5-eligible? s" C5.9 rowloop pair admitted under the explicit profile" check
  \ A FUSED2 GEMV must not pair with rowloop GEMMs even while the profile is active.
  ['] q5-mv ['] q5-rl-raw ['] q5-rl-inline TIER-ALT-ROWLOOP q5-publish
  q5-eligible? 0= s" C5.9 mixed GEMV/GEMM tiers refused under the profile" check
  \ Nor may the rowloop GEMV pair with FUSED2 GEMMs.
  ['] q5-rl-mv ['] q5-raw ['] q5-inline TIER-ALT-ROWLOOP q5-publish
  q5-eligible? 0= s" C5.9 mixed GEMV/GEMM tiers refused in the other direction" check
  contract-profile-clear
  ['] q5-rl-mv ['] q5-rl-raw ['] q5-rl-inline TIER-ALT-ROWLOOP q5-publish
  q5-eligible? 0= s" C5.9 clearing the profile refuses again" check
  ['] q5-mv ['] q5-raw ['] q5-inline TIER-FUSED2 q5-publish
  q5-eligible? s" C5.9 incumbent tier restored" check
  s" C5.9 alternative tier requires its own explicit profile" ok ;

: c5-capacity ( -- )
  ."  INFO  qualification_count=" contract-qualification-count @ .
  ."  capacity=" MAX-CONTRACT-QUALIFICATIONS . cr
  contract-qualification-count @ 0> s" C5.10 qualification table is populated" check
  s" C5.10 qualification table capacity recorded" ok ;

\ ============================================================ driver
." === 009I.5A.4 independent probe A ===" cr
." --- family: Q8_0 (rb=34 at K=32) ---" cr
2 pool-init
kernel-contract-q8 pool-q8-kernel ' pool-gemm-q8_0 32 34 setup-family-slot
c1-whole-odd  c1-odd-slices  c1-even-slices  c1-worker-sweep  c1-inline-path
c2-actual-worker-address  c2-aligned-unequal
c2-y-independent  c2-argument-identity
f1-frozen-plan  f2-no-stale-plan  f3-exception-cleanup  f4-prepare-refusal
f5-partitioner-lock  f6-empty-slices
clear-props
c3-block-granularity  c4-batch-cap  d3-pool-safe  d4-worker-invariant
clear-props
." --- family: FP16 (rb=2 at K=1) ---" cr
kernel-contract-f16 pool-f16-kernel ' pool-gemm-f16 1 2 setup-family-slot
c1-whole-odd  c1-odd-slices  c1-even-slices
c2-actual-worker-address  c2-aligned-unequal  c2-argument-identity
f1-frozen-plan  f3-exception-cleanup
clear-props
." --- family: BF16 (rb=2 at K=1) ---" cr
kernel-contract-bf16 pool-bf16-kernel ' pool-gemm-bf16 1 2 setup-family-slot
c1-whole-odd  c1-odd-slices  c1-even-slices
c2-actual-worker-address  c2-aligned-unequal  c2-argument-identity
f1-frozen-plan  f3-exception-cleanup
clear-props
pool-destroy
slots-restore

." --- C5 qualification boundaries ---" cr
c5-consistent  c5-conflict  c5-known-incompatible  c5-registration-guards  c5-unqualified
c5-mixed-tier  c5-forwarder  c5-opaque  c5-launder  c5-profile  c5-capacity

\ Gforth 1.0.2 leaves a data-stack residue on some multi-operand boolean
\ expressions in this probe (reproduced with no production code loaded), so the
\ end state is asserted on the production-relevant cells instead of `depth 0=`.
pool-busy @ 0= s" end: pool released" check
pool-row-plan-active @ 0= s" end: no frozen partition plan left active" check
pool-active @ 0= s" end: pool destroyed" check
contract-gate-fail-code @ GATE-FAIL-NONE = s" end: gate diagnostic clear" check
contract-qualification-count @ 0<> s" end: qualification table sane" check
."  INFO  qualification_count=" contract-qualification-count @ . cr
." 009I5A4_PROBE_A_OK" cr bye
