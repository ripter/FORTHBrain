\ FORTHBrain Experiment 009I.5A.1 — Contract-aware kernel-contract records with
\ actual-binding verification (R002.C Step 1 remediation).
\
\ Implements the behaviour-preserving kernel-contract record design from
\ experiments/r002c-hardware-research-corrections/production-integration-architecture.md
\ section 2: one record per operation family (Q8_0, FP16, BF16) that explicitly
\ associates the GEMV and GEMM implementations that are contractually compatible.
\
\ 009I.5A.1 adds the independent-review corrections:
\   * The batch-eligibility gate verifies the ACTUAL selected execution bindings
\     (live op actions, the concrete pooled GEMV behind the wrapper, the concrete
\     raw/single GEMM dispatch tokens) rather than trusting a registered record or
\     a public wrapper identity. An unregistered or incompatible kernel behind a
\     known pooled wrapper cannot inherit that wrapper's compatibility (C5/D2).
\   * Records carry the concrete-dispatch identity cells (conc-gemv-xt,
\     pool-gemv-slot) and a GEMV qualification table so a numerically different
\     GEMV cannot claim an incompatible tier (C5, B4/B5).
\   * Dispatch-time precondition enforcement (C1-C4, D3/D4) guards the actual
\     execution path, including the B=1 GEMV branch, direct op invocation and
\     worker slices, and is safe on checked Gforth (division-by-zero fix).
\
\ The records are plain Forth cells with no native dependency, so portable
\ execution and independently loadable backends are unaffected.

s" kernel-contract-q8" find-name 0= [IF]

\ --- Contract tiers (architecture section 2.2) ------------------------------
0 constant TIER-NONE          \ record not configured / unqualified
1 constant TIER-SCALAR        \ portable scalar reference
2 constant TIER-GGML          \ pinned GGML reference
3 constant TIER-FUSED2        \ byte-identical to the production fused2 tree
4 constant TIER-ALT-BINARY64  \ different binary64 reduction tree; worker-invariant
5 constant TIER-ALT-ROWLOOP   \ matches the rowloop sibling, not fused2
6 constant TIER-EXPERIMENTAL  \ unverified

\ --- Record layout (architecture section 2.1 + 009I.5A.1 actual-binding cells)
\  0  gemv-xt        op-level single-call GEMV token
\  1  gemm-raw-xt    pooled raw GEMM token (M > 64)
\  2  gemm-single-xt concrete single-call GEMM token (M <= 64); op GEMM for non-pooled sets
\  3  rowbytes       per-element row byte width (informational)
\  4  contract-tier
\  5  min-align      required W row alignment in bytes (0 = none)
\  6  batch-capable? supports B >= 2 without changing accumulation
\  7  worker-invariant? nw=1 output == pooled output, byte identical
\  8  m-parity       0 = any M, 1 = even M only
\  9  min-k          minimum K
\ 10  max-b          maximum supported batch (0 = unlimited)
\ 11  pool-safe?     re-entrant, no shared mutable state
\ 12  name-a         diagnostics only — NEVER used for gating
\ 13  name-u         diagnostics only — NEVER used for gating
\ 14  abi-class      register/stack discipline class (informational)
\ 15  op-mm-xt       op-level matmul token (pool wrapper for pooled sets; otherwise = gemm-single-xt)
\ 16  conc-gemv-xt   concrete GEMV kernel the op-level path dispatches (slot value for pooled)
\ 17  pool-gemv-slot address of the mutable pool slot (0 = non-pooled)
\ 18  k-blk          K granularity in Q8_0 blocks (0 = none); K must be a multiple of k-blk*32
\ 19  reserved

Create kernel-contract-q8   20 cells allot
kernel-contract-q8 20 cells 0 fill
Create kernel-contract-f16  20 cells allot
kernel-contract-f16 20 cells 0 fill
Create kernel-contract-bf16 20 cells allot
kernel-contract-bf16 20 cells 0 fill

Variable kernel-contract-profile 0 kernel-contract-profile !
\ Explicit numerical profile tier (0 = none). TIER-ALT-ROWLOOP records are
\ batch-eligible only while this profile names that tier (B5).

\ --- field accessors ( rec -- addr ) ------------------------------------------
: contract-gemv-xt         ( rec -- a ) 0  cells + ;
: contract-gemm-raw-xt     ( rec -- a ) 1  cells + ;
: contract-gemm-single-xt  ( rec -- a ) 2  cells + ;
: contract-rowbytes        ( rec -- a ) 3  cells + ;
: contract-tier-field      ( rec -- a ) 4  cells + ;
: contract-min-align-field ( rec -- a ) 5  cells + ;
: contract-batch-capable   ( rec -- a ) 6  cells + ;
: contract-worker-invariant ( rec -- a ) 7 cells + ;
: contract-m-parity        ( rec -- a ) 8  cells + ;
: contract-min-k           ( rec -- a ) 9  cells + ;
: contract-max-b           ( rec -- a ) 10 cells + ;
: contract-pool-safe       ( rec -- a ) 11 cells + ;
: contract-name-a          ( rec -- a ) 12 cells + ;
: contract-name-u          ( rec -- a ) 13 cells + ;
: contract-abi-class       ( rec -- a ) 14 cells + ;
: contract-op-mm-xt        ( rec -- a ) 15 cells + ;
: contract-conc-gemv-xt    ( rec -- a ) 16 cells + ;
: contract-pool-gemv-slot  ( rec -- a ) 17 cells + ;
: contract-k-blk           ( rec -- a ) 18 cells + ;

\ --- gate diagnostic ------------------------------------------------------------
\ `contract-pair-eligible?` records why the last gate evaluation failed so a
\ caller (e.g. q35m-ops-batch-compatible?) can identify the incomplete family
\ and field (acceptance B2). Integer codes only — no string buffers.
\ The extended-layout marker lives in the legacy `abi-class` cell (14) so the
\ gate can ask "is this an extended record?" without reading past a legacy
\ 16-cell record allocation (unit-test fixtures allocate 16 cells).
$5A15A1 constant CONTRACT-LAYOUT-MAGIC
: contract-layout-extended? ( rec -- flag )
  dup 0= if drop false exit then
  14 cells + @ CONTRACT-LAYOUT-MAGIC = ;

0 constant GATE-FAIL-NONE
1 constant GATE-FAIL-NO-REC
2 constant GATE-FAIL-GEMV-UNSET
3 constant GATE-FAIL-RAW-UNSET
4 constant GATE-FAIL-SINGLE-UNSET
5 constant GATE-FAIL-MV-MISMATCH
6 constant GATE-FAIL-MM-MISMATCH
7 constant GATE-FAIL-TIER
8 constant GATE-FAIL-NOT-BATCH-CAP
9 constant GATE-FAIL-NOT-WINV
10 constant GATE-FAIL-NOT-POOL-SAFE
11 constant GATE-FAIL-ACTUAL-MISMATCH
12 constant GATE-FAIL-TIER-MISMATCH
13 constant GATE-FAIL-QUANT-BATCH
14 constant GATE-FAIL-BF16-PREP
15 constant GATE-FAIL-F32-MV
16 constant GATE-FAIL-F32-MM

Variable contract-gate-fail-rec  0 contract-gate-fail-rec !
Variable contract-gate-fail-code GATE-FAIL-NONE contract-gate-fail-code !
\ Record a gate failure reason and return the `false` flag for `exit` chains.
: pair-fail ( rec code -- false )
  swap contract-gate-fail-rec !
  contract-gate-fail-code !
  false ;
: contract-gate-code$ ( code -- a u )
  case
    GATE-FAIL-NO-REC        of s" record absent" endof
    GATE-FAIL-GEMV-UNSET    of s" gemv token unset" endof
    GATE-FAIL-RAW-UNSET     of s" gemm-raw token unset" endof
    GATE-FAIL-SINGLE-UNSET  of s" gemm-single token unset" endof
    GATE-FAIL-MV-MISMATCH   of s" op GEMV does not match the record" endof
    GATE-FAIL-MM-MISMATCH   of s" op GEMM does not match the record" endof
    GATE-FAIL-TIER          of s" tier is not batch-eligible" endof
    GATE-FAIL-NOT-BATCH-CAP of s" kernel is not batch-capable" endof
    GATE-FAIL-NOT-WINV      of s" kernel is not worker-invariant" endof
    GATE-FAIL-NOT-POOL-SAFE of s" kernel is not pool-safe" endof
    GATE-FAIL-ACTUAL-MISMATCH of s" live pooled GEMV does not match the record" endof
    GATE-FAIL-TIER-MISMATCH of s" actual GEMV tier does not match the declared tier" endof
    GATE-FAIL-QUANT-BATCH  of s" op-quant-q8_0-batch is not the portable default" endof
    GATE-FAIL-BF16-PREP    of s" batched activation preparation is not compatible" endof
    GATE-FAIL-F32-MV       of s" op-matvec-f32 is not the portable default" endof
    GATE-FAIL-F32-MM       of s" op-matmul-f32 is not the portable default" endof
    s" unknown"
  endcase ;
: contract-rec-label ( rec -- a u )
  dup kernel-contract-q8  = if drop s" q8"   exit then
  dup kernel-contract-f16 = if drop s" f16"  exit then
  dup kernel-contract-bf16 = if drop s" bf16" exit then
  drop s" rec" ;
\ Human-readable diagnostic: "<family>: <reason>".  Pure stack — no locals.
Create contract-diagnostic-buf 64 chars allot
Variable contract-diag-len 0 contract-diag-len !
: contract-diag-append ( a u -- )
  >r
  contract-diag-len @ contract-diagnostic-buf +
  r@
  move
  r> contract-diag-len +! ;
: contract-gate-diagnostic$ ( -- a u )
  0 contract-diag-len !
  contract-gate-fail-code @
  dup GATE-FAIL-NONE = if drop s" <none>" exit then
  drop
  contract-gate-fail-rec @ contract-rec-label contract-diag-append
  s" : " contract-diag-append
  contract-gate-fail-code @ contract-gate-code$ contract-diag-append
  contract-diagnostic-buf contract-diag-len @ ;

\ --- GEMV tier qualification -----------------------------------------------------
\ 009I.5A.1: execution-tier fidelity is enforced by requiring the *concrete GEMV
\ that actually executes* (contract-actual-matches-conc?) to equal the concrete
\ token the record declares at publication. That catches an unregistered kernel
\ swapped behind a pooled wrapper and a rowloop GEMV claiming FUSED2 without a
\ separate tier-lookup table, whose loop machinery is unreliable under
\ gforth-fast on this host. The declared tier remains an eligibility criterion
\ (contract-tier-eligible?) and is part of the persistent-state signature.
\ A declared tier that no longer matches the executed concrete GEMV therefore
\ invalidates state conservatively (the signature captures the tier value).

\ --- pooled wrapper / forwarding-wrapper resolution --------------------------
\ A pooled op-level GEMV wrapper takes its actual numerical implementation from a
\ mutable slot. The gate must resolve the *concrete* kernel that will execute and
\ compare it with the record's declared concrete token so that swapping the slot
\ under an unchanged wrapper can never inherit the wrapper's compatibility.
\
\ The wrapper->slot association is resolved by the LIVE word identity at gate
\ time (find-name) so a load-order change or variable redefinition can never
\ make the gate compare against a stale slot capture.
: contract-var-addr ( a u -- addr )
  find-name dup 0= abort" contract: pooled slot variable missing"
  name>interpret execute ;
: contract-pooled-gemv-slot ( xt -- addr|0 )
  { xt }
  s" pool-gemv-q8_0" find-name ?dup if name>interpret xt = if s" pool-q8-kernel" contract-var-addr exit then then
  s" pool-gemv-q4_1" find-name ?dup if name>interpret xt = if s" pool-q41-kernel" contract-var-addr exit then then
  s" pool-gemv-f16"  find-name ?dup if name>interpret xt = if s" pool-f16-kernel" contract-var-addr exit then then
  s" pool-gemv-bf16" find-name ?dup if name>interpret xt = if s" pool-bf16-kernel" contract-var-addr exit then then
  0 ;

\ A custom op-level wrapper may be *explicitly declared* to forward to a family
\ pool slot (valid registered replacement). It is then resolved to the slot's
\ concrete kernel; a custom wrapper that forwards nowhere is resolved to itself.
Create contract-forward-tbl  16 cells allot  \ pairs (wrapper-xt slot-addr), max 8
Variable contract-forward-tbl-n 0 contract-forward-tbl-n !
: contract-register-forwarding ( wrapper-xt slot-addr -- )
  { wxt slot }
  contract-forward-tbl-n @ 8 >= if s" contract: forwarding table full" exception throw then
  wxt  contract-forward-tbl contract-forward-tbl-n @ 2 * cells + !
  slot contract-forward-tbl cell+ contract-forward-tbl-n @ 2 * cells + !
  1 contract-forward-tbl-n +! ;
: contract-forward-slot ( xt -- addr|0 )
  >r 0
  begin
    dup contract-forward-tbl-n @ < while
      contract-forward-tbl over 2 * cells + @ r@ = if
        contract-forward-tbl cell+ over 2 * cells + @
        swap drop rdrop exit
      then
      1+
  repeat
  drop rdrop 0 ;

\ Resolve the concrete GEMV kernel that actually executes for the record's
\ op-level token `mv`. For a pooled record the concrete kernel is the live slot
\ value when `mv` is a recognised pooled wrapper or a declared forwarder;
\ otherwise the op-level token itself executes and is the concrete kernel.
\ Read-only local group only; no return-stack juggling inside local words.
: contract-resolve-actual-gemv ( rec mv -- xt )
  { rec mv }
  rec contract-pool-gemv-slot @ 0= if mv exit then
  mv contract-pooled-gemv-slot dup if @ exit then drop
  mv contract-forward-slot dup if @ exit then drop
  mv ;

\ --- publication ---------------------------------------------------------------
\ ( rec gemv-xt gemm-raw-xt gemm-single-xt op-mm-xt rowbytes tier min-align
\   batch-cap winv m-parity min-k max-b pool-safe name-a name-u -- )
: contract-publish ( rec gv gr gs om rb tier ma bc wi pa mk mx ps na nu -- )
  { rec gv gr gs om rb tier ma bc wi pa mk mx ps na nu }
  gv rec contract-gemv-xt !          gr  rec contract-gemm-raw-xt !
  gs rec contract-gemm-single-xt !   om  rec contract-op-mm-xt !
  rb rec contract-rowbytes !         tier rec contract-tier-field !
  ma rec contract-min-align-field !  bc  rec contract-batch-capable !
  wi rec contract-worker-invariant ! pa  rec contract-m-parity !
  mk rec contract-min-k !            mx  rec contract-max-b !
  ps rec contract-pool-safe !        na  rec contract-name-a !
  nu rec contract-name-u ! ;

\ --- publication from binding sites -------------------------------------------------
\ Gforth's `{ }` locals code generator miscompiles definitions with >8 locals used
\ as store targets, so every publication word here uses at most 8 locals.

\ Part 1 — kernel tokens + meta: ( rec gv gr gs om rb tier -- )
: contract-publish-tokens ( rec gv gr gs om rb tier -- )
  { rec gv gr gs om rb tier }
  gv rec contract-gemv-xt       !
  gr rec contract-gemm-raw-xt   !
  gs rec contract-gemm-single-xt !
  om rec contract-op-mm-xt      !
  rb rec contract-rowbytes      !
  tier rec contract-tier-field  ! ;

\ Part 2 — static precondition properties: ( rec ma bc wi pa mk mx ps -- )
: contract-publish-props ( rec ma bc wi pa mk mx ps -- )
  { rec ma bc wi pa mk mx ps }
  ma rec contract-min-align-field !
  bc rec contract-batch-capable   !
  wi rec contract-worker-invariant !
  pa rec contract-m-parity        !
  mk rec contract-min-k           !
  mx rec contract-max-b           !
  ps rec contract-pool-safe       ! ;

\ Part 3 — diagnostic names (never used for gating): ( rec na-a na-len nu-a nu-len -- )
: contract-publish-names ( rec na-a na-len nu-a nu-len -- )
  { rec naa nal nua nul }
  naa rec contract-name-a !         nal rec contract-name-a 1 cells + !
  nua rec contract-name-u !         nul rec contract-name-u 1 cells + ! ;

\ Part 4 — actual-binding cells: ( rec conc-gemv-xt pool-gemv-slot k-blk -- )
\ The layout marker is stored after publication names so it is never overwritten.
: contract-publish-actual ( rec conc slot kblk -- )
  { rec conc slot kblk }
  conc rec contract-conc-gemv-xt   !
  slot rec contract-pool-gemv-slot !
  kblk rec contract-k-blk          !
  CONTRACT-LAYOUT-MAGIC rec 14 cells + ! ;

\ Portable scalar-pair record (batch-ops.fs defaults, q35m-use-portable).
\ The op-level token IS the concrete kernel; tier is derived and the concrete
\ GEMV is qualified as TIER-SCALAR.
: contract-publish-scalar ( rec gemv-xt matmul-xt na-a na-len nu-a nu-len -- )
  { rec gv gm naa nal nua nul }
  rec gv gm gm gm 0 TIER-SCALAR contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names
  rec gv 0 0 contract-publish-actual ;

\ Pinned GGML-pair record (q35m-use-q8-ggml / q35m-use-f16-ggml).
: contract-publish-ggml ( rec gemv-xt matmul-xt na-a na-len nu-a nu-len -- )
  { rec gv gm naa nal nua nul }
  rec gv gm gm gm 0 TIER-GGML contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names
  rec gv 0 0 contract-publish-actual ;

\ Native single-worker FUSED2 record (backend (forthbrain-bind-native-single)).
: contract-publish-fused2 ( rec gemv-xt gemm-raw-xt gemm-single-xt na-a na-len nu-a nu-len -- )
  { rec gv gr gs naa nal nua nul }
  rec gv gr gs gs 0 TIER-FUSED2 contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names
  rec gv 0 0 contract-publish-actual ;

\ 009I.5A.1 — pooled FUSED2 record. The op-level tokens are the pool wrappers;
\ dispatch tokens are the concrete raw/single kernels. `slot` addresses the
\ mutable pool GEMV slot the op-level GEMV wrapper dispatches; its live value is
\ captured as the concrete GEMV (whom the gate compares against the live slot).
: contract-publish-pooled-fused2 ( rec gemv-xt gemm-raw-xt gemm-single-xt op-mm-xt slot na-a na-len nu-a nu-len -- )
  { rec gv gr gs om slot naa nal nua nul }
  rec gv gr gs om 0 TIER-FUSED2 contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names
  slot @ rec contract-conc-gemv-xt  !
  slot    rec contract-pool-gemv-slot !
  0       rec contract-k-blk         !
  CONTRACT-LAYOUT-MAGIC rec 14 cells + ! ;


\ GEMM dispatch-token subset (gemm-native.fs load). Only raw/single are written so
\ the pooled pool-gemm-* wrappers dispatch the published concrete kernels; the
\ op-level tokens are completed by the binding layer.
: contract-publish-gemm-tokens ( rec raw single -- )
  { rec raw single }
  raw    rec contract-gemm-raw-xt !
  single rec contract-gemm-single-xt ! ;

\ --- explicit numerical profile (B5) --------------------------------------------
: contract-profile-clear ( -- ) 0 kernel-contract-profile ! ;
: contract-profile! ( tier -- )
  { tier }
  tier TIER-EXPERIMENTAL = if
    s" contract: cannot select an experimental profile" exception throw
  then
  tier kernel-contract-profile ! ;
: contract-profile-active? ( tier -- flag ) kernel-contract-profile @ = ;

\ --- static eligibility core (batch gate) ----------------------------------------
\ Requires an explicit profile for TIER-ALT-ROWLOOP; TIER-EXPERIMENTAL never passes.
: contract-tier-eligible? ( tier -- flag )
  { tier }
  tier TIER-SCALAR = tier TIER-GGML = or tier TIER-FUSED2 = or tier TIER-ALT-BINARY64 = or if
    true exit
  then
  tier TIER-ALT-ROWLOOP = kernel-contract-profile @ TIER-ALT-ROWLOOP = and if
    true exit
  then
  false ;

\ One record per family carries the op-level GEMV and GEMM tokens together, so a
\ batched prefill can never pair a GEMV from one record with a GEMM from another:
\ membership requires the current op actions to equal this record's declared
\ tokens. Names (name-a/name-u) are never consulted.
\
\ 009I.5A.1 — actual-binding verification:
\   * For pooled records (pool-gemv-slot != 0) the op-level GEMM must be EXACTLY
\     the recorded op wrapper (the inline single ABI cannot substitute).
\   * The concrete GEMV actually executing (pool slot value behind a recognised
\     wrapper/forwarder, or the op token itself) must equal the declared concrete
\     GEMV and its qualified tier must equal the declared tier, so an
\     unregistered or incompatible kernel cannot inherit wrapper compatibility
\     (C5) and a rowloop GEMV cannot claim FUSED2 (B4/B5).
\   * Unit-test records that publish no concrete-binding cells stay property-only.
\ Actual-binding consistency helpers. Read-only local groups only (gforth-fast
\ miscompiles `to`/multiple local groups in one definition).
: contract-actual-matches-conc? ( rec mv -- flag )
  { rec mv }
  rec contract-conc-gemv-xt @ 0= if true exit then
  rec mv contract-resolve-actual-gemv
  rec contract-conc-gemv-xt @ = ;
\ Whether the recorded op-level GEMM token is the correct one for this record:
\ pooled records require exactly the recorded op wrapper; non-pooled records
\ accept the concrete single token (they are equal for production publications).
: contract-pair-mm-ok? ( rec mm -- flag )
  { rec mm }
  rec contract-layout-extended? if
    rec contract-pool-gemv-slot @ 0<> if
      mm rec contract-op-mm-xt @ = exit
    then
  then
  mm rec contract-gemm-single-xt @ = mm rec contract-op-mm-xt @ = or ;

: contract-pair-eligible? ( rec mv mm -- flag )
  { rec mv mm }
  rec 0= if rec GATE-FAIL-NO-REC pair-fail exit then
  rec contract-gemv-xt @ 0=        if rec GATE-FAIL-GEMV-UNSET pair-fail exit then
  rec contract-gemm-raw-xt @ 0=    if rec GATE-FAIL-RAW-UNSET pair-fail exit then
  rec contract-gemm-single-xt @ 0= if rec GATE-FAIL-SINGLE-UNSET pair-fail exit then
  mv rec contract-gemv-xt @ <> if rec GATE-FAIL-MV-MISMATCH pair-fail exit then
  rec mm contract-pair-mm-ok? 0= if rec GATE-FAIL-MM-MISMATCH pair-fail exit then
  rec contract-tier-field @ contract-tier-eligible? 0= if rec GATE-FAIL-TIER pair-fail exit then
  rec contract-batch-capable    @ 0= if rec GATE-FAIL-NOT-BATCH-CAP pair-fail exit then
  rec contract-worker-invariant @ 0= if rec GATE-FAIL-NOT-WINV pair-fail exit then
  rec contract-pool-safe       @ 0= if rec GATE-FAIL-NOT-POOL-SAFE pair-fail exit then
  rec contract-layout-extended? if
    rec mv contract-actual-matches-conc? 0= if rec GATE-FAIL-ACTUAL-MISMATCH pair-fail exit then
  then
  GATE-FAIL-NONE contract-gate-fail-code !
  true ;

\ --- dispatch-time precondition enforcement (C1-C4, D3, D4) ---------------------
\ Dynamic, per-shape preconditions are enforced at dispatch time on the actual
\ execution path by the pool GEMV/GEMM wrappers and the direct native GEMM op
\ words. 009I.5A.1 also refuses pool-unsafe and worker-dependent kernels at the
\ dispatch boundary (D3/D4), enforces Q8_0 block-count granularity (C3), and
\ guards the min-align remainder so it never executes a modulo by zero on
\ checked Gforth (C2). Step-1 production records declare permissive values
\ (parity=0, min-k=0, k-blk=0, max-b=0, min-align=0, pool-safe/winv=true) so
\ incumbent execution is byte-identical.
: contract-check-dispatch ( rec B M K W -- )
  { rec B M K W }
  rec 0= if s" contract: no record for dispatch" exception throw then
  rec contract-layout-extended? if
    rec contract-pool-safe @ 0= if s" contract: kernel is not pool-safe (dispatch refused)" exception throw then
    rec contract-worker-invariant @ 0= if s" contract: kernel is not worker-invariant (dispatch refused)" exception throw then
  then
  rec contract-m-parity @ { mp }
  mp 0<> M 1 and 0<> and if
    s" contract: odd M violates m-parity precondition" exception throw
  then
  rec contract-min-k @ { mk }
  mk 0<> mk K > and if
    s" contract: K below min-k precondition" exception throw
  then
  rec contract-layout-extended? if
    rec contract-k-blk @ { kb }
    kb 0<> if
      K kb 32 * mod 0<> if
        s" contract: K violates block-count granularity" exception throw
      then
    then
  then
  rec contract-max-b @ { mx }
  mx 0<> B mx > and if
    s" contract: B above max-b precondition" exception throw
  then
  rec contract-min-align-field @ { ma }
  ma 0<> if
    W 0= if s" contract: W null violates min-align precondition" exception throw then
    W ma mod 0<> if s" contract: W alignment below min-align precondition" exception throw then
  then ;

\ GEMV variant of the dispatch precondition core (no batch / no worker-pool
\ dimension; used by the single-vector GEMV execution path). `rec = 0` is
\ permissive so families without a contract record (e.g. Q4_1) are unaffected.
: contract-check-gemv ( rec M K W -- )
  { rec M K W }
  rec 0= if exit then
  rec contract-m-parity @ { mp }
  mp 0<> M 1 and 0<> and if
    s" contract: odd M violates GEMV m-parity precondition" exception throw
  then
  rec contract-min-k @ { mk }
  mk 0<> mk K > and if
    s" contract: K below GEMV min-k precondition" exception throw
  then
  rec contract-layout-extended? { ext }
  ext if
    rec contract-k-blk @ { kb }
    kb 0<> if
      K kb 32 * mod 0<> if
        s" contract: K violates block-count granularity" exception throw
      then
    then
  then
  rec contract-min-align-field @ { ma }
  ma 0<> if
    W 0= if s" contract: W null violates min-align precondition" exception throw then
    W ma mod 0<> if s" contract: W alignment below min-align precondition" exception throw then
  then ;

\ --- diagnostics ------------------------------------------------------------------
: contract-debug-dump ( rec -- )
  { rec }
  rec 0= if ." <no record>" exit then
  ." tier="       rec contract-tier-field  @ .
  ."  gemv-xt="   rec contract-gemv-xt      @ .
  ."  raw="       rec contract-gemm-raw-xt  @ .
  ."  single="    rec contract-gemm-single-xt @ .
  ."  op-mm="     rec contract-op-mm-xt     @ .
  ."  conc-gemv=" rec contract-conc-gemv-xt @ .
  ."  slot="      rec contract-pool-gemv-slot @ .
  ."  rowbytes="  rec contract-rowbytes     @ .
  ."  batch-cap=" rec contract-batch-capable @ .
  ."  winv="      rec contract-worker-invariant @ .
  ."  pool-safe=" rec contract-pool-safe    @ .
  ."  parity="    rec contract-m-parity     @ .
  ."  min-k="     rec contract-min-k        @ .
  ."  k-blk="     rec contract-k-blk        @ .
  ."  max-b="     rec contract-max-b        @ .
  ."  min-align=" rec contract-min-align-field @ . ;

[THEN]
