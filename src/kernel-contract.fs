\ R002.C Step 1 — active dispatch records and independently qualified
\ implementations. Publishing tokens selects a configuration; it does not
\ qualify a numerical implementation. The gate checks the live dispatch
\ chain and the independently established tier of each concrete operation.

s" kernel-contract-q8" find-name 0= [IF]

\ --- Contract tiers (architecture section 2.2) ------------------------------
0 constant TIER-NONE          \ record not configured / unqualified
1 constant TIER-SCALAR        \ portable scalar reference
2 constant TIER-GGML          \ pinned GGML reference
3 constant TIER-FUSED2        \ byte-identical to the production fused2 tree
4 constant TIER-ALT-BINARY64  \ different binary64 reduction tree; worker-invariant
5 constant TIER-ALT-ROWLOOP   \ matches the rowloop sibling, not fused2
6 constant TIER-EXPERIMENTAL  \ unverified
7 constant TIER-METAL-FUSED2-EXP \ opt-in experimental binary32 Metal Q8_0 fused2-order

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
\ 19–21  pool descriptor installed by the dispatch implementation:
\        actual GEMV slot and the canonical GEMV/GEMM wrapper tokens.

22 cells constant /kernel-contract
Create kernel-contract-q8   /kernel-contract allot
kernel-contract-q8 /kernel-contract erase
Create kernel-contract-f16  /kernel-contract allot
kernel-contract-f16 /kernel-contract erase
Create kernel-contract-bf16 /kernel-contract allot
kernel-contract-bf16 /kernel-contract erase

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
: contract-pool-descriptor ( rec -- a ) 19 cells + ;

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
17 constant GATE-FAIL-RAW-TIER
18 constant GATE-FAIL-SINGLE-TIER
19 constant GATE-FAIL-MAX-B

Variable contract-gate-fail-rec  0 contract-gate-fail-rec !
Variable contract-gate-fail-code GATE-FAIL-NONE contract-gate-fail-code !
: contract-gate-clear ( -- ) 0 contract-gate-fail-rec ! GATE-FAIL-NONE contract-gate-fail-code ! ;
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
    GATE-FAIL-ACTUAL-MISMATCH of s" live bindings do not match the record" endof
    GATE-FAIL-TIER-MISMATCH of s" actual GEMV tier does not match the declared tier" endof
    GATE-FAIL-QUANT-BATCH  of s" op-quant-q8_0-batch is not the portable default" endof
    GATE-FAIL-BF16-PREP    of s" batched activation preparation is not compatible" endof
    GATE-FAIL-F32-MV       of s" op-matvec-f32 is not the portable default" endof
    GATE-FAIL-F32-MM       of s" op-matmul-f32 is not the portable default" endof
    GATE-FAIL-RAW-TIER     of s" raw GEMM tier does not match the record" endof
    GATE-FAIL-SINGLE-TIER  of s" inline GEMM tier does not match the record" endof
    GATE-FAIL-MAX-B        of s" requested batch exceeds contract max-b" endof
    drop s" unknown" exit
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

\ Proven numerical identities are keyed by family, ABI role and exact token.
\ A backend installs these once, separately from selecting an active pair.
0 constant CONTRACT-GEMV
1 constant CONTRACT-RAW
2 constant CONTRACT-INLINE
48 constant MAX-CONTRACT-QUALIFICATIONS
Create contract-qualifications MAX-CONTRACT-QUALIFICATIONS 4 * cells allot
Variable contract-qualification-count 0 contract-qualification-count !
: contract-qualification ( index -- addr ) 4 * cells contract-qualifications + ;
: contract-kernel-tier ( rec role xt -- tier )
  { rec role xt }
  0 begin dup contract-qualification-count @ < while
    dup contract-qualification
    dup @ rec = over cell+ @ role = and over 2 cells + @ xt = and if
      3 cells + @ nip exit
    then
    drop 1+
  repeat
  drop TIER-NONE ;
: contract-tier-qualifiable? ( tier -- flag )
  dup TIER-SCALAR >= over TIER-ALT-ROWLOOP <= and
  swap TIER-METAL-FUSED2-EXP = or ;
: contract-qualify-kernel ( rec role xt tier -- )
  { rec role xt tier }
  rec 0= xt 0= or role CONTRACT-INLINE u> or
  tier contract-tier-qualifiable? 0= or
  if s" contract: invalid numerical qualification" exception throw then
  rec role xt contract-kernel-tier dup tier = if drop exit then
  TIER-NONE <> if s" contract: conflicting numerical qualification" exception throw then
  contract-qualification-count @ MAX-CONTRACT-QUALIFICATIONS >=
  if s" contract: qualification table full" exception throw then
  contract-qualification-count @ contract-qualification
  rec over ! role over cell+ ! xt over 2 cells + ! tier swap 3 cells + !
  1 contract-qualification-count +! ;
: contract-qualify-pair ( rec gemv raw inline tier -- )
  { rec mv raw inline tier }
  rec CONTRACT-GEMV mv tier contract-qualify-kernel
  rec CONTRACT-RAW raw tier contract-qualify-kernel
  rec CONTRACT-INLINE inline tier contract-qualify-kernel ;

: contract-register-pool ( rec slot gemv-wrapper gemm-wrapper -- )
  { rec slot mv mm }
  rec contract-pool-descriptor
  dup @ if
    dup @ slot <> over cell+ @ mv <> or over 2 cells + @ mm <> or
    abort" contract: conflicting pool descriptor"
    drop exit
  then
  slot over ! mv over cell+ ! mm swap 2 cells + ! ;

\ Define and register an exact forwarder. A caller-supplied opaque word cannot
\ gain eligibility by claiming to forward to a known wrapper.
8 constant MAX-CONTRACT-FORWARDERS
Create contract-forwarders MAX-CONTRACT-FORWARDERS cells allot
Variable contract-forwarder-count 0 contract-forwarder-count !
: contract-forward-target ( xt -- xt )
  { xt }
  0 begin dup contract-forwarder-count @ < while
    dup cells contract-forwarders + @ xt = if drop xt >body @ exit then
    1+
  repeat
  drop xt ;
: contract-forwarder: ( target "name" -- )
  dup 0= abort" contract: null forwarding target"
  contract-forwarder-count @ MAX-CONTRACT-FORWARDERS >= abort" contract: forwarding table full"
  contract-forward-target
  create ,
  latestxt contract-forwarder-count @ cells contract-forwarders + !
  1 contract-forwarder-count +!
  does> @ execute ;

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

\ Store the family display name; the legacy second name has no record cells.
: contract-publish-names ( rec name-a name-u second-a second-u -- )
  2drop { rec addr len }
  addr rec contract-name-a ! len rec contract-name-u ! ;

\ Part 4 — actual-binding cells: ( rec conc-gemv-xt pool-gemv-slot k-blk -- )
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
  slot 0<> slot rec contract-pool-descriptor @ = and if slot @ else 0 then
  rec contract-conc-gemv-xt !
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
: contract-clear-metal-profile ( -- )
  TIER-METAL-FUSED2-EXP contract-profile-active? if contract-profile-clear then ;

\ --- static eligibility core (batch gate) ----------------------------------------
\ Requires an explicit profile for TIER-ALT-ROWLOOP and TIER-METAL-FUSED2-EXP;
\ TIER-EXPERIMENTAL never passes.
: contract-tier-eligible? ( tier -- flag )
  { tier }
  tier TIER-SCALAR = tier TIER-GGML = or tier TIER-FUSED2 = or tier TIER-ALT-BINARY64 = or if
    true exit
  then
  tier TIER-ALT-ROWLOOP = kernel-contract-profile @ TIER-ALT-ROWLOOP = and if
    true exit
  then
  tier TIER-METAL-FUSED2-EXP = kernel-contract-profile @ TIER-METAL-FUSED2-EXP = and if
    true exit
  then
  false ;

: contract-direct-bindings? ( rec mv mm -- flag )
  { rec mv mm }
  mv rec contract-conc-gemv-xt @ =
  mm rec contract-gemm-single-xt @ = and ;
: contract-pooled-bindings? ( rec mv mm slot -- flag )
  { rec mv mm slot }
  rec contract-pool-descriptor { pool }
  pool @ slot <> if false exit then
  mv contract-forward-target pool cell+ @ =
  mm contract-forward-target pool 2 cells + @ = and
  slot @ rec contract-conc-gemv-xt @ = and
  rec contract-gemm-raw-xt @ rec contract-gemm-single-xt @ <> and ;
: contract-actual-bindings? ( rec mv mm -- flag )
  { rec mv mm }
  rec contract-pool-gemv-slot @ { slot }
  slot if
    rec mv mm slot contract-pooled-bindings?
  else
    rec mv mm contract-direct-bindings?
  then ;

: contract-pair-eligible? ( rec mv mm -- flag )
  { rec mv mm }
  contract-gate-clear
  rec 0= if rec GATE-FAIL-NO-REC pair-fail exit then
  rec contract-gemv-xt @ 0=        if rec GATE-FAIL-GEMV-UNSET pair-fail exit then
  rec contract-gemm-raw-xt @ 0=    if rec GATE-FAIL-RAW-UNSET pair-fail exit then
  rec contract-gemm-single-xt @ 0= if rec GATE-FAIL-SINGLE-UNSET pair-fail exit then
  mv rec contract-gemv-xt @ <> if rec GATE-FAIL-MV-MISMATCH pair-fail exit then
  mm rec contract-op-mm-xt @ <> if rec GATE-FAIL-MM-MISMATCH pair-fail exit then
  rec contract-tier-field @ contract-tier-eligible? 0= if rec GATE-FAIL-TIER pair-fail exit then
  rec contract-batch-capable    @ 0= if rec GATE-FAIL-NOT-BATCH-CAP pair-fail exit then
  rec contract-worker-invariant @ 0= if rec GATE-FAIL-NOT-WINV pair-fail exit then
  rec contract-pool-safe       @ 0= if rec GATE-FAIL-NOT-POOL-SAFE pair-fail exit then
  rec contract-layout-extended? 0= if rec GATE-FAIL-ACTUAL-MISMATCH pair-fail exit then
  rec mv mm contract-actual-bindings? 0= if rec GATE-FAIL-ACTUAL-MISMATCH pair-fail exit then
  rec contract-tier-field @ { tier }
  rec CONTRACT-GEMV rec contract-conc-gemv-xt @ contract-forward-target contract-kernel-tier
  tier <> if rec GATE-FAIL-TIER-MISMATCH pair-fail exit then
  rec CONTRACT-RAW rec contract-gemm-raw-xt @ contract-forward-target contract-kernel-tier
  tier <> if rec GATE-FAIL-RAW-TIER pair-fail exit then
  rec CONTRACT-INLINE rec contract-gemm-single-xt @ contract-forward-target contract-kernel-tier
  tier <> if rec GATE-FAIL-SINGLE-TIER pair-fail exit then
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
: contract-check-worker ( rec -- )
  { rec }
  rec contract-layout-extended? if
    rec contract-pool-safe @ 0= if s" contract: kernel is not pool-safe (dispatch refused)" exception throw then
    rec contract-worker-invariant @ 0= if s" contract: kernel is not worker-invariant (dispatch refused)" exception throw then
  then ;

: contract-check-row-shape ( rec M W -- )
  { rec M W }
  rec contract-m-parity @ 0<> M 1 and 0<> and if
    s" contract: odd M violates m-parity precondition" exception throw
  then
  rec contract-min-align-field @ { ma }
  ma 0<> if
    W 0= if s" contract: W null violates min-align precondition" exception throw then
    W ma mod 0<> if s" contract: W alignment below min-align precondition" exception throw then
  then ;

: contract-check-gemv ( rec M K W -- )
  { rec M K W }
  rec 0= if exit then
  rec M W contract-check-row-shape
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
  then ;

: contract-check-dispatch ( rec B M K W -- )
  { rec B M K W }
  rec 0= if s" contract: no record for dispatch" exception throw then
  rec contract-check-worker
  rec M K W contract-check-gemv
  rec contract-max-b @ { mx }
  mx 0<> B mx > and if
    s" contract: B above max-b precondition" exception throw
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
