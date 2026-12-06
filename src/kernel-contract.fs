\ FORTHBrain Experiment 009I.5A (R002.C Step 1) — Paired kernel-contract records.
\
\ Implements the behaviour-preserving kernel-contract record design from
\ experiments/r002c-hardware-research-corrections/production-integration-architecture.md
\ section 2: one record per operation family (Q8_0, FP16, BF16) that explicitly
\ associates the GEMV and GEMM implementations that are contractually compatible.
\
\ The records are plain Forth cells with no native dependency, so portable
\ execution and independently loadable backends are unaffected. The batch-
\ eligibility gate in src/qwen35-model.fs becomes a property check against these
\ records instead of a hardcoded kernel-name check.
\
\ THIS MODULE INTRODUCES NO BEHAVIOUR CHANGE BY ITSELF. Records are declared and
\ checked only; the incumbent gate result must remain bit-identical (R002.C Step 1
\ exit criterion).

s" kernel-contract-q8" find-name 0= [IF]

\ --- Contract tiers (architecture section 2.2) ------------------------------
0 constant TIER-NONE          \ record not configured
1 constant TIER-SCALAR        \ portable scalar reference
2 constant TIER-GGML          \ pinned GGML reference
3 constant TIER-FUSED2        \ byte-identical to the production fused2 tree
4 constant TIER-ALT-BINARY64  \ different binary64 reduction tree; worker-invariant
5 constant TIER-ALT-ROWLOOP   \ matches the rowloop sibling, not fused2
6 constant TIER-EXPERIMENTAL  \ unverified

\ --- Record layout (architecture section 2.1) --------------------------------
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

Create kernel-contract-q8   16 cells allot
Create kernel-contract-f16  16 cells allot
Create kernel-contract-bf16 16 cells allot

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

\ Portable scalar-pair record (batch-ops.fs defaults, q35m-use-portable).
: contract-publish-scalar ( rec gemv-xt matmul-xt na-a na-len nu-a nu-len -- )
  { rec gv gm naa nal nua nul }
  rec gv gm gm gm 0 TIER-SCALAR contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names ;

\ Pinned GGML-pair record (q35m-use-q8-ggml / q35m-use-f16-ggml).
: contract-publish-ggml ( rec gemv-xt matmul-xt na-a na-len nu-a nu-len -- )
  { rec gv gm naa nal nua nul }
  rec gv gm gm gm 0 TIER-GGML contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names ;

\ Native single-worker FUSED2 record (backend (forthbrain-bind-native-single)).
: contract-publish-fused2 ( rec gemv-xt gemm-raw-xt gemm-single-xt na-a na-len nu-a nu-len -- )
  { rec gv gr gs naa nal nua nul }
  rec gv gr gs gs 0 TIER-FUSED2 contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names ;

\ Pooled FUSED2 record: op-level tokens are the pool wrappers; dispatch tokens are
\ the concrete raw/single kernels (backend forthbrain-parallel-on).
: contract-publish-pooled-fused2 ( rec gemv-xt gemm-raw-xt gemm-single-xt op-mm-xt na-a na-len nu-a nu-len -- )
  { rec gv gr gs om naa nal nua nul }
  rec gv gr gs om 0 TIER-FUSED2 contract-publish-tokens
  rec 0 1 1 0 0 0 1 contract-publish-props
  rec naa nal nua nul contract-publish-names ;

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
: contract-pair-eligible? ( rec mv mm -- flag )
  { rec mv mm }
  rec 0= if false exit then
  rec contract-gemv-xt @ 0=        if false exit then
  rec contract-gemm-raw-xt @ 0=    if false exit then
  rec contract-gemm-single-xt @ 0= if false exit then
  mv rec contract-gemv-xt @ <> if false exit then
  mm rec contract-gemm-single-xt @ <>
     mm rec contract-op-mm-xt @ <> and if false exit then
  rec contract-tier-field @ contract-tier-eligible? 0= if false exit then
  rec contract-batch-capable   @ 0= if false exit then
  rec contract-worker-invariant @ 0= if false exit then
  rec contract-pool-safe      @ 0= if false exit then
  true ;

\ --- dispatch-time precondition enforcement (C1-C4) ------------------------------
\ Dynamic, per-shape preconditions are enforced at dispatch time by the pool
\ GEMV/GEMM wrappers. Step-1 production records declare permissive values
\ (parity=0, min-k=0, max-b=0, min-align=0) so incumbent execution is unchanged;
\ a restrictive record refuses dispatch rather than silently switching to a
\ numerically different path.
: contract-check-dispatch ( rec B M K W -- )
  { rec B M K W }
  rec 0= if s" contract: no record for dispatch" exception throw then
  rec contract-m-parity @ { mp }
  mp 0<> M 1 and 0<> and if
    s" contract: odd M violates m-parity precondition" exception throw
  then
  rec contract-min-k @ { mk }
  mk 0<> mk K > and if
    s" contract: K below min-k precondition" exception throw
  then
  rec contract-max-b @ { mx }
  mx 0<> B mx > and if
    s" contract: B above max-b precondition" exception throw
  then
  rec contract-min-align-field @ { ma }
  ma 0<> W ma mod 0<> and if
    s" contract: W alignment below min-align precondition" exception throw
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
  ."  rowbytes="  rec contract-rowbytes     @ .
  ."  batch-cap=" rec contract-batch-capable @ .
  ."  winv="      rec contract-worker-invariant @ .
  ."  pool-safe=" rec contract-pool-safe    @ .
  ."  parity="    rec contract-m-parity     @ .
  ."  min-k="     rec contract-min-k        @ .
  ."  max-b="     rec contract-max-b        @ .
  ."  min-align=" rec contract-min-align-field @ . ;

[THEN]