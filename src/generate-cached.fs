\ FORTHBrain Experiment 007C — Cached Autoregressive Text Generation in Forth
\
\ Preserves all Experiment 007B uncached generation words (`generate-raw`, `generate-chat`,
\ `gen-from-tokens`) intact while adding persistent-KV cached generation:
\   cgen-alloc              ( max-seq -- )
\   cgen-free               ( -- )
\   cgen-reset              ( -- )
\   cgen-from-tokens             ( init-ids n-prompt max-new -- n-gen )
\   cgen-from-tokens-incremental ( init-ids n-prompt max-new -- n-gen )
\   cgen-continue                ( max-new -- n-gen )
\   generate-raw-cached     ( prompt-a prompt-u max-new -- n-gen )
\   generate-chat-cached    ( user-a user-u max-new -- n-gen )
\   generate-chat-sys-cached ( sys-a sys-u user-a user-u max-new -- n-gen )
\
\ Emitted vs. committed token accounting:
\   After prefilling `n-prompt` tokens, `kv-length == n-prompt` and `cgen-logits-buf` holds
\   logits for `n-prompt - 1`, predicting emitted token 0. Each subsequent decode step feeds
\   the previously emitted token into `model-cached-step` (committing it to the KV cache) and
\   produces the next logits. The final emitted non-EOG token is stored in `cgen-pending-tok`
\   (not yet fed into the KV cache) so `cgen-continue` feeds it cleanly with zero duplication
\   and zero skipped tokens!

require generation-common.fs
require architectures.fs
require tokenizer.fs
require sampler.fs
require generate.fs

Variable cgen-ready          0 cgen-ready !
Variable cgen-busy           0 cgen-busy !
Variable cgen-max-seq        0 cgen-max-seq !
Variable cgen-prompt-len     0 cgen-prompt-len !
Variable cgen-n-gen          0 cgen-n-gen !
Variable cgen-stop-reason    0 cgen-stop-reason !
Variable cgen-stream-on      1 cgen-stream-on !
Variable cgen-render-special 0 cgen-render-special !
Variable cgen-pending-tok   -1 cgen-pending-tok !   \ last emitted token not yet in KV cache (-1 = none)
Variable cgen-pending-len   -1 cgen-pending-len !   \ committed boundary that produced cgen-pending-tok

\ Separate prefill vs incremental decode diagnostics (microseconds)
Variable cgen-encode-us      0 cgen-encode-us !
Variable cgen-prefill-us     0 cgen-prefill-us !
Variable cgen-decode-us      0 cgen-decode-us !
Variable cgen-ttft-us        0 cgen-ttft-us !
Variable cgen-decode-fwd-us  0 cgen-decode-fwd-us !
Variable cgen-sample-us      0 cgen-sample-us !
Variable cgen-utf8-us        0 cgen-utf8-us !
Variable cgen-total-us       0 cgen-total-us !

\ Exact-prefix state reuse configuration, logits validity, and replay observability
0 constant CGEN-REPLAY-NONE
1 constant CGEN-REPLAY-FORCED
2 constant CGEN-REPLAY-DISABLED
3 constant CGEN-REPLAY-EMPTY
4 constant CGEN-REPLAY-INVALID
5 constant CGEN-REPLAY-POS0
6 constant CGEN-REPLAY-PREFIX-MISMATCH
7 constant CGEN-REPLAY-LOGITS-STALE
8 constant CGEN-REPLAY-HOOK-CHANGED
9 constant CGEN-REPLAY-BACKEND-UNQUALIFIED

Variable cgen-reuse-on          1 cgen-reuse-on !
Variable cgen-reused-tokens     0 cgen-reused-tokens !
Variable cgen-new-prompt-tokens 0 cgen-new-prompt-tokens !
Variable cgen-full-replay       1 cgen-full-replay !
Variable cgen-replay-reason     CGEN-REPLAY-EMPTY cgen-replay-reason !
Variable cgen-logits-valid      0 cgen-logits-valid !
Variable cgen-logits-len        0 cgen-logits-len !
Variable cgen-logits-gen        0 cgen-logits-gen !
Variable cgen-saved-lm-head     0 cgen-saved-lm-head !
Variable cgen-saved-layer-hook  0 cgen-saved-layer-hook !

\ 010A.1: rewritten without case/of/endof (Gforth 1.0.2 aborts on a compiled
\ string in a case default branch with no matching of).
: cgen-replay-reason$ ( code -- a u )
  dup CGEN-REPLAY-NONE            = if drop s" none"               exit then
  dup CGEN-REPLAY-FORCED          = if drop s" forced"             exit then
  dup CGEN-REPLAY-DISABLED        = if drop s" reuse-disabled"     exit then
  dup CGEN-REPLAY-EMPTY           = if drop s" empty-state"        exit then
  dup CGEN-REPLAY-INVALID         = if drop s" state-invalidated"  exit then
  dup CGEN-REPLAY-POS0            = if drop s" nonzero-pos0"       exit then
  dup CGEN-REPLAY-PREFIX-MISMATCH = if drop s" prefix-mismatch"    exit then
  dup CGEN-REPLAY-LOGITS-STALE    = if drop s" logits-unavailable" exit then
  dup CGEN-REPLAY-HOOK-CHANGED        = if drop s" hook-changed"        exit then
  dup CGEN-REPLAY-BACKEND-UNQUALIFIED = if drop s" backend-unqualified" exit then
  drop s" unknown" ;

: cgen-cur-lm-head ( -- xt|0 )
  s" op-lm-head" find-name ?dup if name>interpret defer@ else 0 then ;
: cgen-cur-layer-hook ( -- xt|0 )
  s" on-layer-done" find-name ?dup if name>interpret defer@ else 0 then ;
: cgen-snapshot-hooks ( -- )
  cgen-cur-layer-hook cgen-saved-layer-hook ! ;
: cgen-layer-hook-matches? ( -- flag )
  cgen-cur-layer-hook cgen-saved-layer-hook @ = ;
: cgen-clear-logits-valid ( -- )
  0 cgen-logits-valid !  0 cgen-logits-len !  0 cgen-logits-gen ! ;
: cgen-forget-pending ( -- )
  -1 cgen-pending-tok !  -1 cgen-pending-len ! ;
\ Invalidate reusable neural state after a committed-boundary failure. The
\ conversation bytes remain authoritative; the next request must replay.
: cgen-invalidate ( -- )
  arch-invalidate
  cgen-clear-logits-valid
  cgen-forget-pending ;
: cgen-mark-logits-valid ( -- )
  1 cgen-logits-valid !
  arch-context-used cgen-logits-len !
  brain-gen-id @ cgen-logits-gen !
  cgen-cur-lm-head cgen-saved-lm-head ! ;
: cgen-logits-valid? ( -- flag )
  cgen-logits-valid @ 0<>
  cgen-logits-len @ arch-context-used = and
  cgen-logits-gen @ brain-gen-id @ = and
  cgen-cur-lm-head cgen-saved-lm-head @ = and ;

0 Value cgen-out-ids         \ [cgen-max-seq] cells: generated token IDs of last call
0 Value cgen-logits-buf      \ [vocab_size] 4B floats
0 Value cgen-step-us         \ [cgen-max-seq] cells: per-token latency in us
32768 constant CGEN-MAX-CONTEXT

: ?cgen-ready ( -- )
  ?arch-ready
  ?tok-ready
  cgen-ready @ 0= if s" cgen: call cgen-alloc before cached generation" exception throw then ;

: cgen-free-one ( addr -- ) ?dup if free throw then ;

: cgen-free ( -- )
  ?matvec-quiescent
  cgen-busy @ 0<> if s" cgen: cannot free while cached generation is active" exception throw then
  cgen-out-ids    cgen-free-one  0 to cgen-out-ids
  cgen-logits-buf cgen-free-one  0 to cgen-logits-buf
  cgen-step-us    cgen-free-one  0 to cgen-step-us
  cgen-forget-pending
  cgen-clear-logits-valid
  0 cgen-saved-layer-hook !
  0 cgen-reused-tokens !  0 cgen-new-prompt-tokens !
  1 cgen-full-replay !  CGEN-REPLAY-EMPTY cgen-replay-reason !
  0 cgen-encode-us !  0 cgen-prefill-us !  0 cgen-decode-us !
  0 cgen-ttft-us !    0 cgen-decode-fwd-us !  0 cgen-sample-us !
  0 cgen-utf8-us !    0 cgen-total-us !
  0 cgen-max-seq !  0 cgen-ready !
  arch-free
  sampler-free
  tok-free ;

\ Validate requested capacity against the selected architecture's maximum.
\   Data stack:  ( max-seq -- max-seq )
\   FP stack:    ( -- )
: cgen-check-max-seq ( max-seq -- max-seq )
  { n | amax }
  arch-max-context to amax
  n 1 < n amax > or if
    amax 4096  = if s" cgen: max-seq must be in [1, 4096]" exception throw then
    amax 32768 = if s" cgen: max-seq must be in [1, 32768]" exception throw then
    amax 16    = if s" cgen: max-seq must be in [1, 16]" exception throw then
    s" cgen: max-seq exceeds architecture capacity" exception throw
  then
  n ;

\ Allocate 1-token model scratch + tokenizer + persistent FP32 KV cache of capacity `max-seq`!
: cgen-alloc ( max-seq -- )
  ?brain-open
  arch-selected? 0= if arch-select then
  ?matvec-quiescent
  cgen-busy @ 0<> if s" cgen: cannot allocate while cached generation is active" exception throw then
  cgen-check-max-seq
  cgen-ready @ if cgen-free then
  dup cgen-max-seq !
  dup arch-alloc
  tok-init
  dup cells              allocate throw to cgen-out-ids
  arch-model-vocab 4 *   allocate throw to cgen-logits-buf
  cells                  allocate throw to cgen-step-us
  cgen-forget-pending
  cgen-clear-logits-valid
  cgen-snapshot-hooks
  0 cgen-reused-tokens !  0 cgen-new-prompt-tokens !
  1 cgen-full-replay !  CGEN-REPLAY-EMPTY cgen-replay-reason !
  1 cgen-ready ! ;

: cgen-reset ( -- )
  ?cgen-ready
  arch-reset
  cgen-clear-logits-valid
  cgen-snapshot-hooks
  cgen-forget-pending
  0 cgen-prompt-len !  0 cgen-n-gen !
  0 cgen-reused-tokens !  0 cgen-new-prompt-tokens !
  1 cgen-full-replay !  CGEN-REPLAY-EMPTY cgen-replay-reason ! ;

: cgen-total-scratch-bytes ( -- u )
  arch-model-scratch-bytes tok-mem-usage + arch-context-bytes +
  cgen-max-seq @ 2 * cells +
  arch-model-vocab 4 * + ;

\ Internal: given logits already populated in `cgen-logits-buf` (step 0) OR a pending
\ token in `cgen-pending-tok` (continuation), generate up to `max-new` tokens incrementally.
: (cgen-decode-loop) ( max-new have-logits? -- n-gen )
  { maxn have-lo }
  0 cgen-n-gen !
  GEN-STOP-MAX cgen-stop-reason !
  0 cgen-decode-fwd-us !  0 cgen-sample-us !  0 cgen-utf8-us !
  tok-stream-reset
  PROGRESS-DECODE 0 maxn progress

  maxn 0 ?do
    utime drop { t0 }
    i 0= have-lo and 0= if
      \ Feed pending token into KV cache and compute next logits
      cgen-pending-tok @ dup 0< if drop s" cgen: no pending token for decode step" exception throw then
      cgen-logits-buf arch-step
      cgen-forget-pending
      utime drop t0 - cgen-decode-fwd-us +!
    then

    utime drop { ts0 }
    cgen-logits-buf arch-model-vocab op-select-token { next-tok }
    utime drop ts0 - cgen-sample-us +!

    next-tok cgen-out-ids i cells + !
    1 cgen-n-gen +!
    utime drop t0 - cgen-step-us i cells + !
    PROGRESS-DECODE cgen-n-gen @ maxn progress

    next-tok tok-eog? if
      cgen-render-special @ cgen-stream-on @ and if
        next-tok true tok-stream-push
      then
      cgen-forget-pending
      GEN-STOP-EOG cgen-stop-reason !
      leave
    then

    next-tok cgen-pending-tok !
    arch-context-used cgen-pending-len !

    cgen-stream-on @ if
      utime drop { tu0 }
      next-tok cgen-render-special @ tok-stream-push
      utime drop tu0 - cgen-utf8-us +!
    then

    next-tok i on-gen-token if
      GEN-STOP-USER cgen-stop-reason !
      leave
    then
  loop

  cgen-stream-on @ if tok-stream-finish then
  cgen-n-gen @ ;

\ No-locals catch helpers keep Gforth exception codes intact across catch/throw.
: (cgen-run-prefill) ( ids n logits -- )
  ['] arch-prefill catch ?dup if
    >r 2drop drop
    arch-invalidate cgen-clear-logits-valid
    cgen-forget-pending op-backend-req-end 0 cgen-busy !
    r> throw
  then ;

: (cgen-run-decode) ( maxn have-lo? -- ng )
  ['] (cgen-decode-loop) catch ?dup if
    >r 2drop
    arch-invalidate cgen-clear-logits-valid
    cgen-forget-pending op-backend-req-end 0 cgen-busy !
    r> throw
  then ;

: (cgen-run-continue-decode) ( maxn -- ng )
  false ['] (cgen-decode-loop) catch ?dup if
    >r 2drop
    arch-invalidate cgen-clear-logits-valid
    op-backend-req-end 0 cgen-busy !
    r> throw
  then ;

: (cgen-validate-gen-args) ( init-ids np maxn -- )
  { init-ids np maxn }
  np 1 < if s" cgen: prompt must contain at least 1 token" exception throw then
  maxn 0< if s" cgen: max-new must be >= 0" exception throw then
  \ Note: prefill commits `np` tokens; `maxn > 1` commits `maxn - 1` more decode tokens -> total `np + max(0, maxn-1) <= cap`
  np maxn 1- 0 max + arch-context-capacity > if
    s" cgen: prompt + decode steps exceed KV cache capacity" exception throw
  then
  arch-model-vocab { nv }
  np 0 ?do
    init-ids i cells + @ dup 0< swap nv >= or if
      s" cgen: prompt token id out of range" exception throw
    then
  loop ;

\ Reset cache, prefill `n-prompt` tokens, and generate up to `max-new` tokens incrementally.
: cgen-from-tokens ( init-ids n-prompt max-new -- n-gen )
  ?cgen-ready
  cgen-busy @ 0<> if 2drop drop s" cgen: reentrant cached generation rejected" exception throw then
  { init-ids np maxn | t-all0 t-decode0 }
  init-ids np maxn (cgen-validate-gen-args)

  1 cgen-busy !
  op-backend-req-begin
  cgen-clear-logits-valid
  arch-reset
  cgen-snapshot-hooks
  cgen-forget-pending
  np cgen-prompt-len !
  0 cgen-reused-tokens !
  np cgen-new-prompt-tokens !
  1 cgen-full-replay !
  CGEN-REPLAY-FORCED cgen-replay-reason !
  utime drop to t-all0

  init-ids np cgen-logits-buf (cgen-run-prefill)
  cgen-mark-logits-valid
  utime drop t-all0 - cgen-prefill-us !

  utime drop to t-decode0
  maxn true (cgen-run-decode) { ng }
  cgen-mark-logits-valid
  utime drop t-decode0 - cgen-decode-us !
  utime drop t-all0 - cgen-total-us !
  ng 0> if cgen-prefill-us @ cgen-step-us @ + cgen-ttft-us ! else cgen-prefill-us @ cgen-ttft-us ! then
  op-backend-req-end
  0 cgen-busy !
  ng ;

: cgen-prefix-matches? ( init-ids hist len -- flag )
  { init-ids hist len }
  len 0 ?do
    init-ids i cells + @  hist i cells + @ <> if false unloop exit then
  loop
  true ;

: cgen-check-reuse ( init-ids np -- reused reason )
  { init-ids np | hist hlen }
  cgen-reuse-on @ 0= if 0 CGEN-REPLAY-DISABLED exit then
  arch-cache-valid? 0= if 0 CGEN-REPLAY-INVALID exit then
  op-backend-reuse-ok? 0= if 0 CGEN-REPLAY-BACKEND-UNQUALIFIED exit then
  arch-context-pos0 0<> if 0 CGEN-REPLAY-POS0 exit then
  arch-context-history to hlen to hist
  hlen arch-context-used <> if 0 CGEN-REPLAY-INVALID exit then
  hlen 0<= hist 0= or if 0 CGEN-REPLAY-EMPTY exit then
  cgen-layer-hook-matches? 0= if 0 CGEN-REPLAY-HOOK-CHANGED exit then
  hlen np > if 0 CGEN-REPLAY-PREFIX-MISMATCH exit then
  init-ids hist hlen cgen-prefix-matches? 0= if 0 CGEN-REPLAY-PREFIX-MISMATCH exit then
  hlen np = if
    cgen-logits-valid? if
      hlen CGEN-REPLAY-NONE
    else
      0 CGEN-REPLAY-LOGITS-STALE
    then
    exit
  then
  hlen CGEN-REPLAY-NONE ;

\ Exact-prefix incremental continuation or safe full replay.
: cgen-from-tokens-incremental ( init-ids n-prompt max-new -- n-gen )
  ?cgen-ready
  cgen-busy @ 0<> if 2drop drop s" cgen: reentrant cached generation rejected" exception throw then
  { init-ids np maxn | reused reason new-np t-all0 t-decode0 }
  init-ids np maxn (cgen-validate-gen-args)

  init-ids np cgen-check-reuse to reason to reused
  np reused - to new-np

  1 cgen-busy !
  op-backend-req-begin
  cgen-forget-pending
  np cgen-prompt-len !
  reused cgen-reused-tokens !
  new-np cgen-new-prompt-tokens !
  reason CGEN-REPLAY-NONE <> if 1 else 0 then cgen-full-replay !
  reason cgen-replay-reason !
  utime drop to t-all0

  reason CGEN-REPLAY-NONE <> if
    cgen-clear-logits-valid
    arch-reset
    cgen-snapshot-hooks
    init-ids np cgen-logits-buf (cgen-run-prefill)
    cgen-mark-logits-valid
    utime drop t-all0 - cgen-prefill-us !
  else
    new-np 0> if
      cgen-clear-logits-valid
      init-ids reused cells + new-np cgen-logits-buf (cgen-run-prefill)
      cgen-mark-logits-valid
      utime drop t-all0 - cgen-prefill-us !
    else
      0 arch-last-eff-batch !
      ARCH-BATCH-FB-ZERO-TOKENS arch-last-batch-fb !
      0 cgen-prefill-us !
    then
  then

  utime drop to t-decode0
  maxn true (cgen-run-decode) { ng }
  cgen-mark-logits-valid
  utime drop t-decode0 - cgen-decode-us !
  utime drop t-all0 - cgen-total-us !
  ng 0> if cgen-prefill-us @ cgen-step-us @ + cgen-ttft-us ! else cgen-prefill-us @ cgen-ttft-us ! then
  op-backend-req-end
  0 cgen-busy !
  ng ;

\ Continue generating from the current valid KV cache (without duplicating or skipping pending token!).
\ Works after `cgen-from-tokens` OR after `arch-rebuild` (when `cgen-logits-buf` was refreshed)!
: cgen-continue ( max-new -- n-gen )
  ?cgen-ready
  ?arch-cache-valid
  cgen-busy @ 0<> if drop s" cgen: reentrant cached continuation rejected" exception throw then
  { maxn }
  maxn 0< if s" cgen: max-new must be >= 0" exception throw then
  cgen-pending-tok @ 0< if s" cgen: no active sequence to continue (call cgen-from-tokens first)" exception throw then
  \ Continuation is only valid when the pending token was sampled at the
  \ currently committed boundary and the applicable layer-hook policy is the
  \ one under which the cache was built. A failed or partial rebuild changes
  \ one of these and must be repaired by an explicit rebuild/full replay first.
  cgen-pending-len @ 0< if s" cgen: pending token provenance is unavailable" exception throw then
  cgen-pending-len @ arch-context-used <> if
    s" cgen: pending token does not match the committed boundary" exception throw
  then
  cgen-layer-hook-matches? 0= if
    s" cgen: layer hook changed since the cached sequence was built" exception throw
  then
  arch-context-used maxn + arch-context-capacity > if s" cgen: continuation exceeds KV cache capacity" exception throw then
  1 cgen-busy !
  op-backend-req-begin
  0 cgen-reused-tokens !  0 cgen-new-prompt-tokens !
  0 arch-last-eff-batch !  ARCH-BATCH-FB-ZERO-TOKENS arch-last-batch-fb !
  0 cgen-full-replay !  CGEN-REPLAY-NONE cgen-replay-reason !
  utime drop { t0 }
  maxn (cgen-run-continue-decode) drop
  cgen-mark-logits-valid
  utime drop t0 - cgen-total-us !
  cgen-total-us @ cgen-decode-us !
  0 cgen-prefill-us !  0 cgen-encode-us !
  cgen-n-gen @ 0> if cgen-step-us @ cgen-ttft-us ! else 0 cgen-ttft-us ! then
  op-backend-req-end
  0 cgen-busy !
  cgen-n-gen @ ;

\ High-level cached raw text completion
: generate-raw-cached ( prompt-a prompt-u max-new -- n-gen )
  ?cgen-ready
  { pa pu maxn }
  arch-context-capacity cells allocate throw { pbuf }
  utime drop { te0 }
  pa pu pbuf arch-context-capacity false false ['] tok-encode catch ?dup if
    pbuf free throw throw
  then
  { np }
  utime drop te0 - cgen-encode-us !
  pbuf np maxn ['] cgen-from-tokens catch ?dup if
    pbuf free throw throw
  then
  pbuf free throw ;

\ High-level cached SmolLM2 chat completion (with explicit system prompt)
: generate-chat-sys-cached ( sys-a sys-u user-a user-u max-new -- n-gen )
  ?cgen-ready
  { sa su ua uu maxn | te0 cap fbuf flen pbuf np }
  utime drop to te0
  su uu + 512 + to cap
  cap allocate throw to fbuf
  sa su ua uu true fbuf cap ['] chat-format-smollm2 catch ?dup if
    fbuf free drop throw
  then
  to flen
  arch-context-capacity cells allocate ?dup if
    nip fbuf free drop throw
  then to pbuf
  fbuf flen pbuf arch-context-capacity true false ['] tok-encode catch ?dup if
    pbuf free drop fbuf free drop throw
  then
  to np
  fbuf free drop
  utime drop te0 - cgen-encode-us !
  pbuf np maxn ['] cgen-from-tokens catch ?dup if
    pbuf free throw throw
  then
  pbuf free throw ;

: generate-chat-cached ( user-a user-u max-new -- n-gen )
  { ua uu maxn }
  0 0 ua uu maxn generate-chat-sys-cached ;
