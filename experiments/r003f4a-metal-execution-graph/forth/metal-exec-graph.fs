\ R003.F.4A — Forth-Controlled GPU Execution Graph Foundations (`gx-ctx`).
\
\ Architecture:
\   Tier 1 (borrowed immutable): MTLDevice, pipeline handles, read-only weight buffers.
\   Tier 2 (owned per context):  MTLCommandQueue, command group handle, 7 lazily-grown
\                                GPU-resident intermediate arena slots, RAW/WAR/WAW hazard
\                                tracker, op descriptor sequence, counters, and targeted
\                                activation observation/intervention state.
\
\ No global mutable arena or command-recording state is added by this module.
\ Multiple independent `gx-ctx` instances can share a single MTLDevice and read-only
\ mapped GGUF weight library without aliasing.

s" gx-ctx-create" find-name 0= [IF]

\ Arena slot indices
0 constant GX-SLOT-IN-F32
1 constant GX-SLOT-IN-Q8
2 constant GX-SLOT-UP
3 constant GX-SLOT-GATE
4 constant GX-SLOT-SWIGLU
5 constant GX-SLOT-SWIGLU-Q8
6 constant GX-SLOT-OUT
7 constant GX-MAX-SLOTS

\ Context recording states
0 constant GX-IDLE
1 constant GX-OPEN
2 constant GX-COMMITTED

\ Op kinds (recorded descriptor metadata)
1 constant GX-OP-QUANT-Q8
2 constant GX-OP-Q8-PROJ
3 constant GX-OP-BF16-PROJ
4 constant GX-OP-SILU-MUL
5 constant GX-OP-BARRIER

\ Intervention ops (matching src/act-probe.fs)
0 constant GX-ACT-MUL
1 constant GX-ACT-ADD
2 constant GX-ACT-SET

32 constant GX-MAX-OPS
8  constant GX-OP-CELLS

\ gx-ctx struct field offsets (in cells, 64-bit)
 0 cells constant GX-OFF-DEV         \ borrowed MTLDevice
 1 cells constant GX-OFF-QUEUE       \ owned MTLCommandQueue
 2 cells constant GX-OFF-GROUP       \ owned active fbm_group_t handle (or 0)
 3 cells constant GX-OFF-STATE       \ GX-IDLE | GX-OPEN | GX-COMMITTED
 4 cells constant GX-OFF-DIRTY-R     \ bitmask of slots read since last barrier
 5 cells constant GX-OFF-DIRTY-W     \ bitmask of slots written since last barrier
 6 cells constant GX-OFF-OP-CNT      \ number of recorded ops in current sequence
 7 cells constant GX-OFF-CHAINS      \ cumulative chains executed
 8 cells constant GX-OFF-DISPATCHES  \ cumulative dispatches encoded
 9 cells constant GX-OFF-BARRIERS    \ cumulative memory barriers emitted
10 cells constant GX-OFF-SAVED-WAITS \ cumulative host waits saved vs incumbent
11 cells constant GX-OFF-SYNC-SPLITS \ cumulative selective mid-chain sync splits
12 cells constant GX-OFF-UPLOADS     \ cumulative upload bytes
13 cells constant GX-OFF-DOWNLOADS   \ cumulative download bytes
14 cells constant GX-OFF-OBS-ON      \ 0 | 1
15 cells constant GX-OFF-OBS-BLK     \ target block (-1 = any)
16 cells constant GX-OFF-OBS-POS     \ target pos (-1 = any)
17 cells constant GX-OFF-OBS-BUF     \ host FP32 buffer for captured activation
18 cells constant GX-OFF-OBS-CAP     \ capacity of obs host buffer (bytes)
19 cells constant GX-OFF-OBS-LEN     \ last captured element count
20 cells constant GX-OFF-INT-ON      \ 0 | 1
21 cells constant GX-OFF-INT-BLK     \ target block (-1 = any)
22 cells constant GX-OFF-INT-POS     \ target pos (-1 = any)
23 cells constant GX-OFF-INT-ELEM    \ target element index
24 cells constant GX-OFF-INT-OP      \ GX-ACT-MUL | ADD | SET
25 cells constant GX-OFF-INT-GEN     \ monotonic counter bumped on any int mutation
26 cells constant GX-OFF-INT-VAL     \ IEEE binary64 value (1 float/cell)
27 cells constant GX-OFF-SLOTS       \ GX-MAX-SLOTS MTLBuffer handles
27 GX-MAX-SLOTS + cells constant GX-OFF-SCAPS   \ GX-MAX-SLOTS capacities (bytes)
27 GX-MAX-SLOTS 2 * + cells constant GX-OFF-OPS \ GX-MAX-OPS * GX-OP-CELLS cells
27 GX-MAX-SLOTS 2 * + GX-MAX-OPS GX-OP-CELLS * + cells constant /GX-CTX

: gx-align256 ( n -- n' ) 255 + -256 and ;
: gx-bit ( slot -- mask ) 1 swap lshift ;

: gx-slot-addr ( ctx slot -- addr ) cells swap GX-OFF-SLOTS + + ;
: gx-scap-addr ( ctx slot -- addr ) cells swap GX-OFF-SCAPS + + ;
: gx-slot-buf  ( ctx slot -- buf )  gx-slot-addr @ ;
: gx-slot-cap  ( ctx slot -- cap )  gx-scap-addr @ ;

\ Temporary small parameter/handle scratch (used synchronously during encode only).
Create gx-handles 3 cells allot
Create gx-offsets 3 cells allot
Create gx-params  16 allot

\ Create a new independent execution context borrowing `device`.
\ Allocates its own dedicated MTLCommandQueue and zero-initialized arena table.
\   Data stack:  ( device -- ctx )
\   FP stack:    ( -- )
\   Ownership:   caller owns `ctx` and must call `gx-ctx-destroy` before releasing `device`.
: gx-ctx-create ( device -- ctx )
  { dev | ctx que }
  dev 0= if s" gx: null device" exception throw then
  dev metal-error-buffer metal-error-capacity fbm-queue-create metal-require to que
  /GX-CTX ['] allocate catch ?dup if
    >r drop que fbm-release r> throw
  then drop to ctx
  ctx /GX-CTX 0 fill
  dev ctx GX-OFF-DEV + !
  que ctx GX-OFF-QUEUE + !
  GX-IDLE ctx GX-OFF-STATE + !
  -1 ctx GX-OFF-OBS-BLK + !
  -1 ctx GX-OFF-OBS-POS + !
  -1 ctx GX-OFF-INT-BLK + !
  -1 ctx GX-OFF-INT-POS + !
  ctx ;

\ Return true iff `ctx` has no open, committed, or pending GPU group.
\   Data stack:  ( ctx -- flag )
\   FP stack:    ( -- )
: gx-ctx-quiescent? ( ctx -- flag )
  dup 0= if drop true exit then
  dup GX-OFF-STATE + @ GX-IDLE = swap GX-OFF-GROUP + @ 0= and ;

\ Abort and drain any open/committed GPU group owned by `ctx`.
\ Safe to call in any state (including after exceptions or with ctx == 0).
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-abort ( ctx -- )
  dup 0= if drop exit then
  { ctx }
  ctx GX-OFF-GROUP + @ ?dup if
    metal-group-release
    0 ctx GX-OFF-GROUP + !
  then
  GX-IDLE ctx GX-OFF-STATE + !
  0 ctx GX-OFF-DIRTY-R + !
  0 ctx GX-OFF-DIRTY-W + !
  0 ctx GX-OFF-OP-CNT + ! ;

\ Destroy `ctx`, draining pending GPU work before releasing all owned arena
\ buffers, host observation buffer, and dedicated MTLCommandQueue.
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-ctx-destroy ( ctx -- )
  dup 0= if drop exit then
  { ctx }
  ctx gx-abort
  GX-MAX-SLOTS 0 ?do
    ctx i gx-slot-buf ?dup if
      fbm-buffer-release
      0 ctx i gx-slot-addr !
      0 ctx i gx-scap-addr !
    then
  loop
  ctx GX-OFF-OBS-BUF + @ ?dup if
    free drop
    0 ctx GX-OFF-OBS-BUF + !
    0 ctx GX-OFF-OBS-CAP + !
  then
  ctx GX-OFF-QUEUE + @ ?dup if
    fbm-release
    0 ctx GX-OFF-QUEUE + !
  then
  ctx free drop ;

\ Reset cumulative per-context counters.
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-stats-reset ( ctx -- )
  { ctx }
  0 ctx GX-OFF-CHAINS + !
  0 ctx GX-OFF-DISPATCHES + !
  0 ctx GX-OFF-BARRIERS + !
  0 ctx GX-OFF-SAVED-WAITS + !
  0 ctx GX-OFF-SYNC-SPLITS + !
  0 ctx GX-OFF-UPLOADS + !
  0 ctx GX-OFF-DOWNLOADS + ! ;

\ Lazily ensure arena slot buffer can hold at least `bytes` (256B-aligned, min 4096B).
\ Must NOT be called while a group referencing the old slot handle is committed.
\   Data stack:  ( ctx slot bytes -- )
\   FP stack:    ( -- )
: gx-ensure-slot ( ctx slot bytes -- )
  { ctx slot bytes | need fresh }
  bytes 4096 max gx-align256 to need
  ctx slot gx-scap-addr @ need >= if exit then
  ctx GX-OFF-STATE + @ GX-COMMITTED = if
    s" gx: cannot resize arena slot while group is committed" exception throw
  then
  ctx GX-OFF-DEV + @ need metal-buffer to fresh
  ctx slot gx-slot-buf ?dup if fbm-buffer-release then
  fresh ctx slot gx-slot-addr !
  need ctx slot gx-scap-addr ! ;

\ Begin a new command-buffer sequence on `ctx` with optional profiler `label-id`.
\   Data stack:  ( ctx label-id -- )
\   FP stack:    ( -- )
: gx-begin ( ctx label-id -- )
  { ctx lbl | grp }
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    ctx gx-abort
    s" gx: begin called while context not idle" exception throw
  then
  ctx GX-OFF-QUEUE + @ metal-group-begin to grp
  grp lbl fbm-group-set-label
  grp ctx GX-OFF-GROUP + !
  GX-OPEN ctx GX-OFF-STATE + !
  0 ctx GX-OFF-DIRTY-R + !
  0 ctx GX-OFF-DIRTY-W + !
  0 ctx GX-OFF-OP-CNT + ! ;

\ Record an operation descriptor into ctx->ops (informational/audit trail).
\   Data stack:  ( ctx kind rmask wmask tier B M K -- )
\   FP stack:    ( -- )
: gx-log-op ( ctx kind rmask wmask tier B M K -- )
  { ctx kind rm wm tier B M K | idx p }
  ctx GX-OFF-OP-CNT + @ to idx
  idx GX-MAX-OPS >= if exit then
  ctx GX-OFF-OPS + idx GX-OP-CELLS * cells + to p
  kind p 0 cells + !
  rm   p 1 cells + !
  wm   p 2 cells + !
  tier p 3 cells + !
  B    p 4 cells + !
  M    p 5 cells + !
  K    p 6 cells + !
  0    p 7 cells + !
  idx 1+ ctx GX-OFF-OP-CNT + ! ;

\ Check RAW/WAR/WAW hazards against pending slot masks; emit buffer-scope
\ memory barrier iff a genuine dependency conflict exists.
\   Data stack:  ( ctx rmask wmask -- )
\   FP stack:    ( -- )
: gx-hazard-check ( ctx rmask wmask -- )
  { ctx rm wm | dr dw conflict }
  ctx GX-OFF-DIRTY-R + @ to dr
  ctx GX-OFF-DIRTY-W + @ to dw
  rm dw and  wm dr dw or and  or to conflict
  conflict 0<> if
    ctx GX-OFF-GROUP + @ ['] metal-group-barrier catch ?dup if
      >r drop ctx gx-abort r> throw
    then
    1 ctx GX-OFF-BARRIERS + +!
    0 to dr
    0 to dw
  then
  dr rm or ctx GX-OFF-DIRTY-R + !
  dw wm or ctx GX-OFF-DIRTY-W + ! ;

\ Upload host bytes into GPU-resident arena slot (only when context is not committed).
\ Records transfer time if `fbm-prof-is-enabled` is nonzero.
\   Data stack:  ( ctx slot src-addr bytes -- )
\   FP stack:    ( -- )
: gx-upload-slot ( ctx slot src bytes -- )
  { ctx slot src bytes | dst t0 }
  bytes 0<= if exit then
  ctx slot bytes gx-ensure-slot
  ctx slot gx-slot-buf fbm-buffer-contents to dst
  fbm-prof-is-enabled if
    utime drop to t0
    src dst bytes move
    0 bytes utime drop t0 - 1000 * fbm-prof-record-transfer
  else
    src dst bytes move
  then
  bytes ctx GX-OFF-UPLOADS + +! ;

\ Download bytes from GPU-resident arena slot to host buffer (caller must sync first!).
\   Data stack:  ( ctx slot dst-addr bytes -- )
\   FP stack:    ( -- )
: gx-download-slot ( ctx slot dst bytes -- )
  { ctx slot dst bytes | src t0 }
  bytes 0<= if exit then
  ctx slot gx-slot-buf fbm-buffer-contents to src
  fbm-prof-is-enabled if
    utime drop to t0
    src dst bytes move
    1 bytes utime drop t0 - 1000 * fbm-prof-record-transfer
  else
    src dst bytes move
  then
  bytes ctx GX-OFF-DOWNLOADS + +! ;

\ Encode exact Q8_0 quantization: src-slot (F32) -> dst-slot (Q8_0), `count` elements.
\   Data stack:  ( ctx pipe src-slot dst-slot count -- )
\   FP stack:    ( -- )
: gx-rec-quant-q8 ( ctx pipe src-slot dst-slot count -- )
  { ctx pipe ss ds count | nblk tgs gx }
  count 0<= if exit then
  ctx ss gx-bit ds gx-bit gx-hazard-check
  ctx GX-OP-QUANT-Q8 ss gx-bit ds gx-bit TIER-SCALAR 1 count 32 gx-log-op
  ctx ss gx-slot-buf gx-handles 0 cells + !
  ctx ds gx-slot-buf gx-handles 1 cells + !
  0 gx-offsets 0 cells + !
  0 gx-offsets 1 cells + !
  gx-params 16 0 fill  count gx-params l!
  count 5 rshift to nblk
  nblk 3 + 4 / to tgs
  tgs 128 * to gx
  ctx GX-OFF-GROUP + @ pipe gx-handles gx-offsets 2 gx-params 16
  gx 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r ctx gx-abort r> throw
  then
  1 ctx GX-OFF-DISPATCHES + +! ;

\ Encode exact binary64 SiLU*mul: gate-slot * up-slot -> dst-slot, `count` elements.
\   Data stack:  ( ctx pipe gate-slot up-slot dst-slot count -- )
\   FP stack:    ( -- )
: gx-rec-silu-mul ( ctx pipe gate-slot up-slot dst-slot count -- )
  { ctx pipe gs us ds count | gx }
  count 0<= if exit then
  ctx gs gx-bit us gx-bit or ds gx-bit gx-hazard-check
  ctx GX-OP-SILU-MUL gs gx-bit us gx-bit or ds gx-bit TIER-SCALAR 1 count 1 gx-log-op
  ctx gs gx-slot-buf gx-handles 0 cells + !
  ctx us gx-slot-buf gx-handles 1 cells + !
  ctx ds gx-slot-buf gx-handles 2 cells + !
  0 gx-offsets 0 cells + !
  0 gx-offsets 1 cells + !
  0 gx-offsets 2 cells + !
  gx-params 16 0 fill  count gx-params l!
  count 127 + 128 / 128 * to gx
  ctx GX-OFF-GROUP + @ pipe gx-handles gx-offsets 3 gx-params 16
  gx 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r ctx gx-abort r> throw
  then
  1 ctx GX-OFF-DISPATCHES + +! ;

Variable gxq-ctx  Variable gxq-pipe  Variable gxq-gx  Variable gxq-gy  Variable gxq-tx
Variable gxq-wb   Variable gxq-woff  Variable gxq-is  Variable gxq-os
Variable gxq-b    Variable gxq-m     Variable gxq-k

\ Encode Q8_0 linear projection using borrowed zero-copy weight `(wbuf, woff)`
\ and GPU-resident arena slots `in-slot` (Q8_0) -> `out-slot` (F32).
\   Data stack:  ( ctx pipe gx gy tx wbuf woff in-slot out-slot B M K -- )
\   FP stack:    ( -- )
: gx-rec-q8-proj ( ctx pipe gx gy tx wbuf woff is os B M K -- )
  gxq-k ! gxq-m ! gxq-b ! gxq-os ! gxq-is ! gxq-woff ! gxq-wb !
  gxq-tx ! gxq-gy ! gxq-gx ! gxq-pipe ! gxq-ctx !
  gxq-b @ 0= gxq-m @ 0= or if exit then
  gxq-ctx @ gxq-is @ gx-bit gxq-os @ gx-bit gx-hazard-check
  gxq-ctx @ GX-OP-Q8-PROJ gxq-is @ gx-bit gxq-os @ gx-bit
  TIER-METAL-FUSED2-EXP gxq-b @ gxq-m @ gxq-k @ gx-log-op
  gxq-wb @                          gx-handles 0 cells + !
  gxq-ctx @ gxq-is @ gx-slot-buf    gx-handles 1 cells + !
  gxq-ctx @ gxq-os @ gx-slot-buf    gx-handles 2 cells + !
  gxq-woff @                        gx-offsets 0 cells + !
  0                                 gx-offsets 1 cells + !
  0                                 gx-offsets 2 cells + !
  gx-params 16 0 fill
  gxq-b @ gx-params l!  gxq-m @ gx-params 4 + l!  gxq-k @ gx-params 8 + l!
  gxq-ctx @ GX-OFF-GROUP + @ gxq-pipe @ gx-handles gx-offsets 3 gx-params 16
  gxq-gx @ gxq-gy @ 1 gxq-tx @ 1 1 ['] metal-group-encode catch ?dup if
    >r gxq-ctx @ gx-abort r> throw
  then
  1 gxq-ctx @ GX-OFF-DISPATCHES + +! ;

\ Commit the open command-buffer sequence on `ctx` without blocking.
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-commit ( ctx -- )
  { ctx }
  ctx GX-OFF-STATE + @ GX-OPEN <> if
    s" gx: commit called when group is not open" exception throw
  then
  ctx GX-OFF-GROUP + @ ['] metal-group-commit catch ?dup if
    >r drop ctx gx-abort r> throw
  then
  GX-COMMITTED ctx GX-OFF-STATE + ! ;

\ Commit (if open) and wait for GPU completion, releasing the group handle.
\ Leaves all arena slot contents intact and GPU/CPU coherent (shared storage).
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-sync ( ctx -- )
  { ctx }
  ctx GX-OFF-STATE + @ GX-IDLE = if exit then
  ctx GX-OFF-STATE + @ GX-OPEN = if ctx gx-commit then
  ctx GX-OFF-GROUP + @ ['] metal-group-wait catch ?dup if
    >r drop ctx gx-abort r> throw
  then
  ctx GX-OFF-GROUP + @ metal-group-release
  0 ctx GX-OFF-GROUP + !
  GX-IDLE ctx GX-OFF-STATE + !
  0 ctx GX-OFF-DIRTY-R + !
  0 ctx GX-OFF-DIRTY-W + !
  0 ctx GX-OFF-OP-CNT + ! ;

\ --- Targeted observation & intervention helpers (per context) --------------
\   `blk = -1` or `pos = -1` matches any block / position.
: gx-obs-enable ( ctx blk pos -- )
  { ctx blk pos }
  blk ctx GX-OFF-OBS-BLK + !
  pos ctx GX-OFF-OBS-POS + !
  1 ctx GX-OFF-OBS-ON + ! ;

: gx-obs-disable ( ctx -- )
  0 swap GX-OFF-OBS-ON + ! ;

: gx-obs-capture ( ctx slot count -- )
  { ctx slot count | bytes buf }
  count 4 * to bytes
  ctx GX-OFF-OBS-CAP + @ bytes < if
    ctx GX-OFF-OBS-BUF + @ ?dup if free drop then
    bytes allocate throw to buf
    buf ctx GX-OFF-OBS-BUF + !
    bytes ctx GX-OFF-OBS-CAP + !
  then
  ctx slot ctx GX-OFF-OBS-BUF + @ bytes gx-download-slot
  count ctx GX-OFF-OBS-LEN + ! ;

: gx-obs-count ( ctx -- n ) GX-OFF-OBS-LEN + @ ;

: gx-obs@ ( ctx elem -- ) ( F: -- r )
  { ctx elem | buf }
  ctx GX-OFF-OBS-BUF + @ to buf
  buf 0= if s" gx: no captured activation" exception throw then
  elem 0< elem ctx GX-OFF-OBS-LEN + @ >= or if
    s" gx: obs element out of range" exception throw
  then
  buf elem 4 * + sf@ ;

: gx-int-set ( ctx blk pos elem op -- ) ( F: val -- )
  { ctx blk pos elem op }
  ctx GX-OFF-INT-VAL + f!
  blk  ctx GX-OFF-INT-BLK + !
  pos  ctx GX-OFF-INT-POS + !
  elem ctx GX-OFF-INT-ELEM + !
  op   ctx GX-OFF-INT-OP + !
  1    ctx GX-OFF-INT-ON + !
  1    ctx GX-OFF-INT-GEN + +! ;

: gx-int-clear ( ctx -- )
  { ctx }
  0 ctx GX-OFF-INT-ON + !
  1 ctx GX-OFF-INT-GEN + +! ;

: gx-int-gen ( ctx -- u ) GX-OFF-INT-GEN + @ ;

: gx-target-matches? ( ctx-blk ctx-pos blk pos -- flag )
  { cb cp b p }
  cb -1 = cb b = or
  cp -1 = cp p = or and ;

: gx-obs-matches? ( ctx blk pos -- flag )
  { ctx b p }
  ctx GX-OFF-OBS-ON + @ 0= if false exit then
  ctx GX-OFF-OBS-BLK + @ ctx GX-OFF-OBS-POS + @ b p gx-target-matches? ;

: gx-int-matches? ( ctx blk pos -- flag )
  { ctx b p }
  ctx GX-OFF-INT-ON + @ 0= if false exit then
  ctx GX-OFF-INT-BLK + @ ctx GX-OFF-INT-POS + @ b p gx-target-matches? ;

\ Apply targeted intervention directly to host buffer `buf` (count F32 elements).
\   Data stack:  ( ctx buf count -- )
\   FP stack:    ( -- )
: gx-apply-int ( ctx buf count -- )
  { ctx buf count | elem ptr }
  ctx GX-OFF-INT-ELEM + @ to elem
  elem 0< elem count >= or if exit then
  buf elem 4 * + to ptr
  ctx GX-OFF-INT-VAL + f@
  ctx GX-OFF-INT-OP + @
  dup GX-ACT-MUL = if drop ptr sf@ f* ptr sf! exit then
  dup GX-ACT-ADD = if drop ptr sf@ f+ ptr sf! exit then
  GX-ACT-SET = if ptr sf! else fdrop then ;

[THEN]
