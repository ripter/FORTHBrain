\ R003.F.4C — Forth-Controlled GPU Execution Graph (`gx-ctx`) with
\ GPU-resident residuals, strict RMSNorm, inter-block layer connections,
\ per-context persistent Conv1D history + Gated DeltaNet recurrent state,
\ and multi-tap activation observation/intervention.
\
\ Architecture:
\   Tier 1 (borrowed immutable): MTLDevice, pipeline handles, zero-copy mmap weights.
\   Tier 2 (owned per context):  MTLCommandQueue, command group handle, 25 lazily-grown
\                                GPU-resident intermediate arena slots, persistent
\                                Conv1D history + DeltaNet state MTLBuffers with explicit
\                                CPU/GPU ownership state machine, RAW/WAR/WAW hazard
\                                tracker, op descriptor sequence, deferred stream state,
\                                counters, and targeted multi-tap obs/int state.
\
\ No global mutable arena, recurrent state, or command-recording state is added.

s" gx-ctx-create" find-name 0= [IF]

\ Arena slot indices (25 slots total; hazard bits 0..24)
 0 constant GX-SLOT-IN-F32
 1 constant GX-SLOT-IN-Q8
 2 constant GX-SLOT-UP
 3 constant GX-SLOT-GATE
 4 constant GX-SLOT-SWIGLU
 5 constant GX-SLOT-SWIGLU-Q8
 6 constant GX-SLOT-OUT
 7 constant GX-SLOT-X          \ GPU-resident residual stream x_l [B, d]
 8 constant GX-SLOT-RES        \ GPU-resident post-attn residual res_l [B, d]
 9 constant GX-SLOT-NORM       \ GPU-resident attn_norm / output_norm [B, d]
10 constant GX-SLOT-GATED      \ gated attention/DeltaNet output [B, K_out]
11 constant GX-SLOT-PRE0       \ pre-proj output 0 (attn_qkv / attn_q)
12 constant GX-SLOT-PRE1       \ pre-proj output 1 (attn_gate / attn_k)
13 constant GX-SLOT-PRE2       \ pre-proj output 2 (ssm_beta / attn_v)
14 constant GX-SLOT-PRE3       \ pre-proj output 3 (ssm_alpha)
15 constant GX-SLOT-LOGITS     \ final vocabulary logits [1, vocab]
16 constant GX-SLOT-CONV       \ Conv1D+SiLU output [B, conv_dim]
17 constant GX-SLOT-CONV-NH    \ staged new Conv1D history [conv_dim, nh]
18 constant GX-SLOT-QK         \ L2-normalized Q|K [B, 2*key_dim]
19 constant GX-SLOT-BETA       \ sigmoid(beta) [B, n_v] F32
20 constant GX-SLOT-G          \ softplus(alpha+dtb)*a [B, n_v] F32
21 constant GX-SLOT-DECAY      \ exp(g) [B, n_v] F64 bits (u64)
22 constant GX-SLOT-SSM-ATTN   \ DeltaNet output [B, value_dim] F32
23 constant GX-SLOT-SSM-NORM   \ ssm_norm(attn) [B, value_dim] F32
24 constant GX-SLOT-RMS-FLAGS  \ per-row Stage-3 fallback flags (256 B)
25 constant GX-MAX-SLOTS

\ Persistent recurrent-state hazard bits (outside arena slot range 0..24)
25 constant GX-BIT-REC-CONV-IDX
26 constant GX-BIT-REC-STATE-IDX

\ Persistent recurrent-state ownership states
0 constant GX-REC-INVALID
1 constant GX-REC-CPU
2 constant GX-REC-GPU
3 constant GX-REC-BOTH-CLEAN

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
 6 constant GX-OP-VEC-ADD
 7 constant GX-OP-RMSNORM
 8 constant GX-OP-SSM-SIGMOID
 9 constant GX-OP-SSM-GATE
10 constant GX-OP-SSM-CONV
11 constant GX-OP-SSM-COMMIT-HIST
12 constant GX-OP-SSM-L2
13 constant GX-OP-SSM-DELTA
14 constant GX-OP-SSM-NORM
15 constant GX-OP-RMSNORM-S3
16 constant GX-OP-SSM-DECAY-FROM-G

\ Observation / intervention tap points
 0 constant GX-TAP-SWIGLU       \ FFN SwiGLU activation [B, ff] (R003.F.4A default)
 1 constant GX-TAP-PRE-RES1     \ attn_output / ssm_out before residual_add_1 [B, d]
 2 constant GX-TAP-POST-RES1    \ res = inp + out_proj after residual_add_1 [B, d]
 3 constant GX-TAP-POST-NORM    \ post_attention_norm(res) [B, d]
 4 constant GX-TAP-PRE-RES2     \ ffn_down before residual_add_2 [B, d]
 5 constant GX-TAP-POST-RES2    \ out = res + ffn_down after residual_add_2 [B, d]
 6 constant GX-TAP-ATTN-NORM    \ attn_norm(x) [B, d]
 7 constant GX-TAP-OUTPUT-NORM  \ output_norm(x) [1, d]
 8 constant GX-TAP-PRE-CONV     \ attn_qkv before Conv1D [B, conv_dim]
 9 constant GX-TAP-POST-CONV    \ Conv1D+SiLU output (and legacy q35r-conv-hook) [B, conv_dim]
10 constant GX-TAP-SSM-BETA     \ sigmoid(beta) [B, n_v]
11 constant GX-TAP-SSM-G        \ softplus(alpha+dtb)*a [B, n_v]
12 constant GX-TAP-SSM-QK       \ L2-normalized Q|K [B, 2*key_dim]
13 constant GX-TAP-SSM-ATTN     \ DeltaNet output [B, value_dim]
14 constant GX-TAP-SSM-NORM     \ ssm_norm(attn) [B, value_dim]
15 constant GX-TAP-SSM-GATED    \ silu(z)*ssm_norm [B, value_dim]

\ Intervention ops (matching src/act-probe.fs)
0 constant GX-ACT-MUL
1 constant GX-ACT-ADD
2 constant GX-ACT-SET

256 constant GX-MAX-OPS
8   constant GX-OP-CELLS

\ gx-ctx struct field offsets (in cells, 64-bit)
 0 cells constant GX-OFF-DEV             \ borrowed MTLDevice
 1 cells constant GX-OFF-QUEUE           \ owned MTLCommandQueue
 2 cells constant GX-OFF-GROUP           \ owned active fbm_group_t handle (or 0)
 3 cells constant GX-OFF-STATE           \ GX-IDLE | GX-OPEN | GX-COMMITTED
 4 cells constant GX-OFF-DIRTY-R         \ bitmask of slots/rec read since last barrier
 5 cells constant GX-OFF-DIRTY-W         \ bitmask of slots/rec written since last barrier
 6 cells constant GX-OFF-OP-CNT          \ number of recorded ops in current sequence
 7 cells constant GX-OFF-CHAINS          \ cumulative chains executed
 8 cells constant GX-OFF-DISPATCHES      \ cumulative dispatches encoded
 9 cells constant GX-OFF-BARRIERS        \ cumulative memory barriers emitted
10 cells constant GX-OFF-SAVED-WAITS     \ cumulative host waits saved vs incumbent
11 cells constant GX-OFF-SYNC-SPLITS     \ cumulative selective mid-chain sync splits
12 cells constant GX-OFF-UPLOADS         \ cumulative arena upload bytes
13 cells constant GX-OFF-DOWNLOADS       \ cumulative arena download bytes
14 cells constant GX-OFF-OBS-ON          \ 0 | 1
15 cells constant GX-OFF-OBS-BLK         \ target block (-1 = any)
16 cells constant GX-OFF-OBS-POS         \ target pos (-1 = any)
17 cells constant GX-OFF-OBS-BUF         \ host FP32 buffer for captured activation
18 cells constant GX-OFF-OBS-CAP         \ capacity of obs host buffer (bytes)
19 cells constant GX-OFF-OBS-LEN         \ last captured element count
20 cells constant GX-OFF-INT-ON          \ 0 | 1
21 cells constant GX-OFF-INT-BLK         \ target block (-1 = any)
22 cells constant GX-OFF-INT-POS         \ target pos (-1 = any)
23 cells constant GX-OFF-INT-ELEM        \ target element index
24 cells constant GX-OFF-INT-OP          \ GX-ACT-MUL | ADD | SET
25 cells constant GX-OFF-INT-GEN         \ monotonic counter bumped on any int mutation
26 cells constant GX-OFF-INT-VAL         \ IEEE binary64 value (1 float/cell)
27 cells constant GX-OFF-OBS-TAP         \ target observation tap (GX-TAP-*)
28 cells constant GX-OFF-INT-TAP         \ target intervention tap (GX-TAP-*)
29 cells constant GX-OFF-X-VALID         \ 0 | 1: GX-SLOT-X mirrors current residual stream
30 cells constant GX-OFF-X-HOST          \ host pointer corresponding to GX-SLOT-X
31 cells constant GX-OFF-X-B             \ batch B in GX-SLOT-X
32 cells constant GX-OFF-X-D             \ width d in GX-SLOT-X
33 cells constant GX-OFF-DEFERRED        \ 0 | 1: open command buffer spans layer/head boundary
34 cells constant GX-OFF-FINAL-NORM      \ 0 | 1: output_norm encoded into GX-SLOT-NORM
35 cells constant GX-OFF-FINAL-DST       \ host destination for GX-SLOT-NORM (q35m-x)
\ --- R003.F.4C per-context persistent Conv1D & DeltaNet state ownership ---
36 cells constant GX-OFF-REC-CONV-BUF    \ owned MTLBuffer for [nlin, cdim, nh] F32
37 cells constant GX-OFF-REC-CONV-CAP    \ bytes allocated for REC-CONV-BUF
38 cells constant GX-OFF-REC-STATE-BUF   \ owned MTLBuffer for [nlin, nv, sk, sk] F32
39 cells constant GX-OFF-REC-STATE-CAP   \ bytes allocated for REC-STATE-BUF
40 cells constant GX-OFF-REC-NLAYER      \ number of linear layers owned
41 cells constant GX-OFF-REC-CDIM        \ conv_dim
42 cells constant GX-OFF-REC-NH          \ conv kernel - 1
43 cells constant GX-OFF-REC-NV          \ n_v (dt_rank)
44 cells constant GX-OFF-REC-NK          \ n_k (group_count)
45 cells constant GX-OFF-REC-SK          \ s_k (state_size)
46 cells constant GX-OFF-REC-OWNER       \ GX-REC-INVALID | CPU | GPU | BOTH-CLEAN
47 cells constant GX-OFF-REC-VALID       \ 0 | 1
48 cells constant GX-OFF-PRE-OPEN        \ 0 | 1: open cmd buf carrying PRE0..3 -> linear-core
49 cells constant GX-OFF-GATED-OPEN      \ 0 | 1: open cmd buf carrying GATED -> layer-post
50 cells constant GX-OFF-REC-UPLOADS     \ cumulative recurrent-state upload bytes
51 cells constant GX-OFF-REC-DOWNLOADS   \ cumulative recurrent-state download bytes
52 cells constant GX-OFF-CONV-UPLOADS    \ cumulative conv-history upload bytes
53 cells constant GX-OFF-CONV-DOWNLOADS  \ cumulative conv-history download bytes
54 cells constant GX-OFF-SLOTS           \ GX-MAX-SLOTS MTLBuffer handles
54 GX-MAX-SLOTS + cells constant GX-OFF-SCAPS   \ GX-MAX-SLOTS capacities (bytes)
54 GX-MAX-SLOTS 2 * + cells constant GX-OFF-OPS \ GX-MAX-OPS * GX-OP-CELLS cells
GX-OFF-OPS GX-MAX-OPS GX-OP-CELLS * cells + constant GX-OFF-PRE-BLK
GX-OFF-PRE-BLK 1 cells + constant GX-OFF-PRE-POS
GX-OFF-PRE-POS 1 cells + constant GX-OFF-PRE-B
GX-OFF-PRE-B 1 cells + constant GX-OFF-GATED-BLK
GX-OFF-GATED-BLK 1 cells + constant GX-OFF-GATED-POS
GX-OFF-GATED-POS 1 cells + constant GX-OFF-GATED-B
GX-OFF-GATED-B 1 cells + constant /GX-CTX

: gx-align256 ( n -- n' ) 255 + -256 and ;
: gx-bit ( slot -- mask ) 1 swap lshift ;

: gx-slot-addr ( ctx slot -- addr ) cells swap GX-OFF-SLOTS + + ;
: gx-scap-addr ( ctx slot -- addr ) cells swap GX-OFF-SCAPS + + ;
: gx-slot-buf  ( ctx slot -- buf )  gx-slot-addr @ ;
: gx-slot-cap  ( ctx slot -- cap )  gx-scap-addr @ ;

\ Validate slot index and non-null backing buffer before encoding.
\   Data stack:  ( ctx slot -- )
\   FP stack:    ( -- )
: gx-check-slot ( ctx slot -- )
  { ctx slot }
  ctx 0= if s" gx: null context" exception throw then
  slot 0< slot GX-MAX-SLOTS >= or if
    s" gx: invalid arena slot index" exception throw
  then
  ctx slot gx-slot-buf 0= if
    s" gx: unallocated arena slot reference" exception throw
  then ;

\ Reject partial overlapping byte ranges (src != dst with overlap) for host aliasing safety.
\ Exact aliasing (src == dst) is permitted for elementwise/RMSNorm kernels.
\   Data stack:  ( src dst nbytes -- )
\   FP stack:    ( -- )
: gx-check-no-partial-overlap ( src dst nbytes -- )
  { src dst nb }
  nb 0<= if exit then
  src dst = if exit then
  src nb + dst u> dst nb + src u> and if
    s" gx: unsafe partial overlapping buffer aliasing" exception throw
  then ;

\ Temporary small parameter/handle scratch (used synchronously during encode only).
Create gx-handles 8 cells allot
Create gx-offsets 8 cells allot
Create gx-params  64 allot
Create gx-eps-buf 8 allot

\ Clear deferred cross-layer tracking state on `ctx`.
: gx-clear-stream-state ( ctx -- )
  { ctx }
  0 ctx GX-OFF-X-VALID + !
  0 ctx GX-OFF-X-HOST + !
  0 ctx GX-OFF-X-B + !
  0 ctx GX-OFF-X-D + !
  0 ctx GX-OFF-DEFERRED + !
  0 ctx GX-OFF-PRE-OPEN + !
  0 ctx GX-OFF-GATED-OPEN + !
  0 ctx GX-OFF-PRE-BLK + !
  -1 ctx GX-OFF-PRE-POS + !
  0 ctx GX-OFF-PRE-B + !
  0 ctx GX-OFF-GATED-BLK + !
  -1 ctx GX-OFF-GATED-POS + !
  0 ctx GX-OFF-GATED-B + !
  0 ctx GX-OFF-FINAL-NORM + !
  0 ctx GX-OFF-FINAL-DST + ! ;

\ Mark persistent GPU recurrent/conv state invalid on `ctx`.
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-rec-invalidate ( ctx -- )
  dup 0= if drop exit then
  { ctx }
  GX-REC-INVALID ctx GX-OFF-REC-OWNER + !
  0 ctx GX-OFF-REC-VALID + ! ;

\ Release persistent GPU Conv1D and DeltaNet MTLBuffers owned by `ctx`.
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-rec-mark-cpu ( ctx -- )
  dup 0= if drop exit then
  { ctx }
  GX-REC-CPU ctx GX-OFF-REC-OWNER + ! ;
: gx-rec-owner ( ctx -- n )
  dup 0= if drop GX-REC-INVALID exit then
  GX-OFF-REC-OWNER + @ ;
Variable gx-fault-rec-alloc 0 gx-fault-rec-alloc !

: gx-rec-destroy ( ctx -- )
  dup 0= if drop exit then
  { ctx }
  ctx GX-OFF-REC-CONV-BUF + @ ?dup if
    fbm-buffer-release
    0 ctx GX-OFF-REC-CONV-BUF + !
    0 ctx GX-OFF-REC-CONV-CAP + !
  then
  ctx GX-OFF-REC-STATE-BUF + @ ?dup if
    fbm-buffer-release
    0 ctx GX-OFF-REC-STATE-BUF + !
    0 ctx GX-OFF-REC-STATE-CAP + !
  then
  0 ctx GX-OFF-REC-NLAYER + !
  0 ctx GX-OFF-REC-CDIM + !
  0 ctx GX-OFF-REC-NH + !
  0 ctx GX-OFF-REC-NV + !
  0 ctx GX-OFF-REC-NK + !
  0 ctx GX-OFF-REC-SK + !
  ctx gx-rec-invalidate ;

\ Byte sizes of persistent Conv1D history and DeltaNet state owned by `ctx`.
\   Data stack:  ( ctx -- conv-bytes state-bytes )
\   FP stack:    ( -- )
: gx-rec-conv-layer-bytes ( ctx -- n )
  { ctx } ctx GX-OFF-REC-CDIM + @ ctx GX-OFF-REC-NH + @ * 4 * ;
: gx-rec-state-layer-bytes ( ctx -- n )
  { ctx } ctx GX-OFF-REC-NV + @ ctx GX-OFF-REC-SK + @ dup * * 4 * ;
: gx-rec-conv-total-bytes ( ctx -- n )
  { ctx } ctx GX-OFF-REC-NLAYER + @ ctx gx-rec-conv-layer-bytes * ;
: gx-rec-state-total-bytes ( ctx -- n )
  { ctx } ctx GX-OFF-REC-NLAYER + @ ctx gx-rec-state-layer-bytes * ;
: gx-rec-bytes ( ctx -- total-bytes )
  dup 0= if drop 0 exit then
  dup GX-OFF-REC-CONV-CAP + @ swap GX-OFF-REC-STATE-CAP + @ + ;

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
  GX-REC-INVALID ctx GX-OFF-REC-OWNER + !
  -1 ctx GX-OFF-OBS-BLK + !
  -1 ctx GX-OFF-OBS-POS + !
  -1 ctx GX-OFF-INT-BLK + !
  -1 ctx GX-OFF-INT-POS + !
  GX-TAP-SWIGLU ctx GX-OFF-OBS-TAP + !
  GX-TAP-SWIGLU ctx GX-OFF-INT-TAP + !
  ctx ;

\ Return true iff `ctx` has no open, committed, or deferred GPU group.
\   Data stack:  ( ctx -- flag )
\   FP stack:    ( -- )
: gx-ctx-quiescent? ( ctx -- flag )
  dup 0= if drop true exit then
  dup GX-OFF-STATE + @ GX-IDLE =
  over GX-OFF-GROUP + @ 0= and
  over GX-OFF-DEFERRED + @ 0= and
  over GX-OFF-PRE-OPEN + @ 0= and
  over GX-OFF-GATED-OPEN + @ 0= and
  swap GX-OFF-FINAL-NORM + @ 0= and ;

\ Abort and drain any open/committed GPU group owned by `ctx`.
\ If persistent GPU recurrent/conv state was potentially written by the aborted
\ command buffer, marks recurrent state INVALID so partial state is never reused.
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-abort ( ctx -- )
  dup 0= if drop exit then
  { ctx | rec-dirty? }
  ctx GX-OFF-DIRTY-W + @
  GX-BIT-REC-CONV-IDX gx-bit GX-BIT-REC-STATE-IDX gx-bit or and 0<> to rec-dirty?
  ctx GX-OFF-GROUP + @ ?dup if
    metal-group-release
    0 ctx GX-OFF-GROUP + !
  then
  rec-dirty? if ctx gx-rec-invalidate then
  GX-IDLE ctx GX-OFF-STATE + !
  0 ctx GX-OFF-DIRTY-R + !
  0 ctx GX-OFF-DIRTY-W + !
  0 ctx GX-OFF-OP-CNT + !
  ctx gx-clear-stream-state ;

\ Destroy `ctx`, draining pending GPU work before releasing all owned arena
\ buffers, persistent recurrent buffers, host observation buffer, and queue.
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-ctx-destroy ( ctx -- )
  dup 0= if drop exit then
  { ctx }
  ctx gx-abort
  ctx gx-rec-destroy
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

\ Total currently allocated GPU arena bytes owned by `ctx` (excludes persistent rec state).
\   Data stack:  ( ctx -- bytes )
\   FP stack:    ( -- )
: gx-arena-bytes ( ctx -- bytes )
  dup 0= if drop 0 exit then
  { ctx | tot }
  0 to tot
  GX-MAX-SLOTS 0 ?do
    ctx i gx-slot-cap tot + to tot
  loop
  tot ;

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
  0 ctx GX-OFF-DOWNLOADS + !
  0 ctx GX-OFF-REC-UPLOADS + !
  0 ctx GX-OFF-REC-DOWNLOADS + !
  0 ctx GX-OFF-CONV-UPLOADS + !
  0 ctx GX-OFF-CONV-DOWNLOADS + ! ;

\ Allocate or validate per-context persistent Conv1D & DeltaNet state buffers.
\ Requires `ctx` to be GX-IDLE. On dimension change or fresh allocation, marks
\ recurrent state INVALID until explicitly zeroed or uploaded from CPU.
\   Data stack:  ( ctx nlin cdim nh nv nk sk -- )
\   FP stack:    ( -- )
: gx-rec-ensure ( ctx nlin cdim nh nv nk sk -- )
  { ctx nlin cdim nh nv nk sk | cb sb cbuf sbuf }
  ctx 0= if s" gx: null context" exception throw then
  nlin 0<= cdim 0<= or nh 0< or nv 0<= or nk 0<= or sk 0<= or if
    s" gx: invalid recurrent state dimensions" exception throw
  then
  nv nk mod 0<> if
    s" gx: n_v must be a multiple of n_k" exception throw
  then
  ctx GX-OFF-REC-NLAYER + @ nlin =
  ctx GX-OFF-REC-CDIM + @ cdim = and
  ctx GX-OFF-REC-NH + @ nh = and
  ctx GX-OFF-REC-NV + @ nv = and
  ctx GX-OFF-REC-NK + @ nk = and
  ctx GX-OFF-REC-SK + @ sk = and
  ctx GX-OFF-REC-STATE-BUF + @ 0<> and
  nh 0= ctx GX-OFF-REC-CONV-BUF + @ 0<> or and if exit then
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    s" gx: cannot resize recurrent state while group is open or committed" exception throw
  then
  nlin cdim * nh * 4 * 4096 max gx-align256 to cb
  nlin nv * sk * sk * 4 * 4096 max gx-align256 to sb
  0 to cbuf  0 to sbuf
  ctx gx-rec-destroy
  nh 0> if
    ctx GX-OFF-DEV + @ cb ['] metal-buffer catch ?dup if
      >r 2drop ctx gx-rec-invalidate r> throw
    then to cbuf
  then
  gx-fault-rec-alloc @ 0<> if
    cbuf ?dup if fbm-buffer-release then
    ctx gx-rec-invalidate
    s" gx: injected recurrent state allocation failure" exception throw
  then
  ctx GX-OFF-DEV + @ sb ['] metal-buffer catch ?dup if
    >r 2drop cbuf ?dup if fbm-buffer-release then ctx gx-rec-invalidate r> throw
  then to sbuf
  cbuf ctx GX-OFF-REC-CONV-BUF + !
  cbuf if cb else 0 then ctx GX-OFF-REC-CONV-CAP + !
  sbuf ctx GX-OFF-REC-STATE-BUF + !
  sb   ctx GX-OFF-REC-STATE-CAP + !
  nlin ctx GX-OFF-REC-NLAYER + !
  cdim ctx GX-OFF-REC-CDIM + !
  nh   ctx GX-OFF-REC-NH + !
  nv   ctx GX-OFF-REC-NV + !
  nk   ctx GX-OFF-REC-NK + !
  sk   ctx GX-OFF-REC-SK + !
  ctx gx-rec-invalidate ;

\ Zero-initialize GPU persistent Conv1D & DeltaNet state buffers while GX-IDLE.
\ Sets ownership to GX-REC-BOTH-CLEAN (assumes caller also zeroes CPU buffers).
\   Data stack:  ( ctx -- )
\   FP stack:    ( -- )
: gx-rec-zero ( ctx -- )
  dup 0= if drop exit then
  { ctx | cb sb }
  ctx GX-OFF-REC-STATE-BUF + @ 0= if exit then
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    ctx gx-abort
    s" gx: cannot zero recurrent state while group is open or committed" exception throw
  then
  ctx gx-rec-conv-total-bytes to cb
  ctx gx-rec-state-total-bytes to sb
  ctx GX-OFF-REC-CONV-BUF + @ ?dup if
    cb 0> if fbm-buffer-contents cb 0 fill else drop then
  then
  ctx GX-OFF-REC-STATE-BUF + @ fbm-buffer-contents sb 0 fill
  GX-REC-BOTH-CLEAN ctx GX-OFF-REC-OWNER + !
  1 ctx GX-OFF-REC-VALID + ! ;

\ Upload full persistent Conv1D & DeltaNet state from CPU host buffers to GPU.
\   Data stack:  ( ctx conv-host rec-host -- )
\   FP stack:    ( -- )
: gx-rec-upload-from-cpu ( ctx conv-host rec-host -- )
  { ctx ch rh | cb sb }
  ctx 0= if s" gx: null context" exception throw then
  ctx GX-OFF-REC-STATE-BUF + @ 0= if
    s" gx: recurrent state buffers not allocated" exception throw
  then
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    s" gx: cannot upload recurrent state while group is open or committed" exception throw
  then
  ctx gx-rec-conv-total-bytes to cb
  ctx gx-rec-state-total-bytes to sb
  cb 0> ctx GX-OFF-REC-CONV-BUF + @ 0<> and if
    ch ctx GX-OFF-REC-CONV-BUF + @ fbm-buffer-contents cb move
    cb ctx GX-OFF-CONV-UPLOADS + +!
  then
  sb 0> if
    rh ctx GX-OFF-REC-STATE-BUF + @ fbm-buffer-contents sb move
    sb ctx GX-OFF-REC-UPLOADS + +!
  then
  GX-REC-BOTH-CLEAN ctx GX-OFF-REC-OWNER + !
  1 ctx GX-OFF-REC-VALID + ! ;

\ Commit (if open) and wait for GPU completion, releasing the group handle.
\ Leaves all arena slot contents and persistent state intact & coherent.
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

\ Download persistent Conv1D & DeltaNet state from GPU to CPU host buffers
\ when GPU holds newer state (owner == GX-REC-GPU). Syncs first if not idle.
\ No-ops if any argument is null or the state buffers are missing.
\   Data stack:  ( ctx conv-host rec-host -- )
\   FP stack:    ( -- )
\   Repaired 2026-12-22 (r003f4c1): the recovered version checked the
\   arguments with `dup 0=` AFTER `{ ... }` had already consumed them, so it
\   read/poped an empty data stack (dropping three phantom cells per call and
\   exiting without copying). Argument null checks now use the bound locals.
: gx-rec-download-to-cpu ( ctx conv-host rec-host -- )
  { ctx ch rh | cb sb }
  ctx 0= ch 0= or rh 0= or if exit then
  ctx GX-OFF-REC-STATE-BUF + @ 0= if exit then
  ctx GX-OFF-STATE + @ GX-IDLE <> if ctx gx-sync then
  ctx GX-OFF-REC-OWNER + @ GX-REC-GPU <> if exit then
  ctx gx-rec-conv-total-bytes to cb
  ctx gx-rec-state-total-bytes to sb
  cb 0> ctx GX-OFF-REC-CONV-BUF + @ 0<> and if
    ctx GX-OFF-REC-CONV-BUF + @ fbm-buffer-contents ch cb move
    cb ctx GX-OFF-CONV-DOWNLOADS + +!
  then
  sb 0> if
    ctx GX-OFF-REC-STATE-BUF + @ fbm-buffer-contents rh sb move
    sb ctx GX-OFF-REC-DOWNLOADS + +!
  then
  GX-REC-BOTH-CLEAN ctx GX-OFF-REC-OWNER + ! ;

\ Lazily ensure arena slot buffer can hold at least `bytes` (256B-aligned, min 4096B).
\ Must NOT resize a slot while a command buffer is open or committed!
\   Data stack:  ( ctx slot bytes -- )
\   FP stack:    ( -- )
: gx-ensure-slot ( ctx slot bytes -- )
  { ctx slot bytes | need fresh }
  slot 0< slot GX-MAX-SLOTS >= or if
    s" gx: invalid arena slot index" exception throw
  then
  bytes 4096 max gx-align256 to need
  ctx slot gx-scap-addr @ need >= if exit then
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    s" gx: cannot resize arena slot while group is open or committed" exception throw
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

\ Check RAW/WAR/WAW hazards against pending slot/rec masks; emit buffer-scope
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

\ Upload host bytes into GPU-resident arena slot (only when context is idle or slot unused).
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
  ctx slot gx-check-slot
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
: gx-rec-quant-q8 ( ctx pipe src-slot dst-slot count -- )
  { ctx pipe ss ds count | nblk tgs gx }
  count 0<= if exit then
  ctx ss gx-check-slot  ctx ds gx-check-slot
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
: gx-rec-silu-mul ( ctx pipe gate-slot up-slot dst-slot count -- )
  { ctx pipe gs us ds count | gx }
  count 0<= if exit then
  ctx gs gx-check-slot  ctx us gx-check-slot  ctx ds gx-check-slot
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

\ Encode exact strict residual addition: a-slot + b-slot -> dst-slot, `count` F32 elements.
: gx-rec-vec-add ( ctx pipe as bs ds count -- )
  { ctx pipe sa sb sd count | gx }
  count 0<= if exit then
  ctx sa gx-check-slot  ctx sb gx-check-slot  ctx sd gx-check-slot
  ctx sa gx-bit sb gx-bit or sd gx-bit gx-hazard-check
  ctx GX-OP-VEC-ADD sa gx-bit sb gx-bit or sd gx-bit TIER-SCALAR 1 count 1 gx-log-op
  ctx sa gx-slot-buf gx-handles 0 cells + !
  ctx sb gx-slot-buf gx-handles 1 cells + !
  ctx sd gx-slot-buf gx-handles 2 cells + !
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

Variable gxr-ctx  Variable gxr-pipe  Variable gxr-pipe2  Variable gxr-sx  Variable gxr-sxoff
Variable gxr-wb   Variable gxr-woff  Variable gxr-sy    Variable gxr-rows Variable gxr-cols

\ Encode strict certified RMSNorm (`rmsnorm_f32_exact`, 256 threads/row).
: gx-rec-rmsnorm ( ctx pipe sx sxoff wbuf woff sy rows cols -- ) ( F: eps -- )
  gxr-cols ! gxr-rows ! gxr-sy ! gxr-woff ! gxr-wb ! gxr-sxoff ! gxr-sx ! gxr-pipe ! gxr-ctx !
  gx-eps-buf df!
  gxr-rows @ 0<= gxr-cols @ 0<= or if exit then
  gxr-ctx @ gxr-sx @ gx-check-slot
  gxr-ctx @ gxr-sy @ gx-check-slot
  gxr-sx @ gxr-sy @ = gxr-sxoff @ 0<> and if
    gxr-ctx @ gx-abort
    s" gx: unsafe nonzero offset in-place rmsnorm aliasing" exception throw
  then
  gxr-ctx @ gxr-sx @ gx-bit gxr-sy @ gx-bit gx-hazard-check
  gxr-ctx @ GX-OP-RMSNORM gxr-sx @ gx-bit gxr-sy @ gx-bit TIER-SCALAR
  gxr-rows @ gxr-cols @ 1 gx-log-op
  gxr-ctx @ gxr-sx @ gx-slot-buf gx-handles 0 cells + !
  gxr-wb @                       gx-handles 1 cells + !
  gxr-ctx @ gxr-sy @ gx-slot-buf gx-handles 2 cells + !
  gxr-sxoff @                    gx-offsets 0 cells + !
  gxr-woff @                     gx-offsets 1 cells + !
  0                              gx-offsets 2 cells + !
  gxr-rows @        gx-params l!
  gxr-cols @        gx-params 4 + l!
  gx-eps-buf l@     gx-params 8 + l!
  gx-eps-buf 4 + l@ gx-params 12 + l!
  gxr-ctx @ GX-OFF-GROUP + @ gxr-pipe @ gx-handles gx-offsets 3 gx-params 16
  gxr-rows @ 256 * 1 1 256 1 1 ['] metal-group-encode catch ?dup if
    >r gxr-ctx @ gx-abort r> throw
  then
  1 gxr-ctx @ GX-OFF-DISPATCHES + +! ;

\ Encode 2-pass strict RMSNorm (fast Stage1+2 writing GX-SLOT-RMS-FLAGS, then Stage3 fallback).
\ Zero host waits!
\   Data stack:  ( ctx pipe-fast pipe-s3 sx sxoff wbuf woff sy rows cols -- )
\   FP stack:    ( eps -- )
: gx-rec-rmsnorm-2pass ( ctx pfast ps3 sx sxoff wbuf woff sy rows cols -- ) ( F: eps -- )
  gxr-cols ! gxr-rows ! gxr-sy ! gxr-woff ! gxr-wb ! gxr-sxoff ! gxr-sx !
  gxr-pipe2 ! gxr-pipe ! gxr-ctx !
  gx-eps-buf df!
  gxr-rows @ 0<= gxr-cols @ 0<= or if exit then
  gxr-ctx @ gxr-sx @ gx-check-slot
  gxr-ctx @ gxr-sy @ gx-check-slot
  gxr-ctx @ GX-SLOT-RMS-FLAGS gx-check-slot
  gxr-sx @ gxr-sy @ = gxr-sxoff @ 0<> and if
    gxr-ctx @ gx-abort
    s" gx: unsafe nonzero offset in-place rmsnorm aliasing" exception throw
  then
  \ Pass 1: Stage 1+2 writing sy and flags
  gxr-ctx @ gxr-sx @ gx-bit gxr-sy @ gx-bit GX-SLOT-RMS-FLAGS gx-bit or gx-hazard-check
  gxr-ctx @ GX-OP-RMSNORM gxr-sx @ gx-bit gxr-sy @ gx-bit GX-SLOT-RMS-FLAGS gx-bit or
  TIER-SCALAR gxr-rows @ gxr-cols @ 1 gx-log-op
  gxr-ctx @ gxr-sx @ gx-slot-buf          gx-handles 0 cells + !
  gxr-wb @                                gx-handles 1 cells + !
  gxr-ctx @ gxr-sy @ gx-slot-buf          gx-handles 2 cells + !
  gxr-ctx @ GX-SLOT-RMS-FLAGS gx-slot-buf gx-handles 3 cells + !
  gxr-sxoff @                             gx-offsets 0 cells + !
  gxr-woff @                              gx-offsets 1 cells + !
  0                                       gx-offsets 2 cells + !
  0                                       gx-offsets 3 cells + !
  gxr-rows @        gx-params l!
  gxr-cols @        gx-params 4 + l!
  gx-eps-buf l@     gx-params 8 + l!
  gx-eps-buf 4 + l@ gx-params 12 + l!
  gxr-ctx @ GX-OFF-GROUP + @ gxr-pipe @ gx-handles gx-offsets 4 gx-params 16
  gxr-rows @ 256 * 1 1 256 1 1 ['] metal-group-encode catch ?dup if
    >r gxr-ctx @ gx-abort r> throw
  then
  1 gxr-ctx @ GX-OFF-DISPATCHES + +!
  \ Pass 2: Stage 3 exact left-to-right fallback (no-op for rows with flag==0)
  gxr-ctx @ gxr-sx @ gx-bit GX-SLOT-RMS-FLAGS gx-bit or gxr-sy @ gx-bit gx-hazard-check
  gxr-ctx @ GX-OP-RMSNORM-S3 gxr-sx @ gx-bit GX-SLOT-RMS-FLAGS gx-bit or gxr-sy @ gx-bit
  TIER-SCALAR gxr-rows @ gxr-cols @ 1 gx-log-op
  gxr-ctx @ GX-OFF-GROUP + @ gxr-pipe2 @ gx-handles gx-offsets 4 gx-params 16
  gxr-rows @ 256 * 1 1 256 1 1 ['] metal-group-encode catch ?dup if
    >r gxr-ctx @ gx-abort r> throw
  then
  1 gxr-ctx @ GX-OFF-DISPATCHES + +! ;

\ Encode per-head strict RMSNorm (`rmsnorm_head_f32_exact`, 4 SIMD groups = 128t/TG, 1 SG/row).
: gx-rec-rmsnorm-head ( ctx pipe sx sxoff wbuf woff sy rows cols -- ) ( F: eps -- )
  gxr-cols ! gxr-rows ! gxr-sy ! gxr-woff ! gxr-wb ! gxr-sxoff ! gxr-sx ! gxr-pipe ! gxr-ctx !
  gx-eps-buf df!
  gxr-rows @ 0<= gxr-cols @ 0<= or if exit then
  gxr-ctx @ gxr-sx @ gx-check-slot
  gxr-ctx @ gxr-sy @ gx-check-slot
  gxr-ctx @ gxr-sx @ gx-bit gxr-sy @ gx-bit gx-hazard-check
  gxr-ctx @ GX-OP-SSM-NORM gxr-sx @ gx-bit gxr-sy @ gx-bit TIER-SCALAR
  gxr-rows @ gxr-cols @ 1 gx-log-op
  gxr-ctx @ gxr-sx @ gx-slot-buf gx-handles 0 cells + !
  gxr-wb @                       gx-handles 1 cells + !
  gxr-ctx @ gxr-sy @ gx-slot-buf gx-handles 2 cells + !
  gxr-sxoff @                    gx-offsets 0 cells + !
  gxr-woff @                     gx-offsets 1 cells + !
  0                              gx-offsets 2 cells + !
  gxr-rows @        gx-params l!
  gxr-cols @        gx-params 4 + l!
  gx-eps-buf l@     gx-params 8 + l!
  gx-eps-buf 4 + l@ gx-params 12 + l!
  gxr-ctx @ GX-OFF-GROUP + @ gxr-pipe @ gx-handles gx-offsets 3 gx-params 16
  gxr-rows @ 3 + 4 / 128 * 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r gxr-ctx @ gx-abort r> throw
  then
  1 gxr-ctx @ GX-OFF-DISPATCHES + +! ;

\ ---------------------------------------------------------------------------
\ R003.F.4C Linear-Attention Command-Buffer Recorders
\ ---------------------------------------------------------------------------

\ Encode exact sigmoid: raw-slot -> out-slot, `count` F32 elements.
: gx-rec-ssm-sigmoid ( ctx pipe raw-slot out-slot count -- )
  { ctx pipe rs os count | gx }
  count 0<= if exit then
  ctx rs gx-check-slot  ctx os gx-check-slot
  ctx rs gx-bit os gx-bit gx-hazard-check
  ctx GX-OP-SSM-SIGMOID rs gx-bit os gx-bit TIER-SCALAR 1 count 1 gx-log-op
  ctx rs gx-slot-buf gx-handles 0 cells + !
  ctx os gx-slot-buf gx-handles 1 cells + !
  0 gx-offsets 0 cells + !
  0 gx-offsets 1 cells + !
  gx-params 16 0 fill  count gx-params l!
  count 127 + 128 / 128 * to gx
  ctx GX-OFF-GROUP + @ pipe gx-handles gx-offsets 2 gx-params 16
  gx 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r ctx gx-abort r> throw
  then
  1 ctx GX-OFF-DISPATCHES + +! ;

\ Encode exact softplus gate + F64 decay:
\   alpha-slot [B, n_v], dtb(wbuf+woff), a(abuf+aoff) -> g-slot [B, n_v], decay-slot [B, n_v] u64.
Variable gxg-ctx Variable gxg-pipe Variable gxg-al Variable gxg-db Variable gxg-do
Variable gxg-ab  Variable gxg-ao   Variable gxg-gs Variable gxg-ds Variable gxg-b Variable gxg-nv

: gx-rec-ssm-gate-decay ( ctx pipe alpha-slot dtb-buf dtb-off a-buf a-off g-slot dec-slot B n-v -- )
  gxg-nv ! gxg-b ! gxg-ds ! gxg-gs ! gxg-ao ! gxg-ab ! gxg-do ! gxg-db ! gxg-al ! gxg-pipe ! gxg-ctx !
  gxg-b @ gxg-nv @ * { tot }
  tot 0<= if exit then
  gxg-ctx @ gxg-al @ gx-check-slot
  gxg-ctx @ gxg-gs @ gx-check-slot
  gxg-ctx @ gxg-ds @ gx-check-slot
  gxg-ctx @ gxg-al @ gx-bit gxg-gs @ gx-bit gxg-ds @ gx-bit or gx-hazard-check
  gxg-ctx @ GX-OP-SSM-GATE gxg-al @ gx-bit gxg-gs @ gx-bit gxg-ds @ gx-bit or
  TIER-SCALAR gxg-b @ gxg-nv @ 1 gx-log-op
  gxg-ctx @ gxg-al @ gx-slot-buf gx-handles 0 cells + !
  gxg-db @                       gx-handles 1 cells + !
  gxg-ab @                       gx-handles 2 cells + !
  gxg-ctx @ gxg-gs @ gx-slot-buf gx-handles 3 cells + !
  gxg-ctx @ gxg-ds @ gx-slot-buf gx-handles 4 cells + !
  0                              gx-offsets 0 cells + !
  gxg-do @                       gx-offsets 1 cells + !
  gxg-ao @                       gx-offsets 2 cells + !
  0                              gx-offsets 3 cells + !
  0                              gx-offsets 4 cells + !
  gx-params 16 0 fill
  gxg-b @  gx-params l!
  gxg-nv @ gx-params 4 + l!
  gxg-ctx @ GX-OFF-GROUP + @ gxg-pipe @ gx-handles gx-offsets 5 gx-params 16
  tot 127 + 128 / 128 * 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r gxg-ctx @ gx-abort r> throw
  then
  1 gxg-ctx @ GX-OFF-DISPATCHES + +! ;

\ Recompute F64 decay = exp((double)g) after a GX-TAP-SSM-G intervention.
: gx-rec-ssm-decay-from-g ( ctx pipe g-slot dec-slot count -- )
  { ctx pipe gs ds count | gx }
  count 0<= if exit then
  ctx gs gx-check-slot  ctx ds gx-check-slot
  ctx gs gx-bit ds gx-bit gx-hazard-check
  ctx GX-OP-SSM-DECAY-FROM-G gs gx-bit ds gx-bit TIER-SCALAR 1 count 1 gx-log-op
  ctx gs gx-slot-buf gx-handles 0 cells + !
  ctx ds gx-slot-buf gx-handles 1 cells + !
  0 gx-offsets 0 cells + !
  0 gx-offsets 1 cells + !
  gx-params 16 0 fill  count gx-params l!
  count 127 + 128 / 128 * to gx
  ctx GX-OFF-GROUP + @ pipe gx-handles gx-offsets 2 gx-params 16
  gx 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r ctx gx-abort r> throw
  then
  1 ctx GX-OFF-DISPATCHES + +! ;

\ Encode batched causal depthwise Conv1D + SiLU (+ staged newhist write for last token):
\   qkv-slot, REC-CONV-BUF+hoff, w(wbuf+woff) -> conv-slot, nh-slot.
Variable gxc-ctx Variable gxc-pipe Variable gxc-qs Variable gxc-hoff
Variable gxc-wb  Variable gxc-woff Variable gxc-cs Variable gxc-nhs
Variable gxc-b   Variable gxc-cd   Variable gxc-k

: gx-rec-ssm-conv1d ( ctx pipe qkv-slot hist-off wbuf woff conv-slot nh-slot B cdim kernel -- )
  gxc-k ! gxc-cd ! gxc-b ! gxc-nhs ! gxc-cs ! gxc-woff ! gxc-wb ! gxc-hoff ! gxc-qs ! gxc-pipe ! gxc-ctx !
  gxc-b @ gxc-cd @ * { tot }
  tot 0<= if exit then
  gxc-ctx @ gxc-qs @ gx-check-slot
  gxc-ctx @ gxc-cs @ gx-check-slot
  gxc-k @ 1 > if gxc-ctx @ gxc-nhs @ gx-check-slot then
  gxc-ctx @ GX-OFF-REC-CONV-BUF + @ 0= gxc-k @ 1 > and if
    gxc-ctx @ gx-abort s" gx: unallocated persistent conv buffer" exception throw
  then
  gxc-ctx @
  gxc-qs @ gx-bit GX-BIT-REC-CONV-IDX gx-bit or
  gxc-cs @ gx-bit gxc-k @ 1 > if gxc-nhs @ gx-bit or then
  gx-hazard-check
  gxc-ctx @ GX-OP-SSM-CONV
  gxc-qs @ gx-bit GX-BIT-REC-CONV-IDX gx-bit or
  gxc-cs @ gx-bit gxc-k @ 1 > if gxc-nhs @ gx-bit or then
  TIER-SCALAR gxc-b @ gxc-cd @ gxc-k @ gx-log-op
  gxc-ctx @ gxc-qs @ gx-slot-buf               gx-handles 0 cells + !
  gxc-ctx @ GX-OFF-REC-CONV-BUF + @ ?dup 0= if
    gxc-ctx @ gxc-qs @ gx-slot-buf
  then                                         gx-handles 1 cells + !
  gxc-wb @                                     gx-handles 2 cells + !
  gxc-ctx @ gxc-cs @ gx-slot-buf               gx-handles 3 cells + !
  gxc-k @ 1 > if gxc-ctx @ gxc-nhs @ gx-slot-buf else gxc-ctx @ gxc-cs @ gx-slot-buf then
                                               gx-handles 4 cells + !
  0                                            gx-offsets 0 cells + !
  gxc-k @ 1 > if gxc-hoff @ else 0 then        gx-offsets 1 cells + !
  gxc-woff @                                   gx-offsets 2 cells + !
  0                                            gx-offsets 3 cells + !
  0                                            gx-offsets 4 cells + !
  gx-params 16 0 fill
  gxc-b @  gx-params l!
  gxc-cd @ gx-params 4 + l!
  gxc-k @  gx-params 8 + l!
  gxc-ctx @ GX-OFF-GROUP + @ gxc-pipe @ gx-handles gx-offsets 5 gx-params 16
  tot 127 + 128 / 128 * 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r gxc-ctx @ gx-abort r> throw
  then
  1 gxc-ctx @ GX-OFF-DISPATCHES + +! ;

\ Commit staged newhist slot into persistent REC-CONV-BUF at `hist-off`.
: gx-rec-ssm-commit-hist ( ctx pipe nh-slot hist-off count -- )
  { ctx pipe nhs hoff count | gx }
  count 0<= if exit then
  ctx nhs gx-check-slot
  ctx GX-OFF-REC-CONV-BUF + @ 0= if
    ctx gx-abort s" gx: unallocated persistent conv buffer" exception throw
  then
  ctx nhs gx-bit GX-BIT-REC-CONV-IDX gx-bit gx-hazard-check
  ctx GX-OP-SSM-COMMIT-HIST nhs gx-bit GX-BIT-REC-CONV-IDX gx-bit TIER-SCALAR 1 count 1 gx-log-op
  ctx nhs gx-slot-buf             gx-handles 0 cells + !
  ctx GX-OFF-REC-CONV-BUF + @     gx-handles 1 cells + !
  0                               gx-offsets 0 cells + !
  hoff                            gx-offsets 1 cells + !
  gx-params 16 0 fill  count gx-params l!
  count 3 + 4 / 127 + 128 / 128 * to gx
  ctx GX-OFF-GROUP + @ pipe gx-handles gx-offsets 2 gx-params 16
  gx 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r ctx gx-abort r> throw
  then
  GX-REC-GPU ctx GX-OFF-REC-OWNER + !
  1 ctx GX-OFF-DISPATCHES + +! ;

\ Encode Q/K per-head L2 norm: conv-slot -> qk-slot ([B, 2*n_k*s_k]).
Variable gxl-ctx Variable gxl-pipe Variable gxl-cs Variable gxl-qks
Variable gxl-b   Variable gxl-cd   Variable gxl-nk Variable gxl-sk

: gx-rec-ssm-l2 ( ctx pipe conv-slot qk-slot B cdim n-k s-k -- ) ( F: eps -- )
  gxl-sk ! gxl-nk ! gxl-cd ! gxl-b ! gxl-qks ! gxl-cs ! gxl-pipe ! gxl-ctx !
  gx-eps-buf df!
  gxl-b @ gxl-nk @ * 2 * { nheads }
  nheads 0<= if exit then
  gxl-ctx @ gxl-cs @ gx-check-slot
  gxl-ctx @ gxl-qks @ gx-check-slot
  gxl-ctx @ gxl-cs @ gx-bit gxl-qks @ gx-bit gx-hazard-check
  gxl-ctx @ GX-OP-SSM-L2 gxl-cs @ gx-bit gxl-qks @ gx-bit
  TIER-SCALAR gxl-b @ nheads gxl-sk @ gx-log-op
  gxl-ctx @ gxl-cs @ gx-slot-buf  gx-handles 0 cells + !
  gxl-ctx @ gxl-qks @ gx-slot-buf gx-handles 1 cells + !
  0                               gx-offsets 0 cells + !
  0                               gx-offsets 1 cells + !
  gx-params 32 0 fill
  gxl-b @           gx-params l!
  gxl-cd @          gx-params 4 + l!
  gxl-nk @          gx-params 8 + l!
  gxl-sk @          gx-params 12 + l!
  gx-eps-buf l@     gx-params 16 + l!
  gx-eps-buf 4 + l@ gx-params 20 + l!
  gxl-ctx @ GX-OFF-GROUP + @ gxl-pipe @ gx-handles gx-offsets 2 gx-params 24
  nheads 3 + 4 / 128 * 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r gxl-ctx @ gx-abort r> throw
  then
  1 gxl-ctx @ GX-OFF-DISPATCHES + +! ;

\ Encode Gated DeltaNet recurrence directly on persistent REC-STATE-BUF+soff:
\   (REC-STATE+soff, qk-slot, v-slot, decay-slot, beta-slot) -> attn-slot ([B, n_v*s_k]).
Variable gxd-ctx  Variable gxd-pipe Variable gxd-soff Variable gxd-qks  Variable gxd-vs
Variable gxd-ds   Variable gxd-bs   Variable gxd-os   Variable gxd-b    Variable gxd-nv
Variable gxd-nk   Variable gxd-sk   Variable gxd-vstr Variable gxd-voff

: gx-rec-ssm-delta ( ctx pipe state-off qk-slot v-slot dec-slot beta-slot out-slot B n-v n-k s-k v-stride v-col-off -- )
  gxd-voff ! gxd-vstr ! gxd-sk ! gxd-nk ! gxd-nv ! gxd-b !
  gxd-os ! gxd-bs ! gxd-ds ! gxd-vs ! gxd-qks ! gxd-soff ! gxd-pipe ! gxd-ctx !
  gxd-b @ 0<= gxd-nv @ 0<= or if exit then
  gxd-ctx @ gxd-qks @ gx-check-slot
  gxd-ctx @ gxd-vs @ gx-check-slot
  gxd-ctx @ gxd-ds @ gx-check-slot
  gxd-ctx @ gxd-bs @ gx-check-slot
  gxd-ctx @ gxd-os @ gx-check-slot
  gxd-ctx @ GX-OFF-REC-STATE-BUF + @ 0= if
    gxd-ctx @ gx-abort s" gx: unallocated persistent recurrent state buffer" exception throw
  then
  gxd-ctx @
  gxd-qks @ gx-bit gxd-vs @ gx-bit or gxd-ds @ gx-bit or gxd-bs @ gx-bit or
  GX-BIT-REC-STATE-IDX gx-bit or
  gxd-os @ gx-bit GX-BIT-REC-STATE-IDX gx-bit or
  gx-hazard-check
  gxd-ctx @ GX-OP-SSM-DELTA
  gxd-qks @ gx-bit gxd-vs @ gx-bit or gxd-ds @ gx-bit or gxd-bs @ gx-bit or
  GX-BIT-REC-STATE-IDX gx-bit or
  gxd-os @ gx-bit GX-BIT-REC-STATE-IDX gx-bit or
  TIER-SCALAR gxd-b @ gxd-nv @ gxd-sk @ gx-log-op
  gxd-ctx @ GX-OFF-REC-STATE-BUF + @ gx-handles 0 cells + !
  gxd-ctx @ gxd-qks @ gx-slot-buf    gx-handles 1 cells + !
  gxd-ctx @ gxd-vs @ gx-slot-buf     gx-handles 2 cells + !
  gxd-ctx @ gxd-ds @ gx-slot-buf     gx-handles 3 cells + !
  gxd-ctx @ gxd-bs @ gx-slot-buf     gx-handles 4 cells + !
  gxd-ctx @ gxd-os @ gx-slot-buf     gx-handles 5 cells + !
  gxd-soff @                         gx-offsets 0 cells + !
  0                                  gx-offsets 1 cells + !
  0                                  gx-offsets 2 cells + !
  0                                  gx-offsets 3 cells + !
  0                                  gx-offsets 4 cells + !
  0                                  gx-offsets 5 cells + !
  gx-params 32 0 fill
  gxd-b @         gx-params l!
  gxd-nv @        gx-params 4 + l!
  gxd-nk @        gx-params 8 + l!
  gxd-sk @        gx-params 12 + l!
  gxd-vstr @      gx-params 16 + l!
  gxd-voff @      gx-params 20 + l!
  gxd-nk @ gxd-sk @ * 2 * gx-params 24 + l!
  gxd-ctx @ GX-OFF-GROUP + @ gxd-pipe @ gx-handles gx-offsets 6 gx-params 32
  gxd-nv @ gxd-sk @ * 3 + 4 / 128 * 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r gxd-ctx @ gx-abort r> throw
  then
  GX-REC-GPU gxd-ctx @ GX-OFF-REC-OWNER + !
  1 gxd-ctx @ GX-OFF-DISPATCHES + +! ;

Variable gxq-ctx  Variable gxq-pipe  Variable gxq-gx  Variable gxq-gy  Variable gxq-tx
Variable gxq-wb   Variable gxq-woff  Variable gxq-is  Variable gxq-os
Variable gxq-b    Variable gxq-m     Variable gxq-k

\ Encode Q8_0 linear projection using borrowed zero-copy weight `(wbuf, woff)`.
: gx-rec-q8-proj ( ctx pipe gx gy tx wbuf woff is os B M K -- )
  gxq-k ! gxq-m ! gxq-b ! gxq-os ! gxq-is ! gxq-woff ! gxq-wb !
  gxq-tx ! gxq-gy ! gxq-gx ! gxq-pipe ! gxq-ctx !
  gxq-b @ 0= gxq-m @ 0= or if exit then
  gxq-ctx @ gxq-is @ gx-check-slot  gxq-ctx @ gxq-os @ gx-check-slot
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

\ Encode strict BF16 linear projection using borrowed zero-copy weight `(wbuf, woff)`.
: gx-rec-bf16-proj ( ctx pipe gx gy tx wbuf woff is os B M K -- )
  gxq-k ! gxq-m ! gxq-b ! gxq-os ! gxq-is ! gxq-woff ! gxq-wb !
  gxq-tx ! gxq-gy ! gxq-gx ! gxq-pipe ! gxq-ctx !
  gxq-b @ 0= gxq-m @ 0= or if exit then
  gxq-ctx @ gxq-is @ gx-check-slot  gxq-ctx @ gxq-os @ gx-check-slot
  gxq-ctx @ gxq-is @ gx-bit gxq-os @ gx-bit gx-hazard-check
  gxq-ctx @ GX-OP-BF16-PROJ gxq-is @ gx-bit gxq-os @ gx-bit
  TIER-FUSED2 gxq-b @ gxq-m @ gxq-k @ gx-log-op
  gxq-wb @                          gx-handles 0 cells + !
  gxq-ctx @ gxq-is @ gx-slot-buf    gx-handles 1 cells + !
  gxq-ctx @ gxq-os @ gx-slot-buf    gx-handles 2 cells + !
  gxq-woff @                        gx-offsets 0 cells + !
  0                                 gx-offsets 1 cells + !
  0                                 gx-offsets 2 cells + !
  gx-params 16 0 fill
  gxq-b @ gx-params l!  gxq-m @ gx-params 4 + l!  gxq-k @ gx-params 8 + l!  gxq-m @ gx-params 12 + l!
  gxq-ctx @ GX-OFF-GROUP + @ gxq-pipe @ gx-handles gx-offsets 3 gx-params 16
  gxq-gx @ gxq-gy @ 1 gxq-tx @ 1 1 ['] metal-group-encode catch ?dup if
    >r gxq-ctx @ gx-abort r> throw
  then
  1 gxq-ctx @ GX-OFF-DISPATCHES + +! ;

\ --- Targeted multi-tap observation & intervention helpers (per context) --
: gx-obs-enable-tap ( ctx tap blk pos -- )
  { ctx tap blk pos }
  tap ctx GX-OFF-OBS-TAP + !
  blk ctx GX-OFF-OBS-BLK + !
  pos ctx GX-OFF-OBS-POS + !
  1   ctx GX-OFF-OBS-ON + ! ;

: gx-obs-enable ( ctx blk pos -- )
  { ctx blk pos }
  ctx GX-TAP-SWIGLU blk pos gx-obs-enable-tap ;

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

: gx-int-set-tap ( ctx tap blk pos elem op -- ) ( F: val -- )
  { ctx tap blk pos elem op }
  ctx GX-OFF-INT-VAL + f!
  tap  ctx GX-OFF-INT-TAP + !
  blk  ctx GX-OFF-INT-BLK + !
  pos  ctx GX-OFF-INT-POS + !
  elem ctx GX-OFF-INT-ELEM + !
  op   ctx GX-OFF-INT-OP + !
  1    ctx GX-OFF-INT-ON + !
  1    ctx GX-OFF-INT-GEN + +! ;

: gx-int-set ( ctx blk pos elem op -- ) ( F: val -- )
  { ctx blk pos elem op }
  ctx GX-TAP-SWIGLU blk pos elem op gx-int-set-tap ;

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
  ctx GX-OFF-OBS-TAP + @ GX-TAP-SWIGLU <> if false exit then
  ctx GX-OFF-OBS-BLK + @ ctx GX-OFF-OBS-POS + @ b p gx-target-matches? ;

: gx-int-matches? ( ctx blk pos -- flag )
  { ctx b p }
  ctx GX-OFF-INT-ON + @ 0= if false exit then
  ctx GX-OFF-INT-TAP + @ GX-TAP-SWIGLU <> if false exit then
  ctx GX-OFF-INT-BLK + @ ctx GX-OFF-INT-POS + @ b p gx-target-matches? ;

: gx-tap-obs-match? ( ctx tap blk pos bsz -- flag )
  { ctx tap blk pos bsz | cb cp }
  ctx GX-OFF-OBS-ON + @ 0= if false exit then
  ctx GX-OFF-OBS-TAP + @ tap <> if false exit then
  ctx GX-OFF-OBS-BLK + @ to cb
  ctx GX-OFF-OBS-POS + @ to cp
  cb -1 <> cb blk <> and if false exit then
  cp -1 = if true exit then
  cp pos >= cp pos bsz + < and ;

: gx-tap-int-match? ( ctx tap blk pos bsz -- flag )
  { ctx tap blk pos bsz | cb cp }
  ctx GX-OFF-INT-ON + @ 0= if false exit then
  ctx GX-OFF-INT-TAP + @ tap <> if false exit then
  ctx GX-OFF-INT-BLK + @ to cb
  ctx GX-OFF-INT-POS + @ to cp
  cb -1 <> cb blk <> and if false exit then
  cp -1 = if true exit then
  cp pos >= cp pos bsz + < and ;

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
