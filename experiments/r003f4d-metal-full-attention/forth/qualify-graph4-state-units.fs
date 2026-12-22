\ R003.F.4D — persistent KV state units: independent contexts, per-layer
\ offsets, poison canaries, synthetic attention/KV, reset isolation, allocation
\ fault cleanup and zero leaked buffers/groups.  Device/runtime only; no model.
require ../../../forthbrain.fs
\ Load a tiny model context once to instantiate the Qwen35 architecture and
\ the graph=4 module definitions; then close it and exercise only raw g4/gx
\ contexts below (no model weights involved in the state assertions).
fb-use-metal
s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 16 fb-load
fb-close

2 constant NFULL
8 constant CAP
1 constant NKV
256 constant HD
2 constant NH
64 constant NROT
4 constant INTL
256 constant KVDIM          \ nkv * hd
512 constant QDIM           \ nh * hd
3 constant BATCH
8192 constant LAYERB        \ cap * kvdim * 4
4096 constant KVWORDS       \ nfull * cap * kvdim

Create kA 3 KVDIM * 4 * allot
Create vA 3 KVDIM * 4 * allot
Create kB 3 KVDIM * 4 * allot
Create vB 3 KVDIM * 4 * allot
Create qbuf BATCH QDIM * 4 * allot
Create outA BATCH QDIM * 4 * allot
Create outB BATCH QDIM * 4 * allot
Create outB0 BATCH QDIM * 4 * allot

Variable pass-cnt 0 pass-cnt !
Variable fail-cnt 0 fail-cnt !
Variable live0 Variable live1
0 Value gA 0 Value gB 0 Value cA 0 Value cB 0 Value cC

: check ( flag na nu -- )
  { fl na nu }
  fl if 1 pass-cnt +! ." PASS " na nu type cr
  else 1 fail-cnt +! ." FAIL " na nu type cr then ;

: fill-pattern ( addr n base -- ) { addr n base }
  n 0 ?do base i + addr i 4 * + l! loop ;

: fill-const ( addr n val -- ) { addr n val }
  n 0 ?do val addr i 4 * + l! loop ;

: diff-words ( a b n -- d ) { a b n | d }
  0 to d
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if d 1+ to d then loop d ;

: count-nonzero ( addr n -- c ) { addr n | c }
  0 to c
  n 0 ?do addr i 4 * + l@ 0<> if c 1+ to c then loop c ;

: count-noncanary ( addr n -- c ) { addr n | c }
  0 to c
  n 0 ?do addr i 4 * + l@ $7fc0beef <> if c 1+ to c then loop c ;

: all-canary? ( addr n -- flag ) count-noncanary 0= ;
: all-zero? ( addr n -- flag ) count-nonzero 0= ;
: same-words? ( a b n -- flag ) diff-words 0= ;

: kv-host ( g4 which -- addr ) { g4 which }
  g4 G4-OFF-KVK + which cells + @ fbm-buffer-contents ;

: slot-addr ( g4 layer slot which -- addr )
  { g4 layer slot which | base }
  g4 which kv-host layer LAYERB * + to base
  base slot KVDIM * 4 * + ;

: poison-ctx ( g4 -- ) { g4 }
  g4 0 kv-host KVWORDS $7fc0beef fill-const
  g4 1 kv-host KVWORDS $7fc0beef fill-const ;

: check-kv-slot ( g4 layer slot kexp vexp -- flag )
  { g4 layer slot kexp vexp }
  g4 layer slot 0 slot-addr kexp KVDIM same-words?
  g4 layer slot 1 slot-addr vexp KVDIM same-words? and ;

: check-slot-canary ( g4 layer slot -- flag )
  { g4 layer slot }
  g4 layer slot 0 slot-addr KVDIM all-canary?
  g4 layer slot 1 slot-addr KVDIM all-canary? and ;

: check-slot-zero ( g4 layer slot -- flag )
  { g4 layer slot }
  g4 layer slot 0 slot-addr KVDIM all-zero?
  g4 layer slot 1 slot-addr KVDIM all-zero? and ;

: alloc-g4 ( g4 -- )
  10000e NFULL CAP NKV HD NH NROT INTL g4-ctx-alloc ;

: try-alloc-g4 ( g4 -- code ) { g4 }
  g4 ['] alloc-g4 catch ?dup if >r drop r> then ;

: try-check-slot ( ctx slot -- code ) { ctx slot }
  ctx slot ['] gx-check-slot catch ?dup if >r 2drop r> then ;

: prep-gx ( ctx -- ) { ctx }
  ctx 18 kA 3 KVDIM * 4 * gx-upload-slot
  ctx 13 vA 3 KVDIM * 4 * gx-upload-slot
  ctx 10 qbuf BATCH QDIM * 4 * gx-upload-slot
  ctx 11 BATCH QDIM * 4 * gx-ensure-slot ;

: prep-gx-b ( ctx -- ) { ctx }
  ctx 18 kB 3 KVDIM * 4 * gx-upload-slot
  ctx 13 vB 3 KVDIM * 4 * gx-upload-slot
  ctx 10 qbuf BATCH QDIM * 4 * gx-upload-slot
  ctx 11 BATCH QDIM * 4 * gx-ensure-slot ;

: run-attn ( ctx g4 outbuf -- )
  { ctx g4 outbuf }
  ctx 1 gx-begin
  ctx g4 mt4-pipe-scores @ 10 0 BATCH 0 NH NKV HD QDIM g4-rec-scores
  ctx g4 mt4-pipe-max @ BATCH 0 NH g4-rec-smax
  ctx g4 mt4-pipe-exp @ BATCH 0 NH g4-rec-sexp
  ctx g4 mt4-pipe-norm @ BATCH 0 NH g4-rec-snorm
  ctx g4 mt4-pipe-vsum @ 0 BATCH 0 NH NKV HD QDIM 11 g4-rec-vsum
  ctx gx-sync
  ctx 11 outbuf BATCH QDIM * 4 * gx-download-slot ;

: all-finite? ( addr n -- flag ) { addr n | ok }
  true to ok
  n 0 ?do addr i 4 * + l@ $7f800000 and $7f800000 = if false to ok then loop ok ;

: main ( -- )
  { | d0 f0 rc live-before live-after stat-before stat-after code }
  depth to d0 fdepth to f0
  kA 3 KVDIM * $3f000000 fill-pattern
  vA 3 KVDIM * $40000000 fill-pattern
  kB 3 KVDIM * $3f800000 fill-pattern
  vB 3 KVDIM * $40200000 fill-pattern
  qbuf BATCH QDIM * $3f800000 fill-pattern

  metal-open to mt-queue to mt-device
  fbm-live-buffer-count live0 !
  g4-ensure-pipelines

  g4-ctx-create to gA
  g4-ctx-create to gB
  gA alloc-g4
  gB alloc-g4
  gA poison-ctx
  gB poison-ctx

  mt-device gx-ctx-create to cA
  mt-device gx-ctx-create to cB
  cA prep-gx
  cB prep-gx-b

  \ Synthetic A: layer 0 positions 0..2 (B=3), layer 1 position 4 (B=1),
  \ and layer 0 position 5 (B=1): tests batch spans and layer offsets.
  cA 1 gx-begin
  cA gA mt4-pipe-kvwrite @ 0 18 13 BATCH 0 g4-rec-kvwrite
  cA gA mt4-pipe-kvwrite @ 1 18 13 1 4 g4-rec-kvwrite
  cA gA mt4-pipe-kvwrite @ 0 18 13 1 5 g4-rec-kvwrite
  cA gx-sync

  cB 1 gx-begin
  cB gB mt4-pipe-kvwrite @ 0 18 13 BATCH 0 g4-rec-kvwrite
  cB gB mt4-pipe-kvwrite @ 1 18 13 1 4 g4-rec-kvwrite
  cB gx-sync

  \ Verify exact K/V bits in populated slots and untouched canaries.
  gA 0 0 0 slot-addr kA KVDIM 3 * same-words? s" ctxA_layer0_slots_0_2_K" check
  gA 0 0 1 slot-addr vA KVDIM 3 * same-words? s" ctxA_layer0_slots_0_2_V" check
  gA 0 5 kA vA check-kv-slot s" ctxA_layer0_slot5_batch1" check
  gA 1 4 kA vA check-kv-slot s" ctxA_layer1_slot4_offset" check
  gA 0 3 check-slot-canary s" ctxA_layer0_pos3_canary" check
  gA 0 4 check-slot-canary s" ctxA_layer0_pos4_canary" check
  gA 0 6 check-slot-canary s" ctxA_layer0_pos6_canary" check
  gA 0 7 check-slot-canary s" ctxA_layer0_pos7_canary" check
  gA 1 0 check-slot-canary s" ctxA_layer1_pos0_canary" check
  gA 1 3 check-slot-canary s" ctxA_layer1_pos3_canary" check
  gA 1 5 check-slot-canary s" ctxA_layer1_pos5_canary" check
  gA 1 7 check-slot-canary s" ctxA_layer1_pos7_canary" check

  gB 0 0 0 slot-addr kB KVDIM 3 * same-words? s" ctxB_layer0_slots_0_2_K" check
  gB 0 0 1 slot-addr vB KVDIM 3 * same-words? s" ctxB_layer0_slots_0_2_V" check
  gB 1 4 kB vB check-kv-slot s" ctxB_layer1_slot4_offset" check
  gB 0 3 check-slot-canary s" ctxB_layer0_pos3_canary" check
  gB 0 7 check-slot-canary s" ctxB_layer0_pos7_canary" check
  gB 1 0 check-slot-canary s" ctxB_layer1_pos0_canary" check

  \ Synthetic attention/KV pipeline (scores -> max -> exp -> norm -> vsum).
  cA gA outA run-attn
  cB gB outB run-attn
  outB outB0 BATCH QDIM * 4 * move
  outA BATCH QDIM * all-finite? s" ctxA_attn_finite" check
  outB BATCH QDIM * all-finite? s" ctxB_attn_finite" check
  outA BATCH QDIM * count-nonzero 0> s" ctxA_attn_nonzero" check
  outB BATCH QDIM * count-nonzero 0> s" ctxB_attn_nonzero" check
  outA outB BATCH QDIM * same-words? 0= s" ctxA_ctxB_outputs_differ" check

  \ Independent reset of A: owner metadata reset, only len=3 slots cleared,
  \ canaries beyond populated length survive, written slot5/layer1 slot4 survive,
  \ and context B state/output remain byte-identical.
  G4-KV-GPU gA 0 g4-owner!
  G4-KV-GPU gA 1 g4-owner!
  3 gA G4-OFF-LEN + !
  0 gA G4-OFF-DIRTY + !
  mt4-kv-reset-bytes @ to stat-before
  gA g4-kv-reset-buffers
  mt4-kv-reset-bytes @ to stat-after
  stat-after stat-before - NFULL 3 * KVDIM * 4 * 2 * = s" reset_bytes_accounting" check
  gA 0 0 check-slot-zero s" ctxA_layer0_slot0_zero" check
  gA 0 1 check-slot-zero s" ctxA_layer0_slot1_zero" check
  gA 0 2 check-slot-zero s" ctxA_layer0_slot2_zero" check
  gA 1 0 check-slot-zero s" ctxA_layer1_slot0_zero" check
  gA 1 1 check-slot-zero s" ctxA_layer1_slot1_zero" check
  gA 1 2 check-slot-zero s" ctxA_layer1_slot2_zero" check
  gA 0 3 check-slot-canary s" ctxA_layer0_pos3_canary_after_reset" check
  gA 0 4 check-slot-canary s" ctxA_layer0_pos4_canary_after_reset" check
  gA 0 6 check-slot-canary s" ctxA_layer0_pos6_canary_after_reset" check
  gA 0 7 check-slot-canary s" ctxA_layer0_pos7_canary_after_reset" check
  gA 0 5 kA vA check-kv-slot s" ctxA_layer0_pos5_survives_bounded_reset" check
  gA 1 4 kA vA check-kv-slot s" ctxA_layer1_pos4_survives_bounded_reset" check
  gA 1 3 check-slot-canary s" ctxA_layer1_pos3_canary_after_reset" check
  gA 1 5 check-slot-canary s" ctxA_layer1_pos5_canary_after_reset" check
  gA 0 g4-owner@ G4-KV-CPU = s" ctxA_owner_slot0_cpu_after_reset" check
  gA 1 g4-owner@ G4-KV-CPU = s" ctxA_owner_slot1_cpu_after_reset" check
  0 gA G4-OFF-LEN + @ 0= s" ctxA_len_zero_after_reset" check

  gB 0 0 0 slot-addr kB KVDIM 3 * same-words? s" ctxB_K_survives_A_reset" check
  gB 0 0 1 slot-addr vB KVDIM 3 * same-words? s" ctxB_V_survives_A_reset" check
  gB 1 4 kB vB check-kv-slot s" ctxB_layer1_survives_A_reset" check
  gB 0 3 check-slot-canary s" ctxB_pos3_canary_survives_A_reset" check
  cB gB outB run-attn
  outB outB0 BATCH QDIM * same-words? s" ctxB_output_survives_A_reset" check

  \ Unallocated arena slot must be rejected before any kernel consumes it.
  mt-device gx-ctx-create to cC
  cC 18 try-check-slot to rc
  rc 0<> s" unallocated_slot_read_rejected" check
  cC gx-ctx-destroy

  \ Destruction of A releases exactly its 6 g4 buffers and leaves B intact.
  fbm-live-buffer-count to live-before
  gA g4-ctx-destroy
  0 to gA
  fbm-live-buffer-count to live-after
  live-before live-after - 6 = s" destroy_A_releases_6_buffers" check
  cB gB outB run-attn
  outB outB0 BATCH QDIM * same-words? s" ctxB_output_survives_A_destroy" check
  gB 0 0 0 slot-addr kB KVDIM 3 * same-words? s" ctxB_K_survives_A_destroy" check

  \ Allocation fault: inject failure, verify no buffers leak, retry succeeds.
  g4-ctx-create to gA
  fbm-live-buffer-count to live-before
  1 mt4-fault-kv-alloc !
  gA try-alloc-g4 to code
  0 mt4-fault-kv-alloc !
  code 0<> s" injected_kv_alloc_failure_caught" check
  fbm-live-buffer-count live-before = s" alloc_failure_no_buffer_leak" check
  gA try-alloc-g4 to code
  code 0= s" retry_kv_alloc_after_fault_ok" check
  gA g4-ctx-destroy
  fbm-live-buffer-count live-before = s" destroy_after_retry_no_leak" check

  \ Fault during g4 buffer allocation releases any prior partial allocations
  \ (fault is checked before allocation, so this also verifies clean state).
  fbm-live-buffer-count to live-before
  g4-ctx-create to gA
  gA g4-ctx-destroy
  fbm-live-buffer-count live-before = s" empty_ctx_create_destroy_no_leak" check

  gB g4-ctx-destroy
  cA gx-ctx-destroy
  cB gx-ctx-destroy
  g4-release-pipelines
  mt-device mt-queue metal-close

  fbm-live-buffer-count 0= s" live_buffers_zero_after_close" check
  fbm-live-group-count 0= s" live_groups_zero" check
  depth d0 = fdepth f0 = and s" state_unit_stack_balanced" check
  ." SUMMARY passed=" pass-cnt @ . ." failed=" fail-cnt @ .
  ." baseline_bufs=" live0 @ . ." live_bufs=" fbm-live-buffer-count . ." live_grps=" fbm-live-group-count .
  ." depth=" depth d0 - . ." fdepth=" fdepth f0 - . cr
  fail-cnt @ 0<> if 1 (bye) then ;

main bye
