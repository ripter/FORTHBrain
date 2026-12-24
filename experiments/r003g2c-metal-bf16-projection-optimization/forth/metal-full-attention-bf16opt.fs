\ R003.G.2C generated production graph=4 module; do not edit by hand.
\ Regenerate with experiments/r003g2c-metal-bf16-projection-optimization/tools/assemble_production.py
\ R003.G.2B generated production graph=4 module; do not edit by hand.
\ Regenerate with experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_production.py
\ R003.G.2A generated production graph=4 module; do not edit by hand.
\ Regenerate with experiments/r003g2a-metal-parallel-vsum/tools/assemble_production.py
s" mt4-full-attn-loaded" find-name 0= [IF]
\ R003.F.4D — GPU-resident full attention + persistent KV cache (graph=4)
\
\ Forth-owned orchestration on top of the archived R003.F.4C.3 Metal backend.
\ Numerical kernels live in experiments/r003f4d-metal-full-attention/metal/
\ kernels.metal (strict exact arithmetic; no approximate production tier).
\
\ Graph selection: FORTHBRAIN_METAL_GRAPH=4 / attn / full-attention,
\ CLI /graph 4, server --graph 4, or metal-use-graph-full.
\ Graph=2 remains the Metal default; ordinary CPU remains the non-Metal default.

Variable mt4-lib 0 mt4-lib !
Variable mt4-pipe-normhead 0 mt4-pipe-normhead !
Variable mt4-pipe-rope 0 mt4-pipe-rope !
Variable mt4-pipe-kvwrite 0 mt4-pipe-kvwrite !
Variable mt4-pipe-scores 0 mt4-pipe-scores !
Variable mt4-pipe-max 0 mt4-pipe-max !
Variable mt4-pipe-exp 0 mt4-pipe-exp !
Variable mt4-pipe-norm 0 mt4-pipe-norm !
Variable mt4-pipe-vsum 0 mt4-pipe-vsum !
Variable mt4-pipe-gate 0 mt4-pipe-gate !

Variable mt4-enabled 0 mt4-enabled !
Variable mt4-fault-kv-alloc 0 mt4-fault-kv-alloc !
Variable mt4-fault-kv-upload 0 mt4-fault-kv-upload !
Variable mt4-fault-kv-download 0 mt4-fault-kv-download !
Variable mt4-fault-attn-mid 0 mt4-fault-attn-mid !

Variable mt4-kv-uploads 0 mt4-kv-uploads !
Variable mt4-kv-downloads 0 mt4-kv-downloads !
Variable mt4-kv-upload-bytes 0 mt4-kv-upload-bytes !
Variable mt4-kv-download-bytes 0 mt4-kv-download-bytes !
Variable mt4-kv-writes 0 mt4-kv-writes !
Variable mt4-kv-reset-bytes 0 mt4-kv-reset-bytes !
Variable mt4-attn-blocks 0 mt4-attn-blocks !
Variable mt4-attn-batch-blocks 0 mt4-attn-batch-blocks !
Variable mt4-attn-fallbacks 0 mt4-attn-fallbacks !
Variable mt4-rope-build-us 0 mt4-rope-build-us !
Variable mt4-tap-splits 0 mt4-tap-splits !

Variable mt4-pipe-vsum-opt 0 mt4-pipe-vsum-opt !
Variable mt4-vsum-selector 1 mt4-vsum-selector !
Variable mt4-vsum-effective 1 mt4-vsum-effective !
Variable mt4-vsum-fallbacks 0 mt4-vsum-fallbacks !
Variable mt4-vsum-opt-calls 0 mt4-vsum-opt-calls !
Variable mt4-vsum-inc-calls 0 mt4-vsum-inc-calls !

1 constant MT4-VSUM-OPT
2 constant MT4-VSUM-INC
1 constant MT4-VSUM-DEFAULT-MODE

: mt4-vsum-refresh-effective ( -- )
  mt4-vsum-selector @ MT4-VSUM-OPT = mt4-pipe-vsum-opt @ 0<> and
  if MT4-VSUM-OPT else MT4-VSUM-INC then mt4-vsum-effective ! ;

: mt4-vsum-opt-supported? ( B nh nkv hd -- flag )
  { B nh nkv hd }
  hd 0> hd 65535 <= and
  B 0> and nh 0> and nkv 0> and
  nh nkv mod 0= and ;

: mt4-vsum-parse-env ( a u -- mode )
  { a u }
  a u s" optimized" str= a u s" opt" str= or a u s" parallel" str= or
  a u s" perdim" str= or a u s" 1" str= or if MT4-VSUM-OPT exit then
  a u s" incumbent" str= a u s" inc" str= or a u s" original" str= or
  a u s" orig" str= or a u s" exact" str= or a u s" 0" str= or if MT4-VSUM-INC exit then
  a u s" auto" str= a u s" default" str= or if MT4-VSUM-DEFAULT-MODE exit then
  MT4-VSUM-DEFAULT-MODE ;

: mt4-vsum-env-init ( -- )
  MT4-VSUM-DEFAULT-MODE mt4-vsum-selector !
  s" FORTHBRAIN_METAL_VSUM" getenv dup 0= if
    2drop
  else
    mt4-vsum-parse-env mt4-vsum-selector !
  then
  mt4-vsum-selector @ mt4-vsum-effective ! ;

mt4-vsum-env-init

: metal-set-vsum-selector ( mode -- )
  { mode }
  mode MT4-VSUM-OPT = mode MT4-VSUM-INC = or 0= if
    s" invalid vsum selector" exception throw
  then
  mode mt4-vsum-selector @ = if exit then
  mt-group-abort
  s" fb-invalidate" find-name ?dup if name>interpret catch drop then
  mode mt4-vsum-selector !
  mt4-vsum-refresh-effective ;

: metal-use-vsum-optimized ( -- ) MT4-VSUM-OPT metal-set-vsum-selector ;
: metal-use-vsum-incumbent ( -- ) MT4-VSUM-INC metal-set-vsum-selector ;
: metal-use-vsum-auto ( -- ) MT4-VSUM-DEFAULT-MODE metal-set-vsum-selector ;

: metal-vsum-selector$ ( -- a u )
  mt4-vsum-selector @ MT4-VSUM-OPT = if s" optimized" else s" incumbent" then ;

: metal-vsum-mode$ ( -- a u )
  mt4-enabled @ 0= if s" none" exit then
  mt4-vsum-effective @ MT4-VSUM-OPT = if s" optimized" else s" incumbent" then ;

\ ---------------------------------------------------------------------------
\ g4-ctx: per-context persistent KV + attention scratch + RoPE table ownership
\ ---------------------------------------------------------------------------
 0 cells constant G4-OFF-DEV
 1 cells constant G4-OFF-KVK
 2 cells constant G4-OFF-KVV
 3 cells constant G4-OFF-KVK-CAP
 4 cells constant G4-OFF-KVV-CAP
 5 cells constant G4-OFF-PROBS
 6 cells constant G4-OFF-PROBS-CAP
 7 cells constant G4-OFF-EXPBUF
 8 cells constant G4-OFF-EXPBUF-CAP
 9 cells constant G4-OFF-MAXBUF
10 cells constant G4-OFF-MAXBUF-CAP
11 cells constant G4-OFF-ROPE
12 cells constant G4-OFF-ROPE-CAP
13 cells constant G4-OFF-NFULL
14 cells constant G4-OFF-CAP
15 cells constant G4-OFF-NKV
16 cells constant G4-OFF-HD
17 cells constant G4-OFF-KVDIM
18 cells constant G4-OFF-NH
19 cells constant G4-OFF-INTERVAL
20 cells constant G4-OFF-NROT
21 cells constant G4-OFF-NPAIRS
22 cells constant G4-OFF-LEN
23 cells constant G4-OFF-DIRTY
24 cells constant G4-OFF-KVK-BYTES
25 cells constant G4-OFF-KVV-BYTES
26 cells constant G4-OFF-PROBS-BYTES
27 cells constant G4-OFF-EXP-BYTES
28 cells constant G4-OFF-ROPE-BYTES
29 cells constant G4-OFF-MAX-BYTES
30 cells constant G4-OFF-OWNERS
64 G4-OFF-OWNERS cells + constant G4-OFF-END
G4-OFF-END cells constant /G4-CTX

0 constant G4-KV-INVALID
1 constant G4-KV-CPU
2 constant G4-KV-GPU
3 constant G4-KV-BOTH

0 Value g4-default-ctx

\ Independent extra hazard bits (beyond gx-ctx slots 0..24 and rec 25..26)
27 constant G4-BIT-PROBS
28 constant G4-BIT-EXP
29 constant G4-BIT-MAX
30 constant G4-BIT-KVK
31 constant G4-BIT-KVV

17 constant G4-OP-HEAD-NORM
18 constant G4-OP-ROPE
19 constant G4-OP-KV-WRITE
20 constant G4-OP-SCORES
21 constant G4-OP-SOFTMAX-MAX
22 constant G4-OP-SOFTMAX-EXP
23 constant G4-OP-SOFTMAX-NORM
24 constant G4-OP-VSUM
25 constant G4-OP-ATTN-GATE
16 constant GX-TAP-ATTN-GATED

Create g4-handles 8 cells allot
Create g4-offsets 8 cells allot
Create g4-params 64 allot
Create g4-eps 8 allot

: g4-bit ( n -- mask ) 1 swap lshift ;

\ ---------------------------------------------------------------------------
\ g4-ctx lifecycle (independent per-context buffers; no hidden global state)
\ ---------------------------------------------------------------------------
FVariable g4rf-base
FVariable g4rf-pos
FVariable g4rf-s
FVariable g4rf-c
Variable g4rf-p

: g4-rope-fill ( buf cap nrot -- ) ( F: base -- )
  { buf cap nrot | pairs }
  nrot 2/ to pairs
  g4rf-base f!
  buf fbm-buffer-contents g4rf-p !
  cap 0 ?do
    i s>f g4rf-pos f!
    pairs 0 ?do
      g4rf-pos f@ g4rf-base f@ -2e i s>f f* nrot s>f f/ f** f*
      fsincos g4rf-c f! g4rf-s f!
      g4rf-s f@ g4rf-p @ df!
      g4rf-c f@ g4rf-p @ 8 + df!
      g4rf-p @ 16 + g4rf-p !
    loop
  loop ;

: g4-owner@ ( g4 slot -- state )
  { g4 slot } g4 G4-OFF-OWNERS + slot cells + @ ;

: g4-owner! ( state g4 slot -- )
  { state g4 slot } state g4 G4-OFF-OWNERS + slot cells + ! ;

: g4-kv-layer-bytes ( g4 -- bytes )
  dup G4-OFF-CAP + @ over G4-OFF-KVDIM + @ * 4 * nip ;

: g4-layer-off ( g4 layer -- off )
  { g4 layer } g4 g4-kv-layer-bytes layer * ;

: g4-ctx-release-buffers ( g4 -- )
  dup 0= if drop exit then
  { c }
  c G4-OFF-KVK + @ ?dup if fbm-buffer-release 0 c G4-OFF-KVK + ! then
  c G4-OFF-KVV + @ ?dup if fbm-buffer-release 0 c G4-OFF-KVV + ! then
  c G4-OFF-PROBS + @ ?dup if fbm-buffer-release 0 c G4-OFF-PROBS + ! then
  c G4-OFF-EXPBUF + @ ?dup if fbm-buffer-release 0 c G4-OFF-EXPBUF + ! then
  c G4-OFF-MAXBUF + @ ?dup if fbm-buffer-release 0 c G4-OFF-MAXBUF + ! then
  c G4-OFF-ROPE + @ ?dup if fbm-buffer-release 0 c G4-OFF-ROPE + ! then
  0 c G4-OFF-KVK-CAP + !  0 c G4-OFF-KVV-CAP + !
  0 c G4-OFF-PROBS-CAP + ! 0 c G4-OFF-EXPBUF-CAP + !
  0 c G4-OFF-MAXBUF-CAP + ! 0 c G4-OFF-ROPE-CAP + !
  0 c G4-OFF-KVK-BYTES + ! 0 c G4-OFF-KVV-BYTES + !
  0 c G4-OFF-PROBS-BYTES + ! 0 c G4-OFF-EXP-BYTES + !
  0 c G4-OFF-ROPE-BYTES + ! 0 c G4-OFF-MAX-BYTES + !
  0 c G4-OFF-LEN + ! 0 c G4-OFF-DIRTY + ! ;

: g4-ctx-destroy ( g4 -- )
  dup 0= if drop exit then
  { c }
  c g4-ctx-release-buffers
  c free drop ;

: g4-ctx-create ( -- g4 )
  /G4-CTX allocate throw
  dup /G4-CTX 0 fill
  dup mt-device swap G4-OFF-DEV + ! ;

: g4-allocate-buffers ( g4 kvbytes pbytes ebytes mbytes rbytes -- )
  { g4 kvbytes pbytes ebytes mbytes rbytes }
  mt-device kvbytes metal-buffer dup g4 G4-OFF-KVK + ! drop
  mt-device kvbytes metal-buffer dup g4 G4-OFF-KVV + ! drop
  mt-device pbytes  metal-buffer dup g4 G4-OFF-PROBS + ! drop
  mt-device ebytes  metal-buffer dup g4 G4-OFF-EXPBUF + ! drop
  mt-device mbytes  metal-buffer dup g4 G4-OFF-MAXBUF + ! drop
  mt-device rbytes  metal-buffer dup g4 G4-OFF-ROPE + ! drop ;

: g4-dims-match? ( g4 nfull cap nkv hd nh nrot interval -- flag )
  { g4 nfull cap nkv hd nh nrot interval }
  g4 0<> if
    g4 G4-OFF-NFULL + @ nfull =
    g4 G4-OFF-CAP + @ cap = and
    g4 G4-OFF-NKV + @ nkv = and
    g4 G4-OFF-HD + @ hd = and
    g4 G4-OFF-NH + @ nh = and
    g4 G4-OFF-NROT + @ nrot = and
    g4 G4-OFF-INTERVAL + @ interval = and
    g4 G4-OFF-KVK + @ 0<> and
    g4 G4-OFF-ROPE + @ 0<> and
  else false then ;

: g4-ctx-alloc ( g4 nfull cap nkv hd nh nrot interval -- ) ( F: base -- )
  { g4 nfull cap nkv hd nh nrot interval | kvdim kvbytes pbytes ebytes
    mbytes rbytes maxb start }
  nfull 0<= if fdrop s" mt4: invalid nfull" exception throw then
  cap 0<= if fdrop s" mt4: invalid cap" exception throw then
  nkv 0<= hd 0<= or nh 0<= or nrot 0<= or interval 0<= or if
    fdrop s" mt4: invalid g4 dimensions" exception throw
  then
  nrot 1 and 0<> if fdrop s" mt4: n_rot must be even" exception throw then
  g4 0= if fdrop s" mt4: null g4 context" exception throw then
  g4 nfull cap nkv hd nh nrot interval g4-dims-match? if
    fdrop exit
  then
  g4 g4-ctx-release-buffers
  mt4-fault-kv-alloc @ 0<> if
    fdrop s" mt4: injected KV allocation failure" exception throw
  then
  nkv hd * to kvdim
  nfull cap * kvdim * 4 * to kvbytes
  32 nh * cap * to maxb
  maxb 4 * to pbytes
  maxb 8 * to ebytes
  32 nh * 4 * to mbytes
  cap nrot 2/ * 16 * to rbytes
  g4 kvbytes pbytes ebytes mbytes rbytes
  ['] g4-allocate-buffers catch ?dup if
    >r g4 g4-ctx-release-buffers fdrop r> throw
  then
  nfull g4 G4-OFF-NFULL + !
  cap g4 G4-OFF-CAP + !
  nkv g4 G4-OFF-NKV + !
  hd g4 G4-OFF-HD + !
  nh g4 G4-OFF-NH + !
  nrot g4 G4-OFF-NROT + !
  interval g4 G4-OFF-INTERVAL + !
  kvdim g4 G4-OFF-KVDIM + !
  nrot 2/ g4 G4-OFF-NPAIRS + !
  kvbytes g4 G4-OFF-KVK-CAP + ! kvbytes g4 G4-OFF-KVV-CAP + !
  pbytes g4 G4-OFF-PROBS-CAP + ! ebytes g4 G4-OFF-EXPBUF-CAP + !
  mbytes g4 G4-OFF-MAXBUF-CAP + ! rbytes g4 G4-OFF-ROPE-CAP + !
  kvbytes g4 G4-OFF-KVK-BYTES + ! kvbytes g4 G4-OFF-KVV-BYTES + !
  pbytes g4 G4-OFF-PROBS-BYTES + ! ebytes g4 G4-OFF-EXP-BYTES + !
  mbytes g4 G4-OFF-MAX-BYTES + ! rbytes g4 G4-OFF-ROPE-BYTES + !
  0 g4 G4-OFF-LEN + ! 0 g4 G4-OFF-DIRTY + !
  nfull 0 ?do G4-KV-CPU g4 i g4-owner! loop
  utime drop to start
  g4 G4-OFF-ROPE + @ cap nrot g4-rope-fill
  utime drop start - 1 max mt4-rope-build-us +!
  g4 G4-OFF-KVK + @ 0= if
    s" mt4: KV buffer allocation failed" exception throw
  then ;

: g4-dims-match-model? ( -- flag )
  g4-default-ctx q35-n-full @ q35-kv-cap-v @ q35-n-kv @ q35-hd @
  q35-n-head @ q35-n-rot @ q35-full-interval @ g4-dims-match? ;

: g4-default-ensure ( -- )
  q35m-ready @ 0= if s" mt4: model state not ready" exception throw then
  q35-kv-cap-v @ 0<= if s" mt4: invalid context capacity" exception throw then
  g4-default-ctx 0= if g4-ctx-create to g4-default-ctx then
  g4-dims-match-model? if exit then
  g4-default-ctx G4-OFF-KVK + @ 0<> if
    gx-default-ctx ?dup if
      dup GX-OFF-STATE + @ GX-IDLE <> if
        drop s" mt4: cannot resize KV while group is open" exception throw
      else drop then
    then
  then
  g4-default-ctx q35-n-full @ q35-kv-cap-v @ q35-n-kv @ q35-hd @
  q35-n-head @ q35-n-rot @ q35-full-interval @ q35-rope-base f@
  g4-ctx-alloc ;

\ ---------------------------------------------------------------------------
\ Kernel library/pipelines (loaded lazily; released on backend release)
\ ---------------------------------------------------------------------------
: g4-make-pipeline ( device library name-a name-u -- pipe )
  { dev lib na nu | zz }
  na nu >z to zz
  dev lib zz metal-pipeline
  zz free drop ;

: g4-try-make-pipeline ( device library name-a name-u -- pipe|0 )
  { dev lib na nu | zz }
  na nu >z to zz
  dev lib zz ['] metal-pipeline catch
  if 0 then
  zz free drop ;

: g4-release-pipelines ( -- )
  mt4-pipe-gate @ ?dup if fbm-release 0 mt4-pipe-gate ! then
  mt4-pipe-vsum-opt @ ?dup if fbm-release 0 mt4-pipe-vsum-opt ! then
  mt4-pipe-vsum @ ?dup if fbm-release 0 mt4-pipe-vsum ! then
  mt4-pipe-norm @ ?dup if fbm-release 0 mt4-pipe-norm ! then
  mt4-pipe-exp @ ?dup if fbm-release 0 mt4-pipe-exp ! then
  mt4-pipe-max @ ?dup if fbm-release 0 mt4-pipe-max ! then
  mt4-pipe-scores @ ?dup if fbm-release 0 mt4-pipe-scores ! then
  mt4-pipe-kvwrite @ ?dup if fbm-release 0 mt4-pipe-kvwrite ! then
  mt4-pipe-rope @ ?dup if fbm-release 0 mt4-pipe-rope ! then
  mt4-pipe-normhead @ ?dup if fbm-release 0 mt4-pipe-normhead ! then
  mt4-lib @ ?dup if fbm-release 0 mt4-lib ! then ;

: g4-ensure-pipelines ( -- )
  mt4-lib @ 0<> if exit then
  mt-device 0= if s" mt4: Metal device unavailable" exception throw then
  s" experiments/r003g2c-metal-bf16-projection-optimization/metal/kernels.metal" load-shader
  { zz }
  mt-device zz 0 metal-library dup mt4-lib !
  mt-device swap s" r4d_attn_rmsnorm_head_f32_exact" g4-make-pipeline mt4-pipe-normhead !
  mt-device mt4-lib @ s" r4d_attn_rope_neox_exact" g4-make-pipeline mt4-pipe-rope !
  mt-device mt4-lib @ s" r4d_attn_kv_write" g4-make-pipeline mt4-pipe-kvwrite !
  mt-device mt4-lib @ s" r4d_attn_scores_f32_exact" g4-make-pipeline mt4-pipe-scores !
  mt-device mt4-lib @ s" r4d_attn_softmax_max_f32" g4-make-pipeline mt4-pipe-max !
  mt-device mt4-lib @ s" r4d_attn_exp_f64_exact" g4-make-pipeline mt4-pipe-exp !
  mt-device mt4-lib @ s" r4d_attn_softmax_norm_f32_exact" g4-make-pipeline mt4-pipe-norm !
  mt-device mt4-lib @ s" r4d_attn_vsum_f32_exact" g4-make-pipeline mt4-pipe-vsum !
  mt-device mt4-lib @ s" r4d_attn_vsum_f32_exact_perdim" g4-try-make-pipeline mt4-pipe-vsum-opt !
  mt-device mt4-lib @ s" r4d_attn_gate_sigmoid_mul_f32_exact" g4-make-pipeline mt4-pipe-gate !
  mt4-vsum-refresh-effective
  zz free drop ;

\ ---------------------------------------------------------------------------
\ Low-level gx group encode + hazard/log helpers
\ ---------------------------------------------------------------------------
: g4-encode ( ctx pipe handles offsets count params pbytes gx gy gz tx ty tz -- )
  { ctx pipe h a n par pbytes gx gy gz tx ty tz }
  ctx GX-OFF-GROUP + @ 0= if
    s" mt4: no open command buffer for attention encode" exception throw
  then
  ctx GX-OFF-GROUP + @ pipe h a n par pbytes gx gy gz tx ty tz
  ['] metal-group-encode catch ?dup if
    >r ctx gx-abort r> throw
  then
  1 ctx GX-OFF-DISPATCHES + +! ;

: g4-h0 ( handle -- ) g4-handles 0 cells + ! ;
: g4-h1 ( handle -- ) g4-handles 1 cells + ! ;
: g4-h2 ( handle -- ) g4-handles 2 cells + ! ;
: g4-h3 ( handle -- ) g4-handles 3 cells + ! ;
: g4-o0 ( off -- ) g4-offsets 0 cells + ! ;
: g4-o1 ( off -- ) g4-offsets 1 cells + ! ;
: g4-o2 ( off -- ) g4-offsets 2 cells + ! ;
: g4-o3 ( off -- ) g4-offsets 3 cells + ! ;
: g4-p0! ( v -- ) g4-params l! ;
: g4-p1! ( v -- ) g4-params 4 + l! ;
: g4-p2! ( v -- ) g4-params 8 + l! ;
: g4-p3! ( v -- ) g4-params 12 + l! ;
: g4-p4! ( v -- ) g4-params 16 + l! ;
: g4-p5! ( v -- ) g4-params 20 + l! ;
: g4-p6! ( v -- ) g4-params 24 + l! ;
: g4-p7! ( v -- ) g4-params 28 + l! ;
: g4-p8! ( v -- ) g4-params 32 + l! ;
: g4-p9! ( v -- ) g4-params 36 + l! ;

\ --- head RMSNorm (attention Q/K) with independent in/out strides ---
: g4-rec-normhead ( ctx pipe xslot wbuf woff yslot rows cols xstride ystride -- ) ( F: eps -- )
  { ctx pipe xs wb wo ys rows cols xs2 ys2 | rm wm }
  rows 0<= cols 0<= or if fdrop exit then
  g4-eps df!
  ctx xs gx-check-slot  ctx ys gx-check-slot
  xs gx-bit to rm
  ys gx-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-HEAD-NORM rm wm TIER-FUSED2 rows cols 1 gx-log-op
  g4-params 64 0 fill
  ctx xs gx-slot-buf g4-h0
  wb g4-h1
  ctx ys gx-slot-buf g4-h2
  0 g4-o0 wo g4-o1 0 g4-o2
  rows g4-p0! cols g4-p1! xs2 g4-p2! ys2 g4-p3!
  g4-eps l@ g4-p4!
  g4-eps 4 + l@ g4-p5!
  ctx pipe g4-handles g4-offsets 3 g4-params 32
  rows 3 + 4 / 128 * 1 1 128 1 1 g4-encode ;

\ --- RoPE NEOX exact (in-place on vec slot; cached binary64 table in g4) ---
: g4-rec-rope ( ctx g4 pipe vslot B heads hd nrot pos0 -- )
  { ctx g4 pipe vs B heads hd nrot pos0 | rm np total }
  nrot 2/ to np
  B heads * np * to total
  total 0<= if exit then
  ctx vs gx-check-slot
  vs gx-bit to rm
  ctx rm rm gx-hazard-check
  ctx G4-OP-ROPE rm rm TIER-FUSED2 B heads np gx-log-op
  g4-params 64 0 fill
  ctx vs gx-slot-buf g4-h0
  g4 G4-OFF-ROPE + @ g4-h1
  0 g4-o0 0 g4-o1
  B g4-p0! heads g4-p1! hd g4-p2! nrot g4-p3!
  hd g4-p4! np g4-p5! pos0 g4-p6!
  ctx pipe g4-handles g4-offsets 2 g4-params 32
  total 1 1 128 1 1 g4-encode ;

\ --- Persistent KV cache write ---
: g4-rec-kvwrite ( ctx g4 pipe layer kslot vslot B slot0 -- )
  { ctx g4 pipe layer ks vs B slot0 | rm wm off kvdim }
  B 0<= if exit then
  ctx ks gx-check-slot  ctx vs gx-check-slot
  ks gx-bit vs gx-bit or to rm
  G4-BIT-KVK g4-bit G4-BIT-KVV g4-bit or to wm
  ctx rm wm gx-hazard-check
  g4 G4-OFF-KVDIM + @ to kvdim
  ctx G4-OP-KV-WRITE rm wm TIER-FUSED2 B kvdim 1 gx-log-op
  g4-params 64 0 fill
  g4 layer g4-layer-off to off
  ctx ks gx-slot-buf g4-h0
  ctx vs gx-slot-buf g4-h1
  g4 G4-OFF-KVK + @ g4-h2
  g4 G4-OFF-KVV + @ g4-h3
  0 g4-o0 0 g4-o1 off g4-o2 off g4-o3
  B g4-p0! kvdim g4-p1! slot0 g4-p2! g4 G4-OFF-CAP + @ g4-p3!
  ctx pipe g4-handles g4-offsets 4 g4-params 16
  B kvdim * 1 1 128 1 1 g4-encode ;

\ --- Causal GQA scores (exact f32 NEON-order dot) ---
: g4-rec-scores ( ctx g4 pipe qslot layer B L0 nh nkv hd qdim -- )
  { ctx g4 pipe qs layer B L0 nh nkv hd qdim | rm wm off kvdim maxv }
  L0 B + to maxv
  g4 G4-OFF-KVDIM + @ to kvdim
  g4 layer g4-layer-off to off
  ctx qs gx-check-slot
  qs gx-bit G4-BIT-KVK g4-bit or to rm
  G4-BIT-PROBS g4-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-SCORES rm wm TIER-FUSED2 B nh maxv gx-log-op
  g4-params 64 0 fill
  ctx qs gx-slot-buf g4-h0
  g4 G4-OFF-KVK + @ g4-h1
  g4 G4-OFF-PROBS + @ g4-h2
  0 g4-o0 off g4-o1 0 g4-o2
  B g4-p0! maxv g4-p1! nh g4-p2! nkv g4-p3!
  hd g4-p4! qdim g4-p5! kvdim g4-p6! $3d800000 g4-p7!
  L0 g4-p8! g4 G4-OFF-CAP + @ g4-p9!
  ctx pipe g4-handles g4-offsets 3 g4-params 48
  maxv B nh * 1 32 1 1 g4-encode ;

\ --- Softmax max stage ---
: g4-rec-smax ( ctx g4 pipe B L0 nh -- )
  { ctx g4 pipe B L0 nh | rm wm }
  G4-BIT-PROBS g4-bit to rm
  G4-BIT-MAX g4-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-SOFTMAX-MAX rm wm TIER-SCALAR B nh 1 gx-log-op
  g4-params 64 0 fill
  g4 G4-OFF-PROBS + @ g4-h0
  g4 G4-OFF-MAXBUF + @ g4-h1
  0 g4-o0 0 g4-o1
  B g4-p0! nh g4-p1! L0 g4-p2! g4 G4-OFF-CAP + @ g4-p3!
  ctx pipe g4-handles g4-offsets 2 g4-params 24
  B nh * 1 1 128 1 1 g4-encode ;

\ --- Softmax exp stage (exact host libm algorithm) ---
: g4-rec-sexp ( ctx g4 pipe B L0 nh -- )
  { ctx g4 pipe B L0 nh | rm wm maxv }
  L0 B + to maxv
  G4-BIT-PROBS g4-bit G4-BIT-MAX g4-bit or to rm
  G4-BIT-EXP g4-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-SOFTMAX-EXP rm wm TIER-SCALAR B nh maxv gx-log-op
  g4-params 64 0 fill
  g4 G4-OFF-PROBS + @ g4-h0
  g4 G4-OFF-MAXBUF + @ g4-h1
  g4 G4-OFF-EXPBUF + @ g4-h2
  0 g4-o0 0 g4-o1 0 g4-o2
  B g4-p0! nh g4-p1! L0 g4-p2! g4 G4-OFF-CAP + @ g4-p3!
  ctx pipe g4-handles g4-offsets 3 g4-params 24
  maxv B nh * 1 32 1 1 g4-encode ;

\ --- Softmax normalization stage ---
: g4-rec-snorm ( ctx g4 pipe B L0 nh -- )
  { ctx g4 pipe B L0 nh | rm wm }
  G4-BIT-EXP g4-bit to rm
  G4-BIT-PROBS g4-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-SOFTMAX-NORM rm wm TIER-SCALAR B nh 1 gx-log-op
  g4-params 64 0 fill
  g4 G4-OFF-EXPBUF + @ g4-h0
  g4 G4-OFF-PROBS + @ g4-h1
  0 g4-o0 0 g4-o1
  B g4-p0! nh g4-p1! L0 g4-p2! g4 G4-OFF-CAP + @ g4-p3!
  ctx pipe g4-handles g4-offsets 2 g4-params 24
  B nh * 1 1 128 1 1 g4-encode ;

\ --- Strict V accumulation (exact f32 FMA chain; incumbent / output-parallel) ---
: (g4-rec-vsum-dispatch) ( ctx g4 pipe2 layer B L0 nh nkv hd qdim outslot mode -- )
  { ctx g4 pipe2 layer B L0 nh nkv hd qdim os mode | rm wm off groups }
  hd 63 + 64 / to groups
  g4 layer g4-layer-off to off
  ctx os gx-check-slot
  G4-BIT-PROBS g4-bit G4-BIT-KVV g4-bit or to rm
  os gx-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-VSUM rm wm TIER-SCALAR B nh hd gx-log-op
  g4-params 64 0 fill
  g4 G4-OFF-PROBS + @ g4-h0
  g4 G4-OFF-KVV + @ g4-h1
  ctx os gx-slot-buf g4-h2
  0 g4-o0 off g4-o1 0 g4-o2
  B g4-p0! nh g4-p1! nkv g4-p2! hd g4-p3!
  qdim g4-p4! g4 G4-OFF-KVDIM + @ g4-p5!
  g4 G4-OFF-CAP + @ g4-p6! L0 g4-p7! groups g4-p8!
  ctx pipe2 g4-handles g4-offsets 3 g4-params 48
  mode MT4-VSUM-OPT = if hd else groups then
  B nh * 1 32 1 1 g4-encode
  mode MT4-VSUM-OPT = if 1 mt4-vsum-opt-calls +! else 1 mt4-vsum-inc-calls +! then ;

: g4-rec-vsum ( ctx g4 pipe layer B L0 nh nkv hd qdim outslot -- )
  { ctx g4 pipe layer B L0 nh nkv hd qdim os | eff usepipe }
  mt4-vsum-selector @ to eff
  eff MT4-VSUM-OPT = if
    B nh nkv hd mt4-vsum-opt-supported? 0= mt4-pipe-vsum-opt @ 0= or if
      MT4-VSUM-INC to eff
      1 mt4-vsum-fallbacks +!
    then
  else
    MT4-VSUM-INC to eff
  then
  eff mt4-vsum-effective !
  eff MT4-VSUM-OPT = if mt4-pipe-vsum-opt @ else pipe then to usepipe
  ctx g4 usepipe layer B L0 nh nkv hd qdim os eff (g4-rec-vsum-dispatch) ;

\ --- Attention sigmoid gate (strict) ---
: g4-rec-gate ( ctx pipe qgslot B nh hd qdim gslot -- )
  { ctx pipe qgs B nh hd qdim gs | rm wm }
  ctx qgs gx-check-slot  ctx gs gx-check-slot
  qgs gx-bit gs gx-bit or to rm
  gs gx-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-ATTN-GATE rm wm TIER-SCALAR B qdim 1 gx-log-op
  g4-params 64 0 fill
  ctx gs gx-slot-buf g4-h0
  ctx qgs gx-slot-buf g4-h1
  ctx gs gx-slot-buf g4-h2
  0 g4-o0 0 g4-o1 0 g4-o2
  B g4-p0! nh g4-p1! hd g4-p2! qdim g4-p3!
  ctx pipe g4-handles g4-offsets 3 g4-params 24
  B qdim * 1 1 128 1 1 g4-encode ;

\ ---------------------------------------------------------------------------
\ Persistent KV ownership helpers (CPU <-> GPU state transitions)
\ ---------------------------------------------------------------------------
: g4-kv-upload-layer ( g4 slot len -- )
  { g4 slot len | bytes off kdst vdst }
  len 0<= if exit then
  mt4-fault-kv-upload @ 0<> if
    s" mt4: injected KV upload failure" exception throw
  then
  g4 G4-OFF-KVK + @ 0= if
    s" mt4: KV buffers not allocated" exception throw
  then
  g4 G4-OFF-KVDIM + @ len * 4 * to bytes
  g4 slot g4-layer-off to off
  g4 G4-OFF-KVK + @ fbm-buffer-contents off + to kdst
  g4 G4-OFF-KVV + @ fbm-buffer-contents off + to vdst
  q35-k-base off + kdst bytes move
  q35-v-base off + vdst bytes move
  1 mt4-kv-uploads +!
  bytes 2 * mt4-kv-upload-bytes +!
  G4-KV-BOTH g4 slot g4-owner! ;

: g4-kv-download-layer ( g4 slot len -- )
  { g4 slot len | bytes off ksrc vsrc }
  len 0<= if exit then
  mt4-fault-kv-download @ 0<> if
    s" mt4: injected KV download failure" exception throw
  then
  g4 G4-OFF-KVK + @ 0= if
    s" mt4: KV buffers not allocated" exception throw
  then
  g4 G4-OFF-KVDIM + @ len * 4 * to bytes
  g4 slot g4-layer-off to off
  g4 G4-OFF-KVK + @ fbm-buffer-contents off + to ksrc
  g4 G4-OFF-KVV + @ fbm-buffer-contents off + to vsrc
  ksrc q35-k-base off + bytes move
  vsrc q35-v-base off + bytes move
  1 mt4-kv-downloads +!
  bytes 2 * mt4-kv-download-bytes +!
  G4-KV-BOTH g4 slot g4-owner! ;

: g4-drain-gx ( -- )
  gx-default-ctx ?dup if
    dup GX-OFF-STATE + @ GX-IDLE = if drop exit then
    { ctx }
    ctx mt-drop-empty-group
    ctx GX-OFF-STATE + @ GX-IDLE = if exit then
    ctx gx-sync
    mt-record-success
    mt-gx-sync-counters
    1 mt-cmd-buffers +!
    1 mt-cmd-commits +!
    1 mt-sync-waits +!
    1 mt-grouped-cmds +!
    ctx gx-clear-stream-state
  then ;

: mt4-kv-sync-all ( -- )
  g4-default-ctx 0= if exit then
  g4-drain-gx
  g4-default-ctx { g4 | len nfull }
  g4 G4-OFF-LEN + @ to len
  g4 G4-OFF-NFULL + @ to nfull
  nfull 0 ?do
    g4 i g4-owner@ G4-KV-GPU = if
      len 0> if g4 i len g4-kv-download-layer then
      G4-KV-CPU g4 i g4-owner!
    else
      g4 i g4-owner@ G4-KV-BOTH = if
        G4-KV-CPU g4 i g4-owner!
      then
    then
  loop ;

: g4-kv-reset-buffers ( g4 -- )
  dup 0= if drop exit then
  { g4 | nclear nfull layer bytes off kptr vptr }
  g4 G4-OFF-NFULL + @ 0<= if exit then
  g4 G4-OFF-LEN + @ g4 G4-OFF-DIRTY + @ max
  g4 G4-OFF-CAP + @ min to nclear
  g4 G4-OFF-NFULL + @ to nfull
  nclear 0> if
    nclear g4 G4-OFF-KVDIM + @ * 4 * to bytes
    nfull 0 ?do
      g4 i g4-layer-off to off
      g4 G4-OFF-KVK + @ fbm-buffer-contents off + to kptr
      g4 G4-OFF-KVV + @ fbm-buffer-contents off + to vptr
      kptr bytes 0 fill
      vptr bytes 0 fill
    loop
    nfull bytes * 2 * mt4-kv-reset-bytes +!
  then
  0 g4 G4-OFF-LEN + !
  0 g4 G4-OFF-DIRTY + !
  nfull 0 ?do G4-KV-CPU g4 i g4-owner! loop ;

: mt4-kv-reset ( -- )
  g4-default-ctx 0= if exit then
  g4-dims-match-model? 0= if
    g4-drain-gx
    g4-default-ctx g4-ctx-destroy
    0 to g4-default-ctx
    exit
  then
  g4-drain-gx
  g4-default-ctx g4-kv-reset-buffers ;

: mt4-kv-invalidate ( -- )
  g4-default-ctx ?dup 0= if exit then
  { g4 | nfull }
  g4 G4-OFF-NFULL + @ to nfull
  nfull 0 ?do G4-KV-INVALID g4 i g4-owner! loop
  0 g4 G4-OFF-LEN + ! ;

\ ---------------------------------------------------------------------------
\ Eligibility + CPU-fallback KV synchronization
\ ---------------------------------------------------------------------------
: mt4-proj-type-ok? ( type -- flag )
  dup 8 = swap 30 = or ;

: mt4-bf16-mode-allowed? ( -- flag )
  mt-bf16-mode @ { bm }
  bm MT-BF16-OFF = if false exit then
  bm MT-BF16-DD-EXP = if false exit then
  bm MT-BF16-F32-EXP = if false exit then
  mt-bf16-bindings-ok? ;

: mt4-sigmoid-mul-ok? ( -- flag )
  action-of op-sigmoid-mul { xt }
  xt s" sigmoid-mul-f32" mt-xt-named? if true exit then
  xt s" sigmoid-mul-f32-forth-neon" mt-xt-named? if true exit then
  xt s" pool-sigmoid-mul" mt-xt-named? if true exit then
  false ;

: mt4-attn-binding-ok? ( -- flag )
  action-of op-attn-cached { xt }
  xt s" causal-gqa-attn-cached-neon-stages" mt-xt-named? if true exit then
  xt s" causal-gqa-attn-cached-f32" mt-xt-named? if true exit then
  xt s" causal-gqa-attn-cached-dotnative" mt-xt-named? if true exit then
  xt s" causal-gqa-attn-cached-neon-gqa3" mt-xt-named? if true exit then
  false ;

: mt4-full-eligible? ( B blk -- flag )
  { B blk | tq tk tv any30 kid }
  mt4-enabled @ 0= if false exit then
  mt-ready @ 0= if false exit then
  mt-device-arith-ok @ 0= if false exit then
  mt-grouping-enabled @ 0= if false exit then
  mt-grp-state @ 0<> if false exit then
  gx-default-ctx 0= if false exit then
  mt-graph-enabled @ MT-GRAPH-REC <> if false exit then
  B 1 < B MT-MAX-QUALIFIED-BATCH > or if false exit then
  blk 0< blk q35-n-layer @ >= or if false exit then
  blk q35-full? 0= if false exit then
  q35-n-full @ 0<= if false exit then
  blk q35-slot q35-n-full @ >= if false exit then
  q35-ready @ 0= if false exit then
  q35-n-kv @ q35-hd @ * q35-kv-dim @ <> if false exit then
  q35-hd @ 256 <> if false exit then
  q35-n-head @ 0<= q35-n-kv @ 0<= or q35-n-head @ q35-n-kv @ mod 0<> or if false exit then
  q35-n-rot @ 0<= q35-n-rot @ 1 and 0<> or q35-n-rot @ q35-hd @ > or if false exit then
  q35m-hooks-active? if false exit then
  mt4-attn-binding-ok? 0= if false exit then
  mt4-sigmoid-mul-ok? 0= if false exit then
  action-of op-matvec-q8_0 ['] (metal-gemv) <> if false exit then
  action-of op-matmul-q8_0 ['] (metal-gemm) <> if false exit then
  mt-rmsnorm-ok? 0= if false exit then
  mt-ffn-silu-ok? 0= if false exit then
  mt-ffn-quant-ok? 0= if false exit then
  mt-vec-add-ok? 0= if false exit then
  mt-kernel-id @ to kid
  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and kid MT-KERN-Q8OPT <> and if false exit then
  blk 2 s" attn_q.weight" q35-ftid brain-tensor-type to tq
  blk 3 s" attn_k.weight" q35-ftid brain-tensor-type to tk
  blk 4 s" attn_v.weight" q35-ftid brain-tensor-type to tv
  tq mt4-proj-type-ok? 0= if false exit then
  tk mt4-proj-type-ok? 0= if false exit then
  tv mt4-proj-type-ok? 0= if false exit then
  tq 30 = tk 30 = or tv 30 = or to any30
  any30 if mt4-bf16-mode-allowed? 0= if false exit then then
  blk 5 s" attn_output.weight" q35-ftid brain-tensor-type 8 <> if false exit then
  blk 8 s" ffn_gate.weight" q35-ftid brain-tensor-type 8 <> if false exit then
  blk 9 s" ffn_up.weight" q35-ftid brain-tensor-type 8 <> if false exit then
  blk 10 s" ffn_down.weight" q35-ftid brain-tensor-type 8 <> if false exit then
  true ;

: mt4-kv-prepare-cpu ( B blk -- )
  { B blk | g4 slot state }
  mt4-enabled @ 0= if exit then
  g4-default-ctx 0= if exit then
  gx-default-ctx 0= if exit then
  g4-dims-match-model? 0= if exit then
  blk q35-full? 0= if exit then
  blk q35-slot to slot
  slot g4-default-ctx G4-OFF-NFULL + @ >= if exit then
  g4-default-ctx to g4
  g4 slot g4-owner@ to state
  state G4-KV-GPU = if
     mt-graph-flush
     g4 slot g4 G4-OFF-LEN + @ g4-kv-download-layer
     G4-KV-CPU g4 slot g4-owner!
  else
     state G4-KV-BOTH = if
        G4-KV-CPU g4 slot g4-owner!
     else
        state G4-KV-INVALID = if
           s" mt4: KV state invalid on CPU fallback" exception throw
        then
     then
  then
  1 mt4-attn-fallbacks +! ;

\ ---------------------------------------------------------------------------
\ Full-attention block execution (single token and batched causal chunk)
\ ---------------------------------------------------------------------------
Variable m4-inp Variable m4-out Variable m4-pos0 Variable m4-B Variable m4-blk
Variable m4-ctx Variable m4-g4 Variable m4-L0 Variable m4-slot
Variable m4-d Variable m4-ff Variable m4-nh Variable m4-nkv Variable m4-hd
Variable m4-qdim Variable m4-kvdim Variable m4-nrot
Variable m4-splits Variable m4-wb Variable m4-wo Variable m4-any-q8
Variable m4-newlen

: m4-setup-dims ( -- )
  g4-default-ctx m4-g4 !
  gx-default-ctx m4-ctx !
  q35-d-model @ m4-d !
  q35-d-ff @ m4-ff !
  q35-n-head @ m4-nh !
  q35-n-kv @ m4-nkv !
  q35-hd @ m4-hd !
  m4-nh @ m4-hd @ * m4-qdim !
  m4-nkv @ m4-hd @ * m4-kvdim !
  q35-n-rot @ m4-nrot !
  m4-blk @ q35-slot m4-slot ! ;

\ R003.G.2C: graph=4 BF16 projection with the a7 kernel (4-bound-buffer
\ form: weights, input slot, output slot, device cascade counters).
: g4-rec-bf16-proj-a7 ( ctx pipe gx gy tx wbuf woff is os B M K -- )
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
  mt-bf16-stats                     gx-handles 3 cells + !
  gxq-woff @                        gx-offsets 0 cells + !
  0                                 gx-offsets 1 cells + !
  0                                 gx-offsets 2 cells + !
  0                                 gx-offsets 3 cells + !
  gx-params 16 0 fill
  gxq-b @ gx-params l!  gxq-m @ gx-params 4 + l!  gxq-k @ gx-params 8 + l!  gxq-m @ gx-params 12 + l!
  gxq-ctx @ GX-OFF-GROUP + @ gxq-pipe @ gx-handles gx-offsets 4 gx-params 16
  gxq-gx @ gxq-gy @ 1 gxq-tx @ 1 1 ['] metal-group-encode catch ?dup if
    >r gxq-ctx @ gx-abort r> throw
  then
  1 gxq-ctx @ GX-OFF-DISPATCHES + +! ;

: m4-proj ( ctx tid M K q8slot bf16slot oslot -- )
  { ctx tid M K q8s bs os | ty wb wo pipe gx gy tx B }
  m4-B @ to B
  tid brain-tensor-type to ty
  ty 8 = if
    tid brain-tensor-data drop M K mt-resolve-weight to wo to wb
    B M K mt-select-dispatch-k to tx to gy to gx to pipe
    ctx pipe gx gy tx wb wo q8s os B M K gx-rec-q8-proj
    1 mt-gpu-calls +!
    B 1 = if 1 mt-gemv-calls +! else 1 mt-gemm-calls +! then
    B mt-gpu-token-projections +!
  else
    ty 30 = if
      tid brain-tensor-data drop M K mt-resolve-weight-bf16 to wo to wb
      B M mt-select-dispatch-bf16 to tx to gy to gx to pipe
      mt-bf16-nbuf @ 4 = if
        ctx pipe gx gy tx wb wo bs os B M K g4-rec-bf16-proj-a7
      else
        ctx pipe gx gy tx wb wo bs os B M K gx-rec-bf16-proj
      then
      1 mt-bf16-gpu-calls +!
      B 1 = if 1 mt-bf16-gemv-calls +! else 1 mt-bf16-gemm-calls +! then
    else
      s" mt4: unsupported attention projection type" exception throw
    then
  then ;

: m4-tap ( ctx tap slot rowlen -- )
  { ctx tap slot rowlen }
  ctx tap slot m4-B @ rowlen m4-blk @ m4-pos0 @ 13 true mt-tap-maybe-split if
    1 m4-splits +!
  then ;

: m4-encode-qnorm ( -- )
  m4-blk @ 6 s" attn_q_norm.weight" q35-ftid brain-tensor-data drop
    m4-hd @ mt-resolve-weight-f32 m4-wo ! m4-wb !
  m4-ctx @ mt4-pipe-normhead @ GX-SLOT-PRE0 m4-wb @ m4-wo @ GX-SLOT-GATED
    m4-B @ m4-nh @ * m4-hd @ 2 m4-hd @ * m4-hd @ q35-eps f@
    g4-rec-normhead ;

: m4-encode-knorm ( -- )
  m4-blk @ 7 s" attn_k_norm.weight" q35-ftid brain-tensor-data drop
    m4-hd @ mt-resolve-weight-f32 m4-wo ! m4-wb !
  m4-ctx @ mt4-pipe-normhead @ GX-SLOT-PRE1 m4-wb @ m4-wo @ GX-SLOT-QK
    m4-B @ m4-nkv @ * m4-hd @ m4-hd @ m4-hd @ q35-eps f@
    g4-rec-normhead ;

: m4-encode-attn ( -- )
  m4-encode-qnorm
  m4-encode-knorm
  m4-ctx @ m4-g4 @ mt4-pipe-rope @ GX-SLOT-GATED
    m4-B @ m4-nh @ m4-hd @ m4-nrot @ m4-pos0 @ g4-rec-rope
  m4-ctx @ m4-g4 @ mt4-pipe-rope @ GX-SLOT-QK
    m4-B @ m4-nkv @ m4-hd @ m4-nrot @ m4-pos0 @ g4-rec-rope
  m4-ctx @ m4-g4 @ mt4-pipe-kvwrite @ m4-slot @
    GX-SLOT-QK GX-SLOT-PRE2 m4-B @ m4-L0 @ g4-rec-kvwrite
  m4-ctx @ m4-g4 @ mt4-pipe-scores @ GX-SLOT-GATED m4-slot @
    m4-B @ m4-L0 @ m4-nh @ m4-nkv @ m4-hd @ m4-qdim @ g4-rec-scores
  m4-ctx @ m4-g4 @ mt4-pipe-max @ m4-B @ m4-L0 @ m4-nh @ g4-rec-smax
  m4-ctx @ m4-g4 @ mt4-pipe-exp @ m4-B @ m4-L0 @ m4-nh @ g4-rec-sexp
  m4-ctx @ m4-g4 @ mt4-pipe-norm @ m4-B @ m4-L0 @ m4-nh @ g4-rec-snorm
  m4-ctx @ m4-g4 @ mt4-pipe-vsum @ m4-slot @
    m4-B @ m4-L0 @ m4-nh @ m4-nkv @ m4-hd @ m4-qdim @ GX-SLOT-GATED
    g4-rec-vsum
  m4-ctx @ mt4-pipe-gate @ GX-SLOT-PRE0
    m4-B @ m4-nh @ m4-hd @ m4-qdim @ GX-SLOT-GATED g4-rec-gate
  m4-ctx @ GX-TAP-ATTN-GATED GX-SLOT-GATED m4-qdim @ m4-tap ;

: m4-encode-post ( -- )
  m4-ctx @ mt-pipe-quant-q8 GX-SLOT-GATED GX-SLOT-IN-Q8
    m4-B @ m4-qdim @ * gx-rec-quant-q8
  m4-ctx @ m4-blk @ 5 s" attn_output.weight" q35-ftid
    m4-d @ m4-qdim @ GX-SLOT-IN-Q8 GX-SLOT-NORM GX-SLOT-OUT m4-proj
  m4-ctx @ GX-TAP-PRE-RES1 GX-SLOT-OUT m4-d @ m4-tap
  m4-ctx @ mt-pipe-vec-add GX-SLOT-X GX-SLOT-OUT GX-SLOT-RES
    m4-B @ m4-d @ * gx-rec-vec-add
  m4-ctx @ GX-TAP-POST-RES1 GX-SLOT-RES m4-d @ m4-tap
  m4-blk @ 1 s" post_attention_norm.weight" q35-ftid brain-tensor-data drop
    m4-d @ mt-resolve-weight-f32 m4-wo ! m4-wb !
  m4-ctx @ mt-pipe-rmsnorm GX-SLOT-RES 0 m4-wb @ m4-wo @ GX-SLOT-NORM
    m4-B @ m4-d @ q35-eps f@ gx-rec-rmsnorm
  m4-ctx @ GX-TAP-POST-NORM GX-SLOT-NORM m4-d @ m4-tap
  m4-ctx @ mt-pipe-quant-q8 GX-SLOT-NORM GX-SLOT-IN-Q8
    m4-B @ m4-d @ * gx-rec-quant-q8
  m4-ctx @ m4-blk @ 9 s" ffn_up.weight" q35-ftid
    m4-ff @ m4-d @ GX-SLOT-IN-Q8 GX-SLOT-NORM GX-SLOT-UP m4-proj
  m4-ctx @ m4-blk @ 8 s" ffn_gate.weight" q35-ftid
    m4-ff @ m4-d @ GX-SLOT-IN-Q8 GX-SLOT-NORM GX-SLOT-GATE m4-proj
  m4-ctx @ mt-pipe-silu-exact GX-SLOT-GATE GX-SLOT-UP GX-SLOT-SWIGLU
    m4-B @ m4-ff @ * gx-rec-silu-mul
  m4-ctx @ GX-TAP-SWIGLU GX-SLOT-SWIGLU m4-ff @ m4-tap
  m4-ctx @ mt-pipe-quant-q8 GX-SLOT-SWIGLU GX-SLOT-SWIGLU-Q8
    m4-B @ m4-ff @ * gx-rec-quant-q8
  m4-ctx @ m4-blk @ 10 s" ffn_down.weight" q35-ftid
    m4-d @ m4-ff @ GX-SLOT-SWIGLU-Q8 GX-SLOT-NORM GX-SLOT-OUT m4-proj
  m4-ctx @ GX-TAP-PRE-RES2 GX-SLOT-OUT m4-d @ m4-tap
  m4-ctx @ mt-pipe-vec-add GX-SLOT-RES GX-SLOT-OUT GX-SLOT-X
    m4-B @ m4-d @ * gx-rec-vec-add
  m4-ctx @ GX-TAP-POST-RES2 GX-SLOT-X m4-d @ m4-tap ;

: (m4-encode-full) ( -- )
  m4-setup-dims
  m4-blk @ 0 s" attn_norm.weight" q35-ftid brain-tensor-data drop
    m4-d @ mt-resolve-weight-f32 m4-wo ! m4-wb !
  m4-ctx @ mt-pipe-rmsnorm GX-SLOT-X 0 m4-wb @ m4-wo @ GX-SLOT-NORM
    m4-B @ m4-d @ q35-eps f@ gx-rec-rmsnorm
  m4-ctx @ GX-TAP-ATTN-NORM GX-SLOT-NORM m4-d @ m4-tap
  0 m4-any-q8 !
  m4-blk @ 2 s" attn_q.weight" q35-ftid brain-tensor-type 8 = if 1 m4-any-q8 ! then
  m4-blk @ 3 s" attn_k.weight" q35-ftid brain-tensor-type 8 = if 1 m4-any-q8 ! then
  m4-blk @ 4 s" attn_v.weight" q35-ftid brain-tensor-type 8 = if 1 m4-any-q8 ! then
  m4-any-q8 @ if
    m4-ctx @ mt-pipe-quant-q8 GX-SLOT-NORM GX-SLOT-IN-Q8
      m4-B @ m4-d @ * gx-rec-quant-q8
  then
  m4-ctx @ m4-blk @ 2 s" attn_q.weight" q35-ftid
    m4-qdim @ 2 * m4-d @ GX-SLOT-IN-Q8 GX-SLOT-NORM GX-SLOT-PRE0 m4-proj
  m4-ctx @ m4-blk @ 3 s" attn_k.weight" q35-ftid
    m4-kvdim @ m4-d @ GX-SLOT-IN-Q8 GX-SLOT-NORM GX-SLOT-PRE1 m4-proj
  m4-ctx @ m4-blk @ 4 s" attn_v.weight" q35-ftid
    m4-kvdim @ m4-d @ GX-SLOT-IN-Q8 GX-SLOT-NORM GX-SLOT-PRE2 m4-proj
  m4-encode-attn
  mt4-fault-attn-mid @ 0<> if
    s" mt4: injected mid-attention failure" exception throw
  then
  m4-encode-post ;

: mt4-commit-kv-meta ( -- )
  m4-B @ 0 ?do
    m4-pos0 @ i + q35-pos-base m4-L0 @ i + cells + !
  loop
  m4-L0 @ m4-B @ + dup m4-newlen ! q35-kv-len-v !
  m4-newlen @ q35-kv-dirty @ max q35-kv-dirty !
  m4-newlen @ m4-g4 @ G4-OFF-LEN + !
  m4-newlen @ m4-g4 @ G4-OFF-DIRTY + @ max m4-g4 @ G4-OFF-DIRTY + !
  G4-KV-GPU m4-g4 @ m4-slot @ g4-owner!
  m4-B @ mt4-kv-writes +! ;

: mt4-full-attn-common ( inp out pos0 B blk -- handled? )
  { inp out pos0 B blk | ctx g4 slot L0 owner have-open }
  mt4-enabled @ 0= if false exit then
  B blk mt4-full-eligible? 0= if
    B blk mt4-kv-prepare-cpu
    false exit
  then
  inp m4-inp ! out m4-out ! pos0 m4-pos0 ! B m4-B ! blk m4-blk !
  g4-default-ensure
  g4-default-ctx to g4
  gx-default-ctx to ctx
  blk q35-slot to slot
  q35-kv-len-v @ to L0
  L0 B + g4 G4-OFF-CAP + @ > if
    s" q35: KV capacity exhausted" exception throw
  then
  L0 0> if
    q35-pos-base L0 1- cells + @ pos0 >= if
      s" q35: KV positions must increase strictly" exception throw
    then
  else
    pos0 0< if s" q35: negative KV position" exception throw then
  then
  slot m4-slot ! L0 m4-L0 ! g4 m4-g4 ! ctx m4-ctx !
  g4 slot g4-owner@ to owner
  owner G4-KV-INVALID = if s" mt4: KV state invalid" exception throw then
  ctx GX-OFF-DEFERRED + @ 0<> ctx GX-OFF-X-VALID + @ 0<> and
  ctx GX-OFF-X-HOST + @ inp = and
  ctx GX-OFF-X-B + @ B = and
  ctx GX-OFF-STATE + @ GX-OPEN = and to have-open
  have-open 0= if
     mt-graph-flush
     ctx B mt-ensure-layer-slots
     owner G4-KV-CPU = L0 0> and if
        g4 slot L0 g4-kv-upload-layer
     then
     ctx GX-SLOT-X inp B q35-d-model @ * 4 * gx-upload-slot
     1 mt-input-uploads +!
     1 ctx GX-OFF-X-VALID + !
     inp ctx GX-OFF-X-HOST + !
     B ctx GX-OFF-X-B + !
     q35-d-model @ ctx GX-OFF-X-D + !
     ctx 13 gx-begin
  else
     owner G4-KV-CPU = L0 0> and if
        1 mt4-attn-fallbacks +!
        false exit
     then
  then
  ctx GX-OFF-STATE + @ GX-OPEN <> if
     s" mt4: context not open before attention" exception throw
  then
  0 m4-splits !
  ['] (m4-encode-full) catch ?dup if
     >r ctx gx-abort
     mt4-kv-invalidate
     r> throw
  then
  1 ctx GX-OFF-X-VALID + !
  out ctx GX-OFF-X-HOST + !
  B ctx GX-OFF-X-B + !
  q35-d-model @ ctx GX-OFF-X-D + !
  1 ctx GX-OFF-DEFERRED + !
  mt4-commit-kv-meta
  1 mt4-attn-blocks +!
  B 1 > if 1 mt4-attn-batch-blocks +! then
  1 mt-gx-chains +!
  m4-splits @ mt4-tap-splits +!
  m4-splits @ 0= if 1 mt-gx-saved-waits +! then
  true ;

: mt4-full-attn-block ( inp out pos blk -- handled? )
  { inp out pos blk }
  inp out pos 1 blk mt4-full-attn-common ;

: mt4-full-attn-batch-block ( inp out pos0 B blk -- handled? )
  { inp out pos0 B blk }
  inp out pos0 B blk mt4-full-attn-common ;

\ ---------------------------------------------------------------------------
\ Graph selector / lifecycle integration (non-archived top-level hooks)
\ ---------------------------------------------------------------------------
0 Value mt4-old-exec-id
0 Value mt4-old-graph-mode$
0 Value mt4-old-graph-off
0 Value mt4-old-graph-ffn
0 Value mt4-old-graph-layer
0 Value mt4-old-graph-rec
0 Value mt4-old-use-metal
0 Value mt4-old-overlay-q8
Variable mt4-release-prev 0 mt4-release-prev !
Variable mt4-selected 0 mt4-selected !
0 Value mt4-old-use-portable
0 Value mt4-old-use-native

' mt-exec-id to mt4-old-exec-id
' metal-graph-mode$ to mt4-old-graph-mode$
' metal-use-graph-off to mt4-old-graph-off
' metal-use-graph-ffn to mt4-old-graph-ffn
' metal-use-graph-layer to mt4-old-graph-layer
' metal-use-graph-rec to mt4-old-graph-rec
' forthbrain-use-metal to mt4-old-use-metal
' forthbrain-use-portable to mt4-old-use-portable
' forthbrain-use-native to mt4-old-use-native
' mt-overlay-q8 to mt4-old-overlay-q8

: mt4-exec-id ( -- u )
  mt4-enabled @ 0= if mt4-old-exec-id execute exit then
  mt4-old-exec-id execute 1 mt-hash-step mt4-vsum-selector @ mt-hash-step $4d344431 mt-hash-step ;

: mt4-install-hooks ( -- )
  ['] mt4-full-attn-block is op-full-attn-block
  ['] mt4-full-attn-batch-block is op-full-attn-batch-block
  ['] mt4-kv-reset is op-kv-state-reset
  ['] mt4-kv-invalidate is op-kv-state-invalidate
  ['] mt4-exec-id is op-backend-exec-id ;

: mt4-clear-hooks ( -- )
  ['] op-full-attn-block-none is op-full-attn-block
  ['] op-full-attn-batch-block-none is op-full-attn-batch-block
  ['] noop is op-kv-state-reset
  ['] noop is op-kv-state-invalidate
  mt4-old-exec-id is op-backend-exec-id ;

: mt4-backend-release ( -- )
  g4-default-ctx ?dup if
    ['] g4-drain-gx catch drop
    g4-ctx-destroy
    0 to g4-default-ctx
  then
  g4-release-pipelines
  mt4-release-prev @ execute ;
: mt4-wrap-release ( -- )
  action-of fb-backend-release ['] mt4-backend-release <> if
    action-of fb-backend-release mt4-release-prev !
    ['] mt4-backend-release is fb-backend-release
  then ;

: mt4-deactivate ( -- )
  mt4-enabled @ 0= if exit then
  mt4-kv-sync-all
  g4-default-ctx ?dup if g4-ctx-destroy 0 to g4-default-ctx then
  0 mt4-enabled !
  0 mt4-selected !
  mt4-clear-hooks ;

: mt4-soft-deactivate ( -- )
  mt4-enabled @ 0= if exit then
  ['] mt4-kv-sync-all catch drop
  g4-default-ctx ?dup if g4-ctx-destroy 0 to g4-default-ctx then
  0 mt4-enabled ! ;

: metal-use-graph-full ( -- )
  mt4-old-graph-rec execute
  1 mt4-enabled !
  1 mt4-selected !
  mt4-wrap-release
  mt4-install-hooks
  g4-ensure-pipelines ;

: metal-use-graph-off ( -- )   mt4-deactivate mt4-old-graph-off execute ;
: metal-use-graph-ffn ( -- )   mt4-deactivate mt4-old-graph-ffn execute ;
: metal-use-graph-layer ( -- ) mt4-deactivate mt4-old-graph-layer execute ;
: metal-use-graph-rec ( -- )   mt4-deactivate mt4-old-graph-rec execute ;
: metal-use-graph-on ( -- )    metal-use-graph-ffn ;

: metal-graph-mode$ ( -- a u )
  mt4-enabled @ if s" attn-full" exit then
  mt4-old-graph-mode$ execute ;

: mt4-env-graph4? ( -- flag )
  s" FORTHBRAIN_METAL_GRAPH" getenv dup 0= if 2drop false exit then
  { a u }
  a u s" 4" str= if true exit then
  a u s" attn" str= if true exit then
  a u s" full-attention" str= if true exit then
  a u s" attn-full" str= if true exit then
  false ;

: mt-overlay-q8 ( -- )
  mt4-old-overlay-q8 execute
  mt4-enabled @ mt4-selected @ or if
    mt4-wrap-release
    mt4-install-hooks
    g4-ensure-pipelines
  then ;

: forthbrain-use-metal ( -- )
  mt4-old-use-metal execute
  mt4-wrap-release
  mt4-env-graph4? mt4-selected @ or if
    metal-use-graph-full
  else
    mt4-enabled @ if
      mt4-wrap-release
      mt4-install-hooks
      g4-ensure-pipelines
    then
  then ;

: forthbrain-use-portable ( -- )
  mt4-soft-deactivate
  mt4-old-use-portable execute ;

: forthbrain-use-native ( -- )
  mt4-soft-deactivate
  mt4-old-use-native execute ;

\ Statistics accessors (for CLI / server diagnostics)
: mt4-stat-enabled ( -- n ) mt4-enabled @ ;
: mt4-stat-selected ( -- n ) mt4-selected @ ;
: mt4-stat-attn-blocks ( -- n ) mt4-attn-blocks @ ;
: mt4-stat-attn-batch-blocks ( -- n ) mt4-attn-batch-blocks @ ;
: mt4-stat-attn-fallbacks ( -- n ) mt4-attn-fallbacks @ ;
: mt4-stat-kv-uploads ( -- n ) mt4-kv-uploads @ ;
: mt4-stat-kv-downloads ( -- n ) mt4-kv-downloads @ ;
: mt4-stat-kv-upload-bytes ( -- n ) mt4-kv-upload-bytes @ ;
: mt4-stat-kv-download-bytes ( -- n ) mt4-kv-download-bytes @ ;
: mt4-stat-kv-writes ( -- n ) mt4-kv-writes @ ;
: mt4-stat-kv-reset-bytes ( -- n ) mt4-kv-reset-bytes @ ;
: mt4-stat-rope-build-us ( -- n ) mt4-rope-build-us @ ;
: mt4-stat-tap-splits ( -- n ) mt4-tap-splits @ ;
: mt4-stat-vsum-opt-calls ( -- n ) mt4-vsum-opt-calls @ ;
: mt4-stat-vsum-inc-calls ( -- n ) mt4-vsum-inc-calls @ ;
: mt4-stat-vsum-fallbacks ( -- n ) mt4-vsum-fallbacks @ ;
: mt4-stat-vsum-selector ( -- n ) mt4-vsum-selector @ ;
: mt4-stat-vsum-effective ( -- n ) mt4-vsum-effective @ ;
: g4-default-kv-bytes ( -- n )
  g4-default-ctx ?dup if
    dup G4-OFF-KVK-BYTES + @ swap G4-OFF-KVV-BYTES + @ +
  else 0 then ;
: g4-default-scratch-bytes ( -- n )
  g4-default-ctx ?dup if
    dup G4-OFF-PROBS-BYTES + @ over G4-OFF-EXP-BYTES + @ +
    over G4-OFF-MAX-BYTES + @ + swap G4-OFF-ROPE-BYTES + @ +
  else 0 then ;
: g4-default-len ( -- n ) g4-default-ctx ?dup if G4-OFF-LEN + @ else 0 then ;
: g4-default-cap ( -- n ) g4-default-ctx ?dup if G4-OFF-CAP + @ else 0 then ;
: mt4-stat-kv-allocated-bytes ( -- n ) g4-default-kv-bytes ;
: mt4-stat-scratch-allocated-bytes ( -- n ) g4-default-scratch-bytes ;
: mt4-stat-kv-populated-bytes ( -- n )
  g4-default-ctx 0= if 0 exit then
  g4-default-ctx { g4 }
  g4 G4-OFF-LEN + @ g4 G4-OFF-KVDIM + @ * 8 * ;

: mt4-full-attn-loaded ( -- ) ;
[THEN]
