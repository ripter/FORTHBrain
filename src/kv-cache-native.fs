require backends.fs
s" forthbrain-use-native" find-name 0= [IF]
\ FORTHBrain Experiment 007D — Native Cached Attention Candidates & Integration
\
\ Provides three native cached attention candidates sharing the exact `op-attn-cached`
\ stack contract `( Q K-layer V-layer out pos nh nkv hd sbuf -- )` while preserving
\ Experiment 007C's portable `causal-gqa-attn-cached-f32` completely intact:
\
\   Candidate A: causal-gqa-attn-cached-dotnative
\     Reuses Experiment 001's existing `dot-forth-native` for QK^T scoring inside
\     ordinary Forth loops (retaining portable softmax & V-accumulation).
\
\   Candidate B: causal-gqa-attn-cached-neon-stages
\     Forth-authored ARM64 NEON per-head QK^T scoring (`attn-scores-1h-forth-neon`,
\     keeping Q[0..63] hot in v16..v31) + verified Forth `softmax-f32` + Forth-authored
\     ARM64 NEON V-accumulation (`attn-vsum-1h-forth-neon`, keeping out[0..63] hot in v16..v31).
\
\   Candidate C: causal-gqa-attn-cached-neon-gqa3
\     Forth-authored ARM64 NEON shared GQA 3:1 scoring & V-accumulation (`attn-scores-gqa3-forth-neon`
\     and `attn-vsum-gqa3-forth-neon`, loading each cached K/V position ONCE per 3 query heads;
\     falls back cleanly to Candidate B when nh/nkv != 3 or hd != 64).
\
\ Note: Changing `op-attn-cached` is tracked automatically by `kv-sig` in `src/kv-cache.fs`!

require kv-cache.fs
require model-native.fs
require arm64/bind.fs
require arm64/bind-attn-cached.fs

\ Prewarm all native attention libcc bindings on the main thread (n_valid=0 safe no-op)
0 0 0 dot-forth-native fdrop
0 0 0 0 0 64 0e attn-scores-1h-forth-neon
0 0 0 0 0 0     attn-vsum-1h-forth-neon
0 0 0 0 0 0 0 64 0e attn-scores-gqa3-forth-neon
0 0 0 0 0 0 0 64    attn-vsum-gqa3-forth-neon

\ ---------------------------------------------------------------------------
\ Candidate A: Reuse Exp 001 `dot-forth-native` for QK^T scoring
\ ---------------------------------------------------------------------------
: causal-gqa-attn-cached-dotnative ( Q Kl Vl out pos nh nkv hd sbuf -- )
  { Q Kl Vl out pos nh nkv hd sbuf }
  nh nkv / { grp }
  nkv hd * 4 * { kv-stride }
  hd 4 *       { hd-bytes }
  pos 1+       { nvalid }
  1e hd s>f fsqrt f/ { F: scale }
  nh 0 ?do
    i { h }
    h grp / { hkv }
    Q h hd-bytes * + { qptr }
    kv-t0
    nvalid 0 do
      Kl i kv-stride * +  hkv hd-bytes * + { kptr }
      qptr kptr hd dot-forth-native scale f*
      sbuf i 4 * + sf!
    loop
    kv-prof-dot-us kv-t+
    kv-t0
    sbuf sbuf nvalid softmax-f32
    kv-prof-sm-us kv-t+
    kv-t0
    out h hd-bytes * + { optr }
    optr hd-bytes 0 fill
    nvalid 0 do
      sbuf i 4 * + sf@ { F: prob }
      Vl i kv-stride * +  hkv hd-bytes * + { vptr }
      hd 0 do
        optr i 4 * + sf@  vptr i 4 * + sf@ prob f* f+
        optr i 4 * + sf!
      loop
    loop
    kv-prof-vsum-us kv-t+
  loop ;

\ ---------------------------------------------------------------------------
\ Candidate B: Forth-authored ARM64 NEON per-head QK^T + V-sum stages
\ ---------------------------------------------------------------------------
: causal-gqa-attn-cached-neon-stages ( Q Kl Vl out pos nh nkv hd sbuf -- )
  { Q Kl Vl out pos nh nkv hd sbuf }
  nh nkv / { grp }
  nkv hd * 4 * { kv-stride }
  hd 4 *       { hd-bytes }
  pos 1+       { nvalid }
  1e hd s>f fsqrt f/ { F: scale }
  nh 0 ?do
    i { h }
    h grp / { hkv }
    kv-t0
    Q h hd-bytes * +
    Kl hkv hd-bytes * +
    sbuf nvalid kv-stride hd scale attn-scores-1h-forth-neon
    kv-prof-dot-us kv-t+
    kv-t0
    sbuf sbuf nvalid softmax-f32
    kv-prof-sm-us kv-t+
    kv-t0
    sbuf
    Vl hkv hd-bytes * +
    out h hd-bytes * +
    nvalid kv-stride hd attn-vsum-1h-forth-neon
    kv-prof-vsum-us kv-t+
  loop ;

\ ---------------------------------------------------------------------------
\ Candidate C: Forth-authored ARM64 NEON shared GQA 3:1 processing
\ Requires sbuf capacity >= 3 * nvalid * 4 bytes (guaranteed by kv-alloc).
\ ---------------------------------------------------------------------------
: causal-gqa-attn-cached-neon-gqa3 ( Q Kl Vl out pos nh nkv hd sbuf -- )
  { Q Kl Vl out pos nh nkv hd sbuf }
  nh nkv / { grp }
  grp 3 <> hd 64 <> or if
    Q Kl Vl out pos nh nkv hd sbuf causal-gqa-attn-cached-neon-stages exit
  then
  nkv hd * 4 * { kv-stride }
  hd 4 *       { hd-bytes }
  pos 1+       { nvalid }
  nvalid 4 *   { sb-stride }
  sbuf                 { s0 }
  sbuf sb-stride +     { s1 }
  sbuf sb-stride 2 * + { s2 }
  1e hd s>f fsqrt f/ { F: scale }
  nkv 0 ?do
    i { hkv }
    hkv 3 * { h0 }
    kv-t0
    Q h0 hd-bytes * +
    Kl hkv hd-bytes * +
    s0 s1 s2 nvalid kv-stride hd scale attn-scores-gqa3-forth-neon
    kv-prof-dot-us kv-t+
    kv-t0
    s0 s0 nvalid softmax-f32
    s1 s1 nvalid softmax-f32
    s2 s2 nvalid softmax-f32
    kv-prof-sm-us kv-t+
    kv-t0
    s0 s1 s2
    Vl hkv hd-bytes * +
    out h0 hd-bytes * +
    nvalid kv-stride hd attn-vsum-gqa3-forth-neon
    kv-prof-vsum-us kv-t+
  loop ;

\ Convenience interactive selectors respecting quiescent-boundary policy
: attn-use-portable ( -- )
  ?matvec-quiescent
  ['] causal-gqa-attn-cached-f32 is op-attn-cached ;

: attn-use-dotnative ( -- )
  ?matvec-quiescent
  ['] causal-gqa-attn-cached-dotnative is op-attn-cached ;

: attn-use-neon-stages ( -- )
  ?matvec-quiescent
  ['] causal-gqa-attn-cached-neon-stages is op-attn-cached ;

: attn-use-neon-gqa3 ( -- )
  ?matvec-quiescent
  ['] causal-gqa-attn-cached-neon-gqa3 is op-attn-cached ;

\ Explicit full-stack selectors (Experiment 008B remediation):
\   - `forthbrain-use-portable` activates every required portable Forth numerical
\     implementation across model GEMVs, quantizers, cached/uncached attention,
\     normalization, RoPE, SwiGLU, transformer block, and LM head.
\   - `forthbrain-use-native` activates the default native ARM64 model + NEON cached
\     attention stack while preserving narrower selectors (`model-use-*`, `attn-use-*`)
\     for partial or user-defined operation replacement.
\ Both interact automatically with `kv-sig` / `?kv-valid` cache validity checks.
: forthbrain-use-portable ( -- )
  ?matvec-quiescent
  model-use-portable
  attn-use-portable
  ['] rms-norm-f32              is op-rmsnorm
  ['] rope-norm-f32             is op-rope
  ['] silu-mul-f32              is op-silu-mul
  ['] causal-gqa-attn-f32       is op-attn
  ['] transformer-block-forward is op-transformer-block
  ['] transformer-block-cached  is op-transformer-block-cached
  ['] model-lm-head-one         is op-lm-head ;

: forthbrain-use-native ( -- )
  ?matvec-quiescent
  model-use-native
  attn-use-neon-stages ;

: forthbrain-ops-info ( -- )
  model-ops-info
  ."   op-attn-cached -> " action-of op-attn-cached .xt-name cr
  ."   op-attn        -> " action-of op-attn        .xt-name cr
  ."   op-rmsnorm     -> " action-of op-rmsnorm     .xt-name cr
  ."   op-rope        -> " action-of op-rope        .xt-name cr
  ."   op-silu-mul    -> " action-of op-silu-mul    .xt-name cr
  ."   op-block       -> " action-of op-transformer-block        .xt-name cr
  ."   op-block-kv    -> " action-of op-transformer-block-cached .xt-name cr
  ."   op-lm-head     -> " action-of op-lm-head     .xt-name cr ;


\ Register Apple attention candidates when the native attention module is loaded.
' causal-gqa-attn-cached-f32          s" apple.attn.portable"   s" attn.cached.f32" s" arm64" 3 backend-register
' causal-gqa-attn-cached-dotnative    s" apple.attn.dotnative"  s" attn.cached.f32" s" arm64" 2 backend-register
' causal-gqa-attn-cached-neon-stages  s" apple.attn.neon"       s" attn.cached.f32" s" arm64" 0 backend-register
' causal-gqa-attn-cached-neon-gqa3    s" apple.attn.gqa3"       s" attn.cached.f32" s" arm64" 1 backend-register

[THEN]
