s" causal-gqa-attn-cached-neon-stages" find-name 0= [IF]
\ FORTHBrain Experiment 009H — Architecture-independent native cached attention candidates.
\
\ Reuses the verified Experiment 007D Forth-authored ARM64 NEON cached attention kernels
\ (`src/arm64/bind-attn-cached.fs` and `src/arm64/bind.fs`) against the shared
\ `src/attn-cached.fs` contract without loading SmolLM2 `kv-cache.fs` or `model-forward.fs`.

[defined] op-attn-cached [IF] [ELSE] require attn-cached.fs [THEN]
require arm64/bind.fs
require arm64/bind-attn-cached.fs

\ Prewarm libcc bindings on the main thread (n_valid=0 safe no-op)
0 0 0 dot-forth-native fdrop
0 0 0 0 0 64 0e attn-scores-1h-forth-neon
0 0 0 0 0 0     attn-vsum-1h-forth-neon
0 0 0 0 0 0 0 64 0e attn-scores-gqa3-forth-neon
0 0 0 0 0 0 0 64    attn-vsum-gqa3-forth-neon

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
    nvalid 0 do
      Kl i kv-stride * +  hkv hd-bytes * + { kptr }
      qptr kptr hd dot-forth-native scale f*
      sbuf i 4 * + sf!
    loop
    sbuf sbuf nvalid softmax-f32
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
  loop ;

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
    Q h hd-bytes * +
    Kl hkv hd-bytes * +
    sbuf nvalid kv-stride hd scale attn-scores-1h-forth-neon
    sbuf sbuf nvalid softmax-f32
    sbuf
    Vl hkv hd-bytes * +
    out h hd-bytes * +
    nvalid kv-stride hd attn-vsum-1h-forth-neon
  loop ;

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
    Q h0 hd-bytes * +
    Kl hkv hd-bytes * +
    s0 s1 s2 nvalid kv-stride hd scale attn-scores-gqa3-forth-neon
    s0 s0 nvalid softmax-f32
    s1 s1 nvalid softmax-f32
    s2 s2 nvalid softmax-f32
    s0 s1 s2
    Vl hkv hd-bytes * +
    out h0 hd-bytes * +
    nvalid kv-stride hd attn-vsum-gqa3-forth-neon
  loop ;

' causal-gqa-attn-cached-f32          s" apple.attn.portable"   s" attn.cached.f32" s" arm64" 3 backend-register drop
' causal-gqa-attn-cached-dotnative    s" apple.attn.dotnative"  s" attn.cached.f32" s" arm64" 2 backend-register drop
' causal-gqa-attn-cached-neon-stages  s" apple.attn.neon"       s" attn.cached.f32" s" arm64" 0 backend-register drop
' causal-gqa-attn-cached-neon-gqa3    s" apple.attn.gqa3"       s" attn.cached.f32" s" arm64" 1 backend-register drop
[THEN]
