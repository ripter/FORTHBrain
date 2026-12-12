\ FORTHBrain Experiment 006 — Portable Forth Transformer Numerical Primitives
\
\ All floating-point inputs and outputs are contiguous IEEE binary32 (sf@ / sf!).
\ Intermediate reductions execute in IEEE binary64 on the Gforth FP stack.
\
\ Primitives:
\   rms-norm-f32       ( x w y n -- ) ( F: eps -- )
\   rope-norm-f32      ( vec n-head head-dim pos -- ) ( F: freq-base -- )
\   softmax-f32        ( x y n -- )
\   silu-mul-f32       ( gate up dst n -- )
\   vec-add-f32        ( a b dst n -- )
\   causal-gqa-attn-f32 ( Q K V out seq n-head n-head-kv head-dim scores-buf -- )
\
\ Replaceable deferred boundaries (Standard Forth DEFER):
\   op-rmsnorm, op-rope, op-silu-mul, op-attn

require dot-product.fs

\ --- RMSNorm: y[i] = x[i] * (1 / sqrt(mean(x^2) + eps)) * w[i] ---
: rms-norm-f32 ( x w y n -- ) ( F: eps -- )
  { x w y n }
  n 0 <= if fdrop exit then
  0e
  n 0 do
    x i 4 * + sf@ fdup f* f+
  loop
  n s>f f/ f+ fsqrt 1e fswap f/   ( F: inv_rms )
  n 0 do
    x i 4 * + sf@ fover f* w i 4 * + sf@ f*
    y i 4 * + sf!
  loop
  fdrop ;

\ --- GGML-execution-matched RMSNorm (selectable, not the default reference) ---
\ GGML's RMS_NORM node stores x*scale as FP32 and the following MUL node multiplies
\ by w, so two FP32 roundings occur. The mathematical portable reference above
\ rounds once from binary64. This variant exists only for explicit numerical
\ experiments; op-rmsnorm defaults to rms-norm-f32.
: rms-norm-f32-ggml ( x w y n -- ) ( F: eps -- )
  { x w y n }
  n 0 <= if fdrop exit then
  0e
  n 0 do x i 4 * + sf@ fdup f* f+ loop
  n s>f f/ f+ fsqrt 1e fswap f/   ( F: inv )
  n 0 do
    x i 4 * + sf@ fover f*        ( F: inv t )
    fdup y i 4 * + sf! fdrop      ( F: inv )
    y i 4 * + sf@ w i 4 * + sf@ f*
    y i 4 * + sf!
  loop
  fdrop ;

\ --- Binary32 rounding and bit-cast helpers for selectable GGML-matched ops ---
Variable nn-f32-tmp
: nn>f32    ( F: r -- r32 )     nn-f32-tmp sf! nn-f32-tmp sf@ ;
: nn-f32>u32 ( F: r -- ) ( -- u32 ) nn-f32-tmp sf! nn-f32-tmp l@ $ffffffff and ;
: nn-u32>f32 ( u32 -- ) ( F: -- r ) nn-f32-tmp l! nn-f32-tmp sf@ ;

\ --- Exact GGML-execution-matched RMSNorm (selectable, not default) ---
\ Matches pinned GGML `ggml_compute_forward_rms_norm_f32` (ops.cpp:4115-4137):
\ sum += (double)(float)(x[i]*x[i]); float mean = sum/n;
\ float scale = 1.0f / sqrtf(mean + eps); y[i] = (float)(x[i] * scale) * w[i].
: rms-norm-f32-ggml-exact ( x w y n -- ) ( F: eps -- )
  { x w y n }
  n 0 <= if fdrop exit then
  nn>f32 { F: eps32 }
  0e
  n 0 do
    x i 4 * + sf@ fdup f* nn>f32 f+
  loop
  n s>f f/ nn>f32 eps32 f+ nn>f32 fsqrt nn>f32
  1e fswap f/ nn>f32 { F: scale }
  n 0 do
    x i 4 * + sf@ scale f* nn>f32
    w i 4 * + sf@ f* nn>f32
    y i 4 * + sf!
  loop ;

\ --- Portable Forth emulation of pinned GGML ARM64 NEON `ggml_v_expf` / `ggml_v_silu` ---
\ Matches `ggml/src/ggml-cpu/vec.h:1190-1221` (ARM optimized polynomial expf).
\ Selectable for reference-compatibility experiments; default SiLU stays binary64.
$4b400000 constant NN-EXP-R
$3fb8aa3b constant NN-EXP-INV
$3f317200 constant NN-EXP-LN0
$35bfbe8e constant NN-EXP-LN1
$3f7ffff6 constant NN-EXP-P1
$3efffedb constant NN-EXP-P2
$3e2aaf33 constant NN-EXP-P3
$3d2b9f17 constant NN-EXP-P4
$3c072010 constant NN-EXP-P5

: ggml-v-expf ( F: x -- y )
  nn>f32 { F: x }
  NN-EXP-R nn-u32>f32 { F: r }
  x NN-EXP-INV nn-u32>f32 f* r f+ nn>f32 { F: z }
  z r f- nn>f32 { F: n }
  n fnegate NN-EXP-LN0 nn-u32>f32 f* x f+ nn>f32
  n fnegate NN-EXP-LN1 nn-u32>f32 f* f+ nn>f32 { F: b }
  z nn-f32>u32 23 lshift $ffffffff and { e }
  e $3f800000 + $ffffffff and nn-u32>f32 { F: k }
  b b f* nn>f32 { F: u }
  NN-EXP-P3 nn-u32>f32 b f* NN-EXP-P2 nn-u32>f32 f+ nn>f32
  NN-EXP-P5 nn-u32>f32 b f* NN-EXP-P4 nn-u32>f32 f+ nn>f32
  u f* f+ nn>f32
  u f*  NN-EXP-P1 nn-u32>f32 b f* nn>f32  f+ nn>f32 { F: j }
  n fabs 126e f<= if
    j k f* k f+ nn>f32 exit
  then
  n 0e f<= if $82000000 else 0 then { d }
  d $7f000000 + $ffffffff and nn-u32>f32 { F: s1 }
  e d - $ffffffff and nn-u32>f32 { F: s2 }
  n fabs 192e f> if
    s1 s1 f* nn>f32
  else
    s2 j f* s2 f+ nn>f32 s1 f* nn>f32
  then ;

: silu-f32-ggml ( F: x -- y )
  nn>f32 { F: x }
  x  1e x fnegate ggml-v-expf f+ nn>f32  f/ nn>f32 ;

: silu-mul-f32-ggml ( gate up dst n -- )
  { gate up dst n }
  n 0 ?do
    gate i 4 * + sf@ silu-f32-ggml
    up i 4 * + sf@ f* nn>f32
    dst i 4 * + sf!
  loop ;

\ --- Sigmoid-gated multiplication: dst[i] = x[i] * sigmoid(gate[i]) ---
: sigmoid-mul-f32 ( x gate dst n -- )
  { x gate dst n }
  n 0 ?do
    x i 4 * + sf@
    gate i 4 * + sf@ fnegate fexp 1e f+ 1e fswap f/
    f* dst i 4 * + sf!
  loop ;

\ Selectable GGML-matched FP32 sigmoid * x (two FP32 ops: ggml_sigmoid then ggml_mul)
: sigmoid-mul-f32-ggml ( x gate dst n -- )
  { x gate dst n }
  n 0 ?do
    x i 4 * + sf@
    gate i 4 * + sf@ fnegate fexp nn>f32 1e f+ nn>f32 1e fswap f/ nn>f32
    f* dst i 4 * + sf!
  loop ;

\ --- Llama LLAMA_ROPE_TYPE_NORM (in-place): rotates consecutive pairs (2i, 2i+1) ---
\ theta(i) = pos * freq_base^(-2*i / head_dim)
\ x0' = x0*cos - x1*sin, x1' = x0*sin + x1*cos
: rope-norm-f32 ( vec n-head head-dim pos -- ) ( F: freq-base -- )
  { vec nh hd pos }
  hd 1 rshift { half }
  \ freq_step = freq_base^(-2 / head_dim)
  fdup -2e hd s>f f/ f** { F: step } fdrop
  1e { F: freq }
  half 0 ?do
    i { pair }
    pos s>f freq f* fsincos { F: s F: c }
    nh 0 ?do
      vec i hd * pair 2 * + 4 * + { p }
      p sf@      { F: x0 }
      p 4 + sf@  { F: x1 }
      x0 c f* x1 s f* f-  p sf!
      x0 s f* x1 c f* f+  p 4 + sf!
    loop
    freq step f* to freq
  loop ;

\ --- Numerically stable softmax (max-subtracted, binary64 sum) ---
: softmax-f32 ( x y n -- )
  { x y n }
  n 0 <= if exit then
  x sf@ { F: m }
  n 1 ?do
    m  x i 4 * + sf@  fmax to m
  loop
  0e { F: total }
  n 0 do
    x i 4 * + sf@ m f- fexp
    fdup y i 4 * + sf!
    total f+ to total
  loop
  1e total f/ { F: inv }
  n 0 do
    y i 4 * + dup sf@ inv f* sf!
  loop ;

\ --- SwiGLU activation: dst[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i] ---
: silu-mul-f32 ( gate up dst n -- )
  { gate up dst n }
  n 0 ?do
    gate i 4 * + sf@ fdup fnegate fexp 1e f+ f/
    up i 4 * + sf@ f*
    dst i 4 * + sf!
  loop ;

\ --- Elementwise vector addition (residual connection; safe in-place) ---
: vec-add-f32 ( a b dst n -- )
  { a b dst n }
  n 0 ?do
    a i 4 * + sf@ b i 4 * + sf@ f+
    dst i 4 * + sf!
  loop ;

\ --- Multi-token causal Grouped-Query Self-Attention (no persistent KV cache) ---
\ Layout:
\   Q   : [seq, n_head * head_dim] contiguous FP32
\   K,V : [seq, n_head_kv * head_dim] contiguous FP32
\   out : [seq, n_head * head_dim] contiguous FP32
\   scores-buf: scratch buffer of at least `seq * 4` bytes
\ Head mapping: h in 0..n_head-1 maps to h_kv = h / (n_head / n_head_kv).
\ Scale: 1 / sqrt(head_dim). Strictly causal: query t attends only to keys s in 0..t.
: causal-gqa-attn-f32 ( Q K V out seq n-head n-head-kv head-dim scores-buf -- )
  { Q K V out seq nh nkv hd sbuf }
  nh nkv / { grp }
  nh hd * 4 *  { q-stride }
  nkv hd * 4 * { kv-stride }
  hd 4 *       { hd-bytes }
  1e hd s>f fsqrt f/ { F: scale }
  nh 0 ?do
    i { h }
    h grp / { hkv }
    seq 0 ?do
      i { t }
      Q t q-stride * +  h hd-bytes * + { qptr }
      \ Compute causal scaled QK^T scores for s = 0..t
      t 1+ 0 do
        K i kv-stride * +  hkv hd-bytes * + { kptr }
        qptr kptr hd dot-f32 scale f*
        sbuf i 4 * + sf!
      loop
      \ Stable softmax over valid causal keys [0..t]
      sbuf sbuf t 1+ softmax-f32
      \ Weighted sum of V[0..t, hkv] -> out[t, h]
      out t q-stride * +  h hd-bytes * + { optr }
      optr hd-bytes 0 fill
      t 1+ 0 do
        sbuf i 4 * + sf@ { F: prob }
        V i kv-stride * +  hkv hd-bytes * + { vptr }
        hd 0 do
          optr i 4 * + sf@  vptr i 4 * + sf@ prob f* f+
          optr i 4 * + sf!
        loop
      loop
    loop
  loop ;

\ --- Replaceable deferred boundaries ---
Defer op-rmsnorm     ( x w y n -- ) ( F: eps -- )
Defer op-rope        ( vec n-head head-dim pos -- ) ( F: freq-base -- )
Defer op-silu-mul    ( gate up dst n -- )
Defer op-sigmoid-mul ( x gate dst n -- )
Defer op-vec-add     ( a b dst n -- )
Defer op-attn        ( Q K V out seq n-head n-head-kv head-dim scores-buf -- )

' rms-norm-f32        is op-rmsnorm
' rope-norm-f32       is op-rope
' silu-mul-f32        is op-silu-mul
' sigmoid-mul-f32     is op-sigmoid-mul
' vec-add-f32         is op-vec-add
' causal-gqa-attn-f32 is op-attn
