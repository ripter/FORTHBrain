\ FORTHBrain Experiment 009E — shared incremental cached causal GQA attention kernel.
\
\ Extracted from Experiment 007C's src/kv-cache.fs (same numerical code, same
\ deferred boundary) so that non-Llama architectures (for example qwen35) can reuse
\ the portable attention primitive without loading SmolLM2 model-forward machinery.
\
\ Layout:
\   Q       : [n_head * head_dim] FP32 (single token, post-RoPE)
\   K-layer : [kv_cap, n_head_kv * head_dim] FP32 (positions 0..pos valid, post-RoPE)
\   V-layer : [kv_cap, n_head_kv * head_dim] FP32 (positions 0..pos valid)
\   out     : [n_head * head_dim] FP32
\   scores-buf : at least (pos + 1) * 4 bytes
\
\ Head mapping: h in 0..n_head-1 maps to h_kv = h / (n_head / n_head_kv).
\ Scale: 1 / sqrt(head_dim). Strictly causal over positions 0..pos.

require dot-product.fs

[defined] softmax-f32 [IF] [ELSE] require nn-ops.fs [THEN]

: causal-gqa-attn-cached-f32 ( Q K-layer V-layer out pos nh nkv hd sbuf -- )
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
      qptr kptr hd dot-f32 scale f*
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

Defer op-attn-cached ( Q K-layer V-layer out pos nh nkv hd sbuf -- )
' causal-gqa-attn-cached-f32 is op-attn-cached
