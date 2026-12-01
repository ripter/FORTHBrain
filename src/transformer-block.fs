\ FORTHBrain Experiment 006 — Complete Llama Transformer Block in Forth
\
\ Executes one complete transformer block (blk.<idx>) of the open SmolLM2-135M
\ Llama-architecture GGUF Brain directly against its read-only mapped weights.
\
\ Verified operation sequence (Llama Pre-Norm + NORM RoPE + Causal GQA + SwiGLU):
\   1. attn_norm = op-rmsnorm(inp, blk.attn_norm, eps)
\   2. Q = W_q(attn_norm), K = W_k(attn_norm), V = W_v(attn_norm)  [Q4_0 x Q8_0]
\   3. Q = op-rope(Q, pos), K = op-rope(K, pos)                     [LLAMA_ROPE_TYPE_NORM]
\   4. attn_ctx = op-attn(Q, K, V, seq, n_head, n_head_kv, head_dim)
\   5. attn_out = W_o(attn_ctx)                                     [Q4_0 x Q8_0]
\   6. ffn_inp  = inp + attn_out
\   7. ffn_norm = op-rmsnorm(ffn_inp, blk.ffn_norm, eps)
\   8. gate = W_gate(ffn_norm), up = W_up(ffn_norm)                 [Q4_0 x Q8_0]
\   9. ffn_mid = op-silu-mul(gate, up)
\  10. ffn_down = W_down(ffn_mid)                                   [Q4_0 x Q8_0 or Q4_1 x Q8_1]
\  11. out = ffn_inp + ffn_down
\
\ Interface:
\   tb-alloc ( max-seq -- )          Allocate reusable scratch buffers for open Brain
\   tb-free  ( -- )                  Free scratch buffers
\   tb-scratch-bytes ( -- u )        Total allocated scratch bytes
\   brain-embed-tokens ( tok-ids dst-f32 seq -- )  Dequantize real token embeddings
\   transformer-block-forward ( inp out pos0 seq blk-idx -- )
\   op-transformer-block ( inp out pos0 seq blk-idx -- )  [Defer]

[defined] brain-open? [IF] [ELSE] require brain.fs [THEN]
require quantize.fs
require nn-ops.fs

\ Model hyperparameters loaded from open Brain metadata on tb-alloc
Variable tb-ready     0 tb-ready !
Variable tb-max-seq   0 tb-max-seq !
Variable tb-n-layer   0 tb-n-layer !
Variable tb-d-model   0 tb-d-model !
Variable tb-d-ff      0 tb-d-ff !
Variable tb-n-head    0 tb-n-head !
Variable tb-n-head-kv 0 tb-n-head-kv !
Variable tb-head-dim  0 tb-head-dim !
Variable tb-kv-dim    0 tb-kv-dim !
FVariable tb-eps      1e-5 tb-eps f!
FVariable tb-freq     100000e tb-freq f!

\ Reusable scratch buffers (readable after forward pass for intermediate inspection!)
Variable tb-scratch-sz  0 tb-scratch-sz !
0 Value tb-attn-norm    \ [max_seq, d_model] f32
0 Value tb-q            \ [max_seq, d_model] f32 (holds Q_rope after RoPE)
0 Value tb-k            \ [max_seq, kv_dim]  f32 (holds K_rope after RoPE)
0 Value tb-v            \ [max_seq, kv_dim]  f32
0 Value tb-q-pre        \ [max_seq, d_model] f32 (pre-RoPE Q snapshot)
0 Value tb-k-pre        \ [max_seq, kv_dim]  f32 (pre-RoPE K snapshot)
0 Value tb-attn-ctx     \ [max_seq, d_model] f32
0 Value tb-attn-out     \ [max_seq, d_model] f32
0 Value tb-ffn-inp      \ [max_seq, d_model] f32
0 Value tb-ffn-norm     \ [max_seq, d_model] f32
0 Value tb-ffn-gate     \ [max_seq, d_ff]    f32
0 Value tb-ffn-up       \ [max_seq, d_ff]    f32
0 Value tb-ffn-mid      \ [max_seq, d_ff]    f32
0 Value tb-ffn-down     \ [max_seq, d_model] f32
0 Value tb-scores       \ [max_seq]          f32
0 Value tb-q8-buf       \ max(d_model, d_ff)/32 * 36 bytes (holds Q8_0 or Q8_1)

\ Resolved tensor IDs for currently bound block
Variable bt-anorm   Variable bt-wq     Variable bt-wk     Variable bt-wv     Variable bt-wo
Variable bt-fnorm   Variable bt-wgate  Variable bt-wup    Variable bt-wdown

\ Optional per-stage profiling counters (disabled by default: tb-prof-on = 0)
Variable tb-prof-on      0 tb-prof-on !
Variable prof-anorm-us   Variable prof-quant-us  Variable prof-qkv-us    Variable prof-rope-us
Variable prof-attn-us    Variable prof-o-us      Variable prof-res1-us   Variable prof-fnorm-us
Variable prof-gateup-us  Variable prof-swiglu-us Variable prof-down-us   Variable prof-res2-us

: tb-prof-reset ( -- )
  0 prof-anorm-us !  0 prof-quant-us !  0 prof-qkv-us !    0 prof-rope-us !
  0 prof-attn-us !   0 prof-o-us !      0 prof-res1-us !   0 prof-fnorm-us !
  0 prof-gateup-us ! 0 prof-swiglu-us ! 0 prof-down-us !   0 prof-res2-us ! ;

: tb-t0 ( -- u ) tb-prof-on @ if utime drop else 0 then ;
: tb-t+ ( t0 var -- ) tb-prof-on @ if utime drop rot - swap +! else 2drop then ;

\ Helper: allocate n bytes and track total scratch size
: tb-grab ( n -- addr )
  dup tb-scratch-sz +!
  allocate throw ;

: tb-free-one ( addr -- )
  ?dup if free throw then ;

: tb-free ( -- )
  ?matvec-quiescent
  tb-attn-norm tb-free-one  0 to tb-attn-norm
  tb-q         tb-free-one  0 to tb-q
  tb-k         tb-free-one  0 to tb-k
  tb-v         tb-free-one  0 to tb-v
  tb-q-pre     tb-free-one  0 to tb-q-pre
  tb-k-pre     tb-free-one  0 to tb-k-pre
  tb-attn-ctx  tb-free-one  0 to tb-attn-ctx
  tb-attn-out  tb-free-one  0 to tb-attn-out
  tb-ffn-inp   tb-free-one  0 to tb-ffn-inp
  tb-ffn-norm  tb-free-one  0 to tb-ffn-norm
  tb-ffn-gate  tb-free-one  0 to tb-ffn-gate
  tb-ffn-up    tb-free-one  0 to tb-ffn-up
  tb-ffn-mid   tb-free-one  0 to tb-ffn-mid
  tb-ffn-down  tb-free-one  0 to tb-ffn-down
  tb-scores    tb-free-one  0 to tb-scores
  tb-q8-buf    tb-free-one  0 to tb-q8-buf
  0 tb-scratch-sz !  0 tb-max-seq !  0 tb-ready ! ;

: tb-scratch-bytes ( -- u ) tb-scratch-sz @ ;

\ Read Llama hyperparameters from open Brain and allocate reusable scratch for up to max-seq tokens.
: tb-alloc ( max-seq -- )
  ?brain-open
  ?matvec-quiescent
  dup 1 < if drop s" tb: max-seq must be >= 1" exception throw then
  tb-ready @ if tb-free then
  tb-max-seq !
  s" general.architecture" brain-kv-find dup 0< if drop s" tb: missing architecture" exception throw then
  brain-kv-str s" llama" str= 0= if s" tb: only llama architecture supported" exception throw then

  s" llama.block_count" brain-kv-find brain-kv-u32 tb-n-layer !
  s" llama.embedding_length" brain-kv-find brain-kv-u32 tb-d-model !
  s" llama.feed_forward_length" brain-kv-find brain-kv-u32 tb-d-ff !
  s" llama.attention.head_count" brain-kv-find brain-kv-u32 tb-n-head !
  s" llama.attention.head_count_kv" brain-kv-find brain-kv-u32 tb-n-head-kv !
  s" llama.rope.dimension_count" brain-kv-find brain-kv-u32 tb-head-dim !
  s" llama.attention.layer_norm_rms_epsilon" brain-kv-find brain-kv-f32 tb-eps f!
  s" llama.rope.freq_base" brain-kv-find brain-kv-f32 tb-freq f!

  tb-n-head-kv @ tb-head-dim @ * tb-kv-dim !
  tb-n-head @ tb-head-dim @ * tb-d-model @ <> if s" tb: d_model != n_head*head_dim" exception throw then

  0 tb-scratch-sz !
  tb-max-seq @ tb-d-model @ * 4 * { dm-bytes }
  tb-max-seq @ tb-kv-dim  @ * 4 * { kv-bytes }
  tb-max-seq @ tb-d-ff    @ * 4 * { ff-bytes }

  dm-bytes tb-grab to tb-attn-norm
  dm-bytes tb-grab to tb-q
  kv-bytes tb-grab to tb-k
  kv-bytes tb-grab to tb-v
  dm-bytes tb-grab to tb-q-pre
  kv-bytes tb-grab to tb-k-pre
  dm-bytes tb-grab to tb-attn-ctx
  dm-bytes tb-grab to tb-attn-out
  dm-bytes tb-grab to tb-ffn-inp
  dm-bytes tb-grab to tb-ffn-norm
  ff-bytes tb-grab to tb-ffn-gate
  ff-bytes tb-grab to tb-ffn-up
  ff-bytes tb-grab to tb-ffn-mid
  dm-bytes tb-grab to tb-ffn-down
  tb-max-seq @ 4 * tb-grab to tb-scores
  tb-d-model @ tb-d-ff @ max 5 rshift 36 * tb-grab to tb-q8-buf
  1 tb-ready ! ;

\ Format "blk.<idx>.<suffix>" into small static name buffer and find tensor ID
Create tb-name-buf 64 allot
Variable tb-name-len

: tb-append ( c-addr u -- )
  dup tb-name-len @ + 64 >= if 2drop s" tb: tensor name overflow" exception throw then
  tb-name-buf tb-name-len @ + swap dup tb-name-len +! move ;

: tb-find-blk-tensor ( blk-idx suf-a suf-u -- tid )
  { idx sa su }
  0 tb-name-len !
  s" blk." tb-append
  idx 0 <# #s #> tb-append
  s" ." tb-append
  sa su tb-append
  tb-name-buf tb-name-len @ brain-tensor-find
  dup 0< if drop s" tb: required block tensor missing" exception throw then ;

: tb-bind-block ( blk-idx -- )
  dup 0< over tb-n-layer @ >= or if drop s" tb: block index out of range" exception throw then
  { idx }
  idx s" attn_norm.weight"   tb-find-blk-tensor bt-anorm !
  idx s" attn_q.weight"      tb-find-blk-tensor bt-wq !
  idx s" attn_k.weight"      tb-find-blk-tensor bt-wk !
  idx s" attn_v.weight"      tb-find-blk-tensor bt-wv !
  idx s" attn_output.weight" tb-find-blk-tensor bt-wo !
  idx s" ffn_norm.weight"    tb-find-blk-tensor bt-fnorm !
  idx s" ffn_gate.weight"    tb-find-blk-tensor bt-wgate !
  idx s" ffn_up.weight"      tb-find-blk-tensor bt-wup !
  idx s" ffn_down.weight"    tb-find-blk-tensor bt-wdown ! ;

\ Dequantize real token embeddings from token_embd.weight (Q8_0) for `seq` int64 token IDs
: brain-embed-tokens ( tok-ids-addr dst-f32 seq -- )
  ?brain-open
  { tids dst seq }
  s" token_embd.weight" brain-tensor-find dup 0< if drop s" tb: token_embd.weight missing" exception throw then
  { etid }
  etid brain-tensor-type 8 <> if s" tb: expected Q8_0 token_embd.weight" exception throw then
  etid 0 brain-tensor-ne { dm }
  etid 1 brain-tensor-ne { nvoc }
  etid brain-tensor-data drop { ebase }
  dm 5 rshift 34 * { rbytes }
  seq 0 ?do
    tids i cells + @ { tok }
    tok 0< tok nvoc >= or if s" tb: token id out of range" exception throw then
    ebase tok rbytes * +  dst i dm * 4 * +  dm  dequant-q8_0-row
  loop ;

\ Helper: dispatch a mapped 2D weight tensor (Q4_0 or Q4_1) against already-quantized x
: tb-proj-q4_0 ( tid q8-addr dst-f32 -- )
  { tid q8 dst }
  tid brain-tensor-data drop  q8  dst  tid 1 brain-tensor-ne  tid 0 brain-tensor-ne  matvec-q4-q8 ;

: tb-proj-q4_1 ( tid q8_1-addr dst-f32 -- )
  { tid q81 dst }
  tid brain-tensor-data drop  q81  dst  tid 1 brain-tensor-ne  tid 0 brain-tensor-ne  op-matvec-q4_1 ;

\ --- Complete Transformer Block Forward Pass ---
\ Inputs:
\   inp     : [seq, d_model] contiguous FP32 hidden states (read-only)
\   out     : [seq, d_model] contiguous FP32 output hidden states (written; may equal inp)
\   pos0    : starting token position (>= 0; token t has position pos0 + t)
\   seq     : sequence length (1 <= seq <= tb-max-seq)
\   blk-idx : transformer block index (0 <= blk-idx < llama.block_count)
: transformer-block-forward ( inp out pos0 seq blk-idx -- )
  ?brain-open
  tb-ready @ 0= if s" tb: call tb-alloc before transformer-block-forward" exception throw then
  { inp out pos0 seq blk-idx }
  seq 1 < seq tb-max-seq @ > or if s" tb: invalid seq length" exception throw then
  pos0 0< if s" tb: negative pos0" exception throw then
  blk-idx tb-bind-block

  tb-d-model @ { dm }
  tb-kv-dim  @ { kvd }
  tb-d-ff    @ { dff }
  bt-anorm @ brain-tensor-data drop { w-anorm }
  bt-fnorm @ brain-tensor-data drop { w-fnorm }

  \ Step 1: Attention RMSNorm across all tokens
  tb-t0
  seq 0 do
    inp i dm * 4 * +  w-anorm  tb-attn-norm i dm * 4 * +  dm  tb-eps f@ op-rmsnorm
  loop
  prof-anorm-us tb-t+

  \ Step 2: Quantize attn_norm -> Q8_0 (once per token) & compute Q, K, V projections
  seq 0 do
    tb-t0
    tb-attn-norm i dm * 4 * +  tb-q8-buf  dm  op-quant-q8_0
    prof-quant-us tb-t+
    tb-t0
    bt-wq @ tb-q8-buf tb-q i dm  * 4 * + tb-proj-q4_0
    bt-wk @ tb-q8-buf tb-k i kvd * 4 * + tb-proj-q4_0
    bt-wv @ tb-q8-buf tb-v i kvd * 4 * + tb-proj-q4_0
    prof-qkv-us tb-t+
  loop

  \ Preserve pre-RoPE Q/K snapshots for intermediate inspection, then apply NORM RoPE
  tb-q tb-q-pre seq dm  * 4 * move
  tb-k tb-k-pre seq kvd * 4 * move
  tb-t0
  seq 0 do
    tb-q i dm  * 4 * +  tb-n-head    @ tb-head-dim @  pos0 i +  tb-freq f@ op-rope
    tb-k i kvd * 4 * +  tb-n-head-kv @ tb-head-dim @  pos0 i +  tb-freq f@ op-rope
  loop
  prof-rope-us tb-t+

  \ Step 3: Multi-token causal Grouped-Query Self-Attention
  tb-t0
  tb-q tb-k tb-v tb-attn-ctx seq tb-n-head @ tb-n-head-kv @ tb-head-dim @ tb-scores op-attn
  prof-attn-us tb-t+

  \ Step 4: Quantize attn_ctx -> Q8_0 & compute W_o output projection
  seq 0 do
    tb-t0
    tb-attn-ctx i dm * 4 * +  tb-q8-buf  dm  op-quant-q8_0
    prof-quant-us tb-t+
    tb-t0
    bt-wo @ tb-q8-buf tb-attn-out i dm * 4 * + tb-proj-q4_0
    prof-o-us tb-t+
  loop

  \ Step 5: First residual addition (ffn_inp = inp + attn_out)
  tb-t0
  inp tb-attn-out tb-ffn-inp seq dm * vec-add-f32
  prof-res1-us tb-t+

  \ Step 6: FFN RMSNorm
  tb-t0
  seq 0 do
    tb-ffn-inp i dm * 4 * +  w-fnorm  tb-ffn-norm i dm * 4 * +  dm  tb-eps f@ op-rmsnorm
  loop
  prof-fnorm-us tb-t+

  \ Step 7: Quantize ffn_norm -> Q8_0 & compute gate and up projections
  seq 0 do
    tb-t0
    tb-ffn-norm i dm * 4 * +  tb-q8-buf  dm  op-quant-q8_0
    prof-quant-us tb-t+
    tb-t0
    bt-wgate @ tb-q8-buf tb-ffn-gate i dff * 4 * + tb-proj-q4_0
    bt-wup   @ tb-q8-buf tb-ffn-up   i dff * 4 * + tb-proj-q4_0
    prof-gateup-us tb-t+
  loop

  \ Step 8: SwiGLU activation (ffn_mid = silu(gate) * up)
  tb-t0
  tb-ffn-gate tb-ffn-up tb-ffn-mid seq dff * op-silu-mul
  prof-swiglu-us tb-t+

  \ Step 9: FFN down projection (natively dispatches Q4_0 x Q8_0 or Q4_1 x Q8_1 per block!)
  bt-wdown @ brain-tensor-type { dtype }
  dtype 2 = if
    seq 0 do
      tb-t0
      tb-ffn-mid i dff * 4 * +  tb-q8-buf  dff  op-quant-q8_0
      prof-quant-us tb-t+
      tb-t0
      bt-wdown @ tb-q8-buf tb-ffn-down i dm * 4 * + tb-proj-q4_0
      prof-down-us tb-t+
    loop
  else
    dtype 3 = if
      seq 0 do
        tb-t0
        tb-ffn-mid i dff * 4 * +  tb-q8-buf  dff  op-quant-q8_1
        prof-quant-us tb-t+
        tb-t0
        bt-wdown @ tb-q8-buf tb-ffn-down i dm * 4 * + tb-proj-q4_1
        prof-down-us tb-t+
      loop
    else
      s" tb: unsupported ffn_down tensor type" exception throw
    then
  then

  \ Step 10: Final residual addition (out = ffn_inp + ffn_down)
  tb-t0
  tb-ffn-inp tb-ffn-down out seq dm * vec-add-f32
  prof-res2-us tb-t+ ;

Defer op-transformer-block ( inp out pos0 seq blk-idx -- )
' transformer-block-forward is op-transformer-block
