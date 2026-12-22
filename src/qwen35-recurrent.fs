\ FORTHBrain Experiment 009F — qwen35 Gated DeltaNet recurrent block.
\
\ Implements the conventional (non-MTP) linear-attention block of the qwen35 hybrid
\ architecture, traced from pinned llama.cpp fe14cad5:
\   src/models/qwen35.cpp            build_layer_attn_linear, build_qkvz, build_norm_gated
\   src/models/delta-net-base.cpp    build_conv_state, build_recurrent_attn, build_delta_net
\   src/models/models.h              build_gdn_l2_norm
\   ggml/src/ggml-cpu/ops.cpp        ggml_compute_forward_gated_delta_net_one_chunk, ssm_conv
\   ggml/src/ggml-cpu/unary-ops.cpp  softplus (x > 20 ? x : log1p(exp(x))), sigmoid
\
\ Block contract (one token):
\   xnorm = RMSNorm(x, attn_norm)
\   qkv   = attn_qkv * xnorm                    [Q(key_dim) | K(key_dim) | V(value_dim)]
\   z     = attn_gate * xnorm                   [value_dim]
\   beta  = sigmoid(ssm_beta * xnorm)           [n_v]
\   alpha = ssm_alpha * xnorm                   [n_v]
\   g     = softplus(alpha + ssm_dt) * ssm_a    [n_v]
\   conv  = causal depthwise conv1d(kernel, ssm_conv1d) over [history | qkv], then SiLU
\   q,k   = L2 normalised conv[0:key] and conv[key:2*key] per key head
\   v     = conv[2*key:]                        [n_v, s_k]
\   delta rule per value head h, key head h mod n_k:
\       M = exp(g[h]) * M
\       d = (v[h] - M * k) * beta[h]            (M rows are state columns: M[j][i]=S[i][j])
\       M = M + k (x) d
\       o[h] = (M * q) / sqrt(s_k)
\   gated = RMSNorm(o, ssm_norm) * silu(z)      per value head
\   out   = ssm_out * gated
\   residual, post_attention_norm, dense SwiGLU FFN, residual
\
\ State per linear layer:
\   convolution history [conv_dim, kernel-1] F32 (oldest first)
\   recurrent state     [n_v_heads, s_k, s_k] F32 in the pinned transposed layout
\
\ Interface:
\   q35r-init            ( -- )              validate metadata and linear-layer tensors
\   q35r-alloc           ( max-seq -- )      allocate per-layer state and scratch
\   q35r-free            ( -- )
\   q35r-reset           ( -- )
\   q35r-block-token     ( inp out pos blk -- )
\   q35r-block-seq       ( inp out pos0 seq blk -- )
\   q35r-length / q35r-capacity / q35r-valid? / q35r-mem-bytes
\   q35r-conv-ptr        ( blk channel -- addr )
\   q35r-state-ptr       ( blk head -- addr )
\
\ Replaceable boundaries: op-matvec-* / op-rmsnorm / op-silu-mul (shared with the
\ full-attention block), the in-place hook q35r-conv-hook ( addr n -- ) and the
\ shared q35-ffn-act-hook for the FFN activation.

require qwen35-block.fs

Variable q35r-inited     0 q35r-inited !
Variable q35r-ready      0 q35r-ready !
Variable q35r-valid      0 q35r-valid !
Variable q35r-len        0 q35r-len !
Variable q35r-cap        0 q35r-cap !
Variable q35r-last-pos   -1 q35r-last-pos !
Variable q35r-n-linear   0 q35r-n-linear !
Variable q35r-s-k        0 q35r-s-k !
Variable q35r-n-k        0 q35r-n-k !
Variable q35r-n-v        0 q35r-n-v !
Variable q35r-kernel     0 q35r-kernel !
Variable q35r-key-dim    0 q35r-key-dim !
Variable q35r-value-dim  0 q35r-value-dim !
Variable q35r-conv-dim   0 q35r-conv-dim !
Variable q35r-mem-sz     0 q35r-mem-sz !
Variable q35r-save-len   0 q35r-save-len !
Variable q35r-save-pos   -1 q35r-save-pos !
FVariable q35r-eps

Variable q35r-bound-map 0 q35r-bound-map !
Variable q35r-bound-gen 0 q35r-bound-gen !

Variable q35r-prof-on      0 q35r-prof-on !
Variable q35r-prof-norm-us   0 q35r-prof-norm-us !
Variable q35r-prof-proj-us   0 q35r-prof-proj-us !
Variable q35r-prof-conv-us   0 q35r-prof-conv-us !
Variable q35r-prof-gate-us   0 q35r-prof-gate-us !
Variable q35r-prof-delta-us  0 q35r-prof-delta-us !
Variable q35r-prof-onorm-us  0 q35r-prof-onorm-us !
Variable q35r-prof-outproj-us 0 q35r-prof-outproj-us !
Variable q35r-prof-ffn-us    0 q35r-prof-ffn-us !
Variable q35r-prof-state-us  0 q35r-prof-state-us !
Variable q35r-prof-elem-us   0 q35r-prof-elem-us !

: q35r-prof-reset ( -- )
  0 q35r-prof-norm-us ! 0 q35r-prof-proj-us ! 0 q35r-prof-conv-us !
  0 q35r-prof-gate-us ! 0 q35r-prof-delta-us ! 0 q35r-prof-onorm-us !
  0 q35r-prof-outproj-us ! 0 q35r-prof-ffn-us ! 0 q35r-prof-state-us !
  0 q35r-prof-elem-us ! ;

: q35r-t0 ( -- u ) q35r-prof-on @ if utime drop else 0 then ;
: q35r-t+ ( t0 var -- ) q35r-prof-on @ if utime drop rot - swap +! else 2drop then ;

0 Value q35r-conv-base
0 Value q35r-rec-base
0 Value q35r-b-xnorm
0 Value q35r-b-qkv
0 Value q35r-b-z
0 Value q35r-b-beta
0 Value q35r-b-alpha
0 Value q35r-b-g
0 Value q35r-b-decay
0 Value q35r-b-conv
0 Value q35r-b-newhist
0 Value q35r-b-q
0 Value q35r-b-k
0 Value q35r-b-v
0 Value q35r-b-attn
0 Value q35r-b-gated
0 Value q35r-b-out
0 Value q35r-b-res
0 Value q35r-b-post
0 Value q35r-b-up
0 Value q35r-b-gate
0 Value q35r-b-swiglu
0 Value q35r-b-down
0 Value q35r-b-q8
0 Value q35r-b-bf16
Variable q35r-b-q8-len 0 q35r-b-q8-len !

\ Hook boundary (also snapshotted by the validity signature).
Defer q35r-conv-hook ( addr n -- )
' 2drop is q35r-conv-hook

\ Replaceable numerical boundaries for the two accelerated recurrent operations.
\ Contracts (see experiments/009h1-native-recurrent/*-native-contract.md):
\   op-ssm-delta ( state q k v decay beta out n-v n-k s-k -- )
\     state  : F32 [n-v][s-k][s-k], M[i][j] = S[j][i] (pinned transposed layout)
\     q,k    : F32 [n-k][s-k]        v,out : F32 [n-v][s-k]
\     decay  : F64 [n-v]             beta  : F32 [n-v]
\     decay[h] is exp(g[h]) evaluated in binary64 by the architecture layer.
\     Decay, prediction, correction and output in that order; per value head h
\     the key head is h mod n-k.  The portable reference accumulates in binary64.
\   op-ssm-conv ( x hist out newhist w conv-dim kernel -- )
\     x      : F32 [conv-dim]                   current projection
\     hist   : F32 [conv-dim][kernel-1]         oldest-first rolling history
\     out    : F32 [conv-dim]                   SiLU(conv) result
\     newhist: F32 [conv-dim][kernel-1]         window[1:]
\     w      : F32 [conv-dim][kernel]           tap t applies to window[t]
\     Tap kernel-1 applies to x, taps 0..kernel-2 to hist oldest-first.
\     kernel = 1 has no history and writes no newhist element.
Defer op-ssm-delta   ( state q k v decay beta out n-v n-k s-k -- )
Defer op-ssm-conv    ( x hist out newhist w conv-dim kernel -- )
Defer op-ssm-l2      ( x n -- ) ( F: eps -- )
Defer op-ssm-sigmoid ( vec n -- )
Defer op-ssm-gate    ( alpha dtb a g n -- )

\ ---------------------------------------------------------------------------
\ Layout helpers
\ ---------------------------------------------------------------------------
: q35r-slot ( blk -- slot )
  { blk }
  blk q35-full? if s" q35r: block is not a linear-attention block" exception throw then
  blk blk 1+ q35-full-interval @ / - ;

: q35r-conv-layer-bytes ( -- n ) q35r-conv-dim @ q35r-kernel @ 1- * 4 * ;
: q35r-rec-layer-bytes  ( -- n ) q35r-n-v @ q35r-s-k @ * q35r-s-k @ * 4 * ;

: q35r-conv-ptr ( blk ch -- addr )
  { blk ch }
  q35r-conv-base blk q35r-slot q35r-conv-layer-bytes * +  ch q35r-kernel @ 1- * 4 * + ;

: q35r-state-ptr ( blk h -- addr )
  { blk h }
  q35r-rec-base blk q35r-slot q35r-rec-layer-bytes * +  h q35r-s-k @ * q35r-s-k @ * 4 * + ;

: q35r-mem-bytes ( -- n ) q35r-mem-sz @ ;
: q35r-capacity  ( -- n ) q35r-cap @ ;
: q35r-length    ( -- n ) q35r-len @ ;

\ Recurrent block scratch, excluding the per-layer convolution history and
\ delta-net state counted by q35r-mem-bytes. Valid after q35r-alloc.
: q35r-bf16-act-bytes ( -- n )
  q35-d-model @ q35-d-ff @ max q35r-conv-dim @ max q35r-value-dim @ max 4 * ;

: q35r-bf16-scratch-bytes ( -- n )
  q35r-b-bf16 0<> if q35r-bf16-act-bytes else 0 then ;

: q35r-scratch-bytes ( -- n )
  q35r-b-q8-len @
  q35-d-model @ 4 * 5 * +
  q35r-conv-dim @ 4 * 2 * +
  q35r-value-dim @ 4 * 4 * +
  q35r-n-v @ 4 * 3 * +
  q35r-n-v @ 8 * +
  q35r-conv-dim @ q35r-kernel @ 1- * 4 * +
  q35r-key-dim @ 4 * 2 * +
  q35-d-ff @ 4 * 2 * +
  q35-d-ff @ q35r-value-dim @ max 4 * +
  q35r-bf16-scratch-bytes + ;

\ ---------------------------------------------------------------------------
\ Metadata validation
\ ---------------------------------------------------------------------------
 : q35r-type-ok? ( type -- flag )
  dup 0 = if drop true exit then
  dup 1 = if drop true exit then
  dup 8 = if drop true exit then
  30 = ;

14 constant Q35R-RTID-STRIDE
Create q35r-rtids Q35-MAX-CACHED-LAYERS Q35R-RTID-STRIDE * cells allot
Variable q35r-rtids-gen -1 q35r-rtids-gen !

: q35r-rtid! ( tid blk field -- )
  { tid blk field }
  blk 0>= blk Q35-MAX-CACHED-LAYERS < and if
    tid q35r-rtids blk Q35R-RTID-STRIDE * field + cells + !
  then ;

: q35r-rtid ( blk field c-addr u -- tid )
  { blk field sa su }
  blk 0>= blk Q35-MAX-CACHED-LAYERS < and
  q35r-rtids-gen @ brain-gen-id @ = and if
    q35r-rtids blk Q35R-RTID-STRIDE * field + cells + @
  else
    blk sa su q35-tid
  then ;

: q35r-check-tensor ( blk c-addr u d0 d1 mode -- tid )
  { blk sa su d0 d1 mode }
  blk sa su q35-tid
  dup 0 brain-tensor-ne d0 <> if drop s" q35r: tensor ne0 mismatch" exception throw then
  mode 0= if
    dup brain-tensor-type 0 <> if drop s" q35r: expected an F32 vector" exception throw then
  else
    dup 1 brain-tensor-ne d1 <> if drop s" q35r: tensor ne1 mismatch" exception throw then
    mode 2 = if
      dup brain-tensor-type 0 <> if drop s" q35r: expected F32 weights" exception throw then
    else
      dup brain-tensor-type q35r-type-ok? 0= if drop s" q35r: unsupported weight type" exception throw then
      dup brain-tensor-type 8 = if
        dup 0 brain-tensor-ne 32 mod 0<> if
          drop s" q35r: Q8_0 weight K is not a multiple of 32" exception throw
        then
      then
    then
  then ;

: q35r-check-block ( blk -- )
  { blk }
  blk s" attn_norm.weight" q35-d-model @ 0 0 q35r-check-tensor           blk 0 q35r-rtid!
  blk s" post_attention_norm.weight" q35-d-model @ 0 0 q35r-check-tensor blk 1 q35r-rtid!
  blk s" attn_qkv.weight" q35-d-model @ q35r-conv-dim @ 1 q35r-check-tensor    blk 2 q35r-rtid!
  blk s" attn_gate.weight" q35-d-model @ q35r-value-dim @ 1 q35r-check-tensor  blk 3 q35r-rtid!
  blk s" ssm_beta.weight" q35-d-model @ q35r-n-v @ 1 q35r-check-tensor         blk 4 q35r-rtid!
  blk s" ssm_alpha.weight" q35-d-model @ q35r-n-v @ 1 q35r-check-tensor        blk 5 q35r-rtid!
  blk s" ssm_out.weight" q35r-value-dim @ q35-d-model @ 1 q35r-check-tensor    blk 6 q35r-rtid!
  blk s" ffn_gate.weight" q35-d-model @ q35-d-ff @ 1 q35r-check-tensor         blk 7 q35r-rtid!
  blk s" ffn_up.weight" q35-d-model @ q35-d-ff @ 1 q35r-check-tensor           blk 8 q35r-rtid!
  blk s" ffn_down.weight" q35-d-ff @ q35-d-model @ 1 q35r-check-tensor         blk 9 q35r-rtid!
  blk s" ssm_conv1d.weight" q35r-kernel @ q35r-conv-dim @ 2 q35r-check-tensor  blk 10 q35r-rtid!
  blk s" ssm_dt.bias" q35r-n-v @ 0 0 q35r-check-tensor                         blk 11 q35r-rtid!
  blk s" ssm_a" q35r-n-v @ 0 0 q35r-check-tensor                               blk 12 q35r-rtid!
  blk s" ssm_norm.weight" q35r-s-k @ 0 0 q35r-check-tensor                     blk 13 q35r-rtid! ;

: q35r-init ( -- )
  ?brain-open
  q35r-inited @ if s" q35r: already initialised" exception throw then
  q35-inited @ 0= if q35-init then
  s" qwen35.ssm.state_size" q35-meta-u32 q35r-s-k !
  s" qwen35.ssm.group_count" q35-meta-u32 q35r-n-k !
  s" qwen35.ssm.time_step_rank" q35-meta-u32 q35r-n-v !
  s" qwen35.ssm.conv_kernel" q35-meta-u32 q35r-kernel !
  s" qwen35.ssm.inner_size" q35-meta-u32
  q35r-s-k @ q35r-n-v @ * <> if s" q35r: ssm_inner != state_size * dt_rank" exception throw then
  s" qwen35.attention.layer_norm_rms_epsilon" q35-meta-f32 q35r-eps f!
  q35r-s-k @ 0 <= if s" q35r: invalid state size" exception throw then
  q35r-n-v @ 0 <= q35r-n-k @ 0 <= or if s" q35r: invalid head counts" exception throw then
  q35r-n-v @ q35r-n-k @ mod 0<> if s" q35r: dt_rank is not a multiple of group_count" exception throw then
  q35r-kernel @ 1 < if s" q35r: conv kernel must be >= 1" exception throw then
  q35r-s-k @ q35r-n-k @ * q35r-key-dim !
  q35r-s-k @ q35r-n-v @ * q35r-value-dim !
  q35r-key-dim @ 2 * q35r-value-dim @ + q35r-conv-dim !
  q35r-key-dim @ 0<= q35r-value-dim @ 0<= or q35r-conv-dim @ 0<= or if
    s" q35r: invalid projection dimensions" exception throw
  then
  0 q35r-n-linear !
  -1 q35r-rtids-gen !
  q35-n-layer @ 0 do
    i q35-full? 0= if i q35r-check-block 1 q35r-n-linear +! then
  loop
  q35r-n-linear @ 0= if s" q35r: no linear-attention layers found" exception throw then
  brain-gen-id @ q35r-rtids-gen !
  1 q35r-inited ! ;

\ ---------------------------------------------------------------------------
\ Validity signature, allocation, lifecycle
\ ---------------------------------------------------------------------------
Create q35r-sig 18 cells allot

: q35r-snapshot ( -- )
  brain-map-addr @           q35r-sig 0 cells + !
  action-of op-rmsnorm       q35r-sig 1 cells + !
  action-of op-silu-mul      q35r-sig 2 cells + !
  action-of op-attn-cached   q35r-sig 3 cells + !
  action-of op-matvec-q8_0   q35r-sig 4 cells + !
  action-of op-matvec-f16    q35r-sig 5 cells + !
  action-of op-matvec-bf16   q35r-sig 6 cells + !
  action-of q35-ffn-act-hook q35r-sig 7 cells + !
  action-of q35r-conv-hook   q35r-sig 8 cells + !
  action-of op-ssm-delta     q35r-sig 9 cells + !
  action-of op-ssm-conv      q35r-sig 10 cells + !
  action-of op-bf16-prepare  q35r-sig 11 cells + !
  action-of op-ssm-l2        q35r-sig 12 cells + !
  action-of op-ssm-sigmoid   q35r-sig 13 cells + !
  action-of op-ssm-gate      q35r-sig 14 cells + !
  action-of op-vec-add       q35r-sig 15 cells + !
  action-of op-proj-group-begin q35r-sig 16 cells + !
  op-backend-exec-id         q35r-sig 17 cells + ! ;

: q35r-sig-matches? ( -- flag )
  brain-map-addr @           q35r-sig 0 cells + @ <> if false exit then
  action-of op-rmsnorm       q35r-sig 1 cells + @ <> if false exit then
  action-of op-silu-mul      q35r-sig 2 cells + @ <> if false exit then
  action-of op-attn-cached   q35r-sig 3 cells + @ <> if false exit then
  action-of op-matvec-q8_0   q35r-sig 4 cells + @ <> if false exit then
  action-of op-matvec-f16    q35r-sig 5 cells + @ <> if false exit then
  action-of op-matvec-bf16   q35r-sig 6 cells + @ <> if false exit then
  action-of q35-ffn-act-hook q35r-sig 7 cells + @ <> if false exit then
  action-of q35r-conv-hook   q35r-sig 8 cells + @ <> if false exit then
  action-of op-ssm-delta     q35r-sig 9 cells + @ <> if false exit then
  action-of op-ssm-conv      q35r-sig 10 cells + @ <> if false exit then
  action-of op-bf16-prepare  q35r-sig 11 cells + @ <> if false exit then
  action-of op-ssm-l2        q35r-sig 12 cells + @ <> if false exit then
  action-of op-ssm-sigmoid   q35r-sig 13 cells + @ <> if false exit then
  action-of op-ssm-gate      q35r-sig 14 cells + @ <> if false exit then
  action-of op-vec-add       q35r-sig 15 cells + @ <> if false exit then
  action-of op-proj-group-begin q35r-sig 16 cells + @ <> if false exit then
  op-backend-exec-id         q35r-sig 17 cells + @ <> if false exit then
  true ;

: q35r-valid? ( -- flag ) q35r-valid @ 0<> q35r-sig-matches? and op-backend-state-ok? and ;

: ?q35r-ready ( -- )
  ?brain-open
  q35r-ready @ 0= if s" q35r: call q35r-alloc before executing" exception throw then
  q35r-bound-map @ brain-map-addr @ <> q35r-bound-gen @ brain-gen-id @ <> or if
    s" q35r: Brain instance changed; re-allocate recurrent state" exception throw
  then ;

: ?q35r-valid ( -- )
  ?q35r-ready
  q35r-valid? 0= if s" q35r: recurrent state is invalid; call q35r-reset" exception throw then ;

: q35r-free-one ( addr -- ) ?dup if free throw then ;
: q35r-grab ( n -- addr ) allocate throw ;

: q35r-free ( -- )
  q35r-b-xnorm q35r-free-one  0 to q35r-b-xnorm
  q35r-b-qkv q35r-free-one    0 to q35r-b-qkv
  q35r-b-z q35r-free-one      0 to q35r-b-z
  q35r-b-beta q35r-free-one   0 to q35r-b-beta
  q35r-b-alpha q35r-free-one  0 to q35r-b-alpha
  q35r-b-g q35r-free-one      0 to q35r-b-g
  q35r-b-decay q35r-free-one  0 to q35r-b-decay
  q35r-b-conv q35r-free-one   0 to q35r-b-conv
  q35r-b-newhist q35r-free-one 0 to q35r-b-newhist
  q35r-b-q q35r-free-one      0 to q35r-b-q
  q35r-b-k q35r-free-one      0 to q35r-b-k
  q35r-b-v q35r-free-one      0 to q35r-b-v
  q35r-b-attn q35r-free-one   0 to q35r-b-attn
  q35r-b-gated q35r-free-one  0 to q35r-b-gated
  q35r-b-out q35r-free-one    0 to q35r-b-out
  q35r-b-res q35r-free-one    0 to q35r-b-res
  q35r-b-post q35r-free-one   0 to q35r-b-post
  q35r-b-up q35r-free-one     0 to q35r-b-up
  q35r-b-gate q35r-free-one   0 to q35r-b-gate
  q35r-b-swiglu q35r-free-one 0 to q35r-b-swiglu
  q35r-b-down q35r-free-one   0 to q35r-b-down
  q35r-b-q8 q35r-free-one     0 to q35r-b-q8
  q35r-b-bf16 q35r-free-one   0 to q35r-b-bf16
  0 to q35-gemv-bf16-scratch
  q35r-conv-base q35r-free-one 0 to q35r-conv-base
  q35r-rec-base q35r-free-one  0 to q35r-rec-base
  ['] op-rec-state-invalidate catch drop
  0 q35r-mem-sz !  0 q35r-valid !  0 q35r-ready !  0 q35r-len ! ;

: q35r-reset ( -- )
  q35r-ready @ 0= if s" q35r: q35r-reset before q35r-alloc" exception throw then
  0 q35r-len !  -1 q35r-last-pos !
  q35r-conv-base q35r-n-linear @ q35r-conv-layer-bytes * 0 fill
  q35r-rec-base  q35r-n-linear @ q35r-rec-layer-bytes * 0 fill
  op-rec-state-reset
  q35r-snapshot
  1 q35r-valid ! ;

: q35r-alloc-inner ( max-seq -- )
  { cap }
  q35r-inited @ 0= if s" q35r: call q35r-init before q35r-alloc" exception throw then
  q35r-ready @ if q35r-free then
  cap 0 <= if s" q35r: max-seq must be positive" exception throw then
  cap q35r-cap !
  q35r-n-linear @ q35r-conv-layer-bytes * q35r-n-linear @ q35r-rec-layer-bytes * +
  q35r-mem-sz !
  q35r-n-linear @ q35r-conv-layer-bytes * q35r-grab to q35r-conv-base
  q35r-n-linear @ q35r-rec-layer-bytes *  q35r-grab to q35r-rec-base
  q35-d-model @ 4 * q35r-grab to q35r-b-xnorm
  q35r-conv-dim @ 4 * q35r-grab to q35r-b-qkv
  q35r-value-dim @ 4 * q35r-grab to q35r-b-z
  q35r-n-v @ 4 * q35r-grab to q35r-b-beta
  q35r-n-v @ 4 * q35r-grab to q35r-b-alpha
  q35r-n-v @ 4 * q35r-grab to q35r-b-g
  q35r-n-v @ 8 * q35r-grab to q35r-b-decay
  q35r-conv-dim @ 4 * q35r-grab to q35r-b-conv
  q35r-conv-dim @ q35r-kernel @ 1- * 4 * q35r-grab to q35r-b-newhist
  q35r-key-dim @ 4 * q35r-grab to q35r-b-q
  q35r-key-dim @ 4 * q35r-grab to q35r-b-k
  q35r-value-dim @ 4 * q35r-grab to q35r-b-v
  q35r-value-dim @ 4 * q35r-grab to q35r-b-attn
  q35r-value-dim @ 4 * q35r-grab to q35r-b-gated
  q35-d-model @ 4 * q35r-grab to q35r-b-out
  q35-d-model @ 4 * q35r-grab to q35r-b-res
  q35-d-model @ 4 * q35r-grab to q35r-b-post
  q35-d-ff @ 4 * q35r-grab to q35r-b-up
  q35-d-ff @ 4 * q35r-grab to q35r-b-gate
  q35-d-ff @ q35r-value-dim @ max 4 * q35r-grab to q35r-b-swiglu
  q35-d-model @ 4 * q35r-grab to q35r-b-down
  q35-d-model @ q35-d-ff @ max q35r-conv-dim @ max q35r-value-dim @ max
  q35-q8-scratch-bytes q35r-b-q8-len !
  q35r-b-q8-len @ q35r-grab to q35r-b-q8
  bf16-act-reference? if
    q35r-bf16-act-bytes q35r-grab to q35r-b-bf16
  then
  q35r-b-bf16 to q35-gemv-bf16-scratch
  brain-map-addr @ q35r-bound-map !
  brain-gen-id @ q35r-bound-gen !
  1 q35r-ready !
  q35r-reset ;

: q35r-alloc ( max-seq -- )
  ['] q35r-alloc-inner catch ?dup if
    nip q35r-free throw
  then ;

\ ---------------------------------------------------------------------------
\ Recurrent math helpers
\ ---------------------------------------------------------------------------
: q35r-gemv ( blk c-addr u x y -- )
  { blk sa su x y }
  blk sa su q35-tid x y q35-gemv ;

\ Lazy allocation keeps mode A's historical scratch accounting unchanged.
: q35r-ensure-bf16-scratch ( -- )
  bf16-act-reference? 0= if exit then
  q35-gemv-bf16-scratch 0<> if exit then
  q35r-bf16-act-bytes q35r-grab to q35r-b-bf16
  q35r-b-bf16 to q35-gemv-bf16-scratch ;

: ssm-sigmoid-f32 ( vec n -- )
  { v n } n 0 ?do
    v i 4 * + sf@ fnegate fexp 1e f+ 1e fswap f/ v i 4 * + sf!
  loop ;

\ Selectable GGML-matched FP32 sigmoid: 1.0f / (1.0f + expf(-x))
: ssm-sigmoid-f32-ggml ( vec n -- )
  { v n } n 0 ?do
    v i 4 * + sf@ fnegate fexp >f32 1e f+ >f32 1e fswap f/ v i 4 * + sf!
  loop ;

' ssm-sigmoid-f32 is op-ssm-sigmoid
: q35r-sigmoid ( vec n -- ) op-ssm-sigmoid ;

\ g[h] = softplus(alpha[h] + dtb[h]) * a[h]
: ssm-gate-f32 ( alpha dtb a g n -- )
  { al dt a g n }
  n 0 ?do
    al i 4 * + sf@ dt i 4 * + sf@ f+
    fdup 20e f> if
    else fexp 1e f+ fln
    then
    a i 4 * + sf@ f* g i 4 * + sf!
  loop ;

\ Selectable GGML-matched FP32 softplus gate: ((x>20) ? x : log1pf(expf(x))) * a
: ssm-gate-f32-ggml ( alpha dtb a g n -- )
  { al dt a g n }
  n 0 ?do
    al i 4 * + sf@ dt i 4 * + sf@ f+ >f32
    fdup 20e f> if
    else fexp >f32 flnp1 >f32
    then
    a i 4 * + sf@ f* g i 4 * + sf!
  loop ;

' ssm-gate-f32 is op-ssm-gate
: q35r-gate ( alpha dtb a g n -- ) op-ssm-gate ;

\ in-place L2 normalisation of one head: x / sqrt(sum(x^2) + eps)
: ssm-l2-f32 ( x n -- ) ( F: eps -- )
  { x n }
  0e n 0 ?do x i 4 * + sf@ fdup f* f+ loop
  f+ fsqrt 1e fswap f/ { F: inv }
  n 0 ?do x i 4 * + sf@ inv f* x i 4 * + sf! loop ;

\ Selectable GGML-execution-matched L2 norm (`models.h:17`):
\ ggml_scale(ggml_rms_norm(x, eps / n), 1.0f / sqrtf(n))
: ssm-l2-f32-ggml ( x n -- ) ( F: eps -- )
  { x n }
  >f32 n s>f >f32 f/ >f32 { F: epsn }
  0e n 0 ?do x i 4 * + sf@ fdup f* >f32 f+ loop
  n s>f f/ >f32 epsn f+ >f32 fsqrt >f32
  1e fswap f/ >f32 { F: scale }
  1e n s>f >f32 fsqrt >f32 f/ >f32 { F: invsn }
  n 0 ?do
    x i 4 * + sf@ scale f* >f32 invsn f* >f32
    x i 4 * + sf!
  loop ;

' ssm-l2-f32 is op-ssm-l2

: q35r-l2 ( x n -- ) q35r-eps f@ op-ssm-l2 ;

Variable q35r-f-wp 0 q35r-f-wp !
Variable q35r-f-kd 0 q35r-f-kd !
Variable q35r-f-vd 0 q35r-f-vd !
Variable q35r-f-sk 0 q35r-f-sk !
Variable q35r-f-nk 0 q35r-f-nk !
Variable q35r-f-nv 0 q35r-f-nv !
Variable q35r-f-cd 0 q35r-f-cd !
Variable q35r-f-kk 0 q35r-f-kk !
Variable q35r-f-nh 0 q35r-f-nh !
Variable q35r-f-hk 0 q35r-f-hk !
Variable q35r-f-row 0 q35r-f-row !
Variable q35r-f-normw 0 q35r-f-normw !
Variable q35r-f-ch 0 q35r-f-ch !
Variable q35r-f-st 0 q35r-f-st !
Variable q35r-f-oh 0 q35r-f-oh !
FVariable q35r-f-dj
FVariable q35r-f-decay
FVariable q35r-f-scale
FVariable q35r-f-acc

\ Portable causal depthwise convolution + SiLU + rolling history, one token.
: ssm-conv-f32 ( x hist out newhist w conv-dim kernel -- )
  { xp hp outp nhp wp cd kk | nh ch hrow wrow }
  kk 1- to nh
  cd 0 ?do
    i to ch
    hp ch nh * 4 * + to hrow
    wp ch kk * 4 * + to wrow
    0e
    nh 0 ?do
      hrow i 4 * + sf@  wrow i 4 * + sf@ f*  f+
    loop
    xp ch 4 * + sf@  wrow nh 4 * + sf@ f*  f+
    \ SiLU is evaluated from the binary64 accumulator, then rounded once to FP32
    \ (matching the established portable contract).
    fdup fnegate fexp 1e f+ 1e fswap f/ f*
    outp ch 4 * + sf!
    nh 0 ?do
      i 1+ nh < if hrow i 1+ 4 * + sf@ else xp ch 4 * + sf@ then
      nhp ch nh * i + 4 * + sf!
    loop
  loop ;

\ Selectable GGML-execution-matched causal depthwise conv + NEON-matched SiLU.
\ Matches pinned GGML `ggml_compute_forward_ssm_conv_f32` (ops.cpp:9900-9907)
\ unfused FP32 accumulation followed by `ggml_v_silu` (`silu-f32-ggml`).
: ssm-conv-f32-ggml ( x hist out newhist w conv-dim kernel -- )
  { xp hp outp nhp wp cd kk | nh ch hrow wrow }
  kk 1- to nh
  cd 0 ?do
    i to ch
    hp ch nh * 4 * + to hrow
    wp ch kk * 4 * + to wrow
    0e
    nh 0 ?do
      hrow i 4 * + sf@  wrow i 4 * + sf@ f* >f32  f+ >f32
    loop
    xp ch 4 * + sf@  wrow nh 4 * + sf@ f* >f32  f+ >f32
    silu-f32-ggml
    outp ch 4 * + sf!
    nh 0 ?do
      i 1+ nh < if hrow i 1+ 4 * + sf@ else xp ch 4 * + sf@ then
      nhp ch nh * i + 4 * + sf!
    loop
  loop ;

: q35r-conv-step ( blk qkv -- )
  { blk qkv }
  qkv
  blk 0 q35r-conv-ptr
  q35r-b-conv
  q35r-b-newhist
  blk 10 s" ssm_conv1d.weight" q35r-rtid brain-tensor-data drop
  q35r-conv-dim @ q35r-kernel @
  op-ssm-conv
  q35r-b-conv q35r-conv-dim @ q35r-conv-hook ;

' ssm-conv-f32 is op-ssm-conv

: q35r-split ( -- )
  q35r-key-dim @ q35r-f-kd !
  q35r-value-dim @ q35r-f-vd !
  q35r-s-k @ q35r-f-sk !
  q35r-n-k @ q35r-f-nk !
  q35r-b-conv q35r-b-q q35r-f-kd @ q35-copy
  q35r-b-conv q35r-f-kd @ 4 * + q35r-b-k q35r-f-kd @ q35-copy
  q35r-b-conv q35r-f-kd @ 2 * 4 * + q35r-b-v q35r-f-vd @ q35-copy
  q35r-f-nk @ 0 ?do q35r-b-q i q35r-f-sk @ * 4 * + q35r-f-sk @ q35r-l2 loop
  q35r-f-nk @ 0 ?do q35r-b-k i q35r-f-sk @ * 4 * + q35r-f-sk @ q35r-l2 loop ;

\ Portable DeltaNet state update (decay -> prediction -> correction -> output).
: ssm-delta-f32 ( state q k v decay beta out n-v n-k s-k -- )
  { st qp kp vp dv bp outp nvh nkh skh }
  skh q35r-f-sk !  nvh q35r-f-nv !  nkh q35r-f-nk !
  1e skh s>f fsqrt f/ q35r-f-scale f!
  nvh 0 ?do
    i q35r-f-nk @ mod q35r-f-hk !
    i q35r-f-ch !
    st i q35r-f-sk @ * q35r-f-sk @ * 4 * + q35r-f-st !
    dv i 8 * + df@ q35r-f-decay f!
    q35r-f-sk @ q35r-f-sk @ * 0 ?do
      q35r-f-st @ i 4 * + sf@ q35r-f-decay f@ f* q35r-f-st @ i 4 * + sf!
    loop
    q35r-f-sk @ 0 ?do
      q35r-f-st @ i q35r-f-sk @ * 4 * + q35r-f-row !
      0e
      q35r-f-sk @ 0 ?do
        q35r-f-row @ i 4 * + sf@
        kp q35r-f-hk @ q35r-f-sk @ * 4 * + i 4 * + sf@ f* f+
      loop
      vp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf@ fswap f-
      bp q35r-f-ch @ 4 * + sf@ f*
      outp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf!
    loop
    q35r-f-sk @ 0 ?do
      q35r-f-st @ i q35r-f-sk @ * 4 * + q35r-f-row !
      outp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf@ q35r-f-dj f!
      q35r-f-sk @ 0 ?do
        q35r-f-row @ i 4 * + sf@
        q35r-f-dj f@ kp q35r-f-hk @ q35r-f-sk @ * 4 * + i 4 * + sf@ f* f+
        q35r-f-row @ i 4 * + sf!
      loop
    loop
    q35r-f-sk @ 0 ?do
      q35r-f-st @ i q35r-f-sk @ * 4 * + q35r-f-row !
      0e
      q35r-f-sk @ 0 ?do
        q35r-f-row @ i 4 * + sf@
        qp q35r-f-hk @ q35r-f-sk @ * 4 * + i 4 * + sf@ f* f+
      loop
      q35r-f-scale f@ f*
      outp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf!
    loop
  loop ;

\ Portable GGML-execution-matched DeltaNet state update (selectable, not default).
\ Matches pinned GGML ARM64 NEON `ggml_compute_forward_gated_delta_net_one_chunk`
\ (ops.cpp:11051) and `ggml_vec_dot_f32` (GGML_F32_STEP=16, 4x4 FP32 FMA lanes with
\ binary-tree + pairwise vaddvq_f32 reduction), FP32 expf decay, FP32 (v-sum)*beta,
\ FP32 FMA ggml_vec_mad_f32, and FP32 1/sqrtf(s_k) output scaling.
\ The default precision-preserving binary64 reference `ssm-delta-f32` above is unchanged.
Create ssm-ggml-acc 64 allot

: dot-f32-ggml-neon16 ( x y n -- ) ( F: -- r )
  { xp yp n | np }
  ssm-ggml-acc 64 0 fill
  n -16 and to np
  np 0 ?do
    16 0 do
      xp j i + 4 * + sf@  yp j i + 4 * + sf@ f*
      ssm-ggml-acc i 4 * + sf@ f+
      ssm-ggml-acc i 4 * + sf!
    loop
  16 +loop
  4 0 do
    ssm-ggml-acc i 4 * + sf@      ssm-ggml-acc i 8 + 4 * + sf@  f+ ssm-ggml-acc i 4 * + sf!
    ssm-ggml-acc i 4 + 4 * + sf@  ssm-ggml-acc i 12 + 4 * + sf@ f+ ssm-ggml-acc i 4 + 4 * + sf!
  loop
  4 0 do
    ssm-ggml-acc i 4 * + sf@  ssm-ggml-acc i 4 + 4 * + sf@ f+ ssm-ggml-acc i 4 * + sf!
  loop
  ssm-ggml-acc      sf@ ssm-ggml-acc 4 +  sf@ f+ >f32
  ssm-ggml-acc 8 +  sf@ ssm-ggml-acc 12 + sf@ f+ >f32
  f+ >f32
  n np ?do
    xp i 4 * + sf@  yp i 4 * + sf@ f*  f+ >f32
  loop ;

: ssm-delta-f32-ggml ( state q k v decay beta out n-v n-k s-k -- )
  { st qp kp vp dv bp outp nvh nkh skh }
  skh q35r-f-sk !  nvh q35r-f-nv !  nkh q35r-f-nk !
  1e skh s>f fsqrt >f32 f/ >f32 q35r-f-scale f!
  nvh 0 ?do
    i q35r-f-nk @ mod q35r-f-hk !
    i q35r-f-ch !
    st i q35r-f-sk @ * q35r-f-sk @ * 4 * + q35r-f-st !
    dv i 8 * + df@ >f32 q35r-f-decay f!
    q35r-f-sk @ q35r-f-sk @ * 0 ?do
      q35r-f-st @ i 4 * + sf@ q35r-f-decay f@ f* q35r-f-st @ i 4 * + sf!
    loop
    q35r-f-sk @ 0 ?do
      q35r-f-st @ i q35r-f-sk @ * 4 * +
      kp q35r-f-hk @ q35r-f-sk @ * 4 * +
      q35r-f-sk @ dot-f32-ggml-neon16
      vp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf@ fswap f- >f32
      bp q35r-f-ch @ 4 * + sf@ f*
      outp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf!
    loop
    q35r-f-sk @ 0 ?do
      q35r-f-st @ i q35r-f-sk @ * 4 * + q35r-f-row !
      outp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf@ q35r-f-dj f!
      q35r-f-sk @ 0 ?do
        q35r-f-dj f@ kp q35r-f-hk @ q35r-f-sk @ * 4 * + i 4 * + sf@ f*
        q35r-f-row @ i 4 * + sf@ f+
        q35r-f-row @ i 4 * + sf!
      loop
    loop
    q35r-f-sk @ 0 ?do
      q35r-f-st @ i q35r-f-sk @ * 4 * +
      qp q35r-f-hk @ q35r-f-sk @ * 4 * +
      q35r-f-sk @ dot-f32-ggml-neon16
      q35r-f-scale f@ f*
      outp q35r-f-ch @ q35r-f-sk @ * 4 * + i 4 * + sf!
    loop
  loop ;

: q35r-delta ( blk -- )
  { blk }
  q35r-n-v @ 0 ?do
    q35r-b-g i 4 * + sf@ fexp q35r-b-decay i 8 * + df!
  loop
  blk 0 q35r-state-ptr
  q35r-b-q q35r-b-k q35r-b-v q35r-b-decay q35r-b-beta q35r-b-attn
  q35r-n-v @ q35r-n-k @ q35r-s-k @
  op-ssm-delta ;

' ssm-delta-f32 is op-ssm-delta

: q35r-gate-out ( blk -- )
  { blk }
  q35r-s-k @ q35r-f-sk !
  q35r-n-v @ q35r-f-nv !
  blk 13 s" ssm_norm.weight" q35r-rtid brain-tensor-data drop q35r-f-normw !
  q35r-f-nv @ 0 ?do
    q35r-b-attn i q35r-f-sk @ * 4 * +
    q35r-f-normw @
    q35r-b-swiglu i q35r-f-sk @ * 4 * +
    q35r-f-sk @ q35r-eps f@ op-rmsnorm
  loop
  \ q35r-b-swiglu is dead until the FFN overwrites it later in this block.
  \ Use it as the staging buffer so gate, up and dst are disjoint.  The
  \ replacement contract for op-silu-mul does not require up == dst.
  q35r-b-z q35r-b-swiglu q35r-b-gated q35r-value-dim @ op-silu-mul ;

\ ---------------------------------------------------------------------------
\ Block execution
\ ---------------------------------------------------------------------------
: q35r-require-linear ( blk -- )
  dup q35-n-layer @ >= if
    s" q35r: block is outside the executable text trunk" exception throw
  then
  q35-full? if s" q35r: block is not a linear-attention block" exception throw then ;

: q35r-block-inner ( inp out pos blk -- )
  { inp out pos blk }
  blk q35r-require-linear
  q35-d-model @ { d }
  q35-d-ff @ { ff }
  \ Keep the locals frame small: Gforth's catch/throw can corrupt the
  \ exception value when a word with a large locals frame throws.
  { | t }
  q35r-b-q8 to q35-gemv-q8-scratch
  q35r-b-bf16 to q35-gemv-bf16-scratch

  q35r-t0 to t
  inp q35r-b-xnorm q35r-b-qkv q35r-b-z q35r-b-beta q35r-b-alpha 1 blk pos false op-layer-pre if
    t q35r-prof-proj-us q35r-t+
    q35r-t0 to t
    q35r-b-qkv q35r-b-z q35r-b-beta q35r-b-alpha q35r-b-gated 1 blk pos op-layer-linear-core if
      t q35r-prof-delta-us q35r-t+
      q35r-t0 to t
      q35r-b-gated inp out 1 blk pos false op-layer-post if
        t q35r-prof-ffn-us q35r-t+
      else
        blk 6 s" ssm_out.weight" q35r-rtid q35r-b-gated q35r-b-out q35-gemv
        t q35r-prof-outproj-us q35r-t+
        inp q35r-b-out q35r-b-res d op-vec-add
        q35r-b-res
        blk 1 s" post_attention_norm.weight" q35r-rtid brain-tensor-data drop
        q35r-b-post d q35r-eps f@ op-rmsnorm
        q35r-t0 to t
        blk 8 s" ffn_up.weight" q35r-rtid
        blk 7 s" ffn_gate.weight" q35r-rtid
        blk 9 s" ffn_down.weight" q35r-rtid
        q35r-b-post q35r-b-down 1 d ff blk pos op-ffn-chain 0= if
          q35-prep-reset
          op-proj-group-begin
          blk 8 s" ffn_up.weight"   q35r-rtid q35r-b-post q35r-b-up   q35-gemv-shared
          blk 7 s" ffn_gate.weight" q35r-rtid q35r-b-post q35r-b-gate q35-gemv-shared
          op-proj-group-commit
          op-proj-group-wait
          q35r-b-gate q35r-b-up q35r-b-swiglu ff op-silu-mul
          q35r-b-swiglu ff q35-ffn-act-hook
          blk 9 s" ffn_down.weight" q35r-rtid q35r-b-swiglu q35r-b-down q35-gemv
        then
        t q35r-prof-ffn-us q35r-t+
        q35r-b-res q35r-b-down out d op-vec-add
      then
      exit
    then
    op-rec-state-sync
    q35r-b-beta q35r-n-v @ q35r-sigmoid
    q35r-b-alpha
    blk 11 s" ssm_dt.bias" q35r-rtid brain-tensor-data drop
    blk 12 s" ssm_a"       q35r-rtid brain-tensor-data drop
    q35r-b-g
    q35r-n-v @
    q35r-gate
    t q35r-prof-gate-us q35r-t+
  else
  inp blk 0 s" attn_norm.weight" q35r-rtid brain-tensor-data drop
  q35r-b-xnorm d q35r-eps f@ op-rmsnorm
  t q35r-prof-norm-us q35r-t+

  \ Group all Q8_0 pre-projections and commit asynchronously so GPU executes
  \ concurrently with CPU F16 projections (attn_gate, ssm_beta, ssm_alpha) and,
  \ when beta/alpha are not Q8_0, also with q35r-sigmoid and q35r-gate.
  q35r-t0 to t
  q35-prep-reset
  op-proj-group-begin
  blk 2 s" attn_qkv.weight"  q35r-rtid brain-tensor-type 8 = if
    blk 2 s" attn_qkv.weight"  q35r-rtid q35r-b-xnorm q35r-b-qkv   q35-gemv-shared
  then
  blk 3 s" attn_gate.weight" q35r-rtid brain-tensor-type 8 = if
    blk 3 s" attn_gate.weight" q35r-rtid q35r-b-xnorm q35r-b-z     q35-gemv-shared
  then
  blk 4 s" ssm_beta.weight"  q35r-rtid brain-tensor-type 8 = if
    blk 4 s" ssm_beta.weight"  q35r-rtid q35r-b-xnorm q35r-b-beta  q35-gemv-shared
  then
  blk 5 s" ssm_alpha.weight" q35r-rtid brain-tensor-type 8 = if
    blk 5 s" ssm_alpha.weight" q35r-rtid q35r-b-xnorm q35r-b-alpha q35-gemv-shared
  then
  op-proj-group-commit

  blk 2 s" attn_qkv.weight"  q35r-rtid brain-tensor-type 8 <> if
    blk 2 s" attn_qkv.weight"  q35r-rtid q35r-b-xnorm q35r-b-qkv   q35-gemv-shared
  then
  blk 3 s" attn_gate.weight" q35r-rtid brain-tensor-type 8 <> if
    blk 3 s" attn_gate.weight" q35r-rtid q35r-b-xnorm q35r-b-z     q35-gemv-shared
  then
  blk 4 s" ssm_beta.weight"  q35r-rtid brain-tensor-type 8 <> if
    blk 4 s" ssm_beta.weight"  q35r-rtid q35r-b-xnorm q35r-b-beta  q35-gemv-shared
  then
  blk 5 s" ssm_alpha.weight" q35r-rtid brain-tensor-type 8 <> if
    blk 5 s" ssm_alpha.weight" q35r-rtid q35r-b-xnorm q35r-b-alpha q35-gemv-shared
  then
  t q35r-prof-proj-us q35r-t+

  blk 4 s" ssm_beta.weight"  q35r-rtid brain-tensor-type 8 =
  blk 5 s" ssm_alpha.weight" q35r-rtid brain-tensor-type 8 = or if
    op-proj-group-wait
    q35r-t0 to t
    q35r-b-beta q35r-n-v @ q35r-sigmoid
    q35r-b-alpha
    blk 11 s" ssm_dt.bias" q35r-rtid brain-tensor-data drop
    blk 12 s" ssm_a"       q35r-rtid brain-tensor-data drop
    q35r-b-g
    q35r-n-v @
    q35r-gate
    t q35r-prof-gate-us q35r-t+
  else
    q35r-t0 to t
    q35r-b-beta q35r-n-v @ q35r-sigmoid
    q35r-b-alpha
    blk 11 s" ssm_dt.bias" q35r-rtid brain-tensor-data drop
    blk 12 s" ssm_a"       q35r-rtid brain-tensor-data drop
    q35r-b-g
    q35r-n-v @
    q35r-gate
    t q35r-prof-gate-us q35r-t+
    op-proj-group-wait
  then
  then

  op-rec-state-sync
  q35r-t0 to t
  blk q35r-b-qkv q35r-conv-step
  q35r-split
  t q35r-prof-conv-us q35r-t+

  q35r-t0 to t
  blk q35r-delta
  t q35r-prof-delta-us q35r-t+

  q35r-t0 to t
  blk q35r-gate-out
  q35r-b-gated inp out 1 blk pos false op-layer-post if
    t q35r-prof-ffn-us q35r-t+
  else
    blk 6 s" ssm_out.weight" q35r-rtid q35r-b-gated q35r-b-out q35-gemv
    t q35r-prof-outproj-us q35r-t+

    inp q35r-b-out q35r-b-res d op-vec-add

    q35r-b-res
    blk 1 s" post_attention_norm.weight" q35r-rtid brain-tensor-data drop
    q35r-b-post d q35r-eps f@ op-rmsnorm

    q35r-t0 to t
    blk 8 s" ffn_up.weight" q35r-rtid
    blk 7 s" ffn_gate.weight" q35r-rtid
    blk 9 s" ffn_down.weight" q35r-rtid
    q35r-b-post q35r-b-down 1 d ff blk pos op-ffn-chain 0= if
      q35-prep-reset
      op-proj-group-begin
      blk 8 s" ffn_up.weight"   q35r-rtid q35r-b-post q35r-b-up   q35-gemv-shared
      blk 7 s" ffn_gate.weight" q35r-rtid q35r-b-post q35r-b-gate q35-gemv-shared
      op-proj-group-commit
      op-proj-group-wait
      q35r-b-gate q35r-b-up q35r-b-swiglu ff op-silu-mul
      q35r-b-swiglu ff q35-ffn-act-hook
      blk 9 s" ffn_down.weight" q35r-rtid q35r-b-swiglu q35r-b-down q35-gemv
    then
    t q35r-prof-ffn-us q35r-t+

    q35r-b-res q35r-b-down out d op-vec-add
  then

  q35r-t0 to t
  q35r-kernel @ 1 > if
    q35r-b-newhist
    blk 0 q35r-conv-ptr
    q35r-conv-dim @ q35r-kernel @ 1- * 4 *
    move
  then
  t q35r-prof-state-us q35r-t+ ;

Variable q35r-t-in 0 q35r-t-in !
Variable q35r-t-out 0 q35r-t-out !
Variable q35r-t-pos 0 q35r-t-pos !
Variable q35r-t-blk 0 q35r-t-blk !

: q35r-block-token ( inp out pos blk -- )
  q35r-t-blk ! q35r-t-pos ! q35r-t-out ! q35r-t-in !
  ?q35r-valid
  q35r-ensure-bf16-scratch
  q35r-len @ q35r-cap @ >= if s" q35r: state capacity exhausted" exception throw then
  q35r-t-pos @ q35r-last-pos @ > 0= if
    s" q35r: positions must increase strictly" exception throw
  then
  q35r-len @ q35r-save-len !
  q35r-last-pos @ q35r-save-pos !
  q35r-t-pos @ q35r-last-pos !
  q35r-t-in @ q35r-t-out @ q35r-t-pos @ q35r-t-blk @
  ['] q35r-block-inner catch ?dup if
    \ Stack: inp out pos blk code. Preserve the original exception code
    \ while discarding the four restored arguments.
    >r 2drop 2drop
    ['] op-proj-group-abort catch drop
    ['] op-rec-state-invalidate catch drop
    q35r-save-len @ q35r-len !
    q35r-save-pos @ q35r-last-pos !
    0 q35r-valid !
    r> throw
  then
  q35r-len @ 1+ q35r-len ! ;

: q35r-block-seq ( inp out pos0 seq blk -- )
  { inp out pos0 seq blk }
  seq 0 ?do
    inp i q35-d-model @ * 4 * +
    out i q35-d-model @ * 4 * +
    pos0 i +
    blk
    q35r-block-token
  loop ;

\ ---------------------------------------------------------------------------
\ Batched Gated DeltaNet recurrent block (`B` causal tokens `[pos0 .. pos0+B-1]`)
\ Shares weight reads across all `B` tokens on attn_qkv, attn_gate, ssm_beta,
\ ssm_alpha, ssm_out, ffn_up, ffn_gate, and ffn_down while advancing causal
\ depthwise conv1d history and Gated DeltaNet recurrent matrices strictly in
\ causal order `t = 0 .. B-1`.
\ ---------------------------------------------------------------------------
Variable q35r-bb-dtb
Variable q35r-bb-a
Variable q35r-bb-cw
Variable q35r-bb-nw
Variable q35r-bb-an

: q35r-block-batch-rec-step ( t blk -- )
  { t blk | beta-t alpha-t qkv-t z-t gated-t nv sk vd }
  q35r-n-v @       to nv
  q35r-s-k @       to sk
  q35r-value-dim @ to vd
  q35b-beta  t nv * 4 * +               to beta-t
  q35b-alpha t nv * 4 * +               to alpha-t
  q35b-bufa  t q35r-conv-dim @ * 4 * +  to qkv-t
  q35b-bufb  t vd * 4 * +               to z-t
  q35b-bufc  t vd * 4 * +               to gated-t

  beta-t nv q35r-sigmoid
  alpha-t q35r-bb-dtb @ q35r-bb-a @ q35r-b-g nv q35r-gate

  \ Causal depthwise conv1d + immediate history commit for next token t+1
  qkv-t
  blk 0 q35r-conv-ptr
  q35r-b-conv
  q35r-b-newhist
  q35r-bb-cw @
  q35r-conv-dim @ q35r-kernel @
  op-ssm-conv
  q35r-kernel @ 1 > if
    q35r-b-newhist  blk 0 q35r-conv-ptr  q35r-conv-layer-bytes  move
  then

  q35r-split

  nv 0 ?do
    q35r-b-g i 4 * + sf@ fexp q35r-b-decay i 8 * + df!
  loop
  blk 0 q35r-state-ptr
  q35r-b-q q35r-b-k q35r-b-v q35r-b-decay beta-t q35r-b-attn
  nv q35r-n-k @ sk
  op-ssm-delta

  nv 0 ?do
    q35r-b-attn   i sk * 4 * +
    q35r-bb-nw @
    q35r-b-swiglu i sk * 4 * +
    sk q35r-eps f@ op-rmsnorm
  loop
  z-t q35r-b-swiglu gated-t vd op-silu-mul ;

Variable q35r-bb-in  0 q35r-bb-in !
Variable q35r-bb-out 0 q35r-bb-out !
Variable q35r-bb-pos 0 q35r-bb-pos !
Variable q35r-bb-cnt 0 q35r-bb-cnt !
Variable q35r-bb-blk 0 q35r-bb-blk !

: q35r-block-batch-inner ( inp out B blk -- )
  { inp out B blk | d ff }
  blk q35r-require-linear
  q35-d-model @ to d
  q35-d-ff @    to ff
  q35b-q8   to q35-gemm-q8-scratch
  q35b-bf16 to q35-gemm-bf16-scratch

  \ 1 & 2. Batched input RMSNorm + attn_qkv/gate/beta/alpha projections
  q35r-t0 { tp }
  0 { lc-done }
  inp q35b-norm q35b-bufa q35b-bufb q35b-beta q35b-alpha B blk q35r-bb-pos @ false op-layer-pre if
    tp q35r-prof-proj-us q35r-t+
    q35r-t0 to tp
    q35b-bufa q35b-bufb q35b-beta q35b-alpha q35b-bufc B blk q35r-bb-pos @ op-layer-linear-core if
      1 to lc-done
      tp q35r-prof-delta-us q35r-t+
    then
  else
  blk 0 s" attn_norm.weight" q35r-rtid brain-tensor-data drop q35r-bb-an !
  B 0 ?do
    inp       i d * 4 * +
    q35r-bb-an @
    q35b-norm i d * 4 * +
    d q35r-eps f@ op-rmsnorm
  loop
  tp q35r-prof-norm-us q35r-t+

  \ 2. Batched attn_qkv, attn_gate, ssm_beta, ssm_alpha projections (grouped/overlapped)
  q35r-t0 to tp
  q35-bprep-reset
  op-proj-group-begin
  blk 2 s" attn_qkv.weight"  q35r-rtid brain-tensor-type 8 = if
    blk 2 s" attn_qkv.weight"  q35r-rtid q35b-norm q35b-bufa  B q35-gemm-shared
  then
  blk 3 s" attn_gate.weight" q35r-rtid brain-tensor-type 8 = if
    blk 3 s" attn_gate.weight" q35r-rtid q35b-norm q35b-bufb  B q35-gemm-shared
  then
  blk 4 s" ssm_beta.weight"  q35r-rtid brain-tensor-type 8 = if
    blk 4 s" ssm_beta.weight"  q35r-rtid q35b-norm q35b-beta  B q35-gemm-shared
  then
  blk 5 s" ssm_alpha.weight" q35r-rtid brain-tensor-type 8 = if
    blk 5 s" ssm_alpha.weight" q35r-rtid q35b-norm q35b-alpha B q35-gemm-shared
  then
  op-proj-group-commit

  blk 2 s" attn_qkv.weight"  q35r-rtid brain-tensor-type 8 <> if
    blk 2 s" attn_qkv.weight"  q35r-rtid q35b-norm q35b-bufa  B q35-gemm-shared
  then
  blk 3 s" attn_gate.weight" q35r-rtid brain-tensor-type 8 <> if
    blk 3 s" attn_gate.weight" q35r-rtid q35b-norm q35b-bufb  B q35-gemm-shared
  then
  blk 4 s" ssm_beta.weight"  q35r-rtid brain-tensor-type 8 <> if
    blk 4 s" ssm_beta.weight"  q35r-rtid q35b-norm q35b-beta  B q35-gemm-shared
  then
  blk 5 s" ssm_alpha.weight" q35r-rtid brain-tensor-type 8 <> if
    blk 5 s" ssm_alpha.weight" q35r-rtid q35b-norm q35b-alpha B q35-gemm-shared
  then
  op-proj-group-wait
  tp q35r-prof-proj-us q35r-t+
  then

  \ 3. Causal recurrent conv1d + DeltaNet state updates -> q35b-bufc [B, value_dim]
  lc-done 0= if
    op-rec-state-sync
    q35r-t0 to tp
    blk 11 s" ssm_dt.bias"       q35r-rtid brain-tensor-data drop q35r-bb-dtb !
    blk 12 s" ssm_a"             q35r-rtid brain-tensor-data drop q35r-bb-a   !
    blk 10 s" ssm_conv1d.weight" q35r-rtid brain-tensor-data drop q35r-bb-cw  !
    blk 13 s" ssm_norm.weight"   q35r-rtid brain-tensor-data drop q35r-bb-nw  !
    B 0 ?do
      i blk q35r-block-batch-rec-step
    loop
    tp q35r-prof-delta-us q35r-t+
  then

  \ 4 & 5. Batched ssm_out + res1 + post_attn_norm + FFN + final residual -> out
  q35r-t0 to tp
  q35b-bufc inp out B blk q35r-bb-pos @ false op-layer-post if
    tp q35r-prof-ffn-us q35r-t+
  else
    blk 6 s" ssm_out.weight" q35r-rtid q35b-bufc q35b-norm B q35-gemm
    tp q35r-prof-outproj-us q35r-t+
    q35r-t0 to tp
    blk 1 s" post_attention_norm.weight" q35r-rtid brain-tensor-data drop q35r-bb-an !
    inp q35b-norm q35b-res B d * op-vec-add
    tp q35r-prof-elem-us q35r-t+
    q35r-t0 to tp
    B 0 ?do
      q35b-res  i d * 4 * +
      q35r-bb-an @
      q35b-norm i d * 4 * +
      d q35r-eps f@ op-rmsnorm
    loop
    tp q35r-prof-norm-us q35r-t+

    q35r-t0 to tp
    blk 8 s" ffn_up.weight" q35r-rtid
    blk 7 s" ffn_gate.weight" q35r-rtid
    blk 9 s" ffn_down.weight" q35r-rtid
    q35b-norm q35b-norm B d ff blk q35r-bb-pos @ op-ffn-chain 0= if
      q35-bprep-reset
      op-proj-group-begin
      blk 8 s" ffn_up.weight"   q35r-rtid q35b-norm q35b-bufa B q35-gemm-shared
      blk 7 s" ffn_gate.weight" q35r-rtid q35b-norm q35b-bufb B q35-gemm-shared
      op-proj-group-commit
      op-proj-group-wait
      q35b-bufb q35b-bufa q35b-bufc B ff * op-silu-mul
      blk 9 s" ffn_down.weight" q35r-rtid q35b-bufc q35b-norm B q35-gemm
    then
    tp q35r-prof-ffn-us q35r-t+
    q35r-t0 to tp
    q35b-res q35b-norm out B d * op-vec-add
    tp q35r-prof-elem-us q35r-t+
  then ;

: q35r-block-batch ( inp out pos0 B blk -- )
  q35r-bb-blk ! q35r-bb-cnt ! q35r-bb-pos ! q35r-bb-out ! q35r-bb-in !
  ?q35r-valid
  q35r-len @ q35r-bb-cnt @ + q35r-cap @ > if
    s" q35r: state capacity exhausted" exception throw
  then
  q35r-bb-pos @ q35r-last-pos @ > 0= if
    s" q35r: positions must increase strictly" exception throw
  then
  q35r-len @ q35r-save-len !
  q35r-last-pos @ q35r-save-pos !
  q35r-bb-pos @ q35r-bb-cnt @ + 1- q35r-last-pos !
  q35r-bb-in @ q35r-bb-out @ q35r-bb-cnt @ q35r-bb-blk @
  ['] q35r-block-batch-inner catch ?dup if
    >r 2drop 2drop
    ['] op-proj-group-abort catch drop
    ['] op-rec-state-invalidate catch drop
    q35r-save-len @ q35r-len !
    q35r-save-pos @ q35r-last-pos !
    0 q35r-valid !
    r> throw
  then
  q35r-len @ q35r-bb-cnt @ + q35r-len ! ;
