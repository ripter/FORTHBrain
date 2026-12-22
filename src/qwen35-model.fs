\ FORTHBrain Experiment 009G.2 — complete qwen35 text-trunk execution.
\
\ Composes the independently validated full-attention blocks (009E) and gated
\ delta-net recurrent blocks (009F) into one text-only model pass:
\
\   token_embd row -> blocks 0..n_layer-1 -> output_norm -> vocabulary projection
\
\ The model owns the whole-sequence hybrid state (full-attention KV, recurrent
\ matrices, convolution histories) and the committed token history. Block
\ mathematics stays in src/qwen35-block.fs and src/qwen35-recurrent.fs.
\
\ Interface (complete model):
\   q35m-init                 ( -- )             metadata/tensor validation
\   q35m-alloc                ( max-seq -- )     allocate model + hybrid state
\   q35m-free                 ( -- )
\   q35m-reset                ( -- )
\   q35m-valid?               ( -- flag )
\   q35m-len / q35m-cap / q35m-context / q35m-vocab / q35m-layers
\   q35m-mem-bytes            ( -- n )
\   q35m-embedding            ( tok dst -- )
\   q35m-step                 ( tok logits-or-0 -- )
\   q35m-prefill              ( ids n logits-or-0 -- )
\   q35m-forward-last         ( ids logits-or-0 pos0 seq -- )
\   q35m-rebuild              ( logits-or-0 -- )
\   q35m-logits               ( logits -- )
\   q35m-hidden               ( -- addr n )
\   q35m-history              ( -- addr n )
\   q35m-layer-hook           ( addr n layer -- )  observation only
\
\ The architecture package validates the 0.8B configuration for ordinary
\ loads and the exact Qwen3.8-27B configuration for experimental loads.

require qwen35-recurrent.fs
require interactive-gemv.fs
require backends.fs
require pool-state.fs
require progress.fs
require batch-config.fs
require kernel-contract.fs

Variable q35m-inited      0 q35m-inited !
Variable q35m-ready       0 q35m-ready !
Variable q35m-valid       0 q35m-valid !
Variable q35m-len-v         0 q35m-len-v !
Variable q35m-cap-v         0 q35m-cap-v !
Variable q35m-context-v     0 q35m-context-v !
Variable q35m-vocab-v       0 q35m-vocab-v !
Variable q35m-pos0-v        0 q35m-pos0-v !
Variable q35m-tok-tid    -1 q35m-tok-tid !
Variable q35m-out-tid    -1 q35m-out-tid !
Variable q35m-norm-tid   -1 q35m-norm-tid !
Variable q35m-tied        0 q35m-tied !
Variable q35m-tok-type    0 q35m-tok-type !
Variable q35m-tok-row-bytes 0 q35m-tok-row-bytes !
Variable q35m-out-type    0 q35m-out-type !
Variable q35m-mem-sz      0 q35m-mem-sz !
Variable q35m-bound-map   0 q35m-bound-map !
Variable q35m-bound-gen   0 q35m-bound-gen !
Variable q35m-expect-logits 0 q35m-expect-logits !
Variable q35m-in-forward    0 q35m-in-forward !

0 Value q35m-tok-data
0 Value q35m-norm-data
0 Value q35m-x
0 Value q35m-y
0 Value q35m-toks

Defer q35m-layer-hook ( addr n layer -- )
: q35m-noop-layer-hook ( addr n layer -- ) 2drop drop ;
' q35m-noop-layer-hook is q35m-layer-hook

\ Use one writer for both the saved and live signatures. Keep the published
\ token (binding checks use exact tokens) and its effective execution target.
: q35m-sig-cell ( a x -- a' ) over ! cell+ ;
: q35m-sig-xt ( a xt -- a' )
  tuck q35m-sig-cell swap contract-forward-target q35m-sig-cell ;

: q35m-sig-kernel ( a rec role xt -- a' )
  { a rec role xt }
  xt contract-forward-target { target }
  a xt q35m-sig-cell target q35m-sig-cell
  rec role target contract-kernel-tier q35m-sig-cell ;

: q35m-sig-family ( a rec -- a' )
  { a rec }
  a
  rec contract-tier-field @                     q35m-sig-cell
  rec contract-min-align-field @                q35m-sig-cell
  rec contract-batch-capable @ 0<>               q35m-sig-cell
  rec contract-worker-invariant @ 0<>           q35m-sig-cell
  rec contract-m-parity @ 0<>                    q35m-sig-cell
  rec contract-min-k @                          q35m-sig-cell
  rec contract-max-b @                          q35m-sig-cell
  rec contract-pool-safe @ 0<>                  q35m-sig-cell
  rec contract-layout-extended?                 q35m-sig-cell
  rec contract-k-blk @                          q35m-sig-cell
  \ Binding checks compare these identities. Forwarded live operations are
  \ resolved separately below; these cells themselves are not executed.
  rec contract-gemv-xt @                         q35m-sig-cell
  rec contract-op-mm-xt @                        q35m-sig-cell
  rec contract-pool-gemv-slot @                  q35m-sig-cell
  rec contract-pool-descriptor @                 q35m-sig-cell
  rec contract-pool-descriptor cell+ @           q35m-sig-cell
  rec contract-pool-descriptor 2 cells + @       q35m-sig-cell
  rec CONTRACT-GEMV rec contract-conc-gemv-xt @   q35m-sig-kernel
  rec CONTRACT-RAW rec contract-gemm-raw-xt @     q35m-sig-kernel
  rec CONTRACT-INLINE rec contract-gemm-single-xt @ q35m-sig-kernel ;

\ Five scalar cells, 52 token/target pairs, and three 25-cell family records.
5 52 2 * + 3 25 * + cells constant /q35m-sig
Create q35m-sig /q35m-sig allot
Create q35m-cur-sig /q35m-sig allot

: q35m-write-sig ( a -- a' )
  brain-map-addr @                q35m-sig-cell
  brain-gen-id @                  q35m-sig-cell
  pool-partition-compat-nw        q35m-sig-cell
  kernel-contract-profile @       q35m-sig-cell
  op-backend-exec-id              q35m-sig-cell
  action-of op-rmsnorm            q35m-sig-xt
  action-of op-silu-mul           q35m-sig-xt
  action-of op-attn-cached        q35m-sig-xt
  action-of op-matvec-q8_0        q35m-sig-xt
  action-of op-matvec-f16         q35m-sig-xt
  action-of op-matvec-bf16        q35m-sig-xt
  action-of op-matvec-f32         q35m-sig-xt
  action-of op-quant-q8_0         q35m-sig-xt
  action-of q35-attn-gate-hook    q35m-sig-xt
  action-of q35r-conv-hook        q35m-sig-xt
  action-of q35m-layer-hook       q35m-sig-xt
  action-of op-f16-row>f32        q35m-sig-xt
  action-of op-bf16-row>f32       q35m-sig-xt
  action-of op-ssm-delta          q35m-sig-xt
  action-of op-ssm-conv           q35m-sig-xt
  action-of op-bf16-prepare       q35m-sig-xt
  action-of op-ssm-l2             q35m-sig-xt
  action-of op-ssm-sigmoid        q35m-sig-xt
  action-of op-ssm-gate           q35m-sig-xt
  action-of op-sigmoid-mul        q35m-sig-xt
  action-of op-vec-add            q35m-sig-xt
  pool-q8-kernel @                q35m-sig-xt
  pool-f16-kernel @               q35m-sig-xt
  pool-bf16-kernel @              q35m-sig-xt
  action-of q35-ffn-act-hook      q35m-sig-xt
  action-of op-quant-q8_0-batch   q35m-sig-xt
  action-of op-bf16-prepare-batch q35m-sig-xt
  action-of op-matmul-q8_0        q35m-sig-xt
  action-of op-matmul-f16         q35m-sig-xt
  action-of op-matmul-bf16        q35m-sig-xt
  action-of op-matmul-f32         q35m-sig-xt
  pool-q8-gemm-kernel @           q35m-sig-xt
  pool-f16-gemm-kernel @          q35m-sig-xt
  pool-bf16-gemm-kernel @         q35m-sig-xt
  pool-partition-identity         q35m-sig-xt
  action-of op-proj-group-begin   q35m-sig-xt
  action-of op-proj-group-commit  q35m-sig-xt
  action-of op-proj-group-wait    q35m-sig-xt
  action-of op-proj-group-abort   q35m-sig-xt
  action-of op-backend-state-ok?  q35m-sig-xt
  action-of op-backend-exec-id    q35m-sig-xt
  action-of op-backend-reuse-ok?  q35m-sig-xt
  action-of op-ffn-chain          q35m-sig-xt
  action-of op-layer-pre          q35m-sig-xt
  action-of op-layer-post         q35m-sig-xt
  action-of op-final-norm         q35m-sig-xt
  action-of op-final-logits       q35m-sig-xt
  action-of op-graph-flush        q35m-sig-xt
  action-of op-layer-linear-core  q35m-sig-xt
  action-of op-rec-state-reset    q35m-sig-xt
  action-of op-rec-state-sync     q35m-sig-xt
  action-of op-rec-state-invalidate q35m-sig-xt
  kernel-contract-q8              q35m-sig-family
  kernel-contract-f16             q35m-sig-family
  kernel-contract-bf16            q35m-sig-family ;

: q35m-snapshot ( -- ) q35m-sig q35m-write-sig drop ;

: q35m-sig-matches? ( -- flag )
  q35m-cur-sig q35m-write-sig drop
  q35m-sig /q35m-sig q35m-cur-sig /q35m-sig compare 0= ;

: q35m-bind-data ( -- )
  q35m-tok-tid @ 0< if s" q35m: token embedding is not initialized" exception throw then
  q35m-norm-tid @ 0< if s" q35m: output norm is not initialized" exception throw then
  q35m-tok-tid @ brain-tensor-data drop to q35m-tok-data
  q35m-norm-tid @ brain-tensor-data drop to q35m-norm-data ;

: q35m-ready? ( -- flag )
  q35m-ready @ 0<> brain-open? and
  q35m-tok-data 0<> and q35m-norm-data 0<> and
  q35m-bound-map @ brain-map-addr @ = and
  q35m-bound-gen @ brain-gen-id @ = and ;

: q35m-lengths-consistent? ( -- flag )
  q35m-len-v @ q35-kv-len-v @ <> if false exit then
  q35m-len-v @ q35r-len @ <> if false exit then
  q35m-len-v @ 0= if true exit then
  q35r-n-linear @ 0= if true exit then
  q35m-pos0-v @ q35m-len-v @ + 1- q35r-last-pos @ = ;

: q35m-valid? ( -- flag )
  q35m-ready? q35m-valid @ 0<> and q35m-sig-matches? and
  op-backend-state-ok? and
  q35-kv-valid? and q35r-valid? and q35m-lengths-consistent? and ;

: ?q35m-ready ( -- )
  q35m-ready 0= if s" q35m: call q35m-alloc first" exception throw then
  q35m-ready? 0= if s" q35m: Brain instance changed; re-allocate model state" exception throw then ;

: ?q35m-valid ( -- )
  ?q35m-ready
  q35m-valid? 0= if s" q35m: model state is invalid; reset or rebuild" exception throw then ;

: q35m-len ( -- n ) q35m-len-v @ ;
: q35m-pos0 ( -- n ) q35m-pos0-v @ ;
: q35m-cap ( -- n ) q35m-cap-v @ ;
: q35m-context ( -- n ) q35m-context-v @ ;
: q35m-vocab ( -- n ) q35m-vocab-v @ ;
: q35m-layers ( -- n ) q35-n-layer @ ;
: q35m-mem-bytes ( -- n ) q35m-mem-sz @ ;
: q35m-state-bytes ( -- n )
  q35-kv-mem-bytes
  q35r-n-linear @ q35r-conv-layer-bytes * +
  q35r-n-linear @ q35r-rec-layer-bytes * +
  q35m-cap-v @ cells + ;
: q35m-scratch-bytes ( -- n ) q35m-mem-bytes q35m-state-bytes - ;

\ Accurate post-allocation accounting. q35m-mem-bytes retains its historical
\ meaning (KV + recurrent state + two activation vectors + token history) for
\ archive compatibility; this word adds both block-scratch pools that the
\ original 009G.2 figure omitted.
: q35m-alloc-bytes ( -- n )
  q35-kv-mem-bytes
  q35r-mem-bytes +
  q35-scratch-bytes +
  q35r-scratch-bytes +
  q35-d-model @ 8 * +
  q35m-cap-v @ cells + ;

: q35m-block-scratch-bytes ( -- n ) q35-scratch-bytes ;
: q35m-recurrent-scratch-bytes ( -- n ) q35r-scratch-bytes ;
: q35m-batch-scratch-bytes ( -- n ) q35b-bytes @ ;
: q35m-history ( -- addr len ) q35m-toks q35m-len-v @ ;
: q35m-hidden ( -- addr n ) op-graph-flush q35m-x q35-d-model @ 4 * ;

\ ---- metadata / tensor validation ----------------------------------------

\ F32=0, F16=1, Q8_0=8, BF16=30.  Q8_0 embedding rows are stored as 34-byte
\ blocks of 32 elements, so the row width must be an exact multiple of 32.
: q35m-type-embeddable? ( type -- flag )
  dup 0 = over 1 = or over 8 = or over 30 = or nip ;

\ Checked row size for a contiguous embedding row of `d` elements.
: q35m-emb-row-bytes ( type d -- n )
  { type d }
  d 0<= if s" q35m: invalid embedding width" exception throw then
  type case
    0  of d 4 * endof
    1  of d 2 * endof
    30 of d 2 * endof
    8  of
      d 32 mod 0<> if s" q35m: Q8_0 embedding width is not a multiple of 32" exception throw then
      d 32 / 34 *
    endof
    s" q35m: unsupported token_embd type" exception throw
  endcase ;

: q35m-init ( -- )
  ?brain-open
  q35m-ready @ if s" q35m: free the current model state first" exception throw then
  q35-init
  0 q35r-inited !          \ re-validate recurrent metadata for this Brain
  q35r-init

  s" token_embd.weight" brain-tensor-find
  dup 0< if drop s" q35m: missing token_embd.weight" exception throw then
  q35m-tok-tid !
  q35m-tok-tid @ brain-tensor-ndims 2 <> if
    s" q35m: token_embd must be a rank-2 matrix" exception throw
  then
  q35m-tok-tid @ 0 brain-tensor-ne q35-d-model @ <> if
    s" q35m: token_embd K dimension mismatch" exception throw
  then
  q35m-tok-tid @ 1 brain-tensor-ne q35m-vocab-v !
  q35m-vocab-v @ 0<= if s" q35m: invalid embedding row count" exception throw then
  q35m-tok-tid @ brain-tensor-type q35m-tok-type !
  q35m-tok-type @ q35m-type-embeddable? 0= if
    s" q35m: token_embd must be F32, F16, Q8_0 or BF16" exception throw
  then
  q35m-tok-type @ q35-d-model @ q35m-emb-row-bytes q35m-tok-row-bytes !
  q35m-vocab-v @ q35m-tok-row-bytes @ * q35m-tok-tid @ brain-tensor-nbytes <> if
    s" q35m: token_embd extent does not match rows * row bytes" exception throw
  then

  s" tokenizer.ggml.tokens" brain-kv-find dup 0< if
    drop s" q35m: missing tokenizer.ggml.tokens" exception throw
  then
  dup brain-kv-arr-type GGUF-T-STRING <> if
    drop s" q35m: tokenizer.ggml.tokens must be a string array" exception throw
  then
  brain-kv-arr-len q35m-vocab-v @ <> if
    s" q35m: vocabulary size disagrees with tokenizer" exception throw
  then

  s" output_norm.weight" brain-tensor-find
  dup 0< if drop s" q35m: missing output_norm.weight" exception throw then
  dup 0 brain-tensor-ne q35-d-model @ <> if
    drop s" q35m: output_norm shape mismatch" exception throw
  then
  dup brain-tensor-type 0 <> if
    drop s" q35m: output_norm must be F32" exception throw
  then
  q35m-norm-tid !

  s" output.weight" brain-tensor-find
  dup 0< if
    drop
    q35m-tok-tid @ q35m-out-tid !
    q35m-tok-type @ q35m-out-type !
    1 q35m-tied !
  else
    q35m-out-tid !
    q35m-out-tid @ brain-tensor-ndims 2 <> if
      s" q35m: output.weight must be a rank-2 matrix" exception throw
    then
    q35m-out-tid @ 0 brain-tensor-ne q35-d-model @ <> if
      s" q35m: output.weight K dimension mismatch" exception throw
    then
    q35m-out-tid @ 1 brain-tensor-ne q35m-vocab-v @ <> if
      s" q35m: output.weight vocabulary dimension mismatch" exception throw
    then
    q35m-out-tid @ brain-tensor-type q35m-out-type !
    q35m-out-type @ case
      0 of endof  1 of endof  8 of endof  30 of endof
      s" q35m: unsupported output.weight type" exception throw
    endcase
    0 q35m-tied !
  then

  s" qwen35.context_length" q35-meta-u32 q35m-context-v !
  q35m-context-v @ 0<= if s" q35m: invalid context length" exception throw then
  q35m-bind-data
  1 q35m-inited ! ;

\ ---- experimental target profile -----------------------------------------
\ These predicates validate the exact Qwen3.8-27B text-trunk profile without
\ reading weight payloads or allocating state. Ordinary selection still rejects
\ this target.

: q35m-meta-u32-is? ( c-addr u expect -- flag )
  { na nu exp }
  na nu brain-kv-find dup 0< if drop false exit then
  brain-kv-u32 exp = ;

: q35m-meta-f32-close? ( c-addr u -- ) ( F: expect -- flag )
  { na nu F: exp }
  na nu brain-kv-find dup 0< if drop false exit then
  brain-kv-f32 exp f- fabs
  exp fabs 1e-6 f* 1e-9 fmax f< ;

: q35m-tensor-shape-is? ( na nu type nd ne0 ne1 -- flag )
  { na nu ty nd n0 n1 }
  na nu brain-tensor-find dup 0< if drop false exit then
  dup brain-tensor-type ty <> if drop false exit then
  dup brain-tensor-ndims nd <> if drop false exit then
  dup 0 brain-tensor-ne n0 <> if drop false exit then
  nd 2 = if 1 brain-tensor-ne n1 = else drop true then ;

: q35m-tensor-nbytes-is? ( na nu bytes -- flag )
  { na nu exp }
  na nu brain-tensor-find dup 0< if drop false exit then
  brain-tensor-nbytes exp = ;

: q35m-name-prefix? ( ta tu na nu -- flag )
  { ta tu na nu }
  tu nu >= if ta nu na nu compare 0= else false then ;

: q35m-count-prefix ( c-addr u -- n )
  { na nu | n }
  0 to n
  brain-n-tensors 0 ?do
    i brain-tensor-name na nu q35m-name-prefix? if n 1+ to n then
  loop
  n ;

: q35m-target-27b-profile? ( -- flag )
  brain-open? 0= if false exit then
  s" general.architecture" brain-kv-find dup 0< if drop false exit then
  brain-kv-str s" qwen35" compare 0<> if false exit then
  s" qwen35.block_count" 65 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.nextn_predict_layers" 1 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.embedding_length" 5120 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.feed_forward_length" 17408 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.attention.head_count" 24 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.attention.head_count_kv" 4 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.attention.key_length" 256 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.attention.value_length" 256 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.full_attention_interval" 4 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.ssm.state_size" 128 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.ssm.group_count" 16 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.ssm.time_step_rank" 48 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.ssm.inner_size" 6144 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.ssm.conv_kernel" 4 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.rope.dimension_count" 64 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.rope.freq_base" 1e7 q35m-meta-f32-close? 0= if false exit then
  s" qwen35.attention.layer_norm_rms_epsilon" 1e-6 q35m-meta-f32-close? 0= if false exit then
  s" qwen35.context_length" 262144 q35m-meta-u32-is? 0= if false exit then
  s" qwen35.rope.dimension_sections" brain-kv-find dup 0< if drop false exit then
  dup brain-kv-arr-type GGUF-T-INT32 <> if drop false exit then
  dup brain-kv-arr-len 4 <> if drop false exit then
  { si }
  si 0 brain-kv-arr-i32 11 <> if false exit then
  si 1 brain-kv-arr-i32 11 <> if false exit then
  si 2 brain-kv-arr-i32 10 <> if false exit then
  si 3 brain-kv-arr-i32 0 <> if false exit then
  \ Schedule: trunk full attention at 3,7,...,63; block 64 is the dense MTP block.
  62 1+ 4 mod 0<> 63 1+ 4 mod 0= and 0= if false exit then
  \ Tokenizer arrays and special IDs.
  s" tokenizer.ggml.tokens" brain-kv-find dup 0< if drop false exit then
  dup brain-kv-arr-type GGUF-T-STRING <> if drop false exit then
  dup brain-kv-arr-len 248320 <> if drop false exit then
  drop
  s" tokenizer.ggml.token_type" brain-kv-find dup 0< if drop false exit then
  dup brain-kv-arr-type GGUF-T-INT32 <> if drop false exit then
  dup brain-kv-arr-len 248320 <> if drop false exit then
  drop
  s" tokenizer.ggml.merges" brain-kv-find dup 0< if drop false exit then
  dup brain-kv-arr-type GGUF-T-STRING <> if drop false exit then
  dup brain-kv-arr-len 247587 <> if drop false exit then
  drop
  s" tokenizer.ggml.bos_token_id" 248044 q35m-meta-u32-is? 0= if false exit then
  s" tokenizer.ggml.eos_token_id" 248046 q35m-meta-u32-is? 0= if false exit then
  s" tokenizer.ggml.padding_token_id" 248055 q35m-meta-u32-is? 0= if false exit then
  \ Tensor contracts: Q8_0 untied embedding, BF16 untied projection, F32 norm.
  s" token_embd.weight" 8 2 5120 248320 q35m-tensor-shape-is? 0= if false exit then
  s" token_embd.weight" 1350860800 q35m-tensor-nbytes-is? 0= if false exit then
  s" output.weight" 30 2 5120 248320 q35m-tensor-shape-is? 0= if false exit then
  s" output.weight" 2542796800 q35m-tensor-nbytes-is? 0= if false exit then
  s" output_norm.weight" 0 1 5120 0 q35m-tensor-shape-is? 0= if false exit then
  \ Trunk samples and the trailing MTP block.
  s" blk.0.ssm_conv1d.weight" 0 2 4 10240 q35m-tensor-shape-is? 0= if false exit then
  s" blk.63.attn_q.weight" 30 2 5120 12288 q35m-tensor-shape-is? 0= if false exit then
  s" blk.64.attn_q.weight" 30 2 5120 12288 q35m-tensor-shape-is? 0= if false exit then
  s" blk.64.nextn.eh_proj.weight" 30 2 10240 5120 q35m-tensor-shape-is? 0= if false exit then
  s" blk.64.nextn.enorm.weight" 0 1 5120 0 q35m-tensor-shape-is? 0= if false exit then
  s" blk.64.nextn.hnorm.weight" 0 1 5120 0 q35m-tensor-shape-is? 0= if false exit then
  s" blk.64.nextn.shared_head_norm.weight" 0 1 5120 0 q35m-tensor-shape-is? 0= if false exit then
  s" blk.64." q35m-count-prefix 15 <> if false exit then
  true ;

: q35m-validate-target-27b ( -- )
  q35m-target-27b-profile? 0= if
    s" q35m: GGUF does not match the exact experimental Qwen3.8-27B profile" exception throw
  then ;

\ ---- allocation / lifecycle ----------------------------------------------

: q35m-free-one ( addr -- ) ?dup if free throw then ;

\ Staging accounting keeps the published workspace size at zero until every
\ allocation has succeeded. A failed build frees all partial buffers.
Variable q35b-staged-bytes 0 q35b-staged-bytes !

: q35m-free-batch ( -- )
  q35b-xa    q35m-free-one  0 to q35b-xa
  q35b-xb    q35m-free-one  0 to q35b-xb
  q35b-norm  q35m-free-one  0 to q35b-norm
  q35b-res   q35m-free-one  0 to q35b-res
  q35b-bufa  q35m-free-one  0 to q35b-bufa
  q35b-bufb  q35m-free-one  0 to q35b-bufb
  q35b-bufc  q35m-free-one  0 to q35b-bufc
  q35b-beta  q35m-free-one  0 to q35b-beta
  q35b-alpha q35m-free-one  0 to q35b-alpha
  q35b-q8    q35m-free-one  0 to q35b-q8
  q35b-bf16  q35m-free-one  0 to q35b-bf16
  0 to q35-gemm-q8-scratch
  0 to q35-gemm-bf16-scratch
  0 q35b-staged-bytes !
  0 q35b-cap !  0 q35b-bytes ! ;

: q35m-bgrab ( bytes -- addr )
  dup q35b-staged-bytes +! allocate throw ;

: (q35m-allocate-batch) ( bcap -- )
  { bcap | d qdim kvdim maxa maxb maxc maxk }
  q35-d-model @ to d
  q35-n-head @ q35-hd @ * to qdim
  q35-n-kv   @ q35-hd @ * to kvdim
  q35-d-ff @ qdim 2 * max q35r-conv-dim @ max to maxa
  q35-d-ff @ kvdim 2 * max q35r-value-dim @ max to maxb
  q35-d-ff @ qdim max q35r-value-dim @ max to maxc
  d q35-d-ff @ max q35r-conv-dim @ max q35r-value-dim @ max qdim max to maxk
  0 q35b-staged-bytes !
  bcap d           batch-f32-bytes q35m-bgrab to q35b-xa
  bcap d           batch-f32-bytes q35m-bgrab to q35b-xb
  bcap d           batch-f32-bytes q35m-bgrab to q35b-norm
  bcap d           batch-f32-bytes q35m-bgrab to q35b-res
  bcap maxa        batch-f32-bytes q35m-bgrab to q35b-bufa
  bcap maxb        batch-f32-bytes q35m-bgrab to q35b-bufb
  bcap maxc        batch-f32-bytes q35m-bgrab to q35b-bufc
  bcap q35r-n-v @  batch-f32-bytes q35m-bgrab to q35b-beta
  bcap q35r-n-v @  batch-f32-bytes q35m-bgrab to q35b-alpha
  bcap maxk        batch-q8-bytes  q35m-bgrab to q35b-q8
  bf16-act-reference? if
    bcap maxk batch-f32-bytes q35m-bgrab to q35b-bf16
  then ;

\ Lazily allocate unified model-level batch workspace for up to `bcap` tokens.
\ At B=1 this is never invoked, preserving historical 009G.2/009I.4A byte counts.
: q35m-ensure-batch ( bcap -- )
  { bcap }
  bcap 1 <= if exit then
  bcap ARCH-MAX-PREFILL-BATCH > if
    s" q35m: batch size exceeds maximum prefill batch" exception throw
  then
  q35b-cap @ bcap >=
  bf16-act-reference? 0= q35b-bf16 0<> or and if exit then
  q35m-free-batch
  bcap ['] (q35m-allocate-batch) catch ?dup if
    q35m-free-batch
    throw
  then
  q35b-staged-bytes @ q35b-bytes !
  bcap q35b-cap ! ;

: q35m-free ( -- )
  ?matvec-quiescent
  q35m-free-batch
  q35m-toks q35m-free-one      0 to q35m-toks
  q35m-x q35m-free-one         0 to q35m-x
  q35m-y q35m-free-one         0 to q35m-y
  ['] op-kv-state-invalidate catch drop
  q35r-free
  q35-free
  0 to q35m-tok-data  0 to q35m-norm-data
  0 pool-partition-min-m !
  0 q35m-mem-sz !  0 q35m-len-v !  0 q35m-cap-v !  0 q35m-pos0-v !
  0 q35m-valid !  0 q35m-ready ! ;

: q35m-reset ( -- )
  ?q35m-ready
  0 q35m-expect-logits !
  0 q35m-in-forward !
  ['] op-proj-group-abort catch drop
  0 q35r-len !  -1 q35r-last-pos !
  0 q35m-len-v !  0 q35m-pos0-v !
  q35-kv-reset
  q35r-reset
  q35m-snapshot
  1 q35m-valid ! ;

: q35m-alloc-inner ( cap -- )
  { cap }
  cap q35m-cap-v !
  cap q35-alloc
  cap q35r-alloc
  cap cells allocate throw to q35m-toks
  q35-d-model @ 4 * allocate throw to q35m-x
  q35-d-model @ 4 * allocate throw to q35m-y
  q35-kv-mem-bytes q35r-mem-bytes + q35-d-model @ 8 * + cap cells + q35m-mem-sz !
  q35m-bind-data
  brain-map-addr @ q35m-bound-map !
  brain-gen-id @ q35m-bound-gen !
  \ Publish the smallest partitioned matrix height so the pool compatibility
  \ token can prove align4 stays in its aligned regime for every shape.
  brain-min-partitioned-m pool-partition-min-m !
  1 q35m-ready ! ;

: q35m-alloc ( max-seq -- )
  { cap }
  q35m-inited @ 0= if s" q35m: call q35m-init before q35m-alloc" exception throw then
  cap 0<= if s" q35m: max-seq must be positive" exception throw then
  cap q35m-context-v @ > if s" q35m: max-seq exceeds model context_length" exception throw then
  q35m-ready @ if q35m-free then
  cap ['] q35m-alloc-inner catch ?dup if q35m-free nip throw then
  q35m-reset ;

: q35m-invalidate ( -- )
  0 q35m-expect-logits !
  0 q35m-in-forward !
  ['] op-proj-group-abort catch drop
  ['] op-rec-state-invalidate catch drop
  ['] op-kv-state-invalidate catch drop
  0 q35m-valid !
  0 q35-kv-valid !
  0 q35r-valid ! ;

\ Restore the committed-history boundary after a failed token transaction and
\ explicitly invalidate the numerical hybrid state. The committed token IDs
\ remain available for a deterministic rebuild.
: q35m-txn-rollback ( before -- )
  { before }
  before q35m-len-v !
  before q35-kv-len-v !
  before q35r-len !
  q35m-pos0-v @ before + 1- q35r-last-pos !
  q35m-invalidate ;

\ ---- embedding / normalization / projection ------------------------------

: q35m-check-token ( tok -- )
  { tok }
  tok 0< tok q35m-vocab-v @ >= or if
    s" q35m: token id out of range" exception throw
  then ;

: q35m-row-bytes ( -- n )
  q35m-tok-row-bytes @ dup 0<= if
    drop s" q35m: token_embd row size is not initialized" exception throw
  then ;

\ Decode one row of `d` elements from storage `type` into F32 activations.
\ Q8_0 reuses the architecture-independent block decoder.
: q35m-decode-row ( src type d dst -- )
  { src type d dst }
  type case
    0  of src dst d 4 * move endof
    1  of src dst d op-f16-row>f32 endof
    30 of src dst d op-bf16-row>f32 endof
    8  of src dst d dequant-q8_0-row endof
    s" q35m: unsupported token_embd type" exception throw
  endcase ;

\ Copy one embedding row into the F32 activation representation.
: q35m-embedding ( tok dst -- )
  { tok dst }
  tok q35m-check-token
  q35m-tok-data tok q35m-row-bytes * +
  q35m-tok-type @ q35-d-model @ dst
  q35m-decode-row ;

: q35m-final-norm ( -- )
  q35m-x q35m-norm-data q35m-x q35-d-model @ q35-eps f@ op-rmsnorm ;

: q35m-logits-bytes ( -- n )
  q35m-vocab-v @ 4 * dup 0<= if
    drop s" q35m: invalid vocabulary logits size" exception throw
  then ;

: q35m-logits ( logits -- )
  { logits }
  logits 0= if op-graph-flush ?q35m-valid exit then
  q35m-ready? q35m-valid @ 0<> and q35m-sig-matches? and
  q35-kv-valid @ 0<> and q35-sig-matches? and
  q35r-valid @ 0<> and q35r-sig-matches? and
  q35m-lengths-consistent? and if
    logits op-final-logits if ?q35m-valid exit then
  then
  op-graph-flush
  ?q35m-valid
  q35-b-q8 to q35-gemv-q8-scratch
  q35-ensure-bf16-scratch
  q35-b-bf16 to q35-gemv-bf16-scratch
  q35m-out-tid @ q35m-x logits q35-gemv ;

\ ---- complete text-trunk execution --------------------------------------

: q35m-layer ( pos blk -- )
  { pos blk | L }
  blk q35-n-layer @ >= if
    s" q35m: block is outside the executable text trunk" exception throw
  then
  q35m-len-v @ to L
  blk q35-full? if
    q35-b-q8 to q35-gemv-q8-scratch
    q35-ensure-bf16-scratch
    q35-b-bf16 to q35-gemv-bf16-scratch
    L q35-kv-len-v !
    q35m-x q35m-y pos blk q35-block-token
  else
    L q35r-len !
    L 0= if -1 else L 1- then q35r-last-pos !
    q35m-x q35m-y pos blk q35r-block-token
  then
  q35m-x q35m-y to q35m-x to q35m-y
  q35m-x q35-d-model @ 4 * blk q35m-layer-hook ;

: q35m-core-inner ( tok -- )
  { tok | pos }
  q35m-len-v @ q35m-pos0-v @ + to pos
  tok q35m-x q35m-embedding
  1 q35m-in-forward !
  q35-n-layer @ 0 ?do
    pos i q35m-layer
  loop
  0 q35m-in-forward !
  q35m-x q35m-x 1 q35-n-layer @ 1- pos op-final-norm 0= if
    op-graph-flush
    q35m-final-norm
  then
  tok q35m-toks q35m-len-v @ cells + !
  q35m-len-v @ 1+ q35m-len-v !
  q35m-len-v @ q35-kv-len-v !
  q35m-len-v @ q35r-len !
  pos q35r-last-pos !
  1 q35m-valid ! ;

: q35m-core ( tok -- )
  { tok }
  ?q35m-valid
  q35m-len-v @ q35m-cap-v @ >= if
    s" q35m: model context capacity exhausted" exception throw
  then
  q35m-pos0-v @ q35m-len-v @ + q35m-context-v @ >= if
    s" q35m: absolute position exceeds context length" exception throw
  then
  tok q35m-check-token
  tok ['] q35m-core-inner catch ?dup if
    q35m-invalidate
    nip throw
  then ;

: q35m-step ( tok logits-or-0 -- )
  { tok logits | before }
  q35m-len-v @ to before
  logits 0<> if 1 else 0 then q35m-expect-logits !
  tok ['] q35m-core catch ?dup if
    0 q35m-expect-logits !
    nip throw
  then
  0 q35m-expect-logits !
  logits 0<> if
    logits ['] q35m-logits catch ?dup if
      nip
      before q35m-txn-rollback
      throw
    then
  else
    op-graph-flush
  then ;

: q35m-prefill-seq ( ids n logits-or-0 -- )
  { ids n logits }
  PROGRESS-PREFILL 0 n progress
  0 q35m-expect-logits !
  n 1- 0 ?do
    ids i cells + @ q35m-core
    op-graph-flush
    PROGRESS-PREFILL i 1+ n progress
  loop
  logits 0<> if 1 else 0 then q35m-expect-logits !
  ids n 1- cells + @ ['] q35m-core catch ?dup if
    0 q35m-expect-logits ! nip throw
  then
  0 q35m-expect-logits !
  PROGRESS-PREFILL n n progress
  logits q35m-logits ;

: q35m-hooks-active? ( -- flag )
  action-of q35-attn-gate-hook ['] 2drop <>
  action-of q35-ffn-act-hook   ['] 2drop <> or
  action-of q35r-conv-hook     ['] 2drop <> or
  action-of q35m-layer-hook    ['] q35m-noop-layer-hook <> or ;

\ 009I.5A / R002.C Step 1 — the batch-gate pairing checks become property checks
\ against the published kernel-contract records (production-integration-architecture.md
\ section 2.3). No hardcoded kernel names are consulted; a custom or undeclared
\ operation family fails closed (B1).
: q35m-q8-paired? ( -- flag )
  kernel-contract-q8
  action-of op-matvec-q8_0 action-of op-matmul-q8_0
  contract-pair-eligible? ;

: q35m-f16-paired? ( -- flag )
  kernel-contract-f16
  action-of op-matvec-f16 action-of op-matmul-f16
  contract-pair-eligible? ;

: q35m-bf16-paired? ( -- flag )
  kernel-contract-bf16
  action-of op-matvec-bf16 action-of op-matmul-bf16
  contract-pair-eligible? ;

: q35m-ops-batch-compatible? ( -- flag )
  contract-gate-clear
  action-of op-quant-q8_0-batch ['] quantize-f32>q8_0-batch-default <>
  if kernel-contract-q8 GATE-FAIL-QUANT-BATCH pair-fail exit then
  bf16-prepare-batch-compatible? 0=
  if kernel-contract-bf16 GATE-FAIL-BF16-PREP pair-fail exit then
  action-of op-matvec-f32 ['] gemv-f32-f32 <>
  if 0 GATE-FAIL-F32-MV pair-fail exit then
  action-of op-matmul-f32 ['] matmul-f32-f32 <>
  if 0 GATE-FAIL-F32-MM pair-fail exit then
  q35m-q8-paired? 0= if false exit then
  q35m-f16-paired? 0= if false exit then
  q35m-bf16-paired? ;

\ Diagnostic identifying the family and field that made the batch gate fail
\ (acceptance B2). Valid only immediately after q35m-ops-batch-compatible?
\ returned false.
: q35m-gate-diagnostic$ ( -- a u ) contract-gate-diagnostic$ ;

: q35m-rec-max-b-ok? ( rec B -- flag )
  swap contract-max-b @ dup 0<> if swap >= else 2drop true then ;

: q35m-batch-max-b-ok? ( B -- flag )
  { B }
  kernel-contract-q8 B q35m-rec-max-b-ok? 0= if
    kernel-contract-q8 GATE-FAIL-MAX-B pair-fail exit
  then
  kernel-contract-f16 B q35m-rec-max-b-ok? 0= if
    kernel-contract-f16 GATE-FAIL-MAX-B pair-fail exit
  then
  kernel-contract-bf16 B q35m-rec-max-b-ok? 0= if
    kernel-contract-bf16 GATE-FAIL-MAX-B pair-fail exit
  then
  true ;

: q35m-batch-fallback-reason ( n -- reason )
  { n }
  arch-prefill-batch-cfg @ 1 <= if ARCH-BATCH-FB-SEQUENTIAL exit then
  n 1 <= if ARCH-BATCH-FB-SINGLE-TOKEN exit then
  q35m-hooks-active? if ARCH-BATCH-FB-HOOK-ACTIVE exit then
  q35m-ops-batch-compatible? 0= if ARCH-BATCH-FB-CUSTOM-OP exit then
  arch-prefill-batch-cfg @ q35m-batch-max-b-ok? 0= if ARCH-BATCH-FB-OVER-MAX-B exit then
  ARCH-BATCH-FB-NONE ;

\ Execute one multi-token chunk `ids[0..B-1]` (`B >= 2`) across all trunk layers.
\ Final RMSNorm (`output_norm.weight`) is evaluated only when `last-chunk?` is true,
\ copying the last token's hidden state into `q35m-x` (`q35m-hidden`).
: q35m-chunk-core ( ids B last-chunk? -- )
  { ids B last? | L0 pos0 cur nxt d }
  q35m-len-v @ to L0
  q35m-pos0-v @ L0 + to pos0
  q35-d-model @ to d

  B 0 ?do
    ids i cells + @  q35b-xa i d * 4 * +  q35m-embedding
  loop

  q35b-xa to cur
  q35b-xb to nxt
  1 q35m-in-forward !
  q35-n-layer @ 0 ?do
    i q35-full? if
      L0 q35-kv-len-v !
      cur nxt pos0 B i q35-block-batch
    else
      L0 q35r-len !
      L0 0= if -1 else q35m-pos0-v @ L0 + 1- then q35r-last-pos !
      cur nxt pos0 B i q35r-block-batch
    then
    cur nxt to cur to nxt
  loop
  0 q35m-in-forward !

  last? if
    cur B 1- d * 4 * + q35m-x B q35-n-layer @ 1- pos0 B + 1- op-final-norm 0= if
      op-graph-flush
      cur B 1- d * 4 * +  q35m-x  d 4 *  move
      q35m-final-norm
    then
  else
    op-graph-flush
  then

  B 0 ?do
    ids i cells + @  q35m-toks L0 i + cells + !
  loop
  L0 B + q35m-len-v !
  L0 B + q35-kv-len-v !
  L0 B + q35r-len !
  pos0 B + 1- q35r-last-pos !
  1 q35m-valid ! ;

: q35m-prefill-batched ( ids n logits-or-0 bcfg -- )
  { ids n logits bcfg | off bsz }
  bcfg n min dup q35m-ensure-batch arch-last-eff-batch !
  ARCH-BATCH-FB-NONE arch-last-batch-fb !
  PROGRESS-PREFILL 0 n progress
  0 to off
  begin off n < while
    n off - bcfg min to bsz
    off bsz + n = logits 0<> and if 1 else 0 then q35m-expect-logits !
    bsz 1 = if
      ids off cells + @ ['] q35m-core catch ?dup if
        0 q35m-expect-logits ! nip throw
      then
      off bsz + n < if op-graph-flush then
    else
      ids off cells +  bsz  off bsz + n =  ['] q35m-chunk-core catch ?dup if
        0 q35m-expect-logits ! 2drop drop throw
      then
    then
    0 q35m-expect-logits !
    off bsz + to off
    PROGRESS-PREFILL off n progress
  repeat
  logits q35m-logits ;

: q35m-prefill-exec ( ids n logits-or-0 -- )
  { ids n logits | fb }
  n q35m-batch-fallback-reason to fb
  fb ARCH-BATCH-FB-NONE <> if
    1 arch-last-eff-batch !
    fb arch-last-batch-fb !
    ids n logits q35m-prefill-seq exit
  then
  ids n logits arch-prefill-batch-cfg @ q35m-prefill-batched ;

: q35m-prefill ( ids n logits-or-0 -- )
  { ids n logits | before }
  ?q35m-valid
  n 1 < if s" q35m: prefill requires at least one token" exception throw then
  q35m-len-v @ n + q35m-cap-v @ > if
    s" q35m: prefill exceeds model capacity" exception throw
  then
  q35m-pos0-v @ q35m-len-v @ + n + q35m-context-v @ > if
    s" q35m: prefill exceeds context length" exception throw
  then
  n 0 ?do ids i cells + @ q35m-check-token loop
  q35m-len-v @ to before
  ids n logits ['] q35m-prefill-exec catch ?dup if
    >r 2drop drop
    before q35m-txn-rollback
    r> throw
  then ;

: q35m-forward-last ( ids logits-or-0 pos0 seq -- )
  { ids logits pos0 seq }
  ?q35m-ready
  seq 1 < if s" q35m: forward-last requires at least one token" exception throw then
  pos0 0< pos0 seq + q35m-context-v @ > or if
    s" q35m: forward-last position range exceeds context" exception throw
  then
  q35m-reset
  pos0 q35m-pos0-v !
  ids seq logits q35m-prefill ;

: q35m-rebuild ( logits-or-0 -- )
  { logits | saved n p0 code }
  ?q35m-ready
  q35m-len-v @ to n
  q35m-pos0-v @ to p0
  n 0= if
    q35m-reset
    exit
  then
  n cells allocate throw to saved
  q35m-toks saved n cells move
  q35m-reset
  p0 q35m-pos0-v !
  saved n logits ['] q35m-prefill catch to code
  code if
    2drop drop
    \ q35m-prefill rolled back and invalidated numerical state. Restore the
    \ original committed token history so the caller can retry deterministically.
    saved q35m-toks n cells move
    n q35m-len-v !
    p0 q35m-pos0-v !
    q35m-invalidate
    saved free throw
    code throw
  then
  saved free throw ;

\ ---- Generic portable / modular-backend execution selectors --------------
\ Contains no hardware- or Apple-specific identifiers; dispatches strictly
\ through the generic operation contracts and `src/backends.fs` registry.

: q35m-use-portable ( -- )
  ?matvec-quiescent
  s" pool-destroy" find-name ?dup if name>interpret execute then
  ['] op-proj-group-abort catch drop
  ['] noop is op-proj-group-begin
  ['] noop is op-proj-group-commit
  ['] noop is op-proj-group-wait
  ['] noop is op-proj-group-abort
  op-backend-hooks-reset
  s" metal-backend-active" find-name ?dup if 0 swap name>interpret execute ! then
  contract-clear-metal-profile
  0 native-backend-active !
  ['] quantize-f32>q8_0-scalar  is op-quant-q8_0
  ['] quantize-f32>q8_0-batch-default is op-quant-q8_0-batch
  ['] bf16-prepare-batch-default is op-bf16-prepare-batch
  ['] quantize-f32>q8_1-scalar  is op-quant-q8_1
  ['] gemv-q4-q8-scalar         is matvec-q4-q8
  ['] gemv-q4_1-q8_1-scalar     is op-matvec-q4_1
  ['] gemv-q8_0-q8_0-scalar     is op-matvec-q8_0
  ['] matmul-q8_0-q8_0-scalar   is op-matmul-q8_0
  ['] f16-row>f32               is op-f16-row>f32
  ['] dot-f16-f32               is op-dot-f16
  ['] gemv-f16-f32              is op-matvec-f16
  ['] matmul-f16-f32            is op-matmul-f16
  ['] bf16-row>f32              is op-bf16-row>f32
  ['] dot-bf16-f32              is op-dot-bf16
  ['] gemv-bf16-f32             is op-matvec-bf16
  ['] matmul-bf16-f32           is op-matmul-bf16
  ['] gemv-f32-f32              is op-matvec-f32
  ['] matmul-f32-f32            is op-matmul-f32
  ['] causal-gqa-attn-cached-f32 is op-attn-cached
  ['] ssm-delta-f32             is op-ssm-delta
  ['] ssm-conv-f32              is op-ssm-conv
  ['] ssm-l2-f32                is op-ssm-l2
  ['] ssm-sigmoid-f32           is op-ssm-sigmoid
  ['] ssm-gate-f32              is op-ssm-gate
  ['] rms-norm-f32              is op-rmsnorm
  ['] rope-norm-f32             is op-rope
  ['] silu-mul-f32              is op-silu-mul
  ['] sigmoid-mul-f32           is op-sigmoid-mul
  ['] vec-add-f32               is op-vec-add
  \ 009I.5A — publish TIER-SCALAR kernel-contract records for the portable set.
  kernel-contract-q8 ['] gemv-q8_0-q8_0-scalar ['] matmul-q8_0-q8_0-scalar
  s" gemv-q8_0-q8_0-scalar" s" matmul-q8_0-q8_0-scalar" contract-publish-scalar
  kernel-contract-f16 ['] gemv-f16-f32 ['] matmul-f16-f32
  s" gemv-f16-f32" s" matmul-f16-f32" contract-publish-scalar
  kernel-contract-bf16 ['] gemv-bf16-f32 ['] matmul-bf16-f32
  s" gemv-bf16-f32" s" matmul-bf16-f32" contract-publish-scalar ;

\ Explicit, non-default rounding-mode selection (Experiment 009H.1 / R001).  The
\ mathematical portable reference remains the default; this only changes the
\ deferred boundary when the caller asks for it.
: q35m-use-rmsnorm-portable   ( -- ) ['] rms-norm-f32 is op-rmsnorm ;
: q35m-use-rmsnorm-ggml       ( -- ) ['] rms-norm-f32-ggml is op-rmsnorm ;
: q35m-use-rmsnorm-ggml-exact ( -- ) ['] rms-norm-f32-ggml-exact is op-rmsnorm ;
: q35m-use-q8-portable ( -- )
  ['] gemv-q8_0-q8_0-scalar is op-matvec-q8_0  ['] matmul-q8_0-q8_0-scalar is op-matmul-q8_0
  kernel-contract-q8 ['] gemv-q8_0-q8_0-scalar ['] matmul-q8_0-q8_0-scalar
  s" gemv-q8_0-q8_0-scalar" s" matmul-q8_0-q8_0-scalar" contract-publish-scalar ;
: q35m-use-q8-ggml ( -- )
  ['] gemv-q8_0-q8_0-ggml is op-matvec-q8_0  ['] matmul-q8_0-q8_0-ggml is op-matmul-q8_0
  kernel-contract-q8 ['] gemv-q8_0-q8_0-ggml ['] matmul-q8_0-q8_0-ggml
  s" gemv-q8_0-q8_0-ggml" s" matmul-q8_0-q8_0-ggml" contract-publish-ggml ;
: q35m-use-f16-portable ( -- )
  ['] dot-f16-f32 is op-dot-f16  ['] gemv-f16-f32 is op-matvec-f16  ['] matmul-f16-f32 is op-matmul-f16
  kernel-contract-f16 ['] gemv-f16-f32 ['] matmul-f16-f32
  s" gemv-f16-f32" s" matmul-f16-f32" contract-publish-scalar ;
: q35m-use-f16-ggml ( -- )
  ['] dot-f16-f32-ggml is op-dot-f16  ['] gemv-f16-f32-ggml is op-matvec-f16  ['] matmul-f16-f32-ggml is op-matmul-f16
  kernel-contract-f16 ['] gemv-f16-f32-ggml ['] matmul-f16-f32-ggml
  s" gemv-f16-f32-ggml" s" matmul-f16-f32-ggml" contract-publish-ggml ;
: q35m-use-delta-portable     ( -- ) ['] ssm-delta-f32 is op-ssm-delta ;
: q35m-use-delta-ggml         ( -- ) ['] ssm-delta-f32-ggml is op-ssm-delta ;
: q35m-use-conv-portable      ( -- ) ['] ssm-conv-f32 is op-ssm-conv ;
: q35m-use-conv-ggml          ( -- ) ['] ssm-conv-f32-ggml is op-ssm-conv ;
: q35m-use-l2-portable        ( -- ) ['] ssm-l2-f32 is op-ssm-l2 ;
: q35m-use-l2-ggml            ( -- ) ['] ssm-l2-f32-ggml is op-ssm-l2 ;
: q35m-use-ssm-gates-portable ( -- ) ['] ssm-sigmoid-f32 is op-ssm-sigmoid  ['] ssm-gate-f32 is op-ssm-gate ;
: q35m-use-ssm-gates-ggml     ( -- ) ['] ssm-sigmoid-f32-ggml is op-ssm-sigmoid  ['] ssm-gate-f32-ggml is op-ssm-gate ;
: q35m-use-silu-portable      ( -- ) ['] silu-mul-f32 is op-silu-mul ;
: q35m-use-silu-ggml          ( -- ) ['] silu-mul-f32-ggml is op-silu-mul ;
: q35m-use-sigmoid-mul-portable ( -- ) ['] sigmoid-mul-f32 is op-sigmoid-mul ;
: q35m-use-sigmoid-mul-ggml   ( -- ) ['] sigmoid-mul-f32-ggml is op-sigmoid-mul ;

: q35m-use-reference-compatible ( -- )
  q35m-use-portable
  bf16-act-reference
  q35m-use-rmsnorm-ggml-exact
  q35m-use-q8-ggml
  q35m-use-f16-ggml
  q35m-use-delta-ggml
  q35m-use-conv-ggml
  q35m-use-l2-ggml
  q35m-use-ssm-gates-ggml
  q35m-use-silu-ggml
  q35m-use-sigmoid-mul-ggml ;

: q35m-ops-info ( -- )
  ."   op-quant-q8_0    -> " action-of op-quant-q8_0    .xt-name cr
  ."   op-matvec-q8_0   -> " action-of op-matvec-q8_0   .xt-name cr
  ."   op-matmul-q8_0   -> " action-of op-matmul-q8_0   .xt-name cr
  ."   op-f16-row>f32   -> " action-of op-f16-row>f32   .xt-name cr
  ."   op-matvec-f16    -> " action-of op-matvec-f16    .xt-name cr
  ."   op-matmul-f16    -> " action-of op-matmul-f16    .xt-name cr
  ."   op-bf16-row>f32  -> " action-of op-bf16-row>f32  .xt-name cr
  ."   op-bf16-prepare  -> " action-of op-bf16-prepare  .xt-name cr
  ."   op-matvec-bf16   -> " action-of op-matvec-bf16   .xt-name cr
  ."   op-matmul-bf16   -> " action-of op-matmul-bf16   .xt-name cr
  ."   op-matvec-f32    -> " action-of op-matvec-f32    .xt-name cr
  ."   op-matmul-f32    -> " action-of op-matmul-f32    .xt-name cr
  ."   op-attn-cached   -> " action-of op-attn-cached   .xt-name cr
  ."   op-ssm-delta     -> " action-of op-ssm-delta     .xt-name cr
  ."   op-ssm-conv      -> " action-of op-ssm-conv      .xt-name cr
  ."   op-ssm-l2        -> " action-of op-ssm-l2        .xt-name cr
  ."   op-ssm-sigmoid   -> " action-of op-ssm-sigmoid   .xt-name cr
  ."   op-ssm-gate      -> " action-of op-ssm-gate      .xt-name cr
  ."   op-rmsnorm       -> " action-of op-rmsnorm       .xt-name cr
  ."   op-rope          -> " action-of op-rope          .xt-name cr
  ."   op-sigmoid-mul   -> " action-of op-sigmoid-mul   .xt-name cr
  ."   op-silu-mul      -> " action-of op-silu-mul      .xt-name cr
  ."   op-vec-add       -> " action-of op-vec-add       .xt-name cr
  \ 010A.1 (F4): report the live pool kernels so /ops distinguishes the
  \ selected implementations even when the pooled bindings publish the
  \ shared contract tokens: the incumbent pool and the qualified
  \ strict-parity pool differ in the kernel xts shown below
  \ (r002-f16-f2-pw-ldnp / r002-bf16-f2-pw-ldnp versus the stock kernels).
  ."   pool-q8-kernel   -> " pool-q8-kernel   @ ?dup if .xt-name else ." <unbound>" then cr
  ."   pool-f16-kernel  -> " pool-f16-kernel  @ ?dup if .xt-name else ." <unbound>" then cr
  ."   pool-bf16-kernel -> " pool-bf16-kernel @ ?dup if .xt-name else ." <unbound>" then cr ;

s" forthbrain-use-portable" find-name 0= [IF]
: forthbrain-use-portable ( -- ) q35m-use-portable ;
[THEN]

s" forthbrain-use-rmsnorm-portable" find-name 0= [IF]
: forthbrain-use-rmsnorm-portable ( -- ) q35m-use-rmsnorm-portable ;
[THEN]

s" forthbrain-use-rmsnorm-ggml" find-name 0= [IF]
: forthbrain-use-rmsnorm-ggml ( -- ) q35m-use-rmsnorm-ggml ;
[THEN]

s" forthbrain-ops-info" find-name 0= [IF]
: forthbrain-ops-info ( -- ) q35m-ops-info ;
[THEN]

: q35m-portable-forced? ( -- flag )
  s" FORTHBRAIN_PORTABLE_CORE" getenv dup 0= if 2drop false exit then
  s" 1" str= ;

: q35m-explicit-portable? ( -- flag )
  s" fb-config" find-name ?dup if name>interpret execute @ 1 = else false then ;

: q35m-libdir-set? ( -- flag )
  s" FORTHBRAIN_LIBDIR" getenv dup 0= if 2drop false exit then
  2drop true ;

: q35m-catalog-present? ( -- flag )
  s" backends/catalog.txt" file-status nip 0= ;

q35m-portable-forced? 0= q35m-explicit-portable? 0= and q35m-libdir-set? and q35m-catalog-present? and [IF]
backend-load-first-compatible [IF]
  s" forthbrain-use-native" find-name ?dup [IF] name>interpret execute [THEN]
[THEN]
[THEN]
