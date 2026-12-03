\ FORTHBrain Experiment 009I.2A — target transformer-block driver.
\
\ Executes one actual qwen35 text-trunk block for a bounded token sequence:
\   * recurrent (gated DeltaNet) blocks through q35r-block-token;
\   * full-attention blocks through q35-block-token.
\
\ Environment:
\   FB_QWEN_MODEL   path to the qwen35 GGUF (27B target)
\   FB_LAYER        text-trunk block index
\   FB_INP          binary FP32 input hidden states [seq, d_model]
\   FB_OUT          binary FP32 block output path [seq, d_model]
\   FB_POS0         absolute position of the first input token (default 0)
\   FB_POSITIONS    optional comma-separated absolute positions (overrides POS0)
\   FB_DUMPDIR      optional directory for per-token intermediate dumps
\   FB_NATIVE       optional "1" to select native SSM convolution/DeltaNet and
\                   native cached attention on the same buffers
\   FB_PROFILE      optional "1" to print per-section microseconds
\
\ Prints machine-readable KEY=value lines only.

require ../src/qwen35-recurrent.fs

s" FB_NATIVE" getenv nip [IF]
  require ../src/backends.fs
  require ../src/ssm-native.fs
  require ../src/attn-cached-native.fs
  : q27-use-native ( -- )
    ['] ssm-delta-f32-native          is op-ssm-delta
    ['] ssm-conv-f32-forth-neon       is op-ssm-conv
    ['] causal-gqa-attn-cached-neon-stages is op-attn-cached ;
  q27-use-native
[THEN]

\ Optional native BF16 GEMV selection for the affected projections.
s" FB_NATIVE_BF16" getenv nip [IF]
  require ../src/bf16-native.fs
  ' gemv-bf16-f32-forth-fused2 is op-matvec-bf16
[THEN]

1 22 lshift allocate throw Value q27-in
1 22 lshift allocate throw Value q27-out
1024 allocate throw Value q27-path
Variable q27-path-n 0 q27-path-n !
Variable q27-seq 0 q27-seq !
Variable q27-layer 0 q27-layer !
Variable q27-pos0 0 q27-pos0 !
Variable q27-fd 0 q27-fd !
Variable q27-fsz 0 q27-fsz !
Variable q27-outfd 0 q27-outfd !
4096 cells allocate throw Value q27-positions
Variable q27-n-positions 0 q27-n-positions !

: q27-env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" q27: missing environment variable" exception throw then ;
: q27-env-n ( c-addr u -- n )
  q27-env-str 0 0 2swap >number 2drop drop ;

: q27-path-reset ( a u -- ) { a u } u q27-path-n ! a q27-path u move ;
: q27-path+ ( a u -- ) { a u } a q27-path q27-path-n @ + u move  q27-path-n @ u + q27-path-n ! ;
: q27-path-num ( n -- ) s>d <# #s #> q27-path+ ;

: q27-write-bin ( addr n c-addr u -- )
  { addr n fa fu }
  fa fu w/o create-file throw q27-outfd !
  addr n q27-outfd @ write-file throw
  q27-outfd @ close-file throw ;

: q27-dump ( addr n prefix-a prefix-u token -- )
  { addr n pa pu tok }
  s" FB_DUMPDIR" q27-env-str q27-path-reset
  s" /" q27-path+
  pa pu q27-path+
  s" -" q27-path+
  tok q27-path-num
  s" .bin" q27-path+
  addr n q27-path q27-path-n @ q27-write-bin ;

: q27-dump-recurrent ( token -- )
  { tk }
  s" FB_DUMPDIR" getenv dup 0= if 2drop exit then 2drop
  q35r-b-xnorm q35-d-model @ 4 * s" attn_norm" tk q27-dump
  q35r-b-qkv q35r-conv-dim @ 4 * s" qkv" tk q27-dump
  q35r-b-z q35r-value-dim @ 4 * s" z" tk q27-dump
  q35r-b-beta q35r-n-v @ 4 * s" beta" tk q27-dump
  q35r-b-alpha q35r-n-v @ 4 * s" alpha" tk q27-dump
  q35r-b-g q35r-n-v @ 4 * s" gate" tk q27-dump
  q35r-b-conv q35r-conv-dim @ 4 * s" conv_silu" tk q27-dump
  q35r-b-q q35r-key-dim @ 4 * s" q" tk q27-dump
  q35r-b-k q35r-key-dim @ 4 * s" k" tk q27-dump
  q35r-b-v q35r-value-dim @ 4 * s" v" tk q27-dump
  q35r-b-attn q35r-value-dim @ 4 * s" attn" tk q27-dump
  q35r-b-gated q35r-value-dim @ 4 * s" gated" tk q27-dump
  q35r-b-out q35-d-model @ 4 * s" out" tk q27-dump
  q35r-b-res q35-d-model @ 4 * s" res" tk q27-dump
  q35r-b-post q35-d-model @ 4 * s" post" tk q27-dump
  q35r-b-up q35-d-ff @ 4 * s" up" tk q27-dump
  q35r-b-gate q35-d-ff @ 4 * s" ffngate" tk q27-dump
  q35r-b-swiglu q35-d-ff @ 4 * s" swiglu" tk q27-dump
  q35r-b-down q35-d-model @ 4 * s" down" tk q27-dump
  q27-layer @ 0 q35r-conv-ptr q35r-conv-layer-bytes s" conv_state" tk q27-dump
  q27-layer @ 0 q35r-state-ptr q35r-rec-layer-bytes s" state" tk q27-dump ;

: q27-dump-full ( token -- )
  { tk }
  s" FB_DUMPDIR" getenv dup 0= if 2drop exit then 2drop
  q35-b-xnorm q35-d-model @ 4 * s" xnorm" tk q27-dump
  q35-b-qg q35-n-head @ q35-hd @ * 2 * 4 * s" qg" tk q27-dump
  q35-b-q  q35-n-head @ q35-hd @ * 4 * s" q" tk q27-dump
  q35-b-gate q35-n-head @ q35-hd @ * 4 * s" gate" tk q27-dump
  q35-b-k  q35-n-kv @ q35-hd @ * 4 * s" k" tk q27-dump
  q35-b-v  q35-n-kv @ q35-hd @ * 4 * s" v" tk q27-dump
  q35-b-attn q35-n-head @ q35-hd @ * 4 * s" attn" tk q27-dump
  q35-b-gated q35-n-head @ q35-hd @ * 4 * s" gated" tk q27-dump
  q35-b-attnout q35-d-model @ 4 * s" attnout" tk q27-dump
  q35-b-res q35-d-model @ 4 * s" res" tk q27-dump
  q35-b-post q35-d-model @ 4 * s" post" tk q27-dump
  q35-b-up q35-d-ff @ 4 * s" up" tk q27-dump
  q35-b-ffngate q35-d-ff @ 4 * s" ffngate" tk q27-dump
  q35-b-swiglu q35-d-ff @ 4 * s" swiglu" tk q27-dump ;

: q27-parse-positions ( -- ) 0 q27-n-positions ! ;

: q27-open-input ( -- )
  s" FB_INP" q27-env-str r/o open-file throw q27-fd !
  q27-fd @ file-size throw drop q27-fsz !
  q27-in q27-fsz @ q27-fd @ read-file throw drop
  q27-fd @ close-file throw 0 q27-fd !
  q27-fsz @ q35-d-model @ 4 * / q27-seq ! ;

: q27-pos ( i -- pos )
  q27-n-positions @ 0> if cells q27-positions + @ else q27-pos0 @ + then ;

: q27-run ( -- )
  s" FB_QWEN_MODEL" q27-env-str brain-open
  q35-init
  q35r-init
  s" FB_BF16_ACT" getenv dup if
    s" reference" compare 0= if bf16-act-reference else bf16-act-preserve then
  else
    2drop bf16-act-preserve
  then
  s" FB_RMSNORM" getenv dup if
    2dup s" ggml-exact" compare 0= if
      2drop ['] rms-norm-f32-ggml-exact is op-rmsnorm
    else
      s" ggml" compare 0= if ['] rms-norm-f32-ggml is op-rmsnorm else ['] rms-norm-f32 is op-rmsnorm then
    then
  else
    2drop
  then
  s" FB_Q8_GEMV" getenv dup if
    s" ggml" compare 0= if ['] gemv-q8_0-q8_0-ggml is op-matvec-q8_0 else ['] gemv-q8_0-q8_0-scalar is op-matvec-q8_0 then
  else
    2drop
  then
  s" FB_SSM_DELTA" getenv dup if
    s" ggml" compare 0= if ['] ssm-delta-f32-ggml is op-ssm-delta else ['] ssm-delta-f32 is op-ssm-delta then
  else
    2drop
  then
  s" FB_SSM_CONV" getenv dup if
    s" ggml" compare 0= if ['] ssm-conv-f32-ggml is op-ssm-conv else ['] ssm-conv-f32 is op-ssm-conv then
  else
    2drop
  then
  s" FB_SSM_L2" getenv dup if
    s" ggml" compare 0= if ['] ssm-l2-f32-ggml is op-ssm-l2 else ['] ssm-l2-f32 is op-ssm-l2 then
  else
    2drop
  then
  s" FB_SILU" getenv dup if
    s" ggml" compare 0= if ['] silu-mul-f32-ggml is op-silu-mul else ['] silu-mul-f32 is op-silu-mul then
  else
    2drop
  then
  s" FB_SSM_GATES" getenv dup if
    s" ggml" compare 0= if
      ['] ssm-sigmoid-f32-ggml is op-ssm-sigmoid
      ['] ssm-gate-f32-ggml is op-ssm-gate
    else
      ['] ssm-sigmoid-f32 is op-ssm-sigmoid
      ['] ssm-gate-f32 is op-ssm-gate
    then
  else
    2drop
  then
  s" FB_LAYER" q27-env-n q27-layer !
  s" FB_POS0" getenv dup 0= if 2drop 0 else 2drop s" FB_POS0" q27-env-n then q27-pos0 !
  q27-open-input
  q27-parse-positions
  q27-seq @ q27-layer @ q35-full?
  if q35-alloc else q35r-alloc then
  q27-layer @ q35-full?
  if q35-kv-reset else q35r-reset then
  ." SEQ=" q27-seq @ . cr
  ." POS0=" q27-pos0 @ . cr
  ." LAYER=" q27-layer @ . cr
  ." FULL=" q27-layer @ q35-full? if 1 else 0 then . cr
  ." BF16_ACT=" bf16-act-mode . cr
  ." D_MODEL=" q35-d-model @ . cr
  ." D_FF=" q35-d-ff @ . cr
  ." N_HEAD=" q35-n-head @ . cr
  ." N_KV=" q35-n-kv @ . cr
  ." HEAD_DIM=" q35-hd @ . cr
  ." N_ROT=" q35-n-rot @ . cr
  ." N_FULL=" q35-n-full @ . cr
  ." N_LINEAR=" q35r-n-linear @ . cr
  ." KV_MEM=" q35-kv-mem-bytes . cr
  ." REC_MEM=" q35r-mem-bytes . cr
  ." SCRATCH=" q27-layer @ q35-full? if q35-scratch-bytes else q35r-scratch-bytes then . cr
  ." OP_BF16=" action-of op-matvec-bf16 .xt-name cr
  ." OP_Q8=" action-of op-matvec-q8_0 .xt-name cr
  ." OP_RMSNORM=" action-of op-rmsnorm .xt-name cr
  ." OP_ATTN=" action-of op-attn-cached .xt-name cr
  ." OP_SSM_DELTA=" action-of op-ssm-delta .xt-name cr
  ." OP_SSM_CONV=" action-of op-ssm-conv .xt-name cr
  s" FB_PROFILE" getenv dup 0= if 2drop else 2drop 1 q35r-prof-on ! 1 q35-prof-on ! then
  q35r-prof-reset
  q35-prof-reset
  q27-seq @ 0 ?do
    q27-in  i q35-d-model @ * 4 * +
    q27-out i q35-d-model @ * 4 * +
    i q27-pos
    q27-layer @
    q27-layer @ q35-full?
    if q35-block-token else q35r-block-token then
    q27-layer @ q35-full?
    if i q27-dump-full else i q27-dump-recurrent then
  loop
  q27-out q27-seq @ q35-d-model @ 4 * * s" FB_OUT" q27-env-str q27-write-bin
  ." VALID=" q27-layer @ q35-full? if q35-kv-valid? else q35r-valid? then if 1 else 0 then . cr
  ." KV_LEN=" q35-kv-len . cr
  ." LEN=" q35r-len @ . cr
  s" FB_PROFILE" getenv dup 0= if 2drop else 2drop
    q27-layer @ q35-full?
    if
      ." PROF_NORM_US=" q35-prof-norm-us @ . cr
      ." PROF_PROJ_US=" q35-prof-proj-us @ . cr
      ." PROF_ROPE_US=" q35-prof-rope-us @ . cr
      ." PROF_ATTN_US=" q35-prof-attn-us @ . cr
      ." PROF_GATE_US=" q35-prof-gate-us @ . cr
      ." PROF_FFN_US=" q35-prof-ffn-us @ . cr
      ." PROF_KV_US=" q35-prof-kv-us @ . cr
    else
      ." PROF_NORM_US=" q35r-prof-norm-us @ . cr
    ." PROF_PROJ_US=" q35r-prof-proj-us @ . cr
    ." PROF_CONV_US=" q35r-prof-conv-us @ . cr
    ." PROF_GATE_US=" q35r-prof-gate-us @ . cr
    ." PROF_DELTA_US=" q35r-prof-delta-us @ . cr
    ." PROF_ONORM_US=" q35r-prof-onorm-us @ . cr
    ." PROF_OUTPROJ_US=" q35r-prof-outproj-us @ . cr
    ." PROF_FFN_US=" q35r-prof-ffn-us @ . cr
      ." PROF_STATE_US=" q35r-prof-state-us @ . cr
    then
  then
  q27-layer @ q35-full? if q35-free else q35r-free then
  brain-close
  ." Q27_BLOCK_OK" cr ;

q27-run
." FINAL_DEPTH=" depth . cr
bye
