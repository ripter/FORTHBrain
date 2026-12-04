\ Experiment 009I.4A — Complete-Model Component & Shape Profiler
\ Non-invasive instrumentation script (modifies zero files in src/).

require ../../forthbrain.fs
require ../../src/chat-session.fs

: env-u-or ( c-addr u default -- u )
  { ca cu def }
  ca cu getenv dup 0= if 2drop def exit then
  0 0 2swap >number 2drop d>s ;

: env-str-or ( c-addr u def-a def-u -- a u )
  { ca cu da du }
  ca cu getenv dup 0= if 2drop da du then ;

Variable prof-is-27b
Variable prof-nw
Variable prof-cap
Variable prof-open-us

: prof-open-model ( -- )
  s" FB_EXP_27B" 1 env-u-or prof-is-27b !
  s" FB_WORKERS" 1 env-u-or prof-nw !
  s" FB_CAP" 128 env-u-or prof-cap !
  fb-use-native
  utime drop { t0 }
  prof-is-27b @ if
    s" FB_MODEL" s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-str-or
    prof-cap @ fb-open-experimental-27b
  else
    s" FB_MODEL" s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" env-str-or
    prof-cap @ fb-open
  then
  utime drop t0 - prof-open-us !
  prof-nw @ 1 > if
    prof-nw @ s" forthbrain-parallel-on" fb-run-word? 0= if
      drop s" parallel backend unavailable" exception throw
    then
    fb-reset
  then
  fb-chat-template dup if chat-select-template if chat-init then else 2drop then
  CHAT-CAP-THINKING chat-capability? if 0 CHAT-SET-THINKING chat-setting! then ;

prof-open-model

\ --- Shape-resolved GEMV accumulator table (up to 32 distinct (fmt, M, K) tuples) ---
32 constant MAX-SHAPES
Create sh-fmt   MAX-SHAPES cells allot   \ 8=q8_0, 1=f16, 30=bf16, 0=f32
Create sh-m     MAX-SHAPES cells allot
Create sh-k     MAX-SHAPES cells allot
Create sh-calls MAX-SHAPES cells allot
Create sh-us    MAX-SHAPES cells allot
Variable sh-cnt 0 sh-cnt !

: sh-reset ( -- )
  0 sh-cnt !
  MAX-SHAPES 0 do
    0 sh-calls i cells + !
    0 sh-us    i cells + !
  loop ;

: sh-record ( fmt M K dt -- )
  { fmt M K dt }
  sh-cnt @ 0 ?do
    sh-fmt i cells + @ fmt =
    sh-m   i cells + @ M   = and
    sh-k   i cells + @ K   = and if
      1  sh-calls i cells + +!
      dt sh-us    i cells + +!
      unloop exit
    then
  loop
  sh-cnt @ MAX-SHAPES < if
    sh-cnt @ { idx }
    fmt sh-fmt   idx cells + !
    M   sh-m     idx cells + !
    K   sh-k     idx cells + !
    1   sh-calls idx cells + !
    dt  sh-us    idx cells + !
    1 sh-cnt +!
  then ;

\ --- Per-operation counters and microseconds ---
24 constant N-OP-SLOTS
Create op-calls N-OP-SLOTS cells allot
Create op-us    N-OP-SLOTS cells allot

0  constant S-QUANT-Q8
1  constant S-GEMV-Q8
2  constant S-F16-ROW
3  constant S-GEMV-F16
4  constant S-BF16-ROW
5  constant S-BF16-PREP
6  constant S-GEMV-BF16
7  constant S-GEMV-F32
8  constant S-ATTN-CACHED
9  constant S-SSM-DELTA
10 constant S-SSM-CONV
11 constant S-SSM-L2
12 constant S-SSM-SIGMOID
13 constant S-SSM-GATE
14 constant S-RMSNORM-MAIN   \ n = d_model
15 constant S-RMSNORM-HEAD   \ n < d_model (Q/K norm, ssm_norm)
16 constant S-ROPE-DEFER
17 constant S-SIGMOID-MUL
18 constant S-SILU-FFN       \ n = d_ff
19 constant S-SILU-REC       \ n != d_ff (recurrent gate-out)

: op-stats-reset ( -- )
  N-OP-SLOTS 0 do
    0 op-calls i cells + !
    0 op-us    i cells + !
  loop
  sh-reset ;

: op-rec ( slot dt -- )
  swap cells dup op-calls + 1 swap +! op-us + +! ;

\ Saved original XTs
0 Value orig-quant-q8
0 Value orig-gemv-q8
0 Value orig-f16-row
0 Value orig-gemv-f16
0 Value orig-bf16-row
0 Value orig-bf16-prep
0 Value orig-gemv-bf16
0 Value orig-gemv-f32
0 Value orig-attn-cached
0 Value orig-ssm-delta
0 Value orig-ssm-conv
0 Value orig-ssm-l2
0 Value orig-ssm-sigmoid
0 Value orig-ssm-gate
0 Value orig-rmsnorm
0 Value orig-rope
0 Value orig-sigmoid-mul
0 Value orig-silu-mul

: save-orig-ops ( -- )
  action-of op-quant-q8_0    to orig-quant-q8
  action-of op-matvec-q8_0   to orig-gemv-q8
  action-of op-f16-row>f32   to orig-f16-row
  action-of op-matvec-f16    to orig-gemv-f16
  action-of op-bf16-row>f32  to orig-bf16-row
  action-of op-bf16-prepare  to orig-bf16-prep
  action-of op-matvec-bf16   to orig-gemv-bf16
  action-of op-matvec-f32    to orig-gemv-f32
  action-of op-attn-cached   to orig-attn-cached
  action-of op-ssm-delta     to orig-ssm-delta
  action-of op-ssm-conv      to orig-ssm-conv
  action-of op-ssm-l2        to orig-ssm-l2
  action-of op-ssm-sigmoid   to orig-ssm-sigmoid
  action-of op-ssm-gate      to orig-ssm-gate
  action-of op-rmsnorm       to orig-rmsnorm
  action-of op-rope          to orig-rope
  action-of op-sigmoid-mul   to orig-sigmoid-mul
  action-of op-silu-mul      to orig-silu-mul ;

\ Wrapper definitions
: w-quant-q8 ( src dst n -- )
  utime drop { t0 }
  orig-quant-q8 execute
  S-QUANT-Q8 utime drop t0 - op-rec ;

: w-gemv-q8 ( W x y M K -- )
  2dup { M K }
  utime drop { t0 }
  orig-gemv-q8 execute
  utime drop t0 - { dt }
  S-GEMV-Q8 dt op-rec
  8 M K dt sh-record ;

: w-f16-row ( src dst n -- )
  utime drop { t0 }
  orig-f16-row execute
  S-F16-ROW utime drop t0 - op-rec ;

: w-gemv-f16 ( W x y M K -- )
  2dup { M K }
  utime drop { t0 }
  orig-gemv-f16 execute
  utime drop t0 - { dt }
  S-GEMV-F16 dt op-rec
  1 M K dt sh-record ;

: w-bf16-row ( src dst n -- )
  utime drop { t0 }
  orig-bf16-row execute
  S-BF16-ROW utime drop t0 - op-rec ;

: w-bf16-prep ( x sc n -- x' )
  utime drop { t0 }
  orig-bf16-prep execute
  S-BF16-PREP utime drop t0 - op-rec ;

: w-gemv-bf16 ( W x y M K -- )
  2dup { M K }
  utime drop { t0 }
  orig-gemv-bf16 execute
  utime drop t0 - { dt }
  S-GEMV-BF16 dt op-rec
  30 M K dt sh-record ;

: w-gemv-f32 ( W x y M K -- )
  2dup { M K }
  utime drop { t0 }
  orig-gemv-f32 execute
  utime drop t0 - { dt }
  S-GEMV-F32 dt op-rec
  0 M K dt sh-record ;

: w-attn-cached ( Q Kl Vl out pos nh nkv hd sbuf -- )
  utime drop { t0 }
  orig-attn-cached execute
  S-ATTN-CACHED utime drop t0 - op-rec ;

: w-ssm-delta ( state q k v decay beta out n-v n-k s-k -- )
  utime drop { t0 }
  orig-ssm-delta execute
  S-SSM-DELTA utime drop t0 - op-rec ;

: w-ssm-conv ( x hist out newhist w conv-dim kernel -- )
  utime drop { t0 }
  orig-ssm-conv execute
  S-SSM-CONV utime drop t0 - op-rec ;

: w-ssm-l2 ( x n -- ) ( F: eps -- )
  utime drop { t0 }
  orig-ssm-l2 execute
  S-SSM-L2 utime drop t0 - op-rec ;

: w-ssm-sigmoid ( vec n -- )
  utime drop { t0 }
  orig-ssm-sigmoid execute
  S-SSM-SIGMOID utime drop t0 - op-rec ;

: w-ssm-gate ( alpha dtb a g n -- )
  utime drop { t0 }
  orig-ssm-gate execute
  S-SSM-GATE utime drop t0 - op-rec ;

: w-rmsnorm ( x w y n -- ) ( F: eps -- )
  dup { n }
  utime drop { t0 }
  orig-rmsnorm execute
  utime drop t0 - { dt }
  n q35-d-model @ = if S-RMSNORM-MAIN else S-RMSNORM-HEAD then dt op-rec ;

: w-rope ( vec nh hd pos -- ) ( F: fb -- )
  utime drop { t0 }
  orig-rope execute
  S-ROPE-DEFER utime drop t0 - op-rec ;

: w-sigmoid-mul ( x gate dst n -- )
  utime drop { t0 }
  orig-sigmoid-mul execute
  S-SIGMOID-MUL utime drop t0 - op-rec ;

: w-silu-mul ( gate up dst n -- )
  dup { n }
  utime drop { t0 }
  orig-silu-mul execute
  utime drop t0 - { dt }
  n q35-d-ff @ = if S-SILU-FFN else S-SILU-REC then dt op-rec ;

: install-wrappers ( -- )
  ['] w-quant-q8    is op-quant-q8_0
  ['] w-gemv-q8     is op-matvec-q8_0
  ['] w-f16-row     is op-f16-row>f32
  ['] w-gemv-f16    is op-matvec-f16
  ['] w-bf16-row    is op-bf16-row>f32
  ['] w-bf16-prep   is op-bf16-prepare
  ['] w-gemv-bf16   is op-matvec-bf16
  ['] w-gemv-f32    is op-matvec-f32
  ['] w-attn-cached is op-attn-cached
  ['] w-ssm-delta   is op-ssm-delta
  ['] w-ssm-conv    is op-ssm-conv
  ['] w-ssm-l2      is op-ssm-l2
  ['] w-ssm-sigmoid is op-ssm-sigmoid
  ['] w-ssm-gate    is op-ssm-gate
  ['] w-rmsnorm     is op-rmsnorm
  ['] w-rope        is op-rope
  ['] w-sigmoid-mul is op-sigmoid-mul
  ['] w-silu-mul    is op-silu-mul ;

: restore-wrappers ( -- )
  orig-quant-q8    is op-quant-q8_0
  orig-gemv-q8     is op-matvec-q8_0
  orig-f16-row     is op-f16-row>f32
  orig-gemv-f16    is op-matvec-f16
  orig-bf16-row    is op-bf16-row>f32
  orig-bf16-prep   is op-bf16-prepare
  orig-gemv-bf16   is op-matvec-bf16
  orig-gemv-f32    is op-matvec-f32
  orig-attn-cached is op-attn-cached
  orig-ssm-delta   is op-ssm-delta
  orig-ssm-conv    is op-ssm-conv
  orig-ssm-l2      is op-ssm-l2
  orig-ssm-sigmoid is op-ssm-sigmoid
  orig-ssm-gate    is op-ssm-gate
  orig-rmsnorm     is op-rmsnorm
  orig-rope        is op-rope
  orig-sigmoid-mul is op-sigmoid-mul
  orig-silu-mul    is op-silu-mul ;

: slot-name ( slot -- c-addr u )
  case
    S-QUANT-Q8     of s" op-quant-q8_0" endof
    S-GEMV-Q8      of s" op-matvec-q8_0" endof
    S-F16-ROW      of s" op-f16-row>f32" endof
    S-GEMV-F16     of s" op-matvec-f16" endof
    S-BF16-ROW     of s" op-bf16-row>f32" endof
    S-BF16-PREP    of s" op-bf16-prepare" endof
    S-GEMV-BF16    of s" op-matvec-bf16" endof
    S-GEMV-F32     of s" op-matvec-f32" endof
    S-ATTN-CACHED  of s" op-attn-cached" endof
    S-SSM-DELTA    of s" op-ssm-delta" endof
    S-SSM-CONV     of s" op-ssm-conv" endof
    S-SSM-L2       of s" op-ssm-l2" endof
    S-SSM-SIGMOID  of s" op-ssm-sigmoid" endof
    S-SSM-GATE     of s" op-ssm-gate" endof
    S-RMSNORM-MAIN of s" op-rmsnorm(d_model)" endof
    S-RMSNORM-HEAD of s" op-rmsnorm(per_head)" endof
    S-ROPE-DEFER   of s" op-rope(defer)" endof
    S-SIGMOID-MUL  of s" op-sigmoid-mul" endof
    S-SILU-FFN     of s" op-silu-mul(ffn)" endof
    S-SILU-REC     of s" op-silu-mul(recurrent_gate)" endof
    s" unknown" rot
  endcase ;

\ Micro-benchmark helpers for non-deferred components in 1 token step
: bench-tid-lookups-1tok ( -- us )
  utime drop { t0 }
  q35-n-layer @ 0 do
    i q35-full? if
      i s" attn_norm.weight" q35-tid drop
      i s" attn_q.weight" q35-tid drop
      q35-n-head @ 0 do j s" attn_q_norm.weight" q35-tid drop loop
      i s" attn_k.weight" q35-tid drop
      i s" attn_v.weight" q35-tid drop
      q35-n-kv @ 0 do j s" attn_k_norm.weight" q35-tid drop loop
      i s" attn_output.weight" q35-tid drop
      i s" post_attention_norm.weight" q35-tid drop
      i s" ffn_up.weight" q35-tid drop
      i s" ffn_gate.weight" q35-tid drop
      i s" ffn_down.weight" q35-tid drop
    else
      i s" attn_norm.weight" q35-tid drop
      i s" attn_qkv.weight" q35-tid drop
      i s" attn_gate.weight" q35-tid drop
      i s" ssm_beta.weight" q35-tid drop
      i s" ssm_alpha.weight" q35-tid drop
      i s" ssm_dt.bias" q35-tid drop
      i s" ssm_a" q35-tid drop
      i s" ssm_conv1d.weight" q35-tid drop
      i s" ssm_norm.weight" q35-tid drop
      i s" ssm_out.weight" q35-tid drop
      i s" post_attention_norm.weight" q35-tid drop
      i s" ffn_up.weight" q35-tid drop
      i s" ffn_gate.weight" q35-tid drop
      i s" ffn_down.weight" q35-tid drop
    then
  loop
  utime drop t0 - ;

: bench-vecadd-1tok ( -- us )
  utime drop { t0 }
  q35-n-layer @ 2 * 0 do
    q35m-x q35m-y q35m-y q35-d-model @ vec-add-f32
  loop
  utime drop t0 - ;

: bench-inactive-hooks-1tok ( -- us )
  utime drop { t0 }
  q35m-sig-matches? drop
  q35-n-layer @ 0 do
    i q35-full? if
      q35-kv-valid? drop
      q35-b-gated q35-n-head @ q35-hd @ * q35-attn-gate-hook
      q35-b-swiglu q35-d-ff @ q35-ffn-act-hook
    else
      q35r-valid? drop
      q35r-b-conv q35r-conv-dim @ q35r-conv-hook
      q35r-b-swiglu q35-d-ff @ q35-ffn-act-hook
    then
    q35m-x q35-d-model @ 4 * i q35m-layer-hook
  loop
  utime drop t0 - ;

0 Value pr-logits
Create pr-prompt 16 cells allot
Create pr-chatbuf 32768 allot
Create pr-ids 4096 cells allot

: init-hi-prompt ( -- )
  248045 pr-prompt  0 cells + !
  846    pr-prompt  1 cells + !
  198    pr-prompt  2 cells + !
  12675  pr-prompt  3 cells + !
  248046 pr-prompt  4 cells + !
  198    pr-prompt  5 cells + !
  248045 pr-prompt  6 cells + !
  74455  pr-prompt  7 cells + !
  198    pr-prompt  8 cells + !
  248068 pr-prompt  9 cells + !
  271    pr-prompt 10 cells + !
  248069 pr-prompt 11 cells + !
  271    pr-prompt 12 cells + ! ;

: run-profile ( -- )
  save-orig-ops
  init-hi-prompt
  fb-model-vocab 4 * allocate throw to pr-logits

  ." MODEL_IS_27B=" prof-is-27b @ 0 .r cr
  ." WORKERS=" fb-worker-count 0 .r cr
  ." CAP=" fb-context-capacity 0 .r cr
  ." OPEN_US=" prof-open-us @ 0 .r cr
  ." PROFILE=" fb-profile$ type cr
  ." ACTIVE_OPS_BEGIN" cr
  arch-ops-info
  ."   op-select-token  -> " action-of op-select-token .xt-name cr
  ." ACTIVE_OPS_END" cr

  \ 1. Warmup (maps all weight pages into process page tables)
  fb-reset
  760 pr-logits arch-step

  \ 2. Uninstrumented 13-token prefill + 1 decode step at pos=13 (3 reps)
  3 0 do
    fb-reset
    utime drop { tp0 }
    pr-prompt 13 pr-logits arch-prefill
    utime drop tp0 - { pref-us }
    pr-logits fb-model-vocab sample-greedy { tok0 }
    utime drop { td0 }
    tok0 q35m-core
    utime drop td0 - { dtrunk-us }
    utime drop { tl0 }
    pr-logits q35m-logits
    utime drop tl0 - { dlogits-us }
    ." UNINST_REP=" i 0 .r
    ."  PREFILL13_US=" pref-us 0 .r
    ."  DECODE_TRUNK_US=" dtrunk-us 0 .r
    ."  DECODE_LOGITS_US=" dlogits-us 0 .r
    ."  DECODE_STEP_US=" dtrunk-us dlogits-us + 0 .r
    ."  TOK0=" tok0 0 .r cr
  loop

  \ 3. Built-in block stage counters (q35-prof-on / q35r-prof-on) on 1 decode step at pos=13
  fb-reset
  pr-prompt 13 pr-logits arch-prefill
  pr-logits fb-model-vocab sample-greedy { gtok0 }
  1 q35-prof-on !  1 q35r-prof-on !
  q35-prof-reset   q35r-prof-reset
  utime drop { tb0 }
  gtok0 pr-logits arch-step
  utime drop tb0 - { bstep-us }
  0 q35-prof-on !  0 q35r-prof-on !
  ." BLOCK_PROF_STEP_US=" bstep-us 0 .r cr
  ." FULL_NORM_US="    q35-prof-norm-us @ 0 .r cr
  ." FULL_PROJ_US="    q35-prof-proj-us @ 0 .r cr
  ." FULL_ROPE_US="    q35-prof-rope-us @ 0 .r cr
  ." FULL_KV_WRITE_US=" q35-prof-kv-us @ 0 .r cr
  ." FULL_ATTN_US="    q35-prof-attn-us @ 0 .r cr
  ." FULL_FFN_US="     q35-prof-ffn-us @ 0 .r cr
  ." REC_NORM_US="     q35r-prof-norm-us @ 0 .r cr
  ." REC_PROJ_US="     q35r-prof-proj-us @ 0 .r cr
  ." REC_GATE_US="     q35r-prof-gate-us @ 0 .r cr
  ." REC_CONV_SPLIT_US=" q35r-prof-conv-us @ 0 .r cr
  ." REC_DELTA_WRAP_US=" q35r-prof-delta-us @ 0 .r cr
  ." REC_OUTPROJ_WRAP_US=" q35r-prof-outproj-us @ 0 .r cr
  ." REC_FFN_US="      q35r-prof-ffn-us @ 0 .r cr
  ." REC_STATE_MOVE_US=" q35r-prof-state-us @ 0 .r cr

  \ 4. Fine-grained Defer operation + shape instrumentation on 1 decode step at pos=13
  install-wrappers
  fb-reset
  pr-prompt 13 pr-logits arch-prefill
  op-stats-reset
  utime drop { tw0 }
  gtok0 q35m-core
  utime drop tw0 - { wtrunk-us }
  utime drop { twl0 }
  pr-logits q35m-logits
  utime drop twl0 - { wlogits-us }
  ." WRAPPED_TRUNK_US=" wtrunk-us 0 .r
  ."  WRAPPED_LOGITS_US=" wlogits-us 0 .r
  ."  WRAPPED_TOTAL_US=" wtrunk-us wlogits-us + 0 .r cr

  20 0 do
    ." OP_STAT slot=" i 0 .r
    ."  name=" i slot-name type
    ."  calls=" op-calls i cells + @ 0 .r
    ."  us=" op-us i cells + @ 0 .r cr
  loop

  sh-cnt @ 0 ?do
    ." SHAPE_STAT fmt=" sh-fmt i cells + @ ggml-type>name type
    ."  M=" sh-m i cells + @ 0 .r
    ."  K=" sh-k i cells + @ 0 .r
    ."  calls=" sh-calls i cells + @ 0 .r
    ."  us=" sh-us i cells + @ 0 .r cr
  loop

  restore-wrappers
  fb-reset

  \ 5. Direct micro-benchmarks of non-deferred operations (averaged over 20 reps)
  0 { sum-emb }  0 { sum-tid }  0 { sum-vadd }  0 { sum-hook }
  0 { sum-greed } 0 { sum-prob } 0 { sum-rst }
  20 0 do
    utime drop { te0 } 760 q35m-y q35m-embedding utime drop te0 - sum-emb + to sum-emb
    bench-tid-lookups-1tok sum-tid + to sum-tid
    bench-vecadd-1tok sum-vadd + to sum-vadd
    bench-inactive-hooks-1tok sum-hook + to sum-hook
    utime drop { tg0 } pr-logits fb-model-vocab sample-greedy drop utime drop tg0 - sum-greed + to sum-greed
    40 0.8e 0.95e sampler-use-prob
    utime drop { tp1 } pr-logits fb-model-vocab sample-prob drop utime drop tp1 - sum-prob + to sum-prob
    sampler-use-greedy
    utime drop { tr1 } fb-reset utime drop tr1 - sum-rst + to sum-rst
  loop
  ." MICRO_20REPS_EMBED_US=" sum-emb 0 .r cr
  ." MICRO_20REPS_TID_LOOKUP_US=" sum-tid 0 .r cr
  ." MICRO_20REPS_VECADD_US=" sum-vadd 0 .r cr
  ." MICRO_20REPS_INACTIVE_HOOKS_US=" sum-hook 0 .r cr
  ." MICRO_20REPS_SAMPLE_GREEDY_US=" sum-greed 0 .r cr
  ." MICRO_20REPS_SAMPLE_PROB40_US=" sum-prob 0 .r cr
  ." MICRO_20REPS_RESET_US=" sum-rst 0 .r cr

  \ 6. Tokenizer + Chat Serialization micro-benchmarks (20 reps on 4-turn conversation)
  chat-clear
  s" Keep answers brief and technical." chat-system!
  0 s" Remember the codeword COBALT. Reply only OK." chat-add
  1 s" OK" chat-add
  0 s" Explain in two sentences how SIMD dot products accelerate quantized matrix-vector multiplication." chat-add
  1 s" SIMD instructions pack multiple 8-bit weights and activations into vector lanes and compute parallel multiply-accumulates per cycle. Block scales then rescale those integer partial sums into floating-point outputs." chat-add
  0 s" What was the codeword, and how many bytes is one Q8_0 block?" chat-add
  0 { sum-ser } 0 { sum-tok } 0 { last-slen } 0 { last-ntok }
  20 0 do
    utime drop { ts1 }
    pr-chatbuf 32768 chat-build to last-slen
    utime drop ts1 - sum-ser + to sum-ser
    utime drop { ttk1 }
    pr-chatbuf last-slen pr-ids 4096 fb-tokenize to last-ntok
    utime drop ttk1 - sum-tok + to sum-tok
  loop
  ." MICRO_20REPS_CHAT_SERIALIZE_US=" sum-ser 0 .r ."  BYTES=" last-slen 0 .r cr
  ." MICRO_20REPS_TOKENIZE_US=" sum-tok 0 .r ."  TOKENS=" last-ntok 0 .r cr

  \ 7. Worker pool empty-dispatch benchmark if pool active
  pool-active @ if
    1000 { wreps }
    utime drop { twd0 }
    wreps 0 do pool-dispatch-empty loop
    utime drop twd0 - { wd-us }
    ." POOL_EMPTY_1000REPS_US=" wd-us 0 .r cr
  then

  pr-logits free throw
  fb-close ;

run-profile
bye
