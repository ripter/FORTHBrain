\ FORTHBrain Experiment 009F — qwen35 Gated DeltaNet recurrent block driver.
\
\ Environment:
\   FB_QWEN_MODEL   path to a qwen35 GGUF (reference 0.8B)
\   FB_LAYER        linear-attention block index
\   FB_POS0         absolute position of the first input token (default 0)
\   FB_INP          binary FP32 input hidden states [seq, d_model]
\   FB_OUT          binary FP32 block output path [seq, d_model]
\   FB_DUMPDIR      optional directory for per-token intermediate dumps
\   FB_PROFILE      optional "1" to print per-section microseconds
\
\ Prints machine-readable KEY=value lines only.

require ../src/qwen35-recurrent.fs

\ Experiment 009H.1 opt-in: exercise the same driver through the native SSM
\ candidates.  Default behaviour is unchanged (portable boundaries).
s" FB_SSM_NATIVE" getenv nip [IF]
  require ../src/ssm-native.fs
  : q35f-use-native-ssm ( -- )
    ['] ssm-delta-f32-native    is op-ssm-delta
    ['] ssm-conv-f32-forth-neon is op-ssm-conv ;
  q35f-use-native-ssm
[THEN]

1 22 lshift allocate throw Value q35f-in
1 22 lshift allocate throw Value q35f-out
1024 allocate throw Value q35f-path
Variable q35f-path-n 0 q35f-path-n !
Variable q35f-seq 0 q35f-seq !
Variable q35f-layer 0 q35f-layer !
Variable q35f-pos0 0 q35f-pos0 !
Variable q35f-fd 0 q35f-fd !
Variable q35f-fsz 0 q35f-fsz !
Variable q35f-outfd 0 q35f-outfd !

: q35f-env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" q35f: missing environment variable" exception throw then ;
: q35f-env-n ( c-addr u -- n )
  q35f-env-str 0 0 2swap >number 2drop drop ;

: q35f-path-reset ( a u -- ) { a u } u q35f-path-n ! a q35f-path u move ;
: q35f-path+ ( a u -- ) { a u } a q35f-path q35f-path-n @ + u move  q35f-path-n @ u + q35f-path-n ! ;
: q35f-path-num ( n -- ) s>d <# #s #> q35f-path+ ;

: q35f-write-bin ( addr n c-addr u -- )
  { addr n fa fu }
  fa fu w/o create-file throw q35f-outfd !
  addr n q35f-outfd @ write-file throw
  q35f-outfd @ close-file throw ;

: q35f-dump ( addr n prefix-a prefix-u token -- )
  { addr n pa pu tok }
  s" FB_DUMPDIR" q35f-env-str q35f-path-reset
  s" /" q35f-path+
  pa pu q35f-path+
  s" -" q35f-path+
  tok q35f-path-num
  s" .bin" q35f-path+
  addr n q35f-path q35f-path-n @ q35f-write-bin ;

: q35f-dump-token ( token -- )
  { tk }
  s" FB_DUMPDIR" getenv dup 0= if 2drop exit then 2drop
  q35r-b-xnorm q35-d-model @ 4 * s" attn_norm" tk q35f-dump
  q35r-b-qkv q35r-conv-dim @ 4 * s" qkv" tk q35f-dump
  q35r-b-z q35r-value-dim @ 4 * s" z" tk q35f-dump
  q35r-b-beta q35r-n-v @ 4 * s" beta" tk q35f-dump
  q35r-b-alpha q35r-n-v @ 4 * s" alpha" tk q35f-dump
  q35r-b-g q35r-n-v @ 4 * s" gate" tk q35f-dump
  q35r-b-conv q35r-conv-dim @ 4 * s" conv_silu" tk q35f-dump
  q35r-b-q q35r-key-dim @ 4 * s" q" tk q35f-dump
  q35r-b-k q35r-key-dim @ 4 * s" k" tk q35f-dump
  q35r-b-v q35r-value-dim @ 4 * s" v" tk q35f-dump
  q35r-b-attn q35r-value-dim @ 4 * s" attn" tk q35f-dump
  q35r-b-gated q35r-value-dim @ 4 * s" gated" tk q35f-dump
  q35r-b-out q35-d-model @ 4 * s" out" tk q35f-dump
  q35r-b-res q35-d-model @ 4 * s" res" tk q35f-dump
  q35r-b-post q35-d-model @ 4 * s" post" tk q35f-dump
  q35r-b-up q35-d-ff @ 4 * s" up" tk q35f-dump
  q35r-b-gate q35-d-ff @ 4 * s" ffngate" tk q35f-dump
  q35r-b-swiglu q35-d-ff @ 4 * s" swiglu" tk q35f-dump
  q35r-b-down q35-d-model @ 4 * s" down" tk q35f-dump
  q35r-kernel @ 1 > if
    q35r-conv-base  q35r-n-linear @ q35r-conv-layer-bytes *  s" conv_state" tk q35f-dump
  then
  q35r-rec-base  q35r-n-linear @ q35r-rec-layer-bytes *  s" state" tk q35f-dump ;

: q35f-open-input ( -- )
  s" FB_INP" q35f-env-str r/o open-file throw q35f-fd !
  q35f-fd @ file-size throw drop q35f-fsz !
  q35f-fsz @ q35-d-model @ 4 * / q35f-seq !
  q35f-seq @ q35r-alloc
  q35f-in q35f-seq @ q35-d-model @ 4 * * q35f-fd @ read-file throw drop
  q35f-fd @ close-file throw 0 q35f-fd ! ;

: q35f-run ( -- )
  s" FB_QWEN_MODEL" q35f-env-str brain-open
  q35-init
  q35r-init
  s" FB_LAYER" q35f-env-n q35f-layer !
  s" FB_POS0" getenv dup 0= if 2drop 0 else 2drop s" FB_POS0" q35f-env-n then q35f-pos0 !
  q35f-open-input
  ." SEQ=" q35f-seq @ . cr
  ." POS0=" q35f-pos0 @ . cr
  ." LAYER=" q35f-layer @ . cr
  ." D_MODEL=" q35-d-model @ . cr
  ." D_FF=" q35-d-ff @ . cr
  ." S_K=" q35r-s-k @ . cr
  ." N_K=" q35r-n-k @ . cr
  ." N_V=" q35r-n-v @ . cr
  ." KERNEL=" q35r-kernel @ . cr
  ." CONV_DIM=" q35r-conv-dim @ . cr
  ." N_LINEAR=" q35r-n-linear @ . cr
  ." MEM_BYTES=" q35r-mem-bytes . cr
  q35r-reset
  s" FB_PROFILE" getenv dup 0= if 2drop else 2drop 1 q35r-prof-on ! then
  q35r-prof-reset
  q35f-seq @ 0 ?do
    q35f-in  i q35-d-model @ * 4 * +
    q35f-out i q35-d-model @ * 4 * +
    q35f-pos0 @ i +
    q35f-layer @
    q35r-block-token
    i q35f-dump-token
  loop
  q35f-out q35f-seq @ q35-d-model @ 4 * * s" FB_OUT" q35f-env-str q35f-write-bin
  ." LEN=" q35r-length . cr
  ." VALID=" q35r-valid? if 1 else 0 then . cr
  s" FB_PROFILE" getenv dup 0= if 2drop else 2drop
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
  q35r-free q35-free brain-close
  ." Q35R_BLOCK_OK" cr ;

q35f-run
." FINAL_DEPTH=" depth . cr
bye
