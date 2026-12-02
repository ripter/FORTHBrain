\ FORTHBrain Experiment 009E — qwen35 full-attention block driver.
\
\ Environment:
\   FB_QWEN_MODEL   path to a qwen35 GGUF (reference 0.8B or the 27B target)
\   FB_LAYER        full-attention block index
\   FB_POS0         absolute position of the first input token (default 0)
\   FB_INP          binary FP32 input hidden states [seq, d_model]
\   FB_OUT          binary FP32 block output path [seq, d_model]
\   FB_DUMPDIR      optional directory for per-token intermediate dumps
\   FB_PROFILE      optional "1" to print per-section microseconds
\
\ Prints machine-readable KEY=value lines only.

require ../src/qwen35-block.fs

1 22 lshift allocate throw Value q35-in-buf
1 22 lshift allocate throw Value q35-out-buf
1024 allocate throw Value q35-path
Variable q35-path-n 0 q35-path-n !
Variable q35-seq 0 q35-seq !
Variable q35-layer 0 q35-layer !
Variable q35-pos0 0 q35-pos0 !
Variable q35-fd 0 q35-fd !
Variable q35-fsz 0 q35-fsz !
Variable q35-outfd 0 q35-outfd !
4096 cells allocate throw Value q35-positions
Variable q35-n-positions 0 q35-n-positions !

: q35-env-str ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" q35: missing environment variable" exception throw then ;

: q35-env-n ( c-addr u -- n )
  q35-env-str 0 0 2swap >number 2drop drop ;

: q35-path-reset ( a u -- ) { a u } u q35-path-n ! a q35-path u move ;
: q35-path+ ( a u -- ) { a u } a q35-path q35-path-n @ + u move  q35-path-n @ u + q35-path-n ! ;
: q35-path-num ( n -- ) s>d <# #s #> q35-path+ ;

: q35-write-bin ( addr n c-addr u -- )
  { addr n fa fu }
  fa fu w/o create-file throw q35-outfd !
  addr n q35-outfd @ write-file throw
  q35-outfd @ close-file throw ;

: q35-dump ( addr n prefix-a prefix-u token -- )
  { addr n pa pu tok }
  s" FB_DUMPDIR" q35-env-str q35-path-reset
  s" /" q35-path+
  pa pu q35-path+
  s" -" q35-path+
  tok q35-path-num
  s" .bin" q35-path+
  addr n q35-path q35-path-n @ q35-write-bin ;

: q35-dump-token ( token -- )
  { tk }
  s" FB_DUMPDIR" getenv dup 0= if 2drop exit then 2drop
  q35-b-xnorm q35-d-model @ 4 * s" xnorm" tk q35-dump
  q35-b-qg q35-n-head @ q35-hd @ * 2 * 4 * s" qg" tk q35-dump
  q35-b-q  q35-n-head @ q35-hd @ * 4 * s" q" tk q35-dump
  q35-b-gate q35-n-head @ q35-hd @ * 4 * s" gate" tk q35-dump
  q35-b-k  q35-n-kv @ q35-hd @ * 4 * s" k" tk q35-dump
  q35-b-v  q35-n-kv @ q35-hd @ * 4 * s" v" tk q35-dump
  q35-b-attn q35-n-head @ q35-hd @ * 4 * s" attn" tk q35-dump
  q35-b-gated q35-n-head @ q35-hd @ * 4 * s" gated" tk q35-dump
  q35-b-attnout q35-d-model @ 4 * s" attnout" tk q35-dump
  q35-b-res q35-d-model @ 4 * s" res" tk q35-dump
  q35-b-post q35-d-model @ 4 * s" post" tk q35-dump
  q35-b-up q35-d-ff @ 4 * s" up" tk q35-dump
  q35-b-ffngate q35-d-ff @ 4 * s" ffngate" tk q35-dump
  q35-b-swiglu q35-d-ff @ 4 * s" swiglu" tk q35-dump
  q35-b-down q35-d-model @ 4 * s" down" tk q35-dump ;

Variable q35-pp 0 q35-pp !
Variable q35-acc 0 q35-acc !
Variable q35-plen 0 q35-plen !
Variable q35-pa 0 q35-pa !
Variable q35-ch 0 q35-ch !

: q35-parse-positions ( -- )
  0 q35-n-positions !  0 q35-acc !
  s" FB_POSITIONS" getenv dup 0= if 2drop exit then 2drop
  s" FB_POSITIONS" q35-env-str q35-plen ! q35-pa !
  0 q35-pp !
  begin q35-pp @ q35-plen @ < while
    q35-pa @ q35-pp @ + c@ q35-ch !
    q35-ch @ [char] , = if
      q35-acc @ q35-n-positions @ cells q35-positions + !
      1 q35-n-positions +!
      0 q35-acc !
    else
      q35-acc @ 10 * q35-ch @ [char] 0 - + q35-acc !
    then
    1 q35-pp +!
  repeat
  q35-plen @ 0> if
    q35-acc @ q35-n-positions @ cells q35-positions + !
    1 q35-n-positions +!
  then ;

: q35-open-input ( -- )
  s" FB_INP" q35-env-str r/o open-file throw q35-fd !
  q35-fd @ file-size throw drop q35-fsz !
  q35-fsz @ q35-d-model @ 4 * / q35-seq !
  q35-seq @ q35-alloc
  q35-in-buf q35-seq @ q35-d-model @ 4 * * q35-fd @ read-file throw drop
  q35-fd @ close-file throw 0 q35-fd ! ;

: q35-run ( -- )
  s" FB_QWEN_MODEL" q35-env-str brain-open
  q35-init
  s" FB_LAYER" q35-env-n q35-layer !
  s" FB_POS0" getenv dup 0= if 2drop 0 else 2drop s" FB_POS0" q35-env-n then q35-pos0 !
  q35-open-input
  ." SEQ=" q35-seq @ . cr
  ." POS0=" q35-pos0 @ . cr
  ." LAYER=" q35-layer @ . cr
  ." D_MODEL=" q35-d-model @ . cr
  ." D_FF=" q35-d-ff @ . cr
  ." N_HEAD=" q35-n-head @ . cr
  ." N_KV=" q35-n-kv @ . cr
  ." HEAD_DIM=" q35-hd @ . cr
  ." N_ROT=" q35-n-rot @ . cr
  ." N_FULL=" q35-n-full @ . cr
  ." KV_MEM=" q35-kv-mem-bytes . cr
  q35-kv-reset
  s" FB_PROFILE" getenv dup 0= if 2drop else 2drop 1 q35-prof-on ! then
  q35-prof-reset
  q35-parse-positions
  q35-seq @ 0 ?do
    q35-in-buf  i q35-d-model @ * 4 * +
    q35-out-buf i q35-d-model @ * 4 * +
    q35-n-positions @ 0> if q35-positions i cells + @ else q35-pos0 @ i + then
    q35-layer @
    q35-block-token
    i q35-dump-token
  loop
  q35-out-buf q35-seq @ q35-d-model @ 4 * * s" FB_OUT" q35-env-str q35-write-bin
  ." KV_LEN=" q35-kv-len . cr
  ." KV_VALID=" q35-kv-valid? if 1 else 0 then . cr
  s" FB_PROFILE" getenv dup 0= if 2drop else 2drop
    ." PROF_NORM_US=" q35-prof-norm-us @ . cr
    ." PROF_PROJ_US=" q35-prof-proj-us @ . cr
    ." PROF_ROPE_US=" q35-prof-rope-us @ . cr
    ." PROF_ATTN_US=" q35-prof-attn-us @ . cr
    ." PROF_GATE_US=" q35-prof-gate-us @ . cr
    ." PROF_FFN_US=" q35-prof-ffn-us @ . cr
    ." PROF_KV_US=" q35-prof-kv-us @ . cr
  then
  q35-free brain-close
  ." Q35_BLOCK_OK" cr ;

q35-run
." FINAL_DEPTH=" depth . cr
bye
