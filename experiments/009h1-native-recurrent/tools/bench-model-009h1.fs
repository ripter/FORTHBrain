require ../forthbrain.fs
require ../src/chat-session.fs

Create ids 2048 cells allot
Create cbuf 32768 allot
Variable np
Variable plen
Variable sent
: emit-count ( a n -- ) nip sent +! ;
: mark ( -- u ) utime drop ;
: since ( u -- us ) utime drop swap - ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 64 fb-open
fb-chat-template chat-select-template drop
chat-init
0 s" Hi" chat-add
cbuf 32768 chat-build plen !
cbuf plen @ ids 2048 fb-tokenize np !
fb-sampler-greedy
' emit-count fb-set-emit
1 fb-set-stream

: pd ( -- ) ['] ssm-delta-f32 is op-ssm-delta ;
: pc ( -- ) ['] ssm-conv-f32 is op-ssm-conv ;
: bench-config { la lu nw dn cn reps }
  nw 1 > if
    nw forthbrain-parallel-on
  else
    forthbrain-use-native
  then
  dn 0= if pd then
  cn 0= if pc then
  ids np @ 6 fb-generate-tokens drop
  reps 0 do
    0 sent !
    ids np @ 6 fb-generate-tokens { ng }
    ." MODEL CONFIG=" la lu type
    ." NW=" nw . ." REP=" i .
    ." PREFILL13_US=" cgen-prefill-us @ .
    ." TTFT_US=" cgen-ttft-us @ .
    ." DECODE5_FWD_US=" cgen-decode-fwd-us @ .
    ." TOTAL6_US=" cgen-total-us @ .
    ." NGEN=" ng . ." IDS=" ng 0 ?do i fb-last-token-id . loop cr
  loop
  nw 1 > if forthbrain-parallel-off then ;

s" A_009h"       1 0 0 5 bench-config
s" B_delta_only" 1 1 0 5 bench-config
s" C_conv_only"  1 0 1 5 bench-config
s" D_both_nw1"   1 1 1 5 bench-config
s" D_both_nw2"   2 1 1 5 bench-config
s" D_both_nw4"   4 1 1 5 bench-config
s" D_both_nw8"   8 1 1 5 bench-config
s" D_both_nw12" 12 1 1 5 bench-config
s" A_009h_nw4"   4 0 0 3 bench-config
fb-close
." MODEL_BENCH_DONE" cr
bye
