\ R003.F.4D — multi-turn incremental reuse vs reuse-disabled contrast driver (graph=4).
\
\ Environment:
\   INC_MODEL   path to GGUF
\   INC_P1      prompt token IDs (card185 166t)
\   INC_FOLLOW  follow-up token IDs (w3_short[:12])
\   INC_REUSE   1 = state reuse on (default), 0 = reuse disabled

require ../../../forthbrain.fs
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing word" exception throw then name>interpret ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

4096 constant MAXT
Create base-p MAXT cells allot
Create hist-buf MAXT cells allot
Create follow-buf 64 cells allot
Create wbuf 2 cells allot
Variable base-n 0 base-n !
Variable hist-n 0 hist-n !
Variable follow-n 0 follow-n !

: load-ids ( pa pu dst maxc nvar -- )
  { pa pu dst maxc nv | fa fn pos ch val ind }
  0 nv !
  pa pu slurp-file to fn to fa
  0 to pos 0 to val 0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if
      val 10 * ch [char] 0 - + to val 1 to ind
    else
      ind if nv @ maxc < if val dst nv @ cells + ! 1 nv +! then 0 to val 0 to ind then
    then
    pos 1+ to pos
  repeat
  ind if nv @ maxc < if val dst nv @ cells + ! 1 nv +! then then
  fa free throw ;

: append-tok ( tok -- )
  hist-n @ MAXT < if hist-buf hist-n @ cells + ! 1 hist-n +! else drop then ;
: append-gen ( ng -- )
  0 ?do i fb-last-token-id append-tok loop ;
: append-follow ( -- )
  follow-n @ 0 ?do follow-buf i cells + @ append-tok loop ;

: emit-turn ( lbl-a lbl-u ng -- )
  { la lu ng }
  cr la lu type ."  TURN lbl=" la lu type
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  reused_n=" fb-last-reused-tokens 0 .r
  ."  new_n=" fb-last-new-prompt-tokens 0 .r
  ."  full_replay=" fb-last-full-replay? if 1 else 0 then 0 .r
  ."  reason=" fb-last-replay-reason$ type
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  total_us=" fb-last-total-us 0 .r
  ."  gen_n=" ng 0 .r
  ."  cmd_bufs=" fb-last-gpu-cmd-buffers 0 .r
  ."  sync_waits=" fb-last-gpu-sync-waits 0 .r
  ."  chains=" fb-last-gpu-graph-chains 0 .r
  ."  saved_waits=" fb-last-gpu-graph-saved-waits 0 .r
  ."  rec_state_uploads=" s" mt-rec-state-uploads" dyn-var@ 0 .r
  ."  rec_state_downloads=" s" mt-rec-state-downloads" dyn-var@ 0 .r
  ."  attn_blocks=" s" mt4-attn-blocks" dyn-var@ 0 .r
  ."  attn_fallbacks=" s" mt4-attn-fallbacks" dyn-var@ 0 .r
  ."  kv_writes=" s" mt4-kv-writes" dyn-var@ 0 .r
  ."  kv_alloc_b=" s" mt4-stat-kv-allocated-bytes" find-name ?dup if name>interpret execute else 0 then 0 .r
  ."  ids=" ng 0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop cr ;

: run-3turn ( -- )
  { | ng }
  fb-reset
  0 hist-n !
  base-n @ 0 ?do base-p i cells + @ append-tok loop
  hist-buf hist-n @ 16 fb-generate-tokens to ng
  s" T1" ng emit-turn
  ng append-gen append-follow
  hist-buf hist-n @ 16 fb-generate-tokens-incremental to ng
  s" T2" ng emit-turn
  ng append-gen append-follow
  hist-buf hist-n @ 16 fb-generate-tokens-incremental to ng
  s" T3" ng emit-turn ;

: main ( -- )
  { | ma mu pa pu fa fu reuse-flag }
  s" INC_MODEL" getenv to mu to ma
  s" INC_P1" getenv to pu to pa
  s" INC_FOLLOW" getenv to fu to fa
  s" INC_REUSE" 1 env-u to reuse-flag
  pa pu base-p MAXT base-n load-ids
  fa fu follow-buf 64 follow-n load-ids
  ma mu 4096 fb-load
  10 fb-set-workers
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  s" metal-use-graph-full" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  reuse-flag fb-set-state-reuse
  ." INC_META reuse=" reuse-flag 0 .r ."  graph=" fb-gpu-graph-mode$ type cr
  999 wbuf ! 1000 wbuf cell+ !
  wbuf 2 2 fb-generate-tokens drop
  fb-reset
  run-3turn
  fb-close
  ." CLOSE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr ;
main bye
