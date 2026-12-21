\ R003.F.3B Milestone 5 — Per-operation profiler for Qwen3.8-27B.
\ Profiles 16-step decode and 176-token B=32 prefill across BF16 modes.
require ../../../forthbrain.fs

: env-s ( a u da du -- a u ) { a u da du } a u getenv dup 0= if 2drop da du then ;
: env-u ( a u def -- n ) { a u def } a u getenv dup 0= if 2drop def exit then 0 0 2swap >number nip 0= if d>s else 2drop def then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

Variable pf-q8-mv-us    0 pf-q8-mv-us !
Variable pf-q8-mm-us    0 pf-q8-mm-us !
Variable pf-bf16-qkv-us 0 pf-bf16-qkv-us !
Variable pf-bf16-out-us 0 pf-bf16-out-us !
Variable pf-bf16-mm-us  0 pf-bf16-mm-us !
Variable pf-attn-us     0 pf-attn-us !
Variable pf-delta-us    0 pf-delta-us !
Variable pf-conv-us     0 pf-conv-us !
Variable pf-rms-us      0 pf-rms-us !
Variable pf-silu-us     0 pf-silu-us !
Variable pf-sigmul-us   0 pf-sigmul-us !
Variable pf-add-us      0 pf-add-us !
Variable pf-quant-us    0 pf-quant-us !
Variable pf-quant-b-us  0 pf-quant-b-us !
Variable pf-grp-wait-us 0 pf-grp-wait-us !

: pf-reset ( -- )
  0 pf-q8-mv-us !  0 pf-q8-mm-us !  0 pf-bf16-qkv-us !  0 pf-bf16-out-us !
  0 pf-bf16-mm-us ! 0 pf-attn-us !  0 pf-delta-us !     0 pf-conv-us !
  0 pf-rms-us !    0 pf-silu-us !   0 pf-sigmul-us !    0 pf-add-us !
  0 pf-quant-us !  0 pf-quant-b-us ! 0 pf-grp-wait-us ! ;

0 Value o-q8mv 0 Value o-q8mm 0 Value o-bfmv 0 Value o-bfmm
0 Value o-attn 0 Value o-delta 0 Value o-conv 0 Value o-rms
0 Value o-silu 0 Value o-sig 0 Value o-add 0 Value o-qt 0 Value o-qtb 0 Value o-gw

: w-q8mv ( W x y M K -- ) utime drop { t0 } o-q8mv execute utime drop t0 - pf-q8-mv-us +! ;
: w-q8mm ( W x y B M K -- ) utime drop { t0 } o-q8mm execute utime drop t0 - pf-q8-mm-us +! ;
: w-bfmv ( W x y M K -- ) over { M } utime drop { t0 } o-bfmv execute utime drop t0 - M 100000 > if pf-bf16-out-us +! else pf-bf16-qkv-us +! then ;
: w-bfmm ( W x y B M K -- ) utime drop { t0 } o-bfmm execute utime drop t0 - pf-bf16-mm-us +! ;
: w-attn ( q k v out n nh nkv hd scores -- ) utime drop { t0 } o-attn execute utime drop t0 - pf-attn-us +! ;
: w-delta ( st q k v dec beta out nv nk sk -- ) utime drop { t0 } o-delta execute utime drop t0 - pf-delta-us +! ;
: w-conv ( x hist out newhist w cd k -- ) utime drop { t0 } o-conv execute utime drop t0 - pf-conv-us +! ;
: w-rms ( x w out n -- ) ( F: eps -- ) utime drop { t0 } o-rms execute utime drop t0 - pf-rms-us +! ;
: w-silu ( g u out n -- ) utime drop { t0 } o-silu execute utime drop t0 - pf-silu-us +! ;
: w-sig ( a g out n -- ) utime drop { t0 } o-sig execute utime drop t0 - pf-sigmul-us +! ;
: w-add ( a b out n -- ) utime drop { t0 } o-add execute utime drop t0 - pf-add-us +! ;
: w-qt ( src dst n -- ) utime drop { t0 } o-qt execute utime drop t0 - pf-quant-us +! ;
: w-qtb ( src dst B K -- ) utime drop { t0 } o-qtb execute utime drop t0 - pf-quant-b-us +! ;
: w-gw ( -- ) utime drop { t0 } o-gw execute utime drop t0 - pf-grp-wait-us +! ;

: pf-install ( -- )
  s" op-matvec-q8_0"      find-name name>interpret dup defer@ to o-q8mv  ['] w-q8mv  swap defer!
  s" op-matmul-q8_0"      find-name name>interpret dup defer@ to o-q8mm  ['] w-q8mm  swap defer!
  s" op-matvec-bf16"      find-name name>interpret dup defer@ to o-bfmv  ['] w-bfmv  swap defer!
  s" op-matmul-bf16"      find-name name>interpret dup defer@ to o-bfmm  ['] w-bfmm  swap defer!
  s" op-attn-cached"      find-name name>interpret dup defer@ to o-attn  ['] w-attn  swap defer!
  s" op-ssm-delta"        find-name name>interpret dup defer@ to o-delta ['] w-delta swap defer!
  s" op-ssm-conv"         find-name name>interpret dup defer@ to o-conv  ['] w-conv  swap defer!
  s" op-rmsnorm"          find-name name>interpret dup defer@ to o-rms   ['] w-rms   swap defer!
  s" op-silu-mul"         find-name name>interpret dup defer@ to o-silu  ['] w-silu  swap defer!
  s" op-sigmoid-mul"      find-name name>interpret dup defer@ to o-sig   ['] w-sig   swap defer!
  s" op-vec-add"          find-name name>interpret dup defer@ to o-add   ['] w-add   swap defer!
  s" op-quant-q8_0"       find-name name>interpret dup defer@ to o-qt    ['] w-qt    swap defer!
  s" op-quant-q8_0-batch" find-name name>interpret dup defer@ to o-qtb   ['] w-qtb   swap defer!
  s" op-proj-group-wait"  find-name name>interpret dup defer@ to o-gw    ['] w-gw    swap defer! ;

: pf-uninstall ( -- )
  s" op-matvec-q8_0"      find-name name>interpret o-q8mv  swap defer!
  s" op-matmul-q8_0"      find-name name>interpret o-q8mm  swap defer!
  s" op-matvec-bf16"      find-name name>interpret o-bfmv  swap defer!
  s" op-matmul-bf16"      find-name name>interpret o-bfmm  swap defer!
  s" op-attn-cached"      find-name name>interpret o-attn  swap defer!
  s" op-ssm-delta"        find-name name>interpret o-delta swap defer!
  s" op-ssm-conv"         find-name name>interpret o-conv  swap defer!
  s" op-rmsnorm"          find-name name>interpret o-rms   swap defer!
  s" op-silu-mul"         find-name name>interpret o-silu  swap defer!
  s" op-sigmoid-mul"      find-name name>interpret o-sig   swap defer!
  s" op-vec-add"          find-name name>interpret o-add   swap defer!
  s" op-quant-q8_0"       find-name name>interpret o-qt    swap defer!
  s" op-quant-q8_0-batch" find-name name>interpret o-qtb   swap defer!
  s" op-proj-group-wait"  find-name name>interpret o-gw    swap defer! ;

: pf-dump ( la lu wus st bs -- )
  { la lu wus st bs }
  cr ." PROF bf16=" fb-gpu-bf16-mode$ type
  ."  grp=" s" PF_GRP" 1 env-u 0 .r
  ."  batch=" bs 0 .r
  ."  label=" la lu type
  ."  wall_us=" wus 0 .r
  ."  steps=" st 0 .r
  ."  q8_mv_us=" pf-q8-mv-us @ 0 .r
  ."  q8_mm_us=" pf-q8-mm-us @ 0 .r
  ."  bf16_qkv_us=" pf-bf16-qkv-us @ 0 .r
  ."  bf16_out_us=" pf-bf16-out-us @ 0 .r
  ."  bf16_mm_us=" pf-bf16-mm-us @ 0 .r
  ."  attn_us=" pf-attn-us @ 0 .r
  ."  delta_us=" pf-delta-us @ 0 .r
  ."  conv_us=" pf-conv-us @ 0 .r
  ."  rms_us=" pf-rms-us @ 0 .r
  ."  silu_us=" pf-silu-us @ 0 .r
  ."  sigmul_us=" pf-sigmul-us @ 0 .r
  ."  add_us=" pf-add-us @ 0 .r
  ."  quant_us=" pf-quant-us @ 0 .r
  ."  quant_b_us=" pf-quant-b-us @ 0 .r
  ."  grp_wait_us=" pf-grp-wait-us @ 0 .r
  ."  gpu_exec_us=" fb-last-gpu-execution-us 0 .r
  ."  gpu_wait_us=" fb-last-gpu-wait-us 0 .r
  ."  bf16_gpu_calls=" fb-last-gpu-bf16-projection-calls 0 .r
  ."  bf16_cpu_calls=" fb-last-gpu-bf16-cpu-calls 0 .r
  ."  bf16_exec_us=" fb-last-gpu-bf16-exec-us 0 .r
  ."  cmd_bufs=" fb-last-gpu-cmd-buffers 0 .r
  ."  sync_waits=" fb-last-gpu-sync-waits 0 .r cr ;

Create p176 176 cells allot
: init-176 176 0 ?do 760 i 37 * + 5000 mod 100 + p176 i cells + ! loop ;

: main ( -- )
  { | ba bu grp bs }
  init-176
  s" PF_BF16" s" auto" env-s to bu to ba
  s" PF_GRP" 1 env-u to grp
  s" PF_BATCH" 32 env-u to bs
  s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 4096 fb-load
  10 fb-set-workers
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" find-name name>interpret execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  ba bu s" off" str= if s" metal-use-bf16-off" opt-run
  else ba bu s" output" str= if s" metal-use-bf16-output" opt-run
  else ba bu s" strict" str= if s" metal-use-bf16-strict" opt-run
  else ba bu s" dd_exp" str= if s" metal-use-bf16-dd-exp" opt-run
  else ba bu s" f32_exp" str= if s" metal-use-bf16-f32-exp" opt-run
  else s" metal-use-bf16-auto" opt-run
  then then then then then
  grp s" metal-use-bf16-group" find-name name>interpret execute
  bs fb-set-batch-size
  fb-sampler-greedy
  \ Warmup
  p176 8 2 fb-generate-tokens drop
  fb-reset
  \ Profile prefill 176t + 16 decode steps (run in one generate call, split via fb-last-prefill-us / decode-us)
  pf-reset pf-install
  p176 176 1 fb-generate-tokens drop
  pf-uninstall
  s" prefill176" fb-last-prefill-us 176 bs pf-dump
  pf-reset pf-install
  p176 16 1 fb-generate-tokens drop
  pf-uninstall
  s" p16_only" fb-last-prefill-us 16 bs pf-dump
  pf-reset pf-install
  fb-reset
  p176 16 17 fb-generate-tokens drop
  pf-uninstall
  s" p16_plus_d16" fb-last-decode-us 16 bs pf-dump
  fb-close ;

main bye
