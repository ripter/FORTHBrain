\ R003.F.2 Milestone 4 — Per-operation profiler for Qwen3.8-27B.
\ Profiles opt_f1 (B=16), opt (B=16), and opt (B=32) on 16-step decode and
\ 176-token batched prefill under identical settings.

require ../../../forthbrain.fs

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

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

0 Value orig-q8-mv  0 Value orig-q8-mm  0 Value orig-bf16-mv  0 Value orig-bf16-mm
0 Value orig-attn   0 Value orig-delta  0 Value orig-conv     0 Value orig-rms
0 Value orig-silu   0 Value orig-sigmul 0 Value orig-add      0 Value orig-quant
0 Value orig-quant-b 0 Value orig-grp-wait

: w-q8-mv ( W x y M K -- ) utime drop { t0 } orig-q8-mv execute utime drop t0 - pf-q8-mv-us +! ;
: w-q8-mm ( W x y B M K -- ) utime drop { t0 } orig-q8-mm execute utime drop t0 - pf-q8-mm-us +! ;
: w-bf16-mv ( W x y M K -- )
  over { M } utime drop { t0 } orig-bf16-mv execute utime drop t0 -
  M 100000 > if pf-bf16-out-us +! else pf-bf16-qkv-us +! then ;
: w-bf16-mm ( W x y B M K -- ) utime drop { t0 } orig-bf16-mm execute utime drop t0 - pf-bf16-mm-us +! ;
: w-attn ( q k v out n nh nkv hd scores -- ) utime drop { t0 } orig-attn execute utime drop t0 - pf-attn-us +! ;
: w-delta ( st q k v dec beta out nv nk sk -- ) utime drop { t0 } orig-delta execute utime drop t0 - pf-delta-us +! ;
: w-conv ( x hist out newhist w cd k -- ) utime drop { t0 } orig-conv execute utime drop t0 - pf-conv-us +! ;
: w-rms ( x w out n -- ) ( F: eps -- ) utime drop { t0 } orig-rms execute utime drop t0 - pf-rms-us +! ;
: w-silu ( g u out n -- ) utime drop { t0 } orig-silu execute utime drop t0 - pf-silu-us +! ;
: w-sigmul ( a g out n -- ) utime drop { t0 } orig-sigmul execute utime drop t0 - pf-sigmul-us +! ;
: w-add ( a b out n -- ) utime drop { t0 } orig-add execute utime drop t0 - pf-add-us +! ;
: w-quant ( src dst n -- ) utime drop { t0 } orig-quant execute utime drop t0 - pf-quant-us +! ;
: w-quant-b ( src dst B K -- ) utime drop { t0 } orig-quant-b execute utime drop t0 - pf-quant-b-us +! ;
: w-grp-wait ( -- ) utime drop { t0 } orig-grp-wait execute utime drop t0 - pf-grp-wait-us +! ;

: pf-install ( -- )
  s" op-matvec-q8_0"      find-name name>interpret dup defer@ to orig-q8-mv    ['] w-q8-mv    swap defer!
  s" op-matmul-q8_0"      find-name name>interpret dup defer@ to orig-q8-mm    ['] w-q8-mm    swap defer!
  s" op-matvec-bf16"      find-name name>interpret dup defer@ to orig-bf16-mv  ['] w-bf16-mv  swap defer!
  s" op-matmul-bf16"      find-name name>interpret dup defer@ to orig-bf16-mm  ['] w-bf16-mm  swap defer!
  s" op-attn-cached"      find-name name>interpret dup defer@ to orig-attn     ['] w-attn     swap defer!
  s" op-ssm-delta"        find-name name>interpret dup defer@ to orig-delta    ['] w-delta    swap defer!
  s" op-ssm-conv"         find-name name>interpret dup defer@ to orig-conv     ['] w-conv     swap defer!
  s" op-rmsnorm"          find-name name>interpret dup defer@ to orig-rms      ['] w-rms      swap defer!
  s" op-silu-mul"         find-name name>interpret dup defer@ to orig-silu     ['] w-silu     swap defer!
  s" op-sigmoid-mul"      find-name name>interpret dup defer@ to orig-sigmul   ['] w-sigmul   swap defer!
  s" op-vec-add"          find-name name>interpret dup defer@ to orig-add      ['] w-add      swap defer!
  s" op-quant-q8_0"       find-name name>interpret dup defer@ to orig-quant    ['] w-quant    swap defer!
  s" op-quant-q8_0-batch" find-name name>interpret dup defer@ to orig-quant-b  ['] w-quant-b  swap defer!
  s" op-proj-group-wait"  find-name name>interpret dup defer@ to orig-grp-wait ['] w-grp-wait swap defer! ;

: pf-uninstall ( -- )
  s" op-matvec-q8_0"      find-name name>interpret orig-q8-mv    swap defer!
  s" op-matmul-q8_0"      find-name name>interpret orig-q8-mm    swap defer!
  s" op-matvec-bf16"      find-name name>interpret orig-bf16-mv  swap defer!
  s" op-matmul-bf16"      find-name name>interpret orig-bf16-mm  swap defer!
  s" op-attn-cached"      find-name name>interpret orig-attn     swap defer!
  s" op-ssm-delta"        find-name name>interpret orig-delta    swap defer!
  s" op-ssm-conv"         find-name name>interpret orig-conv     swap defer!
  s" op-rmsnorm"          find-name name>interpret orig-rms      swap defer!
  s" op-silu-mul"         find-name name>interpret orig-silu     swap defer!
  s" op-sigmoid-mul"      find-name name>interpret orig-sigmul   swap defer!
  s" op-vec-add"          find-name name>interpret orig-add      swap defer!
  s" op-quant-q8_0"       find-name name>interpret orig-quant    swap defer!
  s" op-quant-q8_0-batch" find-name name>interpret orig-quant-b  swap defer!
  s" op-proj-group-wait"  find-name name>interpret orig-grp-wait swap defer! ;

: pf-dump ( kern-a kern-u label-a label-u wall-us steps bs -- )
  { ka ku la lu wus st bs }
  ." PROF kernel=" ka ku type
  ."  batch=" bs 0 .r
  ."  label=" la lu type
  ."  wall_us=" wus 0 .r
  ."  steps=" st 0 .r
  ."  q8_mv_us=" pf-q8-mv-us @ 0 .r
  ."  q8_mm_us=" pf-q8-mm-us @ 0 .r
  ."  grp_wait_us=" pf-grp-wait-us @ 0 .r
  ."  gpu_exec_us=" fb-gpu-execution-us 0 .r
  ."  gpu_sub_us=" fb-gpu-submission-us 0 .r
  ."  gpu_wait_us=" fb-gpu-wait-us 0 .r
  ."  gpu_cmd_us=" fb-gpu-command-us 0 .r
  ."  gpu_cmds=" fb-gpu-cmd-buffers 0 .r
  ."  gpu_dispatches=" fb-gpu-dispatches 0 .r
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
  ."  quant_b_us=" pf-quant-b-us @ 0 .r cr ;

Create pf-ids 256 cells allot
: init-pf-ids ( -- )
  248045 pf-ids 0 cells + !  846 pf-ids 1 cells + !  198 pf-ids 2 cells + !
  12675 pf-ids 3 cells + !  248046 pf-ids 4 cells + !  198 pf-ids 5 cells + !
  192 6 ?do 760 i 19 * + 5000 mod 100 + pf-ids i cells + ! loop ;

0 Value pf-logits
: main ( -- )
  init-pf-ids
  s" PF_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" PF_KERNEL" s" opt" env-s { ka ku }
  s" PF_BATCH" 16 env-u { bs }
  0 fb-set-stream
  fb-sampler-greedy
  fb-use-metal
  10 fb-set-workers
  bs fb-set-batch-size
  ma mu 1024 fb-load
  s" forthbrain-parallel-r002-gemm" find-name ?dup if 10 swap name>interpret execute then
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  ka ku s" opt_f1" str= if s" metal-use-opt-f1" opt-run else
    ka ku s" b1" str= if s" metal-use-b1" opt-run else s" metal-use-opt" opt-run then
  then
  bs fb-set-batch-size
  fb-model-vocab 4 * allocate throw to pf-logits

  fb-reset
  pf-ids 16 pf-logits s" q35m-prefill" find-name name>interpret execute

  pf-install
  fb-reset
  pf-ids 16 pf-logits s" q35m-prefill" find-name name>interpret execute
  pf-reset
  s" metal-stats-reset" opt-run
  utime drop { t0 }
  16 0 do 760 i + pf-logits s" q35m-step" find-name name>interpret execute loop
  utime drop t0 - { dec-us }
  fb-gpu-kernel$ s" decode_16steps" dec-us 16 bs pf-dump

  fb-reset
  pf-reset
  s" metal-stats-reset" opt-run
  utime drop { p0 }
  pf-ids 176 pf-logits bs s" q35m-prefill-batched" find-name name>interpret execute
  utime drop p0 - { pre-us }
  fb-gpu-kernel$ s" prefill_176tok" pre-us 176 bs pf-dump

  pf-uninstall
  pf-logits free throw
  fb-close
  ." PROFILE_R003F2_OK" cr ;

main bye
