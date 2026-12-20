\ R003.E Milestone 7 — Detailed per-operation profiler for Qwen3.8-27B hybrid Metal.
\ Wraps individual Forth deferred operation bindings with microsecond timers to
\ attribute wall time accurately across:
\   - GPU Q8_0 projections (also records mt-gpu-exec-us, encode, commit, wait)
\   - CPU BF16 attn_q/k/v vs CPU BF16 output.weight (separated!)
\   - CPU full attention (op-attn-cached)
\   - CPU recurrent DeltaNet (op-ssm-delta, op-ssm-conv, gate/L2/sigmoid)
\   - CPU RMSNorm & elementwise (silu-mul, sigmoid-mul, vec-add)
\   - Q8_0 activation quantization (op-quant-q8_0, op-quant-q8_0-batch)
\   - Residual Forth / dispatch / data-copy overhead
\
\ Profiles both:
\   1. Single-token decode (16 committed steps after 16-token warmup)
\   2. Batched prefill (B=16, 176 tokens = 11 exact B=16 batches)

require ../../../forthbrain.fs

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

\ Timing accumulators (microseconds)
Variable pf-q8-mv-us     0 pf-q8-mv-us !
Variable pf-q8-mm-us     0 pf-q8-mm-us !
Variable pf-bf16-qkv-us  0 pf-bf16-qkv-us !
Variable pf-bf16-out-us  0 pf-bf16-out-us !
Variable pf-bf16-mm-us   0 pf-bf16-mm-us !
Variable pf-attn-us      0 pf-attn-us !
Variable pf-delta-us     0 pf-delta-us !
Variable pf-conv-us      0 pf-conv-us !
Variable pf-rms-us       0 pf-rms-us !
Variable pf-silu-us      0 pf-silu-us !
Variable pf-sigmul-us    0 pf-sigmul-us !
Variable pf-add-us       0 pf-add-us !
Variable pf-quant-us     0 pf-quant-us !
Variable pf-quant-b-us   0 pf-quant-b-us !
Variable pf-bf16-prep-us 0 pf-bf16-prep-us !
Variable pf-bf16-prepb-us 0 pf-bf16-prepb-us !
Variable pf-grp-wait-us  0 pf-grp-wait-us !

Variable pf-q8-mv-n      0 pf-q8-mv-n !
Variable pf-q8-mm-n      0 pf-q8-mm-n !
Variable pf-bf16-qkv-n   0 pf-bf16-qkv-n !
Variable pf-bf16-out-n   0 pf-bf16-out-n !
Variable pf-bf16-mm-n    0 pf-bf16-mm-n !
Variable pf-attn-n       0 pf-attn-n !
Variable pf-delta-n      0 pf-delta-n !
Variable pf-conv-n       0 pf-conv-n !
Variable pf-rms-n        0 pf-rms-n !
Variable pf-silu-n       0 pf-silu-n !
Variable pf-sigmul-n     0 pf-sigmul-n !
Variable pf-add-n        0 pf-add-n !
Variable pf-quant-n      0 pf-quant-n !
Variable pf-quant-b-n    0 pf-quant-b-n !

: pf-reset ( -- )
  0 pf-q8-mv-us !  0 pf-q8-mm-us !  0 pf-bf16-qkv-us !  0 pf-bf16-out-us !
  0 pf-bf16-mm-us ! 0 pf-attn-us !  0 pf-delta-us !     0 pf-conv-us !
  0 pf-rms-us !    0 pf-silu-us !   0 pf-sigmul-us !    0 pf-add-us !
  0 pf-quant-us !  0 pf-quant-b-us ! 0 pf-bf16-prep-us ! 0 pf-bf16-prepb-us !
  0 pf-grp-wait-us !
  0 pf-q8-mv-n !   0 pf-q8-mm-n !   0 pf-bf16-qkv-n !   0 pf-bf16-out-n !
  0 pf-bf16-mm-n ! 0 pf-attn-n !    0 pf-delta-n !      0 pf-conv-n !
  0 pf-rms-n !     0 pf-silu-n !    0 pf-sigmul-n !     0 pf-add-n !
  0 pf-quant-n !   0 pf-quant-b-n ! ;

\ Saved underlying execution tokens
0 Value orig-q8-mv
0 Value orig-q8-mm
0 Value orig-bf16-mv
0 Value orig-bf16-mm
0 Value orig-attn
0 Value orig-delta
0 Value orig-conv
0 Value orig-rms
0 Value orig-silu
0 Value orig-sigmul
0 Value orig-add
0 Value orig-quant
0 Value orig-quant-b
0 Value orig-grp-wait

\ Wrapper words (note: q35m-sig-matches? won't care because we reset before each phase)
: w-q8-mv ( W x y M K -- )
  utime drop { t0 } orig-q8-mv execute utime drop t0 - pf-q8-mv-us +! 1 pf-q8-mv-n +! ;
: w-q8-mm ( W x y B M K -- )
  utime drop { t0 } orig-q8-mm execute utime drop t0 - pf-q8-mm-us +! 1 pf-q8-mm-n +! ;
: w-bf16-mv ( W x y M K -- )
  over { M }
  utime drop { t0 } orig-bf16-mv execute utime drop t0 -
  M 100000 > if pf-bf16-out-us +! 1 pf-bf16-out-n +!
  else pf-bf16-qkv-us +! 1 pf-bf16-qkv-n +! then ;
: w-bf16-mm ( W x y B M K -- )
  utime drop { t0 } orig-bf16-mm execute utime drop t0 - pf-bf16-mm-us +! 1 pf-bf16-mm-n +! ;
: w-attn ( q k v out n nh nkv hd scores -- )
  utime drop { t0 } orig-attn execute utime drop t0 - pf-attn-us +! 1 pf-attn-n +! ;
: w-delta ( st q k v dec beta out nv nk sk -- )
  utime drop { t0 } orig-delta execute utime drop t0 - pf-delta-us +! 1 pf-delta-n +! ;
: w-conv ( x hist out newhist w cd k -- )
  utime drop { t0 } orig-conv execute utime drop t0 - pf-conv-us +! 1 pf-conv-n +! ;
: w-rms ( x w out n -- ) ( F: eps -- )
  utime drop { t0 } orig-rms execute utime drop t0 - pf-rms-us +! 1 pf-rms-n +! ;
: w-silu ( g u out n -- )
  utime drop { t0 } orig-silu execute utime drop t0 - pf-silu-us +! 1 pf-silu-n +! ;
: w-sigmul ( a g out n -- )
  utime drop { t0 } orig-sigmul execute utime drop t0 - pf-sigmul-us +! 1 pf-sigmul-n +! ;
: w-add ( a b out n -- )
  utime drop { t0 } orig-add execute utime drop t0 - pf-add-us +! 1 pf-add-n +! ;
: w-quant ( src dst n -- )
  utime drop { t0 } orig-quant execute utime drop t0 - pf-quant-us +! 1 pf-quant-n +! ;
: w-quant-b ( src dst B K -- )
  utime drop { t0 } orig-quant-b execute utime drop t0 - pf-quant-b-us +! 1 pf-quant-b-n +! ;
: w-grp-wait ( -- )
  utime drop { t0 } orig-grp-wait execute utime drop t0 - pf-grp-wait-us +! ;

: pf-install ( -- )
  s" op-matvec-q8_0"       find-name name>interpret dup defer@ to orig-q8-mv    ['] w-q8-mv    swap defer!
  s" op-matmul-q8_0"       find-name name>interpret dup defer@ to orig-q8-mm    ['] w-q8-mm    swap defer!
  s" op-matvec-bf16"       find-name name>interpret dup defer@ to orig-bf16-mv  ['] w-bf16-mv  swap defer!
  s" op-matmul-bf16"       find-name name>interpret dup defer@ to orig-bf16-mm  ['] w-bf16-mm  swap defer!
  s" op-attn-cached"       find-name name>interpret dup defer@ to orig-attn     ['] w-attn     swap defer!
  s" op-ssm-delta"         find-name name>interpret dup defer@ to orig-delta    ['] w-delta    swap defer!
  s" op-ssm-conv"          find-name name>interpret dup defer@ to orig-conv     ['] w-conv     swap defer!
  s" op-rmsnorm"           find-name name>interpret dup defer@ to orig-rms      ['] w-rms      swap defer!
  s" op-silu-mul"          find-name name>interpret dup defer@ to orig-silu     ['] w-silu     swap defer!
  s" op-sigmoid-mul"       find-name name>interpret dup defer@ to orig-sigmul   ['] w-sigmul   swap defer!
  s" op-vec-add"           find-name name>interpret dup defer@ to orig-add      ['] w-add      swap defer!
  s" op-quant-q8_0"        find-name name>interpret dup defer@ to orig-quant    ['] w-quant    swap defer!
  s" op-quant-q8_0-batch"  find-name name>interpret dup defer@ to orig-quant-b  ['] w-quant-b  swap defer!
  s" op-proj-group-wait"   find-name name>interpret dup defer@ to orig-grp-wait ['] w-grp-wait swap defer!
  ;

: pf-uninstall ( -- )
  s" op-matvec-q8_0"       find-name name>interpret orig-q8-mv    swap defer!
  s" op-matmul-q8_0"       find-name name>interpret orig-q8-mm    swap defer!
  s" op-matvec-bf16"       find-name name>interpret orig-bf16-mv  swap defer!
  s" op-matmul-bf16"       find-name name>interpret orig-bf16-mm  swap defer!
  s" op-attn-cached"       find-name name>interpret orig-attn     swap defer!
  s" op-ssm-delta"         find-name name>interpret orig-delta    swap defer!
  s" op-ssm-conv"          find-name name>interpret orig-conv     swap defer!
  s" op-rmsnorm"           find-name name>interpret orig-rms      swap defer!
  s" op-silu-mul"          find-name name>interpret orig-silu     swap defer!
  s" op-sigmoid-mul"       find-name name>interpret orig-sigmul   swap defer!
  s" op-vec-add"           find-name name>interpret orig-add      swap defer!
  s" op-quant-q8_0"        find-name name>interpret orig-quant    swap defer!
  s" op-quant-q8_0-batch"  find-name name>interpret orig-quant-b  swap defer!
  s" op-proj-group-wait"   find-name name>interpret orig-grp-wait swap defer!
  ;

: pf-dump ( label-a label-u wall-us steps -- )
  { la lu wus st }
  ." PROF label=" la lu type
  ."  wall_us=" wus 0 .r
  ."  steps=" st 0 .r
  ."  q8_mv_us=" pf-q8-mv-us @ 0 .r
  ."  q8_mm_us=" pf-q8-mm-us @ 0 .r
  ."  grp_wait_us=" pf-grp-wait-us @ 0 .r
  ."  gpu_exec_us=" fb-gpu-execution-us 0 .r
  ."  gpu_sub_us=" fb-gpu-submission-us 0 .r
  ."  gpu_wait_us=" fb-gpu-wait-us 0 .r
  ."  gpu_cmds=" fb-gpu-cmd-buffers 0 .r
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
  ."  q8_mv_n=" pf-q8-mv-n @ 0 .r
  ."  q8_mm_n=" pf-q8-mm-n @ 0 .r
  ."  bf16_qkv_n=" pf-bf16-qkv-n @ 0 .r
  ."  bf16_out_n=" pf-bf16-out-n @ 0 .r
  ."  bf16_mm_n=" pf-bf16-mm-n @ 0 .r
  ."  attn_n=" pf-attn-n @ 0 .r
  ."  delta_n=" pf-delta-n @ 0 .r
  ."  conv_n=" pf-conv-n @ 0 .r
  ."  rms_n=" pf-rms-n @ 0 .r
  ."  silu_n=" pf-silu-n @ 0 .r
  ."  sigmul_n=" pf-sigmul-n @ 0 .r
  ."  add_n=" pf-add-n @ 0 .r
  ."  quant_n=" pf-quant-n @ 0 .r
  ."  quant_b_n=" pf-quant-b-n @ 0 .r cr ;

Create pf-ids 256 cells allot
: init-pf-ids ( -- )
  248045 pf-ids 0 cells + !  846 pf-ids 1 cells + !  198 pf-ids 2 cells + !
  12675 pf-ids 3 cells + !  248046 pf-ids 4 cells + !  198 pf-ids 5 cells + !
  192 6 ?do 760 i 19 * + 5000 mod 100 + pf-ids i cells + ! loop ;

0 Value pf-logits
: main ( -- )
  init-pf-ids
  s" R003E_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  0 fb-set-stream
  fb-sampler-greedy
  fb-use-metal
  10 fb-set-workers
  16 fb-set-batch-size
  ma mu 1024 fb-load
  s" forthbrain-parallel-r002-gemm" find-name ?dup if
    10 swap name>interpret execute
  then
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  16 fb-set-batch-size
  fb-model-vocab 4 * allocate throw to pf-logits

  \ Warmup
  fb-reset
  pf-ids 16 pf-logits s" q35m-prefill" find-name name>interpret execute

  \ Install profiling wrappers (re-reset snapshot so q35m-valid? passes)
  pf-install
  \ Phase 1: Single-token decode (16 committed steps after 16-tok prefill)
  fb-reset
  pf-ids 16 pf-logits s" q35m-prefill" find-name name>interpret execute
  pf-reset
  s" metal-stats-reset" opt-run
  utime drop { t0 }
  16 0 do
    760 i + pf-logits s" q35m-step" find-name name>interpret execute
  loop
  utime drop t0 - { dec-us }
  s" decode_16steps" dec-us 16 pf-dump

  \ Phase 2: Batched prefill (176 tokens = 11 exact B=16 chunks)
  \ Call q35m-prefill-batched directly so profiling wrappers do not trigger
  \ the batch-gate custom-op fallback check.
  fb-reset
  pf-reset
  s" metal-stats-reset" opt-run
  utime drop { p0 }
  pf-ids 176 pf-logits 16 s" q35m-prefill-batched" find-name name>interpret execute
  utime drop p0 - { pre-us }
  s" prefill_b16_176tok" pre-us 176 pf-dump

  pf-uninstall
  pf-logits free throw
  fb-close
  ." PROFILE_27B_OK" cr ;

main bye
