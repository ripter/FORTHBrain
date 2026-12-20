\ R003.D.1 whole-model inference, synchronization counter, and multi-step
\ complete-logit capture probe.
\
\ Environment variables:
\   R003_BACKEND      native | portable | metal
\   R003_METAL_MODE   grouped | sync (or FORTHBRAIN_METAL_MODE)
\   R003_MAX_NEW      tokens to generate (default 4)
\   R003_RUNS         repetitions in same process (default 1)
\   R003_RELOAD       1 to close and reopen model between runs
\   R003_SAMPLER      greedy | seeded
\   R003_PROMPT       prompt text
\   R003_LOGIT_DIR    optional dir to dump step_0.f32 .. step_K.f32 (full vocab)
\   R003_NATIVE_R002  1 to enable R002 GEMM on native backend
\   R003_NATIVE_ELEM  1 to enable native elementwise (default 1 for non-portable)

require ../../../forthbrain.fs
require ../../../tests/test-paths.fs

: env-or ( env-a env-u default-a default-u -- a u )
  2swap getenv dup 0= if 2drop else 2swap 2drop then ;
: env-int ( env-a env-u default -- n )
  >r getenv dup 0= if 2drop r> exit then
  0 0 2swap >number nip 0= if d>s r> drop else 2drop r> then ;

s" R003_BACKEND" s" metal" env-or 2constant backend-name
s" R003_METAL_MODE" s" " env-or 2constant metal-mode-override
s" R003_SAMPLER" s" greedy" env-or 2constant sampler-name
s" R003_PROMPT" s" The capital of France is" env-or 2constant r003-prompt
s" R003_LOGIT_DIR" s" " env-or 2constant logit-dir
s" R003_MAX_NEW" 4 env-int constant max-new
s" R003_RUNS" 1 env-int constant run-count
s" R003_RELOAD" 0 env-int constant reload-count
s" R003_NATIVE_ELEM" 1 env-int constant native-elem
s" R003_NATIVE_R002" 0 env-int constant native-r002

Create p-path-buf 600 allot
Variable p-fd 0 p-fd !

: dump-step-logits ( tok-id step -- stop? )
  swap drop
  logit-dir nip 0= if drop false exit then
  logit-dir p-path-buf swap move
  logit-dir nip { off }
  s" /step_" p-path-buf off + swap move  6 off + to off
  s>d <# #s #> { sa su }
  sa p-path-buf off + su move  su off + to off
  s" .f32" p-path-buf off + swap move  4 off + to off
  p-path-buf off w/o create-file throw p-fd !
  cgen-logits-buf fb-model-vocab 4 * p-fd @ write-file throw
  p-fd @ close-file throw
  false ;

: select-probe-backend ( -- )
  backend-name s" metal" str= if fb-use-metal exit then
  backend-name s" portable" str= if fb-use-portable exit then
  backend-name s" native" str= if fb-use-native exit then
  s" unknown R003_BACKEND" exception throw ;

: apply-probe-sampler ( -- )
  sampler-name s" seeded" str= if
    40 0.7e 0.95e fb-sampler-prob  12345 fb-seed exit
  then
  fb-sampler-greedy ;

: apply-native-r002 ( -- )
  fb-workers @ 1 <= if
    s" forthbrain-use-r002-gemm" find-name ?dup if
      name>interpret execute
    else
      s" R002 native GEMM backend unavailable" exception throw
    then
  else
    s" forthbrain-parallel-r002-gemm" find-name ?dup if
      name>interpret fb-workers @ swap execute
    else
      s" R002 parallel GEMM backend unavailable" exception throw
    then
  then ;

: apply-metal-mode ( -- )
  metal-mode-override s" sync" str= if
    s" metal-use-sync" fb-run-word? drop exit
  then
  metal-mode-override s" grouped" str= if
    s" metal-use-grouped" fb-run-word? drop exit
  then ;

: load-probe ( -- )
  fb-test-qwen08b$ 512 fb-load
  fb-model-config$ s" qwen35-0.8b" str= 0= if
    s" unexpected probe model" exception throw
  then
  native-r002 backend-name s" native" str= and if apply-native-r002 then
  native-elem backend-name s" portable" str= 0= and if
    s" forthbrain-elem-on" find-name ?dup if
      name>interpret execute
    else
      s" native elementwise backend unavailable" exception throw
    then
  then
  backend-name s" metal" str= if
    apply-metal-mode
    fb-state-reuse? if s" Metal reuse unexpectedly enabled" exception throw then
  else
    0 fb-set-state-reuse
  then ;

: print-generated ( -- )
  ." ids=" fb-last-token-count 0 ?do
    i 0> if ." ," then i fb-last-token-id 0 .r
  loop cr ;

: print-measurements ( run -- )
  ." R003_MEASURE backend=" backend-name type
  ."  mode=" fb-gpu-mode$ type
  ."  sampler=" sampler-name type
  ."  native_elem=" native-elem 0 .r
  ."  native_r002=" native-r002 0 .r
  ."  run=" 0 .r
  ."  prompt_tokens=" fb-last-prompt-tokens 0 .r
  ."  generated=" fb-last-token-count 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  total_us=" fb-last-total-us 0 .r
  ."  batch=" fb-last-effective-batch 0 .r
  ."  projections=" fb-gpu-projection-calls 0 .r
  ."  dispatches=" fb-gpu-dispatches 0 .r
  ."  cmd_buffers=" fb-gpu-cmd-buffers 0 .r
  ."  commits=" fb-gpu-cmd-commits 0 .r
  ."  sync_waits=" fb-gpu-sync-waits 0 .r
  ."  grouped_cmds=" fb-gpu-grouped-cmds 0 .r
  ."  overlapped_cmds=" fb-gpu-overlapped-cmds 0 .r
  ."  input_uploads=" fb-gpu-input-uploads 0 .r
  ."  cpu_q8_fallbacks=" fb-cpu-q8-projection-calls 0 .r
  ."  gpu_exec_us=" fb-gpu-execution-us 0 .r
  ."  gpu_command_us=" fb-gpu-command-us 0 .r
  ."  gpu_submit_us=" fb-gpu-submission-us 0 .r
  ."  gpu_wait_us=" fb-gpu-wait-us 0 .r
  ."  weight_buffers=" fb-gpu-weight-buffers 0 .r
  ."  weight_bytes=" fb-gpu-weight-bytes 0 .r cr
  print-generated ;

: hook-noop ( tok step -- stop? ) 2drop false ;

: run-request ( run -- )
  { run }
  apply-probe-sampler
  0 fb-set-stream
  logit-dir nip 0> run 0= and if
    ['] dump-step-logits fb-set-token-hook
  else
    ['] hook-noop fb-set-token-hook
  then
  r003-prompt max-new fb-generate-text drop
  ['] hook-noop fb-set-token-hook
  run print-measurements ;

: probe-main ( -- )
  { | started }
  utime drop to started
  select-probe-backend
  load-probe
  ." R003_STARTUP_US=" utime drop started - 0 .r cr
  ." R003_MODEL=" fb-model-name$ type cr
  ." R003_DEVICE=" fb-gpu-device$ type cr
  ." R003_MODE=" fb-gpu-mode$ type cr
  run-count 0 ?do i run-request loop
  fb-close
  reload-count 0 ?do
    load-probe
    apply-probe-sampler
    0 fb-set-stream
    r003-prompt 1 fb-generate-text drop
    ." R003_RELOAD_OK generation=" i 0 .r
    ."  projections=" fb-gpu-projection-calls 0 .r
    ."  cmd_buffers=" fb-gpu-cmd-buffers 0 .r cr
    fb-close
  loop
  ." R003_GPU_LIVE_BUFFERS=" fb-gpu-live-buffers 0 .r cr
  ." R003_GPU_LIVE_GROUPS=" fb-gpu-live-groups 0 .r cr
  ." R003_STACK depth=" depth 0 .r ."  fdepth=" fdepth 0 .r cr
  depth 0<> fdepth 0<> or if s" inference probe stack imbalance" exception throw then
  fb-gpu-live-buffers 0<> if s" leaked GPU buffers" exception throw then
  fb-gpu-live-groups 0<> if s" leaked GPU groups" exception throw then
  ." R003_INFERENCE_OK backend=" backend-name type cr ;

: probe-entry ( -- )
  ['] probe-main catch { status }
  status 0<> if
    fb-loaded? if ['] fb-close catch drop then
    ." R003_INFERENCE_ERROR=" status 0 .r ."  " status error$ type cr
    ." R003_GPU_LIVE_BUFFERS=" fb-gpu-live-buffers 0 .r cr
    ." R003_GPU_LIVE_GROUPS=" fb-gpu-live-groups 0 .r cr
    1 (bye)
  then ;
probe-entry
bye
