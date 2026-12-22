\ Copy-ready R003.F.4C.3 terminal chat (Qwen3.5-0.8B and Qwen3.8-27B).
\ Build/launcher:
\   make metal-build
\   make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=3 METAL_WORKERS=10 METAL_BATCH=32 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
require unix/libc.fs
require ../../../tools/cli/cli.fs

: metal-chat-env$ ( name-a name-u def-a def-u -- a u )
  { na nu da du }
  na nu getenv dup 0= if 2drop da du then ;

: metal-chat-loop ( -- )
  begin
    cli-prompt
    ['] cli-read-line catch ?dup if
      drop cli-restore-terminal cli-unload bye
    else
      dup 0= if drop else
        cli-line swap ['] cli-dispatch catch ?dup if
          >r 2drop r> cli-style-err ." error: " cli-error cli-style-reset cr
        then
      then
    then
  again ;

: metal-chat-main ( -- )
  cli-init
  0e cli-temp f!
  1 cli-stats !
  s" FORTHBRAIN_CONTEXT" getenv dup 0> if
    0 0 2swap >number nip 0= if
      d>s dup 0> if cli-load-context ! else drop then
    else 2drop then
  else 2drop then
  s" FORTHBRAIN_GEMM" getenv dup 0> if
    s" r002" str= if 1 cli-gemm ! then
  else 2drop then
  s" FORTHBRAIN_ELEM" getenv dup 0> if
    s" native" str= if 1 cli-elem ! then
  else 2drop then
  cli-style-brand ." FORTHBrain Metal chat (R003.F.4C.3 GPU-resident residuals, RMSNorm, layer connections & recurrent DeltaNet)" cli-style-reset cr
  cli-style-muted ." Q8_0 (TIER-METAL-FUSED2-EXP) + strict BF16 (TIER-FUSED2) + exact GPU residual/RMSNorm/layer graph (GRAPH=2 default; GRAPH=3 adds GPU-resident Conv1D/DeltaNet; 1=FFN-only, 0=off)." cli-style-reset cr
  s" FORTHBRAIN_MODEL" s" qwen35-0.8b" metal-chat-env$ cli-load
  fb-loaded? 0= if ." Metal chat could not load the Brain." cr bye then
  ." Backend: Metal (experimental hybrid, model=" fb-model-config$ type
  ." , mode=" fb-gpu-mode$ type
  ." , kernel=" fb-gpu-kernel$ type
  ." , bf16=" fb-gpu-bf16-mode$ type
  ." , graph=" fb-gpu-graph-mode$ type
  ." , weights=" fb-gpu-weight-mode$ type
  ." , batch=" fb-batch-size 0 .r
  ." , context=" fb-context-capacity 0 .r
  ." , reuse=" fb-state-reuse? if ." on" else ." off" then
  ." , serializer=" chat-active-id type ." )" cr
  ." GPU device: " fb-gpu-device$ type cr
  ." Effective graph: " fb-gpu-graph-mode$ type cr
  ." Use /reuse on|off to toggle reuse, /temperature 0.8 for seeded sampling, /quit to exit." cr
  metal-chat-loop ;

metal-chat-main
bye
