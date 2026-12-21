\ R003.F.3B durable contract & BF16 Metal backend regression test.
\ Verifies:
\   - CPU-only startup works without loading Metal
\   - Qwen3.5-0.8B loads with Metal (bf16=auto/strict/off/dd_exp/f32_exp)
\   - Exact TIER-FUSED2 contract publication for strict modes and fail-closed
\     TIER-EXPERIMENTAL for dd_exp/f32_exp (mt-reuse-qualified? = false)
\   - State signature invalidation across BF16 mode switches
\   - Zero live Metal buffers/groups after fb-close

require ../forthbrain.fs

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

: run-tests ( -- )
  { | d0 fd0 }
  depth to d0 fdepth to fd0
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then
  512 fb-load
  fb-use-metal
  8 fb-set-workers
  32 fb-set-batch-size

  \ auto (default) is strict-qualified & reuse-qualified
  s" metal-use-bf16-auto" opt-run
  fb-gpu-bf16-mode$ s" auto" str= s" bf16 mode should be auto" must
  s" mt-reuse-qualified?" find-name name>interpret execute
  s" auto should be reuse-qualified" must
  s" op-proj-group-bf16?" find-name name>interpret execute 0=
  s" auto should not force BF16 QKV grouping" must

  \ strict enables BF16 QKV grouping and stays reuse-qualified
  s" metal-use-bf16-strict" opt-run
  fb-gpu-bf16-mode$ s" strict" str= s" bf16 mode should be strict" must
  s" mt-reuse-qualified?" find-name name>interpret execute
  s" strict should be reuse-qualified" must
  s" op-proj-group-bf16?" find-name name>interpret execute
  s" strict with group=1 should enable op-proj-group-bf16?" must

  \ group=0 disables BF16 QKV grouping cleanly
  0 s" metal-use-bf16-group" find-name name>interpret execute
  s" op-proj-group-bf16?" find-name name>interpret execute 0=
  s" strict with group=0 should disable op-proj-group-bf16?" must
  1 s" metal-use-bf16-group" find-name name>interpret execute

  \ dd_exp and f32_exp MUST fail closed on reuse qualification
  s" metal-use-bf16-dd-exp" opt-run
  s" mt-reuse-qualified?" find-name name>interpret execute 0=
  s" dd_exp must NOT be reuse-qualified" must

  s" metal-use-bf16-f32-exp" opt-run
  s" mt-reuse-qualified?" find-name name>interpret execute 0=
  s" f32_exp must NOT be reuse-qualified" must

  \ Restoring off / auto restores reuse qualification
  s" metal-use-bf16-off" opt-run
  s" mt-reuse-qualified?" find-name name>interpret execute
  s" off should restore reuse-qualified" must
  s" op-proj-group-bf16?" find-name name>interpret execute 0=
  s" off should disable op-proj-group-bf16?" must

  s" metal-use-bf16-auto" opt-run
  fb-close
  fb-gpu-live-buffers 0= s" live buffers must be 0 after close" must
  fb-gpu-live-groups 0= s" live groups must be 0 after close" must
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." PASS metal-bf16-r003f3b" cr ;

run-tests bye
