\ R003.D.2 batched Metal prefill failure, abort, mid-batch CPU exception,
\ backend-switching, unload/reload, and fault-injection test.

require ../../../forthbrain.fs
require ../../../tests/test-paths.fs

: check ( flag a u -- ) rot if 2drop else type cr -1 throw then ;

: throw-mid-cpu-mm ( W X Y B M K -- )
  2drop 2drop 2drop
  s" injected mid-batch CPU exception after async GPU commit" exception throw ;

: run-fault-phase ( -- )
  fb-use-metal
  8 fb-set-batch-size
  fb-test-qwen08b$ 512 fb-load
  s" metal-use-grouped" fb-run-word? drop
  s" CPU and GPU have different execution costs. CPU and GPU have different execution costs. "
  1 ['] fb-generate-text catch 0<>
    s" injected fault threw during batched inference" check
  2drop drop
  fb-close
  fb-gpu-live-buffers 0= s" zero live buffers after batched fault" check
  fb-gpu-live-groups 0= s" zero live groups after batched fault" check
  depth 0= s" data stack balanced after batched fault" check
  fdepth 0= s" FP stack balanced after batched fault" check
  ." R003D2_FAIL_STATE_OK phase=" s" FORTHBRAIN_METAL_FAIL" getenv type cr ;

: run-normal-lifecycle ( -- )
  fb-use-metal
  8 fb-set-batch-size
  fb-test-qwen08b$ 512 fb-load
  s" metal-use-grouped" fb-run-word? drop
  0 fb-set-stream
  fb-sampler-greedy
  s" CPU and GPU have different execution costs. CPU and GPU have different execution costs. "
  2 fb-generate-text drop
  fb-last-effective-batch 8 = s" effective batch is 8" check
  fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" fallback is none" check
  fb-gpu-gemm-calls 186 = s" 2 chunks * 93 Q8_0 GEMM calls" check
  fb-gpu-token-projections 1674 = s" 18 total forward tokens * 93 projections" check
  fb-gpu-cmd-buffers 272 = s" 4 forward calls * 68 grouped cmds" check

  \ 1. Mid-batch CPU exception AFTER async GPU commit in q35r-block-batch (blk.0 attn_qkv committed -> attn_gate F16 throws)
  s" action-of op-matmul-f16" evaluate { orig-f16 }
  ['] throw-mid-cpu-mm s" is op-matmul-f16" evaluate
  s" q35m-reset" evaluate
  s" 4 q35m-ensure-batch" evaluate
  s" q35b-xa q35b-xb 0 4 0" evaluate
  s" q35r-block-batch" find-name name>interpret catch 0<>
    s" mid-batch recurrent CPU exception propagated" check
  2drop 2drop drop
  s" q35r-valid?" evaluate 0= s" q35r-valid? invalidated after mid-batch recurrent exception" check
  fb-gpu-live-groups 0= s" zero live groups after mid-batch recurrent exception" check

  \ 2. Mid-batch CPU exception AFTER async GPU commit in q35-block-batch (blk.3 attn_v committed -> attn_q F16 throws)
  s" q35m-reset" evaluate
  s" 4 q35m-ensure-batch" evaluate
  s" q35b-xa q35b-xb 0 4 3" evaluate
  s" q35-block-batch" find-name name>interpret catch 0<>
    s" mid-batch full-attn CPU exception propagated" check
  2drop 2drop drop
  orig-f16 s" is op-matmul-f16" evaluate
  s" q35-kv-valid?" evaluate 0= s" q35-kv-valid? invalidated after mid-batch full-attn exception" check
  fb-gpu-live-groups 0= s" zero live groups after mid-batch full-attn exception" check

  \ Recovery after reset works cleanly and produces identical tokens
  fb-reset
  s" CPU and GPU have different execution costs. CPU and GPU have different execution costs. "
  2 fb-generate-text drop
  0 fb-last-token-id 16 = 1 fb-last-token-id 13 = and s" recovered tokens match reference" check

  \ 3. Unload / reload lifecycle
  fb-close
  fb-gpu-live-groups 0= s" fb-close drained all groups" check
  fb-gpu-live-buffers 0= s" fb-close freed all buffers" check
  fb-use-metal
  8 fb-set-batch-size
  fb-test-qwen08b$ 512 fb-load
  0 fb-set-stream
  s" CPU and GPU have different execution costs. CPU and GPU have different execution costs. "
  2 fb-generate-text drop
  fb-last-effective-batch 8 = s" reloaded effective batch is 8" check
  fb-gpu-gemm-calls 186 = s" reloaded gemm_calls exact" check

  \ 4. Backend switching resets grouping hooks AND Metal profile cleanly
  s" kernel-contract-profile" find-name name>interpret execute @
  s" TIER-METAL-FUSED2-EXP" evaluate =
    s" Metal profile active while Metal selected" check
  fb-use-native
  s" action-of op-proj-group-begin" evaluate ['] noop = s" native resets group hook" check
  s" kernel-contract-profile" find-name name>interpret execute @ 0=
    s" native clears Metal profile" check
  \ Verify native CPU batched prefill still works cleanly!
  s" CPU and GPU have different execution costs. CPU and GPU have different execution costs. "
  2 fb-generate-text drop
  fb-last-effective-batch 8 = s" native CPU batched prefill works after switch" check
  fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" native CPU fallback is none" check
  fb-use-portable
  s" action-of op-proj-group-begin" evaluate ['] noop = s" portable resets group hook" check
  s" kernel-contract-profile" find-name name>interpret execute @ 0=
    s" portable clears Metal profile" check
  fb-use-metal
  s" kernel-contract-profile" find-name name>interpret execute @
  s" TIER-METAL-FUSED2-EXP" evaluate =
    s" switching back to Metal restores Metal profile" check
  s" action-of op-proj-group-begin" evaluate ['] noop <> s" switching back restores group hook" check
  fb-close
  s" kernel-contract-profile" find-name name>interpret execute @ 0=
    s" fb-close clears Metal profile" check
  fb-gpu-live-groups 0= s" zero live groups after switch tests" check
  fb-gpu-live-buffers 0= s" zero live buffers after switch tests" check
  depth 0= s" data stack balanced" check
  fdepth 0= s" FP stack balanced" check
  ." R003D2_LIFECYCLE_OK" cr ;

: run-all ( -- )
  s" FORTHBRAIN_METAL_FAIL" getenv nip 0> if
    run-fault-phase
  else
    run-normal-lifecycle
  then ;

run-all bye