\ R003.D.1 grouped inference failure, abort, CPU exception, and unload test.
\ Verifies:
\   1. Group OPEN aborted cleanly without modifying state.
\   2. Group COMMITTED aborted cleanly (drains GPU before releasing).
\   3. Mid-forward CPU exception AFTER async GPU commit (op-matvec-f16 throws on
\      attn_gate after attn_qkv is committed on GPU) aborts/drains GPU,
\      invalidates q35r-valid?, leaves 0 live groups & 0 live buffers.
\   4. Model unload (fb-close) while a group is COMMITTED drains GPU cleanly.
\   5. Backend switching (grouped -> sync -> grouped -> native -> portable)
\      cleanly uninstalls/restores op-proj-group-* hooks.
\   6. Injected Metal faults during full model forward leave 0 live leaks.

require ../../../forthbrain.fs
require ../../../tests/test-paths.fs

: check ( flag a u -- ) rot if 2drop else type cr -1 throw then ;
: qkv-name$ ( -- a u ) s" attn_qkv.weight" ;

: throw-mid-cpu ( W x y M K -- )
  2drop 2drop drop
  s" injected CPU exception after async GPU commit" exception throw ;

: hook-xt ( a u -- xt )
  find-name ?dup 0= if s" missing hook" exception throw then
  name>interpret execute ;

\ Note: action-of works on deferred words; look up dynamically since qwen35 is loaded on fb-load.
: run-fault-phase ( -- )
  fb-use-metal
  fb-test-qwen08b$ 512 fb-load
  s" metal-use-grouped" fb-run-word? drop
  s" Hello" 1 ['] fb-generate-text catch 0<>
    s" injected fault threw during inference" check
  2drop drop
  fb-close
  fb-gpu-live-buffers 0= s" zero live buffers after fault" check
  fb-gpu-live-groups 0= s" zero live groups after fault" check
  depth 0= s" data stack balanced after fault" check
  fdepth 0= s" FP stack balanced after fault" check
  ." R003D1_FAIL_STATE_OK phase=" s" FORTHBRAIN_METAL_FAIL" getenv type cr ;

: run-normal-lifecycle ( -- )
  fb-use-metal
  fb-test-qwen08b$ 512 fb-load
  s" metal-use-grouped" fb-run-word? drop
  0 fb-set-stream
  s" Hi" 1 fb-generate-text drop
  fb-gpu-projection-calls 93 >= s" grouped executed GPU projections" check
  fb-gpu-cmd-buffers fb-gpu-projection-calls < s" grouped reduced cmd buffers" check

  \ 1. Group OPEN abort
  s" op-proj-group-begin" fb-run-word? drop
  s" 0 2 qkv-name$ q35r-rtid q35r-b-xnorm q35r-b-qkv q35-gemv" evaluate
  fb-gpu-live-groups 1 = s" group is OPEN before abort" check
  s" op-proj-group-abort" fb-run-word? drop
  fb-gpu-live-groups 0= s" abort cleared OPEN group" check

  \ 2. Group COMMITTED abort
  s" op-proj-group-begin" fb-run-word? drop
  s" 0 2 qkv-name$ q35r-rtid q35r-b-xnorm q35r-b-qkv q35-gemv" evaluate
  s" op-proj-group-commit" fb-run-word? drop
  fb-gpu-live-groups 1 = s" group is COMMITTED before abort" check
  s" op-proj-group-abort" fb-run-word? drop
  fb-gpu-live-groups 0= s" abort drained COMMITTED group" check

  \ 3. Mid-forward CPU exception AFTER async GPU commit (blk.0 attn_qkv committed -> attn_gate throws)
  s" action-of op-matvec-f16" evaluate { orig-f16 }
  ['] throw-mid-cpu s" is op-matvec-f16" evaluate
  s" q35r-reset" evaluate
  s" q35r-b-xnorm q35r-b-out 0 0" evaluate
  s" q35r-block-token" find-name name>interpret catch 0<>
    s" mid-forward CPU exception propagated" check
  2drop 2drop
  orig-f16 s" is op-matvec-f16" evaluate
  s" q35r-valid?" evaluate 0= s" q35r-valid? invalidated after mid-forward CPU exception" check
  fb-gpu-live-groups 0= s" zero live groups after mid-forward CPU exception" check
  s" q35r-reset" evaluate

  \ 4. Model unload (fb-close) while a group is COMMITTED
  s" op-proj-group-begin" fb-run-word? drop
  s" 0 2 qkv-name$ q35r-rtid q35r-b-xnorm q35r-b-qkv q35-gemv" evaluate
  s" op-proj-group-commit" fb-run-word? drop
  fb-gpu-live-groups 1 = s" group pending before fb-close" check
  fb-close
  fb-gpu-live-groups 0= s" fb-close drained pending group" check
  fb-gpu-live-buffers 0= s" fb-close freed all buffers" check

  \ 5. Backend switching resets grouping hooks cleanly
  fb-use-metal
  fb-test-qwen08b$ 512 fb-load
  s" metal-use-grouped" fb-run-word? drop
  fb-gpu-mode$ s" grouped" str= s" mode is grouped" check
  s" action-of op-proj-group-begin" evaluate ['] noop <> s" grouped installs begin hook" check
  s" metal-use-sync" fb-run-word? drop
  fb-gpu-mode$ s" sync" str= s" mode is sync" check
  s" action-of op-proj-group-begin" evaluate ['] noop = s" sync uses noop begin hook" check
  s" metal-use-grouped" fb-run-word? drop
  fb-gpu-mode$ s" grouped" str= s" switched back to grouped" check
  fb-use-native
  s" action-of op-proj-group-begin" evaluate ['] noop = s" native resets begin hook to noop" check
  fb-use-portable
  s" action-of op-proj-group-begin" evaluate ['] noop = s" portable resets begin hook to noop" check
  fb-close
  fb-gpu-live-groups 0= s" zero live groups after switch tests" check
  fb-gpu-live-buffers 0= s" zero live buffers after switch tests" check
  depth 0= s" data stack balanced" check
  fdepth 0= s" FP stack balanced" check
  ." R003D1_LIFECYCLE_OK" cr ;

: run-all ( -- )
  s" FORTHBRAIN_METAL_FAIL" getenv nip 0> if
    run-fault-phase
  else
    run-normal-lifecycle
  then ;

run-all bye
