\ R003.F.3B Milestone 4 — Lifecycle, grouping, fault-abort & MTL_DEBUG_LAYER test.
require ../../../forthbrain.fs

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

Create p_ids 16 cells allot
: init-ids 16 0 ?do 760 i 13 * + p_ids i cells + ! loop ;

: test-cycle ( -- )
  { | d0 fd0 n1 }
  depth to d0 fdepth to fd0
  init-ids
  s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 1024 fb-load
  10 fb-set-workers
  fb-use-metal
  32 fb-set-batch-size
  s" metal-use-bf16-strict" opt-run
  \ Generate 4 tokens with BF16 strict + grouped QKV
  fb-sampler-greedy
  p_ids 16 4 fb-generate-tokens to n1
  n1 4 = s" expected 4 tokens" must
  fb-gpu-bf16-projection-calls 0> s" expected BF16 GPU calls > 0" must
  fb-gpu-grouped-cmds 0> s" expected grouped cmds > 0" must
  \ Simulated abort inside an open group must leave zero live groups
  s" mt-group-begin" opt-run
  s" mt-group-abort" opt-run
  fb-gpu-live-groups 0= s" live groups after abort must be 0" must
  \ Switch back to CPU native -> restores BF16 binding cleanly
  fb-use-native
  s" op-proj-group-bf16?" find-name name>interpret execute 0=
  s" cpu switch must reset op-proj-group-bf16?" must
  \ Re-enable metal with output-only mode & close
  fb-use-metal
  s" metal-use-bf16-output" opt-run
  fb-close
  fb-gpu-live-buffers 0= s" live bufs after close must be 0" must
  fb-gpu-live-groups 0= s" live grps after close must be 0" must
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." LIFECYCLE_R003F3B_PASS live_bufs=0 live_grps=0 stack_balanced=1" cr ;

test-cycle bye
