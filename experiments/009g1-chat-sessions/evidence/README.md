# Evidence index

- `chat-session-fixture.log` — raw Forth fixture output (cases, flags).
- `chat-session-tests.log` — `tests.test_chat_sessions_009g1` run.
- `regression-tests.log` — accepted existing regression set plus the new suite.
- `full-discover.log` — optional full `unittest discover` run. Five failures are
  pre-existing at the starting commit in older Experiment 004/006/007 tests that
  reference removed words; see the baseline logs.
- `baseline-test_gguf_loader-test04.log` — same failure at the starting commit
  (clean worktree), showing `pool-busy` is undefined there.
- `baseline-test_interactive_gemv.log` — same three failures at the starting
  commit (clean worktree), showing `matvec-info` and related words are undefined.
- `baseline-test_transformer_block.log` — same failure at the starting commit
  (clean worktree), showing `matvec-parallel-on` is undefined there.

The authoritative structured results are the JSON files one directory up.
