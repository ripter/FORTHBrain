# Existing Regression Disposition (Experiment 009G.2)

## Five broad-discovery failures from 009G.1

Experiment 009G.1 reported five failures in broad `unittest discover`, all in
historical Experiment 004/005/006 tests:

1. `test_gguf_loader.TestGgufLoader.test_04_...`
2. `test_interactive_gemv.TestInteractiveGemv.test_01_...`
3. `test_interactive_gemv.TestInteractiveGemv.test_02_...`
4. `test_interactive_gemv.TestInteractiveGemv.test_03_...`
5. `test_transformer_block.TestTransformerBlock.test_03_...`

## Bounded investigation

The failures were not numerical mismatches. The active tests generated Forth
sessions that called optional runtime words:

- `pool-busy` from `src/parallel-gemv-q4_0-q8_0.fs`;
- `matvec-parallel-on` / `matvec-parallel-off`;
- `matvec-info`.

Those words live in `src/interactive-parallel.fs`, the optional worker-pool
integration, deliberately separate from the portable core after the 009A/009A.1
modular backend split. The test setup still assumed the words were ambient in
`src/brain.fs` or `src/interactive-gemv.fs`. `examples/repl-demo.fs` had the same
stale assumption.

This is an obsolete test-setup assumption, not an execution defect.

## Fix

Commit `aed35fa` explicitly loads the optional module where those interfaces are
used:

- `tests/test_gguf_loader.py`: `include src/interactive-parallel.fs` in the
  real-tensor session;
- `tests/test_interactive_gemv.py`: include it in the continuous session and the
  quiescent-boundary guard session;
- `tests/test_transformer_block.py`: include it in the 1T/4T comparison session;
- `examples/repl-demo.fs`: `require ../src/interactive-parallel.fs`.

No assertion, numerical tolerance, or candidate criterion was changed. The
portable core still has no mandatory native/parallel dependency; only those
active tests/examples opt into the optional module, with `FORTHBRAIN_LIBDIR=build`
already required by the tests.

## Verification

Before the fix, the five failures reproduced at the 009G.2 starting commit in a
clean detached worktree. After the fix:

```text
Ran 5 tests in 1.659s
OK
```

The final selected suite passed **124/124** in 600.3 s and broad discovery passed
**135/135** in 643.2 s; there are no remaining pre-existing failures. Logs are in
`evidence/regression-tests.log` and `evidence/full-discover.log`. No historical
archive file was modified.
