# Numerical profiles and backends

`/profile` reports the selected Qwen numerical profile, the active hardware
backend, and the configured worker count. `/ops` lists the live bindings,
which can also be replaced from the Forth REPL.

- **`/profile precision`** restores the ordinary Qwen defaults, including
  F32 activations for BF16 weights and the usual RMSNorm. It reapplies the
  configured backend. Use `/native` for the existing Apple ARM64/NEON
  performance configuration or `/portable` for portable Forth. The
  measured chat used native execution with one worker and no pool.
- **`/profile reference`** calls R001's `q35m-use-reference-compatible`.
  This binding set requires the portable backend and is substantially slower
  for interactive 27B use. `/native` is rejected while `reference` is selected;
  switch to `precision` before enabling native execution.

Applying a profile resets committed KV entries, recurrent/convolution state,
and the pending decode token. The CLI retains chat messages and replays their
serialization on the next turn. Unloading releases state; newly loaded Qwen
Brains start in `precision`.

The [R001.M contract](../r001m-research-integration/numerical-profile-contract.md)
defines the validated arithmetic and its limits. Backend selection can change
the numerical operation implementations. The historical reference evidence
covers representative blocks and the recorded complete-model position-zero
workload. It does not establish arbitrary multi-token agreement.
