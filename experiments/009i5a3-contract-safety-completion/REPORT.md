# 009I.5A.3 — Complete Step 1 contract safety

Step 1 met all 27 applicable requirements. Six requirements are deferred.
The final broad regression passed all 280 tests with zero failures, errors,
or skips.

The four outstanding contract checks were corrected. The production gate
rejects a mixed FUSED2/rowloop configuration before batched execution, the
actual worker slices are checked on both GEMV and GEMM paths, and all
missing-token diagnostics identify the first failing family and field.

## Production evidence

- The independent before reproduction used effective batch 8 and called the
  incompatible Q8_0 raw GEMM 186 times, changing the complete logits. The
  after reproduction selected `1/custom-op`, made zero mismatched calls,
  and matched the full sequential output. A qualified equivalent kept
  batch 8 with byte-identical logits. A legitimately different rowloop pair
  needs the existing explicit profile and matches its own sequential
  replay.
- B2 covers all nine combinations of family and missing token. C1 and C2
  cover real worker dispatch, including B=1 GEMV, correctly ordered range
  fields, parity without alignment, empty slices, a custom partitioner,
  and preserved canaries. C3, C4 and D4 remain enforced.
- A qualified raw-only swap rejected pending continuation, reused zero
  tokens, invoked the new raw binding and matched a separate fresh process.
  The original incompatible raw perturbation now falls back and never
  runs. The separately qualified rowloop-profile transition also replayed
  exactly under its changed numerical configuration. The rowloop and
  FUSED2 profiles differed at 705,310 byte positions in the same full-logit
  vector. Compatible prefixes still reuse eight tokens on extension and
  sixteen on an exact replay.

## Validation

The [acceptance table](acceptance-test-dispositions.md) covers all 33 IDs.
[Full-logit comparisons](numerical-parity-results.json) cover native
Qwen3.5-0.8B and Qwen3.8-27B at batch 8, both prompts, a real forced 27B
decode step, and portable-only 0.8B. Serial portable 0.8B supplies an
independent numerical reference: portable batch 8 and serial batch 1
were byte-identical across the complete prefill and decode outputs.
SmolLM2's sequential fallback, intervention and worker-exception
controls passed.

The first broad launch was stopped during stabilization after a model-free
independent-load check exposed separate dictionary identities caused by
relative versus absolute dependency paths. Native package loading now
reuses existing portable definitions and does not replace the active
record. The preliminary output is preserved. The [final broad
results](regression-results.json) and [bounded model-level
timing](performance-sanity.json) supply the readiness evidence.

With the same 0.8B model, effective batch 8 and eight native workers, warm
median end-to-end time moved from 177.81 ms to 180.15 ms (+1.31%). Prefill
was +1.47% and decode +0.54%. The ABBA run used identical native library
bytes and seven committed decode steps per trial; this is a bounded check.

The corrected worker fixture passed its focused checks and the broad run.
The historical intermittent worker mismatch and wider-module native SIGILL
risk documented in
[009I.5A.2](../009i5a2-remediation-verification/worker-stability-assessment.md)
remain unresolved. No R002 experimental kernels were bound into production.

## Workspace

- Start: `88b20f33f2fa65d8780525b34970f82ec92d4d1f` on `main` at
  2026-12-07 12:53:51 UTC. The final timing run completed at 13:44:10 UTC.
- OpenAI GPT-6.2 Sol (`openai/gpt-6.2-sol`), eligible under `AGENTS.md`.
  No Claude/Anthropic models, subagents, or local advisors.
- The R002 worktree at `0fc033800f7dcf74cbbf6a8e943dd3211779e384` remained
  read-only. The tooling checks used copies in an isolated source snapshot.
- [Archive integrity](archive-integrity.json) verifies the historical files
  and both unchanged untracked recovery drafts. The detached comparison
  source was a scratch archive snapshot; no additional Git worktree was
  created.
- `main` remains active. The isolated source snapshots, runtime caches,
  and duplicate captures are disposable; the unique evidence is archived
  with this report.
- See [reproduction instructions](probes/README.md) and
  [Step 1 readiness](r002-integration-readiness.md).
