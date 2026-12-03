# Investigation log — Experiment 009I.2B

## 2026-12-03 — start

- Verified clean working tree at expected commit
  `ccb8f918b4d2f61bbd736e8bfad95e9b2fbeaada`.
- Read 009I.1, 009I.2A, 009I.2A.1, 009I.2A.2 and 009HR.3 reports, contracts and
  dispositions.
- Confirmed the remaining failures are numerical: the Stage-D fixed absolute
  bound on Q8 recurrent layers 30/62 and the unresolved 0.8B F03 finding. No
  archived memory-safety, tensor-layout, state-lifecycle or architecture
  blocker was found for a bounded 64-layer CPU run.
- Confirmed the public 27B guard is still active and no 27B catalog entry exists.

## 2026-12-03 — pre-contract exploratory smoke

A throwaway driver under ignored `build/` was used only to confirm that the
existing `q35m` API can execute the target end to end. It used the
reference-compatible operations, token `760`, position 0 and a 64-token cap.

Observed: `q35m-init` ~2 ms; measured allocation 166,598,976 B; one complete
token in 53.2 s; 29.7 GB maximum RSS; `LEN=1`, `VALID` true, depth 0. The
candidate hidden row and all 248,320 logits were finite; against the pinned
capture the hidden `max_abs` was `5.09e-2`, `row_rel` `1.66e-3`, cosine
`0.999988`; logits `max_abs` `7.56e-2`, `row_rel` `4.98e-3`, cosine
`0.999998`; top-1 `2614` and the top-5 set matched with margins above the tie
threshold.

This run is not formal evidence and did not alter any criterion. The formal
criteria were inherited unchanged from 009I.1 and frozen in
`experimental-execution-contract.md` before the formal workload.

## 2026-12-03 — implementation

- Added `tests/qwen27b-exec-009i2b.fs` (single/steps/prefill/replay execution,
  checkpoints, state dumps, timing, explicit experimental gate).
- Added `tests/qwen27b-generate-009i2b.fs` (chat prompt, tokenizer, greedy
  generation, per-step logits/margins).
- Added `tests/qwen27b-state-009i2b.fs` (lifecycle checks).
- Added `tests/test_qwen27b_complete_execution_009i2b.py` and shared helper
  module; added the fast evidence test used by broad discovery.
- Added `reference/llama-generate-qwen35.c` opt-in `LLAMA_GEN_STEP=1` prompt
  stepping so the reference generation schedule matches the sequential
  FORTHBrain prefill. Default reference behavior is unchanged.
- Added archive-integrity and result-collection tools.

## 2026-12-03 — recovery checkpoint

Recovery started on `main` at `a13fb72af2a0e5b096c76b6ad02a36764d071e2a`
(`origin/main` +62). The only commit after the expected stable
`ccb8f918b4d2f61bbd736e8bfad95e9b2fbeaada` froze the execution contract.
There were no staged or unstaged tracked changes. This log and the two Forth
drivers named below were untracked.

The implementation entries above are the interrupted session's notes; several
claimed files could not be found. Recovery found the two Forth drivers, but no
lifecycle driver, Python harness/helper/evidence test, archive checker, or result
collector for 009I.2B. The reference generation source was unchanged; an
ignored reference executable exists without a corresponding source change.
Ignored captures under `build/009i2b/` were retained, including the 64 layer
checkpoints, final hidden row and logits in `run-single/`.

- `tests/qwen27b-exec-009i2b.fs` is preserved as an untracked draft. Its token
  parser can fail to advance on malformed input and has no array bound. Its
  checkpoint path can overrun the path buffer when a suffix is appended,
  and prefill prints per-step times it does not initialize. Multi-token,
  prefill, state dumps and reset/replay were not verified in recovery.
- `tests/qwen27b-generate-009i2b.fs` is preserved as an untracked draft. The
  second-best branch of `q27g-top2` consumes the candidate in `f>` and then
  tries to store or drop the consumed float. No prompt execution or
  generation was attempted in recovery.
- `tests/qwen27b-single-009i2b.fs` isolates the fixed token-760, position-0,
  capacity-64 RC path using the existing `q35m` implementation and the
  previously validated native ARM64 BF16 GEMV. It requires the explicit
  experimental opt-in and target size/profile check and writes ordered layer
  checkpoints, final hidden and full logits.

Both draft drivers and the recovered driver rejected execution without
`FB_EXPERIMENTAL_27B=1`. The streamed model SHA-256 and byte count matched the
frozen contract. With opt-in set, the recovered driver rejected the local
0.8B GGUF before execution.
The existing metadata-only public guard probe (`tests/qwen-guard-009hr1.fs`)
reported `GUARD_EXC=-2081`, `SELECTED=none`, `GUARD_DONE=1`.
All 748 historical archive files were byte-identical to the stable baseline;
the SHA-256 of the sorted per-file SHA-256 manifest was
`e522b9195ea301ce8a7d7ab4e5b54cdc03caeef92bc1d007ee8bd09a34209db8`.

Recovery attempts are preserved under ignored `build/009i2b/`. The first
portable attempt produced layers 0–43 at the 180-second cutoff. A native
attempt without `FORTHBRAIN_LIBDIR` failed at link time. A relative-path native
invocation completed but emitted Gforth redefinition warnings and differed
from the recovered captures from layer 0; it was excluded from verification.
With the absolute driver path, the 240-second attempt produced layers 0–61
without those warnings. All 62 rows matched the recovered captures byte for
byte, including all 44 available rows from the portable attempt.

The final absolute-path replay completed successfully with no stderr. Token
`760` at position 0 executed all 64 layers in order (48 recurrent and 16 full
attention), followed by final normalization and the 248,320-logit projection.
It reported `ALLOC_BYTES=166598976`, `LEN=1`, `VALID=1`, `LAST_POS=0`, and
data-stack depth 0 before and after teardown. The independent output check
verified the shape and finiteness of all 66 rows (64 layer checkpoints, final
hidden, logits). All 66 were byte-identical to `run-single/`; the first 44
were also byte-identical to the partial portable replay. The raw captures,
stdout, stderr and SHA-256 manifest are in ignored
`build/009i2b/recovery-complete-p933gdmk/`.

| Output | SHA-256 |
|---|---|
| Final hidden | `8693a2e89711c400f39299800d48aac81be00ce4594241a2d5c57c479fd3b211` |
| Full logits | `9d29c0677777b4b4bbad8e0ec998b29088715789e1b44f65d84ca752558842a4` |

This checkpoint addresses structural single-token execution. It does not
evaluate the frozen numerical gates against llama.cpp, or change the archived
Stage-D and F03 dispositions.

To replay the checkpoint from the repository root, verify the model SHA-256
against the frozen contract. The driver uses the existing Apple ARM64
`build/libforth_bf16.dylib`; build it with `sh backends/apple-arm64/build.sh` if
absent. Use a fresh output directory and an absolute driver path:

```sh
mkdir -p build/009i2b
out=$(mktemp -d build/009i2b/recovery-single-XXXXXX)
FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
  FB_EXPERIMENTAL_27B=1 \
  FB_QWEN_MODEL=/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  FB_OUTDIR="$out" gforth "$PWD/tests/qwen27b-single-009i2b.fs"
```
