# Investigation log — Experiment 009HR.1

Starting commit: `c14e0469e19b8b86c3fc4c35f597ef056a38e5f5`.
Housekeeping commit: `e0320631ecdd6a2bfd6f1ceeedf15abbc2b5b8a8`.

## 1. Repository housekeeping

- Verified `HEAD` and a clean working tree at the expected starting commit.
- Added the Claude/Anthropic prohibition to `AGENTS.md`, created `CLAUDE.md`,
  and added project-level `Read`/`Edit`/`Write`/`Bash` denials in
  `.claude/settings.json`.
- Validated the JSON with `python3 -m json.tool`; no Anthropic model was invoked.
- Committed separately as `e032063`.

## 2. Reproducing the review findings

The review archive's `evidence/state.fs` was run from the repository root with
`FORTHBRAIN_PORTABLE_CORE=1`. It reproduced the archived observations exactly:

```
length_after_error=2
pending_after_error=11
valid_after_error=-1
history_after_retry=9419 11 11
length_after_component_reset=3
recurrent_length=0
valid_after_component_reset=-1
length_after_failed_rebuild=0
valid_after_failed_rebuild=0
realloc_ready=-1
realloc_embedding_present=0
realloc_norm_present=0
```

The native DeltaNet probe reproduced the scalar-tail failure at widths 1, 3, 5
and 7 (`evidence/delta.log` in the review archive).

## 3. Root causes and corrections

### F01 — continuation duplicated a token after a projection failure

`q35m-step` ran the text trunk (which committed the token) and then the vocabulary
projection. A projection exception left the token in the committed history and in
the KV/recurrent state, while `cgen-pending-tok` still held it. Retrying fed it a
second time.

Correction: `q35m-step` now records the committed length before the step. On a
projection failure it restores the logical length/position boundary, invalidates
all numerical validity flags, and rethrows. `q35m-prefill` received the same
all-or-nothing treatment. The pending token and committed history are therefore
consistent, and a direct retry is rejected until `fb-rebuild` reconstructs the
state.

Regression: `tests/qwen-remediation-009hr1.fs` (`F01_*` lines) and
`tests/test_009hr1_remediation.py::test_01_public_state_transactions`.

### F02 — failed rebuild discarded committed history

`q35m-rebuild` copied the history, called `q35m-reset` (which set the length to
zero), and replayed. On failure it freed the copy and rethrew, leaving the live
length at the partial replay position (observed as 0).

Correction: `q35m-rebuild` restores the copied committed IDs, length and position
base after a failed replay, invalidates the numerical state, and rethrows the
original exception. A later retry replays the same history successfully.

Regression: `F02_*` lines in the same driver; the driver checks the failed-rebuild
history, exception `-888`, retained length 3, successful retry, and that the
continued history matches a fault-free reference.

### F05 — component reset left whole-model validity true

`q35r-reset` set `q35r-valid` true with `q35r-len=0`, while `q35m-len` remained 3.
`q35m-valid?` checked only the subordinate validity flags.

Correction: `q35m-valid?` now also requires
`q35m-len == q35-kv-len == q35r-len` and the recurrent last-position consistency.
The reset case now reports false and continuation is rejected. `fb-rebuild`
restores a consistent state.

Regression: `F05_*` lines.

### F06 — reallocation reported ready with absent model pointers

`q35m-free` cleared `q35m-tok-data` and `q35m-norm-data`, but `q35m-alloc-inner`
did not re-bind them. `q35m-ready?` therefore reported true with null pointers.

Correction: store the output-normalization tensor ID, add `q35m-bind-data`, call it
from both `q35m-init` and `q35m-alloc-inner`, and require both pointers in
`q35m-ready?`.

Regression: `F06_*` lines.

### F04 — native DeltaNet scalar tail

The scalar tail used `fmadd d16, d16, d17, d26`, which computes
`row * k + delta`. The vector path and portable reference compute
`row + delta * k`. The corrected instruction is
`fmadd d16, d26, d17, d16`.

Regression: analytic widths 1, 2, 3, 5, 6, 7, 9, 13, 17, 31, 33, 127 and 129
(every state entry must be 6), plus three-step independent references at
`(nv,nk,sk)` = `(1,1,1)`, `(2,1,3)`, `(3,1,5)`, `(2,2,7)`, `(3,2,6)` and
`(5,3,13)` in `tests/test_009hr1_remediation.py`.

### Convolution ABI — caller-saved register across `exp`

The convolution routine kept the history cursor in `x11`, a caller-saved register,
across `bl _exp`. The corrected routine reconstructs the cursor from the preserved
history base `x21` and tap count `x27` immediately after the call:
`add x11, x21, x27, lsl #2`.

Regression: convolution shapes with kernels 1, 2, 3, 4, 5, 8 and
`conv_dim` 1, 3, 5, 7, 13, 17, 31, 33 against an independent Python binary64
reference, plus a generated-assembly guard that checks the post-`exp`
reconstruction and the `d8` save/restore.

### Exception propagation

Two independent defects were found and corrected:

1. `q35r-block-token` caught the block exception, then executed
   `2drop 2drop` with the exception code on top of the four restored arguments.
   That discarded the code and rethrew a restored argument. The code is now moved
   to the return stack, the arguments are dropped, and the original code is
   rethrown. `q35-block-token` received the same preservation.
2. Gforth 1.0.2 corrupts the caught value when a word with a large locals frame
   throws through a catch. The recurrent block had 14 timing locals and the full
   attention block had 17. Both now reuse a single timing local, and inline
   diagnostics were moved into helper words (`q35r-require-linear`,
   `q35-require-full`, `q35-require-positions`).

Regression: `tests/qwen-exception-009hr1.fs` checks the original codes (`-888`
and `-777`), stack depth 0, invalid state and unchanged length for both the
recurrent and full-attention paths.

### Q8 activation-scratch sizing

`q35r-b-q8-len` was `max(d_model, conv_dim)/32*34`. The recurrent FFN's
`ffn_down` gemv quantizes an activation of length `d_ff`, so the 27B allocation
(10,240 vs 17,408) was too small by 7,616 bytes. The full-attention block already
used `max(d_model, d_ff)`; the recurrent path now uses
`max(d_model, d_ff, conv_dim, value_dim)` through the shared, validated
`q35-q8-scratch-bytes` helper.

Regression: `tests/qwen-scratch-009hr1.fs` checks 0.8B, 27B, `d_ff > conv_dim`,
`conv_dim > d_ff`, non-multiple-of-32 rounding, and rejection of zero/negative
dimensions.

### Convolution tensor-type validation

`ssm_conv1d.weight` was validated with the general weight-type predicate, which
allows F16/BF16/Q8_0, but the convolution consumer reads it as F32. A new mode 2
requires F32 storage and the expected two-dimensional shape.

Regression: `q35r-init` now rejects a non-F32 convolution weight; the existing
0.8B model initialization exercises the accepted path. No synthetic malformed
GGUF was created.

### F07 — failed architecture lookup overwrote the selected ID

`arch-load-package` copied the requested ID into `arch-sel-buf` before the lookup,
so a failed lookup changed `arch-selected-id` while leaving `arch-sel-set` true.
The copy was removed; the selected buffer is written only by a successful
`arch-load-index`.

Regression: the existing architecture fixture tests pass; the corrected behavior
is covered by inspection of `arch-load-package` and the fixture selection path.

### F08 — legacy archive assertion treated later archives as modifications

`test_08_previous_archives_unchanged` in the 009H and 009H.1 tests compared the
working tree against an older start commit without filtering additions. Later
experiment directories therefore appeared as "modified historical archives".

Correction: both tests now use `git diff --diff-filter=MDR`, so additions are
allowed while modifications, deletions and renames of protected files still fail.
An independent byte check (`tools/archive-integrity.py`) verified 610 historical
files and all 30 stored 009H.1 hashes with zero mismatches.

### Public accessor bounds

`fb-last-token-id` read `cgen-out-ids` without checking the index. It now rejects
negative and `>= count` indices.

Regression: `ACCESSOR_*` lines in the state driver.

### Tokenizer metadata extent validation

`tok-init` read the token and merge string arrays and the token-type array without
validating array element types, the token-type length, or string extents against
the mapped file. Added:

- `tokenizer.ggml.tokens` must be a non-empty string array;
- `tokenizer.ggml.merges` must be a string array;
- `tokenizer.ggml.token_type` must be an int32 array of length `vocab`;
- each token/merge string must lie inside the mapped region;
- BOS/EOS/unknown/padding IDs must be absent (`-1`) or inside the vocabulary.

Regression: `tests/qwen-tokenizer-extent-009hr1.fs` exercises the map-extent
predicate with valid, before-map, past-end and overflow lengths and the token-ID
bounds predicate with `99`, `100` and `-1` against a synthetic vocab size of 100.

### Partial allocation cleanup

`q35-alloc` and `q35r-alloc` now wrap their allocation bodies; a partial failure
calls the corresponding free routine before rethrowing. `q35m-alloc` already had
this behavior and continues to free both subordinate allocations.

## 4. Deferred work

- **F03 numerical parity**: the saved 19-position captures still breach the
  absolute-error and cosine checks. This assignment did not attempt to eliminate
  the extended Qwen/llama.cpp numerical differences; the checks remain intact.
- **F09 SiLU hook coverage**: the installed `op-silu-mul` observer still records
  zero calls in the sampled generation path. This is an instrumentation-coverage
  question, not a demonstrated numerical defect.
- **Worker error cleanup**: the persistent worker pool's kernel exception path is
  not transactionally unwound. Fixing it requires a pool-wide error protocol and
  is deferred to a separate experiment.
- **Hook parameter tracking**: a mutable parameter read by an installed hook
  without replacing the hook is not observable. Callers must rebuild explicitly.
- **Full 27B execution**: the configuration guard remains enabled; no 27B model
  pass was executed.
