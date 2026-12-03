# Investigation log — 009I.1

All times UTC unless noted. Failed attempts are retained because they changed
the implementation or the acceptance evidence.

## 1. Repository and identity

- `HEAD` was `73cab21278a74be298352cb11341a62da6452f4a`, the expected starting
  commit; `git status --porcelain` was empty.
- Read `AGENTS.md`, the 009HR.3 readiness decision and next-experiment plan,
  and the actual 009C/009D/009HR inventories.
- Recomputed both model SHA-256 values:
  - target `af36ecb6...990377`, 31,457,991,680 bytes — match;
  - 0.8B `167183ae...62805`, 1,186,443,520 bytes — match.
- Pinned llama.cpp checkout was at `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`
  with only untracked build/example files.

## 2. Independent profile extraction

Wrote `tools/extract_target_profile.py`, a second GGUF reader that records KV
array offsets so individual tokenizer elements can be read without loading the
248,320-token vocab or 247,587 merges.

First run failed with `KeyError: 18`: the string-array walk rewound the file to
the start of the array instead of advancing past it. Corrected the walk; the
second run produced `target-model-profile.json` and `tensor-inventory.json`.

Key reconciliation: file 31,457,991,680 B; tensor payload 31,446,994,944 B;
header/alignment 10,996,736 B; `data_offset + aligned payload = file bytes`.
The old "26.29 GB" is decimal GB of all Q8_0 tensors; the "32 GiB" KV figure is
binary and applies to the advertised 262,144 context.

## 3. Q8_0 embedding

Added Q8_0 to the embeddable-type predicate, checked rank-2 shape and exact
`rows * row_bytes` extent, and decoded rows with the existing
`dequant-q8_0-row` primitive through a new `q35m-decode-row` dispatch.

Forth probe failures and corrections:

- `q35m-embedding` with an uninitialised `| src` local and `to src` produced an
  invalid local store in this Gforth build. Rewrote the word to keep `src dst`
  on the stack and dispatch directly.
- `emb-path` used `nu plen +!` on a local value; `+!` needs an address. Changed
  to `plen @ nu + plen !`, then found the same class of error in
  `plen @ 4 +!` and changed it to `plen @ 4 + plen !`.
- The row-offset print used `q35m-row-bytes @` even though `q35m-row-bytes` is
  a word, not a variable; removed the `@`.
- The invalid-ID list originally included `0` (a valid token); changed it to
  `-1`.

Final result: 11 actual rows bit-identical to independent Python Q8_0 decode;
synthetic two-block row with zero/negative/positive lanes bit-identical;
invalid IDs raise.

## 4. Text trunk vs MTP

The existing code used raw `block_count` everywhere, so `65 % 4 != 0` rejected
the target and would have executed the MTP block.

Added `q35-n-layer-all`, `q35-n-nextn`, optional `nextn_predict_layers`, and
`q35-n-layer = all - nextn`. Added `q35-check-mtp-block` (dense full-attention
form plus `nextn.eh_proj/enorm/hnorm/shared_head_norm`) and
`q35-check-nextn-placement` (NextN tensors must be trailing and declared).
Execution guards now reject any block `>= trunk`.

Forth errors during this step:

- The MTP loop was written with `?do` arguments reversed (`start limit` instead
  of `limit start`), so it tried `blk.65`. Corrected to
  `q35-n-layer-all @ q35-n-layer @ ?do`.
- `q35-tid`'s refactor lost the tensor name on the error path and printed
  `blk.0.`. Preserved the composed name in locals.
- `q35m-count-prefix` used `1 n +!` on a local; changed to `n 1+ to n`.

Result: trunk 64, MTP 1, 16 full-attention trunk layers, 48 recurrent, 15 MTP
tensors; direct calls to block 64 raise.

## 5. Untied BF16 projection

Added `q35m-logits-bytes`, rank-2 checks for `output.weight`, and an exact
target profile predicate/validator. The isolated probe runs only final RMSNorm
plus the full 248,320-row BF16 projection.

The first comparison used the **pre-norm** activation in the Python reference
and showed max abs 8.48. This was a test error, not an implementation error:
`q35m-logits` projects `q35m-x` after `q35m-final-norm`. Recomputing the
reference from the normed vector gave bit-identical norm and logits
(`max_abs = 0.0`), top-1 98709 and an identical top-5 set.

## 6. Memory accounting

Added `q35-scratch-bytes`, `q35r-scratch-bytes`, `q35m-alloc-bytes`,
`q35m-block-scratch-bytes` and `q35m-recurrent-scratch-bytes`. The historical
`q35m-mem-bytes` value is retained for 009G.2 compatibility.

First accounting run over-counted by `4 * context`: attention scores were
included in both `q35-kv-mem-bytes` and `q35-scratch-bytes`. Removed scores
from the block-scratch accessor. Actual and calculated totals now agree exactly:

- 128 tokens: 174,849,600 B actual and calculated;
- 512 tokens: 225,188,928 B actual and calculated;
- 32,768 tokens: 4,453,692,480 B calculated (4.148 GiB);
- advertised 262,144: 34,523,051,072 B calculated (32.152 GiB), not allocated.

Injected-failure probe errors:

- `catch` leaves the xt argument on the stack on failure, so the first version
  leaked one item per attempt (`DEPTH` 1,2,3...). Added the conditional
  `dup if swap drop then` cleanup.
- A success case (`FAIL_AT=50`) left the injection counter positive and made
  the retry fail; removed the beyond-total attempts. Ten injected points now
  all clean up and retry successfully.

## 7. Recurrent mapping

The pinned source uses `iv1 % neq1` for key heads. A target-geometry synthetic
step (`48:16:128`, non-zero state) is bit-identical to an independent sequential
reference; `h mod 4` differs by 1.574 maximum absolute, so the mapping is
observable.

## 8. Regression

- New suite: 9/9 pass in 7.089 s.
- 0.8B complete model: 12/12 pass in 195.736 s.
- 009HR.1 + 009HR.2 focused: 14/14 pass in 110.508 s.
- Broad discovery: 184 tests in 805.469 s, all pass (175 baseline + 9 new).
- All 672 pre-existing experiment files are byte-identical to the starting
  commit; no mismatches.

## 9. Unresolved

- No 27B transformer layer was executed.
- F03 remains unresolved and is not reinterpreted.
- The advertised 262,144 context is not validated; only 128 and 512 were
  actually allocated.
- Multiworker and non-portable target execution are outside this claim.
