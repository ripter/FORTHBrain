# Investigation log

## 1. Baseline and review mapping

- Verified HEAD `a352cfc12086337b237591f63db38dcdf71bb469` and a clean working tree.
- Read the review archive's `findings.md`, `REPORT.md`, `claim-verification-matrix.md` and `evidence-index.md`, plus the 009F/009G.2/009G.3/009H/009H.1 reports and saved results.
- Mapped the assignment's seven validation defects to actual active files:
  - convolution stride: `tests/test_qwen_ssm_009h1.py::test_05`, archived `compare-layers-009h1.py`;
  - final history: `tests/test_qwen_recurrent_009f.py::test_04`, 009H.1 multi-token test;
  - layer-4 predecessor: 009H.1 `test_05` and archived compare helper;
  - float-as-bit claim: 009F `test_05`;
  - final-position-only complete model: 009H.1 `test_06` and archived `check-complete-009h1.py`;
  - conv oracle rounding: 009H.1 `test_04`;
  - A/B/C/D labels: 009H.1 `test_06` and archived verifier.

## 2. Corrected independent references

- Wrote `tools/oracle_009hr2.py` with explicit binary64 convolution accumulation, SiLU from the binary64 accumulator, single F32 store, DeltaNet decay/prediction/correction/output order, per-store F32 rounding, f16-stored Q8_0 scale, and `h % n_k` head mapping.
- Wrote `tools/synthetic-dump-009hr2.fs` to drive the portable Forth kernels from Python-generated inputs.
- Initial driver attempts failed because read calls omitted their destination pointers and because zero-length `kernel=1` history allocations were not made valid. Both were tooling defects, corrected before collecting evidence.
- Result: 8 convolution cases and 5 DeltaNet cases match the corrected oracle exactly (`max_abs 0.0`), including kernels 1/2/3/4/5/8, `conv_dim` 5/7/13/31/33/640/10240, unaligned `s_k` 5/7/9, nonzero initial state, multiple steps, and `48:16:128`.
- The legacy pre-SiLU oracle differs from the corrected oracle by up to `2.384e-7`, which is retained as a negative control.

## 3. Actual captured recurrent inputs

- Captured layers 0, 4, 17, 22 with the pinned llama.cpp tool in per-token mode, 23 comparison tokens plus one extra token used only to expose the final convolution state.
- Layer 0 input: `model.input_embed`; layers 4/17/22 input: `l_out-3`, `l_out-16`, `l_out-21`.
- Ran the portable and native recurrent drivers on identical inputs.
- Portable vs pinned:
  - state worst `4.768e-6`;
  - complete convolution history worst `1.526e-5`;
  - final history worst `3.815e-6`;
  - recurrent output worst `8.94e-8`;
  - gated output worst `1.073e-6`;
  - block output worst `1.593e-4` (layer 0; all within the `2e-3` bound).
- Native vs portable: zero byte differences in every stage, every state token and every history token for all four layers.

## 4. Complete model at every selected position

- Corrected the A/B/C/D labels to the benchmark contract and ran five sequential steps per configuration, dumping hidden state and logits at each position.
- A/B/C/D/D4w hidden and logit bytes are identical at all five positions.
- All five positions pass the unchanged logit bounds, top-1 and top-5 set.
- The final position passes the final-hidden bound.
- An intermediate-hidden observation was recorded: position 2 has hidden `max_abs 0.5437`, `max_rel 0.0251`, cosine `0.9995436`. The 009G.2 final-hidden bound was established for the final position; this is reported as an observation and in `remaining-findings.md`, not retroactively converted into a new test bound.

## 5. F03 re-evaluation

- Re-ran four configurations on the archived 19-position workload:
  - fully portable default;
  - fully portable + GGML-matched RMSNorm;
  - native default;
  - native + GGML-matched RMSNorm.
- The fully portable and native default logits are byte-equal to the archived `s19_A_portable` and `s19_C_q8_f16_native_1w` files, so the workload was reproduced independently.
- All modes remain 19/19 top-1. Absolute failures remain at 6/9/10 for the portable configurations and 6/7/9/10 for the native configurations; cosine failures remain at 6/8/10 or 6/10.
- Corrected percentages: fully portable -> GGML norm removes `6.693%` of peak absolute error; portable -> native removes `13.354%`; native default -> native+GGML norm makes the peak worse by `4.283%`.
- Corrected reporting: native per-position `max_rel` is `0.032292` (failure at position 9), global-denominator relative error is `0.023108`, and top-5 set is 17/19. The archived native data shows the same values.
- First divergence confirmed at `blk.0.attn_norm` with `4.768e-7`; embedding is byte-identical.
- Token-9 block-21 scale flip confirmed (`0x25f4 -> 0x25f5`), but the block amax is global index 679 (lane 7), not 672. Element 672 also differs by one ULP but is not the amax. Re-quantizing the reference block under either scale changes 0 int8 lanes, and no block at token 9 changes quants. The `fp16(d)` flip is directly observed but its proposed causal role is not demonstrated.
- The disputed "element 672" therefore required correction; the remaining late-position acceptance failures are unresolved.

## 6. Regression and archive checks

- Focused suites: 4 + 11 + 8 + 12 + 8 + 10 = 53 tests, all passing.
- Broad `unittest discover`: 175/175 passing.
- Historical archive check: 630 tracked experiment files match their starting-commit Git blobs; 30 stored 009H.1 SHA-256 values match.
- No new implementation defect was found in this assignment. No implementation code was changed.

## 7. Limits

- No 27B model execution, no new kernels, no download.
- The F03 causal attribution remains bounded: the scale flip and downstream spread are observed, but a complete causal chain is not established.
- The intermediate-hidden position-2 observation is not explained and is not covered by the historical final-position-only acceptance path.
