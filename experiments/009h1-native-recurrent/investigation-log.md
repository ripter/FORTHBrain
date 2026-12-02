# Investigation Log — Experiment 009H.1

All times UTC, 2026-12-02. Starting commit `bd7099f3a42bbdcf90a79696a4771bc993aa891b`.

## 1. Orientation and baseline

- Verified clean working tree and starting commit; read `AGENTS.md`, 009F recurrent
  contracts, 009G.2 complete-model contract, and the 009H report.
- Confirmed Qwen3.5-0.8B metadata (`d_model=1024`, `d_ff=3584`, 18 linear layers,
  `s_k=128`, `n_k=16`, `n_v=16`, kernel 4) and the read-only 27B metadata
  (`5120`, `17408`, 48 linear layers, `n_v=48`, kernel 4). The 27B model was not
  executed.
- Host load was 2.25–3.9 with a user `llama-server` and macOS `ArchiveService`
  active. No unrelated FORTHBrain inference was started; measurements are reported
  with same-run A/B/C/D comparisons.

## 2. Portable boundary refactor (commit `583d2f5`)

Added `op-ssm-delta` / `op-ssm-conv` DEFERs and portable `ssm-delta-f32` /
`ssm-conv-f32` implementations, plus a binary64 `q35r-b-decay` buffer. The goal was
an explicit numerical boundary before writing any assembly.

Debugging the refactor exposed several transcription errors, all preserved here:

1. State/output head stride was confused with the matrix row stride; only row 0 of
   each head was written.
2. `beta` was indexed by the row loop variable instead of the head.
3. `v` was read with the matrix row stride instead of the per-head vector stride.
4. Decay was pre-rounded to FP32. This passed the recurrent tests but failed
   `009G.2` `test_11_forward_last_position_base` (`0.554 > 0.5`). Rejected; decay
   is now binary64 at the boundary.
5. Convolution SiLU was evaluated after rounding the raw accumulator to FP32,
   producing 1-ULP differences. The original contract keeps the raw value in
   binary64; fixed.

After these fixes, a 4-token layer-0 dump was **bit-identical** to the previous
portable implementation at every stage, and all 11 `009F` + 12 `009G.2` tests
passed. The refactor was committed before native work began.

## 3. First native ABI attempt (rejected)

The first kernel ABI took ten integer arguments (`... n_v n_k s_k`). The libcc
binding crashed on the tenth argument. The ABI was reduced to eight register
arguments by passing `{n_v, n_k, s_k}` through a `size_t *dims` descriptor. The
Forth-side wrapper `ssm-delta-f32-native` keeps the ten-argument operation
signature.

## 4. Native DeltaNet and convolution

`src/arm64/generate-ssm.fs` emits AOT ARM64 assembly. DeltaNet uses 2-wide binary64
NEON accumulators for the prediction/output reductions, 4 FP32 elements per
AdvSIMD iteration, a scalar binary64 tail for arbitrary `s_k`, and per-element
binary64 decay/correction rounding. The convolution is a scalar binary64
per-channel depthwise loop; SiLU calls the platform binary64 `exp` so the portable
rounding is reproduced exactly. Neither kernel hardcodes a model dimension.

A second assembly bug was found and fixed: `x27` (callee-saved) was loaded with
`n_v` **before** the prologue saved it, corrupting the Gforth/libcc caller. Moving
the dimension loads after the register saves fixed the crash. The C driver had not
exposed it because its caller did not use `x27`.

## 5. Test-harness allocation bug (not a kernel bug)

Synthetic Forth measurements initially showed large 27B-dimension state errors.
The cause was the test driver allocating element counts as bytes
(`nv*sk*sk*4 allocate` instead of `nv*sk*sk*4 * allocate`), so buffers overlapped.
After correction, the 48/16/128 3:1 multi-step case is **bit-identical** to
portable. The same mistake briefly affected convolution-variant buffers; corrected.

## 6. Numerical validation

- Synthetic DeltaNet: 0 difference (out and state) at `2x2x4`, `16x16x128`,
  `48x16x128` and 8-step `48x16x128`.
- Independent Python binary64 reference: 0 difference for `16x16x128` and
  `48x16x128`; convolution kernels 1/2/4/5 within `9.3e-10` and new-history exact.
- Actual 0.8B convolution weights: `0` difference.
- Actual layer 0 and layer 4, 23-token and 8-token captured inputs: every stage,
  recurrent state and convolution history **bit-identical** to portable.
- Complete model A/B/C/D (1 worker) and D (4 workers): identical final hidden and
  logit bytes; all unchanged 009G.2 bounds pass; pinned greedy ids reproduced.

## 7. Performance

Isolated layer-22 actual buffers: delta `3687 -> 122 us` (30.2x), conv `180 -> 30 us`
(6.0x) per layer. In-context 23-token profile: delta `77056 -> 2883 us` (26.8x),
conv+split `5023 -> 1830 us`. Complete model (same run, medians): incumbent 009H
`114.2 ms/token` at 1 worker / `82.3` at 4; both-native `54.2` at 1 worker,
`22.46` at 4, `19.94` at 8. Eight workers is selected on complete-model total6
(`312.3 ms` vs `327.0 ms` at 4 workers); 12 workers regresses.

## 8. Rounding investigation

Added `rms-norm-f32-ggml` and routed Qwen norms through `op-rmsnorm` so the mode is
selectable without changing the default. On the archived 19-position workload, the
GGML-matched path improves max absolute logit error `0.8201 -> 0.7652`, min cosine
`0.998079 -> 0.998924`, and resolves position 8's cosine breach. Late-position
breaches at 6/9/10 (absolute) and 6/10 (cosine) remain. No tolerance was relaxed.

## 9. Regressions

See `regression-results.json`. The broad discovery suite result is recorded after
the final run; historical experiment files are verified unchanged against
`bd7099f`.
