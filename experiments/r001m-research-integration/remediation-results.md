# R001.M — Research remediation results

## Defect

R001.R identified one bounded integration defect in the recurrent gated
normalisation path. The new dispatch at `src/qwen35-recurrent.fs:q35r-gate-out`
called the shared operation as:

```forth
q35r-b-z q35r-b-gated q35r-b-gated q35r-value-dim @ op-silu-mul
```

That is `( gate = z, up = gated, dst = gated )`, so `up == dst`. The pre-existing
Qwen FFN call sites had always passed separate buffers. The built-in
`silu-mul-f32` and `silu-mul-f32-ggml` happen to be elementwise-safe for this
alias, but the established replacement contract never required a replacement to
accept it. R001.R demonstrated that a legitimate disjoint-only replacement was
reached by a real 0.8B model step and threw.

## Correction

The recurrent path now stages the per-head RMS normalisation in
`q35r-b-swiglu`. That buffer is dead until the FFN writes it later in the same
block, so it provides an existing disjoint scratch region with a documented
lifetime. The dispatched operation receives three disjoint buffers:

```forth
q35r-b-z q35r-b-swiglu q35r-b-gated q35r-value-dim @ op-silu-mul
```

The FFN subsequently overwrites `q35r-b-swiglu`, so final trace and
intervention semantics are unchanged. The allocation is widened to
`max(d_ff, value_dim) * 4` bytes so the staging use remains valid for models
where `value_dim > d_ff`; `q35r-scratch-bytes` uses the same maximum. For both
tested Qwen profiles `d_ff > value_dim`, so the historical scratch footprint is
unchanged. The correction therefore adds no second buffer and does not alter
the 27B allocation accounting (`SCRATCH = 650240`).

The correction does not change:

- the portable or native defaults;
- the opt-in reference-compatible profile or its selector order;
- replaceable operation dispatch;
- hook/intervention behaviour;
- state invalidation and reset semantics;
- any other buffer contract or historical acceptance criterion.

## Focused regression coverage

New files:

- `tests/r001m-silu-buffer-contract.fs`
- `tests/test_r001m_silu_buffer_contract.py`

The Forth fixture installs a replacement that throws on any alias among `gate`,
`up` and `dst`, then executes real 0.8B model steps in default portable mode and
in the opt-in reference-compatible profile. It also checks that:

- changing `op-silu-mul` invalidates live state;
- reset restores validity;
- the strict replacement is actually called;
- its output is bit-identical to the corresponding built-in baseline;
- restoring portable arithmetic reproduces the original default output.

The test fails on the pre-remediation research HEAD
`02a97661f6402bd0a9f31d6d32abfd14d8561a32`: both strict model steps are
rejected, the replacement is never called, and all eight checks fail. It passes
after the correction.

## Test results

| Check | Result |
|---|---|
| New strict-buffer regression | **1 passed, 0 failed, 0 skipped** (9.377 s) |
| Same regression against pre-remediation HEAD | **1 failed** (8 failed assertions; expected) |
| R001 numerical contracts, all four | **4 passed, 0 failed, 0 skipped** (12.536 s) |
| `tests.test_qwen_native_009h` portable/native suite | **8 passed, 0 failed, 0 skipped** (28.203 s) |
| `tests.test_qwen_recurrent_009f` + `tests.test_qwen_ssm_009h1` | **19 passed, 0 failed, 0 skipped** (60.335 s) |
| Ordinary public 27B guard | **1 passed, 0 failed, 0 skipped** (0.101 s) |

## 27B position-zero preservation check

A fresh complete 27B pass used only `q35m-use-reference-compatible`, with
`FORTHBRAIN_PORTABLE_CORE=1` and `FORTHBRAIN_LIBDIR` unset. Token `760` at
position zero produced:

- `27b_pos0_hidden.f32` byte-identical to
  `build/r001_5/ref64_t0/t0/result_norm.bin`
  (`sha256 d6aa798f126f870976cecc9e9aeb6d548e5753cd34becdd0910b40603ad97b31`);
- `27b_pos0_logits.f32` byte-identical to
  `build/r001_5/ref64_t0/t0/result_output.bin`
  (`sha256 4c9707b1bb7649300b02020d40644781b19ef4dd51930f7658aa169f4650a30e`).

This is the existing position-zero contract, not a new multi-token identity
claim. Raw outputs and the run log are local ignored build artifacts under
`build/r001m/`.

## Commits

- Starting research HEAD: `02a97661f6402bd0a9f31d6d32abfd14d8561a32`
- Initial remediation commit (source plus regression coverage):
  `605194624742e6523ce9154020b705173101f470`
- Staging-buffer correction commit:
  `a0b4e5f64af63c45171eb6fd3f1b612695e8b7fd`
- Final research documentation commit: recorded in `integration-results.md`
  after the authorized local integration.

No historical experiment archive was modified.
