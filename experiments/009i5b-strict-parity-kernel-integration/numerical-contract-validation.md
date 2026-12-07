# 009I.5B — Numerical contract validation

The declared BF16/FP16 contract (unchanged from R001/R002.E): each BF16 `u16`
widens to exact binary64 (`float64(uint32(u16) << 16)`; FP16 via the exact
decoder); each binary32 activation widens to exact binary64; accumulation is
IEEE-754 **binary64**; a single binary32 rounding per output row at
completion (the `fused2` 4-accumulator tree).

## Re-verified properties

| Property | Evidence |
|---|---|
| Accumulation-tree compatibility (byte parity with production `fused2`) | 96/96 edge cases per candidate, `bytes_differ = 0` (`tools/009i5b-canary.fs`); production incumbents used as references, not pooled aggregates |
| Binary64 accumulation | adversarial fixture: exact 3.875 at K=264, M=8, `mismatches = 0` for both candidates, incumbents and portable serial references; the deliberate `wrong.bf16.f32acc` control still yields `mismatches = 8` (`tools/009i5b-adversarial.fs`) |
| Single rounding semantics | identical instruction streams to the archived research builds (`_r002_bf16_f2_pw_ldnp`: 253 instructions; `_r002_f16_f2_pw_ldnp`: 250 instructions, encoding-identical), i.e. the same `fmla.2d`-only tree with one `fcvtn` per row — verified by objdump comparison against the archived R002 dylibs |
| Shape restrictions | none on M parity (odd M=1025 verified at nw=8 and nw=10) and none on K (edge set includes 0,1,7,8,9,15,16,17,33,513,5120,8200, exercising every tail and the K>8192 fallback path) |
| Weight and activation alignment | min-align=0; the canary geometry guards both sides of weight, activation and output buffers in every case |
| Odd/even dimension behavior | odd-M rows use the 1-row tail path and are byte-identical to the incumbent |
| Tail handling | K=0 zero-fill, K<8 scalar, 8-15 half-vector, K≥16 vector path, K>8192 non-prewidened fallback — all byte-identical to the incumbent at every tested K |
| Worker partition restrictions | none beyond pool-safe/worker-invariant; pooled dispatch differs by worker count by 0 bytes (serial reference) at nw=8, nw=10 |
| ABI and register preservation | libcc ABI `(W x y M K)` identical to fused2; callee-saved x19..x22 and d8..d15 are saved/restored by the kernel prologue/epilogue (archived emission); the production pool slice contract is honored |
| Canary protection | 6 guard regions per buffer in every one of the 198 canary cases: `canary_bytes_bad_total = 0` |
| Worker invariance | 6 configurations (both formats x {4096x1024 nw8, 1025x5120 nw8, 1025x5120 nw10}): `bytes_differ = 0` each, serial reference |
| Exceptional values | unchanged behavior: the R002.C record notes the NaN/Inf regime was not independently probed there either; this assignment does not introduce any exceptional-value change (no rounding or conversion path is modified) |

## Serial references

Per the R002.E correction, every verdict here uses a serial reference
(no pool): the production fused2 kernels for byte parity and the portable
`gemv-bf16-f32` / `gemv-f16-f32` binary64 oracles for the adversarial fixture.
The canary emits resolved binding tokens (`009I5B_BINDING`) so the references
actually used are auditable, and worker-invariance runs compare a serial
execution against the pooled execution of the same kernel.

## Deliberate incorrect control

The FP32-accumulating demonstration kernel (`wrong.bf16.f32acc`) is detected
on all 8 rows of the adversarial fixture. Any candidate that regressed to
binary32 accumulation would fail the fixture exactly like the control.

## Conclusion

Both candidates preserve the production numerical contract byte-for-byte on
every check; no correctness criterion was relaxed; the FP32 accumulation
violation remains detectable.