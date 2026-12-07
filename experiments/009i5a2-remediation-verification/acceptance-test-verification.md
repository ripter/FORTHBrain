# Independent acceptance verification

The pinned R002.C specification has 33 requirements. The remediation's
27/27 applicable-pass claim does not hold. B2, C1, C2 and C5 still fail under
the controls below. C3, C4, D2 and D4 pass the pinned cases. F6 now passes
with 277/277; the previous 256-test runs did not satisfy it. This leaves
at most 23 of 27 applicable passes and six correctly deferred requirements.

| ID | Disposition | Independent observation |
|---|---|---|
| B2 | **Fail — diagnostic** | The public engine selected `B=1/custom-op` for a missing Q8_0 raw, FP16 GEMV, or BF16 inline token. BF16 named the missing field; Q8_0 and FP16 emitted `<none>`. Each later successful family check clears the global failure code, and the gate evaluates all families. |
| C1 | **Fail — worker path** | Odd M=7 was rejected for both GEMM and B=1, and even M=8 passed inline. At M=66, two uniform 33-row GEMM slices were rejected, but the B=1 GEMV executed both odd slices. The even two-slice GEMM control ran and left two data-stack cells at alignment zero. |
| C2 | **Fail — actual address/slice** | A misaligned GEMM base and a tested misaligned GEMM slice were rejected with untouched output. An aligned base with aligned worker starts (rows 0 and 32; counts 32 and 34) was rejected because the validator stores `(r0 count)` in reverse. Direct pooled GEMV accepted `W+2` when Y was aligned: `2 pick 1 pick 5 pick` passes the record address as K and Y as W. This argument mix-up also affects direct GEMV K restrictions. |
| C3 | **Pass — pinned batched GEMM** | With minimum K=256 and granularity 8 Q8_0 blocks, K=224 and K=288 were refused with no calls or writes; K=256 invoked the sentinel. The direct GEMV argument defect above is separate. |
| C4 | **Pass** | With max batch 1, B=2 was refused at both pooled GEMM and direct native GEMM; B=1 reached GEMV. |
| C5 | **Fail — tier pairing** | An unrepublished hidden GEMV swap and an inline GEMM installed in place of the outer pool wrapper fell back to B=1, as claimed. A published FUSED2 GEMV paired with the explicit ALT-ROWLOOP raw and inline GEMMs remained B=8. Raw-only and inline-only substitutions also remained eligible; republishing the rowloop GEMV in the pool slot as FUSED2 passed. |
| D2 | **Pass** | The old defect reproduced on `af1c6c7`. Current raw-only, inline-only, tier and profile-value changes invalidated the cached signature and refused `fb-continue`. Raw mutation forced a zero-reuse replay; an independent fresh process under the same changed binding matched all 993,280 logit bytes. Unchanged controls retained 8-token extension reuse and 16-token exact reuse. |
| D4 | **Pass — pinned worker test** | With two workers and `worker-invariant?=false`, batched GEMM and B=1 GEMV rejected before any slice ran. The parallel unsafe (`pool-safe?=false`) controls also refused. |

The raw and inline dispatch observations (A3/A4) reuse the previous independent
probe's sentinels for all three families. M=64 took the inline ABI once; M=67
used three raw slices with `ldy=67`; every output position and canary matched.
After restoring incumbent tokens, the full output matched the serial Forth
oracle on the integer fixture. The recorded inline/worker exceptions
(`-9421`/`-9422`), nested refusal and retry checks also passed.

The live 0.8B engine reported eight effective tokens and no fallback for the
incumbent and explicitly registered Q8_0 forwarder. The replacement matmul
ran 93 times and produced identical logits. The alternate rowloop pair needed
the explicit numerical profile when truthfully declared. The same rowloop
GEMMs reported B=8 with the profile cleared and a FUSED2 label: the gate
checks that the raw/single tokens are nonzero, and the live GEMV matches the
recorded concrete GEMV. Those checks cannot independently qualify the tier of
any executing token or verify the mixed pair. The mixed pair and raw-only
substitution each invoked the rowloop path 186 times and changed the logits.
The inline-only mutation was eligible but this model fixture did not enter
the inline path; the independent ABI probe establishes that path executes
the selected inline token at M=64. A signature change prevents stale reuse
while leaving this fresh-prefill failure possible.

The prior archived dispatch tool ran its accepted C3 control at M=12
(inline), and the `x-fix` allocation is only 256 bytes when B=2, K=256
requires `2 * 8 * 34 = 544` bytes of packed Q8_0 activations. That control is
unsuitable for validating the native read extent. The independent C3
sentinel only checks the ABI/shape and does not dereference W or X at K=256.

`?gemm-slices-ok` also leaves one zero per slice when parity is restricted
and the alignment field is zero (`dup 0<> if … then` leaves the dup operand on
the false branch). This is a separate restricted-dispatch defect; both
restrictions are zero for the incumbent, so that invocation exits early.

## Other requirements and deferrals

- A1–A4: scope of the independent byte and effective-batch controls is in
  [REPORT.md](REPORT.md). The archived broad acceptance fixtures cover the
  original A3/A4 and B1 scenarios.
- B3–B5, D1, D3, D5 and D6: the prior accepted evidence remains relevant to
  the exact tested conditions; the live B5 profile control and D3 rejection
  were repeated here. A truthful declaration is required for B5 to be a useful
  guard, as demonstrated by C5.
- F1–F5: reviewed the previous independent dispositions against the pinned
  R002 tooling evidence; those candidate harnesses were not rerun. F8 uses
  fresh byte-for-byte validation in [archive-integrity.json](archive-integrity.json).
- E1–E5 and F7 are the correct six deferrals: production candidate drop-in
  qualification, batched candidate coverage, decode attribution, isolated
  binding deltas, full numerical evidence, and per-configuration regression.
  No candidate is required to fix the four demonstrated Step 1 failures.
