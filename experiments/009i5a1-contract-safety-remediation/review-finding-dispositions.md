# 009I.5A.1 — Review finding dispositions

Source: `experiments/009i5ar-contract-architecture-review/` (Sol's independent
reproduction, assessment **C — Hold Step 2**). This file records, for every
material finding used as a remediation requirement, the original finding, the
independent failure evidence, the correction, the before/after reproduction, and
the durable regression coverage.

## 1. Critical state-compatibility defect (D2)

**Original requirement** (acceptance D2, `r002-integration-readiness.md` #2):
snapshot the live raw and inline execution tokens and the numerical profile
**value**, together with the properties or activation identity that changes when
the selected numerical execution changes; keep partition-key and pending-token
checks; the mutation probe must get `state-invalidated`, zero reuse, rejected
pending continuation, and byte identity with a clean replay.

**Independent failure evidence:** Sol changed only
`kernel-contract-q8 contract-gemm-raw-xt` under the incumbent, leaving
`valid=1 sig=1`, pending accepted, an eight-token prefix reused, the replacement
running 744 times, and **888,804** differing logit bytes against a fresh replay
(`production-path-verification.json`).

**Correction:** `q35m-sig` captures the live `raw` and `single` tokens from each
family record (cells 44–49) and the numerical profile **value** (cell 43).

**Before/after reproduction:** run with the review probe on HEAD, then the
corrected probe on this implementation (`evidence/before/…`, `evidence/after/…`,
`before-after-reproductions.json`). After: `valid=0 sig=0`, pending rejected,
`reused=0 reason=state-invalidated`, and `COMPARE …=0` (byte identity with an
independent fresh replay under the same new binding).

**Durable regression coverage:** `tools/009i5a1-verify-after.fs` (asserts the
full D2 matrix), plus the gate signature cells in `q35m-snapshot` /
`q35m-sig-matches?` and the BCD synthetic record tests.

## 2. Bindings and registration bypasses (C5)

**Independent failure evidence:** (a) changing the live pooled GEMV slot under an
unchanged wrapper kept `eff=8`; (b) publishing a Q8_0 rowloop GEMV + fused2 GEMM
pair as `FUSED2` kept `eff=8`; (c) installing the inline concrete GEMM as the
top-level op kept `eff=8`.

**Correction:** the gate verifies the actual executed concrete GEMV against the
record's declared concrete token; the op-level GEMM must be exactly the pooled
wrapper for pooled records; the concrete binding is established by qualified
publication (the backend passes the live pool slot), and an explicit
`contract-register-forwarding` marks a valid custom wrapper that forwards to a
family slot.

**Before/after reproduction:** all three cases `eff=8 compatible=1` →
`eff=1 fallback=custom-op compatible=0` (`before-after-reproductions.json`). The
valid registered replacement (`equivalent_q8_alternative`) stays `eff=8`,
93 replacement matmul calls, byte-identical.

**Durable coverage:** `009i5a1-verify-after.fs` gate cases; the gate's
`contract-pair-eligible?` in `src/kernel-contract.fs`.

## 3. Dispatch restrictions (C1–C4, D3/D4)

**Independent failure evidence:** pooled odd-`M` refusal worked but even `M=68`
reached two odd worker slices; `B=1` executed odd `M` through the GEMV branch;
an aligned base still produced a misaligned worker slice; `min-k` could not
express an 8-block granularity; a direct op executed above the published cap;
worker-dependent and pool-unsafe records still invoked all three worker slices;
permissive alignment checks divide by zero on checked Gforth.

**Correction:** `contract-check-dispatch` (division-by-zero safe, k-blk aware,
pool-safe/winv enforced for configured records) runs on the pooled wrapper
before the B=1 GEMV branch and on the direct op words; worker slices are
validated for parity and alignment on the controller before any job field is
published; single-vector GEMV wrappers enforce the GEMV contract and refuse
non-pool-safe / worker-dependent worker dispatch.

**Before/after reproduction:** see `dispatch-restriction-validation.md` and the
acceptance tool `tools/009i5a1-acceptance.fs`.

## 4. Numerical profile value (D2 profile bug)

**Independent failure evidence:** clearing the profile left `valid=1 sig=1` and
the pending token accepted; the signature stored the profile variable *address*.

**Correction:** `q35m-snapshot` / `q35m-sig-matches?` store and compare
`kernel-contract-profile @` (the value).

**Reproduction:** after a rowloop-tier declaration with the profile active, a
profile clear now yields `valid=0 sig=0` and a rejected pending token
(`009i5a1-verify-after.fs` profile-state section).

## 5. Worker-pool fixture defect (Section 10)

**Independent confirmation:** `tests/pool-exception-safety-009i4r3.fs` allocates
`65 × 34 = 2,210` bytes for weights but `fill-q8` writes `65 × 4 × 34 = 8,840`
bytes. Corrected. The archived mismatch's exact causal chain remains unresolved.
See `worker-flake-disposition.md`; the corrected fixture test passes 3/3 focused
runs.

## 6. Gforth build notes

Several crashes during remediation traced to this Gforth 1.0.2 build's handling
of `?do`/`loop` (runaway iteration with runtime limits), `>r` inside locals
words, and multiple/`to` local groups. All new iteration uses
`begin…while…repeat` with module globals; all new locals are single read-only
groups. This is documented so future R002 integration changes avoid the same
patterns.