# Actual-binding validation

The contract gate now verifies the **selected execution bindings**, not merely a
registered record, a public wrapper identity or a nominal contract identifier.

## The complete dispatch chain that is verified

For each operation family (Q8_0, FP16, BF16) a single kernel-contract record
carries, together:

| Cell | Meaning | Verified against |
|---|---|---|
| 0 `gemv-xt` | op-level GEMV token (`op-matvec-*`) | `action-of op-matvec-*` |
| 1 `gemm-raw-xt` | pooled raw GEMM token (M>64) | live slice execution; signature cell |
| 2 `gemm-single-xt` | inline GEMM token (M≤64) / non-pooled op GEMM | live op path; signature cell |
| 15 `op-mm-xt` | op-level GEMM token (`op-matmul-*`) | `action-of op-matmul-*` (exact for pooled records) |
| 16 `conc-gemv-xt` | concrete GEMV the op-level path dispatches | live resolved concrete GEMV |
| 17 `pool-gemv-slot` | address of the mutable pool slot (0 = non-pooled) | live slot value |
| 4 tier | declared tier | `contract-tier-eligible?` (incl. profile) |

The gate (`contract-pair-eligible?`) therefore checks:

1. record present and `gemv-xt`, `gemm-raw-xt`, `gemm-single-xt` non-zero;
2. `action-of op-matvec-*` equals `gemv-xt`;
3. **pooled records**: `action-of op-matmul-*` equals `op-mm-xt` exactly (the
   inline single ABI cannot substitute); non-pooled records accept
   `gemm-single-xt` (= `op-mm-xt` for production publications);
4. tier eligible (with the explicit profile rule for ALT-ROWLOOP);
5. `batch-capable`, `worker-invariant`, `pool-safe` true;
6. **actual executed concrete GEMV** (`contract-resolve-actual-gemv`): for a
   pooled record this is the live value of the declared pool slot when the
   op-level token is a recognised pooled wrapper (`pool-gemv-{q8_0,f16,bf16,q4_1}`,
   resolved live by `find-name`) or an explicitly declared forwarder
   (`contract-register-forwarding`); otherwise the op-level token itself. The
   resolved concrete must equal `conc-gemv-xt`.

### How each fail-open case is now rejected

| Case | Mechanism |
|---|---|
| `unregistered_hidden_q8_gemv`: `pool-q8-kernel !` rowloop under unchanged wrapper | live concrete (rowloop) ≠ declared concrete (fused2) → refuse |
| `unregistered_hidden_gemv` (bf16 slot swap) | same |
| `mixed_pair_claimed_fused2`: rowloop GEMV published as FUSED2 | op-level GEMV resolves to rowloop, not the recorded wrapper; live/declared concrete mismatch → refuse |
| `concrete_single_bypasses_pooled_record`: inline GEMM as `op-matmul-bf16` | pooled record requires `op-mm-xt` exactly → refuse |
| `operations_from_different_pairs` | op level tokens do not match one record → refuse |
| `spoofed_diagnostic_name` / tier manipulations | tier eligibility + signature tier cell |

### Valid registered replacement behaviour is preserved

A custom wrapper that forwards to the family slot remains eligible **only when
explicitly declared** (`contract-register-forwarding`). With that declaration the
gate resolves the wrapper to the live slot value, exactly like a structural pool
wrapper. Evidence: `equivalent_q8_alternative` in `009i5a1-verify-after.fs` is
`eff=8` with 93 replacement matmul calls and byte-identity.

### Profile and declaration fidelity

The declared tier remains an eligibility criterion. Because a tier-lookup table
would rely on `?do` loops that this Gforth build mis-runs, tier fidelity is
enforced by requiring the executed concrete GEMV to equal the record's declared
concrete; a declaration inconsistent with the concrete binding is refused, and
the tier value is part of the persistent-state signature so any tier rewrite
invalidates cached state conservatively. A future Step 2–5 qualification source
can add a tier table without weakening any gate branch (see
`r002-integration-readiness.md`).

### Where the checks run

Eligibility is evaluated in `q35m-batch-fallback-reason` → `q35m-ops-batch-compatible?`
and at the actual execution entry points: the pooled GEMM wrappers, the direct
native GEMM op words, and the pooled GEMV worker dispatchers.