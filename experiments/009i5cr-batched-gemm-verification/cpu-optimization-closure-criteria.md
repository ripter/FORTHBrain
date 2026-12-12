# 009I.5C.R — CPU Optimization Closure Criteria

## 1. Purpose

The project owner wants to begin Metal GPU research and broader model architecture
support soon, and does not intend to pursue CPU optimization indefinitely. This
document defines an explicit, checkable stopping point for the current CPU
optimization cycle so that the cycle terminates on evidence rather than on
diminishing returns.

## 2. Closure criteria

The CPU optimization cycle should be **closed** when **all** of the following hold.

### C1 — The prefill profile is measured, not modelled

- [ ] The composition of the previously unmeasured residual (Gated DeltaNet
      recurrent computation, cached causal GQA attention, RoPE, `sigmoid-mul`
      gating, worker synchronization, memory copies) is measured with per-component
      microseconds at the primary production configuration:
      `Qwen3.8-27B-UD-Q8_K_XL`, `nw = 10`, `B = 8`, native ARM64, thinking
      disabled, existing Qwen3.8 serializer, representative synthetic
      character-card-style prompts.
- [ ] The measurement is taken on a host with no concurrent owner compute load,
      with the host conditions recorded (power source, load average, resident
      inference processes, swap).
- [ ] The measurement is archived under `experiments/<assignment-id>/` with raw
      logs, not only in gitignored temporary storage.

**Why this is a closure criterion:** the 009I.5C campaign demonstrated that
measuring under load produces conclusions that do not reproduce (a claimed
`1.471×` that is `1.036×` on a clean host). Closing the CPU cycle on a model whose
second-largest component is unmeasured would repeat that failure.

### C2 — The low-risk elementwise and normalization work is done or explicitly declined

- [ ] Native ARM64 implementations of `op-rmsnorm`, `op-silu-mul`,
      `op-sigmoid-mul` and `vec-add-f32` are either implemented and qualified, or
      explicitly declined with a recorded reason.
- [ ] If implemented: byte-identical to the existing portable references across
      the full sweep, or explicitly re-qualified under a new tier with the contract
      architecture updated. **No weakening of an existing numerical contract.**
- [ ] Complete-logit equivalence on the 0.8B model across
      `B ∈ {1, 2, 4, 8, 16}` and `nw ∈ {1, 8, 10}` with `0` differing bytes.

### C3 — A reliable CPU performance baseline exists

- [ ] A warm, load-free, reproducible 27B prefill baseline is recorded:
      elapsed prefill time, TTFT, and tokens/second, at the primary production
      configuration, with `n >= 5` repetitions and reported min/median/max.
- [ ] A warm, load-free 0.8B baseline is recorded on the same basis.
- [ ] The baseline explicitly distinguishes **throughput** from
      **elapsed-time reduction** (the 009I.5C archive reported the same
      measurement twice as two "speedups").

**Why this is a closure criterion:** the owner's stated problem is waiting for
initial generated content (TTFT). A CPU cycle that closes without a trustworthy
TTFT baseline leaves no way to tell whether subsequent GPU work helped.

### C4 — Every integrated CPU optimization is either justified or reverted

- [ ] For each opt-in CPU optimization (`--gemm r002`, `/gemm r002`,
      `FORTHBRAIN_GEMM`, `--strict N`), a measured end-to-end gain on a clean host
      is recorded, or the option is documented as available-but-not-recommended.
- [ ] `incumbent` remains the production default unless a measured end-to-end gain
      justifies changing it.
- [ ] No production default is changed on the basis of isolated kernel benchmarks
      alone.

### C5 — The numerical-contract evidence base is sound

- [ ] The guard-canary accumulation defect identified in
      `numerical-contract-review.md` §7 is corrected in any probe or test that
      shares the pattern, and the affected sweep is re-run on the corrected basis.
- [ ] No numerical contract or acceptance criterion has been weakened to
      accommodate a faster kernel.
- [ ] Negative self-tests (injected 1-ULP corruption, injected guard violation)
      are present and detected in every numerical sweep used as closure evidence.

### C6 — Remaining known limitations are recorded, not silently carried

- [ ] The historical worker-mismatch limitation is still recorded as unresolved.
- [ ] The wider-module `SIGILL` limitation is still recorded as unresolved.
- [ ] Any new limitation discovered during the CPU cycle is recorded in the
      relevant experiment archive.

## 3. Stop conditions (close early)

The cycle should close **immediately**, without completing the remaining
assignments, if any of the following occurs:

| Condition | Action |
|---|---|
| A measured component share differs materially from the modelled share in `prefill-profile-results.json` | Stop, re-plan, and do not commit to further kernel work until the model is corrected |
| The measured residual is dominated by something with no cheap remedy (for example, pool synchronization or unavoidable memory traffic) | Close the CPU cycle; the remaining lever is GPU |
| A candidate kernel cannot be made byte-identical without weakening a numerical contract | Reject the candidate; do not re-tier it to force acceptance |
| Two consecutive assignments produce no measured end-to-end gain on a clean host | Close the CPU cycle |
| The owner's Metal research schedule requires the engineering time sooner | Close the CPU cycle; C1–C3 are the minimum viable closure |

## 4. Minimum viable closure

If the owner needs to close the CPU cycle sooner than the full criteria allow, the
**minimum viable closure** is:

1. **C1** — the residual is measured. Without this, no later decision about CPU
   versus GPU is evidence-based.
2. **C3** — a reliable warm baseline exists. Without this, Metal work cannot be
   evaluated.
3. **C5** — the numerical evidence base is sound. Without this, later
   optimizations inherit an unverified foundation.

C2 and C4 may be deferred; C6 must be maintained throughout.

## 5. Explicitly out of scope for CPU closure

The following are **not** part of the CPU optimization cycle and must not be
allowed to extend it:

- Metal GPU acceleration.
- New model architectures, Qwen4, or MoE.
- Tool calling.
- Brainware.
- Context-ceiling increases.
- Contract-architecture redesign.
- Indefinite micro-optimization of individual kernels.

## 6. Relationship to the 2× milestone

The 2× CPU throughput milestone is an **engineering target, not a closure
criterion**.

The evidence (`projected-optimization-impact.md`) shows:

- No single component reaches 2× even under idealized elimination (Q8_0 GEMM
  eliminated entirely → `1.772×`).
- A coordinated three-target program projects to `1.709×`.
- Reaching 2× additionally requires progress on the unmeasured 25.6% residual.

**Closing the CPU cycle without reaching 2× is an acceptable outcome**, provided
C1–C6 hold. The owner should decide explicitly whether the remaining CPU work is
worth the delay to Metal research; the evidence does not show a single CPU
optimization that reaches the milestone.
