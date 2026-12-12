# 009I.5C.R — Recommended Remaining CPU Optimization Sequence

## 1. Recommendation in one line

**The next assignment should be a bounded prefill profiling measurement of the
unmeasured residual, followed by native elementwise and normalization
implementation — not native Q8_0 batched GEMM research, and not native Q8_0
production integration.**

## 2. Why not native Q8_0 batched GEMM next

The assignment asked specifically whether a new native Q8_0 batched implementation
could materially improve performance. The evidence says the *premise* is wrong:

1. **Q8_0 prefill is already genuinely batched.** Measured per-token efficiency
   versus GEMV is `5.43×` at `ffn_gate`/`ffn_up` (`17408×5120`), `5.26×` at
   `ffn_down` (`5120×17408`) and `4.40×` at `attn_qkv` (`10240×5120`). Eight
   tokens cost `927 us` where eight sequential GEMVs would cost `5,032 us`.
   Batching is not missing.

2. **A "native Q8_0 batched GEMM" research assignment would therefore re-derive
   what already exists.** The remaining opportunity is *kernel efficiency*, not
   batching, and that is a different and much larger undertaking.

3. **The evidence-backed opportunity is narrow and specific:** the `5120 × 6144`
   shape (`ssm_out` on 48 GDN layers, `attn_output` on 16 full-attention layers,
   64 calls per token-batch) achieves only `1.78×` per-token efficiency versus
   GEMV, against `4.4–5.4×` elsewhere. That is a shape-specific kernel problem, not
   a general one.

4. **The 2× factor this would need is the least certain assumption in the whole
   projection set.** The existing kernel already runs at ~30% of the 10-worker
   SDOT ceiling and 4× above the DRAM floor. Closing a 2× gap on an
   already-SDOT-based, already-batched, already-pooled kernel is substantial
   kernel engineering with high numerical risk (a new reduction tree would need
   full re-qualification against `TIER-FUSED2`).

5. **The unmeasured residual is 25.6% of prefill and is uncharacterized.**
   Committing to the largest and riskiest kernel effort while a quarter of the
   runtime is unmeasured is the wrong order.

**Native Q8_0 batched GEMM efficiency remains the highest-value target by share
(43.6%) and should be the *second or third* assignment, after the residual is
measured and after the low-risk elementwise work.**

## 3. Why not native Q8_0 production integration next

There is nothing to integrate. No new Q8_0 kernel exists, and the existing Q8_0
batched GEMM is already integrated, pooled and dispatch-qualified. An "integration"
assignment with no candidate would be empty.

## 4. Why not "another clearly justified optimization" as a single big step

The assignment offers four options. A fifth is better: **measure first, then take
the low-risk win.** The reasoning:

- The 25.6% residual is the second-largest bucket and is entirely
  uncharacterized. Two candidate targets inside it (GDN recurrent computation and
  cached causal GQA attention) would require substantial architecture work, and
  the assignment explicitly warns against "recommending substantial architecture
  work based solely on speculative gains." Measuring it first is what makes a
  later recommendation evidence-based rather than speculative.
- The elementwise/normalization work is `15.75%` of prefill, is
  single-threaded portable Forth, has low numerical risk, and is well understood.
  It is the best risk-adjusted work available.
- Together these two assignments cost roughly the same as one large kernel
  assignment and produce a measured basis for the third.

## 5. Prioritized sequence (three assignments, then closure)

### Assignment 1 — Prefill residual measurement and native elementwise/normalization

**Objective.** Measure the composition of the 25.6% unmeasured residual
(GDN recurrent, cached causal GQA attention, RoPE, sigmoid-mul, worker
synchronization, memory copies) at the primary production configuration, and
implement native ARM64 `op-rmsnorm`, `op-silu-mul`, `op-sigmoid-mul` and
`vec-add-f32` replacements.

**Required research or implementation.**

- Measurement: wrap the elementwise, attention and recurrent boundaries with
  timers in an isolated workspace (no committed production code modified). Two
  viable approaches:
  - an instrumented 0.8B run (a contract-level timing proxy was attempted here —
    `probes/gemm-share-08b.fs`; invocation counting worked, 11,316 F16 GEMM
    dispatch calls in a 185-token `B = 8` prefill, but the per-call `utime` delta
    returned zero, so a different timer or a boundary wrapper is needed);
  - a 27B run on a quiet host when the owner's `llama-server` is not resident,
    which would remove the model uncertainty entirely.
- Implementation: Forth-authored ARM64 NEON kernels for RMS norm, SiLU-mul,
  sigmoid-mul and vector add, with a batched pass over `B` tokens and optional
  partitioning across the existing worker pool.

**Expected benefit.** Measurement: removes the largest uncertainty in the prefill
model and establishes whether GDN or attention is the dominant residual
component. Implementation: projected `1.058×` at 1.5×, `1.085×` at 2×, `1.133×`
at 4× on the elementwise components (`projected-optimization-impact.md` §3.3) —
**projections, not measurements**.

**Acceptance criteria.**

- Measured residual composition published with per-component microseconds for a
  representative synthetic character-card prompt at `B = 8`, `nw = 10`, thinking
  disabled, native ARM64.
- Native elementwise kernels are byte-identical to the existing portable
  references across a sweep covering `n ∈ {0, 1, 7, 256, 5120, 17408}`,
  `B ∈ {1, 2, 4, 8}`, unaligned buffers, and exceptional values (`-0.0`, `±Inf`,
  qNaN, sNaN, subnormals).
- Negative self-tests (injected 1-ULP corruption and injected guard violation)
  are detected.
- Complete-logit equivalence on the 0.8B model across `B ∈ {1, 2, 4, 8, 16}` and
  `nw ∈ {1, 8, 10}` with `0` differing bytes.
- Focused and broad regression suites pass with no new failures.
- Production default remains `incumbent` unless a measured end-to-end gain
  justifies otherwise.

**Main numerical risks.**

- RMS norm accumulates a sum of squares; the reduction order and accumulator width
  must match the existing scalar reference bit-for-bit, or the change must be
  qualified as a new tier rather than silently accepted.
- SiLU and sigmoid require `exp`; a NEON `exp` approximation will not be
  bit-identical to the scalar reference. Either an exact-in-the-contract
  implementation is used, or the operation is explicitly re-qualified with a new
  tier and the contract architecture is updated to record it. **Do not weaken the
  existing contract to accommodate a faster approximation.**
- Elementwise ops are independent across tokens, so batch parallelization carries
  no reduction-order risk.

**Suggested scope.** Bounded. Measurement first; if the measurement shows the
elementwise share is materially different from the modelled `15.75%`, re-plan
before implementing.

### Assignment 2 — Q8_0 batched GEMM efficiency at the weak shape

**Objective.** Improve Q8_0 batched GEMM efficiency, starting with the
`5120 × 6144` shape, which achieves only `1.78×` per-token efficiency versus GEMV
against `4.4–5.4×` at the FFN and qkv shapes.

**Required research or implementation.** A shape-targeted kernel investigation:
row/column blocking, weight prefetch, SDOT scheduling, and worker-slice
interaction at `M = 5120` with `nw = 10` (512 rows per worker). The measurement
from Assignment 1 should be used to confirm that the `5120 × 6144` calls
(`ssm_out` on 48 layers, `attn_output` on 16 layers, 64 calls per token-batch)
remain a material share.

**Expected benefit.** Narrower and more certain than a general Q8_0 kernel rewrite.
The full Q8_0 GEMM component is `43.6%` of prefill; a `1.5×` factor projects to
`1.170×` complete-model, `2×` to `1.278×`, `4×` to `1.485×` — **projections**.

**Acceptance criteria.**

- Measured A/B at `5120 × 6144`, `B ∈ {2, 4, 8}`, `nw ∈ {1, 8, 10}`, alternating
  rounds, `bytes_differ = 0`, with non-overlapping timing ranges over at least
  `n = 5` repetitions on a quiet host.
- No regression at the already-efficient shapes (`17408×5120`, `5120×17408`,
  `10240×5120`).
- Full `TIER-FUSED2` re-qualification if the reduction tree changes.
- Production default unchanged unless a measured end-to-end gain justifies it.

**Main numerical risks.** **High.** Any change to the reduction tree, accumulator
width, tail handling or rounding boundary invalidates `TIER-FUSED2` and requires
re-qualification across the full shape surface. The 009I.5C archive's
`canary_bad` accounting defect (see `numerical-contract-review.md` §7) must be
corrected before any new sweep is used as evidence.

**Suggested scope.** Start as **research** with a bounded kernel A/B at the single
weak shape. Promote to production integration only if a measured, non-overlapping
gain is demonstrated.

### Assignment 3 — Reserved; decided by Assignment 1's measurement

**Objective.** To be selected from the measured residual composition. The
candidates, in current order of plausibility:

- **Cached causal GQA attention** — already flagged in 009I.4A and 009I.4D as
  single-threaded with portable `softmax-f32` and noticeable at `L >= 2048`. Its
  share grows with context length, so it may dominate at longer contexts even if
  it is minor at 170–250 tokens.
- **Gated DeltaNet recurrent computation** — O(1) in attention, O(context) in
  state traffic; likely the dominant residual component at short prompts.
- **Worker synchronization and dispatch overhead** — if measurement shows a large
  fraction of the residual is pool acquire/release and barrier cost, the fix is
  cheap and does not touch numerical contracts.

**Do not select this assignment until Assignment 1's measurement is available.**
Selecting it now would be speculation, which the assignment explicitly warns
against.

## 6. CPU optimization stopping point

The owner wants to begin Metal GPU research and broader model architecture
support soon, and does not intend to pursue CPU optimization indefinitely.

**Proposed stopping point: after Assignment 1 (measurement + native elementwise),
with Assignment 2 executed only if Assignment 1's measurement shows the Q8_0 GEMM
share is still dominant and a bounded kernel A/B at the weak shape demonstrates a
non-overlapping gain.**

Rationale:

- Assignment 1 has the best risk-adjusted return: it removes the largest
  uncertainty (the 25.6% residual) and delivers a low-risk, well-understood
  implementation win.
- Assignment 2 is high-effort and high-numerical-risk, and its benefit depends on
  a factor (2× on an already-efficient kernel) that is not demonstrated.
- Assignment 3 cannot be scoped without measurement.
- The combined three-target projection (`1.709×`) requires all three; the
  two-assignment projection is lower. **The owner should decide explicitly whether
  the remaining CPU work is worth the delay to Metal research**, because the
  evidence does not show a single CPU optimization that reaches the 2× milestone.

See `cpu-optimization-closure-criteria.md` for the explicit closure conditions.

## 7. What should not be done

- **Do not** implement a "native Q8_0 batched GEMM" on the premise that prefill is
  not batched. It is batched (4.4–5.4× per token at the dominant shapes).
- **Do not** pursue activation-quantization caching. Measured share `0.68%`;
  caching saves at most `~0.35%`.
- **Do not** target the 27B BF16 LM head. It is dispatched once per prefill as a
  `B = 1` GEMV, costing ~20 ms per prefill (`~0.14%` of a 169-token prefill).
- **Do not** restructure GDN or attention before measuring them.
- **Do not** change production defaults on the basis of isolated kernel
  benchmarks. The 009I.5C experience shows the translation to end-to-end can be
  ~3%, not 47%.
- **Do not** continue micro-optimizing after the closure criteria in
  `cpu-optimization-closure-criteria.md` are met.
