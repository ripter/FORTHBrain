# R003.G.1 — Future Optional Numerical Execution Mode: Design Proposal

Status: **design proposal only.** No fast/approximate execution mode is
implemented, enabled, selected, or advertised by R003.G.1. Production continues
to expose the existing strict numerical contract only. The current strict
engine remains the reference oracle.

## 1. Motivation and separation of contracts

The strict Metal path exists to reproduce incumbent CPU numerical behavior
bit-for-bit, including subnormal handling, exact binary64 emulation, exact
libm exp, exact FMA ordering, certified RMSNorm/DeltaNet guards, and exact
exception propagation. R003.G.1 measures a substantial fidelity cost in some
attention operations (see `NUMERICAL-FIDELITY-COST.md`) and a large remaining
gap to the incumbent Metal comparator.

A future **opt-in Fast contract** may offer higher throughput by using native
Metal FP32/BF16 arithmetic, conventional GPU softmax/reductions, and relaxed
recurrence/normalization arithmetic. It must be a distinct, explicit user
choice, never a silent fallback or default, and must never weaken the Strict
contract.

Two contracts:

| Contract | User selection | Numerical guarantee | Default |
|---|---|---|---|
| **Strict** (existing) | Existing Metal configuration (graph=2/3/4; CPU/native remains separate) | Current bit-exact/specified IEEE + incumbent-order contract and all existing gates unchanged | Current defaults preserved: CPU ordinary default; Metal graph=2 default |
| **Fast** (proposed future) | New explicit selector (for example `FORTHBRAIN_METAL_CONTRACT=fast`, CLI `/contract fast`, server `--contract fast`), recorded in every report/banner/API response | Explicitly documented native-GPU arithmetic contract with declared domains and tolerance/behavior requirements; no claim of bitwise identity to CPU | Never default; explicit opt-in only |

Both contracts expose the same Forth operation-replacement and intervention
surface; engines/backends must refuse to mix contracts silently.

## 2. Qualification method for a future Fast contract

All qualification must compare Fast against the **existing Strict engine as
the reference oracle** on identical inputs, execution settings (except the
contract selector), prompt token IDs, context allocation, batch/sampling, and
state reset. The strict engine itself is not modified to support Fast.

### 2.1 Reference oracle workflow

1. Run the strict engine on a fixed qualification matrix and archive complete
   outputs: final logits (all 248,320 vocabulary entries for both supported
   Qwen models), sampled token IDs, KV cache, conv history, DeltaNet state,
   and intermediate activations at existing taps where requested.
2. Run the candidate fast engine on the same matrix; compare outputs in an
   independent script (Python or C reference) without running both engines
   concurrently on the same GPU queue.
3. For stateful tests, run sequences token-by-token and batched/prefix-reuse
   paths, comparing accumulated state and logits after every prefix.
4. Preserve all failed fixtures and limitations with shipped dispositions;
   never overwrite strict archives.

### 2.2 Required metrics (predeclared, measured on fixed fixtures)

For each model, workload length, and contract contrast, record:

- **Complete-logit errors:** elementwise max absolute error, mean absolute
  error, RMSE, and scaled-relative error against strict reference; distribution
  of ULPs / logit shift; fraction of non-finite values and class mismatches.
- **Token-distribution divergence:** before greedy selection, compute
  full-vocabulary divergence between strict and fast next-token distributions
  (for example KL, Jensen–Shannon, total variation, top-p mass overlap); report
  when sampling is greedy vs seeded.
- **Top-token and top-k agreement:** exact top-1 agreement and top-k set
  overlap for several k (for example 5/20/100) across all positions; report the
  complete distribution of discrepancies, not only average agreement.
- **Greedy and seeded generation:** exact token sequence agreement or first
  divergence position for deterministic greedy, plus matched-seed sampling
  comparisons across multiple seeds and repetition counts. Seeded comparison
  must use the same RNG/state semantics; divergent RNG consumption is reported
  as divergence, not hidden.
- **Accumulated recurrent-state error:** per-layer/per-element max/mean/scaled
  error of persistent DeltaNet state matrices and Conv1D history after fixed
  token counts and long sequences; check whether errors saturate, drift, or
  amplify. Include KV-cache error and state poisoning/canary checks.
- **Long-context stability:** test representative populated lengths (for
  example 55, 166, 547, 1352, plus a higher-capacity stress point within the
  declared context limit); compare logits, state, attention scores/probabilities,
  and performance across positions; record allocated versus populated capacity.
- **Perplexity / negative log-likelihood:** evaluate NLL on a fixed, archived
  token corpus (token IDs and model SHA-256 fixed) using teacher forcing or
  the strict reference tokenizer/tokens; report mean NLL/perplexity delta
  against strict, with confidence intervals across chunks/windows.
- **Representative language-model quality tasks:** a small fixed task suite
  (for example multiple-choice/loglikelihood comparisons, short-form
  generation with fixed prompts/seeds, instruction-following checks judged by
  deterministic reference criteria) to detect quality regressions that average
  logit error can hide. Tasks and grading rules are frozen before testing.
- **Repeated execution stability:** repeated identical runs in one process and
  fresh processes must produce identical fast outputs under the declared
  contract (deterministic kernel dispatch), and timing/output must not depend
  on prior requests or state leakage.
- **Numerical exceptional-value handling:** explicit fixtures for NaN, ±Inf,
  signed zero, subnormal inputs/results, overflow/underflow, extreme exponents,
  all-zero/credible-zero rows, and exact cancellation. Document the fast
  contract's required behavior (for example native IEEE/FTZ semantics as
  measured on the qualified GPU generation) and fail qualification on any
  mismatch with its own declared contract. The strict contract's exceptional
  behavior remains unchanged and fully supported.

### 2.3 Threshold policy (no arbitrary pass thresholds)

This proposal deliberately does **not** invent acceptance numbers to make a
candidate pass. Before implementation of any Fast mode:

1. The project owner and implementer declare the target use cases and risk
   tolerance (for example "research batch generation, tolerant of greedy-token
   divergences below X on fixed corpus" vs "strict tool-use/verification
   workflow").
2. Freeze the reference corpus/tasks, model files, seeds, sampling settings,
   and metric definitions in an experiment archive.
3. Pre-register acceptance thresholds and failure criteria **before** running
   the candidate (for example maximum greedy first-divergence rate on the fixed
   prompt set, maximum logit/NLL deltas, state drift bounds, exceptional-value
   requirements). Thresholds must be derived from the declared use-case risk
   and application requirements, not chosen post hoc from candidate results.
4. Report both pass/fail against pre-registered thresholds and full raw error
   distributions. A failure is preserved; thresholds may only be revised by a
   new, explicitly documented decision before re-testing, not silently.
5. Performance claims for Fast require same-session, rotated, warm,
   host-labelled measurements against Strict on identical configurations, with
   independence/frozen evidence per `AGENTS.md`. Fast must not be described as
   equivalent to strict bit-exact execution.
6. Fast stays opt-in until all qualification gates pass; enabling it by default
   requires a separate owner decision and release assignment, not this proposal.
   Strict remains available and unchanged even if Fast is later qualified.

## 3. Safeguards preventing state reuse across incompatible numerical modes

State reuse is a correctness hazard because KV cache, Conv1D history, and
DeltaNet recurrent matrices contain values produced by a specific numerical
contract. Reusing them across contracts would mix errors and could violate
both contracts' assumptions.

Required mechanisms for Fast implementation:

1. **Contract identity in backend execution signature.** Extend the existing
   backend execution signature (`mt-exec-id` / `op-backend-exec-id`) with an
   explicit contract ID (`strict` vs `fast`) and Fast kernel-version/config
   fields. Any change of contract or kernel implementation must alter the
   signature used by model/block/recurrent validity checks.
2. **Separate state ownership/namespace per contract.** Per-context KV and
   recurrent state metadata records the producing contract. A Strict context
   never consumes Fast state and vice versa. Either contexts are contract-tagged
   and refused on mismatch, or separate buffers are allocated per contract.
   Switching contract on an existing model must invalidate/drain and either
   reset state explicitly or require an explicit reset (do not transparently
   convert state silently).
3. **No silent migration/conversion.** If a future implementation offers
   converting state between contracts, it must be an explicit API with its own
   validation and provenance; default behavior on contract switch is full state
   invalidation and replay of the prompt (same conservative pattern as
   backend/state signature changes). Prefix reuse must fall back to full replay
   when the stored contract signature differs.
4. **Failure/cancellation cleanup.** Any fault or cancellation during Fast
   execution invalidates the affected context state exactly like the existing
   strict failure path; no partially updated state may be reused under either
   contract.
5. **Observability.** Status/diagnostics/stats must report the active contract,
   kernel set, and state contract tags; APIs and CLI banners must not display
   Strict guarantees while Fast is active. Tests must cover Strict→Fast→Strict
   roundtrips, prefix reuse rejection across contracts, and poison-canary
   isolation.

## 4. Preserving programmability in both modes

- **Forth ownership:** Both contracts remain Forth-owned orchestration:
  Forth selects contract/kernels, manages contexts/KV/recurrent state, encodes
  command buffers, owns taps/interventions and fault paths. Fast kernels are
  MSL kernels invoked through the same thin bridge interface; Forth remains the
  policy owner and Forth-authored numerical orchestration stays replaceable.
- **Replaceable operations:** All existing `op-*` deferred boundaries
  (`op-attn-cached`, `op-rmsnorm`, `op-matvec`/`op-matmul`, `op-silu-mul`,
  recurrent ops, etc.) remain replaceable in both contracts. A custom
  replacement takes precedence in its contract; signature snapshots include the
  contract ID and bound XTs so replacing an op invalidates stale state as today.
- **Taps and interventions:** Fast mode must support the same observation and
  intervention taps; interventions alter buffers and force state
  invalidation/rewrite just like strict. Tests must prove wrappers/hooks are
  not bypassed in Fast and that Strict and Fast states do not leak.
- **No contract weakening in Strict:** All existing strict kernel fixtures,
  whole-model diff gates, state units, and lifecycle tests remain mandatory.

## 5. Suggested staged qualification horizon (future assignments)

1. Define and archive fixed reference corpus/tasks/metrics and pre-register
   thresholds with owner approval.
2. Implement a small experimental Fast kernel set (for example native attention
   scores/exp/softmax/vsum and native RMSNorm) behind explicit non-default
   diagnostic selectors; no production default changes.
3. Run strict-vs-fast differential campaigns (whole-logit, greedy/seeded,
   state, long-context, exceptional) and full performance campaign; publish raw
   evidence and limitations.
4. Only after gates pass and owner authorizes, expose opt-in Fast contract with
   state-isolation safeguards and programmability validation.

## 6. Relationship to R003.G.1 findings

R003.G.1's non-production contrasts are **diagnostic information only**; they
do not qualify any approximate production path. Any Fast implementation must
follow this proposal's oracle/metric/threshold process rather than treating
isolated kernel error numbers as acceptance evidence.
