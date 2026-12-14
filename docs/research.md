# FORTHBrain Research

**The programmable neural computer.**

This document explains how FORTHBrain is used as a research instrument, what has
been demonstrated, and how to read the evidence without overstating it. The full
record is in [`../experiments/`](../experiments/); for a chronological milestone map
and additive errata index, see [`research-index.md`](research-index.md).

## 1. Research method

FORTHBrain treats numerical execution as an object of study rather than a fixed
implementation detail. A typical experiment:

1. freezes a question and acceptance criteria before evaluation;
2. records the starting commit, hardware, runtime, model digest, and numerical
   configuration;
3. compares against an independent implementation, mathematical oracle, or
   captured reference;
4. preserves raw measurements, failures, and negative results;
5. separates mathematical accuracy, reference compatibility, execution
   performance, and model behavioral quality;
6. archives reproduction commands and evidence under `experiments/`.

Independent references include:

- exact rational arithmetic and high-precision decimal oracles;
- pinned CPU `llama.cpp` / GGML revision
  `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`;
- Python/NumPy reference implementations;
- independently written verification reports.

Active build, benchmark, and test entry points write under ignored `build/` by
default. Historical scripts stored inside `experiments/` are preserved verbatim
and should be run only in a disposable export.

## 2. What the claims mean

| Dimension | Question | Typical evidence |
| --- | --- | --- |
| Mathematical accuracy | How close is an operation to exact arithmetic? | Fraction/Decimal oracles, ULP counts, RMSE |
| Reference compatibility | Does it match a pinned external implementation? | Byte identity, max absolute/relative error, cosine |
| Execution performance | How fast is it on a defined workload? | Isolated kernel timings, complete-model timings, matched buffers |
| Behavioral quality | Does model output change on a defined task? | Greedy tokens, logit margins, task scores |
| Engineering correctness | Does state/lifecycle remain valid? | Reset/replay, rebuild, cache validity, stack-depth checks |

A result in one dimension does not imply a result in another. A faster kernel is
not automatically more accurate. A bit-identical position-zero result is not a
multi-token equivalence proof. A matched greedy token is not a general behavioral
equivalence claim.

## 3. Representative results

### 3.1 Native numerical kernels

Forth-authored ARM64 NEON/SDOT kernels were developed for quantized GEMV, FP16
and BF16 projections, cached attention, Gated DeltaNet, and causal convolution.
They are registered through the modular backend system and selected explicitly.

On the tested Apple M3 Max:

- quantized and FP16/BF16 kernels were validated against portable Forth and
  independent references;
- Qwen3.5-0.8B decode moved from seconds per token in portable Forth to tens of
  milliseconds per token with native kernels;
- the native recurrent and convolution kernels were bit-identical to the
  portable reference on the tested captures;
- complete-model bounds and greedy generation were preserved.

These are workload- and hardware-specific measurements. See
[`007a-model-optimization`](../experiments/007a-model-optimization/),
[`009h-qwen-native-acceleration`](../experiments/009h-qwen-native-acceleration/),
and [`009h1-native-recurrent`](../experiments/009h1-native-recurrent/).

### 3.2 Parallel GEMV

Experiment 003A implemented a pure-Forth persistent worker pool using Gforth's
POSIX threads and hardware atomics. On the tested Apple M3 Max it:

- scaled a warm L2-resident `4096x4096` GEMV from `315.6 us` at one worker to
  `48.6 us` at eight workers (`6.49x`, `81.2%` parallel efficiency);
- reached about `128 GB/s` on a large DRAM-streaming workload at twelve workers,
  saturating the independently measured read-bandwidth ceiling;
- matched persistent multithreaded GGML within about 1% on that large streaming
  shape.

This is not a claim of general `llama.cpp` parity. The archived report includes
shape-dependent kernel preferences, concurrency hazards found and fixed, and the
full raw dataset. See
[`003a-parallel-gemv`](../experiments/003a-parallel-gemv/).

### 3.3 Activation intervention

Experiment 008 used FORTHBrain as a live neural-network instrument on
SmolLM2-135M. It observed all `30 x 1,536 = 46,080` SwiGLU intermediate
activations, discovered candidate locations on a discovery split, froze a
candidate and intervention on a dev split, and evaluated on unseen held-out
prompts.

The bounded result was a reproducible causal shift on the two-token choice-logit
metric `logit(" positive") - logit(" negative")`, with bit-exact restoration of
baseline logits. Later independent review corrected the original attribution and
withdrew the preregistered `all_5_criteria_met` claim.

The supported interpretation is narrower:

- the effect is a reproducible output-label logit bias on the tested prompts;
- multiple layer-22 elements show related effects, so this is not evidence for a
  single dedicated “sentiment neuron”;
- neutral factual statements shift in the same direction, so the effect is not
  semantically specific in the way originally suggested;
- `P(valid)` measures two-token answer-format mass, not general capability or
  coherence.

See [`008-activation-research`](../experiments/008-activation-research/), the
[scientific erratum](../experiments/008b-review-remediation/scientific-erratum.md),
and the [reporting erratum](../experiments/008d-release-blocker-closure/reporting-erratum.md).

### 3.4 Qwen hybrid recurrent execution

Qwen3.5-0.8B is a hybrid model with 24 text-trunk layers: 18 Gated DeltaNet
recurrent layers and 6 full-attention layers. FORTHBrain executes the complete
text trunk with persistent recurrent matrices, convolution history, KV state, and
token history.

The bounded validation included:

- complete 248,320-way logits from real tokens;
- exact tokenization and chat-template selection;
- greedy generation matching pinned `llama.cpp` for a six-token completion;
- prefill/step bit identity for tested prompts;
- reset/replay and rebuild from committed history;
- activation hooks and state invalidation.

See [`009g1-chat-sessions`](../experiments/009g1-chat-sessions/),
[`009g2-qwen-model-execution`](../experiments/009g2-qwen-model-execution/), and
[`009g3-qwen-generation-cli`](../experiments/009g3-qwen-generation-cli/).

### 3.5 Independent oracles and R001

R001 compared FORTHBrain's precision-preserving kernels with pinned GGML using
independent exact rational and high-precision decimal oracles. Across the `43`
archived comparisons that have both a FORTHBrain and a pinned-GGML result
against the exact oracle, FORTHBrain's portable binary64 kernels were closer to
exact arithmetic in `31`, `10` were ties within 1%, and `2` were marginal
losses; the winning comparisons range from about `1.04x` to `54,988x`. The
often-quoted `1.96x` (SwiGLU) and `43,300x` (BF16 GEMV Regime A) figures are
individual real-27B comparisons, not a range covering the suite, and the native
`fused2` Q8_0 GEMV that production binds is not established as more accurate
than pinned GGML unrepacked. These are local mathematical-accuracy measurements
of isolated operations; they do not establish improved model behavior or
complete-model accuracy. See the
[numerical accuracy erratum](../experiments/r002e-research-errata/numerical-accuracy-erratum.md).
The report separates:

- **mathematical accuracy** — distance from exact arithmetic;
- **reference compatibility** — matching a chosen external implementation;
- **performance** — measured on defined workloads;
- **behavior** — tested on a bounded prompt suite.

R001 also introduced an opt-in reference-compatible numerical profile. Under that
profile:

- 48/48 representative 27B block outputs were bit-identical to pinned
  `llama.cpp`;
- all 64 text-trunk layers, the final hidden state, and all 248,320 logits were
  byte-identical at position zero for the recorded token;
- multi-token agreement was not established;
- pure Forth F03 remains unresolved at 16/19 positions;
- a diagnostic host-`libm` substitution reached 19/19 but is not an engine
  profile.

See [`r001-numerical-fidelity`](../experiments/r001-numerical-fidelity/),
[`r001m-research-integration`](../experiments/r001m-research-integration/), and
[`r001r-independent-verification`](../experiments/r001r-independent-verification/).

### 3.6 Experimental Qwen3.8-27B

The experimental 27B path executes the validated 64-layer text trunk and excludes
the MTP block and vision projector. It is text-only, explicit opt-in, one process
per Brain, and slow on CPU.

Recorded results include:

- greedy generation of “Hello! How can I help you today?” from `Hi`, matching
  pinned `llama.cpp` for that prompt;
- a multi-turn interactive CLI conversation with the actual 27B Brain;
- 100% byte identity at position zero under the R001 reference-compatible
  configuration;
- unresolved multi-token numerical differences under the original Stage D and
  Gate E criteria.

See
[`009i2b4-qwen27b-experimental-generation`](../experiments/009i2b4-qwen27b-experimental-generation/)
and [`009i3-qwen27b-interactive-chat`](../experiments/009i3-qwen27b-interactive-chat/).

## 4. Evidence guide

Start with the report for the capability you care about, then follow its linked
raw evidence and reproduction section.

| Topic | Entry point |
| --- | --- |
| Early numerical foundations | [`001-dot-product`](../experiments/001-dot-product/), [`002-quantized-dot-product`](../experiments/002-quantized-dot-product/), [`003a-parallel-gemv`](../experiments/003a-parallel-gemv/) |
| SmolLM2 complete model | [`007-model-forward`](../experiments/007-model-forward/), [`007a-model-optimization`](../experiments/007a-model-optimization/), [`007c-kv-cache`](../experiments/007c-kv-cache/), [`007d-native-attention`](../experiments/007d-native-attention/) |
| Activation research and corrections | [`008-activation-research`](../experiments/008-activation-research/), [`008a-independent-review`](../experiments/008a-independent-review/), [`008b-review-remediation`](../experiments/008b-review-remediation/), [`008c-remediation-verification`](../experiments/008c-remediation-verification/), [`008d-release-blocker-closure`](../experiments/008d-release-blocker-closure/) |
| Engine and backend modularity | [`009a-backend-modularity`](../experiments/009a-backend-modularity/), [`009a1-backend-independent-core`](../experiments/009a1-backend-independent-core/), [`009b-public-engine-cli`](../experiments/009b-public-engine-cli/), [`009c-model-architectures`](../experiments/009c-model-architectures/) |
| Qwen hybrid model | [`009e-qwen-full-attention`](../experiments/009e-qwen-full-attention/), [`009f-qwen-gated-deltanet`](../experiments/009f-qwen-gated-deltanet/), [`009g2-qwen-model-execution`](../experiments/009g2-qwen-model-execution/), [`009g3-qwen-generation-cli`](../experiments/009g3-qwen-generation-cli/) |
| Native Qwen acceleration | [`009h-qwen-native-acceleration`](../experiments/009h-qwen-native-acceleration/), [`009h1-native-recurrent`](../experiments/009h1-native-recurrent/) |
| Experimental 27B | [`009i2b-qwen27b-complete-experimental-execution`](../experiments/009i2b-qwen27b-complete-experimental-execution/), [`009i2b3-qwen27b-multi-token`](../experiments/009i2b3-qwen27b-multi-token/), [`009i2b4-qwen27b-experimental-generation`](../experiments/009i2b4-qwen27b-experimental-generation/), [`009i3-qwen27b-interactive-chat`](../experiments/009i3-qwen27b-interactive-chat/) |
| Numerical fidelity | [`r001-numerical-fidelity`](../experiments/r001-numerical-fidelity/), [`r001m-research-integration`](../experiments/r001m-research-integration/), [`r001r-independent-verification`](../experiments/r001r-independent-verification/) |
| CLI interaction | [`009i3a-interactive-ux`](../experiments/009i3a-interactive-ux/), [`009i3a1-terminal-rendering`](../experiments/009i3a1-terminal-rendering/), [`009i3a2-autocomplete-keyboard`](../experiments/009i3a2-autocomplete-keyboard/) |
| Numerical contracts | [Q8_1 boundary contract](../experiments/008b-review-remediation/q8_1-boundary-contract.md), [Q8_1 addendum](../experiments/008d-release-blocker-closure/q8_1-contract-addendum.md), [R001.M profile contract](../experiments/r001m-research-integration/numerical-profile-contract.md) |

## 5. Reproduction

Most reports include a focused test command and a reproduction section. Typical
prerequisites are:

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1
```

Use the model and configuration recorded by the experiment. Do not compare
timings from different models, numerical modes, cache conditions, or thread
counts. Preserve raw measurements and failed attempts.

## 6. Claim discipline

FORTHBrain does not claim:

- universal superiority over `llama.cpp`, GGML, or other inference engines;
- that local mathematical accuracy automatically improves model behavior;
- that a matched greedy token establishes numerical or behavioral equivalence;
- that position-zero byte identity extends to arbitrary multi-token contexts;
- that activation interventions have universal semantic meaning;
- that planned capabilities are implemented.

Corrections and negative results are part of the record. When a claim changes,
the archive preserves the original and adds a correction rather than silently
rewriting history.
