# 27B numerical acceptance plan (pre-execution gates)

This plan is fixed **before** any target transformer layer is executed. It
distinguishes execution-matched local comparisons from accumulated full-model
comparisons. Passing a local gate does not imply a full-model pass, and no 0.8B
accumulated bound is transferred without the scaling and evidence rules below.

## 0. Common rules

For a reference vector `r` and candidate `x`, both finite:

- `max_abs = max_i |x_i - r_i|`
- `row_rel = max_i |x_i - r_i| / max(|r_i|, 1e-12)`
- `cos = <x,r> / (||x|| ||r||)`
- top-1 token and top-5 set are reported with the **top-1 margin**
  `logit[top1] - logit[second]` and the **top-5 boundary margin**
  `logit[5th] - logit[6th]`.

A token-order comparison is only counted when the relevant margin exceeds
`max(1e-3, 1e-3 * |top1|)`. Otherwise the result is reported as a numerical tie,
not as agreement or disagreement.

Every stage records:

- exact model SHA-256 and tensor shapes;
- input token IDs, positions, cache length and state length;
- selected operation bindings (portable/native, RMSNorm rounding mode);
- reference revision and CPU options;
- whether values are bit-identical or only numerically bounded;
- raw output paths and hashes.

A failed bound stops the stage. The bound is not adjusted after observing the
result. Any new bound requires a new, predeclared experiment.

## A. Input embedding

- 11 actual rows: first, last, ordinary, and the three special-token IDs.
- Row offsets must equal `token_id * 5440`.
- Decoded F32 values must be **bit-identical** to independent Python Q8_0
  decoding (FP16 scale × signed int8, binary32 store).
- Synthetic blocks must include zero, negative and positive signed lanes and
  must be bit-identical.
- Invalid IDs `-1`, `248320`, `1000000000` must raise before any read.
- **Gate:** exact byte/value equality; any mismatch stops.

Status in 009I.1: **pass** (see `embedding-correctness-results.json`).

## B. First recurrent transformer block (`blk.0`)

Compare against pinned CPU llama.cpp using the actual predecessor embedding and
identical position/cache setup:

- pre-norm activation;
- QKV projection, gate projection, beta/alpha projections;
- convolution output and committed history;
- per-head q/k L2-normalized values;
- DeltaNet output before gating, gated output, `ssm_out` projection;
- residual, post-attention norm, FFN gate/up/SwiGLU/down;
- block output and recurrent state after the step.

Initial local ceilings (justified by the identical operation contract and the
009F/009H.1 local evidence, not by the 0.8B accumulated logits):

| Quantity | Max abs | Row-relative | Cosine |
|---|---:|---:|---:|
| Block output | `2e-3` | `1e-3` | `0.9999` |
| Recurrent state | `5e-3` | `1e-3` | `0.9999` |
| Conv history | `1e-3` | `1e-3` | `0.9999` |
| Intermediate projections | `2e-3` | `1e-3` | `0.9999` |

If the target activation RMS exceeds twice the 0.8B layer-0 RMS, the bound is
re-derived from the observed dynamic range **before** the block is scored; the
0.8B number is not silently reused. Portable and native SSM must agree
bit-for-bit on the same buffers; that is reported separately from the
llama.cpp comparison.

**Stop:** any shape/state-accounting mismatch, non-finite value, portable/native
SSM disagreement, or a bound failure. Archive the first failing tensor.

## C. First full-attention block (`blk.3`)

- Q/gate split, per-head Q/K RMSNorm, RoPE phases and rotated Q/K;
- K/V slot writes at the first position and after several positions;
- causal GQA scores, softmax, gated attention, output projection;
- residual, post-attention norm and FFN;
- block output.

Predeclared attention-stage bounds:

| Quantity | Max abs | Row-relative | Cosine |
|---|---:|---:|---:|
| Q/K after RoPE | `1e-3` | `1e-3` | `0.99995` |
| Attention output | `2e-3` | `1e-3` | `0.9999` |
| Block output | `2e-3` | `1e-3` | `0.9999` |
| K/V cache slots | exact FP32 bytes for the same operation | — | — |

**Stop:** position/cache-length mismatch, non-increasing positions, missing
slot, non-finite value, or bound failure.

## D. Representative middle and late blocks

Select at least one recurrent and one full-attention block in the middle and one
near the end (for example `blk.31` and `blk.62`/`blk.63`). Use the actual
predecessor activation from the reference prefix, not embeddings substituted at
a later layer.

- Same per-stage quantities and bounds as B/C.
- Report the error growth from B/C to D; if a late block exceeds the B/C bound,
  stop and record the first boundary rather than loosening the gate.
- **Gate:** all selected blocks pass their local bounds and state/history
  accounting.

## E. Complete single-token text-trunk execution

Run all 64 trunk layers for one teacher-forced token, with MTP excluded.

Predeclared accumulated starting ceilings (not a transfer of the 0.8B values;
they are widened for 64 layers and are ceilings, not substitutes for B–D):

| Quantity | Max abs | Row-relative | Cosine |
|---|---:|---:|---:|
| Final hidden row | `1.0` | `0.04` | `0.999` |
| Full vocabulary logits | `1.0` | `0.05` | `0.999` |
| Top-1 | exact when margin qualifies | — | — |
| Top-5 | set equality when boundary margin qualifies | — | — |

The report must include the observed local-stage errors and the accumulated
error, so any widening is attributable. The historical 0.8B 009G.2 ceilings
(`0.5`, `0.03`, `0.9995` logits; `0.5`, `0.02`, `0.9995` hidden) remain
unchanged as 0.8B evidence.

**Stop:** any non-finite value, top-1 disagreement above the margin rule,
state/cache accounting mismatch, or bound failure.

## F. Complete vocabulary projection

Already isolated in 009I.1 on real target weights:

- final RMSNorm bit-identical to the independent double-precision reference;
- full 248,320-logit vector bit-identical to independent BF16 row projection;
- output tensor distinct from the embedding tensor; no tied fallback;
- top-1 and top-5 set recorded with margins.

Status: **pass** for the isolated real-weight workload
(`output-projection-results.json`). The same gate is repeated after stage E
with the actual final hidden row.

## G. Short multi-token hybrid state

Use a short teacher-forced sequence (at least 6 tokens) that crosses more than
one convolution window and writes multiple KV slots.

- Compare logits and final hidden row at every selected position.
- Compare per-layer conv history and recurrent state at the end.
- Compare KV slot contents and position tables.
- Same numerical bounds as E; state/history use the B bounds.
- **Gate:** every position passes, not only the last.

## H. Incremental continuation and reset/replay

- Prefill + step vs a single prefill of the same IDs: bit-identical logits,
  hidden rows, state, conv history and KV slots in the same mode.
- `reset` + replay: bit-identical to the first run.
- Failed continuation: committed length, token history and state boundary
  unchanged; pending token is not committed; retry after `rebuild` is
  deterministic.
- Partial allocation failure: no ready state, no live pointers, depth 0, clean
  retry.
- **Gate:** any replay difference or state leak stops the stage.

## I. Independent generation agreement

- Teacher-forced logits over a short fixed token sequence.
- Greedy generation for at most 16 tokens against the pinned reference.
- Report per-step top-1, top-5, margins and logit errors.
- A generation divergence is accepted only if the top-1 margin at the
  divergence step is below the tie threshold; otherwise it is a failure.
- **Gate:** no unexplained divergence; no claim beyond the validated sequence
  length, CPU mode, one worker and the explicit context cap.

## F03 preservation

The 0.8B F03 finding is **not resolved** by this plan. The historical
19-position failures (absolute and cosine bounds; native per-position relative
failure at position 9; top-5 disagreements) remain recorded evidence. The 27B
run must produce its own position-by-position comparison; it may not cite the
0.8B pass/fail status as a substitute.

## Explicit stop conditions

1. Model identity, metadata, tensor shape, storage type or extent mismatch.
2. MTP tensor included in trunk execution, validation or state allocation.
3. Non-finite activation, logit or state value.
4. State/history/KV accounting mismatch or position-order violation.
5. Portable/native SSM disagreement on identical buffers.
6. Local stage exceeds a predeclared bound, or a later stage exceeds the
   earlier local bound without a predeclared explanation.
7. Top-1/top-5 disagreement above the margin rule.
8. Reset/replay or failed-transaction state leak.
9. Any attempt to relax a bound after seeing the result.
