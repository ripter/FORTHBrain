# Experiment 009I.2B — experimental complete-model execution contract

- **Status:** criteria frozen before the formal bounded runs.
- **Starting commit:** `ccb8f918b4d2f61bbd736e8bfad95e9b2fbeaada`
- **Target:** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`
  (`31,457,991,680` B, SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- **Reference:** pinned `llama.cpp`
  `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, CPU only, one thread,
  `n_batch=1` step mode for numerical captures, F32 K/V, flash attention
  disabled.
- **Authorization:** the project owner explicitly authorized this controlled
  complete-model experimental execution despite the still-failed Stage-D
  reference gate. This is not public 27B support, reference equivalence, or
  production readiness.
- **Non-claims:** no MTP, vision, GPU, API server, Brainware, training, public
  27B registration, or 262,144-context validation.

The criteria below are inherited unchanged from the 009I.1 staged plan
(`numerical-acceptance-plan.md`) and the 009I.2A/009I.2A.1/009I.2A.2 evidence.
They are not re-derived or relaxed after seeing complete-model results.

## 1. Pre-execution blocker review

The archived evidence was reviewed before the formal runs:

| Area | Archived status | Bounded-execution impact |
|---|---|---|
| Memory safety / allocation | 009I.1 allocated target-shaped state and exercised injected partial-allocation failure with clean retry; 009I.2A/2A.1/2A.2 executed actual target blocks within checked allocations. | No known blocker for a 64-token-cap CPU run. |
| Tensor layout | 009I.1 validated Q8_0 embedding rows, untied BF16 output, recurrent `48:16` mapping and the 64/1 trunk/MTP split; 009I.2A.1 validated BF16 activation conversion and output projection. | No known blocker. |
| State lifecycle | 009I.2A and 009I.2A.1/2A.2 passed recurrent, convolution, KV, reset/replay, invalidation and hook checks on actual target layers. | No known blocker. |
| Architecture | 009I.2A/2A.1/2A.2 executed actual target recurrent and full-attention blocks; 009HR.3 readiness prerequisites were implemented and independently checked. | No known structural blocker. |
| Stage C reference gate | 009I.2A failed under mode A; 009I.2A.1 resolved it with `bf16-act-reference`. Historical mode-A failure preserved. | Resolved for this path. |
| Stage D absolute bound | Still failed at layer 30 token 4 (`2.38e-3`) and layer 62 token 7 (`1.03e-2`) under the fixed `2e-3` bound, caused by a `~1e-10` DeltaNet difference amplified by `ssm_norm` onto an fp16 quantization midpoint. Relative and cosine criteria pass. | Known numerical discrepancy, not a structural blocker. |
| F03 (0.8B) | Unresolved; 19-position diagnostic still breaches at positions 9/10. | Unrelated to 27B structural execution; remains unresolved. |

No archived evidence identifies a memory-safety, tensor-layout, state-lifecycle
or architecture correctness blocker that prevents the proposed bounded run.

## 2. Experimental entry point and public guard

- The ordinary public guard in `architectures/qwen35/arch.fs` remains enabled;
  no 27B catalog registration is added.
- Experimental drivers require `FB_EXPERIMENTAL_27B=1` and validate the exact
  target profile (`q35m-validate-target-27b`) before allocation.
- The Python harness independently recomputes the full-file SHA-256, size and
  GGUF profile.
- MTP block `blk.64` is never allocated or executed. Direct calls outside
  `0..63` are rejected.

## 3. Structural and lifecycle criteria (S)

These are pass/fail independently of numerical reference compatibility.

| ID | Criterion |
|---|---|
| S1 | Exact target SHA-256, size, architecture, tensor directory and schedule. |
| S2 | All 64 text-trunk layers execute; 48 recurrent and 16 full-attention, at `3,7,...,63`. |
| S3 | No auxiliary MTP execution or allocation. |
| S4 | Every captured layer checkpoint and the final hidden row/logits are finite. |
| S5 | Dimensions: hidden 5,120; FFN 17,408; vocab 248,320; recurrent state `48×48×128×128`; conv history `48×10,240×3`; KV `16×cap×1,024`. |
| S6 | Allocation accounting matches the measured components; all state slices are in range; free/teardown leaves no ready state or live pointers and depth 0. |
| S7 | Full 248,320-element vocabulary projection, untied BF16 output weight. |
| S8 | Deterministic `reset` + replay: logits, hidden, all layer checkpoints, recurrent state, conv history and KV bytes identical. |
| S9 | Incremental continuation: sequential-step run and `q35m-prefill` run produce bit-identical final logits, hidden, state, conv and KV. |
| S10 | Operation switch invalidates persistent state; reset restores validity; an invalid token is rejected before commit; capacity exhaustion is rejected without corrupting committed state. |
| S11 | The observation hook does not change execution results. |
| S12 | Existing supported model behavior and public registration remain unchanged. |

A structural failure stops the relevant workload and is reported as such.

## 4. Numerical criteria (N) — inherited unchanged

Metrics per vector, candidate `x`, reference `r`:

- `max_abs = max_i |x_i-r_i|`
- `row_rel = max_i |x_i-r_i| / max(|r_i|,1e-12)`
- `cos = <x,r> / (||x|| ||r||)`
- top-1 and top-5 with top-1 margin `logit[1]-logit[2]` and top-5 boundary
  margin `logit[5]-logit[6]`.
- Tie threshold `max(1e-3, 1e-3*|top1|)`. A token-order difference at or below
  the threshold is reported as a numerical tie, not agreement or disagreement.

| Gate | Quantity | Max abs | Relative | Cosine | Token rule |
|---|---|---:|---:|---:|---|
| E | final hidden | `1.0` | `0.04` | `0.999` | — |
| E | full logits | `1.0` | `0.05` | `0.999` | top-1 exact above tie; top-5 set exact above boundary tie |
| F | final RMSNorm vs independent double reference | exact (isolated) | — | — | — |
| F | full logits vs independent BF16 row projection | exact (isolated) | — | — | top-1/top-5 recorded |
| G | every selected position: hidden/logits | E bounds | E bounds | E bounds | E rule |
| G | recurrent state | `5e-3` | `1e-3` | `0.9999` | — |
| G | conv history | `1e-3` | `1e-3` | `0.9999` | — |
| H | prefill vs step, reset/replay | exact bytes | — | — | — |
| I | greedy generation ≤16 tokens | per-step logits reported | — | — | divergence only accepted below tie threshold |

Local Stage-B/C/D bounds are not re-opened as acceptance gates. The known
Stage-D failures and F03 remain recorded as unresolved. A numerical failure is
not reclassified as structural without independent evidence of a concrete
execution defect.

## 5. Numerical configurations

| ID | BF16 activation | RMSNorm | Q8 GEMV | SSM / attention | Use |
|---|---|---|---|---|---|
| `RC` | `bf16-act-reference` | `rms-norm-f32-ggml` | `gemv-q8_0-q8_0-ggml` | portable | primary reference comparison |
| `PP` | `bf16-act-preserve` | `rms-norm-f32` | `gemv-q8_0-q8_0-scalar` | portable | bounded precision-preserving comparison |

`RC` is the initial configuration because its contracts were verified against
pinned GGML in 009I.2A.1/2A.2. The active implementation of every operation is
recorded in `active-numerical-operations.json`. Native acceleration is used only
where a bit-identical contract is already validated; it is reported separately
and does not replace the primary comparison.

## 6. Workloads

1. **Single token:** token `760`, position 0, all 64 layers, final norm,
   248,320 logits, all layer checkpoints.
2. **Nine-token teacher-forced sequence:** `760 3841 13477 37550 33075 888 279
   15217 5388`, positions `0..8`, per-token logits at every step, selected
   layer checkpoints, final recurrent state/conv/KV.
3. **Prefill vs step and reset/replay** on the same nine tokens.
4. **Generation smoke test:** user message `Hi`, thinking disabled through the
   existing `qwen38-27b` chat serializer, greedy sampling, at most 16 tokens,
   identical prompt token IDs on both sides.
5. **Precision-preserving comparison:** one token (and a short bounded run if
   practical) under `PP`; reported, not required to pass the E bounds.

Context cap: 64. One worker. CPU only.

## 7. Stop and disposition rules

Stop and report rather than widening a bound if:

1. target identity or profile mismatches;
2. any layer outside `0..63` or MTP is executed;
3. a non-finite value appears;
4. state/cache accounting or position ordering is inconsistent;
5. allocation or teardown is unclean;
6. a structural criterion fails;
7. a numerical gate fails after the result was observed.

Ordinary known reference-rounding differences are not structural blockers.
Completion conditions: **A** complete execution, logits and bounded generation
succeed; **B** complete execution succeeds but a concrete generation or
state-lifecycle blocker remains; **C** a demonstrated structural, memory,
architecture or numerical blocker prevents safe meaningful execution.

## 8. Evidence and preservation

- Formal results are archived under this experiment directory.
- Large captures and binaries stay under ignored `build/009i2b/`.
- Historical experiment archives are checked byte-for-byte against the starting
  commit; they are not modified.
- No model weights or generated binaries are committed.
- The pre-contract exploratory smoke run is recorded in `investigation-log.md`;
  it did not change any criterion.
