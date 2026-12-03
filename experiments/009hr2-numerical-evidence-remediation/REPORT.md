# Experiment 009HR.2 — Numerical validation and evidence remediation

- **Starting commit:** `a352cfc12086337b237591f63db38dcdf71bb469`
- **Final archive commit:** this commit
- **Model assistant used:** DeepSeek Flash Latest (`openrouter`, `~deepseek/deepseek-flash-latest`); no Claude or Anthropic model was used
- **Reference Brain (executed):** `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, SHA256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
- **Target Brain (metadata and synthetic dimensions only; not executed):** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- **Pinned reference:** `llama.cpp` `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU only)
- **Development duration:** approximately 6 hours 5 minutes

**Result: complete for the scoped remediation.** Seven validation defects were
confirmed and corrected in active tooling: the convolution stride, the missing
final convolution state, the layer-4 predecessor input, floating-point equality
described as bit identity, final-position-only complete-model comparison,
pre-SiLU rounding in the convolution oracle, and swapped A/B/C/D labels. New
synthetic and captured-input evidence was collected. The corrected evidence
supports byte-identical portable/native recurrent execution on the sampled
layers and all-position byte equality between the complete-model configurations.
It does **not** support complete numerical parity: the extended 19-position
absolute/cosine failures remain, native execution also breaches the per-position
relative bound at position 9, and an intermediate-hidden observation at position
2 exceeds the final-position hidden bound. No implementation code was changed.

---

## 1. Git and scope

The starting tree was clean at `a352cfc`. Historical archives were not modified.
No 27B execution, new kernel, new architecture, API server, Brainware, GPU path,
autotuner change, training or model download was performed.

## 2. Corrected validation defects

| ID | Defect | Correction | Evidence |
|---|---|---|---|
| V01 | Conv-history stride derived from `ssm.inner_size` | Use `conv_dim = 2*n_k*s_k + n_v*s_k` and the true slot offset | `convolution-history-results.json` |
| V02 | Final committed conv history never compared | Decode one extra reference token to expose `t=N`; compare final history | `convolution-history-results.json` |
| V03 | Layer-4 validation fed token embeddings | Capture and feed the actual `l_out-3` | `recurrent-state-results.json` |
| V04 | FP numerical equality called bit-identical | Compare raw bytes separately from numeric equality | `native-equivalence-results.json` |
| V05 | Complete-model comparison only used the last position | Compare hidden/logits at all five positions | `complete-model-comparison-results.json` |
| V06 | Conv oracle rounded raw to F32 before SiLU | Evaluate SiLU from binary64 and round once | `independent-oracle-results.json` |
| V07 | A/B/C/D labels swapped for B and C | A portable/portable; B native-delta/portable-conv; C portable-delta/native-conv; D native/native | `complete-model-comparison-results.json` |

The archived 009H.1 helpers with these defects (`compare-layers-009h1.py`,
`check-complete-009h1.py`) were left byte-for-byte untouched. Corrected active
tests and new tools replace their role.

## 3. Independent mathematical references

The corrected oracle uses explicit accumulation/rounding order rather than NumPy
reductions. It covers nonzero initial state, multiple recurrent steps,
convolution rollover, unaligned dimensions, kernel sizes 1/2/3/4/5/8, a 27B
`conv_dim` of 10240, and `48:16` recurrent expansion.

| Case family | Cases | Result |
|---|---:|---|
| Convolution | 8 | portable vs oracle `max_abs 0.0`, history `0.0` |
| DeltaNet | 5 | portable vs oracle `max_abs 0.0`, state `0.0` |
| Analytic zero-state update | 5 | every state entry exactly `6.0` |
| Legacy pre-SiLU oracle | all conv cases | differs by up to `2.384e-7` |

The pinned source uses `iq1 = iv1 % neq1` and `ik1 = iv1 % nek1`, confirming the
modulo head mapping. Q8_0 tie behaviour is documented: ARM64 NEON is
half-to-even; scalar `roundf` is half-away-from-zero.

## 4. Actual captured recurrent inputs

Layers 0, 4, 17 and 22 were fed their actual preceding-layer hidden states over
all 23 selected positions, plus one extra token for the final convolution state.

| Layer | Preceding input | State max abs | Conv history max abs | Final conv max abs | Block output max abs |
|---:|---|---:|---:|---:|---:|
| 0 | `model.input_embed` | 5.960e-7 | 2.861e-6 | 1.907e-6 | 1.593e-4 |
| 4 | `l_out-3` | 4.768e-6 | 1.526e-5 | 2.861e-6 | 1.788e-7 |
| 17 | `l_out-16` | 8.345e-7 | 5.722e-6 | 3.815e-6 | 5.990e-6 |
| 22 | `l_out-21` | 7.153e-7 | 5.722e-6 | 3.815e-6 | 8.952e-6 |

All are within the established bounds (state `5e-3`, conv `1e-3`, block `2e-3`).
Convolution inputs, outputs, complete histories, DeltaNet inputs, recurrent
matrices, recurrent outputs, gated outputs and block outputs are in
`recurrent-state-results.json` and `convolution-history-results.json`.

### Native equivalence on identical inputs

For all four layers, every stage, every state token and every history token has
**zero byte differences** between portable and native execution. The result is
reported as byte equality, not inferred from a floating-point maximum.

## 5. Complete-model comparison at every position

Five positions, four kernel configurations plus a four-worker run:

- All five positions pass the unchanged logit bounds, top-1 and top-5 set.
- The final position passes the final-hidden bound.
- A/B/C/D/D4w hidden and logit bytes are identical at all five positions.
- Corrected labels are A portable/portable, B native-delta/portable-conv,
  C portable-delta/native-conv, D native/native.

One observation is reported separately: at intermediate position 2 the final
hidden metric is `max_abs 0.5437`, `max_rel 0.0251`, cosine `0.9995436`. This
exceeds the final-position 009G.2 hidden bound if that bound is applied per
position. The historical bound was final-position-only, so it is not retroactively
turned into a new test assertion; it is listed in `remaining-findings.md`.

## 6. Extended numerical discrepancy (F03)

The four modes reproduce the archived s19 logits byte-for-byte. Top-1 remains
19/19, but the extended checks still fail:

| Mode | Top-5 | Max abs | Per-position max rel | Min cosine | Abs > 0.5 | Cosine < 0.9995 |
|---|---:|---:|---:|---:|---|---|
| fully portable default | 18/19 | 0.8200722 | 0.0294152 | 0.9980788 | 6, 9, 10 | 6, 8, 10 |
| fully portable + GGML norm | 18/19 | 0.7651832 | 0.0284949 | 0.9989243 | 6, 9, 10 | 6, 10 |
| native default | 17/19 | 0.7105584 | 0.0322922 | 0.9984040 | 6, 7, 9, 10 | 6, 10 |
| native + GGML norm | 17/19 | 0.7409897 | 0.0336752 | 0.9988669 | 6, 7, 9, 10 | 6, 10 |

Corrected percentages and reporting:

- fully portable -> GGML-matched norm removes **6.693%** of peak absolute error,
  not 13.4%;
- portable -> native removes **13.354%** (the source of the 13.4% figure);
- native default -> native+GGML norm makes the peak worse by **4.283%**;
- native per-position `max_rel` is `0.032292` (position 9 fails `0.03`), while
  the global-denominator value is `0.023108`;
- native top-5 set is **17/19** (positions 12 and 16), not 18/19.

The first divergence is confirmed at `blk.0.attn_norm` (`4.768e-7`) with a
byte-identical embedding. The token-9 block-21 fp16 scale flip (`0x25f4` to
`0x25f5`) is real, but the block amax is global index **679** (lane 7), not
element 672. Element 672 differs by one ULP but is not the amax. Re-quantizing
the reference block under either scale changes **0** int8 lanes, and no block at
token 9 changes quants, so the proposed causal role of that flip is **not
demonstrated**. See `extended-numerical-discrepancy-results.json` for the
observed/demonstrated/hypothesis/unresolved split.

## 7. Claim verification

`claim-verification-matrix.md` covers 23 claims from 009F, 009H and 009H.1.

- Fully supported after correction: pinned batch/step byte identity; sampled
  block/state/conv parity; Q8 packing rows; 19/19 top-1 with extended failures;
  first RMSNorm divergence; 13.4% native peak reduction; synthetic native
  DeltaNet parity; actual conv weights; multi-token native byte parity; all
  complete-model configuration byte equality; 27B modulo mapping; archive
  integrity.
- Qualified: execution-matched Python reference, replay, native FP16/BF16
  universality, complete-model bounds, "every intermediate" wording.
- Contradicted/corrected: element-672 causal claim, 13.4% GGML-norm claim,
  native `0.0289`/18-of-19 claim.
- Not evaluated: SiLU hook coverage.

## 8. Deferred findings

Worker-pool abort/release protocol, arbitrary mutable hook-policy invalidation,
SiLU coverage, full 27B compatibility and general refactoring remain deferred.
No new implementation defect was found; no implementation reproducer was needed.

## 9. Regression and archive integrity

- Focused suites: 53/53 passed.
- Broad unittest discovery: **175/175 passed** (171 prior + 4 new), 800.5 s.
- Historical archives: 630 tracked experiment files match their starting-commit
  Git blobs; 30 stored 009H.1 SHA-256 values match.
- Manifest SHA-256: `bf54460fc2d0cc33dcb3c6d1073c828fc219bd82e1a0d569ea6dbc366b4a8ca5`.

Passing software tests is **not** presented as numerical parity. The separate
acceptance table above records the remaining failures.

## 10. 27B readiness

The 27B model was **not executed**. Synthetic 27B convolution and `48:16`
recurrent arithmetic pass the corrected oracle exactly, the modulo mapping is
confirmed from pinned source, and the Q8 scratch requirement is known. Actual
27B forward parity, memory, long context and latency remain unestablished. The
27B guard should remain.

## 11. Reproduction

```sh
python3 experiments/009hr2-numerical-evidence-remediation/tools/synthetic_oracle.py \
  --output experiments/009hr2-numerical-evidence-remediation/independent-oracle-results.json
python3 experiments/009hr2-numerical-evidence-remediation/tools/actual_capture_validation.py \
  --outdir experiments/009hr2-numerical-evidence-remediation
python3 experiments/009hr2-numerical-evidence-remediation/tools/complete_model_all_positions.py \
  --output experiments/009hr2-numerical-evidence-remediation/complete-model-comparison-results.json
python3 experiments/009hr2-numerical-evidence-remediation/tools/extended_discrepancy.py \
  --output experiments/009hr2-numerical-evidence-remediation/extended-numerical-discrepancy-results.json
python3 experiments/009hr2-numerical-evidence-remediation/tools/archive_integrity_009hr2.py
python3 -m unittest discover -s tests -v
```

## 12. Deliverables

- [REPORT.md](REPORT.md)
- [environment.json](environment.json)
- [finding-disposition.json](finding-disposition.json)
- [corrected-validation-contract.md](corrected-validation-contract.md)
- [independent-oracle-results.json](independent-oracle-results.json)
- [recurrent-state-results.json](recurrent-state-results.json)
- [convolution-history-results.json](convolution-history-results.json)
- [native-equivalence-results.json](native-equivalence-results.json)
- [complete-model-comparison-results.json](complete-model-comparison-results.json)
- [extended-numerical-discrepancy-results.json](extended-numerical-discrepancy-results.json)
- [claim-verification-matrix.md](claim-verification-matrix.md)
- [regression-results.json](regression-results.json)
- [investigation-log.md](investigation-log.md)
- [remaining-findings.md](remaining-findings.md)
- [target-27b-readiness.md](target-27b-readiness.md)
- [next-experiment.md](next-experiment.md)
- Corrected tools in [tools/](tools/) and raw logs/results in [evidence/](evidence/).
