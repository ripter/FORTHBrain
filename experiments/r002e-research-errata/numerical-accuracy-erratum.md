# R002.E Erratum — R001 local numerical accuracy claim

**Status:** erratum against current documentation (`README.md`,
`docs/research.md`). Historical experiment archives are unchanged; this document
is the correction record, and the current documents now carry the corrected
wording and point here.

- **Correcting experiment:** `R002.E` (starting commit
  `bca6d3c81ebf34e6d8a231ddf1fc5a586d7f7459`)
- **Evidence:** `R002.V` independent recomputation
  (`experiments/r002v-claims-verification/evidence/r001-ratio-recomputation.txt`),
  produced by
  `experiments/r002v-claims-verification/tools/recompute_r001_ratios.py` from the
  archived raw measurements in
  `experiments/r001-numerical-fidelity/r001_1_oracle/r001_1_results.json`.
- **Prior independent qualification:** `experiments/r001r-independent-verification/claim-verification.md`
  already classified this claim as *Qualified* and stated that
  "`1.96×–43,300×` is a selection of results, not a range covering the suite".
  The current documentation had not been updated to carry that qualification.

## 1. What was claimed

`README.md` and `docs/research.md` stated that FORTHBrain's default kernels
"showed lower local numerical error on every evaluated operation family, by
factors from about `1.96x` to `43,300x`".

## 2. What the archived evidence supports

Recomputing `ratio = ggml_rmse / forth_rmse` for every comparison in the archived
R001.1 results that has both a FORTHBrain precision-preserving result and a
pinned-GGML result against the independent exact oracle gives:

| Bucket | Count |
|---|---:|
| Evaluated comparisons | **43** |
| FORTHBrain lower error (`ratio > 1.01`) | **31** |
| Tie within 1% | **10** |
| GGML lower error (`ratio < 0.99`) | **2** |

Observed winning comparison range: **approximately `1.04×` to `54,988×`**
(minimum `1.038×`, DeltaNet state on 27B L62 t7; maximum `54,987.76×`, BF16
GEMV Regime A on the synthetic case).

The two published endpoints are real individual comparisons, not the extremes of
the evaluated set:

| Published endpoint | Archived comparison | Ratio |
|---|---|---:|
| `1.96x` | SwiGLU, real 27B activations | `1.957×` |
| `43,300x` | BF16 GEMV Regime A, real 27B `blk.3.attn_q` | `43,294×` |

Eleven further wins fall below the published minimum (for example RMSNorm on
27B `attn_norm` `n=5120` at `1.166×`, DeltaNet state on 27B L30 t4 at `1.261×`,
and the composed D1 pipeline at `1.003×`), and three rows exceed the published
maximum.

## 3. Individual comparisons versus operation-family conclusions

The `43` rows are individual (operation, workload, regime, implementation-pair)
comparisons. They do not support a single per-family factor, and they do not
support "every evaluated operation family" without qualification:

- **Ties (10).** All Q8_0 GEMV Regime A comparisons are ties within 1%: with
  already-quantized activations every implementation carries the same
  activation-quantization error (`1.173e-3` RMSE on the real 27B case), so the
  arithmetic difference is not measurable there. The composed D1 pipeline is
  `1.003×`. The native `fused2` Q8_0 GEMV versus pinned GGML *unrepacked* on
  real 27B data is `0.9944×`, i.e. a tie within 1%.
- **Marginal losses (2).** The native `fused2` Q8_0 GEMV in Regime B on the
  synthetic case is `0.977×` versus GGML repacked and `0.957×` versus GGML
  unrepacked.
- **Family-level statement that does hold.** On every operation family where the
  two implementations differ materially, FORTHBrain's *portable binary64*
  kernels are closer to the exact oracle than pinned GGML: RMSNorm, Q8_0 GEMV
  Regime B (`6.76×–10.73×`), BF16 GEMV Regime A, DeltaNet output, gated
  recurrent norm, SwiGLU, and the FP32 dot reduction.

## 4. Portable binary64 execution versus production native execution

The accuracy leadership in the archive belongs to the **portable binary64**
kernels, not to the native kernels that production binds:

| Q8_0 GEMV, Regime B, real 27B `ssm_out` | RMSE | Note |
|---|---:|---|
| FORTHBrain portable scalar binary64 | `3.45e-9` | `0 ULP`, 100% exact RNE |
| FORTHBrain native `fused2` | `2.34e-8` | production binding for Q8_0 GEMV |
| pinned GGML unrepacked | `2.33e-8` | |
| pinned GGML repacked `4x8` | `3.70e-8` | |

It is therefore **not established** that the native `fused2` Q8_0 GEMV is more
accurate than pinned GGML unrepacked; on the archived data it is a tie within 1%
on real 27B inputs and marginally worse on the synthetic case. Any statement
about "FORTHBrain's default kernels" must say which execution path it means.

## 5. Scope limits

These are local mathematical-accuracy measurements of isolated operations
against an exact oracle on specific captured inputs. They do **not** establish,
and must not be read as establishing:

- improved model intelligence, behavioural quality, or task performance;
- improved complete-model accuracy;
- superiority over `llama.cpp`, GGML, or any other inference engine;
- correctness for input ranges, shapes, or platforms outside the tested set.

`R001.R` additionally records that a `0 ULP` result means agreement with
correctly rounded binary32, not zero error against the exact real value.

## 6. Corrected wording

The current documents now use the following replacement text (README "Research
highlights" and `docs/research.md` §3.5):

> R001 compared FORTHBrain's precision-preserving kernels with pinned GGML using
> independent exact rational and high-precision decimal oracles. Across the `43`
> archived comparisons that have both a FORTHBrain and a pinned-GGML result
> against the exact oracle, FORTHBrain's portable binary64 kernels were closer
> to exact arithmetic in `31`, `10` were ties within 1%, and `2` were marginal
> losses; the winning comparisons range from about `1.04x` to `54,988x`. The
> often-quoted `1.96x` (SwiGLU) and `43,300x` (BF16 GEMV Regime A) figures are
> individual real-27B comparisons, not a range covering the suite. The native
> `fused2` Q8_0 GEMV that production binds is not established as more accurate
> than pinned GGML unrepacked. This is a local mathematical-accuracy result on
> isolated operations; it is not a claim about model behaviour, complete-model
> accuracy, or superiority over any other engine. See
> [`experiments/r002e-research-errata/numerical-accuracy-erratum.md`](experiments/r002e-research-errata/numerical-accuracy-erratum.md).

## 7. What is unchanged

- All historical experiment archives, including `r001-numerical-fidelity`,
  `r001m-research-integration`, `r001r-independent-verification`,
  `r002s-m3-max-optimization-spike`, `r002p-hardware-research-preparation`,
  `r002v-claims-verification`, and `r002b-benchmark-round`, are preserved
  byte-for-byte (verified by `tools/verify_archives.py`).
- No numerical contract, kernel, or default was modified.
- The underlying R001 measurements are not disputed; only the summary claim in
  current documentation was overstated.

## 8. Reproduction

```sh
python3 experiments/r002v-claims-verification/tools/recompute_r001_ratios.py
```

The tool reads only the archived raw JSON and prints the per-row table, the
bucket counts, the win range, and the tie/loss lists reproduced above.
