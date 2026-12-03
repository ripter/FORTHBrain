# 009I.2B.3A — Complete-model numerical acceptance metric review

**Recommendation:** Retain the frozen Gate E failure. For future experiments, use maximum absolute error and normalized L2 together for accumulated numerical comparisons, and use logit margins and distribution distances for behavioral comparisons. Keep architectural and state checks as independent gates. Worst elementwise relative error remains useful for diagnosis and for local operations with a meaningful coordinate scale; it should not be the primary stop rule for accumulated complete-model vectors.

## Evidence and frozen result

Starting commit `74fef904d0f7154fc44f1caf47beecd3e35a59cf`. Review by `openai/gpt-6.2-sol` (GPT-6.2 Sol). The evidence is one teacher-forced token, `760` at position `0`, on Qwen3.8-27B-UD-Q8_K_XL. The [previous report](../009i2b3-qwen27b-multi-token/REPORT.md) records the model SHA-256 and capture settings, including the single-worker FORTHBrain recovery and CPU-only, one-thread llama.cpp revision `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` with F32 K/V and flash attention disabled.

The review read the original final hidden row and all 248,320 logits from `build/009i2b/recovery-complete-p933gdmk` and `build/009i2b3/reference-T1zsag/t0`. All four rows match their archived SHA-256 digests and have the expected widths and finite values. Both reference rows also match the older independent `build/009i2b/cap1/t0` capture byte for byte. All 66 recovered FORTHBrain row digests and all six reference source/binary digests verified. No inference was required.

The [frozen comparator](../009i2b3-qwen27b-multi-token/compare_single.py) converts little-endian FP32 to FP64, computes `d_i = |x_i-r_i|`, then takes `max_i[d_i / max(|r_i|, 1e-12)]`, with each denominator evaluated at its own index. The limits are `0.04` hidden and `0.05` logits. This is distinct from `max(d) / max(|r|)`, which is `0.00166253` hidden and `0.00498319` logits. The original comparator returned exit `1` and reproduced [the archived JSON](../009i2b3-qwen27b-multi-token/reference-comparison.json) byte for byte. The original gates and dispositions are unchanged: Gate E failed; Stage D remains failed and F03 remains unresolved.

## Vector results

All quantities use FP64 arithmetic on the saved values. Normalized L2 is `||x-r||₂ / ||r||₂`, equivalent to RMSE divided by reference RMS. Relative errors below are ratios, not percentages.

| Quantity | Final hidden (5,120) | Full vocabulary logits (248,320) |
|---|---:|---:|
| Reference RMS | 1.97353 | 4.90772 |
| Maximum absolute error | 0.0508689880 | 0.0756464005 |
| Mean absolute error | 0.0075985216 | 0.0077809366 |
| RMSE | 0.0095576886 | 0.0098688973 |
| Normalized L2 | 0.0048429315 | 0.0020108905 |
| Cosine similarity | 0.9999882746 | 0.9999979849 |
| Maximum frozen relative error | **48.8417848** | **4,129.4877079** |
| Entries above frozen relative limit | 559 (10.92%) | 2,190 (0.882%) |

Percentiles linearly interpolate at `(n−1)p/100` in the sorted arrays. Every coordinate participates. Frozen-relative percentiles use the same `1e-12` floor as the maximum; [metric-analysis.json](metric-analysis.json) also gives diagnostics at explicitly larger floors, with no alternate pass/fail disposition.

| Percentile | Hidden absolute | Logits absolute | Hidden relative | Logits relative |
|---|---:|---:|---:|---:|
| 0 | 1.70991e-6 | 0 | 1.43563e-6 | 0 |
| 50 | 0.00640368 | 0.00646925 | 0.00692508 | 0.00149132 |
| 90 | 0.01563740 | 0.01620150 | 0.04337614 | 0.00504447 |
| 95 | 0.01847447 | 0.01952316 | 0.09128299 | 0.00864733 |
| 99 | 0.02446534 | 0.02643129 | 0.48693843 | 0.04379542 |
| 99.9 | 0.03580002 | 0.03522659 | 3.85207421 | 0.43667270 |
| 99.99 | 0.04531636 | 0.04396286 | 30.85645021 | 3.53153847 |
| 100 | 0.05086899 | 0.07564640 | 48.84178482 | 4,129.48770787 |

### Which elements failed?

Indices are zero-based hidden coordinates or token IDs. [The detailed outlier file](worst-relative-error-elements.json) lists the ten worst ratios in each vector and the distinct maximum absolute-error elements (hidden `471`, vocabulary `96261`).

| Row | Index | llama.cpp | FORTHBrain | Absolute difference | Frozen relative |
|---|---:|---:|---:|---:|---:|
| Hidden | 4699 | +0.000300501153 | +0.014977513812 | 0.014677012659 | 48.841784824 |
| Hidden | 2306 | −0.000700840959 | +0.008905807510 | 0.009606648469 | 13.707315963 |
| Hidden | 2015 | −0.002764032222 | +0.018252702430 | 0.021016734652 | 7.603650378 |
| Logits | 33439 | +0.000002813544 | −0.011615680531 | 0.011618494074 | 4,129.487707870 |
| Logits | 90072 | +0.000051580893 | −0.009131980129 | 0.009183561022 | 178.041914884 |
| Logits | 28115 | −0.000194838241 | +0.021092165262 | 0.021287003503 | 109.254750738 |

The smallest reference magnitude in **each** row produces that row's worst ratio. The reference at the hidden maximum-ratio coordinate is about `1.52e-4` of its row RMS; for logits the corresponding fraction is `5.73e-7`. Neither row contains an exact-zero reference or uses the denominator floor. The two worst-ratio absolute differences fall between the median and 90th percentile of their respective absolute errors.

Small reference values therefore explain the extreme ratios and why the maximum fails. The failure is broader than two near-zero outliers: with `|r| ≤ 0.01` there are 31 hidden and 137 logit breaches; with `0.01 < |r| ≤ 0.1`, another 224 and 1,004; with `0.1 < |r| ≤ 1`, another 304 and 1,049. There are no breaches above `|r| = 1`. The reference-binned data and the hidden 90th percentile show why merely raising the floor around exact zero would not resolve the methodology.

## Ranking and probability results

Top-1 is token `2614`; the exact top-five order is `2614, 20438, 220, 3788, 2972`. Top-10 is also exact in order. Top-20 has the same set with internal reordering; top-50 and top-100 each differ by one set member. For ties in exact logit values, the sort uses ascending token ID.

| K | Overlap | Order identical | Logit K/K+1 gap, llama.cpp | Logit K/K+1 gap, FORTHBrain |
|---:|---:|:---:|---:|---:|
| 1 | 1/1 | Yes | 0.34249401 | 0.33196926 |
| 5 | 5/5 | Yes | 0.03971577 | 0.04137707 |
| 10 | 10/10 | Yes | 0.13047409 | 0.13261747 |
| 20 | 20/20 | No | 0.04018307 | 0.04247665 |
| 50 | 49/50 | No | 0.00254345 | 0.00741625 |
| 100 | 99/100 | No | 0.01440048 | 0.00014734 |

Using max-subtracted FP64 log-softmax over the full vocabulary at temperature 1, the top-token probabilities are `0.03788501` and `0.03773885` respectively, and the top-1 probability margins are `0.01098675` and `0.01066087`. The top-five set has mass `0.11764385` and `0.11735236`. The largest individual probability difference is `0.0002848742` at ID `220`. No probabilities underflowed.

- **Total variation:** `0.0034611292` (a maximum difference of about **0.3461 percentage points** in the probability of any token event on this row).
- **KL(llama.cpp ‖ FORTHBrain):** `3.9166571e-5` nats.
- **KL(FORTHBrain ‖ llama.cpp):** `3.9197903e-5` nats.
- **Centered logit normalized L2:** `0.0042563694`. The logit-error span is `0.12976003`; it is below the reference top-1 gap and above the reference top-5 boundary gap. This certifies top-1 against this row's measured global perturbation, while top-5 equality is an observation.

[Probability results](probability-comparison-results.json) include rank lists, both logit and probability gaps, shared-set masses, and per-token comparisons. KL uses the equivalent sum of `p log(p/q) + q − p` with stable evaluation near `p = q`; TV is `½ Σ |p−q|`. Low TV and KL, and one matching next token, do not establish multi-token agreement.

An independent Python standard-library calculation reproduced the ranking and both distances using the partition-function identity for KL and `1−Σ min(p,q)` for TV.

## Scientific assessment

The frozen relative bound only permits an absolute discrepancy proportional to `|r_i|` above the floor: about `1.20e-5` hidden and `1.41e-7` logits at the two worst coordinates. This is appropriate when the error model really is multiplicative (or exact near zeros). Accumulated errors may have an additive component: cancellation can make `r_i` arbitrarily small without scaling upstream perturbations down in the same proportion. Also, a single-coordinate maximum depends on how many opportunities there are for small denominators. For example, with independent exceedances of probability `p`, the maximum exceeds the limit with probability `1−(1−p)^n`. This illustrates width sensitivity; it is not an independence assumption about these rows.

Logit zero has no behavioral significance: adding a common constant preserves the entire distribution and all gaps. With `δ = x−r` and reference probabilities `p`, `D_KL(p‖q) = log E_p[e^δ]−E_p[δ]`; the leading term for small perturbations is `Var_p(δ)/2`. Any ordering gap can shrink by at most `max(δ)−min(δ)`. This separates changes that can influence greedy choice from arbitrary offsets, and lets TV and KL measure the probability change implied by the whole vector.

The fixed, capture-independent examples in [the analysis script](analyze.py) verify the failure modes:

| Controlled change | What it shows |
|---|---|
| Add `1e-6` to the last logit of `[8,4,1e-9]` | Relative error `1000`; TV `3.29e-10`; top-1 unchanged. At an exact zero the floor yields `1e6` for the same perturbation. |
| Add `1000` to all logits in `[2,1,0]` | Raw maximum absolute error `1000`; TV and KL exactly zero. |
| Swap `1.001` and `1` in `[1.001,1,-5]` | TV `4.99e-4`, but the greedy token flips. A behavioral margin check still matters. |
| Scale logits `[2,1,0]` by `0.1` | Every rank stays fixed and cosine is 1 in exact arithmetic, but TV is `0.2981`. |
| Double a hidden vector `[1,-2,3]` | Cosine is 1; normalized L2 is 1 and exposes the gain error. |
| Change one of 4,096 unit hidden values to `3` | Normalized L2 is just `0.03125` and cosine is `0.99951`; the max absolute error of 2 exposes the local defect. |

These results support replacing the primary worst-relative stop rule for **future accumulated comparisons**, while retaining local/exact checks and complementary scale and outlier checks. They do not diagnose the source of errors in the 27B execution. The [proposed contract](proposed-experimental-acceptance-contract.md) defines how to freeze thresholds independently and how to report architectural correctness, state correctness, accumulated numerical agreement and behavioral agreement separately. The [next experiment](next-experiment.md) begins with calibration, subject to separate authorization.

## Reproduce from the repository root

The original arrays are in the ignored `build/` paths below. Equivalent copies can be supplied from another location; the script checks the committed digests, vector sizes and the bytes of both reference captures. Recorded environment: Python 3.14.8, NumPy 2.5.3. The script reruns the analytic controls and verifies the SHA-256 of all 763 historical archive files against their Git blobs before writing the three JSON files.

```sh
review=experiments/009i2b3a-numerical-metric-review
previous=experiments/009i2b3-qwen27b-multi-token
root=$PWD
candidate=build/009i2b/recovery-complete-p933gdmk
reference=build/009i2b3/reference-T1zsag/t0
independent=build/009i2b/cap1/t0
out=$(mktemp -d "${TMPDIR:-/tmp}/009i2b3a-XXXXXX")

python3 "$review/analyze.py" "$candidate" "$reference" "$independent" --output "$out"
for file in metric-analysis.json worst-relative-error-elements.json probability-comparison-results.json; do
    cmp "$out/$file" "$review/$file" || exit 1
done

rc=0
python3 "$previous/compare_single.py" "$candidate" "$reference" > "$out/frozen-gate.json" || rc=$?
test "$rc" -eq 1 && cmp "$out/frozen-gate.json" "$previous/reference-comparison.json"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_qwen27b_acceptance_009i2b3.py -v

(cd "$candidate" && shasum -a 256 -c "$root/$previous/recovered-single.sha256")
shasum -a 256 -c "$previous/reference-binaries.sha256"
git diff --exit-code 74fef904d0f7154fc44f1caf47beecd3e35a59cf -- \
    experiments ":(exclude)$review"
```

Byte-identical JSON is expected on the recorded numerical stack; a different NumPy/BLAS build may change the last digits of FP64 reductions. The two pre-existing untracked Forth driver drafts were preserved outside the review commit.
