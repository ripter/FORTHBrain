# R001.M — Corrected claim summary

This addendum supersedes the integration-facing claims in
`experiments/r001-numerical-fidelity/REPORT.md`,
`integration-recommendations.md`, and the R001 handoff where they differ from
the independent verification in `experiments/r001r-independent-verification/`.
The historical R001 and R001.R archives are unchanged.

## Corrected findings

1. **Pure Forth F03 passes 16/19 positions under all unchanged criteria.**
   At the final R001 HEAD (`793675d0d15691ca2d85f837804c58fda901c9bb`), the
   fresh pure-profile F03 run passed 16 of 19 positions jointly. Position 0 was
   byte-identical; absolute-limit failures occurred at positions 6, 9 and 10,
   cosine-limit failures occurred at 6 and 10, and the top-5 set passed 19/19.
   The earlier saved R001.4 result of 17/19 is not the final-HEAD result because
   the later attentive sigmoid-multiply selection changed the pure profile.

2. **The host `expf`/`log1pf` diagnostic passes 19/19 but is not an implemented
   pure Forth solution.** The diagnostic substitutes host libm functions in
   three recurrent bindings, remains outside `src/`, and is not part of the
   integrated engine or the reference-compatible selector. Its 19/19 result is
   evidence about a diagnostic intervention, not evidence that pure Forth
   closes F03.

3. **Mathematical accuracy advantages apply to the tested workloads and defined
   oracle contracts.** R001.1 compared named operations on synthetic and
   captured Qwen inputs against an exact-rational and 60-digit Decimal oracle.
   The reported advantages are workload-specific: effect sizes vary by
   operation and fixture, some comparisons are ties, and the evidence does not
   establish a general end-to-end model-accuracy advantage. A 0-ULP result means
   agreement with rounded FP32, not zero error against the exact real value.

4. **Reference compatibility applies to the tested model, execution
   configuration and workloads.** The compatibility target is Qwen3.5-0.8B and
   the exact Qwen3.8-27B profile, executed with pinned CPU ARM64
   `llama.cpp` `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`
   (single thread, `n_batch=1`, F32 K/V, flash attention disabled). It is not a
   promise of agreement with other GGML builds, other platforms, other model
   files, arbitrary input ranges, unaligned tails, or arbitrary sequence
   positions.

5. **Complete 27B byte identity was established at position zero, not at
   arbitrary multi-token positions.** The fresh R001.R position-zero run matched
   64/64 layer outputs, the final hidden vector and all 248,320 logits
   byte-for-byte. The archived three-token reference-compatible run matched
   top-5 ordering at all three positions, but positions 1 and 2 had absolute
   errors `0.11693` and `0.13352`; position 1 exceeded the prospective TV budget
   (`0.008299`). Position-zero identity does not generalise to multi-token
   identity.

6. **Broad regression discovery passed 216 tests with one skipped test, which
   subsequently passed independently.** The R001 broad run attempted 217 tests:
   216 passed, one skipped and none failed or errored. The skip was
   `test_11_q8_gemv_matches_pinned_ggml` because its driver was absent. That test
   passed in the independent targeted run after the driver was built. Thus there
   is passing evidence for the whole set across runs, but the single broad run
   did not itself report 217 passes.

7. **The actual verified research commit hashes supersede incorrectly
   transcribed hashes.** In particular, the handoff hash
   `793675d0d15691ca2d85f5837804c58fda901c9bb` does not resolve. The actual R001
   final archive commit is `793675d0d15691ca2d85f837804c58fda901c9bb`.

## Verified R001 commit history

| Milestone | Actual commit |
|---|---|
| R001.1 | `194d281095dbca8494f5d0fcc082886f7a361b91` |
| R001.2 | `d7100f658b4af02abb1116873987c7ed2bc9c749` |
| R001.3 | `fecbb17d82ef654bd026af354d520c40692cafeb` |
| R001.4 | `c7d935fbfdf57d1b6d030ad68c24d08ccd2c405f` |
| R001.5 | `0e177d9db20956f5ff673634edfc2b826754c81a` |
| R001.6 | `c6265efa1be19533a419c84d3395228319094070` |
| R001 final archive | `793675d0d15691ca2d85f837804c58fda901c9bb` |
| R001.R verification | `02a97661f6402bd0a9f31d6d32abfd14d8561a32` |

## Claims that remain outside the integration contract

- The host-libm F03 diagnostic.
- The stored-scale and MSE-grid Q8_0 quantizer candidates.
- General multi-token or cross-platform GGML bit identity.
- Any behavioural or quality equivalence beyond the tested prompt suite.
- Native reference-compatible kernels. R001.M does not implement them.
