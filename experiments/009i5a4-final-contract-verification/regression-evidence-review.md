# Regression and performance evidence review

The complete broad regression suite was **not** rerun and no hardware benchmark
campaign was initiated. The archived 009I.5A.3 evidence was verified against
its own raw artefacts and against independently regenerated inputs.

## Broad regression — 280/280

| Item | Archived value | Verified |
|---|---|---|
| Discovery count | 280 (`evidence/discovered.txt`) | Yes — file contains `280` |
| Execution count | 280 | Yes — `Ran 280 tests in 1737.131s` |
| Passes | 280 | Yes — 280 result lines end in `ok` |
| Failures | 0 | Yes — no `FAIL` result line; the 14 textual matches for "fail"/"error" are all inside test **names** such as `test_06_failed_architecture_lookup_preserves_selection` |
| Errors | 0 | Yes — same |
| Skips | 0 | Yes — zero occurrences of "skipped" |
| Setup errors | 0 | Yes — recorded in `regression-results.json` |
| Exit status | 0 (`evidence/broad.rc`) | Yes — file contains `0` |
| Terminal configuration | `TERM=xterm-256color` | Yes — `evidence/broad-environment.log` |
| Gforth | `gforth 1.0.2 arm64` | Yes — same log, both engines |
| Python | 3.14.8 | Yes — same log |
| Elapsed | 1737.131 s | Yes — matches the log tail |

**Independent cross-check.** The current tree independently discovers exactly
280 tests:

```
python3 -c "import unittest; print(unittest.defaultTestLoader.discover('tests').countTestCases())"
# 280
```

This confirms the archived discovery count corresponds to the committed source
at HEAD, not to a stale snapshot.

**Pre-stabilization run.** The archived preliminary run (279 discovered, exit
code 143, stopped after an independent module-load probe exposed duplicate
definitions caused by relative versus absolute dependency paths) is preserved
in `evidence/pre-stabilization-broad.log`. It produced no final unittest counts
and is correctly recorded as not a clean run.

## Native build provenance

The eleven Forth-authored ARM64 NEON libraries were regenerated independently
from the committed `src/arm64/generate*.fs` sources into
`build/tmp/009i5a4/build/native/` and compiled with
`clang -arch arm64 -mcpu=native+dotprod`. Both the assembly and the dylib
SHA-256 digests were compared against the archived 009I.5A.3 build
(`evidence/final-native-build.json`):

| Library | Assembly matches archive | dylib matches archive |
|---|---|---|
| `libforthneon` | yes | yes |
| `libforth_q4q8` | yes | yes |
| `libforth_gemv_q4q8` | yes | yes |
| `libforth_q8_0` | yes | yes |
| `libforth_q4_1` | yes | yes |
| `libforth_quantize` | yes | yes |
| `libforth_attn_cached` | yes | yes |
| `libforth_f16` | yes | yes |
| `libforth_bf16` | yes | yes |
| `libforth_ssm` | yes | yes |
| `libforth_gemm` | yes | yes |

All eleven match on both artefacts, and all eleven also match the canonical
`build/` outputs. The committed generators therefore reproduce the exact
native libraries the archived regression ran against. Manifest:
`evidence/native-build/native-build-manifest.json`.

## Reference fixtures

The archived build manifest records the pinned reference binaries and
comparison libraries copied into the private build (`libggml_*_driver.dylib`,
`libneon.dylib`, `libscalar.dylib`, `libq4q8_*.dylib`, `libparallel_gemv_c*.dylib`,
`libc_*.dylib`, `libtimer*.dylib`) with their SHA-256 digests, plus the staged
`pinned-llama-build/bin` and `pinned-ggml-source` trees and the
`r001_1/ggml_ops_harness` and `scratch-009g3/refstep/t0/l_out-0.bin` fixtures.
The archived `runtime-provenance.json` records the cache and library-path
provenance used for the run.

## Archived numerical captures

All 16 archived logit vectors referenced by
`numerical-parity-results.json` were located, decompressed and re-hashed. Every
one is present, is exactly 993,280 bytes, and its SHA-256 matches the value
recorded in the archive:

| Observation | Vector | Digest matches |
|---|---|---|
| `08b-w2-native-capture` | prefill / decode | yes / yes |
| `08b-long32-native-capture` | prefill / decode | yes / yes |
| `27b-w2-native-capture` | prefill / decode | yes / yes |
| `27b-long32-native-capture` | prefill / decode | yes / yes |
| `27b-long32-native-force-step` | prefill / decode | yes / yes |
| `08b-w2-native-hook` | prefill / decode | yes / yes |
| `08b-w2-portable-capture` | prefill / decode | yes / yes |
| `08b-w2-serial-capture` | prefill / decode | yes / yes |

**The real committed 27B decode step.** `27b-long32-native-force-step` is the
bounded control that commits position 33 and proves byte identity for a real
decode step, because Qwen3.8-27B `long32` greedy emits EOG before any decode
forward and its archived decode vector is therefore identical to prefill. Its
decode vector is `evidence/logits/current-27b-long32-native-force-step-decode.bin.gz`,
SHA-256 `c37fc55d0a458ef6f0bf3287a52a9af4bed3266123f5997986017d0033adc58f`, and it
reproduces exactly. No extensive 27B testing was performed during this
assignment; the review identified no unresolved issue requiring it.

**Serial portable independent reference.** The archive records portable batch 8
versus serial batch 1 as byte-identical across both prefill and decode
(`different_bytes = 0`, `max_abs = 0.0`), and records the native-versus-serial
delta descriptively (prefill 732,349 differing bytes, `max_abs` 0.3062,
`cosine` 0.99980; decode 711,152 differing bytes, `max_abs` 0.3044,
`cosine` 0.99993). This assignment used the forced-sequential native B=1 path
as its own reference and found it byte-identical to the incumbent batched
prefill (0 of 993,280 bytes).

## Bounded performance comparison

The archived `performance-sanity.json` records an ABBA design on the same host
and model with byte-identical native libraries: Qwen3.5-0.8B, native, 8
workers, effective batch 8, a 13-token prompt and seven committed decode steps,
with sample 0 discarded as warmup.

The reported medians were **recomputed independently** from the archived raw
per-sample values:

| Metric | Baseline warm median | Current warm median | Relative change |
|---|---|---|---|
| Prefill | 77.9475 ms | 79.0965 ms | +1.4741 % |
| Decode | 100.3035 ms | 100.8415 ms | +0.5364 % |
| Total | 177.8115 ms | 180.1485 ms | +1.3143 % |

All three recomputed values match the archived `warm_medians_us` and
`relative_change_pct` exactly, with n = 8 warm samples per revision. This
reproduces the reported 177.81 ms baseline versus 180.15 ms current (+1.31 %).

The archived scope statement is correct and is preserved here: *"Bounded sanity
check, not a throughput campaign or a statistical equivalence claim."* No new
timing was run during this assignment, and no local model advisor was run
concurrently with any timing.

## What was deliberately not done

- The complete broad regression suite was not rerun. No concrete material
  finding in this review made that necessary; the four corrected requirements
  and the new state finding are all covered by the focused probes.
- No hardware benchmark campaign was initiated.
- The historical intermittent worker mismatch and the wider-module native SIGILL
  risk were not reopened. They are pre-existing limitations documented in
  `009i5a2-remediation-verification/worker-stability-assessment.md`, they are
  not attributable to the contract architecture, and they do not invalidate any
  evidence reviewed here.

## Conclusion

The archived 280/280 regression result, the native build provenance, the
reference fixtures, the numerical captures and the bounded performance
comparison all verify. F6 passes on the archived evidence and F8 passes on a
fresh byte-for-byte check.
