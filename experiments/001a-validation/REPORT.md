# Experiment 001A — validation and reproduction

**Outcome:** The exact Experiment 001 benchmark datasets were independently validated, including every rotating input pair and both 1,048,576- and 16,777,216-element sizes. A repeat without the former 41.5 GB `llama-server` retained the principal conclusion: Forth-authored NEON is close to explicit C NEON on this one FP32 dot product. The actual GGML CPU kernel was rebuilt from a pinned source archive in isolation and separately checked/timed. No quantized kernels or FP32 optimizations were added.

## Preservation and environment

Experiment 001 was committed **before** this follow-up as `9cb4dae651fda8be677de042225a64575cc7c98e`; the working tree was clean at that point. [`environment.json`](environment.json) contains SHA256 for every archived Experiment 001 file and confirms `original_archive_unchanged=true` after the repeat. All follow-up output is under this directory.

At the repeat (November 30, 2026, 14:08:28–14:08:56 -05:00), the machine was on AC with a charged battery. No `llama-server` or other detected active local inference process appeared in before/after process snapshots; the luaLLM MCP control process was resident but no model worker was observed. Tool discovery found no callable luaLLM lifecycle interface, so no lease was requested. No service was stopped. `process-state.json` and both benchmark environment records preserve the observations. WindowServer and [redacted desktop monitor] still consumed CPU; no core affinity, temperature, fixed frequency, verified cache eviction, or complete process isolation was established. `pmset -g therm` reported no recorded thermal/performance warning, **not** a measured chip temperature.

## Exact benchmark-buffer correctness

`validate.py` regenerates inputs with the same NumPy seed formula, binary32 conversion, buffer counts, layout, and SHA256 as `bench/run.py`, and rejects any mismatch with archived Experiment 001 input checksums. For **all 40,597 distinct x/y pairs**, it computes independent `math.fsum` references over binary64 products of stored binary32 values, and separately sums absolute products. It invokes all five direct native candidates plus eight Gforth interface/engine combinations outside any timed region: **527,761 candidate observations; zero failures**. No rotating pair was skipped. The rebuilt GGML CPU binary independently passed another **40,597 pairs; zero failures**.

Per-pair SHA256 for the whole condition, high-accuracy reference, candidate output, absolute error, relative error, error divided by `sum|xy|`, original bound, effective bound, and pass/fail are in [`benchmark-buffer-correctness.csv.gz`](benchmark-buffer-correctness.csv.gz); the pinned GGML results are in [`pinned-benchmark-buffer-correctness.csv.gz`](pinned-benchmark-buffer-correctness.csv.gz). [`input-checksums.json`](input-checksums.json) enumerates all 22 conditions. For the 16M warm pair, reference = **−586.6841092383166**; scalar C FP32 error = 0.09812, Forth NEON/C NEON/GGML error = 0.01926, and the FP64 scalar error is approximately 2×10⁻¹⁰. These are differences in numerical mode/reduction order, not failures.

The Experiment 001 predeclared bound remains `max(2e-6,4 gamma_(2n) sum|xy|)` with `u=2^-24`; at `n=2^24`, `2nu>=1` and that mathematical bound is **undefined**, so reporting a pass under its infinite extrapolation would be meaningless. Before this validation run, a *stricter supplemental ceiling* `max(2e-6,1e-5 sum|xy|)` was fixed for **every candidate and pair**. The effective bound is the minimum of the original bound and this ceiling when the original is finite, and the finite ceiling alone at 16M. It corresponds to a maximum accepted `1e-5` aggregate backward perturbation per product, with an absolute floor near zero. This is a newly stated experimental acceptance ceiling, not a theorem of FP32 worst-case accumulation, and it never relaxes Experiment 001's finite thresholds. The 16M warm effective bound was 41.94, much larger than the observed errors; passing this check does not certify numerical stability for arbitrary ill-conditioned inputs. The original fixtures and requirements were not altered.

## Repeat performance

Fifteen samples per configuration, same seeds, iteration calibration, function-pointer timer, interleaving and warm/rotating definitions as Experiment 001. The repeat contains 1,980 raw samples (110 native configurations plus 22 direct Gforth-interface configurations). **Forth NEON/C NEON throughput** is the C median latency divided by Forth median latency:

| n | original warm | repeat warm | repeat rotating | Forth warm latency change |
|---:|---:|---:|---:|---:|
| 32 | 100.4% | 98.2% | 99.6% | +1.1% |
| 128 | 89.0% | 90.8% | 99.2% | −2.9% |
| 512 | 93.6% | 97.7% | 100.2% | −5.0% |
| 1024 | 94.8% | 96.7% | 100.7% | −4.6% |
| 2048 | 95.2% | 97.3% | 97.8% | −4.5% |
| 4096 | 94.4% | 97.7% | 99.8% | −5.1% |
| 8192 | 93.8% | 95.8% | 100.1% | −3.6% |
| 16384 | 93.2% | 95.3% | 100.2% | −3.6% |
| 65536 | 100.3% | 99.8% | 99.9% | −0.3% |
| 1048576 | 100.2% | 99.9% | 99.6% | −0.9% |
| 16777216 | 99.5% | 100.4% | 100.5% | −1.3% |

At n=1024 warm, repeat medians are Forth NEON **51.12 ns**, C NEON **49.42 ns**, pre-existing GGML **54.49 ns**; default Gforth-to-native `libcc` interface **64.24 ns**. At n=16M these are 1.208 ms, 1.212 ms, 1.214 ms, and 1.216 ms. Interface overhead remains most visible for small vectors (n=32: Gforth binding 9.86 ns versus direct Forth native 2.43 ns). The Gforth interface timer differs from the native timer and is not subtracted or treated as a bare-kernel comparison.

[`comparison.csv`](comparison.csv) has all 132 matched original/repeat configurations with old/new medians, latency ratios and IQRs. Its descriptive screen flags 10 changes >5% and >2 combined IQRs; several are scalar C or sequential Gforth-interface changes, not consistent Forth-native improvements. The Forth n=4096 warm change (−5.1%) reverses direction in a later contemporaneous pinned-GGML pass (+5.3%). Neither screen is a statistical significance test, and the still-active desktop workload makes small differences inconclusive. The near-parity pattern reproduces; claims of exact speedup or stable core/cache state do not.

The isolated pinned GGML run has 1,650 raw native samples. Its `ggml_vec_dot_f32` uses FP32 NEON FMA; all 40,597 outputs matched the pre-existing GGML binary's recorded outputs exactly. At 1024 warm, pinned GGML median **56.92 ns** (versus contemporaneous Forth NEON **53.31 ns**); at 16M both were approximately 1.23 ms. Exact values, dispersions and comparisons are in [`pinned-summary-results.csv`](pinned-summary-results.csv) and [`pinned-comparison.csv`](pinned-comparison.csv). The pre-existing and isolated GGML binaries differ in checksum; no assertion of bit-identical binaries or identical full build settings is made. Only direct single-thread CPU vec calls were compared.

## Implementation and GGML provenance

[`native-mechanism.md`](native-mechanism.md) identifies the Forth numerical decisions, textual assembly emission, register/FP32 ABI, Apple toolchain and Gforth `libcc` glue. The source emits explicit assembly strings from Forth; it does not provide composable assembler instruction words or an interactive JIT. Replacing the kernel requires assembly/link/reload. C code supplies independent competitors and timing infrastructure, not the Forth numerical algorithm.

[`ggml-reproduction.md`](ggml-reproduction.md) and [`ggml-provenance.json`](ggml-provenance.json) give the pinned revision, isolated archive/build commands, full `vec.cpp` compiler command, CMake settings, dylib dependencies and checksum. The pinned binary SHA256 is `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`; [`pinned-ggml-disassembly.txt`](pinned-ggml-disassembly.txt) confirms `fmla.4s`. The archived source's CMake build-info accidentally detects the parent FORTHBrain Git revision; this metadata caveat is explicit and does not change the pinned `git archive` input. The two failed CMake attempts are retained in the reproduction notes.

## Answers and next step

1. **Actual inputs validated?** Yes—all eleven sizes, every warm and rotating pair, with matching archived checksums, independent references and zero observed failures. The 16M tolerance has the explicitly stricter supplemental ceiling.
2. **Performance reproduced under cleaner conditions?** Yes, the near-parity pattern reproduced without the previously resident inference server. Desktop activity and scheduling remain uncontrolled; minor percentage changes are not attributed causally.
3. **Forth ownership?** The portable words and complete NEON arithmetic/loop/reduction/tail instruction sequence originate in Forth source. The latter emits textual assembly ahead of time.
4. **External dependencies?** Gforth runtime and libcc ABI glue, Apple assembler/linker/dylib loader, Python/NumPy validation/orchestration, and C competitors/timer. No external numerical library implements the Forth kernel.
5. **GGML reproducible?** Yes for this isolated CPU build from pinned source, with binary hash, compiler flags, independent validation and repeat timing. The earlier installed binary's provenance and the archive's embedded short-commit metadata remain caveats.
6. **Experiment 002 blockers?** No FP32 correctness or reproducibility blocker remains for beginning a **separately scoped** quantized experiment. Establish exact Q4_0/Q8_0 block oracles and quantization-error separation first; do not extrapolate this one FP32 result to quantized inference.

### Reproduce

From repository root, use the 001A-local build script so the original disassembly archive remains untouched:

```sh
sh experiments/001a-validation/build-local.sh
python3 experiments/001a-validation/validate.py
python3 experiments/001a-validation/reproduce.py
sh experiments/001a-validation/build-ggml.sh
GGML_CPU_LIB="$PWD/build/pinned-llama-build/bin/libggml-cpu.dylib" python3 experiments/001a-validation/validate.py --ggml-only --stem pinned-
GGML_CPU_LIB="$PWD/build/pinned-llama-build/bin/libggml-cpu.dylib" python3 experiments/001a-validation/reproduce.py --pinned-only
python3 experiments/001a-validation/compare.py
```

The repeat scripts overwrite **only their own 001A output** on a new run. They never write the original archive. The local build script recreates ignored binaries without writing under Experiment 001.
