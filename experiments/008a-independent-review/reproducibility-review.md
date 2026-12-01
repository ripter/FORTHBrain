# Reproducibility review

## What was actually rebuilt

Starting with a `git archive` export of baseline `eea1518b9382cb41a64ba783b2123860ed2fa74a` into an isolated temporary directory, we built the Forth-authored native libraries and independent competitors from source. We also archived the pinned llama.cpp revision from an **already available local source repository**, built CPU-only GGML and `libllama`, and compiled all three reference capture tools from `reference/*.c`. The existing model file was symlinked read-only into the isolated build; its bytes were SHA-256 checked. The test tools, macOS SDK, Gforth, Python, NumPy, CMake and local pinned source were existing dependencies, not freshly installed. The model was not downloaded anew. Therefore this is a **clean project-source build with supplied dependencies**, not a fully hermetic network-to-results build.

[clean-build.log](clean-build.log) preserves the build output. The 17-test run and its one failure are in [correctness-test.log](correctness-test.log); the three current regression tests and isolated Gforth libcc cache are in [model-regression-test.log](model-regression-test.log). The latter checks 1–128 tokens, generation, and tokenizer cases. The activation demo log is [activation-demo.log](activation-demo.log); `test_interactive_gemv` independently exercises the numerical replacement example. The first quant diagnostic failed because `included` resolved a relative path from the diagnostic file; the failed attempt is preserved as [quant-edge-first-attempt.log](quant-edge-first-attempt.log), and the corrected review diagnostic as [quant-edge.log](quant-edge.log).

## Important hazards and missing setup

* `bench/build-*.sh` write disassemblies directly into earlier `experiments/` directories. Several test classes rewrite archived `*-results.json` in their `tearDownClass`; `tests/test_act_probe.py` rewrites the 008 intervention correctness JSON. `bench/run-activation-research.py` rewrites the original 008 dataset and results. Run these **only in a disposable isolated export** when preserving archived evidence.
* `experiments/001a-validation/build-ggml.sh` defaults `LLAMA_SOURCE` to `/Users/<user>/dev/llama.cpp`; it does not obtain the source remotely. It builds `ggml-cpu`, not all `libllama` and capture executables needed for the later tests. README gives names for those tools but not complete build commands. Pin and document the source, source revision, flags, capture-tool builds, Gforth build, and external dependencies.
* README gives the model name and hash but not a pinned, attributable download URL. We independently matched it to Bartowski's file, as documented in [licensing-review.md](licensing-review.md).
* The original Experiment 008 saves summary-level held-out results, not per-prompt scores/family means/bootstrap draws, and saves only the discovery observation hash, not its observation tensor. Consequently the original statistics cannot be fully reanalyzed from archived data alone. The new CSV in this review is a **fresh replay**, not recovered original data.
* Version requirements are descriptive rather than a complete lockfile/container: Apple ARM64/macOS, Gforth 1.0.2, compiler/SDK, `objdump`, Python, NumPy, CMake/Make and Gforth's libcc toolchain are required. A different platform, compiler, math library or parallel scheduling may alter FP rounding and exact hashes. The use of a local GGML source path and prior Gforth cache makes an unqualified “reproduce from a clean checkout” claim premature.

## Reproduction recipe

Run commands only in an expendable directory; set absolute paths for `REPO`, `SCRATCH`, `MODEL` and an existing `LLAMA_SOURCE` containing the pinned Git object. Use a separate `XDG_CACHE_HOME` for Gforth's generated ABI wrappers.

```sh
BASE=eea1518b9382cb41a64ba783b2123860ed2fa74a
mkdir -p "$SCRATCH"
git -C "$REPO" archive "$BASE" | tar -xf - -C "$SCRATCH"
mkdir -p "$SCRATCH/build/models"
shasum -a 256 "$MODEL"  # must be bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03
ln -s "$MODEL" "$SCRATCH/build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
cd "$SCRATCH"
LLAMA_SOURCE="$LLAMA_SOURCE" sh experiments/001a-validation/build-ggml.sh
sh bench/build.sh
sh bench/build-q4_0-q8_0.sh
sh bench/build-gemv-q4_0-q8_0.sh
sh bench/build-parallel-gemv.sh
sh bench/build-opt-007a.sh
sh bench/build-attn-007d.sh
cmake --build build/pinned-llama-build --target llama -j 4
for n in model block tok-gen; do
  clang -O2 -arch arm64 -Ibuild/pinned-ggml-source/include \
    -Ibuild/pinned-ggml-source/ggml/include "reference/llama-capture-$n.c" \
    -Lbuild/pinned-llama-build/bin -lllama -lggml -lggml-base \
    -Wl,-rpath,"$PWD/build/pinned-llama-build/bin" -o "build/llama-capture-$n"
done
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/review-gforth-cache"
export OPENBLAS_NUM_THREADS=1
python3 -m unittest -v tests.test_act_probe tests.test_interactive_gemv
python3 -m unittest -v tests.test_attn_007d.TestAttn007D.test_03_full_model_numerical_regression_seq_1_to_128
gforth-fast examples/activation-research-demo.fs
gforth-fast -e "include src/model-forward.fs include $REPO/experiments/008a-independent-review/quant-edge.fs"
```

The exact wider selection and failing assertion are recorded in [reproduction-results.json](reproduction-results.json). From the original review checkout, `python3 experiments/008a-independent-review/recalculate.py --from-scores` reanalyzes the already archived new score CSV; `--checkout "$SCRATCH"` reruns all 760 model measurements. `python3 experiments/008a-independent-review/verify-review.py` checks the paired results, intervals, control summaries, runner-up discrepancy, benchmark arithmetic and archive integrity. `python3 experiments/008a-independent-review/archive-check.py` verifies all 204 prior tracked archive files against the baseline and all 189 hashes recorded by Experiment 008; ignored Python bytecode caches are outside this checksum scope. See [environment.json](environment.json) for versions, hashes and initial Git state.
