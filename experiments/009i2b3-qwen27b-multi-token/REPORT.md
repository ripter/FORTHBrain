# 009I.2B.3 — 27B execution stopped at the single-token reference gate

The recovered execution of token `760` at position `0` passed the structural checks that were recorded, but **failed frozen Gate E** against a fresh pinned llama.cpp capture. Both the hidden row and full vocabulary logits exceeded the elementwise relative-error ceilings. The [frozen contract, §7](../009i2b-qwen27b-complete-experimental-execution/experimental-execution-contract.md#7-stop-and-disposition-rules) requires stopping on a failed numerical gate. The `[760, 3841, 13477]` run, its incremental state and committed-history checks, and its reset/replay were therefore not started.

Starting commit: `bbb89cbf17fa24b61777fbaf8eea97614ae91291`. Assignment model: `openai/gpt-6.2-sol` (GPT-6.2 Sol); no delegation or local model advisors. Target: Qwen3.8-27B-UD-Q8_K_XL, 31,457,991,680 bytes, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`.

## Frozen single-token comparison

| Quantity | Finite FP32 values | Max absolute error (≤1.0) | Worst elementwise relative error | Cosine (≥0.999) |
|---|---:|---:|---:|---:|
| Final hidden | 5,120 | 0.050869 | **48.8418** (limit 0.04; 559 entries exceeded) | 0.999988275 |
| Full logits | 248,320 | 0.075646 | **4,129.4877** (limit 0.05; 2,190 entries exceeded) | 0.999997985 |

The frozen `row_rel` is `max_i (abs(candidate[i] - ref[i]) / max(abs(ref[i]), 1e-12))`. For example, at vocabulary ID `33439` the reference is `2.81354e-6` and the candidate is `-0.01161568`. An infinity-norm ratio (`max_abs / max_i abs(ref[i])`) would instead yield `0.001663` hidden and `0.004983` logits, matching the magnitudes quoted in the pre-contract smoke notes. That statistic does not evaluate the frozen gate. The [machine-readable comparison](reference-comparison.json) records the exact values, breach counts and row hashes.

Both runs ranked `2614` first and returned the same top-five set (`2614`, `20438`, `220`, `3788`, `2972`). For FORTHBrain and llama.cpp, respectively, the top-1 margins were `0.331969` and `0.342494`; the fifth-to-sixth margins were `0.041377` and `0.039716`. These all exceed their respective tie thresholds (`0.009305` and `0.009313`). The numerical failure is confined to the relative-error criterion; the evidence does not identify a structural failure.

## Execution, lifecycle and timing evidence

- **Recovered FORTHBrain:** The [absolute-path recovery capture](../009i2b-qwen27b-complete-experimental-execution/investigation-log.md#2026-12-03--recovery-checkpoint) contains all 64 ordered trunk checkpoints (48 recurrent, 16 full attention), final hidden and logits. All 66 rows were independently checked for exact widths, finiteness and their [original SHA-256s](recovered-single.sha256). The driver logged length `1`, last position `0`, composite validity `1` (which includes recurrent and KV validity predicates) and data-stack depth `0` before and after teardown. The exact target profile was independently parsed: 65 GGUF blocks including one MTP block, 866 tensors including 15 MTP tensors; the output projection is untied BF16. See [lifecycle results](state-lifecycle.json). Byte equality between earlier single-token processes was verified in recovery; it does not establish in-process reset determinism.
- **Recovered FORTHBrain configuration:** capacity `64`, one numerical worker (serial dispatch; no pool started by the driver), `bf16-act-reference`, `rms-norm-f32-ggml`, `gemv-q8_0-q8_0-ggml`, and the validated ARM64 `gemv-bf16-f32-forth-fused2`. The driver logs the BF16 binding and `166,598,976` B of model/state/scratch allocations; it does not inventory all other runtime bindings or capture RSS. The saved log timestamps bracket the recovery process at about 247 s, not an instrumented step timer. The earlier exploratory 53.2 s and ~29.7 GB maximum RSS belong to a different run. No new timed FORTHBrain inference was needed to verify the recovered bytes.
- **Fresh llama.cpp:** revision `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, verified source export; the capture tool was freshly linked to the existing pinned CPU libraries. It used one llama.cpp thread for both decode and batching, explicit position `0`, `n_batch=n_ubatch=1`, F32 K/V, flash attention disabled, and CPU-only dispatch (native ARM64 GGML build with Metal and BLAS off). The capture tool's context is 512; only slot 0 is committed. The complete output rows were byte-identical to the older independent `build/009i2b/cap1/t0` capture. On Apple M3 Max (128 GiB RAM, macOS 27.2.1), the fresh capture took **11.96 s wall** including load, decode, capture and teardown; `/usr/bin/time -l` recorded **56,164,352,000 B max RSS** and **24,968,224,296 B peak memory footprint**. This capture is not a matched performance comparison. [Configuration log](reference-config.log), [raw timing](reference-time.log), [capture log](reference.stdout.log), [library and tool hashes](reference-binaries.sha256).

## Historical gates and preservation

- [Stage D](../009i2a2-q8-recurrent-compatibility/stage-d-disposition.md) still fails the fixed `2e-3` absolute ceiling for Q8 recurrent layer 30 token index 4 (`2.38e-3`) and layer 62 token index 7 (`1.03e-2`).
- [F03](../009i2a2-q8-recurrent-compatibility/f03-disposition.md) remains unresolved on the 0.8B diagnostic: positions 9 and 10 exceed `0.5` max absolute error, and position 10 falls below `0.9995` cosine. These findings are separate from this Gate E result.
- [Public guard](public-guard.log) rejected the target (`GUARD_EXC=-2081`, `SELECTED=none`) and the recovered driver rejected execution without opt-in. All [750 historical archive files](archive-integrity.json) match the starting Git blobs by SHA-256.
- The untracked `tests/qwen27b-exec-009i2b.fs` draft preserves useful per-token logging and state-dump ideas; its token parser can fail to advance or overrun the ID array, and its path appender lacks a capacity check. The untracked `tests/qwen27b-generate-009i2b.fs` draft retains the prompt wiring but has the documented top-two float-stack defect. Both were preserved byte-for-byte outside this commit. The existing single-token driver is unchanged. Its saved capture had empty stderr and matched the newly collected reference metrics without using the relative-path candidate run.
- Focused [regression tests](regression.log) cover the full-vocabulary near-zero failure, accepted and non-finite rows, and the tie/qualified-disagreement rule.

## Reproduction

From the repository root with NumPy, Gforth 1.0.2, and the pinned model available. Set `model` and `LLAMA_SOURCE` to local paths. Raw captures are kept under ignored `build/`. The [recovery report](../009i2b-qwen27b-complete-experimental-execution/investigation-log.md) documents the candidate invocation; allow at least 10 minutes for a single candidate replay, based on the completed recovery.

```sh
model=/path/to/Qwen3.8-27B-UD-Q8_K_XL.gguf
shasum -a 256 "$model"  # match the target digest above before running either process

# If the saved capture is unavailable, recreate it using the absolute driver path.
# Build the existing native libraries with `sh backends/apple-arm64/build.sh` if absent.
single="$PWD/build/009i2b/recovery-complete-p933gdmk"
# mkdir -p build/009i2b
# single=$(mktemp -d "$PWD/build/009i2b/single-XXXXXX")
# FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
#   FB_EXPERIMENTAL_27B=1 FB_QWEN_MODEL="$model" FB_OUTDIR="$single" \
#   gforth "$PWD/tests/qwen27b-single-009i2b.fs"

LLAMA_SOURCE=/path/to/llama.cpp sh bench/build-reference-llama.sh
mkdir -p build/009i2b3
out=$(mktemp -d "$PWD/build/009i2b3/reference-XXXXXX")
src=build/pinned-ggml-source
bin="$PWD/build/pinned-llama-build/bin"
clang -O2 -arch arm64 -I"$src/include" -I"$src/ggml/include" \
  reference/llama-capture-qwen35.c -L"$bin" -lllama -lggml -lggml-base \
  -Wl,-rpath,"$bin" -o "$out/llama-capture-qwen35"
(
  unset LLAMA_CAP_POSITIONS DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
  /usr/bin/time -l -o "$out/reference-time.log" env LLAMA_CAP_STEP=1 \
    "$out/llama-capture-qwen35" "$model" "$out" 0 , 760
) > "$out/reference.stdout.log" 2> "$out/reference.stderr.log"

# Exit 1 is the expected gate failure; the JSON is still emitted.
python3 experiments/009i2b3-qwen27b-multi-token/compare_single.py "$single" "$out/t0"
python3 -m unittest discover -s tests -p test_qwen27b_acceptance_009i2b3.py -v
FORTHBRAIN_PORTABLE_CORE=1 XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
  gforth "$PWD/tests/qwen-guard-009hr1.fs"
git diff --exit-code bbb89cbf17fa24b61777fbaf8eea97614ae91291 -- \
  experiments ':(exclude)experiments/009i2b3-qwen27b-multi-token'
```
