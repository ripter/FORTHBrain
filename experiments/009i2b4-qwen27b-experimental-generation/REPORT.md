# 009I.2B.4 — Experimental Qwen3.8-27B text generation

FORTHBrain generated **“Hello! How can I help you today?”** from `Hi` on the
actual Qwen3.8-27B Brain. Greedy sampling returned nine text tokens and stopped
on `<|im_end|>` at sample 10, within the cap of 16. The complete 64-layer text
trunk ran for each committed token. Pinned llama.cpp produced the same text,
IDs and stop token for this prompt. This establishes bounded experimental
generation for the recorded configuration.

- **Brain:** `Qwen3.8-27B-UD-Q8_K_XL.gguf`, 31,457,991,680 B, independently
  hashed as `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`.
- **Starting commit:** `3cfce5e6aea6d29a6150024809e4cf509087650a`.
  **Assignment model:** `openai/gpt-6.2-sol` (GPT-6.2 Sol).
- **Generated IDs:** `9419 0 2500 628 353 1438 488 3242 30 248046`.
  [Transcript](transcript.txt) · [Run and bindings](evidence/candidate-stdout.log)
  · [Numerical observations and capture hashes](observations.json).

## Execution and state

The new [experimental driver](run.fs) reuses `q35m-step` from the verified
single-token driver. It uses the existing Apple ARM64 operations where active,
with reference BF16 activation rounding and GGML-style RMSNorm. The native Q8
GEMV and the other logged native bindings differ from the 009I.2B recovery
configuration. No numerical kernel or public dispatch code changed. The
generation draft's faulty top-two float-stack path was replaced by
`sample-greedy`; nonfinite logits are rejected before sampling. The driver uses
the existing incremental UTF-8 decoder and flushes the text as it is emitted.

Before serializing the greeting, the driver committed `760 3841 13477` at
positions `0–2` (lengths `1–3`). Each step checked the full ordered trunk,
finite activations and logits, the complete committed history, consistent
model/recurrent/KV lengths and validity, and every committed KV position. It
checked the new K and V rows in each of the 16 full-attention layers and the
recurrent matrices and convolution histories in each of the 48 recurrent
layers for finiteness and nonzero contents. Data- and floating-point-stack depths
stayed at zero at step boundaries and teardown.

Reset restored empty committed history, last position `-1`, valid state,
and zeroed recurrent, convolution, K, V and KV-position buffers. Replay
matched all three hidden and logit rows byte for byte and matched all
165,282,304 bytes of those persistent buffers at the final replay endpoint.
A further reset preceded the chat. The `qwen38-27b` serializer selected from
the GGUF template emitted [71 bytes](evidence/prompt.hex) with thinking disabled:

```text
<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant
<think>

</think>
```

The actual prompt ends with two LF bytes. Its 13 IDs were
`248045 846 198 12675 248046 198 248045 74455 198 248068 271 248069 271`.
Prefill advanced one token at a time, requesting the vocabulary projection
only on the last prompt token. The final committed length was `22` (13 prompt
plus nine generated text tokens). The EOG token was sampled and logged without
being fed back.

## Performance and active operations

Apple M3 Max, 128 GiB RAM, macOS 27.2.1, Gforth 1.0.2 ARM64. The FORTHBrain
backend ran serially (one numerical worker, no pool). The logged bindings
include `quantize-f32>q8_0-forth-neon`, `gemv-q8_0-q8_0-forth-fused2`,
`gemv-bf16-f32-forth-fused2`, `bf16-prepare-bf16`, `rms-norm-f32-ggml`,
`causal-gqa-attn-cached-neon-stages`, `ssm-delta-f32-native`, and
`ssm-conv-f32-forth-neon`. The [run log](evidence/candidate-stdout.log)
also lists the row-decoding and remaining deferred operation bindings.

| Measurement | FORTHBrain |
|---|---:|
| Whole process: load, fixed checks and replay, generation, teardown | **35.94 s** |
| Fixed sequence / replay, sum of model call times | 5.957 s / 2.727 s |
| Chat prefill, 13 model calls | **10.217 s** |
| Decode after the first sample, nine model calls | **8.227 s** (1.094 calls/s) |
| Maximum RSS (`/usr/bin/time -l`) | **29,904,322,560 B** (27.85 GiB) |
| Peak memory footprint (`/usr/bin/time -l`) | 379,295,176 B |
| Model state and scratch / logit buffer | 166,598,976 B / 993,280 B |

Per-token counters measure `q35m-step`, including the in-model layer observer;
post-step state scans, file writes, sampling and text emission are outside
those counters. The process used an mmap-backed Brain and did not flush the
OS file cache. Initial fixed steps and later warm steps are recorded
individually. Measurement interval: `2026-12-03T22:28:19Z`–`22:28:54Z`.
See [raw process timing](evidence/candidate-time.log).

## Pinned reference observations

CPU-only llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` used the
same Brain and exact token inputs, one decode and batch thread, individual
token steps (`n_batch=n_ubatch=1`), F32 K/V and no flash attention. The
reference allocated 512 context slots versus 64 in FORTHBrain. The fresh
reference position-0 row was byte-identical to the archived pinned logits.
The fresh three-token reference took 15.94 s wall; reference greeting
generation including load and teardown took 54.61 s wall and
56,164,417,536 B maximum RSS. Both runs followed the candidate and used
llama.cpp's CPU weight repack. These timings describe their respective
processes; cache history, loading costs and operation bindings differ.

All 248,320 logits were finite on each of the three forced positions and ten
shared generation prefixes in both engines. The ordered top five agreed for
all thirteen comparisons. Top-1 margins, full-vocabulary FP64 metrics and
raw-capture SHA-256s are in [observations.json](observations.json).

| Logit row(s) | Top-1 candidate/reference | Max absolute error | Normalized L2 | Cosine | Temperature-1 TV |
|---|---:|---:|---:|---:|---:|
| Fixed position 0 | 2614 / 2614 | 0.04550 | 0.001839 | 0.99999846 | 0.003700 |
| Fixed position 1 | 321 / 321 | 0.13719 | 0.006457 | 0.99998355 | 0.008415 |
| Fixed position 2 | 37550 / 37550 | 0.12854 | 0.005625 | 0.99998503 | 0.000530 |
| Greeting samples 0–9 | 10/10 match, including EOG | 0.16389–0.44062 | 0.007612–0.046573 | 0.99909445–0.99996430 | 0.00000063–0.002760 |

For the final hidden row at fixed position 0, the archived pinned capture
gives max absolute error `0.04057`, normalized L2 `0.004127`, cosine
`0.99999149` and worst frozen elementwise relative error `32.5333`. No
reference hidden or cross-engine state comparison was made at later positions.

## Unresolved acceptance results

- **Stage D remains failed.** The [archived disposition](../009i2a2-q8-recurrent-compatibility/stage-d-disposition.md)
  records Q8 recurrent-layer breaches at layer 30 / token index 4 and layer
  62 / token index 7 above the fixed `2e-3` absolute limit.
- **Gate E remains failed.** The [frozen result](../009i2b3-qwen27b-multi-token/REPORT.md)
  records worst elementwise relative errors of `48.8418` hidden and
  `4129.4877` logits, above `0.04` and `0.05`. The native run in this experiment
  also exceeds those limits at fixed position 0 (`32.5333` and `1150.265`).
- **F03 remains unresolved.** The [0.8B diagnostic](../009i2a2-q8-recurrent-compatibility/f03-disposition.md)
  records absolute-error breaches at positions 9 and 10 and a cosine breach
  at position 10.
- **Proposed probability budget, recorded separately:** the
  [proposed](../009i2b3a-numerical-metric-review/proposed-experimental-acceptance-contract.md#behavioral-budgets)
  temperature-1 TV budget of `0.000625` per tested position is exceeded at
  fixed positions 0 (`0.003700`) and 1 (`0.008415`) and greeting sample 0
  (`0.002760`): **3 of 13 rows**. The archived metric review also exceeded it
  (`0.003461` at fixed position 0). The observed greedy match does not
  establish probability or numerical equivalence.

The [public guard probe](evidence/public-guard.log) still rejected the 27B
model (`-2081`, `SELECTED=none`), and the experimental driver
[rejected missing opt-in](evidence/opt-in.log). The
[focused serializer test](evidence/chat-test.log) passed. All
[770 earlier archive files](evidence/archive-integrity.json) match their
starting Git blobs by SHA-256. The two pre-existing untracked recovery drafts
were preserved byte for byte outside the commit.

## Reproduce

Run from the repository root with Gforth 1.0.2 ARM64 and Python/NumPy. Verify the
model digest above. Build the existing native libraries with
`sh backends/apple-arm64/build.sh` if absent. Allow up to two hours for a
complete candidate run on a slower system; the old partly portable recovery
took about four minutes for one token. Keep the candidate and reference
workloads sequential.

```sh
set -e
set -o pipefail
root=$PWD
exp=experiments/009i2b4-qwen27b-experimental-generation
model=/path/to/Qwen3.8-27B-UD-Q8_K_XL.gguf
shasum -a 256 "$model"
mkdir -p build/009i2b4
cand=$(mktemp -d "$root/build/009i2b4/candidate-XXXXXX")
env -u FORTHBRAIN_PORTABLE_CORE FORTHBRAIN_LIBDIR="$root/build" \
  XDG_CACHE_HOME="$root/build/gforth-cache-009" FB_EXPERIMENTAL_27B=1 \
  FB_QWEN_MODEL="$model" FB_OUTDIR="$cand" \
  /usr/bin/time -l -o "$cand/time.log" gforth "$root/$exp/run.fs" \
  2>"$cand/stderr.log" | tee "$cand/stdout.log"

# Use the pinned libraries; build first if not already available.
# LLAMA_SOURCE=/path/to/llama.cpp sh bench/build-reference-llama.sh
ref=$(mktemp -d "$root/build/009i2b4/reference-XXXXXX")
src="$root/build/pinned-ggml-source"
bin="$root/build/pinned-llama-build/bin"
clang -Wall -Wextra -O2 -arch arm64 -I"$src/include" -I"$src/ggml/include" \
  reference/llama-generate-qwen35.c -L"$bin" -lllama -lggml -lggml-base \
  -Wl,-rpath,"$bin" -o "$ref/llama-generate-qwen35"
(
  unset DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES LLAMA_GEN_LOGITS
  export LLAMA_GEN_STEP=1
  /usr/bin/time -l -o "$ref/fixed-time.log" "$ref/llama-generate-qwen35" \
    "$model" forced "$ref/fixed-logits.bin" 760 3841 13477 \
    >"$ref/fixed-stdout.log" 2>"$ref/fixed-stderr.log"
  # Use the exact whitespace-delimited prompt IDs from the candidate.
  sed -n 's/^PROMPT_IDS=//p' "$cand/stdout.log" | xargs \
    env LLAMA_GEN_LOGITS="$ref/gen-logits.bin" /usr/bin/time -l -o "$ref/gen-time.log" \
    "$ref/llama-generate-qwen35" "$model" greedy 16 \
    >"$ref/gen-stdout.log" 2>"$ref/gen-stderr.log"
)
python3 "$exp/compare.py" "$cand" "$ref"
# To include archived position-0 hidden metrics in the JSON, add:
# --archived-hidden build/009i2b3/reference-T1zsag/t0/result_norm.bin

FORTHBRAIN_PORTABLE_CORE=1 XDG_CACHE_HOME="$root/build/gforth-cache-009" \
  gforth "$root/tests/qwen-guard-009hr1.fs"
PYTHONPATH=tests python3 -m unittest -v \
  test_chat_sessions_009g1.TestChatSessions009G1.test_04_qwen38_27b_matches_gguf_template
git diff --exit-code 3cfce5e6aea6d29a6150024809e4cf509087650a -- \
  experiments ":(exclude)$exp"
```

The original raw captures remain in ignored `build/009i2b4/candidate-uUAlWF`
and `build/009i2b4/reference-fnXYLU`. The committed candidate stdout
has trailing spaces removed. The archived
[provenance hashes](evidence/provenance.sha256) identify the raw logs, prompt,
transcript and libraries used.
