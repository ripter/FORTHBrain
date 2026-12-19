# Supported Models & Acquisition Guide

FORTHBrain **does not redistribute model weights** and **does not automatically download GGUF files** during engine installation. You download supported GGUF artifacts separately from their upstream Hugging Face publishers, verify their SHA-256 digests, and point FORTHBrain to them.

## 1. Quick Start Model (`SmolLM2-135M-Instruct`, ~92 MB)

You do **not** need a 128 GB workstation to run FORTHBrain. The recommended quick-start model runs in ~200 MB of memory and loads cleanly in both **portable** (pure Gforth) and **native Apple ARM64** modes:

- **Filename:** `SmolLM2-135M-Instruct-Q4_0.gguf`
- **Publisher / Repo:** `bartowski/SmolLM2-135M-Instruct-GGUF` (base model: `HuggingFaceTB/SmolLM2-135M-Instruct`)
- **Pinned Revision:** `09816acd5d99df7be770d85ea30822623dab342c`
- **Download URL:**
  `https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf`
- **Exact Size:** `91,893,088` bytes (`87.64 MiB`)
- **SHA-256:** `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`
- **License:** Apache License 2.0 (`apache-2.0`)

```sh
mkdir -p build/models
curl -L -o build/models/SmolLM2-135M-Instruct-Q4_0.gguf \
  "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf"
shasum -a 256 build/models/SmolLM2-135M-Instruct-Q4_0.gguf
# Expect: bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03
```

## 2. All Supported Reference Models

| Shortcut (`--model` / `/load`) | Model Name | Exact GGUF Filename | Repository & Pinned Commit | Quantization | Architecture | Size (Bytes) | SHA-256 | License |
|---|---|---|---|---|---|---:|---|---|
| `smollm2` | SmolLM2-135M-Instruct | `SmolLM2-135M-Instruct-Q4_0.gguf` | [`bartowski/SmolLM2-135M-Instruct-GGUF`](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) (`09816acd...`) | `Q4_0` (207 `q4_0`, 61 `f32`, 3 `q4_1`, 1 `q8_0`) | `llama` (`smollm2-135m`) | `91,893,088` | `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03` | Apache-2.0 |
| `qwen35-0.8b` | Qwen3.5-0.8B | `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` | [`unsloth/Qwen3.5-0.8B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) (`6ab46149...`) | `UD-Q8_K_XL` (`file_type 7`) | `qwen35` (hybrid Gated DeltaNet + full attention) | `1,186,443,520` | `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805` | Apache-2.0 |
| `qwen38-27b` (alias `qwen35-27b`) | Qwen3.8-27B | `Qwen3.8-27B-UD-Q8_K_XL.gguf` | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (`4af51b35...`) | `UD-Q8_K_XL` (`file_type 15`) | `qwen35` (hybrid Gated DeltaNet + full attention) | `31,457,991,680` | `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` | Apache-2.0 |

### Exact Download URLs

1. **SmolLM2-135M-Instruct (`Q4_0`):**
   `https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf`
2. **Qwen3.5-0.8B (`UD-Q8_K_XL`):**
   `https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
3. **Qwen3.8-27B (`UD-Q8_K_XL`):**
   `https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q8_K_XL.gguf`

> [!NOTE]
> `Qwen3.8-27B-UD-Q8_K_XL.gguf` reports `general.architecture = qwen35` in its GGUF header (published in `unsloth/Qwen3.8-27B-GGUF`, not `unsloth/Qwen3.5-27B-GGUF`). Both `--model qwen38-27b` and `--model qwen35-27b` select it.

## 3. Model-Specific Limitations

- **Exact admission profile (`src/model-load.fs`):** FORTHBrain enforces strict structural tensor and quantization validation on load (`fb-open`). Quantization variants other than the tested `Q4_0` (SmolLM2) and `UD-Q8_K_XL` (Qwen3.5-0.8B / Qwen3.8-27B) are **not supported** in `v0.1.0-alpha.2` and will be rejected unless admitted by the architecture package.
- **Text-only trunk execution:** For Qwen3.5-0.8B and Qwen3.8-27B, FORTHBrain executes the text trunk only (`mmproj` vision adapters and trailing MTP tensors are not executed).
- **Context limits & working set:**
  - `SmolLM2-135M`: native model context `8192`; sequential prefill only (`batch > 1` falls back to per-token execution); ~189 MB engine working set at default CLI/test capacity.
  - `Qwen3.5-0.8B`: model metadata context `262144` (`--ctx-cap` configures active KV capacity; default server capacity is `2048`). Tested vs. stretch distinction (`010C.2`): the `16K`-capacity matrix exercised **~8,269–8,291 occupied positions**; `32K` was allocation/stepping only (26–57 tokens), not full-window token runs. Capacity is not a qualification of every position through the maximum.
  - `Qwen3.8-27B`: requires a high-memory host (~29.3 GiB model file + ~405 MiB engine working set at `ctx=2048`, rising with capacity). Tested vs. stretch distinction: the `16384`-capacity test **started with a 217-token prompt**; a separate `8192`-capacity run (`010C.2.R`) committed **4,110 prompt tokens** plus 20 appended tokens with exact reuse/replay logits (first prefill 1,263.6 s under memory pressure; appended turn 9.13 s — synthetic and memory-pressured; do not project that latency onto the optimized build). The `011A` CPU benchmarks used `ctx=4096` capacity (committed prompt lengths 62 and 192). `32768` was allocation/stepping only. A single capacity crossing is not full-window validation. Practical 27B CPU speed requires Native Acceleration (`--gemm r002 --elem native`), not pure portable execution. The bounded `012E` validation verified ordinary loading, production-server generation (streaming/non-streaming parity), committed decode steps, compatible incremental continuation, edited-history replay, rejected-request recovery, request-local seeds, clean shutdown, and byte-identical complete logits across pre-remediation baseline, HEAD, and independent fresh full replays under a fixed native/1-worker/batch-1/greedy configuration; it is not a long-context stress campaign or a cross-engine 27B logit-equality claim.

## 4. Configuring Downloaded Models

Place downloaded `.gguf` files directly into `build/models/`, **or** store them in any external directory and configure environment variables:

| Environment Variable | Purpose | Default Fallback |
|---|---|---|
| `FORTHBRAIN_MODELS_DIR` | Directory containing any/all GGUF filenames above | `build/models` |
| `FORTHBRAIN_SMOLLM2` | Explicit full path to `SmolLM2-135M-Instruct-Q4_0.gguf` | `$FORTHBRAIN_MODELS_DIR/...` then `build/models/...` |
| `FORTHBRAIN_QWEN35_08B` | Explicit full path to `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` | `$FORTHBRAIN_MODELS_DIR/...` then `build/models/...` |
| `FORTHBRAIN_QWEN38_27B` | Explicit full path to `Qwen3.8-27B-UD-Q8_K_XL.gguf` | `$FORTHBRAIN_MODELS_DIR/...` then `build/models/...` |

Alternatively, start the CLI and pass any explicit file path to `/load`, or pass any file path directly to the server:

```sh
gforth-fast cli.fs
# fb> /load /path/to/SmolLM2-135M-Instruct-Q4_0.gguf

./tools/server/run-server.sh --model /path/to/Qwen3.5-0.8B-UD-Q8_K_XL.gguf --port 8081
```

For local test suites, you may also create an untracked, gitignored `.forthbrain.local.json` file at the repository root:

```json
{
  "models_dir": "/path/to/your/gguf-directory"
}
```
