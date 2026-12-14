# FORTHBrain 011A — Model Acquisition & Digest Verification (X3)

**Issue reference:** `009I.6.R2` item `X3` ("Exact acquisition sources for the two supported Qwen GGUF models are missing")  
**Status:** **RESOLVED** — all three supported models verified against live Hugging Face API metadata, pinned commit SHAs, HTTP `HEAD` `X-Linked-Etag` / `X-Linked-Size` headers, GGUF metadata headers, and local file SHA-256 digests (`logs/hf-model-probes.log`, `logs/qwen27b-sha256.txt`).

## Verified Model Artifacts

### 1. `SmolLM2-135M-Instruct-Q4_0.gguf`

- **Hugging Face Repository:** `bartowski/SmolLM2-135M-Instruct-GGUF`
- **Quantizer / Base Model:** `bartowski` / `HuggingFaceTB/SmolLM2-135M-Instruct`
- **Verified Revision (Commit SHA):** `09816acd5d99df7be770d85ea30822623dab342c`
- **Verified Resolve URL:** `https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf`
- **HTTP HEAD Verification:** `302` redirect to `us.aws.cdn.hf.co`, `X-Linked-Size: 91893088`, `X-Linked-Etag: "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"`
- **Local File Digest (`build/models/SmolLM2-135M-Instruct-Q4_0.gguf`):**
  `91,893,088` bytes, SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03` (**exact match**)
- **GGUF Metadata:** `general.architecture=llama`, `general.name=Smollm2 135M 8k Lc100K Mix1 Ep2`, `llama.block_count=30`, `llama.context_length=8192`, `llama.embedding_length=576`, `llama.vocab_size=49152`, `general.file_type=2` (`Q4_0`), `general.license=apache-2.0`

### 2. `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`

- **Hugging Face Repository:** `unsloth/Qwen3.5-0.8B-GGUF`
- **Quantizer / Base Model:** `Unsloth` / `Qwen/Qwen3.5-0.8B`
- **Verified Revision (Commit SHA):** `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`
- **Verified Resolve URL:** `https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
- **HTTP HEAD Verification:** `302` redirect to `us.aws.cdn.hf.co`, `X-Linked-Size: 1186443520`, `X-Linked-Etag: "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805"`
- **Local File Digest (`/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`):**
  `1,186,443,520` bytes, SHA-256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805` (**exact match**)
- **GGUF Metadata:** `general.architecture=qwen35`, `general.name=Qwen3.5-0.8B`, `qwen35.block_count=24`, `qwen35.context_length=262144`, `qwen35.embedding_length=1024`, `general.file_type=7`, `general.license=apache-2.0`

### 3. `Qwen3.8-27B-UD-Q8_K_XL.gguf`

- **Hugging Face Repository:** `unsloth/Qwen3.8-27B-GGUF` (Note: distinct from `unsloth/Qwen3.5-27B-GGUF`, whose `UD-Q8_K_XL` is `35,528,652,704` B / SHA-256 `40bfd160...`)
- **Quantizer / Base Model:** `Unsloth` / `Qwen/Qwen3.8-27B`
- **Verified Revision (Commit SHA):** `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`
- **Verified Resolve URL:** `https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q8_K_XL.gguf`
- **HTTP HEAD Verification:** `302` redirect to `us.aws.cdn.hf.co`, `X-Linked-Size: 31457991680`, `X-Linked-Etag: "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"`
- **Local File Digest (`/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`):**
  `31,457,991,680` bytes, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` (**exact match**)
- **GGUF Metadata:** `general.architecture=qwen35`, `general.name=Qwen3.8-27B`, `qwen35.block_count=65`, `qwen35.context_length=262144`, `qwen35.embedding_length=5120`, `general.file_type=15`, `general.license=apache-2.0`

## User Documentation Created

- Added [docs/models.md](../../docs/models.md) documenting download sources, digests, licenses, model-specific limitations, accessible SmolLM2 quick start, and `FORTHBRAIN_*` / `FORTHBRAIN_MODELS_DIR` configuration.
