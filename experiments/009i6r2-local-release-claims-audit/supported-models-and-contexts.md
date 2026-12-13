# 009I.6.R2 — Supported Models and Contexts

**Reviewer:** Qwen4-35B-A3B (local). Sources: `README.md`,
`experiments/010a-unified-model-loading/supported-model-matrix.md`, GGUF metadata records
in the archives, and this review's digest check.

## 1. Exactly supported configurations

Support is per **configuration**, gated by a declarative supported-configuration table
and a per-configuration validation probe — not by file name and not by architecture
family. Three configurations are supported; everything else fails closed with a
diagnostic.

| Name (`/load`) | File | Size (B) | SHA-256 | Architecture | Tensor composition (recorded file) | Acquisition |
|---|---|---:|---|---|---|---|
| `smollm2` | `SmolLM2-135M-Instruct-Q4_0.gguf` | 91,893,088 | `bcc3af28…04b03` (recomputed by this review — matches) | `llama`, 30 layers, width 576, FFN 1536, 9/3 heads, vocab 49152 | f32=61, q4_0=207, q4_1=3, q8_0=1 | Pinned HuggingFace URL in README (bartowski, rev `09816acd…`) |
| `qwen35-0.8b` | `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` | 1,186,443,520 | `167183ae…805` | `qwen35`, 24 layers, width 1024, FFN 3584, 8/2 heads, full-attention interval 4 (18 GDN + 6 full-attn) | f32=133, f16=94, q8_0=93 (Q8_K_XL dynamic) | **No source URL in repository** — "supplied separately"; env `FORTHBRAIN_QWEN35_08B` |
| `qwen35-27b` | `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 31,457,991,680 | `af36ecb6…0377` | `qwen35`, 64 trunk layers, width 5120, FFN 17408, 24/4 heads, head len 256, full-attn interval 4, GDN inner 6144, vocab 248320 (+1 MTP block, excluded) | f32=360, q8_0=453 (26.29 GB), bf16=53 (5.14 GB) | **No source URL in repository** — env `FORTHBRAIN_QWEN38_27B` |

Notes:

- "Qwen3.5" and "Qwen3.8" are this repository's recorded file names for the Qwen-family
  GGUFs it validates; the repository documents no upstream publisher for either file.
  Public docs should state this plainly (name/size/digest, supplied separately) rather
  than implying an official download.
- The 27B configuration executes the **64-layer text trunk only**: the trailing MTP block
  and vision tensors are not executed. Any "27B support" statement must carry this.
- Other `qwen35`/`llama` GGUFs and unknown architectures are refused at load with a
  diagnostic listing supported configurations. Family support ≠ model support.
- Weights are not distributed with the repository (`build/` ignored); no `.gguf` is
  tracked (verified in the preliminary publication audit; nothing tracked contradicts it).

## 2. Context: four distinct concepts

| Concept | SmolLM2-135M | Qwen3.5-0.8B | Qwen3.8-27B |
|---|---|---|---|
| GGUF `model_metadata` context | 8192 | 262144 | 262144 |
| Maximum configurable (`--context` / `/context`) | 4096 | 32768 | 32768 (allocation-only at the top) |
| Qualified range (verified execution) | 1–4096 | 1–16384 (+ 32768 stretch allocation & bounded turns) | 1–16384 startup/allocation/multi-turn reuse/edit-Continue |
| Capacity-independent logits verified | — | 512 / 4096 / 16384 (incumbent path; >5,000 and >8,200-token actual execution) | 512 / 4096 / 16384 (incumbent path) |
| Actually exercised in the headline benchmark | — | — | **cap=4096, 55- and 185-token prompts** |

Rules for public wording:

1. Never describe a 32K *allocated* context as fully qualified 32K inference. For the
   27B, 32768 is allocation-only; qualified execution tops out at 16384, and long 27B
   prefills take minutes (~13–19 tok/s).
2. The headline 27B benchmark (B1) ran at capacity 4096 with a 55-token prompt. It is
   evidence about short-prompt throughput, not about long-context behavior.
3. Distinguish "advertised GGUF context length" (metadata) from what the engine
   allocates and from what has been executed. The README already separates these; 011A
   must not collapse them while rewriting.

## 3. Per-configuration limitations (carry into release notes)

| Model | Limitations |
|---|---|
| SmolLM2-135M | Sequential prefill only (`/batch N` falls back to per-token); no performance claim for native elementwise (numerically verified, never benchmarked); no batched-prefill support |
| Qwen3.5-0.8B | Reference profile is portable-only; batched prefill validated to effective batch 8 at 8 workers; native-elementwise performance measured (1.45–1.50×) but SmolLM2-class gains unmeasured |
| Qwen3.8-27B | Text trunk only (no MTP, no vision); ~28 GiB RSS (mostly mmap); validated at 10 workers; long prefills take minutes; one architecture package per process; `nw=1`, portable fallback and non-4096 capacities not exercised in the bounded 27B qualification (covered on 0.8B) |