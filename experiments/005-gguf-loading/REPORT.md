# Experiment 005 — GGUF Loading and Real Tensor Execution

**Result:** FORTHBrain now parses, validates, memory-maps, inspects, and executes numerical operations directly on **real neural network GGUF model weights** using a **100% pure-Forth GGUF v3 parser and Brain interface** (`src/gguf.fs`, `src/brain.fs`) backed by Gforth 1.0.2's installed POSIX `unix/mmap.fs` — **zero custom C parser or `mmap` wrapper code**.

- **Real model inspection up to `27.7 GiB`**: Independently verified against both our pure-Python GGUF parser (`tests/gguf_ref.py`) and pinned `libggml-base.dylib` (`gguf_init_from_file`) across **5 real GGUF files**:
  - `SmolLM2-135M-Instruct-Q4_0.gguf` (`87.6 MiB`, 37 KV, 272 tensors, **207 executable 2D `Q4_0` matrices**): loaded in **`0.88 ms`** with **`28.2 KiB`** Forth heap descriptors and `12.4 MiB` total process RSS.
  - `local-sample-q6_k.gguf` (`27.2 GiB`, 49 KV, 733 tensors): loaded in **`4.75 ms`** with **`73.1 KiB`** heap descriptors and `20.4 MiB` process RSS.
  - `local-sample-q8_0.gguf` (`27.7 GiB`, 53 KV, 866 tensors): loaded in **`5.34 ms`** with **`86.1 KiB`** heap descriptors and `20.4 MiB` process RSS.
  - `Qwen3.8-27B-mmproj-BF16.gguf` (`888.0 MiB`, 35 KV, 334 tensors): loaded in **`0.28 ms`** with **`34.0 KiB`** heap descriptors.
  - `ggml-vocab-qwen2.gguf` (`5.7 MiB`, 20 KV, 0 tensors): verified exact zero-tensor `data_offset` handling.
  - Every metadata key, type, tensor name, dimension, type ID, offset, storage size, and sampled/real tensor byte SHA256 matched both independent references with zero discrepancies.
- **Hardened malformed-input handling**: All **25** malformed GGUF fixtures (wrong magic, unsupported versions, big-endian v3, truncated headers/metadata/tensors, `2^60` string lengths, invalid/nested KV types, duplicates, bad alignments, invalid dims, `int64`/`uint64` overflows, removed/unknown GGML types, non-block-divisible `ne[0]`, misaligned offsets, EOF overruns) failed cleanly in isolated `gforth-fast` subprocesses with zero crashes (`SIGSEGV`/`SIGBUS`) and `brain-open? = 0`.
- **Direct real-model GEMV execution & interactive replacement**: Executed `matvec-q4-q8` directly against read-only `mmap`'d weight bytes of three real `SmolLM2-135M-Instruct-Q4_0.gguf` matrices (`blk.0.ffn_gate.weight` `1536×576`, `blk.0.attn_q.weight` `576×576`, `blk.15.ffn_up.weight` `1536×576`) across `fused4`, portable `scalar`, `rowloop`, `fused2`, `4T` parallel `pool-gemv`, and a runtime user-defined output intervention + restoration. All **21,312 real output row checks** passed the independent Python/NumPy oracle (`max_abs_error <= 2.33e-6`, matching pinned GGML `ggml_mul_mat`). Direct execution on `mmap` weights showed **zero alignment penalty** vs 64-byte-aligned heap copies (`16.39 µs` vs `16.34 µs` on `blk.0.ffn_gate.weight`) and outperformed pinned GGML by **`1.45×–1.54×` at `1T`** and **`1.60×–1.73×` at `4T`**.
- **Archive preservation**: Baseline commit `7c5e1f1` (Experiment 004). All **`81`** archived files across Experiments `001`, `001A`, `002`, `003`, `003A`, and `004` are checksum-verified unchanged (`previous_archives_unchanged = true`).

Artifacts: [`gguf-format.md`](gguf-format.md), [`brain-interface.md`](brain-interface.md), [`tensor-layout.md`](tensor-layout.md), [`memory-mapping.md`](memory-mapping.md), [`environment.json`](environment.json), [`correctness-results.json`](correctness-results.json), [`malformed-input-results.json`](malformed-input-results.json), [`real-tensor-results.json`](real-tensor-results.json), [`raw-results.csv`](raw-results.csv), [`summary-results.csv`](summary-results.csv), [`investigation-log.md`](investigation-log.md), [`repl-transcript.txt`](repl-transcript.txt), [`next-experiment.md`](next-experiment.md).

---

## 1. Real Model Inventory & Provenance

- **Pre-existing local models inspected (read-only, untouched)**: `24` GGUF v3 files (`5.7 MiB`–`71.5 GiB` across `~/dev/localGGUF`, `<local-model-dir>`, `~/dev/llama.cpp`) including `local-sample-q6_k.gguf`, `local-sample-q8_0.gguf`, `local-sample-model-d`, `local-sample-model-a`, `local-sample-model-b`, `local-sample-model-c`, and `out.gguf`. Every pre-existing local model used `q6_K`, `q8_0`, `bf16`, `f16`, `f32`, `q5_K`, or `q4_K` — **none contained `q4_0` tensors**.
- **User-approved real `Q4_0` model (kept out of Git in `build/models/`)**:
  - File: `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` bytes = `87.64 MiB`).
  - SHA256: `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`.
  - Source & license: `https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF` (Apache-2.0, derived from `HuggingFaceTB/SmolLM2-135M-Instruct`).
  - Contents: GGUF v3, `align = 32`, `data_off = 1,785,952`, `37` KV pairs (`llama` arch, `30` blocks, `d_model = 576`, `d_ff = 1536`, `vocab = 49,152`), `272` tensors (`207` executable 2D `q4_0`, `61` `f32`, `3` `q4_1`, `1` `q8_0`).

---

## 2. Performance & Resource Measurements (`15` Samples/Config, `530` Raw Samples)

### GGUF Loading, Parsing, Lookup & Memory Footprint

Median latencies (`15` samples, OS page cache warm after initial read; cold-disk latency was not forced):

| Model File | File / VA Size | `n_kv` / `n_t` | `open+mmap` | `parse_meta` | `parse_tdir` | **Total Load** | Mid Tensor Lookup | Forth Heap Descriptors | Peak Process RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M-Instruct-Q4_0.gguf` | `87.6 MiB` | `37 / 272` | `60 µs` | `660 µs` | `151 µs` | **`0.88 ms`** | `561 ns` | `28.2 KiB` | `12.4 MiB` |
| `Qwen3.8-27B-mmproj-BF16.gguf` | `888.0 MiB` | `35 / 334` | `10 µs` | `4 µs` | `264 µs` | **`0.28 ms`** | `709 ns` | `34.0 KiB` | `10.8 MiB` |
| `local-sample-q6_k.gguf` | `27,193.2 MiB` | `49 / 733` | `22 µs` | `3,503 µs` | `1,212 µs` | **`4.75 ms`** | `1,629 ns` | `73.1 KiB` | `20.4 MiB` |
| `local-sample-q8_0.gguf` | `27,701.5 MiB` | `53 / 866` | `24 µs` | `3,547 µs` | `1,768 µs` | **`5.34 ms`** | `1,982 ns` | `86.1 KiB` | `20.4 MiB` |

*(Note: `parse_meta` scales with tokenizer string-array length — `mmproj` has no tokenizer array so metadata parses in `4 µs`, whereas `248,320`-token models scan ~`10 MiB` of strings in place in `3.5 ms` with zero heap string duplication.)*

### Real Model Tensor GEMV (`SmolLM2-135M-Instruct-Q4_0.gguf`, `K = 576`)

Median latencies (`15` samples for repeated ops; `5` fresh-process runs for first/second call):

| Real Tensor (`M×K`, bytes) | First Call (fresh proc) | Second Call | Mapped `fused4` (`1T`) | Copied 64B `fused4` (`1T`) | Mapped `rowloop` (`1T`) | Pinned GGML (`1T`) | Mapped `fused4` (`4T`) | Copied 64B `fused4` (`4T`) | Pinned GGML (`4T`) | Forth/GGML (`1T` / `4T`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blk.0.ffn_gate.weight` (`1536×576`, `497.7 KiB`) | `42.0 µs` | `15.0 µs` | **`16.39 µs`** | `16.34 µs` | `21.22 µs` | `23.75 µs` | **`4.67 µs`** | `4.60 µs` | `7.49 µs` | **`145% / 160%`** |
| `blk.0.attn_q.weight` (`576×576`, `186.6 KiB`) | `19.0 µs` | `6.0 µs` | **`6.15 µs`** | `6.13 µs` | `8.10 µs` | `9.49 µs` | **`1.92 µs`** | `1.89 µs` | `3.32 µs` | **`154% / 173%`** |

Key findings:
- **Zero mapped-alignment penalty**: executing directly on `32`-byte-aligned `mmap` weights (`16.39 µs` / `4.67 µs`) matches 64-byte-aligned heap copies (`16.34 µs` / `4.60 µs`) within `0.3%–1.5%`.
- **First-access page-table population**: in a fresh process (OS page-cache warm), the first GEMV takes `~2.5×–3.1×` longer (`42 µs` vs `15 µs`) due to minor faults populating PTEs; subsequent calls run at full speed.
- **Interactive demo on real weights ([`repl-transcript.txt`](repl-transcript.txt))**: `examples/brain-repl-demo.fs` opened `SmolLM2-135M`, ran `blk.0.ffn_gate.weight` through `fused4`, portable `scalar`, `4T` parallel `rowloop`, a runtime-defined user intervention (`y[0]*2+1.5`, `y[r]+1.5`) wrapped with `wrap-stats` + `wrap-check-finite`, restored defaults, and closed cleanly in one continuous Gforth session.

---

## 3. Answers to the Fifteen Experiment Questions

1. **Can FORTHBrain independently parse real GGUF files?**
   Yes (verified). `src/gguf.fs` and `src/brain.fs` are written 100% in Forth (using Gforth's built-in `unix/mmap.fs`, zero C parser code) and parsed all 6 synthetic valid fixtures and all 5 tested real GGUF files (`5.7 MiB`–`27.7 GiB`).

2. **Which GGUF versions and metadata types are supported?**
   Little-endian **GGUF version 3** only (v1, v2, v4+, and big-endian v3 are rejected cleanly). All `13` GGUF v3 `enum gguf_type` values (`0..12`: `uint8`, `int8`, `uint16`, `int16`, `uint32`, `int32`, `float32`, `bool`, `string`, non-nested `array`, `uint64`, `int64`, `float64`) are supported and verified.

3. **Which tensor types are recognized?**
   All **36 active** GGML v3 types (`0..43` excluding the 8 removed enum IDs `4, 5, 31..33, 36..38`): `f32`, `f16`, `bf16`, `f64`, `f8_e4m3`, `i8..i64`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q8_1`, `q2_K..q8_K`, `iq1_s..iq4_xs`, `tq1_0`, `tq2_0`, `mxfp4`, `nvfp4`, `q1_0`, `q2_0` — with exact block/byte sizes verified against pinned `libggml-base.dylib`.

4. **Which tensor types are executable?**
   Two-dimensional **`Q4_0`** tensors (`type = 2`, `n_dims = 2`, `ne[0] % 32 == 0`) via `brain-matvec-q4-q8` / `matvec-q4-q8`. All other recognized types are inspectable with bounded read-only byte views (`brain-tensor-data`) and cleanly rejected by `brain-matvec-q4-q8`.

5. **Can FORTHBrain inspect large existing local models?**
   Yes (verified). Opened, mapped, and independently verified `local-sample-q6_k.gguf` (`27.2 GiB`, 733 tensors, `4.75 ms`), `local-sample-q8_0.gguf` (`27.7 GiB`, 866 tensors, `5.34 ms`), and `Qwen3.8-27B-mmproj-BF16.gguf` (`888 MiB`, 334 tensors, `0.28 ms`) using `< 87 KiB` heap descriptors and `~20 MiB` peak process RSS.

6. **Can it safely access original mapped tensor bytes?**
   Yes (verified). `brain-tensor-data` returns bounded read-only (`PROT_READ`, `MAP_PRIVATE`) pointers directly into the `mmap` region with zero weight copying, verified byte-for-byte via SHA256 against independent file reads.

7. **Does independent verification agree on tensor names, dimensions, types, offsets, and bytes?**
   Yes (verified). Across all 5 real GGUF files (`2,205` total tensors and `194` KV pairs), `src/gguf.fs` matched both our independent pure-Python parser (`tests/gguf_ref.py`) and pinned `libggml-base.dylib` on 100% of headers, KV keys/types, tensor names, dimensions, types, relative/absolute offsets, byte sizes, and verified tensor byte SHA256 checksums (`correctness-results.json`).

8. **Can FORTHBrain execute GEMV directly against a real model tensor?**
   Yes (verified). Executed `brain-matvec-q4-q8` directly against mapped bytes of `blk.0.ffn_gate.weight` (`1536×576`), `blk.0.attn_q.weight` (`576×576`), and `blk.15.ffn_up.weight` (`1536×576`) from `SmolLM2-135M-Instruct-Q4_0.gguf` (this is a single-tensor numerical operation on real weights, not full transformer inference).

9. **Do all independently validated output elements pass?**
   Yes (verified). All **21,312** real output row checks across 3 real tensors and 5 execution modes (`fused4`, portable `scalar`, `rowloop`, `fused2`, `4T` parallel `pool-gemv`) plus user intervention & restoration passed our independent Python/NumPy oracle (`max_abs_error <= 2.33e-6`, `max_err_over_bound <= 0.00236` for FP32 SIMD, matching pinned GGML `ggml_mul_mat`) with zero failures (`real-tensor-results.json`).

10. **Can a user interactively replace computation involving real model weights?**
    Yes (verified in `examples/brain-repl-demo.fs` / `repl-transcript.txt` and `test_04`). In one continuous Gforth session, users switched between `fused4`, portable `scalar`, `4T` parallel `rowloop`, defined and installed a runtime output intervention (`user-real-intervention`) composed with `wrap-stats` and `wrap-check-finite`, and restored exact default outputs.

11. **What are the parser's loading-time and memory costs?**
    `0.28 ms` (`888 MiB` mmproj) to `0.88 ms` (`88 MiB` SmolLM2-135M) to `4.75–5.34 ms` (`27.2–27.7 GiB` 27B–35B models); descriptor heap overhead is `56 B/KV + 96 B/tensor` (`28–86 KiB` total, zero duplication of tokenizer arrays); process RSS stays `11–20 MiB`.

12. **What malformed-input and lifetime limitations remain?**
    All 25 malformed test cases fail safely, but: (a) external truncation of an `mmap`'d file while open would trigger an unrecoverable POSIX `SIGBUS`; (b) single-open-Brain and quiescent-close enforcement rely on single-controller discipline rather than reference-counted pointers; (c) linear `O(N)` tensor lookup (`~0.56–1.98 µs`) is intentionally simple and unindexed.

13. **What quantization formats and numerical operations are required for our first complete model inference?**
    For `SmolLM2-135M-Instruct-Q4_0.gguf` (`207` `q4_0`, `61` `f32`, `3` `q4_1`, `1` `q8_0`): Forth-authored `FP32 → Q8_0` online activation quantization, `Q8_0` embedding lookup / `Q8_0 × Q8_0` GEMV, `Q4_1` GEMV (for the 3 `ffn_down` layers), plus `RMSNorm`, `RoPE`, grouped-query attention (`9:3` GQA) with KV cache, `SiLU`/`SwiGLU`, residual add, and `softmax`/`argmax` (proposals, not yet implemented).

14. **Which small model architecture should be our first inference target?**
    **`SmolLM2-135M-Instruct` (`llama` architecture, `Q4_0`, `87.6 MiB`, Apache-2.0)** — already verified in Experiment 005, standard Llama GQA decoder structure (`30` layers, `d_model = 576`, `d_ff = 1536`, `9/3` heads), and 76% of its tensors already run natively on Experiment 003/003A's `Q4_0 × Q8_0` kernels.

15. **What should Experiment 006 implement?**
    Implement and independently verify Forth-authored `FP32 → Q8_0` quantization, `Q8_0` / `Q4_1` GEMV, and core single-layer primitives (`RMSNorm`, `RoPE`, `SiLU`/`SwiGLU`, residual add — all replaceable via `Defer`), culminating in an independently verified **single transformer block (`blk.0`) forward pass** on real `SmolLM2-135M-Instruct-Q4_0.gguf` weights ([`next-experiment.md`](next-experiment.md)).
