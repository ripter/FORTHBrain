# Third-Party Notices, Licensing, and Provenance

> **Important disclaimer:** This document records component provenance and observed upstream license declarations for transparency. **It is not legal advice**, and a successful technical or numerical review does **not** establish legal or licensing compliance for any particular distribution or deployment.

## Component Inventory

| Component | Role in FORTHBrain | Observed Upstream License | Provenance / Pinned Source |
|---|---|---|---|
| **FORTHBrain source** (`src/`, `architectures/`, `backends/`, `bench/`, `tests/`, `tools/`, `examples/`, `reference/`, `docs/`) | Forth engine, GGUF parser/tokenizer, chat serializers, OpenAI-compatible HTTP server, optional C timing competitors, Python tests, documentation | **MIT** (`LICENSE`, `Copyright (c) 2026 Chris Richards`) | This repository |
| **FORTHBrain generated native code** (`src/arm64/*.fs`, `backends/apple-arm64/*.fs`, `build/libforth*.dylib` when built locally) | Forth-authored ARM64/NEON/SDOT instruction encoders and minimal C ABI dispatch wrappers authored in FORTHBrain | **MIT** (`Copyright (c) 2026 Chris Richards`); built locally against macOS system headers (`libSystem`, `-lm`, `-lpthread`) | This repository |
| **FORTHBrain branding & website assets** (`assets/`, `site/`) | Original vector logos, icons, social preview graphics, architecture diagrams, benchmark charts, and static HTML/CSS/JS site | **MIT** (`Copyright (c) 2026 Chris Richards`) | This repository |
| **Gforth 1.0.2** (`gforth`, `gforth-fast`, `gforth-itc`, `libcc`) | Separately installed GNU Forth runtime and C ABI glue infrastructure (not bundled in this Git repository) | **GPL-3.0-or-later** (some components carry separate notices) | [GNU Gforth 1.0.2](https://www.complang.tuwien.ac.at/forth/gforth/Snapshots/1.0.2/gforth-1.0.2.tar.xz) |
| **llama.cpp / GGML** | Optional independent CPU reference library (`libggml-cpu`, `libllama`) and capture-tool dependency (not linked into FORTHBrain's normal inference engine) | **MIT** (copyright 2023–2026 the ggml authors) | `https://github.com/ggml-org/llama.cpp` pinned commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` |
| **SmolLM2-135M-Instruct** (`Q4_0` GGUF) | Quick-start / reference transformer weights (not committed to Git; downloaded separately) | **Apache-2.0** (`general.license = apache-2.0`; base: `HuggingFaceTB/SmolLM2-135M-Instruct`, quantized by Bartowski) | [bartowski/SmolLM2-135M-Instruct-GGUF @ `09816acd...`](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf) |
| **Qwen3.5-0.8B** (`UD-Q8_K_XL` GGUF) | Supported small hybrid Gated DeltaNet + full-attention weights (not committed to Git; downloaded separately) | **Apache-2.0** (`general.license = apache-2.0`; base: `Qwen/Qwen3.5-0.8B`, quantized by Unsloth) | [unsloth/Qwen3.5-0.8B-GGUF @ `6ab46149...`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-UD-Q8_K_XL.gguf) |
| **Qwen3.8-27B** (`UD-Q8_K_XL` GGUF) | Supported large hybrid Gated DeltaNet + full-attention weights (not committed to Git; downloaded separately) | **Apache-2.0** (`general.license = apache-2.0`; base: `Qwen/Qwen3.8-27B`, quantized by Unsloth) | [unsloth/Qwen3.8-27B-GGUF @ `4af51b35...`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q8_K_XL.gguf) |
| **GCC 16 (runtime/build), GNU libtool, macOS System Libraries, Python 3, NumPy, Requests** | Build/runtime toolchain (`gcc`, `libtool`, `libc`, `libpthread`, `libm`, `mmap`), Python regression/reference tests | Respective upstream licenses (GPL-3.0-with-GCC-exception, GPL-2.0+, Apple SDK terms, PSF, BSD-3-Clause, Apache-2.0) | Separately installed host dependencies |

## Attribution Requirements

- **FORTHBrain attribution:** Retain `LICENSE` (`MIT`, `Copyright (c) 2026 Chris Richards`) across copies or substantial portions of the Software, including branding and static website sources.
- **Model attribution:** Credit upstream authors and GGUF packagers (**HuggingFaceTB** & **Bartowski** for `SmolLM2-135M-Instruct-Q4_0.gguf`; **Qwen** & **Unsloth** for `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` and `Qwen3.8-27B-UD-Q8_K_XL.gguf`) and comply with Apache-2.0 license, `NOTICE`, and modification-notice obligations whenever referencing or redistributing model files.
- **Reference engine attribution:** Retain the MIT copyright and license notice for `llama.cpp` / GGML (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) whenever referencing or shipping builds linked against it.
- **Gforth runtime attribution:** Gforth is a separately installed GNU GPL-3.0-or-later runtime. Consult the [Gforth Image Licensing Issues](https://www.complang.tuwien.ac.at/forth/gforth/Docs-html/Image-Licensing-Issues.html) documentation before saving or distributing Gforth images.

## Unresolved Licensing & Distribution Questions

The following questions are **not resolved** by source-level MIT labeling or by technical reviews and require owner / legal review before any binary, bundle, container, or weight-bearing distribution:

1. **Gforth GPL interaction:** While FORTHBrain's own source files are MIT-licensed, Gforth (`gforth` / `gforth-fast`) and `libcc` runtime C-glue helpers are GPL-3.0-or-later. Source-only distribution where users supply Gforth separately avoids bundling Gforth binaries, whereas distributing containers, binaries, or pre-saved Gforth images requires verifying GPL-3.0 obligations.
2. **Transitive dependency notice inventory:** A complete machine-generated license and notice bundle for transitive OS, GCC/libtool, OpenSSL/CMake, Python/NumPy/Requests packages is not included in this source repository.
3. **Model weight redistribution:** All GGUF weights are intentionally excluded (`build/` is gitignored). Users download weights directly from Hugging Face under Apache-2.0.
4. **Line-by-line authorship & historical reference-check clearance:** Technical release audits have verified that FORTHBrain's Forth/ARM64 kernels do not link or copy GGML C kernels, though a formal legal provenance audit of every line across the codebase and early test files has not been conducted.
5. **macOS `binutils`/`clang` and GCC host dependencies:** Documented source builds of Gforth 1.0.2 on macOS use Homebrew GCC (`gcc-16`) and GNU `libtool`, while engine-only `.dylib` builds invoke system `clang` against macOS system headers only (`-lm`, `-lpthread`).
6. **Future compiled-binary or installer distribution:** No legal clearance or assurance is implied for future prebuilt `.dylib` tarballs, `.dmg` bundles, or container images.
