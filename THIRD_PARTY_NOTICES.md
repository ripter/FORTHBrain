# Third-Party Notices, Licensing, and Provenance

> **Important disclaimer:** This document records component provenance and observed upstream license declarations for transparency. **It is not legal advice**, and a successful technical or numerical review does **not** establish legal or licensing compliance for any particular distribution or deployment.

## Component Inventory

| Component | Role in FORTHBrain | Observed Upstream License | Provenance / Pinned Source |
|---|---|---|---|
| **FORTHBrain source** (`src/`, `bench/`, `tests/`, `examples/`, `reference/`) | Forth model/kernel orchestration, Forth-authored ARM64 assembly generators, independent C competitors, Python oracles/tests | **MIT** (`LICENSE`, copyright 2026 FORTHBrain contributors) | This repository |
| **Gforth 1.0.2** (`gforth`, `gforth-fast`, `gforth-itc`, `libcc`) | Separately installed GNU Forth runtime and C ABI glue infrastructure (not bundled in this Git repository) | **GPL-3.0-or-later** (some components carry separate notices) | [GNU Gforth 1.0.2](https://www.complang.tuwien.ac.at/forth/gforth/) |
| **llama.cpp / GGML** | Independent CPU reference library (`libggml-cpu`, `libllama`) and capture-tool dependency (not used as a Forth kernel; no GGML code copied into Forth kernels) | **MIT** (copyright 2023–2026 the ggml authors) | `https://github.com/ggml-org/llama.cpp` pinned commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` |
| **SmolLM2-135M-Instruct** (base model) | Reference transformer weights (not committed to Git) | **Apache-2.0** (`general.license = apache-2.0`) | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |
| **SmolLM2-135M-Instruct-Q4_0.gguf** (quantized weights) | Pinned Q4_0 GGUF weight file (`91,893,088` bytes, SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`) | **Apache-2.0** (derived from HuggingFaceTB upstream model; quantized by Bartowski) | [bartowski/SmolLM2-135M-Instruct-GGUF @ `09816acd5d99df7be770d85ea30822623dab342c`](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf) |
| **Python 3 / NumPy / CMake / Apple Xcode Toolchain** | Test orchestration, independent numerical oracles, assembly/linking, OS/POSIX threading and `mmap` | Respective upstream licenses (PSF, BSD-3-Clause, BSD-3-Clause, Apple SDK terms) | Separately installed host dependencies |

## Attribution Requirements

- **Model attribution:** Credit **HuggingFaceTB** (`SmolLM2-135M-Instruct`, Apache-2.0) and **Bartowski** (`SmolLM2-135M-Instruct-GGUF`, revision `09816acd5d99df7be770d85ea30822623dab342c`) when referencing or redistributing the reference model artifact, and retain applicable Apache-2.0 license, `NOTICE`, and modification notices.
- **Reference engine attribution:** Retain the MIT copyright and license notice for `llama.cpp` / GGML (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) whenever referencing or shipping builds linked against it.
- **Gforth runtime attribution:** Gforth is a separately installed GNU GPL-3.0-or-later runtime. Consult the [Gforth Image Licensing Issues](https://www.complang.tuwien.ac.at/forth/gforth/Docs-html/Image-Licensing-Issues.html) documentation before saving or distributing Gforth images.

## Unresolved Licensing & Distribution Questions

The following questions are **not resolved** by source-level MIT labeling or by technical reviews and require independent legal review before any binary, bundle, container, or weight-bearing distribution:

1. **Gforth GPL interaction:** Whether any specific packaging, dynamic ABI/libcc wrapper cache, or saved Gforth image triggers GPL-3.0-or-later reciprocal source-distribution obligations. Do not assume that invoking Gforth as an external runtime automatically eliminates all GPL obligations in a packaged distribution.
2. **Transitive dependency notice inventory:** A complete machine-generated license and notice bundle for all transitive OS, compiler-runtime, OpenSSL/CMake, and Python/NumPy packages is not included in this source repository.
3. **Model weight redistribution:** Weights are intentionally excluded from Git (`build/` is ignored). Any party redistributing `SmolLM2-135M-Instruct-Q4_0.gguf` must independently verify Apache-2.0 notice, attribution, and modification-notice obligations.
4. **Line-by-line authorship clearance:** Neither Experiment 008A nor Experiment 008B performed a legal provenance or copyright-clearance audit of every line of code.
