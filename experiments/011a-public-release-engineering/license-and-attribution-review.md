# FORTHBrain 011A — License & Attribution Review

**Scope:** Review of `LICENSE`, `THIRD_PARTY_NOTICES.md`, Forth engine source, generated native ARM64 libraries, Gforth 1.0.2 runtime dependency, optional `llama.cpp`/`GGML` reference tooling, platform libraries, and supported model licenses for the proposed `v0.1.0-alpha.1` source-only developer preview.

> **Disclaimer:** This is a technical and provenance inventory, not legal advice. License boundaries below reflect observed upstream declarations and build dependencies; unresolved legal questions are flagged explicitly for owner review.

## 1. Software License vs Runtime & Optional Dependencies

- **FORTHBrain Repository License (`LICENSE`):** MIT License (`Copyright (c) 2026 FORTHBrain contributors`). Applies to all FORTHBrain-authored `.fs`, `.sh`, `.py`, `.c`, and Markdown source files in this repository. No license change was made.
- **No GGML Coupling in Runtime Engine:** Verified via `bench/build-engine.sh` and `experiments/011a-public-release-engineering/engine-only-build-validation.md`: all 16 `libforth*.dylib` engine libraries compile cleanly with system `clang` linking only macOS `libSystem` / `-lm` / `-lpthread` when pinned GGML/llama.cpp headers and libraries are absent. None of the runtime engine `.fs` or `.dylib` components include GGML code or link `libggml` / `libllama`.
- **Generated Native Code (`src/*`, `backends/apple-arm64/`):** Forth-authored ARM64/NEON/SDOT instruction encoders emit raw machine-code bytes or minimal C dispatch wrappers authored inside FORTHBrain under MIT. No third-party assembler library is embedded.
- **Gforth 1.0.2 Runtime (GPL-3.0-or-later):** Not bundled in Git. Users install Gforth 1.0.2 independently from upstream (`https://www.complang.tuwien.ac.at/forth/gforth/Snapshots/1.0.2/gforth-1.0.2.tar.xz`). Note that Gforth compiles `libcc` C-glue wrappers (`~/.cache/gforth/...` / `$XDG_CACHE_HOME/...`) locally on the user's machine at runtime (`c-library` bindings in `src/compat-libc.fs`, `src/pthread-ffi.fs`, `src/mmap-ffi.fs`, `backends/apple-arm64/*.fs`). FORTHBrain does **not** ship compiled `.so` caches or saved Gforth images.
- **Optional Reference Tooling (`llama.cpp` / GGML):** Pinned upstream commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` is MIT-licensed. Only downloaded/built optionally by developers running reference parity tests or competitor benchmarks (`bench/build-reference-llama.sh`, `bench/build-opt-007a.sh`). Not distributed inside FORTHBrain source tracking.
- **Python Test Dependencies:** `requirements.txt` (`numpy>=1.24`, BSD-3-Clause; `requests>=2.28`, Apache-2.0) + Python standard library. Required only for running automated test/reference scripts (`tests/`), not for normal CLI or HTTP server execution (`gforth-fast`).

## 2. Supported Model Licenses & Attribution

All three supported GGUF artifacts declare **Apache-2.0** (`general.license = apache-2.0`) in both their GGUF headers and upstream Hugging Face repository metadata:

1. **`SmolLM2-135M-Instruct-Q4_0.gguf`** — Base model `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0); GGUF quantized by `bartowski` (`bartowski/SmolLM2-135M-Instruct-GGUF`).
2. **`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`** — Base model `Qwen/Qwen3.5-0.8B` (Apache-2.0); GGUF quantized by `Unsloth` (`unsloth/Qwen3.5-0.8B-GGUF`).
3. **`Qwen3.8-27B-UD-Q8_K_XL.gguf`** — Base model `Qwen/Qwen3.8-27B` (Apache-2.0); GGUF quantized by `Unsloth` (`unsloth/Qwen3.8-27B-GGUF`).

No model weights are committed to Git or redistributed by FORTHBrain. Users acquire them directly from Hugging Face (see `docs/models.md`).

## 3. Demonstration & Test Content Provenance

- All prompts in `examples/activation-research-demo.fs` and `docs/demonstrations.md` use short synthetic text authored within the repository (e.g., `"The gym is clean and reliable."`, `"You are Sera Voss..."` synthetic meteorological quartermaster card from Experiment 009I.6).
- Zero private owner character cards or third-party proprietary prompts are shipped in active examples or public docs.

## 4. Assessment & Open Questions for Owner Review

- **Notice completeness for source-only preview:** `LICENSE` (MIT) and updated `THIRD_PARTY_NOTICES.md` accurately separate FORTHBrain's MIT source from separately installed Gforth (GPL-3.0-or-later), optional pinned `llama.cpp` (MIT), and user-downloaded Apache-2.0 GGUF models.
- **Unresolved questions flagged for owner before any binary/container release:**
  1. Confirm whether any future binary release or prebuilt Docker/tarball distribution would bundle Gforth/libcc artifacts (requiring GPL-3.0 compliance packaging).
  2. Decide whether the repository contributor copyright holder string (`Copyright (c) 2026 FORTHBrain contributors`) in `LICENSE` should remain collective or name the legal author/entity before publishing.
