# FORTHBrain Support & Troubleshooting

---

## 1. Gforth Version & Build Errors

- **`gforth: command not found` or Gforth `0.7.3` (`brew install gforth`):**
  FORTHBrain requires **Gforth 1.0.2** (`gforth --version` must print `gforth 1.0.2 arm64`). Build upstream `gforth-1.0.2.tar.xz` with Homebrew GCC (`CC=/opt/homebrew/bin/gcc-16`) per [`docs/installation.md`](installation.md)—Clang is rejected by upstream Gforth `configure`.
- **`libcc` / `dlopen` messages on first run:**
  On a cold `XDG_CACHE_HOME`, Gforth's `libcc` checks for cached wrappers (`dlopen(...) (no such file)`) and compiles them on demand. Ensure `XDG_CACHE_HOME="$PWD/build/gforth-cache"` points to a **writable** directory (do not rely on a read-only home cache).

---

## 2. Missing Native Libraries & Portable Fallback

- **Running without building `.dylib`s:**
  If `build/libforth_*.dylib` files have not been built, `cli.fs` and `server.fs` automatically fall back to the `portable` Forth backend with an informational notice. Force portable mode explicitly with `FORTHBRAIN_CONFIG=portable` (or `--backend portable` on the server).
- **Building the 16 native Apple ARM64 libraries:**
  Run `sh bench/build-engine.sh` from the repository root (requires only Gforth 1.0.2 and Xcode Command Line Tools `clang`, **not** `llama.cpp`).

---

## 3. Model Loading Diagnostics (`/load` / `fb-load`)

- **Model file not found:**
  Place verified `.gguf` files in `build/models/`, or export `FORTHBRAIN_MODELS_DIR=/path/to/ggufs` (or model-specific `FORTHBRAIN_SMOLLM2`, `FORTHBRAIN_QWEN35_08B`, `FORTHBRAIN_QWEN38_27B`). See [`docs/models.md`](models.md).
- **Model rejected on `/load`:**
  `v0.1.0-alpha.2` strictly admits only the three tested configurations (`SmolLM2-135M Q4_0`, `Qwen3.5-0.8B UD-Q8_K_XL`, `Qwen3.8-27B UD-Q8_K_XL`). Other quantizations or architectures (such as Qwen4 or MoE) are refused cleanly with a diagnostic while preserving any previously loaded Brain.
- **Must run from repository root:**
  Catalog files (`architectures/catalog.txt`, `backends/catalog.txt`, `chat/catalog.txt`) resolve relative to the repository root.

---

## 4. Server & SillyTavern HTTP `400` Errors

- **HTTP `400 feature_not_supported` (`repetition_penalty`, `min_p`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `tools`):**
  FORTHBrain fails closed instead of silently ignoring unimplemented samplers. Set penalties to neutral (`frequency_penalty=0`, `presence_penalty=0`, `min_p=0`, `repetition_penalty=1.0`) or strip unsupported keys in SillyTavern's **Excluded Parameters (YAML)**. See [`docs/sillytavern.md`](sillytavern.md).
- **HTTP `400 context_length_exceeded`:**
  Increase `--context` at server startup (up to `4096` for SmolLM2, `32768` for Qwen3.5) or reduce client `Context Size` to leave headroom for `--max-tokens`.
- **Slow 27B CPU prefill or high memory usage:**
  Pass `--gemm r002 --elem native --workers 10 --batch 8`. Compiled defaults use slower conservative kernels, and `Qwen3.8-27B` requires ~`28–30 GiB` RAM (`~27.72 GiB` peak RSS at `ctx=4096`). Use `SmolLM2-135M` (`~92 MB`) for lightweight testing.
