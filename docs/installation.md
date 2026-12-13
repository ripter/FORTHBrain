# Installing FORTHBrain and Prerequisites

This guide covers obtaining the supported **Gforth 1.0.2** runtime and building FORTHBrain's optional native ARM64 engine libraries from a clean checkout.

## Supported Host Platforms

- **Validated:** Apple Silicon (`arm64`) macOS (tested on Apple M3 Max, macOS 27.2.1, Xcode Command Line Tools / Apple Clang, Gforth 1.0.2 `arm64`).
- **Unvalidated:** Linux, x86_64 macOS, BSD, Windows, Raspberry Pi, and alternative Forth runtimes (`gforth` 0.7.3, VFX, SwiftForth, etc.). Portable Forth files are written without Apple numerical library dependencies, but have not been validated outside the tested Apple Silicon macOS environment.

## 1. Required Runtime: Gforth 1.0.2

FORTHBrain requires **Gforth 1.0.2** (`gforth` and `gforth-fast` built for 64-bit `arm64`).

> [!IMPORTANT]
> **Do not rely on package-manager default `gforth` packages.** For example, Homebrew's `gforth` formula currently packages **0.7.3**, which lacks Gforth 1.0.x features (`libcc` extensions, locals/syntax, and library layouts) required by FORTHBrain. Build Gforth **1.0.2** from upstream source.

### Build prerequisites for Gforth 1.0.2 on macOS

Upstream Gforth 1.0.2 `configure` explicitly rejects Clang (`configure: error: Clang has a long unfixed bug that makes it unsuitable to compile Gforth. Please use GCC instead`). On macOS you therefore need:

- **Xcode Command Line Tools** (`xcode-select --install`, providing `make`, `m4`, `clang`, `objdump`, and macOS SDK headers).
- **GCC** and **GNU Libtool** (e.g. via Homebrew: `brew install gcc libtool`). Note that `gcc` on macOS `/usr/bin/gcc` is an Apple Clang shim; pass the real GCC binary (such as `/opt/homebrew/bin/gcc-16`) via `CC=...`.
- **`xz`** (for extracting `.tar.xz`, or `tar` on modern macOS / `brew install xz`).

### Upstream source and isolated installation

Verified upstream source tarball:

- **URL:** `https://www.complang.tuwien.ac.at/forth/gforth/Snapshots/1.0.2/gforth-1.0.2.tar.xz`
- **SHA-256:** `4e7573845cdf3af71df6103040ec9e54eddf71adbb744a51e75bc0d644ddbd7e`
- **License:** GNU GPL-3.0-or-later (see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)).

Install into a prefix of your choice (for example `$HOME/local/gforth-1.0.2`):

```sh
curl -fSL -o gforth-1.0.2.tar.xz \
  "https://www.complang.tuwien.ac.at/forth/gforth/Snapshots/1.0.2/gforth-1.0.2.tar.xz"
shasum -a 256 gforth-1.0.2.tar.xz
# Expected: 4e7573845cdf3af71df6103040ec9e54eddf71adbb744a51e75bc0d644ddbd7e

tar -xf gforth-1.0.2.tar.xz
cd gforth-1.0.2

# Replace gcc-16 with your installed Homebrew GCC binary (ls /opt/homebrew/bin/gcc-*)
CC=/opt/homebrew/bin/gcc-16 ./configure --prefix="$HOME/local/gforth-1.0.2"
make -j 8
make install
```

Add the installed `bin/` directory to `PATH` or set `FORTHBRAIN_GFORTH`:

```sh
export PATH="$HOME/local/gforth-1.0.2/bin:$PATH"
# Or explicitly for launchers and build scripts:
export FORTHBRAIN_GFORTH="$HOME/local/gforth-1.0.2/bin/gforth-fast"

gforth --version
gforth-fast --version
# Expected: gforth 1.0.2 arm64
```

`gforth-fast` is strongly recommended for inference; `gforth` works for kernel generation, debugging, and portable checks.

## 2. Portable Execution (No Native Build Required)

Portable mode executes pure Forth numerical code without compiling any `libforth*.dylib` libraries:

- **Prerequisites:** Gforth 1.0.2 (`gforth-fast` or `gforth`), a writable `XDG_CACHE_HOME` for Gforth's `libcc` POSIX wrappers (`libc`, `pthread`, `mmap`, `socket`), and a supported GGUF model (see [`docs/models.md`](models.md)).
- **Compiler requirement:** Apple Clang (`clang`) is still used at runtime by Gforth's built-in `libcc` for standard POSIX wrappers (`unix/libc.fs`, `unix/pthread.fs`, `unix/mmap.fs`, `unix/socket.fs`), unless those wrappers are already cached in Gforth's installation directory.
- **Run from the repository root:**

```sh
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

# CLI (automatically falls back to portable when native libraries are absent)
gforth-fast cli.fs

# Or force portable mode explicitly
FORTHBRAIN_PORTABLE_CORE=1 gforth-fast cli.fs

# Standalone OpenAI-compatible server (portable mode)
./tools/server/run-server.sh --model smollm2 --backend portable --context 512 --max-tokens 64
```

## 3. Native Apple ARM64 Engine-Only Build (Recommended on Apple Silicon)

FORTHBrain's native ARM64 NEON/SDOT kernels are Forth-authored assembly generators (`src/arm64/*.fs`) compiled to 16 `build/libforth*.dylib` libraries.

- **Prerequisites:** Gforth 1.0.2, Apple Clang (`clang` from Xcode Command Line Tools), and `arm64` Darwin macOS.
- **Does NOT require:** `llama.cpp`, GGML, CMake, Git network fetches, or C reference competitors.

From the repository root:

```sh
sh bench/build-engine.sh
```

This writes all 16 `build/libforth*.dylib` libraries and verifies each one exists:
- `libforthneon.dylib`, `libforth_q4q8.dylib`, `libforth_gemv_q4q8.dylib`, `libforth_q8_0.dylib`, `libforth_q4_1.dylib`, `libforth_quantize.dylib`, `libforth_attn_cached.dylib`
- `libforth_f16.dylib`, `libforth_bf16.dylib`, `libforth_ssm.dylib`, `libforth_gemm.dylib`
- `libforth_r002_strict_bf16.dylib`, `libforth_r002_strict_f16.dylib`, `libforth_r002_gemm_bf16.dylib`, `libforth_r002_gemm_f16.dylib`
- `libforth_elementwise.dylib`

Once built, run with `FORTHBRAIN_LIBDIR="$PWD/build"` (or omit `FORTHBRAIN_LIBDIR` when running `cli.fs`, `server.fs`, or `tools/server/run-server.sh` from the repository root, which detect `build/libforth_q4q8.dylib` automatically).

## 4. Optional Python & Regression Environment

Python 3 is used for independent numerical oracles, HTTP/SSE server tests, and the regression suite:

```sh
python3 -m pip install -r requirements.txt
```

`requirements.txt` installs `numpy` and `requests`. Set model paths via environment variables if stored outside `build/models/` (see [`docs/models.md`](models.md)):

```sh
export FORTHBRAIN_MODELS_DIR=/path/to/your/gguf/directory
```

## 5. Optional Reference Validation & Full Research Build

If you want to run cross-engine `llama.cpp` / GGML comparison harnesses or C competitor benchmarks (`reference/*.c`, `bench/build-all.sh`):

- **Additional prerequisites:** Git, CMake, Make, `objdump`, and either network access to GitHub (`ggml-org/llama.cpp`) or a local `llama.cpp` checkout containing pinned commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`LLAMA_SOURCE=/path/to/llama.cpp`).
- Build the pinned CPU-only `llama.cpp` / GGML reference (`build/pinned-llama-build/`):

```sh
sh bench/build-reference-llama.sh
```

- Or run the full research + competitor + engine build:

```sh
sh bench/build-all.sh
```

`bench/build-opt-007a.sh` also runs standalone without pinned GGML headers: it builds the Forth-authored engine libraries and C competitor, and prints a notice skipping `libggml_opt_driver.dylib` if `build/pinned-ggml-source` is absent.

## 6. Runtime Environment Notes

- **Run from repository root:** Architecture (`architectures/catalog.txt`), backend (`backends/catalog.txt`), and chat (`chat/catalog.txt`) catalogs resolve relative to the repository root.
- **`XDG_CACHE_HOME` and `libcc` notices:** On a cold cache, Gforth's `libcc` compiles/links ABI wrappers into `$XDG_CACHE_HOME/gforth/arm64/libcc-tmp/`. Setting `XDG_CACHE_HOME="$PWD/build/gforth-cache"` keeps that cache local and writable. One-time `dlopen(...) (no such file)` messages on cold cache are Gforth checking whether a wrapper is pre-cached before building it; they are normal unless followed by a linker failure.
- **`OPENBLAS_NUM_THREADS=1`:** Recommended when running Python/NumPy oracle tests alongside Forth worker pools to avoid thread oversubscription.
