# 011A — Gforth 1.0.2 Installation Validation (RB-2)

**Date:** 2026-12-13  
**Host:** Mac15,9 (Apple M3 Max, arm64, macOS 27.2.1)  
**Owner Gforth installation:** `/Users/<user>/local/gforth-1.0.2` (left completely unmodified)

## 1. Findings

1. **Distribution / Homebrew default is insufficient:**
   - `brew info gforth` reports `gforth: stable 0.7.3 (bottled)`. Gforth 0.7.3 does not satisfy FORTHBrain's Gforth 1.0.2 requirement.
2. **Upstream source verified:**
   - URL: `https://www.complang.tuwien.ac.at/forth/gforth/Snapshots/1.0.2/gforth-1.0.2.tar.xz`
   - Size: `4,821,764` bytes (`4.6M` in directory index)
   - SHA-256: `4e7573845cdf3af71df6103040ec9e54eddf71adbb744a51e75bc0d644ddbd7e`
   - Note: `https://ftp.gnu.org/gnu/gforth/gforth-1.0.2.tar.xz` returned HTTP `404 Not Found` at verification time; `complang.tuwien.ac.at` is the authoritative upstream distribution verified here.
3. **GCC requirement on macOS:**
   - Running `./configure` with default macOS `gcc` (Apple Clang 21.0.0) fails with:
     `configure: error: Clang has a long unfixed bug that makes it unsuitable to compile Gforth. Please use GCC instead`
   - Configuring with Homebrew GCC 16 (`CC=/opt/homebrew/bin/gcc-16`) and Homebrew `libtool` succeeds.
4. **Build-time cache requirement:**
   - During `make`, Gforth builds `gforth.fi` using `libcc` (`unix/libc.fs`, `unix/pthread.fs`), which writes compiled wrappers under `$XDG_CACHE_HOME` / `$HOME/.cache`. In clean/restricted environments where `HOME` is unset or non-writable, `XDG_CACHE_HOME` and `HOME` must point to a writable directory during `make` and `make install`.

## 2. Isolated Verification Run

Tarball extracted to `build/tmp/011a/gforth-src/gforth-1.0.2` and installed into `build/tmp/011a/gforth-iso`:

```sh
CC=/opt/homebrew/bin/gcc-16 ./configure --prefix="$PWD/../../gforth-iso"
XDG_CACHE_HOME="$PWD/../../gforth-build-cache" HOME="$PWD/../../gforth-build-home" make -j 8
XDG_CACHE_HOME="$PWD/../../gforth-build-cache" HOME="$PWD/../../gforth-build-home" make install
```

Raw logs archived at:
- [`logs/gforth-configure.log`](logs/gforth-configure.log)
- [`logs/gforth-make.log`](logs/gforth-make.log)
- [`logs/gforth-install.log`](logs/gforth-install.log)

### Observed outputs

- `build/tmp/011a/gforth-iso/bin/gforth --version` → `gforth 1.0.2 arm64`
- `build/tmp/011a/gforth-iso/bin/gforth-fast --version` → `gforth 1.0.2 arm64`
- `otool -L build/tmp/011a/gforth-iso/bin/gforth-fast` → `/usr/lib/libSystem.B.dylib`
- `gforth-fast -e 'require forthbrain.fs depth . fdepth . bye'` → `0 0` (exit 0)
- `FORTHBRAIN_GFORTH=.../gforth sh bench/build-engine.sh` → built all 16 `libforth*.dylib` libraries (exit 0)
- `cli.fs` with `/load smollm2`, `/elem native`, `/ops`, `/temperature 0`, `/max-tokens 12`, `Hello` → `Hello. I'm a helpful AI assistant named SmolLM` (exit 0)

## 3. Disposition of RB-2

**Resolved.** Documented in [`docs/installation.md`](../../docs/installation.md) and linked from `README.md`.
