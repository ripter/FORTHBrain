# 011A — Engine-Only Build Validation (RB-5)

**Date:** 2026-12-13  
**Script added:** `bench/build-engine.sh`  
**Modified scripts:** `bench/build-opt-007a.sh`, `bench/build.sh`, `bench/build-q4_0-q8_0.sh`, `bench/build-gemv-q4_0-q8_0.sh`, `bench/build-attn-007d.sh`, `backends/apple-arm64/build.sh`

## 1. Separation of Dependencies

| Build target | Command | Requirements | Outputs |
|---|---|---|---|
| Portable execution | *(none)* | Gforth 1.0.2 (+ Clang at runtime for `libcc` POSIX wrappers on cold cache) | None required |
| Native ARM64 engine-only | `sh bench/build-engine.sh` | Gforth 1.0.2, Apple Clang | 16 `build/libforth*.dylib` files |
| Experiment 007A script (no GGML) | `sh bench/build-opt-007a.sh` | Gforth 1.0.2, Apple Clang | `libforth_q8_0`, `libforth_q4_1`, `libforth_quantize`, `libc_opt_007a`; skips `libggml_opt_driver.dylib` cleanly with diagnostic |
| Pinned `llama.cpp` reference | `sh bench/build-reference-llama.sh` | Git, CMake, Make, Clang, network or `LLAMA_SOURCE` at `fe14cad5...` | `build/pinned-llama-build/`, `build/llama-capture-*` |
| Full research build | `sh bench/build-all.sh` | All of the above + `objdump` | All engine libraries + C competitors + pinned `llama.cpp` |

## 2. Isolated Verification

Source files (`src/`, `architectures/`, `backends/`, `chat/`, `tools/`, `cli.fs`, `server.fs`, `forthbrain.fs`, `bench/`, `reference/`) were copied into an isolated directory `build/tmp/011a/eng-iso/` with **no** `build/` directory, **no** `pinned-ggml-source/`, and **no** `pinned-llama-build/`.

1. Ran `FORTHBRAIN_GFORTH=.../gforth-iso/bin/gforth sh bench/build-engine.sh`:
   - Exit code: `0`
   - Output: `Built 16 Forth-authored ARM64 engine libraries in build/.`
   - Raw log: [`logs/engine-only-build.log`](logs/engine-only-build.log)
2. Ran `FORTHBRAIN_GFORTH=.../gforth-iso/bin/gforth sh bench/build-opt-007a.sh` without pinned GGML headers:
   - Exit code: `0`
   - Output: `note: skipping libggml_opt_driver.dylib (pinned GGML source/build not present; run bench/build-reference-llama.sh if needed)` followed by `Built Experiment 007A native libraries and archived disassembly.`
   - Raw log: [`logs/build-opt-007a-no-ggml.log`](logs/build-opt-007a-no-ggml.log)
3. Ran `cli.fs` against the engine-only build with SmolLM2-135M (`/load smollm2`, `/elem native`, `/ops`, `/temperature 0`, `/max-tokens 12`, `Hello`):
   - Exit code: `0`
   - Verified `op-rmsnorm -> rms-norm-f32-forth-neon`, `op-silu-mul -> silu-mul-f32-forth-neon`, `op-vec-add -> vec-add-f32-forth-neon`, and reply `Hello. I'm a helpful AI assistant named SmolLM`.

## 3. Disposition of RB-5

**Resolved.** Engine-only native builds require zero `llama.cpp`/GGML headers, CMake, or network access; `bench/build-opt-007a.sh` handles missing pinned GGML gracefully; `docs/installation.md` documents all four tiers.
