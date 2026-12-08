# 010B.4 — Verified Server Quick Start

All commands below were executed and verified directly on Apple Silicon macOS with Gforth 1.0.2 (`gforth-fast`), native libraries under `build/`, and writable `XDG_CACHE_HOME`.

---

## 1. Prerequisites & Build Preparation

- **Gforth:** `1.0.2` (`gforth-fast` and `gforth` tested at `/Users/<user>/local/gforth-1.0.2/bin/`).
- **Native libraries (for `Qwen` and fast `SmolLM2`):** Build once from repository root:
  ```sh
  sh bench/build-all.sh
  ```
  Produces `build/libforth_*.dylib` (including `libforth_q8_0.dylib`, `libforth_bf16.dylib`, `libforth_ssm.dylib`, `libforth_attn_cached.dylib`, `libforth_r002_strict_bf16.dylib`, `libforth_r002_strict_f16.dylib`).
- **Environment variables (automatically defaulted by `tools/server/run-server.sh` when unset):**
  - `FORTHBRAIN_LIBDIR="$PWD/build"`
  - `XDG_CACHE_HOME="$PWD/build/gforth-cache-010b"` (note: relative `XDG_CACHE_HOME` paths are also normalized automatically by `tools/server/signal.fs` for both cold and warm caches)
  - `OPENBLAS_NUM_THREADS=1`
- **Default listen address & port coexistence:** `127.0.0.1:18632` (loopback only; avoids `8080` `llama.cpp`, `5000`/`8081` `luaLLM`, and `11434` Ollama). Verified active listener check showed port `5000` bound to macOS ControlCenter and `18632` unused.

---

## 2. Tested Launch Commands

### A. Primary Large-Model Server — `Qwen3.8-27B` (M3 Max Reference)
Uses `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (override via `FORTHBRAIN_QWEN38_27B`), `10` workers, batch `8`, native Qwen3.8 serializer, `--thinking off --preserve on`:
```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --port 18632 \
  --workers 10 \
  --batch 8 \
  --context 2048 \
  --thinking off \
  --preserve on \
  --max-tokens 256
```

### B. Lightweight Real-Model Server — `Qwen3.5-0.8B`
Uses `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (override via `FORTHBRAIN_QWEN35_08B`), `8` workers, batch `8`:
```sh
# Prefix-stable multi-turn reuse configuration:
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --port 18632 \
  --workers 8 \
  --batch 8 \
  --context 2048 \
  --thinking off \
  --preserve on \
  --chat-serializer qwen38-27b \
  --max-tokens 256
```
(Omit `--chat-serializer qwen38-27b` to run `qwen35-0.8b` with its exact GGUF native template.)

### C. Qualified Strict-Parity Native Execution (`R002` BF16/FP16)
Explicit opt-in only; experimental/research numerical configurations are never mandatory:
```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --port 18632 \
  --backend native \
  --strict 10 \
  --batch 8 \
  --context 512 \
  --thinking off \
  --preserve on \
  --max-tokens 64
```
(Use `--strict 8` for `qwen35-0.8b`.)

### D. Portable Execution (`SmolLM2-135M`, no native dylibs needed)
```sh
./tools/server/run-server.sh \
  --model smollm2 \
  --port 18632 \
  --backend portable \
  --context 512 \
  --max-tokens 64
```

### Stopping the Server
Send `SIGINT` (`Ctrl-C`) or `SIGTERM <pid>`; the server finishes any active accept poll slice (`<=250 ms`) and exits cleanly (`rc = 0`) with `server shutdown complete`.
