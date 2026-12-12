# 009I.6 — Execution Selection Guide

## 1. Defaults & Design Principle

`incumbent` remains the default for `op-rmsnorm`, `op-silu-mul`,
`op-sigmoid-mul`, and `op-vec-add` (portable Forth implementations in
`src/nn-ops.fs`) after `backend-load`, `forthbrain-use-native`, and
`forthbrain-parallel-on`.

The qualified Forth-authored ARM64 NEON elementwise and normalization
implementations (`libforth_elementwise.dylib`) are explicitly opt-in and compose
orthogonally with:
- single-worker (`--workers 1`) and pooled (`--workers N`) native execution,
- `--gemm incumbent` or `--gemm r002`, and
- `--strict` (009I.5B strict-parity GEMV).

## 2. Interactive CLI Selection (`cli.fs`)

- `/elem` — display current elementwise/normalization selection (`incumbent` or `native`).
- `/elem native` — activate native ARM64 NEON elementwise & normalization (`forthbrain-elem-on`). Rejected if `/portable` or `/profile reference` is active.
- `/elem incumbent` — restore portable incumbent elementwise & normalization (`forthbrain-elem-off`), preserving active `/workers`, `/strict`, and `/gemm` settings.
- `/workers N` — automatically re-applies `/elem native` at the new worker count (`1` = serial native, `>1` = pooled `pool-silu-mul`/`pool-sigmoid-mul` + serial NEON `rms-norm`/`vec-add`).
- `/portable` and `/native` — reset `/elem` back to `incumbent`.

## 3. Standalone Server Selection (`tools/server/api.fs` & `run-server.sh`)

- CLI flag: `--elem incumbent|native` (default: `incumbent`).
- Environment variable: `FORTHBRAIN_ELEM=incumbent|native`.
- Rejects `--backend portable --elem native` with `server: native elementwise kernels require native execution`.
- Reports `"elem": "incumbent"|"native"` in `GET /health` under `"model"` and prints `elem: native` in the startup banner.

### Copy-Ready Startup Commands

**Qwen3.8-27B (production configuration, native elementwise + incumbent GEMM):**
```sh
./tools/server/run-server.sh \
  --model /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  --workers 10 \
  --batch 8 \
  --context 4096 \
  --elem native \
  --thinking off \
  --preserve on \
  --port 8081
```

**Qwen3.8-27B (combined `--gemm r002 --elem native`):**
```sh
./tools/server/run-server.sh \
  --model /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  --workers 10 \
  --batch 8 \
  --context 4096 \
  --gemm r002 \
  --elem native \
  --thinking off \
  --preserve on \
  --port 8081
```

**Qwen3.5-0.8B (validation / rapid local serving):**
```sh
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --workers 8 \
  --batch 8 \
  --context 4096 \
  --elem native \
  --thinking off \
  --preserve on \
  --port 8081
```

## 4. Forth Programmatic API (`backends/apple-arm64/backend.fs`)

- `forthbrain-elem-on ( -- )` — activates qualified native elementwise & normalization (`rms-norm-f32-forth-neon`, `vec-add-f32-forth-neon`, and `pool-silu-mul` / `pool-sigmoid-mul` when worker pool is active, or `silu-mul-f32-forth-neon` / `sigmoid-mul-f32-forth-neon` in single-worker mode). Throws if pool is busy or native backend is inactive.
- `forthbrain-elem-off ( -- )` — restores portable incumbent words.
- `fb-use-portable` / `q35m-use-portable` — restores all portable bindings including `op-vec-add`.
