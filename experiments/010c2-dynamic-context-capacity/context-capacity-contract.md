# 010C.2 — Context-Capacity & Resource-Allocation Contract

## 1. Distinct Concepts Across Engine, Server, and CLI

FORTHBrain now separates five distinct context quantities everywhere (`forthbrain.fs`, `src/generate-cached.fs`, `tools/server/api.fs`, `tools/cli/cli.fs`):

1. **`model_metadata` (`fb-model-context`)**: The context length advertised in GGUF metadata (`llama.context_length = 8192` for `SmolLM2-135M`; `qwen35.context_length = 262144` for `Qwen3.5-0.8B` and `Qwen3.8-27B`). Informational only — FORTHBrain **never** automatically allocates `model_metadata`.
2. **`max_supported` (`fb-max-context`)**: The architectural & qualified ceiling for the loaded model (`min(CGEN-MAX-CONTEXT, arch-max-context)`):
   - `SmolLM2-135M` (`llama`): `4096` (`SMOLLM2-MAX-CONTEXT`, matching `src/kv-cache.fs` Experiment 007C safe ceiling).
   - `Qwen3.5-0.8B` / `Qwen3.8-27B` (`qwen35`): `32768` (`Q35-MAX-CONTEXT`, bounded by `qwen35.context_length`).
   - `Fixture` test arch: `16`.
3. **Requested context capacity (`--context`, `/context N`, `fb-load max-seq`)**: Explicit user configuration (server default `2048`). Validated before finalizing load:
   - CLI `/context N` and server CLI `--context N` reject out-of-range integers outside `[1, 32768]` immediately.
   - At model load (`cgen-alloc` -> `cgen-check-max-seq`), capacity is checked against `[1, min(CGEN-MAX-CONTEXT, arch-max-context)]`. Unsupported requests fail cleanly (e.g., `"cgen: max-seq must be in [1, 4096]"` for `SmolLM2` @ `4097`, `"cgen: max-seq must be in [1, 32768]"` for `Qwen3.5` @ `32769`).
   - **Recoverable failure invariant:** A rejected load or `/context` capacity check leaves `fb-loaded? == 0` cleanly (in `fb-load` swap or fresh boot) with all partial buffers freed, permitting subsequent valid loads.
4. **`allocated_capacity` (`fb-context-capacity`)**: Exact slot count allocated for KV cache, score scratch, generation token history, and cached-prefix comparison arrays.
5. **Populated context (`used`, `fb-context-used`) and remaining generation headroom**:
   - `max_tokens` (server) / `/max-tokens` (CLI) caps requested completion tokens (`max_new`), clamped at execution to `allocated_capacity - np + 1` (yielding `finish_reason: "length"` when reached).
   - If `np > allocated_capacity`, pre-generation validation rejects the request without truncating history (`HTTP 400`, `code: "context_length_exceeded"`), leaving any prior valid prefix KV/SSM state preserved for subsequent compatible requests.

## 2. Surface Consistency Matrix

| Surface | Query Word / Field | Configuration Mechanism | Diagnostic on Invalid Capacity |
|---|---|---|---|
| Public Engine (`forthbrain.fs`) | `fb-model-context`, `fb-max-context`, `fb-context-capacity`, `fb-context-used` | `fb-load ( path-a path-u max-seq -- )` | `"cgen: max-seq must be in [1, <arch_max>]"` |
| HTTP Server (`tools/server/api.fs`) | `GET /health` -> `model.context.{model_metadata, allocated_capacity, max_supported, used}` | `--context N` / `FORTHBRAIN_CONTEXT` | Startup: `"server: context capacity must be in [1, 32768]"` or model load diagnostic (`rc=1`) |
| Interactive CLI (`tools/cli/cli.fs`) | `/context` prints `used=`, `capacity=`, `max_supported=`, `model_metadata=`, `cache=` | `--context N` / `/context N` (reload to apply) | `"/context capacity must be in [1, 32768]"` or `/load` diagnostic (previous loaded Brain unaffected on pre-preflight error) |
