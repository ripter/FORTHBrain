# 010C.2 — Verified Quick-Start Commands & SillyTavern Settings

All commands below were executed verbatim (or with an ephemeral loopback `--port`) during `010C.2` validation.

## 1. Exact Tested Server Commands

### Qwen3.8-27B — Owner 16K Target Configuration (Default Loopback Port `18632`)

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --workers 10 \
  --batch 8 \
  --context 16384 \
  --thinking off \
  --preserve on \
  --max-tokens 512 \
  --log-stats
```

- **Allocated engine state:** `2,304,745,472` B (`2.15 GiB`), plus `~29.3 GiB` mmap'd GGUF weights.
- **Health check (`GET /health`):** Reports `model.context.allocated_capacity = 16384`, `max_supported = 32768`, `model_metadata = 262144`.
- **Memory-conserving 8K variant:** Replace `--context 16384` with `--context 8192` (`1,230,839,808` B = `1.15 GiB` engine state).

### Qwen3.5-0.8B — 8K / 16K Verified Configuration (Prefix-Stable `qwen38-27b` Serializer)

```sh
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --workers 8 \
  --batch 8 \
  --context 16384 \
  --thinking off \
  --preserve on \
  --chat-serializer qwen38-27b \
  --max-tokens 512 \
  --log-stats
```

- Use `--context 8192` (`211 MiB` engine state) or `--context 16384` (`404 MiB` engine state); tested with actual `> 5,095` (8K) and `> 8,269` (16K) prompt execution.
- Use `--context 32768` (`788 MiB` engine state) for 32K stretch runs.

## 2. Exact Tested CLI Command (16K Context)

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache-010b"
export OPENBLAS_NUM_THREADS=1
/Users/<user>/local/gforth-1.0.2/bin/gforth-fast cli.fs
```

```text
fb> /context 16384
fb> /load /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
fb> /context
fb> /thinking off
fb> /max-tokens 6
fb> /temperature 0
fb> Say READY.
fb> /unload
fb> /quit
```

## 3. Recommended SillyTavern Settings (for 16K Qwen3.8-27B)

- **Context Size (tokens):** `15360`–`15872` (leave `>= 512` tokens headroom below `--context 16384` so `max_tokens: 512` fits without clamping; for `--context 8192`, set `Context Size` to `7680`).
- **Max Response (tokens):** `256`–`512`.
- **Streaming:** `On`.
- **Penalties & unsupported keys:** Frequency/Presence/Min-P = `0`, Repetition Penalty = `1.0`, `logit_bias` = empty, Logprobs = off, Tool Calling / Inline Images = off.
- **First-turn expectation:** Enable `--log-stats` on FORTHBrain so you can monitor `prompt`, `reused`, `new`, `prefill_ms`, `ttft_ms`, and `ctx=used/allocated` on stdout without inspecting private card contents.
