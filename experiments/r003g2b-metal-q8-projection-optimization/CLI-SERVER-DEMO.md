# R003.G.2B — Real 27B CLI and OpenAI-Compatible Server Demonstration

Default graph selection is unchanged (graph=2 is the Metal default; ordinary
CPU remains the non-Metal default). Q8 projection selector default is `q8opt`
after acceptance gates passed; `FORTHBRAIN_METAL_KERNEL=opt` (or
`METAL_KERNEL=opt` for `make metal-chat`) selects the incumbent R003.F.2
dispatch; `b1`, `opt_f1`, etc. remain selectable. Graph=4 vsum default remains
the optimized exact output-parallel kernel.

## 1. Verified interactive CLI (27B graph=4, 27B model)

```sh
cd ~/dev/FORTHBrain-public
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/stats\n/quit\n' | \
  make metal-chat \
    METAL_MODEL=qwen38-27b \
    METAL_GRAPH=4 \
    METAL_WORKERS=10 \
    METAL_BATCH=32 \
    METAL_CONTEXT=4096 \
    METAL_KERNEL=q8opt \
    METAL_GEMM=r002 \
    METAL_ELEM=native
```

Raw log: `evidence/cli-server/cli-27b-graph4-q8opt.log`.

Observed on this shared host (raw log, do not treat as a clean performance
benchmark; host was contended):
- Loaded `Qwen3.8-27B` (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, 31,457,991,680 B),
  `graph=attn-full`, `Effective graph: attn-full`.
- Prompt 65 tokens; prefill 13.21 s (4.92 tok/s cold first-request process,
  shared-host contention), 8 generated tokens; committed decode 1.93 s
  (3.62 tok/s); engine total 15.15 s, stop=`max_tokens`.
- Diagnostics confirmed effective q8opt execution:
  `kernel=q8opt q8_decode=s32_r1_u16
  q8_gemm=r4_b8(B32,M>=1024,K>=4096)/r2_b8/r4_b4`,
  `q8_decode_calls=3200`, `q8_r2b8_calls=0`, `q8_r4b4_calls=192`,
  `q8_r4b8_calls=608`, `q8_fallbacks=0`,
  `vsum=optimized`, `vsum_selector=optimized`, `vsum_opt_calls=160`,
  `vsum_inc_calls=0`, `vsum_fallbacks=0`, `attn_blocks=160`,
  `attn_fallbacks=0`, `sync_waits=10` = (`ceil(65/32)=3` prefill chunks + 7
  committed decode steps) × **1 wait/forward**, `kv_up_bytes=0`,
  `kv_down_bytes=0`, `cpu_q8_fallbacks=0`.
- `/quit` unloaded cleanly, exit code 0.

## 2. OpenAI-compatible HTTP server demo (27B graph=4, loopback 18642)

Driver: `tools/run_server_demo_g2b.py` (owned PIDs tracked under
`build/tmp/r003g2b/pids/`; loopback port 18642; owner services untouched).
Raw logs/JSON: `evidence/cli-server/server-27b-graph4-q8opt.{log,err,json}`.

Equivalent manual command:

```sh
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
FORTHBRAIN_METAL_KERNEL=q8opt \
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --vsum optimized --port 18642 --host 127.0.0.1 --workers 10 --batch 8 \
  --context 4096 --gemm r002 --elem native --thinking off --preserve on \
  --max-tokens 16 --log-stats
```

Observed (`server-27b-graph4-q8opt.json`, `ok=true`, `exit_code=0`,
`no_owned_remain=true`):
- Banner: `effective graph: attn-full`, `kernel: q8opt`,
  `q8_decode: s32_r1_u16`,
  `q8_gemm: r4_b8(B32,M>=1024,K>=4096)/r2_b8/r4_b4`, `vsum: optimized (optimized)`.
- `/health` 200: `model.metal_kernel=q8opt`,
  `metal_q8_decode=s32_r1_u16`,
  `metal_q8_gemm=r4_b8(B32,M>=1024,K>=4096)/r2_b8/r4_b4`,
  `metal_vsum=optimized`, `metal_vsum_selector=optimized`.
- `GET /v1/models` 200 (`["qwen38-27b"]`). All 7 request stats lines report
  `metal_kernel=q8opt`, `metal_q8_decode=s32_r1_u16`, expected
  `metal_q8_gemm`, `metal_q8_fallbacks=0`, `metal_vsum=optimized`,
  `cpu_total_q8_fallbacks=0`, `g4_attn_fallbacks=0`, KV upload/download
  bytes 0, KV allocated 536,870,912 B.
- Non-streaming 200: content `Hello`, finish `stop`, usage 19 prompt / 2
  completion / 21 total; `replay=state-invalidated`, `sync_waits=4` =
  (3 prefill chunks + 1 decode step) × 1; populated KV 163,840 B.
- SSE streaming: `HTTP/1.1 200 OK`, 19 SSE events, content
  `One, two, three.`, finish `stop`; `sync_waits=9` = (3+6)×1; KV populated
  196,608 B.
- Multi-turn growing conversation:
  - turn 1: 200, prompt 21, content `Got it! I’ve noted that your`,
    finish `length`, `sync_waits=10` = (3+7)×1, KV populated 229,376 B;
  - growing turn 2: 200, prompt 52, **reused=28 new=24**, `replay=none`
    (exact-prefix incremental reuse), content `Teal.`, finish `stop`,
    `sync_waits=6` = (3 new-token prefill chunks + 3 decode steps)×1,
    KV populated 450,560 B;
  - edited assistant history: 200, prompt 46, **reused=0 new=46**,
    `replay=prefix-mismatch` (full replay), content
    `Your favorite color is teal.`, `sync_waits=12` = (6+6)×1, KV populated
    425,984 B.
- Mid-stream cancellation after first content delta: 200, partial content,
  `closed_early=true`; stats `finish=cancelled`, `sync_waits=4`, KV populated
  204,800 B; recovery request 200 content `OK`,
  `replay=state-invalidated`, `sync_waits=3`, KV populated 139,264 B.
- Shutdown with SIGTERM: clean rc=0, zero owned processes remain. Final stats:
  `gpu_total_q8_calls=21504`, `metal_q8_decode_calls=10000`,
  `metal_q8_r2b8_calls=800`, `metal_q8_r4b4_calls=8400`,
  `metal_q8_r4b8_calls=0` (server demo batch is 8, so no B=32 r4_b8 chunk;
  u16 decode is active), `metal_q8_fallbacks=0`, `g4_attn_blocks=768`
  (16 × 48 forwards), KV writes 3088, KV upload/download bytes 0,
  `cpu_q8_fallbacks=0`, `metal_vsum=optimized` throughout.

Note: server demo uses batch=8 (bounded demo); the CLI demo and whole-engine
benchmark use batch=32 and confirm `r4_b8` selection at B=32 large shapes.
`q8_r4b8_calls=0` in the server demo is expected policy behavior, not a
fallback.

## 3. Reproduction

```sh
export TMPDIR="$PWD/build/tmp/r003g2b"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_server_demo_g2b.py
```
