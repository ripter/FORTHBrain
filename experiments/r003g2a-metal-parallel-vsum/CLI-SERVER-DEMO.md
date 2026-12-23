# R003.G.2A — Real 27B CLI and OpenAI-Compatible Server Demonstration

Default graph selection is unchanged: graph=2 remains the Metal default and
ordinary CPU remains the non-Metal default. Graph=4 is explicit opt-in; after
the Milestone 4/5 gates passed, the **default graph=4 vsum kernel is the
optimized output-parallel implementation**. `FORTHBRAIN_METAL_VSUM=incumbent`
(or CLI `/vsum incumbent`, server `--vsum incumbent`, or
`METAL_VSUM=incumbent` for `make metal-chat`) selects the original strict
implementation; `optimized` selects the new one.

## 1. Interactive CLI (tested command, 27B graph=4)

```sh
cd ~/dev/FORTHBrain-public
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
  make metal-chat \
    METAL_MODEL=qwen38-27b \
    METAL_GRAPH=4 \
    METAL_WORKERS=10 \
    METAL_BATCH=32 \
    METAL_CONTEXT=4096 \
    METAL_GEMM=r002 \
    METAL_ELEM=native
```

Optional `METAL_VSUM=incumbent` disables the optimized vsum; omit or pass
`METAL_VSUM=optimized` for the optimized implementation (default).
Raw log: `evidence/cli-server/cli-27b-graph4-optimized.log`.

Observed (27B, Apple M3 Max, Gforth 1.0.2):
- model loaded `Qwen3.8-27B`, `graph=attn-full`, `Effective graph: attn-full`;
- prompt 65 tokens, prefill 9.17 s (7.09 tok/s; cold first-request process
  includes one-time shader/pipeline first-use cost), 8 generated tokens,
  decode 1.46 s (4.81 tok/s), engine total 10.62 s, stop=`max_tokens`;
- runtime diagnostics: `vsum=optimized`, `vsum_selector=optimized`,
  `vsum_opt_calls=160`, `vsum_inc_calls=0`, `vsum_fallbacks=0`,
  `graph_mode=attn-full`, `attn_blocks=160`, `attn_fallbacks=0`,
  `sync_waits=10` = (3 prefill batches + 7 committed decode steps) × **1
  wait/forward**, `kv_writes=1152`, `kv_up_bytes=0`, `kv_down_bytes=0`,
  `cpu_q8_fallbacks=0`;
- `/quit` unloaded cleanly, exit code 0.

## 2. OpenAI-compatible HTTP server (tested command, 27B graph=4)

Driver: `tools/run_server_demo_g2a.py` (owned PIDs tracked under
`build/tmp/r003g2a/pids/`; loopback port 18641; owner services untouched).
Raw logs/JSON: `evidence/cli-server/server-27b-graph4-optimized.{log,err,json}`.

Equivalent manual command:

```sh
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --vsum optimized --port 18641 --host 127.0.0.1 --workers 10 --batch 8 \
  --context 4096 --gemm r002 --elem native --thinking off --preserve on \
  --max-tokens 16 --log-stats
```

Observed (`server-27b-graph4-optimized.json`, `ok=true`, exit_code=0,
`no_owned_remain=true`):
- Banner: `effective graph: attn-full`, `vsum: optimized (optimized)`;
  report stats: `metal_vsum=optimized metal_vsum_selector=optimized`
  in all 7 request log lines; `/health` (inside `model` object) reports
  `metal_vsum=optimized`, `metal_vsum_selector=optimized`.
- `GET /health` 200 (status ok, ready true); `GET /v1/models` 200
  (`["qwen38-27b"]`).
- Non-streaming chat 200: content `Hello`, finish `stop`, usage 19 prompt /
  2 completion / 21 total; `replay=state-invalidated`, `sync_waits=4` =
  (3 prefill chunks + 1 decode step) × 1; `g4_kv_alloc_b=536870912`,
  `g4_kv_up_bytes=0`, `g4_kv_down_bytes=0`, `g4_attn_fallbacks=0`.
- SSE streaming chat: `HTTP/1.1 200 OK`, 19 SSE events, content
  `One, two, three.`, finish `stop`, `sync_waits=9` = (3+6) × 1.
- Multi-turn growing conversation:
  - turn 1 (favorite color prompt): 200, prompt 21, content
    `Got it! I’ve noted that your`, finish `length` (max_tokens=8),
    `sync_waits=10` = (3+7) × 1;
  - growing turn 2: 200, prompt 52, **reused=28 new=24**, `replay=none`
    (incremental exact-prefix reuse: 2 new-token prefill chunks + 3 decode
    steps = 6 waits), content `Teal.`, finish `stop`;
  - edited assistant history: 200, prompt 46, **reused=0 new=46**,
    `replay=prefix-mismatch` (full replay), content
    `Your favorite color is teal.`, `sync_waits=12` = (6+6) × 1.
- Mid-stream cancellation after first content delta: 200, partial `1`,
  `closed_early=true`; stats `finish=cancelled`, gen=2, `sync_waits=4`;
  recovery request 200 content `OK`, `replay=state-invalidated`,
  `sync_waits=3`, finish `stop`.
- Shutdown with SIGTERM: clean rc=0, `server shutdown complete`, zero owned
  processes remain; cumulative final stats `gpu_total_q8_calls=21504`,
  `g4_attn_blocks=768` (16 × 48 forwards across requests),
  `g4_kv_writes=3088`, `cpu_total_q8_fallbacks=0`, KV upload/download bytes 0,
  `metal_vsum=optimized` throughout.
- The server demo was rerun after fixing a nested-health field check in the
  demo script; final run `ok=true`.

## 3. Reproduction

```sh
export TMPDIR="$PWD/build/tmp/r003g2a"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_server_demo_g2a.py
```
