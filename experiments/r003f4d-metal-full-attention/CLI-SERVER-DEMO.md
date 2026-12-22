# R003.F.4D — Real CLI and OpenAI-Compatible Server Demo (27B graph=4)

Milestone 5 exercises graph=4 (`attn-full`) through the user-facing interfaces
on the read-only 27B model. Defaults are unchanged: ordinary CPU remains the
non-Metal default, graph=2 remains the Metal default; graph=4 is explicit
opt-in via `FORTHBRAIN_METAL_GRAPH=4` / `METAL_GRAPH=4`, CLI `/graph 4`, or
server `--graph 4`.

## 1. Interactive CLI (27B graph=4)

Command (piped session):

```sh
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=4 METAL_WORKERS=10 \
  METAL_BATCH=32 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
```

Raw log: `evidence/cli-server/cli-27b-graph4.log`.

Observed final run (27B, Gforth, M3 Max):

- Banner: `model=qwen35-27b, mode=grouped, kernel=opt, bf16=auto,
  graph=attn-full, weights=nocopy, batch=32, context=4096, reuse=on`;
  `Effective graph: attn-full`; `/graph 4` confirmed
  `graph selected: attn-full(state reset)`.
- Prompt `What is the capital of France? Answer in one short sentence.`:
  **65 tokens**, `replay=full(empty-state) batch=32/32`, prefill **5.53 s**
  (11.76 tok/s), TTFT 5.53 s; generated **8** tokens, decode **1.54 s**
  (4.55 tok/s), engine total **7.07 s**, stop=`max_tokens`.
- Metal diagnostics: `projections=4480 gemm=896 gemv=3584 tok_proj=32256
  dispatches=16176 cmd_buffers=10 commits=10 sync_waits=10
  cpu_q8_fallbacks=0 graph_mode=attn-full attn_blocks=160 attn_fallbacks=0
  kv_writes=1152 kv_alloc=536870912 kv_pop=589824 kv_up_bytes=0
  kv_down_bytes=0`.
  `sync_waits=10` is exactly `(3 prefill batches + 7 decode steps) × 1`
  wait/forward; `attn_blocks=160 = 16 full blocks × 10 forwards`;
  `kv_writes=1152 = 16 × (65 prompt + 7 committed decode)`;
  `kv_pop=589824 = 72 positions × 1024 kv_dim × 8 K+V bytes`.
- `/quit` unloaded cleanly (`rc=0`).
- Note: this standalone CLI process paid the one-time Metal shader/pipeline
  first-use cost in its first request; the benchmark methodology excludes that
  cold cost via a 2-token warmup and documents it separately.

## 2. OpenAI-compatible HTTP server (27B graph=4)

Driver: `tools/run_server_demo.py` (records owned child PIDs via
`tools/bench-pids.py`; loopback port 18640, no owner services touched). Raw
logs/JSON: `evidence/cli-server/server-27b-graph4.{log,err,json}`.

Server command line (recorded in JSON):

```sh
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --port 18640 --host 127.0.0.1 --workers 10 --batch 8 --context 4096 \
  --gemm r002 --elem native --thinking off --preserve on --max-tokens 16 --log-stats
```

The server demo passed end to end (`server-27b-graph4.json`):

- `ok=true`, `exit_code=0`, `no_owned_remain=true`; startup log contains
  `effective graph: attn-full` (banner check true); every request reported
  `effective_graph=attn-full`, `cpu_total_q8_fallbacks=0`, `g4_attn_fallbacks=0`,
  `g4_kv_up_bytes=0`, `g4_kv_down_bytes=0`. Seven requests were logged total.
- `GET /health`: 200, `status=ok`, `ready=true`, model `qwen38-27b`
  (`qwen35-27b`), `execution=metal-experimental-hybrid`, workers=10,
  `batch_size=8`, state reuse on, allocated context 4096.
- `GET /v1/models`: 200, IDs `["qwen38-27b"]`.
- Non-streaming chat: 200, content `Hello`, finish `stop`, usage 19 prompt /
  2 completion / 21 total; `replay=state-invalidated`; `sync_waits=4`
  = (3 prefill chunks + 1 decode step) × 1; prefill 4161.5 ms (cold first
  Metal request), decode 4.8 tok/s, total 4369.3 ms; KV allocated
  536,870,912 B; populated 163,840 B (20 positions × 1024 × 8).
- SSE streaming chat: `HTTP/1.1 200 OK`, 19 SSE events, content
  `One, two, three.`, finish `stop`; `sync_waits=9` = (3 prefill chunks +
  6 decode steps) × 1.
- Multi-turn turn 1 (`My favorite color is teal. Remember it.`): 200,
  prompt 21, content `Got it! I’ve noted that your`, finish `length`
  (max_tokens=8), `sync_waits=10` = (3 + 7) × 1, prefill 1222.3 ms,
  decode 4.7 tok/s, total 2684.1 ms.
- Growing turn 2: 200, prompt 52, **reused=28 new=24**, `replay=none`,
  content `Teal.`, finish `stop`, gen 4; `sync_waits=6` = (2 new-token
  prefill chunks + 3 decode steps) × 1; prefill 1311.1 ms, decode 4.4 tok/s,
  total 1982.0 ms; `g4_kv_populated_b=450560` = 55 positions × 8192 B.
- Edited assistant history: 200, prompt 46, **reused=0 new=46**,
  `replay=prefix-mismatch`, content `Your favorite color is teal.`,
  finish `stop`; `sync_waits=12` = (6 prefill chunks + 6 decode steps) × 1;
  prefill 2540.7 ms, decode 4.6 tok/s, total 3823.4 ms.
- Mid-stream cancellation after the first content delta: status
  `HTTP/1.1 200 OK`, partial content `1`, `closed_early=true`,
  `cancelled_stats_seen=true`; stats finish `cancelled`, gen 2,
  `sync_waits=4`.
- Recovery after cancellation: 200, content `OK`, `replay=state-invalidated`,
  `sync_waits=3`, finish `stop`, total 1115.6 ms.
- Shutdown with SIGTERM: clean exit `rc=0`, `server shutdown complete`,
  `no_owned_remain=true`. All seven request diagnostic blocks
  report `g4_kv_alloc_b=536870912`; the final cumulative totals are
  `gpu_total_q8_calls=21504`, `g4_attn_blocks=768`, `g4_kv_writes=3088`,
  `cpu_total_q8_fallbacks=0`, with zero KV upload/download bytes.

## 3. Reproduction

```sh
# CLI
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
  make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=4 METAL_WORKERS=10 \
  METAL_BATCH=32 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native

# Server demo (requires loopback port 18640 free; records owned PIDs)
python3 experiments/r003f4d-metal-full-attention/tools/run_server_demo.py
```
