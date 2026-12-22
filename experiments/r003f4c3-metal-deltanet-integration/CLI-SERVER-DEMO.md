# R003.F.4C.3 — Real CLI and OpenAI-Compatible Server Demo

Milestone 5 exercises graph=3 (`rec-deltanet`) through the user-facing
interfaces on the real 27B model, with Metal defaults unchanged outside
explicit graph selection (ordinary CPU backend default; graph=2 remains the
Metal default; `FORTHBRAIN_METAL_GRAPH=3`, `METAL_GRAPH=3`, CLI `/graph 3`,
and server `--graph 3` opt in).

## 1. Interactive CLI (27B, graph=3)

Command (piped session):

```sh
printf '/max-tokens 8\n/graph 3\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=3 METAL_WORKERS=10 \
  METAL_BATCH=32 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
```

Raw log: `evidence/cli-server/cli-27b-graph3.log`.

Observed:

- banner `exec=3`, `Effective graph: rec-deltanet`, GPU device Apple M3 Max;
- `/graph 3` confirmed `graph selected: rec-deltanet(state reset)`;
- prompt `65 tokens`: `replay=full(empty-state) batch=32/32`,
  `prefill=5.07s`, `generated=8 decode=1.47s decode_rate=4.78/s`;
- Metal diagnostics: `projections=4480 gemm=896 gemv=3584`,
  `cmd_buffers=170 commits=170 sync_waits=170`,
  `cpu_q8_fallbacks=0`, `gpu_execution=3.61s gpu_command=6.08s`;
  170 waits = (3 prefill batches + 7 decode steps) × 17
  full-prefix sync waits per graph=3 call (matching the qualified 17-wait
  cadence);
- `/quit` unloaded cleanly (`rc=0`).

## 2. OpenAI-compatible HTTP server (27B, graph=3)

Driver: `tools/run_server_demo.py` (records owned child PIDs with
`tools/bench-pids.py`; uses loopback port 18639, leaving owner services
untouched). Raw log/error/JSON: `evidence/cli-server/server-27b-graph3.{log,err,json}`;
structured summary `evidence/cli-server/summary.json`.

Server command line (from the recorded JSON):

```sh
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 3 \
  --port 18639 --host 127.0.0.1 --workers 10 --batch 8 --context 4096 \
  --gemm r002 --elem native --thinking off --preserve on --max-tokens 16 --log-stats
```

Banner reported `effective graph: rec-deltanet`, `Metal scope: ... graph=3
keeps connected residual/RMSNorm/Conv1D/Gated DeltaNet layers GPU-resident;
full attention/KV/final logits on CPU`, state reuse on, capability probe ok.

| Step | Result |
|---|---|
| `GET /health` | 200, `status=ok`, `ready=true` |
| `GET /v1/models` | 200, `["qwen38-27b"]` |
| non-streaming chat | 200, `content="Hello"`, finish `stop`, 19 prompt / 2 completion; `replay=state-invalidated`, 68 sync waits = 4 forward calls × 17 |
| SSE streaming chat | `HTTP/1.1 200 OK`, 19 SSE events, `content="One, two, three."` |
| multi-turn turn 1 | 200, `"Got it! I\u2019ve noted that your"` (max_tokens=8 reached) |
| growing turn 2 | 52 prompt, **reused=28 new=24**, `replay=none`, `content="Teal."`, 102 waits = (3 prefill batches + 3 decode steps) × 17 |
| edited assistant history | 46 prompt, **reused=0 new=46**, `replay=prefix-mismatch`, full replay returned `Your favorite color is teal.`; 204 waits = (6 prefill + 6 decode) × 17 |
| mid-stream cancellation (close after 1 content delta) | status 200, partial `"1"`, server recorded `finish=cancelled` |
| recovery request after cancel | 200, `content="OK"`, `replay=state-invalidated` |
| shutdown | SIGTERM clean exit 0, `server shutdown complete`, no owned processes remaining |

Every request reported `cpu_total_q8_fallbacks=0`, `metal_mode=grouped`,
`metal_kernel=opt`, `batch_fb=none`; aggregate GPU totals accumulated across
requests through the seventh request (`gpu_total_q8_calls=21504`). The
driver's final `no_owned_remain=true` confirms no assigned process was left
behind.

## 3. Reproduction

```sh
# CLI
printf '/max-tokens 8\n/graph 3\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
  make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=3 METAL_WORKERS=10 \
  METAL_BATCH=32 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native

# Server demo (requires port 18639 free)
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_server_demo.py
```
