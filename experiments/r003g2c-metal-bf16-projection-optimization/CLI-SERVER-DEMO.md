# R003.G.2C — CLI and Server Demonstration

Raw evidence: `evidence/cli-server/` (`cli-27b-graph4-a7.log`,
`server-27b-graph4-a7.log`, `server-27b-graph4-a7.err`,
`server-27b-graph4-a7.json`, `server-demo.log`). Both runs used the final
integration (`a7` default). Host: Apple M3 Max 128 GB; owner `llama-server`
untouched; loopback port 18643.

## 1. Interactive CLI (verified)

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
    METAL_ELEM=native \
    METAL_BF16_KERNEL=a7
```

Observed (excerpt of `cli-27b-graph4-a7.log`):

```
prompt: 65 tokens
We need to answer user: "What
stats: prompt_tokens=65 reused=0 new_prompt=65 replay=full(empty-state) batch=32/32
  tokenize=0.0001s prefill=5.12s prefill_rate=12.69/s ttft=5.12s
  generated=8 decode=1.30s decode_rate=5.37/s engine_total=6.43s stop=max_tokens
  metal: device=Apple M3 Max mode=grouped kernel=q8opt q8_decode=s32_r1_u16 ...
         bf16_kernel=a7 bf16_a7_calls=480 bf16_a7_fallbacks=0
         bf16_req_l2_rows=23426 bf16_req_l3_rows=158 ... sync_waits=10 ...
```

`bf16_kernel=a7` and `bf16_a7_calls=480` are the **effective** execution
(10 forwards × 48 Q/K/V projections); device counters, not estimates, give
`bf16_req_l2_rows` / `bf16_req_l3_rows`; `sync_waits=10` equals the number of
forwards.

### Selector switches

| goal | make / CLI | server / env |
|---|---|---|
| optimized strict BF16 (default) | `METAL_BF16_KERNEL=a7` | `FORTHBRAIN_METAL_BF16_KERNEL=a7` |
| incumbent reference | `METAL_BF16_KERNEL=inc` | `FORTHBRAIN_METAL_BF16_KERNEL=inc` |
| alias (same domain as `a7`) | `METAL_BF16_KERNEL=a7all` | `FORTHBRAIN_METAL_BF16_KERNEL=a7all` |

`METAL_BF16_KERNEL` is the root-Makefile default (`a7`); an explicit
`FORTHBRAIN_METAL_BF16_KERNEL` in the environment takes precedence.

## 2. OpenAI-compatible server (verified, loopback)

```sh
cd ~/dev/FORTHBrain-public

FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
FORTHBRAIN_METAL_KERNEL=q8opt \
FORTHBRAIN_METAL_BF16_KERNEL=a7 \
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --vsum optimized --port 18643 --host 127.0.0.1 --workers 10 --batch 8 \
  --context 4096 --gemm r002 --elem native --thinking off --preserve on \
  --max-tokens 16 --log-stats
```

Banner and `/health`: `kernel: q8opt … bf16_kernel: a7 vsum: optimized
(optimized)`, `effective graph: attn-full`; `/health` model object
`metal_bf16_kernel = "a7"`.

Validated conversation (driver `tools/run_server_demo_g2c.py`, all steps ok):

| step | result |
|---|---|
| `/v1/models` | `qwen38-27b` |
| non-streaming | `Hello` |
| streaming (SSE) | `One, two, three.` |
| turn 2 (growing history) | `replay=none reused=28 new=24` → `Teal.` |
| edited assistant message | `replay=prefix-mismatch reused=0 new=46` → `Your favorite color is teal.` |
| mid-stream cancellation | connection closed early; `[stats] finish=cancelled` |
| recovery request | `replay=state-invalidated` → `OK` |
| shutdown | SIGTERM, exit code 0 |

Every `[stats]` line reports `metal_bf16_kernel=a7`, `metal_bf16_a7_fallbacks=0`
and the device-measured `metal_bf16_req_l2_rows` / `metal_bf16_req_l3_rows`
(e.g. 9,135 / 55 on the incremental turn, 17,589 / 97 after the edited replay),
plus `gpu_req_sync_waits` equal to the request's forward count, zero KV
upload/download and zero Q8 fallbacks.

## 3. What is *not* claimed here

These runs demonstrate function and diagnostics, not performance; performance
is in `PERFORMANCE-ANALYSIS.md`. The `no_owned_remain` field of the demo JSON
was false only because another assignment-owned background job (the regression
runner) was recorded in the shared pid directory at that moment; the final
closeout verifies an empty pid directory.
