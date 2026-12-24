# R003.G.2D — CLI and Server Demonstration

Raw evidence: `evidence/cli-server/` — `cli-27b-graph4-recopt.log` (27B
interactive CLI), `server-27b-graph4-recopt.log`, `server-27b-graph4-recopt.err`
and `server-27b-graph4-recopt.json` (bounded loopback server). Host: Apple M3
Max 128 GB, shared with owner `llama-server` untouched; loopback port 18645.
Selector `FORTHBRAIN_METAL_REC_KERNEL=opt` (Makefile `METAL_REC_KERNEL=opt`),
default `opt`; `inc` selects the corrected exact reference, aliases `exact` /
`optimized` are accepted.

## 1. Interactive CLI (verified, 27B graph=4)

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
    METAL_BF16_KERNEL=a7 \
    METAL_REC_KERNEL=opt
```

Observed excerpt (`evidence/cli-server/cli-27b-graph4-recopt.log`; warnings
from loading generated modules stripped):

```
Effective graph: attn-full
prompt: 65 tokens
We need to answer user: "What
stats: prompt_tokens=65 reused=0 new_prompt=65 replay=full(empty-state) batch=32/32
  tokenize=0.0002s prefill=10.64s prefill_rate=6.11/s ttft=10.64s
  generated=8 decode=1.48s decode_rate=4.74/s engine_total=12.12s stop=max_tokens
  metal: device=Apple M3 Max mode=grouped kernel=q8opt ... bf16_kernel=a7
         bf16_a7_calls=480 bf16_a7_fallbacks=0 bf16_req_l2_rows=23426
         bf16_req_l3_rows=158 rec_kernel=opt rec_gate_opt_calls=480
         rec_gate_host_fallbacks=0 rec_gate_req_total=165888
         rec_gate_req_fallback=3 rec_gate_req_guard=0 rec_gate_req_cert=3
         rec_sig_opt_calls=480 rec_sig_req_total=165888
         rec_sig_req_fallback=4 ... sync_waits=10 ... q8_fallbacks=0
         attn_fallbacks=0 kv_up_bytes=0 kv_down_bytes=0
  gpu_execution=4.13s gpu_command=12.08s gpu_wait=12.07s grouped=10 overlapped=0
```

The effective `rec_kernel=opt`, 480 opt calls (10 forwards × 48 layers), host
fallback count 0, and device-measured request counters are shown directly in
`/stats`. The request executed 3 on-device gate fallbacks (all certificate
rejections, no guard) and 4 on-device sigmoid fallbacks out of 165,888 each;
there was no host round trip and `sync_waits=10` equals the forward count.
The run demonstrates function and diagnostics, not performance (the shared
host was contended; see `PERFORMANCE-ANALYSIS.md` for timing evidence).

### Selector switches

| Goal | Make / CLI | Server / env |
|---|---|---|
| optimized strict recurrent gating (default) | `METAL_REC_KERNEL=opt` | `FORTHBRAIN_METAL_REC_KERNEL=opt` |
| corrected exact reference | `METAL_REC_KERNEL=inc` | `FORTHBRAIN_METAL_REC_KERNEL=inc` |
| aliases | — | `FORTHBRAIN_METAL_REC_KERNEL=exact` / `optimized` |

`/stats`, server banner/`[stats]`/`x_fb` JSON, `metal-stats` and the Forth
helpers `fb-gpu-rec-*` / `fb-last-gpu-rec-*` expose the effective selector,
opt calls, host fallbacks, request totals and device
total/fallback/guard/certificate counters.

## 2. OpenAI-compatible server (verified, 27B loopback)

Driver `tools/run_server_demo_g2d.py` (owned PID tracked under
`build/tmp/r003g2d/pids/`, removed on exit; owner services preserved):

```sh
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
FORTHBRAIN_METAL_KERNEL=q8opt \
FORTHBRAIN_METAL_BF16_KERNEL=a7 \
FORTHBRAIN_METAL_REC_KERNEL=opt \
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --port 18645 --host 127.0.0.1 --workers 10 --batch 8 --context 4096 \
  --gemm r002 --elem native --vsum optimized --thinking off --preserve on \
  --max-tokens 12 --log-stats
```

Banner and `/health`: `kernel: q8opt … bf16_kernel: a7 rec_kernel: opt
vsum: optimized (optimized)`, `effective graph: attn-full`; `/health` model
object `metal_rec_kernel = "opt"`, `metal_kernel = "q8opt"`,
`metal_bf16_kernel = "a7"`, `metal_vsum = "optimized"`.

Validated conversation (`server-27b-graph4-recopt.json`, all steps `ok=true`):

| Step | Result |
|---|---|
| `/v1/models` | `qwen38-27b` present |
| non-streaming | `Hello` (HTTP 200) |
| streaming (SSE) | `One, two, three.` (19 SSE events) |
| turn 1 | `Got it! I’ve noted` (HTTP 200) |
| turn 2, growing history | `replay=none reused=26 new=24` → `Teal` (`finish=stop`) |
| edited assistant message | `replay=prefix-mismatch reused=0 new=46` → `Your favorite color is teal.` (`finish=length`) |
| mid-stream cancellation | connection closed early; `[stats] finish=cancelled` (partial stream) |
| recovery request | `replay=state-invalidated` → `OK` (`finish=stop`) |
| shutdown | SIGTERM, exit code 0; `no_owned_remain=true` |

Per-step device diagnostics (excerpted from the JSON `[stats]` maps):

| Step | `replay` / reused | Gate req total / fallback / guard / cert | Sigmoid fallback | `gpu_req_sync_waits` |
|---|---|---:|---:|---:|
| turn 2 reuse | `none` / 26 | 59,904 / 0 / 0 / 0 | 1 | 5 |
| edited replay | `prefix-mismatch` / 0 | 117,504 / 1 / 0 / 1 | 4 | 11 |
| cancellation | `prefix-mismatch` / 0 | 57,600 / 1 / 0 / 1 | 2 | 4 |
| recovery | `state-invalidated` / 0 | 36,864 / 0 / 0 / 0 | 2 | 3 |

Every `[stats]` line reports `metal_rec_kernel=opt`, `rec_gate_host_fallbacks=0`
and the device-observed gate/sigmoid counters. No host fallback or Q8
fallback occurred; the small nonzero device fallback counts are reported
exactly.

## 3. Sentinel / exploratory notes

* A bounded exploratory **0.8B** server probe is preserved under
  `evidence/failed-attempts/server-08b-prefix-mismatch/`: basic `/health`,
  banner, non-stream and SSE passed with `rec_kernel=opt`, but the 0.8B
  growing-conversation step reported `replay=prefix-mismatch reused=0`
  (0.8B rendered 46 prompt tokens after a 21-token turn-1 prompt rather than
  reusing a prefix). That prefix decision is independent of the gating kernel
  selector; no 0.8B server reuse claim is made here. The 27B server run above
  verifies reuse, invalidation, cancellation and recovery end-to-end, and the
  0.8B engine-level incremental reuse (`reused=19 reason=none`) is covered in
  `evidence/whole-model/selectors-08b.log`.
* These runs are a bounded functional demonstration, not a performance claim.
