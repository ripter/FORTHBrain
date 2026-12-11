# FORTHBrain 009I.5C — Execution Selection & Startup Guide

## Production Default Disposition

**Keep `incumbent` (`--gemm incumbent`, `forthbrain-parallel-on` / `forthbrain-use-native`) as the production default.**

### Rationale (Grounded in Numerical and End-to-End Evidence)

1. **Numerical parity:** Both integrated candidates (`r002-gemm-bf16-raw` and `r002-gemm-f16-raw`, dispatching bounded `b4_pw` and `l1tile` behind the incumbent guard) produce **0 differing bytes** against incumbent `TIER-FUSED2` across 6,093 unit numerical cases, 57 `Qwen3.5-0.8B` batch/worker cases, 9 state-lifecycle cases, and all `Qwen3.8-27B` standalone & server runs.
2. **Isolated kernel vs complete-model impact at `B=8`:**
   - Isolated `BF16` / `FP16` kernel speedups at `B=8` are substantial on all `0.8B` shapes (`+23%` to `+47%`) and on `27b_attn_k (1024x5120)` (`+24%`–`+30%`) and `27b_attn_o (5120x6144)` (`+19%`–`+23%`), and modest/overlapping on `27b_attn_q (12288x5120)` (`+1.2%`–`+11.2%` median, `min..max` overlap `0.931x–1.268x`).
   - On full `Qwen3.8-27B-UD-Q8_K_XL` (`nw=10, B=8`), BF16 accounts for `53` tensors (`attn_{q,k,v}` on the 16 full-attention layers), while `Q8_0` (`453` tensors across all FFN, `attn_o`, and GDN projections) and `F32`/SSM/norms dominate total prefill compute. Consequently:
     - Complete-model `27B` prefill median gains (`nw=10, B=8`) were `+7.8%` on an 80-token character-card prompt (`100.00s -> 92.75s`) and `+1.7%` on a 22-token prompt (`27.57s -> 27.11s`).
     - Warm standalone `27B` server API comparison (`nw=10, B=8, ctx=4096`) showed `+0.8%` Turn-1 TTFT improvement (`14.342s -> 14.227s`) and `+3.5%` Turn-2 incremental TTFT improvement (`2.672s -> 2.586s`) for `--gemm r002`, and `0.996x` / `1.010x` for `--strict 10 --gemm r002`.
   - On `Qwen3.5-0.8B` (`FP16`/`BF16` dominated, `nw=8, B=8`), complete-model prefill improved `+11.0%` (`charcard` `221` tok), `+20.3%` (`long32` `41` tok), and `+47.1%` (`w2` `22` tok).
3. Per Section 14 ("Do not silently change production defaults merely because isolated kernel benchmarks improved"), keeping `--gemm incumbent` as the default preserves established baseline behavior while exposing `--gemm r002` cleanly across Forth, CLI, and server interfaces for opt-in use.

## User-Facing Selection Mechanisms

### 1. Standalone OpenAI-Compatible Server (`./tools/server/run-server.sh`)

- CLI flag: `--gemm incumbent` (default) or `--gemm r002`
- Environment variable: `FORTHBRAIN_GEMM=incumbent|r002`
- Composes with `--workers N` and `--strict [N]`, rejects `--backend portable` cleanly (`server: r002 gemm kernels require native execution`), and reports `"gemm": "incumbent"|"r002"` in `GET /health` under `.model.gemm` without altering the `x_fb` response schema.

**Copy-ready Qwen3.8-27B startup command (SillyTavern / owner B=8 config, with R002 batched GEMM):**

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --workers 10 \
  --batch 8 \
  --context 4096 \
  --thinking off \
  --preserve on \
  --gemm r002 \
  --log-stats
```

*(Add `--strict 10` to combine 009I.5B strict-parity BF16/FP16 GEMV with 009I.5C batched GEMM.)*

### 2. Interactive CLI (`cli.fs`)

- `/gemm` — show current batched GEMM selection (`incumbent` or `r002`)
- `/gemm r002` — activate qualified R002 batched GEMM kernels at current `/workers` count (composes with `/strict`)
- `/gemm incumbent` — revert batched GEMM kernels to incumbent (`gemm-*-f32-raw` / `-forth-neon`)
- `/portable` and `/native` reset `/gemm` and `/strict` back to stock defaults; `/gemm r002` rejects `/portable` and `/profile reference`.

### 3. Forth Engine (`backends/apple-arm64/backend.fs`)

- `forthbrain-use-r002-gemm ( -- )` / `forthbrain-parallel-r002-gemm ( nw -- )`
- `forthbrain-use-r002-strict-gemm ( -- )` / `forthbrain-parallel-r002-strict-gemm ( nw -- )`
- Revert via `forthbrain-use-native` / `nw forthbrain-parallel-on`.
