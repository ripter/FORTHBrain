# FORTHBrain 011B — Demonstration Validation

**Date:** `2026-12-14`  
**Host:** Apple M3 Max (`arm64`, macOS `27.2.1`, CPU-only), `gforth-fast` `1.0.2`  
**Model:** `SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` bytes, SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`)  
**Process hygiene:** All child processes tracked via `tools/bench-pids.py` under `build/tmp/011b/pids/`; `verify_no_owned` returned `True` (`0` live owned processes remaining).

---

## 1. Demonstration A — Run a Neural Network in Forth (`cli.fs`)

- **Portable mode (`FORTHBRAIN_CONFIG=portable`):**
  - Loaded `smollm2` (`backend: PORTABLE / CPU`, `q4=gemv-q4-q8-scalar`, `attn=causal-gqa-attn-cached-f32`, `work=188802084 B`).
  - Prompt `Hello` (`31` tokens, greedy `temperature=0`, `max_tokens=12`):
    `Hello. I'm a helpful AI assistant named SmolLM`
    (`prefill=6.94s`, `prefill_rate=4.46/s`, `decode=2.94s`, `decode_rate=3.75/s`).
- **Native ARM64 mode (`FORTHBRAIN_LIBDIR="$PWD/build"`):**
  - Loaded `smollm2` (`backend: NATIVE / NEON`, `q4=gemv-q4-q8-forth-fused4`, `attn=causal-gqa-attn-cached-neon-stages`).
  - Prompt `Hello` (`31` tokens, greedy, `max_tokens=24`):
    `Hello. I'm a helpful AI assistant named SmolLM. I'm here to help you with your questions about the`
    (`prefill=0.10s`, `prefill_rate=323.16/s`, `decode=0.09s`, `decode_rate=266.75/s`).
- **Privacy check:** Zero personal paths, account IDs, or private data in captured output.
- **Asset:** [`assets/demos/demo-a-cli.svg`](../../assets/demos/demo-a-cli.svg).

---

## 2. Demonstration B — Standalone Inference Server & Prefix Reuse (`server.fs`)

- Started `./tools/server/run-server.sh --model smollm2 --port 18633 --context 512 --max-tokens 24 --temperature 0 --log-stats`.
- **`GET /health`:** `200 OK`, `status: "ok"`, `ready: true`, `chat_serializer: "smollm2"`, `engine_bytes: 47207460`.
- **`GET /v1/models`:** `200 OK`, `id: "smollm2"`.
- **Turn 1 (SSE streaming, synthetic prompt):** Streamed `Hello.` token-by-token (`[DONE]`), `reused_tokens: 0`, `new_prompt_tokens: 46`, `replayed: true`, `replay_reason: "empty-state"`.
- **Turn 2 (non-streaming continuation, synthetic prompt):** Returned `"The sky is blue."`, `reused_tokens: 48`, `new_prompt_tokens: 17`, `replayed: false`, `replay_reason: "none"`, `usage.prompt_tokens_details.cached_tokens: 48`, server log `[stats] ... prompt=65 reused=48 new=17 ... replay=none ctx=70/512`.
- **Clean shutdown:** Sent `SIGINT`; exited cleanly (`server shutdown complete`).
- **Privacy check:** Synthetic prompts only; loopback `127.0.0.1:18633`; zero private character cards or owner conversations.
- **Asset:** [`assets/demos/demo-b-server.svg`](../../assets/demos/demo-b-server.svg).

---

## 3. Demonstration C — Change a Brain's Computation (`examples/activation-research-demo.fs`)

- Executed native `SmolLM2-135M` (`ctx=256`, `work=23608356 B`):
  - **Baseline:** `logit_pos=24.59605`, `logit_neg=24.33154`, `diff=0.26451`.
  - **Observation (`act-obs-enable`):** `blk.22 elem=75 = -2.29862`, `obs_preserves_logits_bytes_differ=0`.
  - **Intervention (`ACT-OP-ADD`):** `-2.5653` shifted `diff` to `+0.77266` (`148,172` bytes differ); `+2.5653` shifted `diff` to `-0.14195` (`149,901` bytes differ).
  - **Neutral factual statement:** `diff=-0.38772` baseline -> `+0.07375` (`-2.5653`) -> `-1.13117` (`+2.5653`), confirming unconditional output-label logit bias (`008B`/`008D` errata).
  - **Restoration (`act-int-clear`, `act-restore`, `fb-reset`):** `|restored - baseline| = 0.`, `restored_bytes_differ=0`, `ACT_DEMO_PASS`.
- **Asset:** [`assets/demos/demo-c-intervention.svg`](../../assets/demos/demo-c-intervention.svg).
