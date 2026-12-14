# FORTHBrain 011A — Public Demonstration Validation Report (§12)

All three demonstrations documented in [`docs/demonstrations.md`](../../docs/demonstrations.md) were executed end-to-end on `SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` B, SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`) with synthetic inputs only and verified raw logs preserved under `logs/`.

## Summary Table

| Demo | Purpose | Raw Evidence Log | Key Observed Verification |
|---|---|---|---|
| **A. Local Inference** | Interactive CLI engine load, greedy generation, and clean shutdown in both **portable** (no `.dylib`) and **native** modes | [`logs/demo-a-local-inference.log`](logs/demo-a-local-inference.log) | Portable (`backend: PORTABLE / CPU`, `q4=gemv-q4-q8-scalar`, `attn=causal-gqa-attn-cached-f32`, `prefill=4.25/s`, `decode=3.66/s`) and Native (`backend: NATIVE / NEON`, `q4=gemv-q4-q8-forth-fused4`, `prefill=303.55/s`, `decode=252.48/s`) generated bit-identical prefix text (`Hello. I'm a helpful AI assistant named SmolLM...`) and shut down cleanly (`rc=0`). |
| **B. Standalone Server** | Standalone `server.fs` OpenAI-compatible HTTP/1.1 + SSE streaming, multi-turn KV prefix reuse, SillyTavern compatibility, clean `SIGTERM` shutdown | [`logs/demo-b-server-openai.log`](logs/demo-b-server-openai.log) | Bound `127.0.0.1:18633` cleanly (`47,207,460 B` engine set at `ctx=512`); `/health` `ready=true`; `/v1/models` listed `smollm2`; Turn 1 streamed UTF-8 SSE tokens (`Hello.`) with `[DONE]`; Turn 2 reused cached KV state (`reused=48`, `new=17`, `replayed=false`, `ctx=70/512`) and answered `"The sky is blue."`; exited cleanly with `server shutdown complete`. |
| **C. Programmable Neural Computation** | `examples/activation-research-demo.fs` inspection, additive intervention, neutral-prompt control check, bit-exact restoration | [`logs/demo-c-activation-demo.log`](logs/demo-c-activation-demo.log) + [`logs/activation-demo-011a.log`](logs/activation-demo-011a.log) | `blk.22 elem=75` observed (`-2.298617`) with `obs_preserves_logits_bytes_differ=0`; interventions `-2.5653` / `+2.5653` modified `148,172` / `149,901` logit bytes and shifted neutral prompt in the same direction (`008B/008D` errata preserved); `act-restore` produced `restored_bytes_differ=0` and `ACT_DEMO_PASS` in both portable (`test_01`) and native (`test_02`) regression tests (`tests.test_activation_demo_011a`: 2/2 `OK`). |

## Diagnostics Discovered & Fixed During Demo Verification

- Running Demo A in portable mode revealed that `cli.fs`'s `cli-default-libdir` and `forthbrain.fs` did not suppress `build/` native library discovery when `FORTHBRAIN_PORTABLE_CORE=1` was set without `FORTHBRAIN_CONFIG=portable`.
- Fixed by adding `fb-init-config-env` in `forthbrain.fs`, adding `FORTHBRAIN_PORTABLE_CORE` / `FORTHBRAIN_CONFIG=portable` guards in `cli.fs`, and setting `FORTHBRAIN_CONFIG=portable` alongside `FORTHBRAIN_PORTABLE_CORE=1` in `tests/fb_config.py`.
- Re-verification confirmed `q4=gemv-q4-q8-scalar` and `attn=causal-gqa-attn-cached-f32` in genuine portable mode (`logs/demo-a-local-inference.log`).
