# 010B — Remaining Server Requirements After 010B.1

Milestone **010B.1** established the reliable standalone server foundation and verified non-streaming `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (including real-model Qwen3.5-0.8B inference and direct-engine numerical parity). The following 010B requirements remain for subsequent milestones:

1. **End-to-end SSE streaming & cancellation validation (`010B §9`, `§12`)**:
   - Live end-to-end validation of `stream: true` (`text/event-stream`, role delta, content UTF-8 chunk deltas, stop-string tail trimming across chunk boundaries, `stream_options.include_usage`, `data: [DONE]`).
   - Client-disconnect mid-stream cancellation (`fd-disconnected?` → `GEN-STOP-USER` → `fb-invalidate`), verifying clean state recovery on subsequent requests.
2. **Optimized incremental context reuse validation (`010B §12`)**:
   - Multi-turn exact-prefix continuation (`x_fb.replayed = false`, `cached_tokens > 0`) vs. edited-prefix replay vs. unrelated conversation isolation matrix.
   - Sampling parameter matrix (`temperature > 0` with `seed`, `top_k`, `top_p`, `stop` string arrays, `max_tokens` / `max_completion_tokens` truncation).
3. **Diagnostic-prefix regression pinning (`010B §14`)**:
   - Explicit unit tests pinning every engine diagnostic prefix mapped in `api-map-diag` (`model loading:`, `chat:`, `tok:`, `cgen:`, `engine:`, `sampler:`, `brain:`, `arch:`, `ml:`, `json:`, `server:`, `http:`).
4. **Qwen3.8-27B real-model server validation (`010B §18`, `§19`)**:
   - Startup, health/models, non-streaming/streaming chat, and numerical parity checks on `qwen38-27b` (deferred per 010B.1 scope).
5. **User documentation & client integration (`010B §20`, `§21`)**:
   - `README` / server documentation and SillyTavern OpenAI-compatible connection verification (`~/dev/SillyTavern`).
6. **Full broad regression suite (`010B §22`)**:
   - Full 318+ test broad regression suite re-run prior to final 010B closure.
