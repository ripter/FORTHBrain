# 010B — Remaining Server Requirements After 010B.2

Following **010B.1** (server foundation & non-streaming inference) and **010B.2** (SSE streaming, UTF-8/stop holdback, sampling controls, disconnect cancellation, clean `SIGTERM`/`SIGINT` shutdown, and complete-logit numerical equivalence), the following items remain for **010B.3+**:

1. **Comprehensive incremental KV context-reuse & request-isolation matrix (`010B §12`, `§15`)**:
   - Multi-turn exact-prefix continuation (`x_fb.replayed = false`, `cached_tokens > 0`) vs. edited-prefix replay vs. system-prompt change vs. sampler/setting change vs. unrelated-conversation isolation across streaming and non-streaming requests.
2. **Qwen3.8-27B real-model server validation (`010B §18`, `§19`)**:
   - Startup, `/health`, `/v1/models`, streaming & non-streaming chat completion, and numerical parity validation on `qwen38-27b`.
3. **Client integration & user documentation (`010B §20`, `§21`)**:
   - End-to-end SillyTavern OpenAI-compatible client verification (`~/dev/SillyTavern`) and user-facing server README / quick-start documentation.
4. **Full broad regression suite (`010B §22`)**:
   - Full 318+ test broad regression suite re-run prior to final 010B closure.
