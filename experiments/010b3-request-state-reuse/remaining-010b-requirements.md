# 010B — Remaining Server Requirements After 010B.3

Following **010B.1** (server foundation & non-streaming inference), **010B.2** (SSE streaming, UTF-8/stop holdback, sampling controls, disconnect cancellation, clean `SIGTERM`/`SIGINT` shutdown, and complete-logit numerical equivalence), and **010B.3** (stateless request semantics, persistent neural state reuse, 12-case reuse/isolation matrix, complete-logit parity across 10 scenarios, sampling/strict isolation, context capacity boundaries, cold/warm relative `XDG_CACHE_HOME` `libcc` normalization, and 5-turn fresh-vs-incremental performance validation), the remaining requirements belong to **010B.4**:

1. **Qwen3.8-27B real-model server validation (`010B §18`, `§19`)**:
   - Startup, `GET /health`, `GET /v1/models`, streaming & non-streaming `POST /v1/chat/completions`, native & `--strict` parity/reuse verification on `qwen38-27b`.
2. **Client integration & user documentation (`010B §20`, `§21`)**:
   - End-to-end SillyTavern OpenAI-compatible client verification (`~/dev/SillyTavern`) and user-facing server documentation / quick-start guide (`docs/` / `README`).
3. **Full broad regression suite (`010B §22`)**:
   - Full `318+` test broad regression suite re-run across engine + CLI + server prior to final `010B` closure (unchanged baseline `318/318` preserved in `010B.3` since no engine files were modified).
