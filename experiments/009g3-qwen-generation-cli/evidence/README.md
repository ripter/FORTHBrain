# Evidence index — Experiment 009G.3

- `cli-qwen.log` — actual `gforth cli.fs` transcript: no Brain at startup, Qwen
  load, two chat turns, sampling and thinking commands, live Forth observation,
  restore, unload. Takes about ten minutes with `gforth`.
- `cli-smollm2.log` — SmolLM2 two-turn transcript through the same entry point,
  then a rejected in-process Qwen switch and a same-architecture reload.
- `hybrid-state.log` — public-engine reset/replay, rebuild from committed history,
  continuation after rebuild, and pending-token accounting.
- `intervention.log` — observation-only hook, state invalidation, localized
  layer-6 scaling, restoration and baseline reproduction.
- `performance.log` — `/usr/bin/time -l` run of the formal chat-prompt
  measurement (timings, per-step latency, memory, RSS).
- `embedding-qwen.log` — `examples/embed-qwen-009g3.fs` using only
  `forthbrain.fs`: bounded streaming generation and CLI/chat word absence.
- `embedding-smollm2.log` — unchanged `examples/embed-engine.fs`.
- `regression-tests.log` — focused `tests.test_qwen_generation_009g3`
  suite (10/10).
- `full-discover.log` — broad `python3 -m unittest discover -s tests`
  log (145/145).

Structured results are the JSON files one directory up. Raw pinned llama.cpp
captures and generated `.bin` intermediates are temporary and are not committed;
`tools/run_evidence.py` and `tools/qwen-sensitivity.py` regenerate them from the
existing local GGUF.

Model weights, `build/`, and all temporary buffers remain ignored.
