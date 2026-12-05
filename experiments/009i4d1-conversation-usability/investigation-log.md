# Investigation Log — 009I.4D.1

1. Verified expected starting HEAD `fee3357ca0063775954ed61b0c6280b2b3edb26f`; only the two known recovery drafts were untracked.
2. Located the eight-exchange stop in `tools/cli/cli.fs` (`chat-turns + 2 > CHAT-MAX-TURNS`) and the root storage caps in `src/chat-session.fs` and `src/qwen-chat.fs`.
3. Replaced fixed turn arrays with growable metadata + exact-size message allocations.
4. Initial growth test exposed a copy-direction defect in the new metadata growth (`move` source/destination reversed). Incremental reuse tests failed at the first 8→16 capacity transition. Corrected the copy direction in both generic and Qwen stores; the exact-prefix tests then passed. The failed run is preserved conceptually here rather than as a false passing measurement.
5. Removed the CLI precheck, made prompt/assistant buffers dynamic, changed the interactive default to 512, clamped generation to remaining context, and added stop labels.
6. Inspected UTF-8 behavior with real Qwen token pieces. Split emoji/CJK pieces streamed byte-exactly. The replacement character was traced to `tok-stream-flush` at generation termination. Added `tok-stream-finish` for generation paths; retained `tok-stream-flush` for direct diagnostics.
7. Added comprehensive small-Qwen, UTF-8, CLI, reset/reload, context-exhaustion, and allocation-failure tests.
8. Ran focused regressions and one real Qwen3.8-27B CLI smoke test (ten short exchanges, all incremental after the first).
9. Ran broad repository discovery and archive-integrity verification; results are recorded in the structured JSON files.
