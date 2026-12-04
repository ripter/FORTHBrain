# 009I.3A — Interactive CLI usability improvements

The experimental interactive CLI now reports actual engine progress during
loading, tokenization, conversation replay/prefill and generation, and it
discovers and completes slash commands without replacing Gforth's line editor.
The real 27B session used in 009I.3 was repeated: the same Brain answered
“OK” to “Reply with OK.” with visible prefill progress, an ETA and a final
statistics line.

**[Implementation summary](implementation-summary.md)** ·
**[Usage](usage.md)** ·
**[Timing definitions](timing-definitions.md)** ·
**[Terminal transcripts](terminal-transcripts/)** ·
**[Remaining limitations](remaining-limitations.md)**

## What changed

- A generic optional progress callback (`src/progress.fs`) reports load,
  tokenization, prefill and decode events. The engine contains no terminal
  rendering.
- The CLI renders a throttled progress bar with token counts, percentage,
  elapsed time, throughput and ETA. It finalizes the prefill line before
  streamed response text and optionally prints token counts and timings.
- `/stats on|off` and `FORTHBRAIN_STATS` control performance statistics.
- A shared command registry supplies help, discovery, completion and dispatch.
  `/bye` is a hidden alias; no second command inventory remains.
- The interactive line reader reuses Gforth's editor and history. It adds a
  filtered slash menu, Up/Down selection, Tab completion, Escape dismissal,
  argument completion and filesystem path completion.
- Redirected input and non-TTY output use the previous plain `accept` path and
  emit no menus, ANSI decoration or progress lines.

## Real 27B smoke test

The transcript is [27b-smoke-clean.txt](terminal-transcripts/27b-smoke-clean.txt)
(raw PTY bytes are in
[27b-smoke-raw.txt](terminal-transcripts/27b-smoke-raw.txt)). The run used
`/context 128`, native Apple ARM64/NEON execution, `/thinking off`, greedy
sampling, `/max-tokens 4`, and the existing per-load
`/load-experimental-27b` opt-in.

| Measurement | Value |
| --- | ---: |
| Prompt tokens | 16 |
| Prefill | 15 s |
| Time to first token | 15 s |
| Generated tokens (including EOG) | 2 |
| Decode | 0.99 s |
| Engine total | 16 s |

The displayed response was `OK`. Prefill progress advanced from `0 / 16`
through `16 / 16`; ETA was available after the second token. The CLI reported
64 layers, width 5120, vocabulary 248320, precision profile, native backend and
one worker. The experimental 27B guard was not changed.

## Validation

- Focused regression: **52/52** passed in 203.7 s.
- Broad regression: **227/227** passed in 1485.9 s (24 min 46 s), with zero
  failures, errors or skips. This is the previous 220-test baseline plus seven
  009I.3A tests. Command:
  `python3 -m unittest discover -s tests -p 'test_*.py' -v`.
- Earlier experiment archives: **842 files** checked against the starting
  commit; no missing or changed files. Both untracked recovery drafts remain
  byte-identical. See [archive-integrity.json](archive-integrity.json).
- PTY tests cover discovery, prefix filtering, selection, Tab completion,
  Escape, argument completion, path completion, history, error recovery,
  terminal restoration and `TERM=dumb` decoration suppression.
- Non-interactive tests cover plain output, optional statistics and the
  absence of ANSI/progress decoration.

## Provenance

- Starting commit: `c20655e861d717b2676f50f31df0c4c2c1d70488`
- Implementation commit: `b5192e3283b72bc287cf71c77cb6c2e1668531d4`
- Development model: `deepseek/deepseek-flash-latest` (DeepSeek Flash Latest)
- Development and verification elapsed time: **4053 s (67 min 33 s)**
- No Claude/Anthropic model or subagent was used.
- Nothing was pushed or published.

The durable summary is [regression-results.json](regression-results.json).
Raw logs are in [evidence/](evidence/) and terminal captures are in
[terminal-transcripts/](terminal-transcripts/).
