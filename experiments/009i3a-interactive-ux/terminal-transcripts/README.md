# Terminal transcripts

- `interactive-discovery-raw.txt` — raw PTY bytes for a session that opens the
  slash menu, filters to `/lo`, completes `/load`, opens path completion for
  `build/models/Smol`, then exits.
- `interactive-discovery.txt` — the same transcript with ANSI cursor controls
  removed. Repeated menu redraws remain, so the live filtering and completion
  are visible.
- `27b-smoke-raw.txt` — raw PTY bytes for the bounded Qwen3.8-27B session.
- `27b-smoke-clean.txt` — the 27B session with ANSI controls and menu redraw
  blocks removed. Progress updates, the streamed response and the final
  statistics line are preserved.
- `noninteractive-stats.txt` — piped input with `/stats on`; no menu, ANSI or
  progress decoration is emitted, but the optional final statistics are shown.

The raw files are the primary evidence. Clean files are for readability.
