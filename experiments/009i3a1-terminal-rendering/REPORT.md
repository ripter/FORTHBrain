# 009I.3A.1 — Interactive Terminal Rendering and Visual Polish

Experiment 009I.3A.1 resolves the interactive slash-menu scrolling defect in `cli.fs`, establishes single-owner coordinate-tracked rendering for the input line and popup menu, introduces a centralized visual theme (`tools/cli/cli-theme.fs`) with full `NO_COLOR` / `TERM=dumb` / pipe compatibility, updates the startup project identity and contextual performance warnings, and validates actual rendered terminal screen states over a real OS PTY coupled to a VT100/ANSI screen-state and scrollback emulator (`tests/vt_screen.py`).

**[Rendering design](rendering-design.md)** ·
**[Theme specification](theme.md)** ·
**[Before capture (009I.3A)](screen-captures/before-009i3a-load-sequence.txt)** ·
**[After capture (009I.3A.1)](screen-captures/after-009i3a1-load-sequence.txt)** ·
**[Interactive smoke session](screen-captures/interactive-smoke-session.txt)** ·
**[Remaining limitations](remaining-limitations.md)**

## 1. Root Cause & Fix Summary

- **Why 009I.3A scrolled duplicate menus**: `cli-menu-draw` used DECSC/DECRC (`ESC 7` / `ESC 8`), which save *absolute viewport coordinates*. Whenever `fb> ` was near or at the bottom row of a terminal (such as after `/help` or normal shell output), printing menu lines scrolled the viewport upward while `ESC 8` restored the cursor to the bottom row *beneath* the menu. Each subsequent character (`/` -> `/l` -> `/lo` -> `/loa` -> `/load`) echoed a new input fragment at the bottom row and scrolled another complete menu into terminal history (5 stacked menus and 43 scrollback lines on a 24x80 terminal).
- **Single-owner coordinate-tracked renderer (`cli-ui-render`)**: During `cli-edit-line`, Gforth's `decode` / `ekey` / history kernel handles in-memory UTF-8 editing and command history while `edit-update` is bound to a `catch`-guarded no-op (`cli-noop-update`) and restored on exit so `/forth` keeps native `accept`. `cli-ui-render` owns all cursor motion relative to `Prompt Row 0`, accounts for `"fb> "` prompt width and VT100 deferred-wrap (`xenl`) boundaries, clips every menu row strictly to `<= cols - 1` columns, erases stale rows with `\e[2K` when menus or wrapped inputs shrink, adapts menu height to `rows`, and re-layouts on `SIGWINCH` resize without clearing conversation history.
- **Additional bugs found and fixed during inspection and smoke testing**:
  1. `cli-path-join` directory slash off-by-one and subdirectory `cli-dir?` resolution so nested path Tab completion (`/load bu` -> `/load build/` -> `mo` -> `/load build/models/`) works cleanly.
  2. Candidate selection clamping (`cli-menu-clamp-sel`) and viewport scrolling (`cli-menu-scroll`) when navigating past row 8 or filtering after pressing Down.
  3. Progress bar (`cli-prog-draw`) and `stats:` width formatting so 80-column and narrow terminals update progress strictly on a single line without wrapping into scrollback.
  4. Suppression of Gforth `term-rgb?` OSC 10/11 queries and `k-fgcolor`/`k-bgcolor` replies, plus base-safe decimal CSI emission (`cli-dec.`) after `hex` in `/forth`.
  5. Elimination of a 2-cell-per-turn stack leak in `cli-main` around `cli-read-line` and clean newline emission on interactive `Enter` (fixing `/quitunloaded`).

## 2. Before vs. After Rendered Screen Comparison (24x80 PTY after `/help`, typing `/load`)

| Metric (`/` -> `/l` -> `/lo` -> `/loa` -> `/load`) | 009I.3A (`c7956e1`) | 009I.3A.1 |
| --- | ---: | ---: |
| Visible menus on screen after `/load` | **5** stacked menus | **1** active in-place menu |
| Stale `/` rows remaining after `/l` | All 9 rows left on screen | **0** (rows 17..23 erased) |
| Active prompt row stability (`/` through `/load`) | Drifted across 5 rows | Pinned at row 14 |
| Cursor position after `/load` | `(23, 9)` (stranded below menu) | `(14, 9)` (at `fb> /load`) |
| Menu lines leaked into terminal scrollback | **37+** menu lines (43 total lines) | **0** menu lines |

Full step-by-step rendered grids are archived in [`screen-captures/before-009i3a-load-sequence.txt`](screen-captures/before-009i3a-load-sequence.txt) and [`screen-captures/after-009i3a1-load-sequence.txt`](screen-captures/after-009i3a1-load-sequence.txt).

## 3. Project Identity, Theme, and Compatibility

- **Startup identity**: `FORTHBrain` / `The programmable neural computer.` without an unconditional Qwen warning in the startup banner.
- **Contextual warnings**: `cli-perf-warning` displays model- and backend-relevant guidance when portable execution or experimental Qwen3.8-27B is actually active.
- **Centralized theme (`tools/cli/cli-theme.fs`)**: Mint/cyan branding, prompts and commands; bold white-on-blue selection bar (`1;97;48;5;25` on 256-color, `1;97;44` on 16-color); normal foreground for streamed model output; muted gray descriptions, hints and statistics; green success indicators; amber warnings/experimental notices; red errors.
- **Compatibility**: Zero core neural engine files (`forthbrain.fs`, `src/*`, `architectures/*`) were modified. Piped/redirected input, `TERM=dumb`, `NO_COLOR=1`, Gforth command history, `/forth` REPL, streamed generation, and `termios`/attribute restoration on exit and error are all preserved.

## 4. Validation & Archive Integrity

- **Visual PTY + VT100 screen-state suite (`tests.test_terminal_rendering_009i3a1`)**: **7/7** passed — testing `/` -> `/l` -> `/lo` -> `/loa` -> `/load` at both top and bottom of viewport, Up/Down scrolling past 8 items, Backspace, Escape, Tab command/argument/nested-path completion, Enter cleanup, narrow (`24x32`) and short (`8x64`) viewports, multi-line wrapped input (`24x40`), live `SIGWINCH` resize, 256-color / 16-color / `NO_COLOR=1` styling, contextual SmolLM2 & Qwen portable warnings, `/forth` `hex` base resilience, and single-line in-place progress bars.
- **Interactive smoke session**: End-to-end 9-stage PTY session archived in [`screen-captures/interactive-smoke-session.txt`](screen-captures/interactive-smoke-session.txt) (0 menu lines in scrollback).
- **Focused CLI regression suite**: **50/50** passed in 213.5 s across `test_terminal_rendering_009i3a1`, `test_interactive_ux_009i3a`, `test_public_engine_009b`, `test_qwen27b_interactive_009i3`, `test_qwen_generation_009g3`, and `test_qwen_native_009h` ([`regression-results.json`](regression-results.json), [`evidence/focused-cli-regression.log`](evidence/focused-cli-regression.log)). Shared engine code was untouched; the 227/227 baseline engine contracts remain unchanged.
- **Historical archive integrity**: **863/863** files under `experiments/` verified byte-identical to starting commit `c7956e14388a52c45336e18abee9b90425756a95`, and both untracked recovery drafts (`tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs`) remain untracked and byte-identical ([`archive-integrity.json`](archive-integrity.json)).

## 5. Provenance

- Starting commit: `c7956e14388a52c45336e18abee9b90425756a95`
- Implementation commit: `8fbe2818ec20a0bb5a9fa4742af3af01d59ce380`
- Model: `openrouter/~google/gemini-carbon-latest` (Gemini Carbon Latest)
- Development and verification elapsed time: **3957 s (65 min 57 s)**
- No Claude or Anthropic model or subagent was used.
- Nothing was pushed or published.
