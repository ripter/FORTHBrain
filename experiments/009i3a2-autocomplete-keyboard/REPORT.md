# 009I.3A.2 — Autocomplete Keyboard Interaction

Experiment 009I.3A.2 corrects two interactive keyboard defects in the
009I.3A.1 terminal UI without changing its appearance, theme, or in-place
rendering:

1. Enter submitted partially typed input while the autocomplete menu was
   visible instead of accepting the highlighted suggestion.
2. History recall replaced the buffer but did not reliably refresh completion,
   especially after the menu had been dismissed with Escape.

## 1. Changes

- **Enter accepts a visible suggestion**: when the menu is visible, Enter
  accepts the highlighted command or argument. It does not execute the command.
  If the highlighted suggestion already exactly matches the input, Enter
  submits instead of re-accepting the same complete suggestion, so fully typed
  commands still submit with one Enter.
- **Tab uses the same acceptance path**: Tab and Enter share
  `cli-menu-accept`, buffer/cursor updates, and completion refresh.
- **Argument completion refresh**: accepting a command appends its separator
  and refreshes argument candidates when the command has a registered argument
  completion. Accepting a directory argument refreshes nested path candidates;
  accepting a file or scalar argument closes the menu.
- **Shared input-change handling**: typing, deletion, paste, and history recall
  all pass through `cli-handle-edit-key`, which snapshots, decodes, refreshes
  completion, and renders once.
- **History completion context**: `cli-history-input` clears stale menu kind,
  selection, scroll and Escape-dismissal state before decoding a history key.
  A recalled slash command therefore gets the same completion refresh as typing
  it; recalled ordinary chat text does not open a menu.
- **History key priority**: Ctrl-P / Ctrl-N always perform explicit history
  navigation, even while the menu is visible. Up / Down navigate suggestions
  when the menu is visible and history when it is hidden.
- **History storage**: submitted lines are stored with trailing whitespace
  trimmed, so recalling a command accepted by completion does not leave a
  trailing space that would suppress command autocomplete.
- **Escape and submission**: Escape still dismisses the menu while preserving
  the edited line and cursor; the next Enter submits normally when the menu is
  hidden.

No terminal layout, color, theme, cursor-tracking, or renderer code was
redesigned. The change is confined to the line-editor keyboard state machine in
`tools/cli/cli-lineedit.fs`.

## 2. Keyboard behavior

| Input | Menu visible | Menu hidden |
| --- | --- | --- |
| Enter | Accept highlighted suggestion; submit if already exact | Submit |
| Tab | Accept highlighted suggestion and refresh arguments | Open menu or complete a single candidate |
| Up / Down | Move menu selection | History |
| Ctrl-P / Ctrl-N | History | History |
| Escape | Dismiss menu, keep text and cursor | Passed to the editor |
| Ctrl-U | Clear line and menu | Clear line |

## 3. Validation

Focused PTY + VT100 screen-state suites:

| Suite | Tests | Result |
| --- | ---: | --- |
| `tests.test_autocomplete_009i3a2` (new) | 7 | passed |
| `tests.test_terminal_rendering_009i3a1` | 7 | passed |
| `tests.test_interactive_ux_009i3a` | 7 | passed |
| **Total** | **21** | **passed** |

Noninteractive/public engine regression:

| Suite | Tests | Result |
| --- | ---: | --- |
| `tests.test_public_engine_009b` | 16 | passed |

The new suite verifies:

- Enter accepts a highlighted partial command, and a second Enter submits the
  completed command when appropriate.
- A fully typed command still submits with one Enter.
- Enter and Tab both accept argument completions.
- Recalled slash commands trigger autocomplete.
- Recalled ordinary chat messages do not trigger autocomplete.
- Up/Down navigate the menu when visible and history when hidden.
- Ctrl-P/Ctrl-N remain explicit history navigation while the menu is visible.
- Escape dismisses the menu and permits submission.
- The menu leaves no lines in scrollback.
- Prompt/selection theme attributes and noninteractive plain output are
  unchanged.

Evidence:

- [`evidence/focused-terminal-regression.log`](evidence/focused-terminal-regression.log)
- [`evidence/public-engine-regression.log`](evidence/public-engine-regression.log)
- [`regression-results.json`](regression-results.json)
- [`archive-integrity.json`](archive-integrity.json)

## 4. Scope

Modified implementation file:

- `tools/cli/cli-lineedit.fs`

Updated regression expectations:

- `tests/test_terminal_rendering_009i3a1.py`
- `tests/test_interactive_ux_009i3a.py`

New test and documentation:

- `tests/test_autocomplete_009i3a2.py`
- `experiments/009i3a2-autocomplete-keyboard/`

No neural engine, kernel, architecture, backend, model, sampling, or numerical
code was modified. No performance work was performed.

## 5. Provenance

- Starting commit: `573f6711aebf0922615678a5711fdb9e2bbb108c`
- Implementation commit: `1cf45de`
- Model: `openrouter/~deepseek/deepseek-flash-latest` (DeepSeek Flash Latest)
- Development and verification elapsed time: approximately 900 s (15 min)
- No Claude or Anthropic model or subagent was used.
- Nothing was pushed or published.
