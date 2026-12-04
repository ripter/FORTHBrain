# 009I.3A.1 — Coordinate-Tracked Terminal Rendering Design

## 1. Root Cause of the 009I.3A Rendering Defect

In Experiment 009I.3A, `tools/cli/cli-lineedit.fs` attempted to render the slash-command popup menu alongside Gforth's built-in `xedit-update` line renderer using `save-cursor-position` (`ESC 7`, DECSC), `cr` (`\r\n`), `0 erase-display` (`\e[0J`), and `restore-cursor-position` (`ESC 8`, DECRC):

1. **Viewport scroll invalidates DECSC/DECRC (`ESC 7` / `ESC 8`)**:
   DECSC saves **absolute viewport coordinates** `(row, col)`. Whenever `fb> /` sat near or at the bottom row of a terminal (such as row 24 of a 24-row window after `/help` or normal shell history), emitting 9–10 `\r\n` linefeeds scrolled the viewport upward by 9–10 rows, pushing `fb> /` to row 14–15 while leaving the saved coordinate at row 24. Calling `ESC 8` then restored the cursor to **row 24** — *beneath* the menu just drawn — rather than back to `fb> /`.
2. **Competing cursor ownership between `xedit-update` and `cli-menu-draw`**:
   On the next keystroke (`l`), Gforth's `xedit-update` moved left 1 column on row 24 (`\e[1D`), echoed `/l` below the `/` menu, saved row 24 again with `ESC 7`, and emitted 3 more `\r\n`s — scrolling the `/` menu into terminal history and printing a second menu for `/l`. Typing `/`, `l`, `o`, `a`, `d` therefore produced five separate printed menus stacked in terminal scrollback (`before-009i3a-load-sequence.txt`: 43 scrollback lines added).
3. **Unaccounted prompt width and terminal background queries**:
   Gforth's default `xedit-update` assumes column 0 has no prompt prefix (`"fb> "` is 4 columns), causing wrap calculations to drift by 4 columns on multi-line inputs, and `everyline` emitted OSC 10/11 color queries whose asynchronous terminal replies triggered `xbgcolor` attribute mutations.
4. **Progress line wrapping on 80-column and narrow terminals**:
   `cli-prog-draw` could reach 81–82 characters during `tensors` / `metadata` / `prefill` phases (`> 80` columns), wrapping onto a second row so `\r` only overwrote the wrapped tail and leaked partial progress lines into history.

## 2. Unified Single-Owner Renderer (`cli-ui-render`)

`tools/cli/cli-lineedit.fs` separates **editing state** from **terminal rendering**:

- **State machine reuse**: Gforth's `everyline`, `ekey`, `decode`, UTF-8 cursor stepping, kill/yank ring, and persistent history (`write-history`, `prev-line`, `next-line`) remain the sole line-buffer state machine.
- **Exclusive cursor ownership**: While `cli-edit-line` is active, `edit-update` is temporarily bound to a stack-preserving no-op (`cli-noop-update`) and restored in a `catch`-guarded cleanup block before returning or re-throwing. Consequently, `/forth` keeps stock Gforth `accept` behavior while chat editing has zero competing cursor motions.
- **Relative coordinate anchor (`Prompt Row 0`)**:
  The renderer tracks `(cli-cur-row, cli-cur-col)`, `cli-old-end-row`, and `cli-old-menu-rows` relative to the row where `fb> ` begins (`Row 0`):
  1. Move up `cli-cur-row` rows (`\e[<n>A`) and `\r` to `(0, 0)`.
  2. Redraw `cli-prompt` (`"fb> "`, 4 columns) and `buf[0..span)`.
  3. Normalize VT100 deferred wrap (`pending_wrap` / `xenl`): using Gforth's `+x-lines+rest` seeded with `(0, 4)`, when total width lands on an exact multiple of `cols` (`rest == cols`), emit `\r\n` before `\e[0K` so the cursor advances deterministically to `(lines + 1, 0)` without erasing column `cols - 1`.
  4. Render at most `new-menu-rows` items + optional overflow footer beneath `end-row`, clipping every row via `cli-type-clip` to at most `cols - 1` display columns so no menu row can ever auto-wrap.
  5. Clear stale rows whenever `old_bottom = cli-old-end-row + cli-old-menu-rows` exceeds `new_bottom = end_row + new_menu_rows` by stepping through the difference with `\r\n\e[2K`.
  6. Move up `drawn_bottom - pos_row` rows (`\e[<n>A`), `\r`, and right `pos_col` columns (`\e[<n>C`) to park the cursor at the exact editing offset `(pos_row, pos_col)`.

## 3. Why Scrollback Pollution Cannot Occur

Let terminal height be `H = rows` and wrapped prompt+input height be `I = end_row + 1`:

- `cli-menu-layout` caps `new-menu-rows <= max(0, H - I)` (reserving 1 extra breathing row whenever `H - I >= 3`).
- Even when `fb> ` starts on the bottom row `H - 1`, opening the menu on `/` shifts pre-existing conversation lines upward at most once so `Prompt Row 0` sits at `>= 0` with `new-menu-rows` rows beneath it on screen.
- Every subsequent keystroke (`/l`, `/lo`, `/loa`, `/load`, Up/Down, Backspace) redraws strictly within those existing rows and clears stale rows in place — producing **zero** additional linefeeds at the bottom margin.
- On `Esc`, `Tab` completion, `Enter` submission, `Ctrl-D`, or error unwind, `cli-menu-clear` / `cli-submit-line` erases all menu rows before advancing to a new line. No menu row ever reaches row 0 to scroll off the top of the viewport.

## 4. Terminal Sizing, Resize, and Progress Width Safety

- **Narrow terminals**: `cli-menu-draw-row` scales the command column (`26 -> 24 -> 16 -> maxw - 2`) and clips UTF-8 codepoints cleanly via `cli-type-clip` so every row stays `<= cols - 1` columns even at `cols = 20..34`.
- **Short terminals**: `cli-menu-layout` shrinks visible candidate rows dynamically (`1..8`) to fit `rows`.
- **Live resize (`SIGWINCH` / geometry change)**: `k-winch` and automatic `(cols, rows)` delta detection in `cli-ui-render` erase from `(Prompt Row 0, 0)` downward (`\e[0J`) — preserving conversation history above the prompt — and re-layout input wrapping and menu columns immediately.
- **Progress bars**: `cli-prog-draw` adapts the bar width (`20 -> 10 -> 0` cells) and clips metrics to `cols - 1` columns so `\r` + `\e[0K` always updates a single physical line in place.
