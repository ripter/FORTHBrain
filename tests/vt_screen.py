"""VT100/ANSI terminal screen-state and scrollback emulator for CLI visual tests.

Models a real character-cell terminal grid `(rows, cols)` including:
- Explicit scrollback buffer recording every line scrolled off row 0
- VT100 deferred wrap (`pending_wrap` / `xenl`) at the right margin
- DECSC / DECRC (`ESC 7` / `ESC 8`) viewport-relative cursor save/restore
- Relative and absolute CSI cursor motions (`A`, `B`, `C`, `D`, `E`, `F`, `G`, `H`, `f`)
- Line and display erase (`0K`, `1K`, `2K`, `0J`, `1J`, `2J`, `3J`)
- SGR text attributes and 16 / 256 / 24-bit colors (`m`)
- UTF-8 decoding and East Asian wide-character cell widths
- Dynamic viewport resize (`resize(rows, cols)`)
"""
from __future__ import annotations

import codecs
from dataclasses import dataclass, replace
import unicodedata


def char_width(ch: str) -> int:
    if not ch or unicodedata.combining(ch):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


@dataclass(frozen=True)
class Style:
    fg: str | None = None
    bg: str | None = None
    bold: bool = False
    dim: bool = False
    reverse: bool = False

    def is_plain(self) -> bool:
        return (
            self.fg is None
            and self.bg is None
            and not self.bold
            and not self.dim
            and not self.reverse
        )


PLAIN = Style()


@dataclass
class Cell:
    ch: str = " "
    style: Style = PLAIN


class VtScreen:
    def __init__(self, rows: int = 24, cols: int = 80) -> None:
        assert rows >= 1 and cols >= 1
        self.rows = rows
        self.cols = cols
        self.grid: list[list[Cell]] = [self._blank_row() for _ in range(rows)]
        self.scrollback: list[str] = []
        self.cur_row = 0
        self.cur_col = 0
        self.pending_wrap = False
        self.style = PLAIN
        self._saved = (0, 0, False, PLAIN)
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._state = "ground"
        self._csi_buf = ""
        self._osc_buf = ""
        self.bell_count = 0
        self.osc_queries: list[str] = []

    def _blank_row(self, cols: int | None = None) -> list[Cell]:
        n = self.cols if cols is None else cols
        return [Cell() for _ in range(n)]

    def resize(self, new_rows: int, new_cols: int) -> None:
        assert new_rows >= 1 and new_cols >= 1
        resized: list[list[Cell]] = []
        for row in self.grid:
            if len(row) >= new_cols:
                resized.append(row[:new_cols])
            else:
                resized.append(row + [Cell() for _ in range(new_cols - len(row))])
        if len(resized) > new_rows:
            excess = len(resized) - new_rows
            # Trim blank bottom rows first; only push to scrollback if cursor forces it.
            while excess > 0 and self.cur_row < len(resized) - 1 and self._row_str(resized[-1]) == "":
                resized.pop()
                excess -= 1
            while len(resized) > new_rows:
                top = resized.pop(0)
                self.scrollback.append(self._row_str(top))
                self.cur_row = max(0, self.cur_row - 1)
        elif len(resized) < new_rows:
            for _ in range(new_rows - len(resized)):
                resized.append(self._blank_row(new_cols))
        self.rows = new_rows
        self.cols = new_cols
        self.grid = resized
        self.cur_row = min(max(0, self.cur_row), self.rows - 1)
        self.cur_col = min(max(0, self.cur_col), self.cols - 1)
        self.pending_wrap = False

    @staticmethod
    def _row_str(row: list[Cell]) -> str:
        return "".join(c.ch for c in row).rstrip()

    def _linefeed(self) -> None:
        if self.cur_row + 1 < self.rows:
            self.cur_row += 1
        else:
            top = self.grid.pop(0)
            self.scrollback.append(self._row_str(top))
            self.grid.append(self._blank_row())

    def feed_bytes(self, data: bytes) -> None:
        text = self._decoder.decode(data, final=False)
        if text:
            self.feed(text)

    def feed(self, text: str) -> None:
        for ch in text:
            self._step(ch)

    def _step(self, ch: str) -> None:
        if self._state == "ground":
            code = ord(ch)
            if ch == "\x1b":
                self._state = "esc"
            elif ch == "\r":
                self.cur_col = 0
                self.pending_wrap = False
            elif ch in ("\n", "\v", "\f"):
                self.pending_wrap = False
                self._linefeed()
            elif ch == "\b":
                self.pending_wrap = False
                self.cur_col = max(0, self.cur_col - 1)
            elif ch == "\t":
                self.pending_wrap = False
                self.cur_col = min(self.cols - 1, ((self.cur_col // 8) + 1) * 8)
            elif ch == "\x07":
                self.bell_count += 1
            elif code >= 32:
                self._put_char(ch)
            return

        if self._state == "esc":
            if ch == "[":
                self._state = "csi"
                self._csi_buf = ""
            elif ch == "]":
                self._state = "osc"
                self._osc_buf = ""
            elif ch == "7":
                self._saved = (self.cur_row, self.cur_col, self.pending_wrap, self.style)
                self._state = "ground"
            elif ch == "8":
                r, c, pw, st = self._saved
                self.cur_row = min(max(0, r), self.rows - 1)
                self.cur_col = min(max(0, c), self.cols - 1)
                self.pending_wrap = pw
                self.style = st
                self._state = "ground"
            elif ch == "c":
                self.__init__(self.rows, self.cols)
            else:
                self._state = "ground"
            return

        if self._state == "osc":
            if ch == "\x07":
                self.osc_queries.append(self._osc_buf)
                self._state = "ground"
            elif ch == "\x1b":
                self._state = "osc_esc"
            else:
                self._osc_buf += ch
            return

        if self._state == "osc_esc":
            if ch == "\\":
                self.osc_queries.append(self._osc_buf)
            self._state = "ground"
            return

        if self._state == "csi":
            if "\x40" <= ch <= "\x7e":
                self._dispatch_csi(self._csi_buf, ch)
                self._state = "ground"
            else:
                self._csi_buf += ch

    def _put_char(self, ch: str) -> None:
        w = char_width(ch)
        if w == 0:
            return
        if self.pending_wrap:
            self.cur_col = 0
            self._linefeed()
            self.pending_wrap = False
        if w == 2 and self.cur_col == self.cols - 1 and self.cols >= 2:
            self.grid[self.cur_row][self.cur_col] = Cell(" ", self.style)
            self.cur_col = 0
            self._linefeed()
        self.grid[self.cur_row][self.cur_col] = Cell(ch, self.style)
        if w == 2 and self.cur_col + 1 < self.cols:
            self.grid[self.cur_row][self.cur_col + 1] = Cell("", self.style)
        if self.cur_col + w >= self.cols:
            self.cur_col = self.cols - 1
            self.pending_wrap = True
        else:
            self.cur_col += w

    def _dispatch_csi(self, params_raw: str, final: str) -> None:
        private = params_raw.startswith("?")
        clean = params_raw.lstrip("?>=")
        parts = [int(p) if p.isdigit() else 0 for p in clean.split(";")] if clean else []

        def p0(default: int = 1) -> int:
            return parts[0] if parts and parts[0] > 0 else default

        if private:
            return

        if final == "A":
            self.pending_wrap = False
            self.cur_row = max(0, self.cur_row - p0(1))
        elif final == "B":
            self.pending_wrap = False
            self.cur_row = min(self.rows - 1, self.cur_row + p0(1))
        elif final == "C":
            self.pending_wrap = False
            self.cur_col = min(self.cols - 1, self.cur_col + p0(1))
        elif final == "D":
            self.pending_wrap = False
            self.cur_col = max(0, self.cur_col - p0(1))
        elif final == "E":
            self.pending_wrap = False
            self.cur_row = min(self.rows - 1, self.cur_row + p0(1))
            self.cur_col = 0
        elif final == "F":
            self.pending_wrap = False
            self.cur_row = max(0, self.cur_row - p0(1))
            self.cur_col = 0
        elif final == "G":
            self.pending_wrap = False
            self.cur_col = min(self.cols - 1, max(1, p0(1)) - 1)
        elif final in ("H", "f"):
            self.pending_wrap = False
            r = parts[0] if len(parts) >= 1 and parts[0] > 0 else 1
            c = parts[1] if len(parts) >= 2 and parts[1] > 0 else 1
            self.cur_row = min(self.rows - 1, r - 1)
            self.cur_col = min(self.cols - 1, c - 1)
        elif final == "s":
            self._saved = (self.cur_row, self.cur_col, self.pending_wrap, self.style)
        elif final == "u":
            r, c, pw, st = self._saved
            self.cur_row = min(max(0, r), self.rows - 1)
            self.cur_col = min(max(0, c), self.cols - 1)
            self.pending_wrap = pw
            self.style = st
        elif final == "K":
            self.pending_wrap = False
            mode = parts[0] if parts else 0
            if mode == 0:
                for c in range(self.cur_col, self.cols):
                    self.grid[self.cur_row][c] = Cell()
            elif mode == 1:
                for c in range(0, self.cur_col + 1):
                    self.grid[self.cur_row][c] = Cell()
            elif mode == 2:
                self.grid[self.cur_row] = self._blank_row()
        elif final == "J":
            self.pending_wrap = False
            mode = parts[0] if parts else 0
            if mode == 0:
                for c in range(self.cur_col, self.cols):
                    self.grid[self.cur_row][c] = Cell()
                for r in range(self.cur_row + 1, self.rows):
                    self.grid[r] = self._blank_row()
            elif mode == 1:
                for r in range(0, self.cur_row):
                    self.grid[r] = self._blank_row()
                for c in range(0, self.cur_col + 1):
                    self.grid[self.cur_row][c] = Cell()
            elif mode in (2, 3):
                self.grid = [self._blank_row() for _ in range(self.rows)]
                if mode == 3:
                    self.scrollback.clear()
        elif final == "m":
            self._apply_sgr(parts if parts else [0])

    def _apply_sgr(self, codes: list[int]) -> None:
        st = self.style
        i = 0
        while i < len(codes):
            c = codes[i]
            if c == 0:
                st = PLAIN
            elif c == 1:
                st = replace(st, bold=True)
            elif c == 2:
                st = replace(st, dim=True)
            elif c == 7:
                st = replace(st, reverse=True)
            elif c == 22:
                st = replace(st, bold=False, dim=False)
            elif c == 27:
                st = replace(st, reverse=False)
            elif 30 <= c <= 37 or 90 <= c <= 97:
                st = replace(st, fg=str(c))
            elif c == 39:
                st = replace(st, fg=None)
            elif 40 <= c <= 47 or 100 <= c <= 107:
                st = replace(st, bg=str(c))
            elif c == 49:
                st = replace(st, bg=None)
            elif c == 38 and i + 2 < len(codes) and codes[i + 1] == 5:
                st = replace(st, fg=f"38;5;{codes[i + 2]}")
                i += 2
            elif c == 48 and i + 2 < len(codes) and codes[i + 1] == 5:
                st = replace(st, bg=f"48;5;{codes[i + 2]}")
                i += 2
            elif c == 38 and i + 4 < len(codes) and codes[i + 1] == 2:
                st = replace(st, fg=f"38;2;{codes[i+2]};{codes[i+3]};{codes[i+4]}")
                i += 4
            elif c == 48 and i + 4 < len(codes) and codes[i + 1] == 2:
                st = replace(st, bg=f"48;2;{codes[i+2]};{codes[i+3]};{codes[i+4]}")
                i += 4
            i += 1
        self.style = st

    @property
    def cursor(self) -> tuple[int, int]:
        return (self.cur_row, self.cur_col)

    def row_text(self, r: int) -> str:
        return self._row_str(self.grid[r])

    def lines(self) -> list[str]:
        return [self._row_str(r) for r in self.grid]

    def nonempty_rows(self) -> list[tuple[int, str]]:
        return [(idx, line) for idx, line in enumerate(self.lines()) if line]

    def row_has_bg(self, r: int) -> bool:
        return any(cell.style.bg is not None or cell.style.reverse for cell in self.grid[r])

    def snapshot(self, title: str = "") -> str:
        header = f"=== {title} (viewport {self.rows}x{self.cols}, cursor=({self.cur_row},{self.cur_col}), scrollback={len(self.scrollback)}) ==="
        out = [header]
        border = "+" + ("-" * self.cols) + "+"
        out.append(border)
        for r, row in enumerate(self.grid):
            chars = []
            for c, cell in enumerate(row):
                ch = cell.ch if cell.ch != "" else " "
                chars.append(ch)
            line = "".join(chars)
            tag = " <SEL>" if self.row_has_bg(r) else ""
            cur_tag = f" <CUR col={self.cur_col}>" if r == self.cur_row else ""
            out.append(f"|{line}|{tag}{cur_tag}")
        out.append(border)
        return "\n".join(out)
