"""009I.3A.1 PTY + VT100 screen-state visual acceptance tests.

Validates actual rendered terminal grid state, cursor coordinates, scrollback
cleanliness, resize handling, line wrapping, theme attributes, NO_COLOR,
contextual performance warnings, and in-place live progress rendering.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import pty
import re
import select
import signal
import struct
import subprocess
import termios
import time
import unittest

from tests.qwen35_generation_ref import GFORTH, ROOT, SMALL, env
from tests.vt_screen import PLAIN, VtScreen

SMOLLM = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
SGR_RE = re.compile(r"\x1b\[[0-9;]*m")


class VisualPtyCli:
    """Drives `gforth cli.fs` over a real OS PTY coupled to `VtScreen`."""

    def __init__(
        self,
        rows: int = 24,
        cols: int = 80,
        extra_env: dict[str, str] | None = None,
        unset_env: tuple[str, ...] = ("NO_COLOR", "FORTHBRAIN_PORTABLE_CORE"),
    ) -> None:
        os.makedirs(ROOT / "build/009i3a1", exist_ok=True)
        self.rows = rows
        self.cols = cols
        self.screen = VtScreen(rows=rows, cols=cols)
        self.raw_bytes = bytearray()

        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        self.slave = os.dup(slave)
        self.initial_termios = termios.tcgetattr(self.slave)

        child_env = env(extra_env)
        for key in unset_env:
            if not extra_env or key not in extra_env:
                child_env.pop(key, None)
        child_env.setdefault("TERM", "xterm-256color")
        child_env.setdefault("COLORTERM", "truecolor")
        child_env.setdefault("GFORTHHIST", str(ROOT / f"build/009i3a1/hist-{os.getpid()}-{id(self)}"))

        self.proc = subprocess.Popen(
            [GFORTH, "cli.fs"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            cwd=ROOT,
            env=child_env,
            close_fds=True,
            start_new_session=True,
        )
        os.close(slave)

    def send(self, data: str | bytes) -> None:
        payload = data.encode("utf-8") if isinstance(data, str) else data
        os.write(self.master, payload)

    def drain(self, seconds: float = 0.15) -> bytes:
        end = time.time() + seconds
        chunk_acc = bytearray()
        while time.time() < end:
            ready, _, _ = select.select([self.master], [], [], 0.02)
            if not ready:
                continue
            try:
                chunk = os.read(self.master, 65536)
            except OSError:
                break
            if not chunk:
                break
            chunk_acc.extend(chunk)
            self.raw_bytes.extend(chunk)
            self.screen.feed_bytes(chunk)
        return bytes(chunk_acc)

    def wait_for_screen(self, predicate, timeout: float = 20.0, settle: float = 0.06) -> None:
        end = time.time() + timeout
        while not predicate(self.screen):
            if time.time() >= end:
                raise AssertionError(
                    f"timeout waiting for screen state:\n{self.screen.snapshot('TIMEOUT')}"
                )
            self.drain(0.05)
        if settle > 0:
            self.drain(settle)

    def wait_for_prompt(self, timeout: float = 20.0) -> int:
        def has_active_prompt(scr: VtScreen) -> bool:
            return scr.row_text(scr.cur_row) == "fb>" and scr.cur_col == 4

        self.wait_for_screen(has_active_prompt, timeout=timeout)
        return self.screen.cur_row

    def run_cmd(self, cmd: str, timeout: float = 30.0) -> int:
        expected_echo = f"fb> {cmd}".rstrip()
        prev_count = sum(
            1 for ln in (self.screen.scrollback + self.screen.lines()) if ln == expected_echo
        )
        self.send(cmd + "\r")

        def finished(scr: VtScreen) -> bool:
            if scr.row_text(scr.cur_row) != "fb>" or scr.cur_col != 4:
                return False
            history_above = scr.scrollback + scr.lines()[: scr.cur_row]
            cur_count = sum(1 for ln in history_above if ln == expected_echo)
            return cur_count > prev_count

        self.wait_for_screen(finished, timeout=timeout)
        return self.screen.cur_row

    def resize(self, new_rows: int, new_cols: int) -> None:
        self.rows = new_rows
        self.cols = new_cols
        self.screen.resize(new_rows, new_cols)
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", new_rows, new_cols, 0, 0))
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGWINCH)
        except ProcessLookupError:
            pass
        self.drain(0.18)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        os.close(self.master)
        os.close(self.slave)


def menu_lines_in(lines: list[str]) -> list[str]:
    return [
        ln for ln in lines
        if ln.startswith("> /")
        or ln.startswith("  ... ")
        or ("show every command" in ln and not ln.strip().startswith("/help"))
        or ("load a Brain by name or GGUF path" in ln and "[NAME|PATH]" not in ln)
    ]


class TestTerminalRendering009I3a1(unittest.TestCase):
    def _assert_single_load_sequence(self, cli: VisualPtyCli) -> dict[str, str]:
        snapshots: dict[str, str] = {}
        sb_start = len(cli.screen.scrollback)
        expected_steps = [
            ("/", "/", 8, "/help"),
            ("/l", "l", 2, "/load"),
            ("/lo", "o", 2, "/load"),
            ("/loa", "a", 2, "/load"),
            ("/load", "d", 2, "/load"),
        ]
        pinned_prompt_row: int | None = None

        for full_input, key_ch, expected_items, expected_sel in expected_steps:
            cli.send(key_ch)
            cli.wait_for_screen(
                lambda scr, fi=full_input: scr.row_text(scr.cur_row) == f"fb> {fi}",
                timeout=5.0,
                settle=0.08,
            )
            snapshots[full_input] = cli.screen.snapshot(f"step {full_input}")
            lines = cli.screen.lines()
            prompt_rows = [idx for idx, ln in enumerate(lines) if ln.startswith("fb> ")]
            # Only the active prompt (plus any historical submitted `fb> /help` line above it)
            active_prompts = [idx for idx in prompt_rows if lines[idx] == f"fb> {full_input}"]
            self.assertEqual(
                len(active_prompts), 1,
                f"expected single active prompt for {full_input}:\n{snapshots[full_input]}",
            )
            prow = active_prompts[0]
            if pinned_prompt_row is None:
                pinned_prompt_row = prow
            else:
                self.assertEqual(
                    prow, pinned_prompt_row,
                    f"prompt row drifted during {full_input}:\n{snapshots[full_input]}",
                )

            # Exact cursor position right at end of edited text.
            self.assertEqual(
                cli.screen.cursor, (prow, 4 + len(full_input)),
                f"bad cursor on {full_input}:\n{snapshots[full_input]}",
            )

            # Exactly ONE selected menu line (`> ...`) on the entire screen, highlighted!
            sel_rows = [idx for idx, ln in enumerate(lines) if ln.startswith("> ")]
            self.assertEqual(
                len(sel_rows), 1,
                f"expected 1 selected row on {full_input}:\n{snapshots[full_input]}",
            )
            self.assertEqual(sel_rows[0], prow + 1)
            self.assertTrue(
                lines[sel_rows[0]].startswith(f"> {expected_sel} "),
                f"unexpected selected item on {full_input}: {lines[sel_rows[0]]!r}",
            )
            self.assertTrue(
                cli.screen.row_has_bg(sel_rows[0]),
                f"selected row lacks background highlight on {full_input}",
            )

            # Count active menu item rows immediately below prompt.
            below = [ln for ln in lines[prow + 1:] if ln and not ln.startswith("  ... ")]
            self.assertEqual(
                len(below), expected_items,
                f"stale or missing menu rows below {full_input}:\n{snapshots[full_input]}",
            )

            if full_input != "/":
                # Verify stale rows from `/` menu were completely cleared.
                below_all = "\n".join(lines[prow + 1:])
                self.assertNotIn("show every command", below_all)
                self.assertNotIn("/brains", below_all)
                self.assertNotIn("... 16 more", below_all)

            # Verify zero menu lines ever entered scrollback!
            new_sb = cli.screen.scrollback[sb_start:]
            self.assertEqual(
                menu_lines_in(new_sb), [],
                f"menu polluted scrollback on {full_input}: {new_sb}",
            )
        return snapshots

    def test_01_slash_load_sequence_top_and_bottom_of_terminal(self):
        # Part A: fresh terminal prompt near top of viewport.
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            cli.wait_for_prompt()
            self._assert_single_load_sequence(cli)
            self.assertEqual(cli.screen.scrollback, [])
            cli.send("\x15/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

        # Part B: prompt at the very bottom row of a 24x80 terminal (after `/help`),
        # which triggered 5 stacked menus in 009I.3A.
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            cli.wait_for_prompt()
            prow = cli.run_cmd("/help")
            self.assertEqual(prow, 23, "expected prompt at bottom row after /help")
            sb_after_help = len(cli.screen.scrollback)
            self._assert_single_load_sequence(cli)
            # Only the initial 9-row viewport make-room shift happened on `/`;
            # zero additional lines scrolled across `l`, `o`, `a`, `d`!
            self.assertLessEqual(len(cli.screen.scrollback) - sb_after_help, 10)
            self.assertEqual(menu_lines_in(cli.screen.scrollback[sb_after_help:]), [])
            cli.send("\x15/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_02_selection_scroll_backspace_escape_tab_and_enter_cleanup(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            prow = cli.wait_for_prompt()
            cli.send("/")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /")

            # Move Down 10 times (past the 8-item window!) to verify smooth viewport scrolling.
            for _ in range(10):
                cli.send("\x1b[B")
                cli.drain(0.04)
            cli.drain(0.1)
            lines = cli.screen.lines()
            sel = [idx for idx, ln in enumerate(lines) if ln.startswith("> ")]
            self.assertEqual(len(sel), 1)
            self.assertTrue(cli.screen.row_has_bg(sel[0]))
            self.assertEqual(cli.screen.cursor, (prow, 5))

            # Filter to `/lo` after scrolling down -> selection resets cleanly to index 0 (`/load`),
            # never throwing an out-of-range candidate exception on Tab!
            cli.send("lo")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /lo")
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load "))

            # Down selects `/load-experimental-27b`, Up returns to `/load`.
            cli.send("\x1b[B")
            cli.drain(0.1)
            self.assertTrue(cli.screen.row_text(prow + 1).strip().startswith("/load "))
            self.assertTrue(cli.screen.row_text(prow + 2).startswith("> /load-experimental-27b"))
            self.assertTrue(cli.screen.row_has_bg(prow + 2))
            self.assertFalse(cli.screen.row_has_bg(prow + 1))

            cli.send("\x1b[A")
            cli.drain(0.1)
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load "))

            # Backspace from `/lo` -> `/l` -> `/` -> `""` updates and finally clears menu.
            cli.send("\x7f")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /l")
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load "))

            cli.send("\x7f")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /")
            self.assertTrue(any("... 19 more" in ln for ln in cli.screen.lines()))

            cli.send("\x7f")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb>")
            self.assertEqual([ln for ln in cli.screen.lines()[prow + 1:] if ln], [])
            self.assertEqual(cli.screen.cursor, (prow, 4))

            # Escape dismisses and clears menu while preserving edited text and cursor.
            cli.send("/lo")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /lo")
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load"))
            cli.send("\x1b")
            cli.drain(0.15)
            self.assertEqual(cli.screen.row_text(prow), "fb> /lo")
            self.assertEqual([ln for ln in cli.screen.lines()[prow + 1:] if ln], [])
            self.assertEqual(cli.screen.cursor, (prow, 7))

            # After Esc dismissed the menu, first Tab re-opens ambiguous `/lo` matches,
            # second Tab completes `/load ` and immediately refreshes argument completions.
            cli.send("\t")
            cli.wait_for_screen(lambda s: s.row_text(prow + 1).startswith("> /load "))
            cli.send("\t")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /load" and s.cur_col == 10)
            cli.wait_for_screen(lambda s: s.row_text(prow + 1).startswith("> smollm2"))

            # Clear line, type `/`, highlight `/thinking`, press Enter:
            # Enter accepts the highlighted partial command and refreshes its
            # argument menu; it must not execute `/` on its own.
            cli.send("\x15/")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /")
            for _ in range(3):
                cli.send("\x1b[B")
                cli.drain(0.05)
            self.assertTrue(cli.screen.row_text(prow + 4).startswith("> /thinking"))
            cli.send("\r")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /thinking" and s.cur_col == 14,
                timeout=5.0,
            )
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> on "))
            self.assertNotIn("unknown command: /", "\n".join(cli.screen.lines()))

            # Escape dismisses the argument menu; the next Enter submits the
            # completed command normally.
            cli.send("\x1b")
            cli.drain(0.15)
            self.assertEqual([ln for ln in cli.screen.lines()[prow + 1:] if ln], [])
            cli.send("\r")
            next_prow = cli.wait_for_prompt()
            self.assertEqual(cli.screen.row_text(prow), "fb> /thinking")
            self.assertIn("thinking:", cli.screen.row_text(prow + 1))
            self.assertEqual(next_prow, prow + 2)
            self.assertEqual(menu_lines_in(cli.screen.lines()), [])
            self.assertEqual(menu_lines_in(cli.screen.scrollback), [])

            cli.send("/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
            restored = termios.tcgetattr(cli.slave)
            self.assertEqual(
                restored[3] & (termios.ICANON | termios.ECHO),
                cli.initial_termios[3] & (termios.ICANON | termios.ECHO),
            )
        finally:
            cli.close()

    def test_03_narrow_short_resize_and_wrapped_long_input(self):
        # 1. Narrow terminal (24x32): long command `/load-experimental-27b` must not wrap.
        cli = VisualPtyCli(rows=24, cols=32)
        try:
            prow = cli.wait_for_prompt()
            for ch in "/load":
                cli.send(ch)
                cli.drain(0.08)
            self.assertEqual(cli.screen.row_text(prow), "fb> /load")
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load"))
            self.assertTrue(cli.screen.row_text(prow + 2).startswith("  /load-experimental-27b"))
            self.assertEqual(cli.screen.row_text(prow + 3), "")
            self.assertEqual(cli.screen.cursor, (prow, 9))
            cli.send("\x15/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

        # 2. Short terminal (8x64): menu adapts height so prompt never scrolls off top.
        cli = VisualPtyCli(rows=8, cols=64)
        try:
            cli.wait_for_prompt()
            for ch in "/load":
                cli.send(ch)
                cli.drain(0.08)
            visible = cli.screen.lines()
            self.assertTrue(any(ln == "fb> /load" for ln in visible), cli.screen.snapshot("8x64"))
            self.assertEqual(sum(1 for ln in visible if ln.startswith("> ")), 1)
            self.assertEqual(menu_lines_in(cli.screen.scrollback), [])
            cli.send("\x15/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

        # 3. Dynamic resize (`24x80` -> `16x42` -> `26x92`) + multi-line wrapped input.
        cli = VisualPtyCli(rows=24, cols=40)
        try:
            prow = cli.wait_for_prompt()
            # Type 86 chars -> `4 + 86 = 90` cols across 40-col width -> rows prow..prow+2, col 10!
            long_msg = "A" * 36 + "B" * 40 + "C" * 10
            cli.send(long_msg)
            cli.wait_for_screen(lambda s: s.cursor == (prow + 2, 10), timeout=5.0)
            self.assertEqual(cli.screen.row_text(prow), "fb> " + "A" * 36)
            self.assertEqual(cli.screen.row_text(prow + 1), "B" * 40)
            self.assertEqual(cli.screen.row_text(prow + 2), "C" * 10)

            # Clear wrapped input (`Ctrl-U`) -> rows prow+1 and prow+2 must be erased!
            cli.send("\x15")
            cli.wait_for_screen(lambda s: s.cursor == (prow, 4))
            self.assertEqual(cli.screen.row_text(prow), "fb>")
            self.assertEqual(cli.screen.row_text(prow + 1), "")
            self.assertEqual(cli.screen.row_text(prow + 2), "")

            # Open menu and resize live!
            cli.send("/")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /")
            cli.resize(16, 44)
            # Send Down arrow if platform SA_RESTART kept read() asleep so geometry syncs too.
            cli.send("\x1b[B")
            cli.drain(0.15)
            self.assertEqual(sum(1 for ln in cli.screen.lines() if ln.startswith("> ")), 1)
            for ln in cli.screen.lines():
                self.assertLessEqual(len(ln), 44)
            cli.resize(26, 90)
            cli.send("\x1b[A")
            cli.drain(0.15)
            self.assertTrue(any(ln.startswith("> /help") for ln in cli.screen.lines()))

            cli.send("\x15/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_04_identity_theme_no_color_and_contextual_warnings(self):
        # 1. Exact startup identity, theme styling, and absence of unconditional Qwen warning.
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            prow = cli.wait_for_prompt()
            lines = [ln for ln in cli.screen.lines() if ln]
            self.assertEqual(lines[0], "FORTHBrain")
            self.assertEqual(lines[1], "The programmable neural computer.")
            self.assertIn("No Brain loaded. Type /help for commands, or /load NAME to begin.", lines[2])
            banner_text = "\n".join(cli.screen.lines())
            self.assertNotIn("Qwen portable generation costs", banner_text)

            # Brand cell is bold mint/cyan; subtitle is muted gray; active style after prompt is PLAIN.
            brand_row = next(i for i, ln in enumerate(cli.screen.lines()) if ln == "FORTHBrain")
            self.assertEqual(cli.screen.grid[brand_row][0].style.fg, "38;5;49")
            self.assertTrue(cli.screen.grid[brand_row][0].style.bold)
            self.assertEqual(cli.screen.grid[brand_row + 1][0].style.fg, "38;5;245")
            self.assertEqual(cli.screen.grid[prow][0].style.fg, "38;5;43")
            self.assertEqual(cli.screen.style, PLAIN, "attributes must be reset after prompt")

            # Contextual portable warning appears when switching to `/portable` with a Brain loaded.
            if SMOLLM.is_file():
                cli.run_cmd("/load smollm2", timeout=60)
                full_after_native = "\n".join(cli.screen.scrollback + cli.screen.lines())
                self.assertNotIn("portable execution is active", full_after_native)

                cli.run_cmd("/portable", timeout=10)
                full_after_portable = "\n".join(cli.screen.scrollback + cli.screen.lines())
                self.assertIn("portable execution is active", full_after_portable)
                self.assertNotIn("Qwen portable generation", full_after_portable)

            if SMALL.is_file():
                # Separate Qwen portable check in a fresh process (one arch per process).
                qcli = VisualPtyCli(rows=24, cols=80, extra_env={"FORTHBRAIN_QWEN35_08B": str(SMALL)})
                try:
                    qcli.wait_for_prompt()
                    qcli.run_cmd("/portable")
                    qcli.run_cmd("/context 128")
                    qcli.run_cmd("/load qwen35-0.8b", timeout=90)
                    qtext = "\n".join(qcli.screen.scrollback + qcli.screen.lines())
                    self.assertIn("Qwen portable generation costs seconds per token", qtext)
                    qcli.send("/quit\r")
                    qcli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
                    self.assertEqual(qcli.proc.wait(timeout=10), 0)
                finally:
                    qcli.close()

            cli.send("/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
            self.assertEqual(cli.screen.style, PLAIN)
        finally:
            cli.close()

        # 2. NO_COLOR=1 suppresses all SGR color sequences while preserving in-place menu UX.
        cli = VisualPtyCli(rows=24, cols=80, extra_env={"NO_COLOR": "1"})
        try:
            prow = cli.wait_for_prompt()
            for ch in "/load":
                cli.send(ch)
                cli.drain(0.06)
            self.assertEqual(cli.screen.row_text(prow), "fb> /load")
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load "))
            cli.send("\x15")
            cli.wait_for_prompt()
            cli.run_cmd("/help")
            cli.send("/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
            raw_str = cli.raw_bytes.decode("utf-8", "replace")
            self.assertEqual(SGR_RE.findall(raw_str), [], "NO_COLOR=1 must emit zero SGR sequences")
        finally:
            cli.close()

    @unittest.skipUnless(SMOLLM.is_file(), "SmolLM2 reference Brain required")
    def test_05_live_progress_updates_in_place_without_history_flood(self):
        # Test on a narrow 56-column terminal too, where 80-col progress bars previously wrapped!
        for cols in (80, 56):
            cli = VisualPtyCli(rows=24, cols=cols, extra_env={"FORTHBRAIN_STATS": "1"})
            try:
                cli.wait_for_prompt()
                cli.run_cmd("/load smollm2", timeout=60)
                cli.run_cmd("/max-tokens 3")
                cli.run_cmd("/temperature 0")
                cli.run_cmd("Explain in one short sentence what Forth is.", timeout=60)

                history = cli.screen.scrollback + cli.screen.lines()
                load_lines = [ln for ln in history if ln.startswith(("metadata ", "tensors ", "load "))]
                prefill_lines = [ln for ln in history if ln.startswith("prefill ")]
                # Intermediate progress phases (`metadata`, `tensors`) are cleared when `load`
                # finalizes, leaving at most 1 `load` line and 1 `prefill` line!
                self.assertLessEqual(
                    len(load_lines), 1,
                    f"load progress flooded history on cols={cols}: {load_lines}",
                )
                self.assertEqual(
                    len(prefill_lines), 1,
                    f"prefill progress flooded history on cols={cols}: {prefill_lines}",
                )
                self.assertIn("100%", prefill_lines[0])

                cli.send("/quit\r")
                cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
                self.assertEqual(cli.proc.wait(timeout=10), 0)
            finally:
                cli.close()

    @unittest.skipUnless(SMOLLM.is_file(), "SmolLM2 reference Brain required")
    def test_06_forth_repl_hex_base_16color_and_response_foreground(self):
        cli = VisualPtyCli(
            rows=24, cols=80,
            extra_env={"TERM": "xterm", "COLORTERM": ""},
            unset_env=("NO_COLOR", "FORTHBRAIN_PORTABLE_CORE"),
        )
        try:
            prow = cli.wait_for_prompt()
            # 16-color fallback uses cyan (`36`) and blue highlight (`44`).
            self.assertEqual(cli.screen.grid[1][0].style.fg, "36")
            cli.send("/")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /")
            self.assertEqual(cli.screen.grid[prow + 1][0].style.bg, "44")
            cli.send("\x15")
            cli.wait_for_prompt()

            # Enter `/forth`, switch `hex`, return via `chat-resume`, then verify `/` -> `/load`
            # still emits valid decimal CSI cursor sequences!
            cli.run_cmd("/load smollm2", timeout=60)
            cli.send("/forth\r")
            cli.wait_for_screen(lambda s: any("forth>" in ln for ln in s.lines()))
            cli.send("hex #10 .\r")
            cli.wait_for_screen(lambda s: any("A  ok" in ln or "a  ok" in ln for ln in s.lines()))
            cli.send("chat-resume\r")
            cli.wait_for_prompt()

            for ch in "/max-tokens":
                cli.send(ch)
                cli.drain(0.04)
            prow = cli.screen.cur_row
            self.assertEqual(cli.screen.row_text(prow), "fb> /max-tokens")
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /max-tokens"))
            cli.send(" 2\r")
            cli.wait_for_prompt()
            cli.send("/forth\r")
            cli.wait_for_screen(lambda s: any("forth>" in ln for ln in s.lines()))
            cli.send("decimal chat-resume\r")
            cli.wait_for_prompt()
            cli.run_cmd("/temperature 0")

            cli.run_cmd("Hello", timeout=60)
            # Find assistant response row right above `stats:` and verify normal foreground!
            stats_idx = max(
                i for i, ln in enumerate(cli.screen.lines()) if ln.startswith("stats:")
            )
            resp_idx = stats_idx - 1
            while resp_idx > 0 and not cli.screen.row_text(resp_idx):
                resp_idx -= 1
            self.assertGreater(resp_idx, 0)
            self.assertEqual(
                cli.screen.grid[resp_idx][0].style, PLAIN,
                "generated assistant response must use normal foreground",
            )
            self.assertTrue(
                cli.screen.grid[stats_idx][0].style.dim,
                "16-color stats should use dim/muted style",
            )

            cli.send("/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_07_midline_cursor_motion_insert_delete_and_nested_path_tab(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            prow = cli.wait_for_prompt()
            # Nested directory Tab completion: `/load bu` -> `/load build/` -> `mo` -> `/load build/models/`
            cli.send("/load bu\t")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /load build/")
            self.assertEqual(cli.screen.cursor, (prow, 16))
            cli.send("mo")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /load build/mo")
            cli.send("\t")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /load build/models/")
            self.assertEqual(cli.screen.cursor, (prow, 23))

            # Clear line, test Left, Right, Home (`Ctrl-A`), End (`Ctrl-E`), mid-line insert & Backspace.
            cli.send("\x15")
            cli.wait_for_prompt()
            cli.send("hello world")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> hello world")
            self.assertEqual(cli.screen.cursor, (prow, 15))

            for _ in range(5):
                cli.send("\x1b[D")
            cli.wait_for_screen(lambda s: s.cursor == (prow, 10))
            cli.send("forth ")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> hello forth world")
            self.assertEqual(cli.screen.cursor, (prow, 16))

            cli.send("\x01")  # Ctrl-A (Home)
            cli.wait_for_screen(lambda s: s.cursor == (prow, 4))
            cli.send("\x1b[C\x1b[C")  # 2 Right arrows
            cli.wait_for_screen(lambda s: s.cursor == (prow, 6))
            cli.send("\x05")  # Ctrl-E (End)
            cli.wait_for_screen(lambda s: s.cursor == (prow, 21))

            cli.send("\x15/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()


if __name__ == "__main__":
    unittest.main()
