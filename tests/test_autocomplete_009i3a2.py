"""009I.3A.2 PTY + VT100 autocomplete keyboard interaction tests.

Covers Enter/Tab acceptance, argument refresh, history recall completion,
Ctrl-P/Ctrl-N history priority, Escape submission, scrollback cleanliness and
unchanged theme/noninteractive behavior.
"""
from __future__ import annotations

import unittest

from tests.qwen35_generation_ref import run_cli
from tests.test_terminal_rendering_009i3a1 import VisualPtyCli, menu_lines_in


class TestAutocomplete009I3a2(unittest.TestCase):
    def _prompt(self, cli: VisualPtyCli, timeout: float = 10.0) -> int:
        return cli.wait_for_prompt(timeout=timeout)

    def _submit_partial_history(self, cli: VisualPtyCli, text: str) -> None:
        """Create a history entry for a partial command without accepting it."""
        cli.send(text)
        cli.wait_for_screen(
            lambda s: s.row_text(s.cur_row).startswith(f"fb> {text}")
        )
        cli.send("\x1b")
        cli.drain(0.15)
        cli.send("\r")
        cli.wait_for_screen(
            lambda s: any(f"unknown command: {text}" in ln for ln in s.lines()),
            timeout=10.0,
        )
        cli.drain(0.15)

    def test_01_enter_accepts_partial_command_then_second_enter_submits(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            self._prompt(cli)
            cli.send("/hel")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /hel"
                and s.cur_col == 8
            )
            prow = cli.screen.cur_row
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /help "))

            cli.send("\r")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /help" and s.cur_col == 10,
                timeout=5.0,
            )
            # First Enter accepted only; it did not execute the partial `/hel`.
            self.assertNotIn("Session", "\n".join(cli.screen.lines()))
            self.assertEqual(
                [ln for ln in cli.screen.lines()[prow + 1:] if ln], []
            )

            cli.send("\r")
            cli.wait_for_screen(
                lambda s: any("Session" in ln for ln in s.lines()),
                timeout=10.0,
            )
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb>" and s.cur_col == 4,
                timeout=5.0,
            )
            self.assertEqual(menu_lines_in(cli.screen.lines()), [])
            self.assertEqual(menu_lines_in(cli.screen.scrollback), [])

            cli.send("/quit\r")
            cli.wait_for_screen(
                lambda s: any("unloaded" in ln for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_02_exact_command_submits_and_enter_tab_complete_arguments(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            self._prompt(cli)

            # A fully typed command is already the selected suggestion; Enter
            # must submit it rather than re-accepting the same menu forever.
            cli.send("/stats")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /stats"
                and s.cur_col == 10
            )
            self.assertTrue(cli.screen.row_text(cli.screen.cur_row + 1).startswith("> /stats "))
            cli.send("\r")
            cli.wait_for_screen(
                lambda s: any(ln.startswith("stats:") for ln in s.lines()),
                timeout=10.0,
            )
            self._prompt(cli)

            # Partial command + Enter accepts and refreshes arguments.
            cli.send("/sta")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /sta"
                and s.cur_col == 8
            )
            prow = cli.screen.cur_row
            cli.send("\r")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /stats" and s.cur_col == 11,
                timeout=5.0,
            )
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> on "))

            # Tab accepts the highlighted argument and closes the menu.
            cli.send("\t")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /stats on" and s.cur_col == 14,
                timeout=5.0,
            )
            self.assertEqual(
                [ln for ln in cli.screen.lines()[prow + 1:] if ln], []
            )
            cli.send("\r")
            cli.wait_for_screen(
                lambda s: any(ln.startswith("stats: on") for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(menu_lines_in(cli.screen.scrollback), [])

            cli.send("/quit\r")
            cli.wait_for_screen(
                lambda s: any("unloaded" in ln for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_03_history_recall_refreshes_slash_commands_not_chat(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            self._prompt(cli)
            cli.send("/stats on\r")
            cli.wait_for_screen(
                lambda s: any("stats: on" in ln for ln in s.lines()),
                timeout=10.0,
            )
            cli.drain(0.15)
            cli.send("hello there\r")
            cli.wait_for_screen(
                lambda s: any("load a Brain first" in ln for ln in s.lines()),
                timeout=10.0,
            )
            cli.drain(0.15)
            self._submit_partial_history(cli, "/lo")

            # Newest history: `/lo` -> slash autocomplete appears.
            cli.send("\x1b[A")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /lo" and s.cur_col == 7,
                timeout=5.0,
            )
            self.assertTrue(
                cli.screen.row_text(cli.screen.cur_row + 1).startswith("> /load ")
            )

            # Ctrl-P is explicit history even while the menu is visible.
            # Older history: ordinary chat must not open a menu.
            cli.send("\x10")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> hello there"
                and s.cur_col == 15,
                timeout=5.0,
            )
            self.assertEqual(
                [ln for ln in cli.screen.lines()[cli.screen.cur_row + 1:] if ln],
                [],
            )

            # Older history: a complete command with an argument behaves like
            # typing it, i.e. no argument menu is forced open.
            cli.send("\x1b[A")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /stats on"
                and s.cur_col == 13,
                timeout=5.0,
            )
            self.assertEqual(
                [ln for ln in cli.screen.lines()[cli.screen.cur_row + 1:] if ln],
                [],
            )

            # Down returns through history and reopens `/lo` completion.
            cli.send("\x1b[B")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> hello there",
                timeout=5.0,
            )
            cli.send("\x1b[B")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /lo",
                timeout=5.0,
            )
            self.assertTrue(
                cli.screen.row_text(cli.screen.cur_row + 1).startswith("> /load ")
            )

            # Escape hides the menu, but the next history recall refreshes it.
            cli.send("\x1b")
            cli.drain(0.15)
            self.assertEqual(
                [ln for ln in cli.screen.lines()[cli.screen.cur_row + 1:] if ln],
                [],
            )
            cli.send("\x10")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> hello there",
                timeout=5.0,
            )
            cli.send("\x0e")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /lo",
                timeout=5.0,
            )
            self.assertTrue(
                cli.screen.row_text(cli.screen.cur_row + 1).startswith("> /load ")
            )

            self.assertEqual(menu_lines_in(cli.screen.scrollback), [])
            cli.send("\x15")
            cli.send("/quit\r")
            cli.wait_for_screen(
                lambda s: any("unloaded" in ln for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_04_ctrl_p_ctrl_n_history_while_menu_visible(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            self._prompt(cli)
            cli.send("/stats on\r")
            cli.wait_for_screen(
                lambda s: any("stats: on" in ln for ln in s.lines()),
                timeout=10.0,
            )
            cli.drain(0.15)
            self._submit_partial_history(cli, "/lo")

            # Up/Down navigate the visible menu, not history.
            cli.send("/")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /" and s.cur_col == 5
            )
            prow = cli.screen.cur_row
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /help "))
            cli.send("\x1b[B\x1b[B")
            cli.drain(0.2)
            self.assertEqual(cli.screen.row_text(prow), "fb> /")
            self.assertTrue(cli.screen.row_text(prow + 3).startswith("> /system "))

            # Ctrl-P stays on history even while the menu is visible.
            cli.send("\x10")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /lo" and s.cur_col == 7,
                timeout=5.0,
            )
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load "))

            cli.send("\x10")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /stats on" and s.cur_col == 13,
                timeout=5.0,
            )
            self.assertEqual(
                [ln for ln in cli.screen.lines()[prow + 1:] if ln], []
            )

            # Ctrl-N moves forward through history and restores the menu.
            cli.send("\x0e")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /lo" and s.cur_col == 7,
                timeout=5.0,
            )
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load "))
            cli.send("\x0e")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb>" and s.cur_col == 4,
                timeout=5.0,
            )
            self.assertEqual(
                [ln for ln in cli.screen.lines()[prow + 1:] if ln], []
            )
            self.assertEqual(menu_lines_in(cli.screen.scrollback), [])

            cli.send("/quit\r")
            cli.wait_for_screen(
                lambda s: any("unloaded" in ln for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_05_escape_dismisses_and_permits_submission(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            self._prompt(cli)
            cli.send("/lo")
            cli.wait_for_screen(
                lambda s: s.row_text(s.cur_row) == "fb> /lo" and s.cur_col == 7
            )
            prow = cli.screen.cur_row
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /load "))

            cli.send("\x1b")
            cli.drain(0.15)
            self.assertEqual(cli.screen.row_text(prow), "fb> /lo")
            self.assertEqual(cli.screen.cursor, (prow, 7))
            self.assertEqual([ln for ln in cli.screen.lines()[prow + 1:] if ln], [])

            cli.send("\r")
            cli.wait_for_screen(
                lambda s: any("unknown command: /lo" in ln for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(menu_lines_in(cli.screen.scrollback), [])

            cli.send("/quit\r")
            cli.wait_for_screen(
                lambda s: any("unloaded" in ln for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_06_theme_and_rendering_unchanged(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            prow = self._prompt(cli)
            self.assertEqual(cli.screen.grid[prow][0].style.fg, "38;5;43")
            cli.send("/")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /" and s.cur_col == 5
            )
            self.assertTrue(cli.screen.row_has_bg(prow + 1))
            self.assertEqual(sum(1 for ln in cli.screen.lines() if ln.startswith("> ")), 1)

            cli.send("\x15")
            cli.send("/quit\r")
            cli.wait_for_screen(
                lambda s: any("unloaded" in ln for ln in s.lines()),
                timeout=10.0,
            )
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_07_noninteractive_input_remains_plain(self):
        rc, out = run_cli("/stats on\n/stats\n/quit\n", timeout=60)
        self.assertEqual(rc, 0, out)
        self.assertIn("stats: on", out)
        self.assertNotIn("\x1b[", out)


if __name__ == "__main__":
    unittest.main()
