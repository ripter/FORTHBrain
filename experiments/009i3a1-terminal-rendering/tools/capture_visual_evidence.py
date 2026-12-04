"""Capture reproducible before/after VT100 screen states and interactive smoke session."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import pty
import select
import shutil
import struct
import subprocess
import sys
import termios
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_terminal_rendering_009i3a1 import VisualPtyCli, menu_lines_in
from tests.vt_screen import VtScreen

START_COMMIT = "c7956e14388a52c45336e18abee9b90425756a95"
OUT_DIR = ROOT / "experiments/009i3a1-terminal-rendering/screen-captures"
TMP_ROOT = Path("/private/var/folders/7q/gswjs6k54fx6y9pk9kj4vksm0000gn/T/opencode")


def capture_before_009i3a() -> str:
    tmp = TMP_ROOT / "fb-009i3a-before-capture"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            f"git archive {START_COMMIT} | tar -x -C {tmp}",
            cwd=ROOT, shell=True, check=True,
        )
        os.symlink(ROOT / "build", tmp / "build")

        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        child_env = dict(
            os.environ,
            XDG_CACHE_HOME=str(ROOT / "build/gforth-cache-009"),
            FORTHBRAIN_LIBDIR=str(ROOT / "build"),
            GFORTHHIST=str(tmp / "pty-hist"),
            TERM="xterm-256color",
        )
        child_env.pop("NO_COLOR", None)
        child_env.pop("FORTHBRAIN_PORTABLE_CORE", None)

        proc = subprocess.Popen(
            ["gforth", "cli.fs"],
            stdin=slave, stdout=slave, stderr=slave,
            cwd=tmp, env=child_env, close_fds=True,
        )
        os.close(slave)
        vt = VtScreen(rows=24, cols=80)

        def drain(sec: float) -> None:
            end = time.time() + sec
            while time.time() < end:
                if select.select([master], [], [], 0.02)[0]:
                    try:
                        chunk = os.read(master, 65536)
                        if not chunk:
                            break
                        vt.feed_bytes(chunk)
                    except OSError:
                        break

        drain(0.8)
        os.write(master, b"/help\r")
        drain(0.6)
        sb_before = len(vt.scrollback)

        sections = [
            "009I.3A (commit c7956e1) — BEFORE FIX",
            "Scenario: 24x80 terminal with prompt at row 23 (after `/help`), typing `/` -> `l` -> `o` -> `a` -> `d`.",
            "",
        ]
        for label, ch in [("/", "/"), ("/l", "l"), ("/lo", "o"), ("/loa", "a"), ("/load", "d")]:
            os.write(master, ch.encode())
            drain(0.16)
            sections.append(vt.snapshot(f"BEFORE {label}"))
            sections.append("")

        new_sb = vt.scrollback[sb_before:]
        sections.append(f"Scrollback lines added while typing /load: {len(new_sb)}")
        sections.append(f"Menu lines leaked into scrollback: {len(menu_lines_in(new_sb))}")

        os.write(master, b"\x15/quit\r")
        drain(0.3)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master)
        return "\n".join(sections) + "\n"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def capture_after_009i3a1() -> str:
    cli = VisualPtyCli(rows=24, cols=80)
    try:
        cli.wait_for_prompt()
        sections = [
            "009I.3A.1 — AFTER FIX",
            "Part 1: Startup banner & identity (24x80)",
            cli.screen.snapshot("AFTER startup"),
            "",
        ]
        cli.run_cmd("/help")
        sb_before = len(cli.screen.scrollback)
        sections.append("Part 2: Same bottom-row scenario (after `/help`), typing `/` -> `l` -> `o` -> `a` -> `d`")
        sections.append("")

        for label, ch in [("/", "/"), ("/l", "l"), ("/lo", "o"), ("/loa", "a"), ("/load", "d")]:
            cli.send(ch)
            cli.wait_for_screen(lambda s, lb=label: s.row_text(s.cur_row) == f"fb> {lb}", settle=0.08)
            sections.append(cli.screen.snapshot(f"AFTER {label}"))
            sections.append("")

        # Selection Down
        cli.send("\x1b[B")
        cli.drain(0.12)
        sections.append(cli.screen.snapshot("AFTER Down arrow (selection moves in place)"))
        sections.append("")

        # Up + Tab completion
        cli.send("\x1b[A\t")
        cli.wait_for_screen(lambda s: s.row_text(s.cur_row) == "fb> /load" and s.cur_col == 10, settle=0.08)
        sections.append(cli.screen.snapshot("AFTER Up + Tab completion (`/load `)"))
        sections.append("")

        # Backspace back to `/` and Escape dismissal
        for _ in range(5):
            cli.send("\x7f")
        cli.wait_for_screen(lambda s: s.row_text(s.cur_row) == "fb> /", settle=0.08)
        sections.append(cli.screen.snapshot("AFTER Backspace x5 back to `/`"))
        sections.append("")

        cli.send("\x1b")
        cli.drain(0.12)
        sections.append(cli.screen.snapshot("AFTER Escape dismissal"))
        sections.append("")

        new_sb = cli.screen.scrollback[sb_before:]
        sections.append(f"Scrollback lines added across entire sequence: {len(new_sb)} (initial 9-row viewport room shift only)")
        sections.append(f"Menu lines leaked into scrollback: {len(menu_lines_in(new_sb))}")

        cli.send("\x15/quit\r")
        cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
        cli.proc.wait(timeout=10)
        return "\n".join(sections) + "\n"
    finally:
        cli.close()


def capture_interactive_smoke() -> tuple[str, bytes]:
    cli = VisualPtyCli(rows=24, cols=80, extra_env={"FORTHBRAIN_STATS": "1"})
    try:
        prow = cli.wait_for_prompt()
        frames = [cli.screen.snapshot("1. Startup identity")]

        # Interactive slash completion to load smollm2
        for ch in "/lo":
            cli.send(ch)
            cli.drain(0.06)
        frames.append(cli.screen.snapshot("2. Filtered `/lo` popup"))

        cli.send("\t")
        cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /load" and s.cur_col == 10)
        cli.send("\t")
        cli.wait_for_screen(lambda s: s.row_text(prow + 1).startswith("> smollm2"))
        frames.append(cli.screen.snapshot("3. Argument completion popup for `/load `"))

        cli.send("\t")
        cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /load smollm2")
        cli.send("\r")
        cli.wait_for_screen(
            lambda s: s.row_text(s.cur_row) == "fb>"
            and any("model loaded: build/models/SmolLM2" in ln for ln in (s.scrollback + s.lines())),
            timeout=60,
        )
        frames.append(cli.screen.snapshot("4. Brain loaded with single-line finalized progress"))

        cli.run_cmd("/max-tokens 12")
        cli.run_cmd("/temperature 0")
        cli.run_cmd("What is 2 + 2? Answer in one short sentence.", timeout=60)
        frames.append(cli.screen.snapshot("5. Chat turn 1 with in-place prefill progress & muted stats"))

        cli.run_cmd("And multiply that result by 3.", timeout=60)
        frames.append(cli.screen.snapshot("6. Chat turn 2 (multi-turn context preserved)"))

        # Live Forth REPL round-trip
        cli.send("/forth\r")
        cli.wait_for_screen(lambda s: any("forth>" in ln for ln in s.lines()))
        cli.send("max-tokens .\r")
        cli.wait_for_screen(lambda s: any("12  ok" in ln for ln in s.lines()))
        cli.send("chat-resume\r")
        cli.wait_for_prompt()
        frames.append(cli.screen.snapshot("7. Returned from `/forth` REPL"))

        # Resize to narrow 18x46 and open `/` menu
        cli.resize(18, 46)
        cli.send("/lo")
        cli.wait_for_screen(lambda s: s.row_text(s.cur_row) == "fb> /lo", settle=0.08)
        frames.append(cli.screen.snapshot("8. Live resized narrow 18x46 viewport with `/lo` menu"))

        cli.send("\x15/quit\r")
        cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()))
        rc = cli.proc.wait(timeout=10)
        frames.append(cli.screen.snapshot(f"9. Clean shutdown (exit code={rc})"))
        frames.append(f"\nMenu lines leaked into scrollback across full session: {len(menu_lines_in(cli.screen.scrollback))}")
        return "\n\n".join(frames) + "\n", bytes(cli.raw_bytes)
    finally:
        cli.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    before_txt = capture_before_009i3a()
    (OUT_DIR / "before-009i3a-load-sequence.txt").write_text(before_txt)

    after_txt = capture_after_009i3a1()
    (OUT_DIR / "after-009i3a1-load-sequence.txt").write_text(after_txt)

    smoke_txt, smoke_raw = capture_interactive_smoke()
    (OUT_DIR / "interactive-smoke-session.txt").write_text(smoke_txt)
    (OUT_DIR / "interactive-smoke-raw.txt").write_bytes(smoke_raw)
    print("Captured visual evidence into", OUT_DIR)


if __name__ == "__main__":
    main()
