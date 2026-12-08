"""009I.3A interactive discovery, completion, progress and terminal tests."""
import os
import pty
import select
import subprocess
import termios
import time
import unittest

from tests.qwen35_generation_ref import GFORTH, ROOT, env, run_cli, run_fs_file

SMOLLM = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"


class PtyCli:
    def __init__(self, extra_env=None):
        os.makedirs(ROOT / "build/009i3a", exist_ok=True)
        self.master, slave = pty.openpty()
        self.slave = os.dup(slave)
        self.initial_termios = termios.tcgetattr(self.slave)
        child_env = env(extra_env)
        child_env.setdefault("GFORTHHIST", str(ROOT / "build/009i3a/pty-history"))
        self.proc = subprocess.Popen(
            [GFORTH, "cli.fs"], stdin=slave, stdout=slave, stderr=slave,
            cwd=ROOT, env=child_env, close_fds=True,
        )
        os.close(slave)
        self.buffer = b""

    def send(self, text):
        os.write(self.master, text.encode())

    def _read(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            ready, _, _ = select.select([self.master], [], [], 0.05)
            if not ready:
                continue
            try:
                chunk = os.read(self.master, 65536)
            except OSError:
                break
            if not chunk:
                break
            self.buffer += chunk

    def read_for(self, seconds):
        self._read(seconds)
        text = self.buffer.decode("utf-8", "replace")
        self.buffer = b""
        return text

    def read_until(self, marker, timeout=30):
        end = time.time() + timeout
        while marker not in self.buffer.decode("utf-8", "replace"):
            if time.time() >= end:
                text = self.buffer.decode("utf-8", "replace")
                self.buffer = b""
                raise AssertionError(f"timeout waiting for {marker!r}: {text[-4000:]}")
            self._read(0.1)
        text = self.buffer.decode("utf-8", "replace")
        self.buffer = b""
        return text

    def wait(self, timeout=10):
        return self.proc.wait(timeout=timeout)

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        os.close(self.master)
        os.close(self.slave)


class TestInteractiveUx009I3a(unittest.TestCase):
    def test_registry_and_help(self):
        out = run_fs_file(ROOT / "tests/cli-registry-009i3a.fs", timeout=120)
        self.assertIn("009I3A_REGISTRY_OK", out)
        rc, cli = run_cli("/help\n/quit\n", timeout=60)
        self.assertEqual(rc, 0, cli)
        self.assertIn("/load [NAME|PATH]", cli)
        self.assertIn("Sampling", cli)
        self.assertIn("Session", cli)
        self.assertIn("/stats [on|off]", cli)
        self.assertNotIn("\x1b[", cli)
        rc, stats = run_cli("/stats off\n/stats\n/quit\n", timeout=60)
        self.assertEqual(rc, 0, stats)
        self.assertGreaterEqual(stats.count("stats: off"), 2)

    @unittest.skipUnless(SMOLLM.is_file(), "SmolLM2 reference Brain required")
    def test_engine_progress_and_timings(self):
        out = run_fs_file(ROOT / "tests/progress-009i3a.fs", timeout=180)
        self.assertIn("009I3A_PROGRESS_OK", out)

    def test_pty_discovery_completion_escape_history_and_selection(self):
        cli = PtyCli()
        try:
            cli.read_until("fb> ", timeout=15)
            cli.send("/")
            menu = cli.read_for(0.5)
            self.assertIn("/load", menu)
            self.assertIn("/help", menu)
            self.assertIn("load a supported Brain", menu)

            cli.send("lo")
            filtered = cli.read_for(0.4)
            self.assertIn("/load-experimental-27b", filtered)
            self.assertNotIn("/help", filtered)

            cli.send("\t")
            completed = cli.read_for(0.4)
            self.assertIn("/load ", completed)
            cli.send("\x15")  # clear the completed line

            cli.send("hello\r")
            plain = cli.read_for(0.6)
            self.assertIn("load a Brain first", plain)

            cli.send("/help\r")
            help_out = cli.read_until("Session", timeout=5) + cli.read_for(0.3)
            self.assertIn("/load [NAME|PATH]", help_out)

            cli.send("\x1b[A")
            recalled = cli.read_for(0.5)
            self.assertIn("/help", recalled)
            cli.send("\x15")

            cli.send("/")
            cli.read_for(0.3)
            cli.send("\x1b[B")
            cli.read_for(0.1)
            cli.send("\x1b[B")
            cli.read_for(0.1)
            cli.send("\x1b[B")
            selected = cli.read_for(0.4)
            self.assertIn("> /thinking", selected)
            cli.send("\r")
            accepted = cli.read_for(0.6)
            self.assertNotIn("unknown command: /", accepted)
            self.assertIn("/thinking", accepted)
            self.assertIn("> on", accepted)
            cli.send("\x1b")
            cli.read_for(0.2)
            cli.send("\r")
            submitted = cli.read_for(0.6)
            self.assertIn("thinking:", submitted)

            cli.send("/quit\r")
            cli.read_until("unloaded", timeout=10)
            self.assertEqual(cli.wait(timeout=10), 0)
            restored = termios.tcgetattr(cli.slave)
            self.assertEqual(restored[3] & (termios.ICANON | termios.ECHO),
                             cli.initial_termios[3] & (termios.ICANON | termios.ECHO))
        finally:
            cli.close()

    def test_dumb_terminal_disables_interactive_menu(self):
        cli = PtyCli({"TERM": "dumb"})
        try:
            cli.read_until("fb> ", timeout=15)
            cli.send("/")
            typed = cli.read_for(0.5)
            self.assertNotIn("show every command", typed)
            self.assertNotIn("> /help", typed)
            cli.send("\x15")
            cli.send("/quit\r")
            cli.read_until("unloaded", timeout=10)
            self.assertEqual(cli.wait(timeout=10), 0)
        finally:
            cli.close()

    def test_pty_error_recovery_and_terminal_restore(self):
        cli = PtyCli()
        try:
            cli.read_until("fb> ", timeout=15)
            cli.send("/max-tokens 0\r")
            rejected = cli.read_for(0.6)
            self.assertIn("max-tokens must be > 0", rejected)
            cli.send("/help\r")
            recovered = cli.read_until("Session", timeout=5) + cli.read_for(0.2)
            self.assertIn("Sampling", recovered)
            cli.send("/quit\r")
            cli.read_until("unloaded", timeout=10)
            self.assertEqual(cli.wait(timeout=10), 0)
            restored = termios.tcgetattr(cli.slave)
            self.assertEqual(restored[3] & (termios.ICANON | termios.ECHO),
                             cli.initial_termios[3] & (termios.ICANON | termios.ECHO))
        finally:
            cli.close()

    @unittest.skipUnless(SMOLLM.is_file(), "SmolLM2 reference Brain required")
    def test_pty_argument_path_completion_and_generation_stats(self):
        cli = PtyCli({"FORTHBRAIN_STATS": "1"})
        try:
            cli.read_until("fb> ", timeout=15)
            cli.send("/load build/models/Smol")
            cli.read_for(0.4)
            cli.send("\t")
            completed = cli.read_for(0.4)
            self.assertIn("SmolLM2-135M-Instruct-Q4_0.gguf", completed)
            cli.send("\r")
            loaded = cli.read_until("model loaded", timeout=60) + cli.read_for(0.5)
            self.assertIn("model loaded", loaded)
            if "fb> " not in loaded:
                cli.read_until("fb> ", timeout=10)

            cli.send("/max-tokens 2\r")
            cli.read_for(0.3)
            cli.send("/temperature 0\r")
            cli.read_for(0.3)
            cli.send("/stats on\r")
            cli.read_for(0.3)
            cli.send("Hi\r")
            generated = cli.read_until("stats:", timeout=60) + cli.read_for(0.3)
            self.assertIn("prefill [", generated)
            self.assertIn("prompt_tokens=", generated)
            self.assertIn("ttft=", generated)
            self.assertIn("decode_rate=", generated)
            self.assertIn("engine_total=", generated)

            cli.send("/quit\r")
            cli.read_until("unloaded", timeout=10)
            self.assertEqual(cli.wait(timeout=10), 0)
        finally:
            cli.close()

    @unittest.skipUnless(SMOLLM.is_file(), "SmolLM2 reference Brain required")
    def test_noninteractive_output_stays_plain_with_optional_stats(self):
        commands = (
            "/load smollm2\n/max-tokens 2\n/temperature 0\n/stats on\n"
            "Hi\n/quit\n"
        )
        rc, out = run_cli(commands, timeout=120)
        self.assertEqual(rc, 0, out)
        self.assertIn("stats:", out)
        self.assertIn("prompt_tokens=", out)
        self.assertIn("engine_total=", out)
        self.assertNotIn("prefill [", out)
        self.assertNotIn("\x1b[", out)


if __name__ == "__main__":
    unittest.main()
