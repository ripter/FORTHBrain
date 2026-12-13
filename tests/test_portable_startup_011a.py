"""011A — Durable tests for no-native-build portable startup and engine-only build (RB-1, RB-5)."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import requests

from tests import fb_config

ROOT = fb_config.ROOT
GFORTH_FAST = fb_config.resolve_gforth(fast=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_no_native_tree(tmp_root: Path, smollm2: Path) -> tuple[Path, Path]:
    """Create an isolated repo tree with NO build/*.dylib and a cold libcc cache."""
    iso = tmp_root / "repo"
    iso.mkdir(parents=True, exist_ok=True)
    for rel_dir in ("src", "architectures", "backends", "chat", "tools"):
        shutil.copytree(ROOT / rel_dir, iso / rel_dir)
    for rel_file in ("forthbrain.fs", "cli.fs", "server.fs"):
        shutil.copy2(ROOT / rel_file, iso / rel_file)
    (iso / "build" / "models").mkdir(parents=True)
    os.symlink(smollm2, iso / "build" / "models" / smollm2.name)
    cache = tmp_root / "cold-cache"
    cache.mkdir(parents=True, exist_ok=True)
    return iso, cache


def _base_env(cache: Path, *, libdir: Path | None = None, portable_core: bool = False) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", str(cache)),
        "TERM": "dumb",
        "OPENBLAS_NUM_THREADS": "1",
        "XDG_CACHE_HOME": str(cache),
    }
    if libdir is not None:
        env["FORTHBRAIN_LIBDIR"] = str(libdir)
    if portable_core:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    return env


class TestPortableStartup011A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smollm2 = fb_config.require_smollm2()

    def test_01_cli_auto_startup_without_native_libs(self):
        with tempfile.TemporaryDirectory(prefix="fb-011a-cli-auto-") as td:
            iso, cache = _make_no_native_tree(Path(td), self.smollm2)
            # Even when FORTHBRAIN_LIBDIR points at an empty build/, CLI auto must fall back cleanly.
            env = _base_env(cache, libdir=iso / "build")
            script = "/load smollm2\n/temperature 0\n/max-tokens 6\nHello\n/quit\n"
            proc = subprocess.run(
                [GFORTH_FAST, "cli.fs"],
                cwd=iso, env=env, input=script, capture_output=True, text=True, timeout=180,
            )
            out = proc.stdout + proc.stderr
            self.assertEqual(proc.returncode, 0, out[-3000:])
            self.assertNotIn("libtool link failed", out)
            self.assertIn("model loaded:", out)
            self.assertIn("backend: PORTABLE / CPU", out)
            self.assertIn("optional native libraries are unavailable", out)

    def test_02_cli_explicit_portable_without_native_libs(self):
        with tempfile.TemporaryDirectory(prefix="fb-011a-cli-port-") as td:
            iso, cache = _make_no_native_tree(Path(td), self.smollm2)
            env = _base_env(cache, portable_core=True)
            script = "/portable\n/load smollm2\n/temperature 0\n/max-tokens 6\nHello\n/quit\n"
            proc = subprocess.run(
                [GFORTH_FAST, "cli.fs"],
                cwd=iso, env=env, input=script, capture_output=True, text=True, timeout=180,
            )
            out = proc.stdout + proc.stderr
            self.assertEqual(proc.returncode, 0, out[-3000:])
            self.assertIn("model loaded:", out)
            self.assertIn("backend: PORTABLE / CPU", out)

    def test_03_cli_explicit_native_without_native_libs_gives_clear_diagnostic(self):
        with tempfile.TemporaryDirectory(prefix="fb-011a-cli-natfail-") as td:
            iso, cache = _make_no_native_tree(Path(td), self.smollm2)
            env = _base_env(cache, libdir=iso / "build")
            script = "/native\n/load smollm2\n/quit\n"
            proc = subprocess.run(
                [GFORTH_FAST, "cli.fs"],
                cwd=iso, env=env, input=script, capture_output=True, text=True, timeout=120,
            )
            out = proc.stdout + proc.stderr
            self.assertEqual(proc.returncode, 0, out[-3000:])
            self.assertNotIn("libtool link failed", out)
            self.assertIn("native backend unavailable", out)

    def _run_server_smoke(self, iso: Path, env: dict[str, str], backend_arg: str) -> None:
        port = _free_port()
        cmd = [
            str(iso / "tools" / "server" / "run-server.sh"),
            "--model", "smollm2",
            "--backend", backend_arg,
            "--context", "256",
            "--max-tokens", "8",
            "--port", str(port),
        ]
        env = dict(env, FORTHBRAIN_GFORTH=GFORTH_FAST)
        proc = subprocess.Popen(
            cmd, cwd=iso, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        try:
            base = f"http://127.0.0.1:{port}"
            health = None
            deadline = time.time() + 45.0
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    r = requests.get(f"{base}/health", timeout=2)
                    if r.status_code == 200:
                        health = r.json()
                        break
                except requests.RequestException:
                    time.sleep(0.25)
            if health is None:
                proc.terminate()
                out, _ = proc.communicate(timeout=10)
                self.fail(f"server ({backend_arg}) failed to become healthy:\n{out[-3000:]}")
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["model"]["execution"], "portable")

            resp = requests.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": "smollm2",
                    "messages": [{"role": "user", "content": "Say hi."}],
                    "temperature": 0,
                    "max_tokens": 6,
                    "stream": False,
                },
                timeout=120,
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            payload = resp.json()
            self.assertTrue(payload["choices"][0]["message"]["content"])

            sresp = requests.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": "smollm2",
                    "messages": [{"role": "user", "content": "Say hi."}],
                    "temperature": 0,
                    "max_tokens": 6,
                    "stream": True,
                },
                stream=True,
                timeout=120,
            )
            self.assertEqual(sresp.status_code, 200)
            lines = [ln for ln in sresp.iter_lines(decode_unicode=True) if ln]
            self.assertTrue(any(ln == "data: [DONE]" for ln in lines), lines)

            proc.terminate()
            out, _ = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, out[-2000:])
            self.assertIn("server shutdown complete", out)
            self.assertNotIn("libtool link failed", out)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()

    def test_04_server_portable_and_auto_without_native_libs(self):
        with tempfile.TemporaryDirectory(prefix="fb-011a-srv-") as td:
            iso, cache = _make_no_native_tree(Path(td), self.smollm2)
            env = _base_env(cache)
            self._run_server_smoke(iso, env, "portable")
            self._run_server_smoke(iso, env, "auto")

    def test_05_server_native_without_native_libs_fails_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="fb-011a-srv-natfail-") as td:
            iso, cache = _make_no_native_tree(Path(td), self.smollm2)
            port = _free_port()
            env = _base_env(cache, libdir=iso / "build")
            env["FORTHBRAIN_GFORTH"] = GFORTH_FAST
            proc = subprocess.run(
                [
                    str(iso / "tools" / "server" / "run-server.sh"),
                    "--model", "smollm2",
                    "--backend", "native",
                    "--context", "256",
                    "--port", str(port),
                ],
                cwd=iso, env=env, capture_output=True, text=True, timeout=60,
            )
            out = proc.stdout + proc.stderr
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("libtool link failed", out)
            self.assertIn("native backend unavailable", out)

    def test_06_build_opt_007a_skips_missing_pinned_ggml(self):
        script = (ROOT / "bench/build-opt-007a.sh").read_text(encoding="utf-8")
        self.assertIn('if [ -f "$GGML_INC/ggml.h" ]', script)
        self.assertIn("skipping libggml_opt_driver.dylib", script)


if __name__ == "__main__":
    unittest.main()
