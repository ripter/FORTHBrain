#!/usr/bin/env python3
"""FORTHBrain 009I.5C — Durable regression suite for contract-aware R002 BF16/FP16
batched GEMM integration, CLI /gemm selection, and server --gemm selection."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parent.parent
GFORTH = fb_config.resolve_gforth(fast=True)
M08B = str(fb_config.qwen08b_model())
PID_DIR = ROOT / "build/tmp/009i5c/pids"

spec = importlib.util.spec_from_file_location("bench_pids", str(ROOT / "tools/bench-pids.py"))
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = str(Path(fb_config.resolve_gforth(fast=True)).parent) + ":" + env.get("PATH", "")
    env.setdefault("FORTHBRAIN_LIBDIR", str(ROOT / "build"))
    env.setdefault("XDG_CACHE_HOME", str(ROOT / "build/tmp/009i5c/gforth-cache"))
    Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "xterm-256color"
    return fb_config.apply_model_env(env)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class BatchedGemm009I5CTests(unittest.TestCase):
    def test_01_contract_numerical_and_worker_partitions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fb_009i5c_") as td:
            rc, out = bp.run_recorded(
                [GFORTH, "tests/r002-gemm-contract-009i5c.fs"],
                env=_env(),
                cwd=ROOT,
                pid_dir=Path(td),
                timeout=120,
                task="test_01_contract",
            )
        self.assertEqual(rc, 0, out)
        self.assertIn("009I5C_CONTRACT_TEST_PASS", out)

    def test_02_model_dispatch_batch_state_and_dynamic_context(self) -> None:
        fb_config.require_qwen08b()
        with tempfile.TemporaryDirectory(prefix="fb_009i5c_") as td:
            rc, out = bp.run_recorded(
                [GFORTH, "tests/r002-gemm-state-009i5c.fs"],
                env=_env(),
                cwd=ROOT,
                pid_dir=Path(td),
                timeout=600,
                task="test_02_state",
            )
        self.assertEqual(rc, 0, out)
        self.assertIn("009I5C_STATE_TEST_PASS", out)

    def test_03_cli_gemm_selection(self) -> None:
        m08b = fb_config.require_qwen08b()
        cmds = (
            f"/load {m08b}\n"
            "/gemm\n"
            "/workers 8\n"
            "/gemm r002\n"
            "/ops\n"
            "/strict 8\n"
            "/ops\n"
            "/gemm incumbent\n"
            "/portable\n"
            "/gemm r002\n"
            "/quit\n"
        )
        res = subprocess.run(
            [GFORTH, "cli.fs"],
            input=cmds,
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = res.stdout + res.stderr
        self.assertEqual(res.returncode, 0, out)
        self.assertIn("gemm: incumbent", out)
        self.assertIn("batched GEMM kernels selected: r002 (8 workers)", out)
        self.assertIn("strict-parity kernels selected (8 workers)", out)
        self.assertIn("batched GEMM kernels selected: incumbent", out)
        self.assertIn("/gemm r002 requires native execution (/native)", out)

    def test_04_server_gemm_selection_and_nonregression(self) -> None:
        m08b = fb_config.require_qwen08b()
        rej = subprocess.run(
            [
                str(ROOT / "tools/server/run-server.sh"),
                "--model", str(m08b),
                "--backend", "portable",
                "--gemm", "r002",
                "--port", str(_free_port()),
            ],
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(rej.returncode, 0)
        self.assertIn("server: r002 gemm kernels require native execution", rej.stdout + rej.stderr)

        port = _free_port()
        with tempfile.TemporaryDirectory(prefix="fb_009i5c_") as td:
            pid_dir = Path(td)
            tracker = bp.OwnedProcessTracker(pid_dir, task="test_04_server")
            tracker.record_own()
            proc = subprocess.Popen(
                [
                    str(ROOT / "tools/server/run-server.sh"),
                    "--model", "qwen35-0.8b",
                    "--workers", "8",
                    "--batch", "8",
                    "--context", "1024",
                    "--gemm", "r002",
                    "--thinking", "off",
                    "--preserve", "on",
                    "--temperature", "0",
                    "--max-tokens", "8",
                    "--port", str(port),
                ],
                cwd=ROOT,
                env=_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            tracker.record_child(proc.pid, task="test_04_server")
            try:
                base = f"http://127.0.0.1:{port}"
                deadline = time.time() + 45.0
                health = None
                while time.time() < deadline:
                    if proc.poll() is not None:
                        break
                    try:
                        with urllib.request.urlopen(f"{base}/health", timeout=2.0) as r:
                            health = json.loads(r.read().decode())
                            if health.get("ready"):
                                break
                    except Exception:
                        time.sleep(0.25)
                self.assertIsNotNone(health)
                self.assertEqual(health["model"]["gemm"], "r002")
                self.assertEqual(health["model"]["workers"], 8)
                self.assertEqual(health["model"]["batch_size"], 8)

                req_body = json.dumps({
                    "model": "qwen35-0.8b",
                    "messages": [{"role": "user", "content": "Say OK only."}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "temperature": 0,
                    "max_tokens": 8,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=req_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                saw_done = False
                x_fb = None
                usage = None
                with urllib.request.urlopen(req, timeout=60.0) as resp:
                    self.assertEqual(resp.status, 200)
                    for raw in resp:
                        ln = raw.decode("utf-8", errors="replace").strip()
                        if not ln.startswith("data: "):
                            continue
                        payload = ln[6:]
                        if payload == "[DONE]":
                            saw_done = True
                            break
                        obj = json.loads(payload)
                        if obj.get("usage"):
                            usage = obj["usage"]
                        if obj.get("x_fb"):
                            x_fb = obj["x_fb"]
                self.assertTrue(saw_done)
                self.assertIsNotNone(usage)
                self.assertIsNotNone(x_fb)
                self.assertGreaterEqual(x_fb["batch_effective"], 2)
            finally:
                if proc.poll() is None:
                    os.kill(proc.pid, signal.SIGTERM)
                proc.communicate(timeout=15)
                tracker.cleanup_owned(kill=False)
                tracker.remove_own()
        self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
