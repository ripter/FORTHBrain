#!/usr/bin/env python3
"""FORTHBrain 009I.6 — Native Elementwise, Normalization & Guard Validation Suite."""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


import requests

ROOT = Path(__file__).resolve().parent.parent
GFORTH = fb_config.resolve_gforth(fast=True)
LAUNCHER = str(ROOT / "tools" / "server" / "run-server.sh")
CLI_SH = str(ROOT / "tools" / "cli" / "run-cli.sh")
QWEN08B = str(fb_config.qwen08b_model())

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["TERM"] = "xterm-256color"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = env.get("XDG_CACHE_HOME", str(ROOT / "build" / "tmp" / "009i6" / "gforth-cache"))
    env["OPENBLAS_NUM_THREADS"] = "1"
    if extra:
        env.update(extra)
    return fb_config.apply_model_env(env)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_banner(proc: subprocess.Popen, timeout_s: float = 60.0) -> str:
    lines: list[str] = []
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"Server exited early rc={proc.returncode}\n{''.join(lines)}{out}\n{err}")
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            if "stop with SIGINT or SIGTERM" in line:
                return "".join(lines)
        else:
            time.sleep(0.05)
    raise TimeoutError("Timed out waiting for server banner")


class TestNativeElementwise009i6(unittest.TestCase):
    def setUp(self):
        self._tmp_pid_dir = Path(tempfile.mkdtemp(prefix="fb009i6-test-pids-"))
        self.tracker = bench_pids.OwnedProcessTracker(self._tmp_pid_dir)

    def tearDown(self):
        self.tracker.cleanup_owned(kill=True)
        self.assertTrue(self.tracker.verify_none_running())
        for p in self._tmp_pid_dir.glob("*"):
            p.unlink(missing_ok=True)
        self._tmp_pid_dir.rmdir()

    def test_01_gemm_validation_guard_negative_self_tests(self):
        probe = ROOT / "experiments" / "009i6-native-elementwise" / "probes" / "009i6-gemm-validation-probe.fs"
        self.assertTrue(probe.exists(), f"Missing {probe}")
        for mode in range(1, 8):
            res = subprocess.run(
                [GFORTH, str(probe)],
                cwd=ROOT,
                env=_env({"TEST_INJECT": str(mode)}),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertNotEqual(res.returncode, 0, f"TEST_INJECT={mode} must fail: {res.stdout}")
            self.assertIn("status=FAIL", res.stdout)

    def test_02_elem_contract_and_negative_guard_self_tests(self):
        res = subprocess.run(
            [GFORTH, str(ROOT / "tests" / "elem-contract-009i6.fs")],
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("ELEM_CONTRACT_009I6_PASS", res.stdout)

        for mode in range(1, 8):
            neg = subprocess.run(
                [GFORTH, str(ROOT / "tests" / "elem-contract-009i6.fs")],
                cwd=ROOT,
                env=_env({"TEST_INJECT": str(mode)}),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertNotEqual(neg.returncode, 0, f"elem TEST_INJECT={mode} must fail: {neg.stdout}")
            self.assertIn("ELEM_CONTRACT_009I6_FAIL", neg.stdout)

    def test_03_qwen35_production_dispatch_state_and_dynamic_context(self):
        if not Path(QWEN08B).exists():
            self.skipTest(f"Missing {QWEN08B}")
        res = subprocess.run(
            [GFORTH, str(ROOT / "tests" / "elem-state-009i6.fs")],
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=240,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("ELEM_DISPATCH", res.stdout)
        self.assertIn("ELEM_STATE_009I6_PASS", res.stdout)

    def test_04_smollm2_parity_and_state_invalidation(self):
        probe = ROOT / "experiments" / "009i6-native-elementwise" / "probes" / "009i6-smollm2-validation.fs"
        res = subprocess.run(
            [GFORTH, str(probe)],
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("SMOLLM2_DISPATCH_COUNTS", res.stdout)
        self.assertIn("009I6_SMOLLM2_VALIDATION_PASS", res.stdout)

    def test_05_cli_elem_selection_and_domain_guards(self):
        fb_config.require_qwen08b()
        cmds = "\n".join([
            "/load qwen35-0.8b",
            "/elem",
            "/elem native",
            "/info",
            "/elem incumbent",
            "/elem native",
            "/portable",
            "/elem native",
            "/native",
            "/profile reference",
            "/elem native",
            "/quit",
            "",
        ])
        res = subprocess.run(
            [GFORTH, "cli.fs"],
            cwd=ROOT,
            env=_env({"TERM": "dumb"}),
            input=cmds,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("elem: incumbent", res.stdout)
        self.assertIn("elementwise/norm kernels selected: native", res.stdout)
        self.assertIn("elementwise/norm kernels selected: incumbent", res.stdout)
        self.assertIn("/elem native requires native execution (/native)", res.stdout)
        self.assertIn("/elem native is a native configuration; /profile reference requires portable execution", res.stdout)

    def test_06_server_elem_cli_rejection_health_and_completion(self):
        fb_config.require_smollm2()
        # Unsupported domain: --backend portable --elem native must exit nonzero cleanly
        port_bad = _pick_port()
        bad = subprocess.run(
            [
                LAUNCHER,
                "--model", "smollm2",
                "--port", str(port_bad),
                "--backend", "portable",
                "--elem", "native",
            ],
            cwd=ROOT,
            env=_env({"TERM": "dumb"}),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(bad.returncode, 0, bad.stdout + bad.stderr)
        self.assertIn("server: native elementwise kernels require native execution", bad.stdout + bad.stderr)

        port = _pick_port()
        proc = subprocess.Popen(
            [
                LAUNCHER,
                "--model", "smollm2",
                "--port", str(port),
                "--workers", "4",
                "--batch", "4",
                "--context", "256",
                "--temperature", "0",
                "--max-tokens", "8",
                "--elem", "native",
            ],
            cwd=ROOT,
            env=_env({"TERM": "dumb"}),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.tracker.record_child(proc.pid, task="009i6-test-server")
        try:
            banner = _wait_banner(proc)
            self.assertIn("native", banner)
            health = requests.get(f"http://127.0.0.1:{port}/health", timeout=10.0).json()
            self.assertEqual(health["model"]["elem"], "native")
            resp = requests.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": "smollm2",
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "temperature": 0,
                    "max_tokens": 8,
                },
                timeout=30.0,
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            data = resp.json()
            self.assertTrue(data["choices"][0]["message"]["content"])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            for s in (proc.stdout, proc.stderr, proc.stdin):
                if s is not None:
                    s.close()


if __name__ == "__main__":
    unittest.main()
