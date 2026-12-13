#!/usr/bin/env python3
"""FORTHBrain 010B.1 — Durable HTTP transport & endpoint regression tests (SmolLM2-135M)."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parent.parent
GFORTH = fb_config.resolve_gforth(fast=False)

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_banner(proc: subprocess.Popen, timeout_s: float = 20.0) -> str:
    lines: list[str] = []
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(
                f"Server exited early rc={proc.returncode}\nSTDOUT:\n{''.join(lines)}{out}\nSTDERR:\n{err}"
            )
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            if "stop with SIGINT or SIGTERM" in line:
                return "".join(lines)
        else:
            time.sleep(0.05)
    raise TimeoutError("Timed out waiting for server banner")


def _http_json(port: int, method: str, path: str, body: bytes | None = None) -> tuple[int, dict]:
    url = f"http://127.0.0.1:{port}{path}"
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        with err:
            return err.code, json.loads(err.read().decode("utf-8"))


def _raw_http(port: int, payload: bytes, split_at: int | None = None) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=10.0) as s:
        if split_at is not None and 0 < split_at < len(payload):
            s.sendall(payload[:split_at])
            time.sleep(0.03)
            s.sendall(payload[split_at:])
        else:
            s.sendall(payload)
        chunks = []
        while True:
            data = s.recv(4096)
            if not data:
                break
            chunks.append(data)
    return b"".join(chunks).decode("utf-8", errors="replace")


def _start_smollm2(tracker: bench_pids.OwnedProcessTracker, extra_args: list[str] | None = None):
    port = _pick_port()
    env = os.environ.copy()
    env.setdefault("FORTHBRAIN_LIBDIR", "build")
    env.setdefault("XDG_CACHE_HOME", str(ROOT / "build" / "gforth-cache-010b"))
    env.setdefault("TERM", "dumb")
    cmd = [GFORTH, "server.fs", "--model", "smollm2", "--port", str(port), "--context", "256"]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
    )
    tracker.record_child(proc.pid, task="http-test-smollm2")
    banner = _wait_banner(proc)
    return proc, port, banner


def _close_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


class TestServerHttp010B1(unittest.TestCase):
    evidence: list[dict] = []

    @classmethod
    def setUpClass(cls):
        cls.evidence = []

    @classmethod
    def tearDownClass(cls):
        out_path = os.environ.get("FORTHBRAIN_ENDPOINT_EVIDENCE_OUT")
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps({
                "model": "smollm2",
                "total_checks": len(cls.evidence),
                "passed": sum(1 for e in cls.evidence if e["passed"]),
                "checks": cls.evidence,
            }, indent=2) + "\n")

    def setUp(self):
        self.pid_dir = bench_pids.pid_dir_for("010b1", ROOT)
        self.tracker = bench_pids.OwnedProcessTracker(self.pid_dir, task="test_server_http_010b1")
        self.tracker.record_own()

    def tearDown(self):
        self.tracker.cleanup_owned(kill=True)
        self.tracker.remove_own()

    def _record(self, name: str, status: int, ok: bool, detail: dict | None = None):
        type(self).evidence.append({"case": name, "status": status, "passed": ok, "detail": detail or {}})

    def test_endpoints_validation_transport_and_recovery(self):
        proc, port, banner = _start_smollm2(self.tracker)
        self.assertIn("http://127.0.0.1:", banner)
        try:
            # Repeated /health and /v1/models
            for idx in range(2):
                st, h = _http_json(port, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertEqual(h["status"], "ok")
                self.assertTrue(h["ready"])
                self.assertEqual(h["model"]["id"], "smollm2")
                self.assertEqual(h["server"]["address"], "127.0.0.1")
                self.assertEqual(h["server"]["port"], port)
                self._record(f"get_health_{idx+1}", st, True, {"model_id": h["model"]["id"]})

                st, m = _http_json(port, "GET", "/v1/models")
                self.assertEqual(st, 200)
                self.assertEqual(m["object"], "list")
                self.assertEqual(m["data"][0]["id"], "smollm2")
                self._record(f"get_models_{idx+1}", st, True, {"id": m["data"][0]["id"]})

            # 404 / 405
            st, err = _http_json(port, "GET", "/v1/does-not-exist")
            self.assertEqual(st, 404)
            self.assertEqual(err["error"]["code"], "not_found")
            self._record("unknown_path_404", st, True, err["error"])

            for method, path in [("POST", "/health"), ("POST", "/v1/models"), ("GET", "/v1/chat/completions")]:
                st, err = _http_json(port, method, path)
                self.assertEqual(st, 405)
                self.assertEqual(err["error"]["code"], "method_not_allowed")
                self._record(f"method_405_{method}_{path}", st, True)

            # Unknown model -> 404
            st, err = _http_json(port, "POST", "/v1/chat/completions", json.dumps({
                "model": "no-such-model",
                "messages": [{"role": "user", "content": "hi"}],
            }).encode())
            self.assertEqual(st, 404)
            self.assertEqual(err["error"]["code"], "model_not_found")
            self._record("unknown_model_404", st, True, err["error"])

            # Request validation cases
            bad_cases = [
                ("missing_messages", {"model": "smollm2"}),
                ("empty_messages", {"model": "smollm2", "messages": []}),
                ("invalid_role", {"model": "smollm2", "messages": [{"role": "tool", "content": "x"}]}),
                ("multimodal_content", {"model": "smollm2", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
                ("unsupported_tools", {"model": "smollm2", "messages": [{"role": "user", "content": "hi"}], "tools": []}),
                ("unsupported_logprobs", {"model": "smollm2", "messages": [{"role": "user", "content": "hi"}], "logprobs": True}),
                ("unsupported_n_2", {"model": "smollm2", "messages": [{"role": "user", "content": "hi"}], "n": 2}),
                ("unsupported_presence_penalty", {"model": "smollm2", "messages": [{"role": "user", "content": "hi"}], "presence_penalty": 0.5}),
                ("negative_temperature", {"model": "smollm2", "messages": [{"role": "user", "content": "hi"}], "temperature": -1}),
                ("zero_top_p", {"model": "smollm2", "messages": [{"role": "user", "content": "hi"}], "top_p": 0}),
                ("negative_max_tokens", {"model": "smollm2", "messages": [{"role": "user", "content": "hi"}], "max_tokens": -5}),
            ]
            for label, payload in bad_cases:
                st, err = _http_json(port, "POST", "/v1/chat/completions", json.dumps(payload).encode())
                self.assertEqual(st, 400, f"{label}: got {st} {err}")
                self.assertIn("error", err)
                self._record(label, st, True, {"code": err["error"]["code"]})

            # Malformed JSON -> 400
            st, err = _http_json(port, "POST", "/v1/chat/completions", b"{broken json")
            self.assertEqual(st, 400)
            self._record("malformed_json_400", st, True, err["error"])

            # Raw HTTP robustness
            raw_bad = _raw_http(port, b"NOT_AN_HTTP_LINE\r\n\r\n")
            self.assertIn("400 Bad Request", raw_bad)
            self._record("malformed_http_line_400", 400, True)

            raw_bad_cl = _raw_http(port, b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n")
            self.assertIn("400 Bad Request", raw_bad_cl)
            self._record("invalid_content_length_400", 400, True)

            raw_chunked = _raw_http(port, b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
            self.assertIn("501 Not Implemented", raw_chunked)
            self._record("chunked_transfer_encoding_501", 501, True)

            # Abrupt client close mid-body
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 40\r\n\r\n{\"model\":")
            time.sleep(0.05)
            self._record("abrupt_disconnect_mid_body", 0, True)

            # Split-packet valid POST after errors in SAME server process
            body_bytes = json.dumps({
                "model": "smollm2",
                "messages": [{"role": "user", "content": "Say hi."}],
                "temperature": 0,
                "max_tokens": 6,
            }).encode()
            req_bytes = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body_bytes)}\r\n\r\n"
            ).encode() + body_bytes
            raw_split = _raw_http(port, req_bytes, split_at=len(req_bytes) // 2)
            self.assertIn("HTTP/1.1 200 OK", raw_split)
            resp_doc = json.loads(raw_split.split("\r\n\r\n", 1)[1])
            self.assertGreaterEqual(resp_doc["usage"]["completion_tokens"], 2)
            self._record("split_packet_post_recovery_200", 200, True, resp_doc["usage"])

            # Clean SIGINT shutdown
            proc.send_signal(signal.SIGINT)
            out, err_s = proc.communicate(timeout=10.0)
            self.assertEqual(proc.returncode, 0, f"out={out!r} err={err_s!r}")
            self.assertIn("server shutdown complete", out)
            self._record("clean_sigint_shutdown", 0, True)
        finally:
            self.tracker.cleanup_owned(kill=True)
            _close_proc(proc)

    def test_oversized_body_limit_413(self):
        proc, port, _ = _start_smollm2(self.tracker, extra_args=["--body-limit", "256"])
        try:
            oversized = json.dumps({
                "model": "smollm2",
                "messages": [{"role": "user", "content": "A" * 300}],
            }).encode()
            for i in range(3):
                st, err = _http_json(port, "POST", "/v1/chat/completions", oversized)
                self.assertEqual(st, 413)
                self.assertIn("too large", err["error"]["message"].lower())
                self._record(f"oversized_body_limit_413_{i+1}", st, True, err["error"])

            # Server remains alive after 413
            st2, h = _http_json(port, "GET", "/health")
            self.assertEqual(st2, 200)
            self.assertEqual(h["status"], "ok")
            self._record("post_413_health_200", st2, True)

            proc.send_signal(signal.SIGINT)
            out, _ = proc.communicate(timeout=10.0)
            self.assertEqual(proc.returncode, 0)
            self.assertIn("server shutdown complete", out)
        finally:
            self.tracker.cleanup_owned(kill=True)
            _close_proc(proc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
