#!/usr/bin/env python3
"""FORTHBrain 010B.4 — Launcher lifecycle, single-flight queuing, portable startup,
ordinary HTTP clients (requests, httpx, curl), and parameter compatibility matrix."""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import unittest
from pathlib import Path

import httpx
import requests

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = str(ROOT / "tools" / "server" / "run-server.sh")

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launcher_env(*, xdg_cache_home: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["TERM"] = "dumb"
    if xdg_cache_home is not None:
        env["XDG_CACHE_HOME"] = xdg_cache_home
    else:
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-010b")
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env.pop("FORTHBRAIN_CHAT_SERIALIZER", None)
    return env


def _wait_banner(proc: subprocess.Popen, timeout_s: float = 45.0) -> str:
    lines: list[str] = []
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(
                f"Launcher exited early rc={proc.returncode}\nSTDOUT:\n{''.join(lines)}{out}\nSTDERR:\n{err}"
            )
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            if "stop with SIGINT or SIGTERM" in line:
                return "".join(lines)
        else:
            time.sleep(0.04)
    raise TimeoutError("Timed out waiting for server banner")


def _close_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
    for s in (proc.stdout, proc.stderr, proc.stdin):
        if s is not None:
            try:
                s.close()
            except OSError:
                pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


class TestServerClient010B4(unittest.TestCase):
    lifecycle_ev: dict = {}
    client_ev: dict = {}

    @classmethod
    def tearDownClass(cls):
        ev_dir = os.environ.get("FORTHBRAIN_010B4_EVIDENCE_DIR")
        if not ev_dir:
            return
        d = Path(ev_dir)
        d.mkdir(parents=True, exist_ok=True)
        if cls.lifecycle_ev:
            (d / "process-lifecycle-validation.json").write_text(
                json.dumps(cls.lifecycle_ev, indent=2) + "\n"
            )
        if cls.client_ev:
            (d / "client-protocol-unit-results.json").write_text(
                json.dumps(cls.client_ev, indent=2) + "\n"
            )

    def setUp(self):
        self.pid_dir = bench_pids.pid_dir_for("010b4", ROOT)
        self.tracker = bench_pids.OwnedProcessTracker(self.pid_dir, task="test_server_client_010b4")
        self.tracker.record_own()

    def tearDown(self):
        self.tracker.cleanup_owned(kill=True)
        self.tracker.remove_own()

    def _start_launcher(
        self,
        args: list[str],
        *,
        xdg_cache_home: str | None = None,
    ) -> tuple[subprocess.Popen, int, str]:
        port = _pick_port()
        cmd = [LAUNCHER, "--port", str(port)] + args
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=_launcher_env(xdg_cache_home=xdg_cache_home),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.tracker.record_child(proc.pid, task="launcher-server")
        banner = _wait_banner(proc)
        return proc, port, banner

    def test_launcher_cold_warm_and_sigint_sigterm_lifecycle(self):
        rel_cache = "build/tmp/010b4/rel-cache-launcher"
        abs_cache = ROOT / rel_cache
        if abs_cache.exists():
            shutil.rmtree(abs_cache)
        try:
            # Cold relative cache + SIGINT clean exit
            p1, port1, banner1 = self._start_launcher(
                ["--model", "smollm2", "--context", "256", "--temperature", "0", "--max-tokens", "8"],
                xdg_cache_home=rel_cache,
            )
            try:
                r1 = requests.get(f"http://127.0.0.1:{port1}/health", timeout=10.0)
                self.assertEqual(r1.status_code, 200)
                h1 = r1.json()
                self.assertEqual(h1["status"], "ok")
                p1.send_signal(signal.SIGINT)
                out1, err1 = p1.communicate(timeout=15.0)
                self.assertEqual(p1.returncode, 0, f"SIGINT rc={p1.returncode}\n{out1}\n{err1}")
                self.assertIn("server shutdown complete", out1)
            finally:
                _close_proc(p1)

            # Warm relative cache + SIGTERM clean exit
            p2, port2, _ = self._start_launcher(
                ["--model", "smollm2", "--context", "256", "--temperature", "0", "--max-tokens", "8"],
                xdg_cache_home=rel_cache,
            )
            try:
                r2 = requests.get(f"http://127.0.0.1:{port2}/health", timeout=10.0)
                self.assertEqual(r2.status_code, 200)
                p2.send_signal(signal.SIGTERM)
                out2, err2 = p2.communicate(timeout=15.0)
                self.assertEqual(p2.returncode, 0, f"SIGTERM rc={p2.returncode}\n{out2}\n{err2}")
                self.assertIn("server shutdown complete", out2)
            finally:
                _close_proc(p2)

            self.assertTrue(bench_pids.verify_no_owned(self.pid_dir))
            type(self).lifecycle_ev = {
                "launcher": "tools/server/run-server.sh",
                "relative_cache": rel_cache,
                "cold_sigint_rc": 0,
                "cold_shutdown_complete": "server shutdown complete" in out1,
                "warm_sigterm_rc": 0,
                "warm_shutdown_complete": "server shutdown complete" in out2,
                "banner_first_line": banner1.splitlines()[0] if banner1 else "",
            }
        finally:
            if abs_cache.exists():
                shutil.rmtree(abs_cache)

    def test_portable_backend_startup_and_inference(self):
        proc, port, _ = self._start_launcher([
            "--model", "smollm2", "--backend", "portable", "--context", "256", "--temperature", "0", "--max-tokens", "8"
        ])
        try:
            h = requests.get(f"http://127.0.0.1:{port}/health", timeout=10.0).json()
            self.assertEqual(h["model"]["execution"], "portable")
            r = requests.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={"model": "smollm2", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 6, "temperature": 0},
                timeout=30.0,
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(len(body["choices"][0]["message"]["content"]) > 0)
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0)
            self.assertIn("server shutdown complete", out)
            type(self).client_ev["portable_smollm2"] = {
                "execution": h["model"]["execution"],
                "status": r.status_code,
                "reply": body["choices"][0]["message"]["content"],
            }
        finally:
            _close_proc(proc)

    def test_single_flight_queued_second_request(self):
        proc, port, _ = self._start_launcher([
            "--model", "qwen35-0.8b", "--workers", "8", "--batch", "8",
            "--context", "512", "--temperature", "0", "--max-tokens", "24",
            "--thinking", "off", "--preserve", "on", "--chat-serializer", "qwen38-27b",
        ])
        try:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            p_long = {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "Count 1 to 20 separated by spaces."}], "max_tokens": 20, "temperature": 0}
            p_short = {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "Say only OK."}], "max_tokens": 4, "temperature": 0}

            def _do_post(payload, delay=0.0):
                if delay:
                    time.sleep(delay)
                return requests.post(url, json=payload, timeout=60.0)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_do_post, p_long, 0.0)
                f2 = pool.submit(_do_post, p_short, 0.08)
                r1 = f1.result(timeout=60.0)
                r2 = f2.result(timeout=60.0)

            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            j1, j2 = r1.json(), r2.json()
            self.assertIn("1", j1["choices"][0]["message"]["content"])
            self.assertIn("OK", j2["choices"][0]["message"]["content"].upper())
            proc.send_signal(signal.SIGTERM)
            proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0)
            type(self).client_ev["single_flight_queue"] = {
                "first_status": r1.status_code,
                "second_status": r2.status_code,
                "first_completion_tokens": j1["usage"]["completion_tokens"],
                "second_reply": j2["choices"][0]["message"]["content"],
            }
        finally:
            _close_proc(proc)

    def test_ordinary_http_clients_and_parameter_matrix(self):
        proc, port, _ = self._start_launcher([
            "--model", "qwen35-0.8b", "--workers", "8", "--batch", "8",
            "--context", "512", "--temperature", "0", "--max-tokens", "16",
            "--thinking", "off", "--preserve", "on", "--chat-serializer", "qwen38-27b",
        ])
        try:
            base = f"http://127.0.0.1:{port}/v1"
            auth_hdr = {"Authorization": "Bearer unused-local-key"}

            # 1) requests client: /v1/models & non-streaming with SillyTavern neutral fields
            m_resp = requests.get(f"{base}/models", headers=auth_hdr, timeout=10.0)
            self.assertEqual(m_resp.status_code, 200)
            self.assertEqual(m_resp.json()["data"][0]["id"], "qwen35-0.8b")

            r_ns = requests.post(
                f"{base}/chat/completions",
                headers=auth_hdr,
                json={
                    "model": "qwen35-0.8b",
                    "messages": [{"role": "user", "content": "Say only READY."}],
                    "temperature": 0,
                    "top_k": 40,
                    "top_p": 0.95,
                    "seed": 42,
                    "presence_penalty": 0,
                    "frequency_penalty": 0,
                    "min_p": 0,
                    "repeat_penalty": 1.0,
                    "repetition_penalty": 1.0,
                    "max_tokens": 8,
                },
                timeout=30.0,
            )
            self.assertEqual(r_ns.status_code, 200)
            j_ns = r_ns.json()
            self.assertEqual(j_ns["object"], "chat.completion")
            self.assertIn("READY", j_ns["choices"][0]["message"]["content"].upper())

            # 2) httpx client: streaming SSE + usage (without inspecting x_fb)
            chunks_text = []
            finish = None
            usage = None
            with httpx.Client(timeout=30.0) as hclient:
                with hclient.stream(
                    "POST",
                    f"{base}/chat/completions",
                    headers=auth_hdr,
                    json={
                        "model": "qwen35-0.8b",
                        "messages": [{"role": "user", "content": "What is 6 multiplied by 7? Reply with just the number."}],
                        "temperature": 0,
                        "max_tokens": 12,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ) as sresp:
                    self.assertEqual(sresp.status_code, 200)
                    for ln in sresp.iter_lines():
                        if not ln or not ln.startswith("data: "):
                            continue
                        payload = ln[6:]
                        if payload == "[DONE]":
                            break
                        ev = json.loads(payload)
                        if ev.get("choices"):
                            c0 = ev["choices"][0]
                            d = c0.get("delta", {})
                            if "content" in d:
                                chunks_text.append(d["content"])
                            if c0.get("finish_reason") is not None:
                                finish = c0["finish_reason"]
                        if "usage" in ev:
                            usage = ev["usage"]
            self.assertIn("42", "".join(chunks_text))
            self.assertEqual(finish, "stop")
            self.assertIsNotNone(usage)

            # 3) curl subprocess client: /v1/chat/completions
            cproc = subprocess.run(
                [
                    "curl", "-sS", "-X", "POST", f"{base}/chat/completions",
                    "-H", "Content-Type: application/json",
                    "-d", json.dumps({"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "Say HI."}], "max_tokens": 4, "temperature": 0}),
                ],
                cwd=ROOT, text=True, capture_output=True, timeout=20.0,
            )
            self.assertEqual(cproc.returncode, 0, cproc.stderr)
            cj = json.loads(cproc.stdout)
            self.assertEqual(cj["object"], "chat.completion")

            # 4) Explicit rejection checks for unsupported non-neutral params
            reject_cases = [
                ("repetition_penalty_1.15", {"repetition_penalty": 1.15}),
                ("repeat_penalty_1.1", {"repeat_penalty": 1.1}),
                ("presence_penalty_0.5", {"presence_penalty": 0.5}),
                ("frequency_penalty_0.5", {"frequency_penalty": 0.5}),
                ("min_p_0.1", {"min_p": 0.1}),
                ("logit_bias", {"logit_bias": {"10": 1}}),
                ("tools", {"tools": []}),
                ("logprobs", {"logprobs": True}),
                ("response_format_json", {"response_format": {"type": "json_object"}}),
            ]
            reject_results = {}
            for name, override in reject_cases:
                bad = {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}
                bad.update(override)
                br = requests.post(f"{base}/chat/completions", json=bad, timeout=15.0)
                self.assertEqual(br.status_code, 400, f"{name}: got {br.status_code} {br.text}")
                err_obj = br.json()["error"]
                self.assertEqual(err_obj["code"], "feature_not_supported")
                reject_results[name] = {"status": br.status_code, "code": err_obj["code"], "message": err_obj["message"]}

            proc.send_signal(signal.SIGTERM)
            proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0)
            type(self).client_ev["http_clients"] = {
                "requests_non_stream_reply": j_ns["choices"][0]["message"]["content"],
                "httpx_stream_reply": "".join(chunks_text),
                "httpx_stream_usage": usage,
                "curl_reply": cj["choices"][0]["message"]["content"],
                "rejections": reject_results,
            }
        finally:
            _close_proc(proc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
