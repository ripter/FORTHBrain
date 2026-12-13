#!/usr/bin/env python3
"""FORTHBrain 010B.3 — Stateless request semantics, exact-prefix neural state reuse,
conversation isolation, sampling isolation, capacity boundaries, cold/warm relative cache,
and complete-logit FP32 numerical equivalence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import threading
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
QWEN08B_PATH = str(fb_config.qwen08b_model())

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server_env(
    *,
    xdg_cache_home: str | None = None,
    chat_serializer: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["FORTHBRAIN_LIBDIR"] = "build"
    env["XDG_CACHE_HOME"] = (
        xdg_cache_home if xdg_cache_home is not None else str(ROOT / "build" / "gforth-cache-010b")
    )
    env["TERM"] = "dumb"
    if chat_serializer is not None:
        env["FORTHBRAIN_CHAT_SERIALIZER"] = chat_serializer
    else:
        env.pop("FORTHBRAIN_CHAT_SERIALIZER", None)
    return fb_config.apply_model_env(env)


def _wait_banner(proc: subprocess.Popen, timeout_s: float = 45.0) -> str:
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


def _http_json(port: int, method: str, path: str, body: dict | bytes | None = None) -> tuple[int, str, dict]:
    url = f"http://127.0.0.1:{port}{path}"
    raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
    headers = {"Content-Type": "application/json"} if raw is not None else {}
    req = urllib.request.Request(url, data=raw, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        with err:
            return err.code, err.headers.get("Content-Type", ""), json.loads(err.read().decode("utf-8"))


def _http_stream(port: int, payload: dict) -> dict:
    """Send streaming POST and collect SSE chunks + optional usage/x_fb chunk."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.monotonic()
    events: list[dict | str] = []
    event_times: list[float] = []
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="strict").rstrip("\r\n")
                if not s or not s.startswith("data: "):
                    continue
                t_now = time.monotonic() - t_start
                data_str = s[6:]
                events.append("[DONE]" if data_str == "[DONE]" else json.loads(data_str))
                event_times.append(t_now)
    except urllib.error.HTTPError as err:
        with err:
            return {
                "status": err.code,
                "content_type": err.headers.get("Content-Type", ""),
                "error_body": json.loads(err.read().decode("utf-8")),
            }

    content_deltas: list[str] = []
    content_times: list[float] = []
    finish_reason = None
    usage = None
    x_fb = None
    ids = set()
    models = set()
    createds = set()
    role_seen = False
    for ev, ts in zip(events, event_times):
        if ev == "[DONE]":
            continue
        assert isinstance(ev, dict)
        ids.add(ev["id"])
        models.add(ev["model"])
        createds.add(ev["created"])
        if ev["choices"]:
            ch0 = ev["choices"][0]
            delta = ch0.get("delta", {})
            if delta.get("role") == "assistant":
                role_seen = True
            if "content" in delta:
                content_deltas.append(delta["content"])
                content_times.append(ts)
            if ch0.get("finish_reason") is not None:
                finish_reason = ch0["finish_reason"]
        if "usage" in ev:
            usage = ev["usage"]
        if "x_fb" in ev:
            x_fb = ev["x_fb"]
    return {
        "status": status,
        "content_type": ctype,
        "events": events,
        "content_deltas": content_deltas,
        "text": "".join(content_deltas),
        "finish_reason": finish_reason,
        "usage": usage,
        "x_fb": x_fb,
        "role_seen": role_seen,
        "consistent_id": len(ids) == 1,
        "consistent_model": len(models) == 1,
        "consistent_created": len(createds) == 1,
        "done_last": bool(events and events[-1] == "[DONE]"),
        "t_first_content": content_times[0] if content_times else None,
        "t_done": event_times[-1] if event_times else None,
    }


def _raw_post_stream_cancel(port: int, payload: dict, min_chunks: int = 2) -> list[str]:
    """Open raw streaming request, read at least `min_chunks` SSE data lines, then drop TCP."""
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("utf-8") + body
    data_lines: list[str] = []
    with socket.create_connection(("127.0.0.1", port), timeout=30.0) as s:
        s.sendall(req)
        buf = b""
        while len(data_lines) < min_chunks:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                txt = line.decode("utf-8", errors="replace").strip()
                if txt.startswith("data: "):
                    data_lines.append(txt)
                    if len(data_lines) >= min_chunks:
                        break
    return data_lines


class TestServerReuse010B3(unittest.TestCase):
    matrix_ev: dict = {}
    isolation_ev: dict = {}
    accounting_ev: dict = {}
    sampling_ev: dict = {}
    capacity_ev: dict = {}
    numerical_ev: dict = {}

    @classmethod
    def tearDownClass(cls):
        ev_dir = os.environ.get("FORTHBRAIN_010B3_EVIDENCE_DIR")
        if not ev_dir:
            return
        d = Path(ev_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name, data in [
            ("reuse-validation-matrix.json", cls.matrix_ev),
            ("conversation-isolation-results.json", cls.isolation_ev),
            ("token-accounting-validation.json", cls.accounting_ev),
            ("sampling-isolation-results.json", cls.sampling_ev),
            ("context-capacity-validation.json", cls.capacity_ev),
            ("numerical-equivalence-results.json", cls.numerical_ev),
        ]:
            if data:
                (d / name).write_text(json.dumps(data, indent=2) + "\n")

    def setUp(self):
        self.pid_dir = bench_pids.pid_dir_for("010b3", ROOT)
        self.tracker = bench_pids.OwnedProcessTracker(self.pid_dir, task="test_server_reuse_010b3")
        self.tracker.record_own()

    def tearDown(self):
        self.tracker.cleanup_owned(kill=True)
        self.tracker.remove_own()

    def _start_server(
        self,
        model_arg: str,
        *,
        context: int = 512,
        workers: int = 8,
        batch: int = 8,
        max_tokens: int = 16,
        extra_args: list[str] | None = None,
        xdg_cache_home: str | None = None,
        chat_serializer: str | None = None,
    ) -> tuple[subprocess.Popen, int, str]:
        port = _pick_port()
        cmd = [
            GFORTH,
            "server.fs",
            "--model",
            model_arg,
            "--port",
            str(port),
            "--context",
            str(context),
            "--workers",
            str(workers),
            "--batch",
            str(batch),
            "--temperature",
            "0",
            "--max-tokens",
            str(max_tokens),
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=_server_env(xdg_cache_home=xdg_cache_home, chat_serializer=chat_serializer),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.tracker.record_child(proc.pid, task=f"server-{model_arg}")
        banner = _wait_banner(proc)
        return proc, port, banner

    def _stop_server_sigterm(self, proc: subprocess.Popen) -> str:
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=15.0)
        self.assertEqual(proc.returncode, 0, f"SIGTERM exit failed rc={proc.returncode}\nOUT:\n{out}\nERR:\n{err}")
        self.assertIn("server shutdown complete", out)
        return out

    def _assert_accounting_invariants(self, resp_usage: dict, resp_xfb: dict, expect_replayed: bool | None = None) -> None:
        self.assertIn("prompt_tokens", resp_usage)
        self.assertIn("completion_tokens", resp_usage)
        self.assertIn("total_tokens", resp_usage)
        self.assertEqual(resp_usage["total_tokens"], resp_usage["prompt_tokens"] + resp_usage["completion_tokens"])
        cached = resp_usage["prompt_tokens_details"]["cached_tokens"]
        self.assertEqual(cached, resp_xfb["reused_tokens"])
        self.assertEqual(resp_xfb["reused_tokens"] + resp_xfb["new_prompt_tokens"], resp_usage["prompt_tokens"])
        if resp_xfb["replayed"]:
            self.assertEqual(resp_xfb["reused_tokens"], 0)
            self.assertEqual(resp_xfb["new_prompt_tokens"], resp_usage["prompt_tokens"])
        else:
            self.assertEqual(resp_xfb["replay_reason"], "none")
            self.assertGreater(resp_xfb["reused_tokens"], 0)
        if expect_replayed is not None:
            self.assertEqual(resp_xfb["replayed"], expect_replayed)

    def test_relative_xdg_cache_cold_and_warm_sigterm(self):
        rel_cache = "build/tmp/010b3/rel-cache-test"
        abs_cache = ROOT / rel_cache
        if abs_cache.exists():
            shutil.rmtree(abs_cache)
        try:
            # Cold relative XDG_CACHE_HOME: compiles fb-server-sig and handles SIGTERM cleanly.
            proc1, port1, _ = self._start_server(
                "smollm2", context=256, workers=1, batch=1, max_tokens=8, xdg_cache_home=rel_cache
            )
            try:
                st, _, h = _http_json(port1, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertEqual(h["status"], "ok")
                out1 = self._stop_server_sigterm(proc1)
            finally:
                _close_proc(proc1)
            so_files = list((abs_cache / "gforth").glob("*/libcc-tmp/.libs/libgffb-server-sig*.so"))
            self.assertTrue(len(so_files) >= 1, f"Missing compiled libgffb-server-sig in {abs_cache}")

            # Warm relative XDG_CACHE_HOME: reuses cached .so and handles SIGTERM cleanly.
            proc2, port2, _ = self._start_server(
                "smollm2", context=256, workers=1, batch=1, max_tokens=8, xdg_cache_home=rel_cache
            )
            try:
                st2, _, h2 = _http_json(port2, "GET", "/health")
                self.assertEqual(st2, 200)
                self.assertEqual(h2["status"], "ok")
                out2 = self._stop_server_sigterm(proc2)
            finally:
                _close_proc(proc2)

            type(self).matrix_ev["relative_xdg_cache"] = {
                "relative_env": rel_cache,
                "cold_so_count": len(so_files),
                "cold_sigterm_rc": 0,
                "cold_shutdown_marker": "server shutdown complete" in out1,
                "warm_sigterm_rc": 0,
                "warm_shutdown_marker": "server shutdown complete" in out2,
            }
        finally:
            if abs_cache.exists():
                shutil.rmtree(abs_cache)

    def test_smollm2_native_template_five_turn_reuse(self):
        proc, port, _ = self._start_server("smollm2", context=512, workers=1, batch=1, max_tokens=16)
        try:
            st, _, h = _http_json(port, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(h["model"]["chat_serializer"], "smollm2")

            turns_u = [
                "Remember the codeword AMBER. Reply only OK.",
                "What is 2 + 2? Reply with just the number.",
                "What is 3 + 3? Reply with just the number.",
                "Say yes in one word.",
                "What was the codeword? Reply with just the word.",
            ]
            msgs = [{"role": "system", "content": "Keep answers very brief."}]
            records = []
            prev_prompt_tokens = 0
            for idx, u in enumerate(turns_u, start=1):
                msgs.append({"role": "user", "content": u})
                code, _, resp = _http_json(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "smollm2", "messages": list(msgs), "temperature": 0, "max_tokens": 16},
                )
                self.assertEqual(code, 200)
                reply = resp["choices"][0]["message"]["content"]
                msgs.append({"role": "assistant", "content": reply})
                usage = resp["usage"]
                xfb = resp["x_fb"]
                self.assertGreater(usage["prompt_tokens"], prev_prompt_tokens)
                prev_prompt_tokens = usage["prompt_tokens"]
                if idx == 1:
                    self._assert_accounting_invariants(usage, xfb, expect_replayed=True)
                    self.assertEqual(xfb["replay_reason"], "empty-state")
                else:
                    self._assert_accounting_invariants(usage, xfb, expect_replayed=False)
                records.append({"turn": idx, "usage": usage, "x_fb": xfb, "reply": reply})
            type(self).matrix_ev["smollm2_native_5turn"] = records
            self._stop_server_sigterm(proc)
        finally:
            _close_proc(proc)

    def test_qwen08b_native_template_reuse_and_mismatch_semantics(self):
        fb_config.require_qwen08b()
        proc, port, _ = self._start_server("qwen35-0.8b", context=512, workers=8, batch=8, max_tokens=12)
        try:
            st, _, h = _http_json(port, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(h["model"]["chat_serializer"], "qwen35-0.8b")

            # 1) Identical repeated max_tokens=1 request reuses 100% of prompt (L == np, valid logits).
            m_rep = [{"role": "user", "content": "Say only the word OK."}]
            c1, _, r1 = _http_json(
                port, "POST", "/v1/chat/completions",
                {"model": "qwen35-0.8b", "messages": m_rep, "temperature": 0, "max_tokens": 1},
            )
            self.assertEqual(c1, 200)
            self.assertTrue(r1["x_fb"]["replayed"])
            c2, _, r2 = _http_json(
                port, "POST", "/v1/chat/completions",
                {"model": "qwen35-0.8b", "messages": m_rep, "temperature": 0, "max_tokens": 1},
            )
            self.assertEqual(c2, 200)
            self._assert_accounting_invariants(r2["usage"], r2["x_fb"], expect_replayed=False)
            self.assertEqual(r2["x_fb"]["reused_tokens"], r2["usage"]["prompt_tokens"])
            self.assertEqual(r2["x_fb"]["new_prompt_tokens"], 0)
            self.assertEqual(r2["choices"][0]["message"]["content"], r1["choices"][0]["message"]["content"])

            # 2) Assistant turn after last user (i > lastu): native template preserves <think>, so reuses!
            m_u = [{"role": "user", "content": "Say only OK."}]
            c3, _, r3 = _http_json(
                port, "POST", "/v1/chat/completions",
                {"model": "qwen35-0.8b", "messages": m_u, "temperature": 0, "max_tokens": 4},
            )
            self.assertEqual(c3, 200)
            a1 = r3["choices"][0]["message"]["content"]
            # Continue without a new user message so i > lastu holds:
            c4, _, r4 = _http_json(
                port, "POST", "/v1/chat/completions",
                {"model": "qwen35-0.8b", "messages": m_u + [{"role": "assistant", "content": a1}], "temperature": 0, "max_tokens": 2},
            )
            self.assertEqual(c4, 200)
            self._assert_accounting_invariants(r4["usage"], r4["x_fb"], expect_replayed=False)

            # 3) Ordinary Turn 2 with new user message strips <think> on prior assistant turn -> safe prefix-mismatch replay.
            c5, _, r5 = _http_json(
                port, "POST", "/v1/chat/completions",
                {
                    "model": "qwen35-0.8b",
                    "messages": [
                        {"role": "user", "content": "Remember COBALT. Reply only OK."},
                        {"role": "assistant", "content": "OK"},
                        {"role": "user", "content": "What word did I ask you to remember?"},
                    ],
                    "temperature": 0,
                    "max_tokens": 8,
                },
            )
            self.assertEqual(c5, 200)
            self._assert_accounting_invariants(r5["usage"], r5["x_fb"], expect_replayed=True)
            self.assertEqual(r5["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertIn("COBALT", r5["choices"][0]["message"]["content"].upper())

            type(self).matrix_ev["qwen08b_native_template"] = {
                "serializer": h["model"]["chat_serializer"],
                "identical_max_tokens_1_reuse": r2["x_fb"],
                "assistant_tail_no_new_user_reuse": r4["x_fb"],
                "turn2_think_strip_replay": r5["x_fb"],
                "turn2_reply": r5["choices"][0]["message"]["content"],
            }
            self._stop_server_sigterm(proc)
        finally:
            _close_proc(proc)

    def test_qwen08b_full_reuse_and_isolation_matrix(self):
        fb_config.require_qwen08b()
        proc, port, _ = self._start_server(
            "qwen35-0.8b",
            context=512,
            workers=8,
            batch=8,
            max_tokens=12,
            extra_args=["--thinking", "off", "--preserve", "on"],
            chat_serializer="qwen38-27b",
        )
        try:
            st, _, h = _http_json(port, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(h["model"]["chat_serializer"], "qwen38-27b")

            def post_ns(messages, **kwargs):
                payload = {"model": "qwen35-0.8b", "messages": messages, "temperature": 0, "max_tokens": 12}
                payload.update(kwargs)
                code, _, resp = _http_json(port, "POST", "/v1/chat/completions", payload)
                self.assertEqual(code, 200, f"Unexpected HTTP {code}: {resp}")
                return resp

            # Case A: 5-turn ordinary growing conversation
            sys_prompt = "Keep answers brief."
            turns_prompts = [
                "Remember the codeword COBALT. Reply only OK.",
                "How many bytes are in one Q8_0 block of 32 weights? Reply with just the number.",
                "What does GEMV stand for? Reply in four words.",
                "On Apple M3 Max, how many Performance CPU cores exist? Reply with just the number.",
                "What was the codeword from my first message? Reply with just the word.",
            ]
            conv_a = [{"role": "system", "content": sys_prompt}]
            case_a_turns = []
            prev_used = 0
            prev_pt = 0
            for t_idx, up in enumerate(turns_prompts, start=1):
                conv_a.append({"role": "user", "content": up})
                r = post_ns(list(conv_a))
                reply = r["choices"][0]["message"]["content"]
                conv_a.append({"role": "assistant", "content": reply})
                u = r["usage"]
                x = r["x_fb"]
                self.assertGreater(u["prompt_tokens"], prev_pt)
                if t_idx == 1:
                    self._assert_accounting_invariants(u, x, expect_replayed=True)
                    self.assertEqual(x["replay_reason"], "empty-state")
                else:
                    self._assert_accounting_invariants(u, x, expect_replayed=False)
                    self.assertEqual(x["reused_tokens"], prev_used)
                prev_pt = u["prompt_tokens"]
                prev_used = x["context_used"]
                case_a_turns.append({
                    "turn": t_idx, "reply": reply, "usage": u, "x_fb": x,
                })
            self.assertIn("COBALT", case_a_turns[-1]["reply"].upper())

            # Case B: Identical repeated deterministic request
            # B1: max_tokens=1 -> committed len == np, valid logits -> 100% reused (new=0)
            m_b1 = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Say OK."}]
            rb1_1 = post_ns(m_b1, max_tokens=1)
            rb1_2 = post_ns(m_b1, max_tokens=1)
            self._assert_accounting_invariants(rb1_2["usage"], rb1_2["x_fb"], expect_replayed=False)
            self.assertEqual(rb1_2["x_fb"]["reused_tokens"], rb1_2["usage"]["prompt_tokens"])
            self.assertEqual(rb1_2["x_fb"]["new_prompt_tokens"], 0)
            self.assertEqual(rb1_2["choices"][0]["message"]["content"], rb1_1["choices"][0]["message"]["content"])

            # B2: max_tokens=8 (>1 committed tokens) -> hlen > np -> safe prefix-mismatch replay, identical text
            m_b2 = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Count 1 2 3."}]
            rb2_1 = post_ns(m_b2, max_tokens=8)
            rb2_2 = post_ns(m_b2, max_tokens=8)
            self._assert_accounting_invariants(rb2_2["usage"], rb2_2["x_fb"], expect_replayed=True)
            self.assertEqual(rb2_2["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertEqual(rb2_2["choices"][0]["message"]["content"], rb2_1["choices"][0]["message"]["content"])

            # Case C: Edited conversation history (user edit, assistant edit, system edit)
            # Populate Conv C first (2 turns)
            m_c_u1 = {"role": "user", "content": "Remember DELTA. Reply only OK."}
            rc1 = post_ns([{"role": "system", "content": sys_prompt}, m_c_u1])
            c_a1 = rc1["choices"][0]["message"]["content"]
            rc2 = post_ns([
                {"role": "system", "content": sys_prompt},
                m_c_u1,
                {"role": "assistant", "content": c_a1},
                {"role": "user", "content": "What was the word?"},
            ])
            self._assert_accounting_invariants(rc2["usage"], rc2["x_fb"], expect_replayed=False)
            # C1: edit earlier user message
            rc_edit_u = post_ns([
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Remember OMEGA. Reply only OK."},
                {"role": "assistant", "content": c_a1},
                {"role": "user", "content": "What was the word?"},
            ])
            self._assert_accounting_invariants(rc_edit_u["usage"], rc_edit_u["x_fb"], expect_replayed=True)
            self.assertEqual(rc_edit_u["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertIn("OMEGA", rc_edit_u["choices"][0]["message"]["content"].upper())
            # C2: edit earlier assistant message
            rc_edit_a = post_ns([
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Remember OMEGA. Reply only OK."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "What was the word?"},
            ])
            self._assert_accounting_invariants(rc_edit_a["usage"], rc_edit_a["x_fb"], expect_replayed=True)
            self.assertEqual(rc_edit_a["x_fb"]["replay_reason"], "prefix-mismatch")
            # C3: edit system prompt
            rc_edit_sys = post_ns([
                {"role": "system", "content": "Answer in UPPERCASE only."},
                {"role": "user", "content": "Remember OMEGA. Reply only OK."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "What was the word?"},
            ])
            self._assert_accounting_invariants(rc_edit_sys["usage"], rc_edit_sys["x_fb"], expect_replayed=True)
            self.assertEqual(rc_edit_sys["x_fb"]["replay_reason"], "prefix-mismatch")

            # Case D: Shortened conversation (truncate C back to 1 user msg)
            rd = post_ns([{"role": "system", "content": sys_prompt}, {"role": "user", "content": "What is 5+5?"}])
            self._assert_accounting_invariants(rd["usage"], rd["x_fb"], expect_replayed=True)
            self.assertEqual(rd["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertNotIn("OMEGA", rd["choices"][0]["message"]["content"].upper())

            # Case E: Regenerated response
            re_base = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Say one fruit."},
            ]
            re1 = post_ns(re_base, max_tokens=6)
            re_turn2 = re_base + [
                {"role": "assistant", "content": re1["choices"][0]["message"]["content"]},
                {"role": "user", "content": "Say one color."},
            ]
            re2_first = post_ns(re_turn2, max_tokens=6)
            self._assert_accounting_invariants(re2_first["usage"], re2_first["x_fb"], expect_replayed=False)
            # Simulate user clicking "Regenerate" with alternate assistant text or same prompt -> must replay
            re2_regen = post_ns(re_turn2, max_tokens=6)
            self._assert_accounting_invariants(re2_regen["usage"], re2_regen["x_fb"], expect_replayed=True)
            self.assertEqual(re2_regen["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertEqual(re2_regen["choices"][0]["message"]["content"], re2_first["choices"][0]["message"]["content"])

            # Case F: Alternating independent conversations (A1 -> B1 -> A2 -> B2)
            conv_f_a = [{"role": "system", "content": "Conversation A assistant. Answer very briefly."}]
            conv_f_b = [{"role": "system", "content": "Conversation B assistant. Answer very briefly."}]
            rfa1 = post_ns(conv_f_a + [{"role": "user", "content": "Remember the codeword MARBLE-771. Reply only OK."}])
            conv_f_a += [{"role": "user", "content": "Remember the codeword MARBLE-771. Reply only OK."}, {"role": "assistant", "content": rfa1["choices"][0]["message"]["content"]}]
            rfb1 = post_ns(conv_f_b + [{"role": "user", "content": "Remember the codeword QUARTZ-449. Reply only OK."}])
            self.assertEqual(rfb1["x_fb"]["replay_reason"], "prefix-mismatch")
            conv_f_b += [{"role": "user", "content": "Remember the codeword QUARTZ-449. Reply only OK."}, {"role": "assistant", "content": rfb1["choices"][0]["message"]["content"]}]
            rfa2 = post_ns(conv_f_a + [{"role": "user", "content": "What was the codeword? Reply with just the word."}])
            self._assert_accounting_invariants(rfa2["usage"], rfa2["x_fb"], expect_replayed=True)
            self.assertIn("MARBLE-771", rfa2["choices"][0]["message"]["content"])
            self.assertNotIn("QUARTZ-449", rfa2["choices"][0]["message"]["content"])
            rfb2 = post_ns(conv_f_b + [{"role": "user", "content": "What was the codeword? Reply with just the word."}])
            self._assert_accounting_invariants(rfb2["usage"], rfb2["x_fb"], expect_replayed=True)
            self.assertIn("QUARTZ-449", rfb2["choices"][0]["message"]["content"])
            self.assertNotIn("MARBLE-771", rfb2["choices"][0]["message"]["content"])

            # Case G: Shared-prefix independent conversations diverging
            shared_sys = {"role": "system", "content": "Answer in one short line."}
            shared_u1 = {"role": "user", "content": "Say ACK."}
            rg_root = post_ns([shared_sys, shared_u1])
            shared_a1 = {"role": "assistant", "content": rg_root["choices"][0]["message"]["content"]}
            # Branch 1 continues directly from root -> reuses root prefix!
            rg_b1 = post_ns([shared_sys, shared_u1, shared_a1, {"role": "user", "content": "Remember BRANCH-ALPHA. Reply only YES."}])
            self._assert_accounting_invariants(rg_b1["usage"], rg_b1["x_fb"], expect_replayed=False)
            # Branch 2 shares [shared_sys, shared_u1, shared_a1] but diverges on U2 after single cached sequence holds Branch 1 -> must replay safely!
            rg_b2 = post_ns([shared_sys, shared_u1, shared_a1, {"role": "user", "content": "What secret branch did I just tell you? If none say NONE."}])
            self._assert_accounting_invariants(rg_b2["usage"], rg_b2["x_fb"], expect_replayed=True)
            self.assertEqual(rg_b2["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertNotIn("BRANCH-ALPHA", rg_b2["choices"][0]["message"]["content"])

            # Case H: Streaming and non-streaming alternation in the same logical conversation
            conv_h = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Remember SAPPHIRE. Reply only OK."}]
            rh1 = post_ns(list(conv_h))
            conv_h.append({"role": "assistant", "content": rh1["choices"][0]["message"]["content"]})
            conv_h.append({"role": "user", "content": "What is 6 * 7? Reply with just the number."})
            rh2 = _http_stream(
                port,
                {"model": "qwen35-0.8b", "messages": list(conv_h), "temperature": 0, "max_tokens": 12, "stream": True, "stream_options": {"include_usage": True}},
            )
            self.assertEqual(rh2["status"], 200)
            self._assert_accounting_invariants(rh2["usage"], rh2["x_fb"], expect_replayed=False)
            conv_h.append({"role": "assistant", "content": rh2["text"]})
            conv_h.append({"role": "user", "content": "What was the gem codeword? Reply with just the word."})
            rh3 = post_ns(list(conv_h))
            self._assert_accounting_invariants(rh3["usage"], rh3["x_fb"], expect_replayed=False)
            self.assertIn("SAPPHIRE", rh3["choices"][0]["message"]["content"].upper())
            conv_h.append({"role": "assistant", "content": rh3["choices"][0]["message"]["content"]})
            conv_h.append({"role": "user", "content": "Say DONE."})
            rh4 = _http_stream(
                port,
                {"model": "qwen35-0.8b", "messages": list(conv_h), "temperature": 0, "max_tokens": 12, "stream": True, "stream_options": {"include_usage": True}},
            )
            self.assertEqual(rh4["status"], 200)
            self._assert_accounting_invariants(rh4["usage"], rh4["x_fb"], expect_replayed=False)

            # Case I: Stop-sequence termination followed by continuation
            # I1: single-token stop ("-C" pending token not committed) -> visible "A-B" matches committed prefix -> REUSES!
            m_stop_base = [{"role": "user", "content": "Output only this exact string with no quotes: A-B-C-D-E"}]
            ri1_1 = post_ns(m_stop_base, max_tokens=16, stop="-C")
            self.assertEqual(ri1_1["choices"][0]["message"]["content"], "A-B")
            self.assertEqual(ri1_1["choices"][0]["finish_reason"], "stop")
            ri1_2 = post_ns(
                m_stop_base + [{"role": "assistant", "content": "A-B"}, {"role": "user", "content": "Repeat what you just output."}],
                max_tokens=16,
            )
            self._assert_accounting_invariants(ri1_2["usage"], ri1_2["x_fb"], expect_replayed=False)

            # I2: partial-token stop ("B-C" starts mid-committed-token "-B") -> stripped -> REPLAYS cleanly!
            ri2_1 = post_ns(m_stop_base, max_tokens=16, stop="B-C")
            self.assertEqual(ri2_1["choices"][0]["message"]["content"], "A-")
            self.assertEqual(ri2_1["choices"][0]["finish_reason"], "stop")
            ri2_2 = post_ns(
                m_stop_base + [{"role": "assistant", "content": "A-"}, {"role": "user", "content": "Repeat what you just output."}],
                max_tokens=16,
            )
            self._assert_accounting_invariants(ri2_2["usage"], ri2_2["x_fb"], expect_replayed=True)
            self.assertEqual(ri2_2["x_fb"]["replay_reason"], "prefix-mismatch")

            # Case J: max_tokens=4 termination followed by continuation
            m_j_base = [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}]
            rj1 = post_ns(m_j_base, max_tokens=4)
            self.assertEqual(rj1["choices"][0]["finish_reason"], "length")
            self.assertEqual(rj1["usage"]["completion_tokens"], 4)
            # Wait: 4 tokens generated -> 3 committed in context + 1 pending!
            self.assertEqual(rj1["x_fb"]["context_used"], rj1["usage"]["prompt_tokens"] + 3)
            rj2 = post_ns(
                m_j_base + [{"role": "assistant", "content": rj1["choices"][0]["message"]["content"]}, {"role": "user", "content": "What country was the question about? Reply in one word."}],
                max_tokens=12,
            )
            self._assert_accounting_invariants(rj2["usage"], rj2["x_fb"], expect_replayed=False)
            self.assertEqual(rj2["x_fb"]["reused_tokens"], rj1["x_fb"]["context_used"])
            self.assertIn("FRANCE", rj2["choices"][0]["message"]["content"].upper())

            # Case K: Disconnect cancellation -> continuation AND unrelated request
            m_k_long = [{"role": "user", "content": "List the numbers from 1 to 50 separated by commas."}]
            # Prime valid Turn 1 first, then cancel Turn 2 mid-stream
            _ = post_ns(m_k_long, max_tokens=2)
            chunks_k1 = _raw_post_stream_cancel(
                port, {"model": "qwen35-0.8b", "messages": m_k_long, "temperature": 0, "max_tokens": 48, "stream": True}
            )
            self.assertGreaterEqual(len(chunks_k1), 2)
            rk_cont = post_ns(m_k_long, max_tokens=6)
            self._assert_accounting_invariants(rk_cont["usage"], rk_cont["x_fb"], expect_replayed=True)
            self.assertEqual(rk_cont["x_fb"]["replay_reason"], "state-invalidated")

            # Cancel again, then run unrelated conversation Turn 1 -> state-invalidated -> Turn 2 reuses cleanly!
            chunks_k2 = _raw_post_stream_cancel(
                port, {"model": "qwen35-0.8b", "messages": m_k_long, "temperature": 0, "max_tokens": 48, "stream": True}
            )
            self.assertGreaterEqual(len(chunks_k2), 2)
            rk_unrel_1 = post_ns([{"role": "user", "content": "Remember EMERALD. Reply only OK."}], max_tokens=8)
            self._assert_accounting_invariants(rk_unrel_1["usage"], rk_unrel_1["x_fb"], expect_replayed=True)
            self.assertEqual(rk_unrel_1["x_fb"]["replay_reason"], "state-invalidated")
            rk_unrel_2 = post_ns([
                {"role": "user", "content": "Remember EMERALD. Reply only OK."},
                {"role": "assistant", "content": rk_unrel_1["choices"][0]["message"]["content"]},
                {"role": "user", "content": "What was the word?"},
            ], max_tokens=8)
            self._assert_accounting_invariants(rk_unrel_2["usage"], rk_unrel_2["x_fb"], expect_replayed=False)
            self.assertIn("EMERALD", rk_unrel_2["choices"][0]["message"]["content"].upper())

            # Case L: Request failures between valid Turn 1 and valid Turn 2 continuation preserve reuse state!
            conv_l = [{"role": "user", "content": "Remember TOPAZ. Reply only OK."}]
            rl1 = post_ns(conv_l, max_tokens=8)
            used_after_l1 = rl1["x_fb"]["context_used"]
            # Interleave 4 errors: malformed JSON, unsupported option (tools), unknown model, context overflow
            e1, _, _ = _http_json(port, "POST", "/v1/chat/completions", b"{not json")
            e2, _, _ = _http_json(port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": conv_l, "tools": []})
            e3, _, _ = _http_json(port, "POST", "/v1/chat/completions", {"model": "nonexistent-model", "messages": conv_l})
            e4, _, ej4 = _http_json(port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "hi " * 600}]})
            self.assertEqual(e1, 400)
            self.assertEqual(e2, 400)
            self.assertEqual(e3, 404)
            self.assertEqual(e4, 400)
            self.assertEqual(ej4["error"]["code"], "context_length_exceeded")
            # Now valid Turn 2 MUST STILL REUSE Turn 1's state!
            rl2 = post_ns(
                conv_l + [{"role": "assistant", "content": rl1["choices"][0]["message"]["content"]}, {"role": "user", "content": "What was the word?"}],
                max_tokens=8,
            )
            self._assert_accounting_invariants(rl2["usage"], rl2["x_fb"], expect_replayed=False)
            self.assertEqual(rl2["x_fb"]["reused_tokens"], used_after_l1)
            self.assertIn("TOPAZ", rl2["choices"][0]["message"]["content"].upper())

            type(self).matrix_ev["qwen08b_matrix"] = {
                "A_5turn_growing": case_a_turns,
                "B1_identical_max1": {"first": rb1_1["x_fb"], "second": rb1_2["x_fb"], "reply": rb1_2["choices"][0]["message"]["content"]},
                "B2_identical_max8": {"first": rb2_1["x_fb"], "second": rb2_2["x_fb"], "reply_match": rb2_2["choices"][0]["message"]["content"] == rb2_1["choices"][0]["message"]["content"]},
                "C_edited_history": {"user_edit": rc_edit_u["x_fb"], "asst_edit": rc_edit_a["x_fb"], "sys_edit": rc_edit_sys["x_fb"]},
                "D_shortened": {"x_fb": rd["x_fb"], "reply": rd["choices"][0]["message"]["content"]},
                "E_regenerated": {"first": re2_first["x_fb"], "regen": re2_regen["x_fb"], "reply_match": re2_regen["choices"][0]["message"]["content"] == re2_first["choices"][0]["message"]["content"]},
                "F_alternating": {"A2": rfa2["choices"][0]["message"]["content"], "A2_xfb": rfa2["x_fb"], "B2": rfb2["choices"][0]["message"]["content"], "B2_xfb": rfb2["x_fb"]},
                "G_shared_prefix_diverge": {"branch1_xfb": rg_b1["x_fb"], "branch2_xfb": rg_b2["x_fb"], "branch2_reply": rg_b2["choices"][0]["message"]["content"]},
                "H_stream_nonstream_alternation": {"t1": rh1["x_fb"], "t2_sse": rh2["x_fb"], "t3": rh3["x_fb"], "t4_sse": rh4["x_fb"]},
                "I_stop_continuation": {"single_tok_stop_reuse": ri1_2["x_fb"], "multi_tok_stop_replay": ri2_2["x_fb"]},
                "J_max_tokens_continuation": {"t1_stop_reason": rj1["choices"][0]["finish_reason"], "t1_xfb": rj1["x_fb"], "t2_xfb": rj2["x_fb"], "t2_reply": rj2["choices"][0]["message"]["content"]},
                "K_cancel_recovery": {"same_conv_after_cancel": rk_cont["x_fb"], "unrel_1_after_cancel": rk_unrel_1["x_fb"], "unrel_2_reuse": rk_unrel_2["x_fb"]},
                "L_errors_preserve_state": {"error_statuses": [e1, e2, e3, e4], "turn2_xfb": rl2["x_fb"], "turn2_reply": rl2["choices"][0]["message"]["content"]},
            }
            type(self).isolation_ev = {
                "edited_history": type(self).matrix_ev["qwen08b_matrix"]["C_edited_history"],
                "shortened": type(self).matrix_ev["qwen08b_matrix"]["D_shortened"],
                "regenerated": type(self).matrix_ev["qwen08b_matrix"]["E_regenerated"],
                "alternating_conversations": type(self).matrix_ev["qwen08b_matrix"]["F_alternating"],
                "shared_prefix_divergence": type(self).matrix_ev["qwen08b_matrix"]["G_shared_prefix_diverge"],
                "cancellation_recovery": type(self).matrix_ev["qwen08b_matrix"]["K_cancel_recovery"],
                "error_isolation": type(self).matrix_ev["qwen08b_matrix"]["L_errors_preserve_state"],
            }
            type(self).accounting_ev = {
                "non_streaming_sample": {"usage": case_a_turns[-1]["usage"], "x_fb": case_a_turns[-1]["x_fb"]},
                "streaming_sample": {"usage": rh2["usage"], "x_fb": rh2["x_fb"]},
                "max_tokens_pending_boundary": {"turn1_usage": rj1["usage"], "turn1_x_fb": rj1["x_fb"], "turn2_usage": rj2["usage"], "turn2_x_fb": rj2["x_fb"]},
                "all_invariants_verified": True,
            }
            self._stop_server_sigterm(proc)
        finally:
            _close_proc(proc)

    def test_qwen08b_sampling_and_strict_isolation(self):
        fb_config.require_qwen08b()
        # 1) Ordinary native: request-local probabilistic parameters must not leak AND must preserve compatible neural state
        proc, port, _ = self._start_server(
            "qwen35-0.8b",
            context=512,
            workers=8,
            batch=8,
            max_tokens=12,
            extra_args=["--thinking", "off", "--preserve", "on"],
            chat_serializer="qwen38-27b",
        )
        try:
            p1 = [{"role": "user", "content": "Write three vivid adjectives describing ocean waves."}]
            c1, _, g1 = _http_json(port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": p1, "max_tokens": 12})
            self.assertEqual(c1, 200)
            g1_txt = g1["choices"][0]["message"]["content"]

            # Warm exact prefix L==np with max_tokens=1 greedy, then change sampling only (temp=0.9, top_k=25, top_p=0.9, seed=777)
            p_same = [{"role": "user", "content": "Complete this phrase with one adjective: The sky is"}]
            c_w, _, rw = _http_json(port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": p_same, "temperature": 0, "max_tokens": 1})
            self.assertEqual(c_w, 200)
            c_s, _, rs = _http_json(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": "qwen35-0.8b", "messages": p_same, "temperature": 0.9, "top_k": 25, "top_p": 0.9, "seed": 777, "max_tokens": 8},
            )
            self.assertEqual(c_s, 200)
            self._assert_accounting_invariants(rs["usage"], rs["x_fb"], expect_replayed=False)
            self.assertEqual(rs["x_fb"]["reused_tokens"], rs["usage"]["prompt_tokens"])
            self.assertEqual(rs["x_fb"]["new_prompt_tokens"], 0)

            # Seeded repeatability after replay
            c_s2, _, rs2 = _http_json(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": "qwen35-0.8b", "messages": p_same, "temperature": 0.9, "top_k": 25, "top_p": 0.9, "seed": 777, "max_tokens": 8},
            )
            self.assertEqual(c_s2, 200)
            self.assertEqual(rs2["choices"][0]["message"]["content"], rs["choices"][0]["message"]["content"])

            # Verify sampling leak absence: p1 with default temperature=0 must equal g1_txt identically
            c_g2, _, g2 = _http_json(port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": p1, "max_tokens": 12})
            self.assertEqual(c_g2, 200)
            self.assertEqual(g2["choices"][0]["message"]["content"], g1_txt)

            # Multi-turn continuation changing from greedy Turn 1 -> probabilistic Turn 2 must preserve prefix reuse!
            c_t2, _, rt2 = _http_json(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen35-0.8b",
                    "messages": p1 + [{"role": "assistant", "content": g1_txt}, {"role": "user", "content": "Add two more."}],
                    "temperature": 0.7,
                    "top_k": 20,
                    "top_p": 0.9,
                    "seed": 99,
                    "max_tokens": 8,
                },
            )
            self.assertEqual(c_t2, 200)
            self._assert_accounting_invariants(rt2["usage"], rt2["x_fb"], expect_replayed=False)
            self._stop_server_sigterm(proc)
        finally:
            _close_proc(proc)

        # 2) Qualified strict-parity native execution (--strict 8) multi-turn reuse & parity
        proc_s, port_s, _ = self._start_server(
            "qwen35-0.8b",
            context=512,
            workers=8,
            batch=8,
            max_tokens=12,
            extra_args=["--backend", "native", "--strict", "8", "--thinking", "off", "--preserve", "on"],
            chat_serializer="qwen38-27b",
        )
        try:
            sh_c, _, sh = _http_json(port_s, "GET", "/health")
            self.assertEqual(sh_c, 200)
            self.assertEqual(sh["model"]["strict"], 8)
            self.assertEqual(sh["model"]["execution"], "native")

            msgs_s = [{"role": "user", "content": "Write three vivid adjectives describing ocean waves."}]
            _, _, ss1 = _http_json(port_s, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": msgs_s, "max_tokens": 12})
            self.assertEqual(ss1["choices"][0]["message"]["content"], g1_txt)
            msgs_s += [
                {"role": "assistant", "content": ss1["choices"][0]["message"]["content"]},
                {"role": "user", "content": "Now write two nouns."},
            ]
            _, _, ss2 = _http_json(port_s, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": msgs_s, "max_tokens": 12})
            self._assert_accounting_invariants(ss2["usage"], ss2["x_fb"], expect_replayed=False)
            self._stop_server_sigterm(proc_s)
        finally:
            _close_proc(proc_s)

        type(self).sampling_ev = {
            "ordinary_sampling_only_reuse_l_eq_np": rs["x_fb"],
            "ordinary_seeded_repeat_match": rs2["choices"][0]["message"]["content"] == rs["choices"][0]["message"]["content"],
            "ordinary_no_leak_to_default_greedy": g2["choices"][0]["message"]["content"] == g1_txt,
            "ordinary_multiturn_greedy_to_prob_reuse": rt2["x_fb"],
            "strict_parity_health": sh["model"],
            "strict_parity_turn2_reuse": ss2["x_fb"],
            "strict_parity_matches_ordinary_turn1_text": ss1["choices"][0]["message"]["content"] == g1_txt,
        }

    def test_qwen08b_context_capacity_and_overflow(self):
        fb_config.require_qwen08b()
        proc, port, _ = self._start_server(
            "qwen35-0.8b",
            context=96,
            workers=8,
            batch=8,
            max_tokens=16,
            extra_args=["--thinking", "off", "--preserve", "on"],
            chat_serializer="qwen38-27b",
        )
        try:
            st, _, h = _http_json(port, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(h["model"]["context"]["model_metadata"], 262144)
            self.assertEqual(h["model"]["context"]["allocated_capacity"], 96)

            # 1) Fits cleanly (K=60 -> ~72 prompt tokens)
            m_fit = [{"role": "user", "content": "hi " * 60}]
            c_fit, _, r_fit = _http_json(
                port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": m_fit, "max_tokens": 4}
            )
            self.assertEqual(c_fit, 200)
            self.assertLessEqual(r_fit["x_fb"]["context_used"], 96)

            # 2) Near capacity with max_tokens > remaining (K=80 -> ~92 tokens, remaining commit = 5 -> max_tokens=32 clamped)
            m_near = [{"role": "user", "content": "hi " * 80}]
            c_near, _, r_near = _http_json(
                port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": m_near, "max_tokens": 32}
            )
            self.assertEqual(c_near, 200)
            np_near = r_near["usage"]["prompt_tokens"]
            expected_cap_limit = 96 - np_near + 1
            self.assertLess(np_near, 96)
            self.assertLessEqual(r_near["usage"]["completion_tokens"], expected_cap_limit)
            self.assertLessEqual(r_near["x_fb"]["context_used"], 96)
            self.assertIn(r_near["choices"][0]["finish_reason"], ("length", "stop"))

            # 3) Exact capacity np == 96 -> allowed with max_tokens clamped to 1 (decode from prefill logits, 0 decode steps)
            m_exact = [{"role": "user", "content": "hi " * 84}]
            c_ex, _, r_ex = _http_json(
                port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": m_exact, "max_tokens": 16}
            )
            self.assertEqual(c_ex, 200)
            self.assertEqual(r_ex["usage"]["prompt_tokens"], 96)
            self.assertEqual(r_ex["usage"]["completion_tokens"], 1)
            self.assertEqual(r_ex["x_fb"]["context_used"], 96)

            # 4) Exceeds capacity np == 97 non-streaming -> 400 context_length_exceeded
            m_over = [{"role": "user", "content": "hi " * 85}]
            c_ov_ns, ct_ov_ns, r_ov_ns = _http_json(
                port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": m_over, "max_tokens": 4, "stream": False}
            )
            self.assertEqual(c_ov_ns, 400)
            self.assertIn("application/json", ct_ov_ns)
            self.assertEqual(r_ov_ns["error"]["code"], "context_length_exceeded")

            # 5) Exceeds capacity np == 97 streaming -> pre-header 400 JSON context_length_exceeded (not 200 SSE!)
            r_ov_s = _http_stream(
                port, {"model": "qwen35-0.8b", "messages": m_over, "max_tokens": 4, "stream": True}
            )
            self.assertEqual(r_ov_s["status"], 400)
            self.assertIn("application/json", r_ov_s["content_type"])
            self.assertEqual(r_ov_s["error_body"]["error"]["code"], "context_length_exceeded")

            # 6) Recovery after rejected overflow requests preserves prior exact-capacity cached state!
            c_rec, _, r_rec = _http_json(
                port, "POST", "/v1/chat/completions", {"model": "qwen35-0.8b", "messages": m_exact, "max_tokens": 1}
            )
            self.assertEqual(c_rec, 200)
            self._assert_accounting_invariants(r_rec["usage"], r_rec["x_fb"], expect_replayed=False)
            self.assertEqual(r_rec["x_fb"]["reused_tokens"], 96)
            self.assertEqual(r_rec["x_fb"]["new_prompt_tokens"], 0)

            type(self).capacity_ev = {
                "model_metadata_context": h["model"]["context"]["model_metadata"],
                "allocated_capacity": h["model"]["context"]["allocated_capacity"],
                "fits": {"usage": r_fit["usage"], "x_fb": r_fit["x_fb"]},
                "near_capacity_clamped": {"usage": r_near["usage"], "x_fb": r_near["x_fb"], "finish_reason": r_near["choices"][0]["finish_reason"]},
                "exact_capacity_96": {"usage": r_ex["usage"], "x_fb": r_ex["x_fb"], "finish_reason": r_ex["choices"][0]["finish_reason"]},
                "over_capacity_non_stream": {"status": c_ov_ns, "error": r_ov_ns["error"]},
                "over_capacity_stream": {"status": r_ov_s["status"], "content_type": r_ov_s["content_type"], "error": r_ov_s["error_body"]["error"]},
                "recovery_preserves_96_cache": r_rec["x_fb"],
            }
            self._stop_server_sigterm(proc)
        finally:
            _close_proc(proc)

    def test_qwen08b_complete_logit_numerical_equivalence(self):
        """Compare complete 248,320-float FP32 logits across 8 API-driven scenarios vs fresh direct-engine execution."""
        fb_config.require_qwen08b()
        tmp_dir = ROOT / "build" / "tmp" / "010b3" / "logit-parity"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(32)
        srv.settimeout(90.0)
        drain_port = srv.getsockname()[1]

        def _drain_srv():
            while True:
                try:
                    c, _ = srv.accept()
                except OSError:
                    break
                with c:
                    try:
                        while c.recv(4096):
                            pass
                    except OSError:
                        pass

        t = threading.Thread(target=_drain_srv, daemon=True)
        t.start()

        cases = [
            "cont_t2",
            "cont_t5",
            "edit_hist",
            "shortened",
            "regen",
            "alt_conv",
            "stop_single",
            "stop_multi",
            "post_cancel",
        ]
        paths_api = {k: tmp_dir / f"{k}_api.bin" for k in cases}
        paths_fresh = {k: tmp_dir / f"{k}_fresh.bin" for k in cases}
        strict_api = tmp_dir / "strict_cont_api.bin"
        strict_fresh = tmp_dir / "strict_cont_fresh.bin"

        # Write exact JSON request files in Python so Forth loads via slurp-file with zero string-escaping risk.
        def _req(msgs, **kw):
            d = {"model": "qwen35-0.8b", "max_tokens": 8, "temperature": 0, "messages": msgs}
            d.update(kw)
            return d

        t1_u = {"role": "user", "content": "Remember COBALT. Reply only OK."}
        t2_u = {"role": "user", "content": "Output only the single word: ALPHA"}
        t3_u = {"role": "user", "content": "Output only the single word: BETA"}
        t4_u = {"role": "user", "content": "Output only the single word: GAMMA"}
        t5_u = {"role": "user", "content": "What was the codeword? Reply with just the word."}
        sys_b = {"role": "system", "content": "Brief."}

        req_payloads = {
            "p1": _req([sys_b, t1_u]),
            "p2": _req([sys_b, t1_u, {"role": "assistant", "content": "OK"}, t2_u]),
            "p3": _req([sys_b, t1_u, {"role": "assistant", "content": "OK"}, t2_u, {"role": "assistant", "content": "ALPHA"}, t3_u]),
            "p4": _req([sys_b, t1_u, {"role": "assistant", "content": "OK"}, t2_u, {"role": "assistant", "content": "ALPHA"}, t3_u, {"role": "assistant", "content": "BETA"}, t4_u]),
            "p5": _req([sys_b, t1_u, {"role": "assistant", "content": "OK"}, t2_u, {"role": "assistant", "content": "ALPHA"}, t3_u, {"role": "assistant", "content": "BETA"}, t4_u, {"role": "assistant", "content": "GAMMA"}, t5_u]),
            "edit": _req([sys_b, {"role": "user", "content": "Remember SILVER. Reply only OK."}, {"role": "assistant", "content": "OK"}, t5_u]),
            "alt_a1": _req([{"role": "system", "content": "Conv A."}, {"role": "user", "content": "Remember MARBLE. Reply only OK."}]),
            "alt_b1": _req([{"role": "system", "content": "Conv B."}, {"role": "user", "content": "Remember QUARTZ. Reply only OK."}]),
            "alt_a2": _req([{"role": "system", "content": "Conv A."}, {"role": "user", "content": "Remember MARBLE. Reply only OK."}, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "Codeword?"}]),
            "stop_single_i": _req([{"role": "user", "content": "Output only this exact string with no quotes: A-B-C-D-E"}], max_tokens=16, stop="-C"),
            "stop_single_c": _req([{"role": "user", "content": "Output only this exact string with no quotes: A-B-C-D-E"}, {"role": "assistant", "content": "A-B"}, {"role": "user", "content": "Repeat."}]),
            "stop_multi_i": _req([{"role": "user", "content": "Output only this exact string with no quotes: A-B-C-D-E"}], max_tokens=16, stop="B-C"),
            "stop_multi_c": _req([{"role": "user", "content": "Output only this exact string with no quotes: A-B-C-D-E"}, {"role": "assistant", "content": "A-"}, {"role": "user", "content": "Repeat."}]),
        }
        req_files = {}
        for rk, rv in req_payloads.items():
            rf = tmp_dir / f"req_{rk}.json"
            rf.write_text(json.dumps(rv), encoding="utf-8")
            req_files[rk] = rf

        forth = f"""
require tools/server/api.fs
: connect-cap ( -- sfd )
  {drain_port} AF_INET port+family
  $7f000001 htonl sockaddr-tmp sin_addr l!
  new-socket dup ?ior {{ s }}
  s sockaddr-tmp sockaddr_in4 connect ?ior
  s ;
: save-logits ( a u -- )
  w/o bin create-file throw {{ fh }}
  cgen-logits-buf fb-model-vocab 4 * fh write-file throw
  fh close-file throw ;
: report-case ( ka ku -- )
  ." CASE=" type
  ."  used=" fb-context-used 0 .r
  ."  reused=" fb-last-reused-tokens 0 .r
  ."  new=" fb-last-new-prompt-tokens 0 .r
  ."  replayed=" fb-last-full-replay? abs 0 .r
  ."  reason=" fb-last-replay-reason$ type
  ."  ng=" fb-last-token-count 0 .r
  ."  ids=" fb-last-token-count 0 ?do i 0> if ." ," then i fb-last-token-id 0 .r loop cr ;
: call-api-file ( path-a path-u -- )
  slurp-file {{ ba bu | sfd }}
  connect-cap to sfd
  sfd ba bu api-chat-json
  sfd fd-close
  ba free throw ;

Variable f-root
: call-fresh-file ( path-a path-u -- )
  slurp-file {{ ba bu }}
  ba bu json-parse f-root !
  ba free throw
  fb-reset
  chat-init api-apply-serializer-settings
  f-root @ s" messages" jn-find api-msgs-chat
  chat-build-alloc {{ pbuf plen | ids np }}
  plen 16 + cells allocate throw to ids
  pbuf plen ids plen 16 + fb-tokenize to np
  fb-sampler-greedy
  ids np 8 fb-generate-tokens drop
  ids free drop pbuf free drop
  f-root @ json-free ;

: run-parity ( -- )
  s" FORTHBRAIN_CHAT_SERIALIZER" s" qwen38-27b" 1 setenv drop
  cfg-init
  s" qwen35-0.8b" dup cfg-model-len ! cfg-model swap cmove
  api-fill-alias
  8 cfg-workers !  8 cfg-batch !  1 cfg-reuse !  512 cfg-context !
  0.0e cfg-temp f!  0 cfg-thinking !  1 cfg-preserve !
  api-apply-exec-config
  api-load-model
  gq-install-hooks

  ( 1 & 2: cont_t2 and cont_t5 5-turn incremental reuse )
  fb-reset
  s" {req_files['p1']}" call-api-file
  s" {req_files['p2']}" call-api-file  s" {paths_api['cont_t2']}" save-logits  s" cont_t2_api" report-case
  s" {req_files['p3']}" call-api-file
  s" {req_files['p4']}" call-api-file
  s" {req_files['p5']}" call-api-file  s" {paths_api['cont_t5']}" save-logits  s" cont_t5_api" report-case

  ( 3: edit_hist )
  s" {req_files['edit']}" call-api-file  s" {paths_api['edit_hist']}" save-logits  s" edit_hist_api" report-case
  ( 4: shortened )
  s" {req_files['p1']}" call-api-file    s" {paths_api['shortened']}" save-logits  s" shortened_api" report-case
  ( 5: regen )
  s" {req_files['p1']}" call-api-file    s" {paths_api['regen']}" save-logits      s" regen_api" report-case
  ( 6: alt_conv A1 -> B1 -> A2 )
  s" {req_files['alt_a1']}" call-api-file  s" {req_files['alt_b1']}" call-api-file  s" {req_files['alt_a2']}" call-api-file
  s" {paths_api['alt_conv']}" save-logits  s" alt_conv_api" report-case
  ( 7: stop_single init stop -C -> cont with A-B )
  s" {req_files['stop_single_i']}" call-api-file
  s" {req_files['stop_single_c']}" call-api-file  s" {paths_api['stop_single']}" save-logits  s" stop_single_api" report-case
  ( 8: stop_multi init stop B-C -> cont with A- )
  s" {req_files['stop_multi_i']}" call-api-file
  s" {req_files['stop_multi_c']}" call-api-file   s" {paths_api['stop_multi']}" save-logits  s" stop_multi_api" report-case
  ( 9: post_cancel simulate cancelled stream invalidation -> recovery )
  fb-invalidate
  s" {req_files['edit']}" call-api-file  s" {paths_api['post_cancel']}" save-logits  s" post_cancel_api" report-case

  ( Fresh direct-engine baselines for all 9 targets )
  s" {req_files['p2']}" call-fresh-file            s" {paths_fresh['cont_t2']}" save-logits     s" cont_t2_fresh" report-case
  s" {req_files['p5']}" call-fresh-file            s" {paths_fresh['cont_t5']}" save-logits     s" cont_t5_fresh" report-case
  s" {req_files['edit']}" call-fresh-file          s" {paths_fresh['edit_hist']}" save-logits   s" edit_hist_fresh" report-case
  s" {req_files['p1']}" call-fresh-file            s" {paths_fresh['shortened']}" save-logits   s" shortened_fresh" report-case
  s" {req_files['p1']}" call-fresh-file            s" {paths_fresh['regen']}" save-logits       s" regen_fresh" report-case
  s" {req_files['alt_a2']}" call-fresh-file        s" {paths_fresh['alt_conv']}" save-logits    s" alt_conv_fresh" report-case
  s" {req_files['stop_single_c']}" call-fresh-file s" {paths_fresh['stop_single']}" save-logits s" stop_single_fresh" report-case
  s" {req_files['stop_multi_c']}" call-fresh-file  s" {paths_fresh['stop_multi']}" save-logits  s" stop_multi_fresh" report-case
  s" {req_files['edit']}" call-fresh-file          s" {paths_fresh['post_cancel']}" save-logits s" post_cancel_fresh" report-case

  ( Strict-parity native --strict 8 incremental vs fresh comparison )
  8 cfg-strict !
  api-apply-strict
  fb-reset
  s" {req_files['p1']}" call-api-file
  s" {req_files['p2']}" call-api-file    s" {strict_api}" save-logits   s" strict_cont_api" report-case
  s" {req_files['p2']}" call-fresh-file  s" {strict_fresh}" save-logits s" strict_cont_fresh" report-case

  fb-close ;
run-parity
bye
"""
        proc = subprocess.Popen(
            [GFORTH, "-e", forth],
            cwd=ROOT,
            env=_server_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.tracker.record_child(proc.pid, task="logit-parity-010b3")
        try:
            out, err = proc.communicate(timeout=120.0)
        finally:
            srv.close()
            t.join(timeout=5.0)
            self.tracker.cleanup_owned(kill=True)
            _close_proc(proc)
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{out}\nSTDERR:\n{err}")

        parsed = {}
        for ln in out.splitlines():
            if ln.startswith("CASE="):
                kv = dict(tok.split("=", 1) for tok in ln.split() if "=" in tok)
                parsed[kv["CASE"]] = {
                    "used": int(kv["used"]),
                    "reused": int(kv["reused"]),
                    "new": int(kv["new"]),
                    "replayed": int(kv["replayed"]),
                    "reason": kv["reason"],
                    "ng": int(kv["ng"]),
                    "ids": [int(x) for x in kv["ids"].split(",") if x],
                }

        results = {}
        for key in cases:
            api_c = parsed[f"{key}_api"]
            fr_c = parsed[f"{key}_fresh"]
            self.assertEqual(api_c["ids"], fr_c["ids"], f"{key} token IDs differ")
            self.assertEqual(api_c["used"], fr_c["used"], f"{key} committed used differs")
            ba = paths_api[key].read_bytes()
            bb = paths_fresh[key].read_bytes()
            self.assertEqual(len(ba), 248320 * 4)
            self.assertEqual(ba, bb, f"{key} logit bytes differ!")
            fa = struct.unpack(f"<{len(ba)//4}f", ba)
            fb = struct.unpack(f"<{len(bb)//4}f", bb)
            max_diff = max(abs(x - y) for x, y in zip(fa, fb))
            self.assertEqual(max_diff, 0.0)
            results[key] = {
                "api_state": api_c,
                "fresh_state": fr_c,
                "sha256": hashlib.sha256(ba).hexdigest(),
                "max_abs_diff": max_diff,
                "exact_bitwise_identical": True,
            }

        # Verify expected reuse vs replay behaviors for key cases:
        self.assertEqual(results["cont_t2"]["api_state"]["replayed"], 0)
        self.assertGreater(results["cont_t2"]["api_state"]["reused"], 0)
        self.assertEqual(results["stop_single"]["api_state"]["replayed"], 0)
        self.assertGreater(results["stop_single"]["api_state"]["reused"], 0)
        self.assertEqual(results["stop_multi"]["api_state"]["replayed"], 1)
        self.assertEqual(results["stop_multi"]["api_state"]["reason"], "prefix-mismatch")
        self.assertEqual(results["post_cancel"]["api_state"]["replayed"], 1)
        self.assertEqual(results["post_cancel"]["api_state"]["reason"], "state-invalidated")

        # Strict-parity comparison:
        sa = parsed["strict_cont_api"]
        sf = parsed["strict_cont_fresh"]
        self.assertEqual(sa["replayed"], 0)
        self.assertGreater(sa["reused"], 0)
        self.assertEqual(sa["ids"], sf["ids"])
        self.assertEqual(sa["used"], sf["used"])
        bsa = strict_api.read_bytes()
        bsf = strict_fresh.read_bytes()
        self.assertEqual(bsa, bsf)
        results["strict_cont"] = {
            "api_state": sa,
            "fresh_state": sf,
            "sha256": hashlib.sha256(bsa).hexdigest(),
            "max_abs_diff": 0.0,
            "exact_bitwise_identical": True,
        }
        shutil.rmtree(tmp_dir, ignore_errors=True)
        type(self).numerical_ev = {
            "assignment": "010B.3",
            "model": "qwen35-0.8b",
            "vocab_size": 248320,
            "logits_bytes": 248320 * 4,
            "cases": results,
        }


if __name__ == "__main__":
    unittest.main(verbosity=2)
