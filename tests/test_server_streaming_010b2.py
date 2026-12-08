#!/usr/bin/env python3
"""FORTHBrain 010B.2 — Real-model SSE streaming, sampling isolation,
disconnect cancellation, SIGTERM shutdown, and complete-logit numerical equivalence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import signal
import socket
import struct
import subprocess
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", "/Users/<user>/local/gforth-1.0.2/bin/gforth")
QWEN08B_PATH = os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    "/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
)

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server_env() -> dict[str, str]:
    env = os.environ.copy()
    env["FORTHBRAIN_LIBDIR"] = "build"
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-010b")
    env["TERM"] = "dumb"
    return env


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
    """Send streaming POST and record timestamped SSE events incrementally."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.monotonic()
    events: list[dict | str] = []
    event_times: list[float] = []
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        status = resp.status
        ctype = resp.headers.get("Content-Type", "")
        while True:
            line = resp.readline()
            if not line:
                break
            s = line.decode("utf-8", errors="strict").rstrip("\r\n")
            if not s:
                continue
            if s.startswith("data: "):
                t_now = time.monotonic() - t_start
                data_str = s[6:]
                if data_str == "[DONE]":
                    events.append("[DONE]")
                else:
                    events.append(json.loads(data_str))
                event_times.append(t_now)
    content_deltas: list[str] = []
    content_times: list[float] = []
    finish_reason = None
    usage = None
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
    return {
        "status": status,
        "content_type": ctype,
        "events": events,
        "event_times": event_times,
        "content_deltas": content_deltas,
        "content_times": content_times,
        "text": "".join(content_deltas),
        "finish_reason": finish_reason,
        "usage": usage,
        "role_seen": role_seen,
        "consistent_id": len(ids) == 1,
        "consistent_model": len(models) == 1,
        "consistent_created": len(createds) == 1,
        "done_last": bool(events and events[-1] == "[DONE]"),
        "t_first_content": content_times[0] if content_times else None,
        "t_last_content": content_times[-1] if content_times else None,
        "t_done": event_times[-1] if event_times else None,
    }


def _raw_post_stream_request(port: int, payload: dict) -> socket.socket:
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("utf-8") + body
    s = socket.create_connection(("127.0.0.1", port), timeout=30.0)
    s.sendall(req)
    return s


class TestServerStreaming010B2(unittest.TestCase):
    streaming_ev: dict = {}
    sampling_ev: dict = {}
    cancellation_ev: dict = {}
    numerical_ev: dict = {}

    @classmethod
    def tearDownClass(cls):
        ev_dir = os.environ.get("FORTHBRAIN_010B2_EVIDENCE_DIR")
        if not ev_dir:
            return
        d = Path(ev_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name, data in [
            ("streaming-validation.json", cls.streaming_ev),
            ("sampling-validation.json", cls.sampling_ev),
            ("cancellation-validation.json", cls.cancellation_ev),
            ("numerical-equivalence-results.json", cls.numerical_ev),
        ]:
            if data:
                (d / name).write_text(json.dumps(data, indent=2) + "\n")

    def setUp(self):
        self.pid_dir = bench_pids.pid_dir_for("010b2", ROOT)
        self.tracker = bench_pids.OwnedProcessTracker(self.pid_dir, task="test_server_streaming_010b2")
        self.tracker.record_own()

    def tearDown(self):
        self.tracker.cleanup_owned(kill=True)
        self.tracker.remove_own()

    def _start_server(self, model_arg: str, context: int = 512, extra_args: list[str] | None = None):
        port = _pick_port()
        cmd = [
            GFORTH, "server.fs",
            "--model", model_arg,
            "--port", str(port),
            "--context", str(context),
            "--temperature", "0",
            "--max-tokens", "24",
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=_server_env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
        )
        self.tracker.record_child(proc.pid, task=f"server-{model_arg}")
        banner = _wait_banner(proc)
        return proc, port, banner

    def test_smollm2_streaming_and_sigterm_shutdown(self):
        proc, port, _ = self._start_server("smollm2", context=256)
        try:
            prompt = {"model": "smollm2", "messages": [{"role": "user", "content": "Say hello in one sentence."}], "temperature": 0, "max_tokens": 16}
            st_ns, _, ns = _http_json(port, "POST", "/v1/chat/completions", prompt)
            self.assertEqual(st_ns, 200)

            s_res = _http_stream(port, {**prompt, "stream": True, "stream_options": {"include_usage": True}})
            self.assertEqual(s_res["status"], 200)
            self.assertEqual(s_res["content_type"], "text/event-stream")
            self.assertTrue(s_res["role_seen"])
            self.assertTrue(s_res["consistent_id"])
            self.assertTrue(s_res["consistent_model"])
            self.assertTrue(s_res["consistent_created"])
            self.assertTrue(s_res["done_last"])
            self.assertEqual(s_res["text"], ns["choices"][0]["message"]["content"])
            self.assertEqual(s_res["finish_reason"], ns["choices"][0]["finish_reason"])
            self.assertEqual(s_res["usage"], ns["usage"])
            self.assertEqual(s_res["events"][-2]["choices"], [])
            self.assertIn("usage", s_res["events"][-2])

            proc.send_signal(signal.SIGTERM)
            out, err = proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0, f"out={out!r} err={err!r}")
            self.assertIn("server shutdown complete", out)

            type(self).streaming_ev["smollm2"] = {
                "text": s_res["text"],
                "content_chunk_count": len(s_res["content_deltas"]),
                "usage": s_res["usage"],
                "finish_reason": s_res["finish_reason"],
                "sigterm_returncode": proc.returncode,
                "parity_exact": True,
            }
        finally:
            self.tracker.cleanup_owned(kill=True)
            _close_proc(proc)

    def test_qwen35_08b_streaming_incremental_unicode_stops_sampling(self):
        self.assertTrue(Path(QWEN08B_PATH).exists(), f"Missing {QWEN08B_PATH}")
        proc, port, _ = self._start_server("qwen35-0.8b", context=512)
        try:
            # 1. Incremental streaming + parity
            p_inc = {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "List the first five prime numbers and briefly explain each one."}],
                "temperature": 0,
                "max_tokens": 24,
            }
            st_ns, _, ns = _http_json(port, "POST", "/v1/chat/completions", p_inc)
            self.assertEqual(st_ns, 200)

            s_res = _http_stream(port, {**p_inc, "stream": True, "stream_options": {"include_usage": True}})
            self.assertEqual(s_res["status"], 200)
            self.assertEqual(s_res["content_type"], "text/event-stream")
            self.assertTrue(s_res["role_seen"])
            self.assertTrue(s_res["consistent_id"])
            self.assertTrue(s_res["consistent_model"])
            self.assertTrue(s_res["consistent_created"])
            self.assertTrue(s_res["done_last"])
            self.assertGreaterEqual(len(s_res["content_deltas"]), 5)
            self.assertGreater(s_res["t_done"] - s_res["t_first_content"], 0.05)
            self.assertGreaterEqual(s_res["usage"]["completion_tokens"], 2)
            self.assertEqual(s_res["usage"]["total_tokens"], s_res["usage"]["prompt_tokens"] + s_res["usage"]["completion_tokens"])
            self.assertEqual(s_res["text"], ns["choices"][0]["message"]["content"])
            self.assertEqual(s_res["finish_reason"], ns["choices"][0]["finish_reason"])
            self.assertEqual(s_res["usage"], ns["usage"])
            self.assertEqual(s_res["events"][-2]["choices"], [])

            # 2. Real-model Unicode streaming (Chinese)
            p_uni = {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "Reply in Chinese with one short sentence about the ocean."}],
                "temperature": 0,
                "max_tokens": 16,
            }
            st_u_ns, _, u_ns = _http_json(port, "POST", "/v1/chat/completions", p_uni)
            self.assertEqual(st_u_ns, 200)
            u_s = _http_stream(port, {**p_uni, "stream": True, "stream_options": {"include_usage": True}})
            self.assertEqual(u_s["text"], u_ns["choices"][0]["message"]["content"])
            self.assertTrue(any(ord(c) > 127 for c in u_s["text"]), f"Expected Unicode in {u_s['text']!r}")

            # 3. Real-model stop sequence
            p_stop = {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "Name the planet closest to the Sun in one sentence."}],
                "temperature": 0,
                "max_tokens": 16,
                "stop": ["Mercury"],
            }
            st_st_ns, _, st_ns_doc = _http_json(port, "POST", "/v1/chat/completions", p_stop)
            self.assertEqual(st_st_ns, 200)
            st_s = _http_stream(port, {**p_stop, "stream": True, "stream_options": {"include_usage": True}})
            self.assertEqual(st_s["text"], st_ns_doc["choices"][0]["message"]["content"])
            self.assertNotIn("Mercury", st_s["text"])
            self.assertEqual(st_s["finish_reason"], "stop")
            self.assertEqual(st_ns_doc["choices"][0]["finish_reason"], "stop")
            self.assertLess(st_s["usage"]["completion_tokens"], 16)

            # 4. Seeded probabilistic sampling streaming vs non-streaming + isolation
            p_prob = {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "Write a three-word greeting."}],
                "temperature": 0.8,
                "top_p": 0.9,
                "top_k": 40,
                "seed": 12345,
                "max_tokens": 12,
            }
            st_p1, _, prob_ns = _http_json(port, "POST", "/v1/chat/completions", p_prob)
            self.assertEqual(st_p1, 200)
            prob_s = _http_stream(port, {**p_prob, "stream": True, "stream_options": {"include_usage": True}})
            self.assertEqual(prob_s["text"], prob_ns["choices"][0]["message"]["content"])
            self.assertEqual(prob_s["usage"], prob_ns["usage"])

            # Verify default greedy sampling restored cleanly on subsequent request
            p_def = {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "What is 6 multiplied by 7? Answer concisely."}],
            }
            st_d1, _, def_ns = _http_json(port, "POST", "/v1/chat/completions", p_def)
            self.assertEqual(st_d1, 200)
            self.assertEqual(def_ns["choices"][0]["message"]["content"], "42")

            # 5. Unsupported parameter rejections + pre-header streaming error
            unsupported_cases = [
                ("repeat_penalty_1.2", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "hi"}], "repeat_penalty": 1.2}, 400),
                ("logit_bias", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "hi"}], "logit_bias": {"1": 5}}, 400),
                ("presence_penalty_0.5", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "hi"}], "presence_penalty": 0.5}, 400),
                ("stream_options_bad_type", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "hi"}], "stream": True, "stream_options": "bad"}, 400),
                ("stream_unknown_model_pre_header", {"model": "nonexistent", "messages": [{"role": "user", "content": "hi"}], "stream": True}, 404),
            ]
            rej_records = []
            for label, payload, exp_st in unsupported_cases:
                st_u, ct_u, err_u = _http_json(port, "POST", "/v1/chat/completions", payload)
                self.assertEqual(st_u, exp_st, f"{label}: {st_u} {err_u}")
                self.assertIn("application/json", ct_u)
                self.assertIn("error", err_u)
                rej_records.append({"case": label, "status": st_u, "code": err_u["error"]["code"]})

            proc.send_signal(signal.SIGINT)
            out, err = proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0, f"out={out!r} err={err!r}")
            self.assertIn("server shutdown complete", out)

            type(self).streaming_ev["qwen35_08b"] = {
                "incremental_stream": {
                    "content_chunk_count": len(s_res["content_deltas"]),
                    "t_first_content_s": round(s_res["t_first_content"], 4),
                    "t_last_content_s": round(s_res["t_last_content"], 4),
                    "t_done_s": round(s_res["t_done"], 4),
                    "stream_window_s": round(s_res["t_done"] - s_res["t_first_content"], 4),
                    "text": s_res["text"],
                    "usage": s_res["usage"],
                    "finish_reason": s_res["finish_reason"],
                    "parity_exact": True,
                },
                "unicode_stream": {
                    "text": u_s["text"],
                    "content_chunk_count": len(u_s["content_deltas"]),
                    "usage": u_s["usage"],
                    "parity_exact": True,
                },
                "stop_stream": {
                    "stop": ["Mercury"],
                    "text": st_s["text"],
                    "finish_reason": st_s["finish_reason"],
                    "usage": st_s["usage"],
                    "parity_exact": True,
                },
            }
            type(self).sampling_ev = {
                "assignment": "010B.2",
                "model": "qwen35-0.8b",
                "seeded_probabilistic_parity": {
                    "params": {"temperature": 0.8, "top_p": 0.9, "top_k": 40, "seed": 12345, "max_tokens": 12},
                    "text": prob_s["text"],
                    "usage": prob_s["usage"],
                    "stream_vs_nonstream_exact": True,
                },
                "post_override_default_restored": {
                    "prompt": "What is 6 multiplied by 7? Answer concisely.",
                    "content": def_ns["choices"][0]["message"]["content"],
                    "restored_greedy_exact": True,
                },
                "unsupported_rejections": rej_records,
            }
        finally:
            self.tracker.cleanup_owned(kill=True)
            _close_proc(proc)

    def test_qwen35_08b_disconnect_cancellation_recovery_and_sigterm(self):
        self.assertTrue(Path(QWEN08B_PATH).exists(), f"Missing {QWEN08B_PATH}")
        proc, port, _ = self._start_server("qwen35-0.8b", context=512, extra_args=["--max-tokens", "48"])
        try:
            # 1. Disconnect immediately before generation starts
            s1 = _raw_post_stream_request(port, {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "Count from 1 to 100 slowly."}],
                "stream": True,
                "max_tokens": 32,
            })
            s1.close()
            time.sleep(0.15)
            st_h1, _, h1 = _http_json(port, "GET", "/health")
            self.assertEqual(st_h1, 200)
            self.assertEqual(h1["status"], "ok")

            # 2. Disconnect during active streaming generation
            t0 = time.monotonic()
            s2 = _raw_post_stream_request(port, {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "Write a long paragraph explaining how compilers optimize loops."}],
                "stream": True,
                "max_tokens": 48,
            })
            f2 = s2.makefile("rb")
            seen_chunks = []
            while len(seen_chunks) < 5:
                line = f2.readline()
                if not line:
                    break
                ln = line.decode("utf-8", errors="replace").strip()
                if ln.startswith("data: "):
                    seen_chunks.append(ln[6:])
            f2.close()
            s2.close()
            cancel_elapsed = time.monotonic() - t0
            self.assertGreaterEqual(len(seen_chunks), 3)

            # Wait briefly for server to exit generation loop & clean up, then check /health
            time.sleep(0.3)
            st_h2, _, h2 = _http_json(port, "GET", "/health")
            self.assertEqual(st_h2, 200)
            self.assertLess(h2["model"]["context"]["used"], 40, "Cancelled generation should stop before max_tokens=48")

            # 3. Recovery inference after cancellation
            st_rec, _, rec = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "What is 6 multiplied by 7? Answer concisely."}],
                "temperature": 0,
                "max_tokens": 16,
            })
            self.assertEqual(st_rec, 200)
            self.assertEqual(rec["choices"][0]["message"]["content"], "42")
            self.assertTrue(rec["x_fb"]["replayed"])
            self.assertEqual(rec["x_fb"]["replay_reason"], "state-invalidated")
            self.assertEqual(rec["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # 4. Cancel another active stream, then SIGTERM server
            s3 = _raw_post_stream_request(port, {
                "model": "qwen35-0.8b",
                "messages": [{"role": "user", "content": "Write another long story about stars and galaxies."}],
                "stream": True,
                "max_tokens": 48,
            })
            f3 = s3.makefile("rb")
            for _ in range(4):
                f3.readline()
            f3.close()
            s3.close()
            time.sleep(0.2)
            proc.send_signal(signal.SIGTERM)
            out, err = proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0, f"out={out!r} err={err!r}")
            self.assertIn("server shutdown complete", out)

            type(self).cancellation_ev = {
                "assignment": "010B.2",
                "model": "qwen35-0.8b",
                "disconnect_before_generation": {"health_status_after": st_h1, "recovered": True},
                "disconnect_during_generation": {
                    "chunks_read_before_close": len(seen_chunks),
                    "elapsed_until_close_s": round(cancel_elapsed, 4),
                    "health_status_after": st_h2,
                    "context_used_after": h2["model"]["context"]["used"],
                },
                "recovery_after_cancellation": {
                    "status": st_rec,
                    "content": rec["choices"][0]["message"]["content"],
                    "replayed": rec["x_fb"]["replayed"],
                    "replay_reason": rec["x_fb"]["replay_reason"],
                    "cached_tokens": rec["usage"]["prompt_tokens_details"]["cached_tokens"],
                },
                "sigterm_after_cancelled_stream": {
                    "returncode": proc.returncode,
                    "shutdown_banner_present": "server shutdown complete" in out,
                },
            }
        finally:
            self.tracker.cleanup_owned(kill=True)
            _close_proc(proc)

    def test_qwen35_08b_complete_logit_numerical_equivalence(self):
        self.assertTrue(Path(QWEN08B_PATH).exists(), f"Missing {QWEN08B_PATH}")
        tmp_dir = ROOT / "build" / "tmp" / "010b2" / "logits"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path_a = tmp_dir / "direct.f32"
        path_b = tmp_dir / "server_stream.f32"
        path_c = tmp_dir / "post_cancel.f32"

        # Listen for server streaming hooks to write real SSE frames
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(2)
        srv.settimeout(45.0)
        port = srv.getsockname()[1]

        def _drain_srv():
            for _ in range(3):
                try:
                    c, _ = srv.accept()
                except OSError:
                    break
                with c:
                    while c.recv(4096):
                        pass

        import threading
        t = threading.Thread(target=_drain_srv, daemon=True)
        t.start()

        forth = f"""
require tools/server/api.fs
: connect-cap ( -- sfd )
  {port} AF_INET port+family
  $7f000001 htonl sockaddr-tmp sin_addr l!
  new-socket dup ?ior {{ s }}
  s sockaddr-tmp sockaddr_in4 connect ?ior
  s ;
: save-logits ( a u -- )
  w/o bin create-file throw {{ fh }}
  cgen-logits-buf fb-model-vocab 4 * fh write-file throw
  fh close-file throw ;
: dump-toks ( -- )
  fb-last-token-count 0 ?do
    i 0> if [char] , emit then
    i fb-last-token-id 0 .r
  loop ;
: setup-prompt ( -- ids np )
  chat-init
  api-apply-serializer-settings
  0 s" What is 6 multiplied by 7? Answer concisely." chat-add
  chat-build-alloc {{ pbuf plen | ids np }}
  plen 16 + cells allocate throw to ids
  pbuf plen ids plen 16 + fb-tokenize to np
  pbuf free drop
  ids np ;
: run-logits-check ( -- )
  cfg-init
  s" qwen35-0.8b" dup cfg-model-len ! cfg-model swap cmove
  api-fill-alias
  1 cfg-workers !  1 cfg-batch !  1 cfg-reuse !  512 cfg-context !
  api-apply-exec-config
  api-load-model
  fb-sampler-greedy
  \\ (A) Direct engine fresh generation
  setup-prompt {{ ids1 np1 }}
  ids1 np1 8 fb-generate-tokens drop
  ids1 free drop
  cr ." TOKS_A=" dump-toks cr
  s" {path_a}" save-logits
  \\ (B) Server streaming hooks (reset first for matched fresh baseline)
  fb-reset
  connect-cap {{ sfd }}
  gq-install-hooks
  gq-make-id  1700000000 gq-created !
  0 gq-stop-requested !  0 gq-stop-at !  0 gq-transport-dead !
  0 gq-flushed !  0 gq-nstops !  0 gq-max-stop-len !
  gq-out sbuf-reset
  sfd gq-fd !  1 gq-stream !
  sfd sse-head drop  sfd gq-sse-role drop
  setup-prompt {{ ids2 np2 }}
  ids2 np2 8 fb-generate-tokens-incremental drop
  gq-flush-tail
  ids2 free drop
  s" stop" gq-sse-final drop  sfd sse-done drop  sfd fd-close
  cr ." TOKS_B=" dump-toks cr
  s" {path_b}" save-logits
  \\ (C) Simulated cancelled stream -> fb-invalidate -> recovery generation
  connect-cap {{ sfd2 }}
  gq-make-id  0 gq-stop-requested !  0 gq-transport-dead !  0 gq-flushed !
  gq-out sbuf-reset  sfd2 gq-fd !  1 gq-stream !
  sfd2 sse-head drop  sfd2 gq-sse-role drop
  sfd2 fd-close
  fb-invalidate
  connect-cap {{ sfd3 }}
  0 gq-stop-requested !  0 gq-transport-dead !  0 gq-flushed !
  gq-out sbuf-reset  sfd3 gq-fd !  0 gq-stream !
  setup-prompt {{ ids3 np3 }}
  ids3 np3 8 fb-generate-tokens-incremental drop
  ids3 free drop
  sfd3 fd-close
  cr ." TOKS_C=" dump-toks cr
  s" {path_c}" save-logits
  fb-close ;
run-logits-check
bye
"""
        proc = subprocess.Popen(
            [GFORTH, "-e", forth],
            cwd=ROOT, env=_server_env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
        )
        self.tracker.record_child(proc.pid, task="logit-parity-qwen08b")
        try:
            out, err = proc.communicate(timeout=90.0)
        finally:
            srv.close()
            t.join(timeout=5.0)
            self.tracker.cleanup_owned(kill=True)
            _close_proc(proc)
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{out}\nSTDERR:\n{err}")

        toks = {}
        for ln in out.splitlines():
            for k in ("TOKS_A=", "TOKS_B=", "TOKS_C="):
                if ln.startswith(k):
                    toks[k[:-1]] = [int(x) for x in ln.split("=", 1)[1].strip().split(",") if x]
        self.assertEqual(toks["TOKS_A"], toks["TOKS_B"])
        self.assertEqual(toks["TOKS_A"], toks["TOKS_C"])

        ba = path_a.read_bytes()
        bb = path_b.read_bytes()
        bc = path_c.read_bytes()
        self.assertEqual(len(ba), 248320 * 4)
        self.assertEqual(ba, bb)
        self.assertEqual(ba, bc)
        fa = struct.unpack(f"<{len(ba)//4}f", ba)
        fb = struct.unpack(f"<{len(bb)//4}f", bb)
        fc = struct.unpack(f"<{len(bc)//4}f", bc)
        max_ab = max(abs(x - y) for x, y in zip(fa, fb))
        max_ac = max(abs(x - y) for x, y in zip(fa, fc))
        self.assertEqual(max_ab, 0.0)
        self.assertEqual(max_ac, 0.0)
        sha = hashlib.sha256(ba).hexdigest()
        type(self).numerical_ev = {
            "assignment": "010B.2",
            "model": "qwen35-0.8b",
            "vocab_size": len(fa),
            "logits_bytes": len(ba),
            "token_ids_direct": toks["TOKS_A"],
            "token_ids_server_stream": toks["TOKS_B"],
            "token_ids_post_cancel_recovery": toks["TOKS_C"],
            "sha256_direct": sha,
            "sha256_server_stream": hashlib.sha256(bb).hexdigest(),
            "sha256_post_cancel": hashlib.sha256(bc).hexdigest(),
            "max_abs_diff_stream_vs_direct": max_ab,
            "max_abs_diff_recovery_vs_direct": max_ac,
            "exact_bitwise_identical": True,
        }


if __name__ == "__main__":
    unittest.main(verbosity=2)
