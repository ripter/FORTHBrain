#!/usr/bin/env python3
"""FORTHBrain 010B.1 — Real-model inference & direct-engine parity tests."""
from __future__ import annotations

import base64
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
QWEN08B_PATH = str(fb_config.qwen08b_model())
SMOLLM2_PATH = str(ROOT / "build" / "models" / "SmolLM2-135M-Instruct-Q4_0.gguf")

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


def _http_json(port: int, method: str, path: str, body: bytes | None = None) -> tuple[int, dict]:
    url = f"http://127.0.0.1:{port}{path}"
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        with err:
            return err.code, json.loads(err.read().decode("utf-8"))


def _forth_str(s: str) -> str:
    """Encode an ASCII/UTF-8 string safely as Forth s\" ...\" literal."""
    out = []
    for b in s.encode("utf-8"):
        if b == 34:
            out.append('\\"')
        elif b == 92:
            out.append("\\\\")
        elif b == 10:
            out.append("\\n")
        elif b == 13:
            out.append("\\r")
        elif 32 <= b < 127:
            out.append(chr(b))
        else:
            out.append(f"\\x{b:02x}")
    return f's\\" {"".join(out)}"'


def _run_direct_engine(
    tracker: bench_pids.OwnedProcessTracker,
    model_path: str,
    is_qwen: bool,
    cases: list[dict],
    context: int = 512,
) -> list[dict]:
    """Run direct engine inference (forthbrain.fs + src/chat-session.fs) on matched cases."""
    role_map = {"user": 0, "assistant": 1, "system": 2, "developer": 2}
    case_words = []
    for idx, c in enumerate(cases):
        adds = []
        for m in c["messages"]:
            r = role_map[m["role"]]
            adds.append(f"  {r} {_forth_str(m['content'])} chat-add")
        case_words.append(f"""
: run-case-{idx} ( -- )
  chat-init
{chr(10).join(adds)}
  {c['max_tokens']} run-one
  ." CASE|{idx}|" fb-last-prompt-tokens . ." |" fb-last-token-count . ." |"
  out-buf out-len @ emit-hex ." |" emit-toks cr ;
""")
    run_calls = "\n".join(f"run-case-{i}" for i in range(len(cases)))
    profile_line = "fb-use-precision" if is_qwen else ""

    forth_script = f"""
s" sh tools/cli/ensure-gforth-libcc.sh >/dev/null 2>&1" system
require forthbrain.fs
require src/chat-session.fs
Create out-buf 65536 allot
Variable out-len
: dir-emit ( a u -- )
  {{ a u }}
  out-len @ u + 65536 > if s" overflow" exception throw then
  a out-buf out-len @ + u move
  u out-len +! ;
: emit-hex ( a u -- )
  {{ a u }}
  u 0 ?do
    a i + c@ dup 4 rshift dup 10 < if [char] 0 + else 10 - [char] a + then emit
    15 and dup 10 < if [char] 0 + else 10 - [char] a + then emit
  loop ;
: emit-toks ( -- )
  fb-last-token-count 0 ?do
    i 0> if [char] , emit then
    i fb-last-token-id 0 .r
  loop ;
: run-one ( max-new -- )
  {{ maxn | pbuf plen ids np }}
  0 out-len !
  chat-build-alloc to plen to pbuf
  plen 16 + cells allocate throw to ids
  pbuf plen ids plen 16 + fb-tokenize to np
  ids np fb-context-capacity np - 1+ 0 max maxn min fb-generate-tokens drop
  ids free drop
  pbuf free drop ;
fb-use-auto
1 fb-set-workers
1 fb-set-batch-size
1 fb-set-state-reuse
{_forth_str(model_path)} {context} fb-load
{profile_line}
fb-sampler-greedy
fb-chat-template chat-select-template drop
' dir-emit fb-set-emit
1 fb-set-stream
{chr(10).join(case_words)}
{run_calls}
fb-close
bye
"""
    env = os.environ.copy()
    env.setdefault("FORTHBRAIN_LIBDIR", "build")
    env.setdefault("XDG_CACHE_HOME", str(ROOT / "build" / "gforth-cache-010b"))
    env.setdefault("TERM", "dumb")
    proc = subprocess.Popen(
        [GFORTH, "-e", forth_script],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    tracker.record_child(proc.pid, task="direct-engine-parity")
    try:
        out, err = proc.communicate(timeout=90.0)
    finally:
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    if proc.returncode != 0:
        raise AssertionError(f"Direct engine failed rc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}")

    parsed = []
    for line in out.splitlines():
        if line.startswith("CASE|"):
            _, idx_s, pt_s, ct_s, hex_s, toks_s = line.split("|", 5)
            content = bytes.fromhex(hex_s.strip()).decode("utf-8")
            toks = [int(t) for t in toks_s.strip().split(",") if t.strip()]
            parsed.append({
                "index": int(idx_s),
                "prompt_tokens": int(pt_s),
                "completion_tokens": int(ct_s),
                "content": content,
                "token_ids": toks,
            })
    assert len(parsed) == len(cases), f"Expected {len(cases)} direct results, got {len(parsed)}\n{out}"
    return parsed


class TestServerInference010B1(unittest.TestCase):
    def setUp(self):
        self.pid_dir = bench_pids.pid_dir_for("010b1", ROOT)
        self.tracker = bench_pids.OwnedProcessTracker(self.pid_dir, task="test_server_inference_010b1")
        self.tracker.record_own()

    def tearDown(self):
        self.tracker.cleanup_owned(kill=True)
        self.tracker.remove_own()

    def _start_server(self, model_arg: str, context: int = 512) -> tuple[subprocess.Popen, int, str]:
        port = _pick_port()
        env = os.environ.copy()
        env.setdefault("FORTHBRAIN_LIBDIR", "build")
        env.setdefault("XDG_CACHE_HOME", str(ROOT / "build" / "gforth-cache-010b"))
        env.setdefault("TERM", "dumb")
        fb_config.apply_model_env(env)
        cmd = [
            GFORTH, "server.fs",
            "--model", model_arg,
            "--port", str(port),
            "--context", str(context),
            "--temperature", "0",
            "--max-tokens", "16",
        ]
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
        )
        tracker_task = f"server-{model_arg}"
        self.tracker.record_child(proc.pid, task=tracker_task)
        banner = _wait_banner(proc)
        return proc, port, banner

    def test_smollm2_smoke_and_parity(self):
        fb_config.require_smollm2()
        proc, port, _ = self._start_server("smollm2", context=256)
        case = {
            "messages": [{"role": "user", "content": "Reply with one short sentence about Forth."}],
            "max_tokens": 12,
        }
        try:
            st, r = _http_json(port, "POST", "/v1/chat/completions", json.dumps({
                "model": "smollm2",
                "messages": case["messages"],
                "temperature": 0,
                "max_tokens": case["max_tokens"],
            }).encode())
            self.assertEqual(st, 200, r)
            self.assertGreaterEqual(r["usage"]["completion_tokens"], 2)
            proc.send_signal(signal.SIGINT)
            out, _ = proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0)
            self.assertIn("server shutdown complete", out)
        finally:
            self.tracker.cleanup_owned(kill=True)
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

        direct = _run_direct_engine(self.tracker, SMOLLM2_PATH, is_qwen=False, cases=[case], context=256)[0]
        self.assertEqual(r["choices"][0]["message"]["content"], direct["content"])
        self.assertEqual(r["usage"]["prompt_tokens"], direct["prompt_tokens"])
        self.assertEqual(r["usage"]["completion_tokens"], direct["completion_tokens"])

    def test_qwen35_08b_repeated_requests_isolation_and_parity(self):
        fb_config.require_qwen08b()
        proc, port, banner = self._start_server("qwen35-0.8b", context=512)
        evidence = {"model": "qwen35-0.8b", "model_path": QWEN08B_PATH, "banner": banner, "requests": []}

        c_single = {
            "name": "single_turn_1",
            "messages": [{"role": "user", "content": "What is 6 multiplied by 7? Answer concisely."}],
            "max_tokens": 16,
        }
        c_second = {
            "name": "single_turn_2",
            "messages": [{"role": "user", "content": "Name the planet closest to the Sun in one sentence."}],
            "max_tokens": 16,
        }
        c_multiturn = {
            "name": "multi_turn",
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Remember the codeword: COBALT."},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "What was the codeword?"},
            ],
            "max_tokens": 16,
        }
        c_unrelated = {
            "name": "unrelated_after_multiturn",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "max_tokens": 16,
        }
        c_recovery = {
            "name": "post_malformed_recovery",
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 8,
        }

        try:
            # Repeated /health and /v1/models
            for i in range(2):
                st, h = _http_json(port, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertEqual(h["status"], "ok")
                self.assertEqual(h["model"]["config"], "qwen35-0.8b")
                evidence["requests"].append({"step": f"health_{i+1}", "status": st, "model": h["model"]})

                st, m = _http_json(port, "GET", "/v1/models")
                self.assertEqual(st, 200)
                self.assertEqual(m["data"][0]["id"], "qwen35-0.8b")
                evidence["requests"].append({"step": f"models_{i+1}", "status": st, "id": m["data"][0]["id"]})

            server_responses: dict[str, dict] = {}
            for case in [c_single, c_second, c_multiturn, c_unrelated]:
                st, resp = _http_json(port, "POST", "/v1/chat/completions", json.dumps({
                    "model": "qwen35-0.8b",
                    "messages": case["messages"],
                    "temperature": 0,
                    "max_tokens": case["max_tokens"],
                }).encode())
                self.assertEqual(st, 200, f"{case['name']}: {st} {resp}")
                self.assertEqual(resp["object"], "chat.completion")
                self.assertEqual(resp["model"], "qwen35-0.8b")
                msg = resp["choices"][0]["message"]
                self.assertEqual(msg["role"], "assistant")
                self.assertTrue(len(msg["content"]) > 0, resp)
                usage = resp["usage"]
                self.assertGreaterEqual(usage["completion_tokens"], 2)
                self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])
                server_responses[case["name"]] = resp
                evidence["requests"].append({
                    "step": case["name"],
                    "status": st,
                    "content": msg["content"],
                    "finish_reason": resp["choices"][0]["finish_reason"],
                    "usage": usage,
                    "x_fb": resp.get("x_fb"),
                })

            # Verify multi-turn recalled COBALT and unrelated did not reuse multi-turn KV state
            self.assertIn("COBALT", server_responses["multi_turn"]["choices"][0]["message"]["content"].upper())
            unrel_resp = server_responses["unrelated_after_multiturn"]
            self.assertTrue(unrel_resp["x_fb"]["replayed"])
            self.assertEqual(unrel_resp["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertEqual(unrel_resp["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertNotIn("COBALT", unrel_resp["choices"][0]["message"]["content"].upper())

            # Malformed JSON, unknown model, bad raw HTTP -> server survives and serves valid completion
            st_bad, err_bad = _http_json(port, "POST", "/v1/chat/completions", b"{bad")
            self.assertEqual(st_bad, 400)
            st_unk, err_unk = _http_json(port, "POST", "/v1/chat/completions", json.dumps({
                "model": "nonexistent",
                "messages": [{"role": "user", "content": "hi"}],
            }).encode())
            self.assertEqual(st_unk, 404)
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
                s.sendall(b"BAD\r\n\r\n")
                chunks = []
                while True:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
                raw = b"".join(chunks).decode("utf-8", errors="replace")
            self.assertIn("400 Bad Request", raw)

            st_rec, resp_rec = _http_json(port, "POST", "/v1/chat/completions", json.dumps({
                "model": "qwen35-0.8b",
                "messages": c_recovery["messages"],
                "temperature": 0,
                "max_tokens": c_recovery["max_tokens"],
            }).encode())
            self.assertEqual(st_rec, 200, resp_rec)
            self.assertGreaterEqual(resp_rec["usage"]["completion_tokens"], 2)
            evidence["requests"].append({
                "step": "malformed_then_valid",
                "bad_json_status": st_bad,
                "unknown_model_status": st_unk,
                "recovery_status": st_rec,
                "recovery_content": resp_rec["choices"][0]["message"]["content"],
                "recovery_usage": resp_rec["usage"],
            })

            # Clean SIGINT shutdown
            proc.send_signal(signal.SIGINT)
            out, err_s = proc.communicate(timeout=20.0)
            self.assertEqual(proc.returncode, 0, f"out={out!r} err={err_s!r}")
            self.assertIn("server shutdown complete", out)
            evidence["clean_shutdown"] = {"returncode": proc.returncode, "marker_present": True}
        finally:
            self.tracker.cleanup_owned(kill=True)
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

        # Direct engine numerical parity for single-turn, multi-turn, and unrelated
        parity_cases = [c_single, c_multiturn, c_unrelated]
        direct_results = _run_direct_engine(self.tracker, QWEN08B_PATH, is_qwen=True, cases=parity_cases, context=512)
        parity_records = []
        for case, direct in zip(parity_cases, direct_results):
            srv = server_responses[case["name"]]
            srv_content = srv["choices"][0]["message"]["content"]
            srv_pt = srv["usage"]["prompt_tokens"]
            srv_ct = srv["usage"]["completion_tokens"]
            self.assertEqual(srv_content, direct["content"], f"Content mismatch on {case['name']}")
            self.assertEqual(srv_pt, direct["prompt_tokens"], f"prompt_tokens mismatch on {case['name']}")
            self.assertEqual(srv_ct, direct["completion_tokens"], f"completion_tokens mismatch on {case['name']}")
            parity_records.append({
                "case": case["name"],
                "server_content": srv_content,
                "direct_content": direct["content"],
                "content_byte_identical": srv_content == direct["content"],
                "prompt_tokens": srv_pt,
                "completion_tokens": srv_ct,
                "direct_token_ids": direct["token_ids"],
                "token_counts_exact_match": True,
            })
        evidence["numerical_parity"] = parity_records

        out_path = os.environ.get("FORTHBRAIN_INFERENCE_EVIDENCE_OUT")
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
