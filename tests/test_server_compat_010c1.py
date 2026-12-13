#!/usr/bin/env python3
"""FORTHBrain 010C.1 — SillyTavern conversation compatibility, editing workflows,
request stats observability, and complete-logit numerical equivalence tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


import httpx
import requests

ROOT = Path(__file__).resolve().parent.parent
GFORTH = fb_config.resolve_gforth(fast=True)
LAUNCHER = str(ROOT / "tools" / "server" / "run-server.sh")
CONTINUE_NUDGE = "[Continue your last message without repeating its original content.]"

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["TERM"] = "dumb"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-010b")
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


def _stream_chat(base_url: str, payload: dict) -> dict:
    req = dict(payload)
    req["stream"] = True
    req["stream_options"] = {"include_usage": True}
    chunks = []
    finish_reason = None
    usage = None
    x_fb = None
    with httpx.Client(timeout=60.0) as client:
        with client.stream("POST", f"{base_url}/chat/completions", json=req) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")
                return {"status": resp.status_code, "error": json.loads(body)}
            for ln in resp.iter_lines():
                if not ln or not ln.startswith("data: "):
                    continue
                data = ln[6:]
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("choices"):
                    c0 = ev["choices"][0]
                    d = c0.get("delta", {})
                    if "content" in d:
                        chunks.append(d["content"])
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                if "usage" in ev:
                    usage = ev["usage"]
                if "x_fb" in ev:
                    x_fb = ev["x_fb"]
    return {
        "status": 200,
        "content": "".join(chunks),
        "finish_reason": finish_reason,
        "usage": usage,
        "x_fb": x_fb,
    }


class TestServerCompat010C1(unittest.TestCase):
    workflow_ev: dict = {}
    numerical_ev: dict = {}

    def setUp(self):
        self.pid_dir = bench_pids.pid_dir_for("010c1", ROOT)
        self.tracker = bench_pids.OwnedProcessTracker(self.pid_dir, task="test_server_compat_010c1")
        self.tracker.record_own()

    def tearDown(self):
        self.tracker.cleanup_owned(kill=True)
        self.tracker.remove_own()

    def _start_server(self, args: list[str]) -> tuple[subprocess.Popen, int, str]:
        port = _pick_port()
        cmd = [LAUNCHER, "--port", str(port)] + args
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.tracker.record_child(proc.pid, task="compat-server")
        banner = _wait_banner(proc)
        return proc, port, banner

    def test_01_forth_serializers_and_jinja_parity(self):
        from jinja2 import Environment, StrictUndefined

        proc = subprocess.run(
            [GFORTH, str(ROOT / "tests" / "chat-compat-010c1.fs")],
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = proc.stdout
        self.assertIn("STACK_BALANCE=1", out)
        self.assertIn("LARGE_LEADING_OK=1", out)
        self.assertIn("Q08_NO_USER_CONTINUE_REJECT=1", out)
        self.assertIn("Q08_MULTI_SYS_REJECT=1", out)
        self.assertIn("COMPAT_010C1_DONE", out)

        cases: dict[str, bytes] = {}
        for line in out.splitlines():
            m = re.match(r"CASE=(\S+)\s+LEN=(\d+)\s+HEX=([0-9a-fA-F]+)", line)
            if m:
                raw = bytes.fromhex(m.group(3))
                self.assertEqual(len(raw), int(m.group(2)), m.group(1))
                cases[m.group(1)] = raw

        # SmolLM2 must match native Jinja2 template byte-for-byte even with interspersed system turns.
        je = Environment(undefined=StrictUndefined)
        smol_tmpl = je.from_string((ROOT / "chat/templates/smollm2.txt").read_text())
        self.assertEqual(
            cases["smol-interspersed"].decode("utf-8"),
            smol_tmpl.render(
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant named SmolLM, trained by Hugging Face"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "system", "content": "[Author's Note: terse.]"},
                    {"role": "user", "content": "u2"},
                ],
                add_generation_prompt=True,
            ),
        )
        self.assertEqual(
            cases["smol-greeting-continue"].decode("utf-8"),
            smol_tmpl.render(
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant named SmolLM, trained by Hugging Face"},
                    {"role": "system", "content": "Card sys"},
                    {"role": "assistant", "content": "Edited greeting."},
                    {"role": "system", "content": CONTINUE_NUDGE},
                ],
                add_generation_prompt=True,
            ),
        )

        # Qwen3.8-27B in-place ChatML expectations:
        self.assertEqual(
            cases["q27-interspersed"].decode("utf-8"),
            "<|im_start|>system\nCard sys<|im_end|>\n"
            "<|im_start|>user\nu1<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\na1<|im_end|>\n"
            "<|im_start|>system\n[Author's Note: terse.]<|im_end|>\n"
            "<|im_start|>user\nu2<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(
            cases["q27-continue"].decode("utf-8"),
            "<|im_start|>system\nCard sys<|im_end|>\n"
            "<|im_start|>user\nu1<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\na1-edited<|im_end|>\n"
            f"<|im_start|>system\n{CONTINUE_NUDGE}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(
            cases["q27-greeting-continue"].decode("utf-8"),
            "<|im_start|>system\nCard sys<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\nGreeting edited.<|im_end|>\n"
            f"<|im_start|>system\n{CONTINUE_NUDGE}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(
            cases["q27-dev-interspersed"].decode("utf-8"),
            "<|im_start|>system\nSys 1\nDev 2<|im_end|>\n"
            "<|im_start|>user\nu1<|im_end|>\n"
            "<|im_start|>system\nDev mid<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(
            cases["q08-continue"].decode("utf-8"),
            "<|im_start|>system\nCard sys<|im_end|>\n"
            "<|im_start|>user\nu1<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\na1-edited<|im_end|>\n"
            f"<|im_start|>system\n{CONTINUE_NUDGE}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

    def test_02_editing_workflows_and_stats_logging_qwen38_serializer(self):
        fb_config.require_qwen08b()
        canary = "PRIVATE_CANARY_CARD_998123"
        card_block_1 = (
            f"System persona ({canary}): You are Elena, a concise archivist in a mountain observatory. "
            + ("Background lore: starlight calibrations and copper astrolabes. " * 20)
        )
        card_block_2 = "Character personality: calm, precise, answers in one short sentence."
        card_block_3 = "Scenario: Evening shift at the observatory console."
        assert len(card_block_1) + len(card_block_2) + len(card_block_3) > 1200

        proc, port, banner = self._start_server([
            "--model", "qwen35-0.8b",
            "--workers", "8",
            "--batch", "8",
            "--context", "1024",
            "--temperature", "0",
            "--max-tokens", "12",
            "--thinking", "off",
            "--preserve", "on",
            "--chat-serializer", "qwen38-27b",
            "--log-stats",
        ])
        self.assertIn("request stats: on", banner)
        base = f"http://127.0.0.1:{port}/v1"
        results = {}
        try:
            def post_ns(msgs, max_tok=10):
                r = requests.post(
                    f"{base}/chat/completions",
                    json={"model": "qwen35-0.8b", "messages": msgs, "temperature": 0, "max_tokens": max_tok},
                    timeout=30.0,
                )
                self.assertEqual(r.status_code, 200, r.text)
                return r.json()

            # 1. Ordinary multi-turn conversation with >1.2 KiB multi-block synthetic card
            m_t1 = [
                {"role": "system", "content": card_block_1},
                {"role": "system", "content": card_block_2},
                {"role": "developer", "content": card_block_3},
                {"role": "user", "content": "Remember the codeword COBALT. Reply only OK."},
            ]
            r_t1 = post_ns(m_t1, 8)
            a1 = r_t1["choices"][0]["message"]["content"]
            results["t1_large_card"] = r_t1["x_fb"]

            m_t2 = m_t1 + [
                {"role": "assistant", "content": a1},
                {"role": "user", "content": "What is 6 multiplied by 7? Reply with just the number."},
            ]
            r_t2 = post_ns(m_t2, 8)
            a2 = r_t2["choices"][0]["message"]["content"]
            self.assertFalse(r_t2["x_fb"]["replayed"])
            self.assertGreater(r_t2["x_fb"]["reused_tokens"], 0)
            results["t2_growing_reuse"] = r_t2["x_fb"]

            # 2. Edit an earlier user message -> prefix-mismatch replay
            m_edit_u = [
                {"role": "system", "content": card_block_1},
                {"role": "system", "content": card_block_2},
                {"role": "developer", "content": card_block_3},
                {"role": "user", "content": "Remember the codeword AMBER. Reply only OK."},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": "What was the codeword? Reply with one word."},
            ]
            r_edit_u = post_ns(m_edit_u, 8)
            self.assertTrue(r_edit_u["x_fb"]["replayed"])
            self.assertEqual(r_edit_u["x_fb"]["replay_reason"], "prefix-mismatch")
            results["edit_earlier_user"] = r_edit_u["x_fb"]

            # 3. Edit an earlier assistant message -> prefix-mismatch replay
            m_edit_a = [
                {"role": "system", "content": card_block_1},
                {"role": "system", "content": card_block_2},
                {"role": "developer", "content": card_block_3},
                {"role": "user", "content": "Remember the codeword AMBER. Reply only OK."},
                {"role": "assistant", "content": "Understood, AMBER noted."},
                {"role": "user", "content": "What was the codeword? Reply with one word."},
            ]
            r_edit_a = post_ns(m_edit_a, 8)
            self.assertTrue(r_edit_a["x_fb"]["replayed"])
            self.assertEqual(r_edit_a["x_fb"]["replay_reason"], "prefix-mismatch")
            results["edit_earlier_assistant"] = r_edit_a["x_fb"]

            # 4. Edit most recent message -> prefix-mismatch replay
            m_edit_last = [
                {"role": "system", "content": card_block_1},
                {"role": "system", "content": card_block_2},
                {"role": "developer", "content": card_block_3},
                {"role": "user", "content": "Remember the codeword AMBER. Reply only OK."},
                {"role": "assistant", "content": "Understood, AMBER noted."},
                {"role": "user", "content": "Say only READY."},
            ]
            r_edit_last = post_ns(m_edit_last, 8)
            self.assertTrue(r_edit_last["x_fb"]["replayed"])
            self.assertEqual(r_edit_last["x_fb"]["replay_reason"], "prefix-mismatch")
            results["edit_latest_message"] = r_edit_last["x_fb"]

            # 5. Delete messages (shortened history)
            r_del = post_ns(m_t1, 8)
            self.assertTrue(r_del["x_fb"]["replayed"])
            results["delete_messages"] = r_del["x_fb"]

            # 6. Regenerate assistant response (deterministic under temperature=0)
            r_regen = post_ns(m_t1, 8)
            self.assertEqual(r_regen["choices"][0]["message"]["content"], r_del["choices"][0]["message"]["content"])
            results["regenerate"] = {"reply": r_regen["choices"][0]["message"]["content"], "x_fb": r_regen["x_fb"]}

            # 7. Continue after edited assistant response (non-streaming & streaming)
            m_continue_base = m_t1 + [{"role": "assistant", "content": "Let me count the stars:"}]
            m_continue = m_continue_base + [{"role": "system", "content": CONTINUE_NUDGE}]
            r_cont_ns = post_ns(m_continue, 10)
            self.assertTrue(len(r_cont_ns["choices"][0]["message"]["content"]) > 0)
            r_cont_sse = _stream_chat(base, {"model": "qwen35-0.8b", "messages": m_continue, "temperature": 0, "max_tokens": 10})
            self.assertEqual(r_cont_sse["status"], 200)
            self.assertEqual(r_cont_sse["content"], r_cont_ns["choices"][0]["message"]["content"])
            results["continue_after_edit_ns"] = r_cont_ns["x_fb"]
            results["continue_after_edit_sse"] = r_cont_sse["x_fb"]

            # 7b. Greeting-only Continue (system card + edited assistant greeting + system Continue nudge)
            m_greet_cont = [
                {"role": "system", "content": card_block_1},
                {"role": "assistant", "content": "The dome opens slowly to the night sky."},
                {"role": "system", "content": CONTINUE_NUDGE},
            ]
            r_greet_sse = _stream_chat(base, {"model": "qwen35-0.8b", "messages": m_greet_cont, "temperature": 0, "max_tokens": 10})
            self.assertEqual(r_greet_sse["status"], 200)
            self.assertTrue(len(r_greet_sse["content"]) > 0)
            results["greeting_only_continue_sse"] = r_greet_sse["x_fb"]

            # 8. Contextual instruction injection:
            # 8a. Establish turn base, then append contextual system reminder after unchanged prefix -> REUSE!
            m_ctx_base = m_t1 + [{"role": "assistant", "content": a1}]
            r_ctx_1 = post_ns(m_ctx_base + [{"role": "user", "content": "First check: say READY."}], 6)
            m_ctx_2 = m_ctx_base + [
                {"role": "user", "content": "First check: say READY."},
                {"role": "assistant", "content": r_ctx_1["choices"][0]["message"]["content"]},
                {"role": "system", "content": "[Contextual Reminder: answer in uppercase.]"},
                {"role": "user", "content": "Say hello."},
            ]
            r_ctx_2 = _stream_chat(base, {"model": "qwen35-0.8b", "messages": m_ctx_2, "temperature": 0, "max_tokens": 8})
            self.assertEqual(r_ctx_2["status"], 200)
            self.assertFalse(r_ctx_2["x_fb"]["replayed"])
            self.assertGreater(r_ctx_2["x_fb"]["reused_tokens"], 0)
            results["contextual_append_reuse"] = r_ctx_2["x_fb"]

            # 8b. Author's Note injected mid-history (depth 2) -> prefix-mismatch replay
            m_an = m_ctx_base + [
                {"role": "developer", "content": "[Author's Note: mention brass gears.]"},
                {"role": "user", "content": "First check: say READY."},
                {"role": "assistant", "content": r_ctx_1["choices"][0]["message"]["content"]},
                {"role": "user", "content": "Say hello."},
            ]
            r_an = _stream_chat(base, {"model": "qwen35-0.8b", "messages": m_an, "temperature": 0, "max_tokens": 8})
            self.assertEqual(r_an["status"], 200)
            self.assertTrue(r_an["x_fb"]["replayed"])
            self.assertEqual(r_an["x_fb"]["replay_reason"], "prefix-mismatch")
            results["authors_note_mid_history"] = r_an["x_fb"]

            proc.send_signal(signal.SIGTERM)
            stdout_rest, stderr_rest = proc.communicate(timeout=15.0)
            self.assertEqual(proc.returncode, 0, stdout_rest + stderr_rest)

            # Verify --log-stats output lines and privacy canary
            self.assertNotIn(canary, stdout_rest)
            self.assertNotIn("COBALT", stdout_rest)
            self.assertNotIn("astrolabes", stdout_rest)
            stats_lines = [ln for ln in stdout_rest.splitlines() if ln.startswith("[stats] ")]
            self.assertGreaterEqual(len(stats_lines), 12)
            required_keys = [
                "id=", "stream=", "finish=", "prompt=", "reused=", "new=",
                "batch=", "prefill_ms=", "prompt_tps=", "ttft_ms=", "gen=", "gen_tps=", "replay=", "ctx=",
            ]
            for ln in stats_lines:
                for k in required_keys:
                    self.assertIn(k, ln, f"missing {k} in {ln}")
            results["stats_sample_lines"] = stats_lines[:3]
            type(self).workflow_ev["qwen35_08b_with_qwen38_serializer"] = results
        finally:
            _close_proc(proc)

    def test_03_qwen35_08b_native_serializer_diagnostics(self):
        fb_config.require_qwen08b()
        proc, port, _ = self._start_server([
            "--model", "qwen35-0.8b",
            "--workers", "8",
            "--batch", "8",
            "--context", "512",
            "--temperature", "0",
            "--max-tokens", "8",
        ])
        base = f"http://127.0.0.1:{port}/v1"
        try:
            # Interspersed Continue nudge with single leading system + user turn -> 200
            r_ok = requests.post(
                f"{base}/chat/completions",
                json={
                    "model": "qwen35-0.8b",
                    "messages": [
                        {"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Count 1 to 3."},
                        {"role": "assistant", "content": "1, 2"},
                        {"role": "system", "content": CONTINUE_NUDGE},
                    ],
                    "temperature": 0,
                    "max_tokens": 8,
                },
                timeout=30.0,
            )
            self.assertEqual(r_ok.status_code, 200, r_ok.text)

            # Multiple leading system messages -> accurate 400 diagnostic
            r_multi = requests.post(
                f"{base}/chat/completions",
                json={
                    "model": "qwen35-0.8b",
                    "messages": [
                        {"role": "system", "content": "Sys 1"},
                        {"role": "system", "content": "Sys 2"},
                        {"role": "user", "content": "Hi"},
                    ],
                    "max_tokens": 4,
                },
                timeout=15.0,
            )
            self.assertEqual(r_multi.status_code, 400)
            self.assertIn("multiple system messages", r_multi.json()["error"]["message"])

            # Greeting-only Continue (no user message) -> accurate 400 diagnostic
            r_nouser = requests.post(
                f"{base}/chat/completions",
                json={
                    "model": "qwen35-0.8b",
                    "messages": [
                        {"role": "system", "content": "Card"},
                        {"role": "assistant", "content": "Greeting."},
                        {"role": "system", "content": CONTINUE_NUDGE},
                    ],
                    "max_tokens": 4,
                },
                timeout=15.0,
            )
            self.assertEqual(r_nouser.status_code, 400)
            self.assertIn("requires a user message", r_nouser.json()["error"]["message"])

            type(self).workflow_ev["qwen35_08b_native_serializer"] = {
                "interspersed_continue_status": r_ok.status_code,
                "multi_leading_system_status": r_multi.status_code,
                "multi_leading_system_msg": r_multi.json()["error"]["message"],
                "no_user_continue_status": r_nouser.status_code,
                "no_user_continue_msg": r_nouser.json()["error"]["message"],
            }
            proc.send_signal(signal.SIGTERM)
            proc.communicate(timeout=15.0)
        finally:
            _close_proc(proc)

    def test_04_complete_logit_equivalence_08b(self):
        fb_config.require_qwen08b()
        tmp_dir = ROOT / "build" / "tmp" / "010c1" / "logit-probe-08b"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # Drain socket for api-chat-json output
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(16)
        drain_port = srv.getsockname()[1]

        def _drain():
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                with conn:
                    while conn.recv(65536):
                        pass

        t = threading.Thread(target=_drain, daemon=True)
        t.start()

        sys_msg = {"role": "system", "content": "You are a concise assistant."}
        u1 = {"role": "user", "content": "Remember COBALT. Reply only OK."}
        a1 = {"role": "assistant", "content": "OK"}
        a1_edited = {"role": "assistant", "content": "Let me start:"}
        cont_sys = {"role": "system", "content": CONTINUE_NUDGE}
        an_sys = {"role": "system", "content": "[Author's Note: be terse.]"}
        u2 = {"role": "user", "content": "Say READY."}

        def _req(msgs):
            return {"model": "qwen35-0.8b", "messages": msgs, "temperature": 0, "max_tokens": 8}

        payloads = {
            "base": _req([sys_msg, u1]),
            "append_ctx": _req([sys_msg, u1, a1, an_sys, u2]),
            "edit_continue": _req([sys_msg, u1, a1_edited, cont_sys]),
            "mid_an_inject": _req([sys_msg, an_sys, u1, a1, u2]),
        }
        req_files = {}
        for k, v in payloads.items():
            p = tmp_dir / f"req_{k}.json"
            p.write_text(json.dumps(v), encoding="utf-8")
            req_files[k] = p

        targets = ["append_ctx", "edit_continue", "mid_an_inject"]
        paths_api = {k: tmp_dir / f"{k}_api.bin" for k in targets}
        paths_fresh = {k: tmp_dir / f"{k}_fresh.bin" for k in targets}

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

  fb-reset
  s" {req_files['base']}" call-api-file
  s" {req_files['append_ctx']}" call-api-file    s" {paths_api['append_ctx']}" save-logits    s" append_ctx_api" report-case
  s" {req_files['edit_continue']}" call-api-file s" {paths_api['edit_continue']}" save-logits s" edit_continue_api" report-case
  s" {req_files['mid_an_inject']}" call-api-file s" {paths_api['mid_an_inject']}" save-logits s" mid_an_inject_api" report-case

  s" {req_files['append_ctx']}" call-fresh-file    s" {paths_fresh['append_ctx']}" save-logits    s" append_ctx_fresh" report-case
  s" {req_files['edit_continue']}" call-fresh-file s" {paths_fresh['edit_continue']}" save-logits s" edit_continue_fresh" report-case
  s" {req_files['mid_an_inject']}" call-fresh-file s" {paths_fresh['mid_an_inject']}" save-logits s" mid_an_inject_fresh" report-case
  fb-close ;
run-parity
bye
"""
        proc = subprocess.Popen(
            [GFORTH, "-e", forth],
            cwd=ROOT,
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.tracker.record_child(proc.pid, task="logit-parity-010c1-08b")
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

        res = {}
        for key in targets:
            api_c = parsed[f"{key}_api"]
            fr_c = parsed[f"{key}_fresh"]
            self.assertEqual(api_c["ids"], fr_c["ids"], f"{key} ids differ")
            self.assertEqual(api_c["used"], fr_c["used"], f"{key} used differs")
            ba = paths_api[key].read_bytes()
            bb = paths_fresh[key].read_bytes()
            self.assertEqual(len(ba), 248320 * 4)
            self.assertEqual(ba, bb, f"{key} logits differ")
            fa = struct.unpack(f"<{len(ba)//4}f", ba)
            fb = struct.unpack(f"<{len(bb)//4}f", bb)
            max_diff = max(abs(x - y) for x, y in zip(fa, fb))
            self.assertEqual(max_diff, 0.0)
            res[key] = {
                "api_state": api_c,
                "fresh_state": fr_c,
                "sha256": hashlib.sha256(ba).hexdigest(),
                "max_abs_diff": max_diff,
                "exact_bitwise_identical": True,
            }

        self.assertEqual(res["append_ctx"]["api_state"]["replayed"], 0)
        self.assertGreater(res["append_ctx"]["api_state"]["reused"], 0)
        self.assertEqual(res["edit_continue"]["api_state"]["replayed"], 1)
        self.assertEqual(res["edit_continue"]["api_state"]["reason"], "prefix-mismatch")
        self.assertEqual(res["mid_an_inject"]["api_state"]["replayed"], 1)
        self.assertEqual(res["mid_an_inject"]["api_state"]["reason"], "prefix-mismatch")

        shutil.rmtree(tmp_dir, ignore_errors=True)
        type(self).numerical_ev["qwen35_08b"] = res


if __name__ == "__main__":
    unittest.main(verbosity=2)
