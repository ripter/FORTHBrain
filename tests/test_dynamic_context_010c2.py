#!/usr/bin/env python3
"""FORTHBrain 010C.2 — Dynamic context capacity, >4096-token execution,
efficient state reset, CLI/server configuration, and complete-logit equivalence."""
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
SMOLLM2 = str(ROOT / "build" / "models" / "SmolLM2-135M-Instruct-Q4_0.gguf")
QWEN08 = str(fb_config.qwen08b_model())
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
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("FORTHBRAIN_CHAT_SERIALIZER", None)
    return fb_config.apply_model_env(env)


def _wait_banner(proc: subprocess.Popen, timeout_s: float = 60.0) -> str:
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


def _stream_chat(base_url: str, payload: dict, timeout_s: float = 180.0) -> dict:
    req = dict(payload)
    req["stream"] = True
    req["stream_options"] = {"include_usage": True}
    chunks = []
    finish_reason = None
    usage = None
    x_fb = None
    with httpx.Client(timeout=timeout_s) as client:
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


def _long_card_text(repeat_n: int) -> str:
    unit = "Observatory sector alpha records starlight coordinates and brass instrument settings. "
    return (
        "Character Card: You are Elena, a concise archivist. "
        + (unit * repeat_n)
        + "Always answer in one brief sentence."
    )


class TestDynamicContext010C2(unittest.TestCase):
    long_exec_ev: dict = {}
    numerical_ev: dict = {}
    cli_ev: dict = {}

    @classmethod
    def tearDownClass(cls):
        ev_path = ROOT / "build" / "tmp" / "010c2" / "dynctx_08b_ev.json"
        ev_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if ev_path.exists():
            try:
                existing = json.loads(ev_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
        for k, v in (
            ("long_exec_ev", cls.long_exec_ev),
            ("numerical_ev", cls.numerical_ev),
            ("cli_ev", cls.cli_ev),
        ):
            if v:
                existing.setdefault(k, {}).update(v)
        ev_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    def setUp(self):
        self.pid_dir = bench_pids.pid_dir_for("010c2", ROOT)
        self.tracker = bench_pids.OwnedProcessTracker(self.pid_dir, task="test_dynamic_context_010c2")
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
        self.tracker.record_child(proc.pid, task="dynctx-server")
        banner = _wait_banner(proc)
        return proc, port, banner

    def test_01_forth_dynamic_tokenizer_reset_and_arch_limits(self):
        fb_config.require_smollm2()
        fb_config.require_qwen08b()
        proc = subprocess.run(
            [GFORTH, str(ROOT / "tests" / "dynamic-context-010c2.fs")],
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = proc.stdout
        self.assertIn("DYN_TOK_OK=1", out)
        self.assertIn("Q35_RESET_OK=1", out)
        self.assertIn("ARCH_LIMITS_OK=1", out)
        self.assertIn("DYN_CONTEXT_010C2_DONE", out)

        # Verify SmolLM2 architecture limit (4096 accepted, 4097 rejected, recovery 512)
        smol_probe = f"""
require forthbrain.fs
: check ( f a u -- ) rot if 2drop else exception throw then ;
s" {SMOLLM2}" 4096 fb-load
fb-max-context 4096 = s" smollm2 max" check
fb-context-capacity 4096 = s" smollm2 cap" check
fb-model-context 8192 = s" smollm2 meta" check
s" {SMOLLM2}" 4097 ' fb-load catch dup 0<> s" smollm2 4097 rejected" check
error$ s" cgen: max-seq must be in [1, 4096]" str= s" smollm2 4097 diag" check
fb-loaded? 0= s" smollm2 unloaded after fail" check
s" {SMOLLM2}" 512 fb-load
fb-loaded? s" smollm2 recovery" check
fb-close
." SMOL_LIMITS_OK=1" cr
bye
"""
        ps = subprocess.run([GFORTH, "-e", smol_probe], cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(ps.returncode, 0, ps.stdout + ps.stderr)
        self.assertIn("SMOL_LIMITS_OK=1", ps.stdout)

        # Invalid server context capacity diagnostics (0 and 32769)
        for bad_ctx in ("0", "32769"):
            r = subprocess.run(
                [LAUNCHER, "--model", "qwen35-0.8b", "--context", bad_ctx],
                cwd=ROOT,
                env=_env(),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("server: context capacity must be in [1, 32768]", r.stdout + r.stderr)

    def test_02_long_context_8k_execution_and_workflows_qwen08b(self):
        fb_config.require_qwen08b()
        proc, port, banner = self._start_server([
            "--model", "qwen35-0.8b",
            "--workers", "8",
            "--batch", "8",
            "--context", "8192",
            "--temperature", "0",
            "--max-tokens", "16",
            "--thinking", "off",
            "--preserve", "on",
            "--chat-serializer", "qwen38-27b",
            "--log-stats",
        ])
        self.assertIn("context capacity: 8192", banner)
        self.assertIn("max supported: 32768", banner)
        base = f"http://127.0.0.1:{port}/v1"
        ev = {}
        try:
            health = requests.get(f"http://127.0.0.1:{port}/health", timeout=10.0).json()
            self.assertEqual(health["model"]["context"]["allocated_capacity"], 8192)
            self.assertEqual(health["model"]["context"]["max_supported"], 32768)
            self.assertEqual(health["model"]["context"]["model_metadata"], 262144)
            ev["health_8k"] = health["model"]["context"]

            # Build >22 KiB prompt (>4500 tokens), including an array-content message >18 KiB!
            big_card = _long_card_text(220)  # ~18.5 KiB
            assert len(big_card.encode("utf-8")) > 18000
            filler_user = "Note these archive tags: " + ("K9-M4-Q7 " * 400)  # ~3.6 KiB
            m1 = [
                {"role": "system", "content": [{"type": "text", "text": big_card}]},
                {"role": "user", "content": filler_user + " Remember the codeword ZIRCON. Reply only OK."},
            ]
            r1 = requests.post(
                f"{base}/chat/completions",
                json={"model": "qwen35-0.8b", "messages": m1, "temperature": 0, "max_tokens": 6},
                timeout=180.0,
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertGreater(j1["usage"]["prompt_tokens"], 4500)
            self.assertGreater(j1["x_fb"]["context_used"], 4500)
            a1 = j1["choices"][0]["message"]["content"]
            ev["turn1_gt_4500_tok"] = {"usage": j1["usage"], "x_fb": j1["x_fb"], "reply": a1}

            # Turn 2: growing multi-turn incremental reuse beyond position 4500 (streaming)
            m2 = m1 + [
                {"role": "assistant", "content": a1},
                {"role": "user", "content": "What was the codeword? Reply with just the word."},
            ]
            r2 = _stream_chat(base, {"model": "qwen35-0.8b", "messages": m2, "temperature": 0, "max_tokens": 6})
            self.assertEqual(r2["status"], 200)
            self.assertFalse(r2["x_fb"]["replayed"])
            self.assertGreater(r2["x_fb"]["reused_tokens"], 4500)
            self.assertIn("ZIRCON", r2["content"].upper())
            ev["turn2_reuse_gt_4500"] = {"usage": r2["usage"], "x_fb": r2["x_fb"], "reply": r2["content"]}

            # Turn 3: edit earlier message + Continue nudge -> prefix-mismatch replay beyond 4500
            m_edit_cont = [
                {"role": "system", "content": [{"type": "text", "text": big_card}]},
                {"role": "user", "content": filler_user + " Remember the codeword TOPAZ. Reply only OK."},
                {"role": "assistant", "content": "1, 2,"},
                {"role": "system", "content": CONTINUE_NUDGE},
            ]
            r3 = _stream_chat(base, {"model": "qwen35-0.8b", "messages": m_edit_cont, "temperature": 0, "max_tokens": 6})
            self.assertEqual(r3["status"], 200)
            self.assertTrue(r3["x_fb"]["replayed"])
            self.assertEqual(r3["x_fb"]["replay_reason"], "prefix-mismatch")
            self.assertGreater(r3["x_fb"]["context_used"], 4500)
            ev["turn3_edit_continue_gt_4500"] = {"usage": r3["usage"], "x_fb": r3["x_fb"], "reply": r3["content"]}

            # Turn 4: oversized request (>8192 tokens) -> 400 context_length_exceeded, preserves prior reuse
            huge_msg = [{"role": "user", "content": "word " * 8500}]
            r_ov = requests.post(
                f"{base}/chat/completions",
                json={"model": "qwen35-0.8b", "messages": huge_msg, "max_tokens": 4},
                timeout=60.0,
            )
            self.assertEqual(r_ov.status_code, 400)
            self.assertEqual(r_ov.json()["error"]["code"], "context_length_exceeded")

            # Follow-up on m_edit_cont after rejected oversized request still reuses >4500 tokens!
            m_after_ov = m_edit_cont + [
                {"role": "assistant", "content": r3["content"]},
                {"role": "user", "content": "Say READY."},
            ]
            r4 = requests.post(
                f"{base}/chat/completions",
                json={"model": "qwen35-0.8b", "messages": m_after_ov, "temperature": 0, "max_tokens": 4},
                timeout=60.0,
            )
            self.assertEqual(r4.status_code, 200)
            j4 = r4.json()
            self.assertFalse(j4["x_fb"]["replayed"])
            self.assertGreater(j4["x_fb"]["reused_tokens"], 4500)
            ev["turn4_reuse_after_overflow"] = j4["x_fb"]

            # Turn 5: short unrelated conversation after >4500-token run (verifies reset isolation)
            r5 = requests.post(
                f"{base}/chat/completions",
                json={
                    "model": "qwen35-0.8b",
                    "messages": [{"role": "user", "content": "What is 3+4? Reply only the number."}],
                    "temperature": 0,
                    "max_tokens": 4,
                },
                timeout=30.0,
            )
            self.assertEqual(r5.status_code, 200)
            j5 = r5.json()
            self.assertTrue(j5["x_fb"]["replayed"])
            self.assertIn("7", j5["choices"][0]["message"]["content"])
            ev["turn5_short_after_long"] = {"x_fb": j5["x_fb"], "reply": j5["choices"][0]["message"]["content"]}

            proc.send_signal(signal.SIGTERM)
            out, err = proc.communicate(timeout=20.0)
            self.assertEqual(proc.returncode, 0, out + err)
            stats_lines = [ln for ln in out.splitlines() if ln.startswith("[stats] ")]
            self.assertEqual(len(stats_lines), 5)
            self.assertTrue(any("ctx=" in ln and "/8192" in ln for ln in stats_lines))
            ev["stats_lines_8k"] = stats_lines
            type(self).long_exec_ev["qwen08b_8k"] = ev
        finally:
            _close_proc(proc)

    def test_03_long_context_16k_execution_qwen08b(self):
        fb_config.require_qwen08b()
        proc, port, banner = self._start_server([
            "--model", "qwen35-0.8b",
            "--workers", "8",
            "--batch", "8",
            "--context", "16384",
            "--temperature", "0",
            "--max-tokens", "8",
            "--thinking", "off",
            "--preserve", "on",
            "--chat-serializer", "qwen38-27b",
            "--log-stats",
        ])
        self.assertIn("context capacity: 16384", banner)
        base = f"http://127.0.0.1:{port}/v1"
        try:
            # Build >8200-token prompt (~59 KiB)
            big_16k = _long_card_text(685)
            m1 = [
                {"role": "system", "content": big_16k},
                {"role": "user", "content": "Remember the codeword OBSIDIAN. Reply only OK."},
            ]
            r1 = requests.post(
                f"{base}/chat/completions",
                json={"model": "qwen35-0.8b", "messages": m1, "temperature": 0, "max_tokens": 4},
                timeout=480.0,
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertGreater(j1["usage"]["prompt_tokens"], 8200)
            self.assertGreater(j1["x_fb"]["context_used"], 8200)
            a1 = j1["choices"][0]["message"]["content"]

            m2 = m1 + [
                {"role": "assistant", "content": a1},
                {"role": "user", "content": "Codeword?"},
            ]
            r2 = requests.post(
                f"{base}/chat/completions",
                json={"model": "qwen35-0.8b", "messages": m2, "temperature": 0, "max_tokens": 6},
                timeout=120.0,
            )
            self.assertEqual(r2.status_code, 200, r2.text)
            j2 = r2.json()
            self.assertFalse(j2["x_fb"]["replayed"])
            self.assertGreater(j2["x_fb"]["reused_tokens"], 8200)

            proc.send_signal(signal.SIGTERM)
            out, err = proc.communicate(timeout=20.0)
            self.assertEqual(proc.returncode, 0, out + err)
            stats_lines = [ln for ln in out.splitlines() if ln.startswith("[stats] ")]
            self.assertEqual(len(stats_lines), 2)
            self.assertTrue(all("/16384" in ln for ln in stats_lines))
            type(self).long_exec_ev["qwen08b_16k"] = {
                "turn1_gt_8200_tok": {"usage": j1["usage"], "x_fb": j1["x_fb"], "reply": a1},
                "turn2_reuse_gt_8200": {"usage": j2["usage"], "x_fb": j2["x_fb"], "reply": j2["choices"][0]["message"]["content"]},
                "stats_lines_16k": stats_lines,
            }
        finally:
            _close_proc(proc)

    def test_04_cli_dynamic_context_configuration(self):
        q08 = fb_config.require_qwen08b()
        cmds = (
            "/context 32769\n"
            "/context 8192\n"
            f"/load {q08}\n"
            "/context\n"
            "/thinking off\n"
            "/max-tokens 6\n"
            "/temperature 0\n"
            "Say only READY.\n"
            "/unload\n"
            "/quit\n"
        )
        proc = subprocess.run(
            [GFORTH, str(ROOT / "cli.fs")],
            input=cmds,
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = proc.stdout
        self.assertIn("/context capacity must be in [1, 32768]", out)
        self.assertIn("next_load_capacity=8192", out)
        self.assertIn("capacity=8192", out)
        self.assertIn("max_supported=32768", out)
        self.assertIn("model_metadata=262144", out)
        self.assertIn("READY", out.upper())
        type(self).cli_ev["cli_8k"] = {
            "rejected_32769": True,
            "loaded_8192": True,
            "reported_max_supported_32768": True,
            "generated_ready": True,
        }

    def test_05_capacity_independence_and_long_position_logits(self):
        fb_config.require_smollm2()
        fb_config.require_qwen08b()
        tmp_dir = ROOT / "build" / "tmp" / "010c2" / "logit-probe"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # 1) Capacity-independent logits: SmolLM2 (512 vs 4096) & Qwen3.5-0.8B (512, 4096, 8192, 16384, 32768)
        smol_bins = {c: tmp_dir / f"smol_{c}.bin" for c in (512, 4096)}
        q08_bins = {c: tmp_dir / f"q08_{c}.bin" for c in (512, 4096, 8192, 16384, 32768)}

        forth_cap_ind = f"""
require forthbrain.fs
require src/chat-session.fs
: dump-logits ( a u -- )
  w/o bin create-file throw {{ fh }}
  cgen-logits-buf fb-model-vocab 4 * fh write-file throw
  fh close-file throw ;
: run-one ( path-a path-u cap out-a out-u -- )
  {{ pa pu cap oa ou | pbuf plen ids np }}
  pa pu cap fb-load
  fb-sampler-greedy
  fb-chat-template chat-select-template drop
  chat-init
  fb-model-architecture$ s" qwen35" str= if 0 CHAT-SET-THINKING chat-setting! then
  0 s" Say OK." chat-add
  chat-build-alloc to plen to pbuf
  plen 16 + cells allocate throw to ids
  pbuf plen ids plen 16 + fb-tokenize to np
  ids np 3 fb-generate-tokens drop
  oa ou dump-logits
  ." CAP_IND|" fb-model-config$ type ." |" cap 0 .r ." |"
  fb-last-token-count 0 ?do i 0> if ." ," then i fb-last-token-id 0 .r loop cr
  ids free drop pbuf free drop fb-close ;

s" {SMOLLM2}" 512  s" {smol_bins[512]}"  run-one
s" {SMOLLM2}" 4096 s" {smol_bins[4096]}" run-one
bye
"""
        p_smol = subprocess.run([GFORTH, "-e", forth_cap_ind], cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=120)
        self.assertEqual(p_smol.returncode, 0, p_smol.stdout + p_smol.stderr)

        forth_q08_ind = f"""
require forthbrain.fs
require src/chat-session.fs
: dump-logits ( a u -- )
  w/o bin create-file throw {{ fh }}
  cgen-logits-buf fb-model-vocab 4 * fh write-file throw
  fh close-file throw ;
: run-one ( cap out-a out-u -- )
  {{ cap oa ou | pbuf plen ids np }}
  s" {QWEN08}" cap fb-load
  fb-use-precision
  fb-sampler-greedy
  fb-chat-template chat-select-template drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  0 s" Say OK." chat-add
  chat-build-alloc to plen to pbuf
  plen 16 + cells allocate throw to ids
  pbuf plen ids plen 16 + fb-tokenize to np
  ids np 3 fb-generate-tokens drop
  oa ou dump-logits
  ." Q08_CAP_IND|" cap 0 .r ." |"
  fb-last-token-count 0 ?do i 0> if ." ," then i fb-last-token-id 0 .r loop cr
  ids free drop pbuf free drop fb-close ;

512   s" {q08_bins[512]}"   run-one
4096  s" {q08_bins[4096]}"  run-one
8192  s" {q08_bins[8192]}"  run-one
16384 s" {q08_bins[16384]}" run-one
32768 s" {q08_bins[32768]}" run-one
bye
"""
        p_q08 = subprocess.run([GFORTH, "-e", forth_q08_ind], cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=180)
        self.assertEqual(p_q08.returncode, 0, p_q08.stdout + p_q08.stderr)

        smol_sha = {c: hashlib.sha256(p.read_bytes()).hexdigest() for c, p in smol_bins.items()}
        self.assertEqual(smol_bins[512].read_bytes(), smol_bins[4096].read_bytes())

        q08_sha = {c: hashlib.sha256(p.read_bytes()).hexdigest() for c, p in q08_bins.items()}
        ref_q08 = q08_bins[512].read_bytes()
        for c, p in q08_bins.items():
            self.assertEqual(p.read_bytes(), ref_q08, f"Qwen3.5-0.8B logits differed at cap={c}")

        # 2) Long-position (>4096) complete-logit equivalence on Qwen3.5-0.8B at context=8192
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

        long_sys = {"role": "system", "content": _long_card_text(342)}
        u1 = {"role": "user", "content": "Remember ZIRCON. Reply only OK."}
        a1 = {"role": "assistant", "content": "OK."}
        u2 = {"role": "user", "content": "Codeword?"}
        u1_edit = {"role": "user", "content": "Remember RUBY. Reply only OK."}
        short_unrel = {"role": "user", "content": "What is 2+2? Reply only the number."}

        def _req(msgs):
            return {"model": "qwen35-0.8b", "messages": msgs, "temperature": 0, "max_tokens": 4}

        payloads = {
            "base": _req([long_sys, u1]),
            "long_reuse": _req([long_sys, u1, a1, u2]),
            "long_edit": _req([long_sys, u1_edit, a1, u2]),
            "short_after_long": _req([short_unrel]),
        }
        req_files = {}
        for k, v in payloads.items():
            rf = tmp_dir / f"req_{k}.json"
            rf.write_text(json.dumps(v), encoding="utf-8")
            req_files[k] = rf

        targets = ["long_reuse", "long_edit", "short_after_long", "post_cancel"]
        fresh_ref = {
            "long_reuse": "long_reuse",
            "long_edit": "long_edit",
            "short_after_long": "short_after_long",
            "post_cancel": "long_edit",
        }
        paths_api = {k: tmp_dir / f"{k}_api.bin" for k in targets}
        paths_fresh = {k: tmp_dir / f"{k}_fresh.bin" for k in ["long_reuse", "long_edit", "short_after_long"]}

        forth_long = f"""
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
  ids np 4 fb-generate-tokens drop
  ids free drop pbuf free drop
  f-root @ json-free ;
: run-long-parity ( -- )
  s" FORTHBRAIN_CHAT_SERIALIZER" s" qwen38-27b" 1 setenv drop
  cfg-init
  s" qwen35-0.8b" dup cfg-model-len ! cfg-model swap cmove
  api-fill-alias
  8 cfg-workers !  8 cfg-batch !  1 cfg-reuse !  8192 cfg-context !
  0.0e cfg-temp f!  0 cfg-thinking !  1 cfg-preserve !
  api-apply-exec-config
  api-load-model
  gq-install-hooks

  fb-reset
  s" {req_files['base']}" call-api-file
  s" {req_files['long_reuse']}" call-api-file       s" {paths_api['long_reuse']}" save-logits       s" long_reuse_api" report-case
  s" {req_files['long_edit']}" call-api-file        s" {paths_api['long_edit']}" save-logits        s" long_edit_api" report-case
  fb-invalidate
  s" {req_files['long_edit']}" call-api-file        s" {paths_api['post_cancel']}" save-logits      s" post_cancel_api" report-case
  s" {req_files['short_after_long']}" call-api-file s" {paths_api['short_after_long']}" save-logits s" short_after_long_api" report-case

  s" {req_files['long_reuse']}" call-fresh-file       s" {paths_fresh['long_reuse']}" save-logits       s" long_reuse_fresh" report-case
  s" {req_files['long_edit']}" call-fresh-file        s" {paths_fresh['long_edit']}" save-logits        s" long_edit_fresh" report-case
  s" {req_files['short_after_long']}" call-fresh-file s" {paths_fresh['short_after_long']}" save-logits s" short_after_long_fresh" report-case
  fb-close ;
run-long-parity
bye
"""
        proc = subprocess.Popen(
            [GFORTH, "-e", forth_long],
            cwd=ROOT,
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.tracker.record_child(proc.pid, task="logit-parity-010c2-8k")
        try:
            out, err = proc.communicate(timeout=900.0)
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

        long_res = {}
        for key in targets:
            fk = fresh_ref[key]
            api_c = parsed[f"{key}_api"]
            fr_c = parsed[f"{fk}_fresh"]
            self.assertEqual(api_c["ids"], fr_c["ids"], f"{key} ids differ")
            self.assertEqual(api_c["used"], fr_c["used"], f"{key} used differs")
            ba = paths_api[key].read_bytes()
            bb = paths_fresh[fk].read_bytes()
            self.assertEqual(len(ba), 248320 * 4)
            self.assertEqual(ba, bb, f"{key} logits differ")
            fa = struct.unpack(f"<{len(ba)//4}f", ba)
            fb = struct.unpack(f"<{len(bb)//4}f", bb)
            max_diff = max(abs(x - y) for x, y in zip(fa, fb))
            self.assertEqual(max_diff, 0.0)
            long_res[key] = {
                "api_state": api_c,
                "fresh_state": fr_c,
                "sha256": hashlib.sha256(ba).hexdigest(),
                "max_abs_diff": max_diff,
                "exact_bitwise_identical": True,
            }

        self.assertEqual(long_res["long_reuse"]["api_state"]["replayed"], 0)
        self.assertGreater(long_res["long_reuse"]["api_state"]["reused"], 4096)
        self.assertEqual(long_res["long_edit"]["api_state"]["replayed"], 1)
        self.assertEqual(long_res["long_edit"]["api_state"]["reason"], "prefix-mismatch")
        self.assertEqual(long_res["short_after_long"]["api_state"]["replayed"], 1)
        self.assertEqual(long_res["post_cancel"]["api_state"]["replayed"], 1)
        self.assertEqual(long_res["post_cancel"]["api_state"]["reason"], "state-invalidated")

        shutil.rmtree(tmp_dir, ignore_errors=True)
        type(self).numerical_ev["capacity_independence"] = {
            "smollm2_512_vs_4096": {"sha256": smol_sha, "max_abs_diff": 0.0, "exact_bitwise_identical": True},
            "qwen35_08b_512_to_32768": {"sha256": q08_sha, "max_abs_diff": 0.0, "exact_bitwise_identical": True},
        }
        type(self).numerical_ev["long_position_08b_8k"] = long_res


if __name__ == "__main__":
    unittest.main(verbosity=2)
