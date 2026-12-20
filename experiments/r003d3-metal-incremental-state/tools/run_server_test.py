#!/usr/bin/env python3
"""Validate R003.D.3 OpenAI/SillyTavern server & CLI multi-turn Metal reuse."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
PID_DIR = ROOT / "build/tmp/r003d3/pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
CONTINUE_NUDGE = "[Continue your last message without repeating its original content.]"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.pop("FORTHBRAIN_CHAT_SERIALIZER", None)
    env.pop("FORTHBRAIN_THINKING", None)
    env.pop("FORTHBRAIN_PRESERVE", None)
    env.update({
        "TMPDIR": str(ROOT / "build/tmp/r003d3"),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_MODELS_DIR": str(ROOT / "build/models"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_METAL_MODE": "grouped",
        "TERM": "dumb",
    })
    return env


def post_json(port: int, payload: dict, timeout: int = 90) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def post_sse(port: int, payload: dict, timeout: int = 90) -> dict:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    usage = None
    x_fb = None
    finish = None
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data: "):
                continue
            d = ln[6:]
            if d == "[DONE]":
                done = True
                break
            ev = json.loads(d)
            if ev.get("choices"):
                c0 = ev["choices"][0]
                if "content" in c0.get("delta", {}):
                    chunks.append(c0["delta"]["content"])
                if c0.get("finish_reason") is not None:
                    finish = c0["finish_reason"]
            if "usage" in ev:
                usage = ev["usage"]
            if "x_fb" in ev:
                x_fb = ev["x_fb"]
    assert done and usage is not None and x_fb is not None, "SSE incomplete"
    return {"content": "".join(chunks), "finish_reason": finish, "usage": usage, "x_fb": x_fb}


def start_server(label: str, extra_args: list[str], extra_env: dict[str, str] | None = None):
    port = free_port()
    env = base_env()
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(ROOT / "tools/server/run-server.sh"),
        "--model", "qwen35-0.8b", "--backend", "metal",
        "--workers", "8", "--batch", "16", "--context", "2048",
        "--host", "127.0.0.1", "--port", str(port),
        "--temperature", "0", "--reuse", "on", "--log-stats",
        *extra_args,
    ]
    log_path = EVIDENCE / f"server-{label}.log"
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003d3-{label}")
    tracker.record_own()
    lf = log_path.open("w+")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
    tracker.record_child(proc.pid, task=f"r003d3-{label}", extra={"port": port})
    url = f"http://127.0.0.1:{port}"
    for _ in range(150):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"server {label} exited early rc={proc.returncode}:\n{log_path.read_text()}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                health = json.loads(r.read().decode())
            if health.get("ready"):
                return port, proc, lf, tracker, log_path, health
        except Exception:
            time.sleep(0.2)
    proc.kill(); lf.close(); tracker.cleanup_owned(); tracker.remove_own()
    raise TimeoutError(f"server {label} /health timeout")


def stop_server(proc, lf, tracker) -> None:
    try:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    finally:
        lf.close()
        tracker.cleanup_owned()
        tracker.remove_own()


def check_stats_lines(log_text: str) -> list[dict]:
    lines = [ln for ln in log_text.splitlines() if ln.startswith("[stats]")]
    assert lines, "no [stats] lines logged"
    parsed = []
    for ln in lines:
        kv = dict(re.findall(r"(\w+)=([^\s]+)", ln))
        for k in ("prompt", "reused", "new", "batch", "prefill_ms", "ttft_ms",
                  "decode_tps", "total_ms", "replay", "gpu_req_q8_calls", "gpu_req_cmd_buffers"):
            assert k in kv, f"missing {k} in stats line: {ln}"
        parsed.append(kv)
    return parsed


def test_native_qwen_serializer() -> dict:
    port, proc, lf, tracker, log_path, health = start_server("native-qwen08b", [])
    try:
        assert health["model"]["state_reuse"] is True
        assert health["model"]["chat_serializer"] == "qwen35-0.8b"
        assert health["model"]["execution"] == "metal-experimental-hybrid"

        p1 = {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "Say the word hello."}],
              "max_tokens": 1, "temperature": 0.0, "stream": False}
        r1 = post_json(port, p1)
        r2 = post_json(port, p1)
        assert r2["x_fb"]["replayed"] is False
        assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] == r1["usage"]["prompt_tokens"]
        assert r2["x_fb"]["gpu_projections"] == 0
        assert r2["x_fb"]["gpu_cmd_buffers"] == 0

        # Turn 2 under native qwen35-0.8b MUST detect prefix-mismatch due to <think> stripping
        p2 = {
            "model": "qwen35-0.8b",
            "messages": [
                {"role": "user", "content": "Say the word hello."},
                {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
                {"role": "user", "content": "Now say world."},
            ],
            "max_tokens": 6, "temperature": 0.0, "stream": False,
        }
        r3 = post_json(port, p2)
        assert r3["x_fb"]["replayed"] is True and r3["x_fb"]["replay_reason"] == "prefix-mismatch"
    finally:
        stop_server(proc, lf, tracker)
    stats = check_stats_lines(log_path.read_text())
    out = {
        "ok": True,
        "health": health["model"],
        "repeat_m1_xfb": r2["x_fb"],
        "turn2_xfb": r3["x_fb"],
        "stats_count": len(stats),
        "log": str(log_path.relative_to(EXP)),
    }
    print(f"server native-qwen08b: PASS (repeat reused={r2['x_fb']['reused_tokens']}, turn2 replay={r3['x_fb']['replay_reason']})", flush=True)
    return out


def test_prefix_preserving_server() -> dict:
    port, proc, lf, tracker, log_path, health = start_server(
        "prefix-qwen38-b16",
        ["--chat-serializer", "qwen38-27b", "--thinking", "off", "--preserve", "on"],
    )
    try:
        assert health["model"]["state_reuse"] is True
        assert health["model"]["chat_serializer"] == "qwen38-27b"
        assert health["model"]["batch_size"] == 16

        # Multi-turn growing conversation (mix non-streaming and SSE streaming)
        msgs = [
            {"role": "system", "content": "You are a concise assistant. Remember codeword EMBER-73."},
            {"role": "user", "content": "Reply with OK."},
        ]
        t1 = post_json(port, {"model": "qwen35-0.8b", "messages": msgs, "max_tokens": 8, "temperature": 0.0})
        a1 = t1["choices"][0]["message"]["content"]
        assert t1["x_fb"]["batch_effective"] == 16
        assert t1["x_fb"]["gpu_projections"] > 0

        msgs.extend([
            {"role": "assistant", "content": a1},
            {"role": "user", "content": "What is the codeword?"},
        ])
        t2 = post_sse(port, {"model": "qwen35-0.8b", "messages": msgs, "max_tokens": 12, "temperature": 0.0})
        assert t2["x_fb"]["replayed"] is False and t2["x_fb"]["reused_tokens"] > 0
        assert t2["usage"]["prompt_tokens_details"]["cached_tokens"] == t2["x_fb"]["reused_tokens"]
        assert "EMBER" in t2["content"].upper()

        # Sampling-only change on identical max_tokens=1 prompt reuses 100% with 0 GPU ops
        p_samp = {"model": "qwen35-0.8b", "messages": msgs, "max_tokens": 1, "temperature": 0.0}
        s_a = post_json(port, p_samp)
        s_b = post_json(port, dict(p_samp, temperature=0.8, top_k=20, top_p=0.9, seed=77))
        assert s_b["x_fb"]["replayed"] is False
        assert s_b["x_fb"]["new_prompt_tokens"] == 0
        assert s_b["x_fb"]["gpu_projections"] == 0

        # Stop sequence
        t_stop = post_json(port, {
            "model": "qwen35-0.8b",
            "messages": [{"role": "user", "content": "Write A-B-C-D"}],
            "max_tokens": 12, "temperature": 0.0, "stop": ["-C"],
        })
        assert t_stop["choices"][0]["finish_reason"] == "stop"

        # Edit assistant message + SillyTavern Continue nudge (streaming)
        edit_msgs = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Count from 1 to 5."},
            {"role": "assistant", "content": "1, 2, 3"},
            {"role": "system", "content": CONTINUE_NUDGE},
        ]
        t_cont = post_sse(port, {"model": "qwen35-0.8b", "messages": edit_msgs, "max_tokens": 12, "temperature": 0.0})
        assert t_cont["x_fb"]["replayed"] is True and t_cont["x_fb"]["replay_reason"] == "prefix-mismatch"
        assert t_cont["content"].strip()

        # Unrelated conversation isolation
        iso_a = post_json(port, {
            "model": "qwen35-0.8b",
            "messages": [{"role": "system", "content": "Secret is RUBY-9."},
                         {"role": "user", "content": "Say the secret."}],
            "max_tokens": 8, "temperature": 0.0,
        })
        iso_b = post_json(port, {
            "model": "qwen35-0.8b",
            "messages": [{"role": "system", "content": "Secret is JADE-4."},
                         {"role": "user", "content": "Say the secret."}],
            "max_tokens": 8, "temperature": 0.0,
        })
        assert iso_b["x_fb"]["replayed"] is True
        assert "RUBY" not in iso_b["choices"][0]["message"]["content"].upper()
        assert "JADE" in iso_b["choices"][0]["message"]["content"].upper()

        # Pre-generation cancellation: send request and close immediately before headers/prefill
        sock_pre = socket.create_connection(("127.0.0.1", port), timeout=5)
        pre_body = json.dumps({
            "model": "qwen35-0.8b",
            "messages": [{"role": "system", "content": "Secret is RUBY-9."},
                         {"role": "user", "content": "Say the secret."}],
            "max_tokens": 16, "temperature": 0.0, "stream": True,
        }).encode()
        sock_pre.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(pre_body)}\r\n"
            f"Connection: close\r\n\r\n".encode() + pre_body
        )
        sock_pre.close()
        time.sleep(0.3)

        # Verify server stayed healthy & prior unrelated state remained intact or safely recovered
        pre_rec = post_json(port, {
            "model": "qwen35-0.8b",
            "messages": [{"role": "system", "content": "Secret is RUBY-9."},
                         {"role": "user", "content": "Say the secret."}],
            "max_tokens": 8, "temperature": 0.0,
        })
        assert pre_rec["choices"][0]["message"]["content"] == iso_a["choices"][0]["message"]["content"]

        # Mid-stream decode cancellation: read first chunk then abruptly close
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        cancel_body = json.dumps({
            "model": "qwen35-0.8b",
            "messages": [{"role": "user", "content": "Write a long poem about rivers."}],
            "max_tokens": 32, "temperature": 0.0, "stream": True,
        }).encode()
        sock.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(cancel_body)}\r\n"
            f"Connection: close\r\n\r\n".encode() + cancel_body
        )
        _ = sock.recv(512)
        sock.close()
        time.sleep(0.4)

        # Recovery must report state-invalidated and match fresh iso_a output!
        iso_rec = post_json(port, {
            "model": "qwen35-0.8b",
            "messages": [{"role": "system", "content": "Secret is RUBY-9."},
                         {"role": "user", "content": "Say the secret."}],
            "max_tokens": 8, "temperature": 0.0,
        })
        assert iso_rec["x_fb"]["replayed"] is True
        assert iso_rec["x_fb"]["replay_reason"] == "state-invalidated"
        assert iso_rec["choices"][0]["message"]["content"] == iso_a["choices"][0]["message"]["content"]
    finally:
        stop_server(proc, lf, tracker)
    stats = check_stats_lines(log_path.read_text())
    out = {
        "ok": True,
        "health": health["model"],
        "t1_xfb": t1["x_fb"],
        "t2_xfb": t2["x_fb"],
        "t2_content": t2["content"],
        "samp_change_xfb": s_b["x_fb"],
        "stop_finish": t_stop["choices"][0]["finish_reason"],
        "edit_continue_xfb": t_cont["x_fb"],
        "iso_b_content": iso_b["choices"][0]["message"]["content"],
        "post_cancel_xfb": iso_rec["x_fb"],
        "stats_count": len(stats),
        "log": str(log_path.relative_to(EXP)),
    }
    print(
        f"server prefix-qwen38-b16: PASS (t2 reused={t2['x_fb']['reused_tokens']}/{t2['usage']['prompt_tokens']}, "
        f"t2 proj={t2['x_fb']['gpu_projections']} vs t1 proj={t1['x_fb']['gpu_projections']}, "
        f"post_cancel={iso_rec['x_fb']['replay_reason']})",
        flush=True,
    )
    return out


def test_cli_smoke() -> dict:
    # 1. Default native qwen35-0.8b CLI smoke (/reuse on -> off)
    env_def = base_env()
    env_def.update({
        "FORTHBRAIN_CONFIG": "metal", "FORTHBRAIN_STATS": "1",
        "FORTHBRAIN_WORKERS": "8", "FORTHBRAIN_BATCH_SIZE": "16",
        "FORTHBRAIN_STATE_REUSE": "on",
    })
    p_def = subprocess.run(
        [GFORTH, str(EXP / "forth/chat.fs")],
        cwd=ROOT, env=env_def,
        input="/max-tokens 6\nHello!\n/reuse off\nHello again!\n/quit\n",
        capture_output=True, text=True, timeout=120,
    )
    log_def = EVIDENCE / "test-cli-native.log"
    log_def.write_text(p_def.stdout + p_def.stderr)
    assert p_def.returncode == 0 and "state_reuse: off" in p_def.stdout and "replay=full(reuse-disabled)" in p_def.stdout, \
        f"CLI native failed:\n{p_def.stdout[-1500:]}"

    # 2. Prefix-preserving CLI smoke (METAL_CHAT_SERIALIZER=qwen38-27b)
    env_pre = dict(env_def, FORTHBRAIN_CHAT_SERIALIZER="qwen38-27b",
                   FORTHBRAIN_THINKING="off", FORTHBRAIN_PRESERVE="on")
    p_pre = subprocess.run(
        [GFORTH, str(EXP / "forth/chat.fs")],
        cwd=ROOT, env=env_pre,
        input="/max-tokens 6\nRemember the color emerald.\nWhat color did I say?\n/reuse off\nRepeat the color.\n/quit\n",
        capture_output=True, text=True, timeout=120,
    )
    log_pre = EVIDENCE / "test-cli-prefix.log"
    log_pre.write_text(p_pre.stdout + p_pre.stderr)
    assert p_pre.returncode == 0 and "serializer=qwen38-27b" in p_pre.stdout, \
        f"CLI prefix missing serializer:\n{p_pre.stdout[-1500:]}"
    assert "replay=incremental" in p_pre.stdout and "replay=full(reuse-disabled)" in p_pre.stdout, \
        f"CLI prefix missing reuse toggle:\n{p_pre.stdout[-1500:]}"
    print("CLI smoke (native + prefix-preserving, reuse on/off): PASS", flush=True)
    return {
        "ok": True,
        "native_log": str(log_def.relative_to(EXP)),
        "prefix_log": str(log_pre.relative_to(EXP)),
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "native_qwen_serializer": test_native_qwen_serializer(),
        "prefix_preserving_server": test_prefix_preserving_server(),
        "cli_smoke": test_cli_smoke(),
    }
    res["ok"] = all(v["ok"] for v in res.values())
    assert bench_pids.verify_no_owned(PID_DIR), "owned server process remained"
    (EVIDENCE / "server-validation.json").write_text(json.dumps(res, indent=2) + "\n")
    print("SERVER & CLI VALIDATION COMPLETE: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
