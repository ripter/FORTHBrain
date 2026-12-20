#!/usr/bin/env python3
"""Milestone 6: Real interactive multi-turn Qwen3.8-27B conversation demo on
FORTHBrain's experimental hybrid Metal server (port 18632), including
mid-stream cancellation recovery test.
"""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003e"
PID_DIR = TMP / "pids"
PORT = int(os.environ.get("R003E_DEMO_PORT", "18632"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def check_port_free(port: int) -> None:
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"port {port} is already occupied")


def wait_health(port: int, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode())
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("server did not become healthy in time")


def chat_stream(port: int, messages: list[dict], max_tokens: int = 48) -> dict:
    payload = json.dumps({
        "model": "qwen38-27b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttfc_ms = None
    chunks = []
    usage = None
    x_fb = None
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            data = json.loads(body)
            if "choices" in data and data["choices"]:
                delta = data["choices"][0].get("delta", {})
                txt = delta.get("content", "")
                if txt:
                    if ttfc_ms is None:
                        ttfc_ms = (time.monotonic() - t0) * 1000.0
                    chunks.append(txt)
            if data.get("usage"):
                usage = data["usage"]
            if data.get("x_fb"):
                x_fb = data["x_fb"]
    total_ms = (time.monotonic() - t0) * 1000.0
    return {
        "reply": "".join(chunks),
        "client_ttfc_ms": round(ttfc_ms, 2) if ttfc_ms is not None else None,
        "client_total_ms": round(total_ms, 2),
        "usage": usage,
        "x_fb": x_fb,
    }


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    check_port_free(PORT)

    cmd = [
        str(ROOT / "tools/server/run-server.sh"),
        "--model", "qwen38-27b",
        "--backend", "metal",
        "--workers", "10",
        "--batch", "16",
        "--context", "4096",
        "--thinking", "off",
        "--preserve", "on",
        "--gemm", "r002",
        "--elem", "native",
        "--port", str(PORT),
        "--log-stats",
    ]
    env = os.environ.copy()
    env["TMPDIR"] = str(TMP)
    env["XDG_CACHE_HOME"] = str(ROOT / "build/cache")
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["FORTHBRAIN_METAL_WEIGHT_MODE"] = "nocopy"
    env["FORTHBRAIN_QWEN38_27B"] = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")

    log_path = EVIDENCE / "server-demo.log"
    demo_result = {"command": cmd, "port": PORT, "turns": []}
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003e-server-demo")
        tracker.record_child(proc.pid, task="r003e-server-demo")
        try:
            health = wait_health(PORT, timeout_s=120.0)
            demo_result["health"] = health
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=10) as resp:
                demo_result["models"] = json.loads(resp.read().decode())

            print(f"Health: {health}", flush=True)
            messages = [
                {"role": "system", "content": "You are a concise, precise systems engineer. Answer in one or two short sentences."},
            ]
            user_turns = [
                "Remember the codeword AMBER-7. Acknowledge briefly.",
                "Why does zero-copy mmap wrapping help a 27B model on unified memory?",
                "What was the codeword from my first message?",
            ]
            for idx, utext in enumerate(user_turns, 1):
                messages.append({"role": "user", "content": utext})
                print(f"Turn {idx}: {utext}", flush=True)
                res = chat_stream(PORT, messages, max_tokens=48)
                messages.append({"role": "assistant", "content": res["reply"]})
                print(f"  reply: {res['reply']!r}", flush=True)
                print(f"  client_ttfc={res['client_ttfc_ms']} ms  total={res['client_total_ms']} ms  x_fb={res['x_fb']}", flush=True)
                demo_result["turns"].append({"turn": idx, "user": utext, **res})

            # Mid-stream cancellation test
            cancel_msgs = messages + [{"role": "user", "content": "Count from one to fifty slowly."}]
            payload = json.dumps({
                "model": "qwen38-27b", "messages": cancel_msgs,
                "max_tokens": 32, "temperature": 0.0, "stream": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=payload, headers={"Content-Type": "application/json"}, method="POST",
            )
            got_chunks = 0
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw in resp:
                    if raw.decode("utf-8", errors="replace").startswith("data: "):
                        got_chunks += 1
                        if got_chunks >= 3:
                            break  # disconnect mid-stream
            time.sleep(1.5)
            # Recovery request (should succeed cleanly)
            rec = chat_stream(PORT, messages[:2], max_tokens=16)
            demo_result["cancel_recovery"] = {
                "aborted_after_chunks": got_chunks,
                "recovery_reply": rec["reply"],
                "recovery_x_fb": rec["x_fb"],
                "ok": bool(rec["reply"]),
            }
            print(f"Cancel recovery: aborted_after={got_chunks} ok={demo_result['cancel_recovery']['ok']}", flush=True)
        finally:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            tracker.cleanup_owned(kill=False)

    (EVIDENCE / "conversation-demo.json").write_text(json.dumps(demo_result, indent=2) + "\n")
    print("Wrote evidence/conversation-demo.json and evidence/server-demo.log", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
