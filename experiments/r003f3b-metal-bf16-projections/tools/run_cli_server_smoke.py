#!/usr/bin/env python3
"""R003.F.3B Milestone 4 — Live CLI and OpenAI-compatible server smoke tests."""
from __future__ import annotations
import importlib.util
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
PID_DIR = TMP / "pids"
PORT = 18634
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def wait_health(timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("server health timeout")


def post_chat(messages: list[dict], max_tokens: int = 16) -> dict:
    body = json.dumps({
        "model": "qwen38-27b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    # 1. CLI smoke test (27B, bf16=auto, B=32)
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_CONFIG": "metal",
        "FORTHBRAIN_MODEL": "qwen38-27b",
        "FORTHBRAIN_WORKERS": "10",
        "FORTHBRAIN_BATCH_SIZE": "32",
        "FORTHBRAIN_CONTEXT": "2048",
        "FORTHBRAIN_METAL_BF16": "auto",
        "FORTHBRAIN_GEMM": "r002",
        "FORTHBRAIN_ELEM": "native",
        "FORTHBRAIN_QWEN38_27B": MODEL_27B,
    })
    cli_in = "Reply with only the word OK.\n/quit\n"
    res = subprocess.run(
        [GFORTH, str(EXP / "forth/chat.fs")],
        input=cli_in, env=env, cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    (EVIDENCE / "cli-smoke.log").write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr)
    print(f"CLI smoke exit={res.returncode} has_bf16_auto={'bf16=auto' in res.stdout}")

    # 2. Server smoke test (27B, bf16=auto, B=32, 2-turn conversation)
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} busy")
    slog = TMP / "server-smoke.log"
    srv_cmd = [
        str(ROOT / "tools/server/run-server.sh"),
        "--model", "qwen38-27b", "--backend", "metal", "--workers", "10",
        "--batch", "32", "--context", "2048", "--thinking", "off",
        "--preserve", "on", "--gemm", "r002", "--elem", "native",
        "--port", str(PORT), "--log-stats",
    ]
    senv = env.copy()
    with open(slog, "w") as lf:
        proc = subprocess.Popen(srv_cmd, stdout=lf, stderr=subprocess.STDOUT, env=senv, cwd=ROOT)
        tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003f3b-server-smoke")
        tracker.record_child(proc.pid, task="r003f3b-server-smoke")
        try:
            health = wait_health()
            msgs = [{"role": "user", "content": "Remember the code word COBALT-7 and reply with only OK."}]
            r1 = post_chat(msgs, max_tokens=16)
            t1 = r1["choices"][0]["message"]["content"]
            msgs.append({"role": "assistant", "content": t1})
            msgs.append({"role": "user", "content": "What was the code word? Reply with only the code word."})
            r2 = post_chat(msgs, max_tokens=16)
            t2 = r2["choices"][0]["message"]["content"]
        finally:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            tracker.cleanup_owned(kill=False)

    sdoc = {
        "health": health,
        "turn1_reply": t1,
        "turn2_reply": t2,
        "turn1_usage": r1.get("usage"),
        "turn2_usage": r2.get("usage"),
        "pass": ("OK" in t1.upper() and "COBALT" in t2.upper()),
    }
    (EVIDENCE / "server-smoke.json").write_text(json.dumps(sdoc, indent=2) + "\n")
    print(f"Server smoke turn1={t1!r} turn2={t2!r} pass={sdoc['pass']}")
    return 0 if (res.returncode == 0 and sdoc["pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
