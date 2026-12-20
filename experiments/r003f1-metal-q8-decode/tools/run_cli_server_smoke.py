#!/usr/bin/env python3
"""Smoke test live R003.F.1 CLI chat and OpenAI/SillyTavern server (27B metal opt)."""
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
TMP = ROOT / "build/tmp/r003f1"
PID_DIR = TMP / "pids"
PORT = int(os.environ.get("R003F1_TEST_PORT", "18633"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def wait_health(port: int, timeout_s: float = 60.0) -> dict | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except Exception:
            time.sleep(0.25)
    return None


def chat_post(port: int, messages: list[dict], max_tokens: int = 16, stream: bool = False) -> dict:
    pl = json.dumps({
        "model": "qwen38-27b",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=pl, headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.monotonic()
    if not stream:
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.loads(r.read().decode())
        return {"body": body, "elapsed_ms": round((time.monotonic() - t0) * 1000, 1)}
    content = []
    usage = None
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            ln = raw.decode("utf-8", errors="replace").strip()
            if ln.startswith("data: ") and ln[6:] != "[DONE]":
                obj = json.loads(ln[6:])
                for ch in obj.get("choices", []):
                    d = ch.get("delta", {}).get("content", "")
                    if d:
                        content.append(d)
                if obj.get("usage"):
                    usage = obj["usage"]
    return {"text": "".join(content), "usage": usage, "elapsed_ms": round((time.monotonic() - t0) * 1000, 1)}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} already in use")

    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_MODELS_DIR": str(Path.home() / "dev/localGGUF"),
        "FORTHBRAIN_METAL_KERNEL": "opt",
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
        "FORTHBRAIN_METAL_MODE": "grouped",
    })
    slog = TMP / "server-smoke.log"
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
    res = {}
    with open(slog, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003f1-server-smoke")
        tracker.record_child(proc.pid, task="r003f1-server-smoke")
        try:
            health = wait_health(PORT, timeout_s=60.0)
            assert health is not None, "server failed health check"
            res["health"] = health
            t1 = chat_post(PORT, [
                {"role": "user", "content": "Remember the codeword COBALT-9. Reply with OK only."}
            ], max_tokens=8, stream=False)
            t1_txt = t1["body"]["choices"][0]["message"]["content"]
            t2 = chat_post(PORT, [
                {"role": "user", "content": "Remember the codeword COBALT-9. Reply with OK only."},
                {"role": "assistant", "content": t1_txt},
                {"role": "user", "content": "What was the codeword?"},
            ], max_tokens=16, stream=True)
            res["turn1"] = {"text": t1_txt, "elapsed_ms": t1["elapsed_ms"], "usage": t1["body"].get("usage")}
            res["turn2_sse"] = t2
            assert "COBALT-9" in t2["text"] or "COBALT" in t2["text"], f"recall failed: {t2}"
        finally:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            tracker.cleanup_owned(kill=False)

    log_txt = slog.read_text(errors="replace")
    (EVIDENCE / "server-smoke.log").write_text(log_txt)
    assert "kernel: opt" in log_txt or "metal_kernel=opt" in log_txt, "missing kernel=opt in server log"
    res["ok"] = True
    res["server_exit"] = proc.returncode
    (EVIDENCE / "server-smoke.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"SERVER SMOKE OK: turn1={res['turn1']['text']!r} turn2={res['turn2_sse']['text']!r}")

    # CLI chat smoke (non-interactive stdin)
    cli_env = env.copy()
    cli_env.update({
        "FORTHBRAIN_CONFIG": "metal",
        "FORTHBRAIN_STATS": "1",
        "FORTHBRAIN_MODEL": "qwen38-27b",
        "FORTHBRAIN_WORKERS": "10",
        "FORTHBRAIN_BATCH_SIZE": "16",
        "FORTHBRAIN_CONTEXT": "4096",
        "FORTHBRAIN_STATE_REUSE": "on",
        "FORTHBRAIN_GEMM": "r002",
        "FORTHBRAIN_ELEM": "native",
    })
    gforth = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
    p = subprocess.run(
        [gforth, str(EXP / "forth/chat.fs")],
        input="Reply with OK only.\n/quit\n",
        text=True, capture_output=True, env=cli_env, cwd=ROOT, timeout=180,
    )
    (EVIDENCE / "cli-smoke.log").write_text(p.stdout + p.stderr)
    assert p.returncode == 0 and "kernel=opt" in p.stdout, f"cli smoke failed:\n{p.stdout[-1000:]}\n{p.stderr[-500:]}"
    print("CLI SMOKE OK (kernel=opt verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
