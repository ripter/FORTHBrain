#!/usr/bin/env python3
"""Validate OpenAI/SillyTavern-compatible server with R003.D.2 batched Metal."""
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
PID_DIR = ROOT / "build/tmp/r003d2/pids"
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port: int, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def test_mode(mode: str, batch: int) -> dict:
    port = free_port()
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(ROOT / "build/tmp/r003d2"),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_MODELS_DIR": str(ROOT / "build/models"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_METAL_MODE": mode,
    })
    cmd = [
        str(ROOT / "tools/server/run-server.sh"),
        "--model", "qwen35-0.8b", "--backend", "metal",
        "--workers", "8", "--batch", str(batch), "--context", "512",
        "--host", "127.0.0.1", "--port", str(port),
        "--temperature", "0", "--log-stats",
    ]
    log_path = EVIDENCE / f"server-metal-{mode}-b{batch}.log"
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003d2-server-{mode}-b{batch}")
    tracker.record_own()
    out: dict = {"mode": mode, "batch": batch, "port": port, "log": str(log_path.relative_to(EXP))}
    with log_path.open("w+") as lf:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        tracker.record_child(proc.pid, task=f"r003d2-server-{mode}-b{batch}", extra={"port": port})
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early rc={proc.returncode}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as r:
                        health = json.loads(r.read().decode())
                    if health.get("ready"):
                        out["health"] = health
                        break
                except Exception:
                    time.sleep(0.2)
            else:
                raise TimeoutError("server /health timeout")

            with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
                models = json.loads(r.read().decode())
            out["models"] = [m["id"] for m in models.get("data", [])]

            # Repeated greedy
            gp = {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "The capital of France is"}],
                  "temperature": 0.0, "max_tokens": 6, "stream": False}
            g1 = post(port, gp)["choices"][0]["message"]["content"]
            g2 = post(port, gp)["choices"][0]["message"]["content"]
            assert g1 == g2 and g1.strip(), f"greedy mismatch: {g1!r} vs {g2!r}"
            out["greedy_reply"] = g1

            # Seeded
            sp = {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "The capital of France is"}],
                  "temperature": 0.7, "seed": 12345, "max_tokens": 6, "stream": False}
            s1 = post(port, sp)["choices"][0]["message"]["content"]
            s2 = post(port, sp)["choices"][0]["message"]["content"]
            assert s1 == s2 and s1.strip(), f"seeded mismatch: {s1!r} vs {s2!r}"
            out["seeded_reply"] = s1

            # SSE streaming
            sse_p = dict(gp, stream=True, stream_options={"include_usage": True})
            sreq = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(sse_p).encode(),
                                          headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(sreq, timeout=60) as r:
                sraw = r.read().decode()
            assert "data: [DONE]" in sraw and "usage" in sraw, "SSE incomplete"
            out["sse_ok"] = True

            # Cancellation & recovery
            cancel_p = dict(gp, max_tokens=24, stream=True)
            creq = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(cancel_p).encode(),
                                          headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(creq, timeout=60) as r:
                _first_chunk = r.readline()
            time.sleep(0.3)
            g3 = post(port, gp)["choices"][0]["message"]["content"]
            assert g3 == g1, f"post-cancel recovery mismatch: {g3!r} vs {g1!r}"
            out["cancel_recovery_ok"] = True
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            tracker.cleanup_owned()
            tracker.remove_own()

    text = log_path.read_text()
    stats = [ln for ln in text.splitlines() if ln.startswith("[stats]")]
    assert stats, f"missing [stats] lines in {log_path}"
    out["stats_sample"] = stats[0]
    kv = dict(re.findall(r"(\w+)=([^\s]+)", stats[0]))
    if mode == "grouped" and batch >= 8:
        assert int(kv.get("batch", "0")) == batch, f"expected batch={batch}, got {kv}"
        assert int(kv.get("gpu_gemm", "0")) > 0, f"expected gpu_gemm>0, got {kv}"
        assert int(kv.get("gpu_cmd_buffers", "0")) < int(kv.get("gpu_tok_proj", "0")), \
            f"expected cmd_buffers < tok_proj, got {kv}"
    out["ok"] = True
    print(f"server {mode} B={batch}: PASS ({stats[0]})", flush=True)
    return out


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "grouped_b8": test_mode("grouped", 8),
        "sync_b1": test_mode("sync", 1),
    }
    res["ok"] = all(v["ok"] for v in res.values())
    assert bench_pids.verify_no_owned(PID_DIR), "owned server process still alive"
    (EVIDENCE / "server-validation.json").write_text(json.dumps(res, indent=2) + "\n")
    print("SERVER VALIDATION COMPLETE: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())