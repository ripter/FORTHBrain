#!/usr/bin/env python3
"""Exercise the experimental Metal backend through the real HTTP server."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
EVIDENCE = EXP / "evidence"
PID_DIR = ROOT / "build/tmp/r003bc/pids"
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port: int, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def content(response: dict) -> str:
    return response["choices"][0]["message"]["content"]


def payload(max_tokens: int, *, seed: int | None = None,
            temperature: float = 0.0, stream: bool = False) -> dict:
    result = {"model": "qwen35-0.8b",
              "messages": [{"role": "user", "content": "The capital of France is"}],
              "temperature": temperature, "max_tokens": max_tokens,
              "stream": stream}
    if seed is not None:
        result["seed"] = seed
    if stream:
        result["stream_options"] = {"include_usage": True}
    return result


def main() -> int:
    EVIDENCE.mkdir(exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = os.environ.copy()
    env.update({"FORTHBRAIN_LIBDIR": str(ROOT / "build"),
                "FORTHBRAIN_MODELS_DIR": str(ROOT / "build/models"),
                "FORTHBRAIN_QWEN35_08B": MODEL,
                "XDG_CACHE_HOME": str(ROOT / "build/tmp/r003bc/cache")})
    command = [str(ROOT / "tools/server/run-server.sh"),
               "--model", "qwen35-0.8b", "--backend", "metal",
               "--workers", "8", "--batch", "8", "--context", "512",
               "--port", str(port), "--temperature", "0", "--log-stats"]
    log_path = EVIDENCE / "server-metal.log"
    responses = {"port": port, "command": command, "tests": {}}
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003bc-server")
    tracker.record_own()
    with log_path.open("w+") as log:
        log.write("# command=" + json.dumps(command) + "\n")
        log.flush()
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
        tracker.record_child(proc.pid, task="r003bc-server", extra={"port": port})
        try:
            deadline = time.time() + 90
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early with {proc.returncode}; see {log_path}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as reply:
                        health = json.loads(reply.read())
                    if health.get("ready"):
                        break
                except (OSError, ValueError):
                    pass
                if time.time() >= deadline:
                    raise TimeoutError("server health timeout")
                time.sleep(0.2)
            responses["tests"]["health"] = health

            first = request(port, payload(4))
            second = request(port, payload(4))
            if content(first) != content(second) or not content(first):
                raise RuntimeError("repeated greedy server responses differ or are empty")
            responses["tests"]["greedy_repeat"] = {"first": first, "second": second,
                                                   "identical": True}

            seeded1 = request(port, payload(4, seed=4242, temperature=0.7))
            seeded2 = request(port, payload(4, seed=4242, temperature=0.7))
            if content(seeded1) != content(seeded2):
                raise RuntimeError("seeded server responses differ")
            responses["tests"]["seeded_repeat"] = {"first": seeded1, "second": seeded2,
                                                   "identical": True}

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload(4, stream=True)).encode(),
                headers={"Content-Type": "application/json"})
            events = []
            with urllib.request.urlopen(req, timeout=120) as reply:
                for raw in reply:
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("data:"):
                        events.append(line[5:].strip())
            if "[DONE]" not in events or not any("content" in event for event in events[:-1]):
                raise RuntimeError("SSE stream lacks content or DONE")
            responses["tests"]["streaming"] = {"events": events, "ok": True}

            # Deterministic transport cancellation: close a long stream after
            # its first SSE event, then prove the serial server serves health.
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload(64, stream=True)).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as reply:
                for raw in reply:
                    if raw.startswith(b"data:"):
                        responses["tests"]["cancelled_first_event"] = raw.decode().strip()
                        break
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=30) as reply:
                responses["tests"]["health_after_cancel"] = json.loads(reply.read())

            log.flush()
            log.seek(0)
            server_text = log.read()
            if "gpu_total_q8_calls=0" in server_text or "gpu_total_q8_calls=" not in server_text:
                raise RuntimeError("server stats do not show real GPU calls")
            if "metal-experimental-hybrid" not in server_text:
                raise RuntimeError("server did not select Metal backend")
            responses["ok"] = True
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    tracker.cleanup_owned(kill=True)
            tracker.cleanup_owned(kill=False)
            tracker.remove_own()
            log.flush()
    (EVIDENCE / "server-responses.json").write_text(json.dumps(responses, indent=2) + "\n")
    if not bench_pids.verify_no_owned(PID_DIR):
        raise RuntimeError("owned server process remains alive")
    print(f"server test PASS on dynamic port {port}; logs={log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
