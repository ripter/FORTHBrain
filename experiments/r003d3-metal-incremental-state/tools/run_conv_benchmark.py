#!/usr/bin/env python3
"""R003.D.3 five-turn conversation benchmark (plus edited Continue + unrelated turn).

Compares sequentially with identical model bytes, serialization, context capacity,
sampling configuration, and max_tokens=16:
  1. native-r002-reuse-on  (CPU, workers=8, batch=8, gemm=r002, elem=native, reuse=on)
  2. metal-b16-reuse-off   (Metal grouped, workers=8, batch=16, reuse=off)
  3. metal-b16-reuse-on    (Metal grouped, workers=8, batch=16, reuse=on)
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
PID_DIR = ROOT / "build/tmp/r003d3/pids"
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
CARD = json.loads((EXP / "tools/card_prompt.json").read_text())

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)

CONFIGS = {
    "native-r002-reuse-on": ["--backend", "native", "--workers", "8", "--batch", "8",
                             "--gemm", "r002", "--elem", "native", "--reuse", "on"],
    "metal-b16-reuse-off": ["--backend", "metal", "--workers", "8", "--batch", "16", "--reuse", "off"],
    "metal-b16-reuse-on": ["--backend", "metal", "--workers", "8", "--batch", "16", "--reuse", "on"],
}
ORDER = ["native-r002-reuse-on", "metal-b16-reuse-off", "metal-b16-reuse-on"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def snapshot_host(path: Path) -> None:
    parts = []
    for cmd in (["date", "-u"], ["sysctl", "vm.swapusage"], ["vm_stat"], ["ps", "-eo", "pid,ppid,pcpu,pmem,rss,comm"]):
        p = subprocess.run(cmd, capture_output=True, text=True)
        parts.append(f"$ {' '.join(cmd)}\n{p.stdout}{p.stderr}\n")
    path.write_text("\n".join(parts))


def stream_request(port: int, messages: list[dict], max_tokens: int = 16) -> dict:
    payload = {
        "model": "qwen35-0.8b",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttfc_ms = None
    chunks = []
    usage = None
    x_fb = None
    finish = None
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data: "):
                continue
            d = ln[6:]
            if d == "[DONE]":
                break
            ev = json.loads(d)
            if ev.get("choices"):
                c0 = ev["choices"][0]
                delta = c0.get("delta", {})
                if delta.get("content"):
                    if ttfc_ms is None:
                        ttfc_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(delta["content"])
                if c0.get("finish_reason") is not None:
                    finish = c0["finish_reason"]
            if "usage" in ev:
                usage = ev["usage"]
            if "x_fb" in ev:
                x_fb = ev["x_fb"]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if ttfc_ms is None:
        ttfc_ms = wall_ms
    assert usage is not None and x_fb is not None, "missing usage/x_fb in SSE response"
    return {
        "content": "".join(chunks),
        "finish_reason": finish,
        "client_ttfc_ms": ttfc_ms,
        "client_wall_ms": wall_ms,
        "usage": usage,
        "x_fb": x_fb,
    }


def parse_max_rss(stderr_text: str) -> int | None:
    m = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", stderr_text, re.MULTILINE)
    return int(m.group(1)) if m else None


def run_one(cfg_name: str, rep: int) -> dict:
    port = free_port()
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(ROOT / "build/tmp/r003d3"),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_MODELS_DIR": str(ROOT / "build/models"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_METAL_MODE": "grouped",
        "TERM": "dumb",
    })
    server_cmd = [
        "/usr/bin/time", "-l",
        str(ROOT / "tools/server/run-server.sh"),
        "--model", "qwen35-0.8b",
        "--context", "2048",
        "--host", "127.0.0.1", "--port", str(port),
        "--temperature", "0",
        "--chat-serializer", "qwen38-27b", "--thinking", "off", "--preserve", "on",
        "--log-stats",
        *CONFIGS[cfg_name],
    ]
    log_path = EVIDENCE / f"bench-{cfg_name}-r{rep}.log"
    err_path = EVIDENCE / f"bench-{cfg_name}-r{rep}.stderr"
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003d3-bench-{cfg_name}-r{rep}")
    tracker.record_own()
    turns_out = []
    with log_path.open("w+") as lf, err_path.open("w+") as ef:
        proc = subprocess.Popen(server_cmd, cwd=ROOT, env=env, stdout=lf, stderr=ef)
        tracker.record_child(proc.pid, task=f"r003d3-bench-{cfg_name}-r{rep}", extra={"port": port})
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError(f"bench server exited early rc={proc.returncode}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as r:
                        h = json.loads(r.read().decode())
                    if h.get("ready"):
                        break
                except Exception:
                    time.sleep(0.2)
            else:
                raise TimeoutError("bench server /health timeout")

            # Warm-up (excluded from measured 5-turn conversation)
            _warm = stream_request(port, [{"role": "user", "content": "Hi"}], max_tokens=2)

            # Measured 5-turn growing character-card conversation
            messages = [{"role": "system", "content": CARD["system"]}]
            for i, user_msg in enumerate(CARD["turns"], start=1):
                messages.append({"role": "user", "content": user_msg})
                resp = stream_request(port, messages, max_tokens=16)
                turns_out.append({"label": f"turn_{i}", "turn": i, **resp})
                messages.append({"role": "assistant", "content": resp["content"]})

            # Turn 6: Edited assistant history + Continue nudge
            ec = CARD["edited_continue"]
            edit_msgs = [
                {"role": "system", "content": ec["system"]},
                {"role": "user", "content": ec["user_1"]},
                {"role": "assistant", "content": ec["assistant_1_edited"]},
                {"role": "user", "content": ec["user_2"]},
                {"role": "system", "content": ec["continue_nudge"]},
            ]
            t_edit = stream_request(port, edit_msgs, max_tokens=16)
            turns_out.append({"label": "edited_continue", "turn": 6, **t_edit})

            # Turn 7: Unrelated conversation
            unrel = CARD["unrelated"]
            unrel_msgs = [
                {"role": "system", "content": unrel["system"]},
                {"role": "user", "content": unrel["user"]},
            ]
            t_unrel = stream_request(port, unrel_msgs, max_tokens=16)
            turns_out.append({"label": "unrelated", "turn": 7, **t_unrel})
        finally:
            try:
                cp = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True)
                child_pids = [int(x) for x in cp.stdout.split() if x.strip().isdigit()]
                if child_pids:
                    for cpid in child_pids:
                        try:
                            os.kill(cpid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                else:
                    proc.terminate()
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            tracker.cleanup_owned()
            tracker.remove_own()

    stderr_text = err_path.read_text()
    rss_bytes = parse_max_rss(stderr_text)
    raw_stats = [ln for ln in log_path.read_text().splitlines() if ln.startswith("[stats]")]
    # Keep stderr merged cleanly at end of log and remove extra stderr file
    log_path.write_text(log_path.read_text() + "\n--- /usr/bin/time -l stderr ---\n" + stderr_text)
    err_path.unlink(missing_ok=True)
    record = {
        "config": cfg_name,
        "rep": rep,
        "peak_rss_bytes": rss_bytes,
        "stats_lines": raw_stats,
        "turns": turns_out,
        "log": str(log_path.relative_to(EXP)),
    }
    (EVIDENCE / f"bench-{cfg_name}-r{rep}.json").write_text(json.dumps(record, indent=2) + "\n")
    t5 = turns_out[4]
    conv_ms = sum(t["client_wall_ms"] for t in turns_out[:5])
    print(
        f"  {cfg_name} r{rep}: 5t_wall={conv_ms:.1f}ms t5_ttfc={t5['client_ttfc_ms']:.1f}ms "
        f"t5_reused={t5['x_fb']['reused_tokens']}/{t5['usage']['prompt_tokens']} "
        f"rss={(rss_bytes or 0)/(1024*1024):.1f}MiB",
        flush=True,
    )
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Run 1 repetition instead of 3")
    args = ap.parse_args()
    reps = 1 if args.quick else 3

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_host(EVIDENCE / "host-resources-before-bench.txt")
    manifest = {"model": MODEL, "reps": reps, "order": ORDER, "runs": []}
    for rep in range(reps):
        rotated = ORDER[rep:] + ORDER[:rep]
        print(f"=== Rep {rep} ({rotated}) ===", flush=True)
        for cfg in rotated:
            rec = run_one(cfg, rep)
            manifest["runs"].append({
                "config": cfg, "rep": rep,
                "json": f"evidence/bench-{cfg}-r{rep}.json",
                "log": rec["log"],
            })
    snapshot_host(EVIDENCE / "host-resources-after-bench.txt")
    assert bench_pids.verify_no_owned(PID_DIR), "owned benchmark server remained"
    (EVIDENCE / "bench-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("CONVERSATION BENCHMARK COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
