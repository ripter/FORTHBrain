#!/usr/bin/env python3
"""FORTHBrain 009I.6 — Standalone Server Benchmark (Qwen3.5-0.8B)."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent.parent.parent
LAUNCHER = str(ROOT / "tools" / "server" / "run-server.sh")
PID_DIR = ROOT / "build" / "tmp" / "009i6r" / "pids"

_bp_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(bench_pids)


def pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TERM"] = "dumb"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "tmp" / "009i6r" / "gforth-cache")
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def wait_banner(proc: subprocess.Popen, timeout_s: float = 60.0) -> str:
    lines: list[str] = []
    deadline = time.time() + timeout_s
    while time.time() < timeout_s + deadline:
        if time.time() >= deadline:
            break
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


def close_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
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


CARD_SYS = (
    "You are Sera Voss, quartermaster of a high-altitude meteorological station perched on "
    "the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews "
    "supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. "
    "Setting: isolated stone observatory above timberline where winter fronts cut off the switchback "
    "trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, "
    "distinguish verified readings from estimates, and prioritize crew safety without theatrics."
)
TURN1_USER = (
    "Sera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells "
    "missed the winch sled before the fog closed in. Reply with one crisp sentence under 20 words "
    "confirming tonight's shelter check and the mast plan."
)
TURN2_USER = "Confirm the reserve kerosene drum count in the north hut in one short sentence."

CONFIGS = [
    ("incumbent", ["--gemm", "incumbent", "--elem", "incumbent"]),
    ("elem_native", ["--gemm", "incumbent", "--elem", "native"]),
    ("r002_elem_native", ["--gemm", "r002", "--elem", "native"]),
]


def run_config(tracker: bench_pids.OwnedProcessTracker, name: str, extra_args: list[str], reps: int = 3) -> dict:
    port = pick_port()
    cmd = [
        LAUNCHER,
        "--model", "qwen35-0.8b",
        "--port", str(port),
        "--workers", "8",
        "--batch", "8",
        "--context", "1024",
        "--temperature", "0",
        "--max-tokens", "128",
        "--thinking", "off",
        "--preserve", "on",
        "--chat-serializer", "qwen38-27b",
        "--log-stats",
        *extra_args,
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=server_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    tracker.record_child(proc.pid, task=f"009i6-server-{name}")
    try:
        banner = wait_banner(proc)
        health = requests.get(f"http://127.0.0.1:{port}/health", timeout=10.0).json()
        assert health["model"]["elem"] == ("native" if "elem_native" in name else "incumbent"), health
        assert health["model"]["gemm"] == ("r002" if "r002" in name else "incumbent"), health

        base = f"http://127.0.0.1:{port}/v1"

        def post_chat(msgs: list[dict], max_tok: int = 16) -> tuple[dict, float]:
            t0 = time.perf_counter()
            resp = requests.post(
                f"{base}/chat/completions",
                json={"model": "qwen35-0.8b", "messages": msgs, "temperature": 0, "max_tokens": max_tok},
                timeout=60.0,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            return resp.json(), dt_ms

        m_t1 = [
            {"role": "system", "content": CARD_SYS},
            {"role": "user", "content": TURN1_USER},
        ]
        # Warmup turn1 + turn2
        w1, _ = post_chat(m_t1, 128)
        assert w1["choices"][0].get("finish_reason") == "stop", w1["choices"][0]
        a1_ref = w1["choices"][0]["message"]["content"]
        m_t2_ref = m_t1 + [
            {"role": "assistant", "content": a1_ref},
            {"role": "user", "content": TURN2_USER},
        ]
        w2, _ = post_chat(m_t2_ref, 32)
        a2_ref = w2["choices"][0]["message"]["content"]

        t1_runs = []
        t2_runs = []
        for rep in range(reps):
            # Force full fresh replay for Turn 1 by sending short reset prompt first
            post_chat([{"role": "user", "content": f"Reset marker {rep}."}], 1)
            r1, wall1 = post_chat(m_t1, 128)
            assert r1["choices"][0]["message"]["content"] == a1_ref
            assert r1["x_fb"]["replayed"] is True
            t1_runs.append({"rep": rep, "wall_ms": round(wall1, 3), "x_fb": r1["x_fb"]})

            r2, wall2 = post_chat(m_t2_ref, 32)
            assert r2["choices"][0]["message"]["content"] == a2_ref
            if r2["x_fb"]["replayed"] is not False:
                raise RuntimeError(f"Expected incremental reuse on Turn 2, got x_fb={r2['x_fb']} a1={a1_ref!r}")
            assert r2["x_fb"]["reused_tokens"] > 0
            t2_runs.append({"rep": rep, "wall_ms": round(wall2, 3), "x_fb": r2["x_fb"]})

        return {
            "config": name,
            "args": extra_args,
            "banner_excerpt": banner.strip(),
            "health": health,
            "turn1_text": a1_ref,
            "turn2_text": a2_ref,
            "turn1_runs": t1_runs,
            "turn2_runs": t2_runs,
        }
    finally:
        close_proc(proc)
        tracker.cleanup_owned(kill=True)
        assert tracker.verify_none_running(), "Owned server process still running"


def main() -> int:
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR)
    results = []
    for name, extra in CONFIGS:
        res = run_config(tracker, name, extra, reps=3)
        results.append(res)
        for t in ("turn1_runs", "turn2_runs"):
            for r in res[t]:
                xf = r["x_fb"]
                print(
                    f"SERVER_BENCH cfg={name} phase={t} rep={r['rep']} "
                    f"wall_ms={r['wall_ms']} prefill_us={xf.get('prefill_us')} "
                    f"decode_us={xf.get('decode_us')} ttft_us={xf.get('ttft_us')} "
                    f"total_us={xf.get('total_us')} "
                    f"reused={xf.get('reused_tokens')} new={xf.get('new_prompt_tokens')} "
                    f"replayed={xf.get('replayed')} eff_b={xf.get('batch_effective')}",
                    flush=True,
                )
    assert results[0]["turn1_text"] == results[1]["turn1_text"] == results[2]["turn1_text"]
    assert results[0]["turn2_text"] == results[1]["turn2_text"] == results[2]["turn2_text"]
    assert not list(PID_DIR.glob("*.json")), f"Live PID files remain: {list(PID_DIR.glob('*.json'))}"
    out_json = ROOT / "build" / "tmp" / "009i6r" / "data" / "server-bench-raw.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"configs": results}, indent=2) + "\n")
    print("009I6_SERVER_BENCH_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
