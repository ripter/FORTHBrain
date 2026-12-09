#!/usr/bin/env python3
"""010C.2.R — independent server-side reproduction of the 010C.1 editing and
Continue workflows using the Qwen3.8 serializer. Synthetic conversations only.
Uses a private port; never touches an owner-operated server."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[4]
LAUNCHER = str(ROOT / "tools" / "server" / "run-server.sh")
OUT = ROOT / "build" / "tmp" / "010c2r" / "data" / "server-compat-repro.json"
CANARY = "CANARY-9f3a2b-do-not-log"

CONTINUE_NUDGE = "[Continue your last message without repeating its original content.]"
AN_NOTE = "[Author's Note: stay in character and answer briefly.]"


def pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def env() -> dict:
    e = os.environ.copy()
    e["TERM"] = "dumb"
    e["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    e["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-010b")
    e["OPENBLAS_NUM_THREADS"] = "1"
    e.pop("FORTHBRAIN_CHAT_SERIALIZER", None)
    return e


def wait_banner(proc, timeout_s=180.0) -> str:
    lines = []
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"server exited rc={proc.returncode}\n{''.join(lines)}{out}\n{err}")
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            if "stop with SIGINT or SIGTERM" in line:
                return "".join(lines)
        else:
            time.sleep(0.05)
    raise TimeoutError("banner timeout")


def post(base, messages, max_tokens=16, timeout=180.0):
    r = requests.post(
        f"{base}/v1/chat/completions",
        json={
            "model": "qwen35-0.8b",
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
    )
    try:
        body = r.json()
    except Exception:
        body = {"raw": r.text[:2000]}
    return r.status_code, body


def main() -> int:
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        LAUNCHER,
        "--model", "qwen35-0.8b",
        "--port", str(port),
        "--workers", "4",
        "--batch", "8",
        "--context", "4096",
        "--thinking", "off",
        "--preserve", "on",
        "--max-tokens", "32",
        "--log-stats",
        "--chat-serializer", "qwen38-27b",
    ]
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace", bufsize=1,
    )
    results: dict = {"command": " ".join(cmd), "port": port, "steps": []}
    try:
        banner = wait_banner(proc)
        results["banner_context_line"] = [
            ln.strip() for ln in banner.splitlines() if "context capacity" in ln
        ]
        h = requests.get(f"{base}/health", timeout=30).json()
        results["health"] = h

        card = ("You are a synthetic test persona. " * 40) + CANARY
        results["card_bytes"] = len(card)

        # 1 — leading system card + first user turn (empty state -> replay)
        m1 = [
            {"role": "system", "content": card},
            {"role": "user", "content": "Reply with exactly: ALPHA"},
        ]
        sc, j1 = post(base, m1)
        results["steps"].append({"step": "turn1_leading_card", "status": sc,
                                 "x_fb": j1.get("x_fb"), "usage": j1.get("usage"),
                                 "reply": (j1.get("choices") or [{}])[0].get("message", {}).get("content")})
        a1 = (j1.get("choices") or [{}])[0].get("message", {}).get("content", "")

        # 2 — compatible append -> reuse
        m2 = m1 + [
            {"role": "assistant", "content": a1},
            {"role": "user", "content": "Reply with exactly: BETA"},
        ]
        sc, j2 = post(base, m2)
        results["steps"].append({"step": "turn2_append_reuse", "status": sc,
                                 "x_fb": j2.get("x_fb"), "usage": j2.get("usage"),
                                 "reply": (j2.get("choices") or [{}])[0].get("message", {}).get("content")})
        a2 = (j2.get("choices") or [{}])[0].get("message", {}).get("content", "")

        # 3 — edit an earlier user message -> prefix-mismatch replay
        m3 = [
            {"role": "system", "content": card},
            {"role": "user", "content": "Reply with exactly: ALPHA-EDITED"},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": "Reply with exactly: BETA"},
        ]
        sc, j3 = post(base, m3)
        results["steps"].append({"step": "turn3_edit_replay", "status": sc,
                                 "x_fb": j3.get("x_fb"), "usage": j3.get("usage"),
                                 "reply": (j3.get("choices") or [{}])[0].get("message", {}).get("content")})

        # 4 — Continue after an edited assistant: interspersed system turn
        m4 = [
            {"role": "system", "content": card},
            {"role": "user", "content": "Reply with exactly: ALPHA-EDITED"},
            {"role": "assistant", "content": "ALPHA-EDITED, 1, 2"},
            {"role": "system", "content": CONTINUE_NUDGE},
        ]
        sc, j4 = post(base, m4)
        results["steps"].append({"step": "turn4_continue_after_edit", "status": sc,
                                 "x_fb": j4.get("x_fb"), "usage": j4.get("usage"),
                                 "reply": (j4.get("choices") or [{}])[0].get("message", {}).get("content")})

        # 5 — mid-history Author's Note: interspersed system turn after turns
        m5 = [
            {"role": "system", "content": card},
            {"role": "user", "content": "Reply with exactly: ALPHA"},
            {"role": "assistant", "content": a1},
            {"role": "system", "content": AN_NOTE},
            {"role": "user", "content": "Reply with exactly: GAMMA"},
        ]
        sc, j5 = post(base, m5)
        results["steps"].append({"step": "turn5_authors_note", "status": sc,
                                 "x_fb": j5.get("x_fb"), "usage": j5.get("usage"),
                                 "reply": (j5.get("choices") or [{}])[0].get("message", {}).get("content")})

        # 6 — oversized request must be rejected with a useful error
        big = ("padding sentence for capacity overflow testing. " * 600)
        m6 = [
            {"role": "system", "content": card},
            {"role": "user", "content": big},
        ]
        sc, j6 = post(base, m6, max_tokens=8)
        results["steps"].append({"step": "oversized_rejected", "status": sc, "body": j6})

        # 7 — recoverable state: a short valid request still works afterwards
        m7 = [
            {"role": "system", "content": card},
            {"role": "user", "content": "Reply with exactly: DELTA"},
        ]
        sc, j7 = post(base, m7)
        results["steps"].append({"step": "post_overflow_recovery", "status": sc,
                                 "x_fb": j7.get("x_fb"), "usage": j7.get("usage"),
                                 "reply": (j7.get("choices") or [{}])[0].get("message", {}).get("content")})

        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=30)
        results["shutdown_rc"] = proc.returncode
        results["stdout_tail"] = out[-6000:]
        results["stderr_tail"] = err[-2000:]
        stats = [ln for ln in out.splitlines() if ln.startswith("[stats] ")]
        results["stats_lines"] = stats
        results["canary_in_stats"] = any(CANARY in ln for ln in stats)
        results["canary_in_stdout"] = CANARY in out
        results["card_text_in_stats"] = any("synthetic test persona" in ln for ln in stats)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: v for k, v in results.items()
                      if k not in ("stdout_tail", "stderr_tail", "health")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
