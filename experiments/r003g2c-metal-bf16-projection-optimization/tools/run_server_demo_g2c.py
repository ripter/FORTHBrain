#!/usr/bin/env python3
"""R003.G.2C — OpenAI-compatible server graph=4 + q8opt + optimized vsum + BF16 selector a7 demonstration (27B)."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence" / "cli-server"
ASG = ROOT / "build/tmp/r003g2c"
MODEL = "/Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
PORT = 18643


def load_bp():
    spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)  # type: ignore
    return bp


def http_json(method: str, path: str, body: dict | None = None, timeout: float = 120.0):
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return r.status, raw, dict(r.headers)


def stream_chat(messages: list[dict], max_tokens: int = 8, cancel_after: int | None = None):
    body = {
        "model": "qwen38-27b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    payload = json.dumps(body).encode()
    s = socket.create_connection(("127.0.0.1", PORT), timeout=120)
    req = (
        "POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{PORT}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode() + payload
    s.sendall(req)
    f = s.makefile("rb")
    status_line = f.readline().decode(errors="replace").strip()
    headers = {}
    while True:
        line = f.readline()
        if not line or line in (b"\r\n", b"\n"):
            break
        if b":" in line:
            k, v = line.decode(errors="replace").split(":", 1)
            headers[k.strip().lower()] = v.strip()
    chunks = []
    raw_lines = []
    closed_early = False
    while True:
        line = f.readline()
        if not line:
            break
        text = line.decode(errors="replace").rstrip("\r\n")
        raw_lines.append(text)
        if text.startswith("data:"):
            data = text[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
                delta = obj.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content")
                if content:
                    chunks.append(content)
                    if cancel_after is not None and len(chunks) >= cancel_after:
                        closed_early = True
                        break
            except Exception:
                pass
    try:
        s.close()
    except Exception:
        pass
    return status_line, headers, "".join(chunks), raw_lines, closed_early


def wait_ready(proc, log_path: Path):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("server exited before ready")
        try:
            st, raw, _ = http_json("GET", "/health", timeout=2.0)
            if st == 200:
                return json.loads(raw)
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not become healthy")


def read_stats(log_path: Path):
    if not log_path.exists():
        return []
    lines = log_path.read_text(errors="replace").splitlines()
    out = []
    for line in lines:
        if line.startswith("[stats]"):
            rec = {}
            for m in re.finditer(r"(\w+)=([^\s]+)", line):
                rec[m.group(1)] = m.group(2)
            out.append(rec)
    return out


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    (ASG / "pids").mkdir(parents=True, exist_ok=True)
    bp = load_bp()
    tracker = bp.OwnedProcessTracker(ASG / "pids", task="r003g2c-server-demo")
    tracker.record_own()
    log_path = EV / "server-27b-graph4-a7.log"
    err_path = EV / "server-27b-graph4-a7.err"
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(ASG),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN38_27B": MODEL,
        "FORTHBRAIN_MODELS_DIR": str(Path(MODEL).parent) + "/",
        "FORTHBRAIN_GFORTH": os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast")),
        "FORTHBRAIN_METAL_KERNEL": "q8opt",
        "FORTHBRAIN_METAL_BF16_KERNEL": "a7",
    })
    cmd = [
        str(ROOT / "tools/server/run-server.sh"),
        "--model", "qwen38-27b", "--backend", "metal", "--graph", "4",
        "--port", str(PORT), "--host", "127.0.0.1",
        "--workers", "10", "--batch", "8", "--context", "4096",
        "--gemm", "r002", "--elem", "native", "--vsum", "optimized",
        "--thinking", "off", "--preserve", "on",
        "--max-tokens", "16", "--log-stats",
    ]
    lf = log_path.open("wb")
    ef = err_path.open("wb")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=ef, start_new_session=True)
    tracker.record_child(proc.pid, task="r003g2c-server-demo")
    results = {"command": " ".join(cmd), "pid": proc.pid, "steps": {}}
    ok = True
    try:
        health = wait_ready(proc, log_path)
        results["steps"]["health"] = health
        results["health_vsum_optimized"] = (
            health.get("model", {}).get("metal_vsum") == "optimized"
            and health.get("model", {}).get("metal_vsum_selector") == "optimized")
        results["health_q8opt"] = (
            health.get("model", {}).get("metal_kernel") == "q8opt"
            and health.get("model", {}).get("metal_q8_decode") == "s32_r1_u16"
            and str(health.get("model", {}).get("metal_q8_gemm", "")).startswith("r4_b8(B32,M>=1024,K>=4096)"))
        results["health_bf16_a7"] = health.get("model", {}).get("metal_bf16_kernel") == "a7"
        ok = ok and results["health_vsum_optimized"] and results["health_q8opt"] and results["health_bf16_a7"]
        banner_text = log_path.read_text(errors="replace") if log_path.exists() else ""
        results["banner_effective_graph_attn_full"] = "effective graph: attn-full" in banner_text
        results["banner_vsum_optimized"] = "vsum: optimized" in banner_text
        results["banner_q8opt"] = ("kernel: q8opt" in banner_text and
                                   "q8_decode: s32_r1_u16" in banner_text and
                                   "q8_gemm: r4_b8(B32,M>=1024,K>=4096)" in banner_text)
        results["banner_bf16_a7"] = "bf16_kernel: a7" in banner_text
        ok = ok and results["banner_effective_graph_attn_full"] and results["banner_vsum_optimized"] and results["banner_q8opt"] and results["banner_bf16_a7"]
        st, raw, hdr = http_json("GET", "/v1/models")
        models = json.loads(raw)
        ids = [m.get("id") for m in models.get("data", [])]
        results["steps"]["models"] = {"status": st, "ids": ids}
        ok = ok and st == 200 and "qwen38-27b" in ids

        # non-streaming
        body = {
            "model": "qwen38-27b",
            "messages": [{"role": "user", "content": "Say hello in one short word."}],
            "max_tokens": 6, "temperature": 0, "stream": False,
        }
        st, raw, hdr = http_json("POST", "/v1/chat/completions", body)
        obj = json.loads(raw)
        nonstream_text = obj["choices"][0]["message"]["content"]
        results["steps"]["nonstream"] = {
            "status": st, "content": nonstream_text,
            "usage": obj.get("usage"), "finish": obj["choices"][0].get("finish_reason"),
        }
        ok = ok and st == 200 and bool(nonstream_text)

        # streaming
        status_line, shdr, stream_text, raw_lines, _ = stream_chat(
            [{"role": "user", "content": "Count from one to three."}], max_tokens=12)
        results["steps"]["stream"] = {
            "status_line": status_line, "content": stream_text,
            "sse_events": sum(1 for l in raw_lines if l.startswith("data:")),
        }
        ok = ok and "200" in status_line and bool(stream_text)

        # multi-turn growing history with genuine prefix reuse
        turn1_msgs = [{"role": "user", "content": "My favorite color is teal. Remember it."}]
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": "qwen38-27b", "messages": turn1_msgs, "max_tokens": 8,
            "temperature": 0, "stream": False,
        })
        a1 = json.loads(raw)["choices"][0]["message"]["content"]
        results["steps"]["turn1"] = {"status": st, "content": a1}
        time.sleep(0.2)
        stats_before = len(read_stats(log_path))
        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": a1},
            {"role": "user", "content": "What is my favorite color? Reply briefly."},
        ]
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": "qwen38-27b", "messages": turn2_msgs, "max_tokens": 8,
            "temperature": 0, "stream": False,
        })
        a2 = json.loads(raw)["choices"][0]["message"]["content"]
        time.sleep(0.3)
        stats_after = read_stats(log_path)
        last_stats = stats_after[-1] if len(stats_after) > stats_before else (stats_after[-1] if stats_after else {})
        results["steps"]["turn2_reuse"] = {"status": st, "content": a2, "stats": last_stats}
        ok = ok and st == 200 and last_stats.get("replay") == "none" and int(last_stats.get("reused", "0")) > 0

        # edited assistant message -> prefix mismatch/full replay
        edited_msgs = turn1_msgs + [
            {"role": "assistant", "content": "I prefer purple."},
            {"role": "user", "content": "What is my favorite color now?"},
        ]
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": "qwen38-27b", "messages": edited_msgs, "max_tokens": 8,
            "temperature": 0, "stream": False,
        })
        a3 = json.loads(raw)["choices"][0]["message"]["content"]
        time.sleep(0.3)
        stats_edited = read_stats(log_path)
        last_edited = stats_edited[-1] if stats_edited else {}
        results["steps"]["edited_assistant"] = {"status": st, "content": a3, "stats": last_edited}
        ok = ok and st == 200 and bool(last_edited.get("replay")) and last_edited.get("replay") != "none"

        # mid-stream cancellation and recovery
        status_line, _, partial, raw_lines, closed_early = stream_chat(
            [{"role": "user", "content": "Write a long list of numbers, at least thirty tokens."}],
            max_tokens=32, cancel_after=1)
        results["steps"]["cancel"] = {
            "status_line": status_line, "partial": partial, "closed_early": closed_early,
        }
        time.sleep(1.0)
        # recovery request after cancellation
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": "qwen38-27b",
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 4, "temperature": 0, "stream": False,
        }, timeout=120)
        rec_text = json.loads(raw)["choices"][0]["message"]["content"]
        time.sleep(0.3)
        stats_all = read_stats(log_path)
        results["steps"]["recovery"] = {"status": st, "content": rec_text, "stats": stats_all[-1] if stats_all else {}}
        ok = ok and closed_early and st == 200 and bool(rec_text)
        # cancelled finish should be present in the stats log
        cancelled = [s for s in stats_all if s.get("finish") == "cancelled"]
        results["steps"]["cancel"]["cancelled_stats_seen"] = bool(cancelled)
        if cancelled:
            results["steps"]["cancel"]["stats"] = cancelled[-1]
    except Exception as e:
        results["error"] = repr(e)
        ok = False
    finally:
        try:
            proc.send_signal(signal.SIGTERM)
            try:
                rc = proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=10)
        except Exception:
            rc = -1
        lf.close()
        ef.close()
        results["exit_code"] = rc
        results["all_stats"] = read_stats(log_path)
        results["all_stats_vsum_optimized"] = bool(results["all_stats"]) and all(
            s.get("metal_vsum") == "optimized" and s.get("metal_vsum_selector") == "optimized"
            for s in results["all_stats"])
        results["all_stats_q8opt"] = bool(results["all_stats"]) and all(
            s.get("metal_kernel") == "q8opt" and
            s.get("metal_q8_decode") == "s32_r1_u16" and
            str(s.get("metal_q8_gemm", "")).startswith("r4_b8(B32,M>=1024,K>=4096)") and
            s.get("metal_q8_fallbacks") == "0"
            for s in results["all_stats"])
        results["all_stats_bf16_a7"] = bool(results["all_stats"]) and all(
            s.get("metal_bf16_kernel") == "a7" and s.get("metal_bf16_a7_fallbacks") == "0"
            for s in results["all_stats"])
        ok = ok and results["all_stats_vsum_optimized"] and results["all_stats_q8opt"] and results["all_stats_bf16_a7"]
        results["ok"] = bool(ok)
        (EV / "server-27b-graph4-a7.json").write_text(json.dumps(results, indent=2) + "\n")
        tracker.cleanup_owned(kill=False)
        tracker.remove_own()
        results["no_owned_remain"] = bool(bp.verify_no_owned(ASG / "pids"))
        (EV / "server-27b-graph4-a7.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({
        "ok": results.get("ok"), "exit_code": results.get("exit_code"),
        "steps": {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("status", "status_line", "content", "replay", "reused", "new", "finish", "closed_early")}) for k, v in results.get("steps", {}).items()},
        "no_owned_remain": results.get("no_owned_remain"),
    }, indent=2))
    return 0 if results.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
