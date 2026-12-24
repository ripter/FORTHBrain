#!/usr/bin/env python3
"""R003.G.2D — OpenAI-compatible server demonstration for the strict
recurrent-gating selector (`FORTHBRAIN_METAL_REC_KERNEL=opt`, graph=4, q8opt,
BF16 a7, optimized vsum). Default is the verified bounded 27B loopback demo
(port 18645); DEMO_MODEL_TAG=08b selects the exploratory 0.8B probe."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence" / "cli-server"
ASG = ROOT / "build/tmp/r003g2d"
MODEL_TAG = os.environ.get("DEMO_MODEL_TAG", "27b")
if MODEL_TAG == "08b":
    MODEL = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
    MODEL_ID = "qwen35-0.8b"; PORT = 18644; WORKERS = "8"; BATCH = "8"
else:
    MODEL = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
    MODEL_ID = "qwen38-27b"; PORT = 18645; WORKERS = "10"; BATCH = "8"


def load_bp():
    spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
    bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp); return bp


def http_json(method, path, body=None, timeout=120.0):
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read(), dict(r.headers)


def stream_chat(messages, max_tokens=8, cancel_after=None):
    body = {"model": MODEL_ID, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True}
    payload = json.dumps(body).encode()
    s = socket.create_connection(("127.0.0.1", PORT), timeout=120)
    req = ("POST /v1/chat/completions HTTP/1.1\r\n"
           f"Host: 127.0.0.1:{PORT}\r\n"
           "Content-Type: application/json\r\n"
           f"Content-Length: {len(payload)}\r\n"
           "Connection: close\r\n\r\n").encode() + payload
    s.sendall(req); f = s.makefile("rb")
    status_line = f.readline().decode(errors="replace").strip()
    headers = {}
    while True:
        line = f.readline()
        if not line or line in (b"\r\n", b"\n"):
            break
        if b":" in line:
            k, v = line.decode(errors="replace").split(":", 1)
            headers[k.strip().lower()] = v.strip()
    chunks = []; raw_lines = []; closed_early = False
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
                content = obj.get("choices", [{}])[0].get("delta", {}).get("content")
                if content:
                    chunks.append(content)
                    if cancel_after is not None and len(chunks) >= cancel_after:
                        closed_early = True; break
            except Exception:
                pass
    s.close()
    return status_line, headers, "".join(chunks), raw_lines, closed_early


def read_stats(log_path):
    if not log_path.exists():
        return []
    out = []
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith("[stats]"):
            out.append({m.group(1): m.group(2) for m in re.finditer(r"(\w+)=([^\s]+)", line)})
    return out


def wait_ready(proc):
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


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True); (ASG / "pids").mkdir(parents=True, exist_ok=True)
    bp = load_bp()
    tracker = bp.OwnedProcessTracker(ASG / "pids", task="r003g2d-server-demo")
    tracker.record_own()
    log_path = EV / f"server-{MODEL_TAG}-graph4-recopt.log"
    err_path = EV / f"server-{MODEL_TAG}-graph4-recopt.err"
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(ASG), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
        "FORTHBRAIN_QWEN38_27B": str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"),
        "FORTHBRAIN_MODELS_DIR": str(Path(MODEL).parent) + "/",
        "FORTHBRAIN_GFORTH": os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast")),
        "FORTHBRAIN_METAL_KERNEL": "q8opt", "FORTHBRAIN_METAL_BF16_KERNEL": "a7",
        "FORTHBRAIN_METAL_REC_KERNEL": "opt",
    })
    cmd = [str(ROOT / "tools/server/run-server.sh"),
           "--model", MODEL_ID, "--backend", "metal", "--graph", "4",
           "--port", str(PORT), "--host", "127.0.0.1",
           "--workers", WORKERS, "--batch", BATCH, "--context", "4096",
           "--gemm", "r002", "--elem", "native", "--vsum", "optimized",
           "--thinking", "off", "--preserve", "on", "--max-tokens", "12", "--log-stats"]
    lf = log_path.open("wb"); ef = err_path.open("wb")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=ef, start_new_session=True)
    tracker.record_child(proc.pid, task="r003g2d-server-demo")
    results = {"command": " ".join(cmd), "pid": proc.pid, "steps": {}}; ok = True
    try:
        health = wait_ready(proc)
        results["steps"]["health"] = health
        m = health.get("model", {})
        results["health_rec_opt"] = m.get("metal_rec_kernel") == "opt"
        results["health_q8opt"] = (m.get("metal_kernel") == "q8opt" and m.get("metal_q8_decode") == "s32_r1_u16")
        results["health_bf16_a7"] = m.get("metal_bf16_kernel") == "a7"
        results["health_vsum_optimized"] = m.get("metal_vsum") == "optimized"
        ok = ok and all(results[k] for k in ("health_rec_opt", "health_q8opt", "health_bf16_a7", "health_vsum_optimized"))
        banner = log_path.read_text(errors="replace") if log_path.exists() else ""
        results["banner_rec_opt"] = "rec_kernel: opt" in banner
        results["banner_effective_graph_attn_full"] = "effective graph: attn-full" in banner
        ok = ok and results["banner_rec_opt"] and results["banner_effective_graph_attn_full"]
        st, raw, _ = http_json("GET", "/v1/models")
        ids = [x.get("id") for x in json.loads(raw).get("data", [])]
        results["steps"]["models"] = {"status": st, "ids": ids}
        ok = ok and st == 200 and MODEL_ID in ids
        # non-stream + SSE stream
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": MODEL_ID, "messages": [{"role": "user", "content": "Say hello in one short word."}],
            "max_tokens": 4, "temperature": 0, "stream": False})
        nonstream = json.loads(raw)["choices"][0]["message"]["content"]
        results["steps"]["nonstream"] = {"status": st, "content": nonstream}
        ok = ok and st == 200 and bool(nonstream)
        status_line, _, stream_text, raw_lines, _ = stream_chat(
            [{"role": "user", "content": "Count from one to three."}], max_tokens=8)
        results["steps"]["stream"] = {"status_line": status_line, "content": stream_text,
                                      "sse_events": sum(1 for l in raw_lines if l.startswith("data:"))}
        ok = ok and "200" in status_line and bool(stream_text)
        # incremental reuse
        turn1 = [{"role": "user", "content": "My favorite color is teal. Remember it."}]
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": MODEL_ID, "messages": turn1, "max_tokens": 6, "temperature": 0, "stream": False})
        a1 = json.loads(raw)["choices"][0]["message"]["content"]
        results["steps"]["turn1"] = {"status": st, "content": a1}
        time.sleep(0.2)
        n0 = len(read_stats(log_path))
        turn2 = turn1 + [{"role": "assistant", "content": a1},
                         {"role": "user", "content": "What is my favorite color? Reply briefly."}]
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": MODEL_ID, "messages": turn2, "max_tokens": 6, "temperature": 0, "stream": False})
        a2 = json.loads(raw)["choices"][0]["message"]["content"]
        time.sleep(0.3)
        stats2 = read_stats(log_path)
        last2 = stats2[-1] if len(stats2) > n0 else {}
        results["steps"]["turn2_reuse"] = {"status": st, "content": a2, "stats": last2}
        ok = ok and last2.get("replay") == "none" and int(last2.get("reused", "0")) > 0
        ok = ok and last2.get("metal_rec_kernel") == "opt"
        # edited assistant message -> prefix mismatch/replay
        edited = turn1 + [{"role": "assistant", "content": "I prefer purple."},
                          {"role": "user", "content": "What is my favorite color now?"}]
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": MODEL_ID, "messages": edited, "max_tokens": 6, "temperature": 0, "stream": False})
        a3 = json.loads(raw)["choices"][0]["message"]["content"]
        time.sleep(0.3)
        st_ed = read_stats(log_path); last_ed = st_ed[-1] if st_ed else {}
        results["steps"]["edited_assistant"] = {"status": st, "content": a3, "stats": last_ed}
        ok = ok and last_ed.get("replay") == "prefix-mismatch" and last_ed.get("reused") == "0"
        # cancellation + recovery
        status_line, _, partial, raw_lines, closed_early = stream_chat(
            [{"role": "user", "content": "Write a long list of numbers, at least thirty tokens."}],
            max_tokens=24, cancel_after=1)
        time.sleep(0.3)
        st_c = read_stats(log_path); last_c = st_c[-1] if st_c else {}
        results["steps"]["cancel"] = {"status_line": status_line, "partial": partial,
                                      "closed_early": closed_early, "stats": last_c}
        st, raw, _ = http_json("POST", "/v1/chat/completions", {
            "model": MODEL_ID, "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 3, "temperature": 0, "stream": False})
        rec = json.loads(raw)["choices"][0]["message"]["content"]
        time.sleep(0.2)
        st_r = read_stats(log_path); last_r = st_r[-1] if st_r else {}
        results["steps"]["recovery"] = {"status": st, "content": rec, "stats": last_r}
        ok = ok and closed_early and st == 200 and last_c.get("finish") == "cancelled"
        # clean shutdown
        proc.terminate()
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill(); code = proc.wait(timeout=10)
        results["shutdown_exit_code"] = code
        # SIGTERM normally yields 0 or 143 depending on handler; accept clean 0
        ok = ok and code in (0, 143)
    finally:
        try:
            if proc.poll() is None:
                proc.terminate(); proc.wait(timeout=10)
        except Exception:
            pass
        lf.close(); ef.close(); tracker.remove_own()
    results["ok"] = bool(ok)
    results["no_owned_remain"] = bool(bp.verify_no_owned(ASG / "pids"))
    (EV / f"server-{MODEL_TAG}-graph4-recopt.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
