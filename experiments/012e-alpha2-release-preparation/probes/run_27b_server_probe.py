#!/usr/bin/env python3
"""012E — bounded Qwen3.8-27B production-server validation.

Starts the real `server.fs` process with Qwen3.8-27B, then exercises:
  * ordinary model load (banner reports qwen35-27b, native, batch 1);
  * non-streaming greedy generation and actual committed decode-step evidence;
  * streaming SSE parity with non-streaming, including usage/finish consistency;
  * compatible incremental continuation across turns (reused_tokens > 0);
  * edited-history replay (prefix mismatch -> replayed=true);
  * request-local seeded sampling: deterministic seed across stream/non-stream,
    and default greedy behavior unchanged after a seeded request;
  * rejected requests (bad seed/stop/unsupported feature/unknown model) followed
    by clean recovery on a valid request and /health;
  * clean SIGTERM shutdown with return code 0 and shutdown banner.

Results are written to experiments/012e-alpha2-release-preparation/
27b-server-validation.json; raw server stdout/stderr and request transcript go
to raw/27b-server.out and raw/27b-server-requests.json.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASSIGN = ROOT / "experiments/012e-alpha2-release-preparation"
TMP = ROOT / "build/tmp/012e"
MODEL_ENV = "FORTHBRAIN_QWEN38_27B"
EXPECTED_SHA = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
EXPECTED_BYTES = 31_457_991_680

_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_pids)


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wait_banner(proc: subprocess.Popen, timeout_s: float = 600.0) -> str:
    lines: list[str] = []
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"server exited early rc={proc.returncode}\nSTDOUT:\n{''.join(lines)}{out}\nSTDERR:\n{err}")
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            if "stop with SIGINT or SIGTERM" in line:
                return "".join(lines)
        else:
            time.sleep(0.1)
    raise TimeoutError("timed out waiting for server banner")


def _close_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=3.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
    for s in (proc.stdout, proc.stderr, proc.stdin):
        if s is not None:
            try:
                s.close()
            except OSError:
                pass


def _http_json(port: int, method: str, path: str, body: dict | bytes | None = None,
               timeout: float = 300.0) -> tuple[int, str, dict]:
    url = f"http://127.0.0.1:{port}{path}"
    raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
    headers = {"Content-Type": "application/json"} if raw is not None else {}
    req = urllib.request.Request(url, data=raw, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        with err:
            return err.code, err.headers.get("Content-Type", ""), json.loads(err.read().decode("utf-8"))


def _http_stream(port: int, payload: dict, timeout: float = 300.0) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.monotonic()
    events: list = []
    times: list[float] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="strict").rstrip("\r\n")
                if not s.startswith("data: "):
                    continue
                now = time.monotonic() - t0
                d = s[6:]
                events.append("[DONE]" if d == "[DONE]" else json.loads(d))
                times.append(now)
    except urllib.error.HTTPError as err:
        with err:
            return {
                "status": err.code,
                "content_type": err.headers.get("Content-Type", ""),
                "error_body": json.loads(err.read().decode("utf-8")),
            }
    deltas: list[str] = []
    finish = None
    usage = None
    x_fb = None
    ids, models, createds = set(), set(), set()
    role_seen = False
    for ev in events:
        if ev == "[DONE]":
            continue
        ids.add(ev.get("id"))
        models.add(ev.get("model"))
        createds.add(ev.get("created"))
        if ev.get("choices"):
            ch0 = ev["choices"][0]
            delta = ch0.get("delta", {})
            if delta.get("role") == "assistant":
                role_seen = True
            if "content" in delta:
                deltas.append(delta["content"])
            if ch0.get("finish_reason") is not None:
                finish = ch0["finish_reason"]
        if "usage" in ev:
            usage = ev["usage"]
        if "x_fb" in ev:
            x_fb = ev["x_fb"]
    return {
        "status": status,
        "content_type": ctype,
        "events": events,
        "text": "".join(deltas),
        "finish_reason": finish,
        "usage": usage,
        "x_fb": x_fb,
        "role_seen": role_seen,
        "consistent_id": len(ids) == 1,
        "consistent_model": len(models) == 1,
        "consistent_created": len(createds) == 1,
        "done_last": bool(events and events[-1] == "[DONE]"),
        "content_chunk_count": len(deltas),
        "t_done": times[-1] if times else None,
    }


def _summary_nonstream(doc: dict) -> dict:
    ch = doc["choices"][0]
    return {
        "status": 200,
        "text": ch["message"]["content"],
        "finish_reason": ch["finish_reason"],
        "usage": doc["usage"],
        "x_fb": doc.get("x_fb"),
        "model": doc.get("model"),
        "id": doc.get("id"),
    }


def _committed_decode_evidence(rec: dict) -> dict:
    usage = rec.get("usage") or {}
    xfb = rec.get("x_fb") or {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    used = xfb.get("context_used")
    committed = None
    if isinstance(prompt, int) and isinstance(used, int):
        committed = used - prompt
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "context_used": used,
        "committed_decode_forwards": committed,
        "expected_committed_if_length_stop": (max(0, completion - 1) if isinstance(completion, int) else None),
        "finish_reason": rec.get("finish_reason"),
        "decode_us": xfb.get("decode_us"),
        "matches_commit_formula": (
            committed == max(0, completion - 1)
            if isinstance(committed, int) and isinstance(completion, int)
            and rec.get("finish_reason") == "length" else None
        ),
    }


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    (ASSIGN / "raw").mkdir(parents=True, exist_ok=True)
    model = Path(os.environ[MODEL_ENV])
    size = model.stat().st_size
    digest = _sha256(model)
    if size != EXPECTED_BYTES or digest != EXPECTED_SHA:
        raise SystemExit(f"27B identity mismatch: {size} {digest}")

    gforth = os.environ.get("FORTHBRAIN_GFORTH") or "gforth-fast"
    port = _pick_port()
    pid_dir = TMP / "pids"
    tracker = bench_pids.OwnedProcessTracker(pid_dir, task="012e-27b-server-probe")
    tracker.record_own()
    env = dict(os.environ)
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(TMP / "cache")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "xterm-256color"
    cmd = [
        gforth, "server.fs",
        "--model", "qwen38-27b",
        "--port", str(port),
        "--context", "128",
        "--workers", "4",
        "--batch", "1",
        "--backend", "native",
        "--gemm", "r002",
        "--elem", "native",
        "--thinking", "off",
        "--temperature", "0",
        "--max-tokens", "4",
        "--log-stats",
    ]
    stdout_path = ASSIGN / "raw/27b-server.out"
    stderr_path = ASSIGN / "raw/27b-server.err"
    transcript: list[dict] = []
    proc = None
    results: dict = {
        "schema_version": "1.0.0",
        "assignment": "012E",
        "model_identity": {
            "filename": model.name, "bytes": size, "sha256": digest,
            "expected_bytes": EXPECTED_BYTES, "expected_sha256": EXPECTED_SHA,
            "identity_verified": True,
        },
        "command": [Path(cmd[0]).name, *cmd[1:]],
        "configuration": "production server.fs; qwen38-27b; context 128; workers 4; batch 1; "
                         "native; --gemm r002 --elem native; thinking off; greedy default; "
                         "max-tokens 4; log-stats on",
    }
    try:
        if True:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
            tracker.record_child(proc.pid, task="012e-27b-server")
            banner = _wait_banner(proc)
            results["banner"] = banner
            results["ordinary_load"] = {
                "banner_qwen35_27b": "qwen35-27b" in banner,
                "banner_supported": "support: supported" in banner,
                "banner_native": "backend: native" in banner,
                "banner_batch_1": "batch: 1" in banner,
                "banner_context_128": "context capacity: 128" in banner,
            }
            assert all(results["ordinary_load"].values()), results["ordinary_load"]

            base_prompt = "List three colors separated by commas."
            base_payload = {
                "model": "qwen38-27b",
                "messages": [{"role": "user", "content": base_prompt}],
                "temperature": 0,
                "max_tokens": 4,
            }
            st, ct, ns = _http_json(port, "POST", "/v1/chat/completions", base_payload)
            assert st == 200, (st, ns)
            base_rec = _summary_nonstream(ns)
            transcript.append({"case": "nonstream_greedy", "request": base_payload, "response": ns})
            base_dec = _committed_decode_evidence(base_rec)
            assert base_rec["usage"]["completion_tokens"] >= 2, base_dec
            assert base_dec["committed_decode_forwards"] >= 1, base_dec
            assert base_dec["matches_commit_formula"] is True, base_dec
            assert (base_rec["x_fb"] or {}).get("decode_us", 0) > 0, base_dec
            results["nonstream_generation"] = {**base_rec, "committed_decode": base_dec}

            s_res = _http_stream(port, {**base_payload, "stream": True, "stream_options": {"include_usage": True}})
            transcript.append({"case": "stream_greedy", "request": {**base_payload, "stream": True}, "response": {
                "status": s_res["status"], "content_type": s_res["content_type"],
                "text": s_res["text"], "finish_reason": s_res["finish_reason"],
                "usage": s_res["usage"], "x_fb": s_res.get("x_fb"),
                "content_chunk_count": s_res["content_chunk_count"],
            }})
            assert s_res["status"] == 200 and s_res["content_type"] == "text/event-stream", s_res
            assert s_res["role_seen"] and s_res["consistent_id"] and s_res["consistent_model"] and s_res["consistent_created"], s_res
            assert s_res["done_last"], s_res
            assert s_res["text"] == base_rec["text"], (s_res["text"], base_rec["text"])
            assert s_res["finish_reason"] == base_rec["finish_reason"]
            assert s_res["usage"] == base_rec["usage"]
            assert len(s_res["events"]) >= 2 and s_res["events"][-2].get("choices") == []
            results["streaming_parity"] = {
                "status": s_res["status"], "content_type": s_res["content_type"],
                "role_seen": s_res["role_seen"], "consistent_id": s_res["consistent_id"],
                "consistent_model": s_res["consistent_model"],
                "consistent_created": s_res["consistent_created"],
                "done_last": s_res["done_last"],
                "content_chunk_count": s_res["content_chunk_count"],
                "usage_chunk_before_done": True,
                "text_exact_match": True, "usage_exact_match": True,
                "finish_reason_exact_match": True,
                "text": s_res["text"], "usage": s_res["usage"],
                "finish_reason": s_res["finish_reason"],
                "stream_x_fb": s_res.get("x_fb"),
            }

            # Compatible incremental continuation across turns.
            t1_payload = {
                "model": "qwen38-27b",
                "messages": [{"role": "user", "content": "Name the capital of France."}],
                "temperature": 0,
                "max_tokens": 4,
            }
            st1, _, t1 = _http_json(port, "POST", "/v1/chat/completions", t1_payload)
            assert st1 == 200, (st1, t1)
            t1_text = t1["choices"][0]["message"]["content"]
            t2_payload = {
                "model": "qwen38-27b",
                "messages": [
                    {"role": "user", "content": "Name the capital of France."},
                    {"role": "assistant", "content": t1_text},
                    {"role": "user", "content": "And of Germany?"},
                ],
                "temperature": 0,
                "max_tokens": 4,
            }
            st2, _, t2 = _http_json(port, "POST", "/v1/chat/completions", t2_payload)
            assert st2 == 200, (st2, t2)
            transcript.append({"case": "incremental_turn1", "request": t1_payload, "response": t1})
            transcript.append({"case": "incremental_turn2", "request": t2_payload, "response": t2})
            x1 = t1.get("x_fb") or {}
            x2 = t2.get("x_fb") or {}
            assert x1.get("context_used", 0) > 0
            assert x2.get("reused_tokens", 0) > 0, x2
            assert x2.get("replayed") is False, x2
            results["incremental_continuation"] = {
                "turn1_text": t1_text,
                "turn1_usage": t1["usage"], "turn1_x_fb": x1,
                "turn2_text": t2["choices"][0]["message"]["content"],
                "turn2_usage": t2["usage"], "turn2_x_fb": x2,
                "reused_tokens_positive": x2.get("reused_tokens", 0) > 0,
                "replayed_false": x2.get("replayed") is False,
                "committed_decode": _committed_decode_evidence(_summary_nonstream(t2)),
            }

            # Edited-history replay: first user prompt changes (prefix mismatch).
            edit_payload = {
                "model": "qwen38-27b",
                "messages": [
                    {"role": "user", "content": "Name the capital of Spain."},
                    {"role": "assistant", "content": t1_text},
                    {"role": "user", "content": "And of Portugal?"},
                ],
                "temperature": 0,
                "max_tokens": 4,
            }
            st3, _, ed = _http_json(port, "POST", "/v1/chat/completions", edit_payload)
            assert st3 == 200, (st3, ed)
            xe = ed.get("x_fb") or {}
            transcript.append({"case": "edited_history", "request": edit_payload, "response": ed})
            assert xe.get("replayed") is True, xe
            assert xe.get("reused_tokens", 0) == 0, xe
            assert xe.get("replay_reason") in ("prefix-mismatch", "state-invalidated", "empty-state"), xe
            results["edited_history_replay"] = {
                "text": ed["choices"][0]["message"]["content"],
                "usage": ed["usage"], "x_fb": xe,
                "replayed_true": True, "reused_tokens_zero": xe.get("reused_tokens") == 0,
                "committed_decode": _committed_decode_evidence(_summary_nonstream(ed)),
            }

            # Request-local seeded sampling: same seed deterministic across stream/non-stream.
            seeded = {
                "model": "qwen38-27b",
                "messages": [{"role": "user", "content": "Write a three-word greeting."}],
                "temperature": 0.8,
                "top_p": 0.9,
                "top_k": 40,
                "seed": 12345,
                "max_tokens": 6,
            }
            stp1, _, sp_ns = _http_json(port, "POST", "/v1/chat/completions", seeded)
            assert stp1 == 200, (stp1, sp_ns)
            sp_s = _http_stream(port, {**seeded, "stream": True, "stream_options": {"include_usage": True}})
            assert sp_s["status"] == 200, sp_s
            assert sp_s["text"] == sp_ns["choices"][0]["message"]["content"], (sp_s["text"], sp_ns)
            assert sp_s["usage"] == sp_ns["usage"]
            transcript.append({"case": "seeded_nonstream", "request": seeded, "response": sp_ns})
            transcript.append({"case": "seeded_stream", "request": {**seeded, "stream": True}, "response": {
                "status": sp_s["status"], "text": sp_s["text"], "usage": sp_s["usage"],
                "finish_reason": sp_s["finish_reason"],
            }})
            # Subsequent default greedy must match the earlier base greedy request exactly.
            st_post, _, post_ns = _http_json(port, "POST", "/v1/chat/completions", base_payload)
            assert st_post == 200, (st_post, post_ns)
            post_text = post_ns["choices"][0]["message"]["content"]
            transcript.append({"case": "post_seed_greedy", "request": base_payload, "response": post_ns})
            assert post_text == base_rec["text"], (post_text, base_rec["text"])
            results["request_local_seed"] = {
                "seeded_params": {"temperature": 0.8, "top_p": 0.9, "top_k": 40, "seed": 12345, "max_tokens": 6},
                "seeded_nonstream_text": sp_ns["choices"][0]["message"]["content"],
                "seeded_stream_text": sp_s["text"],
                "seeded_stream_vs_nonstream_exact": True,
                "seeded_usage": sp_ns["usage"],
                "post_seed_greedy_text": post_text,
                "post_seed_greedy_equals_pre_seed_greedy": post_text == base_rec["text"],
            }

            # Rejected requests then clean recovery.
            rejects = [
                ("repeat_penalty_1.2", {"model": "qwen38-27b", "messages": [{"role": "user", "content": "hi"}], "repeat_penalty": 1.2}, 400),
                ("stop_65_bytes", {"model": "qwen38-27b", "messages": [{"role": "user", "content": "hi"}], "stop": "x" * 65}, 400),
                ("seed_out_of_range", {"model": "qwen38-27b", "messages": [{"role": "user", "content": "hi"}], "seed": 9223372036854775808}, 400),
                ("unknown_model_stream", {"model": "nonexistent-27b", "messages": [{"role": "user", "content": "hi"}], "stream": True}, 404),
            ]
            rej_records = []
            for label, payload, expected in rejects:
                st, ct, err = _http_json(port, "POST", "/v1/chat/completions", payload)
                assert st == expected, (label, st, err)
                assert "error" in err, (label, err)
                rej_records.append({"case": label, "status": st, "content_type": ct,
                                    "code": err["error"].get("code")})
                transcript.append({"case": f"reject_{label}", "request": payload, "response": err})
            sth, _, health = _http_json(port, "GET", "/health")
            assert sth == 200 and health.get("status") == "ok", (sth, health)
            st_rec, _, rec = _http_json(port, "POST", "/v1/chat/completions", base_payload)
            assert st_rec == 200, (st_rec, rec)
            rec_text = rec["choices"][0]["message"]["content"]
            transcript.append({"case": "recovery_after_rejects", "request": base_payload, "response": rec})
            assert rec_text == base_rec["text"], (rec_text, base_rec["text"])
            results["rejected_request_recovery"] = {
                "rejections": rej_records,
                "health_after_rejections": {"status": sth, "body": health},
                "recovery_response_status": st_rec,
                "recovery_text": rec_text,
                "recovery_matches_pre_rejection_greedy": rec_text == base_rec["text"],
                "recovery_usage": rec["usage"],
                "recovery_x_fb": rec.get("x_fb"),
            }

            # Clean SIGTERM shutdown.
            proc.send_signal(signal.SIGTERM)
            out, err = proc.communicate(timeout=30.0)
            out_all = banner + (out or "")
            stdout_path.write_text(out_all)
            stderr_path.write_text(err or "")
            assert proc.returncode == 0, (proc.returncode, err)
            assert "server shutdown complete" in out_all, out_all
            results["clean_shutdown"] = {
                "signal": "SIGTERM",
                "returncode": proc.returncode,
                "shutdown_banner_present": True,
                "stderr_nonempty": bool((err or "").strip()),
            }
    finally:
        tracker.cleanup_owned(kill=True)
        tracker.remove_own()
        _close_proc(proc)

    out_path = ASSIGN / "27b-server-validation.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    (ASSIGN / "raw/27b-server-requests.json").write_text(json.dumps(transcript, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
