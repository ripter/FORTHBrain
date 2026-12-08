#!/usr/bin/env python3
"""010B.R small independent Qwen3.8-27B smoke test (material claims only)."""
import json, socket, sys, time, urllib.request, urllib.error

HOST, PORT = "127.0.0.1", int(sys.argv[1])
BASE = f"http://{HOST}:{PORT}"
OUT, results = {}, []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ((" | " + detail) if detail else ""))


def get(p):
    with urllib.request.urlopen(BASE + p, timeout=180) as r:
        return r.status, json.loads(r.read())


def post(body, timeout=600):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def sse(body, timeout=600):
    data = json.dumps(body).encode()
    s = socket.create_connection((HOST, PORT), timeout=timeout)
    s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: {HOST}:{PORT}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
               f"Connection: close\r\n\r\n").encode() + data)
    buf, events, head = b"", [], None
    t0 = time.time()
    while True:
        c = s.recv(65536)
        if not c:
            break
        buf += c
        if head is None and b"\r\n\r\n" in buf:
            head, buf = buf.split(b"\r\n\r\n", 1)
        while b"\r\n\r\n" in buf:
            ev, buf = buf.split(b"\r\n\r\n", 1)
            events.append((time.time() - t0, ev))
    s.close()
    return head, events


M = "qwen38-27b"
GREEDY = {"temperature": 0}

# 1. health / models: supported model, correct execution configuration
st, h = get("/health")
OUT["health"] = h
check("health_200_ready", st == 200 and h["status"] == "ok" and h["ready"] is True)
check("support_class_supported", h["model"]["support_class"] == "supported",
      h["model"]["support_class"])
check("exec_config_native_precision", h["model"]["execution"] == "native"
      and h["model"]["backend"] == "precision",
      f"{h['model']['execution']}/{h['model']['backend']}")
check("workers_batch_10_8", h["model"]["workers"] == 10 and h["model"]["batch_size"] == 8,
      f"{h['model']['workers']}/{h['model']['batch_size']}")
check("context_capacity_512", h["model"]["context"]["allocated_capacity"] == 512,
      str(h["model"]["context"]))
check("serializer_qwen38_27b", h["model"]["chat_serializer"] == "qwen38-27b",
      h["model"]["chat_serializer"])
check("limitations_nonempty", len(h["model"]["limitations"]) > 40, h["model"]["limitations"][:80])

st, m = get("/v1/models")
OUT["models"] = m
check("models_200_lists_27b", st == 200 and m["data"][0]["id"] == "qwen38-27b", m["data"][0]["id"])

# 2. non-streaming turn 1 with actual committed decode steps
conv = [{"role": "user", "content": "Reply with exactly one word: OK"}]
t0 = time.time()
st, r1 = post({"model": M, "messages": conv, "max_tokens": 8, **GREEDY})
dt1 = time.time() - t0
OUT["turn1_non_stream"] = {"status": st, "elapsed_s": dt1, "response": r1}
check("turn1_200", st == 200, f"status={st}")
txt1 = r1["choices"][0]["message"]["content"]
check("turn1_content", len(txt1) > 0, repr(txt1))
u1, x1 = r1["usage"], r1.get("x_fb", {})
check("turn1_usage_shape", u1["prompt_tokens"] > 0 and u1["completion_tokens"] > 0
      and u1["total_tokens"] == u1["prompt_tokens"] + u1["completion_tokens"], json.dumps(u1))
check("turn1_actual_decode", x1.get("decode_us", 0) > 0, json.dumps(x1))
check("turn1_committed_consistent",
      x1.get("context_used") == u1["prompt_tokens"] + u1["completion_tokens"] - 1,
      f"used={x1.get('context_used')} prompt={u1['prompt_tokens']} completion={u1['completion_tokens']}")
check("turn1_empty_state", x1.get("replay_reason") in ("empty-state", "prefix-mismatch"),
      str(x1.get("replay_reason")))

# 3. streaming turn 2 -> compatible incremental reuse
conv.append({"role": "assistant", "content": txt1})
conv.append({"role": "user", "content": "What is 6*7? Reply with only the number."})
head, ev = sse({"model": M, "messages": conv, "max_tokens": 8, "stream": True,
                "stream_options": {"include_usage": True}, **GREEDY})
head_txt = head.decode("latin1") if head else ""
check("turn2_stream_200", head_txt.startswith("HTTP/1.1 200"), head_txt.split("\r\n")[0])
pe = []
for t, e in ev:
    for line in e.split(b"\r\n"):
        if line.startswith(b"data: "):
            pe.append((t, line[6:]))
datas = [p for _, p in pe]
check("turn2_stream_done", b"[DONE]" in datas)
chunks = [json.loads(p) for _, p in pe if p != b"[DONE]"]
deltas = [c for c in chunks if c["choices"] and c["choices"][0].get("delta", {}).get("content")]
txt2 = "".join(c["choices"][0]["delta"]["content"] for c in deltas)
check("turn2_stream_deltas", len(deltas) >= 1, f"n={len(deltas)}")
check("turn2_stream_text", len(txt2) > 0, repr(txt2))
t_first = next(t for t, p in pe if p != b"[DONE]" and b'"content"' in p)
t_last = pe[-1][0]
check("turn2_stream_incremental", t_first < t_last,
      f"first={t_first:.3f}s last={t_last:.3f}s")
usage_chunks = [c for c in chunks if "usage" in c]
check("turn2_usage_chunk_present", len(usage_chunks) == 1, f"n={len(usage_chunks)}")
u2 = usage_chunks[0]["usage"] if usage_chunks else {}
x2 = usage_chunks[0].get("x_fb", {}) if usage_chunks else {}
OUT["turn2_stream"] = {"text": txt2, "usage": u2, "x_fb": x2,
                       "t_first_content_s": t_first, "t_done_s": t_last,
                       "n_deltas": len(deltas)}
check("turn2_reuse_nonzero", u2.get("prompt_tokens_details", {}).get("cached_tokens", 0) > 0,
      json.dumps(u2))
check("turn2_no_replay", x2.get("replayed") is False and x2.get("replay_reason") == "none",
      json.dumps(x2))
check("turn2_reused_eq_turn1_used", x2.get("reused_tokens") == x1.get("context_used"),
      f"reused={x2.get('reused_tokens')} turn1_used={x1.get('context_used')}")
check("turn2_accounting", x2.get("reused_tokens", 0) + x2.get("new_prompt_tokens", 0)
      == u2.get("prompt_tokens"), json.dumps({"x": x2, "u": u2}))

# 4. incompatible history -> replay
edited = json.loads(json.dumps(conv))
edited[1]["content"] = "OKAY"
st, r3 = post({"model": M, "messages": edited, "max_tokens": 8, **GREEDY})
x3 = r3.get("x_fb", {})
OUT["incompatible_replay"] = {"x_fb": x3, "usage": r3["usage"],
                              "text": r3["choices"][0]["message"]["content"]}
check("incompatible_200", st == 200)
check("incompatible_replayed", x3.get("replayed") is True, json.dumps(x3))
check("incompatible_prefix_mismatch", x3.get("replay_reason") == "prefix-mismatch",
      str(x3.get("replay_reason")))
check("incompatible_no_reuse", x3.get("reused_tokens") == 0, str(x3.get("reused_tokens")))

# 5. bounded cancellation + recovery
data = json.dumps({"model": M, "stream": True, "max_tokens": 400, "temperature": 0,
                   "messages": [{"role": "user", "content": "Write a very long essay about clocks."}]}).encode()
s = socket.create_connection((HOST, PORT), timeout=600)
s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: {HOST}:{PORT}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
           f"Connection: close\r\n\r\n").encode() + data)
got, n = b"", 0
while n < 2:
    c = s.recv(65536)
    if not c:
        break
    got += c
    n = got.count(b"data: ")
s.close()
check("cancel_stream_started", b"data: " in got, f"bytes={len(got)}")
time.sleep(3)
st, rec = post({"model": M, "messages": [{"role": "user", "content": "Reply with exactly one word: OK"}],
                "max_tokens": 8, **GREEDY})
xr = rec.get("x_fb", {})
OUT["cancel_recovery"] = {"x_fb": xr, "text": rec["choices"][0]["message"]["content"],
                          "usage": rec["usage"]}
check("cancel_recovery_200", st == 200, f"status={st}")
check("cancel_recovery_state_invalidated", xr.get("replay_reason") == "state-invalidated",
      json.dumps(xr))
check("cancel_recovery_no_reuse", xr.get("reused_tokens") == 0, str(xr.get("reused_tokens")))

# 6. health still ok
st, h2 = get("/health")
check("health_after_all", st == 200 and h2["ready"] is True)

summary = {"total": len(results), "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]]}
OUT["summary"], OUT["results"] = summary, results
print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failed"}))
if summary["failed"]:
    print("FAILED:", json.dumps(summary["failed"], indent=2))
with open(sys.argv[2], "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
sys.exit(0 if not summary["failed"] else 1)
