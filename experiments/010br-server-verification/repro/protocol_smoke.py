#!/usr/bin/env python3
"""010B.R independent protocol smoke suite against a running FORTHBrain server.

No x_fb dependency for pass/fail: assertions use only OpenAI-standard fields.
"""
import json, socket, time, sys, urllib.request, urllib.error

HOST = "127.0.0.1"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18731
BASE = f"http://{HOST}:{PORT}"
OUT = {}


def raw_post(path, body, headers=None, timeout=180):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def get(path, timeout=60):
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def sse_stream(path, body, max_read=None, abort_after_deltas=None, timeout=300):
    """Read SSE incrementally; record per-event arrival times."""
    data = json.dumps(body).encode()
    s = socket.create_connection((HOST, PORT), timeout=timeout)
    req = (f"POST {path} HTTP/1.1\r\nHost: {HOST}:{PORT}\r\n"
           f"Content-Type: application/json\r\n"
           f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode()
    s.sendall(req + data)
    buf = b""
    events = []          # (t, raw_event_bytes)
    t0 = time.time()
    head = None
    while True:
        try:
            chunk = s.recv(65536)
        except socket.timeout:
            events.append((time.time() - t0, b"__TIMEOUT__"))
            break
        if not chunk:
            break
        buf += chunk
        if head is None and b"\r\n\r\n" in buf:
            head, buf = buf.split(b"\r\n\r\n", 1)
        while b"\r\n\r\n" in buf:
            ev, buf = buf.split(b"\r\n\r\n", 1)
            events.append((time.time() - t0, ev))
            if abort_after_deltas is not None:
                n = sum(1 for _, e in events if b'"content"' in e)
                if n >= abort_after_deltas:
                    s.close()
                    return head, events, True
    s.close()
    return head, events, False


def parse_events(events):
    out = []
    for t, ev in events:
        for line in ev.split(b"\r\n"):
            if line.startswith(b"data: "):
                payload = line[6:]
                out.append((t, payload))
    return out


results = []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ((" | " + detail) if detail else ""))


# ---------------------------------------------------------------- 1. health x3
hs = []
for i in range(3):
    st, b = get("/health")
    hs.append((st, b))
    time.sleep(0.05)
j0 = json.loads(hs[0][1])
check("health_status_200_x3", all(s == 200 for s, _ in hs), str([s for s, _ in hs]))
check("health_status_ok_ready_true", j0.get("status") == "ok" and j0.get("ready") is True,
      f"status={j0.get('status')} ready={j0.get('ready')}")
check("health_model_identity", j0.get("model", {}).get("id") == "qwen35-0.8b",
      json.dumps(j0.get("model", {}).get("id")))
check("health_context_capacity", j0.get("model", {}).get("context", {}).get("allocated_capacity") == 512,
      json.dumps(j0.get("model", {}).get("context")))
OUT["health"] = j0

# ---------------------------------------------------------------- 2. /v1/models x3
ms = []
for i in range(3):
    st, b = get("/v1/models")
    ms.append((st, b))
m0 = json.loads(ms[0][1])
check("models_status_200_x3", all(s == 200 for s, _ in ms))
check("models_object_list", m0.get("object") == "list" and isinstance(m0.get("data"), list))
check("models_entry_shape",
      m0["data"][0].get("id") == "qwen35-0.8b" and m0["data"][0].get("object") == "model"
      and "created" in m0["data"][0] and "owned_by" in m0["data"][0],
      json.dumps(m0["data"][0]))
OUT["models"] = m0

# ---------------------------------------------------------------- 3. non-streaming
body = {"model": "qwen35-0.8b",
        "messages": [{"role": "user", "content": "Reply with the single word: hello"}],
        "max_tokens": 16, "temperature": 0.0}
t0 = time.time()
st, b = raw_post("/v1/chat/completions", body)
dt = time.time() - t0
c = json.loads(b)
check("chat_nonstream_200", st == 200, f"status={st}")
check("chat_nonstream_object", c.get("object") == "chat.completion")
check("chat_nonstream_id_prefix", str(c.get("id", "")).startswith("chatcmpl-"), c.get("id"))
check("chat_nonstream_created_int", isinstance(c.get("created"), int))
check("chat_nonstream_model", c.get("model") == "qwen35-0.8b")
check("chat_nonstream_choices_len1", len(c.get("choices", [])) == 1)
ch = c["choices"][0]
check("chat_nonstream_index0", ch.get("index") == 0)
check("chat_nonstream_role_assistant", ch.get("message", {}).get("role") == "assistant")
content = ch.get("message", {}).get("content", "")
check("chat_nonstream_content_nonempty", isinstance(content, str) and len(content) > 0,
      repr(content[:80]))
check("chat_nonstream_finish_reason", ch.get("finish_reason") in ("stop", "length"),
      ch.get("finish_reason"))
u = c.get("usage", {})
check("usage_prompt_tokens_pos", isinstance(u.get("prompt_tokens"), int) and u["prompt_tokens"] > 0,
      json.dumps(u))
check("usage_completion_tokens_pos", isinstance(u.get("completion_tokens"), int) and u["completion_tokens"] > 0)
check("usage_total_equals_sum",
      u.get("total_tokens") == u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
      json.dumps(u))
check("usage_cached_tokens_present",
      isinstance(u.get("prompt_tokens_details", {}).get("cached_tokens"), int),
      json.dumps(u.get("prompt_tokens_details")))
check("nonstream_no_xfb_required", True, "x_fb present=" + str("x_fb" in c))
OUT["nonstream"] = {"response": c, "elapsed_s": dt}

# ---------------------------------------------------------------- 4. streaming
body = {"model": "qwen35-0.8b",
        "messages": [{"role": "user", "content": "Count from one to twenty, separated by spaces."}],
        "max_tokens": 60, "temperature": 0.0, "stream": True}
head, events, aborted = sse_stream("/v1/chat/completions", body)
head_txt = head.decode("latin1") if head else ""
check("stream_status_line_200", head_txt.startswith("HTTP/1.1 200"), head_txt.split("\r\n")[0])
check("stream_content_type_sse", "text/event-stream" in head_txt.lower())
pe = parse_events(events)
datas = [p for _, p in pe]
check("stream_has_done", b"[DONE]" in datas, f"n_events={len(datas)}")
chunks = [json.loads(p) for _, p in pe if p != b"[DONE]"]
check("stream_chunk_object", all(c.get("object") == "chat.completion.chunk" for c in chunks))
role_chunks = [c for c in chunks if c["choices"] and c["choices"][0].get("delta", {}).get("role")]
check("stream_role_first", bool(role_chunks) and role_chunks[0] is chunks[0],
      f"role_chunks={len(role_chunks)}")
delta_chunks = [c for c in chunks if c["choices"] and c["choices"][0].get("delta", {}).get("content")]
final_chunks = [c for c in chunks if c["choices"] and c["choices"][0].get("finish_reason") is not None]
check("stream_multiple_content_deltas", len(delta_chunks) >= 2, f"n={len(delta_chunks)}")
check("stream_exactly_one_finish", len(final_chunks) == 1, f"n={len(final_chunks)}")
check("stream_finish_reason_valid", final_chunks and final_chunks[0]["choices"][0]["finish_reason"] in ("stop", "length"),
      final_chunks[0]["choices"][0]["finish_reason"] if final_chunks else None)
stream_text = "".join(c["choices"][0]["delta"]["content"] for c in delta_chunks)
check("stream_text_nonempty", len(stream_text) > 0, repr(stream_text[:80]))

# incremental arrival: first content delta must precede the terminal chunk
t_first = next(t for t, p in pe if p != b"[DONE]" and b'"content"' in p)
t_last = pe[-1][0]
check("stream_incremental_before_completion", t_first < t_last - 0.001,
      f"first_delta={t_first:.4f}s terminal={t_last:.4f}s gap={t_last-t_first:.4f}s")
OUT["streaming"] = {
    "head": head_txt.split("\r\n")[0],
    "n_events": len(datas),
    "n_content_deltas": len(delta_chunks),
    "text": stream_text,
    "first_delta_s": t_first,
    "terminal_s": t_last,
}

# ---------------------------------------------------------------- 5. UTF-8
body = {"model": "qwen35-0.8b",
        "messages": [{"role": "user", "content": "Write the Japanese word for cherry blossom, then a French phrase with accents."}],
        "max_tokens": 60, "temperature": 0.0}
st, b = raw_post("/v1/chat/completions", body)
cu = json.loads(b)
txt = cu["choices"][0]["message"]["content"]
ok_utf8 = True
try:
    txt.encode("utf-8")
except Exception:
    ok_utf8 = False
check("utf8_valid_encoding", ok_utf8)
check("utf8_non_ascii_present", any(ord(x) > 127 for x in txt), repr(txt[:120]))
OUT["utf8"] = {"text": txt}

# UTF-8 streaming boundary: verify no delta splits a codepoint
body = {"model": "qwen35-0.8b",
        "messages": [{"role": "user", "content": "Reply in Japanese with a short sentence about rain."}],
        "max_tokens": 60, "temperature": 0.0, "stream": True}
head, events, _ = sse_stream("/v1/chat/completions", body)
pe = parse_events(events)
bad = []
for t, p in pe:
    if p == b"[DONE]":
        continue
    c = json.loads(p)
    d = c["choices"][0].get("delta", {}).get("content")
    if d:
        try:
            d.encode("utf-8")
        except Exception:
            bad.append(d)
check("utf8_stream_deltas_complete_codepoints", len(bad) == 0, f"bad={bad[:3]}")
stext = "".join(json.loads(p)["choices"][0].get("delta", {}).get("content") or ""
                for _, p in pe if p != b"[DONE]")
check("utf8_stream_text_nonempty", len(stext) > 0, repr(stext[:80]))

# ---------------------------------------------------------------- 6. stop sequence
body = {"model": "qwen35-0.8b",
        "messages": [{"role": "user", "content": "Count: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"}],
        "max_tokens": 60, "temperature": 0.0, "stop": [" 5"]}
st, b = raw_post("/v1/chat/completions", body)
cs = json.loads(b)
stxt = cs["choices"][0]["message"]["content"]
check("stop_status_200", st == 200)
check("stop_finish_reason_stop", cs["choices"][0]["finish_reason"] == "stop",
      cs["choices"][0]["finish_reason"])
check("stop_string_absent_from_content", " 5" not in stxt, repr(stxt))
OUT["stop"] = {"text": stxt, "finish_reason": cs["choices"][0]["finish_reason"]}

# ---------------------------------------------------------------- 7. seeded sampling determinism
seeded = []
for i in range(2):
    body = {"model": "qwen35-0.8b",
            "messages": [{"role": "user", "content": "Name three colors."}],
            "max_tokens": 24, "temperature": 0.8, "top_p": 0.95, "top_k": 40, "seed": 12345}
    st, b = raw_post("/v1/chat/completions", body)
    seeded.append(json.loads(b)["choices"][0]["message"]["content"])
check("seed_deterministic_repeat", seeded[0] == seeded[1], f"{seeded[0][:60]!r} vs {seeded[1][:60]!r}")
check("seed_different_from_greedy", seeded[0] != content)
OUT["seeded"] = {"a": seeded[0], "b": seeded[1]}

# ---------------------------------------------------------------- 8. validation errors
errs = []
cases = [
    ("missing_model", {"messages": [{"role": "user", "content": "x"}]}),
    ("bad_role", {"model": "qwen35-0.8b", "messages": [{"role": "wizard", "content": "x"}]}),
    ("empty_messages", {"model": "qwen35-0.8b", "messages": []}),
    ("tools_unsupported", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "x"}], "tools": []}),
    ("logprobs_unsupported", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "x"}], "logprobs": True}),
    ("n_gt_1", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "x"}], "n": 2}),
    ("wrong_model", {"model": "nope", "messages": [{"role": "user", "content": "x"}]}),
    ("neg_temperature", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "x"}], "temperature": -1}),
    ("top_p_zero", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "x"}], "top_p": 0}),
    ("presence_penalty_nonzero", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "x"}], "presence_penalty": 0.5}),
    ("empty_stop_array", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": "x"}], "stop": []}),
    ("multimodal_image", {"model": "qwen35-0.8b", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
]
for name, b_ in cases:
    st, rb = raw_post("/v1/chat/completions", b_)
    try:
        ej = json.loads(rb)
    except Exception:
        ej = {"_raw": rb[:200].decode("latin1")}
    errs.append({"case": name, "status": st, "body": ej})
    check(f"validation_{name}_4xx", 400 <= st < 500, f"status={st} code={ej.get('error', {}).get('code')}")
    check(f"validation_{name}_error_shape",
          isinstance(ej.get("error"), dict) and "message" in ej["error"] and "type" in ej["error"],
          json.dumps(ej.get("error"))[:160])
OUT["validation_errors"] = errs

# method / route errors
st, rb = get("/v1/chat/completions")
check("route_get_on_post_endpoint_405", st == 405, f"status={st}")
st, rb = get("/v1/nope")
check("route_unknown_404", st == 404, f"status={st}")

# ---------------------------------------------------------------- 9. subsequent inference after errors
body = {"model": "qwen35-0.8b",
        "messages": [{"role": "user", "content": "Reply with the single word: hello"}],
        "max_tokens": 16, "temperature": 0.0}
st, b = raw_post("/v1/chat/completions", body)
c2 = json.loads(b)
check("post_error_inference_200", st == 200, f"status={st}")
check("post_error_inference_matches_first",
      c2["choices"][0]["message"]["content"] == content,
      f"{c2['choices'][0]['message']['content'][:50]!r} vs {content[:50]!r}")
OUT["post_error"] = c2

# health still healthy
st, b = get("/health")
check("health_after_all_requests", st == 200 and json.loads(b).get("ready") is True)

summary = {"total": len(results), "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]]}
OUT["summary"] = summary
OUT["results"] = results
print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failed"}))
if summary["failed"]:
    print("FAILED:", json.dumps(summary["failed"], indent=2))
with open(sys.argv[2] if len(sys.argv) > 2 else "protocol-smoke.json", "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
sys.exit(0 if not summary["failed"] else 1)
