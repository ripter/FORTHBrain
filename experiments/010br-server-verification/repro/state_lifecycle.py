#!/usr/bin/env python3
"""010B.R independent request-state, stop-sequence, capacity and lifecycle suite."""
import json, socket, time, sys, urllib.request, urllib.error

HOST, PORT = "127.0.0.1", int(sys.argv[1])
BASE = f"http://{HOST}:{PORT}"
OUT = {}
results = []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ((" | " + detail) if detail else ""))


def post(body, timeout=240):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {"_raw": e.read()[:300].decode("latin1")}


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def sse(body, abort_after_deltas=None, timeout=300):
    data = json.dumps(body).encode()
    s = socket.create_connection((HOST, PORT), timeout=timeout)
    s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: {HOST}:{PORT}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
               f"Connection: close\r\n\r\n").encode() + data)
    buf, events, head = b"", [], None
    t0 = time.time()
    while True:
        try:
            chunk = s.recv(65536)
        except socket.timeout:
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


def payloads(events):
    out = []
    for t, ev in events:
        for line in ev.split(b"\r\n"):
            if line.startswith(b"data: "):
                out.append((t, line[6:]))
    return out


def stream_text(events):
    s = ""
    for _, p in payloads(events):
        if p == b"[DONE]":
            continue
        c = json.loads(p)
        d = c["choices"][0].get("delta", {}).get("content")
        if d:
            s += d
    return s


M = "qwen35-0.8b"
GREEDY = {"temperature": 0.0}

# ============================================================ A. real stop truncation
msg = [{"role": "user", "content": "Repeat this exactly, nothing else: alpha beta gamma delta epsilon zeta eta theta"}]
st, r = post({"model": M, "messages": msg, "max_tokens": 60, "stop": ["gamma"], **GREEDY})
txt = r["choices"][0]["message"]["content"]
check("stop_truncation_status", st == 200)
check("stop_truncation_no_marker_in_output", "gamma" not in txt, repr(txt))
check("stop_truncation_prefix_present", txt.strip().startswith("alpha"), repr(txt))
check("stop_truncation_finish_reason_stop", r["choices"][0]["finish_reason"] == "stop",
      r["choices"][0]["finish_reason"])
OUT["stop_truncation"] = {"text": txt, "finish_reason": r["choices"][0]["finish_reason"],
                          "usage": r.get("usage")}

# streaming stop truncation
head, ev, _ = sse({"model": M, "messages": msg, "max_tokens": 60, "stop": ["gamma"],
                   "stream": True, **GREEDY})
st_txt = stream_text(ev)
check("stop_stream_no_marker", "gamma" not in st_txt, repr(st_txt))
check("stop_stream_prefix_present", st_txt.strip().startswith("alpha"), repr(st_txt))
OUT["stop_stream"] = {"text": st_txt}

# multi-stop / longest-on-tie
st, r = post({"model": M, "messages": msg, "max_tokens": 60,
              "stop": ["delta", "gamma", "beta"], **GREEDY})
txt = r["choices"][0]["message"]["content"]
check("stop_multi_earliest_wins", "beta" not in txt and "gamma" not in txt, repr(txt))

# no stop -> full output includes gamma
st, r = post({"model": M, "messages": msg, "max_tokens": 60, **GREEDY})
full = r["choices"][0]["message"]["content"]
check("stop_absent_full_output", "gamma" in full, repr(full[:120]))
OUT["stop_baseline_full"] = full

# ============================================================ B. prefix reuse (growing conversation)
def turn(msgs, **kw):
    st, r = post({"model": M, "messages": msgs, "max_tokens": 24, **GREEDY, **kw})
    return st, r


conv = [{"role": "user", "content": "What is the capital of France?"}]
st, r1 = turn(conv)
conv.append({"role": "assistant", "content": r1["choices"][0]["message"]["content"]})
conv.append({"role": "user", "content": "And of Japan?"})
st, r2 = turn(conv)
conv.append({"role": "assistant", "content": r2["choices"][0]["message"]["content"]})
conv.append({"role": "user", "content": "And of Italy?"})
st, r3 = turn(conv)

reuse = []
for i, r in enumerate((r1, r2, r3), 1):
    u = r["usage"]; x = r.get("x_fb", {})
    reuse.append({
        "turn": i,
        "prompt_tokens": u["prompt_tokens"],
        "cached_tokens": u["prompt_tokens_details"]["cached_tokens"],
        "completion_tokens": u["completion_tokens"],
        "reused_tokens": x.get("reused_tokens"),
        "new_prompt_tokens": x.get("new_prompt_tokens"),
        "replayed": x.get("replayed"),
        "replay_reason": x.get("replay_reason"),
        "context_used": x.get("context_used"),
    })
OUT["growing_conversation"] = reuse
check("reuse_turn1_no_cache", reuse[0]["cached_tokens"] == 0, json.dumps(reuse[0]))
check("reuse_turn2_cache_nonzero", reuse[1]["cached_tokens"] > 0, json.dumps(reuse[1]))
check("reuse_turn3_cache_nonzero", reuse[2]["cached_tokens"] > 0, json.dumps(reuse[2]))
check("reuse_turn2_cached_lt_prompt", reuse[1]["cached_tokens"] < reuse[1]["prompt_tokens"])
check("reuse_turn3_cached_ge_turn2", reuse[2]["cached_tokens"] >= reuse[1]["cached_tokens"])
for t in reuse:
    if t["reused_tokens"] is not None and t["new_prompt_tokens"] is not None:
        check(f"reuse_turn{t['turn']}_accounting_consistent",
              t["reused_tokens"] + t["new_prompt_tokens"] == t["prompt_tokens"],
              f"{t['reused_tokens']}+{t['new_prompt_tokens']} vs {t['prompt_tokens']}")
    if t["reused_tokens"] is not None:
        check(f"reuse_turn{t['turn']}_cached_matches_reused",
              t["cached_tokens"] == t["reused_tokens"],
              f"{t['cached_tokens']} vs {t['reused_tokens']}")

# ============================================================ C. edited history triggers replay
edited = json.loads(json.dumps(conv))
edited[1]["content"] = "Paris is the capital of France, and it is beautiful."
st, re_ = turn(edited)
xe = re_.get("x_fb", {})
OUT["edited_history"] = {"usage": re_["usage"], "x_fb": xe}
check("edited_history_replayed", xe.get("replayed") is True, json.dumps(xe))
check("edited_history_reason_present", bool(xe.get("replay_reason")), str(xe.get("replay_reason")))

# ============================================================ D. alternating conversation isolation
convA = [{"role": "user", "content": "What is the capital of France?"}]
convB = [{"role": "user", "content": "What is the largest planet in our solar system?"}]
st, a1 = turn(convA)
st, b1 = turn(convB)
convA.append({"role": "assistant", "content": a1["choices"][0]["message"]["content"]})
convA.append({"role": "user", "content": "And of Japan?"})
st, a2 = turn(convA)
st, b2 = turn(convB)
OUT["alternating"] = {
    "A1": a1["choices"][0]["message"]["content"], "B1": b1["choices"][0]["message"]["content"],
    "A2": a2["choices"][0]["message"]["content"], "B2": b2["choices"][0]["message"]["content"],
    "A2_x_fb": a2.get("x_fb"), "B2_x_fb": b2.get("x_fb"),
    "A2_usage": a2["usage"], "B2_usage": b2["usage"],
}
check("isolation_A1_about_france", "paris" in a1["choices"][0]["message"]["content"].lower(),
      a1["choices"][0]["message"]["content"][:80])
check("isolation_B1_about_planet", "jupiter" in b1["choices"][0]["message"]["content"].lower(),
      b1["choices"][0]["message"]["content"][:80])
check("isolation_B2_repeats_B1",
      b2["choices"][0]["message"]["content"] == b1["choices"][0]["message"]["content"],
      f"{b2['choices'][0]['message']['content'][:60]!r}")
check("isolation_A2_continues_A",
      "japan" not in b2["choices"][0]["message"]["content"].lower()
      and a2["choices"][0]["message"]["content"] != b2["choices"][0]["message"]["content"])
check("isolation_B2_no_replay_after_A",
      b2.get("x_fb", {}).get("replayed") is True or b2["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
      json.dumps(b2.get("x_fb")))

# ============================================================ E. sampling-only change does not leak
base_msgs = [{"role": "user", "content": "Name three colors."}]
st, g1 = post({"model": M, "messages": base_msgs, "max_tokens": 24, "temperature": 0.0})
st, s1 = post({"model": M, "messages": base_msgs, "max_tokens": 24,
               "temperature": 1.5, "top_p": 0.9, "top_k": 50, "seed": 7})
st, g2 = post({"model": M, "messages": base_msgs, "max_tokens": 24, "temperature": 0.0})
check("sampling_no_leak_greedy_restored",
      g1["choices"][0]["message"]["content"] == g2["choices"][0]["message"]["content"],
      f"{g1['choices'][0]['message']['content'][:50]!r} vs {g2['choices'][0]['message']['content'][:50]!r}")
check("sampling_sampling_differs", s1["choices"][0]["message"]["content"] != g1["choices"][0]["message"]["content"])
check("sampling_usage_prompt_identical",
      g1["usage"]["prompt_tokens"] == s1["usage"]["prompt_tokens"] == g2["usage"]["prompt_tokens"],
      f"{g1['usage']['prompt_tokens']}/{s1['usage']['prompt_tokens']}/{g2['usage']['prompt_tokens']}")
OUT["sampling_isolation"] = {"greedy1": g1["choices"][0]["message"]["content"],
                             "sampled": s1["choices"][0]["message"]["content"],
                             "greedy2": g2["choices"][0]["message"]["content"]}

# ============================================================ F. cancellation + recovery
cancel_msgs = [{"role": "user", "content": "Write a long detailed essay about the history of clocks."}]
head, ev, aborted = sse({"model": M, "messages": cancel_msgs, "max_tokens": 200,
                         "stream": True, **GREEDY}, abort_after_deltas=4)
partial = stream_text(ev)
check("cancel_stream_produced_partial", aborted and len(partial) > 0, repr(partial[:80]))
time.sleep(1.0)
st, h = get("/health")
check("cancel_server_still_healthy", st == 200 and h.get("ready") is True)

# recovery: fresh identical request must match a clean fresh baseline
st, rec1 = post({"model": M, "messages": cancel_msgs, "max_tokens": 24, **GREEDY})
# interleave an unrelated request to force state churn
st, mid = post({"model": M, "messages": [{"role": "user", "content": "What is 2+2?"}],
                "max_tokens": 12, **GREEDY})
st, rec2 = post({"model": M, "messages": cancel_msgs, "max_tokens": 24, **GREEDY})
check("cancel_recovery_200", st == 200)
check("cancel_recovery_matches_repeat",
      rec1["choices"][0]["message"]["content"] == rec2["choices"][0]["message"]["content"],
      f"{rec1['choices'][0]['message']['content'][:50]!r} vs {rec2['choices'][0]['message']['content'][:50]!r}")
OUT["cancellation"] = {"partial": partial, "recovery1": rec1["choices"][0]["message"]["content"],
                       "recovery2": rec2["choices"][0]["message"]["content"],
                       "recovery1_x_fb": rec1.get("x_fb"), "recovery2_x_fb": rec2.get("x_fb")}

# ============================================================ G. context capacity
cap = get("/health")[1]["model"]["context"]["allocated_capacity"]
st, b = post({"model": M, "messages": [{"role": "user", "content": "x"}], "max_tokens": 8, **GREEDY})
check("capacity_known", cap == 512, str(cap))

# find a prompt length close to capacity by padding
def pad_prompt(n_words):
    return " ".join(["word"] * n_words)

overflow_found = None
for n in (400, 800, 1200, 2000, 4000):
    st, r = post({"model": M, "messages": [{"role": "user", "content": pad_prompt(n)}],
                  "max_tokens": 4, **GREEDY})
    if st >= 400:
        overflow_found = (n, st, r)
        break
check("capacity_overflow_rejected_400", overflow_found is not None and overflow_found[1] == 400,
      json.dumps(overflow_found)[:300] if overflow_found else "no overflow triggered")
if overflow_found:
    _, st_, r_ = overflow_found
    check("capacity_overflow_code", r_.get("error", {}).get("code") == "context_length_exceeded",
          json.dumps(r_.get("error")))
    OUT["capacity_overflow"] = {"words": overflow_found[0], "status": st_, "body": r_}

# near-capacity: large prompt, small max_tokens; verify no overflow & correct numerics
st, near = post({"model": M, "messages": [{"role": "user", "content": pad_prompt(700)}],
                 "max_tokens": 4, **GREEDY})
check("capacity_near_200", st == 200, f"status={st} {json.dumps(near)[:200]}")
if st == 200:
    xn = near.get("x_fb", {})
    OUT["capacity_near"] = {"usage": near["usage"], "x_fb": xn}
    check("capacity_near_context_used_le_capacity",
          xn.get("context_used", 0) <= cap, f"used={xn.get('context_used')} cap={cap}")
    check("capacity_near_completion_within_budget",
          near["usage"]["completion_tokens"] <= 4, str(near["usage"]["completion_tokens"]))
    # max_tokens clamping must not exceed remaining capacity
    check("capacity_near_prompt_plus_completion_le_cap",
          near["usage"]["prompt_tokens"] + near["usage"]["completion_tokens"] <= cap,
          f"{near['usage']['prompt_tokens']}+{near['usage']['completion_tokens']} vs {cap}")

# recovery after overflow
st, after = post({"model": M, "messages": [{"role": "user", "content": "Reply with the single word: hello"}],
                  "max_tokens": 16, **GREEDY})
check("capacity_recovery_after_overflow_200", st == 200, f"status={st}")
check("capacity_recovery_content_ok",
      after["choices"][0]["message"]["content"].strip().lower().startswith("hello"),
      repr(after["choices"][0]["message"]["content"]))
OUT["capacity_recovery"] = after["choices"][0]["message"]["content"]

# ============================================================ H. malformed / transport robustness
s = socket.create_connection((HOST, PORT), timeout=30)
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\n{bad}")
resp = b""
try:
    while True:
        c = s.recv(65536)
        if not c:
            break
        resp += c
except Exception:
    pass
s.close()
check("malformed_json_returns_400", b" 400 " in resp.split(b"\r\n")[0], resp.split(b"\r\n")[0].decode("latin1"))

s = socket.create_connection((HOST, PORT), timeout=30)
s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
resp = b""
try:
    while True:
        c = s.recv(65536)
        if not c:
            break
        resp += c
except Exception:
    pass
s.close()
check("health_after_malformed_json", b"200" in resp.split(b"\r\n")[0], resp.split(b"\r\n")[0].decode("latin1"))

summary = {"total": len(results), "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]]}
OUT["summary"] = summary
OUT["results"] = results
print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failed"}))
if summary["failed"]:
    print("FAILED:", json.dumps(summary["failed"], indent=2))
with open(sys.argv[2], "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
sys.exit(0 if not summary["failed"] else 1)
