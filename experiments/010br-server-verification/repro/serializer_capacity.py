#!/usr/bin/env python3
"""010B.R: verify documented native-template limitation vs prefix-preserving override,
plus exact-capacity behaviour on a --context 96 server."""
import json, sys, urllib.request, urllib.error

def mk(port):
    base = f"http://127.0.0.1:{port}"
    def post(body, timeout=240):
        req = urllib.request.Request(base + "/v1/chat/completions",
                                     data=json.dumps(body).encode(), method="POST")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    def get(p):
        with urllib.request.urlopen(base + p, timeout=60) as r:
            return r.status, json.loads(r.read())
    return post, get

MODE = sys.argv[1]
OUT, results = {}, []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ((" | " + detail) if detail else ""))


M = "qwen35-0.8b"

if MODE == "override":
    post, get = mk(int(sys.argv[2]))
    st, h = get("/health")
    OUT["serializer"] = h["model"]["chat_serializer"]
    check("override_serializer_active", h["model"]["chat_serializer"] == "qwen38-27b",
          h["model"]["chat_serializer"])
    TURNS = [
        "Reply with exactly one word: OK",
        "What is 4+4? Reply with only the number.",
        "What is the chemical symbol for gold? Reply with only the symbol.",
        "Reply with exactly one word: COBALT",
        "What is 12*12? Reply with only the number.",
    ]
    conv, rows = [], []
    for i, q in enumerate(TURNS, 1):
        conv.append({"role": "user", "content": q})
        st, r = post({"model": M, "messages": conv, "temperature": 0, "max_tokens": 24})
        txt = r["choices"][0]["message"]["content"]
        u, x = r["usage"], r.get("x_fb", {})
        rows.append({"turn": i, "status": st, "reply": txt,
                     "finish_reason": r["choices"][0]["finish_reason"],
                     "prompt_tokens": u["prompt_tokens"],
                     "cached_tokens": u["prompt_tokens_details"]["cached_tokens"],
                     "completion_tokens": u["completion_tokens"],
                     "reused_tokens": x.get("reused_tokens"),
                     "new_prompt_tokens": x.get("new_prompt_tokens"),
                     "replayed": x.get("replayed"), "replay_reason": x.get("replay_reason"),
                     "context_used": x.get("context_used"),
                     "prefill_us": x.get("prefill_us")})
        conv.append({"role": "assistant", "content": txt})
    OUT["growing"] = rows
    check("override_all_200", all(r["status"] == 200 for r in rows))
    check("override_turn1_no_cache", rows[0]["cached_tokens"] == 0, json.dumps(rows[0]))
    for r in rows[1:]:
        check(f"override_turn{r['turn']}_reuse", r["cached_tokens"] > 0, json.dumps(r))
        check(f"override_turn{r['turn']}_accounting",
              r["reused_tokens"] + r["new_prompt_tokens"] == r["prompt_tokens"],
              f"{r['reused_tokens']}+{r['new_prompt_tokens']} vs {r['prompt_tokens']}")
        check(f"override_turn{r['turn']}_reused_eq_prev_used",
              r["reused_tokens"] == rows[r["turn"]-2]["context_used"],
              f"reused={r['reused_tokens']} prev_used={rows[r['turn']-2]['context_used']}")
    check("override_no_replay_turns2plus",
          all(r["replayed"] is False and r["replay_reason"] == "none" for r in rows[1:]),
          str([r["replay_reason"] for r in rows]))
    # isolation still holds under override
    convA = [{"role": "user", "content": "Remember the codeword MARBLE-771. Reply only OK."}]
    convB = [{"role": "user", "content": "Remember the codeword QUARTZ-449. Reply only OK."}]
    st, A1 = post({"model": M, "messages": convA, "temperature": 0, "max_tokens": 12})
    st, B1 = post({"model": M, "messages": convB, "temperature": 0, "max_tokens": 12})
    convA.append({"role": "assistant", "content": A1["choices"][0]["message"]["content"]})
    convA.append({"role": "user", "content": "What was the codeword? Reply only the codeword."})
    convB.append({"role": "assistant", "content": B1["choices"][0]["message"]["content"]})
    convB.append({"role": "user", "content": "What was the codeword? Reply only the codeword."})
    st, A2 = post({"model": M, "messages": convA, "temperature": 0, "max_tokens": 16})
    st, B2 = post({"model": M, "messages": convB, "temperature": 0, "max_tokens": 16})
    ta = A2["choices"][0]["message"]["content"]
    tb = B2["choices"][0]["message"]["content"]
    OUT["isolation"] = {"A2": ta, "B2": tb, "A2_x_fb": A2.get("x_fb"), "B2_x_fb": B2.get("x_fb")}
    check("override_isolation_A", "MARBLE" in ta.upper(), repr(ta))
    check("override_isolation_B", "QUARTZ" in tb.upper(), repr(tb))
    check("override_isolation_no_cross", "QUARTZ" not in ta.upper() and "MARBLE" not in tb.upper())
    check("override_isolation_B_replays", B2.get("x_fb", {}).get("replayed") is True,
          json.dumps(B2.get("x_fb")))

elif MODE == "capacity":
    post, get = mk(int(sys.argv[2]))
    st, h = get("/health")
    cap = h["model"]["context"]["allocated_capacity"]
    OUT["capacity"] = cap
    check("capacity_is_96", cap == 96, str(cap))

    def probe(nwords, maxtok=8):
        content = " ".join(["alpha"] * nwords)
        return post({"model": M, "messages": [{"role": "user", "content": content}],
                     "temperature": 0, "max_tokens": maxtok})

    # find largest nwords that fits
    lo, hi = 1, 200
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        st, r = probe(mid)
        if st == 200:
            best = (mid, r)
            lo = mid + 1
        else:
            hi = mid - 1
    OUT["largest_fitting"] = {"nwords": best[0], "prompt_tokens": best[1]["usage"]["prompt_tokens"],
                              "x_fb": best[1].get("x_fb"),
                              "finish_reason": best[1]["choices"][0]["finish_reason"]}
    check("capacity_found_fitting_prompt", best is not None)
    check("capacity_fitting_within", best[1]["usage"]["prompt_tokens"] <= cap,
          str(best[1]["usage"]["prompt_tokens"]))
    check("capacity_context_used_le_cap", best[1].get("x_fb", {}).get("context_used", 0) <= cap,
          str(best[1].get("x_fb", {}).get("context_used")))

    # overflow
    st, r = probe(best[0] + 40)
    OUT["overflow"] = {"status": st, "body": r}
    check("capacity_overflow_400", st == 400, f"status={st}")
    check("capacity_overflow_code", r.get("error", {}).get("code") == "context_length_exceeded",
          json.dumps(r.get("error")))
    # overflow via streaming must also be a clean 400 JSON (not a started SSE)
    import socket
    data = json.dumps({"model": M, "stream": True, "temperature": 0, "max_tokens": 8,
                       "messages": [{"role": "user", "content": " ".join(["alpha"] * (best[0] + 40))}]}).encode()
    s = socket.create_connection(("127.0.0.1", int(sys.argv[2])), timeout=120)
    s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data)
    resp = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        resp += c
    s.close()
    OUT["overflow_stream_raw_head"] = resp.split(b"\r\n\r\n")[0].decode("latin1")
    check("capacity_overflow_stream_400_json",
          b"400" in resp.split(b"\r\n")[0] and b"application/json" in resp.split(b"\r\n\r\n")[0],
          resp.split(b"\r\n")[0].decode("latin1"))

    # exact-capacity search: tune to prompt_tokens == cap
    target = cap
    exact = None
    base_n = best[0]
    for extra in range(0, 60):
        st, r = probe(base_n + extra)
        if st != 200:
            break
        pt = r["usage"]["prompt_tokens"]
        if pt == target:
            exact = (base_n + extra, r)
            break
    OUT["exact_capacity_search"] = None if exact is None else {
        "nwords": exact[0], "usage": exact[1]["usage"], "x_fb": exact[1].get("x_fb"),
        "finish_reason": exact[1]["choices"][0]["finish_reason"],
        "reply": exact[1]["choices"][0]["message"]["content"]}
    check("exact_capacity_case_found", exact is not None,
          "could not construct a prompt of exactly the capacity")
    if exact:
        r = exact[1]
        u, x = r["usage"], r.get("x_fb", {})
        check("exact_capacity_prompt_equals_cap", u["prompt_tokens"] == cap, str(u["prompt_tokens"]))
        check("exact_capacity_one_sampled_token", u["completion_tokens"] == 1,
              str(u["completion_tokens"]))
        check("exact_capacity_context_used_eq_cap", x.get("context_used") == cap,
              str(x.get("context_used")))
        check("exact_capacity_finish_length", r["choices"][0]["finish_reason"] == "length",
              r["choices"][0]["finish_reason"])
        check("exact_capacity_no_exceed",
              u["prompt_tokens"] + u["completion_tokens"] <= cap + 1,
              f"{u['prompt_tokens']}+{u['completion_tokens']} cap={cap}")
        # committed vs sampled: next identical request must reuse or safely replay
        st2, r2 = probe(exact[0], maxtok=8)
        OUT["exact_capacity_repeat"] = {"status": st2, "usage": r2.get("usage"),
                                        "x_fb": r2.get("x_fb")}
        check("exact_capacity_repeat_200", st2 == 200, f"status={st2}")
        check("exact_capacity_repeat_context_le_cap",
              r2.get("x_fb", {}).get("context_used", 0) <= cap,
              str(r2.get("x_fb", {}).get("context_used")))

    # recovery numerics after capacity pressure
    st, rec = post({"model": M, "messages": [{"role": "user", "content": "What is 2+2? Reply only the number."}],
                    "temperature": 0, "max_tokens": 8})
    st, rec2 = post({"model": M, "messages": [{"role": "user", "content": "What is 2+2? Reply only the number."}],
                     "temperature": 0, "max_tokens": 8})
    OUT["recovery"] = {"a": rec["choices"][0]["message"]["content"],
                       "b": rec2["choices"][0]["message"]["content"]}
    check("capacity_recovery_200", st == 200)
    check("capacity_recovery_correct", "4" in rec["choices"][0]["message"]["content"],
          repr(rec["choices"][0]["message"]["content"]))
    check("capacity_recovery_deterministic",
          rec["choices"][0]["message"]["content"] == rec2["choices"][0]["message"]["content"])

summary = {"total": len(results), "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]]}
OUT["summary"], OUT["results"] = summary, results
print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failed"}))
if summary["failed"]:
    print("FAILED:", json.dumps(summary["failed"], indent=2))
with open(sys.argv[3], "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
sys.exit(0 if not summary["failed"] else 1)
