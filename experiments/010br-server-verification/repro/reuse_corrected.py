#!/usr/bin/env python3
"""010B.R corrected request-state reuse suite (naturally-completing turns)."""
import json, sys, urllib.request, urllib.error

HOST, PORT = "127.0.0.1", int(sys.argv[1])
BASE = f"http://{HOST}:{PORT}"
OUT, results = {}, []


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
        return e.code, json.loads(e.read())


M = "qwen35-0.8b"

# Short deterministic prompts that complete naturally (finish_reason == stop)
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
                 "context_used": x.get("context_used")})
    conv.append({"role": "assistant", "content": txt})

OUT["growing_conversation"] = rows
check("all_turns_200", all(r["status"] == 200 for r in rows))
check("all_turns_natural_stop", all(r["finish_reason"] == "stop" for r in rows),
      str([r["finish_reason"] for r in rows]))
check("turn1_no_cache", rows[0]["cached_tokens"] == 0, json.dumps(rows[0]))
for r in rows[1:]:
    check(f"turn{r['turn']}_reuse_nonzero", r["cached_tokens"] > 0, json.dumps(r))
    check(f"turn{r['turn']}_accounting_consistent",
          r["reused_tokens"] + r["new_prompt_tokens"] == r["prompt_tokens"],
          f"{r['reused_tokens']}+{r['new_prompt_tokens']} vs {r['prompt_tokens']}")
    check(f"turn{r['turn']}_cached_matches_reused",
          r["cached_tokens"] == r["reused_tokens"])
    check(f"turn{r['turn']}_no_replay", r["replayed"] is False and r["replay_reason"] == "none",
          f"{r['replayed']}/{r['replay_reason']}")
check("reuse_monotonic", all(rows[i]["cached_tokens"] <= rows[i+1]["cached_tokens"]
                             for i in range(len(rows)-1)),
      str([r["cached_tokens"] for r in rows]))
check("prompt_tokens_monotonic", all(rows[i]["prompt_tokens"] < rows[i+1]["prompt_tokens"]
                                     for i in range(len(rows)-1)),
      str([r["prompt_tokens"] for r in rows]))
# reused must equal previous turn's context_used (prompt+committed) when fully compatible
for i in range(1, len(rows)):
    prev_used = rows[i-1]["context_used"]
    check(f"turn{rows[i]['turn']}_reused_equals_prev_context_used",
          rows[i]["reused_tokens"] == prev_used,
          f"reused={rows[i]['reused_tokens']} prev_context_used={prev_used}")

# ---- identical repeat with max_tokens=1 -> 100% reuse (committed len == np)
m1 = [{"role": "user", "content": "Reply with exactly one word: Under"}]
st, a = post({"model": M, "messages": m1, "temperature": 0, "max_tokens": 1})
st, b = post({"model": M, "messages": m1, "temperature": 0, "max_tokens": 1})
xa, xb = a.get("x_fb", {}), b.get("x_fb", {})
OUT["identical_max1"] = {"first": xa, "second": xb, "usage_first": a["usage"], "usage_second": b["usage"],
                         "reply_a": a["choices"][0]["message"]["content"],
                         "reply_b": b["choices"][0]["message"]["content"]}
check("identical_max1_second_full_reuse", xb.get("reused_tokens") == b["usage"]["prompt_tokens"],
      f"reused={xb.get('reused_tokens')} prompt={b['usage']['prompt_tokens']}")
check("identical_max1_second_new_zero", xb.get("new_prompt_tokens") == 0, str(xb.get("new_prompt_tokens")))
check("identical_max1_replies_match",
      a["choices"][0]["message"]["content"] == b["choices"][0]["message"]["content"])

# ---- identical repeat with max_tokens>1 -> safe prefix-mismatch replay, identical text
m8 = [{"role": "user", "content": "Name the capital of Spain in one short sentence."}]
st, a = post({"model": M, "messages": m8, "temperature": 0, "max_tokens": 8})
st, b = post({"model": M, "messages": m8, "temperature": 0, "max_tokens": 8})
OUT["identical_max8"] = {"first": a.get("x_fb"), "second": b.get("x_fb"),
                         "reply_a": a["choices"][0]["message"]["content"],
                         "reply_b": b["choices"][0]["message"]["content"]}
check("identical_max8_replays", b.get("x_fb", {}).get("replay_reason") == "prefix-mismatch",
      str(b.get("x_fb", {}).get("replay_reason")))
check("identical_max8_text_identical",
      a["choices"][0]["message"]["content"] == b["choices"][0]["message"]["content"])

# ---- cached-vs-fresh behavioural equivalence (text level)
# fresh: force replay by interleaving an unrelated request first
target = [{"role": "user", "content": "Name the capital of Spain in one short sentence."}]
st, _ = post({"model": M, "messages": [{"role": "user", "content": "What is 2+2?"}],
              "temperature": 0, "max_tokens": 6})
st, fresh = post({"model": M, "messages": target, "temperature": 0, "max_tokens": 8})
st, _ = post({"model": M, "messages": [{"role": "user", "content": "What is 3+3?"}],
              "temperature": 0, "max_tokens": 6})
st, fresh2 = post({"model": M, "messages": target, "temperature": 0, "max_tokens": 8})
check("fresh_replay_both", fresh.get("x_fb", {}).get("replayed") is True
      and fresh2.get("x_fb", {}).get("replayed") is True)
check("fresh_deterministic", fresh["choices"][0]["message"]["content"] ==
      fresh2["choices"][0]["message"]["content"])
check("cached_equals_fresh_text",
      fresh["choices"][0]["message"]["content"] == a["choices"][0]["message"]["content"],
      f"fresh={fresh['choices'][0]['message']['content'][:60]!r} cached={a['choices'][0]['message']['content'][:60]!r}")
OUT["cached_vs_fresh"] = {"cached": a["choices"][0]["message"]["content"],
                          "fresh": fresh["choices"][0]["message"]["content"],
                          "fresh_x_fb": fresh.get("x_fb")}

# ---- edited history triggers replay
edited = json.loads(json.dumps(conv))
edited[1]["content"] = "OKAY"
st, e = post({"model": M, "messages": edited, "temperature": 0, "max_tokens": 24})
xe = e.get("x_fb", {})
OUT["edited_history"] = {"x_fb": xe, "usage": e["usage"]}
check("edited_history_replayed", xe.get("replayed") is True, json.dumps(xe))
check("edited_history_prefix_mismatch", xe.get("replay_reason") == "prefix-mismatch",
      str(xe.get("replay_reason")))

# ---- alternating unrelated conversations remain isolated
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
OUT["alternating_isolation"] = {"A1": A1["choices"][0]["message"]["content"],
                                "B1": B1["choices"][0]["message"]["content"],
                                "A2": ta, "B2": tb,
                                "A2_x_fb": A2.get("x_fb"), "B2_x_fb": B2.get("x_fb")}
check("isolation_A_recalls_marble", "MARBLE" in ta.upper(), repr(ta))
check("isolation_B_recalls_quartz", "QUARTZ" in tb.upper(), repr(tb))
check("isolation_no_cross_contamination", "QUARTZ" not in ta.upper() and "MARBLE" not in tb.upper())
check("isolation_B_replayed_after_A", B2.get("x_fb", {}).get("replayed") is True,
      json.dumps(B2.get("x_fb")))

# ---- sampling-only change does not leak (reuse state must be sampler-independent)
sm = [{"role": "user", "content": "Name three colors."}]
st, g1 = post({"model": M, "messages": sm, "temperature": 0, "max_tokens": 24})
st, s1 = post({"model": M, "messages": sm, "temperature": 1.4, "top_p": 0.9, "top_k": 60,
               "seed": 99, "max_tokens": 24})
st, g2 = post({"model": M, "messages": sm, "temperature": 0, "max_tokens": 24})
OUT["sampling_isolation"] = {"greedy1": g1["choices"][0]["message"]["content"],
                             "sampled": s1["choices"][0]["message"]["content"],
                             "greedy2": g2["choices"][0]["message"]["content"],
                             "s1_x_fb": s1.get("x_fb"), "g2_x_fb": g2.get("x_fb")}
check("sampling_only_greedy_restored",
      g1["choices"][0]["message"]["content"] == g2["choices"][0]["message"]["content"])
check("sampling_only_sampled_differs",
      s1["choices"][0]["message"]["content"] != g1["choices"][0]["message"]["content"])
check("sampling_only_prompt_tokens_equal",
      g1["usage"]["prompt_tokens"] == s1["usage"]["prompt_tokens"] == g2["usage"]["prompt_tokens"])
check("sampling_only_s1_reuses_prompt",
      s1["usage"]["prompt_tokens_details"]["cached_tokens"] > 0,
      json.dumps(s1["usage"]))

summary = {"total": len(results), "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]]}
OUT["summary"], OUT["results"] = summary, results
print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failed"}))
if summary["failed"]:
    print("FAILED:", json.dumps(summary["failed"], indent=2))
with open(sys.argv[2], "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
sys.exit(0 if not summary["failed"] else 1)
