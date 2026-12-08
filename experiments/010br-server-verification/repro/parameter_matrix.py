#!/usr/bin/env python3
"""010B.R: neutral-parameter matrix as an ordinary client would send it
(including integer-valued JSON numbers), plus supported-parameter acceptance."""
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
    def dec(raw):
        try:
            return json.loads(raw)
        except Exception:
            return {"_sse_or_raw": raw[:400].decode("latin1")}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dec(r.read())
    except urllib.error.HTTPError as e:
        return e.code, dec(e.read())


M = "qwen35-0.8b"
MSG = [{"role": "user", "content": "Reply with exactly one word: OK"}]

# ---- neutral values that MUST be accepted, including integer encodings
neutral = [
    ("presence_penalty_int0", {"presence_penalty": 0}),
    ("presence_penalty_float0", {"presence_penalty": 0.0}),
    ("frequency_penalty_int0", {"frequency_penalty": 0}),
    ("min_p_int0", {"min_p": 0}),
    ("min_p_float0", {"min_p": 0.0}),
    ("repetition_penalty_int1", {"repetition_penalty": 1}),
    ("repetition_penalty_float1", {"repetition_penalty": 1.0}),
    ("repeat_penalty_int1", {"repeat_penalty": 1}),
    ("repeat_penalty_float1", {"repeat_penalty": 1.0}),
    ("top_k_int", {"top_k": 40}),
    ("top_p_float", {"top_p": 0.95}),
    ("top_p_int1", {"top_p": 1}),
    ("temperature_int0", {"temperature": 0}),
    ("temperature_float", {"temperature": 0.7}),
    ("seed_int", {"seed": 42}),
    ("seed_neg", {"seed": -1}),
    ("n_int1", {"n": 1}),
    ("stream_false", {"stream": False}),
    ("max_tokens_int", {"max_tokens": 16}),
    ("max_completion_tokens_int", {"max_completion_tokens": 16}),
    ("stop_string", {"stop": "OK"}),
    ("stop_array", {"stop": ["OK", "X"]}),
    ("stream_options_usage", {"stream": True, "stream_options": {"include_usage": True}}),
    ("response_format_text", {"response_format": {"type": "text"}}),
    ("logprobs_false", {"logprobs": False}),
    ("logprobs_null", {"logprobs": None}),
    ("content_array_text", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Reply with exactly one word: OK"}]}]}),
    ("system_role", {"messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Reply with exactly one word: OK"}]}),
    ("developer_role", {"messages": [{"role": "developer", "content": "Be terse."}, {"role": "user", "content": "Reply with exactly one word: OK"}]}),
    ("content_null", {"messages": [{"role": "user", "content": None}]}),
    ("unknown_extra_field", {"user": "someone", "foo": 1}),
]
acc = []
for name, extra in neutral:
    body = {"model": M, "messages": extra.pop("messages", MSG), "temperature": 0}
    body.update(extra)
    st, r = post(body)
    acc.append({"case": name, "status": st,
                "code": r.get("error", {}).get("code") if st >= 400 else None,
                "message": r.get("error", {}).get("message") if st >= 400 else None})
    check(f"neutral_accept_{name}", st == 200, f"status={st} {json.dumps(r.get('error'))[:120] if st>=400 else ''}")
OUT["neutral_accepted"] = acc

# ---- non-neutral values that MUST be rejected
nonneutral = [
    ("presence_penalty_0.5", {"presence_penalty": 0.5}, "feature_not_supported"),
    ("frequency_penalty_0.5", {"frequency_penalty": 0.5}, "feature_not_supported"),
    ("min_p_0.1", {"min_p": 0.1}, "feature_not_supported"),
    ("repetition_penalty_1.15", {"repetition_penalty": 1.15}, "feature_not_supported"),
    ("repeat_penalty_1.1", {"repeat_penalty": 1.1}, "feature_not_supported"),
    ("logit_bias", {"logit_bias": {"1": 1}}, "feature_not_supported"),
    ("logprobs_true", {"logprobs": True}, "feature_not_supported"),
    ("top_logprobs", {"top_logprobs": 1}, "feature_not_supported"),
    ("n_2", {"n": 2}, "feature_not_supported"),
    ("tools", {"tools": [{"type": "function", "function": {"name": "x"}}]}, "feature_not_supported"),
    ("tool_choice", {"tool_choice": "auto"}, "feature_not_supported"),
    ("response_format_json", {"response_format": {"type": "json_object"}}, "feature_not_supported"),
]
rej = []
for name, extra, want in nonneutral:
    body = {"model": M, "messages": MSG, "temperature": 0}
    body.update(extra)
    st, r = post(body)
    code = r.get("error", {}).get("code")
    rej.append({"case": name, "status": st, "code": code,
                "message": r.get("error", {}).get("message")})
    check(f"nonneutral_reject_{name}", st == 400 and code == want,
          f"status={st} code={code}")

# ---- both max_tokens and max_completion_tokens, equal -> accepted
st, r = post({"model": M, "messages": MSG, "temperature": 0,
              "max_tokens": 16, "max_completion_tokens": 16})
check("both_max_equal_accepted", st == 200, f"status={st}")
st, r = post({"model": M, "messages": MSG, "temperature": 0,
              "max_tokens": 16, "max_completion_tokens": 8})
check("both_max_conflict_rejected", st == 400 and r.get("error", {}).get("code") == "bad_request",
      f"status={st} {json.dumps(r.get('error'))[:120]}")

# ---- /v1/completions is deferred (404), not silently aliased
try:
    with urllib.request.urlopen(urllib.request.Request(
            BASE + "/v1/completions", data=b'{"prompt":"x"}', method="POST",
            headers={"Content-Type": "application/json"}), timeout=60) as r:
        st = r.status
except urllib.error.HTTPError as e:
    st = e.code
check("v1_completions_not_implemented", st == 404, f"status={st}")

# ---- assistant reasoning history rejected
st, r = post({"model": M, "temperature": 0, "messages": [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello", "reasoning": "secret"}]})
check("assistant_reasoning_rejected", st == 400 and r.get("error", {}).get("code") == "feature_not_supported",
      f"status={st} code={r.get('error',{}).get('code')}")

summary = {"total": len(results), "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]]}
OUT["nonneutral_rejected"] = rej
OUT["summary"], OUT["results"] = summary, results
print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failed"}))
if summary["failed"]:
    print("FAILED:", json.dumps(summary["failed"], indent=2))
with open(sys.argv[2], "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
sys.exit(0 if not summary["failed"] else 1)
