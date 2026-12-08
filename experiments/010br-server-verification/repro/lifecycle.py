#!/usr/bin/env python3
"""010B.R independent lifecycle verification: signals, single-flight, cold/warm cache,
bounded disconnect, SIGTERM during generation."""
import json, os, signal, socket, subprocess, sys, time, urllib.request, urllib.error

REPO = "/Users/<user>/dev/FORTHBrain"
OUT, results = {}, []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ((" | " + detail) if detail else ""))


def start(port, extra=None, cache=None, log=None):
    env = dict(os.environ)
    if cache:
        env["XDG_CACHE_HOME"] = cache
    cmd = ["sh", "tools/server/run-server.sh", "--model", "qwen35-0.8b",
           "--port", str(port), "--context", "256"] + (extra or [])
    lf = open(log, "w")
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return p, lf


def wait_ready(port, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0, json.loads(r.read())
        except Exception:
            time.sleep(0.3)
    return None, None


def post(port, body, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


M = "qwen35-0.8b"

# ================================================== 1. cold vs warm cache startup
cold_cache = os.path.join(REPO, "build/tmp/010br/scratch/coldcache")
os.makedirs(cold_cache, exist_ok=True)
p, lf = start(18741, cache=cold_cache, log=f"{REPO}/build/tmp/010br/logs/life-cold.log")
t_cold, h = wait_ready(18741)
check("cold_cache_startup_ready", t_cold is not None, f"{t_cold}")
OUT["cold_startup_s"] = t_cold
p.send_signal(signal.SIGTERM)
rc = p.wait(timeout=60)
lf.close()
check("cold_cache_sigterm_rc0", rc == 0, f"rc={rc}")

warm_cache = os.path.join(REPO, "build/gforth-cache-010b")
p, lf = start(18742, cache=warm_cache, log=f"{REPO}/build/tmp/010br/logs/life-warm.log")
t_warm, h = wait_ready(18742)
check("warm_cache_startup_ready", t_warm is not None, f"{t_warm}")
OUT["warm_startup_s"] = t_warm
check("startup_warm_not_slower_than_cold", t_warm is not None and t_cold is not None and t_warm <= t_cold + 5,
      f"cold={t_cold} warm={t_warm}")

# ================================================== 2. single-flight (serial) behaviour
import threading
res = {}


def worker(key, body, delay=0.0):
    time.sleep(delay)
    t0 = time.time()
    try:
        st, r = post(18742, body)
        res[key] = {"status": st, "elapsed": time.time() - t0,
                    "text": r.get("choices", [{}])[0].get("message", {}).get("content")}
    except Exception as e:
        res[key] = {"error": str(e)}


t1 = threading.Thread(target=worker, args=("a", {"model": M, "temperature": 0, "max_tokens": 40,
    "messages": [{"role": "user", "content": "Write a sentence about the sea."}]}))
t2 = threading.Thread(target=worker, args=("b", {"model": M, "temperature": 0, "max_tokens": 8,
    "messages": [{"role": "user", "content": "What is 2+2? Reply only the number."}]}, 0.2))
t1.start(); t2.start(); t1.join(); t2.join()
OUT["single_flight"] = res
check("single_flight_both_succeed", res.get("a", {}).get("status") == 200
      and res.get("b", {}).get("status") == 200, json.dumps(res)[:300])
check("single_flight_serialised", res["b"]["elapsed"] >= res["a"]["elapsed"] * 0.5,
      f"a={res['a']['elapsed']:.2f}s b={res['b']['elapsed']:.2f}s")

# ================================================== 3. bounded disconnect then valid request
data = json.dumps({"model": M, "stream": True, "temperature": 0, "max_tokens": 300,
                   "messages": [{"role": "user", "content": "Write a very long essay about clocks."}]}).encode()
s = socket.create_connection(("127.0.0.1", 18742), timeout=120)
s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
           f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data)
got = b""
n = 0
t0 = time.time()
while n < 3 and time.time() - t0 < 60:
    c = s.recv(65536)
    if not c:
        break
    got += c
    n += got.count(b"data: ")
s.close()
OUT["disconnect_partial_bytes"] = len(got)
check("disconnect_stream_started", b"data: " in got, f"bytes={len(got)}")
time.sleep(2.0)
st, after = post(18742, {"model": M, "temperature": 0, "max_tokens": 8,
                         "messages": [{"role": "user", "content": "What is 2+2? Reply only the number."}]})
check("disconnect_subsequent_request_200", st == 200, f"status={st}")
check("disconnect_subsequent_correct", "4" in after["choices"][0]["message"]["content"],
      repr(after["choices"][0]["message"]["content"]))
OUT["disconnect_after_x_fb"] = after.get("x_fb")

# ================================================== 4. SIGTERM during generation
data = json.dumps({"model": M, "stream": True, "temperature": 0, "max_tokens": 600,
                   "messages": [{"role": "user", "content": "Write an extremely long essay about time."}]}).encode()
s = socket.create_connection(("127.0.0.1", 18742), timeout=180)
s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
           f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data)
got = b""
while True:
    c = s.recv(65536)
    if not c:
        break
    got += c
    if got.count(b"data: ") >= 3:
        break
p.send_signal(signal.SIGTERM)
try:
    s.close()
except Exception:
    pass
rc = p.wait(timeout=120)
lf.close()
log = open(f"{REPO}/build/tmp/010br/logs/life-warm.log").read()
OUT["sigterm_during_generation"] = {"rc": rc, "log_tail": log[-600:]}
check("sigterm_during_generation_rc0", rc == 0, f"rc={rc}")
check("sigterm_during_generation_clean_message", "server shutdown complete" in log,
      log[-200:].replace("\n", " | "))
check("sigterm_no_fatal_error", "server fatal error" not in log,
      [l for l in log.splitlines() if "fatal" in l])

# ================================================== 5. SIGINT clean shutdown
p, lf = start(18743, cache=warm_cache, log=f"{REPO}/build/tmp/010br/logs/life-sigint.log")
t_r, h = wait_ready(18743)
check("sigint_server_ready", t_r is not None)
p.send_signal(signal.SIGINT)
try:
    rc = p.wait(timeout=120)
except subprocess.TimeoutExpired:
    p.kill(); rc = "timeout"
lf.close()
log = open(f"{REPO}/build/tmp/010br/logs/life-sigint.log").read()
OUT["sigint"] = {"rc": rc, "log_tail": log[-400:]}
check("sigint_rc0", rc == 0, f"rc={rc}")
check("sigint_clean_message", "server shutdown complete" in log, log[-200:].replace("\n", " | "))
check("sigint_no_fatal_error", "server fatal error" not in log)

# ================================================== 6. SIGTERM idle shutdown
p, lf = start(18744, cache=warm_cache, log=f"{REPO}/build/tmp/010br/logs/life-sigterm-idle.log")
t_r, h = wait_ready(18744)
check("sigterm_idle_ready", t_r is not None)
time.sleep(1.0)
p.send_signal(signal.SIGTERM)
try:
    rc = p.wait(timeout=120)
except subprocess.TimeoutExpired:
    p.kill(); rc = "timeout"
lf.close()
log = open(f"{REPO}/build/tmp/010br/logs/life-sigterm-idle.log").read()
OUT["sigterm_idle"] = {"rc": rc, "log_tail": log[-400:]}
check("sigterm_idle_rc0", rc == 0, f"rc={rc}")
check("sigterm_idle_clean_message", "server shutdown complete" in log, log[-200:].replace("\n", " | "))
check("sigterm_idle_no_fatal_error", "server fatal error" not in log)

# ================================================== 7. startup failure diagnostics
env = dict(os.environ)
env["XDG_CACHE_HOME"] = warm_cache
r = subprocess.run(["sh", "tools/server/run-server.sh", "--model", "qwen35-0.8b",
                    "--port", "18745", "--context", "0"], cwd=REPO, env=env,
                   capture_output=True, text=True, timeout=180)
OUT["bad_config"] = {"rc": r.returncode, "out": (r.stdout + r.stderr)[-500:]}
check("bad_config_nonzero_rc", r.returncode != 0, f"rc={r.returncode}")
check("bad_config_diagnostic", "context capacity" in (r.stdout + r.stderr),
      (r.stdout + r.stderr)[-200:].replace("\n", " | "))

summary = {"total": len(results), "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]]}
OUT["summary"], OUT["results"] = summary, results
print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failed"}))
if summary["failed"]:
    print("FAILED:", json.dumps(summary["failed"], indent=2))
with open(sys.argv[1], "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
sys.exit(0 if not summary["failed"] else 1)
