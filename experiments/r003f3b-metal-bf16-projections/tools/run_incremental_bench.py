#!/usr/bin/env python3
"""R003.F.3B Milestone 5 — Genuine multi-turn incremental continuation benchmark.

Turn 1 runs card185 (166 tok) and captures the ACTUAL generated assistant token IDs.
Turn 2 appends those EXACT token IDs + '<|im_end|>\\n<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n'
so FORTHBrain performs TRUE prefix-matching incremental state reuse (`reason=none`,
`full_replay=0`, `reused_n == len(turn1_prompt) + len(turn1_gen)`), and compares
Turn 2 output tokens against a fresh full replay of Turn 2.
"""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
R003E_WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx >= 0:
            out = {}
            for tok in ln[idx + len(prefix):].strip().split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "ids":
                    out[k] = [int(x) for x in v.split(",") if x]
                else:
                    try:
                        out[k] = int(v)
                    except ValueError:
                        out[k] = v
            return out
    return {}


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    card185 = json.loads(R003E_WORKLOADS.read_text())["workloads"]["card185"]["token_ids"]
    followup_text = (
        "<|im_end|>\n<|im_start|>user\n"
        "Give a one-sentence go/no-go recommendation based on that assessment.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    t1_file = TMP / "inc-t1.ids"
    t1_file.write_text(" ".join(str(x) for x in card185) + "\n")
    fu_file = TMP / "inc-followup.txt"
    fu_file.write_text(followup_text)

    fs = TMP / "inc-bench.fs"
    fs.write_text(f"""
require {ROOT}/forthbrain.fs
: env-s ( a u da du -- a u ) {{ a u da du }} a u getenv dup 0= if 2drop da du then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
Create t1-buf 4096 cells allot
Create t2-buf 8192 cells allot
Create fu-buf 1024 cells allot
Variable t1-len 0 t1-len !
Variable fu-len 0 fu-len !
: load-ids ( pa pu -- )
  {{ pa pu | fa fn pos ch val ind }}
  0 t1-len ! pa pu slurp-file to fn to fa
  0 to pos 0 to val 0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if val 10 * ch [char] 0 - + to val 1 to ind
    else ind if val t1-buf t1-len @ cells + ! 1 t1-len +! 0 to val 0 to ind then then
    pos 1+ to pos
  repeat
  ind if val t1-buf t1-len @ cells + ! 1 t1-len +! then
  fa free throw ;
: print-ids ( n -- ) 0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop ;
: show ( pa pu ng -- )
  {{ pa pu ng }}
  cr pa pu type
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  reused_n=" fb-last-reused-tokens 0 .r
  ."  new_n=" fb-last-new-prompt-tokens 0 .r
  ."  full_replay=" fb-last-full-replay? if 1 else 0 then 0 .r
  ."  reason=" fb-last-replay-reason$ type
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  gen_n=" ng 0 .r
  ."  ids=" ng print-ids cr ;
: main
  s" {t1_file}" load-ids
  s" {MODEL_27B}" 4096 fb-load
  10 fb-set-workers
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" find-name name>interpret execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" B3B_BF16" s" auto" env-s s" off" str= if s" metal-use-bf16-off" opt-run
  else s" B3B_BF16" s" auto" env-s s" output" str= if s" metal-use-bf16-output" opt-run
  else s" B3B_BF16" s" auto" env-s s" strict" str= if s" metal-use-bf16-strict" opt-run
  else s" metal-use-bf16-auto" opt-run then then then
  32 fb-set-batch-size
  1 fb-set-state-reuse
  fb-sampler-greedy
  s" {fu_file}" slurp-file {{ fa fn }} fa fn fu-buf 1024 fb-tokenize fu-len ! fa free throw
  ." META bf16=" fb-gpu-bf16-mode$ type ."  t1_prompt_n=" t1-len @ 0 .r ."  fu_n=" fu-len @ 0 .r cr
  \\ Turn 1
  fb-reset
  t1-buf t1-len @ 48 fb-generate-tokens-incremental {{ ng1 }}
  s" TURN1" ng1 show
  \ Build genuine Turn 2 = Turn 1 prompt + ACTUAL Turn 1 generated tokens + followup
  t1-buf t2-buf t1-len @ cells move
  ng1 0 ?do i fb-last-token-id t2-buf t1-len @ i + cells + ! loop
  fu-buf t2-buf t1-len @ ng1 + cells + fu-len @ cells move
  t1-len @ ng1 + fu-len @ + {{ t2len }}
  t2-buf t2len 24 fb-generate-tokens-incremental {{ ng2 }}
  s" TURN2_INC" ng2 show
  \ Fresh replay of exact same Turn 2 tokens
  fb-reset
  t2-buf t2len 24 fb-generate-tokens {{ ngf }}
  s" TURN2_FRESH" ngf show
  fb-close
  ." DONE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr ;
main bye
""")

    results = {}
    for bf16 in ("off", "auto", "output", "strict"):
        print(f"  [incremental] bf16={bf16} ...", flush=True)
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(TMP),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
            "B3B_BF16": bf16,
        })
        code, out = bench_pids.run_recorded([GFORTH, str(fs)], env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=600, task=f"r003f3b-inc-{bf16}")
        assert code == 0, out[-1000:]
        (EVIDENCE / f"bench-27b-inc-{bf16}.log").write_text(out)
        t1 = parse_kv(out, "TURN1 ")
        t2i = parse_kv(out, "TURN2_INC ")
        t2f = parse_kv(out, "TURN2_FRESH ")
        exact = (t2i.get("ids") == t2f.get("ids"))
        reused_ok = (t2i.get("full_replay") == 0 and t2i.get("reason") == "none" and t2i.get("reused_n") == len(card185) + t1.get("gen_n", 0) - 1)
        results[bf16] = {
            "meta": parse_kv(out, "META "),
            "turn1": t1,
            "turn2_inc": t2i,
            "turn2_fresh": t2f,
            "exact_token_match": exact,
            "genuine_reuse_ok": reused_ok,
        }
        print(f"    reused={t2i.get('reused_n')} reason={t2i.get('reason')} exact={exact} "
              f"inc_pf={t2i.get('prefill_us',0)/1e3:.1f}ms fresh_pf={t2f.get('prefill_us',0)/1e3:.1f}ms")

    (EVIDENCE / "bench-27b-incremental.json").write_text(json.dumps(results, indent=2) + "\n")
    ok = all(v["exact_token_match"] and v["genuine_reuse_ok"] for v in results.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
